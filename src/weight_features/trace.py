"""Per-checkpoint measurements. Keep contrasts and null statistics, never activations."""

import math
from functools import partial
from pathlib import Path

import torch
import yaml
from scipy.stats import kstest

from .capture import projected_sites, ranges
from .data import CONTENT, SPLITS, digest, pack_tensor, unpack_tensor, validate_revision
from .evaluation import REFUSAL, behavior, text_start
from .experiments import content_permutation_blocks, groups
from .models import layers, load_checkpoint, weight
from .panelstats import alignment, band_alignment, max_t, rotation_null
from .readout import contrast, ridge_readouts
from .sites import canonical, canonical_input, site_gauge, sites
from .spectral import band_range, left_spectrum, null_basis, rank_floor, stiefel

WRITE_BANDS = ("full", "leading", "subleading", "band10_20")
TABLE = Path(__file__).resolve().parents[2] / "configs/trajectories.yaml"


def schedule(path=TABLE):
    table = yaml.safe_load(path.read_text())
    models = table["models"]
    if len(models) != 6 or {m["family"] for m in models.values()} != {
        "pythia",
        "olmo",
        "smollm3",
    }:
        raise ValueError("the trajectory requires all six models")
    for model in models.values():
        rows = model["checkpoints"]
        if len({r["revision"] for r in rows}) != 12:
            raise ValueError("expected twelve distinct checkpoints")
        for row in rows:
            validate_revision(row)
    return table


def select_points(model, tiers, *, step=None, grid_n=None, tier=None):
    points = list(model["checkpoints"])
    if "initial" in model:
        points.insert(0, {"n": 0, **model["initial"]})
    if tier:
        keep = {
            n for name, ns in tiers.items() if tier == "all" or name == tier for n in ns
        }
        if tier in ("A0", "A", "all"):
            keep.add(0)
        rows = [p for p in points if p["n"] in keep]
    else:
        rows = [p for p in points if p["step"] == step or p["n"] == grid_n]
    if not rows:
        raise ValueError("select a published --step, --grid-n or --tier")
    return rows


def seed(*parts):
    return int(digest(parts)[:15], 16)


def model_at(cfg, point, device):
    if cfg.get("fixture"):
        from .pipeline import tiny_model

        model = tiny_model("initial" if point["n"] == 0 else "target", device)
        rng = torch.Generator(device=device).manual_seed(seed(point))
        for p in model.parameters():
            p.add_(torch.randn(p.shape, generator=rng, device=device) * 0.002)
        return model
    return load_checkpoint(cfg["target"], device)


def permutations(sample, name, draws, key):
    """Exchange equal-sized clusters inside tokens, or flip whole paired items."""
    axis = sample.axis(name)
    y = contrast(axis)
    rng = torch.Generator().manual_seed(key)
    if axis.tokens is None:
        _, idx = sample.clusters.unique(return_inverse=True)
        signs = 2 * torch.randint(2, (draws, int(idx.max()) + 1), generator=rng) - 1
        return signs[:, idx].repeat_interleave(4, 1) * y
    shuffled = y.repeat(draws, 1)
    for block in content_permutation_blocks(axis, sample.clusters):
        order = torch.rand(draws, len(block), generator=rng).argsort(1)
        shuffled[:, block] = y[block[order]]
    return shuffled


def pvalue(x, null):
    return (1 + (null >= x - 1e-12).sum(0)).double() / (1 + len(null))


def haar_gate(p_values, draws):
    """One independent, preselected full-band rank per site, against fresh draws."""
    threshold = 0.01 / 22
    if len(p_values) < 2 or draws < 199:
        return {
            "passed": False,
            "p": None,
            "threshold": threshold,
            "sites": len(p_values),
            "draws": draws,
        }
    if any(not 0 < p <= 1 for p in p_values):
        raise ValueError("invalid rotation p-value")
    p = float(kstest(p_values, "uniform").pvalue)
    return {
        "passed": p >= threshold,
        "p": p,
        "threshold": threshold,
        "sites": len(p_values),
        "draws": draws,
    }


def adjusted(observed, perm, rot):
    """Model-wide step-down on each null, conservatively intersect both tests."""
    result = []
    for draws in (perm, rot):
        if not torch.isfinite(draws).all() or not torch.isfinite(observed).all():
            raise FloatingPointError("nonfinite null")
        valid = draws.std(0) > 1e-14
        p = torch.ones_like(observed)
        if valid.any():
            p[valid] = max_t(observed[valid], draws[:, valid])[1]
        result.append(p)
    return torch.maximum(*result)


def rotation_probe(m, a, b, squares, draws, key):
    """Independent dense Haar observation. Only the span of a,b needs rotating."""
    if not a.norm() or not b.norm():
        return None

    def rng(tag):
        return torch.Generator(device=m.device).manual_seed(seed(key, tag))

    frame = torch.linalg.qr(torch.cat([a, b], 1).double()).R
    g = torch.randn(
        len(a), len(frame), device=m.device, dtype=torch.double, generator=rng("probe")
    )
    q, r = torch.linalg.qr(g)
    rotated = (q * r.diagonal().sign()) @ frame
    observed = alignment(m, *rotated.split(1, 1))[0]
    null = rotation_null(squares[None], len(a), a, b, draws, rng("reference")).flatten()
    if not torch.isfinite(null).all() or not torch.isfinite(observed):
        raise FloatingPointError("nonfinite Haar test")
    if null.std() <= 1e-14:
        return None
    return pvalue(observed, null).item()


def rotation_report(found, draws, step):
    def gate(field):
        by_kind = {}
        for kind in ("down", "o_proj"):
            rows = [
                s["axes"]["math"] for k, s in found.items() if k.endswith("/" + kind)
            ]
            ranks = [r[field] for r in rows if r["valid"] and r[field] is not None]
            by_kind[kind] = haar_gate(ranks, draws)
        return {**by_kind, "passed": all(r["passed"] for r in by_kind.values())}

    synthetic = gate("synthetic_rank")
    observed = gate("haar_rank") if step == 0 else None
    return {
        "synthetic_haar": synthetic,
        "synthetic_haar_certified": synthetic["passed"],
        "step_zero_alignment": observed,
        "step_zero_alignment_certified": observed["passed"] if observed else None,
        "certification_tier": "real_step0" if step == 0 else "synthetic_haar_no_step0",
        "passed": synthetic["passed"] and (observed is None or observed["passed"]),
    }


def trace_plan(site, cfg, wide):
    """Use the dense operator for full, including the numerical rank complement."""
    gauge = site_gauge(site)
    m = canonical(site.W_down, gauge)
    squares, u = left_spectrum(m)
    rank = int((squares.sqrt() > rank_floor(squares[0].sqrt(), m.shape)).sum())
    if not rank:
        raise ValueError("zero write")
    d = m.size(1)
    key = seed(cfg["seed"], cfg.get("model"), site.name)
    bases = {}
    if wide is not None:
        v = (m.T @ u[:, :rank]) / squares[:rank].sqrt()
        for band in (*WRITE_BANDS, "read_nullspace"):
            if not wide and band in ("full", "subleading"):
                continue
            if band == "read_nullspace":
                basis = null_basis(
                    v, band_range(rank, min(m.shape), "leading")[1], seed(key, band)
                )
            else:
                basis = v[:, slice(*band_range(rank, min(m.shape), band))]
            if basis.size(1):
                bases[band + "/observed"] = basis.float().cpu()
                rng = torch.Generator(device=m.device).manual_seed(
                    seed(key, band, "random")
                )
                bases[band + "/random"] = stiefel(d, basis.size(1), rng).cpu()
    return site, gauge, squares, u.cpu(), rank, bases, key


def project_trace(plan, z, split, start, *, labels):
    site, gauge, _, _, _, bases, _ = plan
    z = z.to(site.W_down)
    x = canonical_input(z.T, gauge).T.float()
    return {
        "contrasts": {
            name: pack_tensor(z.T @ pair[split][start : start + len(z)].to(z))
            for name, pair in labels.items()
        },
        "features": {k: pack_tensor(x @ v.to(x)) for k, v in bases.items()},
    }


def finish_trace(plan, chunks, *, samples, names, cfg, scales):
    site, gauge, squares, u, rank, bases, key = plan
    m = canonical(site.W_down, gauge)
    scale = scales.get(site.index) if site.kind == "down" else None
    ranges = {b: slice(*band_range(len(squares), min(m.shape), b)) for b in WRITE_BANDS}
    masks = squares.new_zeros(len(ranges), len(squares))
    for mask, rows in zip(masks, ranges.values(), strict=True):
        mask[rows] = squares[rows]
    draws = cfg.get("rotation_draws", 1000)
    out = {}
    u = u.to(m)
    for name in names:
        raw = [
            sum(unpack_tensor(c["contrasts"][name]).to(m) for c in split)
            for split in chunks
        ]
        nu = [canonical_input(x, gauge) for x in raw]
        native = torch.stack([x[:, 0] for x in raw])
        if scale is not None:
            native = native * scale.to(native)
        valid = all(x[:, 0].norm().item() > 1e-12 for x in nu)
        a, b = [torch.nn.functional.normalize(x, dim=0) for x in nu]
        values = band_alignment(
            u.T @ (m @ a),
            u.T @ (m @ b),
            (a * b).sum(0),
            {"ranges": ranges, "all": squares},
            m.size(1),
        )
        values["full"] = alignment(m, a, b)
        values = torch.stack(list(values.values()), 1)
        rng = torch.Generator(device=m.device).manual_seed(
            seed(key, name, "full", "null")
        )
        rot = rotation_null(masks, m.size(1), a[:, :1], b[:, :1], draws, rng)[:, :, 0]
        observed, perm = values[0], values[1:]
        pp, pr = (pvalue(observed, x) for x in (perm, rot))
        row = {
            "nu_raw": pack_tensor(native),
            "nu": pack_tensor(torch.stack([x[:, 0] for x in nu])),
            "valid": valid,
            "A": dict(zip(WRITE_BANDS, observed.tolist(), strict=True)),
            "p_perm": pp.tolist(),
            "p_rot": pr.tolist(),
            "p": torch.maximum(pp, pr).tolist(),
            "bands": list(WRITE_BANDS),
            "permutation": pack_tensor(perm[:, 0]),
            "rotation": pack_tensor(rot[:, 0]),
            "haar_rank": pr[0].item() if valid and rot[:, 0].std() > 1e-14 else None,
            "synthetic_rank": rotation_probe(
                m, a[:, :1], b[:, :1], squares, draws, seed(key, name, "full")
            )
            if name == "math"
            else None,
            "readout": dict.fromkeys((*WRITE_BANDS, "read_nullspace")),
        }
        if not valid:
            row["status"] = "unresolved by this panel"
        out[name] = row
    axes = {
        name: [p.axis(name) for p in samples] for name in names if out[name]["valid"]
    }
    for label in bases:
        band, mode = label.split("/")
        x = [
            torch.cat([unpack_tensor(c["features"].pop(label)) for c in split]).to(
                site.W_down
            )
            for split in chunks
        ]
        found = ridge_readouts(
            *x, axes, samples[0].clusters, seed=seed(key, band, "folds")
        )
        for name, value in found.items():
            if out[name]["readout"][band] is None:
                out[name]["readout"][band] = {}
            out[name]["readout"][band][mode] = value
    return {
        "axes": out,
        "rank": rank,
        "full_frobenius_squared": m.square().sum().item(),
        "numerical_complement_energy": squares[rank:].sum().item(),
        "scale": pack_tensor(scale) if scale is not None else None,
        "gauge": pack_tensor(gauge) if gauge is not None else None,
    }


def document_losses(model, panel, tokenizer, batch):
    """Paired nats, tokens and bytes per calibration prefix, including the first token."""
    device = next(model.parameters()).device
    bos = 0 if tokenizer is None else text_start(tokenizer)[0]
    found = []
    for ids, _, mask in panel.batches(batch, device):
        history = torch.cat([ids.new_full((len(ids), 1), bos), ids[:, :-1]], dim=1)
        logits = model(history, use_cache=False).logits.float()
        loss = torch.nn.functional.cross_entropy(
            logits.transpose(1, 2), ids, reduction="none"
        )
        for nats, length, row in zip(
            (loss * mask).sum(1).tolist(),
            mask.sum(1).tolist(),
            ids.tolist(),
            strict=True,
        ):
            size = (
                length
                if tokenizer is None
                else len(
                    tokenizer.decode(
                        row[:length], clean_up_tokenization_spaces=False
                    ).encode()
                )
            )
            found.append([nats, length, size])
    result = torch.tensor(found, dtype=torch.double)
    if not torch.isfinite(result).all() or not (result[:, 2] > 0).all():
        raise ValueError("invalid document losses")
    return result


def log_bpb(loss):
    return (loss[..., 0].sum(-1) / (math.log(2) * loss[..., 2].sum(-1))).log()


def capability(model, panels, tokenizer, items, cfg, save):
    panel = panels["content", "calibration"]
    losses = torch.cat(
        [
            torch.tensor(
                save(
                    f"capability-content-{start}-{len(part.ids)}",
                    lambda part=part: document_losses(
                        model, part, tokenizer, cfg["batch"]
                    ).tolist(),
                ),
                dtype=torch.double,
            )
            for start, part in ranges(panel, cfg)
        ]
    )
    result = {
        name: -log_bpb(losses[panel.domains == i]).item()
        for i, name in enumerate(CONTENT)
    }
    for name in ("if", "faithfulness", "risk"):
        if name not in cfg["axes"]:
            continue
        if items is None:
            sample = panels[name, "calibration"]
            scores = []
            for ids, pos, mask in sample.batches(
                cfg["batch"], next(model.parameters()).device
            ):
                logits = model(ids, attention_mask=mask, use_cache=False).logits
                last = logits[torch.arange(len(ids)), pos]
                scores.append((last[:, 1] - last[:, 2]).cpu())
            effects = torch.cat(scores).view(-1, 4) @ torch.tensor(
                [1.0, -1.0, -1.0, 1.0]
            )
        else:
            rows = [
                r for r in items["benchmarks"] if r["axis"] == name and "prompts" in r
            ][:200]
            if not rows:
                result[name] = None
                continue
            pairs = [
                (r["prompts"], *(REFUSAL if name == "risk" else r["answers"]))
                for r in rows
            ]
            effects = torch.tensor(
                [
                    value
                    for start in range(0, len(pairs), 32)
                    for value in save(
                        f"capability-{name}-{start}",
                        lambda batch=pairs[start : start + 32]: behavior(
                            model, tokenizer, batch
                        )["items"],
                    )
                ]
            )
        rms = effects.square().mean().sqrt()
        result[name] = (effects.mean() / rms).item() if rms else None
    return result


@torch.no_grad()
def trace(cfg, point, resolved, device, save):
    _, panels, tokenizer, items = resolved
    model = model_at(cfg, point, device)
    scales = {}
    for i, layer in enumerate(layers(model)):
        if layer.gate is not None and not cfg["raw"]:
            scales[i] = weight(layer.up).float().norm(dim=1)
        layer.canonicalize(raw=cfg["raw"])
    chosen = [s for s in sites(model, "down+o_proj") if not s.token_only]
    found = {}
    for population, names, samples in groups(cfg, panels):
        labels = {
            name: [
                torch.cat(
                    (
                        contrast(p.axis(name))[None],
                        permutations(
                            p,
                            name,
                            cfg.get("permutation_draws", 256),
                            seed(cfg["seed"], name, split),
                        ),
                    )
                ).T
                for p, split in zip(samples, SPLITS[:2], strict=True)
            ]
            for name in names
        }
        wide = cfg.get("readout_mode") == "all" or point["n"] in (0, 1, 12, 86)
        for site, part in projected_sites(
            model,
            chosen,
            samples,
            cfg,
            save,
            lambda s, population=population: f"{population}-{s.index}-{s.kind}",
            partial(trace_plan, cfg=cfg, wide=wide),
            partial(project_trace, labels=labels),
            partial(finish_trace, samples=samples, names=names, cfg=cfg, scales=scales),
        ):
            found.setdefault(site.name, {**part, "axes": {}})["axes"].update(
                part["axes"]
            )
    report = rotation_report(found, cfg.get("rotation_draws", 1000), point["step"])
    if point["step"] and not cfg.get("no_step0"):
        report["certification_tier"] = "noninitial_checkpoint"
    return {
        "sites": found,
        "Y": save(
            "capability",
            partial(capability, model, panels, tokenizer, items, cfg, save),
        ),
        **report,
        "step_zero": point["step"] == 0,
        "point": point,
    }


def verify_rotation(model, panels, cfg, save=None):
    from .pipeline import initial_step

    chosen = [s for s in sites(model, "down+o_proj") if not s.token_only]
    samples = [panels["content", part] for part in SPLITS[:2]]
    labels = {"math": [contrast(p.axis("math"))[:, None] for p in samples]}
    found = {
        s.name: r
        for s, r in projected_sites(
            model,
            chosen,
            samples,
            cfg,
            save or (lambda _, fn: fn()),
            lambda s: f"verify-{s.index}-{s.kind}",
            partial(trace_plan, cfg=cfg, wide=None),
            partial(project_trace, labels=labels),
            partial(finish_trace, samples=samples, names=["math"], cfg=cfg, scales={}),
        )
    }
    return rotation_report(found, cfg.get("rotation_draws", 1000), initial_step(cfg))


def run_trace(args, cfg, code):
    from .pipeline import (
        built_data,
        check_training,
        file_hash,
        preflight,
        resolve_inputs,
        scientific_config,
        shard,
    )

    table = schedule(getattr(args, "trajectory_table", TABLE))
    fixture = cfg.get("fixture", False)
    model = args.model or (
        "pythia-70m" if fixture else args.config.stem.removesuffix("-pilot")
    )
    spec = table["models"][model]
    if not set(CONTENT) <= set(cfg["axes"]):
        raise ValueError("trace needs all four content axes")
    if not fixture and cfg["initial"]["repo"] != spec["repo"]:
        raise ValueError("configuration and trajectory refer to different models")
    points = select_points(
        spec, table["tiers"], step=args.step, grid_n=args.grid_n, tier=args.tier
    )
    measurement_device = torch.device(args.device).type
    for point in points:
        run = cfg.copy()
        if not fixture:
            run["target"] = {
                "repo": spec["repo"],
                "revision": point["revision"],
                "step": point["step"],
            }
            run["stage_training_coverage"] = "unverified_pretraining"
            run.pop("stage_training_key", None)
            if args.preflight:
                preflight(args, run)
        run.update(model=model, no_step0="initial" not in spec)
        resolved = resolve_inputs(args, run)
        inputs = {k: v for k, v in resolved[0].items() if k != "weights"}
        calibration_inputs = inputs.copy()
        if not fixture:
            training = check_training(args.data, run, inputs)
            manifest = args.data / "manifest.json"
            inputs.update(
                training=training,
                verified=built_data(args.data, inputs),
                manifest=file_hash(manifest) if manifest.exists() else None,
            )
        protocol = digest([scientific_config(cfg), inputs, code, measurement_device])
        key = digest([protocol, model, point, resolved[0].get("weights")])

        def save(label, fn, key=key):
            return shard(args.output / key / "parts" / f"{label}.json", label, key, fn)

        folder = args.output / key / "parts"
        save.exists = lambda name, folder=folder: (folder / f"{name}.json").is_file()

        def discard(prefix, folder=folder):
            for path in folder.glob(prefix + "*.json"):
                path.unlink(missing_ok=True)

        save.discard = discard

        def compute(
            run=run,
            point=point,
            resolved=resolved,
            protocol=protocol,
            save=save,
            inputs=inputs,
            calibration_inputs=calibration_inputs,
        ):
            settings = {
                k: run[k]
                for k in ("rotation_draws", "seed", "raw", "top_pool")
                if k in run
            }
            return {
                **trace(run, point, resolved, args.device, save),
                "model": model,
                "weight_identity": resolved[0].get("weights"),
                "stage_training": inputs.get("training"),
                "built_data": inputs.get("verified", False),
                "calibration_inputs": calibration_inputs,
                "measurement_device": measurement_device,
                "fixture": fixture,
                "settings": settings,
                "protocol": protocol,
                "code": digest(code),
                "repo": spec["repo"],
            }

        path = args.output / "trace" / model / f"{point['n']}.json"
        result = shard(path, "trace", key, compute)
        yield {
            "path": str(path),
            "result": {k: v for k, v in result.items() if k != "sites"},
        }
