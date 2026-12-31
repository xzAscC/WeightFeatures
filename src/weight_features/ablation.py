"""Endpoint band deletion on disjoint, paired calibration documents."""

from functools import partial

import torch

from .capture import site_inputs
from .data import CONTENT, SPLITS, Panel, digest
from .dose import budget, calibrate_dose, installed
from .interventions import write_energy
from .models import layers, load_checkpoint
from .sites import site_spectrum, sites
from .subspaces import Component, background, token_factors, top_eigen
from .trace import document_losses, log_bpb, permutations, seed

DRAWS = 8


def split_calibration(panel, limit=512):
    """Freeze the evaluation slice before fitting, matching or choosing a dose."""
    keep = []
    for i in range(4):
        ids = torch.where(panel.domains == i)[0].tolist()
        if len(ids) < 2:
            raise ValueError("insufficient calibration documents")
        keep.extend(
            sorted(ids, key=lambda j: digest(panel.ids[j]))[: min(limit, len(ids) // 2)]
        )
    reserved = set(panel.clusters[keep].tolist())
    train = [i for i, k in enumerate(panel.clusters.tolist()) if k not in reserved]

    def subset(idx):
        return Panel(
            [panel.ids[i] for i in idx],
            panel.domains[idx],
            clusters=panel.clusters[idx],
        )

    if not train or len(panel.domains[train].unique()) != 4:
        raise ValueError("insufficient independent calibration data")
    return subset(train), subset(keep)


def proj_delete(q, second, rng, draws=DRAWS):
    """Return orthogonal deletions matched direction by direction, or no match."""
    q, second = q.double(), second.double()
    if not torch.isfinite(second).all() or not torch.isfinite(q).all():
        raise FloatingPointError("nonfinite calibration energy")
    if not torch.allclose(
        q.T @ q, torch.eye(q.size(1), device=q.device, dtype=q.dtype), atol=1e-5
    ):
        raise ValueError("expected orthonormal directions")
    complement = torch.linalg.qr(q, mode="complete").Q[:, q.size(1) :]
    e = torch.linalg.eigvalsh(q.T @ second @ q).flip(0)
    values, u = torch.linalg.eigh(complement.T @ second @ complement)
    u = complement @ u
    result = []
    for _ in range(draws):
        used = torch.zeros_like(values, dtype=torch.bool)
        cols = []
        for energy in e:
            high = torch.where(~used & (values >= energy))[0]
            low = torch.where(~used & (values < energy))[0]
            if not len(high) or not len(low):
                return []
            i, j = [
                pool[torch.randint(len(pool), (), generator=rng, device=rng.device)]
                for pool in (high, low)
            ]
            c = (energy - values[j]) / (values[i] - values[j])
            sign = torch.randint(2, (), device=rng.device, generator=rng) * 2 - 1
            cols.append(c.sqrt() * u[:, i] + sign * (1 - c).sqrt() * u[:, j])
            used[i] = used[j] = True
        result.append(torch.stack(cols, 1))
    return result


def project(spec, q):
    return Component(
        (spec.u.double() @ q).float(),
        ((q.T * spec.s.double()) @ spec.v.double().T).float(),
        spec.gap,
    )


def retained(spec, panels, ys, name, labels):
    """Freeze the top positive D1 contrast eigenvector. Test only this Q on D2."""
    axis = panels[0].axis(name)
    keep = axis.keep
    try:
        factors = token_factors(
            ys[0][keep],
            axis.tokens[keep].to(spec.u.device),
            axis.label[keep].to(spec.u.device),
        )
    except ValueError as exc:
        if str(exc) != "no matched tokens":
            raise
        return None, 1.0
    if factors is None:
        return None, 1.0
    values, q = top_eigen(*factors, 1)
    if values[0] <= 0:
        return None, 1.0
    axis = panels[1].axis(name)
    y = ys[1].double()
    # Remove token means before taking squares. Permutations keep each stratum fixed.
    from .subspaces import group_means

    z = y[axis.keep]
    centered = z - group_means(z, axis.tokens[axis.keep].to(z.device))
    score = (centered @ q).square().sum(1)
    stats = labels[:, axis.keep].to(score) @ score
    p = (1 + int((stats[1:] >= stats[0] - 1e-12).sum())) / len(stats)
    return (q if p <= 0.05 and stats[0] > 0 else None), p


def fit_sites(model, selected, panels, training, cfg):
    from .readout import contrast

    samples = [panels["content", s] for s in SPLITS[:2]]
    captured = [
        site_inputs(model, selected, p, cfg["batch"]) for p in (*samples, training)
    ]
    labels = {
        name: torch.cat(
            [
                contrast(samples[1].axis(name))[None],
                permutations(
                    samples[1],
                    name,
                    cfg.get("permutation_draws", 256),
                    seed(cfg["seed"], name),
                ),
            ]
        )
        for name in CONTENT
    }
    components = {name: [] for name in CONTENT}
    report = {name: {} for name in CONTENT}
    for site in selected:
        spec = site_spectrum(site, cfg["band"])
        zs = [x.pop(site.name).to(spec.v) for x in captured]
        ys = [(z @ spec.v) * spec.s for z in zs]
        moment = ys[2].double().T @ ys[2].double() / len(ys[2])
        for name in CONTENT:
            q, p = retained(spec, samples, ys, name, labels[name])
            entry = {"p": p, "retained": q is not None}
            report[name][site.name] = entry
            if q is None:
                continue
            rng = torch.Generator(device=q.device).manual_seed(
                seed(cfg["seed"], site.name, name)
            )
            controls = proj_delete(q, moment, rng)
            entry["matched"] = len(controls) == DRAWS
            choices = [project(spec, basis) for basis in [q, *controls]]
            # Every projection has its own read, including the eight controls.
            if site.post:
                output = site.down(zs[2])
                entry["post_norm_energy"] = [
                    write_energy(site.mlp_post, output, -c.apply(zs[2])).mean().item()
                    for c in choices
                ]
            components[name].append((site, choices))
    return components, report


def selectivity(matrix):
    return torch.stack(
        [matrix[..., i, i] - matrix[..., i, background(i)].mean(-1) for i in range(4)],
        -1,
    ).mean(-1)


def summarize(losses, panel, draws, key):
    """losses [baseline + 4 x (edit + controls), documents, (nats,tokens,bytes)]."""
    rng = torch.Generator().manual_seed(key)
    columns = []
    for i in range(4):
        part = losses[:, panel.domains == i]
        n = part.size(1)
        weights = torch.cat(
            [
                torch.ones(1, n),
                torch.zeros(draws, n).scatter_add_(
                    1, torch.randint(n, (draws, n), generator=rng), torch.ones(draws, n)
                ),
            ]
        ).double()
        values = (
            weights
            @ part[:, :, 0].T
            / (
                (weights @ part[:, :, 2].T)
                * torch.log(torch.tensor(2.0, dtype=torch.double))
            )
        ).log()
        columns.append(values[:, 1:] - values[:, :1])
    matrix = torch.stack(columns, -1).reshape(draws + 1, 4, DRAWS + 1, 4)
    edited = matrix[:, :, 0]
    controls = matrix[:, :, 1:].mean(2)
    effect = selectivity(edited - controls)
    return {
        "delta_log_bpb": edited[0].tolist(),
        "control": controls[0].tolist(),
        "S_m": effect[0].item(),
        "ci95": effect[1:].quantile(effect.new_tensor([0.025, 0.975])).tolist(),
    }


def ablate(cfg, panels, tokenizer, device, save):
    from .pipeline import tiny_model

    model = (
        tiny_model("target", device)
        if cfg.get("fixture")
        else load_checkpoint(cfg["target"], device)
    )
    for layer in layers(model):
        layer.canonicalize(raw=cfg["raw"])
    selected = [s for s in sites(model, cfg["pathway"]) if not s.token_only]
    training, evaluation = split_calibration(panels["content", "calibration"])
    prose = Panel(
        [r for r, d in zip(training.ids, training.domains, strict=True) if d == 3]
    )
    comps, report = fit_sites(model, selected, panels, training, cfg)

    def evaluate(edits):
        with installed(edits):
            return document_losses(model, evaluation, tokenizer, cfg["batch"]).tolist()

    baseline = save("baseline", partial(evaluate, []))
    losses = [baseline]
    results = {}
    for name in CONTENT:
        kept = comps[name]
        matched = bool(kept) and all(len(c) == DRAWS + 1 for _, c in kept)
        row = {"matched": matched, "fit": report[name]}
        results[name] = row
        if not kept:
            row["status"] = "unresolved by this panel"
            continue
        scales = dict.fromkeys(range(len(kept)), 1.0)
        scale = budget(scales, [s for s, _ in kept], [c[0] for _, c in kept])
        beta = 1.0
        if cfg.get("controls_at_working_only"):
            point = save(
                f"{name}-dose",
                partial(
                    calibrate_dose,
                    model,
                    [(s, c[0], scale) for s, c in kept],
                    prose,
                    cfg["batch"],
                ),
            )
            row["operating_point"] = point
            beta = point["beta"]
            if not beta:
                row.update(matched=False, status="no feasible positive dose")
                continue
        row.update(beta=beta, budget_scale=scale)
        for i in range(DRAWS + 1 if matched else 1):
            edits = [(s, c[i], beta * scale) for s, c in kept]
            values = save(f"{name}-{i}", partial(evaluate, edits))
            losses.append(values)
            if not i:
                value = torch.tensor(values, dtype=torch.double)
                row["log_bpb"] = [
                    log_bpb(value[evaluation.domains == k]).item() for k in range(4)
                ]
    ready = all(r["matched"] for r in results.values())
    base = torch.tensor(baseline, dtype=torch.double)
    base_values = [log_bpb(base[evaluation.domains == k]).item() for k in range(4)]
    matrix = [results[n].get("log_bpb", [None] * 4) for n in CONTENT]
    output = {
        "axes": list(CONTENT),
        "band": cfg["band"],
        "pathway": cfg["pathway"],
        "rows": results,
        "matched": ready,
        "n_evaluation": len(evaluation.ids),
        "log_bpb": matrix,
        "baseline": base_values,
        "draws": DRAWS,
        "S_m": None,
        "ci95": None,
    }
    if ready:
        output.update(
            summarize(
                torch.tensor(losses, dtype=torch.double),
                evaluation,
                cfg["bootstraps"],
                cfg["seed"],
            )
        )
    return output
