"""Analysis on one fixed, complete six-model grid."""

import itertools
import json
from dataclasses import dataclass
from functools import partial

import torch
import yaml

from .data import CONTENT, digest, unpack_tensor
from .models import snapshot, stored_write
from .panelstats import (
    alignment,
    common_grid,
    concept_test,
    grade,
    lagged,
    provenance,
    shapley_credit,
)
from .sites import canonical, canonical_input, sites, value_gauge
from .spectral import (
    band_range,
    blockwise,
    fast_svd,
    noise_floor,
    ov_rounding_energy,
    rounding_energy,
)
from .trace import TABLE, WRITE_BANDS, adjusted, model_at, schedule, seed


def trace_path(root, name, n):
    return root / "trace" / name / f"{n}.json"


def load_traces(root, table, fixture, code):
    from .pipeline import shard, weight_identity

    traces = {}
    for name, spec in table["models"].items():
        traces[name] = {}
        points = list(spec["checkpoints"])
        if "initial" in spec:
            points.append({"n": 0, **spec["initial"]})
        for point in points:
            n = point["n"]
            path = trace_path(root, name, n)
            if not path.exists():
                continue
            identity = (
                None
                if fixture
                else {"target": weight_identity(checkpoint(point, spec["repo"]))}
            )
            protocol = json.loads(path.read_text())["result"]["protocol"]
            row = shard(path, "trace", digest([protocol, name, point, identity]), None)
            if row["weight_identity"] != identity:
                raise ValueError("trajectory weights changed")
            if (
                row["point"] != point
                or row["model"] != name
                or row["fixture"] != fixture
                or row["code"] != digest(code)
                or row["repo"] != spec["repo"]
            ):
                raise ValueError("incompatible trajectory trace")
            traces[name][n] = row
        if len({row["protocol"] for row in traces[name].values()}) > 1:
            raise ValueError("mixed inputs or settings across checkpoints")
    grid = common_grid(traces, table["tiers"])
    if not grid:
        raise ValueError("all six models must finish A0")
    return grid, traces


@dataclass
class Write:
    weight: torch.Tensor
    scale: torch.Tensor | None = None
    values: torch.Tensor | None = None
    gauge: torch.Tensor | None = None
    post: bool = False

    def matrix(self, ref):
        """Use own gated scales or transport OV to the input head frame."""
        if ref.values is None:
            w = self.weight.float()
            return (w if self.scale is None else w * self.scale).double()
        if self is ref:
            return canonical(self.weight, ref.gauge)
        # O_i (V_i V_j^T) L_j^-T, without materializing dense per-head OV.
        cross = self.values.double() @ ref.values.double().mT
        right = torch.linalg.solve_triangular(ref.gauge, cross.mT, upper=False)
        return blockwise(right, self.weight.double().T).T

    def inputs(self, raw, origin=None):
        if self.values is None:
            scale = (origin or self).scale
            return raw.double() if scale is None else raw.double() / scale[:, None]
        if origin is not None and origin is not self:
            # Project the minimum-norm residual representative of the source
            # contrast into the frozen parent value rows.
            x = raw.double().reshape(*origin.gauge.shape[:2], -1)
            lifted = torch.cholesky_solve(x, origin.gauge)
            raw = (
                (self.values.double() @ origin.values.double().mT) @ lifted
            ).reshape_as(raw)
        return canonical_input(raw, self.gauge)


def head_order(write, ref):
    """Align whole query heads to the fixed endpoint by Frobenius cosine of OV.

    The Gram blocks avoid allocating one residual-by-residual matrix per head.
    Repeated GQA value rows belong to distinct output slices.
    """
    from scipy.optimize import linear_sum_assignment

    count, h, _ = ref.values.shape

    def norms(w):
        return w.matrix(w).reshape(-1, count, h).square().sum((0, 2)).sqrt()

    target = norms(ref)
    order = target.argsort(descending=True)
    if write is ref:
        return order
    out = ref.weight.double().T @ write.weight.double()
    v = ref.values.double().flatten(0, 1) @ write.values.double().flatten(0, 1).T
    score = (out * v).reshape(count, h, count, h).sum((1, 3))
    score = score / (target[:, None] * norms(write)).clamp_min(1e-30)
    _, cols = linear_sum_assignment(score[order].cpu().numpy(), maximize=True)
    return torch.as_tensor(cols, device=out.device)


def ordered(write, order):
    count, h, _ = write.values.shape
    w = write.weight.reshape(-1, count, h)[:, order].flatten(1)
    return Write(
        w, values=write.values[order], gauge=write.gauge[order], post=write.post
    )


def orient(write):
    """Fix the remaining orthogonal freedom for shared random frames."""
    h = write.values.size(1)
    frame = torch.linalg.solve_triangular(
        write.gauge, write.values.double(), upper=False
    )
    q, r = torch.linalg.qr(frame[:, :, :h])
    return q * torch.where(r.diagonal(dim1=1, dim2=2) < 0, -1.0, 1.0)[:, None, :]


def checkpoint(point, repo):
    return {"repo": repo, **{k: point[k] for k in ("step", "revision")}}


def read_write(spec, key, device, *, raw=False):
    """Read one write and its value or gating factors from safetensors."""
    index, kind = key.split("/")
    index = int(index)
    config = json.loads((snapshot(**spec) / "config.json").read_text())
    neox = config["model_type"] == "gpt_neox"
    post = config["model_type"] in ("olmo2", "olmo3")
    w = stored_write(spec, index, kind).to(device)
    if post:
        norm = stored_write(spec, index, kind + "_norm")
        if norm.numel() != len(w) or not torch.isfinite(norm).all():
            raise ValueError("invalid post-norm weight")
    if kind == "down":
        scale = None
        if not neox and not raw:
            scale = (
                stored_write(spec, index, "up")
                .to(device=device, dtype=torch.float32)
                .norm(dim=1)
            )
            if not (scale > 0).all():
                raise ValueError("zero up row")
        return Write(w, scale=scale, post=post)
    heads = config["num_attention_heads"]
    h = w.size(1) // heads
    value = stored_write(spec, index, "value").to(device)
    if neox:
        values = value.reshape(heads, 3, h, -1)[:, 2]
    else:
        groups = value.size(0) // h
        if heads % groups:
            raise ValueError("invalid GQA group size")
        values = value.reshape(groups, h, -1).repeat_interleave(heads // groups, 0)
    return Write(w, values=values, gauge=value_gauge(values), post=post)


def fixture_write(model, key):
    site = next(s for s in sites(model, key.split("/")[1]) if s.name == key)
    if site.kind == "down":
        return Write(site.W_down)
    values = torch.stack([site.layer.factors(p)[1] for p in range(site.heads)])
    return Write(site.W_down, values=values, gauge=value_gauge(values))


def matrix_at(cfg, row, key, device):
    if cfg.get("fixture"):
        return fixture_write(model_at(cfg, row["point"], device), key)
    return read_write(
        checkpoint(row["point"], row["repo"]), key, device, raw=cfg["raw"]
    )


def frozen_provenance(anchors, old, new, directions, names, key):
    """Freeze the parent OV frame. Each gated write and input uses its own scale."""
    directions = [
        old.inputs(c.contiguous(), anchors[-1]) for c in directions.split(1, 1)
    ]
    anchors = [a.matrix(old) for a in anchors]
    parent, child = old.matrix(old), new.matrix(old)
    if old.gauge is not None:
        q = orient(old)
        anchors = [canonical(a, q) for a in anchors]
        parent, child = canonical(parent, q), canonical(child, q)
        directions = [blockwise(q.mT, c) for c in directions]
    multiplier = 1.0
    if old.post:
        multiplier = (parent.norm() / child.norm()).item()
        child = child * multiplier
    delta = child - parent
    if old.gauge is not None:
        frame = torch.linalg.solve_triangular(
            old.gauge, old.values.double(), upper=False
        )

        def noise(w):
            return ov_rounding_energy(w.weight, w.values, frame)
    else:

        def noise(w):
            return rounding_energy(w.weight, w.scale)

    energy = noise(old) + multiplier**2 * noise(new)
    floor = noise_floor(energy, delta.shape)
    signal = delta.square().sum().item()
    ratio = signal / energy
    _, s, v = fast_svd(delta, quant_floor=floor)
    bases = {}
    for band in WRITE_BANDS:
        lo, hi = band_range(len(s), min(delta.shape), band)
        q = v[:, lo:hi] if ratio >= 10 else v[:, :0]
        for i, name in enumerate(names):
            r = q @ (q.T @ directions[i])
            bases[f"{name}/{band}"] = r / r.norm() if r.norm() > 1e-12 else r[:, :0]
    return {
        "sqnr": ratio,
        "signal_energy": signal,
        "rounding_energy": energy,
        "status": "unresolved by this panel"
        if ratio < 10 or not len(s)
        else "resolved",
        "sqnr_undecided": ratio < 10,
        "quantization_floor": floor,
        "rank": len(s),
        "bands": provenance(
            [b - a for a, b in itertools.pairwise(anchors)],
            bases,
            rng=torch.Generator(device=delta.device).manual_seed(
                seed("provenance", key)
            ),
        ),
    }


def shared_rotations(matrix, frame, draws, key):
    """Replay the same Haar frame in native input coordinates at every step."""
    rng = torch.Generator(device=matrix.device).manual_seed(key)
    d, p = matrix.size(1), frame.size(0)
    total = matrix.square().sum()
    found = []
    first = None
    for start in range(0, draws, 8):
        g = torch.randn(
            min(draws - start, 8),
            d,
            p,
            device=matrix.device,
            generator=rng,
            dtype=matrix.dtype,
        )
        lower = torch.linalg.cholesky(g.mT @ g)
        q = torch.linalg.solve_triangular(lower, g.mT, upper=False).mT
        if first is None:
            first = q[0]
        a, b = (q @ frame).chunk(2, dim=2)
        found.append(d * ((matrix @ a) * (matrix @ b)).sum(1) / total - (a * b).sum(1))
    return first, torch.cat(found)


def site_credits(rows, grid, key, cfg, pair, device):
    cells = [rows[n]["sites"][key]["axes"] for n in grid]
    names = sorted(cells[0])
    model = cfg["model"]
    weights = [matrix_at(cfg, rows[n], key, device) for n in grid]
    raw = [
        torch.stack([unpack_tensor(cell[a]["nu_raw"]) for a in names], 2).to(device)
        for cell in cells
    ]
    rotations = None
    hungarian = cfg.get("head_matching", "identity") == "hungarian"
    if weights[0].values is not None:
        orders = [
            head_order(w, weights[-1])
            if hungarian
            else torch.arange(len(w.values), device=w.weight.device)
            for w in weights
        ]
        weights = [ordered(w, p) for w, p in zip(weights, orders, strict=True)]
        raw = [
            x.reshape(2, len(p), -1, len(names))[:, p].flatten(1, 2)
            for x, p in zip(raw, orders, strict=True)
        ]
        rotations = [orient(w) for w in weights]
    nu = torch.stack(
        [
            torch.stack(
                [
                    torch.cat([w.inputs(c.contiguous()) for c in x.split(1, 1)], 1)
                    for x in row
                ]
            )
            for w, row in zip(weights, raw, strict=True)
        ]
    )
    valid = torch.tensor(
        [[cell[a]["valid"] for a in names] for cell in cells], device=device
    )
    valid &= (nu.norm(dim=2) > 1e-12).all(1)
    nu = torch.nn.functional.normalize(
        nu.transpose(-1, -2).contiguous(), dim=-1
    ).transpose(-1, -2)
    t, _, d, k = nu.shape
    draws = cfg.get("rotation_draws", 1000)
    null = nu.new_empty(draws, t, k)
    rotated = torch.empty_like(nu)
    # A separate fixed frame per concept keeps its draw sequence independent
    # of the number and order of other concepts.
    stable = nu
    if rotations:
        stable = torch.stack(
            [
                torch.stack(
                    [
                        torch.cat(
                            [blockwise(q.mT, c.contiguous()) for c in x.split(1, 1)], 1
                        )
                        for x in pair_nu
                    ]
                )
                for q, pair_nu in zip(rotations, nu, strict=True)
            ]
        )
    for col, name in enumerate(names):
        frame = torch.linalg.qr(stable[:, :, :, col].reshape(2 * t, d).T).R
        rng_key = seed(cfg["seed"], model, key, name, "full")
        for i, ref in enumerate(weights):
            matrix = ref.matrix(ref)
            if rotations:
                matrix = canonical(matrix, rotations[i])
            pair_frame = frame[:, 2 * i : 2 * i + 2]
            q, r = shared_rotations(matrix, pair_frame, draws, rng_key)
            null[:, i, col] = r[:, 0]
            directions = q @ pair_frame
            rotated[i, :, :, col] = (
                blockwise(rotations[i], directions) if rotations else directions
            ).T
    # Only neighbors and the fixed endpoint enter the contrasts.
    values = {}
    for i, w in enumerate(weights):
        for j in sorted({i - 1, i, i + 1, t - 1} & set(range(t))):
            m = w.matrix(weights[j])
            a, b = nu[j]
            ar, br = rotated[j]
            # Keep matrix-vector kernels identical when an unrelated axis is added.
            norm = m.square().sum()

            def gains(left, right, m=m, norm=norm):
                return torch.cat(
                    [
                        alignment(m, x.contiguous(), y.contiguous(), norm=norm)
                        for x, y in zip(
                            left.split(1, 1), right.split(1, 1), strict=True
                        )
                    ]
                )

            values[i, j] = torch.stack(
                [gains(a, b), gains(a, a), gains(b, b), gains(ar, br)]
            )
    credit = [
        shapley_credit(
            values[i, i], values[i - 1, i], values[i, i - 1], values[i - 1, i - 1]
        )
        for i in range(1, t)
    ]
    w, inputs = [torch.stack(v, 1) for v in zip(*credit, strict=True)]
    result = {
        "weight": w[0],
        "input": inputs[0],
        "half1": w[1],
        "half2": w[2],
        "placebo": w[3],
        "fixed_86": torch.asinh(
            torch.stack([values[i, t - 1][0] for i in range(t)])
        ).diff(dim=0),
    }
    prov = None
    if pair:
        if cfg.get("fixture"):
            from .pipeline import tiny_model

            pair = [
                fixture_write(tiny_model(role, device), key)
                for role in ("parent", "target")
            ]
        else:
            pair = [read_write(s, key, device, raw=cfg["raw"]) for s in pair]
        if rotations and hungarian:
            order = head_order(pair[0], weights[-1])
            pair = [ordered(w, order) for w in pair]
        prov = frozen_provenance(
            [weights[grid.index(n)] for n in (1, 12, 86)],
            *pair,
            raw[-1][0],
            names,
            (model, key),
        )
    return {
        "names": names,
        "valid": valid.cpu().tolist(),
        "head_order": [p.tolist() for p in orders] if rotations else None,
        "credits": {a: b.T.cpu().tolist() for a, b in result.items()},
        "rot": null.flatten(1).cpu().tolist(),
        "provenance": prov,
    }


def verify_stored_parent(cfg):
    """Compare learned tensors one at a time, without two resident language models."""
    from safetensors import safe_open

    from .models import FIXED_BUFFERS, tensors

    maps = []
    for spec in (cfg["parent"], cfg["step0"]):
        owners = tensors(snapshot(**spec), spec["repo"])
        maps.append({k: p for k, p in owners.items() if not k.endswith(FIXED_BUFFERS)})
    if not maps[0] or maps[0].keys() != maps[1].keys():
        raise ValueError("parent parameter sets differ")
    for name in maps[0]:
        with (
            safe_open(maps[0][name], framework="pt") as a,
            safe_open(maps[1][name], framework="pt") as b,
        ):
            if not torch.equal(a.get_tensor(name), b.get_tensor(name)):
                raise ValueError(f"stage step0 differs from parent at {name}")
    return True


def analyze_model(
    rows, grid, model, spec, path, fixture, device, save, head_matching, gate
):
    from .pipeline import configure, parent_verification

    post = spec["post_training"]
    cfg = configure(path, None if fixture else post["stage"])
    cfg.update(rows[grid[0]]["settings"], model=model, head_matching=head_matching)
    pair = None
    if post["same_run"]:
        if "step0" in cfg:
            save(model + "-parent", partial(verify_stored_parent, cfg))
        pair = (cfg.get("parent"), cfg.get("target"))
    scores, prov, obs, perm, rot, labels = [], {}, [], [], [], []
    validity = {}
    for key in rows[grid[0]]["sites"]:
        found = save(
            f"{model}-{key.replace('/', '-')}",
            partial(site_credits, rows, grid, key, cfg, pair, device),
        )
        names = found["names"]
        valid = torch.tensor(found["valid"])
        validity[key] = found["valid"]
        scores.append((valid.all(0), found["credits"]))
        prov[key] = found["provenance"]
        draws = torch.tensor(found["rot"], dtype=torch.double)
        for i, n in enumerate(grid):
            for j, name in enumerate(names):
                if not valid[i, j]:
                    continue
                row = rows[n]["sites"][key]["axes"][name]
                labels.append(f"{n}/{key}/{name}")
                obs.append(row["A"]["full"])
                perm.append(unpack_tensor(row["permutation"]))
                rot.append(draws[:, i * len(names) + j])
    p = (
        adjusted(
            torch.tensor(obs, dtype=torch.double),
            torch.stack(perm, 1),
            torch.stack(rot, 1),
        )
        if obs
        else torch.empty(0)
    )
    avg = {k: [] for k in scores[0][1]}
    support = {}
    for i, name in enumerate(names):
        kept = [s for mask, s in scores if mask[i]]
        support[name] = len(kept)
        for k, col in avg.items():
            col.append(
                torch.tensor([s[k][i] for s in kept], dtype=torch.double)
                .mean(0)
                .tolist()
                if kept
                else None
            )
    h = torch.tensor(
        [[z for line in avg.pop(k) if line for z in line] for k in ("half1", "half2")],
        dtype=torch.double,
    )
    reliability = (
        torch.corrcoef(h)[0, 1].item() if h.size(1) > 1 and h.std(1).min() > 0 else None
    )
    initial = 0 if "initial" in spec else grid[0]
    first = rows.get(initial, {})
    return {
        "axes": names,
        "credits": avg,
        "valid": validity,
        "support": support,
        "coverage_verified": all(support.get(a) for a in CONTENT),
        "split_half_reliability": reliability,
        "max_t": dict(zip(labels, p.tolist(), strict=True)),
        "Y": {name: [rows[n]["Y"][name] for n in grid] for name in CONTENT},
        "step_zero_alignment_certified": first.get("step_zero_alignment_certified")
        if initial == 0
        else None,
        "synthetic_haar_certified": first.get("synthetic_haar_certified", False),
        "certification_tier": first.get("certification_tier", "missing_initial"),
        "calibration_gate": gate,
        "head_matching": head_matching,
        "stage_training": first.get("stage_training"),
        "built_data": first.get("built_data", False),
        "step_zero_alignment": {
            k: {a: r["A"] for a, r in s["axes"].items()}
            for k, s in rows[0]["sites"].items()
        }
        if 0 in rows
        else None,
        "lineage": post,
        "lineage_mismatch_pre_vs_post": not post["same_run"],
        "parent_verification": parent_verification(cfg) if pair else None,
        "provenance": prov if pair else None,
    }


def panel_tests(models, families, grid):
    if (
        len(models) != 6
        or set(models) != set(families)
        or len(set(families.values())) != 3
    ):
        raise ValueError("all six models and three families required")
    if len(grid) == 3:
        return {}
    if any(
        not row.get("coverage_verified", True)
        or not set(CONTENT) <= set(row["axes"])
        or any(None in row["Y"][a] for a in CONTENT)
        for row in models.values()
    ):
        return {"status": "unresolved by this panel"}
    tests = {}
    for control, lag in (
        ("weight", 0),
        ("input", 0),
        ("placebo", 0),
        ("fixed_86", 0),
        ("weight", -1),
        ("weight", 1),
    ):
        dx, dy = {}, {}
        for m, row in models.items():
            indices = [row["axes"].index(name) for name in CONTENT]
            x = torch.tensor(
                [row["credits"][control][i] for i in indices], dtype=torch.double
            )
            y = torch.tensor([row["Y"][a] for a in CONTENT], dtype=torch.double).diff(
                dim=1
            )
            if x.shape != y.shape or x.size(1) != len(grid) - 1:
                raise ValueError("ragged trajectories")
            dx[m], dy[m] = lagged(x, y, lag)
        key = f"lag_{lag:+d}" if lag else control
        try:
            tests[key] = concept_test(dx, dy, families)
        except ValueError as e:
            if str(e) != "degenerate trajectory":
                raise
            tests[key] = {"status": "unresolved by this panel"}
    return tests


def statistical_test(models, tests, grid):
    weight = tests.get("weight", {})
    return bool(
        len(grid) >= 9
        and len(models) == 6
        and weight.get("holds_jointly")
        and weight.get("holds_in_each_model")
        and weight["intersection_union_p"] <= 0.05
        and all(
            tests.get(k, {}).get("holds_jointly") is False
            for k in ("placebo", "lag_-1")
        )
    )


def unmet_conditions(models, fixture):
    missing = ["fixture"] if fixture else []
    for model, row in models.items():
        gate = row.get("calibration_gate") or {}
        conditions = {
            "coverage_verified": row["coverage_verified"],
            "synthetic_haar_certified": row["synthetic_haar_certified"],
            "step_zero_alignment_certified": row["step_zero_alignment_certified"],
            "built_data": row["built_data"],
            "verified_training": (row.get("stage_training") or {}).get("coverage")
            == "verified",
            "sanity_passed": gate.get("passed"),
            "step_zero_certified": gate.get("step_zero_certified"),
            "detection_limit": all(
                (gate.get("detection_limit") or {}).get(n) is not None for n in CONTENT
            ),
            "identity_head_matching": row.get("head_matching", "identity")
            == "identity",
        }
        missing.extend(f"{model}/{k}" for k, passed in conditions.items() if not passed)
    return missing


def confirmatory(models, tests, grid, fixture):
    return statistical_test(models, tests, grid) and not unmet_conditions(
        models, fixture
    )


def current_gate(output, config, trace):
    """Rebind the measured data to the current initial weights and sanity result."""
    from types import SimpleNamespace

    from .pipeline import calibration_gate, configure

    cfg = configure(config)
    cfg.update(trace["settings"])
    if not cfg.get("fixture"):
        cfg["catalog"] = yaml.safe_load((config.parent / cfg["datasets"]).read_text())
    run = SimpleNamespace(output=output, device=trace["measurement_device"], head=None)
    return calibration_gate(run, cfg, trace["calibration_inputs"], required=False)


@torch.no_grad()
def analyze(args, code, fixture):
    from .pipeline import (
        code_hash,
        configure,
        scientific_config,
        shard,
        weight_identity,
    )

    path = TABLE if fixture else args.config
    table = schedule(path)
    if args.model:
        table = {**table, "models": {args.model: table["models"][args.model]}}
    grid, rows = load_traces(args.output, table, fixture, code_hash("trace"))
    keys = {}
    configs = {}
    gates = {}
    for m, spec in table["models"].items():
        config = args.config if fixture else path.parent / spec["config"]
        configs[m] = config
        gates[m] = current_gate(args.output, config, rows[m][grid[0]])
        inputs = [digest(rows[m][n]) for n in [0, *grid] if n in rows[m]]
        post = {}
        if spec["post_training"]["same_run"] and not fixture:
            cfg = configure(config, spec["post_training"]["stage"])
            post = {
                k: weight_identity(cfg[k])
                for k in ("parent", "step0", "target")
                if k in cfg
            }
        keys[m] = digest(
            [
                code,
                m,
                spec,
                grid,
                scientific_config(yaml.safe_load(config.read_text())),
                inputs,
                post,
                args.head_matching,
                gates[m],
            ]
        )

    def model_part(m):
        def save(label, fn):
            return shard(
                args.output / keys[m] / "parts" / f"{label}.json", label, keys[m], fn
            )

        return save(
            m,
            partial(
                analyze_model,
                rows[m],
                grid,
                m,
                table["models"][m],
                configs[m],
                fixture,
                args.device,
                save,
                args.head_matching,
                gates[m],
            ),
        )

    if args.model:
        m = args.model
        return {
            "path": str(args.output / keys[m] / "parts" / f"{m}.json"),
            "result": model_part(m),
        }
    key = digest([code, table, keys])

    def run():
        models = {m: model_part(m) for m in table["models"]}
        tests = panel_tests(
            models, {m: s["family"] for m, s in table["models"].items()}, grid
        )
        return {
            "grid": grid,
            "T": len(grid),
            "tier": {3: "A0", 6: "A", 9: "B", 12: "C"}[len(grid)],
            "status": grade(len(grid), True),
            "models": models,
            "tests": tests,
            "fixture": fixture,
            "joint_provenance_models": [
                m for m, r in models.items() if not r["lineage_mismatch_pre_vs_post"]
            ],
            "head_matching": args.head_matching,
            "statistical_test_passed": statistical_test(models, tests, grid),
            "unmet_certification_conditions": unmet_conditions(models, fixture),
            "confirmatory_test_passed": confirmatory(models, tests, grid, fixture),
            "claim": "none",
        }

    dest = args.output / key / "analyze-trajectories.json"
    return {"path": str(dest), "result": shard(dest, "analyze-trajectories", key, run)}
