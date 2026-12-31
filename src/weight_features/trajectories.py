"""Analysis on one fixed, complete six-model grid."""

import itertools
import json
from functools import partial

import torch

from .data import CONTENT, digest, unpack_tensor
from .models import stored_write
from .panelstats import (
    alignment,
    common_grid,
    concept_test,
    grade,
    lagged,
    provenance,
    shapley_credit,
)
from .sites import canonical, site_gauge, sites
from .spectral import band_range, fast_svd
from .trace import TABLE, WRITE_BANDS, adjusted, model_at, schedule, seed


def trace_path(root, name, n):
    return root / "trace" / name / f"{n}.json"


def load_traces(root, table, fixture, code):
    from .pipeline import shard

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
            obj = json.loads(path.read_text())
            row = shard(path, "trace", obj["fingerprint"], None)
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


def matrix_at(cfg, row, key, device):
    index, kind = key.split("/")
    if cfg.get("fixture"):
        model = model_at(cfg, row["point"], device)
        w = next(s.W_down for s in sites(model, kind) if s.name == key)
    else:
        spec = {
            "repo": row["repo"],
            **{k: row["point"][k] for k in ("step", "revision")},
        }
        w = stored_write(spec, int(index), kind).to(device=device, dtype=torch.float32)
    meta = row["sites"][key]
    if meta["scale"] is not None:
        w = w * unpack_tensor(meta["scale"]).to(w)
    gauge = unpack_tensor(meta["gauge"]).to(device) if meta["gauge"] else None
    return canonical(w, gauge)


def frozen_provenance(anchors, old, new, directions, names, key):
    """Freeze D1 endpoint contrasts projected onto post-training update read bands."""
    delta = canonical(new.W_down - old.W_down, site_gauge(old)).to(anchors[0])
    _, s, v = fast_svd(delta)
    bases = {}
    for band in WRITE_BANDS:
        lo, hi = band_range(len(s), min(delta.shape), band)
        q = v[:, lo:hi]
        for i, name in enumerate(names):
            r = q @ (q.T @ directions[:, i : i + 1])
            bases[f"{name}/{band}"] = r / r.norm() if r.norm() > 1e-12 else r[:, :0]
    return provenance(
        [b - a for a, b in itertools.pairwise(anchors)],
        bases,
        rng=torch.Generator(device=delta.device).manual_seed(seed("provenance", key)),
    )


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
    cell = [rows[n]["sites"][key]["axes"] for n in grid]
    names = sorted(cell[0])
    nu = torch.stack(
        [torch.stack([unpack_tensor(c[a]["nu"]) for a in names], 2) for c in cell]
    ).to(device=device, dtype=torch.double)
    nu = torch.nn.functional.normalize(nu, dim=2)
    t, _, d, k = nu.shape
    _, frame = torch.linalg.qr(nu.permute(2, 0, 1, 3).reshape(d, -1))
    frames = frame.reshape(len(frame), t, 2 * k).unbind(1)
    values, placebo, null, anchors = [], [], [], []
    for i, n in enumerate(grid):
        m = matrix_at(cfg, rows[n], key, device)
        if pair and n in (1, 12, 86):
            anchors.append(m)
        q, rot = shared_rotations(
            m, frames[i], cfg.get("rotation_draws", 1000), seed(key, cfg["seed"])
        )
        null.append(rot.cpu())
        x = nu.permute(1, 2, 0, 3).reshape(2, d, -1)
        a, b = x
        values.append(
            torch.stack(
                [alignment(m, a, b), alignment(m, a, a), alignment(m, b, b)]
            ).reshape(3, t, k)
        )
        ar, br = (q @ frame).reshape(d, t, 2, k).permute(2, 0, 1, 3).reshape(2, d, -1)
        placebo.append(alignment(m, ar, br).reshape(t, k))
    x, h1, h2 = torch.stack(values, 1)
    indices = torch.arange(1, t)

    def credit(x):
        i, j = indices, indices - 1
        return shapley_credit(x[i, i], x[j, i], x[i, j], x[j, j])

    w, inputs = credit(x)
    result = {
        "weight": w,
        "input": inputs,
        "placebo": credit(torch.stack(placebo))[0],
        "fixed_86": torch.asinh(x[:, -1]).diff(dim=0),
        "half1": credit(h1)[0],
        "half2": credit(h2)[0],
    }
    return {
        "names": names,
        "credits": {a: b.T.cpu().tolist() for a, b in result.items()},
        "rot": torch.cat(null, 1).tolist(),
        "provenance": frozen_provenance(anchors, *pair, nu[-1, 0], names, key)
        if pair
        else None,
    }


def analyze_model(rows, grid, model, spec, path, fixture, device, save):
    from .pipeline import checkpoints, configure, parent_verification

    post = spec["post_training"]
    cfg = configure(path, None if fixture else post["stage"])
    cfg.update(rows[grid[0]]["settings"])
    pairs = {}
    if post["same_run"]:
        parent, current = checkpoints(cfg, device)
        pairs = {
            a.name: (a, b)
            for a, b in zip(
                sites(parent, "down+o_proj"), sites(current, "down+o_proj"), strict=True
            )
        }
    scores, prov, obs, perm, rot, labels = [], {}, {}, [], [], []
    for key in rows[grid[0]]["sites"]:
        found = save(
            f"{model}-{key.replace('/', '-')}",
            partial(site_credits, rows, grid, key, cfg, pairs.get(key), device),
        )
        names = found["names"]
        scores.append(
            {
                k: torch.tensor(v, dtype=torch.double)
                for k, v in found["credits"].items()
            }
        )
        prov[key] = found["provenance"]
        rot.append(torch.tensor(found["rot"], dtype=torch.double))
        for n in grid:
            for name in names:
                row = rows[n]["sites"][key]["axes"][name]
                label = f"{n}/{key}/{name}"
                labels.append(label)
                obs[label] = row["A"]["full"]
                perm.append(unpack_tensor(row["permutation"]))
    p = adjusted(
        torch.tensor(list(obs.values()), dtype=torch.double),
        torch.stack(perm, 1),
        torch.cat(rot, 1),
    )
    avg = {k: torch.stack([x[k] for x in scores]).mean(0) for k in scores[0]}
    h = torch.stack([avg.pop(k).flatten() for k in ("half1", "half2")])
    reliability = torch.corrcoef(h)[0, 1].item() if h.std(1).min() > 0 else None
    initial = 0 if "initial" in spec else grid[0]
    return {
        "axes": names,
        "credits": {k: v.tolist() for k, v in avg.items()},
        "split_half_reliability": reliability,
        "max_t": dict(zip(labels, p.tolist(), strict=True)),
        "Y": {name: [rows[n]["Y"][name] for n in grid] for name in CONTENT},
        "haar_rotation_certified": initial in rows and rows[initial]["haar"]["passed"],
        "step_zero_alignment": {
            key: {a: r["A"] for a, r in s["axes"].items()}
            for key, s in rows[0]["sites"].items()
        }
        if 0 in rows
        else None,
        "lineage_mismatch_pre_vs_post": not post["same_run"],
        "parent_verification": parent_verification(cfg) if pairs else None,
        "provenance": prov if pairs else None,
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
            x = torch.tensor(row["credits"][control], dtype=torch.double)[indices]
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


@torch.no_grad()
def analyze(args, code, fixture):
    from .pipeline import code_hash, file_hash, shard

    path = TABLE if fixture else args.config
    table = schedule(path)
    grid, rows = load_traces(args.output, table, fixture, code_hash("trace"))
    inputs = {
        m: [digest(tr[n]) for n in [0, *grid] if n in tr] for m, tr in rows.items()
    }
    # Frozen post-training subspaces depend on the stage config as well as the grid.
    configs = {
        m: file_hash(args.config if fixture else path.parent / spec["config"])
        for m, spec in table["models"].items()
    }
    key = digest([code, table, inputs, configs, args.device])

    def save(label, fn):
        return shard(args.output / key / "parts" / f"{label}.json", label, key, fn)

    def run():
        models = {}
        for m, spec in table["models"].items():
            config = args.config if fixture else path.parent / spec["config"]
            models[m] = save(
                m,
                partial(
                    analyze_model,
                    rows[m],
                    grid,
                    m,
                    spec,
                    config,
                    fixture,
                    args.device,
                    save,
                ),
            )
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
            "confirmatory_test_passed": bool(
                not fixture
                and len(grid) >= 9
                and all(m["haar_rotation_certified"] for m in models.values())
                and tests["weight"].get("holds_jointly")
                and tests["weight"].get("holds_in_each_model")
                and tests["weight"]["intersection_union_p"] <= 0.05
            ),
            "claim": "none",
        }

    dest = args.output / key / "analyze-trajectories.json"
    return {"path": str(dest), "result": shard(dest, "analyze-trajectories", key, run)}
