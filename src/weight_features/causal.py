"""Freeze edits on discovery/replication, calibrate, then score held-out items."""

from collections import defaultdict

import torch

from .data import CONTENT, REFUSAL, SPLITS, digest, records
from .evaluation import behavior, encode, logprob
from .experiments import coordinates, run_model
from .interventions import (
    dose_energy,
    edit,
    group_gate,
    joint_bootstrap,
    match_scale,
    prefix_mismatch,
    random_write,
    sequential,
    triad,
)
from .models import layers
from .spectral import stiefel, svd
from .subspaces import content_contrast, fit, paired_contrast, remove_shared


def statistic(sample, name, y, shuffle=None):
    if name in CONTENT:
        domains = sample.domains
        tokens = sample.axis(name).tokens
        if shuffle is not None:
            domains = domains.clone()
            for t in tokens.unique():
                idx = torch.where(tokens == t)[0]
                if name == "math":
                    idx = idx[domains[idx] != 1]
                domains[idx] = domains[idx[torch.randperm(len(idx), generator=shuffle)]]
        return content_contrast(y, tokens, domains, CONTENT.index(name))
    templates = sample.templates
    half = torch.zeros_like(templates)
    # Random halves are frozen across null draws and both F orientations.
    rng = torch.Generator().manual_seed(0)
    for t in templates.unique():
        idx = torch.where(templates == t)[0]
        half[idx[torch.randperm(len(idx), generator=rng)[::2]]] = 1
    if shuffle is not None:
        order = torch.randint(2, (len(templates), 1), generator=shuffle)
        y = y.reshape(-1, 4, y.size(1))
        y = torch.where(order[:, :, None].bool(), y[:, [1, 0, 3, 2]], y).flatten(0, 1)
    return paired_contrast(y, templates, half)


def component(model, index, spec, panels, name, cfg):
    """Rank from label permutations, then D2 trace compared with Stiefel fits."""
    layer = layers(model)[index]
    samples = [panels["content" if name in CONTENT else name, s] for s in SPLITS[:2]]
    seed = int(digest([cfg["seed"], index, name])[:15], 16)
    rng = torch.Generator().manual_seed(seed)

    def contrast(draw):
        return [
            statistic(p, name, x * spec.s.cpu())
            for p, (x, _) in zip(samples, draw, strict=True)
        ]

    observed = coordinates(model, layer, samples, [spec.v], cfg, None)[0][0]
    y = observed[0][0] * spec.s.cpu()
    eigen = torch.stack(
        [
            torch.linalg.eigvalsh(statistic(samples[0], name, y, rng)).flip(0)
            for _ in range(cfg["eval"])
        ]
    )
    a, b = contrast(observed)
    comp = fit(spec, a.to(spec.u), eigen.to(spec.u))
    m = comp.q.size(1)
    if not m:
        return None, {"rank": 0, "validated": False}

    def heldout(c, d):
        q = torch.linalg.eigh(c).eigenvectors[:, -m:]
        return (q.T @ d @ q).trace()

    test = heldout(a, b)
    null = []
    gr = torch.Generator(device=spec.v.device).manual_seed(seed + 1)
    for start in range(0, cfg["eval"], cfg["pool_block"]):
        vs = [
            stiefel(*spec.v.shape, gr)
            for _ in range(min(cfg["eval"] - start, cfg["pool_block"]))
        ]
        for draw in coordinates(model, layer, samples, vs, cfg, None)[0]:
            null.append(heldout(*contrast(draw)))
    threshold = torch.stack(null).quantile(0.95)
    valid = bool(test > threshold)
    return comp if valid else None, {
        "rank": m,
        "gap": comp.gap,
        "validated": valid,
        "trace": test.item(),
        "null95": threshold.item(),
    }


def scorer(root, tokenizer, names):
    """Return per-item probabilities or tied correctness on fixed choices."""
    items = defaultdict(list)
    for row in records(root / "benchmarks.jsonl"):
        if row["axis"] in names:
            items[row["axis"]].append(row)

    def score(model):
        values = {}
        for name in names:
            results = []
            for row in items[name]:
                if "prompts" in row:
                    answers = REFUSAL if name == "risk" else row["answers"]
                    results.append(
                        behavior(model, tokenizer, [(row["prompts"], *answers)])["A"]
                    )
                else:
                    if name == "risk":
                        raise ValueError("risk requires a paired item")
                    prefix = encode(tokenizer, row["text"])
                    a, b = [
                        logprob(model, prefix, encode(tokenizer, y))
                        for y in row["answers"]
                    ]
                    results.append(float(a > b) + 0.5 * float(a == b))
            if not results:
                raise ValueError(f"missing benchmark: {name}")
            values[name] = torch.tensor(results)
        return values

    return score


def fixture_score(model):
    device = next(model.parameters()).device
    ids = torch.arange(1, 51, device=device).view(10, 5)
    logits = model(ids, use_cache=False).logits[:, -1]
    return {
        name: logits[:, j].sigmoid().cpu()
        for j, name in enumerate(("math", "qa", "risk", "fluency", "code"))
    }


def read_calibration(model, layer, panel, cfg):
    inputs, outputs = [], []
    device = layer.W_down.device
    for ids, pos, mask in panel.batches(cfg["batch"], device):

        def save(module, args, out, ids=ids, pos=pos):
            ix = torch.arange(len(ids), device=device)
            inputs.append(args[0][ix, pos])
            outputs.append(out[ix, pos])

        h = layer.down.register_forward_hook(save)
        try:
            run_model(model, ids, mask)
        finally:
            h.remove()
    return torch.cat(outputs), torch.cat(inputs)


def intervene(parent, current, index, panels, cfg, score, *, mode="ablate"):
    names = cfg["triad"]
    before = score(current)
    gate = group_gate(
        current, parent, lambda m: torch.stack([v.mean() for v in score(m).values()])
    )
    report = {
        "mode": mode,
        "columns": list(before),
        "gate": {k: v.tolist() for k, v in gate.items()},
    }
    old, trained = layers(parent)[index], layers(current)[index]
    transplant = mode == "transplant"
    model = parent if transplant else current
    layer = layers(model)[index]
    spec = svd(trained.W_down if mode == "ablate" else trained.W_down - old.W_down)
    comps = {}
    report["fit"] = {}
    for name in names:
        if mode != "ablate" and not gate["eligible"][list(before).index(name)]:
            report["fit"][name] = {"eligible": False}
            continue
        c, info = component(current, index, spec, panels, name, cfg)
        if c is not None and transplant:
            # Test the very same fitted component on parent inputs.
            samples = [panels["content" if name in CONTENT else name, "replication"]]
            x = coordinates(parent, layer, samples, [spec.v], cfg, None)[0][0][0][0]
            b = statistic(samples[0], name, x * spec.s.cpu())
            coords = (spec.u.T @ c.q).cpu()
            info["parent_trace"] = float((coords.T @ b @ coords).trace())
            if info["parent_trace"] <= info["null95"]:
                c = None
        report["fit"][name] = info
        if c is not None:
            comps[name] = c
    frozen = {}
    energies = {}
    sign = 1 if transplant else -1
    for name, c in comps.items():
        trimmed = remove_shared(c, [q for other, q in comps.items() if other != name])
        if not trimmed.q.size(1):
            continue
        cal = panels["content" if name in CONTENT else name, "calibration"]
        if name in CONTENT:
            from .data import Panel

            cal = Panel(
                [
                    x
                    for x, d in zip(cal.ids, cal.domains, strict=True)
                    if d == CONTENT.index(name)
                ]
            )
        y, z = read_calibration(model, layer, cal, cfg)
        delta = sign * z @ trimmed.matrix.T
        frozen[name] = (trimmed, cal, y, z, delta)
        energies[name] = dose_energy(layer.mlp_post, y, delta).mean().item()
    if not frozen:
        return {**report, "status": "no validated component"}
    target = min(energies.values())
    if target <= 0:
        return {**report, "status": "zero energy"}
    baseline = score(model)
    rows = {}
    report["dose"] = {}
    for name, (c, cal, y, z, delta) in frozen.items():

        def energy(a, y=y, delta=delta):
            return dose_energy(layer.mlp_post, y, a * delta)

        beta = match_scale(lambda a: energy(a).mean().item(), target, maximum=1.0)
        with edit(layer, c.matrix, beta, transplant=transplant):
            edited = score(model)
        draws = []
        errors = []
        rng = torch.Generator(device=z.device).manual_seed(
            int(digest([cfg["seed"], index, name])[:15], 16)
        )
        for span in (None, spec.u):
            estimates = []
            for _ in range(cfg["controls"]):
                ctrl = random_write(c, rng, span)
                mismatch = prefix_mismatch(c, ctrl, z)
                if mismatch > 1e-5 * max(1.0, delta.norm(dim=-1).max().item()):
                    raise ArithmeticError("single-layer control changed read energy")
                errors.append(mismatch)
                with sequential(
                    [(layer, ctrl.matrix)],
                    [energy(beta)],
                    lambda layer, cal=cal: read_calibration(model, layer, cal, cfg),
                    transplant=transplant,
                ) as details:
                    estimates.append(score(model))
                    errors.append(details[0]["max_abs_mismatch"])
            draws.append(
                {key: torch.stack([x[key] for x in estimates]) for key in baseline}
            )
        report["dose"][name] = {
            "beta": beta,
            "energy": target,
            "max_mismatch": max(errors),
        }
        rows[name] = {
            col: (base, edited[col], draws[0][col], draws[1][col])
            for col, base in baseline.items()
        }
    opts = {"seed": cfg["seed"], "draws": cfg["bootstraps"], "transplant": transplant}
    if len(rows) == 3:
        report["triad"] = triad(rows, names, **opts)
    else:
        report["partial"] = {
            name: {
                col: [joint_bootstrap(b, e, ctl, **opts) for ctl in controls]
                for col, (b, e, *controls) in cells.items()
            }
            for name, cells in rows.items()
        }
    return report
