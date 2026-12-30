"""Freeze edits on discovery/replication, calibrate, then score held-out items."""

from collections import defaultdict

import torch

from .data import CONTENT, REFUSAL, SPLITS, Panel, digest
from .evaluation import behavior, choice_scores
from .experiments import coordinates, draw_blocks, run_model
from .interventions import (
    dose_energy,
    dose_grid,
    edit,
    group_gate,
    joint_bootstrap,
    match_scale,
    prefix_mismatch,
    random_write,
    triad,
)
from .models import layers
from .spectral import stiefel, svd
from .subspaces import (
    content_contrast,
    fit,
    orthonormal,
    paired_contrast,
    population,
    remove_shared,
)

# About four times the largest tie error seen on small, cancelling panels.
TIE = 5e-5


def statistic(sample, name, y, shuffle=None):
    """Symmetric FP64 contrast, computed identically for data and null draws."""
    c = contrast(sample, name, y.double(), shuffle)
    return (c + c.T) / 2


def contrast(sample, name, y, shuffle):
    if name in CONTENT:
        domains = sample.domains
        tokens = sample.axis(name).tokens
        if shuffle is not None:
            domains = domains.clone()
            keep = population(domains, CONTENT.index(name))
            for t in tokens.unique():
                idx = torch.where((tokens == t) & keep)[0]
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


def direct(key, compute):
    return compute()


def null_blocks(cfg, label, seed, device, compute, save):
    for start in range(0, cfg["eval"], cfg["pool_block"]):

        def block(start=start):
            rng = torch.Generator(device=device).manual_seed(seed + start)
            return compute(rng, min(cfg["pool_block"], cfg["eval"] - start))

        yield from save(f"{label}-{start}", block)


def validate_component(model, index, spec, panels, name, cfg, comp, role, save, b=None):
    """Test the actual retained left basis against refits of the same rank."""
    layer = layers(model)[index]
    samples = [panels["content" if name in CONTENT else name, s] for s in SPLITS[:2]]
    m = comp.q.size(1)
    scale = spec.s.double().cpu()
    if b is None:
        x = coordinates(model, layer, samples[1:], [spec.v], cfg, None)[0][0][0][0]
        b = statistic(samples[1], name, x * scale)
    u = spec.u.double()

    def retained(q):
        """Trace target coordinates of a left basis as it is stored."""
        return (u.T @ q.double()).cpu()

    coords = retained(comp.q)
    trace = float((coords.T @ b @ coords).trace())

    def stiefel_block(rng, count):
        vs = [stiefel(*spec.v.shape, rng) for _ in range(count)]
        null = []
        for draw in draw_blocks(model, layer, samples, vs, cfg, None):
            a0, b0 = [
                statistic(p, name, x * scale)
                for p, (x, _) in zip(samples, draw, strict=True)
            ]
            q = u @ torch.linalg.eigh(a0).eigenvectors[:, -m:].to(u.device)
            # Null bases take the same QR and FP32 storage as the component.
            c0 = retained(orthonormal(q, q.new_empty(m, 0), 0.0, spec.u).q)
            null.append(float((c0.T @ b0 @ c0).trace()))
        return null

    seed = int(digest([cfg["seed"], index, name, "stiefel"])[:15], 16)
    label = f"stiefel-{role}-{index}-{name}-{m}"
    null = list(null_blocks(cfg, label, seed, spec.v.device, stiefel_block, save))
    threshold = torch.tensor(null, dtype=torch.double).quantile(0.95).item()
    # FP32 projections round differently with the block width. Traces can cancel,
    # so ties are judged against their largest possible value, m * ||b||_2.
    tol = TIE * m * torch.linalg.matrix_norm(b, 2).item()
    validated = trace > threshold + tol
    return {"trace": trace, "null95": threshold, "validated": validated}


def component(model, index, spec, panels, name, cfg, *, save=direct):
    """Rank from label permutations, then D2 trace compared with Stiefel fits."""
    empty = {"rank": 0, "validated": False}
    if not len(spec.s):
        return None, {**empty, "reason": "no update"}
    layer = layers(model)[index]
    samples = [panels["content" if name in CONTENT else name, s] for s in SPLITS[:2]]
    seed = int(digest([cfg["seed"], index, name])[:15], 16)
    observed = coordinates(model, layer, samples, [spec.v], cfg, None)[0][0]
    scale = spec.s.double().cpu()
    y = observed[0][0] * scale
    try:
        a = statistic(samples[0], name, y)
        b = statistic(samples[1], name, observed[1][0] * scale)
    except ValueError as exc:
        if str(exc) not in ("no matched tokens", "template missing a split"):
            raise
        return None, {**empty, "reason": str(exc)}

    def permutation(rng, count):
        return [
            torch.linalg.eigvalsh(statistic(samples[0], name, y, rng)).flip(0).tolist()
            for _ in range(count)
        ]

    label = f"permutation-current-{index}-{name}"
    eigen = list(null_blocks(cfg, label, seed, "cpu", permutation, save))
    comp = fit(spec, a, torch.tensor(eigen, dtype=torch.double))
    m = comp.q.size(1)
    if not m:
        return None, empty
    test = validate_component(
        model, index, spec, panels, name, cfg, comp, "current", save, b
    )
    return comp if test["validated"] else None, {"rank": m, "gap": comp.gap, **test}


def scorer(rows, tokenizer, names):
    """Return per-item probabilities or tied correctness on fixed choices."""
    items = defaultdict(list)
    for row in rows:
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
                    a, b = choice_scores(model, tokenizer, row["text"], row["answers"])
                    results.append(float(a > b) + 0.5 * float(a == b))
            if not results:
                raise ValueError(f"missing benchmark: {name}")
            values[name] = torch.tensor(results)
        return values

    return score


def fixture_score(
    model, *, gate=False, names=("math", "qa", "risk", "fluency", "code")
):
    device = next(model.parameters()).device
    ids = torch.arange(1, 51, device=device).view(10, 5)
    if gate:
        ids = ids.flip(1)
    logits = model(ids, use_cache=False).logits[:, -1]
    return {name: logits[:, j].sigmoid().cpu() for j, name in enumerate(names)}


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


def validate_retained(
    comp, info, parent, current, index, spec, panels, name, cfg, transplant, save
):
    """Record separate current, parent and final D2 decisions."""
    rank = comp.q.size(1)
    info["trimmed_rank"] = rank
    if not rank:
        info["validated"] = False
        return False
    # With unchanged rank remove_shared only rotates q within the same
    # span. The trace and the rank-matched null are exactly invariant.
    if rank == info["rank"] and (not transplant or "parent_validated" in info):
        return info["validated"]
    if rank < info["rank"]:
        check = validate_component(
            current, index, spec, panels, name, cfg, comp, "current", save
        )
        info["trimmed"] = check
        info["validated"] = check["validated"]
    if transplant:
        check = validate_component(
            parent, index, spec, panels, name, cfg, comp, "parent", save
        )
        info.update(
            parent_trace=check["trace"],
            parent_null95=check["null95"],
            parent_validated=check["validated"],
        )
        info["validated"] &= check["validated"]
    return info["validated"]


def calibrate_row(model, layer, cal, c, spec, cfg, seed, sign):
    """Freeze control directions and their achievable post-norm energy ranges."""
    y, z = read_calibration(model, layer, cal, cfg)
    delta = sign * c.apply(z)
    rng = torch.Generator(device=z.device).manual_seed(seed)
    controls = []
    ceiling = dose_energy(layer.mlp_post, y, delta).mean().item()
    for space, span in (("full", None), ("within", spec.u)):
        for draw in range(cfg["controls"]):
            ctrl = random_write(c, rng, span)
            mismatch = prefix_mismatch(c, ctrl, z)
            if mismatch > 1e-5 * max(1.0, delta.norm(dim=-1).max().item()):
                raise ArithmeticError("single-layer control changed read energy")
            move = sign * ctrl.apply(z)
            grid = None
            if layer.post:
                grid = dose_grid(
                    lambda a, move=move: (
                        dose_energy(layer.mlp_post, y, a * move).mean().item()
                    )
                )
                ceiling = min(ceiling, max(v for _, v in grid))
            controls.append((space, draw, ctrl, grid, mismatch))
    return ceiling, (c, y, z, delta, controls)


def intervene(
    parent,
    current,
    index,
    panels,
    cfg,
    score,
    *,
    gate_score,
    mode="ablate",
    save=direct,
):
    names = cfg["triad"]
    columns = [*names, "fluency", "code"]
    transplant = mode == "transplant"
    role = "parent" if transplant else "current"
    model = parent if transplant else current

    def evaluate(fn, m, identity):
        key = "scores-" + digest([mode, index, columns, identity])

        def compute():
            values = fn(m)
            return {k: values[k].tolist() for k in columns}

        values = save(key, compute)
        return {k: torch.tensor(values[k]) for k in columns}

    def screen(m, group):
        values = evaluate(gate_score, m, ["gate", "current", group])
        return {key: values[key].mean().item() for key in columns}

    gate = group_gate(current, parent, screen)
    report = {"mode": mode, "columns": columns, "gate": gate, "fit": {}}
    old, trained = layers(parent)[index], layers(current)[index]
    layer = old if transplant else trained
    spec = svd(trained.W_down if mode == "ablate" else trained.W_down - old.W_down)
    if not len(spec.s):
        return {**report, "rank": 0, "status": "no update"}
    comps = {}
    for name in names:
        if mode != "ablate" and not gate["eligible"][name]:
            report["fit"][name] = {"eligible": False, "validated": False}
            continue
        c, info = component(current, index, spec, panels, name, cfg, save=save)
        info["current_validated"] = info["validated"]
        report["fit"][name] = info
        if c is None:
            continue
        if transplant and not validate_retained(
            c, info, parent, current, index, spec, panels, name, cfg, True, save
        ):
            continue
        comps[name] = c
    frozen, ceilings = {}, {}
    sign = 1 if transplant else -1
    for name, c in comps.items():
        trimmed = remove_shared(c, [q for other, q in comps.items() if other != name])
        if not validate_retained(
            trimmed,
            report["fit"][name],
            parent,
            current,
            index,
            spec,
            panels,
            name,
            cfg,
            transplant,
            save,
        ):
            continue
        cal = panels["content" if name in CONTENT else name, "calibration"]
        if name in CONTENT:
            cal = Panel(
                [
                    x
                    for x, d in zip(cal.ids, cal.domains, strict=True)
                    if d == CONTENT.index(name)
                ]
            )
        seed = int(digest([cfg["seed"], index, name])[:15], 16)
        ceilings[name], frozen[name] = calibrate_row(
            model, layer, cal, trimmed, spec, cfg, seed, sign
        )
    if not frozen:
        return {**report, "status": "no validated component"}
    target = min(ceilings.values())
    if target <= 0:
        return {**report, "status": "zero energy"}
    # Freeze every working point before consulting any evaluation labels.
    betas = {}
    for name, (_, y, _, delta, _) in frozen.items():
        betas[name] = match_scale(
            lambda a, y=y, delta=delta: (
                dose_energy(layer.mlp_post, y, a * delta).mean().item()
            ),
            target,
            maximum=1.0,
        )

    opts = {"seed": cfg["seed"], "draws": cfg["bootstraps"], "transplant": transplant}
    grid = cfg.get("beta_grid", [0.0, 0.25, 0.5, 0.75, 1.0])
    if not grid or any(not 0 <= beta <= 1 for beta in grid):
        raise ValueError("invalid beta grid")
    baseline = evaluate(score, model, ["evaluation", role, "baseline"])
    report.update(beta_grid=grid, dose={})
    rows = {}
    for name, (c, y, z, delta, controls) in frozen.items():
        curve = []
        for beta in dict.fromkeys([*grid, betas[name]]):
            identity = ["evaluation", role, name, beta]
            energy = dose_energy(layer.mlp_post, y, beta * delta)
            requested = energy.mean().item()
            with edit(layer, c, beta, transplant=transplant):
                edited = evaluate(score, model, [*identity, "edit"])
            draws = defaultdict(list)
            errors, details = [], []
            for space, draw, ctrl, samples, mismatch in controls:
                move = sign * ctrl.apply(z)

                def control_energy(a, move=move, y=y):
                    return dose_energy(layer.mlp_post, y, a * move)

                # At fixed grid doses keep the requested edit, explicitly
                # marking any control capped at its attainable ceiling.
                alpha = beta
                matched = True
                if samples is not None:
                    ceiling = max(v for _, v in samples)
                    matched = requested <= ceiling + max(1e-12, 1e-4 * requested)
                    alpha = match_scale(
                        lambda a: control_energy(a).mean().item(),
                        min(requested, ceiling),
                        grid=samples,
                    )
                actual = control_energy(alpha)
                errors.extend([mismatch, (actual - energy).abs().max().item()])
                details.append(
                    {
                        "space": space,
                        "draw": draw,
                        "scale": alpha,
                        "energy": actual.mean().item(),
                        "matched": matched,
                    }
                )
                with edit(layer, ctrl, alpha, transplant=transplant):
                    draws[space].append(
                        evaluate(score, model, [*identity, space, draw, alpha])
                    )
            cells = {
                col: (
                    baseline[col],
                    edited[col],
                    *(
                        torch.stack([x[col] for x in draws[space]])
                        for space in ("full", "within")
                    ),
                )
                for col in columns
            }
            point = {
                "beta": beta,
                "energy": requested,
                "max_mismatch": max(errors),
                "controls": details,
            }
            if beta == betas[name]:
                rows[name] = cells
                report["dose"][name] = {**point, "curve": curve}
            if beta in grid:
                point["scores"] = summarize(cells, opts)
                curve.append(point)
    if len(rows) == 3:
        report["triad"] = triad(rows, names, **opts)
    else:
        report["partial"] = {
            name: summarize(cells, opts) for name, cells in rows.items()
        }
    return report


def summarize(cells, opts):
    return {
        col: {
            "full": joint_bootstrap(base, edit, full, **opts),
            "within": joint_bootstrap(base, edit, within, **opts),
        }
        for col, (base, edit, full, within) in cells.items()
    }
