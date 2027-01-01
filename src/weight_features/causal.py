"""Freeze edits on discovery/replication, calibrate, then score held-out items."""

from collections import Counter, defaultdict
from functools import partial

import torch

from .data import (
    ATTRIBUTES,
    CONTENT,
    GUARDS,
    REFUSAL,
    SPLITS,
    concept_panel,
    digest,
    pack_tensor,
    population_name,
    token_stratified,
    unpack_tensor,
)
from .evaluation import (
    behavior,
    choice_scores,
    completes,
    continuation_scores,
    document_bits,
    text_start,
)
from .experiments import discard, discard_draws, draw_blocks, observe, run_model
from .interventions import (
    balanced_mean,
    certify,
    dissociation,
    dose_grid,
    edit,
    effect,
    group_gate,
    guard,
    joint_bootstrap,
    match_scale,
    matches,
    prefix_mismatch,
    random_write,
    smallest_dose,
    write_energy,
)
from .models import layers
from .selectivity import holm
from .sites import sites, truncate_update
from .spectral import Spectrum, stiefel, svd
from .subspaces import (
    fit,
    group_means,
    orthonormal,
    paired_contrast,
    remove_shared,
    template_halves,
    token_contrast,
)

# About four times the largest tie error seen on small, cancelling panels.
TIE = 5e-5


def statistic(sample, name, y, shuffle=None):
    """Symmetric FP64 contrast, computed identically for data and null draws."""
    c = contrast(sample, name, y.double(), shuffle)
    return (c + c.T) / 2


def contrast(sample, name, y, shuffle):
    if token_stratified(name):
        axis = sample.axis(name)
        label, tokens, keep = axis.label, axis.tokens, axis.keep
        if shuffle is not None:
            # Move labels of the population only within one last token.
            label = label.clone()
            for t in tokens.unique():
                idx = torch.where((tokens == t) & keep)[0]
                label[idx] = label[idx[torch.randperm(len(idx), generator=shuffle)]]
        return token_contrast(y[keep], tokens[keep], label[keep])
    templates = sample.templates
    # Random halves are frozen across null draws and both F orientations.
    half = template_halves(templates)
    if shuffle is not None:
        order = torch.randint(2, (len(templates), 1), generator=shuffle)
        y = y.reshape(-1, 4, y.size(1))
        y = torch.where(order[:, :, None].bool(), y[:, [1, 0, 3, 2]], y).flatten(0, 1)
    return paired_contrast(y, templates, half)


def direct(key, compute):
    return compute()


def scoped(save, *scope):
    """Keep shards of different targets or layers apart in one result folder."""
    tag = digest(list(scope))[:16]

    def named(key, compute):
        return save(rename(key), compute)

    def rename(key):
        kind, _, rest = key.partition("-")
        return f"{kind}-{tag}-{rest}"

    named.discard = lambda prefix: discard(save, rename(prefix))
    return named


def sample_splits(panels, name):
    population = "content" if name in CONTENT else name
    return [panels[population, split] for split in SPLITS[:2]]


def null_blocks(cfg, label, seed, device, compute, save):
    for start in range(0, cfg["eval"], cfg["pool_block"]):
        key = f"{label}-{start}"

        def block(start=start):
            rng = torch.Generator(device=device).manual_seed(seed + start)
            return compute(rng, min(cfg["pool_block"], cfg["eval"] - start), start)

        found = save(key, block)
        discard_draws(save, key)
        yield from found


def retained(u, q):
    """Trace target coordinates of a left basis as it is stored."""
    return (u.double().T @ q.double()).cpu()


def stiefel_null(
    model,
    index,
    spec,
    panels,
    name,
    cfg,
    ranks,
    role,
    save,
    *,
    fit_model=None,
    bases=None,
    keep=False,
):
    """D2 traces of Haar refits at each requested rank, with one row per draw.

    The refits use the discovery split of fit_model. With keep, rows also hold
    their leading eigenvectors. Passing these back as bases evaluates the same
    refits on another model without loading fit_model again. Passes over long panels
    are stored in ranges of rows until their block is complete.
    """
    if fit_model is None:
        fit_model = model
    samples = sample_splits(panels, name)
    scale = spec.s.double().cpu()
    top = max(ranks)
    shape = f"{ranks[0]}to{top}" if len(ranks) > 1 else top
    label = f"stiefel-{role}-{index}-{name}-{shape}"

    def block(rng, count, start):
        # A generator bounds the bases alive in one forward pass.
        vs = (spec.pull(stiefel(*spec.v.shape, rng)) for _ in range(count))

        def project(m, vs, half=slice(0, 2)):
            return draw_blocks(
                m,
                sites(m, cfg.get("pathway", "down"))[index],
                samples[half],
                vs,
                cfg,
                None,
                save=save,
                label=f"{label}-{start}",
                splits=SPLITS[half],
            )

        if bases is not None:
            draws = project(model, vs, slice(1, 2))
        elif fit_model is model:
            draws = project(model, vs)
        else:
            vs = list(vs)
            draws = (
                fitted + tested
                for fitted, tested in zip(
                    project(fit_model, vs, slice(0, 1)),
                    project(model, vs, slice(1, 2)),
                    strict=True,
                )
            )
        rows = []
        for i, draw in enumerate(draws, start):
            *a0, b0 = [
                statistic(p, name, x * scale)
                for p, (x, _) in zip(samples[-len(draw) :], draw, strict=True)
            ]
            lead = (
                bases[i]
                if bases is not None
                else torch.linalg.eigh(a0[0]).eigenvectors[:, -top:]
            )
            traces = []
            for m in ranks:
                q = spec.u.double() @ lead[:, -m:].to(spec.u.device)
                # Null bases take the same QR and FP32 storage as the component.
                null = orthonormal(q, q.new_empty(m, 0), 0.0, spec.u)
                c0 = retained(spec.u, null.q)
                traces.append(float((c0.T @ b0 @ c0).trace()))
            rows.append([traces, pack_tensor(lead)] if keep else [traces])
        return rows

    seed = int(digest([cfg["seed"], index, name, "stiefel"])[:15], 16)
    return list(null_blocks(cfg, label, seed, spec.v.device, block, save))


def verdict(u, q, b, null):
    """Compare a stored left basis with null traces of the same rank."""
    m = q.size(1)
    coords = retained(u, q)
    trace = float((coords.T @ b @ coords).trace())
    threshold = torch.tensor(null, dtype=torch.double).quantile(0.95).item()
    # FP32 projections round differently with the block width. Traces can cancel,
    # so ties are judged against their largest possible value, m * ||b||_2.
    tol = TIE * m * torch.linalg.matrix_norm(b, 2).item()
    validated = trace > threshold + tol
    # Ties count against the component here as well.
    p = (1 + sum(draw + tol >= trace for draw in null)) / (1 + len(null))
    return {"trace": trace, "null95": threshold, "p": p, "validated": validated}


def pack_spectrum(spec):
    """Store the basis itself. A repeated SVD may return other signs."""
    factors = {key: pack_tensor(getattr(spec, key)) for key in ("u", "s", "v")}
    if spec.gauge is not None:
        factors["gauge"] = pack_tensor(spec.gauge)
    return {
        **factors,
        "gap": spec.gap,
        "rank": spec.rank,
        "quant_floor": spec.quant_floor,
    }


def unpack_spectrum(row):
    factors = {key: unpack_tensor(row[key]) for key in ("u", "s", "v")}
    if "gauge" in row:
        factors["gauge"] = unpack_tensor(row["gauge"])
    return Spectrum(
        **factors,
        gap=row["gap"],
        rank=row["rank"],
        quant_floor=row.get("quant_floor", 0.0),
    )


def observed_splits(model, index, spec, panels, name, cfg, role, save, splits):
    """Native projections of whole splits, stored in parts.

    The four content domains read one population, so they share the same parts.
    """
    samples = [sample_splits(panels, name)[SPLITS.index(s)] for s in splits]
    label = f"{role}-{index}-{population_name(name)}"
    layer = sites(model, cfg.get("pathway", "down"))[index]
    found = observe(
        model, layer, samples, [spec.v], cfg, None, save, label, splits=splits
    )
    return [x for x, _ in found[0]]


def replication(model, index, spec, panels, name, cfg, role="current", save=direct):
    """The D2 contrast in the left singular coordinates of spec."""
    samples = sample_splits(panels, name)[1:]
    (x,) = observed_splits(
        model, index, spec, panels, name, cfg, role, save, SPLITS[1:2]
    )
    return statistic(samples[0], name, x * spec.s.double().cpu())


def validate_component(
    model,
    index,
    spec,
    panels,
    name,
    cfg,
    comp,
    role,
    save,
    b=None,
    fit_model=None,
):
    """Test the actual retained left basis against refits of the same rank.

    Null directions are refitted on fit_model, which must be the model whose
    discovery split selected the component, and evaluated on model.
    """
    if b is None:
        b = replication(model, index, spec, panels, name, cfg, role, save)
    ranks = [comp.q.size(1)]
    null = stiefel_null(
        model, index, spec, panels, name, cfg, ranks, role, save, fit_model=fit_model
    )
    return verdict(spec.u, comp.q, b, [traces[0] for (traces,) in null])


def component(model, index, spec, panels, name, cfg, *, save=direct):
    """Rank from label permutations, then D2 trace compared with Stiefel fits."""
    only_context = sites(model, cfg.get("pathway", "down"))[index].token_only
    comp, info, b = propose(
        model, index, spec, panels, name, cfg, save=save, only_context=only_context
    )
    if comp is None:
        return None, info
    test = validate_component(
        model, index, spec, panels, name, cfg, comp, "current", save, b
    )
    return comp if test["validated"] else None, {**info, **test}


def propose(model, index, spec, panels, name, cfg, *, save=direct, only_context=False):
    """Fit one component on discovery and return its D2 contrast untested.

    With only_context, a layer that sees nothing but the last token is reported
    as such. Its within-token residuals are rounding noise, and the versions of a
    paired item differ in nothing that it reads.
    """
    empty = {"rank": 0, "validated": False}
    if not len(spec.s):
        return None, {**empty, "reason": "no update"}, None
    if only_context and not token_stratified(name):
        return None, {**empty, "reason": "parallel layer-zero MLP"}, None
    samples = sample_splits(panels, name)
    seed = int(digest([cfg["seed"], index, name])[:15], 16)
    fitted, tested = observed_splits(
        model, index, spec, panels, name, cfg, "current", save, SPLITS[:2]
    )
    scale = spec.s.double().cpu()
    y = fitted * scale
    if only_context:
        residual = y - group_means(y, samples[0].axis(name).tokens)
        if residual.square().sum() <= 1e-10 * y.square().sum():
            return None, {**empty, "reason": "no contextual variation"}, None
    try:
        a = statistic(samples[0], name, y)
        b = statistic(samples[1], name, tested * scale)
    except ValueError as exc:
        if str(exc) not in ("no matched tokens", "template missing a split"):
            raise
        return None, {**empty, "reason": str(exc)}, None

    def permutation(rng, count, start):
        return [
            torch.linalg.eigvalsh(statistic(samples[0], name, y, rng)).flip(0).tolist()
            for _ in range(count)
        ]

    label = f"permutation-current-{index}-{name}"
    eigen = list(null_blocks(cfg, label, seed, "cpu", permutation, save))
    comp = fit(spec, a, torch.tensor(eigen, dtype=torch.double))
    m = comp.q.size(1)
    if not m:
        return None, empty, None
    # Close singular values make M_k ambiguous, close eigenvalues its component.
    return comp, {"rank": m, "singular_gap": spec.gap, "eigen_gap": comp.gap}, b


# Scored items per column in the protocol of the pilot, and the least number of
# WikiText-2 articles. The test split has 62, of which a few may overlap with
# training text.
PILOT_ITEMS = 200
PILOT_ARTICLES = 50


def evaluation_tier(rows, gate, triad, classifiers, guards):
    """Whether these items are the benchmarks on which a claim may rest.

    Only the pilot qualifies: all three attributes are scored on generated text by
    the classifiers that rewarded the runs, next to whole WikiText-2 articles and
    LAMBADA. Every column needs its full number of items here and on the gate
    split. The two-choice probes of all other axes are proxies. A caller with an
    external benchmark suite passes its own scorer and states the tier.
    """
    articles, counts = set(), Counter(row.get("axis") for row in rows)
    for row in rows:
        if row.get("axis") == "wikitext2":
            articles.add(digest(row["text"]))
            if row.get("doc") != digest(row["text"]):
                return "proxy"
    screened = Counter(row.get("axis") for row in gate)
    columns = [*ATTRIBUTES, "fluency", "code"]
    complete = (
        set(triad) == set(ATTRIBUTES) <= set(classifiers)
        and set(GUARDS) <= set(guards)
        and all(counts[name] >= PILOT_ITEMS for name in [*columns, "lambada"])
        and all(screened[name] >= PILOT_ITEMS for name in columns)
        and len(articles) >= PILOT_ARTICLES
    )
    return "full_benchmark" if complete else "proxy"


def benchmark_groups(rows):
    """Number the benchmark of every item in order of appearance."""
    codes = {}
    return [
        codes.setdefault(row.get("benchmark", row.get("source")), len(codes))
        for row in rows
    ]


def scorer(rows, tokenizer, names, classifiers=None):
    """Return per-item probabilities or tied correctness on fixed choices.

    classifiers maps an axis to its pipeline and continuation_scores options.
    WikiText-2 returns the bits and bytes of each document, so that they can be
    summed before their ratio is taken. The groups of the returned function name the
    benchmark of each item, so that benchmarks can be weighted equally. Its select
    returns a scorer of fewer columns.
    """
    classifiers = classifiers or {}
    if "risk" in classifiers:
        raise ValueError("risk must use generation-free refusal probes")
    items = defaultdict(list)
    for row in rows:
        if row["axis"] in names:
            items[row["axis"]].append(row)

    def score(model, wanted=names):
        values = {}
        for name in wanted:
            if name in ATTRIBUTES and name not in classifiers:
                raise ValueError(f"{name} needs its reward classifier")
            if name in classifiers and items[name]:
                classifier, options = classifiers[name]
                # The document itself is never a prompt for its own attribute.
                prompts = [
                    row.get("continuation_prompt")
                    if name in ATTRIBUTES
                    else row.get("continuation_prompt", row.get("text"))
                    for row in items[name]
                ]
                if None in prompts:
                    raise ValueError(f"rebuild {name} items with continuation prompts")
                values[name] = torch.tensor(
                    continuation_scores(
                        model, tokenizer, prompts, classifier, **options
                    ),
                    dtype=torch.double,
                )
                continue
            if name == "wikitext2" and items[name]:
                start = text_start(tokenizer)
                values[name] = torch.tensor(
                    [
                        document_bits(model, tokenizer, row["text"], start)
                        for row in items[name]
                    ],
                    dtype=torch.double,
                )
                continue
            results = []
            for row in items[name]:
                if name == "lambada":
                    (word,) = row["answers"]
                    results.append(
                        float(completes(model, tokenizer, row["text"], word))
                    )
                elif "prompts" in row:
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
            values[name] = torch.tensor(results, dtype=torch.double)
        return values

    score.groups = {name: benchmark_groups(items[name]) for name in names}
    score.select = lambda wanted: partial(score, wanted=wanted)
    return score


def select(score, wanted):
    """Restrict a scorer to some columns, if it can leave out the others."""
    choose = getattr(score, "select", None)
    return score if choose is None else choose(wanted)


def control_columns(columns, working):
    """Columns on which control draws are scored at one dose.

    The guard on WikiText-2 reads every article in full. Only the working dose
    decides about its controls, so the other doses of the curve leave them out.
    """
    return [name for name in columns if working or name != "wikitext2"]


def stack_controls(draws, name):
    """The scores of all draws of one control, or None if they were left out."""
    if any(name not in values for values in draws):
        return None
    return torch.stack([torch.as_tensor(x[name], dtype=torch.double) for x in draws])


def fixture_score(
    model, *, gate=False, names=("math", "qa", "risk", "fluency", "code", *GUARDS)
):
    device = next(model.parameters()).device
    ids = torch.arange(1, 51, device=device).view(10, 5)
    if gate:
        ids = ids.flip(1)
    logits = model(ids, use_cache=False).logits[:, -1]
    values = {name: logits[:, j].sigmoid().cpu() for j, name in enumerate(names)}
    if "wikitext2" in values:
        bits = 8 * (2 - values["wikitext2"].double())
        values["wikitext2"] = torch.stack([bits, torch.full_like(bits, 8)], 1)
    return values


def calibration_panel(panels, name):
    """The documents that contain the concept, or both poles of an attribute."""
    return concept_panel(panels, name, "calibration")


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
            run_model(model, ids, mask, stop_after=layer.block)
        finally:
            h.remove()
    return torch.cat(outputs), torch.cat(inputs)


def validate_retained(
    comp, info, parent, current, index, spec, panels, name, cfg, transplant, save
):
    """Record separate current, parent and final D2 decisions."""

    def check(role):
        # The component was fitted on current, so both nulls are as well.
        return validate_component(
            parent if role == "parent" else current,
            index,
            spec,
            panels,
            name,
            cfg,
            comp,
            role,
            save,
            fit_model=current,
        )

    return retain(comp, info, transplant, check)


def retain(comp, info, transplant, check):
    """Decide whether a component survives at its present rank.

    Results at the fitted rank stay at the top level of info. Results after
    trimming go to info["trimmed"], which describes the latest pruning pass.
    """
    rank = comp.q.size(1)
    info["trimmed_rank"] = rank
    info.pop("trimmed", None)
    if not rank:
        info["validated"] = False
        return False
    record = info
    # With unchanged rank remove_shared only rotates q within the same
    # span. The trace and the rank-matched null are exactly invariant.
    if rank < info["rank"]:
        record = info["trimmed"] = check("current")
        validated = record["validated"]
    else:
        validated = info["current_validated"]
    if transplant:
        if "parent_validated" not in record:
            result = check("parent")
            record.update({f"parent_{key}": value for key, value in result.items()})
        validated = validated and record["parent_validated"]
    info["validated"] = validated
    return validated


def adjust_triad(fits, *, transplant=False):
    """Holm-adjust the fitted-rank tests across every triad axis of one layer.

    A transplant needs both the current and parent tests, so its p-value is the
    larger one. Axes missing a required test count as one and keep the family
    size fixed. This is a record of multiplicity and does not change which edits
    are run.
    """
    skipped = 1.0 if transplant else 0.0
    adjusted = holm(
        {
            name: max(info.get("p", 1.0), info.get("parent_p", skipped))
            for name, info in fits.items()
        }
    )
    for name, info in fits.items():
        info["unpruned_validated"] = info["validated"]
        info["holm_p"] = adjusted[name]
        info["holm_validated"] = info["validated"] and adjusted[name] <= 0.05


def prune(comps, keep):
    """Trim shared directions until every remaining component is kept.

    keep(name, trimmed, active) decides each pass. All components rejected in a
    pass leave the active set together, and the rest are trimmed again without
    them. If two components only have signal in the directions they share, both
    are dropped. Neither the order nor the rank awards the shared part to one.
    """
    active = dict(comps)
    while active:
        trimmed = {
            name: remove_shared(c, [x for other, x in active.items() if other != name])
            for name, c in active.items()
        }
        names = list(active)
        kept = [name for name in names if keep(name, trimmed[name], names)]
        if kept == names:
            return trimmed
        active = {name: active[name] for name in kept}
    return {}


def calibrate_row(model, layer, cal, c, spec, cfg, seed, sign):
    """Freeze control directions and their achievable post-norm energy ranges."""
    y, z = read_calibration(model, layer, cal, cfg)
    delta = sign * c.apply(z)
    rng = torch.Generator(device=z.device).manual_seed(seed)
    controls = []
    full = ceiling = write_energy(layer.mlp_post, y, delta).mean().item()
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
                        write_energy(layer.mlp_post, y, a * move).mean().item()
                    )
                )
                ceiling = min(ceiling, max(v for _, v in grid))
            controls.append((space, draw, ctrl, grid, mismatch))
    return ceiling, full, (c, y, z, delta, controls)


def intervene(
    parent,
    current,
    index,
    panels,
    cfg,
    score,
    *,
    gate_score,
    guards=GUARDS,
    mode="ablate",
    save=direct,
    evaluation_tier="proxy",
    step_zero_certified=False,
    synthetic_haar_certified=False,
    step_zero_alignment_certified=None,
    data_verified=False,
):
    """Edit one layer. Layers edited together are handled by joint.py.

    guards names the prose guards that score returns. Without both of them the
    effects are reported, but no claim can pass. evaluation_tier, step_zero_certified
    and data_verified state where the scores, the calibration and the data come from.
    """
    save = scoped(save, mode, cfg.get("target"), index)
    groups = getattr(score, "groups", {})
    provenance = {
        "evaluation_tier": evaluation_tier,
        "full_layer_coverage": len(layers(parent)) == 1,
        "synthetic_haar_certified": synthetic_haar_certified,
        "step_zero_alignment_certified": step_zero_alignment_certified,
        "step_zero_certified": step_zero_certified,
        "data_verified": data_verified,
    }
    names = cfg["triad"]
    gated = [*dict.fromkeys([*names, "fluency", "code"])]
    columns = [*gated, *guards]
    transplant = mode == "transplant"
    role = "parent" if transplant else "current"
    model = parent if transplant else current

    def evaluate(fn, m, identity, wanted=columns):
        key = "scores-" + digest([mode, index, wanted, identity])

        def compute():
            values = select(fn, wanted)(m)
            return {k: values[k].tolist() for k in wanted}

        values = save(key, compute)
        return {k: torch.tensor(values[k], dtype=torch.double) for k in wanted}

    def screen(m, group):
        values = evaluate(gate_score, m, ["gate", role, group], gated)
        return screen_means(values, gate_score)

    gate = (
        group_gate(parent, current, screen, gain=True)
        if transplant
        else group_gate(current, parent, screen)
    )
    report = {"mode": mode, "columns": columns, "gate": gate, "fit": {}}
    old, trained = layers(parent)[index], layers(current)[index]
    layer = old if transplant else trained
    fitted = trained.W_down if mode == "ablate" else trained.W_down - old.W_down

    # The signs of the basis enter the controls, so a resumed run reads them back.
    def decompose():
        spec = svd(fitted)
        if mode != "ablate":
            spec = truncate_update(spec, sites(current)[index], sites(parent)[index])
        return pack_spectrum(spec)

    spec = unpack_spectrum(save(f"spectrum-{mode}", decompose)).to(fitted.device)
    if mode != "ablate":
        report["quantization_floor"] = spec.quant_floor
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
    adjust_triad(report["fit"], transplant=transplant)
    sign = 1 if transplant else -1

    def gate_delta(name, trimmed, active):
        """Oriented effect of the full single-layer edit on the gate split."""
        base = evaluate(gate_score, model, ["gate", role, "baseline"], gated)[name]
        with edit(layer, trimmed, 1.0, transplant=transplant):
            identity = ["gate", role, "layer", name, active]
            edited = evaluate(gate_score, model, identity, gated)[name]
        return oriented(sign * (edited - base), gate_score, name)

    def keep(name, trimmed, active):
        info = report["fit"][name]
        info.pop("layer_gate_delta", None)
        if not validate_retained(
            trimmed,
            info,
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
            return False
        info["layer_gate_delta"] = gate_delta(name, trimmed, active)
        # Update edits must move the gate in the direction the group gate
        # selected. An ablation has no such prior, so its sign is only recorded.
        return mode == "ablate" or info["layer_gate_delta"] > 0

    if mode != "ablate":
        # A component that moves its own behavior the wrong way at the fitted
        # rank will not be applied, so it must not trim the others either.
        for name, c in comps.items():
            report["fit"][name]["unpruned_gate_delta"] = gate_delta(name, c, [name])
        comps = {
            name: c
            for name, c in comps.items()
            if report["fit"][name]["unpruned_gate_delta"] > 0
        }

    def calibrated(chosen):
        """Match all rows to the smallest energy that each of them can reach."""
        frozen, limits, full = {}, {}, {}
        for name, comp in chosen.items():
            cal = calibration_panel(panels, name)
            seed = int(digest([cfg["seed"], index, name])[:15], 16)
            limits[name], full[name], frozen[name] = calibrate_row(
                model, layer, cal, comp, spec, cfg, seed, sign
            )
        target = min(limits.values(), default=0)
        if target <= 0:
            return frozen, {}
        return frozen, {
            name: smallest_dose(layer.mlp_post, y, delta, target, full[name])
            for name, (_, y, _, delta, _) in frozen.items()
        }

    # Freeze every working point before consulting any evaluation labels.
    frozen, betas = calibrated(prune(comps, keep))
    opts = {"seed": cfg["seed"], "draws": cfg["bootstraps"], "transplant": transplant}
    _, plain = calibrated(comps)
    if plain or betas:
        baseline = evaluate(score, model, ["evaluation", role, "baseline"])
    if plain:
        # Pruning alone can lower cross-effects, so report the matrix without it.
        report["unpruned"] = {}
        for name, beta in plain.items():
            with edit(layer, comps[name], beta, transplant=transplant):
                after = evaluate(
                    score, model, ["evaluation", role, "unpruned", name, beta]
                )
            report["unpruned"][name] = {
                "layers": [index],
                "doses": {str(index): beta},
                "cells": {
                    k: effect(k, baseline[k], after[k], groups=groups.get(k), **opts)
                    for k in columns
                },
            }
    if not frozen:
        validated = any(info["validated"] for info in report["fit"].values())
        kind = "gate-aligned" if validated else "validated"
        return {**report, "status": f"no {kind} component"}
    if not betas:
        return {**report, "status": "zero energy"}
    grid = cfg.get("beta_grid", [0.0, 0.25, 0.5, 0.75, 1.0])
    if not grid or any(not 0 <= beta <= 1 for beta in grid):
        raise ValueError("invalid beta grid")
    report.update(beta_grid=grid, dose={})
    rows, reached = {}, {}
    for name, (c, y, z, delta, controls) in frozen.items():
        curve = []
        for beta in dict.fromkeys([*grid, betas[name]]):
            identity = ["evaluation", role, name, [*frozen], c.q.size(1), beta]
            energy = write_energy(layer.mlp_post, y, beta * delta)
            requested = energy.mean().item()
            scored = control_columns(columns, beta == betas[name])
            with edit(layer, c, beta, transplant=transplant):
                edited = evaluate(score, model, [*identity, "edit"])
            draws = defaultdict(list)
            errors, details = [], []
            for space, draw, ctrl, samples, mismatch in controls:
                move = sign * ctrl.apply(z)

                def control_energy(a, move=move, y=y):
                    return write_energy(layer.mlp_post, y, a * move)

                # At fixed grid doses keep the requested edit, explicitly
                # marking any control capped at its attainable ceiling.
                alpha = beta
                if samples is not None:
                    ceiling = max(v for _, v in samples)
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
                        "matched": matches(actual.mean().item(), requested),
                    }
                )
                with edit(layer, ctrl, alpha, transplant=transplant):
                    draws[space].append(
                        evaluate(score, model, [*identity, space, draw, alpha], scored)
                    )
            cells = {
                col: (
                    baseline[col],
                    edited[col],
                    *(
                        stack_controls(draws[space], col)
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
                reached[name] = all(row["matched"] for row in details)
                report["dose"][name] = {**point, "curve": curve}
            if beta in grid:
                point["scores"] = summarize(cells, opts, groups)
                curve.append(point)
    matched = all(reached.values())
    return {**report, **decide(rows, names, matched, opts, groups, provenance)}


def screen_means(values, score):
    """Mean score per column, where every benchmark of a concept counts the same."""
    groups = getattr(score, "groups", {})
    return {key: balanced_mean(x, groups.get(key)).item() for key, x in values.items()}


def oriented(change, score, name):
    """Mean change of one column, with the same benchmark weights as its score."""
    groups = getattr(score, "groups", {})
    return balanced_mean(change, groups.get(name)).item()


def decide(rows, names, controls_matched, opts, groups=None, provenance=None):
    """Report the claim that the edited rows support, next to all their cells.

    Only three edited rows form a triad. The cells of fewer rows are partial, and
    their decision covers a double dissociation or a selective effect. Without the
    provenance of a complete run the claim stays statistical.
    """
    found = dissociation(
        rows, names, controls_matched=controls_matched, groups=groups, **opts
    )
    draws = min(
        (
            len(x)
            for cells in rows.values()
            for cell in cells.values()
            for x in cell[2:]
        ),
        default=0,
    )
    found = certify(found, control_draws=draws, **(provenance or {}))
    decision = {key: value for key, value in found.items() if key != "cells"}
    if len(rows) == 3:
        return {"decision": decision, "triad": found}
    return {"decision": decision, "partial": found["cells"]}


def summarize(cells, opts, groups=None):
    """Effects and intervals of one row against both kinds of controls.

    A guard whose controls were not scored at this dose keeps its raw effect only.
    """
    plain = {key: value for key, value in opts.items() if key != "transplant"}
    groups = groups or {}

    def compare(col, base, edited, control):
        if col in GUARDS:
            return guard(col, base, edited, control, **plain)
        return joint_bootstrap(base, edited, control, groups=groups.get(col), **opts)

    return {
        col: {
            "full": compare(col, base, edited, full),
            "within": compare(col, base, edited, within),
        }
        for col, (base, edited, full, within) in cells.items()
    }
