"""Native forward experiments. Only projected coordinates survive a batch."""

import hashlib
from collections import defaultdict
from contextlib import nullcontext
from copy import deepcopy
from functools import cache, partial
from itertools import islice
from math import sqrt

import torch

from .capture import capture
from .data import (
    CONTENT,
    SPLITS,
    Panel,
    digest,
    pack_tensor,
    token_stratified,
    unpack_tensor,
)
from .models import Layer, Slot, bias, layers
from .readout import Discovery, contrast, nested_readout
from .selectivity import (
    INTERACTION_FLOOR,
    Calibration,
    Scores,
    bh,
    calibrate,
    eligible_nulls,
    holm,
    null_at_ceiling,
    plant,
    pvalues,
    step_zero,
)
from .shift import norm_split, residual_input
from .shift import split as split_write
from .spectral import (
    neuron_basis,
    noise_floor,
    ov_rounding_energy,
    overlap,
    stiefel,
    svd,
)
from .subspaces import (
    ledger,
    paired_contrast,
    rotation,
    template_halves,
    token_contrast,
)

STRENGTHS = (0.0, 0.25, 0.5, 0.75, 1.0)
# FP32 entries of the projections, and of the bases, that are alive at once.
PROJECTION_ENTRIES = 176 << 20
BASIS_ENTRIES = 256 << 20
# Rows of a forward pass that are stored as one unit. A whole pass over a deep
# layer of a 12B model can take longer than the process limit.
OBSERVED_ROWS = 2048
# Host memory for the hidden states that shift() carries from one model to another.
SHIFT_BYTES = 8 << 30


class _StopForward(Exception):
    """The target block has finished and its capture hooks have run."""


def run_model(model, ids, mask, attention=False, *, stop_after=None):
    def stop(*_):
        raise _StopForward

    # A split model embeds on its first device, whichever block is measured.
    device = next(model.parameters()).device
    ids, mask = ids.to(device), mask.to(device)
    hook = (
        stop_after.register_forward_hook(stop)
        if stop_after is not None
        else nullcontext()
    )
    with hook:
        try:
            # Use the backbone to avoid allocating logits over the vocabulary.
            model.base_model(
                ids, attention_mask=mask, use_cache=False, output_attentions=attention
            )
        except _StopForward:
            pass


def project(model, layer, panel, basis, cfg, head=None, *, moments=None):
    projected = torch.empty(len(panel.ids), basis.shape[1], dtype=torch.float32)
    sources = []
    offset = 0
    for ids, pos, mask in panel.batches(cfg["batch"], basis.device):

        def consume(kind, p, z, source, ids=ids, pos=pos):
            nonlocal offset
            if source is not None:
                sources.append(source.cpu())
            z = z.float().to(basis.device)
            if moments is not None:
                moments(offset, z)
            x = z @ basis
            if not torch.isfinite(x).all():
                raise FloatingPointError("nonfinite projection")
            projected[offset : offset + len(ids)].copy_(x)
            offset += len(ids)

        with capture(
            layer,
            ids,
            pos,
            consume,
            mask=mask,
            bos=model.config.bos_token_id,
            heads=[] if head is None else [head],
            mlp=head is None,
        ):
            run_model(model, ids, mask, head is not None, stop_after=layer.block)
    return projected, torch.cat(sources) if sources else None


def coordinates(model, layer, panels, matrices, cfg, head, *, moments=None):
    sizes = [m.shape[1] for m in matrices]
    basis = torch.cat(matrices, 1)
    projected = [
        project(model, layer, p, basis, cfg, head, moments=moments if i == 0 else None)
        for i, p in enumerate(panels)
    ]
    halves = [(x.split(sizes, 1), src) for x, src in projected]
    return [
        tuple((chunks[i], src) for chunks, src in halves) for i in range(len(sizes))
    ], moments


def range_rows(cfg):
    """Rows per stored range, which always ends between two batches."""
    return max(1, OBSERVED_ROWS // cfg["batch"]) * cfg["batch"]


def discard(save, prefix):
    """Delete stored units that a finished one replaces, if save() keeps any."""
    remove = getattr(save, "discard", None)
    if remove is not None:
        remove(prefix)


def basis_tag(basis):
    """Name a basis by its values. A repeated SVD may return other signs."""
    data = basis.detach().cpu().contiguous().numpy().tobytes()
    return hashlib.sha256(data).hexdigest()[:16]


def observe(
    model,
    layer,
    samples,
    matrices,
    cfg,
    head,
    save,
    label,
    *,
    moments=None,
    splits=SPLITS,
):
    """coordinates() in ranges of rows that save() stores one by one.

    An interrupted pass resumes at its first missing range. Ranges end between
    batches, so every row keeps the batch and the padding of an undivided pass.
    Only projections and the sums of moments are stored, never an activation.
    """
    sizes = [m.size(1) for m in matrices]
    basis = torch.cat(matrices, 1)
    tag = basis_tag(basis)
    step = range_rows(cfg)
    halves = []
    for half, (split, panel) in enumerate(zip(splits, samples, strict=False)):
        streamed = moments if half == 0 else None
        projected, sources = [], []
        for start in range(0, len(panel.ids), step):
            whole = len(panel.ids) <= step
            rows = panel if whole else Panel(panel.ids[start : start + step])

            def part(rows=rows, start=start, streamed=streamed):
                sums = None if streamed is None else streamed.blank()
                add = None if sums is None else lambda i, z: sums(start + i, z)
                x, source = project(model, layer, rows, basis, cfg, head, moments=add)
                return {
                    "x": pack_tensor(x),
                    "source": None if source is None else pack_tensor(source),
                    "moments": None if sums is None else sums.pack(),
                }

            found = save(f"observed-{label}-{split}-{start}-{tag}", part)
            projected.append(unpack_tensor(found["x"]))
            if found["source"] is not None:
                sources.append(unpack_tensor(found["source"]))
            if streamed is not None:
                streamed.add(found["moments"])
        halves.append(
            (
                torch.cat(projected).split(sizes, 1),
                torch.cat(sources) if sources else None,
            )
        )
    return [
        tuple((chunks[i], source) for chunks, source in halves)
        for i in range(len(sizes))
    ]


def draw_blocks(
    model, layer, samples, matrices, cfg, head, *, save=None, label="", splits=SPLITS
):
    """Keep at most 704 MiB per half or one indivisible rotation at a time.

    matrices may be a generator. Each block of bases is then drawn only when its
    forward pass is due, in the order of the generator. With save, a pass over more
    than one range of rows is stored in ranges, so that it can be resumed. The
    projections are large. The caller removes them with discard_draws() once the
    scores of the whole block are stored.
    """
    matrices = iter(matrices)
    first = next(matrices, None)
    if first is None:
        return
    rows = max(len(p.ids) for p in samples)
    chunk = max(
        1,
        min(
            PROJECTION_ENTRIES // (rows * first.size(1)),
            BASIS_ENTRIES // first.numel(),
        ),
    )
    ranged = save is not None and rows > range_rows(cfg)
    count = 0
    while first is not None:
        block = [first, *islice(matrices, chunk - 1)]
        first = None
        if ranged:
            name = f"{label}-draws{count}"
            draws = observe(
                model, layer, samples, block, cfg, head, save, name, splits=splits
            )
        else:
            draws = coordinates(model, layer, samples, block, cfg, head)[0]
        del block
        count += 1
        yield from draws
        first = next(matrices, None)


def discard_draws(save, label):
    """Remove what draw_blocks() stored for a block that is complete."""
    discard(save, f"observed-{label}-draws")


def spectrum(layer, head, *, nested=False):
    return (
        svd(layer.W_down, nested=nested)
        if head is None
        else svd(layer.ov(head), head_dim=layer.head_dim, nested=nested)
    )


def groups(cfg, panels):
    for population in ["content"] + [a for a in cfg["axes"] if a not in CONTENT]:
        names = (
            [a for a in cfg["axes"] if a in CONTENT]
            if population == "content"
            else [population]
        )
        if names:
            yield population, names, [panels[population, s] for s in SPLITS[:2]]


def axis_scores(samples, draw, name, n):
    return tuple(
        panel.axis(name, source).score(x, n)
        for panel, (x, source) in zip(samples, draw, strict=True)
    )


def achievable_bounds(samples, actual_sources, name, n):
    """Upper bounds on the positive-sign test statistic in each half."""
    bounds = []
    for sample, source in zip(samples, actual_sources, strict=True):
        axis = sample.axis(name, source)
        if axis.tokens is None:
            # The mean is bounded by the projection RMS. The centered part
            # has top-n mean at most sqrt(2J/n - 1) SDs (two cells per quad).
            cells = 2 * (len(axis.label) // 4)
            bounds.append(
                1 / INTERACTION_FLOOR + sqrt(cells / n - 1) if cells >= n else 0.0
            )
            continue
        pool = axis.pool()
        if pool is not None:
            found = [c[pool] for c, _ in axis.content_contrasts()]
            enough = int(pool.sum()) >= n
            bounds.append(
                min(c.topk(n).values.mean().item() for c in found) if enough else 0.0
            )
            continue
        contrasts = axis.content_contrasts()
        token, usable = next(contrasts)
        required = (n + 1) // 2
        if len(token) < n or int(usable.sum()) < required:
            bounds.append(0.0)
            continue
        # Reserve enough usable rows to satisfy token coverage, then fill
        # the remaining slots freely. OV cannot beat either marginal maximum.
        best = token.masked_fill(~usable, -torch.inf).topk(required)
        rest = token.index_fill(0, best.indices, -torch.inf).topk(n - required)
        upper = (best.values.sum() + rest.values.sum()) / n
        for adjusted, _ in contrasts:
            upper = torch.minimum(upper, adjusted.topk(n).values.mean())
        bounds.append(upper.item())
    return tuple(bounds)


def rotation_score(samples, draw, name, n):
    x = draw[0][0]
    if token_stratified(name):
        axis = samples[0].axis(name)
        keep = axis.keep
        try:
            c = token_contrast(x[keep], axis.tokens[keep], axis.label[keep])
        except ValueError as exc:
            if str(exc) != "no matched tokens":
                raise
            return None
        r = rotation(x, c)
    else:
        templates = samples[0].templates
        if templates is None:
            return None
        try:
            c = paired_contrast(x.double(), templates, template_halves(templates))
        except ValueError as exc:
            if str(exc) != "template missing a split":
                raise
            return None
        r = rotation(x, c.to(x))
    return axis_scores(samples, [(x @ r, src) for x, src in draw], name, n)


def pack(pair):
    if pair is None:
        return None
    return [
        [
            x.value.tolist(),
            x.eligible.tolist(),
            x.stat.tolist() if x.stat is not None else None,
        ]
        for x in pair
    ]


def unpack(pair):
    if pair is None:
        return None
    return tuple(
        Scores(
            torch.tensor(x, dtype=torch.double),
            torch.tensor(ok),
            None,
            None,
            stat=torch.tensor(stat, dtype=torch.double) if stat is not None else None,
        )
        for x, ok, stat in pair
    )


def matched_pool(pool, rank):
    """Take the same Haar prefix in both halves and both sign blocks."""
    if pool[0][0].value.numel() == 2 * rank:
        return pool

    def first(x):
        return x.reshape(2, -1)[:, :rank].contiguous().flatten()

    return [
        tuple(
            Scores(
                first(s.value),
                first(s.eligible),
                None,
                None,
                stat=first(s.stat) if s.stat is not None else None,
            )
            for s in pair
        )
        for pair in pool
    ]


def energy(sample, name, y):
    keep = sample.axis(name).keep
    return (y if keep is None else y[keep]).square().mean(0)


def layer0_interaction(panel, x):
    """Check matched read tokens before RMS normalization or top-N selection."""
    tokens = torch.tensor([row[-1] for row in panel.ids]).view(-1, 4)
    matched = (tokens == tokens[:, :1]).all(1)
    a, b, c, d = x.view(-1, 4, x.size(1))[matched].unbind(1)
    raw = (a - b) - (c - d)
    return {
        "matched": len(raw),
        "max_abs": raw.abs().max().item() if len(raw) else None,
    }


def measure(
    model,
    index,
    panels,
    cfg,
    *,
    head=None,
    alternative=None,
    sanity=False,
    save=None,
    label="initial",
    plants=False,
    spectra=None,
    readout=False,
):
    """Project a population once per bounded block of Stiefel draws."""
    unit = save or (lambda _, fn: fn())
    layer = layers(model)[index]
    weights = spectra or [spectrum(layer, head, nested=readout)]
    spec = weights[0]
    k = len(spec.s)
    if not k:
        return {
            name: {
                "rank": 0,
                "status": "zero rank",
                "gain": None,
                "plant": {"limit": None, "curve": {}},
            }
            for name in cfg["axes"]
        }, {}
    if alternative is not None and spectra is None:
        weights.append(spectrum(alternative, head))
        a, b = (x.W_down if head is None else x.ov(head) for x in (layer, alternative))
        weights.append(
            svd(a - b, head_dim=layer.head_dim if head is not None else None)
        )
    width = max(len(s.s) for s in weights)
    report = {}
    gates = {}
    for population, names, samples in groups(cfg, panels):
        if (
            not index
            and layer.parallel
            and head is None
            and not token_stratified(names[0])
        ):
            # This MLP only sees the current token. There is no contextual
            # interaction to calibrate, even when the panel varies read tokens.
            identity = {
                split: layer0_interaction(
                    sample, project(model, layer, sample, spec.v, cfg)[0]
                )
                for split, sample in zip(SPLITS[:2], samples, strict=True)
            }
            report[population] = {
                "status": "parallel layer-zero MLP",
                "layer0_interaction": identity,
                "gain": None,
                "plant": {"limit": None, "curve": {}},
            }
            continue
        moments = (
            Discovery(samples[0], names, spec.v, readout=readout)
            if not sanity
            else None
        )
        stored = f"{label}-{index}-{population}"
        observed = observe(
            model,
            layer,
            samples,
            [s.v for s in weights],
            cfg,
            head,
            unit,
            stored,
            moments=moments,
        )
        if not sanity and head is None:
            neurons = [
                neuron_basis(layer.W_down, moments.second[name])[:, :k]
                for name in names
            ]
            neuron_draws = observe(
                model, layer, samples, neurons, cfg, head, unit, f"{stored}-neurons"
            )
        n = cfg["n"]
        pools = defaultdict(list)
        rotated = defaultdict(list)
        null_energy = []
        seed = int(digest([cfg["seed"], index, head, population])[:15], 16)
        total = cfg["ref"] + cfg["eval"]
        for start in range(0, total, cfg["pool_block"]):
            key = f"{label}-{index}-{population}-{start}"

            def block(
                key=key,
                start=start,
                seed=seed,
                total=total,
                samples=samples,
                names=names,
                n=n,
                population=population,
            ):
                # A block has its own deterministic stream, so resuming skips QR too.
                rng = torch.Generator(device=spec.v.device).manual_seed(seed + start)
                matrices = (
                    stiefel(len(spec.v), width, rng)
                    for _ in range(min(cfg["pool_block"], total - start))
                )
                draws = draw_blocks(
                    model, layer, samples, matrices, cfg, head, save=unit, label=key
                )
                packed = []
                for i, draw in enumerate(draws, start):
                    scores = {
                        name: pack(axis_scores(samples, draw, name, n))
                        for name in names
                    }
                    draw = [(x[:, :k], src) for x, src in draw]
                    rot = (
                        {}
                        if sanity
                        else {
                            name: pack(rotation_score(samples, draw, name, n))
                            for name in names
                        }
                    )
                    stats = None
                    if not sanity and i >= cfg["ref"]:
                        y = draw[1][0] * spec.s.cpu()
                        stats = {
                            name: energy(samples[1], name, y).tolist() for name in names
                        }
                        if population == "content":
                            stats["global"] = ledger(
                                y, samples[1].axis(names[0]).tokens, samples[1].domains
                            )
                    packed.append((scores, rot, stats))
                return packed

            stored_block = unit(key, block)
            discard_draws(unit, key)
            for scores, rot, stats in stored_block:
                for name in names:
                    pools[name].append(unpack(scores[name]))
                    if not sanity:
                        rotated[name].append(unpack(rot[name]))
                if stats:
                    null_energy.append(stats)
        sources = [src for _, src in observed[0]]
        for name in names:
            ref = cfg["ref"]
            bounds = achievable_bounds(samples, sources, name, n)

            def compare(pair, rank=k, draws=pools[name], ref=ref, bounds=bounds):
                # All Haar columns share a marginal. Only the joint evaluation
                # statistic needs the observed rank, even for a rank-one update.
                return calibrate(
                    pair, draws[:ref], matched_pool(draws[ref:], rank), bounds=bounds
                )

            primary = axis_scores(samples, observed[0], name, n)
            result = compare(primary)
            gates[name] = result
            row = result.summary()
            for split, scores, panel, source in zip(
                SPLITS[:2], primary, samples, sources, strict=True
            ):
                row[split] = {
                    **panel.axis(name, source).counts(scores, n),
                    "raw": scores.raw.tolist(),
                    "contextual": scores.value.tolist(),
                    "coverage": scores.coverage.tolist(),
                    "eligible": scores.eligible.tolist(),
                }
                if scores.rare_source is not None:
                    row[split]["rare_source"] = scores.rare_source.tolist()
                if scores.stat is not None:
                    row[split]["stat"] = scores.stat.tolist()
            row["discovery"]["p"] = result.p.tolist() if result.decided else None
            row["replication"]["replicated"] = result.replicated.tolist()
            y = observed[0][1][0] * spec.s.cpu()
            row["energy"] = energy(samples[1], name, y).tolist()
            if not sanity:
                row["null_energy"] = (
                    torch.tensor([r[name] for r in null_energy]).mean(0).tolist()
                )
                if rotated[name][0] is not None:
                    row["rotated"] = calibrate(
                        rotation_score(samples, observed[0], name, n),
                        rotated[name][:ref],
                        rotated[name][ref:],
                        bounds=bounds,
                    ).summary()
                if head is None:
                    row["neurons"] = compare(
                        axis_scores(samples, neuron_draws[names.index(name)], name, n)
                    ).summary()
                if alternative is not None:
                    for j, key in enumerate(("other_weights", "update"), 1):
                        rank = len(weights[j].s)
                        if rank:
                            summary = compare(
                                axis_scores(samples, observed[j], name, n), rank
                            ).summary()
                        elif j == 1:
                            summary = {"status": "zero rank", "gain": None}
                        else:
                            summary = {"status": "no update"}
                        row[key] = {"rank": rank, **summary}
                if name in CONTENT:
                    obs = ledger(y, samples[1].axis(name).tokens, samples[1].domains)
                    row["global_content_ledger"] = {
                        key: [
                            v,
                            sum(r["global"][key] for r in null_energy)
                            / len(null_energy),
                        ]
                        for key, v in obs.items()
                    }
                if readout:
                    row["nested_readout"] = nested_readout(
                        spec,
                        layer.W_down if head is None else layer.ov(head),
                        result,
                        moments.fit[name],
                        samples[1].axis(name),
                        lambda basis, name=name, sample=samples[1], stored=stored: (
                            observe(
                                model,
                                layer,
                                [sample],
                                [basis],
                                cfg,
                                head,
                                unit,
                                f"{stored}-readout-{name}",
                                splits=SPLITS[1:2],
                            )[0][0][0]
                        ),
                        cfg["eval"],
                        int(digest([seed, name, "readout"])[:15], 16),
                    )
            if plants:
                cal = panels[population, "calibration"]
                row["plant"] = unit(
                    f"{label}-{index}-{name}-plant",
                    partial(
                        empirical_plant,
                        model,
                        layer,
                        spec,
                        cal,
                        name,
                        samples,
                        observed[0],
                        pools[name][:ref],
                        cfg,
                        seed,
                        head,
                        save=unit,
                        label=f"{label}-{index}-{name}",
                    ),
                )
                if sanity:
                    row["estimator_plant"] = unit(
                        f"{label}-{index}-{name}-estimator",
                        partial(
                            estimator_plant,
                            samples,
                            sources,
                            name,
                            k,
                            n,
                            seed,
                            ref_draws=ref,
                            actual_refs=pools[name][:ref],
                        ),
                    )
            report[name] = row
    return report, gates


def recovery(hits, trials):
    curve = {str(s): hits[s] / trials for s in STRENGTHS}
    limit = min((s for s in STRENGTHS if curve[str(s)] >= 0.8), default=None)
    return {"curve": curve, "limit": limit}


def split_calibration(cal):
    """Keep whole clusters and, for behaviors, whole wrappers and templates.

    The halves are balanced within domains, or within poles and genres.
    """
    behavioral = cal.domains is None and cal.poles is None
    count = len(cal.ids) // 4 if behavioral else len(cal.ids)
    clusters = cal.clusters if cal.clusters is not None else torch.arange(count)
    if behavioral and cal.templates is None:
        return Panel([]), Panel([])

    # A shared template or wrapper joins all of its clusters transitively.
    parent = list(range(count))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for keys in (clusters, cal.templates, cal.wrappers):
        if keys is not None:
            owners = {}
            for i, key in enumerate(keys.tolist()):
                parent[root(i)] = root(owners.setdefault(key, i))
    groups = defaultdict(list)
    for i in range(count):
        groups[root(i)].append(i)
    components = list(groups.values())
    if len(components) < 2:
        return Panel([]), Panel([])
    if behavioral:
        components.sort(key=lambda rows: cal.templates[rows].min().item())
    # Place large components first, balancing content within each domain.
    if behavioral:
        domains = [0] * count
    elif cal.poles is None:
        domains = cal.domains.tolist()
    else:
        genres = torch.zeros_like(cal.poles) if cal.groups is None else cal.groups
        domains = (2 * genres + cal.poles).tolist()
    balance = defaultdict(int)
    fit = torch.zeros(count, dtype=torch.bool)
    for rows in sorted(components, key=len, reverse=True):
        choose_fit = sum(balance[domains[i]] for i in rows) <= 0
        fit[rows] = choose_fit
        for i in rows:
            balance[domains[i]] += 1 if choose_fit else -1

    def subset(mask):
        selected = mask.repeat_interleave(4) if behavioral else mask

        def rows(values):
            return None if values is None else values[mask]

        return Panel(
            [cal.ids[i] for i in selected.nonzero().flatten().tolist()],
            domains=rows(cal.domains),
            templates=rows(cal.templates) if behavioral else None,
            clusters=clusters[mask],
            wrappers=rows(cal.wrappers),
            poles=rows(cal.poles),
            groups=rows(cal.groups),
            top_pool=cal.top_pool,
        )

    return subset(fit), subset(~fit)


def calibration_support(axis, n):
    kept = len(axis.label) if axis.keep is None else int(axis.keep.sum())
    if axis.tokens is None:
        return 2 * (kept // 4) >= n
    pool = axis.pool()
    if pool is not None:
        return int(pool.sum()) >= n
    return kept >= n and all(
        int(usable.sum()) >= (n + 1) // 2 for _, usable in axis.content_contrasts()
    )


def fit_signal(model, layer, basis, sample, name, cfg, head):
    """Stream a contrast and remove token and OV source means jointly."""
    source = None
    if head is not None and token_stratified(name):
        # Resolve source groups before accumulating their moments. No raw
        # activations need to survive a batch, even for a large OV panel.
        _, source = project(model, layer, sample, basis[:, :0], cfg, head)
        if source is None:
            return None
    axis = sample.axis(name, source)
    if not calibration_support(axis, cfg.get("n", 1)):
        return None
    labels = contrast(axis)
    signal = basis.new_zeros(len(basis))
    moments = []
    if token_stratified(name):
        keep = axis.keep
        if source is not None:
            labels[keep] = list(axis.content_contrasts())[-1][0].float()
        for key in (axis.tokens, source):
            if key is None:
                continue
            _, index, counts = torch.unique(
                key[keep], return_inverse=True, return_counts=True
            )
            groups = torch.zeros_like(key)
            groups[keep] = index
            totals = torch.zeros(len(counts), len(basis), dtype=torch.float32)
            moments.append((groups, counts, totals))
    labels = labels.to(basis)

    def add(offset, z):
        rows = slice(offset, offset + len(z))
        signal.add_(labels[rows] @ z)
        if moments:
            # Row order on CPU avoids nondeterministic CUDA atomics.
            valid = keep[rows]
            values = z.cpu()[valid]
            for groups, _, totals in moments:
                totals.index_add_(0, groups[rows][valid], values)

    project(model, layer, sample, basis[:, :0], cfg, head, moments=add)
    if moments:
        means = []
        for _, counts, totals in moments:
            totals = totals.to(basis)
            counts = counts.to(basis)[:, None]
            mean = totals.sum(0) / counts.sum()
            means.append((counts / counts.sum()).sqrt() * (totals / counts - mean))
        m = torch.cat(means)
        lam = 1e-2 * m.square().sum() / max(1, signal.numel())
        if lam > 0:
            gram = m @ m.T
            gram.diagonal().add_(lam)
            signal -= m.T @ torch.linalg.solve(gram, m @ signal)
    if not torch.isfinite(signal).all():
        raise FloatingPointError("nonfinite calibration contrast")
    return signal


def content_permutation_blocks(axis, clusters):
    """Group equal-sized document clusters within exact, unpooled strata."""
    kept = (
        range(len(axis.label))
        if axis.keep is None
        else torch.where(axis.keep)[0].tolist()
    )
    tokens = axis.tokens.tolist()
    sources = axis.source.tolist() if axis.source is not None else None
    documents = clusters.tolist() if clusters is not None else range(len(axis.label))
    groups = defaultdict(lambda: defaultdict(list))
    for i in kept:
        token, source = tokens[i], sources[i] if sources is not None else 0
        if token >= 0 and source >= 0:
            groups[token, source][documents[i]].append(i)
    for key in sorted(groups):
        sizes = defaultdict(list)
        for rows in groups[key].values():
            sizes[len(rows)].append(rows)
        for blocks in sizes.values():
            if len(blocks) > 1:
                rows = torch.tensor(blocks)
                labels = axis.label[rows]
                if labels.any() and not labels.all():
                    yield rows


def validate_signal(axis, x, n, seed, clusters=None):
    """Apply the same positive-sign detector to held-out and permuted rows."""
    obs = axis.score(x, n)
    score = obs.test_value[0].item()
    if not obs.eligible[0] or score <= 0:
        return False, score, 1.0
    rng = torch.Generator().manual_seed(seed)
    exact = False
    if axis.tokens is None:
        # Swap both alternatives together for every persona of the same claim.
        if clusters is None:
            clusters = torch.arange(len(x) // 4)
        ids, group = torch.unique(clusters, return_inverse=True)
        count = len(ids)
        exact = count <= 8
        if exact:
            swap = (
                torch.arange(1 << count) & (1 << torch.arange(count)[:, None])
            ).bool()
        else:
            swap = torch.randint(2, (count, 200), generator=rng).bool()
        quads = x.view(-1, 4, 1)
        permuted = torch.where(
            swap[group, None], quads[:, [1, 0, 3, 2]], quads
        ).flatten(0, 1)
    else:
        permuted = x.expand(-1, 200).clone()
        for rows in content_permutation_blocks(axis, clusters):
            order = torch.rand(len(rows), 200, generator=rng).argsort(0)
            permuted[rows] = x[rows, 0][order].transpose(1, 2)
    null = axis.score(permuted, n).test_value[: permuted.size(1)]
    # Identical columns tie even if batched reductions differ by a few ulps.
    ties_or_larger = (null >= score) | (permuted == x).all(0)
    correction = 0 if exact else 1
    val_p = (correction + int(ties_or_larger.sum())) / (correction + len(null))
    return val_p <= 0.01, score, val_p


def empirical_plant(
    model,
    layer,
    spec,
    cal,
    name,
    samples,
    observed,
    refs,
    cfg,
    seed,
    head=None,
    *,
    save=None,
    label="plant",
):
    """Plant only directions that generalize to the held-out calibration half.

    The fitted direction and all forward passes are units of their own.
    """
    save = save or (lambda _, fn: fn())
    fit, val = split_calibration(cal)
    insufficient = {
        "status": "insufficient_calibration",
        "separable": False,
        "limit": None,
        "curve": {},
    }
    n = cfg["n"]
    if not all(p.ids and calibration_support(p.axis(name), n) for p in (fit, val)):
        return insufficient

    def fitted():
        found = fit_signal(model, layer, spec.v, fit, name, cfg, head)
        return None if found is None else pack_tensor(found)

    signal = save(f"{label}-signal", fitted)
    if signal is None:
        return insufficient
    signal = unpack_tensor(signal).to(spec.v)
    separable, score, p = False, 0.0, 1.0
    norm = signal.norm()
    if norm > 0 or (head is not None and token_stratified(name)):
        unit = signal / norm if norm > 0 else signal
        (((x, src),),) = observe(
            model,
            layer,
            [val],
            [unit[:, None]],
            cfg,
            head,
            save,
            f"{label}-validation",
            splits=SPLITS[2:],
        )
        axis = val.axis(name, src)
        if (
            head is not None
            and token_stratified(name)
            and (src is None or not calibration_support(axis, n))
        ):
            return insufficient
        separable, score, p = validate_signal(axis, x, n, seed, val.clusters)
    result = {
        "status": "missed" if separable else "not_separable",
        "separable": separable,
        "val_score": score,
        "val_p": p,
        "limit": None,
        "curve": {},
    }
    if not separable:
        return result
    ref, cutoff, _ = eligible_nulls(refs, minimum=20)
    if cutoff is None:
        return result
    rng = torch.Generator(device=spec.v.device).manual_seed(seed + 999)
    trials = []
    for fraction in STRENGTHS:
        for index in range(20):
            j = index % spec.v.size(1)
            u = plant(spec.v, j, signal, fraction, rng)[:, j : j + 1].clone()
            trials.append((fraction, j, u))
    # The 100 trial columns take less room than one rotation, so one pass is enough.
    columns = [v for _, _, v in trials]
    draws = observe(model, layer, samples, columns, cfg, head, save, f"{label}-trials")
    hits = defaultdict(int)
    for (fraction, j, u), draw in zip(trials, draws, strict=True):
        # Apply the same Householder reflection to the observed projections.
        # Only one new column needs a forward pass for each trial.
        sign = 1 if spec.v[:, j] @ u[:, 0] >= 0 else -1
        h = spec.v[:, j] + sign * u[:, 0]
        coeff = ((2 / (h @ h)) * (h @ spec.v)).cpu()
        mixed = []
        for (x, src), (column, _) in zip(observed, draw, strict=True):
            moved = x - (x[:, j : j + 1] + sign * column) * coeff
            moved[:, j : j + 1] = column
            mixed.append((moved, src))
        a, b = axis_scores(samples, mixed, name, cfg["n"])
        selected = bh(pvalues(a, ref), eligible=a.eligible)
        good = selected & b.eligible & (b.test_value > cutoff)
        hits[fraction] += int(good[j] | good[j + spec.v.size(1)])
    result.update(recovery(hits, 20))
    if result["limit"] is not None:
        result["status"] = "resolved"
    return result


def estimator_plant(
    samples, sources, name, k, n, seed, *, ref_draws, actual_refs, repeats=100
):
    """Gaussian positive control on the observed tokens and sources, without forwards."""
    actual_ref, actual_cutoff, _ = eligible_nulls(actual_refs, minimum=20)
    if actual_cutoff is None:
        return {"limit": None, "curve": {}}
    bounds = achievable_bounds(samples, sources, name, n)
    if null_at_ceiling(actual_ref, actual_cutoff, bounds):
        return {"status": "null_at_ceiling", "limit": None, "curve": {}}
    rng = torch.Generator().manual_seed(int(digest([seed, name, "estimator"])[:15], 16))
    axes, signals = [], []
    for sample, src in zip(samples, sources, strict=True):
        axis = sample.axis(name, src)
        signal = contrast(axis).sign()
        if axis.source is not None:
            for _, usable in axis.content_contrasts():
                signal[axis.keep] *= usable
        if (signal > 0).sum() < n:
            return {"limit": None, "curve": {}}
        axes.append(axis)
        signals.append(signal[:, None])

    def gaussian(axis, draws):
        # Bound temporary projections and retain only the signed scores.
        width = max(1, (1 << 20) // (len(axis.label) * k))
        values, eligible, stats = [], [], []
        for start in range(0, draws, width):
            count = min(width, draws - start)
            x = torch.randn(len(axis.label), count * k, generator=rng)
            scores = axis.score(x, n)
            values.append(scores.value.view(2, count, k))
            eligible.append(scores.eligible.view(2, count, k))
            if scores.stat is not None:
                stats.append(scores.stat.view(2, count, k))
        return Scores(
            torch.cat(values, 1),
            torch.cat(eligible, 1),
            None,
            None,
            stat=torch.cat(stats, 1) if stats else None,
        )

    refs = tuple(gaussian(axis, ref_draws) for axis in axes)
    ref, cutoff, _ = eligible_nulls([refs], minimum=20)
    if cutoff is None:
        return {"limit": None, "curve": {}}
    # Reuse independent D1 background columns across strengths. D2 replication
    # depends only on the two signs of the planted column.
    background = gaussian(axes[0], repeats)
    p = pvalues(background, ref)
    noise = [torch.randn(len(a.label), repeats, generator=rng) for a in axes]
    shifts = [4 * x.std(0) * s for x, s in zip(noise, signals, strict=True)]
    hits = {}
    for strength in STRENGTHS:
        a, b = (
            axis.score(x + strength * shift, n)
            for axis, x, shift in zip(axes, noise, shifts, strict=True)
        )
        p[:, :, 0] = pvalues(a, ref).view(2, repeats)
        background.eligible[:, :, 0] = a.eligible.view(2, repeats)
        selected = torch.stack(
            [
                bh(prob.flatten(), eligible=ok.flatten()).view(2, k)[:, 0]
                for prob, ok in zip(
                    p.unbind(1), background.eligible.unbind(1), strict=True
                )
            ],
            1,
        )
        good = selected & (b.eligible & (b.test_value > cutoff)).view(2, repeats)
        hits[strength] = int(good.any(0).sum())
    return recovery(hits, repeats)


def sanity_layer(model, index, panels, cfg, save, head=None, *, spectrum_fn=None):
    """Compute one independent layer only on a cache miss."""

    def check():
        layer = layers(model)[index]
        report, gates = measure(
            model,
            index,
            panels,
            cfg,
            sanity=True,
            save=save,
            head=head,
            plants=not (index == 0 and layer.parallel and head is None),
            spectra=[spectrum_fn(index)] if spectrum_fn else None,
        )
        result = {
            k: {
                "metrics": g.metrics.tolist(),
                "null": g.null.tolist(),
                "eligibility": g.eligibility,
                "decided": g.decided,
                "plant": report[k].get("plant"),
                "estimator_plant": report[k].get("estimator_plant"),
                **{s: report[k][s] for s in SPLITS[:2]},
            }
            for k, g in gates.items()
        }
        result.update({k: r for k, r in report.items() if "layer0_interaction" in r})
        return result

    return save(f"layer-{index}", check)


def sanity(model, panels, cfg, save, head=None, *, spectrum_fn=None):
    by_axis = defaultdict(list)
    maximum = None
    interactions = {}
    missing, undecided, unmatched, eligibility = set(), set(), set(), {}
    plants, estimators = {}, {}
    blocks = layers(model)
    plant_layer = cfg.get("plant_layer", min(1, len(blocks) - 1))
    for index, layer in enumerate(blocks):
        result = sanity_layer(
            model, index, panels, cfg, save, head, spectrum_fn=spectrum_fn
        )
        if not result:
            return {
                "passed": False,
                "reason": "zero rank",
                "layer": index,
                "head": head,
            }
        for name, r in result.items():
            if "layer0_interaction" in r:
                interactions[name] = r["layer0_interaction"]
                for split, check in interactions[name].items():
                    if check["matched"]:
                        maximum = max(maximum or 0.0, check["max_abs"])
                    else:
                        unmatched.add(f"{name}/{split}")
                continue
            if r["plant"] is not None:
                plants.setdefault(str(index), {})[name] = r["plant"]
                estimators.setdefault(str(index), {})[name] = r["estimator_plant"]
            if token_stratified(name):
                for split in SPLITS[:2]:
                    if max(r[split]["coverage"]) < 0.5:
                        missing.add(f"{name}/{split}")
                    if not index and layer.parallel and head is None:
                        maximum = max(
                            maximum or 0.0, max(map(abs, r[split]["contextual"]))
                        )
                if not index and layer.parallel and head is None and len(blocks) > 1:
                    continue
            if not r["decided"]:
                undecided.add(name)
            eligibility.setdefault(name, []).append(r["eligibility"])
            by_axis[name].append(
                Calibration(
                    torch.tensor(r["metrics"], dtype=torch.double),
                    torch.tensor(r["null"], dtype=torch.double),
                    None,
                    None,
                    None,
                )
            )
    raw = step_zero(by_axis, cfg["seed"], raw=True)
    adjusted = step_zero(by_axis, cfg["seed"])
    global_adjusted = holm(raw)
    summary = plants.get(str(plant_layer), {})
    controls = estimators.get(str(plant_layer), {})
    limits = {name: row["limit"] for name, row in summary.items()}
    estimator_limits = {name: row["limit"] for name, row in controls.items()}
    return {
        "head": head,
        "p": raw,
        "holm": adjusted,
        "global_holm": global_adjusted,
        "layer0_identity": maximum,
        "layer0_interactions": interactions,
        # Without a quad on one token the identity was not tested at all.
        "layer0_unmatched": sorted(unmatched),
        "layer_zero_max": maximum,
        "missing_coverage": sorted(missing),
        "undecided": sorted(undecided),
        "null_eligibility": eligibility,
        "planted_by_layer": plants,
        "planted": summary,
        "detection_limit": limits,
        "estimator_planted_by_layer": estimators,
        "estimator_planted": controls,
        "estimator_limit": estimator_limits,
        "passed": min(global_adjusted.values(), default=1.0) > 0.01
        and not missing
        and not undecided
        and not unmatched
        and (
            maximum <= 1e-6
            if maximum is not None
            else head is not None or not blocks[0].parallel
        )
        and all(
            p["limit"] is not None
            for layer_controls in estimators.values()
            for p in layer_controls.values()
        )
        and not any(
            p.get("status") == "insufficient_calibration"
            for layer_plants in plants.values()
            for p in layer_plants.values()
        ),
    }


def shapley(cross):
    (g00, g01), (g10, g11) = cross
    if None in (g00, g01, g10, g11):
        return None, None
    return 0.5 * ((g11 - g01) + (g10 - g00)), 0.5 * ((g11 - g10) + (g01 - g00))


def head_rounding(layer, index, head):
    """Rounding energy of one released native OV, including output rescaling."""
    from .models import stored_write

    spec = getattr(layer.out, "_wf_checkpoint", None)
    if spec is None:
        o, v, _ = layer.factors(head)
        return ov_rounding_energy(o, v[None])
    h = layer.head_dim
    o = stored_write(spec, index, "o_proj")[:, head * h : (head + 1) * h]
    values = stored_write(spec, index, "value")
    if hasattr(layer.attn, "query_key_value"):
        v = values.reshape(layer.heads, 3, h, -1)[head, 2]
    else:
        groups = values.reshape(-1, h, values.size(1))
        v = groups[head // (layer.heads // len(groups))]
    return ov_rounding_energy(o, v[None]) * getattr(layer.out, "_wf_scale", 1.0) ** 2


def track(parent, current, index, panels, cfg, head, save=None, *, device=None):
    """Measure both checkpoints. With a device, only one of them occupies it."""
    old, new = layers(parent)[index], layers(current)[index]

    def write(layer):
        w = layer.W_down if head is None else layer.ov(head)
        return w if device is None else w.to(device)

    dim = None if head is None else new.head_dim
    before, after = write(old), write(new)
    prev = svd(before, head_dim=dim)
    curr = svd(after, head_dim=dim, nested=True)
    if head is None:
        from .sites import sites, update_floor

        floor = update_floor(sites(current)[index], sites(parent)[index])
    else:
        floor = noise_floor(
            sum(head_rounding(layer, index, head) for layer in (old, new)), after.shape
        )
    delta = svd(after - before, head_dim=dim, quant_floor=floor)
    del before, after
    slot = Slot(device)
    slot.use(parent)
    prev, curr, delta = [s.to(old.W_down.device) for s in (prev, curr, delta)]
    a, _ = measure(
        parent,
        index,
        panels,
        cfg,
        alternative=new,
        head=head,
        save=save,
        label="parent",
        spectra=[prev, curr, delta],
    )
    slot.use(current)
    prev, curr, delta = [s.to(new.W_down.device) for s in (prev, curr, delta)]
    b, _ = measure(
        current,
        index,
        panels,
        cfg,
        alternative=old,
        head=head,
        save=save,
        label="current",
        plants=True,
        spectra=[curr, prev, delta],
        readout=True,
    )
    slot.clear()
    for name, row in b.items():
        if "layer0_interaction" in row:
            for result in (row, a[name]):
                for check in result["layer0_interaction"].values():
                    if not check["matched"] or check["max_abs"] > 1e-6:
                        raise ValueError("parallel layer-zero check failed")
        if index == 0 and head is None and new.parallel and token_stratified(name):
            for result in (r[s] for r in (row, a[name]) for s in SPLITS[:2] if s in r):
                if (
                    max(map(abs, result["contextual"])) > 1e-6
                    or max(result["coverage"]) < 0.5
                ):
                    raise ValueError("parallel layer-zero check failed")
        row["cross"] = [
            [a[name]["gain"], row.get("other_weights", {}).get("gain")],
            [a[name].get("other_weights", {}).get("gain"), row["gain"]],
        ]
        row["shapley_weights"], row["shapley_input"] = shapley(row["cross"])
        row["detection_resolved"] = row["plant"]["limit"] is not None
        gains = (row["gain"], row["cross"][0][1])
        row["weight_gain_delta"] = gains[0] - gains[1] if None not in gains else None
        row["learned"] = row["weight_gain_delta"] if row["detection_resolved"] else None
    return {
        "axes": b,
        "overlap": overlap(prev, curr),
        "quantization_floor": floor,
        "update_rank": delta.rank,
    }


def replay(model, layer, ids, pos, mask, kind, h=None):
    writes = []

    def consume(k, p, z, source):
        writes.append(z)

    with (
        residual_input(layer, kind, override=h) as seen,
        capture(
            layer,
            ids,
            pos,
            consume,
            mask=mask,
            heads=[] if kind == "mlp" else None,
            mlp=kind == "mlp",
            verify=True,
        ),
    ):
        # Everything after the block is unrelated to its own write.
        run_model(model, ids, mask, kind == "ov", stop_after=layer.block)
    return seen[0], torch.cat(writes, dim=1)


def attention_span(layer):
    """Left singular space of concatenated OV, via its output Gram matrix."""
    gram = layer.W_down.new_zeros((layer.W_down.size(0),) * 2)
    for p in range(layer.heads):
        o, v, _ = layer.factors(p)
        gram.add_((o @ (v @ v.T)) @ o.T)
    k = max(2, round(0.1 * len(gram)))
    return torch.linalg.eigh(gram.double()).eigenvectors[:, -k:].to(gram)


def apply_ov(layer, z):
    """Never allocate a dense [width, heads * width] operator."""
    output = 0.0
    for p, x in enumerate(z.chunk(layer.heads, dim=1)):
        o, v, _ = layer.factors(p)
        output = output + (x @ v.T) @ o.T
    return output


def reuse_summary(sums):
    """The reuse rule on additive sums, of one layer or of several.

    Inner products are means per prefix. The two shares of energy inside the
    parent's span are ratios of sums, which cannot be averaged over layers.
    """
    baseline = sums["parent"]["projected"] / max(1e-30, sums["parent"]["energy"])
    orders = [
        {
            **{
                key: r[key] / sums["count"]
                for key in ("write", "routed", "norm", "total")
            },
            "parent_span": r["span"] / max(r["energy"], 1e-30),
        }
        for r in sums["orderings"]
    ]
    return {
        "parent_span": baseline,
        "orderings": orders,
        "reuse": all(
            t["routed"] > t["write"] and t["parent_span"] >= baseline for t in orders
        ),
    }


def stage_shift(rows):
    """Decide reuse once for a stage, from the raw sums of all its layers."""
    counts = {row["sums"]["count"] for row in rows}
    if len(counts) != 1:
        raise ValueError("layers of one stage need the same prefixes")

    def add(parts):
        return {key: sum(part[key] for part in parts) for key in parts[0]}

    sums = [row["sums"] for row in rows]
    total = {
        "count": counts.pop(),
        "parent": add([x["parent"] for x in sums]),
        "orderings": [
            add(parts) for parts in zip(*(x["orderings"] for x in sums), strict=True)
        ],
    }
    return {
        "max_error": max(row["max_error"] for row in rows),
        **reuse_summary(total),
        "sums": total,
    }


def shift_chunks(panel, size, width):
    """Group batches so that the hidden states of two models fit in SHIFT_BYTES."""
    chunks, room = [], 0
    for start in range(0, len(panel.ids), size):
        rows = panel.ids[start : start + size]
        need = 2 * 4 * width * len(rows) * max(map(len, rows))
        if not chunks or need > room:
            chunks.append([])
            room = SHIFT_BYTES
        chunks[-1].extend(rows)
        room -= need
    return [Panel(rows) for rows in chunks]


def shift(parent, current, index, panel, cfg, kind, *, device=None, save=None):
    """Split the change of one layer. Its reuse decision is not that of a stage.

    With a device, only one of the models occupies it. The parent runs first, then
    the current model, then the parent again on the inputs of the current one. What
    passes between them waits on the CPU. The sums of every chunk of batches are a
    unit of their own.
    """
    save = save or (lambda _, fn: fn())
    old, new = layers(parent)[index], layers(current)[index]
    slot = Slot(device)
    width = old.W_down.size(0)
    chunks = shift_chunks(panel, cfg["batch"], width)

    @cache
    def reference():
        """Both layers on one device, with the output span of the parent."""
        if device is None:
            pair = old, new
        else:
            # Copy them while the models are idle and not split over devices.
            slot.clear()
            pair = [Layer(deepcopy(x.block).to(device), x.heads) for x in (old, new)]
        u = svd(pair[0].W_down).u if kind == "mlp" else attention_span(pair[0])
        return *pair, u

    def measured(chunk):
        before, after, u = reference()
        batches = list(chunk.batches(cfg["batch"], "cpu"))

        def run(model, layer, inputs):
            """The hidden states before the layer and the inputs of its write."""
            slot.use(model)
            states, reads = [], []
            for batch, given in zip(batches, inputs, strict=True):
                h, z = replay(model, layer, *batch, kind, given)
                if given is None:
                    states.append(h if device is None else h.cpu())
                reads.append(z if device is None else z.cpu())
            return states, reads

        native = [None] * len(batches)
        h0, z0 = run(parent, old, native)
        ht, zt = run(current, new, native)
        _, rev = run(current, new, h0)
        del h0
        _, counter = run(parent, old, ht)
        rows = zip(z0, zt, counter, rev, strict=True)
        inputs = ([z.to(u.device) for z in row] for row in rows)
        return shift_sums(before, after, u, inputs, kind)

    parts = [
        save(f"shift-{index}-{i}", partial(measured, chunk))
        for i, chunk in enumerate(chunks)
    ]
    slot.clear()

    def add(rows):
        return {key: sum(row[key] for row in rows) for key in rows[0]}

    count = sum(part["count"] for part in parts)
    energies = add([part["energies"] for part in parts])
    sums = {
        "count": count,
        "parent": {
            "projected": energies.pop("projected"),
            "energy": energies.pop("parent"),
        },
        "orderings": [
            add(rows) for rows in zip(*(p["orderings"] for p in parts), strict=True)
        ],
    }
    summary = reuse_summary(sums)
    return {
        "max_error": max(part["max_error"] for part in parts),
        "layer_reuse": summary.pop("reuse"),
        **summary,
        "energies": {k: v / count for k, v in energies.items()},
        "sums": sums,
    }


def shift_sums(old, new, u, inputs, kind, *, consume=None):
    """Additive sums of one chunk. inputs yields z0, zt and both counterfactuals.

    counter is the input of the parent weights on the current residual stream, and
    rev that of the current weights on the residual stream of the parent.
    """
    from .shift import Shift

    if kind == "mlp":
        b0, bt = bias(old.down), bias(new.down)
        post0, postt = old.mlp_post, new.mlp_post

        def write(l, z):
            return z @ l.W_down.T
    else:
        b0, bt = old.attention_bias(), new.attention_bias()
        post0, postt = old.attn_post, new.attn_post
        write = apply_ov
    stats = [defaultdict(float) for _ in range(4)]
    count = 0
    max_error = 0.0
    energies = defaultdict(float)

    def energy(x):
        return x.square().sum(dtype=torch.float64).item()

    for z0, zt, counter, rev in inputs:
        linear = write(old, z0)
        y0, yt = linear + b0, write(new, zt) + bt
        received = post0(y0)
        delta = postt(yt) - received
        rho = (
            (yt.square().mean(-1, keepdim=True) + postt.variance_epsilon).sqrt()
            if old.post
            else 1.0
        )
        # U0 describes the linear write in pre-gain coordinates. Apply the
        # same per-example target scale to both energy ratios.
        baseline = linear / rho
        energies["parent"] += energy(baseline)
        energies["projected"] += energy(baseline @ u)
        count += len(z0)
        for i, (first, other) in enumerate(
            ((False, None), (False, rev), (True, None), (True, rev))
        ):
            if kind == "mlp":
                parts = split_write(
                    old.W_down,
                    new.W_down,
                    z0,
                    zt,
                    counter,
                    b0,
                    bt,
                    write_first=first,
                    z_new_on_old=other,
                )
            else:
                w = new if first else old
                z = z0 if first else zt
                read, upstream = (
                    (zt - counter, counter - z0)
                    if other is None
                    else (rev - z0, zt - rev)
                )
                parts = Shift(
                    write(new, z) - write(old, z),
                    write(w, read),
                    write(w, upstream),
                    (bt - b0).expand_as(yt),
                )
            pre_gain = (parts.read + parts.upstream) / rho
            extras = torch.zeros_like(delta)
            if old.post:
                parts, gain, scale = norm_split(
                    y0,
                    yt,
                    post0.weight,
                    postt.weight,
                    post0.variance_epsilon,
                    postt.variance_epsilon,
                    parts,
                )
                extras = gain + scale
                if i == 0:
                    energies["gain"] += energy(gain)
                    energies["scale"] += energy(scale)
            error = (delta - parts.total - extras).abs().max()
            if not torch.isfinite(error):
                raise FloatingPointError("nonfinite shift")
            max_error = max(max_error, error.item())
            if i == 0:
                for key, value in vars(parts).items():
                    energies[key] += energy(value)
            routed = parts.read + parts.upstream
            if consume is not None and i == 0:
                consume(routed, parts.write + parts.bias, extras)
            stats[i]["routed"] += (routed * delta).sum(dtype=torch.float64).item()
            stats[i]["write"] += (
                ((parts.write + parts.bias) * delta).sum(dtype=torch.float64).item()
            )
            # Changes of the post-norm gain and scale. Zero without a post-norm.
            stats[i]["norm"] += (extras * delta).sum(dtype=torch.float64).item()
            stats[i]["total"] += energy(delta)
            stats[i]["span"] += energy(pre_gain @ u)
            stats[i]["energy"] += energy(pre_gain)
    return {
        "count": count,
        "max_error": max_error,
        "energies": dict(energies),
        "orderings": [dict(r) for r in stats],
    }
