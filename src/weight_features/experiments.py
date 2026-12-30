"""Native forward experiments. Only projected coordinates survive a batch."""

from collections import defaultdict
from functools import partial

import torch

from .capture import capture
from .data import CONTENT, SPLITS, digest
from .models import bias, layers
from .selectivity import (
    Calibration,
    Scores,
    bh,
    calibrate,
    eligible_nulls,
    holm,
    kappa,
    plant,
    pvalues,
    step_zero,
)
from .shift import norm_split, residual_input
from .shift import split as split_write
from .spectral import neuron_basis, overlap, stiefel, svd
from .subspaces import content_contrast, ledger, rotation


def run_model(model, ids, mask, attention=False):
    # Use the backbone to avoid allocating logits over the entire vocabulary.
    model.base_model(
        ids, attention_mask=mask, use_cache=False, output_attentions=attention
    )


def project(model, layer, panel, basis, cfg, head=None):
    projected = torch.empty(len(panel.ids), basis.shape[1], dtype=torch.float32)
    sources = []
    second = 0.0
    offset = 0
    for ids, pos, mask in panel.batches(cfg["batch"], basis.device):

        def consume(kind, p, z, source, ids=ids, pos=pos):
            nonlocal second, offset
            if source is not None:
                sources.append(source.cpu())
            second = second + z.square().sum(0)
            x = z.float() @ basis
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
            run_model(model, ids, mask, head is not None)
    return (
        projected,
        torch.cat(sources) if sources else None,
        second / len(panel.ids),
    )


def coordinates(model, layer, panels, matrices, cfg, head):
    sizes = [m.shape[1] for m in matrices]
    basis = torch.cat(matrices, 1)
    projected = [project(model, layer, p, basis, cfg, head) for p in panels]
    halves = [(x.split(sizes, 1), src, second) for x, src, second in projected]
    return [
        tuple((chunks[i], src) for chunks, src, _ in halves) for i in range(len(sizes))
    ], halves[0][2]


def draw_blocks(model, layer, samples, matrices, cfg, head):
    """Keep at most 32 MiB per half or one indivisible rotation at a time."""
    rows = max(len(p.ids) for p in samples)
    width = matrices[0].size(1)
    chunk = max(1, (8 << 20) // (rows * width))
    for start in range(0, len(matrices), chunk):
        yield from coordinates(
            model, layer, samples, matrices[start : start + chunk], cfg, head
        )[0]


def spectrum(layer, head):
    return (
        svd(layer.W_down)
        if head is None
        else svd(layer.ov(head), head_dim=layer.head_dim)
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


def rotation_score(samples, draw, name, n):
    x = draw[0][0]
    if name in CONTENT:
        p = samples[0]
        try:
            c = content_contrast(x, p.axis(name).tokens, p.domains, CONTENT.index(name))
        except ValueError as exc:
            if str(exc) != "no matched tokens":
                raise
            return None
        r = rotation(x, c)
    else:
        a, b, c, d = x.reshape(-1, 4, x.size(1)).unbind(1)
        r = rotation(((a - b) - (c - d)) * 0.25)
    return axis_scores(samples, [(x @ r, src) for x, src in draw], name, n)


def pack(pair):
    if pair is None:
        return None
    return [[x.value.tolist(), x.eligible.tolist()] for x in pair]


def unpack(pair):
    if pair is None:
        return None
    return tuple(
        Scores(torch.tensor(x, dtype=torch.double), torch.tensor(ok), None, None)
        for x, ok in pair
    )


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
):
    """Project a population once per bounded block of Stiefel draws."""
    layer = layers(model)[index]
    spec = spectrum(layer, head)
    weights = [spec]
    if alternative is not None:
        weights.append(spectrum(alternative, head))
        a, b = (x.W_down if head is None else x.ov(head) for x in (layer, alternative))
        weights.append(
            svd(a - b, head_dim=layer.head_dim if head is not None else None)
        )
    report = {}
    gates = {}
    for population, names, samples in groups(cfg, panels):
        observed, second = coordinates(
            model, layer, samples, [s.v for s in weights], cfg, head
        )
        if not sanity and head is None:
            neuron = neuron_basis(layer.W_down, second)
            observed += coordinates(model, layer, samples, [neuron], cfg, head)[0]
        n = cfg["n"]
        pools = defaultdict(list)
        rotated = defaultdict(list)
        null_energy = []
        seed = int(digest([cfg["seed"], index, head, population])[:15], 16)
        total = cfg["ref"] + cfg["eval"]
        for start in range(0, total, cfg["pool_block"]):

            def block(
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
                matrices = [
                    stiefel(*spec.v.shape, rng)
                    for _ in range(min(cfg["pool_block"], total - start))
                ]
                draws = draw_blocks(model, layer, samples, matrices, cfg, head)
                packed = []
                for i, draw in enumerate(draws, start):
                    scores = {
                        name: pack(axis_scores(samples, draw, name, n))
                        for name in names
                    }
                    rot = (
                        {}
                        if sanity
                        else {
                            name: pack(rotation_score(samples, draw, name, n))
                            for name in names
                        }
                    )
                    energy = None
                    if not sanity and i >= cfg["ref"] and population == "content":
                        energy = ledger(
                            draw[1][0] * spec.s.cpu(),
                            samples[1].axis(names[0]).tokens,
                            samples[1].domains,
                        )
                    packed.append((scores, rot, energy))
                return packed

            key = f"{label}-{index}-{population}-{start}"
            for scores, rot, energy in save(key, block) if save else block():
                for name in names:
                    pools[name].append(unpack(scores[name]))
                    if not sanity:
                        rotated[name].append(unpack(rot[name]))
                if energy:
                    null_energy.append(energy)
        for name in names:
            ref = cfg["ref"]
            pool = pools[name]
            compare = partial(calibrate, reference=pool[:ref], evaluation=pool[ref:])
            primary = axis_scores(samples, observed[0], name, n)
            result = compare(primary)
            gates[name] = result
            row = result.summary()
            for split, scores in zip(SPLITS[:2], primary, strict=True):
                row[split] = {
                    "raw": scores.raw.tolist(),
                    "contextual": scores.value.tolist(),
                    "coverage": scores.coverage.tolist(),
                    "eligible": scores.eligible.tolist(),
                }
            row["discovery"]["p"] = result.p.tolist() if result.decided else None
            row["replication"]["replicated"] = result.replicated.tolist()
            row["energy"] = (observed[0][1][0] * spec.s.cpu()).square().mean(0).tolist()
            if not sanity:
                if rotated[name][0] is not None:
                    row["rotated"] = calibrate(
                        rotation_score(samples, observed[0], name, n),
                        rotated[name][:ref],
                        rotated[name][ref:],
                    ).summary()
                if head is None:
                    row["neurons"] = compare(
                        axis_scores(samples, observed[-1], name, n)
                    ).summary()
                if alternative is not None:
                    row["other_weights"] = compare(
                        axis_scores(samples, observed[1], name, n)
                    ).summary()
                    rank = len(weights[2].s)
                    row["update"] = (
                        {
                            "rank": rank,
                            **compare(
                                axis_scores(samples, observed[2], name, n)
                            ).summary(),
                        }
                        if rank
                        else {"rank": 0, "status": "no update"}
                    )
                if null_energy:
                    obs = ledger(
                        observed[0][1][0] * spec.s.cpu(),
                        samples[1].axis(name).tokens,
                        samples[1].domains,
                    )
                    row["ledger"] = {
                        k: [v, sum(r[k] for r in null_energy) / len(null_energy)]
                        for k, v in obs.items()
                    }
            if plants:
                cal = panels[population, "calibration"]
                row["plant"] = empirical_plant(
                    model,
                    layer,
                    spec,
                    cal,
                    name,
                    samples,
                    observed[0],
                    pool[:ref],
                    cfg,
                    seed,
                    head,
                )
            report[name] = row
    return report, gates


def empirical_plant(
    model, layer, spec, cal, name, samples, observed, refs, cfg, seed, head=None
):
    """Estimate a within-stratum contrast on calibration, never on either test half."""
    ref, cutoff, _ = eligible_nulls(refs)
    if not len(ref) or cutoff is None:
        return {"status": "no eligible nulls", "limit": None, "curve": {}}
    axis = cal.axis(name)
    contrast = axis.label.float()
    if axis.tokens is not None:
        keep = axis.keep
        contrast = torch.zeros_like(contrast)
        contrast[keep] = kappa(axis.label[keep], axis.tokens[keep])[0].float()
    signal = torch.zeros(spec.v.shape[0], device=spec.v.device)
    start = 0
    for ids, pos, mask in cal.batches(cfg["batch"], spec.v.device):

        def add(kind, p, z, source, start=start, ids=ids):
            signal.add_(contrast[start : start + len(ids)].to(z) @ z)

        with capture(
            layer,
            ids,
            pos,
            add,
            mask=mask,
            bos=model.config.bos_token_id,
            heads=[] if head is None else [head],
            mlp=head is None,
        ):
            run_model(model, ids, mask, head is not None)
        start += len(ids)
    if signal.norm() < 1e-6:
        return {"status": "no calibration contrast", "limit": None, "curve": {}}
    rng = torch.Generator(device=spec.v.device).manual_seed(seed + 999)
    trials = []
    for fraction in (0.0, 0.25, 0.5, 0.75, 1.0):
        for index in range(20):
            j = index % spec.v.size(1)
            u = plant(spec.v, j, signal, fraction, rng)[:, j : j + 1].clone()
            trials.append((fraction, j, u))
    draws = draw_blocks(model, layer, samples, [v for _, _, v in trials], cfg, head)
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
        good = bh(pvalues(a, ref)) & b.eligible & (b.value > cutoff)
        hits[fraction] += int(good[j] | good[j + spec.v.size(1)])
    return {
        "curve": {str(k): v / 20 for k, v in hits.items()},
        "limit": min((k for k, v in hits.items() if v >= 16), default=None),
    }


def sanity(model, panels, cfg, save, head=None):
    by_axis = defaultdict(list)
    maximum = None
    missing, undecided, plants, eligibility = set(), set(), {}, {}
    for index, layer in enumerate(layers(model)):

        def check(index=index):
            report, gates = measure(
                model,
                index,
                panels,
                cfg,
                sanity=True,
                save=save,
                head=head,
                plants=index == cfg["layer"],
            )
            return {
                k: {
                    "metrics": g.metrics.tolist(),
                    "null": g.null.tolist(),
                    "eligibility": g.eligibility,
                    "decided": g.decided,
                    "plant": report[k].get("plant"),
                    **{s: report[k][s] for s in SPLITS[:2]},
                }
                for k, g in gates.items()
            }

        result = save(f"layer-{index}", check)
        for name, r in result.items():
            if name in CONTENT:
                for split in SPLITS[:2]:
                    if max(r[split]["coverage"]) < 0.5:
                        missing.add(f"{name}/{split}")
                    if not index and layer.parallel and head is None:
                        maximum = max(
                            maximum or 0.0, max(map(abs, r[split]["contextual"]))
                        )
            if not r["decided"]:
                undecided.add(name)
            eligibility.setdefault(name, []).append(r["eligibility"])
            if r["plant"] is not None:
                plants[name] = r["plant"]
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
    limits = {name: plants.get(name, {}).get("limit") for name in cfg["axes"]}
    return {
        "head": head,
        "p": raw,
        "holm": adjusted,
        "global_holm": holm(raw),
        "layer0_identity": maximum,
        "layer_zero_max": maximum,
        "missing_coverage": sorted(missing),
        "undecided": sorted(undecided),
        "null_eligibility": eligibility,
        "planted": plants,
        "detection_limit": limits,
        "passed": min(adjusted.values()) > 0.01
        and not missing
        and not undecided
        and (maximum is None or maximum <= 1e-6)
        and all(limit is not None for limit in limits.values()),
    }


def track(parent, current, index, panels, cfg, head, save=None):
    old, new = layers(parent)[index], layers(current)[index]
    a, _ = measure(
        parent,
        index,
        panels,
        cfg,
        alternative=new,
        head=head,
        save=save,
        label="parent",
    )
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
    )
    for name, row in b.items():
        if index == 0 and head is None and new.parallel and name in CONTENT:
            for result in (r[s] for r in (row, a[name]) for s in SPLITS[:2]):
                if (
                    max(map(abs, result["contextual"])) > 1e-6
                    or max(result["coverage"]) < 0.5
                ):
                    raise ValueError("parallel layer-zero check failed")
        row["cross"] = [
            [a[name]["gain"], row["other_weights"]["gain"]],
            [a[name]["other_weights"]["gain"], row["gain"]],
        ]
        gains = (row["gain"], row["other_weights"]["gain"])
        row["learned"] = None if None in gains else gains[0] - gains[1]
    return {"axes": b, "overlap": overlap(spectrum(old, head), spectrum(new, head))}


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
        run_model(model, ids, mask, kind == "ov")
    return seen[0], torch.cat(writes, dim=1)


def attention_span(layer):
    """Left singular space of concatenated OV, via its output Gram matrix."""
    gram = layer.W_down.new_zeros((layer.W_down.size(0),) * 2)
    for p in range(layer.heads):
        o, v, _ = layer.factors(p)
        gram.add_((o @ (v @ v.T)) @ o.T)
    k = max(2, round(0.1 * len(gram)))
    return torch.linalg.eigh(gram).eigenvectors[:, -k:]


def apply_ov(layer, z):
    """Never allocate a dense [width, heads * width] operator."""
    output = 0.0
    for p, x in enumerate(z.chunk(layer.heads, dim=1)):
        o, v, _ = layer.factors(p)
        output = output + (x @ v.T) @ o.T
    return output


def shift(parent, current, index, panel, cfg, kind):
    from .shift import Shift

    old, new = layers(parent)[index], layers(current)[index]
    if kind == "mlp":
        b0, bt = bias(old.down), bias(new.down)
        post0, postt = old.mlp_post, new.mlp_post
        u = svd(old.W_down).u

        def write(l, z):
            return z @ l.W_down.T
    else:
        b0, bt = old.attention_bias(), new.attention_bias()
        post0, postt = old.attn_post, new.attn_post
        u = attention_span(old)
        write = apply_ov
    stats = [defaultdict(float) for _ in range(4)]
    count = 0
    max_error = 0.0
    energies = defaultdict(float)

    def energy(x):
        return x.square().sum(dtype=torch.float64).item()

    for ids, pos, mask in panel.batches(cfg["batch"], u.device):
        args = (ids, pos, mask, kind)
        h0, z0 = replay(parent, old, *args)
        ht, zt = replay(current, new, *args)
        _, counter = replay(parent, old, *args, ht)
        _, rev = replay(current, new, *args, h0)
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
        count += len(ids)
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
            extras = 0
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
            stats[i]["routed"] += (routed * delta).sum(dtype=torch.float64).item()
            stats[i]["write"] += (
                ((parts.write + parts.bias) * delta).sum(dtype=torch.float64).item()
            )
            stats[i]["span"] += energy(pre_gain @ u)
            stats[i]["energy"] += energy(pre_gain)
    baseline = energies.pop("projected") / max(1e-30, energies.pop("parent"))
    orders = [
        {
            "write": r["write"] / count,
            "routed": r["routed"] / count,
            "parent_span": r["span"] / max(r["energy"], 1e-30),
        }
        for r in stats
    ]
    return {
        "max_error": max_error,
        "parent_span": baseline,
        "orderings": orders,
        "reuse": all(
            t["routed"] > t["write"] and t["parent_span"] >= baseline for t in orders
        ),
        "energies": {k: v / count for k, v in energies.items()},
    }
