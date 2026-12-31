"""Cross-fitted write changes and routing in the fixed parent spectrum."""

import itertools
from contextlib import contextmanager
from functools import partial

import torch

from .capture import projection_digest, ranges, site_inputs, windows
from .data import CONTENT, SPLITS, pack_tensor, population_name, unpack_tensor
from .experiments import reuse_summary, shift_sums
from .models import Slot, bias
from .readout import contrast
from .sites import site_spectrum, sites
from .spectral import band_range

PARTS = ("routed", "write", "norm")


def shares(left, right, error=0.0):
    """Symmetrized cross-products. No truncation of opposing contributions."""
    a, b = left.sum(0), right.sum(0)
    change = a @ b
    row = {"denominator": change.item(), "standard_error": error}
    if change <= 1.96 * error:
        return {**row, "status": "no_measurable_change", "shares": None}
    s = (left @ b + right @ a) / (2 * change)
    return {
        **row,
        "status": "measured",
        "shares": dict(zip(PARTS, s.tolist(), strict=True)),
    }


def reduce_changes(panel, pieces, names, start=0):
    # The second split needs only the three contrast sums and one vector per
    # document for the influence variance. Release the much larger input buffers.
    delta = sum(pieces)
    from .selectivity import kappa

    def labels(axis):
        if axis.tokens is None:
            return contrast(axis).double()
        keep = axis.keep
        x = torch.zeros_like(keep, dtype=torch.double)
        x[keep] = kappa(axis.label[keep], axis.tokens[keep], axis.minimum)[0]
        return x

    x = torch.stack([labels(panel.axis(n)) for n in names]).to(delta.device)
    x = x / x.abs().sum(1, keepdim=True).clamp_min(1)
    x = x[:, start : start + len(delta)]
    means = torch.stack([x @ p.double() for p in pieces], 1).cpu()
    return dict(zip(names, means, strict=True)), delta.cpu()


def fitted_shares(panels, summaries, name):
    means = [s[0][name] for s in summaries]
    variance = 0.0
    for i, (panel, (_, delta)) in enumerate(zip(panels, summaries, strict=True)):
        axis = panel.axis(name)
        y = contrast(axis).double()
        pred = delta.double() @ means[1 - i].sum(0)
        if axis.tokens is None:
            score = y * pred / y.abs().sum().clamp_min(1)
        else:
            # Differentiate both the token conditional covariance and the
            # normalizing sum of absolute centered binary labels, 2 n p(1-p).
            active = y != 0
            _, inv, count = axis.tokens[active].unique(
                return_inverse=True, return_counts=True
            )

            def centered(x, inv=inv, count=count):
                return x - (x.new_zeros(len(count)).index_add_(0, inv, x) / count)[inv]

            label = axis.label[active].double()
            r = centered(label)
            p = label - r
            denom = r.abs().sum().clamp_min(1)
            numerator = r * centered(pred[active])
            influence = 2 * (p * (1 - p) + (1 - 2 * p) * r)
            score = torch.zeros_like(y)
            score[active] = (numerator - influence * numerator.sum() / denom) / denom
        idx = panel.clusters
        if len(idx) * 4 == len(score):
            idx = idx.repeat_interleave(4)
        _, groups = idx.unique(return_inverse=True)
        totals = score.new_zeros(int(groups.max()) + 1).index_add_(0, groups, score)
        if len(totals) < 2:
            return {"status": "no_measurable_change", "shares": None}
        variance += len(totals) * totals.var().item()
    return shares(*means, error=variance**0.5)


def routing_profile(coordinates, s, axis, d=None):
    """Token-normalized deciles and matched within-token (or item) contrasts."""
    rank = len(s)
    edges = [round(i * rank / 10) for i in range(11)]
    ranges = list(itertools.pairwise(edges)) + [
        band_range(rank, d or rank, b) for b in ("leading", "subleading")
    ]
    chance = coordinates.new_tensor([(hi - lo) / rank for lo, hi in ranges])
    output = {}
    for name, z in (("input", coordinates), ("write", coordinates * s)):
        e = z.square()
        total = e.sum(1)
        valid = total > 0
        q = torch.stack([e[:, lo:hi].sum(1) for lo, hi in ranges], 1)
        q = q / total.masked_fill(~valid, 1)[:, None]
        if axis.tokens is None:
            keep = valid.reshape(-1, 4).all(1).repeat_interleave(4)
            y = contrast(axis).to(z) * keep
            positive = keep
        else:
            from .selectivity import kappa

            keep = valid & axis.keep
            y = total.new_zeros(len(z))
            y[keep] = kappa(axis.label[keep], axis.tokens[keep], axis.minimum)[0].to(z)
            positive = keep & axis.label
        out = {
            "zero_energy": int((~valid).sum()),
            "energy": total.sum().item(),
            "matched_rows": int((y != 0).sum()),
            "share": None,
            "centered": None,
            "matched": None,
        }
        if positive.any():
            value = q[positive].mean(0)
            out.update(share=value.tolist(), centered=(value - chance).tolist())
        if y.any():
            out["matched"] = (y @ (q - chance) / y.clamp_min(0).sum()).tolist()
        output[name] = out
    return output


def mlp_read(site, h):
    """Replay just the token-local MLP with this stage's pre-normalization."""
    z = []
    hook = site.down.register_forward_pre_hook(lambda mod, args: z.append(args[0]))
    try:
        site.block.mlp(site.layer.read_norm(h))
    finally:
        hook.remove()
    return z[0]


@contextmanager
def local_pair(old, new, device):
    try:
        for site in (old, new):
            site.block.to(device)
        yield
    finally:
        for site in (old, new):
            site.block.cpu()


def shift_part(
    old, new, panel, captures, names, domain, device, start, replay, spectrum
):
    with local_pair(old, new, device):
        (zs, hs), (zt, ht) = captures
        a, b = zs.pop(old.name).to(device), zt.pop(old.name).to(device)
        if not replay:
            linear = a @ old.W_down.T + bias(old.down)
            target = b @ new.W_down.T + bias(new.down)
            routed = (b - a) @ old.W_down.T
            direct = b @ (new.W_down - old.W_down).T + (bias(new.down) - bias(old.down))
            norm = torch.zeros_like(linear)
            if old.post:
                radius = (
                    target.square().mean(1, keepdim=True)
                    + new.mlp_post.variance_epsilon
                ).sqrt()
                routed = routed * new.mlp_post.weight / radius
                direct = direct * new.mlp_post.weight / radius
                norm = new.mlp_post(target) - old.mlp_post(linear) - routed - direct
            pieces = (routed, direct, norm)
            result = {}
        else:
            spec = spectrum(old).to(device)
            k = band_range(len(spec.s), min(old.W_down.shape), "leading")[1]
            if old.kind == "down":
                counter = mlp_read(old, ht.pop(old.name).to(device))
                rev = mlp_read(new, hs.pop(old.name).to(device))
            else:
                counter, rev = a, b
            pieces = []
            inputs = (a, b, counter, rev)
            stats = shift_sums(
                old,
                new,
                spec.u[:, :k],
                [inputs],
                "mlp",
                consume=lambda *x: pieces.extend(x),
            )
            if domain is not None:
                keep = panel.domains[start : start + len(a)] == domain
                stats = shift_sums(
                    old,
                    new,
                    spec.u[:, :k],
                    [tuple(z[keep] for z in inputs)] if keep.any() else [],
                    "mlp",
                )
            result = {
                "stats": stats,
                "s": pack_tensor(spec.s),
                "baseline": pack_tensor(a @ spec.v),
                "routed": pack_tensor((b - a) @ spec.v),
            }
        means, delta = reduce_changes(panel, pieces, names, start)
        return {
            **result,
            "means": {k: pack_tensor(v) for k, v in means.items()},
            "delta": pack_tensor(delta),
        }


def layer_shift(old, panels, names, parts):
    summaries = [
        (
            {k: sum(unpack_tensor(r["means"][k]) for r in split) for k in names},
            torch.cat([unpack_tensor(r["delta"]) for r in split]),
        )
        for split in parts
    ]
    profiles = {}
    s = unpack_tensor(parts[1][0]["s"])
    for key in ("baseline", "routed"):
        coords = torch.cat([unpack_tensor(r[key]) for r in parts[1]])
        profiles[key] = {
            name: routing_profile(
                coords, s, panels[1].axis(name), min(old.W_down.shape)
            )
            for name in names
        }

    def add(rows):
        return {k: sum(row[k] for row in rows) for k in rows[0]}

    stats = [r["stats"] for r in parts[1] if r["stats"]["count"]]
    energy = add([r["energies"] for r in stats])
    sums = {
        "count": sum(r["count"] for r in stats),
        "parent": {
            "energy": energy.pop("parent"),
            "projected": energy.pop("projected"),
        },
        "orderings": [
            add(order) for order in zip(*(r["orderings"] for r in stats), strict=True)
        ],
    }
    if old.kind == "o_proj":
        energy["routed"] = energy.pop("read")
        energy.pop("upstream")
    summary = reuse_summary(sums)
    return {
        "site": old.name,
        "cross_fitted": {
            name: fitted_shares(panels, summaries, name) for name in names
        },
        "routing": profiles,
        "max_error": max(r["max_error"] for r in stats),
        "layer_reuse": summary.pop("reuse"),
        **summary,
        "energies": {k: v / sums["count"] for k, v in energy.items()},
        "sums": sums,
    }


def shift_layers(parent, current, chosen, panels, cfg, pathway, device, save):
    axis = cfg.get("axis", "content")
    names = CONTENT if axis == "content" else [axis]
    domain = CONTENT.index(axis) if axis in CONTENT else None
    population = "content" if axis == "content" else population_name(axis)
    samples = [panels[population, s] for s in SPLITS[:2]]
    pathway = "down+o_proj" if pathway == "all" else pathway
    slot = Slot(device)
    selected = [
        [s for s in sites(m, pathway) if s.index in chosen] for m in (parent, current)
    ]

    from functools import cache

    rows = {}
    exists = getattr(save, "exists", lambda _: False)

    def label(s):
        return f"layer-{s.index}-{s.kind}"

    for window in windows(list(zip(*selected, strict=True)), cfg):
        pending = [pair for pair in window if not exists(label(pair[0]))]
        parts = {s.name: [[], []] for s, _ in pending}

        @cache
        def spectrum(old):
            return site_spectrum(old, "full", device=device).to("cpu")

        tags = {old.name: projection_digest((old, spectrum(old))) for old, _ in pending}
        chunks = []
        for i, sample in enumerate(samples):
            for start, part in ranges(sample, cfg):
                keys = {
                    s.name: f"shift-{label(s)}-{tags[s.name]}-{i}-{start}-{len(part.ids)}"
                    for s, _ in pending
                }
                needed = [pair for pair in pending if not exists(keys[pair[0].name])]
                chunks.append((i, start, part, keys, needed, []))

        # Keep only this window's last-position tensors in host memory. Finish
        # all ranges of one model before transferring the other to the GPU.
        try:
            for side, model in enumerate((parent, current)):
                for i, _, part, _, needed, captured in chunks:
                    if needed:
                        h = {} if i else None
                        wanted = [pair[side] for pair in needed]
                        z = site_inputs(
                            slot.use(model), wanted, part, cfg["batch"], residuals=h
                        )
                        captured.append((z, h))
        finally:
            slot.clear()
        for i, start, _, keys, needed, captured in chunks:
            for old, new in pending:
                fn = partial(
                    shift_part,
                    old,
                    new,
                    samples[i],
                    captured,
                    names,
                    domain,
                    device,
                    start,
                    i,
                    spectrum,
                )
                key = keys[old.name]
                if hasattr(save, "exists"):
                    if (old, new) in needed:
                        save(key, fn)
                    parts[old.name][i].append(key)
                else:
                    parts[old.name][i].append(save(key, fn))
        spectrum.cache_clear()
        for old, _ in window:

            def compute(old=old, parts=parts):
                chunks = parts.pop(old.name)
                if hasattr(save, "exists"):
                    chunks = [[save(k, None) for k in split] for split in chunks]
                return layer_shift(old, samples, names, chunks)

            rows[old.name if "+" in pathway else str(old.index)] = save(
                label(old), compute
            )
            if hasattr(save, "discard"):
                save.discard(f"shift-{label(old)}-")
    return rows
