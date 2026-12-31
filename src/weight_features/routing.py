"""Cross-fitted write changes and routing in the fixed parent spectrum."""

import itertools
from functools import partial

import torch

from .capture import site_inputs
from .data import CONTENT, SPLITS, population_name
from .experiments import reuse_summary, shift_sums
from .models import Slot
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


def fitted_shares(panels, pieces, name):
    means, effects = [], []
    for panel, x in zip(panels, pieces, strict=True):
        y = contrast(panel.axis(name)).double()
        y = y / y.abs().sum().clamp_min(1)
        means.append(torch.stack([y @ p.double() for p in x]))
        effects.append(y[:, None] * sum(x).double())
    # Cluster influence on the independent-half dot product.
    variance = 0.0
    for i, (panel, values) in enumerate(zip(panels, effects, strict=True)):
        score = values @ means[1 - i].sum(0)
        idx = panel.clusters
        if len(idx) * 4 == len(score):
            idx = idx.repeat_interleave(4)
        _, groups = idx.unique(return_inverse=True)
        totals = score.new_zeros(int(groups.max()) + 1).index_add_(0, groups, score)
        if len(totals) < 2:
            return {"status": "no_measurable_change", "shares": None}
        variance += len(totals) * totals.var().item()
    return shares(*means, error=variance**0.5)


def routing_profile(coordinates, s, axis):
    """Token-normalized deciles and matched within-token (or item) contrasts."""
    rank = len(s)
    edges = [round(i * rank / 10) for i in range(11)]
    ranges = list(itertools.pairwise(edges)) + [
        band_range(rank, rank, b) for b in ("leading", "subleading")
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


def layer_shift(old, new, panels, captures, names, domain, device):
    spec = site_spectrum(old, "full", device=device)
    k = band_range(len(spec.s), min(old.W_down.shape), "leading")[1]
    pieces = []
    profiles = {}
    for split, (panel, ((zs, hs), (zt, ht))) in enumerate(
        zip(panels, captures, strict=True)
    ):
        a, b = zs[old.name], zt[old.name]
        # Only the sum of read and upstream enters the native attention pathway.
        # W_O receives the actual concatenated head values (including V biases).
        if old.kind == "down":
            counter = mlp_read(old, ht[old.name])
            rev = mlp_read(new, hs[old.name])
        else:
            counter, rev = a, b

        def consume(*x):
            pieces.append(x)

        inputs = (a, b, counter, rev)
        if domain is not None and split == 1:
            keep = panel.domains == domain
            inputs = tuple(z[keep] for z in inputs)
        if domain is not None or split == 0:
            shift_sums(
                old,
                new,
                spec.u[:, :k].cpu(),
                [(a, b, counter, rev)],
                "mlp",
                consume=consume,
            )
        if split == 1:
            stats = shift_sums(
                old,
                new,
                spec.u[:, :k].cpu(),
                [inputs],
                "mlp",
                consume=consume if domain is None else None,
            )
            for key, h in (("baseline", a), ("routed", b - a)):
                coords = (h.to(device) @ spec.v).cpu()
                profiles[key] = {
                    name: routing_profile(coords, spec.s.cpu(), panel.axis(name))
                    for name in names
                }
    energy = stats["energies"]
    sums = {
        "count": stats["count"],
        "parent": {
            "energy": energy.pop("parent"),
            "projected": energy.pop("projected"),
        },
        "orderings": stats["orderings"],
    }
    if old.kind == "o_proj":
        energy["routed"] = energy.pop("read")
        energy.pop("upstream")
    summary = reuse_summary(sums)
    return {
        "site": old.name,
        "cross_fitted": {name: fitted_shares(panels, pieces, name) for name in names},
        "routing": profiles,
        "max_error": stats["max_error"],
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
    selected = []
    captures = [[], []]
    try:
        for model in (parent, current):
            slot.use(model)
            wanted = [site for site in sites(model, pathway) if site.index in chosen]
            selected.append(wanted)
            for sample, rows in zip(samples, captures, strict=True):
                h = {}
                z = site_inputs(model, wanted, sample, cfg["batch"], residuals=h)
                rows.append((z, h))
    finally:
        slot.clear()
    rows = {}
    for old, new in zip(*selected, strict=True):
        key = old.name if "+" in pathway else str(old.index)
        rows[key] = save(
            f"layer-{old.index}-{old.kind}",
            partial(layer_shift, old, new, samples, captures, names, domain, device),
        )
    return rows
