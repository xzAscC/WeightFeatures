"""Cross-fitted write changes and routing in the fixed parent spectrum."""

import itertools
from contextlib import contextmanager
from functools import partial

import torch

from .capture import site_inputs
from .data import CONTENT, SPLITS, population_name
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


def reduce_changes(panel, pieces, names):
    # The second split needs only the three contrast sums and one vector per
    # document for the influence variance. Release the much larger input buffers.
    delta = sum(pieces)
    x = torch.stack([contrast(panel.axis(n)) for n in names]).to(delta).double()
    x = x / x.abs().sum(1, keepdim=True).clamp_min(1)
    means = torch.stack([x @ p.double() for p in pieces], 1).cpu()
    return dict(zip(names, means, strict=True)), delta.cpu()


def fitted_shares(panels, summaries, name):
    means = [s[0][name] for s in summaries]
    variance = 0.0
    for i, (panel, (_, delta)) in enumerate(zip(panels, summaries, strict=True)):
        y = contrast(panel.axis(name)).double()
        y = y / y.abs().sum().clamp_min(1)
        score = y * (delta.double() @ means[1 - i].sum(0))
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


@contextmanager
def local_pair(old, new, device):
    try:
        for site in (old, new):
            site.block.to(device)
        yield
    finally:
        for site in (old, new):
            site.block.cpu()


def discovery_changes(old, new, panel, captures, names, device):
    with local_pair(old, new, device):
        a, b = [zs.pop(old.name).to(device) for zs, _ in captures]
        linear = a @ old.W_down.T + bias(old.down)
        target = b @ new.W_down.T + bias(new.down)
        routed = (b - a) @ old.W_down.T
        direct = b @ (new.W_down - old.W_down).T + (bias(new.down) - bias(old.down))
        norm = torch.zeros_like(linear)
        if old.post:
            radius = (
                target.square().mean(1, keepdim=True) + new.mlp_post.variance_epsilon
            ).sqrt()
            routed = routed * new.mlp_post.weight / radius
            direct = direct * new.mlp_post.weight / radius
            norm = new.mlp_post(target) - old.mlp_post(linear) - routed - direct
        return reduce_changes(panel, (routed, direct, norm), names)


def layer_shift(old, new, panels, first, captures, names, domain, device):
    panel = panels[1]
    profiles = {}
    with local_pair(old, new, device):
        spec = site_spectrum(old, "full", device=device)
        k = band_range(len(spec.s), min(old.W_down.shape), "leading")[1]
        (zs, hs), (zt, ht) = captures
        a, b = zs[old.name].to(device), zt[old.name].to(device)
        if old.kind == "down":
            counter = mlp_read(old, ht[old.name].to(device))
            rev = mlp_read(new, hs[old.name].to(device))
        else:
            # W_O acts directly on the concatenated head values, including V biases.
            # Only the total routed change is identifiable from these two reads.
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
        second = reduce_changes(panel, pieces, names)
        if domain is not None:
            selected = tuple(z[panel.domains == domain] for z in inputs)
            stats = shift_sums(old, new, spec.u[:, :k], [selected], "mlp")
        for key, h in (("baseline", a), ("routed", b - a)):
            coords = (h @ spec.v).cpu()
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
        "cross_fitted": {
            name: fitted_shares(panels, [first, second], name) for name in names
        },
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
    selected = [
        [s for s in sites(m, pathway) if s.index in chosen] for m in (parent, current)
    ]

    def capture(sample, replay):
        rows = []
        try:
            for model, wanted in zip((parent, current), selected, strict=True):
                slot.use(model)
                h = {} if replay else None
                z = site_inputs(model, wanted, sample, cfg["batch"], residuals=h)
                rows.append((z, h))
        finally:
            slot.clear()
        return rows

    first = capture(samples[0], False)
    discovery = {
        old.name: discovery_changes(old, new, samples[0], first, names, device)
        for old, new in zip(*selected, strict=True)
    }
    second = capture(samples[1], True)
    rows = {}
    for old, new in zip(*selected, strict=True):
        key = old.name if "+" in pathway else str(old.index)
        rows[key] = save(
            f"layer-{old.index}-{old.kind}",
            partial(
                layer_shift,
                old,
                new,
                samples,
                discovery.pop(old.name),
                second,
                names,
                domain,
                device,
            ),
        )
        for z, h in second:
            z.pop(old.name)
            h.pop(old.name, None)
    return rows
