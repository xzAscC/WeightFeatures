"""Exact additive decompositions. Last axis is the residual coordinate."""

from contextlib import contextmanager
from dataclasses import dataclass

import torch


@dataclass
class Shift:
    write: torch.Tensor
    read: torch.Tensor
    upstream: torch.Tensor
    bias: torch.Tensor

    @property
    def total(self):
        return self.write + self.read + self.upstream + self.bias


def split(
    w0, wt, z0, zt, z_old_on_new, b0, bt, *, write_first=False, z_new_on_old=None
):
    """Provide z_new_on_old to reverse the read vs upstream ordering."""
    w = wt if write_first else w0
    direct = (z0 if write_first else zt) @ (wt - w0).T
    if z_new_on_old is None:
        read = zt - z_old_on_new
        upstream = z_old_on_new - z0
    else:
        read = z_new_on_old - z0
        upstream = zt - z_new_on_old
    return Shift(direct, read @ w.T, upstream @ w.T, (bt - b0).expand_as(direct))


def norm_split(y0, yt, g0, gt, eps0, epst, parts):
    r0 = (y0.square().mean(-1, keepdim=True) + eps0).sqrt()
    rt = (yt.square().mean(-1, keepdim=True) + epst).sqrt()
    scaled = Shift(
        *(x * gt / rt for x in (parts.write, parts.read, parts.upstream, parts.bias))
    )
    return scaled, (gt - g0) * y0 / rt, g0 * y0 * (1 / rt - 1 / r0)


def reuse(orderings, y0, u0, *, b0=0):
    """Unnormalized writes. Exclude the intercept from the reference span."""

    def fraction(x):
        return ((x @ u0).square().sum() / x.square().sum().clamp_min(1e-30)).item()

    def inner(x, y):
        return (x * y).sum(-1).mean().item()

    details = []
    for part in orderings:
        routed = part.read + part.upstream
        details.append(
            {
                "write": inner(part.write + part.bias, part.total),
                "routed": inner(routed, part.total),
                "parent_span": fraction(routed),
            }
        )
    baseline = fraction(y0 - b0)
    return {
        "parent_span": baseline,
        "orderings": details,
        "reuse": all(
            t["routed"] > t["write"] and t["parent_span"] >= baseline for t in details
        ),
    }


@contextmanager
def residual_input(layer, kind, *, override=None):
    """Observe or replace h *before* read normalization in a native replay.

    Replaying the parent with current h preserves parent QK norms, local
    windows and rotary positions. Use exactly the same input IDs and mask.
    """
    if kind == "mlp":
        target = layer.block.mlp if layer.post else layer.read_norm
    elif kind == "ov":
        target = layer.attn if layer.post else layer.attn_norm
    else:
        raise ValueError(kind)
    seen = []

    def hook(module, args, kwargs):
        seen.append(args[0] if args else kwargs["hidden_states"])
        if override is not None:
            # The replacement may come from a model on another device.
            h = override.to(seen[-1].device)
            if args:
                return (h, *args[1:]), kwargs
            return args, {**kwargs, "hidden_states": h}

    handle = target.register_forward_pre_hook(hook, with_kwargs=True)
    try:
        yield seen
    finally:
        handle.remove()
