"""FP64 spectral decompositions with FP32 outputs and precision controls."""

from dataclasses import dataclass

import torch


@dataclass
class Spectrum:
    u: torch.Tensor
    s: torch.Tensor
    v: torch.Tensor
    gap: float
    rank: int | None = None
    v20: torch.Tensor | None = None
    full_s: torch.Tensor | None = None

    @property
    def matrix(self):
        return (self.u * self.s) @ self.v.T


def svd(matrix, *, head_dim=None, k=None, nested=False):
    d = head_dim or min(matrix.shape)
    k = k or max(2, round(0.1 * d))
    if not 1 <= k <= min(matrix.shape):
        raise ValueError("invalid rank")
    # The FP32 CUDA driver can return singular vectors 3e-4 from orthonormal.
    u, s, vh = torch.linalg.svd(matrix.double(), full_matrices=False)
    # The weights are at most FP32, so rounding noise sits at that precision.
    tol = s[0] * max(matrix.shape) * torch.finfo(torch.float32).eps
    rank = int((s > tol).sum())
    k = min(k, rank)
    k20 = min(rank, max(k, round(0.2 * d)))
    v20 = vh[:k20].T.float().contiguous() if nested else None
    gap = (s[k - 1] - (s[k] if k < len(s) else 0)) if k else s.new_zeros(())
    return Spectrum(
        u[:, :k].float(),
        s[:k].float(),
        vh[:k].T.float().contiguous(),
        gap.item(),
        rank,
        v20,
        s.float() if nested else None,
    )


def overlap(a, b):
    if not len(a.s) or not len(b.s):
        return (0.0, 0.0)
    result = []
    for x, y in ((a.u, b.u), (a.v, b.v)):
        value = ((x.double().T @ y.double()).square().sum() / x.shape[1]).item()
        # Clamp FP32 storage rounding only. A larger excess is a solver defect.
        if not value <= 1 + 1e-5:
            raise ArithmeticError("overlap of bases that are not orthonormal")
        result.append(min(1.0, value))
    return tuple(result)


def stiefel(d, k, rng):
    if not 0 < k <= d:
        raise ValueError("invalid Stiefel dimensions")
    q, r = torch.linalg.qr(torch.randn(d, k, generator=rng, device=rng.device))
    # QR alone follows the library's pivot sign convention.
    return q * torch.where(r.diagonal() < 0, -1.0, 1.0)


def neuron_basis(w, second):
    energy = w.float().square().sum(0) * second
    k = max(2, round(0.1 * min(w.shape)))
    idx = energy.topk(k).indices
    return torch.nn.functional.one_hot(idx, w.shape[1]).float().T


def rounding(parent, update, changed, dtype, rng, *, gaussian=False):
    """Sample the parent only once, including during scale search."""
    if dtype not in (torch.float16, torch.bfloat16) or not 0 <= changed <= 1:
        raise ValueError("invalid rounding experiment")
    stored = parent.to(dtype)
    base = stored.float()
    if not torch.isfinite(base).all():
        raise ValueError("parent overflow")
    lo, hi = [
        (base + torch.nextafter(stored, torch.full_like(stored, d)).float()) * 0.5
        for d in (-torch.inf, torch.inf)
    ]
    draw = lo + (hi - lo) * torch.rand(base.shape, generator=rng, device=base.device)
    draw = torch.where(draw.to(dtype) == stored, draw, base)
    delta = update.float()
    if gaussian:
        noise = torch.randn(base.shape, generator=rng, device=base.device)
        delta = noise * (delta.norm() / noise.norm())
    if changed > (delta != 0).float().mean().item():
        raise ValueError("target exceeds support")

    def trial(scale):
        return (draw + scale * delta).to(dtype).float() - base

    def fraction(scale):
        return (trial(scale) != 0).double().mean().item()

    low, high = 0.0, 1.0
    if changed > 0:
        for _ in range(64):
            if fraction(high) >= changed:
                break
            high *= 2
        else:
            raise ValueError("unreachable rounding rate")
        for _ in range(32):
            mid = (low + high) / 2
            if fraction(mid) < changed:
                low = mid
            else:
                high = mid
    scale = min((low, high), key=lambda a: abs(fraction(a) - changed))
    observed = trial(scale)
    if not torch.isfinite(observed).all():
        raise FloatingPointError("rounding overflow")
    return scale * delta, observed
