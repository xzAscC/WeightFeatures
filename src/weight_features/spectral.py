"""FP64 spectral decompositions with FP32 outputs and precision controls."""

import math
from dataclasses import dataclass, replace

import torch

# FP64 cuSOLVER workspace for a 5120 x 20480 write does not fit next to a model.
CPU_ENTRIES = 64_000_000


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

    def to(self, device):
        moved = {
            key: value.to(device)
            for key, value in vars(self).items()
            if isinstance(value, torch.Tensor)
        }
        return replace(self, **moved)


def svd(matrix, *, head_dim=None, k=None, nested=False):
    d = head_dim or min(matrix.shape)
    k = k or max(2, round(0.1 * d))
    if not 1 <= k <= min(matrix.shape):
        raise ValueError("invalid rank")
    device = matrix.device
    if matrix.numel() >= CPU_ENTRIES:
        matrix = matrix.cpu()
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
    ).to(device)


def stored_dtype(values):
    """The narrowest format that holds every value of a released matrix.

    Files of 32 bits may hold values that were rounded to 16 bits before saving.
    """
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        if torch.finfo(dtype).bits < torch.finfo(values.dtype).bits and torch.equal(
            values, values.to(dtype).to(values.dtype)
        ):
            return dtype
    return values.dtype


def spacing(values, dtype=None):
    """Distance between neighbouring floats at each entry, by default as stored."""
    info = torch.finfo(dtype or values.dtype)
    digits = round(-math.log2(info.eps))
    lowest = round(math.log2(info.tiny))
    # frexp returns a mantissa in [0.5, 1), one binade below the usual exponent.
    exponent = torch.frexp(values.double()).exponent - 1
    exponent = torch.where(values == 0, lowest, exponent).clamp_min(lowest)
    return torch.exp2((exponent - digits).double())


def sqnr(current, parent, *, rows=512):
    """Energy of an update over the expected rounding energy of both releases.

    Both matrices keep the dtype in which they were published. The spacing is
    that of the values, which can be coarser than the format of the file.
    """
    if current.shape != parent.shape:
        raise ValueError("stored writes differ in shape")
    formats = stored_dtype(current), stored_dtype(parent)
    signal = noise = 0.0
    for a, b in zip(current.split(rows), parent.split(rows), strict=True):
        if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
            raise FloatingPointError("nonfinite stored write")
        signal += (a.double() - b.double()).square().sum().item()
        steps = (spacing(x, kind) for x, kind in zip((a, b), formats, strict=True))
        noise += sum(step.square().sum().item() for step in steps) / 12
    return signal / noise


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
