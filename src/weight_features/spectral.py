"""FP64 spectral decompositions with FP32 outputs and precision controls."""

import math
from dataclasses import dataclass, replace

import torch

# FP64 cuSOLVER workspace for a 5120 x 20480 write does not fit next to a model.
CPU_ENTRIES = 64_000_000
# Parts of a spectrum. The last one holds inputs that the matrix does not read.
BANDS = ("leading", "band10_20", "subleading", "full", "read_nullspace")
# Smaller side of the largest matrix whose FP64 Gram matrix is decomposed.
GRAM_LIMIT = 5120


@dataclass
class Spectrum:
    u: torch.Tensor
    s: torch.Tensor
    v: torch.Tensor
    gap: float
    rank: int | None = None
    v20: torch.Tensor | None = None
    full_s: torch.Tensor | None = None
    # Input gauge [blocks, h, h] of an attention write. v then holds pulled-back
    # vectors, and a random basis has to be pulled back the same way.
    gauge: torch.Tensor | None = None
    quant_floor: float = 0.0

    @property
    def matrix(self):
        return (self.u * self.s) @ self.v.T

    def pull(self, basis):
        """Express a basis of the canonical input space in native coordinates."""
        return basis if self.gauge is None else blockwise(self.gauge, basis)

    def to(self, device):
        moved = {
            key: value.to(device)
            for key, value in vars(self).items()
            if isinstance(value, torch.Tensor)
        }
        return replace(self, **moved)


def svd(matrix, *, head_dim=None, k=None, nested=False, quant_floor=0.0):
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
    rank = int((s > max(tol, quant_floor)).sum())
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
        quant_floor=quant_floor,
    ).to(device)


def blockwise(blocks, x):
    """Multiply consecutive rows of x by the square blocks of a diagonal operator."""
    count, h, _ = blocks.shape
    if count * h != len(x):
        raise ValueError("the blocks do not cover the inputs")
    return (blocks.to(x) @ x.reshape(count, h, -1)).reshape(x.shape)


def gram(matrix, *, columns=4096):
    """FP64 matrix @ matrix.T, accumulated in blocks of columns."""
    total = matrix.new_zeros((len(matrix),) * 2, dtype=torch.double)
    for part in matrix.split(columns, dim=1):
        part = part.double()
        total.addmm_(part, part.T)
    return total


def left_spectrum(matrix):
    """Every left singular vector and squared singular value, in falling order.

    The matrix must be wide or square. Values that rounding makes negative are zero.
    """
    if not torch.isfinite(matrix).all():
        raise FloatingPointError("nonfinite matrix")
    values, vectors = torch.linalg.eigh(gram(matrix))
    return values.flip(0).clamp_min(0), vectors.flip(1)


def rank_floor(top, shape):
    """Weights are at most FP32, so rounding noise sits at that precision."""
    return top * max(shape) * torch.finfo(torch.float32).eps


def fast_svd(matrix, *, quant_floor=0.0):
    """FP64 singular triples (u, s, v) above the noise floor. See triples()."""
    return triples(matrix, quant_floor=quant_floor)[:3]


def triples(matrix, *, quant_floor=0.0, top=None):
    """FP64 singular triples above the noise floor, from the smaller Gram matrix.

    The Gram matrix squares the condition number. FP64 then resolves singular values
    down to about 1e-8 of the largest, far below the FP32 floor at which the rank is
    cut. A QR step makes both bases orthonormal, and the sign of each pair makes the
    largest entry of its left vector positive. quant_floor raises the floor for an
    update whose small singular values are rounding noise. top keeps only the leading
    triples. The fourth result is the rank, which top does not change.
    """
    if matrix.ndim != 2 or not matrix.numel():
        raise ValueError("expected a nonempty matrix")
    if not quant_floor >= 0:
        raise ValueError("invalid quantization floor")
    tall = matrix.size(0) > matrix.size(1)
    wide = matrix.T if tall else matrix
    if len(wide) > GRAM_LIMIT:
        u, s, vh = torch.linalg.svd(wide.double(), full_matrices=False)
        v = vh.T
        rank = int((s > max(rank_floor(s[0].item(), wide.shape), quant_floor)).sum())
        keep = slice(rank if top is None else min(rank, top))
        u, s, v = u[:, keep], s[keep], v[:, keep]
    else:
        values, u = left_spectrum(wide)
        s = values.sqrt()
        rank = int((s > max(rank_floor(s[0].item(), wide.shape), quant_floor)).sum())
        keep = slice(rank if top is None else min(rank, top))
        u, s = u[:, keep], s[keep]
        v = u.new_empty(wide.size(1), len(s))
        if len(s):
            # wide.T @ u = q @ r, and r is diagonal up to the error of the Gram step.
            read = torch.cat([part.double().T @ u for part in wide.split(4096, 1)])
            v, r = torch.linalg.qr(read)
            if (r - r.diagonal().diag()).norm() > 1e-6 * s[0]:
                a, s, bh = torch.linalg.svd(r)
                v, u = v @ a, u @ bh.T
            else:
                s = r.diagonal().abs()
                v = v * torch.where(r.diagonal() < 0, -1.0, 1.0)
    if tall:
        u, v = v, u
    if len(s):
        lead = u.gather(0, u.abs().argmax(0, keepdim=True))
        sign = torch.where(lead < 0, -1.0, 1.0)
        u, v = u * sign, v * sign
    return u, s, v, rank


def band_range(rank, d, band):
    """First and last index of a band. d is the smaller side, or a head dimension."""
    k = min(rank, max(2, round(0.1 * d)))
    k20 = min(rank, max(k, round(0.2 * d)))
    ranges = {
        "leading": (0, k),
        "band10_20": (k, k20),
        "subleading": (k, rank),
        "full": (0, rank),
    }
    if band not in ranges:
        raise ValueError(f"unknown spectral band: {band}")
    return ranges[band]


def null_basis(v, k, seed):
    """k orthonormal inputs that are orthogonal to the rows v spans.

    A fixed Gaussian probe is projected twice, which needs no complete basis.
    """
    d, rank = v.shape
    k = min(k, d - rank)
    rng = torch.Generator(device=v.device).manual_seed(seed)
    probe = torch.randn(d, k, dtype=torch.double, device=v.device, generator=rng)
    for _ in range(2):
        probe = probe - v.double() @ (v.double().T @ probe)
    if not k:
        return probe
    q, r = torch.linalg.qr(probe)
    return q * torch.where(r.diagonal() < 0, -1.0, 1.0)


def band_spectrum(
    matrix, band, *, head_dim=None, quant_floor=0.0, factors=None, seed=0
):
    """One band of a matrix as an FP32 Spectrum.

    rank is that of the whole matrix. gap separates the band from the next singular
    value below it. read_nullspace has zero singular values and is empty for a matrix
    that reads its whole input space. factors reuses the result of fast_svd().
    """
    if band not in BANDS:
        raise ValueError(f"unknown spectral band: {band}")
    d = head_dim or min(matrix.shape)
    if factors is None:
        # The next singular value after the band fixes its gap.
        top = max(2, round(0.2 * d)) + 1 if band in ("leading", "band10_20") else None
        u, s, v, rank = triples(matrix, quant_floor=quant_floor, top=top)
    else:
        u, s, v = factors
        rank = len(s)
    if band == "read_nullspace":
        basis = null_basis(v, max(2, round(0.1 * d)), seed)
        zeros = basis.new_zeros(len(matrix), basis.size(1)).float()
        return Spectrum(zeros, zeros.new_zeros(basis.size(1)), basis.float(), 0.0, rank)
    lo, hi = band_range(rank, d, band)
    gap = (s[hi - 1] - (s[hi] if hi < rank else 0)).item() if hi > lo else 0.0
    return Spectrum(
        u[:, lo:hi].float().contiguous(),
        s[lo:hi].float(),
        v[:, lo:hi].float().contiguous(),
        gap,
        rank,
    )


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


def rounding_energy(matrix, scale=None):
    """Expected squared Frobenius rounding error in one scaled release."""
    kind = stored_dtype(matrix)
    energy = torch.zeros(matrix.size(1), device=matrix.device, dtype=torch.double)
    for block in matrix.split(512):
        energy += spacing(block, kind).square().sum(0) / 12
    if scale is not None:
        energy *= scale.to(energy).square()
    return energy.sum().item()


def ov_rounding_energy(output, values, frame=None):
    """Propagate O and V rounding through each O @ V @ frame.T.

    The frozen reference frame has orthonormal rows. Without a frame the
    destination is the original residual space. Orthogonal output rotations
    preserve this energy. Include the product of the two rounding errors.
    """
    heads, width, _ = values.shape
    columns = output.reshape(len(output), heads, width)
    o_var = spacing(columns, stored_dtype(output)).square().sum(0) / 12
    v_var = spacing(values, stored_dtype(values)).square() / 12
    transported = values.double()
    if frame is not None:
        transported = transported @ frame.mT
        v_var *= frame.square().sum(1, keepdim=True)
    return (
        (
            o_var * transported.square().sum(-1)
            + (columns.double().square().sum(0) + o_var) * v_var.sum(-1)
        )
        .sum()
        .item()
    )


def noise_floor(energy, shape):
    """Spectral threshold from the RMS entry noise of the measured operator."""
    rows, columns = shape
    return math.sqrt(energy / (rows * columns)) * (math.sqrt(rows) + math.sqrt(columns))


def quantization_floor(current, parent, scale=None):
    """Largest singular value expected from the rounding of both releases alone."""
    if current.shape != parent.shape:
        raise ValueError("stored writes differ in shape")
    return noise_floor(
        rounding_energy(current, scale) + rounding_energy(parent, scale), current.shape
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
