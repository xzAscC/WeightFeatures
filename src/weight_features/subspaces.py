"""Work in the left singular coordinates, including during null fits."""

from dataclasses import dataclass

import torch

# Squared FP32 rounding of a projection, relative to its energy.
ROUNDING = 1e-10


def group_means(x, key):
    _, index, counts = torch.unique(key, dim=0, return_inverse=True, return_counts=True)
    totals = x.new_zeros(len(counts), x.shape[1]).index_add_(0, index, x)
    return (totals / counts[:, None])[index]


def ledger(y, tokens, domains):
    """y = z @ V * s. Orthonormal U preserves all four energies."""
    width = max(1, (2 << 20) // len(y))
    if y.size(1) > width:
        parts = [ledger(block, tokens, domains) for block in y.split(width, dim=1)]
        return {key: sum(row[key] for row in parts) for key in parts[0]}
    y = y.double()
    token = group_means(y, tokens)
    nested = group_means(y, torch.stack([tokens, domains], 1))
    mu = y.mean(0)
    parts = {
        "token": token - mu,
        "domain": nested - token,
        "unresolved": y - nested,
        "total": y - mu,
    }
    return {key: x.square().sum(1).mean().item() for key, x in parts.items()}


def calibrated_ledger(y, null, tokens, domains):
    observed = ledger(y, tokens, domains)
    draws = [ledger(a, tokens, domains) for a in null]
    return {
        k: {"value": v, "null": sum(r[k] for r in draws) / len(draws)}
        for k, v in observed.items()
    }


def background(axis):
    """Math and code both use QA and prose. These two use all other domains."""
    return [d for d in range(4) if d != axis and {d, axis} != {0, 1}]


def population(domains, axis):
    """Select one content domain and equally many rows of its background.

    The background domains take turns by row number, so they contribute equal
    parts and the choice depends on nothing but the panel. A panel of four equal
    domains keeps every row of the axis.
    """
    masks = {d: domains == d for d in (axis, *background(axis))}
    others = [d for d in background(axis) if masks[d].any()]
    size = min(int(masks[d].sum()) for d in (axis, *others))
    keep = torch.zeros_like(domains, dtype=torch.bool)
    keep[torch.where(masks[axis])[0][:size]] = True
    for turn, d in enumerate(others):
        keep[torch.where(masks[d])[0][turn : size : len(others)]] = True
    return keep


def content_contrast(y, tokens, domains, axis):
    """Contrast one content domain with its fixed, balanced background."""
    keep = population(domains, axis)
    mask = domains == axis
    if not keep.all():
        y, tokens, mask = y[keep], tokens[keep], mask[keep]
    return token_contrast(y, tokens, mask)


def token_contrast(y, tokens, mask):
    """Second moments of rows in mask minus the others, within last tokens.

    Both sides are centered on the token means of the rows outside mask and share
    harmonic token weights. The caller selects the population, because the
    exclusion of math from code has no counterpart in a two-pole attribute. If
    either side does not vary within tokens there is no contrast to normalize,
    and the result is zero.
    """
    _, idx = torch.unique(tokens, return_inverse=True)
    count = torch.bincount(idx)
    a = torch.bincount(idx[mask], minlength=len(count))
    b = count - a
    valid = (a >= 2) & (b >= 2)
    if not valid.any():
        raise ValueError("no matched tokens")
    # Integer division would round to FP32 and separate tied FP64 contrasts.
    af, bf, countf = a.to(y), b.to(y), count.to(y)
    means = (
        y.new_zeros(len(count), y.shape[1]).index_add_(0, idx[~mask], y[~mask])
        / bf.clamp_min(1)[:, None]
    )
    weights = valid.to(y) * af * bf / countf
    centered = y - means[idx]
    # Equalize the null second moments of independent and in-sample residuals.
    centered[mask] *= (bf / (bf + 1)).sqrt()[idx[mask], None]
    centered[~mask] *= (bf / (bf - 1).clamp_min(1)).sqrt()[idx[~mask], None]

    def moment(side, n):
        x = centered[side]
        w = (weights / n.clamp_min(1))[idx[side]]
        cov = x.T @ (x * w[:, None])
        trace, energy = cov.trace(), w @ y[side].square().sum(1)
        if trace <= max(ROUNDING * energy.item(), torch.finfo(y.dtype).tiny):
            return None
        return cov / trace

    sides = moment(mask, af), moment(~mask, bf)
    if any(side is None for side in sides):
        return y.new_zeros(y.shape[1], y.shape[1])
    return sides[0] - sides[1]


def token_factors(y, tokens, mask):
    """token_contrast() as p.T @ p - n.T @ n, without a square matrix.

    Returns None where token_contrast() is zero. The factors have one row per prefix,
    so they stay small for a band with thousands of directions.
    """
    y = y.double()
    _, idx = torch.unique(tokens, return_inverse=True)
    count = torch.bincount(idx)
    a = torch.bincount(idx[mask], minlength=len(count))
    b = count - a
    valid = (a >= 2) & (b >= 2)
    if not valid.any():
        raise ValueError("no matched tokens")
    af, bf, countf = a.to(y), b.to(y), count.to(y)
    means = (
        y.new_zeros(len(count), y.shape[1]).index_add_(0, idx[~mask], y[~mask])
        / bf.clamp_min(1)[:, None]
    )
    weights = valid.to(y) * af * bf / countf
    centered = y - means[idx]
    centered[mask] *= (bf / (bf + 1)).sqrt()[idx[mask], None]
    centered[~mask] *= (bf / (bf - 1).clamp_min(1)).sqrt()[idx[~mask], None]
    sides = []
    for side, n in ((mask, af), (~mask, bf)):
        w = (weights / n.clamp_min(1))[idx[side]]
        rows = centered[side] * w.sqrt()[:, None]
        trace, energy = rows.square().sum(), w @ y[side].square().sum(1)
        if trace <= max(ROUNDING * energy.item(), torch.finfo(y.dtype).tiny):
            return None
        sides.append(rows[w > 0] / trace.sqrt())
    return tuple(sides)


def paired_factors(y, templates, half):
    """paired_contrast() as p.T @ p - n.T @ n, relative to the interaction energy.

    The division makes the contrast independent of the scale of the write.
    """
    a, b, c, d = y.double().reshape(-1, 4, y.shape[-1]).unbind(1)
    effects = 0.5 * ((a - b) - (c - d))
    energy = effects.square().sum(1).mean()
    if energy <= ROUNDING * y.double().square().sum(1).mean():
        return None
    _, index = torch.unique(templates, return_inverse=True)
    count = int(index.max()) + 1
    means = []
    for i in (0, 1):
        rows = index[half == i]
        size = torch.bincount(rows, minlength=count)
        if not size.all():
            raise ValueError("template missing a split")
        total = effects.new_zeros(count, effects.size(1))
        total.index_add_(0, rows, effects[half == i])
        means.append(total / size[:, None])
    scale = 2 * (count * energy).sqrt()
    return (means[0] + means[1]) / scale, (means[0] - means[1]) / scale


def top_eigen(p, n, k, *, seed=0, tolerance=1e-6, rounds=40):
    """Leading k eigenpairs of p.T @ p - n.T @ n, in falling algebraic order.

    Small problems are solved densely. Larger ones use a block Krylov space with
    restarts, and fall back to the dense solver if a residual stays too large.
    """
    size = p.size(1)
    k = min(k, size)

    def dense():
        values, basis = torch.linalg.eigh(p.T @ p - n.T @ n)
        return values.flip(0)[:k], basis.flip(1)[:, :k]

    if size <= 512:
        return dense()
    if len(p) + len(n) <= size // 2 and len(p) + len(n) >= k:
        # Every nonzero eigenvector lies in the span of the rows.
        q, r = torch.linalg.qr(torch.cat([p, n]).T)
        a, b = r[:, : len(p)], r[:, len(p) :]
        values, basis = torch.linalg.eigh(a @ a.T - b @ b.T)
        return values.flip(0)[:k], q @ basis.flip(1)[:, :k]

    def apply(x):
        return p.T @ (p @ x) - n.T @ (n @ x)

    rng = torch.Generator(device=p.device).manual_seed(seed)
    width = min(size, k + 8)
    x = torch.randn(size, width, dtype=p.dtype, device=p.device, generator=rng)
    x = torch.linalg.qr(x).Q
    for _ in range(rounds):
        blocks = [x]
        for _ in range(5):
            step = apply(blocks[-1])
            for _ in range(2):
                for old in blocks:
                    step = step - old @ (old.T @ step)
            blocks.append(torch.linalg.qr(step).Q)
        space = torch.linalg.qr(torch.cat(blocks, 1)).Q
        small = space.T @ apply(space)
        values, basis = torch.linalg.eigh((small + small.T) / 2)
        values = values.flip(0)[:width]
        x = space @ basis.flip(1)[:, :width]
        residual = (apply(x[:, :k]) - x[:, :k] * values[:k]).norm(dim=0)
        if residual.max() <= tolerance * values.abs().max().clamp_min(1e-300):
            return values[:k], x[:, :k]
    return dense()


def factor_trace(factors, basis):
    """tr(basis.T @ (p.T @ p - n.T @ n) @ basis), zero without a contrast."""
    if factors is None:
        return 0.0
    p, n = (x @ basis for x in factors)
    return (p.square().sum() - n.square().sum()).item()


def template_halves(templates):
    """Split the items of every template at random, but always in the same way."""
    half = torch.zeros_like(templates)
    rng = torch.Generator().manual_seed(0)
    for t in templates.unique():
        idx = torch.where(templates == t)[0]
        half[idx[torch.randperm(len(idx), generator=rng)[::2]]] = 1
    return half


def paired_contrast(y, templates, half):
    """Cross independent halves within each template to remove self noise."""
    a, b, c, d = y.reshape(-1, 4, y.shape[-1]).unbind(1)
    effects = 0.5 * ((a - b) - (c - d))
    terms = []
    for t in templates.unique():
        cells = [effects[(templates == t) & (half == i)] for i in (0, 1)]
        if not all(len(x) for x in cells):
            raise ValueError("template missing a split")
        cross = torch.outer(cells[0].mean(0), cells[1].mean(0))
        terms.append((cross + cross.T) / 2)
    return torch.stack(terms).mean(0)


@dataclass
class Component:
    q: torch.Tensor
    read: torch.Tensor
    gap: float

    @property
    def matrix(self):
        return self.q @ self.read

    def coordinates(self, x):
        """FP64 reads, which every control of this component shares."""
        return x.double() @ self.read.double().T

    def lift(self, reads):
        return (reads @ self.q.double().T).float()

    def apply(self, x):
        """The FP32 edit vectors (x @ read.T) @ q.T, accumulated in FP64.

        The dense FP32 product loses the energy match when z @ read.T cancels.
        """
        return self.lift(self.coordinates(x))

    def to(self, device):
        return Component(self.q.to(device), self.read.to(device), self.gap)


def orthonormal(q, read, gap, like):
    """Refactor an FP64 product q @ read so that q has orthonormal columns."""
    if q.shape[1]:
        q, r = torch.linalg.qr(q)
        read = r @ read
    return Component(q.to(like), read.to(like), gap)


def fit(spec, contrast, null_eigenvalues, cap=16):
    """Select the leading contiguous block exceeding a rank-wise 95% null."""
    contrast = contrast.double()
    values, basis = torch.linalg.eigh((contrast + contrast.T) / 2)
    values = values.flip(0)
    threshold = null_eigenvalues.to(values).quantile(0.95, dim=0).clamp_min(0)
    # eigh and eigvalsh may differ by rounding at the scale of the spectral
    # norm. A permutation equal to the observation must remain a tie.
    tol = 1e-12 * torch.maximum(values.abs().max(), threshold.max())
    m = min(cap, len(values) // 2, int((values > threshold + tol).cumprod(0).sum()))
    gap = float(values[m - 1] - values[m]) if m else 0.0
    coords = basis.flip(1)[:, :m].to(spec.u.device)
    read = (coords.T * spec.s.double()) @ spec.v.double().T
    return orthonormal(spec.u.double() @ coords, read, gap, spec.u)


def remove_shared(component, others):
    """One frozen projection per row, against the union of all other rows."""
    if not others or not component.q.shape[1]:
        return component
    span = torch.cat([x.q for x in others], dim=1)
    if span.shape[1] == 0:
        return component
    basis, s, _ = torch.linalg.svd(span.double(), full_matrices=False)
    basis = basis[:, s > max(span.shape) * torch.finfo(span.dtype).eps * s[0]]
    q = component.q.double()
    inner = q.T @ basis
    cos2, rot = torch.linalg.eigh(inner @ inner.T)
    rot = rot[:, cos2 <= 0.5]
    read = rot.T @ component.read.double()
    return orthonormal(q @ rot, read, component.gap, component.q)


def rotation(x, contrast=None, iterations=30):
    """Fit a rotation on discovery data only, toward a contrast where one is given.

    Its columns are then the eigenvectors of the contrast. Every axis of the panel
    has one. Varimax only serves panels without any contrast.
    """
    if contrast is not None:
        return torch.linalg.eigh(contrast).eigenvectors.flip(1)
    r = torch.eye(x.shape[1], device=x.device, dtype=x.dtype)
    for _ in range(iterations):
        y = x @ r
        u, _, vh = torch.linalg.svd(
            x.T @ (y**3 - y * y.square().mean(0)), full_matrices=False
        )
        r = u @ vh
    return r
