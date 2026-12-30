"""Signed-column contrasts. Every axis owns its rows, strata and calibration."""

from dataclasses import dataclass

import torch

from .spectral import stiefel


def top_weights(scores, n):
    if n <= 0 or n > len(scores) or not torch.isfinite(scores).all():
        raise ValueError("invalid top-N selection")
    positive = scores > 0
    enough = positive.sum(0) >= n
    cut = scores.topk(n, dim=0).values[-1]
    tol = 1e-5 * scores.abs().amax(0)
    tied = positive & ((scores - cut).abs() <= tol)
    above = (scores > cut) & positive & ~tied
    fraction = (n - above.sum(0)).double() / tied.sum(0).clamp_min(1)
    return (above.double() + tied * fraction) * enough, enough


def kappa(label, strata, minimum=5):
    _, index, count = torch.unique(
        strata, dim=0, return_inverse=True, return_counts=True
    )
    hits = torch.zeros_like(count).scatter_add_(0, index, label.long())
    eligible = (count >= minimum) & (hits > 0) & (hits < count)
    return (label.double() - hits[index].double() / count[index]) * eligible[
        index
    ], eligible[index]


@dataclass
class Scores:
    value: torch.Tensor
    eligible: torch.Tensor
    raw: torch.Tensor
    coverage: torch.Tensor


@dataclass
class Axis:
    """Behavior rows are consecutive (1 act, 0 act, 1 mention, 0 mention)."""

    label: torch.Tensor
    tokens: torch.Tensor | None = None
    source: torch.Tensor | None = None
    minimum: int = 5

    @classmethod
    def paired(cls, items, device="cpu"):
        return cls(torch.tensor([1, -1, -1, 1], device=device).repeat(items))

    def score(self, projection, n):
        if len(projection) != len(self.label):
            raise ValueError("panel size")
        paired = self.tokens is None
        if paired:
            items = projection.reshape(-1, 4, projection.shape[1])
            projection = (items - items.mean(1, keepdim=True)).flatten(0, 1)
        weights, enough = top_weights(torch.cat([projection, -projection], 1), n)
        raw = weights.T @ (self.label > 0).double() / n
        if paired:
            return Scores(
                weights.T @ self.label.double() / n, enough, raw, enough.double()
            )
        strata = [self.tokens]
        if self.source is not None:
            pair = torch.stack((self.tokens, self.source), 1)
            _, ix, c = torch.unique(
                pair, dim=0, return_counts=True, return_inverse=True
            )
            pair[c[ix] < self.minimum, 0] = -1
            strata.append(pair)
        values = []
        coverage = []
        for groups in strata:
            contrast, usable = kappa(self.label, groups, self.minimum)
            if self.source is not None and groups.ndim == 2:
                usable &= self.source >= 0
                contrast = contrast * usable
            coverage.append(weights.T @ usable.double() / n)
            value = weights.T @ contrast / n
            # Cancellation of exact token ties can leave a few summation ulps.
            values.append(torch.where(value.abs() < 1e-14, 0.0, value))
        covered = torch.stack(coverage).amin(0)
        eligible = enough & (covered >= 0.5 - 1e-14)
        return Scores(torch.stack(values).amin(0) * eligible, eligible, raw, covered)


def pvalues(sample, reference):
    ref = reference.flatten().sort().values
    p = (1 + len(ref) - torch.searchsorted(ref, sample.value)).double() / (1 + len(ref))
    return torch.where(sample.eligible, p, 1.0)


def bh(p, q=0.05):
    ranked = p.sort().values
    accepted = ranked <= q * torch.arange(
        1, len(p) + 1, device=p.device, dtype=p.dtype
    ) / len(p)
    return p <= torch.where(accepted, ranked, 0.0).max()


def uniform_distance(p):
    """KS discrepancy. Use the evaluation draws to account for ties/dependence."""
    ordered = p.sort().values
    grid = torch.arange(1, len(p) + 1, device=p.device, dtype=p.dtype) / len(p)
    return torch.maximum((grid - ordered).max(), (ordered - grid + 1 / len(p)).max())


@dataclass
class Calibration:
    metrics: torch.Tensor  # Phi, replicated share, D1 uniform discrepancy
    null: torch.Tensor
    p: torch.Tensor
    selected: torch.Tensor
    replicated: torch.Tensor

    @property
    def gain(self):
        return (self.metrics - self.null.mean(0))[0].item()

    def summary(self):
        return {
            "gain": self.gain,
            "phi": self.metrics[0].item(),
            "replicated_share": self.metrics[1].item(),
            "net_share": (self.metrics - self.null.mean(0))[1].item(),
            "uniform_ks": self.metrics[2].item(),
        }


def calibrate(observed, reference, evaluation):
    """Each argument consists of (D1, D2) scores, never pool eval into ref."""
    first, second = zip(*reference, strict=True)
    ref1 = torch.cat([s.value for s in first])
    cutoff = torch.cat([s.value for s in second]).quantile(0.95)

    def measure(pair):
        a, b = pair
        p = pvalues(a, ref1)
        selected = bh(p)
        replicated = selected & b.eligible & (b.value > cutoff)
        values = torch.stack(
            (
                (b.value * selected).mean(),
                replicated.double().mean(),
                uniform_distance(p),
            )
        )
        return values, p, selected, replicated

    values, p, sel, rep = measure(observed)
    null = torch.stack([measure(row)[0] for row in evaluation])
    return Calibration(values, null, p, sel, rep)


def score_basis(v, halves, n):
    return tuple(axis.score(z @ v, n) for z, axis in halves)


def two_pool(v, halves, n, ref, ev, seed):
    rng = torch.Generator(device=v.device).manual_seed(seed)

    def pool(size):
        return [score_basis(stiefel(*v.shape, rng), halves, n) for _ in range(size)]

    return calibrate(score_basis(v, halves, n), pool(ref), pool(ev))


def cross_evaluate(v0, vt, old, new, **options):
    """Rows are parent/current weights, columns are parent/current inputs."""
    return [[two_pool(v, z, **options).gain for z in (old, new)] for v in (v0, vt)]


def step_zero(by_axis, seed=0, draws=10000):
    """Holm-correct across all axes and metrics after averaging over layers."""
    tests = {}
    for name, results in sorted(by_axis.items()):
        values = torch.stack([r.metrics for r in results]).cpu().mean(0)
        pools = torch.stack([r.null for r in results]).cpu()
        rng = torch.Generator().manual_seed(seed)
        idx = torch.randint(pools.size(1), (draws, len(results)), generator=rng)
        samples = pools[torch.arange(len(results)), idx].mean(1)
        center = pools.mean((0, 1))
        for j, key in enumerate(("gain", "share", "uniform")):
            observed, dist = values[j] - center[j], samples[:, j] - center[j]
            if j != 2:
                observed, dist = observed.abs(), dist.abs()
            tests[f"{name}/{key}"] = (1 + int((dist >= observed).sum())) / (1 + draws)
    adjusted = {}
    previous = 0.0
    for i, key in enumerate(sorted(tests, key=tests.get)):
        previous = max(previous, min(1.0, (len(tests) - i) * tests[key]))
        adjusted[key] = previous
    return adjusted


def plant(v, j, signal, strength, rng):
    if not 0 <= strength <= 1:
        raise ValueError("mixture outside [0,1]")
    others = torch.cat([v[:, :j], v[:, j + 1 :]], 1)

    def residual(x):
        r = x - others @ (others.T @ x)
        if r.norm() < 1e-6:
            raise ValueError("degenerate plant")
        return r / r.norm()

    noise = residual(torch.randn(len(v), device=v.device, generator=rng))
    new = v.clone()
    new[:, j] = residual(strength * residual(signal) + (1 - strength) * noise)
    return new


def detection(
    v,
    signal,
    halves,
    n,
    ref,
    *,
    strengths=(0.0, 0.25, 0.5, 0.75, 1.0),
    repeats=20,
    seed=0,
):
    rng = torch.Generator(device=v.device).manual_seed(seed)
    refs = [score_basis(stiefel(*v.shape, rng), halves, n) for _ in range(ref)]
    ref1 = torch.cat([pair[0].value for pair in refs])
    cutoff = torch.cat([pair[1].value for pair in refs]).quantile(0.95)
    curve = {}
    for strength in strengths:
        hits = 0
        for r in range(repeats):
            j = r % v.shape[1]
            a, b = score_basis(plant(v, j, signal, strength, rng), halves, n)
            replicated = bh(pvalues(a, ref1)) & b.eligible & (b.value > cutoff)
            hits += int(replicated[j] | replicated[j + v.shape[1]])
        curve[strength] = hits / repeats
    return curve, min((s for s, h in curve.items() if h >= 0.8), default=None)


def panel(v, axes, *, seed, **options):
    """Bind each random stream to an axis name, independent of traversal order."""
    import hashlib

    def key(name):
        return int.from_bytes(
            hashlib.sha256(f"{seed}/{name}".encode()).digest()[:8], "big"
        )

    return {
        name: two_pool(v, data, seed=key(name), **options)
        for name, data in axes.items()
    }
