"""Signed-column contrasts. Every axis owns its rows, strata and calibration."""

from dataclasses import dataclass

import torch

from .spectral import stiefel

INTERACTION_FLOOR = 1e-3
# Rows among which the top N of a column are chosen: all of them, or only those whose
# stratum can tell the two sides apart.
TOP_POOLS = ("all", "eligible")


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
    raw: torch.Tensor | None
    coverage: torch.Tensor | None
    rare_source: torch.Tensor | None = None
    stat: torch.Tensor | None = None

    @property
    def test_value(self):
        return self.value if self.stat is None else self.stat


@dataclass
class Axis:
    """Behavior rows are consecutive (1 act, 0 act, 1 mention, 0 mention)."""

    label: torch.Tensor
    tokens: torch.Tensor | None = None
    source: torch.Tensor | None = None
    minimum: int = 5
    keep: torch.Tensor | None = None
    top_pool: str = "all"

    def __post_init__(self):
        if self.top_pool not in TOP_POOLS:
            raise ValueError(f"unknown top pool: {self.top_pool}")

    @classmethod
    def paired(cls, items, device="cpu"):
        return cls(torch.tensor([1, -1, -1, 1], device=device).repeat(items))

    def content_strata(self):
        """Return kept labels, token strata, pooled OV pairs and pre-pooling rarity."""
        label, tokens, source = self.label, self.tokens, self.source
        if self.keep is not None:
            label, tokens = label[self.keep], tokens[self.keep]
            if source is not None:
                source = source[self.keep]
        if source is None:
            return label, tokens, None, None
        pair = torch.stack((tokens, source), 1)
        _, ix, counts = torch.unique(
            pair, dim=0, return_counts=True, return_inverse=True
        )
        rare = (counts[ix] < self.minimum) | (source < 0)
        pair[rare, 0] = -1
        return label, tokens, pair, rare

    def content_contrasts(self, strata=None):
        """Last-token and optional source-adjusted contrasts on the kept rows."""
        label, tokens, pair, _ = strata or self.content_strata()
        yield kappa(label, tokens, self.minimum)
        if pair is not None:
            contrast, usable = kappa(label, pair, self.minimum)
            usable &= pair[:, 1] >= 0
            yield contrast * usable, usable

    def pool(self, strata=None):
        """Kept rows that every contrast can use, or None if all rows are ranked.

        The mask depends on tokens, labels and sources only, never on a direction. All
        strata are counted before any row is left out.
        """
        if self.tokens is None or self.top_pool == "all":
            return None
        usable = [ok for _, ok in self.content_contrasts(strata)]
        return torch.stack(usable).all(0)

    def counts(self, scores, n):
        label = self.label if self.keep is None else self.label[self.keep]
        pool = self.pool()
        eligible = label if pool is None else label[pool]
        return {
            "top_pool": self.top_pool,
            "n_total": len(label),
            "n_eligible": len(eligible),
            "n_selected": (scores.eligible.long() * n).tolist(),
            "background_frequency": (eligible > 0).double().mean().item()
            if len(eligible)
            else None,
        }

    def score(self, projection, n):
        if len(projection) != len(self.label):
            raise ValueError("panel size")
        # Bound temporary signed projections, masks and tie weights independently
        # of the number of columns in a rotation. Keep all + signs before all -.
        width = max(1, (2 << 20) // max(len(projection), 1))
        if projection.size(1) > width:
            parts = [self.score(block, n) for block in projection.split(width, dim=1)]

            def join(field):
                if getattr(parts[0], field) is None:
                    return None
                return torch.cat(
                    [getattr(p, field).view(2, -1) for p in parts], dim=1
                ).flatten()

            return Scores(*(join(field) for field in Scores.__annotations__))
        label = self.label
        if self.keep is not None:
            projection, label = projection[self.keep], label[self.keep]
        if n > len(projection):
            zeros = torch.zeros(
                2 * projection.size(1), device=projection.device, dtype=torch.double
            )
            rare = zeros if self.source is not None else None
            stat = zeros if self.tokens is None else None
            return Scores(zeros, zeros.bool(), zeros, zeros, rare, stat)
        signed = torch.cat([projection, -projection], 1)
        weights, enough = top_weights(signed, n)
        raw = weights.T @ (label > 0).double() / n
        if self.tokens is None:
            a, b, c, d = signed.reshape(-1, 4, signed.size(1)).unbind(1)
            raw_int = ((a - b) - (c - d)) * 0.25
            # Suppress cancellation roundoff in a purely additive design.
            tol = torch.finfo(signed.dtype).eps * (
                a.abs() + b.abs() + c.abs() + d.abs()
            )
            raw_int = raw_int.masked_fill(raw_int.abs() <= tol, 0).double()
            rms = raw_int.square().mean(0).sqrt()
            norm_int = raw_int / rms.masked_fill(rms == 0, 1)
            rank = (norm_int.repeat_interleave(4, dim=0) * label[:, None]).masked_fill(
                signed <= 0, 0
            )
            weights, enough = top_weights(rank, n)
            # Test the original cells before interaction ranking can mask a tie.
            iw = weights.view(-1, 4, signed.size(1)).sum(1)
            margin = (iw * tol.double()).sum(0)
            act_ok = (iw * (a - b).double()).sum(0) > margin
            role_ok = (iw * (a - c).double()).sum(0) > margin
            enough = enough & act_ok & role_ok
            value = (weights.T @ label.double() / n) * enough
            # Center the scale so a shared interaction survives normalization.
            # The relative floor also scales with the column for constant quads.
            int_std = raw_int.std(0, unbiased=False)
            x_rms = signed.double().square().mean(0).sqrt()
            denom = torch.maximum(int_std, INTERACTION_FLOOR * x_rms)
            stat = (
                (iw * raw_int).sum(0) / (n * denom.masked_fill(denom == 0, 1)) * enough
            )
            return Scores(value, enough, raw, enough.double(), stat=stat)
        values = []
        coverage = []
        strata = self.content_strata()
        pool = self.pool(strata)
        if pool is not None:
            # A score of zero is never selected, so these rows cannot fill a slot.
            weights, enough = top_weights(signed * pool[:, None], n)
        for contrast, usable in self.content_contrasts(strata):
            coverage.append(weights.T @ usable.double() / n)
            value = weights.T @ contrast / n
            # Cancellation of exact token ties can leave a few summation ulps.
            values.append(torch.where(value.abs() < 1e-14, 0.0, value))
        covered = coverage[0]
        eligible = enough & (covered >= 0.5 - 1e-14)
        is_rare = strata[3]
        rare = weights.T @ is_rare.double() / n if is_rare is not None else None
        return Scores(
            torch.stack(values).amin(0) * eligible, eligible, raw, covered, rare
        )


def pvalues(sample, reference):
    ref = reference.flatten().sort().values
    p = (1 + len(ref) - torch.searchsorted(ref, sample.test_value)).double() / (
        1 + len(ref)
    )
    return torch.where(sample.eligible, p, 1.0)


def bh(p, q=0.05, *, eligible=None):
    if eligible is not None:
        out = torch.zeros_like(eligible)
        if eligible.any():
            out[eligible] = bh(p[eligible], q=q)
        return out
    if not len(p):
        return torch.zeros_like(p, dtype=torch.bool)
    ranked = p.sort().values
    accepted = ranked <= q * torch.arange(
        1, len(p) + 1, device=p.device, dtype=p.dtype
    ) / len(p)
    return p <= torch.where(accepted, ranked, 0.0).max()


def uniform_distance(p, *, eligible=None):
    """KS discrepancy. Use the evaluation draws to account for ties/dependence."""
    if eligible is not None:
        p = p[eligible]
    if not len(p):
        return p.new_tensor(0.0)
    ordered = p.sort().values
    grid = torch.arange(1, len(p) + 1, device=p.device, dtype=p.dtype) / len(p)
    return torch.maximum((grid - ordered).max(), (ordered - grid + 1 / len(p)).max())


@dataclass
class Calibration:
    metrics: torch.Tensor  # Phi, replicated share, D1 KS and eligible share
    null: torch.Tensor
    p: torch.Tensor
    selected: torch.Tensor
    replicated: torch.Tensor
    eligibility: dict | None = None
    decided: bool = True

    @property
    def gain(self):
        return (self.metrics - self.null.mean(0))[0].item() if self.decided else None

    def summary(self):
        return {
            "status": "calibrated" if self.decided else "undecided",
            "null_eligibility": self.eligibility,
            "gain": self.gain,
            "phi": self.metrics[0].item(),
            "replicated_share": self.metrics[1].item(),
            "net_share": (self.metrics - self.null.mean(0))[1].item(),
            "uniform_ks": self.metrics[2].item(),
            "eligible_share": self.metrics[3].item(),
        }


def eligible_nulls(pairs, *, minimum=1):
    """Withhold the cutoff if either half lacks eligible reference columns."""
    pools, rates = [], {}
    for label, split in zip(
        ("discovery", "replication"), zip(*pairs, strict=True), strict=True
    ):
        values = torch.cat([s.test_value[s.eligible] for s in split])
        pools.append(values)
        rates[label] = len(values) / sum(s.value.numel() for s in split)
    supported = all(len(pool) >= minimum for pool in pools)
    return pools[0], pools[1].quantile(0.95) if supported else None, rates


def null_at_ceiling(ref1, cutoff, bounds):
    """Discovery counts ties and replication must strictly exceed its cutoff."""
    upper_1, upper_2 = bounds
    min_p = (1 + int((ref1 >= upper_1 - 1e-12).sum())) / (1 + len(ref1))
    return min_p > 0.05 or upper_2 <= cutoff.item() + 1e-12


def calibrate(observed, reference, evaluation, *, bounds=None):
    """Each argument consists of (D1, D2) scores, never pool eval into ref."""
    total_ref = sum(s.value.numel() for s, _ in reference)
    # Only micro-tests may have fewer than 20 columns in the entire design.
    minimum = 1 if total_ref < 20 else 20
    ref1, cutoff, rates = eligible_nulls(reference, minimum=minimum)
    _, _, ev_rates = eligible_nulls(evaluation)
    decided = cutoff is not None and (total_ref < 20 or 1 / (1 + len(ref1)) <= 0.05)
    if decided and bounds is not None:
        decided = not null_at_ceiling(ref1, cutoff, bounds)

    def measure(pair):
        a, b = pair
        p = pvalues(a, ref1)
        selected = (
            bh(p, eligible=a.eligible) if decided else torch.zeros_like(a.eligible)
        )
        replicated = (
            selected & b.eligible & (b.test_value > cutoff) if decided else selected
        )
        values = torch.stack(
            (
                (b.value * selected).mean(),
                replicated.double().mean(),
                uniform_distance(p, eligible=a.eligible),
                a.eligible.double().mean(),
            )
        )
        return values, p, selected, replicated

    values, p, sel, rep = measure(observed)
    null = torch.stack([measure(row)[0] for row in evaluation])
    return Calibration(
        values, null, p, sel, rep, {"reference": rates, "evaluation": ev_rates}, decided
    )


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


def step_zero(by_axis, seed=0, draws=10000, *, raw=False):
    """Average over layers, optionally correcting the metrics within each axis."""
    tests = {}
    for name, results in sorted(by_axis.items()):
        values = torch.stack([r.metrics for r in results]).cpu().mean(0)
        pools = torch.stack([r.null for r in results]).cpu()
        if len(results) == 1:
            samples = pools[0]
        else:
            rng = torch.Generator().manual_seed(seed)
            idx = torch.randint(pools.size(1), (draws, len(results)), generator=rng)
            samples = pools[torch.arange(len(results)), idx].mean(1)
        center = pools.mean((0, 1))
        for j, key in enumerate(("gain", "share", "uniform", "eligible")):
            observed, dist = values[j] - center[j], samples[:, j] - center[j]
            if j != 2:
                observed, dist = observed.abs(), dist.abs()
            tests[f"{name}/{key}"] = (1 + int((dist >= observed).sum())) / (
                1 + len(samples)
            )
    if raw:
        return tests
    return {
        k: p
        for name in by_axis
        for k, p in holm(
            {k: v for k, v in tests.items() if k.startswith(name + "/")}
        ).items()
    }


def holm(tests):
    adjusted = {}
    previous = 0.0
    for i, key in enumerate(sorted(tests, key=tests.get)):
        previous = max(previous, min(1.0, (len(tests) - i) * tests[key]))
        adjusted[key] = previous
    return adjusted


def plant(v, j, signal, strength, rng):
    if not 0 <= strength <= 1:
        raise ValueError("mixture outside [0,1]")
    if not torch.isfinite(signal).all() or signal.norm() == 0:
        raise ValueError("degenerate plant")
    unit = signal / signal.norm()
    noise = torch.randn(len(v), device=v.device, dtype=v.dtype, generator=rng)
    noise -= unit * (unit @ noise)
    direction = strength * unit + (1 - strength) * torch.nn.functional.normalize(
        noise, dim=0
    )
    u = direction / direction.norm()
    # Reflect the whole frame. Choose the sign to avoid subtracting near equals.
    h = v[:, j] + torch.copysign(u.new_tensor(1.0), v[:, j] @ u) * u
    new = v - torch.outer(h, (2 / (h @ h)) * (h @ v))
    new[:, j] = u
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
    ref1, cutoff, _ = eligible_nulls(refs, minimum=20)
    if cutoff is None:
        return {}, None
    curve = {}
    for strength in strengths:
        hits = 0
        for r in range(repeats):
            j = r % v.shape[1]
            a, b = score_basis(plant(v, j, signal, strength, rng), halves, n)
            selected = bh(pvalues(a, ref1), eligible=a.eligible)
            replicated = selected & b.eligible & (b.test_value > cutoff)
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
