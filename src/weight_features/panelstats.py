"""Alignment of a write with a contrast, its credits and exact panel tests."""

from itertools import permutations

import torch
from torch.nn.functional import normalize

# Grid sizes that all models complete together. Fewer points support no conclusion.
GRID_SIZES = (3, 6, 9, 12)
CONFIRMATORY = 9
FAMILY_LEVEL, LEAVE_OUT_LEVEL = 0.01, 0.05


def alignment(matrix, a, b, *, norm=None):
    """Excess gain of a write along contrasts a and b [inputs, axes] of two halves.

    d <M a, M b> / |M|^2 - <a, b> for unit columns. An input rotation drawn from the
    Haar measure makes the expectation zero, and the scale of M cancels.
    """
    a, b = (normalize(x.double(), dim=0) for x in (a, b))
    matrix = matrix.double()
    gain = ((matrix @ a) * (matrix @ b)).sum(0)
    total = matrix.square().sum() if norm is None else norm
    return len(a) * gain / total - (a * b).sum(0)


def band_alignment(coordinates_a, coordinates_b, inner, energies, size):
    """alignment() of several bands at once, on the denominator of the whole write.

    coordinates [bands of rows, axes] hold U_B.T @ M @ unit contrast. The terms of
    disjoint bands add up to the value of their union.
    """
    total = energies["all"].sum()
    result = {}
    for name, rows in energies["ranges"].items():
        gain = (coordinates_a[rows] * coordinates_b[rows]).sum(0)
        share = energies["all"][rows].sum() / total
        result[name] = size * gain / total - share * inner
    return result


def rotation_null(squares, size, a, b, draws, rng, *, chunk=25):
    """alignment() of M R for Haar rotations R, as [draws, bands, axes].

    squares [bands, r] holds the squared singular values that belong to each band,
    and zero elsewhere. The value depends on R only through the frame that spans all
    contrasts, so no rotation of the whole input space is drawn. The first row must
    be the whole spectrum.
    """
    a, b = (normalize(x.double(), dim=0) for x in (a, b))
    axes, r = a.size(1), squares.size(1)
    q, t = torch.linalg.qr(torch.cat([a, b], 1))
    p = q.size(1)
    ta, tb = t[:, :axes], t[:, axes:]
    squares = squares.double()
    total = squares[0].sum()
    shares = squares.sum(1) / total
    inner = (a * b).sum(0)
    found = []
    for start in range(0, draws, chunk):
        count = min(chunk, draws - start)
        g = torch.randn(
            count, size, p, dtype=torch.double, device=rng.device, generator=rng
        ).to(a)
        lower = torch.linalg.cholesky(g.transpose(1, 2) @ g)
        top = g[:, :r]
        for_bands = torch.einsum("cip,bi,ciq->cbpq", top, squares, top)
        half = torch.linalg.solve_triangular(lower[:, None], for_bands, upper=False)
        middle = torch.linalg.solve_triangular(
            lower[:, None], half.transpose(2, 3), upper=False
        )
        gain = torch.einsum("pa,cbpq,qa->cba", ta, middle, tb)
        found.append(size * gain / total - shares[:, None] * inner)
    return torch.cat(found)


def max_t(observed, null):
    """Step-down max-T p-values of cells, from joint null draws [draws, cells].

    Every cell is standardized with the mean and deviation of its own null, so no
    single high-variance cell dominates the maximum.
    """
    mean, sd = null.mean(0), null.std(0)
    if not (sd > 0).all():
        raise ValueError("a null distribution is degenerate")
    z, draws = (observed - mean) / sd, (null - mean) / sd
    order = z.argsort(descending=True)
    # The maximum of a cell runs over itself and all less extreme cells.
    running = draws[:, order].flip(1).cummax(1).values.flip(1)
    p = (1 + (running >= z[order] - 1e-12).sum(0)).double() / (1 + len(null))
    adjusted = torch.empty_like(p)
    adjusted[order] = p.cummax(0).values
    return z, adjusted, running[:, 0]


def shapley_credit(new_new, old_new, new_old, old_old):
    """Weight and input credit of one interval, from asinh of four alignments.

    The first word names the checkpoint of the weights, the second that of the
    inputs. Both credits add up to the whole change.
    """
    nn, on, no, oo = (torch.asinh(x) for x in (new_new, old_new, new_old, old_old))
    weights = 0.5 * ((nn - on) + (no - oo))
    inputs = 0.5 * ((nn - no) + (on - oo))
    return weights, inputs


def normal_scores(x):
    """Rank-based normal scores along time. Ties share their mean rank."""
    x = x.double()
    below = (x[..., None] > x[..., None, :]).sum(-1)
    equal = (x[..., None] == x[..., None, :]).sum(-1)
    rank = below + (equal + 1) / 2
    level = (rank - 0.375) / (x.size(-1) + 0.25)
    return torch.special.ndtri(level)


def center(x):
    """Remove the mean of every concept and of every interval."""
    return x - x.mean(0, True) - x.mean(1, True) + x.mean()


def matched(dx, dy):
    """Correlation under every assignment of X trajectories to concepts.

    dx and dy are [axes, intervals]. The first entry is the true pairing. Whole
    trajectories move, so autocorrelation and unequal variances over time stay.
    """
    if dx.shape != dy.shape or dx.ndim != 2 or not torch.isfinite(dx + dy).all():
        raise ValueError("trajectories must be finite and of one shape")
    if any((v.amax(1) == v.amin(1)).any() for v in (dx, dy)):
        raise ValueError("degenerate trajectory")
    x, y = (center(normal_scores(v)) for v in (dx, dy))
    scale = x.norm() * y.norm()
    if scale < 1e-12:
        raise ValueError("degenerate trajectory")
    orders = [list(order) for order in permutations(range(len(x)))]
    return torch.stack([(x[order] * y).sum() / scale for order in orders])


def family_test(tables, families):
    """Exact p-value of the mean correlation. One permutation serves a family.

    tables maps each model to matched(), families each model to its family. Models of
    one family are no independent evidence, so they are permuted together.
    """
    names = sorted({families[m] for m in tables})
    groups = [
        torch.stack([tables[m] for m in tables if families[m] == f]).sum(0)
        for f in names
    ]
    total = groups[0]
    for group in groups[1:]:
        total = (total[:, None] + group).flatten()
    observed = sum(group[0] for group in groups)
    hits = int((total >= observed - 1e-12).sum())
    return {
        "mean": observed.item() / len(tables),
        "p": hits / len(total),
        "permutations": len(total),
        "families": names,
    }


def concept_test(dx, dy, families):
    """Per-model and combined tests with the verdict that the protocol fixes.

    dx and dy map each model to [axes, intervals] increments. All models must have
    the same grid. The null hypothesis is that X trajectories are exchangeable
    between concepts once the shared course of training is removed.
    """
    shapes = {tuple(x.shape) for x in (*dx.values(), *dy.values())}
    if set(dx) != set(dy) or len(shapes) != 1:
        raise ValueError("every model needs the same concepts and grid")
    tables = {m: matched(dx[m], dy[m]) for m in dx}
    models = {
        m: {
            "rho": t[0].item(),
            "rank": 1 + int((t[1:] >= t[0] - 1e-12).sum()),
            "p": int((t >= t[0] - 1e-12).sum()) / len(t),
        }
        for m, t in tables.items()
    }
    combined = family_test(tables, families)
    left = {}
    if len(combined["families"]) > 1:
        for family in combined["families"]:
            kept = {m: t for m, t in tables.items() if families[m] != family}
            left[family] = family_test(kept, families)["p"]
    joint = (
        len(left) > 1
        and combined["p"] <= FAMILY_LEVEL
        and all(row["rho"] > 0 for row in models.values())
        and all(p <= LEAVE_OUT_LEVEL for p in left.values())
    )
    return {
        "models": models,
        "combined": combined,
        "intersection_union_p": max(row["p"] for row in models.values()),
        "leave_one_family_out": left,
        "holds_jointly": joint,
        "holds_in_each_model": all(row["rank"] == 1 for row in models.values()),
    }


def lagged(dx, dy, lag):
    """Shift X by whole intervals against Y. The ends are cut and never wrap."""
    if not lag:
        return dx, dy
    if abs(lag) >= dx.size(1):
        raise ValueError("lag exceeds the trajectory")
    return (dx[:, :-lag], dy[:, lag:]) if lag > 0 else (dx[:, -lag:], dy[:, :lag])


def grade(points, complete):
    """What a grid of this size may be used for."""
    if points not in GRID_SIZES:
        raise ValueError(f"no complete tier has {points} checkpoints")
    if points == 3:
        return "three-anchor provenance"
    if points < CONFIRMATORY or not complete:
        return "interim"
    return "confirmatory"


def verdict(result, status):
    """Name the supported statement. An interim grid never supports any."""
    if status != "confirmatory":
        return "interim, no conclusion"
    if result["holds_in_each_model"] and result["holds_jointly"]:
        return "holds in each of the six models"
    if result["holds_jointly"]:
        return "holds over the six models jointly"
    return "no concept-specific association detected"


def common_grid(finished, tiers):
    """The largest nested grid that every model has finished.

    finished maps each model to the points n with a complete trace.
    """
    shared = set.intersection(*(set(points) for points in finished.values()))
    grid = []
    for name in ("A", "B", "C"):
        if not set(tiers[name]) <= shared:
            break
        grid += tiers[name]
    if not grid and set(tiers["A0"]) <= shared:
        return sorted(tiers["A0"])
    return sorted(grid)


def provenance(steps, bands, *, rng=None, draws=8):
    """Share of each pretraining step in later read subspaces.

    steps holds the pretraining increments D_j of one write, bands orthonormal read
    bases P of a post-training update. excess is |D P|^2 / |D|^2 - rank / d, which is
    zero in expectation for a Haar subspace. credit is <D_j P, D P> / |D P|^2 with the
    sum D of all steps. Credits add up to one and may be negative. null holds the
    same excess for random subspaces of equal rank.
    """
    steps = [x.double() for x in steps]
    total = sum(steps)
    result = {}
    for name, basis in bands.items():
        if rng is not None:
            from .data import digest

            local = torch.Generator(device=rng.device).manual_seed(
                int(digest([rng.initial_seed(), name])[:15], 16)
            )
        basis = basis.double()
        rank, size = basis.size(1), basis.size(0)
        if not rank:
            result[name] = {"rank": 0, "steps": None}
            continue
        whole = total @ basis
        energy = whole.square().sum()
        rows = []
        for step in steps:
            part, norm = step @ basis, step.square().sum()
            share = (part.square().sum() / norm).item() if norm else 0.0
            rows.append(
                {
                    "numerator": part.square().sum().item(),
                    "denominator": norm.item(),
                    "share": share,
                    "excess": share - rank / size,
                    "credit": ((part * whole).sum() / energy).item()
                    if energy
                    else None,
                }
            )
        null = []
        for _ in range(draws if rng is not None else 0):
            g = torch.randn(
                size, rank, dtype=torch.double, device=local.device, generator=local
            ).to(basis)
            q = torch.linalg.qr(g).Q
            null.append(
                [
                    ((x @ q).square().sum() / x.square().sum()).item() - rank / size
                    if x.any()
                    else 0.0
                    for x in steps
                ]
            )
        result[name] = {"rank": rank, "steps": rows, "null_excess": null}
    return result
