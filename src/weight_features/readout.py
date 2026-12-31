"""Linear contrast probes fitted on discovery, scored once on replication."""

from copy import copy

import torch

from .data import pack_tensor, unpack_tensor
from .selectivity import kappa


def contrast(axis):
    if axis.tokens is None:
        return axis.label.float() * 0.25
    result = torch.zeros_like(axis.label, dtype=torch.float32)
    keep = axis.keep
    result[keep] = kappa(axis.label[keep], axis.tokens[keep], axis.minimum)[0].float()
    return result


class Discovery:
    """Stream D1 moments in input coordinates, sharing the observed forward."""

    def __init__(self, sample, names, basis, *, readout):
        self.keep, self.labels, self.fit, self.second = {}, {}, {}, {}
        for name in names:
            axis = sample.axis(name)
            keep = axis.keep if axis.tokens is not None else torch.ones_like(axis.label)
            self.keep[name] = (keep.float() / keep.sum()).to(basis)
            self.second[name] = basis.new_zeros(len(basis))
            if readout:
                self.labels[name] = contrast(axis).to(basis)
                self.fit[name] = basis.new_zeros(len(basis))

    def blank(self):
        """The same sums, empty, for one range of rows."""
        part = copy(self)
        for field in ("fit", "second"):
            sums = getattr(self, field)
            setattr(part, field, {k: torch.zeros_like(v) for k, v in sums.items()})
        return part

    def pack(self):
        return {
            field: {k: pack_tensor(v) for k, v in getattr(self, field).items()}
            for field in ("fit", "second")
        }

    def add(self, packed):
        for field, sums in packed.items():
            for name, value in sums.items():
                total = getattr(self, field)[name]
                total.add_(unpack_tensor(value).to(total))

    def __call__(self, offset, z):
        rows = slice(offset, offset + len(z))
        square = z.square()
        for name, keep in self.keep.items():
            self.second[name].add_(keep[rows] @ square)
        for name, label in self.labels.items():
            self.fit[name].add_(label[rows] @ z)


def heldout(axis, predictions):
    """Within-token correlation or mean interaction divided by its RMS."""
    x = predictions.double()
    if axis.tokens is None:
        a, b, c, d = x.reshape(-1, 4, x.size(1)).unbind(1)
        effect = (a - b) - (c - d)
        num = effect.mean(0)
        den = effect.square().mean(0).sqrt()
    else:
        label = contrast(axis).double()
        eligible = label != 0
        if not eligible.any():
            return None
        label, x = label[eligible], x[eligible]
        _, idx, counts = torch.unique(
            axis.tokens[eligible], return_inverse=True, return_counts=True
        )
        totals = x.new_zeros(len(counts), x.size(1)).index_add_(0, idx, x)
        x = x - (totals / counts[:, None])[idx]
        num = label @ x
        den = label.norm() * x.norm(dim=0)
    return num / den.masked_fill(den == 0, 1)


def haar_directions(fit, rank, draws, rng, *, singular_values=None):
    """Sample normalized V diag(s²) V.T fit without forming dense Haar frames.

    For a fixed unit u, V.T u has uniform sphere coordinates. Conditional
    on the cosine with u, the perpendicular direction is uniform. A rank-r
    projector has r unit singular values and zeros elsewhere.
    """
    d = len(fit)
    u = torch.nn.functional.normalize(fit, dim=0)[:, None]
    if singular_values is None and rank == d:
        return u.expand(-1, draws)
    coords = torch.randn(d, draws, device=fit.device, generator=rng).square()
    if singular_values is None:
        t = coords[:rank].sum(0) / coords.sum(0)
    else:
        weights = (singular_values / singular_values[0]).square()
        active = coords[: len(weights)]
        # Squared cosine of u and W.T W u, including any null space.
        t = (weights @ active).square() / (coords.sum(0) * (weights.square() @ active))
    t = t.clamp(0, 1)
    h = torch.randn(d, draws, device=fit.device, generator=rng)
    h = torch.nn.functional.normalize(h - u * (u.T @ h), dim=0)
    return u * t.sqrt() + h * (1 - t).sqrt()


def nested_readout(spec, weight, calibration, fit, axis, predict, draws, seed):
    """For map A, fit A @ fit on D1, then score z2 @ A.T @ A @ fit."""
    null = calibration.null[:, 0]
    result = {
        "stable_rank": (weight.square().sum() / spec.s[0].square()).item(),
        "level1_single_axis": {
            "phi": calibration.metrics[0].item(),
            "null_mean": null.mean().item(),
            "null_p95": null.quantile(0.95).item(),
            "gain": calibration.gain,
        },
    }
    if not torch.isfinite(fit).all():
        raise FloatingPointError("nonfinite discovery contrast")
    if not fit.norm() or not contrast(axis).any():
        return {**result, "status": "unresolved by this panel"}
    rng = torch.Generator(device=fit.device).manual_seed(seed)
    levels = {
        "level2_subspace_10pct": (spec.v.shape[1], spec.v @ (spec.v.T @ fit)),
        "level3_subspace_20pct": (spec.v20.shape[1], spec.v20 @ (spec.v20.T @ fit)),
        "level3_full_write": (spec.rank, weight.T @ (weight @ fit)),
    }
    # Only projectors can share a rank-matched null.
    nulls = {
        r: haar_directions(fit, r, draws, rng)
        for r in sorted({spec.v.shape[1], spec.v20.shape[1]})
    }
    nulls["level3_full_write"] = haar_directions(
        fit, spec.rank, draws, rng, singular_values=spec.full_s
    )
    observed = torch.stack([fit, *(w for _, w in levels.values())], dim=1)
    directions = torch.cat([observed, *nulls.values()], dim=1)
    scores = heldout(axis, predict(directions))
    result["level4_full_input"] = {"raw": scores[0].item(), "rank": len(fit)}
    baselines = dict(zip(nulls, scores[len(levels) + 1 :].split(draws), strict=True))
    for i, (name, (rank, _)) in enumerate(levels.items(), 1):
        raw = scores[i].item()
        baseline = baselines[name if name in baselines else rank].mean().item()
        result[name] = {
            "rank": rank,
            "raw": raw,
            "null_mean": baseline,
            "gain": raw - baseline,
        }
    return result


RIDGES = (1e-3, 1e-2, 1e-1, 1.0)


def ridge_weights(x, label, penalties=RIDGES):
    """Solve all scaled ridge systems in the smaller of feature and sample space."""
    x = x.double()
    x = x - x.mean(0)
    dual = x.size(1) > len(x)
    design = x if dual else x.T
    gram = design @ design.T / len(x)
    tau = gram.trace() / x.size(1)
    if not torch.isfinite(tau):
        raise FloatingPointError("nonfinite training covariance")
    if tau <= 0:
        return None
    eig, q = torch.linalg.eigh(gram)
    right = label.to(x) if dual else x.T @ label.to(x)
    solution = q @ (
        (q.T @ right)[:, None]
        / (eig.clamp_min(0)[:, None] + tau * x.new_tensor(penalties))
    )
    return x.T @ solution if dual else solution


def ridge_readout(x1, x2, axis1, axis2, clusters=None, *, seed=0):
    """Five grouped discovery folds. x1 and x2 are unscaled band coordinates."""
    from .selectivity import kappa

    if not x1.size(1):
        return None
    paired = axis1.tokens is None
    keep = torch.ones(len(x1), dtype=torch.bool) if paired else axis1.keep
    x = x1[keep].float()
    if clusters is None:
        clusters = torch.arange(len(x1) // (4 if paired else 1))
    ids = clusters.repeat_interleave(4) if paired else clusters[keep]
    groups, index = ids.unique(return_inverse=True)
    if len(groups) < 5:
        return None
    folds = (
        torch.randperm(len(groups), generator=torch.Generator().manual_seed(seed))[
            index
        ]
        % 5
    )
    label = axis1.label[keep]

    def target(rows):
        if paired:
            return label[rows].float() / 4
        return kappa(label[rows], axis1.tokens[keep][rows], axis1.minimum)[0].float()

    scores, traces = [], []
    for fold in range(5):
        train = folds != fold
        y = target(train)
        # Restrict the validation contrast to the fold. A token may be sparse here.
        val = (
            label[~train].float() / 4
            if paired
            else kappa(label[~train], axis1.tokens[keep][~train], 2)[0].float()
        )
        if not y.any() or not val.any():
            return None
        w = ridge_weights(x[train], y)
        if w is None:
            return None
        preds = x[~train].double() @ w
        scores.append(
            torch.nn.functional.cosine_similarity(
                preds - preds.mean(0), val.to(preds)[:, None], dim=0
            )
        )
        # Each held-out contrast spans at most one dimension.
        r = x[~train].double().T @ val.to(preds)
        if not r.norm():
            return None
        traces.append(
            torch.nn.functional.cosine_similarity(w, r[:, None], dim=0).square()
        )
    cv = torch.stack(scores)
    best = int(cv.mean(0).argmax())
    y = contrast(axis1)[keep]
    w = ridge_weights(x, y, [RIDGES[best]])
    if w is None or not y.any():
        return None
    raw = x.double().T @ y.to(w)
    scores = heldout(axis2, (x2.double() @ torch.cat((raw[:, None], w), 1)).cpu())
    if scores is None:
        return None
    rank = x.size(1)
    t = torch.stack(traces)[:, best]
    return {
        "rank": rank,
        "lambda": RIDGES[best],
        "cv": cv.mean(0).tolist(),
        "raw": scores[0].item(),
        "ridge": scores[1].item(),
        "T_f": t.tolist(),
        "chance": 1 / rank,
        "T_f_adj": ((t - 1 / rank) / (1 - 1 / rank)).tolist() if rank > 1 else None,
    }
