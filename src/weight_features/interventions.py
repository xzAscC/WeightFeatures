"""Reversible edits, calibration on held-out prefixes and paired decisions."""

import math
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .data import GUARDS
from .models import layers
from .subspaces import Component

# A control matches an edit if its energy agrees to this relative tolerance.
MATCH = 1e-4
# FP64 rounding of a mean or an interval. Score bounds such as 6 of 200 items are
# ties with a threshold of 0.03 and must not fall on either side of it.
EDGE = 1e-12
# Built-in choices between two answers stand in for the benchmarks of a claim.
TIERS = ("full_benchmark", "likelihood_benchmark", "proxy")
# Draws of either kind of control in the protocol.
REQUIRED_CONTROLS = 20
CLAIMS = {
    1: "selective_effect",
    2: "double_dissociation",
    3: "triple_dissociation",
}


@dataclass
class Reads:
    """FP64 coordinates of inputs in the read basis that all controls share.

    They replace the full inputs, which would not fit for many layers.
    """

    values: torch.Tensor


@contextmanager
def forwarded(module, target):
    """Run target in place of module, which then needs no memory of its own."""
    own = module.__dict__.get("forward")

    def forward(*args, **kwargs):
        return target(*args, **kwargs)

    module.forward = forward
    try:
        yield
    finally:
        if own is None:
            del module.forward
        else:
            module.forward = own


@contextmanager
def replace_group(current, parent, group):
    """Swap in one parent group. An idle parent lends only these modules.

    The replaced modules wait on the CPU, so the swap adds no memory to the
    accelerator even if it covers every layer.
    """
    if group not in ("down", "o_proj", "down+o_proj", "read"):
        raise ValueError(group)
    with ExitStack() as stack:
        for a, b in zip(layers(current), layers(parent), strict=True):
            attrs = {
                "down": ["down", "mlp_post"],
                "o_proj": ["out", "attn_post"],
                "down+o_proj": ["down", "mlp_post", "out", "attn_post"],
                "read": ["read_norm", "gate", "up"],
            }[group]
            pairs = [(getattr(a, attr), getattr(b, attr)) for attr in attrs]
            activation = getattr(a.block.mlp, "act_fn", None)
            if (
                group == "read"
                and isinstance(activation, torch.nn.Module)
                and any(True for _ in activation.parameters())
            ):
                pairs.append((activation, b.block.mlp.act_fn))
            for mod, prev in pairs:
                if mod is None and prev is None:
                    continue
                weights = [next(m.parameters(), None) for m in (mod, prev)]
                here, home = [None if w is None else w.device for w in weights]
                if None not in (here, home) and here != home:
                    stack.callback(mod.to, here)
                    mod.to("cpu")
                    stack.callback(prev.to, home)
                    prev.to(here)
                stack.enter_context(forwarded(mod, prev))
        yield


@torch.no_grad()
def group_gate(
    current, parent, scorer, epsilon=0.03, *, groups=("down", "read"), gain=False
):
    """scorer returns an oriented, higher-is-better score for each concept."""
    baseline = scorer(current, "baseline")
    result = {}
    for group in groups:
        with replace_group(current, parent, group):
            replaced = scorer(current, group)
            result[group] = {
                key: (replaced[key] - baseline[key]) * (1 if gain else -1)
                for key in baseline
            }
    # A drop of exactly epsilon, such as 6 of 200 items, must stay a tie.
    result["eligible"] = {
        key: value > epsilon + 1e-12 for key, value in result[groups[0]].items()
    }
    return result


def write(matrix, x):
    """FP32 write of a Component, or of a dense [width, inputs] matrix.

    Autocast is off here so that calibration and the edit hook share a precision.
    """
    if isinstance(x, Reads):
        return matrix.lift(x.values)
    with torch.autocast(device_type=x.device.type, enabled=False):
        if isinstance(matrix, Component):
            return matrix.apply(x)
        return F.linear(x.float(), matrix.float())


@contextmanager
def edit(layer, matrix, alpha, *, transplant=False):
    sign = 1 if transplant else -1

    def hook(module, args, out):
        return out.float() + sign * alpha * write(matrix, args[0])

    handle = layer.down.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


def span_basis(span):
    """Orthonormalize a checked span once for all draws at this site."""
    if span.size(1) > span.size(0) or not torch.isfinite(span).all():
        raise ValueError("span is not orthonormal")
    sd = span.double()
    eye = torch.eye(sd.size(1), device=sd.device, dtype=torch.double)
    u, r = torch.linalg.qr(sd)
    # Small Gram entries alone allow a rank defect in high dimensions.
    if not (
        (sd.T @ sd - eye).abs().max() <= 1e-3 and (r.diagonal().abs() >= 0.5).all()
    ):
        raise ValueError("span is not orthonormal")
    return u


def random_write(component, rng, span=None, *, factored=False):
    q = component.q
    d, m = q.shape
    if m == 0 or 2 * m > (d if span is None else span.size(1)):
        raise ValueError("insufficient orthogonal dimensions")
    qd = q.double()
    if not torch.isfinite(qd).all():
        raise ValueError("nonfinite component")
    x = torch.randn(d, m, device=q.device, dtype=torch.double, generator=rng)
    if span is not None:
        u = span if factored else span_basis(span)
        if not torch.allclose(u @ (u.T @ qd), qd, atol=2e-5):
            raise ValueError("component outside span")
        x = u @ (u.T @ x)
    basis = torch.linalg.qr(qd).Q
    x = x - basis @ (basis.T @ x)
    if torch.linalg.matrix_rank(x, atol=1e-6) < m:
        raise ValueError("insufficient orthogonal dimensions")
    # QR alone fixes the sign of each column, so controls would not be symmetric.
    q_ctrl, r = torch.linalg.qr(x)
    q_ctrl = q_ctrl * torch.where(r.diagonal() < 0, -1.0, 1.0)
    return Component(q_ctrl.to(q), component.read, component.gap)


def prefix_mismatch(component, control, z):
    """Largest norm difference between the FP32 edits that are applied."""
    a, b = [c.apply(z).double().norm(dim=-1) for c in (component, control)]
    return (a - b).abs().max().item()


def dose_energy(post, y, delta):
    return (post(y + delta) - post(y)).square().sum(-1)


def write_energy(post, y, delta):
    """dose_energy per prefix, exact where no output norm makes y matter.

    The FP32 sum y + delta would round a small edit away before the difference.
    """
    if isinstance(post, nn.Identity):
        return delta.double().square().sum(-1)
    return dose_energy(post, y, delta)


def matches(energy, target):
    """Whether an energy equals its target. No energy never matches a positive one."""
    if target <= 0:
        return energy == 0
    # The slack only covers the rounding of this comparison.
    return energy > 0 and abs(energy - target) <= MATCH * target * (1 + 1e-9)


def dose_grid(energy, maximum=128.0, *, stop_at=None):
    """Resolve interior peaks before bisection, including beyond unit scale."""
    grid = [(0.0, 0.0)]
    lo, hi = 0.0, min(1.0, maximum)
    while lo < maximum:
        for i in range(1, 65):
            scale = lo + (hi - lo) * i / 64
            value = energy(scale)
            if not math.isfinite(value):
                raise FloatingPointError("nonfinite control energy")
            grid.append((scale, value))
            if stop_at is not None and value >= stop_at:
                return grid
        lo, hi = hi, min(2 * hi, maximum)
    return grid


def match_scale(energy, target, *, maximum=128.0, grid=None):
    if not math.isfinite(target) or target < 0:
        raise ValueError("invalid energy")
    if target == 0:
        return 0.0
    if grid is None:
        grid = dose_grid(energy, maximum)
    # No crossing is possible above the achievable sampled ceiling. At the
    # ceiling, bisection would only return a rounded copy of the peak dose.
    peak, ceiling = max(grid, key=lambda pair: pair[1])
    if target >= ceiling or ceiling - target <= 1e-6 * target:
        return peak
    lo = 0.0
    for hi, value in grid:
        if value >= target:
            break
        lo = hi
    for _ in range(32):
        mid = (lo + hi) / 2
        if energy(mid) < target:
            lo = mid
        else:
            hi = mid
    # Energies this small are FP32 steps. The caller compares what was reached.
    if not abs(energy(hi) - target) <= max(1e-12, MATCH * target):
        raise ValueError("dose calibration did not converge")
    return hi


def smallest_dose(post, y, delta, target, full):
    """The smallest dose in [0, 1] whose edit has the target energy.

    full is the energy at dose one. Only without an output norm does the energy
    grow with the dose. With one it can pass the target earlier.
    """
    if isinstance(post, nn.Identity):
        return 1.0 if target >= full else math.sqrt(target / full)
    return match_scale(
        lambda a: write_energy(post, y, a * delta).mean().item(), target, maximum=1.0
    )


def scale_control(layer, control, target, calibrate, sign):
    """Find the smallest scale at which one control has the target energy."""
    requested = target.mean().item()
    if not math.isfinite(requested) or requested < 0:
        raise FloatingPointError("invalid target energy")
    if requested == 0:
        return {
            "scale": 0.0,
            "matched": True,
            "energy": 0.0,
            "max_abs_mismatch": 0.0,
        }
    y, z = calibrate(layer)
    return scale_perturbation(layer.mlp_post, y, sign * write(control, z), target)


def scale_perturbation(post, y, delta, target):
    """Match the measured post-norm change at the actual read positions."""
    requested = target.mean().item()
    if not math.isfinite(requested) or requested < 0:
        raise FloatingPointError("invalid target energy")

    def energies(a):
        return write_energy(post, y, a * delta)

    def mean_energy(a):
        return energies(a).mean().item()

    if isinstance(post, nn.Identity):
        # The energy is quadratic in the scale.
        unit = mean_energy(1.0)
        if not math.isfinite(unit):
            raise FloatingPointError("nonfinite control energy")
        alpha = min(128.0, math.sqrt(requested / unit)) if unit else 0.0
    else:
        grid = dose_grid(mean_energy, stop_at=requested)
        ceiling = max(v for _, v in grid)
        alpha = match_scale(mean_energy, min(requested, ceiling), grid=grid)
    actual = energies(alpha)
    return {
        "scale": alpha,
        "matched": matches(actual.mean().item(), requested),
        "energy": actual.mean().item(),
        "max_abs_mismatch": (actual - target.to(actual)).abs().max().item(),
    }


@torch.no_grad()
@contextmanager
def sequential(layers_and_controls, targets, calibrate, *, transplant=False, unit=None):
    """calibrate(layer) replays the model under all earlier control edits.

    It returns unnormalized y and read z at the registered calibration positions,
    or None and Reads if the layer has no output norm. Earlier controls change z,
    so the scale of a later layer differs from the dose even without a norm.
    unit(i, compute) may cache the result of layer i, which then needs no replay.
    """
    sign = 1 if transplant else -1
    unit = unit or (lambda i, compute: compute())
    report = []
    with ExitStack() as stack:
        rows = zip(layers_and_controls, targets, strict=True)
        for i, ((layer, control), target) in enumerate(rows):
            row = unit(
                i,
                lambda layer=layer, control=control, target=target: scale_control(
                    layer, control, target, calibrate, sign
                ),
            )
            report.append(row)
            if row["scale"]:
                stack.enter_context(
                    edit(layer, control, row["scale"], transplant=transplant)
                )
        yield report


def benchmark_items(groups, count, device=None):
    """Item numbers of every benchmark. Without groups all items form one."""
    if groups is None:
        return [torch.arange(count, device=device)]
    groups = torch.as_tensor(groups, device=device)
    if groups.shape != (count,):
        raise ValueError("every item needs one benchmark")
    return [torch.where(groups == group)[0] for group in groups.unique()]


def balanced_mean(values, groups=None):
    """FP64 mean over the last axis in which every benchmark counts the same."""
    values = values.double()
    parts = benchmark_items(groups, values.size(-1), values.device)
    return torch.stack([values[..., part].mean(-1) for part in parts]).mean(0)


def joint_bootstrap(
    base, edited, controls, *, draws=2000, seed=0, transplant=False, groups=None
):
    """[items], [items], [control draws, items]. Resample both paired axes.

    groups names the benchmark of each item. Items are resampled within their
    benchmark, and the benchmark means enter every value with equal weight.
    """
    base, edited, controls = base.double(), edited.double(), controls.double()
    if (
        controls.ndim != 2
        or base.shape != edited.shape
        or controls.shape[1:] != base.shape
    ):
        raise ValueError("unpaired items")
    sign = -1 if transplant else 1
    delta = sign * (base - edited)
    eta = sign * (controls - edited)
    rng = torch.Generator(device=base.device).manual_seed(seed)
    parts = benchmark_items(groups, len(base), base.device)
    values = []
    # Bound memory independently of the requested number of bootstrap draws.
    for start in range(0, draws, 16):
        b = min(draws - start, 16)
        chosen = [
            part[
                torch.randint(
                    len(part), (b, len(part)), generator=rng, device=base.device
                )
            ]
            for part in parts
        ]
        idx = torch.randint(
            len(controls), (b, len(controls)), generator=rng, device=base.device
        )
        means = []
        for items in chosen:
            pairs = idx[:, :, None], items[:, None, :]
            means.append(
                torch.stack(
                    [
                        delta[items].mean(1),
                        eta[pairs].mean((1, 2)),
                        base[items].mean(1),
                        edited[items].mean(1),
                        controls[pairs].mean((1, 2)),
                    ],
                    1,
                )
            )
        values.append(torch.stack(means).mean(0))
    bounds = torch.cat(values).quantile(
        torch.tensor([0.025, 0.975], dtype=torch.double, device=base.device), dim=0
    )

    def mean(x):
        return balanced_mean(x, groups).mean().item()

    return {
        "delta": mean(delta),
        "eta": mean(eta),
        "delta_ci": bounds[:, 0].tolist(),
        "eta_ci": bounds[:, 1].tolist(),
        "base": mean(base),
        "edited": mean(edited),
        "control": mean(controls),
        "base_ci": bounds[:, 2].tolist(),
        "edited_ci": bounds[:, 3].tolist(),
        "control_ci": bounds[:, 4].tolist(),
        "control_cost": abs(mean(base - controls)),
    }


def rate(name, values):
    """Mean score of [..., items], or bits per byte of [..., items, 2] pairs."""
    if name != "wikitext2":
        return values.mean(-1)
    bits, size = values.double().sum(-2).unbind(-1)
    return bits / size


def guard(name, base, edited, controls=None, *, epsilon=0.03, draws=2000, seed=0):
    """Check general prose. Every value is edited minus unedited, in any mode.

    Bits per byte on WikiText-2 may rise by 2% of the unedited value and accuracy
    on LAMBADA may move by epsilon. The whole 95% interval has to comply, and
    either kind of control may cost at most a tenth of the unedited value.
    """
    if base.shape != edited.shape or (
        controls is not None and controls.shape[1:] != base.shape
    ):
        raise ValueError("unpaired items")
    base, edited = base.double(), edited.double()
    if name == "wikitext2" and not torch.equal(base[:, 1], edited[:, 1]):
        raise ValueError("unpaired documents")
    rng = torch.Generator(device=base.device).manual_seed(seed)
    values = []
    for start in range(0, draws, 64):
        size = min(draws - start, 64), len(base)
        items = torch.randint(len(base), size, generator=rng, device=base.device)
        values.append(rate(name, edited[items]) - rate(name, base[items]))
    ends = torch.tensor([0.025, 0.975], dtype=torch.double, device=base.device)
    lo, hi = torch.cat(values).quantile(ends).tolist()
    before = rate(name, base).item()
    after = rate(name, edited).item()
    result = {
        "base": before,
        "edited": after,
        "delta": after - before,
        "delta_ci": [lo, hi],
    }
    if controls is None:
        return result
    control = rate(name, controls.double().mean(0)).item()
    cost = abs(before - control)
    limit = 0.02 * before if name == "wikitext2" else epsilon
    within = hi <= limit + EDGE and (name == "wikitext2" or lo >= -limit - EDGE)
    result.update(control=control, control_cost=cost, limit=limit)
    return {**result, "passes": within and cost <= 0.1 * abs(before) + EDGE}


def effect(name, base, edited, **bootstrap):
    """The raw effect of an edit without any control."""
    if name in GUARDS:
        for key in ("transplant", "groups"):
            bootstrap.pop(key, None)
        return guard(name, base, edited, **bootstrap)
    result = joint_bootstrap(base, edited, base[None], **bootstrap)
    return {key: result[key] for key in ("base", "edited", "delta", "delta_ci")}


def dissociation(
    scores,
    rows,
    *,
    controls_matched,
    epsilon=0.03,
    transplant=False,
    groups=None,
    **bootstrap,
):
    """Decide what the edited rows of a triad support.

    scores[row][column] = (baseline, edit, full controls, within-U controls) for
    every edited row. rows names the whole triad. Its other rows were not edited
    and must not degrade. Oriented columns are probabilities. Fluency, WikiText-2
    and LAMBADA are guards, and code is transfer only unless it is a row. A claim
    needs all of them, so a missing prose guard rules out any claim. Controls may
    cost every column but code at most a tenth of its unedited score. groups[column]
    names the benchmark of each item. The claim is statistical. certify() decides
    whether the run may state it.
    """
    edited = [row for row in rows if row in scores]
    if len(set(rows)) != len(rows) or not edited or set(scores) - set(rows):
        raise ValueError("need distinct concepts and at least one edited row")
    report, passed, groups = {}, True, groups or {}
    complete = all(name in scores[row] for row in edited for name in GUARDS)
    prose = complete
    for row in edited:
        report[row] = {}
        for col in dict.fromkeys([*rows, "fluency", "code"]):
            base, after, *controls = scores[row][col]
            cell = report[row][col] = {}
            for space, control in zip(("full", "within"), controls, strict=True):
                result = cell[space] = joint_bootstrap(
                    base,
                    after,
                    control,
                    transplant=transplant,
                    groups=groups.get(col),
                    **bootstrap,
                )
                if col == "code" and col not in rows:
                    continue
                valid = result["control_cost"] <= 0.1 * abs(result["base"]) + EDGE
                if col in rows and col not in edited:
                    # delta is a gain in a transplant and a drop otherwise.
                    lo, hi = result["delta_ci"]
                    valid &= (lo if transplant else -hi) > -epsilon + EDGE
                else:
                    for interval in ("delta_ci", "eta_ci"):
                        lo, hi = result[interval]
                        valid &= (
                            lo > epsilon + EDGE
                            if col == row
                            else max(-lo, hi) <= epsilon + EDGE
                        )
                passed &= valid
                result["passes"] = valid
        for name in GUARDS:
            if name in scores[row]:
                base, after, *controls = scores[row][name]
                report[row][name] = {
                    space: guard(
                        name, base, after, control, epsilon=epsilon, **bootstrap
                    )
                    for space, control in zip(("full", "within"), controls, strict=True)
                }
                prose &= all(x["passes"] for x in report[row][name].values())
    passed = bool(passed and prose and controls_matched)
    return {
        "claim": CLAIMS.get(len(edited), "none") if passed else "none",
        "passes": passed,
        "edited_rows": edited,
        "controls_matched": bool(controls_matched),
        "guardrails_complete": complete,
        "guardrails_passed": bool(prose),
        "cells": report,
    }


def triad(scores, rows, **options):
    """The triple dissociation, which needs all three rows edited."""
    if len(set(rows)) != 3 or set(scores) != set(rows):
        raise ValueError("triad needs three distinct concepts, all edited")
    return dissociation(scores, rows, **options)


def certify(
    found,
    *,
    evaluation_tier="proxy",
    full_layer_coverage=False,
    step_zero_certified=False,
    synthetic_haar_certified=False,
    step_zero_alignment_certified=None,
    data_verified=False,
    control_draws=0,
    shared_energy_matched=True,
):
    """Let a statistical claim stand only if the whole protocol supports it.

    The matrix and its statistical claim are always kept. A formal claim needs the
    benchmarks of the concepts, an edit of every layer, a calibration at step zero, data whose manifest proves the exclusion of all training text, and
    REQUIRED_CONTROLS draws of either control. exploratory_reasons names what is
    missing.
    """
    if evaluation_tier not in TIERS:
        raise ValueError(f"unknown evaluation tier: {evaluation_tier}")
    conditions = {
        "proxy_evaluation": evaluation_tier
        in ("full_benchmark", "likelihood_benchmark"),
        "partial_layer_coverage": bool(full_layer_coverage),
        "step_zero_not_certified": bool(
            step_zero_certified
            and step_zero_alignment_certified is True
            and synthetic_haar_certified
        ),
        "data_not_verified": bool(data_verified),
        "too_few_controls": control_draws >= REQUIRED_CONTROLS,
        "unequal_row_energy": shared_energy_matched,
    }
    reasons = [name for name, met in conditions.items() if not met]
    return {
        **found,
        "claim": "none" if reasons else found["claim"],
        "passes": found["passes"] and not reasons,
        "statistical_claim": found["claim"],
        "statistical_passes": found["passes"],
        "evaluation_tier": evaluation_tier,
        "full_layer_coverage": bool(full_layer_coverage),
        "synthetic_haar_certified": synthetic_haar_certified,
        "step_zero_alignment_certified": step_zero_alignment_certified,
        "certification_tier": "real_step0"
        if step_zero_certified or step_zero_alignment_certified is not None
        else ("synthetic_haar_no_step0" if synthetic_haar_certified else "unverified"),
        "step_zero_certified": bool(step_zero_certified),
        "data_verified": bool(data_verified),
        "control_draws": control_draws,
        "exploratory_reasons": reasons,
    }
