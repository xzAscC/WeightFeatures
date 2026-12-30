"""Reversible edits, calibration on held-out prefixes and paired decisions."""

import math
from contextlib import ExitStack, contextmanager

import torch
from torch.nn import functional as F

from .models import layers
from .subspaces import Component


@contextmanager
def replace_group(current, parent, group):
    if group not in ("down", "read"):
        raise ValueError(group)
    with ExitStack() as stack:
        for a, b in zip(layers(current), layers(parent), strict=True):
            attrs = (
                ["down", "mlp_post"] if group == "down" else ["read_norm", "gate", "up"]
            )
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

                def replace(module, args, out, target=prev):
                    return target(*args)

                stack.callback(mod.register_forward_hook(replace).remove)
        yield


@torch.no_grad()
def group_gate(current, parent, scorer, epsilon=0.03):
    """scorer returns an oriented, higher-is-better score for each concept."""
    baseline = scorer(current, "baseline")
    result = {}
    for group in ("down", "read"):
        with replace_group(current, parent, group):
            replaced = scorer(current, group)
            result[group] = {key: baseline[key] - replaced[key] for key in baseline}
    # A drop of exactly epsilon, such as 6 of 200 items, must stay a tie.
    result["eligible"] = {
        key: value > epsilon + 1e-12 for key, value in result["down"].items()
    }
    return result


def write(matrix, x):
    """FP32 write of a Component, or of a dense [width, inputs] matrix.

    Autocast is off here so that calibration and the edit hook share a precision.
    """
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


def random_write(component, rng, span=None):
    q = component.q
    d, m = q.shape
    if m == 0 or 2 * m > (d if span is None else span.size(1)):
        raise ValueError("insufficient orthogonal dimensions")
    qd = q.double()
    if not torch.isfinite(qd).all():
        raise ValueError("nonfinite component")
    x = torch.randn(d, m, device=q.device, dtype=torch.double, generator=rng)
    if span is not None:
        # Remove solver error from the projector, but reject any other basis.
        if span.size(1) > d or not torch.isfinite(span).all():
            raise ValueError("span is not orthonormal")
        sd = span.double()
        eye = torch.eye(sd.size(1), device=sd.device, dtype=torch.double)
        u, r_u = torch.linalg.qr(sd)
        # Small Gram entries alone allow a rank defect in high dimensions.
        if not (
            (sd.T @ sd - eye).abs().max() <= 1e-3
            and (r_u.diagonal().abs() >= 0.5).all()
        ):
            raise ValueError("span is not orthonormal")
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


def dose_grid(energy, maximum=128.0):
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
    if target >= ceiling or ceiling - target <= max(1e-12, 1e-6 * target):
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
    if not abs(energy(hi) - target) <= max(1e-12, 1e-4 * target):
        raise ValueError("dose calibration did not converge")
    return hi


@torch.no_grad()
@contextmanager
def sequential(layers_and_controls, targets, calibrate, *, transplant=False):
    """calibrate(layer) replays the model under all earlier control edits.

    It returns unnormalized y and read z at the registered calibration positions.
    """
    sign = 1 if transplant else -1
    report = []
    with ExitStack() as stack:
        for (layer, control), target in zip(layers_and_controls, targets, strict=True):
            y, z = calibrate(layer)
            delta = sign * write(control, z)

            def energies(a, layer=layer, y=y, delta=delta):
                return dose_energy(layer.mlp_post, y, a * delta)

            def mean_energy(a, energies=energies):
                return energies(a).mean().item()

            grid = dose_grid(mean_energy)
            requested = target.mean().item()
            ceiling = max(v for _, v in grid)
            alpha = match_scale(mean_energy, min(requested, ceiling), grid=grid)
            report.append(
                {
                    "scale": alpha,
                    "matched": requested <= ceiling,
                    "max_abs_mismatch": (energies(alpha) - target).abs().max().item(),
                }
            )
            stack.enter_context(edit(layer, control, alpha, transplant=transplant))
        yield report


def joint_bootstrap(base, edited, controls, *, draws=2000, seed=0, transplant=False):
    """[items], [items], [control draws, items]. Resample both paired axes."""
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
    values = []
    # Bound memory independently of the requested number of bootstrap draws.
    for start in range(0, draws, 16):
        b = min(draws - start, 16)
        items = torch.randint(
            len(base), (b, len(base)), generator=rng, device=base.device
        )
        idx = torch.randint(
            len(controls), (b, len(controls)), generator=rng, device=base.device
        )
        d = delta[items].mean(1)
        control = controls[idx[:, :, None], items[:, None, :]].mean((1, 2))
        edit_mean = edited[items].mean(1)
        e = eta[idx[:, :, None], items[:, None, :]].mean((1, 2))
        values.append(torch.stack([d, e, base[items].mean(1), edit_mean, control], 1))
    bounds = (
        torch.cat(values)
        .double()
        .quantile(
            torch.tensor([0.025, 0.975], dtype=torch.double, device=base.device), dim=0
        )
    )
    return {
        "delta": delta.mean().item(),
        "eta": eta.mean().item(),
        "delta_ci": bounds[:, 0].tolist(),
        "eta_ci": bounds[:, 1].tolist(),
        "base": base.mean().item(),
        "edited": edited.mean().item(),
        "control": controls.mean().item(),
        "base_ci": bounds[:, 2].tolist(),
        "edited_ci": bounds[:, 3].tolist(),
        "control_ci": bounds[:, 4].tolist(),
        "control_cost": abs((base - controls).mean().item()),
    }


def triad(scores, rows, *, epsilon=0.03, **bootstrap):
    """scores[row][column] = (baseline, edit, full controls, within-U controls).

    Oriented columns are probabilities. Code is transfer only. Fluency is a guard.
    """
    if len(set(rows)) != 3:
        raise ValueError("triad needs three distinct concepts")
    report = {}
    passed = True
    for row in rows:
        report[row] = {}
        for col in [*rows, "fluency", "code"]:
            base, edited, full, within = scores[row][col]
            cell = {}
            for space, control in [("full", full), ("within", within)]:
                result = joint_bootstrap(base, edited, control, **bootstrap)
                if col != "code":
                    valid = result["control_cost"] <= 0.1 * base.mean().item()
                    for interval in ("delta_ci", "eta_ci"):
                        lo, hi = result[interval]
                        valid &= (
                            lo > epsilon
                            if col == row
                            else -epsilon <= lo <= hi <= epsilon
                        )
                    passed &= valid
                    result["passes"] = valid
                cell[space] = result
            report[row][col] = cell
    return {"cells": report, "passes": passed}
