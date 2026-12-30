"""Reversible edits, calibration on held-out prefixes and paired decisions."""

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
            for attr in ["down"] if group == "down" else ["gate", "up"]:
                mod, prev = getattr(a, attr), getattr(b, attr)
                if mod is None and prev is None:
                    continue

                def replace(module, args, out, target=prev):
                    return target(*args)

                stack.callback(mod.register_forward_hook(replace).remove)
        yield


@torch.no_grad()
def group_gate(current, parent, scorer, epsilon=0.03):
    """scorer returns an oriented, higher-is-better score for each concept."""
    baseline = scorer(current)
    result = {}
    for group in ("down", "read"):
        with replace_group(current, parent, group):
            delta = baseline - scorer(current)
            result[group] = delta
    result["eligible"] = result["down"] > epsilon
    return result


@contextmanager
def edit(layer, matrix, alpha, *, transplant=False):
    sign = 1 if transplant else -1

    def hook(module, args, out):
        with torch.autocast(device_type=out.device.type, enabled=False):
            return out.float() + sign * alpha * F.linear(
                args[0].float(), matrix.float()
            )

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
    if span is not None and not torch.allclose(span @ (span.T @ q), q, atol=2e-5):
        raise ValueError("component outside span")
    x = torch.randn(d, m, device=q.device, dtype=torch.double, generator=rng)
    if span is not None:
        u = span.double()
        x = u @ (u.T @ x)
    basis = torch.linalg.qr(q.double()).Q
    x = x - basis @ (basis.T @ x)
    return Component(torch.linalg.qr(x).Q.to(q), component.read, component.gap)


def prefix_mismatch(component, control, z):
    diff = (z @ component.matrix.T).norm(dim=-1) - (z @ control.matrix.T).norm(dim=-1)
    return diff.abs().max().item()


def dose_energy(post, y, delta):
    return (post(y + delta) - post(y)).square().sum(-1)


def match_scale(energy, target, *, maximum=128.0):
    if target < 0:
        raise ValueError("negative energy")
    if target == 0:
        return 0.0
    lo, hi = 0.0, min(1.0, maximum)
    while energy(hi) < target and hi < maximum:
        lo, hi = hi, min(hi * 2, maximum)
    if energy(hi) < target:
        raise ValueError("unreachable dose")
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
        for (layer, matrix), target in zip(layers_and_controls, targets, strict=True):
            y, z = calibrate(layer)
            delta = sign * z @ matrix.T

            def energies(a, layer=layer, y=y, delta=delta):
                return dose_energy(layer.mlp_post, y, a * delta)

            alpha = match_scale(
                lambda a: energies(a).mean().item(), target.mean().item()
            )
            report.append(
                {
                    "scale": alpha,
                    "max_abs_mismatch": (energies(alpha) - target).abs().max().item(),
                }
            )
            stack.enter_context(edit(layer, matrix, alpha, transplant=transplant))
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
        e = eta[idx[:, :, None], items[:, None, :]].mean((1, 2))
        values.append(torch.stack([d, e], 1))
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
        "control_cost": (base - controls).mean().item(),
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
