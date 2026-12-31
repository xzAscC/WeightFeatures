"""Choose the largest feasible dose without consulting an evaluation item."""

from contextlib import ExitStack, contextmanager

import torch

from .interventions import edit

GRID = (0.0, 0.125, 0.25, 0.5, 1.0)
TOLERANCE = 0.02


@contextmanager
def installed(edits, *, transplant=False):
    with ExitStack() as stack:
        for site, component, beta in edits:
            if beta:
                stack.enter_context(
                    edit(
                        site,
                        component.to(site.W_down.device),
                        beta,
                        transplant=transplant,
                    )
                )
        yield


def select_dose(curve):
    return max(
        (
            r["beta"]
            for r in curve
            if r["delta_nll"] <= TOLERANCE and r["forward_kl"] <= TOLERANCE
        ),
        default=0.0,
    )


@torch.no_grad()
def calibrate_dose(model, edits, panel, batch, *, transplant=False):
    """One baseline distribution per batch for NLL and KL(base || edited)."""
    device = next(model.parameters()).device
    changes = torch.zeros(len(GRID), 2, dtype=torch.double)
    tokens = 0
    for ids, _, mask in panel.batches(batch, device):
        if ids.size(1) < 2:
            continue
        valid = mask[:, 1:].bool()
        targets = ids[:, 1:][valid][:, None]
        tokens += len(targets)

        def logits(ids=ids, valid=valid):
            return (
                model(ids[:, :-1], use_cache=False)
                .logits.float()[valid]
                .log_softmax(-1)
            )

        base = logits()
        for i, beta in enumerate(GRID[1:], 1):
            with installed(
                [(site, c, beta * scale) for site, c, scale in edits],
                transplant=transplant,
            ):
                change = base - logits()
            changes[i, 0] += change.gather(1, targets).double().sum().cpu()
            changes[i, 1] += (base.exp() * change).double().sum().cpu()
    if not tokens or not torch.isfinite(changes).all():
        raise ValueError("invalid prose dose calibration")
    curve = [
        {"beta": b, "delta_nll": nll, "forward_kl": kl}
        for b, (nll, kl) in zip(GRID, (changes / tokens).tolist(), strict=True)
    ]
    return {"curve": curve, "beta": select_dose(curve), "tokens": tokens}


def budget(scales, blocks, components):
    """Match a joint perturbation to the larger single-path Frobenius budget."""
    norms = {}
    for i, scale in scales.items():
        kind = blocks[i].kind
        norms[kind] = (
            norms.get(kind, 0.0)
            + scale**2 * components[i].read.double().square().sum().item()
        )
    return (
        (max(norms.values()) / sum(norms.values())) ** 0.5
        if sum(norms.values())
        else 0.0
    )
