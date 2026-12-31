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


def feasible_doses(curve):
    return {
        r["beta"]
        for r in curve
        if r["delta_nll"] <= TOLERANCE and r["forward_kl"] <= TOLERANCE
    }


def select_dose(curve, maximum=1.0):
    return max((b for b in feasible_doses(curve) if b <= maximum), default=0.0)


def common_dose(points):
    return max(
        set.intersection(*(feasible_doses(p["curve"]) for p in points)), default=0.0
    )


def energy_panel(panel):
    """Deterministic, balanced calibration rows, independent of the task and draw."""
    from .data import CONTENT, Panel, digest

    indices = []
    for i in range(len(CONTENT)):
        domain = torch.where(panel.domains == i)[0].tolist()
        if not domain:
            raise ValueError("missing calibration domain")
        indices.extend(sorted(domain, key=lambda j: digest(panel.ids[j]))[:64])
    return Panel([panel.ids[i] for i in indices], panel.domains[indices])


@torch.no_grad()
def calibrate_dose(
    model, edits, panel, batch, *, transplant=False, save=None, label=None, cfg=None
):
    """One baseline distribution per batch for NLL and KL(base || edited)."""
    from .capture import ranges

    if save is not None:
        parts = [
            save(
                f"{label}-chunk-{start}-{len(part.ids)}",
                lambda part=part: calibrate_dose(
                    model, edits, part, batch, transplant=transplant
                ),
            )
            for start, part in ranges(panel, cfg or {})
        ]
        tokens = sum(x["tokens"] for x in parts)
        curve = [
            {
                "beta": beta,
                **{
                    k: sum(x["tokens"] * x["curve"][i][k] for x in parts) / tokens
                    for k in ("delta_nll", "forward_kl")
                },
            }
            for i, beta in enumerate(GRID)
        ]
        return {
            "curve": curve,
            "feasible_betas": sorted(feasible_doses(curve)),
            "beta": select_dose(curve),
            "tokens": tokens,
        }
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
    return {
        "curve": curve,
        "feasible_betas": sorted(feasible_doses(curve)),
        "beta": select_dose(curve),
        "tokens": tokens,
    }


def budget(scales, blocks, components):
    """Match a joint perturbation to the larger single-path Frobenius budget."""
    norms = {}
    for i, scale in scales.items():
        kind = blocks[i].kind
        from .sites import canonical, site_gauge

        read = components[i].read
        gauge = site_gauge(blocks[i])
        if gauge is not None:
            gauge = gauge.to(read.device)
        norms[kind] = (
            norms.get(kind, 0.0)
            + scale**2 * canonical(read, gauge).square().sum().item()
        )
    return (
        (max(norms.values()) / sum(norms.values())) ** 0.5
        if sum(norms.values())
        else 0.0
    )


def measure_edits(model, edits, panel, cfg, save, label, *, transplant=False):
    from .capture import ranges
    from .joint import edit_energies

    placed = [(s, c.to(s.W_down.device), b) for s, c, b in edits]
    parts = [
        save(
            f"{label}-energy-{start}-{len(part.ids)}",
            lambda part=part: [
                x.tolist()
                for x in edit_energies(model, placed, part, cfg, transplant=transplant)
            ],
        )
        for start, part in ranges(panel, cfg)
    ]
    return [
        torch.tensor([v for part in rows for v in part], dtype=torch.double)
        for rows in zip(*parts, strict=True)
    ]


@torch.no_grad()
def match_controls(
    model, controls, targets, panel, cfg, save, label, *, transplant=False
):
    """Solve each scale at its write hook, then propagate the edit downstream.

    The bounded calibration sample is a single batch. Every hook sees the actual
    upstream edits, so no independent per-site forwards or refinement are needed.
    """
    from .experiments import run_model
    from .interventions import scale_perturbation, write

    def measure():
        sign = 1 if transplant else -1
        ids, pos, mask = next(panel.batches(len(panel.ids), "cpu"))
        rows = {}

        def editor(site, component, target):
            def hook(module, args, out):
                at = torch.arange(len(out), device=out.device), pos.to(out.device)
                # Bound the FP64 coordinate workspace even for 12B MLPs.
                change = torch.empty_like(out, dtype=torch.float32)
                for x, dest in zip(
                    args[0].split(cfg["batch"]), change.split(cfg["batch"]), strict=True
                ):
                    dest.copy_(write(component, x))
                row = scale_perturbation(
                    site.mlp_post, out[at].float(), sign * change[at], target
                )
                rows[site.name] = {**row, "target": target.mean().item()}
                return change.mul_(sign * row["scale"]).add_(out)

            return hook

        with ExitStack() as stack:
            for (s, c), t in zip(controls, targets, strict=True):
                hook = editor(s, c.to(s.W_down.device), t)
                stack.callback(s.down.register_forward_hook(hook).remove)
            run_model(model, ids, mask, stop_after=controls[-1][0].block)
        if len(rows) != len(controls):
            raise ValueError("missing control site")
        return {"matched": all(r["matched"] for r in rows.values()), "sites": rows}

    return save(f"{label}-match", measure)
