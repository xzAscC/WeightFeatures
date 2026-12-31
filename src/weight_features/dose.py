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
def calibrate_dose(
    model, edits, panel, batch, *, transplant=False, save=None, label=None, cfg=None
):
    """One baseline distribution per batch for NLL and KL(base || edited)."""
    from .capture import ranges

    if save is not None:
        parts = [
            save(
                f"{label}-chunk-{start}",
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
        return {"curve": curve, "beta": select_dose(curve), "tokens": tokens}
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
            f"{label}-energy-{start}",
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


def match_controls(
    model, controls, targets, panel, cfg, save, label, *, transplant=False
):
    """Match each native control after the preceding controls have been installed."""
    from .capture import ranges
    from .data import pack_tensor, unpack_tensor
    from .interventions import Reads, sequential
    from .joint import on_device, read_rows

    placed = [(s, c.to(s.W_down.device)) for s, c in controls]
    by_site = dict(placed)

    def calibrate(s):
        def read(part):
            y, coords = read_rows(model, [(s, by_site[s])], part, cfg)[0]
            return [
                pack_tensor(y) if y is not None else None,
                pack_tensor(coords.values),
            ]

        outputs, values = [], []
        for start, part in ranges(panel, cfg):
            y, x = save(
                f"{label}-reads-{s.index}-{s.kind}-{start}",
                lambda part=part: read(part),
            )
            if y is not None:
                outputs.append(unpack_tensor(y))
            values.append(unpack_tensor(x))
        row = (torch.cat(outputs) if outputs else None, Reads(torch.cat(values)))
        return on_device(row, s.W_down.device)

    def unit(i, fn):
        result = save(f"{label}-scale-{i}", fn)
        if hasattr(save, "discard"):
            site = placed[i][0]
            save.discard(f"{label}-reads-{site.index}-{site.kind}-")
        return result

    with sequential(
        placed, targets, calibrate, transplant=transplant, unit=unit
    ) as rows:
        return {
            "matched": all(r["matched"] for r in rows),
            "sites": {
                s.name: {**r, "target": t.mean().item()}
                for (s, _), r, t in zip(placed, rows, targets, strict=True)
            },
        }
