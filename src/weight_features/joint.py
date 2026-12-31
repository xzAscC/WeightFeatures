"""Edit all retained layers of a row at once, with one frozen dose per layer.

Only one model occupies the accelerator at a time. Each finished step is stored,
so a resumed run neither repeats a fit nor loads a target it no longer needs.
"""

import gc
import math
from contextlib import ExitStack
from functools import partial

import torch
from torch import nn

from .causal import (
    adjust_triad,
    calibration_panel,
    direct,
    pack_tensor,
    propose,
    prune,
    replication,
    retain,
    scoped,
    stiefel_null,
    summarize,
    unpack_tensor,
    verdict,
)
from .data import digest, token_stratified
from .experiments import run_model
from .interventions import (
    Reads,
    dose_grid,
    edit,
    group_gate,
    match_scale,
    random_write,
    sequential,
    triad,
    write,
    write_energy,
)
from .models import Slot, check_layers, layers
from .spectral import svd
from .subspaces import Component

GRID = (0.0, 0.25, 0.5, 0.75, 1.0)


class Endpoint:
    """A target checkpoint that is loaded on first use and can be released."""

    def __init__(self, spec, load, *, verification=None, noise=None):
        self.key = digest(spec)[:16]
        self.verification = verification
        # noise(index) is the SQNR of the released update, or None if unknown.
        self.noise = noise
        self._load, self._model = load, None

    @property
    def model(self):
        if self._model is None:
            self._model = self._load()
        return self._model

    def release(self):
        self._model = None
        gc.collect()


def pack_component(comp):
    return {"q": pack_tensor(comp.q), "read": pack_tensor(comp.read), "gap": comp.gap}


def unpack_component(row):
    return Component(unpack_tensor(row["q"]), unpack_tensor(row["read"]), row["gap"])


def update_spectrum(parent, target, index, mode, device=None):
    """Decompose the fitted matrix of one layer without moving whole models."""
    weight = layers(target)[index].W_down
    weight = weight if device is None else weight.to(device)
    if mode != "ablate":
        weight = weight - layers(parent)[index].W_down.to(weight.device)
    return svd(weight)


def fit_layer(target, index, spec, panels, name, cfg, save, *, keep):
    """Select one component and cache what a later change of its rank needs.

    The D2 contrast and the null traces of every rank up to the fitted one make
    the test after trimming an algebraic step. keep also stores the null refits,
    which the parent test of a transplant evaluates on its own activations.
    """
    layer = layers(target)[index]
    only_context = index == 0 and layer.parallel
    comp, info, b = propose(
        target, index, spec, panels, name, cfg, save=save, only_context=only_context
    )
    info["current_validated"] = False
    if comp is None:
        return {"info": info}
    ranks = [*range(1, comp.q.size(1) + 1)]
    null = stiefel_null(
        target, index, spec, panels, name, cfg, ranks, "current", save, keep=keep
    )
    traces = [row[0] for row in null]
    info.update(verdict(spec.u, comp.q, b, [row[-1] for row in traces]))
    info["current_validated"] = info["validated"]
    if not info["validated"]:
        return {"info": info}
    result = {
        "info": info,
        "component": pack_component(comp),
        "u": pack_tensor(spec.u),
        "current": {"b": pack_tensor(b), "null": traces},
    }
    if keep:
        result["bases"] = [row[1] for row in null]
    return result


def parent_check(parent, index, spec, panels, name, cfg, save, bases):
    """The D2 contrast and rank-wise null of a frozen fit on the parent."""
    ranks = [*range(1, bases[0].size(1) + 1)]
    b = replication(parent, index, spec, panels, name, cfg)
    null = stiefel_null(
        parent, index, spec, panels, name, cfg, ranks, "parent", save, bases=bases
    )
    return {"b": pack_tensor(b), "null": [row[0] for row in null]}


def cached_check(found, comp, role):
    """Repeat validate_component at any smaller rank without a forward pass."""
    null = [traces[comp.q.size(1) - 1] for traces in found[role]["null"]]
    return verdict(found["u"], comp.q, unpack_tensor(found[role]["b"]), null)


def read_rows(model, wanted, panel, cfg):
    """Stream the reads of several (layer, component) pairs in one pass.

    Only the low-rank coordinates survive a batch, plus the raw sublayer output
    on the CPU where an output norm needs it.
    """
    device = next(model.parameters()).device
    stored = [([], []) for _ in wanted]

    def recorder(layer, comp, pos, outputs, reads):
        def hook(module, args, out):
            z = args[0]
            at = torch.arange(len(z), device=z.device), pos.to(z.device)
            reads.append(comp.coordinates(z[at]).cpu())
            if not isinstance(layer.mlp_post, nn.Identity):
                outputs.append(out[at].float().cpu())

        return hook

    for ids, pos, mask in panel.batches(cfg["batch"], device):
        with ExitStack() as hooks:
            for (layer, comp), lists in zip(wanted, stored, strict=True):
                hook = recorder(layer, comp, pos, *lists)
                hooks.callback(layer.down.register_forward_hook(hook).remove)
            run_model(model, ids, mask, stop_after=wanted[-1][0].block)
    rows = []
    for outputs, reads in stored:
        values = torch.cat(reads)
        if not torch.isfinite(values).all():
            raise FloatingPointError("nonfinite calibration read")
        rows.append((torch.cat(outputs) if outputs else None, Reads(values)))
    return rows


def on_device(row, device):
    y, reads = row
    return None if y is None else y.to(device), Reads(reads.values.to(device))


def edit_energies(model, edits, panel, cfg, *, transplant):
    """Energy per prefix and layer of a joint edit, from one pass of the model.

    Each hook measures its layer before it adds its own edit, on inputs that
    already contain the edits of all earlier layers.
    """
    sign = 1 if transplant else -1
    device = next(model.parameters()).device
    energies = [[] for _ in edits]

    def editor(layer, comp, beta, pos, found):
        def hook(module, args, out):
            delta = sign * beta * write(comp, args[0])
            at = torch.arange(len(out), device=out.device), pos.to(out.device)
            before = out[at].float()
            found.append(write_energy(layer.mlp_post, before, delta[at]).cpu())
            return out.float() + delta

        return hook

    for ids, pos, mask in panel.batches(cfg["batch"], device):
        with ExitStack() as hooks:
            for (layer, comp, beta), found in zip(edits, energies, strict=True):
                hook = editor(layer, comp, beta, pos, found)
                hooks.callback(layer.down.register_forward_hook(hook).remove)
            run_model(model, ids, mask, stop_after=edits[-1][0].block)
    return [torch.cat(found).double() for found in energies]


def attainable(layer, row, comp, controls, sign):
    """Largest energy that the full edit and every control draw can all reach."""
    device = layer.W_down.device
    y, reads = on_device(row, device)
    comp = comp.to(device)
    delta = sign * write(comp, reads)
    norms = delta.double().norm(dim=-1)
    full = write_energy(layer.mlp_post, y, delta).mean().item()
    ceiling = full
    for _, _, ctrl in controls:
        move = sign * write(ctrl.to(device), reads)
        mismatch = (move.double().norm(dim=-1) - norms).abs().max().item()
        if mismatch > 1e-5 * max(1.0, norms.max().item()):
            raise ArithmeticError("a control changed the read energy")
        if not isinstance(layer.mlp_post, nn.Identity):
            grid = dose_grid(
                lambda a, move=move: (
                    write_energy(layer.mlp_post, y, a * move).mean().item()
                )
            )
            ceiling = min(ceiling, max(v for _, v in grid))
    return full, ceiling


def working_dose(layer, row, comp, sign, target, full):
    """The smallest dose in [0, 1] whose edit has the shared energy."""
    if target >= full:
        return 1.0
    if isinstance(layer.mlp_post, nn.Identity):
        return math.sqrt(target / full)
    device = layer.W_down.device
    y, reads = on_device(row, device)
    delta = sign * write(comp.to(device), reads)
    return match_scale(
        lambda a: write_energy(layer.mlp_post, y, a * delta).mean().item(),
        target,
        maximum=1.0,
    )


def control_draws(layer, comp, u, cfg, seed):
    """Freeze the same control directions as the single-layer path."""
    device = layer.W_down.device
    comp, u = comp.to(device), u.to(device)
    rng = torch.Generator(device=device).manual_seed(seed)
    return [
        (space, draw, random_write(comp, rng, span).to("cpu"))
        for space, span in (("full", None), ("within", u))
        for draw in range(cfg["controls"])
    ]


def intervene_layers(
    parent,
    targets,
    indices,
    panels,
    cfg,
    score,
    *,
    gate_score,
    row_gates=None,
    mode="ablate",
    save=direct,
    device=None,
):
    """Fit, trim, dose and score every row on all layers where it survives.

    targets maps each row to its Endpoint. Rollback and ablation use a single
    one. A transplant may give every row its own target of one shared parent.
    A code target outside the triad is a transfer probe. It is neither trimmed
    nor allowed to change the shared energy or the decision.
    """
    names = list(cfg["triad"])
    probes = [name for name in targets if name not in names]
    transplant = mode == "transplant"
    sign = 1 if transplant else -1
    role = "parent" if transplant else "current"
    columns = [*dict.fromkeys([*names, "fluency", "code"])]
    endpoints = {targets[name].key: targets[name] for name in targets}
    if set(names) - set(targets) or set(probes) - {"code"}:
        raise ValueError("every triad row needs a target, and only code is a probe")
    if len(endpoints) > 1 and not transplant:
        raise ValueError("only a transplant can combine several targets")
    if not indices or sorted(set(indices)) != list(indices):
        raise ValueError("layers must be distinct and in ascending order")
    check_layers(parent, indices)
    grid = cfg.get("beta_grid", [*GRID])
    if not grid or any(not 0 <= beta <= 1 for beta in grid):
        raise ValueError("invalid beta grid")
    slot = Slot(device)
    rows = [*names, *probes]
    # The unedited parent is the same model for every target of a transplant.
    origin = None if transplant else targets[names[0]].key
    report = {
        "mode": mode,
        "columns": columns,
        "layers": list(indices),
        "targets": {},
        "gate": {"eligible": {}},
        "fit": {str(ell): {} for ell in indices},
    }

    def edited():
        """The model that carries the edits. It needs no target in a transplant."""
        return slot.use(parent if transplant else targets[names[0]].model)

    def evaluate(fn, identity, model, wanted=columns, edits=()):
        def compute():
            m = model()
            blocks = layers(m)
            with ExitStack() as stack:
                for ell, comp, alpha in edits:
                    comp = comp.to(blocks[ell].W_down.device)
                    stack.enter_context(
                        edit(blocks[ell], comp, alpha, transplant=transplant)
                    )
                values = fn(m)
            return {k: values[k].tolist() for k in wanted}

        values = save("scores-" + digest([mode, wanted, identity]), compute)
        return {k: torch.tensor(values[k]) for k in wanted}

    # Stage one. Every endpoint is fitted on its own discovery activations and
    # released before the next one is loaded.
    fitted, spectra = {}, {}
    for key, endpoint in endpoints.items():
        mine = [name for name in rows if targets[name].key == key]
        local = scoped(save, mode, key)
        gate = None
        if mode != "ablate":

            def screen(m, group, key=key):
                identity = ["gate", key, "current", group]
                values = evaluate(gate_score, identity, lambda: m)
                return {k: values[k].double().mean().item() for k in columns}

            def compare(endpoint=endpoint, screen=screen):
                # The replaced modules follow the device of the running model.
                return group_gate(slot.use(endpoint.model), parent, screen)

            gate = local("gate-group", compare)
        report["targets"][key] = {
            "rows": mine,
            "gate": gate,
            "parent_verification": endpoint.verification,
        }
        for name in mine:
            eligible = gate is None or gate["eligible"][name]
            report["gate"]["eligible"][name] = eligible
        noise = {}
        if endpoint.noise is not None:
            noise = local(
                "sqnr-" + digest(list(indices)),
                lambda endpoint=endpoint: {
                    str(ell): endpoint.noise(ell) for ell in indices
                },
            )
        for ell in indices:
            for name in mine:
                fit = report["fit"][str(ell)]
                if not report["gate"]["eligible"][name]:
                    fit[name] = {"eligible": False, "validated": False}
                elif (
                    ell == 0
                    and layers(parent)[0].parallel
                    and not token_stratified(name)
                ):
                    fit[name] = {
                        "rank": 0,
                        "validated": False,
                        "reason": "parallel layer-zero MLP",
                    }
                else:

                    def compute(endpoint=endpoint, ell=ell, name=name, local=local):
                        target = slot.use(endpoint.model)
                        if (endpoint.key, ell) not in spectra:
                            found = update_spectrum(parent, target, ell, mode, device)
                            spectra[endpoint.key, ell] = found.to("cpu")
                        spec = spectra[endpoint.key, ell]
                        return fit_layer(
                            target,
                            ell,
                            spec.to(layers(target)[ell].W_down.device),
                            panels,
                            name,
                            cfg,
                            local,
                            keep=transplant,
                        )

                    found = local(f"fit-{ell}-{name}", compute)
                    fit[name] = found["info"]
                    if "component" in found:
                        fitted[name, ell] = found
                value = noise.get(str(ell))
                if value is not None:
                    fit[name].update(sqnr=value, sqnr_undecided=value < 10.0)
            if not any((name, ell) in fitted for name in mine):
                spectra.pop((key, ell), None)
        if transplant:
            for name, ell in [k for k in fitted if k[0] in mine]:

                def check(endpoint=endpoint, ell=ell, name=name, local=local):
                    if (endpoint.key, ell) not in spectra:
                        found = update_spectrum(
                            parent, endpoint.model, ell, mode, device
                        )
                        spectra[endpoint.key, ell] = found.to("cpu")
                    spec = spectra[endpoint.key, ell]
                    model = slot.use(parent)
                    return parent_check(
                        model,
                        ell,
                        spec.to(layers(model)[ell].W_down.device),
                        panels,
                        name,
                        cfg,
                        local,
                        [unpack_tensor(x) for x in fitted[name, ell]["bases"]],
                    )

                fitted[name, ell]["parent"] = local(f"parent-{ell}-{name}", check)
                del fitted[name, ell]["bases"]
            if slot.model is not parent:
                slot.clear()
            endpoint.release()
        for ell in indices:
            spectra.pop((key, ell), None)

    # Stage two. Trim shared directions within each layer. No target is needed.
    base = {}

    def gate_effect(name, ell, comp, active):
        """Oriented effect of the full edit of this layer alone on the gate split."""
        fn = gate_score if row_gates is None else row_gates[name]
        if name not in base:
            identity = ["gate", role, origin, name, "baseline"]
            base[name] = evaluate(fn, identity, edited, [name])
        identity = ["gate", role, targets[name].key, ell, name, active, comp.q.size(1)]
        change = evaluate(fn, identity, edited, [name], [(ell, comp, 1.0)])
        return sign * (change[name] - base[name][name]).mean().item()

    retained = {name: {} for name in rows}
    for ell in indices:
        fit = report["fit"][str(ell)]
        comps = {}
        for name in rows:
            if (name, ell) not in fitted:
                continue
            found = fitted[name, ell]
            found["u"] = unpack_tensor(found["u"])
            comp = unpack_component(found["component"])
            if transplant:
                check = partial(cached_check, found, comp)
                if not retain(comp, fit[name], True, check):
                    continue
            comps[name] = comp
        adjust_triad({name: fit[name] for name in names}, transplant=transplant)
        if mode != "ablate":
            # As in one layer, a component that moves its own behavior the wrong
            # way will not be applied and must not trim the others.
            for name, comp in comps.items():
                effect = gate_effect(name, ell, comp, [name])
                fit[name]["unpruned_gate_delta"] = effect
            comps = {
                name: comp
                for name, comp in comps.items()
                if fit[name]["unpruned_gate_delta"] > 0
            }

        def keep(name, trimmed, active, fit=fit, ell=ell):
            info = fit[name]
            info.pop("layer_gate_delta", None)
            check = partial(cached_check, fitted[name, ell], trimmed)
            if not retain(trimmed, info, transplant, check):
                return False
            info["layer_gate_delta"] = gate_effect(name, ell, trimmed, active)
            return mode == "ablate" or info["layer_gate_delta"] > 0

        kept = prune({name: comps[name] for name in names if name in comps}, keep)
        # The probe is compared with math in place of being trimmed against it.
        for name in probes:
            if name in comps:
                kept[name] = comps[name]
                if "math" in kept:
                    a, b = [kept[x].q.double() for x in ("math", name)]
                    fit[name]["overlap_math"] = (a.T @ b).square().sum().item() / min(
                        a.size(1), b.size(1)
                    )
        for name, comp in kept.items():
            retained[name][ell] = comp
    if not any(retained[name] for name in names):
        infos = [info for fit in report["fit"].values() for info in fit.values()]
        if all(info.get("reason") == "no update" for info in infos):
            return {**report, "status": "no update"}
        kind = "gate-aligned" if any(i["validated"] for i in infos) else "validated"
        return {**report, "status": f"no {kind} component"}

    # Stage three. Freeze controls and all working doses on the unedited model
    # before any evaluation label is read.
    model = edited()
    blocks = layers(model)
    ranks = {n: {ell: c.q.size(1) for ell, c in retained[n].items()} for n in rows}
    survivors = {ell: [n for n in rows if ell in retained[n]] for ell in indices}
    coordinates, controls, energy = {}, {}, {}
    panels_of = {n: calibration_panel(panels, n) for n in rows if retained[n]}
    for name, panel in panels_of.items():
        wanted = [
            (blocks[ell], comp.to(blocks[ell].W_down.device))
            for ell, comp in retained[name].items()
        ]
        found = read_rows(model, wanted, panel, cfg)
        for (ell, comp), row in zip(retained[name].items(), found, strict=True):
            coordinates[name, ell] = row
            seed = int(digest([cfg["seed"], ell, name])[:15], 16)
            controls[name, ell] = control_draws(
                blocks[ell], comp, fitted[name, ell]["u"], cfg, seed
            )
            identity = [mode, targets[name].key, name, ell, survivors[ell], ranks[name]]
            energy[name, ell] = save(
                "energy-" + digest(["ceiling", *identity]),
                lambda name=name, ell=ell, comp=comp, row=row: attainable(
                    blocks[ell], row, comp, controls[name, ell], sign
                ),
            )
    betas = {name: {} for name in panels_of}
    report["calibration"] = {}
    for ell in indices:
        here = [n for n in survivors[ell] if n in names]
        limits = {n: energy[n, ell][1] for n in survivors[ell]}
        if not limits:
            continue
        shared = min((limits[n] for n in here), default=None)
        entry = {"attainable": limits, "target": shared, "zero_energy": []}
        report["calibration"][str(ell)] = entry
        for name in survivors[ell]:
            # The probe follows the shared energy but never sets it.
            target = shared if name in here else limits[name]
            if name not in here and shared:
                target = min(shared, target)
            if target <= 0:
                # This layer is dropped. It says nothing about the others.
                entry["zero_energy"].append(name)
                del retained[name][ell]
                continue
            betas[name][ell] = working_dose(
                blocks[ell],
                coordinates[name, ell],
                retained[name][ell],
                sign,
                target,
                energy[name, ell][0],
            )
    active = [name for name in rows if retained[name]]
    if not any(name in names for name in active):
        return {**report, "status": "zero energy"}

    # Stage four. Score each row with all of its layers edited together.
    opts = {"seed": cfg["seed"], "draws": cfg["bootstraps"], "transplant": transplant}
    baseline = evaluate(score, ["evaluation", role, origin, "baseline"], edited)
    report.update(beta_grid=list(grid), dose={})
    cells = {}
    for name in active:
        chosen = list(retained[name])
        doses = [tuple([float(b)] * len(chosen)) for b in grid]
        working = tuple(betas[name][ell] for ell in chosen)
        plan = [
            [targets[n].key, n, list(ranks[n].items()), list(retained[n])]
            for n in active
        ]
        curve = []
        for dose in dict.fromkeys([*doses, working]):
            identity = ["evaluation", role, name, plan, dose]
            edits = [
                (ell, retained[name][ell], beta)
                for ell, beta in zip(chosen, dose, strict=True)
            ]
            if not any(dose):
                # Nothing is installed at dose zero, neither edit nor control.
                requested = [torch.zeros(1)] * len(chosen)
                after = baseline
                draws = [
                    {
                        "layers": [
                            {
                                "scale": 0.0,
                                "matched": True,
                                "energy": 0.0,
                                "max_abs_mismatch": 0.0,
                            }
                        ]
                        * len(chosen),
                        "scores": baseline,
                    }
                ] * (2 * cfg["controls"])
            else:

                def measure(edits=edits, name=name):
                    m = edited()
                    placed = [
                        (blocks[ell], comp.to(blocks[ell].W_down.device), beta)
                        for ell, comp, beta in edits
                    ]
                    found = edit_energies(
                        m, placed, panels_of[name], cfg, transplant=transplant
                    )
                    return [x.tolist() for x in found]

                stored = save("energy-" + digest([mode, identity]), measure)
                requested = [torch.tensor(x, dtype=torch.double) for x in stored]
                after = evaluate(score, [*identity, "edit"], edited, edits=edits)
                draws = [
                    save(
                        "control-" + digest([mode, columns, identity, space, draw]),
                        lambda i=i, name=name, requested=requested: score_control(
                            edited(),
                            blocks,
                            {ell: controls[name, ell][i][2] for ell in retained[name]},
                            coordinates[name, next(iter(retained[name]))],
                            requested,
                            panels_of[name],
                            cfg,
                            score,
                            columns,
                            transplant=transplant,
                        ),
                    )
                    for i, (space, draw, _) in enumerate(controls[name, chosen[0]])
                ]
            details = [
                {
                    "space": space,
                    "draw": draw,
                    "matched": all(x["matched"] for x in found["layers"]),
                    "layers": dict(zip(map(str, chosen), found["layers"], strict=True)),
                }
                for (space, draw, _), found in zip(
                    controls[name, chosen[0]], draws, strict=True
                )
            ]
            spaces = {
                space: [
                    found["scores"]
                    for (kind, _, _), found in zip(
                        controls[name, chosen[0]], draws, strict=True
                    )
                    if kind == space
                ]
                for space in ("full", "within")
            }
            result = {
                col: (
                    baseline[col],
                    after[col],
                    *(
                        torch.stack([torch.as_tensor(x[col]) for x in spaces[space]])
                        for space in ("full", "within")
                    ),
                )
                for col in columns
            }
            point = {
                "beta": dict(zip(map(str, chosen), dose, strict=True)),
                "energy": {
                    str(ell): x.mean().item()
                    for ell, x in zip(chosen, requested, strict=True)
                },
                "matched": all(row["matched"] for row in details),
                "max_mismatch": max(
                    x["max_abs_mismatch"]
                    for row in details
                    for x in row["layers"].values()
                ),
                "controls": details,
            }
            if dose == working:
                cells[name] = result
                report["dose"][name] = {**point, "layers": chosen, "curve": curve}
            if dose in doses:
                scores = summarize(result, opts)
                curve.append({**point, "dose": dose[0], "scores": scores})
    matched = {name: report["dose"][name]["matched"] for name in active}
    for name in probes:
        if name in cells:
            report["probe"] = {name: summarize(cells.pop(name), opts)}
    if len(cells) == 3:
        decision = triad(cells, names, **opts)
        # An unmatched control is weaker than the edit and proves nothing.
        decision["controls_matched"] = all(matched[name] for name in names)
        decision["passes"] = decision["passes"] and decision["controls_matched"]
        report["triad"] = decision
    else:
        report["partial"] = {
            name: summarize(result, opts) for name, result in cells.items()
        }
    return report


def score_control(
    model,
    blocks,
    chosen,
    first,
    requested,
    panel,
    cfg,
    score,
    columns,
    *,
    transplant,
):
    """Scale one draw layer by layer, then score it with all layers installed."""
    pairs = [
        (blocks[ell], c.to(blocks[ell].W_down.device)) for ell, c in chosen.items()
    ]
    lookup = {id(layer): ctrl for layer, ctrl in pairs}
    shallowest = pairs[0][0]

    def calibrate(layer):
        # No earlier edit reaches the first layer, so its reads are known.
        if layer is shallowest:
            row = first
        else:
            (row,) = read_rows(model, [(layer, lookup[id(layer)])], panel, cfg)
        return on_device(row, layer.W_down.device)

    with sequential(pairs, requested, calibrate, transplant=transplant) as found:
        values = score(model)
    return {"layers": found, "scores": {k: values[k].tolist() for k in columns}}
