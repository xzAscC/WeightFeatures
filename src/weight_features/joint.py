"""Edit all retained layers of a row at once, with one frozen dose per layer.

Only one model occupies the accelerator at a time. Each finished step is stored,
so a resumed run neither repeats a fit nor loads a target it no longer needs.
"""

import gc
from contextlib import ExitStack
from functools import cache, partial

import torch
from torch import nn

from .causal import (
    adjust_triad,
    calibration_panel,
    control_columns,
    decide,
    direct,
    oriented,
    pack_spectrum,
    propose,
    prune,
    replication,
    retain,
    scoped,
    screen_means,
    select,
    stack_controls,
    stiefel_null,
    summarize,
    unpack_spectrum,
    verdict,
)
from .data import GUARDS, digest, pack_tensor, token_stratified, unpack_tensor
from .dose import GRID as WORKING_GRID
from .dose import budget, calibrate_dose, common_dose, select_dose
from .experiments import run_model
from .interventions import (
    Reads,
    dose_grid,
    edit,
    effect,
    group_gate,
    random_write,
    sequential,
    smallest_dose,
    write,
    write_energy,
)
from .models import Slot, check_layers, layers
from .sites import site_numbers, site_spectrum, sites, truncate_update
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


def update_spectrum(
    parent, target, index, mode, device=None, *, pathway="down", band=None
):
    """Decompose the fitted matrix of one layer without moving whole models."""
    if band or pathway != "down":
        site = sites(target, pathway)[index]
        old = sites(parent, pathway)[index] if mode != "ablate" else None
        return site_spectrum(site, band or "leading", parent=old, device=device)
    weight = layers(target)[index].W_down
    weight = weight if device is None else weight.to(device)
    if mode != "ablate":
        weight = weight - layers(parent)[index].W_down.to(weight.device)
    spec = svd(weight)
    return (
        spec
        if mode == "ablate"
        else truncate_update(spec, sites(target)[index], sites(parent)[index])
    )


def fit_layer(target, index, spec, panels, name, cfg, save, *, keep):
    """Select one component and cache what a later change of its rank needs.

    The D2 contrast and the null traces of every rank up to the fitted one make
    the test after trimming an algebraic step. keep also stores the null refits,
    which the parent test of a transplant evaluates on its own activations.
    """
    layer = sites(target, cfg.get("pathway", "down"))[index]
    only_context = layer.token_only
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
        "current": {"b": pack_tensor(b), "null": traces},
    }
    if keep:
        result["bases"] = [row[1] for row in null]
    return result


def parent_check(parent, index, spec, panels, name, cfg, save, bases):
    """The D2 contrast and rank-wise null of a frozen fit on the parent."""
    ranks = [*range(1, bases[0].size(1) + 1)]
    b = replication(parent, index, spec, panels, name, cfg, "parent", save)
    null = stiefel_null(
        parent, index, spec, panels, name, cfg, ranks, "parent", save, bases=bases
    )
    return {"b": pack_tensor(b), "null": [row[0] for row in null]}


def cached_check(found, u, comp, role):
    """Repeat validate_component at any smaller rank without a forward pass."""
    null = [traces[comp.q.size(1) - 1] for traces in found[role]["null"]]
    return verdict(u, comp.q, unpack_tensor(found[role]["b"]), null)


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
    device = layer.W_down.device
    y, reads = on_device(row, device)
    delta = sign * write(comp.to(device), reads)
    return smallest_dose(layer.mlp_post, y, delta, target, full)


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


class Calibration:
    """Controls and working doses of a set of components, layer by layer.

    components[row][layer] are frozen before. In each layer all triad rows are
    matched to the smallest energy that every one of them can reach. A probe
    follows that energy up to its own full edit, whatever its controls can reach,
    and is skipped where the triad has none. shared_energy_matched[probe] tells
    whether it reached the shared energy in all of its layers. betas[row]
    lists the layers that are edited. Reads are only collected if a later step
    still needs them, so a finished run needs no forward pass.
    """

    def __init__(
        self, edited, targets, panels, cfg, names, bases, mode, save, components, tag
    ):
        self.edited, self.targets, self.cfg = edited, targets, cfg
        self.mode, self.components = mode, components
        self.panels = {
            name: calibration_panel(panels, name)
            for name, found in components.items()
            if found
        }
        self.reads = cache(self._reads)
        self.controls = {}
        self.betas = {name: {} for name in components}
        self.shared_energy_matched = {n: True for n in components if n not in names}
        self.report = {}
        sign = 1 if mode == "transplant" else -1
        for ell in sorted({ell for found in components.values() for ell in found}):
            here = [name for name, found in components.items() if ell in found]
            energy = {}
            for name in here:
                comp = components[name][ell]
                # A model in use sits on the device where its controls are drawn.
                layer = sites(edited(), cfg.get("pathway", "down"))[ell]
                seed = int(digest([cfg["seed"], ell, name])[:15], 16)
                drawn = control_draws(layer, comp, bases[name, ell], cfg, seed)
                if tag != "unpruned":
                    # Without trimming only the edits are scored, not their controls.
                    self.controls[name, ell] = drawn

                def reach(name=name, layer=layer, comp=comp, drawn=drawn, ell=ell):
                    return attainable(layer, self.reads(name)[ell], comp, drawn, sign)

                identity = [tag, *self.identity(name, ell)]
                energy[name] = save("energy-" + digest(identity), reach)
            limits = {name: ceiling for name, (_, ceiling) in energy.items()}
            shared = min((limits[n] for n in here if n in names), default=None)
            entry = {
                "attainable": limits,
                "target": shared,
                "zero_energy": [n for n in here if limits[n] <= 0],
                "skipped_probes": [],
            }
            self.report[str(ell)] = entry
            for name in here:
                full = energy[name][0]
                target = min(shared or 0.0, full)
                if target <= 0:
                    # This layer is dropped. It says nothing about the others.
                    if name not in names and limits[name] > 0:
                        entry["skipped_probes"].append(name)
                    continue
                if name not in names:
                    self.shared_energy_matched[name] &= full >= shared

                def dose(name=name, ell=ell, target=target, full=full):
                    layer = sites(edited(), cfg.get("pathway", "down"))[ell]
                    comp = components[name][ell]
                    row = self.reads(name)[ell]
                    return working_dose(layer, row, comp, sign, target, full)

                identity = [tag, "dose", target, *self.identity(name, ell)]
                self.betas[name][ell] = save("energy-" + digest(identity), dose)

    def identity(self, name, ell):
        """What fixes a component: its fit and the rows it was trimmed against."""
        return [
            self.mode,
            self.targets[name].key,
            name,
            ell,
            [
                [n, self.targets[n].key, found[ell].q.size(1)]
                for n, found in self.components.items()
                if ell in found
            ],
            self.components[name][ell].q.size(1),
        ]

    def _reads(self, name):
        """The reads of one row in every layer, on the unedited model."""
        model, found = self.edited(), self.components[name]
        blocks = sites(model, self.cfg.get("pathway", "down"))
        wanted = [
            (blocks[ell], comp.to(blocks[ell].W_down.device))
            for ell, comp in found.items()
        ]
        rows = read_rows(model, wanted, self.panels[name], self.cfg)
        return dict(zip(found, rows, strict=True))


def joint_interaction(after, down, attention, baseline, *, transplant):
    sign = 1 if transplant else -1
    return sign * (after - down - attention + baseline)


def plain_effects(baseline, after, opts, groups):
    return {
        k: effect(k, baseline[k], after[k], groups=groups.get(k), **opts)
        for k in baseline
    }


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
    guards=GUARDS,
    mode="ablate",
    save=direct,
    device=None,
    evaluation_tier="proxy",
    step_zero_certified=False,
    synthetic_haar_certified=False,
    step_zero_alignment_certified=None,
    data_verified=False,
):
    """Fit, trim, dose and score every row on all layers where it survives.

    targets maps each row to its Endpoint. Rollback and ablation use a single
    one. A transplant may give every row its own target of one shared parent.
    A code target outside the triad is a transfer probe. It is neither trimmed
    nor allowed to change the shared energy or the decision. guards names the
    prose guards that score returns. No claim can pass without both of them. A
    formal one also needs every layer, evaluation_tier "full_benchmark",
    step_zero_certified and data_verified, which state where the scores, the
    calibration and the data come from, and enough control draws.
    """
    names = list(cfg["triad"])
    probes = [name for name in targets if name not in names]
    transplant = mode == "transplant"
    sign = 1 if transplant else -1
    role = "parent" if transplant else "current"
    gated = [*dict.fromkeys([*names, "fluency", "code"])]
    columns = [*gated, *guards]
    endpoints = {targets[name].key: targets[name] for name in targets}
    if set(names) - set(targets) or set(probes) - {"code"}:
        raise ValueError("every triad row needs a target, and only code is a probe")
    if len(endpoints) > 1 and not transplant:
        raise ValueError("only a transplant can combine several targets")
    if not indices or sorted(set(indices)) != list(indices):
        raise ValueError("layers must be distinct and in ascending order")
    check_layers(parent, indices)
    working_only = cfg.get("controls_at_working_only", False)
    grid = list(WORKING_GRID) if working_only else cfg.get("beta_grid", [*GRID])
    if not grid or any(not 0 <= beta <= 1 for beta in grid):
        raise ValueError("invalid beta grid")
    provenance = {
        "evaluation_tier": evaluation_tier,
        "full_layer_coverage": list(indices) == list(range(len(layers(parent)))),
        "synthetic_haar_certified": synthetic_haar_certified,
        "step_zero_alignment_certified": step_zero_alignment_certified,
        "step_zero_certified": step_zero_certified,
        "data_verified": data_verified,
    }
    groups = getattr(score, "groups", {})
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

    pathway = cfg.get("pathway", "down")
    indices = site_numbers(indices, pathway)
    locations = sites(parent, pathway)
    report.update(
        pathway=pathway,
        band=cfg.get("band", "leading"),
        sites={str(i): locations[i].name for i in indices},
    )
    report["fit"] = {str(i): {} for i in indices}

    def edited():
        """The model that carries the edits. It needs no target in a transplant."""
        return slot.use(parent if transplant else targets[names[0]].model)

    def evaluate(fn, identity, model, wanted=columns, edits=()):
        def compute():
            m = model()
            blocks = sites(m, pathway)
            with ExitStack() as stack:
                for ell, comp, alpha in edits:
                    comp = comp.to(blocks[ell].W_down.device)
                    stack.enter_context(
                        edit(blocks[ell], comp, alpha, transplant=transplant)
                    )
                values = select(fn, wanted)(m)
            return {k: values[k].tolist() for k in wanted}

        values = save("scores-" + digest([mode, wanted, identity]), compute)
        return {k: torch.tensor(values[k], dtype=torch.double) for k in wanted}

    # Stage one. Every endpoint is fitted on its own discovery activations and
    # released before the next one is loaded.
    fitted, bases = {}, {}
    for key, endpoint in endpoints.items():
        mine = [name for name in rows if targets[name].key == key]
        local = scoped(save, mode, key, pathway, cfg.get("band"))
        gate = None
        if mode != "ablate":

            def screen(m, group, key=key):
                identity = ["gate", key, role, pathway, group]
                values = evaluate(gate_score, identity, lambda: m, gated)
                return screen_means(values, gate_score)

            def compare(endpoint=endpoint, screen=screen):
                # The replaced modules follow the device of the running model.
                groups = (pathway, "read")
                if transplant:
                    return group_gate(
                        slot.use(parent),
                        endpoint.model,
                        screen,
                        groups=groups,
                        gain=True,
                    )
                return group_gate(
                    slot.use(endpoint.model), parent, screen, groups=groups, gain=False
                )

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
                    str(ell): (
                        endpoint.noise(locations[ell].index)
                        if locations[ell].kind == "down"
                        else endpoint.noise(locations[ell].index, locations[ell].kind)
                    )
                    for ell in indices
                },
            )

        @cache
        def spectrum(ell, endpoint=endpoint, local=local):
            """The stored basis of one layer, which every later step has to share."""

            def compute():
                target = slot.use(endpoint.model)
                return pack_spectrum(
                    update_spectrum(
                        parent,
                        target,
                        ell,
                        mode,
                        device,
                        pathway=pathway,
                        band=cfg.get("band"),
                    )
                )

            return unpack_spectrum(local(f"spectrum-{ell}", compute))

        for ell in indices:
            for name in mine:
                fit = report["fit"][str(ell)]
                if not report["gate"]["eligible"][name]:
                    fit[name] = {"eligible": False, "validated": False}
                elif locations[ell].token_only and not token_stratified(name):
                    fit[name] = {
                        "rank": 0,
                        "validated": False,
                        "reason": "parallel layer-zero MLP",
                    }
                else:

                    def compute(
                        endpoint=endpoint,
                        ell=ell,
                        name=name,
                        local=local,
                        spectrum=spectrum,
                    ):
                        spec = spectrum(ell)
                        target = slot.use(endpoint.model)
                        return fit_layer(
                            target,
                            ell,
                            spec.to(sites(target, pathway)[ell].W_down.device),
                            panels,
                            name,
                            cfg,
                            local,
                            keep=transplant,
                        )

                    found = local(f"fit-{ell}-{name}", compute)
                    fit[name] = found["info"]
                    if mode != "ablate":
                        fit[name]["quantization_floor"] = spectrum(ell).quant_floor
                    if "component" in found:
                        fitted[name, ell] = found
                        bases[name, ell] = spectrum(ell).u
                value = noise.get(str(ell))
                if value is not None:
                    fit[name]["sqnr"] = value
                    if mode != "ablate":
                        # Only an edit of the update can be lost in its rounding.
                        fit[name]["sqnr_undecided"] = value < 10.0
            if not transplant:
                spectrum.cache_clear()
        if transplant:
            for name, ell in [k for k in fitted if k[0] in mine]:

                def check(ell=ell, name=name, local=local, spectrum=spectrum):
                    model = slot.use(parent)
                    return parent_check(
                        model,
                        ell,
                        spectrum(ell).to(sites(model, pathway)[ell].W_down.device),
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
        spectrum.cache_clear()

    # Stage two. Trim shared directions within each layer. No target is needed.
    base = {}

    def gate_effect(name, ell, comp, active):
        """Oriented effect of the full edit of this layer alone on the gate split."""
        fn = gate_score if row_gates is None else row_gates[name]
        if name not in base:
            identity = ["gate", role, origin, name, "baseline"]
            base[name] = evaluate(fn, identity, edited, [name])
        # The other targets fix what is trimmed here, and not only the rank left.
        rivals = [[a, targets[a].key] for a in active]
        identity = ["gate", role, targets[name].key, ell, name, rivals, comp.q.size(1)]
        change = evaluate(fn, identity, edited, [name], [(ell, comp, 1.0)])
        return oriented(sign * (change[name] - base[name][name]), fn, name)

    retained = {name: {} for name in rows}
    whole = {name: {} for name in rows}
    for ell in indices:
        fit = report["fit"][str(ell)]
        comps = {}
        for name in rows:
            if (name, ell) not in fitted:
                continue
            found = fitted[name, ell]
            comp = unpack_component(found["component"])
            if transplant:
                check = partial(cached_check, found, bases[name, ell], comp)
                if not retain(comp, fit[name], True, check):
                    continue
            comps[name] = comp
        adjust_triad({name: fit[name] for name in names}, transplant=transplant)
        if mode != "ablate":
            # As in one layer, a component that moves its own behavior the wrong
            # way will not be applied and must not trim the others.
            for name, comp in comps.items():
                change = gate_effect(name, ell, comp, [name])
                fit[name]["unpruned_gate_delta"] = change
            comps = {
                name: comp
                for name, comp in comps.items()
                if fit[name]["unpruned_gate_delta"] > 0
            }

        def keep(name, trimmed, active, fit=fit, ell=ell):
            info = fit[name]
            info.pop("layer_gate_delta", None)
            check = partial(cached_check, fitted[name, ell], bases[name, ell], trimmed)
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
        for name in names:
            if name in comps:
                whole[name][ell] = comps[name]

    # Stage three. Freeze controls, all working doses and the active rows on the
    # unedited model before any evaluation label is read. The rows without trimming
    # get doses by the same rule and are scored once, because trimming can lower
    # cross-effects.
    opts = {"seed": cfg["seed"], "draws": cfg["bootstraps"], "transplant": transplant}
    calibration = partial(
        Calibration, edited, targets, panels, cfg, names, bases, mode, save
    )
    trimmed = any(retained[name] for name in names)
    ranks = {n: {ell: c.q.size(1) for ell, c in retained[n].items()} for n in rows}
    if not working_only and any(whole[name] for name in names):
        plain = calibration(whole, "unpruned")
    else:
        plain = None
    if trimmed:
        working_point = calibration(retained, "ceiling")
        betas, report["calibration"] = working_point.betas, working_point.report
        retained = {
            name: {ell: comp for ell, comp in found.items() if ell in betas[name]}
            for name, found in retained.items()
        }
    active = [name for name in rows if retained[name]]
    if plain is not None and any(plain.betas.values()):
        if "+" in pathway:
            refs = locations if mode != "ablate" else sites(edited(), pathway)
            for n, doses in plain.betas.items():
                factor = budget(doses, refs, whole[n])
                plain.betas[n] = {i: b * factor for i, b in doses.items()}
        baseline = evaluate(score, ["evaluation", role, origin, "baseline"], edited)
        report["unpruned"] = {
            name: {
                "layers": list(doses),
                "doses": {str(ell): beta for ell, beta in doses.items()},
                "cells": plain_effects(
                    baseline,
                    evaluate(
                        score,
                        [
                            *("evaluation", role, "unpruned", targets[name].key, name),
                            [[ell, *plain.identity(name, ell)] for ell in doses],
                            list(doses.values()),
                        ],
                        edited,
                        edits=[(ell, whole[name][ell], b) for ell, b in doses.items()],
                    ),
                    opts,
                    groups,
                ),
            }
            for name, doses in plain.betas.items()
            if doses
        }
    if not trimmed:
        infos = [info for fit in report["fit"].values() for info in fit.values()]
        if all(info.get("reason") == "no update" for info in infos):
            return {**report, "status": "no update"}
        kind = "gate-aligned" if any(i["validated"] for i in infos) else "validated"
        return {**report, "status": f"no {kind} component"}
    if not any(name in names for name in active):
        return {**report, "status": "zero energy"}

    # Stage four. Score each row with all of its layers edited together.
    model = edited()
    blocks = sites(model, pathway)
    controls, panels_of = working_point.controls, working_point.panels
    refs = blocks if mode == "ablate" else locations
    scales = {n: budget(betas[n], refs, retained[n]) for n in active}
    raw = {n: dict(betas[n]) for n in active}
    if working_only:
        report["operating_point"] = {}
        for name in active:
            factors = betas[name]
            scale = scales[name]
            edits = [
                (blocks[i], retained[name][i], scale * b) for i, b in factors.items()
            ]
            point = save(
                "prose-"
                + digest(
                    [role, pathway, name, targets[name].key, list(factors.items())]
                ),
                partial(
                    calibrate_dose,
                    model,
                    edits,
                    calibration_panel(panels, "prose"),
                    cfg["batch"],
                    transplant=transplant,
                    save=save,
                    label=f"prose-{name}",
                    cfg=cfg,
                ),
            )
            report["operating_point"][name] = {**point, "budget_scale": scale}
        common = common_dose(report["operating_point"][n] for n in active if n in names)
        for name in active:
            factor = select_dose(report["operating_point"][name]["curve"], common)
            report["operating_point"][name]["applied_beta"] = factor
            betas[name] = {i: b * scales[name] * factor for i, b in raw[name].items()}
        active = [name for name in active if any(betas[name].values())]
        if not any(n in names for n in active):
            return {**report, "status": "no feasible positive dose"}
    else:
        for n in active:
            betas[n] = {i: b * scales[n] for i, b in raw[n].items()}
    baseline = evaluate(score, ["evaluation", role, origin, "baseline"], edited)
    report.update(beta_grid=list(grid), dose={})
    cells = {}
    for name in active:
        chosen = list(retained[name])
        curve_scale = budget(dict.fromkeys(chosen, 1.0), refs, retained[name])
        doses = (
            {}
            if working_only
            else {tuple([float(b) * curve_scale] * len(chosen)): b for b in grid}
        )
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
                scored = control_columns(columns, dose == working)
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
                        "scores": {k: baseline[k] for k in scored},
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
                if pathway == "down+o_proj" and dose == working:
                    singles = {
                        kind: evaluate(
                            score,
                            [*identity, kind],
                            edited,
                            edits=[e for e in edits if blocks[e[0]].kind == kind],
                        )
                        for kind in ("down", "o_proj")
                    }
                    report.setdefault("I_joint", {})[name] = {
                        col: oriented(
                            joint_interaction(
                                after[col],
                                singles["down"][col],
                                singles["o_proj"][col],
                                baseline[col],
                                transplant=transplant,
                            ),
                            score,
                            col,
                        )
                        for col in columns
                        if after[col].ndim == 1
                    }
                first = partial(working_point.reads, name)
                scored = control_columns(columns, dose == working)
                draws = [
                    score_control(
                        edited(),
                        blocks,
                        {ell: controls[name, ell][i][2] for ell in chosen},
                        lambda first=first, ell=chosen[0]: first()[ell],
                        requested,
                        panels_of[name],
                        cfg,
                        select(score, scored),
                        scored,
                        transplant=transplant,
                        save=save,
                        identity=[mode, scored, identity, space, draw],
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
                        stack_controls(spaces[space], col)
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
                report["dose"][name] = {
                    **point,
                    "raw_beta": {str(i): b for i, b in raw[name].items()},
                    "budget_scale": scales[name],
                    "layers": chosen,
                    "curve": curve,
                }
            if dose in doses:
                scores = summarize(result, opts, groups)
                curve.append(
                    {
                        **point,
                        "dose": doses[dose],
                        "budget_scale": curve_scale,
                        "scores": scores,
                    }
                )
    matched = {name: report["dose"][name]["matched"] for name in active}
    for name in probes:
        if name in cells:
            checks = probe_energies(report["dose"], name, names)
            report["probe"] = {
                name: {
                    **summarize(cells.pop(name), opts, groups),
                    "controls_matched": matched[name],
                    "shared_energy_matched": working_point.shared_energy_matched[name]
                    and all(row["matched"] for row in checks.values()),
                    "shared_energy_by_site": checks,
                }
            }
    # An unmatched control is weaker than the edit and proves nothing.
    shared = {}
    for i in indices:
        energies = [
            report["dose"][n]["energy"][str(i)] for n in cells if i in retained[n]
        ]
        if len(energies) > 1:
            shared[str(i)] = max(energies) - min(energies) <= 1e-4 * max(energies)
    report["shared_energy_matched"] = all(shared.values())
    report["shared_energy_by_site"] = shared
    reached = all(matched[name] for name in cells)
    provenance["shared_energy_matched"] = report["shared_energy_matched"]
    return {**report, **decide(cells, names, reached, opts, groups, provenance)}


def probe_energies(doses, probe, targets):
    """Check a probe against every measured target at the final working point."""
    checks = {}
    for site, actual in doses[probe]["energy"].items():
        energies = [
            doses[n]["energy"][site]
            for n in targets
            if n in doses and site in doses[n]["energy"]
        ]
        values = [actual, *energies]
        deviation = max(values) - min(values)
        checks[site] = {
            "targets": energies,
            "actual": actual,
            "max_abs_mismatch": deviation,
            "matched": bool(energies) and deviation <= 1e-4 * max(values),
        }
    return checks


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
    save=direct,
    identity=(),
):
    """Scale one draw layer by layer, then score it with all layers installed.

    Every scale and the scores are units of their own. A replay of one deep layer
    is short, but all layers of one draw together may exceed the process limit.
    """
    pairs = [
        (blocks[ell], c.to(blocks[ell].W_down.device)) for ell, c in chosen.items()
    ]
    lookup = {id(layer): ctrl for layer, ctrl in pairs}
    shallowest = pairs[0][0]

    def calibrate(layer):
        # No earlier edit reaches the first layer, so its reads are known.
        if layer is shallowest:
            row = first()
        else:
            (row,) = read_rows(model, [(layer, lookup[id(layer)])], panel, cfg)
        return on_device(row, layer.W_down.device)

    def unit(i, compute):
        return save("scale-" + digest([*identity, list(chosen)[i]]), compute)

    def scores():
        values = score(model)
        return {k: values[k].tolist() for k in columns}

    with sequential(
        pairs, requested, calibrate, transplant=transplant, unit=unit
    ) as found:
        values = save("control-" + digest(list(identity)), scores)
    return {"layers": found, "scores": values}
