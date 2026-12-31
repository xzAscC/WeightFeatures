"""Whole-path effects in both directions and task-specific forward transfers."""

from functools import partial

import torch

from .capture import site_inputs
from .causal import fixture_score, scorer, screen_means
from .data import CONTENT, SPLITS, concept_panel, population_name
from .dose import budget, calibrate_dose, installed
from .interventions import group_gate, random_write
from .models import Slot, load_classifier
from .readout import contrast
from .scoring import likelihood
from .sites import PATHWAYS, site_spectrum, sites
from .subspaces import Component
from .trace import permutations, seed

GROUPS = (*PATHWAYS, "read")


def mediation(base, child, effects, epsilon=0.03):
    total = {n: child[n] - x for n, x in base.items()}
    ratios = {
        g: {
            n: (effects[g][n] / t if abs(t) > epsilon + 1e-12 else None)
            for n, t in total.items()
        }
        for g in GROUPS
    }
    interaction = {
        n: effects["down+o_proj"][n] - effects["down"][n] - effects["o_proj"][n]
        for n in total
    }
    return {"T": total, "delta": effects, "mediation": ratios, "I_joint": interaction}


def coupling(baseline, edits, controls=None, scales=None):
    raw, adjusted, selectivity = {}, {}, {}
    for name, row in edits.items():
        raw[name] = {col: v - baseline[col] for col, v in row.items()}
        control = controls[name] if controls is not None else baseline
        values = {
            col: (v - control[col]) / (scales[col] if scales else 1.0)
            for col, v in row.items()
        }
        adjusted[name] = values
        other = [abs(v) for k, v in values.items() if k != name]
        selectivity[name] = values[name] - sum(other) / len(other) if other else None
    return {"M_ab": raw, "adjusted": adjusted, "D_a": selectivity}


def task_writes(parent, child, panels, names, cfg):
    """Rank-one D1 direction of the band update, frozen before the D2 randomization."""
    path = cfg["pathway"]
    pairs = [
        (a, b)
        for a, b in zip(sites(parent, path), sites(child, path), strict=True)
        if not a.token_only
    ]
    found = {name: [] for name in names}
    for population in sorted({population_name(name) for name in names}):
        samples = [panels[population, s] for s in SPLITS[:2]]
        zs = [
            site_inputs(child, [b for _, b in pairs], p, cfg["batch"]) for p in samples
        ]
        for old, new in pairs:
            spec = site_spectrum(new, cfg["band"], parent=old)
            if len(spec.s) < 2:
                continue
            d1, d2 = [z[new.name].to(spec.v) @ spec.v * spec.s for z in zs]
            for name in names:
                if population_name(name) != population:
                    continue
                a, b = [p.axis(name) for p in samples]
                direction = contrast(a).to(d1) @ d1
                if not direction.norm():
                    continue
                u = direction / direction.norm()
                heldout = d2 @ u
                null = permutations(
                    samples[1],
                    name,
                    cfg.get("permutation_draws", 256),
                    seed(name, cfg["seed"]),
                )
                stat = contrast(b).to(d2) @ heldout
                p = (1 + int((null.to(d2) @ heldout >= stat - 1e-12).sum())) / (
                    1 + len(null)
                )
                if p <= 0.05 and stat > 0:
                    comp = Component(
                        spec.u @ u[:, None], (u * spec.s)[None] @ spec.v.T, spec.gap
                    )
                    found[name].append((old, comp.to("cpu"), spec.u.cpu()))
        del zs
    return found


def pathway_gate(parent, child, panels, tokenizer, items, cfg, device, save):
    suite = items.get("likelihood") if items else None
    # The 70M pilot's reward attributes have no columns in the common suite.
    triad = ("math", "qa", "risk") if suite else cfg["triad"]
    names = list(dict.fromkeys([*triad, "code", "fluency"]))
    if cfg.get("fixture"):
        score = partial(fixture_score, names=names)
        screen = partial(fixture_score, names=names, gate=True)
    else:
        classifiers = {
            name: (
                load_classifier(s, device),
                {k: s[k] for k in ("tokens", "negative_reward", "positive_label")},
            )
            for name, s in cfg.get("classifiers", {}).items()
            if name in names and not suite
        }
        if suite:
            names = [*CONTENT[:3], "risk"]
        screen = scorer(items["gate"], tokenizer, names, classifiers)
        score = scorer(items["benchmarks"], tokenizer, names, classifiers)
    slot = Slot(device)
    path = cfg["pathway"]
    groups = (path, *(g for g in GROUPS if g != path))

    def evaluate(model):
        if suite:
            return likelihood(model, tokenizer, suite)
        return {"axes": screen_means(score(model), score)}

    measured = {}

    def observe(model, group, role):
        summary = save(f"{role}-{group}", partial(evaluate, model))
        measured[role, group] = summary
        return summary["axes"]

    try:
        # Selection has a dedicated item split, separate from all reported effects.
        eligible = group_gate(
            slot.use(parent),
            child,
            lambda m, g: screen_means(screen(m), screen),
            groups=(path,),
            gain=True,
        )["eligible"]
        forward = group_gate(
            parent, child, partial(observe, role="parent"), groups=groups, gain=True
        )
        backward = group_gate(
            slot.use(child), parent, partial(observe, role="child"), groups=groups
        )
        base = measured["parent", "baseline"]["axes"]
        final = measured["child", "baseline"]["axes"]
        report = {
            "forward": mediation(base, final, forward),
            "rollback": mediation(base, final, backward),
            "eligible": eligible,
            "parent": measured["parent", "baseline"],
            "child": measured["child", "baseline"],
            "pathway": path,
            "band": cfg["band"],
            "evaluation_tier": "likelihood_benchmark" if suite else "proxy",
        }
        if suite and cfg.get("native_think"):
            report["native_think"] = save(
                "native-think",
                partial(
                    likelihood, child, items["native_tokenizer"], suite, native=True
                ),
            )
        tasks = [name for name in triad if eligible.get(name) and name in base]
        writes = task_writes(parent, child, panels, tasks, cfg)
        edits, controls = {}, {}
        report["dose"] = {}
        for name, parts in writes.items():
            if not parts:
                report["dose"][name] = {"status": "unresolved by this panel"}
                continue
            slot.use(parent)
            scale = budget(
                dict.fromkeys(range(len(parts)), 1.0),
                [s for s, _, _ in parts],
                [c for _, c, _ in parts],
            )
            proposed = [(s, c, scale) for s, c, _ in parts]
            point = save(
                f"dose-{name}",
                partial(
                    calibrate_dose,
                    parent,
                    proposed,
                    concept_panel(panels, "prose", "calibration"),
                    cfg["batch"],
                    transplant=True,
                ),
            )
            report["dose"][name] = {**point, "budget_scale": scale}
            if not point["beta"]:
                continue

            def score_row(
                parts=parts, point=point, scale=scale, space=None, draw=0, name=name
            ):
                rng = torch.Generator().manual_seed(
                    seed(cfg["seed"], name, space, draw)
                )
                changes = []
                for site, c, u in parts:
                    if space:
                        c = random_write(c, rng, u if space == "within" else None)
                    changes.append((site, c, point["beta"] * scale))
                with installed(changes, transplant=True):
                    return evaluate(parent)["axes"]

            edits[name] = save(f"transfer-{name}", score_row)
            draws = [
                save(
                    f"control-{name}-{space}-{i}",
                    partial(score_row, space=space, draw=i),
                )
                for space in ("full", "within")
                for i in range(5)
            ]
            controls[name] = {
                col: sum(r[col] for r in draws) / len(draws) for col in base
            }
        return {**report, **coupling(base, edits, controls)}
    finally:
        slot.clear()
