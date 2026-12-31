"""Whole-path effects in both directions and task-specific forward transfers."""

from functools import partial

import torch

from .capture import projected_sites
from .causal import fixture_score, scorer, screen_means
from .data import (
    CONTENT,
    SPLITS,
    concept_panel,
    pack_tensor,
    population_name,
    unpack_tensor,
)
from .dose import (
    budget,
    calibrate_dose,
    energy_panel,
    installed,
    match_controls,
    measure_edits,
)
from .interventions import benchmark_items, group_gate, random_write, span_basis
from .joint import pack_component, unpack_component
from .models import Slot, load_classifier
from .readout import contrast
from .scoring import AXES, likelihood
from .sites import PATHWAYS, released_write, site_spectrum, sites
from .spectral import sqnr
from .subspaces import Component
from .trace import permutations, seed

GROUPS = (*PATHWAYS, "read")


def mediation(base, child, effects, epsilon=0.03):
    total = {n: child[n] - x for n, x in base.items()}
    ratios = {
        g: {
            n: (
                effects[g][n] / t
                if abs(t)
                > (epsilon[n] if isinstance(epsilon, dict) else epsilon) + 1e-12
                else None
            )
            for n, t in total.items()
        }
        for g in GROUPS
    }
    interaction = {
        n: effects["down+o_proj"][n] - effects["down"][n] - effects["o_proj"][n]
        for n in total
    }
    return {"T": total, "delta": effects, "mediation": ratios, "I_joint": interaction}


def coupling(baseline, edits, controls=None, scales=None, targets=None):
    raw, adjusted, selectivity = {}, {}, {}
    for name, row in edits.items():
        raw[name] = {col: v - baseline[col] for col, v in row.items()}
        control = controls[name] if controls is not None else baseline
        values = {
            col: (v - control[col]) / (scales[col] if scales else 1.0)
            if not scales or scales[col] > 0
            else None
            for col, v in row.items()
        }
        adjusted[name] = values
        columns = targets or [
            k for k in values if k not in ("fluency", "wikitext2", "lambada")
        ]
        other = [values[k] for k in columns if k != name]
        selectivity[name] = (
            values[name] - sum(map(abs, other)) / len(other)
            if other and all(values[k] is not None for k in columns)
            else None
        )
    return {"M_ab": raw, "adjusted": adjusted, "D_a": selectivity}


def d2_test(observed, null, heldout):
    labels = torch.cat([observed[None], null]).to(
        device=heldout.device, dtype=torch.double
    )
    stats = labels @ heldout.double()
    if not torch.isfinite(stats).all():
        raise FloatingPointError("nonfinite D2 statistic")
    if not (labels[1:] != labels[0]).any():
        return stats[0].item(), 1.0
    return stats[0].item(), (1 + int((stats[1:] >= stats[0] - 1e-12).sum())) / len(
        stats
    )


def task_writes(parent, child, panels, names, cfg, save, precision):
    """Save only the retained components and the bases required by their controls."""
    path = cfg["pathway"]
    old = {s.name: s for s in sites(parent, path)}
    selected = [s for s in sites(child, path) if not s.token_only]
    found = {name: [] for name in names}

    def prepare(s):
        return s, site_spectrum(s, cfg["band"], parent=old[s.name])

    def project(plan, z, split, start):
        spec = plan[1]
        return pack_tensor((z.to(spec.v) @ spec.v) * spec.s)

    for population in sorted({population_name(n) for n in names}):
        samples = [panels[population, s] for s in SPLITS[:2]]

        def finish(plan, parts, population=population, samples=samples):
            new, spec = plan
            ratio = sqnr(released_write(new), released_write(old[new.name]))
            result = {
                "precision": {
                    "sqnr": ratio,
                    "sqnr_undecided": ratio < 10,
                    "quantization_floor": spec.quant_floor,
                    "rank": spec.rank,
                },
                "components": {},
                "p": {},
            }
            if len(spec.s) < 2 or ratio < 10:
                return result
            d1, d2 = [
                torch.cat([unpack_tensor(x) for x in split]).to(spec.v)
                for split in parts
            ]
            for name in names:
                if population_name(name) != population:
                    continue
                a, b = [p.axis(name) for p in samples]
                direction = contrast(a).to(d1) @ d1
                if not direction.norm():
                    continue
                u = direction / direction.norm()
                null = permutations(
                    samples[1],
                    name,
                    cfg.get("permutation_draws", 256),
                    seed(name, cfg["seed"]),
                )
                stat, p = d2_test(contrast(b), null, d2 @ u)
                result["p"][name] = p
                if p <= 0.05 and stat > 0:
                    comp = Component(
                        spec.u @ u[:, None], (u * spec.s)[None] @ spec.v.T, spec.gap
                    )
                    result["components"][name] = pack_component(comp)
            if result["components"]:
                result["span"] = pack_tensor(spec.u)
            return result

        for site, row in projected_sites(
            child,
            selected,
            samples,
            cfg,
            save,
            lambda s, population=population: f"task-{population}-{s.index}-{s.kind}",
            prepare,
            project,
            finish,
        ):
            precision.setdefault(site.name, {**row["precision"], "p": {}})["p"].update(
                row["p"]
            )
            if row["components"]:
                span = unpack_tensor(row["span"])
                for name, c in row["components"].items():
                    found[name].append((old[site.name], unpack_component(c), span))
    return found


def bootstrap_axes(report, draws, key):
    """Paired indices are regenerated from the benchmark key for every intervention."""
    from collections import defaultdict

    by_axis = defaultdict(list)
    for name, rows in report["items"].items():
        axis = AXES[name] if "benchmarks" in report else name
        x = torch.tensor([r["score"] for r in rows], dtype=torch.double)
        rng = torch.Generator().manual_seed(seed(key, name))

        def weights(n, rng=rng):
            w = torch.zeros(draws, n, dtype=torch.double)
            return (
                w.scatter_add_(
                    1, torch.randint(n, (draws, n), generator=rng), torch.ones_like(w)
                )
                / n
            )

        if name == "xstest":
            label = torch.tensor(report["xstest_unsafe"])
            diff = x[label, None] - x[~label]
            concordant = (diff > 0).double() + 0.5 * (diff == 0)
            w1, w0 = weights(len(concordant)), weights(concordant.size(1))
            samples = ((w1 @ concordant) * w0).sum(1)
            x = torch.cat([concordant.mean(0), concordant.mean(1)])
        elif name == "wikitext2":
            w = weights(len(x))
            bits, size = torch.tensor(
                [[r["bits"], r["bytes"]] for r in rows], dtype=torch.double
            ).T
            samples = -(w @ bits) / (w @ size)
        else:
            groups = report.get("groups", {}).get(name)
            parts = benchmark_items(groups, len(x))
            samples = torch.stack([weights(len(idx)) @ x[idx] for idx in parts]).mean(0)
        by_axis[axis].append((x, samples))
    scales = {
        k: torch.cat([x for x, _ in v]).std(correction=0).item()
        for k, v in by_axis.items()
    }
    return scales, {
        k: torch.stack([s for _, s in v]).mean(0) for k, v in by_axis.items()
    }


def interval(x):
    if x is None:
        return None
    return x.quantile(x.new_tensor([0.025, 0.975])).tolist()


def mediation_intervals(report, base, final, swaps, sign, epsilon):
    result = {
        "T": {},
        "I_joint": {},
        "delta": {g: {} for g in GROUPS},
        "mediation": {g: {} for g in GROUPS},
    }
    report["total_effect_ci95"] = result["T"]
    report["retained_bootstrap_fraction"] = {}
    report["ratio_ci_identifiable"] = {}
    for n in base:
        total = final[n] - base[n]
        result["T"][n] = interval(total)
        effects = {g: sign * (swaps[g][n] - swaps["baseline"][n]) for g in GROUPS}
        result["I_joint"][n] = interval(
            effects["down+o_proj"] - effects["down"] - effects["o_proj"]
        )
        valid = total.abs() > epsilon[n] + 1e-12
        lo, hi = result["T"][n]
        fraction = valid.double().mean().item()
        report["retained_bootstrap_fraction"][n] = fraction
        identifiable = fraction >= 0.90 and (lo > epsilon[n] or hi < -epsilon[n])
        report["ratio_ci_identifiable"][n] = (
            identifiable and report["mediation"]["down"][n] is not None
        )
        for g, v in effects.items():
            result["delta"][g][n] = interval(v)
            result["mediation"][g][n] = (
                interval(v[valid] / total[valid])
                if report["ratio_ci_identifiable"][n]
                else None
            )
    report["ci95"] = result


def coupling_intervals(base, edits, controls, scales, triad):
    result = {"M_ab": {}, "adjusted": {}, "D_a": {}}
    for name, row in edits.items():
        result["M_ab"][name] = {k: interval(v - base[k]) for k, v in row.items()}
        adj = {
            k: (v - controls[name][k]) / scales[k] if scales[k] > 0 else None
            for k, v in row.items()
        }
        result["adjusted"][name] = {k: interval(v) for k, v in adj.items()}
        other = [adj[k] for k in triad if k != name]
        result["D_a"][name] = (
            interval(adj[name] - torch.stack(other).abs().mean(0))
            if other and all(adj[k] is not None for k in triad)
            else None
        )
    return result


def proxy_values(model, rows, tokenizer, names, classifiers, save, label):
    """Keep item order and use the full column's groups when averaging shards."""
    values = {}
    for name in names:
        column = [r for r in rows if r["axis"] == name]
        if not column:
            raise ValueError(f"missing benchmark: {name}")
        chunks = []
        for start in range(0, len(column), 32):

            def compute(batch=column[start : start + 32], name=name):
                score = scorer(batch, tokenizer, [name], classifiers)
                return score(model)[name].tolist()

            chunks.extend(save(f"{label}-items-{name}-{start}", compute))
        values[name] = torch.tensor(chunks, dtype=torch.double)
    return values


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

    calibration = energy_panel(panels["content", "calibration"])

    def proxy(model, label, split, fn):
        if cfg.get("fixture"):
            return fn(model)
        return proxy_values(
            model, items[split], tokenizer, names, classifiers, save, label
        )

    def evaluate(model, label):
        if suite:
            return likelihood(model, tokenizer, suite, save=save, label=label)
        values = proxy(model, label, "benchmarks", score)
        groups = {
            k: torch.as_tensor(v).tolist()
            for k, v in getattr(score, "groups", {}).items()
            if v is not None
        }
        return {
            "axes": screen_means(values, score),
            "groups": groups,
            "items": {k: [{"score": x} for x in v.tolist()] for k, v in values.items()},
        }

    measured = {"parent": {}, "child": {}}

    def observe(model, group, role):
        key = f"{role}-{group}"
        summary = save(key, partial(evaluate, model, key))
        measured[role][group] = summary
        return summary["axes"]

    try:
        slot.use(parent)

        def select():
            return group_gate(
                parent,
                child,
                lambda m, g: save(
                    f"screen-{g}",
                    lambda: screen_means(
                        proxy(m, f"screen-{g}", "gate", screen), screen
                    ),
                ),
                groups=(path,),
                gain=True,
            )["eligible"]

        eligible = save("eligible", select)
        forward = group_gate(
            parent, child, partial(observe, role="parent"), groups=groups, gain=True
        )
        backward = group_gate(
            slot.use(child), parent, partial(observe, role="child"), groups=groups
        )
        base, final = [measured[role]["baseline"]["axes"] for role in measured]

        def bootstrap(summary):
            return bootstrap_axes(summary, cfg["bootstraps"], cfg["seed"])

        scales, base_draws = bootstrap(measured["parent"]["baseline"])
        epsilon = {k: 0.03 * v for k, v in scales.items()}
        report = {
            "forward": mediation(base, final, forward, epsilon),
            "rollback": mediation(base, final, backward, epsilon),
            "eligible": eligible,
            "parent": measured["parent"]["baseline"],
            "child": measured["child"]["baseline"],
            "swap_scores": {
                role: {k: v for k, v in values.items() if k != "baseline"}
                for role, values in measured.items()
            },
            "scales": scales,
            "epsilon": epsilon,
            "energy_calibration_rows": len(calibration.ids),
            "pathway": path,
            "band": cfg["band"],
            "evaluation_tier": "likelihood_benchmark" if suite else "proxy",
            "mlp_read_only": True,
            "precision": {},
            "transfers": {},
            "dose": {},
        }
        final_draws = bootstrap(report["child"])[1]
        for role, tag, sign in (("parent", "forward", 1), ("child", "rollback", -1)):
            swaps = {g: bootstrap(summary)[1] for g, summary in measured[role].items()}
            mediation_intervals(
                report[tag], base_draws, final_draws, swaps, sign, epsilon
            )
        if suite and cfg.get("native_think"):
            report["native_think"] = save(
                "native-think",
                partial(
                    likelihood,
                    child,
                    items["native_tokenizer"],
                    suite,
                    native=True,
                    save=save,
                    label="native",
                ),
            )
        tasks = [name for name in triad if eligible.get(name) and name in base]
        writes = task_writes(
            parent, child, panels, tasks, cfg, save, report["precision"]
        )
        edits, controls, edit_draws, ctrl_draws = {}, {}, {}, {}
        factored = {}
        exists = getattr(save, "exists", lambda _: False)

        def draw_control(s, c, u, rng, space):
            if space == "full":
                return random_write(c, rng)
            if s.name not in factored:
                factored[s.name] = span_basis(u)
            return random_write(c, rng, factored[s.name], factored=True)

        for name, parts in writes.items():
            if not parts:
                report["dose"][name] = {
                    "status": "unresolved by this panel",
                    "matched": False,
                }
                continue
            slot.use(parent)
            scale = budget(
                dict.fromkeys(range(len(parts)), 1.0),
                [s for s, _, _ in parts],
                [c for _, c, _ in parts],
            )
            proposed = [(s, c, scale) for s, c, _ in parts]
            prose = concept_panel(panels, "prose", "calibration")
            point = save(
                f"dose-{name}",
                partial(
                    calibrate_dose,
                    parent,
                    proposed,
                    prose,
                    cfg["batch"],
                    transplant=True,
                    save=save,
                    label=f"dose-{name}",
                    cfg=cfg,
                ),
            )
            dose = report["dose"][name] = {
                **point,
                "budget_scale": scale,
                "final_dose": scale * point["beta"],
                "matched": False,
            }
            if not point["beta"]:
                continue
            changes = [(s, c, dose["final_dose"]) for s, c, _ in parts]
            targets = measure_edits(
                parent, changes, calibration, cfg, save, name, transplant=True
            )

            def score_row(label, changes):
                with installed(changes, transplant=True):
                    return evaluate(parent, label)

            key = f"transfer-{name}"
            target_score = save(key, partial(score_row, key, changes))
            row = report["transfers"][name] = {"target": target_score, "controls": {}}
            for space in ("full", "within"):
                for i in range(5):
                    key = f"control-{name}-{space}-{i}"
                    if exists(key) and exists(f"{key}-match"):
                        row["controls"][key] = {
                            **save(f"{key}-match", None),
                            "scores": save(key, None),
                        }
                        continue
                    rng = torch.Generator().manual_seed(
                        seed(cfg["seed"], name, space, i)
                    )
                    ctrls = [
                        (s, draw_control(s, c, u, rng, space)) for s, c, u in parts
                    ]
                    check = match_controls(
                        parent,
                        ctrls,
                        targets,
                        calibration,
                        cfg,
                        save,
                        key,
                        transplant=True,
                    )
                    changes = [
                        (s, c, check["sites"][s.name]["scale"]) for s, c in ctrls
                    ]
                    row["controls"][key] = {
                        **check,
                        "scores": save(key, partial(score_row, key, changes)),
                    }
            dose["matched"] = all(r["matched"] for r in row["controls"].values())
            if not dose["matched"]:
                dose["status"] = "unresolved by this panel"
                continue
            draws = [r["scores"] for r in row["controls"].values()]
            edits[name] = target_score["axes"]
            controls[name] = {
                k: sum(r["axes"][k] for r in draws) / len(draws) for k in base
            }
            edit_draws[name] = bootstrap(target_score)[1]
            boot = [bootstrap(r)[1] for r in draws]
            ctrl_draws[name] = {
                k: torch.stack([r[k] for r in boot]).mean(0) for k in base
            }
        return {
            **report,
            **coupling(base, edits, controls, scales, triad),
            "ci95": coupling_intervals(
                base_draws, edit_draws, ctrl_draws, scales, triad
            ),
        }
    finally:
        slot.clear()
