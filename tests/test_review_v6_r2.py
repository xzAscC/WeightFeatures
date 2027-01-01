"""CPU regression cases from the second v6 review."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml
from test_models import tiny

from weight_features import (
    ablation,
    capture,
    data,
    dose,
    experiments,
    joint,
    mediation,
    pipeline,
    scoring,
    trace,
    trajectories,
)
from weight_features.data import CONTENT, Panel, digest, fixture
from weight_features.sites import site_spectrum, sites, value_gauge
from weight_features.trajectories import Write

TINY = Path("configs/tiny.yaml")


def cache():
    saved = {}

    def save(name, fn):
        if name not in saved:
            saved[name] = fn()
        return saved[name]

    save.exists = saved.__contains__
    return save


def test_gsm_distractors_and_template_identity(monkeypatch):
    monkeypatch.syspath_prepend("scripts")
    import build_likelihood_data as builder
    import build_real_data as real

    text = "There are 100 total. First <<2+2=4>>4, then <<4*25=100>>100."
    row = next(builder.candidates("gsm8k", [{"question": "Q", "answer": text}]))
    _, steps, choices, _ = scoring.options({"benchmark": "gsm8k", **row})
    assert steps.endswith("<<2+2=") and choices == ["4", "3", "5", "6"]
    assert text[row["equation_position"]] == "4"
    owners = {}
    gate = real.choice("math", {"answer": "4"}, "Q")[0]
    data.register_prompt(owners, {}, gate, "gate")
    with pytest.raises(ValueError, match="leakage"):
        data.register_prompt(
            owners, {"template": "different-name"}, "other" + gate, "benchmarks"
        )
    for row in (
        {
            "benchmark": "numinamath",
            "verified": True,
            "answer": "4",
            "problem": "P",
            "distractors": [3, 5, 6],
        },
        {
            "benchmark": "openbookqa",
            "question_stem": "Q",
            "answerKey": "A",
            "choices": {"label": list("ABCD"), "text": list("wxyz")},
        },
    ):
        prompt = "".join(scoring.options(row)[:2])
        assert data.prompt_template(prompt) != data.prompt_template(gate)
        data.register_prompt(owners, row, prompt, "benchmarks")


def test_behavioral_decision_prefix_is_an_exclusion(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend("scripts")
    import build_likelihood_data as builder

    row = {
        "axis": "if",
        "positions": [3] * 4,
        "prompts": [f"{c}xyz longer version {c}" for c in "abcd"],
    }
    tok = SimpleNamespace(all_special_ids=(), encode=lambda x, **kw: list(map(ord, x)))
    for name in ("stage-training", "gate", "panel"):
        (tmp_path / f"{name}.jsonl").write_text(
            json.dumps(row) if name == "panel" else ""
        )
    blocked = builder.exclusions(tmp_path, {}, tok, 7)
    assert blocked.matches({}, [tok.encode("unrelated axyz context")])


def test_filtered_panel_still_finds_original_gate(tmp_path, monkeypatch):
    import transformers

    cfg = {
        "axes": list(CONTENT),
        "datasets": "datasets.yaml",
        "seed": 7,
        "initial": {"repo": "initial"},
        "target": {"repo": "target"},
        "parent": {"repo": "parent"},
        "tokenizer": {},
    }
    tok = SimpleNamespace(all_special_ids=(), encode=lambda x, **kw: list(map(ord, x)))
    monkeypatch.setattr(
        transformers.AutoTokenizer, "from_pretrained", lambda *a, **kw: tok
    )
    monkeypatch.setattr(pipeline, "snapshot", lambda **kw: tmp_path)
    monkeypatch.setattr(pipeline, "weight_identity", lambda spec: spec)
    monkeypatch.setattr(data, "read_position", lambda *args, **kwargs: 3)
    monkeypatch.setattr(
        scoring,
        "load_suite",
        lambda *a: [{"benchmark": "wikitext2", "text": "abcd different text"}],
    )
    catalog = {a: [{"path": a, "revision": "a" * 40}] for a in CONTENT}
    (tmp_path / "datasets.yaml").write_text(yaml.safe_dump(catalog))
    panel = []
    for split in data.SPLITS:
        for axis in CONTENT:
            for _ in range(2):
                text = (
                    chr(0xE000 + len(panel)) * 20
                    if panel
                    else "abcd longer measured document"
                )
                panel.append(
                    {
                        "axis": axis,
                        "source": axis,
                        "doc": str(len(panel)),
                        "split": split,
                        "text": text,
                    }
                )
    for key, rows in {
        "panel": panel,
        "stage-training": [{"text": "training"}],
        "gate": [{"text": "gate text"}],
        "benchmarks": [{"text": "separate benchmark"}],
    }.items():
        (tmp_path / f"{key}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows)
        )
    args = SimpleNamespace(
        command="sanity",
        output=tmp_path,
        config=tmp_path / "model.yaml",
        data=tmp_path,
        device="cpu",
        head=None,
    )
    original = pipeline.resolve_inputs(args, cfg)[0]
    key = pipeline.fingerprint(args, cfg, original, None, "mlp", "ablate", sanity=True)
    pipeline.shard(
        tmp_path / key / "sanity.json", "sanity", key, lambda: {"passed": True}
    )
    args.command, args.likelihood_data = "pathway-gate", tmp_path
    cfg.update(site_window=2, capture_rows=19, time_limit=10)
    actual = pipeline.resolve_inputs(args, cfg)[0]
    assert actual["calibration_panels"] == original["panels"] != actual["panels"]
    assert pipeline.calibration_gate(args, cfg, actual)["fingerprint"] == key


@pytest.mark.parametrize(
    "transform", [-torch.eye(2), torch.tensor([[0.0, 1.0], [-1.0, 0.0]])]
)
def test_interrupted_projection_rebuilds_on_sign_or_repeated_basis_change(
    monkeypatch, transform
):
    from weight_features.spectral import Spectrum

    save = cache()
    site = SimpleNamespace(name="0/o_proj")
    samples = [Panel([[1, 2], [3, 4]])] * 2
    basis = torch.eye(2)
    calls = []

    def inputs(model, selected, panel, batch):
        calls.append(1)
        if len(calls) == 2:
            raise TimeoutError
        return {site.name: torch.tensor(panel.ids).float()}

    monkeypatch.setattr(capture, "site_inputs", inputs)

    def run():
        return next(
            capture.projected_sites(
                None,
                [site],
                samples,
                {"batch": 2},
                save,
                lambda s: "site",
                lambda s: (s, Spectrum(basis, torch.ones(2), basis, 0)),
                lambda plan, z, *a: z @ plan[1].v,
                lambda plan, parts: (parts[0][0] * parts[1][0]).sum().item(),
            )
        )[1]

    with pytest.raises(TimeoutError):
        run()
    basis = transform
    assert run() == 30 and len(calls) == 4


@pytest.mark.parametrize("post", [False, True])
def test_bf16_ov_provenance_uses_both_releases_and_transported_delta(post):
    torch.manual_seed(17)
    o = torch.randn(8, 8).bfloat16()
    v = torch.randn(2, 4, 8).bfloat16()
    changed = (v.float() + 0.08 * torch.randn_like(v.float())).bfloat16()

    def write(out, values):
        return Write(out, values=values, gauge=value_gauge(values), post=post)

    parent = write(o, v)
    anchors = [write(o, torch.randn_like(v)) for _ in range(3)]
    directions = torch.randn(8, 1)

    def report(k):
        return trajectories.frozen_provenance(
            anchors, parent, write(o * k, changed / k), directions, ["math"], "1/o_proj"
        )

    expected = report(1)
    assert expected["rank"] > 0 and expected["sqnr"] > 10
    assert expected["bands"]["math/full"]["steps"] is not None
    for k in (2, 4):
        assert report(k) == expected


def test_default_head_identity_and_shared_hungarian_pair(monkeypatch):
    values = torch.randn(2, 4, 8)
    original = Write(torch.randn(8, 8), values=values, gauge=value_gauge(values))
    swap = torch.tensor([1, 0])
    other = trajectories.ordered(original, swap)
    raw = data.pack_tensor(torch.randn(2, 8))
    key = "1/o_proj"
    rows = {
        n: {"sites": {key: {"axes": {"math": {"nu_raw": raw, "valid": True}}}}}
        for n in (1, 12, 86)
    }
    monkeypatch.setattr(trajectories, "matrix_at", lambda *a: original)
    monkeypatch.setattr(trajectories, "read_write", lambda spec, *a, **kw: spec)
    calls = []

    def order(w, ref):
        calls.append(w)
        return swap if w is original else torch.arange(2)

    monkeypatch.setattr(trajectories, "head_order", order)
    cfg = {"seed": 7, "model": "fixture", "rotation_draws": 8, "raw": False}

    def run():
        return trajectories.site_credits(
            rows, list(rows), key, cfg, [original, other], "cpu"
        )

    assert run()["head_order"] == [[0, 1]] * 3 and not calls
    cfg["head_matching"] = "hungarian"
    assert run()["head_order"] == [[1, 0]] * 3
    assert len(calls) == 4 and all(w is original for w in calls)


@torch.no_grad()
def test_one_pass_energy_matches_downstream_post_norm(monkeypatch):
    cfg = pipeline.configure(TINY)
    panel = dose.energy_panel(fixture(cfg)["content", "calibration"])
    assert panel.domains.bincount().tolist() == [64] * 4
    model = tiny("olmo2", 2)
    edits, controls = [], []
    for site in sites(model, "down+o_proj"):
        spec = site_spectrum(site, "full")
        q = torch.eye(len(spec.s), dtype=torch.double)
        edits.append((site, ablation.project(spec, q[:, :1]), 0.4))
        controls.append((site, ablation.project(spec, q[:, 1:2])))
    save = cache()
    targets = dose.measure_edits(model, edits, panel, cfg, save, "target")
    calls = []
    run = experiments.run_model

    def count(*a, **kw):
        calls.append(1)
        return run(*a, **kw)

    monkeypatch.setattr(experiments, "run_model", count)
    for _ in range(2):
        check = dose.match_controls(model, controls, targets, panel, cfg, save, "draw")
    assert check["matched"] and len(calls) == 1
    scaled = [(s, c, check["sites"][s.name]["scale"]) for s, c in controls]
    actual = dose.measure_edits(model, scaled, panel, cfg, save, "actual")
    for a, b in zip(actual, targets, strict=True):
        assert a.mean().item() == pytest.approx(b.mean().item(), rel=1e-4)


def test_nonmonotone_common_dose_and_final_probe_energy():
    def point(feasible):
        return {
            "curve": [
                {"beta": b, "forward_kl": 0, "delta_nll": float(b not in feasible)}
                for b in dose.GRID
            ]
        }

    points = [point({0, 0.125, 0.5, 1}), point({0, 0.125, 0.25})]
    common = dose.common_dose(points)
    assert common == 0.125 and dose.select_dose(point({0, 0.25})["curve"], common) == 0
    doses = {
        n: {"energy": {"1": v}} for n, v in (("math", 1.0), ("qa", 1.0), ("code", 0.25))
    }
    probe = joint.probe_energies(doses, "code", ["math", "qa"])["1"]
    assert not probe["matched"] and probe["max_abs_mismatch"] == 0.75


@pytest.mark.parametrize(
    ("total", "identifiable"),
    [([0.0, 0.0, 0.0, 0.2], False), ([-0.2, 0.2, 0.2, 0.2], False), ([0.2] * 4, True)],
)
def test_ratio_intervals_require_identifiable_denominator(total, identifiable):
    base = {"math": torch.zeros(4, dtype=torch.double)}
    final = {"math": torch.tensor(total, dtype=torch.double)}
    swaps = {k: {"math": base["math"] + 0.2} for k in mediation.GROUPS}
    report = mediation.mediation(
        {"math": 0.0}, {"math": 0.05}, {k: {"math": 0.2} for k in swaps}
    )
    mediation.mediation_intervals(
        report, base, final, {**swaps, "baseline": base}, 1, {"math": 0.03}
    )
    assert (
        report["retained_bootstrap_fraction"]["math"]
        == sum(abs(x) > 0.03 for x in total) / 4
    )
    assert report["total_effect_ci95"] == report["ci95"]["T"]
    assert report["ratio_ci_identifiable"]["math"] is identifiable
    assert (report["ci95"]["mediation"]["down"]["math"] is not None) is identifiable


def test_ks_family_correction_and_missing_checkpoint_config(monkeypatch, tmp_path):
    monkeypatch.setattr(trace, "kstest", lambda *a: SimpleNamespace(pvalue=0.001))
    gate = trace.haar_gate([0.1, 0.9], 200)
    assert gate["passed"] and gate["p"] == 0.001 and gate["threshold"] == 0.01 / 22
    monkeypatch.setattr(pipeline, "snapshot", lambda **kw: tmp_path)
    (tmp_path / "model.safetensors").write_bytes(b"model")
    with pytest.raises(FileNotFoundError, match="config.json"):
        pipeline.weight_identity({"repo": "test"})
    (tmp_path / "config.json").write_text("{}")
    with pytest.raises(ValueError, match="architecture"):
        pipeline.weight_identity({"repo": "test"})


def test_trace_extends_across_sanity_and_device_independent_analysis(
    tmp_path, monkeypatch, capsys
):
    flags = ["--output", str(tmp_path), "--config", str(TINY)]
    model = ["--model", "pythia-70m"]
    calls = []

    def measured(cfg, point, *a):
        calls.append(point["n"])
        return {"point": point}

    monkeypatch.setattr(trace, "trace", measured)
    monkeypatch.setattr(
        pipeline,
        "execute",
        lambda *a, **kw: {"passed": True, "step_zero_certified": True},
    )
    monkeypatch.setattr(trajectories, "analyze_model", lambda *a: {"gate": a[-1]})

    def run(cmd, *extra):
        pipeline.main([cmd, *flags, *extra])
        return [json.loads(s) for s in capsys.readouterr().out.splitlines()]

    first = run("trace", *model, "--tier", "A0", "--capture-rows", "11")
    missing = run("analyze-trajectories", *model)[0]
    assert not missing["result"]["gate"]["passed"]
    sanity = run("sanity", "--site-window", "2")[0]
    assert run("trace", *model, "--tier", "A0", "--site-window", "7") == first
    run("trace", *model, "--tier", "A")
    run("trace", *model, "--tier", "B")
    assert len(set(calls)) == len(calls) == 10
    part = run("analyze-trajectories", *model, "--device", "cuda")[0]
    assert part["result"]["gate"]["digest"] == digest(sanity["result"])
    monkeypatch.setattr(
        trajectories, "analyze_model", lambda *a: pytest.fail("lost model shard")
    )
    assert run("analyze-trajectories", *model)[0] == part


def test_interrupted_proxy_keeps_complete_item_chunks(monkeypatch):
    calls = []
    rows = [{"axis": "qa", "n": i} for i in range(75)]

    def scorer(batch, *a):
        calls.append(batch[0]["n"])
        if len(calls) == 2:
            raise TimeoutError
        return lambda model: {"qa": torch.tensor([x["n"] for x in batch])}

    monkeypatch.setattr(mediation, "scorer", scorer)
    save = cache()

    def proxy():
        return mediation.proxy_values(None, rows, None, ["qa"], {}, save, "screen")

    with pytest.raises(TimeoutError):
        proxy()
    assert proxy()["qa"].tolist() == list(range(75))
    assert calls == [0, 32, 32, 64]


@torch.no_grad()
def test_completed_controls_skip_random_write_and_qr(monkeypatch):
    cfg = {**pipeline.configure(TINY), "band": "full", "pathway": "down"}
    panels = fixture(cfg)
    parent, child = [pipeline.tiny_model(n, "cpu") for n in ("parent", "target")]
    s = sites(parent)[1]
    spec = site_spectrum(s, "full")
    comp = ablation.project(spec, torch.eye(len(spec.s), dtype=torch.double)[:, :1])
    monkeypatch.setattr(
        mediation, "task_writes", lambda *a: {"math": [(s, comp, spec.u)]}
    )
    monkeypatch.setattr(mediation, "calibrate_dose", lambda *a, **kw: {"beta": 0.25})
    calls = []
    real = mediation.span_basis

    def counted(span):
        calls.append(span)
        return real(span)

    monkeypatch.setattr(mediation, "span_basis", counted)
    save = cache()

    def run():
        return mediation.pathway_gate(
            parent, child, panels, None, None, cfg, "cpu", save
        )

    first = run()
    assert len(calls) == 1 and len(first["transfers"]["math"]["controls"]) == 10
    monkeypatch.setattr(
        mediation, "random_write", lambda *a, **kw: pytest.fail("repeated control")
    )
    assert run() == first and len(calls) == 1


@torch.no_grad()
def test_smollm3_ridge_does_not_reverse_on_resume(monkeypatch):
    cfg = {
        **pipeline.configure(TINY),
        "axes": list(CONTENT),
        "raw": False,
        "site_window": 1,
        "model": "smollm3-3b",
        "permutation_draws": 10,
        "rotation_draws": 12,
    }
    model = tiny("smollm3", 2)
    monkeypatch.setattr(trace, "model_at", lambda *a: model)
    point = {"n": 1, "step": 40000}
    # Reuse the same weights without renormalizing them on each attempt.
    for layer in experiments.layers(model):
        layer.canonicalize()
    cfg["raw"] = True
    panel = fixture(cfg)

    def run(save):
        report = trace.trace(cfg, point, ({}, panel, None, None), "cpu", save)
        return report["sites"]["0/o_proj"]["axes"]["math"]["readout"]["full"][
            "observed"
        ]["ridge"]

    expected = run(cache())
    saved = cache()
    original = capture.site_inputs
    calls = []

    def interrupt(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise TimeoutError
        return original(*args, **kwargs)

    monkeypatch.setattr(capture, "site_inputs", interrupt)
    with pytest.raises(TimeoutError):
        run(saved)
    decompose = trace.left_spectrum

    def flip(m):
        squares, u = decompose(m)
        return squares, -u

    monkeypatch.setattr(trace, "left_spectrum", flip)
    assert abs(expected) > 0.1 and run(saved) == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize("mode", ["ablation", "behavior"])
@torch.no_grad()
def test_item_scores_resume_at_the_interrupted_range(monkeypatch, mode):
    cfg = {
        **pipeline.configure(TINY),
        "axes": [*CONTENT, "risk"],
        "raw": False,
        "pathway": "down",
        "band": "full",
        "capture_rows": 64,
    }
    panels = fixture(cfg)
    save = cache()
    starts = []

    def record(first):
        starts.append(first)
        if len(starts) == 2:
            raise TimeoutError

    if mode == "ablation":

        def losses(model, panel, *args):
            record(panel.ids[0])
            return torch.ones(len(panel.ids), 3)

        monkeypatch.setattr(ablation, "document_losses", losses)
        monkeypatch.setattr(
            ablation,
            "fit_sites",
            lambda *a: ({a: [] for a in CONTENT}, {a: {} for a in CONTENT}),
        )

        def run():
            return ablation.ablate(cfg, panels, None, "cpu", save)
    else:
        items = {
            "benchmarks": [{"axis": "risk", "prompts": [i] * 4} for i in range(70)]
        }

        def behavior(model, tok, pairs):
            record(pairs[0][0][0])
            return {"items": [1.0] * len(pairs)}

        monkeypatch.setattr(trace, "behavior", behavior)
        monkeypatch.setattr(
            trace, "document_losses", lambda m, p, *a: torch.ones(len(p.ids), 3)
        )

        def run():
            return trace.capability(None, panels, None, items, cfg, save)

    with pytest.raises(TimeoutError):
        run()
    run()
    assert len(starts) == 4 and starts[0] != starts[1] == starts[2]


@torch.no_grad()
def test_legacy_track_excludes_below_release_floor(monkeypatch):
    from weight_features import sites as site_module

    cfg = {**pipeline.configure(TINY), "axes": ["math"], "ref": 4, "eval": 4}
    a, b = [pipeline.tiny_model("parent", "cpu") for _ in range(2)]
    sites(b)[1].down.weight[0, 0].add_(1e-5)
    monkeypatch.setattr(site_module, "released_write", lambda s: s.W_down.bfloat16())
    result = experiments.track(a, b, 1, fixture(cfg), cfg, None)
    assert result["quantization_floor"] > 1e-5 and result["update_rank"] == 0
