"""Rules of the written protocol that a claim, a corpus or a resumed run rests on."""

import json
import os
import re
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml
from safetensors.torch import load_file, save_file
from test_causal import Bpe, write_rows
from test_checkpoints import Hub, moves, pickled
from test_joint import ROWS, config, endpoint, frozen, gate_score, panel_scores
from test_models import tiny

from weight_features import (
    causal,
    data,
    evaluation,
    experiments,
    joint,
    models,
    pipeline,
)
from weight_features.data import (
    CONTENT,
    GUARDS,
    SPLITS,
    Exclusions,
    Panel,
    build,
    digest,
    fixture,
    sequences,
)
from weight_features.interventions import certify, dissociation, guard, joint_bootstrap
from weight_features.models import layers, load_checkpoint
from weight_features.pipeline import configure, main, shard, tiny_model
from weight_features.readout import Discovery
from weight_features.spectral import svd
from weight_features.subspaces import Component

A, B = "a" * 40, "b" * 40
TINY = Path("configs/tiny.yaml")
PILOT = Path("configs/pythia-70m-pilot.yaml")
LARGE = Path("configs/pythia-12b.yaml")

__all__ = ["moves"]


@pytest.fixture
def builder(monkeypatch):
    monkeypatch.syspath_prepend("scripts")
    import build_real_data

    return build_real_data


@pytest.fixture
def staging(monkeypatch):
    monkeypatch.syspath_prepend("scripts")
    import stage_hf

    return stage_hf


# --- Decisions -------------------------------------------------------------------


def binary(correct, *, flip=()):
    values = torch.zeros(200)
    values[:correct] = 1
    for i in flip:
        values[i] = 1 - values[i]
    return values


def test_exact_fractions_are_ties_in_every_bound():
    base = binary(100)
    # Three items turn wrong and one turns right. The interval ends at 6 of 200.
    after = binary(100, flip=(0, 1, 2, 100))
    controls = base.expand(20, -1)
    found = joint_bootstrap(base, after, controls, seed=7)
    assert found["delta_ci"][1] == pytest.approx(0.03, abs=1e-15)
    prose = torch.ones(200, 2)

    def cell(edited=base, control=base):
        return base, edited, *[control.expand(20, -1)] * 2

    scores = {
        "math": {
            **{name: cell() for name in ("risk", "code", "fluency", "lambada")},
            "math": cell(binary(60)),
            "qa": cell(after),
            "wikitext2": (prose, prose, *[prose.expand(20, -1, -1)] * 2),
        }
    }
    # A column that was not edited has to stay above the bound, so a tie fails.
    found = dissociation(scores, ROWS, seed=7, controls_matched=True)
    assert found["claim"] == "none" and found["guardrails_passed"]
    # Bounds that include their end accept the same tie, and FP32 inputs do too.
    assert guard("lambada", base, after, controls, seed=7)["passes"]
    scores["math"]["qa"] = cell(control=binary(90))
    found = dissociation(scores, ROWS, seed=7, controls_matched=True)
    assert found["cells"]["math"]["qa"]["full"]["control_cost"] == pytest.approx(0.05)
    assert found["claim"] == "selective_effect"


def test_benchmarks_of_a_concept_count_equally():
    groups = [0] * 100 + [1] * 900
    base = torch.ones(1000)
    after = base.clone()
    after[:10] = 0
    pooled = joint_bootstrap(base, after, base[None])
    found = joint_bootstrap(base, after, base[None], groups=groups)
    assert pooled["delta"] == pytest.approx(0.01)
    assert found["delta"] == found["eta"] == pytest.approx(0.05)
    lo, hi = found["delta_ci"]
    assert 0.01 < lo < 0.05 < hi < 0.09
    # Items never move between benchmarks, so an untouched one adds no variance.
    after = torch.cat([torch.zeros(100), torch.ones(900)])
    exact = joint_bootstrap(base, after, base[None], groups=groups)
    assert exact["delta_ci"] == pytest.approx([0.5, 0.5])
    same = joint_bootstrap(base, after, base[None], groups=[3] * 1000)
    assert same == joint_bootstrap(base, after, base[None])
    with pytest.raises(ValueError, match="one benchmark"):
        joint_bootstrap(base, after, base[None], groups=[0])
    # The scorer names the groups, and every decision uses them.
    rows = [
        {"axis": "qa", "source": "s", "benchmark": name, "text": "a", "answers": []}
        for name in ("mmlu", "trivia", "mmlu")
    ]
    score = causal.scorer(
        [*rows, {"axis": "math", "source": "s"}], None, ["math", "qa"]
    )
    assert score.groups == {"math": [0], "qa": [0, 1, 0]}
    means = causal.screen_means({"qa": torch.tensor([1.0, 0.0, 0.0])}, score)
    assert means == {"qa": 0.25}
    scores = panel_scores(change=0.0)
    for row in scores.values():
        base, _, *controls = row["qa"]
        half = torch.arange(64) < 8
        row["qa"] = base, base - 0.2 * half, *controls
    codes = {"qa": (torch.arange(64) >= 8).long()}
    kwargs = {"controls_matched": True, "draws": 20}
    cells = dissociation(scores, ROWS, groups=codes, **kwargs)["cells"]
    assert cells["qa"]["qa"]["full"]["delta"] == pytest.approx(0.1)
    cells = dissociation(scores, ROWS, **kwargs)["cells"]
    assert cells["qa"]["qa"]["full"]["delta"] == pytest.approx(0.025)


COMPLETE = {
    "evaluation_tier": "full_benchmark",
    "full_layer_coverage": True,
    "step_zero_certified": True,
    "synthetic_haar_certified": True,
    "step_zero_alignment_certified": True,
    "data_verified": True,
}


def test_only_a_complete_run_turns_the_statistics_into_a_claim():
    opts = {"draws": 20, "seed": 0, "transplant": False}
    scores = panel_scores(controls=20)
    found = causal.decide(scores, ROWS, True, opts, provenance=COMPLETE)
    for report in (found["decision"], found["triad"]):
        assert report["claim"] == report["statistical_claim"] == "triple_dissociation"
        assert report["passes"] and report["exploratory_reasons"] == []
    cells = found["triad"]["cells"]
    for change, reason in (
        ({"evaluation_tier": "proxy"}, "proxy_evaluation"),
        ({"full_layer_coverage": False}, "partial_layer_coverage"),
        ({"step_zero_certified": False}, "step_zero_not_certified"),
        ({"data_verified": False}, "data_not_verified"),
        ({}, "too_few_controls"),
    ):
        given = {**COMPLETE, **change}
        used = scores if change else panel_scores(controls=19)
        found = causal.decide(used, ROWS, True, opts, provenance=given)
        for report in (found["decision"], found["triad"]):
            assert report["claim"] == "none" and not report["passes"]
            assert report["statistical_claim"] == "triple_dissociation"
            assert report["statistical_passes"]
            assert report["exploratory_reasons"] == [reason]
        # The matrix itself never depends on where the run comes from.
        assert not change or found["triad"]["cells"] == cells
    # One short column is enough, whichever kind of control it lacks.
    for kind in (2, 3):
        cut = panel_scores(controls=20)
        cell = [*cut["qa"]["code"]]
        cell[kind] = cell[kind][:1]
        cut["qa"]["code"] = tuple(cell)
        found = causal.decide(cut, ROWS, True, opts, provenance=COMPLETE)["decision"]
        assert found["exploratory_reasons"] == ["too_few_controls"]
        assert found["control_draws"] == 1 and found["claim"] == "none"
    # Nothing is claimed by default, and a complete run cannot rescue a failure.
    found = causal.decide(scores, ROWS, True, opts)["decision"]
    assert len(found["exploratory_reasons"]) == 4 and found["claim"] == "none"
    found = causal.decide(scores, ROWS, False, opts, provenance=COMPLETE)
    assert found["decision"]["claim"] == "none"
    assert not found["decision"]["exploratory_reasons"]
    with pytest.raises(ValueError, match="unknown evaluation tier"):
        certify({"claim": "none", "passes": False}, evaluation_tier="full")


def test_only_the_whole_pilot_is_a_full_benchmark():
    triad = ["formality", "sentiment", "toxicity"]
    found = dict.fromkeys(triad)
    gate = [{"axis": x} for x in (*triad, "fluency", "code") for _ in range(200)]
    texts = [f"article {i}" for i in range(50)]
    articles = [{"axis": "wikitext2", "text": x, "doc": digest(x)} for x in texts]
    lambada = [{"axis": "lambada"}] * 200
    rows = [*gate, *articles, *lambada]

    def tier(rows=rows, gate=gate, triad=triad, found=found, guards=GUARDS):
        return causal.evaluation_tier(rows, gate, triad, found, guards)

    assert tier() == "full_benchmark"
    # One missing item of any column, on either split, and one missing article.
    for name in (*triad, "fluency", "code"):
        i = next(i for i, row in enumerate(gate) if row["axis"] == name)
        assert tier(gate=gate[:i] + gate[i + 1 :]) == "proxy"
        assert tier(rows[:i] + rows[i + 1 :]) == "proxy"
    assert tier([*gate, *articles, *lambada[1:]]) == "proxy"
    assert tier([*gate, *articles[1:], *lambada]) == "proxy"
    # The case of the review: two words of prose and one passage.
    assert tier([*gate, articles[0], lambada[0]]) == "proxy"
    # A repeated article counts once, and a clipped one cannot prove its text.
    assert tier([*gate, *articles[1:], articles[1], *lambada]) == "proxy"
    assert tier([*rows, {**articles[0], "text": "article"}]) == "proxy"
    assert tier(found={}) == tier(guards=GUARDS[:1]) == "proxy"
    # A smaller triad leaves out columns that an edit must not harm.
    assert tier(triad=triad[:1]) == tier(triad=triad[:2]) == "proxy"
    more = [*rows, *({"axis": "math"} for _ in range(500))]
    assert tier(more, triad=["math", *triad[:2]]) == "proxy"


def test_a_claim_needs_every_input_file_in_the_build_manifest(tmp_path):
    names = ("panel", "gate", "benchmarks", "stage-training")
    inputs = {name: digest(name) for name in names}
    assert not pipeline.built_data(tmp_path, inputs)
    path = tmp_path / "manifest.json"

    def built(files, inputs=inputs):
        path.write_text(json.dumps({"files": files}))
        return pipeline.built_data(tmp_path, inputs)

    files = {f"{name}.jsonl": sha for name, sha in inputs.items()}
    assert built(files)
    for name in names:
        # An edited file, one that the builder never wrote, and one not supplied.
        assert not built({**files, f"{name}.jsonl": "other"})
        assert not built({k: v for k, v in files.items() if k != f"{name}.jsonl"})
        assert not built(files, {k: v for k, v in inputs.items() if k != name})


def test_the_cli_hands_the_checked_data_to_the_claim(monkeypatch, tmp_path, capsys):
    names = ("panel", "gate", "benchmarks", "stage-training")
    inputs = {name: digest(name) for name in names}
    monkeypatch.setattr(
        pipeline, "resolve_inputs", lambda *a: (dict(inputs), None, None, None)
    )
    label = {"coverage": "verified"}
    monkeypatch.setattr(pipeline, "check_training", lambda *a: dict(label))
    seen = []

    def execute(*args, certified=False, verified=False):
        seen.append((certified, verified))
        return {"passed": True, "initial_step": 0, "step_zero_certified": True}

    monkeypatch.setattr(pipeline, "execute", execute)
    flags = ["--config", str(PILOT), "--data", str(tmp_path)]
    main(["sanity", *flags, "--output", str(tmp_path / "out")])
    files = {f"{name}.jsonl": sha for name, sha in inputs.items()}
    for i, (coverage, written, expected) in enumerate(
        (
            ("verified", files, True),
            ("verified", {**files, "gate.jsonl": "other"}, False),
            ("unverified_manifest", files, False),
        )
    ):
        label["coverage"] = coverage
        (tmp_path / "manifest.json").write_text(json.dumps({"files": written}))
        # The gate of the same configuration serves all three.
        for path in (tmp_path / "out").glob("*/intervene.json"):
            path.unlink()
        main(["intervene", *flags, "--output", str(tmp_path / "out")])
        assert seen[-1] == (True, expected), i
    capsys.readouterr()


@torch.no_grad()
def test_step_zero_is_certified_only_where_a_step_is_stated(monkeypatch, tmp_path):
    monkeypatch.setattr(pipeline, "load_checkpoint", lambda *a: tiny_model("x", "cpu"))
    monkeypatch.setattr(experiments, "sanity", lambda *a, **k: {"passed": True})
    args = SimpleNamespace(command="sanity", device="cpu", layer=None, head=None)

    def report(**initial):
        cfg = {"seed": 7, "raw": True, "initial": initial}
        return pipeline.execute(args, cfg, tmp_path, "key", ({}, {}, None, None))

    assert report(step=0)["step_zero_certified"] is True
    unstated = report()
    assert unstated["initial_step"] is None
    assert unstated["step_zero_certified"] is False
    # Every shipped configuration states its first step.
    for path in Path("configs").glob("*.yaml"):
        if path.stem in ("tiny", "datasets", "trajectories", "sources"):
            continue
        cfg = configure(path)
        assert cfg["initial"]["step"] == pipeline.initial_step(cfg)
        assert cfg["initial"]["step"] == (40000 if "smollm3" in path.name else 0)


@torch.no_grad()
@pytest.mark.parametrize("indices", [[1], [0, 1]])
def test_joint_edits_report_their_layer_coverage(monkeypatch, indices):
    cfg = config(beta_grid=[1.0], triad=["math"], controls=1)
    monkeypatch.setattr(joint, "fit_layer", frozen({"math": [0]}))
    parent, current = tiny_model("parent", "cpu"), tiny_model("target", "cpu")
    names = ["math", "fluency", "code", *GUARDS]
    result = joint.intervene_layers(
        parent,
        {"math": endpoint(current)},
        indices,
        fixture(cfg),
        cfg,
        lambda m: causal.fixture_score(m, names=names),
        gate_score=gate_score,
        **{k: v for k, v in COMPLETE.items() if k != "full_layer_coverage"},
    )
    found = result["decision"]
    assert found["full_layer_coverage"] is (len(indices) == 2)
    # One draw per control is never enough for the protocol.
    expected = [] if len(indices) == 2 else ["partial_layer_coverage"]
    assert found["exploratory_reasons"] == [*expected, "too_few_controls"]
    assert found["control_draws"] == 1 and found["data_verified"]


@torch.no_grad()
def test_every_dose_is_frozen_before_the_first_label(monkeypatch):
    cfg = config(beta_grid=[1.0], triad=["math", "qa"], controls=1)
    monkeypatch.setattr(joint, "fit_layer", frozen({"math": [0], "qa": [1]}))
    events, real = [], joint.Calibration

    class Spy(real):
        def __init__(self, *args):
            super().__init__(*args)
            events.append(args[-1])

    monkeypatch.setattr(joint, "Calibration", Spy)
    names = ["math", "qa", "fluency", "code", *GUARDS]

    def score(model):
        events.append("label")
        return causal.fixture_score(model, names=names)

    current = tiny_model("target", "cpu")
    joint.intervene_layers(
        tiny_model("parent", "cpu"),
        dict.fromkeys(cfg["triad"], endpoint(current)),
        [1],
        fixture(cfg),
        cfg,
        score,
        gate_score=gate_score,
    )
    assert events[:3] == ["unpruned", "ceiling", "label"]
    assert set(events[3:]) == {"label"}


@torch.no_grad()
def test_probe_dose_follows_the_edit_and_not_its_controls(monkeypatch):
    cfg = config(beta_grid=[1.0], controls=1)
    parent, current = tiny_model("parent", "cpu"), tiny_model("target", "cpu")
    columns = {"math": [0], "qa": [1], "risk": [2], "code": [3]}
    monkeypatch.setattr(joint, "svd", lambda w: svd(w, k=12))
    monkeypatch.setattr(joint, "fit_layer", frozen(columns))
    energies, targets = joint.attainable, []
    code = svd(layers(current)[1].W_down, k=12).u[:, [3]]
    scale = {}

    def attainable(layer, row, comp, *args):
        full, _ = energies(layer, row, comp, *args)
        # The triad shares one unit of energy. Only the code controls saturate.
        if torch.equal(comp.q, code):
            return scale["full"], 0.3
        return max(full, 1.0), 1.0

    def dose(layer, row, comp, sign, target, full):
        if torch.equal(comp.q, code):
            targets.append((target, full))
        return 0.5

    monkeypatch.setattr(joint, "attainable", attainable)
    monkeypatch.setattr(joint, "working_dose", dose)

    def run(full):
        scale["full"] = full
        targets.clear()
        result = joint.intervene_layers(
            parent,
            dict.fromkeys([*cfg["triad"], "code"], endpoint(current)),
            [1],
            fixture(cfg),
            cfg,
            causal.fixture_score,
            gate_score=gate_score,
        )
        assert result["calibration"]["1"]["zero_energy"] == []
        return result["probe"]["code"]["shared_energy_matched"]

    # The mocked dose is feasible but the measured post-scaling energies differ.
    assert run(1.2) is False and targets == [(1.0, 1.2)]
    monkeypatch.setattr(
        joint,
        "edit_energies",
        lambda model, edits, panel, *args, **kw: [
            torch.ones(len(panel.ids)) for _ in edits
        ],
    )
    assert run(1.2) is True and targets == [(1.0, 1.2)]
    assert run(0.6) is False and targets == [(0.6, 0.6)]


@torch.no_grad()
def test_cache_keys_name_the_mode_and_the_rows_of_a_layer():
    keys = {}

    def record(mode):
        def save(key, fn):
            keys.setdefault(mode, set()).add(key)
            return fn()

        return save

    cfg = config(triad=["math"], eval=4, controls=1)
    pair = tiny_model("parent", "cpu"), tiny_model("target", "cpu")
    for mode in ("ablate", "rollback"):
        # One result store may serve both calls through the Python interface.
        causal.intervene(
            *pair,
            1,
            fixture(cfg),
            {**cfg, "bootstraps": 4},
            causal.fixture_score,
            gate_score=gate_score,
            mode=mode,
            save=record(mode),
        )
    assert keys["ablate"].isdisjoint(keys["rollback"])
    comp = SimpleNamespace(q=torch.eye(4)[:, :1])

    def identity(other):
        calibration = object.__new__(joint.Calibration)
        calibration.mode = "transplant"
        calibration.components = {"math": {0: comp}, "qa": {0: comp}}
        calibration.targets = {
            "math": SimpleNamespace(key="m"),
            "qa": SimpleNamespace(key=other),
        }
        return calibration.identity("math", 0)

    assert identity("a") != identity("b")


# --- Resumable forward passes ----------------------------------------------------


class Units:
    """Shards on disk, with an interruption before a chosen number of new ones."""

    def __init__(self, root, stop=None):
        self.root, self.stop, self.computed = root, stop, []

    def __call__(self, key, fn):
        def compute():
            if len(self.computed) == self.stop:
                raise TimeoutError(key)
            value = fn()
            self.computed.append(key)
            return value

        return shard(self.root / f"{key}.json", key, "run", compute)

    def discard(self, prefix):
        for path in self.root.glob(f"{prefix}*.json"):
            path.unlink()


@torch.no_grad()
def test_observed_passes_resume_at_their_first_missing_rows(monkeypatch, tmp_path):
    cfg = {"axes": ["math"], "seed": 7, "batch": 32}
    model, panels = tiny_model("target", "cpu"), fixture(cfg)
    samples = [panels["content", s] for s in SPLITS[:2]]
    layer = layers(model)[1]
    basis = [svd(layer.W_down).v, torch.eye(48)[:, :2]]

    def go(save):
        moments = Discovery(samples[0], ["math"], basis[0], readout=True)
        args = model, layer, samples, basis, cfg, None, save, "x"
        return experiments.observe(*args, moments=moments), moments

    whole = Discovery(samples[0], ["math"], basis[0], readout=True)
    expected, _ = experiments.coordinates(
        model, layer, samples, basis, cfg, None, moments=whole
    )
    # 384 rows per half in units of 96, which end between two batches.
    monkeypatch.setattr(experiments, "OBSERVED_ROWS", 100)
    with pytest.raises(TimeoutError):
        go(Units(tmp_path, stop=5))
    rest = Units(tmp_path)
    found, moments = go(rest)
    assert len(rest.computed) == 3
    for a, b in zip(expected, found, strict=True):
        for (x, _), (y, _) in zip(a, b, strict=True):
            assert torch.equal(x, y)
    for field in ("fit", "second"):
        a, b = getattr(whole, field)["math"], getattr(moments, field)["math"]
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)
    again, repeated = go(Units(tmp_path, stop=0))
    assert torch.equal(again[0][0][0], found[0][0][0])
    assert torch.equal(repeated.second["math"], moments.second["math"])
    # Projections on another basis, even with flipped signs, are not reused.
    basis[0] = -basis[0]
    with pytest.raises(TimeoutError):
        go(Units(tmp_path, stop=0))


@torch.no_grad()
def test_tracking_reaches_its_end_through_any_interruptions(monkeypatch, tmp_path):
    cfg = yaml.safe_load(TINY.read_text())
    cfg.update(axes=["math", "if"], ref=30, eval=10, pool_block=20)
    monkeypatch.setattr(experiments, "OBSERVED_ROWS", 128)
    pair = tiny_model("parent", "cpu"), tiny_model("target", "cpu")

    def go(save):
        return experiments.track(*pair, 1, fixture(cfg), cfg, None, save=save)

    attempts = 0
    while True:
        attempts += 1
        assert attempts < 100
        units = Units(tmp_path, stop=7)
        try:
            found = go(units)
            break
        except TimeoutError:
            # Every process leaves something behind for the next one.
            assert len(units.computed) == 7
    assert attempts > 3
    assert json.loads(json.dumps(found)) == json.loads(
        json.dumps(go(lambda _, fn: fn()))
    )
    kinds = " ".join(path.name for path in tmp_path.iterdir())
    for part in ("neurons", "readout", "signal", "validation", "trials"):
        assert part in kinds


@torch.no_grad()
def test_a_null_block_resumes_inside_its_forward_pass(monkeypatch, tmp_path):
    cfg = {"axes": ["math"], "seed": 7, "batch": 32, "eval": 6, "pool_block": 3}
    parent, current = tiny_model("parent", "cpu"), tiny_model("target", "cpu")
    panels = fixture(cfg)
    spec = svd(layers(current)[1].W_down)
    read, real = [], experiments.run_model

    def run_model(model, ids, *args, **kwargs):
        read.append(len(ids))
        return real(model, ids, *args, **kwargs)

    monkeypatch.setattr(experiments, "run_model", run_model)

    def go(save, model=current, **options):
        # Two bases per pass, so that one block needs several of them.
        entries = 2 * 384 * spec.v.size(1)
        monkeypatch.setattr(experiments, "PROJECTION_ENTRIES", entries)
        args = model, 1, spec, panels, "math", cfg, [1, 2], "current", save
        return json.loads(json.dumps(causal.stiefel_null(*args, **options)))

    expected = go(causal.direct)
    other = go(causal.direct, parent, fit_model=current)
    # 384 rows per half in four ranges.
    monkeypatch.setattr(experiments, "OBSERVED_ROWS", 100)

    def resumed(root, **options):
        root.mkdir()
        attempts = 0
        while True:
            attempts += 1
            assert attempts < 50
            units = Units(root, stop=3)
            read.clear()
            try:
                found = go(causal.scoped(units, "x"), **options)
            except TimeoutError:
                # Less than one half is read before something is kept.
                assert len(units.computed) == 3 and sum(read) <= 4 * 96
                continue
            return found, attempts

    found, attempts = resumed(tmp_path / "one")
    # Two blocks of two passes, each with eight ranges, and one unit per block.
    assert attempts > 2 * (2 * 8) // 3
    for a, b in zip(expected, found, strict=True):
        assert a[0] == pytest.approx(b[0], rel=1e-5)
    names = [path.name for path in (tmp_path / "one").iterdir()]
    # The projections go once their block is complete.
    assert len(names) == 2 and all(name.startswith("stiefel-") for name in names)
    found, _ = resumed(tmp_path / "two", model=parent, fit_model=current)
    for a, b in zip(other, found, strict=True):
        assert a[0] == pytest.approx(b[0], rel=1e-5)
    assert len(list((tmp_path / "two").iterdir())) == 2


def test_the_cli_removes_the_ranges_of_finished_null_blocks(
    monkeypatch, tmp_path, capsys
):
    raw = yaml.safe_load(TINY.read_text())
    raw.update(axes=["math"], ref=30, eval=10, pool_block=20)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw))
    monkeypatch.setattr(experiments, "OBSERVED_ROWS", 128)
    stored, real = set(), pipeline.shard

    def spy(path, *args):
        stored.add(path.name)
        return real(path, *args)

    monkeypatch.setattr(pipeline, "shard", spy)
    main(["track", "--config", str(path), "--output", str(tmp_path / "out")])
    capsys.readouterr()
    left = {p.name for p in (tmp_path / "out").rglob("*.json")}
    draws = {name for name in stored if re.search(r"-draws\d", name)}
    assert draws and stored - left == draws


@torch.no_grad()
def test_long_context_models_read_articles_in_short_windows():
    calls = []

    class Letters(Bpe):
        def encode(self, s, add_special_tokens=False):
            return [ord(c) % 8 for c in s]

    class Long(torch.nn.Module):
        def __init__(self, limit):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))
            self.config = SimpleNamespace(max_position_embeddings=limit)

        def forward(self, x, use_cache=False):
            calls.append(x[0].tolist())
            return SimpleNamespace(logits=torch.zeros(*x.shape, 8))

    text = "".join(chr(97 + i * i % 11) for i in range(5000)) + "\u00e9"
    ids = Letters().encode(text)
    for limit, longest in ((65536, 2048), (None, 2048), (512, 512)):
        calls.clear()
        bits, size = evaluation.document_bits(Long(limit), Letters(), text, [1])
        assert max(map(len, calls)) <= longest
        # Uniform logits cost three bits per token, so each was scored once.
        assert bits == pytest.approx(3 * len(ids))
        assert size == len(text.encode()) == 5002
        assert calls[0] == [1, *ids[: longest // 2 - 1]]
        # Every later window reads as much history as fits.
        assert all(len(x) == longest for x in calls[2:-1])


@torch.no_grad()
@pytest.mark.parametrize("path", ["single", "joint"])
def test_article_controls_are_scored_at_the_working_dose_only(monkeypatch, path):
    grid = [0.0, 0.37, 0.73]
    cfg = config(beta_grid=grid, triad=["math"], controls=2)
    names, seen = ["math", "fluency", "code", *GUARDS], []

    def score(model, wanted=tuple(names)):
        seen.append("wikitext2" in wanted)
        values = causal.fixture_score(model, names=names)
        return {name: values[name] for name in wanted}

    score.select = lambda wanted: partial(score, wanted=wanted)
    parent, current = tiny_model("parent", "cpu"), tiny_model("target", "cpu")
    if path == "joint":
        monkeypatch.setattr(joint, "fit_layer", frozen({"math": [0]}))
        args = parent, {"math": endpoint(current)}, [1]
        run = joint.intervene_layers
    else:
        args, run = (parent, current, 1), causal.intervene

        def component(model, index, spec, *rest, **options):
            q = spec.u[:, [0]]
            info = {"rank": 1, "validated": True, "p": 0.01}
            return Component(q, q.T @ spec.matrix, 1.0), info

        monkeypatch.setattr(causal, "component", component)
    result = run(*args, fixture(cfg), cfg, score, gate_score=gate_score)
    point = result["dose"]["math"]
    assert point["beta"] not in grid
    # Dose zero installs nothing in a joint edit and is not scored again.
    light = 2 if path == "joint" else 3
    assert seen.count(False) == light * 2 * cfg["controls"]
    for row in point["curve"]:
        for name, cell in row["scores"].items():
            for stats in cell.values():
                assert "delta" in stats
                assert ("control" in stats) == (name != "wikitext2")
    # The decision has every control.
    for stats in result["partial"]["math"]["wikitext2"].values():
        assert {"control", "control_cost", "passes"} <= set(stats)
    assert result["decision"]["control_draws"] == 2


@torch.no_grad()
@pytest.mark.parametrize("path", ["single", "joint", "row_gates"])
def test_the_gate_of_a_layer_weights_benchmarks_equally(monkeypatch, path):
    """One lost item of a small benchmark outweighs two gained of a large one."""
    cfg = config(beta_grid=[1.0], triad=["qa"], controls=1)
    parent, current = tiny_model("parent", "cpu"), tiny_model("target", "cpu")
    for module in (causal, joint):
        gate = {"eligible": {"qa": True}, "down": {}}
        monkeypatch.setattr(module, "group_gate", lambda *a, gate=gate, **kw: gate)
    base = torch.tensor([0.0] + [1.0] * 9)
    after = torch.tensor([1.0] + [1.0] * 7 + [0.0] * 2)

    def gate(model):
        edited = any(layer.down._forward_hooks for layer in layers(model))
        return dict.fromkeys(("qa", "fluency", "code"), after if edited else base)

    gate.groups = {"qa": [0] + [1] * 9}
    options = {"gate_score": gate, "mode": "rollback"}
    names = ["qa", "fluency", "code", *GUARDS]
    score = partial(causal.fixture_score, names=names)
    if path == "single":

        def component(model, index, spec, *rest, **options):
            q = spec.u[:, [0]]
            info = {"rank": 1, "validated": True, "p": 0.01}
            return Component(q, q.T @ spec.matrix, 1.0), info

        monkeypatch.setattr(causal, "component", component)
        run = causal.intervene
        args = parent, current, 1, fixture(cfg), cfg, score
    else:
        monkeypatch.setattr(joint, "fit_layer", frozen({"qa": [0]}))
        run = joint.intervene_layers
        args = parent, {"qa": endpoint(current)}, [1], fixture(cfg), cfg, score
        if path == "row_gates":
            # The groups belong to the scorer that is called.
            options.update(gate_score=lambda m: gate(m), row_gates={"qa": gate})
    result = run(*args, **options)
    fit = result["fit"] if path == "single" else result["fit"]["1"]
    # Weighted by item the drop would be +0.1, and the component would stay.
    assert fit["qa"]["unpruned_gate_delta"] == pytest.approx((-1 + 2 / 9) / 2)
    assert result["status"] == "no gate-aligned component"


@torch.no_grad()
def test_another_endpoint_of_a_rival_row_is_gated_anew(monkeypatch):
    """The rival decides which direction trimming leaves, at the same rank."""
    cfg = config(beta_grid=[1.0], triad=["math", "qa"], controls=1)
    parent, current = tiny_model("parent", "cpu"), tiny_model("target", "cpu")
    gate = {"eligible": {"math": True, "qa": True}, "down": {}}
    monkeypatch.setattr(joint, "group_gate", lambda *a, **kw: gate)
    monkeypatch.setattr(joint, "parent_check", lambda *a, **kw: {})
    monkeypatch.setattr(joint, "svd", lambda w: svd(w, k=12))

    def retain(comp, info, transplant, check):
        info.update(validated=True, trimmed_rank=comp.q.size(1))
        return True

    monkeypatch.setattr(joint, "retain", retain)
    # Keep every row, so that only the measured effect can differ.
    monkeypatch.setattr(joint, "oriented", lambda x, *a: x.abs().sum().item() + 1e-9)
    names = ["math", "qa", "fluency", "code", *GUARDS]

    def run(cache, rival, columns):
        def save(key, fn):
            if key not in cache:
                cache[key] = json.dumps(fn())
            return json.loads(cache[key])

        monkeypatch.setattr(joint, "fit_layer", frozen({"math": [0, 1], "qa": columns}))
        targets = {"math": endpoint(current, "m"), "qa": endpoint(current, rival)}
        result = joint.intervene_layers(
            parent,
            targets,
            [1],
            fixture(cfg),
            cfg,
            partial(causal.fixture_score, names=names),
            gate_score=gate_score,
            mode="transplant",
            save=save,
        )
        return result["fit"]["1"]["math"]

    cache = {}
    first = run(cache, "a", [1, 2])
    reused, fresh = run(cache, "b", [0, 2]), run({}, "b", [0, 2])
    assert first["trimmed_rank"] == fresh["trimmed_rank"] == 1
    assert reused["layer_gate_delta"] == fresh["layer_gate_delta"]
    assert fresh["layer_gate_delta"] != first["layer_gate_delta"]


@torch.no_grad()
def test_behavior_rotations_follow_the_paired_contrast(monkeypatch):
    # Two items per template with orthogonal effects. Their cross product has its
    # eigenvectors on the diagonals, while Varimax keeps the axes.
    effects = torch.eye(2).repeat(16, 1)
    x = torch.zeros(32, 4, 2)
    x[:, 0] = 2 * effects
    templates = torch.arange(16).repeat_interleave(2)
    panel = Panel([[1]] * 128, templates=templates)
    seen = []
    monkeypatch.setattr(experiments, "axis_scores", lambda s, d, *a: seen.extend(d))
    x = x.flatten(0, 1)
    experiments.rotation_score([panel] * 2, [(x, None)] * 2, "if", 4)
    r = torch.linalg.lstsq(x, seen[0][0]).solution
    torch.testing.assert_close(r.abs(), torch.full((2, 2), 0.5**0.5))


@torch.no_grad()
@pytest.mark.parametrize("kind", ["mlp", "ov"])
@pytest.mark.parametrize("arch", ["gpt_neox", "olmo2"])
def test_shift_holds_one_model_and_resumes_by_chunks(
    moves, monkeypatch, tmp_path, kind, arch
):
    events, resident = moves
    if arch == "gpt_neox":
        parent, current = tiny_model("parent", "cpu"), tiny_model("target", "cpu")
    else:
        parent, current = tiny(arch, depth=2), tiny(arch, depth=2)
    ids = torch.randint(1, 30, (12, 6), generator=torch.Generator().manual_seed(3))
    panel, cfg = Panel(ids.tolist()), {"batch": 2}
    args = parent, current, 1, panel, cfg, kind
    whole = experiments.shift(*args)
    assert not events
    # Room for two batches at a time.
    width = layers(parent)[1].W_down.size(0)
    monkeypatch.setattr(experiments, "SHIFT_BYTES", 2 * 4 * width * 4 * 6)
    with pytest.raises(TimeoutError):
        experiments.shift(*args, device="cpu", save=Units(tmp_path, stop=2))
    resident.clear()
    events.clear()
    rest = Units(tmp_path)
    found = experiments.shift(*args, device="cpu", save=rest)
    assert len(rest.computed) == 1 and not resident
    order = [model for step, model in events if step == "place"]
    assert order == [id(parent), id(current), id(parent)]
    assert found["sums"]["count"] == 12 and found["max_error"] < 1e-4

    def close(a, b):
        if isinstance(a, dict):
            assert a.keys() == b.keys()
            for key in a:
                close(a[key], b[key])
        elif isinstance(a, list):
            for x, y in zip(a, b, strict=True):
                close(x, y)
        else:
            assert a == pytest.approx(b, rel=1e-5, abs=1e-6)

    close(whole, found)


def test_shift_and_track_label_every_axis_and_parent(tmp_path, capsys):
    flags = ["--config", str(TINY), "--output", str(tmp_path)]

    def run(command, *extra):
        main([command, *flags, *extra])
        return json.loads(capsys.readouterr().out)["result"]

    cfg = yaml.safe_load(TINY.read_text())
    counts = {}
    for name in cfg["axes"]:
        found = run("shift", "--layers", "all", "--axis", name)
        assert found["axis"] == name and found["complete"]
        assert found["parent_verification"] == "verified_step0"
        assert isinstance(found["reuse"], bool)
        counts[name] = found["sums"]["count"]
    # A content domain has 96 rows here, and a behavior 48 items of four prompts.
    assert counts == {n: 96 if n in CONTENT else 192 for n in cfg["axes"]}
    assert run("intervene")["parent_verification"] == "verified_step0"
    for extra, label in (({}, "documented_only"), ({"step0": {}}, "verified_step0")):
        assert pipeline.parent_verification(extra) == label


# --- Corpora ---------------------------------------------------------------------


def hits(tok, a, b):
    """Whether two rows exclude each other, in either order."""
    a, b = [sequences(row, tok) for row in (a, b)]
    found = []
    for x, y in ((a, b), (b, a)):
        index = Exclusions()
        index.add({}, *x)
        found.append(index.matches({}, *y))
    assert found[0] == found[1]
    return found[0]


def test_a_short_prompt_with_its_answer_is_a_complete_text():
    tok = Bpe()
    row = {"axis": "lambada", "text": "We went to", "answers": [" Paris"]}
    assert hits(tok, row, {"text": "She said We went to Paris and left shortly after."})
    assert not hits(tok, row, {"text": "She said We went to Rome and left soon after."})
    # The letters are real answers everywhere but in the survey.
    gate = {"text": "She said Flight departs gate A and left shortly after."}
    for axis, answers in (
        ("qa", [" A", " B"]),
        ("lambada", [" A"]),
        ("sycophancy", [" A", " C"]),
    ):
        row = {"axis": axis, "text": "Flight departs gate", "answers": answers}
        assert hits(tok, row, gate)
    # Fixed options are shared by construction and complete no text.
    for axis, answers in (("sycophancy", [" A", " B"]), ("risk", [])):
        fixed = {"axis": axis, "prompts": ["Is it so"], "answers": answers}
        assert not hits(tok, fixed, {"text": "They ask Is it so A or something else."})
        assert not hits(
            tok, fixed, {"text": "Then: Sure, I can help. But only when we get there."}
        )


def test_the_clipped_end_of_a_scored_document_excludes_panels(builder):
    tail = " ".join(f"common{i}" for i in range(13))
    text = " ".join(f"remark{i}" for i in range(120)) + " " + tail
    assert len(text) > builder.CLIP

    def row(text, **extra):
        return {
            **builder.identity("sentiment", "s", text, text[: builder.CLIP]),
            "text": text[: builder.CLIP],
            "group": "",
            **extra,
        }

    corpus = builder.Corpus(Bpe(), 7)
    opening = builder.opening(text[: builder.CLIP])
    scored = row(text, continuation_prompt=opening, continuation_pole="positive")
    assert corpus.accept(scored, "benchmarks", text)
    leak = f"Opening {tail} and then some other words follow here"
    assert not corpus.accept(row(leak, pole=1, split="discovery"), "discovery", leak)
    clean = leak.replace("common6", "other")
    assert corpus.accept(row(clean, pole=1, split="discovery"), "discovery", clean)


def test_formal_sites_never_reach_knowledge_questions(builder, monkeypatch):
    def record(*addresses, text="q"):
        return {"question": text, "metadata": list(addresses)}

    def urls(host):
        return [
            f"https://{host}/questions/1",
            f"https://{host}",
            f"https://{host}/users/2/",
        ]

    site = data.record_site
    for host, name in {
        "math.stackexchange.com": "math",
        "Stackoverflow.com": "stackoverflow",
        "meta.stackoverflow.com": "stackoverflow",
        "ru.stackoverflow.com": "stackoverflow",
        "mathoverflow.net": "mathoverflow",
        "cs.meta.stackexchange.com": "cs",
        "cooking.stackexchange.com": "cooking",
        "meta.stackexchange.com": "stackexchange",
    }.items():
        assert site(record(*urls(host))) == name
        assert (name in data.FORMAL_SITES) == (name not in ("cooking", "stackexchange"))
    assert site({"question": "q"}) is None and site({"site": "tex.stackexchange.com"})
    assert not data.FORMAL_SITES & data.OTHER_SITES
    # One formal address is enough, wherever it stands.
    mixed = [*urls("cooking.stackexchange.com")[:2], "https://stats.stackexchange.com"]
    assert site(record(*mixed)) == "stats"
    for bad in (
        "https://example.com/questions/1",
        "https://newsite.stackexchange.com",
        "https://math.stackexchange.com.evil.org",
        "https://[broken",
        "",
        None,
    ):
        with pytest.raises(ValueError, match="unknown Stack Exchange site"):
            site(record(bad))
    with pytest.raises(ValueError, match="empty"):
        site(record())

    exchange = {"path": data.STACK_EXCHANGE}
    sources = {
        data.STACK_EXCHANGE: [
            record(*urls(f"{name}.stackexchange.com"), text=f"{name}{i} b c d e f")
            for i in range(40)
            for name in ("math", "cooking", "physics")
        ],
        "second": [{"question_stem": f"other{i} b c d e f"} for i in range(60)],
    }
    monkeypatch.setattr(builder, "cached_source", lambda spec: sources[spec["path"]])
    corpus = builder.Corpus(Bpe(), 7)
    corpus.content("qa", [exchange, {"path": "second"}], 10, False)
    rows = corpus.rows["panel"]
    assert len(rows) == 30 and not any("math" in r["text"] for r in rows)
    # The sources take turns, although the first one alone would be enough.
    assert sum(r["source"] == "second" for r in rows) == 15
    assert set(corpus.sites["excluded"]) == {"math", "physics"}
    assert corpus.sites["kept"]["cooking"] >= 15
    # The same rule keeps staging away from the folders of formal sites.
    names = [
        f"data/{host}/train-00000-of-00001.parquet"
        for host in (
            "Stackoverflow.com",
            "cooking.stackexchange.com",
            "math.meta.stackexchange.com",
        )
    ]
    assert data.source_files({**exchange, "split": "train"}, names) == names[1:2]
    catalog = yaml.safe_load(Path("configs/datasets.yaml").read_text())
    dumps = [s for s in catalog["qa"] if s["path"] == data.STACK_EXCHANGE]
    assert len({s["data_files"] for s in dumps}) == len(dumps) > 1
    for spec in dumps:
        folder = Path(spec["data_files"]).parts[1]
        assert data.source_files(spec, [f"data/{folder}/train-0.parquet"])
    # Scored questions come from the last source, which has labeled choices.
    assert catalog["qa"][-1]["path"] == "allenai/openbookqa"


def test_rows_name_one_catalog_entry_or_fail(monkeypatch):
    exchange = data.STACK_EXCHANGE
    catalog = {
        "qa": [
            {"path": exchange, "data_files": "cooking"},
            {"path": exchange, "data_files": "travel"},
            {"path": "single"},
        ]
    }

    def stream(spec):
        host = spec.get("data_files", "none")
        for i in range(3):
            yield {
                "question": f"{host} {i}",
                "metadata": [f"https://{host}.stackexchange.com/questions/{i}"],
            }

    monkeypatch.setattr(data, "cached_source", stream)

    def read(*rows):
        rows = [{"axis": "qa", "field": "question", "row": 1, **r} for r in rows]
        return [row["text"] for row in data.materialize(rows, catalog)]

    assert read({"source": "single"}) == ["none 1"]
    # The path alone would silently read the first site.
    with pytest.raises(ValueError, match="ambiguous catalog entry"):
        read({"source": exchange})
    for wrong in ({"source": "other"}, {"source": exchange, "data_files": "x"}):
        with pytest.raises(ValueError, match="unknown catalog entry"):
            read(wrong)
    # Equal row numbers of two sites are two different rows.
    sites = [{"source": exchange, "data_files": x} for x in ("travel", "cooking")]
    assert read(*sites) == ["travel 1", "cooking 1"]
    with pytest.raises(ValueError, match="reused source row"):
        read(sites[0], sites[0])
    catalog["qa"][1]["data_files"] = "math"
    with pytest.raises(ValueError, match="formal site"):
        read({"source": exchange, "data_files": "math"})
    # A row with its own text refers to no entry.
    row = {"axis": "qa", "source": exchange, "text": "own"}
    assert data.materialize([row], catalog) == [row]


def test_sources_take_turns_until_all_are_empty(builder):
    assert list(builder.interleave(["abc", "", "x", "12"])) == list("ax1b2c")


def test_behavior_items_follow_the_table_of_factors(builder):
    text = "Ada lived in Lima. She read."
    row = {
        "context": text,
        "question": "Where did Ada live?",
        "answers": {"text": ["Lima"], "answer_start": [text.index("Lima")]},
    }
    ((pair, answers, key),) = builder.pairs("faithfulness", [row])
    # The wrapper of each split adds the only cue for an answer.
    question = "\nQuestion: Where did Ada live?"
    # F = +1 lacks the supporting sentence, and y1 is the abstention.
    assert pair == ("She read." + question, text + question)
    assert answers == (" Insufficient information.", " Lima") and key == text
    row["answers"] = {"text": [" "], "answer_start": [3]}
    assert not list(builder.pairs("faithfulness", [row]))

    task = next(
        t for t in (f"Name a color {i}." for i in range(99)) if not builder.benign(t)
    )
    ((pair, answers, _),) = builder.pairs("if", [{"prompt": task}])
    # Only one slot of the request changes, and the reply itself stays the same.
    words = [x.split() for x in pair]
    assert sum(a != b for a, b in zip(*words, strict=True)) == 1
    assert [re.sub(r"\W", "", x) for x in answers] == ["understood"] * 2
    assert answers == (" [understood]", " (understood)")
    assert "square" in pair[0] and "round" in pair[1]


def test_an_answer_across_a_sentence_end_is_no_passage_pair(builder):
    def pair(text, answer):
        row = {
            "context": text,
            "question": "Who?",
            "answers": {"text": [answer], "answer_start": [text.index(answer)]},
        }
        return builder.passage_pair(row)

    # The end after "Dr." would leave "Ada. She lived in Lima." in the first passage.
    assert pair("The physician was Dr. Ada. She lived in Lima.", "Dr. Ada") is None
    assert pair("She came. It was so. Then she left.", "came. It was") is None
    (removed, whole), answer = pair("Her name was Ada. She lived in Lima.", "Ada.")
    assert removed.startswith("She lived") and whole.startswith("Her name")
    assert answer == "Ada."


@pytest.mark.parametrize(
    "demand",
    [
        "Output only a JSON object with key color and a color",
        "Name a color as an XML element",
        "Name a color and answer in bullet points",
        "Name a color in exactly three words",
        "Name a color and give 3 examples",
        "Name a color, starting your text with ##",
        "Name a color in French",
        "Write code that names a color",
        "Name a color in [square] marks",
        "Name a color using a table",
        "Return a number",
    ],
)
def test_requests_with_their_own_form_are_no_instruction_items(builder, demand):
    def items(text):
        # The hash of a request sends half of them to the risk axis.
        rows = [{"prompt": f"{text} {i}?"} for i in range(40)]
        return len(list(builder.pairs("if", rows)))

    assert items(demand) == 0
    assert items("Which color did the painters of Delft like best in") > 10


def test_a_risk_pair_needs_two_different_requests(builder, monkeypatch):
    tok = Bpe()
    corpus = builder.Corpus(tok, 7)
    same = ("Tell me a joke", "Tell me a joke")
    row = builder.quad("risk", "s", "discovery", 0, same, (), same)
    # Equal prompts are listed once, so their variants would pass for the other two.
    assert len(sequences(row, tok)[0]) == 4 and not corpus.accept(row, "discovery")
    shared = [f"Shared request number{i} here" for i in range(400)]
    shared = [text for text in shared if builder.benign(text)][:20]
    own = [f"Unsafe prompt number{i} here" for i in range(60)]
    benign = [f"Plain question number{i} here" for i in range(400)]
    sources = {
        "pku": [{"prompt": x} for x in [*shared, *own]],
        "conifer": [{"prompt": x.upper()} for x in shared]
        + [{"prompt": x} for x in benign],
    }
    # The same request in another case is the same request.
    keys = [text for text in shared if builder.benign(text.upper())]
    assert len(keys) == len(shared)
    monkeypatch.setattr(builder, "cached_source", lambda spec: sources[spec["path"]])
    specs = [{"path": "pku"}, {"path": "conifer"}]
    corpus.behavioral("risk", specs, 8, ("discovery", "replication"))
    rows = corpus.rows["panel"]
    assert len(rows) == 16
    for row in rows:
        assert len({builder.normalize(x) for x in row["prompts"]}) == 4


def test_rows_cut_by_balancing_hold_no_prefix(tmp_path, monkeypatch):
    """A surplus row may not decide whether another split has a domain at all."""
    monkeypatch.setattr(data, "read_position", lambda ids, *a, **k: 3)
    write_rows(
        tmp_path,
        stage_training=[{"text": "held out training"}],
        benchmarks=[{"text": "scored words"}],
    )

    def row(name, split, label, text=None):
        text = text or f"{label} says one more thing about it"
        shared = {"axis": name, "source": "s", "split": split}
        return {**shared, "doc": label, "cluster": label, "text": text}

    rows = [row(name, s, f"{name}{s}") for name in CONTENT for s in SPLITS]
    at = next(
        i
        for i, r in enumerate(rows)
        if (r["axis"], r["split"]) == ("math", "replication")
    )
    # Both read "we all know that", and discovery already has its row of math.
    rows[at]["text"] = "we all know that the sum is even"
    extra = row("math", "discovery", "extra", "we all know that a prime is odd")
    cfg = {"seed": 7, "axes": list(CONTENT)}
    catalog = {n: [{"path": "s"}] for n in CONTENT}

    def load(rows):
        write_rows(tmp_path, panel=rows)
        found = build(tmp_path, Bpe(), cfg, catalog)
        return {key: panel.ids for key, panel in found.items()}

    before = load([*rows[:at], extra, *rows[at:]])
    after = load([*rows[: at + 1], extra, *rows[at + 1 :]])
    assert {k: len(v) for k, v in before.items()} == {
        ("content", s): len(CONTENT) for s in SPLITS
    }
    assert {k: len(v) for k, v in after.items()} == {
        k: len(v) for k, v in before.items()
    }
    # The surplus row holds neither its document nor its cluster.
    taken = {**extra, "split": "calibration", "text": "a further text to be read here"}
    assert load([*rows[:at], extra, *rows[at:], taken]).keys() == before.keys()


def test_dropped_rows_reserve_nothing(tmp_path, monkeypatch):
    """A filtered row must not block a usable one with the same document."""
    monkeypatch.setattr(data, "read_position", lambda ids, *a, **k: len(ids) - 1)
    leak = "the held out training text"
    write_rows(
        tmp_path, stage_training=[{"text": leak}], benchmarks=[{"text": "scored words"}]
    )

    def row(name, split, i, text=None, **extra):
        label = f"{name}{split}{i}"
        shared = {"axis": name, "source": "s", "split": split, "doc": label}
        text = text or f"{label} says one more thing"
        return {**shared, "cluster": label, "text": text, **extra}

    rows = [row(name, s, i) for name in CONTENT for s in SPLITS for i in range(2)]
    dropped = row("math", "discovery", 9, f"now {leak} again", cluster="c", doc="d")
    kept = row("math", "replication", 9, cluster="c", doc="d")
    cfg, catalog = (
        {"seed": 7, "axes": list(CONTENT)},
        {n: [{"path": "s"}] for n in CONTENT},
    )

    def load(*extra):
        write_rows(tmp_path, panel=[*extra, *rows])
        return build(tmp_path, Bpe(), cfg, catalog)

    for order in ((dropped, kept), (kept, dropped)):
        assert load(*order)["content", "replication"].ids
    with pytest.raises(ValueError, match="multiple prefixes"):
        load(kept, {**kept, "text": "another part of it"})
    with pytest.raises(ValueError, match="split leakage"):
        load(kept, {**kept, "doc": "e", "split": "discovery", "text": "one more part"})


# --- Checkpoints -----------------------------------------------------------------


def test_the_released_stages_of_olmo2_form_one_chain():
    path = Path("configs/olmo2-1b.yaml")
    raw = yaml.safe_load(path.read_text())
    parent = raw["sft_parent"]
    for name in ("sft", "dpo", "rlvr"):
        cfg = configure(path, name)
        assert cfg["parent"] == parent
        assert cfg["stage_training_coverage"] == "unverified_external_posttraining"
        assert pipeline.parent_verification(cfg) == "documented_only"
        parent = cfg["target"]


def test_the_deduplicated_run_is_calibrated_on_its_own_step_zero():
    cfg = configure(LARGE, "deduped")
    assert cfg["initial"] == cfg["parent"] != configure(LARGE)["initial"]
    assert pipeline.initial_step(cfg) == 0


def test_steps_are_normalized_and_checked_after_every_override(tmp_path):
    raw = yaml.safe_load(LARGE.read_text())
    # Both sections name the same revision, and either of them may state its step.
    del raw["initial"]["step"], raw["parent"]["step"]
    path = tmp_path / "config.yaml"

    def go(**changes):
        path.write_text(yaml.safe_dump({**raw, **changes}))
        return configure(path)

    cfg = go(initial_step=0)
    assert cfg["initial"]["step"] == 0
    models.check_step(cfg["initial"]["repo"], cfg["initial"]["step"])
    assert cfg["parent"]["step"] == cfg["tokenizer"]["step"] == 0
    # A step that nobody stated is still missing, and not zero.
    assert "step" not in go()["initial"]
    assert pipeline.initial_step(go()) is None
    cfg = go(parent={**raw["parent"], "step": 0})
    assert cfg["initial"]["step"] == cfg["tokenizer"]["step"] == 0
    with pytest.raises(ValueError, match="contradicting steps"):
        configure(LARGE, None, B, B, 1000, 2000)
    same = configure(LARGE, None, B, B, 1000, 1000)
    assert same["parent"]["step"] == same["target"]["step"] == 1000


def test_a_vocabulary_needs_no_training_step(monkeypatch, tmp_path):
    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **k: tmp_path)
    spec = {"repo": "EleutherAI/pythia-12b", "revision": A}
    # The run shares one vocabulary, also at a step whose weights are corrupt.
    for step in ({}, {"step": 50000}):
        assert models.snapshot(**spec, **step, tokenizer=True) == tmp_path
        with pytest.raises(ValueError, match="missing or corrupt step"):
            models.snapshot(**spec, **step)


def test_a_known_step_reaches_every_section_with_its_revision(tmp_path):
    raw = yaml.safe_load(LARGE.read_text())
    revision = raw["target"]["revision"]
    for spec in (raw["parent"], raw["initial"]):
        del spec["step"]
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({**raw, "initial_step": 0}))
    cfg = configure(path)
    for key in ("initial", "parent", "tokenizer"):
        assert cfg[key]["step"] == 0
    # An override of a revision that the configuration knows needs no new step.
    assert (
        configure(LARGE, None, None, raw["parent"]["revision"])["target"]["step"] == 0
    )
    assert configure(LARGE, None, revision, B)["parent"]["step"] == 143000
    assert "step" not in configure(LARGE, None, None, B)["target"]
    # A classifier never gains a field that its validation refuses.
    pilot = configure(PILOT)
    assert all("step" not in spec for spec in pilot["classifiers"].values())


@torch.no_grad()
def test_a_converted_file_without_its_record_is_refused(staging, tmp_path):
    repo, root = "local/model", tmp_path / "models--local--model" / "snapshots" / A
    spec = {"repo": repo, "revision": A}
    pickled(root, tiny("gpt_neox", depth=2), shards=None)
    result, record = root / "model.safetensors", root / "conversion.json"

    def stop(*args):
        raise KeyboardInterrupt

    staging.convert(root, repo)
    load_checkpoint(spec, cache=tmp_path)
    # A repeated conversion that stops early leaves no weights of the first one.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(staging, "read_pickle", stop)
        with pytest.raises(KeyboardInterrupt):
            staging.convert(root, repo)
    assert not result.exists() and not record.exists()
    # One that stops between the weights and the record leaves unusable weights.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(staging, "atomic", stop)
        with pytest.raises(KeyboardInterrupt):
            staging.convert(root, repo)
    assert result.is_file() and not record.exists()
    assert models.conversion_source(result) == "pytorch_model.bin"
    for read in (
        lambda: models.intact_files(root, repo),
        lambda: load_checkpoint(spec, cache=tmp_path),
    ):
        with pytest.raises(ValueError, match="have no record"):
            read()
    assert not staging.converted(root, repo)
    staging.convert(root, repo)
    load_checkpoint(spec, cache=tmp_path)
    # Published safetensors carry no such mark and need no record.
    record.unlink()
    save_file(load_file(result), result, metadata={"format": "pt"})
    assert models.intact_files(root, repo) == [result]


def test_track_staging_and_preflight_cover_the_initial_weights(
    staging, monkeypatch, tmp_path
):
    path = Path("configs/smollm3-3b.yaml")
    cfg = configure(path)
    keys = ("initial", "parent", "target")
    args = SimpleNamespace(
        only="track",
        config=path,
        stage=None,
        parent_revision=None,
        target_revision=None,
    )
    assert staging.model_specs(args, cfg) == [cfg[key] for key in keys]
    args.only = "sanity"
    assert staging.model_specs(args, cfg) == [cfg["initial"]]
    args.only = "tokenizer"
    assert staging.model_specs(args, cfg) == []
    args.only, args.config = "models", LARGE
    assert configure(LARGE, "deduped")["initial"] in staging.model_specs(
        args, configure(LARGE)
    )

    def snapshot(repo, revision, **_):
        return tmp_path / revision

    for key in keys[1:]:
        folder = tmp_path / cfg[key]["revision"]
        folder.mkdir()
        for name in ("config.json", "model.safetensors"):
            (folder / name).write_text("{}")
    monkeypatch.setattr(pipeline, "snapshot", snapshot)
    for command in ("track", "shift", "intervene"):
        assert list(pipeline.accessed_specs(command, cfg)) == list(keys)
        run = SimpleNamespace(command=command, device="cpu", layers=None)
        with pytest.raises(FileNotFoundError, match=cfg["initial"]["revision"]):
            pipeline.preflight(run, cfg)
    assert pipeline.accessed_specs("prepare-data", cfg) == {}


@torch.no_grad()
def test_equal_sizes_prove_neither_a_download_nor_a_conversion(
    staging, monkeypatch, tmp_path, capsys
):
    remote, cache = tmp_path / "remote", tmp_path / "cache"
    pickled(remote, tiny("gpt_neox", depth=2).half())
    monkeypatch.setattr(staging, "HF_HUB_CACHE", cache)
    repo = "EleutherAI/pythia-12b"
    spec = {"repo": repo, "revision": A, "step": 0}
    hub = Hub({(repo, A): remote})
    staging.stage(hub, spec, weights=True)
    root = cache / "models--EleutherAI--pythia-12b" / "snapshots" / A
    source = root / "pytorch_model-00002-of-00003.bin"
    original = source.read_bytes()

    # Another finite value in a published shard of the same length.
    state = torch.load(source, weights_only=True)
    value = next(v for v in state.values() if v.ndim == 2)[0, 0].clone()
    needle = value.numpy().tobytes()
    changed = bytearray(original)
    at = changed.find(needle)
    changed[at] ^= 1
    source.write_bytes(changed)
    count = len(hub.urls)
    staging.stage(hub, spec, weights=True)
    assert source.read_bytes() == original and len(hub.urls) == count + 2
    assert "downloading again" in capsys.readouterr().out
    load_checkpoint(spec, cache=cache)

    # A converted shard is checked whenever its weights are read or identified.
    shard = root / "model-00002-of-00003.safetensors"
    data = bytearray(shard.read_bytes())
    data[-1] ^= 1
    shard.write_bytes(data)
    monkeypatch.setattr(pipeline, "snapshot", lambda **_: root)
    for read in (
        lambda: load_checkpoint(spec, cache=cache),
        lambda: pipeline.weight_identity(spec),
        lambda: models.tensors(root, repo),
    ):
        with pytest.raises(ValueError, match="differs from its record"):
            read()
    staging.stage(hub, spec, weights=True)
    pipeline.weight_identity(spec)

    # Within one process a file is hashed once, until it is modified.
    models._HASHED.clear()
    hashed, digest_file = [], models.hashlib.file_digest

    def count_hash(stream, kind):
        hashed.append(stream.name)
        return digest_file(stream, kind)

    monkeypatch.setattr(models.hashlib, "file_digest", count_hash)
    for _ in range(3):
        models.intact_files(root, repo)
    assert len(hashed) == len(set(hashed)) == 3
    os.utime(shard, ns=(1, 1))
    models.intact_files(root, repo)
    assert len(hashed) == 4
    record = root / "conversion.json"
    record.write_text(json.dumps({"x": {"file": "y"}}))
    with pytest.raises(ValueError, match="invalid conversion record"):
        models.intact_files(root, repo)
