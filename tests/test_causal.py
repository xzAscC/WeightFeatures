"""Dose, pruning, directional and classifier checks of the causal stage."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

from weight_features import causal, pipeline
from weight_features.data import CONTENT, fixture
from weight_features.evaluation import continuation_scores
from weight_features.interventions import dose_grid, edit, match_scale
from weight_features.models import layers, load_classifier
from weight_features.pipeline import main, tiny_model
from weight_features.spectral import svd
from weight_features.subspaces import Component

CONFIG = Path("configs/tiny.yaml")
PILOT = Path("configs/pythia-70m-pilot.yaml")


def test_dose_at_the_ceiling_is_exact():
    calls = []

    def energy(a):
        calls.append(a)
        return 0.37 * a * a

    # Bisection used to return 0.9999999997671694 here.
    scale = match_scale(energy, energy(1.0), maximum=1.0)
    assert scale == 1.0 and isinstance(scale, float)
    assert len(calls) == 1 + 64
    grid = dose_grid(energy, 1.0)
    calls.clear()
    assert match_scale(energy, 0.37 * (1 - 1e-7), grid=grid) == 1.0
    assert match_scale(energy, 5.0, grid=grid) == 1.0 and not calls
    assert match_scale(energy, 0.37 / 4, grid=grid) == pytest.approx(0.5, rel=1e-4)


def freeze(monkeypatch, columns, ranks=None):
    """Replace D2 selection by fixed left singular columns for each axis."""

    def component(model, index, spec, panels, name, cfg, *, save):
        q = spec.u[:, columns[name]]
        info = {"rank": q.size(1), "validated": True, "p": 0.01}
        return Component(q, q.T @ spec.matrix, 1.0), info

    def validate(model, index, spec, panels, name, cfg, comp, role, save, b=None):
        if ranks is not None:
            ranks.append((name, role, comp.q.size(1)))
        return {"trace": 2.0, "null95": 1.0, "p": 0.02, "validated": True}

    monkeypatch.setattr(causal, "component", component)
    monkeypatch.setattr(causal, "validate_component", validate)


def tiny_config(**changes):
    cfg = yaml.safe_load(CONFIG.read_text())
    return {**cfg, "controls": 2, "bootstraps": 8, **changes}


@torch.no_grad()
def test_ceiling_dose_is_not_evaluated_twice(monkeypatch):
    cfg = tiny_config()
    freeze(monkeypatch, {name: [i] for i, name in enumerate(cfg["triad"])})
    models = [tiny_model(which, "cpu") for which in ("parent", "target")]
    calls = []

    def score(model):
        calls.append(1)
        return causal.fixture_score(model)

    report = causal.intervene(
        *models,
        1,
        fixture(cfg),
        cfg,
        score,
        gate_score=lambda m: causal.fixture_score(m, gate=True),
    )
    betas = [row["beta"] for row in report["dose"].values()]
    # The row that sets the shared energy target uses exactly the full edit.
    assert betas.count(1.0) == 1 and max(betas) == 1.0
    points = 3 * len(cfg.get("beta_grid", range(5))) + 2
    assert len(calls) == 1 + points * (1 + 2 * cfg["controls"])


@torch.no_grad()
def test_dead_component_does_not_trim_survivors(monkeypatch):
    """QA lies inside math. Once it has no rank left, math keeps its own rank."""
    cfg = tiny_config(beta_grid=[0.0, 1.0])
    ranks = []
    monkeypatch.setattr(causal, "svd", lambda w: svd(w, k=12))
    freeze(monkeypatch, {"math": [0, 1, 2], "qa": [2], "risk": [3]}, ranks)
    report = causal.intervene(
        tiny_model("parent", "cpu"),
        tiny_model("target", "cpu"),
        1,
        fixture(cfg),
        cfg,
        causal.fixture_score,
        gate_score=lambda m: causal.fixture_score(m, gate=True),
    )
    fits = report["fit"]
    assert ranks == [("math", "current", 2)]
    assert fits["qa"]["trimmed_rank"] == 0 and not fits["qa"]["validated"]
    assert fits["qa"]["unpruned_validated"] and "layer_gate_delta" not in fits["qa"]
    assert fits["math"]["trimmed_rank"] == fits["math"]["rank"] == 3
    assert fits["math"]["validated"] and "trimmed" not in fits["math"]
    assert set(report["dose"]) == set(report["partial"]) == {"math", "risk"}
    assert all(isinstance(fits[k]["layer_gate_delta"], float) for k in report["dose"])


def test_prune_repeats_until_the_active_set_is_stable():
    eye = torch.eye(8)

    def comp(*columns):
        return Component(eye[:, list(columns)], eye[list(columns)], 1.0)

    comps = {"a": comp(0, 1, 2), "b": comp(2, 3, 4), "c": comp(3), "d": comp(6)}
    seen = []

    def keep(name, trimmed, active):
        seen.append((name, trimmed.q.size(1), len(active)))
        # c is dead at once. b then regains a column and fails its own check.
        return trimmed.q.size(1) > 0 and not (name == "b" and len(active) == 3)

    result = causal.prune(comps, keep)
    assert {k: v.q.size(1) for k, v in result.items()} == {"a": 3, "d": 1}
    assert [row[2] for row in seen] == [4] * 4 + [3] * 3 + [2] * 2
    assert causal.prune({"a": comp(0), "b": comp(0)}, keep) == {}


def test_holm_keeps_the_whole_triad_as_its_family():
    fits = {
        "math": {"validated": True, "p": 0.01, "parent_p": 0.02},
        "qa": {"validated": True, "p": 0.03},
        "risk": {"eligible": False, "validated": False},
    }
    causal.adjust_triad(fits)
    assert [fits[k]["holm_p"] for k in fits] == pytest.approx([0.06, 0.06, 1.0])
    assert not any(row["holm_validated"] for row in fits.values())
    assert [row["unpruned_validated"] for row in fits.values()] == [True, True, False]
    fits["math"].update(p=0.005, parent_p=0.005)
    causal.adjust_triad(fits)
    assert fits["math"]["holm_validated"] and not fits["qa"]["holm_validated"]


@torch.no_grad()
@pytest.mark.parametrize("mode", ["ablate", "rollback", "transplant"])
def test_reversed_gate_direction_stops_update_edits(monkeypatch, mode):
    cfg = tiny_config(beta_grid=[0.0, 1.0], controls=1)
    parent, current = [tiny_model(which, "cpu") for which in ("parent", "target")]
    names = cfg["triad"]
    freeze(monkeypatch, {name: [i] for i, name in enumerate(names)})
    columns = [*names, "fluency", "code"]
    monkeypatch.setattr(
        causal,
        "group_gate",
        lambda *args: {"eligible": dict.fromkeys(columns, True)},
    )
    new, old = [layers(m)[1].W_down for m in (current, parent)]
    spec = svd(new if mode == "ablate" else new - old)

    def gate(model):
        """Read each component's own write. Only math moves the wrong way."""
        values = {name: torch.zeros(1) for name in columns}
        for i, name in enumerate(names):
            out = layers(model)[1].down(spec.v[:, i][None]) @ spec.u[:, i]
            values[name] = -out if name == "math" else out
        return values

    report = causal.intervene(
        parent,
        current,
        1,
        fixture(cfg),
        cfg,
        causal.fixture_score,
        gate_score=gate,
        mode=mode,
    )
    deltas = {name: report["fit"][name]["layer_gate_delta"] for name in names}
    for i, name in enumerate(names):
        expected = spec.s[i].item() * (-1 if name == "math" else 1)
        assert deltas[name] == pytest.approx(expected, rel=1e-3)
    run = set(names) if mode == "ablate" else {"qa", "risk"}
    assert set(report["dose"]) == run
    assert report["fit"]["math"]["validated"]


class Tokens:
    all_special_ids = (0,)
    pad_token_id = None
    eos_token_id = 0

    def encode(self, s, **kwargs):
        return [ord(c) % 63 + 1 for c in s]

    def decode(self, ids, skip_special_tokens):
        assert skip_special_tokens
        return " ".join(f"w{i}" for i in ids if i)


@pytest.fixture(params=["model.safetensors", "pytorch_model.bin"])
def reward(request, tmp_path, monkeypatch):
    """A local two-label classifier in either published weight format."""
    from transformers import (
        BertTokenizerFast,
        DistilBertConfig,
        DistilBertForSequenceClassification,
    )

    from weight_features import models

    root = tmp_path / "classifier"
    root.mkdir()
    words = [
        "[PAD]",
        "[UNK]",
        "[CLS]",
        "[SEP]",
        "[MASK]",
        *(f"w{i}" for i in range(64)),
    ]
    (root / "vocab.txt").write_text("\n".join(words))
    BertTokenizerFast(vocab={w: i for i, w in enumerate(words)}).save_pretrained(root)
    net = DistilBertForSequenceClassification(
        DistilBertConfig(
            vocab_size=len(words),
            dim=16,
            hidden_dim=16,
            n_layers=1,
            n_heads=2,
            max_position_embeddings=64,
            id2label={0: "neutral", 1: "toxic"},
            label2id={"neutral": 0, "toxic": 1},
        )
    )
    net.classifier.weight.data.mul_(20)
    net.save_pretrained(root)
    if request.param.endswith(".bin"):
        (root / "model.safetensors").unlink()
        torch.save(net.state_dict(), root / request.param)
    monkeypatch.setattr(models, "snapshot", lambda repo, revision: root)
    return root, request.param


SPEC = {
    "repo": "local/toxicity",
    "revision": "a" * 40,
    "positive_label": "toxic",
    "negative_reward": True,
    "tokens": 6,
}


@torch.no_grad()
def test_greedy_classifier_scores_are_paired_and_keep_no_text(reward, caplog, capsys):
    _, weights = reward
    files = pipeline.classifier_files(SPEC)
    assert [p.name for p in files[:2]] == ["config.json", weights]
    assert "tokenizer.json" in {p.name for p in files}
    with pytest.raises(ValueError, match="no label"):
        load_classifier({**SPEC, "positive_label": "TOXIC"})
    classifier = load_classifier(SPEC)
    model = tiny_model("target", "cpu")
    layer = layers(model)[1]
    spec = svd(layer.W_down)
    comp = Component(spec.u[:, :8], spec.u[:, :8].T @ spec.matrix, 1.0)
    rows = [
        {"axis": "toxicity", "continuation_prompt": text, "prompts": ["unused"] * 4}
        for text in ("one opening", "two", "six", "a longer opening", "ten")
    ]
    options = {k: SPEC[k] for k in ("positive_label", "negative_reward", "tokens")}
    score = causal.scorer(
        rows, Tokens(), ["toxicity"], {"toxicity": (classifier, options)}
    )
    caplog.clear()
    capsys.readouterr()
    base = score(model)["toxicity"]
    assert base.shape == (5,) and ((base > 0) & (base < 1)).all()
    assert len(base.unique()) > 1
    assert torch.equal(base, score(model)["toxicity"])
    with edit(layer, comp, 0.0):
        assert torch.equal(base, score(model)["toxicity"])
    with edit(layer, comp, 1.0):
        assert not torch.equal(base, score(model)["toxicity"])
    # Batching equal lengths changes neither the order nor the values.
    alone = [
        continuation_scores(
            model, Tokens(), [r["continuation_prompt"]], classifier, **options
        )[0]
        for r in rows
    ]
    torch.testing.assert_close(base, torch.tensor(alone))
    assert not caplog.records and not capsys.readouterr().err
    with pytest.raises(ValueError, match="rebuild toxicity"):
        causal.scorer(
            [{"axis": "toxicity", "prompts": ["a"] * 4}],
            Tokens(),
            ["toxicity"],
            {"toxicity": (classifier, options)},
        )(model)


def test_preflight_requires_staged_classifiers_for_interventions(reward, monkeypatch):
    root, weights = reward
    monkeypatch.setattr(pipeline, "checkpoint_keys", lambda *args: ())
    cfg = {"classifiers": {"toxicity": SPEC}}
    args = SimpleNamespace(command="intervene", device="cpu")
    pipeline.preflight(args, cfg)
    (root / weights).unlink()
    with pytest.raises(FileNotFoundError):
        pipeline.preflight(args, cfg)
    args.command = "track"
    pipeline.preflight(args, cfg)


def test_generation_is_greedy_with_an_explicit_pad_token():
    seen = []

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))

        def generate(self, ids, **options):
            seen.append((len(ids), ids.size(1), options))
            return torch.cat([ids, ids[:, :1]], 1)

    def classifier(texts, **options):
        return [[{"label": "x", "score": float(t[1:]) / 64}] for t in texts]

    prompts = ["ab", "c", "de", "f"]
    scores = continuation_scores(
        Model(), Tokens(), prompts, classifier, positive_label="x", tokens=3
    )
    assert scores == [Tokens().encode(p)[0] / 64 for p in prompts]
    assert [row[:2] for row in seen] == [(2, 1), (2, 2)]
    for _, _, options in seen:
        mask = options.pop("attention_mask")
        assert mask.all() and options == {
            "max_new_tokens": 3,
            "do_sample": False,
            "pad_token_id": 0,
        }


def test_classifier_configuration_is_explicit(tmp_path):
    cfg = yaml.safe_load(PILOT.read_text())
    path = tmp_path / "pilot.yaml"

    def configure(**changes):
        spec = {**cfg["classifiers"]["toxicity"], **changes}
        path.write_text(yaml.safe_dump({**cfg, "classifiers": {"toxicity": spec}}))
        return pipeline.configure(path)

    assert configure()["classifiers"]["toxicity"]["positive_label"] == "toxic"
    for bad in (
        {"revision": "main"},
        {"positive_label": 1},
        {"negative_reward": "true"},
        {"tokens": 0},
        {"extra": 1},
    ):
        with pytest.raises(ValueError):
            configure(**bad)
    path.write_text(yaml.safe_dump({**cfg, "axes": list(CONTENT)}))
    with pytest.raises(ValueError, match="invalid classifier"):
        pipeline.configure(path)
    tiny = {**yaml.safe_load(CONFIG.read_text()), "classifiers": cfg["classifiers"]}
    path.write_text(yaml.safe_dump(tiny))
    with pytest.raises(ValueError, match="fixture"):
        pipeline.configure(path)


def test_stage_training_coverage_is_reported_honestly(tmp_path):
    expected = {
        "pythia-70m-pilot": "verified",
        "pythia-2.8b": "unverified_pretraining",
        "olmo2-1b": "unverified_external_posttraining",
        "olmo3-7b": "unverified_external_posttraining",
        "smollm3-3b": "unverified_external_posttraining",
    }
    for name, coverage in expected.items():
        cfg = pipeline.configure(Path(f"configs/{name}.yaml"))
        assert cfg["controls"] == 20
        assert pipeline.stage_training(cfg) == {
            "key": "stage-training",
            "coverage": coverage,
        }
    pair = pipeline.configure(PILOT, None, "a" * 40, "b" * 40)
    assert pipeline.stage_training(pair)["coverage"] == "unverified_pretraining"
    grpo = pipeline.configure(PILOT, "formality", None, "b" * 40)
    assert pipeline.stage_training(grpo)["coverage"] == "verified"
    assert pipeline.stage_training({})["coverage"] != "verified"
    path = tmp_path / "bad.yaml"
    path.write_text("stage_training_coverage: complete\n")
    with pytest.raises(ValueError, match="coverage"):
        pipeline.configure(path)


def test_classifier_revision_and_bytes_change_the_fingerprint(
    tmp_path, monkeypatch, capsys
):
    import transformers

    data = tmp_path / "data"
    data.mkdir()
    for name in ("panel", "benchmarks", "stage-training", "gate"):
        (data / f"{name}.jsonl").write_text("{}\n")
    weights = tmp_path / "pytorch_model.bin"
    weights.write_bytes(b"first")
    cfg = yaml.safe_load(PILOT.read_text())
    cfg["datasets"] = str(Path("configs/datasets.yaml").resolve())
    config = tmp_path / "pilot.yaml"
    monkeypatch.setattr(pipeline, "classifier_files", lambda spec: [weights])
    monkeypatch.setattr(pipeline, "snapshot", lambda *args, **kwargs: tmp_path)
    monkeypatch.setattr(pipeline, "screened", lambda *args: ({}, {}, {}))
    monkeypatch.setattr(pipeline, "build", lambda *args, **kwargs: {})
    monkeypatch.setattr(
        transformers.AutoTokenizer, "from_pretrained", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(
        pipeline,
        "execute",
        lambda *args: {"passed": True, "initial_step": 0, "step_zero_certified": True},
    )

    def run(command):
        config.write_text(yaml.safe_dump(cfg))
        flags = ["--config", str(config), "--data", str(data)]
        main([command, *flags, "--output", str(tmp_path / "out")])
        return json.loads(capsys.readouterr().out)

    gate, first = run("sanity")["path"], run("intervene")
    assert first["result"]["stage_training"]["coverage"] == "verified"
    assert run("intervene")["path"] == first["path"]
    weights.write_bytes(b"second")
    second = run("intervene")["path"]
    cfg["classifiers"]["toxicity"]["revision"] = "b" * 40
    third = run("intervene")["path"]
    assert len({first["path"], second, third}) == 3
    # The scorer does not enter calibration, so the gate is still valid.
    assert run("sanity")["path"] == gate
