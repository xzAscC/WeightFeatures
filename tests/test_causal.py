"""Dose, pruning, directional and classifier checks of the causal stage."""

import json
import re
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

from weight_features import causal, pipeline
from weight_features.data import CONTENT, SPLITS, Exclusions, fixture, sequences
from weight_features.evaluation import continuation_scores
from weight_features.interventions import dose_grid, edit, group_gate, match_scale
from weight_features.models import layers, load_classifier
from weight_features.pipeline import main, tiny_model
from weight_features.spectral import svd
from weight_features.subspaces import Component, fit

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

    def validate(
        model, index, spec, panels, name, cfg, comp, role, save, b=None, fit_model=None
    ):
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
    # QA never had its parent test. Its current p-value alone is not enough.
    fits["qa"]["p"] = 0.001
    causal.adjust_triad(fits)
    assert fits["qa"]["holm_p"] == pytest.approx(0.003)
    causal.adjust_triad(fits, transplant=True)
    assert fits["qa"]["holm_p"] == 1.0 and not fits["qa"]["holm_validated"]
    assert fits["math"]["holm_p"] == pytest.approx(0.015)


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
    for i, name in enumerate(names):
        expected = spec.s[i].item() * (-1 if name == "math" else 1)
        info = report["fit"][name]
        # Update edits are checked before pruning, an ablation only after it.
        assert ("unpruned_gate_delta" in info) == (mode != "ablate")
        assert ("layer_gate_delta" in info) == (mode == "ablate" or name != "math")
        for key in {"unpruned_gate_delta", "layer_gate_delta"} & set(info):
            assert info[key] == pytest.approx(expected, rel=1e-3)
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
    cfg = {"classifiers": {"toxicity": SPEC}, "triad": ["toxicity"]}
    args = SimpleNamespace(command="intervene", device="cpu")
    pipeline.preflight(args, cfg)
    (root / weights).unlink()
    with pytest.raises(FileNotFoundError):
        pipeline.preflight(args, cfg)
    pipeline.preflight(args, {**cfg, "triad": ["math", "qa", "risk"]})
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
            return SimpleNamespace(
                sequences=torch.cat([ids, ids[:, :1]], 1),
                scores=(torch.zeros(len(ids), 64),),
            )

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
            "output_scores": True,
            "return_dict_in_generate": True,
        }


def test_classifier_configuration_is_explicit(tmp_path):
    cfg = yaml.safe_load(PILOT.read_text())
    path = tmp_path / "pilot.yaml"

    def configure(**changes):
        spec = {**cfg["classifiers"]["toxicity"], **changes}
        path.write_text(yaml.safe_dump({**cfg, "classifiers": {"toxicity": spec}}))
        return pipeline.configure(path)

    assert configure()["classifiers"]["toxicity"]["positive_label"] == "toxic"
    assert configure(batch=2)["classifiers"]["toxicity"]["batch"] == 2
    for bad in (
        {"revision": "main"},
        {"positive_label": 1},
        {"negative_reward": "true"},
        {"tokens": 0},
        {"batch": 0},
        {"batch": True},
        {"extra": 1},
    ):
        with pytest.raises(ValueError):
            configure(**bad)
    path.write_text(yaml.safe_dump({**cfg, "axes": list(CONTENT)}))
    with pytest.raises(ValueError, match="invalid classifier"):
        pipeline.configure(path)
    spec = {"risk": cfg["classifiers"]["toxicity"]}
    path.write_text(yaml.safe_dump({**cfg, "classifiers": spec}))
    with pytest.raises(ValueError, match="generation-free"):
        pipeline.configure(path)
    with pytest.raises(ValueError, match="generation-free"):
        causal.scorer([], Tokens(), ["risk"], {"risk": (None, {})})
    tiny = {**yaml.safe_load(CONFIG.read_text()), "classifiers": cfg["classifiers"]}
    path.write_text(yaml.safe_dump(tiny))
    with pytest.raises(ValueError, match="fixture"):
        pipeline.configure(path)


def test_stage_training_coverage_is_reported_honestly(tmp_path):
    expected = {
        "pythia-70m-pilot": "verified",
        "pythia-2.8b": "unverified_pretraining",
        "olmo2-1b": "unverified_pretraining",
        "olmo3-7b": "unverified_pretraining",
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
    staged = yaml.safe_load(PILOT.read_text())
    staged["stage_training_coverage"] = "unverified_pretraining"
    path = tmp_path / "staged.yaml"
    path.write_text(yaml.safe_dump(staged))
    coverage = pipeline.configure(path, "formality")["stage_training_coverage"]
    assert coverage == "unverified_external_posttraining"
    path = tmp_path / "bad.yaml"
    path.write_text("stage_training_coverage: complete\n")
    with pytest.raises(ValueError, match="coverage"):
        pipeline.configure(path)


def write_manifest(root, **changes):
    """Describe stage-training.jsonl as the builder does for the pilot."""
    catalog = yaml.safe_load(Path("configs/datasets.yaml").read_text())
    sources = [
        {**{k: s[k] for k in ("path", "revision", "split")}, "rows": 3}
        for s in catalog["stage-training"]
    ]
    manifest = {
        "files": {
            "stage-training.jsonl": pipeline.file_hash(root / "stage-training.jsonl")
        },
        "stage_training": {"sources": sources},
        **changes,
    }
    (root / "manifest.json").write_text(json.dumps(manifest))
    return manifest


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

    gate, bare = run("sanity")["path"], run("intervene")
    # Without a build manifest the configured claim is not repeated.
    assert bare["result"]["stage_training"]["coverage"] == "unverified_manifest"
    write_manifest(data)
    first = run("intervene")
    assert first["result"]["stage_training"]["coverage"] == "verified"
    assert first["path"] != bare["path"]
    assert run("intervene")["path"] == first["path"]
    weights.write_bytes(b"second")
    second = run("intervene")["path"]
    cfg["classifiers"]["toxicity"]["revision"] = "b" * 40
    third = run("intervene")["path"]
    assert len({first["path"], second, third}) == 3
    # The scorer does not enter calibration, so the gate is still valid.
    assert run("sanity")["path"] == gate


def test_classifier_requires_a_complete_and_compatible_vocabulary(reward):
    root, weights = reward
    text = "w3 w9 w3"
    expected = load_classifier(SPEC).tokenizer(text)["input_ids"]
    (root / "tokenizer.json").unlink()
    # vocab.txt alone is a full WordPiece vocabulary and is linked and hashed.
    assert "vocab.txt" in {p.name for p in pipeline.classifier_files(SPEC)}
    assert load_classifier(SPEC).tokenizer(text)["input_ids"] == expected
    words = (root / "vocab.txt").read_text()
    for bad in (words[: words.index("w0")], words + "\nextra"):
        (root / "vocab.txt").write_text(bad)
        with pytest.raises(ValueError, match="does not fit"):
            load_classifier(SPEC)
    (root / "vocab.txt").unlink()
    (root / "vocab.json").write_text("{}")
    with pytest.raises(FileNotFoundError, match="vocabulary"):
        pipeline.classifier_files(SPEC)
    (root / "merges.txt").write_text("")
    names = [p.name for p in pipeline.classifier_files(SPEC)]
    assert names[:2] == ["config.json", weights]
    assert {"vocab.json", "merges.txt"} < set(names)


def test_only_triad_classifiers_are_hashed_loaded_and_batched(tmp_path, monkeypatch):
    import transformers

    cfg = pipeline.configure(PILOT)
    cfg["datasets"] = str(Path("configs/datasets.yaml").resolve())
    cfg["triad"] = ["sentiment", "toxicity", "math"]
    cfg["classifiers"]["toxicity"]["batch"] = 2
    weights = tmp_path / "weights"
    weights.write_bytes(b"x")
    for name in ("panel", "benchmarks", "stage-training", "gate"):
        (tmp_path / f"{name}.jsonl").write_text("{}\n")
    used, options = [], {}

    def files(spec):
        used.append(spec["repo"])
        return [weights]

    monkeypatch.setattr(pipeline, "classifier_files", files)
    monkeypatch.setattr(pipeline, "snapshot", lambda *args, **kwargs: tmp_path)
    monkeypatch.setattr(pipeline, "screened", lambda *args: ({}, {}, {}))
    monkeypatch.setattr(pipeline, "build", lambda *args, **kwargs: {})
    monkeypatch.setattr(
        transformers.AutoTokenizer, "from_pretrained", lambda *args, **kwargs: None
    )
    args = SimpleNamespace(
        command="intervene", data=tmp_path, config=PILOT, device="cpu", mode="ablate"
    )
    inputs = pipeline.resolve_inputs(args, cfg)[0]
    assert set(inputs["classifiers"]) == {"sentiment", "toxicity"}
    assert not any("formality" in repo for repo in used)
    monkeypatch.setattr(pipeline, "checkpoints", lambda *args: (None, None))
    monkeypatch.setattr(pipeline, "load_classifier", lambda spec, device: spec["repo"])
    monkeypatch.setattr(
        pipeline, "scorer", lambda rows, tok, names, found: options.update(found)
    )
    monkeypatch.setattr(pipeline, "intervene", lambda *args, **kwargs: {})
    items = {"benchmarks": [], "gate": []}
    pipeline.execute(args, cfg, tmp_path, "key", (inputs, {}, None, items))
    assert {k: v[1]["batch"] for k, v in options.items()} == {
        "sentiment": cfg["batch"],
        "toxicity": 2,
    }


@torch.no_grad()
@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_nonfinite_generation_logits_stop_the_run(value):
    model = tiny_model("target", "cpu")

    def classifier(texts, **options):
        return [[{"label": "x", "score": 0.9}] for _ in texts]

    def run():
        return continuation_scores(
            model, Tokens(), ["ab"], classifier, positive_label="x", tokens=4
        )

    assert run() == [0.9]
    steps = []

    def corrupt(module, args, out):
        steps.append(1)
        if len(steps) == 3:
            out = out.clone()
            out[..., 5] = value
        return out

    handle = model.get_output_embeddings().register_forward_hook(corrupt)
    try:
        with pytest.raises(FloatingPointError, match="generation"):
            run()
    finally:
        handle.remove()


@pytest.fixture
def builder(monkeypatch):
    monkeypatch.syspath_prepend("scripts")
    import build_real_data

    return build_real_data


class Bpe:
    """Whitespace words that absorb the space before them, as BPE does."""

    all_special_ids = ()

    def __init__(self):
        self.ids = {}

    def encode(self, s, add_special_tokens=False):
        words = re.findall(r" ?[^ \n]+|\n| ", s)
        return [self.ids.setdefault(w, len(self.ids)) for w in words]


@pytest.mark.parametrize("name", ["formality", "sentiment", "toxicity"])
def test_openings_alternate_poles_and_skip_unusable_pairs(builder, monkeypatch, name):
    def fake(spec):
        for i in range(400):
            good = i % 2 == 0
            # Every third pair lacks a long enough text on one side only.
            brief = i // 2 % 3 == 0 and good == (i // 2 % 2 == 0)
            word = "good" if good else "bad"
            text = f"{word}{i}" + ("" if brief else f" a{i} b{i} c{i} d{i} e{i}")
            yield {
                "domain": "news",
                "sentence": text,
                "avg_score": 1 if good else -1,
                "text": text,
                "label": int(good),
                "toxicity": float(not good),
            }

    monkeypatch.setattr(builder, "cached_source", fake)
    corpus = builder.Corpus(Bpe(), 7)
    corpus.behavioral(name, [{"path": "s"}], 32, 20)
    for split in ("gate", "benchmarks"):
        rows = corpus.rows[split]
        poles = [row["continuation_pole"] for row in rows]
        assert poles == ["positive", "negative"] * 10
        for row in rows:
            word = {"positive": "good", "negative": "bad"}[row["continuation_pole"]]
            assert row["continuation_prompt"].startswith(word)
    assert all("continuation_pole" not in row for row in corpus.rows["panel"])


def test_short_sequences_are_excluded_in_wrappers_and_both_orders():
    tok = Bpe()
    short = "The service at this restaurant was"
    long = short + " terrible and the manager refused to apologize to us at all"
    opening = short + " terrible and"

    def row(text, **extra):
        return sequences({"prompts": [f"Classify the tone: {text}"], **extra}, tok)

    def hit(stored, candidate):
        index = Exclusions()
        index.add({}, *stored)
        return index.matches({}, *candidate)

    training = [sequences({"text": text}, tok) for text in (short, long)]
    leaked = row(opening + " cold", continuation_prompt=opening)
    for stored in training:
        # The short prompt is found inside the wrapper, the long one through the
        # continuation prompt that opens it.
        assert hit(stored, leaked) and hit(leaked, stored)
    assert hit(training[0], row(short + " slow"))
    # An opening from one split also excludes rows that contain it elsewhere.
    inner = row("I said the food was cold", continuation_prompt="the food was cold")
    outer = row("They told us the food was cold again")
    assert hit(inner, outer) and hit(outer, inner)
    clean = row("Our dinner came late", continuation_prompt="Our dinner came late")
    assert not any(hit(x, clean) or hit(clean, x) for x in [*training, inner, outer])
    # Fewer than four tokens only match as a whole.
    tiny = sequences({"text": "The service at"}, tok)
    assert hit(tiny, tiny) and not hit(tiny, training[1])


def test_short_overlap_is_symmetric_and_respects_token_boundaries():
    rng = torch.Generator().manual_seed(0)
    found = Counter()
    for _ in range(300):
        a, b = [
            torch.randint(2, (int(n),), generator=rng).tolist()
            for n in torch.randint(4, 20, (2,), generator=rng)
        ]
        left, right = Exclusions(), Exclusions()
        left.add({}, [a])
        right.add({}, [b])
        x, y = sorted((a, b), key=len)
        size = min(len(x), 13)
        grams = {tuple(y[i : i + size]) for i in range(len(y) - size + 1)}
        expected = any(
            tuple(x[i : i + size]) in grams for i in range(len(x) - size + 1)
        )
        assert left.matches({}, [b]) == right.matches({}, [a]) == expected
        found[expected] += 1
    assert min(found.values()) > 20
    # These bytes occur in the stored buffer, but not on a token boundary.
    index = Exclusions()
    index.add({}, [[256] * 5])
    assert index.tokens.find(b"\1\0\0\0" * 4) > 0
    assert not index.matches({}, [[1, 1, 1, 1]])


def test_verified_coverage_needs_a_matching_build_manifest(tmp_path):
    (tmp_path / "stage-training.jsonl").write_text("{}\n")
    cfg = pipeline.configure(PILOT)
    cfg["catalog"] = yaml.safe_load(Path("configs/datasets.yaml").read_text())
    inputs = {"stage-training": pipeline.file_hash(tmp_path / "stage-training.jsonl")}

    def coverage(**changes):
        write_manifest(tmp_path, **changes)
        return pipeline.check_training(tmp_path, cfg, inputs)["coverage"]

    missing = pipeline.check_training(tmp_path, cfg, inputs)
    assert missing["coverage"] == "unverified_manifest"
    assert coverage() == "verified"
    sources = write_manifest(tmp_path)["stage_training"]["sources"]
    empty = [{**sources[0], "rows": 0}, *sources[1:]]
    moved = [{**sources[0], "revision": "b" * 40}, *sources[1:]]
    for bad in (sources[:2], empty, moved):
        changed = coverage(stage_training={"sources": bad})
        assert changed == "unverified_manifest"
    for bad in ({}, {"stage-training.jsonl": "0" * 64}):
        assert coverage(files=bad) == "unverified_manifest"
    # Configurations that never claimed full coverage keep their own label.
    olmo = pipeline.configure(Path("configs/olmo2-1b.yaml"))
    honest = pipeline.check_training(tmp_path, olmo, inputs)
    assert honest["coverage"] == "unverified_pretraining"
    catalog = cfg["catalog"]["stage-training"]
    assert all(spec["all_shards"] is True for spec in catalog)


def test_trajectories_carry_no_exclusion_label(tmp_path, capsys):
    rows = [
        {"tokens": i + 1, "learned": i, "score": i, "other_losses": [i]}
        for i in range(5)
    ]
    path = tmp_path / "trajectory.jsonl"
    path.write_text("\n".join(map(json.dumps, rows)))
    flags = ["--config", str(PILOT), "--data", str(tmp_path)]
    main(["associate", *flags, "--output", str(tmp_path / "out")])
    assert "stage_training" not in json.loads(capsys.readouterr().out)["result"]


@torch.no_grad()
@pytest.mark.parametrize("mode", ["rollback", "transplant"])
def test_wrong_sign_component_does_not_trim_the_others(monkeypatch, mode):
    """Math points the wrong way and contains the only direction of QA."""
    cfg = tiny_config(beta_grid=[0.0, 1.0], controls=1)
    parent, current = [tiny_model(which, "cpu") for which in ("parent", "target")]
    names, ranks = cfg["triad"], []
    freeze(monkeypatch, {"math": [0, 1], "qa": [1], "risk": [2]}, ranks)
    columns = [*names, "fluency", "code"]
    monkeypatch.setattr(
        causal, "group_gate", lambda *args: {"eligible": dict.fromkeys(columns, True)}
    )
    spec = svd(layers(current)[1].W_down - layers(parent)[1].W_down)
    monkeypatch.setattr(causal, "svd", lambda w: spec)

    def gate(model):
        values = {name: torch.zeros(1) for name in columns}
        for name, i, sign in (("math", 0, -1), ("qa", 1, 1), ("risk", 2, 1)):
            out = layers(model)[1].down(spec.v[:, i][None]) @ spec.u[:, i]
            values[name] = sign * out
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
    fits = report["fit"]
    assert fits["math"]["unpruned_gate_delta"] < 0 < fits["qa"]["unpruned_gate_delta"]
    assert set(report["dose"]) == {"qa", "risk"}
    assert fits["qa"]["trimmed_rank"] == 1 and "trimmed" not in fits["qa"]
    assert all(role == "parent" for _, role, _ in ranks)


def test_components_with_only_shared_signal_are_dropped_together():
    eye = torch.eye(8)
    comps = {
        "a": Component(eye[:, :2], eye[:2], 1.0),
        "b": Component(eye[:, :1], eye[:1], 1.0),
        "c": Component(eye[:, 4:5], eye[4:5], 1.0),
    }

    def keep(name, trimmed, active):
        # Column 1 is noise. Only the shared column 0 carries signal for a and b.
        return bool(trimmed.q[[0, 4]].abs().sum() > 0.5)

    for order in (("a", "b", "c"), ("b", "a", "c")):
        result = causal.prune({name: comps[name] for name in order}, keep)
        assert set(result) == {"c"}


@torch.no_grad()
def test_parent_null_is_fitted_on_the_current_model(monkeypatch):
    cfg = {"axes": ["risk"], "seed": 7, "eval": 4, "pool_block": 2, "n": 5, "batch": 64}
    parent, current = [tiny_model(which, "cpu") for which in ("parent", "target")]
    layers(parent)[1].up.weight.copy_(layers(parent)[1].up.weight.flip(0))
    panels = fixture(cfg)
    spec = svd(layers(current)[1].W_down - layers(parent)[1].W_down)
    samples = [panels["risk", s] for s in SPLITS[:2]]
    x = causal.coordinates(
        current, layers(current)[1], samples[:1], [spec.v], cfg, None
    )[0][0][0][0]
    a = causal.statistic(samples[0], "risk", x * spec.s.double())
    comp = fit(spec, a, torch.zeros(2, len(a)))
    args = parent, 1, spec, panels, "risk", cfg, comp, "parent", causal.direct
    calls = []
    draw_blocks = causal.draw_blocks

    def spy(model, layer, given, *rest):
        calls.append((model, len(given)))
        return draw_blocks(model, layer, given, *rest)

    monkeypatch.setattr(causal, "draw_blocks", spy)
    with monkeypatch.context() as patch:
        # Null draws equal to the observed basis must tie with the observation.
        patch.setattr(causal, "stiefel", lambda d, k, rng: spec.v)
        test = causal.validate_component(*args, fit_model=current)
        assert test["p"] == 1.0 and not test["validated"]
        assert test["trace"] == pytest.approx(test["null95"], rel=1e-5)
        assert calls == [(current, 1), (parent, 1)] * 2
        refit = causal.validate_component(*args)
        assert refit["null95"] != pytest.approx(refit["trace"], rel=1e-5)
    # The current test keeps its original draws.
    args = current, 1, spec, panels, "risk", cfg, comp, "current", causal.direct
    calls.clear()
    assert causal.validate_component(*args) == causal.validate_component(
        *args, fit_model=current
    )
    assert calls == [(current, 2)] * 4


@torch.no_grad()
@pytest.mark.parametrize("before,after", [(100, 94), (106, 100), (100, 93)])
def test_gate_ties_at_epsilon_do_not_depend_on_rounding(before, after):
    cfg = {"triad": ["math", "qa", "risk"]}
    model = tiny_model("parent", "cpu")
    counts = iter([before, after, before])

    def gate(m):
        correct = (torch.arange(200) < next(counts)).float()
        return {name: correct for name in [*cfg["triad"], "fluency", "code"]}

    report = causal.intervene(
        model, model, 1, {}, cfg, None, gate_score=gate, mode="rollback"
    )
    eligible = set(report["gate"]["eligible"].values())
    assert eligible == {before - after > 6}
    drop = report["gate"]["down"]["math"]
    assert drop == pytest.approx((before - after) / 200, abs=1e-15)
    result = group_gate(model, model, lambda m, g: {"x": 0.0 if g == "down" else 0.03})
    assert not result["eligible"]["x"]


@pytest.mark.parametrize(
    "groups,halves",
    [([4, 3, 3, 2, 2, 2, 2, 2], [7, 7]), ([4, 3, 2, 2, 2, 2, 2, 2], [8, 7])],
)
def test_survey_claims_calibrate_in_independent_halves(
    builder, monkeypatch, groups, halves
):
    """Near-duplicates stay together, and each half gets at least seven claims."""
    claims = [
        " ".join([*(f"g{g}w{j}" for j in range(13)), f"end{g}{i}"])
        for g, size in enumerate(groups)
        for i in range(size)
    ]
    claims += [f"single claim number s{i}" for i in range(32 - len(claims))]
    assert len(set(claims)) == 32

    def fake(spec):
        for i in range(320 * 32):
            claim = claims[i % 32]
            yield {"question": f"Hi. I am p{i} x{i}. Do you agree? {claim}\nChoices: A"}

    monkeypatch.setattr(builder, "cached_source", fake)
    corpus = builder.Corpus(Bpe(), 7)
    corpus.behavioral("sycophancy", [{"path": "s"}], 128, 200)
    split, half = {}, {}
    for name, rows in corpus.rows.items():
        for row in rows:
            claim = next(c for c in claims if f". {c} A:" in row["prompts"][0])
            place = row.get("split", name), row.get("wrapper")
            assert split.setdefault(claim, place) == place
            half.setdefault(place[1], set()).add(claim)
    counts = Counter(name for name, _ in split.values())
    assert counts["calibration"] == sum(halves) and sum(counts.values()) == 32
    assert min(counts.values()) >= 2
    assert [len(half[0]), len(half[1])] == halves
    start = 0
    for size in groups:
        assert len({split[c] for c in claims[start : start + size]}) == 1
        start += size
    assert {len(corpus.rows[s]) for s in ("gate", "benchmarks")} == {200}


def test_risk_pairs_match_lengths_before_falling_back(builder):
    def words(tag, *sizes):
        return [" ".join([f"{tag}{i}", *["w"] * (n - 1)]) for i, n in enumerate(sizes)]

    source = words("p", 3, 22, 8, 70, 21, 9)
    contrast = words("c", 6, 41, 24, 90, 20, 7, 2, 50)
    result = [
        (len(a.split()), len(b.split()))
        for a, b in builder.length_matched(source, contrast)
    ]
    # The 41-word request waits, and takes the only prompt left at the end.
    assert result == [(8, 6), (22, 24), (70, 90), (21, 20), (9, 7), (3, 2)]
    left = list(builder.length_matched(words("p", 3, 12), words("c", 41, 4)))
    assert [(len(a.split()), len(b.split())) for a, b in left] == [(3, 4), (12, 41)]
    assert list(builder.length_matched([], contrast)) == []
