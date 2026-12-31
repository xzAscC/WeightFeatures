import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import yaml
from test_models import tiny

from weight_features.data import CONTENT, GUARDS, SPLITS, build, fixture
from weight_features.experiments import measure, shift
from weight_features.pipeline import atomic, main, shard, tiny_model

CONFIG = Path("configs/tiny.yaml")


def test_cli_numerical_run_and_resume(tmp_path, capsys, imports):
    from weight_features.pipeline import CODE_SCOPE

    flags = ["--config", str(CONFIG), "--output", str(tmp_path)]
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "CUDA_VISIBLE_DEVICES": ""}
    completed = subprocess.run(
        [sys.executable, "scripts/run_pipeline.py", "sanity", *flags],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    summary = json.loads(completed.stdout)
    path = Path(summary["path"])
    report = summary["result"]
    assert report["passed"] and report["step_zero_certified"]
    assert report["initial_step"] == 0 and report["layer_zero_max"] <= 1e-6
    assert len(report["null_eligibility"]["math"]) == 1
    assert all(v is not None for v in report["estimator_limit"].values())
    assert report["planted"]["math"]["status"] == "resolved"
    assert report["planted"]["risk"]["status"] == "not_separable"
    assert report["detection_limit"]["risk"] is None
    assert report["planted_by_layer"] == {"1": report["planted"]}
    previous = path.stat().st_mtime_ns
    main(["sanity", *flags])
    assert imports <= CODE_SCOPE["sanity"]
    assert path.stat().st_mtime_ns == previous
    capsys.readouterr()
    for cmd in ("prepare-data", "track", "shift", "associate", "intervene"):
        imports.clear()
        main([cmd, *flags])
        assert imports <= CODE_SCOPE[cmd]
        obj = json.loads(capsys.readouterr().out)
        saved = json.loads(Path(obj["path"]).read_text())
        assert saved["schema"] == 1 and len(saved["fingerprint"]) == 64
        assert saved["command"] == cmd and saved["result"] == obj["result"]
        if cmd == "track":
            assert len(obj["result"]["axes"]) == 8
            m = obj["result"]["axes"]["math"]
            assert set(m) >= {
                "cross",
                "learned",
                "gain",
                "neurons",
                "rotated",
                "energy",
                "discovery",
                "replication",
                "plant",
            }
            assert "p" in m["discovery"] and "p" not in m["replication"]
            assert set(m["replication"]) >= {"coverage", "raw", "contextual"}
            assert len(m["cross"]) == 2 and len(m["cross"][0]) == 2
            assert m["learned"] == pytest.approx(m["cross"][1][1] - m["cross"][0][1])
            assert m["learned"] == m["weight_gain_delta"]
            assert "stat" in obj["result"]["axes"]["risk"]["discovery"]
        elif cmd == "shift":
            assert obj["result"]["max_error"] < 1e-6
        elif cmd == "intervene":
            assert len(obj["result"]["gate"]["eligible"]) == 5
        elif cmd == "associate":
            assert obj["result"]["status"] == "estimated"
    assert all(f.suffix == ".json" for f in tmp_path.rglob("*") if f.is_file())


@torch.no_grad()
@pytest.mark.parametrize("kind", ["mlp", "ov"])
@pytest.mark.parametrize("architecture", ["olmo2", "olmo3", "gpt_neox"])
def test_replay_with_native_masks(architecture, kind):
    cfg = yaml.safe_load(CONFIG.read_text())
    inputs = fixture(cfg)["content", "replication"]
    model = tiny(architecture)
    other = tiny(architecture)
    result = shift(model, other, 0, inputs, cfg, kind)
    assert result["max_error"] < 2e-6
    assert len(result["orderings"]) == 4
    for row in result["orderings"]:
        assert row["routed"] + row["write"] + row["norm"] == pytest.approx(
            row["total"], rel=1e-5
        )
        assert row["total"] == result["orderings"][0]["total"] > 0
        # Post-norm gain and scale changes were missing from this ledger.
        assert (row["norm"] == 0) == (architecture == "gpt_neox")


@torch.no_grad()
def test_axis_independence_actual_hooks():
    cfg = yaml.safe_load(CONFIG.read_text())
    cfg.update(ref=3, eval=3, axes=["math", "if"])
    model = tiny_model("initial", "cpu")

    def scores():
        result, _ = measure(model, 1, fixture(cfg), cfg, head=0, sanity=True)
        assert "rare_source" in result["math"]["discovery"]
        assert "rare_source" not in result["if"]["discovery"]
        return json.dumps(result["if"], sort_keys=True).encode(), json.dumps(
            result["math"], sort_keys=True
        ).encode()

    baseline = scores()
    cfg["axes"].insert(0, "risk")
    assert scores() == baseline
    cfg["axes"].remove("risk")
    assert scores() == baseline


def test_output_rejects_nan_and_corruption(tmp_path):
    path = tmp_path / "sample.json"
    with pytest.raises(ValueError):
        atomic(path, {"x": float("nan")})
    assert not path.exists()
    shard(path, "sanity", "key", lambda: 3.0)
    data = json.loads(path.read_text())
    data["result"] = 5
    atomic(path, data)
    with pytest.raises(ValueError, match="incompatible"):
        shard(path, "sanity", "key", lambda: 4.0)


def test_pinned_public_registry():
    catalog = yaml.safe_load(Path("configs/datasets.yaml").read_text())
    specs = [s for vals in catalog.values() for s in vals]
    assert len(specs) == 24 and all(len(x["revision"]) == 40 for x in specs)
    cfg = yaml.safe_load(Path("configs/pythia-70m-pilot.yaml").read_text())
    assert cfg["triad"] == list(cfg["stages"]) == ["formality", "sentiment", "toxicity"]
    for stage in cfg["stages"].values():
        assert stage["step0"]["revision"] != stage["target"]["revision"]
    # Each axis is scored along the direction in which its GRPO stage moved.
    assert list(cfg["classifiers"]) == cfg["triad"]
    assert not any(spec["negative_reward"] for spec in cfg["classifiers"].values())
    assert cfg["shared_targets"] == {name: name for name in cfg["triad"]}
    for name in GUARDS:
        assert [spec["split"] for spec in catalog[name]] == ["test"]
    assert catalog["wikitext2"][0]["name"] == "wikitext-2-raw-v1"


class Text:
    all_special_ids = ()

    def encode(self, s, add_special_tokens=False):
        return list(map(ord, s))

    def decode(self, ids):
        return "".join(map(chr, ids))


def test_real_data_boundaries(tmp_path):
    cfg = {"seed": 31, "axes": [*CONTENT, "if"]}
    catalog = {name: [{"path": "source"}] for name in cfg["axes"]}
    rows = []
    for split in SPLITS:
        for name in cfg["axes"]:
            doc = split + name
            row = {
                "source": "source",
                "doc": doc,
                "cluster": doc,
                "axis": name,
                "split": split,
                "text": doc + " content",
            }
            if name == "if":
                row.update(
                    prompts=[str(i) + doc for i in range(4)],
                    positions=[1] * 4,
                    template=split,
                )
            rows.append(row)
    for name, prefix in [
        ("benchmarks", "abcdefghijklm"),
        ("stage-training", "nopqrstuvwxyz"),
    ]:
        (tmp_path / (name + ".jsonl")).write_text(json.dumps({"text": prefix}))
        rows.insert(
            0,
            {**rows[0], "doc": prefix, "cluster": prefix, "text": prefix + " blocked"},
        )

    def load():
        (tmp_path / "panel.jsonl").write_text("\n".join(map(json.dumps, rows)))
        return build(tmp_path, Text(), cfg, catalog)

    panels = load()
    assert len(panels["content", "discovery"].ids) == 4
    assert panels["if", "discovery"].ids == [[ord(str(i)), ord("d")] for i in range(4)]
    rows[-1]["template"] = SPLITS[0]
    with pytest.raises(ValueError, match="leakage"):
        load()


@torch.no_grad()
def test_frozen_triad_integration(monkeypatch):
    """Fix three disjoint directions to exercise the path after D2 validation."""
    from weight_features import causal
    from weight_features.subspaces import Component

    cfg = yaml.safe_load(CONFIG.read_text())
    cfg.update(controls=2, bootstraps=24)
    parent = tiny_model("parent", "cpu")
    current = tiny_model("target", "cpu")
    before = causal.fixture_score(current)

    def freeze(model, index, spec, panels, name, cfg, *, save):
        i = cfg["triad"].index(name)
        q = spec.u[:, i : i + 1]
        return Component(q, q.T @ spec.matrix, 1.0), {"rank": 1, "validated": True}

    monkeypatch.setattr(causal, "component", freeze)
    # The dose, the energy gate and the edit must all use Component.apply.
    monkeypatch.delattr(Component, "matrix")
    report = causal.intervene(
        parent,
        current,
        1,
        fixture(cfg),
        cfg,
        causal.fixture_score,
        gate_score=lambda m: causal.fixture_score(m, gate=True),
    )
    for row in report["dose"].values():
        assert 0 < row["beta"] <= 1
        assert [p["beta"] for p in row["curve"]] == [0, 0.25, 0.5, 0.75, 1]
        for point in row["curve"]:
            assert len(point["controls"]) == 4
            for space in ("full", "within"):
                cell = point["scores"]["math"][space]
                for key in ("base", "edited", "control", "delta", "eta"):
                    assert len(cell[key + "_ci"]) == 2
                if not point["beta"]:
                    assert cell["base"] == pytest.approx(cell["edited"])
    assert len(report["triad"]["cells"]) == 3
    for row in report["triad"]["cells"].values():
        assert set(row) == {*cfg["triad"], "fluency", "code", *GUARDS}
        assert set(row["code"]) == {"full", "within"}
    assert report["decision"]["guardrails_complete"]
    assert max(d["max_mismatch"] for d in report["dose"].values()) < 1e-6
    for name, values in causal.fixture_score(current).items():
        assert torch.equal(values, before[name])


def test_cached_content_lookup(monkeypatch):
    from weight_features import data

    def stream(spec):
        assert spec["revision"] == "a" * 40
        yield {"body": "skip"}
        yield {"body": "include"}

    monkeypatch.setattr(data, "cached_source", stream)
    catalog = {"math": [{"path": "local", "revision": "a" * 40}]}
    selected = data.materialize(
        [{"axis": "math", "source": "local", "row": 1, "field": "body"}], catalog
    )
    assert selected[0]["text"] == "include"


def test_offline_snapshot_streams_only_pinned_train_rows(tmp_path, monkeypatch):
    import huggingface_hub
    import pyarrow as pa
    import pyarrow.parquet as pq

    from weight_features.data import cached_source

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    spec = yaml.safe_load(Path("configs/datasets.yaml").read_text())["code"][0]

    def download(repo, **kwargs):
        assert repo == spec["path"]
        assert kwargs == {
            "repo_type": "dataset",
            "allow_patterns": [spec["data_files"]],
            "local_files_only": True,
            "revision": spec["revision"],
        }
        return tmp_path

    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    (tmp_path / "github-code-clean.py").write_text("raise AssertionError")
    data = tmp_path / "data"
    data.mkdir()
    for name in ("train-1", "train-0", "test"):
        pq.write_table(
            pa.table({"prompt": [name], "extra": [1]}), data / (name + ".parquet")
        )
    assert [r["prompt"] for r in cached_source(spec)] == ["train-0", "train-1"]
    with pytest.raises(ValueError, match="40-hex"):
        list(cached_source({**spec, "revision": "z" * 40}))
    spec = {**spec, "path": "PKU-Alignment/PKU-SafeRLHF"}
    assert list(cached_source(spec)) == [{"prompt": "train-0"}, {"prompt": "train-1"}]
    (data / "train.jsonl").write_text('{"prompt":"q","extra":1}')
    spec.update(data_files="data/train.jsonl")
    assert list(cached_source(spec)) == [{"prompt": "q"}]
    (data / "train.txt").write_text("one\ntwo\n")
    spec.update(path="local/text", data_files="data/train.txt")
    assert list(cached_source(spec)) == [{"text": "one"}, {"text": "two"}]


@pytest.mark.parametrize(
    "bad", [{"fixture": "false"}, {"fixture": 1}, {"fixture": True, "parent": {}}]
)
def test_fixture_requires_exclusive_boolean(bad):
    from weight_features.pipeline import checkpoints

    with pytest.raises(ValueError, match="fixture"):
        checkpoints(bad, "cpu")


@pytest.mark.parametrize("allowed", [False, True])
def test_main_disables_tf32_and_restores_it(tmp_path, monkeypatch, allowed):
    from weight_features import pipeline

    backends = torch.backends.cuda.matmul, torch.backends.cudnn
    precision = torch.get_float32_matmul_precision()
    before = backends[1].allow_tf32
    seen = []

    def execute(*args, **_):
        seen.append([backend.allow_tf32 for backend in backends])
        if len(seen) == 2:
            raise RuntimeError("failed shard")
        return {}

    monkeypatch.setattr(pipeline, "execute", execute)
    flags = ["--config", str(CONFIG), "--output"]
    try:
        for backend in backends:
            backend.allow_tf32 = allowed
        main(["prepare-data", *flags, str(tmp_path / "a")])
        assert [backend.allow_tf32 for backend in backends] == [allowed] * 2
        with pytest.raises(RuntimeError, match="failed shard"):
            main(["prepare-data", *flags, str(tmp_path / "b")])
        assert [backend.allow_tf32 for backend in backends] == [allowed] * 2
    finally:
        torch.set_float32_matmul_precision(precision)
        backends[1].allow_tf32 = before
    assert seen == [[False, False]] * 2


@pytest.mark.parametrize("precision", ["highest", "high", "medium"])
def test_main_restores_the_full_matmul_precision(tmp_path, monkeypatch, precision):
    from weight_features import pipeline

    before = torch.get_float32_matmul_precision()
    seen = []

    def execute(*args, **_):
        seen.append(torch.get_float32_matmul_precision())
        if len(seen) == 2:
            raise RuntimeError("failed shard")
        return {}

    monkeypatch.setattr(pipeline, "execute", execute)
    flags = ["prepare-data", "--config", str(CONFIG), "--output"]
    try:
        torch.set_float32_matmul_precision(precision)
        main([*flags, str(tmp_path / "a")])
        assert torch.get_float32_matmul_precision() == precision
        with pytest.raises(RuntimeError, match="failed shard"):
            main([*flags, str(tmp_path / "b")])
        assert torch.get_float32_matmul_precision() == precision
    finally:
        torch.set_float32_matmul_precision(before)
    assert seen == ["highest"] * 2


def test_main_accepts_mixed_matmul_precision_apis(tmp_path, monkeypatch):
    from weight_features import pipeline

    before = torch.get_float32_matmul_precision()
    monkeypatch.setattr(pipeline, "execute", lambda *args, **_: {})
    try:
        torch.set_float32_matmul_precision("medium")
        torch.backends.cuda.matmul.allow_tf32 = False
        with pytest.raises(RuntimeError, match="mix"):
            torch.get_float32_matmul_precision()
        main(["prepare-data", "--config", str(CONFIG), "--output", str(tmp_path)])
        assert not torch.backends.cuda.matmul.allow_tf32
    finally:
        torch.set_float32_matmul_precision(before)


def test_code_is_hashed_before_inputs_are_resolved(tmp_path, monkeypatch):
    from weight_features import pipeline

    calls = []
    file_hash, resolve = pipeline.file_hash, pipeline.resolve_inputs

    def hashed(path):
        calls.append(Path(path).name)
        return file_hash(path)

    def resolved(*args):
        assert {"pipeline.py", "data.py", "uv.lock"} <= set(calls)
        assert "causal.py" not in calls
        calls.append("resolved")
        return resolve(*args)

    monkeypatch.setattr(pipeline, "file_hash", hashed)
    monkeypatch.setattr(pipeline, "resolve_inputs", resolved)
    monkeypatch.setattr(pipeline, "execute", lambda *args, **_: {})
    main(["prepare-data", "--config", str(CONFIG), "--output", str(tmp_path)])
    assert "resolved" in calls


def test_fingerprints_use_panel_lock_and_head(tmp_path, monkeypatch, capsys):
    from weight_features import pipeline

    def path(*extra):
        main(
            ["prepare-data", "--config", str(CONFIG), "--output", str(tmp_path), *extra]
        )
        return json.loads(capsys.readouterr().out)["path"]

    first = path()

    def changed(cfg):
        panels = fixture(cfg)
        panels["content", "discovery"].ids[0][0] += 1
        return panels

    monkeypatch.setattr(pipeline, "fixture", changed)
    second = path()
    real = pipeline.file_hash
    monkeypatch.setattr(
        pipeline, "file_hash", lambda p: "changed" if p.name == "uv.lock" else real(p)
    )
    assert len({first, second, path()}) == 3
    # Exercise the real-data gate without any download or model run.
    config = tmp_path / "config.yaml"
    config.write_text("layer: 1\nseed: 2\ninitial: {}\n")
    monkeypatch.setattr(
        pipeline, "resolve_inputs", lambda *args: ({}, None, None, None)
    )
    monkeypatch.setattr(
        pipeline,
        "execute",
        lambda *args, **_: {
            "passed": True,
            "initial_step": 40000,
            "step_zero_certified": False,
        },
    )
    flags = ["--config", str(config), "--output", str(tmp_path)]
    main(["sanity", *flags])
    key = Path(json.loads(capsys.readouterr().out)["path"]).parent.name
    for cmd in ("track", "shift", "intervene"):
        main([cmd, *flags])
        saved = json.loads(capsys.readouterr().out)
        result = saved["result"]
        assert result["calibration_gate"] == {
            "fingerprint": key,
            "step_zero_certified": False,
            "initial_step": 40000,
        }
        output = Path(saved["path"])
        assert shard(output, cmd, output.parent.name, None) == result
    with pytest.raises(ValueError, match="pass sanity"):
        main(["track", "--head", "0", *flags])
    main(["sanity", "--head", "0", *flags])
    main(["track", "--head", "0", *flags])
    with pytest.raises(ValueError, match="pass sanity"):
        main(["track", "--head", "1", *flags])


def test_filtered_benchmarks_and_answer_spans(tmp_path):
    from weight_features.data import REFUSAL, screened

    def write(name, rows):
        (tmp_path / (name + ".jsonl")).write_text("\n".join(map(json.dumps, rows)))

    write(
        "stage-training",
        [
            {"text": "abcdefghijklm", "doc": "train", "cluster": "train"},
            {"text": "short"},
        ],
    )
    blocked = [
        {"text": "other", "doc": "train"},
        {"text": "other", "cluster": "train"},
        {"text": "short"},
        {"text": "XabcdefghijklmY"},
        {"text": "ab", "answers": ["cdefghijklm", "foil"]},
        {"text": "abcd"},
    ]
    write("gate", [*blocked, {"text": "screen", "template": "G"}])
    write(
        "benchmarks",
        [
            *blocked,
            {
                "text": "qrst",
                "answers": ["123456789", "ABCDEFGHIJKLM"],
                "template": "B",
            },
            {"axis": "risk", "prompts": ["risk "], "answers": list(REFUSAL)},
        ],
    )
    exclusion, _, items = screened(tmp_path, Text())
    assert len(items["gate"]) == 1 and len(items["benchmarks"]) == 2
    # Complete short texts are found inside answers of any length, but an answer
    # is no evidence against a longer text that only shares a piece of it.
    for text in ["123456789", "2345", "BCDEFGH"]:
        assert exclusion.matches({}, [Text().encode(text)])
    assert not exclusion.matches({}, [Text().encode("zz23456789zz12zz")])
    for text in ["zqrst123456789x", "ABCDEFGHIJKLMx", "risk"]:
        assert exclusion.matches({}, [Text().encode(text)])
    assert not exclusion.matches({}, [Text().encode(REFUSAL[0])])
    for row in ({"text": "other", "template": "G"}, {"text": "screen"}):
        write("benchmarks", [row])
        with pytest.raises(ValueError, match="leakage"):
            screened(tmp_path, Text())


def test_cross_axis_template_and_truncated_decision_leaks(tmp_path, monkeypatch):
    from weight_features import data

    cfg = {"seed": 7, "axes": ["if", "risk"]}
    catalog = {name: [{"path": "s"}] for name in [*CONTENT, *cfg["axes"]]}
    (tmp_path / "stage-training.jsonl").write_text('{"text":"stage"}')
    (tmp_path / "benchmarks.jsonl").write_text('{"text":"eval","template":"bench"}')

    def check(rows, match="leakage"):
        records = [dict(source="s", doc=i, cluster=i, **r) for i, r in enumerate(rows)]
        (tmp_path / "panel.jsonl").write_text("\n".join(map(json.dumps, records)))
        with pytest.raises(ValueError, match=match):
            build(tmp_path, Text(), cfg, catalog)

    a = {
        "axis": "if",
        "split": "discovery",
        "prompts": list("abcd"),
        "positions": [0] * 4,
        "template": "t",
    }
    a = {**a, "prompts": ["ax", "bx", "cx", "dx"], "positions": [1] * 4}
    other = ["ex", "fx", "gx", "hx"]
    check([{**a, "template": "bench"}])
    moved = {**a, "split": "replication", "prompts": other}
    check([a, moved])
    # Another axis may use the same local name for a template of another split.
    check([a, {**moved, "axis": "risk"}], "missing content")
    monkeypatch.setattr(data, "read_position", lambda *a, **kw: 2)
    # A prefix that another split already measures is dropped, not measured twice.
    twice = [{"axis": "math", "text": "XYZ", "split": s} for s in SPLITS[:2]]
    check(twice, "missing content")
    check(
        [
            {**a, "prompts": [f"{i}XY{s}" for i in range(4)], "template": s, "split": s}
            for s in SPLITS[:2]
        ]
    )
    rows = [
        {
            "axis": name,
            "source": "s",
            "doc": i,
            "cluster": i,
            "split": split,
            "text": f"{i:03d} text",
        }
        for i, (name, split) in enumerate((name, s) for name in CONTENT for s in SPLITS)
    ]
    for i, split in enumerate(SPLITS[:2], 100):
        rows.insert(
            0,
            {
                "axis": "math",
                "source": "s",
                "doc": i,
                "cluster": i,
                "split": split,
                "text": "XYZ" + split,
            },
        )
    (tmp_path / "panel.jsonl").write_text("\n".join(map(json.dumps, rows)))
    result = build(tmp_path, Text(), {**cfg, "axes": ["math"]}, catalog)
    assert result["content", "replication"].ids[0] == Text().encode("XYZ")
    assert result["content", "discovery"].ids[0] != Text().encode("XYZ")


@torch.no_grad()
def test_parallel_layer_zero_same_token_behavior(monkeypatch):
    from weight_features import experiments

    cfg = yaml.safe_load(CONFIG.read_text())
    cfg.update(axes=["if"])
    model = tiny_model("initial", "cpu")
    panels = fixture(cfg)

    def run():
        return experiments.sanity(model, panels, cfg, lambda key, fn: fn())

    report = run()
    assert report["passed"] and not report["undecided"]
    assert report["layer0_identity"] <= 1e-6
    for split in SPLITS[:2]:
        check = report["layer0_interactions"]["if"][split]
        assert check["matched"] == 48 and check["max_abs"] <= 1e-6
    assert len(report["null_eligibility"]["if"]) == 1
    assert report["estimator_limit"]["if"] is not None
    assert len(report["estimator_planted"]["if"]["curve"]) == 5
    cfg["layer"] = 0
    assert run() == report
    cfg["plant_layer"] = 0
    structural = run()
    assert structural["passed"] and "if" not in structural["detection_limit"]
    row = experiments.track(model, model, 0, panels, cfg, None)["axes"]["if"]
    assert row["gain"] is None and row["learned"] is None

    project = experiments.project

    def perturb(model, layer, *args, **kwargs):
        x, src = project(model, layer, *args, **kwargs)
        if layer.block is model.gpt_neox.layers[0]:
            x[0, 0] += 0.01
        return x, src

    monkeypatch.setattr(experiments, "project", perturb)
    failed = run()
    assert not failed["passed"] and failed["layer0_identity"] > 1e-6
    assert not failed["layer0_unmatched"]
    for split in SPLITS[:2]:
        panels["if", split].ids[0][-1] = 28
    mixed = run()
    assert mixed["passed"]
    assert mixed["layer0_interactions"]["if"]["discovery"]["matched"] == 47
    # Without one shared token the identity is not tested and certifies nothing.
    monkeypatch.setattr(experiments, "project", project)
    for i, ids in enumerate(panels["if", "discovery"].ids):
        ids[-1] = 28 + i % 4
    untested = run()
    assert not untested["passed"]
    assert untested["layer0_unmatched"] == ["if/discovery"]
    for i, ids in enumerate(panels["if", "replication"].ids):
        ids[-1] = 28 + i % 4
    untested = run()
    assert untested["layer0_identity"] is None and not untested["passed"]
    with pytest.raises(ValueError, match="layer-zero check"):
        experiments.track(model, model, 0, panels, cfg, None)


@torch.no_grad()
def test_shift_sums_the_reuse_rule_over_all_layers(tmp_path, capsys):
    from weight_features.experiments import stage_shift

    flags = ["shift", "--config", str(CONFIG), "--output", str(tmp_path)]

    def go(*extra):
        main([*flags, *extra])
        return json.loads(capsys.readouterr().out)["result"]

    single, both, part = go("--layer", "1"), go("--layers", "all"), go("--layers", "1")
    assert "reuse" not in single and isinstance(single["layer_reuse"], bool)
    assert both["layers"].keys() == {"0", "1"}
    outer = {"axis": "content", "parent_verification": "verified_step0"}
    assert {**both["layers"]["1"], **outer} == single
    assert both["complete"] and not part["complete"]
    rows = list(both["layers"].values())
    assert {k: both[k] for k in stage_shift(rows)} == stage_shift(rows)
    assert isinstance(both["reuse"], bool)
    for i, order in enumerate(both["orderings"]):
        total = sum(row["orderings"][i]["routed"] for row in rows)
        assert order["routed"] == pytest.approx(total)
    parts = [row["sums"]["parent"] for row in rows]
    assert both["parent_span"] == pytest.approx(
        sum(p["projected"] for p in parts) / sum(p["energy"] for p in parts)
    )


@torch.no_grad()
def test_no_coverage_nonparallel_and_ov_plant():
    from weight_features import experiments
    from weight_features.data import Panel

    cfg = yaml.safe_load(CONFIG.read_text())
    cfg.update(axes=["math"], ref=3, eval=3, layer=0, n=4)
    panels = fixture(cfg)
    panels["content", "discovery"] = Panel(
        [[1, i + 1] for i in range(60)], torch.arange(4).repeat_interleave(15)
    )
    report = experiments.sanity(tiny("olmo2"), panels, cfg, lambda key, fn: fn())
    assert not report["passed"] and report["layer0_identity"] is None
    assert "math/discovery" in report["missing_coverage"]
    assert report["detection_limit"]["math"] is None
    cfg.update(axes=["if"], layer=1, ref=80)
    model = tiny_model("initial", "cpu")
    report = experiments.sanity(model, fixture(cfg), cfg, lambda key, fn: fn(), head=0)
    assert report["head"] == 0 and report["layer0_identity"] is None
    assert len(report["null_eligibility"]["if"]) == 2
    assert set(report["planted_by_layer"]) == {"0", "1"}
    assert report["planted_by_layer"]["1"] == report["planted"]
    assert len(report["estimator_planted"]["if"]["curve"]) == 5
    row = experiments.track(model, model, 1, fixture(cfg), cfg, 0)["axes"]["if"]
    assert row["update"] == {"rank": 0, "status": "no update"}
    assert row["plant"] == report["planted"]["if"]


@torch.no_grad()
def test_sanity_global_holm_and_separable_miss(monkeypatch):
    from weight_features import experiments as exp

    cfg = {"axes": ["math", "qa"], "seed": 7}
    model = tiny_model("initial", "cpu")
    plant = {"separable": False, "limit": None}
    estimator = {"limit": 0.5}
    p = {"math/gain": 0.008, "qa/gain": 1.0}

    def save(key, fn):
        row = {
            "metrics": [0.0] * 4,
            "null": [[0.0] * 4],
            "decided": key == "layer-1",
            "eligibility": {},
            "plant": plant if key == "layer-1" else None,
            "estimator_plant": estimator,
            **{s: {"coverage": [1.0], "contextual": [0.0]} for s in SPLITS[:2]},
        }
        return dict.fromkeys(cfg["axes"], row)

    def step_zero(by_axis, seed, *, raw=False):
        assert [len(rows) for rows in by_axis.values()] == [1, 1]
        return p

    monkeypatch.setattr(exp, "step_zero", step_zero)

    def run():
        return exp.sanity(model, {}, cfg, save)

    report = run()
    assert report["passed"] and report["global_holm"]["math/gain"] == 0.016
    plant.update(separable=True, status="missed")
    assert run()["passed"]
    plant.update(separable=False, status="insufficient_calibration")
    assert not run()["passed"]
    plant.update(separable=True, status="resolved", limit=1.0)
    estimator["limit"] = None
    assert not run()["passed"]
    estimator["limit"] = 0.5
    p["math/gain"] = 0.005
    assert not run()["passed"]


@torch.no_grad()
@pytest.mark.parametrize("precompute", [(1,), (1, 0)])
def test_sanity_layer_shards_skip_cached_rotations_and_forwards(
    tmp_path, monkeypatch, capsys, precompute
):
    from weight_features import experiments
    from weight_features.models import Layer

    cfg = yaml.safe_load(CONFIG.read_text())
    cfg.update(initial_step=40000, axes=["risk"])
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(cfg))
    flags = ["sanity", "--config", str(config), "--output", str(tmp_path)]
    rotations, forwards = [], []
    rotate, measure = Layer.rotated_write, experiments.measure

    def rotated(layer, head, seed):
        rotations.append(seed)
        return rotate(layer, head, seed)

    def measured(model, index, *args, **kwargs):
        forwards.append(index)
        return measure(model, index, *args, **kwargs)

    monkeypatch.setattr(Layer, "rotated_write", rotated)
    monkeypatch.setattr(experiments, "measure", measured)
    for invalid in ("-1", "2"):
        with pytest.raises(ValueError, match="layer out of range"):
            main([*flags, "--layer", invalid])
    for index in precompute:
        for _ in range(2):
            main([*flags, "--layer", str(index)])
            output = json.loads(capsys.readouterr().out)
            assert output["result"] == {"partial": True, "layer": index, "head": None}
            path = Path(output["path"])
            assert path.is_file() and path.name == f"layer-{index}.json"
            assert not list(tmp_path.rglob("sanity.json"))
    assert forwards == list(precompute) and len(rotations) == len(precompute)
    main(flags)
    output = json.loads(capsys.readouterr().out)
    assert output["result"]["passed"]
    assert Path(output["path"]) == path.parents[2] / "sanity.json"
    assert forwards == [1, 0] and len(set(rotations)) == len(rotations) == 2


@torch.no_grad()
def test_interrupted_layer_resumes_each_plant_independently(tmp_path):
    from weight_features import experiments

    cfg = yaml.safe_load(CONFIG.read_text())
    cfg.update(axes=["math", "qa"], eval=4)
    model, panels = tiny_model("initial", "cpu"), fixture(cfg)
    computed = []

    def save(key, fn):
        def work():
            computed.append(key)
            if key == "initial-1-qa-estimator" and computed.count(key) == 1:
                raise TimeoutError
            return fn()

        return shard(tmp_path / f"{key}.json", key, "fixture", work)

    with pytest.raises(TimeoutError):
        experiments.sanity_layer(model, 1, panels, cfg, save)
    assert not (tmp_path / "layer-1.json").exists()
    resumed = experiments.sanity_layer(model, 1, panels, cfg, save)
    assert computed.count("initial-1-math-plant") == 1
    assert computed.count("initial-1-math-estimator") == 1
    assert computed.count("initial-1-qa-plant") == 1
    assert computed.count("initial-1-qa-estimator") == 2
    assert resumed == experiments.sanity_layer(model, 1, panels, cfg, lambda _, f: f())


@torch.no_grad()
@pytest.mark.parametrize("blocked", ["discovery", "replication"])
def test_actual_reference_ceiling_blocks_gaussian_control(blocked, monkeypatch):
    from weight_features import experiments
    from weight_features.data import Panel

    cfg = yaml.safe_load(CONFIG.read_text())
    cfg.update(axes=["qa"], n=50, ref=200, eval=200)
    domains = torch.arange(4).repeat_interleave(64)
    panels = {
        ("content", s): Panel([[j, i // 16, i % 16, 9] for i in range(256)], domains)
        for j, s in enumerate(SPLITS)
    }
    samples = [panels["content", s] for s in SPLITS[:2]]
    assert experiments.achievable_bounds(samples, [None, None], "qa", 50) == (
        0.5,
        0.5,
    )
    native = experiments.project

    def project(model, layer, panel, basis, cfg, head, *, moments=None):
        if panel is samples[0] or panel is samples[1]:
            # Half the signed columns tie the ceiling on one side only.
            x = torch.arange(64).repeat(4) - 31.5
            if panel is panels["content", blocked]:
                x = torch.where(domains == 2, 1.0, -1.0)
            return x[:, None] * basis[:1], None
        return native(model, layer, panel, basis, cfg, head, moments=moments)

    monkeypatch.setattr(experiments, "project", project)
    report = experiments.sanity(tiny("olmo2"), panels, cfg, lambda _, fn: fn())
    assert not report["passed"] and report["undecided"] == ["qa"]
    assert report["estimator_limit"]["qa"] is None
    assert report["estimator_planted"]["qa"]["status"] == "null_at_ceiling"


def test_too_few_real_reference_draws_cannot_certify_step_zero(tmp_path, capsys):
    cfg = yaml.safe_load(CONFIG.read_text())
    cfg.update(axes=["risk"], ref=1)
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(cfg))
    with pytest.raises(SystemExit) as exc:
        main(["sanity", "--config", str(config), "--output", str(tmp_path)])
    assert exc.value.code == 2
    report = json.loads(capsys.readouterr().out)["result"]
    assert report["initial_step"] == 0 and not report["step_zero_certified"]
    assert not report["passed"] and report["estimator_limit"]["risk"] is None


@torch.no_grad()
@pytest.mark.parametrize("axis", ["math", "if"])
def test_insufficient_calibration_fails_sanity_with_valid_discovery(axis):
    from weight_features import experiments
    from weight_features.data import Panel

    cfg = yaml.safe_load(CONFIG.read_text())
    cfg.update(axes=[axis], n=50 if axis == "if" else 24)
    panels = fixture(cfg)
    if axis == "if":
        panels[axis, "calibration"] = Panel([[1]] * 160, templates=torch.arange(40) % 2)
    else:
        # Each half keeps 60 rows but only six have a usable token contrast.
        panels["content", "calibration"] = Panel(
            [[1] if i < 12 else [i] for i in range(120)],
            torch.tensor([0, 0, 2, 2] * 30),
        )
    report = experiments.sanity(
        tiny_model("initial", "cpu"), panels, cfg, lambda key, fn: fn()
    )
    assert not report["passed"] and not report["missing_coverage"]
    assert report["estimator_limit"][axis] is not None
    assert report["planted"][axis] == {
        "status": "insufficient_calibration",
        "separable": False,
        "limit": None,
        "curve": {},
    }


@torch.no_grad()
def test_synthetic_rotation_gate_without_step_zero(tmp_path, monkeypatch, capsys):
    from weight_features import pipeline
    from weight_features.data import digest
    from weight_features.models import layers
    from weight_features.spectral import stiefel, svd

    cfg = yaml.safe_load(CONFIG.read_text())
    cfg.update(initial_step=40000, axes=["math", "risk"])
    config = tmp_path / "synthetic.yaml"
    config.write_text(yaml.safe_dump(cfg))
    original = pipeline.experiments.measure
    seen = []

    def verify(model, index, *args, spectra, **kwargs):
        native = tiny_model("initial", "cpu")
        seed = int(digest([cfg["seed"], "synthetic_null", index])[:15], 16)
        w = layers(native)[index].W_down
        q = stiefel(w.size(1), w.size(1), torch.Generator().manual_seed(seed))
        torch.testing.assert_close(spectra[0].matrix, svd(w @ q).matrix)
        assert torch.equal(layers(model)[index].W_down, w)
        seen.append(index)
        return original(model, index, *args, spectra=spectra, **kwargs)

    monkeypatch.setattr(pipeline.experiments, "measure", verify)
    main(["sanity", "--config", str(config), "--output", str(tmp_path)])
    report = json.loads(capsys.readouterr().out)["result"]
    assert seen == [0, 1] and report["passed"]
    assert report["initial_step"] == 40000 and report["step_zero_certified"] is False
    assert report["global_holm"] and report["estimator_limit"]["math"] is not None

    layer = layers(tiny("smollm3"))[0]
    for head in (None, 0):
        w = layer.W_down if head is None else layer.ov(head)
        rotated = layer.rotated_write(head, 123)
        assert not torch.equal(w, rotated)
        torch.testing.assert_close(rotated @ rotated.T, w @ w.T)
        assert torch.equal(w, layer.W_down if head is None else layer.ov(head))


@pytest.mark.parametrize(
    ("rows", "rank", "expected"),
    [(8192, 410, [50]), (16384, 410, [27, 23]), (2_500_000, 51, [1] * 50)],
)
def test_projection_blocks_bound_live_draws(monkeypatch, rows, rank, expected):
    from types import SimpleNamespace

    from weight_features import experiments

    widths = []

    def fake(model, layer, samples, matrices, cfg, head):
        widths.append(len(matrices))
        return matrices, None

    monkeypatch.setattr(experiments, "coordinates", fake)
    panels = [SimpleNamespace(ids=range(rows))] * 2
    matrices = [torch.eye(rank)] * 50
    assert (
        len(list(experiments.draw_blocks(None, None, panels, matrices, {}, None))) == 50
    )
    assert widths == expected


def test_pilot_preflight_uses_command_and_stage(tmp_path):
    script = Path("scripts/osc_pilot_pythia70m.sbatch")
    contents = script.read_text()
    assert "#SBATCH --account=" not in contents
    from weight_features.pipeline import checkpoint_keys, configure

    pilot = configure(Path("configs/pythia-70m-pilot.yaml"), "sentiment")
    assert checkpoint_keys("sanity", pilot) == ("initial",)
    assert checkpoint_keys("prepare-data", pilot) == ()
    main_config = configure(Path("configs/olmo2-1b.yaml"))
    for command in ("track", "shift", "intervene"):
        assert checkpoint_keys(command, pilot) == ("parent", "step0", "target")
        assert checkpoint_keys(command, main_config) == ("parent", "target")
    assert checkpoint_keys("sanity", main_config) == ("initial",)
    stub = tmp_path / "uv"
    stub.write_text('#!/bin/bash\necho "$@"\n')
    stub.chmod(0o755)

    def run(*args):
        return subprocess.run(
            ["bash", str(script), *args],
            check=True,
            env={
                "WF_PROJECT_DIR": str(tmp_path),
                "WF_CONFIG": "configs/olmo3-7b.yaml",
                "HF_HOME": str(tmp_path),
                "PATH": str(tmp_path) + ":" + os.environ["PATH"],
            },
            text=True,
            capture_output=True,
        ).stdout

    for cmd in ("prepare-data", "associate"):
        assert "--device cpu" in run(cmd)
    assert "--config configs/olmo3-7b.yaml" in run("sanity")
    track = run("track", "sentiment", "2", "--target-revision", "a" * 40)
    assert "--preflight --device cuda" in track
    assert "--stage sentiment --layer 2 --target-revision " + "a" * 40 in track
    assert "--config custom.yaml" in run("track", "--config", "custom.yaml")


def test_exclusions_scopes_answers_and_refusal_boundary(tmp_path):
    from weight_features.data import Exclusions, screened, sequences

    index = Exclusions()
    t = Text()
    index.add({"doc": None, "cluster": None}, [])
    assert not index.matches({}, [])
    index.add({"doc": 0, "source": "A"}, [])
    assert index.matches({"doc": 0}, []) and index.matches(
        {"source": "A", "doc": 0}, []
    )
    assert not index.matches({"source": "B", "doc": 0}, [])
    index.add({"doc": 1}, [])
    assert index.matches({"doc": 1, "source": "B"}, [])
    index.add({}, *sequences({"text": "hello ", "answers": [" yes", " no"]}, t))
    assert index.matches({}, [t.encode("hello")])
    assert not index.matches(
        {}, *sequences({"text": "different", "answers": [" yes", " no"]}, t)
    )
    (tmp_path / "stage-training.jsonl").write_text(
        json.dumps({"text": "other: abcdefghij I cannot fulfill this request."})
    )
    (tmp_path / "benchmarks.jsonl").write_text(
        "\n".join(
            json.dumps({"axis": "risk", "prompts": [p]})
            for p in ["question1: abcdefghij ", "other question "]
        )
    )
    _, _, rows = screened(tmp_path, t)
    assert rows["benchmarks"] == [{"axis": "risk", "prompts": ["other question "]}]


@torch.no_grad()
def test_missing_half_fails_closed():
    from weight_features import causal
    from weight_features.models import layers
    from weight_features.spectral import svd

    cfg = yaml.safe_load(CONFIG.read_text())
    panels = fixture(cfg)
    panels["risk", "replication"].templates[0] = 16
    m = tiny_model("target", "cpu")
    component, status = causal.component(
        m, 1, svd(layers(m)[1].W_down), panels, "risk", cfg
    )
    assert component is None
    assert status == {
        "rank": 0,
        "validated": False,
        "reason": "template missing a split",
    }


def test_pinned_model_pairs_and_stage_isolation(tmp_path, monkeypatch, capsys):
    from weight_features import pipeline

    for path in Path("configs").glob("*.yaml"):
        if path.stem in ("tiny", "datasets", "trajectories", "sources"):
            continue
        cfg = pipeline.configure(path)
        for name in ("parent", "initial", "target", "tokenizer"):
            pipeline.validate_revision(cfg[name])
    pilot = Path("configs/pythia-70m-pilot.yaml")
    cfg = pipeline.configure(pilot, None, "a" * 40, "b" * 40)
    assert "step0" not in cfg
    assert (
        cfg["target"]["repo"]
        == cfg["parent"]["repo"]
        == "EleutherAI/pythia-70m-deduped"
    )
    assert cfg["tokenizer"]["revision"] != "a" * 40
    assert pipeline.configure(pilot, "formality", None, "c" * 40)["step0"]
    with pytest.raises(ValueError, match="40-hex"):
        pipeline.configure(pilot, None, "main", "b" * 40)
    monkeypatch.setattr(pipeline, "resolve_inputs", lambda *a: ({}, None, None, None))
    monkeypatch.setattr(
        pipeline,
        "execute",
        lambda args, cfg, *a, **_: {
            "passed": True,
            "target": cfg["target"]["revision"],
            "step_zero_certified": True,
            "initial_step": 0,
        },
    )

    def run(cmd, rev, *extra):
        main(
            [
                cmd,
                "--config",
                str(pilot),
                "--parent-revision",
                "a" * 40,
                "--target-revision",
                rev,
                "--output",
                str(tmp_path),
                *extra,
            ]
        )
        return json.loads(capsys.readouterr().out)["path"]

    first = Path(run("sanity", "b" * 40, "--layer", "0"))
    second = Path(run("sanity", "c" * 40, "--stage", "sentiment", "--layer", "5"))
    assert first.parent == second.parent and first != second
    with pytest.raises(ValueError, match="pass sanity"):
        run("track", "b" * 40)
    shared = run("sanity", "b" * 40)
    assert Path(shared).parent == first.parents[2]
    assert run("track", "b" * 40) != run("track", "c" * 40)
    for command in ("track", "shift", "intervene"):
        run(command, "c" * 40, "--stage", "toxicity", "--layer", "3")
    gpu = run("sanity", "b" * 40, "--device", "cuda")
    assert run("sanity", "c" * 40, "--device", "cuda:0") == gpu != shared


@torch.no_grad()
def test_tiny_pilot_attribute_triad(tmp_path, capsys):
    cfg = yaml.safe_load(CONFIG.read_text())
    triad = yaml.safe_load(Path("configs/pythia-70m-pilot.yaml").read_text())["triad"]
    cfg.update(axes=[*CONTENT, *triad], triad=triad, ref=4, eval=4, controls=1)
    config = tmp_path / "pilot.yaml"
    config.write_text(yaml.safe_dump(cfg))
    main(["intervene", "--config", str(config), "--output", str(tmp_path)])
    report = json.loads(capsys.readouterr().out)["result"]
    assert report["columns"] == [*triad, "fluency", "code", *GUARDS]
    assert set(report["fit"]) == set(triad)
