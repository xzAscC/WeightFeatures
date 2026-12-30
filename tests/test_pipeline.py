import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import yaml
from test_models import tiny

from weight_features.data import CONTENT, SPLITS, build, fixture
from weight_features.experiments import measure, shift
from weight_features.pipeline import atomic, main, shard, tiny_model

CONFIG = Path("configs/tiny.yaml")


def test_cli_numerical_run_and_resume(tmp_path, capsys):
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
    assert summary["result"]["passed"]
    assert summary["result"]["layer_zero_max"] == 0 and all(
        v is not None for v in summary["result"]["detection_limit"].values()
    )
    previous = path.stat().st_mtime_ns
    main(["sanity", *flags])
    assert path.stat().st_mtime_ns == previous
    capsys.readouterr()
    for cmd in ("prepare-data", "track", "shift", "associate", "intervene"):
        main([cmd, *flags])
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
        elif cmd == "shift":
            assert obj["result"]["max_error"] < 1e-6
        elif cmd == "intervene":
            assert len(obj["result"]["gate"]["eligible"]) == 5
        elif cmd == "associate":
            assert obj["result"]["status"] == "estimated"
    assert all(f.suffix == ".json" for f in tmp_path.rglob("*") if f.is_file())


@torch.no_grad()
@pytest.mark.parametrize("kind", ["mlp", "ov"])
@pytest.mark.parametrize("architecture", ["olmo3", "gpt_neox"])
def test_replay_with_native_masks(architecture, kind):
    cfg = yaml.safe_load(CONFIG.read_text())
    inputs = fixture(cfg)["content", "replication"]
    model = tiny(architecture)
    other = tiny(architecture)
    result = shift(model, other, 0, inputs, cfg, kind)
    assert result["max_error"] < 2e-6
    assert len(result["orderings"]) == 4


@torch.no_grad()
def test_axis_independence_actual_hooks():
    cfg = yaml.safe_load(CONFIG.read_text())
    cfg.update(ref=3, eval=3, axes=["math", "if"])
    model = tiny_model("initial", "cpu")

    def scores():
        result, _ = measure(model, 1, fixture(cfg), cfg, head=0, sanity=True)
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
    assert len(specs) == 13 and all(len(x["revision"]) == 40 for x in specs)
    cfg = yaml.safe_load(Path("configs/pythia-70m-pilot.yaml").read_text())
    assert len(cfg["stages"]) == 3
    for stage in cfg["stages"].values():
        assert stage["step0"]["revision"] != stage["target"]["revision"]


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
        assert len(row) == 5 and set(row["code"]) == {"full", "within"}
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
    monkeypatch.setattr(pipeline, "execute", lambda *args: {"passed": True})
    flags = ["--config", str(config), "--output", str(tmp_path)]
    main(["sanity", *flags])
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
        {"text": "abcd", "answers": ["efghijklm", "foil"]},
    ]
    write("gate", [*blocked, {"text": "screen", "template": "G"}])
    write(
        "benchmarks",
        [
            *blocked,
            {
                "text": "abcd",
                "answers": ["123456789", "ABCDEFGHIJKLM"],
                "template": "B",
            },
            {"axis": "risk", "prompts": ["risk "], "answers": list(REFUSAL)},
        ],
    )
    exclusion, _, items = screened(tmp_path, Text())
    assert len(items["gate"]) == 1 and len(items["benchmarks"]) == 2
    for text in ["123456789", "zabcd123456789x", "ABCDEFGHIJKLMx", "risk"]:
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

    def check(rows):
        records = [dict(source="s", doc=i, cluster=i, **r) for i, r in enumerate(rows)]
        (tmp_path / "panel.jsonl").write_text("\n".join(map(json.dumps, records)))
        with pytest.raises(ValueError, match="leakage"):
            build(tmp_path, Text(), cfg, catalog)

    a = {
        "axis": "if",
        "split": "discovery",
        "prompts": list("abcd"),
        "positions": [0] * 4,
        "template": "t",
    }
    check([{**a, "template": "bench"}])
    check([a, {**a, "axis": "risk", "split": "replication", "prompts": list("efgh")}])
    monkeypatch.setattr(data, "read_position", lambda *a, **kw: 2)
    check([{"axis": "math", "text": "XYZ" + s, "split": s} for s in SPLITS[:2]])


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
    cfg.update(axes=["if"], layer=1)
    model = tiny_model("initial", "cpu")
    report = experiments.sanity(model, fixture(cfg), cfg, lambda key, fn: fn(), head=0)
    assert report["head"] == 0 and report["layer0_identity"] is None
    assert len(report["planted"]["if"]["curve"]) == 5
    row = experiments.track(model, model, 1, fixture(cfg), cfg, 0)["axes"]["if"]
    assert row["update"] == {"rank": 0, "status": "no update"}
    assert len(row["plant"]["curve"]) == 5


def test_projection_blocks_bound_live_draws(monkeypatch):
    from types import SimpleNamespace

    from weight_features import experiments

    widths = []

    def fake(model, layer, samples, matrices, cfg, head):
        widths.append(len(matrices))
        return matrices, None

    monkeypatch.setattr(experiments, "coordinates", fake)
    panels = [SimpleNamespace(ids=range(2_500_000))] * 2
    matrices = [torch.eye(51)] * 50
    assert (
        len(list(experiments.draw_blocks(None, None, panels, matrices, {}, None))) == 50
    )
    assert max(widths) == 1


def test_pilot_preflight_uses_command_and_stage(tmp_path):
    script = Path("scripts/osc_pilot_pythia70m.sbatch")
    contents = script.read_text()
    assert "#SBATCH --account=" not in contents
    assert 'config.update(config["stages"][sys.argv[1]])' in contents
    assert '"initial", "parent", "step0", "target"' in contents
    data = tmp_path / "data/raw"
    data.mkdir(parents=True)
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/pythia-70m-pilot.yaml").touch()
    # Stub uv, so this exercises only shell preflight, even on a GPU host.
    stub = tmp_path / "uv"
    stub.write_text('#!/bin/bash\necho "$@"\n')
    stub.chmod(0o755)

    def run(command):
        return subprocess.run(
            ["bash", str(script), command, "sentiment"],
            check=False,
            env={
                "WF_PROJECT_DIR": str(tmp_path),
                "HF_HOME": str(tmp_path),
                "PATH": str(tmp_path) + ":" + os.environ["PATH"],
            },
            text=True,
            capture_output=True,
        )

    assert run("associate").returncode != 0
    (data / "trajectory.jsonl").write_text("{}")
    assert run("associate").returncode == 0
    assert run("track").returncode != 0
    for file in ("panel", "benchmarks", "stage-training"):
        (data / (file + ".jsonl")).write_text("{}")
    track = run("track")
    assert track.returncode == 0 and "python - sentiment" in track.stdout
    assert run("intervene").returncode != 0
    (data / "gate.jsonl").write_text("{}")
    assert run("intervene").returncode == 0
