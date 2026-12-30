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
    assert (
        summary["result"]["layer_zero_max"] == 0
        and summary["result"]["detection_limit"] is not None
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
                "coverage",
                "plant",
            }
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

    def freeze(model, index, spec, panels, name, cfg):
        i = cfg["triad"].index(name)
        q = spec.u[:, i : i + 1]
        return Component(q, q.T @ spec.matrix, 1.0), {"rank": 1, "validated": True}

    monkeypatch.setattr(causal, "component", freeze)
    report = causal.intervene(
        parent, current, 1, fixture(cfg), cfg, causal.fixture_score
    )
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
