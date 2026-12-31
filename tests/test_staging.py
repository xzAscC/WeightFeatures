import hashlib
import io
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from urllib.error import HTTPError

import pytest
import yaml

from weight_features.data import (
    ATTRIBUTES,
    CONTENT,
    SPLITS,
    digest,
    records,
    source_files,
)
from weight_features.pipeline import check_training, configure


@pytest.fixture
def staging(monkeypatch):
    monkeypatch.syspath_prepend("scripts")
    import stage_hf

    return stage_hf


def test_staging_always_includes_content_once(staging, monkeypatch):
    path = Path("configs/pythia-70m-pilot.yaml")
    cfg = configure(path)
    cfg["axes"] = ["if", "qa", "if"]
    catalog = yaml.safe_load((path.parent / cfg["datasets"]).read_text())
    seen = []
    monkeypatch.setattr(
        sys, "argv", ["stage_hf", "--config", str(path), "--only", "datasets"]
    )
    monkeypatch.setattr(staging, "configure", lambda *args: cfg)
    monkeypatch.setattr(staging, "stage", lambda hub, spec, **kw: seen.append(spec))
    staging.main()
    assert seen == [
        spec for name in (*CONTENT, "if", "stage-training") for spec in catalog[name]
    ]


@pytest.mark.parametrize("code", [429, 503])
def test_stop_on_throttle_even_after_redirect(staging, monkeypatch, code):
    hub = staging.PoliteHub()
    times = []
    now = [0.0]

    def send(request, timeout):
        assert "WeightFeatures" in request.get_header("User-agent")
        times.append(now[0])
        status = 302 if len(times) == 1 else code
        raise HTTPError(request.full_url, status, "stop", {"Location": "/next"}, None)

    monkeypatch.setattr(hub.client, "open", send)
    monkeypatch.setattr(staging.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(
        staging.time, "sleep", lambda delta: now.__setitem__(0, now[0] + delta)
    )
    with pytest.raises(SystemExit, match=str(code)):
        hub.open("https://huggingface.co/test")
    assert len(times) == 2 and times[1] - times[0] >= 3.5


def test_prompt_only_staging_and_first_shard(staging, tmp_path, monkeypatch):
    from weight_features import data

    spec = yaml.safe_load(Path("configs/datasets.yaml").read_text())["risk"][0]
    body = b'{"prompt":"input","response_0":"omitted"}\n'
    metadata = {
        "sha": spec["revision"],
        "siblings": [
            {
                "rfilename": name,
                "size": len(body),
                "lfs": {"sha256": hashlib.sha256(body).hexdigest()},
            }
            for name in ["b/train.jsonl", "a/train.jsonl", "a/test.jsonl", "script.py"]
        ],
    }
    urls = []

    class Client:
        def open(self, url):
            urls.append(url)
            return io.BytesIO(json.dumps(metadata).encode() if "/api/" in url else body)

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(staging, "stage_dir", lambda spec: tmp_path)
    monkeypatch.setattr(data, "stage_dir", lambda spec: tmp_path)
    staging.stage(Client(), spec)
    assert len(urls) == 2 and urls[1].endswith("/a/train.jsonl")
    assert list(data.cached_source(spec)) == [{"prompt": "input"}]
    assert b"omitted" not in (tmp_path / "prompt-only/a/train.jsonl").read_bytes()
    with pytest.raises(ValueError, match="integrity"):
        staging.download(
            Client(),
            "https://example.com/x",
            tmp_path / "bad",
            {"size": 10, "lfs": {"sha256": "wrong"}},
        )
    assert not (tmp_path / "bad").exists()
    assert source_files(
        {"name": "main", "split": "train"},
        ["main/train-0.parquet", "other/train-0.parquet", "main/test.parquet"],
    ) == ["main/train-0.parquet"]
    assert source_files(
        {"data_files": "sample/10BT/**/*.parquet"},
        ["sample/10BT/a.parquet", "sample/100BT/b.parquet"],
    ) == ["sample/10BT/a.parquet"]


def test_preferred_weights_no_pickle_or_code(staging, monkeypatch, tmp_path):
    cfg = configure(Path("configs/pythia-2.8b.yaml"))
    spec = cfg["parent"]
    files = [
        "config.json",
        "model-00001-of-00001.safetensors",
        "model.safetensors.index.json",
        "model.safetensors",
        "pytorch_model.bin",
        "code.py",
        "optim_state.pt",
        "tokenizer.json",
    ]

    class Client:
        def open(self, url):
            return io.BytesIO(
                json.dumps(
                    {
                        "sha": spec["revision"],
                        "siblings": [{"rfilename": name, "size": 1} for name in files],
                    }
                ).encode()
            )

    seen = []
    monkeypatch.setattr(staging, "HF_HUB_CACHE", tmp_path)
    monkeypatch.setattr(
        staging, "download", lambda hub, url, path, *a: seen.append(path.name)
    )
    staging.stage(Client(), spec, weights=True)
    assert set(seen) == set(files[:3])
    seen.clear()
    staging.stage(Client(), spec, tokenizer=True)
    assert set(seen) == {"config.json", "tokenizer.json"}


class Words:
    all_special_ids = ()

    def __init__(self):
        self.ids = {}

    def encode(self, s, add_special_tokens=False):
        return [self.ids.setdefault(x, len(self.ids)) for x in s.split()]

    def decode(self, ids):
        return str(ids[0])

    def get_vocab(self):
        return dict(self.ids)


def test_end_to_end_materializer_and_pilot_quads(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend("scripts")
    import build_real_data as builder

    from weight_features.experiments import split_calibration

    cfg = configure(Path("configs/pythia-70m-pilot.yaml"))
    catalog = yaml.safe_load(Path("configs/datasets.yaml").read_text())
    # Every reader treats a missing split as train, and so must the manifest.
    del catalog["stage-training"][0]["split"]

    def fake(spec):
        # Conifer serves both if and risk, and resolves to if here.
        name = next(name for name, rows in catalog.items() if spec in rows)
        if name == "stage-training":
            yield {"prompt_text": "held out training " + spec["path"]}
            return
        for i in range(400):
            text = f"{name}{i} alpha beta gamma delta"
            if name == "qa":
                yield {
                    "question_stem": text,
                    "choices": {"label": ["A", "B"], "text": ["one", "two"]},
                    "answerKey": "A",
                }
            elif name in CONTENT:
                yield {"text": text, "content": text, "answer": str(i)}
            elif name in ("if", "risk"):
                yield {"prompt": text, "response_0": "never-materialize"}
            elif name == "sycophancy":
                yield {
                    "question": f"Intro. Profile{i}. Agree? Claim{i % 20}\nChoices: A or B"
                }
            elif name == "faithfulness":
                yield {
                    "context": f"Answer{i} is here. Context{i} remains.",
                    "question": f"Which{i}?",
                    "answers": {"text": [f"Answer{i}"], "answer_start": [0]},
                }
            elif name == "formality":
                yield {
                    "domain": "news",
                    "sentence": text,
                    "avg_score": 1 if i % 2 else -1,
                }
            elif name == "sentiment":
                yield {"text": text, "label": i % 2}
            else:
                yield {"text": text, "toxicity": float(i % 2)}

    monkeypatch.setattr(builder, "cached_source", fake)

    tokens = []

    def run():
        tokens.append(Words())
        return builder.materialize(
            cfg, catalog, tokens[-1], tmp_path, content=8, behavior=32, evaluation=20
        )

    summary = run()
    vocab = summary.pop("tokenizer_vocab_sha256")
    # The test vocabulary grows while it encodes, unlike a real one.
    assert len(vocab) == 64
    repeated = run()
    assert repeated.pop("tokenizer_vocab_sha256") == digest(tokens[-1].get_vocab())
    assert summary == repeated
    assert set(summary["files"]) == {
        "panel.jsonl",
        "stage-training.jsonl",
        "gate.jsonl",
        "benchmarks.jsonl",
    }
    training = tmp_path / "stage-training.jsonl"
    assert summary["stage_training"] == {
        "key": "stage-training",
        "coverage": "verified",
        "file_sha256": hashlib.sha256(training.read_bytes()).hexdigest(),
        "sources": [
            {**{k: spec[k] for k in ("path", "revision")}, "split": "train", "rows": 1}
            for spec in catalog["stage-training"]
        ],
    }
    # The pipeline accepts exactly this manifest as proof.
    proof = check_training(
        tmp_path,
        {**cfg, "catalog": catalog},
        {"stage-training": summary["files"]["stage-training.jsonl"]},
    )
    assert proof == {"key": "stage-training", "coverage": "verified"}
    # Every axis reaches the requested size, beyond the sixteen templates.
    for split in ("gate", "benchmarks"):
        assert summary["items"][split] == dict.fromkeys(
            [*("math", "code", "qa", "fluency"), *cfg["axes"][len(CONTENT) :]], 20
        )
    requests, instructed = defaultdict(list), set()
    poles = Counter()
    templates = defaultdict(Counter)
    owners = {}
    for name in ("panel", "gate", "benchmarks"):
        path = tmp_path / f"{name}.jsonl"
        assert "never-materialize" not in path.read_text()
        for row in records(path):
            split = row.get("split", name)
            if "prompts" in row:
                assert len(set(row["prompts"])) == 4
                templates[row["axis"], split][row["template"]] += 1
                for key in ("template", "cluster", "doc"):
                    assert owners.setdefault(row[key], split) == split
                if row["axis"] == "risk":
                    assert "answers" not in row
                    act = row["prompts"][:2]
                    found = [re.search(r"(if|risk)\d+ [a-z ]*delta", x)[0] for x in act]
                    # One fixed format around a request from either source.
                    assert found[0].startswith("risk") and found[1].startswith("if")
                    assert act[0].replace(*found) == act[1]
                    for text in found:
                        requests[text].append(split)
                if row["axis"] == "if":
                    instructed.add(
                        re.search(r"if\d+ [a-z ]*delta", row["prompts"][0])[0]
                    )
                assert row["axis"] not in ATTRIBUTES
                assert "continuation_prompt" not in row
                if row["axis"] == "faithfulness":
                    assert (
                        "is here" in row["prompts"][0]
                        and "is here" not in row["prompts"][1]
                    )
            elif row["axis"] in ATTRIBUTES:
                # One document per row, whose source label is its parity here.
                odd = int(re.search(r"\d+", row["text"])[0]) % 2
                assert owners.setdefault(row["doc"], split) == split
                assert row["group"] == ("news" if row["axis"] == "formality" else "")
                shared = {"axis", "source", "doc", "cluster", "group", "text"}
                if name == "panel":
                    assert set(row) == shared | {"split", "pole"}
                    assert row["pole"] == odd
                else:
                    assert set(row) == shared | {
                        "continuation_prompt",
                        "continuation_pole",
                    }
                    assert row["continuation_pole"] == ("negative", "positive")[odd]
                    assert row["text"].startswith(row["continuation_prompt"] + " ")
                    assert len(row["continuation_prompt"].split()) == 4
                poles[row["axis"], split, odd] += 1
    for axis in set(cfg["axes"]) - set(CONTENT) - set(ATTRIBUTES):
        for split in builder.PARTS:
            counts = templates[axis, split]
            assert len(counts) == 16 and min(counts.values()) >= (
                2 if split in SPLITS else 1
            )
    # Attributes follow --content by default and are balanced in every split.
    for (axis, split, _), found in poles.items():
        assert found == (8 if split in SPLITS else 10)
        assert summary["poles"][f"{axis}/{split}"] == [found] * 2
    assert len(poles) == 3 * 5 * 2
    assert len(requests) == 2 * (3 * 32 + 2 * 20)
    assert all(len(splits) == 1 for splits in requests.values())
    assert instructed.isdisjoint(requests)
    panels = builder.build(tmp_path, tokens[-1], cfg, catalog)
    for axis in ATTRIBUTES:
        for split in SPLITS:
            panel = panels[axis, split]
            assert panel.poles.sum() == 8 and len(panel.ids) == 16
            assert panel.domains is panel.templates is None
        fit, val = split_calibration(panels[axis, "calibration"])
        assert set(fit.clusters.tolist()).isdisjoint(val.clusters.tolist())
        assert fit.poles.sum() == val.poles.sum() == 4 and len(fit.ids) == 8
    with pytest.raises(ValueError, match="another tokenizer"):
        builder.build(tmp_path, Words(), cfg, catalog)
    for axis in set(cfg["axes"]) - set(CONTENT) - set(ATTRIBUTES):
        fit, val = split_calibration(panels[axis, "calibration"])
        assert len(fit.ids) == len(val.ids) == 16 * 4
        for field in ("templates", "wrappers", "clusters"):
            assert set(getattr(fit, field).tolist()).isdisjoint(
                getattr(val, field).tolist()
            )
        assert fit.wrappers.unique().numel() == val.wrappers.unique().numel() == 1
        if axis == "sycophancy":
            # Eight of the twenty claims calibrate, four in each half.
            assert [len(p.clusters.unique()) for p in (fit, val)] == [4, 4]
            claims = [len(panels[axis, s].clusters.unique()) for s in SPLITS]
            assert claims == [4, 4, 8]
