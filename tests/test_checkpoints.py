"""Revisions, weight formats, precision and placement of released checkpoints."""

import copy
import hashlib
import json
import os
import pickle
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml
from test_models import tiny

from weight_features import experiments, models, pipeline, spectral
from weight_features.capture import read_position
from weight_features.data import CONTENT, digest, fixture
from weight_features.models import (
    Slot,
    balanced,
    check_step,
    layers,
    load_checkpoint,
    parameter_count,
    snapshot,
    stored_write,
    verify_parent,
    weight_files,
)
from weight_features.pipeline import configure, main, tiny_model
from weight_features.spectral import spacing, sqnr, stiefel, svd

PILOT = Path("configs/pythia-70m-pilot.yaml")
CONFIGS = sorted(
    p
    for p in Path("configs").glob("*.yaml")
    if p.stem not in ("datasets", "trajectories", "sources")
)
A, B = "a" * 40, "b" * 40


@pytest.fixture
def staging(monkeypatch):
    monkeypatch.syspath_prepend("scripts")
    import stage_hf

    return stage_hf


@pytest.mark.parametrize("step", [None, True, False, -1, 1.0, "0", 53000])
def test_audited_repositories_need_a_valid_integer_step(step):
    for repo in ("EleutherAI/pythia-2.8b", "EleutherAI/pythia-12b"):
        if step == 53000 and repo.endswith("12b"):
            continue
        with pytest.raises(ValueError, match="step"):
            check_step(repo, step)
        with pytest.raises(ValueError, match="step"):
            snapshot(repo, A, step)
    if step != 53000:
        for size in ("1b", "2.8b", "12b"):
            with pytest.raises(ValueError, match="step"):
                check_step(f"EleutherAI/pythia-{size}-deduped", step)


def test_corrupt_steps_and_outliers_are_scoped_to_their_run():
    for step in (50000, 58000):
        with pytest.raises(ValueError, match="corrupt"):
            check_step("EleutherAI/pythia-12b", step, weights_only=True)
        # The deduplicated run is a different upload with its own files.
        check_step("EleutherAI/pythia-12b-deduped", step)
    for step in models.LOSS_OUTLIERS:
        with pytest.raises(ValueError, match="outlier"):
            check_step("EleutherAI/pythia-12b", step)
        check_step("EleutherAI/pythia-12b", step, weights_only=True)
    check_step("EleutherAI/pythia-12b", 0)
    check_step("local/model", None)
    for bad in (True, -1, 1.5):
        with pytest.raises(ValueError, match="nonnegative integer"):
            check_step("local/model", bad)


def test_revision_overrides_drop_the_step_they_do_not_describe():
    path = Path("configs/pythia-12b.yaml")
    base = configure(path)
    assert (base["parent"]["step"], base["target"]["step"]) == (0, 143000)
    moved = configure(path, None, None, B)
    assert moved["target"] == {"repo": "EleutherAI/pythia-12b", "revision": B}
    assert moved["parent"] == base["parent"]
    # Without its step the audit cannot tell a corrupt upload from a good one.
    with pytest.raises(ValueError, match="missing or corrupt"):
        snapshot(**moved["target"])
    stated = configure(path, None, A, B, 1000, 58000)
    assert (stated["parent"]["step"], stated["target"]["step"]) == (1000, 58000)
    with pytest.raises(ValueError, match="corrupt"):
        snapshot(**stated["target"])
    same = configure(path, None, None, base["target"]["revision"])
    assert same["target"] == base["target"]
    # The tokenizer keeps describing the revision it was read from.
    assert moved["tokenizer"]["step"] == stated["tokenizer"]["step"] == 0
    with pytest.raises(ValueError, match="step override"):
        configure(path, target_step=5)


def test_step_options_reach_the_configuration(monkeypatch, staging, tmp_path):
    seen = []

    def spy(*args, **kwargs):
        seen.append(args[1:])
        raise RuntimeError("configured")

    flags = ["--parent-revision", A, "--target-revision", B]
    flags += ["--parent-step", "1000", "--target-step", "2000"]
    config = ["--config", "configs/pythia-12b.yaml"]
    monkeypatch.setattr(pipeline, "configure", spy)
    monkeypatch.setattr(staging, "configure", spy)
    with pytest.raises(RuntimeError):
        main(["track", *config, *flags])
    monkeypatch.setattr(sys, "argv", ["stage_hf", *config, *flags])
    with pytest.raises(RuntimeError):
        staging.main()
    assert seen == [(None, A, B, 1000, 2000)] * 2


def test_weights_only_checkpoints_never_run_forward(tmp_path):
    cfg = yaml.safe_load(Path("configs/pythia-12b.yaml").read_text())
    cfg["target"].update(step=36000, weights_only=True)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg))
    flags = ["--config", str(path), "--output", str(tmp_path)]
    for command in ("track", "shift", "intervene"):
        with pytest.raises(ValueError, match="weights-only target"):
            main([command, *flags])
    with pytest.raises(ValueError, match="weights-only"):
        load_checkpoint(cfg["target"])
    cfg["initial"]["weights_only"] = True
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="weights-only initial"):
        main(["sanity", *flags])
    # The rows of a shared transplant are loaded too.
    pilot = yaml.safe_load(PILOT.read_text())
    pilot["stages"]["toxicity"]["target"]["weights_only"] = True
    path.write_text(yaml.safe_dump(pilot))
    with pytest.raises(ValueError, match="weights-only toxicity/target"):
        main(["intervene", "--mode", "transplant", "--shared-transplant", *flags])


def saved(root, *, dtype=torch.bfloat16, shard="12KB", depth=2):
    model = tiny("gpt_neox", depth=depth)
    shutil.rmtree(root, ignore_errors=True)
    model.to(dtype).save_pretrained(root, max_shard_size=shard)
    return model


def test_indexed_weights_need_every_shard(tmp_path):
    saved(tmp_path)
    index = tmp_path / "model.safetensors.index.json"
    chart = json.loads(index.read_text())
    files = weight_files(tmp_path, "local/model")
    assert files[0] == index and len(files) > 3
    lost = files[2].name
    chart["weight_map"] = {k: v for k, v in chart["weight_map"].items() if v != lost}
    index.write_text(json.dumps(chart))
    with pytest.raises(FileNotFoundError, match="incomplete shards"):
        weight_files(tmp_path, "local/model")
    index.unlink()
    # One file is a complete upload of the deduplicated final checkpoint. The
    # other run has single files that were overwritten by the final weights.
    single = [tmp_path / "model.safetensors"]
    assert weight_files(tmp_path, "EleutherAI/pythia-2.8b-deduped") == single
    for repo in ("EleutherAI/pythia-2.8b", "EleutherAI/pythia-12b"):
        with pytest.raises(ValueError, match="verified shards"):
            weight_files(tmp_path, repo)


def pickled(root, model, *, shards=3):
    """Publish a model as the early Pythia revisions do."""
    root.mkdir(parents=True, exist_ok=True)
    model.config.save_pretrained(root)
    state = {k: v.clone() for k, v in model.state_dict().items()}
    # Old uploads contain mask buffers that current code ignores. The value is
    # out of range for FP16 and was published as -inf.
    dtype = next(model.parameters()).dtype
    mask = torch.tensor(-1e9).to(dtype)
    assert torch.isinf(mask) == (dtype == torch.float16)
    state["gpt_neox.layers.0.attention.masked_bias"] = mask
    if shards is None:
        torch.save(state, root / "pytorch_model.bin")
        return state
    chart = {}
    for i in range(shards):
        name = f"pytorch_model-{i + 1:05d}-of-{shards:05d}.bin"
        part = dict(list(state.items())[i::shards])
        torch.save(part, root / name)
        chart.update(dict.fromkeys(part, name))
    index = {"metadata": {"total_size": 1}, "weight_map": chart}
    (root / "pytorch_model.bin.index.json").write_text(json.dumps(index))
    return state


@torch.no_grad()
@pytest.mark.parametrize("shards", [3, None])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_pickled_shards_become_loadable_safetensors(staging, tmp_path, shards, dtype):
    repo, root = "local/model", tmp_path / "models--local--model" / "snapshots" / A
    model = tiny("gpt_neox", depth=2).to(dtype)
    state = pickled(root, model, shards=shards)
    assert not staging.converted(root, repo)
    staging.convert(root, repo)
    assert staging.converted(root, repo) and not list(root.glob("*.partial"))
    record = json.loads((root / "conversion.json").read_text())
    for source, row in record.items():
        assert row["sha256"] == hashlib.sha256((root / source).read_bytes()).hexdigest()
        assert row["file"].endswith(".safetensors")
    assert (root / "model.safetensors.index.json").is_file() == (shards is not None)
    owners = models.tensors(root, repo)
    assert owners.keys() == state.keys()
    assert parameter_count(root, repo) == sum(v.numel() for v in state.values())
    spec = {"repo": repo, "revision": A}
    loaded = load_checkpoint(spec, cache=tmp_path)
    assert next(loaded.parameters()).dtype == torch.float32
    for name, value in loaded.state_dict().items():
        assert torch.equal(value, state[name].float())
    # The published precision survives for the rounding test.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(models, "snapshot", lambda repo, revision: root)
        write = stored_write(spec, 1)
    assert write.dtype == dtype
    assert torch.equal(write, layers(model)[1].down.weight)


def test_conversion_runs_no_pickled_code_and_checks_its_index(staging, tmp_path):
    class Payload:
        def __reduce__(self):
            return Path.touch, (tmp_path / "executed",)

    model = tiny("gpt_neox")
    root = tmp_path / "evil"
    pickled(root, model)
    first = root / "pytorch_model-00001-of-00003.bin"
    first.write_bytes(pickle.dumps({"weight": Payload()}))
    with pytest.raises(pickle.UnpicklingError):
        staging.convert(root, "local/model")
    torch.save({"weight": Payload()}, first)
    with pytest.raises(pickle.UnpicklingError):
        staging.convert(root, "local/model")
    assert not (tmp_path / "executed").exists()

    def broken(change, error, match):
        shutil.rmtree(root)
        pickled(root, model)
        change()
        with pytest.raises(error, match=match):
            staging.convert(root, "local/model")
        # Without the index the loader finds no complete checkpoint.
        assert not staging.converted(root, "local/model")
        assert not (root / "model.safetensors.index.json").exists()
        assert not list(root.glob("*.partial"))

    index = root / "pytorch_model.bin.index.json"
    last = root / "pytorch_model-00003-of-00003.bin"

    def drop_shard():
        chart = json.loads(index.read_text())
        names = {k: v for k, v in chart["weight_map"].items() if v != last.name}
        index.write_text(json.dumps({"weight_map": names}))

    def drop_tensor():
        state = torch.load(last, weights_only=True)
        state.popitem()
        torch.save(state, last)

    def nonfinite():
        state = torch.load(last, weights_only=True)
        name = next(k for k, v in state.items() if v.ndim == 2)
        state[name][0, 0] = torch.nan
        torch.save(state, last)

    def outside():
        text = index.read_text().replace(last.name, "../" + last.name)
        index.write_text(text)

    broken(drop_shard, FileNotFoundError, "incomplete shards")
    broken(drop_tensor, ValueError, "tensors of its index")
    broken(nonfinite, FloatingPointError, "weight")
    broken(outside, ValueError, "pickled index")


@torch.no_grad()
def test_only_the_negative_infinite_causal_mask_may_be_nonfinite(staging, tmp_path):
    mask = "gpt_neox.layers.0.attention.masked_bias"
    cases = [(mask, -torch.inf, True), ("h.0.attn.masked_bias", -torch.inf, True)]
    cases += [(mask, bad, False) for bad in (torch.inf, torch.nan)]
    cases += [
        (name, -torch.inf, False)
        for name in (
            "gpt_neox.layers.0.attention.bias",
            "gpt_neox.layers.0.attention.dense.bias",
            "gpt_neox.layers.0.mlp.dense_4h_to_h.weight",
            "masked_bias",
        )
    ]
    for i, (name, value, accepted) in enumerate(cases):
        root = tmp_path / str(i)
        root.mkdir()
        state = {"w": torch.ones(2), name: torch.tensor([value], dtype=torch.float16)}
        torch.save(state, root / "pytorch_model.bin")
        if accepted:
            staging.convert(root, "local/model")
            assert staging.converted(root, "local/model")
        else:
            with pytest.raises(FloatingPointError, match=name):
                staging.convert(root, "local/model")


@torch.no_grad()
def test_changed_conversions_are_found_and_repeated(staging, tmp_path, monkeypatch):
    from safetensors.torch import load_file, save_file

    repo = "local/model"
    pickled(tmp_path, tiny("gpt_neox", depth=2))
    staging.convert(tmp_path, repo)
    spec = {"repo": repo, "revision": A}
    monkeypatch.setattr(pipeline, "snapshot", lambda **spec: tmp_path)
    clean = pipeline.weight_identity(spec)
    shard = tmp_path / "model-00001-of-00003.safetensors"
    assert clean["files"][shard.name] == shard.stat().st_size
    assert len(clean["files"]) == 4 and clean["conversion"]
    index = tmp_path / "model.safetensors.index.json"
    record = tmp_path / "conversion.json"

    def edit_weight():
        state = load_file(shard)
        next(v for v in state.values() if v.ndim == 2)[0, 0] += 1
        save_file(state, shard, metadata={"format": "pt"})

    def edit_source():
        source = tmp_path / "pytorch_model-00002-of-00003.bin"
        data = bytearray(source.read_bytes())
        data[len(data) // 2] ^= 1
        source.write_bytes(data)

    def rewrite(path, change):
        data = json.loads(path.read_text())
        change(data)
        path.write_text(json.dumps(data))

    for change in (
        edit_weight,
        edit_source,
        shard.unlink,
        index.unlink,
        record.unlink,
        lambda: record.write_text("{"),
        lambda: rewrite(record, lambda x: x.popitem()),
        lambda: rewrite(record, lambda x: next(iter(x.values())).pop("sha256")),
        lambda: rewrite(index, lambda x: x["weight_map"].popitem()),
    ):
        backup = {p: p.read_bytes() for p in tmp_path.iterdir()}
        assert staging.converted(tmp_path, repo)
        change()
        assert not staging.converted(tmp_path, repo)
        for path, data in backup.items():
            path.write_bytes(data)
    # Weights of the same size and shape still give another fingerprint, because
    # the new record states another hash.
    source = tmp_path / "pytorch_model-00001-of-00003.bin"
    state = torch.load(source, weights_only=True)
    next(v for v in state.values() if v.ndim == 2)[0, 0] += 1
    torch.save(state, source)
    staging.convert(tmp_path, repo)
    changed = pipeline.weight_identity(spec)
    assert changed["files"] == clean["files"]
    assert changed["conversion"] != clean["conversion"]


class Hub:
    """Serve one repository per name with verified metadata."""

    def __init__(self, repos):
        self.repos, self.urls = repos, []

    def open(self, url):
        import io

        self.urls.append(url)
        for (repo, rev), root in self.repos.items():
            if f"/{repo}/revision/{rev}" in url:
                rows = []
                for path in sorted(root.iterdir()):
                    data = path.read_bytes()
                    info = {"sha256": hashlib.sha256(data).hexdigest()}
                    rows.append(
                        {"rfilename": path.name, "size": len(data), "lfs": info}
                    )
                return io.BytesIO(json.dumps({"sha": rev, "siblings": rows}).encode())
            if f"/{repo}/resolve/{rev}/" in url:
                return io.BytesIO((root / url.rsplit("/", 1)[1]).read_bytes())
        raise AssertionError(url)


@torch.no_grad()
def test_staging_converts_a_pickled_revision_once(staging, tmp_path, monkeypatch):
    remote, cache = tmp_path / "remote", tmp_path / "cache"
    state = pickled(remote, tiny("gpt_neox", depth=2).half())
    # This file was overwritten by the final model and must not be downloaded.
    (remote / "model.safetensors").write_bytes(b"another revision")
    (remote / "modeling_custom.py").write_text("raise SystemExit")
    monkeypatch.setattr(staging, "HF_HUB_CACHE", cache)
    repo = "EleutherAI/pythia-12b"
    hub = Hub({(repo, A): remote})
    spec = {"repo": repo, "revision": A, "step": 0}
    staging.stage(hub, spec, weights=True)
    root = cache / "models--EleutherAI--pythia-12b" / "snapshots" / A
    assert not (root / "modeling_custom.py").exists()
    assert not (root / "model.safetensors").exists()
    # The required index comes from the conversion.
    loaded = load_checkpoint(spec, cache=cache)
    assert loaded.config.num_hidden_layers == 2
    write = layers(loaded)[0].down.weight
    name = "gpt_neox.layers.0.mlp.dense_4h_to_h.weight"
    assert torch.equal(write, state[name].float())
    monkeypatch.setattr(staging, "convert", lambda *a: pytest.fail("converted twice"))
    count = len(hub.urls)
    staging.stage(hub, spec, weights=True)
    assert len(hub.urls) == count + 1
    for bad in ({**spec, "step": 50000}, {"repo": repo, "revision": A}):
        with pytest.raises(ValueError, match="missing or corrupt"):
            staging.stage(hub, bad, weights=True)


def test_safetensors_are_preferred_and_required_sets_are_complete(staging):
    single, sharded = "model.safetensors", "model.safetensors.index.json"
    bins = ["pytorch_model.bin.index.json", "pytorch_model-00001-of-00001.bin"]
    pick = staging.published_weights
    assert pick(["config.json", single, sharded, "model-1", *bins], "r") == [
        "config.json",
        sharded,
        "model-1",
    ]
    assert pick(["config.json", single, *bins], "r") == ["config.json", single]
    assert pick([*bins, "pytorch_model.bin", "a"], "r") == [*bins, "a"]
    assert pick(["a", "pytorch_model.bin", bins[1]], "r") == ["a", "pytorch_model.bin"]
    with pytest.raises(ValueError, match="no weights"):
        pick(["config.json"], "r")
    # Single files of these runs hold the final model at many revisions.
    for repo in models.SHARDED:
        names = ["config.json", single, *bins, "pytorch_model.bin"]
        assert pick(names, repo) == ["config.json", *bins]
        assert pick([*names, sharded, "model-1"], repo) == [
            "config.json",
            sharded,
            "model-1",
        ]
        for names in ([single], ["pytorch_model.bin"], [single, bins[1]], []):
            with pytest.raises(ValueError, match="no indexed shards"):
                pick(["config.json", *names], repo)


def test_all_staging_covers_stages_shared_rows_and_classifiers(
    staging, monkeypatch, tmp_path
):
    seen = []
    monkeypatch.setattr(
        staging, "stage", lambda hub, spec, **kw: seen.append((spec["repo"], kw))
    )

    def run(*extra, config=PILOT):
        seen.clear()
        argv = ["stage_hf", "--config", str(config), *extra]
        monkeypatch.setattr(sys, "argv", argv)
        staging.main()
        weights = [repo for repo, kw in seen if kw.get("weights")]
        rewards = [repo for repo, kw in seen if kw.get("classifier")]
        return weights, rewards

    raw = yaml.safe_load(PILOT.read_text())
    runs = [row["target"]["repo"] for row in raw["stages"].values()]
    weights, rewards = run("--only", "models")
    # Include every candidate of all three pilot refinements, deduplicating endpoints.
    assert len(weights) == 2 + sum(
        len(r["revisions"]) for r in raw["pilot_checkpoints"].values()
    )
    assert set(runs) < set(weights)
    assert rewards == [spec["repo"] for spec in raw["classifiers"].values()]
    weights, _ = run("--only", "models", "--stage", "toxicity")
    assert set(weights) == {"EleutherAI/pythia-70m-deduped", runs[2]}
    weights, rewards = run("--only", "track")
    assert set(runs[1:]).isdisjoint(weights) and not rewards
    weights, _ = run("--only", "models", config="configs/olmo3-7b.yaml")
    runs = ("Math", "General", "IF", "Code")
    assert {f"allenai/Olmo-3-7B-RL-Zero-{x}" for x in runs} < set(weights)
    raw["shared_targets"]["toxicity"] = {"target": {"repo": "x/y", "revision": A}}
    path = tmp_path / "explicit.yaml"
    path.write_text(yaml.safe_dump(raw))
    assert "x/y" in run("--only", "models", config=path)[0]
    # The default triad needs no classifier, but two stages and a shared row do.
    raw = yaml.safe_load(PILOT.read_text())
    raw["triad"] = ["math", "qa", "risk"]
    raw["stages"]["sentiment"]["triad"] = ["math", "qa", "sentiment"]
    raw["shared_targets"] = {"toxicity": "toxicity"}
    raw["classifiers"]["toxicity"].update(
        {key: raw["classifiers"]["sentiment"][key] for key in ("repo", "revision")}
    )
    path.write_text(yaml.safe_dump(raw))
    assert run("--only", "models", config=path)[1] == ["lvwerra/distilbert-imdb"]
    del raw["shared_targets"]
    path.write_text(yaml.safe_dump(raw))
    assert run("--only", "models", config=path)[1] == ["lvwerra/distilbert-imdb"]
    assert not run("--only", "models", "--stage", "formality", config=path)[1]


def test_classifier_staging_accepts_either_weight_format(
    staging, monkeypatch, tmp_path
):
    remote = tmp_path / "remote"
    remote.mkdir()
    for name in ("config.json", "vocab.json", "merges.txt", "pytorch_model.bin"):
        (remote / name).write_text("{}")
    monkeypatch.setattr(staging, "HF_HUB_CACHE", tmp_path / "cache")
    hub = Hub({("x/reward", A): remote})
    spec = {"repo": "x/reward", "revision": A, "positive_label": "toxic"}
    monkeypatch.setattr(
        staging, "convert", lambda *a: pytest.fail("not a language model")
    )
    staging.stage(hub, spec, classifier=True)
    root = tmp_path / "cache/models--x--reward/snapshots" / A
    assert {p.name for p in root.iterdir()} == {p.name for p in remote.iterdir()}
    (remote / "model.safetensors").write_text("weights")
    (root / "pytorch_model.bin").unlink()
    staging.stage(hub, spec, classifier=True)
    assert (root / "model.safetensors").is_file()
    assert not (root / "pytorch_model.bin").exists()
    (remote / "merges.txt").unlink()
    with pytest.raises(ValueError, match="tokenizer"):
        staging.stage(hub, spec, classifier=True)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_spacing_is_the_distance_to_the_next_stored_value(dtype):
    rng = torch.Generator().manual_seed(1)
    x = torch.randn(2000, generator=rng) * 10 ** (
        torch.rand(2000, generator=rng) * 6 - 4
    )
    info = torch.finfo(dtype)
    edge = torch.tensor(
        [0.0, 1.0, -1.0, 2.0, info.tiny, info.tiny / 4, -info.tiny * 1.5]
    )
    x = torch.cat([x.to(dtype), edge.to(dtype)])
    up = torch.nextafter(x.abs(), torch.full_like(x, torch.inf))
    expected = up.double() - x.abs().double()
    assert torch.equal(spacing(x), expected)


@torch.no_grad()
def test_sqnr_uses_the_published_formats():
    rng = torch.Generator().manual_seed(2)
    parent = torch.randn(64, 700, generator=rng) * 0.02
    for old, new in (
        (torch.float16, torch.bfloat16),
        (torch.bfloat16, torch.bfloat16),
        (torch.float32, torch.float32),
    ):
        a = parent.to(old)
        b = (parent + 1e-3 * torch.randn_like(parent)).to(new)
        signal = (b.double() - a.double()).square().sum()
        noise = (spacing(a).square() + spacing(b).square()).sum() / 12
        value = sqnr(b, a)
        assert value == pytest.approx((signal / noise).item(), rel=1e-12)
        assert sqnr(b, a, rows=7) == pytest.approx(value, rel=1e-12)
    assert sqnr(parent, parent) == 0
    # Pure rounding of one matrix has a ratio near one, far below ten.
    rounded = parent.to(torch.bfloat16)
    assert 0.4 < sqnr(rounded, parent) < 1.3
    # The same update is invisible in BF16 and clear in FP32.
    small = parent + 2e-6 * torch.randn_like(parent)
    assert sqnr(small.to(torch.bfloat16), rounded) < 10 < sqnr(small, parent)
    # A file of 32 bits may hold values that were rounded to 16 bits.
    for kind in (torch.bfloat16, torch.float16):
        a, b = [x.to(kind) for x in (parent, small)]
        assert sqnr(b.float(), a.float()) == sqnr(b, a)
        assert spectral.stored_dtype(a.float()) == kind
    assert spectral.stored_dtype(small) == torch.float32
    assert spectral.stored_dtype(rounded.double()) == torch.bfloat16
    with pytest.raises(ValueError, match="shape"):
        sqnr(parent[:3], parent)
    with pytest.raises(FloatingPointError):
        sqnr(parent * torch.inf, parent)


def test_stored_writes_are_found_by_block_number(tmp_path, monkeypatch):
    monkeypatch.setattr(models, "snapshot", lambda repo, revision: tmp_path)
    spec = {"repo": "local/model", "revision": A}
    for kind in ("gpt_neox", "olmo2", "gpt2"):
        model = tiny(kind, depth=12)
        shutil.rmtree(tmp_path)
        model.save_pretrained(tmp_path)
        for index in (1, 11):
            expected = layers(model)[index].down.weight
            assert torch.equal(stored_write(spec, index), expected)
        with pytest.raises(ValueError, match="no unique MLP write"):
            stored_write(spec, 12)


def fake_gpus(monkeypatch, *sizes):
    monkeypatch.setattr(torch.cuda, "device_count", lambda: len(sizes))
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(
            total_memory=sizes[torch.device(device).index or 0]
        ),
    )


def test_large_models_need_one_big_or_two_small_gpus(monkeypatch):
    gib, large = 1 << 30, 11_846_072_320
    fake_gpus(monkeypatch, 40 * gib)
    assert not balanced(large, "cpu") and not balanced(7_300_000_000, "cuda")
    with pytest.raises(RuntimeError, match="44 GiB"):
        balanced(large, "cuda")
    fake_gpus(monkeypatch, 40 * gib, 40 * gib)
    assert balanced(large, "cuda") and balanced(large, "cuda:1")
    fake_gpus(monkeypatch, 94 * gib)
    assert not balanced(large, "cuda")
    # Several GPUs have to hold the weights together, next to their activations.
    for sizes in ((16, 16), (24, 16), (23, 23)):
        fake_gpus(monkeypatch, *(size * gib for size in sizes))
        with pytest.raises(RuntimeError, match="44 GiB in FP32"):
            balanced(large, "cuda")
    fake_gpus(monkeypatch, 16 * gib, 16 * gib, 24 * gib)
    assert balanced(large, "cuda")
    fake_gpus(monkeypatch, 24 * gib)
    with pytest.raises(RuntimeError, match="27 GiB in FP32"):
        balanced(7_300_000_000, "cuda")


def test_preflight_rejects_a_model_that_cannot_fit(monkeypatch, tmp_path):
    saved(tmp_path)
    monkeypatch.setattr(pipeline, "snapshot", lambda **spec: tmp_path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    fake_gpus(monkeypatch, 40 << 30)
    keys = ("initial", "parent", "target")
    cfg = {**{key: {"repo": "x/y"} for key in keys}, "triad": []}
    args = SimpleNamespace(command="track", device="cuda", layers=None)
    pipeline.preflight(args, cfg)
    # Two copies of this size need 54 GiB. Only some commands hold both.
    monkeypatch.setattr(pipeline, "parameter_count", lambda *a: 7_300_000_000)
    pipeline.preflight(args, cfg)
    for command, layers_, refused in (
        ("shift", None, False),
        ("shift", "all", False),
        ("intervene", None, True),
        ("intervene", [1], False),
    ):
        args = SimpleNamespace(command=command, device="cuda", layers=layers_)
        if refused:
            for option in (
                {"pathway": "o_proj"},
                {"band": "leading"},
                {"controls_at_working_only": True},
            ):
                pipeline.preflight(args, {**cfg, **option})
            with pytest.raises(RuntimeError, match="54 GiB"):
                pipeline.preflight(args, cfg)
        else:
            pipeline.preflight(args, cfg)
    monkeypatch.undo()
    monkeypatch.setattr(pipeline, "snapshot", lambda **spec: tmp_path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    fake_gpus(monkeypatch, 40 << 30)
    args = SimpleNamespace(command="track", device="cuda", layers=None)
    monkeypatch.setattr(models, "LARGE_MODEL", 1000)
    with pytest.raises(RuntimeError, match="FP32"):
        pipeline.preflight(args, cfg)


@pytest.fixture
def moves(monkeypatch):
    """Record placements instead of moving anything."""
    events, resident = [], []

    def place(model, device):
        resident.append(model)
        assert len(resident) == 1, "two models share the accelerator"
        events.append(("place", id(model)))
        return model

    def evict(model):
        resident.remove(model)
        events.append(("evict", id(model)))

    monkeypatch.setattr(models, "place", place)
    monkeypatch.setattr(models, "evict", evict)
    return events, resident


@torch.no_grad()
def test_track_and_parent_check_hold_one_model_at_a_time(moves, monkeypatch):
    events, resident = moves
    cfg = yaml.safe_load(Path("configs/tiny.yaml").read_text())
    cfg.update(axes=["math"], ref=30, eval=10)
    parent, current = tiny_model("parent", "cpu"), tiny_model("target", "cpu")
    real, measured = experiments.measure, []

    def measure(model, *args, **kwargs):
        assert resident == [model]
        measured.append(id(model))
        return real(model, *args, **kwargs)

    monkeypatch.setattr(experiments, "measure", measure)
    args = parent, current, 1, fixture(cfg), cfg, None
    held = experiments.track(*args, device="cpu")
    both = [id(parent), id(current)]
    expected = [(kind, m) for m in both for kind in ("place", "evict")]
    assert events == expected and measured == both and not resident
    monkeypatch.setattr(experiments, "measure", real)
    assert held == experiments.track(*args)
    events.clear()
    step0 = tiny_model("parent", "cpu")
    verify_parent(parent, step0, "cpu")
    assert [kind for kind, _ in events] == ["place", "evict"] * 2 and not resident
    events.clear()
    slot = Slot()
    assert slot.use(parent) is parent and slot.use(current) is current and not events


def test_group_gate_exchanges_only_the_replaced_modules(monkeypatch):
    """The parent stays on the CPU. Its modules visit the running model, and the
    ones they replace make room for them until they return."""
    from weight_features.interventions import replace_group

    parent, current = tiny("olmo2", depth=2), tiny("olmo2", depth=2).to("meta")
    moved = []
    monkeypatch.setattr(
        torch.nn.Module, "to", lambda self, device: moved.append((self, str(device)))
    )
    for group, attrs in (("down", ("down", "mlp_post")), ("read", ("up", "gate"))):
        moved.clear()
        expected = [
            step
            for a, b in zip(layers(current), layers(parent), strict=True)
            for attr in attrs
            for step in ((getattr(a, attr), "cpu"), (getattr(b, attr), "meta"))
        ]
        with replace_group(current, parent, group):
            # A module leaves before its replacement arrives, so the peak never
            # exceeds the memory of one model.
            pairs = [moved[i : i + 2] for i in range(0, len(moved), 2)]
            assert all([d for _, d in pair] == ["cpu", "meta"] for pair in pairs)
            assert {(id(m), d) for m, d in moved} == {(id(m), d) for m, d in expected}
        # Everything returns in reverse order, also after an error.
        home = {"cpu": "meta", "meta": "cpu"}
        out = moved[: len(expected)]
        assert moved[len(out) :] == [(m, home[d]) for m, d in reversed(out)]
        moved.clear()
        with pytest.raises(RuntimeError), replace_group(current, parent, group):
            raise RuntimeError
        assert len(moved) == 2 * len(expected)
        assert "forward" not in layers(current)[0].down.__dict__
    moved.clear()
    with replace_group(parent, copy.deepcopy(parent), "down"):
        assert not moved


def test_alternating_commands_need_memory_for_two_models(monkeypatch):
    model = tiny_model("parent", "cpu")
    assert pipeline.hold_pair(model, model, "cpu") == (model, model)
    size = 8 * sum(p.numel() for p in model.parameters())
    fake_gpus(monkeypatch, models.HEADROOM + size - 1)
    with pytest.raises(RuntimeError, match="intervene --layers"):
        pipeline.hold_pair(model, model, "cuda")
    fake_gpus(monkeypatch, models.HEADROOM + size)
    models.check_pair(size // 8, "cuda")
    # A pair of 12B models fits only on one very large GPU, and never on two.
    for sizes, fits in (((48, 48), False), ((94,), True)):
        fake_gpus(monkeypatch, *(x << 30 for x in sizes))
        if fits:
            models.check_pair(11_846_072_320, "cuda")
        else:
            with pytest.raises(RuntimeError, match="88 GiB"):
                models.check_pair(11_846_072_320, "cuda")


@torch.no_grad()
def test_dispatched_models_stop_after_the_block_and_return_to_plain_modules():
    """accelerate wraps every forward. Hooks, early stops and eviction must work."""
    from accelerate import dispatch_model

    model = tiny("gpt_neox", depth=2)
    cfg = {"batch": 16}
    panel = fixture({"seed": 7, "axes": []})["content", "discovery"]
    layer = layers(model)[1]
    basis = svd(layer.W_down).v
    plain = experiments.project(model, layer, panel, basis, cfg)[0]
    logits = model(torch.ones(1, 3, dtype=torch.long)).logits
    chart = {"gpt_neox": "cpu", "embed_out": "cpu", "lm_head": "cpu"}
    names = {name for name, _ in model.named_children()}
    dispatch_model(
        model, {k: v for k, v in chart.items() if k in names}, force_hooks=True
    )
    assert hasattr(model, "hf_device_map")
    found = experiments.project(model, layer, panel, basis, cfg)[0]
    assert torch.equal(found, plain)
    models.evict(model)
    assert not any(hasattr(m, "_hf_hook") for m in model.modules())
    assert not hasattr(model, "hf_device_map")
    assert torch.equal(model(torch.ones(1, 3, dtype=torch.long)).logits, logits)
    assert torch.equal(experiments.project(model, layer, panel, basis, cfg)[0], plain)


@torch.no_grad()
def test_large_decompositions_run_on_the_cpu_with_the_same_result(monkeypatch):
    w = torch.randn(40, 90)
    expected = svd(w, nested=True)
    monkeypatch.setattr(spectral, "CPU_ENTRIES", 40 * 90)
    calls = []
    real = torch.Tensor.cpu
    monkeypatch.setattr(torch.Tensor, "cpu", lambda x: calls.append(x.shape) or real(x))
    found = svd(w, nested=True)
    assert calls == [w.shape]
    for field in ("u", "s", "v", "v20", "full_s"):
        value = getattr(found, field)
        assert torch.equal(value, getattr(expected, field)) and value.device == w.device
    assert (found.gap, found.rank) == (expected.gap, expected.rank)


@torch.no_grad()
def test_random_bases_are_drawn_only_for_their_own_block(monkeypatch):
    drawn, blocks = [], []

    def coordinates(model, layer, samples, matrices, cfg, head):
        blocks.append((len(drawn), len(matrices)))
        return [m.sum() for m in matrices], None

    monkeypatch.setattr(experiments, "coordinates", coordinates)
    rng = torch.Generator().manual_seed(4)

    def matrices():
        for i in range(10):
            drawn.append(i)
            yield stiefel(30, 5, rng)

    panels = [SimpleNamespace(ids=range(8))] * 2
    monkeypatch.setattr(experiments, "BASIS_ENTRIES", 4 * 150)
    found = list(experiments.draw_blocks(None, None, panels, matrices(), {}, None))
    # Four bases at a time, and none before the previous block was consumed.
    assert blocks == [(4, 4), (8, 4), (10, 2)]
    rng.manual_seed(4)
    expected = [stiefel(30, 5, rng).sum() for _ in range(10)]
    assert torch.equal(torch.stack(found), torch.stack(expected))
    assert list(experiments.draw_blocks(None, None, panels, [], {}, None)) == []


def test_split_model_runs_every_hook_on_the_device_of_its_block():
    """Simulate two GPUs in a process that cannot see a real one."""
    script = Path(__file__).with_name("split_model.py")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    done = subprocess.run(
        [sys.executable, str(script)],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    assert done.returncode == 0, done.stderr[-2000:]


def test_read_positions_must_be_integers():
    for bad in (True, 1.0, "1"):
        with pytest.raises(TypeError):
            read_position([1, 2, 3], None, decision=bad)
    with pytest.raises(IndexError):
        read_position([1, 2, 3], None, decision=3)
    assert read_position([1, 2, 3], None, decision=2) == 2


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.stem)
def test_every_configured_checkpoint_is_pinned(path):
    raw = yaml.safe_load(path.read_text())
    if raw.get("fixture"):
        return
    runs = [configure(path, name) for name in (None, *raw.get("stages", {}))]
    if "shared_targets" in raw:
        runs.append(configure(path, shared=True))
    for cfg in runs:
        for command in ("sanity", "track", "intervene"):
            for spec in pipeline.checkpoint_specs(command, cfg).values():
                pipeline.validate_revision(spec)
                # Every audited repository states a usable step.
                check_step(spec["repo"], spec.get("step"))
        assert set(cfg["triad"]) <= set(cfg["axes"]) and len(cfg["triad"]) == 3
        assert cfg["stage_training_coverage"] in pipeline.COVERAGE


def test_olmo_rl_zero_and_pythia_12b_lineage():
    path = Path("configs/olmo3-7b.yaml")
    base = {
        "repo": "allenai/Olmo-3-1025-7B",
        "revision": "a81bae42db3975be1671e27b9c9a56da1a9f980f",
    }
    shared = configure(path, shared=True)
    assert shared["triad"] == ["math", "qa", "if"]
    # Code is a probe for the reverse transfer and no row of the triad.
    assert list(shared["shared_targets"]) == ["math", "qa", "if", "code"]
    assert shared["parent"] == base and "target" not in shared
    repos = [row["target"]["repo"][-7:] for row in shared["shared_targets"].values()]
    assert repos == ["ro-Math", "General", "Zero-IF", "ro-Code"]
    assert shared["stage_training_coverage"] == "unverified_external_posttraining"
    for name in ("math", "general", "if", "code"):
        cfg = configure(path, f"rl_zero_{name}")
        assert cfg["parent"] == base and cfg["triad"] == ["math", "qa", "if"]
        assert "shared_targets" not in cfg
    assert configure(path)["triad"] == ["math", "qa", "risk"]
    assert configure(path)["parent"] != base
    for child, parent in (("think_dpo", "think_sft"), ("think_rlvr", "think_dpo")):
        assert configure(path, child)["parent"] == configure(path, parent)["target"]
    path = Path("configs/pythia-12b.yaml")
    sft = configure(path, "archangel_sft")
    assert sft["parent"] == configure(path)["target"]
    assert sft["stage_training_coverage"] == "unverified_external_posttraining"
    deduped = configure(path, "deduped")
    assert deduped["parent"]["repo"] == deduped["target"]["repo"]
    assert deduped["stage_training_coverage"] == "unverified_pretraining"
    assert (deduped["batch"], deduped["pool_block"]) == (2, 25)


def test_shared_rows_are_resolved_and_validated(tmp_path):
    raw = yaml.safe_load(PILOT.read_text())
    path = tmp_path / "config.yaml"

    def go(**changes):
        path.write_text(yaml.safe_dump({**raw, **changes}))
        return configure(path, shared=True)

    cfg = go()
    assert set(cfg["shared_targets"]["toxicity"]) == {"target", "step0"}
    assert pipeline.checkpoint_keys("intervene", cfg) == ("parent",)
    assert len(pipeline.checkpoint_specs("intervene", cfg)) == 1 + 3 * 2
    probe = go(
        axes=raw["axes"], shared_targets={"math": "formality", "code": "toxicity"}
    )
    assert probe["triad"] == ["math"] and set(probe["shared_targets"]) == {
        "math",
        "code",
    }
    assert (cfg["stage_training_key"], cfg["stage_training_coverage"]) == (
        "stage-training",
        "verified",
    )
    explicit = {"target": {"repo": "x/y", "revision": A}}
    assert go(shared_targets={"math": explicit})["shared_targets"]["math"] == explicit
    other = {**explicit, "parent": {"repo": "x/z", "revision": B}}
    for rows, match in (
        ({"math": "missing"}, "unknown shared target"),
        ({"honesty": "formality"}, "not measured"),
        ({"code": "formality"}, "besides the code probe"),
        ({"math": explicit, "qa": other}, "same parent"),
        ({"math": {"target": {"repo": "x/y", "revision": "main"}}}, "40-hex"),
        ({}, "shared_targets"),
        (None, "shared_targets"),
    ):
        with pytest.raises(ValueError, match=match):
            go(shared_targets=rows)
    for extra in (("toxicity",), (None, A), (None, None, B)):
        with pytest.raises(ValueError, match="fixes its own stages"):
            configure(PILOT, *extra, shared=True)
    stages = {**raw["stages"]}
    stages["toxicity"] = {**stages["toxicity"], "classifier": {"negative_reward": True}}
    path.write_text(yaml.safe_dump({**raw, "stages": stages}))
    with pytest.raises(ValueError, match="classifiers once"):
        configure(path)


def test_intervention_options_keep_the_calibration_gate(tmp_path, monkeypatch, capsys):
    raw = yaml.safe_load(PILOT.read_text())
    raw["datasets"] = str(Path("configs/datasets.yaml").resolve())
    config = tmp_path / "pilot.yaml"
    monkeypatch.setattr(pipeline, "resolve_inputs", lambda *a: ({}, None, None, None))
    monkeypatch.setattr(pipeline, "check_training", lambda *a: {"coverage": "verified"})
    seen = []

    def execute(args, cfg, *rest, **_):
        seen.append(cfg)
        return {"passed": True, "initial_step": 0, "step_zero_certified": True}

    monkeypatch.setattr(pipeline, "execute", execute)

    def run(command, *extra, **changes):
        config.write_text(yaml.safe_dump({**raw, **changes}))
        main([command, "--config", str(config), "--output", str(tmp_path), *extra])
        return json.loads(capsys.readouterr().out)["path"]

    gate = run("sanity")
    changes = {
        "triad": ["math", "qa", "if"],
        "controls": 3,
        "bootstraps": 5,
        "beta_grid": [1.0],
        "shared_targets": {"math": "formality", "qa": "sentiment", "if": "toxicity"},
        "layer": 4,
    }
    assert run("sanity", **changes) == gate
    joint = ("--mode", "transplant", "--shared-transplant")
    paths = [
        run("intervene"),
        run("intervene", "--layer", "2"),
        run("intervene", "--layers", "all"),
        run("intervene", "--layers", "1,3"),
        run("intervene", "--layers", "3,1"),
        run("intervene", "--layers", "all", *joint),
        run("intervene", "--layers", "all", *joint, **changes),
        run("shift", "--axis", "toxicity"),
        run("shift"),
    ]
    assert paths[3] == paths[4] and len(set(paths)) == 8
    for cfg in seen:
        assert not {"layer", "layers"} <= set(cfg)
    assert seen[3]["layers"] == "all" and "layer" not in seen[3]
    # The default layer does not enter the key of a joint edit.
    assert run("intervene", "--layers", "1,3", layer=5) == paths[3]


@torch.no_grad()
def test_shared_endpoints_verify_every_step_zero(monkeypatch):
    parent = tiny("olmo2", depth=2)
    cfg = {
        "raw": False,
        "parent": {"repo": "p", "revision": A},
        "shared_targets": {
            "math": {
                "step0": {"repo": "s", "revision": A},
                "target": {"repo": "t1", "revision": A},
            },
            "qa": {"target": {"repo": "t2", "revision": A}},
        },
    }
    state = {k: v.clone() for k, v in parent.state_dict().items()}
    changed, loads = [], []

    def load(spec, device="cpu"):
        loads.append(spec["repo"])
        model = tiny("olmo2", depth=2)
        model.load_state_dict(state)
        if spec["repo"].startswith("t") or (changed and spec["repo"] == "s"):
            for p in model.parameters():
                p.mul_(1.5)
        return model

    monkeypatch.setattr(pipeline, "load_checkpoint", load)
    monkeypatch.setattr(
        pipeline, "released_sqnr", lambda a, b, i: (a["repo"], b["repo"], i)
    )
    units = {}
    found, targets = pipeline.shared_endpoints(
        cfg, "cpu", lambda k, f: units.setdefault(k, f())
    )
    # Targets wait until their row is fitted.
    assert loads == ["p", "s"]
    assert targets["math"].verification == "verified_step0"
    assert targets["qa"].verification == "documented_only" and len(units) == 1
    assert targets["qa"].noise(1) == ("p", "t2", 1)
    assert targets["math"].key == digest(cfg["shared_targets"]["math"])[:16]
    model = targets["math"].model
    assert loads == ["p", "s", "t1"] and targets["math"].model is model
    # Every target is put into the canonical form of the one parent.
    for old, new in zip(layers(found), layers(model), strict=True):
        torch.testing.assert_close(
            new.write_norms(), old.write_norms(), rtol=1e-6, atol=0
        )
        # FP64 sums on the CPU do not depend on where the parent happens to be.
        assert {x.dtype for x in old.write_norms()} == {torch.float64}
        norms = new.up.weight.norm(dim=1)
        torch.testing.assert_close(norms, torch.ones_like(norms))
    changed.append(True)
    with pytest.raises(ValueError, match="step0 differs"):
        pipeline.shared_endpoints(cfg, "cpu", lambda k, f: f())


def test_registry_names_known_axes():
    for path in CONFIGS:
        raw = yaml.safe_load(path.read_text())
        assert set(CONTENT) <= set(raw["axes"])
        assert not any("classifier" in row for row in raw.get("stages", {}).values())


def test_shared_transplants_exclude_the_training_data_of_every_stage(tmp_path):
    raw = yaml.safe_load(PILOT.read_text())
    raw["stages"]["toxicity"].update(
        stage_training_key="external-data",
        stage_training_coverage="unverified_external_posttraining",
    )
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw))
    alone = configure(path, "toxicity")
    assert pipeline.training_keys(alone) == ["external-data"]
    cfg = configure(path, shared=True)
    assert pipeline.stage_training(cfg) == {
        "key": ["stage-training", "external-data"],
        "coverage": "unverified_external_posttraining",
    }
    common = {"path": "a", "revision": A}
    catalog = {
        "stage-training": [common, {"path": "b", "revision": A}],
        "external-data": [{"path": "c", "revision": A}, common],
    }
    specs = pipeline.training_specs(cfg, catalog)
    assert [spec["path"] for spec in specs] == ["a", "b", "c"]
    # With every stage verified, the manifest has to list the whole union.
    raw["stages"]["toxicity"]["stage_training_coverage"] = "verified"
    path.write_text(yaml.safe_dump(raw))
    cfg = {**configure(path, shared=True), "catalog": catalog}
    assert cfg["stage_training_coverage"] == "verified"
    inputs = {"stage-training": "hash"}

    def coverage(rows):
        sources = [{**spec, "rows": 1} for spec in rows]
        manifest = {
            "files": {"stage-training.jsonl": "hash"},
            "stage_training": {"sources": sources},
        }
        (tmp_path / "manifest.json").write_text(json.dumps(manifest))
        return pipeline.check_training(tmp_path, cfg, inputs)["coverage"]

    assert coverage(specs) == "verified"
    assert coverage(specs[:2]) == "unverified_manifest"
    # The same general label for all stages does not turn into another one.
    for row in raw["stages"].values():
        row["stage_training_coverage"] = "unverified_pretraining"
    path.write_text(yaml.safe_dump(raw))
    merged = configure(path, shared=True)["stage_training_coverage"]
    assert merged == "unverified_pretraining"


def test_initial_step_has_one_value_in_both_fields(tmp_path, monkeypatch, capsys):
    raw = yaml.safe_load(Path("configs/tiny.yaml").read_text())
    path = tmp_path / "config.yaml"

    def go(**changes):
        path.write_text(yaml.safe_dump({**raw, **changes}))
        return configure(path)

    assert pipeline.initial_step(go()) == 0
    assert pipeline.initial_step(go(initial_step=5)) == 5
    for bad in (True, -1, 1.0, "0"):
        with pytest.raises(ValueError, match="nonnegative integer"):
            go(initial_step=bad)
    real = yaml.safe_load(Path("configs/pythia-12b.yaml").read_text())
    real["initial"] = {"repo": "x/y", "revision": A, "step": 1000}
    raw = real
    assert pipeline.initial_step(go()) == 1000
    assert pipeline.initial_step(go(initial_step=1000)) == 1000
    for other in (0, 999):
        with pytest.raises(ValueError, match="contradict"):
            go(initial_step=other)
    # The CLI certifies step zero from the resolved value.
    monkeypatch.setattr(pipeline, "load_checkpoint", lambda *a: tiny_model("x", "cpu"))
    monkeypatch.setattr(experiments, "sanity", lambda *a, **k: {"passed": True})
    args = SimpleNamespace(command="sanity", device="cpu", layer=None, head=None)
    for step in (0, 1000):
        cfg = {"seed": 7, "raw": True, "initial": {"step": step}}
        report = pipeline.execute(args, cfg, tmp_path, "key", ({}, {}, None, None))
        assert report["initial_step"] == step
        assert report["step_zero_certified"] is (step == 0)


def test_steps_cannot_contradict_a_recorded_revision(tmp_path):
    path = Path("configs/pythia-12b.yaml")
    final = configure(path)["target"]["revision"]
    first = configure(path)["parent"]["revision"]
    for pair, steps in (((None, final), (None, 1)), ((first, None), (143000, None))):
        with pytest.raises(ValueError, match="is recorded as step"):
            configure(path, None, *pair, *steps)
    # Known revisions are recognized in every section, not only in their own.
    with pytest.raises(ValueError, match="recorded as step 143000"):
        configure(path, None, final, B, 0, 1000)
    assert configure(path, None, final, B, 143000, 1000)["parent"]["step"] == 143000
    raw = yaml.safe_load(path.read_text())
    raw["target"] = {**raw["parent"], "step": 7}
    broken = tmp_path / "config.yaml"
    broken.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="contradicting steps"):
        configure(broken)


@torch.no_grad()
def test_single_target_runs_probe_code_against_math(monkeypatch):
    pair = tiny_model("parent", "cpu"), tiny_model("target", "cpu")
    monkeypatch.setattr(pipeline, "checkpoints", lambda *a: pair)
    axes = [*CONTENT, "if", "risk", "sentiment"]
    for triad, probes in (
        (["math", "qa", "risk"], ["code"]),
        (["math", "code", "qa"], []),
        (["sentiment", "qa", "risk"], []),
    ):
        cfg = {"fixture": True, "triad": triad, "axes": axes}
        targets = pipeline.pair_endpoints(cfg, "cpu")[1]
        assert list(targets) == [*triad, *probes]
        assert len({id(point) for point in targets.values()}) == 1
    cfg = {"fixture": True, "triad": ["math", "qa", "risk"], "axes": ["math"]}
    assert "code" not in pipeline.pair_endpoints(cfg, "cpu")[1]


def test_weight_files_enter_the_fingerprint_of_their_own_command(
    tmp_path, monkeypatch, capsys
):
    """Sanity depends on the initial weights, later commands on the pair as well."""
    raw = yaml.safe_load(Path("configs/pythia-12b.yaml").read_text())
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(raw))
    sizes = {"initial": 1, "parent": 1, "target": 1}

    def resolve(args, cfg):
        return {"weights": dict(sizes)}, None, None, None

    monkeypatch.setattr(pipeline, "resolve_inputs", resolve)
    monkeypatch.setattr(pipeline, "check_training", lambda *a: {"coverage": "x"})
    result = {"passed": True, "initial_step": 0, "step_zero_certified": True}
    monkeypatch.setattr(pipeline, "execute", lambda *a, **_: dict(result))

    def run(command):
        main([command, "--config", str(config), "--output", str(tmp_path)])
        return json.loads(capsys.readouterr().out)["path"]

    gate, first = run("sanity"), run("track")
    sizes["target"] = 2
    assert run("sanity") == gate and run("track") != first
    sizes["initial"] = 2
    with pytest.raises(ValueError, match="pass sanity"):
        run("track")
    assert run("sanity") != gate
