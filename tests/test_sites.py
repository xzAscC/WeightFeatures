"""Spectral bands, the head gauge and the two write sites."""

import copy
import json

import pytest
import torch
from test_models import tiny

from weight_features import models
from weight_features.interventions import edit
from weight_features.models import (
    OVERWRITTEN,
    SINGLE_FILES,
    intact_files,
    layers,
    stored_write,
    verify_parent,
    weight_files,
)
from weight_features.pipeline import file_hash, tiny_model
from weight_features.sites import (
    canonical,
    canonical_input,
    head_gauge,
    site_numbers,
    site_spectrum,
    sites,
)
from weight_features.spectral import (
    BANDS,
    band_spectrum,
    fast_svd,
    quantization_floor,
    svd,
)
from weight_features.subspaces import Component

SHAPES = ((30, 80), (80, 30), (40, 40))


@pytest.fixture(autouse=True)
def without_gradients():
    with torch.no_grad():
        yield


def matrix(shape, seed=0):
    rng = torch.Generator().manual_seed(seed)
    return torch.randn(shape, generator=rng) * torch.logspace(0, -3, shape[1])


@pytest.mark.parametrize("shape", SHAPES)
def test_bands_split_the_matrix_exactly(shape):
    m = matrix(shape)
    bands = {name: band_spectrum(m, name) for name in BANDS}
    full = bands["full"].matrix
    assert torch.allclose(full, m, atol=1e-6)
    parts = bands["leading"].matrix + bands["subleading"].matrix
    assert torch.allclose(parts, full, atol=1e-6)
    for side in "uv":
        a, b = (getattr(bands[x], side) for x in ("leading", "subleading"))
        # Both projectors annihilate each other.
        assert ((a @ a.T) @ (b @ b.T)).abs().max() < 1e-5
    null = bands["read_nullspace"]
    assert null.v.size(1) == (3 if shape == (30, 80) else 0)
    if null.v.numel():
        assert (m @ null.v).abs().max() < 1e-5
        assert torch.allclose(null.v.T @ null.v, torch.eye(3), atol=1e-5)
    assert not null.matrix.any()
    # A tenth of 30 or 40 directions, and as many again.
    width = bands["leading"].s.numel()
    assert width == round(0.1 * min(shape))
    assert bands["band10_20"].s.numel() == width
    assert torch.equal(bands["band10_20"].s, bands["full"].s[width : 2 * width])


@pytest.mark.parametrize("shape", SHAPES)
def test_leading_band_agrees_with_the_direct_svd(shape):
    m = matrix(shape, 1)
    band, direct = band_spectrum(m, "leading"), svd(m)
    assert torch.allclose(band.matrix, direct.matrix, atol=1e-6)
    assert (band.rank, band.gap) == (direct.rank, pytest.approx(direct.gap, rel=1e-6))


def test_fast_svd_fixes_signs_and_cuts_at_the_floor():
    m = matrix((20, 50), 2)
    u, s, v = fast_svd(m)
    assert torch.allclose((u * s) @ v.T, m.double(), atol=1e-9)
    assert torch.allclose(v.T @ v, torch.eye(len(s)).double(), atol=1e-12)
    lead = u.gather(0, u.abs().argmax(0, keepdim=True))
    assert (lead > 0).all()
    assert len(fast_svd(m, quant_floor=s[5].item() * (1 + 1e-9))[1]) == 5
    assert not len(fast_svd(torch.zeros(4, 9))[1])
    low = torch.randn(20, 3) @ torch.randn(3, 50)
    assert len(fast_svd(low)[1]) == 3
    with pytest.raises(FloatingPointError):
        fast_svd(m.fill_diagonal_(torch.nan))


def test_quantization_floor_bounds_a_pure_rounding_update():
    rng = torch.Generator().manual_seed(0)
    parent = 0.02 * torch.randn(64, 256, generator=rng)
    child = parent + 1e-5 * torch.randn(64, 256, generator=rng)
    stored = [x.half() for x in (child, parent)]
    noise = (stored[0].float() - stored[1].float()) - (child - parent)
    floor = quantization_floor(*(x.float() for x in stored))
    top = torch.linalg.matrix_norm(noise, 2).item()
    assert top < floor < 3 * top


def test_gauge_leaves_the_band_of_attention_writes_invariant():
    model = tiny_model("target", "cpu")
    site = sites(model, "o_proj")[1]
    full = site_spectrum(site, "full")
    assert torch.allclose(full.matrix, site.W_down, atol=1e-6)
    before = site_spectrum(site, "leading")
    layer, h = site.layer, site.layer.head_dim
    rng = torch.Generator().manual_seed(1)
    change = torch.randn(h, h, generator=rng) + 2 * torch.eye(h)
    o, v, _ = layer.factors(2)
    expected = o @ v
    layer.out.weight[:, 2 * h : 3 * h] = o @ change
    rows = slice((3 * 2 + 2) * h, (3 * 2 + 3) * h)
    layer.attn.query_key_value.weight[rows] = torch.linalg.inv(change) @ v
    assert torch.allclose(layer.ov(2), expected, atol=1e-6)
    after = site_spectrum(site, "leading")
    # Without the gauge the native singular values move, with it they do not.
    assert torch.allclose(before.s, after.s, rtol=1e-4)
    assert torch.allclose(before.u @ before.u.T, after.u @ after.u.T, atol=1e-4)
    assert not torch.allclose(svd(site.W_down).s, before.s, rtol=1e-2)
    # Inputs move against the matrix, so the canonical write is the same.
    gauge = head_gauge(layer)
    x = torch.randn(4 * h, 3).double()
    written = canonical(site.W_down, gauge) @ canonical_input(x, gauge)
    assert torch.allclose(written, site.W_down.double() @ x, atol=1e-9)


@pytest.mark.parametrize("kind", ["gpt_neox", "olmo2", "smollm3"])
def test_both_sites_capture_and_edit_their_own_write(kind):
    model = tiny(kind, 2)
    found = sites(model, "down+o_proj")
    assert [s.kind for s in found[:2]] == ["o_proj", "down"]
    assert [s.index for s in found[:4]] == [0, 0, 1, 1]
    assert site_numbers([1], "down+o_proj") == [2, 3]
    assert site_numbers([1], "o_proj") == [1]
    assert [s.token_only for s in found[:4]] == [
        False,
        kind == "gpt_neox",
        False,
        False,
    ]
    ids = torch.tensor([[1, 5, 9, 3]])
    for site in found[:2]:
        seen = []
        hook = site.down.register_forward_hook(
            lambda m, args, out, seen=seen: seen.append((args[0], out))
        )
        spec = site_spectrum(site, "leading")
        comp = Component(spec.u, spec.u.T @ spec.matrix, 0.0)
        model(ids)
        hook.remove()
        z, y = seen.pop()
        with edit(site, comp, 1.0):
            late = site.down.register_forward_hook(
                lambda m, args, out, seen=seen: seen.append(out)
            )
            model(ids)
            late.remove()
        assert torch.allclose(seen[0], y - z @ spec.matrix.T, atol=1e-5)
        with pytest.raises(ValueError, match="unknown write site"):
            type(site)(site.layer, 0, "up")


def test_stored_write_reads_either_pathway(tmp_path, monkeypatch):
    from safetensors.torch import save_file

    model = tiny_model("target", "cpu")
    save_file(
        {k: v.contiguous() for k, v in model.state_dict().items()},
        tmp_path / "model.safetensors",
    )
    monkeypatch.setattr(models, "snapshot", lambda **spec: tmp_path)
    spec = {"repo": "local", "revision": "0" * 40}
    layer = layers(model)[1]
    assert torch.equal(stored_write(spec, 1), layer.down.weight)
    assert torch.equal(stored_write(spec, 1, "o_proj"), layer.out.weight)


def test_only_the_pinned_single_file_of_a_sharded_run_is_loaded(tmp_path, monkeypatch):
    repo = "EleutherAI/pythia-2.8b"
    ((key, record),) = SINGLE_FILES.items()
    assert (key[0], record["step"], record["bytes"]) == (repo, 143000, 5550463728)
    root = tmp_path / key[1]
    root.mkdir()
    path = root / "model.safetensors"
    path.write_bytes(b"other")
    with pytest.raises(ValueError, match="require verified shards"):
        weight_files(root, repo)
    monkeypatch.setitem(record, "bytes", 5)
    assert weight_files(root, repo) == [path]
    with pytest.raises(ValueError, match="not the recorded one"):
        intact_files(root, repo)
    monkeypatch.setitem(record, "sha256", file_hash(path))
    assert intact_files(root, repo) == [path]
    # Any other revision of the run still needs its shard index.
    other = tmp_path / ("0" * 40)
    other.mkdir()
    (other / "model.safetensors").write_bytes(b"other")
    with pytest.raises(ValueError, match="require verified shards"):
        weight_files(other, repo)
    # An index always wins over a single file next to it.
    shard = "model-00001-of-00001.safetensors"
    index = {"weight_map": {"a": shard}}
    (other / "model.safetensors.index.json").write_text(json.dumps(index))
    assert [p.name for p in weight_files(other, repo)][1:] == [shard]


def test_a_conversion_of_an_overwritten_file_is_refused(tmp_path, monkeypatch):
    path = tmp_path / "model.safetensors"
    path.write_bytes(b"weights")
    monkeypatch.setattr(models, "conversion_source", lambda p: "pytorch_model.bin")
    row = {
        "file": path.name,
        "file_bytes": 7,
        "file_sha256": file_hash(path),
        "bytes": 1,
        "sha256": min(OVERWRITTEN),
    }
    record = tmp_path / "conversion.json"
    record.write_text(json.dumps({"pytorch_model.bin": row}))
    with pytest.raises(ValueError, match="overwritten"):
        intact_files(tmp_path, "EleutherAI/pythia-2.8b-deduped")


def test_parent_check_ignores_masks_and_no_parameter():
    parent = tiny_model("target", "cpu")
    step0 = copy.deepcopy(parent)
    attention = step0.gpt_neox.layers[0].attention
    attention.register_buffer("masked_bias", torch.tensor(-1e9))
    verify_parent(parent, step0)
    attention.dense.bias[0] += 1e-6
    with pytest.raises(ValueError, match="differs from parent"):
        verify_parent(parent, step0)
