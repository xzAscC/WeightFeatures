import copy

import pytest
import torch
import transformers as hf

from weight_features.capture import (
    ProjectionStream,
    capture,
    decontaminate,
    head_inputs,
    read_position,
)
from weight_features.models import (
    bias,
    layers,
    load_checkpoint,
    snapshot,
    verify_parent,
    weight_files,
)


def tiny(kind, depth=1):
    opts = {
        "num_hidden_layers": depth,
        "num_attention_heads": 4,
        "hidden_size": 32,
        "vocab_size": 64,
        "intermediate_size": 48,
        "max_position_embeddings": 64,
        "pad_token_id": 0,
        "bos_token_id": 1,
        "eos_token_id": 2,
    }
    if kind == "gpt2":
        cfg = hf.GPT2Config(
            n_layer=depth, n_head=4, n_embd=32, n_positions=64, vocab_size=64
        )
    elif kind == "gpt_neox":
        cfg = hf.GPTNeoXConfig(**opts, use_parallel_residual=True)
    else:
        opts.update(num_key_value_heads=2, rms_norm_eps=3e-5)
        if kind == "olmo3":
            opts.update(sliding_window=3, layer_types=["sliding_attention"] * depth)
        if kind == "llama":
            opts.update(mlp_bias=True, attention_bias=True)
        cfg = hf.AutoConfig.for_model(kind, **opts)
    cfg._attn_implementation = "eager"
    return hf.AutoModelForCausalLM.from_config(cfg).float().eval()


@pytest.mark.parametrize(
    "kind", ["gpt_neox", "gpt2", "llama", "olmo2", "olmo3", "smollm3", "apertus"]
)
@torch.no_grad()
def test_project_stops_after_capture_and_matches_full_forward(kind, monkeypatch):
    from weight_features import experiments
    from weight_features.data import Panel

    model = tiny(kind, depth=2)
    first, second = layers(model)
    panel = Panel([[1, 3, 4, 5], [1, 2], [1, 6, 7]])
    calls = []
    run = experiments.run_model

    def full_forward(model, ids, mask, attention, *, stop_after):
        assert stop_after is first.block
        run(model, ids, mask, attention)

    with second.block.register_forward_hook(lambda *_: calls.append(1)):
        for head in (None, 1):
            basis = experiments.spectrum(first, head).v
            args = model, first, panel, basis, {"batch": 2}, head
            calls.clear()
            actual, src = experiments.project(*args)
            assert not calls
            with monkeypatch.context() as patch:
                patch.setattr(experiments, "run_model", full_forward)
                expected, full_src = experiments.project(*args)
            assert len(calls) == 2 and torch.equal(actual, expected)
            if head is None:
                assert src is full_src is None
            else:
                assert torch.equal(src, full_src)


@pytest.mark.parametrize(
    "kind", ["gpt_neox", "gpt2", "llama", "olmo2", "olmo3", "smollm3", "apertus"]
)
@torch.no_grad()
def test_native_write(kind):
    model = tiny(kind)
    block = layers(model)[0]
    for name, param in model.named_parameters():
        if name.endswith("bias"):
            param.uniform_(-0.05, 0.05)
    ids = torch.randint(1, 60, (5, 8))
    pos = torch.tensor([1, 2, 4, 6, 7])
    original = model(ids).logits
    parent = copy.deepcopy(block)
    parent.canonicalize()
    if block.post:
        assert block.mlp_post.variance_epsilon == 3e-5
        block.down.weight.mul_(2)
        block.out.weight.mul_(2)
        original = model(ids).logits
    block.canonicalize(parent)
    if block.gate is not None:
        from weight_features.models import weight

        torch.testing.assert_close(weight(block.up).norm(dim=1), torch.ones(48))
    if block.post:
        torch.testing.assert_close(block.write_norms(), parent.write_norms())
    written = {}

    def consume(kind, p, z, source):
        written[kind, p] = z

    outputs = {}

    def save(key):
        def hook(module, args, out):
            value = out[0] if isinstance(out, tuple) else out
            outputs[key] = value[torch.arange(len(ids)), pos]

        return hook

    handles = [
        block.attn.register_forward_hook(save("a")),
        block.block.mlp.register_forward_hook(save("m")),
    ]
    with capture(block, ids, pos, consume):
        logits = model(ids, output_attentions=True, use_cache=False).logits
    for h in handles:
        h.remove()
    torch.testing.assert_close(original, logits, atol=2e-6, rtol=1e-5)
    mlp = written["mlp", None] @ block.W_down.T + bias(block.down)
    ov = (
        sum(written["ov", p] @ block.ov(p).T for p in range(4)) + block.attention_bias()
    )
    for observed, expected, post in [
        (mlp, outputs["m"], block.mlp_post),
        (ov, outputs["a"], block.attn_post),
    ]:
        torch.testing.assert_close(observed, expected, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(post(observed), post(expected), atol=1e-5, rtol=1e-5)


def test_pinned_cache_and_identity(tmp_path):
    model = tiny("gpt_neox")
    repo = "local/model"
    rev = "a" * 40
    root = tmp_path / "models--local--model" / "snapshots" / rev
    model.save_pretrained(root, max_shard_size="12KB")
    (root / "model.safetensors").write_bytes(b"wrong")
    other = load_checkpoint({"repo": repo, "revision": rev}, cache=tmp_path)
    verify_parent(model, other)
    with torch.no_grad():
        next(other.parameters()).add_(1)
    with pytest.raises(ValueError, match="step0"):
        verify_parent(model, other)
    with pytest.raises(ValueError, match="shards"):
        weight_files(tmp_path, "EleutherAI/pythia-2.8b")
    with pytest.raises(ValueError, match="corrupt"):
        snapshot("EleutherAI/pythia-2.8b", rev, 53000)
    with pytest.raises(ValueError, match="immutable"):
        snapshot(repo, "main")


def test_sources_filter_and_moments():
    ids = torch.tensor([[0, 4, 7]])
    z, source = head_inputs(
        torch.eye(3)[None],
        torch.tensor([[[[0.6, 0.3, 0.1]]]]),
        ids,
        torch.tensor([0]),
        0,
        torch.tensor([[1, 0, 1]]),
    )
    assert source.item() == 7
    torch.testing.assert_close(z.flatten(), torch.tensor([0.6, 0.3, 0.1]))

    class Tokens:
        all_special_ids = (0, 1)

        def decode(self, ids):
            return ["a", "b", " ", "\n", "//"][ids[0]]

    assert read_position(list(range(5)), Tokens()) == 4
    assert read_position(list(range(5)), Tokens(), decision=1) == 1
    assert list(
        decontaminate(
            [range(13), range(12), range(20, 33)], [range(13)], [range(20, 33)]
        )
    ) == [range(12)]
    stream = ProjectionStream(torch.eye(3), 2)
    stream.update(torch.eye(3), [1, 1, 1], ["a"] * 3)
    stream.update(torch.eye(3) * 2, [1, 1, 1], ["a"] * 3)
    assert stream.groups[1, "a"][0] == 6
    assert stream.groups[1, "a"][2].tolist() == [5] * 3
    assert stream.top[0, :3].tolist() == [2] * 3


def test_forward_equivalence_required_with_identical_state():
    model = tiny("gpt_neox")
    step = copy.deepcopy(model)
    layers(step)[0].block.use_parallel_residual = False
    with pytest.raises(ValueError, match="forward logits"):
        verify_parent(model, step)
    step = copy.deepcopy(model)
    layers(step)[0].out.register_forward_hook(lambda mod, args, out: out + 0.1)
    with pytest.raises(AssertionError):
        verify_parent(model, step)


@torch.no_grad()
def test_wide_cancellation_uses_output_scale_and_rejects_real_error():
    from types import SimpleNamespace

    down = torch.nn.Linear(11000, 4, bias=False)
    down.weight[0].zero_()
    down.weight[1].fill_(1e-3)
    layer = SimpleNamespace(down=down, W_down=down.weight)
    ids = torch.ones(1, 1, dtype=torch.long)

    def replay(error):
        def perturb(module, args, output):
            output[..., 0] += error

        hook = down.register_forward_hook(perturb)
        try:
            with capture(
                layer, ids, ids[:, 0] - 1, lambda *_: None, heads=[], verify=True
            ):
                down(torch.ones(1, 1, 11000))
        finally:
            hook.remove()

    replay(2e-4)
    with pytest.raises(AssertionError):
        replay(0.1)
