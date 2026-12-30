"""Read native, pinned models without folding norms or centering weights."""

from __future__ import annotations

import json
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from .spectral import stiefel

BAD_STEPS = {
    "EleutherAI/pythia-1b": {116000},
    "EleutherAI/pythia-2.8b": {
        26000,
        53000,
        54000,
        56000,
        57000,
        58000,
        59000,
        61000,
        62000,
        63000,
        64000,
        103000,
    },
    "EleutherAI/pythia-12b": {50000, 58000},
}
LOSS_OUTLIERS = {35000, 36000, 44000, 49000, 51000, 59000}
TOKENIZER_FILES = [
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "tokenizer.model",
    "spiece.model",
    "vocab.txt",
    "vocab.json",
    "merges.txt",
]
VOCABULARIES = (
    {"tokenizer.json"},
    {"vocab.txt"},
    {"tokenizer.model"},
    {"spiece.model"},
    {"vocab.json", "merges.txt"},
)
WEIGHT_FILES = [
    "config.json",
    "model.safetensors",
    "model-*-of-*.safetensors",
    "model.safetensors.index.json",
]


def snapshot(
    repo, revision, step=None, *, weights_only=False, cache=None, tokenizer=False
):
    """Offline by construction. Never silently accept a moving ref."""
    if not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("require an immutable revision")
    if repo in BAD_STEPS and (not isinstance(step, int) or step in BAD_STEPS[repo]):
        raise ValueError(f"missing or corrupt step for {repo}: {step}")
    if repo == "EleutherAI/pythia-12b" and not weights_only and step in LOSS_OUTLIERS:
        raise ValueError("excluded loss outlier")
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            repo,
            revision=revision,
            local_files_only=True,
            cache_dir=cache,
            allow_patterns=TOKENIZER_FILES if tokenizer else WEIGHT_FILES,
        )
    )


def weight_files(root, repo):
    index = root / "model.safetensors.index.json"
    if index.is_file():
        files = sorted(set(json.loads(index.read_text())["weight_map"].values()))
        if not files or any(
            Path(f).name != f
            or not f.endswith(".safetensors")
            or f == "model.safetensors"
            for f in files
        ):
            raise ValueError("invalid sharded index")
        return [index] + [root / f for f in files]
    if repo == "EleutherAI/pythia-2.8b":
        raise ValueError("require verified shards for Pythia 2.8B")
    return [root / "model.safetensors"]


def classifier_files(spec):
    """Return the pinned weights, preferring safetensors, and tokenizer files."""
    root = snapshot(spec["repo"], spec["revision"])
    weights = root / "model.safetensors"
    if not weights.is_file():
        weights = root / "pytorch_model.bin"
    files = [root / "config.json", weights]
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(path)
    names = [name for name in TOKENIZER_FILES if (root / name).is_file()]
    # Without a vocabulary transformers builds one of only five special tokens.
    if not any(vocabulary <= set(names) for vocabulary in VOCABULARIES):
        raise FileNotFoundError(f"no tokenizer vocabulary for {spec['repo']}")
    return files + [root / name for name in names if name != "config.json"]


def load_classifier(spec, device="cpu"):
    """Load a pinned reward classifier as an in-memory pipeline.

    Two public reward models only ship pickled weights. These are read with the
    restricted tensor unpickler and never execute repository code.
    """
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        pipeline,
    )

    files = classifier_files(spec)
    options = {"local_files_only": True, "trust_remote_code": False}
    with tempfile.TemporaryDirectory() as tmp:
        for f in files:
            (Path(tmp) / f.name).symlink_to(f.resolve(strict=True))
        model, info = AutoModelForSequenceClassification.from_pretrained(
            tmp,
            dtype=torch.float32,
            use_safetensors=files[1].suffix == ".safetensors",
            weights_only=True,
            output_loading_info=True,
            **options,
        )
        tokenizer = AutoTokenizer.from_pretrained(tmp, **options)
    for field in ("missing_keys", "mismatched_keys", "error_msgs"):
        if info.get(field):
            raise ValueError(f"incomplete classifier: {info[field]}")
    if spec["positive_label"] not in model.config.id2label.values():
        raise ValueError(f"classifier has no label {spec['positive_label']}")
    embeddings = model.get_input_embeddings().num_embeddings
    if tokenizer.vocab_size <= 16 or len(tokenizer) > embeddings:
        raise ValueError(
            f"classifier vocabulary of {len(tokenizer)} does not fit {embeddings}"
        )
    return pipeline(
        "text-classification", model=model.eval(), tokenizer=tokenizer, device=device
    )


def load_checkpoint(spec, device="cpu", *, cache=None, factory=None):
    """Only expose the preferred weight set to HF, even in mixed caches.

    For custom architectures pass a locally reviewed factory(directory) that
    consumes converted safetensors. No remote Python is run.
    """
    root = snapshot(**spec, cache=cache)
    files = weight_files(root, spec["repo"])
    with tempfile.TemporaryDirectory() as tmp:
        for f in [root / "config.json", *files]:
            (Path(tmp) / f.name).symlink_to(f.resolve(strict=True))
        if factory:
            model = factory(tmp)
        else:
            from transformers import AutoModelForCausalLM

            model, info = AutoModelForCausalLM.from_pretrained(
                tmp,
                local_files_only=True,
                trust_remote_code=False,
                attn_implementation="eager",
                dtype=torch.float32,
                use_safetensors=True,
                output_loading_info=True,
            )
            for field in ("missing_keys", "mismatched_keys", "error_msgs"):
                if info.get(field):
                    raise ValueError(f"incomplete checkpoint: {info[field]}")
    for name, p in model.named_parameters():
        if not torch.isfinite(p).all():
            raise FloatingPointError(name)
    return model.eval().float().to(device)


@torch.no_grad()
def verify_parent(parent, step0):
    if getattr(parent.config, "use_parallel_residual", None) != getattr(
        step0.config, "use_parallel_residual", None
    ):
        raise ValueError("stage step0 residual architecture differs from parent")
    left, right = parent.state_dict(), step0.state_dict()
    if left.keys() != right.keys():
        raise ValueError("parent parameter sets differ")
    for key, value in left.items():
        if not torch.equal(value, right[key]):
            raise ValueError(f"stage step0 differs from parent at {key}")

    from contextlib import ExitStack

    from .capture import capture

    def probe(model):
        ids = torch.tensor([[1, 2, 3, 4]], device=next(model.parameters()).device)
        with ExitStack() as hooks:
            for layer in layers(model):
                hooks.enter_context(
                    capture(
                        layer, ids, ids.new_tensor([3]), lambda *_: None, verify=True
                    )
                )
            logits = model(ids, output_attentions=True, use_cache=False).logits.float()
        if not torch.isfinite(logits).all():
            raise ValueError("nonfinite parent probe")
        return logits

    if not torch.allclose(probe(parent), probe(step0), atol=1e-6, rtol=1e-5):
        raise ValueError("stage step0 forward logits differ from parent")


def weight(module):
    """Use [output, input] for both HF Conv1D and nn.Linear."""
    w = module.weight.detach()
    return w.T if type(module).__name__ == "Conv1D" else w


def bias(module):
    w = weight(module)
    return (
        module.bias.detach().float()
        if module.bias is not None
        else w.new_zeros(w.shape[0], dtype=torch.float32)
    )


@dataclass
class Layer:
    block: nn.Module
    heads: int

    def __post_init__(self):
        b, m = self.block, self.block.mlp
        self.post = hasattr(b, "post_feedforward_layernorm")
        self.parallel = getattr(b, "use_parallel_residual", False)
        self.gate = None
        if hasattr(b, "attention"):
            self.attn, self.out = b.attention, b.attention.dense
            self.up, self.down = m.dense_h_to_4h, m.dense_4h_to_h
            self.read_norm = b.post_attention_layernorm
            self.attn_norm = b.input_layernorm
        elif hasattr(b, "attn"):
            self.attn, self.out = b.attn, b.attn.c_proj
            self.up, self.down = m.c_fc, m.c_proj
            self.gate = getattr(m, "c_fc2", None)
            self.read_norm, self.attn_norm = b.ln_2, b.ln_1
        else:
            self.attn, self.out = b.self_attn, b.self_attn.o_proj
            self.up, self.down = m.up_proj, m.down_proj
            self.gate = getattr(m, "gate_proj", None)
            if self.post:
                self.read_norm = self.attn_norm = nn.Identity()
            elif hasattr(b, "feedforward_layernorm"):
                self.read_norm, self.attn_norm = (
                    b.feedforward_layernorm,
                    b.attention_layernorm,
                )
            else:
                self.read_norm, self.attn_norm = (
                    b.post_attention_layernorm,
                    b.input_layernorm,
                )
        self.head_dim = weight(self.out).shape[1] // self.heads
        self.mlp_post = b.post_feedforward_layernorm if self.post else nn.Identity()
        self.attn_post = b.post_attention_layernorm if self.post else nn.Identity()

    @property
    def W_down(self):
        return weight(self.down).float()

    def factors(self, p):
        """Output slice, value slice and value bias for query head p."""
        if not 0 <= p < self.heads:
            raise IndexError(p)
        h = self.head_dim
        op = weight(self.out)[:, p * h : (p + 1) * h]
        if hasattr(self.attn, "query_key_value"):
            v = self.attn.query_key_value
            start = (3 * p + 2) * h  # interleaved QKV
        elif hasattr(self.attn, "c_attn"):
            v = self.attn.c_attn
            start = (2 * self.heads + p) * h
        else:
            v = self.attn.v_proj
            groups = weight(v).shape[0] // h
            if self.heads % groups:
                raise ValueError("invalid GQA group size")
            start = (p // (self.heads // groups)) * h
        return (
            op.float(),
            weight(v)[start : start + h].float(),
            bias(v)[start : start + h],
        )

    def ov(self, p):
        o, v, _ = self.factors(p)
        return o @ v

    def rotated_write(self, head, seed):
        """Rotate a measurement copy so deeper layers still see native inputs."""
        if head is None:
            write = self.W_down
        else:
            o, write, _ = self.factors(head)
        rng = torch.Generator(device=write.device).manual_seed(seed)
        d = write.size(1)
        rotated = write @ stiefel(d, d, rng)
        return rotated if head is None else o @ rotated

    def attention_bias(self):
        result = bias(self.out).clone()
        for p in range(self.heads):
            o, _, b = self.factors(p)
            result += o @ b
        return result

    def write_norms(self):
        # tr((OV)' OV) = tr((O' O)(V V')). Avoid materializing H dense writes.
        total = 0.0
        for p in range(self.heads):
            o, v, _ = self.factors(p)
            total += ((o.T @ o) * (v @ v.T)).sum()
        return self.W_down.norm(), total.sqrt()

    @torch.no_grad()
    def canonicalize(self, parent=None, *, raw=False):
        """Operate on FP32 models. Canonicalize the parent before its children."""
        if raw:
            return
        if weight(self.down).dtype != torch.float32:
            raise ValueError("canonicalization requires FP32")
        if self.gate is not None:
            norms = weight(self.up).norm(dim=1)
            if (norms == 0).any():
                raise ValueError("zero up row")
            weight(self.up).div_(norms[:, None])
            if self.up.bias is not None:
                self.up.bias.div_(norms)
            weight(self.down).mul_(norms)
        if self.post and parent is not None:
            for module, norm, target, current in zip(
                (self.down, self.out),
                (self.mlp_post, self.attn_post),
                parent.write_norms(),
                self.write_norms(),
                strict=True,
            ):
                if min(target, current) <= 0:
                    raise ValueError("degenerate write")
                scale = (target / current).item()
                module.weight.mul_(scale)
                if module.bias is not None:
                    module.bias.mul_(scale)
                norm.variance_epsilon *= scale**2


def layers(model):
    if hasattr(model, "gpt_neox"):
        blocks = model.gpt_neox.layers
    elif hasattr(model, "transformer"):
        blocks = model.transformer.h
    else:
        blocks = model.model.layers
    return [Layer(block, model.config.num_attention_heads) for block in blocks]
