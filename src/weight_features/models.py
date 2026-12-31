"""Read native, pinned models without folding norms or centering weights."""

from __future__ import annotations

import gc
import hashlib
import json
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from .data import check_shards
from .spectral import stiefel

# Every listed repository needs an explicit step. The deduplicated runs are
# separate uploads. No step of them is known to be corrupt, and the faults of
# the other runs do not carry over.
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
    "EleutherAI/pythia-1b-deduped": set(),
    "EleutherAI/pythia-2.8b-deduped": set(),
    "EleutherAI/pythia-12b-deduped": set(),
}
LOSS_OUTLIERS = {35000, 36000, 44000, 49000, 51000, 59000}
SHARDED = {"EleutherAI/pythia-2.8b", "EleutherAI/pythia-12b"}
# Single files of these repositories that several steps share, so that they cannot be
# the weights of the step that lists them. The first two are the final model.
OVERWRITTEN = {
    "ab496f1c3fd79e3c749a9d5414136a2c8e4224f94eecb261970315cdb0f813fe",
    "36f0f93d1f5d44ca9c48a602c0788001a36ec10db9d1b84a40b81799d724c4f6",
    "16c5e7ceda7b7254039d7a5894a939ddd01d2381e4552a1626b60751cc0c1abb",
    "d2f7783726f0fdc1c0b3c6dd5b4155eb5f4df060d4aea43b29f5514d0b1a247a",
}
# The only single file of a SHARDED repository that is accepted: the final step of
# Pythia-2.8B, which ships no index. Its revision, size and hash are all fixed.
SINGLE_FILES = {
    ("EleutherAI/pythia-2.8b", "dbe7ae300a54abcdc475a33907b3dff81d25709f"): {
        "step": 143000,
        "file": "model.safetensors",
        "bytes": 5550463728,
        "sha256": "462f2b960062159c3779eb1cfe5829783ea72da66b020bcbabf86bc6dd33063c",
    }
}
# Causal masks and rotary frequencies that older GPT-NeoX files store. They follow
# from the configuration and are never trained.
FIXED_BUFFERS = (
    ".attention.bias",
    ".attention.masked_bias",
    ".attention.rotary_emb.inv_freq",
    ".attn.bias",
    ".attn.masked_bias",
    ".rotary_emb.inv_freq",
)
# FP32 weights above this size do not fit next to their activations on a GPU
# with less memory than LARGE_VRAM.
LARGE_MODEL = 8_000_000_000
LARGE_VRAM = 60 << 30
# Memory for activations and the CUDA context that each GPU keeps free.
HEADROOM = 2 << 30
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
    "chat_template.jinja",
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
PICKLED_FILES = [
    "pytorch_model.bin",
    "pytorch_model-*-of-*.bin",
    "pytorch_model.bin.index.json",
]


def check_step(repo, step, *, weights_only=False):
    """Reject corrupt uploads. A step must identify the revision it describes."""
    if step is not None and (type(step) is not int or step < 0):
        raise ValueError(f"step must be a nonnegative integer for {repo}: {step!r}")
    if repo in BAD_STEPS and (step is None or step in BAD_STEPS[repo]):
        raise ValueError(f"missing or corrupt step for {repo}: {step}")
    if repo == "EleutherAI/pythia-12b" and not weights_only and step in LOSS_OUTLIERS:
        raise ValueError("excluded loss outlier")


def snapshot(
    repo, revision, step=None, *, weights_only=False, cache=None, tokenizer=False
):
    """Offline by construction. Never silently accept a moving ref."""
    if not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("require an immutable revision")
    if not tokenizer:
        # A corrupt upload of weights leaves the vocabulary of its run intact.
        check_step(repo, step, weights_only=weights_only)
        check_single_step(repo, revision, step)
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


def check_single_step(repo, revision, step):
    known = single_file(repo, revision)
    if known and step != known["step"]:
        raise ValueError("single file revision requires its recorded step")


def single_file(repo, revision):
    """The record of an accepted single file, or None if this revision has none."""
    return SINGLE_FILES.get((repo, revision))


def weight_files(root, repo):
    """The weight files of a snapshot. An index always wins over a single file."""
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
        check_shards({"path": repo}, files, first=1)
        return [index] + [root / f for f in files]
    if repo in SHARDED:
        # A snapshot folder is named by its revision.
        known = single_file(repo, root.name)
        path = root / "model.safetensors"
        if known is None or (path.is_file() and path.stat().st_size != known["bytes"]):
            raise ValueError(f"require verified shards for {repo}")
    return [root / "model.safetensors"]


_HASHED = {}


def content_hash(path):
    """SHA-256 of a file, computed once per process while the file is unchanged."""
    stat = path.stat()
    key = str(path), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino
    if key not in _HASHED:
        with open(path, "rb") as stream:
            _HASHED[key] = hashlib.file_digest(stream, "sha256").hexdigest()
    return _HASHED[key]


# Header field in which a converted file names the pickled one that it was made from.
CONVERTED = "converted_from"


def conversion_source(path):
    """The pickled file behind a converted one, or None if it was published."""
    from safetensors import SafetensorError, safe_open

    if not path.is_file():
        return None
    try:
        with safe_open(path, framework="pt") as stored:
            return (stored.metadata() or {}).get(CONVERTED)
    except SafetensorError:
        # An unreadable file names no source. Whoever loads it reports the damage.
        return None


def intact_files(root, repo):
    """weight_files(), after a check of converted ones against their record.

    The Hub vouches for published files. A converted file has only the hash that
    was recorded when it was compared with its pickled source. Any later change
    would mix two sets of weights under one revision.
    """
    files = weight_files(root, repo)
    path = root / "conversion.json"
    known = single_file(repo, root.name)
    if known is not None and len(files) == 1:
        if path.is_file() or content_hash(files[0]) != known["sha256"]:
            raise ValueError(f"the single file of {repo} is not the recorded one")
        return files
    if not path.is_file():
        if any(conversion_source(p) for p in files if p.suffix == ".safetensors"):
            raise ValueError(
                f"converted weights of {repo} have no record. Stage this revision again."
            )
        return files
    try:
        rows = json.loads(path.read_text()).values()
        recorded = {
            row["file"]: (row["file_bytes"], row["file_sha256"]) for row in rows
        }
        sources = {row.get("sha256") for row in rows}
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"invalid conversion record for {repo}") from exc
    if sources & OVERWRITTEN:
        raise ValueError(f"{repo} was converted from an overwritten file")
    shards = {p.name: p for p in files if p.suffix == ".safetensors"}
    if set(recorded) != set(shards):
        raise ValueError(f"conversion record of {repo} names other shards")
    for name, (size, sha) in recorded.items():
        if shards[name].stat().st_size != size or content_hash(shards[name]) != sha:
            raise ValueError(
                f"converted shard {name} of {repo} differs from its record. "
                "Stage this revision again."
            )
    return files


def tensors(root, repo):
    """Map each published tensor name to its local safetensors file."""
    from safetensors import safe_open

    owners = {}
    for path in intact_files(root, repo):
        if path.suffix == ".safetensors":
            with safe_open(path, framework="pt") as stored:
                owners.update(dict.fromkeys(stored.keys(), path))
    return owners


def parameter_count(root, repo):
    """Count published entries from the file headers, without loading them."""
    from safetensors import safe_open

    total = 0
    for path in {*tensors(root, repo).values()}:
        with safe_open(path, framework="pt") as stored:
            shapes = [stored.get_slice(x).get_shape() for x in list(stored.keys())]
            total += sum(torch.Size(shape).numel() for shape in shapes)
    return total


WRITES = {
    "down": r"mlp\.(?:dense_4h_to_h|c_proj|down_proj)",
    "o_proj": r"(?:attention\.dense|attn\.c_proj|self_attn\.o_proj)",
    "value": r"(?:attention\.query_key_value|self_attn\.v_proj)",
    "up": r"mlp\.up_proj",
    "down_norm": "post_feedforward_layernorm",
    "o_proj_norm": "post_attention_layernorm",
}


def stored_write(spec, index, pathway="down"):
    """One released write of a block, in its dtype and before canonical form.

    pathway is down for the MLP and o_proj for the output projection of attention.
    """
    from safetensors import safe_open

    owners = tensors(snapshot(**spec), spec["repo"])
    pattern = re.compile(rf"(?:.*\.)?(?:layers|h)\.{index}\.{WRITES[pathway]}\.weight")
    names = [name for name in owners if pattern.fullmatch(name)]
    if len(names) != 1:
        kind = "MLP" if pathway == "down" else "attention"
        raise ValueError(f"no unique {kind} write for layer {index} in {spec['repo']}")
    with safe_open(owners[names[0]], framework="pt") as stored:
        value = stored.get_tensor(names[0])
    if not value.is_floating_point():
        raise ValueError("the released MLP write is not a floating-point matrix")
    return value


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
    if spec.get("weights_only"):
        raise ValueError("a weights-only checkpoint cannot run a forward pass")
    root = snapshot(**spec, cache=cache)
    files = intact_files(root, spec["repo"])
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
    if not factory:
        for layer in layers(model):
            for module in (layer.down, layer.out):
                module._wf_checkpoint = spec
    return place(model.eval().float(), device)


def video_memory(device):
    return torch.cuda.get_device_properties(device).total_memory


def balanced(parameters, device):
    """Whether FP32 weights of this size have to be split over the visible GPUs."""
    device = torch.device(device)
    if device.type != "cuda":
        return False
    needed, single = 4 * parameters, video_memory(device)
    if single >= needed + HEADROOM and (
        parameters <= LARGE_MODEL or single >= LARGE_VRAM
    ):
        return False
    count = torch.cuda.device_count()
    room = sum(video_memory(i) - HEADROOM for i in range(count))
    if count < 2 or room < needed:
        raise RuntimeError(
            f"{parameters / 1e9:.1f}B parameters need {needed / 2**30:.0f} GiB in "
            f"FP32, and {count} visible GPU(s) leave {max(0, room) / 2**30:.0f} GiB "
            "for weights. Above 8B, use one GPU with at least 60 GiB or several "
            "smaller ones."
        )
    return True


def check_pair(parameters, device):
    """Refuse two FP32 models of this size that one GPU cannot hold together."""
    device = torch.device(device)
    if device.type != "cuda":
        return
    needed, room = 8 * parameters, video_memory(device) - HEADROOM
    if needed > room:
        raise RuntimeError(
            f"this command keeps two models on one GPU, which need "
            f"{needed / 2**30:.0f} GiB in FP32 where {max(0, room) / 2**30:.0f} GiB "
            "are free for weights. intervene --layers loads one at a time."
        )


def place(model, device):
    """Move a model to its device, or over all visible GPUs if it is too large.

    The split follows the "balanced" device map of transformers. It is applied
    here because the inactive model of a pair waits on the CPU.
    """
    if not balanced(sum(p.numel() for p in model.parameters()), device):
        return model.to(device)
    from accelerate import dispatch_model, infer_auto_device_map
    from accelerate.utils import get_balanced_memory

    whole = list(getattr(model, "_no_split_modules", None) or [])
    memory = get_balanced_memory(model, no_split_module_classes=whole)
    memory["cpu"] = 0
    chart = infer_auto_device_map(
        model, max_memory=memory, no_split_module_classes=whole
    )
    if {"cpu", "disk"} & {str(target) for target in chart.values()}:
        raise RuntimeError("the visible GPUs cannot hold this model in FP32")
    return dispatch_model(model, device_map=chart)


def evict(model):
    """Return a model to the CPU and remove any split over several GPUs."""
    if getattr(model, "hf_device_map", None):
        from accelerate.hooks import remove_hook_from_submodules

        remove_hook_from_submodules(model)
        del model.hf_device_map
    # A dispatched model wraps its own method to warn about moves.
    nn.Module.to(model, "cpu")
    if torch.cuda.is_initialized():
        gc.collect()
        torch.cuda.empty_cache()


class Slot:
    """Keep at most one model on the accelerator. Without a device nothing moves."""

    def __init__(self, device=None):
        self.device = device
        self.model = None

    def use(self, model):
        if self.device is not None and model is not self.model:
            self.clear()
            place(model, self.device)
            self.model = model
        return model

    def clear(self):
        if self.model is not None:
            evict(self.model)
            self.model = None


@torch.no_grad()
def verify_parent(parent, step0, device=None):
    """Compare all weights where they are, then probe one model at a time."""
    if getattr(parent.config, "use_parallel_residual", None) != getattr(
        step0.config, "use_parallel_residual", None
    ):
        raise ValueError("stage step0 residual architecture differs from parent")

    def learned(model):
        """Every tensor of a model except fixed buffers that some files omit."""
        parameters = {name for name, _ in model.named_parameters()}
        return {
            name: value
            for name, value in model.state_dict().items()
            if name in parameters or not name.endswith(FIXED_BUFFERS)
        }

    left, right = learned(parent), learned(step0)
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
        return logits.cpu()

    slot = Slot(device)
    logits = [probe(slot.use(model)) for model in (parent, step0)]
    slot.clear()
    if not torch.allclose(*logits, atol=1e-6, rtol=1e-5):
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
        """Frobenius norms of both writes, whichever device holds the layer.

        A child is rescaled to the norms of its parent. The parent may wait on the
        CPU or occupy the GPU, so the sums always run on the CPU in FP64.
        """
        # tr((OV)' OV) = tr((O' O)(V V')). Avoid materializing H dense writes.
        total = 0.0
        for p in range(self.heads):
            o, v = [x.cpu().double() for x in self.factors(p)[:2]]
            total += ((o.T @ o) * (v @ v.T)).sum()
        return self.W_down.cpu().double().norm(), total.sqrt()

    @torch.no_grad()
    def canonicalize(self, parent=None, *, raw=False):
        """Operate on FP32 models. Canonicalize the parent before its children."""
        if raw:
            return
        if weight(self.down).dtype != torch.float32:
            raise ValueError("canonicalization requires FP32")
        if self.gate is not None:
            norms = weight(self.up).norm(dim=1)
            self.down._wf_scale = norms.cpu()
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
                module._wf_scale = getattr(module, "_wf_scale", 1.0) * scale
                module.weight.mul_(scale)
                if module.bias is not None:
                    module.bias.mul_(scale)
                norm.variance_epsilon *= scale**2


def check_layers(model, indices):
    """Negative indices would silently select a layer from the end."""
    depth = len(layers(model))
    if any(type(i) is not int or not 0 <= i < depth for i in indices):
        raise ValueError(f"layer out of range for a model of {depth} layers")


def layers(model):
    if hasattr(model, "gpt_neox"):
        blocks = model.gpt_neox.layers
    elif hasattr(model, "transformer"):
        blocks = model.transformer.h
    else:
        blocks = model.model.layers
    return [Layer(block, model.config.num_attention_heads) for block in blocks]
