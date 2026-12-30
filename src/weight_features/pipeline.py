"""Offline CLI. The fingerprint identifies an immutable unit of work."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import tempfile
from functools import partial
from pathlib import Path

import torch
import yaml

from . import experiments
from .causal import fixture_score, intervene, scorer
from .data import build, digest, fixture, records, screened, validate_revision
from .evaluation import associate
from .models import (
    classifier_files,
    layers,
    load_checkpoint,
    load_classifier,
    snapshot,
    verify_parent,
    weight_files,
)
from .spectral import svd

COMMANDS = ("sanity", "prepare-data", "track", "shift", "associate", "intervene")
# Whether the exclusion corpus holds all training text between parent and target.
COVERAGE = ("verified", "unverified_external_posttraining", "unverified_pretraining")


def atomic(path, payload):
    text = json.dumps(payload, sort_keys=True, allow_nan=False, indent=2) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def file_hash(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def shard(path, command, key, compute):
    if path.exists():
        obj = json.loads(path.read_text())
        if (
            obj["fingerprint"] != key
            or obj["command"] != command
            or obj["digest"] != digest(obj["result"])
        ):
            raise ValueError(f"incompatible artifact at {path}")
    else:
        result = compute()
        obj = {
            "schema": 1,
            "fingerprint": key,
            "command": command,
            "result": result,
            "digest": digest(result),
        }
        atomic(path, obj)
    return obj["result"]


def tiny_model(which, device):
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

    cfg = GPTNeoXConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        bos_token_id=0,
        eos_token_id=0,
        max_position_embeddings=64,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        use_parallel_residual=True,
    )
    cfg._attn_implementation = "eager"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(201 if which == "initial" else 202)
        m = GPTNeoXForCausalLM(cfg)
        if which == "target":
            for p in m.parameters():
                p.add_(0.004 * torch.randn_like(p))
    return m.to(device).eval()


def validate_fixture(cfg):
    enabled = cfg.get("fixture", False)
    if not isinstance(enabled, bool) or (
        enabled
        and any(
            key in cfg
            for key in (
                "parent",
                "initial",
                "target",
                "step0",
                "stages",
                "classifiers",
            )
        )
    ):
        raise ValueError("fixture must be boolean and incompatible with checkpoints")


def validate_classifiers(cfg):
    """Pin each reward classifier, its label and its orientation explicitly."""
    fields = {"repo", "revision", "positive_label", "negative_reward", "tokens"}
    for name, spec in cfg.get("classifiers", {}).items():
        if name == "risk":
            raise ValueError("risk must use generation-free refusal probes")
        if name not in cfg["axes"] or set(spec) - {"batch"} != fields:
            raise ValueError(f"invalid classifier for {name}")
        validate_revision(spec)
        if (
            not isinstance(spec["positive_label"], str)
            or not isinstance(spec["negative_reward"], bool)
            or any(
                type(spec.get(key, 1)) is not int or spec.get(key, 1) < 1
                for key in ("tokens", "batch")
            )
        ):
            raise ValueError(f"invalid classifier for {name}")


def active_classifiers(cfg):
    """Classifiers outside the triad score nothing and need not be cached."""
    return {
        name: spec
        for name, spec in cfg.get("classifiers", {}).items()
        if name in cfg["triad"]
    }


def stage_training(cfg):
    """Return the configured claim. Unstated coverage is never verified."""
    coverage = cfg.get("stage_training_coverage", COVERAGE[1])
    if coverage not in COVERAGE:
        raise ValueError("unknown stage-training coverage")
    return {
        "key": cfg.get("stage_training_key", "stage-training"),
        "coverage": coverage,
    }


def check_training(root, cfg, inputs):
    """Keep "verified" only if the build manifest proves the exclusion corpus."""
    training = stage_training(cfg)
    if training["coverage"] != "verified":
        return training
    path = root / "manifest.json"
    manifest = json.loads(path.read_text()) if path.is_file() else {}
    rows = {
        (s.get("path"), s.get("revision"), s.get("split", "train")): s.get("rows", 0)
        for s in manifest.get("stage_training", {}).get("sources", ())
    }
    recorded = manifest.get("files", {}).get("stage-training.jsonl")
    if (
        recorded is None
        or recorded != inputs.get("stage-training")
        or not all(
            rows.get((s["path"], s["revision"], s.get("split", "train")), 0) > 0
            for s in cfg["catalog"][training["key"]]
        )
    ):
        training["coverage"] = "unverified_manifest"
    return training


def configure(path, stage=None, parent_revision=None, target_revision=None):
    cfg = yaml.safe_load(path.read_text())
    validate_fixture(cfg)
    pair = parent_revision is not None or target_revision is not None
    if pair and cfg.get("fixture"):
        raise ValueError("revision overrides require real checkpoints")
    if "parent" in cfg:
        cfg.setdefault("tokenizer", cfg["parent"].copy())
    staged = stage is not None or ("stages" in cfg and not pair)
    if staged:
        cfg.update(cfg["stages"][stage or cfg["default_stage"]])
    elif "stages" in cfg:
        # An unqualified pair on the pilot follows the base pretraining repo.
        if not target_revision:
            raise ValueError("pretraining pairs require --target-revision")
        cfg["target"] = cfg["parent"].copy()
    for key, rev in (("parent", parent_revision), ("target", target_revision)):
        if rev is not None:
            validate_revision({"revision": rev})
            cfg[key] = {**cfg[key], "revision": rev}
    validate_fixture(cfg)
    validate_classifiers(cfg)
    coverage = stage_training(cfg)["coverage"]
    if pair and "stages" in cfg and "step0" not in cfg:
        # The staged GRPO prompts say nothing about a pretraining pair.
        cfg["stage_training_coverage"] = "unverified_pretraining"
    elif staged and coverage != "verified":
        cfg["stage_training_coverage"] = "unverified_external_posttraining"
    return cfg


def checkpoint_keys(command, cfg):
    if command in ("prepare-data", "associate"):
        return ()
    if command == "sanity":
        return ("initial",)
    return ("parent", "step0", "target") if "step0" in cfg else ("parent", "target")


def preflight(args, cfg):
    if cfg.get("fixture"):
        return
    keys = checkpoint_keys(args.command, cfg)
    if keys and args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("GPU unavailable")
    for key in keys:
        spec = cfg[key]
        root = snapshot(**spec)
        for path in [root / "config.json", *weight_files(root, spec["repo"])]:
            if not path.is_file():
                raise FileNotFoundError(path)
    if args.command == "intervene":
        for spec in active_classifiers(cfg).values():
            classifier_files(spec)


def checkpoints(cfg, device):
    validate_fixture(cfg)

    def load(key):
        if cfg.get("fixture"):
            return tiny_model(key, device)
        return load_checkpoint(cfg[key], device)

    parent = load("parent")
    if "step0" in cfg or cfg.get("fixture"):
        verify_parent(parent, load("step0"))
    current = load("target")
    for old, new in zip(layers(parent), layers(current), strict=True):
        old.canonicalize(raw=cfg["raw"])
        new.canonicalize(old, raw=cfg["raw"])
    return parent, current


def trajectory(root, cfg):
    if cfg.get("fixture"):
        rng = torch.Generator().manual_seed(cfg["seed"])
        x, y, z = torch.randn(3, 40, generator=rng)
        return associate(range(1, 41), x, 0.5 * x + y, z, seed=cfg["seed"])
    rows = list(records(root / "trajectory.jsonl"))
    return associate(
        *[
            [r[key] for r in rows]
            for key in ("tokens", "learned", "score", "other_losses")
        ],
        seed=cfg["seed"],
    )


def resolve_inputs(args, cfg):
    if args.command == "associate":
        inputs = (
            {}
            if cfg.get("fixture")
            else {"trajectory": file_hash(args.data / "trajectory.jsonl")}
        )
        return inputs, None, None, None
    if cfg.get("fixture"):
        inputs, panels, tokenizer, items = {}, fixture(cfg), None, None
    else:
        from transformers import AutoTokenizer

        catalog = yaml.safe_load((args.config.parent / cfg["datasets"]).read_text())
        for sources in catalog.values():
            for spec in sources:
                validate_revision(spec)
        cfg["catalog"] = catalog
        names = ["panel", "benchmarks", "stage-training"]
        if args.command == "intervene" or (args.data / "gate.jsonl").exists():
            names.append("gate")
        inputs = {name: file_hash(args.data / (name + ".jsonl")) for name in names}
        if args.command == "intervene":
            inputs["classifiers"] = {
                name: {path.name: file_hash(path) for path in classifier_files(spec)}
                for name, spec in active_classifiers(cfg).items()
            }
        tokenizer = AutoTokenizer.from_pretrained(
            snapshot(**cfg["tokenizer"], tokenizer=True),
            local_files_only=True,
            trust_remote_code=False,
        )
        screening = screened(args.data, tokenizer)
        panels = build(args.data, tokenizer, cfg, catalog, screening=screening)
        items = screening[2]
    inputs["panels"] = {
        "/".join(k): {"rows": len(v.ids), "sha256": digest(v.ids)}
        for k, v in panels.items()
    }
    return inputs, panels, tokenizer, items


@torch.no_grad()
def execute(args, cfg, out, key, resolved):
    inputs, panels, tokenizer, items = resolved
    cmd = args.command
    if cmd == "associate":
        return trajectory(args.data, cfg)
    device = args.device
    if cmd == "prepare-data":
        return {"panels": inputs["panels"]}

    def save(name, fn):
        return shard(out / "parts" / cmd / (name + ".json"), name, key, fn)

    if cmd == "sanity":
        initial = (
            tiny_model("initial", device)
            if cfg.get("fixture")
            else load_checkpoint(cfg["initial"], device)
        )
        initial_step = cfg.get("initial_step", 0)
        blocks = layers(initial)
        if args.layer is not None and not 0 <= args.layer < len(blocks):
            raise ValueError("sanity layer out of range")
        for layer in blocks:
            layer.canonicalize(raw=cfg["raw"])

        def rotated_spectrum(index):
            layer = blocks[index]
            seed = int(digest([cfg["seed"], "synthetic_null", index])[:15], 16)
            write = layer.rotated_write(args.head, seed)
            head_dim = layer.head_dim if args.head is not None else None
            return svd(write, head_dim=head_dim)

        spectrum_fn = rotated_spectrum if initial_step else None
        if args.layer is not None:
            experiments.sanity_layer(
                initial,
                args.layer,
                panels,
                cfg,
                save,
                head=args.head,
                spectrum_fn=spectrum_fn,
            )
            return {"partial": True, "layer": args.layer, "head": args.head}
        report = experiments.sanity(
            initial, panels, cfg, save, head=args.head, spectrum_fn=spectrum_fn
        )
        report.update(
            step_zero_certified=bool(initial_step == 0 and report["passed"]),
            initial_step=initial_step,
        )
        return report
    parent, current = checkpoints(cfg, device)
    index = cfg["layer"]
    if cmd == "track":
        result = experiments.track(
            parent, current, index, panels, cfg, args.head, save=save
        )
        if not cfg.get("fixture"):
            result["checkpoints"] = {key: cfg[key] for key in ("parent", "target")}
        return result
    if cmd == "shift":
        return experiments.shift(
            parent, current, index, panels["content", "replication"], cfg, args.kind
        )
    if cmd == "intervene":
        names = [*cfg["triad"], "fluency", "code"]
        if cfg.get("fixture"):
            score = partial(fixture_score, names=names)
            gate_score = partial(score, gate=True)
        else:
            classifiers = {
                name: (
                    load_classifier(spec, device),
                    {
                        "positive_label": spec["positive_label"],
                        "negative_reward": spec["negative_reward"],
                        "tokens": spec["tokens"],
                        "batch": spec.get("batch", cfg["batch"]),
                    },
                )
                for name, spec in active_classifiers(cfg).items()
            }
            score = scorer(items["benchmarks"], tokenizer, names, classifiers)
            gate_score = scorer(items["gate"], tokenizer, names, classifiers)
        return intervene(
            parent,
            current,
            index,
            panels,
            cfg,
            score,
            gate_score=gate_score,
            mode=args.mode,
            save=save,
        )
    raise ValueError(cmd)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--stage")
    parser.add_argument("--parent-revision")
    parser.add_argument("--target-revision")
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="check staged weights before resolving inputs",
    )
    parser.add_argument("--layer", type=int)
    parser.add_argument(
        "--head", type=int, help="measure a specific OV head instead of the MLP"
    )
    parser.add_argument(
        "--kind", choices=("mlp", "ov"), default="mlp", help="shift sublayer"
    )
    parser.add_argument(
        "--mode", choices=("ablate", "rollback", "transplant"), default="ablate"
    )
    parser.add_argument("--raw", action="store_true")
    args = parser.parse_args(argv)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    cfg = configure(args.config, args.stage, args.parent_revision, args.target_revision)
    # The plant layer override is for direct sanity calls only.
    cfg.pop("plant_layer", None)
    if args.preflight:
        preflight(args, cfg)
    if args.layer is not None:
        cfg["layer"] = args.layer
    cfg["raw"] = args.raw
    if args.command not in ("track", "sanity") and args.head is not None:
        parser.error("--head is only valid for track and sanity")
    if args.command != "shift" and args.kind != "mlp":
        parser.error("--kind is only valid for shift")
    if args.command != "intervene" and args.mode != "ablate":
        parser.error("--mode is only valid for intervene")
    torch.set_num_threads(1 if cfg.get("fixture") else min(8, torch.get_num_threads()))
    torch.manual_seed(cfg["seed"])
    # Setting cuda.matmul.allow_tf32 would lose a caller's "medium" precision,
    # but only that flag is readable once a caller has mixed both APIs.
    try:
        matmul = torch.get_float32_matmul_precision()
    except RuntimeError:
        matmul = "high" if torch.backends.cuda.matmul.allow_tf32 else "highest"
    cudnn = torch.backends.cudnn.allow_tf32

    def expired(*_):
        raise TimeoutError("shard exceeded 55 minutes")

    previous = signal.signal(signal.SIGALRM, expired)
    signal.alarm(3300)
    try:
        # TF32 rounds matmul inputs to 10 mantissa bits on recent GPUs.
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        # Hash the imported code before the slow input stage, not after it.
        code = {p.name: file_hash(p) for p in Path(__file__).parent.glob("*.py")}
        code["uv.lock"] = file_hash(Path(__file__).resolve().parents[2] / "uv.lock")
        resolved = resolve_inputs(args, cfg)
        inputs = resolved[0]
        training = None
        if args.command not in ("sanity", "associate") and not cfg.get("fixture"):
            # The checked label is part of the fingerprint of every result.
            training = check_training(args.data, cfg, inputs)
            cfg["stage_training_coverage"] = training["coverage"]

        def fingerprint(kind, mode, *, sanity=False):
            config, sources = cfg.copy(), inputs
            if sanity:
                # Sanity never scores text, so one gate serves every classifier.
                sources = {k: v for k, v in inputs.items() if k != "classifiers"}
                for field in (
                    "layer",
                    "plant_layer",
                    "target",
                    "parent",
                    "step0",
                    "classifier",
                    "classifiers",
                    "stage_training_coverage",
                    "stages",
                    "default_stage",
                    "sft_parent",
                ):
                    config.pop(field, None)
            dev = args.device
            if dev.startswith("cuda"):
                dev = torch.device(dev).type
            return digest([config, sources, code, args.head, kind, mode, dev])

        key = fingerprint(args.kind, args.mode, sanity=args.command == "sanity")
        folder = args.output / key
        path = folder / (args.command + ".json")
        gate = None
        if args.command in ("track", "shift", "intervene") and not cfg.get("fixture"):
            gate_key = fingerprint("mlp", "ablate", sanity=True)
            gate_path = args.output / gate_key / "sanity.json"
            if gate_path.exists():
                gate = shard(gate_path, "sanity", gate_key, None)
            if not gate or not gate["passed"]:
                raise ValueError("run and pass sanity for this configuration first")

        def compute():
            result = execute(args, cfg, folder, key, resolved)
            if training is not None:
                result["stage_training"] = training
            if gate is not None:
                result["calibration_gate"] = {
                    "fingerprint": gate_key,
                    "step_zero_certified": gate["step_zero_certified"],
                    "initial_step": gate["initial_step"],
                }
            return result

        partial = args.command == "sanity" and args.layer is not None
        if partial:
            path = folder / "parts" / "sanity" / f"layer-{args.layer}.json"
            result = compute()
        else:
            result = shard(path, args.command, key, compute)
        print(
            json.dumps(
                {"path": str(path), "result": result}, sort_keys=True, allow_nan=False
            )
        )
        if args.command == "sanity" and not partial and not result["passed"]:
            raise SystemExit(2)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)
        torch.set_float32_matmul_precision(matmul)
        torch.backends.cudnn.allow_tf32 = cudnn
