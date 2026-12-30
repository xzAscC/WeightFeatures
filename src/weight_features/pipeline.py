"""Offline CLI. The fingerprint identifies an immutable unit of work."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import tempfile
from pathlib import Path

import torch
import yaml

from . import experiments
from .causal import fixture_score, intervene, scorer
from .data import build, digest, fixture, records
from .evaluation import associate
from .models import layers, load_checkpoint, snapshot, verify_parent

COMMANDS = ("sanity", "prepare-data", "track", "shift", "associate", "intervene")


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


def checkpoints(cfg, device):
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


@torch.no_grad()
def execute(args, cfg, root, out, key):
    cmd = args.command
    if cmd == "associate":
        return trajectory(root, cfg)
    device = args.device
    if cfg.get("fixture"):
        panels = fixture(cfg)
    else:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            snapshot(**cfg["parent"]), local_files_only=True, trust_remote_code=False
        )
        panels = build(root, tokenizer, cfg, cfg["catalog"])
    if cmd == "prepare-data":
        return {
            "panels": {
                "/".join(k): {"rows": len(v.ids), "sha256": digest(v.ids)}
                for k, v in panels.items()
            }
        }

    def save(name, fn):
        return shard(out / "parts" / cmd / (name + ".json"), name, key, fn)

    if cmd == "sanity":
        if "step0" in cfg:
            verify_parent(load_checkpoint(cfg["parent"]), load_checkpoint(cfg["step0"]))
        initial = (
            tiny_model("initial", device)
            if cfg.get("fixture")
            else load_checkpoint(cfg["initial"], device)
        )
        for layer in layers(initial):
            layer.canonicalize(raw=cfg["raw"])
        return experiments.sanity(initial, panels, cfg, save)
    parent, current = checkpoints(cfg, device)
    index = cfg["layer"]
    if cmd == "track":
        return experiments.track(
            parent, current, index, panels, cfg, args.head, save=save
        )
    if cmd == "shift":
        return experiments.shift(
            parent, current, index, panels["content", "replication"], cfg, args.kind
        )
    if cmd == "intervene":
        score = (
            fixture_score
            if cfg.get("fixture")
            else scorer(root, tokenizer, [*cfg["triad"], "fluency", "code"])
        )
        # Each deterministic gate, edit and control evaluation is independently
        # resumable. Persist oriented item values only, never prompts or outputs.
        from itertools import count

        sequence = count()

        def cached_score(model):
            def compute():
                return {k: v.tolist() for k, v in score(model).items()}

            values = save(f"evaluation-{next(sequence)}", compute)
            return {k: torch.tensor(v) for k, v in values.items()}

        return intervene(
            parent, current, index, panels, cfg, cached_score, mode=args.mode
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
    parser.add_argument("--layer", type=int)
    parser.add_argument(
        "--head", type=int, help="track a specific OV head instead of the MLP"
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
    cfg = yaml.safe_load(args.config.read_text())
    if args.stage or "stages" in cfg:
        stage = args.stage or cfg["default_stage"]
        cfg.update(cfg["stages"][stage])
    if args.layer is not None and args.command != "sanity":
        cfg["layer"] = args.layer
    cfg["raw"] = args.raw
    if args.command != "track" and args.head is not None:
        parser.error("--head is only valid for track")
    if args.command != "shift" and args.kind != "mlp":
        parser.error("--kind is only valid for shift")
    if args.command != "intervene" and args.mode != "ablate":
        parser.error("--mode is only valid for intervene")
    torch.set_num_threads(1 if cfg.get("fixture") else min(8, torch.get_num_threads()))
    torch.manual_seed(cfg["seed"])
    inputs = {}
    if not cfg.get("fixture"):
        cfg["catalog"] = yaml.safe_load(
            (args.config.parent / cfg["datasets"]).read_text()
        )
        names = (
            ["trajectory"]
            if args.command == "associate"
            else ["panel", "benchmarks", "stage-training"]
        )
        inputs = {name: file_hash(args.data / (name + ".jsonl")) for name in names}
    code = {p.name: file_hash(p) for p in Path(__file__).parent.glob("*.py")}
    key = digest([cfg, inputs, code, args.head, args.kind, args.mode, args.device])
    folder = args.output / key
    path = folder / (args.command + ".json")

    def expired(*_):
        raise TimeoutError("shard exceeded 55 minutes")

    previous = signal.signal(signal.SIGALRM, expired)
    signal.alarm(3300)
    try:
        if args.command in ("track", "shift", "intervene") and not cfg.get("fixture"):
            # Gate on the initial model for the identical input selection.
            gate_cfg = {
                **cfg,
                "layer": yaml.safe_load(args.config.read_text())["layer"],
            }
            gate_key = digest(
                [gate_cfg, inputs, code, None, "mlp", "ablate", args.device]
            )
            gate_path = args.output / gate_key / "sanity.json"
            if (
                not gate_path.exists()
                or not shard(gate_path, "sanity", gate_key, None)["passed"]
            ):
                raise ValueError("run and pass sanity for this configuration first")
        result = shard(
            path, args.command, key, lambda: execute(args, cfg, args.data, folder, key)
        )
        print(
            json.dumps(
                {"path": str(path), "result": result}, sort_keys=True, allow_nan=False
            )
        )
        if args.command == "sanity" and not result["passed"]:
            raise SystemExit(2)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)
