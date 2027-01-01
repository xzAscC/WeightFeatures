"""Offline CLI. The fingerprint identifies an immutable unit of work."""

from __future__ import annotations

import argparse
import glob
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
from .data import (
    GUARDS,
    build,
    digest,
    fixture,
    records,
    screened,
    validate_revision,
)
from .evaluation import associate
from .models import (
    balanced,
    check_layers,
    check_pair,
    classifier_files,
    content_hash,
    intact_files,
    layers,
    load_checkpoint,
    load_classifier,
    parameter_count,
    snapshot,
    stored_write,
    verify_parent,
)
from .selectivity import TOP_POOLS
from .spectral import sqnr, svd

COMMON = {
    "__init__",
    "pipeline",
    "models",
    "experiments",
    "capture",
    "data",
    "evaluation",
    "readout",
    "selectivity",
    "shift",
    "spectral",
    "subspaces",
}
TRACE = COMMON | {"sites", "panelstats", "trace"}
CODE_SCOPE = {
    "sanity": TRACE,
    "track": COMMON | {"sites"},
    "shift": COMMON | {"sites", "routing"},
    "intervene": COMMON | {"causal", "interventions", "joint", "sites", "dose"},
    "associate": COMMON,
    "prepare-data": COMMON,
    "trace": TRACE,
    "ablate-bands": TRACE | {"ablation", "interventions", "dose", "joint", "causal"},
    "pathway-gate": TRACE
    | {"mediation", "interventions", "dose", "scoring", "causal", "joint"},
    "select-pilot-step": COMMON | {"pilot"},
    "analyze-trajectories": TRACE | {"trajectories"},
}
COMMANDS = tuple(CODE_SCOPE)


def code_hash(command):
    root = Path(__file__).resolve().parent
    return {
        **{f"{m}.py": file_hash(root / f"{m}.py") for m in sorted(CODE_SCOPE[command])},
        "uv.lock": file_hash(root.parents[1] / "uv.lock"),
    }


# Whether the exclusion corpus holds all training text between parent and target.
COVERAGE = ("verified", "unverified_external_posttraining", "unverified_pretraining")


def scorer(*args, **kwargs):
    from .causal import scorer

    return scorer(*args, **kwargs)


def intervene(*args, **kwargs):
    from .causal import intervene

    return intervene(*args, **kwargs)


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
                "shared_targets",
            )
        )
    ):
        raise ValueError("fixture must be boolean and incompatible with checkpoints")


def validate_classifiers(cfg):
    """Pin each reward classifier, its label and its orientation explicitly."""
    fields = {"repo", "revision", "positive_label", "negative_reward", "tokens"}
    if any("classifier" in row for row in cfg.get("stages", {}).values()):
        # Nothing reads a copy per stage, so it could contradict the scorer.
        raise ValueError("configure classifiers once, outside the stages")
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
    """Return the configured claim. Unstated coverage is never verified.

    The key is a list if the stages of a shared transplant name several corpora.
    """
    coverage = cfg.get("stage_training_coverage", COVERAGE[1])
    if coverage not in COVERAGE:
        raise ValueError("unknown stage-training coverage")
    return {
        "key": cfg.get("stage_training_key", "stage-training"),
        "coverage": coverage,
    }


def training_keys(cfg):
    key = stage_training(cfg)["key"]
    return [key] if isinstance(key, str) else list(key)


def training_specs(cfg, catalog):
    """Every source whose text the exclusion corpus has to hold, once each."""
    found = []
    for key in training_keys(cfg):
        found += [spec for spec in catalog[key] if spec not in found]
    return found


def merge_training(claims):
    """Combine the claims of all stages. One unverified stage decides for all."""
    keys = list(dict.fromkeys(key for claim in claims for key in training_keys(claim)))
    found = {stage_training(claim)["coverage"] for claim in claims}
    return {
        "stage_training_key": keys[0] if len(keys) == 1 else keys,
        "stage_training_coverage": found.pop() if len(found) == 1 else COVERAGE[1],
    }


def initial_step(cfg):
    """The training step of the initial checkpoint, from either field.

    None means that nobody stated it. Such a run can be calibrated, but it cannot
    certify step zero. The checkpoints of a fixture start from their own weights.
    """
    stated = [cfg.get("initial_step"), cfg.get("initial", {}).get("step")]
    stated = [step for step in stated if step is not None]
    if any(type(step) is not int or step < 0 for step in stated):
        raise ValueError("the initial step must be a nonnegative integer")
    if len(set(stated)) > 1:
        raise ValueError(f"initial_step and initial.step contradict: {stated}")
    if not stated:
        return 0 if cfg.get("fixture") else None
    return stated[0]


def pinned_steps(cfg):
    """Steps that a configuration states for its revisions, in any section."""
    found = {}

    def record(spec, step):
        key = spec["repo"], spec["revision"]
        if found.setdefault(key, step) != step:
            raise ValueError(f"contradicting steps for {key[0]} at {key[1]}")

    def visit(node):
        if isinstance(node, dict):
            if {"repo", "revision"} <= set(node) and node.get("step") is not None:
                record(node, node["step"])
            for value in node.values():
                visit(value)

    visit(cfg)
    if "initial_step" in cfg and {"repo", "revision"} <= set(cfg.get("initial", {})):
        record(cfg["initial"], cfg["initial_step"])
    return found


def with_steps(node, steps):
    """Copy a configuration and state every step known from another section."""
    if not isinstance(node, dict):
        return node
    found = {
        # A classifier has no step, even in a repository with checkpoints.
        key: value if key == "classifiers" else with_steps(value, steps)
        for key, value in node.items()
    }
    if {"repo", "revision"} <= set(node) and node.get("step") is None:
        step = steps.get((node["repo"], node["revision"]))
        if step is not None:
            found["step"] = step
    return found


def built_data(root, inputs):
    """Whether one builder run wrote every input file, as its manifest records."""
    path = root / "manifest.json"
    files = json.loads(path.read_text()).get("files", {}) if path.is_file() else {}
    names = ("panel", "gate", "benchmarks", "stage-training")
    return all(
        name in inputs and files.get(f"{name}.jsonl") == inputs[name] for name in names
    )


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
            for s in training_specs(cfg, cfg["catalog"])
        )
    ):
        training["coverage"] = "unverified_manifest"
    return training


def resolve_shared(cfg):
    """Resolve each row of a shared-base transplant to its own target and step0.

    The rows become the triad. A code row is a transfer probe outside it. All
    stages must start from the same parent. The exclusion corpus is the union of
    their training data, and is verified only if it is for every stage.
    """
    rows = cfg.get("shared_targets")
    if not isinstance(rows, dict) or not rows:
        raise ValueError("a shared transplant needs shared_targets in the config")
    parents, resolved, claims = [], {}, []
    fields = ("stage_training_key", "stage_training_coverage")
    common = {key: cfg[key] for key in fields if key in cfg}
    for name, stage in rows.items():
        spec = cfg.get("stages", {}).get(stage) if isinstance(stage, str) else stage
        if not isinstance(spec, dict) or "target" not in spec:
            raise ValueError(f"unknown shared target for {name}")
        if name not in cfg["axes"]:
            raise ValueError(f"shared target for an axis that is not measured: {name}")
        resolved[name] = {k: spec[k] for k in ("target", "step0") if k in spec}
        for checkpoint in resolved[name].values():
            validate_revision(checkpoint)
        parents.append(spec.get("parent", cfg["parent"]))
        claim = {**common, **{key: spec[key] for key in fields if key in spec}}
        if fields[1] not in spec and stage_training(claim)["coverage"] != COVERAGE[0]:
            # A general label of the pretraining pair says nothing about a stage.
            claim[fields[1]] = COVERAGE[1]
        claims.append(claim)
    if any(parent != parents[0] for parent in parents):
        raise ValueError("shared targets must have the same parent")
    cfg = {k: v for k, v in cfg.items() if k not in ("target", "step0")}
    triad = [name for name in resolved if name != "code"]
    if not triad:
        raise ValueError("a shared transplant needs a row besides the code probe")
    return {
        **cfg,
        **merge_training(claims),
        "parent": parents[0],
        "triad": triad,
        "shared_targets": resolved,
    }


def configure(
    path,
    stage=None,
    parent_revision=None,
    target_revision=None,
    parent_step=None,
    target_step=None,
    *,
    shared=False,
):
    cfg = yaml.safe_load(path.read_text())
    if cfg.get("top_pool", "all") not in TOP_POOLS:
        raise ValueError("unknown top pool")
    cfg.pop("_gate", None)
    validate_fixture(cfg)
    overrides = {
        "parent": (parent_revision, parent_step),
        "target": (target_revision, target_step),
    }
    pair = any(rev is not None for rev, _ in overrides.values())
    if pair and cfg.get("fixture"):
        raise ValueError("revision overrides require real checkpoints")
    if any(step is not None and rev is None for rev, step in overrides.values()):
        raise ValueError("a step override describes a revision override")
    if shared and (pair or stage is not None):
        raise ValueError("a shared transplant fixes its own stages and revisions")
    steps = pinned_steps(cfg)
    cfg = with_steps(cfg, steps)
    if "parent" in cfg:
        cfg.setdefault("tokenizer", cfg["parent"].copy())
    staged = shared or stage is not None or ("default_stage" in cfg and not pair)
    follows_parent = False
    if shared:
        cfg = resolve_shared(cfg)
    else:
        # The map must not enter the key of a run that does not use it.
        cfg.pop("shared_targets", None)
    # The merged label of a shared transplant already follows the rule below.
    stated = shared
    if not shared and staged:
        row = cfg["stages"][stage or cfg["default_stage"]]
        stated = "stage_training_coverage" in row
        cfg.update(row)
    elif not shared and "stages" in cfg and "target" not in cfg:
        # An unqualified pair on the pilot follows the base pretraining repo.
        if not target_revision:
            raise ValueError("pretraining pairs require --target-revision")
        cfg["target"] = cfg["parent"].copy()
        follows_parent = True
    for key, (rev, step) in overrides.items():
        if rev is None:
            continue
        validate_revision({"revision": rev})
        spec = {**cfg[key], "revision": rev}
        # An inherited step would describe another revision and hide a bad one.
        if rev != cfg[key]["revision"]:
            spec.pop("step", None)
        if step is not None:
            known = steps.get((spec["repo"], rev), step)
            if known != step:
                raise ValueError(f"{key} step {step} is recorded as step {known}")
            spec["step"] = step
        cfg[key] = spec
    # Two overrides can name one new revision, which has only one step.
    cfg = with_steps(cfg, {**steps, **pinned_steps(cfg)})
    validate_fixture(cfg)
    validate_classifiers(cfg)
    step = initial_step(cfg)
    if cfg.get("initial_step") is not None and "initial" in cfg:
        # The loader reads the step of a checkpoint next to its revision.
        cfg["initial"] = {**cfg["initial"], "step": step}
    coverage = stage_training(cfg)["coverage"]
    if follows_parent:
        # The staged GRPO prompts say nothing about a pretraining pair.
        cfg["stage_training_coverage"] = "unverified_pretraining"
    elif staged and not stated and coverage != "verified":
        cfg["stage_training_coverage"] = "unverified_external_posttraining"
    return cfg


def parse_layers(text):
    """Accept all or distinct nonnegative layer numbers, in any order."""
    if text == "all":
        return "all"
    parts = text.split(",")
    if not all(part.isascii() and part.isdigit() for part in parts):
        raise argparse.ArgumentTypeError("use all or numbers such as 1,3,4")
    found = sorted(map(int, parts))
    if len(set(found)) != len(found):
        raise argparse.ArgumentTypeError("layers must be distinct")
    return found


def pilot_specs(cfg):
    return {
        f"{name}/{step}": {"repo": row["repo"], "revision": rev}
        for name, row in cfg.get("pilot_checkpoints", {}).items()
        for step, rev in row["revisions"].items()
    }


def joint_mode(cfg, layers=None):
    return layers is not None or any(
        k in cfg
        for k in (
            "shared_targets",
            "layers",
            "band",
            "pathway",
            "controls_at_working_only",
        )
    )


def checkpoint_specs(command, cfg):
    """Name every configured checkpoint that a command loads."""
    if command == "select-pilot-step" and not cfg.get("fixture"):
        return {"parent": cfg["parent"], **pilot_specs(cfg)}
    keys = checkpoint_keys(command, cfg)
    specs = {key: cfg[key] for key in keys if key in cfg}
    if command == "intervene" and "shared_targets" in cfg:
        for name, row in cfg["shared_targets"].items():
            specs.update({f"{name}/{key}": spec for key, spec in row.items()})
    return specs


def checkpoint_keys(command, cfg):
    if command in ("prepare-data", "associate"):
        return ()
    if command == "sanity":
        return ("initial",)
    if command in ("trace", "ablate-bands"):
        return ("target",)
    if command == "intervene" and "shared_targets" in cfg:
        return ("parent",)
    return ("parent", "step0", "target") if "step0" in cfg else ("parent", "target")


def accessed_specs(command, cfg):
    """Every checkpoint whose files a command reads.

    The calibration gate of a pair is identified by the weights of the initial
    checkpoint, which therefore have to be present as well.
    """
    if command in ("prepare-data", "associate"):
        return {}
    if command == "trace":
        return checkpoint_specs(command, cfg)
    return {**checkpoint_specs("sanity", cfg), **checkpoint_specs(command, cfg)}


def reject_weights_only(command, cfg):
    """Loss outliers may be compared as weights but never run on inputs."""
    if cfg.get("fixture"):
        return
    for name, spec in checkpoint_specs(command, cfg).items():
        if spec.get("weights_only"):
            raise ValueError(f"{command} needs activations of weights-only {name}")


def verify_tokenizers(cfg):
    from transformers import AutoTokenizer

    def load(spec):
        return AutoTokenizer.from_pretrained(
            snapshot(**spec, tokenizer=True),
            local_files_only=True,
            trust_remote_code=False,
        )

    base = load(cfg["tokenizer"])
    if cfg.get("native_think"):
        native = load(cfg["target"])
        if not native.chat_template or native.get_vocab() != base.get_vocab():
            raise ValueError("Think tokenizer vocabulary mismatch or missing template")
        native.apply_chat_template(
            [{"role": "user", "content": "Question"}],
            tokenize=True,
            add_generation_prompt=True,
        )


def checkpoint_config(root):
    path = root / "config.json"
    config = json.loads(path.read_text())
    if not config.get("model_type") or not config.get("num_attention_heads"):
        raise ValueError(f"missing checkpoint architecture in {path}")
    return path


def preflight(args, cfg):
    if cfg.get("fixture"):
        return
    specs = accessed_specs(args.command, cfg)
    loaded = checkpoint_specs(args.command, cfg)
    cuda = args.device.startswith("cuda")
    if specs and cuda and not torch.cuda.is_available():
        raise RuntimeError("GPU unavailable")
    for name, spec in specs.items():
        root = snapshot(**spec)
        for path in [checkpoint_config(root), *intact_files(root, spec["repo"])]:
            if not path.is_file():
                raise FileNotFoundError(path)
        if cuda and name in loaded:
            # Fail before minutes of loading if the weights cannot fit.
            size = parameter_count(root, spec["repo"])
            balanced(size, args.device)
            if args.command == "intervene" and not joint_mode(cfg, args.layers):
                check_pair(size, args.device)
    if "tokenizer" in cfg and args.command != "associate":
        verify_tokenizers(cfg)
    if args.command in (
        "intervene",
        "select-pilot-step",
        "pathway-gate",
    ) and not getattr(args, "likelihood_data", None):
        for spec in (
            cfg["classifiers"]
            if args.command == "select-pilot-step"
            else active_classifiers(cfg)
        ).values():
            classifier_files(spec)


def weight_identity(spec):
    """Name the weight files that a command reads.

    Bind actual file bytes as well as the revision and conversion record.
    """
    root = snapshot(**spec)
    record = root / "conversion.json"
    files = intact_files(root, spec["repo"])
    return {
        "files": {p.name: p.stat().st_size for p in files},
        "sha256": {p.name: content_hash(p) for p in [*files, checkpoint_config(root)]},
        "conversion": file_hash(record) if record.is_file() else None,
    }


def checkpoints(cfg, device):
    """Load a canonical pair on the CPU. Only the parent probe uses the device."""
    validate_fixture(cfg)

    def load(key):
        if cfg.get("fixture"):
            return tiny_model(key, "cpu")
        return load_checkpoint(cfg[key])

    parent = load("parent")
    if "step0" in cfg or cfg.get("fixture"):
        verify_parent(parent, load("step0"), device)
    current = load("target")
    for old, new in zip(layers(parent), layers(current), strict=True):
        old.canonicalize(raw=cfg["raw"])
        new.canonicalize(old, raw=cfg["raw"])
    return parent, current


def parent_verification(cfg):
    """How the parent of a pair is known to be the start of its stage.

    checkpoints() compares the parent with a published step zero where the stage
    has one. Otherwise the parent rests on the model card.
    """
    checked = "step0" in cfg or cfg.get("fixture")
    return "verified_step0" if checked else "documented_only"


def released_sqnr(parent, target, index, pathway="down"):
    """SQNR of one released update, in the dtypes that were published."""
    return sqnr(
        stored_write(target, index, pathway), stored_write(parent, index, pathway)
    )


def precision(cfg, parent, current, index, pathway="down"):
    """Report whether rounding of the releases could hide this update.

    The verdict concerns edits of the update. An ablation edits the full write.
    """
    if cfg.get("fixture"):
        from .sites import sites

        value = sqnr(
            sites(current, pathway)[index].W_down, sites(parent, pathway)[index].W_down
        )
    else:
        value = released_sqnr(cfg["parent"], cfg["target"], index, pathway)
    return {"sqnr": value, "sqnr_undecided": value < 10.0}


def hold_pair(parent, current, device):
    """Place both models of a command that alternates between them."""
    check_pair(sum(p.numel() for p in parent.parameters()), device)
    return parent.to(device), current.to(device)


def shared_endpoints(cfg, device, save):
    """Verify every step0 against the released parent, then defer the targets."""
    parent = load_checkpoint(cfg["parent"])
    verified = {}
    for row in cfg["shared_targets"].values():
        key = digest(row)[:16]
        if key in verified:
            continue

        def verify(row=row):
            verify_parent(parent, load_checkpoint(row["step0"]), device)
            return "verified_step0"

        # Without a public step0 the parent rests on the model card alone.
        verified[key] = (
            save(f"verify-{key}", verify) if "step0" in row else "documented_only"
        )
    for layer in layers(parent):
        layer.canonicalize(raw=cfg["raw"])

    def load(row):
        model = load_checkpoint(row["target"])
        for old, new in zip(layers(parent), layers(model), strict=True):
            new.canonicalize(old, raw=cfg["raw"])
        return model

    from .joint import Endpoint

    found = {}
    for row in cfg["shared_targets"].values():
        key = digest(row)[:16]
        if key not in found:
            found[key] = Endpoint(
                row,
                partial(load, row),
                verification=verified[key],
                noise=partial(released_sqnr, cfg["parent"], row["target"]),
            )
    return parent, {
        name: found[digest(row)[:16]] for name, row in cfg["shared_targets"].items()
    }


def pair_endpoints(cfg, device):
    """The same interface for one target, which stays loaded.

    With math in the triad, a code component is edited too. It probes whether
    code affects math as math affects code.
    """
    parent, current = checkpoints(cfg, device)
    from .joint import Endpoint

    endpoint = Endpoint(
        cfg.get("target", "fixture"),
        lambda: current,
        verification=parent_verification(cfg),
        noise=lambda index, pathway="down": precision(
            cfg, parent, current, index, pathway
        )["sqnr"],
    )
    rows = [*cfg["triad"]]
    if "math" in rows and "code" in cfg["axes"] and "code" not in rows:
        rows.append("code")
    return parent, dict.fromkeys(rows, endpoint)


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


def panel_digests(panels):
    return {
        "/".join(k): {"rows": len(v.ids), "sha256": digest(v.ids)}
        for k, v in panels.items()
    }


def likelihood_panels(root, tokenizer, cfg, catalog, screening, suite, native):
    """Keep calibration independent of evaluation, including mutable ownership."""
    from .scoring import add_suite

    excluded, owners, items = screening
    before = panel_digests(
        build(root, tokenizer, cfg, catalog, screening=(excluded, owners.copy(), items))
    )
    add_suite(screening, suite, tokenizer, native)
    return before, build(root, tokenizer, cfg, catalog, screening=screening)


def resolve_inputs(args, cfg):
    if args.command == "select-pilot-step":
        from .pilot import pilot_inputs

        return pilot_inputs(args, cfg)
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
        if (
            args.command in ("intervene", "pathway-gate")
            or (args.data / "gate.jsonl").exists()
        ):
            names.append("gate")
        inputs = {name: file_hash(args.data / (name + ".jsonl")) for name in names}
        if args.command in ("intervene", "pathway-gate") and not getattr(
            args, "likelihood_data", None
        ):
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
        if getattr(args, "likelihood_data", None):
            # Existing guard documents may also occur in the offline suite.
            # Exclude training and gate inputs here, then block both evaluation
            # sets from all three panel splits below.
            from .data import Exclusions, sequences
            from .scoring import SOURCES, load_suite

            excluded = Exclusions()
            for record in records(args.data / "stage-training.jsonl"):
                excluded.add(record, *sequences(record, tokenizer))
            for record in screening[2]["gate"]:
                excluded.add(record, *sequences(record, tokenizer))
            native = None
            if cfg.get("native_think"):
                native = AutoTokenizer.from_pretrained(
                    snapshot(**cfg["target"], tokenizer=True),
                    local_files_only=True,
                    trust_remote_code=False,
                )
                if native.get_vocab() != tokenizer.get_vocab():
                    raise ValueError("Think tokenizer vocabulary mismatch")
                screening[2]["native_tokenizer"] = native
                inputs["native_template"] = digest(native.chat_template)
            suite = load_suite(args.likelihood_data, tokenizer, excluded, native)
            inputs["likelihood"] = digest(suite)
            inputs["sources"] = file_hash(SOURCES)
            inputs["calibration_panels"], panels = likelihood_panels(
                args.data, tokenizer, cfg, catalog, screening, suite, native
            )
        else:
            panels = build(args.data, tokenizer, cfg, catalog, screening=screening)
        items = screening[2]
        inputs["weights"] = {
            key: weight_identity(spec)
            for key, spec in accessed_specs(args.command, cfg).items()
        }
    inputs["panels"] = panel_digests(panels)
    inputs.setdefault("calibration_panels", inputs["panels"])
    return inputs, panels, tokenizer, items


@torch.no_grad()
def execute(args, cfg, out, key, resolved, *, certified=False, verified=False):
    """certified tells whether calibration passed at the real step zero.

    verified tells whether the manifest proves the exclusion of all training text.
    """
    inputs, panels, tokenizer, items = resolved
    cmd = args.command
    if cmd == "associate":
        return trajectory(args.data, cfg)
    device = args.device
    if cmd == "prepare-data":
        return {"panels": inputs["panels"]}

    def save(name, fn):
        return shard(out / "parts" / cmd / (name + ".json"), name, key, fn)

    def remove(prefix):
        for path in (out / "parts" / cmd).glob(glob.escape(prefix) + "*.json"):
            path.unlink()

    save.discard = remove
    save.exists = lambda name: (out / "parts" / cmd / (name + ".json")).is_file()

    if cmd == "select-pilot-step":
        from .pilot import select_pilot

        return select_pilot(cfg, panels, tokenizer, device, save)
    if cmd == "ablate-bands":
        from .ablation import ablate

        return ablate(cfg, panels, tokenizer, device, save)
    if cmd == "pathway-gate":
        from .mediation import pathway_gate

        parent, current = checkpoints(cfg, device)
        return {
            **pathway_gate(
                parent, current, panels, tokenizer, items, cfg, device, save
            ),
            "parent_verification": parent_verification(cfg),
        }
    if cmd == "sanity":
        initial = (
            tiny_model("initial", device)
            if cfg.get("fixture")
            else load_checkpoint(cfg["initial"], device)
        )
        start = initial_step(cfg)
        blocks = layers(initial)
        if args.layer is not None:
            check_layers(initial, [args.layer])
        for layer in blocks:
            layer.canonicalize(raw=cfg["raw"])

        def rotated_spectrum(index):
            layer = blocks[index]
            seed = int(digest([cfg["seed"], "synthetic_null", index])[:15], 16)
            write = layer.rotated_write(args.head, seed)
            head_dim = layer.head_dim if args.head is not None else None
            return svd(write, head_dim=head_dim)

        spectrum_fn = rotated_spectrum if start else None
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
            step_zero_certified=bool(start == 0 and report["passed"]),
            initial_step=start,
            step_zero_alignment_certified=None,
            synthetic_haar_certified=False,
            certification_tier="real_step0"
            if start == 0
            else "synthetic_haar_no_step0",
        )
        if (
            panels
            and ("content", "discovery") in panels
            and "math" in cfg["axes"]
            and args.head is None
        ):
            from .trace import verify_rotation

            report["haar"] = verify_rotation(initial, panels, cfg, save)
            for field in ("step_zero_alignment_certified", "synthetic_haar_certified"):
                report[field] = report["haar"][field]
        return report
    if cmd == "track":
        parent, current = checkpoints(cfg, device)
        index = cfg["layer"]
        check_layers(parent, [index])
        result = experiments.track(
            parent, current, index, panels, cfg, args.head, save=save, device=device
        )
        if args.head is None:
            result.update(precision(cfg, parent, current, index))
        if not cfg.get("fixture"):
            result["checkpoints"] = {key: cfg[key] for key in ("parent", "target")}
        return {**result, "parent_verification": parent_verification(cfg)}
    if cmd == "shift":
        parent, current = checkpoints(cfg, device)
        chosen = cfg.get("layers", [cfg.get("layer")])
        if chosen == "all":
            chosen = range(len(layers(parent)))
        check_layers(parent, chosen)
        axis = cfg.get("axis", "content")
        from .routing import shift_layers

        pathway = cfg.get("pathway", "down" if args.kind == "mlp" else "o_proj")
        rows = shift_layers(parent, current, chosen, panels, cfg, pathway, device, save)
        if "layers" not in cfg and len(rows) == 1:
            (result,) = rows.values()
        else:
            result = {
                **experiments.stage_shift(list(rows.values())),
                "complete": len(chosen) == len(layers(parent)),
                "layers": rows,
            }
        return {
            **result,
            "axis": axis,
            "parent_verification": parent_verification(cfg),
        }
    if cmd == "intervene":
        from .causal import evaluation_tier, fixture_score
        from .joint import intervene_layers

        names = [*cfg["triad"], "fluency", "code"]
        shared = "shared_targets" in cfg
        joint = joint_mode(cfg)
        if not joint:
            parent, current = checkpoints(cfg, device)
            index = cfg["layer"]
            check_layers(parent, [index])
            parent, current = hold_pair(parent, current, device)
        elif shared:
            parent, targets = shared_endpoints(cfg, device, save)
        else:
            parent, targets = pair_endpoints(cfg, device)
        row_gates, guards, tier = None, GUARDS, "proxy"
        if cfg.get("fixture"):
            score = partial(fixture_score, names=[*names, *GUARDS])
            gate_score = partial(fixture_score, names=names, gate=True)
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
            # Data without a prose guard can be scored but support no claim.
            present = {row.get("axis") for row in items["benchmarks"]}
            guards = [name for name in GUARDS if name in present]
            score = scorer(
                items["benchmarks"], tokenizer, [*names, *guards], classifiers
            )
            tier = evaluation_tier(
                items["benchmarks"], items["gate"], cfg["triad"], classifiers, guards
            )
            gate_score = scorer(items["gate"], tokenizer, names, classifiers)
            row_gates = {
                name: scorer(items["gate"], tokenizer, [name], classifiers)
                for name in dict.fromkeys(names)
            }
        provenance = {
            "evaluation_tier": tier,
            "step_zero_certified": certified,
            "synthetic_haar_certified": cfg.get("_gate", {}).get(
                "synthetic_haar_certified", False
            ),
            "step_zero_alignment_certified": cfg.get("_gate", {}).get(
                "step_zero_alignment_certified"
            ),
            "data_verified": verified,
        }
        if joint:
            chosen = cfg.get("layers", [cfg.get("layer")])
            if chosen == "all":
                chosen = range(len(layers(parent)))
            result = intervene_layers(
                parent,
                targets,
                list(chosen),
                panels,
                cfg,
                score,
                gate_score=gate_score,
                row_gates=row_gates,
                guards=guards,
                mode=args.mode,
                save=save,
                device=device,
                **provenance,
            )
            result["parent_verification"] = (
                {name: targets[name].verification for name in targets}
                if shared
                else parent_verification(cfg)
            )
            return result
        result = intervene(
            parent,
            current,
            index,
            panels,
            cfg,
            score,
            gate_score=gate_score,
            guards=guards,
            mode=args.mode,
            save=save,
            **provenance,
        )
        result["parent_verification"] = parent_verification(cfg)
        if not cfg.get("fixture"):
            found = precision(cfg, parent, current, index)
            if args.mode == "ablate":
                del found["sqnr_undecided"]
            result.update(found)
        return result
    raise ValueError(cmd)


def scientific_config(cfg):
    return {
        k: v
        for k, v in cfg.items()
        if k not in ("site_window", "capture_rows", "time_limit")
    }


def fingerprint(args, cfg, inputs, code, kind, mode, *, sanity=False):
    config, sources = scientific_config(cfg), inputs
    if sanity:
        # Sanity never scores text, so one gate serves every classifier.
        sources = {
            k: v
            for k, v in inputs.items()
            if k not in ("classifiers", "likelihood", "sources", "native_template")
        }
        if "calibration_panels" in sources:
            sources["panels"] = sources.pop("calibration_panels")
        if "weights" in inputs:
            # Nor does it read the pair that a later command compares.
            sources["weights"] = {
                k: v for k, v in inputs["weights"].items() if k == "initial"
            }
        for field in (
            "lineage",
            "transition_kind",
            "native_think",
            "readout_mode",
            "model",
            "no_step0",
            "layer",
            "layers",
            "axis",
            "triad",
            "controls",
            "bootstraps",
            "beta_grid",
            "shared_targets",
            "plant_layer",
            "target",
            "parent",
            "step0",
            "classifier",
            "classifiers",
            "stage_training_coverage",
            "stage_training_key",
            "stages",
            "default_stage",
            "sft_parent",
        ):
            config.pop(field, None)
    dev = args.device
    if dev.startswith("cuda"):
        dev = torch.device(dev).type
    if sanity:
        for option in ("pathway", "band", "controls_at_working_only"):
            config.pop(option, None)
    return digest(
        [
            config,
            sources,
            code_hash("sanity") if sanity else code,
            args.head,
            kind,
            mode,
            dev,
        ]
    )


def calibration_gate(args, cfg, inputs, *, required=True):
    if not required and not cfg.get("fixture"):
        inputs = {**inputs, "weights": {"initial": weight_identity(cfg["initial"])}}
    gate_key = fingerprint(args, cfg, inputs, None, "mlp", "ablate", sanity=True)
    path = args.output / gate_key / "sanity.json"
    gate = shard(path, "sanity", gate_key, None) if path.exists() else None
    if required and (not gate or not gate["passed"]):
        raise ValueError("run and pass sanity for this configuration first")
    if not gate:
        return {"fingerprint": gate_key, "passed": False}
    return {
        "fingerprint": gate_key,
        "digest": digest(gate),
        **{
            k: gate[k]
            for k in (
                "passed",
                "step_zero_certified",
                "initial_step",
                "synthetic_haar_certified",
                "step_zero_alignment_certified",
                "certification_tier",
                "detection_limit",
                "layer0_identity",
                "estimator_limit",
            )
            if k in gate
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--stage")
    parser.add_argument("--model")
    parser.add_argument("--readout-mode", choices=("anchors", "all"), default="anchors")
    parser.add_argument(
        "--time-limit", type=int, default=3300, help="seconds, 0 disables the alarm"
    )
    parser.add_argument(
        "--head-matching", choices=("identity", "hungarian"), default="identity"
    )
    parser.add_argument("--site-window", type=int, default=16)
    parser.add_argument("--capture-rows", type=int, default=1024)
    parser.add_argument("--likelihood-data", type=Path)
    parser.add_argument(
        "--band", choices=("leading", "subleading", "band10_20", "full")
    )
    parser.add_argument("--controls-at-working-only", action="store_true")
    points = parser.add_mutually_exclusive_group()
    points.add_argument("--step", type=int)
    points.add_argument("--grid-n", type=int)
    points.add_argument("--tier", choices=("A0", "A", "B", "C", "all"))
    parser.add_argument("--pathway", choices=("down", "o_proj", "all", "down+o_proj"))
    parser.add_argument("--parent-revision")
    parser.add_argument("--target-revision")
    parser.add_argument("--parent-step", type=int, help="step of --parent-revision")
    parser.add_argument("--target-step", type=int, help="step of --target-revision")
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="check staged weights before resolving inputs",
    )
    chosen = parser.add_mutually_exclusive_group()
    chosen.add_argument("--layer", type=int)
    chosen.add_argument(
        "--layers",
        type=parse_layers,
        help="edit several layers together, or sum a shift over them: all, or "
        "numbers such as 1,3,4",
    )
    parser.add_argument(
        "--shared-transplant",
        action="store_true",
        help="give each row of shared_targets its own target of one parent",
    )
    parser.add_argument(
        "--axis",
        default="content",
        help="shift population: content for all four domains, or any configured axis",
    )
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
    parser.add_argument("--top-pool", choices=TOP_POOLS)
    args = parser.parse_args(argv)
    if args.time_limit < 0 or min(args.site_window, args.capture_rows) < 1:
        parser.error("invalid time or capture limits")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    if args.layers is not None and args.command not in ("intervene", "shift"):
        parser.error("--layers is only valid for intervene and shift")
    if args.shared_transplant and (args.command, args.mode) != (
        "intervene",
        "transplant",
    ):
        parser.error("--shared-transplant needs intervene --mode transplant")
    if args.command == "trace" and args.config.name == "trajectories.yaml":
        from .trace import schedule

        args.trajectory_table = args.config
        models = schedule(args.config)["models"]
        if args.model not in models:
            parser.error("select --model when passing trajectories.yaml to trace")
        args.config = args.config.parent / models[args.model]["config"]
    if args.head_matching != "identity" and args.command != "analyze-trajectories":
        parser.error("--head-matching is for analyze-trajectories")
    if args.likelihood_data and args.command != "pathway-gate":
        parser.error("--likelihood-data is for pathway-gate")
    if args.command in ("ablate-bands", "pathway-gate"):
        from .trace import schedule

        specs = schedule()["models"]
        name = args.model or args.config.stem.removesuffix("-pilot")
        if (
            name in specs
            and args.command == "pathway-gate"
            and not yaml.safe_load(args.config.read_text()).get("fixture")
        ):
            args.stage = args.stage or specs[name]["post_training"]["stage"]
    if args.command == "analyze-trajectories":
        cfg = yaml.safe_load(args.config.read_text())
        cfg.setdefault("seed", 7)
    else:
        cfg = configure(
            args.config,
            args.stage,
            args.parent_revision,
            args.target_revision,
            args.parent_step,
            args.target_step,
            shared=args.shared_transplant,
        )
    if args.command in ("ablate-bands", "pathway-gate"):
        cfg["pathway"] = args.pathway or "down+o_proj"
        cfg["band"] = args.band or "full"
        if not cfg.get("fixture"):
            spec = specs[name]
            if (
                args.config.name != spec["config"]
                and cfg["initial"]["repo"] != spec["repo"]
            ):
                parser.error("model and configuration disagree")
            if args.command == "ablate-bands":
                point = next(p for p in spec["checkpoints"] if p["n"] == 86)
                cfg["target"] = {
                    "repo": spec["repo"],
                    "step": point["step"],
                    "revision": point["revision"],
                }
                cfg["stage_training_coverage"] = "unverified_pretraining"
                cfg.pop("stage_training_key", None)
                cfg.pop("step0", None)
            elif name == "olmo3-7b" and args.likelihood_data:
                cfg["native_think"] = bool(
                    args.stage and args.stage.startswith("think_")
                )
            cfg["lineage"] = {
                **spec["post_training"],
                "pretraining_repo": spec["repo"],
                "stage": args.stage if args.command == "pathway-gate" else None,
                "joint_pre_post_allowed": spec["post_training"]["same_run"],
            }
    if (
        args.command == "select-pilot-step"
        and not cfg.get("fixture")
        and "pilot_checkpoints" not in cfg
    ):
        parser.error("select-pilot-step needs a pilot configuration")
    if args.axis != "content":
        if args.command != "shift":
            parser.error("--axis is only valid for shift")
        if args.axis not in cfg["axes"]:
            parser.error("--axis must be content or a configured axis")
        cfg["axis"] = args.axis
    # The plant layer override is for direct sanity calls only.
    cfg.pop("plant_layer", None)
    if args.pathway:
        if args.pathway == "all" and args.command != "shift":
            parser.error("use down+o_proj for joint interventions")
        cfg["pathway"] = args.pathway
    if args.band:
        cfg["band"] = args.band
    if args.controls_at_working_only:
        cfg["controls_at_working_only"] = True
    reject_weights_only(args.command, cfg)
    if args.preflight and args.command not in ("trace", "analyze-trajectories"):
        preflight(args, cfg)
    if args.layer is not None:
        cfg["layer"] = args.layer
    if args.layers is not None:
        # The default layer would otherwise enter the key of a joint edit.
        cfg.pop("layer", None)
        cfg["layers"] = args.layers
    cfg["raw"] = args.raw
    if args.command in (
        "trace",
        "shift",
        "pathway-gate",
        "ablate-bands",
        "sanity",
        "intervene",
        "track",
    ):
        cfg.update(site_window=args.site_window, capture_rows=args.capture_rows)
    if args.command == "trace":
        cfg["readout_mode"] = args.readout_mode
    if args.top_pool:
        cfg["top_pool"] = args.top_pool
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
        raise TimeoutError(f"shard exceeded {args.time_limit} seconds")

    previous = signal.signal(signal.SIGALRM, expired)
    signal.alarm(args.time_limit)
    try:
        # TF32 rounds matmul inputs to 10 mantissa bits on recent GPUs.
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        # Hash the imported code before the slow input stage, not after it.
        code = code_hash(args.command)
        if args.command == "analyze-trajectories":
            from .trajectories import analyze

            print(
                json.dumps(
                    analyze(args, code, cfg.get("fixture", False)), allow_nan=False
                )
            )
            return
        if args.command == "trace":
            from .trace import run_trace

            for report in run_trace(args, cfg, code):
                print(json.dumps(report, allow_nan=False))
            return
        resolved = resolve_inputs(args, cfg)
        inputs = resolved[0]
        training, verified = None, False
        if args.command not in (
            "sanity",
            "associate",
            "select-pilot-step",
        ) and not cfg.get("fixture"):
            # The checked label is part of the fingerprint of every result.
            training = check_training(args.data, cfg, inputs)
            cfg["stage_training_coverage"] = training["coverage"]
            verified = training["coverage"] == "verified" and built_data(
                args.data, inputs
            )

        gate = None
        if args.command in (
            "track",
            "shift",
            "intervene",
            "ablate-bands",
            "pathway-gate",
        ) and not cfg.get("fixture"):
            gate = calibration_gate(args, cfg, inputs)
            manifest = args.data / "manifest.json"
            inputs.update(
                calibration=gate,
                built_data=built_data(args.data, inputs),
                manifest=file_hash(manifest) if manifest.is_file() else None,
            )
        key = fingerprint(
            args,
            cfg,
            inputs,
            code,
            args.kind,
            args.mode,
            sanity=args.command == "sanity",
        )
        folder = args.output / key
        path = folder / (args.command + ".json")

        def compute():
            certified = gate is not None and gate["step_zero_certified"]
            run_config = cfg
            if gate:
                run_config = {**cfg, "_gate": gate}
            result = execute(
                args,
                run_config,
                folder,
                key,
                resolved,
                certified=certified,
                verified=verified,
            )
            if training is not None:
                result["stage_training"] = training
            if gate is not None:
                result["calibration_gate"] = {
                    k: v for k, v in gate.items() if k not in ("digest", "passed")
                }
                result["calibration_digest"] = gate["digest"]
            if args.command in ("ablate-bands", "pathway-gate"):
                result.update(
                    checkpoints=checkpoint_specs(args.command, cfg),
                    lineage=cfg.get("lineage"),
                    mlp_read_only=True,
                    pretraining_coverage_verified=False,
                )
                result.setdefault("calibration_gate", None)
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
