#!/usr/bin/env python3
"""Sequential, revision-pinned staging for offline jobs. No Hub retries or Xet workers."""

import argparse
import hashlib
import json
import os
import tempfile
import time
import zipfile
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote, urljoin
from urllib.request import HTTPRedirectHandler, Request, build_opener

import torch
import yaml
from huggingface_hub.constants import HF_HUB_CACHE
from huggingface_hub.file_download import repo_folder_name
from huggingface_hub.utils import filter_repo_objects, validate_repo_id

from weight_features.data import (
    ATTRIBUTES,
    BEHAVIORS,
    CONTENT,
    GUARDS,
    RISK_SOURCE,
    check_shards,
    source_files,
    stage_dir,
    validate_revision,
)
from weight_features.models import (
    CONVERTED,
    OVERWRITTEN,
    PICKLED_FILES,
    SHARDED,
    TOKENIZER_FILES,
    VOCABULARIES,
    WEIGHT_FILES,
    check_single_step,
    check_step,
    single_file,
)
from weight_features.pipeline import (
    active_classifiers,
    atomic,
    checkpoint_keys,
    configure,
    file_hash,
    pilot_specs,
    pinned_steps,
    training_specs,
    verify_tokenizers,
    with_steps,
)

HUB = "https://huggingface.co/"


class ManualRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


class PoliteHub:
    def __init__(self):
        self.client = build_opener(ManualRedirect)
        self.last = None

    def open(self, url):
        for _ in range(8):
            if not url.startswith("https://"):
                raise ValueError("expected HTTPS")
            if self.last is not None:
                time.sleep(max(0, 3.6 - (time.monotonic() - self.last)))
            self.last = time.monotonic()
            try:
                return self.client.open(
                    Request(
                        url,
                        headers={"User-Agent": "WeightFeatures/0.1 offline-staging"},
                    ),
                    timeout=120,
                )
            except HTTPError as exc:
                exc.close()
                if exc.code not in (301, 302, 303, 307, 308):
                    # This includes 429 and 503. Never retry or log signed URLs.
                    raise SystemExit(f"staging stopped on HTTP {exc.code}") from None
                url = urljoin(url, exc.headers["Location"])
        raise ValueError("too many Hub redirects")


def published_hash(info):
    """An empty checksum and the value that the Hub lists for a file."""
    if "lfs" in info:
        return hashlib.sha256(), info["lfs"]["sha256"]
    return hashlib.sha1(f"blob {info['size']}\0".encode()), info["blobId"]


def cached(path, info):
    """Whether the local bytes are the published ones. Equal sizes prove nothing."""
    if not path.is_file() or path.stat().st_size != info["size"]:
        return False
    checksum, expected = published_hash(info)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            checksum.update(chunk)
    if checksum.hexdigest() == expected:
        return True
    print("cached file differs from the Hub, downloading again:", path.name, flush=True)
    return False


def download(hub, url, path, info, prompt_only=False):
    """Verify the original bytes and publish atomically, redacting PKU in flight."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # The redacted copy of a prompt-only file has no published hash.
    if path.is_file() if prompt_only else cached(path, info):
        return
    checksum, expected = published_hash(info)
    count = 0
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as output:
        tmp = Path(output.name)
        try:
            with hub.open(url) as response:
                chunks = (
                    response
                    if prompt_only
                    else iter(lambda: response.read(1 << 20), b"")
                )
                for chunk in chunks:
                    count += len(chunk)
                    checksum.update(chunk)
                    if prompt_only:
                        chunk = (
                            json.dumps({"prompt": json.loads(chunk)["prompt"]}) + "\n"
                        ).encode()
                    output.write(chunk)
            if count != info["size"] or checksum.hexdigest() != expected:
                raise ValueError(f"Hub integrity check failed for {path.name}")
            output.flush()
            os.fsync(output.fileno())
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def published_weights(names, repo, revision=None):
    """Choose one complete weight set, preferring safetensors over pickles.

    Single files of the SHARDED repositories were overwritten by the final model,
    and the loader refuses them. Only an indexed set identifies their revision,
    apart from the few revisions whose single file is on record.
    """
    if "model.safetensors.index.json" in names:
        return [
            name
            for name in names
            if name != "model.safetensors" and not name.startswith("pytorch_model")
        ]
    if single_file(repo, revision) is not None:
        if "model.safetensors" not in names:
            raise ValueError(f"missing single file for {repo}")
        return [name for name in names if not name.startswith("pytorch_model")]
    if repo in SHARDED:
        if "pytorch_model.bin.index.json" not in names:
            raise ValueError(f"no indexed shards for {repo}")
        return [
            name
            for name in names
            if name != "pytorch_model.bin" and not name.endswith(".safetensors")
        ]
    pickled = {name for name in names if name.startswith("pytorch_model")}
    if "model.safetensors" in names:
        return [name for name in names if name not in pickled]
    if "pytorch_model.bin.index.json" in pickled:
        pickled.discard("pytorch_model.bin")
    elif "pytorch_model.bin" in pickled:
        pickled = {"pytorch_model.bin"}
    else:
        raise ValueError(f"no weights for {repo}")
    return [
        name
        for name in names
        if name in pickled or not name.startswith("pytorch_model")
    ]


def check_published(repo, revision, files):
    """Compare the listed hashes with the record before anything is downloaded."""
    known = single_file(repo, revision)
    for name, info in files.items():
        listed = info.get("lfs", {}).get("sha256")
        if listed in OVERWRITTEN:
            raise ValueError(f"{name} of {repo} holds the weights of another step")
        if (
            known is not None
            and name == known["file"]
            and (info["size"], listed) != (known["bytes"], known["sha256"])
        ):
            raise ValueError(f"{name} of {repo} is not the recorded file")


def read_pickle(path):
    """Load tensors with the restricted unpickler, which runs no code."""
    # Files older than the zip format cannot be mapped into memory.
    return torch.load(
        path, map_location="cpu", weights_only=True, mmap=zipfile.is_zipfile(path)
    )


def usable(name, value):
    """Whether a published tensor is finite, apart from known causal masks.

    Early GPT-NeoX files store the mask value -1e9, which is -inf in FP16. No
    current model reads this buffer.
    """
    finite = torch.isfinite(value)
    if name.endswith((".attention.masked_bias", ".attn.masked_bias")):
        finite |= value == -torch.inf
    return bool(finite.all())


def shard_names(root, repo):
    """Map every pickled weight file to the safetensors file made from it."""
    index = root / "pytorch_model.bin.index.json"
    if not index.is_file():
        return None, {"pytorch_model.bin": "model.safetensors"}
    chart = json.loads(index.read_text())["weight_map"]
    sources = sorted(set(chart.values()))
    if any(Path(x).name != x or not x.endswith(".bin") for x in sources):
        raise ValueError("invalid pickled index")
    check_shards({"path": repo}, sources, first=1)
    return chart, {
        x: x.replace("pytorch_model", "model").removesuffix(".bin") + ".safetensors"
        for x in sources
    }


def convert(root, repo):
    """Rewrite verified pickled shards as safetensors that the loader accepts.

    The restricted unpickler builds tensors only and runs no code. The index is
    written last, so an interrupted conversion is never mistaken for a complete
    one. conversion.json records the sizes and hashes of sources and results. Each
    result also names its source in its header, so that the loader refuses it if
    this record is missing.
    """
    from safetensors.torch import save_file

    chart, names = shard_names(root, repo)
    # A stale index or single file would mark a repeated conversion as complete too
    # early. The loader accepts model.safetensors without an index.
    result = ("model.safetensors",) if chart is None else ()
    for stale in (*result, "model.safetensors.index.json", "conversion.json"):
        (root / stale).unlink(missing_ok=True)
    written, total, record = {}, 0, {}
    for source in names:
        state = read_pickle(root / source)
        if not isinstance(state, dict) or not state:
            raise ValueError(f"{source} holds no state dict")
        expected = (
            None if chart is None else {k for k, v in chart.items() if v == source}
        )
        if expected is not None and set(state) != expected:
            raise ValueError(f"{source} does not hold the tensors of its index")
        for name, value in state.items():
            if not isinstance(value, torch.Tensor) or name in written:
                raise ValueError(f"invalid entry {name} in {source}")
            if value.is_floating_point() and not usable(name, value):
                raise FloatingPointError(name)
            # Tied or sliced tensors share storage, which safetensors rejects.
            state[name] = value.clone().contiguous()
            written[name] = names[source]
            total += value.numel() * value.element_size()
        with tempfile.NamedTemporaryFile(
            dir=root, suffix=".partial", delete=False
        ) as output:
            tmp = Path(output.name)
        try:
            save_file(state, tmp, metadata={"format": "pt", CONVERTED: source})
            check = {k: (v.dtype, v.shape) for k, v in state.items()}
            del state
            verify_file(tmp, root / source, check)
            os.replace(tmp, root / names[source])
        finally:
            tmp.unlink(missing_ok=True)
        record[source] = {
            "bytes": (root / source).stat().st_size,
            "sha256": file_hash(root / source),
            "file": names[source],
            "file_bytes": (root / names[source]).stat().st_size,
            "file_sha256": file_hash(root / names[source]),
        }
    atomic(root / "conversion.json", record)
    if chart is not None:
        atomic(
            root / "model.safetensors.index.json",
            {"metadata": {"total_size": total}, "weight_map": written},
        )


def verify_file(path, source, expected):
    """Compare the written file with a fresh read of the pickled original."""
    from safetensors import safe_open

    original = read_pickle(source)
    with safe_open(path, framework="pt") as stored:
        if set(stored.keys()) != set(expected):
            raise ValueError("converted tensor names differ")
        for name, (dtype, shape) in expected.items():
            value = stored.get_tensor(name)
            if (value.dtype, value.shape) != (dtype, shape) or not torch.equal(
                value, original[name]
            ):
                raise ValueError(f"converted tensor differs: {name}")


def converted(root, repo):
    """Whether an earlier run converted this snapshot and its files are intact.

    The record has to cover exactly the published shards. Sizes are compared
    before the slower hashes, and any difference repeats the conversion.
    """
    path, index = root / "conversion.json", root / "model.safetensors.index.json"
    if not path.is_file():
        return False
    chart, names = shard_names(root, repo)
    try:
        record = json.loads(path.read_text())
        if {source: row["file"] for source, row in record.items()} != names:
            return False
        if chart is not None:
            expected = {name: names[source] for name, source in chart.items()}
            if json.loads(index.read_text())["weight_map"] != expected:
                return False
        checks = [
            (root / name, row[size], row[sha])
            for source, row in record.items()
            for name, size, sha in (
                (source, "bytes", "sha256"),
                (row["file"], "file_bytes", "file_sha256"),
            )
        ]
        return all(p.stat().st_size == size for p, size, _ in checks) and all(
            file_hash(p) == sha for p, _, sha in checks
        )
    except (FileNotFoundError, KeyError, TypeError, AttributeError, ValueError):
        return False


def stage(
    hub,
    spec,
    *,
    tokenizer=False,
    weights=False,
    classifier=False,
    shards=1,
    dry_run=False,
):
    dataset = "path" in spec
    kind = "dataset" if dataset else "model"
    repo = spec["path" if dataset else "repo"]
    validate_repo_id(repo)
    validate_revision(spec)
    if weights:
        # Loss outliers may be staged for comparisons of weights alone.
        check_step(repo, spec.get("step"), weights_only=True)
        check_single_step(repo, spec["revision"], spec.get("step"))
    rev = spec["revision"]
    with hub.open(f"{HUB}api/{kind}s/{repo}/revision/{rev}?blobs=true") as response:
        meta = json.load(response)
    if meta["sha"] != rev:
        raise ValueError("Hub revision mismatch")
    files = {row["rfilename"]: row for row in meta["siblings"]}
    root = (
        Path(HF_HUB_CACHE)
        / repo_folder_name(repo_id=repo, repo_type=kind)
        / "snapshots"
        / rev
    )
    prompt_only = repo == RISK_SOURCE
    if dataset:
        selected = source_files(spec, files)
        if spec.get("all_shards") is not True:
            selected = selected[:shards]
        if prompt_only:
            root = stage_dir(spec) / "prompt-only"
            if any(not name.endswith(".jsonl") for name in selected):
                raise ValueError("PKU requires prompt-only JSONL streaming")
    else:
        tokenizer = tokenizer or classifier
        allow_patterns = (TOKENIZER_FILES if tokenizer else []) + (
            [*WEIGHT_FILES, *PICKLED_FILES] if weights or classifier else []
        )
        selected = sorted(
            filter_repo_objects(
                (name for name in files if "/" not in name),
                allow_patterns=allow_patterns,
            )
        )
        # A classifier may publish any complete vocabulary that transformers reads.
        vocabulary = (
            any(files <= set(selected) for files in VOCABULARIES)
            if classifier
            else "tokenizer.json" in selected
        )
        if "config.json" not in selected or (tokenizer and not vocabulary):
            raise ValueError(f"missing config or tokenizer for {repo}")
        if weights or classifier:
            selected = published_weights(selected, repo, rev)
            if classifier and any("index.json" in name for name in selected):
                raise ValueError(f"sharded classifiers are not supported: {repo}")
        if weights:
            check_published(repo, rev, {name: files[name] for name in selected})
    if not selected:
        raise ValueError(f"no matching files for {repo}")
    for name in selected:
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError("invalid Hub path")
        print(repo, rev, name, files[name]["size"], flush=True)
        if not dry_run:
            prefix = "datasets/" if dataset else ""
            download(
                hub,
                f"{HUB}{prefix}{repo}/resolve/{rev}/{quote(name)}",
                root / name,
                files[name],
                prompt_only,
            )
    if dataset and not dry_run:
        atomic(stage_dir(spec) / "shards.json", selected)
    # Classifiers keep their pickles, which load_classifier reads with the same
    # restricted unpickler. Language models are only loaded from safetensors.
    pickled = not dataset and any(name.startswith("pytorch_model") for name in selected)
    if weights and pickled and not dry_run and not converted(root, repo):
        convert(root, repo)


def model_specs(args, cfg):
    """Checkpoints to stage: the measured pair and, by default, every stage.

    An explicit stage or revision restricts the transfer to that pair.
    """
    # Every command on a pair identifies its gate by the initial weights.
    commands = ("sanity",) if args.only == "sanity" else ("sanity", "track")
    specs = [
        cfg[key]
        for command in commands
        if args.only != "tokenizer"
        for key in checkpoint_keys(command, cfg)
    ]
    if args.only in ("models", "all") and not restricted(args):
        raw = yaml.safe_load(args.config.read_text())
        raw = with_steps(raw, pinned_steps(raw))
        specs.extend(pilot_specs(cfg).values())
        specs += [
            row[key]
            for row in stage_rows(raw)
            for key in ("initial", "parent", "step0", "target")
            if key in row
        ]
    return distinct(specs)


def restricted(args):
    """An explicit stage or revision limits every transfer to that pair."""
    return bool(args.stage or args.parent_revision or args.target_revision)


def distinct(rows, key=lambda row: row):
    found = []
    for row in rows:
        if key(row) not in [key(other) for other in found]:
            found.append(row)
    return found


def stage_rows(raw):
    """Every configured stage, also those that a shared target spells out."""
    shared = raw.get("shared_targets", {}).values()
    return [
        *raw.get("stages", {}).values(),
        *(row for row in shared if isinstance(row, dict)),
    ]


def classifier_specs(args, cfg):
    """Reward classifiers of the chosen triad or, by default, of every triad."""
    if restricted(args):
        found = active_classifiers(cfg)
    else:
        raw = yaml.safe_load(args.config.read_text())
        names = {*cfg["triad"], *raw.get("triad", ()), *raw.get("shared_targets", ())}
        names.update(*(row.get("triad", ()) for row in stage_rows(raw)))
        available = raw.get("classifiers", {})
        found = {name: spec for name, spec in available.items() if name in names}
    # Two axes may read different labels of one classifier.
    return distinct(found.values(), lambda spec: (spec["repo"], spec["revision"]))


def dataset_specs(args, cfg, catalog):
    """Sources of every catalog axis and of the stages whose text is excluded.

    The builder fixes the scored items of all axes first, enabled or not, so that
    no axis can change another one.
    """
    axes = [x for x in (*CONTENT, *BEHAVIORS, *ATTRIBUTES, *GUARDS) if x in catalog]
    claims = [cfg]
    if not restricted(args):
        raw = yaml.safe_load(args.config.read_text())
        claims += [row for row in stage_rows(raw) if "stage_training_key" in row]
    training = [spec for claim in claims for spec in training_specs(claim, catalog)]
    return distinct([*(s for name in axes for s in catalog[name]), *training])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--stage")
    parser.add_argument("--model")
    parser.add_argument("--tier", choices=("A0", "A", "B", "C", "all"), default="all")
    parser.add_argument(
        "--preflight", action="store_true", help="verify the selected snapshots offline"
    )
    parser.add_argument("--parent-revision")
    parser.add_argument("--target-revision")
    parser.add_argument("--parent-step", type=int)
    parser.add_argument("--target-step", type=int)
    parser.add_argument(
        "--only",
        choices=("all", "datasets", "models", "tokenizer", "sanity", "track"),
        default="all",
    )
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.shards < 1:
        parser.error("positive shard count required")
    hub = PoliteHub()
    if args.config.name == "sources.yaml":
        for spec in yaml.safe_load(args.config.read_text()).values():
            if args.preflight:
                from weight_features.data import cached_source

                os.environ["HF_HUB_OFFLINE"] = "1"
                next(cached_source(spec))
            else:
                stage(hub, spec, shards=args.shards, dry_run=args.dry_run)
        return
    if args.config.name == "trajectories.yaml":
        from argparse import Namespace

        from weight_features.trace import schedule, select_points

        table = schedule(args.config)
        if args.model and args.model not in table["models"]:
            parser.error("unknown trajectory model")
        for name, spec in table["models"].items():
            if args.model and name != args.model:
                continue
            points = select_points(spec, table["tiers"], tier=args.tier)
            extra = [
                {"repo": spec["repo"], "revision": r["revision"], "step": r["step"]}
                for r in points
            ]
            local = Namespace(**vars(args))
            local.config = args.config.parent / spec["config"]
            local.stage = spec["post_training"]["stage"]
            stage_config(hub, local, extra)
        return
    stage_config(hub, args)


def stage_config(hub, args, extra=()):
    cfg = configure(
        args.config,
        args.stage,
        args.parent_revision,
        args.target_revision,
        args.parent_step,
        args.target_step,
    )
    if args.only != "datasets":
        from weight_features.pipeline import weight_identity

        tokenizer = cfg["tokenizer"]
        models = model_specs(args, cfg)
        if args.only in ("models", "all", "track"):
            pilot = (
                pilot_specs(cfg).values()
                if extra and args.only in ("models", "all")
                else ()
            )
            models = distinct([*models, *extra, *pilot])
        think = [
            row["target"]
            for name, row in cfg.get("stages", {}).items()
            if name.startswith("think_")
            and (not restricted(args) or row["target"] == cfg.get("target"))
        ]
        tokenizers = [
            tokenizer,
            *[s for s in think if s in models or args.only == "tokenizer"],
        ]
        for spec in distinct([*tokenizers, *models]):
            if args.preflight:
                if spec in models:
                    weight_identity(spec)
                if spec in tokenizers:
                    verify_tokenizers(
                        {**cfg, "target": spec, "native_think": spec != tokenizer}
                    )
            else:
                stage(
                    hub,
                    spec,
                    tokenizer=spec in tokenizers,
                    weights=spec in models,
                    dry_run=args.dry_run,
                )

        if args.only in ("models", "all"):
            for spec in classifier_specs(args, cfg):
                if args.preflight:
                    from weight_features.models import classifier_files

                    classifier_files(spec)
                else:
                    stage(hub, spec, classifier=True, dry_run=args.dry_run)
    if args.only in ("all", "datasets"):
        catalog = yaml.safe_load((args.config.parent / cfg["datasets"]).read_text())
        for spec in dataset_specs(args, cfg, catalog):
            if args.preflight:
                from weight_features.data import cached_source

                os.environ["HF_HUB_OFFLINE"] = "1"
                next(cached_source(spec))
            else:
                stage(hub, spec, shards=args.shards, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
