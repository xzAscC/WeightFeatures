#!/usr/bin/env python3
"""Sequential, revision-pinned staging for offline jobs. No Hub retries or Xet workers."""

import argparse
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote, urljoin
from urllib.request import HTTPRedirectHandler, Request, build_opener

import yaml
from huggingface_hub.constants import HF_HUB_CACHE
from huggingface_hub.file_download import repo_folder_name
from huggingface_hub.utils import filter_repo_objects, validate_repo_id

from weight_features.data import (
    CONTENT,
    RISK_SOURCE,
    source_files,
    stage_dir,
    validate_revision,
)
from weight_features.models import TOKENIZER_FILES, WEIGHT_FILES
from weight_features.pipeline import (
    atomic,
    checkpoint_keys,
    configure,
    stage_training,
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


def download(hub, url, path, info, prompt_only=False):
    """Verify the original bytes and publish atomically, redacting PKU in flight."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and (prompt_only or path.stat().st_size == info["size"]):
        return
    if "lfs" in info:
        checksum, expected = hashlib.sha256(), info["lfs"]["sha256"]
    else:
        checksum, expected = (
            hashlib.sha1(f"blob {info['size']}\0".encode()),
            info["blobId"],
        )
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


def stage(hub, spec, *, tokenizer=False, weights=False, shards=1, dry_run=False):
    dataset = "path" in spec
    kind = "dataset" if dataset else "model"
    repo = spec["path" if dataset else "repo"]
    validate_repo_id(repo)
    validate_revision(spec)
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
        allow_patterns = (TOKENIZER_FILES if tokenizer else []) + (
            WEIGHT_FILES if weights else []
        )
        selected = sorted(
            filter_repo_objects(
                (name for name in files if "/" not in name),
                allow_patterns=allow_patterns,
            )
        )
        if "config.json" not in selected or (
            tokenizer and "tokenizer.json" not in selected
        ):
            raise ValueError(f"missing config or tokenizer for {repo}")
        if weights:
            if "model.safetensors.index.json" in selected:
                selected = [name for name in selected if name != "model.safetensors"]
            elif "model.safetensors" not in selected:
                raise ValueError(f"no safetensors for {repo} at {rev}")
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--stage")
    parser.add_argument("--parent-revision")
    parser.add_argument("--target-revision")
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
    cfg = configure(args.config, args.stage, args.parent_revision, args.target_revision)
    hub = PoliteHub()
    if args.only != "datasets":
        tokenizer = cfg["tokenizer"]
        commands = (
            ("sanity", "track") if args.only in ("models", "all") else (args.only,)
        )
        keys = [
            key
            for command in commands
            if command != "tokenizer"
            for key in checkpoint_keys(command, cfg)
        ]
        models = [cfg[key] for key in keys]
        for i, spec in enumerate([tokenizer, *models]):
            if spec not in [tokenizer, *models][:i]:
                stage(
                    hub,
                    spec,
                    tokenizer=spec == tokenizer,
                    weights=spec in models,
                    dry_run=args.dry_run,
                )
    if args.only in ("all", "datasets"):
        catalog = yaml.safe_load((args.config.parent / cfg["datasets"]).read_text())
        training = stage_training(cfg)["key"]
        for name in dict.fromkeys([*CONTENT, *cfg["axes"], training]):
            for spec in catalog[name]:
                stage(hub, spec, shards=args.shards, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
