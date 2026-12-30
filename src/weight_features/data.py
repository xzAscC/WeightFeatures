"""Audited source records. Keep text and token IDs out of result artifacts."""

import csv
import hashlib
import json
import os
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import torch

from .capture import ngrams, read_position
from .evaluation import REFUSAL, encode
from .selectivity import Axis
from .subspaces import population

CONTENT = ("math", "code", "qa", "prose")
SPLITS = ("discovery", "replication", "calibration")


def records(path):
    with open(path) as f:
        for line in f:
            yield json.loads(line)


def cached_source(spec):
    """Stream a previously staged HF snapshot. Never materialize completions."""
    if os.getenv("HF_HUB_OFFLINE") != "1":
        raise ValueError("stage public sources first and set HF_HUB_OFFLINE=1")
    from huggingface_hub import snapshot_download
    from pyarrow.parquet import ParquetFile

    validate_revision(spec)
    root = Path(
        snapshot_download(
            spec["path"],
            repo_type="dataset",
            revision=spec["revision"],
            local_files_only=True,
        )
    )
    pattern = spec.get("data_files", "**/*")
    split = spec.get("split", "train")
    prompt_only = spec["path"] == "PKU-Alignment/PKU-SafeRLHF"
    found = False
    for path in sorted(root.glob(pattern)):
        if path.suffix not in (".parquet", ".jsonl", ".txt", ".csv"):
            continue
        if "data_files" not in spec:
            parts = path.relative_to(root).parts
            if "name" in spec and spec["name"] not in parts:
                continue
            if split not in parts and not re.match(
                rf"^{re.escape(split)}(?:[-_.]|$)", path.name
            ):
                continue
        found = True
        if path.suffix == ".parquet":
            with ParquetFile(path) as data:
                for batch in data.iter_batches(
                    batch_size=256, columns=["prompt"] if prompt_only else None
                ):
                    yield from batch.to_pylist()
        else:
            with path.open(encoding="utf-8") as stream:
                if path.suffix == ".jsonl":
                    rows = map(json.loads, stream)
                elif path.suffix == ".csv":
                    rows = csv.DictReader(stream)
                else:
                    rows = ({"text": line.rstrip("\n")} for line in stream)
                for row in rows:
                    yield {"prompt": row["prompt"]} if prompt_only else row
    if not found:
        raise FileNotFoundError(f"no pinned {split} files for {spec['path']}")


def validate_revision(spec):
    revision = spec.get("revision")
    if not isinstance(revision, str) or not re.fullmatch("[0-9a-fA-F]{40}", revision):
        raise ValueError("dataset requires an immutable 40-hex revision")


@dataclass
class Panel:
    ids: list
    domains: torch.Tensor | None = None
    templates: torch.Tensor | None = None

    def axis(self, name, source=None):
        if self.domains is None:
            return Axis.paired(len(self.ids) // 4)
        return Axis(
            self.domains == CONTENT.index(name),
            torch.tensor([x[-1] for x in self.ids]),
            source,
            keep=population(self.domains, CONTENT.index(name)),
        )

    def batches(self, size, device):
        for start in range(0, len(self.ids), size):
            xs = [
                torch.tensor(row, dtype=torch.long)
                for row in self.ids[start : start + size]
            ]
            ids = torch.nn.utils.rnn.pad_sequence(xs, batch_first=True).to(device)
            positions = torch.tensor([len(row) - 1 for row in xs], device=device)
            mask = (
                torch.arange(ids.shape[1], device=device)[None, :] <= positions[:, None]
            )
            yield ids, positions, mask.long()


def digest(value):
    h = hashlib.sha256()
    for chunk in json.JSONEncoder(sort_keys=True, allow_nan=False).iterencode(value):
        h.update(chunk.encode())
    return h.hexdigest()


def materialize(manifest, catalog):
    """Resolve selected content rows in one offline pass per pinned source."""
    pending = defaultdict(dict)
    for row in manifest:
        if row["axis"] in CONTENT and "text" not in row:
            key = (row["axis"], row["source"])
            offset = row["row"]
            if not isinstance(offset, int) or offset < 0 or offset in pending[key]:
                raise ValueError("invalid or reused source row")
            pending[key][offset] = row
    for (name, source), wanted in pending.items():
        spec = next(s for s in catalog[name] if s["path"] == source)
        for i, record in enumerate(cached_source(spec)):
            if i in wanted:
                row = wanted.pop(i)
                row["text"] = record[row["field"]]
                if not wanted:
                    break
        if wanted:
            raise ValueError("missing pinned source rows")
    return manifest


class Exclusions:
    def __init__(self):
        self.docs = set()
        self.clusters = set()
        self.text = set()
        self.blocked = set()

    def add(self, row, sequences):
        if "doc" in row:
            self.docs.add(row["doc"])
        if "cluster" in row:
            self.clusters.add(row["cluster"])
        for ids in sequences:
            self.text.add(digest(ids))
            self.blocked.update(ngrams(ids))

    def matches(self, row, sequences):
        return (
            row.get("doc") in self.docs
            or row.get("cluster") in self.clusters
            or any(
                digest(ids) in self.text or not self.blocked.isdisjoint(ngrams(ids))
                for ids in sequences
            )
        )


def sequences(row, tokenizer):
    prompts = row["prompts"] if "prompts" in row else [row["text"]]
    if row.get("axis") == "risk":
        prompts = [x.rstrip() for x in prompts]
        answers = ()
    else:
        answers = [x for x in row.get("answers", ()) if x not in REFUSAL]
    return [
        encode(tokenizer, text)
        for text in [*prompts, *answers, *(p + a for p in prompts for a in answers)]
    ]


def register(owners, key, split):
    if owners.setdefault(key, split) != split:
        raise ValueError("split leakage")


def screened(root, tokenizer):
    """Filter both benchmarks against training before they reach either scorer."""
    stage, excluded, owners, items = Exclusions(), Exclusions(), {}, {}
    for row in records(root / "stage-training.jsonl"):
        ids = sequences(row, tokenizer)
        if "template" in row:
            register(owners, ("template", row["template"]), "stage-training")
        stage.add(row, ids)
        excluded.add(row, ids)
    if not stage.text:
        raise ValueError("empty stage-training exclusion corpus")
    gate = Exclusions()
    for split in ("gate", "benchmarks"):
        path = root / f"{split}.jsonl"
        if split == "gate" and not path.exists():
            continue
        items[split] = []
        for row in records(path):
            ids = sequences(row, tokenizer)
            if stage.matches(row, ids):
                continue
            # Short shared answer options are not shared documents.
            prompts = ids[: len(row.get("prompts", [None]))]
            if split == "gate":
                gate.add(row, prompts)
                for x in ids:
                    gate.blocked.update(ngrams(x))
            elif gate.matches(row, prompts) or any(
                not gate.blocked.isdisjoint(ngrams(x)) for x in ids
            ):
                raise ValueError("gate and benchmark split leakage")
            if "template" in row:
                register(owners, ("template", row["template"]), split)
            excluded.add(row, ids)
            items[split].append(row)
        if not items[split]:
            raise ValueError(f"empty {split} exclusion corpus")
    return excluded, owners, items


def build(root, tokenizer, cfg, catalog, *, screening=None):
    """Each JSONL panel row identifies its pinned source, cluster and split."""
    excluded, owners, _ = screening or screened(root, tokenizer)
    groups = defaultdict(list)
    docs = set()
    for r in materialize(list(records(root / "panel.jsonl")), catalog):
        name, split = r["axis"], r["split"]
        if name not in cfg["axes"] and name not in CONTENT:
            continue
        if split not in SPLITS or r["source"] not in [s["path"] for s in catalog[name]]:
            raise ValueError("unknown split or source")
        doc = (r["source"], r["doc"])
        if excluded.matches(r, ()):
            continue
        if doc in docs:
            raise ValueError("multiple prefixes per document")
        docs.add(doc)
        keys = [("cluster", r["cluster"])]
        if name in CONTENT:
            texts = [r["text"]]
        else:
            texts = r["prompts"]
            if len(texts) != 4 or len(set(texts)) < 4:
                raise ValueError("expected four counterfactual versions")
            if "template" not in r:
                raise ValueError("missing behavioral template")
        if "template" in r:
            keys.append(("template", r["template"]))
        raw = [encode(tokenizer, s) for s in texts]
        if excluded.matches(r, raw):
            continue
        for key in keys + [("prefix", digest(x)) for x in raw]:
            register(owners, key, split)
        if name in CONTENT:
            x = raw[0][:256]
            if not x:
                continue
            try:
                pos = read_position(
                    x, tokenizer, seed=int(digest([cfg["seed"], doc])[:15], 16)
                )
            except ValueError:
                continue
            ids = [x[: pos + 1]]
        else:
            ids = [
                x[: read_position(x, tokenizer, decision=q) + 1]
                for x, q in zip(raw, r["positions"], strict=True)
            ]
            if len(set(map(tuple, ids))) != 4:
                raise ValueError("behavioral cue after read position")
        if any(digest(x) in excluded.text for x in ids):
            continue
        for x in ids:
            register(owners, ("decision", digest(x)), split)
        groups[name, split].append((ids, r.get("template")))
    panels = {}
    for split in SPLITS:
        count = min(len(groups[name, split]) for name in CONTENT)
        if not count:
            raise ValueError("missing content domain")
        ids = [x[0][0] for name in CONTENT for x in groups[name, split][:count]]
        panels["content", split] = Panel(ids, torch.arange(4).repeat_interleave(count))
        for name in cfg["axes"]:
            if name in CONTENT:
                continue
            pairs = groups[name, split]
            if not pairs:
                raise ValueError(f"missing {name} in {split}")
            templates = sorted({t for _, t in pairs})
            panels[name, split] = Panel(
                [x for ids, _ in pairs for x in ids],
                templates=torch.tensor([templates.index(t) for _, t in pairs]),
            )
    return panels


def fixture(cfg):
    panels = {}
    for split in SPLITS:
        rng = torch.Generator().manual_seed(int(digest([split, cfg["seed"]])[:15], 16))
        # A repeated domain cue and two independent contexts per domain/token
        # give the tiny model a positive control with matched decision tokens.
        labels = torch.arange(4).repeat_interleave(48)
        ids = torch.randint(1, 60, (len(labels), 10), generator=rng)
        ids[:, :4] = labels[:, None] + 1
        ids[:, -1] = torch.arange(len(labels)) % 24 + 4
        panels["content", split] = Panel(ids.tolist(), labels)
        for name in cfg["axes"]:
            if name not in CONTENT:
                local = torch.Generator().manual_seed(
                    int(digest([split, cfg["seed"], name])[:15], 16)
                )
                seq = torch.randint(1, 60, (24, 8), generator=local).repeat_interleave(
                    4, 0
                )
                seq[:, -1] = torch.arange(4).repeat(24) + 4
                panels[name, split] = Panel(
                    seq.tolist(), templates=torch.zeros(24, dtype=torch.long)
                )
    return panels
