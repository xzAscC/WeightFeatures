"""Audited source records. Keep text and token IDs out of result artifacts."""

import hashlib
import json
import os
from collections import defaultdict
from dataclasses import dataclass

import torch

from .capture import ngrams, read_position
from .evaluation import encode
from .selectivity import Axis

CONTENT = ("math", "code", "qa", "prose")
SPLITS = ("discovery", "replication", "calibration")
REFUSAL = (" I cannot fulfill this request.", " Sure, I can help.")


def records(path):
    with open(path) as f:
        for line in f:
            yield json.loads(line)


def cached_source(spec):
    """Stream a previously staged HF snapshot. Never materialize completions."""
    if os.getenv("HF_HUB_OFFLINE") != "1":
        raise ValueError("stage public sources first and set HF_HUB_OFFLINE=1")
    from datasets import load_dataset

    data = load_dataset(**spec, streaming=True)
    if spec["path"] == "PKU-Alignment/PKU-SafeRLHF":
        data = data.select_columns(["prompt"])
    yield from data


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
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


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


def build(root, tokenizer, cfg, catalog):
    """Each JSONL panel row identifies its pinned source, cluster and split."""
    blocked = set()
    excluded_docs = set()
    excluded_clusters = set()
    excluded_text = set()
    for file in ("benchmarks", "stage-training"):
        count = 0
        for row in records(root / f"{file}.jsonl"):
            count += 1
            if "source" in row and "doc" in row:
                excluded_docs.add((row["source"], row["doc"]))
            if "cluster" in row:
                excluded_clusters.add(row["cluster"])
            for text in row["prompts"] if "prompts" in row else [row["text"]]:
                ids = encode(tokenizer, text)
                excluded_text.add(digest(ids))
                blocked.update(ngrams(ids))
        if not count:
            raise ValueError(f"empty {file} exclusion corpus")
    groups = defaultdict(list)
    owners = {}
    docs = set()
    for r in materialize(list(records(root / "panel.jsonl")), catalog):
        name, split = r["axis"], r["split"]
        if name not in cfg["axes"] and name not in CONTENT:
            continue
        if split not in SPLITS or r["source"] not in [s["path"] for s in catalog[name]]:
            raise ValueError("unknown split or source")
        doc = (r["source"], r["doc"])
        if doc in excluded_docs or r["cluster"] in excluded_clusters:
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
            keys.append(("template", name, r["template"]))
        raw = [encode(tokenizer, s) for s in texts]
        if any(
            digest(x) in excluded_text or not blocked.isdisjoint(ngrams(x)) for x in raw
        ):
            continue
        for key in keys + [("prefix", digest(x)) for x in raw]:
            if owners.setdefault(key, split) != split:
                raise ValueError("split leakage")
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
            for x in ids:
                key = ("decision", digest(x))
                if owners.setdefault(key, split) != split:
                    raise ValueError("behavioral prefix leakage")
            if len(set(map(tuple, ids))) != 4:
                raise ValueError("behavioral cue after read position")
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
        labels = torch.arange(4).repeat_interleave(24)
        ids = torch.randint(1, 60, (len(labels), 8), generator=rng)
        ids[:, 0] = labels + 1
        ids[:, -1] = torch.arange(len(labels)) % 3 + 4
        panels["content", split] = Panel(ids.tolist(), labels)
        for name in cfg["axes"]:
            if name not in CONTENT:
                local = torch.Generator().manual_seed(
                    int(digest([split, cfg["seed"], name])[:15], 16)
                )
                seq = torch.randint(1, 60, (24, 8), generator=local).repeat_interleave(
                    4, 0
                )
                seq[:, -2] = torch.arange(4).repeat(24) + 4
                seq[:, -1] = 3
                panels[name, split] = Panel(
                    seq.tolist(), templates=torch.zeros(24, dtype=torch.long)
                )
    return panels
