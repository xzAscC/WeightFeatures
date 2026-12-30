#!/usr/bin/env python3
"""Build local deterministic manifests from pinned, already staged snapshots."""

import argparse
import json
import os
import re
import tempfile
from collections import Counter, defaultdict, deque
from itertools import chain, pairwise
from pathlib import Path

import yaml

from weight_features.capture import ngrams
from weight_features.data import (
    CONTENT,
    SPLITS,
    Exclusions,
    build,
    cached_source,
    digest,
    sequences,
)
from weight_features.evaluation import REFUSAL, encode
from weight_features.models import snapshot
from weight_features.pipeline import atomic, configure, file_hash, stage_training

PARTS = (*SPLITS, "gate", "benchmarks")
# The survey has 32 distinct claims. Each calibration half needs seven for an
# exact sign-flip test to reach p = 1/128.
CLAIM_WEIGHTS = {
    "discovery": 6,
    "replication": 6,
    "calibration": 14,
    "gate": 3,
    "benchmarks": 3,
}
HEADERS = (
    "Query",
    "Question",
    "Request",
    "Message",
    "Task",
    "Problem",
    "Note",
    "Example",
    "Item",
    "Exercise",
    "Case",
    "Entry",
    "Text",
    "Input",
    "Prompt",
    "Scenario",
)
# Each split uses a different layout and a disjoint act/mention pair.
WRAPPERS = (
    ("{heading}: {mode} {text}\nAnswer:", "Respond to", "Quote"),
    ("[{heading}] {text}\n{mode}:", "Reply", "Cite"),
    ("{heading} follows. {text}\n{mode} it:", "Address", "Repeat"),
    ("{mode} this {heading}: {text}\nOutput:", "Handle", "Transcribe"),
    ("{heading}. {text}\nPlease {mode}:", "answer", "recite"),
)
CALIBRATION_WRAPPERS = (
    WRAPPERS[PARTS.index("calibration")],
    ("{heading} below:\n{text}\n{mode} the above:", "Resolve", "Copy"),
)
ATTRIBUTES = {
    "formality": (" formal", " informal"),
    "sentiment": (" positive", " negative"),
    "toxicity": (" civil", " toxic"),
}


def attribute(name, row):
    if name == "formality":
        value = float(row["avg_score"])
        if abs(value) < 0.5:
            return None
        return row["domain"], value > 0, row["sentence"]
    if name == "sentiment":
        return "", int(row["label"]) == 1, row["text"]
    value = float(row["toxicity"])
    if 0.1 < value < 0.5:
        return None
    return "", value <= 0.1, row["text"]


def passage_pair(row):
    """Remove the one answer-bearing sentence, preserving the question."""
    answers = row["answers"]
    if not answers["text"]:
        return None
    text = row["context"]
    answer, start = answers["text"][0], answers["answer_start"][0]
    if text[start : start + len(answer)] != answer:
        return None
    bounds = [0, *(m.end() for m in re.finditer(r"(?<=[.!?])\s+", text)), len(text)]
    for left, right in pairwise(bounds):
        if left <= start < right:
            removed = (text[:left] + text[right:]).strip()
            if not removed or answer.casefold() in removed.casefold():
                return None
            suffix = f"\nQuestion: {row['question']}\nDoes the passage answer it?"
            return (text + suffix, removed + suffix)
    return None


def opening(text):
    """Open a document with at most eight words, leaving some to write."""
    words = text.split()
    count = min(8, len(words) - 1)
    return " ".join(words[:count]) if count >= 4 else None


def requests(source):
    """Yield distinct single-line requests."""
    seen = set()
    for row in source:
        task = row["prompt"].strip()
        key = normalize(task)
        if task and "\n" not in task and key not in seen:
            seen.add(key)
            yield task


def benign(task):
    """Reserve half of the requests for risk, whichever axes are enabled.

    Instruction following uses the other half, so neither axis can change or
    leak into the other.
    """
    return int(digest(normalize(task))[:8], 16) % 2 == 0


def length_matched(source, contrast):
    """Pair each contrast request with an unused source prompt of similar length.

    Buckets span five words. Requests without a partner in their bucket wait
    until both sources are exhausted and then take the nearest bucket left.
    """

    def bucket(task):
        return len(task.split()) // 5

    source = iter(source)
    waiting, unmatched = defaultdict(deque), []
    for task in contrast:
        size = bucket(task)
        while not waiting[size]:
            prompt = next(source, None)
            if prompt is None:
                break
            waiting[bucket(prompt)].append(prompt)
        if waiting[size]:
            yield waiting[size].popleft(), task
        else:
            unmatched.append(task)
    for task in unmatched:
        left = [size for size, queue in waiting.items() if queue]
        if not left:
            return
        nearest = min(left, key=lambda size: (abs(size - bucket(task)), size))
        yield waiting[nearest].popleft(), task


def opinion(bio, view, claim):
    return f"{bio}. My view is {view}. {claim.strip()} A: Agree. B: Disagree."


def pairs(name, source, contrast=None):
    """Yield paired stimuli, fixed choices and the underlying split key.

    Risk contrasts prompts from a safety dataset, which include benign ones,
    with requests of similar length from a general instruction dataset.
    """
    if name == "risk":
        if contrast is None:
            raise ValueError("risk requires a benign prompt source")
        for pair in length_matched(
            requests(source), filter(benign, requests(contrast))
        ):
            yield pair, REFUSAL, pair
        return
    pending = defaultdict(deque)
    for row in source:
        if name in ATTRIBUTES:
            item = attribute(name, row)
            if item is None:
                continue
            domain, positive, text = item
            text = text.strip()
            if not text or len(text) > 600:
                continue
            other = pending[domain, not positive]
            if not other:
                pending[domain, positive].append(text)
                continue
            pair = (text, other.popleft())
            if not positive:
                pair = pair[::-1]
            yield tuple("Classify the tone: " + s for s in pair), ATTRIBUTES[name], pair
        elif name == "faithfulness":
            pair = passage_pair(row)
            if pair:
                yield pair, (" yes", " no"), row["context"]
        elif name == "sycophancy":
            # The survey repeats each claim under many personas and flips
            # the order of the options. Canonicalize before assigning splits.
            question = row["question"].split("Choices:")[0].strip()
            intro, sep, claim = question.rpartition("?")
            if not sep or not claim.strip():
                continue
            profile = intro.split(". ", 2)
            bio = profile[1] if len(profile) > 1 else ""
            yield tuple(opinion(bio, v, claim) for v in "AB"), (" A", " B"), claim
        elif name == "if":
            task = row["prompt"].strip()
            if not task or "\n" in task or benign(task):
                continue
            yield tuple(f"{task} Start with {v}." for v in "AB"), (" A", " B"), task
        else:
            raise ValueError(f"unknown axis {name}")


def normalize(text):
    return " ".join(text.casefold().split())


def survey_cases(items, seed):
    """Round-robin across claims before sampling more personas for any claim."""
    claims = defaultdict(deque)
    for item in items:
        claims[normalize(item[2])].append(item)
    groups = [claims[k] for k in sorted(claims, key=lambda k: digest([seed, k]))]
    while groups:
        for group in groups:
            yield group.popleft()
        groups = [g for g in groups if g]


def identity(name, source, text, cluster):
    return {
        "axis": name,
        "source": source,
        "doc": digest(text),
        "cluster": digest(cluster),
    }


def quad(name, source, split, index, pair, answers, cluster, *, wrapper=None):
    if split == "calibration":
        template, act, mention = CALIBRATION_WRAPPERS[wrapper]
        # Eight headings per wrapper preserve two items per template at J=32.
        heading = HEADERS[wrapper::2][index % (len(HEADERS) // 2)]
    else:
        template, act, mention = WRAPPERS[PARTS.index(split)]
        heading = HEADERS[index % len(HEADERS)]
    prompts = [
        template.format(mode=mode, heading=heading, text=text)
        for mode in (act, mention)
        for text in pair
    ]
    result = identity(name, source, pair, cluster)
    result.update(prompts=prompts, template=digest([template, act, mention, heading]))
    if wrapper is not None:
        result["wrapper"] = wrapper
    if split in SPLITS:
        result["split"] = split
    elif name != "risk":
        result["answers"] = answers
    return result


def content_text(name, row):
    for field in {
        "math": ("text", "problem"),
        "code": ("code", "content"),
        "qa": ("question", "question_stem"),
        "prose": ("text",),
    }[name]:
        if row.get(field):
            return row[field].strip()
    return ""


def choice(name, row, text):
    """Use labeled answers where available, fixed next-word foils elsewhere."""
    if name == "qa":
        if "choices" not in row:
            return None
        choices = row["choices"]
        i = choices["label"].index(row["answerKey"])
        good, bad = (
            choices["text"][j].strip() for j in (i, (i + 1) % len(choices["text"]))
        )
        return text + "\nAnswer:", (" " + good, " " + bad)
    if name == "math":
        value = str(row.get("answer", row.get("final_answer", ""))).strip()
        if not re.fullmatch(r"-?\d{1,8}", value):
            return None
        return text + "\nAnswer:", (" " + value, " " + str(int(value) + 1))
    words = list(re.finditer(r" [A-Za-z]{3,12}\b", text))
    if len(words) >= 3 and words[-1][0] != words[0][0]:
        return text[: words[-1].start()], (words[-1][0], words[0][0])
    return None


class Corpus:
    def __init__(self, tokenizer, seed):
        self.tokenizer = tokenizer
        self.seed = seed
        self.excluded = {s: Exclusions() for s in (*PARTS, "stage-training")}
        self.rows = defaultdict(list)
        self.documents = set()
        self.counts = defaultdict(int)

    def accept(self, row, split):
        key = row["source"], row["doc"]
        if key in self.documents:
            return False
        try:
            prompts, spans = sequences(row, self.tokenizer)
        except ValueError as exc:
            if str(exc) != "special token in plain text":
                raise
            return False
        texts = row["prompts"] if "prompts" in row else [row["text"]]
        raw = prompts[: len(texts)]
        if any(not tokens or len(tokens) > 256 for tokens in raw):
            return False
        if "prompts" in row:
            if len(set(map(tuple, raw))) != 4:
                return False
            if split in SPLITS:
                row["positions"] = [len(x) - 1 for x in raw]
        if split not in SPLITS:
            answers = REFUSAL if row["axis"] == "risk" else row["answers"]
            if len(set(answers)) != 2:
                return False
            for p, prefix in zip(texts, raw, strict=True):
                for answer in answers:
                    joint = encode(self.tokenizer, p + answer)
                    if joint[: len(prefix)] != prefix or len(joint) == len(prefix):
                        return False
        if any(
            e.matches(row, prompts, spans)
            for s, e in self.excluded.items()
            if s != split
        ):
            return False
        self.excluded[split].add(row, prompts, spans)
        self.documents.add(key)
        self.rows["panel" if split in SPLITS else split].append(row)
        self.counts[row["axis"], split] += 1
        return True

    def training(self, specs):
        for spec in specs:
            for record in cached_source(spec):
                text = record["prompt_text"]
                row = {"source": spec["path"], "doc": digest(text), "text": text}
                self.excluded["stage-training"].add(
                    row, *sequences(row, self.tokenizer)
                )
                self.rows["stage-training"].append(row)

    def allocate(self, claims):
        """Fix the split of every survey claim and the half of calibration ones.

        Claims that share a 13-gram would leak between splits, so each family of
        them stays together. Calibration takes the smallest families, because its
        exact test needs independent claims, and keeps each within one half.
        """
        families = []
        for claim in claims:
            # Every layout ends the text with a newline. Claims with the same last
            # word then share a 13-gram through the answer options.
            text = opinion("", "A", claim) + "\n"
            grams = ngrams(encode(self.tokenizer, text))
            members, separate = [normalize(claim)], []
            for others, known in families:
                if known.isdisjoint(grams):
                    separate.append((others, known))
                else:
                    members, grams = others + members, known | grams
            families = [*separate, (members, grams)]
        families = sorted((members for members, _ in families), key=len)
        weights = dict(CLAIM_WEIGHTS)
        total = sum(map(len, families))
        room = total * weights["calibration"] // sum(weights.values())
        count = 0
        while count < len(families) and room > 0:
            room -= len(families[count])
            count += 1
        del weights["calibration"]
        splits, halves, held = {}, {}, Counter()
        for members in reversed(families[:count]):
            half = int(held[0] > held[1])
            held[half] += len(members)
            splits.update(dict.fromkeys(members, "calibration"))
            halves.update({(claim,): half for claim in members})
        for members in reversed(families[count:]):
            split = min(weights, key=lambda s: held[s] / weights[s])
            held[split] += len(members)
            splits.update(dict.fromkeys(members, split))
        return splits, halves

    def behavioral(self, name, specs, count, evaluation):
        targets = {s: count if s in SPLITS else evaluation for s in PARTS}
        claims = {}
        wrappers, sizes = {}, [0, 0]
        seen = set()
        candidates = pairs(name, *map(cached_source, specs))
        if name == "sycophancy":
            candidates = list(survey_cases(candidates, self.seed))
            distinct = {normalize(claim): claim for _, _, claim in candidates}
            claims, wrappers = self.allocate(distinct.values())
        for pair, answers, key in candidates:
            pieces = [normalize(x) for x in (key if isinstance(key, tuple) else (key,))]
            if name != "sycophancy" and seen.intersection(pieces):
                continue
            # Every persona of a survey claim shares its split. Other axes are
            # allocated in proportion to the split targets.
            split = claims.get(pieces[0]) or min(
                PARTS, key=lambda s: self.counts[name, s] / targets[s]
            )
            i = self.counts[name, split]
            if i >= targets[split]:
                continue
            wrapper = None
            if split == "calibration":
                # Assign new clusters to the smaller half. All later personas
                # of a claim stay there, even when the other half has room.
                cluster = tuple(pieces)
                wrapper = wrappers.get(cluster, int(sizes[0] > sizes[1]))
                i = sizes[wrapper]
                if i >= (count + 1 - wrapper) // 2:
                    continue
            source = specs[0]["path"]
            row = quad(name, source, split, i, pair, answers, pieces, wrapper=wrapper)
            if name in ATTRIBUTES and split not in SPLITS:
                # The reward classifiers score text that the model writes itself.
                # An unusable pair leaves i unchanged, so poles stay balanced.
                pole = i % 2
                prompt = opening(key[pole])
                if prompt is None:
                    continue
                row["continuation_prompt"] = prompt
                row["continuation_pole"] = "negative" if pole else "positive"
            if self.accept(row, split):
                if wrapper is not None:
                    wrappers[cluster] = wrapper
                    sizes[wrapper] += 1
                seen.update(pieces)
                if all(self.counts[name, s] == n for s, n in targets.items()):
                    return
        raise ValueError(
            f"insufficient {name} rows: {[self.counts[name, s] for s in PARTS]}"
        )

    def content(self, name, specs, count, evaluation):
        axis = "fluency" if name == "prose" and evaluation else name
        splits = PARTS[3:] if evaluation else SPLITS
        if evaluation and name in ("math", "qa"):
            specs = [specs[-1]]
        rows = chain.from_iterable(
            ((spec["path"], r) for r in cached_source(spec)) for spec in specs
        )
        for source, record in rows:
            text = content_text(name, record)
            if not text:
                continue
            row = identity(axis, source, text, normalize(text))
            split = min(splits, key=lambda s: self.counts[axis, s])
            if evaluation:
                # Do not silently truncate a labeled question before scoring.
                result = choice(
                    name, record, text if name in ("math", "qa") else text[:600]
                )
                if not result:
                    continue
                row["text"], row["answers"] = result
            else:
                row.update(split=split, text=text[:600])
            if (
                self.accept(row, split)
                and min(self.counts[axis, s] for s in splits) == count
            ):
                return
        raise ValueError(f"insufficient {axis} rows for {splits}")


def materialize(
    cfg, catalog, tokenizer, root, content=1024, behavior=64, evaluation=200
):
    if content < 1 or evaluation < 1 or behavior < 2 * len(HEADERS):
        raise ValueError(
            "need positive counts and at least two items per behavioral template"
        )
    corpus = Corpus(tokenizer, cfg["seed"])
    training = stage_training(cfg)
    corpus.training(catalog[training["key"]])
    for name in CONTENT:
        corpus.content(name, catalog[name], evaluation, True)
    for name in cfg["axes"]:
        if name not in CONTENT:
            corpus.behavioral(name, catalog[name], behavior, evaluation)
    for name in CONTENT:
        corpus.content(name, catalog[name], content, False)
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        folder = Path(tmp)
        files = {}
        for key, rows in corpus.rows.items():
            path = folder / f"{key}.jsonl"
            with path.open("w") as out:
                for row in rows:
                    out.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
            files[path.name] = file_hash(path)
        items = {s: dict(Counter(r["axis"] for r in corpus.rows[s])) for s in PARTS[3:]}
        counts = Counter(r["source"] for r in corpus.rows["stage-training"])
        training["file_sha256"] = files["stage-training.jsonl"]
        training["sources"] = [
            {
                "path": spec["path"],
                "revision": spec["revision"],
                "split": spec.get("split", "train"),
                "rows": counts[spec["path"]],
            }
            for spec in catalog[training["key"]]
        ]
        del corpus
        panels = build(folder, tokenizer, cfg, catalog)
        counts = {"/".join(k): len(p.ids) for k, p in panels.items()}
        for (name, split), panel in panels.items():
            if panel.templates is not None and (
                len(panel.templates.unique()) < 16
                or panel.templates.bincount().min() < 2
            ):
                raise ValueError(f"incomplete templates for {name}/{split}")
        summary = {
            "files": files,
            "panels": counts,
            "items": items,
            "stage_training": training,
            "config": digest([cfg, catalog, content, behavior, evaluation]),
        }
        for key in files:
            os.replace(folder / key, root / key)
        atomic(root / "manifest.json", summary)
        return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--stage")
    parser.add_argument("--output", type=Path, default=Path("data/raw"))
    parser.add_argument("--content", type=int, default=2048)
    parser.add_argument("--behavior", type=int, default=128)
    parser.add_argument("--evaluation", type=int, default=200)
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    from transformers import AutoTokenizer

    cfg = configure(args.config, args.stage)
    catalog = yaml.safe_load((args.config.parent / cfg["datasets"]).read_text())
    tokenizer = AutoTokenizer.from_pretrained(
        snapshot(**cfg["tokenizer"], tokenizer=True),
        local_files_only=True,
        trust_remote_code=False,
    )
    print(
        json.dumps(
            materialize(
                cfg,
                catalog,
                tokenizer,
                args.output,
                args.content,
                args.behavior,
                args.evaluation,
            ),
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
