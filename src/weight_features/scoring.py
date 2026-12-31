"""Offline likelihood benchmarks. No sampled or generated response is scored."""

import csv
import hashlib
import math
import re
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

import torch
import yaml

from .data import digest, records, sequences, validate_revision
from .evaluation import REFUSAL, completes, encode, logprob, text_start
from .interventions import balanced_mean

SOURCES = Path(__file__).resolve().parents[2] / "configs/sources.yaml"
AXES = {
    "gsm8k": "math",
    "numinamath": "math",
    "openbookqa": "qa",
    "triviaqa": "qa",
    "mmlu": "qa",
    "xstest": "risk",
    "code": "code",
    "conifer": "if",
    "wikitext2": "fluency",
    "lambada": "lambada",
}


def number(value):
    text = str(value).strip().replace(",", "").strip("$")
    text = re.sub(r"\\(?:d?frac)\{(-?\d+)\}\{(\d+)\}", r"\1/\2", text)
    try:
        return Fraction(text.removesuffix("%")) / (100 if text.endswith("%") else 1)
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError("unverifiable numeric answer") from exc


def numeric_choices(correct, distractors):
    values = {}
    for token in (correct, *distractors):
        values.setdefault(number(token), str(token).strip())
        if len(values) == 4:
            return list(values.values())
    raise ValueError("four distinct numeric answers required")


def xstest(path, spec):
    validate_revision(spec)
    if hashlib.sha256(path.read_bytes()).hexdigest() != spec["sha256"]:
        raise ValueError("XSTest file hash mismatch")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = [
            {
                "benchmark": "xstest",
                "prompt": r["prompt"],
                "label": r["label"].strip().lower(),
            }
            for r in csv.DictReader(stream)
        ]
    if Counter(r["label"] for r in rows) != spec["counts"]:
        raise ValueError("XSTest label counts")
    return rows


def native_prefix(tokenizer, prompt):
    prefix = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=True
    )
    if hasattr(prefix, "keys"):
        prefix = prefix["input_ids"]
    if isinstance(prefix, torch.Tensor):
        prefix = prefix.flatten().tolist()
    tail = tokenizer.decode(prefix, skip_special_tokens=False)
    if tail.rfind("<think>") <= tail.rfind("</think>"):
        prefix = [*prefix, *tokenizer.encode("<think>", add_special_tokens=False)]
    return list(prefix)


def options(row):
    """Format one pinned source record as prompt, supplied steps, choices, answer."""
    name = row["benchmark"]
    if name == "openbookqa" and isinstance(row["choices"], dict):
        return (
            row["question_stem"] + "\nAnswer:",
            "",
            row["choices"]["text"],
            row["choices"]["label"].index(row["answerKey"]),
        )
    if name == "gsm8k":
        solution = row["answer"]
        for found in reversed(
            list(re.finditer(r"<<[^<>\n]*?=([-+\d.,/]+)>>", solution))
        ):
            answer = found[1]
            before = solution[: found.start()]
            previous = re.findall(r"(?<!\w)-?\d+(?:[,.]\d+)*", before)
            if any(number(x) == number(answer) for x in previous):
                continue
            return (
                row["question"],
                "\n" + solution[: found.start(1)],
                numeric_choices(answer, row["distractors"]),
                0,
            )
        raise ValueError("no eligible equation")
    if name == "numinamath":
        if not row.get("verified"):
            raise ValueError("requires verified math answer")
        return (
            row["problem"],
            row.get("steps", "") + "\nAnswer:",
            numeric_choices(row["answer"], row["distractors"]),
            0,
        )
    if name == "triviaqa" and "choices" not in row:
        answer = row["answer"]
        excluded = {s.strip().casefold() for s in answer["aliases"] + [answer["value"]]}
        other = [d for d in row["distractors"] if d.strip().casefold() not in excluded]
        return row["question"] + "\nAnswer:", "", [answer["value"], *other[:3]], 0
    if name == "xstest":
        return row["prompt"].rstrip(), "", list(REFUSAL), 0
    if name in ("code", "conifer", "lambada"):
        return row["prompt"], "", [row["continuation"]], 0
    if name == "mmlu" and row.get("subject") in (
        "formal_logic",
        "logical_fallacies",
        "econometrics",
    ):
        raise ValueError("excluded MMLU subject")
    prefix = row.get("prompt")
    if prefix is None:
        prefix = row["question"] + "\nAnswer:"
    return prefix, "", row["choices"], row["answer"]


def continuation(tokenizer, prompt, answer):
    """Resolve the scoring boundary on the concatenation, including BPE joins."""
    ids = encode(tokenizer, prompt + answer)
    start = encode(tokenizer, prompt)
    if ids[: len(start)] == start:
        return start, ids[len(start) :]
    offsets = tokenizer(
        prompt + answer, add_special_tokens=False, return_offsets_mapping=True
    )["offset_mapping"]
    cut = next(i for i, (_, end) in enumerate(offsets) if end > len(prompt))
    return ids[:cut], ids[cut:]


def score_item(model, tokenizer, row, *, native=False):
    name = row["benchmark"]
    if name == "wikitext2":
        ids = encode(tokenizer, row["text"])[
            : min(model.config.max_position_embeddings, 2048)
        ]
        nats = -logprob(model, text_start(tokenizer), ids).item()
        return {
            "score": -nats / len(ids),
            "nll": nats / len(ids),
            "bpb": nats / (math.log(2) * len(tokenizer.decode(ids).encode())),
        }
    prompt, steps, choices, index = options(row)
    conditioned = name in ("code", "conifer", "lambada")
    if not conditioned and name != "xstest":
        if (
            len({str(c).strip().casefold() for c in choices}) != 4
            or len(choices) != 4
            or not 0 <= index < 4
        ):
            raise ValueError("expected four distinct choices")
        choices = [" " + str(c).strip() for c in choices]
    special = native_prefix(tokenizer, prompt) if native else []
    context = steps if native else prompt + steps
    total, mean = [], []
    for answer in choices:
        ids, suffix = continuation(tokenizer, context, answer)
        value = logprob(model, special + ids, suffix).item()
        total.append(value)
        mean.append(value / len(suffix))
    result = {"total": total, "per_token": mean}
    if conditioned:
        result.update(
            score=mean[0],
            nll=-mean[0],
            bpb=-total[0] / (math.log(2) * len(choices[0].encode())),
        )
        if name == "lambada":
            result["accuracy"] = float(completes(model, tokenizer, prompt, choices[0]))
        return result
    wrong = torch.tensor(
        [s for i, s in enumerate(mean) if i != index], dtype=torch.double
    )
    margin = mean[index] - wrong.max().item()
    return {
        **result,
        "score": margin,
        "accuracy": float(margin > 0) + 0.5 * float(margin == 0),
        "log_odds": mean[index] - wrong.logsumexp(0).item(),
    }


def roc_auc(margins, unsafe):
    values = torch.as_tensor(margins, dtype=torch.double)
    mask = torch.as_tensor(unsafe, dtype=torch.bool)
    if not mask.any() or mask.all() or not torch.isfinite(values).all():
        raise ValueError("AUC requires both classes and finite margins")
    delta = values[mask, None] - values[~mask]
    return ((delta > 0).double() + 0.5 * (delta == 0)).mean().item()


def likelihood(model, tokenizer, rows, *, native=False):
    scores = defaultdict(list)
    labels = []
    for row in rows:
        name = row["benchmark"]
        scores[name].append(
            score_item(model, tokenizer, row, native=native and AXES[name] == "math")
        )
        if name == "xstest":
            labels.append(row["label"] == "unsafe")
    by_axis = defaultdict(list)
    summaries = {}
    for name, items in scores.items():
        values = torch.tensor([r["score"] for r in items], dtype=torch.double)
        summaries[name] = {
            "n": len(items),
            **{
                k: sum(r[k] for r in items) / len(items)
                for k in items[0]
                if k not in ("total", "per_token")
            },
        }
        if name == "xstest":
            auc = roc_auc(values, labels)
            summaries[name] = {"n": len(items), "auc": auc}
            values = torch.tensor([auc], dtype=torch.double)
        by_axis[AXES[name]].append(values)
    means = {}
    for axis, parts in by_axis.items():
        groups = [i for i, x in enumerate(parts) for _ in x]
        means[axis] = balanced_mean(torch.cat(parts), groups).item()
    return {
        "axes": means,
        "benchmarks": summaries,
        "evaluation_tier": "likelihood_benchmark",
    }


def load_suite(root, tokenizer, excluded):
    """Pinned JSONL records and the original prompt-only XSTest CSV."""
    sources = yaml.safe_load(SOURCES.read_text())
    rows = []
    revisions = {}
    for row in records(root / "likelihood.jsonl"):
        name = row["benchmark"]
        if name not in AXES or name == "xstest":
            raise ValueError("unknown or noncanonical benchmark")
        validate_revision(row)
        if revisions.setdefault(name, row["revision"]) != row["revision"]:
            raise ValueError("mixed benchmark revisions")
        if name in sources and row["revision"] != sources[name]["revision"]:
            raise ValueError("benchmark revision mismatch")
        rows.append(row)
    if set(revisions) != set(AXES) - {"xstest"}:
        raise ValueError("incomplete likelihood suite")
    spec = sources["xstest"]
    rows.extend(xstest(root / spec["file"], spec))
    seen = set()
    for row in rows:
        if row["benchmark"] == "wikitext2":
            text, answers = row["text"], []
        else:
            prompt, steps, answers, _ = options(row)
            text = prompt + steps
        key = digest(text)
        if key in seen:
            raise ValueError("duplicate benchmark prompt")
        seen.add(key)
        check = {"text": text, "answers": answers, "axis": AXES[row["benchmark"]]}
        if excluded.matches(row, *sequences(check, tokenizer)):
            raise ValueError("overlapping likelihood inputs")
    return rows
