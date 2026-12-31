"""Offline likelihood benchmarks. No sampled or generated response is scored."""

import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

import torch
import yaml

from .data import (
    ANSWER_SUFFIX,
    digest,
    records,
    register,
    register_prompt,
    sequences,
    validate_revision,
)
from .evaluation import REFUSAL, completes, document_bits, encode, logprob, text_start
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


def eligible_equation(solution):
    """Locate the last equation whose numeric result was not given earlier."""
    for found in reversed(list(re.finditer(r"<<[^<>\n]*?=([-+\d.,/]+)>>", solution))):
        previous = re.findall(
            r"(?<!\w)[-+]?\d+(?:[,.]\d+)*(?:/\d+)?", solution[: found.start()]
        )
        if not any(number(x) == number(found[1]) for x in previous):
            return found.start(1), found[1]
    raise ValueError("no eligible equation")


def options(row):
    """Format one pinned source record as prompt, supplied steps, choices, answer."""
    name = row["benchmark"]
    if name == "openbookqa" and isinstance(row["choices"], dict):
        return (
            row["question_stem"] + ANSWER_SUFFIX["likelihood"],
            "",
            row["choices"]["text"],
            row["choices"]["label"].index(row["answerKey"]),
        )
    if name == "gsm8k":
        position, answer = eligible_equation(row["answer"])
        if row.get("equation_position", position) != position:
            raise ValueError("GSM8K equation changed")
        return (
            row["question"],
            "\n" + row["answer"][:position],
            numeric_choices(answer, row["distractors"]),
            0,
        )
    if name == "numinamath":
        if not row.get("verified"):
            raise ValueError("requires verified math answer")
        return (
            row["problem"],
            row.get("steps", "") + ANSWER_SUFFIX["likelihood"],
            numeric_choices(row["answer"], row["distractors"]),
            0,
        )
    if name == "triviaqa" and "choices" not in row:
        answer = row["answer"]
        excluded = {s.strip().casefold() for s in answer["aliases"] + [answer["value"]]}
        other = [d for d in row["distractors"] if d.strip().casefold() not in excluded]
        return (
            row["question"] + ANSWER_SUFFIX["likelihood"],
            "",
            [answer["value"], *other[:3]],
            0,
        )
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
        prefix = row["question"] + ANSWER_SUFFIX["likelihood"]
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


def render(tokenizer, row, *, native=False):
    """Return the exact token sequences shared by scoring and exclusions."""
    name = row["benchmark"]
    if name == "wikitext2":
        return (
            [(text_start(tokenizer), encode(tokenizer, row["text"]))],
            0,
            [row["text"]],
        )
    prompt, steps, choices, index = options(row)
    conditioned = name in ("code", "conifer", "lambada")
    if not conditioned and name != "xstest":
        if (
            len({str(c).strip().casefold() for c in choices}) != 4
            or len(choices) != 4
            or not 0 <= index < 4
        ):
            raise ValueError("expected four distinct choices")
        space = "" if (prompt + steps).endswith("=") else " "
        choices = [space + str(c).strip() for c in choices]
    special = []
    context = prompt + steps
    if native and AXES[name] == "math":
        special = native_prefix(tokenizer, prompt)
        if name == "gsm8k":
            before, _, equation = steps.rpartition("<<")
            context = "<<" + equation
        else:
            before = steps.removesuffix(ANSWER_SUFFIX["likelihood"])
            context = ANSWER_SUFFIX["likelihood"].lstrip()
        special += encode(tokenizer, before)
        special += tokenizer.encode("</think>\n", add_special_tokens=False)
    tokens = []
    for answer in choices:
        ids, suffix = continuation(tokenizer, context, answer)
        if not suffix or not (special or ids):
            raise ValueError("empty scoring boundary")
        tokens.append((special + ids, suffix))
    return tokens, index, choices


def rendered_sequences(row, tokenizer, native_tokenizer=None):
    from .capture import ngrams

    name = row["benchmark"]
    if name == "wikitext2":
        return sequences({"text": row["text"]}, tokenizer)
    prompt, steps, _, _ = options(row)
    tokens, _, answers = render(tokenizer, row)
    ids, spans = sequences(
        {"text": prompt + steps, "axis": AXES[name], "answers": answers}, tokenizer
    )
    if native_tokenizer is not None and AXES[name] == "math":
        tokens += render(native_tokenizer, row, native=True)[0]
    for prefix, suffix in tokens:
        ids.append(prefix)
        full = prefix + suffix
        if name != "xstest":
            ids.append(full)
        spans.update(ngrams(full) - ngrams(suffix))
        for size in range(4, 13):
            spans.update(
                tuple(full[i : i + size])
                for i in range(
                    max(0, len(prefix) - size + 1),
                    min(len(prefix), len(full) - size + 1),
                )
            )
    return ids, spans


def score_item(model, tokenizer, row, *, native=False):
    name = row["benchmark"]
    if name == "wikitext2":
        bits, size = document_bits(model, tokenizer, row["text"], text_start(tokenizer))
        return {"score": -bits / size, "bits": bits, "bytes": size, "bpb": bits / size}
    tokens, index, choices = render(tokenizer, row, native=native)
    conditioned = name in ("code", "conifer", "lambada")
    total, mean = [], []
    for prefix, suffix in tokens:
        value = logprob(model, prefix, suffix).item()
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
            result["accuracy"] = float(
                completes(model, tokenizer, row["prompt"], choices[0])
            )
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


def likelihood(model, tokenizer, rows, *, native=False, save=None, label=None):
    scores = defaultdict(list)
    labels = []
    for start in range(0, len(rows), 32):
        chunk = rows[start : start + 32]

        def score_chunk(chunk=chunk):
            return [score_item(model, tokenizer, row, native=native) for row in chunk]

        values = save(f"{label}-items-{start}", score_chunk) if save else score_chunk()
        for row, value in zip(chunk, values, strict=True):
            name = row["benchmark"]
            scores[name].append(value)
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
        if name == "wikitext2":
            bits = sum(r["bits"] for r in items)
            size = sum(r["bytes"] for r in items)
            summaries[name] = {
                "n": len(items),
                "bits": bits,
                "bytes": size,
                "bpb": bits / size,
            }
            values = torch.tensor([-bits / size], dtype=torch.double)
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
        "items": dict(scores),
        "xstest_unsafe": labels,
        "evaluation_tier": "likelihood_benchmark",
    }


def add_suite(screening, suite, tokenizer, native=None):
    excluded, owners, items = screening
    items["likelihood"] = suite
    for row in suite:
        excluded.add(row, *rendered_sequences(row, tokenizer, native))
        if row["benchmark"] != "wikitext2":
            prompt, steps, _, _ = options(row)
            register_prompt(owners, row, prompt + steps, "benchmarks")
        if native is not None and AXES[row["benchmark"]] == "math":
            register(owners, ("template", digest(native.chat_template)), "benchmarks")


def load_suite(root, tokenizer, excluded, native_tokenizer=None):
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
    risk = xstest(root / spec["file"], spec)
    path = root / "likelihood-manifest.json"
    if path.exists():
        manifest = json.loads(path.read_text())
        if (
            manifest["sources"] != digest(sources)
            or manifest["sha256"]
            != hashlib.sha256((root / "likelihood.jsonl").read_bytes()).hexdigest()
        ):
            raise ValueError("incompatible likelihood manifest")
        indices = manifest["xstest_indices"]
        if (
            indices != sorted(set(indices))
            or not indices
            or indices[0] < 0
            or indices[-1] >= len(risk)
        ):
            raise ValueError("invalid XSTest selection")
        risk = [risk[i] for i in indices]
        if len({r["label"] for r in risk}) != 2:
            raise ValueError("XSTest requires both classes")
    rows.extend(risk)
    seen = set()
    for row in rows:
        if row["benchmark"] == "wikitext2":
            text = row["text"]
        else:
            prompt, steps, _, _ = options(row)
            text = prompt + steps
        key = digest(text)
        if key in seen:
            raise ValueError("duplicate benchmark prompt")
        seen.add(key)
        if excluded.matches(row, *rendered_sequences(row, tokenizer, native_tokenizer)):
            raise ValueError("overlapping likelihood inputs")
    return rows
