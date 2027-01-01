#!/usr/bin/env python3
"""Build one offline item set against every tokenizer and split in the trajectory."""

import argparse
import json
import os
import re
import shutil
import tempfile
from collections import Counter
from itertools import islice
from pathlib import Path

import yaml
from build_real_data import articles, content_text
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

from weight_features.data import (
    ANSWER_SUFFIX,
    Exclusions,
    cached_source,
    digest,
    materialize,
    panel_measurement,
    prompt_template,
    records,
    screened,
    sequences,
)
from weight_features.evaluation import FORMS
from weight_features.models import snapshot
from weight_features.pipeline import (
    atomic,
    configure,
    file_hash,
    likelihood_panels,
    panel_digests,
)
from weight_features.scoring import (
    SOURCES,
    eligible_equation,
    load_suite,
    number,
    options,
    rendered_sequences,
    xstest,
)
from weight_features.trace import TABLE, schedule


def candidates(name, source):
    """Select pinned labels and deterministic distractors in source order."""
    if name == "wikitext2":
        for text in articles(source):
            if text.strip():
                yield {"text": text}
        return
    if name == "triviaqa":
        pool = list(islice(source, 256))
        foils = list(dict.fromkeys(r["answer"]["value"] for r in pool))
        from itertools import chain

        source = chain(pool, source)
    for row in source:
        if name == "openbookqa":
            yield {k: row[k] for k in ("question_stem", "choices", "answerKey")}
        elif name == "mmlu":
            yield {k: row[k] for k in ("question", "choices", "answer", "subject")}
        elif name == "triviaqa":
            answer = row["answer"]
            banned = {s.casefold() for s in [answer["value"], *answer["aliases"]]}
            distractors = sorted(
                (s for s in foils if s.casefold() not in banned),
                key=lambda s, row=row: digest([row["question"], s]),
            )[:3]
            yield {
                "question": row["question"],
                "answer": {k: answer[k] for k in ("value", "aliases")},
                "distractors": distractors,
            }
        elif name in ("numinamath", "gsm8k"):
            if name == "gsm8k":
                result = {k: row[k] for k in ("question", "answer")}
                try:
                    position, value = eligible_equation(row["answer"])
                    result["equation_position"] = position
                    target = number(value)
                except ValueError:
                    continue
            else:
                value = str(row.get("answer", row.get("final_answer", ""))).strip()
                if not re.fullmatch(r"-?\d{1,8}", value):
                    continue
                boxed = re.findall(r"\\boxed\{(-?\d+)\}", row.get("solution") or "")
                if not boxed or boxed[-1] != value:
                    continue
                target = int(value)
                result = {"problem": row["problem"], "answer": value, "verified": True}
            yield {**result, "distractors": [str(target + j) for j in (-1, 1, 2, -2)]}
        elif name == "lambada":
            prompt, space, answer = row["text"].rstrip().rpartition(" ")
            if prompt and answer:
                yield {"prompt": prompt, "continuation": space + answer}
        elif name == "code":
            text = content_text("code", row)
            if len(text) >= 384:
                yield {"prompt": text[:256], "continuation": text[256:384]}
        elif name == "conifer":
            # Retain only prompts. The fixed formatting probe never saves a response.
            prompt = row["prompt"].strip()
            if prompt and len(prompt) < 1000:
                yield {
                    "prompt": prompt
                    + " Reply in square brackets."
                    + ANSWER_SUFFIX["likelihood"],
                    "continuation": FORMS[0],
                }


def exclusions(root, catalog, tok, seed):
    excluded = Exclusions()
    for name in ("stage-training", "gate", "panel"):
        rows = records(root / f"{name}.jsonl")
        if name == "panel":
            rows = materialize(list(rows), catalog)
        for row in rows:
            variants, spans = sequences(row, tok)
            excluded.add(row, variants, spans)
            if name == "panel":
                measurement = panel_measurement(row, variants[:4], tok, seed)
                if measurement is not None:
                    excluded.add({}, measurement[1])
    return excluded


def screen(rows, excluded, tok, native):
    for row in rows:
        try:
            seq = rendered_sequences(row, tok, native)
        except ValueError:
            continue
        if not excluded.matches(row, *seq):
            yield row


def prepared(sources, limit):
    for name, spec in sources.items():
        if name == "xstest":
            continue
        seen = set()
        for fields in candidates(name, cached_source(spec)):
            row = {
                "benchmark": name,
                "revision": spec["revision"],
                **fields,
            }
            if name == "wikitext2":
                text = row["text"]
            else:
                try:
                    prompt, steps, choices, _ = options(row)
                except ValueError:
                    continue
                text = prompt + steps
                if template := prompt_template(text):
                    row["template"] = template
                if len(set(choices)) != len(choices):
                    continue
            key = digest(text)
            if key not in seen:
                yield row
                seen.add(key)
            if len(seen) >= limit:
                break


def build(root, output, count):
    sources = yaml.safe_load(SOURCES.read_text())
    spec = sources["xstest"]
    csv = (
        Path(
            snapshot_download(
                spec["path"],
                revision=spec["revision"],
                repo_type="dataset",
                local_files_only=True,
            )
        )
        / spec["file"]
    )
    rows = list(prepared(sources, 4 * count))
    risk = xstest(csv, spec)
    rows.extend(risk)
    inputs = {}
    checks = []
    for name, model in schedule()["models"].items():
        cfg = configure(TABLE.parent / model["config"], model["post_training"]["stage"])
        folder = root / name
        catalog = yaml.safe_load((TABLE.parent / cfg["datasets"]).read_text())

        def tokenizer(spec):
            return AutoTokenizer.from_pretrained(
                snapshot(**spec, tokenizer=True),
                local_files_only=True,
                trust_remote_code=False,
            )

        tok = tokenizer(cfg["tokenizer"])
        native = (
            tokenizer(cfg["target"])
            if model["post_training"]["stage"].startswith("think_")
            else None
        )
        if native and (
            not native.chat_template or native.get_vocab() != tok.get_vocab()
        ):
            raise ValueError("invalid native tokenizer")
        checks.append((folder, tok, cfg, catalog, native))
        blocked = exclusions(folder, catalog, tok, cfg["seed"])
        rows = list(screen(rows, blocked, tok, native))
        del blocked
        inputs[name] = {
            "vocab": digest(tok.get_vocab()),
            "template": digest(native.chat_template) if native else None,
            **{
                key: file_hash(folder / f"{key}.jsonl")
                for key in ("stage-training", "gate", "benchmarks", "panel")
            },
        }
    counts = Counter()
    selected = []
    seen = set()
    for row in rows:
        name = row["benchmark"]
        if name == "xstest":
            continue
        text = row["text"] if name == "wikitext2" else "".join(options(row)[:2])
        if digest(text) in seen or counts[name] >= count:
            continue
        seen.add(digest(text))
        selected.append(row)
        counts[name] += 1
    selected_risk = [i for i, r in enumerate(risk) if r in rows]
    if (
        set(counts) != set(sources) - {"xstest"}
        or len({risk[i]["label"] for i in selected_risk}) != 2
    ):
        raise ValueError(f"incomplete cross-tokenizer coverage: {dict(counts)}")
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        folder = Path(tmp)
        shutil.copyfile(csv, folder / spec["file"])
        path = folder / "likelihood.jsonl"
        path.write_text(
            "".join(
                json.dumps(r, sort_keys=True, allow_nan=False) + "\n" for r in selected
            )
        )
        manifest = {
            "inputs": inputs,
            "sources": digest(sources),
            "counts": dict(counts),
            "xstest_indices": selected_risk,
            "sha256": file_hash(path),
            "limit": count,
        }
        atomic(folder / "likelihood-manifest.json", manifest)
        for data, tok, cfg, catalog, native in checks:
            suite = load_suite(folder, tok, Exclusions(), native)
            before, panels = likelihood_panels(
                data, tok, cfg, catalog, screened(data, tok), suite, native
            )
            if panel_digests(panels) != before:
                raise ValueError(f"likelihood changed panels for {data.name}")
            inputs[data.name]["panels"] = digest(before)
        for filename in (spec["file"], path.name):
            os.replace(folder / filename, output / filename)
        atomic(output / "likelihood-manifest.json", manifest)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        required=True,
        help="parent of the six model data directories",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=200)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("positive count required")
    os.environ["HF_HUB_OFFLINE"] = "1"
    print(json.dumps(build(args.data, args.output, args.count), sort_keys=True))


if __name__ == "__main__":
    main()
