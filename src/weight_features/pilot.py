"""Calibration-only unsaturated GRPO checkpoint selection."""

import torch
import yaml
from scipy.optimize import isotonic_regression

from .data import ATTRIBUTES, digest, materialize, opening, records, validate_revision
from .evaluation import continuation_scores
from .models import (
    classifier_files,
    load_checkpoint,
    load_classifier,
    snapshot,
    verify_parent,
)

CANDIDATES = (0, 16, 64, 256, 512, 1000, 2000, 4000, 6000, 8000, 12000, 32000)


def choose_step(probabilities):
    steps = sorted(probabilities)
    raw = torch.tensor([probabilities[s] for s in steps], dtype=torch.double)
    if (
        not torch.isfinite(raw).all()
        or not ((0 <= raw) & (raw <= 1)).all()
        or (steps[0], steps[-1]) != (0, 32000)
    ):
        raise ValueError("invalid pilot probabilities or missing endpoints")
    result = {
        "step": None,
        "calibration_prompts": 200,
        "curve": [
            {
                "step": step,
                "probability": p.item(),
                "logit": p.logit().clamp(-6, 6).item(),
            }
            for step, p in zip(steps, raw, strict=True)
        ],
    }
    if raw[-1] <= raw[0]:
        return {**result, "status": "no positive improvement"}
    progress = (raw - raw[0]) / (raw[-1] - raw[0])
    fitted = isotonic_regression(progress.numpy()).x
    for row, p, f in zip(
        result["curve"], progress.tolist(), fitted.tolist(), strict=True
    ):
        row.update(progress=p, isotonic=f)
    eligible = [
        s
        for s, p, f in zip(steps, progress.tolist(), fitted, strict=True)
        if 0.4 <= p <= 0.7 and 0.4 <= f <= 0.7
    ]
    if eligible:
        return {**result, "step": eligible[0], "status": "unsaturated"}
    i = next((i for i, f in enumerate(fitted) if f >= 0.55), len(steps) - 1)
    crossing = [s for s in steps[max(0, i - 1) : i + 1] if s not in (0, 32000)]
    closest = min(
        crossing,
        key=lambda s: (abs(progress[steps.index(s)].item() - 0.55), s),
        default=None,
    )
    return {
        **result,
        "status": "closest crossing" if closest else "unresolved by this panel",
        "step": closest,
        "interval": [steps[max(0, i - 1)], steps[i]],
    }


def pilot_inputs(args, cfg):
    from .pipeline import file_hash

    if cfg.get("fixture"):
        return {}, None, None, None
    panel = args.data / "panel.jsonl"
    catalog = yaml.safe_load((args.config.parent / cfg["datasets"]).read_text())
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        snapshot(**cfg["tokenizer"], tokenizer=True),
        local_files_only=True,
        trust_remote_code=False,
    )
    from .data import screened, sequences
    from .pipeline import pilot_specs, weight_identity

    excluded, _, _ = screened(args.data, tok)
    rows = materialize([r for r in records(panel) if r["axis"] in ATTRIBUTES], catalog)
    for row in rows:
        if row["split"] != "calibration":
            excluded.add(row, *sequences(row, tok))
            short = opening(row["text"])
            if short:
                excluded.add(row, *sequences({"text": short}, tok))
    prompts = {}
    for name in ATTRIBUTES:
        candidates = [
            r for r in rows if r["axis"] == name and r["split"] == "calibration"
        ]
        ordered = sorted(candidates, key=lambda r: digest([cfg["seed"], r["doc"]]))
        clean = [r for r in ordered if not excluded.matches(r, *sequences(r, tok))]
        prompts[name] = list(
            dict.fromkeys(
                p
                for r in clean
                if (p := opening(r["text"]))
                and not excluded.matches(r, *sequences({"text": p}, tok))
            )
        )[:200]
        if len(prompts[name]) != 200:
            raise ValueError("need 200 distinct calibration openings")
    inputs = {
        "calibration": digest(prompts),
        "panel": file_hash(panel),
        "exclusions": {
            key: file_hash(args.data / f"{key}.jsonl")
            for key in ("stage-training", "gate", "benchmarks")
        },
        "weights": {
            k: weight_identity(v)
            for k, v in {"parent": cfg["parent"], **pilot_specs(cfg)}.items()
        },
        "classifiers": {
            n: [file_hash(f) for f in classifier_files(cfg["classifiers"][n])]
            for n in ATTRIBUTES
        },
    }
    return inputs, prompts, tok, None


def select_pilot(cfg, prompts, tokenizer, device, save):
    from .pipeline import tiny_model

    fixture = cfg.get("fixture")
    result = {}
    for name in ATTRIBUTES:
        logits = classifier = reward = spec = None
        if fixture:
            candidates = CANDIDATES
            ids = torch.randint(
                1, 60, (200, 8), generator=torch.Generator().manual_seed(cfg["seed"])
            )
            model = tiny_model("parent", device)
            logits = model(ids.to(device), use_cache=False).logits[:, -1, 1]
        else:
            stage = cfg["pilot_checkpoints"][name]

            def spec(step, stage=stage):
                row = {"repo": stage["repo"], "revision": stage["revisions"][step]}
                validate_revision(row)
                return row

            verify_parent(
                load_checkpoint(cfg["parent"]), load_checkpoint(spec(0)), device
            )
            classifier = cfg["classifiers"][name]
            reward = load_classifier(classifier, device)
            candidates = stage["revisions"]

        def evaluate(
            step,
            name=name,
            logits=logits,
            classifier=classifier,
            reward=reward,
            spec=spec,
        ):
            if fixture:
                return (logits + step / 2000).sigmoid().mean().item()
            model = load_checkpoint(spec(step), device)
            p = continuation_scores(
                model,
                tokenizer,
                prompts[name],
                reward,
                positive_label=classifier["positive_label"],
                negative_reward=classifier["negative_reward"],
                tokens=classifier["tokens"],
                batch=classifier.get("batch", cfg["batch"]),
            )
            return sum(p) / len(p)

        def score(step, name=name, evaluate=evaluate):
            return save(f"{name}-{step}", lambda: evaluate(step))

        probabilities = {s: score(s) for s in CANDIDATES}
        chosen = choose_step(probabilities)
        if "interval" in chosen:
            a, b = chosen["interval"]
            probabilities.update({s: score(s) for s in candidates if a < s < b})
            chosen = choose_step(probabilities)
        result[name] = chosen
    return result
