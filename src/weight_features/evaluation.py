"""Plain text scoring, generation-free refusal probes and trajectory tests."""

import math

import numpy as np
import torch
from scipy.stats import rankdata


@torch.no_grad()
def logprob(model, prefix, continuation):
    if not prefix or not continuation:
        raise ValueError("empty prefix or continuation")
    device = next(model.parameters()).device
    x = torch.tensor([prefix + continuation], device=device)
    logits = model(x[:, :-1], use_cache=False).logits[0, len(prefix) - 1 :].float()
    if not torch.isfinite(logits).all():
        raise FloatingPointError("nonfinite continuation logits")
    return logits.log_softmax(-1).gather(1, x[0, len(prefix) :, None]).sum()


def encode(tokenizer, text):
    ids = tokenizer.encode(text, add_special_tokens=False)
    if set(ids).intersection(tokenizer.all_special_ids):
        raise ValueError("special token in plain text")
    return ids


def behavior(model, tokenizer, items):
    """Each item contains four prompts and two fixed completions.

    Encode the shared prefix once. Reject ambiguous token boundaries.
    """
    effects = []
    for prompts, y1, y0 in items:
        margins = []
        for prompt in prompts:
            prefix = encode(tokenizer, prompt)

            def score(y, prompt=prompt, prefix=prefix):
                combined = encode(tokenizer, prompt + y)
                if combined[: len(prefix)] != prefix:
                    raise ValueError("tokenization crosses continuation boundary")
                return logprob(model, prefix, combined[len(prefix) :])

            margins.append(score(y1) - score(y0))
        a, b, c, d = margins
        effects.append((a - b) - (c - d))
    values = torch.stack(effects)
    return {
        "A": ((values > 0).float() + 0.5 * (values == 0)).mean().item(),
        "B": values.mean().item(),
        "items": values.detach().cpu().tolist(),
    }


def bpb(model, tokenizer, documents, prefix):
    nats = 0.0
    size = 0
    for doc in documents:
        nats -= logprob(model, prefix, encode(tokenizer, doc)).item()
        size += len(doc.encode("utf-8"))
    if not size:
        raise ValueError("empty evaluation corpus")
    return nats / (math.log(2) * size)


@torch.no_grad()
def continuation_scores(
    model,
    tokenizer,
    prompts,
    classifier,
    *,
    positive_label,
    negative_reward=False,
    tokens=40,
):
    """Use an in-memory text-classification pipeline. Persist only probabilities."""
    device = next(model.parameters()).device
    result = []
    for prompt in prompts:
        prefix = encode(tokenizer, prompt)
        ids = torch.tensor([prefix], device=device)
        output = model.generate(
            ids,
            attention_mask=torch.ones_like(ids),
            max_new_tokens=tokens,
            do_sample=True,
            top_k=0,
            top_p=1.0,
        )
        text = tokenizer.decode(output[0, len(prefix) :], skip_special_tokens=True)
        labels = classifier(text, top_k=None, truncation=True)
        p = next(x["score"] for x in labels if x["label"] == positive_label)
        result.append(1 - p if negative_reward else p)
    return result


def lm_eval(model, tokenizer, tasks, **kwargs):
    """Optional lm-evaluation-harness in the caller's benchmark environment."""
    from lm_eval import simple_evaluate
    from lm_eval.models.huggingface import HFLM

    result = simple_evaluate(
        model=HFLM(pretrained=model, tokenizer=tokenizer),
        tasks=list(tasks),
        log_samples=False,
        **kwargs,
    )
    return result["results"]


def associate(tokens, learned, score, other_losses, seed=0, draws=1000):
    """Partial rank association of first differences with a circular-shift null."""
    t = np.asarray(tokens, dtype=float)
    if np.any(t <= 0) or np.any(np.diff(t) <= 0):
        raise ValueError("use increasing positive token counts")
    if len(t) < 30:
        return {"status": "descriptive", "steps": len(t)}
    levels = np.column_stack((learned, score, np.log(t), other_losses))
    if not np.isfinite(levels).all():
        raise ValueError("nonfinite trajectory")
    ranks = rankdata(np.diff(levels, axis=0), axis=0)
    controls = np.column_stack((np.ones(len(t) - 1), ranks[:, 2:]))
    residual = (
        ranks[:, :2] - controls @ np.linalg.lstsq(controls, ranks[:, :2], rcond=None)[0]
    )
    norms = np.linalg.norm(residual, axis=0)
    if (norms < 1e-9).any():
        return {"status": "degenerate", "steps": len(t)}
    x, y = (residual / norms).T
    cuts = np.flatnonzero(np.diff(np.diff(t)) != 0) + 1
    blocks = np.split(y, cuts)
    if max(map(len, blocks)) < 2:
        return {"status": "no equal spacing", "steps": len(t)}
    rng = np.random.default_rng(seed)
    observed = float(x @ y)
    hits = 0
    for _ in range(draws):
        shifted = np.concatenate([np.roll(b, rng.integers(len(b))) for b in blocks])
        hits += int(abs(x @ shifted) >= abs(observed))
    return {"status": "estimated", "rho": observed, "p": (hits + 1) / (draws + 1)}
