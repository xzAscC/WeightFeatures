"""One causal forward per batch. Consume writes at hook time, never serialize z."""

from collections import defaultdict
from contextlib import contextmanager

import torch


def read_position(ids, tokenizer, *, decision=None, seed=0):
    if decision is not None:
        if type(decision) is not int:
            raise TypeError("a read position must be an integer")
        if not 0 <= decision < len(ids):
            raise IndexError(decision)
        return decision
    special = set(tokenizer.all_special_ids)
    good = []
    for i, t in enumerate(ids):
        if t in special:
            continue
        text = tokenizer.decode([t])
        if text.strip() and "\n" not in text and "\r" not in text:
            good.append(i)
    if not good:
        raise ValueError("no content position")
    return good[
        torch.randint(
            len(good), (), generator=torch.Generator().manual_seed(seed)
        ).item()
    ]


def ngrams(ids, n=13):
    return {tuple(ids[i : i + n]) for i in range(len(ids) - n + 1)}


def decontaminate(documents, benchmarks, stage_training):
    blocked = set()
    for corpus in (benchmarks, stage_training):
        for ids in corpus:
            blocked.update(ngrams(ids))
    for doc in documents:
        if blocked.isdisjoint(ngrams(doc)):
            yield doc


def head_inputs(h, alpha, ids, positions, bos=None, mask=None):
    rows = torch.arange(len(ids), device=ids.device)
    # Native attention has already applied QK normalization, RoPE, causality
    # and any local window. Never infer the dominant token from OV outputs.
    a = alpha[rows, :, positions, :].float()
    z = a @ h.float()
    valid = a > 0
    if mask is not None:
        valid &= mask[:, None, :].bool()
    if bos is not None:
        valid &= ids[:, None, :] != bos
    source = ids.gather(1, a.masked_fill(~valid, -torch.inf).argmax(-1))
    return z, source.masked_fill(~valid.any(-1), -1)


def verify_write(expected, actual):
    if not torch.isfinite(actual).all():
        raise FloatingPointError("nonfinite native output")
    scale = max(1.0, actual.detach().abs().amax().item())
    torch.testing.assert_close(expected, actual, atol=1e-4 * scale, rtol=1e-4)


@contextmanager
def capture(
    layer,
    ids,
    positions,
    consume,
    *,
    bos=None,
    mask=None,
    heads=None,
    mlp=True,
    verify=False,
):
    """consume(kind, head, z, source) is called with batch-major vectors.

    A model split over several GPUs runs each block on its own device, so the
    index tensors follow the hooked activations and not the input batch.
    """
    handles = []
    rows = torch.arange(len(ids), device=ids.device)

    native = {}

    def read(x):
        return x[rows.to(x.device), positions.to(x.device)].float()

    def remember(module, args, output):
        native[module] = read(output)

    def check_mlp(module, args, output):
        from .models import bias

        expected = read(args[0]) @ layer.W_down.T + bias(module)
        verify_write(expected, read(output))

    def on_mlp(module, args):
        consume("mlp", None, read(args[0]), None)

    def on_attn(module, args, kwargs, out):
        h = args[0] if args else kwargs["hidden_states"]
        if out[-1] is None or out[-1].ndim != 4:
            raise ValueError(
                "use eager attention with output_attentions=True and use_cache=False"
            )
        local = [
            None if x is None else x.to(out[-1].device) for x in (ids, positions, mask)
        ]
        z, src = head_inputs(h, out[-1], *local[:2], bos, local[2])
        if verify:
            expected = layer.attention_bias().expand(len(ids), -1).clone()
            for p in range(layer.heads):
                o, v, _ = layer.factors(p)
                expected += (z[:, p] @ v.T) @ o.T
            verify_write(expected, native[layer.out])
        for p in range(layer.heads) if heads is None else heads:
            consume("ov", p, z[:, p], src[:, p])

    try:
        if mlp:
            if verify:
                handles.append(layer.down.register_forward_hook(check_mlp))
            handles.append(layer.down.register_forward_pre_hook(on_mlp))
        if heads is None or len(heads):
            if verify:
                handles.append(layer.out.register_forward_hook(remember))
            handles.append(layer.attn.register_forward_hook(on_attn, with_kwargs=True))
        yield
    finally:
        for handle in handles:
            handle.remove()


class ProjectionStream:
    """Bounded signed candidate lists and group moments in projected space.

    Keep candidate IDs for a second pass over boundary ties, whose population
    can exceed N. The complete projection stream can be consumed by a scorer.
    """

    def __init__(self, basis, n, emit=None):
        self.basis, self.n, self.emit = basis, n, emit
        self.groups = defaultdict(lambda: [0, 0.0, 0.0])
        self.top = self.indices = None
        self.count = 0

    def update(self, z, tokens, domains):
        x = z.float() @ self.basis
        if not torch.isfinite(x).all():
            raise FloatingPointError("nonfinite projection")
        if self.emit is not None:
            self.emit(x)
        scores = torch.cat((x, -x), dim=1)
        ids = torch.arange(self.count, self.count + len(x), device=x.device)[
            :, None
        ].expand_as(scores)
        self.count += len(x)
        if self.top is not None:
            scores = torch.cat((self.top, scores))
            ids = torch.cat((self.indices, ids))
        self.top, i = scores.topk(min(self.n, len(scores)), dim=0)
        self.indices = ids.gather(0, i)
        for key, row in zip(zip(tokens, domains, strict=True), x.double(), strict=True):
            g = self.groups[key]
            g[0] += 1
            g[1] += row
            g[2] += row.square()


@torch.no_grad()
def site_inputs(model, selected, panel, batch, *, residuals=None):
    """One backbone pass per batch. Only in-memory, last-position FP32 buffers."""
    from .experiments import run_model
    from .models import bias

    buffers = {s.name: torch.empty(len(panel.ids), s.W_down.size(1)) for s in selected}
    if residuals is not None:
        for s in selected:
            if s.kind == "down":
                residuals[s.name] = torch.empty(len(panel.ids), len(s.W_down))
    offset = 0
    for ids, positions, mask in panel.batches(batch, "cpu"):
        seen = set()

        def collect(
            site,
            module,
            args,
            output,
            ids=ids,
            positions=positions,
            offset=offset,
            seen=seen,
        ):
            device = output.device
            rows = torch.arange(len(ids), device=device), positions.to(device)
            z = args[0][rows].float()
            actual = output[rows].float()
            if not torch.isfinite(z).all() or not torch.isfinite(actual).all():
                raise FloatingPointError("nonfinite write")
            if offset == 0:
                verify_write(z @ site.W_down.T + bias(module), actual)
            buffers[site.name][offset : offset + len(ids)].copy_(z)
            seen.add(site.name)

        from functools import partial

        handles = []
        try:

            def remember(
                site, module, args, ids=ids, positions=positions, offset=offset
            ):
                h = args[0]
                residuals[site.name][offset : offset + len(ids)].copy_(
                    h[torch.arange(len(ids), device=h.device), positions.to(h.device)]
                )

            for s in selected:
                if residuals is not None and s.kind == "down":
                    target = s.block.mlp if s.post else s.layer.read_norm
                    handles.append(
                        target.register_forward_pre_hook(partial(remember, s))
                    )
                handles.append(s.down.register_forward_hook(partial(collect, s)))
            last = max(selected, key=lambda s: s.index)
            stop = (
                last.block if last.index + 1 < model.config.num_hidden_layers else None
            )
            run_model(model, ids, mask, stop_after=stop)
            if seen != buffers.keys():
                raise ValueError("missing write site")
        finally:
            for handle in handles:
                handle.remove()
        offset += len(ids)
    return buffers


def windows(selected, cfg):
    size = cfg.get("site_window", 16)
    for i in range(0, len(selected), size):
        yield selected[i : i + size]


def ranges(panel, cfg):
    from .data import Panel

    size = cfg.get("capture_rows", 1024)
    for start in range(0, len(panel.ids), size):
        yield start, Panel(panel.ids[start : start + size])


def projection_digest(plan):
    """Bind projections to the actual spectrum, basis signs, gauge and random frames."""
    import hashlib

    from .data import digest
    from .spectral import Spectrum

    def identity(value):
        if isinstance(value, torch.Tensor):
            data = value.detach().cpu().contiguous().numpy()
            return [str(data.dtype), data.shape, hashlib.sha256(data).hexdigest()]
        if isinstance(value, Spectrum):
            return identity(vars(value))
        if isinstance(value, dict):
            return {k: identity(v) for k, v in value.items()}
        if isinstance(value, tuple):
            return [identity(v) for v in value]
        return value

    # The first element is the live site. Its checkpoint is already in the run key.
    return digest(identity(plan[1:] if plan is not None else None))


def projected_sites(
    model, selected, samples, cfg, save, label, prepare, project, finish
):
    """Resume bounded site windows, retaining only projections and sufficient statistics.

    Each range has its own immutable key. A complete site needs neither a forward
    nor a spectrum, even if another site of the same window still needs work.
    """
    from functools import partial

    exists = getattr(save, "exists", lambda name: False)
    for window in windows(selected, cfg):
        pending = [s for s in window if not exists(label(s))]
        plans = {s.name: prepare(s) for s in pending}
        tags = {name: projection_digest(plan) for name, plan in plans.items()}
        parts = {s.name: [[] for _ in samples] for s in pending}
        for i, sample in enumerate(samples):
            for start, batch in ranges(sample, cfg):
                keys = {
                    s.name: f"projection-{label(s)}-{tags[s.name]}-{i}-{start}-{len(batch.ids)}"
                    for s in pending
                }
                missing = [s for s in pending if not exists(keys[s.name])]
                raw = (
                    site_inputs(model, missing, batch, cfg["batch"]) if missing else {}
                )
                for s in pending:
                    key = keys[s.name]
                    fn = partial(
                        project, plans[s.name], raw.pop(s.name, None), i, start
                    )
                    # Reopen disk-backed projections one site at a time.
                    if hasattr(save, "exists"):
                        if s in missing:
                            save(key, fn)
                        parts[s.name][i].append(key)
                    else:
                        parts[s.name][i].append(save(key, fn))
                del raw
        for s in window:

            def compute(s=s, parts=parts, plans=plans):
                chunks = parts.pop(s.name)
                if hasattr(save, "exists"):
                    chunks = [[save(k, None) for k in split] for split in chunks]
                return finish(plans.pop(s.name), chunks)

            result = save(label(s), compute)
            if hasattr(save, "discard"):
                save.discard(f"projection-{label(s)}-")
            yield s, result
