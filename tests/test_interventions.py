import copy
import math
from types import SimpleNamespace

import pytest
import torch
from test_models import tiny

from weight_features.evaluation import associate, behavior, bpb, continuation_scores
from weight_features.interventions import (
    dose_energy,
    edit,
    group_gate,
    joint_bootstrap,
    prefix_mismatch,
    random_write,
    sequential,
    triad,
)
from weight_features.models import layers
from weight_features.spectral import Spectrum, overlap, stiefel, svd
from weight_features.subspaces import Component, fit, remove_shared


def test_two_controls_match_each_prefix():
    rng = torch.Generator().manual_seed(1)
    u = stiefel(32, 12, rng)
    c = Component(u[:, :5], torch.randn(5, 24), 1.0)
    for span in (None, u):
        ctrl = random_write(c, rng, span)
        assert (c.q.T @ ctrl.q).abs().max() < 1e-6
        if span is not None:
            torch.testing.assert_close(u @ (u.T @ ctrl.q), ctrl.q)
        assert prefix_mismatch(c, ctrl, torch.randn(64, 24)) < 5e-6


def gram_error(q):
    q = q.double()
    return (q.T @ q - torch.eye(q.shape[1])).abs().max().item()


def test_controls_survive_solver_orthogonality_defect():
    rng = torch.Generator().manual_seed(3)

    def defective(d, shift):
        # Gram errors reported by the CUDA FP32 solver on an H100.
        noise = 3e-5 * torch.randn(24, 24, generator=rng)
        return stiefel(d, 24, rng) @ (torch.eye(24) * (1 + shift / 2) + noise)

    u, v = defective(64, 2.3e-4), defective(256, -3.0e-4)
    assert 2e-4 < gram_error(u) < 5e-4 and 2e-4 < gram_error(v) < 5e-4
    spec = Spectrum(u, torch.linspace(3, 1, 24), v, 0.0)
    basis = stiefel(24, 24, rng)

    def select(columns):
        values = -torch.ones(24)
        values[columns] = 1.0
        return fit(spec, (basis * values) @ basis.T, torch.zeros(2, 24))

    comp, other = select(slice(0, 6)), select(slice(4, 9))
    coords = basis[:, :6]
    assert comp.q.dtype == comp.read.dtype == torch.float32
    torch.testing.assert_close(
        comp.matrix, (u @ coords) @ (coords.T * spec.s) @ v.T, atol=1e-6, rtol=0
    )
    trimmed = remove_shared(comp, [other])
    assert comp.q.shape == (64, 6) and trimmed.q.shape == (64, 4)
    z = torch.randn(512, 256, generator=rng)
    for c in (comp, trimmed):
        assert gram_error(c.q) < 1e-6
        limit = 1e-6 * max(1.0, (z @ c.matrix.T).norm(dim=-1).max().item())
        for span in (None, u):
            ctrl = random_write(c, rng, span)
            assert (c.q.T @ ctrl.q).abs().max() < 1e-6
            assert prefix_mismatch(c, ctrl, z) <= limit


def test_random_write_rejects_invalid_spans(monkeypatch):
    rng = torch.Generator().manual_seed(4)
    u = stiefel(32, 12, rng)
    c = Component(u[:, :3], torch.randn(3, 8, generator=rng), 1.0)
    with pytest.raises(ValueError, match="outside span"):
        random_write(c, rng, u[:, 3:])
    # Both keep the QR diagonal within 1e-3 of one.
    sheared, skewed = u.clone(), u.clone()
    sheared[:, 1] += u[:, 0]
    skewed[:, 1] = 0.02 * u[:, 0] + math.sqrt(1 - 0.02**2) * u[:, 1]
    for bad in (sheared, skewed):
        r = torch.linalg.qr(bad.double()).R
        assert (r.diagonal().abs() - 1).abs().max() < 1e-3
    overcomplete = torch.cat([torch.eye(32), u], 1)
    nonfinite = u.clone()
    nonfinite[0, 0] = torch.nan
    overflow = torch.full((32, 12), 1e200, dtype=torch.double)
    overflow[::2, ::2] *= -1
    for span in (
        torch.cat([c.q, c.q], 1),
        overflow,
        1.01 * u,
        sheared,
        skewed,
        overcomplete,
        nonfinite,
    ):
        with pytest.raises(ValueError, match="not orthonormal"):
            random_write(c, rng, span)
    with pytest.raises(ValueError, match="nonfinite component"):
        random_write(Component(nonfinite[:, :3], c.read, 1.0), rng, u)
    monkeypatch.setattr(torch, "randn", lambda *a, **kw: c.q.double())
    with pytest.raises(ValueError, match="insufficient orthogonal"):
        random_write(c, rng, u)


def test_random_write_rejects_diffuse_rank_defect_and_wide_spans(monkeypatch):
    d = 1024
    rng = torch.Generator().manual_seed(17)
    span = torch.eye(d) - 1 / d
    # Every Gram entry is within 1e-3, but the constant direction is missing.
    assert gram_error(span) < 1e-3
    q = torch.zeros(d, 1)
    q[:2, 0] = torch.tensor([1.0, -1.0]) / 2**0.5
    c = Component(q, torch.ones(1, 4), 1.0)
    with pytest.raises(ValueError, match="not orthonormal"):
        random_write(c, rng, span)
    random_write(c, rng, torch.eye(d))

    def unexpected(*args, **kwargs):
        pytest.fail("allocated a Gram target for an overcomplete span")

    monkeypatch.setattr(torch, "eye", unexpected)
    with pytest.raises(ValueError, match="not orthonormal"):
        random_write(c, rng, torch.zeros(d, d + 1))


def test_random_write_signs_are_symmetric():
    rng = torch.Generator().manual_seed(6)
    u = stiefel(32, 12, rng)
    c = Component(u[:, :1], torch.randn(1, 8, generator=rng), 1.0)
    for span in (None, u):
        lead = torch.stack([random_write(c, rng, span).q[0, 0] for _ in range(200)])
        # Five binomial standard deviations around one half.
        assert 65 <= (lead > 0).sum() <= 135


class Zero(torch.nn.Module):
    def __init__(self, width):
        super().__init__()
        self.width = width

    def forward(self, x):
        return x.new_zeros(*x.shape[:-1], self.width)


@torch.no_grad()
def test_energy_gate_measures_the_applied_edit_under_cancellation():
    """The FP32 product with the dense matrix misses this match by 2e-5."""
    d, n = 4096, 11008
    v = torch.ones(1, n)
    v[:, n // 2 :] = -1
    c = Component(torch.ones(d, 1) / d**0.5, 7 * v / n**0.5, 0.0)
    ctrl = random_write(c, torch.Generator().manual_seed(1))
    z = torch.ones(256, n)
    z[:, 0] = 2
    layer = SimpleNamespace(down=Zero(d), mlp_post=torch.nn.Identity())
    applied = []
    for comp in (c, ctrl):
        out = comp.apply(z)
        assert out.dtype == torch.float32 and out.shape == (256, d)
        norm = torch.full((256,), 7 / n**0.5, dtype=torch.double)
        torch.testing.assert_close(out.double().norm(dim=-1), norm, atol=1e-8, rtol=0)
        for flag, sign in ((False, -1), (True, 1)):
            for x in (z, z.view(4, 64, n)):
                with edit(layer, comp, 0.5, transplant=flag):
                    edited = layer.down(x)
                assert torch.equal(edited, (sign * 0.5 * out).view(*x.shape[:-1], d))
        applied.append(out.double().norm(dim=-1))
    mismatch = prefix_mismatch(c, ctrl, z)
    assert mismatch == (applied[0] - applied[1]).abs().max().item()
    assert mismatch <= 1e-6 * max(1.0, applied[0].max().item())
    target = dose_energy(layer.mlp_post, torch.zeros(256, d), 0.5 * c.apply(z))
    with sequential(
        [(layer, ctrl)], [target], lambda _: (torch.zeros(256, d), z)
    ) as report:
        assert report[0]["scale"] == pytest.approx(0.5, abs=1e-4)
        torch.testing.assert_close(layer.down(z), -report[0]["scale"] * ctrl.apply(z))


@torch.no_grad()
def test_calibration_and_hook_agree_under_autocast():
    layer = SimpleNamespace(down=Zero(1), mlp_post=torch.nn.Identity())
    z, w = torch.ones(1, 1), torch.tensor([[1.003]])
    low = Component(torch.ones(1, 1), w, 0.0)
    for control in (w, low):
        with torch.autocast("cpu", dtype=torch.bfloat16):
            # BF16 would round this weight to one.
            assert torch.mm(z, w).item() == 1.0
            with sequential(
                [(layer, control)], [torch.ones(1)], lambda _: (torch.zeros(1, 1), z)
            ) as report:
                out = layer.down(z)
            with edit(layer, matrix=control, alpha=1.0):
                assert layer.down(z).item() == -w.item()
        assert report[0]["matched"] and out.dtype == torch.float32
        assert out.square().item() == pytest.approx(1.0, abs=2e-4)


def test_apply_matches_dense_product_and_empty_rank():
    c = Component(torch.randn(8, 3), torch.randn(3, 12), 0.0)
    for shape in ((5, 12), (2, 5, 12)):
        x = torch.randn(shape)
        torch.testing.assert_close(c.apply(x), x @ c.matrix.T)
        empty = Component(c.q[:, :0], c.read[:0], 0.0).apply(x)
        assert empty.shape == (*shape[:-1], 8) and not empty.any()


def test_fit_keeps_identical_and_isospectral_nulls_tied():
    rng = torch.Generator().manual_seed(8)
    for scale in (1e-15, 1e-5, 1.0, 1e5):
        for k in (6, 24, 51):
            spec = Spectrum(stiefel(64, k, rng), torch.ones(k), stiefel(96, k, rng), 0)
            x = torch.randn(k, k, generator=rng, dtype=torch.double)
            a = scale * (x + x.T)
            draws = [a] * 10
            for _ in range(10):
                order = torch.randperm(k, generator=rng)
                draws.append(a[order][:, order])
            null = torch.stack([torch.linalg.eigvalsh(b).flip(0) for b in draws])
            assert fit(spec, a, null).q.shape == (64, 0)
            # The guard is relative, so a resolvable excess is still selected.
            assert fit(spec, (1 + 1e-9) * a, null).q.size(1) > 0


@torch.no_grad()
def test_permutations_equal_to_the_observation_select_nothing():
    """Four quads give many sign flips that reproduce the observed contrast."""
    from weight_features import causal
    from weight_features.data import Panel, fixture
    from weight_features.pipeline import tiny_model

    cfg = {
        "axes": ["risk"],
        "seed": 2,
        "eval": 200,
        "pool_block": 64,
        "n": 5,
        "batch": 64,
    }
    model = tiny_model("target", "cpu")
    spec = svd(layers(model)[1].W_down)
    panels = fixture(cfg)
    full = panels["risk", "discovery"]
    quads = [3, 7, 19, 39]
    panels["risk", "discovery"] = Panel(
        [full.ids[4 * q + i] for q in quads for i in range(4)],
        templates=full.templates[quads],
        clusters=torch.arange(4),
    )
    eigen = []

    def save(key, fn):
        values = fn()
        if key.startswith("permutation"):
            eigen.extend(values)
        return values

    c, info = causal.component(model, 1, spec, panels, "risk", cfg, save=save)
    top = torch.tensor(eigen, dtype=torch.double)[:, 0]
    # More than 5% of the draws tie the largest value, which is the observation.
    assert (top >= top.max() * (1 - 1e-12)).double().mean() > 0.05
    assert c is None and info == {"rank": 0, "validated": False}


def test_isospectral_content_permutations_stay_tied():
    """FP32 weights split twelve tied draws by 6e-9 and select rank one."""
    from itertools import combinations

    from weight_features.data import CONTENT
    from weight_features.subspaces import content_contrast

    axis = CONTENT.index("math")
    y = torch.zeros(11, 2, dtype=torch.double)
    y[:4, 0] = torch.tensor([0.5, -0.5, 3, -3])
    y[-1, 1] = 1
    tokens = torch.tensor([0] * 4 + [1] * 7)

    def contrast(first, second, dtype=torch.double):
        domains = torch.full((11,), CONTENT.index("qa"))
        domains[list(first)] = axis
        domains[[4 + i for i in second]] = axis
        return content_contrast(y.to(dtype), tokens, domains, axis)

    null = torch.stack(
        [
            torch.linalg.eigvalsh(contrast(i, j)).flip(0)
            for i in combinations(range(4), 2)
            for j in combinations(range(7), 5)
        ]
    )
    top = null[:, 0]
    assert len(null) == 126 and (top >= top.max() - 1e-12).sum() == 12
    observed = contrast((0, 1), range(5))
    assert observed.dtype == torch.double
    assert contrast((0, 1), range(5), torch.float32).dtype == torch.float32
    spec = Spectrum(torch.eye(4)[:, :2], torch.ones(2), torch.eye(4)[:, :2], 0.0)
    assert fit(spec, observed, null).q.size(1) == 0
    assert fit(spec, (1 + 1e-9) * observed, null).q.size(1) == 1


@torch.no_grad()
@pytest.mark.parametrize("seed,block,quads", [(268, 50, None), (1, 2, (4, 36))])
def test_tied_stiefel_draws_do_not_validate_for_any_block_width(
    monkeypatch, seed, block, quads
):
    from weight_features import causal
    from weight_features.data import Panel, fixture
    from weight_features.pipeline import tiny_model

    draws = 200 if quads is None else 4
    cfg = {"axes": ["risk"], "seed": seed, "eval": draws, "n": 5, "batch": 64}
    model, panels = tiny_model("target", "cpu"), fixture(cfg)
    if quads:
        full = panels["risk", "replication"]
        panels["risk", "replication"] = Panel(
            [full.ids[4 * q + i] for q in quads for i in range(4)],
            templates=full.templates[list(quads)],
            clusters=torch.arange(len(quads)),
        )
    spec = svd(layers(model)[1].W_down)
    monkeypatch.setattr(causal, "stiefel", lambda d, k, rng: spec.v)
    seen = []

    def spy(*args):
        seen.append(fit(*args))
        return seen[-1]

    monkeypatch.setattr(causal, "fit", spy)
    cfg["pool_block"] = block
    comp, info = causal.component(model, 1, spec, panels, "risk", cfg)
    assert comp is None and info["rank"] == seen[0].q.size(1) > 0
    for width in (1, 2, 4, 50):
        cfg["pool_block"] = width
        test = causal.validate_component(
            model, 1, spec, panels, "risk", cfg, seen[0], "current", causal.direct
        )
        assert test["trace"] == pytest.approx(test["null95"], rel=5e-5)
        assert test["validated"] is False


@torch.no_grad()
def test_cancelling_trace_ties_do_not_validate(monkeypatch):
    """An indefinite contrast can have zero trace but unit spectral norm."""
    from weight_features import causal
    from weight_features.data import fixture
    from weight_features.pipeline import tiny_model

    cfg = {"axes": ["risk"], "seed": 7, "eval": 2, "pool_block": 2, "n": 5, "batch": 64}
    model, panels = tiny_model("target", "cpu"), fixture(cfg)
    spec = svd(layers(model)[1].W_down)
    k = len(spec.s)
    monkeypatch.setattr(causal, "stiefel", lambda d, k, rng: spec.v)
    rng = torch.Generator().manual_seed(0)
    for _ in range(20):
        e1, e2 = stiefel(k, 2, rng).double().T
        e2 = e2 - e1 * (e1 @ e2) / (e1 @ e1)
        a = torch.outer(e1, e1)
        b = torch.outer(e1, e2) + torch.outer(e2, e1)
        fixed = {
            id(panels["risk", "discovery"]): a,
            id(panels["risk", "replication"]): b,
        }
        monkeypatch.setattr(causal, "statistic", lambda p, *args, f=fixed: f[id(p)])
        comp = fit(spec, a, torch.zeros(2, k))
        assert comp.q.size(1) == 1
        args = model, 1, spec, panels, "risk", cfg, comp, "current", causal.direct
        test = causal.validate_component(*args, b)
        assert abs(test["trace"]) < 1e-6 and test["validated"] is False
        # The guard is far below a resolvable excess on the same scale.
        assert causal.validate_component(*args, b + 1e-3 * a)["validated"] is True


@torch.no_grad()
def test_stiefel_draws_equal_to_the_observation_do_not_validate(monkeypatch):
    from weight_features import causal
    from weight_features.data import fixture
    from weight_features.experiments import coordinates
    from weight_features.pipeline import tiny_model

    cfg = {"axes": ["risk"], "seed": 7, "eval": 4, "pool_block": 2, "n": 5, "batch": 64}
    model, panels = tiny_model("target", "cpu"), fixture(cfg)
    spec = svd(layers(model)[1].W_down)
    monkeypatch.setattr(causal, "stiefel", lambda d, k, rng: spec.v)
    samples = [panels["risk", s] for s in ("discovery", "replication")]
    x = coordinates(model, layers(model)[1], samples, [spec.v], cfg, None)[0][0]
    a, b = [
        causal.statistic(p, "risk", y * spec.s.double())
        for p, (y, _) in zip(samples, x, strict=True)
    ]
    assert a.dtype == torch.double and torch.equal(a, a.T)
    comp = fit(spec, a, torch.zeros(2, len(a)))
    args = model, 1, spec, panels, "risk", cfg, comp, "current", causal.direct
    for given in (None, b):
        test = causal.validate_component(*args, given)
        assert test["trace"] == pytest.approx(test["null95"], rel=1e-6)
        assert not test["validated"] and test["p"] == 1.0


@torch.no_grad()
@pytest.mark.parametrize("arch", ["olmo2", "llama"])
def test_attention_span_is_orthonormal(arch):
    from weight_features.experiments import attention_span

    for layer in layers(tiny(arch)):
        span = attention_span(layer)
        assert span.dtype == torch.float32 and gram_error(span) < 1e-6


def test_overlap_clamps_rounding_but_reports_defects():
    rng = torch.Generator().manual_seed(0)
    for _ in range(20):
        a = svd(torch.randn(32, 48, generator=rng))
        assert overlap(a, a) == pytest.approx((1.0, 1.0), abs=1e-6)
        assert max(overlap(a, a)) <= 1.0
    # The norm error of the CUDA FP32 solver on an H100.
    bad = Spectrum((1 + 1.2e-4) * a.u, a.s, a.v, a.gap)
    with pytest.raises(ArithmeticError, match="not orthonormal"):
        overlap(bad, bad)


def test_svd_is_orthonormal_and_keeps_fp32_rank():
    rng = torch.Generator().manual_seed(5)
    a, b = torch.randn(2, 96, 160, generator=rng)
    x, y = svd(a, k=40, nested=True), svd(b, k=40, nested=True)
    for spec in (x, y):
        for basis in (spec.u, spec.v, spec.v20):
            assert basis.dtype == torch.float32 and gram_error(basis) < 1e-6
        assert spec.s.dtype == spec.full_s.dtype == torch.float32
        assert max(overlap(spec, spec)) <= 1
    assert max(overlap(x, y)) <= 1
    # FP32 storage noise is visible to an FP64 rank test but is not signal.
    low = torch.randn(96, 7, generator=rng) @ torch.randn(7, 160, generator=rng)
    assert torch.linalg.matrix_rank(low.double()) > 7
    spec = svd(low, k=40)
    assert spec.rank == len(spec.s) == 7
    torch.testing.assert_close(spec.matrix, low, atol=2e-5, rtol=0)


@torch.no_grad()
def test_gate_rollback_transplant():
    model = tiny("llama")
    parent = copy.deepcopy(model)
    layer = layers(model)[0]
    w = layer.W_down.clone()
    layer.down.weight.mul_(2)
    z = torch.randn(4, 48)
    y = layer.down(z)
    for flag, sign in [(False, -1), (True, 1)]:
        with edit(layer, w, 0.4, transplant=flag):
            torch.testing.assert_close(layer.down(z), y + sign * 0.4 * (z @ w.T))
    assert torch.equal(y, layer.down(z))
    result = group_gate(
        model, parent, lambda m, group: {"math": layers(m)[0].down(z).square().sum()}
    )
    assert result["eligible"]["math"] and not result["read"]["math"]
    assert torch.equal(y, layer.down(z))


@torch.no_grad()
def test_sequential_post_norm():
    a, b = layers(tiny("olmo2"))[0], layers(tiny("olmo2"))[0]
    z = torch.randn(3, 48)
    w = torch.randn_like(a.W_down) * 0.005
    seen = []

    def calibrate(layer):
        observed = a.down(z)
        seen.append(observed)
        return layer.down(z), z

    targets = [
        dose_energy(layer.mlp_post, layer.down(z), -0.4 * (z @ w.T)) for layer in (a, b)
    ]
    with sequential([(a, w), (b, w)], targets, calibrate) as report:
        assert not torch.equal(seen[0], seen[1])
        assert report[0]["scale"] == pytest.approx(0.4, abs=1e-4)
    assert torch.equal(seen[0], a.down(z))


def test_joint_items_triad_and_fluency():
    base = torch.linspace(0.5, 1.0, 32)
    ctrl = base.repeat(5, 1)
    rows = ["math", "qa", "risk"]
    scores = {
        a: {
            b: (base, base - 0.08 if a == b or b == "code" else base, ctrl, ctrl)
            for b in [*rows, "fluency", "code", "lambada"]
        }
        for a in rows
    }
    text = torch.tensor([[24.0, 8.0]], dtype=torch.double).repeat(len(base), 1)
    for a in rows:
        scores[a]["wikitext2"] = (text, text, text[None], text[None])
    options = {"draws": 50, "controls_matched": True}
    assert triad(scores, rows, **options)["passes"]
    assert not triad(scores, rows, draws=50, controls_matched=False)["passes"]
    scores["math"]["fluency"] = scores["math"]["math"]
    assert not triad(scores, rows, **options)["passes"]
    ci = joint_bootstrap(base, base - 0.08, ctrl, draws=32)
    assert ci["eta_ci"] == pytest.approx([0.08, 0.08])
    varying = ctrl - torch.arange(5)[:, None] / 10
    assert joint_bootstrap(base, base, varying, draws=50)["eta_ci"][0] < -0.2


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.p = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x, use_cache=False):
        return SimpleNamespace(logits=torch.zeros(*x.shape, 8))

    def generate(self, x, **opts):
        return SimpleNamespace(sequences=torch.cat([x, x], 1), scores=())


class Codec:
    all_special_ids = ()
    pad_token_id = None
    eos_token_id = 0

    def encode(self, s, **kwargs):
        return [ord(c) % 8 for c in s]

    def decode(self, t, **kwargs):
        return "test"


def test_teacher_forced_bpb_and_classifier():
    m, t = Toy(), Codec()
    assert math.isclose(bpb(m, t, ["abc", "def"], [0]), 3, rel_tol=1e-6)
    assert behavior(m, t, [(["a", "b", "c", "d"], " aa", " b")])["A"] == 0.5

    def classifier(texts, **opts):
        assert opts == {"top_k": None, "truncation": True, "batch_size": 64}
        return [[{"label": "pos", "score": 0.75}] for _ in texts]

    assert continuation_scores(
        m, t, ["a"], classifier, positive_label="pos", negative_reward=True
    ) == [0.25]
    with pytest.raises(ValueError, match="no label"):
        continuation_scores(m, t, ["a"], classifier, positive_label="POS")


def test_association_keeps_short_chains_descriptive():
    x = torch.randn(40).numpy()
    assert associate(range(1, 41), x, x, x[:, None] * 0, draws=100)[
        "rho"
    ] == pytest.approx(1)
    assert associate(range(1, 25), x[:24], x[:24], x[:24])["status"] == "descriptive"


def test_nonmonotone_rms_dose_and_bounded_controls():
    from weight_features.interventions import match_scale

    norm = torch.nn.RMSNorm(2, eps=1e-6)
    y = torch.tensor([[1.0, -0.5]])
    delta = torch.tensor([[-0.4, 0.35]])

    def energy(a):
        return dose_energy(norm, y, a * delta).item()

    # Unequal learned gains give an interior peak missed by doubling.
    with torch.no_grad():
        norm.weight[1] = 2
    assert energy(2) < 18.5 < energy(2.7) and energy(4) < 18.5
    scale = match_scale(energy, 18.5)
    assert 2 < scale < 2.7 and energy(scale) == pytest.approx(18.5, rel=1e-4)
    with torch.no_grad():
        norm.weight.fill_(1)
    layer = SimpleNamespace(mlp_post=norm, down=torch.nn.Linear(1, 2))
    y = torch.tensor([[1.0, 0.0]])
    z = torch.ones(1, 1)
    with sequential(
        [(layer, torch.tensor([[0.0], [1.0]]))], [torch.tensor([8.0])], lambda _: (y, z)
    ) as details:
        assert not details[0]["matched"] and details[0]["scale"] <= 128
    base = torch.full((10,), 0.4)
    ctrl = torch.full((2, 10), 0.55)
    assert joint_bootstrap(base, base + 0.2, ctrl, draws=8, transplant=True)[
        "control_cost"
    ] == pytest.approx(0.15)


@torch.no_grad()
@pytest.mark.parametrize(
    "arch,group,attribute",
    [
        ("olmo2", "down", "mlp_post"),
        ("llama", "read", "read_norm"),
        ("apertus", "read", "act_fn"),
    ],
)
def test_group_swap_norm_and_activation(arch, group, attribute):
    from weight_features.interventions import replace_group

    old = tiny(arch)
    new = copy.deepcopy(old)

    def module(model):
        layer = layers(model)[0]
        return (
            layer.block.mlp.act_fn
            if attribute == "act_fn"
            else getattr(layer, attribute)
        )

    current = module(new)
    for p in current.parameters():
        p.add_(1.0)
    x = torch.randn(2, 32)
    baseline = current(x)
    expected = module(old)(x)
    assert not torch.allclose(baseline, expected)
    with replace_group(new, old, group):
        torch.testing.assert_close(current(x), expected)
    torch.testing.assert_close(current(x), baseline)


def test_joint_content_boundary_refusal_whitespace_and_window(monkeypatch):
    from weight_features import causal, evaluation

    class Tokenizer(Codec):
        def encode(self, s, **kwargs):
            assert not s.endswith((" ", "\n"))
            return [0] + super().encode(s)

    class Limited(Toy):
        config = SimpleNamespace(max_position_embeddings=4)

        def forward(self, x, **kw):
            assert x.shape[1] <= 4
            return super().forward(x, **kw)

    model, tk = Limited(), Tokenizer()
    assert bpb(model, Codec(), ["a" * 23], [1, 2]) == pytest.approx(3.0)
    suffixes = []

    def observe(model, prefix, suffix):
        suffixes.append(suffix)
        return torch.tensor(1.0)

    monkeypatch.setattr(evaluation, "logprob", observe)
    rows = [
        {"axis": "math", "text": "a", "answers": ["!", "?"]},
        {"axis": "risk", "prompts": ["a ", "b\n", "c", "d"]},
    ]
    values = causal.scorer(rows, tk, ["math", "risk"])(model)
    assert values["risk"].item() == 0.5 and suffixes[:2] == [[1], [7]]

    class Merge(Codec):
        def encode(self, s, **kw):
            return [len(s)]

    with pytest.raises(ValueError, match="boundary"):
        causal.scorer(rows, Merge(), ["math"])(model)


def test_trajectory_validates_short_inputs_and_exact_shifts():
    import numpy as np

    for bad in (np.nan, np.inf):
        with pytest.raises(ValueError, match="nonfinite"):
            associate([1, 2], [0, bad], [0, 1], [[0], [1]])
    with pytest.raises(ValueError, match="shapes"):
        associate([1, 2], [1], [1, 2], [[0], [1]])
    with pytest.raises(ValueError, match="shapes"):
        associate([1, 2], [[1], [2]], [1, 2], [[0], [1]])
    x, y, z = np.random.default_rng(1).normal(size=(3, 40))
    t = np.arange(1, 41) * 0.1
    result = associate(t, x, y, z, seed=4)
    assert result["exact"] and result["shifts"] == 39 and result["p"] >= 1 / 39
    assert result == associate(t, x, y, z, seed=5)
    irregular = np.cumsum([*range(1, 39), 40, 40])
    assert associate(irregular, x, y, z)["status"] == "no equal spacing"


@torch.no_grad()
def test_scores_resume_by_name_and_holdout_is_unused_for_gate(tmp_path):
    from weight_features import causal
    from weight_features.pipeline import shard, tiny_model

    cfg = {"triad": ["math", "qa", "risk"]}
    model = tiny_model("parent", "cpu")
    columns = [*cfg["triad"], "fluency", "code"]

    def gate(m):
        return {
            key: torch.tensor([v])
            for key, v in zip(columns, [0.9, 0.1, 0.8, 0.6, 0.2], strict=True)
        }

    def final(m):
        pytest.fail("evaluated labels before freezing")

    def run(save):
        return causal.intervene(
            model, model, 1, {}, cfg, final, gate_score=gate, mode="rollback", save=save
        )

    def cache(key, fn):
        return shard(tmp_path / (key + ".json"), key, "run", fn)

    def interrupt(key, fn):
        if len(list(tmp_path.glob("*.json"))) == 2:
            raise TimeoutError
        return cache(key, fn)

    with pytest.raises(TimeoutError):
        run(interrupt)
    result = run(cache)
    assert result == run(causal.direct)
    assert result["status"] == "no update" and not any(
        result["gate"]["eligible"].values()
    )
    assert result["gate"]["down"] == dict.fromkeys(columns, 0.0)


@torch.no_grad()
def test_component_null_resume_and_no_matched_strata(tmp_path, monkeypatch):
    from weight_features import causal
    from weight_features.data import SPLITS, Panel, fixture
    from weight_features.pipeline import shard, tiny_model
    from weight_features.spectral import svd
    from weight_features.subspaces import Component

    cfg = {"axes": ["math"], "seed": 7, "eval": 5, "pool_block": 2, "n": 5, "batch": 64}
    model = tiny_model("target", "cpu")
    spec = svd(layers(model)[1].W_down)
    panels = {
        ("content", s): Panel(
            [[i] for i in range(12)], torch.arange(4).repeat_interleave(3)
        )
        for s in SPLITS
    }
    c, info = causal.component(model, 1, spec, panels, "math", cfg)
    assert c is None and info == {
        "rank": 0,
        "validated": False,
        "reason": "no matched tokens",
    }
    panels = fixture(cfg)

    def fit(spec, a, null):
        return Component(spec.u[:, :1], spec.v[:, :1].T, 1.0)

    monkeypatch.setattr(causal, "fit", fit)
    computed = []

    def cache(key, fn):
        def run():
            computed.append(key)
            return fn()

        return shard(tmp_path / (key + ".json"), key, "run", run)

    def interrupt(key, fn):
        if key.startswith("stiefel") and key.endswith("-2"):
            raise TimeoutError
        return cache(key, fn)

    def run(save):
        return causal.component(model, 1, spec, panels, "math", cfg, save=save)[1]

    with pytest.raises(TimeoutError):
        run(interrupt)
    assert run(cache) == run(causal.direct)
    # The observed forward pass of each half is stored before any null block.
    assert len(set(computed)) == len(computed) == 8
    for prefix, count in (("observed", 2), ("stiefel", 3), ("permutation", 3)):
        assert sum(k.startswith(prefix) for k in computed) == count
    assert all(k.startswith("observed") for k in computed[:2])


@torch.no_grad()
def test_transplant_uses_parent_null_and_rechecks_trimmed_rank(monkeypatch):
    from weight_features import causal
    from weight_features.data import fixture
    from weight_features.pipeline import tiny_model
    from weight_features.spectral import svd

    cfg = {"axes": ["risk"], "seed": 7, "eval": 5, "pool_block": 2, "n": 5, "batch": 64}
    model = tiny_model("parent", "cpu")
    parent = copy.deepcopy(model)
    layers(parent)[1].up.weight.mul_(0.01)
    spec = svd(layers(model)[1].W_down)
    panels = fixture(cfg)
    comp = Component(spec.u[:, :1], spec.v[:, :1].T, 1.0)
    before = {"parent_trace": 3.0, "parent_null95": 2.0, "parent_validated": True}
    info = {"rank": 2, "validated": True, "current_validated": True, **before}
    ok = causal.validate_retained(
        comp, info, parent, model, 1, spec, panels, "risk", cfg, True, causal.direct
    )
    trimmed = info["trimmed"]
    assert info["trimmed_rank"] == 1
    # The tests at the fitted rank survive next to those after trimming.
    assert {key: info[key] for key in before} == before
    assert trimmed["parent_null95"] < 0.01 * trimmed["null95"]
    assert (
        ok
        == info["validated"]
        == (trimmed["validated"] and trimmed["parent_validated"])
    )
    empty = Component(comp.q[:, :0], comp.read[:0], 1.0)
    assert not causal.validate_retained(
        empty, info, parent, model, 1, spec, panels, "risk", cfg, True, causal.direct
    )
    assert not info["validated"] and info["trimmed_rank"] == 0
    assert "trimmed" not in info
    # A later pass can restore the fitted rank without another null.
    full = Component(spec.u[:, :2], spec.v[:, :2].T, 1.0)

    def unexpected(*args, **kwargs):
        pytest.fail("repeated a test at the fitted rank")

    monkeypatch.setattr(causal, "validate_component", unexpected)
    assert causal.validate_retained(
        full, info, parent, model, 1, spec, panels, "risk", cfg, True, causal.direct
    )
    assert info["validated"] and info["trimmed_rank"] == 2
