import json

import pytest
import torch
from test_models import tiny

from weight_features.capture import capture
from weight_features.models import layers
from weight_features.selectivity import (
    Axis,
    calibrate,
    cross_evaluate,
    detection,
    kappa,
    panel,
    plant,
    pvalues,
    score_basis,
    step_zero,
    top_weights,
)
from weight_features.shift import norm_split, reuse, split
from weight_features.spectral import (
    Spectrum,
    neuron_basis,
    overlap,
    rounding,
    stiefel,
    svd,
)
from weight_features.subspaces import (
    Component,
    calibrated_ledger,
    content_contrast,
    fit,
    ledger,
    paired_contrast,
    remove_shared,
    rotation,
)


def test_token_strata_boundary_and_ov():
    token = torch.tensor([0] * 6 + [1] * 6)
    label = torch.tensor([0, 1] * 6)
    contrast, ok = kappa(label, token)
    assert ok.all() and not contrast.reshape(2, -1).sum(1).any()
    x = torch.tensor([4.0, 3.0, 3.00001, 3.0, -2.0])[:, None]
    weights, valid = top_weights(x, 2)
    assert valid and weights.sum().item() == pytest.approx(2)
    assert weights.flatten().tolist() == pytest.approx([1, 1 / 3, 1 / 3, 1 / 3, 0])
    assert not Axis(label, token, minimum=10).score(torch.ones(12, 2), 4).eligible.any()
    projection = label.float()[:, None]
    assert Axis(label, token).score(projection, 4).value[0] == 0.5
    assert Axis(label, token, label, minimum=2).score(projection, 4).value[0] == 0


def test_parallel_layer_zero_ties():
    model = tiny("gpt_neox")
    block = layers(model)[0]
    assert block.parallel
    ids = torch.randint(1, 60, (64, 5))
    ids[:, -1] = torch.arange(64) % 4
    zs = []
    with (
        torch.no_grad(),
        capture(
            block, ids, torch.full((64,), 4), lambda k, p, z, s: zs.append(z), heads=[]
        ),
    ):
        model(ids)
    axis = Axis((torch.arange(64) // 4) % 2, ids[:, -1])
    score = axis.score(zs[0] @ svd(block.W_down).v, 7)
    assert score.eligible.any() and torch.count_nonzero(score.value) == 0


def halves():
    a = Axis.paired(40)
    return [(torch.randn(160, 24), a) for _ in range(2)]


def test_paired_byte_stability():
    data = halves()
    v = torch.eye(24)[:, :2]

    def run(names):
        results = panel(v, {name: data for name in names}, n=8, ref=8, ev=5, seed=5)
        return {name: json.dumps(r.summary()).encode() for name, r in results.items()}

    assert run(["if"])["if"] == run(["risk", "if"])["if"]
    z, axis = data[0]
    assert not axis.label.reshape(-1, 4).sum(1).any()
    # A common offset preserves the interaction but can change raw eligibility.
    assert not axis.score(z - 10, 5).eligible[:24].any()


def test_exchangeability_and_reference_denominator():
    rng = torch.Generator().manual_seed(8)
    data = halves()

    def draw():
        return score_basis(stiefel(24, 2, rng), data, 12)

    reference = [draw() for _ in range(25)]
    evals = [draw() for _ in range(18)]
    # Exhaust all assignments of the observed label conditional on the ref pool.
    results = [
        calibrate(x, reference, evals[:i] + evals[i + 1 :]) for i, x in enumerate(evals)
    ]
    assert abs(sum(r.gain for r in results)) < 1e-12
    p = pvalues(evals[0][0], torch.cat([a.value for a, b in reference]))
    assert torch.equal(p, results[0].p)
    torch.testing.assert_close(p * 101, (p * 101).round())
    adjusted = step_zero({"axis": results}, draws=500)
    assert all(0 < p <= 1 for p in adjusted.values())
    assert len(adjusted) == 3
    cross = cross_evaluate(
        torch.eye(24)[:, :2], torch.eye(24)[:, :2], data, data, n=6, ref=4, ev=3, seed=4
    )
    assert cross[0] == cross[1]


def test_plant_and_curve():
    rng = torch.Generator().manual_seed(2)
    v = stiefel(24, 2, rng)
    sig = torch.eye(24)[0]
    p = plant(v, 1, sig, 0.75, rng)
    torch.testing.assert_close(p.T @ p, torch.eye(2))
    a = Axis.paired(48)
    # Continuous effects avoid saturation of the binary top-N contrast.
    data = []
    for _ in range(2):
        z = torch.randn(192, 24)
        z[:, 0] = a.label.float() + 0.2 * z[:, 0]
        data.append((z, a))
    curve, limit = detection(v, sig, data, 60, 45, repeats=4, seed=14)
    assert limit is not None and curve[1.0] >= 0.8


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_precision_and_overlap(dtype):
    parent, delta = torch.randn(2, 40, 32)
    a = svd(parent)
    assert a.s.numel() == 3 and overlap(a, a) == pytest.approx((1.0, 1.0), abs=2e-6)
    assert svd(parent, head_dim=8).v.size(1) == 2
    for gaussian in (False, True):
        truth, out = rounding(
            parent,
            delta,
            0.25,
            dtype,
            torch.Generator().manual_seed(4),
            gaussian=gaussian,
        )
        assert abs((out != 0).float().mean() - 0.25) < 0.005
        assert torch.isfinite(truth).all()
    assert neuron_basis(parent, torch.ones(32)).shape == (32, 3)


def test_reduced_rotation_and_ledger():
    rng = torch.Generator().manual_seed(5)
    u, v = stiefel(10, 6, rng), stiefel(12, 6, rng)
    s = torch.ones(6)
    t = torch.arange(240) % 3
    d = (torch.arange(240) // 3) % 4
    x = torch.randn(240, 12)
    y = x @ v
    c = content_contrast(y, t, d, 0)
    changed = y.clone()
    changed[d == 1] *= 1e4
    torch.testing.assert_close(c, content_contrast(changed, t, d, 0))
    thresholds = torch.zeros(6, 6)
    a = fit(Spectrum(u, s, v, 1.0), c, thresholds)
    assert a.q.size(1) > 0
    r = stiefel(6, 6, rng)
    b = fit(
        Spectrum(u @ r, s, v @ r, 1.0), content_contrast(y @ r, t, d, 0), thresholds
    )
    torch.testing.assert_close(a.matrix, b.matrix, atol=2e-6, rtol=2e-5)
    for rot in [rotation(y, c), rotation(y)]:
        torch.testing.assert_close(rot.T @ rot, torch.eye(6))
    energy = ledger(y, t, d)
    assert sum(energy[k] for k in ("token", "domain", "unresolved")) == pytest.approx(
        energy["total"], abs=1e-12
    )
    assert calibrated_ledger(y, [y], t, d)["domain"]["null"] == energy["domain"]


def test_shared_union_and_bipolar_pairs():
    eye = torch.eye(8)

    def comp(idx):
        return Component(eye[:, idx], eye[idx], 1.0)

    trimmed = remove_shared(comp([1, 2, 4]), [comp([1, 5]), comp([2, 5])])
    torch.testing.assert_close(trimmed.matrix, comp([4]).matrix)
    y = Axis.paired(6).label.float()[:, None] * eye[0]
    c = paired_contrast(y, torch.zeros(6), torch.arange(6) % 2)
    assert c[0, 0] == 16 and c.count_nonzero() == 1


def test_both_shift_orders_and_post_rms():
    def draw(*shape):
        return torch.randn(*shape, dtype=torch.double)

    w0, wt = draw(2, 8, 12)
    z0, zt, old, new = draw(4, 5, 12)
    b0, bt, g0, gt = draw(4, 8)
    y0, yt = z0 @ w0.T + b0, zt @ wt.T + bt

    def norm(y, g, eps):
        return y * g / (y.square().mean(-1, keepdim=True) + eps).sqrt()

    orders = []
    for write_first in (True, False):
        for other in (None, new):
            part = split(
                w0, wt, z0, zt, old, b0, bt, write_first=write_first, z_new_on_old=other
            )
            orders.append(part)
            assert (part.total - (yt - y0)).abs().max() < 1e-12
            update, gain, scale = norm_split(y0, yt, g0, gt, 0.01, 0.03, part)
            assert (
                update.total + gain + scale - (norm(yt, gt, 0.03) - norm(y0, g0, 0.01))
            ).abs().max() < 1e-12
    assert len(reuse(orders, y0, torch.eye(8, dtype=y0.dtype))["orderings"]) == 4


def test_interaction_excludes_main_effects_and_check_raw_sign(monkeypatch):
    from weight_features import experiments
    from weight_features.data import Panel

    axis = Axis.paired(3)
    # Columns are additive, opposite-sign, and genuine interactions.
    x = torch.tensor(
        [[9.0, -1.0, 4.0], [4.0, -5.0, 1.0], [5.0, -5.0, 1.0], [0.0, -1.0, 4.0]]
    ).repeat(3, 1)
    scores = axis.score(x, 4)
    assert scores.value[:3].tolist() == pytest.approx([0.0, 0.0, 1.0])
    torch.testing.assert_close(axis.score(5.0 * x, 4).value, scores.value)
    random = torch.randn(12, 5)
    torch.testing.assert_close(
        axis.score(5.0 * random, 4).value, axis.score(random, 4).value
    )
    assert not scores.eligible[:2].any()
    assert scores.raw[0] == pytest.approx(0.75)
    assert scores.value[3] == 0
    seen = []
    monkeypatch.setattr(
        experiments, "rotation", lambda t: seen.append(t) or torch.eye(3)
    )
    p = Panel([[1]] * 12)
    experiments.rotation_score([p, p], [(x, None)] * 2, "risk", 4)
    torch.testing.assert_close(seen[0], torch.tensor([[0.0, 2.0, 1.5]]).repeat(3, 1))


@pytest.mark.parametrize("index", [0, 1])
def test_excluded_content_domain_never_affects_score_or_fit(index):
    from weight_features.data import CONTENT, Panel

    domains = torch.arange(4).repeat_interleave(12)
    tokens = torch.arange(48) % 2
    p = Panel([[int(i)] for i in tokens], domains)
    axis = p.axis(CONTENT[index])
    z = torch.randn(48, 5)
    changed = z.clone()
    changed[domains == 1 - index] = 1000
    for key in ("value", "eligible", "coverage", "raw"):
        assert torch.equal(
            getattr(axis.score(z, 5), key), getattr(axis.score(changed, 5), key)
        )
    torch.testing.assert_close(
        content_contrast(z, tokens, domains, index),
        content_contrast(changed, tokens, domains, index),
    )


def test_unbiased_token_moments():
    # Construct token-specific pairs whose corrected moments are I in
    # expectation along different axes, using unequal background sizes.
    xs, ts, ds = [], [], []
    for t, b in enumerate((2, 20)):
        direction = torch.eye(2)[t]
        for sign in (-1, 1):
            xs.append(sign * direction * ((b + 1) / b) ** 0.5)
        for i in range(b):
            xs.append((-1) ** i * direction * ((b - 1) / b) ** 0.5)
        ts.extend([t] * (b + 2))
        ds.extend([0, 0] + [2] * b)
    actual = content_contrast(torch.stack(xs), torch.tensor(ts), torch.tensor(ds), 0)
    torch.testing.assert_close(actual, torch.zeros(2, 2), atol=1e-6, rtol=0)


def test_eligible_null_pool_cutoff_and_empty_decision():
    from weight_features.selectivity import Scores

    def scores(values, n):
        x = torch.tensor(values, dtype=torch.double)
        return Scores(x, torch.arange(len(values)) < n, None, None)

    ref = [
        (
            scores([0.1] * 20 + [0.0] * 80, 20),
            scores([0.4] * 19 + [1.0] + [0.0] * 80, 20),
        )
    ]
    observed = (scores([0.5], 1), scores([0.41], 1))
    result = calibrate(observed, ref, ref)
    assert result.p.item() == pytest.approx(1 / 21)
    assert result.selected and not result.replicated
    assert result.summary()["null_eligibility"]["reference"]["discovery"] == 0.2
    empty = [(scores([0.0], 0), scores([0.0], 0))]
    result = calibrate(observed, empty, ref)
    assert not result.decided and result.gain is None and not result.selected
    assert result.summary()["status"] == "undecided"


def test_step_zero_holm_is_local_and_plant_preserves_existing_signal():
    from weight_features.selectivity import Calibration

    rng = torch.Generator().manual_seed(7)
    v = stiefel(16, 5, rng)
    for j in range(5):
        planted = plant(v, j, v[:, 0], 1.0, rng)
        torch.testing.assert_close(planted[:, j], v[:, 0])
        torch.testing.assert_close(planted.T @ planted, torch.eye(5))
    mixed = plant(v, 2, v[:, 0], 0.5, rng)
    assert float(mixed[:, 2] @ v[:, 0]) == pytest.approx(2**-0.5)
    test = Calibration(
        torch.tensor([2.0, 1.0, 3.0]), torch.randn(20, 3), None, None, None
    )
    for raw in (True, False):
        a = step_zero({"a": [test]}, raw=raw)
        b = step_zero({"b": [test], "a": [test]}, raw=raw)
        assert all(b[k] == p for k, p in a.items())


def test_zero_and_numerically_rank_deficient_svd():
    spec = svd(torch.zeros(12, 24))
    assert spec.v.shape == (24, 0) and not spec.matrix.any()
    assert overlap(spec, spec) == (0.0, 0.0)
    low = svd(torch.diag(torch.tensor([1.0, 1e-10, 0.0])))
    assert len(low.s) == 1 and low.s.item() == 1.0


@torch.no_grad()
def test_postnorm_reuse_includes_normalization_and_uses_pregain_span():
    import copy

    from weight_features import experiments
    from weight_features.data import fixture

    torch.manual_seed(0)
    old = tiny("olmo2")
    new = copy.deepcopy(old)
    a, b = layers(old)[0], layers(new)[0]
    b.up.weight.mul_(2)
    b.mlp_post.weight.mul_(torch.linspace(0.1, 0.4, 32))
    cfg = {"axes": ["math"], "seed": 7, "batch": 192}
    p = fixture(cfg)["content", "replication"]
    report = experiments.shift(old, new, 0, p, cfg, "mlp")
    args = next(p.batches(192, "cpu"))
    _, z = experiments.replay(old, a, *args, "mlp")
    y = a.down(z)
    rho = ((2 * y).square().mean(-1, keepdim=True) + b.mlp_post.variance_epsilon).sqrt()
    delta = b.mlp_post(2 * y) - a.mlp_post(y)
    truth = ((y * b.mlp_post.weight / rho) * delta).sum(-1).mean()
    assert report["orderings"][0]["routed"] == pytest.approx(truth.item(), abs=1e-11)
    assert not report["reuse"]
    u = svd(a.W_down).u
    span = ((y / rho) @ u).square().sum() / (y / rho).square().sum()
    assert report["parent_span"] == pytest.approx(span.item(), abs=1e-6)
    assert report["orderings"][0]["parent_span"] == pytest.approx(span.item(), abs=1e-6)


@torch.no_grad()
def test_replay_detects_native_output_change_and_bias_is_write():
    import copy

    from weight_features import experiments
    from weight_features.data import fixture

    old = tiny("gpt_neox")
    new = copy.deepcopy(old)
    a, b = layers(old)[0], layers(new)[0]
    a.down.bias.fill_(10)
    b.down.bias.fill_(11)
    cfg = {"axes": ["math"], "seed": 7, "batch": 192}
    p = fixture(cfg)["content", "replication"]
    report = experiments.shift(old, new, 0, p, cfg, "mlp")
    assert report["orderings"][0]["write"] == pytest.approx(32)
    _, z = experiments.replay(old, a, *next(p.batches(192, "cpu")), "mlp")
    y = z @ a.W_down.T
    span = (y @ svd(a.W_down).u).square().sum() / y.square().sum()
    assert report["parent_span"] == pytest.approx(span.item(), abs=2e-6)
    for kind, module in (("mlp", a.down), ("ov", a.out)):
        handle = module.register_forward_hook(lambda mod, args, out: out + 1)
        try:
            with pytest.raises(AssertionError):
                experiments.shift(old, new, 0, p, cfg, kind)
        finally:
            handle.remove()


def test_haar_readout_is_a_refit_with_the_requested_rank():
    from weight_features.readout import (
        contrast,
        haar_directions,
        heldout,
        nested_readout,
    )
    from weight_features.selectivity import Calibration

    rng = torch.Generator().manual_seed(12)
    u = torch.eye(20)[:, 0]
    for k in (1, 4, 10, 20):
        directions = haar_directions(u, k, 4000, rng)
        torch.testing.assert_close(directions.norm(dim=0), torch.ones(4000))
        assert directions[0].square().mean() == pytest.approx(k / 20, abs=0.01)
    train, test = torch.randn(2, 64, 32, generator=rng)
    axis = Axis.paired(16)
    label = contrast(axis)
    weight = torch.randn(20, 32, generator=rng)
    spec = svd(weight, nested=True)
    cal = Calibration(
        torch.tensor([1.0, 0.0, 0.0]), torch.zeros(10, 3), None, None, None
    )

    def score(x):
        return nested_readout(
            spec, weight, cal, train.T @ label, axis, lambda v: x @ v, 100, 21
        )

    report = score(test)
    assert report["stable_rank"] == pytest.approx(
        float(weight.square().sum() / spec.s[0].square())
    )
    for name, basis in [
        ("level2_subspace_10pct", spec.v),
        ("level3_subspace_20pct", spec.v20),
        ("level3_full_write", weight.T),
        ("level4_full_input", torch.eye(32)),
    ]:
        fitted = (train @ basis).T @ label
        truth = heldout(axis, ((test @ basis) @ fitted)[:, None])
        assert report[name]["raw"] == pytest.approx(truth.item(), abs=1e-6)
        assert score(-test)[name]["raw"] == pytest.approx(-truth.item(), abs=1e-6)
        if name != "level4_full_input":
            assert report[name]["gain"] == pytest.approx(
                report[name]["raw"] - report[name]["null_mean"]
            )
    spec.v = spec.v @ stiefel(2, 2, rng)
    spec.v20 = spec.v20 @ stiefel(4, 4, rng)
    for name in ("level2_subspace_10pct", "level3_subspace_20pct"):
        assert score(test)[name]["raw"] == pytest.approx(report[name]["raw"], abs=1e-6)


@pytest.mark.parametrize("rank", [2, 8])
def test_full_write_null_matches_rotated_spectrum(rank):
    from weight_features.readout import nested_readout
    from weight_features.selectivity import Calibration

    # Each item's interaction picks one coordinate, so heldout scores are
    # cosines with the all-ones fit. Compare against explicit Haar rotations.
    fit = torch.ones(8)
    weight = torch.diag(torch.tensor([5.0] + [1.0] * (rank - 1) + [0.0] * (8 - rank)))
    spec = svd(weight, nested=True)
    cal = Calibration(torch.zeros(3), torch.zeros(10, 3), None, None, None)
    x = torch.zeros(32, 8)
    x[::4] = torch.eye(8)
    report = nested_readout(
        spec, weight, cal, fit, Axis.paired(8), lambda v: x @ v, 4096, 8
    )
    q = torch.linalg.qr(torch.randn(4096, 8, 8)).Q
    rotated = weight @ q.mT
    direction = (rotated.mT @ rotated) @ fit
    expected = torch.nn.functional.cosine_similarity(direction, fit).mean()
    assert report["level3_full_write"]["null_mean"] == pytest.approx(
        expected.item(), abs=0.015
    )
    assert (
        report["level2_subspace_10pct"]["null_mean"]
        == report["level3_subspace_20pct"]["null_mean"]
    )


def test_shapley_null_pool_signs_and_missing_values():
    from weight_features.experiments import matched_pool, shapley
    from weight_features.selectivity import Scores

    v = torch.arange(8)
    pair = (Scores(v, v.bool(), None, None),) * 2
    for sample in matched_pool([pair], 2)[0]:
        assert sample.value.tolist() == [0, 1, 4, 5]
        assert sample.eligible.tolist() == [False, True, True, True]
    for cross in ([[1, 3], [1, 3]], [[-3, 2], [11, 7]]):
        w, z = shapley(cross)
        assert w + z == cross[1][1] - cross[0][0]
    assert shapley([[1, 3], [1, 3]]) == (0.0, 2.0)
    assert shapley([[None, 2], [0, 2]]) == (None, None)


@torch.no_grad()
def test_zero_rank_and_rank_matched_track(monkeypatch):
    import copy

    from weight_features import experiments as exp
    from weight_features.data import fixture
    from weight_features.pipeline import tiny_model

    cfg = {
        "axes": ["if"],
        "seed": 3,
        "n": 8,
        "batch": 128,
        "ref": 5,
        "eval": 5,
        "pool_block": 3,
    }
    panels = fixture(cfg)
    m = tiny_model("parent", "cpu")
    other = copy.deepcopy(m)
    layers(other)[1].down.weight[:, 0].add_(0.01)
    ranks = []

    def check(pair, reference, evaluation):
        size = len(pair[0].value)
        ranks.append(size)
        assert all(len(s.value) == size for p in reference + evaluation for s in p)
        return calibrate(pair, reference, evaluation)

    monkeypatch.setattr(exp, "calibrate", check)
    row = exp.track(m, other, 1, panels, cfg, None)["axes"]["if"]
    assert 2 in ranks and 6 in ranks and row["update"]["rank"] == 1
    assert row["shapley_weights"] + row["shapley_input"] == pytest.approx(
        row["cross"][1][1] - row["cross"][0][0]
    )
    layers(other)[1].down.weight.zero_()
    row = exp.track(m, other, 1, panels, cfg, None)["axes"]["if"]
    assert row["status"] == "zero rank" and row["learned"] is None
    assert row["shapley_weights"] is None


@torch.no_grad()
def test_masked_energies_neurons_and_detection(monkeypatch):
    from weight_features import experiments as exp
    from weight_features.data import fixture
    from weight_features.pipeline import tiny_model

    cfg = {
        "axes": ["math"],
        "seed": 5,
        "n": 8,
        "batch": 64,
        "ref": 8,
        "eval": 4,
        "pool_block": 4,
    }
    panels = fixture(cfg)
    model = tiny_model("target", "cpu")
    monkeypatch.setattr(
        exp, "empirical_plant", lambda *args: {"limit": None, "curve": {}}
    )

    def measure():
        return exp.track(model, model, 1, panels, cfg, None)["axes"]["math"]

    before = measure()
    assert before["shapley_weights"] == 0 and before["shapley_input"] == 0
    assert before["learned"] is None and not before["detection_resolved"]
    for s in ("discovery", "replication"):
        panel = panels["content", s]
        for i in torch.where(panel.domains == 1)[0]:
            panel.ids[i][-1] = 4
    after = measure()
    assert before.pop("global_content_ledger") != after.pop("global_content_ledger")
    assert before == after
