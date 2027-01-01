import json

import pytest
import torch
from test_models import tiny

from weight_features.capture import capture
from weight_features.models import layers
from weight_features.selectivity import (
    Axis,
    Scores,
    bh,
    calibrate,
    cross_evaluate,
    detection,
    eligible_nulls,
    kappa,
    panel,
    plant,
    pvalues,
    score_basis,
    step_zero,
    top_weights,
    uniform_distance,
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
    token_contrast,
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


def test_ov_rare_source_is_a_diagnostic_and_still_controls_confounding():
    tokens = torch.arange(24) // 12
    label = torch.arange(24) % 2
    x = label.float()[:, None]
    scores = Axis(label, tokens, torch.arange(24)).score(x, 6)
    assert scores.eligible[0] and scores.coverage[0] == 1
    assert scores.rare_source[0] == 1 and scores.value[0] == 0
    pair = (scores, scores)
    assert calibrate(pair, [pair], [pair]).summary()["status"] == "calibrated"
    # A source that perfectly predicts the label has no within-source contrast.
    confounded = Axis(label, tokens, label).score(x, 6)
    assert confounded.eligible[0] and confounded.value[0] <= 0
    assert confounded.rare_source[0] == 0
    # Each (token, source) occurs only four times. Pooling by source makes
    # every row usable without changing its original rarity.
    source = torch.arange(24) // 4 % 3
    pooled = Axis(label, tokens, source).score(x, 6)
    assert pooled.value[0] == 0.5 and pooled.rare_source[0] == 1
    missing = Axis(label, tokens, torch.full_like(source, -1)).score(x, 6)
    assert missing.value[0] == 0 and missing.rare_source[0] == 1


def test_binary_behavior_and_mentions_only_exchangeability():
    axis = Axis.paired(128)
    null = axis.score(torch.randn(512, 512), 50)
    reference = [(null, null)]
    _, cutoff, _ = eligible_nulls(reference)
    perfect = axis.score(axis.label.float()[:, None], 50)
    assert perfect.value[0] == 1.0 and perfect.stat[0] == 1000.0 > cutoff
    # Vary the interaction magnitude without changing the binary contrast.
    scale = torch.linspace(0.5, 3, 128).repeat_interleave(4)
    assert axis.score((axis.label * scale)[:, None], 50).value[0] == 1.0
    mention = axis.score(torch.tensor([0.0, 0, 0, 1]).repeat(128, 1).view(-1, 1), 50)
    assert not mention.eligible.any() and not mention.value.any()
    for quad in ([1.0, 1, 1, 2], [2.0, 1, 2, 2]):
        biased = axis.score(torch.tensor(quad).repeat(128).view(-1, 1), 50)
        assert (
            not biased.eligible.any()
            and not biased.value.any()
            and not biased.stat.any()
        )
    a, b = (perfect, perfect), (mention, mention)
    first, second = calibrate(a, reference, [b]), calibrate(b, reference, [a])
    assert first.replicated[0] and first.gain == -second.gain == 0.5


def test_shared_behavior_direction_beats_saturated_binary_null():
    from weight_features.experiments import matched_pool, pack, unpack

    d, j, n = 512, 128, 50
    axis = Axis.paired(j)
    mean = torch.randn(d)
    aligned = mean[:, None] / mean.norm()
    haar = torch.nn.functional.normalize(torch.randn(d, 512), dim=0)
    halves = [
        (mean + 0.2 * torch.randn(j, d)).repeat_interleave(4, 0) * axis.label[:, None]
        for _ in range(2)
    ]

    def measure(scale):
        ref = tuple(axis.score(scale * z @ haar, n) for z in halves)
        assert all((s.value[s.eligible] == 1).double().mean() > 0.05 for s in ref)
        cached = unpack(json.loads(json.dumps(pack(ref))))
        background = matched_pool([cached], 1)
        for score, subset in zip(ref, background[0], strict=True):
            torch.testing.assert_close(subset.stat, score.stat[[0, 512]])
        obs = tuple(axis.score(scale * z @ aligned, n) for z in halves)
        pool, _, _ = eligible_nulls([cached])
        ratio = obs[0].stat[0] / pool.square().mean().sqrt()
        assert 0.6 * d**0.5 < ratio < 1.4 * d**0.5
        result = calibrate(obs, [cached], background)
        assert result.p[0] == pytest.approx(1 / (1 + len(pool)))
        assert result.replicated[0] and result.metrics[0] == 0.5
        return result.metrics[0], obs[0].stat[0]

    phi, stat = measure(1.0)
    scaled_phi, scaled_stat = measure(7.5)
    assert scaled_phi == phi and scaled_stat == pytest.approx(stat.item(), rel=2e-6)


def test_behavior_rescaling_one_noise_column_against_fixed_haar_draws():
    rng = torch.Generator().manual_seed(8)
    axis = Axis.paired(128)
    halves = torch.randn(2, 512, 32, generator=rng)
    halves -= halves.mean(1, keepdim=True)
    haar = torch.cat([stiefel(32, 32, rng) for _ in range(16)], dim=1)
    ref = tuple(axis.score(x @ haar, 50) for x in halves)
    evaluation = score_basis(stiefel(32, 32, rng), [(x, axis) for x in halves], 50)
    original = tuple(axis.score(x, 50) for x in halves)
    baseline = calibrate(original, [ref], [evaluation])
    # This noise column clears the replication cutoff but misses discovery.
    j = 28
    assert original[0].eligible[j] and baseline.p[j] > 0.05
    assert original[1].stat[j] > eligible_nulls([ref])[1]
    halves[:, :, j] *= 30
    scaled = tuple(axis.score(x, 50) for x in halves)
    for x, a, b in zip(halves, original, scaled, strict=True):
        torch.testing.assert_close(a.stat, b.stat, atol=1e-7, rtol=1e-5)
        assert torch.equal(b.stat.roll(32), axis.score(-x, 50).stat)
    result = calibrate(scaled, [ref], [evaluation])
    assert torch.equal(result.p, baseline.p)
    assert torch.equal(result.replicated, baseline.replicated)
    assert not result.replicated[j]


def test_behavior_stat_survives_column_chunk_boundary():
    axis = Axis.paired(128)
    x = torch.randn(512, 4097)
    scores = axis.score(x, 50)
    edge = axis.score(x[:, -2:], 50)
    for field in ("stat", "eligible", "value"):
        assert torch.equal(
            getattr(scores, field).view(2, -1)[:, -2:], getattr(edge, field).view(2, -1)
        )


def test_conditional_bh_sparse_and_empty_eligibility():
    ok = torch.arange(102) < 7
    null = Scores(torch.zeros(102, dtype=torch.double), ok, None, None)
    planted = Scores(null.value.clone(), ok, None, None)
    planted.value[0] = 1
    reference = [(null, null)] * 200
    result = calibrate((planted, planted), reference, [(null, null)])
    assert result.p[0] == pytest.approx(1 / 1401)
    assert not bh(result.p).any() and result.replicated[0]
    assert result.metrics.tolist() == pytest.approx(
        [1 / 102, 1 / 102, uniform_distance(result.p[ok]).item(), 7 / 102]
    )
    empty = torch.zeros_like(ok)
    assert not bh(result.p, eligible=empty).any()
    assert uniform_distance(result.p, eligible=empty) == 0
    assert bh(result.p[:0]).numel() == 0 and uniform_distance(result.p[:0]) == 0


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
    ref, _, _ = eligible_nulls(reference)
    p = pvalues(evals[0][0], ref)
    assert torch.equal(p, results[0].p)
    scaled = p * (1 + len(ref))
    torch.testing.assert_close(scaled, scaled.round())
    adjusted = step_zero({"axis": results}, draws=500)
    assert all(0 < p <= 1 for p in adjusted.values())
    assert set(adjusted) == {"axis/gain", "axis/share", "axis/uniform", "axis/eligible"}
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
    data = []
    for _ in range(2):
        z = torch.randn(192, 24)
        z[:, 0] = a.label.float() + 0.2 * z[:, 0]
        data.append((z, a))
    curve, limit = detection(v, sig, data, 60, 45, repeats=4, seed=14)
    assert limit is not None and curve[1.0] >= 0.8


def test_calibration_split_and_token_ridge(monkeypatch):
    from weight_features import experiments as exp
    from weight_features.data import Panel

    cal = Panel([[i] for i in range(16)], templates=torch.tensor([8, 1, 8, 1]))
    fit, val = exp.split_calibration(cal)
    assert fit.templates.tolist() == [1, 1] and val.templates.tolist() == [8, 8]
    assert fit.ids == cal.ids[4:8] + cal.ids[12:]
    cal.templates.zero_()
    assert all(not p.ids for p in exp.split_calibration(cal))

    # Later tokens are one-sided. Their means contaminate only coordinate 0.
    domains = torch.tensor([0, 2] * 3 + [0, 0, 1, 2, 2])
    ids = [[i, int(i >= 12) + int(i >= 18)] for i in range(22)]
    cal = Panel(ids, domains.repeat_interleave(2))
    fit, val = exp.split_calibration(cal)
    assert fit.ids == cal.ids[::2] and val.ids == cal.ids[1::2]
    z = torch.tensor(
        [[1.0, 1.0], [-1.0, -1.0]] * 3 + [[5, 0], [5, 0], [0, 1000]] + [[5, 0]] * 2
    )

    def project(*args, moments):
        assert args[2] is fit
        moments(0, z[:5])
        moments(5, z[5:])

    monkeypatch.setattr(exp, "project", project)
    signal = exp.fit_signal(None, None, torch.eye(2), fit, "math", {}, None)
    assert 0 < signal[0] < 0.02 and signal[1] == 3


def test_calibration_clusters_join_templates_and_balance_domains():
    from weight_features.data import Panel
    from weight_features.experiments import split_calibration

    panel = Panel(
        [[i] for i in range(32)],
        templates=torch.arange(8) % 4,
        clusters=torch.tensor([0, 1, 0, 1, 2, 3, 4, 5]),
    )
    fit, val = split_calibration(panel)
    assert len(fit.ids) == len(val.ids) == 16
    assert set(fit.templates.tolist()).isdisjoint(val.templates.tolist())
    assert set(fit.clusters.tolist()).isdisjoint(val.clusters.tolist())
    panel.clusters[4:6] = 7
    assert all(not p.ids for p in split_calibration(panel))

    panel = Panel(
        [[i] for i in range(32)],
        domains=torch.arange(4).repeat_interleave(8),
        clusters=torch.arange(16).repeat_interleave(2),
    )
    fit, val = split_calibration(panel)
    assert set(fit.clusters.tolist()).isdisjoint(val.clusters.tolist())
    assert fit.domains.bincount().tolist() == val.domains.bincount().tolist() == [4] * 4


def test_heldout_detector_needs_positive_firing_and_matched_sources():
    from weight_features.experiments import validate_signal

    axis = Axis.paired(12)
    negative = axis.label.float()[:, None] - 2
    for n in (24, 50):
        assert not validate_signal(axis, negative, n, 7)[0]
    mention = torch.tensor([1.0, 1, 1, 2]).repeat(12).view(-1, 1)
    assert not validate_signal(axis, mention, 12, 7)[0]
    labels, tokens = torch.arange(96) % 2, torch.zeros(96, dtype=torch.long)
    x = labels.float()[:, None]
    assert not validate_signal(Axis(labels, tokens, labels), x, 24, 7)[0]
    axis = Axis(labels, tokens, torch.arange(96) // 12)
    valid, score, p = validate_signal(axis, x, 24, 7)
    assert valid and score == 0.5 and p == 1 / 201


def test_calibration_support_matches_positive_mass_and_coverage():
    from weight_features.experiments import calibration_support

    assert not calibration_support(Axis.paired(24), 50)
    assert calibration_support(Axis.paired(25), 50)
    labels = torch.arange(60) % 2
    tokens = torch.arange(60)
    tokens[:6] = 0
    assert not calibration_support(Axis(labels, tokens), 50)
    common = torch.zeros_like(tokens)
    assert not calibration_support(Axis(labels, common, tokens), 13)
    assert calibration_support(Axis(labels, common, tokens), 12)


def test_behavior_ceiling_when_every_positive_cell_is_needed():
    from weight_features.data import Panel
    from weight_features.experiments import achievable_bounds, estimator_plant

    panel = Panel([[1]] * 100)
    axis = panel.axis("if")
    scores = axis.score(axis.label.float()[:, None].expand(-1, 20), 50)
    assert achievable_bounds([panel] * 2, [None] * 2, "if", 50) == (1000, 1000)
    result = estimator_plant(
        [panel] * 2,
        [None] * 2,
        "if",
        2,
        50,
        7,
        ref_draws=20,
        actual_refs=[(scores, scores)],
    )
    assert result["status"] == "null_at_ceiling" and result["limit"] is None


def test_cluster_permutations_switch_to_sampling_above_eight_claims():
    from weight_features.experiments import validate_signal

    for count in (8, 9):
        clusters = (torch.arange(count) * 10).repeat(8)
        axis = Axis.paired(len(clusters))
        valid, _, p = validate_signal(
            axis, axis.label.float()[:, None], 24, 7, clusters
        )
        if count == 8:
            assert valid and p == 1 / 256
        else:
            swaps = torch.randint(
                2, (count, 200), generator=torch.Generator().manual_seed(7)
            )
            assert p == (1 + int((swaps.sum(0) == 0).sum())) / 201


def test_ov_validation_keeps_rare_token_source_cells_intact():
    from weight_features.experiments import validate_signal

    rows = torch.arange(12 * 12 * 4)
    tokens, sources = rows // 48, rows // 4 % 12
    x = (tokens < 6).float() + (sources < 6).float()
    labels = rows % 4 < torch.where(x == 2, 3, 1)
    axis = Axis(labels, tokens, sources)
    assert axis.content_strata()[3].all()
    valid, score, p = validate_signal(axis, x[:, None], 50, 7)
    assert score > 0 and not valid and p == 1.0


def test_content_validation_permutations_keep_document_clusters_intact():
    from weight_features.experiments import validate_signal

    clusters = torch.arange(2).repeat_interleave(32)
    axis = Axis(clusters, torch.zeros_like(clusters))
    x = clusters.float()[:, None]
    assert validate_signal(axis, x, 24, 7)[0]
    assert not validate_signal(axis, x, 24, 7, clusters)[0]


@pytest.mark.parametrize("confounded", ["fit", "validation"])
def test_ov_fit_removes_source_means_and_requires_both_halves(monkeypatch, confounded):
    from weight_features import experiments as exp
    from weight_features.data import Panel

    domains = torch.tensor([0, 0, 2, 2] * 12)
    cal = Panel([[i, 1] for i in range(len(domains))], domains)
    fit, _ = exp.split_calibration(cal)
    bad = None

    def project(model, layer, sample, basis, cfg, head, *, moments=None):
        label = (sample.domains == 0).long()
        side = "fit" if sample.ids[0][0] == 0 else "validation"
        source = label if bad == side else torch.arange(len(label)) // 12
        rows = torch.stack((label + 10 * source, label), dim=1).float()
        if moments:
            moments(0, rows)
        return rows @ basis, source

    monkeypatch.setattr(exp, "project", project)
    cfg = {"n": 6, "batch": 64}
    signal = exp.fit_signal(None, None, torch.eye(2), fit, "math", cfg, 0)
    assert 0 < signal[0] < 0.1 and signal[1] == 6
    bad = confounded
    result = exp.empirical_plant(
        None, None, svd(torch.eye(2)), cal, "math", [], [], [], cfg, 7, head=0
    )
    assert result["status"] == "insufficient_calibration"


def test_empirical_plant_requires_heldout_separation(monkeypatch):
    from weight_features import experiments as exp
    from weight_features.data import Panel

    cal = Panel([[i] for i in range(192)], templates=torch.arange(48) % 2)
    samples = [Panel([[s, i] for i in range(192)]) for s in range(2)]
    axis = Axis.paired(48)
    spec = svd(torch.eye(16))
    z = [torch.randn(192, 16) for _ in samples]
    for rows in z:
        rows[:, 0] += 4 * axis.label
    observed = [(rows @ spec.v, None) for rows in z]
    refs = [tuple(axis.score(torch.randn(192, 256), 24) for _ in samples)]
    validation_sign = 1

    def project(model, layer, panel, basis, cfg, head, *, moments=None):
        if panel.templates is None:
            return z[samples.index(panel)] @ basis, None
        rows = torch.zeros(len(panel.ids), 16)
        rows[:, 0] = panel.axis("if").label
        if moments:
            assert (panel.templates == 0).all()
            moments(0, rows)
        else:
            assert (panel.templates == 1).all()
            rows *= validation_sign
        return rows @ basis, None

    monkeypatch.setattr(exp, "project", project)

    def run():
        cfg = {"n": 24, "batch": 64}
        return exp.empirical_plant(
            None, None, spec, cal, "if", samples, observed, refs, cfg, 3
        )

    positive = run()
    assert positive["separable"] and positive["val_p"] <= 0.01
    assert positive["status"] == "resolved" and positive["curve"]["1.0"] == 1
    # Each half contains three independent claims under eight personas each.
    cal.clusters = torch.arange(48) % 6
    clustered = run()
    assert clustered["status"] == "not_separable" and clustered["val_p"] == 1 / 8
    validation_sign = -1
    negative = run()
    assert negative["status"] == "not_separable" and negative["val_score"] == 0
    assert (
        not negative["separable"]
        and negative["limit"] is None
        and not negative["curve"]
    )


def test_estimator_plant_needs_positive_support_in_both_ov_strata():
    from weight_features.data import fixture
    from weight_features.experiments import estimator_plant

    panels = fixture({"axes": ["math"], "seed": 7})
    samples = [panels["content", s] for s in ("discovery", "replication")]
    count = len(samples[0].ids)
    common = torch.zeros(count, dtype=torch.long)
    refs = [
        tuple(
            p.axis("math", common).score(torch.randn(count, 120), 24) for p in samples
        )
    ]

    def run(src, draws=40):
        return estimator_plant(
            samples, [common, src], "math", 3, 24, 11, ref_draws=draws, actual_refs=refs
        )

    result = run(common)
    assert result == run(common) and result["limit"] is not None
    assert result["curve"]["1.0"] >= 0.8 and result["curve"]["0.0"] < 0.05
    assert run(torch.arange(count)) == {
        "status": "null_at_ceiling",
        "limit": None,
        "curve": {},
    }
    assert run(common, draws=1)["limit"] is None
    for score in refs[0]:
        before = score.eligible.clone()
        score.eligible[19:] = False
        assert run(common)["limit"] is None
        score.eligible.copy_(before)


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
    # Half of the sum over the four signed versions, multiplied across halves.
    assert c[0, 0] == 4 and c.count_nonzero() == 1
    one = torch.tensor([[1.0], [0.0], [0.0], [0.0]]).repeat(2, 1)
    assert paired_contrast(one, torch.zeros(2), torch.arange(2)).item() == 0.25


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
        experiments, "rotation", lambda _, c: seen.append(c) or torch.eye(3)
    )
    p = Panel([[1]] * 12, templates=torch.zeros(3, dtype=torch.long))
    experiments.rotation_score([p, p], [(x, None)] * 2, "risk", 4)
    # Half the interaction of each item, crossed between the halves of a template.
    e = torch.tensor([0.0, 4.0, 3.0])
    torch.testing.assert_close(seen[0], torch.outer(e, e))
    # Every template needs both halves. Otherwise there is no contrast to fit.
    p.templates = torch.arange(3)
    assert experiments.rotation_score([p, p], [(x, None)] * 2, "risk", 4) is None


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
    actual = token_contrast(torch.stack(xs), torch.tensor(ts), torch.tensor(ds) == 0)
    torch.testing.assert_close(actual, torch.zeros(2, 2), atol=1e-6, rtol=0)


def test_eligible_null_pool_cutoff_and_empty_decision():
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
    result = calibrate(observed, ref, empty)
    assert result.decided and result.selected
    assert result.eligibility["evaluation"]["discovery"] == 0
    for a, b in [(19, 20), (20, 19), (1, 1)]:
        sparse = [(scores([0.0] * 40, a), scores([0.0] * 40, b))]
        result = calibrate(observed, sparse, ref)
        assert (
            not result.decided and result.gain is None and not result.replicated.any()
        )


def test_step_zero_single_layer_has_exact_evaluation_resolution():
    from weight_features.selectivity import Calibration

    observed = torch.tensor([0.0, 0.0, 0.4, 0.5], dtype=torch.double)
    null = observed.repeat(200, 1)
    null[:, 2] = torch.linspace(0.1, 0.3, 200)
    result = Calibration(observed, null, None, None, None)
    for draws in (3, 10000):
        p = step_zero({"risk": [result]}, draws=draws, raw=True)
        assert p["risk/uniform"] == 1 / 201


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
        torch.tensor([2.0, 1.0, 3.0, 0.0]), torch.randn(20, 4), None, None, None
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
    cfg = {"axes": ["math"], "seed": 7, "batch": 384}
    p = fixture(cfg)["content", "replication"]
    report = experiments.shift(old, new, 0, p, cfg, "mlp")
    args = next(p.batches(384, "cpu"))
    _, z = experiments.replay(old, a, *args, "mlp")
    y = a.down(z)
    rho = ((2 * y).square().mean(-1, keepdim=True) + b.mlp_post.variance_epsilon).sqrt()
    delta = b.mlp_post(2 * y) - a.mlp_post(y)
    truth = ((y * b.mlp_post.weight / rho) * delta).sum(-1).mean()
    assert report["orderings"][0]["routed"] == pytest.approx(truth.item(), abs=1e-11)
    assert report["layer_reuse"] is False and "reuse" not in report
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
    cfg = {"axes": ["math"], "seed": 7, "batch": 384}
    p = fixture(cfg)["content", "replication"]
    report = experiments.shift(old, new, 0, p, cfg, "mlp")
    assert report["orderings"][0]["write"] == pytest.approx(32)
    _, z = experiments.replay(old, a, *next(p.batches(384, "cpu")), "mlp")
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
        "ref": 40,
        "eval": 5,
        "pool_block": 3,
    }
    panels = fixture(cfg)
    m = tiny_model("parent", "cpu")
    other = copy.deepcopy(m)
    layers(other)[1].down.weight[:, 0].add_(0.01)
    ranks = []

    def check(pair, reference, evaluation, *, bounds):
        size = len(pair[0].value)
        ranks.append(size)
        assert all(len(s.value) == size for p in evaluation for s in p)
        assert all(len(s.value) == 6 for p in reference for s in p)
        return calibrate(pair, reference, evaluation, bounds=bounds)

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
        "n": 24,
        "batch": 64,
        "ref": 8,
        "eval": 4,
        "pool_block": 4,
    }
    panels = fixture(cfg)
    model = tiny_model("target", "cpu")
    monkeypatch.setattr(
        exp, "empirical_plant", lambda *args, **_: {"limit": None, "curve": {}}
    )

    def measure():
        return exp.track(model, model, 1, panels, cfg, None)["axes"]["math"]

    before = measure()
    assert before["shapley_weights"] == 0 and before["shapley_input"] == 0
    assert before["weight_gain_delta"] == 0
    assert before["learned"] is None and not before["detection_resolved"]
    for s in ("discovery", "replication"):
        panel = panels["content", s]
        for i in torch.where(panel.domains == 1)[0]:
            panel.ids[i][-1] = 4
    after = measure()
    assert before.pop("global_content_ledger") != after.pop("global_content_ledger")
    assert before == after


def shift_row(routed, write, *, span=0.0, energy=1.0, projected=0.5, parent=1.0):
    order = {"routed": routed, "write": write, "norm": 0.0, "total": routed + write}
    return {
        "max_error": 0.0,
        "sums": {
            "count": 10,
            "parent": {"projected": projected, "energy": parent},
            "orderings": [{**order, "span": span, "energy": energy}] * 4,
        },
    }


def test_reuse_is_decided_on_sums_over_layers():
    from weight_features.experiments import reuse_summary, stage_shift

    # The first layer routes inside the parent span, the second only writes.
    small = shift_row(2.0, 1.0, span=0.9)
    large = shift_row(1.0, 50.0, span=0.0, energy=9.0)
    assert reuse_summary(small["sums"])["reuse"]
    stage = stage_shift([small, large])
    assert not stage["reuse"]
    assert stage["orderings"][0]["routed"] == pytest.approx(0.3)
    assert stage["orderings"][0]["write"] == pytest.approx(5.1)
    # A ratio of sums, not the mean of 0.9 and 0.
    assert stage["orderings"][0]["parent_span"] == pytest.approx(0.09)
    assert stage["parent_span"] == pytest.approx(0.5)
    # A layer that fails alone does not decide against the stage.
    weak = shift_row(1.0, 2.0, span=0.1, projected=0.05, parent=0.1)
    assert not reuse_summary(weak["sums"])["reuse"]
    strong = shift_row(90.0, 1.0, span=9.0, energy=10.0)
    assert stage_shift([strong, weak])["reuse"]
    assert stage_shift([small]) == {
        "max_error": 0.0,
        **reuse_summary(small["sums"]),
        "sums": small["sums"],
    }
    short = shift_row(1.0, 1.0)
    short["sums"]["count"] = 9
    with pytest.raises(ValueError, match="same prefixes"):
        stage_shift([small, short])


def test_a_side_without_variation_has_no_component():
    """The normalized zero of one side used to leave the other side alone."""
    y = torch.zeros(20, 4, dtype=torch.double)
    y[10:] = torch.randn(10, 4, dtype=torch.double)
    y += 3
    tokens, positive = torch.zeros(20, dtype=torch.long), torch.arange(20) >= 10
    for mask in (positive, ~positive):
        constant = y.clone()
        if not mask[-1]:
            # The background mean absorbs variation, so repeat single rows.
            constant[:10] = constant[10:].mean(0)
        assert not token_contrast(constant, tokens, mask).any()
    rounded = y.float()
    rounded[:10] += 1e-6 * torch.randn(10, 4)
    assert not token_contrast(rounded.double(), tokens, positive).any()
    y[:10] += torch.randn(10, 4, dtype=torch.double)
    assert token_contrast(y, tokens, positive).any()
    spec = svd(torch.randn(8, 4), k=4)
    nothing = torch.zeros(4, 4, dtype=torch.double)
    assert fit(spec, nothing, torch.zeros(5, 4)).q.size(1) == 0
