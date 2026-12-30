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
    shifts = torch.randn(40, 24).repeat_interleave(4, dim=0)
    assert torch.equal(axis.score(z, 5).value, axis.score(z + shifts, 5).value)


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
