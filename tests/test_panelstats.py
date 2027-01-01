"""Alignment, exact panel tests, low-rank contrasts and the eligible top pool."""

import pytest
import torch
import yaml

from weight_features.experiments import achievable_bounds, calibration_support
from weight_features.panelstats import (
    alignment,
    common_grid,
    concept_test,
    grade,
    lagged,
    matched,
    max_t,
    provenance,
    rotation_null,
    shapley_credit,
    verdict,
)
from weight_features.selectivity import Axis
from weight_features.spectral import stiefel
from weight_features.subspaces import (
    factor_trace,
    paired_contrast,
    paired_factors,
    template_halves,
    token_contrast,
    token_factors,
    top_eigen,
)


def generator(seed=0):
    return torch.Generator().manual_seed(seed)


def test_alignment_ignores_scale_and_vanishes_under_rotations():
    rng = generator()
    m = torch.randn(6, 20, generator=rng) * torch.logspace(0, -1, 20)
    a, b = torch.randn(2, 20, 3, generator=rng)
    value = alignment(m, a, b)
    assert torch.allclose(alignment(7 * m, 2 * a, 3 * b), value)
    squares = torch.linalg.svdvals(m.double()).square()[None]
    null = rotation_null(squares, 20, a, b, 4000, generator(1))
    assert null.shape == (4000, 1, 3)
    assert (null.mean(0).abs() < 4 * null.std(0) / 4000**0.5).all()
    # The frame shortcut has the law of a full rotation of the inputs.
    direct = torch.stack(
        [alignment(m @ stiefel(20, 20, rng), a, b) for _ in range(4000)]
    )
    assert torch.allclose(null[:, 0].std(0), direct.std(0), rtol=0.08)


def test_max_t_is_monotone_and_standardizes_each_cell():
    null = torch.randn(999, 4, generator=generator()).double()
    scales = torch.tensor([1.0, 100.0, 1.0, 1.0])
    z, p, top = max_t(torch.tensor([9.0, 100.0, 0.0, 3.5]) * 1.0, null * scales)
    assert p[0] == 1 / 1000 and p[1] > 0.2
    order = z.argsort(descending=True)
    assert (p[order].diff() >= 0).all() and len(top) == 999


def test_credits_add_up_to_the_whole_change():
    nn, on, no, oo = torch.randn(4, 5, generator=generator()).double()
    weights, inputs = shapley_credit(nn, on, no, oo)
    assert torch.allclose(weights + inputs, torch.asinh(nn) - torch.asinh(oo))


FAMILIES = {
    "p1": "pythia",
    "p2": "pythia",
    "p3": "pythia",
    "o1": "olmo",
    "o2": "olmo",
    "s": "smollm3",
}


def panel(signal, points=12):
    rng = generator(3)
    dx = {m: torch.randn(4, points - 1, generator=rng) for m in FAMILIES}
    noise = {m: torch.randn(4, points - 1, generator=rng) for m in FAMILIES}
    return dx, {m: signal * dx[m] + noise[m] for m in FAMILIES}


def test_concept_test_enumerates_assignments_by_family():
    dx, dy = panel(3.0)
    found = concept_test(dx, dy, FAMILIES)
    assert len(matched(dx["s"], dy["s"])) == 24
    assert found["combined"]["permutations"] == 24**3
    assert found["holds_jointly"] and found["combined"]["p"] == 1 / 24**3
    assert set(found["leave_one_family_out"]) == {"pythia", "olmo", "smollm3"}
    assert not concept_test(*panel(0.0), FAMILIES)["holds_jointly"]
    # A trend that all concepts share is removed before the test.
    trend = torch.linspace(0, 50, 11)
    shifted = {m: x + trend for m, x in dy.items()}
    moved = concept_test({m: x + trend for m, x in dx.items()}, shifted, FAMILIES)
    assert moved["combined"]["p"] > found["combined"]["p"]
    with pytest.raises(ValueError, match="same concepts and grid"):
        concept_test(dx, {**dy, "s": dy["s"][:, :-1]}, FAMILIES)


def test_only_a_complete_grid_of_nine_supports_a_conclusion():
    with open("configs/trajectories.yaml") as stream:
        table = yaml.safe_load(stream)
    tiers, models = table["tiers"], table["models"]
    points = {
        m: [row["n"] for row in spec["checkpoints"]] for m, spec in models.items()
    }
    assert len(models) == 6 and all(len(set(x)) == 12 for x in points.values())
    assert set(tiers["A0"]) < set(tiers["A"])
    assert len(common_grid(points, tiers)) == 12
    points["pythia-12b"] = [*tiers["A"], *tiers["C"]]
    # Without tier B, the points of tier C do not count for any model.
    assert common_grid(points, tiers) == sorted(tiers["A"])
    assert (grade(6, True), grade(9, True)) == ("interim", "confirmatory")
    assert grade(12, False) == "interim"
    strong = {"holds_jointly": True, "holds_in_each_model": True}
    assert verdict(strong, "interim") == "interim, no conclusion"
    assert "each" in verdict(strong, "confirmatory")


def test_lags_cut_the_ends():
    x, y = torch.arange(5)[None], torch.arange(5)[None]
    a, b = lagged(x, y, 1)
    assert (a.tolist(), b.tolist()) == ([[0, 1, 2, 3]], [[1, 2, 3, 4]])
    a, b = lagged(x, y, -1)
    assert (a.tolist(), b.tolist()) == ([[1, 2, 3, 4]], [[0, 1, 2, 3]])


def test_provenance_credits_sum_to_one():
    rng = generator()
    steps = [torch.randn(6, 30, generator=rng) for _ in range(3)]
    basis = stiefel(30, 4, rng)
    steps[1] += 5 * torch.randn(6, 4, generator=rng) @ basis.T
    found = provenance(steps, {"a": basis}, rng=rng)["a"]
    rows = found["steps"]
    assert sum(row["credit"] for row in rows) == pytest.approx(1)
    assert max(range(3), key=lambda i: rows[i]["excess"]) == 1
    assert len(found["null_excess"]) == 8


def test_low_rank_factors_reproduce_both_contrasts():
    rng = generator()
    y = torch.randn(120, 7, generator=rng)
    tokens = torch.arange(120) % 6
    mask = torch.rand(120, generator=rng) > 0.5
    p, n = token_factors(y, tokens, mask)
    assert torch.allclose(p.T @ p - n.T @ n, token_contrast(y.double(), tokens, mask))
    templates = torch.arange(30) % 5
    half = template_halves(templates)
    p, n = paired_factors(y, templates, half)
    a, b, c, d = y.double().reshape(-1, 4, 7).unbind(1)
    energy = (0.5 * ((a - b) - (c - d))).square().sum(1).mean()
    expected = paired_contrast(y.double(), templates, half) / energy
    assert torch.allclose(p.T @ p - n.T @ n, expected)
    assert token_factors(torch.ones(120, 7), tokens, mask) is None
    assert factor_trace(None, torch.eye(7)) == 0.0


@pytest.mark.parametrize("rows", [100, 700])
def test_large_contrasts_agree_with_the_dense_solver(rows):
    rng = generator()
    scale = torch.logspace(0, -2, 600).double()
    p, n = torch.randn(2, rows, 600, generator=rng).double() * scale
    values, basis = top_eigen(p, n, 8)
    expected = torch.linalg.eigvalsh(p.T @ p - n.T @ n).flip(0)[:8]
    assert torch.allclose(values, expected, rtol=1e-6)
    assert torch.allclose(basis.T @ basis, torch.eye(8).double(), atol=1e-9)
    assert factor_trace((p, n), basis) == pytest.approx(expected.sum().item())


def test_eligible_pool_ranks_only_discriminative_rows():
    # Token 0 occurs on both sides, token 1 on one side only.
    label = torch.tensor([True] * 10 + [False] * 10 + [True] * 10)
    tokens = torch.tensor([0] * 20 + [1] * 10)
    x = torch.cat([torch.full((10,), 2.0), torch.ones(10), torch.full((10,), 9.0)])
    keep = torch.ones(30, dtype=torch.bool)
    everything = Axis(label, tokens, keep=keep).score(x[:, None], 10)
    axis = Axis(label, tokens, keep=keep, top_pool="eligible")
    found = axis.score(x[:, None], 10)
    # Rows of the one-sided token fill every slot unless they are left out.
    assert not everything.eligible[0] and everything.coverage[0] == 0
    assert found.eligible[0] and found.coverage[0] == 1
    assert found.value[0] == pytest.approx(0.5)
    assert everything.raw[0] == found.raw[0] == 1

    class Sample:
        def axis(self, name, source=None):
            return axis

    assert achievable_bounds([Sample()], [None], "math", 10) == (pytest.approx(0.5),)
    assert calibration_support(axis, 20) and not calibration_support(axis, 21)
    with pytest.raises(ValueError, match="unknown top pool"):
        Axis(label, tokens, top_pool="some")
