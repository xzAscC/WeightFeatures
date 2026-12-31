"""Offline v6 measurements and six-model guards."""

import json
from pathlib import Path

import pytest
import torch
import yaml
from test_models import tiny

from weight_features import experiments, pipeline
from weight_features.data import CONTENT, fixture
from weight_features.interventions import certify
from weight_features.panelstats import common_grid
from weight_features.readout import ridge_readout, ridge_weights
from weight_features.routing import routing_profile, shares, shift_layers
from weight_features.selectivity import Axis
from weight_features.trace import adjusted, haar_gate, schedule, select_points
from weight_features.trajectories import panel_tests

TINY = Path("configs/tiny.yaml")


def test_eligible_ranking_background_and_counts():
    label = torch.tensor([True] * 10 + [False] * 30 + [True] * 15)
    axis = Axis(
        label,
        torch.tensor([1] * 40 + [2] * 15),
        keep=torch.ones(55, dtype=torch.bool),
        top_pool="eligible",
    )
    x = torch.rand(55, 1000)
    y = axis.score(x, 10)
    counts = axis.counts(y, 10)
    assert counts["n_total"] == 55 and counts["n_eligible"] == 40
    assert counts["n_selected"][:1000] == [10] * 1000
    assert counts["background_frequency"] == 0.25
    assert abs(y.value[:1000].mean()) < 0.02
    cfg = {**pipeline.configure(TINY), "top_pool": "eligible"}
    assert fixture(cfg)["content", "discovery"].axis("math").top_pool == "eligible"


@pytest.mark.parametrize("shape", [(7, 13), (30, 7)])
def test_ridge_scaled_inverse(shape):
    x = torch.randn(shape, dtype=torch.double)
    x -= x.mean(0)
    cov = x.T @ x / len(x)
    y = torch.randn(len(x), dtype=torch.double)
    torch.testing.assert_close(
        ridge_weights(x, y, [0.1])[:, 0],
        torch.linalg.solve(
            cov + 0.1 * cov.diagonal().mean() * torch.eye(shape[1], dtype=x.dtype),
            x.T @ y,
        ),
    )


def test_ridge_has_no_heldout_selection():
    axis = Axis.paired(80)
    x = torch.randn(320, 10)
    a = ridge_readout(x, x, axis, axis)
    b = ridge_readout(x, -x, axis, axis)
    assert a["lambda"] == b["lambda"] and a["cv"] == b["cv"]
    assert len(a["T_f"]) == 5 and a["ridge"] == -b["ridge"]
    assert ridge_readout(x[:, :0], x[:, :0], axis, axis) is None


def test_calibration_requires_uniformity_and_preserves_other_conditions():
    assert haar_gate([0.1, 0.4, 0.7, 0.9], 999)["passed"]
    assert not haar_gate([0.001] * 20, 999)["passed"]
    assert not haar_gate([0.5], 12)["passed"]
    opts = {
        "evaluation_tier": "full_benchmark",
        "full_layer_coverage": True,
        "control_draws": 40,
        "synthetic_haar_certified": True,
    }
    found = {"claim": "selective", "passes": True}
    assert not certify(found, data_verified=True, **opts)["passes"]
    opts.update(step_zero_certified=True, step_zero_alignment_certified=True)
    assert certify(found, data_verified=True, **opts)["passes"]
    assert not certify(found, **opts)["passes"]
    perm = torch.randn(99, 2, dtype=torch.double)
    p = adjusted(torch.tensor([100.0, 100.0], dtype=torch.double), perm, perm * 0)
    assert p.tolist() == [1, 1]


@pytest.mark.parametrize("kind", ["gpt_neox", "olmo2", "olmo3", "smollm3"])
@torch.no_grad()
def test_replay_is_local_and_agrees_with_legacy(kind):
    cfg = {**pipeline.configure(TINY), "axes": ["math"], "batch": 384}
    panels = fixture(cfg)
    left, right = tiny(kind, 2), tiny(kind, 2)
    expected = experiments.shift(
        left, right, 1, panels["content", "replication"], cfg, "mlp"
    )
    calls = []
    handles = [
        m.base_model.register_forward_hook(lambda *args: calls.append(1))
        for m in (left, right)
    ]
    try:
        rows = shift_layers(
            left, right, [0, 1], panels, cfg, "all", "cpu", lambda key, fn: fn()
        )
    finally:
        for h in handles:
            h.remove()
    assert len(calls) == 4
    assert set(rows) == {"0/down", "0/o_proj", "1/down", "1/o_proj"}
    for a, b in zip(expected["orderings"], rows["1/down"]["orderings"], strict=True):
        assert a == pytest.approx(b, abs=1e-4)
    assert expected["energies"] == pytest.approx(rows["1/down"]["energies"], abs=1e-4)
    for r in rows.values():
        assert r["max_error"] < 1e-4
        for found in r["cross_fitted"].values():
            if found["shares"]:
                assert sum(found["shares"].values()) == pytest.approx(1)


def test_shares_signed_and_zero_energy_excluded():
    mu = torch.tensor([[1.0, 0.0], [-0.25, 0.0], [0.1, 0.0]])
    row = shares(mu, mu)
    assert row["shares"]["write"] < 0 and sum(row["shares"].values()) == pytest.approx(
        1
    )
    assert shares(mu, -mu)["status"] == "no_measurable_change"
    x = torch.randn(8, 20)
    x[0] = 0
    r = routing_profile(x, torch.arange(1, 21), Axis.paired(2))
    for v in r.values():
        assert v["zero_energy"] == 1 and sum(v["centered"][:10]) == pytest.approx(
            0, abs=1e-6
        )
        assert sum(v["share"][-2:]) == pytest.approx(1)


def test_tiers_and_intersection_guard():
    cfg = schedule()
    spec = cfg["models"]["smollm3-3b"]
    assert select_points(spec, cfg["tiers"], step=40000)[0]["n"] == 1
    with pytest.raises(ValueError):
        select_points(spec, cfg["tiers"], step=0)
    points = {
        name: [p["n"] for p in s["checkpoints"]] for name, s in cfg["models"].items()
    }
    points["smollm3-3b"] = [1, 12, 86]
    assert common_grid(points, cfg["tiers"]) == [1, 12, 86]
    families = {name: s["family"] for name, s in cfg["models"].items()}
    models = {}
    for name in families:
        y = torch.randn(4, 9)
        models[name] = {
            "axes": list(CONTENT),
            "Y": dict(zip(CONTENT, y.tolist(), strict=True)),
            "credits": {
                k: y.diff().tolist() for k in ("weight", "input", "fixed_86", "placebo")
            },
        }
    tests = panel_tests(models, families, list(range(9)))
    assert len(tests) == 6 and tests["weight"]["combined"]["permutations"] == 13824
    assert tests["weight"]["intersection_union_p"] == 1 / 24
    models.pop(name)
    with pytest.raises(ValueError, match="six models"):
        panel_tests(models, families, list(range(9)))


def test_trace_and_analysis_cli(tmp_path, imports, capsys):
    cfg = {
        **pipeline.configure(TINY),
        "axes": list(CONTENT),
        "rotation_draws": 12,
        "permutation_draws": 10,
    }
    path = tmp_path / "tiny.yaml"
    path.write_text(yaml.safe_dump(cfg))
    flags = ["--config", str(path), "--output", str(tmp_path)]
    with pytest.raises(ValueError, match="six models"):
        pipeline.main(["analyze-trajectories", *flags])
    imports.clear()
    for model in schedule()["models"]:
        pipeline.main(["trace", *flags, "--model", model, "--tier", "A0"])
        capsys.readouterr()
    assert imports <= pipeline.CODE_SCOPE["trace"]
    row = json.loads((tmp_path / "trace/pythia-70m/1.json").read_text())["result"]
    assert set(row["sites"]) == {"0/o_proj", "1/o_proj", "1/down"}
    axis = row["sites"]["1/down"]["axes"]["math"]
    a = axis["A"]
    assert a["full"] == pytest.approx(a["leading"] + a["subleading"])
    assert axis["p"][0] == max(axis["p_perm"][0], axis["p_rot"][0])
    assert "read_nullspace" in axis["readout"]
    pipeline.main(
        ["analyze-trajectories", *flags, "--model", "pythia-70m", "--device", "cpu"]
    )
    part = json.loads(capsys.readouterr().out)
    assert Path(part["path"]).is_file()
    pipeline.main(["analyze-trajectories", *flags])
    assert imports <= pipeline.CODE_SCOPE["analyze-trajectories"]
    report = json.loads(capsys.readouterr().out)["result"]
    assert report["models"]["pythia-70m"] == part["result"]
    assert report["T"] == 3 and not report["tests"]
    assert report["models"]["pythia-2.8b"]["lineage_mismatch_pre_vs_post"]
    assert len(report["joint_provenance_models"]) == 5
    assert report["models"]["smollm3-3b"]["step_zero_alignment"] is None
    assert report["models"]["olmo3-7b"]["step_zero_alignment"]
