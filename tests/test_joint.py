"""Edits of several layers, shared-base transplants and their energy match."""

import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml
from test_models import tiny

from weight_features import causal, interventions, joint, pipeline
from weight_features.causal import pack_tensor, unpack_tensor
from weight_features.data import CONTENT, GUARDS, SPLITS, fixture
from weight_features.interventions import (
    Reads,
    dissociation,
    dose_energy,
    guard,
    matches,
    sequential,
    triad,
    write,
    write_energy,
)
from weight_features.models import layers
from weight_features.pipeline import main, shard, tiny_model
from weight_features.spectral import svd
from weight_features.subspaces import Component

CONFIG = Path("configs/tiny.yaml")


def config(**changes):
    cfg = yaml.safe_load(CONFIG.read_text())
    return {**cfg, "controls": 2, "bootstraps": 16, "eval": 20, **changes}


def gate_score(model, **kwargs):
    return causal.fixture_score(model, gate=True, **kwargs)


def frozen(columns):
    """Replace the D1 fit by fixed left singular columns for each row."""

    def fit_layer(target, index, spec, panels, name, cfg, save, *, keep):
        q = spec.u[:, columns[name]]
        comp = Component(q, q.T @ spec.matrix, 1.0)
        rank, k = q.size(1), len(spec.s)
        null = [[0.0] * rank for _ in range(20)]
        result = {
            "info": {
                "rank": rank,
                "validated": True,
                "current_validated": True,
                "p": 0.01,
            },
            "component": joint.pack_component(comp),
            "current": {
                "b": pack_tensor(torch.eye(k, dtype=torch.double)),
                "null": null,
            },
        }
        if keep:
            basis = pack_tensor(torch.eye(k, dtype=torch.double)[:, :rank])
            result["bases"] = [basis] * 20
        return result

    return fit_layer


def endpoint(model, key="target", **options):
    return joint.Endpoint(key, lambda: model, **options)


def run(parent, targets, indices, cfg, **options):
    options.setdefault("gate_score", gate_score)
    score = options.pop("score", causal.fixture_score)
    return joint.intervene_layers(
        parent, targets, indices, fixture(cfg), cfg, score, **options
    )


@pytest.fixture
def pair():
    with torch.no_grad():
        yield tiny_model("parent", "cpu"), tiny_model("target", "cpu")


@torch.no_grad()
def test_one_joint_layer_reproduces_the_single_layer_path(monkeypatch, pair):
    cfg = config()
    columns = {name: [i] for i, name in enumerate(cfg["triad"])}
    monkeypatch.setattr(joint, "fit_layer", frozen(columns))

    def component(model, index, spec, panels, name, cfg, *, save):
        q = spec.u[:, columns[name]]
        info = {"rank": 1, "validated": True, "p": 0.01}
        return Component(q, q.T @ spec.matrix, 1.0), info

    monkeypatch.setattr(causal, "component", component)
    parent, current = pair
    single = causal.intervene(
        parent,
        current,
        1,
        fixture(cfg),
        cfg,
        causal.fixture_score,
        gate_score=gate_score,
    )
    targets = dict.fromkeys(cfg["triad"], endpoint(current))
    result = run(parent, targets, [1], cfg)
    for name in cfg["triad"]:
        a, b = single["dose"][name], result["dose"][name]
        assert b["layers"] == [1]
        assert b["beta"]["1"] == pytest.approx(a["beta"], rel=1e-4)
        assert b["energy"]["1"] == pytest.approx(a["energy"], rel=1e-3)
        assert single["fit"][name]["layer_gate_delta"] == pytest.approx(
            result["fit"]["1"][name]["layer_gate_delta"], abs=1e-7
        )
        for x, y in zip(a["curve"], b["curve"], strict=True):
            assert x["beta"] == y["dose"] == y["beta"]["1"]
            for c, d in zip(x["controls"], y["controls"], strict=True):
                assert (c["space"], c["draw"]) == (d["space"], d["draw"])
                # Without a norm one edited layer needs exactly the same dose.
                assert d["layers"]["1"]["scale"] == pytest.approx(x["beta"], rel=1e-4)
            for col, cell in x["scores"].items():
                for space, stats in cell.items():
                    for key, value in stats.items():
                        found = y["scores"][col][space][key]
                        assert found == pytest.approx(value, abs=1e-6)
    assert result["triad"]["passes"] == single["triad"]["passes"]
    assert result["decision"] == single["decision"]
    for name, row in result["unpruned"].items():
        other = single["unpruned"][name]
        assert row["layers"] == other["layers"] == [1]
        assert row["doses"]["1"] == pytest.approx(other["doses"]["1"], rel=1e-4)
        assert set(row["cells"]) == {*cfg["triad"], "fluency", "code", *GUARDS}
        for col, cell in row["cells"].items():
            for key, value in cell.items():
                assert value == pytest.approx(other["cells"][col][key], abs=1e-6)


def last_outputs(model, index, panel, edits, sign):
    """Independent replay: the edited write of one layer before its own edit."""
    blocks = layers(model)
    seen = []

    def hook(module, args, out):
        seen.append(
            (args[0][torch.arange(len(out)), -1], out[torch.arange(len(out)), -1])
        )

    ids = torch.tensor(panel.ids)
    handles = [blocks[index].down.register_forward_hook(hook)]
    for layer, comp, beta in edits:

        def change(module, args, out, comp=comp, beta=beta):
            return out + sign * beta * (args[0] @ comp.matrix.T)

        handles.append(blocks[layer].down.register_forward_hook(change))
    try:
        model(ids, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    return seen[0]


@torch.no_grad()
@pytest.mark.parametrize("mode", ["ablate", "rollback", "transplant"])
def test_two_layers_match_energy_in_their_own_edited_models(monkeypatch, pair, mode):
    cfg = config(triad=["qa"], beta_grid=[0.0, 0.5, 1.0])
    monkeypatch.setattr(joint, "svd", lambda w: svd(w, k=12))
    monkeypatch.setattr(joint, "fit_layer", frozen({"qa": [0, 1]}))
    monkeypatch.setattr(joint, "parent_check", accepted)
    monkeypatch.setattr(
        joint,
        "group_gate",
        lambda *a, **kw: {"eligible": dict.fromkeys(["qa", "fluency", "code"], True)},
    )
    parent, current = pair
    for model in pair:
        # Make the first layer matter for the inputs of the second one.
        layers(model)[0].down.weight.mul_(20)
    current.gpt_neox.layers[0].mlp.dense_4h_to_h.weight.add_(
        0.3 * torch.randn(32, 48, generator=torch.Generator().manual_seed(1))
    )
    sign = 1 if mode == "transplant" else -1
    counts = iter(range(1000))

    def gate(model):
        # Every edit helps by construction, so only the energies are tested.
        return {"qa": torch.tensor([0.5 + sign * next(counts) * 1e-3])}

    recorded = []
    real = joint.score_control

    def spy(model, blocks, chosen, *args, **kwargs):
        result = real(model, blocks, chosen, *args, **kwargs)
        recorded.append((chosen, result["layers"]))
        return result

    monkeypatch.setattr(joint, "score_control", spy)
    before = causal.fixture_score(parent)["qa"], causal.fixture_score(current)["qa"]
    result = run(
        parent,
        {"qa": endpoint(current)},
        [0, 1],
        cfg,
        mode=mode,
        row_gates={"qa": gate},
        score=lambda m: causal.fixture_score(m, names=("qa", "fluency", "code")),
        guards=(),
    )
    row = result["dose"]["qa"]
    assert row["layers"] == [0, 1] and set(row["beta"]) == {"0", "1"}
    assert result["partial"]["qa"]["qa"].keys() == {"full", "within"}
    # All hooks are gone and neither checkpoint was changed.
    after = causal.fixture_score(parent)["qa"], causal.fixture_score(current)["qa"]
    assert all(torch.equal(a, b) for a, b in zip(before, after, strict=True))

    model = parent if mode == "transplant" else current
    panel = causal.calibration_panel(fixture(cfg), "qa")
    comps = {}
    for index in (0, 1):
        new, old = [layers(m)[index].W_down for m in (current, parent)]
        spec = svd(new if mode == "ablate" else new - old, k=12)
        q = spec.u[:, :2]
        comps[index] = Component(q, q.T @ spec.matrix, 1.0)
    for point in row["curve"][1:]:
        beta = point["dose"]
        edits = [(i, comps[i], beta) for i in (0, 1)]
        for index in (0, 1):
            z, _ = last_outputs(model, index, panel, edits, sign)
            expected = (beta * (z @ comps[index].matrix.T)).square().sum(1).mean()
            assert point["energy"][str(index)] == pytest.approx(
                expected.item(), rel=1e-3
            )
        differ = []
        for control in point["controls"]:
            assert control["matched"]
            first, second = control["layers"]["0"], control["layers"]["1"]
            assert first["scale"] == pytest.approx(beta, rel=1e-5)
            differ.append(abs(second["scale"] / beta - 1))
            for index, found in (("0", first), ("1", second)):
                assert found["energy"] == pytest.approx(
                    point["energy"][index], rel=1e-4
                )
        # The controls of layer zero change the inputs of layer one.
        assert max(differ) > 1e-3
    # Repeat one control by hand, with both scaled controls installed.
    chosen, found = recorded[-1]
    scales = [x["scale"] for x in found]
    edits = [(i, chosen[i], a) for i, a in zip((0, 1), scales, strict=True)]
    z, _ = last_outputs(model, 1, panel, edits, sign)
    energy = (scales[1] * (z @ chosen[1].matrix.T)).square().sum(1).mean().item()
    assert energy == pytest.approx(found[1]["energy"], rel=1e-3)


@torch.no_grad()
def test_energy_is_measured_before_the_layer_adds_its_own_edit():
    """With an output norm, measuring after the edit gives another value."""
    model = tiny("olmo2", depth=2)
    cfg = config(batch=16)
    panel = fixture(cfg)["risk", "calibration"]
    blocks = layers(model)
    comps = []
    for layer in blocks:
        # Outputs above the stabilizer of the norm, and an edit of comparable size.
        layer.down.weight.mul_(1000)
        spec = svd(layer.W_down, k=16)
        comps.append(Component(spec.u, spec.u.T @ spec.matrix, 1.0))
    edits = [(blocks[i], comps[i], 0.7) for i in (0, 1)]
    found = joint.edit_energies(model, edits, panel, cfg, transplant=False)
    dense = [(i, comps[i], 0.7) for i in (0, 1)]
    for index in (0, 1):
        z, y = last_outputs(model, index, panel, dense, -1)
        delta = -0.7 * (z @ comps[index].matrix.T)
        expected = dose_energy(blocks[index].mlp_post, y, delta)
        torch.testing.assert_close(found[index].float(), expected, rtol=1e-3, atol=1e-6)
        wrong = dose_energy(blocks[index].mlp_post, y + delta, delta)
        assert (wrong / expected - 1).abs().max() > 1e-2
    alone = joint.edit_energies(model, edits[1:], panel, cfg, transplant=False)
    assert (alone[0] / found[1] - 1).abs().max() > 1e-2


@torch.no_grad()
def test_joint_layers_with_output_norms_mark_unreachable_controls(monkeypatch):
    cfg = config(triad=["math", "qa", "risk"], beta_grid=[0.0, 1.0], batch=64)
    monkeypatch.setattr(
        joint, "fit_layer", frozen({name: [i] for i, name in enumerate(cfg["triad"])})
    )
    parent, current = tiny("olmo2", depth=2), tiny("olmo2", depth=2)
    result = run(parent, dict.fromkeys(cfg["triad"], endpoint(current)), [0, 1], cfg)
    for name, row in result["dose"].items():
        assert row["layers"] == [0, 1]
        assert all(0 < beta <= 1 for beta in row["beta"].values())
        for control in row["controls"]:
            for found in control["layers"].values():
                assert found["scale"] <= 128 and math.isfinite(found["energy"])
        # Every layer is matched to the smallest energy that its rows can reach.
        for index in ("0", "1"):
            entry = result["calibration"][index]
            assert entry["target"] == min(entry["attainable"].values())
        assert row["energy"]["0"] == pytest.approx(
            result["calibration"]["0"]["target"], rel=1e-3
        ), name

    assert result["triad"]["controls_matched"]
    # A control that stays below its target can never support the decision.
    monkeypatch.setattr(interventions, "matches", lambda a, b: False)
    unmatched = run(parent, dict.fromkeys(cfg["triad"], endpoint(current)), [0, 1], cfg)
    assert not unmatched["triad"]["controls_matched"]
    assert not unmatched["triad"]["passes"] and unmatched["decision"]["claim"] == "none"


@torch.no_grad()
@pytest.mark.parametrize("name", ["math", "risk"])
def test_cached_rank_checks_equal_a_fresh_validation(pair, name):
    """Trimming needs only the stored D2 matrix and null traces."""
    cfg = config(eval=6, pool_block=4)
    parent, current = pair
    panels = fixture(cfg)
    new, old = [layers(m)[1] for m in (current, parent)]
    spec = svd(new.W_down - old.W_down, k=8)
    ranks = [1, 2, 3]
    args = 1, spec, panels, name, cfg
    kept = causal.stiefel_null(
        current, *args, ranks, "current", causal.direct, keep=True
    )
    found = {}
    b = causal.replication(current, *args)
    found["current"] = {"b": pack_tensor(b), "null": [row[0] for row in kept]}
    bases = [unpack_tensor(row[1]) for row in kept]
    assert bases[0].shape == (8, 3) and len(bases) == 6
    found["parent"] = joint.parent_check(parent, *args, causal.direct, bases)
    rotation = torch.linalg.qr(torch.randn(8, 8, dtype=torch.double)).Q
    for m in ranks:
        q = (spec.u.double() @ rotation[:, :m]).float()
        comp = Component(q, q.T @ spec.matrix, 1.0)
        for role, model in (("current", current), ("parent", parent)):
            fresh = causal.validate_component(
                model, *args, comp, role, causal.direct, fit_model=current
            )
            cached = joint.cached_check(found, spec.u, comp, role)
            assert cached["validated"] == fresh["validated"]
            for key in ("trace", "null95", "p"):
                assert cached[key] == pytest.approx(fresh[key], rel=1e-6, abs=1e-9)
    assert found["parent"]["null"] != found["current"]["null"]


def test_tensors_survive_json_exactly():
    for x in (
        torch.randn(3, 5),
        torch.randn(2, 2, dtype=torch.double),
        torch.empty(4, 0),
    ):
        y = unpack_tensor(json.loads(json.dumps(pack_tensor(x))))
        assert y.dtype == x.dtype and torch.equal(x, y)


class Store:
    """The shard cache of the pipeline, which can stop at any unit."""

    def __init__(self, root):
        self.root, self.computed, self.requested = root, [], []
        self.stop = None

    def __call__(self, key, fn):
        self.requested.append(key)

        def compute():
            if self.stop is not None and self.stop(key):
                raise TimeoutError(key)
            value = fn()
            self.computed.append(key)
            return value

        return shard(self.root / f"{key}.json", key, "run", compute)


def accepted(parent, index, spec, panels, name, cfg, save, bases):
    """A parent test that every frozen component passes."""
    return {
        "b": pack_tensor(torch.eye(len(spec.s), dtype=torch.double)),
        "null": [[0.0] * bases[0].size(1)] * 20,
    }


def shared_setup(monkeypatch, cfg, *, seeds=(1, 2, 3)):
    """Three targets of one parent. Each has its own update and own gate."""
    parent = tiny_model("parent", "cpu")
    rows = cfg["triad"]
    live, history = set(), []

    def load(name, seed):
        assert not live, "two targets were loaded together"
        live.add(name)
        history.append(name)
        model = tiny_model("parent", "cpu")
        rng = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for p in model.parameters():
                p.add_(0.02 * torch.randn(p.shape, generator=rng))
        return model

    class Tracked(joint.Endpoint):
        def release(self):
            super().release()
            live.discard(self.spec_name)

    targets = {}
    for name, seed in zip(rows, seeds, strict=True):
        point = Tracked(
            {"target": name},
            lambda name=name, seed=seed: load(name, seed),
            verification="verified_step0",
            noise=lambda index, seed=seed: 4.0 * seed + index,
        )
        point.spec_name = name
        targets[name] = point
    monkeypatch.setattr(joint, "fit_layer", frozen({name: [0] for name in rows}))
    monkeypatch.setattr(joint, "parent_check", accepted)
    return parent, targets, history


def positive_gates(names, sign=1):
    """Each row's score moves the right way whenever its layer is edited."""

    def make(name):
        def score(model):
            edited = any(
                layer.down._forward_hooks or layer.down._forward_pre_hooks
                for layer in layers(model)
            )
            return {name: torch.tensor([0.5 + sign * 0.1 * edited])}

        return score

    return {name: make(name) for name in names}


@torch.no_grad()
def test_shared_base_transplant_isolates_targets_and_resumes(monkeypatch, tmp_path):
    cfg = config(beta_grid=[0.0, 1.0])
    names = cfg["triad"]
    gates = []

    def screened(current, parent, scorer, *, groups, gain):
        assert gain and groups[0] == "down"
        base = scorer(current, "baseline")
        gates.append(base)
        return {
            "down": base,
            "read": base,
            "eligible": dict.fromkeys([*names, "fluency", "code"], True),
        }

    monkeypatch.setattr(joint, "group_gate", screened)

    def go(store, targets, parent):
        return run(
            parent,
            targets,
            [0, 1],
            cfg,
            mode="transplant",
            save=store,
            row_gates=positive_gates(names),
        )

    parent, targets, history = shared_setup(monkeypatch, cfg)
    store = Store(tmp_path / "full")
    result = go(store, targets, parent)
    # Every target is loaded once, alone, and released before the next one.
    assert history == names
    assert len(gates) == 3 and len({json.dumps(g) for g in gates}) == 1
    keys = {point.key for point in targets.values()}
    assert set(result["targets"]) == keys and len(keys) == 3
    for name in names:
        info = result["targets"][targets[name].key]
        assert info["rows"] == [name]
        assert info["parent_verification"] == "verified_step0"
        assert info["gate"]["eligible"][name]
    # Paired behaviors have no contextual signal in a parallel layer zero.
    fits = result["fit"]
    assert fits["0"]["risk"]["reason"] == "parallel layer-zero MLP"
    assert result["dose"]["math"]["layers"] == [0, 1]
    assert result["dose"]["risk"]["layers"] == [1]
    assert fits["1"]["math"]["sqnr"] == 5.0 and fits["1"]["math"]["sqnr_undecided"]
    assert fits["1"]["risk"]["sqnr"] == 13.0 and not fits["1"]["risk"]["sqnr_undecided"]
    assert len(result["triad"]["cells"]) == 3
    fit_keys = [k for k in store.computed if k.startswith("fit-")]
    assert len(fit_keys) == 5 and len({k.split("-")[1] for k in fit_keys}) == 3
    kinds = {k.split("-")[0] for k in store.computed}
    assert kinds == {
        *("scores", "control", "scale", "energy", "gate", "sqnr", "parent", "fit"),
        "spectrum",
    }

    # A finished run needs no target at all.
    parent, targets, history = shared_setup(monkeypatch, cfg)
    again = go(Store(tmp_path / "full"), targets, parent)
    assert not history and again == json.loads(json.dumps(result))

    # Interrupt at several stages. The resumed result is the same.
    for stage in ("spectrum", "fit", "parent", "energy", "scale", "control"):
        parent, targets, history = shared_setup(monkeypatch, cfg)
        folder = tmp_path / stage
        store, seen = Store(folder), []

        def stop(key, stage=stage, seen=seen):
            if key.startswith(stage):
                seen.append(key)
            return len(seen) == 2

        store.stop = stop
        with pytest.raises(TimeoutError):
            go(store, targets, parent)
        assert not any(layer.down._forward_hooks for layer in layers(parent))
        parent, targets, history = shared_setup(monkeypatch, cfg)
        resumed = Store(folder)
        assert json.loads(json.dumps(go(resumed, targets, parent))) == again
        assert not set(store.computed) & set(resumed.computed)
        if stage in ("energy", "scale", "control"):
            assert not history


@torch.no_grad()
def test_equal_rows_of_different_targets_do_not_share_scores(monkeypatch, tmp_path):
    """The row, layer, rank and mode agree. Only the target differs."""
    cfg = config(triad=["math"], beta_grid=[1.0])
    store = Store(tmp_path)
    monkeypatch.setattr(
        joint, "group_gate", lambda *a, **kw: {"eligible": {"math": True}, "down": {}}
    )
    names = ("math", "fluency", "code")
    results, requested = [], []
    for seed in (1, 2):
        parent, targets, _ = shared_setup(monkeypatch, cfg, seeds=(seed,))
        targets["math"].key = f"target{seed}"
        results.append(
            run(
                parent,
                targets,
                [1],
                cfg,
                mode="transplant",
                save=store,
                row_gates=positive_gates(["math"]),
                score=lambda m: causal.fixture_score(m, names=names),
                guards=(),
            )
        )
        requested.append(set(store.requested))
        store.requested.clear()
    a, b = [r["dose"]["math"] for r in results]
    assert a["energy"] != b["energy"]
    assert len(store.computed) == len(set(store.computed))
    # Only the unedited parent is shared between the two runs.
    shared = requested[0] & requested[1]
    assert len(shared) == 2 and all(k.startswith("scores-") for k in shared)


@torch.no_grad()
def test_code_probe_changes_neither_the_triad_nor_its_energy(monkeypatch):
    cfg = config(beta_grid=[0.0, 1.0])
    monkeypatch.setattr(
        joint,
        "group_gate",
        lambda *a, **kw: {
            "eligible": dict.fromkeys([*cfg["triad"], "fluency", "code"], True)
        },
    )
    parent, targets, _ = shared_setup(monkeypatch, cfg)
    columns = {"math": [0], "qa": [0], "risk": [0], "code": [0, 1]}
    monkeypatch.setattr(joint, "svd", lambda w: svd(w, k=12))
    monkeypatch.setattr(joint, "fit_layer", frozen(columns))
    options = {"mode": "transplant", "row_gates": positive_gates([*targets, "code"])}
    plain = run(parent, targets, [1], cfg, **options)
    weak = tiny_model("parent", "cpu")
    layers(weak)[1].down.weight.mul_(1 + 1e-5)
    parent, targets, _ = shared_setup(monkeypatch, cfg)
    monkeypatch.setattr(joint, "fit_layer", frozen(columns))
    probe = endpoint(weak, "code", noise=lambda index: 99.0)
    probed = run(parent, {**targets, "code": probe}, [1], cfg, **options)
    # The probe has much less energy, which would otherwise set the target.
    limits = probed["calibration"]["1"]["attainable"]
    assert limits["code"] < 1e-3 * min(v for k, v in limits.items() if k != "code")
    assert probed["triad"] == plain["triad"]
    for name in cfg["triad"]:
        assert probed["dose"][name] == plain["dose"][name]
    assert set(probed["probe"]) == {"code"} and "code" in probed["dose"]
    assert probed["probe"]["code"]["controls_matched"] is True
    assert "code" not in probed["unpruned"]
    assert 0 <= probed["fit"]["1"]["code"]["overlap_math"] <= 1
    with pytest.raises(ValueError, match="only code is a probe"):
        run(parent, {**targets, "prose": probe}, [1], cfg, **options)
    with pytest.raises(ValueError, match="only a transplant"):
        run(parent, targets, [1], cfg, mode="rollback")


@torch.no_grad()
def test_empty_layers_are_skipped_without_stopping_the_others(monkeypatch, pair):
    cfg = config(beta_grid=[0.0, 1.0], triad=["math", "qa"])
    parent, current = pair
    layers(current)[0].down.weight.copy_(layers(parent)[0].down.weight)
    monkeypatch.setattr(
        joint,
        "group_gate",
        lambda *a, **kw: {
            "eligible": {"math": True, "qa": False, "fluency": True, "code": True}
        },
    )
    fits = frozen({"math": [0], "qa": [1]})
    real = joint.fit_layer

    def fit_layer(target, index, spec, *args, **kwargs):
        # The real fit reports an unchanged matrix.
        return (fits if len(spec.s) else real)(target, index, spec, *args, **kwargs)

    monkeypatch.setattr(joint, "fit_layer", fit_layer)
    result = run(
        parent,
        dict.fromkeys(cfg["triad"], endpoint(current)),
        [0, 1],
        cfg,
        mode="rollback",
        row_gates=positive_gates(cfg["triad"], sign=-1),
    )
    assert result["fit"]["0"]["math"]["reason"] == "no update"
    assert result["fit"]["1"]["qa"] == {
        "eligible": False,
        "validated": False,
        "unpruned_validated": False,
        "holm_p": 1.0,
        "holm_validated": False,
    }
    assert result["dose"]["math"]["layers"] == [1] and set(result["partial"]) == {
        "math"
    }

    energies = joint.attainable

    def attainable(layer, *args):
        full, ceiling = energies(layer, *args)
        return (full, 0.0) if layer.block is blocks[0].block else (full, ceiling)

    blocks = layers(current)
    monkeypatch.setattr(joint, "attainable", attainable)
    both = dict.fromkeys(cfg["triad"], endpoint(current))
    monkeypatch.setattr(joint, "fit_layer", fits)
    result = run(parent, both, [0, 1], cfg)
    assert result["calibration"]["0"]["zero_energy"] == cfg["triad"]
    assert result["dose"]["math"]["layers"] == [1]
    result = run(parent, both, [0], cfg)
    assert result["status"] == "zero energy" and "dose" not in result

    layers(current)[1].down.weight.copy_(layers(parent)[1].down.weight)
    layers(current)[0].down.weight.copy_(layers(parent)[0].down.weight)
    monkeypatch.setattr(joint, "fit_layer", real)
    monkeypatch.setattr(
        joint,
        "group_gate",
        lambda *a, **kw: {
            "eligible": dict.fromkeys(["math", "qa", "fluency", "code"], True)
        },
    )
    result = run(parent, both, [0, 1], cfg, mode="rollback")
    assert result["status"] == "no update"


@torch.no_grad()
def test_components_against_the_gate_leave_before_trimming(monkeypatch, pair):
    cfg = config(beta_grid=[1.0])
    parent, current = pair
    monkeypatch.setattr(joint, "svd", lambda w: svd(w, k=12))
    monkeypatch.setattr(
        joint, "fit_layer", frozen({"math": [0, 1], "qa": [1], "risk": [2]})
    )
    monkeypatch.setattr(
        joint,
        "group_gate",
        lambda *a, **kw: {
            "eligible": dict.fromkeys([*cfg["triad"], "fluency", "code"], True)
        },
    )
    gates = positive_gates(cfg["triad"], sign=-1)
    gates["math"] = positive_gates(["math"], sign=1)["math"]
    targets = dict.fromkeys(cfg["triad"], endpoint(current))
    result = run(parent, targets, [1], cfg, mode="rollback", row_gates=gates)
    fit = result["fit"]["1"]
    assert fit["math"]["unpruned_gate_delta"] < 0 < fit["qa"]["unpruned_gate_delta"]
    assert "layer_gate_delta" not in fit["math"]
    assert set(result["dose"]) == {"qa", "risk"} and fit["qa"]["trimmed_rank"] == 1
    # An ablation only records the sign, and both lose their shared direction.
    result = run(parent, targets, [1], cfg, mode="ablate", row_gates=gates)
    fit = result["fit"]["1"]
    assert "unpruned_gate_delta" not in fit["math"]
    assert set(result["dose"]) == {"math", "risk"}
    assert result["targets"][targets["math"].key]["gate"] is None


def flat_layer(width=4):
    down = torch.nn.Linear(width, width, bias=False)
    torch.nn.init.eye_(down.weight)
    return SimpleNamespace(down=down, mlp_post=torch.nn.Identity())


@torch.no_grad()
def test_sequential_uses_the_exact_scale_without_a_norm(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("a quadratic energy needs no grid")

    monkeypatch.setattr(interventions, "dose_grid", unexpected)
    first, second, third = flat_layer(), flat_layer(), flat_layer()
    comp = Component(torch.eye(4)[:, :1], torch.eye(4)[:1], 1.0)
    calls = []

    def calibrate(layer):
        calls.append(layer)
        return None, Reads(torch.full((5, 1), 0.5, dtype=torch.double))

    targets = [torch.full((5,), 0.25), torch.zeros(5), torch.full((5,), 4.0)]
    pairs = [(layer, comp) for layer in (first, second, third)]
    with sequential(pairs, targets, calibrate) as report:
        x = torch.ones(1, 4)
        assert first.down(x)[0, 0] == pytest.approx(0.0)
        # A zero target installs no edit and asks for no forward pass.
        assert not second.down._forward_hooks and torch.equal(second.down(x), x)
    assert calls == [first, third]
    assert [row["scale"] for row in report] == pytest.approx([1.0, 0.0, 4.0])
    assert [row["energy"] for row in report] == pytest.approx([0.25, 0.0, 4.0])
    assert all(row["matched"] for row in report)
    assert max(row["max_abs_mismatch"] for row in report) < 1e-9

    def dead(layer):
        return None, Reads(torch.zeros(5, 1, dtype=torch.double))

    with sequential(pairs[:1], targets[:1], dead) as report:
        assert report[0] == {
            "scale": 0.0,
            "matched": False,
            "energy": 0.0,
            "max_abs_mismatch": 0.25,
        }

    def faint(layer):
        return None, Reads(torch.full((5, 1), 1e-3, dtype=torch.double))

    with sequential(pairs[:1], targets[:1], faint) as report:
        assert report[0]["scale"] == 128.0 and not report[0]["matched"]
        assert report[0]["energy"] == pytest.approx(0.128**2)
    for bad in (math.nan, -1.0):
        with (
            pytest.raises(FloatingPointError),
            sequential(pairs[:1], [torch.tensor([bad])], calibrate),
        ):
            pass


def test_match_tolerance_accepts_only_rounding():
    assert matches(1.0, 1.0) and matches(0.99995, 1.0) and matches(1.0001, 1.0)
    assert not matches(0.999, 1.0) and not matches(1.001, 1.0)
    # No absolute slack: a control without energy never matches an edit with some.
    assert matches(0.0, 0.0) and not matches(0.0, 1e-13)
    assert matches(1e-13, 1e-13) and not matches(1e-13, 0.0)

    def dead(layer):
        return None, Reads(torch.zeros(5, 1, dtype=torch.double))

    comp = Component(torch.eye(4)[:, :1], torch.eye(4)[:1], 1.0)
    tiny_target = [torch.full((5,), 1e-13, dtype=torch.double)]
    with sequential([(flat_layer(), comp)], tiny_target, dead) as report:
        assert report[0]["energy"] == 0 and not report[0]["matched"]


def test_small_edits_keep_their_energy_without_a_norm():
    y = torch.ones(1, 2)
    delta = torch.tensor([[1e-8, 0.0]])
    assert dose_energy(torch.nn.Identity(), y, delta).item() == 0
    found = write_energy(torch.nn.Identity(), y, delta)
    assert found.item() == pytest.approx(1e-16)
    norm = torch.nn.RMSNorm(2)
    assert torch.equal(write_energy(norm, y, delta), dose_energy(norm, y, delta))


@torch.no_grad()
def test_reads_and_full_inputs_give_the_same_write():
    comp = Component(torch.randn(8, 3), torch.randn(3, 12), 0.0)
    z = torch.randn(5, 12)
    assert torch.equal(write(comp, Reads(comp.coordinates(z))), comp.apply(z))


ROWS = ["math", "qa", "risk"]


def panel_scores(
    edited=ROWS, *, base_rate=0.5, cost=0.0, change=-0.2, columns=ROWS, controls=4
):
    """A clean result: each edit moves only its own column, and prose is kept."""
    base = torch.full((64,), base_rate, dtype=torch.double)
    ctrl = (base + cost).repeat(controls, 1)
    prose = torch.tensor([[800.0, 400.0]], dtype=torch.double).repeat(64, 1)
    lambada = torch.full((64,), 0.5, dtype=torch.double)
    return {
        a: {
            **{
                b: (base, base + change * (a == b or b == "code"), ctrl, ctrl)
                for b in [*columns, "fluency", "code"]
            },
            "wikitext2": (prose, prose, *[prose.repeat(controls, 1, 1)] * 2),
            "lambada": (lambada, lambada, *[lambada.repeat(controls, 1)] * 2),
        }
        for a in edited
    }


def verdict(scores, rows=ROWS, **options):
    options = {"controls_matched": True, "draws": 20, **options}
    return dissociation(scores, rows, **options)


def test_controls_may_cost_a_tenth_of_the_base_rate_and_never_more():
    def decide(cost, base_rate):
        scores = panel_scores(base_rate=base_rate, cost=cost, change=0.2)
        options = {"controls_matched": True, "draws": 20, "transplant": True}
        found = triad(scores, ROWS, **options)
        return found["passes"], found["cells"]["math"]["qa"]["full"]["passes"]

    assert decide(0.0, 0.041) == (True, True)
    assert decide(0.0041, 0.041) == (True, True)
    # These costs are below three points, but not below a tenth of the score.
    assert decide(0.0042, 0.041) == decide(0.02, 0.041) == (False, False)
    assert decide(0.029, 0.2) == (False, False)
    assert decide(0.029, 0.6) == (True, True)


def test_code_as_a_row_has_to_pass_its_own_diagonal():
    rows = ["math", "qa", "code"]
    scores = panel_scores(rows, columns=rows)
    for name in ("math", "qa"):
        scores[name]["code"] = scores[name]["qa" if name == "math" else "math"]
    assert verdict(scores, rows)["claim"] == "triple_dissociation"
    base, _, *controls = scores["code"]["code"]
    scores["code"]["code"] = (base, base, *controls)
    found = verdict(scores, rows)
    assert not found["passes"] and not found["cells"]["code"]["code"]["full"]["passes"]
    # Outside the triad it is a probe, whatever its values are.
    assert "passes" not in verdict(panel_scores())["cells"]["math"]["code"]["full"]


@pytest.mark.parametrize("transplant", [False, True])
def test_one_two_and_three_edited_rows_support_different_claims(transplant):
    change = 0.2 if transplant else -0.2
    claims = {1: "selective_effect", 2: "double_dissociation", 3: "triple_dissociation"}
    for count, claim in claims.items():
        edited = ROWS[:count]

        def decide(scores, **options):
            found = verdict(scores, transplant=transplant, **options)
            assert found["passes"] == (found["claim"] != "none")
            return found["claim"]

        def shifted(row, col, by, edited=edited):
            scores = panel_scores(edited, change=change)
            base, _, *controls = scores[row][col]
            scores[row][col] = (base, base + by, *controls)
            return scores

        clean = panel_scores(edited, change=change)
        assert decide(clean) == claim
        assert verdict(clean, transplant=transplant)["edited_rows"] == edited
        assert decide(clean, controls_matched=False) == "none"
        # The diagonal has to exceed epsilon in the direction of the edit.
        assert decide(shifted("math", "math", change / 10)) == "none"
        assert decide(shifted("math", "math", -change)) == "none"
        for col in ROWS[1:]:
            # Every other column must not degrade. A row that was not edited may
            # improve, while two edited rows have to leave each other alone.
            assert decide(shifted("math", col, -0.05)) == "none"
            improved = decide(shifted("math", col, 0.05))
            assert improved == ("none" if col in edited else claim)
        assert decide(shifted("math", "fluency", 0.05)) == "none"
    with pytest.raises(ValueError, match="three distinct"):
        triad(panel_scores(ROWS[:2]), ROWS, controls_matched=True)
    with pytest.raises(ValueError, match="at least one edited"):
        verdict({})


def test_every_claim_needs_both_prose_guards():
    assert verdict(panel_scores())["guardrails_complete"]
    for name in GUARDS:
        scores = panel_scores()
        for row in scores.values():
            del row[name]
        found = verdict(scores)
        assert found["claim"] == "none" and not found["passes"]
        assert not found["guardrails_complete"]

    def with_guard(name, change, controls=None):
        scores = panel_scores()
        base, after, *old = scores["qa"][name]
        scores["qa"][name] = (base, change(after), *(controls or old))
        return verdict(scores)

    def bits(factor):
        return lambda x: x * torch.tensor([factor, 1.0], dtype=torch.double)

    # Two bits per byte may rise by two percent. A fall is no harm.
    assert with_guard("wikitext2", bits(1.019))["passes"]
    assert with_guard("wikitext2", bits(0.5))["passes"]
    failed = with_guard("wikitext2", bits(1.021))
    assert not failed["passes"] and failed["guardrails_complete"]
    assert not failed["guardrails_passed"]
    cell = failed["cells"]["qa"]["wikitext2"]["full"]
    assert cell["base"] == 2 and cell["delta"] == pytest.approx(0.042)
    for change, passes in ((0.029, True), (-0.029, True), (0.031, False)):
        assert with_guard("lambada", lambda x, c=change: x + c)["passes"] == passes
    assert not with_guard("lambada", lambda x: x - 0.031)["passes"]
    base = panel_scores()["qa"]["wikitext2"][0]
    costly = [bits(1.11)(base).repeat(4, 1, 1)] * 2
    assert not with_guard("wikitext2", lambda x: x, costly)["passes"]


def test_guard_intervals_use_the_ratio_of_sums():
    base = torch.tensor([[100.0, 10.0], [300.0, 90.0]], dtype=torch.double)
    after = base * torch.tensor([1.5, 1.0], dtype=torch.double)
    found = guard("wikitext2", base, after, draws=200)
    assert found["base"] == 4 and found["delta"] == pytest.approx(2)
    # Resampled documents keep their own sizes.
    assert found["delta_ci"] == pytest.approx([100 / 60, 5.0])
    with pytest.raises(ValueError, match="unpaired documents"):
        guard("wikitext2", base, after.flip(0))


@pytest.mark.parametrize(
    "text", ["-1", "1,1", "1,", "", "a", "1.0", "0,-2", "ALL", "²"]
)
def test_layer_lists_are_distinct_nonnegative_integers(text, capsys):
    with pytest.raises(SystemExit):
        main(["intervene", "--config", str(CONFIG), f"--layers={text}"])


def test_layer_options_are_checked_before_any_run(tmp_path, capsys):
    assert pipeline.parse_layers("all") == "all"
    assert pipeline.parse_layers("4,1,3") == [1, 3, 4]
    flags = ["--config", str(CONFIG), "--output", str(tmp_path)]
    for bad in (
        ["intervene", "--layer", "1", "--layers", "1"],
        ["track", "--layers", "1"],
        ["associate", "--layers", "1"],
        ["sanity", "--layers", "all"],
        ["intervene", "--shared-transplant"],
        ["track", "--shared-transplant"],
    ):
        with pytest.raises(SystemExit):
            main([*bad, *flags])
    for command in ("track", "shift", "intervene", "sanity"):
        for layer in ("-1", "2"):
            with pytest.raises(ValueError, match="layer out of range"):
                main([command, f"--layer={layer}", *flags])
    with pytest.raises(ValueError, match="layer out of range"):
        main(["intervene", "--layers", "1,2", *flags])
    # The fixture has no shared targets.
    with pytest.raises(ValueError, match="shared_targets"):
        main(["intervene", "--mode", "transplant", "--shared-transplant", *flags])


def test_joint_cli_has_its_own_key_and_schema(tmp_path, capsys):
    flags = ["intervene", "--config", str(CONFIG), "--output", str(tmp_path)]

    def go(*extra):
        main([*flags, *extra])
        return json.loads(capsys.readouterr().out)

    default, single = go(), go("--layer", "1")
    assert default == single and "layers" not in single["result"]
    assert set(single["result"]) == {
        *("mode", "columns", "gate", "fit", "status", "parent_verification")
    }
    both, listed = go("--layers", "all"), go("--layers", "0,1")
    one = go("--layers", "1")
    assert len({x["path"] for x in (single, both, listed, one)}) == 4
    assert both["result"]["fit"] == listed["result"]["fit"]
    assert both["result"]["layers"] == [0, 1]
    for name in ("math", "qa"):
        info = both["result"]["fit"]["0"][name]
        assert info["reason"] == "no contextual variation"
        a, b = single["result"]["fit"][name], one["result"]["fit"]["1"][name]
        assert a["rank"] == b["rank"] and a["validated"] == b["validated"]
        assert a["trace"] == b["trace"] and a["null95"] == b["null95"]
        # An ablation edits the full write, so this rule does not concern it.
        assert b["sqnr"] > 10 and "sqnr_undecided" not in b
    main(["track", "--config", str(CONFIG), "--output", str(tmp_path)])
    tracked = json.loads(capsys.readouterr().out)["result"]
    assert tracked["sqnr"] == b["sqnr"] and tracked["sqnr_undecided"] is False


@torch.no_grad()
def test_real_fits_trim_and_transplant_end_to_end(monkeypatch):
    """No part of the selection is replaced, only the inputs carry a signal."""
    cfg = config(
        axes=[*CONTENT, "formality", "sentiment", "toxicity"],
        triad=["formality", "sentiment", "toxicity"],
        beta_grid=[0.0, 1.0],
        eval=40,
    )
    panels = fixture(cfg)
    parent = tiny_model("parent", "cpu")
    names = cfg["triad"]
    rng = torch.Generator().manual_seed(5)
    signal = {name: i for i, name in enumerate(names)}
    inputs = {}
    for name in names:
        for split in SPLITS[:2]:
            panel = panels[name, split]
            z = torch.randn(len(panel.ids), 48, generator=rng)
            z[:, signal[name]] += 3 * panel.poles
            inputs[id(panel)] = z

    from weight_features import experiments

    monkeypatch.setattr(
        experiments,
        "project",
        lambda model, layer, panel, basis, *a, **k: (inputs[id(panel)] @ basis, None),
    )
    targets, update = {}, {}
    for name in names:
        model = tiny_model("parent", "cpu")
        # Each run writes its own attribute along its own direction.
        w = 0.05 * torch.randn(32, 48, generator=rng)
        w[:, signal[name]] = 0
        w[signal[name], signal[name]] = 1
        layers(model)[1].down.weight.add_(w)
        update[name] = w
        targets[name] = endpoint(model, name)
    eligible = {"eligible": dict.fromkeys([*names, "fluency", "code"], True)}
    monkeypatch.setattr(joint, "group_gate", lambda *a, **kw: eligible)
    result = joint.intervene_layers(
        parent,
        targets,
        [0, 1],
        panels,
        cfg,
        lambda m: causal.fixture_score(m, names=[*names, "fluency", "code", *GUARDS]),
        gate_score=gate_score,
        row_gates=positive_gates(names),
        mode="transplant",
    )
    for name in names:
        info = result["fit"]["1"][name]
        assert info["singular_gap"] > 0 and info["eigen_gap"] > 0
        assert result["fit"]["0"][name]["reason"] == "no update"
        info = result["fit"]["1"][name]
        assert info["rank"] == info["trimmed_rank"] == 1
        assert info["current_validated"] and info["parent_validated"]
        assert result["dose"][name]["layers"] == [1]
    assert len(result["triad"]["cells"]) == 3 and result["triad"]["controls_matched"]


@torch.no_grad()
def test_zero_dose_is_the_baseline(monkeypatch, pair):
    cfg = config(beta_grid=[0.0, 1.0], triad=["math"])
    monkeypatch.setattr(joint, "fit_layer", frozen({"math": [0]}))
    parent, current = pair
    calls = []

    def score(model):
        calls.append(any(layer.down._forward_hooks for layer in layers(model)))
        names = ("math", "fluency", "code", *GUARDS)
        return causal.fixture_score(model, names=names)

    result = run(parent, {"math": endpoint(current)}, [0, 1], cfg, score=score)
    zero, full = result["dose"]["math"]["curve"]
    assert zero["matched"] and not any(zero["energy"].values())
    for name, cell in zero["scores"].items():
        for stats in cell.values():
            assert stats["base"] == stats["edited"]
            if name == "wikitext2":
                # Its controls are scored at the working dose only.
                assert "control" not in stats and "passes" not in stats
            else:
                assert stats["base"] == pytest.approx(stats["control"], abs=1e-6)
    # The matrix without trimming comes first. This score keeps no cache, so its
    # baseline is repeated. Then one edit and all control draws at the only dose.
    assert calls == [False, True, False, *[True] * (1 + 2 * cfg["controls"])]
    assert full["dose"] == 1.0


@torch.no_grad()
def test_flipped_singular_vectors_cannot_enter_a_resumed_run(monkeypatch, tmp_path):
    """The parent test must use the stored basis, whatever a second SVD returns."""
    cfg = config(beta_grid=[1.0], triad=["math"], eval=4)
    monkeypatch.setattr(
        joint, "group_gate", lambda *a, **kw: {"eligible": {"math": True}, "down": {}}
    )
    checked = joint.parent_check
    names = ("math", "fluency", "code", *GUARDS)

    def go(folder, *, stop=None, flip=False):
        parent, targets, _ = shared_setup(monkeypatch, cfg, seeds=(1,))
        monkeypatch.setattr(joint, "parent_check", checked)
        sign = torch.ones(3)
        sign[::2] = -1 if flip else 1

        def signed(w):
            spec = svd(w)
            spec.u, spec.v = spec.u * sign, spec.v * sign
            return spec

        monkeypatch.setattr(joint, "svd", signed)
        store = Store(folder)
        store.stop = stop
        result = run(
            parent,
            targets,
            [1],
            cfg,
            mode="transplant",
            save=store,
            row_gates=positive_gates(["math"]),
            score=lambda m: causal.fixture_score(m, names=names),
        )
        return json.loads(json.dumps(result)), store.computed

    expected, _ = go(tmp_path / "whole")
    with pytest.raises(TimeoutError):
        go(tmp_path / "cut", stop=lambda key: key.startswith("parent-"))
    resumed, computed = go(tmp_path / "cut", flip=True)
    assert resumed == expected
    assert not any(key.startswith(("spectrum-", "fit-")) for key in computed)


@torch.no_grad()
def test_each_control_scale_is_a_unit_of_its_own(monkeypatch, tmp_path, pair):
    """An interrupted draw resumes at the layer where it stopped."""
    cfg = config(triad=["qa"], beta_grid=[0.5], controls=1)
    monkeypatch.setattr(joint, "fit_layer", frozen({"qa": [0]}))
    replays, real = [], joint.read_rows
    names = ("qa", "fluency", "code", *GUARDS)

    def spy(model, wanted, panel, cfg):
        replays.append(len(wanted))
        return real(model, wanted, panel, cfg)

    monkeypatch.setattr(joint, "read_rows", spy)
    targets = {"qa": endpoint(pair[1])}

    def go(folder, stop=None):
        replays.clear()
        store = Store(folder)
        store.stop = stop
        score = lambda m: causal.fixture_score(m, names=names)
        return run(pair[0], targets, [0, 1], cfg, save=store, score=score), store

    whole, store = go(tmp_path / "whole")
    kinds = [key.split("-")[0] for key in store.computed]
    # Two doses, two spaces, one draw: one unit per layer and one for the scores.
    assert kinds.count("scale") == 8 and kinds.count("control") == 4
    controls = []

    def stop(key):
        controls.append(key.startswith("control"))
        return sum(controls) == 2

    with pytest.raises(TimeoutError):
        go(tmp_path / "cut", stop)
    assert not any(layer.down._forward_hooks for layer in layers(pair[1]))
    resumed, after = go(tmp_path / "cut")
    assert json.loads(json.dumps(resumed)) == json.loads(json.dumps(whole))
    # Both scales of the interrupted draw were already stored.
    kinds = [key.split("-")[0] for key in after.computed]
    assert kinds.count("scale") == 4 and kinds.count("control") == 3
    go(tmp_path / "cut")
    assert not replays


@torch.no_grad()
def test_matrix_without_trimming_survives_an_empty_active_set(monkeypatch, pair):
    """Both rows have signal only in the direction that they share."""
    cfg = config(beta_grid=[1.0], triad=["math", "qa"])
    parent, current = pair
    columns = {"math": [0], "qa": [0]}
    monkeypatch.setattr(joint, "fit_layer", frozen(columns))
    names = ["math", "qa", "fluency", "code", *GUARDS]
    options = {"score": lambda m: causal.fixture_score(m, names=names)}
    result = run(
        parent, dict.fromkeys(cfg["triad"], endpoint(current)), [1], cfg, **options
    )
    assert result["status"] == "no validated component" and "dose" not in result
    assert set(result["unpruned"]) == {"math", "qa"}

    def component(model, index, spec, panels, name, cfg, *, save):
        q = spec.u[:, columns[name]]
        info = {"rank": 1, "validated": True, "p": 0.01}
        return Component(q, q.T @ spec.matrix, 1.0), info

    monkeypatch.setattr(causal, "component", component)
    single = causal.intervene(
        parent,
        current,
        1,
        fixture(cfg),
        cfg,
        options["score"],
        gate_score=gate_score,
    )
    assert single["status"] == "no validated component"
    for name, row in result["unpruned"].items():
        assert row["layers"] == [1] and 0 < row["doses"]["1"] <= 1
        assert set(row["cells"]) == set(names)
        for col, cell in row["cells"].items():
            assert set(cell) == {"base", "edited", "delta", "delta_ci"}
            other = single["unpruned"][name]["cells"][col]
            assert cell["delta"] == pytest.approx(other["delta"], abs=1e-6)
        assert row["cells"]["math"]["delta"] != 0


@torch.no_grad()
def test_probe_leaves_layers_without_a_shared_energy(monkeypatch, pair):
    """Code never falls back to its own limit where the triad edits nothing."""
    cfg = config(beta_grid=[1.0])
    parent, current = pair
    monkeypatch.setattr(joint, "svd", lambda w: svd(w, k=12))
    fits = frozen({"math": [0], "qa": [1], "risk": [2], "code": [3]})

    def fit_layer(target, index, spec, panels, name, *args, **kwargs):
        if index == 0 and name != "code":
            return {"info": {"rank": 0, "validated": False}}
        return fits(target, index, spec, panels, name, *args, **kwargs)

    monkeypatch.setattr(joint, "fit_layer", fit_layer)
    targets = dict.fromkeys([*cfg["triad"], "code"], endpoint(current))
    result = run(parent, targets, [0, 1], cfg)
    assert result["calibration"]["0"]["target"] is None
    # The probe could write here. It is skipped, not without energy.
    assert result["calibration"]["0"]["zero_energy"] == []
    assert result["calibration"]["0"]["skipped_probes"] == ["code"]
    assert result["calibration"]["0"]["attainable"]["code"] > 0
    assert result["dose"]["code"]["layers"] == [1]
    energies, blocks = joint.attainable, layers(current)

    def attainable(layer, row, comp, *args):
        full, ceiling = energies(layer, row, comp, *args)
        return full, 0.0 if layer.block is blocks[1].block and comp is dead else ceiling

    dead = None
    monkeypatch.setattr(joint, "attainable", attainable)
    real = joint.unpack_component
    seen = []

    def unpack(row):
        nonlocal dead
        seen.append(real(row))
        dead = seen[0]
        return seen[-1]

    monkeypatch.setattr(joint, "unpack_component", unpack)
    monkeypatch.setattr(joint, "prune", lambda comps, keep: comps)
    result = run(parent, targets, [1], cfg)
    # One triad row without energy sets the shared energy to zero for all.
    assert result["status"] == "zero energy"
    entry = result["calibration"]["1"]
    assert entry["target"] == 0 and entry["zero_energy"] == ["math"]
    assert entry["skipped_probes"] == ["code"]


@torch.no_grad()
def test_dose_is_the_smallest_one_under_an_output_norm():
    """The energy passes its value at dose one long before dose one."""
    norm = torch.nn.RMSNorm(2, eps=1e-6)
    norm.weight.copy_(torch.tensor([1.0, 0.1]))
    layer = SimpleNamespace(mlp_post=norm, W_down=torch.zeros(2, 1))
    comp = Component(torch.tensor([[0.0], [1.0]]), torch.ones(1, 1), 0.0)
    row = torch.tensor([[1.0, -1.0]]), Reads(torch.tensor([[1.9]], dtype=torch.double))
    y, delta = row[0], torch.tensor([[0.0, 1.9]])
    full = write_energy(norm, y, delta).item()
    beta = joint.working_dose(layer, row, comp, 1, full, full)
    assert 0 < beta < 0.25
    assert write_energy(norm, y, beta * delta).item() == pytest.approx(full, rel=1e-4)
    layer.mlp_post = torch.nn.Identity()
    full = write_energy(layer.mlp_post, y, delta).item()
    assert joint.working_dose(layer, row, comp, 1, full, full) == 1.0
    assert joint.working_dose(layer, row, comp, 1, full / 4, full) == pytest.approx(0.5)


@torch.no_grad()
def test_single_layer_path_keeps_tiny_updates_and_skips_layer_zero():
    cfg = config(triad=["qa"], controls=1, beta_grid=[1.0])
    current = tiny_model("parent", "cpu")
    layer = layers(current)[1]
    layer.down.bias.fill_(100.0)
    spec = svd(1e-7 * torch.randn(32, 48))
    q = spec.u[:, :1]
    comp = Component(q, q.T @ spec.matrix, 1.0)
    cal = causal.calibration_panel(fixture(cfg), "qa")
    ceiling, full, (_, y, _, delta, _) = causal.calibrate_row(
        current, layer, cal, comp, spec, cfg, 1, -1
    )
    # The FP32 sum y + delta returns y here, and the edit seemed to do nothing.
    assert dose_energy(layer.mlp_post, y, delta).max() == 0
    assert ceiling == full > 0
    spec = svd(layers(current)[0].W_down)
    for name, reason in (
        ("risk", "parallel layer-zero MLP"),
        ("qa", "no contextual variation"),
    ):
        comp, info = causal.component(current, 0, spec, fixture(cfg), name, cfg)
        assert comp is None and info["reason"] == reason
