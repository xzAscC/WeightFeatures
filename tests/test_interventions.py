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
from weight_features.spectral import stiefel
from weight_features.subspaces import Component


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
            for b in [*rows, "fluency", "code"]
        }
        for a in rows
    }
    assert triad(scores, rows, draws=50)["passes"]
    scores["math"]["fluency"] = scores["math"]["math"]
    assert not triad(scores, rows, draws=50)["passes"]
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
        return torch.cat([x, x], 1)


class Codec:
    all_special_ids = ()

    def encode(self, s, **kwargs):
        return [ord(c) % 8 for c in s]

    def decode(self, t, **kwargs):
        return "test"


def test_teacher_forced_bpb_and_classifier():
    m, t = Toy(), Codec()
    assert math.isclose(bpb(m, t, ["abc", "def"], [0]), 3, rel_tol=1e-6)
    assert behavior(m, t, [(["a", "b", "c", "d"], " aa", " b")])["A"] == 0.5

    def classifier(text, **opts):
        return [{"label": "pos", "score": 0.75}]

    assert continuation_scores(
        m, t, ["a"], classifier, positive_label="pos", negative_reward=True
    ) == [0.25]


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
    assert len(set(computed)) == len(computed) == 6
    for prefix in ("stiefel", "permutation"):
        assert sum(k.startswith(prefix) for k in computed) == 3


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
    info = {"rank": 2, "validated": True}
    ok = causal.validate_retained(
        comp, info, parent, model, 1, spec, panels, "risk", cfg, True, causal.direct
    )
    assert info["trimmed_rank"] == 1 and "trimmed" in info
    assert info["parent_null95"] < 0.01 * info["trimmed"]["null95"]
    assert (
        ok
        == info["validated"]
        == (info["trimmed"]["validated"] and info["parent_validated"])
    )
    empty = Component(comp.q[:, :0], comp.read[:0], 1.0)
    assert not causal.validate_retained(
        empty, info, parent, model, 1, spec, panels, "risk", cfg, True, causal.direct
    )
    assert not info["validated"] and info["trimmed_rank"] == 0
