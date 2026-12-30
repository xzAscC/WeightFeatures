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
    result = group_gate(model, parent, lambda m: layers(m)[0].down(z).square().sum())
    assert result["eligible"] and not result["read"]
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
