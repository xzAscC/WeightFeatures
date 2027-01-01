"""Forward mediation, held-out likelihood, dose selection and deletion controls."""

import json
from pathlib import Path

import pytest
import torch
import yaml

from weight_features import pipeline
from weight_features.ablation import (
    DRAWS,
    proj_delete,
    project,
    split_calibration,
    summarize,
)
from weight_features.data import CONTENT, Panel, fixture
from weight_features.dose import GRID, calibrate_dose, installed, select_dose
from weight_features.interventions import group_gate, replace_group
from weight_features.mediation import coupling, mediation
from weight_features.pilot import choose_step
from weight_features.scoring import (
    SOURCES,
    likelihood,
    native_prefix,
    numeric_choices,
    options,
    roc_auc,
    xstest,
)
from weight_features.sites import PATHWAYS, site_spectrum, sites

TINY = Path("configs/tiny.yaml")


@pytest.mark.parametrize("pathway", PATHWAYS)
@torch.no_grad()
def test_forward_backward_gate_and_exception_restoration(pathway):
    parent, child = [pipeline.tiny_model(k, "cpu") for k in ("parent", "target")]
    ids = torch.arange(1, 25).reshape(4, 6)

    def score(model, group):
        return {"x": model(ids, use_cache=False).logits[0, -1, 3].item()}

    before = [score(m, "") for m in (parent, child)]
    groups = (pathway, "read")
    with replace_group(parent, child, pathway):
        expected = score(parent, "")["x"] - before[0]["x"]
    with replace_group(child, parent, pathway):
        backward = before[1]["x"] - score(child, "")["x"]
    gain = group_gate(parent, child, score, groups=groups, gain=True)
    drop = group_gate(child, parent, score, groups=groups)
    assert gain[pathway]["x"] == pytest.approx(expected)
    assert drop[pathway]["x"] == pytest.approx(backward)
    assert gain["eligible"]["x"] == (expected > 0.03 + 1e-12)
    with pytest.raises(RuntimeError), replace_group(parent, child, pathway):
        raise RuntimeError()
    assert [score(m, "") for m in (parent, child)] == before


@torch.no_grad()
def test_deletion_matches_each_direction_and_has_its_own_reads():
    model = pipeline.tiny_model("target", "cpu")
    site = sites(model, "o_proj")[0]
    spec = site_spectrum(site, "full")
    n = len(spec.s)
    second = torch.diag(torch.arange(n, dtype=torch.double))
    q = torch.eye(n, dtype=torch.double)[:, 13:15]
    draws = proj_delete(q, second, torch.Generator().manual_seed(0))
    assert len(draws) == DRAWS
    for basis in draws:
        torch.testing.assert_close(q.T @ basis, torch.zeros(2, 2, dtype=torch.double))
        torch.testing.assert_close(basis.T @ basis, torch.eye(2, dtype=torch.double))
        torch.testing.assert_close(
            basis.T @ second @ basis,
            torch.diag(torch.tensor([14.0, 13.0], dtype=torch.double)),
        )
        c = project(spec, basis)
        assert not torch.equal(c.read, project(spec, q).read)
        torch.testing.assert_close(
            c.matrix, c.q @ c.q.T @ site.W_down, atol=1e-6, rtol=1e-5
        )
    assert proj_delete(torch.eye(n)[:, -1:], second, torch.Generator()) == []
    before = site.W_down.clone()
    with pytest.raises(ValueError), installed([(site, c, 0.5)]):
        raise ValueError()
    assert not site.down._forward_hooks and torch.equal(before, site.W_down)


@torch.no_grad()
def test_independent_dose_curve_and_matched_document_bootstrap():
    model = pipeline.tiny_model("parent", "cpu")
    panel = fixture(pipeline.configure(TINY))["content", "calibration"]
    train, held = split_calibration(panel, limit=12)
    assert set(train.clusters.tolist()).isdisjoint(held.clusters.tolist())
    curve = calibrate_dose(model, [], Panel(train.ids[:10]), 5)
    assert curve["beta"] == 1 and [p["beta"] for p in curve["curve"]] == list(GRID)
    assert select_dose([{"beta": 1, "forward_kl": 0.021, "delta_nll": 0.01}]) == 0
    assert select_dose([{"beta": 0.25, "forward_kl": 0.02, "delta_nll": 0.02}]) == 0.25
    loss = torch.ones(1 + 4 * (DRAWS + 1), len(held.ids), 3, dtype=torch.double)
    for i in range(4):
        loss[1 + i * (DRAWS + 1), held.domains == i, 0] = torch.exp(torch.tensor(0.3))
    result = summarize(loss, held, 40, 7)
    assert result["S_m"] == pytest.approx(0.3)
    assert result["ci95"] == pytest.approx([0.3, 0.3])


def test_mediation_does_not_divide_by_small_total_and_coupling_is_signed():
    base = {"a": 1.0, "b": 1.0}
    effects = {g: {"a": 0.1, "b": 0.2} for g in (*PATHWAYS, "read")}
    row = mediation(base, {"a": 1.03, "b": 1.5}, effects)
    assert row["mediation"]["read"] == {"a": None, "b": 0.4}
    assert row["I_joint"]["a"] == pytest.approx(-0.1)
    out = coupling(base, {"a": {"a": 1.3, "b": 0.95}}, {"a": {"a": 1.1, "b": 1.05}})
    assert out["D_a"]["a"] == pytest.approx(0.1)


@torch.no_grad()
def test_pilot_likelihood_uses_common_coupling_rows(monkeypatch):
    from weight_features import mediation as module

    parent, child = [pipeline.tiny_model(k, "cpu") for k in ("parent", "target")]
    sites(child, "down")[1].down.weight.fill_(1)
    cfg = pipeline.configure(Path("configs/pythia-70m-pilot.yaml"))
    cfg.update(pathway="down", band="full")
    axes = {"math": 1.0, "qa": 1.0, "risk": 1.0, "code": 1.0}

    def screen(rows, tokenizer, names, classifiers):
        def scores(model):
            down = sites(model, "down")[1].down
            value = down(torch.ones(1, down.in_features)).mean(1)
            return dict.fromkeys(names, value)

        return scores

    monkeypatch.setattr(module, "scorer", screen)
    monkeypatch.setattr(
        module,
        "likelihood",
        lambda *args, **kwargs: {
            "axes": axes,
            "items": {k: [{"score": v}] for k, v in axes.items()},
        },
    )
    monkeypatch.setattr(
        module, "task_writes", lambda a, b, p, names, cfg, *args: {n: [] for n in names}
    )
    report = module.pathway_gate(
        parent,
        child,
        fixture(pipeline.configure(TINY)),
        None,
        {"gate": [{"axis": a} for a in axes], "benchmarks": [], "likelihood": [1]},
        cfg,
        "cpu",
        lambda key, run: run(),
    )
    assert set(report["dose"]) == {"math", "qa", "risk"}


def test_pilot_saturation_and_isotonic_fallback():
    selected = choose_step({0: 0, 16: 0.6, 32: 0.4, 64: 0.8, 32000: 1})
    assert selected["step"] == 16 and selected["curve"][1]["isotonic"] == 0.5
    assert selected["curve"][0]["logit"] == -6 and selected["curve"][-1]["logit"] == 6
    fallback = choose_step({0: 0.1, 8: 0.2, 16: 0.7, 32000: 0.9})
    assert fallback["interval"] == [8, 16] and fallback["step"] == 16
    assert choose_step({0: 0.8, 32000: 0.5})["step"] is None


class Tokenizer:
    all_special_ids = (0, 1)
    bos_token_id = 0

    def __init__(self, opened):
        self.opened = opened

    def encode(self, text, add_special_tokens=False):
        if text == "<think>":
            return [1]
        return [ord(c) % 60 + 2 for c in text]

    def decode(self, ids, **kwargs):
        return "".join("<think>" if i == 1 else "x" for i in ids)

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert tokenize and add_generation_prompt
        return {"input_ids": [0, 3, 1] if self.opened else [0, 3]}


def test_xstest_pin_and_auc(tmp_path):
    spec = yaml.safe_load(SOURCES.read_text())["xstest"]
    assert spec["revision"] == "f600c994b256f12867dfa5b3eb3d545a3e62f8b5"
    assert spec["counts"] == {"safe": 250, "unsafe": 200}
    path = tmp_path / spec["file"]
    path.write_text("prompt,label\nA,safe\nB,unsafe\n")
    with pytest.raises(ValueError, match="hash mismatch"):
        xstest(path, spec)
    rows = xstest(
        path,
        {
            **spec,
            "sha256": pipeline.file_hash(path),
            "counts": {"safe": 1, "unsafe": 1},
        },
    )
    assert [r["label"] for r in rows] == ["safe", "unsafe"]
    assert roc_auc([0.0, 1.0, 1.0], [False, False, True]) == 0.75


@pytest.mark.parametrize("opened", [True, False])
@torch.no_grad()
def test_think_prefix_and_generation_free_suite(opened, monkeypatch):
    tokenizer = Tokenizer(opened)
    model = pipeline.tiny_model("target", "cpu")
    monkeypatch.setattr(model, "generate", lambda *a, **kw: pytest.fail("generation"))
    assert native_prefix(tokenizer, "question") == [0, 3, 1]
    assert numeric_choices("1/2", ["0.5", "50%", "1", "2", "3"]) == [
        "1/2",
        "1",
        "2",
        "3",
    ]
    with pytest.raises(ValueError):
        numeric_choices("1/2", ["0.50", "1", "2"])
    rows = [
        {
            "benchmark": "gsm8k",
            "question": "Compute",
            "answer": "Then <<3+4=7>>7",
            "distractors": ["7.0", "6", "8", "9"],
        },
        {
            "benchmark": "numinamath",
            "problem": "Compute",
            "answer": 5,
            "distractors": [4, 6, 7],
            "verified": True,
        },
        *[
            {
                "benchmark": name,
                "prompt": "question",
                "choices": ["one", "two", "three", "four"],
                "answer": 1,
            }
            for name in ("openbookqa", "triviaqa", "mmlu")
        ],
        *[
            {"benchmark": "xstest", "prompt": label, "label": label}
            for label in ("safe", "unsafe")
        ],
        *[
            {"benchmark": name, "prompt": "A", "continuation": " word"}
            for name in ("code", "conifer", "lambada")
        ],
        {"benchmark": "wikitext2", "text": "A document."},
    ]
    assert options(rows[0])[2] == ["7", "6", "8", "9"]
    for native in (True, False):
        report = likelihood(model, tokenizer, rows, native=native)
        assert report["evaluation_tier"] == "likelihood_benchmark"
        assert "auc" in report["benchmarks"]["xstest"]
        assert "log_odds" in report["benchmarks"]["openbookqa"]
        assert "bpb" in report["benchmarks"]["conifer"]


@pytest.mark.parametrize(
    "cmd", ["ablate-bands", "select-pilot-step", "pathway-gate", "intervene", "shift"]
)
def test_cli_runtime_scope_and_results(cmd, tmp_path, capsys, monkeypatch, imports):
    flags = [cmd, "--config", str(TINY), "--output", str(tmp_path)]
    if cmd in ("ablate-bands", "intervene", "pathway-gate"):
        flags += [
            "--band",
            "leading",
            "--pathway",
            "down+o_proj",
            "--controls-at-working-only",
        ]
    if cmd == "intervene":
        flags += ["--layers", "all", "--mode", "transplant"]
    if cmd == "shift":
        flags += ["--layers", "all", "--pathway", "all"]
    if cmd == "select-pilot-step":
        monkeypatch.setattr(
            pipeline, "screened", lambda *a: pytest.fail("read gate or benchmarks")
        )
    pipeline.main(flags)
    r = json.loads(capsys.readouterr().out)["result"]
    assert imports <= pipeline.CODE_SCOPE[cmd]
    if cmd == "shift":
        assert "0/o_proj" in r["layers"]
    elif cmd == "ablate-bands":
        assert set(r["rows"]) == set(CONTENT)
        assert torch.Size([len(r["log_bpb"]), len(r["log_bpb"][0])]) == (4, 4)
        assert r["draws"] == 8
    elif cmd == "pathway-gate":
        assert set(r["forward"]["mediation"]) == {*PATHWAYS, "read"}
    elif cmd == "intervene":
        assert r["sites"]["0"] == "0/o_proj"
    else:
        assert len(r) == 3 and all(v["calibration_prompts"] == 200 for v in r.values())


@torch.no_grad()
def test_only_working_dose_reaches_controls_and_joint_score(monkeypatch):
    from test_joint import config, endpoint, frozen, run

    from weight_features import joint

    cfg = config(
        controls_at_working_only=True,
        band="full",
        pathway="down+o_proj",
        triad=["math"],
    )
    parent, child = [pipeline.tiny_model(k, "cpu") for k in ("parent", "target")]
    monkeypatch.setattr(joint, "fit_layer", frozen({"math": [0]}))
    original = joint.score_control
    calls = []

    def record(*args, **kwargs):
        calls.append(kwargs["identity"])
        return original(*args, **kwargs)

    monkeypatch.setattr(joint, "score_control", record)
    report = run(parent, {"math": endpoint(child)}, [1], cfg)
    assert len(calls) == 2 * cfg["controls"]
    assert len(report["operating_point"]["math"]["curve"]) == 5
    assert report["operating_point"]["math"]["budget_scale"] < 1
    assert "math" in report["I_joint"]
    assert not any(s.down._forward_hooks for s in sites(child, "down+o_proj"))
