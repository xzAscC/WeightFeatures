"""Counterexamples from the independent v6 reviews, using only offline inputs."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from test_models import tiny

from weight_features import (
    ablation,
    capture,
    dose,
    experiments,
    joint,
    mediation,
    models,
    pipeline,
    routing,
    scoring,
    trace,
    trajectories,
)
from weight_features.data import CONTENT, Panel, fixture, pack_tensor, unpack_tensor
from weight_features.panelstats import alignment
from weight_features.readout import ridge_readouts
from weight_features.selectivity import Axis
from weight_features.sites import site_spectrum, sites, value_gauge
from weight_features.trajectories import Write

TINY = Path("configs/tiny.yaml")


def credits(
    monkeypatch, weights, contrasts, kind="o_proj", extra=False, matching="identity"
):
    monkeypatch.setattr(trajectories, "matrix_at", lambda cfg, row, *args: row["write"])
    key = f"1/{kind}"
    rows = {}
    for i, (w, raw) in enumerate(zip(weights, contrasts, strict=True)):
        axes = {"math": {"nu_raw": pack_tensor(raw), "valid": True}}
        if extra:
            axes["code"] = {"nu_raw": pack_tensor(raw.flip(1)), "valid": True}
        rows[i] = {"write": w, "sites": {key: {"axes": axes}}}
    return trajectories.site_credits(
        rows,
        list(rows),
        key,
        {
            "seed": 7,
            "model": "fixture",
            "rotation_draws": 12,
            "head_matching": matching,
        },
        None,
        "cpu",
    )


def test_independent_value_charts_and_whole_head_permutations(monkeypatch):
    def rand(*shape):
        return torch.randn(*shape, dtype=torch.double)

    weights, native, transformed, contrasts = [], [], [], []
    for _ in range(3):
        o, v, z = rand(4, 12, 3), rand(4, 3, 12), rand(4, 3, 2)

        def write(out, value):
            return Write(
                out.transpose(0, 1).flatten(1), values=value, gauge=value_gauge(value)
            )

        weights.append(write(o, v))
        native.append(z.flatten(0, 1).T)
        p = torch.randperm(4)
        a = rand(4, 3, 3) + torch.eye(3) * 3
        transformed.append(write((o @ a)[p], torch.linalg.solve(a, v)[p]))
        contrasts.append(torch.linalg.solve(a, z)[p].flatten(0, 1).T)
    before = credits(monkeypatch, weights, native, matching="hungarian")
    after = credits(monkeypatch, transformed, contrasts, matching="hungarian")
    for key, value in before["credits"].items():
        assert value[0] == pytest.approx(after["credits"][key][0], abs=1e-10), key
    torch.testing.assert_close(torch.tensor(before["rot"]), torch.tensor(after["rot"]))
    extended = credits(monkeypatch, weights, native, extra=True, matching="hungarian")
    for k, v in before["credits"].items():
        assert extended["credits"][k][1] == v[0]
    assert [r[1::2] for r in extended["rot"]] == before["rot"]


def test_gated_rescaling_preserves_credits_and_provenance(monkeypatch):
    torch.manual_seed(7)
    w = torch.randn(8, 12)
    raw = torch.randn(2, 12)
    scale = torch.tensor([0.25, 0.5, 1.0, 2.0, 4.0] * 3)[:12]
    old, equivalent = Write(w, torch.ones(12)), Write(w / scale, scale)
    row = credits(monkeypatch, [old, equivalent], [raw, raw * scale], "down")
    assert all(v == [[0.0]] for v in row["credits"].values())
    other, new = (
        Write(torch.randn_like(w), torch.ones(12)),
        Write(torch.randn_like(w), torch.ones(12)),
    )

    def report(end, contrast):
        return trajectories.frozen_provenance(
            [old, equivalent, end], old, new, contrast[:, None], ["math"], "1/down"
        )["bands"]["math/full"]

    assert report(other, raw[0]) == report(
        Write(other.weight / scale, scale), raw[0] * scale
    )
    assert report(other, raw[0])["steps"][0]["denominator"] == 0
    row = credits(monkeypatch, [Write(w), Write(w)], [raw, raw * 0], "down")
    assert row["valid"] == [[True], [False]]


def test_full_alignment_includes_numerical_complement():
    w = torch.diag(torch.tensor([1.0, 1.0e-8, 2.0e-9, 0.0]))
    site = SimpleNamespace(kind="down", W_down=w, index=0, name="0/down")
    cfg = {"seed": 1, "rotation_draws": 8}
    plan = trace.trace_plan(site, cfg, None)
    x, y = [torch.randn(4, 7) for _ in range(2)]
    chunks = [[{"contrasts": {"math": pack_tensor(z)}}] for z in (x, y)]
    result = trace.finish_trace(
        plan, chunks, samples=[], names=["math"], cfg=cfg, scales={}
    )
    assert result["numerical_complement_energy"] > 0
    assert result["full_frobenius_squared"] == w.double().square().sum().item()
    row = result["axes"]["math"]
    expected = alignment(w, x, y)
    assert row["A"]["full"] == pytest.approx(expected[0].item(), abs=1e-13)
    torch.testing.assert_close(
        unpack_tensor(row["permutation"]), expected[1:], atol=1e-13, rtol=0
    )
    assert row["haar_rank"] == row["p_rot"][0]


@torch.no_grad()
def test_biased_rotation_null_fails_both_calibrations(monkeypatch):
    def broken(squares, size, a, b, draws, rng):
        return (
            torch.randn(
                draws, len(squares), a.size(1), dtype=torch.double, generator=rng
            )
            - 1e6
        )

    cfg = {**pipeline.configure(TINY), "axes": ["math"], "rotation_draws": 200}
    monkeypatch.setattr(trace, "rotation_null", broken)
    report = trace.verify_rotation(tiny("gpt_neox", 5), fixture(cfg), cfg)
    for field in ("synthetic_haar", "step_zero_alignment"):
        assert not report[field + "_certified"]
        for kind in ("down", "o_proj"):
            assert report[field][kind]["sites"] >= 4
            assert report[field][kind]["p"] < 0.01
    report = trace.rotation_report({}, 200, 40000)
    assert report["step_zero_alignment_certified"] is None
    assert report["certification_tier"] == "synthetic_haar_no_step0"


def test_no_zero_filled_concepts_or_positive_placebos():
    grid = list(range(9))
    row = {
        "axes": list(CONTENT),
        "Y": {a: grid for a in CONTENT},
        "coverage_verified": True,
        "synthetic_haar_certified": True,
        "step_zero_alignment_certified": True,
        "built_data": True,
        "stage_training": {"coverage": "verified"},
        "calibration_gate": {
            "passed": True,
            "step_zero_certified": True,
            "detection_limit": dict.fromkeys(CONTENT, 0.1),
        },
    }
    models = {i: row.copy() for i in range(6)}
    tests = {
        "weight": {
            "holds_jointly": True,
            "holds_in_each_model": True,
            "intersection_union_p": 0.04,
        },
        "lag_-1": {"holds_jointly": False},
        "placebo": {"holds_jointly": False},
    }
    assert trajectories.confirmatory(models, tests, grid, False)
    for key in ("lag_-1", "placebo"):
        assert not trajectories.confirmatory(
            models, {**tests, key: {"holds_jointly": True}}, grid, False
        )
    assert trajectories.statistical_test(models, tests, grid)
    models[0]["step_zero_alignment_certified"] = None
    assert trajectories.unmet_conditions(models, False) == [
        "0/step_zero_alignment_certified"
    ]
    assert not trajectories.confirmatory(models, tests, grid, False)
    models[0]["coverage_verified"] = False
    assert not trajectories.confirmatory(models, tests, grid, False)
    assert (
        trajectories.panel_tests(models, {i: i // 2 for i in models}, grid)["status"]
        == "unresolved by this panel"
    )


def test_ridge_reuses_each_discovery_system(monkeypatch):
    x = torch.randn(320, 10)
    a = Axis.paired(80)
    calls = []
    original = torch.linalg.eigh

    def count(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(torch.linalg, "eigh", count)
    report = ridge_readouts(x, x, dict.fromkeys(CONTENT, (a, a)))
    assert all(report.values())
    assert len(calls) == 6


def test_zero_exchangeable_and_fp64_d2():
    a = torch.randn(1000)
    v = torch.randn(1000)
    null = a.repeat(200, 1)
    obs, p = mediation.d2_test(a, null, v)
    assert p == 1 and obs == pytest.approx((a.double() @ v.double()).item(), abs=1e-12)
    null[0] *= -1
    assert mediation.d2_test(a, null, v)[1] >= 200 / 201


def test_within_token_shift_leaves_se_and_shares_unchanged():
    tokens = torch.arange(160) % 5
    panel = Panel(
        [[i] for i in tokens.tolist()],
        poles=(torch.arange(160) % 3 == 0).long(),
        clusters=torch.arange(160),
        top_pool="eligible",
    )
    assert all(p.top_pool == "eligible" for p in experiments.split_calibration(panel))
    pieces = torch.randn(3, 160, 8, dtype=torch.double) + panel.poles[:, None] * 2
    offset = torch.randn(5, 8, dtype=torch.double)[tokens] * 100

    def measured(x):
        summary = routing.reduce_changes(panel, x, ["math"])
        return routing.fitted_shares([panel] * 2, [summary] * 2, "math")

    a, b = measured(pieces), measured(pieces + offset)
    for key in ("denominator", "standard_error", "shares"):
        assert a[key] == pytest.approx(b[key], abs=1e-10)


def test_directional_interaction_and_standardized_target_columns():
    assert joint.joint_interaction(5, 2, 3, 1, transplant=True) == 1
    assert joint.joint_interaction(5, 2, 3, 1, transplant=False) == -1
    row = {"math": 5.0, "qa": 2.0, "fluency": 100.0, "lambada": 100.0}
    base = dict.fromkeys(row, 0.0)
    scales = {**dict.fromkeys(row, 1.0), "math": 2.0}
    assert mediation.coupling(base, {"math": row}, scales=scales)["D_a"]["math"] == 0.5


def test_gsm_equation_and_think_boundary_and_actual_choice_ngrams():
    class Tokenizer:
        all_special_ids = ()

        def encode(self, x, **kw):
            return list(map(ord, x))

        def decode(self, x, **kw):
            return "".join(map(chr, x))

        def apply_chat_template(self, messages, **kw):
            return self.encode(messages[0]["content"] + "<think>")

    tok = Tokenizer()
    row = {
        "benchmark": "gsm8k",
        "question": "Half of 48?",
        "answer": "Step <<48/2=24>>",
        "distractors": ["12", "23", "25"],
    }
    for native in (False, True):
        choices, _, _ = scoring.render(tok, row, native=native)
        full = tok.decode(choices[0][0] + choices[0][1])
        assert full.endswith("<<48/2=24")
        assert ("</think>\n<<" in full) == native
    row = {
        "benchmark": "mmlu",
        "question": "abcdefghijklmnop",
        "choices": ["hello", "two", "three", "four"],
        "answer": 0,
    }
    (prefix, suffix), *_ = scoring.render(tok, row)[0]
    ids, spans = scoring.rendered_sequences(row, tok)
    assert tok.decode(suffix) == " hello"
    assert prefix + suffix in ids and tuple((prefix + suffix)[-13:]) in spans


@torch.no_grad()
def test_neox_only_one_head_value_drifts_then_both_charts_are_permuted(monkeypatch):
    import copy

    pair = [tiny("gpt_neox", 2)]
    pair.append(copy.deepcopy(pair[0]))
    pair[1].gpt_neox.layers[1].attention.query_key_value.weight.view(4, 3, 8, 32)[
        0, 2
    ].add_(torch.randn(8, 32) * 0.01)
    labels = [torch.randn(8, 2) for _ in range(2)]
    ids = torch.arange(32).reshape(8, 4)

    def evaluate():
        raw, outputs, weights = [], [], []
        for m, c in zip(pair, labels, strict=True):
            attn = m.gpt_neox.layers[1].attention
            hook = attn.dense.register_forward_pre_hook(
                lambda _, args, c=c: raw.append(c.T @ args[0][:, -1])
            )
            outputs.append(m(ids).logits)
            hook.remove()
            weights.append(trajectories.fixture_write(m, "1/o_proj"))
        return outputs, credits(monkeypatch, weights, raw)

    before, first = evaluate()
    perm = torch.randperm(8)
    for m in pair:
        attn = m.gpt_neox.layers[1].attention
        for w in (attn.query_key_value.weight, attn.query_key_value.bias):
            v = w.view(4, 3, 8, -1)[0, 2]
            v.copy_(v[perm])
        out = attn.dense.weight[:, :8]
        out.copy_(out[:, perm])
    after, second = evaluate()
    torch.testing.assert_close(before, after)
    for key in ("weight", "input"):
        assert first["credits"][key][0] == pytest.approx(
            second["credits"][key][0], abs=1e-6
        )


@torch.no_grad()
@pytest.mark.parametrize("kind", ["gpt_neox", "olmo2", "olmo3", "smollm3"])
def test_single_tensor_reader_matches_live_writes(kind, tmp_path, monkeypatch):
    from safetensors.torch import save_file

    from weight_features.sites import canonical, site_gauge

    m = tiny(kind)
    m.config.to_json_file(tmp_path / "config.json", use_diff=False)
    save_file(
        {k: v.clone() for k, v in m.state_dict().items()},
        tmp_path / "model.safetensors",
    )
    for module in (models, trajectories, pipeline):
        monkeypatch.setattr(module, "snapshot", lambda **spec: tmp_path)
    spec = {"repo": "tiny"}
    original = pipeline.weight_identity(spec)
    for layer in models.layers(m):
        layer.canonicalize(raw=False)
    for site in sites(m, "down+o_proj"):
        w = trajectories.read_write(spec, site.name, "cpu")
        torch.testing.assert_close(
            w.matrix(w), canonical(site.W_down, site_gauge(site))
        )
    path = tmp_path / "model.safetensors"
    with path.open("r+b") as f:
        f.seek(-1, 2)
        value = f.read(1)
        f.seek(-1, 2)
        f.write(bytes([value[0] ^ 1]))
    other = pipeline.weight_identity(spec)
    assert other["files"] == original["files"] and other["sha256"] != original["sha256"]


@torch.no_grad()
def test_quantization_floor_uses_released_bfloat16(monkeypatch):
    from weight_features import sites as module
    from weight_features.spectral import quantization_floor

    old, new = [sites(tiny("gpt_neox"))[0] for _ in range(2)]
    released = {s: s.W_down.bfloat16() for s in [old, new]}
    monkeypatch.setattr(module, "released_write", released.__getitem__)
    expected = quantization_floor(released[new], released[old])
    assert expected > 0
    assert site_spectrum(new, "full", parent=old).quant_floor == expected


@torch.no_grad()
def test_isotropic_complement_and_residual_control_matching():
    eye = torch.eye(8)
    assert len(ablation.proj_delete(eye[:, :1], eye, torch.Generator())) == 8
    outlier = eye.clone()
    outlier[0, 0] = 2
    assert not ablation.proj_delete(eye[:, :1], outlier, torch.Generator())
    m = tiny("olmo2")
    s = sites(m)[0]
    s.mlp_post.weight[0] = 7.0
    spec = site_spectrum(s, "full")
    q = torch.eye(len(spec.s), dtype=torch.double)
    target, control = [ablation.project(spec, q[:, i : i + 1]) for i in range(2)]
    panel = Panel(torch.randint(1, 60, (32, 5)).tolist())
    cfg = {"batch": 16, "capture_rows": 10}

    def save(label, fn):
        return fn()

    energy = dose.measure_edits(m, [(s, target, 0.4)], panel, cfg, save, "target")
    check = dose.match_controls(m, [(s, control)], energy, panel, cfg, save, "control")
    assert check["matched"]
    scale = check["sites"][s.name]["scale"]
    assert abs(scale - 0.4) > 0.001
    actual = dose.measure_edits(m, [(s, control, scale)], panel, cfg, save, "test")
    assert actual[0].mean().item() == pytest.approx(energy[0].mean().item(), rel=1e-4)
    control.read.zero_()
    assert not dose.match_controls(
        m, [(s, control)], energy, panel, cfg, save, "broken"
    )["matched"]


@torch.no_grad()
def test_outlier_site_is_dropped_from_target_and_all_controls(monkeypatch):
    from contextlib import contextmanager

    cfg = {
        **pipeline.configure(TINY),
        "raw": False,
        "band": "full",
        "pathway": "down+o_proj",
    }
    placed = []

    def fits(model, selected, *args):
        kept, outlier = selected[:2]
        spec = site_spectrum(kept, "full")
        c = ablation.project(spec, torch.eye(len(spec.s), dtype=torch.double)[:, :1])
        report = {name: {} for name in CONTENT}
        report["math"] = {
            kept.name: {"retained": True, "matched": True},
            outlier.name: {"retained": True, "matched": False},
        }
        comps = {name: [] for name in CONTENT}
        comps["math"] = [(kept, [c] * 9), (outlier, [c])]
        return comps, report

    @contextmanager
    def record(edits):
        placed.append([s.name for s, c, b in edits])
        yield

    monkeypatch.setattr(ablation, "fit_sites", fits)
    monkeypatch.setattr(ablation, "installed", record)
    monkeypatch.setattr(
        ablation, "document_losses", lambda m, p, *a: torch.ones(len(p.ids), 3)
    )
    report = ablation.ablate(cfg, fixture(cfg), None, "cpu", lambda k, fn: fn())
    row = report["rows"]["math"]
    assert row["matched"] and not report["matched"]
    assert (row["n_retained_sites"], row["n_matched_sites"]) == (2, 1)
    assert placed == [[], *([row["matched_sites"]] * 9)]
    assert len(row["control_draws"]) == 8


@torch.no_grad()
def test_joint_budget_is_invariant_to_inverse_value_rescaling():
    blocks = sites(tiny("gpt_neox"), "down+o_proj")
    components = [
        SimpleNamespace(read=torch.randn(1, s.W_down.size(1))) for s in blocks
    ]

    def budget():
        return dose.budget({0: 1.0, 1: 1.0}, blocks, components)

    before = budget()
    blocks[0].layer.block.attention.query_key_value.weight.view(4, 3, 8, -1)[:, 2].div_(
        10
    )
    components[0].read.mul_(10)
    assert budget() == pytest.approx(before, abs=1e-7)


def test_paired_bootstrap_and_byte_weighted_wiki(monkeypatch):
    rows = [
        {"benchmark": "wikitext2", "score": -1.0, "bits": 10.0, "bytes": 10},
        {"benchmark": "wikitext2", "score": -3.0, "bits": 90.0, "bytes": 30},
    ]
    rows.extend(
        {"benchmark": "xstest", "score": float(i), "label": l}
        for i, l in enumerate(["safe", "unsafe", "safe", "unsafe"])
    )
    monkeypatch.setattr(
        scoring,
        "score_item",
        lambda m, t, r, **kw: {
            k: v for k, v in r.items() if k not in ("benchmark", "label")
        },
    )
    report = scoring.likelihood(None, None, rows)
    assert report["benchmarks"]["wikitext2"]["bpb"] == 2.5
    assert report["xstest_unsafe"] == [False, True, False, True]
    assert len(report["items"]["xstest"]) == 4

    def samples(add):
        return mediation.bootstrap_axes(
            {"items": {"math": [{"score": i + add} for i in range(10)]}}, 50, 71
        )[1]["math"]

    assert mediation.interval(samples(1.0) - samples(0.0)) == pytest.approx([1.0, 1.0])


@pytest.mark.parametrize("cmd", ["trace", "shift", "ablate-bands", "pathway-gate"])
def test_resume_after_all_parts_before_summary(cmd, tmp_path, monkeypatch, capsys):
    flags = [
        cmd,
        "--config",
        str(TINY),
        "--output",
        str(tmp_path),
        "--capture-rows",
        "128",
        "--site-window",
        "1",
        "--time-limit",
        "0",
    ]
    if cmd == "trace":
        flags += ["--grid-n", "1"]
    elif cmd == "shift":
        flags += ["--pathway", "all", "--layers", "all"]
    else:
        flags += ["--pathway", "down+o_proj", "--band", "leading"]
    if cmd == "pathway-gate":
        group_gate = mediation.group_gate

        def force_screen(*args, **kwargs):
            if len(kwargs["groups"]) == 1:
                return {"eligible": {"math": True}}
            return group_gate(*args, **kwargs)

        monkeypatch.setattr(mediation, "group_gate", force_screen)
    original = pipeline.shard

    def interrupted(path, command, key, fn):
        if command == cmd:
            fn()
            raise TimeoutError("interrupted before summary")
        return original(path, command, key, fn)

    monkeypatch.setattr(pipeline, "shard", interrupted)
    with pytest.raises(TimeoutError, match="interrupted before summary"):
        pipeline.main(flags)

    def forbidden(*a, **kw):
        pytest.fail("repeated completed work")

    if cmd == "pathway-gate":
        assert list(tmp_path.glob("*/parts/pathway-gate/task-*.json"))
    monkeypatch.setattr(pipeline, "shard", original)
    monkeypatch.setattr(trace, "capability", forbidden)
    monkeypatch.setattr(capture, "site_inputs", forbidden)
    monkeypatch.setattr(routing, "site_inputs", forbidden)
    pipeline.main(flags)
    assert capsys.readouterr().out


def test_trajectory_staging_and_single_file_step(monkeypatch):
    import sys

    monkeypatch.syspath_prepend("scripts")
    import stage_hf

    staged = []
    monkeypatch.setattr(
        stage_hf, "stage", lambda hub, spec, **kw: staged.append((spec, kw))
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["stage_hf", "--config", "configs/trajectories.yaml", "--only", "models"],
    )
    stage_hf.main()
    weights = {s["revision"] for s, kw in staged if kw.get("weights")}
    table = trace.schedule()
    assert all(
        p["revision"] in weights
        for m in table["models"].values()
        for p in m["checkpoints"]
    )
    pilot = pipeline.configure(Path("configs/pythia-70m-pilot.yaml"))
    assert {s["revision"] for s in pipeline.pilot_specs(pilot).values()} <= weights
    assert any("Think" in s["repo"] and kw["tokenizer"] for s, kw in staged)
    assert table["models"]["smollm3-3b"]["post_training"]["stage"] == "mid_training"
    staged.clear()
    sys.argv.extend(["--model", "smollm3-3b", "--tier", "A0"])
    stage_hf.main()
    assert all("pythia" not in s["repo"] for s, _ in staged)
    repo, rev = next(iter(models.SINGLE_FILES))
    with pytest.raises(ValueError, match="recorded step"):
        models.check_single_step(repo, rev, 1)


def test_frozen_parent_metric_and_per_axis_provenance():
    torch.manual_seed(281)
    scale = torch.linspace(0.5, 1.5, 12)
    anchor = Write(torch.randn(8, 12), scale)
    end = Write(torch.randn(8, 12), scale * 2)
    old, new = [Write(torch.randn(8, 12), scale) for _ in range(2)]
    raw = torch.randn(12, 2)

    def report(middle, names, x):
        return trajectories.frozen_provenance(
            [anchor, middle, end], old, new, x, names, ("m", "1/down")
        )["bands"]["math/full"]

    expected = report(anchor, ["math"], raw[:, 1:])
    actual = report(Write(anchor.weight / 2, scale * 2), ["code", "math"], raw)
    assert expected == actual
    assert actual["steps"][0]["denominator"] == 0
    assert actual["steps"][1]["credit"] == pytest.approx(1.0)


def test_partial_window_resumes_only_missing_ranges(monkeypatch):
    storage = {}

    def save(k, fn):
        if k not in storage:
            storage[k] = fn()
        return storage[k]

    save.exists = storage.__contains__
    seen = []

    def record(model, selected, panel, batch):
        assert len(selected) <= 2 and len(panel.ids) <= 3
        seen.append((tuple(s.name for s in selected), panel.ids[0][0]))
        if len(seen) == 2:
            raise TimeoutError
        return {s.name: torch.tensor(panel.ids) for s in selected}

    monkeypatch.setattr(capture, "site_inputs", record)
    selected = [SimpleNamespace(name=str(i)) for i in range(3)]
    panel = Panel([[i] for i in range(7)])

    def run():
        return list(
            capture.projected_sites(
                None,
                selected,
                [panel],
                {"site_window": 2, "capture_rows": 3, "batch": 3},
                save,
                lambda s: s.name,
                lambda s: None,
                lambda plan, z, i, start: z.sum().item(),
                lambda plan, parts: sum(parts[0]),
            )
        )

    with pytest.raises(TimeoutError):
        run()
    assert [r for s, r in run()] == [21] * 3
    assert seen.count((("0", "1"), 0)) == 1
    assert seen.count((("0", "1"), 3)) == 2


@pytest.mark.parametrize(
    "command", ["track", "shift", "intervene", "ablate-bands", "pathway-gate"]
)
def test_gate_summary_and_manifest_invalidate_saved_results(
    command, tmp_path, monkeypatch, capsys
):
    import json

    from weight_features.data import digest

    inputs = {k: digest(k) for k in ("panel", "gate", "benchmarks", "stage-training")}

    def resolve(args, cfg):
        cfg["catalog"] = {"stage-training": []}
        return dict(inputs), None, None, None

    monkeypatch.setattr(pipeline, "resolve_inputs", resolve)

    def execute(args, cfg, *a, **kw):
        return {
            "passed": True,
            "step_zero_certified": True,
            "initial_step": 0,
            "detection_limit": {"math": 1},
        }

    monkeypatch.setattr(pipeline, "execute", execute)

    def run(cmd):
        pipeline.main(
            [
                cmd,
                "--config",
                "configs/pythia-70m-pilot.yaml",
                "--data",
                str(tmp_path),
                "--output",
                str(tmp_path),
            ]
        )
        return json.loads(capsys.readouterr().out)

    path = Path(run("sanity")["path"])
    first = run(command)
    assert first["path"] == run(command)["path"]
    gate = json.loads(path.read_text())
    gate["result"]["detection_limit"]["math"] = 2
    gate["digest"] = digest(gate["result"])
    path.write_text(json.dumps(gate))
    second = run(command)
    assert second["path"] != first["path"]
    assert second["result"]["calibration_digest"] == gate["digest"]
    (tmp_path / "manifest.json").write_text(
        json.dumps({"files": {f"{k}.jsonl": v for k, v in inputs.items()}})
    )
    last = run(command)
    assert last["path"] != second["path"]
    if command in ("ablate-bands", "pathway-gate"):
        row = last["result"]
        assert row["checkpoints"] and row["lineage"] and row["calibration_gate"]
        assert row["mlp_read_only"] and not row["pretraining_coverage_verified"]
        if command == "ablate-bands":
            assert row["stage_training"]["coverage"] == "unverified_pretraining"


def test_pilot_checks_short_openings_not_only_documents(monkeypatch, tmp_path):
    import transformers

    from weight_features import data, pilot

    class Tokenizer:
        all_special_ids = ()

        def encode(self, text, **kw):
            return [int(s) for s in text.split()]

    tok = Tokenizer()
    monkeypatch.setattr(
        transformers.AutoTokenizer, "from_pretrained", lambda *a, **kw: tok
    )
    monkeypatch.setattr(pilot, "snapshot", lambda **kw: tmp_path)
    monkeypatch.setattr(pilot, "classifier_files", lambda *a: [])
    monkeypatch.setattr(pipeline, "weight_identity", lambda *a: None)
    excluded = data.Exclusions()
    excluded.add({}, [[7, 2, 3, 4, 55, 66, 77, 88, 99, 100, 101, 102, 103]])
    monkeypatch.setattr(data, "screened", lambda *a: (excluded, None, None))
    rows = [
        {"split": "calibration", "text": f"{i} 2 3 4 5", "doc": str(i), "axis": a}
        for a in data.ATTRIBUTES
        for i in range(201)
    ]
    for key in ("panel", "gate", "benchmarks", "stage-training"):
        (tmp_path / f"{key}.jsonl").write_text("")
    monkeypatch.setattr(pilot, "records", lambda *a: rows)
    args = SimpleNamespace(config=Path("configs/pythia-70m-pilot.yaml"), data=tmp_path)
    _, prompts, _, _ = pilot.pilot_inputs(args, pipeline.configure(args.config))
    assert all(len(v) == 200 and "7 2 3 4" not in v for v in prompts.values())


def test_offline_builder_checks_all_six_tokenizers(tmp_path, monkeypatch):
    import json

    import yaml

    monkeypatch.syspath_prepend("scripts")
    import build_likelihood_data as builder

    from weight_features.data import Exclusions

    class Tokenizer:
        all_special_ids = ()
        chat_template = "template"
        bos_token_id = 1

        def encode(self, text, **kw):
            return list(map(ord, text))

        def decode(self, ids, **kw):
            return "".join(map(chr, ids))

        def apply_chat_template(self, messages, **kw):
            return self.encode(messages[0]["content"] + "<think>")

        def get_vocab(self):
            return {"a": 1}

    tok = Tokenizer()
    rows = {
        "gsm8k": [{"question": "Half of 48?", "answer": "Step <<48/2=24>>"}],
        "numinamath": [
            {"problem": "Compute this", "answer": "41", "solution": r"\boxed{41}"}
        ],
        "code": [{"content": "abcd" * 100}],
        "conifer": [{"prompt": "A simple format task"}],
        "triviaqa": [
            {"question": f"Trivia {v}", "answer": {"value": v, "aliases": []}}
            for v in "abcd"
        ],
        "lambada": [{"text": "A simple word to complete"}],
        "wikitext2": [{"text": "Some test corpus"}],
        "openbookqa": [
            {
                "question_stem": "Book question",
                "choices": {"label": list("ABCD"), "text": list("abcd")},
                "answerKey": "A",
            }
        ],
        "mmlu": [
            {
                "question": q,
                "choices": [
                    "hello" if q == "forbidden" else "fresh",
                    "two",
                    "three",
                    "four",
                ],
                "answer": 0,
                "subject": "history",
            }
            for q in ("forbidden", "allowed")
        ],
    }
    sources = yaml.safe_load(scoring.SOURCES.read_text())
    raw = {spec["path"]: rows[k] for k, spec in sources.items() if k != "xstest"}
    monkeypatch.setattr(builder, "cached_source", lambda s: iter(raw[s["path"]]))
    monkeypatch.setattr(builder, "snapshot_download", lambda *a, **kw: tmp_path)
    monkeypatch.setattr(builder, "snapshot", lambda **kw: tmp_path)
    monkeypatch.setattr(builder.AutoTokenizer, "from_pretrained", lambda *a, **kw: tok)
    (tmp_path / sources["xstest"]["file"]).write_text("synthetic")
    risk = [
        {"benchmark": "xstest", "prompt": "sample " + label, "label": label}
        for label in ["safe", "unsafe"]
    ]
    for module in (builder, scoring):
        monkeypatch.setattr(module, "xstest", lambda *a: risk)
    models = list(trace.schedule()["models"])
    from weight_features.data import SPLITS, measured_prefix

    monkeypatch.setattr(
        builder,
        "configure",
        lambda *a: {**pipeline.configure(*a), "axes": list(CONTENT)},
    )
    catalog = yaml.safe_load(Path("configs/datasets.yaml").read_text())
    for name in models:
        folder = tmp_path / name
        folder.mkdir()
        panel = []
        for split in SPLITS:
            for axis in CONTENT:
                panel.append(
                    {
                        "axis": axis,
                        "split": split,
                        "source": catalog[axis][0]["path"],
                        "doc": str(len(panel)),
                        "text": chr(0xE000 + len(panel)) * 20,
                    }
                )
        if name == models[-1]:
            first = panel[0]
            first["text"] = "forbidden in a different document"
            for doc in range(1000):
                first["doc"] = f"math{doc}"
                if (
                    len(measured_prefix(first, tok.encode(first["text"]), tok, 7)[0])
                    == 4
                ):
                    break
            assert doc < 999
        (folder / "panel.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in panel)
        )
        for k, text in (
            ("gate", "Question\nAnswer:"),
            ("stage-training", "training text"),
            ("benchmarks", "Independent\nResponse:"),
        ):
            (folder / f"{k}.jsonl").write_text(json.dumps({"text": text}))
    output = tmp_path / "out"
    counts = builder.build(tmp_path, output, 1)
    assert counts == dict.fromkeys(rows, 1)
    suite = scoring.load_suite(output, tok, Exclusions(), tok)
    assert [r["question"] for r in suite if r["benchmark"] == "mmlu"] == ["allowed"]
    manifest = json.loads((output / "likelihood-manifest.json").read_text())
    assert set(manifest["inputs"]) == set(models)
    assert all(row["panels"] for row in manifest["inputs"].values())
    first = (output / "likelihood.jsonl").read_bytes()
    builder.build(tmp_path, output, 1)
    assert (output / "likelihood.jsonl").read_bytes() == first


@torch.no_grad()
def test_capture_uses_scaled_output_tolerance(monkeypatch):
    m = tiny("gpt_neox")
    s = sites(m)[0]

    def drift(module, args, output):
        y = output.clone()
        y[..., 0] = 100.0
        y[..., 1] = 0.002
        return y

    s.down.weight[:2].zero_()
    s.down.bias[0] = 100.0
    s.down.bias[1] = 0.0
    handle = s.down.register_forward_hook(drift)
    try:
        assert capture.site_inputs(m, [s], Panel([[1, 2]]), 1)[s.name].shape == (1, 48)
    finally:
        handle.remove()


@pytest.mark.parametrize(("mode", "wide"), [("anchors", False), ("all", True)])
def test_readout_modes_outside_anchors_and_time_limit(
    tmp_path, monkeypatch, mode, wide
):
    import json
    import signal

    calls = []
    monkeypatch.setattr(signal, "alarm", calls.append)
    pipeline.main(
        [
            "trace",
            "--config",
            str(TINY),
            "--grid-n",
            "4",
            "--readout-mode",
            mode,
            "--time-limit",
            "0",
            "--output",
            str(tmp_path),
        ]
    )
    assert calls == [0, 0]
    row = json.loads((tmp_path / "trace/pythia-70m/4.json").read_text())["result"][
        "sites"
    ]["1/down"]["axes"]["math"]
    assert row["A"]["full"] is not None and row["readout"]["leading"] is not None
    for band in ("full", "subleading"):
        assert (row["readout"][band] is not None) == wide


@pytest.mark.parametrize(
    ("stage", "native"), [("think_sft", True), ("rl_zero_math", False)]
)
def test_native_tokenizer_is_stage_specific(tmp_path, monkeypatch, stage, native):
    class Inspected(Exception):
        pass

    def inspect(args, cfg):
        assert cfg["native_think"] is native
        raise Inspected

    monkeypatch.setattr(pipeline, "preflight", inspect)
    with pytest.raises(Inspected):
        pipeline.main(
            [
                "pathway-gate",
                "--config",
                "configs/olmo3-7b.yaml",
                "--stage",
                stage,
                "--likelihood-data",
                str(tmp_path),
                "--preflight",
            ]
        )
