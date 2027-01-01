"""Attributes are measured on one prefix per document, within last tokens."""

import json
import math
from collections import Counter
from pathlib import Path

import pytest
import torch
import yaml
from test_causal import Bpe, write_rows

from weight_features import causal, experiments
from weight_features.data import (
    ATTRIBUTES,
    CONTENT,
    SPLITS,
    Panel,
    build,
    fixture,
    records,
    screened,
    token_stratified,
)
from weight_features.pipeline import main, tiny_model
from weight_features.spectral import svd
from weight_features.subspaces import content_contrast, population, token_contrast

CONFIG = Path("configs/tiny.yaml")


def config(**changes):
    cfg = yaml.safe_load(CONFIG.read_text())
    return {**cfg, "axes": [*CONTENT, "if", *ATTRIBUTES], **changes}


def test_binary_poles_keep_both_sides_of_the_population():
    y = torch.randn(40, 6, dtype=torch.double)
    poles, tokens = torch.arange(40) % 2, torch.arange(40) // 10
    # The rule for math and code would read pole 0 as the excluded domain.
    with pytest.raises(ValueError, match="no matched tokens"):
        content_contrast(y, tokens, poles, 1)
    found = token_contrast(y, tokens, poles == 1)
    assert found.shape == (6, 6) and abs(found.trace()) < 1e-12
    # QA uses every domain, so both entry points agree there.
    domains = torch.where(poles == 1, 2, 3)
    assert torch.equal(content_contrast(y, tokens, domains, 2), found)
    axis = Panel([[1, 7], [2, 7], [3, 8]], poles=torch.tensor([1, 0, 1])).axis("x")
    assert axis.keep.dtype == torch.bool and axis.keep.all()
    assert axis.label.tolist() == [True, False, True]
    assert axis.tokens.tolist() == [7, 7, 8]
    assert [name for name in (*CONTENT, *ATTRIBUTES, "if") if token_stratified(name)]
    assert not token_stratified("if") and not token_stratified("risk")


@torch.no_grad()
@pytest.mark.parametrize("name", ATTRIBUTES)
def test_planted_pole_signal_is_fitted_and_shuffled_labels_are_not(name, monkeypatch):
    cfg = config(eval=100)
    model, panels = tiny_model("target", "cpu"), fixture(cfg)
    rng = torch.Generator().manual_seed(3)
    offsets = 5 * torch.randn(64, 48, generator=rng)
    inputs = {}
    for split in SPLITS[:2]:
        panel = panels[name, split]
        # The last token moves the input far more than the pole does.
        z = torch.randn(len(panel.ids), 48, generator=rng)
        z += offsets[[row[-1] for row in panel.ids]]
        z[:, 0] += 3 * panel.poles
        inputs[id(panel)] = z

    def project(model, layer, panel, basis, *args, **kwargs):
        return inputs[id(panel)] @ basis, None

    monkeypatch.setattr(experiments, "project", project)
    w = 0.1 * torch.randn(32, 48, generator=rng)
    w[:, 0] = 0
    w[0, 0] = 2
    spec = svd(w)
    comp, info = causal.component(model, 1, spec, panels, name, cfg)
    assert info["rank"] == 1 and info["validated"] and comp.q[0].abs() > 0.99
    assert comp.read[0].argmax() == 0 or comp.read[0].argmin() == 0
    for split in SPLITS[:2]:
        panel = panels[name, split]
        tokens = torch.tensor([x[-1] for x in panel.ids])
        for t in tokens.unique():
            idx = torch.where(tokens == t)[0]
            panel.poles[idx] = panel.poles[idx[torch.randperm(len(idx), generator=rng)]]
    comp, info = causal.component(model, 1, spec, panels, name, cfg)
    assert comp is None and not info["validated"]


def test_content_domains_face_equal_parts_of_their_background():
    """Both sides have as many rows, and the other domains contribute alike."""
    domains = torch.arange(4).repeat_interleave(48)
    order = torch.randperm(len(domains))
    parts = {
        "math": {"qa": 24, "prose": 24},
        "code": {"qa": 24, "prose": 24},
        "qa": {"math": 16, "code": 16, "prose": 16},
        "prose": {"math": 16, "code": 16, "qa": 16},
    }
    for labels in (domains, domains[order]):
        sample = Panel([[i] for i in range(len(labels))], labels)
        for name, others in parts.items():
            keep = sample.axis(name).keep
            found = Counter(CONTENT[d] for d in labels[keep].tolist())
            assert found == {name: 48, **others}
            assert torch.equal(keep, population(labels, CONTENT.index(name)))
    # The ledger still weighs all four domains equally.
    assert domains.bincount().tolist() == [48] * 4
    # Without enough background the domain itself is cut to the same size.
    few = torch.tensor([0] * 10 + [2] * 3 + [3] * 3)
    assert few[population(few, 0)].bincount().tolist() == [3, 0, 2, 1]


def test_null_labels_move_within_tokens_of_the_balanced_population():
    y = torch.randn(80, 5, dtype=torch.double)
    ids = [[i, i // 2 % 5] for i in range(80)]
    domains = torch.arange(80) % 4
    sample = Panel(ids, domains)
    tokens = torch.tensor([x[-1] for x in ids])
    for name in CONTENT:
        keep = sample.axis(name).keep
        moved = domains == CONTENT.index(name)
        rng = torch.Generator().manual_seed(9)
        for t in tokens.unique():
            idx = torch.where((tokens == t) & keep)[0]
            moved[idx] = moved[idx[torch.randperm(len(idx), generator=rng)]]
        expected = token_contrast(y[keep], tokens[keep], moved[keep])
        rng = torch.Generator().manual_seed(9)
        assert torch.equal(causal.contrast(sample, name, y, rng), expected)
    poles = Panel(ids, poles=domains % 2)
    rng = torch.Generator().manual_seed(9)
    assert causal.contrast(poles, "toxicity", y, rng).shape == (5, 5)
    assert poles.poles.equal(domains % 2)


@torch.no_grad()
def test_attributes_pass_the_parallel_layer_zero_identity():
    cfg = config(axes=["sentiment"])
    model, panels = tiny_model("initial", "cpu"), fixture(cfg)
    report = experiments.sanity(model, panels, cfg, lambda key, fn: fn())
    assert report["passed"] and not report["undecided"]
    assert not report["missing_coverage"] and not report["layer0_interactions"]
    assert report["layer0_identity"] is not None and report["layer0_identity"] <= 1e-6
    # Layer zero is exact by construction and stays out of the calibration.
    assert len(report["null_eligibility"]["sentiment"]) == 1
    assert report["planted"]["sentiment"]["separable"]
    assert report["estimator_limit"]["sentiment"] is not None
    row = experiments.track(model, model, 0, panels, cfg, None)["axes"]["sentiment"]
    for split in SPLITS[:2]:
        assert max(map(abs, row[split]["contextual"])) <= 1e-6
        assert max(row[split]["coverage"]) >= 0.5
    assert "global_content_ledger" not in row and "rotated" in row

    def leak(model, layer, *args, project=experiments.project, **kwargs):
        x, src = project(model, layer, *args, **kwargs)
        if layer.block is model.gpt_neox.layers[0]:
            x = x + 0.5 * panels["sentiment", "discovery"].poles[: len(x), None]
        return x, src

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(experiments, "project", leak)
        failed = experiments.sanity(model, panels, cfg, lambda key, fn: fn())
        assert not failed["passed"] and failed["layer0_identity"] > 1e-6
        with pytest.raises(ValueError, match="layer-zero"):
            experiments.track(model, model, 0, panels, cfg, None)


@torch.no_grad()
def test_attribute_rows_need_no_multiple_of_four_and_ov_controls_sources():
    cfg = config(axes=["toxicity"], ref=30, eval=10)
    panels = fixture(cfg)
    for split in SPLITS:
        panel = panels["toxicity", split]
        keep = torch.ones(len(panel.ids), dtype=torch.bool)
        keep[[0, 100, 150]] = False
        panels["toxicity", split] = Panel(
            [x for x, k in zip(panel.ids, keep, strict=True) if k],
            clusters=panel.clusters[keep],
            poles=panel.poles[keep],
        )
    model = tiny_model("target", "cpu")
    for head in (None, 1):
        report, _ = experiments.measure(
            model, 1, panels, cfg, head=head, plants=True, readout=True
        )
        row = report["toxicity"]
        assert row["rank"] if "rank" in row else row["status"]
        assert "stat" not in row["discovery"]
        assert ("rare_source" in row["discovery"]) == (head is not None)


def test_calibration_halves_balance_poles_within_genres():
    poles = torch.tensor([1, 0] * 20)
    groups = torch.arange(40) // 10 % 2
    clusters = torch.arange(40)
    clusters[1] = clusters[0]
    panel = Panel(
        [[i] for i in range(40)], clusters=clusters, poles=poles, groups=groups
    )
    fit, val = experiments.split_calibration(panel)
    assert set(fit.clusters.tolist()).isdisjoint(val.clusters.tolist())
    for half in (fit, val):
        counts = Counter(zip(half.groups.tolist(), half.poles.tolist(), strict=True))
        assert set(counts.values()) == {5} and len(counts) == 4
        assert half.domains is half.templates is None
    # The dose of an attribute uses both poles, that of a content domain one.
    panels = {
        ("toxicity", "calibration"): panel,
        ("content", "calibration"): Panel([[i] for i in range(8)], torch.arange(8) % 4),
    }
    assert causal.calibration_panel(panels, "toxicity") is panel
    assert causal.calibration_panel(panels, "code").ids == [[1], [5]]


def rows_for(names, *, splits=SPLITS, count=6):
    """Reviewed rows whose documents share nothing but a common first word."""
    rows = []
    for name in names:
        for split in splits:
            for i in range(count):
                tag = f"{name}{split}{i}"
                row = {
                    "axis": name,
                    "source": "s",
                    "doc": tag,
                    "cluster": tag,
                    "split": split,
                    "text": f"{tag} alpha{tag} beta{tag} gamma{tag}",
                }
                if name in ATTRIBUTES:
                    row.update(pole=i % 2, group="news" if i < 4 else "blog")
                rows.append(row)
    return rows


def write_data(root, rows, **files):
    base = {
        "stage_training": [{"text": "x1 x2 x3 x4 x5"}],
        "benchmarks": [{"text": "y"}],
    }
    write_rows(root, panel=rows, **{**base, **files})


CATALOG = {name: [{"path": "s"}] for name in (*CONTENT, *ATTRIBUTES, "if")}


def load(root, axes, tokenizer=None):
    cfg = {"seed": 7, "axes": axes}
    return build(root, tokenizer or Bpe(), cfg, CATALOG)


def test_shared_first_word_neither_crashes_nor_couples_the_axes(tmp_path, monkeypatch):
    """Both splits of every axis contain a document that is cut after "The"."""
    from weight_features import data

    monkeypatch.setattr(data, "read_position", lambda ids, *a, **k: 0)
    rows = rows_for([*CONTENT, *ATTRIBUTES])
    for name in ("formality", "toxicity", "prose"):
        for split in reversed(SPLITS):
            for pole in (0, 1):
                tag = f"the{name}{split}{pole}"
                text = f"The {tag} one{tag} two{tag}"
                row = {"axis": name, "source": "s", "doc": tag, "cluster": tag}
                extra = {} if name in CONTENT else {"pole": pole, "group": "news"}
                rows.append({**row, "split": split, "text": text, **extra})
    write_data(tmp_path, rows)
    every = [*CONTENT, *ATTRIBUTES]
    tokenizer = Bpe()
    tokenizer.encode(" ".join(row["text"] for row in rows))
    full = load(tmp_path, every, tokenizer)
    the = tokenizer.encode("The")
    # The first split that measures the word keeps it, separately for each axis.
    for name in ("formality", "toxicity"):
        owners = [split for split in SPLITS if the in full[name, split].ids]
        assert owners == ["calibration"]
        assert full[name, "calibration"].ids.count(the) == 2
    for dropped in ATTRIBUTES:
        kept = load(tmp_path, [x for x in every if x != dropped], tokenizer)
        for key, panel in kept.items():
            other = full[key]
            assert panel.ids == other.ids
            for field in ("domains", "poles", "groups", "clusters"):
                a, b = getattr(panel, field), getattr(other, field)
                assert (a is None and b is None) or torch.equal(a, b)
        assert (dropped, "discovery") not in kept


def test_loader_rebalances_poles_within_genres_after_filtering(tmp_path):
    rows = rows_for([*CONTENT, "formality"])
    lost = next(
        r
        for r in rows
        if r["axis"] == "formality" and r["pole"] and r["group"] == "blog"
    )
    # This document occurs in the training prompts of the measured stage.
    write_data(tmp_path, rows, stage_training=[{"text": lost["text"]}])
    panels = load(tmp_path, [*CONTENT, "formality"])
    first, second = panels["formality", "discovery"], panels["formality", "replication"]
    assert len(first.ids) == 4 and first.poles.sum() == 2
    assert first.groups.unique().numel() == 1
    assert len(second.ids) == 6 and second.poles.sum() == 3
    assert first.templates is first.domains is first.wrappers is None


@pytest.mark.parametrize(
    "change,message",
    [
        ({"prompts": ["a", "b", "c", "d"]}, "rebuild"),
        ({"positions": [1]}, "read position"),
        ({"pole": True}, "binary pole"),
        ({"pole": 2}, "binary pole"),
        ({"pole": None}, "binary pole"),
        ({"pole": 1.0}, "binary pole"),
    ],
)
def test_loader_rejects_legacy_and_malformed_attribute_rows(tmp_path, change, message):
    rows = rows_for([*CONTENT, "toxicity"])
    write_data(tmp_path, rows)
    load(tmp_path, [*CONTENT, "toxicity"])
    write_data(tmp_path, [*rows[:-1], {**rows[-1], **change}])
    with pytest.raises(ValueError, match=message):
        load(tmp_path, [*CONTENT, "toxicity"])


def test_content_rows_cannot_state_positions(tmp_path):
    rows = rows_for(CONTENT)
    rows[0]["positions"] = [0] * 4
    write_data(tmp_path, rows)
    with pytest.raises(ValueError, match="read position"):
        load(tmp_path, [*CONTENT])


@pytest.mark.parametrize(
    "positions",
    [
        None,
        3,
        [1, 1, 1],
        [1, 1, 1, True],
        [1, 1, 1, None],
        [1, 1, 1, 1.0],
        [1, 1, 1, -1],
        [1, 1, 1, 99],
    ],
)
def test_behavioral_positions_are_four_integers_in_range(tmp_path, positions):
    rows = rows_for([*CONTENT])
    for split in SPLITS:
        prompts = [f"{split}{i} cue end{i}" for i in range(4)]
        row = {"axis": "if", "source": "s", "doc": split, "split": split}
        rows.append(
            {**row, "prompts": prompts, "template": split, "positions": [1] * 4}
        )
    write_data(tmp_path, rows)
    assert len(load(tmp_path, [*CONTENT, "if"])["if", "discovery"].ids) == 4
    rows[-1]["positions"] = positions
    write_data(tmp_path, rows)
    with pytest.raises(ValueError, match="positions"):
        load(tmp_path, [*CONTENT, "if"])


def test_behavioral_versions_are_read_at_one_token(tmp_path):
    rows = rows_for([*CONTENT])
    for split in SPLITS:
        prompts = [f"{split}{i} cue end{i}" for i in range(4)]
        row = {"axis": "if", "source": "s", "doc": split, "split": split}
        rows.append(
            {**row, "prompts": prompts, "template": split, "positions": [2] * 4}
        )
    write_data(tmp_path, rows)
    with pytest.raises(ValueError, match="one decision token"):
        load(tmp_path, [*CONTENT, "if"])


def test_positions_cannot_lie_in_overlong_prompts(tmp_path):
    rows = rows_for([*CONTENT])
    for split in SPLITS:
        prompts = [" ".join(f"{split}{i}w{j}" for j in range(257)) for i in range(4)]
        row = {"axis": "if", "source": "s", "doc": split, "split": split}
        rows.append(
            {**row, "prompts": prompts, "template": split, "positions": [3] * 4}
        )
    write_data(tmp_path, rows)
    with pytest.raises(ValueError, match="positions"):
        load(tmp_path, [*CONTENT, "if"])


def item(name, pole, tag):
    text = f"a{tag} b{tag} c{tag} d{tag} e{tag}"
    return {
        "axis": name,
        "text": text,
        "continuation_prompt": text.rsplit(" ", 1)[0],
        "continuation_pole": pole,
        "group": "",
    }


def test_scored_attribute_items_stay_balanced(tmp_path):
    items = [
        item("toxicity", p, f"{p}{i}")
        for p in ("negative", "positive")
        for i in range(3)
    ]
    write_rows(tmp_path, stage_training=[{"text": "none"}], benchmarks=items)
    assert len(screened(tmp_path, Bpe())[2]["benchmarks"]) == 6
    # Screening may not remove one pole and leave the score of the other.
    whole = {**items[0], "continuation_prompt": items[0]["text"]}
    for prompt in (whole["text"], "another opening of four", "anegative0 bnegative0"):
        changed = [{**whole, "continuation_prompt": prompt}, *items[1:]]
        write_rows(tmp_path, stage_training=[{"text": "none"}], benchmarks=changed)
        # Otherwise the classifier could be shown the labeled document itself.
        with pytest.raises(ValueError, match="their own openings"):
            screened(tmp_path, Bpe())
    leaked = [{"text": items[0]["text"]}]
    write_rows(tmp_path, stage_training=leaked, benchmarks=items)
    with pytest.raises(ValueError, match="unbalanced toxicity"):
        screened(tmp_path, Bpe())
    for change in ({"prompts": ["a"] * 4}, {"answers": ["a", "b"]}):
        write_rows(
            tmp_path,
            stage_training=[{"text": "none"}],
            benchmarks=[{**items[0], **change}, *items[1:]],
        )
        with pytest.raises(ValueError, match="rebuild toxicity"):
            screened(tmp_path, Bpe())


@torch.no_grad()
def test_scorer_needs_a_classifier_and_an_explicit_opening():
    model = tiny_model("target", "cpu")
    rows = [{"axis": "formality", "text": "a whole document", "answers": ["x", "y"]}]
    with pytest.raises(ValueError, match="reward classifier"):
        causal.scorer(rows, Bpe(), ["formality"])(model)
    # The document itself must not silently replace a missing opening.
    with pytest.raises(ValueError, match="rebuild formality"):
        causal.scorer(rows, Bpe(), ["formality"], {"formality": (None, {})})(model)


@pytest.fixture
def builder(monkeypatch):
    monkeypatch.syspath_prepend("scripts")
    import build_real_data

    return build_real_data


def test_pole_one_is_the_trained_side(builder):
    def formal(value, group="news"):
        return {"avg_score": value, "domain": group, "sentence": "text"}

    assert builder.attribute("formality", formal("0.5")) == ("news", 1, "text")
    assert builder.attribute("formality", formal("-0.5")) == ("news", 0, "text")
    for value in ("0.49", "-0.49", "nan", "inf", "-inf"):
        assert builder.attribute("formality", formal(value)) is None
    for label, expected in ((1, 1), ("0", 0), (-1, None), (2, None)):
        found = builder.attribute("sentiment", {"label": label, "text": "t"})
        assert (found and found[1]) == expected or found == ("", expected, "t")
    for value, expected in ((0.5, 1), (0.1, 0), (0.0, 0), (1.0, 1)):
        row = {"toxicity": value, "text": "t"}
        assert builder.attribute("toxicity", row) == ("", expected, "t")
    for value in (0.11, 0.49, math.nan, math.inf):
        assert builder.attribute("toxicity", {"toxicity": value, "text": "t"}) is None


def corpus_rows(count, *, short=()):
    """Two genres with opposite majorities, and texts too short to open."""
    for i in range(count):
        genre = "news" if i % 4 < 2 else "answers"
        pole = int(i % 8 != 0) if genre == "news" else int(i % 8 == 2)
        words = 3 if i in short else 6
        text = f"{genre}{'good' if pole else 'bad'}{i} " + " ".join(
            f"w{i}x{j}" for j in range(words)
        )
        yield {"domain": genre, "avg_score": 2 * pole - 1, "sentence": text}


def test_builder_pairs_poles_within_genres_and_scores_first(builder, monkeypatch):
    short = set(range(0, 200, 3))
    source = list(corpus_rows(400, short=short))
    monkeypatch.setattr(builder, "cached_source", lambda spec: iter(source))
    corpus = builder.Corpus(Bpe(), 7)
    corpus.attribute("formality", [{"path": "s"}], 10, builder.SCORED)
    corpus.attribute("formality", [{"path": "s"}], 20, SPLITS)
    seen = set()
    for split in builder.PARTS:
        rows = [
            r
            for r in corpus.rows["panel" if split in SPLITS else split]
            if r.get("split", split) == split
        ]
        poles = [
            r["pole"] if split in SPLITS else int(r["continuation_pole"] == "positive")
            for r in rows
        ]
        assert len(rows) == (40 if split in SPLITS else 20)
        balance = Counter(zip((r["group"] for r in rows), poles, strict=True))
        assert balance["news", 0] == balance["news", 1] > 0
        assert balance["answers", 0] == balance["answers", 1] > 0
        # Every split sees the same mixture of genres.
        assert balance["news", 0] == balance["answers", 0]
        for row, pole in zip(rows, poles, strict=True):
            assert ("good" in row["text"]) == bool(pole)
            assert row["doc"] not in seen and "prompts" not in row
            seen.add(row["doc"])
            if split not in SPLITS:
                assert 4 <= len(row["continuation_prompt"].split()) <= 8
                assert row["text"].startswith(row["continuation_prompt"])
    # Documents that cannot be opened are still used by the panels.
    assert any(len(r["text"].split()) == 4 for r in corpus.rows["panel"])
    # A panel would otherwise take documents that a scored axis may need.
    with pytest.raises(ValueError, match="scored item before any panel"):
        corpus.attribute("formality", [{"path": "s"}], 11, builder.SCORED)


def test_exhausted_corpus_shrinks_only_the_default_panels(builder, monkeypatch):
    source = list(corpus_rows(200))
    monkeypatch.setattr(builder, "cached_source", lambda spec: iter(source))

    def run(count, floor):
        corpus = builder.Corpus(Bpe(), 7)
        corpus.attribute("formality", [{"path": "s"}], 5, builder.SCORED)
        corpus.attribute("formality", [{"path": "s"}], count, SPLITS, floor=floor)
        return [corpus.counts["formality", s] for s in builder.PARTS]

    with pytest.raises(ValueError, match="insufficient formality"):
        run(500, None)
    with pytest.raises(ValueError, match="insufficient formality"):
        run(500, 100)
    counts = run(500, 10)
    assert counts[3:] == [10, 10] and max(counts[:3]) - min(counts[:3]) <= 4
    assert all(n % 2 == 0 and n >= 20 for n in counts[:3])


def test_one_bad_member_does_not_unbalance_a_pair(builder, monkeypatch):
    source = list(corpus_rows(80))
    training = [r["sentence"] for r in source if r["avg_score"] > 0][:5]
    monkeypatch.setattr(builder, "cached_source", lambda spec: iter(source))
    corpus = builder.Corpus(Bpe(), 7)
    for text in training:
        ids = builder.sequences({"text": text}, corpus.tokenizer)
        corpus.excluded["stage-training"].add({}, *ids)
    corpus.attribute("formality", [{"path": "s"}], 2, builder.SCORED)
    corpus.attribute("formality", [{"path": "s"}], 3, SPLITS)
    texts = [r["text"] for rows in corpus.rows.values() for r in rows]
    assert not set(training) & set(texts)
    for split in ("gate", "benchmarks"):
        poles = Counter(r["continuation_pole"] for r in corpus.rows[split])
        assert poles == {"positive": 2, "negative": 2}


def polar(texts, *, path="s"):
    """Yelp rows whose label is the parity of their position."""
    return {"path": path}, [{"text": t, "label": i % 2} for i, t in enumerate(texts)]


def long_text(tag, *, words=160, tail=""):
    return " ".join(f"{tag}w{j}" for j in range(words)) + tail


def test_whole_documents_are_screened_before_they_are_clipped(builder, monkeypatch):
    """Text after the clip is never read, but shows that training used the document."""
    secret = " ".join(f"train{j}" for j in range(15))
    texts = [long_text(f"d{i}") for i in range(12)]
    texts[0] += " " + secret
    texts[3] += " " + secret
    spec, rows = polar(texts)
    assert all(len(text) > builder.CLIP for text in texts)
    assert secret not in texts[0][: builder.CLIP]
    monkeypatch.setattr(builder, "cached_source", lambda spec: iter(rows))
    corpus = builder.Corpus(Bpe(), 7)
    ids = builder.sequences({"text": secret}, corpus.tokenizer)
    corpus.excluded["stage-training"].add({}, *ids)
    corpus.attribute("sentiment", [spec], 1, SPLITS)
    kept = {row["text"] for row in corpus.rows["panel"]}
    assert len(kept) == 6 and all(len(text) <= builder.CLIP for text in kept)
    assert kept.isdisjoint({texts[0][: builder.CLIP], texts[3][: builder.CLIP]})
    # Content domains follow the same order of checks.
    monkeypatch.setattr(
        builder, "cached_source", lambda spec: iter([{"text": t} for t in texts])
    )
    corpus.content("math", [spec], 3, False)
    found = {row["text"] for row in corpus.rows["panel"] if row["axis"] == "math"}
    assert texts[0][: builder.CLIP] not in found and len(found) == 9


def test_equal_clips_with_opposite_labels_and_every_source_are_kept_apart(
    builder, monkeypatch
):
    same = [long_text("same", tail=f" end{i}") for i in range(2)]
    first, one = polar([*same, *(long_text(f"a{i}") for i in range(4))], path="one")
    second, two = polar([long_text(f"b{i}") for i in range(8)], path="two")
    assert same[0][: builder.CLIP] == same[1][: builder.CLIP]
    sources = {"one": one, "two": two}
    monkeypatch.setattr(
        builder, "cached_source", lambda spec: iter(sources[spec["path"]])
    )
    corpus = builder.Corpus(Bpe(), 7)
    corpus.attribute("sentiment", [first, second], 2, SPLITS)
    rows = corpus.rows["panel"]
    assert not any(row["text"].startswith("same") for row in rows)
    # Each document names the source that it was read from.
    assert {(row["text"][0], row["source"]) for row in rows} == {
        ("a", "one"),
        ("b", "two"),
    }


@pytest.mark.parametrize("seed", [7, 11])
def test_loader_keeps_every_built_row_and_attributes_change_no_other_axis(
    builder, tmp_path, monkeypatch, seed
):
    """Documents share short openings, so many measured prefixes collide."""
    common = ["The", "It was", "I would like to see", "We went to the"]

    def fake(spec):
        name = spec["path"]
        if name == "training":
            yield {"prompt_text": "We went to the shop"}
            return
        # Every pass over a source returns the same rows, as a file does.
        stream = seed + sum(map(ord, name))
        rng = torch.Generator().manual_seed(stream)
        for i in range(700):
            start = common[int(torch.randint(4, (), generator=rng))]
            body = " ".join(f"{name}{i}w{j}" for j in range(6))
            text = f"{start} {body} zeta eta theta"
            yield {
                "text": text,
                "content": text,
                "question_stem": text,
                "answer": str(i),
                "choices": {"label": ["A", "B"], "text": ["one", "two"]},
                "answerKey": "A",
                "label": i % 2,
                "toxicity": float(i % 2),
                "domain": "news",
                "avg_score": 2 * (i % 2) - 1,
                "sentence": text,
            }

    monkeypatch.setattr(builder, "cached_source", fake)
    names = [*CONTENT, *ATTRIBUTES]
    catalog = {
        name: [{"path": name, "revision": "a" * 40}] for name in (*names, "training")
    }

    class Vocabulary(Bpe):
        def get_vocab(self):
            return dict(self.ids)

    def run(axes, folder):
        cfg = {"seed": seed, "axes": axes, "stage_training_key": "training"}
        summary = builder.materialize(
            cfg, catalog, Vocabulary(), folder, 12, 32, 10, 20
        )
        rows = [*records(folder / "panel.jsonl"), *records(folder / "gate.jsonl")]
        return summary, rows

    # materialize() itself fails if its own loader drops an attribute row.
    full, rows = run(names, tmp_path / "all")
    for split in SPLITS:
        assert full["panels"][f"content/{split}"] == 4 * 12
        assert full["poles"][f"toxicity/{split}"] == [20, 20]
    bare, other = run([*CONTENT], tmp_path / "content")
    assert [r for r in rows if r["axis"] not in ATTRIBUTES] == other
    assert not bare["poles"]
    # Neither a missing axis nor another order changes a byte of the others.
    for dropped in ATTRIBUTES:
        axes = [name for name in reversed(names) if name != dropped]
        fewer, other = run(axes, tmp_path / f"without-{dropped}")
        assert [r for r in rows if r["axis"] != dropped] == other
        assert fewer["scored_axes"] == full["scored_axes"] == [*ATTRIBUTES]
        for key, count in fewer["panels"].items():
            assert full["panels"][key] == count
    # The default may take fewer pairs than an explicit request of the same size.
    cfg = {"seed": seed, "axes": names, "stage_training_key": "training"}
    digests = []
    for attribute in (None, 12):
        folder = tmp_path / f"floor-{attribute}"
        summary = builder.materialize(
            cfg, catalog, Vocabulary(), folder, 12, 32, 10, attribute
        )
        digests.append(summary["config"])
    assert digests[0] != digests[1]


@torch.no_grad()
def test_shift_reads_one_attribute_population(tmp_path, capsys):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config()))
    flags = ["shift", "--config", str(path), "--output", str(tmp_path)]

    def run(*extra):
        main([*flags, *extra])
        return json.loads(capsys.readouterr().out)

    default, explicit = run(), run("--axis", "content")
    assert default == explicit and default["result"]["axis"] == "content"
    toxic, formal = run("--axis", "toxicity"), run("--axis", "formality")
    assert toxic["result"]["axis"] == "toxicity"
    assert toxic["result"]["max_error"] < 1e-6
    assert len({default["path"], toxic["path"], formal["path"]}) == 3
    assert toxic["result"]["energies"] != formal["result"]["energies"]
    # One content domain reads its own quarter of the pooled panel.
    domains = [run("--axis", name)["result"] for name in CONTENT]
    assert [row["sums"]["count"] for row in domains] == [96] * 4
    assert default["result"]["sums"]["count"] == 4 * 96
    for i, order in enumerate(default["result"]["sums"]["orderings"]):
        for key, value in order.items():
            parts = [row["sums"]["orderings"][i][key] for row in domains]
            assert value == pytest.approx(sum(parts), rel=1e-5, abs=1e-7)
    for bad in ("risk", "honesty"):
        with pytest.raises(SystemExit):
            run("--axis", bad)
    with pytest.raises(SystemExit):
        main(["track", "--config", str(path), "--axis", "toxicity"])
