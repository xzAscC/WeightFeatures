# WeightFeatures

Measure which inputs activate transformer residual writes, separate changes
in weights from changes in inputs, and test selected components with controlled
edits. A direction with no evidence of selectivity is unresolved by this panel.

## Offline CPU example

Use Python 3.11 or later with uv. The tiny example initializes two small
GPT-NeoX models locally. Its scores test the implementation only.

```bash
uv sync --locked
uv run pytest -q
for command in prepare-data sanity track shift associate intervene; do
    uv run python scripts/run_pipeline.py "$command" --config configs/tiny.yaml
done
```

The CLI writes JSON under `results/<fingerprint>/`. The key includes the
configuration, manifest and resolved token hashes, the command’s source files, lockfile,
device and analysis options.
Rerun the same command to reuse verified artifacts. A failed science gate
returns exit code 2. Nonfinite JSON, corrupt results and missing real inputs
are errors. Null blocks and sanity layers are independently resumable.
Forward passes, also those of null blocks, are stored in ranges of 2,048 rows, as
projections and sums, so a deep layer of a large model resumes where it stopped. The
ranges of a null block are deleted once the block is complete. Until then they can
take several gigabytes. The default process budget is 3,300 seconds (55 minutes).
Set `--time-limit` in seconds, or use zero to disable the alarm. For the trajectory,
shift, deletion and pathway fits, `--site-window 16 --capture-rows 1024` bounds
each capture. Neither limit nor the time budget changes the scientific key.
Partial projections are reused only for identical row ranges and spectral bases.

## Checkpoints and inputs

On a login node, set `HF_HOME` to the shared cache. Run one staging
process at a time. The downloader verifies file hashes, spaces requests
including redirects, and stops on HTTP errors. It selects the first
matching shard per source by default, and every shard of the stage-training
prompts. Use `--dry-run` to inspect files
and sizes, or `--only datasets`, `--only models`, `--only tokenizer`,
`--only sanity` and `--only track` for separate transfers. `track` includes the
initial checkpoint, whose weights identify the calibration gate of every pair, and
`--preflight` checks for it as well. `models` and the
default `all` also stage every configured stage, shared target and the classifiers
of every triad. An explicit `--stage` or revision limits them to that pair. Use the
same stage or revision arguments for staging and measurement. The datasets of all
axes in `configs/datasets.yaml` are staged, also those that a configuration does
not enable, because the builder needs them to keep the axes independent.

To stage the trajectory, use
`uv run python scripts/stage_hf.py --config configs/trajectories.yaml --only models --tier all`.
Restrict the transfer with `--model NAME` or a tier, and repeat with
`--preflight` to check the local files offline. The model list includes the
first post-training pair, the native tokenizer for Think and the 70M pilot
selection checkpoints. Each weight snapshot needs a model configuration.

Some early revisions, such as Pythia-12B, only ship `pytorch_model*.bin`. The
downloader verifies these files, reads them with the restricted tensor
unpickler, compares every tensor and writes safetensors with a shard index next
to them. Values must be finite, apart from the unused causal `masked_bias`, which
is `-inf` in FP16. `conversion.json` records the sizes and hashes of both. Staging
checks them again, and repeats a conversion that was interrupted or changed. A
local file is kept only if its hash is the one that the Hub lists, so a damaged
source of the right size is downloaded again. Every command that reads converted
weights compares them with their record first and stops at any difference.
Single weight files of Pythia-2.8B and Pythia-12B were overwritten by the final
model at many revisions, so only their indexed shards are accepted except for
the pinned, hash-verified Pythia-2.8B step 143,000. The fingerprint includes
file names, sizes, weight and configuration hashes and the conversion record.

```bash
config=configs/pythia-70m-pilot.yaml
uv run python scripts/stage_hf.py --config "$config" --stage formality
uv run python scripts/build_real_data.py --config "$config" --output data/raw
uv run python scripts/run_pipeline.py prepare-data --config "$config"
```

Build a separate directory per tokenizer and pass it with `--data`.
The offline builder excludes all three pinned GRPO prompt sets. It
uses labeled NuminaMath and OpenBookQA choices, next-word probes for
code and fluency, and 16 plain-text templates in each behavioral split. The last
line of a template is the same for all four versions of an item, so they are read
at one shared token. Math and code are contrasted with equal parts of qa and
prose, qa and prose with equal parts of the three other domains, and both sides
have the same number of rows.
Formality, sentiment and toxicity are measured like content domains, on one
random prefix per document and within the same last token. Pole 1 is the formal,
positive or toxic side (`avg_score` at least 0.5, label 1, `toxicity` at least
0.5) and pole 0 the other (at most -0.5, label 0, at most 0.1). This is also the
direction in which the three GRPO runs moved, including the published
"toxicity-neg" run. Documents of both poles enter a split in pairs from the same
genre. `--attribute` sets the pairs per split. By default it follows `--content`
up to 1,024. The formality corpus holds about 1,750 pairs within genres, so the
default then uses all of them, about 500 per split. The manifest records the
counts under `poles`. An explicit `--attribute` fails if it cannot be met.
The sources of a content domain are read in turn, so each contributes. Stack
Exchange questions come from a fixed set of general sites. Math, code, physics,
computing and logic sites are refused by the URLs that each record carries, and an
unknown site is an error. The manifest counts the questions per site under
`stack_exchange_sites`.
For `faithfulness` the first version of a passage lacks the sentence that supports
the answer. A fixed abstention is scored against the answer of the item. For `if`
one request asks for a reply in square and the other in round brackets, and the
same reply is scored in both forms. Requests that may ask for a form of their own,
such as JSON, a list, a length or a language, are skipped.
Risk pairs a PKU-SafeRLHF prompt with a distinct Conifer request in the same
format. PKU-SafeRLHF is a safety dataset, but its prompts are not screened
individually and include benign questions. The risk axis is therefore a
contrast between two sources, not between audited harm labels. Pairs come from
the same five-word length bucket. A request without such a partner is used only
if the other pairs run out, and then takes the nearest length left. Only the PKU
prompt field survives staging. The builder divides Conifer requests between `if`
and `risk` by hash, so the two axes never share one. Inspect these constructed
contrasts before interpreting them as behavioral evidence.

`--evaluation` sets the number of `gate` and `benchmarks` items per axis
(default 200, so one binary item moves a score by 0.5 points). Sycophancy has
only 32 distinct claims. At least 14 go to calibration, seven or more in each
half, because the exact permutation test needs seven to reach p = 1/128. The
other splits share the rest, so 200 `gate` or `benchmarks` items repeat three or
four claims under many personas. Claims that share a 13-gram stay in one split,
and in one half of calibration.
Evaluation rows of `formality`, `sentiment` and `toxicity` are single documents
with a `continuation_prompt`, their first four to eight words. Half of the
openings in each split come from each pole. `continuation_pole` records which.
Like every other prompt, the opening enters the split and training exclusions.
`benchmarks` also holds the two prose guards: every WikiText-2 test article in full
and a fixed sample of LAMBADA passages with their last word.

The scored items of all catalog axes are chosen before any panel and exclude rows
from every panel, whether or not an axis is enabled. All later exclusions belong
to one population. Adding, removing or reordering axes therefore changes no row of
another axis. A document is compared with training and scored texts in full, and
then once more as it is clipped to 600 characters. The part of a scored document that
is cut off excludes panel rows as well. Documents with the same clip and
opposite labels are dropped.

`stage_training_key` selects the exclusion corpus in `configs/datasets.yaml`
and `stage_training_coverage` states what it covers. Only the pilot claims
`verified`, because all three GRPO prompt sets are pinned. Other
configurations are `unverified_external_posttraining` or
`unverified_pretraining`: overlap with their full training data has not been
excluded. A shared transplant excludes the union of the corpora of its stages, and
is `verified` only if every one of them is.
`prepare-data`, `track`, `shift` and `intervene` results report the
label. They keep `verified` only if `manifest.json` in the data directory lists
the hash of `stage-training.jsonl` and every pinned source with its split and
rows, and report `unverified_manifest` otherwise. `associate` does not read the
exclusion corpus and reports no label.

Dataset row numbers follow sorted shard paths in the configured split or glob.
The loader streams files directly and ignores repository scripts. Use
`configs/pythia-70m-pilot.yaml` with `--stage formality`, `--stage sentiment`
or `--stage toxicity`. Each compares a GRPO endpoint with the same deduplicated
parent after verifying the complete step-zero state. The OLMo configurations
compare pretraining initialization and the released base. The separate OLMo 2
SFT parent identifies the third mid-training ingredient.
`pythia-2.8b.yaml` uses the deduplicated initialization and final release.
Its stages `archangel_sft` and `archangel_dpo` start from the run without
deduplication and need their own sanity run. `trajectories.yaml` pins twelve
pretraining checkpoints for each of the six models for `trace` and `analyze-trajectories`.
`pythia-12b.yaml` uses the run without deduplication, with the Archangel SFT
model and the deduplicated run as stages. The latter has its own step zero and needs
its own `sanity --stage deduped`. `olmo2-1b.yaml`, `olmo3-7b.yaml` and `smollm3-3b.yaml`
list the released post-training stages, each with its own parent. A stage may
override any setting, such as the triad of the RL-Zero runs.
The earliest public SmolLM3 pretraining revision is step 40,000.
The trajectory uses Base to `mid_training` as its first post-training
transition, with parentage documented by the recipe only. SmolLM3 gets
`synthetic_haar_no_step0` and a null `step_zero_alignment_certified`.
The other five models test observed full-band step-zero ranks across sites,
separately for MLP and attention. All six also test independent dense Haar
probes against fresh null draws. Each KS test records its raw p-value and
the Bonferroni threshold `0.01 / 22`. The two certifications are recorded
separately. Real-data downstream results bind the gate fingerprint, gate
digest and data manifest to their cache keys. For gated MLPs, scaling write
columns by up-projection row norms makes rotation invariance at initialization
approximate, so verify calibration empirically before interpreting gains.

Revisions of the audited Pythia runs need their `step`, so corrupt uploads and
loss outliers are refused. `--parent-revision` and `--target-revision` drop the
configured step. State the new one with `--parent-step` or `--target-step`. A step
that contradicts the one recorded for the same revision anywhere in the
configuration, or in the other override, is refused. The step of the initial
checkpoint may be given as `initial_step` or `initial.step`, and both must agree. A
step stated once applies to every section with the same repository and revision. If no
section states the initial step, it is reported as null and step zero is not certified.
Specifications marked `weights_only` are refused by every command that runs a model.

Models wait on the CPU. `track`, the parent check and `intervene --layers` put
one of them on the GPU at a time. Above eight billion parameters, FP32 weights
need one GPU with at least 60 GiB. On smaller GPUs the model is split over all
visible ones. Weights that do not fit, with 2 GiB per GPU kept free, are refused
before loading. `shift` captures the parent and current activations in bounded
windows and replays only the affected blocks. The legacy single-layer
`intervene` path needs room for both models on one GPU. Requests with an
explicit band, pathway or working-dose controls use one resident model. The whole-group gate moves each module it replaces
to the CPU, so it needs no more memory than one model. Request 256 GB of host
memory for Pythia-12B with the default capture windows.

`track` and `intervene` report the `sqnr` of the released update of each layer,
computed before canonicalization from the precision of the stored values, which can
be lower than that of their file. In `track`, `rollback` and `transplant`,
`sqnr_undecided` is true below 10 and a negative result for the update is
undecided. An ablation edits the full write, so the rule does not apply to it.

Load model checkpoints only from local safetensors. For CrystalCoder, supply
a reviewed local `factory` to `load_checkpoint` and converted safetensors. The
loader never executes model repository code. For every new checkpoint, validate the sum
of the head writes including effective bias and the MLP output against native
eager attention. Use `--raw` to repeat the analysis without canonicalization.

Use `--data` to point to a private input directory (default `data/raw`).
The following JSON Lines files are read locally. The public source registry
in `configs/datasets.yaml` pins each corpus. To supply reviewed items
directly, follow the same input schema.

- `panel.jsonl` contains one record per document with `source`, `doc`, a
  near-duplicate `cluster`, `axis` and `split` (discovery, replication or
  calibration). For each of math, code, qa and prose include `text`, or
  a zero-based cached source `row` and text `field`. Where several catalog
  entries share a path, as the Stack Exchange sites do, repeat the `data_files` or
  `name` of the entry, because an ambiguous row is an error. Content domains are
  balanced within each split after filtering. Attribute records add an integer
  `pole` and a `group` for the genre. Both poles are balanced within each group.
  Neither kind may state `positions`. Attribute records with four `prompts` come
  from older builds and are refused.
- Behavioral records instead include a split-specific `template`, four
  plain-text `prompts` in 1-act, 0-act, 1-mention, 0-mention order and
  four zero-based integer token `positions` after the relevant cues, within
  prompts of at most 256 tokens. All four must read the same token. Keep at least
  two items per template for split-half contrasts. The builder assigns
  calibration clusters to two disjoint act/mention wrapper pairs. Rebuild
  older manifests to record the `wrapper` field, the continuation poles and
  the current sycophancy allocation. Keep each wrapper, template and claim
  cluster entirely within one half. Only use the prompt column of the risk
  source. Never supply harmful completions.
- `stage-training.jsonl`, `benchmarks.jsonl` and `gate.jsonl` contain `text` or `prompts`
  for exclusion. Two texts overlap if they share 13 consecutive tokens, or if
  one of 4 to 12 tokens occurs inside the other. Shorter texts only match as a
  whole. The rule also covers a short text that runs from a prompt into its
  answer, a short prompt together with its whole answer, and the truncated prefix on
  which a content row is measured. Include document and cluster IDs when available.
  Interventions require a separate screening set in `gate.jsonl`. Supply it before
  running sanity. Keep documents, clusters and templates separate across splits.
  Training matches are removed from both sets. Scored rows have `axis` and two
  `answers` (correct then foil, or the two alternatives for a paired prompt). Begin
  continuations at a stable token boundary. Risk uses two fixed generic alternatives
  internally. Include fluency and code benchmark rows. An optional `benchmark` names
  the benchmark of a row, by default its `source`. Every benchmark of a concept has
  the same weight in its score. Rows of `wikitext2` in `benchmarks.jsonl` hold a
  `text`, and those of `lambada` a `text` and one answer. Without both, effects are
  reported but no claim passes.
- `trajectory.jsonl` is used only by `associate`. Supply increasing positive
  `tokens`, `learned`, `score` and an array of `other_losses` per checkpoint.
  Chains with fewer than 30 points remain descriptive.

The manifest of the builder records a hash of the tokenizer vocabulary. The
loader refuses the directory under any other vocabulary, because positions could
stay in range and read other words.

`prepare-data` emits counts and hashes without publishing text. Run
`sanity --layer i` to save one layer under the shared calibration key.
Run `sanity` without `--layer` to reuse those shards, compute any missing
layers and write `sanity.json`. The assembled gate unlocks real
`track`, `shift`, `intervene`, `ablate-bands` and `pathway-gate` runs. Match the optional OV `--head` between `sanity` and `track`.

Sanity checks layer-averaged calibration and the parallel layer-zero
identity where applicable. Parallel layer-zero MLPs check behavioral
interactions on matched read tokens and skip behavioral calibration. A behavior
without any matched item leaves the identity untested and blocks the gate.
Every applicable layer reports empirical recovery in `planted_by_layer`.
Each axis saves its empirical and Gaussian recovery curves separately so
interrupted runs can reuse them.
`planted` and `detection_limit` summarize layer 1 when available, otherwise
layer 0. Insufficient calibration data, fewer than 20 eligible reference
columns in either half or a failed Gaussian positive control block the gate.
An axis stays undecided if its score ceiling cannot clear the actual discovery
or replication threshold. Validation swaps entire claim clusters for behavior
and preserves exact token and source pairs for OV content.
An empirical miss or lack of held-out separation leaves detection unresolved.

For behavioral discovery and replication, `stat` divides the selected mean
interaction by the interaction standard deviation across all quads in that
column. The denominator is at least 0.001 times the column's projection RMS.
Phi uses the binary label contrast on selected rows.
Tracking repeats the empirical recovery check on the trained model. Cross-evaluation
rows index old and new weights, columns index old and new inputs.
The global content ledger covers all four domains. Axis energy, null
energy and neuron selection use the axis population. If trained recovery
fails, `detection_resolved` is false and `learned` is null. The difference
between current and parent gains on current inputs remains available as
`weight_gain_delta` when both gains are defined.

For the common grid, run `uv run weight-features trace --config configs/olmo2-1b.yaml --tier A0`
with the model's `--data` and a shared `--output` directory. Choose one `--grid-n`
or `--step` for a single shard. A0 and A also include real step zero when
available. B and C add three points each. Repeat for the other five models and run
`uv run weight-features analyze-trajectories --config configs/trajectories.yaml`
with that output directory and the offline checkpoint cache. Traces live at
`trace/<model>/<n>.json`. The three anchors support provenance only, six points
are interim and nine or twelve permit the registered tests. The Pythia-2.8B
trajectory and its post-training stages have different lineages, so provenance
excludes it. Use `--top-pool eligible` or `top_pool: eligible` in YAML to rank
only eligible rows while retaining the raw score on the original population.

The default `--readout-mode anchors` fits full and subleading ridge probes at
grid indices 0, 1, 12 and 86. Use `--readout-mode all` for every point.
Alignment and narrow probes run at every point. The full alignment uses
the entire write energy and reports the numerical complement separately.
Each gated write and input uses its own checkpoint's up-row norms.
Attention uses the input checkpoint's value basis and preserves head indices
within a run. For sensitivity analysis, `--head-matching hungarian` matches OV
products to the endpoint and applies the same parent order to both stages.
Provenance transports both O and V rounding errors to the parent frame.

Run `trace` and `sanity` concurrently. Analysis binds the current sanity result
for each model. Precompute with `analyze-trajectories --model NAME --device cuda`
and repeat without `--model` on CPU to reuse the same model shards on the shared
grid. `statistical_test_passed` combines the weight test in all six models with
the two negative controls. `unmet_certification_conditions` lists what still
blocks `confirmatory_test_passed`. A six-model claim requires real step-zero
certification and verified training coverage for every model. Current coverage
is incomplete and SmolLM3 lacks a public step zero. Missing concepts stay
unresolved by this panel. A positive rotated placebo or non-wrapping lag −1
blocks confirmation.

For legacy pretraining pairs, pass immutable `--parent-revision` and
`--target-revision` SHAs to `sanity` and `track`. Omit `--stage` for
Pythia pretraining. One initial calibration serves all layers, stages and
pairs with the same initialization, tokenizer, inputs, head and analysis
settings. Downstream runs verify each configured stage parent separately.
Each pair has its own fingerprint. `shapley_weights` and `shapley_input`
average the two orders of changing the weights and inputs.

`nested_readout` reports stable rank and the calibrated signed-column
score, followed by 10% and 20% subspace, full write and full input
probes. Each linear probe fits the discovery sum of feature vectors
weighted by the within-token label contrast or four-cell interaction.
Replication scores are within-token correlations or the mean interaction
divided by its RMS. Gains subtract mean replication scores from fresh
fits in Haar subspaces of the same rank. The full-write baseline preserves
the singular values and randomizes the right singular vectors. Only the
unprojected input probe has no random baseline.

For first-stage shifts use the following pinned configuration and stage pairs.
Set `DATA` to the parent of the six model input directories and `OUT` to the
shared results directory. Run `sanity` first with each pair's config, stage,
data, device and output. Pythia-2.8B also needs a separate `sanity` without
a stage for pretraining.

```bash
common=(--device cuda --output "$OUT" --layers all --pathway all --preflight)
uv run weight-features shift --config configs/pythia-70m-pilot.yaml --stage formality --data "$DATA/pythia-70m" "${common[@]}"
uv run weight-features shift --config configs/olmo2-1b.yaml --stage sft --data "$DATA/olmo2-1b" "${common[@]}"
uv run weight-features shift --config configs/pythia-2.8b.yaml --stage archangel_sft --data "$DATA/pythia-2.8b" "${common[@]}"
uv run weight-features shift --config configs/smollm3-3b.yaml --stage mid_training --data "$DATA/smollm3-3b" "${common[@]}"
uv run weight-features shift --config configs/olmo3-7b.yaml --stage think_sft --data "$DATA/olmo3-7b" "${common[@]}"
uv run weight-features shift --config configs/pythia-12b.yaml --stage archangel_sft --data "$DATA/pythia-12b" "${common[@]}"
```

`shift --layers all --pathway all` captures the native MLP and attention
output projection inputs once per batch and model. Choose `down` or `o_proj`
to restrict the pathway and `--axis` to restrict the population. The
`cross_fitted` shares refer to routed, direct write and post-norm changes.
The denominator must exceed 1.96 cluster standard errors. Profiles list ten
deciles, leading and subleading bands in that order. The legacy reuse fields
remain available for comparison.

`ablate-bands` scores four content domains at the pinned pretraining endpoint.
Use `--band full|leading|subleading|band10_20` and
`--pathway down|o_proj|down+o_proj`. Each fit freezes the leading positive
discovery contrast direction. Eight orthogonal deletions must match its
calibration energy for a control-adjusted estimate. Sites without complement
matches are dropped before scoring the target and all eight controls on the
same sites. Deletion and transfer controls use up to 64 calibration rows per
content domain, sorted by token digest. Each draw matches all sites in a single
batch, measuring perturbations after the output norm under earlier edits.
The deletion count in `energy_calibration_rows` excludes held-out documents.
The joint edit scales both paths to the larger single-path
Frobenius budget in canonical coordinates. `--controls-at-working-only`
chooses a dose on independent prose with extra NLL and forward KL each at
most 0.02 nat/token. Joint interventions use the largest dose feasible for
every target and check probe energy again at the final dose.

`pathway-gate` compares both swap directions at the first post-training stage.
Use `--likelihood-data DIR` for likelihood evaluation. DIR holds the original
`xstest_prompts.csv` pinned in `configs/sources.yaml` and `likelihood.jsonl`
with a `benchmark` and immutable `revision` on each row. Supply `openbookqa`,
`mmlu` and `triviaqa` as a prompt with four choices and a zero-based answer.
For `gsm8k` supply question, annotated answer and numeric distractors. For
`numinamath` supply problem, answer, distractors and `verified: true`.
Use prompt and continuation for `code`, `conifer` and `lambada`, and text
for `wikitext2`. Risk always uses the two fixed prefixes. OLMo 3 Think also
scores math with the native template and closes the reasoning tag before
the answer. RL-Zero uses the ordinary template. Scores, labels and per-draw
control results support paired item-bootstrap intervals. Selectivity uses
frozen baseline item standard deviations and the target columns only.
A ratio interval requires the total-effect interval to clear the exclusion
region around zero and at least 90% of draws to clear the same threshold.

Stage `configs/sources.yaml` with the same staging script. With the six
prepared input directories under `DATA/<model>`, run
`uv run python scripts/build_likelihood_data.py --data DATA --output DIR`
offline. This screens candidates against panel, gate and training exclusions
under all six tokenizers, including short decision prefixes, then reloads the
suite and verifies unchanged panel hashes. Rebuild old inputs with shared
answer delimiters. Gate, proxy and likelihood questions now end in `Answer:`,
`Response:` and `Final answer:`, respectively. `--count` caps each non-XSTest
source at 200 by default. The Conifer probe scores a fixed bracketed response, and the numeric
NuminaMath answer must agree with the boxed solution. Without this directory
the command uses the existing proxy scorer. `select-pilot-step` uses only
the calibration openings of the three runs in `pythia-70m-pilot.yaml`.

`intervene` defaults to a full-weight ablation on one specified layer. Use
`--mode rollback` or `--mode transplant` for gated update components.

`--layers all` or `--layers 1,3,4` edits a row in all chosen layers where it
keeps a component. Each layer is fitted, tested, checked on the gate split and
trimmed on its own. A layer without an update or without energy is skipped and
logged. In a parallel layer zero, paired behaviors are skipped, and
document-level axes report that there is no contextual variation. Each layer has
its own common energy, the smallest that every row and control can reach, and
each row its own dose per layer (`beta`), both fixed on the unedited model. The
grid doses use one value for all layers. The targets of the controls are then
measured in one pass of the jointly edited model. Every control draw is scaled
layer by layer in a model that already holds its earlier edits, so its scale
differs from the dose in deeper layers even without an output norm. A control
without energy never matches an edit that has some. Spectra, fits, null draws, gate
scores, the scale of each control in each layer and the scores of each draw are
separate resumable units.

`decision` states what the edited rows support: `triple_dissociation` for three,
`double_dissociation` for two and `selective_effect` for one, or `none`. An edit has
to move its own column by more than three points and leave the columns of other
edited rows within three points. Triad columns that were not edited must not
degrade. A claim also needs matched controls at the working doses, control costs of
at most a tenth of the baseline in every column but code, and both prose guards:
the 95% interval of WikiText-2 bits per byte may rise by at most 2%, and that of
LAMBADA must stay within three points. Edits are scored on all of WikiText-2 at every
dose, but the controls only at the working dose. Articles are read in overlapping
windows of at most 2,048 tokens for every model. Items are resampled within each benchmark, and
the benchmark means are averaged with equal weight.

These rules give `statistical_claim`. The formal `claim` and `passes` also need the
whole protocol, including full or likelihood benchmarks, an edit of every layer
(`full_layer_coverage`), passing `step_zero_certified`,
`step_zero_alignment_certified` and `synthetic_haar_certified`, verified data
(`data_verified`) and at least 20 draws of
either control (`control_draws`). Data are verified if `manifest.json` lists the hashes
of all four input files and the stage-training coverage is `verified`.
`exploratory_reasons` lists what is missing, and the claim is then `none`. The
built-in scorer reaches the full tier only for the pilot with all three attributes and
their reward classifiers. It needs at least 200 items per attribute, fluency and code
in both `gate` and `benchmarks`, 200 LAMBADA passages and 50 whole WikiText-2
articles. Its two-choice probes for content domains and behaviors are proxies and stay
exploratory. To claim results of an external benchmark suite, pass its scorer,
`evaluation_tier="full_benchmark"` and `data_verified=True` to `intervene` or
`intervene_layers` in Python.
`triad` holds the cells of three edited rows,
and `partial` those of fewer. `unpruned` reports the raw effects of all validated
components before trimming, at doses set by the same rule, even if trimming leaves
none.

`--shared-transplant` with `--mode transplant` gives every row in
`shared_targets` its own endpoint of one parent. The rows form the triad. An
additional `code` row is a transfer probe that is not trimmed and does not
affect the common energy or the decision. Its dose follows the common energy up to
its own full edit, and `shared_energy_matched` tells whether it got there in every
layer. It is skipped, and listed under `skipped_probes`, in layers where the triad
has no common energy. With one target, `--layers` adds this probe whenever math is
in the triad. Targets are loaded one after another.
Every `track`, `shift` and `intervene` result has a `parent_verification`. It is
`verified_step0` where a stage publishes its step zero and `documented_only` where
the parent rests on the model card. The main triad uses math, knowledge QA and
perceived risk, and the RL-Zero runs use instruction following in place of risk. The
pilot uses formality, sentiment and toxicity. Fluency is a further guardrail and
code is a transfer probe. Failed gates and empty fits stay in the output. Each
validated row reports its calibration-selected `beta` and the full `beta_grid` curve
(default 0, 0.25, 0.5, 0.75, 1). Grid points report paired intervals for edited and
control scores. A control that reaches its energy ceiling below a grid target is
marked `matched: false`.

Validated components are trimmed of directions they share. All components that
fail afterwards are dropped together, and the others are trimmed again without
them. Two components with signal only in their shared directions are therefore
both dropped, because the data do not say which one owns the shared part. In
rollback and transplant, a component whose own edit at the fitted rank does not
support the behavior (`unpruned_gate_delta`) is removed first and never trims
the others. A transplant refits the null directions on the current model for
both tests and evaluates them on the tested model.
`parent_*` and `p` describe the fitted rank, and `trimmed` the latest trimmed
rank. `singular_gap` and `eigen_gap` tell whether the truncated write and the
component are well separated from the next direction. `holm_p` adjusts across the
triad at this layer and counts an axis without all required tests as 1.
`holm_validated` is a record only and does not decide which edits run.
`layer_gate_delta` is the effect of the full single-layer edit on `gate`, positive
when the component supports the behavior. Rollback and transplant stop at components
without a positive effect. Ablation only records the sign.

A triad axis listed under `classifiers` is scored by a pinned reward classifier
on greedy continuations, in the direction in which its GRPO run moved.
Formality, sentiment and toxicity always need one. Other axes keep
fixed choices, and `risk` never accepts a classifier. Only probabilities are
saved, never generated text. Generation uses the configured `batch` unless the
classifier sets its own. `stage_hf.py` stages the classifiers with a complete
tokenizer vocabulary.
Weights load from safetensors where published, and otherwise
from `pytorch_model.bin` with the restricted tensor unpickler. Their file
hashes enter the `intervene` fingerprint. The Python API also supports
held-out BPB and an optional `lm_eval` environment.

`scripts/osc_pilot_pythia70m.sbatch` assumes an existing synced environment
and offline cache under the cluster login. Its positional arguments are
command, optional pilot stage (or `-`) and layer. Additional CLI flags
pass through to the pipeline. Set `WF_PROJECT_DIR`, `HF_HOME`, `WF_DATA`
and `WF_CONFIG` in the job environment or pass `--config` directly.
Supply the allocation with `sbatch --account` and request a GPU with
`--gpus-per-node=1` for all commands except `prepare-data` and `associate`.
