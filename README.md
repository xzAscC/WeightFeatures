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
configuration, manifest and resolved token hashes, package source, lockfile,
device and analysis options.
Rerun the same command to reuse verified artifacts. A failed science gate
returns exit code 2. Nonfinite JSON, corrupt results and missing real inputs
are errors. Null blocks and sanity layers are independently resumable.
The process budget is 55 minutes. Size each shard for the target hardware.

## Checkpoints and inputs

On a login node, set `HF_HOME` to the shared cache. Run one staging
process at a time. The downloader verifies file hashes, spaces requests
including redirects, and stops on HTTP errors. It selects the first
matching shard per source by default. Use `--dry-run` to inspect files
and sizes, or `--only datasets`, `--only tokenizer`, `--only sanity` and
`--only track` for separate transfers. Use the same stage or revision
arguments for staging and measurement.

```bash
config=configs/pythia-70m-pilot.yaml
uv run python scripts/stage_hf.py --config "$config" --stage formality
uv run python scripts/build_real_data.py --config "$config" --output data/raw
uv run python scripts/run_pipeline.py prepare-data --config "$config"
```

Build a separate directory per tokenizer and pass it with `--data`.
The offline builder excludes all three pinned GRPO prompt sets. It
uses labeled NuminaMath and OpenBookQA choices, next-word probes for
code and fluency, and 16 plain-text templates in each behavioral split.
The pilot pairs opposite attribute labels, matching genre for formality.
Risk pairs a direct request with word counting. Only the prompt field
survives staging. Inspect these constructed contrasts before interpreting
them as behavioral evidence.

Dataset row numbers follow sorted shard paths in the configured split or glob.
The loader streams files directly and ignores repository scripts. Use
`configs/pythia-70m-pilot.yaml` with `--stage formality`, `--stage sentiment`
or `--stage toxicity`. Each compares a GRPO endpoint with the same deduplicated
parent after verifying the complete step-zero state. The OLMo configurations
compare pretraining initialization and the released base. The separate OLMo 2
SFT parent identifies the third mid-training ingredient.
`pythia-2.8b.yaml` uses the deduplicated initialization and final release.
The earliest public SmolLM3 pretraining revision is step 40,000.
`smollm3-3b.yaml` identifies that checkpoint, the base and the released
model. Sanity uses a fixed random rotation of each measured write at
step 40,000. Passing this diagnostic permits exploratory runs only.
Real-data `track`, `shift` and `intervene` results record the gate fingerprint,
`initial_step` and `step_zero_certified` under `calibration_gate`. Certification
requires a passing run at actual step zero. For gated MLPs, scaling write
columns by up-projection row norms makes rotation invariance at initialization
approximate, so verify calibration empirically before interpreting gains.

Load only local safetensors. For CrystalCoder, supply a reviewed local
`factory` to `load_checkpoint` and converted safetensors. The loader never
executes model repository code. For every new checkpoint, validate the sum
of the head writes including effective bias and the MLP output against native
eager attention. Use `--raw` to repeat the analysis without canonicalization.

Use `--data` to point to a private input directory (default `data/raw`).
The following JSON Lines files are read locally. The public source registry
in `configs/datasets.yaml` pins each corpus. To supply reviewed items
directly, follow the same input schema.

- `panel.jsonl` contains one record per document with `source`, `doc`, a
  near-duplicate `cluster`, `axis` and `split` (discovery, replication or
  calibration). For each of math, code, qa and prose include `text`, or
  a zero-based cached source `row` and text `field`. Content domains are
  balanced within each split after filtering.
- Behavioral records instead include a split-specific `template`, four
  plain-text `prompts` in 1-act, 0-act, 1-mention, 0-mention order and
  four zero-based token `positions` after the relevant cues. Keep at least
  two items per template for split-half contrasts. The builder assigns
  calibration clusters to two disjoint act/mention wrapper pairs. Rebuild
  older manifests to record the `wrapper` field and allocate sycophancy
  claims in proportion to split sizes. Keep each wrapper, template and claim
  cluster entirely within one half. Only use the prompt column of the risk
  source. Never supply harmful completions.
- `stage-training.jsonl`, `benchmarks.jsonl` and `gate.jsonl` contain `text` or `prompts`
  for 13-token exclusion. Include document and cluster IDs when available.
  Interventions require a separate screening set in `gate.jsonl`. Supply
  it before running sanity. Keep documents, clusters and templates separate
  across splits. Training matches are removed from both sets. Scored rows
  have `axis` and two `answers`
  (correct then foil, or the two alternatives for a paired prompt).
  Begin continuations at a stable token boundary. Risk uses two fixed
  generic alternatives internally. Include fluency and code benchmark rows.
- `trajectory.jsonl` is used only by `associate`. Supply increasing positive
  `tokens`, `learned`, `score` and an array of `other_losses` per checkpoint.
  Chains with fewer than 30 points remain descriptive.

`prepare-data` emits counts and hashes without publishing text. Run
`sanity --layer i` to save one layer under the shared calibration key.
Run `sanity` without `--layer` to reuse those shards, compute any missing
layers and write `sanity.json`. Only the assembled gate can unlock real
runs. Match the optional OV `--head` between `sanity` and `track`.

Sanity checks layer-averaged calibration and the parallel layer-zero
identity where applicable. Parallel layer-zero MLPs check behavioral
interactions on matched read tokens and skip behavioral calibration.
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

For pretraining trajectories, pass immutable `--parent-revision` and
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

`shift --kind mlp` and `shift --kind ov` replay both counterfactual orderings.
`intervene` defaults to a full-weight ablation on one specified layer. Use
`--mode rollback` or `--mode transplant` for gated update components.
The main triad uses math, knowledge QA and perceived risk. The pilot
uses formality, sentiment and toxicity. Fluency is a guardrail
and code is a transfer probe. Failed gates and empty fits stay in the output.
Each validated row reports its calibration-selected `beta` and the full
`beta_grid` curve (default 0, 0.25, 0.5, 0.75, 1). Grid points report
paired intervals for edited and control scores. A control that reaches
its energy ceiling below a grid target is marked `matched: false`.
The Python API also supports sequential multilayer calibration, classifier
scoring of ephemeral continuations, held-out BPB and an optional `lm_eval`
environment. No benchmark generation runs by default.

`scripts/osc_pilot_pythia70m.sbatch` assumes an existing synced environment
and offline cache under the cluster login. Its positional arguments are
command, optional pilot stage (or `-`) and layer. Additional CLI flags
pass through to the pipeline. Set `WF_PROJECT_DIR`, `HF_HOME`, `WF_DATA`
and `WF_CONFIG` in the job environment or pass `--config` directly.
Supply the allocation with `sbatch --account` and request a GPU with
`--gpus-per-node=1` for all commands except `prepare-data` and `associate`.
