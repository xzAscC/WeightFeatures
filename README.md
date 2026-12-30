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

Prestage the pinned Hugging Face snapshots in the local cache. Dataset row
numbers use sorted local shard paths within the configured split or glob.
The loader streams files directly and ignores repository scripts. Use
`configs/pythia-70m-pilot.yaml` with `--stage formality`, `--stage sentiment`
or `--stage toxicity`. Each compares a GRPO endpoint with the same deduplicated
parent after verifying the complete step-zero state. The OLMo configurations
compare pretraining initialization and the released base. The separate OLMo 2
SFT parent identifies the third mid-training ingredient.

Load only local safetensors. For CrystalCoder, supply a reviewed local
`factory` to `load_checkpoint` and converted safetensors. The loader never
executes model repository code. For every new checkpoint, validate the sum
of the head writes including effective bias and the MLP output against native
eager attention. Use `--raw` to repeat the analysis without canonicalization.

Use `--data` to point to a private input directory (default `data/raw`).
The following JSON Lines files are read locally. The public source registry
in `configs/datasets.yaml` pins each corpus. Reviewed counterfactuals and
benchmark items must be provided separately.

- `panel.jsonl` contains one record per document with `source`, `doc`, a
  near-duplicate `cluster`, `axis` and `split` (discovery, replication or
  calibration). For each of math, code, qa and prose include `text`, or
  a zero-based cached source `row` and text `field`. Content domains are
  balanced within each split after filtering.
- Behavioral records instead include a split-specific `template`, four
  plain-text `prompts` in 1-act, 0-act, 1-mention, 0-mention order and
  four zero-based token `positions` after the relevant cues. Keep at least
  two items per template for split-half contrasts. Only use the prompt
  column of the risk source. Never supply harmful completions.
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

`prepare-data` emits counts and hashes without publishing text. `sanity`
checks layer-averaged step-zero calibration, the parallel layer-zero identity
where applicable and recovery of a calibration-derived direction for each
axis at the requested layer. A missing detection limit blocks the real run.
Use the same `--layer` and optional OV `--head` for `sanity` and `track`.
Tracking repeats the recovery check on the trained model. Cross-evaluation
rows index old and new weights, columns index old and new inputs.
Ledger pairs give observed and null energies.

`shift --kind mlp` and `shift --kind ov` replay both counterfactual orderings.
`intervene` defaults to a full-weight ablation on one specified layer. Use
`--mode rollback` or `--mode transplant` for gated update components.
The triad uses math, knowledge QA and perceived risk. Fluency is a guardrail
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
command, pilot stage and layer. Set `WF_PROJECT_DIR` and `HF_HOME` in the
job environment and supply the allocation with `sbatch --account`.
