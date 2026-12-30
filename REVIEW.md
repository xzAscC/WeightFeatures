# Review rules

Kind: research

## Tests

Command: `uv run pytest -q`

## Risk paths

High: `src/weight_features/`, `configs/`, `scripts/`

## Numbers

Run `uv run python scripts/run_pipeline.py sanity --config configs/tiny.yaml`
on CPU. No external data or network should be needed for the tiny fixture.

## What counts as a failure here

- Numeric drift without explanation, leakage, a failed science gate, or an
  output that can be resumed under incompatible inputs.
- A real checkpoint silently replaced with synthetic data.
