#!/bin/bash
#SBATCH --job-name=wf-pilot
#SBATCH --time=00:59:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gpus-per-node=1
#SBATCH --output=wf-pilot-%j.log

set -euo pipefail
# Supply the allocation via sbatch --account or SBATCH_ACCOUNT.
: "${WF_PROJECT_DIR:?set project directory}"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 UV_OFFLINE=1
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
cd "$WF_PROJECT_DIR"
config=configs/pythia-70m-pilot.yaml
test -r "$config"
command -v uv
cmd=${1:-sanity}
stage=${2:-formality}
if [[ $cmd == associate ]]; then
    test -s data/raw/trajectory.jsonl
else
    : "${HF_HOME:?set staged HF cache}"
    export HF_HOME
    test -d "$HF_HOME"
    for name in panel benchmarks stage-training; do
        test -s "data/raw/$name.jsonl"
    done
    if [[ $cmd == intervene ]]; then test -s data/raw/gate.jsonl; fi
    uv run --frozen --no-sync python - "$stage" <<'PY'
import sys
import torch
import yaml
from weight_features.models import snapshot, weight_files
assert torch.cuda.is_available(), "GPU unavailable"
with open("configs/pythia-70m-pilot.yaml") as file:
    config = yaml.safe_load(file)
config.update(config["stages"][sys.argv[1]])
for key in ("initial", "parent", "step0", "target"):
    spec = config[key]
    root = snapshot(**spec)
    assert all(p.is_file() for p in weight_files(root, spec["repo"]))
PY
fi
exec uv run --frozen --no-sync python scripts/run_pipeline.py "$cmd" \
    --config "$config" --device cuda --stage "$stage" --layer "${3:-1}"
