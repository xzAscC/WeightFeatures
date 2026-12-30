#!/bin/bash
#SBATCH --account=PAS2324
#SBATCH --job-name=wf-pilot
#SBATCH --time=00:59:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gpus-per-node=1
#SBATCH --output=wf-pilot-%j.log

set -euo pipefail
: "${USER:?missing OSC login}"
project="/fs/ess/PAS2324/$USER/weight_features"
export HF_HOME="/fs/scratch/PAS2324/$USER/hf_cache"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 UV_OFFLINE=1
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
cd "$project"
test -d "$HF_HOME"
config=configs/pythia-70m-pilot.yaml
test -r "$config"
for name in panel benchmarks stage-training; do
    test -s "data/raw/$name.jsonl"
done
command -v uv
uv run --frozen --no-sync python - <<'PY'
import torch
import yaml
from weight_features.models import snapshot, weight_files
assert torch.cuda.is_available(), "GPU unavailable"
with open("configs/pythia-70m-pilot.yaml") as file:
    config = yaml.safe_load(file)
for key in ("initial", "parent"):
    spec = config[key]
    root = snapshot(**spec)
    assert all(p.is_file() for p in weight_files(root, spec["repo"]))
PY
exec uv run --frozen --no-sync python scripts/run_pipeline.py "${1:-sanity}" \
    --config "$config" --device cuda --stage "${2:-formality}" --layer "${3:-1}"
