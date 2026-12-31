#!/bin/bash
#SBATCH --job-name=wf-pilot
#SBATCH --time=00:59:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=256G
# Override with sbatch --mem=64G for the 70M pilot.
#SBATCH --output=wf-pilot-%j.log

set -euo pipefail
# Supply --account and, for model commands, --gpus-per-node=1 at submission.
: "${WF_PROJECT_DIR:?set project directory}"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 UV_OFFLINE=1
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
cd "$WF_PROJECT_DIR"
command -v uv
cmd=${1:-sanity}
if (( $# )); then shift; fi
args=(--config "${WF_CONFIG:-configs/pythia-70m-pilot.yaml}" --data "${WF_DATA:-data/raw}")
if (( $# )) && [[ $1 != --* ]]; then
    if [[ $1 != - ]]; then args+=(--stage "$1"); fi
    shift
fi
if (( $# )) && [[ $1 != --* ]]; then
    args+=(--layer "$1")
    shift
fi
case "$cmd" in
    prepare-data|associate) device=cpu ;;
    *) device=cuda ;;
esac
if [[ $cmd != associate ]]; then
    : "${HF_HOME:?set staged HF cache}"
    export HF_HOME
    test -d "$HF_HOME"
fi
# The CLI preflights the resolved command, stage and revision overrides.
exec uv run --frozen --no-sync python scripts/run_pipeline.py "$cmd" \
    --preflight --device "$device" "${args[@]}" "$@"
