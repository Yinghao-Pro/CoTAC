#!/bin/bash
# Batch-extract CoTAC codec priors (NVDEC macroblock MV/CU + frame bits) for any benchmark.
#
# Usage:
#   DATASET=streamingbench GPU=0,1,2,3 WORKERS=8 bash scripts/extract_priors.sh
#   DATASET=videomme SUBSET=short GPU=0,1 WORKERS=4 bash scripts/extract_priors.sh
#   DATASET=ovobench bash scripts/extract_priors.sh
#
# Supported DATASET: streamingbench | videomme | ovobench | egoschema | mvbench

set -euo pipefail

DATASET="${DATASET:-streamingbench}"
SUBSET="${SUBSET:-all}"
WORKERS="${WORKERS:-8}"

COTAC_ROOT="${COTAC_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
source "${COTAC_ROOT}/config.sh"

PYTHON="${PYTHON:-${COTAC_PYTHON_LLAVA:-python}}"
export PYTHONPATH="${COTAC_ROOT}:${PYTHONPATH:-}"

cd "${COTAC_ROOT}"

ARGS=(
    --dataset "${DATASET}"
    --gpus "${GPU}"
    --workers "${WORKERS}"
)
if [ "${DATASET}" = "videomme" ]; then
    ARGS+=(--subset "${SUBSET}")
fi

echo "[CoTAC] Extracting codec priors: DATASET=${DATASET} GPU=${GPU} WORKERS=${WORKERS}"
"${PYTHON}" scripts/extract_priors.py "${ARGS[@]}" "$@"
