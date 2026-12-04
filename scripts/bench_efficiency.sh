#!/bin/bash
# Synchronized efficiency benchmark (TTFT, decode latency, peak VRAM).
#
# Usage:
#   bash scripts/bench_efficiency.sh --video path/to/video.mp4
#   GPU=0 REPEATS=3 bash scripts/bench_efficiency.sh --video path/to/video.mp4

set -euo pipefail

COTAC_ROOT="${COTAC_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
source "${COTAC_ROOT}/config.sh"

PYTHON="${PYTHON:-${COTAC_PYTHON_LLAVA:-python}}"
export LLAVA_ROOT="${LLAVA_ROOT:-${COTAC_ROOT}/LLaVA-NeXT}"
export PYTHONPATH="${COTAC_ROOT}:${LLAVA_ROOT}:${PYTHONPATH:-}"

cd "${COTAC_ROOT}"

"${PYTHON}" eval/bench_efficiency.py     --model_path "${COTAC_LLAVA_MODEL}"     --gpu "${GPU%%,*}"     --repeats "${REPEATS:-3}"     --max_new_tokens "${MAX_NEW_TOKENS:-64}"     --out "${OUT:-results/bench_efficiency.csv}"     "$@"
