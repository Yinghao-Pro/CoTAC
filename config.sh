#!/bin/bash
# ============================================================================
# CoTAC Central Configuration
#
# - Top section:    Paper default hyperparameters & internal runtime settings
#                   (usually NO NEED to modify).
# - Bottom section: Machine-specific paths, GPUs, and Conda environments
#                   (EDIT HERE when setting up on a new machine).
#
# Every variable uses `${VAR:-default}` and can also be overridden inline:
#     GPU=0,1 CHUNKS=2 MODEL=qwen3_vl_8b DATASET=videomme bash scripts/run_eval.sh
# ============================================================================

# ----------------------------------------------------------------------------
# [INTERNAL & ALGORITHM DEFAULTS] — Usually no need to edit
# ----------------------------------------------------------------------------

# Repo root (auto-derived from this file's location)
export COTAC_ROOT="${COTAC_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"

# PyTorch / Tokenizer runtime defaults
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

# Stage 1 & 2: Bit-triggered frame sampling & motion-guided token triage
export COTAC_N_I="${COTAC_N_I:-196}"
export COTAC_N_P="${COTAC_N_P:-98}"
export COTAC_FLOC_POOL_RATIO="${COTAC_FLOC_POOL_RATIO:-2}"
export COTAC_DPC_BETA="${COTAC_DPC_BETA:-0.8}"
export STREAMING_ENCODER_BATCH_SIZE="${STREAMING_ENCODER_BATCH_SIZE:-32}"
export COTAC_VIT_BATCH="${COTAC_VIT_BATCH:-8}"
export COTAC_ATTN_SELECT="${COTAC_ATTN_SELECT:-1}"          # 1: ViT attention saliency, 0: MV score

# Stage 3: Type-aware bounded KV cache
export COTAC_USE_STREAMING_KV="${COTAC_USE_STREAMING_KV:-1}"
export COTAC_KV_REDESIGN="${COTAC_KV_REDESIGN:-1}"
export COTAC_KV_STATIC_MAX_KV="${COTAC_KV_STATIC_MAX_KV:-2}"
export COTAC_KV_STATIC_SIM="${COTAC_KV_STATIC_SIM:-0.8}"
export COTAC_KV_COLOCATED_RATIO="${COTAC_KV_COLOCATED_RATIO:-0.3}"
export COTAC_KV_CANVAS="${COTAC_KV_CANVAS:-1}"
export COTAC_KV_DELIM_NL="${COTAC_KV_DELIM_NL:-1}"
export COTAC_FRAME_TAU="${COTAC_FRAME_TAU:-0.8}"

# Codec prior extraction & StreamingBench gating
export COTAC_STREAMINGBENCH_READY="${COTAC_STREAMINGBENCH_READY:-1}"
export COTAC_READY_CORE_ONLY="${COTAC_READY_CORE_ONLY:-0}"
export COTAC_SPARSE_EXTRACT="${COTAC_SPARSE_EXTRACT:-1}"
export COTAC_PRIOR_CAP_END="${COTAC_PRIOR_CAP_END:-0}"

# Helper: locate a Conda environment's python binary by env name (falls back to `python`)
_cotac_find_conda_python() {
    local env_name="$1"
    local base
    for base in "${HOME}/miniconda3" "${HOME}/anaconda3" "${HOME}/miniforge3" "${HOME}/mambaforge" "/opt/conda"; do
        if [ -x "${base}/envs/${env_name}/bin/python" ]; then
            echo "${base}/envs/${env_name}/bin/python"
            return 0
        fi
    done
    echo "python"
}

# Helper: expose pip-installed CUDA 13 nvrtc builtins if present in the Qwen3 env
_cotac_init_cu13_lib() {
    local cu13_lib
    cu13_lib="$(dirname "$(dirname "${COTAC_PYTHON_QWEN3}")")/lib/python3.10/site-packages/nvidia/cu13/lib"
    if [ -d "${cu13_lib}" ]; then
        export LD_LIBRARY_PATH="${cu13_lib}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
    fi
}


# ============================================================================
# >>> USER CONFIGURATION — EDIT THIS SECTION FOR YOUR MACHINE <<<
# ============================================================================

# 1. Hardware & KV-cache budget
export GPU="${GPU:-0,1,2}"                 # Comma-separated CUDA device IDs
export CHUNKS="${CHUNKS:-3}"               # Parallel workers (typically == number of GPUs)
export KV_SIZE="${KV_SIZE:-6000}"          # Unified KV-cache token budget
export COTAC_KV_TOTAL_BUDGET="${COTAC_KV_TOTAL_BUDGET:-$KV_SIZE}"

# 2. Conda Python interpreters (matches the `cotac-llava` and `cotac-qwen3` envs in README.md)
#    Auto-detected from standard Conda paths; replace with explicit paths if installed elsewhere.
export COTAC_PYTHON_LLAVA="${COTAC_PYTHON_LLAVA:-$(_cotac_find_conda_python cotac-llava)}"
export COTAC_PYTHON_QWEN3="${COTAC_PYTHON_QWEN3:-$(_cotac_find_conda_python cotac-qwen3)}"

# 3. Model checkpoint directory & paths
export COTAC_MODELS_DIR="${COTAC_MODELS_DIR:-$(dirname "$COTAC_ROOT")/models}"
export COTAC_LLAVA_MODEL="${COTAC_LLAVA_MODEL:-$COTAC_MODELS_DIR/llava-onevision-qwen2-7b-ov}"
export COTAC_QWEN3_MODEL="${COTAC_QWEN3_MODEL:-$COTAC_MODELS_DIR/Qwen3-VL-8B-Instruct}"

# 4. Dataset video directories
#    Leave as-is if videos are placed or symlinked under `data/<dataset>/videos/`.
export COTAC_STREAMINGBENCH_VIDEOS="${COTAC_STREAMINGBENCH_VIDEOS:-$COTAC_ROOT/data/streamingbench/videos}"
export COTAC_VIDEOMME_VIDEOS="${COTAC_VIDEOMME_VIDEOS:-$COTAC_ROOT/data/videomme/videos}"
export COTAC_OVOBENCH_VIDEOS="${COTAC_OVOBENCH_VIDEOS:-$COTAC_ROOT/data/ovobench/videos}"
export COTAC_EGOSCHEMA_VIDEOS="${COTAC_EGOSCHEMA_VIDEOS:-$COTAC_ROOT/data/egoschema/videos}"
export COTAC_MVBENCH_VIDEOS="${COTAC_MVBENCH_VIDEOS:-$COTAC_ROOT/data/mvbench/videos}"

_cotac_init_cu13_lib
