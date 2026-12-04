#!/bin/bash
# CoTAC unified evaluation entry point.
#
# Quick start:
#   bash scripts/run_eval.sh
#   MODEL=llava_ov_7b DATASET=streamingbench bash scripts/run_eval.sh
#   MODEL=qwen3_vl_8b DATASET=videomme VIDEOMME_SUBSET=short bash scripts/run_eval.sh
#
# Supported MODEL:   llava_ov_7b | qwen3_vl_8b
# Supported DATASET: streamingbench | ovobench | videomme | egoschema | mvbench
#
# Default paths, GPUs, and CoTAC hyper-parameters live in config.sh.
# Any value can be overridden inline via environment variables (e.g. GPU=0,1 CHUNKS=2 LIMIT=10).

set -euo pipefail

# ── Primary knobs ────────────────────────────────────────────────────────────
MODEL="${MODEL:-llava_ov_7b}"
DATASET="${DATASET:-streamingbench}"

# ── Load central config ──────────────────────────────────────────────────────
COTAC_ROOT="${COTAC_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
source "${COTAC_ROOT}/config.sh"

export LLAVA_ROOT="${LLAVA_ROOT:-${COTAC_ROOT}/LLaVA-NeXT}"
export PYTHONPATH="${COTAC_ROOT}:${LLAVA_ROOT}:${PYTHONPATH:-}"

# ── Model family -> (type, weights path, python env) ─────────────────────────
if [ -z "${MODEL_PATH:-}" ] || [ -z "${MODEL_TYPE:-}" ]; then
    case "${MODEL}" in
        llava_ov_7b) MODEL_TYPE="llava";    MODEL_PATH="${COTAC_LLAVA_MODEL}" ;;
        qwen3_vl_8b) MODEL_TYPE="qwen3_vl"; MODEL_PATH="${COTAC_QWEN3_MODEL}" ;;
        *)
            echo "Unknown MODEL: ${MODEL}" >&2
            echo "Supported: llava_ov_7b | qwen3_vl_8b" >&2
            echo "(or set MODEL_TYPE + MODEL_PATH to use a custom checkpoint)" >&2
            exit 1 ;;
    esac
fi

if [ -z "${PYTHON:-}" ]; then
    case "${MODEL_TYPE}" in
        llava)          PYTHON="${COTAC_PYTHON_LLAVA:-python}" ;;
        qwen3_vl|qwen3) PYTHON="${COTAC_PYTHON_QWEN3:-python}" ;;
        *)              PYTHON="python" ;;
    esac
fi

echo "[CoTAC] MODEL=${MODEL} (${MODEL_TYPE})  DATASET=${DATASET}  GPU=${GPU}  CHUNKS=${CHUNKS}  KV_SIZE=${KV_SIZE}"
echo "[CoTAC] PYTHON=${PYTHON}"

# Optional multi-GPU sharding for high-res Qwen3-VL on 24GB GPUs
if [ "${COTAC_QWEN_SHARD:-0}" = "1" ]; then
    export CUDA_VISIBLE_DEVICES="${GPU}"
    CHUNKS=1
    echo "[CoTAC] COTAC_QWEN_SHARD=1: sharding model across GPUs ${GPU} (CHUNKS=1)"
fi

cd "${COTAC_ROOT}"

COMMON_ARGS=(
    --benchmark "${DATASET}"
    --model "${MODEL_PATH}"
    --model_type "${MODEL_TYPE}"
    --model_name "${MODEL}"
    --kv_size "${KV_SIZE}"
    --gpu "${GPU}"
    --chunks "${CHUNKS}"
    --encode_chunk_size "${COTAC_VIT_BATCH:-8}"
)
if [ -n "${LIMIT:-}" ]; then
    COMMON_ARGS+=(--limit "${LIMIT}")
fi

case "${DATASET}" in
    streamingbench)
        READY_ARGS=()
        if [ "${COTAC_STREAMINGBENCH_READY:-1}" = "1" ]; then
            READY_ARGS+=(--ready)
            [ "${COTAC_READY_CORE_ONLY:-0}" = "1" ] && READY_ARGS+=(--core_only)
        fi
        "${PYTHON}" eval/run_eval.py "${COMMON_ARGS[@]}" "${READY_ARGS[@]}" "$@"
        ;;
    videomme)
        SUBSET="${VIDEOMME_SUBSET:-all}"
        if [ "${SUBSET}" = "all" ]; then
            SUBSETS=(short medium long)
        else
            read -ra SUBSETS <<< "${SUBSET}"
        fi
        for s in "${SUBSETS[@]}"; do
            echo "=== VideoMME (${s}) ==="
            "${PYTHON}" eval/run_eval.py "${COMMON_ARGS[@]}" --subsets "${s}" "$@"
        done
        ;;
    ovobench|egoschema|mvbench)
        "${PYTHON}" eval/run_eval.py "${COMMON_ARGS[@]}" "$@"
        ;;
    *)
        echo "Unknown DATASET: ${DATASET}" >&2
        echo "Supported: streamingbench | ovobench | videomme | egoschema | mvbench" >&2
        exit 1 ;;
esac

echo "[CoTAC] Done."
