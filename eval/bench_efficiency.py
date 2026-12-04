#!/usr/bin/env python
"""
CoTAC inference-efficiency benchmark — peak GPU memory, TTFT, TPOT vs input frames.

Measures, for one video at several streamed durations (end_times):
  * peak_mem_gb : torch.cuda.max_memory_allocated()/1024**3  (HERMES abstract_hermes
                  get_gpu_memory_usage_gb), reset per measurement so it covers
                  encode + compress + QA for that frame count.
  * ttft_s      : Time-To-First-Token. Timer starts at QA prefill entry, marked at
                  decode step==0 — identical placement to HERMES
                  llavaov_hermes.question_answering. (cuda.synchronize added for
                  accuracy; pass --no_sync to match HERMES's no-sync number exactly.)
  * tpot_s      : Time-Per-Output-Token = (total_gen - ttft) / (n_tokens - 1).
  * enc_s       : video encode+compress time for that frame count (CoTAC-specific;
                  grows with frames, unlike TTFT/TPOT which stay ~flat thanks to the
                  fixed KV budget — that flatness is the point to show vs HERMES).

Each frame count is measured FROM SCRATCH (session reset → encode 0..N → QA) so the
numbers are directly comparable to "process N frames then answer".

Usage (paths are repo-relative; run from the repo root):
  PYTHONPATH=.:LLaVA-NeXT \
  python eval/bench_efficiency.py \
      --video data/streamingbench/videos/sample_66_real.mp4 \
      --prior_root prior_maps/streamingbench \
      --end_times 30 60 120 300 600 \
      --gpu 0 --repeats 3 --max_new_tokens 64 --out results/bench_efficiency.csv

Run under the same env vars as scripts/run_eval.sh (COTAC_USE_STREAMING_KV=1,
COTAC_KV_CANVAS=1, COTAC_KV_DELIM_MODE=text_event, COTAC_KV_STATIC_MAX_KV=2, ...) so the
config matches the evaluated model. Needs an IDLE GPU (other load skews timing).
"""
from __future__ import annotations

import argparse
import csv
import os
import statistics
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cotac_paths import PRIOR_MAPS, DEFAULT_MODEL

from eval.llava_cotac import (
    CoTACStreamingBenchEvaluator,
    load_cotac_model,
    _format_mcqa_prompt,
    _build_llava_input_ids,
    _split_input_ids_at_image,
    SYSTEM_PREFIX,
)
from eval.prior_utils import video_id_from_path, ensure_video_priors
from pruning.context import CoTACVideoContext
from model.llava_cotac import _generate_from_kv

# A generic open-ended prompt → sustained decode so TPOT is stable.
_BENCH_QUESTION = "Describe in detail what is happening in the video."
_BENCH_CHOICES = ["Option A.", "Option B.", "Option C.", "Option D."]


def _setup_session(ev: CoTACStreamingBenchEvaluator, video_path: str) -> str:
    vid = video_id_from_path(video_path)
    metadata = ensure_video_priors(
        video_path, ev.prior_root, video_id=vid,
        gpu_id=ev.gpu_id, extract_cutype=ev.extract_cutype,
    )
    ev._video_id = vid
    ev._video_path = video_path
    ev._native_fps = float(metadata.get("native_fps", 25.0))
    ev._total_frames = int(metadata.get("total_frames", 0))
    CoTACVideoContext.clear()
    CoTACVideoContext.set_video(vid, ev.prior_root, int(round(ev._native_fps)), video_path)
    return vid


@torch.inference_mode()
def _measure_once(ev: CoTACStreamingBenchEvaluator, end_time: float, max_new_tokens: int) -> dict:
    model = ev.model
    dev = model.device

    # Fresh session: encode this video from 0 → end_time, then answer once.
    ev._reset_video_session()
    if ev._kv_manager is not None:
        ev._kv_manager.state.native_fps = ev._native_fps
    init_ids = ev.tokenizer(SYSTEM_PREFIX, return_tensors="pt").input_ids.to(dev)
    model.init_prompt_ids = init_ids
    model.clear_cache()
    model.encode_init_prompt()

    max_gfi = ev._end_time_to_max_gfi(end_time)

    torch.cuda.reset_peak_memory_stats(dev)
    torch.cuda.synchronize(dev)
    t_enc = time.perf_counter()
    ev._encode_up_to(max_gfi)
    torch.cuda.synchronize(dev)
    enc_s = time.perf_counter() - t_enc

    # QA — _generate_from_kv records TTFT/TPOT into model._bench_metrics.
    formatted = _format_mcqa_prompt(_BENCH_QUESTION, _BENCH_CHOICES)
    input_ids = _build_llava_input_ids(ev.tokenizer, formatted).to(dev)
    _prefix, suffix_ids = _split_input_ids_at_image(input_ids)

    model._bench_timing = True
    model._bench_metrics = {}
    _generate_from_kv(model, suffix_ids.to(dev), max_new_tokens=max_new_tokens,
                      temperature=0.0, repetition_penalty=1.1)
    model._bench_timing = False
    bm = dict(model._bench_metrics)

    peak_gb = torch.cuda.max_memory_allocated(dev) / (1024 ** 3)
    return {
        "end_time_s": end_time,
        "max_gfi": max_gfi,
        "kv_len": bm.get("kv_len", 0),
        "peak_mem_gb": round(peak_gb, 3),
        "ttft_s": round(bm.get("ttft_s", float("nan")), 4),
        "tpot_s": round(bm.get("tpot_s", float("nan")), 4),
        "enc_s": round(enc_s, 3),
        "n_gen_tokens": bm.get("n_gen_tokens", 0),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--prior_root", default=os.path.join(PRIOR_MAPS, "streamingbench"))
    ap.add_argument("--model_path", default=DEFAULT_MODEL)
    ap.add_argument("--end_times", type=float, nargs="+", default=[30, 60, 120, 300, 600])
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--repeats", type=int, default=3, help="measured repeats per point (median)")
    ap.add_argument("--max_new_tokens", type=int, default=64)
    ap.add_argument("--no_sync", action="store_true", help="omit cuda.synchronize (match HERMES exactly)")
    ap.add_argument("--out", default="results/bench_efficiency.csv")
    args = ap.parse_args()

    _, model, proc = load_cotac_model(args.model_path, device_map=f"cuda:{args.gpu}")
    if args.no_sync:
        model._bench_no_sync = True
    ev = CoTACStreamingBenchEvaluator(
        model=model, tokenizer=model.tokenizer, image_processor=proc,
        prior_root=args.prior_root, gpu_id=args.gpu, extract_cutype=True,
    )
    vid = _setup_session(ev, args.video)
    print(f"[bench] video={vid} fps={ev._native_fps:.2f} total_frames={ev._total_frames} "
          f"sync={not args.no_sync}")

    # One warmup point (kernels/autotune) — discarded.
    _measure_once(ev, args.end_times[0], args.max_new_tokens)

    rows = []
    for et in args.end_times:
        reps = [_measure_once(ev, et, args.max_new_tokens) for _ in range(args.repeats)]
        row = dict(reps[0])
        for k in ("peak_mem_gb", "ttft_s", "tpot_s", "enc_s"):
            row[k] = round(statistics.median(r[k] for r in reps), 4)
        rows.append(row)
        print(f"  end={et:>5.0f}s  frames={row['max_gfi']:>6}  kv={row['kv_len']:>5}  "
              f"peak={row['peak_mem_gb']:>6.2f}GB  TTFT={row['ttft_s']:>6.3f}s  "
              f"TPOT={row['tpot_s']:>6.4f}s  enc={row['enc_s']:>6.1f}s  ntok={row['n_gen_tokens']}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"[bench] wrote {args.out}")


if __name__ == "__main__":
    main()
