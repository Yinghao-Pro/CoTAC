#!/usr/bin/env python3
"""Unified CoTAC evaluation CLI.

One entry point for LLaVA-OneVision and Qwen3-VL CoTAC evaluators.
Supports ready filtering, chunk naming/merge, and per-benchmark
accuracy summarization.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing
import os
import time
import sys
from datetime import datetime
from typing import Any


COTAC_ROOT = os.environ.get(
    "COTAC_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
sys.path.insert(0, COTAC_ROOT)
from cotac_paths import LLAVA_ROOT, DEFAULT_MODEL as _DEFAULT_MODEL
DEFAULT_MODEL = os.environ.get(
    "COTAC_STREAMINGBENCH_MODEL", os.environ.get("COTAC_MODEL", _DEFAULT_MODEL))


def _infer_model_name(model_type: str, model_path: str) -> str:
    explicit = os.environ.get("MODEL_NAME") or os.environ.get("COTAC_MODEL_NAME")
    if explicit:
        return explicit

    mt = model_type.lower()
    base = os.path.basename(os.path.normpath(model_path)).lower()
    if mt in {"qwen3_vl", "qwen3"}:
        if "8b" in base:
            return "qwen3_vl_8b"
        if "32b" in base:
            return "qwen3_vl_32b"
        return "qwen3_vl"
    if "72b" in base:
        return "llava_ov_72b"
    if "7b" in base:
        return "llava_ov_7b"
    if "0.5b" in base or "0_5b" in base:
        return "llava_ov_0_5b"
    return base.replace("-", "_").replace(".", "_") or mt


def _setup_pythonpath() -> None:
    for path in (COTAC_ROOT, LLAVA_ROOT):
        if path and path not in sys.path:
            sys.path.insert(0, path)


_setup_pythonpath()


def _load_samples(benchmark: str, loader_kwargs: dict[str, Any]) -> list[dict[str, Any]]:
    from eval.benchmarks import BENCHMARKS

    loader = BENCHMARKS[benchmark]["loader"]
    return loader(**loader_kwargs)


def _worker(
    chunk_idx: int,
    num_chunks: int,
    benchmark: str,
    loader_kwargs: dict[str, Any],
    save_dir: str,
    model_path: str,
    prior_root: str,
    gpu_id: int,
    debug: bool,
    extract_cutype: bool,
    model_type: str,
    kv_size: int,
    encode_chunk_size: int,
    limit: int | None = None,
    offline_compact: bool = False,
    offset: int = 0,
) -> None:
    _setup_pythonpath()

    import logging
    import logzero
    import pandas as pd
    from logzero import logger

    logzero.loglevel(logging.DEBUG if debug else logging.WARNING)

    from pruning.config import reload_cotac_config

    os.makedirs(save_dir, exist_ok=True)
    samples = _load_samples(benchmark, loader_kwargs)

    if offset:
        samples = samples[offset:]
    if limit is not None:
        samples = samples[:limit]
    if num_chunks > 1:
        chunk_size = math.ceil(len(samples) / num_chunks)
        start = chunk_idx * chunk_size
        samples = samples[start : start + chunk_size]

    logger.info(
        f"Benchmark {benchmark} chunk {chunk_idx}/{num_chunks}: "
        f"{len(samples)} videos on cuda:{gpu_id}"
    )
    _cfg_print = dict(reload_cotac_config().config)
    if model_type.lower() in {"qwen3_vl", "qwen3"}:
        # Qwen scales every per-frame budget by R = native_tokens/196 per video,
        # so the base 196/100 below are NOT the effective values. The real
        # per-video numbers are logged as
        # "[qwen-cotac:<id>] native grid ... R=.. -> n_i=.. n_p=..".
        for k in ("cotac_n_i", "cotac_n_p", "cotac_bg_tokens", "cotac_dyn_min",
                  "cotac_det_min", "cotac_token_rate"):
            _cfg_print[k] = f"{_cfg_print[k]}×R (per-video)"
    logger.info(f"Config: {_cfg_print}")

    model_type = model_type.lower()
    if model_type == "llava":
        from eval.benchmarks import BENCHMARKS
        from eval.llava_cotac import (CoTACOfflineEvaluator,
                                         CoTACStreamingBenchEvaluator,
                                         load_cotac_model)

        # Offline benchmarks (e.g. VideoMME): encode the whole video once,
        # answer all questions from the stored tokens — no per-question loop.
        evaluator_cls = (CoTACOfflineEvaluator
                         if BENCHMARKS.get(benchmark, {}).get("offline")
                         else CoTACStreamingBenchEvaluator)
        _, model, proc = load_cotac_model(model_path, device_map=f"cuda:{gpu_id}")
        evaluator = evaluator_cls(
            model=model,
            tokenizer=model.tokenizer,
            image_processor=proc,
            prior_root=prior_root,
            gpu_id=gpu_id,
            extract_cutype=extract_cutype,
            benchmark_name=benchmark,
            tqdm_position=chunk_idx,
        )
        if offline_compact and hasattr(model, "streaming"):
            model.streaming = False
            logger.info("Offline compact enabled: model.streaming=False")
    elif model_type in {"qwen3_vl", "qwen3"}:
        # Native-resolution Qwen frames can be far larger than 196 tokens, so a 7B
        # model + native activations may not fit one 24G card. COTAC_QWEN_SHARD=1
        # keeps native resolution and instead shards the model across all visible
        # GPUs (device_map="auto"); CUDA_VISIBLE_DEVICES is then set by eval.sh to
        # the GPU list. Default (unset): pin to one GPU as before.
        shard_mode = os.environ.get("COTAC_QWEN_SHARD") == "1"
        if not shard_mode:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        from eval.qwen_cotac import QwenCoTACEvaluator, load_qwen_cotac_model

        model, proc = load_qwen_cotac_model(
            model_path,
            kv_size=kv_size,
            streaming=False if offline_compact else os.environ.get("COTAC_USE_STREAMING_KV", "1") == "1",
            sample_fps=1.0,
            device_map="auto" if shard_mode else {"": 0},
            model_type=model_type,
        )
        evaluator = QwenCoTACEvaluator(
            model=model,
            processor=proc,
            prior_root=prior_root,
            gpu_id=0,
            extract_cutype=extract_cutype,
            encode_chunk_size=encode_chunk_size,
            benchmark_name=benchmark,
            tqdm_position=chunk_idx,
        )
    else:
        raise ValueError(f"Unsupported --model_type {model_type!r}")

    out_csv = os.path.join(save_dir, f"{num_chunks}_{chunk_idx}.csv")

    # Resume: skip videos already written to out_csv.
    done_ids: set = set()
    if os.path.isfile(out_csv) and os.path.getsize(out_csv) > 0:
        with open(out_csv, newline="", encoding="utf-8") as _f:
            for row in csv.DictReader(_f):
                done_ids.add(str(row.get("video_id", "")))
        if done_ids:
            print(f"[chunk {chunk_idx}] resuming — {len(done_ids)} videos already done")
            samples = [s for s in samples if str(s.get("video_id", "")) not in done_ids]

    # Monkey-patch analyze_video to write each result immediately after it's produced.
    _orig_analyze_video = evaluator.analyze_video
    _csv_file = open(out_csv, "a", newline="", encoding="utf-8")
    _writer: list = [None]  # mutable container so the closure can assign

    def _analyze_video_and_flush(video_sample):
        new_rows = _orig_analyze_video(video_sample)
        if new_rows:
            if _writer[0] is None:
                _writer[0] = csv.DictWriter(
                    _csv_file, fieldnames=list(new_rows[0].keys()),
                    quoting=csv.QUOTE_NONNUMERIC, extrasaction="ignore",
                )
                if not done_ids and os.path.getsize(out_csv) == 0:
                    _writer[0].writeheader()
            for row in new_rows:
                _writer[0].writerow(row)
            _csv_file.flush()
        return new_rows

    evaluator.analyze_video = _analyze_video_and_flush
    try:
        df = evaluator.analyze(samples, debug=debug)
    finally:
        _csv_file.close()
        evaluator.analyze_video = _orig_analyze_video

    print(f"[chunk {chunk_idx}] wrote {out_csv} ({len(df) + len(done_ids)} questions total)")


def _merge_chunks(save_dir: str, num_chunks: int, results_path: str) -> None:
    with open(results_path, "w", newline="", encoding="utf-8") as out_f:
        writer = None
        for idx in range(num_chunks):
            chunk_file = os.path.join(save_dir, f"{num_chunks}_{idx}.csv")
            if not os.path.isfile(chunk_file):
                raise FileNotFoundError(f"Missing chunk output: {chunk_file}")
            with open(chunk_file, "r", encoding="utf-8") as in_f:
                reader = csv.DictReader(in_f)
                if writer is None and reader.fieldnames:
                    writer = csv.DictWriter(out_f, fieldnames=reader.fieldnames)
                    writer.writeheader()
                if writer is not None:
                    for row in reader:
                        writer.writerow(row)
            os.remove(chunk_file)


def _summarize_results(results_path: str, save_dir: str) -> None:
    import pandas as pd

    if not os.path.isfile(results_path) or os.path.getsize(results_path) == 0:
        print("No results to summarize (all videos skipped — see logs/prior_skip.txt).")
        return
    try:
        df = pd.read_csv(results_path)
    except pd.errors.EmptyDataError:
        print("No results to summarize (all videos skipped — see logs/prior_skip.txt).")
        return
    if "qa_acc" not in df.columns:
        return

    n = len(df)
    acc = df["qa_acc"].mean() * 100 if n else 0.0
    lines = [
        "=" * 60,
        "EVALUATION RESULTS",
        "=" * 60,
        f"#Samples: {n}",
        f"Average qa_acc: {acc:.2f}%",
        "",
        "=" * 60,
        "TASK-SPECIFIC ACCURACY",
        "=" * 60,
    ]
    if "task" in df.columns:
        for task in sorted(df["task"].fillna("").unique()):
            sub = df[df["task"].fillna("") == task]
            lines.append(f"{task}: {sub['qa_acc'].mean() * 100:.2f}% (n={len(sub)})")
    lines.append("=" * 60)
    text = "\n".join(lines)
    print("\n" + text)
    with open(os.path.join(save_dir, "eval_results.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


def _filter_ready_samples(
    samples: list[dict[str, Any]],
    prior_root: str,
    save_dir: str,
    limit: int | None,
    core_only: bool,
    list_only: bool,
    filtered_anno: str | None,
) -> str:
    from eval.prior_utils import filter_anno_by_complete_priors

    require_cutype = not core_only
    ready_list, skipped = filter_anno_by_complete_priors(
        samples, prior_root, require_cutype=require_cutype
    )
    mode = "core+cutype" if require_cutype else "core only"
    print(
        f"Prior filter ({mode}): ready={len(ready_list)}, "
        f"skipped={len(skipped)}, total={len(samples)}"
    )
    if skipped and len(skipped) <= 20:
        print(f"  skipped: {', '.join(skipped)}")
    if list_only:
        sys.exit(0)
    if not ready_list:
        print("No videos with complete priors.", file=sys.stderr)
        sys.exit(1)

    if limit is not None:
        if os.environ.get("COTAC_SAMPLE_EVEN", "0") == "1" and limit < len(ready_list):
            n = len(ready_list)
            idxs = sorted(set(min(round(i * n / limit), n - 1) for i in range(limit)))
            ready_list = [ready_list[j] for j in idxs]
        else:
            ready_list = ready_list[:limit]

    os.makedirs(save_dir, exist_ok=True)
    out_path = filtered_anno or os.path.join(save_dir, "anno_ready.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(ready_list, f, indent=2, ensure_ascii=False)
    return out_path


def _build_loader_kwargs(args: argparse.Namespace, bm: dict[str, Any]) -> dict[str, Any]:
    kwargs: dict[str, Any] = {}
    data_path = args.data_path or bm.get("data_path")
    video_dir = args.video_dir or bm.get("video_dir")

    if data_path:
        kwargs["data_path"] = data_path
    if video_dir:
        kwargs["video_dir"] = video_dir
    if args.subsets:
        kwargs["subsets"] = args.subsets
    if args.modes:
        kwargs["modes"] = args.modes
    return kwargs


def main() -> None:
    from eval.benchmarks import BENCHMARKS

    parser = argparse.ArgumentParser(description="CoTAC unified benchmark evaluator")
    parser.add_argument("--benchmark", required=True, choices=list(BENCHMARKS))
    parser.add_argument("--data_path", default=None)
    parser.add_argument("--video_dir", default=None)
    parser.add_argument("--subsets", nargs="*", default=None)
    parser.add_argument("--modes", nargs="*", default=None)
    parser.add_argument("--model", "--model_path", "--model-path", dest="model_path", default=None)
    parser.add_argument("--model_name", "--model-name", dest="model_name", default=None)
    parser.add_argument("--model_type", "--model-type", dest="model_type",
                        default=os.environ.get("MODEL_TYPE", "llava"),
                        choices=["llava", "qwen3_vl", "qwen3"])
    parser.add_argument("--kv_size", type=int, default=int(os.environ.get("COTAC_KV_TOTAL_BUDGET", "6000")))
    parser.add_argument("--encode_chunk_size", type=int, default=16)
    parser.add_argument("--prior_root", default=None)
    parser.add_argument("--save_dir", default=None)
    parser.add_argument("--gpu", "--gpu_ids", dest="gpu_ids", default=os.environ.get("COTAC_GPU_ID", "0"))
    parser.add_argument("--chunks", "--num_chunks", dest="num_chunks", type=int, default=1)
    parser.add_argument("--chunk_idx", type=int, default=None,
                        help="run only this chunk index (0-based); skips parallel spawn and merge")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--offset", type=int, default=0,
                        help="skip the first N samples (pairs with --limit to re-run a specific chunk)")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--no_cutype", action="store_true")
    parser.add_argument("--ready", action="store_true")
    parser.add_argument("--core_only", action="store_true")
    parser.add_argument("--list_only", action="store_true")
    parser.add_argument("--filtered_anno", default=None)
    args = parser.parse_args()

    bm = BENCHMARKS[args.benchmark]
    if args.ready and args.benchmark != "streamingbench":
        parser.error("--ready is only supported for streamingbench")

    model_path = args.model_path or DEFAULT_MODEL
    model_name = args.model_name or _infer_model_name(args.model_type, model_path)
    prior_root = args.prior_root or bm.get("prior_root") or os.path.join(COTAC_ROOT, "prior_maps")
    # VideoMME priors are organized by subset (prior_maps/videomme/<subset>) for
    # tidy packaging; append the subset unless an explicit --prior_root was given.
    if args.benchmark == "videomme" and not args.prior_root and args.subsets:
        prior_root = os.path.join(prior_root, args.subsets[0])
    limit = args.limit or int(os.environ.get("LIMIT") or 0) or None

    loader_kwargs = _build_loader_kwargs(args, bm)
    if not loader_kwargs.get("data_path"):
        parser.error(f"--data_path required for {args.benchmark}")
    if bm.get("video_dir") is not None and not loader_kwargs.get("video_dir"):
        parser.error(f"--video_dir required for {args.benchmark}")

    subset_tag = "_".join(args.subsets) if args.subsets else "all"
    mode_tag = "_".join(args.modes) if args.modes else subset_tag
    tag = "kv" if os.environ.get("COTAC_USE_STREAMING_KV", "0") == "1" else "dense"
    if args.save_dir:
        save_dir = args.save_dir
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        if args.benchmark == "videomme":
            save_dir = os.path.join(COTAC_ROOT, "results", model_name, args.benchmark, subset_tag, ts)
        elif args.benchmark == "streamingbench":
            save_dir = os.path.join(COTAC_ROOT, "results", model_name, args.benchmark, ts)
        else:
            leaf = f"{tag}_ready_{ts}" if args.ready else f"{mode_tag}_{tag}_{ts}"
            save_dir = os.path.join(COTAC_ROOT, "results", model_name, args.benchmark, leaf)
    results_path = os.path.join(save_dir, "results.csv")

    if args.ready:
        samples = _load_samples(args.benchmark, loader_kwargs)
        filtered_path = _filter_ready_samples(
            samples=samples,
            prior_root=prior_root,
            save_dir=save_dir,
            limit=limit,
            core_only=args.core_only,
            list_only=args.list_only,
            filtered_anno=args.filtered_anno,
        )
        loader_kwargs = {"data_path": filtered_path}
        limit = None

    gpu_ids = [g.strip() for g in args.gpu_ids.split(",") if g.strip()]
    num_chunks = args.num_chunks
    # In shard mode one model instance spans all GPUs (device_map="auto"), so keep
    # a single chunk instead of auto-expanding to one chunk per GPU.
    shard_qwen = os.environ.get("COTAC_QWEN_SHARD") == "1"
    if num_chunks == 1 and len(gpu_ids) > 1 and not shard_qwen:
        num_chunks = len(gpu_ids)
    if num_chunks > len(gpu_ids):
        print(
            f"Warning: num_chunks={num_chunks} > {len(gpu_ids)} GPUs; reusing GPU ids",
            file=sys.stderr,
        )

    os.makedirs(save_dir, exist_ok=True)
    extract_cutype = not args.no_cutype and not args.ready
    offline_compact = (
        args.benchmark in {"videomme"}
        and os.environ.get("COTAC_OFFLINE_COMPACT", "1") != "0"
    )

    print(f"Benchmark: {args.benchmark}")
    print(f"Model: {model_path}")
    print(f"Data: {loader_kwargs.get('data_path')}")
    print(f"Prior root: {prior_root}")
    print(f"GPUs: {gpu_ids}  Chunks: {num_chunks}")
    print(f"Output: {save_dir}")

    if num_chunks == 1:
        _worker(
            0,
            1,
            args.benchmark,
            loader_kwargs,
            save_dir,
            model_path,
            prior_root,
            int(gpu_ids[0]),
            args.debug,
            extract_cutype,
            args.model_type,
            args.kv_size,
            args.encode_chunk_size,
            limit=limit,
            offline_compact=offline_compact,
            offset=args.offset,
        )
    elif args.chunk_idx is not None:
        # Single-chunk re-run: run exactly one chunk on the first GPU, no spawn/merge.
        _worker(
            args.chunk_idx,
            num_chunks,
            args.benchmark,
            loader_kwargs,
            save_dir,
            model_path,
            prior_root,
            int(gpu_ids[0]),
            args.debug,
            extract_cutype,
            args.model_type,
            args.kv_size,
            args.encode_chunk_size,
            limit=limit,
            offline_compact=offline_compact,
            offset=args.offset,
        )
    else:
        procs = []
        for idx in range(num_chunks):
            gpu = gpu_ids[idx % len(gpu_ids)]
            proc = multiprocessing.Process(
                target=_worker,
                args=(
                    idx,
                    num_chunks,
                    args.benchmark,
                    loader_kwargs,
                    save_dir,
                    model_path,
                    prior_root,
                    int(gpu),
                    args.debug,
                    extract_cutype,
                    args.model_type,
                    args.kv_size,
                    args.encode_chunk_size,
                    limit,
                    offline_compact,
                    args.offset,
                ),
            )
            proc.start()
            procs.append(proc)
            if idx < num_chunks - 1:
                time.sleep(5)   # stagger CUDA init to avoid fork race
        for proc in procs:
            proc.join()
            if proc.exitcode:
                raise SystemExit(proc.exitcode)

    if num_chunks > 1 and args.chunk_idx is None:
        _merge_chunks(save_dir, num_chunks, results_path)
    else:
        chunk = os.path.join(save_dir, "1_0.csv")
        if os.path.isfile(chunk):
            os.replace(chunk, results_path)

    print(f"\nResults: {results_path}")
    _summarize_results(results_path, save_dir)


if __name__ == "__main__":
    main()
