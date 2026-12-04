#!/usr/bin/env python3
"""Unified codec-prior batch extractor — works for ALL datasets.

Produces exactly the v5 MB priors the streaming/pruning algorithm consumes,
using the SAME core (`extract_one`) as the on-the-fly extraction in
`eval.prior_utils.ensure_video_priors`, so batch and run-time priors are
byte-identical:

  frame_types.npy  uint8  [N]            I=0 / P=1                (frame type)
  mb_mv.npy        f16    [N,gh,gw,2]     per-MB motion vectors (px)   (mb-level MV)
  mb_cu.npy        u8     [N,gh,gw]       per-MB coding-unit type       (mb-level cutype)
                                          (0=intra, 1=inter, 2=skip)
  pkt_bits.npy     i64    [N]             per-frame packet bytes        (frame-level bits)
  metadata.json    extractor=cotac_v5_mb, grid dims, fps, counts

Output goes to each dataset's prior_root, matching the eval's resolution:
  streamingbench -> prior_maps/streamingbench/<video_id>
  videomme       -> prior_maps/videomme/<subset>/<video_id>
  ovobench       -> prior_maps/ovobench/<video_id>
  egoschema      -> prior_maps/egoschema/<video_id>
  mvbench        -> prior_maps/mvbench/<video_id>

`<video_id>` is the video filename stem (video_id_from_path) — the same key the
evaluators look priors up by.

Usage:
  python scripts/extract_priors.py --dataset streamingbench --workers 8
  python scripts/extract_priors.py --dataset videomme --subset medium --workers 8
  python scripts/extract_priors.py --dataset videomme --subset all --gpus 0,1,2,3
  python scripts/extract_priors.py --dataset egoschema --gpus 0,1 --workers 8
  python scripts/extract_priors.py --dataset streamingbench --full   # full video (default: truncate to last question)
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from multiprocessing.pool import ThreadPool

COTAC_ROOT = os.environ.get(
    "COTAC_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if COTAC_ROOT not in sys.path:
    sys.path.insert(0, COTAC_ROOT)

from eval.benchmarks import BENCHMARKS
from eval.prior_utils import video_id_from_path
from pruning.mb_extractor import extract_one
from cotac_paths import PRIOR_MAPS

SUBSETS = ("short", "medium", "long")
_NEED = ("frame_types.npy", "mb_mv.npy", "mb_cu.npy", "pkt_bits.npy")
_WORKER = os.path.join(COTAC_ROOT, "pruning", "prior_worker.py")


def _extract_subproc(job):
    """Crash-isolated single-video extraction: runs pruning/prior_worker.py (the
    same entry the on-the-fly path uses) in a FRESH subprocess, so a PyNvVideoCodec
    SEGFAULT kills only that child, not the batch. Returns (vid, status, secs)."""
    vid, vp, gpu, force, prior_root, max_s = job
    out_dir = os.path.join(prior_root, vid)
    have = (os.path.exists(os.path.join(out_dir, "metadata.json"))
            and all(os.path.exists(os.path.join(out_dir, f)) for f in _NEED))
    if force and have:
        import shutil
        shutil.rmtree(out_dir, ignore_errors=True)
        have = False
    if have:
        return vid, "cached", 0.0
    cmd = [sys.executable, "-u", _WORKER, "--video_path", vp,
           "--prior_root", prior_root, f"--video_id={vid}",
           "--gpu_id", str(gpu), "--no_cutype"]
    if max_s:
        cmd += ["--max_seconds", str(max_s)]
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True)
    dt = time.time() - t0
    if r.returncode == 0 and all(os.path.exists(os.path.join(out_dir, f)) for f in _NEED):
        return vid, "ok", dt
    if r.returncode is not None and r.returncode < 0:
        return vid, f"ERR_crash(sig{-r.returncode})", dt     # segfault/abort isolated
    return vid, f"ERR_exit{r.returncode}", dt


def _push_video(vid: str, prior_root: str, rel: str, dest: str, rm_local: bool,
                ssh_cmd: str = "ssh") -> bool:
    """rsync prior_maps/<rel>/<vid> to <dest>/<rel>/<vid> on the remote, then
    optionally delete the local copy. -R recreates the dataset/subset subpath.
    ssh_cmd lets you pass a custom transport, e.g. 'ssh -p 2223'."""
    import shutil
    import subprocess
    cmd = ["rsync", "-azP", "-R", "-e", ssh_cmd, os.path.join(rel, vid),
           dest.rstrip("/") + "/"]
    r = subprocess.run(cmd, cwd=PRIOR_MAPS)
    if r.returncode == 0:
        if rm_local:
            shutil.rmtree(os.path.join(prior_root, vid), ignore_errors=True)
        return True
    print(f"[push] FAILED rsync {rel}/{vid} -> {dest} (rc={r.returncode})", flush=True)
    return False


def _load_video_list(dataset: str, subset: str | None):
    """Return (prior_root, [(video_id, video_path, max_seconds), ...]) for one
    dataset (one subset for videomme). Dedups by video_path; skips missing files."""
    bm = BENCHMARKS[dataset]
    loader_kwargs = {"data_path": bm["data_path"]}
    if bm.get("video_dir") is not None:
        loader_kwargs["video_dir"] = bm["video_dir"]
    if dataset == "videomme":
        loader_kwargs["subsets"] = [subset]
    samples = bm["loader"](**loader_kwargs)

    prior_root = bm["prior_root"]
    if dataset == "videomme":
        prior_root = os.path.join(prior_root, subset)

    seen: dict[str, tuple] = {}
    for s in samples:
        vp = s.get("video_path")
        if not vp or not os.path.isfile(vp):
            continue
        vid = video_id_from_path(vp)
        # max_seconds = last question end_time (streaming truncation), else None.
        end_times = [float(c.get("end_time", 0) or 0) for c in s.get("conversations", [])]
        max_s = max(end_times) if end_times else 0.0
        max_s = max_s if 0 < max_s < 9e5 else None
        if vid not in seen:
            seen[vid] = (vid, vp, max_s)
        elif max_s is not None and seen[vid][2] is not None:
            seen[vid] = (vid, vp, max(seen[vid][2], max_s))
    return prior_root, list(seen.values())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=list(BENCHMARKS))
    ap.add_argument("--subset", default="all",
                    help="videomme only: short|medium|long|all (ignored for others)")
    ap.add_argument("--gpus", default=os.environ.get("COTAC_GPU_ID", "0"),
                    help="comma-separated GPU ids to spread extraction across")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--force", action="store_true", help="re-extract even if cached")
    ap.add_argument("--offset", type=int, default=0,
                    help="skip the first N videos (stable order; pairs with --limit "
                         "to resume, e.g. --offset 100 continues after a --limit 100 run)")
    ap.add_argument("--limit", type=int, default=None, help="cap #videos after offset")
    ap.add_argument("--full", action="store_true",
                    help="extract the FULL video. Default truncates decoding at each "
                         "video's last question end_time (+margin) — smaller priors, "
                         "covers everything the scan reads. Offline datasets "
                         "(videomme/egoschema/mvbench) have no end_time so are always full.")
    ap.add_argument("--push", default=None,
                    help="rsync each finished video's priors to a remote prior_maps "
                         "base as soon as it is extracted (overlaps extract+transfer, "
                         "no full local copy). e.g. user@host:/path/to/CoTAC/prior_maps . "
                         "The dataset/subset subpath is mirrored automatically. "
                         "Because priors are extracted HERE (one GPU's NVDEC), the "
                         "remote uses an identical set — avoids the A100-vs-3090 "
                         "decode-stats drift.")
    ap.add_argument("--rm_local", action="store_true",
                    help="with --push: delete each local prior dir after it is pushed "
                         "(keeps local footprint ~workers×per-video).")
    ap.add_argument("--ssh", default="ssh",
                    help="ssh transport for --push, e.g. 'ssh -p 2223' for a custom port.")
    args = ap.parse_args()

    gpus = [int(g) for g in args.gpus.split(",") if g.strip() != ""]
    if not gpus:
        gpus = [0]

    if args.dataset == "videomme":
        subsets = list(SUBSETS) if args.subset == "all" else [args.subset]
    else:
        subsets = [None]

    grand = {"ok": 0, "cached": 0, "err": 0}
    failed: list[str] = []
    for subset in subsets:
        prior_root, videos = _load_video_list(args.dataset, subset)
        os.makedirs(prior_root, exist_ok=True)
        if args.offset:
            videos = videos[args.offset:]
        if args.limit is not None:
            videos = videos[: args.limit]
        tag = f"{args.dataset}" + (f"/{subset}" if subset else "")
        if not videos:
            print(f"[{tag}] no videos with files found (data not present?) — skipping",
                  flush=True)
            continue
        jobs = [
            (vid, vp, gpus[i % len(gpus)], args.force, prior_root,
             (None if args.full else max_s))
            for i, (vid, vp, max_s) in enumerate(videos)
        ]
        print(f"[{tag}] {len(jobs)} videos -> {prior_root} "
              f"| {args.workers} workers, GPUs {gpus}", flush=True)

        rel = os.path.relpath(prior_root, PRIOR_MAPS)   # e.g. streamingbench, videomme/medium
        t0 = time.time()
        ok = cached = err = 0
        # ThreadPool: each thread blocks on one crash-isolated extraction
        # subprocess -> N genuinely-parallel NVDEC extractions, a segfault in one
        # never takes down the batch.
        with ThreadPool(args.workers) as pool:
            for n, (vid, status, dt) in enumerate(
                    pool.imap_unordered(_extract_subproc, jobs), 1):
                ok += status == "ok"
                cached += status == "cached"
                if status.startswith("ERR"):
                    err += 1
                    failed.append(f"{tag}/{vid}: {status}")
                pushed = ""
                if args.push and not status.startswith("ERR"):
                    if _push_video(vid, prior_root, rel, args.push, args.rm_local, args.ssh):
                        pushed = " [pushed" + (" +rm" if args.rm_local else "") + "]"
                print(f"[{tag}] [{n}/{len(jobs)}] {vid}: {status} ({dt:.0f}s){pushed}",
                      flush=True)
        print(f"[{tag}] done {(time.time()-t0)/60:.1f}min "
              f"ok={ok} cached={cached} err={err}", flush=True)
        grand["ok"] += ok; grand["cached"] += cached; grand["err"] += err

    print(f"\n=== TOTAL {args.dataset}: ok={grand['ok']} cached={grand['cached']} "
          f"err={grand['err']} ===", flush=True)
    if failed:
        log = os.path.join(COTAC_ROOT, "logs", "prior_extract_failed.txt")
        os.makedirs(os.path.dirname(log), exist_ok=True)
        with open(log, "a", encoding="utf-8") as f:
            for line in failed:
                f.write(line + "\n")
        print(f"{len(failed)} failures appended to {log}", flush=True)


if __name__ == "__main__":
    main()
