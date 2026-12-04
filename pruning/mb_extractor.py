#!/usr/bin/env python3
"""MB-level codec prior extraction (cotac_v5_mb) via NVDEC decode stats.

Per video under {prior_root}/{video_id}/:
  frame_types.npy  uint8   [N]              0=I, 1=P/B  (ffprobe packet flags)
  mb_mv.npy        float16 [N, gh, gw, 2]   per-MB (mv_x, mv_y) in PIXELS
                                            (NVDEC mv0 is quarter-pel -> /4;
                                             I-frames zero)
  mb_qp.npy        uint8   [N, gh, gw]      per-MB QP_luma — the codec's own
                                            spatial information-density map
                                            (AQ raises QP on texture; rank
                                            top-30% replaces the pixel-texture
                                            gate, no pixel decode needed)
  pkt_bits.npy     int64   [N]              demux packet sizes in BYTES
                                            (drives the quota+credit trigger,
                                             no demux pass at eval time)
  metadata.json    extractor=cotac_v5_mb, grid dims, fps, counts

gh x gw is the native macroblock grid (16px cells), e.g. 45x80 for 720p.

Usage:
  python pruning/mb_extractor.py short --workers 8        # VideoMME subset
  python pruning/mb_extractor.py --videos a.mp4 b.mp4 --out prior_maps
"""
import argparse
import json
import os
import subprocess
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, os.environ.get(
    "COTAC_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from cotac_paths import PRIOR_MAPS, VIDEOMME_VIDEOS, VIDEOMME_PARQUET

PRIOR_ROOT = PRIOR_MAPS
VIDEO_DIR = VIDEOMME_VIDEOS
PARQUET = VIDEOMME_PARQUET
N_GPUS = 4


def _probe(video_path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=r_frame_rate,width,height",
         "-of", "json", video_path],
        capture_output=True, text=True, check=True)
    s = json.loads(out.stdout)["streams"][0]
    num, den = map(int, s["r_frame_rate"].split("/"))
    return s["width"], s["height"], (num / den if den else 30.0)


def _packets(video_path):
    """Demux-order packet (size, is_keyframe) — one per frame for h264."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "packet=size,flags", "-of", "csv=p=0", video_path],
        capture_output=True, text=True, check=True)
    sizes, keys = [], []
    for line in out.stdout.splitlines():
        parts = line.strip().rstrip(",").split(",")
        if len(parts) < 2 or not parts[0].isdigit():
            continue
        sizes.append(int(parts[0]))
        keys.append(parts[1].startswith("K"))
    return sizes, keys


def extract_one(args):
    vid, video_path, gpu_id, force = args[:4]
    out_root = args[4] if len(args) > 4 else PRIOR_ROOT
    # Optional: stop decoding once we pass this wall-clock second (the video's
    # last question end_time). Long StreamingBench videos are only probed up to
    # ~85-97% of their length, so decoding the tail is wasted work. None = full.
    max_seconds = args[5] if len(args) > 5 else None
    t0 = time.time()
    try:
        import numpy as np
        import torch
        import PyNvVideoCodec as nvc

        out_dir = os.path.join(out_root, vid)
        meta_path = os.path.join(out_dir, "metadata.json")
        need = ["frame_types.npy", "mb_mv.npy", "mb_cu.npy", "pkt_bits.npy"]
        if not force and os.path.exists(meta_path):
            try:
                m = json.load(open(meta_path))
                if (m.get("extractor") == "cotac_v5_mb"
                        and all(os.path.exists(os.path.join(out_dir, f)) for f in need)):
                    cached_frames = int(m.get("total_frames", 0))
                    cached_fps = float(m.get("native_fps", 0.0) or 0.0)
                    full_frames = m.get("full_video_frames")
                    was_capped = (
                        m.get("capped_seconds") is not None
                        or (full_frames is not None and cached_frames < int(full_frames))
                    )
                    if max_seconds is None or max_seconds <= 0:
                        if not was_capped:
                            return vid, "cached", 0.0
                    else:
                        need_frames = int(max_seconds * cached_fps) + 1 if cached_fps > 0 else 0
                        if (not was_capped) or (cached_frames >= need_frames):
                            return vid, "cached", 0.0
            except Exception:
                pass
        os.makedirs(out_dir, exist_ok=True)

        W, H, fps = _probe(video_path)
        gh, gw = (H + 15) // 16, (W + 15) // 16
        sizes, keys = _packets(video_path)

        # Frame cap: cover the last question's end_time plus a margin so the
        # streaming encode (scan_triggers / encode_up_to) never runs past the
        # extracted priors. ~1s (fps frames) margin handles GOP/rounding slack.
        max_frame = None
        if max_seconds is not None and max_seconds > 0:
            max_frame = int(max_seconds * fps + fps) + 16
        N = len(sizes) if max_frame is None else min(len(sizes), max_frame)

        # frame_types + bits come straight from the demux (no decode needed).
        ft = np.fromiter(
            (0 if (i < len(keys) and keys[i]) else 1 for i in range(N)), np.uint8, N)
        if N and int((ft == 0).sum()) == 0:
            ft[0] = 0
        bits = np.asarray(sizes[:N], np.int64)

        # SPARSE extraction (COTAC_SPARSE_EXTRACT=1 + bits trigger): the felz/MV
        # path only reads mb_mv/mb_cu at the bits-trigger P-frames, so parse the
        # per-MB decode stats ONLY at those P-frames (+ I-frames). The causal
        # trigger over [0,N] is a superset of any streaming n_eff (prefix-stable),
        # so it covers every frame the scan will ever read. Non-parsed frames stay
        # zero — never read (the tracker's has<30 guard skips them); byte-identical
        # to dense when COTAC_FELZ_ACC is off (the only mode that uses inter-trigger
        # flow). NVDEC still decodes every frame (P-ref chain), but the CPU stats
        # parse — the actual bottleneck — runs ~Ntrig times instead of ~Nframes.
        need = None
        if (os.environ.get("COTAC_SPARSE_EXTRACT", "0") == "1"
                and os.environ.get("COTAC_TRIGGER_MODE", "intra") == "bits"
                and os.environ.get("COTAC_FELZ_ACC", "0") != "1"):
            try:
                from pruning.bits_trigger import scan_bits_triggers_arrays
                p_cost = float(os.environ.get("COTAC_TRIGGER_P_COST", "0") or "0")
                if p_cost <= 0:
                    p_cost = float(os.environ.get("COTAC_N_P", "100"))
                trig = scan_bits_triggers_arrays(
                    bits.astype(np.float64) * 8.0, ft == 0, fps,
                    token_rate=float(os.environ.get("COTAC_TOKEN_RATE", "98.0")),
                    i_cost=float(os.environ.get("COTAC_N_I", "196")), p_cost=p_cost,
                    k_sigma=float(os.environ.get("COTAC_TRIGGER_K", "4.0")),
                    min_interval_s=float(os.environ.get("COTAC_TRIGGER_MIN_S", "0.5")),
                    max_interval_s=float(os.environ.get("COTAC_TRIGGER_MAX_S", "8.0")))
                need = {int(t[0]) for t in trig} | {int(i) for i in np.where(ft == 0)[0]}
            except Exception:
                need = None   # any failure -> safe dense fallback

        dec = nvc.SimpleDecoder(video_path, gpu_id=gpu_id,
                                use_device_memory=True, enableDecodeStats=True)
        mv_all = np.zeros((N, gh, gw, 2), np.float16)
        cu_all = np.zeros((N, gh, gw), np.uint8)
        ndec = 0
        for i, fr in enumerate(dec):
            if i >= N:
                break
            ndec = i + 1
            _ = torch.from_dlpack(fr)   # consume surface (keep on every frame)
            if need is not None and i not in need:
                continue                # skip the per-MB CPU stats parse
            st = (fr.ParseDecodeStats()
                  if getattr(fr, "decode_stats_size", 1) > 0 else None)
            # cu_type per MB: 0=intra, 1=inter (may be coded-zero=static), 2=skip.
            # Coverage = cu != 0 (NOT |mv|>0, which mislabels coded-zero blocks).
            if st and st.get("cu_type") is not None:
                c = np.asarray(st["cu_type"], np.int64)
                if c.size == gh * gw:
                    cu_all[i] = np.clip(c.reshape(gh, gw), 0, 255).astype(np.uint8)
            is_i = keys[i] if i < len(keys) else False
            if (not is_i) and st:
                mx, my = st.get("mv0_x"), st.get("mv0_y")
                if mx is not None and my is not None:
                    ax = np.asarray(mx, np.float32)
                    ay = np.asarray(my, np.float32)
                    if ax.size == gh * gw:
                        # quarter-pel -> pixels (calibrated vs PyAV, r=0.963)
                        mv_all[i] = (np.stack(
                            [ax.reshape(gh, gw), ay.reshape(gh, gw)], -1)
                            / 4.0).astype(np.float16)

        if ndec < N:   # decoder stopped early -> trim
            N = ndec
            ft, bits, mv_all, cu_all = ft[:N], bits[:N], mv_all[:N], cu_all[:N]

        np.save(os.path.join(out_dir, "frame_types.npy"), ft)
        np.save(os.path.join(out_dir, "mb_mv.npy"), mv_all)
        np.save(os.path.join(out_dir, "mb_cu.npy"), cu_all)
        np.save(os.path.join(out_dir, "pkt_bits.npy"), bits)
        json.dump({
            "video_id": vid, "native_fps": fps, "total_frames": N,
            "full_video_frames": int(len(sizes)),
            "capped_seconds": float(max_seconds) if (max_seconds is not None and max_seconds > 0) else None,
            "orig_height": H, "orig_width": W,
            "mb_height": gh, "mb_width": gw,
            "i_frame_count": int((ft == 0).sum()),
            "p_frame_count": int((ft == 1).sum()),
            "extractor": "cotac_v5_mb",
        }, open(meta_path, "w"), indent=2)
        return vid, "ok", time.time() - t0
    except Exception as e:
        return vid, f"ERR {type(e).__name__}: {e}", time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("subset", nargs="?", default="short",
                    choices=["short", "medium", "long"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    import pandas as pd
    df = pd.read_parquet(PARQUET)
    vids = sorted(df[df["duration"] == args.subset]["videoID"].unique())
    # Organized layout: prior_maps/videomme/<subset>/<video_id> (matches the
    # eval's prior_root resolution; on-the-fly extraction writes here too).
    out_root = os.path.join(PRIOR_ROOT, "videomme", args.subset)
    os.makedirs(out_root, exist_ok=True)
    jobs = []
    for i, v in enumerate(vids):
        p = os.path.join(VIDEO_DIR, f"{v}.mp4")
        if os.path.isfile(p):
            jobs.append((v, p, i % N_GPUS, args.force, out_root))
    print(f"{args.subset}: {len(jobs)} videos -> {out_root}, {args.workers} workers, "
          f"{N_GPUS} GPUs", flush=True)

    t0 = time.time()
    ok = cached = err = 0
    with Pool(args.workers) as pool:
        for i, (vid, st, dt) in enumerate(pool.imap_unordered(extract_one, jobs), 1):
            ok += st == "ok"; cached += st == "cached"
            if st.startswith("ERR"):
                err += 1
            print(f"[{i}/{len(jobs)}] {vid}: {st} ({dt:.0f}s)", flush=True)
    print(f"done {(time.time()-t0)/60:.1f}min ok={ok} cached={cached} err={err}",
          flush=True)


if __name__ == "__main__":
    main()
