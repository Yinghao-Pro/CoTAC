"""Ensure CoTAC codec priors exist for a video (StreamingBench / custom eval)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from typing import Literal

import numpy as np

from pruning.prior_extractor import CoTACPriorExtractor


CUTYPE_FNAME = "per_frame_cutype_patch.npy"
CORE_PRIOR_FILES = ("frame_types.npy", "per_frame_qp.npy", "per_frame_mv.npy")


def video_id_from_path(video_path: str) -> str:
    return os.path.splitext(os.path.basename(video_path))[0]


def _mb_shape(video_path: str) -> tuple[int, int]:
    probe = subprocess.run(
        ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_streams", video_path],
        capture_output=True,
        text=True,
        check=True,
    )
    vs = next(
        s for s in json.loads(probe.stdout)["streams"] if s["codec_type"] == "video"
    )
    h, w = int(vs["height"]), int(vs["width"])
    return (h + 15) // 16, (w + 15) // 16


def _bilinear_resize_27(arr_f32: np.ndarray, mb_h: int, mb_w: int) -> np.ndarray:
    out_h, out_w = 27, 27
    r = (np.arange(out_h) + 0.5) * mb_h / out_h - 0.5
    c = (np.arange(out_w) + 0.5) * mb_w / out_w - 0.5
    r = np.clip(r, 0.0, mb_h - 1.0)
    c = np.clip(c, 0.0, mb_w - 1.0)
    r0 = np.floor(r).astype(np.int32)
    r1 = np.minimum(r0 + 1, mb_h - 1)
    c0 = np.floor(c).astype(np.int32)
    c1 = np.minimum(c0 + 1, mb_w - 1)
    wr = (r - r0).astype(np.float32)
    wc = (c - c0).astype(np.float32)
    return (
        np.outer(1 - wr, 1 - wc) * arr_f32[np.ix_(r0, c0)]
        + np.outer(1 - wr, wc) * arr_f32[np.ix_(r0, c1)]
        + np.outer(wr, 1 - wc) * arr_f32[np.ix_(r1, c0)]
        + np.outer(wr, wc) * arr_f32[np.ix_(r1, c1)]
    )


def has_complete_priors(
    video_path: str,
    prior_root: str,
    *,
    video_id: str | None = None,
    require_cutype: bool = True,
) -> bool:
    """True when cotac_v4 core priors exist (+ cutype if required)."""
    vid = video_id or video_id_from_path(video_path)
    prior_dir = os.path.join(prior_root, vid)
    meta_path = os.path.join(prior_dir, "metadata.json")
    if not os.path.isfile(meta_path):
        return False
    try:
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
    except (json.JSONDecodeError, OSError):
        return False
    # Accept both the legacy v4 (27×27 per_frame_*) and the current v5 MB
    # (mb_mv/pkt_bits) prior layouts. The streaming/quadrant scan reads the v5
    # files directly; checking only for v4 here wrongly reports complete v5
    # priors as "incomplete" (the false "extraction failed" for streamingbench).
    extractor = meta.get("extractor")
    if extractor == "cotac_v5_mb":
        core = ("frame_types.npy", "mb_mv.npy", "pkt_bits.npy")
    elif extractor == "cotac_v4":
        core = CORE_PRIOR_FILES
    else:
        return False
    if not all(os.path.isfile(os.path.join(prior_dir, f)) for f in core):
        return False
    # cutype is a v4-era per-frame enhancement; only gate on it for v4.
    if (require_cutype and extractor == "cotac_v4"
            and not os.path.isfile(os.path.join(prior_dir, CUTYPE_FNAME))):
        return False
    return True


def filter_anno_by_complete_priors(
    anno: list,
    prior_root: str,
    *,
    require_cutype: bool = True,
) -> tuple[list, list[str]]:
    """Return (ready_samples, skipped_video_ids)."""
    ready: list = []
    skipped: list[str] = []
    for sample in anno:
        vp = sample.get("video_path", "")
        vid = video_id_from_path(vp) if vp else str(sample.get("video_id", "?"))
        if vp and has_complete_priors(vp, prior_root, require_cutype=require_cutype):
            ready.append(sample)
        else:
            skipped.append(vid)
    return ready, skipped


def load_video_metadata(video_path: str, prior_root: str, video_id: str | None = None) -> dict:
    """Load metadata.json for a video with existing priors (no extraction)."""
    vid = video_id or video_id_from_path(video_path)
    meta_path = os.path.join(prior_root, vid, "metadata.json")
    with open(meta_path, encoding="utf-8") as f:
        return json.load(f)


def extract_cutype_patch(video_path: str, prior_dir: str, gpu_id: int = 0) -> None:
    """Extract per_frame_cutype_patch.npy into an existing prior directory."""
    out_path = os.path.join(prior_dir, CUTYPE_FNAME)
    if os.path.exists(out_path):
        return

    import PyNvVideoCodec as nvc

    mb_h, mb_w = _mb_shape(video_path)
    dec = nvc.SimpleDecoder(
        video_path,
        gpu_id=gpu_id,
        use_device_memory=True,
        enableDecodeStats=True,
    )
    blank = np.zeros((27, 27, 3), dtype=np.float16)
    frames: list[np.ndarray] = []

    for frame in dec:
        p = frame.ParseDecodeStats()
        if not p:
            frames.append(blank)
            continue
        cu = np.asarray(p.get("cu_type", []), dtype=np.int32)
        if cu.size != mb_h * mb_w:
            frames.append(blank)
            continue

        cu_map = cu.reshape(mb_h, mb_w)
        patch = np.stack(
            [
                _bilinear_resize_27((cu_map == 0).astype(np.float32), mb_h, mb_w),
                _bilinear_resize_27((cu_map == 1).astype(np.float32), mb_h, mb_w),
                _bilinear_resize_27((cu_map == 2).astype(np.float32), mb_h, mb_w),
            ],
            axis=-1,
        ).astype(np.float16)
        frames.append(patch)

    np.save(out_path, np.stack(frames, axis=0))
    print(f"[prior_utils] wrote {out_path} ({len(frames)} frames)")


def ensure_video_priors(
    video_path: str,
    prior_root: str,
    video_id: str | None = None,
    gpu_id: int = 0,
    extract_cutype: bool = True,
    max_seconds: float | None = None,
) -> dict:
    """
    Ensure codec priors exist under prior_root/video_id; extract if missing.

    Default = cotac_v5_mb MB-level priors (frame_types / mb_mv / mb_qp /
    pkt_bits) for the pruning-v2 path (test-time extraction, ~3s/video on
    NVDEC). Set COTAC_PRIOR_VERSION=v4 for the legacy 27x27 qp/mv (+cutype)
    set used by the intra-trigger/KV path.

    Returns metadata.json contents.
    """
    if not os.path.isfile(video_path):
        raise FileNotFoundError(video_path)

    vid = video_id or video_id_from_path(video_path)
    os.makedirs(prior_root, exist_ok=True)
    prior_dir = os.path.join(prior_root, vid)

    if os.environ.get("COTAC_PRIOR_VERSION", "v5") == "v4":
        extractor = CoTACPriorExtractor(gpu_id=gpu_id)
        metadata = extractor.extract_video(
            video_path=video_path,
            video_id=vid,
            output_root=prior_root,
            force=False,
        )
        if extract_cutype and not os.path.exists(os.path.join(prior_dir, CUTYPE_FNAME)):
            extract_cutype_patch(video_path, prior_dir, gpu_id=gpu_id)
        return metadata

    from pruning.mb_extractor import extract_one
    _, status, _ = extract_one((vid, video_path, gpu_id, False, prior_root, max_seconds))
    if status.startswith("ERR"):
        raise RuntimeError(f"MB prior extraction failed for {vid}: {status}")
    with open(os.path.join(prior_dir, "metadata.json"), encoding="utf-8") as f:
        return json.load(f)


def extract_priors_subprocess(
    video_path: str,
    prior_root: str,
    video_id: str | None = None,
    gpu_id: int = 0,
    extract_cutype: bool = True,  # accepted for signature parity; v5_mb ignores it
    max_seconds: float | None = None,
) -> dict:
    """Extract v5_mb priors in a FRESH subprocess (true parallel, GIL-free,
    crash-isolated). For the prefetch pool: K threads each block on one of these
    -> K genuinely-parallel NVDEC extractions across spare cores, WITHOUT the
    spawn-ProcessPool futex deadlock (a bare fork+exec, no shared mp machinery).
    Idempotent: extract_one short-circuits when priors already exist.
    Same signature as ensure_video_priors so the pool can call either."""
    vid = video_id or video_id_from_path(video_path)
    worker = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "pruning", "prior_worker.py")
    cmd = [
        sys.executable, "-u", worker,
        "--video_path", video_path, "--prior_root", prior_root,
        f"--video_id={vid}", "--gpu_id", str(gpu_id), "--no_cutype",
    ]
    if max_seconds is not None and max_seconds > 0:
        cmd += ["--max_seconds", str(max_seconds)]
    rc = subprocess.run(cmd, check=False).returncode
    meta_path = os.path.join(prior_root, vid, "metadata.json")
    if rc != 0 or not os.path.isfile(meta_path):
        raise RuntimeError(f"subprocess prior extraction failed for {vid} (rc={rc})")
    with open(meta_path, encoding="utf-8") as f:
        return json.load(f)


# ── Safe batch extraction (isolate PyNvVideoCodec segfaults) ─────────────────

ExtractStatus = Literal["ok", "skip_list", "unreadable", "crash", "error"]

DEFAULT_SKIP_LOG = os.environ.get(
    "COTAC_PRIOR_SKIP_LOG",
    os.path.join(
        os.environ.get("COTAC_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "logs",
        "prior_skip.txt",
    ),
)

# Negative exit codes from multiprocessing.Process (signal N → -N).
_CRASH_SIGNALS = frozenset({6, 9, 11, 15})  # SIGABRT, SIGKILL, SIGSEGV, SIGTERM


def default_skip_log_path() -> str:
    return DEFAULT_SKIP_LOG


def is_video_probeable(video_path: str) -> bool:
    """Return False when ffprobe cannot read video streams."""
    if not os.path.isfile(video_path):
        return False
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type", "-of", "json", video_path],
        capture_output=True,
        text=True,
    )
    if probe.returncode != 0:
        return False
    try:
        streams = json.loads(probe.stdout)["streams"]
        return bool(streams)
    except (KeyError, json.JSONDecodeError, TypeError):
        return False


def load_skip_set(skip_log: str | None = None) -> dict[str, str]:
    """Load video_id → reason from skip log."""
    path = skip_log or default_skip_log_path()
    out: dict[str, str] = {}
    if not os.path.isfile(path):
        return out
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t", 1)
            vid = parts[0]
            reason = parts[1] if len(parts) > 1 else "skipped"
            out[vid] = reason
    return out


def append_skip_record(
    video_id: str,
    reason: str,
    skip_log: str | None = None,
) -> None:
    path = skip_log or default_skip_log_path()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(f"{video_id}\t{reason}\n")
    print(f"[prior_utils] SKIP {video_id}: {reason} → {path}", flush=True)


def _run_extract_subprocess(
    video_path: str,
    prior_root: str,
    gpu_id: int,
    extract_cutype: bool,
    video_id: str,
) -> int | None:
    """Run single-video extraction in a fresh Python process. Returns exit code."""
    cmd = [
        sys.executable,
        "-u",
        os.path.join(os.path.dirname(os.path.dirname(__file__)), "pruning", "prior_worker.py"),
        "--video_path",
        video_path,
        "--prior_root",
        prior_root,
        f"--video_id={video_id}",
        "--gpu_id",
        str(gpu_id),
    ]
    if not extract_cutype:
        cmd.append("--no_cutype")
    proc = subprocess.run(cmd, check=False)
    return proc.returncode


def _is_crash_exit(exitcode: int | None) -> bool:
    if exitcode is None:
        return False
    if exitcode < 0:
        return (-exitcode) in _CRASH_SIGNALS
    # Some wrappers surface SIGSEGV as 128 + signum.
    if exitcode >= 128:
        return (exitcode - 128) in _CRASH_SIGNALS
    return exitcode in {139, 134}  # common segfault / abort codes


def safe_ensure_video_priors(
    video_path: str,
    prior_root: str,
    *,
    video_id: str | None = None,
    gpu_id: int = 0,
    extract_cutype: bool = True,
    skip_log: str | None = None,
    skip_set: dict[str, str] | None = None,
) -> ExtractStatus:
    """
    Like ensure_video_priors, but decode runs in a child process.

    Segfaults / aborts in PyNvVideoCodec are logged and skipped without killing
    the parent batch job.
    """
    vid = video_id or video_id_from_path(video_path)
    log_path = skip_log or default_skip_log_path()
    known = skip_set if skip_set is not None else load_skip_set(log_path)

    if vid in known:
        return "skip_list"

    if not is_video_probeable(video_path):
        append_skip_record(vid, "unreadable", log_path)
        return "unreadable"

    if has_complete_priors(
        video_path, prior_root, video_id=vid, require_cutype=extract_cutype
    ):
        return "ok"

    exitcode = _run_extract_subprocess(
        video_path, prior_root, gpu_id, extract_cutype, vid
    )

    if exitcode == 0:
        if has_complete_priors(
            video_path, prior_root, video_id=vid, require_cutype=extract_cutype
        ):
            return "ok"
        append_skip_record(vid, f"incomplete:exit0", log_path)
        return "error"

    if _is_crash_exit(exitcode):
        append_skip_record(vid, f"segfault:{exitcode}", log_path)
        return "crash"

    append_skip_record(vid, f"error:exit{exitcode}", log_path)
    return "error"
