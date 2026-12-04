"""Benchmark data loaders → CoTAC's internal video-sample schema.

All datasets are stored self-contained under ``data/<dataset>/`` (annotation
JSON/parquet + a ``videos/`` folder or symlink). Most use the unified schema
(``{video_id, video_path, conversations:[{question, choices, answer, ...}]}``)
and are read by a plain passthrough (``load_samples``); only VideoMME keeps its
native parquet loader.

To add a new benchmark: register it in BENCHMARKS with a loader + data paths.
"""
from __future__ import annotations

import json
import os
import sys
from typing import Any

import pandas as pd

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
from cotac_paths import PRIOR_MAPS, DATASET_VIDEOS

# Self-contained data root: data/<dataset>/<file> (+ data/<dataset>/videos).
DATA_ROOT = os.path.join(_ROOT, "data")


def _data(dataset: str, fname: str) -> str:
    return os.path.join(DATA_ROOT, dataset, fname)


def _videos(dataset: str) -> str:
    # Per-dataset video root (env-overridable via config.sh; see cotac_paths).
    return DATASET_VIDEOS[dataset]


# ═══════════════════════════════════════════════════════════════════════════════
# Common schema — mirrors StreamingBench annotation format
# ═══════════════════════════════════════════════════════════════════════════════

def _make_sample(
    video_path: str,
    video_id: str,
    conversations: list[dict],
) -> dict[str, Any]:
    return {
        "video_path": video_path,
        "video_id": video_id,
        "conversations": conversations,
    }


def _make_conv(question: str, choices: list[str], answer: str,
               end_time: float = 999999.0, task: str = "") -> dict:
    return {
        "question": question,
        "choices": choices,
        "answer": answer,
        "end_time": end_time,
        "task": task,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Benchmark loaders
# ═══════════════════════════════════════════════════════════════════════════════

def load_videomme(
    data_path: str,
    video_dir: str,
    subsets: list[str] | None = None,
    **kwargs,
) -> list[dict[str, Any]]:
    """VideoMME parquet → CoTAC samples.  One video = one sample with
    multiple conversations (3 questions per video)."""
    df = pd.read_parquet(data_path)
    if subsets:
        df = df[df["duration"].isin(subsets)]

    # Opt-in allowlist: restrict to specific numeric video_ids (e.g. the longest-N
    # videos for a compression-focused A/B). Comma-separated in COTAC_VIDEO_IDS, or
    # a path to a newline/comma file. Matches results.csv's `video_id` column.
    _ids_env = os.environ.get("COTAC_VIDEO_IDS", "").strip()
    if _ids_env:
        if os.path.isfile(_ids_env):
            with open(_ids_env) as _f:
                _ids_env = _f.read()
        allow = {s.strip() for s in _ids_env.replace("\n", ",").split(",") if s.strip()}
        df = df[df["video_id"].astype(str).isin(allow)]

    videos: dict[str, dict] = {}
    for _, row in df.iterrows():
        vid = row["videoID"]
        vpath = os.path.join(video_dir, f"{vid}.mp4")
        if not os.path.isfile(vpath):
            continue
        if vid not in videos:
            videos[vid] = _make_sample(vpath, str(row["video_id"]), [])
            # VideoMME is an offline benchmark: the whole video is observed once,
            # then all questions for that video are answered from the same visual
            # context. StreamingBench samples do not set this flag.
            videos[vid]["offline_full_video"] = True
        opts = _clean_options(row["options"])
        videos[vid]["conversations"].append(_make_conv(
            question=str(row["question"]),
            choices=opts,
            answer=opts[ord(str(row["answer"])) - ord("A")],
            task=str(row.get("task_type", "")),
        ))
    return list(videos.values())


def load_samples(
    data_path: str,
    video_dir: str | None = None,
    **kwargs,
) -> list[dict[str, Any]]:
    """Load a unified-schema annotation JSON (streamingbench / egoschema /
    mvbench / ovobench).

    The stored JSON already IS CoTAC's internal schema — a list of samples, each
    ``{video_id, video_path, conversations:[{question, choices, answer, ...}]}``
    — so this is a plain passthrough. The only normalisation is resolving the
    repo-relative ``video_path`` (``data/<dataset>/videos/<rest>``) onto the
    dataset's video root: everything after ``/videos/`` is rebased onto
    ``video_dir`` (so a config.sh override redirects videos for every dataset,
    while subdirectories like mvbench's ``ssv2_video/`` are preserved). Falls
    back to a repo-absolute path when no video_dir is given.
    ``offline_full_video`` is baked into the JSON, not set here.
    """
    with open(data_path, encoding="utf-8") as f:
        data = json.load(f)
    for s in data:
        vp = s.get("video_path")
        if not vp:
            continue
        if video_dir and "/videos/" in vp:
            s["video_path"] = os.path.join(video_dir, vp.split("/videos/", 1)[1])
        elif not os.path.isabs(vp):
            s["video_path"] = os.path.join(_ROOT, vp)
    return data


# ═══════════════════════════════════════════════════════════════════════════════
# Registry
# ═══════════════════════════════════════════════════════════════════════════════

BENCHMARKS: dict[str, dict] = {
    "streamingbench": {
        "loader": load_samples,
        "data_path": _data("streamingbench", "streamingbench_realtime.json"),
        "video_dir": _videos("streamingbench"),
        "prior_root": os.path.join(PRIOR_MAPS, "streamingbench"),
        "help": "StreamingBench realtime MCQ",
    },
    "videomme": {
        "loader": load_videomme,
        "data_path": _data("videomme", "test-00000-of-00001.parquet"),
        "video_dir": _videos("videomme"),
        # Base; run_eval appends the subset → prior_maps/videomme/<subset>.
        "prior_root": os.path.join(PRIOR_MAPS, "videomme"),
        # Offline benchmark: questions carry no timestamps — the whole video is
        # scanned/pruned/encoded ONCE, then every question is answered against
        # the stored tokens (HERMES-style; no per-question encode loop).
        "offline": True,
        "help": "VideoMME — 2700 questions, 900 videos, short/medium/long",
    },
    "ovobench": {
        "loader": load_samples,
        "data_path": _data("ovobench", "ovobench_realtime_backeward.json"),
        "video_dir": _videos("ovobench"),
        "prior_root": os.path.join(PRIOR_MAPS, "ovobench"),
        "help": "OVO-Bench — realtime + backward modes",
    },
    "egoschema": {
        "loader": load_samples,
        "data_path": _data("egoschema", "egoschema.json"),
        "video_dir": _videos("egoschema"),
        "prior_root": os.path.join(PRIOR_MAPS, "egoschema"),
        # Offline: whole video observed once, then every question answered.
        "offline": True,
        "help": "EgoSchema — offline egocentric MCQ",
    },
    "mvbench": {
        "loader": load_samples,
        "data_path": _data("mvbench", "mvbench.json"),
        "video_dir": _videos("mvbench"),
        "prior_root": os.path.join(PRIOR_MAPS, "mvbench"),
        "offline": True,
        "help": "MVBench — offline multi-task video MCQ",
    },
}


# ═══════════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════════

def _clean_options(options) -> list[str]:
    """Strip 'A. ' prefix from option texts."""
    out = []
    for o in options:
        o = str(o)
        if len(o) > 2 and o[1] == ".":
            o = o[3:].strip()
        out.append(o)
    return out


def build_dynamic_pseudo_query(last_q: str, last_a: str) -> str:
    """Single mixed compression query conditioned on the previous Q&A round."""
    ctx = f"Question: {last_q} Answer: {last_a}"
    return (
        f"Context: {ctx}. Find recent details related to this context, "
        f"describing the current scene, specific objects, fine-grained actions, "
        f"and spatial relationships. Also summarize the overall video narrative, "
        f"identifying main characters, key events, timeline changes, and the theme."
    )
