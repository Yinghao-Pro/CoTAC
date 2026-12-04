"""Central, portable path resolution for CoTAC.

No hardcoded absolute paths: the repo root is derived from this file's location
(or COTAC_ROOT). LLaVA-NeXT (the `llava` model code) and all datasets are bundled
INSIDE the repo (``LLaVA-NeXT/`` and ``data/<dataset>/`` respectively), so the
repo is self-contained. The ONLY external dependency is the model weights
(``models/``, too large to vendor), which default to a sibling dir but are
overridable via ``COTAC_MODELS_DIR`` (or per-run ``--model``).

Usage from any module (after putting ROOT on sys.path):
    from cotac_paths import ROOT, LLAVA_ROOT, MODELS_DIR, DATA_ROOT, PRIOR_MAPS
"""
import os

# Repo root: env override, else the directory containing this file.
ROOT = os.environ.get("COTAC_ROOT") or os.path.dirname(os.path.abspath(__file__))
# Parent of the repo (e.g. parent workspace dir) — only the model weights live here.
_SIB = os.path.dirname(ROOT)

# LLaVA-NeXT (the `llava` model code) lives INSIDE the repo; env-overridable.
LLAVA_ROOT = os.environ.get("LLAVA_ROOT") or os.path.join(ROOT, "LLaVA-NeXT")
# Model weights: the one external dependency (too large to vendor). Sibling
# default, overridable via COTAC_MODELS_DIR (set in config.sh).
MODELS_DIR = os.environ.get("COTAC_MODELS_DIR") or os.path.join(_SIB, "models")

# Self-contained, in-repo data/prior locations.
DATA_ROOT = os.path.join(ROOT, "data")
PRIOR_MAPS = os.path.join(ROOT, "prior_maps")

# Model weight paths. Each honours a full-path env override (set by config.sh),
# else falls back to MODELS_DIR/<standard folder name>.
LLAVA_MODEL = os.environ.get("COTAC_LLAVA_MODEL") or os.path.join(
    MODELS_DIR, "llava-onevision-qwen2-7b-ov")
QWEN3_MODEL = os.environ.get("COTAC_QWEN3_MODEL") or os.path.join(
    MODELS_DIR, "Qwen3-VL-8B-Instruct")
DEFAULT_MODEL = LLAVA_MODEL

# Per-dataset video roots: in-repo data/<ds>/videos by default (symlink or real),
# overridable per dataset via env (set by config.sh) for machines that keep the
# large video files elsewhere.
DATASET_VIDEOS = {
    "streamingbench": os.environ.get("COTAC_STREAMINGBENCH_VIDEOS") or os.path.join(DATA_ROOT, "streamingbench", "videos"),
    "videomme": os.environ.get("COTAC_VIDEOMME_VIDEOS") or os.path.join(DATA_ROOT, "videomme", "videos"),
    "ovobench": os.environ.get("COTAC_OVOBENCH_VIDEOS") or os.path.join(DATA_ROOT, "ovobench", "videos"),
    "egoschema": os.environ.get("COTAC_EGOSCHEMA_VIDEOS") or os.path.join(DATA_ROOT, "egoschema", "videos"),
    "mvbench": os.environ.get("COTAC_MVBENCH_VIDEOS") or os.path.join(DATA_ROOT, "mvbench", "videos"),
}
VIDEOMME_VIDEOS = DATASET_VIDEOS["videomme"]
VIDEOMME_PARQUET = os.path.join(DATA_ROOT, "videomme", "test-00000-of-00001.parquet")
STREAMINGBENCH_JSON = os.path.join(
    DATA_ROOT, "streamingbench", "streamingbench_realtime.json")


def cotac_root_on_syspath() -> str:
    """Return ROOT and ensure it's importable (for standalone scripts)."""
    import sys
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    return ROOT
