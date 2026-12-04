#!/usr/bin/env python3
"""Extract priors for a single video (subprocess entry point)."""
from __future__ import annotations

import argparse
import os
import sys

COTAC_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if COTAC_ROOT not in sys.path:
    sys.path.insert(0, COTAC_ROOT)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract priors for one video")
    parser.add_argument("--video_path", required=True)
    parser.add_argument("--prior_root", required=True)
    parser.add_argument("--video_id", default=None)
    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--no_cutype", action="store_true")
    parser.add_argument("--max_seconds", type=float, default=None)
    args = parser.parse_args()

    from eval.prior_utils import ensure_video_priors, video_id_from_path

    vid = args.video_id or video_id_from_path(args.video_path)
    ensure_video_priors(
        args.video_path,
        args.prior_root,
        video_id=vid,
        gpu_id=args.gpu_id,
        extract_cutype=not args.no_cutype,
        max_seconds=args.max_seconds,
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[prior_worker] {exc}", file=sys.stderr, flush=True)
        raise SystemExit(1) from exc
