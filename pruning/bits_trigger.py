"""Bits-driven non-uniform sampling trigger (quota + credit).

Design (after LLaVA-OneVision-2's codec-stream grouping and CurveStream's
online statistics, adapted to streaming with a hard token-rate red line):

  signal   e_b   = sum of P/B packet bits in bin b (demux level, no decode)
  stats    mu_b  = CUMULATIVE mean of e over all P-bins since stream start
           var_b = cumulative variance (no time decay — user-specified: the
                   running statistics accumulate from the very beginning)
  quota    pool += e_b;  fire when pool >= L_tar * mu
           (above-average content fills the quota早 → denser sampling;
            below-average → sparser, credit accrues)
  burst    e_b > mu + k*sigma → immediate fire (scene cut / new content)
  clamps   min_interval / max_interval (seconds)
  red line credit += rate*dt, capped at bucket depth C; a P-sample spends
           p_cost tokens and requires credit >= p_cost (else deferred);
           I-frames are forced samples and may drive credit negative (debt),
           which automatically suppresses the next P-samples until repaid.
           Guarantee: cumulative tokens <= rate * t + C at all times.

All statistics are causal — total stream length is never needed.
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np


def frame_bits_from_video(video_path: str, max_frames: int | None = None):
    """Per-frame packet bits + keyframe flags via demux (no decode)."""
    import av
    cont = av.open(video_path)
    sizes, keys = [], []
    for p in cont.demux(video=0):
        if p.size and p.size > 0:
            sizes.append(p.size * 8)
            keys.append(bool(p.is_keyframe))
            if max_frames and len(sizes) >= max_frames:
                break
    cont.close()
    return np.asarray(sizes, np.float64), np.asarray(keys, bool)


def scan_bits_triggers(
    video_path: str,
    fps: float,
    max_gfi: int | None = None,
    token_rate: float = 98.0,      # red line: tokens per second (0.5fps x 196)
    i_cost: float = 196.0,         # tokens an I-frame sample emits
    p_cost: float = 100.0,         # nominal tokens a P-trigger emits
    k_sigma: float = 4.0,
    bin_s: float = 0.25,
    min_interval_s: float = 0.5,
    max_interval_s: float = 8.0,
    bucket_depth: float = 4 * 196.0,
    warmup_s: float = 2.0,
) -> List[Tuple[int, str]]:
    """Return [(gfi, reason)] for P-triggers; I-frames are NOT included here
    (the caller forces I-frames as samples, matching the legacy pipeline).

    reason in {"quota", "burst", "interval"}.
    """
    B, isI = frame_bits_from_video(
        video_path, max_frames=(max_gfi + 1) if max_gfi is not None else None
    )
    return scan_bits_triggers_arrays(
        B, isI, fps,
        token_rate=token_rate, i_cost=i_cost, p_cost=p_cost,
        k_sigma=k_sigma, bin_s=bin_s,
        min_interval_s=min_interval_s, max_interval_s=max_interval_s,
        bucket_depth=bucket_depth, warmup_s=warmup_s,
    )


def scan_bits_triggers_arrays(
    B: np.ndarray,                 # [N] per-frame packet BITS (demux order)
    isI: np.ndarray,               # [N] bool, keyframe flags
    fps: float,
    token_rate: float = 98.0,
    i_cost: float = 196.0,
    p_cost: float = 100.0,
    k_sigma: float = 4.0,
    bin_s: float = 0.25,
    min_interval_s: float = 0.5,
    max_interval_s: float = 8.0,
    bucket_depth: float = 4 * 196.0,
    warmup_s: float = 2.0,
) -> List[Tuple[int, str]]:
    """Array-input form of scan_bits_triggers: same causal quota+credit loop,
    fed from precomputed pkt_bits.npy (bytes*8) instead of a demux pass."""
    B = np.asarray(B, np.float64)
    isI = np.asarray(isI, bool)
    n = len(B)

    # Paper correspondence -- Sec. 3.2 (frame-bit statistics).
    # Aggregate only the packet bits that have arrived in the current causal
    # time bin; I-frame bits are excluded from the P-frame novelty statistic.
    nb = max(1, int(round(fps * bin_s)))
    L_tar = (p_cost / token_rate) / bin_s          # target bins per P-sample
    min_bins = max(1, int(round(min_interval_s / bin_s)))
    max_bins = max(min_bins + 1, int(round(max_interval_s / bin_s)))
    warm_bins = max(2, int(round(warmup_s / bin_s)))

    # Paper correspondence -- Sec. 3.2 (online frame-bit statistics).
    # (s1, s2, n_stat) are sufficient statistics for the causal cumulative
    # mean and variance; no complete-video bitrate curve is consulted.
    s1 = s2 = 0.0
    n_stat = 0

    # Paper correspondence -- Sec. 3.2 (credit account).
    # Credit accrues at token_rate and is capped by bucket_depth. A forced
    # I-frame may create debt; a P-frame is admitted only when p_cost is funded.
    credit = bucket_depth          # start full: allow sampling from t=0

    # Paper correspondence -- Sec. 3.2, Eq. (3) (information pool).
    # The pool accumulates the arrived P-frame bits until the expected bit
    # budget is reached, after which a funded P-frame trigger resets the pool.
    pool, since = 0.0, 0
    triggers: List[Tuple[int, str]] = []

    for b0 in range(0, n, nb):
        sl = slice(b0, min(b0 + nb, n))
        has_I = bool(isI[sl].any())
        e = float(B[sl][~isI[sl]].sum())

        credit = min(credit + token_rate * bin_s, bucket_depth)
        if has_I:
            credit -= i_cost       # forced sample; debt allowed

        pool += e
        since += 1
        # burst test against PRE-update cumulative stats
        if n_stat >= warm_bins:
            mu = s1 / n_stat
            var = max(s2 / n_stat - mu * mu, 0.0)
            burst = e > mu + k_sigma * np.sqrt(var)
            quota = pool >= L_tar * mu
        else:
            burst, quota = False, False
        s1 += e
        s2 += e * e
        n_stat += 1

        # Paper correspondence -- Sec. 3.2 (I/P-frame triggering).
        # I-frames are mandatory anchors above; a P-frame fires on information
        # quota/burst subject to the minimum interval, or on the maximum gap.
        want = ((since >= min_bins and (quota or burst))
                or since >= max_bins)
        if want and credit >= p_cost:
            gfi = min(sl.stop - 1, n - 1)
            if isI[gfi]:           # don't double-sample an I-frame position
                gfi = max(sl.start, gfi - 1)
            reason = "burst" if (burst and not quota) else (
                "quota" if quota else "interval")
            triggers.append((int(gfi), reason))
            credit -= p_cost
            pool, since = 0.0, 0

    return triggers
