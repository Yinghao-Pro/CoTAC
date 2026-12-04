"""Per-frame quadrant decomposition at the 27x27 SigLIP patch grid.

texture (bits surrogate) x residual motion -> three token classes:
  RED   (dynamic): textured cells moving AGAINST the background affine model
                   — coherent blobs only
  BLUE  (details): textured cells not moving (object appearance, OCR, contours)
  BG    (rest)   : flat background — dropped or DPC-merged to a handful

Notes carried over from the visualization experiments (quadrant_annotate.py):
  - GME is fitted on textured cells minus the previous frame's red area
    (flat cells carry skip/zero MVs that fake a static camera). Here samples
    are seconds apart, so the previous-claim bootstrap is dropped; IRLS alone
    rejects the subject as outliers at this granularity.
  - All thresholds are ratios/ranks except a pixel-unit noise floor.
  - The -QP proxy is INVERTED under x264 AQ; texture energy is the validated
    surrogate (Spearman +0.46 vs real per-MB bits).
"""
from __future__ import annotations

import os
import numpy as np
import scipy.ndimage as ndi


def _pool_3class_to_red_blue(cls: np.ndarray):
    """cls [14,14,3] = per-cell MB counts of (red, blue, bg) → (red14, blue14) bool.

    Default = 3-class argmax (winner-take-all). When COTAC_DYN_COVER_FRAC=T>0,
    DYNAMIC gets coverage priority: a cell is red if red MBs ≥ T·(cell MB total),
    so a minority/contour of motion is not out-voted by static/background; blue is
    then majority among the remaining (blue vs bg). Raises the dynamic token share
    that argmax pooling otherwise discards."""
    # default 0.1 ADOPTED (COVER01_full300=69.33 vs argmax 69.00); a 14-cell is
    # dynamic if ≥10% of its MBs are red, recovering minority/contour motion that
    # argmax out-votes. SCENE_FILL stays off (flooding scene hurt spatial/object).
    T = float(os.environ.get("COTAC_DYN_COVER_FRAC", "0.1"))
    fill = os.environ.get("COTAC_SCENE_FILL", "0") == "1"
    tot = cls.sum(-1)
    # dynamic priority
    if T > 0:
        red14 = cls[..., 0] >= np.maximum(1.0, T * tot)
    else:
        red14 = cls.argmax(-1) == 0
    if fill:
        # strict priority: dynamic > scene(detail) > background. A NON-dynamic
        # cell with ANY detail (blue MB > 0) -> scene, even if background is the
        # majority (recovers detail/text cells argmax out-votes). Pure-background
        # cells (no red, no blue) stay background (dropped) — NOT flooded into scene.
        blue14 = (~red14) & (cls[..., 1] > 0)
    elif T > 0:
        blue14 = (~red14) & (cls[..., 1] >= cls[..., 2]) & (cls[..., 1] > 0)
    else:
        blue14 = cls.argmax(-1) == 1
    return red14, blue14

G = 27
TOP_Q = 0.30          # textured = top-30% gradient energy (rank-based)
MIN_STATIC = 4        # min cells for a detail component
MIN_BLOB = 2          # min cells for a red blob (27x27 is coarse)
MARGIN = 1.6          # red: residual >= MARGIN x background residual
COH_MIN = 0.60        # red blob direction coherence
FLOOR_PX = 1.0        # residual noise floor in source pixels
FLOOR_GM = 0.30       # floor grows with camera speed (parallax guard)




def _affine_gme(g: np.ndarray, weight_mask: np.ndarray, iters: int = 3):
    """Robust IRLS affine fit of the MV field on weight_mask cells."""
    gh, gw, _ = g.shape
    ys, xs = np.mgrid[0:gh, 0:gw]
    X = np.stack([xs.ravel(), ys.ravel(), np.ones(gh * gw)], 1)
    V = g.reshape(-1, 2)
    w = weight_mask.ravel().astype(np.float64).copy()
    if w.sum() < 12:
        w = np.ones_like(w)
    err = np.zeros(gh * gw)
    for _ in range(iters):
        Wm = w[:, None] * X
        try:
            A, *_ = np.linalg.lstsq(Wm.T @ X, Wm.T @ V, rcond=None)
        except np.linalg.LinAlgError:
            return np.zeros_like(g)
        pred = X @ A
        err = np.linalg.norm(V - pred, axis=1)
        s = max(np.median(err[w > 0]) * 1.4826, 0.25)
        w = (err < 2.5 * s).astype(np.float64) * weight_mask.ravel()
        if w.sum() < 12:
            w = (err < 2.5 * s).astype(np.float64)
    return pred.reshape(gh, gw, 2)




def mask27_to_cells14(mask27: np.ndarray, frac: float = 0.5) -> np.ndarray:
    """27x27 bool -> 14x14 bool via MAJORITY pooling: the cell is marked only
    when >= frac of its 2x2 patch block is marked (default 50% — any-cover
    pooling inflated masks: one red patch lit the whole cell)."""
    out = np.zeros((14, 14), bool)
    need = max(1, int(np.ceil(4 * frac)))
    for i in range(14):
        for j in range(14):
            i2, j2 = min(2 * i + 1, G - 1), min(2 * j + 1, G - 1)
            n = (int(mask27[2 * i, 2 * j]) + int(mask27[2 * i, j2])
                 + int(mask27[i2, 2 * j]) + int(mask27[i2, j2]))
            out[i, j] = n >= need
    return out


# ── Subject heat field: MV-warped persistence of moving-subject masks ─────────
#
# The instantaneous/accumulated residual only lights up parts moving right now
# (limbs). The heat field keeps the WHOLE subject covered: once a coherent
# moving blob is detected it injects heat;每帧 heat is warped along the MV
# field (subject translation) and multiplicatively decayed. This is the old
# chain-warp idea made saturation-proof:
#   OR-accumulate  -> multiplicative decay (lambda<1): no injection => fades
#   intra sources  -> GME-coherent blobs only: camera/texture can't inject
#   binary mask    -> continuous heat: warp moves mass, never grows it.

HEAT_LAMBDA_HALF_S = 1.5   # heat half-life when the subject stops moving
HEAT_THETA = 0.60          # red = heat >= theta at sample time
HEAT_DELTA = 0.40          # evidence per hit: one hit < theta (noise dies),
                           # consecutive hits cross theta (true subjects fire
                           # every frame). Scattered MV noise injects once per
                           # cell and decays away instead of integrating into
                           # broad coverage (news-video saturation fix).








# ── MB-grid window-union subject extraction ───────────────────────────────────
#
# Per-frame subject detection at MB granularity (16px cells — the EXACT logic
# behind quadrant_annotated/*_annotated.mp4 that visually nailed the subjects),
# then the UNION of per-frame subject masks over each inter-sample window.
# No decay, no hit counting: the window resets at every sample, so the union is
# bounded by construction (unlike the old unbounded intra OR-chain), and the
# per-frame detector (GME residual + magnitude + coherence) is noise-gated.

MB_MIN_BLOB_BASE = 3      # at 729 cells; scaled by grid area
MB_VOTE_FRAC = 0.20       # persistent cells: subject in >=20% of window frames
                          # (in-place movers accrue votes; swept-through fringe
                          # and one-off noise don't). Red at a sample =
                          # instant detection at that frame  UNION  persistent cells.




# ── Full MB-grid tube pipeline (faithful transplant of annotate_video_mb_stream,
#    the pipeline behind quadrant_annotated/*.mp4) ─────────────────────────────
# Per frame at MB grid (16px): rasterize MVs -> hole-fill -> vector-median ->
# affine GME on reliable cells (has-MV, minus previous subject area) ->
# moving subset -> coherent blobs -> centroid tracker (confirm K hits, survive
# MISS_MAX pauses, render last mask while paused). At each sample frame the
# union of live subject tracks (confirmed + paused + current candidates) is
# downsampled straight to the 14x14 token grid.

TUBE_K, TUBE_K_FAST, GM_FAST, MISS_MAX = 4, 6, 0.50, 8
# Subject permanence: a track that EVER proved itself a substantial subject
# (enough total hits AND a large peak mask) keeps marking its last-known mask
# while still — subjects don't teleport; junk (curtain flutter, parallax
# slivers) never reaches the peak-size bar and still dies after MISS_MAX.
PERSIST_HITS = 10
PERSIST_PEAK_FRAC = 0.025      # ≈90 MB cells on a 45x80 grid


def _stack3x3(g):
    """[gh, gw, C] -> [9, gh, gw, C]: each cell's 3x3 neighbourhood as a stack
    (nan-padded at borders), for vectorized per-cell median."""
    gh, gw = g.shape[:2]
    padded = np.pad(g, ((1, 1), (1, 1), (0, 0)),
                    mode="constant", constant_values=np.nan)
    return np.stack([padded[dy:dy + gh, dx:dx + gw]
                     for dy in (0, 1, 2) for dx in (0, 1, 2)], axis=0)


def _median9(stack, valid_cnt):
    """Vectorized nan-aware median over axis 0 of [9, gh, gw, C].

    np.sort places NaNs last, so with valid_cnt known the median is a pair of
    take_along_axis gathers — avoids np.nanmedian's masked-array machinery
    (which was the residual hotspot after de-looping the grid scan).
    Cells with valid_cnt == 0 yield NaN.
    """
    srt = np.sort(stack, axis=0)                       # NaNs sort to the end
    c = np.maximum(valid_cnt, 1)[None, ..., None]      # [1, gh, gw, 1]
    lo = np.take_along_axis(srt, (c - 1) // 2, axis=0)[0]
    hi = np.take_along_axis(srt, c // 2, axis=0)[0]
    med = 0.5 * (lo + hi)
    med[valid_cnt == 0] = np.nan
    return med


def _fill_median_mean(mean, has):
    """Like _fill_median_grid but from an already-averaged per-MB MV field
    (mb_mv.npy) + coverage mask, instead of PyAV (acc, cnt) rasterization."""
    g = np.full(mean.shape, np.nan, np.float32)
    g[has] = mean[has]
    return _fill_median_core(g, has)


def _fill_median_grid(acc, cnt):
    gh, gw = cnt.shape
    g = np.full((gh, gw, 2), np.nan, np.float32)
    has = cnt > 0
    g[has] = acc[has] / cnt[has][:, None]
    return _fill_median_core(g, has)


def _med_pairs(vals):
    """Median per component of a small list of (x, y) float pairs — manual
    sort to avoid np.median's ~40us call overhead (semantics identical)."""
    n = len(vals)
    xs = sorted(v[0] for v in vals)
    ys = sorted(v[1] for v in vals)
    h = n // 2
    if n % 2:
        return xs[h], ys[h]
    return 0.5 * (xs[h - 1] + xs[h]), 0.5 * (ys[h - 1] + ys[h])


def _fill_median_core(g, has):
    # Hole fill MUST be the sequential in-place (Gauss-Seidel) scan: cells
    # filled earlier in the row-major pass feed later ones, so one iteration
    # floods motion from a subject's coherent OUTLINE all the way through its
    # MV-less smooth interior (rabbit body). A synchronous (Jacobi) version
    # only advances one cell per iteration — interiors stay empty, the body
    # never joins the blob, and the subject is lost (verified on f377).
    for _ in range(4):
        nan_mask = np.isnan(g[..., 0])
        if not nan_mask.any():
            break
        for i, j in zip(*np.where(nan_mask)):
            nb = g[max(0, i - 1):i + 2, max(0, j - 1):j + 2].reshape(-1, 2)
            nb = nb[~np.isnan(nb[:, 0])]
            if len(nb) >= 2:
                g[i, j] = _med_pairs(nb)
    g = np.nan_to_num(g, nan=0.0)
    # 3x3 per-component vector median (smoothing) — order-independent, so the
    # vectorized sort-based form is exact here (nan padding keeps border
    # windows identical to in-bounds slicing).
    stack = _stack3x3(g)
    valid_cnt = (~np.isnan(stack[..., 0])).sum(0)
    out = np.nan_to_num(_median9(stack, valid_cnt)).astype(np.float32)
    return out, has


class OnlineMBTubeTracker:
    """Faithful streaming form of mb_tube_scan's MB-grid tube logic.

    update(frame, px_frame) consumes exactly one decoded frame and updates the
    coherent-blob tracker (hit/miss/persist). snapshot() renders the current
    red/blue masks for a trigger frame. The tube never receives a future sample
    list; sample timing lives outside the tracker.
    """

    def __init__(self, width: int, height: int):
        self.W = int(width)
        self.H = int(height)
        self.gh = max(self.H // 16, 1)
        self.gw = max(self.W // 16, 1)
        self.scale = (self.gh * self.gw) / 729.0
        self.min_blob = max(3, int(round(MB_MIN_BLOB_BASE * self.scale)))
        self.min_static = max(4, int(round(4 * self.scale)))
        self.tracks = []
        self.prev_claim = np.zeros((self.gh, self.gw), bool)
        self.region = np.ones((self.gh, self.gw), bool)
        self.hi_raw = np.ones((self.gh, self.gw), bool)
        self.cand = []
        self.k_need = TUBE_K
        self.i = 0
        self._last_dense = None   # dense px-unit pseudo-flow (for COTAC_FELZ)
        self._last_has = None
        # interval accumulation (COTAC_FELZ_ACC): mean per-frame dense flow over the
        # inter-trigger window, so a subject that moves DURING the window but is
        # momentarily still at the trigger instant is not missed.
        self._acc_dense = None
        self._acc_has = None
        self._acc_n = 0

    def accumulated_dense(self):
        """Return (mean per-frame dense flow over the window, union coverage) and
        RESET the accumulator. Falls back to the last frame if nothing accumulated."""
        if self._acc_n == 0:
            return self._last_dense, self._last_has
        d = self._acc_dense / self._acc_n
        h = self._acc_has.copy()
        self._acc_dense = None; self._acc_has = None; self._acc_n = 0
        return d, h

    def update_mb(self, mv_px: np.ndarray, cov: np.ndarray) -> None:
        """FELZ path fed by precomputed NVDEC priors: per-MB MV (mb_mv.npy, px)
        + coverage mask (cu != 0, from mb_cu.npy). Produces _last_dense/_last_has
        and the FELZ_ACC accumulator EXACTLY like the PyAV update() side-data
        branch, so felz_quadrant_snapshot is decode-source-agnostic. No qp gate,
        no pixel decode (felz computes its own texture fg from the trigger rgb).

        Coverage MUST come from cu!=0, not |mv|>0: a coded-zero inter block is
        static-but-covered, and treating it as a hole makes the median fill
        fabricate motion over still areas (see pruning/mb_extractor.py mb_cu note)."""
        has = np.asarray(cov, bool)
        mv = np.asarray(mv_px, np.float32).copy()
        mv[~has] = 0.0
        if int(has.sum()) >= 30:
            g, has2 = _fill_median_mean(mv, has)
            self._last_dense = g.copy()
            self._last_has = has2.copy()
            if self._acc_dense is None:
                self._acc_dense = np.zeros_like(self._last_dense)
                self._acc_has = np.zeros_like(has2)
            self._acc_dense += self._last_dense
            self._acc_has |= has2
            self._acc_n += 1
        self.i += 1





# ── Felzenszwalb foreground-object front-end (COTAC_FELZ) ─────────────────────
#
# Validated offline (tools/seg_compare.py) on rabbit/skincare/news:
#   (1) FOREGROUND = texture top-30% (relative; per-video adaptive) -> objects vs
#       smooth empty background.
#   (2) Felzenszwalb splits the FOREGROUND area into individual object instances
#       (whole objects, smooth interiors filled by colour). Background pixels are
#       never labelled — all partitioning lives on the foreground area.
#   (3) Per foreground object, pseudo-flow residual vs a camera model fit on the
#       BACKGROUND (non-foreground) decides DYNAMIC subject (red) vs STATIC detail
#       (blue). Coherent significant motion -> red, else blue.
def felz_quadrant_snapshot(rgb, dense_px, has, gh, gw, out_h=14, out_w=14,
                           acc_dense=None, acc_has=None):
    """rgb [H,W,3] uint8 + dense pseudo-flow [gh,gw,2] (px units) + has [gh,gw] ->
    payload dict(red14, blue14, score14, region_mb, grid) matching the tube
    snapshot contract, but computed by the texture-fg / felz / pseudo-flow pipeline.

    out_h/out_w is the target token grid the MB-grid masks are pooled onto:
    14×14 for LLaVA, the model's native token grid (gh//2, gw//2) for Qwen.

    acc_dense/acc_has (optional): signed SUM of per-frame MB MVs over the
    inter-trigger window (total displacement, px) + union coverage. When given,
    a SECOND classification is run on this integrated field (texture-fg and
    felz segmentation are computed once and shared) and added to the payload:
        red14_acc / blue14_acc / score14_acc — token classification from ONE
            GME fit on the whole window's displacement (for the Qwen P,P
            patch-merge budget; replaces per-frame-classify-then-union, which
            double-counted camera residuals from two instantaneous snapshots)
        disp14_cells — RAW (no camera compensation) total displacement pooled
            to the token grid, in token-cell units (for the pixel-mix mask:
            positional change decides (b,b) vs (a,b) regardless of whether the
            scene element itself is a "mover")."""
    from skimage.segmentation import felzenszwalb
    from PIL import Image

    H, W = rgb.shape[:2]
    # Paper correspondence -- Sec. 3.3 (texture foreground gating).
    # A causal, frame-local texture quantile proposes foreground cells; dilation,
    # hole filling, and component filtering suppress isolated texture noise.
    # (1) texture foreground (relative top-30%)
    gray = rgb.astype(np.float32).mean(-1)
    gy, gx = np.gradient(gray)
    e = np.sqrt(gx * gx + gy * gy)
    bh, bw = max(H // gh, 1), max(W // gw, 1)
    tex = e[:bh * gh, :bw * gw].reshape(gh, bh, gw, bw).mean((1, 3))
    hi = tex >= np.quantile(tex, 0.70)
    fg = ndi.binary_fill_holes(ndi.binary_dilation(hi, np.ones((3, 3))))
    lab, n = ndi.label(fg, np.ones((3, 3)))
    fg = np.zeros((gh, gw), bool)
    for k in range(1, n + 1):
        m = lab == k
        if m.sum() >= 4:
            fg |= m

    # (2) felzenszwalb on a downscaled frame, mapped to the MB grid
    small = np.asarray(Image.fromarray(rgb).resize((min(W, 384), max(1, int(min(W, 384) * H / W)))))
    seg = felzenszwalb(small, scale=200, sigma=0.6, min_size=120)
    seg_mb = np.asarray(Image.fromarray(seg.astype(np.int32)).resize((gw, gh), Image.NEAREST))

    def _classify(dpx, dhas):
        # Paper correspondence -- Sec. 3.3, Eq. (7) (motion classification).
        # Classify each foreground segment as dynamic when its median residual
        # motion exceeds the frame-local gate and its motion directions agree.
        # (3) camera model on the BACKGROUND; residual -> dynamic/static.
        # Shared by the instantaneous field AND the integrated window field —
        # segmentation (seg_mb/fg) depends only on rgb, so it is reused.
        red_mb = np.zeros((gh, gw), bool)
        blue_mb = np.zeros((gh, gw), bool)
        if dpx is not None and dhas is not None and dhas.sum() >= 12:
            bgc = (~fg) & dhas
            cam = _affine_gme(dpx, bgc if bgc.sum() >= 12 else dhas)
            res = dpx - cam
            resmag = np.linalg.norm(res, axis=-1)
            # Triangle (Zack 1977) gate: the FOREGROUND residual population is a
            # single peak near zero (compensated-static texture) with a long
            # thin tail (genuinely moving MBs) — skewed, not bimodal, so Otsu
            # (which assumes two comparable-mass modes) over-shrinks the "dynamic"
            # side when movers are a small fraction. Triangle draws a line from
            # the histogram peak to the far empty tail bin and picks the bin with
            # max perpendicular distance from that line — no k, no percentile,
            # no floor constant; the threshold is entirely a function of this
            # frame's own residual-magnitude shape.
            if bgc.sum() >= 12 and fg.sum() >= 12:
                vals = resmag[fg]
                if vals.size >= 2 and float(vals.max()) > float(vals.min()):
                    from skimage.filters import threshold_triangle
                    thr = float(threshold_triangle(vals))
                else:
                    thr = 0.8
            else:
                thr = max(2.0 * 0.6, 0.8)
            for l in np.unique(seg_mb):
                m = (seg_mb == l) & fg
                if m.sum() < 3:
                    continue

                v = res[m]
                u = v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-6)
                if np.median(resmag[m]) >= thr and np.linalg.norm(u.mean(0)) >= 0.55:
                    red_mb |= m
                else:
                    blue_mb |= m
        else:
            blue_mb = fg.copy()   # no motion info: all foreground = static detail
        return red_mb, blue_mb

    red_mb, blue_mb = _classify(dense_px, has)

    # pool MB grid -> out_h x out_w (3-class argmax, identical to the tube snapshot)
    yy = (np.arange(gh) * out_h // gh).clip(0, out_h - 1)
    xx = (np.arange(gw) * out_w // gw).clip(0, out_w - 1)
    yy2, xx2 = np.meshgrid(yy, xx, indexing="ij")

    def _pool(r_mb, b_mb):
        c = np.where(r_mb, 0, np.where(b_mb, 1, 2))
        cls = np.zeros((out_h, out_w, 3), np.float32)
        np.add.at(cls, (yy2, xx2, c), 1.0)
        r14, b14 = _pool_3class_to_red_blue(cls)
        s14 = (cls[..., 0] * 2.0 + cls[..., 1]).reshape(-1)
        return r14, b14, s14

    red14, blue14, score14 = _pool(red_mb, blue_mb)
    payload = dict(red14=red14, blue14=blue14, red_mb=red_mb.copy(),
                   region_mb=fg.copy(), grid=(gh, gw), score14=score14)

    # Integrated-window classification (Qwen P,P patch-merge; see docstring).
    if acc_dense is not None:
        red_mb_a, blue_mb_a = _classify(acc_dense, acc_has if acc_has is not None else has)
        r14a, b14a, s14a = _pool(red_mb_a, blue_mb_a)
        payload["red14_acc"] = r14a
        payload["blue14_acc"] = b14a
        payload["score14_acc"] = s14a
        # RAW displacement (camera included) in token-cell units, mean-pooled.
        # >~0.5 cell (= one raw ViT patch) means the (a,b) pixels at the same
        # grid address no longer show the same content — do not fuse them.
        cell_w = W / float(out_w)
        cell_h = H / float(out_h)
        mag = np.hypot(acc_dense[..., 0] / cell_w, acc_dense[..., 1] / cell_h)
        s = np.zeros((out_h, out_w), np.float32)
        n = np.zeros((out_h, out_w), np.float32)
        np.add.at(s, (yy2, xx2), mag)
        np.add.at(n, (yy2, xx2), 1.0)
        payload["disp14_cells"] = s / np.maximum(n, 1.0)
    return payload
