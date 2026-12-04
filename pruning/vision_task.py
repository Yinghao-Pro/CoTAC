# CoTAC VisionTask: INTRA-pool trigger + unknown_mask propagation + MV-score selection.
#
# Two-pass approach for speed:
#   Pass 1 (CPU, scan_triggers): read priors as numpy, simulate trigger logic,
#     return list of (gfi, frame_type, mask_np) for only I-frames and triggered P-frames.
#   Pass 2 (GPU, encode_vision_batch): batch ViT on up to STREAMING_ENCODER_BATCH_SIZE
#     frames, then run per-frame token selection (MV-score quadrant split / DPC).
#
# I-frame:  full ViT → keep the COMPLETE token set (N_I == full grid, so no pruning).
# P-trigger: full ViT → quadrant split (red/blue/bg) by the MV payload:
#              red (dyn) / blue (det) → top cells by MV score
#              background             → DPC cluster-and-merge (beta-weighted)
#
# Prior files required: frame_types.npy, per_frame_cutype_patch.npy, per_frame_mv.npy
# (per_frame_cutype_patch and per_frame_mv are optional; fallback degrades gracefully)

import math
import os
from collections import namedtuple
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from pruning.context import CoTACVideoContext

# Lightweight carrier for one static-token candidate passed to the KV manager.
# Compatible with kv_cache.p_frame_handler.StaticCandidate (same field names).
_StaticTokenInfo = namedtuple('_StaticTokenInfo', ['embed', 'spatial_pos'])


SIGLIP_GRID_SIDE = 27
SIGLIP_NUM_PATCHES = SIGLIP_GRID_SIDE * SIGLIP_GRID_SIDE  # 729
TOKEN_GRID_SIDE = 14
TOKEN_NUM = TOKEN_GRID_SIDE * TOKEN_GRID_SIDE  # 196
PATCH_PX = 384.0 / SIGLIP_GRID_SIDE   # pixels per SigLIP patch (~14.2)


class CoTACVisionTask:

    def __init__(self, config: dict | None = None):
        if config is None:
            from pruning.config import reload_cotac_config
            config = reload_cotac_config().config
        cfg = config
        # ---- token budgets + selection ----
        self.n_i: int                 = cfg["cotac_n_i"]
        self.n_p: int                 = cfg["cotac_n_p"]
        self.dpc_beta: float          = cfg["cotac_dpc_beta"]
        self._ctr_k: int = 7   # DPC k-nearest neighbours

        # ---- quadrant front-end (bits trigger + felz/pseudo-flow) ----
        self.bg_tokens: int        = cfg["cotac_bg_tokens"]
        self.dyn_min: int          = cfg["cotac_dyn_min"]
        self.det_min: int          = cfg["cotac_det_min"]
        self.dense_markers: bool   = cfg["cotac_dense_markers"]
        self.p_layout: str         = cfg["cotac_p_layout"]
        # bits trigger knobs
        self.token_rate: float     = cfg["cotac_token_rate"]
        self.trigger_k: float      = cfg["cotac_trigger_k"]
        self.trigger_min_s: float  = cfg["cotac_trigger_min_s"]
        self.trigger_max_s: float  = cfg["cotac_trigger_max_s"]
        self.trigger_p_cost: float = cfg["cotac_trigger_p_cost"]
        self._prev_frame_feats: Optional[torch.Tensor] = None
        # Target token grid for the felz P-frame masks: None -> LLaVA's fixed
        # 14×14; Qwen sets (gh//2, gw//2) (its native token grid) per video so the
        # masks/budgets match the native resolution.
        self._target_token_grid: Optional[Tuple[int, int]] = None

        # Video token accumulation buffer [N_total, D_lm]
        self._video_token_buffer: Optional[torch.Tensor] = None
        self._reference_features_14: Optional[torch.Tensor] = None
        # Dense-path segment buffer: list of ("text", str) | ("feat", Tensor)
        # giving the organized token stream (markers + raster-ordered groups).
        self._video_segments: list = []
        self._scene_counter: int = 0
        self._dyn_counter: int = 0
        self._det_counter: int = 0


    def clear_video_state(self) -> None:
        self._video_token_buffer = None
        self._reference_features_14 = None
        self._video_segments = []
        self._scene_counter = 0
        self._dyn_counter = 0
        self._det_counter = 0
        self._prev_frame_feats = None

    def get_video_features(self) -> Optional[torch.Tensor]:
        return self._video_token_buffer

    def get_video_segments(self) -> list:
        """Organized dense-path stream: [("text", str)|("feat", Tensor), ...].
        Non-empty only in quadrant prune mode."""
        return self._video_segments

    def _append_segment_group(self, marker: str | None, feats: torch.Tensor) -> None:
        """One organized group: optional text marker header + raster-ordered feats.
        Features are ALSO appended to the flat buffer for backward compat."""
        if feats is not None and feats.numel() > 0:
            if marker and self.dense_markers:
                self._video_segments.append(("text", marker))
            self._video_segments.append(("feat", feats))
            self._append_to_video_buffer(feats)

    def finalize_video(self) -> None:
        pass   # no aggregation buffer; tokens are emitted immediately

    def _append_to_video_buffer(self, tokens: torch.Tensor) -> None:
        if self._video_token_buffer is None:
            self._video_token_buffer = tokens
        else:
            self._video_token_buffer = torch.cat([self._video_token_buffer, tokens], dim=0)

    # ==================================================================
    # Pass 1: CPU prior scan — returns which frames need ViT
    # ==================================================================

    def scan_triggers(self, prior_dir: str | None = None,
                      max_gfi: Optional[int] = None,
                      video_path: str | None = None) -> Optional[List[Tuple]]:
        """CPU-only scan over priors; returns needed_frames or None if priors unavailable.

        Args:
            prior_dir: Path to prior_maps/<video_id>/ directory.  When None, falls
                back to CoTACVideoContext (legacy path; prefer explicit parameter).
            max_gfi: If set, only consider native frame indices 0..max_gfi (inclusive).
            video_path: Source video; required for trigger_mode="bits" (demux-level
                packet sizes drive the quota+credit trigger).

        Returns list of (gfi, frame_type, payload):
          - frame_type='I'  → payload=None
          - frame_type='P'  → legacy: np.ndarray [27,27] bool unknown mask;
                              quadrant: np.ndarray [27,27,2] pooled MV (source px)
        Returns None only when frame_types.npy is missing (caller should raise).
        """
        if prior_dir is None:
            prior_dir = CoTACVideoContext.get_prior_dir()
        if prior_dir is None:
            return None

        ft_path = os.path.join(prior_dir, "frame_types.npy")
        if not os.path.exists(ft_path):
            return None

        frame_types = np.load(ft_path)   # [N] uint8, 0=I 1=P
        N = len(frame_types)

        # quadrant front-end: P-sample positions from the bits trigger, I-frames
        # forced; felz/pseudo-flow red/blue masks built at the sampled frames.
        assert video_path is not None, "quadrant path requires video_path"
        return self._scan_bits(prior_dir, frame_types, N, max_gfi, video_path)


    def _scan_bits(self, prior_dir, frame_types, N, max_gfi, video_path):
        """Bits quota+credit P-trigger selection, then the NVDEC felz scan.

        Trigger = per-frame packet bits (k-sigma + token-bucket quota; from
        pkt_bits.npy, else a demux pass — identical numbers). I-frames are forced.
        Strictly causal (running stats); no future frames.
        """
        import json
        from pruning.bits_trigger import scan_bits_triggers_arrays

        meta_path = os.path.join(prior_dir, "metadata.json")
        fps = 30.0
        if os.path.exists(meta_path):
            with open(meta_path) as f:
                fps = float(json.load(f).get("native_fps", 30.0)) or 30.0

        # Paper correspondence -- Sec. 3.2 (causal I/P-frame triggering).
        # scan_bits_triggers_arrays selects funded P-frames from prefix-only bit
        # statistics, while every arrived I-frame is inserted later as an anchor.
        # p_cost for the rate budget can be decoupled from the encoding budget n_p
        # via trigger_p_cost (keep the same frames while encoding fewer tokens/frame).
        p_cost = self.trigger_p_cost if self.trigger_p_cost > 0 else float(self.n_p)
        bits_path = os.path.join(prior_dir, "pkt_bits.npy")
        if os.path.exists(bits_path):
            pkt_bytes = np.load(bits_path)
            n_eff = min(N, len(pkt_bytes))
            if max_gfi is not None:
                n_eff = min(n_eff, int(max_gfi) + 1)
            triggers = scan_bits_triggers_arrays(
                pkt_bytes[:n_eff].astype(np.float64) * 8.0,
                frame_types[:n_eff] == 0, fps,
                token_rate=self.token_rate,
                i_cost=float(self.n_i), p_cost=p_cost,
                k_sigma=self.trigger_k,
                min_interval_s=self.trigger_min_s,
                max_interval_s=self.trigger_max_s,
            )
        else:
            from pruning.bits_trigger import scan_bits_triggers
            n_eff = N if max_gfi is None else min(N, int(max_gfi) + 1)
            triggers = scan_bits_triggers(
                video_path, fps, max_gfi=n_eff - 1,
                token_rate=self.token_rate,
                i_cost=float(self.n_i), p_cost=p_cost,
                k_sigma=self.trigger_k,
                min_interval_s=self.trigger_min_s,
                max_interval_s=self.trigger_max_s,
            )
        p_set = {gfi for gfi, _ in triggers if gfi < n_eff}

        # NVDEC felz scan: dense pseudo-flow from precomputed mb_mv.npy + mb_cu.npy,
        # trigger-frame RGB via decord random access — no full-video software decode.
        return self._scan_bits_nvdec(prior_dir, frame_types, n_eff, p_set, video_path)

    def _scan_bits_nvdec(self, prior_dir, frame_types, n_eff, p_set, video_path):
        """FELZ spatial scan with NO PyAV decode (COTAC_FELZ_MV=nvdec).

        Dense pseudo-flow comes from precomputed NVDEC priors (mb_mv.npy px +
        mb_cu.npy coverage); the trigger-frame RGB (needed for felzenszwalb +
        texture fg) is read by decord random access. Replaces the two full-video
        PyAV decodes — the codec MVs were already extracted, so re-decoding the
        whole clip in software just to re-derive them was the bottleneck."""
        import json as _json
        from decord import VideoReader, cpu as dcpu
        from pruning.quadrant import OnlineMBTubeTracker, felz_quadrant_snapshot

        # mmap (not full load): mb_mv for a 4K long clip is multi-GB; we only
        # ever touch one frame at a time, so read it off disk per-frame.
        mb_mv = np.load(os.path.join(prior_dir, "mb_mv.npy"), mmap_mode="r")
        cu_path = os.path.join(prior_dir, "mb_cu.npy")
        mb_cu = np.load(cu_path, mmap_mode="r") if os.path.exists(cu_path) else None

        mp = os.path.join(prior_dir, "metadata.json")
        meta = _json.load(open(mp)) if os.path.exists(mp) else {}
        H = int(meta.get("orig_height", 0)) or mb_mv.shape[1] * 16
        W = int(meta.get("orig_width", 0)) or mb_mv.shape[2] * 16
        tracker = OnlineMBTubeTracker(W, H)
        # mb grid (ceil /16) can exceed the tracker grid (floor /16) by 1 — crop.
        gh = min(tracker.gh, mb_mv.shape[1])
        gw = min(tracker.gw, mb_mv.shape[2])
        n_eff = min(n_eff, mb_mv.shape[0])
        acc_mode = os.environ.get("COTAC_FELZ_ACC") == "1"

        # Phase 1: build the per-trigger dense flow + coverage (small, ~65KB each).
        # SPARSE scan (COTAC_SPARSE_EXTRACT=1, non-acc): the felz payload at a
        # trigger only needs that trigger's own filled flow, so run the expensive
        # _fill_median_mean ONLY at trigger P-frames instead of every frame — the
        # per-frame fill over the whole clip is the with-priors bottleneck. (Rare
        # caveat: if a trigger has <30 covered MBs, _last_dense falls back to the
        # previous TRIGGER rather than the previous frame — negligible, and only
        # when a trigger frame carries almost no motion.) acc_mode still needs the
        # full per-frame accumulation.
        sparse = (os.environ.get("COTAC_SPARSE_EXTRACT", "0") == "1") and not acc_mode
        trig_dense: Dict[int, Tuple] = {}
        # Signed per-frame MV integration over each inter-trigger window (for the
        # Qwen P,P patch-merge: one GME/classification on the window's TOTAL
        # displacement replaces classify-per-frame-then-union). Raw sum, no
        # median fill: an uncoded/skipped MB is a codec "copy" (content
        # unchanged), so zero displacement there is exact — which is also why
        # this stays cheap enough to run per-frame even in sparse mode (the
        # sparse skip only avoids the expensive _fill_median_mean, kept below).
        trig_acc: Dict[int, Tuple] = {}
        acc_raw = np.zeros((gh, gw, 2), np.float32)
        acc_cov = np.zeros((gh, gw), bool)
        needed: List[Tuple] = []
        for gfi in range(n_eff):
            ft_g = int(frame_types[gfi])
            if ft_g == 0:
                needed.append((gfi, "I", None))
                acc_raw[:] = 0.0        # MVs never span an I-frame/scene cut
                acc_cov[:] = False
                continue
            is_trig = gfi in p_set
            mv = np.asarray(mb_mv[gfi][:gh, :gw], np.float32)
            if mb_cu is not None:
                cov = np.asarray(mb_cu[gfi][:gh, :gw]) != 0
            else:
                cov = np.abs(mv).sum(-1) > 0
            acc_raw += np.where(cov[..., None], mv, 0.0)
            acc_cov |= cov
            if sparse and not is_trig:
                continue                      # skip the per-frame fill on non-triggers
            tracker.update_mb(mv, cov)
            if is_trig:
                if acc_mode:
                    _d, _h = tracker.accumulated_dense()  # resets window — call in order
                else:
                    _d, _h = tracker._last_dense, tracker._last_has
                trig_dense[gfi] = (None if _d is None else _d.copy(),
                                   None if _h is None else _h.copy())
                trig_acc[gfi] = (acc_raw.copy(), acc_cov.copy())
                acc_raw[:] = 0.0        # window = (prev trigger, this trigger]
                acc_cov[:] = False
                needed.append((gfi, "P", None))  # payload filled in phase 2

        # Phase 2: decode trigger RGB in bounded batches (free each batch) and
        # build the felz payloads. Bounds peak memory regardless of clip length.
        trig = [g for (g, t, _) in needed if t == "P"]
        vr = VideoReader(video_path, ctx=dcpu(0), num_threads=4)
        BATCH = 16
        payloads: Dict[int, Any] = {}
        for s in range(0, len(trig), BATCH):
            chunk = trig[s:s + BATCH]
            rgb_b = vr.get_batch(chunk).asnumpy()   # [<=16,H,W,3] uint8
            out_h, out_w = self._target_token_grid or (TOKEN_GRID_SIDE, TOKEN_GRID_SIDE)
            for k, g in enumerate(chunk):
                _d, _h = trig_dense[g]
                _a = trig_acc.get(g)
                payloads[g] = felz_quadrant_snapshot(
                    rgb_b[k], _d, _h, gh, gw, out_h, out_w,
                    acc_dense=None if _a is None else _a[0],
                    acc_has=None if _a is None else _a[1])
            del rgb_b
        return [(g, t, payloads[g] if t == "P" else None) for (g, t, _) in needed]


    # ==================================================================
    # Pass 2: encode selectively decoded frames
    # ==================================================================

    def encode_vision_batch(
        self,
        frame_batch: Dict,
        vision_tower,
        mm_projector,
        kv_manager=None,
    ) -> None:
        """Process a batch from the selective decoder.

        ViT + projector + 2×2 pool run in a single batched forward; token selection
        (MV-score quadrant split / DPC) stays per-frame because I/P budgets and masks differ.

        When kv_manager is provided, tokens are written directly into the
        streaming KV cache via manager.on_i_frame / manager.on_p_frame instead
        of being accumulated in the flat video token buffer.
        """
        frames      = frame_batch["frames"]
        needed_info = frame_batch["needed_info"]
        assert len(frames) == len(needed_info)
        if not frames:
            return

        device = vision_tower.device
        pixels = torch.stack(frames).to(device)

        with torch.no_grad():
            hidden_b = self._full_vision_forward(pixels, vision_tower)
            proj_b = self._apply_2d_pool(mm_projector(hidden_b), stride=2)
            # raw ViT @14x14 — appearance descriptor for the redesign dynamic pool
            vit_b = self._apply_2d_pool(hidden_b, stride=2)

        for i, (gfi, frame_type, mask_np) in enumerate(needed_info):
            hidden        = hidden_b[i : i + 1]
            features      = proj_b[i]

            if frame_type == "I":
                if kv_manager is not None:
                    tokens, positions = self._encode_i_frame_from_features(
                        features, hidden, vision_tower, return_positions=True,
                    )
                    kv_manager.on_i_frame(tokens, frame_idx=gfi,
                                          spatial_positions=positions)
                else:   # dense (flat inputs_embeds) path
                    tokens = self._encode_i_frame_from_features(
                        features, hidden, vision_tower,
                    )
                    self._scene_counter += 1
                    self._append_segment_group(f"\nScene{self._scene_counter}", tokens)
            else:   # P-trigger (quadrant)
                # Optional: use ViT self-attention importance instead of MV-score
                # for within-channel token ranking (COTAC_ATTN_SELECT=1).
                imp_grid = None
                if os.environ.get("COTAC_ATTN_SELECT", "0") == "1":
                    K, D = features.shape
                    scale = D ** -0.5
                    with torch.no_grad():
                        sim = (features.float() @ features.float().T) * scale
                        imp_grid = torch.softmax(sim, dim=-1).sum(0).to(features.dtype)
                if kv_manager is None:
                    self._encode_p_quadrant(features, pixels[i], mask_np,
                                            importance_grid=imp_grid)
                else:
                    sta_cands, dyn_embeds, dyn_pos = self._encode_p_quadrant(
                        features, pixels[i], mask_np, return_split=True,
                        importance_grid=imp_grid,
                    )
                    app_feats = (vit_b[i][[int(p) for p in dyn_pos]]
                                 if dyn_pos is not None and len(dyn_pos) else None)
                    kv_manager.on_p_frame(
                        sta_cands, dyn_embeds, dyn_pos, frame_idx=gfi,
                        appearance_feats=app_feats,
                    )

    # ==================================================================
    # StreamingTOM-CTR control arm (faithful port, runs in this framework)
    # ==================================================================


    # ==================================================================
    # Pruning v2: quadrant P-frame encoder (dense path)
    # ==================================================================

    def _select_channel(self, idx: torch.Tensor, n: int,
                        mv_score14: torch.Tensor) -> torch.Tensor:
        """Pick the n highest-MV-score cells of idx. idx is 1D long."""
        if n <= 0:
            return idx[:0]
        if n >= idx.numel():
            return idx
        keep = mv_score14[idx].topk(n).indices
        return idx[keep.sort().values]

    def _p_attribute_maps(self, payload):
        """Codec-prior attribute classification for a triggered P-frame.

        Produces the per-cell Dyn(red) / Scene(blue) / Background(neither) split
        from the codec prior ALONE (MV/bits payload), independent of the ViT
        features. Being feature-free is what lets two adjacent frames' maps be
        fused position-wise (dynamic > scene > background) BEFORE budget
        selection — the Qwen adjacent-frame fusion path relies on this.

        Returns (red14, blue14, score14_np):
            red14      [GH,GW] bool   dynamic cells
            blue14     [GH,GW] bool   scene/detail cells (red excluded)
            score14_np [GH*GW] f32    per-cell MV score for within-channel ranking
        """
        from pruning.quadrant import mask27_to_cells14, _affine_gme

        # MV-only quadrant split. The sampling/pruning policy must be a causal
        # function of codec priors (bits for time, MV for space); RGB pixels are
        # encoded by the model later but are not used to decide which tokens to
        # keep. The payload is the current/inter-sample MV field produced by
        # _p_motion_payload.
        score27 = np.zeros((27, 27), np.float32)
        if isinstance(payload, dict):
            red14 = np.asarray(payload["red14"], bool)
            blue14 = np.asarray(payload["blue14"], bool) & ~red14
            score14 = payload.get("score14")
            if score14 is None:
                score14_np = red14.astype(np.float32).ravel() * 2.0 + blue14.astype(np.float32).ravel()
            else:
                score14_np = np.asarray(score14, np.float32).reshape(-1)
        else:
            mv27 = np.asarray(payload, np.float32)
            mag = np.linalg.norm(mv27, axis=-1)
            has = mag > 1e-6
            if has.sum() >= 12:
                pred = _affine_gme(mv27, has)
                res = np.linalg.norm(mv27 - pred, axis=-1)
                vals = res[has]
                med = float(np.median(vals))
                mad = float(np.median(np.abs(vals - med))) + 1e-6
                # Rank-based + robust floor: avoids video-specific absolute thresholds.
                red_thr = max(float(np.quantile(vals, 0.70)), med + 1.4826 * mad)
                blue_thr = float(np.quantile(mag[has], 0.50))
                red27 = has & (res >= red_thr)
                blue27 = has & ~red27 & (mag >= blue_thr)
                score27 = np.maximum(res, 0.25 * mag).astype(np.float32)
            else:
                red27 = np.zeros((27, 27), bool)
                blue27 = np.zeros((27, 27), bool)
            red14 = mask27_to_cells14(red27)
            blue14 = mask27_to_cells14(blue27) & ~red14

            # Cell-level MV score (majority-pool mapping) for ranking/top-up.
            score14_np = np.zeros(TOKEN_NUM, np.float32)
            for c in range(TOKEN_NUM):
                i2, j2 = divmod(c, 14)
                a, b = 2 * i2, 2 * j2
                a2, b2 = min(a + 1, 26), min(b + 1, 26)
                score14_np[c] = max(score27[a, b], score27[a, b2],
                                    score27[a2, b], score27[a2, b2])
        return red14, blue14, score14_np

    def _encode_p_quadrant(self, features: torch.Tensor, pix: torch.Tensor,
                           payload, importance_27=None,
                           return_split: bool = False,
                           importance_grid=None):
        """Three-way token split for a triggered P-frame.

        Fixed per-sample budget: n_p tokens total =
            bg_tokens DPC-merged background tokens (10)
          + quota (n_p - bg_tokens = 90) split between Dyn (red) and Det
            (blue): each gets a floor of dyn_min/det_min tokens (clamped by
            raw cell availability), the remainder is split proportionally by
            raw cell counts. Within a channel, the n best cells are picked by
            MV score.
        If raw red+blue < quota, all are kept and Det is topped up with the
        highest-scoring BG cells so every P-sample emits exactly n_p tokens.

        payload: online tube dict(red14, blue14, score14) from the causal bits
        trigger path, or a [27,27,2] MV array for legacy/debug callers.
        """
        red14, blue14, score14_np = self._p_attribute_maps(payload)

        device = features.device
        # Working token grid = the payload's red/blue mask grid (14×14 for LLaVA,
        # the model's native token grid for Qwen). All budgets/scores below are
        # flat per-token, so the algorithm is identical regardless of grid size.
        GH, GW = red14.shape
        mv_score14 = torch.from_numpy(score14_np).to(device)
        red_idx = torch.from_numpy(np.flatnonzero(red14.ravel())).to(device)
        blue_idx = torch.from_numpy(np.flatnonzero(blue14.ravel())).to(device)

        quota = max(self.n_p - self.bg_tokens, 0)
        r_raw, b_raw = int(red_idx.numel()), int(blue_idx.numel())

        dyn_min = min(self.dyn_min, quota)
        det_min = min(self.det_min, quota - dyn_min)
        remaining = quota - dyn_min - det_min

        total_raw = r_raw + b_raw
        extra_dyn = (int(round(remaining * r_raw / total_raw))
                     if total_raw > 0 else remaining // 2)
        extra_dyn = max(0, min(remaining, extra_dyn))
        extra_det = remaining - extra_dyn

        n_dyn = dyn_min + extra_dyn
        n_det = det_min + extra_det

        # Clamp to raw availability; a channel short of cells hands its slots
        # to the other channel if it has spare raw cells, else to BG topup.
        dyn_short = max(0, n_dyn - r_raw)
        det_short = max(0, n_det - b_raw)
        n_dyn = min(n_dyn, r_raw)
        n_det = min(n_det, b_raw)

        give = min(dyn_short, b_raw - n_det)
        n_det += give
        dyn_short -= give

        give = min(det_short, r_raw - n_dyn)
        n_dyn += give
        det_short -= give

        topup = dyn_short + det_short

        rank_score = importance_grid if importance_grid is not None else mv_score14
        red_idx = self._select_channel(red_idx, n_dyn, rank_score)
        blue_idx = self._select_channel(blue_idx, n_det, rank_score)

        red14_sel = np.zeros((GH, GW), dtype=bool)
        blue14_sel = np.zeros((GH, GW), dtype=bool)
        if red_idx.numel() > 0:
            red14_sel.ravel()[red_idx.detach().cpu().numpy()] = True
        if blue_idx.numel() > 0:
            blue14_sel.ravel()[blue_idx.detach().cpu().numpy()] = True

        if topup > 0:                                # promote highest-scoring BG cells to Det
            bg14_t = ~(red14 | blue14)
            bg_pool = torch.from_numpy(np.flatnonzero(bg14_t.ravel())).to(device)
            if bg_pool.numel() > 0:
                topup_score = importance_grid if importance_grid is not None else mv_score14
                k = min(topup, int(bg_pool.numel()))
                keep = topup_score[bg_pool].topk(k).indices
                extra = bg_pool[keep.sort().values]
                blue_idx = torch.cat([blue_idx, extra]).sort().values
                blue14_sel.ravel()[extra.cpu().numpy()] = True

        det_feats = features[blue_idx] if blue_idx.numel() else None
        dyn_feats = features[red_idx] if red_idx.numel() else None

        # Paper correspondence -- Sec. 3.3 (DPC background compression).
        # Background cells share the residual P-frame quota and are represented
        # by DPC centroids instead of being retained as individual visual tokens.
        # BG: drop entirely, or DPC-merge to a handful (ablation switch)
        bg_feats = None
        bg_pos_t = None
        if self.bg_tokens > 0:
            bg14 = ~(red14_sel | blue14_sel)
            bg_idx = torch.from_numpy(np.flatnonzero(bg14.ravel())).to(device)
            if bg_idx.numel() > self.bg_tokens:
                bg_feats, bg_local = self._dpc_ctr_merge(
                    features[bg_idx], self.bg_tokens, self._ctr_k, self.dpc_beta,
                    return_indices=True,
                )
                bg_pos_t = bg_idx[bg_local]
            elif bg_idx.numel():
                bg_feats = features[bg_idx]
                bg_pos_t = bg_idx

        if return_split:
            static_feats = []
            static_pos = []
            if det_feats is not None:
                static_feats.append(det_feats.detach())
                static_pos.append(blue_idx)
            if bg_feats is not None:
                static_feats.append(bg_feats.detach())
                static_pos.append(bg_pos_t)
            if static_feats:
                sta_feats = torch.cat(static_feats, dim=0)
                sta_pos_t = torch.cat(static_pos, dim=0)
                order = torch.argsort(sta_pos_t)
                sta_feats = sta_feats[order]
                sta_pos_t = sta_pos_t[order]
                sta_cands = [
                    _StaticTokenInfo(embed=sta_feats[j], spatial_pos=int(sta_pos_t[j].item()))
                    for j in range(sta_feats.shape[0])
                ]
            else:
                sta_cands = []

            dyn_embeds = (dyn_feats.detach() if dyn_feats is not None
                          else torch.zeros(0, features.shape[-1], device=device, dtype=features.dtype))
            dyn_pos = ([int(red_idx[j].item()) for j in range(red_idx.shape[0])]
                       if dyn_feats is not None else [])
            return sta_cands, dyn_embeds, dyn_pos

        if self.p_layout == "raster":
            # StreamingTOM/SOTA layout: merge all kept tokens (red+blue+bg) and
            # restore original spatial (raster) order via argsort on positions,
            # emit as ONE contiguous block — no Det/Dyn split, no markers. This
            # preserves the intra-frame spatial monotonicity LLaVA-OV's position
            # embeddings were trained on. bg_pos_t carries the DPC-centroid
            # positions so merged background tokens keep real grid coordinates.
            feats_l, pos_l = [], []
            if dyn_feats is not None:
                feats_l.append(dyn_feats); pos_l.append(red_idx)
            if det_feats is not None:
                feats_l.append(det_feats); pos_l.append(blue_idx)
            if bg_feats is not None:
                feats_l.append(bg_feats); pos_l.append(bg_pos_t)
            if feats_l:
                all_feats = torch.cat(feats_l, dim=0)
                all_pos = torch.cat(pos_l, dim=0)
                order = torch.argsort(all_pos)
                self._det_counter += 1
                marker = f"\nFrame{self._det_counter}" if self.dense_markers else None
                self._append_segment_group(marker, all_feats[order])
            return

        if det_feats is not None or bg_feats is not None:
            self._det_counter += 1
            group = [f for f in (det_feats, bg_feats) if f is not None]
            self._append_segment_group(f"\nDet{self._det_counter}",
                                       torch.cat(group, dim=0))
        if dyn_feats is not None:
            self._dyn_counter += 1
            self._append_segment_group(f"\nDyn{self._dyn_counter}", dyn_feats)

    # ==================================================================
    # Frame encoders (features already computed; ViT forward is external)
    # ==================================================================

    def _encode_i_frame_from_features(
        self,
        features: torch.Tensor,
        hidden: torch.Tensor,
        vision_tower,
        return_positions: bool = False,
    ):
        """I-frame keeps the COMPLETE token set in raster order.

        N_I is configured to the full token grid (196 for LLaVA, the native
        token count for Qwen), so no token selection happens here. ``hidden`` and
        ``vision_tower`` are unused but kept in
        the signature for the LLaVA call sites. Returns tokens [N, D] normally,
        or (tokens, positions_list) when return_positions=True.
        """
        self._reference_features_14 = features.detach()
        tokens = features.detach()
        if return_positions:
            return tokens, list(range(tokens.shape[0]))
        return tokens

    def _select_i_frame_full(self, features: torch.Tensor,
                             return_positions: bool = False):
        """I-frame entry for the Qwen adapters: keep the COMPLETE native token
        set in raster order (N_I == full native grid, no token selection).

        Same behaviour as ``_encode_i_frame_from_features`` minus LLaVA's unused
        ``hidden``/``vision_tower`` args (Qwen passes merged ViT features only).
        Returns tokens ``[N, D]`` normally, or ``(tokens, positions_list)`` when
        ``return_positions=True``; positions are the flat raster indices the KV
        manager maps to native (h, w). The caller also sets
        ``_reference_features_14``."""
        self._reference_features_14 = features.detach()
        tokens = features.detach()
        if return_positions:
            return tokens, list(range(tokens.shape[0]))
        return tokens

    # ==================================================================
    # Vision forward (fp32 softmax — no cache, no STC)
    # ==================================================================

    def _full_vision_forward(
        self, pixel_values: torch.Tensor, vision_tower
    ) -> torch.Tensor:
        """Full SigLIP forward. Returns hidden: [B, 729, D] (fp32 chunked softmax)."""
        transformer  = vision_tower.vision_tower.vision_model
        pixel_values = pixel_values.to(device=vision_tower.device, dtype=vision_tower.dtype)
        if pixel_values.dim() == 3:
            pixel_values = pixel_values.unsqueeze(0)
        hidden = transformer.embeddings(pixel_values)
        for layer in transformer.encoder.layers:
            hidden = self._layer_forward(layer, hidden)
        return hidden

    @staticmethod
    def _layer_forward(layer, hidden_states: torch.Tensor) -> torch.Tensor:
        """Single SigLIP encoder layer via model's self_attn (preserves fp32 chunked softmax).

        Must NOT use F.scaled_dot_product_attention — SigLIP uses its own chunked fp32
        softmax internally, which differs numerically from SDPA's fp16 path. Divergence
        accumulates over 26 layers and degrades accuracy significantly.
        """
        self_attn = layer.self_attn
        residual1 = hidden_states
        ln1       = layer.layer_norm1(hidden_states)
        attn_out = self_attn(
            hidden_states=ln1,
            attention_mask=None,
            output_attentions=False,
        )[0]
        hidden    = residual1 + attn_out
        residual2 = hidden
        ln2       = layer.layer_norm2(hidden)
        mlp_out   = layer.mlp(ln2)
        return residual2 + mlp_out

    # ==================================================================
    # DPC cluster-and-merge (StreamingTOM CTR compatible)
    # ==================================================================

    def _dpc_ctr_merge(
        self,
        features: torch.Tensor,   # [N, D]
        n_clusters: int,
        k: int,
        beta: float,
        return_indices: bool = False,
    ):
        seq_len    = features.shape[0]
        n_clusters = min(n_clusters, seq_len)
        if n_clusters <= 0:
            empty = torch.empty(0, features.shape[-1],
                                device=features.device, dtype=features.dtype)
            empty_idx = torch.empty(0, device=features.device, dtype=torch.long)
            return (empty, empty_idx) if return_indices else empty

        # Paper correspondence -- Sec. 3.3 (DPC background compression).
        # Select density-peak representatives, assign remaining background tokens
        # to their nearest center, and blend each center with its cluster mean.
        centroid_idx = self._dpc_find_centers(features, n_clusters, k)

        if n_clusters == seq_len:
            out = features[centroid_idx].detach()
            return (out, centroid_idx) if return_indices else out

        with torch.no_grad():
            dist_mat = torch.cdist(features.float(), features.float()) / (features.shape[-1] ** 0.5)

        all_idx    = torch.arange(seq_len, device=features.device)
        non_center = all_idx[~torch.isin(all_idx, centroid_idx)]

        if non_center.numel() == 0:
            out = features[centroid_idx].detach()
            return (out, centroid_idx) if return_indices else out

        nc_feats    = features[non_center]
        dist_to_c   = dist_mat[non_center][:, centroid_idx]
        assignments = torch.argmin(dist_to_c, dim=1)

        merged = []
        for i, ci in enumerate(centroid_idx):
            cluster_mask = (assignments == i)
            if cluster_mask.any():
                cluster_mean = nc_feats[cluster_mask].mean(dim=0)
                merged.append(beta * features[ci] + (1 - beta) * cluster_mean)
            else:
                merged.append(features[ci])
        out = torch.stack(merged).detach()
        return (out, centroid_idx) if return_indices else out

    @staticmethod
    def _dpc_find_centers(tokens: torch.Tensor, n_clusters: int, k: int) -> torch.Tensor:
        with torch.no_grad():
            seq_len, embed_dim = tokens.shape
            if seq_len <= 1:
                return torch.arange(seq_len, device=tokens.device)
            k_nn     = min(k, seq_len - 1)
            n_out    = min(n_clusters, seq_len)
            dist_mat = torch.cdist(tokens.float(), tokens.float()) / (embed_dim ** 0.5)
            nn_dists, _ = torch.topk(dist_mat, k_nn, dim=-1, largest=False)
            density  = (-(nn_dists ** 2).mean(dim=-1)).exp()
            # Deterministic tie-breaking: for exactly equal densities, the lower
            # token index has precedence. This replaces the former random 1e-6
            # jitter and makes DPC center selection independent of RNG state.
            token_idx = torch.arange(seq_len, device=tokens.device)
            higher = (density[:, None] > density[None, :]) | (
                (density[:, None] == density[None, :])
                & (token_idx[:, None] < token_idx[None, :])
            )
            dist_high = torch.where(higher, dist_mat, dist_mat.max()).min(dim=-1)[0]
            scores   = density * dist_high
            # Stable sorting resolves any remaining exact score ties by token index.
            centers = torch.argsort(scores, descending=True, stable=True)[:n_out]
            return torch.sort(centers)[0]

    # ==================================================================
    # Feature pooling utilities
    # ==================================================================

    @staticmethod
    def _apply_2d_pool(features: torch.Tensor, stride: int = 2) -> torch.Tensor:
        """Bilinear downsample mm_projector output: [B, 729, D] → [B, 196, D]."""
        B, T, D = features.shape
        H = W = int(math.sqrt(T))
        assert H * W == T
        features = features.view(B, H, W, D).permute(0, 3, 1, 2).contiguous()
        features = F.interpolate(
            features,
            size=(math.ceil(H / stride), math.ceil(W / stride)),
            mode="bilinear",
        )
        _, _, new_h, new_w = features.shape
        return features.permute(0, 2, 3, 1).contiguous().view(B, new_h * new_w, D)


# ═══════════════════════════════════════════════════════════════════════════════
# CoTACPipeline — thin orchestrator (merged from pipeline.py)
# ═══════════════════════════════════════════════════════════════════════════════

class CoTACPipeline:
    """Orchestrates ViT encoding + token selection over frame batches.

    When kv_manager is provided, tokens go into the streaming KV cache instead
    of the flat video buffer.
    """

    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
        model_type = getattr(self.model, "_cotac_model_type")
        assert model_type == "llava"
        config = getattr(self.model, "cotac_config").config
        self.vision_task = CoTACVisionTask(config)

    def encode_video(self, frame_batches, kv_manager=None):
        from pruning.vision_access import resolve_mm_projector, resolve_vision_tower
        vision_tower = resolve_vision_tower(self.model)
        mm_projector = resolve_mm_projector(self.model)
        if vision_tower is None:
            raise RuntimeError(
                "CoTAC could not resolve vision_tower on the model. "
                "Ensure WRAPPER=cotac loaded a LLaVA multimodal checkpoint."
            )
        for frame_batch in frame_batches:
            self.vision_task.encode_vision_batch(
                frame_batch, vision_tower, mm_projector, kv_manager=kv_manager)
        if kv_manager is None:
            return self.vision_task.get_video_features()
        return None

    def reset(self):
        self.vision_task.clear_video_state()
