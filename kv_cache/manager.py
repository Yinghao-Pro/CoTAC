"""
KVCacheManager — the single public entry point for CoTAC structured KV management.

Usage example:
    from kv_cache import KVCacheManager, KVConfig

    cfg = KVConfig(total_budget=2000)
    manager = KVCacheManager(model, cfg)
    manager.reset()

    # I-frame arrives with 80 anchor embeddings [80, D_lm]
    manager.on_i_frame(i_anchor_embeds, frame_idx=0)

    # P-trigger frame arrives
    manager.on_p_frame(
        static_candidates=[StaticCandidate(embed=..., spatial_pos=...)],
        dynamic_embeds=...,        # [N_dyn, D_lm]
        dynamic_spatial_pos=[...],
        frame_idx=30,
    )
"""
from __future__ import annotations

import torch
from logzero import logger

from .config import KVConfig
from .types import KVCacheState, scene_pool_size, event_pool_size, total_kv_size
from .p_frame_handler import handle_p_frame, StaticCandidate


class KVCacheManager:
    """
    Orchestrates structured KV cache management for CoTAC streaming video.

    Attributes:
        model: LlavaOneVision_Hermes instance (owns GPU KV cache).
        cfg: KVConfig with all hyperparameters.
        state: KVCacheState (CPU-side bookkeeping).
    """

    def __init__(self, model, cfg: KVConfig) -> None:
        """
        Args:
            model: Loaded LlavaOneVision_Hermes instance.
            cfg: KVConfig (defaults to KVConfig() if not provided).
        """
        self.model = model
        self.cfg = cfg
        self.state = KVCacheState()

    # ── Session control ────────────────────────────────────────────────────────

    def reset(self) -> None:
        """Reset CPU-side state for a new video.  GPU KV cache reset is the
        caller's responsibility (via model.clear_cache() + encode_init_prompt())."""
        self.state = KVCacheState()
        logger.debug('[KVCacheManager] State reset for new video.')

    # ── Frame-level API ────────────────────────────────────────────────────────

    def on_i_frame(
        self,
        i_anchor_embeds: torch.Tensor,
        frame_idx: int,
        spatial_positions: list[int] | None = None,
    ) -> None:
        """
        Notify the manager that an I-frame has arrived.

        Args:
            i_anchor_embeds: [N_anchor, D_lm] mm_projector features on model.device.
            frame_idx: Global frame index.
            spatial_positions: Optional 14×14 flattened positions for each anchor.
                If None, uses [0, 1, ..., N_anchor-1] as placeholders.
        """
        _handle_i_frame(
            model=self.model,
            state=self.state,
            cfg=self.cfg,
            i_anchor_embeds=i_anchor_embeds,
            frame_idx=frame_idx,
            spatial_positions=spatial_positions,
        )
        # Paper correspondence -- Sec. 3.4 (KV-budget controller).
        # I-frames share the redesign compression cadence with P-triggers:
        # count BOTH into state.p_trigger_count; every p_trigger_interval (16)
        # arrivals -> run the SAME fullness-checked compression as P-triggers
        # (execute_redesign_compression returns immediately when total <= budget,
        # so it only compresses when actually full). Counting I-frames too is
        # what fixes the OOM: an I-frame burst with no P-triggers used to never
        # reach a compression check, so the scene pool grew unbounded (31818
        # tokens on a 60fps clip) -> CUDA OOM.
        if self.cfg.redesign:
            self.state.p_trigger_count += 1
            if self.state.p_trigger_count >= self.cfg.p_trigger_interval:
                from .subject_ops import execute_redesign_compression
                execute_redesign_compression(self.model, self.state, self.cfg)
                self.state.p_trigger_count = 0

    def on_p_frame(
        self,
        static_candidates: list[StaticCandidate],
        dynamic_embeds: torch.Tensor,
        dynamic_spatial_pos: list[int],
        frame_idx: int,
        appearance_feats: "torch.Tensor | None" = None,
    ) -> None:
        """
        Notify the manager that a P-trigger frame has arrived.

        Args:
            static_candidates: Static token candidates from codec prior analysis.
            dynamic_embeds: [N_dyn, D_lm] mm_projector features on model.device.
            dynamic_spatial_pos: 14×14 flattened positions for each dynamic token.
            frame_idx: Global frame index.
        """
        handle_p_frame(
            model=self.model,
            state=self.state,
            cfg=self.cfg,
            static_candidates=static_candidates,
            dynamic_embeds=dynamic_embeds,
            dynamic_spatial_pos=dynamic_spatial_pos,
            frame_idx=frame_idx,
            appearance_feats=appearance_feats,
        )

    # ── Diagnostic helpers ─────────────────────────────────────────────────────

    def pool_stats(self) -> dict:
        """Return current pool sizes (diagnostics)."""
        return {
            'scene_pool': scene_pool_size(self.state),
            'event_pool': event_pool_size(self.state),
            'total_tracked': total_kv_size(self.state),
            'gop_id': self.state.current_gop_id,
            'frame_idx': self.state.current_frame_idx,
            'n_events': len(self.state.event_memory),
            'n_anchors': len(self.state.external_static_memory),
        }

    def summary(self) -> str:
        """Human-readable one-line status."""
        st = self.pool_stats()
        return (
            f"GOP={st['gop_id']} frame={st['frame_idx']} | "
            f"scene={st['scene_pool']} event={st['event_pool']} | "
            f"events={st['n_events']} anchors={st['n_anchors']}"
        )


# ═══════════════════════════════════════════════════════════════════════════════
# I-frame handler (merged from i_frame_handler.py; called by KVCacheManager)
# ═══════════════════════════════════════════════════════════════════════════════

def _handle_i_frame(
    model,
    state: KVCacheState,
    cfg,
    i_anchor_embeds: torch.Tensor,
    frame_idx: int,
    spatial_positions: list[int] | None = None,
) -> None:
    """Process an I-frame: prefill anchor tokens, register scene group.

    Scene pool management (half-life + batch compression) is intentionally
    deferred to the unified 16-P-trigger callback in p_frame_handler.
    """
    from .types import TokenMeta, SceneGroup, TOKEN_CLASS_I_ANCHOR, TOKEN_CLASS_DELIM
    from .kv_ops import prefill_tokens, prefill_delimiter

    state.current_gop_id += 1
    state.current_frame_idx = frame_idx
    gop_id = state.current_gop_id

    logger.debug(f'[I-frame] frame={frame_idx} gop_id={gop_id}')

    n_anchor = i_anchor_embeds.shape[0]
    if spatial_positions is None:
        spatial_positions = list(range(n_anchor))

    # Canvas mode: one minimal per-frame TIMESTAMP marker (no Scene/type markers),
    # so the layout is purely raster+temporal. Swept when the frame's tokens are gone.
    if cfg.canvas_mode:
        # Timestamp format: model-native override (e.g. Qwen3-VL's trained
        # "<X.X seconds>") via _cotac_timestamp_fmt, else the legacy "{secs}s".
        fmt = getattr(model, "_cotac_timestamp_fmt", None)
        if fmt:
            ts_text = fmt.format(secs=frame_idx / max(state.native_fps, 1.0))
        else:
            nl = "\n" if cfg.delim_nl else ""
            secs = int(round(frame_idx / max(state.native_fps, 1.0)))
            ts_text = f"{nl}{secs}s"
        for gd in prefill_delimiter(model, text=ts_text):
            meta = TokenMeta(cls=TOKEN_CLASS_DELIM, gop_id=gop_id, event_id=None,
                             spatial_pos=0, frame_idx=frame_idx)
            meta['kind'] = 'time'
            state.token_meta[gd] = meta
        order = sorted(range(n_anchor), key=lambda i: spatial_positions[i])
        i_anchor_embeds = i_anchor_embeds[order]
        spatial_positions = [spatial_positions[i] for i in order]

    kv_indices = prefill_tokens(
        model,
        i_anchor_embeds,
        spatial_positions=spatial_positions,
        frame_idx=frame_idx,
    )

    for kv_idx, sp in zip(kv_indices, spatial_positions):
        state.token_meta[kv_idx] = TokenMeta(
            cls=TOKEN_CLASS_I_ANCHOR,
            gop_id=gop_id,
            event_id=None,
            spatial_pos=sp,
            frame_idx=frame_idx,
        )

    state.scene_group_index[gop_id] = SceneGroup(
        i_anchor_kv_ids=list(kv_indices),
        static_anchor_ids=[],
        bound_event_ids=[],
        local_event_count=0,
        last_active_frame=frame_idx,   # RRF: forgetting clock starts at the I-frame
        rehearsal_count=0,
    )
