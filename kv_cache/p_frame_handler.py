"""
P-trigger-frame arrival handler.

Sequence (per kvcache.md §五 & §六):
  1. Record GOP membership
  2. Deduplicate static candidates within current GOP; prefill novel/second-copy tokens
  3. Prefill dynamic tokens → LLM KV; register in token_meta
  4. Create event entry in Event_Memory and bind to scene_group
  5. Increment p_trigger_count
  6. Every p_trigger_interval: compress Event Pool then Scene Pool (unified cadence)

Both pools are compressed together on the same 16-P-trigger cadence so that
compute_all_attn_scores (one LLM forward per call) is invoked at most a few
times per video instead of once per I-frame.
"""
from __future__ import annotations

from dataclasses import dataclass
import torch
from logzero import logger

from .types import KVCacheState
from .config import KVConfig
from .types import (
    TokenMeta, TOKEN_CLASS_P_STATIC, TOKEN_CLASS_P_DYNAMIC, TOKEN_CLASS_DELIM,
)
from .kv_ops import prefill_tokens, prefill_delimiter
from .static_dedup import find_best_anchor_same_gop, create_static_anchor
from .event_ops import create_event


@dataclass
class StaticCandidate:
    """One static token candidate from the P-frame codec prior analysis."""
    embed: torch.Tensor    # [D_lm] mm_projector feature (any device)
    spatial_pos: int       # 14×14 flattened position (0-195)


def handle_p_frame(
    model,
    state: KVCacheState,
    cfg: KVConfig,
    static_candidates: list[StaticCandidate],
    dynamic_embeds: torch.Tensor,
    dynamic_spatial_pos: list[int],
    frame_idx: int,
    appearance_feats: "torch.Tensor | None" = None,
) -> None:
    """
    Process a P-trigger frame: dedup statics, prefill dynamics, create event.

    Args:
        model: LlavaOneVision_Hermes instance.
        state: KVCacheState (mutated in-place).
        cfg: KVConfig.
        static_candidates: Static token candidates from codec prior.
        dynamic_embeds: [N_dyn, D_lm] mm_projector features on model.device.
        dynamic_spatial_pos: 14×14 positions for each dynamic token.
        frame_idx: Global frame index.
    """
    assert state.current_gop_id > 0, (
        "handle_p_frame called before any I-frame; no GOP registered."
    )
    assert dynamic_embeds.shape[0] == len(dynamic_spatial_pos), (
        f"dynamic_embeds length {dynamic_embeds.shape[0]} ≠ "
        f"dynamic_spatial_pos length {len(dynamic_spatial_pos)}"
    )

    state.current_frame_idx = frame_idx
    gop_id = state.current_gop_id

    logger.debug(f'[P-frame] frame={frame_idx} gop={gop_id}')

    # Paper correspondence -- Sec. 3.4 (static-memory admission).
    # Match co-located/static candidates against anchors in the current GOP;
    # retain novel candidates and at most static_max_kv copies per anchor.
    # 2. Static dedup within current GOP
    # Classify candidates before any prefill to batch the two prefill calls.
    novel_embeds:   list[torch.Tensor] = []
    novel_metas:    list[tuple[int, torch.Tensor]] = []   # (spatial_pos, embed)
    second_embeds:  list[torch.Tensor] = []
    second_metas:   list[tuple[int, int, torch.Tensor]] = []  # (spatial_pos, anchor_id, embed)

    for cand in static_candidates:
        best_anchor_id, sim = find_best_anchor_same_gop(cand.embed, state, gop_id)
        if best_anchor_id is None or sim < cfg.static_sim_threshold:
            novel_embeds.append(cand.embed)
            novel_metas.append((cand.spatial_pos, cand.embed))
        else:
            anchor = state.external_static_memory[best_anchor_id]
            if anchor['kv_count'] < cfg.static_max_kv:
                second_embeds.append(cand.embed)
                second_metas.append((cand.spatial_pos, best_anchor_id, cand.embed))
            # Third+ occurrence: skip (max kv copies reached)

    # ── REDESIGN layout: static+dynamic INTERLEAVED by raster spatial position +
    #    one minimal per-frame timestamp marker. Tokens enter in natural raster/
    #    temporal order so RoPE position IDs stay training-consistent (the LLM's
    #    implicit visual coordinate is preserved — no type-grouping). The scene/
    #    dynamic pools are used ONLY for the eviction policy, never the layout. ──
    if cfg.redesign:
        from .subject_ops import _unit_app, assign_sequence, register_frame_pose
        items = []   # (spatial_pos, kind, feature, anchor_id)
        for sp, e in novel_metas:
            items.append((sp, 'novel', e, None))
        for sp, aid, e in second_metas:
            items.append((sp, 'second', e, aid))
        ndyn = dynamic_embeds.shape[0] if dynamic_embeds is not None else 0
        for j in range(ndyn):
            items.append((int(dynamic_spatial_pos[j]), 'dyn', dynamic_embeds[j], None))
        if items:
            items.sort(key=lambda x: x[0])   # raster spatial order across the frame
            # minimal per-frame TIMESTAMP marker (seconds) — temporal cue so the LLM
            # can order non-uniformly-sampled frames; swept when the frame empties.
            if cfg.canvas_mode:
                # Timestamp format: model-native override (e.g. Qwen3-VL's
                # trained "<X.X seconds>") via _cotac_timestamp_fmt, else the
                # legacy "{secs}s" form.
                fmt = getattr(model, "_cotac_timestamp_fmt", None)
                if fmt:
                    ts_text = fmt.format(secs=frame_idx / max(state.native_fps, 1.0))
                else:
                    secs = int(round(frame_idx / max(state.native_fps, 1.0)))
                    nl = "\n" if cfg.delim_nl else ""
                    ts_text = f"{nl}{secs}s"
                for hd in prefill_delimiter(model, text=ts_text):
                    tm = TokenMeta(cls=TOKEN_CLASS_DELIM, gop_id=gop_id, event_id=None,
                                   spatial_pos=0, frame_idx=frame_idx)
                    tm['kind'] = 'time'   # type: ignore[typeddict-unknown-key]
                    state.token_meta[hd] = tm
            dev = model.device if hasattr(model, 'device') else dynamic_embeds.device
            feats = torch.stack([it[2] for it in items], dim=0).to(dev)
            poss = [it[0] for it in items]
            kv_ids = prefill_tokens(model, feats, spatial_positions=poss, frame_idx=frame_idx)
            dyn_kv = []
            for kv, (sp, kind, feat, aid) in zip(kv_ids, items):
                if kind == 'dyn':
                    state.token_meta[kv] = TokenMeta(cls=TOKEN_CLASS_P_DYNAMIC, gop_id=gop_id,
                                                     event_id=None, spatial_pos=sp, frame_idx=frame_idx)
                    dyn_kv.append(kv)
                else:
                    state.token_meta[kv] = TokenMeta(cls=TOKEN_CLASS_P_STATIC, gop_id=gop_id,
                                                     event_id=None, spatial_pos=sp, frame_idx=frame_idx)
                    if kind == 'novel':
                        a = create_static_anchor(state, feat, kv, gop_id, sp)
                        if gop_id in state.scene_group_index:
                            state.scene_group_index[gop_id]['static_anchor_ids'].append(a)
                    else:
                        anc = state.external_static_memory.get(aid)
                        if anc is not None:
                            anc['kv_index'].append(kv); anc['kv_count'] += 1
            if dyn_kv:
                desc = (_unit_app(appearance_feats, center=None) if appearance_feats is not None
                        else _unit_app(dynamic_embeds, center=None))
                dyn_sp = [state.token_meta[k]['spatial_pos'] for k in dyn_kv]
                eid = create_event(state, dynamic_kv_ids=dyn_kv, spatial_pos=dyn_sp,
                                   features=dynamic_embeds, frame_idx=frame_idx, gop_id=gop_id)
                state.event_memory[eid]['vit_desc'] = desc
                sq = assign_sequence(state, desc, gop_id)
                register_frame_pose(state, sq, eid, desc, gop_id)
        # Paper correspondence -- Sec. 3.4 (KV-budget controller cadence).
        # I- and P-frame arrivals share this counter; the unified controller
        # checks the global budget every p_trigger_interval admitted frames.
        state.p_trigger_count += 1
        if state.p_trigger_count >= cfg.p_trigger_interval:
            from .subject_ops import execute_redesign_compression
            execute_redesign_compression(model, state, cfg)
            state.p_trigger_count = 0
        return
