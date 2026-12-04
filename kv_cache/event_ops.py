"""
Event creation for the redesign KV path.

A P-trigger's dynamic tokens are registered as one event in Event_Memory and
bound to the current scene group. (The legacy event merge / importance-evict /
fold-to-summary compression was removed with the non-redesign path — the
redesign path prunes dynamics via subject_ops._plan_dynamic_sequences.)
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .types import KVCacheState
from .types import EventEntry, EVENT_STATE_RAW


# ── Event creation ─────────────────────────────────────────────────────────────

def create_event(
    state: KVCacheState,
    dynamic_kv_ids: list[int],
    spatial_pos: list[int],
    features: torch.Tensor,
    frame_idx: int,
    gop_id: int,
    event_id: int | None = None,
    subject_id: int = -1,
) -> int:
    """
    Register a new P-trigger event in Event_Memory.

    Updates token_meta for each dynamic KV slot and appends the event_id to
    the corresponding scene_group.

    Args:
        state: KVCacheState (mutated in-place).
        dynamic_kv_ids: Physical KV positions of the dynamic tokens.
        spatial_pos: 14×14 positions corresponding to each kv_id.
        features: [N, D_lm] mm_projector features (for embedding mean-pool).
        frame_idx: Frame index of this P-trigger frame.
        gop_id: GOP this event belongs to.

    Returns:
        New event_id.
    """
    if event_id is None:
        event_id = state.new_event_id()

    # mm_projector outputs cluster in a narrow cone in D_lm space (anisotropy):
    # raw mean(features) is dominated by the global LLM-token bias direction,
    # making ALL event embeddings nearly identical → cosine sim ≈ 1 everywhere.
    # Fix: subtract within-frame mean (cancels the shared bias b), then
    # spherical-mean the centered unit vectors → content-discriminative embedding.
    feats_f = features.detach().float()
    if feats_f.shape[0] == 1:
        embedding = F.normalize(feats_f, p=2, dim=-1).squeeze(0).cpu()
    else:
        frame_mean = feats_f.mean(dim=0, keepdim=True)
        centered = feats_f - frame_mean
        norms = centered.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-6)
        embedding = (centered / norms).mean(dim=0).cpu()

    state.event_memory[event_id] = EventEntry(
        embedding=embedding,
        frame_idx=frame_idx,
        gop_id=gop_id,
        kv_token_ids=list(dynamic_kv_ids),
        spatial_pos=list(spatial_pos),
        state=EVENT_STATE_RAW,
        last_active_frame=frame_idx,   # RRF: forgetting clock starts at creation
        rehearsal_count=0,
        subject_id=subject_id,
    )

    for kv_idx in dynamic_kv_ids:
        state.token_meta[kv_idx]['event_id'] = event_id

    if gop_id in state.scene_group_index:
        state.scene_group_index[gop_id]['bound_event_ids'].append(event_id)

    return event_id
