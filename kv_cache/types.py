"""
Typed schemas, runtime state dataclass, and pool-size queries for CoTAC KV cache.

This file merges the old structures.py (TypedDicts + constants), state.py
(KVCacheState dataclass), and pool_stats.py (pool-size helpers) into a single
types module — mirroring HERMES's flat per-module layout.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional
from typing_extensions import TypedDict
import torch


# ═══════════════════════════════════════════════════════════════════════════════
# Token class constants
# ═══════════════════════════════════════════════════════════════════════════════

TOKEN_CLASS_I_ANCHOR = 'I_anchor'
TOKEN_CLASS_P_STATIC = 'P_static'
TOKEN_CLASS_P_DYNAMIC = 'P_dynamic'
TOKEN_CLASS_SUMMARY = 'summary'
TOKEN_CLASS_DELIM = 'delim'        # image_newline boundary token (canvas mode)

# ── Event states ────────────────────────────────────────────────────────────────
EVENT_STATE_RAW = 'raw'
EVENT_STATE_MERGED = 'merged'
EVENT_STATE_SUMMARY1 = 'summary1'


# ═══════════════════════════════════════════════════════════════════════════════
# TypedDict schemas (documentation contracts; runtime uses plain dicts)
# ═══════════════════════════════════════════════════════════════════════════════

class TokenMeta(TypedDict):
    """Per-KV-slot metadata.  Key = kv_physical_index."""
    cls: str                   # TOKEN_CLASS_*
    gop_id: int
    event_id: Optional[int]
    spatial_pos: int           # 14×14 flattened (0-195)
    frame_idx: int


class StaticAnchor(TypedDict):
    """One background object tracked in External_Static_Memory."""
    feature: torch.Tensor      # [D_lm] mm_projector feature for cosine dedup
    kv_index: list[int]        # physical KV slots occupied (≤ static_max_kv)
    gop_id: int
    spatial_pos: int
    kv_count: int              # 1 … static_max_kv


class EventEntry(TypedDict):
    """One P-trigger event entry in Event_Memory."""
    embedding: torch.Tensor    # [D_lm] mean-pooled mm_projector features
    frame_idx: int
    gop_id: int
    kv_token_ids: list[int]
    spatial_pos: list[int]
    state: str                 # EVENT_STATE_*
    # ── Retrieval-Refreshed Forgetting (RRF) ──
    last_active_frame: int     # frame of last rehearsal (creation frame initially);
                               # the Ebbinghaus clock runs from here, not frame_idx
    rehearsal_count: int       # bookkeeping only (NOT used in scoring — no Matthew effect)
    # ── Redesign (COTAC_KV_REDESIGN): subject-queue dynamic pool ──
    # When the redesign path is active each EventEntry is ONE POSE of ONE SUBJECT
    # (a connected red-blob at one trigger frame), not a whole-frame snapshot.
    # subject_id binds the pose to its motion-arc queue (state.subjects); -1 in the
    # legacy event path. occupancy is the frozenset of 14×14 cells the pose covers
    # (the configuration descriptor used by the budget-driven RDP eviction — NOT
    # feature cosine, which is blind to in-place articulation).
    subject_id: int            # -1 in legacy path


class SceneGroup(TypedDict):
    """One GOP scene group entry in scene_group_index."""
    i_anchor_kv_ids: list[int]
    static_anchor_ids: list[int]
    bound_event_ids: list[int]
    local_event_count: int     # monotonic per-scene event counter (text_event_local mode)
    # ── Retrieval-Refreshed Forgetting (RRF) ──
    last_active_frame: int     # frame of last rehearsal (I-frame initially)
    rehearsal_count: int       # bookkeeping only


# ── Token discriminators ────────────────────────────────────────────────────────

def is_event_summary(meta: dict) -> bool:
    """True for event summary1 tokens (cls='summary' and event_id is not None)."""
    return meta.get('cls') == TOKEN_CLASS_SUMMARY and meta.get('event_id') is not None


def is_delim(meta: dict) -> bool:
    """True for canvas-mode boundary tokens (image_newline / text delimiter)."""
    return meta.get('cls') == TOKEN_CLASS_DELIM


# ═══════════════════════════════════════════════════════════════════════════════
# KVCacheState — mutable container for all CPU-side auxiliary structures
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class KVCacheState:
    # ── KV physical-index → token metadata ────────────────────────────────────
    token_meta: dict[int, TokenMeta] = field(default_factory=dict)

    # ── anchor_id → static anchor ─────────────────────────────────────────────
    external_static_memory: dict[int, StaticAnchor] = field(default_factory=dict)

    # ── event_id → event entry ────────────────────────────────────────────────
    event_memory: dict[int, EventEntry] = field(default_factory=dict)

    # ── gop_id → scene group ──────────────────────────────────────────────────
    scene_group_index: dict[int, SceneGroup] = field(default_factory=dict)

    # ── subject_id → motion-arc queue (redesign "subject" mode) ───────────────
    # Each entry: {'pose_event_ids': [eid,...] time-ordered, 'last_occupancy':
    # frozenset[int], 'last_frame': int, 'n_poses': int}. pose_event_ids hold
    # STABLE event_ids (not kv indices), so they survive remove_tokens remaps.
    subjects: dict[int, dict] = field(default_factory=dict)

    # ── sequence_id → frame-pose sequence (redesign "sequence" mode) ──────────
    # Each entry: {'event_ids': [eid,...] time-ordered, 'mean': ViT desc tensor,
    # 'last_gop': int}. One event per P-frame (whole dynamic-token set).
    sequences: dict[int, dict] = field(default_factory=dict)

    # ── Compression-time pseudo-query override ────────────────────────────────
    # When set (e.g. by the streaming evaluator from the previous Q&A round),
    # compression uses this instead of cfg.pseudo_query.  None → use static cfg.
    dynamic_pseudo_query: Optional[str] = None

    # ── Video frame rate (set per-video by the evaluator) ─────────────────────
    native_fps: float = 30.0

    # ── Counters ──────────────────────────────────────────────────────────────
    current_gop_id: int = 0
    current_frame_idx: int = 0
    p_trigger_count: int = 0
    _next_anchor_id: int = 0
    _next_event_id: int = 0
    _next_subject_id: int = 0
    _next_sequence_id: int = 0
    # Redesign: monotonic per-video "EventN" marker counter (one per P-frame).
    p_marker_count: int = 0
    # Redesign: running sum/count of ALL dynamic token features (CPU f32) → the
    # global anisotropy-bias mean subtracted to de-bias MAP appearance descriptors
    # (globaldeb: probe-measured best same/different-subject separation).
    dyn_feat_sum: "object" = None     # torch.Tensor [D] or None
    dyn_feat_cnt: int = 0

    def new_anchor_id(self) -> int:
        aid = self._next_anchor_id
        self._next_anchor_id += 1
        return aid

    def new_event_id(self) -> int:
        eid = self._next_event_id
        self._next_event_id += 1
        return eid

    def new_subject_id(self) -> int:
        sid = self._next_subject_id
        self._next_subject_id += 1
        return sid

    def new_sequence_id(self) -> int:
        sid = self._next_sequence_id
        self._next_sequence_id += 1
        return sid

    def reset(self) -> None:
        self.__init__()


# ═══════════════════════════════════════════════════════════════════════════════
# Pool-size helpers (was pool_stats.py)
# ═══════════════════════════════════════════════════════════════════════════════

def scene_pool_size(state: KVCacheState) -> int:
    """KV slots in the Scene Context partition (I-anchor + P-static + GOP/time delims).
    Per-frame 'time' timestamp markers (redesign raster layout) are counted here so
    they're inside the global budget."""
    return sum(
        1 for meta in state.token_meta.values()
        if meta['cls'] in (TOKEN_CLASS_I_ANCHOR, TOKEN_CLASS_P_STATIC)
        or (meta.get('cls') == TOKEN_CLASS_DELIM and meta.get('kind') in ('gop', 'time'))
    )


def event_pool_size(state: KVCacheState) -> int:
    """KV slots in the Event Memory partition (event_id is not None)."""
    return sum(
        1 for meta in state.token_meta.values()
        if meta.get('event_id') is not None
    )


def total_kv_size(state: KVCacheState) -> int:
    """Total tracked KV slots."""
    return len(state.token_meta)
