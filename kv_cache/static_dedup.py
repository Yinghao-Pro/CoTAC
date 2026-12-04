"""
Static token deduplication for P-frame static candidates.

Dedup scope is strictly within the current GOP (same gop_id).  Features are
normalised and stored on CPU to avoid device-mismatch when candidate features
arrive on CUDA.  Cosine similarity is computed as a dot-product of pre-
normalised CPU vectors (avoids F.cosine_similarity device checks).
"""
from __future__ import annotations

from typing import Optional
import torch

from .types import KVCacheState
from .types import StaticAnchor


def _to_cpu_unit(feature: torch.Tensor) -> torch.Tensor:
    """Detach, move to CPU, cast to float32, and L2-normalise."""
    f = feature.detach().float().cpu()
    norm = f.norm()
    return f / norm.clamp(min=1e-8)


def find_best_anchor_same_gop(
    feature: torch.Tensor,
    state: KVCacheState,
    gop_id: int,
) -> tuple[Optional[int], float]:
    """
    Find the anchor in the current GOP with the highest cosine similarity.

    Args:
        feature: [D_lm] mm_projector feature of the candidate (any device/dtype).
        state: KVCacheState.
        gop_id: Restrict search to this GOP.

    Returns:
        (anchor_id, similarity) or (None, 0.0) if no same-GOP anchor exists.
    """
    query = _to_cpu_unit(feature)  # CPU float32, unit-norm

    best_id: Optional[int] = None
    best_sim = -1.0

    for anchor_id, anchor in state.external_static_memory.items():
        if anchor['gop_id'] != gop_id:
            continue
        # anchor['feature'] is already CPU float32 unit-norm
        sim = torch.dot(query, anchor['feature']).item()
        if sim > best_sim:
            best_sim = sim
            best_id = anchor_id

    return best_id, max(best_sim, 0.0)


def create_static_anchor(
    state: KVCacheState,
    feature: torch.Tensor,
    kv_index: int,
    gop_id: int,
    spatial_pos: int,
) -> int:
    """
    Register a novel static token as a new anchor.

    Args:
        state: KVCacheState (mutated in-place).
        feature: [D_lm] mm_projector feature (any device/dtype).
        kv_index: Physical KV slot occupied by this token.
        gop_id: GOP the token belongs to.
        spatial_pos: 14×14 flattened position.

    Returns:
        New anchor_id.
    """
    anchor_id = state.new_anchor_id()
    state.external_static_memory[anchor_id] = StaticAnchor(
        feature=_to_cpu_unit(feature),   # CPU float32 unit-norm
        kv_index=[kv_index],
        gop_id=gop_id,
        spatial_pos=spatial_pos,
        kv_count=1,
    )
    return anchor_id
