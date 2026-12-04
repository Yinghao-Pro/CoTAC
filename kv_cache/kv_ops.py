"""
Low-level GPU KV cache operations.

All functions take the HERMES LlavaOneVision_Hermes model as first argument
and a KVCacheState for bookkeeping.

Key invariant: remove_tokens() returns old_to_new so callers can remap any
local kv_idx variables they still hold — never cache physical indices across
a compaction without remapping them.

write_mean_pooled_kv() is a convenience wrapper around snapshot_pooled_kv +
remove_tokens + append_kv_slot.  For multi-pair batch merges use those three
primitives directly to avoid sequential compactions that invalidate indices.

RoPE note: pooled K is the plain mean of already-rotated keys (same
approximation used in HERMES for non-compacting layers).  A future v2 can
add proper per-token re-rotation via snapshot_pooled_kv_rope_aligned.
"""
from __future__ import annotations

import torch
from logzero import logger
from transformers import DynamicCache
from .rope_utils import (
    compute_cos_sin_for_positions,
    rotary_delta,
    apply_rotary_delta_to_keys_only,
    contiguous_kv,
)

from .types import KVCacheState


# ── Internal helpers ───────────────────────────────────────────────────────────

def _ensure_position_ids_populated(model) -> None:
    """Initialise _position_ids_cache for any layer whose cache is out of sync."""
    device = model.device
    for layer_idx in range(model.num_layers):
        seq_len = model.kv_cache[layer_idx][0].shape[2]
        cache = model._position_ids_cache[layer_idx]
        if cache is None or cache.numel() != seq_len:
            model._position_ids_cache[layer_idx] = torch.arange(
                seq_len, device=device, dtype=torch.long
            )


def _legacy_kv_list(kv) -> list | None:
    if kv is None:
        return None
    if isinstance(kv, DynamicCache):
        return kv.to_legacy_cache()
    return kv


def to_dynamic_cache(past_kv):
    """Convert legacy KV list to transformers Cache for language_model forward."""
    if past_kv is None:
        return None
    if isinstance(past_kv, DynamicCache):
        return past_kv
    return DynamicCache.from_legacy_cache(_legacy_kv_list(past_kv))


def from_dynamic_cache(past_kv):
    """Normalize language_model output cache back to legacy list for kv_ops."""
    if past_kv is None:
        return None
    return contiguous_kv(_legacy_kv_list(past_kv))


def _prune_state_indices_above(state: KVCacheState, max_valid_idx: int) -> None:
    """Drop bookkeeping for physical indices removed by KV truncation."""
    for k in [k for k in state.token_meta if k >= max_valid_idx]:
        state.token_meta.pop(k, None)

    for anchor in list(state.external_static_memory.values()):
        anchor['kv_index'] = [i for i in anchor['kv_index'] if i < max_valid_idx]
        anchor['kv_count'] = len(anchor['kv_index'])

    for event in state.event_memory.values():
        event['kv_token_ids'] = [i for i in event['kv_token_ids'] if i < max_valid_idx]

    for group in state.scene_group_index.values():
        group['i_anchor_kv_ids'] = [i for i in group['i_anchor_kv_ids'] if i < max_valid_idx]


@torch.inference_mode()
def ensure_uniform_kv_cache(model, state: KVCacheState | None = None) -> int:
    """
    Force every layer to the same KV length (truncate to min) and resync RoPE
  position caches.  Repairs drift between layers before compaction / scoring.
    """
    if hasattr(model, "_cotac_ensure_uniform_kv_cache"):
        return model._cotac_ensure_uniform_kv_cache(state)

    legacy = _legacy_kv_list(model.kv_cache)
    if not legacy:
        return 0

    legacy = contiguous_kv(legacy)
    model.kv_cache = legacy

    lens = [legacy[i][0].shape[2] for i in range(len(legacy))]
    min_len = min(lens)
    max_len = max(lens)

    if min_len != max_len:
        logger.warning(
            f'[ensure_uniform_kv_cache] layer length mismatch '
            f'(min={min_len}, max={max_len}); truncating to min.'
        )
        for i in range(len(legacy)):
            k, v = legacy[i]
            legacy[i] = (
                k[:, :, :min_len, :].contiguous(),
                v[:, :, :min_len, :].contiguous(),
            )
        model.kv_cache = legacy
        if state is not None:
            _prune_state_indices_above(state, min_len)

        # After truncation, sync position caches to match the new length.
        # Truncate (not reset) to preserve original non-sequential positions
        # set by compact=False compactions — resetting to arange(min_len) would
        # make _get_next_start_pos_per_layer return KV length instead of
        # max(original_position)+1, causing new tokens to land before existing
        # K tensors' RoPE positions.
        device = model.device
        n_layers = getattr(model, 'num_layers', len(legacy))
        for i in range(n_layers):
            cache = model._position_ids_cache[i]
            if cache is None or cache.numel() < min_len:
                model._position_ids_cache[i] = torch.arange(
                    min_len, device=device, dtype=torch.long,
                )
            elif cache.numel() > min_len:
                model._position_ids_cache[i] = cache[:min_len].contiguous()

    return min_len


def _remap_state_indices(state: KVCacheState, old_to_new: dict[int, int]) -> None:
    """Rewrite every physical KV index in state after a compaction."""
    state.token_meta = {
        old_to_new[k]: meta
        for k, meta in state.token_meta.items()
        if k in old_to_new
    }
    for anchor in state.external_static_memory.values():
        anchor['kv_index'] = [old_to_new[k] for k in anchor['kv_index'] if k in old_to_new]
    for event in state.event_memory.values():
        event['kv_token_ids'] = [old_to_new[k] for k in event['kv_token_ids'] if k in old_to_new]
    for group in state.scene_group_index.values():
        group['i_anchor_kv_ids'] = [old_to_new[k] for k in group['i_anchor_kv_ids'] if k in old_to_new]


# ── Core compaction ────────────────────────────────────────────────────────────

@torch.inference_mode()
def _compact_kv(model, keep_indices: list[int]) -> None:
    """
    Compact KV cache to keep_indices (uniform across all layers) with RoPE correction.

    Does NOT add long-term summary tokens (unlike HERMES), so every layer has
    the same physical length and token_meta indices remain uniform.
    """
    # Paper correspondence -- Sec. 3.4 (RoPE correction after KV eviction).
    # Surviving keys are moved from their old positions to the compacted index
    # sequence by applying the old-to-new rotary delta; values are only gathered.
    if hasattr(model, "_cotac_compact_kv"):
        model._cotac_compact_kv(keep_indices)
        return

    device = model.device
    _ensure_position_ids_populated(model)

    max_pos_limit = getattr(model.language_model.config, 'max_position_embeddings', 32768)
    compact_threshold = max_pos_limit - 1024
    # One sync over all layers' last positions instead of one .item() per layer
    # (28 syncs × thousands of compactions per video).
    _last = [cache[-1] for cache in model._position_ids_cache
             if cache is not None and cache.numel() > 0]
    current_max_pos = int(torch.stack(_last).max().item()) if _last else 0
    should_compact = (current_max_pos > compact_threshold) if model.streaming else True

    old_pos_caches = [c.clone() for c in model._position_ids_cache]
    dtype = model.kv_cache[0][0].dtype
    keep_tensor = torch.tensor(keep_indices, device=device, dtype=torch.long)

    new_kv_cache = []
    for layer_idx, (k_layer, v_layer) in enumerate(model.kv_cache):
        seq_len = k_layer.shape[2]
        safe_keep = keep_tensor[(keep_tensor >= 0) & (keep_tensor < seq_len)]

        k_kept = torch.index_select(k_layer, 2, safe_keep)
        v_kept = torch.index_select(v_layer, 2, safe_keep)
        old_pos = old_pos_caches[layer_idx].index_select(0, safe_keep)

        if should_compact:
            new_pos = torch.arange(len(safe_keep), device=device, dtype=torch.long)
            cos_old, sin_old = compute_cos_sin_for_positions(
                model.language_model, len(old_pos), old_pos, dtype, device
            )
            cos_new, sin_new = compute_cos_sin_for_positions(
                model.language_model, len(new_pos), new_pos, dtype, device
            )
            cos_d, sin_d = rotary_delta(cos_old, sin_old, cos_new, sin_new)
            k_kept = apply_rotary_delta_to_keys_only(k_kept, cos_d, sin_d)
        else:
            new_pos = old_pos

        new_kv_cache.append((k_kept.contiguous(), v_kept.contiguous()))
        model._position_ids_cache[layer_idx] = new_pos.clone()

    model.kv_cache = new_kv_cache
    ensure_uniform_kv_cache(model)
    logger.debug(f'[compact_kv] kept {len(keep_indices)} tokens, compact={should_compact}')


# ── Public primitives ──────────────────────────────────────────────────────────

@torch.inference_mode()
def prefill_tokens(
    model,
    embeds: torch.Tensor,
    spatial_positions: list[int] | None = None,
    frame_idx: int | None = None,
) -> list[int]:
    """
    Prefill N token embeddings into the LLM KV cache.

    Args:
        model: LlavaOneVision_Hermes instance.
        embeds: [N, D_lm] mm_projector features (already on model.device).

    Returns:
        List of N new physical KV indices [old_len .. old_len+N-1].
    """
    if hasattr(model, "_cotac_prefill_tokens"):
        return model._cotac_prefill_tokens(
            embeds,
            spatial_positions=spatial_positions,
            frame_idx=frame_idx,
        )

    ensure_uniform_kv_cache(model)
    old_len = model.kv_cache[0][0].shape[2] if model.kv_cache else 0

    start_pos_per_layer = model._get_next_start_pos_per_layer()
    q_len = embeds.shape[0]
    batch = 1

    max_start = max(start_pos_per_layer) if start_pos_per_layer else 0
    model._set_rotary_required_len(max_start + q_len)

    model._layer_position_ids.clear()
    for layer_idx in range(model.num_layers):
        pos_ids = model._build_position_ids(start_pos_per_layer[layer_idx], q_len, batch)
        model._layer_position_ids[layer_idx] = pos_ids
    default_pos_ids = model._build_position_ids(start_pos_per_layer[0], q_len, batch)

    # transformers ≥4.50 requires a Cache object, not a list-of-tuples.
    from transformers.cache_utils import DynamicCache
    past_kv = (DynamicCache.from_legacy_cache(model.kv_cache)
               if isinstance(model.kv_cache, list) else model.kv_cache)

    out = model.language_model(
        inputs_embeds=embeds.unsqueeze(0),
        past_key_values=past_kv,
        use_cache=True,
        return_dict=True,
        position_ids=default_pos_ids,
        cache_position=None,
        attention_mask=None,
    )
    model.kv_cache = contiguous_kv(out.past_key_values)
    ensure_uniform_kv_cache(model)
    model._append_position_ids(start_pos_per_layer, q_len)
    model._layer_position_ids.clear()

    return list(range(old_len, old_len + q_len))


def get_image_newline(model) -> torch.Tensor:
    """Return the model's learned image_newline parameter [D_lm].

    HF LlavaOnevision stores it on the inner model (model.model.image_newline);
    fall back to model.image_newline for other wrappers.
    """
    for getter in (
        lambda m: m.model.image_newline,
        lambda m: m.image_newline,
        lambda m: m.language_model.model.image_newline,
    ):
        try:
            nl = getter(model)
            if nl is not None:
                return nl
        except AttributeError:
            continue
    raise AttributeError("image_newline parameter not found on model (canvas_mode needs it)")


@torch.inference_mode()
def prefill_delimiter(model, n: int = 1, text: str | None = None) -> list[int]:
    """Prefill boundary tokens; return their kv indices.

    Two modes:
      * text is None  → prefill `n` copies of the learned image_newline vector
        (the original canvas behaviour; a learned visual vector).
      * text given    → tokenize `text` and prefill its TEXT embeddings via the
        model's embed_tokens.  Text tokens live in the language space the frozen
        LLM was trained on, so they are in-distribution as separators (unlike the
        image_newline vector, which is OOD as an interior video delimiter).
        `n` is ignored; the token count is whatever the tokenizer produces.

    Same prefill path as visual tokens (hidden size D_lm), positions stay sequential.
    """
    if text is None:
        nl = get_image_newline(model).detach()    # model Parameter: right device & dtype
        embeds = nl.reshape(1, -1).repeat(n, 1)    # [n, D_lm]
        return prefill_tokens(model, embeds)

    tok = model.processor.tokenizer
    ids = tok(text, return_tensors='pt', add_special_tokens=False).input_ids
    ids = ids.to(model.device)
    embeds = model.get_input_embeddings()(ids).squeeze(0)   # [n_tok, D_lm]
    return prefill_tokens(model, embeds)


@torch.inference_mode()
def remove_tokens(model, state: KVCacheState, kv_ids: list[int]) -> dict[int, int]:
    """
    Remove tokens at given physical KV indices and remap all state references.

    Args:
        model: LlavaOneVision_Hermes instance.
        state: KVCacheState whose indices will be remapped in-place.
        kv_ids: Physical KV positions to delete.

    Returns:
        old_to_new mapping for ALL kept tokens.  Use this to remap any local
        kv_idx variables the caller still holds after this call.
    """
    if not kv_ids:
        return {}

    ensure_uniform_kv_cache(model, state)
    curr_len = model.kv_cache[0][0].shape[2]
    remove_set = set(kv_ids)
    keep_indices = [i for i in range(curr_len) if i not in remove_set]

    if not keep_indices:
        logger.warning('[remove_tokens] All tokens would be removed; keeping first token.')
        keep_indices = [0]

    old_to_new = {old_idx: new_idx for new_idx, old_idx in enumerate(keep_indices)}

    _compact_kv(model, keep_indices)
    _remap_state_indices(state, old_to_new)
    return old_to_new


@torch.inference_mode()
def snapshot_pooled_kv(model, kv_ids: list[int]) -> tuple[list, list]:
    """
    Mean-pool K/V tensors for the given physical indices WITHOUT modifying the cache.

    Snapshots must be taken before any remove_tokens call that covers these ids.

    Args:
        model: LlavaOneVision_Hermes instance.
        kv_ids: Physical KV positions to pool.

    Returns:
        (pooled_ks, pooled_vs): per-layer lists of [B, H, 1, D_head] tensors.
    """
    device = model.device
    kv_ids_tensor = torch.tensor(kv_ids, device=device, dtype=torch.long)
    pooled_ks, pooled_vs = [], []
    for k_layer, v_layer in model.kv_cache:
        pooled_ks.append(
            torch.index_select(k_layer, 2, kv_ids_tensor).mean(dim=2, keepdim=True)
        )
        pooled_vs.append(
            torch.index_select(v_layer, 2, kv_ids_tensor).mean(dim=2, keepdim=True)
        )
    return pooled_ks, pooled_vs


@torch.inference_mode()
def append_kv_slot(model, pooled_ks: list, pooled_vs: list) -> int:
    """
    Append a pre-computed pooled K/V pair as a new slot at the end of the cache.

    Should be called after remove_tokens has compacted the cache.

    Args:
        model: LlavaOneVision_Hermes instance.
        pooled_ks: Per-layer [B, H, 1, D_head] K tensors (from snapshot_pooled_kv).
        pooled_vs: Per-layer [B, H, 1, D_head] V tensors.

    Returns:
        Physical index of the newly appended slot.
    """
    if hasattr(model, "_cotac_append_kv_slot"):
        return model._cotac_append_kv_slot(pooled_ks, pooled_vs)

    ensure_uniform_kv_cache(model)
    device = model.device
    new_kv_idx = model.kv_cache[0][0].shape[2]

    for layer_idx in range(model.num_layers):
        k_layer, v_layer = model.kv_cache[layer_idx]
        model.kv_cache[layer_idx] = (
            torch.cat([k_layer, pooled_ks[layer_idx]], dim=2).contiguous(),
            torch.cat([v_layer, pooled_vs[layer_idx]], dim=2).contiguous(),
        )

    for layer_idx in range(model.num_layers):
        pos_cache = model._position_ids_cache[layer_idx]
        next_pos = (pos_cache[-1].item() + 1) if (pos_cache is not None and pos_cache.numel() > 0) else 0
        new_pos = torch.tensor([next_pos], device=device, dtype=torch.long)
        model._position_ids_cache[layer_idx] = (
            torch.cat([pos_cache, new_pos]) if pos_cache is not None else new_pos
        )

    return new_kv_idx


@torch.inference_mode()
def write_mean_pooled_kv(model, state: KVCacheState, kv_ids: list[int]) -> int:
    """
    Convenience: snapshot → remove → append for a single set of source slots.

    For merging multiple independent pairs use snapshot_pooled_kv /
    remove_tokens / append_kv_slot directly so that all removals happen in
    one batch compaction.

    Args:
        model: LlavaOneVision_Hermes instance.
        state: KVCacheState; indices remapped in-place after removal.
        kv_ids: Physical KV positions to pool and replace.

    Returns:
        Physical index of the newly appended pooled slot.
    """
    if not kv_ids:
        raise ValueError('write_mean_pooled_kv requires at least one source index.')

    pooled_ks, pooled_vs = snapshot_pooled_kv(model, kv_ids)
    remove_tokens(model, state, kv_ids)
    return append_kv_slot(model, pooled_ks, pooled_vs)
