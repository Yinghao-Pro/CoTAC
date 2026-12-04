"""
RoPE (Rotary Position Embedding) utilities for KV cache compaction.

Core operations:
  compute_cos_sin_for_positions  — build cos/sin tables for arbitrary position IDs
  rotary_delta                   — compute the incremental rotation (old → new position)
  apply_rotary_delta_to_keys_only — apply the delta to Key tensors in-place
  apply_rotary_pos_emb_1d        — standard RoPE application used in attention scoring
  contiguous_kv                  — make all K/V tensors contiguous after slicing
"""
from __future__ import annotations

import torch
import torch.nn as nn
from typing import Tuple
from transformers import DynamicCache


# ── Cache helpers ──────────────────────────────────────────────────────────────

def contiguous_kv(past_key_values):
    if past_key_values is None:
        return None
    if isinstance(past_key_values, DynamicCache):
        past_key_values = past_key_values.to_legacy_cache()
    return [(k.contiguous(), v.contiguous()) for k, v in past_key_values]


# ── RoPE module locator ────────────────────────────────────────────────────────

def _get_rotary_module(llm: nn.Module) -> nn.Module:
    if hasattr(llm, 'rotary_emb'):
        return llm.rotary_emb
    if hasattr(llm, 'model') and hasattr(llm.model, 'rotary_emb'):
        return llm.model.rotary_emb
    if hasattr(llm, 'model') and hasattr(llm.model, 'layers'):
        layers = llm.model.layers
        if layers and hasattr(layers[0], 'self_attn') and hasattr(layers[0].self_attn, 'rotary_emb'):
            return layers[0].self_attn.rotary_emb
    raise AttributeError('Cannot find rotary_emb module on language_model')


# ── RoPE math ──────────────────────────────────────────────────────────────────

def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb_1d(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    if cos.dim() == 3 and x.dim() == 4:
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
    return (x * cos) + (rotate_half(x) * sin)


@torch.inference_mode()
def compute_cos_sin_for_positions(
    llm: nn.Module,
    seq_len: int,
    position_ids_1d: torch.Tensor,
    dtype: torch.dtype,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build per-position cos/sin tensors for the given position IDs.

    Returns [1, N, head_dim] tensors matching transformers ≥4.50 rotary API.
    """
    rotary_emb = _get_rotary_module(llm)
    config = llm.config if hasattr(llm, 'config') else llm.model.config
    hidden_size = getattr(config, 'hidden_size', 4096)

    position_ids = position_ids_1d.view(1, -1).to(device)
    # x is only used for dtype/device; shape [1,1,H] is sufficient.
    dummy_h = torch.zeros((1, 1, hidden_size), device=device, dtype=dtype)
    # transformers ≥4.50: forward(self, x, position_ids) → (cos, sin) [B, N, head_dim]
    cos, sin = rotary_emb(dummy_h, position_ids)
    return cos.to(dtype), sin.to(dtype)


def rotary_delta(
    cos_old: torch.Tensor, sin_old: torch.Tensor,
    cos_new: torch.Tensor, sin_new: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Incremental rotation: un-rotate by old position, re-rotate to new position."""
    # Paper correspondence -- Sec. 3.4 (RoPE correction).
    # Compose the inverse old-position rotation with the new-position rotation;
    # the resulting delta is applied only to surviving Key cache entries.
    cos_delta = cos_new * cos_old + sin_new * sin_old
    sin_delta = sin_new * cos_old - cos_new * sin_old
    return cos_delta, sin_delta


@torch.inference_mode()
def apply_rotary_delta_to_keys_only(
    key_states: torch.Tensor,
    cos_delta: torch.Tensor,
    sin_delta: torch.Tensor,
) -> torch.Tensor:
    return apply_rotary_pos_emb_1d(key_states, cos_delta, sin_delta)
