"""3D M-RoPE helpers for Qwen3-VL KV-cache reindexing and position compaction.

Qwen3-VL uses multimodal 3D RoPE with mrope_interleaved=true and a section
split such as mrope_section=[24, 20, 20] (Qwen3-VL-8B-Instruct).  Qwen3's
rotary embedding module already applies the interleaved M-RoPE routing before
returning cos/sin, so cache compaction only needs to:
  1. Compact surviving 3D positions old_pos -> new_pos while preserving
     each frame's 2D (h, w) spatial offsets and rolling st_idx layout.
  2. Compute old/new cos/sin with the official rotary module.
  3. Apply the incremental rotary_delta to surviving Key tensors.
"""
from __future__ import annotations

from typing import Tuple

import torch
from transformers import DynamicCache


try:
    from transformers.models.qwen3_vl.modeling_qwen3_vl import rotate_half
except Exception:  # pragma: no cover
    def rotate_half(x: torch.Tensor) -> torch.Tensor:
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2 :]
        return torch.cat((-x2, x1), dim=-1)


def get_cache_seq_len(past_key_values) -> int:
    if past_key_values is None:
        return 0
    if isinstance(past_key_values, DynamicCache):
        return past_key_values.get_seq_length()
    return past_key_values[0][0].shape[2]


def contiguous_kv(past_key_values):
    new_legacy = []
    for (k_layer, v_layer) in past_key_values:
        new_legacy.append((k_layer.contiguous(), v_layer.contiguous()))
    return new_legacy


def _get_rotary_module(llm) -> torch.nn.Module:
    if hasattr(llm, "rotary_emb"):
        return llm.rotary_emb
    if hasattr(llm, "model") and hasattr(llm.model, "rotary_emb"):
        return llm.model.rotary_emb
    if hasattr(llm, "language_model") and hasattr(llm.language_model, "rotary_emb"):
        return llm.language_model.rotary_emb
    if (
        hasattr(llm, "model")
        and hasattr(llm.model, "language_model")
        and hasattr(llm.model.language_model, "rotary_emb")
    ):
        return llm.model.language_model.rotary_emb
    if hasattr(llm, "layers") and len(llm.layers) > 0:
        attn = getattr(llm.layers[0], "self_attn", None)
        if attn is not None and hasattr(attn, "rotary_emb"):
            return attn.rotary_emb
    if hasattr(llm, "model") and hasattr(llm.model, "layers") and len(llm.model.layers) > 0:
        attn = getattr(llm.model.layers[0], "self_attn", None)
        if attn is not None and hasattr(attn, "rotary_emb"):
            return attn.rotary_emb
    raise AttributeError("Cannot find rotary_emb on Qwen3-VL language model")


def _rope_scaling_dict(cfg) -> dict:
    text_cfg = getattr(cfg, "text_config", None)
    if text_cfg is not None and getattr(text_cfg, "rope_scaling", None):
        return text_cfg.rope_scaling
    rope_scaling = getattr(cfg, "rope_scaling", None)
    if isinstance(rope_scaling, dict):
        return rope_scaling
    return {}


def _get_mrope_section(llm) -> Tuple[int, int, int]:
    cfg = getattr(llm, "config", None)
    sec = _rope_scaling_dict(cfg).get("mrope_section") if cfg is not None else None
    if isinstance(sec, (list, tuple)) and len(sec) == 3:
        return tuple(int(x) for x in sec)
    # Qwen3-VL-8B-Instruct default from config.json.
    return (24, 20, 20)


def _get_mrope_interleaved(llm) -> bool:
    cfg = getattr(llm, "config", None)
    return bool(_rope_scaling_dict(cfg).get("mrope_interleaved", False)) if cfg is not None else True


@torch.inference_mode()
def compact_qwen3_positions_3d(old_pos: torch.Tensor) -> torch.Tensor:
    """Compact 3D M-RoPE positions [3, N] by eliminating gaps from evicted tokens.

    In Qwen3-VL's native layout (get_rope_index):
      * Text tokens and appended slots have T == H == W, advancing by 1.
      * Each vision frame block shares a constant rolling anchor T = st_idx
        with local 2D coordinates dh = H - T >= 0, dw = W - T >= 0, and
        the next block starts at max(T, H, W) + 1.

    Grouping consecutive surviving tokens with equal T recovers every
    surviving text token and vision frame block, then repacks them contiguously
    from 0 while preserving intra-frame 2D (dh, dw) spatial geometry.
    """
    if old_pos.dim() != 2 or old_pos.shape[0] != 3:
        raise ValueError(f"Expected old_pos of shape [3, N], got {tuple(old_pos.shape)}")
    n = old_pos.shape[1]
    if n == 0:
        return old_pos.clone()

    device = old_pos.device
    dtype = old_pos.dtype
    t_old, h_old, w_old = old_pos[0], old_pos[1], old_pos[2]

    # Identify contiguous blocks sharing the same temporal anchor t_old.
    is_new = torch.ones(n, dtype=torch.bool, device=device)
    if n > 1:
        is_new[1:] = t_old[1:] != t_old[:-1]
    group_id = torch.cumsum(is_new, dim=0) - 1
    num_groups = int(group_id[-1].item()) + 1

    dh = (h_old - t_old).clamp_min(0)
    dw = (w_old - t_old).clamp_min(0)
    local_max = torch.maximum(dh, dw)

    group_max = torch.zeros(num_groups, dtype=dtype, device=device)
    group_max.scatter_reduce_(0, group_id, local_max, reduce="amax", include_self=True)
    group_span = group_max + 1

    group_starts = torch.zeros(num_groups, dtype=dtype, device=device)
    if num_groups > 1:
        group_starts[1:] = torch.cumsum(group_span[:-1], dim=0)

    t_new = group_starts[group_id]
    h_new = t_new + dh
    w_new = t_new + dw
    return torch.stack([t_new, h_new, w_new], dim=0)


@torch.inference_mode()
def compute_cos_sin_for_positions(
    llm,
    seq_len: int,
    position_ids_3d: torch.Tensor,
    dtype: torch.dtype,
    device: torch.device,
    *,
    unscale: bool = False,
):
    """Compute cos/sin for Qwen3-VL 3D M-RoPE positions.

    Args:
        unscale: If True and rotary_emb.attention_scaling != 1.0, divide
            out the attention scaling factor so cos^2 + sin^2 == 1 for
            exact rotary_delta composition.
    """
    rotary_emb = _get_rotary_module(llm)

    if position_ids_3d.dim() == 2:
        position_ids_3d = position_ids_3d.unsqueeze(1)

    pos = position_ids_3d.to(device)
    # Qwen3VLTextRotaryEmbedding.forward only reads x.device and x.dtype.
    dummy_h = torch.empty((1, 1, 1), device=device, dtype=dtype)
    cos, sin = rotary_emb(dummy_h, pos)
    if unscale:
        scale = float(getattr(rotary_emb, "attention_scaling", 1.0))
        if scale != 1.0 and scale != 0.0:
            cos = cos / scale
            sin = sin / scale
    return cos.to(dtype), sin.to(dtype)


def rotary_delta(cos_old, sin_old, cos_new, sin_new):
    """Incremental rotation: un-rotate by old 3D position, re-rotate to new 3D position."""
    # Paper correspondence -- Sec. 3.4 (RoPE correction).
    cos_delta = cos_new * cos_old + sin_new * sin_old
    sin_delta = sin_new * cos_old - cos_new * sin_old
    return cos_delta, sin_delta


@torch.inference_mode()
def apply_rotary_delta_to_keys_only(
    key_states: torch.Tensor,
    cos_delta: torch.Tensor,
    sin_delta: torch.Tensor,
    mrope_section=None,
    *,
    interleaved: bool | None = None,
) -> torch.Tensor:
    """Apply pre-routed Qwen3-VL rotary delta directly to Key states [B, H_kv, N, D]."""
    # Qwen3VLTextRotaryEmbedding.forward already applies interleaved M-RoPE
    # before returning cos/sin, so standard channel-wise rotation is exact.
    cos = cos_delta.unsqueeze(1)
    sin = sin_delta.unsqueeze(1)
    return (key_states * cos) + (rotate_half(key_states) * sin)


def get_qwen3_vl_position_ids(
    video_grid_thw,
    seq_len: int,
    offset: int = 0,
    spatial_merge_size: int = 2,
    vision_config=None,
    sample_fps: float = 1.0,
) -> torch.Tensor:
    """Build [3, seq_len] temporal/height/width position ids for Qwen3-VL video tokens."""
    t, h, w = [int(x) for x in video_grid_thw]
    if vision_config is not None:
        spatial_merge_size = int(getattr(vision_config, "spatial_merge_size", spatial_merge_size))
    llm_grid_t = t
    llm_grid_h = h // spatial_merge_size
    llm_grid_w = w // spatial_merge_size

    if llm_grid_t * llm_grid_h * llm_grid_w != seq_len:
        if t * h * w == seq_len:
            llm_grid_t, llm_grid_h, llm_grid_w = t, h, w
        else:
            print(
                f"Warning: Qwen3-VL grid {t}x{h}x{w} "
                f"(merged: {llm_grid_t}x{llm_grid_h}x{llm_grid_w}) "
                f"does not match seq_len {seq_len}"
            )

    t_range = torch.arange(llm_grid_t, dtype=torch.float32).view(-1, 1)
    t_index = t_range.expand(-1, llm_grid_h * llm_grid_w).flatten() + offset
    h_index = torch.arange(llm_grid_h, dtype=torch.float32).view(1, -1, 1).expand(llm_grid_t, -1, llm_grid_w).flatten() + offset
    w_index = torch.arange(llm_grid_w, dtype=torch.float32).view(1, 1, -1).expand(llm_grid_t, llm_grid_h, -1).flatten() + offset
    return torch.stack([t_index, h_index, w_index])
