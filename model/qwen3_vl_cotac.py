"""Qwen3-VL adapter for the shared CoTAC KV manager.

Exposes the
exact same model interface the CoTAC KV stack expects (``_cotac_prefill_tokens``,
``_cotac_compact_kv``, ``_cotac_append_kv_slot``, ``_cotac_ensure_uniform_kv_cache``,
``_compute_attention_scores_manually``, ``encode_init_prompt``,
``encode_cotac_video_chunk_with_manager``, ``question_answering``) so the shared
``kv_cache`` / ``pruning`` modules and ``eval/qwen_cotac.py`` evaluator work
unchanged.

Qwen3-VL architectural details handled here:
  * Vision tower: Qwen3-VL has no window attention; ``self.visual(pixel, grid)``
    returns ``(merged_features, deepstack_feature_lists)``. We use the merged
    features as the per-frame visual tokens and ignore the deepstack features
    (CoTAC prefills visual tokens as ordinary embeddings; deepstack injection has
    no place in the per-frame KV-pruning path). Token importance uses the
    merged-feature L2 norm.
  * Text rotary: Qwen3-VL's ``Qwen3VLTextRotaryEmbedding.forward`` already applies
    the interleaved M-RoPE sectioning and returns combined ``cos/sin``, so the
    standard ``apply_rotary_pos_emb`` is used (not the section-aware variant).
  * Attention: Qwen3 applies per-head RMSNorm (``q_norm``/``k_norm``) to query and
    key states before RoPE — replicated in the manual attention-scoring path.

``self.kv_cache`` is kept as a legacy list of
``(k, v)`` tuples so the shared ``kv_ops`` snapshot/append primitives work.
"""
from __future__ import annotations

import os
import re
import time

import torch
import torch.nn.functional as F
from logzero import logger
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration, DynamicCache
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    apply_rotary_pos_emb,
)

from kv_cache.qwen3_reindex_3d import (
    contiguous_kv,
    _get_mrope_section,
    compact_qwen3_positions_3d,
    compute_cos_sin_for_positions,
    rotary_delta,
    apply_rotary_delta_to_keys_only,
)


class QwenCoTACMixin:
    kv_cache = None

    def __init__(self, processor, init_prompt_ids, kv_size):
        self.processor = processor
        self.init_prompt_ids = init_prompt_ids
        self.kv_size = kv_size
        self.last_encoded_frames = 0
        self.visual_start_idx = 14
        self.conv_history = []

    def clear_cache(self):
        self.kv_cache = None
        self.conv_history = []
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()

    def get_prompt(self, query, mc=False):
        prompt = f"\n{query}<|im_end|><|im_start|>assistant\n"
        if mc:
            prompt += "Best option: ("
        return prompt

    def get_gpu_memory_usage_gb(self):
        return torch.cuda.max_memory_allocated() / (1024**3)


class QwenVL3CoTAC(Qwen3VLForConditionalGeneration, QwenCoTACMixin):
    """Qwen3-VL adapter for the shared CoTAC KV manager.

    Uses Qwen3-VL 3D M-RoPE positions when writing selected visual tokens.
    """

    def __init__(self, config, processor, init_prompt_ids, kv_size, streaming=True, sample_fps=1):
        QwenCoTACMixin.__init__(self, processor, init_prompt_ids, kv_size)
        self.streaming = streaming
        self.sample_fps = sample_fps

        text_cfg = getattr(config, "text_config", config)
        num_layers = getattr(text_cfg, "num_hidden_layers", 36)
        self.num_layers = num_layers

        self.short_term_ratio = 0.3
        self.long_term_ratio = 0.3
        self.short_term_threshold = int(self.num_layers * self.short_term_ratio)
        self.long_term_threshold = int(self.num_layers * (1 - self.long_term_ratio))

        self._position_ids_cache = [None for _ in range(num_layers)]
        self._layer_position_ids = {}
        self._hook_handles = []
        self.total_processed_frames = 0

        # Native-resolution mode: run CoTAC token selection on Qwen3-VL's native
        # merged-patch grid instead of resampling every frame to the fixed
        # 14×14 (196-token) CoTAC grid. Off by default (preserves the validated
        # 196-token path; LLaVA's separate downsampling path is untouched).
        self.native_res = os.environ.get("COTAC_QWEN_NATIVE_RES", "0") == "1"
        # Frame decode size hint honoured by QwenCoTACEvaluator._decode_frames:
        # None => decode at native resolution (processor smart-resizes).
        self.cotac_decode_size = None if self.native_res else (384, 384)
        # Grid width used to decode a flat spatial_pos into (h, w) for M-RoPE.
        # 14 for the fixed CoTAC grid; set per-frame to the native merged width
        # in native_res mode.
        self._cotac_grid_w = 14

        self._mrope_section = _get_mrope_section(self)
        self._register_forward_hooks()

    # ── language model handle ────────────────────────────────────────────────
    @property
    def _lm(self):
        """The Qwen3-VL text model (``self.language_model`` property forwards here)."""
        return self.language_model

    def _ensure_dynamic_cache(self):
        if self.kv_cache is None:
            return
        if not isinstance(self.kv_cache, DynamicCache):
            self.kv_cache = DynamicCache.from_legacy_cache(self.kv_cache)

    def _register_forward_hooks(self):
        def make_hook(layer_idx):
            def hook(module, args, kwargs):
                if layer_idx in self._layer_position_ids:
                    kwargs['position_ids'] = self._layer_position_ids[layer_idx]
                return args, kwargs
            return hook

        for layer_idx, layer in enumerate(self._lm.layers):
            handle = layer.register_forward_pre_hook(make_hook(layer_idx), with_kwargs=True)
            self._hook_handles.append(handle)

    def _clear_forward_hooks(self):
        for handle in self._hook_handles:
            handle.remove()
        self._hook_handles = []

    def _append_position_ids_layer(self, layer_idx: int, start_per_dim: list, length: int):
        device = self.device
        new_pos = torch.zeros((3, length), device=device, dtype=torch.float32)
        for dim in range(3):
            new_pos[dim, :] = torch.arange(
                start_per_dim[dim], start_per_dim[dim] + length, device=device, dtype=torch.float32
            )
        if self._position_ids_cache[layer_idx] is None:
            self._position_ids_cache[layer_idx] = new_pos
        else:
            self._position_ids_cache[layer_idx] = torch.cat(
                [self._position_ids_cache[layer_idx], new_pos], dim=1
            )

    def _append_position_ids_layer_explicit(self, layer_idx: int, new_pos: torch.Tensor):
        if self._position_ids_cache[layer_idx] is None:
            self._position_ids_cache[layer_idx] = new_pos.to(self.device)
        else:
            self._position_ids_cache[layer_idx] = torch.cat(
                [self._position_ids_cache[layer_idx], new_pos.to(self.device)], dim=1
            )

    def _get_cache_seq_len_per_layer(self) -> list:
        if self.kv_cache is None:
            return [0] * self.num_layers
        lengths = []
        for layer_idx in range(len(self.kv_cache)):
            k_layer, _ = self.kv_cache[layer_idx]
            lengths.append(k_layer.shape[2])
        return lengths

    def _get_next_global_offset_per_layer(self) -> list:
        offsets = []
        for layer_idx in range(self.num_layers):
            if (layer_idx < len(self._position_ids_cache) and
                self._position_ids_cache[layer_idx] is not None and
                self._position_ids_cache[layer_idx].numel() > 0):
                cache = self._position_ids_cache[layer_idx]
                global_max = cache.max().item()
                offsets.append(int(global_max) + 1)
            else:
                offsets.append(0)
        return offsets

    def _build_position_ids_3d_for_text(self, global_offset: int, q_len: int, batch: int) -> torch.Tensor:
        """[3, batch, q_len] — text tokens use identical position across all 3 dims."""
        pos_1d = torch.arange(global_offset, global_offset + q_len, device=self.device, dtype=torch.float32)
        pos_2d = pos_1d.unsqueeze(0).expand(batch, -1)
        pos_3d = pos_2d.unsqueeze(0).expand(3, -1, -1).clone()
        return pos_3d

    def _build_position_ids_3d_for_vision(self, grid_pos_ids: torch.Tensor, batch: int) -> torch.Tensor:
        """[3, batch, q_len] — vision tokens use grid-based 3D positions."""
        pos_3d = grid_pos_ids.unsqueeze(1).expand(3, batch, -1).clone()
        return pos_3d

    def _cotac_make_prefill_positions(
        self,
        q_len: int,
        global_offset: int,
        spatial_positions: list[int] | None = None,
        frame_idx: int | None = None,
    ) -> torch.Tensor:
        if spatial_positions is None or len(spatial_positions) != q_len:
            pos = torch.arange(global_offset, global_offset + q_len, device=self.device, dtype=torch.float32)
            return pos.unsqueeze(0).expand(3, -1).clone()

        # Decode the flat spatial index into (h, w) for the M-RoPE height/width
        # dimensions. grid_w is 14 for the fixed CoTAC grid, or the native merged
        # grid width in native_res mode.
        grid_w = getattr(self, "_cotac_grid_w", 14)
        sp = torch.as_tensor(spatial_positions, device=self.device, dtype=torch.float32)
        h = torch.div(sp, grid_w, rounding_mode="floor")
        w = torch.remainder(sp, grid_w)
        # NATIVE Qwen3-VL layout (modeling_qwen3_vl.get_rope_index L997-1005):
        #   stack([t_index=0, h, w]) + st_idx,  st_idx = prev content max + 1
        # i.e. a ROLLING anchor per vision block and a CONSTANT-0 temporal
        # coord ("we use timestamps to encode the temporal information").
        # Each frame block therefore occupies a position range strictly AFTER
        # the timestamp text that precedes it, and the whole stream
        # [ts-text][frame][ts-text][frame]... is one monotonically increasing
        # position flow -- ordering carries the frame sequence, the "<X.Xs
        # seconds>" text carries wall-clock time. The previous port anchored
        # every frame at the FIXED visual_start_idx with t = base + seconds:
        # that collapsed all frames onto one overlapping h/w range (killing
        # the ordering signal Qwen3 was trained on) and injected a moving t
        # coordinate that never occurs in Qwen3 training (native t is 0).
        # global_offset here is already the caller's per-layer max+1, which
        # is exactly the native st_idx semantics. frame_idx is intentionally
        # unused: time lives in the timestamp text, as trained.
        base = float(global_offset)
        t = torch.zeros_like(sp)
        local = torch.stack([t, h, w], dim=0)
        return local + base

    @torch.inference_mode()
    def _cotac_ensure_uniform_kv_cache(self, state=None) -> int:
        if self.kv_cache is None:
            return 0
        legacy = self.kv_cache.to_legacy_cache() if isinstance(self.kv_cache, DynamicCache) else self.kv_cache
        legacy = contiguous_kv(legacy)
        self.kv_cache = legacy
        lens = [kv[0].shape[2] for kv in legacy]
        min_len = min(lens)
        if min_len != max(lens):
            logger.warning(f"[qwen3-cotac] layer length mismatch; truncating to {min_len}")
            for i, (k, v) in enumerate(legacy):
                legacy[i] = (k[:, :, :min_len, :].contiguous(), v[:, :, :min_len, :].contiguous())
            if state is not None:
                for k in [k for k in state.token_meta if k >= min_len]:
                    state.token_meta.pop(k, None)

        for i in range(self.num_layers):
            cache = self._position_ids_cache[i]
            if cache is None:
                pos = torch.arange(min_len, device=self.device, dtype=torch.float32)
                self._position_ids_cache[i] = pos.unsqueeze(0).expand(3, -1).clone()
            elif cache.shape[-1] > min_len:
                self._position_ids_cache[i] = cache[:, :min_len].contiguous()
            elif cache.shape[-1] < min_len:
                start = int(cache.max().item()) + 1 if cache.numel() else 0
                add = torch.arange(start, start + (min_len - cache.shape[-1]), device=self.device, dtype=torch.float32)
                add = add.unsqueeze(0).expand(3, -1).clone()
                self._position_ids_cache[i] = torch.cat([cache, add], dim=1).contiguous()
        return min_len

    @torch.inference_mode()
    def _cotac_prefill_tokens(
        self,
        embeds: torch.Tensor,
        spatial_positions: list[int] | None = None,
        frame_idx: int | None = None,
    ) -> list[int]:
        self._cotac_ensure_uniform_kv_cache()
        old_len = self.kv_cache[0][0].shape[2] if self.kv_cache else 0
        embeds = embeds.to(self.device, self.dtype)
        q_len = embeds.shape[0]
        batch = 1
        offsets = self._get_next_global_offset_per_layer()

        self._layer_position_ids.clear()
        for layer_idx in range(self.num_layers):
            local_pos = self._cotac_make_prefill_positions(
                q_len, offsets[layer_idx], spatial_positions, frame_idx
            )
            self._layer_position_ids[layer_idx] = self._build_position_ids_3d_for_vision(local_pos, batch)

        default_pos = self._build_position_ids_3d_for_vision(
            self._cotac_make_prefill_positions(q_len, offsets[0], spatial_positions, frame_idx),
            batch,
        )
        past_kv = (
            DynamicCache.from_legacy_cache(self.kv_cache)
            if isinstance(self.kv_cache, list)
            else self.kv_cache
        )
        # DeepStack injection: add this frame's multi-level ViT features to the
        # visual tokens at LLM layers 0..2 (Qwen3VLTextModel._deepstack_process).
        # pending = list of 3 [N_native, D_lm]; select the rows for the tokens
        # actually prefilled (spatial_positions index the native grid, the same
        # space the deepstack features live in). Only visual prefills set
        # spatial_positions, so text/delimiter prefills skip this.
        ds_kwargs = {}
        pending = getattr(self, "_cotac_pending_deepstack", None)
        if (pending is not None and spatial_positions is not None
                and len(spatial_positions) == q_len and q_len > 0):
            sp_idx = torch.as_tensor(spatial_positions, device=self.device, dtype=torch.long)
            if 0 <= int(sp_idx.min()) and int(sp_idx.max()) < int(pending[0].shape[0]):
                ds_kwargs = dict(
                    visual_pos_masks=torch.ones((batch, q_len), dtype=torch.bool, device=self.device),
                    deepstack_visual_embeds=[ds.index_select(0, sp_idx).to(self.device, embeds.dtype)
                                             for ds in pending],
                )
        out = self._lm(
            inputs_embeds=embeds.unsqueeze(0),
            past_key_values=past_kv,
            use_cache=True,
            return_dict=True,
            position_ids=default_pos,
            **ds_kwargs,
        )
        out_cache = out.past_key_values
        if isinstance(out_cache, DynamicCache):
            out_cache = out_cache.to_legacy_cache()
        self.kv_cache = contiguous_kv(out_cache)

        for layer_idx in range(self.num_layers):
            pos = self._cotac_make_prefill_positions(q_len, offsets[layer_idx], spatial_positions, frame_idx)
            self._append_position_ids_layer_explicit(layer_idx, pos)
        self._layer_position_ids.clear()
        return list(range(old_len, old_len + q_len))

    @torch.inference_mode()
    def _cotac_compact_kv(self, keep_indices: list[int]) -> None:
        """Compact KV cache to keep_indices with 3D M-RoPE position compression.

        Mirrors LLaVA's kv_cache/kv_ops.py::_compact_kv: surviving tokens are
        not merely index-sliced — their 3D M-RoPE positions are compacted to
        eliminate gaps from evicted frames/tokens (preserving intra-frame 2D
        (h, w) geometry), and surviving Key tensors are re-rotated from old
        positions to new positions via rotary_delta.

        By default positions are compacted on every eviction so position IDs
        remain bounded regardless of max_position_embeddings. Set
        COTAC_QWEN3_ROPE_COMPACT=threshold to defer compaction until
        max_pos > max_position_embeddings - 1024 (LLaVA streaming heuristic).
        """
        self._cotac_ensure_uniform_kv_cache()
        if self.kv_cache is None:
            return

        compact_mode = os.environ.get("COTAC_QWEN3_ROPE_COMPACT", "always").strip().lower()
        if compact_mode == "threshold" and self.streaming:
            text_cfg = getattr(self.config, "text_config", self.config)
            max_pos_limit = getattr(text_cfg, "max_position_embeddings", 262144)
            compact_threshold = max_pos_limit - 1024
            _maxes = [
                cache.max()
                for cache in self._position_ids_cache
                if cache is not None and cache.numel() > 0
            ]
            current_max_pos = int(torch.stack(_maxes).max().item()) if _maxes else 0
            should_compact = current_max_pos > compact_threshold
        elif compact_mode in ("0", "off", "false", "none"):
            should_compact = False
        else:
            should_compact = True

        keep = torch.as_tensor(keep_indices, device=self.device, dtype=torch.long)
        new_kv_cache = []

        # Cache layer-0 rotary delta: in CoTAC all layers share identical
        # position layouts, avoiding redundant cos/sin computation across layers.
        cached_old_pos = None
        cached_new_pos = None
        cached_delta = None  # (cos_d_fp32, sin_d_fp32) on self.device, or None if unchanged

        for layer_idx, (k_layer, v_layer) in enumerate(self.kv_cache):
            seq_len = k_layer.shape[2]
            layer_keep = keep[(keep >= 0) & (keep < seq_len)].to(k_layer.device)
            if layer_keep.numel() == 0:
                layer_keep = torch.zeros(1, device=k_layer.device, dtype=torch.long)

            k_new = torch.index_select(k_layer, 2, layer_keep)
            v_new = torch.index_select(v_layer, 2, layer_keep)

            pos_cache = self._position_ids_cache[layer_idx]
            if pos_cache is None or pos_cache.shape[-1] != seq_len:
                pos = torch.arange(seq_len, device=self.device, dtype=torch.float32)
                pos_cache = pos.unsqueeze(0).expand(3, -1).clone()
            old_pos = torch.index_select(
                pos_cache.to(self.device),
                1,
                layer_keep.to(self.device),
            )

            if should_compact:
                if cached_old_pos is not None and torch.equal(old_pos, cached_old_pos):
                    new_pos = cached_new_pos
                    delta = cached_delta
                else:
                    new_pos = compact_qwen3_positions_3d(old_pos)
                    if torch.equal(new_pos, old_pos):
                        delta = None
                    else:
                        n_kept = old_pos.shape[1]
                        cos_old, sin_old = compute_cos_sin_for_positions(
                            self, n_kept, old_pos, torch.float32, self.device, unscale=True
                        )
                        cos_new, sin_new = compute_cos_sin_for_positions(
                            self, n_kept, new_pos, torch.float32, self.device, unscale=True
                        )
                        delta = rotary_delta(cos_old, sin_old, cos_new, sin_new)
                    if cached_old_pos is None:
                        cached_old_pos = old_pos
                        cached_new_pos = new_pos
                        cached_delta = delta

                if delta is not None:
                    cos_d = delta[0].to(device=k_new.device, dtype=k_new.dtype)
                    sin_d = delta[1].to(device=k_new.device, dtype=k_new.dtype)
                    k_new = apply_rotary_delta_to_keys_only(
                        k_new, cos_d, sin_d, self._mrope_section
                    )
            else:
                new_pos = old_pos

            new_kv_cache.append((k_new.contiguous(), v_new.contiguous()))
            self._position_ids_cache[layer_idx] = new_pos.contiguous()

        self.kv_cache = new_kv_cache
        self._cotac_ensure_uniform_kv_cache()

    @torch.inference_mode()
    def _cotac_append_kv_slot(self, pooled_ks: list, pooled_vs: list) -> int:
        self._cotac_ensure_uniform_kv_cache()
        new_idx = self.kv_cache[0][0].shape[2]
        for layer_idx in range(self.num_layers):
            k_layer, v_layer = self.kv_cache[layer_idx]
            self.kv_cache[layer_idx] = (
                torch.cat([k_layer, pooled_ks[layer_idx].to(k_layer.device, k_layer.dtype)], dim=2).contiguous(),
                torch.cat([v_layer, pooled_vs[layer_idx].to(v_layer.device, v_layer.dtype)], dim=2).contiguous(),
            )
            offset = self._get_next_global_offset_per_layer()[layer_idx]
            pos = torch.tensor([[offset], [offset], [offset]], device=self.device, dtype=torch.float32)
            self._append_position_ids_layer_explicit(layer_idx, pos)
        return new_idx

    @torch.inference_mode()
    def encode_init_prompt(self):
        if not isinstance(self.init_prompt_ids, torch.Tensor):
            self.init_prompt_ids = torch.as_tensor(self.init_prompt_ids, device=self.device)

        seq_len = self.init_prompt_ids.shape[-1]
        pos_1d = torch.arange(seq_len, device=self.device, dtype=torch.float32)
        position_ids_3d = pos_1d.unsqueeze(0).unsqueeze(0).expand(3, 1, -1).clone()

        output = self._lm(
            input_ids=self.init_prompt_ids,
            use_cache=True,
            return_dict=True,
            position_ids=position_ids_3d,
        )
        out_cache = output.past_key_values
        if isinstance(out_cache, DynamicCache):
            out_cache = out_cache.to_legacy_cache()
        self.kv_cache = contiguous_kv(out_cache)
        self.visual_start_idx = self.kv_cache[0][0].shape[2]

        self.total_processed_frames = 0

        curr_lens = self._get_cache_seq_len_per_layer()
        for layer_idx in range(self.num_layers):
            pos = torch.arange(curr_lens[layer_idx], device=self.device, dtype=torch.float32)
            self._position_ids_cache[layer_idx] = pos.unsqueeze(0).expand(3, -1).clone()

    # ── Vision front-end ─────────────────────────────────────────────────────
    def _qwen3_vision_attention_importance(
        self,
        hidden_states: torch.Tensor,
        attn,
        cu_seqlens: torch.Tensor,
        position_embeddings,
    ) -> torch.Tensor:
        """Per-patch importance = mean-over-heads, sum-over-queries of the last
        ViT block's attention (mirrors the Qwen2.5 adapter). Qwen3-VL has no
        window attention, so a single (q,k) softmax over each cu_seqlens segment
        suffices."""
        from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb_vision
        seq_length = hidden_states.shape[0]
        query_states, key_states, _ = (
            attn.qkv(hidden_states)
            .reshape(seq_length, 3, attn.num_heads, -1)
            .permute(1, 0, 2, 3)
            .unbind(0)
        )
        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb_vision(query_states, key_states, cos, sin)

        importance = torch.zeros(seq_length, device=hidden_states.device, dtype=torch.float32)
        cu = cu_seqlens.to(device=hidden_states.device, dtype=torch.long)
        for start, end in zip(cu[:-1].tolist(), cu[1:].tolist()):
            if end <= start:
                continue
            q = query_states[start:end].float()
            k = key_states[start:end].float()
            attn_scores = torch.einsum("qhd,khd->hqk", q, k) * attn.scaling
            attn_probs = F.softmax(attn_scores, dim=-1, dtype=torch.float32)
            importance[start:end] = attn_probs.mean(dim=0).sum(dim=0)
        return importance.to(hidden_states.dtype)

    @torch.inference_mode()
    def _qwen3_visual_features_and_importance(self, pixel_values, grid_thw,
                                              want_deepstack: bool = False):
        """Run the Qwen3-VL vision tower manually (replicating
        Qwen3VLVisionModel.forward) so we can read the last block's attention for
        ViT attention-based token importance — matching the Qwen2.5 adapter
        instead of the cruder feature L2-norm.

        Returns (features, importances[, deepstack_lists]) as length-N tuples of
        ([N_merged, D_lm], [N_merged]). When ``want_deepstack`` is set, also
        returns a length-N tuple where each entry is the list of per-deepstack
        merged features ([N_merged, D_lm]) for that frame, aligned 1:1 with
        ``features`` token order (for DeepStack injection at prefill).
        """
        vision = self.visual
        grid_thw = grid_thw.to(pixel_values.device)
        vis_dtype = next(vision.parameters()).dtype

        hidden_states = vision.patch_embed(pixel_values.type(vis_dtype))
        pos_embeds = vision.fast_pos_embed_interpolate(grid_thw)
        hidden_states = hidden_states + pos_embeds

        rotary_pos_emb = vision.rot_pos_emb(grid_thw)
        seq_len, _ = hidden_states.size()
        hidden_states = hidden_states.reshape(seq_len, -1)
        rotary_pos_emb = rotary_pos_emb.reshape(seq_len, -1)
        emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
        position_embeddings = (emb.cos(), emb.sin())

        cu_seqlens = torch.repeat_interleave(
            grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0]
        ).cumsum(dim=0, dtype=torch.int32)
        cu_seqlens = F.pad(cu_seqlens, (1, 0), value=0)

        deepstack_indexes = list(getattr(vision, "deepstack_visual_indexes", []) or [])
        last_layer_idx = len(vision.blocks) - 1
        patch_importance = None
        deepstack_features = []
        for layer_num, blk in enumerate(vision.blocks):
            if layer_num == last_layer_idx:
                patch_importance = self._qwen3_vision_attention_importance(
                    blk.norm1(hidden_states), blk.attn, cu_seqlens, position_embeddings,
                )
            hidden_states = blk(
                hidden_states,
                cu_seqlens=cu_seqlens,
                position_embeddings=position_embeddings,
            )
            if want_deepstack and layer_num in deepstack_indexes:
                ds = vision.deepstack_merger_list[deepstack_indexes.index(layer_num)](hidden_states)
                deepstack_features.append(ds)

        hidden_states = vision.merger(hidden_states)
        # hidden_states: [num_merged_tokens, out_hidden_size]

        merge_size = int(getattr(vision, "spatial_merge_size",
                                 getattr(vision.config, "spatial_merge_size", 2)))
        merge_unit = merge_size * merge_size
        if patch_importance is None:
            token_importance = hidden_states.float().norm(dim=-1)
        else:
            # last-block attention is per-patch (pre-merge); pool each
            # merge_unit block of patches to one merged-token score.
            token_importance = patch_importance.float().reshape(
                seq_len // merge_unit, merge_unit).mean(dim=1)

        split_sizes = (grid_thw.cpu().prod(-1) // merge_unit).tolist()
        features = torch.split(hidden_states, split_sizes)
        importances = torch.split(token_importance, split_sizes)
        if not want_deepstack:
            return features, importances
        # Split each deepstack tensor per frame, then regroup as one list/frame.
        ds_split = [torch.split(ds, split_sizes) for ds in deepstack_features]
        deepstack_lists = [[ds_split[d][f] for d in range(len(ds_split))]
                           for f in range(len(split_sizes))]
        return features, importances, deepstack_lists

    def _compute_attention_scores_manually(self, input_ids, past_key_values):
        """Return per-layer query-to-cache attention weights for CoTAC scoring.

        Qwen3-VL adapter for kv_cache.importance: computes attention from a
        pseudo-query to the current video KV cache. Applies Qwen3 per-head
        q_norm/k_norm and the (already interleaved) M-RoPE cos/sin. Does not
        prune anything.
        """
        self._cotac_ensure_uniform_kv_cache()
        past_key_values = self.kv_cache if past_key_values is None else past_key_values
        if isinstance(past_key_values, DynamicCache):
            past_key_values = contiguous_kv(past_key_values.to_legacy_cache())

        device = self.device
        input_ids = input_ids.to(device)
        q_len = input_ids.shape[1]
        batch = input_ids.shape[0]

        inputs_embeds = self.get_input_embeddings()(input_ids)
        hidden_states = inputs_embeds

        text_cfg = self._lm.config
        num_heads = text_cfg.num_attention_heads
        num_key_value_heads = text_cfg.num_key_value_heads
        head_dim = getattr(text_cfg, "head_dim", text_cfg.hidden_size // num_heads)
        rotary_emb = self._lm.rotary_emb
        offsets = self._get_next_global_offset_per_layer()

        attention_weights_list = []
        for layer_idx, layer in enumerate(self._lm.layers):
            if layer_idx >= len(past_key_values):
                break
            past_k, past_v = past_key_values[layer_idx]
            layer_offset = offsets[layer_idx] if layer_idx < len(offsets) else offsets[0]
            position_ids_3d = self._build_position_ids_3d_for_text(layer_offset, q_len, batch)

            hidden_states_norm = layer.input_layernorm(hidden_states)
            attn = layer.self_attn

            hidden_shape = (batch, q_len, -1, head_dim)
            # Qwen3 applies per-head RMSNorm to q/k before RoPE.
            query_states = attn.q_norm(attn.q_proj(hidden_states_norm).view(hidden_shape)).transpose(1, 2)
            key_states = attn.k_norm(attn.k_proj(hidden_states_norm).view(hidden_shape)).transpose(1, 2)
            value_states = attn.v_proj(hidden_states_norm).view(hidden_shape).transpose(1, 2)

            dummy_h = torch.zeros((batch, q_len, text_cfg.hidden_size), device=device, dtype=hidden_states.dtype)
            cos, sin = rotary_emb(dummy_h, position_ids_3d)
            cos = cos.to(query_states.device)
            sin = sin.to(query_states.device)
            query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

            key_for_attn = torch.cat([past_k.to(key_states.device), key_states], dim=2)
            value_for_attn = torch.cat([past_v.to(value_states.device), value_states], dim=2)

            if num_key_value_heads != num_heads:
                n_rep = num_heads // num_key_value_heads
                key_for_attn = torch.repeat_interleave(key_for_attn, n_rep, dim=1)
                value_for_attn = torch.repeat_interleave(value_for_attn, n_rep, dim=1)

            attn_weights = torch.matmul(
                query_states.float(),
                key_for_attn.float().transpose(-2, -1),
            ) / (head_dim ** 0.5)
            attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
            attention_weights_list.append(attn_weights)

            attn_output = torch.matmul(attn_weights, value_for_attn)
            attn_output = attn_output.transpose(1, 2).contiguous().reshape(batch, q_len, -1)
            hidden_states = hidden_states + attn.o_proj(attn_output)
            hidden_states = hidden_states + layer.mlp(layer.post_attention_layernorm(hidden_states))

            del query_states, key_states, value_states, key_for_attn, value_for_attn, attn_weights

        return attention_weights_list

    @torch.inference_mode()
    def encode_cotac_video_chunk_with_manager(self, video_chunk, needed_info, vision_task, kv_manager):
        """Encode Qwen3-VL visual features through the shared CoTAC KV manager path."""
        if video_chunk is None or (hasattr(video_chunk, "shape") and video_chunk.shape[0] == 0):
            return
        # Keep frames as [N, H, W, 3] uint8 for the image processor path. CoTAC
        # processes one trigger frame at a time; Qwen3-VL's video path requires
        # >= temporal_patch_size frames, so each frame goes through the image
        # processor (image_grid_thw t=1) instead.
        if len(video_chunk.shape) == 4 and video_chunk.shape[1] == 3 and video_chunk.shape[-1] != 3:
            video_chunk = video_chunk.permute(0, 2, 3, 1)

        from PIL import Image

        merge = int(getattr(self.visual, "spatial_merge_size",
                            getattr(self.visual.config, "spatial_merge_size", 2)))
        want_deepstack = os.environ.get("COTAC_QWEN3_DEEPSTACK", "1") == "1"
        for i, info in enumerate(needed_info):
            gfi, frame_type, payload = info
            frame_hwc = video_chunk[i].detach().cpu().numpy().astype("uint8")
            img = Image.fromarray(frame_hwc)
            image_input = self.processor(text=[""], images=[img], return_tensors="pt")
            pixel_values = image_input["pixel_values"].to(self.device, self.dtype)
            grid_thw = image_input["image_grid_thw"]
            out = self._qwen3_visual_features_and_importance(
                pixel_values,
                grid_thw,
                want_deepstack=want_deepstack,
            )
            if want_deepstack:
                feature_chunks, importance_chunks, deepstack_lists = out
                # DeepStack features for this frame's native grid (list of 3
                # [N, D_lm], indexed by flat native position). _cotac_prefill_tokens
                # subset-selects by spatial_positions and injects at LLM layers
                # 0..2, replicating Qwen3VLTextModel._deepstack_process so visual
                # tokens keep Qwen3-VL's multi-level features (not just the merged
                # last-layer embedding). Cleared per frame so text/delimiter
                # prefills never pick it up.
                self._cotac_pending_deepstack = deepstack_lists[0]
            else:
                feature_chunks, importance_chunks = out
                self._cotac_pending_deepstack = None
            # NATIVE resolution: keep Qwen3-VL's merged-patch grid (no 196 resample).
            features = feature_chunks[0]
            importance = importance_chunks[0].float().reshape(-1)
            importance = importance / importance.mean().clamp_min(1e-6)
            N = features.shape[0]
            t_g, h_g, w_g = [int(x) for x in grid_thw[0].tolist()]
            grid_w = (w_g // merge if (h_g // merge) * (w_g // merge) == N
                      else (int(N ** 0.5) or 1))
            self._cotac_grid_w = grid_w   # _cotac_make_prefill_positions: flat pos→(h,w)

            try:
                if frame_type == "I":
                    # I-frame = full native token grid (no FLoC).
                    tokens, positions = vision_task._select_i_frame_full(
                        features, return_positions=True)
                    vision_task._reference_features_14 = features.detach()
                    kv_manager.on_i_frame(tokens, frame_idx=gfi, spatial_positions=positions)
                    continue

                # P-trigger: felz payload (red/blue/score) pooled to this video's
                # native token grid; run the SAME quadrant split as LLaVA, with the
                # per-video R-scaled budgets and Qwen3's native ViT importance.
                sta_cands, dyn_embeds, dyn_pos = vision_task._encode_p_quadrant(
                    features, None, payload, importance_27=None,
                    return_split=True, importance_grid=importance,
                )
                vision_task._reference_features_14 = features.detach()
                app_feats = (features[[int(p) for p in dyn_pos]] if dyn_pos else None)
                kv_manager.on_p_frame(sta_cands, dyn_embeds, dyn_pos,
                                      frame_idx=gfi, appearance_feats=app_feats)
            finally:
                self._cotac_pending_deepstack = None
        torch.cuda.empty_cache()

    @torch.inference_mode()
    def cotac_native_token_grid(self, frames):
        """Return (GH, GW, n_native) for ONE Qwen3 encode unit (a single frame via
        the image path). Used by the evaluator to scale CoTAC budgets by R=N/196."""
        if frames is None or (hasattr(frames, "shape") and frames.shape[0] == 0):
            return 14, 14, 196
        if len(frames.shape) == 4 and frames.shape[1] == 3 and frames.shape[-1] != 3:
            frames = frames.permute(0, 2, 3, 1)
        from PIL import Image
        img = Image.fromarray(frames[0].detach().cpu().numpy().astype("uint8"))
        gi = self.processor(text=[""], images=[img], return_tensors="pt")
        _t, h_g, w_g = [int(x) for x in gi["image_grid_thw"][0].tolist()]
        merge = int(getattr(self.visual, "spatial_merge_size",
                            getattr(self.visual.config, "spatial_merge_size", 2)))
        GH, GW = h_g // merge, w_g // merge
        return GH, GW, GH * GW

    @torch.inference_mode()
    def question_answering(self, input_text, max_new_tokens=128, temperature=0, repetition_penalty=1.1):
        device = self.device
        stop_token_ids = [self.processor.tokenizer.eos_token_id]
        im_end_id = self.processor.tokenizer.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end_id, int) and im_end_id >= 0:
            stop_token_ids.append(im_end_id)
        output_ids = []

        start_time = time.perf_counter()

        prompt = input_text['prompt']
        input_ids = self.processor.tokenizer(prompt).input_ids
        input_ids = torch.as_tensor([input_ids], device=device)

        self._ensure_dynamic_cache()
        self._cotac_ensure_uniform_kv_cache()
        past_lens_prefill = self._get_cache_seq_len_per_layer()
        global_offset_prefill = self._get_next_global_offset_per_layer()

        inputs_embeds = self.get_input_embeddings()(input_ids)
        q_len_prefill = inputs_embeds.shape[1]
        batch = inputs_embeds.shape[0]

        self._layer_position_ids.clear()
        for layer_idx in range(self.num_layers):
            position_ids_3d = self._build_position_ids_3d_for_text(global_offset_prefill[layer_idx], q_len_prefill, batch)
            self._layer_position_ids[layer_idx] = position_ids_3d

        position_ids_3d = self._build_position_ids_3d_for_text(global_offset_prefill[0], q_len_prefill, batch)
        past_key_values = DynamicCache.from_legacy_cache(self.kv_cache) if isinstance(self.kv_cache, list) else self.kv_cache

        out = self._lm(
            inputs_embeds=inputs_embeds,
            use_cache=True,
            past_key_values=past_key_values,
            position_ids=position_ids_3d,
        )
        past_key_values = out.past_key_values
        logits = self.lm_head(out.last_hidden_state)

        for layer_idx in range(self.num_layers):
            offset = global_offset_prefill[layer_idx]
            self._append_position_ids_layer(layer_idx, [offset, offset, offset], q_len_prefill)
        self._layer_position_ids.clear()

        for step in range(max_new_tokens):
            last_token_logits = logits[0, -1, :]

            if repetition_penalty != 1.0 and len(output_ids) > 0:
                for token_id in set(output_ids):
                    if last_token_logits[token_id] < 0:
                        last_token_logits[token_id] *= repetition_penalty
                    else:
                        last_token_logits[token_id] /= repetition_penalty

            if temperature == 0.0:
                _, indices = torch.topk(last_token_logits, 1)
                token = int(indices[0])
            else:
                scaled_logits = last_token_logits / temperature
                scaled_logits = torch.nan_to_num(
                    scaled_logits, nan=-float('inf'), posinf=float('inf'), neginf=-float('inf')
                )
                probs = F.softmax(scaled_logits, dim=-1)
                probs = torch.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0)
                probs_sum = probs.sum()
                if probs_sum > 0:
                    probs = probs / probs_sum
                    token = torch.multinomial(probs, num_samples=1).item()
                else:
                    _, indices = torch.topk(last_token_logits, 1)
                    token = int(indices[0])

            output_ids.append(token)

            if step == 0:
                end_time = time.perf_counter()
                logger.debug(f"TTFT: {end_time - start_time:.4f}s")

            if token in stop_token_ids:
                break

            curr_global_offset = self._get_next_global_offset_per_layer()

            self._layer_position_ids.clear()
            for layer_idx in range(self.num_layers):
                pos_step_3d = self._build_position_ids_3d_for_text(curr_global_offset[layer_idx], 1, 1)
                self._layer_position_ids[layer_idx] = pos_step_3d

            position_ids_3d = self._build_position_ids_3d_for_text(curr_global_offset[0], 1, 1)

            out = self._lm(
                input_ids=torch.as_tensor([[token]], device=device),
                use_cache=True,
                past_key_values=past_key_values,
                position_ids=position_ids_3d,
            )

            logits = self.lm_head(out.last_hidden_state)
            past_key_values = out.past_key_values

            for layer_idx in range(self.num_layers):
                offset = curr_global_offset[layer_idx]
                self._append_position_ids_layer(layer_idx, [offset, offset, offset], 1)
            self._layer_position_ids.clear()

        output = self.processor.tokenizer.decode(
            output_ids,
            skip_special_tokens=True,
            spaces_between_special_tokens=False,
            clean_up_tokenization_spaces=True,
        )

        current_question = input_text['question']
        current_options = None
        formatted_question = input_text.get('formatted_question', None)
        if formatted_question:
            option_matches = re.findall(r'\([A-Z]\)\s*(.+?)(?=\n\([A-Z]\)|\nThe best answer|\n*$)', formatted_question, re.DOTALL)
            if option_matches:
                current_options = [opt.strip() for opt in option_matches]
        self.conv_history.append((current_question, output, current_options))
        logger.info(f"Saved conversation to history. Total conversations: {len(self.conv_history)}")

        self._truncate_kv_cache(past_lens_prefill)
        for layer_idx in range(self.num_layers):
            if (self._position_ids_cache[layer_idx] is not None and
                self._position_ids_cache[layer_idx].shape[1] > past_lens_prefill[layer_idx]):
                self._position_ids_cache[layer_idx] = self._position_ids_cache[layer_idx][
                    :, :past_lens_prefill[layer_idx]
                ].contiguous()

        new_lens = self._get_cache_seq_len_per_layer()
        logger.debug(f"Answering Cache lengths: min={min(new_lens)}, max={max(new_lens)}")
        torch.cuda.empty_cache()
        return output

    def _truncate_kv_cache(self, target_lengths):
        if self.kv_cache is None:
            return

        truncated_cache = []
        for layer_idx, (k_cache, v_cache) in enumerate(self.kv_cache):
            if isinstance(target_lengths, int):
                target_len = target_lengths
            else:
                target_len = target_lengths[layer_idx]
            truncated_k = k_cache[:, :, :target_len, :]
            truncated_v = v_cache[:, :, :target_len, :]
            truncated_cache.append((truncated_k, truncated_v))

        if isinstance(self.kv_cache, DynamicCache):
            self.kv_cache = DynamicCache.from_legacy_cache(truncated_cache)
        else:
            self.kv_cache = truncated_cache


def _apply_qwen_token_cap(processor) -> None:
    """Cap EVERY frame to <= COTAC_QWEN_TOKENS_PER_FRAME merged tokens (default
    256) via the processor's max_pixels — the FluxMem strategy, mirroring
    One merged token for Qwen3-VL = (patch_size*merge_size)^2 =
    (16*2)^2 px. smart_resize downscales each frame aspect-preserving BEFORE the
    ViT (a 16:9 frame -> ~252 tokens), keeping the flat KV budget healthy and
    speeding up the ViT. Applies to the encode path AND the
    cotac_native_token_grid probe (same processor), so R-scaling / I-frame /
    P-frame all see the capped grid. Set COTAC_QWEN_TOKENS_PER_FRAME=0 to disable."""
    tpf = int(os.environ.get("COTAC_QWEN_TOKENS_PER_FRAME", "196"))
    if tpf <= 0:
        return
    ip = getattr(processor, "image_processor", None)
    side_px = int(getattr(ip, "patch_size", 16)) * int(getattr(ip, "merge_size", 2))
    max_px = tpf * side_px * side_px
    for p in (getattr(processor, "video_processor", None), ip):
        if p is None:
            continue
        p.max_pixels = max_px
        if getattr(p, "min_pixels", 0) and p.min_pixels > max_px:
            p.min_pixels = side_px * side_px
        if isinstance(getattr(p, "size", None), dict):
            p.size = {**p.size, "longest_edge": max_px}
    logger.info(f"[CoTAC] Qwen3 per-frame token cap (FluxMem max_pixels) = {tpf} "
                f"tokens (max_pixels={max_px}, side={side_px}px); ViT-input downsample ON")


def load_model(model_path=None,
               n_init=None, kv_size=None, streaming=True, device="cuda",
               sample_fps=1, device_map="auto"):
    # Default resolves through the central config (config.sh / COTAC_QWEN3_MODEL,
    # else MODELS_DIR/Qwen3-VL-8B-Instruct). eval/eval.sh always passes --model,
    # so this default only applies to ad-hoc standalone calls.
    if model_path is None:
        from cotac_paths import QWEN3_MODEL
        model_path = QWEN3_MODEL
    processor = AutoProcessor.from_pretrained(model_path)
    _apply_qwen_token_cap(processor)

    system_prompt = '<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n'
    init_prompt_ids = processor.tokenizer(system_prompt, return_tensors="pt").input_ids.to(device)

    base_model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_path,
        device_map=device_map,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )

    model = QwenVL3CoTAC.__new__(QwenVL3CoTAC)
    model.__dict__ = base_model.__dict__.copy()

    QwenCoTACMixin.__init__(
        model,
        processor,
        init_prompt_ids.tolist(),
        kv_size,
    )
    model.streaming = streaming
    model.sample_fps = sample_fps
    # Bounded mRoPE temporal scale: per-frame temporal
    # coord = round(gfi / native_fps) * tokens_per_second, anchored at
    # visual_start_idx. Verified: Qwen3-VL has no tokens_per_second on either
    # text_config or vision_config (get_rope_index uses per-frame t_index=0 +
    # text timestamps), so this resolves to 1.0 (t = base + seconds).
    # native_fps is overridden per-video by the evaluator.
    _vc = getattr(base_model.config, "vision_config", base_model.config)
    _tc = getattr(base_model.config, "text_config", base_model.config)
    model._cotac_tokens_per_second = float(
        getattr(_tc, "tokens_per_second", None)
        or getattr(_vc, "tokens_per_second", None)
        or 1.0
    )
    model._cotac_native_fps = 30.0

    # Canvas timestamp markers use Qwen3-VL's NATIVE training format: the
    # processor interleaves "<X.X seconds>" text before each temporal patch
    # group's vision tokens (processing_qwen3_vl.py: f"<{curr_time:.1f}
    # seconds>"). Emitting the same format makes the CoTAC canvas timestamps
    # in-distribution for this model (on Qwen2.5 the "{secs}s" form was a
    # made-up format the model never saw). Consumed by kv_cache
    # manager/p_frame_handler via getattr; models without the attr keep the
    # legacy "{secs}s" form.
    model._cotac_timestamp_fmt = "<{secs:.1f} seconds>"

    # Native-resolution mode (see class __init__; load_model bypasses __init__).
    model.native_res = os.environ.get("COTAC_QWEN_NATIVE_RES", "0") == "1"
    model.cotac_decode_size = None if model.native_res else (384, 384)
    model._cotac_grid_w = 14
    logger.info(f"native_res: {model.native_res} (decode_size={model.cotac_decode_size})")

    text_cfg = getattr(base_model.config, "text_config", base_model.config)
    num_layers = text_cfg.num_hidden_layers
    model.num_layers = num_layers
    model._position_ids_cache = [None for _ in range(num_layers)]

    model.short_term_ratio = 0.1
    model.long_term_ratio = 0.3
    model.short_term_threshold = int(model.num_layers * model.short_term_ratio)
    model.long_term_threshold = int(model.num_layers * (1 - model.long_term_ratio))

    model.total_processed_frames = 0
    model._mrope_section = _get_mrope_section(base_model)

    model._layer_position_ids = {}
    model._hook_handles = []
    model._register_forward_hooks()

    logger.info(f'n_init: {init_prompt_ids.shape[1] if n_init is None else n_init}')
    logger.info(f'kv_size: {kv_size}')

    model.eval()

    return model, processor
