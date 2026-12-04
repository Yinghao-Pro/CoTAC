"""
LLaVA-OneVision model extended with streaming KV cache capabilities.

Key additions over the stock LlavaOnevisionForConditionalGeneration:
  - Per-layer position ID tracking (_position_ids_cache, _layer_position_ids)
  - Forward pre-hooks that inject per-layer position IDs for compaction-safe RoPE
  - Rotary embedding patching to support dynamic position ranges
  - _compute_attention_scores_manually for pseudo-query importance scoring

Entry point:
  upgrade_to_streaming_kv(model, tokenizer, kv_size) — promotes an existing
  LlavaOnevisionForConditionalGeneration instance to LlavaOnevisionStreamingKV
  without reloading weights.
"""
from __future__ import annotations

import types
import torch
import torch.nn.functional as F
from logzero import logger
from transformers import LlavaOnevisionForConditionalGeneration, DynamicCache

from transformers.models.qwen2.modeling_qwen2 import Qwen2ForCausalLM as _Qwen2ForCausalLM

from .rope_utils import (
    _get_rotary_module,
    apply_rotary_pos_emb_1d,
    contiguous_kv,
)


# ═══════════════════════════════════════════════════════════════════════════════
# StreamingKVMixin — base class with KV cache storage + init-prompt prefill
# (merged from model_mixin.py; only used by LlavaOnevisionStreamingKV below)
# ═══════════════════════════════════════════════════════════════════════════════

class StreamingKVMixin:
    """Mixin that adds streaming KV cache bookkeeping to a language model."""

    kv_cache = None

    def __init__(self, processor, init_prompt_ids, kv_size: int):
        self.processor         = processor
        self.init_prompt_ids   = init_prompt_ids
        self.kv_size           = kv_size
        self.last_encoded_frames = 0
        self.visual_start_idx  = 14   # overwritten by encode_init_prompt
        self.conv_history: list = []

    def clear_cache(self) -> None:
        self.kv_cache = None
        self.conv_history = []
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()

    def encode_init_prompt(self) -> None:
        """Prefill the system / init prompt and record where visual tokens start."""
        if not isinstance(self.init_prompt_ids, torch.Tensor):
            self.init_prompt_ids = torch.as_tensor(
                self.init_prompt_ids, device=self.device
            )
        out = self.language_model(
            input_ids=self.init_prompt_ids,
            use_cache=True,
            return_dict=True,
        )
        from transformers.cache_utils import DynamicCache

        kv = out.past_key_values
        if isinstance(kv, DynamicCache):
            kv = kv.to_legacy_cache()
        self.kv_cache = contiguous_kv(kv)
        self.visual_start_idx = self.kv_cache[0][0].shape[2]

    def get_gpu_memory_usage_gb(self) -> float:
        return torch.cuda.max_memory_allocated() / (1024 ** 3)


# ═══════════════════════════════════════════════════════════════════════════════
# Tokenizer wrapper + LM adapter helpers
# ═══════════════════════════════════════════════════════════════════════════════

class _TokenizerProcessor:
    """Wraps a bare tokenizer so code that expects processor.tokenizer works."""
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer


# ── Language-model adapter ─────────────────────────────────────────────────────

class _LMAdapter:
    """Non-nn.Module proxy that exposes a Qwen2ForCausalLM-compatible interface
    for models where the loaded object IS the LLM (e.g. LlavaQwenForCausalLM).

    Calls Qwen2ForCausalLM.forward directly to bypass LlavaQwenForCausalLM.forward,
    which uses super() and breaks after model.__class__ is changed.  This is safe
    because all callers never provide images, so prepare_inputs_labels_for_multimodal
    would be a no-op anyway.
    """
    def __init__(self, model):
        self._model = model   # the actual nn.Module (still holds Qwen2 weights)

    def __call__(self, *args, **kwargs):
        # Call Qwen2ForCausalLM.forward directly (no super() inside it).
        return _Qwen2ForCausalLM.forward(self._model, *args, **kwargs)

    @property
    def config(self):
        return self._model.config

    @property
    def model(self):
        return self._model.model

    def get_input_embeddings(self):
        return self._model.get_input_embeddings()


# ── Main class ─────────────────────────────────────────────────────────────────

class LlavaOnevisionStreamingKV(LlavaOnevisionForConditionalGeneration, StreamingKVMixin):
    """
    LLaVA-OneVision with per-layer position tracking for streaming KV compaction.

    Never instantiated directly; use upgrade_to_streaming_kv() to upgrade an
    already-loaded model at runtime.
    """

    def __init__(self, config, processor, init_prompt_ids, kv_size: int,
                 streaming: bool = True):
        # Full __init__ is only called during unit tests; production path uses
        # upgrade_to_streaming_kv which sets attributes directly.
        super(LlavaOnevisionForConditionalGeneration, self).__init__(config)
        StreamingKVMixin.__init__(self, processor, init_prompt_ids, kv_size)
        self._post_init_streaming(streaming)

    def _post_init_streaming(self, streaming: bool) -> None:
        self.streaming   = streaming
        num_layers       = self.language_model.config.num_hidden_layers
        self.num_layers  = num_layers
        self._position_ids_cache = [None] * num_layers
        self._layer_position_ids: dict = {}
        self._hook_handles: list = []
        self._register_forward_hooks()
        self._patch_rotary_embeddings()

    # ── language_model property (handles both LlavaOnevision and LlavaQwen) ─────

    @property
    def language_model(self):
        # If upgrade_to_streaming_kv stored a _LMAdapter (for LlavaQwenForCausalLM
        # where the model itself IS the LLM), return that.
        ref = self.__dict__.get('_kv_lm_ref')
        if ref is not None:
            return ref
        # Default: LlavaOnevisionForConditionalGeneration exposes language_model
        # via self.model.language_model.
        return self.model.language_model

    # ── Rotary patching ────────────────────────────────────────────────────────

    def _patch_rotary_embeddings(self) -> None:
        """Allow rotary embeddings to handle positions beyond their init seq_len."""
        def _patched_forward(rotary_self, x, seq_len=None):
            required = getattr(rotary_self, '_required_seq_len', 0)
            if seq_len is not None and required > seq_len:
                seq_len = required
            return rotary_self._original_forward(x, seq_len=seq_len)

        if hasattr(self.language_model.model, 'layers'):
            for layer in self.language_model.model.layers:
                re_emb = getattr(getattr(layer, 'self_attn', None), 'rotary_emb', None)
                if re_emb is not None and not hasattr(re_emb, '_original_forward'):
                    re_emb._original_forward = re_emb.forward
                    re_emb.forward = types.MethodType(_patched_forward, re_emb)
                    re_emb._required_seq_len = 0

    def _set_rotary_required_len(self, required_len: int) -> None:
        if hasattr(self.language_model.model, 'layers'):
            for layer in self.language_model.model.layers:
                re_emb = getattr(getattr(layer, 'self_attn', None), 'rotary_emb', None)
                if re_emb is not None:
                    re_emb._required_seq_len = required_len

    # ── Forward hooks for per-layer position IDs ───────────────────────────────

    def _register_forward_hooks(self) -> None:
        if not (hasattr(self.language_model, 'model') and
                hasattr(self.language_model.model, 'layers')):
            return

        def _make_hook(layer_idx: int):
            def hook(module, args, kwargs):
                if layer_idx in self._layer_position_ids:
                    kwargs['position_ids'] = self._layer_position_ids[layer_idx]
                return args, kwargs
            return hook

        for idx, layer in enumerate(self.language_model.model.layers):
            h = layer.register_forward_pre_hook(_make_hook(idx), with_kwargs=True)
            self._hook_handles.append(h)

    def _clear_forward_hooks(self) -> None:
        for h in self._hook_handles:
            h.remove()
        self._hook_handles = []

    # ── Position ID bookkeeping ────────────────────────────────────────────────

    def _get_cache_seq_len_per_layer(self) -> list[int]:
        if self.kv_cache is None:
            return [0] * self.num_layers
        return [self.kv_cache[i][0].shape[2] for i in range(len(self.kv_cache))]

    def _get_next_start_pos_per_layer(self) -> list[int]:
        # Use last position-id + 1 per layer, matching HERMES semantics.
        # After compact=False compaction, K tensors retain original RoPE positions
        # (which may exceed KV length).  New tokens must start AFTER the last
        # used position to keep relative attention distances positive.
        from .kv_ops import ensure_uniform_kv_cache
        if self.kv_cache is not None:
            ensure_uniform_kv_cache(self)
        result = []
        for i in range(self.num_layers):
            cache = self._position_ids_cache[i]
            if cache is not None and cache.numel() > 0:
                result.append(int(cache[-1].item()) + 1)
            else:
                result.append(0)
        return result

    def _build_position_ids(self, past_len: int, q_len: int, batch: int) -> torch.Tensor:
        pos = torch.arange(past_len, past_len + q_len, device=self.device, dtype=torch.long)
        return pos.view(1, -1).expand(batch, -1)

    def _append_position_ids(self, start_per_layer, length: int) -> None:
        starts = (
            [start_per_layer] * self.num_layers
            if isinstance(start_per_layer, int)
            else start_per_layer
        )
        device = self.device
        for i, start in enumerate(starts):
            new_pos = torch.arange(start, start + length, device=device, dtype=torch.long)
            if self._position_ids_cache[i] is None:
                self._position_ids_cache[i] = new_pos
            else:
                self._position_ids_cache[i] = torch.cat(
                    [self._position_ids_cache[i], new_pos]
                )

    # ── Init-prompt override (also syncs position cache) ──────────────────────

    @torch.inference_mode()
    def encode_init_prompt(self) -> None:
        super().encode_init_prompt()   # StreamingKVMixin
        curr_lens = self._get_cache_seq_len_per_layer()
        device = self.device
        for i in range(self.num_layers):
            self._position_ids_cache[i] = torch.arange(
                curr_lens[i], device=device, dtype=torch.long
            )

    # ── Attention scoring (used by KV/importance.py) ──────────────────────────

    @torch.inference_mode()
    def _compute_attention_scores_manually(
        self,
        input_ids: torch.Tensor,
        past_key_values,
    ) -> list:
        """
        Compute cross-attention of input_ids against past_key_values for all layers.

        Returns list of [B, H, q_len, kv_len] tensors (one per layer).
        Used by compute_all_attn_scores in importance.py.
        """
        from .kv_ops import ensure_uniform_kv_cache, _legacy_kv_list
        past_key_values = _legacy_kv_list(past_key_values)
        if past_key_values is not None:
            ensure_uniform_kv_cache(self)

        q_len  = input_ids.shape[1]
        batch  = input_ids.shape[0]
        device = self.device

        config          = self.language_model.config
        num_layers      = config.num_hidden_layers
        num_heads       = config.num_attention_heads
        num_kv_heads    = config.num_key_value_heads
        head_dim        = config.hidden_size // num_heads

        hidden_states   = self.get_input_embeddings()(input_ids)
        attn_list       = []

        for layer_idx in range(num_layers):
            layer     = self.language_model.model.layers[layer_idx]
            past_k, past_v = past_key_values[layer_idx]
            past_len  = past_k.shape[2]

            pos_ids   = self._build_position_ids(past_len, q_len, batch)
            ln        = layer.input_layernorm(hidden_states)
            attn      = layer.self_attn

            Q = attn.q_proj(ln).view(batch, q_len, num_heads,    head_dim).transpose(1, 2)
            K = attn.k_proj(ln).view(batch, q_len, num_kv_heads, head_dim).transpose(1, 2)
            V = attn.v_proj(ln).view(batch, q_len, num_kv_heads, head_dim).transpose(1, 2)

            rotary     = _get_rotary_module(self.language_model)
            # transformers ≥4.50: forward(self, x, position_ids) → [B, N, head_dim]
            cos, sin   = rotary(V, pos_ids)  # [1, q_len, head_dim]
            cos_q      = cos.unsqueeze(1)    # [1, 1, q_len, head_dim]
            sin_q      = sin.unsqueeze(1)
            Q          = apply_rotary_pos_emb_1d(Q, cos_q, sin_q)
            K          = apply_rotary_pos_emb_1d(K, cos_q, sin_q)

            K = torch.cat([past_k, K], dim=2)
            V = torch.cat([past_v, V], dim=2)

            if num_kv_heads != num_heads:
                n_rep = num_heads // num_kv_heads
                K = K.repeat_interleave(n_rep, dim=1)
                V = V.repeat_interleave(n_rep, dim=1)

            # Importance-scoring attention is throwaway (never enters the KV cache),
            # so the matmul stays in model dtype (fp16/bf16) for speed. BUT the raw
            # fp16 path was numerically broken: Q@K^T overflowed to ±inf BEFORE the
            # /sqrt(d) scaling, and softmax over a row containing inf yields NaN.
            # In deep layers ~7% of weights went NaN; averaging across layers then
            # poisoned EVERY token's score → importance was NaN for all tokens →
            # all sorts degenerated to insertion order (silent FIFO eviction).
            # Fix: (1) pre-scale Q by 1/sqrt(d) before the matmul (shrinks the
            # product's dynamic range ~11× for d=128), (2) clamp any residual
            # overflow to finite fp16 range, (3) softmax in fp32.
            w = torch.matmul(Q / (head_dim ** 0.5), K.transpose(-2, -1))
            w = torch.clamp(w, min=-6.0e4, max=6.0e4)
            w = F.softmax(w, dim=-1, dtype=torch.float32)
            attn_list.append(w)

        return attn_list


# ── Runtime upgrade ────────────────────────────────────────────────────────────

def _cache_vision_modules_before_upgrade(model) -> None:
    """Keep vision_tower / mm_projector reachable after __class__ is rewritten."""
    if getattr(model, "_cotac_vision_tower", None) is not None:
        return

    inner = None
    if hasattr(model, "get_model"):
        try:
            inner = model.get_model()
        except Exception:
            inner = None
    if inner is None:
        inner = getattr(model, "model", model)

    vt = None
    if hasattr(inner, "get_vision_tower"):
        vt = inner.get_vision_tower()
    if vt is None:
        vt = getattr(inner, "vision_tower", None)
    if isinstance(vt, list):
        vt = vt[0] if vt else None
    if vt is not None:
        model._cotac_vision_tower = vt

    mp = getattr(inner, "mm_projector", None)
    if mp is not None:
        model._cotac_mm_projector = mp


def upgrade_to_streaming_kv(
    model: LlavaOnevisionForConditionalGeneration,
    tokenizer,
    kv_size: int,
) -> LlavaOnevisionStreamingKV:
    """
    Promote an existing LlavaOnevisionForConditionalGeneration to
    LlavaOnevisionStreamingKV without reloading weights.

    Sets __class__ and initialises all streaming-KV attributes in-place.
    Idempotent: returns model unchanged if already upgraded.

    Args:
        model: A loaded LlavaOnevisionForConditionalGeneration instance.
        tokenizer: The tokenizer used for this model.
        kv_size: KV cache budget (informational).

    Returns:
        The same model object, now an instance of LlavaOnevisionStreamingKV.
    """
    if isinstance(model, LlavaOnevisionStreamingKV):
        return model

    # Cache vision modules before __class__ rewrite (LlavaMetaForCausalLM helpers are lost).
    _cache_vision_modules_before_upgrade(model)

    # Detect whether language_model is a sub-model (LlavaOnevisionForConditionalGeneration)
    # or whether the loaded model itself IS the LLM (LlavaQwenForCausalLM from LLaVA-NeXT).
    _lm_adapter = None
    try:
        _ = model.model.language_model  # LlavaOnevision: model.model is LlavaOnevisionModel
    except AttributeError:
        # LlavaQwen: the model itself IS the Qwen2ForCausalLM.  Wrap it so that
        # language_model(...) dispatches to Qwen2ForCausalLM.forward directly,
        # bypassing LlavaQwenForCausalLM.forward which uses super() and would
        # break after model.__class__ is rewritten below.
        _lm_adapter = _LMAdapter(model)

    model.__class__ = LlavaOnevisionStreamingKV

    # For LlavaQwenForCausalLM, stash the adapter so language_model property finds it.
    if _lm_adapter is not None:
        model._kv_lm_ref = _lm_adapter  # stored in __dict__ (not _modules; _LMAdapter is not nn.Module)

    StreamingKVMixin.__init__(
        model,
        _TokenizerProcessor(tokenizer),
        [],   # init_prompt_ids set per-video before encode_init_prompt
        kv_size,
    )

    model.streaming  = True
    num_layers       = model.language_model.config.num_hidden_layers
    model.num_layers = num_layers
    model._position_ids_cache  = [None] * num_layers
    model._layer_position_ids  = {}
    model._hook_handles        = []
    model._register_forward_hooks()
    model._patch_rotary_embeddings()

    logger.info(
        f'[upgrade_to_streaming_kv] Model upgraded: '
        f'{num_layers} layers, kv_size={kv_size}'
    )
    return model
