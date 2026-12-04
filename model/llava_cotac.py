# LLaVA-OneVision integration for CoTAC.
#
# Two-pass video encoding:
#   Pass 1 (CPU, before any decoding): scan priors to find I-frames and triggered P-frames.
#   Pass 2: selectively decode only those frames via vr.get_batch(), run ViT on each.
#
# Two QA paths:
#   COTAC_USE_STREAMING_KV=0 (default):
#     Tokens accumulated in flat buffer → inputs_embeds injection → HF generate.
#   COTAC_USE_STREAMING_KV=1:
#     Tokens written directly into LLM KV cache via KVCacheManager during encoding.
#     QA done via _generate_from_kv() on the pre-populated KV cache.

import types
from typing import Dict, Iterator, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from pruning.vision_task import CoTACPipeline
from pruning.vision_access import cache_vision_modules, resolve_vision_tower


IMAGE_TOKEN_INDEX = -200


def setup_llava_with_cotac(model: nn.Module, cotac_config) -> nn.Module:
    model.cotac_config = cotac_config
    model.original_generate = model.generate
    model.generate = types.MethodType(generate_with_cotac, model)
    model._is_cotac_patched = True
    return model


# ============================================================
# Selective frame generator (primary path)
# ============================================================

def create_frame_generator_selective(
    video_path: str,
    needed_frames: List[Tuple],
    image_processor,
    batch_size: int,
    device: torch.device,
) -> Iterator[Dict]:
    """Decode only I-frames and triggered P-frames; skip everything else."""
    if not needed_frames:
        return

    from decord import VideoReader, cpu as dcpu

    NORM_SCALE = 1.0 / 127.5
    NORM_BIAS  = -1.0

    gfi_list = [f[0] for f in needed_frames]

    use_native_resize = True
    try:
        _p = VideoReader(video_path, ctx=dcpu(0), width=384, height=384, num_threads=4)
        _ = _p[0].shape
        del _p
    except Exception:
        use_native_resize = False

    if use_native_resize:
        vr  = VideoReader(video_path, ctx=dcpu(0), width=384, height=384, num_threads=4)
        raw = vr.get_batch(gfi_list).asnumpy()
    else:
        vr       = VideoReader(video_path, ctx=dcpu(0), num_threads=4)
        raw_full = vr.get_batch(gfi_list).asnumpy()
        raw      = raw_full

    N = len(needed_frames)
    for start in range(0, N, batch_size):
        end       = min(start + batch_size, N)
        batch_raw = raw[start:end]

        if use_native_resize:
            t_gpu = torch.from_numpy(batch_raw).to(device, non_blocking=True)
            t_gpu = t_gpu.permute(0, 3, 1, 2).contiguous()
            t_gpu = t_gpu.to(torch.float16).mul_(NORM_SCALE).add_(NORM_BIAS)
        else:
            processed = image_processor.preprocess(
                batch_raw, return_tensors="pt"
            )["pixel_values"].half()
            t_gpu = processed.to(device, non_blocking=True)

        yield {
            "frames":      list(t_gpu.unbind(0)),
            "needed_info": needed_frames[start:end],
        }


# ============================================================
# Helpers for the streaming KV path
# ============================================================

def _split_input_ids_at_image(
    input_ids: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Split [1, L] input_ids at the first IMAGE_TOKEN_INDEX (-200).

    Returns (prefix [1, P], suffix [1, S]):
      prefix — system prompt + user-turn prefix (written to KV by encode_init_prompt)
      suffix — question text + answer-start tokens (tokenized text passed to QA)
    """
    ids     = input_ids[0]
    pos     = (ids == IMAGE_TOKEN_INDEX).nonzero(as_tuple=True)[0]
    img_pos = int(pos[0].item()) if len(pos) else ids.shape[0]
    return ids[:img_pos].unsqueeze(0), ids[img_pos + 1:].unsqueeze(0)


@torch.inference_mode()
def _generate_from_kv(
    model,
    suffix_ids: torch.Tensor,    # [1, S] text tokens after the image placeholder
    max_new_tokens: int = 128,
    temperature: float = 0.0,
    repetition_penalty: float = 1.1,
) -> torch.Tensor:
    """
    Prefill suffix_ids into the KV cache, then autoregressively decode.

    Returns [1, T_new] token IDs (only newly generated tokens, matching the
    output format of HF GenerationMixin.generate with inputs_embeds).
    """
    from kv_cache.kv_ops import ensure_uniform_kv_cache, from_dynamic_cache, to_dynamic_cache

    device = model.device
    q_len  = suffix_ids.shape[1]
    batch  = 1

    # Efficiency benchmark hooks (no-op unless model._bench_timing is set). Matches
    # HERMES llavaov_hermes.question_answering: timer starts at QA prefill entry,
    # TTFT marked at step==0 (after the first decode forward). We add cuda.sync for
    # accurate wall-clock (HERMES omits it — set model._bench_no_sync=True to match
    # HERMES exactly for an apples-to-apples number).
    import time as _time
    _bench = getattr(model, "_bench_timing", False)
    _sync = (not getattr(model, "_bench_no_sync", False))
    if _bench:
        if _sync:
            torch.cuda.synchronize(device)
        _t0 = _time.perf_counter()
        _kv_len = model.kv_cache[0][0].shape[2] if model.kv_cache else 0
        _ttft = None

    ensure_uniform_kv_cache(model)

    # ── Prefill text suffix ────────────────────────────────────────────────────
    start  = model._get_next_start_pos_per_layer()
    embeds = model.get_input_embeddings()(suffix_ids)

    model._layer_position_ids.clear()
    for i in range(model.num_layers):
        model._layer_position_ids[i] = model._build_position_ids(start[i], q_len, batch)
    default_pos = model._build_position_ids(start[0], q_len, batch)
    model._set_rotary_required_len(max(start) + q_len)

    past_kv = to_dynamic_cache(model.kv_cache)
    out = model.language_model(
        inputs_embeds=embeds,
        past_key_values=past_kv,
        use_cache=True, return_dict=True,
        position_ids=default_pos,
        cache_position=None, attention_mask=None,
    )
    model.kv_cache = from_dynamic_cache(out.past_key_values)
    model._append_position_ids(start, q_len)
    model._layer_position_ids.clear()

    logits   = out.logits
    past_kv  = to_dynamic_cache(model.kv_cache)
    eos_id   = model.processor.tokenizer.eos_token_id
    output_ids: list[int] = []

    # ── Autoregressive decode ──────────────────────────────────────────────────
    for step in range(max_new_tokens):
        last = logits[0, -1, :]

        if repetition_penalty != 1.0 and output_ids:
            for tid in set(output_ids):
                if last[tid] < 0:
                    last[tid] *= repetition_penalty
                else:
                    last[tid] /= repetition_penalty

        if temperature == 0.0:
            token = int(last.argmax())
        else:
            probs = F.softmax(last / temperature, dim=-1)
            probs = torch.nan_to_num(probs, nan=0.0)
            s = probs.sum()
            probs = probs / s if s > 0 else probs
            token = int(torch.multinomial(probs, 1))

        # Never stop on EOS as the very first generated token — this produces
        # an empty answer.  Fall back to the next most-likely non-EOS token.
        if step == 0 and token == eos_id:
            last_no_eos = last.clone()
            last_no_eos[eos_id] = float('-inf')
            token = int(last_no_eos.argmax())

        output_ids.append(token)
        if token == eos_id:
            break

        curr = model._get_next_start_pos_per_layer()
        model._set_rotary_required_len(max(curr) + 1)
        model._layer_position_ids.clear()
        for i in range(model.num_layers):
            model._layer_position_ids[i] = torch.tensor(
                [curr[i]], device=device, dtype=torch.long).view(1, 1)
        step_pos = torch.tensor([curr[0]], device=device, dtype=torch.long).view(1, 1)

        out = model.language_model(
            input_ids=torch.as_tensor([[token]], device=device),
            past_key_values=past_kv,
            use_cache=True, return_dict=True,
            position_ids=step_pos,
            cache_position=None, attention_mask=None,
        )
        logits  = out.logits
        past_kv = out.past_key_values
        model.kv_cache = from_dynamic_cache(past_kv)
        past_kv = to_dynamic_cache(model.kv_cache)
        model._append_position_ids(curr, 1)
        model._layer_position_ids.clear()

        if _bench and step == 0:
            if _sync:
                torch.cuda.synchronize(device)
            _ttft = _time.perf_counter() - _t0

    if _bench:
        if _sync:
            torch.cuda.synchronize(device)
        _total = _time.perf_counter() - _t0
        n = len(output_ids)
        if _ttft is None:          # generation stopped at the very first token
            _ttft = _total
        model._bench_metrics = {
            "ttft_s": _ttft,
            "tpot_s": (_total - _ttft) / max(n - 1, 1),
            "total_s": _total,
            "n_gen_tokens": n,
            "kv_len": _kv_len,      # video KV length at QA time (≈ compressed budget)
        }

    return torch.tensor([output_ids], device=device, dtype=torch.long)


def decode_from_video_embeds(
    model,
    inputs_embeds: torch.Tensor,
    attention_mask: torch.Tensor,
    tokenizer,
    max_new_tokens: int = 16,
) -> str:
    """Decode answer tokens from pre-built ``inputs_embeds`` (already contains
    text prompt + video token embeddings).

    Uses manual autoregressive greedy decode — avoids LLaVA's overridden
    ``generate()`` which doesn't support raw ``inputs_embeds``.  Works for
    both streaming-KV-upgraded and raw (dense) models.
    """
    device = inputs_embeds.device
    eos_id = tokenizer.eos_token_id
    output_ids: list[int] = []

    # Choose forward: upgraded model → .language_model, raw model → model itself
    lm = getattr(model, "language_model", model)

    with torch.inference_mode():
        pos_ids = torch.arange(inputs_embeds.shape[1], device=device,
                               dtype=torch.long).unsqueeze(0)
        out = lm(inputs_embeds=inputs_embeds, attention_mask=attention_mask,
                 position_ids=pos_ids, use_cache=True)
        logits = out.logits if hasattr(out, "logits") else out[0]
        past_kv = out.past_key_values

        for _ in range(max_new_tokens):
            token = int(logits[0, -1, :].argmax())
            if token == eos_id:
                break
            output_ids.append(token)
            next_pos = pos_ids[0, -1].item() + 1 + len(output_ids)
            next_emb = model.get_input_embeddings()(
                torch.as_tensor([[token]], device=device))
            out = lm(
                inputs_embeds=next_emb, attention_mask=None,
                position_ids=torch.tensor([[next_pos]], device=device),
                past_key_values=past_kv, use_cache=True)
            logits = out.logits if hasattr(out, "logits") else out[0]
            past_kv = out.past_key_values

    return tokenizer.decode(output_ids, skip_special_tokens=True).strip()


# ============================================================
# generate: two-pass encode → QA
# ============================================================

def generate_with_cotac(self, *args, **kwargs):
    input_ids = args[0] if args else kwargs.pop("input_ids", None)
    images    = kwargs.get("images")

    from pruning.context import CoTACVideoContext
    video_path = CoTACVideoContext.get_video_path()

    if input_ids is None:
        return self.original_generate(*args, **kwargs)
    if images is None and video_path is None:
        return self.original_generate(*args, **kwargs)

    if not hasattr(self, "_cotac_pipeline"):
        tokenizer = getattr(self, "tokenizer", None) or kwargs.get("tokenizer")
        assert tokenizer is not None, "tokenizer required for CoTAC"
        self._cotac_pipeline = CoTACPipeline(model=self, tokenizer=tokenizer)
    else:
        self._cotac_pipeline.reset()

    image_processor = getattr(self, "_cotac_image_processor", None)
    assert video_path is not None and image_processor is not None, (
        "CoTAC requires video_path + image_processor set via CoTACVideoContext"
    )

    vision_tower = resolve_vision_tower(self)
    if vision_tower is None:
        raise RuntimeError(
            "CoTAC could not resolve vision_tower on the model. "
            "Ensure WRAPPER=cotac loaded a LLaVA multimodal checkpoint."
        )
    device = vision_tower.device

    cfg        = self.cotac_config.config
    batch_size = cfg.get("streaming_encoder_batch_size", 32)

    # Pass 1: CPU-only prior scan
    vision_task   = self._cotac_pipeline.vision_task
    prior_dir     = CoTACVideoContext.get_prior_dir()
    needed_frames = vision_task.scan_triggers(prior_dir=prior_dir)

    if needed_frames is None:
        raise RuntimeError(
            f"CoTAC requires prior maps (frame_types.npy) in "
            f"{prior_dir or '?'}. "
            "Run prior extraction before evaluation."
        )

    frame_gen = create_frame_generator_selective(
        video_path, needed_frames, image_processor, batch_size, device,
    )

    # ── Streaming KV path ──────────────────────────────────────────────────────
    if cfg.get("cotac_use_streaming_kv", False):
        tokenizer = getattr(self, "tokenizer", None) or kwargs.get("tokenizer")
        assert tokenizer is not None, "tokenizer required for streaming KV path"

        # Upgrade model once; idempotent on subsequent calls
        if not getattr(self, "_streaming_kv_ready", False):
            cache_vision_modules(self)
            from kv_cache.model import upgrade_to_streaming_kv
            upgrade_to_streaming_kv(
                self, tokenizer,
                kv_size=cfg.get("cotac_kv_total_budget", 2000),
            )
            self._streaming_kv_ready = True

        from kv_cache import KVCacheManager, KVConfig
        kv_cfg = KVConfig(
            total_budget=cfg.get("cotac_kv_total_budget", 6000),
            canvas_mode=cfg.get("cotac_kv_canvas", True),
            delim_nl=cfg.get("cotac_kv_delim_nl", True),
            static_max_kv=cfg.get("cotac_kv_static_max_kv", 2),
            redesign=cfg.get("cotac_kv_redesign", True),
            static_sim_threshold=cfg.get("cotac_kv_static_sim", 0.75),
            colocated_ratio=cfg.get("cotac_kv_colocated_ratio", 0.3),
        )

        # Per-video KV setup: split input_ids at IMAGE_TOKEN_INDEX
        prefix_ids, suffix_ids = _split_input_ids_at_image(input_ids)
        self.init_prompt_ids = prefix_ids.to(device)

        self.clear_cache()
        self.encode_init_prompt()

        kv_manager = KVCacheManager(self, kv_cfg)
        self._cotac_pipeline.encode_video(frame_gen, kv_manager=kv_manager)
        vision_task.finalize_video()

        # Extract generation kwargs
        max_new_tokens     = kwargs.get("max_new_tokens", 128)
        temperature        = kwargs.get("temperature", 0.0)
        repetition_penalty = kwargs.get("repetition_penalty", 1.1)

        output = _generate_from_kv(
            self,
            suffix_ids.to(device),
            max_new_tokens=max_new_tokens,
            temperature=float(temperature),
            repetition_penalty=float(repetition_penalty),
        )

        self._cotac_pipeline.reset()
        CoTACVideoContext.clear()
        return output

    # ── Flat inputs_embeds path (default) ─────────────────────────────────────
    self._cotac_pipeline.encode_video(frame_gen)
    vision_task.finalize_video()
    cotac_features = vision_task.get_video_features()

    assert cotac_features is not None and cotac_features.numel() > 0, (
        "CoTAC produced no video tokens. Check that the video has valid prior maps."
    )

    inputs_embeds, attention_mask = _build_inputs_embeds_with_video(
        self, input_ids, cotac_features,
    )

    gen_kwargs = {k: v for k, v in kwargs.items()
                  if k not in ("images", "image_sizes", "modalities", "input_ids")}
    gen_kwargs["attention_mask"] = attention_mask

    output = super(type(self), self).generate(inputs_embeds=inputs_embeds, **gen_kwargs)

    self._cotac_pipeline.reset()
    CoTACVideoContext.clear()
    return output


def _build_inputs_embeds_with_video(
    model: nn.Module,
    input_ids: torch.Tensor,
    video_features: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Replace each IMAGE_TOKEN_INDEX (-200) in input_ids with video_features."""
    assert input_ids.dim() == 2 and input_ids.shape[0] == 1
    embed_tokens  = model.get_input_embeddings()
    target_dtype  = embed_tokens.weight.dtype
    target_device = embed_tokens.weight.device

    ids   = input_ids[0].to(target_device)
    feats = video_features.to(device=target_device, dtype=target_dtype)

    parts       = []
    last        = 0
    found_image = False
    for i in range(ids.shape[0]):
        if int(ids[i].item()) == IMAGE_TOKEN_INDEX:
            found_image = True
            if i > last:
                parts.append(embed_tokens(ids[last:i]))
            parts.append(feats)
            last = i + 1
    assert found_image, "input_ids does not contain IMAGE_TOKEN_INDEX (-200)"
    if last < ids.shape[0]:
        parts.append(embed_tokens(ids[last:]))

    inputs_embeds = torch.cat(parts, dim=0).unsqueeze(0)
    attn = torch.ones((1, inputs_embeds.shape[1]), device=target_device, dtype=torch.long)
    return inputs_embeds, attn


def _build_inputs_embeds_with_segments(
    model: nn.Module,
    tokenizer,
    input_ids: torch.Tensor,
    segments: list,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Replace IMAGE_TOKEN_INDEX with an ORGANIZED token stream: alternating
    text markers ("\\nScene{g}" / "\\nDet{j}" / "\\nDyn{j}") embedded via the
    language embedding table, and raster-ordered visual feature groups.
    Mirrors the KV-path canvas/delimiter design (+1.42% there) for the dense
    (no-KV) path."""
    assert input_ids.dim() == 2 and input_ids.shape[0] == 1
    embed_tokens  = model.get_input_embeddings()
    target_dtype  = embed_tokens.weight.dtype
    target_device = embed_tokens.weight.device

    video_parts = []
    for kind, payload in segments:
        if kind == "text":
            ids = tokenizer(payload, return_tensors="pt",
                            add_special_tokens=False).input_ids[0].to(target_device)
            video_parts.append(embed_tokens(ids))
        else:
            video_parts.append(payload.to(device=target_device, dtype=target_dtype))
    assert video_parts, "empty segment stream"
    video_stream = torch.cat(video_parts, dim=0)

    ids   = input_ids[0].to(target_device)
    parts, last, found = [], 0, False
    for i in range(ids.shape[0]):
        if int(ids[i].item()) == IMAGE_TOKEN_INDEX:
            found = True
            if i > last:
                parts.append(embed_tokens(ids[last:i]))
            parts.append(video_stream)
            last = i + 1
    assert found, "input_ids does not contain IMAGE_TOKEN_INDEX (-200)"
    if last < ids.shape[0]:
        parts.append(embed_tokens(ids[last:]))

    inputs_embeds = torch.cat(parts, dim=0).unsqueeze(0)
    attn = torch.ones((1, inputs_embeds.shape[1]), device=target_device, dtype=torch.long)
    return inputs_embeds, attn
