"""
Attention-based token scoring for CoTAC KV cache compression.

attn_score is derived from pseudo-queries at compression time, averaged over
all queries, LLM layers, and attention heads.  Mirrors HERMES's multi-query
(local + global + mixed) strategy: scores from each query are computed
independently then averaged before pruning.

(The Ebbinghaus-decay importance and Retrieval-Refreshed-Forgetting rehearsal
helpers were removed with the non-redesign path — the redesign scene pruning in
subject_ops._plan_scene uses pure no-decay attention top-k.)
"""
from __future__ import annotations

import torch
from logzero import logger

from .types import KVCacheState
from .kv_ops import ensure_uniform_kv_cache


# ── Attention-based scoring ────────────────────────────────────────────────────

def _attn_scores_single_query(model, query: str, curr_len: int, device) -> torch.Tensor:
    """Run one pseudo-query forward; return [curr_len] averaged attention scores."""
    qt_ids = model.processor.tokenizer(query, return_tensors='pt').input_ids.to(device)
    attn_weights_list = model._compute_attention_scores_manually(qt_ids, model.kv_cache)

    scores = torch.zeros(curr_len, device=device, dtype=torch.float32)
    counts = torch.zeros(curr_len, device=device, dtype=torch.float32)
    n_layers = min(len(attn_weights_list), len(model.kv_cache))
    if n_layers == 0:
        return scores
    for layer_idx in range(n_layers):
        layer_attn = attn_weights_list[layer_idx]
        # layer_attn: [B=1, H, q_len, kv_len]
        past_len = model.kv_cache[layer_idx][0].shape[2]
        attn_to_cache = layer_attn[0].mean(dim=0)[:, :past_len]  # [q_len, past_len]
        layer_scores = attn_to_cache.mean(dim=0)                 # [past_len]
        n = min(past_len, curr_len)
        scores[:n] += layer_scores[:n].float()
        counts[:n] += 1.0
    return scores / counts.clamp(min=1.0)


@torch.inference_mode()
def compute_all_attn_scores(
    model,
    state: KVCacheState,
    pseudo_query: str | tuple | list,
) -> dict[int, float]:
    """
    Compute per-KV-slot attention scores, averaged over one or more pseudo-queries.

    When pseudo_query is a str, a single forward is run (legacy behaviour).
    When it is a tuple/list of strings, one forward is run per query and the
    per-slot scores are averaged across queries — matching HERMES's 3-query
    (local + global + mixed) compression strategy.

    Args:
        model: LlavaOneVision_Hermes instance.
        state: Current KVCacheState.
        pseudo_query: One query string or a tuple/list of query strings.

    Returns:
        dict mapping physical kv_index → float attention score.
    """
    device = model.device
    ensure_uniform_kv_cache(model, state)
    curr_len = model.kv_cache[0][0].shape[2]

    queries = [pseudo_query] if isinstance(pseudo_query, str) else list(pseudo_query)

    accumulated = torch.zeros(curr_len, device=device, dtype=torch.float32)
    for q in queries:
        accumulated += _attn_scores_single_query(model, q, curr_len, device)
    accumulated /= len(queries)

    # Degenerate-score guard. NaN importance silently turns every downstream
    # sort into insertion order (= FIFO eviction) because all comparisons with
    # NaN are False — this exact failure shipped undetected with the fp16
    # scoring path (2026-06-08..11) and nulled every scoring-side experiment.
    # Never let it happen silently again.
    n_bad = int(torch.isnan(accumulated).sum().item()) + int(torch.isinf(accumulated).sum().item())
    if n_bad:
        logger.warning(
            f'[importance] {n_bad}/{curr_len} attention scores are NaN/inf — '
            f'sanitizing to 0. Importance ranking is degraded; investigate '
            f'_compute_attention_scores_manually numerics.'
        )
        accumulated = torch.nan_to_num(accumulated, nan=0.0, posinf=0.0, neginf=0.0)
    elif float(accumulated.std().item()) == 0.0 and curr_len > 1:
        logger.warning('[importance] attention scores are constant — '
                       'eviction will degrade to insertion order this round.')

    # One GPU→CPU sync (tolist) instead of one .item() per token. With ~4000
    # tokens and thousands of scoring calls per video, per-token .item() was
    # thousands of stalls per call — a major (lossless) overhead.
    acc_cpu = accumulated.tolist()
    return {
        kv_idx: acc_cpu[kv_idx]
        for kv_idx in state.token_meta
        if kv_idx < curr_len
    }
