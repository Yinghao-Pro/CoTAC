"""
Redesign dynamic + scene compression (COTAC_KV_REDESIGN).

Dynamic pool = frame-pose sequences
    Each P-trigger's WHOLE dynamic-token set is ONE pose, described by its ViT frame
    descriptor (event['vit_desc']). Poses whose descriptor cos>=_FRAME_TAU join one
    sequence (assign_sequence / register_frame_pose).

    Under budget it sheds tokens by (_plan_dynamic_sequences):
      (a) drop single-frame sequences (one-off, no recurring value) first;
      (b) frame-level RDP inside multi-frame sequences: drop the most-replaceable
          frame by ViT-descriptor triangle detour (~0 = interpolable from its time
          neighbours), keeping each sequence's 2 endpoints;
      (c) last resort: drop whole sequences, fewest frames first.

Scene pool = cross-GOP co-located dedup + NO-decay attention top-k
    (a) collapse P_static anchors at the SAME 14×14 position across GOPs with cosine
        > static_sim_threshold to one most-central representative (ST-SimDiff τ);
    (b) if not enough, drop the lowest pure-attention scene tokens (no Ebbinghaus
        decay, no frequency).

Budget = single global total_budget. Each round both pools shed the same overshoot
fraction r = (total - B) / total, so the total lands at B while each pool pulls its
own weight. PLAN-THEN-APPLY: every token to drop (dynamic poses, deduped/low-attn
scene tokens, and the delimiters they orphan) is computed first, then removed in ONE
remove_tokens compaction (= one KV rebuild + one positional reindex per round).
"""
from __future__ import annotations

import os
from collections import defaultdict
from math import ceil

import torch
from logzero import logger

# Dynamic sequences: each P-frame's whole dynamic-token set is ONE pose with a ViT
# frame descriptor (event['vit_desc']); frames whose descriptor cos>=_FRAME_TAU join
# one sequence (assign_sequence / register_frame_pose).
_FRAME_TAU = float(os.environ.get("COTAC_FRAME_TAU", "0.8"))

from .types import (
    KVCacheState, TOKEN_CLASS_I_ANCHOR, TOKEN_CLASS_P_STATIC,
    TOKEN_CLASS_P_DYNAMIC, TOKEN_CLASS_DELIM, scene_pool_size, event_pool_size,
)
from .kv_ops import remove_tokens
from .importance import compute_all_attn_scores


def _unit_app(feat: "torch.Tensor", center: "torch.Tensor | None" = None) -> "torch.Tensor":
    """[N,D] (or [D]) mm_projector features → one CPU float32 unit appearance vector.
    globaldeb: take the blob's raw mean, subtract the running global token-mean bias
    (`center`), then L2-normalise. Subtracting the universal anisotropy cone is what
    gives same/different subjects a separable cosine (see tools/map_probe.py)."""
    f = feat.detach().float().cpu()
    v = f.mean(0) if f.dim() == 2 else f
    if center is not None:
        v = v - center
    return v / v.norm().clamp(min=1e-8)


# ── Frame-sequence dynamic pool ──────────────────────────────────────────────
# Each P-frame's WHOLE dynamic-token set is ONE pose with a ViT frame descriptor
# (event['vit_desc']). Frames whose descriptor cos>=_FRAME_TAU join one sequence.

def assign_sequence(state: KVCacheState, desc: "torch.Tensor", gop_id: int) -> int:
    """Greedily place a frame-pose into the sequence whose running-mean ViT
    descriptor has cos>=_FRAME_TAU; else start a new sequence."""
    best, bc = None, _FRAME_TAU
    for sid, s in state.sequences.items():
        c = float(torch.dot(desc, s['mean']))
        if c >= bc:
            bc, best = c, sid
    if best is None:
        best = state.new_sequence_id()
        state.sequences[best] = {'event_ids': [], 'mean': desc.clone(), 'last_gop': gop_id}
    return best


def register_frame_pose(state: KVCacheState, seq_id: int, event_id: int,
                        desc: "torch.Tensor", gop_id: int) -> None:
    s = state.sequences[seq_id]
    s['event_ids'].append(event_id)
    s['last_gop'] = gop_id
    m = 0.8 * s['mean'] + 0.2 * desc
    s['mean'] = m / m.norm().clamp(min=1e-8)




def _desc_detour(a, b, c) -> float:
    """Cosine-distance triangle detour: how replaceable frame b is between a,c
    (~0 = interpolable from neighbours = most replaceable)."""
    # Paper correspondence -- Sec. 3.4, Eq. (9).
    # Dynamic-pose detour cost: redundant intermediate poses have near-zero
    # excess path length relative to directly connecting their two neighbours.
    dab = 1.0 - float(torch.dot(a, b))
    dbc = 1.0 - float(torch.dot(b, c))
    dac = 1.0 - float(torch.dot(a, c))
    return max(0.0, dab + dbc - dac)


def _plan_dynamic_sequences(state: KVCacheState, cfg, n_remove: int) -> set[int]:
    """Plan (CPU only, no KV mutation) which frame-pose event_ids to drop to shed
    ~n_remove tokens: (a) single-frame sequences (one-off, no recurring value);
    (b) frame-level RDP inside multi-frame sequences
    (drop the most-replaceable frame by ViT-descriptor detour, keep 2 endpoints);
    (c) whole-sequence fallback, fewest frames first."""
    # Paper correspondence -- Sec. 3.4 (dynamic sequence compression).
    # Preserve multi-frame sequence endpoints and remove the most replaceable
    # interior poses first; whole-sequence removal is only the final fallback.
    if n_remove <= 0:
        return set()
    work: dict[int, list[tuple[int, "torch.Tensor"]]] = {}
    for sid, s in state.sequences.items():
        live = [(e, state.event_memory[e].get('vit_desc'))
                for e in s['event_ids'] if e in state.event_memory]
        live = [(e, d) for e, d in live if d is not None]
        if live:
            work[sid] = live
    to_remove: set[int] = set()
    removed = 0
    # (a) single-frame sequences first
    for sid in [s for s, lv in work.items() if len(lv) == 1]:
        e = work[sid][0][0]
        to_remove.add(e); removed += _tok(state, e)
        work.pop(sid)
    a_n = removed
    # (b) frame-level RDP
    while removed < n_remove:
        best = None
        for sid, live in work.items():
            if len(live) <= 2:
                continue
            for j in range(1, len(live) - 1):
                dev = _desc_detour(live[j-1][1], live[j][1], live[j+1][1])
                if best is None or dev < best[0]:
                    best = (dev, sid, j)
        if best is None:
            break
        _, sid, j = best
        to_remove.add(work[sid][j][0]); removed += _tok(state, work[sid][j][0])
        work[sid].pop(j)
    b_n = removed - a_n
    # (c) whole-sequence fallback (= degeneration: RDP couldn't find enough)
    if removed < n_remove:
        for sid in sorted(work, key=lambda s: len(work[s])):
            if removed >= n_remove:
                break
            for e, _ in work[sid]:
                if e not in to_remove:
                    to_remove.add(e); removed += _tok(state, e)
    c_n = removed - a_n - b_n
    if os.environ.get("COTAC_DYN_STATS") == "1":
        logger.warning(f"[dynstat] n_remove={n_remove} got={removed} | singleton(a)={a_n} "
                       f"rdp(b)={b_n} wholeseq_fallback(c)={c_n} | "
                       f"DEGENERATED={'YES' if c_n > 0 else 'no'}")
    return to_remove


def _drop_dead_sequences(state: KVCacheState) -> None:
    for sid in list(state.sequences):
        s = state.sequences[sid]
        s['event_ids'] = [e for e in s['event_ids'] if e in state.event_memory]
        if not s['event_ids']:
            state.sequences.pop(sid, None)




def _tok(state: KVCacheState, eid: int) -> int:
    ev = state.event_memory.get(eid)
    return len(ev['kv_token_ids']) if ev else 0


# ── PLAN: dynamic pool ────────────────────────────────────────────────────────



# ── PLAN: scene pool ──────────────────────────────────────────────────────────

def _scene_token_ids(state: KVCacheState) -> list[int]:
    return [k for k, m in state.token_meta.items()
            if m['cls'] in (TOKEN_CLASS_I_ANCHOR, TOKEN_CLASS_P_STATIC)]




def _plan_scene(model, state: KVCacheState, cfg, n_remove: int):
    """Return (kv_ids_to_remove:set, anchor_ids_dropped:set) to shed ~n_remove
    scene tokens via cross-GOP co-located dedup → no-decay attention top-k.

    (a) collapse co-located P_static anchors (cos>τ at the same 14×14 position)
    across GOPs to one most-central representative; (b) if more is needed, drop the
    lowest pure-attention scene tokens."""
    # Paper correspondence -- Sec. 3.4 (static-memory compression).
    # First collapse cross-GOP, co-located similarity components; if the target
    # is not met, evict the remaining scene tokens by query-conditioned attention.
    if n_remove <= 0:
        return set(), set()
    drop_kv: set[int] = set()
    drop_anchor: set[int] = set()
    attn = None

    # (a) co-located RATIO dedup among NON-confirmed anchors only. Per cos>τ cluster
    #     keep ceil(|c|·r) by centrality (ST-SimDiff Sc), mark survivors 'confirmed'
    #     (locked out of all future dedup → streaming stable, no compounding
    #     re-eviction); drop the rest. Newly-arrived redundant anchors are deduped
    #     next round among themselves.
    r = cfg.colocated_ratio
    by_pos: dict[int, list[int]] = defaultdict(list)
    for aid, anc in state.external_static_memory.items():
        if anc.get('confirmed', False):
            continue
        by_pos[anc['spatial_pos']].append(aid)
    tau = cfg.static_sim_threshold
    for pos, aids in by_pos.items():
        feats = {aid: state.external_static_memory[aid]['feature'] for aid in aids}
        seen: set[int] = set()
        for s0 in aids:
            if s0 in seen:
                continue
            comp = [s0]; seen.add(s0); stack = [s0]
            while stack:
                u = stack.pop()
                for v in aids:
                    if v in seen:
                        continue
                    if float(torch.dot(feats[u], feats[v])) > tau:
                        seen.add(v); comp.append(v); stack.append(v)
            keep_n = max(1, ceil(len(comp) * r))
            if keep_n >= len(comp):           # nothing to drop — confirm all examined
                for aid in comp:
                    state.external_static_memory[aid]['confirmed'] = True
                continue
            cent = {x: sum(float(torch.dot(feats[x], feats[y])) for y in comp if y != x)
                    for x in comp}
            keep = set(sorted(comp, key=lambda x: cent[x], reverse=True)[:keep_n])
            for aid in comp:
                kvs = state.external_static_memory[aid]['kv_index']
                if aid in keep:
                    state.external_static_memory[aid]['confirmed'] = True
                else:
                    drop_anchor.add(aid)
                    for k in kvs:
                        if k in state.token_meta:
                            drop_kv.add(k)

    # (b) no-decay attention top-k for the remainder.
    if len(drop_kv) < n_remove:
        if attn is None:
            attn = compute_all_attn_scores(model, state, _scene_query(state, cfg))
        cand = [k for k in _scene_token_ids(state) if k not in drop_kv]
        cand.sort(key=lambda k: attn.get(k, 0.0))   # lowest attention first
        for k in cand[:max(0, n_remove - len(drop_kv))]:
            drop_kv.add(k)
    return drop_kv, drop_anchor


def _scene_query(state: KVCacheState, cfg):
    return state.dynamic_pseudo_query or cfg.pseudo_query



# ── unified r% controller: plan everything, remove ONCE ──────────────────────

def execute_redesign_compression(model, state: KVCacheState, cfg) -> None:
    """When scene+dynamic exceed total_budget, both pools shed the same overshoot
    fraction r. All drops (poses, scene tokens, orphaned delimiters) are planned
    first, then removed in a SINGLE remove_tokens compaction."""
    # Paper correspondence -- Sec. 3.4 (unified KV-budget controller).
    # Compute one global overshoot ratio, allocate proportional removal targets
    # to static and dynamic memory, then compact all selected slots in one pass.
    S = scene_pool_size(state)
    D = event_pool_size(state)
    total = S + D
    B = cfg.total_budget
    if total <= B:
        return
    r = (total - B) / total
    n_dyn = round(r * D)
    n_scene = round(r * S)
    logger.debug(f'[redesign] over budget {total}/{B} r={r:.3f} '
                 f'-> shed dyn {n_dyn}/{D}, scene {n_scene}/{S}')

    # 1) plan dynamic (pose event_ids) and scene (kv ids + dropped anchors)
    dyn_eids = _plan_dynamic_sequences(state, cfg, n_dyn)
    scene_kv, drop_anchor = _plan_scene(model, state, cfg, n_scene)

    dyn_kv: set[int] = set()
    for eid in dyn_eids:
        ev = state.event_memory.get(eid)
        if ev:
            dyn_kv.update(k for k in ev['kv_token_ids'] if k in state.token_meta)

    # 2) predict delimiters orphaned by the planned removals. frame_live counts a
    #    frame's surviving VISUAL tokens (static+dynamic) so a per-frame timestamp
    #    marker is dropped only when the whole frame is gone.
    frame_live: dict[int, int] = defaultdict(int)
    gop_live: dict[int, int] = defaultdict(int)
    for k, m in state.token_meta.items():
        c = m['cls']
        if c == TOKEN_CLASS_P_DYNAMIC:
            if k not in dyn_kv:
                frame_live[m['frame_idx']] += 1
        elif c in (TOKEN_CLASS_I_ANCHOR, TOKEN_CLASS_P_STATIC):
            if k not in scene_kv:
                frame_live[m['frame_idx']] += 1
                gop_live[m['gop_id']] += 1
    orphan_delims: set[int] = set()
    for k, m in state.token_meta.items():
        if m.get('cls') != TOKEN_CLASS_DELIM:
            continue
        kind = m.get('kind')
        if kind in ('time', 'event') and frame_live.get(m['frame_idx'], 0) == 0:
            orphan_delims.add(k)
        elif kind == 'gop' and gop_live.get(m['gop_id'], 0) == 0:
            orphan_delims.add(k)

    all_remove = list(dyn_kv | scene_kv | orphan_delims)
    if not all_remove:
        return

    # 3) ONE compaction (rebuild KV + positional reindex) for the whole round
    remove_tokens(model, state, all_remove)

    # 4) reconcile CPU-side bookkeeping against the now-compacted token_meta
    for eid in dyn_eids:
        ev = state.event_memory.pop(eid, None)
        if ev is not None:
            grp = state.scene_group_index.get(ev['gop_id'])
            if grp and eid in grp['bound_event_ids']:
                grp['bound_event_ids'].remove(eid)
    for aid in drop_anchor:
        state.external_static_memory.pop(aid, None)
    _rebuild_scene_refs(state)
    _drop_dead_subjects(state)
    _drop_dead_sequences(state)
    logger.debug(f'[redesign] removed {len(all_remove)} tokens '
                 f'(now {scene_pool_size(state) + event_pool_size(state)}/{B})')


def _rebuild_scene_refs(state: KVCacheState) -> None:
    live = set(state.token_meta)
    for group in state.scene_group_index.values():
        group['i_anchor_kv_ids'] = [k for k in group['i_anchor_kv_ids'] if k in live]
        keep_aids: list[int] = []
        for aid in group['static_anchor_ids']:
            anc = state.external_static_memory.get(aid)
            if not anc:
                continue
            anc['kv_index'] = [k for k in anc['kv_index'] if k in live]
            anc['kv_count'] = len(anc['kv_index'])
            if anc['kv_index']:
                keep_aids.append(aid)
            else:
                state.external_static_memory.pop(aid, None)
        group['static_anchor_ids'] = keep_aids


def _drop_dead_subjects(state: KVCacheState) -> None:
    for sid in list(state.subjects):
        sub = state.subjects[sid]
        sub['pose_event_ids'] = [e for e in sub['pose_event_ids'] if e in state.event_memory]
        if not sub['pose_event_ids']:
            state.subjects.pop(sid, None)
        else:
            sub['n_poses'] = len(sub['pose_event_ids'])
