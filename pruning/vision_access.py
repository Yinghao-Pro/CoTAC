"""Resolve vision tower / mm_projector across LlavaQwen and post-KV-upgrade models."""
from __future__ import annotations

from typing import Any, Optional, Tuple


def _vision_hosts(model: Any) -> list:
    hosts = []
    if hasattr(model, "get_model"):
        try:
            hosts.append(model.get_model())
        except Exception:
            pass
    inner = getattr(model, "model", None)
    if inner is not None:
        hosts.append(inner)
    hosts.append(model)
    return hosts


def resolve_vision_tower(model: Any):
    cached = getattr(model, "_cotac_vision_tower", None)
    if cached is not None:
        return cached

    for host in _vision_hosts(model):
        if host is model and cached is not None:
            continue
        if hasattr(host, "get_vision_tower"):
            vt = host.get_vision_tower()
            if vt is not None:
                return vt
        vt = getattr(host, "vision_tower", None)
        if vt is not None:
            if isinstance(vt, list):
                vt = vt[0] if vt else None
            if vt is not None:
                return vt
    return None


def resolve_mm_projector(model: Any):
    cached = getattr(model, "_cotac_mm_projector", None)
    if cached is not None:
        return cached

    for host in _vision_hosts(model):
        mp = getattr(host, "mm_projector", None)
        if mp is not None:
            return mp
    return None


def cache_vision_modules(model: Any) -> Tuple[Optional[Any], Optional[Any]]:
    """Snapshot vision modules before streaming-KV __class__ rewrite."""
    vt = resolve_vision_tower(model)
    mp = resolve_mm_projector(model)
    if vt is not None:
        model._cotac_vision_tower = vt
    if mp is not None:
        model._cotac_mm_projector = mp
    return vt, mp
