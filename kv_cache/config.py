from __future__ import annotations
from dataclasses import dataclass


@dataclass
class KVConfig:
    """Hyperparameters for the redesign streaming KV cache (the only path).

    Layout is pure raster + per-frame timestamp (canvas_mode). Compression sheds
    scene + dynamic by the same overshoot fraction r = (total-B)/total (no fixed
    scene/dynamic split).
    """
    # ── Budget ─────────────────────────────────────────────────────────────────
    total_budget: int = 6000

    # ── Canvas (frame grammar) ───────────────────────────────────────────────────
    # I-anchors + each P-trigger's tokens are prefilled in raster (spatial_pos)
    # order, each frame preceded by one minimal "{secs}s" timestamp marker.
    canvas_mode: bool = True
    delim_nl: bool = True            # prefix the timestamp marker with "\n"

    # ── Redesign path ────────────────────────────────────────────────────────────
    # Subject-queue/sequence dynamic pool + cross-GOP no-decay scene pool. This is
    # the only supported KV path; the flag is kept as an always-on guard.
    redesign: bool = True
    # Co-located scene dedup keeps ceil(|cluster|·colocated_ratio) representatives
    # per cos>τ cluster (ST-SimDiff retention); survivors are marked 'confirmed' and
    # excluded from future dedup rounds (streaming-stable, no compounding eviction).
    colocated_ratio: float = 0.3

    # ── Static dedup ───────────────────────────────────────────────────────────
    static_sim_threshold: float = 0.75
    static_max_kv: int = 2           # max KV copies kept per static anchor

    # ── Compression cadence ──────────────────────────────────────────────────────
    # I-frames and P-triggers share one counter; compression runs every N arrivals
    # (and returns immediately when total ≤ budget).
    p_trigger_interval: int = 16

    # ── Pseudo-query for compression-time attention scoring ───────────────────────
    pseudo_query: str = "What is happening in the video?; What is the main topic of the video?"

    def __post_init__(self) -> None:
        assert self.total_budget > 0, "total_budget must be positive"
        assert self.p_trigger_interval >= 1, "p_trigger_interval must be ≥ 1"
