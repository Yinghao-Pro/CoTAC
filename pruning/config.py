import os
from typing import Any, Dict


class CoTACConfig:

    def __init__(self):
        self.config = self._load_config()
        self._validate_config()

    def _load_config(self) -> Dict[str, Any]:
        return {
            # ---- token budgets + selection ----
            "cotac_n_i": int(os.environ.get("COTAC_N_I", 196)),              # I-frame tokens
            "cotac_n_p": int(os.environ.get("COTAC_N_P", 98)),             # P-trigger tokens
            "cotac_dpc_beta":        float(os.environ.get("COTAC_DPC_BETA", 0.8)),

            # ---- quadrant front-end (felz/pseudo-flow) ----
            # P-frame budget = bg_tokens (DPC-merged background) + dyn/det channels,
            # each with a floor; within a channel the n best cells are picked by MV score.
            "cotac_bg_tokens": int(os.environ.get("COTAC_BG_TOKENS", "10")),
            "cotac_dyn_min": int(os.environ.get("COTAC_DYN_MIN", "30")),
            "cotac_det_min": int(os.environ.get("COTAC_DET_MIN", "30")),
            # dense (no-KV) path token organization
            "cotac_dense_markers": os.environ.get("COTAC_DENSE_MARKERS", "1") == "1",
            "cotac_p_layout": os.environ.get("COTAC_P_LAYOUT", "split"),    # split | raster

            # ---- bits trigger (quota + k-sigma burst + token-bucket red line) ----
            "cotac_token_rate": float(os.environ.get("COTAC_TOKEN_RATE", "98.0")),
            "cotac_trigger_k": float(os.environ.get("COTAC_TRIGGER_K", "4.0")),
            "cotac_trigger_min_s": float(os.environ.get("COTAC_TRIGGER_MIN_S", "0.25")),
            "cotac_trigger_max_s": float(os.environ.get("COTAC_TRIGGER_MAX_S", "8.0")),
            # decouple the rate-budget p_cost from the per-frame encoding budget n_p
            # (0 = tie to n_p).
            "cotac_trigger_p_cost": float(os.environ.get("COTAC_TRIGGER_P_COST", "0")),

            # ---- decode batch size (throughput only) ----
            "streaming_encoder_batch_size": int(
                os.environ.get("STREAMING_ENCODER_BATCH_SIZE", 32)
            ),

            # ---- streaming KV cache (redesign path) ----
            "cotac_use_streaming_kv": os.environ.get("COTAC_USE_STREAMING_KV", "0") == "1",
            "cotac_kv_total_budget":  int(os.environ.get("COTAC_KV_TOTAL_BUDGET", "6000")),
            # canvas = raster layout + one "{secs}s" timestamp marker per frame
            "cotac_kv_canvas": os.environ.get("COTAC_KV_CANVAS", "0") == "1",
            "cotac_kv_delim_nl": os.environ.get("COTAC_KV_DELIM_NL", "1") == "1",
            "cotac_kv_static_max_kv": int(os.environ.get("COTAC_KV_STATIC_MAX_KV", "2")),
            "cotac_kv_redesign": os.environ.get("COTAC_KV_REDESIGN", "0") == "1",
            "cotac_kv_static_sim": float(os.environ.get("COTAC_KV_STATIC_SIM", "0.8")),
            "cotac_kv_colocated_ratio": float(os.environ.get("COTAC_KV_COLOCATED_RATIO", "0.3")),
        }

    def get(self, key: str, default=None):
        return self.config.get(key, default)

    def _validate_config(self):
        c = self.config
        assert 1 <= c["cotac_n_i"] <= 196
        assert 1 <= c["cotac_n_p"] <= 196
        assert 0.0 < c["cotac_dpc_beta"] < 1.0
        assert c["cotac_dyn_min"] >= 0 and c["cotac_det_min"] >= 0
        assert c["cotac_dyn_min"] + c["cotac_det_min"] <= max(c["cotac_n_p"] - c["cotac_bg_tokens"], 0)
        assert c["streaming_encoder_batch_size"] >= 1


_COTAC_CONFIG_INSTANCE = None


def cotac(model, model_type: str, image_processor=None):
    from model.llava_cotac import setup_llava_with_cotac
    config = reload_cotac_config()
    _print_initialization_info(model_type, config)
    model_type = model_type.lower()
    if model_type == "llava":
        patched = _patch_model(model, config, setup_llava_with_cotac, model_type)
        if image_processor is not None:
            patched._cotac_image_processor = image_processor
        return patched
    raise ValueError(f"Unsupported model type {model_type!r}; only 'llava' is supported")


def reload_cotac_config():
    global _COTAC_CONFIG_INSTANCE
    _COTAC_CONFIG_INSTANCE = CoTACConfig()
    return _COTAC_CONFIG_INSTANCE


def _patch_model(model, config, setup_func, model_type: str):
    if getattr(model, "_is_cotac_patched", False):
        return model
    model._cotac_model_type = model_type
    setup_func(model, config)
    return model


def _print_initialization_info(model_type: str, config):
    if os.environ.get("COTAC_VERBOSE", "0") != "1":
        return
    print("\n" + "=" * 60)
    print(f"[CoTAC] Model Type: {model_type}")
    for key, value in sorted(config.config.items()):
        print(f"  {key}: {value}")
    print("=" * 60 + "\n")
