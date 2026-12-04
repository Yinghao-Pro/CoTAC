"""Qwen3-VL evaluator for CoTAC experiments.

Uses CoTAC frame triggering, CoTAC I/P visual-token selection, and the shared
CoTAC KV manager with 3D M-RoPE position compaction.
"""
from __future__ import annotations

import json
import math
import os
from typing import Any, Dict, List, Optional, Set

import torch
from logzero import logger

from eval.prior_utils import safe_ensure_video_priors, video_id_from_path
from pruning.config import reload_cotac_config
from pruning.context import CoTACVideoContext
from pruning.vision_task import CoTACVisionTask
from eval.benchmarks import build_dynamic_pseudo_query as _build_dynamic_pseudo_query


CHOICE_LETTERS = list("ABCDEFGH")


def _format_mcqa_prompt(question: str, choices: List[str]) -> str:
    opts = "\n".join(f"({CHOICE_LETTERS[i]}) {c}" for i, c in enumerate(choices))
    return f"Question: {question}\nOptions:\n{opts}\nOnly give the best option."


def _extract_choice(pred: str) -> str:
    s = pred.strip()
    if ")" in s:
        idx = s.index(")")
        return s[idx - 1 : idx]
    return s[0] if s else s


def load_qwen_cotac_model(
    model_path: str,
    kv_size: int = 6000,
    streaming: bool = True,
    sample_fps: float = 1.0,
    device_map: str = "auto",
    model_type: str = "qwen3_vl",
):
    if model_type not in {"qwen3_vl", "qwen3"}:
        raise ValueError(f"Unsupported Qwen model_type={model_type!r}; supported: qwen3_vl")
    from model.qwen3_vl_cotac import load_model

    return load_model(
        model_path=model_path,
        kv_size=kv_size,
        streaming=streaming,
        sample_fps=sample_fps,
        device_map=device_map,
    )
class QwenCoTACEvaluator:
    """Qwen3-VL evaluator for the CoTAC I/P-token method."""

    def __init__(
        self,
        model,
        processor,
        prior_root: str,
        gpu_id: int = 0,
        extract_cutype: bool = True,
        encode_chunk_size: int = 16,
        benchmark_name: str = "CoTAC",
        tqdm_position: int = 0,
    ) -> None:
        self.model = model
        self.processor = processor
        self.prior_root = prior_root
        self.gpu_id = gpu_id
        self.extract_cutype = extract_cutype
        self.encode_chunk_size = encode_chunk_size
        self.benchmark_name = benchmark_name
        self.tqdm_position = tqdm_position
        self.cfg = reload_cotac_config().config
        self.vision_task = CoTACVisionTask(self.cfg)
        # Base (196-grid) budgets; the per-video native-resolution scaling
        # multiplies these by R = native_tokens_per_frame / 196.
        self._base_budgets = {
            "n_i": self.vision_task.n_i,
            "n_p": self.vision_task.n_p,
            "bg_tokens": self.vision_task.bg_tokens,
            "dyn_min": self.vision_task.dyn_min,
            "det_min": self.vision_task.det_min,
            "token_rate": self.vision_task.token_rate,
        }
        # The config default cotac_token_rate=98 was calibrated for 0.5 fps
        # (0.5 frames/s * 196 tok/frame = 98 tok/s; and tokens-retained/s == token_rate
        # since each P costs n_p and keeps n_p). Qwen now targets 2 fps by
        # default, so the base token budget is 392 (R-scaled per video to
        # ~504 = 2 fps * native tok/frame). LLaVA is untouched (this override
        # is qwen-only). Override with COTAC_QWEN_TOKEN_RATE for other rates
        # (196 = 1fps, 98 = 0.5fps).
        self._base_budgets["token_rate"] = float(os.environ.get("COTAC_QWEN_TOKEN_RATE", "392.0"))
        self._encoded_gfis: Set[int] = set()
        self._video_id: Optional[str] = None
        self._video_path: Optional[str] = None
        self._native_fps: float = 25.0
        self._total_frames: int = 0
        self._kv_manager = None

    def _reset_video_session(self) -> None:
        self._encoded_gfis = set()
        self.model.clear_cache()
        self.model.encode_init_prompt()
        from kv_cache import KVCacheManager, KVConfig

        cfg = KVConfig(
            total_budget=self.cfg.get("cotac_kv_total_budget", 6000),
            canvas_mode=self.cfg.get("cotac_kv_canvas", True),
            delim_nl=self.cfg.get("cotac_kv_delim_nl", True),
            static_max_kv=self.cfg.get("cotac_kv_static_max_kv", 2),
            redesign=self.cfg.get("cotac_kv_redesign", True),
            static_sim_threshold=self.cfg.get("cotac_kv_static_sim", 0.75),
            colocated_ratio=self.cfg.get("cotac_kv_colocated_ratio", 0.3),
        )
        if os.environ.get("COTAC_OFFLINE_THREE_QUERY", "0") == "1":
            local_query = (
                "Describe the current scene in detail, focusing on specific "
                "objects, fine-grained actions, and spatial relationships."
            )
            global_query = (
                "Summarize the video narrative, identifying main characters, "
                "key events, timeline changes, and the overall theme."
            )
            cfg.pseudo_query = (local_query, global_query, f"{local_query}; {global_query}")
        self._kv_manager = KVCacheManager(self.model, cfg)

    def _end_time_to_max_gfi(self, end_time: float) -> int:
        gfi = int(end_time * self._native_fps)
        if self._total_frames > 0:
            gfi = min(gfi, self._total_frames - 1)
        return max(0, gfi)

    def _decode_frames(self, gfi_list: list[int]) -> torch.Tensor:
        # Native resolution: no width/height override. Qwen's processor then
        # smart-resizes to its native token grid (HERMES-equivalent); the 196
        # downsample is gone. The CoTAC budgets are scaled per video to match.
        from decord import VideoReader, cpu as dcpu
        vr = VideoReader(self._video_path, ctx=dcpu(0), num_threads=4)
        frames = vr.get_batch(gfi_list).asnumpy()
        return torch.from_numpy(frames)

    def _configure_native_scaling(self) -> None:
        """Probe this video's native Qwen token grid and scale every per-frame
        token budget by R = native_tokens_per_frame / 196, so the CoTAC I/P
        selection keeps the SAME fraction it does for LLaVA's 196. The bits
        (non-uniform sampling) trigger budget scales too; the KV total budget
        does NOT (kept at 6000, matching HERMES for both models)."""
        # Qwen3's video processor requires >=2 frames (temporal_factor); probe with
        # 2 native frames and let the adapter report the grid for one encode unit.
        gfi0 = 0
        gfi1 = min(1, max(0, self._total_frames - 1))
        probe = self._decode_frames([gfi0, gfi1])
        gh, gw, n_native = self.model.cotac_native_token_grid(probe)
        R = n_native / 196.0
        if os.environ.get("COTAC_QWEN_CAP196", "0") == "1":
            # Cap the per-frame token BUDGET at LLaVA's fixed 196/frame — most
            # OVOBench videos hit R>1 (native res exceeds 196 after the
            # max_pixels downsample), so uncapped R gives Qwen ~24% MORE
            # tokens/frame than LLaVA on average. This ablation removes that
            # confound to test whether "more native-res tokens" itself, not
            # sampling rate or fusion, explains the gap to LLaVA.
            R = min(R, 1.0)
        b = self._base_budgets
        vt = self.vision_task
        vt.n_i = max(1, round(b["n_i"] * R))
        vt.n_p = max(1, round(b["n_p"] * R))
        vt.bg_tokens = max(0, round(b["bg_tokens"] * R))
        vt.dyn_min = max(0, round(b["dyn_min"] * R))
        vt.det_min = max(0, round(b["det_min"] * R))
        vt.token_rate = b["token_rate"] * R
        vt._target_token_grid = (gh, gw)
        logger.info(
            f"[qwen-cotac:{self._video_id}] native grid {gh}x{gw}={n_native} "
            f"tok/unit, R={R:.2f} -> n_i={vt.n_i} n_p={vt.n_p} bg={vt.bg_tokens} "
            f"dyn_min={vt.dyn_min} det_min={vt.det_min} token_rate={vt.token_rate:.1f} "
            f"(KV budget unchanged={self.cfg.get('cotac_kv_total_budget', 6000)})"
        )

    @torch.inference_mode()
    def _encode_up_to(self, max_gfi: int) -> None:
        prior_dir = os.path.join(self.prior_root, str(self._video_id))
        needed_all = self.vision_task.scan_triggers(
            prior_dir=prior_dir, max_gfi=max_gfi, video_path=self._video_path)
        if needed_all is None:
            raise RuntimeError(f"Missing priors for {self._video_id} under {self.prior_root}")
        needed_new = [f for f in needed_all if f[0] not in self._encoded_gfis]
        if not needed_new:
            return
        for start in range(0, len(needed_new), self.encode_chunk_size):
            chunk = needed_new[start : start + self.encode_chunk_size]
            gfi_list = [int(f[0]) for f in chunk]
            video_chunk = self._decode_frames(gfi_list)
            self.model.encode_cotac_video_chunk_with_manager(
                video_chunk,
                chunk,
                self.vision_task,
                self._kv_manager,
            )
            for gfi in gfi_list:
                self._encoded_gfis.add(gfi)

    @torch.inference_mode()
    def _answer_mcq(self, question: str, choices: List[str]) -> str:
        formatted = _format_mcqa_prompt(question, choices)
        input_text = {
            "question": question,
            "formatted_question": formatted,
            "prompt": self.model.get_prompt(formatted, mc=True),
        }
        return self.model.question_answering(input_text, max_new_tokens=16)

    @torch.inference_mode()
    def analyze_video(self, video_sample: Dict[str, Any]) -> List[Dict[str, Any]]:
        video_path = video_sample["video_path"]
        if not os.path.isfile(video_path):
            raise FileNotFoundError(f"Video not found: {video_path}")
        vid = video_id_from_path(video_path)
        # The scan path reads the v5 MB priors directly (frame_types/mb_mv/metadata);
        # only (re)extract when those are missing. safe_ensure_video_priors gates on
        # the legacy cotac_v4 format, so calling it unconditionally wrongly rejects
        # complete v5 priors (same files the LLaVA path consumes fine).
        prior_dir = os.path.join(self.prior_root, str(vid))
        have_priors = all(
            os.path.isfile(os.path.join(prior_dir, f))
            for f in ("frame_types.npy", "mb_mv.npy", "metadata.json")
        )
        if not have_priors:
            prior_status = safe_ensure_video_priors(
                video_path,
                self.prior_root,
                video_id=vid,
                gpu_id=self.gpu_id,
                extract_cutype=self.extract_cutype,
            )
            if prior_status != "ok":
                raise RuntimeError(f"Prior extraction failed for {vid}: {prior_status}")
        meta_path = os.path.join(self.prior_root, str(vid), "metadata.json")
        with open(meta_path, encoding="utf-8") as f:
            metadata = json.load(f)
        self._video_id = vid
        self._video_path = video_path
        self._native_fps = float(metadata.get("native_fps", 25.0))
        self._total_frames = int(metadata.get("total_frames", 0))
        CoTACVideoContext.clear()
        CoTACVideoContext.set_video(vid, self.prior_root, int(round(self._native_fps)), video_path)
        self._reset_video_session()
        self._configure_native_scaling()
        if self._kv_manager is not None:
            self._kv_manager.state.native_fps = self._native_fps
        # Bounded 3D-RoPE temporal scale: the model maps each frame to
        # t = visual_start_idx + round(gfi / native_fps) * tokens_per_second
        # (HERMES-style), so it needs this video's real fps.
        self.model._cotac_native_fps = self._native_fps
        records: List[Dict[str, Any]] = []
        out_video_id = video_sample.get("video_id", vid)
        prev_q: Optional[str] = None
        prev_a: Optional[str] = None
        for sample in video_sample["conversations"]:
            end_time = float(sample.get("end_time", 999999.0))
            max_gfi = self._end_time_to_max_gfi(end_time)
            logger.info(f"[qwen-cotac:{vid}] Q end_time={end_time:.1f}s -> max_gfi={max_gfi} (fps={self._native_fps:.3f})")
            if self._kv_manager is not None:
                self._kv_manager.state.dynamic_pseudo_query = (
                    _build_dynamic_pseudo_query(prev_q, prev_a)
                    if prev_q is not None else None
                )
            self._encode_up_to(max_gfi)
            question = sample["question"]
            choices = sample["choices"]
            answer = sample["answer"]
            correct = CHOICE_LETTERS[choices.index(answer)]
            pred_answer = self._answer_mcq(question, choices)
            pred_choice = _extract_choice(pred_answer)
            if pred_choice in CHOICE_LETTERS and CHOICE_LETTERS.index(pred_choice) < len(choices):
                prev_a = choices[CHOICE_LETTERS.index(pred_choice)]
            else:
                prev_a = pred_answer
            prev_q = question
            records.append({
                "video_id": out_video_id,
                "question": question,
                "choices": choices,
                "answer": answer,
                "correct_choice": correct,
                "pred_answer": pred_answer.replace("\n", ""),
                "pred_choice": pred_choice,
                "qa_acc": float(pred_choice == correct),
                "task": sample.get("task", ""),
                "end_time": end_time,
                "max_gfi": max_gfi,
                "n_encoded_triggers": len(self._encoded_gfis),
            })
        CoTACVideoContext.clear()
        return records

    def analyze(self, anno: List[Dict[str, Any]], debug: bool = False):
        import pandas as pd
        from tqdm import tqdm
        subset = anno[:1] if debug else anno
        rows: List[Dict[str, Any]] = []
        for video_sample in tqdm(subset, desc=f"{self.benchmark_name} [chunk:{self.tqdm_position}]", position=self.tqdm_position, leave=True):
            try:
                rows.extend(self.analyze_video(video_sample))
            except torch.cuda.OutOfMemoryError:
                vid = video_sample.get("video_id", "?")
                logger.warning(f"[OOM] Skipping video {vid} - CUDA out of memory")
                torch.cuda.empty_cache()
            except Exception as exc:
                vid = video_sample.get("video_id", "?")
                logger.exception(f"[ERROR] Skipping video {vid}: {exc}")
        return pd.DataFrame(rows)
