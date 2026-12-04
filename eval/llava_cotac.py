"""
LLaVA-OneVision CoTAC evaluator (streaming & offline MCQ benchmarks).

Mirrors HERMES hermes_vqa.py semantics:
  - Per video: incremental encode up to each question's end_time
  - KV / visual context persists across questions in the same video
  - MCQ prompt format matches HERMES llavaov_hermes
  - CSV output compatible with HERMES eval/eval_multiple_choice.py
"""
from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Optional, Set

import pandas as pd
import torch
from logzero import logger
from tqdm import tqdm

from pruning.context import CoTACVideoContext
from pruning.config import reload_cotac_config
from model.llava_cotac import (
    IMAGE_TOKEN_INDEX,
    _build_inputs_embeds_with_video,
    _generate_from_kv,
    _split_input_ids_at_image,
    create_frame_generator_selective,
    decode_from_video_embeds,
)
from pruning.vision_task import CoTACPipeline
from pruning.vision_access import resolve_vision_tower
from eval.prior_utils import (ensure_video_priors, extract_priors_subprocess,
                              load_skip_set, safe_ensure_video_priors,
                              video_id_from_path)


SYSTEM_PREFIX = (
    "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
    "<|im_start|>user\n"
)
CHOICE_LETTERS = list("ABCDEFGH")


def _video_cap_seconds(video_sample: Dict[str, Any]) -> Optional[float]:
    """Last question end_time for a video (None to disable the cap). Used to stop
    codec extraction at the deepest probed timestamp. Gated by COTAC_PRIOR_CAP_END."""
    if os.environ.get("COTAC_PRIOR_CAP_END", "0") != "1":
        return None
    ets = [float(c.get("end_time", 0) or 0)
           for c in video_sample.get("conversations", [])]
    return max(ets) if ets else None


def _format_mcqa_prompt(question: str, choices: List[str]) -> str:
    opts = "\n".join(
        f"({CHOICE_LETTERS[i]}) {c}" for i, c in enumerate(choices)
    )
    return f"Question: {question}\nOptions:\n{opts}\nOnly give the best option."


from eval.benchmarks import build_dynamic_pseudo_query as _build_dynamic_pseudo_query


def _extract_choice(pred: str) -> str:
    s = pred.strip()
    if ")" in s:
        idx = s.index(")")
        return s[idx - 1 : idx]
    return s[0] if s else s


def _build_llava_input_ids(tokenizer, formatted_question: str) -> torch.Tensor:
    """Build [1, L] input_ids with a single IMAGE placeholder before the question."""
    try:
        from llava.constants import DEFAULT_IMAGE_TOKEN
        from llava.mm_utils import tokenizer_image_token
    except ImportError as exc:
        raise ImportError(
            "LLaVA-NeXT must be on PYTHONPATH (set LLAVA_ROOT or run via scripts/run_eval.sh)"
        ) from exc

    user_text = f"{DEFAULT_IMAGE_TOKEN}\n{formatted_question}"
    full_text = (
        f"{SYSTEM_PREFIX}{user_text}<|im_end|>\n<|im_start|>assistant\n"
        "Best option: ("
    )
    ids = tokenizer_image_token(
        full_text, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt"
    )
    if ids.dim() == 1:
        ids = ids.unsqueeze(0)
    return ids


class CoTACStreamingBenchEvaluator:
    def __init__(
        self,
        model,
        tokenizer,
        image_processor,
        prior_root: str,
        gpu_id: int = 0,
        extract_cutype: bool = True,
        benchmark_name: str = "CoTAC",
        tqdm_position: int = 0,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.image_processor = image_processor
        self.prior_root = prior_root
        self.gpu_id = gpu_id
        self.extract_cutype = extract_cutype
        self.benchmark_name = benchmark_name
        self.tqdm_position = tqdm_position

        self.cfg = reload_cotac_config().config
        self.use_streaming_kv = self.cfg.get("cotac_use_streaming_kv", False)
        self.batch_size = self.cfg.get("streaming_encoder_batch_size", 32)

        self._pipeline: Optional[CoTACPipeline] = None
        self._kv_manager = None
        self._encoded_gfis: Set[int] = set()
        self._video_id: Optional[str] = None
        self._video_path: Optional[str] = None
        self._native_fps: float = 25.0
        self._total_frames: int = 0

        if self.use_streaming_kv and not getattr(model, "_streaming_kv_ready", False):
            from kv_cache.model import upgrade_to_streaming_kv

            upgrade_to_streaming_kv(
                model,
                tokenizer,
                kv_size=self.cfg.get("cotac_kv_total_budget", 4000),
            )
            self.model._streaming_kv_ready = True

    # ── Video session ────────────────────────────────────────────────────────

    def _reset_video_session(self) -> None:
        self._encoded_gfis = set()
        self._kv_manager = None
        if self._pipeline is not None:
            self._pipeline.reset()

        if self.use_streaming_kv:
            from kv_cache import KVCacheManager, KVConfig

            self.model.clear_cache()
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
                cfg.pseudo_query = (
                    local_query,
                    global_query,
                    f"{local_query}; {global_query}",
                )
            self._kv_manager = KVCacheManager(self.model, cfg)

    def _ensure_pipeline(self) -> CoTACPipeline:
        if self._pipeline is None:
            self._pipeline = CoTACPipeline(model=self.model, tokenizer=self.tokenizer)
        return self._pipeline

    def _end_time_to_max_gfi(self, end_time: float) -> int:
        gfi = int(end_time * self._native_fps)
        if self._total_frames > 0:
            gfi = min(gfi, self._total_frames - 1)
        return max(0, gfi)

    @torch.inference_mode()
    def _encode_up_to(self, max_gfi: int) -> None:
        pipeline = self._ensure_pipeline()
        vision_task = pipeline.vision_task

        prior_dir = os.path.join(self.prior_root, str(self._video_id))
        needed_all = vision_task.scan_triggers(prior_dir=prior_dir, max_gfi=max_gfi,
                                               video_path=self._video_path)
        if needed_all is None:
            raise RuntimeError(
                f"Missing priors for {self._video_id} under {self.prior_root}"
            )

        needed_new = [f for f in needed_all if f[0] not in self._encoded_gfis]
        if not needed_new:
            return

        vt = resolve_vision_tower(self.model)
        if vt is None:
            raise RuntimeError("Could not resolve vision_tower on CoTAC model")

        frame_gen = create_frame_generator_selective(
            self._video_path,
            needed_new,
            self.image_processor,
            self.batch_size,
            vt.device,
        )
        pipeline.encode_video(frame_gen, kv_manager=self._kv_manager)
        for gfi, _, _ in needed_new:
            self._encoded_gfis.add(gfi)

    @torch.inference_mode()
    def _answer_mcq(self, question: str, choices: List[str]) -> str:
        formatted = _format_mcqa_prompt(question, choices)
        input_ids = _build_llava_input_ids(self.tokenizer, formatted).to(self.model.device)

        if self.use_streaming_kv:
            prefix_ids, suffix_ids = _split_input_ids_at_image(input_ids)
            if self.model.kv_cache is None:
                self.model.init_prompt_ids = prefix_ids.to(self.model.device)
                self.model.clear_cache()
                self.model.encode_init_prompt()

            # Snapshot KV length before QA so we can truncate after generation.
            # Without this, Q2 would see [video][Q1][A1] in its context, which
            # contaminates every subsequent answer.
            pre_qa_lens = [
                kv[0].shape[2] for kv in self.model.kv_cache
            ] if self.model.kv_cache else None

            output = _generate_from_kv(
                self.model,
                suffix_ids.to(self.model.device),
                max_new_tokens=16,
                temperature=0.0,
                repetition_penalty=1.1,
            )

            # Roll back KV to video-only state (drop question + generated tokens).
            if pre_qa_lens is not None and self.model.kv_cache:
                self.model.kv_cache = [
                    (k[:, :, :pre_qa_lens[i], :].contiguous(),
                     v[:, :, :pre_qa_lens[i], :].contiguous())
                    for i, (k, v) in enumerate(self.model.kv_cache)
                ]
                if hasattr(self.model, "_position_ids_cache"):
                    for i, cache in enumerate(self.model._position_ids_cache):
                        if cache is not None and cache.numel() > pre_qa_lens[i]:
                            self.model._position_ids_cache[i] = cache[:pre_qa_lens[i]].contiguous()

            return self.tokenizer.decode(output[0], skip_special_tokens=True).strip()

        segments = self._pipeline.vision_task.get_video_segments()
        if segments:
            from model.llava_cotac import _build_inputs_embeds_with_segments
            inputs_embeds, attention_mask = _build_inputs_embeds_with_segments(
                self.model, self.tokenizer, input_ids, segments
            )
        else:
            features = self._pipeline.vision_task.get_video_features()
            if features is None or features.numel() == 0:
                raise RuntimeError("No visual features accumulated for dense CoTAC path")
            inputs_embeds, attention_mask = _build_inputs_embeds_with_video(
                self.model, input_ids, features
            )
        return decode_from_video_embeds(
            self.model, inputs_embeds, attention_mask, self.tokenizer,
            max_new_tokens=16,
        )

    # ── Public API ───────────────────────────────────────────────────────────

    @torch.inference_mode()
    def analyze_video(self, video_sample: Dict[str, Any]) -> List[Dict[str, Any]]:
        video_path = video_sample["video_path"]
        if not os.path.isfile(video_path):
            raise FileNotFoundError(f"Video not found: {video_path}")

        vid = video_id_from_path(video_path)
        _skip = load_skip_set()
        if vid in _skip:
            logger.info(f"[skip] {vid}: {_skip[vid]}")
            return []
        metadata = extract_priors_subprocess(
            video_path,
            self.prior_root,
            video_id=vid,
            gpu_id=self.gpu_id,
            extract_cutype=self.extract_cutype,
            max_seconds=_video_cap_seconds(video_sample),
        )

        self._video_id = vid
        self._video_path = video_path
        self._native_fps = float(metadata.get("native_fps", 25.0))
        self._total_frames = int(metadata.get("total_frames", 0))

        CoTACVideoContext.clear()
        CoTACVideoContext.set_video(vid, self.prior_root, int(round(self._native_fps)), video_path)
        self._reset_video_session()

        if self.use_streaming_kv:
            # Tell the KV state this video's fps so Ebbinghaus decay (S in seconds)
            # is fps-independent across StreamingBench's 25/30/50/60 fps videos.
            if self._kv_manager is not None:
                self._kv_manager.state.native_fps = self._native_fps
            init_ids = self.tokenizer(
                SYSTEM_PREFIX, return_tensors="pt"
            ).input_ids.to(self.model.device)
            self.model.init_prompt_ids = init_ids
            self.model.clear_cache()
            self.model.encode_init_prompt()

        records: List[Dict[str, Any]] = []
        hermes_video_id = video_sample.get("video_id", vid)

        offline_full_video = bool(video_sample.get("offline_full_video", False))
        if offline_full_video:
            full_max_gfi = self._total_frames - 1 if self._total_frames > 0 else max(
                self._end_time_to_max_gfi(float(s.get("end_time", 999999.0)))
                for s in video_sample["conversations"]
            )
            logger.info(
                f"[{vid}] offline full-video encode once → max_gfi={full_max_gfi} "
                f"(questions={len(video_sample['conversations'])})"
            )
            self._encode_up_to(full_max_gfi)

        # Previous answered round → conditions the next question's compression
        # pseudo-query (HERMES-style). None for the first question (static fallback).
        # Offline full-video benchmarks encode before QA, so this history affects
        # answering only, not video pruning/encoding. Streaming benchmarks keep the
        # original per-question encode-up-to behaviour.
        prev_q: Optional[str] = None
        prev_a: Optional[str] = None

        for sample in video_sample["conversations"]:
            end_time = float(sample["end_time"])
            max_gfi = self._end_time_to_max_gfi(end_time)
            logger.info(
                f"[{vid}] Q end_time={end_time:.1f}s → max_gfi={max_gfi} "
                f"(fps={self._native_fps:.3f})"
            )

            # Bias KV compression toward what the last round asked about.
            # First question has no history → keep static cfg.pseudo_query.
            if self.use_streaming_kv and self._kv_manager is not None:
                self._kv_manager.state.dynamic_pseudo_query = (
                    _build_dynamic_pseudo_query(prev_q, prev_a)
                    if prev_q is not None else None
                )

            if not offline_full_video:
                self._encode_up_to(max_gfi)

            question = sample["question"]
            choices = sample["choices"]
            answer = sample["answer"]
            correct = CHOICE_LETTERS[choices.index(answer)]

            pred_answer = self._answer_mcq(question, choices)
            pred_choice = _extract_choice(pred_answer)

            # Remember this round for the next question's compression query.
            # Resolve the predicted letter back to its option text (more
            # informative than a bare "A"); fall back to raw output.
            if pred_choice in CHOICE_LETTERS and CHOICE_LETTERS.index(pred_choice) < len(choices):
                prev_a = choices[CHOICE_LETTERS.index(pred_choice)]
            else:
                prev_a = pred_answer
            prev_q = question

            records.append(
                {
                    "video_id": hermes_video_id,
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
                }
            )

        CoTACVideoContext.clear()
        if self._kv_manager is not None:
            st = self._kv_manager.pool_stats()
            logger.info(
                f"[CoTAC-KV] {vid}: triggers={len(self._encoded_gfis)} "
                f"scene={st['scene_pool']} event={st['event_pool']} "
                f"total={st['total_tracked']} events={st['n_events']}"
            )
        return records

    def analyze(self, anno: List[Dict[str, Any]], debug: bool = False) -> pd.DataFrame:
        subset = anno[:1] if debug else anno
        rows: List[Dict[str, Any]] = []

        # ── Disk/throughput controls (default off → identical to legacy) ─────────
        #   COTAC_PRIOR_DELETE_AFTER=1 : remove a video's prior dir once it's fully
        #     answered (keeps disk bounded — required for the big medium/long runs).
        #   COTAC_PRIOR_PREFETCH=1     : extract video N+1's codec priors in a single
        #     background thread while video N runs on the GPU. NVDEC decode + numpy
        #     overlap the CUDA encode/MCQ (distinct HW). Idempotent: analyze_video
        #     re-checks priors, so a failed/slow prefetch just falls back to sync.
        delete_after = os.environ.get("COTAC_PRIOR_DELETE_AFTER", "0") == "1"
        prefetch = os.environ.get("COTAC_PRIOR_PREFETCH", "0") == "1"

        import shutil
        import time as _time
        # Durable record of videos that could not be processed (extraction failure,
        # OOM, or any other error) so a skipped video is recoverable after the run.
        # Append-mode + per-line writes are atomic across the parallel chunk
        # processes that share this path.
        fail_log = os.environ.get(
            "COTAC_FAIL_LOG", os.path.join(self.prior_root, "failed_videos.log"))

        def _record_fail(vid: str, stem: str, stage: str, exc: Any) -> None:
            try:
                os.makedirs(os.path.dirname(fail_log) or ".", exist_ok=True)
                with open(fail_log, "a", encoding="utf-8") as fh:
                    fh.write(f"{_time.strftime('%Y-%m-%d %H:%M:%S')}\t"
                             f"{vid}\t{stem}\t{stage}\t{exc}\n")
            except Exception:
                pass

        # Prefetch depth & backend.
        #   COTAC_PREFETCH_DEPTH=N : keep N videos' priors extracting AHEAD of the GPU.
        #     Codec extraction (NVDEC full-decode, ~minutes for long clips) is far
        #     slower than the GPU encode, so depth-1 can't stay ahead and the GPU
        #     idles. A deeper buffer + parallel extraction hides the gap.
        #   COTAC_PREFETCH_PROCS=1 : each prefetch task runs in a FRESH subprocess
        #     (extract_priors_subprocess) -> with a ThreadPool of `depth` workers,
        #     `depth` extractions run TRULY in parallel across spare cores (no GIL,
        #     crash-isolated). This is the robust replacement for the spawn
        #     ProcessPool, which futex-deadlocked under concurrent NVDEC init.
        #     PROCS=0 keeps the in-process (GIL-bound) thread extraction.
        prefetch_depth = max(1, int(os.environ.get("COTAC_PREFETCH_DEPTH", "1")))
        use_subproc = os.environ.get("COTAC_PREFETCH_PROCS", "0") == "1"
        _extract_fn = extract_priors_subprocess if use_subproc else ensure_video_priors
        executor = None
        futures: Dict[int, Any] = {}
        if prefetch:
            from concurrent.futures import ThreadPoolExecutor
            executor = ThreadPoolExecutor(max_workers=prefetch_depth)

            def _submit(idx: int) -> None:
                if not (0 <= idx < len(subset)) or idx in futures:
                    return
                vp = subset[idx].get("video_path", "")
                if not vp or not os.path.isfile(vp):
                    return
                futures[idx] = executor.submit(
                    _extract_fn, vp, self.prior_root,
                    video_id=video_id_from_path(vp), gpu_id=self.gpu_id,
                    extract_cutype=self.extract_cutype,
                    max_seconds=_video_cap_seconds(subset[idx]),
                )

            for j in range(prefetch_depth + 1):  # current + depth-ahead
                _submit(j)

        for i, video_sample in enumerate(tqdm(subset, desc=f"{self.benchmark_name} [gpu:{self.gpu_id}]", position=self.tqdm_position, leave=True)):
            if prefetch:
                fut = futures.pop(i, None)
                if fut is not None:
                    try:
                        fut.result()  # ensure current video's priors are ready
                    except Exception as exc:  # fall back to sync extract in analyze_video
                        logger.warning(f"[prefetch] {video_sample.get('video_id','?')}: {exc}")
                _submit(i + 1 + prefetch_depth)  # keep the buffer depth-ahead
            vp_cur = video_sample.get("video_path", "")
            stem_cur = video_id_from_path(vp_cur) if vp_cur else "?"
            try:
                rows.extend(self.analyze_video(video_sample))
            except torch.cuda.OutOfMemoryError:
                vid = video_sample.get('video_id', '?')
                logger.warning(f"[OOM] Skipping video {vid} ({stem_cur}) — CUDA out of memory")
                _record_fail(vid, stem_cur, "oom", "CUDA out of memory")
                torch.cuda.empty_cache()
            except Exception as exc:
                vid = video_sample.get('video_id', '?')
                logger.warning(f"[ERROR] Skipping video {vid} ({stem_cur}): {exc}")
                _record_fail(vid, stem_cur, "error", exc)
            if delete_after:
                vp = video_sample.get("video_path", "")
                if vp:
                    shutil.rmtree(os.path.join(self.prior_root, video_id_from_path(vp)),
                                  ignore_errors=True)

        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)
        return pd.DataFrame(rows)


class CoTACOfflineEvaluator(CoTACStreamingBenchEvaluator):
    """Offline-benchmark evaluator (VideoMME etc., HERMES-style).

    Offline questions carry no timestamps, so there is no per-question encode
    loop: the whole video is scanned + pruned + encoded exactly once, and every
    question is answered against the stored tokens. This keeps the streaming
    scan (OnlineMBTubeTracker is still frame-by-frame causal) but runs it a
    single time per video — no caches or memos needed.
    """

    @torch.inference_mode()
    def analyze_video(self, video_sample: Dict[str, Any]) -> List[Dict[str, Any]]:
        video_path = video_sample["video_path"]
        if not os.path.isfile(video_path):
            raise FileNotFoundError(f"Video not found: {video_path}")

        vid = video_id_from_path(video_path)
        _skip = load_skip_set()
        if vid in _skip:
            logger.info(f"[skip] {vid}: {_skip[vid]}")
            return []
        metadata = extract_priors_subprocess(
            video_path,
            self.prior_root,
            video_id=vid,
            gpu_id=self.gpu_id,
            extract_cutype=self.extract_cutype,
            max_seconds=_video_cap_seconds(video_sample),
        )

        self._video_id = vid
        self._video_path = video_path
        self._native_fps = float(metadata.get("native_fps", 25.0))
        self._total_frames = int(metadata.get("total_frames", 0))

        CoTACVideoContext.clear()
        CoTACVideoContext.set_video(vid, self.prior_root, int(round(self._native_fps)), video_path)
        self._reset_video_session()

        if self.use_streaming_kv:
            if self._kv_manager is not None:
                self._kv_manager.state.native_fps = self._native_fps
            init_ids = self.tokenizer(
                SYSTEM_PREFIX, return_tensors="pt"
            ).input_ids.to(self.model.device)
            self.model.init_prompt_ids = init_ids
            self.model.clear_cache()
            self.model.encode_init_prompt()

        # ── ONE pass over the whole video ────────────────────────────────────
        max_gfi = max(self._total_frames - 1, 0)
        logger.info(f"[{vid}] offline: encode once, max_gfi={max_gfi} "
                    f"(fps={self._native_fps:.3f})")
        self._encode_up_to(max_gfi)

        # ── All questions against the stored tokens ──────────────────────────
        records: List[Dict[str, Any]] = []
        hermes_video_id = video_sample.get("video_id", vid)
        for sample in video_sample["conversations"]:
            question = sample["question"]
            choices = sample["choices"]
            answer = sample["answer"]
            correct = CHOICE_LETTERS[choices.index(answer)]

            pred_answer = self._answer_mcq(question, choices)
            pred_choice = _extract_choice(pred_answer)

            records.append(
                {
                    "video_id": hermes_video_id,
                    "question": question,
                    "choices": choices,
                    "answer": answer,
                    "correct_choice": correct,
                    "pred_answer": pred_answer.replace("\n", ""),
                    "pred_choice": pred_choice,
                    "qa_acc": float(pred_choice == correct),
                    "task": sample.get("task", ""),
                    "end_time": float(sample.get("end_time", -1.0)),
                    "max_gfi": max_gfi,
                    "n_encoded_triggers": len(self._encoded_gfis),
                }
            )

        CoTACVideoContext.clear()
        return records


def _patch_upstream_llava_siglip_builder() -> None:
    """Ensure local SigLIP paths route to SigLipVisionTower on unmodified upstream LLaVA-NeXT.

    Upstream LLaVA-NeXT checks `os.path.exists(vision_tower)` before `"siglip" in vision_tower`,
    which misroutes local SigLIP checkpoints (729 patches) to CLIPVisionTower (730 patches).
    """
    import llava.model.llava_arch as _llava_arch
    import llava.model.multimodal_encoder.builder as _enc_builder
    from llava.model.multimodal_encoder.siglip_encoder import SigLipVisionTower

    if getattr(_enc_builder.build_vision_tower, "_cotac_siglip_patched", False):
        return

    _orig_build = _enc_builder.build_vision_tower

    def _build_vision_tower_siglip_first(vision_tower_cfg, **kwargs):
        vision_tower = getattr(
            vision_tower_cfg,
            "mm_vision_tower",
            getattr(vision_tower_cfg, "vision_tower", None),
        )
        if vision_tower and "siglip" in str(vision_tower).lower():
            return SigLipVisionTower(vision_tower, vision_tower_cfg=vision_tower_cfg, **kwargs)
        return _orig_build(vision_tower_cfg, **kwargs)

    _build_vision_tower_siglip_first._cotac_siglip_patched = True
    _enc_builder.build_vision_tower = _build_vision_tower_siglip_first
    _llava_arch.build_vision_tower = _build_vision_tower_siglip_first


def load_cotac_model(
    model_path: str,
    device_map: str = "cuda:0",
):
    """Load LLaVA-OneVision + CoTAC patch."""
    _patch_upstream_llava_siglip_builder()
    from llava.model.builder import load_pretrained_model

    from pruning.config import cotac

    tok, model, proc, _ = load_pretrained_model(
        model_path,
        None,
        "llava_qwen",
        device_map=device_map,
        attn_implementation="sdpa",
    )
    # LLaVA builder places vision_tower on "cuda" (= cuda:0) when device_map != "auto".
    # Move it to the target device so vision encoder and mm_projector are co-located.
    try:
        vt = model.get_model().get_vision_tower()
        if vt is not None:
            vt.to(device=device_map, dtype=torch.float16)
    except Exception:
        pass
    model = cotac(model, "llava", image_processor=proc)
    model.tokenizer = tok
    model.eval()
    return tok, model, proc
