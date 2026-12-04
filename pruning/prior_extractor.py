# prior_extractor.py: CoTAC 视频先验图提取器。
#
# 输入：GOP=240 编码的视频（ffmpeg -g 240 -keyint_min 240 -sc_threshold 0）。
# 输出（{output_root}/{video_id}/）：
#   frame_types.npy   uint8  [N]            0=I 帧，1=P/B 帧
#   per_frame_qp.npy  float32 [N, 27, 27]   每帧 QP_luma 均值池化到 27×27
#   per_frame_mv.npy  float32 [N, 27, 27, 2] 每帧 (mv_x, mv_y) 均值池化到 27×27
#                                            （I 帧补 0）。与 SigLIP-384 patch grid 对齐。
#   metadata.json     视频元数据

import os
import json
import subprocess
import time

import numpy as np
import torch
import torch.nn.functional as F
import PyNvVideoCodec as nvc


class CoTACPriorExtractor:

    def __init__(self, gpu_id: int = 0):
        self.gpu_id = gpu_id

    # ==========================================================================
    # 公共接口
    # ==========================================================================

    def extract_video(
        self,
        video_path: str,
        video_id: str,
        output_root: str,
        force: bool = False,
    ) -> dict:
        out_dir = os.path.join(output_root, str(video_id))
        meta_path = os.path.join(out_dir, "metadata.json")

        required_files = ["frame_types.npy", "per_frame_qp.npy", "per_frame_mv.npy"]
        if not force and os.path.exists(meta_path):
            with open(meta_path) as f:
                cached = json.load(f)
            if (cached.get("extractor") == "cotac_v4" and
                    all(os.path.exists(os.path.join(out_dir, f)) for f in required_files)):
                print(f"[CoTACPriorExtractor] 缓存命中，跳过提取: {out_dir}")
                return cached
            print("[CoTACPriorExtractor] 缓存不完整或版本旧，重新提取...")

        os.makedirs(out_dir, exist_ok=True)

        info = self._probe_video(video_path)
        native_fps = info["fps"]
        width = info["width"]
        height = info["height"]
        total_frames = info["total_frames"]

        mb_h = (height + 15) // 16
        mb_w = (width + 15) // 16
        mb_shape = (mb_h, mb_w)

        print(f"[CoTACPriorExtractor] 视频: {video_id}")
        print(f"  分辨率: {width}x{height} | 总帧数: {total_frames} | FPS: {native_fps:.3f}")
        print(f"  宏块网格: {mb_h}x{mb_w} → 池化到 27x27（SigLIP patch grid）存 QP")

        frame_types, per_frame_qp_27, per_frame_mv_27 = self._run_extraction(
            video_path, total_frames, mb_shape
        )

        np.save(os.path.join(out_dir, "frame_types.npy"), frame_types)
        np.save(os.path.join(out_dir, "per_frame_qp.npy"), per_frame_qp_27)
        np.save(os.path.join(out_dir, "per_frame_mv.npy"), per_frame_mv_27)

        i_count = int((frame_types == 0).sum())
        p_count = int((frame_types == 1).sum())
        metadata = {
            "video_id": video_id,
            "native_fps": native_fps,
            "total_frames": total_frames,
            "orig_height": height,
            "orig_width": width,
            "mb_height": mb_h,
            "mb_width": mb_w,
            "i_frame_count": i_count,
            "p_frame_count": p_count,
            "extractor": "cotac_v4",
        }
        with open(meta_path, "w") as f:
            json.dump(metadata, f, indent=2)

        print(
            f"[CoTACPriorExtractor] 完成: I={i_count} P={p_count} → {out_dir}"
        )
        return metadata

    # ==========================================================================
    # 私有方法
    # ==========================================================================

    def _probe_video(self, video_path: str) -> dict:
        cmd = [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=r_frame_rate,width,height,nb_frames",
            "-of", "json", video_path,
        ]
        out = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        s = json.loads(out.stdout)["streams"][0]

        rate_str = s["r_frame_rate"]
        if "/" in rate_str:
            num, den = map(int, rate_str.split("/"))
            fps = num / den
        else:
            fps = float(rate_str)

        nb = s.get("nb_frames")
        if nb:
            total_frames = int(nb)
        else:
            cmd2 = [
                "ffprobe", "-v", "error", "-select_streams", "v:0",
                "-show_entries", "stream=duration", "-of", "json", video_path,
            ]
            out2 = subprocess.run(cmd2, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            dur = float(json.loads(out2.stdout)["streams"][0].get("duration", 0))
            total_frames = max(1, round(dur * fps))

        return {
            "fps": fps,
            "width": int(s["width"]),
            "height": int(s["height"]),
            "total_frames": total_frames,
        }

    @staticmethod
    def _probe_frame_types(video_path: str) -> np.ndarray:
        """用 ffprobe packet flags 获取每帧是否为关键帧（远快于 frame=pict_type）。
        Returns: uint8 [N], 0=I, 1=P/B
        """
        cmd = [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "packet=flags",
            "-of", "csv=p=0", video_path,
        ]
        out = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        flags = [
            line.strip().rstrip(",")
            for line in out.stdout.split("\n")
            if line.strip()
        ]
        # 'K' prefix → keyframe (I-frame); otherwise P/B
        return np.array(
            [0 if f.startswith("K") else 1 for f in flags],
            dtype=np.uint8,
        )

    @staticmethod
    def _safe_qp(stats, shape: tuple) -> np.ndarray:
        if not stats:
            return np.zeros(shape, dtype=np.float32)
        raw = stats.get("qp_luma", None)
        if raw is None:
            return np.zeros(shape, dtype=np.float32)
        arr = np.asarray(raw, dtype=np.float32)
        if arr.size == shape[0] * shape[1]:
            return arr.reshape(shape)
        return np.zeros(shape, dtype=np.float32)

    @staticmethod
    def _safe_mv(stats, shape: tuple) -> np.ndarray:
        """提取 (mv_x, mv_y) 宏块网格 → [H, W, 2] float32。缺失时返回全 0。"""
        zeros = np.zeros((shape[0], shape[1], 2), dtype=np.float32)
        if not stats:
            return zeros
        mvx = stats.get("mv0_x", None)
        mvy = stats.get("mv0_y", None)
        if mvx is None or mvy is None:
            return zeros
        ax = np.asarray(mvx, dtype=np.float32)
        ay = np.asarray(mvy, dtype=np.float32)
        if ax.size != shape[0] * shape[1] or ay.size != shape[0] * shape[1]:
            return zeros
        ax = ax.reshape(shape)
        ay = ay.reshape(shape)
        return np.stack([ax, ay], axis=-1)  # [H, W, 2]

    @staticmethod
    def _pool_qp_to_27x27(qp_mb: np.ndarray) -> np.ndarray:
        t = torch.from_numpy(qp_mb).float().unsqueeze(0).unsqueeze(0)  # [1,1,H,W]
        t = F.adaptive_avg_pool2d(t, (27, 27)).squeeze(0).squeeze(0)
        return t.numpy().astype(np.float32)

    @staticmethod
    def _pool_mv_to_27x27(mv_mb: np.ndarray) -> np.ndarray:
        """mv_mb: [H, W, 2] → [27, 27, 2] adaptive avg pool。"""
        t = torch.from_numpy(mv_mb).float().permute(2, 0, 1).unsqueeze(0)  # [1,2,H,W]
        t = F.adaptive_avg_pool2d(t, (27, 27)).squeeze(0).permute(1, 2, 0)  # [27,27,2]
        return t.numpy().astype(np.float32)

    def _run_extraction(self, video_path: str, total_frames: int, mb_shape: tuple):
        # ffprobe 先拉全帧类型序列（权威来源，PyNvVideoCodec mv0_x 启发式对 non-IDR I 帧不可靠）
        ffprobe_types = self._probe_frame_types(video_path)
        print(
            f"  ffprobe: I 帧 {(ffprobe_types==0).sum()} 个 / "
            f"P|B 帧 {(ffprobe_types==1).sum()} 个 (共 {len(ffprobe_types)})"
        )

        decoder = nvc.SimpleDecoder(
            video_path,
            gpu_id=self.gpu_id,
            use_device_memory=True,
            enableDecodeStats=True,
        )

        frame_types_list: list = []
        per_frame_qp_list: list = []
        per_frame_mv_list: list = []

        start_time = time.time()

        for frame_idx, frame in enumerate(decoder):
            pixel_tensor = torch.from_dlpack(frame)
            del pixel_tensor

            # 按 PyNvVideoCodec 文档约定，调 ParseDecodeStats 前先确认 decode_stats_size > 0
            has_stats = getattr(frame, "decode_stats_size", 1) > 0
            stats = frame.ParseDecodeStats() if has_stats else None
            qp_mb = self._safe_qp(stats, mb_shape)
            qp_27 = self._pool_qp_to_27x27(qp_mb)

            if frame_idx < len(ffprobe_types):
                is_intra = bool(ffprobe_types[frame_idx] == 0)
            else:
                # ffprobe 列表短于解码帧数时，保守地当作 P 帧处理
                is_intra = False

            # I 帧 MV 补 0；P 帧从 stats 提取
            if is_intra:
                mv_27 = np.zeros((27, 27, 2), dtype=np.float32)
            else:
                mv_mb = self._safe_mv(stats, mb_shape)  # [H,W,2]
                mv_27 = self._pool_mv_to_27x27(mv_mb)

            frame_types_list.append(0 if is_intra else 1)
            per_frame_qp_list.append(qp_27)
            per_frame_mv_list.append(mv_27)

            if (frame_idx + 1) % 500 == 0 or frame_idx == total_frames - 1:
                elapsed = time.time() - start_time
                print(f"  进度: {frame_idx + 1}/{total_frames}  ({(frame_idx+1)/elapsed:.0f} fps)")

        # 兜底：整段视频没有 I 帧时把第一帧当 I 帧
        frame_types_arr = np.array(frame_types_list, dtype=np.uint8)
        if (frame_types_arr == 0).sum() == 0:
            frame_types_arr[0] = 0
            per_frame_mv_list[0] = np.zeros((27, 27, 2), dtype=np.float32)

        per_frame_qp_arr = np.stack(per_frame_qp_list, axis=0).astype(np.float32)
        per_frame_mv_arr = np.stack(per_frame_mv_list, axis=0).astype(np.float32)
        return frame_types_arr, per_frame_qp_arr, per_frame_mv_arr
