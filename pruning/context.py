# CoTAC 视频上下文全局单例。
# 与 streamingtom 的 DCVCVideoContext 同构，但读取 CoTAC 自有的 per-frame 先验文件。
#
# CoTAC 的帧处理策略：lmms-eval load_video 仍做 fps 采样（保证 input_ids 的 <image>
# token 数量正确），但 CoTAC 忽略这个采样 tensor，转而从 video_path 流式读全部原始帧，
# 每批 32 帧处理后立即释放，不会 OOM。

import os
import json
import threading


class CoTACVideoContext:

    _lock = threading.Lock()

    _video_id: str = None
    _prior_root_dir: str = None
    _fps_int: int = 25
    _video_path: str = None   # 原始视频文件路径，供 CoTAC 流式解码使用

    @classmethod
    def set_video(cls, video_id: str, prior_root_dir: str, fps_int: int,
                  video_path: str = None):
        with cls._lock:
            cls._video_id = video_id
            cls._prior_root_dir = prior_root_dir
            cls._fps_int = fps_int
            cls._video_path = video_path

    @classmethod
    def get_video_id(cls) -> str:
        with cls._lock:
            return cls._video_id

    @classmethod
    def get_prior_dir(cls):
        with cls._lock:
            if cls._video_id is None or cls._prior_root_dir is None:
                return None
            return os.path.join(cls._prior_root_dir, str(cls._video_id))

    @classmethod
    def get_fps_int(cls) -> int:
        with cls._lock:
            return cls._fps_int

    @classmethod
    def get_video_path(cls) -> str:
        with cls._lock:
            return cls._video_path

    @classmethod
    def load_metadata(cls, prior_dir: str) -> dict:
        meta_path = os.path.join(prior_dir, "metadata.json")
        if not os.path.exists(meta_path):
            return {}
        with open(meta_path, "r") as f:
            return json.load(f)

    @classmethod
    def clear(cls):
        with cls._lock:
            cls._video_id = None
            cls._prior_root_dir = None
            cls._fps_int = 25
            cls._video_path = None
