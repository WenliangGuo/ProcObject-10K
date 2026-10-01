"""Frame sampling shared by supervision extraction and training."""
from __future__ import annotations

import math
import os
from typing import List, Tuple

import numpy as np


def sample_gen_aligned_frames(video_path: str) -> Tuple[List[np.ndarray], List[int], float]:
    """Sample frames exactly as the generative forward (and Stage-1 SFT) see them.

    Mirrors qwen_vl_utils: `smart_nframes` at FPS (default 2.0) capped at
    FPS_MAX_FRAMES (default 48), then indices uniform over the whole clip. Using
    the same frames for the supervision `.npz` and for L_gen is what keeps the
    pseudo labels aligned with the visual tokens.

    Returns (frames, frame_indices, video_fps).
    """
    import decord
    decord.bridge.set_bridge("native")

    target_fps = float(os.environ.get("FPS", "2.0"))
    target_max = int(os.environ.get("FPS_MAX_FRAMES", "48"))

    vr = decord.VideoReader(video_path)
    total = len(vr)
    if total == 0:
        return [], [], 0.0
    video_fps = float(vr.get_avg_fps()) or 30.0

    # qwen_vl_utils.smart_nframes with FRAME_FACTOR=2, FPS_MIN_FRAMES=4
    frame_factor, min_frames = 2, 4
    max_frames = (min(target_max, total) // frame_factor) * frame_factor
    nframes = total / video_fps * target_fps
    nframes = min(min(max(nframes, min_frames), max(max_frames, frame_factor)), total)
    nframes = int(math.floor(nframes / frame_factor) * frame_factor)
    nframes = max(1, min(nframes, total))

    indices = np.linspace(0, total - 1, nframes).round().astype(np.int64).tolist()
    frames = vr.get_batch(indices).asnumpy()
    return [frames[i] for i in range(len(indices))], indices, video_fps
