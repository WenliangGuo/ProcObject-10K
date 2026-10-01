"""Shared helpers: frame extraction, response parsing, QA / prediction I/O."""

import base64
import json
import os
import re
from io import BytesIO
from typing import Any, Dict, List, Optional, Tuple

import cv2
from PIL import Image


# ── Frame extraction ─────────────────────────────────────────────────────────

def extract_frames(
    video_path: str,
    clip_start: float,
    clip_end: float,
    num_frames: int = 64,
    resize: Optional[Tuple[int, int]] = (512, 512),
    is_clip: bool = False,
) -> List[Dict[str, Any]]:
    """
    Uniformly sample *num_frames* from [clip_start, clip_end].

    Returns a list of dicts:
        {"image": PIL.Image, "timestamp": float}
    where timestamp is seconds relative to clip_start (0-based).

    *is_clip*: ``video_path`` is a cut clip spanning exactly [clip_start, clip_end].
    The last timestamp then falls on the clip's end, where a source video would
    still have a frame but the clip has none, so a failed read steps back up to a
    few frames instead of dropping the frame.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    clip_duration = clip_end - clip_start
    if clip_duration <= 0 or fps <= 0:
        cap.release()
        return []

    # Compute uniformly spaced timestamps (relative to clip start)
    if num_frames == 1:
        timestamps = [clip_duration / 2]
    else:
        timestamps = [clip_duration * i / (num_frames - 1) for i in range(num_frames)]

    frames = []
    for ts in timestamps:
        abs_time = clip_start + ts
        cap.set(cv2.CAP_PROP_POS_MSEC, abs_time * 1000)
        ret, frame = cap.read()
        back = 1
        while not ret and is_clip and back <= 5:
            cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, abs_time - back / fps) * 1000)
            ret, frame = cap.read()
            back += 1
        if not ret:
            continue
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(frame_rgb)
        if resize:
            img = img.resize(resize, Image.LANCZOS)
        frames.append({"image": img, "timestamp": round(ts, 2)})

    cap.release()
    return frames


def frames_to_base64(frames: List[Dict[str, Any]], fmt: str = "JPEG") -> List[Dict[str, str]]:
    """Convert frame dicts to base64-encoded strings."""
    results = []
    for f in frames:
        buf = BytesIO()
        f["image"].save(buf, format=fmt)
        b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
        results.append({
            "base64": b64,
            "timestamp": f["timestamp"],
            "mime": f"image/{fmt.lower()}",
        })
    return results


# ── Response parsing ─────────────────────────────────────────────────────────

def parse_model_response(raw_text: str) -> Dict[str, Any]:
    """
    Parse model output into {"answer": str, "evidence": list}.
    Handles JSON, markdown-fenced JSON, and plain text fallback.
    """
    text = raw_text.strip()

    # Strip markdown code fences
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    text = text.strip()

    # Try JSON parse
    try:
        parsed = json.loads(text)
        return {
            "answer": str(parsed.get("answer", "")),
            "evidence": parsed.get("evidence", []),
        }
    except json.JSONDecodeError:
        pass

    # Try to extract JSON object from text
    match = re.search(r'\{[^{}]*"answer"[^{}]*\}', text, re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group())
            return {
                "answer": str(parsed.get("answer", "")),
                "evidence": parsed.get("evidence", []),
            }
        except json.JSONDecodeError:
            pass

    # Fallback: use entire text as answer
    return {"answer": text, "evidence": []}


# ── I/O helpers ──────────────────────────────────────────────────────────────

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CLIP_DIR = os.path.join(REPO_ROOT, "data", "clips")
REASONINGS = ("Multi-hop Reasoning", "Needle-in-a-Haystack")


def load_qa_data(data_path: str, video_root: Optional[str] = None,
                 clip_dir: Optional[str] = None) -> List[Dict[str, Any]]:
    """Load QA records and point each one at its video.

    * clips (default): ``<clip_dir>/<clip_id>.mp4`` from preprocess/prepare_videos.py
      (`clip_dir` falls back to $PROCOBJECT_CLIP_DIR, then data/clips). The window
      becomes [0, clip_end - clip_start]; `evidence` is already relative to the
      clip start.
    * source videos: `video_root` (or $PROCOBJECT_VIDEO_ROOT) laid out like
      `video_path`; the window is seeked inside the full video. This is how the
      paper tables were produced; on the fine-tuned model both modes agree within
      run-to-run noise.
    """
    with open(data_path) as f:
        records = json.load(f)
    root = video_root or os.environ.get("PROCOBJECT_VIDEO_ROOT")
    if root and clip_dir:
        raise ValueError("pass either a clip dir or a video root, not both")
    if root:
        for r in records:
            r["video_path"] = os.path.join(root, r["video_path"])
        return records
    cdir = clip_dir or os.environ.get("PROCOBJECT_CLIP_DIR") or DEFAULT_CLIP_DIR
    for r in records:
        r["video_path"] = os.path.join(cdir, f"{r['clip_id']}.mp4")
        r["clip_end"] = round(float(r["clip_end"]) - float(r["clip_start"]), 3)
        r["clip_start"] = 0.0
        r["is_clip"] = True
    return records


def load_predictions(pred_path: str) -> List[Dict[str, Any]]:
    with open(pred_path) as f:
        return json.load(f)


def save_predictions(results: List[Dict[str, Any]], output_path: str) -> None:
    """Atomic write."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path + ".tmp", "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    os.replace(output_path + ".tmp", output_path)


def get_output_path(results_dir: str, model_name: str) -> str:
    return os.path.join(results_dir, f"{model_name.replace('/', '_').replace(' ', '_')}_predictions.json")


def load_system_prompt(prompt_path: Optional[str] = None) -> str:
    if prompt_path is None:
        prompt_path = os.path.join(os.path.dirname(__file__), "prompts", "system_prompt.txt")
    with open(prompt_path) as f:
        return f.read().strip()


def make_result_record(item: Dict[str, Any], predicted_answer: str, predicted_evidence: List,
                       model_name: str) -> Dict[str, Any]:
    return {
        "id": item["id"], "clip_id": item.get("clip_id", ""), "qa_type": item["qa_type"],
        "reasoning": item["reasoning"], "question": item["question"], "answer": item["answer"],
        "evidence": item["evidence"], "predicted_answer": predicted_answer,
        "predicted_evidence": predicted_evidence, "model": model_name,
        "domain": item.get("domain", ""), "task": item.get("task", ""), "source": item.get("source", ""),
    }
