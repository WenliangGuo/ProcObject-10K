"""
Shared utilities for benchmark inference and evaluation.
- Video frame extraction
- Standardized I/O helpers
- Response parsing
"""

import base64
import json
import os
import re
from io import BytesIO
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image


# ── Frame extraction ─────────────────────────────────────────────────────────

def extract_frames(
    video_path: str,
    clip_start: float,
    clip_end: float,
    num_frames: int = 100,
    resize: Optional[Tuple[int, int]] = (512, 512),
) -> List[Dict[str, Any]]:
    """
    Uniformly sample *num_frames* from [clip_start, clip_end].

    Returns a list of dicts:
        {"image": PIL.Image, "timestamp": float}
    where timestamp is seconds relative to clip_start (0-based).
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

def _flatten_records(payload: Union[List[Dict[str, Any]], Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Flatten list/dict payload into a list of records."""
    if isinstance(payload, list):
        return payload
    if not isinstance(payload, dict):
        return []

    items: List[Dict[str, Any]] = []

    # Special case: split-by-difficulty format {"easy":[...], "hard":[...]}
    if "easy" in payload or "hard" in payload:
        for bucket in ("easy", "hard"):
            qa_list = payload.get(bucket, [])
            if isinstance(qa_list, list):
                for item in qa_list:
                    if not isinstance(item, dict):
                        continue
                    row = dict(item)
                    row.setdefault("difficulty", bucket)
                    items.append(row)
        return items

    # Generic dict keyed by id or split name
    for key, qa_list in payload.items():
        if isinstance(qa_list, list):
            for item in qa_list:
                if not isinstance(item, dict):
                    continue
                row = dict(item)
                row.setdefault("id", key)
                items.append(row)
        elif isinstance(qa_list, dict):
            row = dict(qa_list)
            row.setdefault("id", key)
            items.append(row)
    return items


def load_qa_data(data_path: str) -> List[Dict[str, Any]]:
    """Load QA data from list, dict-by-id, or easy/hard-split JSON."""
    with open(data_path, "r") as f:
        data = json.load(f)
    return _flatten_records(data)


def load_predictions(pred_path: str) -> List[Dict[str, Any]]:
    """Load prediction results and flatten easy/hard-split payload if needed."""
    with open(pred_path, "r") as f:
        payload = json.load(f)
    return _flatten_records(payload)


def save_predictions(results: Union[List[Dict[str, Any]], Dict[str, Any]], output_path: str):
    """Save prediction results atomically."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    tmp = output_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    os.replace(tmp, output_path)


def group_predictions_by_difficulty(results: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    """Group prediction records into easy/hard buckets by `difficulty` field."""
    grouped: Dict[str, List[Dict[str, Any]]] = {"easy": [], "hard": []}
    for row in results:
        difficulty = row.get("difficulty", "")
        if difficulty in grouped:
            grouped[difficulty].append(row)
    return grouped


def get_output_path(results_dir: str, model_name: str) -> str:
    """Standardized output file path for a model."""
    safe_name = model_name.replace("/", "_").replace(" ", "_")
    return os.path.join(results_dir, f"{safe_name}_predictions.json")


def load_system_prompt(prompt_path: Optional[str] = None) -> str:
    """Load the system prompt for inference."""
    if prompt_path is None:
        prompt_path = os.path.join(os.path.dirname(__file__), "system_prompt.txt")
    with open(prompt_path, "r") as f:
        return f.read().strip()


# ── Standardized output record ───────────────────────────────────────────────

def make_result_record(
    item: Dict[str, Any],
    predicted_answer: str,
    predicted_evidence: List,
    model_name: str,
) -> Dict[str, Any]:
    """Create a standardized prediction record."""
    return {
        "id": item.get("id", ""),
        "qa_type": item.get("qa_type", ""),
        "question": item.get("question", ""),
        "answer": item.get("answer", ""),
        "evidence": item.get("evidence", []),
        "predicted_answer": predicted_answer,
        "predicted_evidence": predicted_evidence,
        "difficulty": item.get("difficulty", ""),
        "model": model_name,
        "domain": item.get("domain", ""),
        "task": item.get("task", ""),
        "source": item.get("source", ""),
    }
