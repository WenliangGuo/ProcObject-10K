"""
Abstract base class for all benchmark model runners.

Every model script should subclass BaseModelRunner and implement:
    - build_messages(system_prompt, question, frames_b64)
    - call_model(messages) -> str

Supports batched inference: QA items sharing the same video clip are grouped
so frames are extracted only once per clip, and questions are sent concurrently.
"""

import abc
import os
import sys
import time
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from utils import (
    extract_frames,
    frames_to_base64,
    group_predictions_by_difficulty,
    load_qa_data,
    load_predictions,
    load_system_prompt,
    make_result_record,
    parse_model_response,
    save_predictions,
    get_output_path,
)


class BaseModelRunner(abc.ABC):
    """Base class for running inference with a VLM."""

    def __init__(self, model_name: str, num_frames: int = 64, blind: bool = False):
        self.model_name = model_name
        self.output_name = model_name  # used only for output filename; can be overridden
        self.num_frames = num_frames
        self.blind = blind

    @abc.abstractmethod
    def build_messages(
        self,
        system_prompt: str,
        question: str,
        frames_b64: List[Dict[str, str]],
    ) -> Any:
        """Build the model-specific message/prompt payload."""
        ...

    @abc.abstractmethod
    def call_model(self, messages: Any) -> str:
        """Send messages to the model and return the raw text response."""
        ...

    def _infer_single(
        self,
        item: Dict[str, Any],
        system_prompt: str,
        frames_b64: List[Dict[str, str]],
    ) -> Dict[str, Any]:
        """Run inference for a single QA item (thread-safe for API-based models)."""
        question = item["question"]
        try:
            messages = self.build_messages(system_prompt, question, frames_b64)
            raw_response = self.call_model(messages)
            parsed = parse_model_response(raw_response)
            return make_result_record(
                item, parsed["answer"], parsed["evidence"], self.model_name,
            )
        except Exception as e:
            print(f"  ERROR (id={item.get('id', '?')}): {e}")
            return make_result_record(item, f"ERROR: {e}", [], self.model_name)

    def run(
        self,
        data_path: str,
        output_dir: str,
        system_prompt_path: Optional[str] = None,
        resume: bool = True,
        batch_size: int = 8,
    ):
        """Run batched inference: group by clip, extract frames once, send questions concurrently."""
        system_prompt = load_system_prompt(system_prompt_path)
        qa_items = load_qa_data(data_path)
        output_path = get_output_path(output_dir, self.output_name)
        input_has_difficulty_split = any(
            item.get("difficulty", "") in {"easy", "hard"} for item in qa_items
        )

        # Resume support
        results = []
        done_keys = set()
        if resume and os.path.exists(output_path):
            results = load_predictions(output_path)
            done_keys = {r["id"] for r in results}
            print(f"Resuming: {len(done_keys)} items already done.")

        # Filter out already-done items
        pending = [item for item in qa_items if item.get("id", "") not in done_keys]
        print(f"Total: {len(qa_items)} | Done: {len(done_keys)} | Pending: {len(pending)}")

        # Group pending items by video clip (same frames)
        clip_groups = defaultdict(list)
        for item in pending:
            clip_key = (item["video_path"], item.get("clip_start", 0), item.get("clip_end", 0))
            clip_groups[clip_key].append(item)

        total_clips = len(clip_groups)
        processed_items = 0

        for clip_idx, (clip_key, items) in enumerate(clip_groups.items()):
            video_path, clip_start, clip_end = clip_key
            print(f"\n[Clip {clip_idx + 1}/{total_clips}] {os.path.basename(video_path)} "
                  f"({clip_start:.1f}-{clip_end:.1f}s) | {len(items)} questions")

            if self.blind:
                frames_b64 = []
            else:
                try:
                    frames = extract_frames(video_path, clip_start, clip_end, self.num_frames)
                    if not frames:
                        print(f"  WARNING: No frames extracted, skipping clip.")
                        for item in items:
                            results.append(make_result_record(
                                item, "ERROR: No frames extracted", [], self.model_name
                            ))
                        continue
                    frames_b64 = frames_to_base64(frames)
                except Exception as e:
                    print(f"  ERROR extracting frames: {e}")
                    for item in items:
                        results.append(make_result_record(
                            item, f"ERROR: {e}", [], self.model_name
                        ))
                    continue

            # Send all questions for this clip concurrently
            with ThreadPoolExecutor(max_workers=min(batch_size, len(items))) as executor:
                futures = {
                    executor.submit(self._infer_single, item, system_prompt, frames_b64): item
                    for item in items
                }
                for future in as_completed(futures):
                    item = futures[future]
                    record = future.result()
                    results.append(record)
                    processed_items += 1
                    print(f"  [{processed_items}/{len(pending)}] id={item.get('id', '?')} | "
                          f"{item['question'][:50]}...")
                    if processed_items % 10 == 0:
                        checkpoint_payload = (
                            group_predictions_by_difficulty(results)
                            if input_has_difficulty_split
                            else results
                        )
                        save_predictions(checkpoint_payload, output_path)
                        print(f"  [checkpoint] {len(results)} results saved.")

        final_payload = (
            group_predictions_by_difficulty(results)
            if input_has_difficulty_split
            else results
        )
        save_predictions(final_payload, output_path)
        print(f"\nDone. {len(results)} total results saved to {output_path}")


def add_common_args(parser: argparse.ArgumentParser):
    """Add arguments shared by all model scripts."""
    parser.add_argument(
        "--data_file", type=str, required=True,
        help="Path to QA annotation JSON (e.g. Object10k_QAs.json)",
    )
    parser.add_argument(
        "--output_dir", type=str, default="results",
        help="Directory to save predictions",
    )
    parser.add_argument(
        "--num_frames", type=int, default=64,
        help="Number of frames to sample per video clip (default: 64)",
    )
    parser.add_argument(
        "--batch_size", type=int, default=8,
        help="Number of concurrent questions per video clip (default: 8)",
    )
    parser.add_argument(
        "--system_prompt", type=str, default=None,
        help="Path to system prompt file (default: benchmark/system_prompt.txt)",
    )
    parser.add_argument(
        "--no_resume", action="store_true",
        help="Do not resume from existing results",
    )
    parser.add_argument(
        "--blind", action="store_true",
        help="Blind LLM mode: do not extract or send video frames; question-only.",
    )
