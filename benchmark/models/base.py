"""Base class of all model runners.

A runner implements `build_messages(system_prompt, question, frames)` and
`call_model(messages) -> str`. `run()` handles the rest: questions about the
same clip share one frame extraction and are sent concurrently, progress is
saved every 10 answers, and a re-run resumes from the existing prediction file.
"""

import abc
import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional

from utils import (extract_frames, frames_to_base64, get_output_path, load_predictions, load_qa_data,
                   load_system_prompt, make_result_record, parse_model_response, save_predictions)


class BaseRunner(abc.ABC):
    def __init__(self, model_name: str, num_frames: int, blind: bool = False):
        self.model_name = model_name
        self.output_name = model_name
        self.num_frames = num_frames
        self.blind = blind

    @abc.abstractmethod
    def build_messages(self, system_prompt: str, question: str, frames_b64: List[Dict[str, str]]) -> Any:
        ...

    @abc.abstractmethod
    def call_model(self, messages: Any) -> str:
        ...

    def _answer(self, item: Dict[str, Any], system_prompt: str, frames_b64) -> Dict[str, Any]:
        try:
            parsed = parse_model_response(self.call_model(
                self.build_messages(system_prompt, item["question"], frames_b64)))
            return make_result_record(item, parsed["answer"], parsed["evidence"], self.model_name)
        except Exception as e:
            print(f"  ERROR (id={item.get('id', '?')}): {e}")
            return make_result_record(item, f"ERROR: {e}", [], self.model_name)

    def run(self, data_path: str, output_dir: str, system_prompt_path: Optional[str] = None,
            resume: bool = True, batch_size: int = 8, video_root: Optional[str] = None,
            clip_dir: Optional[str] = None):
        system_prompt = load_system_prompt(system_prompt_path)
        items = load_qa_data(data_path, video_root=video_root, clip_dir=clip_dir)
        output_path = get_output_path(output_dir, self.output_name)
        if not self.blind:
            videos = {it["video_path"] for it in items}
            missing = sorted(v for v in videos if not os.path.exists(v))
            if missing:
                print(f"WARNING: {len(missing)}/{len(videos)} videos not found (e.g. {missing[0]}); "
                      f"their questions are recorded as errors. Run preprocess/prepare_videos.py first.")

        results = load_predictions(output_path) if resume and os.path.exists(output_path) else []
        # failed answers (missing video, API/server error) are retried on every run
        results = [r for r in results if not str(r["predicted_answer"]).startswith("ERROR:")]
        done = {r["id"] for r in results}
        pending = [it for it in items if it["id"] not in done]
        print(f"Total: {len(items)} | done: {len(done)} | pending: {len(pending)}")

        by_clip = defaultdict(list)
        for it in pending:
            by_clip[(it["video_path"], it["clip_start"], it["clip_end"])].append(it)

        n_done = 0
        for ci, ((video, start, end), clip_items) in enumerate(by_clip.items(), 1):
            print(f"\n[Clip {ci}/{len(by_clip)}] {os.path.basename(video)} ({start:.1f}-{end:.1f}s) "
                  f"| {len(clip_items)} questions")
            frames_b64 = []
            if not self.blind:
                try:
                    frames = extract_frames(video, start, end, self.num_frames,
                                            is_clip=clip_items[0].get("is_clip", False))
                    if not frames:
                        raise RuntimeError("no frames extracted")
                    frames_b64 = frames_to_base64(frames)
                except Exception as e:
                    print(f"  ERROR extracting frames: {e}")
                    results += [make_result_record(it, f"ERROR: {e}", [], self.model_name) for it in clip_items]
                    continue

            with ThreadPoolExecutor(max_workers=min(batch_size, len(clip_items))) as pool:
                futures = {pool.submit(self._answer, it, system_prompt, frames_b64): it for it in clip_items}
                for fut in as_completed(futures):
                    results.append(fut.result())
                    n_done += 1
                    print(f"  [{n_done}/{len(pending)}] id={futures[fut]['id']}")
                    if n_done % 10 == 0:
                        save_predictions(results, output_path)

        save_predictions(results, output_path)
        n_err = sum(str(r["predicted_answer"]).startswith("ERROR:") for r in results)
        print(f"\nDone. {len(results)} predictions -> {output_path}"
              + (f"\nWARNING: {n_err} failed (ERROR); re-run the same command to retry them." if n_err else ""))
