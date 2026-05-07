"""
Inference script for OpenAI GPT models (GPT-5.4 mini) via OpenAI API.

Usage:
    export OPENAI_API_KEY=sk-...
    python run_gpt.py \
        --model_name gpt-5.4-mini \
        --data_file ../vqa_output/qa_results_filtered.json

Requires: pip install openai
"""

import argparse
import os
import sys
import time
from typing import Any, Dict, List

from openai import OpenAI, RateLimitError

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from models.base_model import BaseModelRunner, add_common_args


class GPTRunner(BaseModelRunner):
    def __init__(self, model_name: str, num_frames: int, max_tokens: int = 1024):
        super().__init__(model_name, num_frames)
        self.client = OpenAI()  # uses OPENAI_API_KEY env var
        self.max_tokens = max_tokens

    def build_messages(
        self, system_prompt: str, question: str, frames_b64: List[Dict[str, str]]
    ) -> List[Dict]:
        user_content = []
        for f in frames_b64:
            user_content.append({
                "type": "text",
                "text": f"[Timestamp: {f['timestamp']}s]",
            })
            user_content.append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:{f['mime']};base64,{f['base64']}",
                    "detail": "low",
                },
            })
        user_content.append({"type": "text", "text": f"\nQuestion: {question}"})

        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]

    def call_model(self, messages: Any) -> str:
        max_retries = 5
        for attempt in range(max_retries):
            try:
                token_kwarg = (
                    {"max_completion_tokens": self.max_tokens}
                    if self.model_name.startswith("gpt-5")
                    else {"max_tokens": self.max_tokens}
                )
                resp = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=messages,
                    **token_kwarg,
                    temperature=0,
                )
                return resp.choices[0].message.content
            except RateLimitError:
                wait = 2 ** attempt
                print(f"  Rate limited, retrying in {wait}s...")
                time.sleep(wait)
        raise RuntimeError("Max retries exceeded for OpenAI API")


def main():
    parser = argparse.ArgumentParser(description="Run GPT inference via OpenAI API")
    add_common_args(parser)
    parser.add_argument("--model_name", type=str, default="gpt-5.4-mini")
    parser.add_argument("--max_tokens", type=int, default=1024)
    args = parser.parse_args()

    runner = GPTRunner(
        model_name=args.model_name,
        num_frames=args.num_frames,
        max_tokens=args.max_tokens,
    )
    runner.run(
        data_path=args.data_file,
        output_dir=args.output_dir,
        system_prompt_path=args.system_prompt,
        resume=not args.no_resume,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
