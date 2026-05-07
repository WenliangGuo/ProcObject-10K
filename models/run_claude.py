"""
Inference script for Anthropic Claude models via Anthropic API.

Usage:
    export ANTHROPIC_API_KEY=...
    python run_claude.py \
        --model_name claude-sonnet-4-6 \
        --data_file ../vqa_output/qa_results_filtered.json

Requires: pip install anthropic
"""

import argparse
import os
import sys
import time
from typing import Any, Dict, List

import anthropic

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from models.base_model import BaseModelRunner, add_common_args


class ClaudeRunner(BaseModelRunner):
    def __init__(self, model_name: str, num_frames: int, max_tokens: int = 1024):
        super().__init__(model_name, num_frames)
        self.client = anthropic.Anthropic()  # uses ANTHROPIC_API_KEY env var
        self.max_tokens = max_tokens

    def build_messages(
        self, system_prompt: str, question: str, frames_b64: List[Dict[str, str]]
    ) -> Dict[str, Any]:
        """Build Anthropic-compatible message payload."""
        user_content = []
        for f in frames_b64:
            user_content.append({
                "type": "text",
                "text": f"[Timestamp: {f['timestamp']}s]",
            })
            user_content.append({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": f["mime"],
                    "data": f["base64"],
                },
            })
        user_content.append({"type": "text", "text": f"\nQuestion: {question}"})

        return {
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_content}],
        }

    def call_model(self, messages: Any) -> str:
        max_retries = 5
        for attempt in range(max_retries):
            try:
                resp = self.client.messages.create(
                    model=self.model_name,
                    system=messages["system"],
                    messages=messages["messages"],
                    max_tokens=self.max_tokens,
                    temperature=0,
                )
                return resp.content[0].text
            except anthropic.RateLimitError:
                wait = 2 ** attempt
                print(f"  Rate limited, retrying in {wait}s...")
                time.sleep(wait)
        raise RuntimeError("Max retries exceeded for Anthropic API")


def main():
    parser = argparse.ArgumentParser(description="Run Claude inference via Anthropic API")
    add_common_args(parser)
    parser.add_argument("--model_name", type=str, default="claude-sonnet-4-6")
    parser.add_argument("--max_tokens", type=int, default=1024)
    args = parser.parse_args()

    runner = ClaudeRunner(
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
