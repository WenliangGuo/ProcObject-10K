"""
Inference script for Qwen3-VL models (4B / 8B / 30B-A3B) via vLLM.

Usage:
    # 1. Start vLLM server (see scripts/serve_vllm.sh)
    # 2. Run inference:
    python run_qwen3_vl.py \
        --model_name Qwen/Qwen3-VL-8B-Instruct \
        --data_file ../vqa_output/qa_results_filtered.json \
        --api_base http://localhost:8000/v1

Supported model names:
    Qwen/Qwen3-VL-4B-Instruct
    Qwen/Qwen3-VL-8B-Instruct
    Qwen/Qwen3-VL-30B-A3B-Instruct
"""

import argparse
import os
import sys
from typing import Any, Dict, List

from openai import OpenAI

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from models.base_model import BaseModelRunner, add_common_args


class Qwen3VLRunner(BaseModelRunner):
    def __init__(self, model_name: str, num_frames: int, api_base: str, max_tokens: int = 1024):
        super().__init__(model_name, num_frames)
        self.client = OpenAI(base_url=api_base, api_key="EMPTY")
        self.max_tokens = max_tokens

    def build_messages(
        self, system_prompt: str, question: str, frames_b64: List[Dict[str, str]]
    ) -> List[Dict]:
        # Build interleaved image + timestamp content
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
                },
            })
        user_content.append({"type": "text", "text": f"\nQuestion: {question}"})

        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]

    def call_model(self, messages: Any) -> str:
        resp = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            max_tokens=self.max_tokens,
            temperature=0,
        )
        return resp.choices[0].message.content


def main():
    parser = argparse.ArgumentParser(description="Run Qwen3-VL inference via vLLM")
    add_common_args(parser)
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen3-VL-8B-Instruct")
    parser.add_argument("--api_base", type=str, default="http://localhost:8000/v1")
    parser.add_argument("--max_tokens", type=int, default=1024)
    args = parser.parse_args()

    runner = Qwen3VLRunner(
        model_name=args.model_name,
        num_frames=args.num_frames,
        api_base=args.api_base,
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
