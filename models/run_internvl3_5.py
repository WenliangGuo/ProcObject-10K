"""
Inference script for InternVL3.5 models (4B / 8B / 14B / 38B) via vLLM.

Usage:
    python run_internvl3_5.py \
        --model_name OpenGVLab/InternVL3_5-8B \
        --data_file ../vqa_output/qa_results_filtered.json \
        --api_base http://localhost:8000/v1

Supported model names:
    OpenGVLab/InternVL3_5-4B
    OpenGVLab/InternVL3_5-8B
    OpenGVLab/InternVL3_5-14B
    OpenGVLab/InternVL3_5-38B
"""

import argparse
import os
import sys
from typing import Any, Dict, List

from openai import OpenAI

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from models.base_model import BaseModelRunner, add_common_args


class InternVL35Runner(BaseModelRunner):
    def __init__(self, model_name: str, num_frames: int, api_base: str, max_tokens: int = 1024):
        super().__init__(model_name, num_frames)
        self.client = OpenAI(base_url=api_base, api_key="EMPTY")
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
    parser = argparse.ArgumentParser(description="Run InternVL3.5 inference via vLLM")
    add_common_args(parser)
    parser.add_argument("--model_name", type=str, default="OpenGVLab/InternVL3_5-8B")
    parser.add_argument("--api_base", type=str, default="http://localhost:8000/v1")
    parser.add_argument("--max_tokens", type=int, default=1024)
    args = parser.parse_args()

    runner = InternVL35Runner(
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
