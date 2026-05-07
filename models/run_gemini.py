"""
Inference script for Google Gemini models via Gemini API.

Usage:
    export GOOGLE_API_KEY=...
    python run_gemini.py \
        --model_name gemini-3.1-flash-lite-preview \
        --data_file ../vqa_output/qa_results_filtered.json

Requires: pip install google-genai
"""

import argparse
import base64
import os
import sys
import time
from typing import Any, Dict, List

from google import genai
from google.genai import types

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from models.base_model import BaseModelRunner, add_common_args


class GeminiRunner(BaseModelRunner):
    def __init__(self, model_name: str, num_frames: int, max_tokens: int = 1024):
        super().__init__(model_name, num_frames)
        self.client = genai.Client()  # uses GOOGLE_API_KEY env var
        self.max_tokens = max_tokens

    def build_messages(
        self, system_prompt: str, question: str, frames_b64: List[Dict[str, str]]
    ) -> Dict[str, Any]:
        """Build Gemini-compatible content parts."""
        parts = []
        for f in frames_b64:
            image_bytes = base64.b64decode(f["base64"])
            parts.append(types.Part.from_text(text=f"[Timestamp: {f['timestamp']}s]"))
            parts.append(types.Part.from_bytes(data=image_bytes, mime_type=f["mime"]))
        parts.append(types.Part.from_text(text=f"\nQuestion: {question}"))

        return {
            "system_prompt": system_prompt,
            "parts": parts,
        }

    def call_model(self, messages: Any) -> str:
        max_retries = 5
        for attempt in range(max_retries):
            try:
                response = self.client.models.generate_content(
                    model=self.model_name,
                    contents=types.Content(
                        role="user",
                        parts=messages["parts"],
                    ),
                    config=types.GenerateContentConfig(
                        system_instruction=messages["system_prompt"],
                        max_output_tokens=self.max_tokens,
                        temperature=0,
                    ),
                )
                return response.text
            except Exception as e:
                if "429" in str(e) or "quota" in str(e).lower():
                    wait = 2 ** attempt
                    print(f"  Rate limited, retrying in {wait}s...")
                    time.sleep(wait)
                else:
                    raise
        raise RuntimeError("Max retries exceeded for Gemini API")


def main():
    parser = argparse.ArgumentParser(description="Run Gemini inference via Google API")
    add_common_args(parser)
    parser.add_argument("--model_name", type=str, default="gemini-3.1-flash-lite-preview")
    parser.add_argument("--max_tokens", type=int, default=1024)
    args = parser.parse_args()

    runner = GeminiRunner(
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
