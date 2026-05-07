"""
Inference script for text-only open-source LLMs (e.g. Qwen3-32B, Llama-3.2-3B-Instruct)
served via a vLLM OpenAI-compatible endpoint. Blind by construction: no images sent.

Usage:
    bash scripts/serve_vllm.sh Qwen/Qwen3-32B 8000 0,1,2,3
    python run_inference.py \
        --model_type text_llm \
        --model_name Qwen/Qwen3-32B \
        --data_file Object10K_dataset/testing.json \
        --api_base http://localhost:8000/v1 \
        --blind
"""

import os
import sys
import time
from typing import Any, Dict, List

from openai import OpenAI

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from models.base_model import BaseModelRunner


class TextLLMRunner(BaseModelRunner):
    """Text-only LLM runner using a vLLM OpenAI-compatible endpoint (always blind)."""

    def __init__(self, model_name: str, api_base: str, max_tokens: int = 1024):
        # num_frames is irrelevant; force blind=True
        super().__init__(model_name, num_frames=0, blind=True)
        self.client = OpenAI(api_key="EMPTY", base_url=api_base)
        self.max_tokens = max_tokens

    def build_messages(
        self, system_prompt: str, question: str, frames_b64: List[Dict[str, str]]
    ) -> List[Dict]:
        # frames_b64 is always [] in blind mode
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Question: {question}"},
        ]

    def call_model(self, messages: Any) -> str:
        max_retries = 5
        for attempt in range(max_retries):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=messages,
                    max_tokens=self.max_tokens,
                    temperature=0,
                )
                return resp.choices[0].message.content
            except Exception as e:
                wait = 2 ** attempt
                print(f"  API error ({type(e).__name__}: {e}); retrying in {wait}s...")
                time.sleep(wait)
        raise RuntimeError(f"Max retries exceeded for {self.model_name}")
