"""Model runners: one class per API family.

Every runner sends the same content: the system prompt, then for each frame a
"[Timestamp: <t>s]" text part followed by the image, then the question; greedy
decoding (temperature 0).
"""

import base64
import time
from typing import Dict, List

from models.base import BaseRunner


def _interleaved(frames_b64: List[Dict[str, str]], image_part) -> List[Dict]:
    content = []
    for f in frames_b64:
        content.append({"type": "text", "text": f"[Timestamp: {f['timestamp']}s]"})
        content.append(image_part(f))
    return content


class VLLMRunner(BaseRunner):
    """Any open-source VLM behind a vLLM OpenAI-compatible server (Qwen3-VL, InternVL3.5, ...)."""

    def __init__(self, model_name: str, num_frames: int, api_base: str, max_tokens: int = 1024):
        super().__init__(model_name, num_frames)
        from openai import OpenAI
        self.client = OpenAI(base_url=api_base, api_key="EMPTY")
        self.max_tokens = max_tokens

    def build_messages(self, system_prompt, question, frames_b64):
        content = _interleaved(frames_b64, lambda f: {
            "type": "image_url", "image_url": {"url": f"data:{f['mime']};base64,{f['base64']}"}})
        content.append({"type": "text", "text": f"\nQuestion: {question}"})
        return [{"role": "system", "content": system_prompt}, {"role": "user", "content": content}]

    def call_model(self, messages):
        resp = self.client.chat.completions.create(model=self.model_name, messages=messages,
                                                   max_tokens=self.max_tokens, temperature=0.0)
        return resp.choices[0].message.content


class TextLLMRunner(BaseRunner):
    """Text-only LLM behind a vLLM server — the blind (question-only) baseline."""

    def __init__(self, model_name: str, api_base: str, max_tokens: int = 1024):
        super().__init__(model_name, num_frames=0, blind=True)
        from openai import OpenAI
        self.client = OpenAI(base_url=api_base, api_key="EMPTY")
        self.max_tokens = max_tokens

    def build_messages(self, system_prompt, question, frames_b64):
        return [{"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Question: {question}"}]

    def call_model(self, messages):
        for attempt in range(5):
            try:
                resp = self.client.chat.completions.create(model=self.model_name, messages=messages,
                                                           max_tokens=self.max_tokens, temperature=0)
                return resp.choices[0].message.content
            except Exception as e:
                print(f"  API error ({type(e).__name__}: {e}); retrying in {2 ** attempt}s")
                time.sleep(2 ** attempt)
        raise RuntimeError(f"max retries exceeded for {self.model_name}")


class GPTRunner(BaseRunner):
    """OpenAI API (reads OPENAI_API_KEY). Images are sent with detail="low"."""

    def __init__(self, model_name: str, num_frames: int, max_tokens: int = 1024):
        super().__init__(model_name, num_frames)
        from openai import OpenAI
        self.client = OpenAI()
        self.max_tokens = max_tokens

    def build_messages(self, system_prompt, question, frames_b64):
        content = _interleaved(frames_b64, lambda f: {
            "type": "image_url",
            "image_url": {"url": f"data:{f['mime']};base64,{f['base64']}", "detail": "low"}})
        content.append({"type": "text", "text": f"\nQuestion: {question}"})
        return [{"role": "system", "content": system_prompt}, {"role": "user", "content": content}]

    def call_model(self, messages):
        from openai import APIConnectionError, APITimeoutError, InternalServerError, RateLimitError
        budget = ({"max_completion_tokens": self.max_tokens} if self.model_name.startswith("gpt-5")
                  else {"max_tokens": self.max_tokens})
        for attempt in range(5):
            try:
                choice = self.client.chat.completions.create(
                    model=self.model_name, messages=messages, temperature=0, **budget).choices[0]
                if choice.finish_reason == "length" and not (choice.message.content or "").strip():
                    raise RuntimeError(f"empty answer: the {self.max_tokens}-token budget ran out")
                return choice.message.content
            except (RateLimitError, APIConnectionError, APITimeoutError, InternalServerError) as e:
                print(f"  {type(e).__name__}, retrying in {2 ** attempt}s")
                time.sleep(2 ** attempt)
        raise RuntimeError("max retries exceeded for the OpenAI API")


class ClaudeRunner(BaseRunner):
    """Anthropic API (reads ANTHROPIC_API_KEY)."""

    def __init__(self, model_name: str, num_frames: int, max_tokens: int = 1024):
        super().__init__(model_name, num_frames)
        import anthropic
        self.anthropic = anthropic
        self.client = anthropic.Anthropic()
        self.max_tokens = max_tokens

    def build_messages(self, system_prompt, question, frames_b64):
        content = _interleaved(frames_b64, lambda f: {
            "type": "image", "source": {"type": "base64", "media_type": f["mime"], "data": f["base64"]}})
        content.append({"type": "text", "text": f"\nQuestion: {question}"})
        return {"system": system_prompt, "messages": [{"role": "user", "content": content}]}

    def call_model(self, messages):
        for attempt in range(5):
            try:
                resp = self.client.messages.create(model=self.model_name, system=messages["system"],
                                                   messages=messages["messages"],
                                                   max_tokens=self.max_tokens, temperature=0)
                return resp.content[0].text
            except (self.anthropic.RateLimitError, self.anthropic.APIConnectionError,
                    self.anthropic.InternalServerError) as e:  # includes 529 "overloaded"
                print(f"  {type(e).__name__}, retrying in {2 ** attempt}s")
                time.sleep(2 ** attempt)
        raise RuntimeError("max retries exceeded for the Anthropic API")


class GeminiRunner(BaseRunner):
    """Google Gemini API (reads GOOGLE_API_KEY)."""

    def __init__(self, model_name: str, num_frames: int, max_tokens: int = 1024):
        super().__init__(model_name, num_frames)
        from google import genai
        from google.genai import errors, types
        self.client, self.errors, self.types = genai.Client(), errors, types
        self.max_tokens = max_tokens

    def build_messages(self, system_prompt, question, frames_b64):
        t = self.types
        parts = []
        for f in frames_b64:
            parts.append(t.Part.from_text(text=f"[Timestamp: {f['timestamp']}s]"))
            parts.append(t.Part.from_bytes(data=base64.b64decode(f["base64"]), mime_type=f["mime"]))
        parts.append(t.Part.from_text(text=f"\nQuestion: {question}"))
        return {"system_prompt": system_prompt, "parts": parts}

    def call_model(self, messages):
        t = self.types
        for attempt in range(5):
            try:
                return self.client.models.generate_content(
                    model=self.model_name,
                    contents=t.Content(role="user", parts=messages["parts"]),
                    config=t.GenerateContentConfig(system_instruction=messages["system_prompt"],
                                                   max_output_tokens=self.max_tokens, temperature=0),
                ).text
            except self.errors.APIError as e:  # retry rate limits and server errors
                if e.code != 429 and not isinstance(e, self.errors.ServerError):
                    raise
                print(f"  API error {e.code}, retrying in {2 ** attempt}s")
                time.sleep(2 ** attempt)
        raise RuntimeError("max retries exceeded for the Gemini API")
