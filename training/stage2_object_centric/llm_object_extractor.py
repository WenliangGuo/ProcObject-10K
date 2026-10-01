"""Supporting-object phrases for a QA pair, from a text-only LLM (vLLM).

Given the question, answer and evidence ranges, the LLM lists at most
`max_objects` short noun phrases naming the concrete objects needed to answer
the question; they become Grounding DINO queries. Used only to (re)generate
object_phrases.json (scripts/extract_phrases.py).
"""
from __future__ import annotations

import json
import re
from typing import List

SYSTEM_PROMPT = """You analyze a video question-answering example and identify ONLY
the concrete, visible objects that are strictly required to answer the question.

Rules:
- Return at most {max_objects} noun phrases.
- Each phrase must be <=3 words and refer to a physically visible, concrete object.
- Do not include people, actions, attributes, or abstract concepts.
- If no concrete supporting object exists (e.g. purely relational/counting), return an empty list.
- Respond with a JSON object: {{"objects": ["phrase1", "phrase2", ...]}}.
"""

USER_TEMPLATE = """Question: {question}

Answer: {answer}

{evidence_block}Return only the JSON object."""


def parse_objects(text: str) -> List[str]:
    """JSON object list from the model output; tolerant to the malformed endings Qwen3.5 produces."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        try:
            return list(json.loads(text[start:end + 1]).get("objects", []) or [])
        except json.JSONDecodeError:
            pass
    m = re.search(r'"objects"\s*:\s*\[(.*?)(?:\]|$)', text, re.DOTALL)
    if m:
        return re.findall(r'"([^"\\]*(?:\\.[^"\\]*)*)"', m.group(1))
    raise ValueError(f"no JSON object in: {text!r}")


class LLMObjectExtractor:
    def __init__(self, model: str = "Qwen/Qwen3.5-9B", max_objects: int = 5, tensor_parallel_size: int = 1):
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams

        self.max_objects = max_objects
        self.tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
        self.llm = LLM(model=model, trust_remote_code=True, enforce_eager=True, dtype="bfloat16",
                       tensor_parallel_size=tensor_parallel_size, max_model_len=8192,
                       gpu_memory_utilization=0.9)
        # Qwen3.5's recommended sampling (as used for the released phrases)
        self.sampling = SamplingParams(temperature=1.0, top_p=0.95, top_k=20,
                                       presence_penalty=1.5, max_tokens=4096)

    def _prompt(self, question: str, answer: str, evidence) -> str:
        ev = f"Evidence time ranges (seconds): {evidence}\n\n" if evidence else ""
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT.format(max_objects=self.max_objects)},
            {"role": "user", "content": USER_TEMPLATE.format(question=question, answer=answer, evidence_block=ev)},
        ]
        return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                  enable_thinking=False)

    def extract_batch(self, items: List[dict]) -> List[List[str]]:
        """items: [{question, answer, evidence}] -> phrase list per item ([] on a parse failure)."""
        prompts = [self._prompt(it["question"], it["answer"], it.get("evidence")) for it in items]
        results = []
        for out in self.llm.generate(prompts, self.sampling):
            try:
                objects = [str(o).strip() for o in parse_objects(out.outputs[0].text) if str(o).strip()]
            except ValueError:
                objects = []
            results.append(objects[:self.max_objects])
        return results
