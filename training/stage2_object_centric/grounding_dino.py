"""Phrase-grounded detection with Grounding DINO (IDEA-Research/grounding-dino-base)."""
from __future__ import annotations

from typing import List

import numpy as np
import torch
from PIL import Image


class GroundingDINO:
    def __init__(self, model_name: str, box_threshold: float, text_threshold: float, device: str):
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.box_threshold = box_threshold
        self.text_threshold = text_threshold
        self.device = device
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_name).to(device).eval()

    def detect_batch(self, frames: List[np.ndarray], phrases: List[str], chunk_size: int = 16) -> List[List[dict]]:
        """Detect `phrases` in every frame.

        Returns, per frame, a list of {"phrase", "box_xyxy" (normalized 0..1), "score"}.
        Frames are processed in chunks so 48 frames fit on a 48 GB GPU.
        """
        if not phrases:
            return [[] for _ in frames]
        out: List[List[dict]] = []
        for s in range(0, len(frames), chunk_size):
            out.extend(self._detect(frames[s:s + chunk_size], phrases))
        return out

    @torch.no_grad()
    def _detect(self, frames: List[np.ndarray], phrases: List[str]) -> List[List[dict]]:
        imgs = [Image.fromarray(f) for f in frames]
        sizes = [img.size for img in imgs]  # (W, H)
        text = ". ".join(p.lower().strip(" .") for p in phrases) + "."
        inputs = self.processor(images=imgs, text=[text] * len(imgs), return_tensors="pt",
                                padding=True).to(self.device)
        outputs = self.model(**inputs)
        results = self.processor.post_process_grounded_object_detection(
            outputs,
            input_ids=inputs.input_ids,
            threshold=self.box_threshold,
            text_threshold=self.text_threshold,
            target_sizes=[(h, w) for (w, h) in sizes],
        )
        dets = []
        for (w, h), res in zip(sizes, results):
            dets.append([
                {"phrase": str(label),
                 "box_xyxy": [x1 / w, y1 / h, x2 / w, y2 / h],
                 "score": float(score)}
                for (x1, y1, x2, y2), score, label in zip(
                    res["boxes"].tolist(), res["scores"].tolist(), res["labels"])
            ])
        return dets
