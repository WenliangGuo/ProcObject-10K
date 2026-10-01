"""Qwen3-VL with the Stage-2 LoRA and the two auxiliary heads.

* `forward_generative` computes L_gen on the full video prompt (the Stage-1
  objective).
* `forward_aux` re-encodes the supervision frames with the vision tower and
  scores them with the spatial / temporal heads. The heads see per-frame patch
  features at the vision tower's own grid, so the pseudo labels align exactly.

The heads are training-only; `merge_stage2.py` drops them.
"""
from __future__ import annotations

import math
import os
import re
from typing import List

import torch
import torch.nn as nn
from PIL import Image

from aux_heads import SpatialHead, TemporalHead
from frame_sampler import sample_gen_aligned_frames

VISION_KEYS = (".visual.", ".vision_tower.", ".vision_model.")
ALIGNER_KEYS = (".multi_modal_projector.", ".merger.", ".aligner.")


def _rprint(*a, **kw) -> None:
    if os.environ.get("RANK", "0") == "0":
        print(*a, **kw)


class Qwen3VLObjectCentric(nn.Module):
    def __init__(self, base_ckpt: str, lora_rank: int, lora_alpha: int, vision_lora_top_ratio: float):
        super().__init__()
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.processor = AutoProcessor.from_pretrained(base_ckpt)
        # Frames are sampled by frame_sampler; stop the processor from resampling them.
        self.processor.video_processor.do_sample_frames = False
        # Pixel budget per frame (VIDEO_MAX_TOKEN_NUM tokens of 32x32 px), the same for the
        # L_gen video and the auxiliary still frames. The video processor takes a total over
        # all frames (transformers 5.x), hence x FPS_MAX_FRAMES.
        per_frame = int(os.environ.get("VIDEO_MAX_TOKEN_NUM", "448")) * 32 * 32
        for proc, budget in ((self.processor.image_processor, per_frame),
                             (self.processor.video_processor,
                              per_frame * int(os.environ.get("FPS_MAX_FRAMES", "48")))):
            proc.size.longest_edge = budget
            proc.size.shortest_edge = 32 * 32

        base = AutoModelForImageTextToText.from_pretrained(
            base_ckpt, torch_dtype=torch.bfloat16, attn_implementation="flash_attention_2")
        base.config.use_cache = False
        lang = r"model\.language_model(?=\.).*\.(down_proj|up_proj|o_proj|q_proj|k_proj|v_proj|gate_proj)"
        vision = (r"model\.(?:visual|vision_tower|vision_model)(?=\.).*(?:blocks|layers|encoder\.layers)\.\d+\."
                  r".*\.(q_proj|k_proj|v_proj|o_proj|qkv|proj|fc1|fc2|up_proj|down_proj|gate_proj)")
        self.base = get_peft_model(base, LoraConfig(
            r=lora_rank, lora_alpha=lora_alpha, target_modules=rf"^(?:{lang}|{vision})$",
            lora_dropout=0.05, bias="none", task_type="CAUSAL_LM"))
        self.base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.base.enable_input_require_grads()

        # Trainable: language LoRA, vision LoRA on the top blocks, the aligner, the heads.
        for name, p in self.base.named_parameters():
            if "lora_" not in name and any(k in name for k in VISION_KEYS + ALIGNER_KEYS):
                p.requires_grad = False
        self._restrict_vision_lora(vision_lora_top_ratio)

        cfg = self.base.get_base_model().config
        d_q = cfg.text_config.hidden_size
        d_v = cfg.vision_config.out_hidden_size  # vision tokens come out post-merge, at text width
        self._spatial_merge_size = cfg.vision_config.spatial_merge_size
        self.spatial_head = SpatialHead(d_v, d_q).to(torch.bfloat16)
        self.temporal_head = TemporalHead(d_v, d_q).to(torch.bfloat16)

        for name, p in self.base.named_parameters():
            if any(k in name for k in ALIGNER_KEYS):
                p.requires_grad = True

    # ------------------------------------------------------------------
    @property
    def vision_tower(self) -> nn.Module:
        return self.base.get_base_model().model.visual

    def _restrict_vision_lora(self, top_ratio: float) -> None:
        n_blocks = len(self.vision_tower.blocks)
        keep = max(1, int(math.ceil(n_blocks * top_ratio)))
        frozen = 0
        for name, p in self.base.named_parameters():
            if "lora_" in name and any(k in name for k in VISION_KEYS):
                block = int(re.search(r"\.(?:blocks|layers)\.(\d+)\.", name).group(1))
                if block < n_blocks - keep:
                    p.requires_grad = False
                    frozen += 1
        _rprint(f"[lora] vision LoRA on the top {keep}/{n_blocks} blocks ({frozen} tensors frozen)")

    # ------------------------------------------------------------------
    def forward(self, *, mode: str, messages=None, video_path: str | None = None,
                batch: dict | None = None, max_length: int | None = None):
        """Single entry point so DDP's gradient hooks fire for both passes."""
        if mode == "generative":
            return self.forward_generative(messages, video_path, max_length=max_length)
        if mode == "aux":
            return self.forward_aux(batch)
        raise ValueError(f"unknown mode {mode!r}")

    def forward_generative(self, messages, video_path: str, max_length: int | None = None) -> torch.Tensor:
        """L_gen: causal-LM cross-entropy on the assistant turn (the JSON answer + evidence)."""
        from transformers.video_utils import VideoMetadata

        frames_np, indices, fps = sample_gen_aligned_frames(video_path)
        if not indices:
            raise RuntimeError(f"no frames decodable from {video_path}")
        frames = [Image.fromarray(f) for f in frames_np]
        chat = []
        for msg in messages:
            text = str(msg["content"]).replace("<video>", "").strip()
            if msg["role"] == "user":
                content = [{"type": "video", "video": frames}] + ([{"type": "text", "text": text}] if text else [])
            else:
                content = [{"type": "text", "text": text}]
            chat.append({"role": msg["role"], "content": content})
        meta = VideoMetadata(total_num_frames=len(frames), fps=float(fps),
                             duration=float(len(frames) / fps) if fps else None,
                             frames_indices=list(indices))

        kw = dict(return_tensors="pt", tokenize=True, return_dict=True, video_metadata=[meta])
        full = self.processor.apply_chat_template(chat, add_generation_prompt=False, **kw)
        prompt = self.processor.apply_chat_template(chat[:-1], add_generation_prompt=True, **kw)

        prompt_len = int(prompt["input_ids"].shape[-1])
        full_len = int(full["input_ids"].shape[-1])
        if max_length is not None and full_len > max_length:
            raise RuntimeError(f"sample too long for L_gen ({full_len} > {max_length})")
        if prompt_len >= full_len or not torch.equal(full["input_ids"][:, :prompt_len], prompt["input_ids"]):
            raise RuntimeError("cannot locate the assistant turn in the tokenized conversation")

        inputs = {k: v.to(self.base.device) for k, v in full.items() if torch.is_tensor(v)}
        labels = inputs["input_ids"].clone()
        labels[:, :prompt_len] = -100
        # Cross-entropy on the response positions only (upcasting the full
        # 15k x 152k logits to fp32 would cost ~9 GB).
        logits = self.base(**inputs, use_cache=False).logits[:, :-1, :]
        labels = labels[:, 1:]
        mask = labels != -100
        return nn.functional.cross_entropy(logits[mask].float(), labels[mask])

    # ------------------------------------------------------------------
    def _encode_question(self, question: str) -> torch.Tensor:
        tok = self.processor.tokenizer(question, return_tensors="pt").to(self.base.device)
        return self.base.get_input_embeddings()(tok["input_ids"]).mean(dim=1).squeeze(0).to(torch.bfloat16)

    def _encode_frames(self, frames: List[Image.Image]) -> List[tuple[torch.Tensor, tuple[int, int]]]:
        """Vision tower on still frames -> per frame (feat_map (1, d_v, h, w), (h, w))."""
        out = self.processor.image_processor(images=frames, return_tensors="pt")
        thw = out["image_grid_thw"].to(self.base.device)
        tokens = self.vision_tower(out["pixel_values"].to(self.base.device, dtype=torch.bfloat16),
                                   grid_thw=thw).pooler_output  # post-merge tokens (N, d_v)
        merge = self._spatial_merge_size
        results, offset = [], 0
        for t, h, w in thw.tolist():
            h, w = h // merge, w // merge
            feat = tokens[offset:offset + h * w]
            offset += h * w
            results.append((feat.reshape(h, w, -1).permute(2, 0, 1).unsqueeze(0).contiguous(), (h, w)))
        if offset != tokens.shape[0]:
            raise RuntimeError(f"vision token count mismatch: {offset} vs {tokens.shape[0]}")
        return results

    @staticmethod
    def _rasterize_boxes(boxes: torch.Tensor, h: int, w: int, device) -> torch.Tensor:
        """Soft mask: fraction of each of the h x w patches covered by any box -> (h*w,)."""
        if boxes.numel() == 0:
            return torch.zeros(h * w, dtype=torch.float32, device=device)
        i = torch.arange(h, device=device, dtype=torch.float32)
        j = torch.arange(w, device=device, dtype=torch.float32)
        py1, py2 = (i / h).view(h, 1, 1), ((i + 1) / h).view(h, 1, 1)
        px1, px2 = (j / w).view(1, w, 1), ((j + 1) / w).view(1, w, 1)
        b = boxes.to(device=device, dtype=torch.float32)
        bx1, by1, bx2, by2 = (b[:, k].view(1, 1, -1) for k in range(4))
        iw = (torch.minimum(px2, bx2) - torch.maximum(px1, bx1)).clamp(min=0)
        ih = (torch.minimum(py2, by2) - torch.maximum(py1, by1)).clamp(min=0)
        frac = (iw * ih / ((1.0 / h) * (1.0 / w))).amax(dim=-1)
        return frac.clamp(0.0, 1.0).reshape(-1)

    def forward_aux(self, batch: dict) -> dict:
        """Spatial / temporal head logits and targets on the supervision frames."""
        q_vec = self._encode_question(batch["question"])
        frames = batch["pil_frames"]
        chunk = int(os.environ.get("AUX_FRAME_CHUNK", "8"))  # frames per vision pass (memory)
        feats = []
        for s in range(0, len(frames), chunk):
            feats += self._encode_frames(frames[s:s + chunk])

        # Temporal target: frame inside a ground-truth evidence span. For the few
        # QA without a valid span, fall back to "objects detected in the frame".
        spans = [(float(s), float(e)) for s, e in batch["evidence"] if e > s]
        fps = batch["video_fps"]
        temporal_is_gt = bool(spans) and fps > 0
        if temporal_is_gt:
            in_span = [float(any(s <= i / fps <= e for s, e in spans)) for i in batch["frame_idx"].tolist()]

        device = self.base.device
        spatial_logits, spatial_targets, patches_per_frame = [], [], []
        temporal_logits, temporal_targets = [], []
        for fi, (feat, (h, w)) in enumerate(feats):
            logits = self.spatial_head(feat.reshape(feat.shape[1], -1).transpose(0, 1), q_vec)
            spatial_logits.append(logits)
            positives = batch["proposals"][fi][batch["y_obj"][fi] > 0.5]
            spatial_targets.append(self._rasterize_boxes(positives, h, w, logits.device))
            patches_per_frame.append(h * w)

            if temporal_is_gt:
                target = torch.tensor(in_span[fi], device=device, dtype=torch.float32)
            else:
                target = batch["y_obj"][fi].to(device, dtype=torch.float32).amax().clamp(0.0, 1.0)
            temporal_logits.append(self.temporal_head(feat, q_vec))
            temporal_targets.append(target)

        return {
            "spatial_logits": torch.cat(spatial_logits),
            "spatial_targets": torch.cat(spatial_targets),
            "spatial_patches_per_frame": patches_per_frame,
            "temporal_logits": torch.stack(temporal_logits),
            "temporal_targets": torch.stack(temporal_targets),
            "temporal_is_gt": temporal_is_gt,
        }

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]
