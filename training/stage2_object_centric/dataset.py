"""Stage-2 dataset: each Stage-1 SFT sample paired with its supervision .npz."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import List

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


def _question_text(content) -> str:
    return re.sub(r"<video>\s*", "", str(content)).strip()


class ObjectCentricDataset(Dataset):
    """Joins SFT jsonl rows to supervision manifests on (video, question).

    Samples without supervision are skipped. Supervision frames are decoded in
    the dataloader workers.
    """

    def __init__(self, sft_jsonl: Path, supervision_dir: Path, split: str):
        self.supervision_dir = Path(supervision_dir) / split
        sup_index = {}
        for manifest in sorted(self.supervision_dir.glob("manifest*.jsonl")):
            for line in manifest.open():
                r = json.loads(line)
                sup_index[(r["video"], _question_text(r["question"]))] = r

        self.rows: List[dict] = []
        for line in Path(sft_jsonl).open():
            raw = json.loads(line)
            user = next(m for m in raw["messages"] if m["role"] == "user")
            sup = sup_index.get((raw["videos"][0], _question_text(user["content"])))
            if sup is not None:
                self.rows.append({"raw": raw, "sup": sup})
        if not self.rows:
            raise RuntimeError(f"no sample of {sft_jsonl} has supervision in {self.supervision_dir}; "
                               "run scripts/extract_supervision.sh first")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict:
        row = self.rows[idx]
        sup = row["sup"]
        npz = np.load(self.supervision_dir / sup["npz"])
        frame_idx = npz["frame_idx"]
        video_path = row["raw"]["videos"][0]

        import decord
        decord.bridge.set_bridge("native")
        frames = decord.VideoReader(video_path).get_batch(frame_idx.tolist()).asnumpy()

        return {
            "messages": row["raw"]["messages"],
            "video": video_path,
            "question": sup["question"],
            "evidence": sup["evidence"],
            "frame_idx": torch.from_numpy(frame_idx),
            "proposals": torch.from_numpy(npz["proposals"]),
            "y_obj": torch.from_numpy(npz["y_obj"]),
            "frame_conf": torch.from_numpy(npz["frame_conf"]),
            "video_fps": float(npz["video_fps"]),
            "sample_confidence": float(sup["sample_confidence"]),
            "pil_frames": [Image.fromarray(f) for f in frames],
        }


def collate_single(batch: List[dict]) -> dict:
    """Stage 2 trains with one video per GPU."""
    assert len(batch) == 1
    return batch[0]
