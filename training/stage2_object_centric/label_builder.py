"""Turn per-frame Grounding DINO detections into the stored proposal set."""
from __future__ import annotations

from typing import List

import numpy as np


def select_proposals(dets: List[dict], num_proposals: int) -> List[List[float]]:
    """Detected boxes first (these are the positives), padded to `num_proposals`.

    Padding uses fixed pseudo-random boxes; they are stored with y_obj = 0 and
    never act as positives.
    """
    out: List[List[float]] = [list(d["box_xyxy"]) for d in dets]
    rng = np.random.default_rng(0)
    while len(out) < num_proposals:
        x1, y1 = rng.uniform(0, 0.7, 2)
        w, h = rng.uniform(0.1, 0.3, 2)
        out.append([float(x1), float(y1), float(min(1.0, x1 + w)), float(min(1.0, y1 + h))])
    return out[:num_proposals]
