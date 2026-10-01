"""Auxiliary losses: L_spl (per-patch) and L_tmp (per-frame)."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def spatial_loss(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Patch-level BCE against the soft object mask.

    Positives are re-weighted by N_neg / N_pos (clamped to [1, 20]) per sample;
    `mask` down-weights patches of frames with low detection confidence.
    """
    if mask is None:
        mask = torch.ones_like(logits)
    pos = (target > 0.5).float().sum()
    neg = (target <= 0.5).float().sum()
    pos_weight = (neg / pos.clamp(min=1.0)).clamp(1.0, 20.0)
    loss = F.binary_cross_entropy_with_logits(logits, target, reduction="none", pos_weight=pos_weight)
    return (loss * mask).sum() / mask.sum().clamp(min=1.0)


def temporal_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Frame-level BCE: does frame t show the supporting objects / evidence?"""
    return F.binary_cross_entropy_with_logits(logits, target)
