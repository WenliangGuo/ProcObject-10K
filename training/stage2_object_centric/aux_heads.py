"""Auxiliary heads (training only).

Both are deliberately weak — one linear layer on [v; q; v*q], where v is a
visual feature and q the projected question embedding — so the backbone has to
make the visual tokens question/object-aware; the head cannot compensate.

SpatialHead:   per-patch logit: does this patch overlap a supporting object?
TemporalHead:  per-frame logit (mean-pooled frame feature): is this frame inside
               the evidence (the supporting object state is visible)?
"""
from __future__ import annotations

import torch
import torch.nn as nn


class _BilinearLinearHead(nn.Module):
    """[v ; q ; v*q] -> Linear(1), shared by both heads."""

    def __init__(self, d_v: int, d_q: int):
        super().__init__()
        self.q_proj = nn.Linear(d_q, d_v, bias=False)
        self.out = nn.Linear(d_v * 3, 1, bias=True)
        nn.init.zeros_(self.out.bias)  # start at zero logit -> sigmoid=0.5


class SpatialHead(_BilinearLinearHead):
    """Per-patch relevance logit."""

    def forward(self, patch_feats: torch.Tensor, q_vec: torch.Tensor) -> torch.Tensor:
        """patch_feats: (N, d_v). q_vec: (d_q,). Returns logits (N,)."""
        q = self.q_proj(q_vec)                                              # (d_v,)
        q_exp = q.unsqueeze(0).expand_as(patch_feats)                       # (N, d_v)
        z = torch.cat([patch_feats, q_exp, patch_feats * q_exp], dim=-1)    # (N, d_v*3)
        return self.out(z).squeeze(-1)                                      # (N,)


class TemporalHead(_BilinearLinearHead):
    """Per-frame logit on the mean-pooled frame feature (same capacity as SpatialHead)."""

    def forward(self, feat_map: torch.Tensor, q_vec: torch.Tensor) -> torch.Tensor:
        """feat_map: (1, d_v, H, W). q_vec: (d_q,). Returns scalar logit."""
        v = feat_map.mean(dim=[2, 3]).squeeze(0)                            # (d_v,)
        q = self.q_proj(q_vec)                                              # (d_v,)
        z = torch.cat([v, q, v * q], dim=-1)                                # (d_v*3,)
        return self.out(z).squeeze(-1)                                      # scalar
