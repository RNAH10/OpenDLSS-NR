"""Distillation losses and quality metrics against the teacher's output.

The training loss is L1 + an edge term + a temporal term. LPIPS and FLIP plug in when their packages are
installed (`pip install lpips flip-evaluator`); they are what the quality gate in eval.py reports.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .data import warp, valid_mask


def _grad(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return x[..., :, 1:] - x[..., :, :-1], x[..., 1:, :] - x[..., :-1, :]


def edge_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pgx, pgy = _grad(pred)
    tgx, tgy = _grad(target)
    return (pgx - tgx).abs().mean() + (pgy - tgy).abs().mean()


def temporal_loss(pred: torch.Tensor, pred_prev: torch.Tensor, target: torch.Tensor, target_prev: torch.Tensor,
                  motion: torch.Tensor) -> torch.Tensor:
    """Match the teacher's frame-to-frame change along the motion vectors, so the student flickers no more than it."""
    m = valid_mask(motion)
    d_pred = pred - warp(pred_prev, motion)
    d_tgt = target - warp(target_prev, motion)
    return ((d_pred - d_tgt).abs() * m).sum() / (m.sum() * pred.shape[1]).clamp_min(1)


class Distill(torch.nn.Module):
    def __init__(self, w_l1=1.0, w_edge=0.5, w_temporal=0.5, w_lpips=0.0):
        super().__init__()
        self.w = dict(l1=w_l1, edge=w_edge, temporal=w_temporal, lpips=w_lpips)
        self.lpips = None
        if w_lpips > 0:
            import lpips  # optional dependency

            self.lpips = lpips.LPIPS(net="alex").eval()
            for p in self.lpips.parameters():
                p.requires_grad_(False)

    def forward(self, pred, target, pred_prev=None, target_prev=None, motion=None) -> tuple[torch.Tensor, dict]:
        terms = {"l1": (pred - target).abs().mean(), "edge": edge_loss(pred, target)}
        if pred_prev is not None:
            terms["temporal"] = temporal_loss(pred, pred_prev, target, target_prev, motion)
        if self.lpips is not None:
            terms["lpips"] = self.lpips(pred * 2 - 1, target * 2 - 1).mean()
        total = sum(self.w[k] * v for k, v in terms.items())
        return total, {k: float(v.detach()) for k, v in terms.items()}


@torch.no_grad()
def psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    mse = F.mse_loss(pred, target).clamp_min(1e-12)
    return float(10 * torch.log10(1.0 / mse))


@torch.no_grad()
def flicker(seq: torch.Tensor, motion: torch.Tensor) -> float:
    """Mean absolute motion-compensated frame-to-frame change. seq [T, 3, H, W], motion [T, 2, H, W]."""
    total, count = 0.0, 0.0
    for t in range(1, seq.shape[0]):
        m = valid_mask(motion[t:t + 1])
        d = (seq[t:t + 1] - warp(seq[t - 1:t], motion[t:t + 1])).abs() * m
        total += float(d.sum())
        count += float(m.sum()) * seq.shape[1]
    return total / max(count, 1.0)


def flip_mean(pred: torch.Tensor, target: torch.Tensor) -> float | None:
    """NVIDIA FLIP (BSD-3, `pip install flip-evaluator`) on LDR sRGB images, mean over the batch. None if missing."""
    try:
        import flip_evaluator as flip
    except ImportError:
        return None
    vals = []
    for p, t in zip(pred, target):
        ref = t.permute(1, 2, 0).cpu().numpy()
        test = p.permute(1, 2, 0).cpu().numpy()
        _, mean, _ = flip.evaluate(ref, test, "LDR")
        vals.append(mean)
    return float(sum(vals) / len(vals))
