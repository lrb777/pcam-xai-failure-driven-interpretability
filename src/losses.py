"""Loss functions for binary classification with class imbalance.

Provides:
  - FocalLoss: down-weights easy examples, focuses on hard ones.
  - get_loss(): factory that resolves a loss from training config + labels.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Focal Loss for binary classification.

    FL(p_t) = - α_t · (1 - p_t)^γ · log(p_t)

    Args:
        alpha: Positive-class weight.  0.25 is the original paper default.
        gamma: Focusing parameter.  2.0 reduces easy-example contribution.
    """

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """logits: raw model output,  targets: 0/1 float tensor, shape [N, 1] or [N]."""
        if targets.dim() > 1:
            targets = targets.view(-1)
        if logits.dim() > 1:
            logits = logits.view(-1)

        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        p_t = torch.exp(-bce)                     # p if y=1 else 1-p
        focal_weight = (1.0 - p_t) ** self.gamma
        alpha_weight = targets * self.alpha + (1.0 - targets) * (1.0 - self.alpha)
        return (alpha_weight * focal_weight * bce).mean()


def _compute_pos_weight(labels: torch.Tensor) -> float:
    """pos_weight = num_negatives / num_positives (for BCEWithLogitsLoss)."""
    pos = labels.sum().item()
    neg = len(labels) - pos
    return neg / pos if pos > 0 else 1.0


def get_loss(cfg: dict, train_labels: torch.Tensor | None = None) -> nn.Module:
    """Build a loss module from training config.

    ``cfg`` is the top-level config dict.  ``train_labels`` is only needed
    for auto-computed weights.

    Config schema (all under ``training.loss``):

    .. code-block:: yaml

        training:
          loss:
            type: bce           # bce | weighted_bce | focal | focal_weighted
            pos_weight: 2.0     # only for weighted_bce (overrides auto)
            focal_alpha: 0.25   # focal / focal_weighted
            focal_gamma: 2.0    # focal / focal_weighted
    """
    loss_cfg = cfg.get("training", {}).get("loss", {})
    loss_type = loss_cfg.get("type", "bce")

    # ------------------------------------------------------------------
    if loss_type == "bce":
        return nn.BCEWithLogitsLoss()

    # ------------------------------------------------------------------
    if loss_type == "weighted_bce":
        pos_weight = loss_cfg.get("pos_weight")
        if pos_weight is None and train_labels is not None:
            pos_weight = _compute_pos_weight(train_labels)
        if pos_weight is None:
            pos_weight = 1.0
        return nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor([float(pos_weight)])
        )

    # ------------------------------------------------------------------
    if loss_type == "focal":
        return FocalLoss(
            alpha=float(loss_cfg.get("focal_alpha", 0.25)),
            gamma=float(loss_cfg.get("focal_gamma", 2.0)),
        )

    # ------------------------------------------------------------------
    if loss_type == "focal_weighted":
        alpha = float(loss_cfg.get("focal_alpha", 0.25))
        if train_labels is not None:
            # Balanced alpha: α = neg / (pos + neg)
            pos = train_labels.sum().item()
            total = len(train_labels)
            alpha = (total - pos) / total if total > 0 else 0.5
        return FocalLoss(
            alpha=alpha,
            gamma=float(loss_cfg.get("focal_gamma", 2.0)),
        )

    raise ValueError(f"Unknown loss type: {loss_type}")
