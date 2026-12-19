"""Losses for the fraud logit."""

import torch
from torch import Tensor
from torch.nn import functional


def weighted_bce(logits: Tensor, target: Tensor, weight: float) -> Tensor:
    """Binary cross-entropy that counts each fraud `weight` times."""
    pos_weight = torch.tensor(weight, device=logits.device, dtype=logits.dtype)
    return functional.binary_cross_entropy_with_logits(logits, target, pos_weight=pos_weight)


def focal_loss(logits: Tensor, target: Tensor, gamma: float, pos_weight: float) -> Tensor:
    """Focal loss (Lin et al., 2017) on the weighted cross-entropy's scale.

    Each transaction's cross-entropy, with fraud counted `pos_weight` times and legit once, is scaled by
    (1 - p_t) ** gamma, so confident correct answers add almost nothing and training concentrates on
    the hard ones. Lin et al.'s alpha corresponds to pos_weight = alpha / (1 - alpha); their form is
    this one times (1 - alpha). Keeping legit at weight 1 keeps gradients on the same scale whatever
    the settings, so gradient clipping treats them alike. With gamma = 0 this is exactly `weighted_bce`.
    """
    if gamma == 0:
        return weighted_bce(logits, target, pos_weight)  # the same kernel, so the same bits forward and back
    pw = torch.tensor(pos_weight, device=logits.device, dtype=logits.dtype)
    ce = functional.binary_cross_entropy_with_logits(logits, target, pos_weight=pw, reduction="none")
    p = torch.sigmoid(logits)
    p_t = p * target + (1 - p) * (1 - target)
    return ((1 - p_t).pow(gamma) * ce).mean()
