"""Elementwise literature losses for the stage-two fusion experiments."""

from collections.abc import Callable
from typing import Any

import torch
from torch.nn import functional as F


def literature_objective(
    method: str, targets: torch.Tensor
) -> tuple[Callable[[torch.Tensor], torch.Tensor], dict[str, Any]]:
    """Fit the loss on one task's TRAIN labels. The caller reduces by image."""
    if method not in {"db", "hill"}:
        raise ValueError(f"Unknown literature loss {method!r}")
    targets = torch.as_tensor(targets).detach().to(dtype=torch.float64).clone()
    if targets.ndim != 2 or not targets.numel() or not ((targets == 0) | (targets == 1)).all():
        raise ValueError("Expected a nonempty matrix of binary TRAIN targets")

    if method == "hill":
        # Zhang et al., https://arxiv.org/abs/2112.07368 (official Hill defaults).
        hill_lambda, margin, gamma = 1.5, 1.0, 2.0

        def hill(logits: torch.Tensor) -> torch.Tensor:
            shifted = logits - margin
            positive = torch.sigmoid(-shifted).pow(gamma) * F.softplus(-shifted)
            probability = torch.sigmoid(logits)
            negative = (hill_lambda - probability) * probability.square()
            return torch.where(targets.to(dtype=torch.bool, device=logits.device), positive, negative)

        return hill, {"lambda": hill_lambda, "margin": margin, "gamma": gamma}

    # Wu et al., https://arxiv.org/abs/2007.09654 (released COCO-LT configuration).
    map_alpha, map_beta, map_gamma = 0.1, 10.0, 0.2
    neg_scale, init_bias = 2.0, 0.05
    focal_gamma, focal_balance = 2.0, 2.0
    class_positives = targets.sum(dim=0)
    class_negatives = len(targets) - class_positives
    if (class_positives == 0).any() or (class_negatives == 0).any():
        raise ValueError("DB loss needs positive and negative TRAIN examples of every class")

    inverse_frequency = class_positives.reciprocal()
    repeat_rate = (targets * inverse_frequency).sum(dim=1, keepdim=True)
    # With no active labels the inverse-frequency ratio tends to +inf, whose
    # sigmoid map is 1 + map_alpha for every class.
    ratio = inverse_frequency / repeat_rate
    rebalance = map_alpha + torch.sigmoid(map_beta * (ratio - map_gamma))
    scale = torch.where(targets.bool(), 1.0, neg_scale)
    element_weight = rebalance / scale
    # Replicate the released COCO preset's effective bias parameter (upstream issue #8).
    effective_bias = init_bias / neg_scale
    bias = effective_bias * (class_positives / class_negatives).log()
    signed_scale = (2 * targets - 1) * scale

    def distribution_balanced(logits: torch.Tensor) -> torch.Tensor:
        error_logit = -(logits + bias.to(logits)) * signed_scale.to(logits)
        focal_factor = torch.sigmoid(error_logit).pow(focal_gamma)
        return focal_balance * element_weight.to(logits) * focal_factor * F.softplus(error_logit)

    return distribution_balanced, {
        "map_alpha": map_alpha,
        "map_beta": map_beta,
        "map_gamma": map_gamma,
        "negative_scale": neg_scale,
        "init_bias": init_bias,
        "effective_bias_scale": effective_bias,
        "focal_gamma": focal_gamma,
        "focal_balance": focal_balance,
        "class_positives": [int(count) for count in class_positives.tolist()],
        "class_negatives": [int(count) for count in class_negatives.tolist()],
        "all_negative_rows": int((repeat_rate == 0).sum().item()),
    }
