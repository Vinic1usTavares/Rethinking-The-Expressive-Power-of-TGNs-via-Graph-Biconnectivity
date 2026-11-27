"""Metricas mascaradas e acuracia exata por grafo."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def masked_bce(
    logits: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    pos_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    loss = F.binary_cross_entropy_with_logits(
        logits, target, reduction="none", pos_weight=pos_weight
    )
    loss = loss * mask.to(loss.dtype)
    return loss.sum() / mask.sum().clamp_min(1)


def exact_graph_correct(
    actor_pred: np.ndarray,
    event_pred: np.ndarray,
    actor_y: np.ndarray,
    event_y: np.ndarray,
    actor_mask: np.ndarray,
    event_mask: np.ndarray,
) -> list[bool]:
    """Um grafo so acerta se todos os bits de ator e evento acertarem."""
    out = []
    for i in range(actor_pred.shape[0]):
        actor_ok = np.array_equal(
            actor_pred[i][actor_mask[i]], actor_y[i][actor_mask[i]] > 0.5
        )
        event_ok = np.array_equal(
            event_pred[i][event_mask[i]], event_y[i][event_mask[i]] > 0.5
        )
        out.append(bool(actor_ok and event_ok))
    return out


def binary_f1(
    pred: np.ndarray, target: np.ndarray, mask: np.ndarray
) -> float:
    p = pred[mask]
    y = target[mask] > 0.5
    tp = int(np.sum(p & y))
    fp = int(np.sum(p & ~y))
    fn = int(np.sum(~p & y))
    if tp == 0:
        return 0.0
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    return 2 * precision * recall / (precision + recall)
