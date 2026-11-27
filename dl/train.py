"""Treino full-batch para o teste de overfit."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from .data import GraphSample, pad_batch
from .metrics import exact_graph_correct, masked_bce
from .models import ActorEventMLP


@dataclass
class TrainState:
    loss: list[float] = field(default_factory=list)
    exact: list[float] = field(default_factory=list)
    epochs: int = 0


def _to_tensor(batch):
    return (
        torch.from_numpy(batch.actor_x),
        torch.from_numpy(batch.event_x),
        torch.from_numpy(batch.actor_y),
        torch.from_numpy(batch.event_y),
        torch.from_numpy(batch.actor_mask),
        torch.from_numpy(batch.event_mask),
    )


@torch.no_grad()
def predict(model: ActorEventMLP, batch) -> tuple[np.ndarray, np.ndarray]:
    actor_x, event_x, _, _, _, _ = _to_tensor(batch)
    model.eval()
    actor_logits, event_logits = model(actor_x, event_x)
    return (
        (actor_logits > 0).numpy(),
        (event_logits > 0).numpy(),
    )


def _pos_weight(target: np.ndarray, mask: np.ndarray) -> torch.Tensor:
    positives = float(((target > 0.5) & mask).sum())
    negatives = float(((target <= 0.5) & mask).sum())
    value = negatives / max(positives, 1.0)
    return torch.tensor(min(max(value, 1.0), 10.0), dtype=torch.float32)


def train_overfit(
    samples: list[GraphSample],
    epochs: int = 4000,
    lr: float = 1e-2,
    hidden: int = 96,
    seed: int = 0,
    target_exact: float = 1.0,
    patience: int = 800,
) -> tuple[ActorEventMLP, TrainState]:
    torch.manual_seed(seed)
    batch = pad_batch(samples)
    actor_x, event_x, actor_y, event_y, actor_mask, event_mask = _to_tensor(batch)

    model = ActorEventMLP(
        actor_x.shape[-1], event_x.shape[-1], hidden=hidden, layers=2
    )
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    pw_actor = _pos_weight(actor_y.numpy(), actor_mask.numpy())
    pw_event = _pos_weight(event_y.numpy(), event_mask.numpy())

    state = TrainState()
    best = -1.0
    stale = 0
    for epoch in range(epochs):
        model.train()
        opt.zero_grad()
        actor_logits, event_logits = model(actor_x, event_x)
        loss = masked_bce(
            actor_logits, actor_y, actor_mask, pos_weight=pw_actor
        ) + masked_bce(
            event_logits, event_y, event_mask, pos_weight=pw_event
        )
        loss.backward()
        opt.step()
        state.epochs = epoch + 1

        if epoch % 100 == 0 or epoch == epochs - 1:
            actor_pred, event_pred = predict(model, batch)
            correct = exact_graph_correct(
                actor_pred,
                event_pred,
                batch.actor_y,
                batch.event_y,
                batch.actor_mask,
                batch.event_mask,
            )
            exact = sum(correct) / len(correct)
            state.loss.append(float(loss.item()))
            state.exact.append(exact)
            if exact <= best:
                stale += 100
            else:
                best = exact
                stale = 0
            if exact >= target_exact:
                break
            if stale >= patience:
                break
    return model, state
