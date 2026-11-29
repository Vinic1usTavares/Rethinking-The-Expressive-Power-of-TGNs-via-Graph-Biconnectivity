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
    eval_epochs: list[int] = field(default_factory=list)
    train_loss: list[float] = field(default_factory=list)
    train_exact: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    val_exact: list[float] = field(default_factory=list)
    best_epoch: int = -1
    best_val_exact: float = -1.0
    best_val_loss: float = float("inf")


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


def train_model(
    train_samples: list[GraphSample],
    val_samples: list[GraphSample],
    epochs: int = 2000,
    lr: float = 1e-2,
    hidden: int = 64,
    seed: int = 0,
    patience: int = 250,
    eval_every: int = 25,
    min_delta: float = 1e-12,
) -> tuple[ActorEventMLP, TrainState]:
    """Treina com validação e early stopping, devolvendo o melhor estado.

    A loss de validação usa os mesmos `pos_weight` do treino. O critério é
    maximizar a acurácia exata de validação; em empate, minimizar a loss de
    validação. `train_overfit` continua sendo o caminho do E6.
    """
    if not train_samples:
        raise ValueError("train_samples vazio")
    if not val_samples:
        raise ValueError("val_samples vazio")
    if eval_every < 1:
        raise ValueError("eval_every deve ser positivo")
    if epochs < 1:
        raise ValueError("epochs deve ser positivo")

    torch.manual_seed(seed)
    train_batch = pad_batch(train_samples)
    val_batch = pad_batch(val_samples)
    (
        actor_x,
        event_x,
        actor_y,
        event_y,
        actor_mask,
        event_mask,
    ) = _to_tensor(train_batch)
    (
        val_actor_x,
        val_event_x,
        val_actor_y,
        val_event_y,
        val_actor_mask,
        val_event_mask,
    ) = _to_tensor(val_batch)

    model = ActorEventMLP(
        actor_x.shape[-1], event_x.shape[-1], hidden=hidden, layers=2
    )
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    pw_actor = _pos_weight(actor_y.numpy(), actor_mask.numpy())
    pw_event = _pos_weight(event_y.numpy(), event_mask.numpy())

    state = TrainState()
    best_state = None
    best_exact = -1.0
    best_loss = float("inf")
    best_epoch = -1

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

        if epoch % eval_every == 0 or epoch == epochs - 1:
            model.eval()
            with torch.no_grad():
                train_actor_logits, train_event_logits = model(
                    actor_x, event_x
                )
                train_loss = masked_bce(
                    train_actor_logits,
                    actor_y,
                    actor_mask,
                    pos_weight=pw_actor,
                ) + masked_bce(
                    train_event_logits,
                    event_y,
                    event_mask,
                    pos_weight=pw_event,
                )
                val_actor_logits, val_event_logits = model(
                    val_actor_x, val_event_x
                )
                val_loss = masked_bce(
                    val_actor_logits,
                    val_actor_y,
                    val_actor_mask,
                    pos_weight=pw_actor,
                ) + masked_bce(
                    val_event_logits,
                    val_event_y,
                    val_event_mask,
                    pos_weight=pw_event,
                )

            train_correct = exact_graph_correct(
                (train_actor_logits > 0).numpy(),
                (train_event_logits > 0).numpy(),
                train_batch.actor_y,
                train_batch.event_y,
                train_batch.actor_mask,
                train_batch.event_mask,
            )
            val_correct = exact_graph_correct(
                (val_actor_logits > 0).numpy(),
                (val_event_logits > 0).numpy(),
                val_batch.actor_y,
                val_batch.event_y,
                val_batch.actor_mask,
                val_batch.event_mask,
            )
            train_exact = float(np.mean(train_correct))
            val_exact = float(np.mean(val_correct))
            state.eval_epochs.append(epoch + 1)
            state.train_loss.append(float(train_loss.item()))
            state.train_exact.append(train_exact)
            state.val_loss.append(float(val_loss.item()))
            state.val_exact.append(val_exact)

            val_loss_value = float(val_loss.item())
            improved = (
                val_exact > best_exact + min_delta
                or (
                    abs(val_exact - best_exact) <= min_delta
                    and val_loss_value < best_loss - min_delta
                )
            )
            if improved:
                best_exact = val_exact
                best_loss = val_loss_value
                best_epoch = epoch + 1
                best_state = {
                    key: value.detach().clone()
                    for key, value in model.state_dict().items()
                }
            if patience > 0 and epoch + 1 - best_epoch >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    state.best_epoch = best_epoch
    state.best_val_exact = best_exact
    state.best_val_loss = best_loss
    return model, state
