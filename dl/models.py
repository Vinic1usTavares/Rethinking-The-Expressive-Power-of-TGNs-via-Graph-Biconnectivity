"""Baseline neural: MLP sobre features causais, sem mensagens."""

from __future__ import annotations

import torch
from torch import nn


def _mlp(in_dim: int, hidden: int, layers: int) -> nn.Sequential:
    blocks: list[nn.Module] = []
    dim = in_dim
    for _ in range(layers):
        blocks.append(nn.Linear(dim, hidden))
        blocks.append(nn.ReLU())
        dim = hidden
    blocks.append(nn.Linear(dim, 1))
    return nn.Sequential(*blocks)


class ActorEventMLP(nn.Module):
    def __init__(
        self,
        actor_dim: int,
        event_dim: int,
        hidden: int = 64,
        layers: int = 2,
    ) -> None:
        super().__init__()
        self.actor = _mlp(actor_dim, hidden, layers)
        self.event = _mlp(event_dim, hidden, layers)

    def forward(
        self, actor_x: torch.Tensor, event_x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.actor(actor_x).squeeze(-1), self.event(event_x).squeeze(-1)
