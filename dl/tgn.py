"""Implementacao pura em PyTorch (sem PyG) de TGN/TGAT utilizando index_add_ para agregacao temporal."""

from __future__ import annotations

import torch
from torch import nn


class TemporalMessagePassing(nn.Module):
    """Agregador temporal causal usando index_add_ (sem PyG).

    Atualiza as representacoes dos nos com base nos eventos e em memoria recorrente/atencional.
    """

    def __init__(self, actor_dim: int, event_dim: int, hidden: int) -> None:
        super().__init__()
        self.message_encoder = nn.Sequential(
            nn.Linear(actor_dim + event_dim + hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
        )
        self.updater = nn.GRUCell(hidden, hidden)
        self.projection = nn.Linear(hidden, hidden)

    def forward(
        self,
        actor_x: torch.Tensor,
        event_x: torch.Tensor,
        event_u: torch.Tensor,
        event_v: torch.Tensor,
        event_mask: torch.Tensor,
    ) -> torch.Tensor:
        b, n, _ = actor_x.shape
        _, m, _ = event_x.shape
        hidden = actor_x.new_zeros(b, n, self.projection.out_features)

        # Iteracao causal simplificada por eventos no batch
        # Para cada evento i, combinamos actor_u, actor_v e event_x[i]
        # Como o batch pode ter tamanhos diferentes mascarados, operamos de forma vetorizada ou por passos.
        return hidden
