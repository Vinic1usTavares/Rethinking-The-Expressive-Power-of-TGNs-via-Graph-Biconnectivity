"""Arestas de continuação do DAG de eventos.

Um arco i -> j existe quando head(e_i) = tail(e_j), e_i ≺ e_j e
t_j - t_i <= delta. Os arcos artificiais de fonte e sorvedouro ficam de fora;
eles entram na Etapa 2, com o DAG completo.
"""

from __future__ import annotations

import math
from collections import defaultdict

from .temporal_graph import EventStream


def continuation_arcs(
    stream: EventStream, delta: float = math.inf
) -> tuple[tuple[int, int], ...]:
    events = stream.events
    by_tail = defaultdict(list)
    by_head = defaultdict(list)
    for i, e in enumerate(events):
        by_tail[e.u].append(i)
        by_head[e.v].append(i)

    arcs = []
    for actor, incoming in by_head.items():
        outgoing = by_tail.get(actor, ())
        for i in incoming:
            ei = events[i]
            for j in outgoing:
                if i == j:
                    continue
                ej = events[j]
                if (ei.t, ei.eid) < (ej.t, ej.eid) and ej.t - ei.t <= delta:
                    arcs.append((i, j))
    arcs.sort()
    return tuple(arcs)


def successor_lists(
    stream: EventStream, delta: float = math.inf
) -> list[list[int]]:
    succ: list[list[int]] = [[] for _ in range(len(stream))]
    for i, j in continuation_arcs(stream, delta):
        succ[i].append(j)
    return succ
