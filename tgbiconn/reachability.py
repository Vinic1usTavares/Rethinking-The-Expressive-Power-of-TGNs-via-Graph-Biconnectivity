"""Alcançabilidade time-respecting."""

from __future__ import annotations

import math

from .expansion import successor_lists
from .temporal_graph import EventStream


def reachable_by_search(
    stream: EventStream,
    source: int,
    delta: float = math.inf,
    succ: list[list[int]] | None = None,
    forbid_nodes=frozenset(),
    forbid_arcs=frozenset(),
) -> set[int]:
    """Referência: BFS no DAG de eventos, com remoções opcionais."""
    if succ is None:
        succ = successor_lists(stream, delta)
    events = stream.events
    stack = [i for i, e in enumerate(events)
             if e.u == source and i not in forbid_nodes]
    seen = set(stack)
    out = {source}
    while stack:
        i = stack.pop()
        out.add(events[i].v)
        for j in succ[i]:
            if j in seen or j in forbid_nodes or (i, j) in forbid_arcs:
                continue
            seen.add(j)
            stack.append(j)
    return out


def reachable_actors(
    stream: EventStream, source: int, delta: float = math.inf
) -> set[int]:
    """Varredura O(N) em ordem (t, eid).

    Com espera máxima finita, a chegada que domina é a mais tardia já vista:
    a restrição é t_j - a <= delta, então quanto maior a, melhor. Guardar a
    chegada mais cedo perde caminhos válidos (ver test_reachability.py).
    """
    latest = {source: -math.inf}
    for e in stream.events:
        a = latest.get(e.u)
        if a is None:
            continue
        if a != -math.inf and e.t - a > delta:
            continue
        if e.v == source:
            continue  # a fonte pode começar em qualquer instante
        cur = latest.get(e.v)
        if cur is None or e.t > cur:
            latest[e.v] = e.t
    return set(latest)
