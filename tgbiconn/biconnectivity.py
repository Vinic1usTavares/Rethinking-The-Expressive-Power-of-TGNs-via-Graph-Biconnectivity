"""Cortes de ator: versão exata no DAG e aproximação conservadora.

A versão exata remove S_v no DAG de cada fonte e compara a alcançabilidade dos
sorvedouros. A conservadora usa cortes de evento: se um evento incidente a v é
corte para um par que não envolve v, então v também é corte de ator.
"""

from __future__ import annotations

import math

from .dominators import build_dag, event_cuts
from .temporal_graph import EventStream


def _incident(stream: EventStream) -> list[set[int]]:
    inc: list[set[int]] = [set() for _ in range(stream.num_actors)]
    for i, e in enumerate(stream.events):
        inc[e.u].add(i)
        inc[e.v].add(i)
    return inc


def _targets(dag, forbidden: frozenset[int]) -> list[bool]:
    reach = [False] * len(dag.succ)
    reach[dag.root] = True
    for node in dag.topo[1:]:
        if node in forbidden:
            continue
        reach[node] = any(reach[p] for p in dag.pred[node])
    return [reach[omega] for omega in dag.omega_node]


def exact_actor_cuts(
    stream: EventStream, delta: float = math.inf
) -> dict[int, tuple[int, int]]:
    """Custo O(|V|·|S|·(N+M)); devolve ator -> par testemunha."""
    inc = _incident(stream)
    cuts: dict[int, tuple[int, int]] = {}

    for s in range(stream.num_actors):
        dag = build_dag(stream, s, delta)
        base = _targets(dag, frozenset())
        for v in range(stream.num_actors):
            if v == s:
                continue
            blocked = frozenset(dag.event_node[i] for i in inc[v])
            after = _targets(dag, blocked)
            for w in range(stream.num_actors):
                if w in (s, v) or not base[w] or after[w]:
                    continue
                cuts.setdefault(v, (s, w))
                break
    return cuts


def conservative_actor_cuts(
    stream: EventStream, delta: float = math.inf
) -> dict[int, tuple[int, int]]:
    """Subconjunto dos cortes de ator, sem falsos positivos."""
    eid_to_event = {e.eid: e for e in stream.events}
    cuts: dict[int, tuple[int, int]] = {}
    for eid, (s, w) in event_cuts(stream, delta).items():
        e = eid_to_event[eid]
        for actor in (e.u, e.v):
            if actor not in (s, w):
                cuts.setdefault(actor, (s, w))
    return cuts
