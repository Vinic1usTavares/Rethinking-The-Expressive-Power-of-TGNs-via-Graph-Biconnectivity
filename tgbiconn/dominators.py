"""D_ev^s e dominadores de uma fonte.

O grafo tem raiz r_s, um nó por evento, um sorvedouro ω_w por ator e um nó
intermediário por arco de continuação. A subdivisão dos arcos permite tratar
corte de transição como dominância de nó, sem testar arco por arco.

Como o grafo é acíclico e os eventos já vêm ordenados por (t, eid), os
dominadores saem em uma passada na ordem topológica, com conjuntos em bitset.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .expansion import continuation_arcs
from .temporal_graph import EventStream


@dataclass(frozen=True)
class Dag:
    succ: tuple[tuple[int, ...], ...]
    pred: tuple[tuple[int, ...], ...]
    topo: tuple[int, ...]
    root: int
    event_node: tuple[int, ...]
    omega_node: tuple[int, ...]
    arc_node: tuple[tuple[int, int], ...]
    first_arc: int


def build_dag(stream: EventStream, source: int, delta: float = math.inf) -> Dag:
    events = stream.events
    n = len(events)
    arcs = continuation_arcs(stream, delta)

    root = 0
    event_node = tuple(1 + i for i in range(n))
    first_omega = 1 + n
    omega_node = tuple(first_omega + v for v in range(stream.num_actors))
    first_arc = first_omega + stream.num_actors
    n_nodes = first_arc + len(arcs)

    succ: list[list[int]] = [[] for _ in range(n_nodes)]
    pred: list[list[int]] = [[] for _ in range(n_nodes)]

    def add(a: int, b: int) -> None:
        succ[a].append(b)
        pred[b].append(a)

    for i, e in enumerate(events):
        if e.u == source:
            add(root, event_node[i])

    out_arcs: list[list[int]] = [[] for _ in range(n)]
    for k, (i, j) in enumerate(arcs):
        node = first_arc + k
        add(event_node[i], node)
        add(node, event_node[j])
        out_arcs[i].append(node)

    for i, e in enumerate(events):
        add(event_node[i], omega_node[e.v])

    topo = [root]
    for i in range(n):
        topo.append(event_node[i])
        topo.extend(out_arcs[i])
    topo.extend(omega_node)

    return Dag(
        succ=tuple(tuple(s) for s in succ),
        pred=tuple(tuple(p) for p in pred),
        topo=tuple(topo),
        root=root,
        event_node=event_node,
        omega_node=omega_node,
        arc_node=arcs,
        first_arc=first_arc,
    )


def dominators(dag: Dag) -> list[int]:
    """Conjunto de dominadores de cada nó, como bitset; 0 se inalcançável."""
    dom = [0] * len(dag.succ)
    dom[dag.root] = 1 << dag.root
    for v in dag.topo[1:]:
        preds = [u for u in dag.pred[v] if dom[u]]
        if not preds:
            continue
        m = dom[preds[0]]
        for u in preds[1:]:
            m &= dom[u]
        dom[v] = m | (1 << v)
    return dom


def immediate_dominators(dag: Dag, dom: list[int]) -> list[int]:
    idom = [-1] * len(dag.succ)
    idom[dag.root] = dag.root
    for v in dag.topo[1:]:
        if not dom[v]:
            continue
        cand = dom[v] & ~(1 << v)
        best = -1
        best_size = -1
        while cand:
            low = cand & -cand
            u = low.bit_length() - 1
            size = dom[u].bit_count()
            if size > best_size:
                best, best_size = u, size
            cand ^= low
        idom[v] = best
    return idom


def _ancestors(idom: list[int], node: int, root: int):
    x = idom[node]
    while x != root and x != -1:
        yield x
        x = idom[x]


def source_cuts(
    stream: EventStream, source: int, delta: float = math.inf
) -> dict[int, dict[str, set]]:
    """Cortes de evento e transição por alvo, para uma fonte."""
    n = len(stream)
    dag = build_dag(stream, source, delta)
    idom = immediate_dominators(dag, dominators(dag))
    out: dict[int, dict[str, set]] = {}

    for w, omega in enumerate(dag.omega_node):
        if w == source or idom[omega] == -1:
            continue
        events: set[int] = set()
        transitions: set[tuple[int, int]] = set()
        for x in _ancestors(idom, omega, dag.root):
            if 1 <= x <= n:
                events.add(stream.events[x - 1].eid)
            elif x >= dag.first_arc:
                i, j = dag.arc_node[x - dag.first_arc]
                transitions.add((stream.events[i].eid, stream.events[j].eid))
        out[w] = {"events": events, "transitions": transitions}
    return out


def pair_cuts(
    stream: EventStream, delta: float, s: int, w: int
) -> dict[str, set]:
    if s == w:
        return {"events": set(), "transitions": set()}
    return source_cuts(stream, s, delta).get(
        w, {"events": set(), "transitions": set()}
    )


def event_cuts(
    stream: EventStream, delta: float = math.inf
) -> dict[int, tuple[int, int]]:
    cuts: dict[int, tuple[int, int]] = {}
    for s in range(stream.num_actors):
        for w, c in source_cuts(stream, s, delta).items():
            for eid in c["events"]:
                cuts.setdefault(eid, (s, w))
    return cuts


def transition_cuts(
    stream: EventStream, delta: float = math.inf
) -> dict[tuple[int, int], tuple[int, int]]:
    cuts: dict[tuple[int, int], tuple[int, int]] = {}
    for s in range(stream.num_actors):
        for w, c in source_cuts(stream, s, delta).items():
            for arc in c["transitions"]:
                cuts.setdefault(arc, (s, w))
    return cuts
