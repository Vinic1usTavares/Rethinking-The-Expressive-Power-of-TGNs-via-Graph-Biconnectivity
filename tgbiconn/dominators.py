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


def reachable(dag: Dag) -> list[bool]:
    reach = [False] * len(dag.succ)
    reach[dag.root] = True
    for v in dag.topo[1:]:
        reach[v] = any(reach[u] for u in dag.pred[v])
    return reach


def _intersect(a: int, b: int, idom: list[int], pos: list[int]) -> int:
    while a != b:
        while pos[a] > pos[b]:
            a = idom[a]
        while pos[b] > pos[a]:
            b = idom[b]
    return a


def immediate_dominators(
    dag: Dag, reach: list[bool] | None = None
) -> list[int]:
    """Interseção na árvore parcial, na ordem topológica.

    A ordem topológica põe todo dominador antes do dominado, então serve como
    numeração de pós-ordem para a subida em `_intersect`.
    """
    if reach is None:
        reach = reachable(dag)
    idom = [-1] * len(dag.succ)
    idom[dag.root] = dag.root
    pos = [0] * len(dag.succ)
    for i, v in enumerate(dag.topo):
        pos[v] = i

    for v in dag.topo[1:]:
        if not reach[v]:
            continue
        preds = [u for u in dag.pred[v] if reach[u]]
        x = preds[0]
        for p in preds[1:]:
            x = _intersect(x, p, idom, pos)
        idom[v] = x
    return idom


def idom_labels(
    dag: Dag, stream: EventStream, idom: list[int] | None = None
) -> dict[tuple, tuple | None]:
    """Mapa nó -> pai, com rótulos estáveis (eid, ator, arco)."""
    if idom is None:
        idom = immediate_dominators(dag)
    node_event = {node: i for i, node in enumerate(dag.event_node)}
    omega_of = {node: w for w, node in enumerate(dag.omega_node)}
    arc_of = {dag.first_arc + k: arc for k, arc in enumerate(dag.arc_node)}

    def label(node: int):
        if node == -1:
            return None
        if node == dag.root:
            return ("root",)
        if node in node_event:
            return ("event", stream.events[node_event[node]].eid)
        if node in arc_of:
            i, j = arc_of[node]
            return ("arc", stream.events[i].eid, stream.events[j].eid)
        return ("omega", omega_of[node])

    out: dict[tuple, tuple | None] = {("root",): ("root",)}
    for i, node in enumerate(dag.event_node):
        out[("event", stream.events[i].eid)] = label(idom[node])
    for node, (i, j) in arc_of.items():
        out[("arc", stream.events[i].eid, stream.events[j].eid)] = label(idom[node])
    for w, omega in enumerate(dag.omega_node):
        out[("omega", w)] = label(idom[omega])
    return out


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
    reach = reachable(dag)
    idom = immediate_dominators(dag, reach)
    out: dict[int, dict[str, set]] = {}

    for w, omega in enumerate(dag.omega_node):
        if w == source or not reach[omega]:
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
