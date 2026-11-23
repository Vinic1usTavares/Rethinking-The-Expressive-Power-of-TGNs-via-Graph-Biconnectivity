"""Dominadores incrementais por fonte, para eventos em ordem (t, eid).

Ao acrescentar um evento no fim da ordem temporal, ele só tem arcos de entrada
(eventos anteriores -> novo evento) e um arco para o sorvedouro do alvo. Por
isso a árvore de dominadores só muda no próprio evento e em ω_head(e): os
demais nós mantêm o idom. A atualização é local.

O DAG é o mesmo de `dominators.build_dag`, mas aqui os nós crescem sob demanda.
Inserções fora de ordem exigem reprocessamento e são rejeitadas.
"""

from __future__ import annotations

import math

from .temporal_graph import Event

_OMEGA_POS = 10**9


class IncrementalDominators:
    def __init__(
        self, num_actors: int, source: int, delta: float = math.inf
    ) -> None:
        if not (0 <= source < num_actors):
            raise ValueError("fonte fora do intervalo")
        self.num_actors = num_actors
        self.source = source
        self.delta = delta

        self.root = 0
        self.omega = tuple(1 + w for w in range(num_actors))
        self.idom = [0] + [-1] * num_actors
        self.pos = [0] + [_OMEGA_POS + w for w in range(num_actors)]
        self.reach = [True] + [False] * num_actors

        self.events: list[Event] = []
        self.event_node: list[int] = []
        self.node_event: dict[int, int] = {}
        self.arc_node: dict[int, tuple[int, int]] = {}
        self.by_head: list[list[int]] = [[] for _ in range(num_actors)]
        self._eids: set[int] = set()
        self._next_node = 1 + num_actors
        self._next_pos = 1

    def _new_node(self) -> int:
        node = self._next_node
        self._next_node += 1
        self.idom.append(-1)
        self.pos.append(self._next_pos)
        self.reach.append(False)
        self._next_pos += 1
        return node

    def _intersect(self, a: int, b: int) -> int:
        while a != b:
            while self.pos[a] > self.pos[b]:
                a = self.idom[a]
            while self.pos[b] > self.pos[a]:
                b = self.idom[b]
        return a

    def append(self, event: Event) -> None:
        if self.events and (event.t, event.eid) < (
            self.events[-1].t,
            self.events[-1].eid,
        ):
            raise ValueError("eventos precisam entrar em ordem (t, eid)")
        if event.eid in self._eids:
            raise ValueError(f"eid repetido: {event.eid}")

        index = len(self.events)
        preds: list[int] = []

        for i in reversed(self.by_head[event.u]):
            tail_event = self.events[i]
            if event.t - tail_event.t > self.delta:
                break
            node = self._new_node()
            tail = self.event_node[i]
            self.reach[node] = self.reach[tail]
            self.idom[node] = tail if self.reach[tail] else -1
            self.arc_node[node] = (i, index)
            if self.reach[node]:
                preds.append(node)

        if event.u == self.source:
            preds.append(self.root)

        node = self._new_node()
        self.node_event[node] = index
        if preds:
            x = preds[0]
            for p in preds[1:]:
                x = self._intersect(x, p)
            self.idom[node] = x
            self.reach[node] = True

        self.events.append(event)
        self.event_node.append(node)
        self._eids.add(event.eid)
        self.by_head[event.v].append(index)

        omega = self.omega[event.v]
        if self.reach[node]:
            if self.idom[omega] == -1:
                self.idom[omega] = node
                self.reach[omega] = True
            else:
                self.idom[omega] = self._intersect(self.idom[omega], node)

    def idom_labels(self) -> dict[tuple, tuple | None]:
        def label(node: int):
            if node == -1:
                return None
            if node == self.root:
                return ("root",)
            if node in self.node_event:
                return ("event", self.events[self.node_event[node]].eid)
            if node in self.arc_node:
                i, j = self.arc_node[node]
                return ("arc", self.events[i].eid, self.events[j].eid)
            return ("omega", node - 1)

        out: dict[tuple, tuple | None] = {("root",): ("root",)}
        for i, node in enumerate(self.event_node):
            out[("event", self.events[i].eid)] = label(self.idom[node])
        for node, (i, j) in self.arc_node.items():
            out[("arc", self.events[i].eid, self.events[j].eid)] = label(
                self.idom[node]
            )
        for w, omega in enumerate(self.omega):
            out[("omega", w)] = label(self.idom[omega])
        return out

    def source_cuts(self) -> dict[int, dict[str, set]]:
        out: dict[int, dict[str, set]] = {}
        for w, omega in enumerate(self.omega):
            if w == self.source or not self.reach[omega]:
                continue
            events: set[int] = set()
            transitions: set[tuple[int, int]] = set()
            x = self.idom[omega]
            while x != self.root:
                if x in self.node_event:
                    events.add(self.events[self.node_event[x]].eid)
                elif x in self.arc_node:
                    i, j = self.arc_node[x]
                    transitions.add(
                        (self.events[i].eid, self.events[j].eid)
                    )
                x = self.idom[x]
            out[w] = {"events": events, "transitions": transitions}
        return out
