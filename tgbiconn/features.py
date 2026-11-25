"""Features temporais e κ por fluxo.

As features vêm de três leituras do DAG: distância (chegada mais cedo,
partida mais tarde), dominância (quais eventos separam um par) e criticalidade
(quantos pares cada evento separa). κ é a versão por fluxo do corte de ator;
serve de auditoria independente da força bruta de `oracle.kappa`.
"""

from __future__ import annotations

import math

from . import dominators
from .expansion import successor_lists
from .temporal_graph import EventStream


class _Dinic:
    """Fluxo máximo com capacidades inteiras; grafo pequeno, auditoria."""

    def __init__(self, size: int) -> None:
        self.size = size
        self.graph: list[list[list[int]]] = [[] for _ in range(size)]

    def add_edge(self, u: int, v: int, cap: int) -> None:
        self.graph[u].append([v, len(self.graph[v]), cap])
        self.graph[v].append([u, len(self.graph[u]) - 1, 0])

    def max_flow(self, source: int, sink: int, limit: int) -> int:
        flow = 0
        while flow < limit:
            level = [-1] * self.size
            level[source] = 0
            queue = [source]
            for u in queue:
                for v, _, cap in self.graph[u]:
                    if cap > 0 and level[v] < 0:
                        level[v] = level[u] + 1
                        queue.append(v)
            if level[sink] < 0:
                break

            it = [0] * self.size

            def dfs(u: int, pushed: int) -> int:
                if u == sink:
                    return pushed
                while it[u] < len(self.graph[u]):
                    edge = self.graph[u][it[u]]
                    v, rev, cap = edge
                    if cap > 0 and level[v] == level[u] + 1:
                        sent = dfs(v, min(pushed, cap))
                        if sent:
                            edge[2] -= sent
                            self.graph[v][rev][2] += sent
                            return sent
                    it[u] += 1
                return 0

            while flow < limit:
                sent = dfs(source, limit - flow)
                if not sent:
                    break
                flow += sent
        return flow


def _kappa_in_dag(
    dag: dominators.Dag,
    stream: EventStream,
    target: int,
    actor: int,
    reach: list[bool] | None = None,
) -> float:
    if reach is None:
        reach = dominators.reachable(dag)
    omega = dag.omega_node[target]
    if not reach[omega]:
        return math.inf

    incident = {
        dag.event_node[i]
        for i, e in enumerate(stream.events)
        if e.u == actor or e.v == actor
    }
    k = len(incident)
    if k == 0:
        return math.inf

    # Capacidade 1 nos eventos de S_v e K+1 no resto. Um corte que use qualquer
    # outro nó custa mais que K e, portanto, não separa usando só S_v.
    big = k + 1
    size = len(dag.succ)
    net = _Dinic(2 * size)
    for node in range(size):
        cap = 1 if node in incident else big
        net.add_edge(2 * node, 2 * node + 1, cap)
    for node in range(size):
        for nxt in dag.succ[node]:
            net.add_edge(2 * node + 1, 2 * nxt, big)

    flow = net.max_flow(2 * dag.root, 2 * omega + 1, big)
    return flow if flow <= k else math.inf


def kappa_flow(
    stream: EventStream,
    delta: float,
    source: int,
    target: int,
    actor: int,
) -> float:
    """Menor número de eventos de `actor` que separa `source` de `target`."""
    actors = stream.num_actors
    for value in (source, target, actor):
        if not (0 <= value < actors):
            raise ValueError("ator fora do intervalo")
    if source == target or actor in (source, target):
        return math.inf
    dag = dominators.build_dag(stream, source, delta)
    return _kappa_in_dag(dag, stream, target, actor)


def kappa_table(
    stream: EventStream, delta: float, source: int, target: int
) -> dict[int, float]:
    """κ para todos os atores, reutilizando o DAG da fonte e do alvo."""
    if source == target:
        return {
            v: math.inf for v in range(stream.num_actors) if v != source
        }
    dag = dominators.build_dag(stream, source, delta)
    reach = dominators.reachable(dag)
    return {
        v: (
            math.inf
            if v in (source, target)
            else _kappa_in_dag(dag, stream, target, v, reach)
        )
        for v in range(stream.num_actors)
    }


def earliest_arrival(
    stream: EventStream, source: int, delta: float = math.inf
) -> list[float | None]:
    """Primeiro instante em que cada ator é alcançado a partir de `source`.

    A fonte recebe -inf: ela está disponível antes de qualquer evento. Atores
    inalcançáveis recebem None.
    """
    dag = dominators.build_dag(stream, source, delta)
    reach = dominators.reachable(dag)
    out: list[float | None] = [None] * stream.num_actors
    out[source] = -math.inf
    for i, node in enumerate(dag.event_node):
        if not reach[node]:
            continue
        event = stream.events[i]
        current = out[event.v]
        if current is None or event.t < current:
            out[event.v] = event.t
    return out


def latest_departure(
    stream: EventStream, target: int, delta: float = math.inf
) -> list[float | None]:
    """Último instante de partida de cada ator que ainda alcança `target`.

    Conta o primeiro evento do caminho; o caminho vazio não conta. Atores sem
    caminho recebem None.
    """
    succ = successor_lists(stream, delta)
    n = len(stream)
    reaches = [False] * n
    for i in range(n - 1, -1, -1):
        # Os arcos de continuação sempre vão de um índice menor para um maior.
        reaches[i] = stream.events[i].v == target or any(
            reaches[j] for j in succ[i]
        )

    out: list[float | None] = [None] * stream.num_actors
    for i, event in enumerate(stream.events):
        if not reaches[i]:
            continue
        current = out[event.u]
        if current is None or event.t > current:
            out[event.u] = event.t
    return out


def dominance_features(
    stream: EventStream, source: int, delta: float = math.inf
) -> dict[int, dict[str, set]]:
    """Cortes de evento e transição por alvo, para uma fonte."""
    return dominators.source_cuts(stream, source, delta)


def criticality_scores(
    stream: EventStream, delta: float = math.inf
) -> dict[str, object]:
    """Número de pares alcançáveis separados por cada evento e transição."""
    events: dict[int, int] = {}
    transitions: dict[tuple[int, int], int] = {}
    pairs = 0

    for source in range(stream.num_actors):
        cuts = dominators.source_cuts(stream, source, delta)
        pairs += len(cuts)
        for item in cuts.values():
            for eid in item["events"]:
                events[eid] = events.get(eid, 0) + 1
            for arc in item["transitions"]:
                transitions[arc] = transitions.get(arc, 0) + 1

    return {
        "reachable_pairs": pairs,
        "events": dict(sorted(events.items())),
        "transitions": dict(sorted(transitions.items())),
    }
