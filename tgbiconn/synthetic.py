"""Grafos sintéticos mínimos para a extensão neural.

As construções são pequenas e determinísticas. O rótulo canônico vem do oráculo
por remoção, sempre relativo ao par consultado (s, w); `planted` guarda o que a
construção deveria produzir, para que um erro no gerador apareça como divergência
e não como dado novo.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, replace

from . import oracle
from .temporal_graph import Event, EventStream


@dataclass(frozen=True)
class SyntheticGraph:
    family: str
    seed: int
    stream: EventStream
    delta: float
    window: tuple[float, float]
    source: int
    target: int
    planted: dict[str, frozenset]
    labels: dict[str, frozenset]
    params: dict
    global_labels: dict[str, frozenset]


def _labels(stream: EventStream, delta: float, source: int, target: int):
    cuts = oracle.pair_cuts(stream, delta, source, target)
    return {kind: frozenset(values) for kind, values in cuts.items()}


def _build(
    family: str,
    seed: int,
    actors: list[str],
    events: list[tuple[str, str, float, int]],
    delta: float,
    planted: dict[str, frozenset] | None,
    params: dict,
    source: str = "s",
    target: str = "w",
) -> SyntheticGraph:
    ids = {name: i for i, name in enumerate(actors)}
    stream = EventStream(
        [Event(ids[u], ids[v], t, eid) for u, v, t, eid in events],
        len(actors),
        actors,
    )
    labels = _labels(stream, delta, ids[source], ids[target])
    if planted is None:
        planted = labels
    global_labels = {
        "actors": frozenset(oracle.actor_cuts(stream, delta)),
        "events": frozenset(oracle.event_cuts(stream, delta)),
    }
    top = max((e.t for e in stream.events), default=0)
    return SyntheticGraph(
        family=family,
        seed=seed,
        stream=stream,
        delta=delta,
        window=(0, top + 1),
        source=ids[source],
        target=ids[target],
        planted=planted,
        labels=labels,
        params=params,
        global_labels=global_labels,
    )


def relabel(graph: SyntheticGraph, delta: float) -> SyntheticGraph:
    """Recalcula rótulos para outro `delta`, preservando o stream.

    `planted` continua sendo o rótulo da construção original; use `labels` e
    `global_labels` para o `delta` pedido. Serve para o experimento E6, em que o
    mesmo grafo é avaliado sob várias esperas máximas.
    """
    if delta < 0:
        raise ValueError("delta deve ser não negativo")
    labels = _labels(graph.stream, delta, graph.source, graph.target)
    global_labels = {
        "actors": frozenset(oracle.actor_cuts(graph.stream, delta)),
        "events": frozenset(oracle.event_cuts(graph.stream, delta)),
    }
    return replace(
        graph,
        delta=delta,
        labels=labels,
        global_labels=global_labels,
    )


def t_chain(seed: int = 0, length: int = 3) -> SyntheticGraph:
    """S4: caminho temporal s -> a1 -> ... -> ak -> w."""
    if length < 0:
        raise ValueError("length deve ser não negativo")
    actors = ["s"] + [f"a{i}" for i in range(1, length + 1)] + ["w"]
    events = []
    eid = 1
    events.append(("s", "a1" if length else "w", 1.0, eid))
    eid += 1
    for i in range(1, length):
        events.append((f"a{i}", f"a{i + 1}", float(i + 1), eid))
        eid += 1
    if length:
        events.append((f"a{length}", "w", float(length + 1), eid))
        eid += 1

    internal = frozenset(range(1, length + 1))
    all_events = frozenset(e[3] for e in events)
    transitions = frozenset(
        (events[i][3], events[i + 1][3]) for i in range(len(events) - 1)
    )
    return _build(
        "S4",
        seed,
        actors,
        events,
        math.inf,
        {
            "actors": internal,
            "events": all_events,
            "transitions": transitions,
        },
        {"length": length},
    )


def t_cycle(seed: int = 0, left: int = 1, right: int = 1) -> SyntheticGraph:
    """S2: duas rotas temporais independentes de s a w."""
    if left < 1 or right < 1:
        raise ValueError("as rotas precisam de ao menos um ator interno")
    actors = (
        ["s"]
        + [f"a{i}" for i in range(1, left + 1)]
        + [f"b{i}" for i in range(1, right + 1)]
        + ["w"]
    )
    events = []
    eid = 1
    prev = "s"
    for i in range(1, left + 1):
        events.append((prev, f"a{i}", float(i), eid))
        eid += 1
        prev = f"a{i}"
    events.append((prev, "w", float(left + 1), eid))
    eid += 1

    prev = "s"
    for i in range(1, right + 1):
        events.append((prev, f"b{i}", float(i), eid))
        eid += 1
        prev = f"b{i}"
    events.append((prev, "w", float(right + 1), eid))

    empty = frozenset()
    return _build(
        "S2",
        seed,
        actors,
        events,
        math.inf,
        {"actors": empty, "events": empty, "transitions": empty},
        {"left": left, "right": right},
    )


def t_hourglass(
    seed: int = 0, left: int = 2, right: int = 2, multiplicity: int = 2
) -> SyntheticGraph:
    """S1: dois lados ligados apenas pelo ator b.

    As arestas laterais e as da ponte têm `multiplicity` cópias. Com
    multiplicidade 2, nenhum evento isolado é corte: o corte é genuinamente de
    grupo, como no R1.
    """
    if left < 1 or right < 1:
        raise ValueError("os lados precisam de ao menos um ator")
    if multiplicity < 1:
        raise ValueError("multiplicity deve ser positiva")
    actors = (
        ["s"]
        + [f"l{i}" for i in range(1, left + 1)]
        + ["b"]
        + [f"r{i}" for i in range(1, right + 1)]
        + ["w"]
    )
    events = []
    eid = 1

    def add(u, v, t):
        nonlocal eid
        for k in range(multiplicity):
            events.append((u, v, t + 0.1 * k, eid))
            eid += 1

    for i in range(1, left + 1):
        add("s", f"l{i}", 1.0)
    add("s", "b", 3.0)
    add("b", "w", 4.0)
    for i in range(1, right + 1):
        add(f"r{i}", "w", 5.0)

    empty = frozenset()
    return _build(
        "S1",
        seed,
        actors,
        events,
        math.inf,
        {"actors": frozenset({actors.index("b")}), "events": empty,
         "transitions": empty},
        {"left": left, "right": right, "multiplicity": multiplicity},
    )


def t_diamond(
    seed: int = 0,
    block: str = "order",
    multiplicity: int = 2,
    variant: int = 0,
) -> SyntheticGraph:
    """S5: rota válida s -> a -> w e rota bloqueada s -> b -> w.

    `variant > 0` desloca os tempos das duas rotas sem mudar o mecanismo de
    bloqueio nem os rótulos plantados. `variant=0` mantém a construção original.
    """
    if block not in ("order", "delta"):
        raise ValueError("block deve ser 'order' ou 'delta'")
    if multiplicity < 2:
        raise ValueError("a rota bloqueada precisa de multiplicidade >= 2")
    if variant < 0:
        raise ValueError("variant deve ser não negativo")
    actors = ["s", "a", "b", "w"]
    events = []
    eid = 1

    def add(u, v, t):
        nonlocal eid
        for k in range(multiplicity):
            events.append((u, v, t + 0.1 * k, eid))
            eid += 1

    # Os deslocamentos são lineares na variante para que cada `variant` produza
    # um stream diferente, mantendo a rota válida e o bloqueio intactos.
    valid_shift = 0.1 * variant
    blocked_shift = 0.2 * variant
    events.append(("s", "a", 1.0 + valid_shift, 1))
    events.append(("a", "w", 2.0 + valid_shift, 2))
    eid = 3
    if block == "order":
        add("b", "w", 1.0 + blocked_shift)
        add("s", "b", 3.0 + blocked_shift)
        delta = math.inf
    else:
        add("s", "b", 1.0 + blocked_shift)
        add("b", "w", 5.0 + blocked_shift)
        delta = 2.0

    params = {"block": block, "multiplicity": multiplicity}
    if variant:
        params["variant"] = variant
    return _build(
        "S5",
        seed,
        actors,
        events,
        delta,
        {
            "actors": frozenset({actors.index("a")}),
            "events": frozenset({1, 2}),
            "transitions": frozenset({(1, 2)}),
        },
        params,
    )


COUNTEREXAMPLE_TRIANGLES = (
    (0, 1, 3.0), (0, 2, 2.0), (1, 2, 1.0),
    (3, 4, 3.0), (3, 5, 2.0), (4, 5, 1.0),
)
COUNTEREXAMPLE_CYCLE = (
    (0, 1, 2.0), (1, 2, 1.0), (2, 3, 3.0),
    (3, 4, 2.0), (4, 5, 1.0), (5, 0, 3.0),
)
COUNTEREXAMPLE_NAMES = ("u1", "v1", "w1", "u2", "v2", "w2")
COUNTEREXAMPLE_NAMES_CYCLE = ("u1p", "w1p", "v1p", "u2p", "w2p", "v2p")


def t_counterexample(seed: int = 0, variant: int = 0) -> SyntheticGraph:
    """S9: Figura S4, dois triangulos temporais x um ciclo de 6.

    Cada aresta nao-dirigida vira dois eventos dirigidos no mesmo instante, para
    caber no modelo dirigido. O WL colide e o rotulo global de ator difere; use
    `global_labels`, nao `labels`, nesta familia.

    `variant > 0` aplica a mesma permutação cíclica e o mesmo deslocamento
    uniforme de tempos aos dois lados. A colisão WL e os rótulos globais são
    preservados; `variant=0` mantém a construção original.
    """
    if variant < 0:
        raise ValueError("variant deve ser não negativo")
    side = "triangles" if seed % 2 == 0 else "cycle"
    edges = (
        COUNTEREXAMPLE_TRIANGLES if side == "triangles"
        else COUNTEREXAMPLE_CYCLE
    )
    names = (
        COUNTEREXAMPLE_NAMES if side == "triangles"
        else COUNTEREXAMPLE_NAMES_CYCLE
    )
    if variant:
        shift = variant % len(names)
        perm = [(i + shift) % len(names) for i in range(len(names))]
        offset = 0.25 * (variant % 7)
        edges = [(perm[u], perm[v], t + offset) for u, v, t in edges]
        source_name = names[perm[0]]
        target_name = names[perm[1]]
    else:
        source_name = names[0]
        target_name = names[1]

    events = []
    eid = 0
    for u, v, t in edges:
        events.append((names[u], names[v], t, eid))
        eid += 1
        events.append((names[v], names[u], t, eid))
        eid += 1
    params = {"side": side}
    if variant:
        params["variant"] = variant
    return _build(
        "S9",
        seed,
        list(names),
        events,
        math.inf,
        None,
        params,
        source=source_name,
        target=target_name,
    )


FAMILIES = {
    "S1": "T-Hourglass",
    "S2": "T-Cycle",
    "S4": "T-Chain",
    "S5": "T-Diamond",
    "S9": "T-Counterexample",
}


def generate(
    family: str, seed: int = 0, profile: str = "default"
) -> SyntheticGraph:
    """Gera uma instância da família.

    `profile="default"` preserva o comportamento histórico (E6 e testes).
    `profile="e1"` usa o conjunto ampliado do E1: 20 estruturas distintas em
    S1/S2/S4 e variantes temporais em S5/S9, mantendo os mecanismos e lados.
    """
    if profile not in ("default", "e1"):
        raise ValueError(f"profile desconhecido: {profile}")
    if profile == "default":
        rng = random.Random(seed)
        if family == "S1":
            return t_hourglass(
                seed,
                left=rng.randint(1, 3),
                right=rng.randint(1, 3),
                multiplicity=2,
            )
        if family == "S2":
            return t_cycle(
                seed, left=rng.randint(1, 3), right=rng.randint(1, 3)
            )
        if family == "S4":
            return t_chain(seed, length=rng.randint(2, 5))
        if family == "S5":
            return t_diamond(seed, block=rng.choice(("order", "delta")))
        if family == "S9":
            return t_counterexample(seed)
        raise ValueError(f"família desconhecida: {family}")

    # profile == "e1"
    if family == "S1":
        left = seed % 5 + 1
        right = seed // 5 + 1
        return t_hourglass(seed, left=left, right=right, multiplicity=2)
    if family == "S2":
        left = seed % 5 + 1
        right = seed // 5 + 1
        return t_cycle(seed, left=left, right=right)
    if family == "S4":
        return t_chain(seed, length=2 + seed % 20)
    if family == "S5":
        block = "order" if seed % 2 == 0 else "delta"
        return t_diamond(seed, block=block, variant=seed // 2)
    if family == "S9":
        return t_counterexample(seed, variant=seed // 2)
    raise ValueError(f"família desconhecida: {family}")
