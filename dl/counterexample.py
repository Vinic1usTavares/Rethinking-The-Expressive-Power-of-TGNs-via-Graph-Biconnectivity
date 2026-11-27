"""Contraexemplo da Figura S4 de Souza et al. (2022).

Dois triangulos temporais disjuntos contra um ciclo de 6. As TCTs locais sao
isomorfas, mas os rotulos de corte de ator diferem. O WL nao-dirigido colide; o
teste usa tempo estritamente crescente, porque eventos no mesmo instante sao
paralelos no artigo. Serve para a tarefa global "existe ator de corte?", nao
para o par consultado.
"""

from __future__ import annotations

from itertools import permutations
from typing import Iterable

from tgbiconn.temporal_graph import Event, EventStream

from .temporal_wl import wl_colors, wl_signature


NAMES = ("u1", "v1", "w1", "u2", "v2", "w2")
NAMES_CYCLE = ("u1p", "w1p", "v1p", "u2p", "w2p", "v2p")
# u1->u1p, v1->v1p, w1->w1p, u2->u2p, v2->v2p, w2->w2p
BIJECTION = {0: 0, 1: 2, 2: 1, 3: 3, 4: 5, 5: 4}

TWO_TRIANGLES = (
    (0, 1, 3), (0, 2, 2), (1, 2, 1),
    (3, 4, 3), (3, 5, 2), (4, 5, 1),
)
SIX_CYCLE = (
    (0, 1, 2), (1, 2, 1), (2, 3, 3),
    (3, 4, 2), (4, 5, 1), (5, 0, 3),
)


def build(edges: Iterable[tuple[int, int, float]], names) -> EventStream:
    return EventStream(
        [Event(u, v, t, i) for i, (u, v, t) in enumerate(edges)],
        len(names),
        list(names),
    )


def two_triangles() -> EventStream:
    return build(TWO_TRIANGLES, NAMES)


def six_cycle() -> EventStream:
    return build(SIX_CYCLE, NAMES_CYCLE)


def incident(stream: EventStream) -> dict[int, list[int]]:
    inc: dict[int, list[int]] = {v: [] for v in range(stream.num_actors)}
    for i, event in enumerate(stream.events):
        inc[event.u].append(i)
        inc[event.v].append(i)
    return inc


def undirected_reachable(
    stream: EventStream, source: int, forbidden: frozenset[int] = frozenset()
) -> set[int]:
    """Alcancabilidade nao-dirigida; `t` precisa crescer estritamente."""
    inc = incident(stream)
    best = {source: float("-inf")}
    frontier = [source]
    while frontier:
        nxt = []
        for actor in frontier:
            last = best[actor]
            for i in inc[actor]:
                if i in forbidden:
                    continue
                event = stream.events[i]
                if event.t <= last:
                    continue
                other = event.v if event.u == actor else event.u
                if best.get(other, float("-inf")) < event.t:
                    best[other] = event.t
                    nxt.append(other)
        frontier = nxt
    best.pop(source, None)
    return set(best)


def pair_cuts(stream: EventStream, source: int, target: int):
    if target not in undirected_reachable(stream, source):
        return None
    inc = incident(stream)
    actors = set()
    for v in range(stream.num_actors):
        if v in (source, target):
            continue
        if target not in undirected_reachable(
            stream, source, frozenset(inc[v])
        ):
            actors.add(v)
    events = set()
    for i, event in enumerate(stream.events):
        if target not in undirected_reachable(
            stream, source, frozenset({i})
        ):
            events.add(event.eid)
    return actors, events


def global_cuts(stream: EventStream):
    pairs = []
    actors: set[int] = set()
    events: set[int] = set()
    for s, w in permutations(range(stream.num_actors), 2):
        cuts = pair_cuts(stream, s, w)
        if cuts is None:
            continue
        pairs.append((s, w, cuts))
        actors |= cuts[0]
        events |= cuts[1]
    return pairs, actors, events


def report(rounds: int = 6) -> dict:
    g = two_triangles()
    gp = six_cycle()
    pairs_g, actors_g, events_g = global_cuts(g)
    pairs_gp, actors_gp, events_gp = global_cuts(gp)
    colors_g = wl_colors(g, rounds=rounds, directed=False)
    colors_gp = wl_colors(gp, rounds=rounds, directed=False)
    node_match = {
        NAMES[a]: colors_g[a] == colors_gp[b] for a, b in BIJECTION.items()
    }
    return {
        "variant": "undirected_strict_time",
        "n": g.num_actors,
        "m": len(g),
        "rounds": rounds,
        "wl_same": wl_signature(
            g, rounds=rounds, directed=False
        ) == wl_signature(gp, rounds=rounds, directed=False),
        "node_colors_match": node_match,
        "two_triangles": {
            "reachable_pairs": len(pairs_g),
            "actor_cuts": [NAMES[v] for v in sorted(actors_g)],
            "event_cuts": sorted(events_g),
        },
        "six_cycle": {
            "reachable_pairs": len(pairs_gp),
            "actor_cuts": [NAMES_CYCLE[v] for v in sorted(actors_gp)],
            "event_cuts": sorted(events_gp),
        },
    }
