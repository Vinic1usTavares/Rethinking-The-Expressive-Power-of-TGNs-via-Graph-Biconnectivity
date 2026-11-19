"""Oráculo por remoção. É a referência dos rótulos, não o algoritmo rápido."""

from __future__ import annotations

import math
from collections import defaultdict
from itertools import combinations

from .expansion import continuation_arcs, successor_lists
from .reachability import reachable_by_search
from .temporal_graph import EventStream


def _degrees(stream: EventStream):
    out_deg = [0] * stream.num_actors
    in_deg = [0] * stream.num_actors
    for e in stream.events:
        out_deg[e.u] += 1
        in_deg[e.v] += 1
    return out_deg, in_deg


def _incident(stream: EventStream) -> dict[int, set[int]]:
    inc: dict[int, set[int]] = defaultdict(set)
    for i, e in enumerate(stream.events):
        inc[e.u].add(i)
        inc[e.v].add(i)
    return inc


def _base(stream: EventStream, succ) -> dict[int, set[int]]:
    return {s: reachable_by_search(stream, s, succ=succ)
            for s in range(stream.num_actors)}


def _witness(base, after, out_deg, in_deg, exclude=None, trivial=None):
    """Primeiro par (s,w) separado, opcionalmente filtrando por trivialidade."""
    for s, reach in base.items():
        if exclude is not None and s == exclude:
            continue
        for w in range(len(out_deg)):
            if w == s or (exclude is not None and w == exclude):
                continue
            if w not in reach or w in after[s]:
                continue
            is_trivial = out_deg[s] == 1 or in_deg[w] == 1
            if trivial is not None and is_trivial != trivial:
                continue
            return (s, w)
    return None


def event_cuts(stream: EventStream, delta: float = math.inf) -> dict[int, tuple[int, int]]:
    succ = successor_lists(stream, delta)
    base = _base(stream, succ)
    out_deg, in_deg = _degrees(stream)
    cuts = {}
    for i, e in enumerate(stream.events):
        after = {s: reachable_by_search(stream, s, succ=succ, forbid_nodes={i})
                 for s in range(stream.num_actors)}
        w = _witness(base, after, out_deg, in_deg, trivial=False)
        if w is None:
            w = _witness(base, after, out_deg, in_deg, trivial=True)
        if w is not None:
            cuts[e.eid] = w
    return cuts


def actor_cuts(stream: EventStream, delta: float = math.inf) -> dict[int, tuple[int, int]]:
    succ = successor_lists(stream, delta)
    base = _base(stream, succ)
    out_deg, in_deg = _degrees(stream)
    inc = _incident(stream)
    cuts = {}
    for v in range(stream.num_actors):
        after = {s: reachable_by_search(stream, s, succ=succ, forbid_nodes=inc[v])
                 for s in range(stream.num_actors) if s != v}
        w = _witness(base, after, out_deg, in_deg, exclude=v)
        if w is not None:
            cuts[v] = w
    return cuts


def transition_cuts(
    stream: EventStream, delta: float = math.inf
) -> dict[tuple[int, int], tuple[int, int]]:
    succ = successor_lists(stream, delta)
    base = _base(stream, succ)
    out_deg, in_deg = _degrees(stream)
    cuts = {}
    for i, j in continuation_arcs(stream, delta):
        after = {s: reachable_by_search(stream, s, succ=succ, forbid_arcs={(i, j)})
                 for s in range(stream.num_actors)}
        w = _witness(base, after, out_deg, in_deg)
        if w is not None:
            cuts[(stream.events[i].eid, stream.events[j].eid)] = w
    return cuts


def trivial_event_cuts(
    stream: EventStream, cuts: dict[int, tuple[int, int]]
) -> set[int]:
    """Cortes cuja testemunha tem fonte de grau 1 ou alvo de grau 1."""
    out_deg, in_deg = _degrees(stream)
    return {eid for eid, (s, w) in cuts.items()
            if out_deg[s] == 1 or in_deg[w] == 1}


def pair_cuts(stream: EventStream, delta: float, s: int, w: int) -> dict[str, set]:
    """Cortes de ator, evento e transição para um par específico."""
    succ = successor_lists(stream, delta)
    inc = _incident(stream)
    res: dict[str, set] = {"actors": set(), "events": set(), "transitions": set()}
    if w not in reachable_by_search(stream, s, succ=succ):
        return res

    for v in range(stream.num_actors):
        if v in (s, w):
            continue
        if w not in reachable_by_search(stream, s, succ=succ, forbid_nodes=inc[v]):
            res["actors"].add(v)

    for i, e in enumerate(stream.events):
        if w not in reachable_by_search(stream, s, succ=succ, forbid_nodes={i}):
            res["events"].add(e.eid)

    for i, j in continuation_arcs(stream, delta):
        if w not in reachable_by_search(stream, s, succ=succ, forbid_arcs={(i, j)}):
            res["transitions"].add((stream.events[i].eid, stream.events[j].eid))
    return res


def kappa(
    stream: EventStream,
    delta: float,
    v: int,
    s: int,
    w: int,
    max_incident: int = 12,
) -> float:
    """Menor subconjunto de S_v cuja remoção destrói s -> w."""
    if v in (s, w) or s == w:
        return math.inf
    succ = successor_lists(stream, delta)
    if w not in reachable_by_search(stream, s, succ=succ):
        return math.inf
    inc = sorted(_incident(stream)[v])
    if len(inc) > max_incident:
        raise ValueError("muitos eventos incidentes para força bruta")
    for k in range(1, len(inc) + 1):
        for subset in combinations(inc, k):
            if w not in reachable_by_search(
                stream, s, succ=succ, forbid_nodes=set(subset)
            ):
                return k
    return math.inf
