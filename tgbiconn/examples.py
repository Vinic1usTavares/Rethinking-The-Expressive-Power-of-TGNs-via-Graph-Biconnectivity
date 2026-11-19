"""Exemplos R1-R10 do memo, com os rótulos esperados.

Os ids de evento seguem a ordem em que os eventos aparecem no memo. O campo
`featured` é o par que o exemplo discute; os conjuntos globais incluem cortes
para outros pares e por isso são maiores em vários casos.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .temporal_graph import Event, EventStream

INF = math.inf


@dataclass(frozen=True)
class Case:
    name: str
    actors: tuple[str, ...]
    events: tuple[tuple[str, str, float], ...]
    window: tuple[float, float]
    delta: float
    actor_cuts: frozenset[str]
    event_cuts: frozenset[int]
    transition_cuts: frozenset[tuple[int, int]]
    featured: tuple[str, str]
    featured_actor_cuts: frozenset[str]
    featured_event_cuts: frozenset[int]
    featured_transition_cuts: frozenset[tuple[int, int]]
    trivial_event_cuts: frozenset[int] = field(default_factory=frozenset)
    kappa: dict[str, int] = field(default_factory=dict)


def build(case: Case) -> EventStream:
    ids = {name: i for i, name in enumerate(case.actors)}
    events = [
        Event(ids[u], ids[v], t, k + 1)
        for k, (u, v, t) in enumerate(case.events)
    ]
    stream = EventStream(events, len(case.actors), case.actors)
    return stream.window(*case.window)


CASES = (
    Case(
        name="R1",
        actors=("s", "a", "w"),
        events=(("s", "a", 1), ("a", "w", 2), ("s", "a", 5), ("a", "w", 6)),
        window=(0, 10),
        delta=INF,
        actor_cuts=frozenset({"a"}),
        event_cuts=frozenset(),
        transition_cuts=frozenset(),
        featured=("s", "w"),
        featured_actor_cuts=frozenset({"a"}),
        featured_event_cuts=frozenset(),
        featured_transition_cuts=frozenset(),
        kappa={"a": 2},
    ),
    Case(
        name="R2",
        actors=("u", "v", "z"),
        events=(("u", "v", 1),),
        window=(0, 5),
        delta=INF,
        actor_cuts=frozenset(),
        event_cuts=frozenset({1}),
        transition_cuts=frozenset(),
        featured=("u", "v"),
        featured_actor_cuts=frozenset(),
        featured_event_cuts=frozenset({1}),
        featured_transition_cuts=frozenset(),
        trivial_event_cuts=frozenset({1}),
    ),
    Case(
        name="R3",
        actors=("s", "a", "w"),
        events=(("s", "a", 1), ("s", "a", 2), ("a", "w", 3)),
        window=(0, 5),
        delta=INF,
        actor_cuts=frozenset({"a"}),
        event_cuts=frozenset({3}),
        transition_cuts=frozenset(),
        featured=("s", "w"),
        featured_actor_cuts=frozenset({"a"}),
        featured_event_cuts=frozenset({3}),
        featured_transition_cuts=frozenset(),
        trivial_event_cuts=frozenset({3}),
        kappa={"a": 1},
    ),
    Case(
        name="R4",
        actors=("s", "a", "b", "w"),
        events=(("s", "a", 1), ("a", "b", 2), ("b", "w", 3)),
        window=(0, 5),
        delta=INF,
        actor_cuts=frozenset({"a", "b"}),
        event_cuts=frozenset({1, 2, 3}),
        transition_cuts=frozenset({(1, 2), (2, 3)}),
        featured=("s", "w"),
        featured_actor_cuts=frozenset({"a", "b"}),
        featured_event_cuts=frozenset({1, 2, 3}),
        featured_transition_cuts=frozenset({(1, 2), (2, 3)}),
        trivial_event_cuts=frozenset({1, 2, 3}),
    ),
    Case(
        name="R5",
        actors=("s", "a", "b", "w"),
        events=(("s", "a", 1), ("a", "w", 2), ("s", "b", 3), ("b", "w", 2)),
        window=(0, 5),
        delta=INF,
        actor_cuts=frozenset({"a"}),
        event_cuts=frozenset({1, 2, 3, 4}),
        transition_cuts=frozenset({(1, 2)}),
        featured=("s", "w"),
        featured_actor_cuts=frozenset({"a"}),
        featured_event_cuts=frozenset({1, 2}),
        featured_transition_cuts=frozenset({(1, 2)}),
        trivial_event_cuts=frozenset({3, 4}),
    ),
    Case(
        name="R6",
        actors=("s", "a", "b", "w"),
        events=(("s", "a", 1), ("a", "w", 2), ("s", "b", 1), ("b", "w", 2)),
        window=(0, 5),
        delta=INF,
        actor_cuts=frozenset(),
        event_cuts=frozenset({1, 2, 3, 4}),
        transition_cuts=frozenset(),
        featured=("s", "w"),
        featured_actor_cuts=frozenset(),
        featured_event_cuts=frozenset(),
        featured_transition_cuts=frozenset(),
        trivial_event_cuts=frozenset({1, 2, 3, 4}),
    ),
    Case(
        name="R7",
        actors=("s", "v", "w", "y"),
        events=(("s", "v", 1), ("v", "w", 2), ("w", "y", 3), ("y", "s", 4)),
        window=(0, 6),
        delta=INF,
        actor_cuts=frozenset({"v", "w", "y"}),
        event_cuts=frozenset({1, 2, 3, 4}),
        transition_cuts=frozenset({(1, 2), (2, 3), (3, 4)}),
        featured=("s", "w"),
        featured_actor_cuts=frozenset({"v"}),
        featured_event_cuts=frozenset({1, 2}),
        featured_transition_cuts=frozenset({(1, 2)}),
        trivial_event_cuts=frozenset({1, 2, 3, 4}),
    ),
    Case(
        name="R8a-W1",
        actors=("s", "a", "b", "w"),
        events=(("s", "a", 1), ("a", "w", 2)),
        window=(0, 4),
        delta=INF,
        actor_cuts=frozenset({"a"}),
        event_cuts=frozenset({1, 2}),
        transition_cuts=frozenset({(1, 2)}),
        featured=("s", "w"),
        featured_actor_cuts=frozenset({"a"}),
        featured_event_cuts=frozenset({1, 2}),
        featured_transition_cuts=frozenset({(1, 2)}),
        trivial_event_cuts=frozenset({1, 2}),
    ),
    Case(
        name="R8a-W2",
        actors=("s", "a", "b", "w"),
        events=(("s", "a", 1), ("a", "w", 2), ("s", "b", 5), ("b", "w", 6)),
        window=(0, 10),
        delta=INF,
        actor_cuts=frozenset(),
        event_cuts=frozenset({1, 2, 3, 4}),
        transition_cuts=frozenset(),
        featured=("s", "w"),
        featured_actor_cuts=frozenset(),
        featured_event_cuts=frozenset(),
        featured_transition_cuts=frozenset(),
        trivial_event_cuts=frozenset({1, 2, 3, 4}),
    ),
    Case(
        name="R8b-W1",
        actors=("s", "a", "b", "w", "x"),
        events=(("s", "b", 1), ("b", "w", 2)),
        window=(0, 4),
        delta=INF,
        actor_cuts=frozenset({"b"}),
        event_cuts=frozenset({1, 2}),
        transition_cuts=frozenset({(1, 2)}),
        featured=("s", "x"),
        featured_actor_cuts=frozenset(),
        featured_event_cuts=frozenset(),
        featured_transition_cuts=frozenset(),
        trivial_event_cuts=frozenset({1, 2}),
    ),
    Case(
        name="R8b-W2",
        actors=("s", "a", "b", "w", "x"),
        events=(("s", "b", 1), ("b", "w", 2), ("s", "a", 5), ("a", "x", 6)),
        window=(0, 10),
        delta=INF,
        actor_cuts=frozenset({"a", "b"}),
        event_cuts=frozenset({1, 2, 3, 4}),
        transition_cuts=frozenset({(1, 2), (3, 4)}),
        featured=("s", "x"),
        featured_actor_cuts=frozenset({"a"}),
        featured_event_cuts=frozenset({3, 4}),
        featured_transition_cuts=frozenset({(3, 4)}),
        trivial_event_cuts=frozenset({1, 2, 3, 4}),
    ),
    Case(
        name="R9",
        actors=("s1", "s2", "v", "w"),
        events=(("s1", "v", 1), ("v", "w", 2), ("s2", "w", 1)),
        window=(0, 4),
        delta=INF,
        actor_cuts=frozenset({"v"}),
        event_cuts=frozenset({1, 2, 3}),
        transition_cuts=frozenset({(1, 2)}),
        featured=("s1", "w"),
        featured_actor_cuts=frozenset({"v"}),
        featured_event_cuts=frozenset({1, 2}),
        featured_transition_cuts=frozenset({(1, 2)}),
        trivial_event_cuts=frozenset({1, 2, 3}),
    ),
    Case(
        name="R10",
        actors=("u", "v", "w"),
        events=(("u", "v", 5), ("v", "w", 1)),
        window=(0, 10),
        delta=INF,
        actor_cuts=frozenset(),
        event_cuts=frozenset({1, 2}),
        transition_cuts=frozenset(),
        featured=("u", "w"),
        featured_actor_cuts=frozenset(),
        featured_event_cuts=frozenset(),
        featured_transition_cuts=frozenset(),
        trivial_event_cuts=frozenset({1, 2}),
    ),
)
