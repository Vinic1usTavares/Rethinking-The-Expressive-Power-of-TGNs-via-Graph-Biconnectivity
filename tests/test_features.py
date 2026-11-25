import math
import random

import pytest

from tgbiconn import dominators, features, oracle
from tgbiconn.examples import CASES, build
from tgbiconn.expansion import continuation_arcs, successor_lists
from tgbiconn.reachability import reachable_by_search
from tgbiconn.temporal_graph import Event, EventStream


def random_stream(rng, n_max=7, actors_max=5):
    n = rng.randint(1, n_max)
    actors = rng.randint(2, actors_max)
    events = []
    t = 0
    for i in range(n):
        t += rng.randint(0, 1)
        u = rng.randrange(actors)
        v = rng.randrange(actors - 1)
        if v >= u:
            v += 1
        events.append(Event(u, v, t, i))
    return EventStream(events, actors)


@pytest.mark.parametrize("seed", range(20))
def test_kappa_flow_matches_oracle(seed):
    rng = random.Random(seed)
    stream = random_stream(rng)
    actors = stream.num_actors

    for delta in (0, 1, math.inf):
        for source in range(actors):
            for target in range(actors):
                if source == target:
                    continue
                table = features.kappa_table(stream, delta, source, target)
                for actor in range(actors):
                    expected = oracle.kappa(
                        stream, delta, actor, source, target
                    )
                    assert table[actor] == expected


def test_kappa_examples():
    cases = {case.name: case for case in CASES}
    for name, pair, actor, value in (
        ("R1", ("s", "w"), "a", 2),
        ("R3", ("s", "w"), "a", 1),
    ):
        case = cases[name]
        stream = build(case)
        s, w = (stream.labels.index(x) for x in pair)
        v = stream.labels.index(actor)
        assert features.kappa_flow(stream, case.delta, s, w, v) == value


def test_kappa_edge_cases():
    stream = build({case.name: case for case in CASES}["R10"])
    assert features.kappa_flow(stream, math.inf, 0, 2, 1) == math.inf
    assert features.kappa_flow(stream, math.inf, 0, 0, 1) == math.inf
    assert features.kappa_flow(stream, math.inf, 0, 2, 0) == math.inf
    assert features.kappa_table(stream, math.inf, 0, 2)[0] == math.inf

    isolated = build({case.name: case for case in CASES}["R2"])
    assert features.kappa_flow(isolated, math.inf, 0, 1, 2) == math.inf
    with pytest.raises(ValueError):
        features.kappa_flow(isolated, math.inf, 0, 1, 3)


def test_earliest_arrival_chain():
    stream = build({case.name: case for case in CASES}["R4"])
    got = features.earliest_arrival(stream, 0)
    assert got == [-math.inf, 1, 2, 3]


def test_earliest_arrival_branch_and_delta():
    stream = build({case.name: case for case in CASES}["R5"])
    assert features.earliest_arrival(stream, 0) == [-math.inf, 1, 3, 2]

    blocked = EventStream(
        [Event(0, 1, 1, 0), Event(1, 2, 3, 1)], 3
    )
    assert features.earliest_arrival(blocked, 0, delta=1) == [
        -math.inf, 1, None
    ]
    assert features.earliest_arrival(blocked, 0, delta=2) == [
        -math.inf, 1, 3
    ]


def test_latest_departure_chain():
    stream = build({case.name: case for case in CASES}["R4"])
    assert features.latest_departure(stream, 3) == [1, 2, 3, None]


def test_latest_departure_branch():
    stream = EventStream(
        [
            Event(0, 1, 1, 0),
            Event(1, 3, 5, 1),
            Event(0, 2, 2, 2),
            Event(2, 3, 3, 3),
        ],
        4,
    )
    assert features.latest_departure(stream, 3) == [2, 5, 3, None]


def test_latest_departure_is_not_transitive():
    stream = build({case.name: case for case in CASES}["R10"])
    assert features.latest_departure(stream, 2) == [None, 1, None]


def test_dominance_features_match_source_cuts():
    rng = random.Random(7)
    for _ in range(20):
        stream = random_stream(rng)
        for source in range(stream.num_actors):
            for delta in (0, 1, math.inf):
                assert features.dominance_features(
                    stream, source, delta
                ) == dominators.source_cuts(stream, source, delta)


def brute_criticality(stream, delta):
    succ = successor_lists(stream, delta)
    base = {
        s: reachable_by_search(stream, s, delta, succ=succ)
        for s in range(stream.num_actors)
    }
    events = {}
    for i, event in enumerate(stream.events):
        count = 0
        for source, reach in base.items():
            after = reachable_by_search(
                stream, source, delta, succ=succ, forbid_nodes={i}
            )
            count += sum(
                1 for w in reach if w != source and w not in after
            )
        if count:
            events[event.eid] = count

    transitions = {}
    for i, j in continuation_arcs(stream, delta):
        count = 0
        for source, reach in base.items():
            after = reachable_by_search(
                stream, source, delta, succ=succ, forbid_arcs={(i, j)}
            )
            count += sum(
                1 for w in reach if w != source and w not in after
            )
        if count:
            transitions[(stream.events[i].eid, stream.events[j].eid)] = count

    pairs = sum(len(reach) - 1 for reach in base.values())
    return {
        "reachable_pairs": pairs,
        "events": dict(sorted(events.items())),
        "transitions": dict(sorted(transitions.items())),
    }


@pytest.mark.parametrize("seed", range(15))
def test_criticality_matches_bruteforce(seed):
    rng = random.Random(seed)
    stream = random_stream(rng)
    for delta in (0, 1, math.inf):
        assert features.criticality_scores(
            stream, delta
        ) == brute_criticality(stream, delta)
