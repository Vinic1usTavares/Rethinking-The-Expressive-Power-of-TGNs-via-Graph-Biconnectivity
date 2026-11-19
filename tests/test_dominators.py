import math
import random

import pytest

from tgbiconn import dominators as dom, oracle
from tgbiconn.examples import CASES, build
from tgbiconn.temporal_graph import Event, EventStream


@pytest.mark.parametrize("case", CASES, ids=[c.name for c in CASES])
def test_dominators_match_examples(case):
    s = build(case)
    assert set(dom.event_cuts(s, case.delta)) == case.event_cuts
    assert set(dom.transition_cuts(s, case.delta)) == case.transition_cuts


@pytest.mark.parametrize("case", CASES, ids=[c.name for c in CASES])
def test_dominators_match_featured_pairs(case):
    s = build(case)
    u, v = (s.labels.index(x) for x in case.featured)
    cuts = dom.pair_cuts(s, case.delta, u, v)
    assert cuts["events"] == case.featured_event_cuts
    assert cuts["transitions"] == case.featured_transition_cuts


def test_differential_pair_cuts_against_oracle():
    rng = random.Random(42)
    for _ in range(30):
        n = rng.randint(1, 8)
        num_actors = rng.randint(2, 5)
        events = []
        for i in range(n):
            u = rng.randrange(num_actors)
            v = rng.randrange(num_actors - 1)
            if v >= u:
                v += 1
            events.append(Event(u, v, rng.randint(0, 3), i))
        stream = EventStream(events, num_actors)
        for delta in (0, 1, math.inf):
            for s in range(num_actors):
                for w in range(num_actors):
                    if s == w:
                        continue
                    got = dom.pair_cuts(stream, delta, s, w)
                    want = oracle.pair_cuts(stream, delta, s, w)
                    assert got["events"] == want["events"]
                    assert got["transitions"] == want["transitions"]


def test_differential_global_cuts_against_oracle():
    rng = random.Random(1337)
    for _ in range(15):
        n = rng.randint(1, 9)
        num_actors = rng.randint(2, 5)
        events = []
        for i in range(n):
            u = rng.randrange(num_actors)
            v = rng.randrange(num_actors - 1)
            if v >= u:
                v += 1
            events.append(Event(u, v, rng.randint(0, 4), i))
        stream = EventStream(events, num_actors)
        for delta in (1, math.inf):
            assert set(dom.event_cuts(stream, delta)) == set(
                oracle.event_cuts(stream, delta)
            )
            assert set(dom.transition_cuts(stream, delta)) == set(
                oracle.transition_cuts(stream, delta)
            )
