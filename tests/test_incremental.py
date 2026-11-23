import math
import random

import pytest

from tgbiconn import dominators as dom
from tgbiconn.incremental import IncrementalDominators
from tgbiconn.temporal_graph import Event, EventStream


def random_sorted_stream(rng):
    n = rng.randint(1, 8)
    actors = rng.randint(2, 5)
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


@pytest.mark.parametrize("seed", range(100))
def test_incremental_matches_recomputation(seed):
    rng = random.Random(seed)
    stream = random_sorted_stream(rng)
    actors = stream.num_actors

    for source in range(actors):
        for delta in (0, 1, math.inf):
            inc = IncrementalDominators(actors, source, delta)
            for k, event in enumerate(stream.events):
                inc.append(event)
                prefix = EventStream(stream.events[: k + 1], actors)
                dag = dom.build_dag(prefix, source, delta)
                assert inc.idom_labels() == dom.idom_labels(dag, prefix)
                assert inc.source_cuts() == dom.source_cuts(prefix, source, delta)


def test_rejects_out_of_order_insertion():
    inc = IncrementalDominators(3, 0)
    inc.append(Event(0, 1, 2, 1))
    with pytest.raises(ValueError):
        inc.append(Event(0, 1, 1, 2))


def test_rejects_duplicate_eid():
    inc = IncrementalDominators(3, 0)
    inc.append(Event(0, 1, 1, 7))
    with pytest.raises(ValueError):
        inc.append(Event(1, 2, 2, 7))


def test_rejects_source_out_of_range():
    with pytest.raises(ValueError):
        IncrementalDominators(3, 3)
