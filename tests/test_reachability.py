import math
import random

from tgbiconn import oracle
from tgbiconn.examples import CASES, build
from tgbiconn.reachability import reachable_actors, reachable_by_search
from tgbiconn.temporal_graph import Event, EventStream


def test_latest_arrival_is_needed_with_finite_delta():
    # chegar em v às 1h não ajuda: a partida é às 12h e delta=2.
    # a chegada às 10h é a que vale.
    s = EventStream(
        [Event(0, 1, 1), Event(0, 1, 10), Event(1, 2, 12)],
        num_actors=3,
    )
    assert 2 in reachable_actors(s, 0, delta=2)
    assert 2 in reachable_by_search(s, 0, delta=2)


def test_scan_matches_search_on_random_streams():
    rng = random.Random(7)
    for _ in range(200):
        n = rng.randint(1, 12)
        actors = rng.randint(2, 6)
        events = []
        for i in range(n):
            u = rng.randrange(actors)
            v = rng.randrange(actors - 1)
            if v >= u:
                v += 1
            events.append(Event(u, v, rng.randint(0, 4), i))
        s = EventStream(events, actors)
        for delta in (0, 1, 2, math.inf):
            for source in range(actors):
                assert reachable_actors(s, source, delta) == reachable_by_search(
                    s, source, delta
                )


def test_reachability_is_not_transitive():
    case = next(c for c in CASES if c.name == "R10")
    s = build(case)
    u, v, w = (s.labels.index(x) for x in ("u", "v", "w"))
    assert v in reachable_actors(s, u)
    assert w in reachable_actors(s, v)
    assert w not in reachable_actors(s, u)


def test_reachability_is_not_symmetric():
    case = next(c for c in CASES if c.name == "R5")
    s = build(case)
    a, b = s.labels.index("s"), s.labels.index("w")
    assert b in reachable_actors(s, a)
    assert a not in reachable_actors(s, b)


def test_tie_break_by_eid_at_delta_zero():
    # 0->1 antes de 1->2 no desempate: caminho existe
    ok = EventStream([Event(0, 1, 1, 1), Event(1, 2, 1, 2)], 3)
    assert 2 in reachable_actors(ok, 0, delta=0)
    # ordem inversa dos ids: o caminho não existe
    bad = EventStream([Event(0, 1, 1, 2), Event(1, 2, 1, 1)], 3)
    assert 2 not in reachable_actors(bad, 0, delta=0)


def test_actor_cuts_ignore_pairs_with_the_actor():
    # remover u destrói u->v, mas o par tem u como extremo
    s = EventStream([Event(0, 1, 1)], 2)
    assert oracle.actor_cuts(s) == {}
