import math

from tgbiconn import biconnectivity, dominators as dom, oracle
from tgbiconn.examples import CASES, build
from tgbiconn.temporal_graph import Event, EventStream


def test_empty_stream_has_no_cuts():
    s = EventStream([], num_actors=3)
    assert oracle.actor_cuts(s) == {}
    assert oracle.event_cuts(s) == {}
    assert oracle.transition_cuts(s) == {}
    assert dom.event_cuts(s) == {}
    assert dom.transition_cuts(s) == {}
    assert biconnectivity.exact_actor_cuts(s) == {}


def test_single_event_cuts_only_the_event():
    s = EventStream([Event(0, 1, 1)], 2)
    assert oracle.event_cuts(s) == {0: (0, 1)}
    assert dom.event_cuts(s) == {0: (0, 1)}
    assert oracle.actor_cuts(s) == {}
    assert oracle.transition_cuts(s) == {}


def test_simultaneous_events_follow_eid_order():
    ok = EventStream([Event(0, 1, 1, 1), Event(1, 2, 1, 2)], 3)
    cuts = dom.pair_cuts(ok, 0, 0, 2)
    assert cuts["events"] == {1, 2}
    assert cuts["transitions"] == {(1, 2)}
    assert cuts == {
        "events": oracle.pair_cuts(ok, 0, 0, 2)["events"],
        "transitions": oracle.pair_cuts(ok, 0, 0, 2)["transitions"],
    }

    bad = EventStream([Event(0, 1, 1, 2), Event(1, 2, 1, 1)], 3)
    assert dom.pair_cuts(bad, 0, 0, 2) == {"events": set(), "transitions": set()}


def test_delta_zero_still_allows_simultaneous_chain():
    # t igual, ids crescentes: o arco existe e a transicao e corte.
    s = EventStream([Event(0, 1, 2, 1), Event(1, 2, 2, 2)], 3)
    assert 2 in dom.pair_cuts(s, 0, 0, 2)["events"]


def test_temporal_shift_does_not_change_cuts():
    case = next(c for c in CASES if c.name == "R5")
    base = build(case)
    shifted = EventStream(
        [Event(e.u, e.v, e.t + 100, e.eid) for e in base],
        base.num_actors,
    )
    assert set(dom.event_cuts(shifted, math.inf)) == set(dom.event_cuts(base, math.inf))
    assert set(dom.transition_cuts(shifted, math.inf)) == set(
        dom.transition_cuts(base, math.inf)
    )
    assert set(biconnectivity.exact_actor_cuts(shifted)) == set(
        biconnectivity.exact_actor_cuts(base)
    )


def test_actor_renaming_permutes_actor_cuts_only():
    case = next(c for c in CASES if c.name == "R9")
    base = build(case)
    perm = [2, 0, 3, 1]
    renamed = EventStream(
        [Event(perm[e.u], perm[e.v], e.t, e.eid) for e in base],
        base.num_actors,
    )

    assert set(dom.event_cuts(renamed, math.inf)) == set(dom.event_cuts(base, math.inf))
    assert set(dom.transition_cuts(renamed, math.inf)) == set(
        dom.transition_cuts(base, math.inf)
    )
    expected = {perm[v] for v in biconnectivity.exact_actor_cuts(base)}
    assert set(biconnectivity.exact_actor_cuts(renamed)) == expected


def test_isolated_actors_do_not_create_cuts():
    case = next(c for c in CASES if c.name == "R4")
    base = build(case)
    padded = EventStream(list(base), base.num_actors + 2)
    assert set(dom.event_cuts(padded, math.inf)) == set(dom.event_cuts(base, math.inf))
    assert set(biconnectivity.exact_actor_cuts(padded)) == set(
        biconnectivity.exact_actor_cuts(base)
    )
