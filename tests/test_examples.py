import pytest

from tgbiconn import oracle
from tgbiconn.examples import CASES, build
from tgbiconn.expansion import successor_lists
from tgbiconn.reachability import reachable_by_search

IDS = [c.name for c in CASES]


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_global_cuts(case):
    s = build(case)
    actors = {s.label(v) for v in oracle.actor_cuts(s, case.delta)}
    events = set(oracle.event_cuts(s, case.delta))
    transitions = set(oracle.transition_cuts(s, case.delta))
    assert actors == case.actor_cuts
    assert events == case.event_cuts
    assert transitions == case.transition_cuts


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_featured_pair(case):
    s = build(case)
    a, b = (s.labels.index(x) for x in case.featured)
    cuts = oracle.pair_cuts(s, case.delta, a, b)
    assert {s.label(v) for v in cuts["actors"]} == case.featured_actor_cuts
    assert cuts["events"] == case.featured_event_cuts
    assert cuts["transitions"] == case.featured_transition_cuts


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_witnesses_are_real(case):
    s = build(case)
    succ = successor_lists(s, case.delta)
    events = s.events
    index = {e.eid: i for i, e in enumerate(events)}
    incident = {v: set() for v in range(s.num_actors)}
    for i, e in enumerate(events):
        incident[e.u].add(i)
        incident[e.v].add(i)

    for eid, (a, b) in oracle.event_cuts(s, case.delta).items():
        assert b in reachable_by_search(s, a, succ=succ)
        assert b not in reachable_by_search(
            s, a, succ=succ, forbid_nodes={index[eid]}
        )

    for v, (a, b) in oracle.actor_cuts(s, case.delta).items():
        assert b in reachable_by_search(s, a, succ=succ)
        assert b not in reachable_by_search(
            s, a, succ=succ, forbid_nodes=incident[v]
        )

    for (i, j), (a, b) in oracle.transition_cuts(s, case.delta).items():
        assert b in reachable_by_search(s, a, succ=succ)
        assert b not in reachable_by_search(
            s, a, succ=succ, forbid_arcs={(index[i], index[j])}
        )


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_trivial_event_cuts(case):
    s = build(case)
    got = oracle.trivial_event_cuts(s, oracle.event_cuts(s, case.delta))
    assert got == case.trivial_event_cuts


@pytest.mark.parametrize("case", [c for c in CASES if c.kappa], ids=["R1", "R3"])
def test_kappa(case):
    s = build(case)
    a, b = (s.labels.index(x) for x in case.featured)
    for name, expected in case.kappa.items():
        v = s.labels.index(name)
        assert oracle.kappa(s, case.delta, v, a, b) == expected
