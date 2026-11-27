import pytest

from dl.temporal_wl import wl_signature
from tgbiconn.temporal_graph import Event, EventStream


def stream(events, n):
    return EventStream([Event(u, v, t, i) for i, (u, v, t) in enumerate(events)], n)


def stream_eid(events, n):
    return EventStream([Event(u, v, t, eid) for u, v, t, eid in events], n)


def test_relabeling_preserves_signature():
    edges = [(0, 1, 1), (1, 2, 2), (2, 0, 3), (0, 2, 4)]
    base = stream(edges, 3)
    perm = {0: 2, 1: 0, 2: 1}
    moved = stream([(perm[u], perm[v], t) for u, v, t in edges], 3)
    assert wl_signature(base) == wl_signature(moved)


def test_timestamp_order_matters():
    one = stream([(0, 1, 1), (1, 2, 2)], 3)
    two = stream([(0, 1, 2), (1, 2, 1)], 3)
    assert wl_signature(one) != wl_signature(two)


def test_directed_and_undirected_differ():
    forward = stream([(0, 1, 1), (1, 2, 2)], 3)
    inward = stream([(0, 1, 1), (2, 1, 2)], 3)
    assert wl_signature(forward) != wl_signature(inward)
    assert wl_signature(forward, directed=False) == wl_signature(
        inward, directed=False
    )


def test_rounds_zero_is_initial_color():
    base = stream([(0, 1, 1)], 2)
    assert len(set(wl_signature(base, rounds=0))) == 1


def test_eid_tie_break_is_invisible_by_default():
    # mesmos (u,v,t), ordens de eid diferentes entre eventos simultaneos.
    first = stream_eid(
        [(1, 2, 0, 0), (0, 2, 0, 1), (0, 1, 0, 3), (0, 1, 0, 4), (0, 1, 1, 2)],
        3,
    )
    second = stream_eid(
        [(0, 1, 0, 1), (0, 2, 0, 2), (1, 2, 0, 3), (0, 1, 0, 4), (0, 1, 1, 0)],
        3,
    )
    assert wl_signature(first, source=0, target=2) == wl_signature(
        second, source=0, target=2
    )
    assert wl_signature(
        first, source=0, target=2, include_eid=True
    ) != wl_signature(second, source=0, target=2, include_eid=True)


def test_invalid_rounds():
    base = stream([(0, 1, 1)], 2)
    with pytest.raises(ValueError):
        wl_signature(base, rounds=-1)
