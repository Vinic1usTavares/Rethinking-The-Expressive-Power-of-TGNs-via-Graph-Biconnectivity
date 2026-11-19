import math

import pytest

from tgbiconn.temporal_graph import Event, EventStream, instance_hash


def stream(*events, labels=None):
    return EventStream(
        [Event(u, v, t) for u, v, t in events],
        num_actors=3 if labels is None else len(labels),
        labels=labels,
    )


def test_rejects_self_loop():
    with pytest.raises(ValueError):
        EventStream([Event(0, 0, 1)], 2)


def test_rejects_duplicate_eid():
    with pytest.raises(ValueError):
        EventStream([Event(0, 1, 1, 7), Event(1, 2, 2, 7)], 3)


def test_sorts_by_time_then_eid():
    s = EventStream([Event(0, 1, 5, 2), Event(0, 1, 1, 9), Event(0, 1, 5, 1)], 3)
    assert [(e.t, e.eid) for e in s] == [(1, 9), (5, 1), (5, 2)]


def test_window_keeps_labels():
    s = stream((0, 1, 1), (1, 2, 5), labels=("s", "a", "w"))
    w = s.window(0, 2)
    assert len(w) == 1
    assert w.label(2) == "w"


def test_split_is_causal():
    events = [Event(0, 1, t) for t in (1, 2, 2, 2, 3, 4)]
    train, val, test = EventStream(events, 3).split((0.5, 0.25, 0.25))
    assert (len(train), len(val), len(test)) == (3, 1, 2)
    assert (train.events[-1].t, train.events[-1].eid) < (
        val.events[0].t,
        val.events[0].eid,
    )
    assert (val.events[-1].t, val.events[-1].eid) < (
        test.events[0].t,
        test.events[0].eid,
    )


def test_hash_changes_with_window():
    s = stream((0, 1, 1), (1, 2, 5))
    assert instance_hash(s, 0, 10, math.inf) != instance_hash(s.window(0, 2), 0, 2, math.inf)


def test_hash_is_stable():
    a = stream((0, 1, 1), (1, 2, 2))
    b = stream((0, 1, 1), (1, 2, 2))
    assert instance_hash(a, 0, 5, math.inf) == instance_hash(b, 0, 5, math.inf)
