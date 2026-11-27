import math

import pytest

np = pytest.importorskip("numpy")

from dl import features as dlf
from dl.data import build_sample, check_no_overlap, pad_batch, split_graphs
from tgbiconn import synthetic
from tgbiconn.temporal_graph import Event, EventStream


@pytest.mark.parametrize("family", ["S1", "S2", "S4", "S5"])
def test_column_layout(family):
    graph = synthetic.generate(family, 0)
    sample = build_sample(graph)
    assert sample.actor_x.shape == (
        graph.stream.num_actors,
        len(dlf.ACTOR_COLUMNS),
    )
    assert sample.event_x.shape == (len(graph.stream), len(dlf.EVENT_COLUMNS))


def test_actor_mask_excludes_source_and_target():
    graph = synthetic.t_chain(length=3)
    sample = build_sample(graph)
    assert not sample.actor_mask[graph.source]
    assert not sample.actor_mask[graph.target]
    assert sample.event_mask.all()
    assert sample.actor_y[graph.source] == 0
    assert sample.actor_y[graph.target] == 0


def test_labels_follow_oracle():
    hourglass = synthetic.t_hourglass(left=2, right=2)
    sample = build_sample(hourglass)
    b = hourglass.stream.labels.index("b")
    assert sample.actor_y[b] == 1
    assert sample.actor_y.sum() == 1
    assert sample.event_y.sum() == 0

    chain = synthetic.t_chain(length=3)
    sample = build_sample(chain)
    assert sample.actor_y.sum() == 3
    assert sample.event_y.sum() == 4


def test_diamond_forward_gap_tracks_delta():
    order = synthetic.t_diamond(block="order")
    a = order.stream.labels.index("a")
    b = order.stream.labels.index("b")
    x = build_sample(order).actor_x
    ok = dlf.ACTOR_COLUMNS.index("forward_ok")
    gap = dlf.ACTOR_COLUMNS.index("forward_gap")
    assert x[a, ok] == 1.0
    assert x[b, ok] == 0.0
    assert x[a, gap] == pytest.approx(1.0 / 2.0)

    blocked = synthetic.t_diamond(block="delta")
    x = build_sample(blocked).actor_x
    assert x[a, ok] == 1.0
    assert x[b, ok] == 0.0
    assert x[b, gap] == pytest.approx(3.9 / 4.9)


def test_snapshot_filters_events_after_cutoff():
    graph = synthetic.t_chain(length=3)
    prefix = graph.stream.window(-math.inf, 2.0)
    _, full_x = dlf.snapshot(
        graph.stream, graph.delta, graph.source, graph.target, t_max=2.0
    )
    _, prefix_x = dlf.snapshot(
        prefix, graph.delta, graph.source, graph.target, t_max=2.0
    )
    assert full_x.shape[0] == len(prefix)
    assert np.array_equal(full_x, prefix_x)


def test_snapshot_ignores_future_suffix():
    graph = synthetic.t_chain(length=3)
    prefix = graph.stream.window(-math.inf, 2.0)
    n = graph.stream.num_actors
    labels = graph.stream.labels
    suffix = (
        EventStream(
            prefix.events + (Event(0, n - 1, 5.0, 99),), n, labels
        ),
        EventStream(
            prefix.events + (Event(1, n - 1, 5.0, 99),), n, labels
        ),
    )
    snapshots = [
        dlf.snapshot(item, graph.delta, graph.source, graph.target, t_max=2.0)
        for item in suffix
    ]
    base = dlf.snapshot(
        prefix, graph.delta, graph.source, graph.target, t_max=2.0
    )
    for actor_x, event_x in snapshots:
        assert np.array_equal(actor_x, base[0])
        assert np.array_equal(event_x, base[1])


def test_snapshot_before_first_event():
    graph = synthetic.t_chain(length=3)
    actor_x, event_x = dlf.snapshot(
        graph.stream, graph.delta, graph.source, graph.target, t_max=-1.0
    )
    assert actor_x.shape == (
        graph.stream.num_actors,
        len(dlf.ACTOR_COLUMNS),
    )
    assert event_x.shape == (0, len(dlf.EVENT_COLUMNS))


def test_split_is_graph_level_and_stratified():
    graphs = [
        synthetic.generate(family, seed)
        for family in ("S1", "S2", "S4", "S5")
        for seed in range(5)
    ]
    parts = split_graphs(graphs, seed=7)
    check_no_overlap(parts)
    assert sorted(sum(parts, [])) == list(range(len(graphs)))
    for part in parts:
        assert part
    train_families = {graphs[i].family for i in parts[0]}
    assert train_families == {"S1", "S2", "S4", "S5"}


def test_pad_batch_keeps_masks_and_shapes():
    graphs = [
        synthetic.t_chain(length=1),
        synthetic.t_hourglass(left=1, right=1),
        synthetic.t_chain(length=4),
    ]
    batch = pad_batch([build_sample(graph) for graph in graphs])
    assert batch.actor_x.shape[0] == 3
    assert batch.actor_x.shape[1] == max(
        graph.stream.num_actors for graph in graphs
    )
    for i, graph in enumerate(graphs):
        n = graph.stream.num_actors
        assert batch.actor_mask[i, n:].sum() == 0
        assert batch.event_mask[i, len(graph.stream) :].sum() == 0
        assert np.all(batch.actor_x[i, n:] == 0)
        assert np.all(batch.event_x[i, len(graph.stream) :] == 0)
