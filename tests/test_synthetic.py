import math

import pytest

from tgbiconn import oracle, synthetic
from tgbiconn.synthetic import (
    FAMILIES,
    t_chain,
    t_counterexample,
    t_cycle,
    t_diamond,
    t_hourglass,
)


def cuts(graph):
    return {kind: set(values) for kind, values in graph.labels.items()}


def test_families_registry():
    assert FAMILIES == {
        "S1": "T-Hourglass",
        "S2": "T-Cycle",
        "S4": "T-Chain",
        "S5": "T-Diamond",
        "S9": "T-Counterexample",
    }


@pytest.mark.parametrize("left", [1, 2, 3])
@pytest.mark.parametrize("right", [1, 2, 3])
def test_hourglass_planted_matches_oracle(left, right):
    graph = t_hourglass(left=left, right=right)
    assert graph.planted == graph.labels
    assert cuts(graph) == {
        "actors": {graph.stream.labels.index("b")},
        "events": set(),
        "transitions": set(),
    }
    b = graph.stream.labels.index("b")
    assert graph.source not in graph.labels["actors"]
    assert graph.target not in graph.labels["actors"]
    assert b not in (graph.source, graph.target)


@pytest.mark.parametrize("left", [1, 2, 3])
@pytest.mark.parametrize("right", [1, 2, 3])
def test_cycle_has_no_cut_for_query(left, right):
    graph = t_cycle(left=left, right=right)
    assert graph.planted == graph.labels
    assert cuts(graph) == {"actors": set(), "events": set(), "transitions": set()}


def test_cycle_route_events_are_still_cuts_for_inner_pairs():
    graph = t_cycle(left=1, right=1)
    stream = graph.stream
    s = stream.labels.index("s")
    a = stream.labels.index("a1")
    # para o par (s, a1) o evento s -> a1 e corte, mesmo nao sendo corte do par
    # consultado (s, w), que tem duas rotas independentes.
    single = oracle.pair_cuts(stream, graph.delta, s, a)
    assert single["events"] == {1}
    assert graph.labels["events"] == frozenset()


@pytest.mark.parametrize("length", [0, 1, 2, 3, 5])
def test_chain_all_internal_actors_and_events(length):
    graph = t_chain(length=length)
    assert graph.planted == graph.labels
    internal = {graph.stream.labels.index(f"a{i}") for i in range(1, length + 1)}
    eids = {event.eid for event in graph.stream.events}
    events = graph.stream.events
    transitions = {
        (events[i].eid, events[i + 1].eid) for i in range(len(events) - 1)
    }
    assert cuts(graph) == {
        "actors": internal,
        "events": eids,
        "transitions": transitions,
    }


@pytest.mark.parametrize("block", ["order", "delta"])
def test_diamond_query_cuts(block):
    graph = t_diamond(block=block)
    assert graph.planted == graph.labels
    assert cuts(graph) == {
        "actors": {graph.stream.labels.index("a")},
        "events": {1, 2},
        "transitions": {(1, 2)},
    }
    if block == "order":
        assert math.isinf(graph.delta)
    else:
        assert graph.delta == 2.0


@pytest.mark.parametrize("family", sorted(FAMILIES))
@pytest.mark.parametrize("seed", range(8))
def test_generate_is_deterministic_and_consistent(family, seed):
    first = synthetic.generate(family, seed)
    second = synthetic.generate(family, seed)
    assert first.stream.digest() == second.stream.digest()
    assert first.params == second.params
    assert first.planted == first.labels
    assert first.source != first.target
    assert 0 <= first.source < first.stream.num_actors
    assert 0 <= first.target < first.stream.num_actors
    eids = [event.eid for event in first.stream.events]
    assert len(eids) == len(set(eids))
    t0, t1 = first.window
    assert all(t0 <= event.t <= t1 for event in first.stream.events)


def test_generate_rejects_unknown_family():
    with pytest.raises(ValueError):
        synthetic.generate("S99")


@pytest.mark.parametrize("delta", [0.0, 1.0, 2.0, 5.0, math.inf])
def test_relabel_matches_oracle(delta):
    graph = synthetic.generate("S1", seed=0)
    relabeled = synthetic.relabel(graph, delta)

    assert relabeled is not graph
    assert relabeled.delta == delta
    assert relabeled.stream is graph.stream
    assert relabeled.planted == graph.planted
    assert relabeled.source == graph.source
    assert relabeled.target == graph.target
    assert relabeled.labels == {
        kind: frozenset(values)
        for kind, values in oracle.pair_cuts(
            graph.stream, delta, graph.source, graph.target
        ).items()
    }
    assert relabeled.global_labels == {
        "actors": frozenset(oracle.actor_cuts(graph.stream, delta)),
        "events": frozenset(oracle.event_cuts(graph.stream, delta)),
    }


def test_relabel_s5_delta_block_changes_labels():
    graph = t_diamond(block="delta")
    assert graph.delta == 2.0
    assert graph.labels["actors"] == frozenset(
        {graph.stream.labels.index("a")}
    )

    loose = synthetic.relabel(graph, math.inf)
    assert loose.labels == {
        "actors": frozenset(),
        "events": frozenset(),
        "transitions": frozenset(),
    }
    assert loose.planted == graph.planted
    assert loose.stream is graph.stream


def test_relabel_rejects_negative_delta():
    graph = t_chain(length=2)
    with pytest.raises(ValueError):
        synthetic.relabel(graph, -1.0)


def test_invalid_parameters():
    with pytest.raises(ValueError):
        t_chain(length=-1)
    with pytest.raises(ValueError):
        t_cycle(left=0, right=1)
    with pytest.raises(ValueError):
        t_hourglass(multiplicity=0)
    with pytest.raises(ValueError):
        t_diamond(block="time")
    with pytest.raises(ValueError):
        t_diamond(multiplicity=1)
    with pytest.raises(ValueError):
        t_diamond(variant=-1)
    with pytest.raises(ValueError):
        t_counterexample(variant=-1)


@pytest.mark.parametrize("family", ["S1", "S2", "S4", "S5"])
def test_e1_profile_has_20_distinct_structures(family):
    graphs = [
        synthetic.generate(family, seed, profile="e1")
        for seed in range(20)
    ]
    assert len({graph.stream.digest() for graph in graphs}) == 20
    assert len({tuple(sorted(graph.params.items())) for graph in graphs}) == 20


def test_e1_profile_s5_has_10_variants_per_block():
    graphs = [
        synthetic.generate("S5", seed, profile="e1")
        for seed in range(20)
    ]
    order = [graph for graph in graphs if graph.params["block"] == "order"]
    delta = [graph for graph in graphs if graph.params["block"] == "delta"]
    assert len(order) == len(delta) == 10
    assert len({graph.stream.digest() for graph in order}) == 10
    assert len({graph.stream.digest() for graph in delta}) == 10


def test_e1_profile_s9_has_20_variants_per_side():
    graphs = [
        synthetic.generate("S9", seed, profile="e1")
        for seed in range(40)
    ]
    triangles = [
        graph for graph in graphs if graph.params["side"] == "triangles"
    ]
    cycle = [graph for graph in graphs if graph.params["side"] == "cycle"]
    assert len(triangles) == len(cycle) == 20
    assert len({graph.stream.digest() for graph in triangles}) == 20
    assert len({graph.stream.digest() for graph in cycle}) == 20
    assert not (
        {graph.stream.digest() for graph in triangles}
        & {graph.stream.digest() for graph in cycle}
    )


@pytest.mark.parametrize("family", ["S1", "S2", "S4", "S5", "S9"])
def test_e1_profile_planted_matches_labels(family):
    total = 40 if family == "S9" else 20
    for seed in range(total):
        graph = synthetic.generate(family, seed, profile="e1")
        assert graph.planted == graph.labels
        assert graph.source != graph.target


@pytest.mark.parametrize("family", ["S1", "S2", "S4", "S5", "S9"])
def test_e1_profile_default_is_unchanged(family):
    for seed in range(8):
        old = synthetic.generate(family, seed)
        new = synthetic.generate(family, seed, profile="default")
        assert old.stream.digest() == new.stream.digest()
        assert old.params == new.params
        assert old.planted == new.planted
        assert old.labels == new.labels
        assert old.global_labels == new.global_labels


def test_generate_rejects_unknown_profile():
    with pytest.raises(ValueError):
        synthetic.generate("S1", 0, profile="x")


@pytest.mark.parametrize("block", ["order", "delta"])
@pytest.mark.parametrize("variant", range(1, 6))
def test_diamond_variants_preserve_block_and_labels(block, variant):
    graph = t_diamond(block=block, variant=variant)
    assert graph.planted == graph.labels
    assert graph.params["block"] == block
    assert graph.labels["actors"] == frozenset(
        {graph.stream.labels.index("a")}
    )
    assert graph.labels["events"] == frozenset({1, 2})
    assert graph.labels["transitions"] == frozenset({(1, 2)})


@pytest.mark.parametrize("variant", range(1, 8))
def test_counterexample_variants_preserve_wl_collision(variant):
    from dl.temporal_wl import wl_signature

    triangles = t_counterexample(seed=0, variant=variant)
    cycle = t_counterexample(seed=1, variant=variant)
    assert triangles.params["side"] == "triangles"
    assert cycle.params["side"] == "cycle"
    assert wl_signature(
        triangles.stream, rounds=6, directed=False
    ) == wl_signature(cycle.stream, rounds=6, directed=False)
    assert triangles.global_labels["actors"] == frozenset()
    assert cycle.global_labels["actors"] == frozenset(range(6))


@pytest.mark.parametrize("variant", [1, 2, 3])
def test_counterexample_variant_planted_matches_labels(variant):
    graph = t_counterexample(seed=0, variant=variant)
    assert graph.planted == graph.labels
