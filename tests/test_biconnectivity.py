import random

import networkx as nx
import pytest

from tgbiconn import biconnectivity, dominators as dom, oracle
from tgbiconn.examples import CASES, build
from tgbiconn.temporal_graph import Event, EventStream


def static_to_temporal(G: nx.Graph) -> EventStream:
    """Temporalização de T1: para cada aresta {u, v} e cada t in 1..n, emite ambos sentidos."""
    n = G.number_of_nodes()
    events = []
    eid = 0
    for t in range(1, n + 1):
        for u, v in sorted(G.edges()):
            events.append(Event(u, v, float(t), eid))
            eid += 1
            events.append(Event(v, u, float(t), eid))
            eid += 1
    return EventStream(events, num_actors=n)


@pytest.mark.parametrize("seed", range(15))
def test_t1_static_reduction_matches_articulation_points(seed):
    rng = random.Random(seed)
    n = rng.randint(3, 8)
    G = nx.random_labeled_tree(n, seed=seed)
    # Adiciona algumas arestas extras mantendo o grafo conexo e simples
    extra_edges = rng.randint(0, 3)
    for _ in range(extra_edges):
        u = rng.randrange(n)
        v = rng.randrange(n - 1)
        if v >= u:
            v += 1
        G.add_edge(u, v)

    stream = static_to_temporal(G)
    got_actors = set(oracle.actor_cuts(stream).keys())
    want_actors = set(nx.articulation_points(G))
    assert got_actors == want_actors

def random_stream(rng, max_events=8, max_actors=5):
    n = rng.randint(1, max_events)
    actors = rng.randint(2, max_actors)
    events = []
    for i in range(n):
        u = rng.randrange(actors)
        v = rng.randrange(actors - 1)
        if v >= u:
            v += 1
        events.append(Event(u, v, rng.randint(0, 3), i))
    return EventStream(events, actors)


def test_exact_actor_cuts_match_oracle_on_examples():
    for case in CASES:
        s = build(case)
        got = {s.label(v) for v in biconnectivity.exact_actor_cuts(s, case.delta)}
        assert got == case.actor_cuts


def test_exact_actor_cuts_match_oracle_on_random_streams():
    rng = random.Random(2026)
    for _ in range(40):
        stream = random_stream(rng)
        for delta in (0, 1, 2, float("inf")):
            assert set(biconnectivity.exact_actor_cuts(stream, delta)) == set(
                oracle.actor_cuts(stream, delta)
            )


def test_conservative_actor_cuts_have_no_false_positives():
    rng = random.Random(77)
    for _ in range(30):
        stream = random_stream(rng)
        for delta in (1, float("inf")):
            cons = set(biconnectivity.conservative_actor_cuts(stream, delta))
            exact = set(oracle.actor_cuts(stream, delta))
            assert cons <= exact


def test_r1_shows_conservative_is_strict():
    # Em R1 nenhum evento isolado e corte: dois caminhos disjuntos. Mesmo assim
    # o ator a separa, entao a aproximacao por eventos perde o corte.
    case = next(c for c in CASES if c.name == "R1")
    s = build(case)
    assert biconnectivity.conservative_actor_cuts(s, case.delta) == {}
    assert {s.label(v) for v in biconnectivity.exact_actor_cuts(s, case.delta)} == {"a"}


def test_idom_matches_networkx():
    rng = random.Random(99)
    for _ in range(25):
        stream = random_stream(rng)
        for delta in (0, 1, float("inf")):
            for s in range(stream.num_actors):
                dag = dom.build_dag(stream, s, delta)
                ours = dom.immediate_dominators(dag, dom.dominators(dag))
                graph = nx.DiGraph()
                graph.add_nodes_from(range(len(dag.succ)))
                graph.add_edges_from(
                    (u, v) for u, vs in enumerate(dag.succ) for v in vs
                )
                want = nx.immediate_dominators(graph, dag.root)
                for node in dag.topo:
                    if node == dag.root:
                        continue
                    if ours[node] == -1:
                        assert node not in want
                    else:
                        assert want[node] == ours[node]
