import random

import networkx as nx
import pytest

from tgbiconn import oracle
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
