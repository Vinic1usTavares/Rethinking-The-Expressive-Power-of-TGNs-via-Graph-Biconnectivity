"""Checagens aleatórias: dominadores, cortes e redução estática.

Compara as versões rápidas com o oráculo por remoção e com o NetworkX.
O JSON de saída não guarda tempo de execução para continuar determinístico.
"""

import json
import math
import random
import sys
import time
from pathlib import Path

import networkx as nx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tgbiconn import biconnectivity, dominators as dom, oracle
from tgbiconn.temporal_graph import Event, EventStream

SEED = 20261120
STREAMS = 100
STATIC_GRAPHS = 100
DELTAS = (0, 1, 2, math.inf)


def random_stream(rng):
    n = rng.randint(1, 8)
    actors = rng.randint(2, 5)
    events = []
    for i in range(n):
        u = rng.randrange(actors)
        v = rng.randrange(actors - 1)
        if v >= u:
            v += 1
        events.append(Event(u, v, rng.randint(0, 3), i))
    return EventStream(events, actors)


def static_to_temporal(graph):
    n = graph.number_of_nodes()
    events = []
    eid = 0
    for t in range(1, n + 1):
        for u, v in sorted(graph.edges()):
            events.append(Event(u, v, float(t), eid))
            eid += 1
            events.append(Event(v, u, float(t), eid))
            eid += 1
    return EventStream(events, num_actors=n)


class Checks:
    def __init__(self):
        self.count = {}
        self.failed = {}
        self.details = []

    def record(self, name, passed, detail=None):
        self.count[name] = self.count.get(name, 0) + 1
        if not passed:
            self.failed[name] = self.failed.get(name, 0) + 1
            if detail is not None and len(self.details) < 20:
                self.details.append({"check": name, "detail": detail})

    def summary(self):
        names = sorted(self.count)
        return {
            name: {
                "checked": self.count[name],
                "failed": self.failed.get(name, 0),
            }
            for name in names
        }


def check_stream(checks, stream, delta, tag):
    want_events = set(oracle.event_cuts(stream, delta))
    got_events = set(dom.event_cuts(stream, delta))
    checks.record(
        "event_cuts_vs_oracle",
        got_events == want_events,
        {"tag": tag, "delta": delta, "diff": sorted(got_events ^ want_events)},
    )

    want_transitions = set(oracle.transition_cuts(stream, delta))
    got_transitions = set(dom.transition_cuts(stream, delta))
    checks.record(
        "transition_cuts_vs_oracle",
        got_transitions == want_transitions,
        {
            "tag": tag,
            "delta": delta,
            "diff": sorted(got_transitions ^ want_transitions),
        },
    )

    want_actors = set(oracle.actor_cuts(stream, delta))
    got_actors = set(biconnectivity.exact_actor_cuts(stream, delta))
    checks.record(
        "actor_cuts_vs_oracle",
        got_actors == want_actors,
        {"tag": tag, "delta": delta, "diff": sorted(got_actors ^ want_actors)},
    )

    cons = set(biconnectivity.conservative_actor_cuts(stream, delta))
    checks.record(
        "actor_conservative_subset",
        cons <= want_actors,
        {"tag": tag, "delta": delta, "extra": sorted(cons - want_actors)},
    )


def check_idom(checks, stream, delta, tag):
    for s in range(stream.num_actors):
        dag = dom.build_dag(stream, s, delta)
        ours = dom.immediate_dominators(dag, dom.dominators(dag))
        graph = nx.DiGraph()
        graph.add_nodes_from(range(len(dag.succ)))
        graph.add_edges_from((u, v) for u, vs in enumerate(dag.succ) for v in vs)
        want = nx.immediate_dominators(graph, dag.root)
        ok = True
        for node in dag.topo:
            if node == dag.root:
                continue
            if ours[node] == -1:
                ok = ok and node not in want
            else:
                ok = ok and want.get(node) == ours[node]
        checks.record(
            "idom_vs_networkx",
            ok,
            {"tag": tag, "delta": delta, "source": s},
        )


def check_t1(checks, graph, tag):
    stream = static_to_temporal(graph)
    got = set(biconnectivity.exact_actor_cuts(stream))
    want = set(nx.articulation_points(graph))
    checks.record(
        "t1_vs_articulation_points",
        got == want,
        {"tag": tag, "n": graph.number_of_nodes(), "diff": sorted(got ^ want)},
    )


def main():
    start = time.perf_counter()
    rng = random.Random(SEED)
    checks = Checks()

    for k in range(STREAMS):
        stream = random_stream(rng)
        for delta in DELTAS:
            tag = f"stream-{k}"
            check_stream(checks, stream, delta, tag)
            check_idom(checks, stream, delta, tag)

    for k in range(STATIC_GRAPHS):
        n = rng.randint(3, 7)
        graph = nx.random_labeled_tree(n, seed=SEED + k)
        for _ in range(rng.randint(0, 2)):
            u = rng.randrange(n)
            v = rng.randrange(n - 1)
            if v >= u:
                v += 1
            graph.add_edge(u, v)
        check_t1(checks, graph, f"static-{k}")

    summary = checks.summary()
    failures = sum(item["failed"] for item in summary.values())
    out = {
        "schema": "tgbiconn.checks/1",
        "command": "python scripts/02_random_checks.py",
        "seed": SEED,
        "params": {
            "streams": STREAMS,
            "static_graphs": STATIC_GRAPHS,
            "deltas": ["inf" if math.isinf(d) else d for d in DELTAS],
        },
        "checks": summary,
        "failures": checks.details,
        "summary": {
            "checks": sum(item["checked"] for item in summary.values()),
            "failed": failures,
            "ok": failures == 0,
        },
    }

    target = ROOT / "results" / "metrics" / "random_checks.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    for name, item in summary.items():
        print(f"{name:32} {item['checked']:5} checagens  {item['failed']:3} falhas")
    print(f"\n{failures} falhas -> {target.relative_to(ROOT)}")
    print(f"tempo: {time.perf_counter() - start:.2f} s")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
