"""Benchmark dos dominadores incrementais contra recomputação.

Compara, para uma fonte, o custo de N inserções com o custo de reconstruir o DAG
e recalcular o idom após cada inserção. O tempo é local e vai para results/raw/.
"""

import json
import math
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tgbiconn import dominators as dom
from tgbiconn.expansion import continuation_arcs
from tgbiconn.incremental import IncrementalDominators
from tgbiconn.temporal_graph import Event, EventStream

CASES = (
    # n_events, n_actors, delta, source, seed
    (200, 20, math.inf, 0, 1),
    (500, 30, math.inf, 0, 2),
    (1000, 50, 2, 0, 3),
    (1000, 20, 0, 0, 4),
    (2000, 50, 1, 0, 5),
)


def sorted_stream(n, actors, seed):
    rng = random.Random(seed)
    events = []
    t = 0
    for i in range(n):
        t += rng.randint(0, 1)
        u = rng.randrange(actors)
        v = rng.randrange(actors - 1)
        if v >= u:
            v += 1
        events.append(Event(u, v, t, i))
    return EventStream(events, actors)


def incremental_time(stream, source, delta):
    inc = IncrementalDominators(stream.num_actors, source, delta)
    start = time.perf_counter()
    for event in stream.events:
        inc.append(event)
    elapsed = time.perf_counter() - start
    return inc, elapsed


def recompute_time(stream, source, delta):
    actors = stream.num_actors
    start = time.perf_counter()
    for k in range(1, len(stream) + 1):
        prefix = EventStream(stream.events[:k], actors)
        dag = dom.build_dag(prefix, source, delta)
        dom.immediate_dominators(dag)
    return time.perf_counter() - start


def run_case(n, actors, delta, source, seed):
    stream = sorted_stream(n, actors, seed)
    inc, t_inc = incremental_time(stream, source, delta)
    t_ref = recompute_time(stream, source, delta)

    ok = inc.source_cuts() == dom.source_cuts(stream, source, delta)
    return {
        "n_events": n,
        "n_actors": actors,
        "delta": "inf" if math.isinf(delta) else delta,
        "source": source,
        "continuation_arcs": len(continuation_arcs(stream, delta)),
        "incremental_s": round(t_inc, 4),
        "recompute_s": round(t_ref, 4),
        "speedup": round(t_ref / t_inc, 1) if t_inc else None,
        "final_cuts_match": ok,
    }


def main():
    rows = [run_case(*case) for case in CASES]
    out = {
        "schema": "tgbiconn.incremental/1",
        "command": "python scripts/06_incremental_benchmark.py",
        "rows": rows,
    }
    target = ROOT / "results" / "raw" / "incremental_benchmark.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")

    print(f"{'N':>6} {'V':>4} {'delta':>6} {'M':>8} {'incr':>9} {'recomp':>9} {'speedup':>9}")
    for r in rows:
        print(
            f"{r['n_events']:6} {r['n_actors']:4} {str(r['delta']):>6}"
            f" {r['continuation_arcs']:8} {r['incremental_s']:8.3f}s"
            f" {r['recompute_s']:8.3f}s {r['speedup']:8.1f}x"
        )
    failed = [r for r in rows if not r["final_cuts_match"]]
    print(f"\ncortes finais: {'ok' if not failed else 'divergentes'}")
    print(f"-> {target.relative_to(ROOT)}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
