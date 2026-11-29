"""Benchmark de escala para cortes de evento, transição e ator.

O tempo varia com a máquina, então o JSON fica em results/raw/ e não é
versionado. A estrutura e os parâmetros ficam no próprio arquivo.
"""

import json
import math
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tgbiconn import biconnectivity, dominators as dom
from tgbiconn.expansion import continuation_arcs
from tgbiconn.temporal_graph import Event, EventStream

CASES = (
    # n_events, n_actors, delta, seed
    (200, 20, math.inf, 1),
    (500, 30, math.inf, 2),
    (1000, 50, math.inf, 3),
    (1000, 20, 2, 4),
    (2000, 50, 2, 5),
)


def random_stream(n, actors, delta, seed):
    rng = random.Random(seed)
    span = max(2, n // 4)
    events = []
    for i in range(n):
        u = rng.randrange(actors)
        v = rng.randrange(actors - 1)
        if v >= u:
            v += 1
        events.append(Event(u, v, rng.randrange(span), i))
    return EventStream(events, actors)


def run_case(n, actors, delta, seed):
    stream = random_stream(n, actors, delta, seed)
    arcs = len(continuation_arcs(stream, delta))

    start = time.perf_counter()
    events = dom.event_cuts(stream, delta)
    t_events = time.perf_counter() - start

    start = time.perf_counter()
    transitions = dom.transition_cuts(stream, delta)
    t_transitions = time.perf_counter() - start

    start = time.perf_counter()
    exact = biconnectivity.exact_actor_cuts(stream, delta)
    t_exact = time.perf_counter() - start

    start = time.perf_counter()
    conservative = biconnectivity.conservative_actor_cuts(stream, delta)
    t_conservative = time.perf_counter() - start

    return {
        "n_events": n,
        "n_actors": actors,
        "delta": "inf" if math.isinf(delta) else delta,
        "continuation_arcs": arcs,
        "event_cuts": len(events),
        "transition_cuts": len(transitions),
        "actor_cuts_exact": len(exact),
        "actor_cuts_conservative": len(conservative),
        "seconds": {
            "event_cuts": round(t_events, 3),
            "transition_cuts": round(t_transitions, 3),
            "actor_cuts_exact": round(t_exact, 3),
            "actor_cuts_conservative": round(t_conservative, 3),
        },
    }


def main():
    rows = [run_case(*case) for case in CASES]
    out = {
        "schema": "tgbiconn.scale/1",
        "command": "python scripts/03_scale_benchmark.py",
        "rows": rows,
    }
    target = ROOT / "results" / "raw" / "scale_benchmark.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")

    print(f"{'N':>6} {'V':>4} {'delta':>6} {'M':>8} {'evento':>8} {'trans':>8} {'ator':>8}")
    for r in rows:
        s = r["seconds"]
        print(
            f"{r['n_events']:6} {r['n_actors']:4} {str(r['delta']):>6}"
            f" {r['continuation_arcs']:8}"
            f" {s['event_cuts']:7.2f}s {s['transition_cuts']:7.2f}s"
            f" {s['actor_cuts_exact']:7.2f}s"
        )
    print(f"\n-> {target.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
