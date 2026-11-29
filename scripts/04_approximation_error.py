"""Erro da aproximação conservadora de cortes de ator.

A conservadora nunca tem falso positivo; o que se mede é quantos cortes exatos
ela perde. O JSON é determinístico (só contagens).
"""

import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tgbiconn import biconnectivity
from tgbiconn.examples import CASES, build
from tgbiconn.temporal_graph import Event, EventStream

SEED = 20261120
STREAMS = 200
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


def measure(s, exact, delta):
    cons = biconnectivity.conservative_actor_cuts(s, delta)
    return {
        "delta": "inf" if math.isinf(delta) else delta,
        "exact": len(exact),
        "conservative": len(cons),
        "missed": len(set(exact) - set(cons)),
    }


def main():
    rng = random.Random(SEED)
    rows = []
    for k in range(STREAMS):
        stream = random_stream(rng)
        for delta in DELTAS:
            exact = biconnectivity.exact_actor_cuts(stream, delta)
            rows.append({"stream": k, **measure(stream, exact, delta)})

    by_delta = {}
    for delta in DELTAS:
        key = "inf" if math.isinf(delta) else str(delta)
        value = "inf" if math.isinf(delta) else delta
        items = [r for r in rows if r["delta"] == value]
        exact = sum(r["exact"] for r in items)
        cons = sum(r["conservative"] for r in items)
        by_delta[key] = {
            "cases": len(items),
            "exact": exact,
            "conservative": cons,
            "missed": exact - cons,
            "recall": round(cons / exact, 4) if exact else None,
            "cases_with_miss": sum(1 for r in items if r["missed"]),
        }

    examples = []
    for case in CASES:
        stream = build(case)
        exact = biconnectivity.exact_actor_cuts(stream, case.delta)
        cons = biconnectivity.conservative_actor_cuts(stream, case.delta)
        examples.append(
            {
                "case": case.name,
                "exact": sorted(stream.label(v) for v in exact),
                "conservative": sorted(stream.label(v) for v in cons),
                "missed": sorted(stream.label(v) for v in set(exact) - set(cons)),
            }
        )

    out = {
        "schema": "tgbiconn.approx/1",
        "command": "python scripts/04_approximation_error.py",
        "seed": SEED,
        "streams": STREAMS,
        "deltas": list(by_delta),
        "by_delta": by_delta,
        "examples": examples,
    }
    target = ROOT / "results" / "metrics" / "actor_approximation.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")

    print(f"{'delta':>6} {'casos':>6} {'exatos':>7} {'cons':>5} {'perdidos':>9} {'recall':>8}")
    for name, item in by_delta.items():
        recall = "-" if item["recall"] is None else f"{item['recall']:.3f}"
        print(
            f"{name:>6} {item['cases']:6} {item['exact']:7} {item['conservative']:5}"
            f" {item['missed']:9} {recall:>8}"
        )
    missed = [(e["case"], e["missed"]) for e in examples if e["missed"]]
    print("\nexemplos com perda:", missed if missed else "nenhum")
    print(f"-> {target.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
