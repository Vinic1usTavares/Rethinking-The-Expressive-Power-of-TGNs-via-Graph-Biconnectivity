"""Verifica os dominadores incrementais contra recomputação.

Para cada sequência, compara a árvore de dominadores e os cortes da fonte após
cada inserção. O JSON só guarda contagens, então é determinístico.
"""

import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tgbiconn import dominators as dom
from tgbiconn.incremental import IncrementalDominators
from tgbiconn.temporal_graph import Event, EventStream

SEED = 20261123
SEQUENCES = 100
DELTAS = (0, 1, math.inf)


def random_sorted_stream(rng):
    n = rng.randint(1, 8)
    actors = rng.randint(2, 5)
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


def main():
    rng = random.Random(SEED)
    idom_checks = 0
    cut_checks = 0
    failures = []

    for sequence in range(SEQUENCES):
        stream = random_sorted_stream(rng)
        actors = stream.num_actors
        for source in range(actors):
            for delta in DELTAS:
                inc = IncrementalDominators(actors, source, delta)
                for k, event in enumerate(stream.events):
                    inc.append(event)
                    prefix = EventStream(stream.events[: k + 1], actors)
                    dag = dom.build_dag(prefix, source, delta)

                    idom_checks += 1
                    if inc.idom_labels() != dom.idom_labels(dag, prefix):
                        failures.append(
                            {
                                "check": "idom",
                                "sequence": sequence,
                                "source": source,
                                "delta": "inf" if math.isinf(delta) else delta,
                                "insertion": k,
                            }
                        )
                        continue

                    cut_checks += 1
                    if inc.source_cuts() != dom.source_cuts(
                        prefix, source, delta
                    ):
                        failures.append(
                            {
                                "check": "cuts",
                                "sequence": sequence,
                                "source": source,
                                "delta": "inf" if math.isinf(delta) else delta,
                                "insertion": k,
                            }
                        )

    out = {
        "schema": "tgbiconn.incremental-check/1",
        "command": "python scripts/05_incremental_check.py",
        "seed": SEED,
        "sequences": SEQUENCES,
        "deltas": ["inf" if math.isinf(d) else d for d in DELTAS],
        "idom_checks": idom_checks,
        "cut_checks": cut_checks,
        "failures": failures[:20],
        "summary": {
            "failed": len(failures),
            "ok": not failures,
        },
    }
    target = ROOT / "results" / "metrics" / "incremental_checks.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")

    print(f"{idom_checks} comparações de idom, {cut_checks} de cortes")
    print(f"{len(failures)} falhas -> {target.relative_to(ROOT)}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
