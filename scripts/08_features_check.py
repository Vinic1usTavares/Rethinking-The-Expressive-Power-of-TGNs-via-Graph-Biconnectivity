"""Verifica as features contra o oráculo e a força bruta.

κ por fluxo é comparado com `oracle.kappa`; a criticalidade, com a contagem por
remoção de evento/transição. As distâncias usam os exemplos R4, R5 e R10, onde o
resultado esperado está no memo. O JSON não guarda tempo de execução.
"""

import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tgbiconn import dominators, features, oracle
from tgbiconn.examples import CASES, build
from tgbiconn.expansion import continuation_arcs, successor_lists
from tgbiconn.reachability import reachable_by_search
from tgbiconn.temporal_graph import Event, EventStream

SEED = 20261125
STREAMS = 40
DELTAS = (0, 1, math.inf)

CASES_BY_NAME = {case.name: case for case in CASES}


def random_stream(rng):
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


def brute_criticality(stream, delta):
    succ = successor_lists(stream, delta)
    base = {
        s: reachable_by_search(stream, s, delta, succ=succ)
        for s in range(stream.num_actors)
    }
    events = {}
    for i, event in enumerate(stream.events):
        count = 0
        for source, reach in base.items():
            after = reachable_by_search(
                stream, source, delta, succ=succ, forbid_nodes={i}
            )
            count += sum(
                1 for w in reach if w != source and w not in after
            )
        if count:
            events[event.eid] = count

    transitions = {}
    for i, j in continuation_arcs(stream, delta):
        count = 0
        for source, reach in base.items():
            after = reachable_by_search(
                stream, source, delta, succ=succ, forbid_arcs={(i, j)}
            )
            count += sum(
                1 for w in reach if w != source and w not in after
            )
        if count:
            transitions[(stream.events[i].eid, stream.events[j].eid)] = count

    pairs = sum(len(reach) - 1 for reach in base.values())
    return {
        "reachable_pairs": pairs,
        "events": dict(sorted(events.items())),
        "transitions": dict(sorted(transitions.items())),
    }


class Checks:
    def __init__(self):
        self.count = {}
        self.failed = {}
        self.details = []

    def record(self, name, passed, detail=None):
        self.count[name] = self.count.get(name, 0) + 1
        if passed:
            return
        self.failed[name] = self.failed.get(name, 0) + 1
        if detail is not None and len(self.details) < 20:
            self.details.append({"check": name, "detail": detail})

    def summary(self):
        return {
            name: {
                "checked": self.count[name],
                "failed": self.failed.get(name, 0),
            }
            for name in sorted(self.count)
        }


def check_kappa(checks, stream, delta, tag):
    for source in range(stream.num_actors):
        for target in range(stream.num_actors):
            if source == target:
                continue
            table = features.kappa_table(stream, delta, source, target)
            for actor in range(stream.num_actors):
                want = oracle.kappa(stream, delta, actor, source, target)
                checks.record(
                    "kappa_flow_vs_oracle",
                    table[actor] == want,
                    {
                        "tag": tag,
                        "delta": "inf" if math.isinf(delta) else delta,
                        "source": source,
                        "target": target,
                        "actor": actor,
                        "got": table[actor],
                        "want": want,
                    },
                )


def check_criticality(checks, stream, delta, tag):
    got = features.criticality_scores(stream, delta)
    want = brute_criticality(stream, delta)
    checks.record(
        "criticality_vs_bruteforce",
        got == want,
        {
            "tag": tag,
            "delta": "inf" if math.isinf(delta) else delta,
            "got": got,
            "want": want,
        },
    )


def check_dominance(checks, stream, delta, tag):
    for source in range(stream.num_actors):
        got = features.dominance_features(stream, source, delta)
        want = dominators.source_cuts(stream, source, delta)
        checks.record(
            "dominance_vs_source_cuts",
            got == want,
            {"tag": tag, "delta": delta, "source": source},
        )


def labelled(stream, values):
    out = {}
    for i, value in enumerate(values):
        if value is None:
            out[stream.labels[i]] = None
        elif value == -math.inf:
            out[stream.labels[i]] = "-inf"
        elif value == math.inf:
            out[stream.labels[i]] = "inf"
        else:
            out[stream.labels[i]] = value
    return out


def distance_examples():
    out = {}
    expected = {
        "R4": {
            "earliest_arrival": [-math.inf, 1, 2, 3],
            "latest_departure": [1, 2, 3, None],
            "target": 3,
        },
        "R5": {
            "earliest_arrival": [-math.inf, 1, 3, 2],
            "latest_departure": [1, 2, 2, None],
            "target": 3,
        },
        "R10": {
            "earliest_arrival": [-math.inf, 5, None],
            "latest_departure": [None, 1, None],
            "target": 2,
        },
    }

    ok = True
    for name, want in expected.items():
        stream = build(CASES_BY_NAME[name])
        earliest = features.earliest_arrival(stream, 0)
        latest = features.latest_departure(stream, want["target"])
        passed = (
            earliest == want["earliest_arrival"]
            and latest == want["latest_departure"]
        )
        ok = ok and passed
        out[name] = {
            "target": stream.labels[want["target"]],
            "earliest_arrival": labelled(stream, earliest),
            "latest_departure": labelled(stream, latest),
            "ok": passed,
        }
    return ok, out


def kappa_examples():
    out = {}
    ok = True
    for name in ("R1", "R3"):
        case = CASES_BY_NAME[name]
        stream = build(case)
        source, target = (stream.labels.index(x) for x in case.featured)
        table = features.kappa_table(stream, case.delta, source, target)
        got = {
            stream.labels[v]: ("inf" if math.isinf(k) else int(k))
            for v, k in table.items()
        }
        want = {actor: int(value) for actor, value in case.kappa.items()}
        passed = all(got[actor] == value for actor, value in want.items())
        ok = ok and passed
        out[name] = {
            "pair": list(case.featured),
            "got": got,
            "want": want,
            "ok": passed,
        }
    return ok, out


def main():
    rng = random.Random(SEED)
    checks = Checks()

    for k in range(STREAMS):
        stream = random_stream(rng)
        for delta in DELTAS:
            tag = f"stream-{k}"
            check_kappa(checks, stream, delta, tag)
            check_criticality(checks, stream, delta, tag)
            check_dominance(checks, stream, delta, tag)

    distance_ok, distance = distance_examples()
    kappa_ok, kappa = kappa_examples()

    summary = checks.summary()
    failures = sum(item["failed"] for item in summary.values())
    ok = failures == 0 and distance_ok and kappa_ok

    out = {
        "schema": "tgbiconn.features-check/1",
        "command": "python scripts/08_features_check.py",
        "seed": SEED,
        "params": {
            "streams": STREAMS,
            "deltas": ["inf" if math.isinf(d) else d for d in DELTAS],
        },
        "checks": summary,
        "distance_examples": distance,
        "kappa_examples": kappa,
        "failures": checks.details,
        "summary": {
            "checks": sum(item["checked"] for item in summary.values()),
            "failed": failures,
            "distance_examples_ok": distance_ok,
            "kappa_examples_ok": kappa_ok,
            "ok": ok,
        },
    }

    target = ROOT / "results" / "metrics" / "features_checks.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )

    for name, item in summary.items():
        print(f"{name:32} {item['checked']:5} checagens  {item['failed']:3} falhas")
    print(f"distancias R4/R5/R10: {'ok' if distance_ok else 'falhou'}")
    print(f"kappa de R1/R3:       {'ok' if kappa_ok else 'falhou'}")
    print(f"\n{failures} falhas -> {target.relative_to(ROOT)}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
