"""Roda o oráculo em R1-R10 e compara com os rótulos do memo."""

import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tgbiconn import oracle
from tgbiconn.examples import CASES, build
from tgbiconn.temporal_graph import instance_hash


def delta_json(delta):
    return "inf" if math.isinf(delta) else delta


def pairs(items):
    return [[i, j] for i, j in sorted(items)]


def run_case(case):
    s = build(case)
    start = time.perf_counter()
    ac = oracle.actor_cuts(s, case.delta)
    ec = oracle.event_cuts(s, case.delta)
    tc = oracle.transition_cuts(s, case.delta)
    a, b = (s.labels.index(x) for x in case.featured)
    pc = oracle.pair_cuts(s, case.delta, a, b)
    runtime = (time.perf_counter() - start) * 1000

    got = {
        "actor_cuts": sorted(s.label(v) for v in ac),
        "event_cuts": sorted(ec),
        "transition_cuts": pairs(tc),
        "featured_actor_cuts": sorted(s.label(v) for v in pc["actors"]),
        "featured_event_cuts": sorted(pc["events"]),
        "featured_transition_cuts": pairs(pc["transitions"]),
        "trivial_event_cuts": sorted(oracle.trivial_event_cuts(s, ec)),
    }
    want = {
        "actor_cuts": sorted(case.actor_cuts),
        "event_cuts": sorted(case.event_cuts),
        "transition_cuts": pairs(case.transition_cuts),
        "featured_actor_cuts": sorted(case.featured_actor_cuts),
        "featured_event_cuts": sorted(case.featured_event_cuts),
        "featured_transition_cuts": pairs(case.featured_transition_cuts),
        "trivial_event_cuts": sorted(case.trivial_event_cuts),
    }

    entry = {
        "case": case.name,
        "graph": {
            "n_actors": s.num_actors,
            "n_events": len(s),
            "hash": instance_hash(s, *case.window, case.delta),
        },
        "window": list(case.window),
        "delta": delta_json(case.delta),
        "tie_break": "id",
        "labels": {
            "actor_cuts": [
                {"actor": s.label(v), "witness": [s.label(x) for x in ac[v]]}
                for v in sorted(ac)
            ],
            "event_cuts": [
                {"event": eid, "witness": [s.label(x) for x in ec[eid]]}
                for eid in sorted(ec)
            ],
            "transition_cuts": [
                {
                    "tail_event": i,
                    "head_event": j,
                    "witness": [s.label(x) for x in tc[(i, j)]],
                }
                for i, j in sorted(tc)
            ],
            "trivial": {"event_cuts": sorted(oracle.trivial_event_cuts(s, ec))},
        },
        "featured": {
            "pair": list(case.featured),
            "actor_cuts": sorted(s.label(v) for v in pc["actors"]),
            "event_cuts": sorted(pc["events"]),
            "transition_cuts": pairs(pc["transitions"]),
        },
        "expected": want,
        "obtained": got,
        "ok": got == want,
    }
    return entry, runtime


def main():
    results = [run_case(c) for c in CASES]
    cases = [entry for entry, _ in results]
    timings = [runtime for _, runtime in results]
    out = {
        "schema": "tgbiconn.verify/1",
        "command": "python scripts/01_verify_examples.py",
        "cases": cases,
        "summary": {
            "passed": sum(c["ok"] for c in cases),
            "failed": sum(not c["ok"] for c in cases),
        },
    }
    target = ROOT / "results" / "metrics" / "examples_R1_R10.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")

    for c, ms in zip(cases, timings):
        print(f"{c['case']:9} {'ok' if c['ok'] else 'FALHOU'}  {ms:8.2f} ms")
    s = out["summary"]
    print(f"\n{s['passed']} ok, {s['failed']} falhas -> {target.relative_to(ROOT)}")
    return 0 if s["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
