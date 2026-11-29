"""Procura por colisao no WL temporal com rotulos de corte diferentes.

Parte A compara T-Hourglass com T-Cycle na grade de parametros. Parte B faz uma
busca aleatoria em grafos pequenos, onde colisoes sao mais provaveis. O
resultado e salvo mesmo quando negativo.
"""

from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from pathlib import Path

from dl import counterexample
from dl.temporal_wl import wl_signature
from tgbiconn import oracle, synthetic
from tgbiconn.reachability import reachable_by_search
from tgbiconn.temporal_graph import Event, EventStream


def pair_label(stream, delta, source, target):
    cuts = oracle.pair_cuts(stream, delta, source, target)
    return bool(cuts["actors"] or cuts["events"]), cuts


def part_a():
    rows = []
    hits = []
    for left in range(1, 4):
        for right in range(1, 4):
            a = synthetic.t_hourglass(left=left, right=right)
            b = synthetic.t_cycle(left=left, right=right)
            same_size = (
                a.stream.num_actors == b.stream.num_actors
                and len(a.stream) == len(b.stream)
            )
            for rounds in range(5):
                sa = wl_signature(
                    a.stream,
                    rounds=rounds,
                    source=a.source,
                    target=a.target,
                )
                sb = wl_signature(
                    b.stream,
                    rounds=rounds,
                    source=b.source,
                    target=b.target,
                )
                same = sa == sb
                row = {
                    "left": left,
                    "right": right,
                    "rounds": rounds,
                    "same": same,
                    "same_size": same_size,
                    "n_a": a.stream.num_actors,
                    "n_b": b.stream.num_actors,
                    "m_a": len(a.stream),
                    "m_b": len(b.stream),
                }
                rows.append(row)
                # so conta colisao quando n e m batem; caso contrario a
                # diferenca de tamanho ja separa as assinaturas.
                if same and same_size:
                    hits.append(row)
    return {
        "comparisons": rows,
        "hits": hits,
        "num_matched_pairs": sum(
            1 for row in rows if row["same_size"] and row["rounds"] == 0
        ),
        "note": (
            "S1 e S2 diferem em n e m em toda a grade; a comparacao 1:1 "
            "nao testa o C1. O par valido esta em wl_counterexample.json."
        ),
    }


def random_stream(rng, n, m, t_max):
    edges = []
    for i in range(m):
        u = rng.randrange(n)
        v = rng.randrange(n - 1)
        if v >= u:
            v += 1
        edges.append(Event(u, v, rng.randint(0, t_max), i))
    return EventStream(edges, n)


def random_stream_distinct(rng, n, m):
    times = list(range(m))
    rng.shuffle(times)
    edges = []
    for i in range(m):
        u = rng.randrange(n)
        v = rng.randrange(n - 1)
        if v >= u:
            v += 1
        edges.append(Event(u, v, times[i], i))
    return EventStream(edges, n)


def random_search(
    num_graphs: int,
    seed: int = 0,
    distinct_times: bool = False,
    include_eid: bool = False,
    deltas: tuple[float, ...] = (math.inf,),
):
    rng = random.Random(seed)
    groups: dict[tuple, dict[int, dict]] = defaultdict(dict)
    labels_count = {0: 0, 1: 0}
    skipped = 0
    for idx in range(num_graphs):
        delta = deltas[idx % len(deltas)]
        n = rng.randint(2, 5)
        m = rng.randint(2, 7)
        if distinct_times:
            stream = random_stream_distinct(rng, n, m)
            t_max = m - 1
        else:
            t_max = rng.randint(1, 2)
            stream = random_stream(rng, n, m, t_max)
        source, target = 0, n - 1
        if target not in reachable_by_search(stream, source, delta):
            skipped += 1
            continue
        label, cuts = pair_label(stream, delta, source, target)
        labels_count[int(label)] += 1
        sig = wl_signature(
            stream,
            rounds=3,
            source=source,
            target=target,
            include_eid=include_eid,
        )
        key = (n, m, delta, sig)
        bucket = groups[key]
        if label not in bucket:
            bucket[label] = {
                "n": n,
                "m": m,
                "delta": "inf" if math.isinf(delta) else delta,
                "t_max": t_max,
                "source": source,
                "target": target,
                "events": [
                    [e.u, e.v, e.t, e.eid] for e in stream.events
                ],
                "actors": sorted(cuts["actors"]),
                "events_cut": sorted(cuts["events"]),
            }

    ambiguous = {
        key: bucket for key, bucket in groups.items() if len(bucket) == 2
    }
    examples = []
    for key, bucket in list(ambiguous.items())[:5]:
        n, m, delta, sig = key
        examples.append(
            {
                "n": n,
                "m": m,
                "delta": "inf" if math.isinf(delta) else delta,
                "signature": list(sig),
                "by_label": bucket,
            }
        )
    return {
        "num_graphs": num_graphs,
        "distinct_times": distinct_times,
        "include_eid": include_eid,
        "deltas": [
            "inf" if math.isinf(delta) else delta for delta in deltas
        ],
        "num_reachable": sum(labels_count.values()),
        "num_skipped_unreachable": skipped,
        "num_groups": len(groups),
        "labels": labels_count,
        "num_ambiguous": len(ambiguous),
        "examples": examples,
    }


def main() -> int:
    a = part_a()
    ties = random_search(
        5000, seed=0, distinct_times=False, include_eid=False,
        deltas=(math.inf, 0.0, 1.0),
    )
    distinct = random_search(
        8000, seed=1, distinct_times=True, include_eid=False,
        deltas=(math.inf, 1.0, 2.0),
    )
    distinct_eid = random_search(
        8000, seed=1, distinct_times=True, include_eid=True,
        deltas=(math.inf, 1.0, 2.0),
    )
    counter = counterexample.report(rounds=6)

    if distinct["num_ambiguous"] == 0 and distinct_eid["num_ambiguous"] == 0:
        if ties["num_ambiguous"] > 0:
            conclusion = "positivo_por_desempate"
        elif a["hits"]:
            conclusion = "positivo"
        else:
            conclusion = "negativo"
    else:
        conclusion = "positivo_estrutural"

    global_positive = counter["wl_same"] and (
        counter["two_triangles"]["actor_cuts"]
        != counter["six_cycle"]["actor_cuts"]
    )
    out = {
        "variant": "directed",
        "conclusion": conclusion,
        "conclusion_global": (
            "positivo_estrutural" if global_positive else "negativo"
        ),
        "s1_vs_s2": a,
        "random_with_ties": ties,
        "random_distinct_times": distinct,
        "random_distinct_times_with_eid": distinct_eid,
        "counterexample": counter,
    }
    path = Path("results/metrics/wl_search.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2), encoding="utf-8", newline="\n")

    print(f"S1xS2 com mesmo tamanho: {a['num_matched_pairs']} pares")
    print(f"S1xS2 colisoes validas: {len(a['hits'])}")
    print(
        f"com empates: {ties['num_reachable']} grafos, "
        f"{ties['num_groups']} assinaturas, "
        f"{ties['num_ambiguous']} ambiguas"
    )
    print(
        f"tempos distintos: {distinct['num_reachable']} grafos, "
        f"{distinct['num_groups']} assinaturas, "
        f"{distinct['num_ambiguous']} ambiguas"
    )
    print(
        f"tempos distintos + eid: {distinct_eid['num_reachable']} grafos, "
        f"{distinct_eid['num_ambiguous']} ambiguas"
    )
    print(f"conclusao par consultado: {conclusion}")
    print(f"conclusao tarefa global: {out['conclusion_global']}")
    if global_positive:
        print(
            "  WL igual; atores de corte: "
            f"{len(counter['two_triangles']['actor_cuts'])} vs "
            f"{len(counter['six_cycle']['actor_cuts'])}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
