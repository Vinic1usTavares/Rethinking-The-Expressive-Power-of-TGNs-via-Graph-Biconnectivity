"""Gera docs/examples.html com os casos R1-R10.

A página mostra o stream, o DAG de expansão e os rótulos do oráculo. A remoção
de ator, evento ou transição é refeita no navegador, para que a definição possa
ser testada à mão.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tgbiconn import dominators, oracle
from tgbiconn.examples import CASES, build
from tgbiconn.expansion import continuation_arcs

TEMPLATE = ROOT / "scripts" / "examples_template.html"
TARGET = ROOT / "docs" / "examples.html"


def _delta(delta):
    return "inf" if math.isinf(delta) else delta


def _witness(stream, pair):
    return [stream.label(pair[0]), stream.label(pair[1])]


def _dag_payload(stream, source, delta):
    dag = dominators.build_dag(stream, source, delta)
    reach = dominators.reachable(dag)
    idom = dominators.immediate_dominators(dag, reach)
    node_event = {node: i for i, node in enumerate(dag.event_node)}
    omega_of = {node: w for w, node in enumerate(dag.omega_node)}
    arc_of = {dag.first_arc + k: arc for k, arc in enumerate(dag.arc_node)}

    nodes = []
    for node in range(len(dag.succ)):
        item = {"id": node, "reach": reach[node], "idom": idom[node]}
        if node == dag.root:
            item.update(kind="root", label=f"r_{stream.label(source)}")
        elif node in node_event:
            e = stream.events[node_event[node]]
            item.update(
                kind="event",
                label=f"e{e.eid}",
                eid=e.eid,
                tail=stream.label(e.u),
                head=stream.label(e.v),
                t=e.t,
            )
        elif node in arc_of:
            i, j = arc_of[node]
            a, b = stream.events[i], stream.events[j]
            item.update(
                kind="arc",
                label=f"e{a.eid}→e{b.eid}",
                tail=a.eid,
                head=b.eid,
            )
        else:
            w = omega_of[node]
            item.update(kind="omega", label=f"ω_{stream.label(w)}", actor=w)
        nodes.append(item)

    edges = [[u, v] for u in range(len(dag.succ)) for v in dag.succ[u]]
    return {
        "root": dag.root,
        "nodes": nodes,
        "edges": edges,
        "topo": list(dag.topo),
        "source": source,
    }


def _case_payload(case):
    stream = build(case)
    labels = stream.labels
    delta = case.delta

    actor_cuts = oracle.actor_cuts(stream, delta)
    event_cuts = oracle.event_cuts(stream, delta)
    transition_cuts = oracle.transition_cuts(stream, delta)
    trivial = oracle.trivial_event_cuts(stream, event_cuts)

    s, w = (labels.index(x) for x in case.featured)
    pair = oracle.pair_cuts(stream, delta, s, w)
    kappa = {}
    for v in sorted(pair["actors"]):
        k = oracle.kappa(stream, delta, v, s, w)
        kappa[labels[v]] = "inf" if math.isinf(k) else k

    got = (
        {labels[v] for v in actor_cuts},
        set(event_cuts),
        set(transition_cuts),
        set(trivial),
        {labels[v] for v in pair["actors"]},
        set(pair["events"]),
        set(pair["transitions"]),
    )
    want = (
        set(case.actor_cuts),
        set(case.event_cuts),
        set(case.transition_cuts),
        set(case.trivial_event_cuts),
        set(case.featured_actor_cuts),
        set(case.featured_event_cuts),
        set(case.featured_transition_cuts),
    )
    if got != want:
        raise SystemExit(f"rótulos divergem do memo em {case.name}")
    for actor, value in case.kappa.items():
        if kappa.get(actor) != int(value):
            raise SystemExit(f"κ diverge do memo em {case.name}: {actor}")

    return {
        "name": case.name,
        "actors": list(labels),
        "events": [
            {"eid": e.eid, "u": e.u, "v": e.v, "t": e.t}
            for e in stream.events
        ],
        "window": list(case.window),
        "delta": _delta(delta),
        "featured": list(case.featured),
        "labels": {
            "actor_cuts": [
                {"actor": labels[v], "witness": _witness(stream, actor_cuts[v])}
                for v in sorted(actor_cuts)
            ],
            "event_cuts": [
                {
                    "event": eid,
                    "witness": _witness(stream, event_cuts[eid]),
                    "trivial": eid in trivial,
                }
                for eid in sorted(event_cuts)
            ],
            "transition_cuts": [
                {
                    "tail": a,
                    "head": b,
                    "witness": _witness(stream, transition_cuts[(a, b)]),
                }
                for a, b in sorted(transition_cuts)
            ],
        },
        "pair": {
            "pair": list(case.featured),
            "actor_cuts": sorted(labels[v] for v in pair["actors"]),
            "event_cuts": sorted(pair["events"]),
            "transition_cuts": [list(x) for x in sorted(pair["transitions"])],
            "kappa": kappa,
        },
        "trivial_events": sorted(trivial),
        "arcs": [
            {"tail": stream.events[i].eid, "head": stream.events[j].eid}
            for i, j in continuation_arcs(stream, delta)
        ],
        "dags": {
            str(source): _dag_payload(stream, source, delta)
            for source in range(stream.num_actors)
        },
    }


def main():
    cases = [_case_payload(case) for case in CASES]
    payload = {"schema": "tgbiconn.examples-view/1", "cases": cases}
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    html = TEMPLATE.read_text(encoding="utf-8").replace("__DATA__", data)
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    TARGET.write_text(html, encoding="utf-8", newline="\n")

    total_events = sum(len(c["events"]) for c in cases)
    print(f"{len(cases)} casos, {total_events} eventos")
    print(f"-> {TARGET.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
