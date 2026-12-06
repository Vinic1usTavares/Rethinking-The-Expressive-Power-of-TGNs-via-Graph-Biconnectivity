"""Baselines triviais e estruturais para o E1.

Le os mesmos grafos/splits do E1 e calcula, por familia e tarefa:
  - tudo negativo;
  - tudo positivo;
  - melhor constante (ator x evento);
  - ator conservador + evento exato (apenas tarefa global).

Nenhum modelo e treinado. O JSON gerado alimenta a tabela de baselines do
artigo. O baseline conservador usa `conservative_actor_cuts` para atores e
`dominators.event_cuts` para eventos; ele e estrutural, nao aprendido.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np

from dl.data import build_sample, e1_folds
from tgbiconn import biconnectivity, dominators, synthetic

ROOT = Path(__file__).resolve().parents[1]
FAMILIES = ("S1", "S2", "S4", "S5", "S9")
BASE_FAMILIES = ("S1", "S2", "S4", "S5")
TASKS = ("pair", "global")
SEEDS_PER_FAMILY = 20
S9_SEEDS = 40
SPLIT_SEED = 42


def build_graphs() -> list:
    graphs = []
    for family in BASE_FAMILIES:
        for seed in range(SEEDS_PER_FAMILY):
            graphs.append(synthetic.generate(family, seed, profile="e1"))
    for seed in range(S9_SEEDS):
        graphs.append(synthetic.generate("S9", seed, profile="e1"))
    return graphs


def exact_constant(sample, actor_value: int, event_value: int) -> bool:
    actor_pred = np.full(sample.actor_y.shape, actor_value, dtype=bool)
    event_pred = np.full(sample.event_y.shape, event_value, dtype=bool)
    actor_ok = bool(
        np.array_equal(
            actor_pred[sample.actor_mask], sample.actor_y[sample.actor_mask]
        )
    )
    event_ok = bool(
        np.array_equal(
            event_pred[sample.event_mask], sample.event_y[sample.event_mask]
        )
    )
    return actor_ok and event_ok


def conservative_exact(sample, graph) -> bool:
    actors = set(biconnectivity.conservative_actor_cuts(graph.stream, graph.delta))
    event_eids = set(dominators.event_cuts(graph.stream, graph.delta))
    eid_to_index = {
        event.eid: index for index, event in enumerate(graph.stream.events)
    }
    events = {eid_to_index[eid] for eid in event_eids}
    actor_pred = np.zeros(sample.actor_y.shape, dtype=bool)
    event_pred = np.zeros(sample.event_y.shape, dtype=bool)
    for actor in actors:
        actor_pred[actor] = True
    for event in events:
        event_pred[event] = True
    actor_ok = bool(
        np.array_equal(
            actor_pred[sample.actor_mask], sample.actor_y[sample.actor_mask]
        )
    )
    event_ok = bool(
        np.array_equal(
            event_pred[sample.event_mask], sample.event_y[sample.event_mask]
        )
    )
    return actor_ok and event_ok


def main() -> int:
    graphs = build_graphs()
    folds = e1_folds(graphs, seed=SPLIT_SEED)

    payload = {
        "experiment": "E1-baselines",
        "description": (
            "Baselines triviais (tudo negativo, tudo positivo, melhor "
            "constante) e baseline estrutural (ator conservador + evento "
            "exato) nos mesmos grafos de teste do E1."
        ),
        "families": list(FAMILIES),
        "split_seed": SPLIT_SEED,
        "tasks": {},
    }

    for task in TASKS:
        task_payload = {}
        for family in FAMILIES:
            test_indices = sorted(
                {
                    index
                    for fold in folds
                    for index in fold.test
                    if graphs[index].family == family
                }
            )
            samples = [
                build_sample(graphs[index], task=task) for index in test_indices
            ]
            constants = {
                f"a{actor}e{event}": [
                    exact_constant(sample, actor, event)
                    for sample in samples
                ]
                for actor, event in itertools.product((0, 1), (0, 1))
            }
            conservative = (
                [
                    conservative_exact(sample, graphs[index])
                    for sample, index in zip(samples, test_indices)
                ]
                if task == "global"
                else None
            )
            task_payload[family] = {
                "n_unique": len(test_indices),
                "n_test_per_run": (
                    10
                    if family == "S5"
                    else 20
                    if family == "S9"
                    else 3
                ),
                "all_negative": float(
                    np.mean(constants["a0e0"])
                ),
                "all_positive": float(
                    np.mean(constants["a1e1"])
                ),
                "best_constant": float(
                    max(np.mean(values) for values in constants.values())
                ),
                "best_constant_name": max(
                    constants,
                    key=lambda name: float(np.mean(constants[name])),
                ),
                "conservative": (
                    float(np.mean(conservative))
                    if conservative is not None
                    else None
                ),
                "constants": {
                    name: float(np.mean(values))
                    for name, values in constants.items()
                },
            }
        payload["tasks"][task] = task_payload

    out_path = ROOT / "results" / "metrics" / "e1_baselines.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"baselines salvos em {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
