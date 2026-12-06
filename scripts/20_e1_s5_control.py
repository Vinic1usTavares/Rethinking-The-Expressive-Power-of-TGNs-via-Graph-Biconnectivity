"""Controle in-distribution de S5: ambos os blocos no treino e no teste.

O E1 usa um hold-out por mecanismo: treina em `order` e testa em `delta`
(e vice-versa). Isso mistura transferencia de mecanismo, mudanca de Delta e
falta de capacidade. Este script mantem os dois blocos no treino e no teste,
com um split 14/2/4 estratificado por bloco, e mede a mesma tarefa.

Saida: `results/metrics/e1_s5_control.json`.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np

from dl.data import build_sample, pad_batch
from dl.metrics import binary_f1, exact_graph_correct
from dl.train import predict, train_model
from tgbiconn import synthetic

ROOT = Path(__file__).resolve().parents[1]
MODEL_SEEDS = (0, 1, 2, 3, 4)
SPLIT_SEED = 42
EPOCHS = 2000
PATIENCE = 250
EVAL_EVERY = 25
HIDDEN = 64
LR = 1e-2


def split_by_block(graphs: list) -> tuple[list[int], list[int], list[int]]:
    rng = random.Random(SPLIT_SEED)
    train: list[int] = []
    val: list[int] = []
    test: list[int] = []
    for block in ("order", "delta"):
        indices = [
            index
            for index, graph in enumerate(graphs)
            if graph.params.get("block") == block
        ]
        rng.shuffle(indices)
        train.extend(indices[:7])
        val.extend(indices[7:8])
        test.extend(indices[8:10])
    return sorted(train), sorted(val), sorted(test)


def summarize(records: list[dict]) -> dict:
    if not records:
        return {"n": 0, "exact": None, "actor_f1": None, "event_f1": None}
    return {
        "n": len(records),
        "exact": float(np.mean([record["exact"] for record in records])),
        "actor_f1": float(np.mean([record["actor_f1"] for record in records])),
        "event_f1": float(np.mean([record["event_f1"] for record in records])),
    }


def main() -> int:
    graphs = [
        synthetic.generate("S5", seed, profile="e1") for seed in range(20)
    ]
    train_idx, val_idx, test_idx = split_by_block(graphs)
    samples = {
        task: [build_sample(graph, task=task) for graph in graphs]
        for task in ("pair", "global")
    }

    payload = {
        "experiment": "E1-S5-control",
        "description": (
            "S5 com ambos os blocos no treino e no teste, split 14/2/4 "
            "estratificado por bloco; 5 seeds de modelo."
        ),
        "split": {
            "train": train_idx,
            "val": val_idx,
            "test": test_idx,
            "test_blocks": [graphs[i].params["block"] for i in test_idx],
        },
        "model_seeds": list(MODEL_SEEDS),
        "tasks": {},
    }

    for task in ("pair", "global"):
        task_samples = samples[task]
        train_samples = [task_samples[i] for i in train_idx]
        val_samples = [task_samples[i] for i in val_idx]
        test_samples = [task_samples[i] for i in test_idx]
        test_batch = pad_batch(test_samples)
        runs = []
        for seed in MODEL_SEEDS:
            model, state = train_model(
                train_samples,
                val_samples,
                epochs=EPOCHS,
                lr=LR,
                hidden=HIDDEN,
                seed=seed,
                patience=PATIENCE,
                eval_every=EVAL_EVERY,
            )
            actor_pred, event_pred = predict(model, test_batch)
            correct = exact_graph_correct(
                actor_pred,
                event_pred,
                test_batch.actor_y,
                test_batch.event_y,
                test_batch.actor_mask,
                test_batch.event_mask,
            )
            per_graph = []
            for position, index in enumerate(test_idx):
                graph = graphs[index]
                per_graph.append(
                    {
                        "index": index,
                        "block": graph.params["block"],
                        "exact": bool(correct[position]),
                        "actor_f1": float(
                            binary_f1(
                                actor_pred[position],
                                test_batch.actor_y[position],
                                test_batch.actor_mask[position],
                            )
                        ),
                        "event_f1": float(
                            binary_f1(
                                event_pred[position],
                                test_batch.event_y[position],
                                test_batch.event_mask[position],
                            )
                        ),
                    }
                )
            runs.append(
                {
                    "model_seed": seed,
                    "best_epoch": state.best_epoch,
                    "epochs_run": state.epochs,
                    **summarize(per_graph),
                    "per_graph": per_graph,
                }
            )
        payload["tasks"][task] = {
            "aggregate": summarize(
                [
                    {
                        "exact": run["exact"],
                        "actor_f1": run["actor_f1"],
                        "event_f1": run["event_f1"],
                    }
                    for run in runs
                ]
            ),
            "runs": runs,
        }

    out_path = ROOT / "results" / "metrics" / "e1_s5_control.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"controle S5 salvo em {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
