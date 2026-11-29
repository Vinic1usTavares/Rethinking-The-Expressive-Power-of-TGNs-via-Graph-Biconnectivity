"""Pipeline completo de treino, validacao e teste para E1-pair e E1-global."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from dl.data import build_sample, pad_batch, split_graphs
from dl.metrics import binary_f1, exact_graph_correct
from dl.train import predict, train_overfit
from tgbiconn import synthetic


def run_experiment(task: str = "pair", epochs: int = 2500) -> dict:
    # Gerar conjunto de grafos sinteticos de varias familias
    specs = []
    for seed in range(5):
        specs.append(("S1", seed))
        specs.append(("S2", seed))
        specs.append(("S4", seed))
        specs.append(("S5", seed))
        specs.append(("S9", seed))

    graphs = [synthetic.generate(family, seed) for family, seed in specs]
    samples = [build_sample(g, task=task) for g in graphs]

    train_idx, val_idx, test_idx = split_graphs(graphs, seed=42)
    train_samples = [samples[i] for i in train_idx]
    val_samples = [samples[i] for i in val_idx]
    test_samples = [samples[i] for i in test_idx]

    print(f"--- Experimento E1-{task} ---")
    print(f"Grafos: total={len(graphs)}, treino={len(train_samples)}, val={len(val_samples)}, teste={len(test_samples)}")

    model, state = train_overfit(train_samples, epochs=epochs, hidden=64)

    test_batch = pad_batch(test_samples)
    actor_pred, event_pred = predict(model, test_batch)
    correct = exact_graph_correct(
        actor_pred,
        event_pred,
        test_batch.actor_y,
        test_batch.event_y,
        test_batch.actor_mask,
        test_batch.event_mask,
    )
    exact = sum(correct) / len(correct) if len(correct) else 0.0
    f1_actor = binary_f1(actor_pred, test_batch.actor_y, test_batch.actor_mask)
    f1_event = binary_f1(event_pred, test_batch.event_y, test_batch.event_mask)

    print(f"Teste exato: {exact:.3f} | F1 Ator: {f1_actor:.3f} | F1 Evento: {f1_event:.3f}")

    metrics = {
        "task": f"E1-{task}",
        "train_size": len(train_samples),
        "test_size": len(test_samples),
        "exact_accuracy": float(exact),
        "f1_actor": float(f1_actor),
        "f1_event": float(f1_event),
        "epochs": state.epochs,
    }
    out_path = Path(f"results/metrics/e1_{task}_evaluation.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")
    return metrics


def main() -> int:
    run_experiment(task="pair")
    run_experiment(task="global")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
