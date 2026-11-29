"""Experimento E6: robustez dos rotulos sob variacao de delta.

O mesmo stream e reavaliado para varios valores de espera maxima. Os rotulos de
cada delta vem do oraculo (`synthetic.relabel`), o split treino/teste e fixo e o
teste nunca entra no treino. A saida traz media e desvio entre seeds de modelo.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from dl.data import build_sample, check_no_overlap, pad_batch, split_graphs
from dl.metrics import binary_f1, exact_graph_correct
from dl.train import predict, train_overfit
from tgbiconn import synthetic

ROOT = Path(__file__).resolve().parents[1]
FAMILIES = ("S1", "S2", "S4", "S5")
SEEDS_PER_FAMILY = 10
DELTAS = (0.0, 1.0, 2.0, 5.0, math.inf)
MODEL_SEEDS = (0, 1, 2)
SPLIT_SEED = 42
EPOCHS = 2500
HIDDEN = 64


def delta_key(delta: float) -> str:
    if math.isinf(delta):
        return "inf"
    if float(delta).is_integer():
        return str(int(delta))
    return str(delta)


def mean_std(values: list[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    arr = np.asarray(values, dtype=np.float64)
    std = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    return float(arr.mean()), std


def evaluate_delta(
    graphs: list,
    fit_idx: list[int],
    test_idx: list[int],
    delta: float,
    inf_labels: list[dict],
) -> dict:
    relabeled = [synthetic.relabel(graph, delta) for graph in graphs]
    fit = [build_sample(relabeled[i], task="pair") for i in fit_idx]
    test = [build_sample(relabeled[i], task="pair") for i in test_idx]
    batch = pad_batch(test)

    differing = sum(
        1
        for graph, base in zip(relabeled, inf_labels)
        if graph.labels != base
    )
    with_actor = sum(1 for graph in relabeled if graph.labels["actors"])
    with_event = sum(1 for graph in relabeled if graph.labels["events"])

    # A acuracia exata e trivial quando o grafo nao tem nenhum corte positivo:
    # prever tudo zero acerta. Reportamos tambem o subconjunto com cortes.
    nonempty = [
        i
        for i, sample in enumerate(test)
        if sample.actor_y.sum() > 0 or sample.event_y.sum() > 0
    ]
    actor_nonempty = [
        i for i, sample in enumerate(test) if sample.actor_y.sum() > 0
    ]
    event_nonempty = [
        i for i, sample in enumerate(test) if sample.event_y.sum() > 0
    ]

    runs = []
    for seed in MODEL_SEEDS:
        model, state = train_overfit(
            fit, epochs=EPOCHS, hidden=HIDDEN, seed=seed
        )
        actor_pred, event_pred = predict(model, batch)
        correct = exact_graph_correct(
            actor_pred,
            event_pred,
            batch.actor_y,
            batch.event_y,
            batch.actor_mask,
            batch.event_mask,
        )
        actor_f1 = [
            binary_f1(actor_pred[i], batch.actor_y[i], batch.actor_mask[i])
            for i in range(len(test))
        ]
        event_f1 = [
            binary_f1(event_pred[i], batch.event_y[i], batch.event_mask[i])
            for i in range(len(test))
        ]
        runs.append(
            {
                "model_seed": seed,
                "exact_accuracy": float(np.mean(correct)),
                "exact_accuracy_nonempty": (
                    float(np.mean([correct[i] for i in nonempty]))
                    if nonempty
                    else None
                ),
                "actor_f1": float(np.mean(actor_f1)),
                "actor_f1_nonempty": (
                    float(np.mean([actor_f1[i] for i in actor_nonempty]))
                    if actor_nonempty
                    else None
                ),
                "event_f1": float(np.mean(event_f1)),
                "event_f1_nonempty": (
                    float(np.mean([event_f1[i] for i in event_nonempty]))
                    if event_nonempty
                    else None
                ),
                "epochs": state.epochs,
                "final_loss": float(state.loss[-1]) if state.loss else 0.0,
            }
        )

    exact_mean, exact_std = mean_std([r["exact_accuracy"] for r in runs])
    nonempty_mean, nonempty_std = mean_std(
        [
            r["exact_accuracy_nonempty"]
            for r in runs
            if r["exact_accuracy_nonempty"] is not None
        ]
    )
    actor_mean, actor_std = mean_std([r["actor_f1"] for r in runs])
    actor_nonempty_mean, actor_nonempty_std = mean_std(
        [
            r["actor_f1_nonempty"]
            for r in runs
            if r["actor_f1_nonempty"] is not None
        ]
    )
    event_mean, event_std = mean_std([r["event_f1"] for r in runs])
    event_nonempty_mean, event_nonempty_std = mean_std(
        [
            r["event_f1_nonempty"]
            for r in runs
            if r["event_f1_nonempty"] is not None
        ]
    )
    epochs_mean, _ = mean_std([float(r["epochs"]) for r in runs])

    return {
        "delta": delta if math.isfinite(delta) else "inf",
        "graphs_with_actor_cuts": with_actor,
        "graphs_with_event_cuts": with_event,
        "graphs_differing_from_inf": differing,
        "test_actor_positives": int(sum(s.actor_y.sum() for s in test)),
        "test_event_positives": int(sum(s.event_y.sum() for s in test)),
        "test_graphs_with_cuts": len(nonempty),
        "exact_accuracy_mean": exact_mean,
        "exact_accuracy_std": exact_std,
        "exact_accuracy_nonempty_mean": nonempty_mean,
        "exact_accuracy_nonempty_std": nonempty_std,
        "actor_f1_mean": actor_mean,
        "actor_f1_std": actor_std,
        "actor_f1_nonempty_mean": actor_nonempty_mean,
        "actor_f1_nonempty_std": actor_nonempty_std,
        "event_f1_mean": event_mean,
        "event_f1_std": event_std,
        "event_f1_nonempty_mean": event_nonempty_mean,
        "event_f1_nonempty_std": event_nonempty_std,
        "epochs_mean": epochs_mean,
        "runs": runs,
    }


def main() -> int:
    graphs = [
        synthetic.generate(family, seed)
        for family in FAMILIES
        for seed in range(SEEDS_PER_FAMILY)
    ]
    train_idx, val_idx, test_idx = split_graphs(graphs, seed=SPLIT_SEED)
    check_no_overlap((train_idx, val_idx, test_idx))
    fit_idx = sorted(train_idx + val_idx)
    inf_labels = [synthetic.relabel(graph, math.inf).labels for graph in graphs]

    print(
        f"grafos: {len(graphs)}  treino: {len(fit_idx)} "
        f"(train {len(train_idx)} + val {len(val_idx)})  teste: {len(test_idx)}"
    )

    results = {}
    for delta in DELTAS:
        key = delta_key(delta)
        results[key] = evaluate_delta(
            graphs, fit_idx, test_idx, delta, inf_labels
        )
        item = results[key]
        nonempty = item["exact_accuracy_nonempty_mean"]
        nonempty_text = "n/a" if nonempty is None else f"{nonempty:.3f}"
        actor_f1 = item["actor_f1_nonempty_mean"]
        event_f1 = item["event_f1_nonempty_mean"]
        actor_text = "n/a" if actor_f1 is None else f"{actor_f1:.3f}"
        event_text = "n/a" if event_f1 is None else f"{event_f1:.3f}"
        print(
            f"delta={key:>4}  exato={item['exact_accuracy_mean']:.3f}"
            f"+/-{item['exact_accuracy_std']:.3f}"
            f"  exato_com_cortes={nonempty_text}"
            f"  F1_ator={actor_text}"
            f"  F1_evento={event_text}"
            f"  rotulos!=inf: {item['graphs_differing_from_inf']}"
        )

    payload = {
        "experiment": "E6",
        "description": (
            "Robustez dos rotulos de biconectividade sob variacao de delta, "
            "com o mesmo stream e split treino/teste disjunto."
        ),
        "families": list(FAMILIES),
        "seeds_per_family": SEEDS_PER_FAMILY,
        "num_graphs": len(graphs),
        "deltas": [delta_key(delta) for delta in DELTAS],
        "model_seeds": list(MODEL_SEEDS),
        "split_seed": SPLIT_SEED,
        "split": {
            "train": len(train_idx),
            "val": len(val_idx),
            "fit": len(fit_idx),
            "test": len(test_idx),
        },
        "results": results,
    }

    out_path = ROOT / "results" / "metrics" / "e6_delta_robustness.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"resultados salvos em {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
