"""Teste de overfit e expressividade com a familia S9 (Figura S4) para E1-global.

Usa as 40 variantes do E1 (20 triangulos e 20 ciclos) e tres seeds de modelo.
O objetivo e mostrar que nem o ajuste no proprio conjunto de treino chega perto
de 100%: a loss estaciona e a acuracia exata fica presa em zero ou perto disso.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from dl.data import build_sample, pad_batch
from dl.metrics import binary_f1, exact_graph_correct
from dl.train import predict, train_overfit
from tgbiconn import synthetic

MODEL_SEEDS = (0, 1, 2)
EPOCHS = 3000
HIDDEN = 64


def main() -> int:
    graphs = [
        synthetic.generate("S9", seed, profile="e1") for seed in range(40)
    ]
    samples = [build_sample(graph, task="global") for graph in graphs]
    batch = pad_batch(samples)

    runs = []
    for seed in MODEL_SEEDS:
        model, state = train_overfit(
            samples, epochs=EPOCHS, hidden=HIDDEN, seed=seed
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
        exact = float(np.mean(correct))
        f1_actor = float(binary_f1(actor_pred, batch.actor_y, batch.actor_mask))
        f1_event = float(binary_f1(event_pred, batch.event_y, batch.event_mask))
        runs.append(
            {
                "model_seed": seed,
                "epochs_run": state.epochs,
                "exact_accuracy": exact,
                "f1_actor": f1_actor,
                "f1_event": f1_event,
                "final_loss": float(state.loss[-1]),
            }
        )
        print(
            f"seed {seed}: epocas {state.epochs}  loss {state.loss[-1]:.4f}  "
            f"exato {exact:.3f}  f1 ator {f1_actor:.3f}  "
            f"f1 evento {f1_event:.3f}"
        )

    results = {
        "family": "S9",
        "task": "global",
        "num_graphs": len(samples),
        "model_seeds": list(MODEL_SEEDS),
        "exact_accuracy_mean": float(
            np.mean([run["exact_accuracy"] for run in runs])
        ),
        "exact_accuracy_max": float(
            max(run["exact_accuracy"] for run in runs)
        ),
        "exact_accuracy_std": float(
            np.std([run["exact_accuracy"] for run in runs], ddof=1)
        ),
        "f1_actor_mean": float(np.mean([run["f1_actor"] for run in runs])),
        "f1_event_mean": float(np.mean([run["f1_event"] for run in runs])),
        "final_loss_mean": float(
            np.mean([run["final_loss"] for run in runs])
        ),
        "runs": runs,
    }
    out_path = Path("results/metrics/dl_overfit_s9_global.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"salvo em {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
