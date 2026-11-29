"""Overfit de 10 grafos: sanidade do pipeline antes de qualquer baseline serio."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from dl.data import build_sample, pad_batch
from dl.metrics import binary_f1, exact_graph_correct
from dl.train import predict, train_overfit
from tgbiconn import synthetic

SPECS = [
    ("S1", 0),
    ("S1", 1),
    ("S2", 0),
    ("S2", 1),
    ("S4", 0),
    ("S4", 1),
    ("S5", 0),
    ("S5", 1),
    ("S5", 2),
    ("S5", 3),
]


def main() -> int:
    graphs = [synthetic.generate(family, seed) for family, seed in SPECS]
    samples = [build_sample(graph) for graph in graphs]
    batch = pad_batch(samples)

    model, state = train_overfit(samples)
    actor_pred, event_pred = predict(model, batch)
    correct = exact_graph_correct(
        actor_pred,
        event_pred,
        batch.actor_y,
        batch.event_y,
        batch.actor_mask,
        batch.event_mask,
    )
    exact = sum(correct) / len(correct)
    f1_actor = binary_f1(actor_pred, batch.actor_y, batch.actor_mask)
    f1_event = binary_f1(event_pred, batch.event_y, batch.event_mask)

    print(f"grafos {len(samples)}  epocas {state.epochs}")
    print(f"loss final {state.loss[-1]:.4f}")
    print(f"exato {exact:.3f}  f1 ator {f1_actor:.3f}  f1 evento {f1_event:.3f}")
    for graph, ok in zip(graphs, correct):
        if not ok:
            print(f"  errou {graph.family} seed={graph.seed}")

    out = {
        "config": {
            "specs": SPECS,
            "epochs_run": state.epochs,
            "seed": 0,
            "hidden": 96,
            "lr": 1e-2,
        },
        "loss": state.loss,
        "exact_curve": state.exact,
        "final": {
            "exact": exact,
            "f1_actor": f1_actor,
            "f1_event": f1_event,
            "correct": {
                f"{graph.family}:{graph.seed}": bool(ok)
                for graph, ok in zip(graphs, correct)
            },
        },
    }
    path = Path("results/metrics/dl_overfit.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2), encoding="utf-8", newline="\n")

    if exact < 1.0:
        print("overfit nao chegou a 100%", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
