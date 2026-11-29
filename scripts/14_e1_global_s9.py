"""Treino e avaliacao E1-global comparando S9 (dois triangulos vs ciclo de 6)."""

from __future__ import annotations

import json
from pathlib import Path

from dl.data import build_sample, pad_batch
from dl.metrics import binary_f1, exact_graph_correct
from dl.train import predict, train_overfit
from tgbiconn import synthetic


def main() -> int:
    # Metade triangulos (seed par), metade ciclo (seed impar)
    specs = [("S9", seed) for seed in range(20)]
    graphs = [synthetic.generate(family, seed) for family, seed in specs]
    
    triangles_samples = [build_sample(g, task="global") for g in graphs if g.params["side"] == "triangles"]
    cycle_samples = [build_sample(g, task="global") for g in graphs if g.params["side"] == "cycle"]
    
    print(f"Total S9 graphs: {len(graphs)} (triangulos: {len(triangles_samples)}, ciclo: {len(cycle_samples)})")
    
    samples = triangles_samples + cycle_samples
    batch = pad_batch(samples)

    model, state = train_overfit(samples, epochs=3000, hidden=64)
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

    print(f"E1-global S9: epocas {state.epochs}")
    print(f"loss final {state.loss[-1]:.4f}")
    print(f"exato {exact:.3f}  f1 ator {f1_actor:.3f}  f1 evento {f1_event:.3f}")

    results = {
        "task": "E1-global",
        "family": "S9",
        "num_graphs": len(samples),
        "exact_accuracy": float(exact),
        "f1_actor": float(f1_actor),
        "f1_event": float(f1_event),
        "final_loss": float(state.loss[-1]),
    }
    out_path = Path("results/metrics/e1_global_s9.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")
    print(f"salvo em {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
