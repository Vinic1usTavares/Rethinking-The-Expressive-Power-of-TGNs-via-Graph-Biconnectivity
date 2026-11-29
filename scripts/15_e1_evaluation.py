"""Pipeline E1: 120 grafos, hold-out 2-fold de S5/S9, 5 seeds e duas tarefas.

O teste de cada fold contém o mecanismo de S5 e o lado de S9 que nunca aparecem
no treino. S1/S2/S4 usam o mesmo split 14/3/3 nos dois folds e a validação
dessas famílias controla o early stopping. O S9 é gravado separadamente.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from dl.data import E1Fold, build_sample, e1_folds, pad_batch
from dl.metrics import binary_f1, exact_graph_correct
from dl.train import predict, train_model
from tgbiconn import synthetic

ROOT = Path(__file__).resolve().parents[1]
BASE_FAMILIES = ("S1", "S2", "S4")
FAMILIES = ("S1", "S2", "S4", "S5", "S9")
SEEDS_PER_FAMILY = 20
S9_SEEDS = 40
TASKS = ("pair", "global")
MODEL_SEEDS = (0, 1, 2, 3, 4)
SPLIT_SEED = 42
EPOCHS = 2000
PATIENCE = 250
EVAL_EVERY = 25
HIDDEN = 64
LR = 1e-2


def build_e1_graphs() -> list:
    graphs = []
    for family in BASE_FAMILIES + ("S5",):
        for seed in range(SEEDS_PER_FAMILY):
            graphs.append(synthetic.generate(family, seed, profile="e1"))
    for seed in range(S9_SEEDS):
        graphs.append(synthetic.generate("S9", seed, profile="e1"))
    return graphs


def graph_meta(graph) -> dict:
    meta = {"family": graph.family, "seed": graph.seed}
    if graph.family == "S5":
        meta["block"] = graph.params["block"]
    if graph.family == "S9":
        meta["side"] = graph.params["side"]
    return meta


def summarize(records: list[dict]) -> dict:
    if not records:
        return {"n": 0, "exact": None, "actor_f1": None, "event_f1": None}
    return {
        "n": len(records),
        "exact": float(np.mean([r["exact"] for r in records])),
        "actor_f1": float(np.mean([r["actor_f1"] for r in records])),
        "event_f1": float(np.mean([r["event_f1"] for r in records])),
    }


def evaluate_run(
    graphs: list,
    samples: dict[str, list],
    fold: E1Fold,
    task: str,
    model_seed: int,
) -> dict:
    train_samples = [samples[task][i] for i in fold.train]
    val_samples = [samples[task][i] for i in fold.val]
    test_samples = [samples[task][i] for i in fold.test]

    model, state = train_model(
        train_samples,
        val_samples,
        epochs=EPOCHS,
        lr=LR,
        hidden=HIDDEN,
        seed=model_seed,
        patience=PATIENCE,
        eval_every=EVAL_EVERY,
    )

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

    per_graph = []
    for pos, index in enumerate(fold.test):
        graph = graphs[index]
        per_graph.append(
            {
                "index": index,
                **graph_meta(graph),
                "exact": bool(correct[pos]),
                "actor_f1": float(
                    binary_f1(
                        actor_pred[pos],
                        test_batch.actor_y[pos],
                        test_batch.actor_mask[pos],
                    )
                ),
                "event_f1": float(
                    binary_f1(
                        event_pred[pos],
                        test_batch.event_y[pos],
                        test_batch.event_mask[pos],
                    )
                ),
            }
        )

    non_s9 = [r for r in per_graph if r["family"] != "S9"]
    s9 = [r for r in per_graph if r["family"] == "S9"]
    by_family = {
        family: summarize([r for r in per_graph if r["family"] == family])
        for family in FAMILIES
    }
    s9_by_side = {
        side: summarize([r for r in s9 if r["side"] == side])
        for side in ("triangles", "cycle")
    }
    s5_by_block = {
        block: summarize(
            [
                r
                for r in per_graph
                if r["family"] == "S5" and r["block"] == block
            ]
        )
        for block in ("order", "delta")
    }

    return {
        "fold": fold.name,
        "task": task,
        "model_seed": model_seed,
        "s5_train": fold.s5_train,
        "s5_test": fold.s5_test,
        "s9_train": fold.s9_train,
        "s9_test": fold.s9_test,
        "train_size": len(train_samples),
        "val_size": len(val_samples),
        "test_size": len(test_samples),
        "best_epoch": state.best_epoch,
        "epochs_run": state.epochs,
        "best_val_exact": state.best_val_exact,
        "best_val_loss": state.best_val_loss,
        "history": {
            "epoch": state.eval_epochs,
            "train_loss": state.train_loss,
            "train_exact": state.train_exact,
            "val_loss": state.val_loss,
            "val_exact": state.val_exact,
        },
        "test": {
            "overall": summarize(per_graph),
            "excluding_s9": summarize(non_s9),
            "by_family": by_family,
            "s5_by_block": s5_by_block,
            "s9_by_side": s9_by_side,
            "per_graph": per_graph,
        },
    }


def main() -> int:
    graphs = build_e1_graphs()
    folds = e1_folds(graphs, seed=SPLIT_SEED)
    samples = {
        task: [build_sample(graph, task=task) for graph in graphs]
        for task in TASKS
    }

    print(f"grafos: {len(graphs)}", flush=True)
    for fold in folds:
        print(
            f"fold {fold.name}: treino={len(fold.train)} "
            f"val={len(fold.val)} teste={len(fold.test)}  "
            f"S5 {fold.s5_train}->{fold.s5_test}  "
            f"S9 {fold.s9_train}->{fold.s9_test}",
            flush=True,
        )

    runs = []
    for fold in folds:
        for task in TASKS:
            for seed in MODEL_SEEDS:
                run = evaluate_run(graphs, samples, fold, task, seed)
                runs.append(run)
                non_s9 = run["test"]["excluding_s9"]["exact"]
                s9 = run["test"]["by_family"]["S9"]["exact"]
                s9_text = "n/a" if s9 is None else f"{s9:.3f}"
                print(
                    f"fold {fold.name} {task:>6} seed {seed}: "
                    f"exato_sem_s9={non_s9:.3f} exato_s9={s9_text} "
                    f"best_epoch={run['best_epoch']}",
                    flush=True,
                )

    payload = {
        "experiment": "E1",
        "description": (
            "E1-pair e E1-global com 120 grafos, hold-out 2-fold de S5/S9, "
            "5 seeds de modelo e early stopping em validacao."
        ),
        "families": list(FAMILIES),
        "num_graphs": len(graphs),
        "seeds_per_family": SEEDS_PER_FAMILY,
        "s9_seeds": S9_SEEDS,
        "model_seeds": list(MODEL_SEEDS),
        "tasks": list(TASKS),
        "split_seed": SPLIT_SEED,
        "epochs": EPOCHS,
        "patience": PATIENCE,
        "eval_every": EVAL_EVERY,
        "hidden": HIDDEN,
        "lr": LR,
        "folds": [
            {
                "name": fold.name,
                "train": fold.train,
                "val": fold.val,
                "test": fold.test,
                "s5_train": fold.s5_train,
                "s5_test": fold.s5_test,
                "s9_train": fold.s9_train,
                "s9_test": fold.s9_test,
            }
            for fold in folds
        ],
        "runs": runs,
    }

    out_path = ROOT / "results" / "metrics" / "e1_runs.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"resultados salvos em {out_path}", flush=True)

    # Um único comando reproduz o E1 completo: treina e consolida.
    import subprocess
    import sys

    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "16_consolidate_e1.py")],
        check=True,
        cwd=ROOT,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
