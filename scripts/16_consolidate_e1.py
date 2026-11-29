"""Consolida o E1: media, desvio, IC 95% e S9 separado do agregado.

Le apenas `results/metrics/e1_runs.json`; nenhum numero e digitado a mao.
O agregado exclui o S9, que e o contraexemplo WL e e reportado por lado.
"""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FAMILIES = ("S1", "S2", "S4", "S5", "S9")
T_CRIT = {
    1: 12.706,
    2: 4.303,
    3: 3.182,
    4: 2.776,
    5: 2.571,
    6: 2.447,
    7: 2.365,
    8: 2.306,
    9: 2.262,
    10: 2.228,
    11: 2.201,
    12: 2.179,
    13: 2.160,
    14: 2.145,
    15: 2.131,
    16: 2.120,
    17: 2.110,
    18: 2.101,
    19: 2.093,
    20: 2.086,
    25: 2.060,
    30: 2.042,
}


def mean_std_ci(values) -> dict:
    values = [float(v) for v in values if v is not None]
    n = len(values)
    if n == 0:
        return {"mean": None, "std": None, "ci95": [None, None], "n": 0}
    mean = statistics.mean(values)
    std = statistics.stdev(values) if n > 1 else 0.0
    t = T_CRIT.get(n - 1, 1.96)
    half = t * std / math.sqrt(n) if n > 1 else 0.0
    return {
        "mean": mean,
        "std": std,
        "ci95": [mean - half, mean + half],
        "n": n,
    }


def _stat(runs: list[dict], getter) -> dict:
    return mean_std_ci([getter(run) for run in runs])


def _block_stats(runs: list[dict], key: str, name: str) -> dict:
    return {
        "exact": _stat(
            runs, lambda run, k=key, n=name: run["test"][k][n]["exact"]
        ),
        "actor_f1": _stat(
            runs, lambda run, k=key, n=name: run["test"][k][n]["actor_f1"]
        ),
        "event_f1": _stat(
            runs, lambda run, k=key, n=name: run["test"][k][n]["event_f1"]
        ),
    }


def consolidate_task(runs: list[dict], task: str) -> dict:
    task_runs = [run for run in runs if run["task"] == task]
    if not task_runs:
        raise ValueError(f"sem runs para a tarefa {task}")

    aggregate_excluding_s9 = {
        "exact": _stat(
            task_runs, lambda run: run["test"]["excluding_s9"]["exact"]
        ),
        "actor_f1": _stat(
            task_runs, lambda run: run["test"]["excluding_s9"]["actor_f1"]
        ),
        "event_f1": _stat(
            task_runs, lambda run: run["test"]["excluding_s9"]["event_f1"]
        ),
    }
    s9 = {
        "exact": _stat(
            task_runs, lambda run: run["test"]["by_family"]["S9"]["exact"]
        ),
        "actor_f1": _stat(
            task_runs, lambda run: run["test"]["by_family"]["S9"]["actor_f1"]
        ),
        "event_f1": _stat(
            task_runs, lambda run: run["test"]["by_family"]["S9"]["event_f1"]
        ),
    }
    s9_by_side = {
        side: _block_stats(task_runs, "s9_by_side", side)
        for side in ("triangles", "cycle")
    }
    s5_by_block = {
        block: _block_stats(task_runs, "s5_by_block", block)
        for block in ("order", "delta")
    }
    by_family = {
        family: {
            "exact": _stat(
                task_runs,
                lambda run, f=family: run["test"]["by_family"][f]["exact"],
            ),
            "actor_f1": _stat(
                task_runs,
                lambda run, f=family: run["test"]["by_family"][f][
                    "actor_f1"
                ],
            ),
            "event_f1": _stat(
                task_runs,
                lambda run, f=family: run["test"]["by_family"][f][
                    "event_f1"
                ],
            ),
        }
        for family in FAMILIES
    }

    by_fold = {}
    for fold_name in ("A", "B"):
        fold_runs = [run for run in task_runs if run["fold"] == fold_name]
        if not fold_runs:
            continue
        by_fold[fold_name] = {
            "aggregate_excluding_s9": {
                "exact": _stat(
                    fold_runs,
                    lambda run: run["test"]["excluding_s9"]["exact"],
                ),
                "actor_f1": _stat(
                    fold_runs,
                    lambda run: run["test"]["excluding_s9"]["actor_f1"],
                ),
                "event_f1": _stat(
                    fold_runs,
                    lambda run: run["test"]["excluding_s9"]["event_f1"],
                ),
            },
            "s9": {
                "exact": _stat(
                    fold_runs,
                    lambda run: run["test"]["by_family"]["S9"]["exact"],
                ),
                "actor_f1": _stat(
                    fold_runs,
                    lambda run: run["test"]["by_family"]["S9"]["actor_f1"],
                ),
                "event_f1": _stat(
                    fold_runs,
                    lambda run: run["test"]["by_family"]["S9"]["event_f1"],
                ),
            },
            "s5": {
                "exact": _stat(
                    fold_runs,
                    lambda run: run["test"]["by_family"]["S5"]["exact"],
                ),
                "actor_f1": _stat(
                    fold_runs,
                    lambda run: run["test"]["by_family"]["S5"]["actor_f1"],
                ),
                "event_f1": _stat(
                    fold_runs,
                    lambda run: run["test"]["by_family"]["S5"]["event_f1"],
                ),
            },
        }

    return {
        "experiment": f"E1-{task}",
        "task": task,
        "num_runs": len(task_runs),
        "aggregate_excluding_s9": aggregate_excluding_s9,
        "s9": s9,
        "s9_by_side": s9_by_side,
        "s5_by_block": s5_by_block,
        "by_family": by_family,
        "by_fold": by_fold,
    }


def fmt(stat: dict) -> str:
    if stat["mean"] is None:
        return "n/a"
    lo, hi = stat["ci95"]
    return (
        f"{100 * stat['mean']:.1f}% "
        f"(IC95% {100 * lo:.1f}–{100 * hi:.1f}; n={stat['n']})"
    )


def build_summary(pair: dict, global_: dict) -> str:
    return (
        "E1-pair: acuracia exata no agregado sem S9 = "
        f"{fmt(pair['aggregate_excluding_s9']['exact'])}. "
        "E1-global: acuracia exata no agregado sem S9 = "
        f"{fmt(global_['aggregate_excluding_s9']['exact'])}. "
        "S9 (fora do agregado), tarefa global: triangulos = "
        f"{fmt(global_['s9_by_side']['triangles']['exact'])}; ciclo = "
        f"{fmt(global_['s9_by_side']['cycle']['exact'])}. "
        "O S9 e o contraexemplo WL: o resultado e do MLP sobre features "
        "causais, nao de uma TGN treinada."
    )


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def main() -> int:
    runs_path = ROOT / "results" / "metrics" / "e1_runs.json"
    payload = json.loads(runs_path.read_text(encoding="utf-8"))
    runs = payload["runs"]

    pair = consolidate_task(runs, "pair")
    global_ = consolidate_task(runs, "global")
    config = {
        key: payload[key]
        for key in (
            "families",
            "num_graphs",
            "seeds_per_family",
            "s9_seeds",
            "model_seeds",
            "tasks",
            "split_seed",
            "epochs",
            "patience",
            "eval_every",
            "hidden",
            "lr",
            "folds",
        )
        if key in payload
    }
    pair["config"] = config
    global_["config"] = config

    report = {
        "title": "E1 consolidado: expressividade e aprendizado",
        "description": (
            "E1-pair e E1-global com 120 grafos, hold-out 2-fold de S5/S9, "
            "5 seeds de modelo, media/desvio/IC 95% e S9 fora do agregado."
        ),
        "config": config,
        "tasks": {"pair": pair, "global": global_},
        "summary": build_summary(pair, global_),
    }

    metrics_dir = ROOT / "results" / "metrics"
    write_json(metrics_dir / "e1_pair_evaluation.json", pair)
    write_json(metrics_dir / "e1_global_evaluation.json", global_)
    write_json(metrics_dir / "e1_consolidated_report.json", report)

    print(report["summary"])
    print(f"relatorios salvos em {metrics_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
