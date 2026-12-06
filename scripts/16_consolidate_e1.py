"""Consolida o E1: media, desvio, IC 95% e S9 separado do agregado.

Le apenas `results/metrics/e1_runs.json`; nenhum numero e digitado a mao.
O agregado exclui o S9, que e o contraexemplo WL e e reportado por lado.
"""

from __future__ import annotations

import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FAMILIES = ("S1", "S2", "S4", "S5", "S9")
BASE_FAMILIES = ("S1", "S2", "S4", "S5")
BOOTSTRAP_REPS = 20_000
BOOTSTRAP_SEED = 20261203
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


def _per_graph_means(
    task_runs: list[dict], family: str, metric: str
) -> dict[int, float]:
    """Media de uma metrica por grafo unico, agregando dobras e seeds."""
    values: dict[int, list[float]] = defaultdict(list)
    for run in task_runs:
        for record in run["test"]["per_graph"]:
            if record["family"] == family:
                values[record["index"]].append(float(record[metric]))
    return {
        index: statistics.mean(items) for index, items in values.items()
    }


def _bootstrap_ci(values, rng: np.random.Generator) -> list[float]:
    array = np.asarray(list(values), dtype=float)
    if array.size == 0:
        return [None, None]
    draws = rng.integers(
        0, array.size, size=(BOOTSTRAP_REPS, array.size)
    )
    means = array[draws].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return [float(low), float(high)]


def _family_stat(
    task_runs: list[dict],
    family: str,
    metric: str,
    rng: np.random.Generator,
) -> dict:
    stat = _stat(
        task_runs,
        lambda run, f=family, m=metric: run["test"]["by_family"][f][m],
    )
    means = _per_graph_means(task_runs, family, metric)
    stat["n_unique"] = len(means)
    stat["bootstrap_ci95"] = _bootstrap_ci(means.values(), rng)
    return stat


def _aggregate_stat(
    task_runs: list[dict],
    metric: str,
    rng: np.random.Generator,
    macro: bool = False,
) -> dict:
    if macro:
        stat = _stat(
            task_runs,
            lambda run, m=metric: statistics.mean(
                run["test"]["by_family"][family][m]
                for family in BASE_FAMILIES
            ),
        )
    else:
        stat = _stat(
            task_runs, lambda run, m=metric: run["test"]["excluding_s9"][m]
        )

    per_family = {
        family: _per_graph_means(task_runs, family, metric)
        for family in BASE_FAMILIES
    }
    weights = {
        family: task_runs[0]["test"]["by_family"][family]["n"]
        for family in BASE_FAMILIES
    }
    draws = {
        family: rng.integers(
            0, len(values), size=(BOOTSTRAP_REPS, len(values))
        )
        for family, values in per_family.items()
    }
    means = {
        family: np.asarray(list(values.values()), dtype=float)[
            draws[family]
        ].mean(axis=1)
        for family, values in per_family.items()
    }
    if macro:
        aggregate = np.mean(
            [means[family] for family in BASE_FAMILIES], axis=0
        )
    else:
        aggregate = sum(
            weights[family] * means[family] for family in BASE_FAMILIES
        ) / sum(weights.values())
    low, high = np.percentile(aggregate, [2.5, 97.5])
    stat["n_unique"] = sum(len(values) for values in per_family.values())
    stat["bootstrap_ci95"] = [float(low), float(high)]
    stat["weights"] = weights
    return stat


def consolidate_task(runs: list[dict], task: str) -> dict:
    task_runs = [run for run in runs if run["task"] == task]
    if not task_runs:
        raise ValueError(f"sem runs para a tarefa {task}")

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    aggregate_excluding_s9 = {
        metric: _aggregate_stat(task_runs, metric, rng)
        for metric in ("exact", "actor_f1", "event_f1")
    }
    aggregate_macro = {
        metric: _aggregate_stat(task_runs, metric, rng, macro=True)
        for metric in ("exact", "actor_f1", "event_f1")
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
            metric: _family_stat(task_runs, family, metric, rng)
            for metric in ("exact", "actor_f1", "event_f1")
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
        "n_test_per_run": {
            family: task_runs[0]["test"]["by_family"][family]["n"]
            for family in FAMILIES
        },
        "n_unique_test_graphs": {
            family: len(_per_graph_means(task_runs, family, "exact"))
            for family in FAMILIES
        },
        "aggregate_excluding_s9": aggregate_excluding_s9,
        "aggregate_macro": aggregate_macro,
        "s9": s9,
        "s9_by_side": s9_by_side,
        "s5_by_block": s5_by_block,
        "by_family": by_family,
        "by_fold": by_fold,
    }


def fmt(stat: dict) -> str:
    if stat["mean"] is None:
        return "n/a"
    lo, hi = stat.get("bootstrap_ci95", stat["ci95"])
    n_unique = stat.get("n_unique", stat["n"])
    return (
        f"{100 * stat['mean']:.1f}% "
        f"(IC95% bootstrap {100 * lo:.1f}–{100 * hi:.1f}; "
        f"n_grafos={n_unique})"
    )


def build_summary(pair: dict, global_: dict) -> str:
    return (
        "E1-pair: exata ponderada por grafo = "
        f"{fmt(pair['aggregate_excluding_s9']['exact'])}; "
        "media macro por familia = "
        f"{fmt(pair['aggregate_macro']['exact'])}. "
        "E1-global: exata ponderada por grafo = "
        f"{fmt(global_['aggregate_excluding_s9']['exact'])}; "
        "media macro por familia = "
        f"{fmt(global_['aggregate_macro']['exact'])}. "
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
