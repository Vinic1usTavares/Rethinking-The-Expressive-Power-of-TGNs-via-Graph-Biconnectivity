"""Gera as cinco figuras do E1 a partir dos JSONs consolidados.

Le apenas `results/metrics/e1_consolidated_report.json`,
`e1_pair_evaluation.json`, `e1_global_evaluation.json` e `e1_runs.json`.
Salva cada figura em `results/figures/` como PNG 300 dpi e PDF. Nenhum
numero de resultado e digitado a mao.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "results" / "metrics"
FIGURES = ROOT / "results" / "figures"
DPI = 300

TASKS = ("pair", "global")
TASK_LABELS = {
    "pair": "E1-pair\n(par consultado)",
    "global": "E1-global\n(cortes existenciais)",
}
COLORS = {"pair": "#2b6cb0", "global": "#c05621"}
FAMILY_LABELS = {
    "S1": "S1\nT-Hourglass",
    "S2": "S2\nT-Cycle",
    "S4": "S4\nT-Chain",
    "S5": "S5\nT-Diamond",
    "S9": "S9\nT-Counterexample",
}
PDF_METADATA = {"CreationDate": dt.datetime(2026, 11, 28)}


def load_json(name: str) -> dict:
    with (METRICS / name).open(encoding="utf-8") as handle:
        return json.load(handle)


def save(fig: plt.Figure, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        FIGURES / f"{name}.png",
        dpi=DPI,
        bbox_inches="tight",
        facecolor="white",
    )
    fig.savefig(
        FIGURES / f"{name}.pdf",
        bbox_inches="tight",
        facecolor="white",
        metadata=PDF_METADATA,
    )
    plt.close(fig)


def footer(fig: plt.Figure, report: dict, note: str = "") -> None:
    config = report["config"]
    n_graphs = config["num_graphs"]
    n_seeds = len(config["model_seeds"])
    n_folds = len(config["folds"])
    text = (
        f"{n_graphs} grafos | {n_seeds} seeds de modelo x {n_folds} folds | "
        "reproducao: python scripts/18_e1_figures.py"
    )
    if note:
        text = f"{note} | {text}"
    fig.text(0.5, 0.005, text, ha="center", va="bottom", fontsize=7, color="0.35")


def error_bars(stats: list[dict]) -> np.ndarray:
    means = np.array([s["mean"] for s in stats], dtype=float)
    lows = np.array([s["ci95"][0] for s in stats], dtype=float)
    highs = np.array([s["ci95"][1] for s in stats], dtype=float)
    return np.vstack([means - lows, highs - means])


def annotate_bars(ax, bars, stats: list[dict], fmt: str = "{:.1f}%") -> None:
    for bar, stat_ in zip(bars, stats):
        value = stat_["mean"]
        if value is None:
            continue
        text = fmt.format(100.0 * value) if fmt.endswith("%") else fmt.format(value)
        top = max(bar.get_height(), stat_["ci95"][1])
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            top + 0.015,
            text,
            ha="center",
            va="bottom",
            fontsize=8,
        )


def style_axis(ax, ylabel: str, title: str) -> None:
    ax.set_ylim(0.0, 1.10)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10)
    ax.grid(axis="y", alpha=0.25, linewidth=0.7)
    ax.set_axisbelow(True)


def figure_accuracy_by_task(report: dict, tasks: dict) -> None:
    stats = [tasks[task]["aggregate_excluding_s9"]["exact"] for task in TASKS]
    means = [s["mean"] for s in stats]
    x = np.arange(len(TASKS))

    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    bars = ax.bar(
        x,
        means,
        width=0.55,
        color=[COLORS[t] for t in TASKS],
        edgecolor="black",
        linewidth=0.6,
    )
    ax.errorbar(
        x,
        means,
        yerr=error_bars(stats),
        fmt="none",
        ecolor="black",
        elinewidth=1.1,
        capsize=6,
    )
    annotate_bars(ax, bars, stats)
    ax.set_xticks(x, [TASK_LABELS[t] for t in TASKS])
    style_axis(ax, "Acuracia exata graph-level", "E1: acuracia exata por tarefa (sem S9)")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    footer(fig, report, note="agregado exclui S9; barras de erro = IC 95% entre runs")
    save(fig, "e1_accuracy_by_task")


def figure_accuracy_by_family(report: dict, tasks: dict) -> None:
    families = ["S1", "S2", "S4", "S5"]
    fig, (ax_left, ax_right) = plt.subplots(
        1,
        2,
        figsize=(9.4, 4.4),
        gridspec_kw={"width_ratios": [3.1, 1.15]},
    )

    x = np.arange(len(families))
    width = 0.38
    for offset, task in zip((-width / 2.0, width / 2.0), TASKS):
        stats = [tasks[task]["by_family"][family]["exact"] for family in families]
        bars = ax_left.bar(
            x + offset,
            [s["mean"] for s in stats],
            width,
            label=TASK_LABELS[task].splitlines()[0],
            color=COLORS[task],
            edgecolor="black",
            linewidth=0.5,
        )
        ax_left.errorbar(
            x + offset,
            [s["mean"] for s in stats],
            yerr=error_bars(stats),
            fmt="none",
            ecolor="black",
            elinewidth=0.9,
            capsize=3,
        )
        annotate_bars(ax_left, bars, stats, fmt="{:.0f}%")
    ax_left.set_xticks(x, [FAMILY_LABELS[f] for f in families])
    style_axis(
        ax_left,
        "Acuracia exata graph-level",
        "S1, S2, S4 e S5: acuracia por familia",
    )
    ax_left.set_ylim(0.0, 1.28)
    ax_left.legend(frameon=False, fontsize=8, loc="upper left")

    sides = ["triangles", "cycle"]
    side_labels = ["triangulos", "ciclo"]
    x_s9 = np.arange(len(sides))
    for offset, task in zip((-width / 2.0, width / 2.0), TASKS):
        stats = [tasks[task]["s9_by_side"][side]["exact"] for side in sides]
        bars = ax_right.bar(
            x_s9 + offset,
            [s["mean"] for s in stats],
            width,
            color=COLORS[task],
            edgecolor="black",
            linewidth=0.5,
            hatch="//",
        )
        ax_right.errorbar(
            x_s9 + offset,
            [s["mean"] for s in stats],
            yerr=error_bars(stats),
            fmt="none",
            ecolor="black",
            elinewidth=0.9,
            capsize=3,
        )
        annotate_bars(ax_right, bars, stats, fmt="{:.0f}%")
    ax_right.set_xticks(x_s9, side_labels)
    style_axis(ax_right, "", "S9 (fora do agregado)")
    ax_right.set_ylim(0.0, 1.10)

    fig.tight_layout(rect=(0, 0.04, 1, 1))
    footer(fig, report, note="S9 destacado; barras de erro = IC 95% entre runs")
    save(fig, "e1_accuracy_by_family")


def figure_f1_actor_event(report: dict, tasks: dict) -> None:
    metrics = ("actor_f1", "event_f1")
    metric_labels = ("Ator", "Evento")
    metric_colors = ("#2f855a", "#805ad5")
    x = np.arange(len(TASKS))
    width = 0.36

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for offset, metric, label, color in zip(
        (-width / 2.0, width / 2.0), metrics, metric_labels, metric_colors
    ):
        stats = [tasks[task]["aggregate_excluding_s9"][metric] for task in TASKS]
        bars = ax.bar(
            x + offset,
            [s["mean"] for s in stats],
            width,
            label=label,
            color=color,
            edgecolor="black",
            linewidth=0.5,
        )
        ax.errorbar(
            x + offset,
            [s["mean"] for s in stats],
            yerr=error_bars(stats),
            fmt="none",
            ecolor="black",
            elinewidth=0.9,
            capsize=3,
        )
        annotate_bars(ax, bars, stats, fmt="{:.3f}")
    ax.set_xticks(x, [TASK_LABELS[t] for t in TASKS])
    style_axis(ax, "F1", "E1: F1 de ator e de evento (sem S9)")
    ax.set_ylim(0.0, 1.18)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    footer(fig, report, note="agregado exclui S9; barras de erro = IC 95% entre runs")
    save(fig, "e1_f1_actor_event")


def _curve(task_runs: list[dict], metric: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values_by_epoch: dict[int, list[float]] = {}
    for run in task_runs:
        history = run["history"]
        for epoch, value in zip(history["epoch"], history[metric]):
            if value is None:
                continue
            values_by_epoch.setdefault(int(epoch), []).append(float(value))
    epochs = np.array(sorted(values_by_epoch), dtype=int)
    means = np.array([np.mean(values_by_epoch[e]) for e in epochs], dtype=float)
    stds = np.array(
        [
            np.std(values_by_epoch[e], ddof=1)
            if len(values_by_epoch[e]) > 1
            else 0.0
            for e in epochs
        ]
    )
    return epochs, means, stds


def figure_training_curves(report: dict, runs: list[dict]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 6.4), sharex="col")
    panels = (
        ("train_loss", "Treino", "#2b6cb0"),
        ("val_loss", "Validacao", "#c05621"),
    )
    for column, task in enumerate(TASKS):
        task_runs = [run for run in runs if run["task"] == task]
        for row, metric in enumerate(("loss", "exact")):
            ax = axes[row][column]
            for prefix, label, color in panels:
                epochs, means, stds = _curve(task_runs, f"{prefix.split('_')[0]}_{metric}")
                ax.plot(epochs, means, color=color, linewidth=1.5, label=label)
                ax.fill_between(epochs, means - stds, means + stds, color=color, alpha=0.16, linewidth=0)
            if row == 0:
                ax.set_title(f"{TASK_LABELS[task].splitlines()[0]} (n={len(task_runs)} runs)", fontsize=10)
                ax.set_ylabel("Loss (BCE)")
                ax.legend(frameon=False, fontsize=8)
            else:
                ax.set_ylabel("Acuracia exata")
                ax.set_xlabel("Epoca")
                ax.set_ylim(0.0, 1.05)
            ax.grid(alpha=0.25, linewidth=0.7)
            ax.set_axisbelow(True)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    footer(fig, report, note="media ± desvio entre runs; avaliacao a cada 25 epocas")
    save(fig, "e1_training_curves")


def figure_s9_counterexample(report: dict, tasks: dict, runs: list[dict]) -> None:
    sides = ["triangles", "cycle"]
    side_labels = ["triangulos", "ciclo"]
    task = "global"
    x = np.arange(len(sides))
    stats = [tasks[task]["s9_by_side"][side]["exact"] for side in sides]

    counts = {side: {"correto": 0, "incorreto": 0} for side in sides}
    for run in runs:
        if run["task"] != task:
            continue
        side = run["s9_test"]
        for graph in run["test"]["per_graph"]:
            if graph["family"] != "S9":
                continue
            counts[side]["correto" if graph["exact"] else "incorreto"] += 1

    fig, (ax_left, ax_right) = plt.subplots(
        1, 2, figsize=(8.8, 4.2), gridspec_kw={"width_ratios": [1.0, 1.35]}
    )

    bars = ax_left.bar(
        x,
        [s["mean"] for s in stats],
        width=0.55,
        color=("#2f855a", "#805ad5"),
        edgecolor="black",
        linewidth=0.6,
    )
    ax_left.errorbar(
        x,
        [s["mean"] for s in stats],
        yerr=error_bars(stats),
        fmt="none",
        ecolor="black",
        elinewidth=1.0,
        capsize=5,
    )
    annotate_bars(ax_left, bars, stats, fmt="{:.1f}%")
    ax_left.set_xticks(x, side_labels)
    style_axis(ax_left, "Acuracia exata graph-level", "S9 global: acuracia por lado")

    correct = [counts[side]["correto"] for side in sides]
    incorrect = [counts[side]["incorreto"] for side in sides]
    ax_right.barh(x, correct, color="#2f855a", edgecolor="black", linewidth=0.5, label="correto")
    ax_right.barh(
        x,
        incorrect,
        left=correct,
        color="#cbd5e0",
        edgecolor="black",
        linewidth=0.5,
        label="incorreto",
    )
    for index, side in enumerate(sides):
        total = correct[index] + incorrect[index]
        ax_right.text(
            total + 1.5,
            index,
            f"{correct[index]}/{total} corretos",
            va="center",
            fontsize=8,
        )
    ax_right.set_yticks(x, side_labels)
    ax_right.set_xlabel("Desfecho por grafo (contagem entre runs)")
    ax_right.set_xlim(0, max(correct[i] + incorrect[i] for i in range(len(sides))) * 1.35)
    ax_right.set_title("Distribuicao de desfechos no teste", fontsize=10)
    ax_right.legend(frameon=False, fontsize=8, loc="lower right")
    ax_right.grid(axis="x", alpha=0.25, linewidth=0.7)
    ax_right.set_axisbelow(True)

    fig.tight_layout(rect=(0, 0.05, 1, 1))
    footer(fig, report, note="S9 fora do agregado; tarefa global")
    save(fig, "e1_s9_counterexample")


def main() -> None:
    report = load_json("e1_consolidated_report.json")
    pair = load_json("e1_pair_evaluation.json")
    global_ = load_json("e1_global_evaluation.json")
    runs_doc = load_json("e1_runs.json")
    tasks = {"pair": pair, "global": global_}
    runs = runs_doc["runs"]

    figure_accuracy_by_task(report, tasks)
    figure_accuracy_by_family(report, tasks)
    figure_f1_actor_event(report, tasks)
    figure_training_curves(report, runs)
    figure_s9_counterexample(report, tasks, runs)

    print(f"figuras salvas em {FIGURES}")


if __name__ == "__main__":
    main()
