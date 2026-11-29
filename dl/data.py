"""Arrays, mascaras e split por grafo."""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np

from tgbiconn.synthetic import SyntheticGraph

from .features import snapshot


@dataclass(frozen=True)
class GraphSample:
    family: str
    seed: int
    source: int
    target: int
    actor_x: np.ndarray
    event_x: np.ndarray
    actor_y: np.ndarray
    event_y: np.ndarray
    actor_mask: np.ndarray
    event_mask: np.ndarray
    actor_ids: np.ndarray
    event_ids: np.ndarray


def build_sample(graph: SyntheticGraph, task: str = "pair") -> GraphSample:
    stream = graph.stream
    if task == "global":
        actor_x, event_x = snapshot(stream, graph.delta, None, None)
        target_labels = graph.global_labels
        actor_mask = np.ones(stream.num_actors, dtype=bool)
    else:
        actor_x, event_x = snapshot(
            stream, graph.delta, graph.source, graph.target
        )
        target_labels = graph.labels
        actor_mask = np.ones(stream.num_actors, dtype=bool)
        actor_mask[[graph.source, graph.target]] = False

    n = stream.num_actors
    m = len(stream)
    actor_y = np.zeros(n, dtype=np.float32)
    for v in target_labels["actors"]:
        actor_y[int(v)] = 1.0
    event_y = np.zeros(m, dtype=np.float32)
    eid_to_index = {
        event.eid: i for i, event in enumerate(stream.events)
    }
    for eid in target_labels["events"]:
        event_y[eid_to_index[int(eid)]] = 1.0

    event_mask = np.ones(m, dtype=bool)
    return GraphSample(
        family=graph.family,
        seed=graph.seed,
        source=graph.source,
        target=graph.target,
        actor_x=actor_x,
        event_x=event_x,
        actor_y=actor_y,
        event_y=event_y,
        actor_mask=actor_mask,
        event_mask=event_mask,
        actor_ids=np.arange(n, dtype=np.int64),
        event_ids=np.asarray(
            [event.eid for event in stream.events], dtype=np.int64
        ),
    )


@dataclass(frozen=True)
class Batch:
    actor_x: np.ndarray
    event_x: np.ndarray
    actor_y: np.ndarray
    event_y: np.ndarray
    actor_mask: np.ndarray
    event_mask: np.ndarray
    families: list[str]


def pad_batch(samples: list[GraphSample]) -> Batch:
    b = len(samples)
    max_n = max(sample.actor_x.shape[0] for sample in samples)
    max_m = max(sample.event_x.shape[0] for sample in samples)
    actor_dim = samples[0].actor_x.shape[1]
    event_dim = samples[0].event_x.shape[1]

    actor_x = np.zeros((b, max_n, actor_dim), dtype=np.float32)
    event_x = np.zeros((b, max_m, event_dim), dtype=np.float32)
    actor_y = np.zeros((b, max_n), dtype=np.float32)
    event_y = np.zeros((b, max_m), dtype=np.float32)
    actor_mask = np.zeros((b, max_n), dtype=bool)
    event_mask = np.zeros((b, max_m), dtype=bool)

    for i, sample in enumerate(samples):
        n = sample.actor_x.shape[0]
        m = sample.event_x.shape[0]
        actor_x[i, :n] = sample.actor_x
        event_x[i, :m] = sample.event_x
        actor_y[i, :n] = sample.actor_y
        event_y[i, :m] = sample.event_y
        actor_mask[i, :n] = sample.actor_mask
        event_mask[i, :m] = sample.event_mask
    return Batch(
        actor_x=actor_x,
        event_x=event_x,
        actor_y=actor_y,
        event_y=event_y,
        actor_mask=actor_mask,
        event_mask=event_mask,
        families=[sample.family for sample in samples],
    )


def split_graphs(
    graphs: list[SyntheticGraph],
    fractions: tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 0,
) -> tuple[list[int], list[int], list[int]]:
    """Split por grafo, estratificado por familia quando possivel."""
    if len(fractions) != 3 or abs(sum(fractions) - 1.0) > 1e-9:
        raise ValueError("fractions deve somar 1")
    rng = random.Random(seed)
    by_family: dict[str, list[int]] = {}
    for i, graph in enumerate(graphs):
        by_family.setdefault(graph.family, []).append(i)

    parts: tuple[list[int], list[int], list[int]] = ([], [], [])
    for family in sorted(by_family):
        idx = by_family[family][:]
        rng.shuffle(idx)
        n = len(idx)
        if n >= 3:
            n_val = max(1, int(round(fractions[1] * n)))
            n_test = max(1, int(round(fractions[2] * n)))
            while n_val + n_test > n - 1:
                if n_val >= n_test and n_val > 1:
                    n_val -= 1
                elif n_test > 1:
                    n_test -= 1
                else:
                    break
            n_train = n - n_val - n_test
        else:
            n_train, n_val, n_test = n, 0, 0
        parts[0].extend(idx[:n_train])
        parts[1].extend(idx[n_train : n_train + n_val])
        parts[2].extend(idx[n_train + n_val :])

    for part in parts:
        rng.shuffle(part)
    return parts


def check_no_overlap(parts: tuple[list[int], list[int], list[int]]) -> None:
    seen: set[int] = set()
    for part in parts:
        for i in part:
            if i in seen:
                raise ValueError(f"indice repetido no split: {i}")
            seen.add(i)


@dataclass(frozen=True)
class E1Fold:
    """Partições de um fold do E1.

    `s5_train`/`s5_test` e `s9_train`/`s9_test` registram o mecanismo ou lado
    que entra em cada partição; o teste é sempre o complemento do treino.
    """

    name: str
    train: list[int]
    val: list[int]
    test: list[int]
    s5_train: str
    s5_test: str
    s9_train: str
    s9_test: str


def e1_folds(
    graphs: list[SyntheticGraph], seed: int = 42
) -> list[E1Fold]:
    """2-fold hold-out por mecanismo (S5) e por lado (S9).

    S1/S2/S4 usam o mesmo split 14/3/3 nos dois folds. No fold A, S5 treina em
    `order` e testa em `delta`, e S9 treina em triângulos e testa no ciclo; no
    fold B, as atribuições se invertem. Cada fold cobre todos os grafos uma vez.
    """
    by_family: dict[str, list[int]] = {}
    for i, graph in enumerate(graphs):
        by_family.setdefault(graph.family, []).append(i)

    base_positions = [
        i
        for family in ("S1", "S2", "S4")
        for i in by_family.get(family, [])
    ]
    if not base_positions:
        raise ValueError("E1 precisa de S1, S2 ou S4")
    base_graphs = [graphs[i] for i in base_positions]
    b_train, b_val, b_test = split_graphs(base_graphs, seed=seed)
    base_train = [base_positions[j] for j in b_train]
    base_val = [base_positions[j] for j in b_val]
    base_test = [base_positions[j] for j in b_test]

    s5 = by_family.get("S5", [])
    s9 = by_family.get("S9", [])
    if not s5 or not s9:
        raise ValueError("E1 precisa de S5 e S9")
    s5_order = [i for i in s5 if graphs[i].params.get("block") == "order"]
    s5_delta = [i for i in s5 if graphs[i].params.get("block") == "delta"]
    s9_triangles = [
        i for i in s9 if graphs[i].params.get("side") == "triangles"
    ]
    s9_cycle = [i for i in s9 if graphs[i].params.get("side") == "cycle"]
    if not (s5_order and s5_delta and s9_triangles and s9_cycle):
        raise ValueError(
            "E1 precisa dos dois mecanismos de S5 e dos dois lados de S9"
        )

    specs = (
        ("A", s5_order, s5_delta, s9_triangles, s9_cycle),
        ("B", s5_delta, s5_order, s9_cycle, s9_triangles),
    )
    folds = []
    for name, s5_train, s5_test, s9_train, s9_test in specs:
        train = base_train + s5_train + s9_train
        val = list(base_val)
        test = base_test + s5_test + s9_test
        parts = (train, val, test)
        check_no_overlap(parts)
        covered = sorted(train + val + test)
        if covered != list(range(len(graphs))):
            missing = sorted(set(range(len(graphs))) - set(covered))
            raise ValueError(
                f"fold {name} nao cobre todos os grafos; faltam {missing}"
            )
        folds.append(
            E1Fold(
                name=name,
                train=train,
                val=val,
                test=test,
                s5_train=graphs[s5_train[0]].params["block"],
                s5_test=graphs[s5_test[0]].params["block"],
                s9_train=graphs[s9_train[0]].params["side"],
                s9_test=graphs[s9_test[0]].params["side"],
            )
        )
    return folds
