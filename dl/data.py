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
