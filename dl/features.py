"""Features por evento e por ator, com corte de observacao em `t_max`.

Nada aqui usa rotulo de corte, dominancia ou kappa. O stream deve ser filtrado
em `t_max` antes da conta; `snapshot` faz isso e e a unidade livre de vazamento.
Uma feature de evento pode resumir o que aconteceu ate `t_max`, mas nunca depois.
"""

from __future__ import annotations

import math

import numpy as np

from tgbiconn import features as core_features
from tgbiconn.temporal_graph import EventStream


EVENT_COLUMNS = (
    "t",
    "gap",
    "gap_u",
    "gap_v",
    "out_deg_u",
    "in_deg_v",
    "deg_u",
    "deg_v",
    "src_out",
    "tgt_in",
    "n_actors",
    "u_source",
    "v_target",
    "u_target",
    "v_source",
    "from_source",
    "to_target",
    "delta_inf",
    "delta_norm",
)

ACTOR_COLUMNS = (
    "is_source",
    "is_target",
    "out_deg",
    "in_deg",
    "deg",
    "out_nbrs",
    "in_nbrs",
    "first_t",
    "last_t",
    "silence",
    "arrival",
    "arrival_ok",
    "reaches_target",
    "forward_gap",
    "forward_ok",
    "n_actors",
    "src_out",
    "tgt_in",
    "delta_inf",
    "delta_norm",
)


def _squash(x: float) -> float:
    return x / (1.0 + abs(x))


def _log1p(x: int) -> float:
    return math.log1p(x)


def _delta_context(delta: float) -> tuple[float, float]:
    if math.isinf(delta):
        return 1.0, 0.0
    return 0.0, _squash(delta)


def actor_forward_gaps(
    stream: EventStream, delta: float, source: int, target: int
) -> list[tuple[float | None, bool]]:
    """Menor buraco entre entrar em v e sair para w, por caminho valido."""
    from_s = reachable_events(stream, source, delta)
    to_w = events_reaching_target(stream, target, delta)
    by_tail: dict[int, list[int]] = {}
    for i, event in enumerate(stream.events):
        by_tail.setdefault(event.u, []).append(i)

    gaps: list[float | None] = [None] * stream.num_actors
    for i, event in enumerate(stream.events):
        if not from_s[i]:
            continue
        for j in by_tail.get(event.v, ()):
            if not to_w[j] or j <= i:
                continue
            gap = stream.events[j].t - event.t
            current = gaps[event.v]
            if current is None or gap < current:
                gaps[event.v] = gap
    return [
        (gap, gap is not None and gap <= delta) for gap in gaps
    ]


def reachable_events(stream: EventStream, source: int, delta: float) -> list[bool]:
    """Evento i e alcancavel a partir de `source` respeitando a espera."""
    best = [None] * stream.num_actors
    out = []
    for event in stream.events:
        ok = event.u == source or (
            best[event.u] is not None
            and event.t - best[event.u] <= delta
        )
        out.append(ok)
        if ok and (best[event.v] is None or event.t > best[event.v]):
            best[event.v] = event.t
    return out


def events_reaching_target(
    stream: EventStream, target: int, delta: float
) -> list[bool]:
    """Evento i alcanca `target` por uma sequencia de continuacoes."""
    n = len(stream)
    reaches = [False] * n
    by_tail: dict[int, list[int]] = {}
    for i, event in enumerate(stream.events):
        by_tail.setdefault(event.u, []).append(i)

    for i in range(n - 1, -1, -1):
        event = stream.events[i]
        if event.v == target:
            reaches[i] = True
            continue
        for j in by_tail.get(event.v, ()):
            if (
                j > i
                and reaches[j]
                and stream.events[j].t - event.t <= delta
            ):
                reaches[i] = True
                break
    return reaches


def event_features(
    stream: EventStream,
    delta: float,
    source: int | None = None,
    target: int | None = None,
) -> np.ndarray:
    if not len(stream):
        return np.zeros((0, len(EVENT_COLUMNS)), dtype=np.float32)
    n = stream.num_actors
    out_deg = [0] * n
    in_deg = [0] * n
    last_tail = [None] * n
    last_head = [None] * n
    from_s = (
        reachable_events(stream, source, delta)
        if source is not None
        else [False] * len(stream.events)
    )
    to_w = (
        events_reaching_target(stream, target, delta)
        if target is not None
        else [False] * len(stream.events)
    )
    delta_inf, delta_norm = _delta_context(delta)
    src_out_total = (
        sum(1 for e in stream.events if e.u == source)
        if source is not None
        else 0
    )
    tgt_in_total = (
        sum(1 for e in stream.events if e.v == target)
        if target is not None
        else 0
    )

    rows = []
    prev_t = None
    for i, event in enumerate(stream.events):
        t, u, v = event.t, event.u, event.v
        gap = 0.0 if prev_t is None else t - prev_t
        gap_u = 0.0 if last_tail[u] is None else t - last_tail[u]
        gap_v = 0.0 if last_head[v] is None else t - last_head[v]
        rows.append(
            [
                _squash(t),
                _squash(gap),
                _squash(gap_u),
                _squash(gap_v),
                _log1p(out_deg[u]),
                _log1p(in_deg[v]),
                _log1p(out_deg[u] + in_deg[u]),
                _log1p(out_deg[v] + in_deg[v]),
                _log1p(src_out_total),
                _log1p(tgt_in_total),
                _log1p(n),
                float(u == source),
                float(v == target),
                float(u == target),
                float(v == source),
                float(from_s[i]),
                float(to_w[i]),
                delta_inf,
                delta_norm,
            ]
        )
        out_deg[u] += 1
        in_deg[v] += 1
        last_tail[u] = t
        last_head[v] = t
        prev_t = t
    return np.asarray(rows, dtype=np.float32).reshape(len(rows), -1)


def actor_features(
    stream: EventStream,
    delta: float,
    source: int | None = None,
    target: int | None = None,
    t_max: float | None = None,
) -> np.ndarray:
    n = stream.num_actors
    out_deg = [0] * n
    in_deg = [0] * n
    out_nbrs: list[set[int]] = [set() for _ in range(n)]
    in_nbrs: list[set[int]] = [set() for _ in range(n)]
    first = [None] * n
    last = [None] * n
    for event in stream.events:
        out_deg[event.u] += 1
        in_deg[event.v] += 1
        out_nbrs[event.u].add(event.v)
        in_nbrs[event.v].add(event.u)
        if first[event.u] is None:
            first[event.u] = event.t
        if first[event.v] is None:
            first[event.v] = event.t
        last[event.u] = event.t
        last[event.v] = event.t

    now = t_max if t_max is not None else (
        stream.events[-1].t if len(stream) else 0.0
    )
    if source is not None and len(stream):
        arrival = core_features.earliest_arrival(stream, source, delta)
    else:
        arrival = [None] * n
    if target is not None:
        to_w = events_reaching_target(stream, target, delta)
    else:
        to_w = [False] * n
    if source is not None and target is not None:
        forward = actor_forward_gaps(stream, delta, source, target)
    else:
        forward = [(None, False)] * n
    actor_to_w = [False] * n
    if target is not None:
        actor_to_w[target] = True
    for event, ok in zip(stream.events, to_w):
        if ok:
            actor_to_w[event.u] = True

    delta_inf, delta_norm = _delta_context(delta)
    rows = []
    for v in range(n):
        arr = arrival[v]
        arr_ok = arr is not None and not math.isinf(arr)
        gap, gap_ok = forward[v]
        rows.append(
            [
                float(v == source),
                float(v == target),
                _log1p(out_deg[v]),
                _log1p(in_deg[v]),
                _log1p(out_deg[v] + in_deg[v]),
                _log1p(len(out_nbrs[v])),
                _log1p(len(in_nbrs[v])),
                _squash(first[v]) if first[v] is not None else 0.0,
                _squash(last[v]) if last[v] is not None else 0.0,
                _squash(now - last[v]) if last[v] is not None else 1.0,
                _squash(arr) if arr_ok else 0.0,
                float(arr_ok),
                float(actor_to_w[v]),
                _squash(gap) if gap is not None else 1.0,
                float(gap_ok),
                _log1p(n),
                _log1p(out_deg[source] if source is not None else 0),
                _log1p(in_deg[target] if target is not None else 0),
                delta_inf,
                delta_norm,
            ]
        )
    return np.asarray(rows, dtype=np.float32)


def snapshot(
    stream: EventStream,
    delta: float,
    source: int,
    target: int,
    t_max: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if t_max is not None:
        stream = stream.window(-math.inf, t_max)
    return (
        actor_features(stream, delta, source, target, t_max),
        event_features(stream, delta, source, target),
    )
