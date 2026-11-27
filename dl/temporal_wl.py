"""Temporal WL para streams dirigidos.

Segue a atualizacao de cores de Souza et al. (2022, sec. 3.3), com uma diferenca
declarada: o artigo trata interacoes como nao-dirigidas; aqui cada evento tem
direcao e a mensagem inclui `in`/`out`. Use `directed=False` para a leitura
nao-dirigida. Por padrao o `eid` fica de fora, como no artigo; `include_eid=True`
testa o papel do desempate entre eventos simultaneos.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict

from tgbiconn.temporal_graph import EventStream


def _digest(value) -> str:
    raw = repr(value).encode("utf-8")
    return hashlib.blake2b(raw, digest_size=8).hexdigest()


def initial_colors(
    stream: EventStream,
    source: int | None = None,
    target: int | None = None,
) -> tuple[str, ...]:
    out = []
    for v in range(stream.num_actors):
        flags = (
            int(v == source) if source is not None else 0,
            int(v == target) if target is not None else 0,
        )
        out.append(_digest(("node", flags)))
    return tuple(out)


def refine(
    stream: EventStream,
    colors: tuple[str, ...],
    directed: bool = True,
    include_eid: bool = False,
) -> tuple[str, ...]:
    incident: dict[int, list[tuple[int, float, str, int]]] = defaultdict(list)
    for event in stream.events:
        if directed:
            incident[event.u].append((event.v, event.t, "out", event.eid))
            incident[event.v].append((event.u, event.t, "in", event.eid))
        else:
            incident[event.u].append((event.v, event.t, "edge", event.eid))
            incident[event.v].append((event.u, event.t, "edge", event.eid))

    out = []
    for v in range(stream.num_actors):
        if include_eid:
            messages = sorted(
                (colors[other], round(t, 6), direction, eid)
                for other, t, direction, eid in incident[v]
            )
        else:
            messages = sorted(
                (colors[other], round(t, 6), direction)
                for other, t, direction, _ in incident[v]
            )
        out.append(_digest((colors[v], tuple(messages))))
    return tuple(out)


def wl_colors(
    stream: EventStream,
    rounds: int = 4,
    directed: bool = True,
    source: int | None = None,
    target: int | None = None,
    include_eid: bool = False,
) -> tuple[str, ...]:
    if rounds < 0:
        raise ValueError("rounds deve ser nao negativo")
    colors = initial_colors(stream, source, target)
    for _ in range(rounds):
        new = refine(stream, colors, directed, include_eid)
        if new == colors:
            break
        colors = new
    return colors


def wl_signature(
    stream: EventStream,
    rounds: int = 4,
    directed: bool = True,
    source: int | None = None,
    target: int | None = None,
    include_eid: bool = False,
) -> tuple[str, ...]:
    return tuple(
        sorted(
            wl_colors(
                stream, rounds, directed, source, target, include_eid
            )
        )
    )
