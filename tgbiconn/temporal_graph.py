"""Stream de eventos e hash canônico da instância."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Iterable, Sequence


@dataclass(frozen=True)
class Event:
    u: int
    v: int
    t: float
    eid: int = -1


def _num(x: float):
    x = float(x)
    return int(x) if x.is_integer() else x


class EventStream:
    """Eventos ordenados por (t, eid).

    eid negativo é substituído pela posição na entrada. Isso mantém o
    desempate determinístico sem exigir que o chamador numere os eventos.
    """

    def __init__(
        self,
        events: Iterable[Event],
        num_actors: int | None = None,
        labels: Sequence[str] | None = None,
    ):
        evs = []
        seen = set()
        for i, e in enumerate(events):
            if e.eid < 0:
                e = Event(e.u, e.v, e.t, i)
            if e.eid in seen:
                raise ValueError(f"eid repetido: {e.eid}")
            seen.add(e.eid)
            if e.u == e.v:
                raise ValueError(f"self-loop no evento {e.eid}")
            if not math.isfinite(e.t):
                raise ValueError(f"timestamp inválido no evento {e.eid}")
            evs.append(e)

        if num_actors is None:
            if not evs:
                raise ValueError("num_actors é obrigatório para stream vazio")
            num_actors = max(max(e.u, e.v) for e in evs) + 1
        for e in evs:
            if not (0 <= e.u < num_actors and 0 <= e.v < num_actors):
                raise ValueError(f"ator fora do intervalo no evento {e.eid}")
        if labels is not None and len(labels) != num_actors:
            raise ValueError("labels e num_actors não batem")

        self._events = tuple(sorted(evs, key=lambda e: (e.t, e.eid)))
        self.num_actors = num_actors
        self.labels = tuple(labels) if labels is not None else None

    @property
    def events(self) -> tuple[Event, ...]:
        return self._events

    def __len__(self) -> int:
        return len(self._events)

    def __iter__(self):
        return iter(self._events)

    def label(self, actor: int) -> str:
        return self.labels[actor] if self.labels else str(actor)

    def window(self, t0: float, t1: float) -> "EventStream":
        if t1 < t0:
            raise ValueError("janela invertida")
        return EventStream(
            (e for e in self._events if t0 <= e.t <= t1),
            self.num_actors,
            self.labels,
        )

    def split(self, fractions=(0.70, 0.15, 0.15)) -> tuple["EventStream", ...]:
        if len(fractions) != 3 or abs(sum(fractions) - 1.0) > 1e-9:
            raise ValueError("fractions deve somar 1")
        n = len(self._events)
        if n == 0:
            raise ValueError("stream vazio")
        # corte na ordem (t, eid): empates podem cair em partições diferentes
        # sem vazar futuro, porque a ordem total continua respeitada.
        i1 = min(max(int(round(fractions[0] * n)), 0), n)
        i2 = min(max(int(round((fractions[0] + fractions[1]) * n)), i1), n)
        parts = (self._events[:i1], self._events[i1:i2], self._events[i2:])
        return tuple(
            EventStream(p, self.num_actors, self.labels) for p in parts
        )

    def digest(self) -> str:
        payload = {
            "num_actors": self.num_actors,
            "events": [[e.u, e.v, _num(e.t), e.eid] for e in self._events],
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return "sha256:" + hashlib.sha256(raw.encode("utf-8")).hexdigest()


def instance_hash(stream: EventStream, t0: float, t1: float, delta: float) -> str:
    """Hash do que os rótulos dependem: eventos, janela, espera e desempate."""
    payload = {
        "graph": stream.digest(),
        "window": [_num(t0), _num(t1)],
        "delta": "inf" if math.isinf(delta) else _num(delta),
        "tie_break": "id",
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(raw.encode("utf-8")).hexdigest()
