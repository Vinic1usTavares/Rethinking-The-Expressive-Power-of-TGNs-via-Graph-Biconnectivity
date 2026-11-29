"""Salva o contraexemplo da Figura S4 de Souza et al. (2022).

O WL nao-dirigido colide para dois triangulos temporais disjuntos e um ciclo de
6, mas os rotulos globais de corte de ator diferem. E' um limite de
expressividade para a tarefa "existe ator de corte?", nao para o par consultado.
"""

from __future__ import annotations

import json
from pathlib import Path

from dl import counterexample


def main() -> int:
    out = counterexample.report(rounds=6)
    path = Path("results/metrics/wl_counterexample.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2), encoding="utf-8", newline="\n")

    print("WL igual:", out["wl_same"])
    print("cores correspondentes iguais:", all(out["node_colors_match"].values()))
    print(
        "dois triangulos: pares",
        out["two_triangles"]["reachable_pairs"],
        "atores corte",
        out["two_triangles"]["actor_cuts"],
    )
    print(
        "ciclo de 6: pares",
        out["six_cycle"]["reachable_pairs"],
        "atores corte",
        out["six_cycle"]["actor_cuts"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
