"""Verifica o ambiente do núcleo e da extensão neural.

O núcleo (`tgbiconn`) roda só com a stdlib. A extensão neural precisa de
`numpy`, `matplotlib` e `torch`. Este script imprime as versões e falha se
algum import obrigatório não estiver disponível.
"""

from __future__ import annotations

import importlib
import sys
from importlib import metadata

PACKAGES = (
    "pytest",
    "hypothesis",
    "networkx",
    "numpy",
    "matplotlib",
    "torch",
)


def _version(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "ausente"


def main() -> int:
    print(f"Python: {sys.version.split()[0]} ({sys.executable})")
    failed = []
    for name in PACKAGES:
        try:
            importlib.import_module(name)
        except Exception as exc:  # noqa: BLE001 - relatório de ambiente
            failed.append(name)
            print(f"{name:12s} ausente ({exc})")
        else:
            print(f"{name:12s} {_version(name)}")

    try:
        import torch

        print(f"torch.cuda.is_available(): {torch.cuda.is_available()}")
        x = torch.ones(2, 2)
        print(f"torch soma 2x2: {float(x.sum())}")
    except Exception as exc:  # noqa: BLE001 - relatório de ambiente
        failed.append("torch-runtime")
        print(f"torch-runtime falhou: {exc}")

    try:
        import tgbiconn

        print(f"tgbiconn: {tgbiconn.__file__}")
    except Exception as exc:  # noqa: BLE001 - relatório de ambiente
        failed.append("tgbiconn")
        print(f"tgbiconn falhou: {exc}")

    if failed:
        print("falhou: " + ", ".join(sorted(set(failed))))
        return 1
    print("ambiente ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
