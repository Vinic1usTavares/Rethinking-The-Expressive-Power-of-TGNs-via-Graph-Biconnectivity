"""Roda a suíte e as verificações que geram os JSON versionados."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMMANDS = (
    ([sys.executable, "-m", "pytest", "-q"], "pytest"),
    ([sys.executable, "scripts/01_verify_examples.py"], "R1-R10"),
    ([sys.executable, "scripts/02_random_checks.py"], "checagens aleatorias"),
    ([sys.executable, "scripts/05_incremental_check.py"], "incremental"),
    ([sys.executable, "scripts/04_approximation_error.py"], "aproximacao de ator"),
    ([sys.executable, "scripts/08_features_check.py"], "features"),
    ([sys.executable, "scripts/12_wl_counterexample.py"], "contraexemplo WL"),
)


def main():
    failed = []
    for command, label in COMMANDS:
        print(f"\n== {label}", flush=True)
        code = subprocess.run(command, cwd=ROOT).returncode
        if code:
            failed.append(label)
    if failed:
        print("\nfalhou: " + ", ".join(failed))
        return 1
    print("\ntudo passou")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
