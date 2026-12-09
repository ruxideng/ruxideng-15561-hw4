"""Reproduce every number and figure of the project with one command.

    python run_all.py                  # full pipeline (~30-40 min on a laptop CPU, mostly downloads + Hedge grid searches)
    python run_all.py --skip-download  # reuse data/raw
    python run_all.py --from experiments   # start at a later step

Steps: download -> prepare -> tests -> diagnostics -> baselines -> iterations -> experiments -> figures
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = [
    ("download", ["src/download_data.py"]),
    ("prepare", ["src/prepare.py"]),
    ("tests", ["tests/test_robustness.py"]),
    ("diagnostics", ["src/diagnostics.py"]),
    ("baselines", ["src/baselines.py"]),
    ("iterations", ["src/iterations.py"]),
    ("experiments", ["src/experiments.py"]),
    ("figures", ["src/make_figures.py"]),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-download", action="store_true")
    ap.add_argument("--from", dest="start", default="download", choices=[s for s, _ in STEPS])
    args = ap.parse_args()
    names = [s for s, _ in STEPS]
    for name, cmd in STEPS[names.index(args.start):]:
        if name == "download" and args.skip_download:
            continue
        print(f"\n=== {name} ===", flush=True)
        t0 = time.time()
        r = subprocess.run([sys.executable, *cmd], cwd=ROOT)
        if r.returncode != 0:
            sys.exit(f"step '{name}' failed (exit code {r.returncode})")
        print(f"=== {name} done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
