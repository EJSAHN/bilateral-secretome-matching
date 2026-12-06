"""
Single-entrypoint CLI for reproducing offline analyses, regression tests, and figures.

Usage:
  python -B run_all.py --mode offline-replay --verify-coords --raw-expression [--full-stats]
  python -B run_all.py --mode tests
  python -B run_all.py --mode figures
  python -B run_all.py --mode all
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _run(cmd: list[str]):
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(cmd, cwd=str(ROOT), env=env)
    if proc.returncode != 0:
        sys.exit(proc.returncode)


def main():
    ap = argparse.ArgumentParser(description="Bilateral Structural Matching Reduces Chimeric Fold Communities in Pathogen Secretomes")
    ap.add_argument("--mode", choices=["offline-replay", "tests", "figures", "all"], default="offline-replay")
    ap.add_argument("--verify-coords", action="store_true", help="Compile and run official TMalign.cpp on 9-pair fixture.")
    ap.add_argument("--raw-expression", action="store_true", help="Recompute SSP, 479,472-row 6-sp replicates, S25 accession-first structural link, & RBH comparisons.")
    ap.add_argument("--full-stats", action="store_true", help="Recompute all B=10,000 bootstraps, H2/H3, 16 calibration rows, and 5-fold SASA CV.")
    args = ap.parse_args()

    py = sys.executable
    if args.mode in ("offline-replay", "all"):
        cmd = [py, "-B", "code/replay_v322_from_ledgers.py"]
        if args.verify_coords:
            cmd.append("--verify-coords")
        if args.raw_expression:
            cmd.append("--raw-expression")
        if args.full_stats:
            cmd.append("--full-stats")
        _run(cmd)
    if args.mode in ("tests", "all"):
        _run([py, "-B", "tests/test_suss_pipeline.py"])
    if args.mode == "figures":
        _run([py, "-B", "code/V322_1_generate_v322_figures.py"])


if __name__ == "__main__":
    main()
