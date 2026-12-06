"""Runs the whole pipeline: figures, main experiments, ablations, then statistics and plots."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run_step(cmd: list[str]) -> None:
    print(f"\n>>> Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce SwarmCDA experiments and figures.")
    parser.add_argument(
        "--benchmark",
        default="synthetic",
        choices=["synthetic", "office_home", "domainnet126", "domainnet"],
    )
    parser.add_argument("--cache-dir", default="")
    parser.add_argument("--sequence", default="")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--seed-start", type=int, default=42, help="First seed (to split 30 runs across sessions).")
    parser.add_argument("--particles", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=6)
    parser.add_argument("--short-epochs", type=int, default=6)
    parser.add_argument("--final-epochs", type=int, default=12)
    parser.add_argument("--source-epochs", type=int, default=25)
    parser.add_argument("--skip-main", action="store_true", help="Reuse an existing raw_runs.json.")
    parser.add_argument("--skip-ablations", action="store_true", help="Do not run the ablation suite.")
    args = parser.parse_args()

    py = sys.executable
    out_dir = ROOT / "results" / args.benchmark

    common = [
        "--benchmark",
        args.benchmark,
        "--runs",
        str(args.runs),
        "--seed-start",
        str(args.seed_start),
        "--particles",
        str(args.particles),
        "--iterations",
        str(args.iterations),
        "--short-epochs",
        str(args.short_epochs),
        "--final-epochs",
        str(args.final_epochs),
        "--source-epochs",
        str(args.source_epochs),
        "--output-dir",
        str(out_dir),
    ]
    if args.cache_dir:
        common.extend(["--cache-dir", args.cache_dir])
    if args.sequence:
        common.extend(["--sequence", args.sequence])

    run_step([py, str(ROOT / "experiments" / "generate_prisma_diagram.py")])
    run_step([py, str(ROOT / "experiments" / "generate_architecture_diagram.py")])
    if not args.skip_main:
        run_step([py, str(ROOT / "experiments" / "run_experiments.py"), *common])
    if not args.skip_ablations:
        run_step([py, str(ROOT / "experiments" / "run_ablations.py"), *common])
    # Writes results/<benchmark>/* and exports tables/figures into report/ for the paper.
    run_step([py, str(ROOT / "experiments" / "analyze_results.py"), "--results-dir", str(out_dir)])
    print(
        f"\nDone. Tables: report/tables/{args.benchmark}_*.tex | Figures: report/figures/{args.benchmark}_*.pdf\n"
        "Recompile the paper:  cd report && pdflatex Group5_CDA_Paper.tex && pdflatex Group5_CDA_Paper.tex"
    )


if __name__ == "__main__":
    main()
