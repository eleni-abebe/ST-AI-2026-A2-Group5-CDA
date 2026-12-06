"""Ablation study runner for SwarmCDA components, fitness functions, and swarm budget."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path
from typing import Dict, List

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.run_experiments import load_benchmark, serialize_result
from src.baselines import run_fixed_weight_cda
from src.pso import PSOConfig
from src.swarm_cda import TrainConfig, run_swarm_cda


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SwarmCDA ablation studies.")
    parser.add_argument(
        "--benchmark",
        type=str,
        default="synthetic",
        choices=["synthetic", "office_home", "domainnet126", "domainnet"],
    )
    parser.add_argument("--cache-dir", type=str, default="")
    parser.add_argument("--sequence", type=str, default="")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--seed-start", type=int, default=42, help="First seed; runs use seed-start .. seed-start+runs-1.")
    parser.add_argument("--particles", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=6)
    parser.add_argument("--short-epochs", type=int, default=6)
    parser.add_argument("--final-epochs", type=int, default=12)
    parser.add_argument("--source-epochs", type=int, default=25)
    parser.add_argument("--output-dir", type=str, default="")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.output_dir) if args.output_dir else ROOT / "results" / args.benchmark
    out_dir.mkdir(parents=True, exist_ok=True)

    seeds = [args.seed_start + i for i in range(args.runs)]
    ablation_records: List[Dict[str, object]] = []

    for seed in seeds:
        domains, num_classes = load_benchmark(args, seed=seed)
        print(f"[Ablation Seed {seed}] Benchmark={args.benchmark}")

        base_train = TrainConfig(
            short_epochs=args.short_epochs,
            final_epochs=args.final_epochs,
            source_epochs=args.source_epochs,
            fitness_mode="combined",
            use_coral=True,
            use_forget=True,
        )
        base_pso = PSOConfig(num_particles=args.particles, num_iterations=args.iterations)

        variants = [
            ("Full SwarmCDA", base_train, base_pso, False),
            ("w/o PSO (Fixed Weights)", base_train, base_pso, True),
            ("w/o CORAL Alignment", replace(base_train, use_coral=False), base_pso, False),
            ("w/o Entropy Min.", replace(base_train, use_ent=False), base_pso, False),
            ("w/o Diversity Max.", replace(base_train, use_div=False), base_pso, False),
            ("w/o Forgetting Reg", replace(base_train, use_forget=False), base_pso, False),
            ("Fitness: Entropy-Only", replace(base_train, fitness_mode="entropy_only"), base_pso, False),
            ("Fitness: MEDM-Only", replace(base_train, fitness_mode="medm_only"), base_pso, False),
            ("Fitness: Transfer-Only", replace(base_train, fitness_mode="transfer_only"), base_pso, False),
            (
                "Swarm Budget (P=6, K=4)",
                base_train,
                PSOConfig(num_particles=6, num_iterations=4),
                False,
            ),
            (
                "Swarm Budget (P=14, K=8)",
                base_train,
                PSOConfig(num_particles=14, num_iterations=8),
                False,
            ),
        ]

        for label, t_cfg, p_cfg, is_fixed in variants:
            if is_fixed:
                res = run_fixed_weight_cda(domains, num_classes, t_cfg, device, seed=seed)
                res.method = label
            else:
                res = run_swarm_cda(
                    domains,
                    num_classes,
                    t_cfg,
                    p_cfg,
                    device,
                    seed=seed,
                    method_name=label,
                )
            print(
                f"  -> {label:<26s} | Online={res.online_acc:5.2f}% | "
                f"FinalAvg={res.final_avg_acc:5.2f}% | BWT={res.bwt:+6.2f}% | "
                f"Time/Dom={res.mean_adapt_time_sec:5.2f}s"
            )
            ablation_records.append(serialize_result(res, seed=seed))

    out_file = out_dir / "ablations.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(
            {
                "benchmark": args.benchmark,
                "device": str(device),
                "runs": args.runs,
                "seeds": seeds,
                "pso_config": {"num_particles": args.particles, "num_iterations": args.iterations},
                "train_config": asdict(
                    TrainConfig(
                        short_epochs=args.short_epochs,
                        final_epochs=args.final_epochs,
                        source_epochs=args.source_epochs,
                    )
                ),
                "records": ablation_records,
            },
            f,
            indent=2,
        )
    print(f"Saved ablation results to {out_file}")


if __name__ == "__main__":
    main()
