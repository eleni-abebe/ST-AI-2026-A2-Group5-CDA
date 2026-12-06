"""Multi-seed continual domain adaptation benchmark runner."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baselines import (
    run_ecotta_style,
    run_fixed_weight_cda,
    run_random_search_cda,
    run_sequential_dann,
    run_source_only,
)
from src.datasets import (
    DOMAINNET126_DOMAINS,
    DOMAINNET_DOMAINS,
    OFFICE_HOME_DOMAINS,
    build_synthetic_visual_stream,
    load_cached_domain_stream,
)
from src.pso import PSOConfig
from src.swarm_cda import SequentialRunResult, TrainConfig, run_swarm_cda


def serialize_result(res: SequentialRunResult, seed: int) -> Dict[str, object]:
    return {
        "method": res.method,
        "seed": seed,
        "domain_names": res.domain_names,
        "acc_matrix": res.acc_matrix.tolist(),
        "online_acc": res.online_acc,
        "final_avg_acc": res.final_avg_acc,
        "bwt": res.bwt,
        "total_adapt_time_sec": res.total_adapt_time_sec,
        "mean_adapt_time_sec": res.mean_adapt_time_sec,
        "selected_weights": res.selected_weights,
        "pso_histories": res.pso_histories,
    }


def load_benchmark(args: argparse.Namespace, seed: int):
    if args.benchmark == "synthetic":
        return build_synthetic_visual_stream(seed=seed)

    if args.sequence:
        seq = [s.strip() for s in args.sequence.split(",") if s.strip()]
    elif args.benchmark == "office_home":
        seq = OFFICE_HOME_DOMAINS
    elif args.benchmark == "domainnet126":
        seq = DOMAINNET126_DOMAINS
    elif args.benchmark == "domainnet":
        seq = DOMAINNET_DOMAINS
    else:
        raise ValueError(f"Unsupported benchmark: {args.benchmark}")

    if not args.cache_dir:
        raise ValueError("--cache-dir is required for real image benchmarks.")
    return load_cached_domain_stream(args.cache_dir, seq, seed=seed)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SwarmCDA & baseline benchmarks.")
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

    train_cfg = TrainConfig(
        short_epochs=args.short_epochs,
        final_epochs=args.final_epochs,
        source_epochs=args.source_epochs,
    )
    pso_cfg = PSOConfig(num_particles=args.particles, num_iterations=args.iterations)

    all_records: List[Dict[str, object]] = []
    seeds = [args.seed_start + i for i in range(args.runs)]

    for seed in seeds:
        domains, num_classes = load_benchmark(args, seed=seed)
        print(f"[Seed {seed}] Benchmark={args.benchmark} | Domains={[d.name for d in domains]} | Classes={num_classes}")

        runners = [
            lambda: run_source_only(domains, num_classes, train_cfg, device, seed=seed),
            lambda: run_sequential_dann(domains, num_classes, train_cfg, device, seed=seed),
            lambda: run_ecotta_style(domains, num_classes, train_cfg, device, seed=seed),
            lambda: run_fixed_weight_cda(domains, num_classes, train_cfg, device, seed=seed),
            lambda: run_random_search_cda(domains, num_classes, train_cfg, pso_cfg, device, seed=seed),
            lambda: run_swarm_cda(domains, num_classes, train_cfg, pso_cfg, device, seed=seed, method_name="SwarmCDA (Ours)"),
        ]

        for fn in runners:
            res = fn()
            print(
                f"  -> {res.method:<22s} | Online={res.online_acc:5.2f}% | "
                f"FinalAvg={res.final_avg_acc:5.2f}% | BWT={res.bwt:+6.2f}% | "
                f"Time/Dom={res.mean_adapt_time_sec:5.2f}s"
            )
            all_records.append(serialize_result(res, seed=seed))

    out_file = out_dir / "raw_runs.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(
            {
                "benchmark": args.benchmark,
                "device": str(device),
                "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else platform.processor() or platform.machine(),
                "python": platform.python_version(),
                "torch": torch.__version__,
                "runs": args.runs,
                "seeds": seeds,
                "pso_config": {
                    "num_particles": pso_cfg.num_particles,
                    "num_iterations": pso_cfg.num_iterations,
                    "bounds": [list(b) for b in pso_cfg.bounds],
                    "w_start": pso_cfg.w_start,
                    "w_end": pso_cfg.w_end,
                    "c1": pso_cfg.c1,
                    "c2": pso_cfg.c2,
                    "v_max_ratio": pso_cfg.v_max_ratio,
                },
                "train_config": asdict(train_cfg),
                "records": all_records,
            },
            f,
            indent=2,
        )
    print(f"Saved results to {out_file}")


if __name__ == "__main__":
    main()
