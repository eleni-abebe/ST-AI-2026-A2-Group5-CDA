"""Merge several raw_runs.json (or ablations.json) files produced with different --seed-start values.

Example (Office-Home: seeds 42-46 from one session, 47-71 from another):
    python experiments/merge_runs.py \
        --inputs results/office_home_s42/raw_runs.json results/office_home_s47/raw_runs.json \
        --output results/office_home/raw_runs.json
    python experiments/analyze_results.py --results-dir results/office_home

Records are de-duplicated by (method, seed). The script refuses to merge files whose
benchmark or PSO budget differ, so runs with different settings are never mixed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge multi-session result files.")
    parser.add_argument("--inputs", nargs="+", required=True, help="raw_runs.json / ablations.json files to merge.")
    parser.add_argument("--output", required=True, help="Merged output file.")
    args = parser.parse_args()

    blobs = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.inputs]
    base = blobs[0]
    for path, blob in zip(args.inputs[1:], blobs[1:]):
        for key in ("benchmark", "pso_config"):
            if key in base and blob.get(key) != base.get(key):
                raise SystemExit(f"Refusing to merge: '{key}' differs in {path}:\n  {blob.get(key)}\n  vs {base.get(key)}")

    merged, seen = [], set()
    for path, blob in zip(args.inputs, blobs):
        for rec in blob["records"]:
            key = (rec["method"], rec["seed"])
            if key in seen:
                print(f"  duplicate skipped: {key} from {path}")
                continue
            seen.add(key)
            merged.append(rec)

    seeds = sorted({r["seed"] for r in merged})
    out = dict(base)
    out["records"] = merged
    out["seeds"] = seeds
    out["runs"] = len(seeds)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out, indent=2), encoding="utf-8")

    per_method = {}
    for r in merged:
        per_method[r["method"]] = per_method.get(r["method"], 0) + 1
    print(f"Merged {len(args.inputs)} files -> {args.output}")
    print(f"Seeds ({len(seeds)}): {seeds[0]}..{seeds[-1]}")
    for m, n in per_method.items():
        print(f"  {m:<28s} {n} runs")


if __name__ == "__main__":
    main()
