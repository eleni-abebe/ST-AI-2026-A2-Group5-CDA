"""Statistical analysis, paired t-tests, LaTeX tables, and publication plots.

Reads `raw_runs.json` (and `ablations.json` if present) from `--results-dir` and writes:
  * summary_table.csv / ablation_table.csv
  * summary_stats.json (machine-readable numbers quoted in the paper)
  * latex_tables.tex (both tables, for inspection)
  * plots/fig_domain_progression.{pdf,png}, plots/fig_pso_convergence.{pdf,png},
    plots/fig_ablation_bar.{pdf,png}
and, unless --no-export, copies the LaTeX tables and PDF plots into
`report/tables/<benchmark>_*.tex` and `report/figures/<benchmark>_*.pdf` so that
`report/Group5_CDA_Paper.tex` picks them up automatically on the next compile.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OURS_KEY = "SwarmCDA (Ours)"
FULL_ABL_KEY = "Full SwarmCDA"
PM = r"$\pm$"
DISPLAY = {"office_home": "Office-Home", "synthetic": "synthetic", "domainnet126": "DomainNet-126", "domainnet": "DomainNet"}


def signed(v: float) -> str:
    """LaTeX-friendly signed number with a real minus sign."""
    return f"+{v:.2f}" if v >= 0 else f"$-${abs(v):.2f}"


def mean_std_ci(vals: List[float]) -> Dict[str, float]:
    """Mean, sample std (ddof=1) and half-width of the two-sided 95% t-interval."""
    arr = np.asarray(vals, dtype=np.float64)
    n = len(arr)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    ci95 = float(stats.t.ppf(0.975, df=n - 1) * std / np.sqrt(n)) if n > 1 else 0.0
    return {"mean": mean, "std": std, "ci95": ci95, "n": n}


def paired_p(a: List[float], b: List[float]) -> float:
    """Two-sided paired t-test p-value (NaN if undefined, e.g. identical samples)."""
    if len(a) < 2 or len(a) != len(b):
        return float("nan")
    diff = np.asarray(a) - np.asarray(b)
    if np.allclose(diff, 0.0):
        return float("nan")
    return float(stats.ttest_rel(a, b).pvalue)


def fmt_p(p: float) -> str:
    if np.isnan(p):
        return "--"
    return "$<$0.001" if p < 1e-3 else f"{p:.3f}"


# Older result files labelled baselines with the PRISMA review's reference numbers.
LEGACY_NAMES = {"Sequential DANN [4]": "Sequential DANN", "EcoTTA-Style [18]": "EcoTTA-Style"}


def group_by_method(records: List[Dict[str, object]]) -> Dict[str, List[Dict[str, object]]]:
    out: Dict[str, List[Dict[str, object]]] = {}
    for rec in records:
        name = LEGACY_NAMES.get(str(rec["method"]), str(rec["method"]))
        out.setdefault(name, []).append(rec)
    for recs in out.values():
        recs.sort(key=lambda r: int(r["seed"]))  # guarantees seed-aligned pairing for t-tests
    return out


def summarize(by_method: Dict[str, List[Dict[str, object]]], ref_key: str) -> pd.DataFrame:
    ref = by_method.get(ref_key, [])
    ref_final = [r["final_avg_acc"] for r in ref]
    ref_online = [r["online_acc"] for r in ref]
    ref_seeds = [r["seed"] for r in ref]
    rows = []
    for method, recs in by_method.items():
        s = {k: mean_std_ci([r[k] for r in recs]) for k in ("online_acc", "final_avg_acc", "bwt", "mean_adapt_time_sec")}
        if method == ref_key or [r["seed"] for r in recs] != ref_seeds:
            p_final = p_online = float("nan")
        else:
            p_final = paired_p(ref_final, [r["final_avg_acc"] for r in recs])
            p_online = paired_p(ref_online, [r["online_acc"] for r in recs])
        rows.append(
            {
                "Method": method,
                "n_seeds": s["final_avg_acc"]["n"],
                "online_mean": s["online_acc"]["mean"],
                "online_std": s["online_acc"]["std"],
                "final_mean": s["final_avg_acc"]["mean"],
                "final_std": s["final_avg_acc"]["std"],
                "final_ci95": s["final_avg_acc"]["ci95"],
                "bwt_mean": s["bwt"]["mean"],
                "bwt_std": s["bwt"]["std"],
                "latency_mean": s["mean_adapt_time_sec"]["mean"],
                "latency_std": s["mean_adapt_time_sec"]["std"],
                "p_final": p_final,
                "p_online": p_online,
            }
        )
    return pd.DataFrame(rows)


def fitness_validity(ours_recs: List[Dict[str, object]]) -> Dict[str, float]:
    """Correlation of the label-free fitness with oracle target-val accuracy (RQ3).

    Reports the pooled Pearson r (inflated by differences between domains) and the mean
    Spearman rho within each (seed, domain) search, which is what PSO relies on.
    """
    fits, oracles, rhos, regrets = [], [], [], []
    for r in ours_recs:
        for h in r.get("pso_histories", []):
            ev = [e for e in h["evaluations"] if "oracle_val_acc" in e]
            if len(ev) < 3:
                continue
            f = np.array([e["fitness"] for e in ev])
            o = np.array([e["oracle_val_acc"] for e in ev])
            fits.extend(f.tolist())
            oracles.extend(o.tolist())
            if np.std(f) > 0 and np.std(o) > 0:
                rhos.append(float(stats.spearmanr(f, o).statistic))
            regrets.append(float(o.max() - o[int(np.argmax(f))]))  # oracle acc lost by trusting F
    if len(fits) < 3:
        return {}
    pr, pp = stats.pearsonr(fits, oracles)
    rho = np.asarray(rhos)
    return {
        "pooled_pearson_r": float(pr),
        "pooled_pearson_p": float(pp),
        "n_evaluations": len(fits),
        "within_spearman_mean": float(np.mean(rho)) if rho.size else float("nan"),
        "within_spearman_std": float(np.std(rho, ddof=1)) if rho.size > 1 else 0.0,
        "within_spearman_min": float(np.min(rho)) if rho.size else float("nan"),
        "within_spearman_max": float(np.max(rho)) if rho.size else float("nan"),
        "n_searches": int(rho.size),
        "mean_selection_regret_pp": float(np.mean(regrets)) if regrets else float("nan"),
    }


def plot_progression(by_method, benchmark: str, plots_dir: Path) -> None:
    plt.figure(figsize=(7.5, 4.5))
    dom_names: List[str] = []
    for method, recs in by_method.items():
        dom_names = list(recs[0]["domain_names"])
        mats = np.array([r["acc_matrix"] for r in recs])  # (runs, T+1, T+1)
        seen = np.array([mats[:, t, : t + 1].mean(axis=1) for t in range(len(dom_names))])  # (T+1, runs)
        means = seen.mean(axis=1)
        stds = seen.std(axis=1, ddof=1) if seen.shape[1] > 1 else np.zeros_like(means)
        x = np.arange(len(dom_names))
        is_ours = method == OURS_KEY
        plt.plot(x, means, marker="o" if is_ours else "s", linewidth=2.6 if is_ours else 1.5, label=method)
        plt.fill_between(x, means - stds, means + stds, alpha=0.12)
    plt.xticks(np.arange(len(dom_names)), dom_names, rotation=15)
    plt.xlabel("Sequential adaptation step (newly arrived domain)")
    plt.ylabel("Mean accuracy over domains seen so far (%)")
    plt.title(f"Sequential accuracy and retention ({DISPLAY.get(benchmark, benchmark)}); band = $\\pm$1 std over seeds")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend(fontsize=8, loc="lower left")
    plt.tight_layout()
    plt.savefig(plots_dir / "fig_domain_progression.pdf")
    plt.savefig(plots_dir / "fig_domain_progression.png", dpi=220)
    plt.close()


def plot_pso(ours_recs, validity: Dict[str, float], plots_dir: Path) -> bool:
    best_curves, mean_curves = [], []
    by_dom: Dict[str, List[tuple]] = {}
    for r in ours_recs:
        names = list(r.get("domain_names", []))[1:]
        for t, h in enumerate(r.get("pso_histories", [])):
            best_curves.append(h["history_best"])
            mean_curves.append(h["history_mean"])
            dom = names[t] if t < len(names) else f"D{t + 1}"
            for ev in h["evaluations"]:
                if "oracle_val_acc" in ev:
                    by_dom.setdefault(dom, []).append((ev["fitness"], ev["oracle_val_acc"]))
    if not best_curves:
        return False
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.0))
    best_arr, mean_arr = np.array(best_curves), np.array(mean_curves)
    iters = np.arange(1, best_arr.shape[1] + 1)
    axes[0].plot(iters, best_arr.mean(axis=0), "o-", lw=2.2, label="Global-best fitness")
    axes[0].plot(iters, mean_arr.mean(axis=0), "s--", lw=1.6, label="Swarm-mean fitness")
    axes[0].set_xlabel("PSO iteration")
    axes[0].set_ylabel("Label-free fitness F(w)")
    axes[0].set_title(f"PSO convergence (mean of {len(best_curves)} searches)")
    axes[0].set_xticks(iters)
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend()
    if by_dom:
        all_f = np.array([p[0] for v in by_dom.values() for p in v])
        all_o = np.array([p[1] for v in by_dom.values() for p in v])
        for dom, pts in by_dom.items():
            arr = np.array(pts)
            axes[1].scatter(arr[:, 0], arr[:, 1], alpha=0.4, s=14, edgecolors="none", label=f"target: {dom}")
        pad = 0.05 * (all_o.max() - all_o.min() + 1e-9)
        axes[1].set_ylim(all_o.min() - pad, all_o.max() + pad)
        axes[1].set_xlabel("Label-free fitness F(w)")
        axes[1].set_ylabel("Oracle target-val accuracy (%)")
        axes[1].set_title(
            f"Pooled r = {validity['pooled_pearson_r']:.2f}; "
            f"within-search $\\rho$ = {validity['within_spearman_mean']:.2f}"
        )
        axes[1].legend(fontsize=7.5, loc="lower right")
        axes[1].grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(plots_dir / "fig_pso_convergence.pdf")
    plt.savefig(plots_dir / "fig_pso_convergence.png", dpi=220)
    plt.close()
    return True


def plot_ablation(df: pd.DataFrame, benchmark: str, plots_dir: Path) -> None:
    plt.figure(figsize=(8.0, 4.6))
    y_pos = np.arange(len(df))
    plt.barh(y_pos, df["final_mean"], xerr=df["final_std"], capsize=3, alpha=0.88)
    plt.yticks(y_pos, df["Method"], fontsize=8.5)
    plt.gca().invert_yaxis()
    plt.xlabel("Final average accuracy over all domains (%)")
    plt.axvline(float(df.loc[df.Method == FULL_ABL_KEY, "final_mean"].iloc[0]), color="black", linestyle="--", linewidth=1)
    plt.title(f"Ablation study ({DISPLAY.get(benchmark, benchmark)}); error bar = $\\pm$1 std; dashed = Full")
    plt.grid(True, axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(plots_dir / "fig_ablation_bar.pdf")
    plt.savefig(plots_dir / "fig_ablation_bar.png", dpi=220)
    plt.close()


def tex_escape(s: str) -> str:
    return s.replace("&", r"\&").replace("_", r"\_").replace("%", r"\%")


def main_table_tex(df: pd.DataFrame, benchmark: str, n_seeds: int) -> str:
    bench_tex = DISPLAY.get(benchmark, tex_escape(benchmark))
    best = df["final_mean"].max()
    lines = [
        "% Auto-generated by experiments/analyze_results.py -- do not edit by hand.",
        "\\begin{table*}[t]",
        "\\centering",
        f"\\caption{{Continual adaptation results on the {bench_tex} stream "
        f"(mean $\\pm$ std over {n_seeds} seeds; CI$_{{95}}$ = half-width of the 95\\% $t$-interval of Final Avg.). "
        "$p$ = two-sided paired $t$-test against SwarmCDA on Final Avg. Latency = wall-clock adaptation time per incoming domain. "
        "Best Final Avg. in bold. Answers RQ1--RQ3.}",
        f"\\label{{tab:main_{benchmark}}}",
        "\\small",
        "\\begin{tabular}{lcccccc}",
        "\\toprule",
        "Method & Online Acc. (\\%) & Final Avg. (\\%) & CI$_{95}$ & BWT (pp) & Latency (s/domain) & $p$ (Final) \\\\",
        "\\midrule",
    ]
    for _, r in df.iterrows():
        final = f"{r.final_mean:.2f} {PM} {r.final_std:.2f}"
        if np.isclose(r.final_mean, best):
            final = f"\\textbf{{{r.final_mean:.2f}}} {PM} {r.final_std:.2f}"
        name = tex_escape(str(r.Method))
        if r.Method == OURS_KEY:
            name = "\\textbf{SwarmCDA (Ours)}"
        lines.append(
            f"{name} & {r.online_mean:.2f} {PM} {r.online_std:.2f} & {final} & {PM}{r.final_ci95:.2f} & "
            f"{signed(r.bwt_mean)} {PM} {r.bwt_std:.2f} & {r.latency_mean:.2f} {PM} {r.latency_std:.2f} & {fmt_p(r.p_final)} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""]
    return "\n".join(lines)


def ablation_table_tex(df: pd.DataFrame, benchmark: str, n_seeds: int) -> str:
    bench_tex = DISPLAY.get(benchmark, tex_escape(benchmark))
    lines = [
        "% Auto-generated by experiments/analyze_results.py -- do not edit by hand.",
        "\\begin{table*}[t]",
        "\\centering",
        f"\\caption{{Ablation study on the {bench_tex} stream (mean $\\pm$ std over {n_seeds} seeds). "
        "$\\Delta$ = change in Final Avg. versus Full SwarmCDA; $p$ = paired $t$-test against Full SwarmCDA. Answers RQ4.}",
        f"\\label{{tab:ablation_{benchmark}}}",
        "\\small",
        "\\setlength{\\tabcolsep}{4.5pt}",
        "\\begin{tabular}{lcccccc}",
        "\\toprule",
        "Variant & Online Acc. (\\%) & Final Avg. (\\%) & $\\Delta$ (pp) & BWT (pp) & Latency (s/domain) & $p$ \\\\",
        "\\midrule",
    ]
    ref = df.loc[df.Method == FULL_ABL_KEY, "final_mean"]
    ref_val = float(ref.iloc[0]) if len(ref) else float("nan")
    for _, r in df.iterrows():
        delta = "--" if r.Method == FULL_ABL_KEY else signed(r.final_mean - ref_val)
        lines.append(
            f"{tex_escape(str(r.Method))} & {r.online_mean:.2f} {PM} {r.online_std:.2f} & "
            f"{r.final_mean:.2f} {PM} {r.final_std:.2f} & {delta} & {signed(r.bwt_mean)} {PM} {r.bwt_std:.2f} & "
            f"{r.latency_mean:.2f} {PM} {r.latency_std:.2f} & {fmt_p(r.p_final)} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""]
    return "\n".join(lines)


def per_domain_table(by_method) -> Dict[str, Dict[str, List[float]]]:
    """Final-row (after last step) and diagonal (just-adapted) accuracy per domain."""
    out = {}
    for m, recs in by_method.items():
        mats = np.array([r["acc_matrix"] for r in recs])
        out[m] = {
            "domains": list(recs[0]["domain_names"]),
            "final_row_mean": mats[:, -1, :].mean(axis=0).round(2).tolist(),
            "diag_mean": np.array([np.diag(x) for x in mats]).mean(axis=0).round(2).tolist(),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze SwarmCDA experiment logs.")
    parser.add_argument("--results-dir", type=str, required=True)
    parser.add_argument("--no-export", action="store_true", help="Do not copy tables/figures into report/.")
    args = parser.parse_args()

    res_dir = Path(args.results_dir)
    plots_dir = res_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    blob = json.loads((res_dir / "raw_runs.json").read_text(encoding="utf-8"))
    benchmark = str(blob["benchmark"])
    by_method = group_by_method(blob["records"])
    if OURS_KEY not in by_method:
        raise KeyError(f"'{OURS_KEY}' not found in raw_runs.json")
    n_seeds = len(by_method[OURS_KEY])

    main_df = summarize(by_method, OURS_KEY)
    main_df.to_csv(res_dir / "summary_table.csv", index=False)
    validity = fitness_validity(by_method[OURS_KEY])
    plot_progression(by_method, benchmark, plots_dir)
    has_pso_plot = plot_pso(by_method[OURS_KEY], validity, plots_dir)

    tex_main = main_table_tex(main_df, benchmark, n_seeds)
    tex_abl: Optional[str] = None
    abl_df: Optional[pd.DataFrame] = None
    abl_path = res_dir / "ablations.json"
    if abl_path.exists():
        abl_blob = json.loads(abl_path.read_text(encoding="utf-8"))
        by_var = group_by_method(abl_blob["records"])
        abl_df = summarize(by_var, FULL_ABL_KEY)
        abl_df.to_csv(res_dir / "ablation_table.csv", index=False)
        plot_ablation(abl_df, benchmark, plots_dir)
        tex_abl = ablation_table_tex(abl_df, benchmark, len(by_var.get(FULL_ABL_KEY, [])))

    (res_dir / "latex_tables.tex").write_text(tex_main + "\n" + (tex_abl or ""), encoding="utf-8")
    summary = {
        "benchmark": benchmark,
        "n_seeds": n_seeds,
        "device": blob.get("device"),
        "pso_config": blob.get("pso_config"),
        "train_config": blob.get("train_config"),
        "main": main_df.to_dict(orient="records"),
        "ablation": abl_df.to_dict(orient="records") if abl_df is not None else None,
        "fitness_validity": validity,
        "per_domain": per_domain_table(by_method),
    }
    (res_dir / "summary_stats.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if not args.no_export:
        tab_dir, fig_dir = ROOT / "report" / "tables", ROOT / "report" / "figures"
        tab_dir.mkdir(parents=True, exist_ok=True)
        fig_dir.mkdir(parents=True, exist_ok=True)
        (tab_dir / f"{benchmark}_main.tex").write_text(tex_main, encoding="utf-8")
        if tex_abl:
            (tab_dir / f"{benchmark}_ablation.tex").write_text(tex_abl, encoding="utf-8")
        names = ["fig_domain_progression"] + (["fig_pso_convergence"] if has_pso_plot else [])
        names += ["fig_ablation_bar"] if tex_abl else []
        for name in names:
            shutil.copy(plots_dir / f"{name}.pdf", fig_dir / f"{benchmark}_{name}.pdf")
        print(f"Exported tables to {tab_dir} and figures to {fig_dir}")

    cols = ["Method", "online_mean", "final_mean", "final_std", "final_ci95", "bwt_mean", "latency_mean", "p_final"]
    print("=== Summary Table ===")
    print(main_df[cols].round(4).to_string(index=False))
    if abl_df is not None:
        print("\n=== Ablation Table ===")
        print(abl_df[cols].round(4).to_string(index=False))
    print("\n=== Label-free fitness validity (RQ3) ===")
    print(json.dumps(validity, indent=2))


if __name__ == "__main__":
    main()
