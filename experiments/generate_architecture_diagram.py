"""Draws the system architecture figure (Fig. 2) as PDF, PNG and SVG."""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


def draw_box(ax, x, y, w, h, text, fc="#F4F7FB", ec="#2B4C7E", lw=1.6, fontsize=8.8, bold=False):
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.03,rounding_size=0.06",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight="bold" if bold else "normal",
        color="#1B2430",
        linespacing=1.32,
    )


def draw_arrow(ax, x1, y1, x2, y2, label="", rad=0.0, color="#2B4C7E", lx=0.0, ly=0.0):
    arrow = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>,head_length=6,head_width=3.5",
        connectionstyle=f"arc3,rad={rad}",
        linewidth=1.5,
        color=color,
    )
    ax.add_patch(arrow)
    if label:
        ax.text(
            (x1 + x2) / 2 + lx,
            (y1 + y2) / 2 + ly,
            label,
            fontsize=8.0,
            color=color,
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85),
        )


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    fig_dir = root / "report" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(11.6, 5.6))
    ax.set_xlim(0, 11.6)
    ax.set_ylim(0, 5.6)
    ax.axis("off")

    # Stage 1: Source Initialization
    draw_box(
        ax, 0.25, 3.85, 2.35, 1.15,
        "Source Domain $D_0$\n(Labeled Images)\nSupervised Adapter $\\Phi_0$",
        fc="#E8F1FA", ec="#1D4E89", bold=True,
    )
    draw_box(
        ax, 0.25, 2.05, 2.35, 1.25,
        "Frozen ImageNet ResNet-50 $f_{\\theta_0}$\n+ Compact Source Stats\n$(\\mu_0, \\Sigma_0,\\ \\{(z_c^0, p_c^0)\\})$",
        fc="#EEF5EC", ec="#2E6F40",
    )
    draw_arrow(ax, 1.42, 3.82, 1.42, 3.35)

    # Stage 2: Incoming Domain Stream
    draw_box(
        ax, 3.15, 3.85, 2.25, 1.15,
        "Unlabeled Target $D_t$\n(65% adapt / 15% val / 20% test)\nSequential Stream $t=1..T$",
        fc="#FFF6E5", ec="#B76E00", bold=True,
    )
    draw_arrow(ax, 2.63, 2.75, 3.12, 4.35, label="Extract\nFeatures", lx=-0.12, ly=0.05)

    # Stage 3: PSO Optimization Loop Box
    loop_bg = FancyBboxPatch(
        (5.85, 1.55),
        5.45,
        3.85,
        boxstyle="round,pad=0.05,rounding_size=0.08",
        facecolor="#F9FAFC",
        edgecolor="#5A6B82",
        linestyle="--",
        linewidth=1.3,
    )
    ax.add_patch(loop_bg)
    ax.text(
        8.58, 5.18,
        "Per-Domain Derivative-Free PSO Search ($K$ iterations $\\times$ $P$ particles)",
        fontsize=9.3, fontweight="bold", ha="center", va="center", color="#2B4C7E",
    )

    draw_box(
        ax, 6.10, 3.70, 2.25, 1.10,
        "Swarm Particles $\\mathbf{w}_i$\n$(\\lambda_{coral}, \\lambda_{ent}, \\lambda_{div}, \\lambda_{forget})$",
        fc="#EDE7F6", ec="#5E35B1",
    )
    draw_box(
        ax, 8.85, 3.70, 2.25, 1.10,
        "Short Adapter Update\n($E_{short}$ epochs on $D_t^{tr}$)\nCORAL + MEDM + Reg",
        fc="#E8F1FA", ec="#1D4E89",
    )
    draw_box(
        ax, 8.85, 1.80, 2.25, 1.15,
        "Label-Free Fitness $F(\\mathbf{w}_i)$\non $D_t^{val}$ (Zero Labels)\nMEDM + Scatter $-$ Drift",
        fc="#FCE8E6", ec="#B3261E", bold=True,
    )
    draw_box(
        ax, 6.10, 1.80, 2.25, 1.15,
        "Update $\\mathbf{p}_i^{best}$ & $\\mathbf{g}^*$\nVelocity & Boundary\nClamping",
        fc="#EDE7F6", ec="#5E35B1",
    )

    draw_arrow(ax, 5.43, 4.40, 6.07, 4.25)
    draw_arrow(ax, 8.38, 4.25, 8.82, 4.25)
    draw_arrow(ax, 9.97, 3.67, 9.97, 2.98)
    draw_arrow(ax, 8.82, 2.38, 8.38, 2.38)
    draw_arrow(ax, 7.22, 2.98, 7.22, 3.67, label="Next Iter", lx=-0.42)

    # Connect Source Stats to Final Update & PSO
    draw_arrow(
        ax, 1.42, 2.02, 3.12, 0.72,
        label="Source Anchor ($\\mu_0, \\Sigma_0,$ Protos) + $\\Phi_{t-1}$",
        rad=0.14, color="#2E6F40", lx=0.55, ly=-0.10,
    )

    # Stage 4: Final Continual Update
    draw_box(
        ax, 3.15, 0.22, 5.55, 0.95,
        "Final Continual Adapter Update ($\\Phi_t$) with Global-Best Weights $\\mathbf{g}^*$\nDual-Anchor Regularization Preserves Past Domains $\\rightarrow$ Pass $\\Phi_t$ to $D_{t+1}$",
        fc="#E6F4EA", ec="#1E7E34", bold=True, fontsize=8.6,
    )
    draw_arrow(ax, 7.22, 1.77, 6.75, 1.20, label="Best Weights $\\mathbf{g}^*$", lx=0.55, ly=0.05)

    plt.tight_layout()
    plt.savefig(fig_dir / "fig2_architecture.pdf")
    plt.savefig(fig_dir / "fig2_architecture.svg")
    plt.savefig(fig_dir / "fig2_architecture.png", dpi=240)
    plt.close()
    print(f"Saved architecture diagrams in {fig_dir}")


if __name__ == "__main__":
    main()
