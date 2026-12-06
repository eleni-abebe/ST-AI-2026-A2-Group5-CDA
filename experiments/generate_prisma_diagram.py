"""Generate the PRISMA 2020 flow diagram (Fig. 1) from the Group-5 systematic review counts.

All counts come from the Group-5 PRISMA 2020 review (Scopus + IEEE Xplore, 2023-2026):
  Q1: Scopus 142, IEEE 94 | Q2: Scopus 56, IEEE 299 | Q3: Scopus 267, IEEE 271 | Q4: Scopus 154, IEEE 34
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

QUERIES = {"Q1": (142, 94), "Q2": (56, 299), "Q3": (267, 271), "Q4": (154, 34)}
REMOVED_BEFORE_SCREENING = 412
FULL_TEXT = 66
INCLUDED = 30


def box(ax, x, y, w, h, text, fc="#F4F7FB", ec="#2B4C7E", bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.05",
                                facecolor=fc, edgecolor=ec, linewidth=1.4))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.6,
            fontweight="bold" if bold else "normal", color="#1B2430", linespacing=1.35)


def arrow(ax, x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>,head_length=6,head_width=3.5",
                                 linewidth=1.4, color="#2B4C7E"))


def main() -> None:
    scopus = sum(v[0] for v in QUERIES.values())
    ieee = sum(v[1] for v in QUERIES.values())
    identified = scopus + ieee
    screened = identified - REMOVED_BEFORE_SCREENING
    excluded_screen = screened - FULL_TEXT
    excluded_full = FULL_TEXT - INCLUDED
    assert identified == 1317 and screened == 905

    fig, ax = plt.subplots(figsize=(8.6, 6.4))
    ax.set_xlim(0, 8.6)
    ax.set_ylim(0, 6.4)
    ax.axis("off")

    for y, label in [(5.25, "Identification"), (3.05, "Screening"), (0.55, "Included")]:
        ax.text(0.22, y, label, rotation=90, ha="center", va="center", fontsize=9.5,
                fontweight="bold", color="#2B4C7E")

    per_q = "; ".join(f"{q}: {s}+{i}" for q, (s, i) in QUERIES.items())
    box(ax, 0.55, 4.75, 4.1, 1.15,
        f"Records identified (2023-2026)\nScopus n = {scopus};  IEEE Xplore n = {ieee}\n"
        f"Total n = {identified:,}\n({per_q})", fc="#E8F1FA", bold=False)
    box(ax, 5.15, 4.95, 3.2, 0.75,
        f"Records removed before screening\n(duplicates / ineligible)  n = {REMOVED_BEFORE_SCREENING}", fc="#FCE8E6", ec="#B3261E")
    box(ax, 0.55, 3.35, 4.1, 0.75, f"Records screened (title & abstract)\nn = {screened}")
    box(ax, 5.15, 3.35, 3.2, 0.75, f"Records excluded\nn = {excluded_screen}", fc="#FCE8E6", ec="#B3261E")
    box(ax, 0.55, 1.95, 4.1, 0.75, f"Full-text articles assessed for eligibility\nn = {FULL_TEXT}")
    box(ax, 5.15, 1.95, 3.2, 0.75, f"Full-text articles excluded\nn = {excluded_full}", fc="#FCE8E6", ec="#B3261E")
    box(ax, 0.55, 0.15, 4.1, 0.8, f"Studies included in the synthesis\nn = {INCLUDED}", fc="#E6F4EA", ec="#1E7E34", bold=True)

    arrow(ax, 2.6, 4.72, 2.6, 4.13)
    arrow(ax, 4.68, 5.32, 5.12, 5.32)
    arrow(ax, 4.68, 3.72, 5.12, 3.72)
    arrow(ax, 2.6, 3.32, 2.6, 2.73)
    arrow(ax, 4.68, 2.32, 5.12, 2.32)
    arrow(ax, 2.6, 1.92, 2.6, 0.98)

    out = Path(__file__).resolve().parents[1] / "report" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out / "fig1_prisma_flow.pdf")
    plt.savefig(out / "fig1_prisma_flow.png", dpi=220)
    plt.close()
    print(f"Saved PRISMA flow diagram to {out}")


if __name__ == "__main__":
    main()
