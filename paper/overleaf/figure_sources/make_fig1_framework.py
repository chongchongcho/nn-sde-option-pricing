from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 8.2,
    "font.family": "DejaVu Sans",
    "figure.dpi": 160,
    "savefig.dpi": 320,
})

fig, ax = plt.subplots(figsize=(6.75, 4.0))
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis("off")

palette = {
    "ink": "#263238",
    "line": "#63747C",
    "blue": "#E8F1F5",
    "green": "#EAF3EC",
    "sand": "#F6F0E4",
    "lavender": "#F0EBF4",
}


def box(x, y, w, h, text, face, fontsize=8.0):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.008,rounding_size=0.008",
        linewidth=0.8, edgecolor=palette["line"], facecolor=face,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            color=palette["ink"], fontsize=fontsize, linespacing=1.25)
    return patch


def arrow(x1, y1, x2, y2, rad=0.0):
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=8,
        linewidth=0.8, color=palette["line"],
        connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2,
    ))

ax.text(0.5, 0.975,
        "Single-source path-functional volatility: theory-to-evidence map",
        ha="center", va="top", fontsize=10.2, fontweight="bold",
        color=palette["ink"])

box(0.035, 0.72, 0.25, 0.15,
    "Historical price path\n63-day returns, $m$, $dd$", palette["blue"])
box(0.375, 0.72, 0.25, 0.15,
    "Neural volatility\n$\\sigma=NN(\\mathrm{state})$", palette["green"])
box(0.715, 0.72, 0.25, 0.15,
    "Common-path Monte Carlo\nRisk-neutral option prices", palette["blue"])
arrow(0.285, 0.795, 0.375, 0.795)
arrow(0.625, 0.795, 0.715, 0.795)

box(0.055, 0.46, 0.34, 0.16,
    "Term A: drift accumulation\n$m$ and $dd$ as path coordinates\nMaturity-pattern diagnostics",
    palette["sand"], fontsize=7.8)
box(0.605, 0.46, 0.34, 0.16,
    "Term B: instantaneous covariation\nEndogenous response covariance\nNo separate identifying proof",
    palette["sand"], fontsize=7.8)
arrow(0.16, 0.72, 0.20, 0.62)
arrow(0.84, 0.72, 0.80, 0.62)

ax.text(0.5, 0.385, "Unified empirical evaluation", ha="center", va="center",
        fontsize=8.4, fontweight="bold", color=palette["ink"])
arrow(0.5, 0.72, 0.5, 0.405)

box(0.025, 0.09, 0.29, 0.19,
    "Pricing accuracy\nDaily RMSE; paired tests\nSeed-marginalized levels",
    palette["lavender"], fontsize=7.8)
box(0.355, 0.09, 0.29, 0.19,
    "Smile shape\nRR, BF, SLOPE, SKEW$_{ex}$\nSign, amplitude, correlation",
    palette["lavender"], fontsize=7.8)
box(0.685, 0.09, 0.29, 0.19,
    "Raw-price diagnostics\nFixed-maturity convexity\nSimulated-forward lower bound",
    palette["lavender"], fontsize=7.8)
arrow(0.45, 0.365, 0.17, 0.28, rad=0.08)
arrow(0.5, 0.365, 0.5, 0.28)
arrow(0.55, 0.365, 0.83, 0.28, rad=-0.08)

fig.savefig(OUT / "fig1_framework.pdf", bbox_inches="tight", pad_inches=0.03)
fig.savefig(OUT / "fig1_framework.png", bbox_inches="tight", pad_inches=0.03)
plt.close(fig)
print(OUT / "fig1_framework.pdf")
