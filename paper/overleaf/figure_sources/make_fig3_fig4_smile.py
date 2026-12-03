import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

if len(sys.argv) != 2:
    raise SystemExit("Usage: python make_fig3_fig4_smile.py RESULT_DIRECTORY")
base = Path(sys.argv[1]).resolve()
out = Path(__file__).resolve().parents[1] / "figures"
out.mkdir(parents=True, exist_ok=True)
v5 = pd.read_csv(base / "V5_descriptor_summary.csv", dtype={"panel": str})
v5b = pd.read_csv(base / "V5b_seed_descriptor_stability.csv", dtype={"panel": str})
panels = ["510050", "510300", "510500", "588000", "588080"]
plt.rcParams.update({"font.size": 8, "axes.titlesize": 9,
                     "axes.labelsize": 8, "xtick.labelsize": 8,
                     "ytick.labelsize": 8, "legend.fontsize": 8,
                     "figure.dpi": 140, "savefig.dpi": 320,
                     "axes.linewidth": 0.7})

# Figure 3: directional sign agreement, majority-sign benchmark, and correlation.
models = ["GARCH", "Heston", "NN-FC-mdd"]
colors = {"GARCH": "#E41A1C", "Heston": "#FF7F00", "NN-FC-mdd": "#984EA3"}
short = {"GARCH": "G", "Heston": "H", "NN-FC-mdd": "N"}
rows = []
for panel in panels:
    for descriptor in ["RR", "SKEW"]:
        for model in models:
            s = v5[(v5.panel == panel) & (v5.bucket == "far") &
                   (v5.system == model) & (v5.descriptor == descriptor)].iloc[0]
            if model.startswith("NN"):
                b = v5b[(v5b.panel == panel) & (v5b.bucket == "far") &
                        (v5b.system == model) & (v5b.descriptor == descriptor)].iloc[0]
                sign, corr = b.sign_hit_mean, b.corr_mean
            else:
                sign, corr = s.sign_hit, s["corr"]
            rows.append({"panel": panel, "descriptor": descriptor, "model": model,
                         "sign": sign, "corr": corr, "base": s.sign_hit_base})
df = pd.DataFrame(rows)
fig, axs = plt.subplots(2, 5, figsize=(6.75, 4.35), sharey=True)
for j, panel in enumerate(panels):
    for i, descriptor in enumerate(["RR", "SKEW"]):
        ax = axs[i, j]
        z = df[(df.panel == panel) & (df.descriptor == descriptor)].set_index("model").loc[models]
        x = np.arange(3)
        ax.bar(x, z.sign, width=0.62, color=[colors[m] for m in models], alpha=0.88)
        ax.scatter(x, z.base, marker="D", s=20, facecolors="white",
                   edgecolors="black", linewidths=0.8, zorder=4)
        ax.set_xticks(x, [f"{short[m]}\n{z.loc[m, 'corr']:.2f}" for m in models], fontsize=8)
        ax.set_ylim(0, 1.12)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
        ax.grid(axis="y", alpha=0.22, lw=0.5)
        ax.spines[["top", "right"]].set_visible(False)
        if i == 0:
            ax.set_title(panel, pad=4)
        if j == 0:
            ax.set_ylabel(("RR" if descriptor == "RR" else r"SKEW$_{ex}$") + "\nSign agreement")
        if i == 1 and j == 2:
            ax.set_xlabel("Model / daily correlation")
legend = [Line2D([0], [0], color=colors[m], lw=5,
                 label=f"{short[m]}: {m.replace('NN-FC-mdd', 'NN-mdd')}") for m in models]
legend.append(Line2D([0], [0], marker="D", color="black", markerfacecolor="white",
                     linestyle="None", markersize=4.5, label="Majority-sign benchmark"))
fig.legend(handles=legend, loc="upper center", ncol=4, frameon=False,
           bbox_to_anchor=(0.5, 1.035), fontsize=7.5, columnspacing=0.9)
fig.suptitle("Far-maturity smile direction across all five underlyings",
             fontsize=10, fontweight="bold", y=1.11)
fig.tight_layout(w_pad=0.65, h_pad=1.1, pad=0.65, rect=[0, 0, 1, 0.96])
fig.savefig(out / "fig3_smile_direction.pdf", bbox_inches="tight")
fig.savefig(out / "fig3_smile_direction.png", bbox_inches="tight")
plt.close(fig)

# Figure 4: maturity-resolved amplitude ratios for all four neural input variants.
path_models = ["NN-FC", "NN-FC-m", "NN-FC-dd", "NN-FC-mdd"]
model_colors = {"NN-FC": "#377EB8", "NN-FC-m": "#FF7F00",
                "NN-FC-dd": "#4DAF4A", "NN-FC-mdd": "#984EA3"}
markers = {"NN-FC": "o", "NN-FC-m": "s", "NN-FC-dd": "^", "NN-FC-mdd": "D"}
buckets = ["near", "next", "far"]
path = v5b[(v5b.panel.isin(panels)) & (v5b.system.isin(path_models)) &
           (v5b.descriptor == "SKEW")].copy()
fig, axs = plt.subplots(1, 5, figsize=(6.75, 2.45))
for ax, panel in zip(axs, panels):
    for model in path_models:
        z = path[(path.panel == panel) & (path.system == model)].set_index("bucket").reindex(buckets)
        ax.errorbar(range(3), z.amp_ratio_mean, yerr=z.amp_ratio_sd,
                    marker=markers[model], ms=3.5, lw=1.2, capsize=2,
                    capthick=0.7, color=model_colors[model], label=model)
    ax.axhline(1, color="#333333", ls="--", lw=0.8)
    ax.set_title(panel, pad=4)
    ax.set_xticks(range(3), ["Near", "Next", "Far"])
    ax.grid(axis="y", alpha=0.22, lw=0.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="y", labelsize=7)
    if panel == "510050":
        ax.set_ylabel(r"SKEW$_{ex}$ amplitude ratio")
    if panel == "510500":
        ax.set_xlabel("Maturity bucket")
handles, labels = axs[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False,
           bbox_to_anchor=(0.5, 1.055), fontsize=7.5)
fig.suptitle("Path-state variants and SKEW$_{ex}$ amplitude across maturities",
             fontsize=10, fontweight="bold", y=1.16)
fig.tight_layout(w_pad=0.8, pad=0.65)
fig.savefig(out / "fig4_path_states.pdf", bbox_inches="tight")
fig.savefig(out / "fig4_path_states.png", bbox_inches="tight")
plt.close(fig)
print(out / "fig3_smile_direction.pdf")
print(out / "fig4_path_states.pdf")
