import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

if len(sys.argv) != 2:
    raise SystemExit("Usage: python make_fig2_seed_accuracy.py A3f_seed_stability.csv")
source = Path(sys.argv[1]).resolve()
out = Path(__file__).resolve().parents[1] / "figures"
out.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(source, dtype={"panel": str})
panels = ["510050", "510300", "510500", "588000", "588080"]
models = ["NN-FC", "NN-FC-m", "NN-FC-dd", "NN-FC-mdd"]
colors = {"NN-FC": "#377EB8", "NN-FC-m": "#FF7F00",
          "NN-FC-dd": "#4DAF4A", "NN-FC-mdd": "#984EA3"}
markers = {"NN-FC": "o", "NN-FC-m": "s", "NN-FC-dd": "^", "NN-FC-mdd": "D"}
seeds = [42, 202, 777]

plt.rcParams.update({"font.size": 8, "axes.titlesize": 9,
                     "axes.labelsize": 8, "xtick.labelsize": 8,
                     "ytick.labelsize": 8, "legend.fontsize": 7.5,
                     "axes.linewidth": 0.7, "savefig.dpi": 320})
fig, axs = plt.subplots(1, 5, figsize=(6.75, 2.35))
for ax, panel in zip(axs, panels):
    for model in models:
        z = (df[(df.panel == panel) & (df.model == model)]
             .set_index("wseed").reindex(seeds))
        ax.plot(range(3), z.rmse, marker=markers[model], ms=3.3, lw=1.1,
                color=colors[model], label=model)
        for x, value in enumerate(z.rmse):
            ax.annotate(f"{value:.4f}", (x, value), xytext=(0, 3),
                        textcoords="offset points", ha="center", fontsize=5.7,
                        color=colors[model])
    ax.set_title(panel, pad=4)
    ax.set_xticks(range(3), seeds)
    ax.grid(axis="y", alpha=0.22, lw=0.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="y", labelsize=7)
    if panel == "510050":
        ax.set_ylabel("Daily RMSE")
    if panel == "510500":
        ax.set_xlabel("Neural weight seed")
    ymin, ymax = ax.get_ylim()
    ax.set_ylim(ymin - 0.05 * (ymax - ymin), ymax + 0.12 * (ymax - ymin))

handles, labels = axs[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False,
           bbox_to_anchor=(0.5, 1.06))
fig.suptitle("Pricing accuracy across neural-network weight seeds",
             fontsize=10, fontweight="bold", y=1.15)
fig.tight_layout(w_pad=0.8, pad=0.65)
fig.savefig(out / "fig2_seed_accuracy.pdf", bbox_inches="tight")
fig.savefig(out / "fig2_seed_accuracy.png", bbox_inches="tight")
plt.close(fig)
print(out / "fig2_seed_accuracy.pdf")
