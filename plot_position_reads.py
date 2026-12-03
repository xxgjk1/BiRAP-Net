"""Typeset Fig. 3 from the archived post-softmax head means."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
from matplotlib.ticker import FixedLocator
import numpy as np

root = Path(__file__).resolve().parent
plt.rcParams.update({"font.family": "STIXGeneral", "font.size": 8.5, "pdf.fonttype": 42,
                     "axes.linewidth": .45, "xtick.major.width": .45, "ytick.major.width": .45})
fig, axes = plt.subplots(2, 2, figsize=(3.22, 2.98))
fig.subplots_adjust(left=.16, right=.99, top=.91, bottom=.20, hspace=.40, wspace=.27)
with np.load(root / "evidence/figure3_weights.npz") as data:
    maps = {key: v * v.shape[1] for key, v in data.items()}
norm = PowerNorm(.52, 0, max(x.max() for x in maps.values()))
for row, (query, source, key) in enumerate([("Text", "Audio", "tm"), ("Audio", "Text", "am")]):
    for col, (mode, title) in enumerate([("bins", "Bins"), ("cross", "BiRAP-Net")]):
        ax = axes[row, col]
        matrix = maps[f"{mode}_{key}"]
        n = matrix.shape[0]
        im = ax.pcolormesh(np.arange(n+1)+.5, np.arange(n+1)+.5, matrix, shading="flat",
                           cmap="viridis", norm=norm, edgecolors="face", linewidth=.35, antialiased=False)
        ax.set_ylim(n+.5, .5)
        ax.set_aspect("equal")
        ticks = [1,2,3,4] if n==4 else [1,12,23]
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.tick_params(length=2, pad=1, labelsize=7.5)
        if col == 0:
            ax.set_ylabel(f"{query} query", labelpad=1)
        ax.set_xlabel(f"{source} source", labelpad=.7)
        if row == 0:
            ax.set_title(title, fontsize=9.5, pad=4)
bar = fig.colorbar(im, cax=fig.add_axes([.21,.072,.63,.035]), orientation="horizontal")
bar.locator = FixedLocator([0,1,2,4,8,11])
bar.update_ticks()
bar.ax.tick_params(length=2, pad=1, labelsize=7.5)
bar.set_label("Read weight relative to uniform", labelpad=0, fontsize=8)
(root / "figures").mkdir(exist_ok=True)
fig.savefig(root / "figures/position_reads_locked_checkpoints.pdf", bbox_inches="tight", pad_inches=.015)
