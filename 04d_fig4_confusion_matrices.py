# -*- coding: utf-8 -*-
"""
Created on Fri Oct 16 15:41:35 2026

@author: juliarudlang
"""

#%% Paths - set these two folders before running (see README.md)
from pathlib import Path
DATA_DIR = Path(r"C:\path\to\input_data")   # the data/ folder of the repository (all data are read from here)
OUT_DIR  = Path(r"C:\path\to\results")      # results and figures are written here
for _sub in ["Check", "Figures"] + [f"CC{i}" for i in range(1, 9)]:   # figure folders
    (OUT_DIR / _sub).mkdir(parents=True, exist_ok=True)


import string
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

#%% ---- Regions: order, matrix colour, climate name ----
region_order = ["CC1", "CC2", "CC3", "CC4", "CC5", "CC6", "CC7", "CC8"]

region_colors = dict(zip(region_order, [
    "#D870B0", "#1f77b4", "#401830", "#20B2AA",
    "#EDB830", "#ff7f0e", "#8878E0", "#C83030",
]))

region_names = {
    "CC1": "Cold Alpine", "CC2": "Cool maritime", "CC3": "Sub-arctic Nordic",
    "CC4": "Transitional temperate", "CC5": "Humid continental", "CC6": "Warm temperate",
    "CC7": "Continental", "CC8": "Mediterranean",
}


def code_disp(region):
    return region.replace('CC', 'C')


def col_title(region):
    code = code_disp(region)
    name = region_names.get(region, "")
    return f"{name} ({code})" if name else code


#%% ---- Load the saved confusion-matrix data ----
# Each region's npz (from your save cell) holds cm_avg + cumulative_cm.
# This assumes each region saved into its OWN folder: CCx\cm_data\CCx_cm.npz.
# If instead you saved them all in one place (your snippet hard-coded
# CC8\cm_data), change the pattern below to that single folder.
def cm_npz_path(region):
    return rf"{DATA_DIR}/confusion_matrix_{region}.npz"


cm_data = {}
for region in region_order:
    d = np.load(cm_npz_path(region), allow_pickle=True)
    cm_data[region] = {
        "cm_avg": np.asarray(d["cm_avg"], dtype=float),
        "cumulative_cm": np.asarray(d["cumulative_cm"], dtype=float),
    }


#%% ---- Draw one region (matrix + baseline) into a given pair of axes ----
def draw_region(ax, ax_b, cm, cm_counts, color, title, axis_tag,
                show_bxlabel, show_btitle):
    k = cm.shape[0]
    cm_max = np.max(cm) if np.max(cm) > 0 else 1.0
    cm_norm = cm / cm_max

    cmap = LinearSegmentedColormap.from_list("m", ["white", color])
    ax.imshow(cm_norm, cmap=cmap, vmin=0, vmax=1)

    for (row, col), val in np.ndenumerate(cm):
        alpha = cm_norm[row, col]
        ax.add_patch(patches.Rectangle((col - 0.5, row - 0.5), 1, 1,
                                       linewidth=1, edgecolor="none",
                                       facecolor=color, alpha=alpha))
        ax.text(col, row, f"{val:.0f}", ha="center", va="center",
                fontsize=11, color="white" if alpha > 0.5 else "black")

    # diagonal highlight (correct predictions)
    for j in range(k):
        ax.add_patch(patches.Rectangle((j - 0.5, j - 0.5), 1, 1,
                                       linewidth=2, edgecolor='red', facecolor='none'))

    labels = [str(i) for i in range(1, k + 1)]
    ax.set_xticks(range(k))
    ax.set_yticks(range(k))
    ax.set_xticklabels(labels, size=11)
    ax.set_yticklabels(labels, size=11)
    ax.set_title(title, fontsize=11, loc='left')                 # not bold, smaller
    ax.set_xlabel(f'Predicted {axis_tag} (%)', fontsize=11)      # region-specific axis labels
    ax.set_ylabel(f'Actual {axis_tag} (%)', fontsize=11)

    # --- baseline (random-guess share per class), sitting tight to the matrix ---
    class_counts = np.sum(cm_counts, axis=1)
    total = np.sum(cm_counts)
    baseline = class_counts / total * 100 if total > 0 else class_counts * 0.0
    classes = np.arange(1, k + 1)

    ax_b.barh(classes, baseline, color='lightgrey', edgecolor='black')
    for y, val in zip(classes, baseline):
        ax_b.text(val + 1, y, f"{val:.0f}%", va='center', fontsize=9)
    ax_b.set_yticks(classes)
    ax_b.set_yticklabels([])        # rows align with the matrix, so no need to repeat 1..k
    ax_b.set_xlim(0, (baseline.max() * 1.35) if baseline.size and baseline.max() > 0 else 1)
    ax_b.invert_yaxis()
    ax_b.spines[['top', 'right']].set_visible(False)
    if show_btitle:
        ax_b.set_title("Random\nbaseline", fontsize=10)
    if show_bxlabel:
        ax_b.set_xlabel("Pred. (%)", fontsize=10)


#%% ---- Figure: 4 rows x 2 region-pairs; matrix + baseline nested tight ----
letters = list(string.ascii_lowercase)

fig = plt.figure(figsize=(16, 19))
# outer grid spaces the two region columns apart; inner grid keeps each
# matrix + its baseline snug together (small wspace)
outer = fig.add_gridspec(4, 2, wspace=0.08, hspace=0.42)

for i, region in enumerate(region_order):
    row, pair = divmod(i, 2)
    inner = outer[row, pair].subgridspec(1, 2, width_ratios=[4, 1], wspace=-0.35)
    ax = fig.add_subplot(inner[0, 0])
    ax_b = fig.add_subplot(inner[0, 1])

    draw_region(
        ax, ax_b,
        cm_data[region]["cm_avg"],
        cm_data[region]["cumulative_cm"],
        region_colors[region],
        f"({letters[i]}) {col_title(region)}",
        axis_tag=f"{code_disp(region)}.H",
        show_bxlabel=True,#(row == 3),     # baseline x label only on the bottom row
        show_btitle=(row == 0),      # baseline title once, on the top row
    )

fig.savefig(rf'{OUT_DIR}/Figures/confusion_matrices_all_regions.png',
            dpi=300, bbox_inches='tight')
plt.show()
