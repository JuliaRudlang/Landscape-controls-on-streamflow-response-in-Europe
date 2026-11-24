# -*- coding: utf-8 -*-
"""
Created on Mon Jul 20 16:22:22 2026

@author: juliarudlang
"""

#%% Paths - set these two folders before running (see README.md)
from pathlib import Path
DATA_DIR = Path(r"C:\path\to\input_data")   # the data/ folder of the repository (all data are read from here)
OUT_DIR  = Path(r"C:\path\to\results")      # results and figures are written here
for _sub in ["Check", "Figures"] + [f"CC{i}" for i in range(1, 9)]:   # figure folders
    (OUT_DIR / _sub).mkdir(parents=True, exist_ok=True)


import cartopy
import cartopy.crs as ccrs
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.ticker import PercentFormatter
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

#%% ---- Font sizes (tweak here to scale all text at once) ----
FS_TITLE     = 10   # panel titles:  (a) C1 ...
FS_CBAR_TICK = 7    # colourbar numbers
FS_CBAR_LBL  = 7    # colourbar label:  C1.H ...
FS_HIST_TICK = 8    # histogram tick labels (x region codes, y counts, % axis)
FS_HIST_LBL  = 8    # histogram axis label:  n catchments

#%% ---- Marker settings ----
MARKER_SIZE = 3.5    # was 6 (area in pt^2; 2.5 is ~65% of the old diameter)
EDGE_COLOR  = 'white'  # thin white rim separates overlapping dots
EDGE_LW     = 0.08     # rim width in pt; set to 0 to switch the rim off
DRAW_ORDER  = 'largest_first'  # 'largest_first': largest HRT drawn first, so small HRTs end up on top (used for the paper figure)
                               # 'random': all catchments drawn in shuffled order, so no HRT systematically hides another
RANDOM_SEED = 42       # fixed seed -> identical figure every run

#%% ---- Config: per-region file, HRT label column, colour scheme, name ----
# "name" is the full climatic-region name shown in the panel title after the
# code (e.g. "Alpine cold"). Leave it "" to show just the code (C1, C2, ...).
# Fill them in whenever you're ready - no other change needed.
regions_cfg = {
    "CC1": {
        "hydro": rf"{DATA_DIR}/hrt_labels_CC1.csv",
        "hrt_col": "C_k3_remapped",
        "colors": ['#F5C8E2', '#D870B0', '#7A1F5C'],
        "name":  "Cold Alpine",
    },
    "CC2": {
        "hydro": rf"{DATA_DIR}/hrt_labels_CC2.csv",
        "hrt_col": "C_k4_remapped",
        "colors": ['#6BAED6', '#1f77b4', '#155A8A', '#0A3D5F'],
        "name": "Cool maritime",
    },
    "CC3": {
        "hydro": rf"{DATA_DIR}/hrt_labels_CC3.csv",
        "hrt_col": "C_k3_remapped",
        "colors": ['#E8D8E4', '#A07898', '#401830'],
        "name": "Sub-arctic Nordic",
    },
    "CC4": {
        "hydro": rf"{DATA_DIR}/hrt_labels_CC4.csv",
        "hrt_col": "C_k3_remapped",
        "colors": ['#A9E5DF', '#20B2AA', '#158078'],
        "name": "Transitional temperate",
    },
    "CC5": {
        "hydro": rf"{DATA_DIR}/hrt_labels_CC5.csv",
        "hrt_col": "C_k5_remapped",
        "colors": ['#EDB830', '#C88C10', '#A06808', '#704408', '#3C2004'],
        "name":  "Humid continental",
    },
    "CC6": {
        "hydro": rf"{DATA_DIR}/hrt_labels_CC6.csv",
        "hrt_col": "C_k5_remapped",
        "colors": ['#FFC68A', '#FF9E48', '#ff7f0e', '#E8580A', '#B8380A'],
        "name": "Warm temperate",
    },
    "CC7": {
        "hydro": rf"{DATA_DIR}/hrt_labels_CC7.csv",
        "hrt_col": "C_k4_remapped",
        "colors": ['#CFC6F6', '#ACA0EE', '#8878E0', '#3A2A8C'],
        "name": "Continental",
    },
    "CC8": {
        "hydro": rf"{DATA_DIR}/hrt_labels_CC8.csv",
        "hrt_col": "C_k3_remapped",
        "colors": ['#F2AEAE', '#C83030', '#601010'],
        "name": "Mediterranean",
    },
}

region_order = ["CC1", "CC2", "CC3", "CC4", "CC5", "CC6", "CC7", "CC8"]

def code_disp(region):
    """Internal key 'CC1' -> display code 'C1' (keys stay CC so file paths work)."""
    return region.replace('CC', 'C')


def panel_title(region):
    """'(x) C1'  or  '(x) C1 Alpine cold' once a name is filled in."""
    code = code_disp(region)
    name = regions_cfg[region].get("name", "")
    return f" {name} ({code})".strip() if name else code


region_data = {}
for region in region_order:
    cfg = regions_cfg[region]
    df = pd.read_csv(cfg["hydro"], encoding="utf-8")
    df.set_index("basin_id", inplace=True)
    df["HRT"] = df[cfg["hrt_col"]]
    region_data[region] = df

#%% ---- Figure: 3 x 3 grid = 8 maps (a-h) + stacked bar (i) ----
letters = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i']
n_rows, n_cols = 3, 3

fig = plt.figure(figsize=(12, 9), dpi=600)
gs = fig.add_gridspec(
    n_rows, n_cols,
    wspace=0.12, hspace=0.35,
    left=0.05, right=0.95, top=0.96, bottom=0.05,
)

for i, region in enumerate(region_order):
    row, col = divmod(i, n_cols)          # 8 maps fill cells 0..7, the 9th cell is the histogram
    ax = fig.add_subplot(gs[row, col], projection=ccrs.PlateCarree())

    df = region_data[region]
    colors = regions_cfg[region]["colors"]
    hrt_vals = sorted(df["HRT"].unique())
    k = len(hrt_vals)
    # map each HRT value -> colour by POSITION (works for 0- or 1-indexed labels)
    palette = {h: colors[j] for j, h in enumerate(hrt_vals)}

    ax.coastlines(linewidth=0.4)
    ax.add_feature(cartopy.feature.OCEAN, zorder=100,
                   facecolor='powderblue', alpha=0.2,
                   edgecolor='k', linewidth=0.0008)
    ax.set_xlim(-28, 35)
    ax.set_ylim(34, 72)

    if DRAW_ORDER == 'random':
        # one scatter call in shuffled order: where groups overlap, the visible
        # mix of colours reflects the actual mix of catchments
        rng = np.random.default_rng(RANDOM_SEED)
        d = df.iloc[rng.permutation(len(df))]
    elif DRAW_ORDER == 'largest_first':
        # largest group first, so small groups end up on top
        sizes = df["HRT"].map(df["HRT"].value_counts())
        d = df.assign(_n=sizes).sort_values("_n", ascending=False, kind="stable")
    else:
        raise ValueError("DRAW_ORDER must be 'largest_first' or 'random'")
    ax.scatter(d["lon_snap"], d["lat_snap"], c=d["HRT"].map(palette).tolist(),
               s=MARKER_SIZE, edgecolors=EDGE_COLOR, linewidths=EDGE_LW, zorder=101)
    ax.set_title(f"({letters[i]}) {panel_title(region)}", fontsize=FS_TITLE, pad=3, loc="left")

    # small horizontal colourbar per map (k varies: 3, 4 or 5)
    cmap_sr = ListedColormap(colors[:k])
    bounds = np.linspace(0, k, k + 1)
    norm = mpl.colors.BoundaryNorm(bounds, cmap_sr.N)
    sc = plt.cm.ScalarMappable(cmap=cmap_sr, norm=norm)

    cax = inset_axes(ax, width="100%", height="4%", loc='lower center',
                     bbox_to_anchor=(0.0, -0.1, 1, 1), bbox_transform=ax.transAxes)
    cbar = plt.colorbar(sc, cax=cax, orientation='horizontal')
    cbar.set_ticks(np.arange(0.5, k + 0.5, 1))
    cbar.set_ticklabels(np.arange(1, k + 1))
    cbar.ax.tick_params(labelsize=FS_CBAR_TICK)
    cbar.set_label(f'{code_disp(region)}.H', fontsize=FS_CBAR_LBL)
    for spine in cbar.ax.spines.values():
        spine.set_linewidth(0.4)

# =============================================================
# PANEL (i) (row 3, col 3): stacked bar - one bar per region,
# segments = that region's own HRT subgroups, same colours as the maps
# =============================================================
ax9 = fig.add_subplot(gs[n_rows - 1, n_cols - 1])

# shrink/shift so the left ylabel and the right % axis have room
pos = ax9.get_position()
ax9.set_position([
    pos.x0 + 0.04,
    pos.y0,
    pos.width * 0.80,
    pos.height,
])

x = np.arange(len(region_order))
max_k = max(len(regions_cfg[r]["colors"]) for r in region_order)
bottoms = np.zeros(len(region_order))
region_totals = [len(region_data[r]) for r in region_order]

for level in range(max_k):
    heights, colors_this_level = [], []
    for region in region_order:
        cfg = regions_cfg[region]
        hrt_vals = sorted(region_data[region]["HRT"].unique())
        if level < len(hrt_vals):
            count = (region_data[region]["HRT"] == hrt_vals[level]).sum()
            color = cfg["colors"][level]
        else:
            count, color = 0, 'none'   # region has fewer subgroups than max_k
        heights.append(count)
        colors_this_level.append(color)
    ax9.bar(x, heights, bottom=bottoms, color=colors_this_level,
            edgecolor='white', linewidth=0.4, width=0.65, zorder=3)
    bottoms += np.array(heights)

ax9.set_xticks(x)
ax9.set_xticklabels([code_disp(r) for r in region_order], fontsize=FS_HIST_TICK)
ax9.set_ylim(0, max(region_totals) * 1.08)      # adapts to the data (was hard-coded 1950)
ax9.set_ylabel('$n$ catchments', fontsize=FS_HIST_LBL)
ax9.tick_params(axis='y', labelsize=FS_HIST_TICK)
ax9.set_title(f"({letters[8]})", fontsize=FS_TITLE, pad=3, loc="left")
for spine in ax9.spines.values():
    spine.set_linewidth(0.5)

# secondary %-axis: % of ALL catchments across all 8 regions
total_all = sum(region_totals)

def counts_to_percent(c, total=total_all):
    return (c / total) * 100 if total else 0

def percent_to_counts(p, total=total_all):
    return p * total / 100

secax = ax9.secondary_yaxis('right', functions=(counts_to_percent, percent_to_counts))
secax.tick_params(axis='y', labelsize=FS_HIST_TICK)
secax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
for spine in secax.spines.values():
    spine.set_linewidth(0.4)

plt.show()

fig.savefig(rf'{OUT_DIR}/Figures/region_hrt_maps_stackedbar.png',dpi=600, bbox_inches='tight')


#%% ============================================================
# 4x2 PANEL FIGURE - per-region HRT subgroup maps (CC1-CC7)
# Panel 8 (row 4, col 2): stacked bar, one bar per region, showing
#   the distribution of catchments across that region's own HRT
#   subgroups (same colour scheme as the maps).
#
# Reuses regions_cfg / region_data from the previous figure's loading
# cell if you've already run it - if not, the loading loop is repeated
# here so this script is standalone.
# ================================================================


#%% ---- Font sizes (tweak here to scale all text at once) ----
FS_TITLE     = 10   # panel titles:  (a) C1 ...
FS_CBAR_TICK = 7    # colourbar numbers
FS_CBAR_LBL  = 7    # colourbar label:  C1.H ...
FS_HIST_TICK = 8    # histogram tick labels (x region codes, y counts, % axis)
FS_HIST_LBL  = 8    # histogram axis label:  n catchments

#%% ---- Config: per-region file, HRT label column, colour scheme, name ----
# "name" is the full climatic-region name shown in the panel title after the
# code (e.g. "Alpine cold"). Leave it "" to show just the code (C1, C2, ...).
# Fill them in whenever you're ready - no other change needed.
regions_cfg = {
    "CC1": {
        "hydro": rf"{DATA_DIR}/hrt_labels_CC1.csv",
        "hrt_col": "C_k3_remapped",
        "colors": ['#F5C8E2', '#D870B0', '#7A1F5C'],
        "name":  "Cold Alpine",
    },
    "CC2": {
        "hydro": rf"{DATA_DIR}/hrt_labels_CC2.csv",
        "hrt_col": "C_k4_remapped",
        "colors": ['#6BAED6', '#1f77b4', '#155A8A', '#0A3D5F'],
        "name": "Cool maritime",
    },
    "CC3": {
        "hydro": rf"{DATA_DIR}/hrt_labels_CC3.csv",
        "hrt_col": "C_k3_remapped",
        "colors": ['#E8D8E4', '#A07898', '#401830'],
        "name": "Sub-arctic Nordic",
    },
    "CC4": {
        "hydro": rf"{DATA_DIR}/hrt_labels_CC4.csv",
        "hrt_col": "C_k3_remapped",
        "colors": ['#A9E5DF', '#20B2AA', '#158078'],
        "name": "Transitional temperate",
    },
    "CC5": {
        "hydro": rf"{DATA_DIR}/hrt_labels_CC5.csv",
        "hrt_col": "C_k5_remapped",
        "colors": ['#EDB830', '#C88C10', '#A06808', '#704408', '#3C2004'],
        "name":  "Humid continental",
    },
    "CC6": {
        "hydro": rf"{DATA_DIR}/hrt_labels_CC6.csv",
        "hrt_col": "C_k5_remapped",
        "colors": ['#FFC68A', '#FF9E48', '#ff7f0e', '#E8580A', '#B8380A'],
        "name": "Warm temperate",
    },
    "CC7": {
        "hydro": rf"{DATA_DIR}/hrt_labels_CC7.csv",
        "hrt_col": "C_k4_remapped",
        "colors": ['#CFC6F6', '#ACA0EE', '#8878E0', '#3A2A8C'],
        "name": "Continental",
    },
    "CC8": {
        "hydro": rf"{DATA_DIR}/hrt_labels_CC8.csv",
        "hrt_col": "C_k3_remapped",
        "colors": ['#F2AEAE', '#C83030', '#601010'],
        "name": "Mediterranean",
    },
}

region_order = ["CC1", "CC2", "CC3", "CC4", "CC5", "CC6", "CC7", "CC8"]

def code_disp(region):
    """Internal key 'CC1' -> display code 'C1' (keys stay CC so file paths work)."""
    return region.replace('CC', 'C')


def panel_title(region):
    """'(x) C1'  or  '(x) C1 Alpine cold' once a name is filled in."""
    code = code_disp(region)
    name = regions_cfg[region].get("name", "")
    return f" {name} ({code})".strip() if name else code


region_data = {}
for region in region_order:
    cfg = regions_cfg[region]
    df = pd.read_csv(cfg["hydro"], encoding="utf-8")
    df.set_index("basin_id", inplace=True)
    df["HRT"] = df[cfg["hrt_col"]]
    region_data[region] = df

#%% ---- Figure: 3 x 3 grid = 8 maps (a-h) + stacked bar (i) ----
letters = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i']
n_rows, n_cols = 3, 3

fig = plt.figure(figsize=(12, 9), dpi=600)
gs = fig.add_gridspec(
    n_rows, n_cols,
    wspace=0.12, hspace=0.35,
    left=0.05, right=0.95, top=0.96, bottom=0.05,
)

for i, region in enumerate(region_order):
    row, col = divmod(i, n_cols)          # 8 maps fill cells 0..7, the 9th cell is the histogram
    ax = fig.add_subplot(gs[row, col], projection=ccrs.PlateCarree())

    df = region_data[region]
    colors = regions_cfg[region]["colors"]
    hrt_vals = sorted(df["HRT"].unique())
    k = len(hrt_vals)
    # map each HRT value -> colour by POSITION (works for 0- or 1-indexed labels)
    palette = {h: colors[j] for j, h in enumerate(hrt_vals)}

    ax.coastlines(linewidth=0.4)
    ax.add_feature(cartopy.feature.OCEAN, zorder=100,
                   facecolor='powderblue', alpha=0.2,
                   edgecolor='k', linewidth=0.0008)
    ax.set_xlim(-28, 35)
    ax.set_ylim(34, 72)

    # plot biggest groups first so small groups end up on top
    group_sizes = df["HRT"].value_counts()
    plot_order = group_sizes.sort_values(ascending=False).index
    for hrt in plot_order:
        subset = df[df["HRT"] == hrt]
        ax.scatter(subset["lon_snap"], subset["lat_snap"], color=palette[hrt],
                   s=6, edgecolors='face', linewidths=0.05, zorder=101)
    ax.set_title(f"({letters[i]}) {panel_title(region)}", fontsize=FS_TITLE, pad=3, loc="left")

    # small horizontal colourbar per map (k varies: 3, 4 or 5)
    cmap_sr = ListedColormap(colors[:k])
    bounds = np.linspace(0, k, k + 1)
    norm = mpl.colors.BoundaryNorm(bounds, cmap_sr.N)
    sc = plt.cm.ScalarMappable(cmap=cmap_sr, norm=norm)

    cax = inset_axes(ax, width="100%", height="4%", loc='lower center',
                     bbox_to_anchor=(0.0, -0.1, 1, 1), bbox_transform=ax.transAxes)
    cbar = plt.colorbar(sc, cax=cax, orientation='horizontal')
    cbar.set_ticks(np.arange(0.5, k + 0.5, 1))
    cbar.set_ticklabels(np.arange(1, k + 1))
    cbar.ax.tick_params(labelsize=FS_CBAR_TICK)
    cbar.set_label(f'{code_disp(region)}.H', fontsize=FS_CBAR_LBL)
    for spine in cbar.ax.spines.values():
        spine.set_linewidth(0.4)

# =============================================================
# PANEL (i) (row 3, col 3): stacked bar - one bar per region,
# segments = that region's own HRT subgroups, same colours as the maps
# =============================================================
ax9 = fig.add_subplot(gs[n_rows - 1, n_cols - 1])

# shrink/shift so the left ylabel and the right % axis have room
pos = ax9.get_position()
ax9.set_position([
    pos.x0 + 0.04,
    pos.y0,
    pos.width * 0.80,
    pos.height,
])

x = np.arange(len(region_order))
max_k = max(len(regions_cfg[r]["colors"]) for r in region_order)
bottoms = np.zeros(len(region_order))
region_totals = [len(region_data[r]) for r in region_order]

for level in range(max_k):
    heights, colors_this_level = [], []
    for region in region_order:
        cfg = regions_cfg[region]
        hrt_vals = sorted(region_data[region]["HRT"].unique())
        if level < len(hrt_vals):
            count = (region_data[region]["HRT"] == hrt_vals[level]).sum()
            color = cfg["colors"][level]
        else:
            count, color = 0, 'none'   # region has fewer subgroups than max_k
        heights.append(count)
        colors_this_level.append(color)
    ax9.bar(x, heights, bottom=bottoms, color=colors_this_level,
            edgecolor='white', linewidth=0.4, width=0.65, zorder=3)
    bottoms += np.array(heights)

ax9.set_xticks(x)
ax9.set_xticklabels([code_disp(r) for r in region_order], fontsize=FS_HIST_TICK)
ax9.set_ylim(0, max(region_totals) * 1.08)      # adapts to the data (was hard-coded 1950)
ax9.set_ylabel('$n$ catchments', fontsize=FS_HIST_LBL)
ax9.tick_params(axis='y', labelsize=FS_HIST_TICK)
ax9.set_title(f"({letters[8]})", fontsize=FS_TITLE, pad=3, loc="left")
for spine in ax9.spines.values():
    spine.set_linewidth(0.5)

# secondary %-axis: % of ALL catchments across all 8 regions
total_all = sum(region_totals)

def counts_to_percent(c, total=total_all):
    return (c / total) * 100 if total else 0

def percent_to_counts(p, total=total_all):
    return p * total / 100

secax = ax9.secondary_yaxis('right', functions=(counts_to_percent, percent_to_counts))
secax.tick_params(axis='y', labelsize=FS_HIST_TICK)
secax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
for spine in secax.spines.values():
    spine.set_linewidth(0.4)

plt.show()

fig.savefig(rf'{OUT_DIR}/Figures/region_hrt_maps_stackedbar.png',dpi=600, bbox_inches='tight')

#%% fig.savefig(rf'{OUT_DIR}/Figures/region_hrt_signatures.png', dpi=300, bbox_inches='tight')
