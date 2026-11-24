# -*- coding: utf-8 -*-
"""
Created on Tue Jul 21 12:04:38 2026

@author: juliarudlang
"""

#%% Paths - set these two folders before running (see README.md)
from pathlib import Path
DATA_DIR = Path(r"C:\path\to\input_data")   # the data/ folder of the repository (all data are read from here)
OUT_DIR  = Path(r"C:\path\to\results")      # results and figures are written here
for _sub in ["Check", "Figures"] + [f"CC{i}" for i in range(1, 9)]:   # figure folders
    (OUT_DIR / _sub).mkdir(parents=True, exist_ok=True)


#%% take 2
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import textwrap
from matplotlib.colors import to_rgb
from matplotlib.patches import Rectangle

# NOTE: CC8 added. Re-run this concat so shap_summary_all_regions.csv is
# regenerated WITH CC8 before running PART 3 - PART 3 reads the combined file.
region_order = ["CC1", "CC2", "CC3", "CC4", "CC5", "CC6", "CC7", "CC8"]
base = rf"{OUT_DIR}"

all_shap = pd.concat([
    pd.read_csv(rf"{DATA_DIR}/shap_summary_{r}.csv") for r in region_order
], ignore_index=True)

all_shap.to_csv(rf"{OUT_DIR}/shap_summary_all_regions.csv", index=False)

#%% ============================================================
# PART 3 - the heatmap itself
# ================================================================


all_shap = pd.read_csv(rf"{DATA_DIR}/shap_summary_all_regions.csv")

region_order = ["CC1", "CC2", "CC3", "CC4", "CC5", "CC6", "CC7", "CC8"]

#%% ---- Font sizes (tweak here to scale text at once) ----
FS_YLABEL    = 10   # feature labels (left)
FS_XLABEL    = 8    # column HRT labels (bottom)
FS_HEADER    = 8    # region headers (top)
FS_LEG_CAT   = 10   # legend category labels
FS_LEG_SCALE = 9    # legend 0/0.5/1 ticks and caption

#%% ---- Region display: code (C1..C8) and optional climatic name ----
# Set HEADER_STYLE = "code" to show just C1, C2, ... on top, or "name" to show
# the climatic name with the code beneath it. Internal keys stay "CC.." so the
# CSV "region" values still match; only the printed text changes.
HEADER_STYLE = "name"   # "name" or "code"

region_names = {
    "CC1": "Cold Alpine",
    "CC2": "Cool maritime",
    "CC3": "Sub-arctic Nordic",
    "CC4": "Transitional temperate",                               # not named yet
    "CC5": "Humid continental",
    "CC6": "Warm temperate",
    "CC7": "Continental",
    "CC8": "Mediterranean",
}


def code_disp(region):
    """'CC1' -> 'C1' for display (keys stay CC so lookups keep working)."""
    return region.replace('CC', 'C')


def header_text(region, k):
    """Region header: code only, or wrapped climatic name + code beneath it.
    k = number of HRT columns in this block, used to wrap the name to width."""
    code = code_disp(region)
    name = region_names.get(region, "")
    if HEADER_STYLE == "name" and name:
        width = max(10, k * 7)               # ~chars per line, scaled to block width
        wrapped = textwrap.fill(name, width=width)
        return f"{wrapped}\n({code})"
    return code

# ---- feature -> LaTeX label (landscape features only, as actually used ----
# in the RF model - climate features removed)
feature_name_mapping =  {
    'LAI_parde_range': r"$V_{\mathrm{R(LAI_{Parde})}}$",
    'NDVI_parde_range': r"$V_{\mathrm{R(NDVI_{Parde})}}$",
    'LAI_variance': r"$V_{\mathrm{V(LAI)}}$", 'NDVI_variance': r"$V_{\mathrm{V(NDVI)}}$",
    'LAI_median': r"$V_{\mathrm{LAI}}$", 'NDVI_median': r"$V_{\mathrm{NDVI}}$",
    'fraction_treecover': r"$V_{\mathrm{F(TC)}}$", 'mean_Forest': r"$V_{\mathrm{F(Forest)}}$",
    'mean_Scrub': r"$V_{\mathrm{F(Shrub)}}$", 'mean_Open_natural_areas': r"$V_{\mathrm{F(Open)}}$",
    'mean_Wetlands': r"$V_{\mathrm{F(Wetland)}}$",
    'Irr_median': r"$A_{\mathrm{Irr}}$", 'reservoir_storage': r"$SW_{\mathrm{ResStorage}}$",
    'lakes_area_relative_to_catchA': r"$SW_{\mathrm{Lake_A}}$",
    'mean_Artifical_Surfaces': r"$A_{\mathrm{F(AS)}}$", 'mean_Agricultural_areas': r"$A_{\mathrm{F(Agri)}}$",
    'frac_sand_gravel': r"$S_{\mathrm{F(SG)}}$", 'frac_silt_clay': r"$S_{\mathrm{F(SC)}}$",
    'frac_organic_content_median': r"$S_{\mathrm{F(OC)}}$", 'soil_twac_median': r"$S_{\mathrm{TWAC}}$",
    'soil_bulk_density_median': r"$S_{\mathrm{SBD}}$", 'soil_root_depth_median': r"$S_{\mathrm{RD}}$",
    'Sandstones': r"$G_{\mathrm{F(SS)}}$", 'Mudstones': r"$G_{\mathrm{F(MS)}}$",
    'Carbonates': r"$G_{\mathrm{F(C)}}$", 'Other/lowperm': r"$G_{\mathrm{F(LP)}}$",
    'cont_high_perm': r"$G_{\mathrm{F(Perm_H)}}$", 'cont_medium_perm': r"$G_{\mathrm{F(Perm_M)}}$",
    'cont_low_perm': r"$G_{\mathrm{F(Perm_L)}}$", 'cont_verylow_perm': r"$G_{\mathrm{F(Perm_{VL})}}$",
    'bedrock_depth': r"$G_{\mathrm{BD}}$",
    'ele_mt_mean': r"$T_{\mathrm{Elev}}$", 'slp_dg_mean': r"$T_{\mathrm{Slp}}$",
    'flat_area_fra': r"$T_{\mathrm{F(A_F)}}$", 'steep_area_fra': r"$T_{\mathrm{F(A_S)}}$",
    'elon_ratio': r"$T_{\mathrm{ER}}$", 'strm_dens': r"$T_{\mathrm{DD}}$",
}

# ---- category: your actual 4-category color_map_cat scheme ----
category_colors = {
    "VL":  "#2E8B57",   # Vegetation & land cover (seasonal/dynamic)
    "VLS": "#A6D854",   # Vegetation & land cover (static)
    "SGT": "#8B4513",   # Soil, geology & topography
    "ASW": "#9EC1CF",   # Human influence
}

_VL = {"LAI_parde_range", "NDVI_parde_range", "LAI_variance", "NDVI_variance"}
_VLS = {"fraction_treecover", "mean_Forest", "mean_Scrub",
        "mean_Open_natural_areas", "mean_Wetlands", "LAI_median", "NDVI_median"}
_ASW = {"Irr_median", "reservoir_storage", "lakes_area_relative_to_catchA",
        "mean_Artifical_Surfaces", "mean_Agricultural_areas"}
# everything else in feature_name_mapping (soil / geology / topography) -> SGT

feature_category = {}
for feat in feature_name_mapping:
    if feat in _VL:
        feature_category[feat] = "VL"
    elif feat in _VLS:
        feature_category[feat] = "VLS"
    elif feat in _ASW:
        feature_category[feat] = "ASW"
    else:
        feature_category[feat] = "SGT"

missing = set(all_shap["feature"].unique()) - set(feature_category.keys())
if missing:
    print(f"{len(missing)} features in your SHAP output have no category assigned, e.g.: {sorted(missing)[:5]}")

# ---- intensity = ratio to that COLUMN's (single HRT's) own top feature ----
all_shap["column_id"] = all_shap["region"] + "-HRT" + all_shap["HRT"].astype(str)
col_max = all_shap.groupby("column_id")["mean_abs_shap"].transform("max")
all_shap["intensity"] = all_shap["mean_abs_shap"] / col_max
all_shap["category"] = all_shap["feature"].map(feature_category)


def blend_with_white(hex_color, intensity):
    base = np.array(mcolors.to_rgb(hex_color))
    return base * intensity + np.ones(3) * (1 - intensity)


# rows: every feature that has a category assigned, grouped by category
category_order = ["VL", "VLS", "SGT", "ASW"]
features = [f for f in all_shap["feature"].unique() if f in feature_category]
row_order = sorted(features, key=lambda f: (category_order.index(feature_category[f]), f))

# columns: region order, then HRT number within region
col_order = []
region_hrts = {}
for region in region_order:
    hrts = sorted(all_shap.loc[all_shap["region"] == region, "HRT"].unique())
    region_hrts[region] = hrts
    col_order += [f"{region}-HRT{h}" for h in hrts]

# bottom x labels: C1.H1, C1.H2, ... (region header above carries the region)
col_labels = []
for region in region_order:
    col_labels += [f"{code_disp(region)}.H{h+1}" for h in region_hrts[region]]

lookup = all_shap.set_index(["feature", "column_id"])

rgba = np.ones((len(row_order), len(col_order), 3))
for i, feat in enumerate(row_order):
    base_color = category_colors[feature_category[feat]]
    for j, col in enumerate(col_order):
        try:
            intensity = lookup.loc[(feat, col), "intensity"]
        except KeyError:
            intensity = 0.0   # feature missing for this region -> white
        rgba[i, j, :] = blend_with_white(base_color, intensity)

#%% ---- plot ----
fig, ax = plt.subplots(figsize=(0.35 * len(col_order) + 3, 0.22 * len(row_order) + 2))
ax.imshow(rgba, aspect="auto")

ax.set_yticks(range(len(row_order)))
ax.set_yticklabels([feature_name_mapping.get(f, f) for f in row_order], fontsize=FS_YLABEL)
ax.set_xticks(range(len(col_order)))
ax.set_xticklabels(col_labels, rotation=90, fontsize=FS_XLABEL)

# region headers, centered above each region's block of columns
pos = 0
for region in region_order:
    k = len(region_hrts[region])
    center = pos + (k - 1) / 2
    ax.text(center, -0.9, header_text(region, k), ha='center', va='bottom',
            fontsize=FS_HEADER, fontweight='bold', clip_on=False)
    pos += k

# vertical separators between regions
pos = 0
for region in region_order:
    pos += len(region_hrts[region])
    if pos < len(col_order):
        ax.axvline(pos - 0.5, color='black', linewidth=0.8)

# horizontal separators between feature categories
prev_cat = None
for i, feat in enumerate(row_order):
    cat = feature_category[feat]
    if prev_cat is not None and cat != prev_cat:
        ax.axhline(i - 0.5, color='black', linewidth=0.8)
    prev_cat = cat

# cell borders
ax.set_xticks(np.arange(-0.5, len(col_order), 1), minor=True)
ax.set_yticks(np.arange(-0.5, len(row_order), 1), minor=True)
ax.grid(which='minor', color='lightgray', linewidth=0.3)
ax.tick_params(which='minor', bottom=False, left=False)

# ============================================================
# Legend (lower-left): one gradient row per category, stacked flush
# (no vertical gaps). 0 / 0.5 / 1 scale marked on the bottom row. No frame.
# ============================================================
legend_ax = fig.add_axes([0.05, -0.32, 0.42, 0.26])   # left, bottom, width, height
legend_ax.set_xlim(0, 1)
legend_ax.set_ylim(0, 1)
legend_ax.set_xticks([])
legend_ax.set_yticks([])
legend_ax.patch.set_visible(False)                     # no background box
for spine in legend_ax.spines.values():
    spine.set_visible(False)                           # no black frame

category_labels = {
    "VL":  "Dynamic vegetation & landcover (VL)",
    "VLS": "Static vegetation & landcover (VLS)",
    "SGT": "Soil, geology & topography (SGT)",
    "ASW": "Anthropogenic & surface water (ASW)",
}

CAPTION = "Normalised relative SHAP importance (-)"

bar_h       = 0.15     # row height; rows touch (no vertical gap)
bar_w_total = 0.48     # full length of each gradient bar
label_x     = 0.02
bars_x      = 0.50
y_top       = 0.77     # y of the top gradient row

# intensity 0 (white) -> 1 (full colour), exactly as the heatmap cells are blended
_grad = np.linspace(0.0, 1.0, 256)

row_ys = []
for i, cat in enumerate(["VL", "VLS", "SGT", "ASW"]):
    y = y_top - i * bar_h        # pitch == bar_h -> flush, no white gap between rows
    row_ys.append(y)
    base = np.array(to_rgb(category_colors[cat]))
    strip = base[None, None, :] * _grad[None, :, None] + (1.0 - _grad[None, :, None])
    legend_ax.imshow(strip, extent=[bars_x, bars_x + bar_w_total, y, y + bar_h],
                     aspect="auto", zorder=2)
    legend_ax.add_patch(Rectangle((bars_x, y), bar_w_total, bar_h, fill=False,
                                   edgecolor="0.6", linewidth=0.5, zorder=3))
    legend_ax.text(label_x, y + bar_h / 2, category_labels[cat],
                   fontsize=FS_LEG_CAT, va="center", ha="left")

# imshow resets the view - restore it so the 0..1 layout holds
legend_ax.set_xlim(0, 1)
legend_ax.set_ylim(0, 1)
legend_ax.set_aspect("auto")

# 0 / 0.5 / 1 under the bottom bar - each column normalised 0..1
last_y = row_ys[-1]
for frac, lab in [(0.0, "0"), (0.5, "0.5"), (1.0, "1")]:
    legend_ax.text(bars_x + frac * bar_w_total, last_y - 0.03, lab,
                   fontsize=FS_LEG_SCALE, ha="center", va="top")
legend_ax.text(bars_x + bar_w_total / 2, last_y - 0.14, CAPTION,
               fontsize=FS_LEG_SCALE, ha="center", va="top")

plt.tight_layout()
plt.show()
fig.savefig(rf'{OUT_DIR}/Figures/shap_heatmap_all_regions.png',
            dpi=300, bbox_inches='tight')
