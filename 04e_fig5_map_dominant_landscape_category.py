# -*- coding: utf-8 -*-
"""
Created on Sun Jun  7 16:13:51 2026

@author: juliarudlang
"""

#%% Paths - set these two folders before running (see README.md)
from pathlib import Path
DATA_DIR = Path(r"C:\path\to\input_data")   # the data/ folder of the repository (all data are read from here)
OUT_DIR  = Path(r"C:\path\to\results")      # results and figures are written here
for _sub in ["Check", "Figures"] + [f"CC{i}" for i in range(1, 9)]:   # figure folders
    (OUT_DIR / _sub).mkdir(parents=True, exist_ok=True)



#%% Load in packages
import string
import warnings
import cartopy
import cartopy.crs as ccrs
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_hex, to_rgb, to_rgba
from matplotlib.patches import Rectangle
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
warnings.simplefilter(action='ignore', category=Warning)     # Module useful for taking out some unecessary warnings


#%% ---- Region config ----
# hydro paths + hrt_col updated to the versions used throughout this chat
# (same as the signatures / landscape figures), and CC8 added.
# NOTE: each "dom" file (CC*_dominant_category_v2.csv) must have been built
# from the SAME hrt labelling as its hydro hrt_col - i.e. its "hrt_group"
# values match C_k*_remapped here. Worth a quick check for CC5-CC8, whose
# clustering changed since the old June files.
regions = {
    "CC1": {
        "dom": rf"{DATA_DIR}/dominant_category_CC1.csv",
        "hydro": rf"{DATA_DIR}/hrt_labels_CC1.csv",
        "hrt_col": "C_k3_remapped",
    },
    "CC2": {
        "dom": rf"{DATA_DIR}/dominant_category_CC2.csv",
        "hydro": rf"{DATA_DIR}/hrt_labels_CC2.csv",
        "hrt_col": "C_k4_remapped",
    },
    "CC3": {
        "dom": rf"{DATA_DIR}/dominant_category_CC3.csv",
        "hydro": rf"{DATA_DIR}/hrt_labels_CC3.csv",
        "hrt_col": "C_k3_remapped",
    },
    "CC4": {
        "dom": rf"{DATA_DIR}/dominant_category_CC4.csv",
        "hydro": rf"{DATA_DIR}/hrt_labels_CC4.csv",
        "hrt_col": "C_k3_remapped",
    },
    "CC5": {
        "dom": rf"{DATA_DIR}/dominant_category_CC5.csv",
        "hydro": rf"{DATA_DIR}/hrt_labels_CC5.csv",
        "hrt_col": "C_k5_remapped",
    },
    "CC6": {
        "dom": rf"{DATA_DIR}/dominant_category_CC6.csv",
        "hydro": rf"{DATA_DIR}/hrt_labels_CC6.csv",
        "hrt_col": "C_k5_remapped",
    },
    "CC7": {
        "dom": rf"{DATA_DIR}/dominant_category_CC7.csv",
        "hydro": rf"{DATA_DIR}/hrt_labels_CC7.csv",
        "hrt_col": "C_k4_remapped",
    },
    "CC8": {
        "dom": rf"{DATA_DIR}/dominant_category_CC8.csv",
        "hydro": rf"{DATA_DIR}/hrt_labels_CC8.csv",
        "hrt_col": "C_k3_remapped",
    },
}

#%% ---- Build combined_df (unchanged logic) ----
all_regions_df = []
for region_name, cfg in regions.items():
    dom_df = pd.read_csv(cfg["dom"])
    hydro_df = pd.read_csv(cfg["hydro"], encoding="utf-8")
    hydro_df.set_index("basin_id", inplace=True)

    hydro_df["hrt_group"] = hydro_df[cfg["hrt_col"]]

    dom_df = dom_df[dom_df["climate_region"] == region_name]
    hrt_to_cat = dict(zip(dom_df["hrt_group"], dom_df["dominant_category"]))
    hrt_to_conf = dict(zip(dom_df["hrt_group"], dom_df["confidence"]))

    hydro_df["dominant_category"] = hydro_df["hrt_group"].map(hrt_to_cat)
    hydro_df["category_confidence"] = hydro_df["hrt_group"].map(hrt_to_conf)
    hydro_df["region"] = region_name
    hydro_df["basin_id"] = hydro_df.index

    all_regions_df.append(hydro_df[[
        "basin_id", "lon_snap", "lat_snap", "region",
        "hrt_group", "dominant_category", "category_confidence",
    ]])

combined_df = pd.concat(all_regions_df, ignore_index=True)


#%%
miss = combined_df[combined_df["dominant_category"].isna()]
print("rows with no dominant_category:", len(miss))
print(miss.groupby("region")["hrt_group"].unique())
#%% ---- Colour scheme + confidence blend (unchanged) ----
 
color_map_cat = [
    "#2E8B57",   # Vegetation & land cover (dynamic)
    "#A6D854",   # Vegetation & land cover (static)
    "#8B4513",   # Soil, geology & topography
    "#9EC1CF",   # Human influence
]
category_labels = {0: 'VL', 1: 'VLS', 2: 'SGT', 3: 'ASW'}
 
 
def make_rgba(row):
    base = to_rgba(color_map_cat[int(row['dominant_category'])])
    conf = row['category_confidence']
    r = base[0] * conf + 1.0 * (1 - conf)
    g = base[1] * conf + 1.0 * (1 - conf)
    b = base[2] * conf + 1.0 * (1 - conf)
    return (r, g, b, 1.0)
 
 
#%% ============================================================

# 3x3 PANEL FIGURE - dominant landscape category per HRT, per region
# Panels (a)-(h): CC1-CC8 (map + histogram inset); panel 9 = legend
# ================================================================
 
cat_order = [0, 1, 2, 3]
cat_names = [category_labels[c] for c in cat_order]
cat_hex = {c: color_map_cat[c] for c in cat_order}
 
region_order = ["CC1", "CC2", "CC3", "CC4", "CC5", "CC6", "CC7", "CC8"]
letters = list(string.ascii_lowercase)
 
# climate-region names for the panel titles (C4 unnamed for now)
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
 
 
def make_shades(hex_color, n=4):
    """Light -> dark shades used for the confidence legend."""
    base = np.array(to_rgb(hex_color))
    shades = []
    for i in range(n):
        conf = 0.35 + (i / (n - 1)) * 0.65
        blended = base * conf + np.ones(3) * (1 - conf)
        shades.append(to_hex(blended))
    return shades
 
 
# ---- inset size / font knobs (tweak here) ----
INSET_W, INSET_H = "13%", "27%"       # inset box size (fraction of each map); kept narrow
INSET_ANCHOR = (0.1, 0.13, 1, 1)     # lower-left corner; % axis on the left, box held left for room off Spain
FS_INSET_X = 6      # VL/VLS/SGT/ASW labels (rotated vertical so they fit the narrow box)
FS_INSET_Y = 7      # count (left) and % (right) tick labels
FS_INSET_LBL = 7    # the 'n' axis label
INSET_XROT = 90     # rotate category labels to avoid widening the box toward Spain
 
fig = plt.figure(figsize=(15, 12), dpi=600)
gs = fig.add_gridspec(3, 3, wspace=0.05, hspace=0.15)
 
for i, region_name in enumerate(region_order):
    row, col = divmod(i, 3)
    ax = fig.add_subplot(gs[row, col], projection=ccrs.PlateCarree())
 
    sub = combined_df[combined_df["region"] == region_name].copy()
    sub["color"] = sub.apply(make_rgba, axis=1)
 
    ax.coastlines(linewidth=0.4)
    ax.add_feature(cartopy.feature.OCEAN, zorder=100,
                   facecolor='powderblue', alpha=0.2,
                   edgecolor='k', linewidth=0.0008)
    ax.set_xlim(-28, 35)
    ax.set_ylim(34, 72)
 
    ax.scatter(sub["lon_snap"], sub["lat_snap"],
               c=list(sub["color"]), s=3,
               edgecolors='face', linewidths=0.05, zorder=101)
 
    ax.set_title(f"({letters[i]}) {col_title(region_name)}", fontsize=9, loc='left')
 
    # --- per-region stacked histogram inset ---
    # each bar = % of catchments in that category; stacked by HRT,
    # coloured by that HRT's confidence (same blend as the map points)
    region_total = len(sub)

    inset_ax = inset_axes(ax, width=INSET_W, height=INSET_H, loc='lower left',
                          bbox_to_anchor=INSET_ANCHOR,
                          bbox_transform=ax.transAxes, borderpad=0.5)

    hrt_stats = (
        sub.groupby(['dominant_category', 'hrt_group'])
           .agg(n=('basin_id', 'size'), conf=('category_confidence', 'first'))
           .reset_index()
    )

    for x, c in enumerate(cat_order):
        segs = hrt_stats[hrt_stats['dominant_category'] == c].sort_values('conf', ascending=False)
        bottom = 0.0
        for _, s in segs.iterrows():
            h = s['n'] / region_total * 100 if region_total else 0.0
            seg_color = make_rgba({'dominant_category': c, 'category_confidence': s['conf']})
            inset_ax.bar(x, h, bottom=bottom, width=0.7, color=seg_color,
                         edgecolor='white', linewidth=0.3)
            bottom += h
    for spine in inset_ax.spines.values():
        spine.set_linewidth(0.4)
    inset_ax.set_xticks(range(len(cat_names)))
    inset_ax.set_xticklabels(['VL', 'VLS', 'SGT', 'ASW'], fontsize=FS_INSET_X, rotation=INSET_XROT)
    inset_ax.tick_params(axis='x', length=2, pad=1)
    inset_ax.set_ylim(0, 100)
    inset_ax.set_yticks([0, 50, 100])
    inset_ax.tick_params(axis='y', labelsize=FS_INSET_Y)
    inset_ax.set_ylabel('%', fontsize=FS_INSET_LBL, labelpad=1)
    inset_ax.patch.set_alpha(0.85)
 
# =============================================================
# PANEL 9 (row 3, col 3): shared legend (confidence-shade key)
# =============================================================
ax_leg = fig.add_subplot(gs[2, 2])
ax_leg.set_xlim(0, 1)
ax_leg.set_ylim(0, 1)
ax_leg.axis('off')
 
N_SHADES = 4
bar_h = 0.15
bar_w = 0.19
label_x = 0.06
bars_x_start = 0.18
y_spacing = 0.18
y_start = 0.80
 
for i, (hex_col, label) in enumerate(zip(color_map_cat, category_labels.values())):
    y = y_start - i * y_spacing
    if i == len(color_map_cat) - 1:
        last_bar_y = y
    shades = make_shades(hex_col, N_SHADES)
    ax_leg.text(label_x, y + bar_h / 2, label,
                va='center', ha='left', fontsize=8, zorder=10)
    for j, shade in enumerate(shades):
        ax_leg.add_patch(Rectangle(
            (bars_x_start + j * bar_w, y),
            width=bar_w + 0.001, height=bar_h,
            facecolor=shade, edgecolor='none', zorder=3))
 
bar_total_w = N_SHADES * bar_w
bottom = last_bar_y
ax_leg.text(bars_x_start, bottom - 0.05, 'low', fontsize=8, ha='left', va='top')
ax_leg.text(bars_x_start + bar_total_w, bottom - 0.05, 'high', fontsize=8, ha='right', va='top')
ax_leg.text(bars_x_start + bar_total_w / 2, bottom - 0.14,
            'Category importance (-)', fontsize=9, ha='center', va='top')
 
plt.show()
fig.savefig(rf'{OUT_DIR}/Figures/dominant_category_3x3.png',
            dpi=600, bbox_inches='tight')
