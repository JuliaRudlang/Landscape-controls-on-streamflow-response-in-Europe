# -*- coding: utf-8 -*-
"""
Created on Thu Oct 22 13:11:53 2026

@author: juliarudlang
"""

#%% Paths - set these two folders before running (see README.md)
from pathlib import Path
DATA_DIR = Path(r"C:\path\to\input_data")   # the data/ folder of the repository (all data are read from here)
OUT_DIR  = Path(r"C:\path\to\results")      # results and figures are written here
for _sub in ["Check", "Figures"] + [f"CC{i}" for i in range(1, 9)]:   # figure folders
    (OUT_DIR / _sub).mkdir(parents=True, exist_ok=True)



#%% Boxplots of landscape attributes per climatic region (supplement figure)
import math
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

# Region labels come from the climate-cluster file, attributes from the landscape file
CLIMATE_CSV   = rf'{DATA_DIR}/climate_regions.csv'
LANDSCAPE_CSV = rf'{DATA_DIR}/climate_landscape_attributes.csv'   # <- set to your path
OUT_PATH      = rf'{OUT_DIR}/Figures/boxplot_CC8_landscape.png'
OUT_TABLE     = rf'{OUT_DIR}/Figures/landscape_medians_CC8.csv'

REGION_COL = 'CC8_remapped'      # labels 0-7 in the file, shown as C1-C8
SHOW_MEANS = False               # True adds a white diamond for the mean (useful for
                                 # attributes that are zero in most catchments)

color_mapping2 = ['#D870B0', '#1f77b4', '#401830', '#20B2AA',
                  '#EDB830', '#ff7f0e', '#8878E0', '#C83030']

region_names = {
    1: 'Cold Alpine', 2: 'Cool maritime', 3: 'Sub-arctic Nordic',
    4: 'Transitional temperate', 5: 'Humid continental', 6: 'Warm temperate',
    7: 'Continental', 8: 'Mediterranean',
}

#%% Labels and units: column -> (label, unit). Order = plot order (row by row)
landscape_labels = {
    # Vegetation
    'LAI_parde_range':    (r'$V_{\mathrm{R(LAI_{Parde})}}$', '(-)'),
    'NDVI_parde_range':   (r'$V_{\mathrm{R(NDVI_{Parde})}}$', '(-)'),
    'LAI_variance':       (r'$V_{\mathrm{V(LAI)}}$', '(-)'),
    'NDVI_variance':      (r'$V_{\mathrm{V(NDVI)}}$', '(-)'),
    'LAI_median':         (r'$V_{\mathrm{LAI}}$', '(-)'),
    'NDVI_median':        (r'$V_{\mathrm{NDVI}}$', '(-)'),
    'fraction_treecover': (r'$V_{\mathrm{F(TC)}}$', '(%)'),
    'mean_Forest':        (r'$V_{\mathrm{F(Forest)}}$', '(%)'),
    'mean_Scrub':         (r'$V_{\mathrm{F(Shrub)}}$', '(%)'),
    'mean_Open_natural_areas': (r'$V_{\mathrm{F(Open)}}$', '(%)'),
    'mean_Wetlands':      (r'$V_{\mathrm{F(Wetland)}}$', '(%)'),
    # Anthropogenic
    'Irr_median':         (r'$A_{\mathrm{Irr}}$', '(%)'),
    'mean_Artifical_Surfaces': (r'$A_{\mathrm{F(AS)}}$', '(%)'),
    'mean_Agricultural_areas': (r'$A_{\mathrm{F(Agri)}}$', '(%)'),
    # Surface water
    'reservoir_storage':  (r'$SW_{\mathrm{ResStorage}}$', '(mm)'),
    'lakes_area_relative_to_catchA': (r'$SW_{\mathrm{Lake_A}}$', '(%)'),
    # Soils
    'frac_sand_gravel':   (r'$S_{\mathrm{F(SG)}}$', '(%)'),
    'frac_silt_clay':     (r'$S_{\mathrm{F(SC)}}$', '(%)'),
    'frac_organic_content_median': (r'$S_{\mathrm{F(OC)}}$', '(%)'),
    'soil_twac_median':   (r'$S_{\mathrm{TWAC}}$', '(mm)'),
    'soil_bulk_density_median': (r'$S_{\mathrm{SBD}}$', r'(g cm$^{-3}$)'),
    'soil_root_depth_median':   (r'$S_{\mathrm{RD}}$', '(cm)'),
    # Geology
    'Sandstones':         (r'$G_{\mathrm{F(SS)}}$', '(%)'),
    'Mudstones':          (r'$G_{\mathrm{F(MS)}}$', '(%)'),
    'Carbonates':         (r'$G_{\mathrm{F(C)}}$', '(%)'),
    'Other/lowperm':      (r'$G_{\mathrm{F(LP)}}$', '(%)'),
    'cont_high_perm':     (r'$G_{\mathrm{F(Perm_H)}}$', '(%)'),
    'cont_medium_perm':   (r'$G_{\mathrm{F(Perm_M)}}$', '(%)'),
    'cont_low_perm':      (r'$G_{\mathrm{F(Perm_L)}}$', '(%)'),
    'cont_verylow_perm':  (r'$G_{\mathrm{F(Perm_{VL})}}$', '(%)'),
    'bedrock_depth':      (r'$G_{\mathrm{BD}}$', '(m)'),
    # Topography
    'ele_mt_mean':        (r'$T_{\mathrm{Elev}}$', '(m)'),
    'slp_dg_mean':        (r'$T_{\mathrm{Slp}}$', r'($^{\circ}$)'),
    'flat_area_fra':      (r'$T_{\mathrm{F(A_F)}}$', '(%)'),
    'steep_area_fra':     (r'$T_{\mathrm{F(A_S)}}$', '(%)'),
    'elon_ratio':         (r'$T_{\mathrm{ER}}$', '(-)'),
    'strm_dens':          (r'$T_{\mathrm{DD}}$', r'(km km$^{-2}$)'),
}
plot_order = list(landscape_labels)

# Land-cover fractions are stored as 0-1; convert to % so every area share
# in the figure (and in the text) is in the same unit
FRACTION_TO_PERCENT = ['mean_Forest', 'mean_Scrub', 'mean_Open_natural_areas',
                       'mean_Wetlands', 'Irr_median', 'mean_Artifical_Surfaces',
                       'mean_Agricultural_areas']

#%% Data: attach region labels to the landscape attributes
regions_df = pd.read_csv(CLIMATE_CSV, encoding='utf-8', usecols=['basin_id', REGION_COL])
land_df = pd.read_csv(LANDSCAPE_CSV, encoding='utf-8', usecols=['basin_id'] + plot_order)
df = regions_df.merge(land_df, on='basin_id', how='inner')
df[FRACTION_TO_PERCENT] = df[FRACTION_TO_PERCENT] * 100
# Lake area was computed as lakes_tot_area * 10**3 / area_calc (both km2), i.e. per mille;
# divide by 10 to get % of catchment area like the other area shares
df['lakes_area_relative_to_catchA'] = df['lakes_area_relative_to_catchA'] / 10

#%% Table of medians (the numbers quoted in the text; same statistic as the box line)
regions = sorted(df[REGION_COL].unique())
medians = df.groupby(REGION_COL)[plot_order].median().T
medians.columns = [f'C{r + 1}' for r in medians.columns]
medians.insert(0, 'unit', [landscape_labels[a][1] for a in plot_order])
medians.round(3).to_csv(OUT_TABLE)
print(medians.round(2).to_string())

#%% Plot: one grid, filled row by row
N_COLS = 4
FS_NAME, FS_UNIT, FS_TICK, FS_LEGEND = 22, 16, 16, 18
FS_XTICK = 13.5

positions = np.arange(len(regions))
box_data = {r: df[df[REGION_COL] == r] for r in regions}

n_rows = math.ceil(len(plot_order) / N_COLS)
fig = plt.figure(figsize=(18, 1.9 * n_rows + 1.2))
gs = fig.add_gridspec(n_rows, N_COLS, hspace=0.45, wspace=0.62,
                      left=0.09, right=0.99, top=0.955, bottom=0.01)

all_axes, name_texts = [], []
for i, attr in enumerate(plot_order):
    ax = fig.add_subplot(gs[i // N_COLS, i % N_COLS])
    data = [box_data[r][attr].dropna().values for r in regions]
    bp = ax.boxplot(data, positions=positions, widths=0.75, patch_artist=True,
                    showfliers=False, showcaps=False, showmeans=SHOW_MEANS,
                    meanprops=dict(marker='D', markerfacecolor='white',
                                   markeredgecolor='black', markersize=4),
                    medianprops=dict(color='black', linewidth=0.9),
                    whiskerprops=dict(color='0.25', linewidth=0.8),
                    boxprops=dict(edgecolor='0.25', linewidth=0.8))
    for patch, color in zip(bp['boxes'], color_mapping2):
        patch.set_facecolor(color)

    ax.set_xticks(positions)
    ax.set_xticklabels([f'C{r + 1}' for r in regions])
    ax.set_xlim(-0.6, len(regions) - 0.4)
    ax.tick_params(axis='both', labelsize=FS_TICK, length=5, width=0.8)
    ax.tick_params(axis='x', length=0, pad=4, labelsize=FS_XTICK)

    name, unit = landscape_labels[attr]
    ax.set_ylabel(unit, fontsize=FS_UNIT, labelpad=6)
    all_axes.append(ax)
    name_texts.append(name)

# Align units within each column, then put the attribute name left of its unit
fig.align_ylabels(all_axes)
fig.canvas.draw()
renderer = fig.canvas.get_renderer()
inv = fig.transFigure.inverted()
for ax, name in zip(all_axes, name_texts):
    bbox = ax.yaxis.label.get_window_extent(renderer)
    x0 = inv.transform((bbox.x0, 0))[0]
    y_mid = inv.transform(ax.transAxes.transform((0, 0.5)))[1]
    fig.text(x0 - 0.003, y_mid, name, rotation=90, fontsize=FS_NAME,
             ha='right', va='center')

handles = [Patch(facecolor=color_mapping2[i], edgecolor='0.25',
                 label=f'C{r + 1} {region_names[r + 1]}')
           for i, r in enumerate(regions)]
fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.54, 0.965),
           ncol=4, fontsize=FS_LEGEND, frameon=False,
           handlelength=1.2, columnspacing=1.6)

plt.savefig(OUT_PATH, bbox_inches='tight', dpi=300)
