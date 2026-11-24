# -*- coding: utf-8 -*-
"""
Created on Fri Oct 16 14:00:54 2026

@author: juliarudlang
"""

#%% Paths - set these two folders before running (see README.md)
from pathlib import Path
DATA_DIR = Path(r"C:\path\to\input_data")   # the data/ folder of the repository (all data are read from here)
OUT_DIR  = Path(r"C:\path\to\results")      # results and figures are written here
for _sub in ["Check", "Figures"] + [f"CC{i}" for i in range(1, 9)]:   # figure folders
    (OUT_DIR / _sub).mkdir(parents=True, exist_ok=True)



import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.ticker import MaxNLocator
df = pd.read_csv(rf"{DATA_DIR}/shap_summary_all_regions.csv")
df["col"] = df["region"] + "_H" + df["HRT"].astype(str)
df["intensity"] = df["mean_abs_shap"] / df.groupby("col")["mean_abs_shap"].transform("max")

print(df.groupby("feature")["intensity"].mean().sort_values(ascending=False).head(15))
for reg, g in df.groupby("region"):
    top = g.groupby("feature")["intensity"].mean().sort_values(ascending=False).head(5)
    print(reg, list(top.index))
    
#%%

plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['mathtext.default'] = 'regular'

#%% ---- Config: per-region hydro file (for the HRT labels), colour, name ----
regions_cfg = {
    "CC1": {"hydro": rf"{DATA_DIR}/hrt_labels_CC1.csv",
            "hrt_col": "C_k3_remapped", "colors": ['#F5C8E2', '#D870B0', '#7A1F5C'], "name": "Cold Alpine"},
    "CC2": {"hydro": rf"{DATA_DIR}/hrt_labels_CC2.csv",
            "hrt_col": "C_k4_remapped", "colors": ['#6BAED6', '#1f77b4', '#155A8A', '#0A3D5F'], "name": "Cool maritime"},
    "CC3": {"hydro": rf"{DATA_DIR}/hrt_labels_CC3.csv",
            "hrt_col": "C_k3_remapped", "colors": ['#E8D8E4', '#A07898', '#401830'], "name": "Sub-arctic Nordic"},
    "CC4": {"hydro": rf"{DATA_DIR}/hrt_labels_CC4.csv",
            "hrt_col": "C_k3_remapped", "colors": ['#A9E5DF', '#20B2AA', '#158078'], "name": "Transitional temperate"},
    "CC5": {"hydro": rf"{DATA_DIR}/hrt_labels_CC5.csv",
            "hrt_col": "C_k5_remapped", "colors": ['#EDB830', '#C88C10', '#A06808', '#704408', '#3C2004'], "name": "Humid continental"},
    "CC6": {"hydro": rf"{DATA_DIR}/hrt_labels_CC6.csv",
            "hrt_col": "C_k5_remapped", "colors": ['#FFC68A', '#FF9E48', '#ff7f0e', '#E8580A', '#B8380A'], "name": "Warm temperate"},
    "CC7": {"hydro": rf"{DATA_DIR}/hrt_labels_CC7.csv",
            "hrt_col": "C_k4_remapped", "colors": ['#CFC6F6', '#ACA0EE', '#8878E0', '#3A2A8C'], "name": "Continental"},
    "CC8": {"hydro": rf"{DATA_DIR}/hrt_labels_CC8.csv",
            "hrt_col": "C_k3_remapped", "colors": ['#F2AEAE', '#C83030', '#601010'], "name": "Mediterranean"},
}
region_order = ["CC1", "CC2", "CC3", "CC4", "CC5", "CC6", "CC7", "CC8"]


def code_disp(region):
    return region.replace('CC', 'C')


def col_title(region):
    code = code_disp(region)
    name = regions_cfg[region].get("name", "")
    return f"{name} ({code})" if name else code

#%% ---- Load each region's HRT labels (basin_id index) ----
region_data = {}
for region in region_order:
    cfg = regions_cfg[region]
    df = pd.read_csv(cfg["hydro"], encoding="utf-8")
    df.set_index("basin_id", inplace=True)
    df["HRT"] = df[cfg["hrt_col"]]
    region_data[region] = df[["HRT"]]

#%% ---- Load the Europe-wide landscape attributes (basin_id index) ----
#%% Load the climate and landscape data
file_path = rf'{DATA_DIR}/climate_landscape_attributes.csv'

# Read the file
climate_landscape = pd.read_csv(file_path)
climate_landscape.set_index("basin_id", inplace=True)
#%%
climate_coords = pd.read_csv(rf'{DATA_DIR}/climate_regions.csv', encoding='utf-8')
climate_coords.set_index("basin_id", inplace=True)

#%%
climate_landscape_subset = climate_landscape.loc[climate_landscape.index.intersection(climate_coords.index)]
#%% Vegetation and landcvoer, experimemnt 3-VLC
landscape = climate_landscape_subset.drop(columns={'pet_mean', 'aridity', 'p_seasonality', 'T_range', 'SI_PET',
       'phi_P_PET', 'annual_intensity_PM_median',
       'annual_median_fraction_snow', 'interannual_var_fraction_snow',
       'longest_duration_annual_snow_cover_median',
       'Median_mean_Annual_Duration_Snow_cover', 'annual_intensity_PL_median',
       'Ea_var', 'Ea_mean', 'pet_var', 'PL_var', 'PM_var', 'PS_var', 'PL_sin',
       'PL_cos', 'median_PL_annual_days', 'var_PL_annual_days', 'hpl_freq',
       'hpl_dur', 'lpl_freq', 'lpl_dur', 'T_mean', 'PL_mean',
       'circular_var_timing_PL', 'Longterm_Median_Duration_wd',
       'annual_longest_wd_periods_median', 'median_annual_max_wd',
       'var_annual_max_wd', 'Median_annual_days_wd', 'var_annual_days_wd',
       'median_declining_slope_max_wd', 'median_uprising_slope_max_wd',
       'circ_var_first_negative_WD', 'circ_var_last_negative_WD', 'wd_max_sin',
       'wd_max_cos', 'circ_var_timing_max_wd','PM_mean',
       'First_wd_sin', 'First_wd_cos', 'Last_wd_sin', 'Last_wd_cos'})

#%% ---- Join landscape attrs onto each region's basins (by basin_id) ----
region_land = {}
for region in region_order:
    region_land[region] = region_data[region].join(landscape, how="left")
 
#%% ---- Which attributes to plot (edit row_features to swap; labels follow) ----
FEATURE_LABELS = {
    "ele_mt_mean":             r"$T_{\mathrm{Elev}}$ (m)",
    "slp_dg_mean":             r"$T_{\mathrm{Slp}}$ ($\degree$)",
    "bedrock_depth":           r"$G_{\mathrm{BD}}$ (m)",
    "NDVI_median":             r"$V_{\mathrm{NDVI}}$ (-)",
    "LAI_variance":            r"$V_{\mathrm{V,LAI}}$ (-)",
    "mean_Agricultural_areas": r"$A_{\mathrm{F(Agri)}}$ (-)",
    "mean_Wetlands":           r"$V_{\mathrm{F(Wetland)}}$ (-)",
    # --- alternatives you might swap in ---
    "fraction_treecover":      r"$V_{\mathrm{F(TC)}}$ (-)",
    "frac_sand_gravel":        r"$S_{\mathrm{F(SG)}}$ (-)",
    "frac_silt_clay":          r"$S_{\mathrm{F(SC)}}$ (-)",
    "NDVI_variance":           r"$V_{\mathrm{V,NDVI}}$ (-)",
    "NDVI_parde_range":        r"$V_{\mathrm{R(NDVI_{Parde})}}$ (-)",
    "LAI_median":              r"$V_{\mathrm{LAI}}$ (-)",
    "flat_area_fra":           r"$T_{\mathrm{F(A_F)}}$ (-)",
    "steep_area_fra":          r"$T_{\mathrm{F(A_S)}}$ (-)",
    "mean_Artifical_Surfaces": r"$A_{\mathrm{F(AS)}}$ (-)",
    "mean_Open_natural_areas": r"$V_{\mathrm{F(Open)}}$ (-)",
    "lakes_area_relative_to_catchA": r"$A_{\mathrm{Lake_A}}$ (-)",
    "soil_root_depth_median":  r"$S_{\mathrm{RD}}$ (m)",
    "soil_twac_median":        r"$S_{\mathrm{TWAC}}$ (-)",
}
 
row_features = ["ele_mt_mean", "slp_dg_mean", "bedrock_depth", "NDVI_median",
                "fraction_treecover", "mean_Wetlands", "mean_Artifical_Surfaces",
                "mean_Agricultural_areas"]
row_ylabels = [FEATURE_LABELS[f] for f in row_features]
 
missing = [f for f in row_features if f not in landscape.columns]
if missing:
    print(f"WARNING: these features are not columns in your landscape file: {missing}")
 
#%% ---- Shared y-limits per row (1st-99th pct across all regions, + 5% pad) ----
ylims = {}
TOP_FULL_MAX = {"ele_mt_mean"}   # these rows use the true max on top so tall boxes aren't clipped
for f in row_features:
    v = pd.concat([region_land[r][f] for r in region_order]).dropna()
    lo = v.quantile(0.01)
    hi = v.max() if f in TOP_FULL_MAX else v.quantile(0.99)
    pad = 0.05 * (hi - lo) if hi > lo else (abs(hi) * 0.05 or 1.0)
    ylims[f] = (lo - pad, hi + pad)
 
#%% ---- Figure ----
label_fontsize = 14
tick_fontsize = 11
title_fontsize = 12
 
n_rows, n_cols = len(row_features), len(region_order)
row_axes = []
fig = plt.figure(figsize=(32, 24))
gs = gridspec.GridSpec(n_rows, n_cols, figure=fig, hspace=0.22, wspace=0.32)
 
for col, region in enumerate(region_order):
    merged = region_land[region]
    colors = regions_cfg[region]["colors"]
    hrt_vals = sorted(merged["HRT"].dropna().unique())
 
    for r, (feature, ylabel) in enumerate(zip(row_features, row_ylabels)):
        ax = fig.add_subplot(gs[r, col])
        sns.boxplot(x="HRT", y=feature, data=merged, hue="HRT", order=hrt_vals,
                    hue_order=hrt_vals, palette=colors[:len(hrt_vals)],
                    legend=False, dodge=False, ax=ax,
                    showfliers=False, width=0.6, capprops={"linewidth": 0})
        ax.set_ylim(ylims[feature])
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.tick_params(axis='y', labelsize=tick_fontsize)
 
        if r == 0:
            ax.set_title(col_title(region), fontsize=title_fontsize)
 
        if r == n_rows - 1:                       # x labels only on the bottom row
            ax.set_xlabel(f"{code_disp(region)}.H", fontsize=label_fontsize)
            ax.set_xticks(range(len(hrt_vals)))
            ax.set_xticklabels([int(x) + 1 for x in hrt_vals], fontsize=tick_fontsize)
        else:
            ax.set_xlabel("")
            ax.set_xticklabels([])
 
        if col == 0:
            ax.set_ylabel(ylabel, fontsize=label_fontsize)
            row_axes.append(ax)
        else:
            ax.set_ylabel("")
 
# panel letters (a)-(f) at the top-left of each row's first column
letters = ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)", "(g)", "(h)"]
for ax, letter in zip(row_axes, letters):
    pos = ax.get_position()
    fig.text(pos.x0 - 0.03, pos.y1, letter, fontsize=18)
 
plt.show()
fig.savefig(rf'{OUT_DIR}/Figures/region_hrt_landscape.png',
            dpi=300, bbox_inches='tight')
#%% ---- Join landscape attrs onto each region's basins (by basin_id) ----
region_land = {}
for region in region_order:
    region_land[region] = region_data[region].join(landscape, how="left")

#%% ---- Which attributes to plot (edit row_features to swap; labels follow) ----
FEATURE_LABELS = {
    "ele_mt_mean":             r"$T_{\mathrm{Elev}}$ (m)",
    "slp_dg_mean":             r"$T_{\mathrm{Slp}}$ ($\degree$)",
    "bedrock_depth":           r"$G_{\mathrm{BD}}$ (m)",
    "NDVI_median":             r"$V_{\mathrm{NDVI}}$ (-)",
    "LAI_variance":            r"$V_{\mathrm{V,LAI}}$ (-)",
    "mean_Agricultural_areas": r"$A_{\mathrm{F(Agri)}}$ (-)",
    # --- alternatives you might swap in ---
    "fraction_treecover":      r"$V_{\mathrm{F(TC)}}$ (-)",
    "frac_sand_gravel":        r"$S_{\mathrm{F(SG)}}$ (-)",
    "frac_silt_clay":          r"$S_{\mathrm{F(SC)}}$ (-)",
    "NDVI_variance":           r"$V_{\mathrm{V,NDVI}}$ (-)",
    "NDVI_parde_range":        r"$V_{\mathrm{R(NDVI_{Parde})}}$ (-)",
    "LAI_median":              r"$V_{\mathrm{LAI}}$ (-)",
    "flat_area_fra":           r"$T_{\mathrm{F(A_F)}}$ (-)",
    "steep_area_fra":          r"$T_{\mathrm{F(A_S)}}$ (-)",
    "mean_Artifical_Surfaces": r"$A_{\mathrm{F(AS)}}$ (-)",
    "mean_Open_natural_areas": r"$V_{\mathrm{F(Open)}}$ (-)",
    "lakes_area_relative_to_catchA": r"$A_{\mathrm{Lake_A}}$ (-)",
    "soil_root_depth_median":  r"$S_{\mathrm{RD}}$ (m)",
    "soil_twac_median":        r"$S_{\mathrm{TWAC}}$ (-)",
}

row_features = ["ele_mt_mean", "slp_dg_mean", "bedrock_depth",
                "NDVI_median", "LAI_variance", "mean_Agricultural_areas"]
row_ylabels = [FEATURE_LABELS[f] for f in row_features]

missing = [f for f in row_features if f not in landscape.columns]
if missing:
    print(f"WARNING: these features are not columns in your landscape file: {missing}")

#%% ---- Shared y-limits per row (1st-99th pct across all regions, + 5% pad) ----
ylims = {}
for f in row_features:
    v = pd.concat([region_land[r][f] for r in region_order]).dropna()
    lo, hi = v.quantile(0.01), v.quantile(0.99)
    pad = 0.05 * (hi - lo) if hi > lo else (abs(hi) * 0.05 or 1.0)
    ylims[f] = (lo - pad, hi + pad)

#%% ---- Figure ----
label_fontsize = 14
tick_fontsize = 11
title_fontsize = 12

n_rows, n_cols = len(row_features), len(region_order)
row_axes = []
fig = plt.figure(figsize=(32, 18))
gs = gridspec.GridSpec(n_rows, n_cols, figure=fig, hspace=0.22, wspace=0.32)

for col, region in enumerate(region_order):
    merged = region_land[region]
    colors = regions_cfg[region]["colors"]
    hrt_vals = sorted(merged["HRT"].dropna().unique())

    for r, (feature, ylabel) in enumerate(zip(row_features, row_ylabels)):
        ax = fig.add_subplot(gs[r, col])
        sns.boxplot(x="HRT", y=feature, data=merged, hue="HRT", order=hrt_vals,
                    hue_order=hrt_vals, palette=colors[:len(hrt_vals)],
                    legend=False, dodge=False, ax=ax,
                    showfliers=False, width=0.6, capprops={"linewidth": 0})
        ax.set_ylim(ylims[feature])
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.tick_params(axis='y', labelsize=tick_fontsize)

        if r == 0:
            ax.set_title(col_title(region), fontsize=title_fontsize)

        if r == n_rows - 1:                       # x labels only on the bottom row
            ax.set_xlabel(f"{code_disp(region)}.H", fontsize=label_fontsize)
            ax.set_xticks(range(len(hrt_vals)))
            ax.set_xticklabels([int(x) + 1 for x in hrt_vals], fontsize=tick_fontsize)
        else:
            ax.set_xlabel("")
            ax.set_xticklabels([])

        if col == 0:
            ax.set_ylabel(ylabel, fontsize=label_fontsize)
            row_axes.append(ax)
        else:
            ax.set_ylabel("")

# panel letters (a)-(f) at the top-left of each row's first column
letters = ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)", "(g)", "(h)"]
for ax, letter in zip(row_axes, letters):
    pos = ax.get_position()
    fig.text(pos.x0 - 0.03, pos.y1, letter, fontsize=18)

plt.show()
fig.savefig(rf'{OUT_DIR}/Figures/region_hrt_landscape.png',
            dpi=300, bbox_inches='tight')
