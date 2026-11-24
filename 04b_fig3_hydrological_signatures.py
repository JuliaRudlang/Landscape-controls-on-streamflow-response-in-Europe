# -*- coding: utf-8 -*-
"""
Created on Fri Jul 17 17:02:29 2026

@author: juliarudlang
"""

#%% Paths - set these two folders before running (see README.md)
from pathlib import Path
DATA_DIR = Path(r"C:\path\to\input_data")   # the data/ folder of the repository (all data are read from here)
OUT_DIR  = Path(r"C:\path\to\results")      # results and figures are written here
for _sub in ["Check", "Figures"] + [f"CC{i}" for i in range(1, 9)]:   # figure folders
    (OUT_DIR / _sub).mkdir(parents=True, exist_ok=True)


import matplotlib.gridspec as gridspec
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, MaxNLocator
from scipy.interpolate import interp1d

plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['mathtext.default'] = 'regular'
#%%

plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['mathtext.default'] = 'regular'

#%% Load in timeseries subset in mm/day
timeseries_EU = pd.read_csv(rf'{DATA_DIR}/streamflow_timeseries.csv', index_col=0)
timeseries_EU.index = pd.to_datetime(timeseries_EU.index)
timeseries_EU.index.name = ""

#%% ---- Config: per-region file, HRT label column, colour scheme, name ----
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
    """'CC1' -> 'C1' for display (keys stay CC so file lookups keep working)."""
    return region.replace('CC', 'C')


def col_title(region):
    """'Cold Alpine (C1)' on one line; code only if unnamed."""
    code = code_disp(region)
    name = regions_cfg[region].get("name", "")
    return f"{name} ({code})" if name else code

#%% ---- Load each region once, standardise its HRT column ----
region_data = {}
for region in region_order:
    cfg = regions_cfg[region]
    df = pd.read_csv(cfg["hydro"], encoding="utf-8")
    df.set_index("basin_id", inplace=True)
    df["HRT"] = df[cfg["hrt_col"]]
    region_data[region] = df

#%% Precompute mean monthly Q
timeseries_EU_copy = timeseries_EU.copy()
monthly_mean = timeseries_EU_copy.groupby(timeseries_EU_copy.index.month).mean()

#%% ---- Precompute FDCs per region, per HRT within that region ----
n_exceedance_points = 100
exceedance_common = np.linspace(0, 1, n_exceedance_points)

fdc_by_region = {}
for region in region_order:
    df = region_data[region]
    fdc_by_region[region] = {}
    for hrt in sorted(df["HRT"].unique()):
        stations = [s for s in df.index[df["HRT"] == hrt] if s in timeseries_EU_copy.columns]
        all_interp = []
        for station in stations:
            data = timeseries_EU_copy[station].dropna()
            sorted_flows = np.sort(data)[::-1]
            exceedence = np.arange(1., len(sorted_flows) + 1) / len(sorted_flows)
            interp_func = interp1d(exceedence, sorted_flows, bounds_error=False, fill_value="extrapolate")
            all_interp.append(interp_func(exceedance_common))
        fdc_by_region[region][hrt] = {
            "mean": np.mean(all_interp, axis=0),
            "all": all_interp,
            "stations": stations,
        }


#%% ---- directional stats for the timing (bottom) row ----
def circular_mean_r(days, period=365.25):
    """Circular mean angle (rad) and resultant length r in [0,1] for day-of-year.
    r near 1 = tightly concentrated timing; r near 0 = spread around the year."""
    ang = 2 * np.pi * (np.asarray(days, dtype=float) % period) / period
    C, S = np.nanmean(np.cos(ang)), np.nanmean(np.sin(ang))
    theta = np.arctan2(S, C) % (2 * np.pi)
    r = np.hypot(C, S)
    return theta, r


#%% ---- Figure ----
# Row 1-2 spread: show the per-HRT 5-95th percentile band, the individual
# catchment lines, or both. For this SUMMARY figure the band alone is cleanest
# (the full spaghetti lives in the per-region supplement figure); flip these if
# you want the old look back.
PLOT_INDIVIDUAL_CATCHMENTS = False
PLOT_PERCENTILE_BAND = True
PCTL = (5, 95)
 
# Bottom row style:
#   "rose"    = overlaid circular histograms per HRT (respects year wrap-around),
#               each HRT's circular-mean timing marked as a radial pointer;
#   "polar"   = one point per HRT (angle = mean timing, radius = concentration r);
#   "boxplot" = your original linear doy boxplot.
BOTTOM_ROW = "rose"
N_ROSE_BINS = 24          # angular bins for the rose (24 = ~half-month; try 12 for coarser)
 
# Averaged lines (rows a-b) and the rose mean pointers get a dark halo so the
# palest HRT's mean stays visible. Set MEAN_OUTLINE = False to switch it off.
MEAN_OUTLINE = True
mean_lw = 2.2
mean_outline_color = "0.5"   # halo shade: 0 = black, 1 = white (this is a COLOUR, not a size)
mean_outline_pad = 0.8        # halo thickness past the line (smaller = thinner outline)
mean_stroke = ([pe.withStroke(linewidth=mean_lw + mean_outline_pad,
                              foreground=mean_outline_color)]
               if MEAN_OUTLINE else None)
 
month_ticks = [1, 6, 12]
month_labels = ['Jan', 'Jul', 'Dec']
global_max_qmean = 10
global_min_fdc, global_max_fdc = 1e-2, 1e2
 
label_fontsize = 14
tick_fontsize = 11
title_fontsize = 12
 
row_features = ["baseflow_index", "autocorr_lag30", "Flashiness_index"]
row_ylabels = [r"$H_{\mathrm{BFI}}$ (-)", r"$H_{\mathrm{AC}_{30}}$ (-)", r"$H_{\mathrm{RBI}}$ (-)"]
 
global_max_flashiness = max(
    region_data[region]["Flashiness_index"].max()
    for region in region_order
)
ylims = {
    "baseflow_index": (0, 1),
    "autocorr_lag30": (0, 1),
    "Flashiness_index": (0, global_max_flashiness),
}
 
# month ring for the polar bottom row
_month_doy = [1, 32, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335]
_month_lab = ['J', 'F', 'M', 'A', 'M', 'J', 'J', 'A', 'S', 'O', 'N', 'D']
 
row_axes = []
fig = plt.figure(figsize=(34, 22))
gs = gridspec.GridSpec(6, 8, figure=fig, hspace=0.45, wspace=0.35)
 
for col, region in enumerate(region_order):
    df = region_data[region]
    colors = regions_cfg[region]["colors"]
    hrt_vals = sorted(df["HRT"].unique())
    palette = {hrt: colors[i] for i, hrt in enumerate(hrt_vals)}
 
    # --- Row 1: monthly mean Q ---
    ax = fig.add_subplot(gs[0, col])
    for hrt in hrt_vals:
        stations = fdc_by_region[region][hrt]["stations"]
        c = palette[hrt]
        if PLOT_INDIVIDUAL_CATCHMENTS:
            for station in stations:
                ax.plot(monthly_mean[station], c=c, alpha=0.15, linewidth=0.7)
        if PLOT_PERCENTILE_BAND and len(stations) > 1:
            arr = monthly_mean[stations].to_numpy()
            p_lo = np.nanpercentile(arr, PCTL[0], axis=1)
            p_hi = np.nanpercentile(arr, PCTL[1], axis=1)
            ax.fill_between(monthly_mean.index, p_lo, p_hi, color=c, alpha=0.20, linewidth=0)
        cluster_mean = monthly_mean[stations].mean(axis=1)
        ax.plot(cluster_mean, c=c, linewidth=mean_lw, path_effects=mean_stroke, zorder=5)
    ax.set_ylim(0, global_max_qmean)
    ax.set_title(col_title(region), fontsize=title_fontsize)
    ax.set_xticks(month_ticks)
    ax.set_xticklabels(month_labels, fontsize=tick_fontsize)
    ax.tick_params(axis='y', labelsize=tick_fontsize)
    if col == 0:
        ax.set_ylabel(r"$H_Q$ (mm d$^{-1}$)", fontsize=label_fontsize)
        ax.set_xlabel('Month', fontsize=label_fontsize)
        row_axes.append(ax)
 
    # --- Row 2: flow duration curve ---
    ax = fig.add_subplot(gs[1, col])
    for hrt in hrt_vals:
        c = palette[hrt]
        curves = fdc_by_region[region][hrt]["all"]
        if PLOT_INDIVIDUAL_CATCHMENTS:
            for flows in curves:
                ax.plot(exceedance_common, flows, c=c, alpha=0.15, linewidth=0.7)
        if PLOT_PERCENTILE_BAND and len(curves) > 1:
            stack = np.vstack(curves)
            p_lo = np.nanpercentile(stack, PCTL[0], axis=0)
            p_hi = np.nanpercentile(stack, PCTL[1], axis=0)
            ax.fill_between(exceedance_common, p_lo, p_hi, color=c, alpha=0.20, linewidth=0)
        # mean FDC - now INSIDE the hrt loop so every HRT gets its mean line
        ax.plot(exceedance_common, fdc_by_region[region][hrt]["mean"], c=c,
                linewidth=mean_lw, path_effects=mean_stroke, zorder=5)
    ax.semilogy()
    ax.set_ylim(global_min_fdc, global_max_fdc)
    ax.yaxis.set_major_locator(LogLocator(numticks=3))
    ax.set_xticks([0, 0.5, 1.0])
    ax.set_xticklabels(["0", "0.5", "1"], fontsize=tick_fontsize)
    ax.tick_params(axis='y', labelsize=tick_fontsize)
    if col == 0:
        ax.set_ylabel(r"$H_{FDC}$ (-)", fontsize=label_fontsize)
        ax.set_xlabel('Exceedance P (-)', fontsize=label_fontsize)
        row_axes.append(ax)
 
    # --- Rows 3-5: BFI / autocorr30 / flashiness boxplots ---
    for r, (feature, ylabel) in enumerate(zip(row_features, row_ylabels), start=2):
        ax = fig.add_subplot(gs[r, col])
        sns.boxplot(x="HRT", y=feature, data=df, hue="HRT", order=hrt_vals,
                    hue_order=hrt_vals, palette=colors[:len(hrt_vals)],
                    legend=False, dodge=False, ax=ax,
                    showfliers=False, width=0.6, capprops={"linewidth": 0})
        ax.set_ylim(ylims[feature])
        ax.set_xlabel(f"{code_disp(region)}.H", fontsize=label_fontsize)
        ax.set_xticks(range(len(hrt_vals)))
        ax.set_xticklabels([int(x) + 1 for x in hrt_vals])
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.tick_params(axis='y', labelsize=tick_fontsize)
        if col == 0:
            ax.set_ylabel(ylabel, fontsize=label_fontsize)
            row_axes.append(ax)
        else:
            ax.set_ylabel("")
 
    # --- Row 6: timing of high flows ---
    if BOTTOM_ROW == "rose":
        ax = fig.add_subplot(gs[5, col], projection="polar")
        ax.set_theta_zero_location("N")       # Jan at top
        ax.set_theta_direction(-1)            # clockwise through the year
        ax.set_xticks([2 * np.pi * (d - 1) / 365 for d in _month_doy])
        ax.set_xticklabels(_month_lab, fontsize=tick_fontsize - 2)
 
        bin_edges = np.linspace(0, 2 * np.pi, N_ROSE_BINS + 1)
        bar_width = np.diff(bin_edges)
        rmax = 0.0
        plotted = []
        for hrt in hrt_vals:
            days = df.loc[df["HRT"] == hrt, "hq_day"].dropna().to_numpy()
            if len(days) == 0:
                continue
            plotted.append(hrt)
            ang = 2 * np.pi * (days % 365) / 365
            counts, _ = np.histogram(ang, bins=bin_edges)
            frac = counts / counts.sum()          # share within the HRT, so HRTs are comparable
            rmax = max(rmax, frac.max())
            ax.bar(bin_edges[:-1], frac, width=bar_width, align="edge", bottom=0.0,
                   color=palette[hrt], alpha=0.40, edgecolor="none", zorder=2)
        # circular-mean per HRT: dot at (mean angle, resultant length r).
        # radius now MEANS concentration - far from centre = tightly seasonal
        # timing, near centre = spread across the year (mean angle less meaningful).
        for hrt in plotted:
            days = df.loc[df["HRT"] == hrt, "hq_day"].dropna().to_numpy()
            theta, r = circular_mean_r(days)
            ax.plot([theta], [r], marker="o", color=palette[hrt], markersize=9,
                    markeredgecolor="0.2", markeredgewidth=0.7, zorder=6, clip_on=False)
        ax.set_ylim(0, 1)      # shared 0..1 radial scale (wedge = fraction per bin; dot = r)
        ax.set_yticks([])
        # region code below the circle (near Jul) so it clears the row above
        ax.text(0.5, -0.18, code_disp(region), transform=ax.transAxes,
                ha="center", va="top", fontsize=tick_fontsize)
        if col == 0:
            row_axes.append(ax)
 
    elif BOTTOM_ROW == "polar":
        ax = fig.add_subplot(gs[5, col], projection="polar")
        ax.set_theta_zero_location("N")     # Jan at top
        ax.set_theta_direction(-1)          # clockwise through the year
        ax.set_xticks([2 * np.pi * (d - 1) / 365 for d in _month_doy])
        ax.set_xticklabels(_month_lab, fontsize=tick_fontsize - 2)
        ax.set_ylim(0, 1.05)
        ax.set_yticks([0.5, 1.0])
        ax.set_yticklabels(["0.5", "1"], fontsize=tick_fontsize - 3)
        ax.tick_params(pad=0)
        for hrt in hrt_vals:
            days = df.loc[df["HRT"] == hrt, "hq_day"].dropna().to_numpy()
            if len(days) == 0:
                continue
            theta, r = circular_mean_r(days)
            ax.plot([theta], [r], marker="o", color=palette[hrt], markersize=11,
                    markeredgecolor="k", markeredgewidth=0.6, zorder=5, clip_on=False)
        ax.text(0.5, -0.18, code_disp(region), transform=ax.transAxes,
                ha="center", va="top", fontsize=tick_fontsize)
        if col == 0:
            row_axes.append(ax)
 
    else:  # "boxplot" - your original
        ax = fig.add_subplot(gs[5, col])
        sns.boxplot(x="HRT", y="hq_day", data=df, hue="HRT", order=hrt_vals,
                    hue_order=hrt_vals, palette=colors[:len(hrt_vals)],
                    legend=False, dodge=False, ax=ax,
                    showfliers=False, width=0.6, capprops={"linewidth": 0})
        ax.set_ylim(0, 366)
        ax.set_yticks([0, 152, 335])
        ax.set_yticklabels(['Jan', 'Jul', 'Dec'], fontsize=tick_fontsize)
        ax.set_xlabel(f"{code_disp(region)}.H", fontsize=label_fontsize)
        ax.set_xticks(range(len(hrt_vals)))
        ax.set_xticklabels([int(x) + 1 for x in hrt_vals])
        if col == 0:
            ax.set_ylabel(r"$H_{t(Q_H)}$ (doy)", fontsize=label_fontsize)
            row_axes.append(ax)
        else:
            ax.set_ylabel("")
 
labels = ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)"]
for ax, label in zip(row_axes, labels):
    pos = ax.get_position()
    fig.text(pos.x0 - 0.03, pos.y1, label, fontsize=18)
 
plt.show()
fig.savefig(rf'{OUT_DIR}/Figures/region_hrt_signatures.png',
            dpi=300, bbox_inches='tight')


#%% Part 2

#%% Precompute mean monthly Q
timeseries_EU_copy = timeseries_EU.copy()
monthly_mean = timeseries_EU_copy.groupby(timeseries_EU_copy.index.month).mean()

# Pardé coefficients per catchment: mean monthly Q / mean annual Q (dimensionless).
# Annual mean taken as the mean of the 12 monthly means; check that this matches
# how Parde_range in your signature files was computed (max - min of these).
parde_monthly = monthly_mean / monthly_mean.mean(axis=0)

#%% ---- Precompute FDCs per region, per HRT within that region ----
n_exceedance_points = 100
exceedance_common = np.linspace(0, 1, n_exceedance_points)

fdc_by_region = {}
for region in region_order:
    df = region_data[region]
    fdc_by_region[region] = {}
    for hrt in sorted(df["HRT"].unique()):
        stations = [s for s in df.index[df["HRT"] == hrt] if s in timeseries_EU_copy.columns]
        all_interp = []
        for station in stations:
            data = timeseries_EU_copy[station].dropna()
            sorted_flows = np.sort(data)[::-1]
            exceedence = np.arange(1., len(sorted_flows) + 1) / len(sorted_flows)
            interp_func = interp1d(exceedence, sorted_flows, bounds_error=False, fill_value="extrapolate")
            all_interp.append(interp_func(exceedance_common))
        fdc_by_region[region][hrt] = {
            "mean": np.mean(all_interp, axis=0),
            "all": all_interp,
            "stations": stations,
        }


#%% ---- directional stats for the timing (bottom) row ----
def circular_mean_r(days, period=365.25):
    """Circular mean angle (rad) and resultant length r in [0,1] for day-of-year.
    r near 1 = tightly concentrated timing; r near 0 = spread around the year."""
    ang = 2 * np.pi * (np.asarray(days, dtype=float) % period) / period
    C, S = np.nanmean(np.cos(ang)), np.nanmean(np.sin(ang))
    theta = np.arctan2(S, C) % (2 * np.pi)
    r = np.hypot(C, S)
    return theta, r


#%% ---- Figure ----
# Row 1-2 spread: show the per-HRT 5-95th percentile band, the individual
# catchment lines, or both. For this SUMMARY figure the band alone is cleanest
# (the full spaghetti lives in the per-region supplement figure); flip these if
# you want the old look back.
PLOT_INDIVIDUAL_CATCHMENTS = False
PLOT_PERCENTILE_BAND = True
PCTL = (5, 95)
 
# Bottom row style:
#   "rose"    = overlaid circular histograms per HRT (respects year wrap-around),
#               each HRT's circular-mean timing marked as a radial pointer;
#   "polar"   = one point per HRT (angle = mean timing, radius = concentration r);
#   "boxplot" = your original linear doy boxplot.
BOTTOM_ROW = "rose"
N_ROSE_BINS = 24          # angular bins for the rose (24 = ~half-month; try 12 for coarser)
ROSE_STYLE = "filled"    # "outline" = coloured step outline per HRT; "filled" = translucent wedges
ROSE_SCALE = "hrt"        # "hrt" = each HRT scaled to its own maximum (shape comparable);
                          # "region" = longest wedge in the region reaches the outer circle
ROSE_OUTLINE_LW = 1.6
ROSE_FILL_ALPHA = 0.40
DIFFUSE_RING = 0.70       # dashed circle at the 'diffuse' threshold of r; None to switch off
 
# Averaged lines (rows a-b) and the rose mean pointers get a dark halo so the
# palest HRT's mean stays visible. Set MEAN_OUTLINE = False to switch it off.
MEAN_OUTLINE = True
mean_lw = 2.2
mean_outline_color = "0.5"   # halo shade: 0 = black, 1 = white (this is a COLOUR, not a size)
mean_outline_pad = 0.8        # halo thickness past the line (smaller = thinner outline)
mean_stroke = ([pe.withStroke(linewidth=mean_lw + mean_outline_pad,
                              foreground=mean_outline_color)]
               if MEAN_OUTLINE else None)
 
# ---- Row 1 (a) options -------------------------------------------------------
#   Q_ROW = "flow"  : mean monthly Q in mm/d (current figure)
#   Q_ROW = "parde" : Pardé coefficients (monthly Q / annual Q) -> amplitude matches the seasonality label
Q_ROW = "flow"
# list the median Pardé range of each HRT (= the value the seasonality label is based on)
ANNOTATE_PARDE = True
#   "above"  = one row of values between title and panel (never overlaps data);
#   "inside" = stacked list with H labels inside the panel at PARDE_LEGEND_LOC
PARDE_LEGEND_POS = "above"
PARDE_LEGEND_LOC = "upper right"   # only used for "inside"
PARDE_LEGEND_FONTSIZE = 10
PARDE_YMAX = None                  # None = automatic (shared across regions), or e.g. 5
PARDE_HEADROOM = 1.05              # space above the data (raise to ~1.4 for "inside")


row1_data = monthly_mean if Q_ROW == "flow" else parde_monthly
if Q_ROW == "parde" and PARDE_YMAX is None:
    # shared y-limit: highest value that will be drawn (band top, or mean if no band)
    top = 0.0
    for region in region_order:
        df_r = region_data[region]
        for hrt in df_r["HRT"].unique():
            st = [s for s in df_r.index[df_r["HRT"] == hrt] if s in parde_monthly.columns]
            if not st:
                continue
            arr = parde_monthly[st].to_numpy()
            v = (np.nanpercentile(arr, PCTL[1], axis=1).max() if PLOT_PERCENTILE_BAND and len(st) > 1
                 else np.nanmean(arr, axis=1).max())
            top = max(top, v)
    PARDE_YMAX = np.ceil(top * PARDE_HEADROOM * 2) / 2   # round up to 0.5
row1_ylabel = (r"$H_Q$ (mm d$^{-1}$)" if Q_ROW == "flow"
               else r"$H_{\mathrm{Pardé}}$ (-)")   # monthly Pardé coefficient; the range is printed above

month_ticks = [1, 6, 12]
month_labels = ['Jan', 'Jul', 'Dec']
global_max_qmean = 10
global_min_fdc, global_max_fdc = 1e-2, 1e2
row1_ymax = global_max_qmean if Q_ROW == "flow" else PARDE_YMAX
 
label_fontsize = 14
tick_fontsize = 11
title_fontsize = 12
 
row_features = ["baseflow_index", "autocorr_lag30", "Flashiness_index"]
row_ylabels = [r"$H_{\mathrm{BFI}}$ (-)", r"$H_{\mathrm{AC}_{30}}$ (-)", r"$H_{\mathrm{RBI}}$ (-)"]
 
global_max_flashiness = max(
    region_data[region]["Flashiness_index"].max()
    for region in region_order
)
ylims = {
    "baseflow_index": (0, 1),
    "autocorr_lag30": (0, 1),
    "Flashiness_index": (0, global_max_flashiness),
}
 
# month ring for the polar bottom row
_month_doy = [1, 32, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335]
_month_lab = ['J', 'F', 'M', 'A', 'M', 'J', 'J', 'A', 'S', 'O', 'N', 'D']
 
row_axes = []
fig = plt.figure(figsize=(34, 22))
gs = gridspec.GridSpec(6, 8, figure=fig, hspace=0.45, wspace=0.35)
 
for col, region in enumerate(region_order):
    df = region_data[region]
    colors = regions_cfg[region]["colors"]
    hrt_vals = sorted(df["HRT"].unique())
    palette = {hrt: colors[i] for i, hrt in enumerate(hrt_vals)}
 
    # --- Row 1: monthly mean Q (mm/d) or Pardé coefficients (-) ---
    ax = fig.add_subplot(gs[0, col])
    if Q_ROW == "parde":
        ax.axhline(1, color="0.6", ls=":", lw=1, zorder=1)   # = annual mean flow
    for hrt in hrt_vals:
        stations = fdc_by_region[region][hrt]["stations"]
        c = palette[hrt]
        if PLOT_INDIVIDUAL_CATCHMENTS:
            for station in stations:
                ax.plot(row1_data[station], c=c, alpha=0.15, linewidth=0.7)
        if PLOT_PERCENTILE_BAND and len(stations) > 1:
            arr = row1_data[stations].to_numpy()
            p_lo = np.nanpercentile(arr, PCTL[0], axis=1)
            p_hi = np.nanpercentile(arr, PCTL[1], axis=1)
            ax.fill_between(row1_data.index, p_lo, p_hi, color=c, alpha=0.20, linewidth=0)
        cluster_mean = row1_data[stations].mean(axis=1)
        ax.plot(cluster_mean, c=c, linewidth=mean_lw, path_effects=mean_stroke, zorder=5)

    if ANNOTATE_PARDE:
        # one entry per HRT: coloured line + median Pardé range of its catchments
        handles = [Line2D([0], [0], color=palette[h], lw=mean_lw + 1,
                          path_effects=mean_stroke) for h in hrt_vals]
        medians = [df.loc[df['HRT'] == h, 'Parde_range'].median() for h in hrt_vals]
        if PARDE_LEGEND_POS == "above":
            # one row between title and panel: never covers data
            labs = [f"{m:.2f}" for m in medians]
            ax.legend(handles, labs, loc="lower center", bbox_to_anchor=(0.5, 1.0),
                      ncol=len(hrt_vals), fontsize=PARDE_LEGEND_FONTSIZE,
                      frameon=False, handlelength=1.0, handletextpad=0.3,
                      columnspacing=0.8, borderaxespad=0.1)
        else:
            labs = [f"H{int(h) + 1}  {m:.2f}" for h, m in zip(hrt_vals, medians)]
            ax.legend(handles, labs, title=r"$H_{\mathrm{R(Pardé)}}$", loc=PARDE_LEGEND_LOC,
                      fontsize=PARDE_LEGEND_FONTSIZE, title_fontsize=PARDE_LEGEND_FONTSIZE,
                      frameon=False, handlelength=1.2, handletextpad=0.5,
                      labelspacing=0.2, borderaxespad=0.3)

    ax.set_ylim(0, row1_ymax)
    ax.set_title(col_title(region), fontsize=title_fontsize,
                 pad=22 if (ANNOTATE_PARDE and PARDE_LEGEND_POS == "above") else 6)
    ax.set_xticks(month_ticks)
    ax.set_xticklabels(month_labels, fontsize=tick_fontsize)
    ax.tick_params(axis='y', labelsize=tick_fontsize)
    if col == 0:
        ax.set_ylabel(row1_ylabel, fontsize=label_fontsize)
        ax.set_xlabel('Month', fontsize=label_fontsize)
        row_axes.append(ax)
 
    # --- Row 2: flow duration curve ---
    ax = fig.add_subplot(gs[1, col])
    for hrt in hrt_vals:
        c = palette[hrt]
        curves = fdc_by_region[region][hrt]["all"]
        if PLOT_INDIVIDUAL_CATCHMENTS:
            for flows in curves:
                ax.plot(exceedance_common, flows, c=c, alpha=0.15, linewidth=0.7)
        if PLOT_PERCENTILE_BAND and len(curves) > 1:
            stack = np.vstack(curves)
            p_lo = np.nanpercentile(stack, PCTL[0], axis=0)
            p_hi = np.nanpercentile(stack, PCTL[1], axis=0)
            ax.fill_between(exceedance_common, p_lo, p_hi, color=c, alpha=0.20, linewidth=0)
        # mean FDC - now INSIDE the hrt loop so every HRT gets its mean line
        ax.plot(exceedance_common, fdc_by_region[region][hrt]["mean"], c=c,
                linewidth=mean_lw, path_effects=mean_stroke, zorder=5)
    ax.semilogy()
    ax.set_ylim(global_min_fdc, global_max_fdc)
    ax.yaxis.set_major_locator(LogLocator(numticks=3))
    ax.set_xticks([0, 0.5, 1.0])
    ax.set_xticklabels(["0", "0.5", "1"], fontsize=tick_fontsize)
    ax.tick_params(axis='y', labelsize=tick_fontsize)
    if col == 0:
        ax.set_ylabel(r"$H_{FDC}$ (-)", fontsize=label_fontsize)
        ax.set_xlabel('Exceedance P (-)', fontsize=label_fontsize)
        row_axes.append(ax)
 
    # --- Rows 3-5: BFI / autocorr30 / flashiness boxplots ---
    for r, (feature, ylabel) in enumerate(zip(row_features, row_ylabels), start=2):
        ax = fig.add_subplot(gs[r, col])
        sns.boxplot(x="HRT", y=feature, data=df, hue="HRT", order=hrt_vals,
                    hue_order=hrt_vals, palette=colors[:len(hrt_vals)],
                    legend=False, dodge=False, ax=ax,
                    showfliers=False, width=0.6, capprops={"linewidth": 0})
        ax.set_ylim(ylims[feature])
        ax.set_xlabel(f"{code_disp(region)}.H", fontsize=label_fontsize)
        ax.set_xticks(range(len(hrt_vals)))
        ax.set_xticklabels([int(x) + 1 for x in hrt_vals])
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.tick_params(axis='y', labelsize=tick_fontsize)
        if col == 0:
            ax.set_ylabel(ylabel, fontsize=label_fontsize)
            row_axes.append(ax)
        else:
            ax.set_ylabel("")
 
    # --- Row 6: timing of high flows ---
    if BOTTOM_ROW == "rose":
        ax = fig.add_subplot(gs[5, col], projection="polar")
        ax.set_theta_zero_location("N")       # Jan at top
        ax.set_theta_direction(-1)            # clockwise through the year
        ax.set_xticks([2 * np.pi * (d - 1) / 365 for d in _month_doy])
        ax.set_xticklabels(_month_lab, fontsize=tick_fontsize - 2)
 
        bin_edges = np.linspace(0, 2 * np.pi, N_ROSE_BINS + 1)
        bar_width = np.diff(bin_edges)
        plotted, fracs = [], {}
        for hrt in hrt_vals:
            days = df.loc[df["HRT"] == hrt, "hq_day"].dropna().to_numpy()
            if len(days) == 0:
                continue
            plotted.append(hrt)
            ang = 2 * np.pi * (days % 365) / 365
            counts, _ = np.histogram(ang, bins=bin_edges)
            fracs[hrt] = counts / counts.sum()    # share within the HRT, so HRTs are comparable
        region_max = max(f.max() for f in fracs.values()) if fracs else 1.0
        for hrt in plotted:
            # "hrt": longest wedge of each HRT reaches the outer circle (shape only);
            # "region": longest wedge in the region does (HRTs comparable in height)
            scale = fracs[hrt].max() if ROSE_SCALE == "hrt" else region_max
            vals = fracs[hrt] / scale if scale > 0 else fracs[hrt]
            if ROSE_STYLE == "filled":
                ax.bar(bin_edges[:-1], vals, width=bar_width, align="edge", bottom=0.0,
                       color=palette[hrt], alpha=ROSE_FILL_ALPHA, edgecolor="none", zorder=2)
            else:
                # closed step outline: flat arc across each bin, radial jumps between bins
                th = np.repeat(bin_edges, 2)[1:-1]
                rr = np.repeat(vals, 2)
                th = np.append(th, th[0])
                rr = np.append(rr, rr[0])
                ax.plot(th, rr, color=palette[hrt], lw=ROSE_OUTLINE_LW, zorder=3,
                        path_effects=[pe.withStroke(linewidth=ROSE_OUTLINE_LW + 0.8,
                                                    foreground=mean_outline_color)]
                        if MEAN_OUTLINE else None)
        if DIFFUSE_RING is not None:
            ring = np.linspace(0, 2 * np.pi, 361)
            ax.plot(ring, np.full_like(ring, DIFFUSE_RING), color="0.35", ls="--",
                    lw=0.9, zorder=4)
        # circular-mean per HRT: dot at (mean angle, resultant length r).
        # radius now MEANS concentration - far from centre = tightly seasonal
        # timing, near centre = spread across the year (mean angle less meaningful).
        for hrt in plotted:
            days = df.loc[df["HRT"] == hrt, "hq_day"].dropna().to_numpy()
            theta, r = circular_mean_r(days)
            ax.plot([theta], [r], marker="o", color=palette[hrt], markersize=9,
                    markeredgecolor="0.2", markeredgewidth=0.7, zorder=6, clip_on=False)
        ax.set_ylim(0, 1)      # shared 0..1 radial scale (wedge = fraction per bin; dot = r)
        ax.set_yticks([])
        # region code below the circle (near Jul) so it clears the row above
        ax.text(0.5, -0.18, code_disp(region), transform=ax.transAxes,
                ha="center", va="top", fontsize=tick_fontsize)
        if col == 0:
            row_axes.append(ax)
 
    elif BOTTOM_ROW == "polar":
        ax = fig.add_subplot(gs[5, col], projection="polar")
        ax.set_theta_zero_location("N")     # Jan at top
        ax.set_theta_direction(-1)          # clockwise through the year
        ax.set_xticks([2 * np.pi * (d - 1) / 365 for d in _month_doy])
        ax.set_xticklabels(_month_lab, fontsize=tick_fontsize - 2)
        ax.set_ylim(0, 1.05)
        ax.set_yticks([0.5, 1.0])
        ax.set_yticklabels(["0.5", "1"], fontsize=tick_fontsize - 3)
        ax.tick_params(pad=0)
        for hrt in hrt_vals:
            days = df.loc[df["HRT"] == hrt, "hq_day"].dropna().to_numpy()
            if len(days) == 0:
                continue
            theta, r = circular_mean_r(days)
            ax.plot([theta], [r], marker="o", color=palette[hrt], markersize=11,
                    markeredgecolor="k", markeredgewidth=0.6, zorder=5, clip_on=False)
        ax.text(0.5, -0.18, code_disp(region), transform=ax.transAxes,
                ha="center", va="top", fontsize=tick_fontsize)
        if col == 0:
            row_axes.append(ax)
 
    else:  # "boxplot" - your original
        ax = fig.add_subplot(gs[5, col])
        sns.boxplot(x="HRT", y="hq_day", data=df, hue="HRT", order=hrt_vals,
                    hue_order=hrt_vals, palette=colors[:len(hrt_vals)],
                    legend=False, dodge=False, ax=ax,
                    showfliers=False, width=0.6, capprops={"linewidth": 0})
        ax.set_ylim(0, 366)
        ax.set_yticks([0, 152, 335])
        ax.set_yticklabels(['Jan', 'Jul', 'Dec'], fontsize=tick_fontsize)
        ax.set_xlabel(f"{code_disp(region)}.H", fontsize=label_fontsize)
        ax.set_xticks(range(len(hrt_vals)))
        ax.set_xticklabels([int(x) + 1 for x in hrt_vals])
        if col == 0:
            ax.set_ylabel(r"$H_{t(Q_H)}$ (doy)", fontsize=label_fontsize)
            row_axes.append(ax)
        else:
            ax.set_ylabel("")
 
labels = ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)"]
for ax, label in zip(row_axes, labels):
    pos = ax.get_position()
    fig.text(pos.x0 - 0.03, pos.y1, label, fontsize=18)
 
plt.show()
fig.savefig(rf'{OUT_DIR}/Figures/region_hrt_signatures_v3_{Q_ROW}'
            rf'{"_annot" if ANNOTATE_PARDE else ""}.png',
            dpi=300, bbox_inches='tight')
