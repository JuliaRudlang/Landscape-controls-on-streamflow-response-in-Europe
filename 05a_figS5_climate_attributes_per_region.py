# -*- coding: utf-8 -*-
"""
Created on Mon Oct 19 10:41:15 2026

@author: juliarudlang
"""

#%% Paths - set these two folders before running (see README.md)
from pathlib import Path
DATA_DIR = Path(r"C:\path\to\input_data")   # the data/ folder of the repository (all data are read from here)
OUT_DIR  = Path(r"C:\path\to\results")      # results and figures are written here
for _sub in ["Check", "Figures"] + [f"CC{i}" for i in range(1, 9)]:   # figure folders
    (OUT_DIR / _sub).mkdir(parents=True, exist_ok=True)


#%% Boxplots of climate attributes per climatic region (supplement figure)
import math
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

CSV_PATH = rf'{DATA_DIR}/climate_regions.csv'
OUT_PATH = rf'{OUT_DIR}/Figures/boxplot_CC8_climate.png'

REGION_COL = 'CC8_remapped'      # labels 0-7 in the file, shown as C1-C8
VAR_SYM = r'\sigma'              # superscript used for standard deviations, e.g. C^sigma_Ea
DAYS_PER_YEAR = 365.25

climate_coords = pd.read_csv(CSV_PATH, encoding='utf-8').set_index('basin_id')

color_mapping2 = ['#D870B0', '#1f77b4', '#401830', '#20B2AA',
                  '#EDB830', '#ff7f0e', '#8878E0', '#C83030']

region_names = {
    1: 'Cold Alpine', 2: 'Cool maritime', 3: 'Sub-arctic Nordic',
    4: 'Transitional temperate', 5: 'Humid continental', 6: 'Warm temperate',
    7: 'Continental', 8: 'Mediterranean',
}

#%% Derived attributes: variance -> standard deviation, sin/cos -> day of year
df = climate_coords.copy()

# Interannual variances -> standard deviations (units are no longer squared)
variance_cols = {
    'Ea_var': 'Ea_std', 'pet_var': 'pet_std', 'PL_var': 'PL_std',
    'PM_var': 'PM_std', 'PS_var': 'PS_std',
    'var_PL_annual_days': 'std_PL_annual_days',
    'var_annual_max_wd': 'std_annual_max_wd',
    'var_annual_days_wd': 'std_annual_days_wd',
    'interannual_var_fraction_snow': 'interannual_std_fraction_snow',
}
for var_col, std_col in variance_cols.items():
    df[std_col] = np.sqrt(df[var_col])

# Circular variances (dimensionless, 0-1) -> square root, also 0-1
circ_cols = {
    'circular_var_timing_PL': 'circ_std_timing_PL',
    'circ_var_timing_max_wd': 'circ_std_timing_max_wd',
    'circ_var_first_negative_WD': 'circ_std_first_negative_WD',
    'circ_var_last_negative_WD': 'circ_std_last_negative_WD',
}
for var_col, std_col in circ_cols.items():
    df[std_col] = np.sqrt(df[var_col])

# Timing: angle = 2*pi*doy/365.25 counted from 1 January
# (checked: gives early July for C1 and November for C8 for the P_L maximum)
timing_pairs = {'PL': 'PL_doy', 'wd_max': 'wd_max_doy',
                'First_wd': 'First_wd_doy', 'Last_wd': 'Last_wd_doy'}
for prefix, doy_col in timing_pairs.items():
    theta = np.arctan2(df[f'{prefix}_sin'], df[f'{prefix}_cos'])
    doy = (theta / (2 * np.pi) * DAYS_PER_YEAR) % DAYS_PER_YEAR
    # Unwrap around the all-catchment circular mean, so a box that crosses
    # 31 Dec / 1 Jan is not split into two ends of the axis
    mu = (np.arctan2(np.sin(theta).mean(), np.cos(theta).mean())
          / (2 * np.pi) * DAYS_PER_YEAR) % DAYS_PER_YEAR
    half = DAYS_PER_YEAR / 2
    df[doy_col] = mu + ((doy - mu + half) % DAYS_PER_YEAR) - half

doy_cols = set(timing_pairs.values())

#%% Labels and units for every plotted attribute: column -> (label, unit)
S = VAR_SYM
climate_labels = {
    # Energy and temperature
    'T_mean':        (r'$C_T$', r'($^{\circ}$C)'),
    'T_range':       (r'$C_{\mathrm{R(T)}}$', r'($^{\circ}$C)'),
    'pet_mean':      (r'$C_{\mathrm{Ep}}$', r'(mm d$^{-1}$)'),
    'pet_std':       (rf'$C^{{{S}}}_{{\mathrm{{Ep}}}}$', r'(mm d$^{-1}$)'),
    'SI_PET':        (r'$C_{\phi(\mathrm{Ep})}$', '(-)'),
    'Ea_mean':       (r'$C_{\mathrm{Ea}}$', r'(mm d$^{-1}$)'),
    'Ea_std':        (rf'$C^{{{S}}}_{{\mathrm{{Ea}}}}$', r'(mm d$^{-1}$)'),
    'aridity':       (r'$C_{\mathrm{AI}}$', '(-)'),
    # Liquid precipitation: amount and seasonality
    'PL_mean':       (r'$C_{P_L}$', r'(mm d$^{-1}$)'),
    'PL_std':        (rf'$C^{{{S}}}_{{P_L}}$', r'(mm d$^{-1}$)'),
    'p_seasonality': (r'$C_{\phi(P)}$', '(-)'),
    'phi_P_PET':     (r'$C_{\Delta \phi(P,\mathrm{Ep})}$', '(-)'),
    'PL_doy':        (r'$C_{\mathrm{t}(P_{L,max})}$', '(doy)'),
    'circ_std_timing_PL': (rf'$C^{{{S}}}_{{\mathrm{{t}}(P_{{L,max}})}}$', '(-)'),
    # Liquid precipitation: frequency and intensity
    'annual_intensity_PL_median': (r'$C_{\mathrm{I}(P_L)}$', r'(mm yr$^{-1}$)'),
    'median_PL_annual_days':      (r'$C_{\mathrm{N}(P_L)}$', '(d)'),
    'std_PL_annual_days':         (rf'$C^{{{S}}}_{{\mathrm{{N}}(P_L)}}$', '(d)'),
    'hpl_freq':      (r'$C_{\mathrm{f}(P_{LH})}$', r'(d yr$^{-1}$)'),
    'hpl_dur':       (r'$C_{\mathrm{D}(P_{LH})}$', '(d)'),
    'lpl_freq':      (r'$C_{\mathrm{f}(P_{LL})}$', r'(d yr$^{-1}$)'),
    'lpl_dur':       (r'$C_{\mathrm{D}(P_{LL})}$', '(d)'),
    # Snow
    'annual_median_fraction_snow':   (r'$C_{\mathrm{F(Snow)}}$', '(-)'),
    'interannual_std_fraction_snow': (rf'$C^{{{S}}}_{{\mathrm{{F(Snow)}}}}$', '(-)'),
    'PM_mean':       (r'$C_{P_M}$', r'(mm d$^{-1}$)'),
    'PM_std':        (rf'$C^{{{S}}}_{{P_M}}$', r'(mm d$^{-1}$)'),
    'annual_intensity_PM_median': (r'$C_{\mathrm{I}(P_M)}$', r'(mm yr$^{-1}$)'),
    'PS_std':        (rf'$C^{{{S}}}_{{P_S}}$', r'(mm d$^{-1}$)'),
    # Water deficit
    'median_annual_max_wd':  (r'$C_{\mathrm{WD}_{Max}}$', '(mm)'),
    'std_annual_max_wd':     (rf'$C^{{{S}}}_{{\mathrm{{WD}}_{{Max}}}}$', '(mm)'),
    'Longterm_Median_Duration_wd':      (r'$C_{\mathrm{D(WD)}}$', '(d)'),
    'annual_longest_wd_periods_median': (r'$C_{\mathrm{D(WD_{Max})}}$', '(d)'),
    'Median_annual_days_wd': (r'$C_{\mathrm{N(WD_{Max})}}$', '(d)'),
    'std_annual_days_wd':    (rf'$C^{{{S}}}_{{\mathrm{{N(WD_{{Max}})}}}}$', '(d)'),
    'median_declining_slope_max_wd': (r'$C_{\mathrm{S_D}(WD_{Max})}$', r'($^{\circ}$)'),
    'median_uprising_slope_max_wd':  (r'$C_{\mathrm{S_R}(WD_{Max})}$', r'($^{\circ}$)'),
    'wd_max_doy':            (r'$C_{\mathrm{t}(WD_{Max})}$', '(doy)'),
    'circ_std_timing_max_wd':     (rf'$C^{{{S}}}_{{\mathrm{{t}}(WD_{{Max}})}}$', '(-)'),
    'First_wd_doy':          (r'$C_{\mathrm{t}(WD_{First})}$', '(doy)'),
    'circ_std_first_negative_WD': (rf'$C^{{{S}}}_{{\mathrm{{t}}(WD_{{First}})}}$', '(-)'),
    'Last_wd_doy':           (r'$C_{\mathrm{t}(WD_{Last})}$', '(doy)'),
    'circ_std_last_negative_WD':  (rf'$C^{{{S}}}_{{\mathrm{{t}}(WD_{{Last}})}}$', '(-)'),
}

#%% Plot order: one grid, filled row by row (original attribute order;
# variances replaced by standard deviations, sin/cos pairs by one doy panel)
N_COLS = 4
plot_order = [
    'pet_mean', 'aridity', 'p_seasonality', 'T_range',
    'SI_PET', 'phi_P_PET', 'annual_intensity_PM_median', 'annual_median_fraction_snow',
    'interannual_std_fraction_snow', 'annual_intensity_PL_median', 'Ea_std', 'Ea_mean',
    'pet_std', 'PL_std', 'PM_std', 'PS_std',
    'PL_doy', 'median_PL_annual_days', 'std_PL_annual_days', 'hpl_freq',
    'hpl_dur', 'lpl_freq', 'lpl_dur', 'T_mean',
    'PL_mean', 'circ_std_timing_PL', 'Longterm_Median_Duration_wd', 'annual_longest_wd_periods_median',
    'median_annual_max_wd', 'std_annual_max_wd', 'Median_annual_days_wd', 'std_annual_days_wd',
    'median_declining_slope_max_wd', 'median_uprising_slope_max_wd',
    'circ_std_first_negative_WD', 'circ_std_last_negative_WD',
    'wd_max_doy', 'circ_std_timing_max_wd', 'PM_mean', 'First_wd_doy',
    'Last_wd_doy',
]

# Font sizes chosen for a figure ~18 in wide, printed at ~7 in (page width)
FS_NAME, FS_UNIT, FS_TICK, FS_LEGEND = 22, 16, 16, 18
FS_XTICK = 13.5

#%% Day-of-year axis: ticks at round day numbers, wrapping 365 -> 1 Jan
def set_doy_ticks(ax):
    """Ticks at multiples of `step` days of the year. Values were unwrapped
    around the circular mean, so the axis can run past 365 (or below 0);
    labels show the day of year, with the year boundary labelled 365."""
    lo, hi = ax.get_ylim()
    span = hi - lo
    step = 30 if span < 120 else 60 if span < 240 else 100
    ticks = []
    for n in (-1, 0, 1):
        base = n * DAYS_PER_YEAR
        ticks.append(base)                                  # year boundary
        ticks += [base + k * step for k in range(1, int(365 // step) + 1)
                  if k * step < 365 - 0.4 * step]           # skip ticks too close to 365
    ticks = sorted(t for t in ticks if lo <= t <= hi)
    ax.set_yticks(ticks)
    ax.set_yticklabels([f'{round(t % DAYS_PER_YEAR) or 365}' for t in ticks])
    ax.set_ylim(lo, hi)


#%% Plot
regions = sorted(df[REGION_COL].unique())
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
                        showfliers=False, showcaps=False,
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

        if attr in doy_cols:
            set_doy_ticks(ax)

        name, unit = climate_labels[attr]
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
