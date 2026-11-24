# -*- coding: utf-8 -*-
"""
Created on Mon Oct 19 15:33:03 2026

@author: juliarudlang
"""

#%% Paths - set these two folders before running (see README.md)
from pathlib import Path
DATA_DIR = Path(r"C:\path\to\input_data")   # the data/ folder of the repository (all data are read from here)
OUT_DIR  = Path(r"C:\path\to\results")      # results and figures are written here
for _sub in ["Check", "Figures"] + [f"CC{i}" for i in range(1, 9)]:   # figure folders
    (OUT_DIR / _sub).mkdir(parents=True, exist_ok=True)



#%%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['mathtext.default'] = 'regular'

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
#%%
# ------------------------------------------------------------------ settings
SIGS = {                      # column            : short name in table/plot
    "Parde_range":       "Parde",
    "baseflow_index":    "BFI",
    "autocorr_lag30":     "AC30",
    "Flashiness_index":  "RBI",
    "gini_mean":         "GC",
    "lq_freq":           "f_QL",
    "zero_q_freq":       "f_Q0",
}
 
# provisional thresholds (dashed lines in the plot, classes in the table)
THRESH = {
    "Parde": ([0.95, 1.4, 1.85, 2.5], ["weak", "moderate", "strong", "very strong", "extreme"]),
    "BFI":   ([0.55, 0.70], ["low", "intermediate", "high"]),
    "RBI":   ([0.16, 0.30], ["damped", "moderate", "flashy"]),
    "GC":    ([0.50], ["", "high variability"]),
}
 
REGION_COLORS = {             # main colour of each region's ramp (matches the map)
    "CC1": "#D870B0", "CC2": "#1f77b4", "CC3": "#401830", "CC4": "#20B2AA",
    "CC5": "#EDB830", "CC6": "#ff7f0e", "CC7": "#8878E0", "CC8": "#C83030",
}
 
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
          "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
 
 
# ------------------------------------------------------------------ helpers
def circ_mean_doy(sin, cos):
    """Circular mean day of year from per-catchment sin/cos (a plain median of doy
    breaks for Dec/Jan peaks)."""
    ang = np.arctan2(np.nanmean(sin), np.nanmean(cos))
    return (ang % (2 * np.pi)) * 365.25 / (2 * np.pi)
 
 
def doy_to_month(doy):
    return MONTHS[min(int(doy // 30.44), 11)]
 
 
def classify(value, cuts, names):
    return names[int(np.searchsorted(cuts, value, side="right"))]
 
 
# ------------------------------------------------------------------ table
rows = []
for region in region_order:
    df = region_data[region]
    hrts = sorted(df["HRT"].dropna().unique())
    offset = 1 if min(hrts) == 0 else 0          # 0-based labels -> H1, H2, ...
    for h in hrts:
        g = df[df["HRT"] == h]
        row = {"region": region, "HRT": f"{region}.H{int(h) + offset}", "n": len(g)}
        for col, name in SIGS.items():
            if col in g:
                row[name] = g[col].median()
                row[name + "_q25"] = g[col].quantile(0.25)
                row[name + "_q75"] = g[col].quantile(0.75)
        row["tQH_doy"] = circ_mean_doy(g["hq_sin"], g["hq_cos"])
        row["tQL_doy"] = circ_mean_doy(g["lq_sin"], g["lq_cos"])
        # timing concentration across catchments (1 = all same day, ~0 = diffuse)
        row["tQH_R"] = np.hypot(g["hq_sin"].mean(), g["hq_cos"].mean())
        rows.append(row)
 
med = pd.DataFrame(rows).set_index("HRT")
 
# timing as month, plus provisional classes
med["tQH"] = med["tQH_doy"].apply(doy_to_month)
med["tQL"] = med["tQL_doy"].apply(doy_to_month)
for name, (cuts, names) in THRESH.items():
    med[name + "_class"] = med[name].apply(classify, args=(cuts, names))
 
show = ["n", "Parde", "Parde_class", "tQH", "tQH_R", "tQL", "BFI", "BFI_class",
        "AC30", "RBI", "RBI_class", "GC", "f_QL", "f_Q0"]
pd.set_option("display.width", 200)
print(med[show].round(2).to_string())
med.round(3).to_csv(rf"{OUT_DIR}/Figures/HRT_medians_all_regions.csv")
 
 
# ------------------------------------------------------------------ plot
# one panel per signature: median (dot) + IQR (bar) per HRT, coloured by region
panels = ["Parde", "BFI", "RBI", "AC30", "GC", "f_QL"]
fig, axes = plt.subplots(1, len(panels), figsize=(3.0 * len(panels), 0.32 * len(med) + 1.5),
                         sharey=True)
y = np.arange(len(med))[::-1]
 
for ax, name in zip(axes, panels):
    for yi, (hrt, r) in zip(y, med.iterrows()):
        c = REGION_COLORS.get(r["region"], "grey")
        ax.plot([r[name + "_q25"], r[name + "_q75"]], [yi, yi], color=c, lw=2, alpha=0.5)
        ax.plot(r[name], yi, "o", color=c, mec="k", mew=0.4, ms=6)
    if name in THRESH:
        for cut in THRESH[name][0]:
            ax.axvline(cut, color="k", ls="--", lw=0.8)
    ax.set_title(name)
    ax.grid(axis="x", lw=0.3, alpha=0.5)
 
# light separators between regions
bounds = np.cumsum(med.groupby("region", sort=False).size().values)[:-1]
for ax in axes:
    for b in bounds:
        ax.axhline(len(med) - b - 0.5, color="grey", lw=0.5)
 
axes[0].set_yticks(y)
axes[0].set_yticklabels(med.index)
fig.tight_layout()
fig.savefig(rf"{OUT_DIR}/Figures/HRT_medians_all_regions.png", dpi=300)
plt.show()
