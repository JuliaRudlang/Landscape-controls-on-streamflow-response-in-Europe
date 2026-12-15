# -*- coding: utf-8 -*-
"""
Created on Mon May 25 14:14:56 2026

@author: juliarudlang
"""

#%% Paths - set these two folders before running (see README.md)
from pathlib import Path
DATA_DIR = Path(r"C:\path\to\input_data")   # the data/ folder of the repository (all data are read from here)
OUT_DIR  = Path(r"C:\path\to\results")      # results and figures are written here
for _sub in ["Check", "Figures"] + [f"CC{i}" for i in range(1, 9)]:   # figure folders
    (OUT_DIR / _sub).mkdir(parents=True, exist_ok=True)



#%% Load in packages
import math
import random
import re
import warnings
from collections import Counter
from pathlib import Path
import cartopy
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib
import matplotlib as mpl
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from esda.moran import Moran
from libpysal.weights import KNN
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, Normalize, to_hex, to_rgb, to_rgba
from matplotlib.ticker import FormatStrFormatter, MaxNLocator
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, auc, confusion_matrix, f1_score, precision_recall_fscore_support, roc_curve
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import label_binarize
warnings.simplefilter(action='ignore', category=Warning)     # Module useful for taking out some unecessary warnings





#%%
hydro_sing_clustered= pd.read_csv(rf'{DATA_DIR}/hrt_labels_CC3.csv', encoding='utf-8') # the clustered version
hydro_sing_clustered.set_index("basin_id", inplace=True)

#%% Load the climate and landscape data
file_path = rf'{DATA_DIR}/climate_landscape_attributes.csv'

# Read the file
climate_landscape = pd.read_csv(file_path)
climate_landscape.set_index("basin_id", inplace=True)

#%%
climate_landscape_subset = climate_landscape.loc[climate_landscape.index.intersection(hydro_sing_clustered.index)]
#%% Create a colour scheme for the 10 HRTs for all figures
color_mapping2 = [
     '#E8D8E4',  # 
     #'#C8A8C0',  # 
     '#A07898',  # 
     #'#784870',   # / 
     '#401830'  # 
 ]
                  
                  
# Create a dictionary to map cluster labels (0-9) to colors in color_mapping2
cluster_color_map = {cluster: color for cluster, color in enumerate(color_mapping2)}

# Print the cluster-color mapping to know which cluster gets which color
for cluster, color in cluster_color_map.items():
    print(f'Cluster {cluster} -> Color {color}')
    

#%% Redefine the colour map
#Create a colour scheme for the 10 HRTs for all figures
color_mapping7 =  [
     '#E8D8E4',  # 
     #'#C8A8C0',  # 
     '#A07898',  # 
     #'#784870',   # / 
     '#401830'  # 
 ]
                  
                  
# Create a dictionary to map cluster labels (0-9) to colors in color_mapping2
cluster_color_map = {cluster: color for cluster, color in enumerate(color_mapping7)}

# Print the cluster-color mapping to know which cluster gets which color
for cluster, color in cluster_color_map.items():
    print(f'Cluster {cluster} -> Color {color}')


#%% Define the column where the cluster labels are found:
num_cluster = "C_k3_remapped"   


#%% Only landscape attributes
Landscape_df = climate_landscape_subset.drop(columns={'pet_mean', 'aridity', 'p_seasonality', 'T_range', 'SI_PET',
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

#%% # Labels into categories: More detailed
human_influence = ['Irr_median', 'reservoir_storage', 'lakes_area_relative_to_catchA', 'mean_Artifical_Surfaces', 'mean_Agricultural_areas']

landcover = ['fraction_treecover', 'mean_Forest', 'mean_Scrub', 'mean_Open_natural_areas', 'mean_Wetlands']

vegetation_static = ['LAI_median', 'NDVI_median']
vegetation_dynamic = ['LAI_parde_range', 'NDVI_parde_range','LAI_variance','NDVI_variance']

soil_geology = ['frac_sand_gravel',  'frac_silt_clay',  'frac_organic_content_median',  'soil_twac_median',  'soil_bulk_density_median', 'soil_root_depth_median',  'Sandstones',  'Mudstones',  'Carbonates',  'Other/lowperm',  'cont_high_perm',  'cont_medium_perm',  'cont_low_perm',  'cont_verylow_perm',  'bedrock_depth']

climate = ['pet_mean', 'aridity', 'p_seasonality', 'T_range', 'SI_PET',
       'phi_P_PET', 'Ea_var', 'Ea_mean', 'pet_var', 'T_mean' ]

pliquid = ['PL_mean','PL_var', 'PL_sin','PL_cos', 'median_PL_annual_days', 'var_PL_annual_days', 'hpl_freq','annual_intensity_PL_median','hpl_dur', 'lpl_freq', 'lpl_dur','circular_var_timing_PL']

water_deficit = ['Longterm_Median_Duration_wd',
       'annual_longest_wd_periods_median', 'median_annual_max_wd',
       'var_annual_max_wd', 'Median_annual_days_wd', 'var_annual_days_wd',
       'median_declining_slope_max_wd', 'median_uprising_slope_max_wd',
       'circ_var_first_negative_WD', 'circ_var_last_negative_WD', 'wd_max_sin',
       'wd_max_cos', 'circ_var_timing_max_wd', 'First_wd_sin', 'First_wd_cos', 'Last_wd_sin', 'Last_wd_cos']

snow = ['PM_var', 'PS_var', 'annual_median_fraction_snow', 'interannual_var_fraction_snow',
       'longest_duration_annual_snow_cover_median',
       'Median_mean_Annual_Duration_Snow_cover', 'annual_intensity_PM_median','PM_mean']

topography = [ 'ele_mt_mean', 'slp_dg_mean',
       'flat_area_fra', 'steep_area_fra', 'elon_ratio', 'strm_dens']


#%% # Map attribute names to the variables for nicer name visualisation
feature_name_mapping = {
    'pet_mean' : r"$C_{\mathrm{Ep}}$", 
    'aridity' : r"$C_{\mathrm{AI}}$",
    'p_seasonality': r"$C_{\phi(P)}$", 
    'T_range': r"$C_{\mathrm{R(T)}}$", 
    'SI_PET': r"$C_{\phi(\mathrm{Ep})}$",
    'phi_P_PET': r"$C_{\Delta \phi(P,\mathrm{Ep})}$", 
    'annual_intensity_PM_median': r"$C_{\mathrm{I}(P_M)}$",
    'annual_median_fraction_snow' : r"$C_{\mathrm{F(Snow)}}$", 
    'interannual_var_fraction_snow' : r"$C_{\mathrm{V(F(Snow))}}$",
    'longest_duration_annual_snow_cover_median' : r"$C_{\mathrm{D(SnowC_{Max})}}$",
    'Median_mean_Annual_Duration_Snow_cover' : r"$C_{\mathrm{D(SnowC)}}$", 
    'annual_intensity_PL_median' : r"$C_{\mathrm{I}(P_L)}$",
    'Ea_var' : r"$C_{\mathrm{V(Ea)}}$", 
    'Ea_mean' : r"$C_{\mathrm{Ea}}$", 
    'pet_var' : r"$C_{\mathrm{V(Ep)}}$", 
    'PL_var' : r"$C_{\mathrm{V(P_L)}}$", 
    'PM_var' : r"$C_{\mathrm{V(P_M)}}$", 
    'PS_var' : r"$C_{\mathrm{V(P_S)}}$", 

    'PL_sin' : r"$C_{\mathrm{t}(P_{L, max})_{\mathrm{WS}}}$",
    'PL_cos' : r"$C_{\mathrm{t}(P_{L,max})_{\mathrm{SA}}}$", 

    'median_PL_annual_days' : r"$C_{\mathrm{N}(P_L)}$", 
    'var_PL_annual_days' : r"$C_{\mathrm{V}(\mathrm{N}(P_L))}$", 

    'hpl_freq' : r"$C_{\mathrm{f}(P_{LH})}$",
    'hpl_dur' : r"$C_{\mathrm{D}(P_{LH})}$", 
    'lpl_freq' : r"$C_{\mathrm{f}(P_{LL})}$", 
    'lpl_dur' : r"$C_{\mathrm{D}(P_{LL})}$", 

    'T_mean' : r"$C_T$", 
    'PL_mean' : r"$C_{P_L}$",

    'circular_var_timing_PL' : r"$C_{\mathrm{V}(\mathrm{t}(P_L))}$", 

    'Longterm_Median_Duration_wd' : r"$C_{\mathrm{D(WD)}}$",
    'annual_longest_wd_periods_median' : r"$C_{\mathrm{D(WD_{Max})}}$", 
    'median_annual_max_wd' : r"$C_{\mathrm{WD}_{Max}}$",
    'var_annual_max_wd' : r"$C_{\mathrm{V}(\mathrm{WD}_{Max})}$", 
    'Median_annual_days_wd' : r"$C_{\mathrm{N(WD_{Max})}}$", 
    'var_annual_days_wd' : r"$C_{\mathrm{V(N(WD_{Max}))}}$",

    'median_declining_slope_max_wd' : r"$C_{\mathrm{S_D}(WD_{Max})}$", 
    'median_uprising_slope_max_wd' : r"$C_{\mathrm{S_R}(WD_{Max})}$",

    'circ_var_first_negative_WD' : r"$C_{\mathrm{V}(\mathrm{t}(WD_{First}))}$", 
    'circ_var_last_negative_WD': r"$C_{\mathrm{V}(\mathrm{t}(WD_{Last}))}$", 

    'wd_max_sin' : r"$C_{\mathrm{t}(WD_{Max})_{\mathrm{WS}}}$",
    'wd_max_cos' : r"$C_{\mathrm{t}(WD_{Max})_{\mathrm{SA}}}$", 
    'circ_var_timing_max_wd' : r"$C_{\mathrm{V(t(WD_{Max}))}}$",

    'PM_mean' : r"$C_{P_M}$",

    'First_wd_sin' : r"$C_{\mathrm{t}(WD_{First})_{\mathrm{WS}}}$", 
    'First_wd_cos' : r"$C_{\mathrm{t}(WD_{First})_{\mathrm{SA}}}$", 
    'Last_wd_sin' : r"$C_{\mathrm{t}(WD_{Last})_{\mathrm{WS}}}$", 
    'Last_wd_cos' : r"$C_{\mathrm{t}(WD_{Last})_{\mathrm{SA}}}$", 

    'LAI_parde_range' : r"$V_{\mathrm{R(LAI_{Parde})}}$", 
    'NDVI_parde_range' : r"$V_{\mathrm{R(NDVI_{Parde})}}$",

    'LAI_variance' : r"$V_{\mathrm{V(LAI)}}$",
    'NDVI_variance' :  r"$V_{\mathrm{V(NDVI)}}$",

    'LAI_median' : r"$V_{\mathrm{LAI}}$", 
    'NDVI_median' : r"$V_{\mathrm{NDVI}}$",

    'fraction_treecover': r"$V_{\mathrm{F(TC)}}$", 
    'mean_Forest' : r"$V_{\mathrm{F(Forest)}}$", 
    'mean_Scrub' : r"$V_{\mathrm{F(Shrub)}}$", 
    'mean_Open_natural_areas' : r"$V_{\mathrm{F(Open)}}$", 
    'mean_Wetlands' : r"$V_{\mathrm{F(Wetland)}}$", 

    'Irr_median' : r"$A_{\mathrm{Irr}}$", 
    'reservoir_storage' : r"$SW_{\mathrm{ResStorage}}$", 
    'lakes_area_relative_to_catchA' : r"$SW_{\mathrm{Lake_A}}$", 
    'mean_Artifical_Surfaces' : r"$A_{\mathrm{F(AS)}}$", 
    'mean_Agricultural_areas' : r"$A_{\mathrm{F(Agri)}}$",

    'frac_sand_gravel' : r"$S_{\mathrm{F(SG)}}$",  
    'frac_silt_clay' : r"$S_{\mathrm{F(SC)}}$",  
    'frac_organic_content_median' : r"$S_{\mathrm{F(OC)}}$",  
    'soil_twac_median' : r"$S_{\mathrm{TWAC}}$",  
    'soil_bulk_density_median' : r"$S_{\mathrm{SBD}}$", 
    'soil_root_depth_median' : r"$S_{\mathrm{RD}}$", 

    'Sandstones' : r"$G_{\mathrm{F(SS)}}$",  
    'Mudstones' : r"$G_{\mathrm{F(MS)}}$",  
    'Carbonates' : r"$G_{\mathrm{F(C)}}$",  
    'Other/lowperm' : r"$G_{\mathrm{F(LP)}}$",  
    'cont_high_perm' : r"$G_{\mathrm{F(Perm_H)}}$",  
    'cont_medium_perm' : r"$G_{\mathrm{F(Perm_M)}}$",  
    'cont_low_perm' : r"$G_{\mathrm{F(Perm_L)}}$",  
    'cont_verylow_perm' : r"$G_{\mathrm{F(Perm_{VL})}}$",  

    'bedrock_depth' : r"$G_{\mathrm{BD}}$",

    'ele_mt_mean' : r"$T_{\mathrm{Elev}}$", 
    'slp_dg_mean' : r"$T_{\mathrm{Slp}}$",

    'flat_area_fra' : r"$T_{\mathrm{F(A_F)}}$", 
    'steep_area_fra' : r"$T_{\mathrm{F(A_S)}}$", 
    'elon_ratio' : r"$T_{\mathrm{ER}}$", 
    'strm_dens' : r"$T_{\mathrm{DD}}$"
}


#%%
attributes_units = {
    'mean_Artifical_Surfaces' : '(-)',
    'mean_Agricultural_areas' : '(–)',
    'mean_Wetlands': '(–)',
    'LAI_median': '(-)',

    'LAI_variance' : '(-)',
    'NDVI_median' : '(-)',

    'NDVI_variance': '(-)',
    'Irr_median' : '(-)',
    'LAI_parde_range' : '(-)',
    'NDVI_parde_range' : '(-)',

    'mean_Forest' : '(-)',
    'mean_Scrub' : '(-)',
    'mean_Open_natural_areas' : '(-)',

    'frac_sand_gravel' : '(-)',

    'frac_silt_clay' : '(–)',
    'frac_organic_content_median' : '(–)',
    'soil_twac_median' : '(mm)',

    'soil_bulk_density_median' : '(g cm$^{-3}$)',
    'soil_root_depth_median' : '(cm)',

    'fraction_treecover' : '(-)',
    'Sandstones' : '(-)',
    'Mudstones' : '(–)',

    'Carbonates': '(-)',
    'Other/lowperm' : '(–)',

    'cont_high_perm' : '(-)',
    'cont_medium_perm' : '(-)',
    'cont_low_perm' : '(-)',
    'cont_verylow_perm' : '(-)',

    'bedrock_depth' : '(m)',
    'ele_mt_mean' : '(m)',
    'slp_dg_mean' : r'($^\circ$)',
    'flat_area_fra' : '(-)',

    'steep_area_fra' : '(-)',
    'elon_ratio' : '(-)',
    'strm_dens' : '(km km$^{-2}$)',

    'reservoir_storage': '(mm)',
    'lakes_area_relative_to_catchA': '(–)'
}

#%%

landscapesub = Landscape_df.copy()
landscapesub[num_cluster] = hydro_sing_clustered[num_cluster]

#%%
landscapeF = [
    # Vegetation
    'LAI_parde_range',
    'NDVI_parde_range',
    'LAI_variance',
    'NDVI_variance',
    'LAI_median',
    'NDVI_median',
    'fraction_treecover',
    'mean_Forest',
    'mean_Scrub',
    'mean_Open_natural_areas',
    'mean_Wetlands',
    # Anthropogenic
    'Irr_median',
    'mean_Artifical_Surfaces',
    'mean_Agricultural_areas',
    # Surface water
    'reservoir_storage',
    'lakes_area_relative_to_catchA',
    # Soils
    'frac_sand_gravel',
    'frac_silt_clay',
    'frac_organic_content_median',
    'soil_twac_median',
    'soil_bulk_density_median',
    'soil_root_depth_median',
    # Geology
    'Sandstones',
    'Mudstones',
    'Carbonates',
    'Other/lowperm',
    'cont_high_perm',
    'cont_medium_perm',
    'cont_low_perm',
    'cont_verylow_perm',
    'bedrock_depth',
    # Topography
    'ele_mt_mean',
    'slp_dg_mean',
    'flat_area_fra',
    'steep_area_fra',
    'elon_ratio',
    'strm_dens',
]

#%% Boxplot for all hydrological signatures.  NEED CHANGE of variables

# Lake area is stored in per mille (lakes_tot_area * 10**3 / area_calc);
# divide by 1000 to plot it as a fraction (0-1) of catchment area
plot_df = climate_landscape_subset.copy()
plot_df['lakes_area_relative_to_catchA'] = plot_df['lakes_area_relative_to_catchA'] / 1000

plot_df[num_cluster] = hydro_sing_clustered[num_cluster]

cluster_id = 3  # change for other climate clusters
regimes = sorted(plot_df[num_cluster].unique())
regime_labels = [f"C{cluster_id}.H{k+1}" for k in range(len(regimes))]

n_vars = 37
n_cols = 4
n_rows = math.ceil(n_vars / n_cols)

fig, axes = plt.subplots(
    n_rows, n_cols, figsize=(28, 33),
    constrained_layout=False
)

axes = axes.flatten()

for i, signature in enumerate(landscapeF[:n_vars]):
    nice_name = feature_name_mapping.get(signature, signature)
    unit = attributes_units.get(signature, '')

    # --- Boxplot ---
    sns.boxplot(
    x=num_cluster, y=signature, data=plot_df, order=regimes,
    palette=color_mapping7, ax=axes[i],
    width=0.8, showfliers=False, showcaps=False, linewidth=0.6)

    # x axis ticks (same on every panel)
    axes[i].set_xticks(range(len(regime_labels)))
    axes[i].set_xticklabels(regime_labels)
    axes[i].tick_params(axis='x', labelsize=12)

    # REMOVE default x- and y-axis labels
    axes[i].set_xlabel("")
    axes[i].set_ylabel("")

   
    #  y axis custom labels

    # Position of the y-label block (closer to y-axis)
    NAME_X = -0.32   # main label
    UNIT_X = -0.22     # unit label (further left)

    # Add the signature name
    axes[i].text(
        NAME_X, 0.5, nice_name,
        transform=axes[i].transAxes,
        rotation=90, va='center', ha='center',
        fontsize=24
    )

    # Add unit, with more vertical space between labels
    axes[i].text(
        UNIT_X, 0.5, f"{unit}",
        transform=axes[i].transAxes,
        rotation=90, va='center', ha='center',
        fontsize=16
    )

    # Style ticks
    axes[i].tick_params(axis='both', labelsize=20, length=6, width=1)

# Remove unused axes
for j in range(n_vars, len(axes)):
    fig.delaxes(axes[j])

# More horizontal space for y-labels
plt.subplots_adjust(hspace=0.35, wspace=0.47)

#Save figure
plt.savefig(rf'{OUT_DIR}/CC3/boxplot_Landscape.png', bbox_inches='tight', dpi=300)


#%% Boxplot for all hydrological signatures.  NEED CHANGE of variables

n_vars = 37
n_cols = 4
n_rows = math.ceil(n_vars / n_cols)

fig, axes = plt.subplots(
    n_rows, n_cols, figsize=(28, 33),
    constrained_layout=False
)

axes = axes.flatten()

for i, signature in enumerate(landscapeF[:n_vars]):
    nice_name = feature_name_mapping.get(signature, signature)
    unit = attributes_units.get(signature, '')

    # --- Boxplot ---
    sns.boxplot(
        x=num_cluster, y=signature, data=landscapesub, #change here!!
        palette=color_mapping7, ax=axes[i],
        width=0.8, showfliers=False, showcaps=False, linewidth=0.6
    )

    # x axis ticks
    if i == 0:
        axes[i].set_xticklabels(range(1, 11))
        axes[i].tick_params(axis='x', labelsize=20)
    else:
        axes[i].set_xticklabels([])

    # REMOVE default x- and y-axis labels
    axes[i].set_xlabel("")
    axes[i].set_ylabel("")

   
    #  y axis custom labels

    # Position of the y-label block (closer to y-axis)
    NAME_X = -0.32   # main label
    UNIT_X = -0.22     # unit label (further left)

    # Add the signature name
    axes[i].text(
        NAME_X, 0.5, nice_name,
        transform=axes[i].transAxes,
        rotation=90, va='center', ha='center',
        fontsize=24
    )

    # Add unit, with more vertical space between labels
    axes[i].text(
        UNIT_X, 0.5, f"{unit}",
        transform=axes[i].transAxes,
        rotation=90, va='center', ha='center',
        fontsize=16
    )

    # Style ticks
    axes[i].tick_params(axis='both', labelsize=20, length=6, width=1)

# Remove unused axes
for j in range(n_vars, len(axes)):
    fig.delaxes(axes[j])

# More horizontal space for y-labels
plt.subplots_adjust(hspace=0.35, wspace=0.47)

#Save figure
plt.savefig(rf'{OUT_DIR}/CC3/boxplot_Landscape_k3.png', bbox_inches='tight', dpi=300)

#%%

HOLDOUT_FRACTION = 0.15
REGION_NAME      = "CC3"   # ← change per region
N_CLASSES        = 3        # ← change per region
N_SPLITS         = 5

X_full = Landscape_df.copy()
y_full = hydro_sing_clustered[num_cluster].copy()  #CHANGE HERE

X_dev, X_holdout, y_dev, y_holdout = train_test_split(
    X_full, y_full,
    test_size=HOLDOUT_FRACTION,
    random_state=42,
    stratify=y_full
)

print("=== Data split summary ===")
print(f"  Development set : {len(X_dev):>5}  catchments")
print(f"  Held-out set    : {len(X_holdout):>5}  catchments")
print(f"\nClass proportions (should be similar):")
print(f"  Dev     : {y_dev.value_counts(normalize=True).sort_index().round(3).to_dict()}")
print(f"  Holdout : {y_holdout.value_counts(normalize=True).sort_index().round(3).to_dict()}")

coords_dev = hydro_sing_clustered.loc[X_dev.index, ['lon_snap', 'lat_snap']].values


#%% Map
coords_val = hydro_sing_clustered.loc[X_dev.index, ['lon_snap', 'lat_snap']]
catch_val = hydro_sing_clustered.loc[y_dev.index, [num_cluster]]

longitudes = coords_val['lon_snap']
latitudes = coords_val['lat_snap']
cluster = catch_val[num_cluster]  # CHANGE HERE
# Total number of catchments
total_catchments = 323    ##CHANGE HERE
cluster_colors = [color_mapping2[c] for c in cluster]  # cluster = 0..6 (or 1..7)
                 
# Create a colormap directly from your fixed colors
cmap_sr = ListedColormap(color_mapping2[:])  # Adjust the slice if fewer colors are needed
bounds = np.linspace(0, 3, 4) # Change here
norm = mpl.colors.BoundaryNorm(bounds, cmap_sr.N)

fig = plt.figure(figsize=(7, 7))  # width ~12 cm
ax = plt.axes(projection=ccrs.PlateCarree())
ax.coastlines()
ax.add_feature(cartopy.feature.OCEAN, zorder=100, facecolor='powderblue', alpha=0.2, edgecolor='k', linewidth=0.0008)
ax.set_global()
ax.set_xlim(-28, 35)
ax.set_ylim(34, 72)


ax.scatter(longitudes, latitudes, c=cluster_colors, s=6, edgecolors='face', linewidths=0.05)
    
# Inset colorbar below the map
sc = plt.cm.ScalarMappable(cmap=cmap_sr, norm=norm)
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
cax = inset_axes(ax,
                 width="143%",  # width relative to axes (adjust as needed)
                 height="4%",  # thickness
                 loc='lower center',
                 bbox_to_anchor=(0.15, -0.075, 0.7, 1),  # left, bottom, width, height relative to ax
                 bbox_transform=ax.transAxes)

cbar = plt.colorbar(sc, cax=cax, orientation='horizontal')
cbar.set_ticks(np.arange(0.5, 3.5, 1)) #CHANGE HERE
cbar.set_ticklabels(np.arange(1, 4)) #CHSANGE HERE
cbar.ax.tick_params(labelsize=8)
cbar.set_label(f'Hydrological groups of {REGION_NAME} validation set')  #CHANGE HERE
for spine in cbar.ax.spines.values():
    spine.set_linewidth(0.5)


# ADD THIS SECTION FOR THE HISTOGRAM INSET:
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

inset_ax = inset_axes(ax, width="12%", height="35%", loc='lower left',
                      bbox_to_anchor=(0.09, 0.05, 1, 1), bbox_transform=ax.transAxes)

sns.countplot(x = num_cluster, data = catch_val,  # CHANGE HWERE
              palette=color_mapping2[:], saturation=1, ax=inset_ax)  # CHANGE HWERE

for spine in inset_ax.spines.values():
    spine.set_linewidth(0.5)   # thinner box lines

inset_ax.set_xlabel('', fontsize=6)
inset_ax.set_ylabel('$n$ catchments', fontsize=7)#$n$
inset_ax.set_yticks(np.arange(0, 200, 50))    ##CHANGE HERE
inset_ax.tick_params(axis='both', labelsize=8)

inset_ax.set_xticks([])
inset_ax.set_xticklabels([])

# Secondary y-axis for percentage
def counts_to_percent(count):
    return (count / total_catchments) * 100

def percent_to_counts(percent):
    return percent * total_catchments / 100
# Secondary y-axis
secax = inset_ax.secondary_yaxis('right', functions=(counts_to_percent, percent_to_counts))
secax.tick_params(axis='y', labelsize=8)
secax.set_yticks(np.arange(5, 60, 10))
secax.set_yticklabels([f'{int(p)}%' for p in np.arange(5, 60, 10)])
# Thinner spines for the secondary y-axis
for spine in secax.spines.values():
    spine.set_linewidth(0.5)


plt.savefig(rf'{OUT_DIR}/{REGION_NAME}/map_validation_set.png',bbox_inches='tight',dpi=300)   
#%% Map
coords_hold = hydro_sing_clustered.loc[X_holdout.index, ['lon_snap', 'lat_snap']]
catch = hydro_sing_clustered.loc[y_holdout.index, [num_cluster]]

longitudes = coords_hold['lon_snap']
latitudes = coords_hold['lat_snap']
cluster = catch[num_cluster]  # CHANGE HERE
# Total number of catchments
total_catchments = 57    ##CHANGE HERE
cluster_colors = [color_mapping2[c] for c in cluster]  # cluster = 0..6 (or 1..7)
                 
# Create a colormap directly from your fixed colors
cmap_sr = ListedColormap(color_mapping2[:])  # Adjust the slice if fewer colors are needed
bounds = np.linspace(0, 3, 4) # Change here
norm = mpl.colors.BoundaryNorm(bounds, cmap_sr.N)

fig = plt.figure(figsize=(7, 7))  # width ~12 cm
ax = plt.axes(projection=ccrs.PlateCarree())
ax.coastlines()
ax.add_feature(cartopy.feature.OCEAN, zorder=100, facecolor='powderblue', alpha=0.2, edgecolor='k', linewidth=0.0008)
ax.set_global()
ax.set_xlim(-28, 35)
ax.set_ylim(34, 72)


ax.scatter(longitudes, latitudes, c=cluster_colors, s=6, edgecolors='face', linewidths=0.05)
    
# Inset colorbar below the map
sc = plt.cm.ScalarMappable(cmap=cmap_sr, norm=norm)
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
cax = inset_axes(ax,
                 width="143%",  # width relative to axes (adjust as needed)
                 height="4%",  # thickness
                 loc='lower center',
                 bbox_to_anchor=(0.15, -0.075, 0.7, 1),  # left, bottom, width, height relative to ax
                 bbox_transform=ax.transAxes)

cbar = plt.colorbar(sc, cax=cax, orientation='horizontal')
cbar.set_ticks(np.arange(0.5, 3.5, 1)) #CHANGE HERE
cbar.set_ticklabels(np.arange(1, 4)) #CHSANGE HERE
cbar.ax.tick_params(labelsize=8)
cbar.set_label(f'Hydrological groups of {REGION_NAME} holdout set')  #CHANGE HERE
for spine in cbar.ax.spines.values():
    spine.set_linewidth(0.5)


# ADD THIS SECTION FOR THE HISTOGRAM INSET:
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

inset_ax = inset_axes(ax, width="12%", height="35%", loc='lower left',
                      bbox_to_anchor=(0.09, 0.05, 1, 1), bbox_transform=ax.transAxes)

sns.countplot(x = num_cluster, data = catch,  # CHANGE HWERE
              palette=color_mapping2[:], saturation=1, ax=inset_ax)  # CHANGE HWERE

for spine in inset_ax.spines.values():
    spine.set_linewidth(0.5)   # thinner box lines

inset_ax.set_xlabel('', fontsize=6)
inset_ax.set_ylabel('$n$ catchments', fontsize=7)#$n$
inset_ax.set_yticks(np.arange(0, 30, 10))    ##CHANGE HERE
inset_ax.tick_params(axis='both', labelsize=8)

inset_ax.set_xticks([])
inset_ax.set_xticklabels([])

# Secondary y-axis for percentage
def counts_to_percent(count):
    return (count / total_catchments) * 100

def percent_to_counts(percent):
    return percent * total_catchments / 100
# Secondary y-axis
secax = inset_ax.secondary_yaxis('right', functions=(counts_to_percent, percent_to_counts))
secax.tick_params(axis='y', labelsize=8)
secax.set_yticks(np.arange(5, 60, 10))
secax.set_yticklabels([f'{int(p)}%' for p in np.arange(5, 60, 10)])
# Thinner spines for the secondary y-axis
for spine in secax.spines.values():
    spine.set_linewidth(0.5)


plt.savefig(rf'{OUT_DIR}/{REGION_NAME}/map_holdout_set.png',bbox_inches='tight',dpi=300)   
#%%

landscapesub = X_dev.copy()
landscapesub[num_cluster] = y_dev

#%% Boxplot for all hydrological signatures.  NEED CHANGE of variables

n_vars = 37
n_cols = 4
n_rows = math.ceil(n_vars / n_cols)

fig, axes = plt.subplots(
    n_rows, n_cols, figsize=(28, 33),
    constrained_layout=False
)

axes = axes.flatten()

for i, signature in enumerate(landscapeF[:n_vars]):
    nice_name = feature_name_mapping.get(signature, signature)

    # --- Boxplot ---
    sns.boxplot(
        x=num_cluster, y=signature, data=landscapesub, #change here!!
        palette=color_mapping7, ax=axes[i],
        width=0.8, showfliers=False, showcaps=False, linewidth=0.6
    )

    # x axis ticks
    if i == 0:
        axes[i].set_xticklabels(range(1, 11))
        axes[i].tick_params(axis='x', labelsize=20)
    else:
        axes[i].set_xticklabels([])

    # REMOVE default x- and y-axis labels
    axes[i].set_xlabel("")
    axes[i].set_ylabel("")

   
    #  y axis custom labels

    # Position of the y-label block (closer to y-axis)
    NAME_X = -0.32   # main label
    UNIT_X = -0.22     # unit label (further left)

    # Add the signature name
    axes[i].text(
        NAME_X, 0.5, nice_name,
        transform=axes[i].transAxes,
        rotation=90, va='center', ha='center',
        fontsize=24
    )

    # Add unit, with more vertical space between labels
   # axes[i].text(
    #)

    # Style ticks
    axes[i].tick_params(axis='both', labelsize=20, length=6, width=1)

# Remove unused axes
for j in range(n_vars, len(axes)):
    fig.delaxes(axes[j])

# More horizontal space for y-labels
plt.subplots_adjust(hspace=0.35, wspace=0.47)

#Save figure
plt.savefig(rf'{OUT_DIR}/{REGION_NAME}/boxplot_Landscape_validation.png', bbox_inches='tight', dpi=300)


#%% Fine Tuning of the model
# Optional and slow (5000 Monte Carlo realisations). The final hyperparameters (Table S3) are
# entered by hand in the cross-validation cell ('1-L'), so you can skip the cells from here up to '1-L'.
# Storage for results
all_results_10 = []

random.seed(42)
np.random.seed(42)

#Split the data
X_train, X_test, y_train, y_test = train_test_split(X_dev, y_dev, test_size=0.2, random_state=42, stratify=y_dev)

# Define parameter grid
param_ranges = {
    'n_estimators': (25, 500),         # inclusive bounds
    'max_depth': (3, 20), # in the case of hrt 2 with few samples to input features, we decrease the upper bound for max depth to aboid memorization
    'min_samples_split': (2, 20),
    'min_samples_leaf': (5, 30),
    'max_features': (0.1, 0.4)   # fraction of total features (climate and landscape)
}

# Iterations 
n_iterations = 5000
for i in range(n_iterations):
    # Randomly sample parameters
   # Sampling random integers from the range in each iteration
    params = {
        'n_estimators': random.randint(*param_ranges['n_estimators']),
        'max_depth': random.randint(*param_ranges['max_depth']),
        'min_samples_split': random.randint(*param_ranges['min_samples_split']),
        'min_samples_leaf': random.randint(*param_ranges['min_samples_leaf']),
        'max_features': random.uniform(*param_ranges['max_features'])
    }

    # Train model
    model = RandomForestClassifier(
        n_estimators=params['n_estimators'],
        max_depth=params['max_depth'],
        min_samples_split=params['min_samples_split'],
        min_samples_leaf=params['min_samples_leaf'],
        max_features=params['max_features'],
        random_state=42,
        class_weight='balanced', 
        n_jobs=-1
    )
    model.fit(X_train, y_train)

    # Compute training accuracy
    train_acc = model.score(X_train, y_train)
    test_acc = model.score(X_test, y_test)
    gap = train_acc - test_acc
    
        
    y_pred = model.predict(X_test)
    f1_macro = f1_score(y_test, y_pred, average='macro')
    
    #Store results
    all_results_10.append({
        'train_acc': train_acc,
        'test_acc': test_acc,
        'gap': gap,
        'f1_macro': f1_macro,
        'params': params
    })
    
    
    # Progress print

    if (i + 1) % 100 == 0:
        print(f"[{i+1}] test_acc={test_acc:.3f}, "
              f"f1_macro={f1_macro:.3f}, "
              f"gap={gap:.3f}")


# Save results
results_df_10 = pd.DataFrame(all_results_10)

results_df_10.to_csv(rf'{OUT_DIR}/rf_hyperparameter_search_{REGION_NAME}.csv')

#%%  Load
rf_run = pd.read_csv(rf'{OUT_DIR}/rf_hyperparameter_search_{REGION_NAME}.csv')
#%%
plt.scatter(rf_run['train_acc'], rf_run['test_acc'])
plt.plot([0.2, 1], [0.2, 1], 'k--')
plt.xlim(0.3, 1)
plt.ylim(0.3, 1)
plt.ylabel('Validation accuracy (-)')
plt.xlabel('Training accuracy (-)')

plt.savefig(rf'{OUT_DIR}/{REGION_NAME}/5000RF_clusters_v2.png', dpi=300, bbox_inches='tight')

#%% The model that has the least overfitting (equal to or less than 0.1)
low_overfit = results_df_10[
    results_df_10['gap'] <= 0.10
]
#%% The find the top perfomes based on the 90% quantile
top_models = low_overfit[
    low_overfit['test_acc'] >= low_overfit['test_acc'].quantile(0.90)
]

#%%
params_df = top_models['params'].apply(pd.Series)
#%% Within th best perfoming model, take the median of the parameters
best_params = {
    'n_estimators': int(params_df['n_estimators'].median()),
    'max_depth': int(params_df['max_depth'].median()),
    'min_samples_split': int(params_df['min_samples_split'].median()),
    'min_samples_leaf': int(params_df['min_samples_leaf'].median()),
    'max_features': params_df['max_features'].median()
}

print(f"{best_params}")

#%% 1-L
# Landscape


# =============================================================================
# SETUP
# =============================================================================
# =============================================================================
kf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=42)

train_scores, test_scores   = [], []
precisions, recalls, f1s    = [], [], []
cumulative_cm = np.zeros((N_CLASSES, N_CLASSES), dtype=int)
fold_cms      = []
y_pred_full   = pd.Series(index=X_dev.index, dtype=int)   

all_y_test, all_y_pred, all_y_score = [], [], []

mean_fpr        = np.linspace(0, 1, 100)
fpr_dict        = {i: [] for i in range(N_CLASSES)}
tpr_dict        = {i: [] for i in range(N_CLASSES)}
auc_dict        = {i: [] for i in range(N_CLASSES)}
tpr_interp_dict = {i: [] for i in range(N_CLASSES)}
all_folds_roc   = []

shap_values_all     = []
y_test_all_shap     = []
X_test_all_shap     = []
expected_values_all = []


# =============================================================================
#   CROSS-VALIDATION LOOP — runs on X_dev / y_dev only
# =============================================================================
for fold, (train_idx, test_idx) in enumerate(kf.split(X_dev, y_dev)):  

    X_train, X_test = X_dev.iloc[train_idx], X_dev.iloc[test_idx]
    y_train, y_test = y_dev.iloc[train_idx], y_dev.iloc[test_idx]

    # ---- train ----
    model = RandomForestClassifier(
        n_estimators=124, max_depth=10,
        min_samples_split=12, min_samples_leaf=13,
        max_features=0.23386613315170054,
        min_weight_fraction_leaf=0.0,
        class_weight='balanced',
        n_jobs=-1, random_state=42
    )
    model.fit(X_train, y_train)

    # ---- predictions & scores ----
    y_test_pred = model.predict(X_test)
    y_score     = model.predict_proba(X_test)

    all_y_test.append(y_test)
    all_y_pred.append(y_test_pred)
    all_y_score.append(y_score)
    y_pred_full.loc[X_test.index] = y_test_pred

    train_scores.append(model.score(X_train, y_train))
    test_scores.append(model.score(X_test, y_test))

    # ---- confusion matrix ----
    cm = confusion_matrix(y_test, y_test_pred, labels=np.arange(N_CLASSES))
    fold_cms.append(cm)
    cumulative_cm += cm

    # ---- ROC ----
    y_test_bin  = label_binarize(y_test, classes=np.arange(N_CLASSES))
    fold_roc_data = []
    for i in range(N_CLASSES):
        fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_score[:, i])
        roc_auc      = auc(fpr, tpr)
        fold_roc_data.append((fpr, tpr, roc_auc))
        fpr_dict[i].append(fpr)
        tpr_dict[i].append(tpr)
        auc_dict[i].append(roc_auc)
        interp_tpr    = np.interp(mean_fpr, fpr, tpr)
        interp_tpr[0] = 0.0
        tpr_interp_dict[i].append(interp_tpr)
    all_folds_roc.append(fold_roc_data)

    # ---- SHAP ----
    explainer = shap.TreeExplainer(model)
    expected_values_all.append(np.array(explainer.expected_value))

    print(f"\nFold {fold+1} baselines:")
    print(f"  Raw expected_value: {explainer.expected_value}")
    for cls in range(N_CLASSES):
        n_cls = (y_train == cls).sum()
        print(f"  HRT {cls}: n_train = {n_cls}")

    shap_vals = explainer.shap_values(X_test)
    print("Raw SHAP shape:", np.array(shap_vals).shape)

    if isinstance(shap_vals, list):
        shap_array = np.stack(shap_vals, axis=-1)
    else:
        shap_vals = np.array(shap_vals)
        if shap_vals.shape == (X_test.shape[0], X_test.shape[1], N_CLASSES):
            shap_array = shap_vals
        elif shap_vals.shape == (N_CLASSES, X_test.shape[0], X_test.shape[1]):
            shap_array = np.transpose(shap_vals, (1, 2, 0))
        elif shap_vals.shape == (N_CLASSES, X_test.shape[1], X_test.shape[0]):
            shap_array = np.transpose(shap_vals, (2, 1, 0))
        else:
            raise ValueError(f"Unexpected SHAP shape: {shap_vals.shape}")

    assert shap_array.shape == (X_test.shape[0], X_test.shape[1], N_CLASSES), \
        f"Still wrong shape after fix: {shap_array.shape}"

    shap_values_all.append(shap_array)
    y_test_all_shap.append(y_test.values)
    X_test_all_shap.append(X_test)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_test_pred, average='macro'
    )
    precisions.append(precision)
    recalls.append(recall)
    f1s.append(f1)

    print(f"Fold {fold+1}  |  train acc: {train_scores[-1]:.4f}  |  test acc: {test_scores[-1]:.4f}")
    print(f"\nFold {fold+1} class distribution:")
    print(y_test.value_counts(normalize=True).sort_index())

 
# =============================================================================
# SUMMARY METRICS
# =============================================================================
print(f"\nAverage Precision:        {np.mean(precisions):.3f} ± {np.std(precisions):.3f}")
print(f"Average Recall:           {np.mean(recalls):.3f} ± {np.std(recalls):.3f}")
print(f"Average F1 Score:         {np.mean(f1s):.3f} ± {np.std(f1s):.3f}")
print(f"Average test accuracy:    {np.mean(test_scores):.3f} ± {np.std(test_scores):.3f}")
print(f"Average training accuracy:{np.mean(train_scores):.3f} ± {np.std(train_scores):.3f}")

cm_avg = cumulative_cm.astype(float) / cumulative_cm.sum(axis=1, keepdims=True) * 100
 
# =============================================================================
# MORAN'S I 
# =============================================================================
residuals    = (y_pred_full.loc[y_dev.index] != y_dev).astype(int)
coords_array = hydro_sing_clustered.loc[X_dev.index, ['lon_snap', 'lat_snap']].values
w = KNN.from_array(coords_array, k=8)
w.transform = 'r'
mi = Moran(residuals.values, w)
print(f"\nMoran's I (CV residuals): {mi.I:.4f}  |  p-value: {mi.p_sim:.4f}")
 
# =============================================================================
# SHAP POST-PROCESSING
# =============================================================================
 
# Concatenate across all folds → single arrays
 
# ---- helper: mean |SHAP| per feature, for one class or globally ----
shap_concat = np.concatenate(shap_values_all, axis=0)
y_concat    = np.concatenate(y_test_all_shap, axis=0)
X_concat    = pd.concat(X_test_all_shap)

feature_names = list(X_dev.columns)

def mean_abs_shap(shap_array_3d, class_idx=None):
    if class_idx is None:
        return np.abs(shap_array_3d).mean(axis=(0, 2))
    else:
        return np.abs(shap_array_3d[:, :, class_idx]).mean(axis=0)

baseline_per_sample = np.concatenate([
    np.tile(ev, (shap_values_all[f].shape[0], 1))
    for f, ev in enumerate(expected_values_all)
])

# Alignment sanity check
y_pred_arr_check = y_pred_full.loc[X_concat.index].values.astype(int)
np.random.seed(0)
sample_idx = np.random.choice(len(y_concat), size=50, replace=False)
mismatches = 0
for i in sample_idx:
    probs = [baseline_per_sample[i, c] + shap_concat[i, :, c].sum() for c in range(N_CLASSES)]
    if np.argmax(probs) != y_pred_arr_check[i]:
        mismatches += 1
assert mismatches == 0, f"{mismatches}/50 mismatches — SHAP/prediction alignment broken!"
print(f"✓ Alignment verified: SHAP reconstruction matches predictions for all 50 sampled catchments.")

#%% save the shap
REGION_NAME = "CC3"   # <-- change per region when you run this in each script
OUT_PATH = rf"{OUT_DIR}/shap_summary_{REGION_NAME}.csv"

# shap_concat: from your TreeExplainer, either a list of (n_samples, n_features)
# arrays (one per class) or a single (n_samples, n_features, n_classes) array -
# handle both since different shap versions return different shapes.
if isinstance(shap_concat, list):
    shap_per_class = shap_concat
else:
    shap_per_class = [shap_concat[:, :, c] for c in range(shap_concat.shape[2])]

classes = sorted(np.unique(y_concat))#classes = sorted(y_concat.unique())   # HRT labels, in the same order shap_per_class is indexed

records = []
for class_idx, hrt_label in enumerate(classes):
    mask = (y_concat.values == hrt_label) if hasattr(y_concat, "values") else (np.array(y_concat) == hrt_label)
    hrt_mean_abs_shap = np.abs(shap_per_class[class_idx][mask]).mean(axis=0)
    for feat, val in zip(X_concat.columns, hrt_mean_abs_shap):
        records.append({
            "region": REGION_NAME,
            "HRT": hrt_label,
            "feature": feat,
            "mean_abs_shap": val,
        })

shap_summary = pd.DataFrame(records)
shap_summary.to_csv(OUT_PATH, index=False)
print(f"Saved {len(shap_summary)} rows to {OUT_PATH}")
#%% test to see if we are in probability space
i = 0
k = 0

print(
    explainer.expected_value[k]
    + shap_vals[i,:,k].sum()
)

print(
    model.predict_proba(X_test.iloc[[i]])[0,k]
)

#%%
hydro_dev = hydro_sing_clustered.loc[X_dev.index].copy()
#%%

legend_patches = [
    mpatches.Patch(color='#2E8B57', label='Vegetation & Landcover'),
    mpatches.Patch(color='#A6D854', label='Vegetation & Landcover Static'),
    mpatches.Patch(color='saddlebrown', label='Soil, Geology & Topography'),
    mpatches.Patch(color='#9EC1CF', label='Anthropogenic & Surface Water')
    
]
# Category mapping for colors
def get_colors(features):
    return [
        '#A6D854' if f in vegetation_static 
        else 'saddlebrown' if f in soil_geology 
        else '#9EC1CF' if f in human_influence 
        else 'saddlebrown' if f in topography 
        else '#A6D854' if f in landcover 
        else 'tab:blue' if f in pliquid 
        else 'tab:blue' if f in water_deficit 
        else 'tab:blue' if f in snow 
        else '#2E8B57' if f in vegetation_dynamic 
        else 'tab:blue'
        for f in features
    ]
# =============================================================================
# PLOT 1 — GLOBAL SHAP SUMMARY BAR PLOT  (mean |SHAP| across all groups)
# =============================================================================
global_importance = mean_abs_shap(shap_concat, class_idx=None)
global_df = pd.DataFrame({
    'Feature': feature_names,
    'Mean |SHAP|': global_importance
}).sort_values('Mean |SHAP|', ascending=True)

global_df['Pretty_Feature'] = global_df['Feature'].map(feature_name_mapping).fillna(global_df['Feature'])
colors = get_colors(global_df['Feature'])

fig, ax = plt.subplots(figsize=(7, max(5, len(feature_names) * 0.28)))

bars = ax.barh(
    global_df['Pretty_Feature'],
    global_df['Mean |SHAP|'],
    color=colors,
    edgecolor='white',
    linewidth=0.4
)

ax.set_xlabel('Mean |SHAP value|  (impact on model output)', fontsize=11)
ax.set_title(f'{REGION_NAME.replace("CC", "C")} — Global feature importance (all hydrological groups)',
             fontsize=12, fontweight='bold')
ax.spines[['top', 'right']].set_visible(False)

fig.legend(handles=legend_patches, loc='lower center', ncol=2, bbox_to_anchor=(0.5, -0.1), frameon=False)
plt.tight_layout()

plt.tight_layout()
plt.savefig(rf'{OUT_DIR}/{REGION_NAME}/{REGION_NAME}_SHAP_global_v2.png', dpi=300, bbox_inches='tight')
plt.show()
print("Saved: SHAP global bar plot")

#%%
# =============================================================================
# PLOT 2 — GLOBAL SHAP BEESWARM  (shows direction + spread, not just magnitude)
# This uses the shap library's built-in summary_plot.
# We pass the mean across classes so the beeswarm is one panel.
# =============================================================================
# For a multi-class RF, shap.summary_plot expects (n_samples, n_features).
# A common choice: use SHAP values for the *predicted* class per sample,
# which captures "what drove this prediction" most intuitively.
#But here we use # Use SHAP values for each sample's TRUE class — this captures what landscape
# features explain the actual hydrological group structure, not just model predictions.

pretty_feature_names = [feature_name_mapping.get(f, f) for f in feature_names]

shap_for_true_class = np.array([
    shap_concat[i, :, int(y_concat[i])] for i in range(len(y_concat))
])  # (N_total, n_features)

shap.summary_plot(
    shap_for_true_class,
    X_concat,
    feature_names=pretty_feature_names,
    plot_type='dot',        # beeswarm
    max_display=20,
    show=False,
    plot_size=(9, max(5, len(feature_names) * 0.32))
)
plt.title(f'{REGION_NAME.replace("CC", "C")} — SHAP beeswarm (true-class SHAP, all groups)',
          fontsize=11, fontweight='bold')
plt.tight_layout()
plt.savefig(rf'{OUT_DIR}/{REGION_NAME}/{REGION_NAME}_SHAP_beeswarm_global_v2.png', dpi=300, bbox_inches='tight')
plt.show()
print("Saved: SHAP global beeswarm plot")

# =============================================================================
# PLOT 3 — PER-GROUP SHAP BAR PLOTS  (one subplot per hydrological group)
# Shows the top features for each group, ranked by mean |SHAP| within that group.
# =============================================================================
group_labels  = sorted(np.unique(y_concat))
n_groups      = len(group_labels)
top_n         = 15   # number of features to display per group

legend_patches = [
    mpatches.Patch(color='#2E8B57', label='Vegetation & Landcover'),
    mpatches.Patch(color='#A6D854', label='Vegetation & Landcover Static'),
    mpatches.Patch(color='saddlebrown', label='Soil, Geology & Topography'),
    mpatches.Patch(color='#9EC1CF', label='Anthropogenic & Surface Water')
    
]
# Category mapping for colors
def get_colors(features):
    return [
        '#A6D854' if f in vegetation_static 
        else 'saddlebrown' if f in soil_geology 
        else '#9EC1CF' if f in human_influence 
        else 'saddlebrown' if f in topography 
        else '#A6D854' if f in landcover 
        else 'tab:blue' if f in pliquid 
        else 'tab:blue' if f in water_deficit 
        else 'tab:blue' if f in snow 
        else '#2E8B57' if f in vegetation_dynamic 
        else 'tab:blue'
        for f in features
    ]

fig, axes = plt.subplots(
    1, n_groups,
    figsize=(5 * n_groups, max(5, top_n * 0.35)),
    sharey=False
)
if n_groups == 1:
    axes = [axes]

# consistent colour per group

for ax, grp in zip(axes, group_labels):

    mask = (y_concat == grp)
    grp_shap = shap_concat[mask]

    grp_importance = mean_abs_shap(grp_shap, class_idx=int(grp))

    grp_df = pd.DataFrame({
        'Feature': feature_names,
        'Mean |SHAP|': grp_importance
    }).sort_values('Mean |SHAP|', ascending=False).head(top_n)

    grp_df = grp_df.sort_values('Mean |SHAP|', ascending=True)

    #  Apply pretty names
    grp_df['Pretty_Feature'] = grp_df['Feature'].map(feature_name_mapping).fillna(grp_df['Feature'])

    #  Get category colors
    colors = get_colors(grp_df['Feature'])

    #  Plot
    ax.barh(
        grp_df['Pretty_Feature'],
        grp_df['Mean |SHAP|'],
        color=colors,
        edgecolor='white',
        linewidth=0.4
    )

    ax.set_title(
        f'HRT {int(grp)+1}  (n={mask.sum()})',
        fontsize=11, fontweight='bold'
    )

    ax.set_xlabel('Mean |SHAP|', fontsize=9)
    ax.spines[['top', 'right']].set_visible(False)
    ax.tick_params(axis='y', labelsize=12)


fig.suptitle(f'{REGION_NAME.replace("CC", "C")} — Per-HRT SHAP feature importance (top {top_n})',
             fontsize=13, fontweight='bold', y=1.01)

fig.legend(handles=legend_patches, loc='lower center', ncol=2, bbox_to_anchor=(0.5, -0.1), frameon=False)
plt.tight_layout()

plt.savefig(rf'{OUT_DIR}/{REGION_NAME}/{REGION_NAME}_SHAP_per_group_v2.png', dpi=300, bbox_inches='tight')
plt.show()
print("Saved: SHAP per-group bar plots")


#%%
# =============================================================================
# OPTIONAL: category-level SHAP summary
# Define your three attribute categories and compute aggregated importance.
# =============================================================================
# ← Adjust these lists to match your actual column names
veg_cols   = [c for c in feature_names if c in ['LAI_variance',
                                                'NDVI_variance','LAI_parde_range',
                                                'NDVI_parde_range'
    # e.g. 'forest_frac', 'crop_frac', ...  — fill in your 11 vegetation features
]]

veg_cols_static   = [c for c in feature_names if c in ['mean_Wetlands',
                                                'LAI_median',
                                                'NDVI_median',
                                                'mean_Forest',
                                                'mean_Scrub',
                                                'mean_Open_natural_areas','fraction_treecover'
    # e.g. 'forest_frac', 'crop_frac', ...  — fill in your 11 vegetation features
]]


soil_cols  = [c for c in feature_names if c in ['frac_sand_gravel',
                                                'frac_silt_clay',
                                                'frac_organic_content_median',
                                                'soil_twac_median',
                                                'soil_bulk_density_median',
                                                'soil_root_depth_median','Sandstones',
                                                'Mudstones',
                                                'Carbonates',
                                                'Other/lowperm',
                                                'cont_high_perm',
                                                'cont_medium_perm',
                                                'cont_low_perm',
                                                'cont_verylow_perm',
                                                'bedrock_depth',
                                                'ele_mt_mean',
                                                'slp_dg_mean',
                                                'flat_area_fra',
                                                'steep_area_fra',
                                                'elon_ratio',
                                                'strm_dens'
    # e.g. 'clay_frac', 'sand_frac', 'slope', ...  — fill in your 21 soil/geo/topo features
]]
human_cols = [c for c in feature_names if c in ['reservoir_storage','lakes_area_relative_to_catchA','mean_Artifical_Surfaces', 'mean_Agricultural_areas','Irr_median'
    # e.g. 'irrig_area', 'dam_storage', ...  — fill in your 5 human influence features
]]

categories = {
    'Vegetation & land cover': veg_cols,
    'Vegetation & land cover Static': veg_cols_static,
    'Soil, geology & topography': soil_cols,
    'Anthropogenic & surface water': human_cols
}


cat_records = []
for cat_name, cols in categories.items():
    if not cols:
        continue
    col_idx = [feature_names.index(c) for c in cols]
    # global category importance = mean |SHAP| across those feature columns
    cat_imp_global = np.abs(shap_concat[:, col_idx, :]).mean()
    cat_records.append({'Category': cat_name, 'Global Mean |SHAP|': cat_imp_global})

    for grp in group_labels:
        mask    = (y_concat == grp)
        grp_imp = np.abs(shap_concat[mask][:, col_idx, int(grp)]).mean()
        cat_records.append({
            'Category': cat_name,
            f'Group {int(grp)} Mean |SHAP|': grp_imp
        })

# Pivot into a readable table
cat_df = pd.DataFrame(cat_records).groupby('Category').sum()
print("\nCategory-level SHAP importance:\n", cat_df)

# =============================================================================
# EXPORT SHAP SUMMARY TABLES  (useful for reporting)
# =============================================================================
# Global ranking
global_df_sorted = pd.DataFrame({
    'Feature': feature_names,
    'Global Mean |SHAP|': mean_abs_shap(shap_concat)
}).sort_values('Global Mean |SHAP|', ascending=False)
global_df_sorted.to_csv(rf'{OUT_DIR}/{REGION_NAME}/{REGION_NAME}_SHAP_global_ranking_v2.csv', index=False)

#%%
# Per-group rankings
for grp in group_labels:
    mask = (y_concat == grp)
    grp_imp = mean_abs_shap(shap_concat[mask], class_idx=int(grp))
    pd.DataFrame({
        'Feature': feature_names,
        'Mean |SHAP|': grp_imp
    }).sort_values('Mean |SHAP|', ascending=False).to_csv(
        rf'{OUT_DIR}/{REGION_NAME}/{REGION_NAME}_SHAP_group{int(grp)}_ranking_v2.csv', index=False
    )

print("\nAll SHAP outputs saved.")

#%%
# DOMINANT CATEGORY PER HRT GROUP
# =============================================================================
# Define category column indices (adjust to match your actual feature order in X)
category_map = {
    0: [feature_names.index(c) for c in veg_cols],    # vegetation & land cover
    1: [feature_names.index(c) for c in veg_cols_static],    # vegetation & land cover Static
    2: [feature_names.index(c) for c in soil_cols],   # soil, geology & topography  
    3: [feature_names.index(c) for c in human_cols]   # human influence
}
category_labels = {
    0: 'Vegetation & land cover',
    1: 'Vegetation & land cover Static',
    2: 'Soil, geology & topography',
    3: 'Anthropogenic & surface water'
}


# For each HRT group, compute mean |SHAP| per category and find the dominant one
hrt_dominant_category = {}   # {hrt_label: category_int}

for grp in sorted(np.unique(y_concat)):
    grp = int(grp)
    mask = (y_concat == grp)
    grp_shap = shap_concat[mask]   # (n_grp, n_features, n_classes)

    cat_importance = {}
    for cat_idx, col_indices in category_map.items():
        # mean |SHAP| across samples, selected features, and this group's class
        cat_importance[cat_idx] = np.abs(
            grp_shap[:, col_indices, grp]
        ).mean()

    dominant = max(cat_importance, key=cat_importance.get)
    hrt_dominant_category[grp] = dominant

    print(f"  HRT {grp}: {category_labels[dominant]}  "
          f"(veg={cat_importance[0]:.4f}, "
          f"veg_static={cat_importance[1]:.4f}, "
          f"soil={cat_importance[2]:.4f}, "
          f"human={cat_importance[3]:.4f})")

print(f"\nDominant category mapping for {REGION_NAME}: {hrt_dominant_category}")

# Map each catchment's HRT label to its dominant category (0, 1, or 2)
hydro_dev['dominant_category'] = (
    hydro_dev[num_cluster]           #Change here
    .map(hrt_dominant_category)
    .astype(int)
)

# Optional: add a readable string column for legend labels
hydro_dev['dominant_category_name'] = (
    hydro_dev['dominant_category']
    .map(category_labels)
)

# Save this region's labelled catchments for later map assembly
hydro_dev.to_csv(rf'{OUT_DIR}/{REGION_NAME}/{REGION_NAME}_catchments_dominant_category_v2.csv', index=True)
print(hydro_dev[[num_cluster, 'dominant_category', 'dominant_category_name']].value_counts())

#%% ambiguity category
AMBIGUITY_THRESHOLD = 0.20  # if top-2 features within 20% of each other and different categories → flag

hrt_dominant_category = {}
hrt_ambiguous = {}

for grp in sorted(np.unique(y_concat)):
    grp = int(grp)
    mask = (y_concat == grp)
    grp_shap = shap_concat[mask]

    grp_importance = mean_abs_shap(grp_shap, class_idx=grp)
    ranked_indices = np.argsort(grp_importance)[::-1]

    top1_idx = ranked_indices[0]
    top2_idx = ranked_indices[1]
    top1_val = grp_importance[top1_idx]
    top2_val = grp_importance[top2_idx]

    # Category of top feature
    def get_category(feat_name):
        if feat_name in veg_cols:   return 0
        if feat_name in veg_cols_static:   return 1
        if feat_name in soil_cols:  return 2
        if feat_name in human_cols: return 3
        return -1  # unassigned

    top1_cat = get_category(feature_names[top1_idx])
    top2_cat = get_category(feature_names[top2_idx])

    # Check ambiguity
    gap = (top1_val - top2_val) / top1_val  # relative gap
    ambiguous = (gap < AMBIGUITY_THRESHOLD) and (top1_cat != top2_cat)

    hrt_dominant_category[grp] = top1_cat
    hrt_ambiguous[grp] = ambiguous

    status = "AMBIGUOUS" if ambiguous else "clear"
    print(f"  HRT {grp}: {category_labels[top1_cat]}  [{status}]  "
          f"top feature: {feature_names[top1_idx]} ({top1_val:.4f})  "
          f"runner-up: {feature_names[top2_idx]} ({top2_val:.4f}, "
          f"gap={gap*100:.1f}%)")

#%% plot on mp
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

# =============================================================================
# COLOUR SCHEME
# =============================================================================
color_map_cat = [
    "#2E8B57",   # sea green    → Vegetation & land cover
    "#A6D854",   # sea green    → Vegetation & land cover Static
    "#8B4513",   # saddlebrown  → Soil, geology & topography
    "#9EC1CF"    # steel blue   → Human influence
]
category_labels = {
    0: 'VL',
    1: 'VLS',
    2: 'SGT',
    3: 'ASW'
}

# =============================================================================
# COMPUTE DOMINANT CATEGORY + CONFIDENCE PER HRT GROUP
# (run this after your SHAP concat step)
# =============================================================================
AMBIGUITY_THRESHOLD = 0.20   # relative gap below which we consider it ambiguous

def get_category(feat_name):
    if feat_name in veg_cols:   return 0
    if feat_name in veg_cols_static:   return 1
    if feat_name in soil_cols:  return 2
    if feat_name in human_cols: return 3
    return -1

hrt_dominant_category = {}
hrt_confidence        = {}   # 0.0 (fully ambiguous) → 1.0 (very clear)

for grp in sorted(np.unique(y_concat)):
    grp  = int(grp)
    mask = (y_concat == grp)
    grp_shap = shap_concat[mask]

    grp_importance  = mean_abs_shap(grp_shap, class_idx=grp)
    ranked_indices  = np.argsort(grp_importance)[::-1]

    top1_idx = ranked_indices[0]
    top2_idx = ranked_indices[1]
    top1_val = grp_importance[top1_idx]
    top2_val = grp_importance[top2_idx]

    top1_cat = get_category(feature_names[top1_idx])
    top2_cat = get_category(feature_names[top2_idx])

    # Relative gap: 0 = identical, 1 = top feature infinitely stronger
    gap = (top1_val - top2_val) / top1_val if top1_val > 0 else 1.0

    # Confidence: full (1.0) if same category runner-up OR gap is large;
    # scales down linearly toward 0.35 (still visible) as gap → 0
    if top1_cat == top2_cat or gap >= AMBIGUITY_THRESHOLD:
        confidence = 1.0
    else:
        # linearly map gap from [0, threshold] → [0.35, 1.0]
        confidence = 0.35 + (gap / AMBIGUITY_THRESHOLD) * 0.65

    hrt_dominant_category[grp] = top1_cat
    hrt_confidence[grp]        = confidence

    print(f"  HRT {grp}: {category_labels[top1_cat]}  "
          f"confidence={confidence:.2f}  "
          f"top={feature_names[top1_idx]} ({top1_val:.4f})  "
          f"runner-up={feature_names[top2_idx]} ({top2_val:.4f}  gap={gap*100:.1f}%)")

#%%
# Build a small dataframe for this region
region_rows = []
for grp in sorted(hrt_dominant_category.keys()):
    region_rows.append({
        'climate_region':       REGION_NAME,
        'hrt_group':            grp,
        'dominant_category':    hrt_dominant_category[grp],
        'category_name':        category_labels[hrt_dominant_category[grp]],
        'confidence':           hrt_confidence[grp],       # continuous 0.35–1.0
    })

region_df = pd.DataFrame(region_rows)
region_df.to_csv(rf'{OUT_DIR}/dominant_category_{REGION_NAME}.csv', index=False)
print(region_df)

#%%
# =============================================================================
# MAP EACH CATCHMENT TO AN RGBA COLOUR
# base colour from dominant category, alpha from confidence
# =============================================================================
hydro_dev['dominant_category']   = (
    hydro_dev[num_cluster].map(hrt_dominant_category).astype(int)   #CHANGE HERE
)
hydro_dev['category_confidence'] = (
    hydro_dev[num_cluster].map(hrt_confidence)
)

def make_rgba(row):
    base = to_rgba(color_map_cat[int(row['dominant_category'])])
    # blend toward white by reducing alpha-like effect via RGB mixing
    conf = row['category_confidence']
    r = base[0] * conf + 1.0 * (1 - conf)
    g = base[1] * conf + 1.0 * (1 - conf)
    b = base[2] * conf + 1.0 * (1 - conf)
    return (r, g, b, 1.0)   # keep alpha=1 so dots are always opaque

point_colors = [
    make_rgba(row) for _, row in hydro_dev.iterrows()
]

# =============================================================================
# MAIN MAP
# =============================================================================
longitudes       = hydro_dev['lon_snap']
latitudes        = hydro_dev['lat_snap']
total_catchments = len(hydro_dev)

fig = plt.figure(figsize=(7, 7))
ax  = plt.axes(projection=ccrs.PlateCarree())
ax.coastlines(linewidth=0.5)
ax.add_feature(cartopy.feature.OCEAN, zorder=100,
               facecolor='powderblue', alpha=0.2,
               edgecolor='k', linewidth=0.0008)
ax.set_xlim(-28, 35)
ax.set_ylim(34, 72)

ax.scatter(longitudes, latitudes,
           c=point_colors, s=6,
           edgecolors='face', linewidths=0.05,
           zorder=101)

# =============================================================================
# LEGEND  (replaces colorbar — categoricals with a confidence gradient
# don't map cleanly to a standard colorbar)
# =============================================================================
from matplotlib.patches import Rectangle

N_SHADES     = 4      # number of shade steps shown
bar_h        = 0.16
bar_w        = 0.16
label_x      = 0.05
bars_x_start = 0.22
y_spacing    = 0.158
top_padding  = 0.08#12

info_box = inset_axes(
    ax, width="26%", height="28%", loc='lower left',
    bbox_to_anchor=(0.02, 0.09, 1, 1),
    bbox_transform=ax.transAxes, borderpad=0
)
info_box.patch.set_facecolor('white')
info_box.patch.set_edgecolor('black')
info_box.patch.set_linewidth(0.5)

def make_shades(hex_color, n=4):
    """Light → dark: from near-white blend to full colour."""
    base = np.array(to_rgb(hex_color))
    shades = []
    for i in range(n):
        # i=0 → most faded (conf≈0.35), i=n-1 → full colour (conf=1.0)
        conf = 0.35 + (i / (n - 1)) * 0.65
        blended = base * conf + np.ones(3) * (1 - conf)
        shades.append(to_hex(blended))
    return shades   # light → dark

y_start = 1 - top_padding - bar_h


for i, (hex_col, label) in enumerate(zip(color_map_cat, category_labels.values())):
    y = y_start - i * y_spacing

    if i == len(color_map_cat) - 1:
        last_bar_y = y   # store LAST bar position

    shades = make_shades(hex_col, N_SHADES)


    # Category label
    info_box.text(label_x, y + bar_h / 2, label,
                  va='center', ha='left', fontsize=6, zorder=10)

    # Shade bars light → dark
    for j, shade in enumerate(shades):
        info_box.add_patch(Rectangle(
            (bars_x_start + j * bar_w, y),
            width=bar_w, height=bar_h,
            facecolor=shade, edgecolor='none', zorder=3
        ))

# X-axis ticks: "ambiguous" on left, "clear" on right
bar_total_w = N_SHADES * bar_w
bottom = last_bar_y - bar_h
bottom_bar_y = y_start - (len(color_map_cat) - 1) * y_spacing
bottom = bottom_bar_y - bar_h   # true bottom of last bar


offset_ticks = -0.15
offset_title = -0.04

info_box.text(bars_x_start,
              bottom - offset_ticks,
              'low', fontsize=5.5, ha='left', va='top')

info_box.text(bars_x_start + bar_total_w,
              bottom - offset_ticks,
              'high', fontsize=5.5, ha='right', va='top')

info_box.text(bars_x_start + bar_total_w / 2,
              bottom - offset_title,
              'Category dominance (-)',
              fontsize=5.5, ha='center', va='top')


info_box.set_xlim(0, 1)
info_box.set_ylim(0, 1)
info_box.set_xticks([])
info_box.set_yticks([])
for spine in info_box.spines.values():
    spine.set_visible(False)
    
plt.savefig(rf'{OUT_DIR}/{REGION_NAME}/Landscape_mainattributes_map_{REGION_NAME}_v2.png',bbox_inches='tight',dpi=300)  
plt.show()
print("Saved: Europe_dominant_category_confidence_map.png")

# =============================================================================

TOP_N_CORR = 5
group_labels = sorted(np.unique(y_concat))
n_groups     = len(group_labels)

# One extra, narrow axis at the end reserved purely for the colorbar,
# so it never steals space from a heatmap panel
fig, axes = plt.subplots(
    1, n_groups + 1,
    figsize=(4 * n_groups + 0.6, 4.2),
    gridspec_kw={'width_ratios': [1] * n_groups + [0.05]}
)
heatmap_axes, cbar_ax = axes[:-1], axes[-1]

for ax, grp in zip(heatmap_axes, group_labels):
    mask = (y_concat == grp)
    grp_shap = shap_concat[mask]
    grp_importance = mean_abs_shap(grp_shap, class_idx=int(grp))

    top_idx = np.argsort(grp_importance)[::-1][:TOP_N_CORR]
    top_feats = [feature_names[i] for i in top_idx]
    pretty_feats = [feature_name_mapping.get(f, f) for f in top_feats]

    feat_vals = X_concat.iloc[mask.nonzero()[0]][top_feats]
    corr_mat, _ = spearmanr(feat_vals)
    if TOP_N_CORR == 2:
        corr_mat = np.array([[1, corr_mat], [corr_mat, 1]])
    corr_df = pd.DataFrame(corr_mat, index=pretty_feats, columns=pretty_feats)

    sns.heatmap(
        corr_df, ax=ax, cmap='coolwarm', vmin=-1, vmax=1,
        annot=True, fmt='.2f', annot_kws={'size': 8},
        cbar=False,                 # <- no per-axis colorbar
        square=True,
        linewidths=0.4, linecolor='white'
    )
    ax.set_title(f'HRT {int(grp)+1}  (n={mask.sum()})', fontsize=11, fontweight='bold')
    ax.tick_params(axis='x', labelsize=12, rotation=45)
    ax.tick_params(axis='y', labelsize=12, rotation=0)

    tick_colors = get_colors(top_feats)
    for tick_label, color in zip(ax.get_xticklabels(), tick_colors):
        tick_label.set_color(color)
    for tick_label, color in zip(ax.get_yticklabels(), tick_colors):
        tick_label.set_color(color)

# Single shared colorbar, drawn from any one heatmap's mappable
# (safe since all panels share the same vmin/vmax/cmap)
mappable = heatmap_axes[0].collections[0]
fig.colorbar(mappable, cax=cbar_ax)

fig.suptitle(
    f'{REGION_NAME.replace("CC", "C")} — Spearman correlation, top {TOP_N_CORR} SHAP features per HRT\n'
    f'(label colour = feature category; off-diagonal cross-category values are the ones that matter)',
    fontsize=11, fontweight='bold', y=1.05
)
fig.legend(handles=legend_patches, loc='lower center', ncol=2, bbox_to_anchor=(0.5, -0.12), frameon=False)
plt.tight_layout()
plt.savefig(rf'{OUT_DIR}/{REGION_NAME}/{REGION_NAME}_SHAP_top5_correlation_per_HRT_v2.png',
            dpi=300, bbox_inches='tight')
plt.show()
print("Saved: per-HRT top-5 correlation heatmaps")
##    '#401830',
  #  '#EDB830',  # 
 #   '#ff7f0e',  # 
  #  '#8878E0',   #
  #  '#C83030'   
#%% Confusion matrix + vertical baseline (right side)


cm = cm_avg
color = "#401830"  # change here

# --- compute baseline ---
cm_counts = cumulative_cm
class_counts = np.sum(cm_counts, axis=1)
total = np.sum(cm_counts)
random_baseline = class_counts / total * 100

# --- figure with 2 columns ---
fig, (ax, ax_baseline) = plt.subplots(
    1, 2,
    figsize=(9, 6),
    gridspec_kw={'width_ratios': [4, 1]}
)

# =====================
#  CONFUSION MATRIX
# =====================

cm_max = np.max(cm.values) if isinstance(cm, pd.DataFrame) else np.max(cm)
cm_norm = cm.astype(float) / cm_max if cm_max > 0 else cm

cmap = LinearSegmentedColormap.from_list("my_cmap", ["white", color])
ax.imshow(cm_norm, cmap=cmap, vmin=0, vmax=1)

# draw cells
for (row, col), val in np.ndenumerate(cm):

    alpha = cm_norm[row, col]

    rect = patches.Rectangle(
        (col - 0.5, row - 0.5), 1, 1,
        linewidth=1,
        edgecolor="none",
        facecolor=color,
        alpha=alpha
    )
    ax.add_patch(rect)

    text_color = "white" if alpha > 0.5 else "black"

    ax.text(
        col, row, f"{val:.0f}",
        ha="center", va="center",
        fontsize=13, color=text_color
    )

# diagonal highlight
for j in range(cm.shape[0]):
    rect = patches.Rectangle(
        (j - 0.5, j - 0.5), 1, 1,
        linewidth=2,
        edgecolor='red',
        facecolor='none'
    )
    ax.add_patch(rect)

# axes
tick_labels = [str(k) for k in range(1, cm.shape[0] + 1)]

ax.set_xticks(range(cm.shape[0]))
ax.set_yticks(range(cm.shape[0]))
ax.set_xticklabels(tick_labels, size=13)
ax.set_yticklabels(tick_labels, size=13)

ax.set_xlabel('Catchment % predicted HRT', fontsize=13)
ax.set_ylabel('Catchment % actual HRT', fontsize=13)


# =====================
# BASELINE (VERTICAL)
# =====================

classes = np.arange(1, len(random_baseline) + 1)

ax_baseline.barh(
    classes,
    random_baseline,
    color='lightgrey',
    edgecolor='black'
)

# labels on bars
for y, val in zip(classes, random_baseline):
    ax_baseline.text(
        val + 1,
        y,
        f"{val:.0f}%",
        va='center',
        fontsize=11
    )

ax_baseline.set_yticks(classes)
ax_baseline.set_yticklabels(classes, fontsize=12)

ax_baseline.set_xlabel("Catchment prediction (%)", fontsize=12)
ax_baseline.set_ylabel("HRT", fontsize=12)

ax_baseline.set_title("Random guess baseline", fontsize=13)

ax_baseline.set_xlim(0, max(random_baseline) * 1.3)

ax_baseline.invert_yaxis()

# clean look
ax_baseline.spines[['top', 'right']].set_visible(False)

# =====================
# FINAL LAYOUT
# =====================

plt.tight_layout()
plt.savefig(rf'{OUT_DIR}/{REGION_NAME}/{REGION_NAME}_confusionMatrix_baseline_v2.png', dpi=300, bbox_inches='tight')
plt.show()

#%% save the data

save_dir = OUT_DIR
save_dir.mkdir(exist_ok=True)

np.savez(
    save_dir / f"confusion_matrix_{REGION_NAME}.npz",
    cm_avg=np.asarray(cm_avg),               # works for DataFrame or array
    cumulative_cm=np.asarray(cumulative_cm),
    region_name=REGION_NAME,
    color=color,
)

#%% Extra check final model — HELD-OUT TEST SET (suffix: _holdout)
 
# =============================================================================
#   FINAL MODEL — trained on ALL X_dev, evaluated once on X_holdout
#   This is separate from the CV loop. The model sees X_dev for training
#   and X_holdout (features only) for prediction. y_holdout is only used
#   to score the predictions — the model never trains on it.
# =============================================================================
model = RandomForestClassifier(
    n_estimators=124, max_depth=10,
    min_samples_split=12, min_samples_leaf=13,
    max_features=0.23386613315170054,
    min_weight_fraction_leaf=0.0,
    class_weight='balanced',
    n_jobs=-1, random_state=42
)
model.fit(X_dev, y_dev)                          # train: development set
y_holdout_pred = model.predict(X_holdout)        # predict: holdout features only
                                                  # y_holdout used only for scoring below
 
holdout_acc          = accuracy_score(y_holdout, y_holdout_pred)
holdout_train_acc     = model.score(X_dev, y_dev)
holdout_f1            = f1_score(y_holdout, y_holdout_pred, average='macro')
holdout_precision, holdout_recall, holdout_f1_check, _ = precision_recall_fscore_support(
    y_holdout, y_holdout_pred, average='macro'
)
holdout_cm       = confusion_matrix(y_holdout, y_holdout_pred, labels=np.arange(N_CLASSES))
holdout_cm_norm  = holdout_cm.astype(float) / holdout_cm.sum(axis=1, keepdims=True) * 100
 
print("\n" + "="*60)
print("HELD-OUT TEST SET RESULTS")
print("="*60)
print(f"  Accuracy        : {holdout_acc:.3f}")
print(f"  Train Accuracy  : {holdout_train_acc:.3f}")
print(f"  F1 macro        : {holdout_f1:.3f}")
print(f"  Precision       : {holdout_precision:.3f}")
print(f"  Recall          : {holdout_recall:.3f}")
print(f"\nNormalised confusion matrix (%):\n{np.round(holdout_cm_norm, 1)}")
 
# =============================================================================
#   COMPARISON TABLE — CV (primary, unsuffixed) vs HELD-OUT
# =============================================================================
cv_acc = np.mean(test_scores)     # from primary random CV block
cv_f1  = np.mean(f1s)             # from primary random CV block
 
print("\n" + "="*60)
print("CV vs HELD-OUT COMPARISON")
print("="*60)
print(f"{'Metric':<20} {'CV mean':>10} {'Held-out':>10} {'Difference':>12}")
print("-"*54)
print(f"{'Accuracy':<20} {cv_acc:>10.3f} {holdout_acc:>10.3f} {holdout_acc - cv_acc:>+11.3f}")
print(f"{'F1 macro':<20} {cv_f1:>10.3f} {holdout_f1:>10.3f} {holdout_f1 - cv_f1:>+11.3f}")
 
print("\nInterpretation guide:")
print("  Difference  0 ± 0.03 : CV was a reliable estimate  ✓")
print("  Difference < -0.05   : CV was optimistic; note in methods")
print("  Difference < -0.15   : investigate spatial autocorrelation as cause")
 
# =============================================================================
#   MORAN'S I ON HOLDOUT RESIDUALS
# =============================================================================
holdout_residuals = (y_holdout_pred != y_holdout.values).astype(int)
coords_holdout     = hydro_sing_clustered.loc[X_holdout.index,
                                              ['lon_snap', 'lat_snap']].values
w_holdout = KNN.from_array(coords_holdout, k=8)
w_holdout.transform = 'r'
mi_holdout = Moran(holdout_residuals, w_holdout)
print(f"\nMoran's I (holdout residuals): {mi_holdout.I:.4f}  |  p-value: {mi_holdout.p_sim:.4f}")
print("(Compare with CV Moran's I — should be similar if CV was spatially unbiased)")

#%% ============================================================
#   SPATIAL BLOCK CROSS-VALIDATION
# ============================================================
 
 
# Coordinates used to define spatial blocks
coords_dev = hydro_sing_clustered.loc[X_dev.index, ['lon_snap', 'lat_snap']].values
 
# =============================================================================
# SPATIAL BLOCK ASSIGNMENT via k-means on coordinates
# =============================================================================
kmeans_spatial = KMeans(n_clusters=N_SPLITS, random_state=42, n_init=20)
spatial_block_labels = kmeans_spatial.fit_predict(coords_dev)
 
print("=== Spatial block summary ===")
for b in range(N_SPLITS):
    mask = spatial_block_labels == b
    n = mask.sum()
    class_counts = y_dev[mask].value_counts().sort_index().to_dict()
    print(f"  Block {b}: n={n}  |  class counts: {class_counts}")
print()
 
# =============================================================================
# SETUP — _spatial suffixed
# =============================================================================
train_scores_spatial, test_scores_spatial   = [], []
precisions_spatial, recalls_spatial, f1s_spatial = [], [], []
cumulative_cm_spatial = np.zeros((N_CLASSES, N_CLASSES), dtype=int)
fold_cms_spatial      = []
y_pred_full_spatial   = pd.Series(index=X_dev.index, dtype=int)
 
all_y_test_spatial, all_y_pred_spatial, all_y_score_spatial = [], [], []
 
mean_fpr_spatial        = np.linspace(0, 1, 100)
fpr_dict_spatial        = {i: [] for i in range(N_CLASSES)}
tpr_dict_spatial        = {i: [] for i in range(N_CLASSES)}
auc_dict_spatial        = {i: [] for i in range(N_CLASSES)}
tpr_interp_dict_spatial = {i: [] for i in range(N_CLASSES)}
all_folds_roc_spatial   = []
 
shap_values_all_spatial     = []
y_test_all_shap_spatial     = []
X_test_all_shap_spatial     = []
expected_values_all_spatial = []
 
# =============================================================================
# SPATIAL CV LOOP
# =============================================================================
for fold in range(N_SPLITS):
 
    test_mask  = spatial_block_labels == fold
    train_mask = ~test_mask
 
    all_positions = np.arange(len(X_dev))
    train_pos = all_positions[train_mask]
    test_pos  = all_positions[test_mask]
 
    X_train, X_test = X_dev.iloc[train_pos], X_dev.iloc[test_pos]
    y_train, y_test = y_dev.iloc[train_pos], y_dev.iloc[test_pos]
 
    # ---- train — identical hyperparameters to primary CV ----
    model = RandomForestClassifier(
        n_estimators=124, max_depth=10,
        min_samples_split=12, min_samples_leaf=13,
        max_features=0.23386613315170054,
        min_weight_fraction_leaf=0.0,
        class_weight='balanced',
        n_jobs=-1, random_state=42
    )
    model.fit(X_train, y_train)
 
    # ---- predictions & scores ----
    y_test_pred = model.predict(X_test)
    y_score     = model.predict_proba(X_test)
 
    all_y_test_spatial.append(y_test)
    all_y_pred_spatial.append(y_test_pred)
    all_y_score_spatial.append(y_score)
    y_pred_full_spatial.loc[X_test.index] = y_test_pred
 
    train_scores_spatial.append(model.score(X_train, y_train))
    test_scores_spatial.append(model.score(X_test, y_test))
 
    # ---- confusion matrix ----
    cm = confusion_matrix(y_test, y_test_pred, labels=np.arange(N_CLASSES))
    fold_cms_spatial.append(cm)
    cumulative_cm_spatial += cm
 
    # ---- ROC ----
    y_test_bin  = label_binarize(y_test, classes=np.arange(N_CLASSES))
    fold_roc_data = []
    for i in range(N_CLASSES):
        fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_score[:, i])
        roc_auc      = auc(fpr, tpr)
        fold_roc_data.append((fpr, tpr, roc_auc))
        fpr_dict_spatial[i].append(fpr)
        tpr_dict_spatial[i].append(tpr)
        auc_dict_spatial[i].append(roc_auc)
        interp_tpr    = np.interp(mean_fpr_spatial, fpr, tpr)
        interp_tpr[0] = 0.0
        tpr_interp_dict_spatial[i].append(interp_tpr)
    all_folds_roc_spatial.append(fold_roc_data)
 
    # ---- SHAP ----
    explainer = shap.TreeExplainer(model)
    expected_values_all_spatial.append(np.array(explainer.expected_value))
 
    print(f"\nFold {fold+1} baselines:")
    print(f"  Raw expected_value: {explainer.expected_value}")
    for cls in range(N_CLASSES):
        n_cls = (y_train == cls).sum()
        print(f"  HRT {cls}: n_train = {n_cls}")
 
    shap_vals = explainer.shap_values(X_test)
    print("Raw SHAP shape:", np.array(shap_vals).shape)
 
    if isinstance(shap_vals, list):
        shap_array = np.stack(shap_vals, axis=-1)
    else:
        shap_vals = np.array(shap_vals)
        if shap_vals.shape == (X_test.shape[0], X_test.shape[1], N_CLASSES):
            shap_array = shap_vals
        elif shap_vals.shape == (N_CLASSES, X_test.shape[0], X_test.shape[1]):
            shap_array = np.transpose(shap_vals, (1, 2, 0))
        elif shap_vals.shape == (N_CLASSES, X_test.shape[1], X_test.shape[0]):
            shap_array = np.transpose(shap_vals, (2, 1, 0))
        else:
            raise ValueError(f"Unexpected SHAP shape: {shap_vals.shape}")
 
    assert shap_array.shape == (X_test.shape[0], X_test.shape[1], N_CLASSES), \
        f"Still wrong shape after fix: {shap_array.shape}"
 
    shap_values_all_spatial.append(shap_array)
    y_test_all_shap_spatial.append(y_test.values)
    X_test_all_shap_spatial.append(X_test)
 
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_test_pred, average='macro'
    )
    precisions_spatial.append(precision)
    recalls_spatial.append(recall)
    f1s_spatial.append(f1)
 
    print(f"Fold {fold+1} (spatial block {fold})  |  "
          f"train acc: {train_scores_spatial[-1]:.4f}  |  test acc: {test_scores_spatial[-1]:.4f}")
    print(f"Class distribution in test fold:")
    print(y_test.value_counts(normalize=True).sort_index())
 
# =============================================================================
# SUMMARY METRICS
# =============================================================================
print("\n" + "="*60)
print("SPATIAL CV RESULTS")
print("="*60)
print(f"Average Precision:        {np.mean(precisions_spatial):.3f} ± {np.std(precisions_spatial):.3f}")
print(f"Average Recall:           {np.mean(recalls_spatial):.3f} ± {np.std(recalls_spatial):.3f}")
print(f"Average F1 Score:         {np.mean(f1s_spatial):.3f} ± {np.std(f1s_spatial):.3f}")
print(f"Average test accuracy:    {np.mean(test_scores_spatial):.3f} ± {np.std(test_scores_spatial):.3f}")
print(f"Average training accuracy:{np.mean(train_scores_spatial):.3f} ± {np.std(train_scores_spatial):.3f}")
 
print("\nPer-fold test accuracy:")
for fold, (tr, te) in enumerate(zip(train_scores_spatial, test_scores_spatial)):
    print(f"  Block {fold}: train={tr:.3f}  test={te:.3f}  gap={tr-te:.3f}")
 
# =============================================================================
# MORAN'S I
# =============================================================================
residuals_spatial    = (y_pred_full_spatial.loc[y_dev.index] != y_dev).astype(int)
coords_array_spatial = hydro_sing_clustered.loc[X_dev.index, ['lon_snap', 'lat_snap']].values
w_spatial = KNN.from_array(coords_array_spatial, k=8)
w_spatial.transform = 'r'
mi_spatial = Moran(residuals_spatial.values, w_spatial)
print(f"\nMoran's I (spatial CV): {mi_spatial.I:.4f}  |  p-value: {mi_spatial.p_sim:.4f}")
 
# =============================================================================
# SHAP POST-PROCESSING
# =============================================================================
shap_concat_spatial = np.concatenate(shap_values_all_spatial, axis=0)
y_concat_spatial    = np.concatenate(y_test_all_shap_spatial, axis=0)
X_concat_spatial    = pd.concat(X_test_all_shap_spatial)
 
feature_names_spatial = list(X_dev.columns)
 
baseline_per_sample_spatial = np.concatenate([
    np.tile(ev, (shap_values_all_spatial[f].shape[0], 1))
    for f, ev in enumerate(expected_values_all_spatial)
])
 
# Alignment sanity check
y_pred_arr_check_spatial = y_pred_full_spatial.loc[X_concat_spatial.index].values.astype(int)
np.random.seed(0)
sample_idx_spatial = np.random.choice(len(y_concat_spatial), size=50, replace=False)
mismatches_spatial = 0
for i in sample_idx_spatial:
    probs = [baseline_per_sample_spatial[i, c] + shap_concat_spatial[i, :, c].sum() for c in range(N_CLASSES)]
    if np.argmax(probs) != y_pred_arr_check_spatial[i]:
        mismatches_spatial += 1
assert mismatches_spatial == 0, f"{mismatches_spatial}/50 mismatches — SHAP/prediction alignment broken!"
print(f"\n✓ Alignment verified: SHAP reconstruction matches predictions for all 50 sampled catchments.")
 
# =============================================================================
# COMPARISON SUMMARY — primary random CV (unsuffixed) vs spatial CV
# =============================================================================
print("\n" + "="*60)
print("COMPARISON: RANDOM CV (primary) vs SPATIAL CV")
print("="*60)
print(f"{'Metric':<30} {'Random CV':>12} {'Spatial CV':>12}")
print("-"*56)
print(f"{'Test accuracy':<30} {np.mean(test_scores):>12.3f} {np.mean(test_scores_spatial):>11.3f}")
print(f"{'Train accuracy':<30} {np.mean(train_scores):>12.3f} {np.mean(train_scores_spatial):>11.3f}")
print(f"{'F1 macro':<30} {np.mean(f1s):>12.3f} {np.mean(f1s_spatial):>11.3f}")
print(f"{'Precision macro':<30} {np.mean(precisions):>12.3f} {np.mean(precisions_spatial):>11.3f}")
print(f"{'Recall macro':<30} {np.mean(recalls):>12.3f} {np.mean(recalls_spatial):>11.3f}")
print(f"{'Moran I (residuals)':<30} {mi.I:>12.4f} {mi_spatial.I:>11.4f}")
print()
print("Interpretation guide:")
print("  Gap < 0.05 in test accuracy  → spatial autocorrelation negligible")
print("  Gap 0.05-0.15                → moderate; worth a sentence in methods")
print("  Gap > 0.15                   → meaningful; consider spatial CV as primary")
 
#%% ============================================================
#   SPATIAL BLOCK VISUALISATION
# ============================================================
 
hydro_dev_spatial = hydro_sing_clustered.loc[X_dev.index].copy()
 
BLOCK_COLORS = [
    '#e41a1c', '#377eb8', '#4daf4a', '#ff7f00', '#984ea3', '#a65628', '#f781bf',
]
 
lons_spatial = hydro_dev_spatial['lon_snap'].values
lats_spatial = hydro_dev_spatial['lat_snap'].values
 
fig = plt.figure(figsize=(16, 12))
gs  = gridspec.GridSpec(2, N_SPLITS, height_ratios=[2.5, 1], hspace=0.35, wspace=0.15)
proj = ccrs.PlateCarree()
 
ax_main = fig.add_subplot(gs[0, :], projection=proj)
ax_main.set_title(f"{REGION_NAME.replace('CC', 'C')} — Spatial CV blocks (k-means, k={N_SPLITS})",
                   fontsize=13, fontweight='bold', pad=10)
 
ax_main.add_feature(cfeature.LAND,       facecolor='#f5f5f5', zorder=0)
ax_main.add_feature(cfeature.OCEAN,      facecolor='#ddeeff', zorder=0)
ax_main.add_feature(cfeature.COASTLINE,  linewidth=0.5,        zorder=1)
ax_main.add_feature(cfeature.BORDERS,    linewidth=0.4, linestyle=':', zorder=1)
ax_main.add_feature(cfeature.RIVERS,     linewidth=0.3, edgecolor='#aaddff', zorder=1)
 
for b in range(N_SPLITS):
    mask = spatial_block_labels == b
    ax_main.scatter(lons_spatial[mask], lats_spatial[mask], c=BLOCK_COLORS[b],
                     s=12, alpha=0.75, linewidths=0, transform=proj, zorder=2,
                     label=f'Block {b}  (n={mask.sum()})')
 
centroids_spatial = kmeans_spatial.cluster_centers_
for b in range(N_SPLITS):
    ax_main.scatter(centroids_spatial[b, 0], centroids_spatial[b, 1], c=BLOCK_COLORS[b],
                     s=120, edgecolors='black', linewidths=1.2, marker='*',
                     transform=proj, zorder=3)
    ax_main.text(centroids_spatial[b, 0] + 0.4, centroids_spatial[b, 1] + 0.4, str(b),
                 fontsize=9, fontweight='bold', transform=proj, zorder=4, color=BLOCK_COLORS[b],
                 bbox=dict(facecolor='white', alpha=0.6, edgecolor='none', pad=1))
 
lon_pad_spatial = (lons_spatial.max() - lons_spatial.min()) * 0.05
lat_pad_spatial = (lats_spatial.max() - lats_spatial.min()) * 0.05
ax_main.set_extent([lons_spatial.min() - lon_pad_spatial, lons_spatial.max() + lon_pad_spatial,
                     lats_spatial.min() - lat_pad_spatial, lats_spatial.max() + lat_pad_spatial], crs=proj)
 
ax_main.legend(loc='lower left', fontsize=8.5, framealpha=0.85, markerscale=1.4,
               title='CV fold (★ = centroid)', title_fontsize=8)
ax_main.gridlines(draw_labels=True, linewidth=0.3, color='grey', alpha=0.5, linestyle='--')
 
for b in range(N_SPLITS):
    ax = fig.add_subplot(gs[1, b], projection=proj)
    ax.set_title(f'Block {b}\nn={(spatial_block_labels == b).sum()}', fontsize=9, pad=4)
    ax.add_feature(cfeature.LAND,      facecolor='#f5f5f5', zorder=0)
    ax.add_feature(cfeature.OCEAN,     facecolor='#ddeeff', zorder=0)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.4,        zorder=1)
    ax.add_feature(cfeature.BORDERS,   linewidth=0.3, linestyle=':', zorder=1)
 
    other_mask = spatial_block_labels != b
    ax.scatter(lons_spatial[other_mask], lats_spatial[other_mask], c='#cccccc',
               s=4, alpha=0.4, linewidths=0, transform=proj, zorder=2)
 
    this_mask = spatial_block_labels == b
    ax.scatter(lons_spatial[this_mask], lats_spatial[this_mask], c=BLOCK_COLORS[b],
               s=6, alpha=0.85, linewidths=0, transform=proj, zorder=3)
 
    ax.set_extent([lons_spatial.min() - lon_pad_spatial, lons_spatial.max() + lon_pad_spatial,
                    lats_spatial.min() - lat_pad_spatial, lats_spatial.max() + lat_pad_spatial], crs=proj)
    ax.gridlines(linewidth=0.2, color='grey', alpha=0.4, linestyle='--')
 
out_path = rf'{OUT_DIR}/{REGION_NAME}/spatial_cv_blocks_map_v2.png'
fig.savefig(out_path, dpi=200, bbox_inches='tight')
plt.show()
print(f"Saved: {out_path}")
 
print("\n=== Geographic extent per block ===")
for b in range(N_SPLITS):
    mask = spatial_block_labels == b
    print(f"  Block {b}: lon [{lons_spatial[mask].min():.2f}, {lons_spatial[mask].max():.2f}]  "
          f"lat [{lats_spatial[mask].min():.2f}, {lats_spatial[mask].max():.2f}]  n={mask.sum()}")

#%% Correlation feature check: doing this again in case of variable being overwritten
#   (screening itself operates on X_dev directly — no suffix needed here,
#    since these are one-off diagnostic objects, not per-run model outputs)
 
#%%
full_cols = X_dev.columns
 
#%% try to extract the pairs to visualise with the corr matrix
def get_correlated_pairs(df, cols, threshold=0.7):
    corr = df[cols].corr()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    pairs = (
        upper.stack()
        .reset_index()
        .rename(columns={'level_0': 'var_1', 'level_1': 'var_2', 0: 'correlation'})
    )
    pairs['abs_correlation'] = pairs['correlation'].abs()
    pairs = (
        pairs[pairs['abs_correlation'] >= threshold]
        .sort_values('abs_correlation', ascending=False)
        .reset_index(drop=True)
    )
    return pairs
 
pairs = get_correlated_pairs(X_dev, full_cols, threshold=0.7)
print(f"Found {len(pairs)} pairs with |r| >= 0.7\n")
print(pairs[['var_1', 'var_2', 'correlation']].to_string(index=True))
 
#%% Checking the groups from the matrix
def print_redundancy_groups(pairs, threshold=0.7):
    from collections import defaultdict
    adjacency = defaultdict(set)
    for _, row in pairs.iterrows():
        adjacency[row['var_1']].add(row['var_2'])
        adjacency[row['var_2']].add(row['var_1'])
 
    visited = set()
    groups = []
    for var in adjacency:
        if var not in visited:
            group = set()
            queue = [var]
            while queue:
                node = queue.pop()
                if node not in visited:
                    visited.add(node)
                    group.add(node)
                    queue.extend(adjacency[node] - visited)
            groups.append(sorted(group))
    groups = sorted(groups, key=len, reverse=True)
 
    print(f"Found {len(groups)} redundancy groups at |r| >= {threshold}\n")
    for i, group in enumerate(groups, 1):
        print(f"Group {i} ({len(group)} variables):")
        for var in group:
            print(f"   {var}")
        print()
 
print_redundancy_groups(pairs, threshold=0.7)
 
#%% correlation screening — region level + HRT level
CORR_THRESHOLD = 0.70
 
def greedy_removal(corr_matrix, threshold):
    """
    Greedy: remove the most-connected feature (most correlations above
    threshold) repeatedly until no pairs remain above threshold.
    Returns: set of feature names to REMOVE.
    """
    corr_abs = corr_matrix.abs().copy()
    np.fill_diagonal(corr_abs.values, 0)
 
    to_remove = set()
    remaining = list(corr_matrix.columns)
 
    while True:
        sub = corr_abs.loc[remaining, remaining]
        above_thresh = (sub > threshold).sum(axis=1)
        if above_thresh.max() == 0:
            break
        worst = above_thresh.idxmax()
        to_remove.add(worst)
        remaining.remove(worst)
 
    return to_remove
 
# ── region-level screening ──────────────────────────────────────────────────
corr_region = X_dev.corr(method='spearman')
features_to_remove_region = greedy_removal(corr_region, CORR_THRESHOLD)
features_to_keep_region   = [f for f in X_dev.columns if f not in features_to_remove_region]
 
print("=== Region-level screening ===")
print(f"  Original features : {len(X_dev.columns)}")
print(f"  Features removed  : {len(features_to_remove_region)}")
print(f"  Features kept     : {len(features_to_keep_region)}")
print(f"\n  Removed: {sorted(features_to_remove_region)}")
print(f"\n  Kept:    {features_to_keep_region}")
 
fig, ax = plt.subplots(figsize=(14, 12))
mask_tri = np.triu(np.ones_like(corr_region, dtype=bool), k=1)
sns.heatmap(
    corr_region, mask=~mask_tri, annot=False, cmap='RdBu_r', vmin=-1, vmax=1,
    linewidths=0.3, ax=ax, cbar_kws={'label': 'Spearman r'}
)
for label in ax.get_xticklabels():
    if label.get_text() in features_to_remove_region:
        label.set_color('red'); label.set_fontweight('bold')
for label in ax.get_yticklabels():
    if label.get_text() in features_to_remove_region:
        label.set_color('red'); label.set_fontweight('bold')
ax.set_title(f"{REGION_NAME.replace('CC', 'C')} — Region-level Spearman correlation\n"
             f"(red labels = removed at threshold r > {CORR_THRESHOLD})", fontsize=12)
plt.tight_layout()
plt.savefig(rf'{OUT_DIR}/{REGION_NAME}/feature_screening_region_level.png',
            dpi=200, bbox_inches='tight')
plt.show()
 
# ── HRT-level screening (for comparison only) ───────────────────────────────
hrt_labels = y_dev
unique_hrts = sorted(hrt_labels.unique())
features_to_remove_hrt = set()
corr_per_hrt = {}
 
print("\n=== HRT-level screening ===")
for hrt in unique_hrts:
    mask_hrt = hrt_labels == hrt
    X_hrt    = X_dev[mask_hrt]
    corr_hrt = X_hrt.corr(method='spearman')
    corr_per_hrt[hrt] = corr_hrt
    removed_hrt = greedy_removal(corr_hrt, CORR_THRESHOLD)
    features_to_remove_hrt.update(removed_hrt)
    print(f"  HRT {hrt} (n={mask_hrt.sum()}): removed {sorted(removed_hrt)}")
 
features_to_keep_hrt = [f for f in X_dev.columns if f not in features_to_remove_hrt]
 
print(f"\n  Union of removed features: {sorted(features_to_remove_hrt)}")
print(f"  Features kept            : {features_to_keep_hrt}")
print(f"  Original: {len(X_dev.columns)}  →  Kept: {len(features_to_keep_hrt)}")
 
n_hrts = len(unique_hrts)
fig, axes = plt.subplots(1, n_hrts, figsize=(12 * n_hrts, 12))
if n_hrts == 1:
    axes = [axes]
for ax, hrt in zip(axes, unique_hrts):
    corr_hrt = corr_per_hrt[hrt]
    removed_hrt = greedy_removal(corr_hrt, CORR_THRESHOLD)
    sns.heatmap(
        corr_hrt, annot=True, fmt='.2f', cmap='RdBu_r', vmin=-1, vmax=1,
        linewidths=0.5, ax=ax, cbar=False, annot_kws={'size': 7}
    )
    ax.set_title(f"HRT {hrt}  (n={(hrt_labels == hrt).sum()})", fontsize=10)
    for label in ax.get_xticklabels():
        if label.get_text() in removed_hrt:
            label.set_color('red'); label.set_fontweight('bold')
    for label in ax.get_yticklabels():
        if label.get_text() in removed_hrt:
            label.set_color('red'); label.set_fontweight('bold')
    ax.tick_params(axis='x', rotation=45, labelsize=7)
    ax.tick_params(axis='y', rotation=0,  labelsize=7)
 
fig.suptitle(f"{REGION_NAME.replace('CC', 'C')} — HRT-level Spearman correlation\n"
             f"(red = removed at threshold r > {CORR_THRESHOLD})", fontsize=12)
plt.tight_layout()
plt.savefig(rf'{OUT_DIR}/{REGION_NAME}/feature_screening_hrt_level.png',
            dpi=200, bbox_inches='tight')
plt.show()
 
# ── comparison ───────────────────────────────────────────────────────────────
only_in_region = features_to_remove_region - features_to_remove_hrt
only_in_hrt    = features_to_remove_hrt    - features_to_remove_region
in_both        = features_to_remove_region & features_to_remove_hrt
 
print("\n=== Comparison: region vs HRT screening ===")
print(f"  Removed in both          : {sorted(in_both)}")
print(f"  Removed in region only   : {sorted(only_in_region)}")
print(f"  Removed in HRT only      : {sorted(only_in_hrt)}")
print(f"\n  → If lists are similar, region-level screening is sufficient.")
print(f"    If HRT-only list is long, HRT-level catches structure region-level misses.")

#%%

CORR_THRESHOLD = 0.70

# Category order, Spearman (same as the screening)
order = [f for f in landscapeF if f in X_dev.columns]
corr = X_dev[order].corr(method='spearman')
labels = [feature_name_mapping.get(f, f) for f in order]
n = len(order)

# Lower triangle only; print values only above threshold
mask = np.triu(np.ones_like(corr, dtype=bool))
fmt_vals = np.vectorize(lambda v: f"{v:.2f}")(corr.values)
annot = np.where(np.abs(corr.values) >= CORR_THRESHOLD, fmt_vals, "")

fig, ax = plt.subplots(figsize=(16, 14))
sns.heatmap(
    corr, mask=mask, cmap='RdBu_r', vmin=-1, vmax=1, center=0,
    annot=annot, fmt='', annot_kws={'size': 8},
    linewidths=0.3, linecolor='white', square=True,
    xticklabels=labels, yticklabels=labels,
    cbar_kws={'label': r'Spearman $\rho$', 'shrink': 0.6}, ax=ax
)

# Lines between categories (V, A, SW, S, G, T), drawn in the lower triangle only
prefixes = []
for l in labels:
    m = re.match(r"\$([A-Z]+)_", l)
    prefixes.append(m.group(1) if m else '')
bounds = [k for k in range(1, n) if prefixes[k] != prefixes[k - 1]]
for b in bounds:
    ax.hlines(b, 0, b, color='k', lw=1.2)
    ax.vlines(b, b, n, color='k', lw=1.2)

# Mark attributes removed in the screening
for tick, f in zip(ax.get_xticklabels(), order):
    if f in features_to_remove_region:
        tick.set_color('red'); tick.set_fontweight('bold')
for tick, f in zip(ax.get_yticklabels(), order):
    if f in features_to_remove_region:
        tick.set_color('red'); tick.set_fontweight('bold')

ax.tick_params(axis='x', rotation=90, labelsize=11)
ax.tick_params(axis='y', rotation=0, labelsize=11)

plt.savefig(rf'{OUT_DIR}/{REGION_NAME}/correlation_landscape_supplement.png',
            dpi=300, bbox_inches='tight')
plt.show()
#%% REDUCED FEATURE SET — ready to plug into the pipeline
# Branches from X_dev / X_holdout directly (NOT from spatial CV)
X_dev_reduced     = X_dev[features_to_keep_region]
X_holdout_reduced = X_holdout[features_to_keep_region]
 
print(f"\nX_dev_reduced shape    : {X_dev_reduced.shape}")
print(f"X_holdout_reduced shape: {X_holdout_reduced.shape}")
print("\nReady to substitute X_dev → X_dev_reduced in the CV pipeline.")
print("Remember: use the SAME reduced feature set for all subsequent steps.")
 
#%%
landscapesub_reduced = X_dev_reduced.copy()
landscapesub_reduced[num_cluster] = y_dev #CHANGE HERE

#%% Boxplot for all hydrological signatures (reduced feature set)
 
n_vars_reduced = len(features_to_keep_region)
n_cols = 4
n_rows = math.ceil(n_vars_reduced / n_cols)
 
fig, axes = plt.subplots(n_rows, n_cols, figsize=(28, 33), constrained_layout=False)
axes = axes.flatten()
 
for i, signature in enumerate(features_to_keep_region[:n_vars_reduced]):
    nice_name = feature_name_mapping.get(signature, signature)
 
    sns.boxplot(
        x=num_cluster, y=signature, data=landscapesub_reduced,  #CHANGE HERE
        palette=color_mapping7, ax=axes[i],
        width=0.8, showfliers=False, showcaps=False, linewidth=0.6
    )
 
    if i == 0:
        axes[i].set_xticklabels(range(1, 11))
        axes[i].tick_params(axis='x', labelsize=20)
    else:
        axes[i].set_xticklabels([])
 
    axes[i].set_xlabel("")
    axes[i].set_ylabel("")
 
    NAME_X = -0.32
    axes[i].text(NAME_X, 0.5, nice_name, transform=axes[i].transAxes,
                 rotation=90, va='center', ha='center', fontsize=24)
    axes[i].tick_params(axis='both', labelsize=20, length=6, width=1)
 
for j in range(n_vars_reduced, len(axes)):
    fig.delaxes(axes[j])
 
plt.subplots_adjust(hspace=0.35, wspace=0.47)
plt.savefig(rf'{OUT_DIR}/{REGION_NAME}/boxplot_Landscape_reduced.png', bbox_inches='tight', dpi=300)
 
#%% 1-L — REDUCED FEATURE SET CV (suffix: _reduced)
# Uses X_dev_reduced / y_dev — the ORIGINAL random split, NOT spatial blocks
N_CLASSES   = 3  #CHANGE HERE
N_SPLITS    = 5
REGION_NAME = "CC3"  #CHANGE HERE
 
kf_reduced = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=42)
 
train_scores_reduced, test_scores_reduced   = [], []
precisions_reduced, recalls_reduced, f1s_reduced = [], [], []
cumulative_cm_reduced = np.zeros((N_CLASSES, N_CLASSES), dtype=int)
fold_cms_reduced      = []
y_pred_full_reduced   = pd.Series(index=X_dev_reduced.index, dtype=int)
 
all_y_test_reduced, all_y_pred_reduced, all_y_score_reduced = [], [], []
 
mean_fpr_reduced        = np.linspace(0, 1, 100)
fpr_dict_reduced        = {i: [] for i in range(N_CLASSES)}
tpr_dict_reduced        = {i: [] for i in range(N_CLASSES)}
auc_dict_reduced        = {i: [] for i in range(N_CLASSES)}
tpr_interp_dict_reduced = {i: [] for i in range(N_CLASSES)}
all_folds_roc_reduced   = []
 
shap_values_all_reduced     = []
y_test_all_shap_reduced     = []
X_test_all_shap_reduced     = []
expected_values_all_reduced = []
 
# =============================================================================
# CV LOOP — runs on X_dev_reduced / y_dev only
# =============================================================================
for fold, (train_idx, test_idx) in enumerate(kf_reduced.split(X_dev_reduced, y_dev)):
 
    X_train, X_test = X_dev_reduced.iloc[train_idx], X_dev_reduced.iloc[test_idx]
    y_train, y_test = y_dev.iloc[train_idx], y_dev.iloc[test_idx]
 
    # ---- train — SAME hyperparameters as primary CV (no re-tuning) ----
    model = RandomForestClassifier(
        n_estimators=124, max_depth=10,
        min_samples_split=12, min_samples_leaf=13,
        max_features=0.23386613315170054,
        min_weight_fraction_leaf=0.0,
        class_weight='balanced',
        n_jobs=-1, random_state=42
    )
    model.fit(X_train, y_train)
 
    # ---- predictions & scores ----
    y_test_pred = model.predict(X_test)
    y_score     = model.predict_proba(X_test)
 
    all_y_test_reduced.append(y_test)
    all_y_pred_reduced.append(y_test_pred)
    all_y_score_reduced.append(y_score)
    y_pred_full_reduced.loc[X_test.index] = y_test_pred
 
    train_scores_reduced.append(model.score(X_train, y_train))
    test_scores_reduced.append(model.score(X_test, y_test))
 
    # ---- confusion matrix ----
    cm = confusion_matrix(y_test, y_test_pred, labels=np.arange(N_CLASSES))
    fold_cms_reduced.append(cm)
    cumulative_cm_reduced += cm
 
    # ---- ROC ----
    y_test_bin  = label_binarize(y_test, classes=np.arange(N_CLASSES))
    fold_roc_data = []
    for i in range(N_CLASSES):
        fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_score[:, i])
        roc_auc      = auc(fpr, tpr)
        fold_roc_data.append((fpr, tpr, roc_auc))
        fpr_dict_reduced[i].append(fpr)
        tpr_dict_reduced[i].append(tpr)
        auc_dict_reduced[i].append(roc_auc)
        interp_tpr    = np.interp(mean_fpr_reduced, fpr, tpr)
        interp_tpr[0] = 0.0
        tpr_interp_dict_reduced[i].append(interp_tpr)
    all_folds_roc_reduced.append(fold_roc_data)
 
    # ---- SHAP ----
    explainer = shap.TreeExplainer(model)
    expected_values_all_reduced.append(np.array(explainer.expected_value))
 
    print(f"\nFold {fold+1} baselines:")
    print(f"  Raw expected_value: {explainer.expected_value}")
    for cls in range(N_CLASSES):
        n_cls = (y_train == cls).sum()
        print(f"  HRT {cls}: n_train = {n_cls}")
 
    shap_vals = explainer.shap_values(X_test)
    print("Raw SHAP shape:", np.array(shap_vals).shape)
 
    if isinstance(shap_vals, list):
        shap_array = np.stack(shap_vals, axis=-1)
    else:
        shap_vals = np.array(shap_vals)
        if shap_vals.shape == (X_test.shape[0], X_test.shape[1], N_CLASSES):
            shap_array = shap_vals
        elif shap_vals.shape == (N_CLASSES, X_test.shape[0], X_test.shape[1]):
            shap_array = np.transpose(shap_vals, (1, 2, 0))
        elif shap_vals.shape == (N_CLASSES, X_test.shape[1], X_test.shape[0]):
            shap_array = np.transpose(shap_vals, (2, 1, 0))
        else:
            raise ValueError(f"Unexpected SHAP shape: {shap_vals.shape}")
 
    assert shap_array.shape == (X_test.shape[0], X_test.shape[1], N_CLASSES), \
        f"Still wrong shape after fix: {shap_array.shape}"
 
    shap_values_all_reduced.append(shap_array)
    y_test_all_shap_reduced.append(y_test.values)
    X_test_all_shap_reduced.append(X_test)
 
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_test_pred, average='macro'
    )
    precisions_reduced.append(precision)
    recalls_reduced.append(recall)
    f1s_reduced.append(f1)
 
    print(f"Fold {fold+1}  |  train acc: {train_scores_reduced[-1]:.4f}  |  test acc: {test_scores_reduced[-1]:.4f}")
    print(f"\nFold {fold+1} class distribution:")
    print(y_test.value_counts(normalize=True).sort_index())
 
# =============================================================================
# SUMMARY METRICS
# =============================================================================
print(f"\nAverage Precision:        {np.mean(precisions_reduced):.3f} ± {np.std(precisions_reduced):.3f}")
print(f"Average Recall:           {np.mean(recalls_reduced):.3f} ± {np.std(recalls_reduced):.3f}")
print(f"Average F1 Score:         {np.mean(f1s_reduced):.3f} ± {np.std(f1s_reduced):.3f}")
print(f"Average test accuracy:    {np.mean(test_scores_reduced):.3f} ± {np.std(test_scores_reduced):.3f}")
print(f"Average training accuracy:{np.mean(train_scores_reduced):.3f} ± {np.std(train_scores_reduced):.3f}")
 
cm_avg_reduced = cumulative_cm_reduced.astype(float) / cumulative_cm_reduced.sum(axis=1, keepdims=True) * 100
 
# =============================================================================
# MORAN'S I
# =============================================================================
residuals_reduced    = (y_pred_full_reduced.loc[y_dev.index] != y_dev).astype(int)
coords_array_reduced = hydro_sing_clustered.loc[X_dev_reduced.index, ['lon_snap', 'lat_snap']].values
w_reduced = KNN.from_array(coords_array_reduced, k=8)
w_reduced.transform = 'r'
mi_reduced = Moran(residuals_reduced.values, w_reduced)
print(f"\nMoran's I (CV residuals): {mi_reduced.I:.4f}  |  p-value: {mi_reduced.p_sim:.4f}")
 
# =============================================================================
# SHAP POST-PROCESSING
# =============================================================================
shap_concat_reduced = np.concatenate(shap_values_all_reduced, axis=0)
y_concat_reduced    = np.concatenate(y_test_all_shap_reduced, axis=0)
X_concat_reduced    = pd.concat(X_test_all_shap_reduced)
 
feature_names_reduced = list(X_dev_reduced.columns)
 
baseline_per_sample_reduced = np.concatenate([
    np.tile(ev, (shap_values_all_reduced[f].shape[0], 1))
    for f, ev in enumerate(expected_values_all_reduced)
])
 
# Alignment sanity check
y_pred_arr_check_reduced = y_pred_full_reduced.loc[X_concat_reduced.index].values.astype(int)
np.random.seed(0)
sample_idx_reduced = np.random.choice(len(y_concat_reduced), size=50, replace=False)
mismatches_reduced = 0
for i in sample_idx_reduced:
    probs = [baseline_per_sample_reduced[i, c] + shap_concat_reduced[i, :, c].sum() for c in range(N_CLASSES)]
    if np.argmax(probs) != y_pred_arr_check_reduced[i]:
        mismatches_reduced += 1
assert mismatches_reduced == 0, f"{mismatches_reduced}/50 mismatches — SHAP/prediction alignment broken!"
print(f"✓ Alignment verified: SHAP reconstruction matches predictions for all 50 sampled catchments.")
#%% test to see if we are in probability space (reduced model)
i = 0
k = 0
print(expected_values_all_reduced[-1][k] + shap_values_all_reduced[-1][i,:,k].sum())
print(model.predict_proba(X_test.iloc[[i]])[0,k])
 
#%%
hydro_dev_reduced = hydro_sing_clustered.loc[X_dev_reduced.index].copy()
 
#%%
 
legend_patches = [
    mpatches.Patch(color='#2E8B57', label='Vegetation & Landcover'),
    mpatches.Patch(color='#A6D854', label='Vegetation & Landcover Static'),
    mpatches.Patch(color='saddlebrown', label='Soil, Geology & Topography'),
    mpatches.Patch(color='#9EC1CF', label='Anthropogenic & Surface Water')
]
 
def get_colors(features):
    return [
        '#A6D854' if f in vegetation_static
        else 'saddlebrown' if f in soil_geology
        else '#9EC1CF' if f in human_influence
        else 'saddlebrown' if f in topography
        else '#A6D854' if f in landcover
        else 'tab:blue' if f in pliquid
        else 'tab:blue' if f in water_deficit
        else 'tab:blue' if f in snow
        else '#2E8B57' if f in vegetation_dynamic
        else 'tab:blue'
        for f in features
    ]
 
# =============================================================================
# PLOT 1 — GLOBAL SHAP SUMMARY BAR PLOT (reduced model)
# =============================================================================
global_importance_reduced = mean_abs_shap(shap_concat_reduced, class_idx=None)
global_df_reduced = pd.DataFrame({
    'Feature': feature_names_reduced,
    'Mean |SHAP|': global_importance_reduced
}).sort_values('Mean |SHAP|', ascending=True)
 
global_df_reduced['Pretty_Feature'] = global_df_reduced['Feature'].map(feature_name_mapping).fillna(global_df_reduced['Feature'])
colors = get_colors(global_df_reduced['Feature'])
 
fig, ax = plt.subplots(figsize=(7, max(5, len(feature_names_reduced) * 0.28)))
ax.barh(global_df_reduced['Pretty_Feature'], global_df_reduced['Mean |SHAP|'],
        color=colors, edgecolor='white', linewidth=0.4)
ax.set_xlabel('Mean |SHAP value|  (impact on model output)', fontsize=11)
ax.set_title(f'{REGION_NAME.replace("CC", "C")} — Global feature importance, reduced set (all hydrological groups)',
             fontsize=12, fontweight='bold')
ax.spines[['top', 'right']].set_visible(False)
fig.legend(handles=legend_patches, loc='lower center', ncol=2, bbox_to_anchor=(0.5, -0.1), frameon=False)
plt.tight_layout()
plt.savefig(rf'{OUT_DIR}/{REGION_NAME}/{REGION_NAME}_SHAP_global_reduced.png', dpi=300, bbox_inches='tight')
plt.show()
print("Saved: SHAP global bar plot (reduced)")
 
#%%
# =============================================================================
# PLOT 2 — GLOBAL SHAP BEESWARM (reduced model)
# =============================================================================
pretty_feature_names_reduced = [feature_name_mapping.get(f, f) for f in feature_names_reduced]
 
shap_for_true_class_reduced = np.array([
    shap_concat_reduced[i, :, int(y_concat_reduced[i])] for i in range(len(y_concat_reduced))
])
 
shap.summary_plot(
    shap_for_true_class_reduced,
    X_concat_reduced,
    feature_names=pretty_feature_names_reduced,
    plot_type='dot',
    max_display=20,
    show=False,
    plot_size=(9, max(5, len(feature_names_reduced) * 0.32))
)
plt.title(f'{REGION_NAME.replace("CC", "C")} — SHAP beeswarm, reduced set (true-class SHAP, all groups)',
          fontsize=11, fontweight='bold')
plt.tight_layout()
plt.savefig(rf'{OUT_DIR}/{REGION_NAME}/{REGION_NAME}_SHAP_beeswarm_global_reduced.png', dpi=300, bbox_inches='tight')
plt.show()
print("Saved: SHAP global beeswarm plot (reduced)")
 
#%%
# =============================================================================
# PLOT 3 — PER-GROUP SHAP BAR PLOTS (reduced model)
# =============================================================================
group_labels_reduced  = sorted(np.unique(y_concat_reduced))
n_groups_reduced      = len(group_labels_reduced)
top_n         = 15
 
legend_patches = [
    mpatches.Patch(color='#2E8B57', label='Vegetation & Landcover'),
    mpatches.Patch(color='#A6D854', label='Vegetation & Landcover Static'),
    mpatches.Patch(color='saddlebrown', label='Soil, Geology & Topography'),
    mpatches.Patch(color='#9EC1CF', label='Anthropogenic & Surface Water')
]
 
fig, axes = plt.subplots(1, n_groups_reduced, figsize=(5 * n_groups_reduced, max(5, top_n * 0.35)), sharey=False)
if n_groups_reduced == 1:
    axes = [axes]
 
for ax, grp in zip(axes, group_labels_reduced):
 
    mask = (y_concat_reduced == grp)
    grp_shap = shap_concat_reduced[mask]
    grp_importance = mean_abs_shap(grp_shap, class_idx=int(grp))
 
    grp_df = pd.DataFrame({
        'Feature': feature_names_reduced,
        'Mean |SHAP|': grp_importance
    }).sort_values('Mean |SHAP|', ascending=False).head(top_n)
    grp_df = grp_df.sort_values('Mean |SHAP|', ascending=True)
 
    grp_df['Pretty_Feature'] = grp_df['Feature'].map(feature_name_mapping).fillna(grp_df['Feature'])
    colors = get_colors(grp_df['Feature'])
 
    ax.barh(grp_df['Pretty_Feature'], grp_df['Mean |SHAP|'], color=colors, edgecolor='white', linewidth=0.4)
    ax.set_title(f'C3.H{int(grp)+1}  (n={mask.sum()})', fontsize=11, fontweight='bold')
    ax.set_xlabel('Mean |SHAP| (-)', fontsize=9)
    ax.spines[['top', 'right']].set_visible(False)
    ax.tick_params(axis='y', labelsize=12)
 
    if grp == 0:
        ax.xaxis.set_major_formatter(FormatStrFormatter('%.3f'))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
    if grp == 1:
        ax.xaxis.set_major_formatter(FormatStrFormatter('%.3f'))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
 
fig.legend(handles=legend_patches, loc='lower center', ncol=2, bbox_to_anchor=(0.5, -0.1), frameon=False)
plt.tight_layout()
plt.savefig(rf'{OUT_DIR}/{REGION_NAME}/{REGION_NAME}_SHAP_per_group_reduced.png', dpi=300, bbox_inches='tight')
plt.show()
print("Saved: SHAP per-group bar plots (reduced)")
 
#%% check the position of the ranking — PRIMARY RANDOM CV (unsuffixed) vs REDUCED
 
print(f"\n{'='*60}")
print("SPEARMAN RANK STABILITY: Primary random CV vs Reduced feature set")
print(f"{'='*60}")
 
for grp in sorted(np.unique(y_concat)):   # y_concat = primary random CV labels
    grp = int(grp)
    mask_full    = (y_concat == grp)              # primary random CV mask
    mask_reduced = (y_concat_reduced == grp)       # reduced model mask
 
    # Full (primary) model importance for this HRT
    imp_full = mean_abs_shap(shap_concat[mask_full], class_idx=grp)
 
    # Reduced model importance for this HRT
    imp_reduced = mean_abs_shap(shap_concat_reduced[mask_reduced], class_idx=grp)
 
    # Align on shared features only (reduced set is a subset of full feature_names)
    shared = [f for f in feature_names if f in feature_names_reduced]
    idx_full    = [feature_names.index(f) for f in shared]
    idx_reduced = [feature_names_reduced.index(f) for f in shared]
 
    rho, pval = spearmanr(imp_full[idx_full], imp_reduced[idx_reduced])
    print(f"HRT {grp}: Spearman rho = {rho:.3f}  (p={pval:.3f})  [n_shared_features={len(shared)}]")

print(f"\nabove 0.85 is strong stability")
print(f"0.70–0.85 is moderate")
print(f"below 0.70 warrants attention.")