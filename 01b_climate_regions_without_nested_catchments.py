# -*- coding: utf-8 -*-
"""
Created on Fri Apr 17 12:48:59 2026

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
import warnings
from itertools import combinations
import cartopy.crs as ccrs
import matplotlib
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from kneed import KneeLocator
from matplotlib.colors import BoundaryNorm, ListedColormap
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_samples, silhouette_score
from sklearn.preprocessing import MinMaxScaler
from sklearn.utils import resample
warnings.simplefilter(action='ignore', category=Warning)     # Module useful for taking out some unecessary warnings


#%% Load in packages
warnings.simplefilter(action='ignore', category=Warning)     # Module useful for taking out some unecessary warnings
import cartopy
#%% network
network = pd.read_csv(rf'{DATA_DIR}/nonnested_catchments.csv', encoding='utf-8')
network.set_index("basin_id", inplace=True)

#%% Hydro signatures
hydro_sign = pd.read_csv(rf'{DATA_DIR}/catchment_coordinates.csv', encoding='utf-8')
hydro_sign.set_index("basin_id", inplace=True)

#%%
hydro_sign = hydro_sign.loc[hydro_sign.index.intersection(network.index)]
#%% Load in timeseries subset in mm/day
timeseries_EU = pd.read_csv(rf'{DATA_DIR}/streamflow_timeseries.csv', index_col=0) 
timeseries_EU.index = pd.to_datetime(timeseries_EU.index)
timeseries_EU.index.name = ""

#%% Just a check for snow storage
#%% Load the climate and landscape data
file_path = rf'{DATA_DIR}/climate_attributes.csv'

# Read the file
climate = pd.read_csv(file_path)
climate.set_index("basin_id", inplace=True)

#%%
climate__subset = climate.loc[climate.index.intersection(network.index)]
#%% Step 1 is to do the clustering with everything, before we start doing something strange
climate_coords = climate__subset.copy()
#%%%

df_subset = climate_coords.copy()
#%% fill subset
df_filled = df_subset.fillna(0)
#%%
# Scale the data
scaler = MinMaxScaler()
X_std = scaler.fit_transform(df_filled)

#%% # change where to save the plot
# Step 3: Perform K-means clustering
inertia = []
silhouette_scores = []
K = range(2, 20)

for k in K:
    kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42)
    kmeans.fit(X_std)
    inertia.append(kmeans.inertia_)
    silhouette_scores.append(silhouette_score(X_std, kmeans.labels_))

# Plot the Elbow method to find the optimal k
plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.plot(K, inertia, 'x-',  color='tab:blue')
plt.xlabel('Number of clusters (k)')
plt.ylabel('Inertia')
plt.xticks(np.arange(1, 20, 1))
plt.title('Elbow Method for Optimal k')

# Plot the silhouette scores
plt.subplot(1, 2, 2)
plt.plot(K, silhouette_scores, 'x-', color='tab:blue')
plt.xlabel('Number of clusters (k)')
plt.ylabel('Silhouette Score')
plt.xticks(np.arange(1, 21, 1))
plt.title('Silhouette Scores for Optimal k')

plt.tight_layout()
plt.savefig(rf'{OUT_DIR}/Figures/silhouettescore_coords_nonested.png',bbox_inches='tight', dpi=300)   ##CHANGE HERE

#%%
kl = KneeLocator(range(1, 19), inertia, curve="convex", direction="decreasing")
print(f"optimal number of cluster elbow: {kl.elbow}")

# silhouette_scores already calculated for each k in K
sil_peak_idx = np.argmax(silhouette_scores)  # index of max
k_sil_peak = K[sil_peak_idx]                # corresponding k
sil_peak_value = silhouette_scores[sil_peak_idx]

print(f"Silhouette peak at k={k_sil_peak} (score={sil_peak_value:.3f})")

#%% CLUSTER STABILITY VIA BOOTSTRAP

def cluster_stability_bootstrap(X, k, n_boot=50, sample_frac=0.8, random_state=42):
    
    rng = np.random.RandomState(random_state)
    
    # Fit clustering on full dataset
    kmeans_full = KMeans(n_clusters=k, random_state=random_state, n_init=20)
    labels_full = kmeans_full.fit_predict(X)
    
    ari_scores = []
    
    for i in range(n_boot):
        
        # Bootstrap sample indices
        sample_idx = resample(
            np.arange(X.shape[0]),
            replace=True,
            n_samples=int(sample_frac * X.shape[0]),
            random_state=rng.randint(0, 100000)
        )
        
        X_boot = X[sample_idx]
        
        # Cluster bootstrap sample
        kmeans_boot = KMeans(n_clusters=k, random_state=random_state, n_init=20)
        labels_boot = kmeans_boot.fit_predict(X_boot)
        
        # Compare labels ONLY on sampled points
        ari = adjusted_rand_score(labels_full[sample_idx], labels_boot)
        ari_scores.append(ari)
    
    return np.mean(ari_scores), np.std(ari_scores)


#STABILITY LOOP
# Using full dataset of 7000 catchments use n_bootstrap = 20 -30 and sample fraction 0.7-0.8. 
# For smaller subset 200-1500 catchments use n_boot = 50 and sample fractopn 0.8-0.9
stability_mean = []
stability_std = []
for k in K:
    print(f"Running stability for k={k}")
    
    stab_mean, stab_std = cluster_stability_bootstrap(
        X_std,
        k,
        n_boot=50,        # increase to 50 later if time allows
        sample_frac=0.8
    )
    
    stability_mean.append(stab_mean)
    stability_std.append(stab_std)

# Interpretation of ARI stability (from what source?)
# > 0.85 extremely stable
# 0.7-0.85  good
# 0.50-0.70 Moderate
# < 0.5 likely unstable
#Plot results
plt.figure(figsize=(20, 5))
plt.subplot(1,4,4)
plt.errorbar(K, stability_mean, yerr=stability_std, fmt='x-')
plt.xticks(np.arange(1, 21, 1))
plt.xlabel("k")
plt.ylabel("ARI Stability")
plt.title("Cluster Stability")
plt.savefig(rf'{OUT_DIR}/Figures/clusterstability_coords_nonested.png',bbox_inches='tight', dpi=300)   ##CHANGE HERE

#%% Stability plateu
# Convert lists to numpy arrays
stability_mean = np.array(stability_mean)
stability_std = np.array(stability_std)

# Threshold to define plateau
stability_thresh = 0.7   #originally 0.7

# Indices where stability is above threshold
plateau_idx = np.where(stability_mean >= stability_thresh)[0]

if len(plateau_idx) > 0:
    # Plateau k range
    k_stab_plateau = K[plateau_idx[0]], K[plateau_idx[-1]]
    print(f"Stability plateau k range: {k_stab_plateau[0]} - {k_stab_plateau[1]}")
else:
    print("No stable plateau found (all ARI < threshold)")

#%% Summary fig
k_chosen = 8

fig, ax = plt.subplots(figsize=(16, 5))

ax.plot(K, silhouette_scores, 'o-', color='tab:blue', label='Silhouette')
ax.errorbar(K, stability_mean, yerr=stability_std, fmt='x-', color='tab:orange',
            capsize=3, label='Stability (ARI)')
ax.axhline(stability_thresh, color='tab:orange', linestyle=':', alpha=0.6,
           label=f'Stability threshold (ARI = {stability_thresh})')
ax.axvline(k_chosen, color='k', linestyle='--', alpha=0.7, label=f'Selected k = {k_chosen}')

ax.set_xticks(K)
ax.set_xlabel('Number of clusters (k)')
ax.set_ylabel('Silhouette / ARI')
ax.legend(loc='best', fontsize=9)

plt.savefig(rf'{OUT_DIR}/Figures/cluster_metrics_coords_nonested.png',
            bbox_inches='tight', dpi=300)
plt.show()
#%% Summary fig
plt.figure(figsize=(16,5))

# Silhouette
plt.plot(K, silhouette_scores, 'o-', label='Silhouette', color='tab:blue')
plt.axvline(k_sil_peak, color='tab:blue', linestyle='--', alpha=0.5)

# Stability
plt.errorbar(K, stability_mean, yerr=stability_std, fmt='x-', label='Stability', color='tab:orange')
plt.axhline(0.7, color='tab:orange', linestyle='--', alpha=0.5)

# Gap optimum

plt.xticks(K)
plt.xlabel('Number of clusters (k)')
plt.ylabel('Score / ARI')
plt.title('Cluster Metrics: Silhouette, Stability, Gap')
plt.legend()
plt.savefig(rf'{OUT_DIR}/Figures/cluster_metrics_coords_nonested.png',bbox_inches='tight', dpi=300)   

#%%
hydro_sing_clustered = df_subset.copy()
#%%# run k means

kmeans = KMeans(n_clusters=6, random_state=42)
hydro_sing_clustered['CC6'] = kmeans.fit_predict(X_std)
cluster_centers = kmeans.cluster_centers_
print("Original KMeans cluster centers (order as output by kmeans):")
print(cluster_centers)

#%% Re lbel the clustering according to the ascending slope of the flow duration curves
cluster_stats = hydro_sing_clustered.groupby('CC6')['aridity'].mean().sort_values()
print("\nMedian aridity by original cluster:")
print(cluster_stats)

# Create mapping: old label -> new label (ordered by slope_sawicz ascending)
new_labels = {old_label: new_label for new_label, old_label in enumerate(cluster_stats.index.tolist(), start=0)}
print("\nMapping from old to new cluster labels:")
print(new_labels)

# Apply new mapping to the dataframe
hydro_sing_clustered['CC6_remapped'] = hydro_sing_clustered['CC6'].map(new_labels)


#%%

color_mapping2 = [
      
    '#D870B0', 
    '#1f77b4',
    '#401830',
    '#20B2AA',
    '#EDB830',  # 
    '#ff7f0e',  # 
    '#8878E0',   #
    '#C83030'   
]  
                  
                  
# Create a dictionary to map cluster labels (0-9) to colors in color_mapping2
cluster_color_map = {cluster: color for cluster, color in enumerate(color_mapping2)}

# Print the cluster-color mapping to know which cluster gets which color
for cluster, color in cluster_color_map.items():
    print(f'Cluster {cluster} -> Color {color}')
#%%
longitudes = hydro_sign.lon_snap
latitudes = hydro_sign.lat_snap
cluster = hydro_sing_clustered['CC8_remapped']
# Total number of catchments
total_catchments = 4054
cluster_colors = [color_mapping2[c] for c in cluster] 
                 
# Create a colormap directly from your fixed colors
cmap_sr = ListedColormap(color_mapping2[:])  # Adjust the slice if fewer colors are needed
bounds = np.linspace(0, 8, 9)
norm = mpl.colors.BoundaryNorm(bounds, cmap_sr.N)

fig = plt.figure(figsize=(7, 7), dpi=600)  # width ~12 cm
ax = plt.axes(projection=ccrs.PlateCarree())
ax.coastlines()
ax.add_feature(cartopy.feature.OCEAN, zorder=100, facecolor='powderblue', alpha=0.2, edgecolor='k', linewidth=0.0008)
ax.set_global()
ax.set_xlim(-28, 35)
ax.set_ylim(34, 72)


ax.scatter(longitudes, latitudes, 
               c=cluster_colors, 
               s=2, edgecolors='face', linewidths=0.05)
    
# Inset colorbar below the map
sc = plt.cm.ScalarMappable(cmap=cmap_sr, norm=norm)
cax = inset_axes(ax,
                 width="143%",  # width relative to axes (adjust as needed)
                 height="4%",  # thickness
                 loc='lower center',
                 bbox_to_anchor=(0.15, -0.075, 0.7, 1),  # left, bottom, width, height relative to ax
                 bbox_transform=ax.transAxes)

cbar = plt.colorbar(sc, cax=cax, orientation='horizontal')
cbar.set_ticks(np.arange(0.5, 8.5, 1))
cbar.set_ticklabels(np.arange(1, 9))
cbar.ax.tick_params(labelsize=8)
cbar.set_label('Climatic regions')
for spine in cbar.ax.spines.values():
    spine.set_linewidth(0.5)


# ADD THIS SECTION FOR THE HISTOGRAM INSET:

inset_ax = inset_axes(ax, width="12%", height="35%", loc='lower left',
                      bbox_to_anchor=(0.09, 0.05, 1, 1), bbox_transform=ax.transAxes)

sns.countplot(x='CC8_remapped', data=hydro_sing_clustered,
              palette=color_mapping2[:], ax=inset_ax)

for spine in inset_ax.spines.values():
    spine.set_linewidth(0.5)   # thinner box lines

inset_ax.set_xlabel('', fontsize=6)
inset_ax.set_ylabel('$n$ catchments', fontsize=7)#$n$
inset_ax.set_yticks(np.arange(200, 1000, 200))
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
secax.set_yticks(np.arange(5, 105, 5))
secax.set_yticklabels([f'{int(p)}%' for p in np.arange(5, 105, 5)])
# Thinner spines for the secondary y-axis
for spine in secax.spines.values():
    spine.set_linewidth(0.5)


plt.savefig(rf'{OUT_DIR}/Check/map_CC8cluster_coords_nonested.png',bbox_inches='tight',dpi=300)  


#%%
signatures2 = ['pet_mean',
 'aridity',
 'p_seasonality',
 'T_range',
 'SI_PET',
 'phi_P_PET',
 'annual_intensity_PM_median',
 'annual_median_fraction_snow',
 'interannual_var_fraction_snow',
 #'longest_duration_annual_snow_cover_median',
 #'Median_mean_Annual_Duration_Snow_cover',
 'annual_intensity_PL_median',
 'Ea_var',
 'Ea_mean',
 'pet_var',
 'PL_var',
 'PM_var',
 'PS_var',
 'PL_sin',
 'PL_cos',
 'median_PL_annual_days',
 'var_PL_annual_days',
 'hpl_freq',
 'hpl_dur',
 'lpl_freq',
 'lpl_dur',
 'T_mean',
 'PL_mean',
 'circular_var_timing_PL',
 'Longterm_Median_Duration_wd',
 'annual_longest_wd_periods_median',
 'median_annual_max_wd',
 'var_annual_max_wd',
 'Median_annual_days_wd',
 'var_annual_days_wd',
 'median_declining_slope_max_wd',
 'median_uprising_slope_max_wd',
 'circ_var_first_negative_WD',
 'circ_var_last_negative_WD',
 'wd_max_sin',
 'wd_max_cos',
 'circ_var_timing_max_wd',
 'PM_mean',
 'First_wd_sin',
 'First_wd_cos',
 'Last_wd_sin',
 'Last_wd_cos']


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
    'interannual_var_fraction_snow' : r"$C_{\mathrm{V,F(Snow)}}$",
    'longest_duration_annual_snow_cover_median' : r"$C_{\mathrm{D(SnowC_{Max})}}$",
    'Median_mean_Annual_Duration_Snow_cover' : r"$C_{\mathrm{D(SnowC)}}$", 
    'annual_intensity_PL_median' : r"$C_{\mathrm{I}(P_L)}$",
    'Ea_var' : r"$C_{\mathrm{V,Ea}}$", 
    'Ea_mean' : r"$C_{\mathrm{Ea}}$", 
    'pet_var' : r"$C_{\mathrm{V,Ep}}$", 
    'PL_var' : r"$C_{\mathrm{V,P_L}}$", 
    'PM_var' : r"$C_{\mathrm{V,(P_M)}}$", 
    'PS_var' : r"$C_{\mathrm{V,P_S}}$", 

    'PL_sin' : r"$C_{\mathrm{t}(P_{L, max})_{\mathrm{WS}}}$",
    'PL_cos' : r"$C_{\mathrm{t}(P_{L,max})_{\mathrm{SA}}}$", 

    'median_PL_annual_days' : r"$C_{\mathrm{N}(P_L)}$", 
    'var_PL_annual_days' : r"$C_{\mathrm{V,N}(P_L)}$", 

    'hpl_freq' : r"$C_{\mathrm{f}(P_{LH})}$",
    'hpl_dur' : r"$C_{\mathrm{D}(P_{LH})}$", 
    'lpl_freq' : r"$C_{\mathrm{f}(P_{LL})}$", 
    'lpl_dur' : r"$C_{\mathrm{D}(P_{LL})}$", 

    'T_mean' : r"$C_T$", 
    'PL_mean' : r"$C_{P_L}$",

    'circular_var_timing_PL' : r"$C_{\mathrm{V,t}(P_L)}$", 

    'Longterm_Median_Duration_wd' : r"$C_{\mathrm{D(WD)}}$",
    'annual_longest_wd_periods_median' : r"$C_{\mathrm{D(WD_{Max})}}$", 
    'median_annual_max_wd' : r"$C_{\mathrm{WD}_{Max}}$",
    'var_annual_max_wd' : r"$C_{\mathrm{V,WD}_{Max}}$", 
    'Median_annual_days_wd' : r"$C_{\mathrm{N(WD_{Max})}}$", 
    'var_annual_days_wd' : r"$C_{\mathrm{V,N(WD_{Max})}}$",

    'median_declining_slope_max_wd' : r"$C_{\mathrm{S_D}(WD_{Max})}$", 
    'median_uprising_slope_max_wd' : r"$C_{\mathrm{S_R}(WD_{Max})}$",

    'circ_var_first_negative_WD' : r"$C_{\mathrm{V,t}(WD_{First})}$", 
    'circ_var_last_negative_WD': r"$C_{\mathrm{V,t}(WD_{Last})}$", 

    'wd_max_sin' : r"$C_{\mathrm{t}(WD_{Max})_{\mathrm{WS}}}$",
    'wd_max_cos' : r"$C_{\mathrm{t}(WD_{Max})_{\mathrm{SA}}}$", 
    'circ_var_timing_max_wd' : r"$C_{\mathrm{V,t (WD_{Max})}}$",

    'PM_mean' : r"$C_{P_M}$",

    'First_wd_sin' : r"$C_{\mathrm{t}(WD_{First})_{\mathrm{WS}}}$", 
    'First_wd_cos' : r"$C_{\mathrm{t}(WD_{First})_{\mathrm{SA}}}$", 
    'Last_wd_sin' : r"$C_{\mathrm{t}(WD_{Last})_{\mathrm{WS}}}$", 
    'Last_wd_cos' : r"$C_{\mathrm{t}(WD_{Last})_{\mathrm{SA}}}$", 

    'LAI_parde_range' : r"$V_{\mathrm{R(LAI_{Parde})}}$", 
    'NDVI_parde_range' : r"$V_{\mathrm{R(NDVI_{Parde})}}$",

    'LAI_variance' : r"$V_{\mathrm{V,LAI}}$",
    'NDVI_variance' :  r"$V_{\mathrm{V,NDVI}}$",

    'LAI_median' : r"$V_{\mathrm{LAI}}$", 
    'NDVI_median' : r"$V_{\mathrm{NDVI}}$",

    'fraction_treecover': r"$V_{\mathrm{F(TC)}}$", 
    'mean_Forest' : r"$V_{\mathrm{F(Forest)}}$", 
    'mean_Scrub' : r"$V_{\mathrm{F(Shrub)}}$", 
    'mean_Open_natural_areas' : r"$V_{\mathrm{F(LowV)}}$", 
    'mean_Wetlands' : r"$V_{\mathrm{F(Wetland)}}$", 

    'Irr_median' : r"$A_{\mathrm{Irr}}$", 
    'reservoir_storage' : r"$A_{\mathrm{ResStorage}}$", 
    'lakes_area_relative_to_catchA' : r"$A_{\mathrm{Lake_A}}$", 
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


#%% make new boxplot with the climate attributes across all climatic region with units

cattributes_units = {'pet_mean' : '(mm d$^{-1}$)',
 'aridity' : '(-)',
 'p_seasonality': '(-)',
 'T_range': r'($\circ$C)',
 'SI_PET': '(-)',
 'phi_P_PET': '(-)',
 'annual_intensity_PM_median': '(mm yr$^{-1}$)',
 'annual_median_fraction_snow': '(-)',
 'interannual_var_fraction_snow': '(-)',
 #'longest_duration_annual_snow_cover_median',
 #'Median_mean_Annual_Duration_Snow_cover',
 'annual_intensity_PL_median': '(mm yr$^{-1}$)',
 'Ea_var': '(mm d$^{-1}$)$^{2}$',
 'Ea_mean': '(mm d$^{-1}$)',
 'pet_var': '(mm d$^{-1}$)$^{2}$',
 'PL_var': '(mm d$^{-1}$)$^{2}$',
 'PM_var': '(mm d$^{-1}$)$^{2}$',
 'PS_var': '(mm d$^{-1}$)$^{2}$',
 'PL_sin': '(-)', #maybe make this the doy?
 'PL_cos': '(-)',
 'median_PL_annual_days': '(d)',
 'var_PL_annual_days': '(d$^{2}$)',
 'hpl_freq': '(d yr$^{-1}$)',
 'hpl_dur': '(d)',
 'lpl_freq': '(d yr$^{-1}$)',
 'lpl_dur': '(d)',
 'T_mean': r'($\circ$C)',
 'PL_mean': '(mm d$^{-1}$)',
 'circular_var_timing_PL': '(d$^{2}$)',
 'Longterm_Median_Duration_wd': '(d)',
 'annual_longest_wd_periods_median': '(d)',
 'median_annual_max_wd': '(mm)',
 'var_annual_max_wd': '(mm$^{2}$)',
 'Median_annual_days_wd': '(d)',
 'var_annual_days_wd': '(d$^{2}$)',
 'median_declining_slope_max_wd': r'($\circ$)',
 'median_uprising_slope_max_wd': r'($\circ$)',
 'circ_var_first_negative_WD': '(d$^{2}$)',
 'circ_var_last_negative_WD': '(d$^{2}$)',
 'wd_max_sin': '(-)',
 'wd_max_cos': '(-)',
 'circ_var_timing_max_wd': '(d$^{2}$)',
 'PM_mean': '(mm d$^{-1}$)',
 'First_wd_sin': '(-)',
 'First_wd_cos': '(-)',
 'Last_wd_sin': '(-)',
 'Last_wd_cos': '(-)'}
#%%
climate_coords = hydro_sing_clustered.copy()
#%% Boxplot for all climate attributes.  NEED CHANGE of variables

n_vars = 45 # 47 og
n_cols = 4
n_rows = math.ceil(n_vars / n_cols)

fig, axes = plt.subplots(
    n_rows, n_cols, figsize=(28, 33),
    constrained_layout=False
)

axes = axes.flatten()

for i, signature in enumerate(signatures2[:n_vars]):
    nice_name = feature_name_mapping.get(signature, signature)

    # --- Boxplot ---
    sns.boxplot(
        x='CC7_remapped', y=signature, data=climate_coords, #change here!!
        palette=color_mapping2, ax=axes[i],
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
   # )

    # Style ticks
    axes[i].tick_params(axis='both', labelsize=20, length=6, width=1)

# Remove unused axes
for j in range(n_vars, len(axes)):
    fig.delaxes(axes[j])

# More horizontal space for y-labels
plt.subplots_adjust(hspace=0.35, wspace=0.47)

#Save figure
plt.savefig(rf'{OUT_DIR}/Check/boxplot_CC7_coords_nosnowcover.png', bbox_inches='tight', dpi=300)


#%%

color_mapping2 = [
    '#D870B0',  
    '#1f77b4',
    '#401830',
    '#EDB830',  # 
    #'#ff7f0e',  # 
    '#8878E0',   #
    '#C83030'   
]    

                  
# Create a dictionary to map cluster labels (0-9) to colors in color_mapping2
cluster_color_map = {cluster: color for cluster, color in enumerate(color_mapping2)}

# Print the cluster-color mapping to know which cluster gets which color
for cluster, color in cluster_color_map.items():
    print(f'Cluster {cluster} -> Color {color}')
#%% for 6 groups
longitudes = hydro_sign.lon_snap
latitudes = hydro_sign.lat_snap
cluster = hydro_sing_clustered['CC6_remapped']
# Total number of catchments
total_catchments = 6952
cluster_colors = [color_mapping2[c] for c in cluster] 
                 
# Create a colormap directly from your fixed colors
cmap_sr = ListedColormap(color_mapping2[:])  # Adjust the slice if fewer colors are needed
bounds = np.linspace(0, 6, 7)
norm = mpl.colors.BoundaryNorm(bounds, cmap_sr.N)

fig = plt.figure(figsize=(7, 7), dpi=600)  # width ~12 cm
ax = plt.axes(projection=ccrs.PlateCarree())
ax.coastlines()
ax.add_feature(cartopy.feature.OCEAN, zorder=100, facecolor='powderblue', alpha=0.2, edgecolor='k', linewidth=0.0008)
ax.set_global()
ax.set_xlim(-28, 35)
ax.set_ylim(34, 72)


ax.scatter(longitudes, latitudes, 
               c=cluster_colors, 
               s=2, edgecolors='face', linewidths=0.05)
    
# Inset colorbar below the map
sc = plt.cm.ScalarMappable(cmap=cmap_sr, norm=norm)
cax = inset_axes(ax,
                 width="143%",  # width relative to axes (adjust as needed)
                 height="4%",  # thickness
                 loc='lower center',
                 bbox_to_anchor=(0.15, -0.075, 0.7, 1),  # left, bottom, width, height relative to ax
                 bbox_transform=ax.transAxes)

cbar = plt.colorbar(sc, cax=cax, orientation='horizontal')
cbar.set_ticks(np.arange(0.5, 6.5, 1))
cbar.set_ticklabels(np.arange(1, 7))
cbar.ax.tick_params(labelsize=8)
cbar.set_label('CC')
for spine in cbar.ax.spines.values():
    spine.set_linewidth(0.5)


# ADD THIS SECTION FOR THE HISTOGRAM INSET:

inset_ax = inset_axes(ax, width="12%", height="35%", loc='lower left',
                      bbox_to_anchor=(0.09, 0.05, 1, 1), bbox_transform=ax.transAxes)

sns.countplot(x='CC6_remapped', data=hydro_sing_clustered,
              palette=color_mapping2[:], ax=inset_ax)

for spine in inset_ax.spines.values():
    spine.set_linewidth(0.5)   # thinner box lines

inset_ax.set_xlabel('', fontsize=6)
inset_ax.set_ylabel('$n$ catchments', fontsize=7)#$n$
inset_ax.set_yticks(np.arange(200, 2000, 400))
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
secax.set_yticks(np.arange(5, 105, 5))
secax.set_yticklabels([f'{int(p)}%' for p in np.arange(5, 105, 5)])
# Thinner spines for the secondary y-axis
for spine in secax.spines.values():
    spine.set_linewidth(0.5)


plt.savefig(rf'{OUT_DIR}/Check/map_CC6cluster_coords_nosnowcover.pdf',bbox_inches='tight',dpi=300)
plt.savefig(rf'{OUT_DIR}/Check/map_CC6cluster_coords_nosnowcover.png',bbox_inches='tight',dpi=300)  


#%% Boxplot for all climate attributes.  NEED CHANGE of variables

n_vars = 45 # 47 og
n_cols = 4
n_rows = math.ceil(n_vars / n_cols)

fig, axes = plt.subplots(
    n_rows, n_cols, figsize=(28, 33),
    constrained_layout=False
)

axes = axes.flatten()

for i, signature in enumerate(signatures2[:n_vars]):
    nice_name = feature_name_mapping.get(signature, signature)

    # --- Boxplot ---
    sns.boxplot(
        x='CC6_remapped', y=signature, data=climate_coords, #change here!!
        palette=color_mapping2, ax=axes[i],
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
   # )

    # Style ticks
    axes[i].tick_params(axis='both', labelsize=20, length=6, width=1)

# Remove unused axes
for j in range(n_vars, len(axes)):
    fig.delaxes(axes[j])

# More horizontal space for y-labels
plt.subplots_adjust(hspace=0.35, wspace=0.47)

#Save figure
plt.savefig(rf'{OUT_DIR}/Check/boxplot_CC6_coords_nosnowcover.png', bbox_inches='tight', dpi=300)


#%%

color_mapping2 = [
    '#D870B0', 
    '#1f77b4',
    '#401830',
    '#20B2AA',
    '#EDB830',  # 
    '#ff7f0e',  # 
    '#8878E0',   #
    '#C83030'   
]    

                  
# Create a dictionary to map cluster labels (0-9) to colors in color_mapping2
cluster_color_map = {cluster: color for cluster, color in enumerate(color_mapping2)}

# Print the cluster-color mapping to know which cluster gets which color
for cluster, color in cluster_color_map.items():
    print(f'Cluster {cluster} -> Color {color}')
#%% for 6 groups
longitudes = hydro_sign.lon_snap
latitudes = hydro_sign.lat_snap
cluster = hydro_sing_clustered['CC8_remapped']
# Total number of catchments
total_catchments = 6952
cluster_colors = [color_mapping2[c] for c in cluster] 
                 
# Create a colormap directly from your fixed colors
cmap_sr = ListedColormap(color_mapping2[:])  # Adjust the slice if fewer colors are needed
bounds = np.linspace(0, 8, 9)
norm = mpl.colors.BoundaryNorm(bounds, cmap_sr.N)

fig = plt.figure(figsize=(7, 7), dpi=600)  # width ~12 cm
ax = plt.axes(projection=ccrs.PlateCarree())
ax.coastlines()
ax.add_feature(cartopy.feature.OCEAN, zorder=100, facecolor='powderblue', alpha=0.2, edgecolor='k', linewidth=0.0008)
ax.set_global()
ax.set_xlim(-28, 35)
ax.set_ylim(34, 72)


ax.scatter(longitudes, latitudes, 
               c=cluster_colors, 
               s=2, edgecolors='face', linewidths=0.05)
    
# Inset colorbar below the map
sc = plt.cm.ScalarMappable(cmap=cmap_sr, norm=norm)
cax = inset_axes(ax,
                 width="143%",  # width relative to axes (adjust as needed)
                 height="4%",  # thickness
                 loc='lower center',
                 bbox_to_anchor=(0.15, -0.075, 0.7, 1),  # left, bottom, width, height relative to ax
                 bbox_transform=ax.transAxes)

cbar = plt.colorbar(sc, cax=cax, orientation='horizontal')
cbar.set_ticks(np.arange(0.5, 8.5, 1))
cbar.set_ticklabels(np.arange(1, 9))
cbar.ax.tick_params(labelsize=9)
cbar.set_label('CC')
for spine in cbar.ax.spines.values():
    spine.set_linewidth(0.5)


# ADD THIS SECTION FOR THE HISTOGRAM INSET:

inset_ax = inset_axes(ax, width="12%", height="35%", loc='lower left',
                      bbox_to_anchor=(0.09, 0.05, 1, 1), bbox_transform=ax.transAxes)

sns.countplot(x='CC8_remapped', data=hydro_sing_clustered,
              palette=color_mapping2[:], ax=inset_ax)

for spine in inset_ax.spines.values():
    spine.set_linewidth(0.5)   # thinner box lines

inset_ax.set_xlabel('', fontsize=6)
inset_ax.set_ylabel('$n$ catchments', fontsize=7)#$n$
inset_ax.set_yticks(np.arange(200, 2000, 400))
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
secax.set_yticks(np.arange(5, 105, 5))
secax.set_yticklabels([f'{int(p)}%' for p in np.arange(5, 105, 5)])
# Thinner spines for the secondary y-axis
for spine in secax.spines.values():
    spine.set_linewidth(0.5)


plt.savefig(rf'{OUT_DIR}/Figures/map_CC8cluster_coords_nosnowcover.pdf',bbox_inches='tight',dpi=300)
plt.savefig(rf'{OUT_DIR}/Figures/map_CC8cluster_coords_nosnowcover.png',bbox_inches='tight',dpi=300) 

#%% Boxplot for all climate attributes.  NEED CHANGE of variables

n_vars = 45 # 47 og
n_cols = 4
n_rows = math.ceil(n_vars / n_cols)

fig, axes = plt.subplots(
    n_rows, n_cols, figsize=(28, 33),
    constrained_layout=False
)

axes = axes.flatten()

for i, signature in enumerate(signatures2[:n_vars]):
    nice_name = feature_name_mapping.get(signature, signature)

    # --- Boxplot ---
    sns.boxplot(
        x='CC8_remapped', y=signature, data=climate_coords, #change here!!
        palette=color_mapping2, ax=axes[i],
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
   # )

    # Style ticks
    axes[i].tick_params(axis='both', labelsize=20, length=6, width=1)

# Remove unused axes
for j in range(n_vars, len(axes)):
    fig.delaxes(axes[j])

# More horizontal space for y-labels
plt.subplots_adjust(hspace=0.35, wspace=0.47)

#Save figure
plt.savefig(rf'{OUT_DIR}/Check/boxplot_CC8_coords_nosnowcover.png', bbox_inches='tight', dpi=300)

 
#%% plot individually
#%% Plotting and saving for individual HRTs
import cartopy.feature


longitudes = hydro_sign.lon_snap
latitudes = hydro_sign.lat_snap
cluster = hydro_sing_clustered['CC7_remapped']

# Total number of catchments
total_catchments = 7032

# Colormap for the 10 clusters
cmap_sr = ListedColormap(color_mapping2[:])
bounds = np.linspace(0, 7, 8)
norm = BoundaryNorm(bounds, cmap_sr.N)

# Cluster order (largest first)
cluster_order = [2, 0, 3, 1, 4, 5, 6]

for c_highlight in cluster_order:
    fig = plt.figure(figsize=(4, 4), dpi=300)  # smaller figure
    ax = plt.axes(projection=ccrs.PlateCarree())
    ax.coastlines()
    ax.add_feature(cartopy.feature.OCEAN, zorder=100, facecolor='powderblue', alpha=0.2, edgecolor='k', linewidth=0.05)
    ax.set_global()
    ax.set_xlim(-28, 35)
    ax.set_ylim(34, 72)

    # Only plot the highlighted cluster
    mask = cluster == c_highlight
    ax.scatter(longitudes[mask], latitudes[mask],
               c=[color_mapping2[c_highlight]], s=2.4, edgecolors='face', linewidths=0.05)

    # Histogram inset
    inset_ax = inset_axes(ax, width="15%", height="33%", loc='lower left',
                          bbox_to_anchor=(0.095, 0.06, 1, 1), bbox_transform=ax.transAxes)

    # Highlighted cluster in color, others in grey
    colors_hist = ['lightgrey'] * 10
    colors_hist[c_highlight] = color_mapping2[c_highlight]

    sns.countplot(x='CC7_remapped', data=hydro_sing_clustered,  #CHANGE HERE
                  palette=colors_hist, ax=inset_ax)

    inset_ax.set_xlabel('', fontsize=4.5)  # smaller font
    inset_ax.set_ylabel('', fontsize=6)
    inset_ax.tick_params(axis='both', labelsize=7.5)
    inset_ax.set_yticks(np.arange(200, 2000, 400))
    inset_ax.set_xticks([])
    inset_ax.set_xticklabels([])
    for spine in inset_ax.spines.values():
        spine.set_linewidth(0.5)   # thinner box lines

    ax.set_title(f"CC {c_highlight + 1}", loc='left', fontsize=8)  # smaller title
    plt.tight_layout()

    # Save figure
    plt.savefig(rf"{OUT_DIR}/clustermap_CC7_coords_nosnowcover_{c_highlight}.png", dpi=300, bbox_inches='tight')
 

#%% How does the new groups map onto the old group?
#%% Load in old variables  START AGAIN HERE
climate_old = pd.read_csv(rf'{OUT_DIR}/climate_clustering_coords_nosnowcover_260526.csv', encoding='utf-8')
climate_old.set_index("basin_id", inplace=True)


#%%
climate_olds = climate_old.loc[climate_old.index.intersection(hydro_sing_clustered.index)]
#%%

# df_old, df_new: index = basin_id, column "CC" = cluster label
both = climate_olds[["CC7_remapped"]].join(hydro_sing_clustered[["CC8_remapped"]], how="inner", lsuffix="_old", rsuffix="_new")
print(len(climate_olds), len(hydro_sing_clustered), len(both))   # check no catchments were dropped

# 1. How do the old groups map onto the new ones?
ct = pd.crosstab(both["CC7_remapped"], both["CC8_remapped"])
ct_row = pd.crosstab(both["CC7_remapped"], both["CC8_remapped"], normalize="index").round(2)
print(ct)
print(ct_row)   # each row sums to 1: where did old cluster X end up?

# 2. One overall agreement number (insensitive to label numbering)
print(adjusted_rand_score(both["CC7_remapped"], both["CC8_remapped"]))


#%%
Xs = pd.DataFrame(X_std, index=df_filled.index, columns=df_filled.columns)
Xs = Xs.loc[hydro_sing_clustered.index]    # raises KeyError if any ids are missing
X = Xs.values
print(Xs.shape)                            # how many columns does the clustering use?
print(list(Xs.columns))
#%%

# Xs   : DataFrame, index = basin_id, 45 climate columns, scaled as for clustering
# lab8 : Series, index = basin_id, k=8 labels (your remapped 0-7 numbering)
lab8 = hydro_sing_clustered['CC8_remapped']
lab6 = hydro_sing_clustered['CC6_remapped']
labels = lab8.values
clusters = np.sort(np.unique(labels))

NEW = 3   # the new group, from column 3 in your crosstab


#%%
# --- silhouette per cluster ---
sil = silhouette_samples(X, labels)
sil_df = (pd.DataFrame({"cluster": labels, "sil": sil})
            .groupby("cluster")["sil"]
            .agg(mean="mean", median="median",
                 frac_negative=lambda s: (s < 0).mean()))
print(sil_df.round(3))

# --- bootstrap Jaccard stability (Hennig-style) ---
def bootstrap_jaccard(X, labels, k, n_boot=100, n_init=10, seed=0):
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    clusters = np.sort(np.unique(labels))
    out = np.full((n_boot, len(clusters)), np.nan)
    for b in range(n_boot):
        idx = rng.choice(n, size=n, replace=True)           # resample catchments
        km = KMeans(n_clusters=k, n_init=n_init,
                    random_state=int(rng.integers(1_000_000_000))).fit(X[idx])
        uniq, first = np.unique(idx, return_index=True)     # each sampled catchment once
        boot_lab = km.labels_[first]
        orig_lab = labels[uniq]
        for ci, c in enumerate(clusters):
            A = orig_lab == c
            best = 0.0
            for cb in range(k):
                B = boot_lab == cb
                union = np.sum(A | B)
                if union:
                    best = max(best, np.sum(A & B) / union)
            out[b, ci] = best      # best match for original cluster c
    return out

jac = bootstrap_jaccard(X, labels, k=8, n_boot=100)
jac_df = pd.DataFrame({"mean_jaccard": jac.mean(axis=0),
                       "share_dissolved": (jac < 0.5).mean(axis=0)},
                      index=clusters)
print(jac_df.round(3))

#%%
pca = PCA(n_components=5).fit(X)
pcs = pca.transform(X)
print("explained variance:", pca.explained_variance_ratio_.round(3))

cols = plt.cm.tab10(np.arange(len(clusters)))

# (a) all clusters, PC1-PC2 and PC1-PC3
fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
for ax, (a, b) in zip(axes, [(0, 1), (0, 2)]):
    for c, col in zip(clusters, cols):
        m = labels == c
        ax.scatter(pcs[m, a], pcs[m, b], s=4, alpha=0.35, color=col,
                   label=str(c), rasterized=True)
    ax.set_xlabel(f"PC{a+1}"); ax.set_ylabel(f"PC{b+1}")
axes[0].legend(markerscale=4, title="cluster")
plt.tight_layout()

# (b) the new group against the groups it was cut from
NEIGH = [1, 4, 5]    # UK/Ireland, Carpathian/Baltic, west-central, from your crosstab
fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
for ax, (a, b) in zip(axes, [(0, 1), (0, 2)]):
    rest = ~np.isin(labels, NEIGH + [NEW])
    ax.scatter(pcs[rest, a], pcs[rest, b], s=3, color="lightgrey", alpha=0.3, rasterized=True)
    for c in NEIGH:
        m = labels == c
        ax.scatter(pcs[m, a], pcs[m, b], s=4, alpha=0.3, color=cols[c], label=str(c), rasterized=True)
    m = labels == NEW
    ax.scatter(pcs[m, a], pcs[m, b], s=6, alpha=0.7, color="black", label=f"{NEW} (new)", rasterized=True)
    ax.set_xlabel(f"PC{a+1}"); ax.set_ylabel(f"PC{b+1}")
axes[0].legend(markerscale=4)
plt.tight_layout()
plt.show()


#%%

centroids = pd.DataFrame(X).groupby(labels).mean()          # 8 x 45
sizes = pd.Series(labels).value_counts().sort_index()

# (a) dendrogram of centroids
Z = linkage(centroids.values, method="average")
plt.figure(figsize=(7, 4))   
dendrogram(Z, labels=[f"{c} (n={sizes[c]})" for c in centroids.index])
plt.ylabel("centroid distance")
plt.tight_layout()

# (b) size-aware cost of merging each pair of clusters
total_ss = ((X - X.mean(axis=0)) ** 2).sum()
rows = []
for i, j in combinations(clusters, 2):
    d2 = np.sum((centroids.loc[i] - centroids.loc[j]) ** 2)
    cost = sizes[i] * sizes[j] / (sizes[i] + sizes[j]) * d2   # Ward merge cost
    rows.append((i, j, np.sqrt(d2), cost, 100 * cost / total_ss))
pairs = pd.DataFrame(rows, columns=["a", "b", "centroid_dist", "ward_cost", "pct_of_total_SS"])
print(pairs.sort_values("ward_cost").head(8).round(3))
plt.show()

#%%
def diagnose(labels, k, X, n_boot=100):
    sil = silhouette_samples(X, labels)
    clusters = np.sort(np.unique(labels))
    jac = bootstrap_jaccard(X, labels, k=k, n_boot=n_boot)
    return pd.DataFrame({
        "n": pd.Series(labels).value_counts().sort_index(),
        "sil_mean": pd.Series(sil).groupby(labels).mean(),
        "sil_frac_neg": pd.Series(sil < 0).groupby(labels).mean(),
        "jaccard": jac.mean(axis=0),
        "dissolved": (jac < 0.5).mean(axis=0),
    }, index=clusters).round(3)

print("k=8\n", diagnose(lab8.values, 8, X))
print("k=6\n", diagnose(lab6.values, 6, X))

#%%
sil = silhouette_samples(X, labels)
cent = pd.DataFrame(X).groupby(labels).mean().values
d = np.linalg.norm(X[:, None, :] - cent[None, :, :], axis=2)   # catchment x cluster
second = np.argsort(d, axis=1)[:, 1]                           # second-nearest centroid
neg = (labels == 0) & (sil < 0)
print(pd.Series(second[neg]).value_counts())

#%% Load the climate and landscape data
file_path = rf'{DATA_DIR}/climate_landscape_attributes.csv'

# Read the file
climate_landscape = pd.read_csv(file_path)
climate_landscape.set_index("basin_id", inplace=True)

#%%
climate_landscape_subset = climate_landscape.loc[climate_landscape.index.intersection(hydro_sing_clustered.index)]
#%%
elev = climate_landscape["ele_mt_mean"].reindex(Xs.index)   # your column name here
print(pd.DataFrame({"ele_mt_mean": elev, "cc": labels}).groupby("cc")["ele_mt_mean"].describe())
print(pd.DataFrame({"ele_mt_mean": elev, "cc": labels}).groupby("cc")["ele_mt_mean"].describe().round(0).to_string())
#%%
# 1. Are the Alps' blurry catchments the low-elevation end?
elev =  climate_landscape["ele_mt_mean"].reindex(Xs.index)   # your column name here
alps_neg = (labels == 0) & (sil < 0)
print(elev[labels == 0].groupby(alps_neg[labels == 0]).describe().round(0).to_string())

# 2. Where do the high-elevation catchments of the new group sit?
new = labels == NEW
print((elev[new] > 500).mean().round(2))
# then map new & (elev > 500) and new & (elev <= 500) in two colours

#%%
new = labels == NEW
sub = pd.DataFrame(Xs.values[new], index=Xs.index[new], columns=Xs.columns)
up = (elev.values[new] > 500)

# which climate variables differ most between the upland and lowland members?
diff = (sub[up].mean() - sub[~up].mean()).abs().sort_values(ascending=False)
print(diff.head(10).round(3))

# and for scale: the same difference between the new group and west-central
wc = pd.DataFrame(Xs.values[labels == 5], columns=Xs.columns)
print((sub.mean() - wc.mean()).abs().sort_values(ascending=False).head(10).round(3))

#%%
def smd(a, b):
    pooled = np.sqrt((a.var() + b.var()) / 2)
    return (a.mean() - b.mean()) / pooled

within  = smd(sub[up], sub[~up])
between = smd(sub, wc)
tab = (pd.DataFrame({"within_up_vs_low": within, "between_new_vs_WC": between})
         .assign(abs_b=lambda d: d["between_new_vs_WC"].abs())
         .sort_values("abs_b", ascending=False).head(12).round(2))
print(tab)
print(f"median |d|  within:", within.abs().median(),
      f" between:", between.abs().median())

#%%

# 1. how "splittable" is each group? (compare relative values, not absolute)
rows = []
for c in clusters:
    Xc = Xs.values[labels == c]
    km = KMeans(n_clusters=2, n_init=20, random_state=0).fit(Xc)
    rows.append((c, len(Xc), silhouette_score(Xc, km.labels_)))
print(pd.DataFrame(rows, columns=["cluster", "n", "sil_2way"]).round(3))

# 2. what are the two halves of group 3?
g = labels == NEW
km2 = KMeans(n_clusters=2, n_init=20, random_state=0).fit(Xs.values[g])
half = pd.Series(km2.labels_, index=Xs.index[g])
info = pd.DataFrame({"half": half,
                     "elev": elev.reindex(half.index),
                     "lat": df_filled.loc[half.index, "lat"]})
print(info.groupby("half").agg(["count", "median"]).round(1))
# then map the two halves in different colours


#%%
cent = pd.DataFrame(X).groupby(labels).mean().values
d = np.sort(np.linalg.norm(X[:, None, :] - cent[None, :, :], axis=2), axis=1)
margin = d[:, 1] - d[:, 0]          # small = catchment sits on a boundary
print(pd.Series(margin).groupby(labels).median().round(3))
# map the catchments of groups 3 and 5, coloured by margin

#%%
lab7 = lab8.replace({3: 5})
sil7 = silhouette_samples(X, lab7.values)
print(pd.DataFrame({"n": lab7.value_counts().sort_index(),
                    "sil_mean": pd.Series(sil7).groupby(lab7.values).mean().round(3),
                    "frac_neg": pd.Series(sil7 < 0).groupby(lab7.values).mean().round(3)}))

#%%
lab7 = hydro_sing_clustered['CC7_remapped']
lab7r = lab7.map({old: new for new, old in enumerate(sorted(lab7.unique()))})
hydro_sing_clustered["CC7_merged"] = lab7r   # index = basin_id, so it aligns

# quick look in your projected coordinates (rename the x/y columns to yours)
xy = df_filled.loc[lab7r.index, ["lon", "lat"]]
plt.figure(figsize=(9, 7))
plt.scatter(xy.iloc[:, 0], xy.iloc[:, 1], c=lab7r, cmap="tab10", s=2)
plt.gca().set_aspect("equal")
plt.show()

#%%
hydro_sing_clustered.to_csv(rf"{OUT_DIR}/Check/climate_clusters_nonested.csv")  # own file name, so it does not overwrite the main climate-region file
