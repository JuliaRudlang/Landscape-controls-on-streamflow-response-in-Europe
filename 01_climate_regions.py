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
#%% Hydro signatures
hydro_sign = pd.read_csv(rf'{DATA_DIR}/catchment_coordinates.csv', encoding='utf-8')
hydro_sign.set_index("basin_id", inplace=True)

#%% Load the climate and landscape data
file_path = rf'{DATA_DIR}/climate_attributes.csv'

# Read the file
climate = pd.read_csv(file_path)
climate.set_index("basin_id", inplace=True)

#%% Step 1 is to do the clustering with everything, before we start doing something strange
climate_coords = climate.copy()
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
plt.savefig(rf'{OUT_DIR}/Check/silhouettescore_coords_nosnowcover.png',bbox_inches='tight', dpi=300)   ##CHANGE HERE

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
plt.savefig(rf'{OUT_DIR}/Check/clusterstability_coords.png',bbox_inches='tight', dpi=300)   ##CHANGE HERE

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

plt.savefig(rf'{OUT_DIR}/Figures/cluster_metrics_coords.png',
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
plt.savefig(rf'{OUT_DIR}/Check/cluster_metrics_coords.png',bbox_inches='tight', dpi=300)   

#%%
hydro_sing_clustered = df_subset.copy()
#%%# run k means

kmeans = KMeans(n_clusters=8, random_state=42)
hydro_sing_clustered['CC8'] = kmeans.fit_predict(X_std)
cluster_centers = kmeans.cluster_centers_
print("Original KMeans cluster centers (order as output by kmeans):")
print(cluster_centers)

#%% Re lbel the clustering according to the ascending slope of the flow duration curves
cluster_stats = hydro_sing_clustered.groupby('CC8')['aridity'].mean().sort_values()
print("\nMedian aridity by original cluster:")
print(cluster_stats)

# Create mapping: old label -> new label (ordered by slope_sawicz ascending)
new_labels = {old_label: new_label for new_label, old_label in enumerate(cluster_stats.index.tolist(), start=0)}
print("\nMapping from old to new cluster labels:")
print(new_labels)

# Apply new mapping to the dataframe
hydro_sing_clustered['CC8_remapped'] = hydro_sing_clustered['CC8'].map(new_labels)


#%%

color_mapping2 = [
      
    '#1f77b4',
    '#D870B0',
    '#401830',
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
#%%
hydro_sing_clustered.to_csv(rf"{OUT_DIR}/climate_regions.csv")
