# -*- coding: utf-8 -*-
"""
Created on Thu Apr 30 13:12:21 2026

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
import cartopy
import cartopy.crs as ccrs
import matplotlib
import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from adjustText import adjust_text
from kneed import KneeLocator
from matplotlib.colors import ListedColormap
from matplotlib.ticker import LogLocator, MaxNLocator
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from scipy import stats
from scipy.interpolate import interp1d
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.utils import resample
warnings.simplefilter(action='ignore', category=Warning)     # Module useful for taking out some unecessary warnings




#%%
hydro_sign2 = pd.read_csv(rf'{DATA_DIR}/hydrological_signatures.csv', encoding='utf-8')
hydro_sign2.set_index("basin_id", inplace=True)

#%% Load in timeseries subset in mm/day
timeseries_EU = pd.read_csv(rf'{DATA_DIR}/streamflow_timeseries.csv', index_col=0) 
timeseries_EU.index = pd.to_datetime(timeseries_EU.index)
timeseries_EU.index.name = ""

#%% Load the climate and landscape data
file_path = rf'{DATA_DIR}/climate_landscape_attributes.csv'

# Read the file
climate_landscape = pd.read_csv(file_path)
climate_landscape.set_index("basin_id", inplace=True)

#%%
climate_coords = pd.read_csv(rf'{DATA_DIR}/climate_regions.csv', encoding='utf-8')
climate_coords.set_index("basin_id", inplace=True)

#%% create the subgroups (labels from 0-7) CC1
df_cs = climate_coords[climate_coords["CC8_remapped"] == 0]

#%%
climate_landscape_subset = climate_landscape.loc[climate_landscape.index.intersection(df_cs.index)]
#%% Make a subset of the hydro sign df
hydro_sign_subset = hydro_sign2.loc[hydro_sign2.index.intersection(df_cs.index)]
#%% Create a new clustering based on these signatures:
columns_to_cluster = ['q_mean', 'slope_sawicz', 'var_slope_sawicz', 'baseflow_index', 'hfd_sin', 'hfd_cos','q_5', 'q_95', 'hq_freq', 'hq_dur', 'lq_freq', 'lq_dur', 'zero_q_freq', 'cv', 'gini_mean', 'Parde_range', 'autocorr_lag1', 'autocorr_lag30', 'rld', 'hq_sin', 'hq_cos', 'lq_sin', 'lq_cos', 'days_between_hq_lq', 'fld', 'Flashiness_index', 'Q_var', 'Hq_doy_circular_var', 'Lq_doy_circular_var', 'circ_var_days_between_hq_lq', 'Parde_range_var', 'gini_var','hq_dur_var', 'hq_freq_var', 'lq_dur_var', 'lq_freq_var', 'q95_var', 'q5_var', 'qzero_var', 'hfd_var']
subset = hydro_sign_subset[columns_to_cluster]

#%%%
df_subset = subset.copy()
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
plt.xticks(np.arange(1, 20, 1))
plt.title('Silhouette Scores for Optimal k')

plt.tight_layout()
plt.savefig(rf'{OUT_DIR}/CC1/silhouettescore_coords.png',bbox_inches='tight', dpi=300)   ##CHANGE HERE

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

# Interpretation of ARI stability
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
plt.savefig(rf'{OUT_DIR}/CC1/clusterstability_coords.png',bbox_inches='tight', dpi=300)   ##CHANGE HERE

#%% Stability plateu
# Convert lists to numpy arrays
stability_mean = np.array(stability_mean)
stability_std = np.array(stability_std)

# Threshold to define plateau
stability_thresh = 0.7   

# Indices where stability is above threshold
plateau_idx = np.where(stability_mean >= stability_thresh)[0]

if len(plateau_idx) > 0:
    # Plateau k range
    k_stab_plateau = K[plateau_idx[0]], K[plateau_idx[-1]]
    print(f"Stability plateau k range: {k_stab_plateau[0]} - {k_stab_plateau[1]}")
else:
    print("No stable plateau found (all ARI < threshold)")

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
plt.savefig(rf'{OUT_DIR}/CC1/cluster_metrics_coords.png',bbox_inches='tight', dpi=300)   

#%%
hydro_sing_clustered = hydro_sign_subset.copy()
#%% Final k-means clustering into the HRTs of this region (k = 3, chosen from the diagnostics above)

kmeans = KMeans(n_clusters=3, random_state=42)
hydro_sing_clustered['C_k3'] = kmeans.fit_predict(X_std)
cluster_centers = kmeans.cluster_centers_
print("Original KMeans cluster centers (order as output by kmeans):")
print(cluster_centers)

#%% Re lbel the clustering according to the ascending slope of the flow duration curves
cluster_stats = hydro_sing_clustered.groupby('C_k3')['slope_sawicz'].mean().sort_values()
print("\nMedian slope_sawicz by original cluster:")
print(cluster_stats)

# Create mapping: old label -> new label (ordered by slope_sawicz ascending)
new_labels = {old_label: new_label for new_label, old_label in enumerate(cluster_stats.index.tolist(), start=0)}
print("\nMapping from old to new cluster labels:")
print(new_labels)

# Apply new mapping to the dataframe
hydro_sing_clustered['C_k3_remapped'] = hydro_sing_clustered['C_k3'].map(new_labels)

#%%
hydro_sing_clustered.to_csv(rf'{OUT_DIR}/hrt_labels_CC1.csv') # save with the cluster labels

#%%
#hydro_sing_clustered

#%% Create a colour scheme for the HRTs for all figures
color_mapping2 =   ['#F5C8E2',
                   #'#E89AC8',
                   '#D870B0',
                  # '#B04888', 
                   '#7A1F5C'
]
  
                  
# Create a dictionary to map cluster labels (0-7) to colors in color_mapping2
cluster_color_map = {cluster: color for cluster, color in enumerate(color_mapping2)}

# Print the cluster-color mapping to know which cluster gets which color
for cluster, color in cluster_color_map.items():
    print(f'Cluster {cluster} -> Color {color}')
#%% Map

longitudes = hydro_sing_clustered.lon_snap
latitudes = hydro_sing_clustered.lat_snap
cluster = hydro_sing_clustered['C_k3_remapped']  # CHANGE HERE
# Total number of catchments
total_catchments = len(hydro_sing_clustered)  # number of catchments in this region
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
cax = inset_axes(ax,
                 width="143%",  # width relative to axes (adjust as needed)
                 height="4%",  # thickness
                 loc='lower center',
                 bbox_to_anchor=(0.15, -0.075, 0.7, 1),  # left, bottom, width, height relative to ax
                 bbox_transform=ax.transAxes)

cbar = plt.colorbar(sc, cax=cax, orientation='horizontal')
cbar.set_ticks(np.arange(0.5, 3.5, 1))                      #CHANGE HERE
cbar.set_ticklabels(np.arange(1, 4))                        #CHSANGE HERE
cbar.ax.tick_params(labelsize=8)
cbar.set_label('Subgroups of CC1')  #CHANGE HERE
for spine in cbar.ax.spines.values():
    spine.set_linewidth(0.5)


# ADD THIS SECTION FOR THE HISTOGRAM INSET:

inset_ax = inset_axes(ax, width="12%", height="35%", loc='lower left',
                      bbox_to_anchor=(0.09, 0.05, 1, 1), bbox_transform=ax.transAxes)

sns.countplot(x='C_k3_remapped', data=hydro_sing_clustered,  # CHANGE HWERE
              palette=color_mapping2[:], saturation=1, ax=inset_ax)  # CHANGE HWERE

for spine in inset_ax.spines.values():
    spine.set_linewidth(0.5)   # thinner box lines

inset_ax.set_xlabel('', fontsize=6)
inset_ax.set_ylabel('$n$ catchments', fontsize=7)#$n$
inset_ax.set_yticks(np.arange(0, 250, 50))    ##CHANGE HERE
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


plt.savefig(rf'{OUT_DIR}/CC1/map_3cluster.png',bbox_inches='tight',dpi=300)   


#%% Define subset of the full dataframe
signatures = ['q_mean', 'slope_sawicz', 'var_slope_sawicz', 'baseflow_index', 'hfd_mean','q_5', 'q_95', 'hq_freq', 'hq_dur', 'lq_freq', 'lq_dur', 'zero_q_freq', 'cv', 'gini_mean', 'Parde_range', 'autocorr_lag1', 'autocorr_lag30', 'rld', 'hq_day', 'lq_day', 'days_between_hq_lq', 'fld', 'Flashiness_index', 'Q_var', 'Hq_doy_circular_var', 'Lq_doy_circular_var', 'circ_var_days_between_hq_lq', 'Parde_range_var', 'gini_var','hq_dur_var', 'hq_freq_var', 'lq_dur_var', 'lq_freq_var', 'q95_var', 'q5_var', 'qzero_var', 'hfd_var']
signatures2 = ['q_mean', 'slope_sawicz',  'baseflow_index', 'hfd_mean','q_5', 'q_95', 'hq_freq', 'hq_dur', 'lq_freq', 'lq_dur', 'hq_day', 'lq_day', 'days_between_hq_lq','zero_q_freq',  'cv', 'gini_mean', 'Parde_range', 'autocorr_lag1', 'autocorr_lag30', 'rld', 'fld', 'Flashiness_index', 'Q_std','std_slope_sawicz','hfd_std', 'Hq_doy_circular_std', 'Lq_doy_circular_std', 'circ_std_days_between_hq_lq', 'hq_freq_std','hq_dur_std', 'lq_dur_std', 'lq_freq_std', 'q95_std', 'q5_std', 'qzero_std','Parde_range_std', 'gini_std']

#%% The subsets we acutally use
subset = hydro_sing_clustered[signatures]

#%% Define visually nicer names for the figures
signature_nice_names = {
    "q_mean": r"$H_{{\mathrm{Q}}}$",
    "Q_var": r"$H_{\mathrm{V, \,Q}}$",
    "slope_sawicz": r"$H_{\mathrm{FDC}}$",
    "var_slope_sawicz": r"$H_{\mathrm{V,\,FDC}}$",
    "baseflow_index": r"$H_{\mathrm{BFI}}$",
    "hfd_mean": r"$H_{{\mathrm{t(HFD)}}}$",
    "hfd_var": r"$H_{\mathrm{V,\, t(HFD)}}$",
    'hfd_sin': r'$H_{\mathrm{t(HFD)_{WS}}}$',
    'hfd_cos': r'$H_{\mathrm{t(HFD)_{SA}}}$',
    "q_5": r"$H_{\mathrm{Q_5}}$",
    "q_95": r"$H_{\mathrm{Q_{95}}}$",
    "q5_var": r"$H_{\mathrm{V,\,{Q_{5}}}}$",
    "q95_var": r"$H_{\mathrm{V,\, {Q_{95}}}}$",
    "hq_freq": r"$H_{\mathrm{f(Q_{H})}}$",
    "hq_dur": r"$H_{\mathrm{D(Q_{H})}}$",
    "lq_freq": r"$H_{\mathrm{f(Q_{L})}}$",
    "lq_dur": r"$H_{\mathrm{D(Q_{L})}}$",
    "hq_freq_var": r"$H_{\mathrm{V,\, f(Q_{H})}}$",
    "hq_dur_var": r"$H_{\mathrm{V,\, D(Q_{H})}}$",
    "lq_freq_var": r"$H_{\mathrm{V,\,f(Q_{L})}}$",
    "lq_dur_var": r"$H_{\mathrm{V,\, D(Q_{L})}}$",
    "hq_day": r"$H_{\mathrm{t(Q_{H})}}$",
    "lq_day": r"$H_{\mathrm{t(Q_{L})}}$",
    'hq_sin': r'$H_{\mathrm{t({Q}_{H})_{WS}}}$',
    'hq_cos': r'$H_{\mathrm{t({Q}_{H})_{SA}}}$',
    'lq_sin': r'$H_{\mathrm{t({Q}_{L})_{WS}}}$',
    'lq_cos': r'$H_{\mathrm{t({Q}_{L})_{SA}}}$',
    "Hq_doy_circular_var": r"$H_{\mathrm{V, \,t(Q_{H})}}$",
    "Lq_doy_circular_var": r"$H_{\mathrm{V,\, t(Q_{L})}}$",
    "days_between_hq_lq": r"$H_{\mathrm{N(Q_{H}–Q_{L})}}$",
    "circ_var_days_between_hq_lq": r"$H_{\mathrm{V, \,N(Q_{H}–\text{Q}_{L})}}$",
    "zero_q_freq": r"$H_{\mathrm{f(Q_{Z})}}$",
    "qzero_var": r"$H_{\mathrm{V,\, f(Q_{Z})}}$",
    "rld": r"$H_{\mathrm{RLD}}$",
    "fld": r"$H_{\mathrm{FLD}}$",
    "Flashiness_index": r"$H_{\mathrm{RBI}}$",
    "gini_mean": r"$H_{{\mathrm{GC}}}$",
    "gini_var": r"$H_{\mathrm{V,\, GC}}$",
    "cv": r"$H_{\mathrm{CV}}$",
    "Parde_range": r"$H_{\mathrm{R(Parde)}}$",
    "Parde_range_var": r"$H_{\mathrm{V,\, R(Parde)}}$",
    "autocorr_lag1": r"$H_{\mathrm{AC_{1}}}$",
    "autocorr_lag30": r"$H_{\mathrm{AC_{30}}}$",
    "std_slope_sawicz": r"$H^{\sigma}_{\mathrm{FDC}}$",
    "Q_std": r"$H^{\sigma}_{\mathrm{Q}}$",
    "Hq_doy_circular_std": r"$H^{\sigma}_{\mathrm{t(Q_{H})}}$",
    "Lq_doy_circular_std": r"$H^{\sigma}_{\mathrm{t(Q_{L})}}$",
    "circ_std_days_between_hq_lq": r"$H^{\sigma}_{\mathrm{N(Q_{H}–Q_{L})}}$",
    "Parde_range_std": r"$H^{\sigma}_{\mathrm{R(Parde)}}$",
    "hq_dur_std": r"$H^{\sigma}_{\mathrm{D(Q_{H})}}$",
    "gini_std": r"$H^{\sigma}_{\mathrm{GC}}$",
    "hq_freq_std": r"$H^{\sigma}_{\mathrm{f(Q_{H})}}$",
    "lq_dur_std": r"$H^{\sigma}_{\mathrm{D(Q_{L})}}$",
    "lq_freq_std": r"$H^{\sigma}_{\mathrm{f(Q_{L})}}$",
    "q95_std": r"$H^{\sigma}_{\mathrm{Q_{95}}}$",
    "q5_std": r"$H^{\sigma}_{\mathrm{Q_{5}}}$",
    "qzero_std": r"$H^{\sigma}_{\mathrm{f(Q_{Z})}}$",
    "hfd_std": r"$H^{\sigma}_{\mathrm{HFD}}$"
}
#%% Map the signaure units to the signature
signature_units = {
    'q_mean' : '(mm d$^{-1}$)',
    'slope_sawicz' : '(–)',
    'baseflow_index': '(–)',
    'hfd_mean': '(doy)',

    'q_5' : '(mm d$^{-1}$)',
    'q_95' : '(mm d$^{-1}$)',

    'hq_freq': '(d yr$^{-1}$)',
    'hq_dur' : '(d)',
    'lq_freq' : '(d yr$^{-1}$)',
    'lq_dur' : '(d)',

    'hq_day' : '(doy)',
    'lq_day' : '(doy)',
    'days_between_hq_lq' : '(d)',

    'zero_q_freq' : '(d yr$^{-1}$)',

    'cv' : '(–)',
    'gini_mean' : '(–)',
    'Parde_range' : '(–)',

    'autocorr_lag1' : '(–)',
    'autocorr_lag30' : '(–)',

    'rld' : '(d$^{-1}$)',
    'fld' : '(d$^{-1}$)',
    'Flashiness_index' : '(–)',

    'Q_std': '(mm d$^{-1}$)',
    'std_slope_sawicz' : '(–)',

    'hfd_std' : '(doy)',
    'Hq_doy_circular_std' : '(doy)',
    'Lq_doy_circular_std' : '(doy)',
    'circ_std_days_between_hq_lq' : '(d)',

    'hq_freq_std' : '(d yr$^{-1}$)',
    'hq_dur_std' : '(d)',
    'lq_dur_std' : '(d)',
    'lq_freq_std' : '(d yr$^{-1}$)',

    'q95_std' : '(mm d$^{-1}$)',
    'q5_std' : '(mm d$^{-1}$)',
    'qzero_std' : '(d yr$^{-1}$)',

    'Parde_range_std': '(–)',
    'gini_std': '(–)'
}

#%% Redefine the colour map
#Create a colour scheme for the HRTs for all figures
color_mapping7 =    ['#F5C8E2',
                   #'#E89AC8',
                   '#D870B0',
                  # '#B04888', 
                   '#7A1F5C'
]
                  
                  
# Create a dictionary to map cluster labels (0-7) to colors in color_mapping2
cluster_color_map = {cluster: color for cluster, color in enumerate(color_mapping7)}

# Print the cluster-color mapping to know which cluster gets which color
for cluster, color in cluster_color_map.items():
    print(f'Cluster {cluster} -> Color {color}')
    

#%% Boxplot for all hydrological signatures.  NEED CHANGE of variables

n_vars = 37
n_cols = 4
n_rows = math.ceil(n_vars / n_cols)

fig, axes = plt.subplots(
    n_rows, n_cols, figsize=(28, 33),
    constrained_layout=False
)

axes = axes.flatten()

for i, signature in enumerate(signatures2[:n_vars]):
    nice_name = signature_nice_names.get(signature, signature)
    unit = signature_units.get(signature, '')

    # --- Boxplot ---
    sns.boxplot(
        x='C_k3_remapped', y=signature, data=hydro_sing_clustered, #change here!!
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
plt.savefig(rf'{OUT_DIR}/CC1/boxplot_HS_k3.png', bbox_inches='tight', dpi=300)

#%% Make  copy of the timeseries and hydrological signatures dataframe

hydro_sign_C = hydro_sing_clustered.copy()

timeseries_EU_copy = timeseries_EU.copy()

#%% Precompute Mean monthly Q
# use group by index month mean or median
monthly_mean = timeseries_EU_copy.groupby(timeseries_EU_copy.index.month).mean()

#%% Clusters ( for correct labeling from 1-10 and nor 0-9)
CK10 = hydro_sing_clustered['C_k3_remapped']
clusters = np.sort(CK10.unique())

#%% Pre-calculating the flow duration curve
n_exceedance_points = 100
exceedance_common = np.linspace(0, 1, n_exceedance_points)

cluster_fdcs = {}  # dictionary to store mean FDCs and optionally individual interpolated flows

for i, cluster in enumerate(clusters):
    cluster_stations = CK10[CK10 == cluster].index
    all_interpolated_flows = []
    
    for station in cluster_stations:
        data = timeseries_EU_copy[station].dropna()
        sorted_flows = np.sort(data)[::-1]
        exceedence = np.arange(1., len(sorted_flows) + 1) / len(sorted_flows)
        interp_func = interp1d(exceedence, sorted_flows, bounds_error=False, fill_value="extrapolate")
        interpolated_flows = interp_func(exceedance_common)
        all_interpolated_flows.append(interpolated_flows)
    
    cluster_fdcs[cluster] = {
        'mean': np.mean(all_interpolated_flows, axis=0),
        'all': all_interpolated_flows  # optional: only if you want to plot individual curves
    }
    
#%% Precomputing the high and low flows
bin_edges = np.linspace(0, 366, 31)
cluster_hq_lq_hist = {}

for cluster in clusters:
    cluster_stations = CK10[CK10 == cluster].index
    hq_days = hydro_sign_C.loc[cluster_stations, 'hq_day'].dropna()
    lq_days = hydro_sign_C.loc[cluster_stations, 'lq_day'].dropna()
    
    hq_hist, _ = np.histogram(hq_days, bins=bin_edges)
    lq_hist, _ = np.histogram(lq_days, bins=bin_edges)
    
    cluster_hq_lq_hist[cluster] = {
        'hq': hq_hist,
        'lq': lq_hist
    }


#%% Signatures and boxplots

# Need to adjust the spacing beetwen the signature name and the units on the y axis

def circ_summary(counts, bin_edges, lo=5, hi=95, period=366):
    """Circular mean and lo/hi percentiles of a doy histogram (bin resolution)."""
    centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    counts = np.asarray(counts, dtype=float)
    theta = centers / period * 2 * np.pi

    # circular mean
    mean_theta = np.angle(np.sum(counts * np.exp(1j * theta)))
    mean_doy = (mean_theta % (2 * np.pi)) / (2 * np.pi) * period

    # rotate so the circular mean sits in the middle, then take plain percentiles
    shifted = (centers - mean_doy + period / 2) % period
    order = np.argsort(shifted)
    cum = np.cumsum(counts[order]) / counts.sum()
    p_lo = np.interp(lo / 100, cum, shifted[order])
    p_hi = np.interp(hi / 100, cum, shifted[order])

    back = lambda x: (x - period / 2 + mean_doy) % period
    return mean_doy, back(p_lo), back(p_hi)

# Boxplot features and nicer labels
boxplot_features = [
    'baseflow_index', 'gini_mean', 'autocorr_lag30', 
    'rld', 'Flashiness_index', 'days_between_hq_lq'
]

signature_nice_names2 = {
    'baseflow_index': r"$H_{\mathrm{BFI}}$",
    'gini_mean': r"$H_{{\mathrm{GC}}}$",
    'days_between_hq_lq': r"$H_{\mathrm{N(Q_{H}–Q_{L})}}$",
    'autocorr_lag30': r"$H_{\mathrm{AC}_{30}}$",
    'rld': r"$H_{\mathrm{RLD}}$",
    'Flashiness_index': r"$H_{\mathrm{RBI}}$",
}

signature_units = {
    'baseflow_index':  "(-)",
    'gini_mean': "(-)",
    'days_between_hq_lq': "(d)",
    'autocorr_lag30': "(-)",
    'rld': "(d$^{-1}$)",
    'Flashiness_index': "(-)"
}

plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['mathtext.default'] = 'regular'

# Global parameters
global_max_qmean = 10
global_min_fdc = 1e-2
global_max_fdc = 1e2

# Ticks
bin_edges = np.linspace(0, 366, 31)
day_ticks = [0, 152, 335]
day_labels = ['Jan', 'Jul', 'Dec']
month_ticks = [1, 6, 12]
month_labels = ['Jan', 'Jul', 'Dec']

#Font settings
label_fontsize = 18
tick_fontsize = 16
title_fontsize = 26
title_fontsize1 = 22

# Figure layout
fig = plt.figure(figsize=(28, 26))
gs = gridspec.GridSpec(
    7, 1, figure=fig,
    height_ratios=[1, 1, 1, 1, 1, 0.08, 1.2]  # Bottom row taller for boxplots
)

# Top grid (4 rows × n_clusters columns)
gs_top = gridspec.GridSpecFromSubplotSpec(4, len(clusters), subplot_spec=gs[:5, 0])

# Plot hydro signatures
for i, cluster in enumerate(clusters):
    cluster_stations = CK10[CK10 == cluster].index
    color = color_mapping7[i]

    # Row 1: Monthly mean Q 
    ax = fig.add_subplot(gs_top[0, i])
    for station in cluster_stations:
        ax.plot(monthly_mean[station], c=color, alpha=0.2)
    cluster_mean = monthly_mean[cluster_stations].mean(axis=1)
    ax.plot(cluster_mean, c='black', linewidth=1)
    cluster_mean = monthly_mean[cluster_stations].mean(axis=1)
    q05 = monthly_mean[cluster_stations].quantile(0.05, axis=1)
    q95 = monthly_mean[cluster_stations].quantile(0.95, axis=1)

    ax.plot(cluster_mean, c='black', linewidth=1)
    ax.plot(q05, c='black', linewidth=1.2, linestyle='--')
    ax.plot(q95, c='black', linewidth=1.2, linestyle='--')
    ax.set_ylim(0, global_max_qmean)
    ax.set_title(f'C1.H{cluster + 1}', fontsize=title_fontsize1)
    ax.set_xticks(month_ticks)
    ax.set_xticklabels(month_labels)
    ax.tick_params(axis='x', labelsize=tick_fontsize)
    ax.tick_params(axis='y', labelsize=tick_fontsize)

    if i == 0:
        ax.set_ylabel('$H_{Q}$', fontsize=title_fontsize, labelpad=35)
        # Smaller unit label below
        ax.text(-0.10, 0.5, "(mm d$^{-1}$)", transform=ax.transAxes, rotation=90, va='center', ha='center',fontsize=18)
        ax.set_xlabel('Month', fontsize=label_fontsize)


    # Row 2: Flow Duration Curve (precomputed)
    ax = fig.add_subplot(gs_top[1, i])
    for interpolated_flows in cluster_fdcs[cluster]['all']:
        ax.plot(exceedance_common, interpolated_flows, c=color, alpha=0.2, linewidth=1)
    ax.plot(exceedance_common, cluster_fdcs[cluster]['mean'], c='black', linewidth=1)
    fdc_arr = np.array(cluster_fdcs[cluster]['all'])   # shape: (n_catchments, n_points)
    fdc_p05 = np.nanpercentile(fdc_arr, 5, axis=0)
    fdc_p95 = np.nanpercentile(fdc_arr, 95, axis=0)

    ax.plot(exceedance_common, cluster_fdcs[cluster]['mean'], c='black', linewidth=1)
    ax.plot(exceedance_common, fdc_p05, c='black', linewidth=1.2, linestyle='--')
    ax.plot(exceedance_common, fdc_p95, c='black', linewidth=1.2, linestyle='--')
    ax.semilogy()
    ax.set_ylim(global_min_fdc, global_max_fdc)
    ax.yaxis.set_major_locator(LogLocator(numticks=3))
    ax.tick_params(length=7, width=1)
    ax.tick_params(axis='x', labelsize=tick_fontsize)
    ax.tick_params(axis='y', labelsize=tick_fontsize)
    ax.set_xticks([0, 0.5, 1.0])
    ax.set_xticklabels(["0", "0.5", "1"])

    if i == 0:
        ax.set_ylabel('$H_{{FDC}}$', fontsize=title_fontsize, labelpad=20)
        ax.text(-0.11, 0.5, "(-)", transform=ax.transAxes, rotation=90, va='center', ha='center',fontsize=18)
        ax.set_xlabel('Exceedance P (-)', fontsize=label_fontsize)


    # Row 3: Timing of High Flows 
    ax = fig.add_subplot(gs_top[2, i])
    ax.bar(
        bin_edges[:-1],
        cluster_hq_lq_hist[cluster]['hq'],
        width=np.diff(bin_edges),
        color=color, edgecolor='black', alpha=0.7
    )
    ax.set_xlim(0, 366)
    ax.set_xticks(day_ticks)
    ax.set_xticklabels(day_labels)
    ax.tick_params(axis='x', labelsize=tick_fontsize)
    ax.tick_params(axis='y', labelsize=tick_fontsize)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5)) 

    if i == 0:
        ax.set_ylabel('$H_{t({Q}_{H})}$', fontsize=title_fontsize, labelpad=25)
        ax.text(-0.08, 0.5, "(n catchments)", transform=ax.transAxes, rotation=90, va='center', ha='center',fontsize=18)
        ax.set_xlabel('doy', fontsize=label_fontsize)


    #  Row 4: Timing of Low Flows 
    ax = fig.add_subplot(gs_top[3, i])
    ax.bar(
        bin_edges[:-1],
        cluster_hq_lq_hist[cluster]['lq'],
        width=np.diff(bin_edges),
        color=color, edgecolor='black', alpha=0.7
    )
    ax.set_xlim(0, 366)
    ax.set_xticks(day_ticks)
    ax.set_xticklabels(day_labels)
    ax.tick_params(axis='x', labelsize=tick_fontsize)
    ax.tick_params(axis='y', labelsize=tick_fontsize)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5)) 

    if i == 0:
        ax.set_ylabel('$H_{t({Q}_{L})}$', fontsize=title_fontsize, labelpad=25)
        ax.text(-0.08, 0.5, "(n catchments)", transform=ax.transAxes, rotation=90, va='center', ha='center',fontsize=18)
        ax.set_xlabel('doy', fontsize=label_fontsize)


#  Bottom row: 6 boxplots side by side
gs_bottom = gridspec.GridSpecFromSubplotSpec(
    1, len(boxplot_features),
    subplot_spec=gs[6, 0], wspace=0.5
)

for j, feature in enumerate(boxplot_features):

    ax = fig.add_subplot(gs_bottom[0, j])
    ax.set_clip_on(False)

    sns.boxplot(
        x='C_k3_remapped',                              # change here!!!!
        y=feature,
        data=hydro_sing_clustered,
        palette=color_mapping7,
        ax=ax,
        showfliers=False,
        showcaps=False,
        width=0.6
    )

    # Get latex name and unit
    label_latex = signature_nice_names2.get(feature, feature)
    unit = signature_units.get(feature, "")

    # Remove default titles + y labels
    ax.set_title("")
    ax.set_ylabel("")
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5)) 
    
    n_clusters = len(clusters)
    ax.set_xticks(range(n_clusters))
    ax.set_xticklabels(range(1, n_clusters + 1))

    #  PLACE TITLE (LaTeX) ON Y AXIS 
    MAIN_X = -0.35      # closer to axis
    UNIT_X = -0.24      # unit slightly further left

    # Main signature name
    ax.text(
        MAIN_X, 0.5, label_latex,
        transform=ax.transAxes,
        rotation=90,
        va='center', ha='center',
        fontsize=title_fontsize
    )

    # Unit below it
    ax.text(
        UNIT_X, 0.5, unit,
        transform=ax.transAxes,
        rotation=90,
        va='center', ha='center',
        fontsize=label_fontsize
    )

    # Tick styling
    ax.tick_params(axis='x', labelsize=tick_fontsize)
    ax.tick_params(axis='y', labelsize=tick_fontsize)

    # No per-subplot x labels
    ax.set_xlabel("")


fig.text(0.5, 0.03, "C1.H", ha='center', va='center', fontsize=22)

# Panel labels for the s (a–d)
fig.text(0.01, 0.965, "(a)", fontsize=26,  va='center')
fig.text(0.01, 0.78, "(b)", fontsize=26,  va='center')
fig.text(0.01, 0.59, "(c)", fontsize=26,  va='center')
fig.text(0.01, 0.4, "(d)", fontsize=26,  va='center')


# y-position for all boxplot labels (same height as the y-axis title)
y_box = 0.2     # adjust as needed to align with boxplot row

# x-positions for each boxplot panel label 
x_positions = [0.01, 0.18, 0.336, 0.5, 0.67, 0.833]   # one per boxplot

boxplot_labels = ["(e)", "(f)", "(g)", "(h)", "(i)", "(j)"]

for x, label in zip(x_positions, boxplot_labels):
    fig.text(x, y_box, label,
             fontsize=26,  ha='left', va='center')
    
# Final layout adjustments
plt.tight_layout(pad=1.2)
plt.subplots_adjust(
    left=0.05, right=0.98, top=0.97, bottom=0.06,
    hspace=0.2, wspace=0.38
)


plt.savefig(rf'{OUT_DIR}/CC1/hydrologicalsignatures_HRT3.png', bbox_inches='tight', dpi=300)
