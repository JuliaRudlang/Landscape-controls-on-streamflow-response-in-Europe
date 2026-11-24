# Climatic regions, hydrological regime types and their landscape predictors across Europe

Code accompanying:

> Rudlang, J. M., do Nascimento, T. V. M., Ragno, E., Fenicia, F., and Hrachowitz, M.: *[final title]*, Hydrology and Earth System Sciences (submitted), 2026.

DOI (code and data): *[Zenodo DOI of this repository – added after the first release]*

The analysis uses 6952 European catchments from the EStreams dataset (Nascimento et al., 2024) and builds on Rudlang et al. (2026). It
1. groups the catchments into eight climatic regions (k-means on 45 climate attributes and projected coordinates),
2. identifies 3–5 hydrological regime types (HRTs) within each region (k-means on 40 hydrological signatures), and
3. predicts HRT membership from 37 landscape attributes with a Random Forest classifier per region and ranks the attributes with SHAP.

## Region names

The paper calls the climatic regions **C1–C8** and the HRTs **C1.H1, C1.H2, …**. Inside the code and in the output folders and file names the regions are called **CC1–CC8**. This was kept so that the code matches the data files in the Zenodo record. CC*x* in the code is C*x* in the paper.

| Paper | Region | Final number of HRTs (k) |
|---|---|---|
| C1 | Cold Alpine | 3 |
| C2 | Cool maritime | 4 |
| C3 | Sub-arctic Nordic | 3 |
| C4 | Transitional temperate | 3 |
| C5 | Humid continental | 5 |
| C6 | Warm temperate | 5 |
| C7 | Continental | 4 |
| C8 | Mediterranean | 3 |

## Setup

1. Install Python 3 (tested with Python 3.11.7) and the packages in `requirements.txt`.
2. The data are in the `data/` folder of this repository (see *Data* below).
3. At the top of **each** script, set
   - `DATA_DIR`: the `data/` folder of this repository. **All** data are read from here.
   - `OUT_DIR`: the folder where results and figures are written. The scripts create the figure sub-folders (`Check`, `Figures`, `CC1`–`CC8`) if they don't exist.

The `data/` folder contains both the input data and the intermediate results of every step, so each script can be run on its own. Data files written by a script get the same name as the corresponding file in `data/`. To run the whole chain from scratch with your own intermediate results, set `DATA_DIR` and `OUT_DIR` to the same folder.

The scripts are Spyder cell scripts (`#%%`) and can be run top to bottom.

## Workflow

Run the scripts in this order. The "Paper" column gives the figure or table each script produces.

| Step | Script | What it does | Main output (in `OUT_DIR`) | Paper |
|---|---|---|---|---|
| 1 | `01_climate_regions.py` | k-means clustering of the catchments into climatic regions: diagnostics for k = 2–19 (elbow, silhouette, bootstrap ARI stability), final k = 8 | `climate_regions.csv` (region per catchment: column `CC8_remapped`) | Fig. S2 |
| 1b | `01b_climate_regions_without_nested_catchments.py` | Sensitivity test: climatic regions derived without nested catchments | `Check/climate_clusters_nonested.csv` | Fig. S4, Sect. S1.2 |
| 2 | `C1/02_C1_hydrological_regime_types.py` … `C8/02_C8_…` | Per region: k-means on 40 hydrological signatures. Diagnostics for k = 2–19, then the final k (table above). HRTs are numbered by increasing slope of the flow duration curve. | `hrt_labels_CCx.csv` (HRT per catchment: column `C_k{k}_remapped`) | Figs. S7, S8 |
| 3 | `C1/03_C1_random_forest_shap.py` … `C8/03_C8_…` | Per region: stratified 15 % hold-out test set, hyperparameter search (5000 Monte Carlo realisations), 5-fold cross-validation, spatial block cross-validation, SHAP, correlation screening (abs(Spearman r) > 0.7) and the reduced-attribute check | `shap_summary_CCx.csv`, `dominant_category_CCx.csv`, `confusion_matrix_CCx.npz` | Table S3, Table S4, Figs. S9–S11 |
| 4a | `04a_fig2_map_regions_HRTs.py` | Map of the regions and HRTs with the stacked bar chart | `Figures/region_hrt_maps_stackedbar.png` | Fig. 2 |
| 4b | `04b_fig3_hydrological_signatures.py` | Selected hydrological signatures per region and HRT | `Figures/region_hrt_signatures_v3_*.png` | Fig. 3 |
| 4c | `04c_table2_figS6_HRT_labels.py` | Median signature values used for the HRT labels | `Figures/HRT_medians_all_regions.csv/.png` | Table 2, Fig. S6 |
| 4d | `04d_fig4_confusion_matrices.py` | Confusion matrices of all regions | `Figures/confusion_matrices_all_regions.png` | Fig. 4 |
| 4e | `04e_fig5_map_dominant_landscape_category.py` | Map of the highest-ranked landscape category per HRT | `Figures/dominant_category_3x3.png` | Fig. 5 |
| 4f | `04f_fig6_shap_heatmap.py` | Combines the regional SHAP summaries and draws the heatmap. **Run before 4g.** | `shap_summary_all_regions.csv`, `Figures/shap_heatmap_all_regions.png` | Fig. 6 |
| 4g | `04g_fig7_landscape_attribute_boxplots.py` | Selected landscape attributes per region and HRT | `Figures/region_hrt_landscape.png` | Fig. 7 |
| 5a | `05a_figS5_climate_attributes_per_region.py` | Climate attributes per climatic region | `Figures/boxplot_CC8_climate.png` | Fig. S5 |
| 5b | `05b_landscape_attributes_per_region.py` | Landscape attributes per climatic region (not in the paper) | `Figures/boxplot_CC8_landscape.png` | – |

## Data

All files are in the `data/` folder. The input data are derived from EStreams (Nascimento et al., 2024; https://doi.org/10.5281/zenodo.14778580).

### Input data

| File | Content | Used by |
|---|---|---|
| `climate_attributes.csv` | 45 climate attributes per catchment | 01, 01b |
| `catchment_coordinates.csv` | Catchment ID and coordinates (`basin_id`, `lon_snap`, `lat_snap`) for the maps | 01, 01b |
| `hydrological_signatures.csv` | 40 hydrological signatures per catchment | 02 (all regions) |
| `climate_landscape_attributes.csv` | Climate and landscape attributes per catchment (the 37 landscape attributes are the Random Forest predictors) | 02, 03 (all regions), 04g, 05b |
| `nonnested_catchments.csv` | Catchments that are not nested in another catchment of the sample | 01b |
| `streamflow_timeseries.csv` | Daily streamflow (mm d⁻¹). **Not included**, see below. | 02 (all regions), 04b |

**Streamflow time series.** The daily streamflow data cannot be redistributed here. They are available from EStreams (Nascimento et al., 2024) and the data providers listed there. The time series are only needed for the figures of mean monthly flow, flow duration curves and high/low flows (in the 02 scripts and in 04b). The clustering and the Random Forest analysis use the pre-computed signatures in `hydrological_signatures.csv` and run without them.

### Intermediate results

| File | Content | Produced by | Used by |
|---|---|---|---|
| `climate_regions.csv` | Climatic region per catchment (column `CC8_remapped`) | 01 | 02 (all regions), 04g, 05a, 05b |
| `hrt_labels_CC1.csv` … `hrt_labels_CC8.csv` | Signatures and HRT per catchment for each region (column `C_k{k}_remapped`) | 02 | 03, 04a, 04b, 04c, 04e, 04g |
| `shap_summary_CC1.csv` … `_CC8.csv` | Mean absolute SHAP values per attribute and HRT | 03 | 04f |
| `dominant_category_CC1.csv` … `_CC8.csv` | Highest-ranked landscape category per HRT | 03 | 04e |
| `confusion_matrix_CC1.npz` … `_CC8.npz` | Cross-validated confusion matrices | 03 | 04d |
| `shap_summary_all_regions.csv` | SHAP summaries of all regions combined | 04f | 04f, 04g |

## Notes

- **Choice of k.** Scripts 01 and 02 first compute the diagnostics used to choose k (elbow, silhouette score, and bootstrap stability as the adjusted Rand index over 50 bootstrap samples; clusterings with a mean ARI ≥ 0.7 are considered stable). The final k is then set in the cell "Final k-means clustering". The cells we used to compare alternative values of k during the analysis have been removed.
- **Random Forest hyperparameters.** The results of the Monte Carlo hyperparameter search are not included. The search can be rerun with the 03 scripts (it writes `rf_hyperparameter_search_CCx.csv` to `OUT_DIR`). The final values per region (median of the retained realisations; Table S3 in the Supplement) are entered by hand in the cross-validation loop rather than read from `best_params`, so the rest of each 03 script can be run without the search.
- **Reproducibility.** All clustering and Random Forest steps use `random_state = 42`. k-means results can still differ between scikit-learn versions (the default `n_init` changed in version 1.4), so use the package versions in `requirements.txt`. The HRT labels used in the paper are the ones in the `hrt_labels_CCx.csv` files in `data/`.
- **Figure 2 drawing order.** `DRAW_ORDER` in `04a_fig2_map_regions_HRTs.py` can be `'largest_first'` (largest HRT drawn first, so small HRTs end up on top; used in the paper) or `'random'` (all catchments drawn in random order).
- **Script 01b** still contains exploratory cells and reads `climate_clustering_coords_nosnowcover_260526.csv` from `OUT_DIR` for a comparison with an earlier clustering. It writes its own file (`Check/climate_clusters_nonested.csv`), so it does not overwrite `climate_regions.csv`.

## License

Code: MIT License (see `LICENSE`). Data in `data/`: Creative Commons Attribution 4.0 International (CC BY 4.0); the data are derived from EStreams (Nascimento et al., 2024), please also cite that dataset.

## References

- Nascimento, T. V. M. do, et al.: EStreams: An integrated dataset and catalogue of streamflow, hydro-climatic and landscape variables for Europe, Scientific Data, 11, 879, 2024.
- Rudlang, J. M., do Nascimento, T. V. M., van der Ent, R., Fenicia, F., and Hrachowitz, M.: Climate and landscape jointly control European streamflow behaviour, Hydrol. Earth Syst. Sci., 30, 4481–4508, https://doi.org/10.5194/hess-30-4481-2026, 2026.
