#Global Live Landslide Risk Predictor(India and Japan)
    

	It is an AI powered disaster management tool that predicts landslide susceptibility across India and Japan. It relies on satellite terrain and land-cover data (static bands) — not live weather — and can be re-run on any day to produce a fresh susceptibility map.
 

#project Overview

	Landslides are devastating disasters...traditional models are often regional and historical. This project uses MACHINE LEARNING combined with SATELLITE DATA to produce a landslide susceptibility map for India and Japan. (Map attached is of the specific day the code was run. Specifically on 24TH NOVEMBER 2026)

#Working
The system isn’t live because automation(cron) hasn’t been set up 

--->Training Data
    - Hazards (Label 1): 1,347 real historical landslides from the Global Landslide Catalog (India + Japan).
   - Safe (Label 0): 4,041 ring-sampled pseudo-absence points (100–1000 m annulus around each real landslide — "hard negatives"), 2× oversampled so enough survive the filters; filtered to remove ocean/void (DEM ≤ 0) and steep slopes (slope ≥ 15°). After filtering: 2,993 rows, 1,346 hazard / 1,647 safe (≈45/55).
   - Ring sampling replaced random bounding-box sampling: random negatives (flat plains) produced a misleading AUC ~0.95 by teaching the model "mountain vs plain" rather than real instability signals.

--->Features Extracted via Google Earth Engine:**
   - **Terrain (Copernicus DEM 30 m):** Elevation, Slope (30 m), Aspect (sin/cos — circular-safe), slope_90 (90 m smoothed slope), TPI (Topographic Position Index, 90 m)
   - **Vegetation:** NDVI (MODIS 3-year median)
   - **Land cover:** ESA WorldCover v200 10 m — built-up class (50) as a binary indicator
   - **Tested and rejected:** soil texture (OpenLandMap 250 m), extreme rainfall (CHIRPS heavy-day count / max daily), local relief / TRI / multi-scale slope / curvature, 5-year mean rainfall — none improved over the 7-feature baseline (AUC 0.778). Soil and rainfall are spatially constant over the 100–1000 m ring, so they cannot discriminate ring negatives from landslides.

--->The AI Model:
   - **Final model:** RANDOM FOREST CLASSIFIER (Scikit-Learn, 100 trees, `class_weight='balanced'`, `random_state=42`), 8 features: `DEM`, `slope_y`, `NDVI`, `aspect_sin`, `aspect_cos`, `slope_90`, `tpi`, `lulc_50`.
   - **5-fold spatial CV (GroupKFold, 0.5° blocks):** AUC 0.807 ± 0.022, accuracy 0.781 ± 0.010, balanced accuracy 0.765 ± 0.016, hazard recall 0.623 ± 0.046 (threshold 0.50).
   - **Single held-out test split (0.5° blocks):** AUC 0.784, accuracy 0.793, macro F1 0.764, hazard recall 0.549, safe recall 0.956 (threshold 0.50).
   - **Decision rule:** `(predict_proba[:,1] >= 0.50)`; threshold selected on out-of-fold predictions (training only). Raising the threshold to 0.55–0.60 reaches ~0.80 accuracy at the cost of hazard recall (~0.53–0.55).
   - **Ablation (same 0.5° split, AUC):** 3-feature baseline (DEM/slope/NDVI) 0.753 → +aspect/slope_90 0.772 → +TPI 0.778 → +lulc_50 **0.784** (final) | +soil 0.734 | +extreme rainfall 0.745–0.753 | +relief/TRI/slope_270/curvature ≤ 0.766 | HistGradientBoosting / RF+HGB ensemble 0.773 | semi-supervised negative selection 0.775.

---->The Live System:
   - The system samples 5,000 random points over India + Japan and extracts the same **static** bands as the final model (DEM, slope, aspect, slope_90, TPI, NDVI, LULC) at `scale=30` (matching training; the earlier version used `scale=1000` which caused a train/test scale mismatch).
   - **Live rainfall (GPM) is NOT used** — rainfall was removed as a feature because it did not improve spatial-split performance (see ablation). The "live" output is therefore a **static susceptibility map**, not a real-time forecast.
   - Prediction uses `rf_final` loaded from `landslide_model.pkl` with `threshold=0.50` on `predict_proba`.
   - It outputs an interactive map (Folium) showing Safe (Green) and Hazard (Red) zones, with tooltips for elevation, slope, NDVI and LULC class (`live_risk_map_python_v4.html`).

NOTE: I TESTED SEVERAL ADDITIONAL FEATURES — soil texture (OpenLandMap 250 m), extreme rainfall (CHIRPS heavy-day count / max daily), local relief / TRI / multi-scale slope / curvature, HistGradientBoosting and an RF+HGB ensemble, and semi-supervised negative selection. None improved over the 7-feature baseline (AUC 0.778). The final model adds only the WorldCover built-up class (`lulc_50` → AUC 0.784 single split / 0.807 CV). The earlier ~91% accuracy was inflated by random bounding-box negatives and a non-spatial split; the strict ring-negative + spatial-CV setup gives the honest numbers above.

## Repository Contents
- `Notebooks/Disaster_Management.ipynb`: The Jupyter Notebook containing data extraction, feature engineering, and model training.
- `landslide_model.pkl`: The trained Random Forest model (final 8-feature version).
- `live_risk_map_python_v4.html`: The interactive live map generated for 24 NOVEMBER 2026.
- `app.py`: The Streamlit web application code.
- `Data/live_grid_for_python_.csv`: The live prediction grid data used by the app.
- Intermediate feature exports in `Data/`: `terrain_sample_.csv`, `landslide_data_.csv`, `terrain_shape_.csv`, `terrain_shape_v2_.csv`, `lulc_.csv`.

## Tech Stack
- **Python** (Pandas, Scikit-Learn, Folium)
- **Google Earth Engine** (GEE Python API)
- **Satellite Data:** Copernicus DEM (30 m), MODIS NDVI, ESA WorldCover v200 (10 m)
- **Tested / rejected:** CHIRPS rainfall, NASA GPM, OpenLandMap soil

# WEBSITE: https://landslide-ai-india-japan.streamlit.app/

## LIMITATIONS
- Current version produces a snapshot of a fixed date. Automated scheduling has not been set up.
- Study area limited: Model was trained on data from India and Japan only. Performance in other regions is untested.
- **Strict ring-negative ceiling:** with 100–1000 m ring negatives and 30 m terrain features, AUC plateaus at ~0.81 (5-fold CV). Hazard recall is ~0.62 at threshold 0.50 — the model misses ~38% of landslides. It is suitable for screening / prioritisation, not early warning.
- **Static susceptibility, not forecast:** rainfall was tested and rejected as a feature, so the map does not respond to current weather. Live GPM rainfall is not used by the model.
- **Class balance ~45/55** (hazard/safe) — report balanced accuracy and per-class recall alongside plain accuracy.
- **Earlier accuracy (~91%) was inflated** by random bounding-box negatives and a random (non-spatial) split. The current numbers use 0.5° spatial blocks (GroupKFold) and hard ring negatives.
- **Threshold choice matters:** at threshold 0.50 (accuracy 0.781, hazard recall 0.623 on CV); at 0.55–0.60 accuracy ~0.80 but hazard recall drops to ~0.53–0.55.

## PLANNED FIX
- Spatial evaluation is now implemented: 5-fold GroupKFold and a held-out GroupShuffleSplit with 0.5° grid blocks. Further work: test 0.1° and 0.25° blocks for sensitivity; add a sensitivity row with a wider ring (200–2000 m, expected AUC ~0.85) to the writeup; combine the static susceptibility layer with a separate live rainfall trigger rule.
