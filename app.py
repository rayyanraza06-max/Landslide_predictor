import streamlit as st
import pandas as pd
import numpy as np
import folium
from folium.plugins import HeatMap
from streamlit_folium import st_folium
import joblib
import json

# Page Setup
st.set_page_config(page_title="Live Landslide Risk AI", layout="wide", page_icon="🌍")
st.title("Live Landslide Risk Predictor")
st.markdown("Regions: India & Japan | Powered by: Satellite Terrain + ESA WorldCover + Random Forest AI")

# Load the Model
@st.cache_resource
def load_model():
    return joblib.load('landslide_model.pkl')

try:
    rf = load_model()
except Exception as e:
    st.error(f"Model not found. Please ensure landslide_model.pkl is uploaded. Error: {e}")
    st.stop()

# sanity: expect the final 8-feature model
if getattr(rf, 'n_features_in_', None) != 8:
    st.error(f"Loaded model expects {rf.n_features_in_} features, not 8. Upload the final landslide_model.pkl (8-feature rf_final).")
    st.stop()

# Threshold (matches the reported evaluation at threshold 0.50)
THRESHOLD = 0.50

# Load the Data
@st.cache_data
def load_data():
    df = pd.read_csv('Data/live_grid_for_python_.csv')

    def extract_coords(geo_data):
        if isinstance(geo_data, str):
            if geo_data.startswith('{'):
                try:
                    data = json.loads(geo_data)
                    return pd.Series([data['coordinates'][1], data['coordinates'][0]])
                except Exception:
                    pass
            if 'POINT' in geo_data:
                try:
                    coords = geo_data.replace('POINT (', '').replace(')', '').split(' ')
                    return pd.Series([float(coords[1]), float(coords[0])])
                except Exception:
                    pass
        return pd.Series([None, None])

    df[['latitude', 'longitude']] = df['.geo'].apply(extract_coords)
    df = df.dropna(subset=['latitude', 'longitude'])
    return df

# Process Data
with st.spinner("Loading satellite data and running AI predictions..."):
    df_live = load_data()

    # column normalisation
    if 'slope' in df_live.columns and 'slope_y' not in df_live.columns:
        df_live = df_live.rename(columns={'slope': 'slope_y'})
    elif 'slope_x' in df_live.columns and 'slope_y' not in df_live.columns:
        df_live = df_live.rename(columns={'slope_x': 'slope_y'})

    # required bands for the final 8-feature model
    required = ['DEM', 'slope_y', 'NDVI', 'aspect', 'slope_90', 'tpi', 'lulc']
    missing = [c for c in required if c not in df_live.columns]
    if missing:
        st.error(
            f"Live grid is missing columns {missing}. "
            "Re-run the corrected live export cell (it must sample aspect, slope_90, tpi, lulc at scale=30) "
            "and upload the fresh live_grid_for_python_.csv."
        )
        st.stop()

    # feature engineering — mirror training exactly
    df_live['aspect_sin'] = np.sin(np.radians(df_live['aspect']))
    df_live['aspect_cos'] = np.cos(np.radians(df_live['aspect']))
    df_live['lulc_50']    = (df_live['lulc'] == 50).astype(int)   # built-up class

    # final feature list (must match rf_final training order)
    features = ['DEM', 'slope_y', 'NDVI', 'aspect_sin', 'aspect_cos',
                'slope_90', 'tpi', 'lulc_50']

    X_live = df_live[features].dropna()
    df_live = df_live.loc[X_live.index]
    proba = rf.predict_proba(X_live)[:, 1]
    df_live['Probability'] = proba
    df_live['Prediction'] = (proba >= THRESHOLD).astype(int)

# Dashboard Metrics
total_points = len(df_live)
hazards = int((df_live['Prediction'] == 1).sum())
safe = int((df_live['Prediction'] == 0).sum())

col1, col2, col3 = st.columns(3)
col1.metric("Total Monitored Points", total_points)
col2.metric("High Risk (Hazards)", hazards, delta_color="inverse")
col3.metric("Safe Zones", safe)

st.divider()

# MAP SECTION WITH TOGGLE
st.subheader("Interactive Risk Map")

map_type = st.radio(
    "Choose Map Style:",
    ("Interactive Dots (Hover for details)", " Heatmap (Fast overview of hazard density)"),
    horizontal=True
)

m = folium.Map(location=[25.0, 95.0], zoom_start=4, tiles='Esri.WorldImagery')

if map_type == "Interactive Dots (Hover for details)":
    st.markdown("*Hover over the dots to see elevation, slope, NDVI and land-cover class.*")

    for row in df_live.to_dict('records'):
        color = 'red' if row['Prediction'] == 1 else 'green'
        tooltip_text = (
            f"<b>{'HAZARD' if row['Prediction'] == 1 else 'SAFE'}</b><br>"
            f"📍 <b>Lat:</b> {row['latitude']:.4f}, <b>Lon:</b> {row['longitude']:.4f}<br>"
            f"Elev: {row['DEM']:.0f} m<br>"
            f"Slope: {row['slope_y']:.2f}°<br>"
            f"NDVI: {row['NDVI']:.2f}<br>"
            f"LULC class: {int(row['lulc'])}<br>"
            f"Hazard prob: {row['Probability']:.2f}"
        )
        folium.CircleMarker(
            location=[row['latitude'], row['longitude']],
            radius=2.5,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.5,
            weight=0.5,
            tooltip=folium.Tooltip(tooltip_text)
        ).add_to(m)

elif map_type == " Heatmap (Fast overview of hazard density)":
    st.markdown("*This heatmap only shows the areas predicted as **High Risk (Hazards)**.*")
    hazard_points = df_live[df_live['Prediction'] == 1]
    heat_data = hazard_points[['latitude', 'longitude']].values.tolist()
    HeatMap(heat_data, radius=12, blur=15, min_opacity=0.5).add_to(m)

# Display Map (won't rerun on click)
st_folium(m, width=1100, height=600, returned_objects=[])

# Sidebar
st.sidebar.header("About the AI")
st.sidebar.info(
    "Random Forest Classifier (100 trees, balanced class weights) trained on "
    "India + Japan landslide inventory with ring-sampled hard negatives "
    "(100–1000 m around landslides). "
    "5-fold spatial CV (0.5° blocks): AUC 0.807 ± 0.022, accuracy 0.781 ± 0.010, "
    "hazard recall 0.623 ± 0.046 at threshold 0.50."
)
st.sidebar.write(
    "Features used (8): DEM, slope (30 m), NDVI (MODIS median), aspect (sin/cos), "
    "slope_90 (90 m smoothed slope), TPI (90 m), WorldCover built-up class."
)
st.sidebar.write("Data Snapshot Date: 24 November 2026")
st.sidebar.warning(
    "This is a STATIC susceptibility map — rainfall is not a model feature "
    "(it was tested and rejected: CHIRPS 5.5 km is constant over the ring and did not improve AUC). "
    "To update the map, re-run the Earth Engine live-grid export and re-upload the CSV. "
    "Not suitable for real-time early warning; hazard recall ~0.62 means ~38% of landslides are missed."
)
