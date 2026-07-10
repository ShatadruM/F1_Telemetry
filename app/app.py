import os
import glob
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# --- PAGE INITIALIZATION ---
st.set_page_config(page_title="F1 Digital Twin Simulation", layout="wide")

# --- DATA SECTOR: SAFE CACHED FILE LOADING ---
@st.cache_data
def load_dimension_tables():
    sessions = pd.read_csv("../f1_data_lake/data/master_dim_sessions.csv") if os.path.exists("../f1_data_lake/data/master_dim_sessions.csv") else pd.DataFrame()
    drivers = pd.read_csv("../f1_data_lake/data/master_dim_drivers.csv") if os.path.exists("../f1_data_lake/data/master_dim_drivers.csv") else pd.DataFrame()
    return sessions, drivers

@st.cache_data
def load_weather_summary():
    path = "../f1_data_lake/data/gold_races/master_env_summary.csv"
    return pd.read_csv(path).set_index("session_key") if os.path.exists(path) else None

@st.cache_data
def load_gold_race_data(session_key):
    path = f"../f1_data_lake/data/gold_races/race_sim_{session_key}.parquet"
    if os.path.exists(path):
        df = pd.read_parquet(path)
        # Ensure correct datetime mapping format
        df["sync_timestamp"] = pd.to_datetime(df["sync_timestamp"])
        return df
    return None

# --- RUN DATA INGESTION ---
df_dim_sessions, df_dim_drivers = load_dimension_tables()
df_weather_lookup = load_weather_summary()

# --- REPLACED SELECTION HUB ---
st.sidebar.header("🏁 Race Selection Hub")

if df_dim_sessions.empty:
    st.sidebar.error("❌ master_dim_sessions.csv not found in ./data/")
    st.stop()

# 1. Drilldowns: Year -> Circuit -> Session Key
available_years = sorted(df_dim_sessions["year"].unique(), reverse=True)
selected_year = st.sidebar.selectbox("Select Championship Year", available_years)

df_filtered_year = df_dim_sessions[df_dim_sessions["year"] == selected_year]
available_circuits = sorted(df_filtered_year["circuit_short_name"].unique())
selected_circuit = st.sidebar.selectbox("Select Grand Prix Circuit", available_circuits)

df_selected_session = df_filtered_year[df_filtered_year["circuit_short_name"] == selected_circuit]
session_key = int(df_selected_session["session_key"].values[0])
session_type = str(df_selected_session["session_type"].values[0]) # Fixed to use session_type

# 2. Extract Data Objects for the Chosen Live Session
df_race_telemetry = load_gold_race_data(session_key)

if df_race_telemetry is None or df_race_telemetry.empty:
    st.error(f"📂 No compiled Gold Parquet file detected for Session {session_key} ({selected_circuit}). Run compile_gold_layer.py first!")
    st.stop()

# 3. Dynamic Roster Side Panel Mapping
st.sidebar.markdown("---")
st.sidebar.subheader("🏎️ Driver Pit Wall Roster")

# Extract drivers active in the telemetry dataset
active_driver_numbers = sorted(df_race_telemetry["driver_number"].unique())

# Attempt mapping active telemetry drivers to their name records
driver_roster_map = {}
for num in active_driver_numbers:
    driver_match = df_dim_drivers[
        (df_dim_drivers["session_key"] == session_key) & 
        (df_dim_drivers["driver_number"] == num)
    ]
    if not driver_match.empty:
        # Pull code name abbreviation or full last name safely
        name_code = driver_match["name_acronym"].values[0] if "name_acronym" in driver_match.columns else f"DRV_{num}"
        full_name = driver_match["last_name"].values[0] if "last_name" in driver_match.columns else "Unknown Driver"
        team_name = driver_match["team_name"].values[0] if "team_name" in driver_match.columns else "Independent"
        
        driver_roster_map[num] = {"code": name_code, "display": f"#{num} - {name_code} ({team_name})"}
        st.sidebar.text(f"🟢 {name_code} | #{num} [{team_name}]")
    else:
        driver_roster_map[num] = {"code": f"#{num}", "display": f"Driver #{num}"}
        st.sidebar.text(f"⚪ Car #{num} (No Registry Data)")

# --- MAIN DASHBOARD INTERFACE PANELS ---
st.title(f"🏎️ {selected_year} {selected_circuit} Grand Prix")
st.subheader(f"Session Variant: {session_type} | Key ID Reference: {session_key}")

# 1. Weather Module Integration (Top Corner Metrics Layout)
if df_weather_lookup is not None and session_key in df_weather_lookup.index:
    env_data = df_weather_lookup.loc[session_key]
    w_col1, w_col2, w_col3 = st.columns(3)
    with w_col1:
        st.metric(label="Ambient Air Temperature", value=f"{env_data['avg_air_temp']} °C")
    with w_col2:
        st.metric(label="Track Surface Temperature", value=f"{env_data['avg_track_temp']} °C")
    with w_col3:
        st.metric(label="Current Precipitation Profile", value=str(env_data['weather_condition']))
st.markdown("---")

# 2. Timeline Slicing Slider Mechanics (Foundation for Animations)
unique_timestamps = sorted(df_race_telemetry["sync_timestamp"].unique())
total_frames = len(unique_timestamps)

# Interactive control timeline slider slider
st.markdown("### ⏱️ Master Simulation Clock Control")
time_index = st.slider(
    "Advance Simulation Playback Sequence (Frame by Frame)", 
    min_value=0, 
    max_value=total_frames - 1, 
    value=0
)

target_time = unique_timestamps[time_index]
st.write(f"**Current Frame Time-Stamp:** `{target_time.strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]}`")

# 3. Filter Telemetry Down to the Active Snapshot Row
df_snapshot = df_race_telemetry[df_race_telemetry["sync_timestamp"] == target_time].copy()

# Add Driver visual acronym tags to the active dataframe slice
df_snapshot["driver_label"] = df_snapshot["driver_number"].map(lambda x: driver_roster_map.get(x, {}).get("code", str(x)))

# --- 2D SPATIAL MAP RENDER CANVAS ENGINE ---
st.markdown("### 🗺️ Live Circuit Positioning Telemetry Tracker")

# Construct Circuit Trace Base Underlayment Grouping
# We aggregate points across the session to outline the complete shape of the asphalt track
df_circuit_outline = df_race_telemetry.groupby("driver_number").sample(n=min(500, len(df_race_telemetry)), random_state=42)

fig_circuit = go.Figure()

# Plot baseline track layout path underlay
fig_circuit.add_trace(go.Scatter(
    x=df_circuit_outline["x"],
    y=df_circuit_outline["y"],
    mode='markers',
    marker=dict(size=2, color='rgba(100, 100, 100, 0.15)'),
    hoverinfo='skip',
    name="Circuit Path Outline"
))

# Plot active car positions overlay
for driver_num, group in df_snapshot.groupby("driver_number"):
    label = driver_roster_map.get(driver_num, {}).get("code", f"#{driver_num}")
    
    fig_circuit.add_trace(go.Scatter(
        x=group["x"],
        y=group["y"],
        mode="markers+text",
        text=[label],
        textposition="top center",
        marker=dict(size=12, line=dict(width=2, color='white')),
        textfont=dict(size=10, color='white', weight='bold'),
        hovertemplate=f"<b>Driver:</b> {label}<br><b>Speed:</b> %{{customdata[0]}} km/h<br><b>Lap:</b> %{{customdata[1]}}<extra></extra>",
        customdata=group[["speed", "lap_number"]],
        name=label
    ))

# Standardize visual layout ratios so tracks don't distort vertically/horizontally
fig_circuit.update_layout(
    xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
    yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, scaleanchor="x", scaleratio=1),
    paper_bgcolor="rgba(15,15,25,1)",
    plot_bgcolor="rgba(15,15,25,1)",
    margin=dict(l=10, r=10, t=10, b=10),
    height=650,
    showlegend=False
)

st.plotly_chart(fig_circuit, use_container_width=True)