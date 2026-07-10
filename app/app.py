import os
import glob

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ------------------------------------------------------------------
# PATHS
# ------------------------------------------------------------------
DIM_DIR = "../f1_data_lake/data"
GOLD_DIR = "../f1_data_lake/data/gold_races"

SESSIONS_CSV = f"{DIM_DIR}/master_dim_sessions.csv"
DRIVERS_CSV = f"{DIM_DIR}/master_dim_drivers.csv"
WEATHER_CSV = f"{GOLD_DIR}/master_env_summary.csv"

# ------------------------------------------------------------------
# PAGE INITIALIZATION
# ------------------------------------------------------------------
st.set_page_config(
    page_title="F1 Digital Twin Simulation",
    page_icon="🏎️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

DRIVER_PALETTE = [
    "#E10600", "#00D2BE", "#1E41FF", "#FF8000", "#469BFF",
    "#DC0000", "#00A19C", "#2293D1", "#B6BABD", "#5E8FAA",
    "#F91536", "#37003C", "#B00514", "#F596C8", "#A6051A",
    "#0600EF", "#FFF200", "#900000", "#52E252", "#6692FF",
]

FRAME_INTERVAL_SECONDS = 0.15
SPEED_OPTIONS = [1, 2, 4, 8]

_fragment = getattr(st, "fragment", None) or getattr(st, "experimental_fragment", None)
if _fragment is None:
    def _fragment(*_args, **_kwargs):
        def _wrap(fn):
            return fn
        return _wrap


# ------------------------------------------------------------------
# GLOBAL STYLES
# ------------------------------------------------------------------
def inject_css():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Titillium+Web:wght@400;600;700;900&display=swap');

        html, body, [class*="css"]  { font-family: 'Titillium Web', sans-serif; }

        .stApp {
            background: radial-gradient(circle at top left, #1a1a2e 0%, #0d0d15 55%, #050507 100%);
        }

        footer { visibility: hidden; }
        [data-testid="stHeader"] { background: rgba(0,0,0,0); height: 2.2rem; }
        [data-testid="stToolbar"] { right: 1rem; }

        .block-container {
            padding-top: 0.6rem !important;
            padding-bottom: 0.4rem !important;
            padding-left: 1.4rem !important;
            padding-right: 1.4rem !important;
            max-width: 100% !important;
        }

        .f1-title {
            font-weight: 900;
            font-size: 1.55rem;
            letter-spacing: 0.5px;
            line-height: 1.1;
            background: linear-gradient(90deg, #ff1e2d, #ff8a00);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 0;
        }
        .f1-subtitle { color: #9aa0ad; font-size: 0.82rem; margin-top: -2px; }

        .weather-corner {
            display: flex; justify-content: flex-end; gap: 12px; align-items: center;
            background: rgba(255,255,255,0.04);
            border: 1px solid rgba(255,255,255,0.08);
            border-radius: 10px;
            padding: 6px 14px;
            height: 40px;
        }
        .weather-item { font-size: 0.8rem; color: #e8e8ee; white-space: nowrap; }

        /* HORIZONTAL ROSTER STYLES */
        .roster-container {
            display: flex; flex-wrap: wrap; gap: 10px; align-items: center; justify-content: center;
            background: rgba(255,255,255,0.02);
            padding: 12px 20px; border-radius: 12px;
            margin-top: 15px; border: 1px solid rgba(255,255,255,0.05);
        }
        .roster-chip {
            display: inline-flex; align-items: center; gap: 6px;
            padding: 6px 12px; border-radius: 20px;
            background: rgba(255,255,255,0.05);
            font-size: 0.85rem; color: #dcdce2;
            border: 1px solid rgba(255,255,255,0.1);
        }
        .roster-chip.selected {
            background: rgba(255,30,45,0.14);
            border-color: rgba(255,30,45,0.6);
            font-weight: 600;
        }
        .roster-dot {
            width: 10px; height: 10px; border-radius: 50%;
            flex-shrink: 0; border: 1px solid rgba(255,255,255,0.5);
        }

        .stButton>button {
            background: linear-gradient(135deg, #E10600, #a30400);
            color: white; border: none; border-radius: 6px; font-weight: 700;
            padding: 0.3rem 0.9rem;
        }
        .stButton>button:hover { background: linear-gradient(135deg,#ff2b1a,#c40500); color: white; }

        [data-testid="stExpander"] { border: 1px solid rgba(255,255,255,0.08); border-radius: 10px; }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ------------------------------------------------------------------
# DATA LOADING (cached)
# ------------------------------------------------------------------
@st.cache_data
def load_dimension_tables():
    sessions = pd.read_csv(SESSIONS_CSV) if os.path.exists(SESSIONS_CSV) else pd.DataFrame()
    drivers = pd.read_csv(DRIVERS_CSV) if os.path.exists(DRIVERS_CSV) else pd.DataFrame()
    return sessions, drivers


@st.cache_data
def load_weather_summary():
    if os.path.exists(WEATHER_CSV):
        return pd.read_csv(WEATHER_CSV).set_index("session_key")
    return None


@st.cache_data
def get_available_gold_sessions():
    keys = set()
    for f in glob.glob(f"{GOLD_DIR}/race_sim_*.parquet"):
        base = os.path.basename(f)
        try:
            keys.add(int(base.replace("race_sim_", "").replace(".parquet", "")))
        except ValueError:
            continue
    return keys


@st.cache_data
def load_gold_race_data(session_key):
    path = f"{GOLD_DIR}/race_sim_{session_key}.parquet"
    if os.path.exists(path):
        df = pd.read_parquet(path)
        df["sync_timestamp"] = pd.to_datetime(df["sync_timestamp"])
        return df
    return None


# ------------------------------------------------------------------
# PERFORMANCE: precompute everything ONCE per session, never inside
# the per-frame fragment. This is the single biggest fix for the lag:
# the old code re-sampled the full dataframe and re-filtered by
# timestamp equality on every 0.15s tick.
# ------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def build_track_outline(df_race_telemetry, session_key):
    """Background circuit path dots — sampled once, reused for every frame."""
    n = min(500, len(df_race_telemetry))
    sample = df_race_telemetry.groupby("driver_number").sample(n=n, random_state=42)
    return sample[["x", "y"]].reset_index(drop=True)


@st.cache_data(show_spinner=False)
def build_frame_index(df_race_telemetry, session_key):
    """timestamp -> snapshot dataframe, computed once instead of filtering per frame."""
    return {ts: g.reset_index(drop=True) for ts, g in df_race_telemetry.groupby("sync_timestamp")}


@st.cache_data(show_spinner=False)
def build_driver_index(df_race_telemetry, session_key):
    """driver_number -> full telemetry sorted by time, plus a numpy time array
    so we can binary-search the cutoff point instead of boolean-masking the
    whole frame on every tick."""
    idx = {}
    for num, g in df_race_telemetry.groupby("driver_number"):
        g = g.sort_values("sync_timestamp").reset_index(drop=True)
        idx[num] = {
            "df": g,
            "times": g["sync_timestamp"].values.astype("datetime64[ns]"),
        }
    return idx


# ------------------------------------------------------------------
# HELPERS
# ------------------------------------------------------------------
def get_driver_color(driver_number, team_colour, idx):
    if isinstance(team_colour, str) and team_colour.strip():
        c = team_colour.strip()
        return c if c.startswith("#") else f"#{c}"
    return DRIVER_PALETTE[idx % len(DRIVER_PALETTE)]


def build_color_and_roster(valid_driver_numbers, registry_df):
    color_map, roster = {}, {}
    for idx, num in enumerate(sorted(valid_driver_numbers)):
        match = registry_df[registry_df["driver_number"] == num] if not registry_df.empty else registry_df

        team_colour = None
        if not match.empty:
            for col in ("team_colour", "team_color"):
                if col in match.columns and isinstance(match[col].values[0], str):
                    team_colour = match[col].values[0]
                    break

        color = get_driver_color(num, team_colour, idx)
        color_map[num] = color

        name_code = match["name_acronym"].values[0] if not match.empty and "name_acronym" in match.columns else f"D{num}"
        team_name = match["team_name"].values[0] if not match.empty and "team_name" in match.columns else "Independent"

        roster[num] = {
            "code": str(name_code),
            "team": str(team_name),
            "display": f"#{num} {name_code} · {team_name}",
            "color": color,
        }
    return color_map, roster


def render_weather_corner(env_data):
    if env_data is None:
        st.markdown(
            '<div class="weather-corner"><span class="weather-item">No weather telemetry</span></div>',
            unsafe_allow_html=True,
        )
        return
    st.markdown(
        f'<div class="weather-corner">'
        f'<span class="weather-item">🌡️ {env_data["avg_air_temp"]}°C air</span>'
        f'<span class="weather-item">🛣️ {env_data["avg_track_temp"]}°C track</span>'
        f'<span class="weather-item">☁️ {env_data["weather_condition"]}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_driver_roster(valid_driver_numbers, driver_roster_map, selected_driver):
    """Bottom horizontal roster. Built as a single unindented HTML string —
    the previous version generated multi-line, indented HTML inside an
    f-string, and Streamlit's markdown parser treats 4+ space indented
    lines as a code block, which silently broke the chip rendering."""
    chips = []
    for num in valid_driver_numbers:
        info = driver_roster_map[num]
        cls = "roster-chip selected" if selected_driver == num else "roster-chip"
        chips.append(
            f'<div class="{cls}"><span class="roster-dot" style="background:{info["color"]};"></span>'
            f'<span>{info["display"]}</span></div>'
        )
    roster_html = '<div class="roster-container">' + "".join(chips) + "</div>"
    st.markdown(roster_html, unsafe_allow_html=True)


# ------------------------------------------------------------------
# TELEMETRY DETAIL — 3x2 grid instead of 6 stacked rows.
# Same total chart area, but each panel gets real width instead of
# being squeezed into a single narrow column, so axes/labels are
# actually readable.
# ------------------------------------------------------------------
def render_driver_detail(driver_num, driver_index, roster, target_time):
    info = roster.get(driver_num, {"display": f"Driver #{driver_num}", "color": "#E10600"})

    entry = driver_index.get(driver_num)
    top_l, top_r = st.columns([6, 1])
    with top_l:
        st.markdown(
            f"<h4 style='margin:0;'><span style='color:{info['color']};font-weight:900;'>●</span> "
            f"<b>{info['display']} Live Telemetry</b></h4>",
            unsafe_allow_html=True,
        )
    with top_r:
        if st.button("✕ Close", key="close_detail_btn"):
            st.session_state.selected_driver = None
            st.rerun()

    if entry is None:
        st.caption("No telemetry available for this driver.")
        return

    df_driver_full = entry["df"]
    times = entry["times"]
    cutoff = np.searchsorted(times, np.datetime64(target_time), side="right")
    df_driver = df_driver_full.iloc[:cutoff]

    if df_driver.empty:
        st.caption("Waiting for this driver's telemetry to begin…")
        return

    metrics = [
        ("speed", "Speed (km/h)"),
        ("rpm", "RPM"),
        ("throttle", "Throttle (%)"),
        ("brake", "Brake (%)"),
        ("drs", "DRS"),
        ("lap_distance", "Lap Distance (m)"),
    ]

    # 3 rows x 2 cols — each panel gets real width, much more readable
    positions = [(1, 1), (1, 2), (2, 1), (2, 2), (3, 1), (3, 2)]

    fig = make_subplots(
        rows=3, cols=2,
        subplot_titles=[m[1] for m in metrics],
        vertical_spacing=0.10,
        horizontal_spacing=0.07,
    )

    x_min, x_max = df_driver_full["sync_timestamp"].iloc[0], df_driver_full["sync_timestamp"].iloc[-1]

    for (col, _title), (r, c) in zip(metrics, positions):
        if col not in df_driver_full.columns:
            continue

        fig.add_trace(
            go.Scattergl(
                x=df_driver["sync_timestamp"], y=df_driver[col],
                mode="lines", line=dict(color=info["color"], width=2.5),
                showlegend=False,
            ),
            row=r, col=c,
        )
        fig.add_trace(
            go.Scattergl(
                x=[df_driver["sync_timestamp"].iloc[-1]], y=[df_driver[col].iloc[-1]],
                mode="markers", marker=dict(color="white", size=8, line=dict(color=info["color"], width=2)),
                showlegend=False,
            ),
            row=r, col=c,
        )

        y_min, y_max = df_driver_full[col].min(), df_driver_full[col].max()
        pad = (y_max - y_min) * 0.1 or 1
        fig.update_xaxes(range=[x_min, x_max], showgrid=False, tickfont=dict(size=10), row=r, col=c)
        fig.update_yaxes(range=[y_min - pad, y_max + pad], showgrid=True,
                          gridcolor="rgba(255,255,255,0.06)", tickfont=dict(size=10), row=r, col=c)

    fig.update_annotations(font_size=14)
    fig.update_layout(
        height=880,
        paper_bgcolor="rgba(15,15,25,1)",
        plot_bgcolor="rgba(20,20,30,1)",
        font=dict(color="#d8d8e0", size=12),
        margin=dict(l=20, r=20, t=40, b=20),
        uirevision="telemetry-detail",  # keeps zoom/pan stable across live updates
    )

    st.plotly_chart(fig, use_container_width=True, key=f"detail_chart_{driver_num}")

    current_lap = int(df_driver["lap_number"].iloc[-1]) if "lap_number" in df_driver.columns else "-"
    st.caption(f"Current lap: {current_lap} · updates live as the race progresses")


# ------------------------------------------------------------------
# RACE SELECTION SCREEN
# ------------------------------------------------------------------
def render_race_selector(df_dim_sessions):
    st.markdown('<div class="f1-title">🏁 F1 DIGITAL TWIN SIMULATION</div>', unsafe_allow_html=True)
    st.markdown('<div class="f1-subtitle">Pick a race session with compiled data to start the live simulation</div>', unsafe_allow_html=True)
    st.markdown("---")

    if df_dim_sessions.empty:
        st.error("❌ master_dim_sessions.csv not found or empty.")
        st.stop()

    available_keys = get_available_gold_sessions()
    df_avail = df_dim_sessions[df_dim_sessions["session_key"].isin(available_keys)]

    if df_avail.empty:
        st.error(
            "❌ No compiled Gold Parquet files were found in `gold_races/`. "
            "Run `compile_gold_layer.py` first, then reload this page."
        )
        st.stop()

    c1, c2, c3 = st.columns(3)
    with c1:
        year = st.selectbox("Championship Year", sorted(df_avail["year"].unique(), reverse=True))
    df_y = df_avail[df_avail["year"] == year]

    with c2:
        circuit = st.selectbox("Grand Prix Circuit", sorted(df_y["circuit_short_name"].unique()))
    df_c = df_y[df_y["circuit_short_name"] == circuit]

    with c3:
        session_type_sel = st.selectbox("Session", sorted(df_c["session_type"].unique()))
    df_final = df_c[df_c["session_type"] == session_type_sel]

    st.write("")
    if st.button("🏁 Load Race Simulation", type="primary"):
        st.session_state.session_key = int(df_final["session_key"].values[0])
        st.session_state.selected_year = year
        st.session_state.selected_circuit = circuit
        st.session_state.session_type = session_type_sel
        st.session_state.race_confirmed = True
        st.session_state.frame_idx = 0
        st.session_state.playing = True
        st.session_state.playback_speed = 1
        st.session_state.selected_driver = None
        st.rerun()


# ------------------------------------------------------------------
# SIMULATION FRAGMENT (40/60 Split Layout)
#
# PERFORMANCE NOTES vs. original:
# - track_outline, frame_index, driver_index are all precomputed ONCE
#   outside this fragment and passed in — no per-frame groupby/sample
#   or full-dataframe filtering anymore.
# - Scattergl instead of Scatter for GPU-accelerated redraws.
# - uirevision keeps the map's pan/zoom stable across ticks so it
#   doesn't visually "jump" or feel janky on every refresh.
# ------------------------------------------------------------------
@_fragment(run_every=FRAME_INTERVAL_SECONDS)
def render_simulation(track_outline, frame_index, driver_index, driver_color_map,
                       driver_roster_map, unique_timestamps, total_frames):

    col_track, col_graphs = st.columns([4, 6])

    with col_track:
        ctrl1, ctrl2, ctrl3 = st.columns([1, 1, 1.4])
        with ctrl1:
            if st.button("⏸ Pause" if st.session_state.playing else "▶ Play", use_container_width=True):
                st.session_state.playing = not st.session_state.playing
        with ctrl2:
            if st.button("⏮ Restart", use_container_width=True):
                st.session_state.frame_idx = 0
        with ctrl3:
            st.session_state.playback_speed = st.select_slider(
                "Speed", options=SPEED_OPTIONS, value=st.session_state.playback_speed,
                format_func=lambda x: f"{x}x", label_visibility="collapsed",
            )

        if st.session_state.playing:
            st.session_state.frame_idx = (st.session_state.frame_idx + st.session_state.playback_speed) % total_frames

        frame_idx = st.session_state.frame_idx
        target_time = pd.Timestamp(unique_timestamps[frame_idx])

        st.progress(
            (frame_idx + 1) / total_frames,
            text=f"Frame {frame_idx + 1}/{total_frames} · {target_time.strftime('%H:%M:%S.%f')[:-3]}",
        )

        # O(1) snapshot lookup instead of filtering the full dataframe every tick
        df_snapshot = frame_index.get(unique_timestamps[frame_idx])
        if df_snapshot is None:
            df_snapshot = pd.DataFrame(columns=["driver_number", "x", "y", "speed", "lap_number"])

        fig_circuit = go.Figure()

        fig_circuit.add_trace(go.Scattergl(
            x=track_outline["x"], y=track_outline["y"],
            mode="markers", marker=dict(size=2, color="rgba(120,120,140,0.15)"),
            hoverinfo="skip", name="Circuit Path Outline",
        ))

        for driver_num, group in df_snapshot.groupby("driver_number"):
            label = driver_roster_map.get(driver_num, {}).get("code", f"#{driver_num}")
            color = driver_color_map.get(driver_num, "#E10600")
            customdata = np.column_stack([
                group["speed"].values, group["lap_number"].values,
                np.full(len(group), driver_num),
            ]).tolist()
            fig_circuit.add_trace(go.Scattergl(
                x=group["x"], y=group["y"],
                mode="markers+text", text=[label], textposition="top center",
                marker=dict(size=14, color=color, line=dict(width=2, color="white")),
                textfont=dict(size=11, color="white", weight="bold"),
                hovertemplate=f"<b>{label}</b><br>Speed: %{{customdata[0]}} km/h<br>Lap: %{{customdata[1]}}<extra></extra>",
                customdata=customdata,
                name=label,
            ))

        fig_circuit.update_layout(
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, scaleanchor="x", scaleratio=1),
            paper_bgcolor="rgba(15,15,25,1)",
            plot_bgcolor="rgba(15,15,25,1)",
            margin=dict(l=5, r=5, t=5, b=5),
            height=540,
            showlegend=False,
            uirevision="track-map",  # prevents zoom/pan reset -> feels smoother
            transition={"duration": 0},
        )

        try:
            click_event = st.plotly_chart(
                fig_circuit, use_container_width=True, key="circuit_map",
                on_select="rerun", selection_mode="points",
            )
        except TypeError:
            click_event = None
            st.plotly_chart(fig_circuit, use_container_width=True, key="circuit_map_fallback")
            st.caption("⚠️ Upgrade Streamlit to ≥1.35 to enable click-to-inspect on the track map.")

        if click_event:
            points = click_event.get("selection", {}).get("points", [])
            if points:
                cd = points[0].get("customdata")
                if cd is not None:
                    if isinstance(cd, dict):
                        raw_driver = cd.get(2, cd.get("2", -1))
                    else:
                        raw_driver = cd[-1]

                    clicked_driver = int(raw_driver)

                    if clicked_driver != -1 and clicked_driver != st.session_state.selected_driver:
                        st.session_state.selected_driver = clicked_driver
                        st.session_state.playing = False
                        st.rerun()

    with col_graphs:
        if st.session_state.selected_driver is not None:
            render_driver_detail(st.session_state.selected_driver, driver_index, driver_roster_map, target_time)
        else:
            st.info("🖱️ Click any car on the track to see its live telemetry breakdown.")


# ------------------------------------------------------------------
# MAIN
# ------------------------------------------------------------------
inject_css()

df_dim_sessions, df_dim_drivers = load_dimension_tables()

st.session_state.setdefault("race_confirmed", False)

if not st.session_state.race_confirmed:
    render_race_selector(df_dim_sessions)
    st.stop()

session_key = st.session_state.session_key
selected_year = st.session_state.selected_year
selected_circuit = st.session_state.selected_circuit
session_type = st.session_state.session_type

st.session_state.setdefault("frame_idx", 0)
st.session_state.setdefault("playing", True)
st.session_state.setdefault("playback_speed", 1)
st.session_state.setdefault("selected_driver", None)

df_weather_lookup = load_weather_summary()
df_race_telemetry = load_gold_race_data(session_key)

if df_race_telemetry is None or df_race_telemetry.empty:
    st.error(f"📂 No compiled Gold Parquet file detected for Session {session_key} ({selected_circuit}).")
    st.stop()

registry_df = df_dim_drivers[df_dim_drivers["session_key"] == session_key] if not df_dim_drivers.empty else pd.DataFrame()
telemetry_driver_numbers = set(df_race_telemetry["driver_number"].unique())

if not registry_df.empty:
    registry_driver_numbers = set(registry_df["driver_number"].unique())
    valid_driver_numbers = sorted(telemetry_driver_numbers & registry_driver_numbers)
    if not valid_driver_numbers:
        valid_driver_numbers = sorted(telemetry_driver_numbers)
else:
    valid_driver_numbers = sorted(telemetry_driver_numbers)

df_race_telemetry = df_race_telemetry[df_race_telemetry["driver_number"].isin(valid_driver_numbers)].copy()

driver_color_map, driver_roster_map = build_color_and_roster(valid_driver_numbers, registry_df)

# ---- Precompute everything the fragment needs, ONCE per session ----
track_outline = build_track_outline(df_race_telemetry, session_key)
frame_index = build_frame_index(df_race_telemetry, session_key)
driver_index = build_driver_index(df_race_telemetry, session_key)
unique_timestamps = sorted(frame_index.keys())
total_frames = len(unique_timestamps)

# ---- Sidebar ----
st.sidebar.markdown("### 🏁 Race")
st.sidebar.caption(f"{selected_year} · {selected_circuit} · {session_type}")
if st.sidebar.button("🔄 Change Race"):
    st.session_state.race_confirmed = False
    st.session_state.selected_driver = None
    st.rerun()

# ---- Header ----
head_l, head_r = st.columns([2.4, 1])
with head_l:
    st.markdown(f'<div class="f1-title">🏎️ {selected_year} {selected_circuit} GP</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="f1-subtitle">{session_type} · Session #{session_key} · {len(valid_driver_numbers)} cars on track</div>', unsafe_allow_html=True)
with head_r:
    env_data = None
    if df_weather_lookup is not None and session_key in df_weather_lookup.index:
        env_data = df_weather_lookup.loc[session_key]
    render_weather_corner(env_data)

st.markdown("---")

# ---- The Animated View (Map + Controls Left, Detail Panel Right) ----
render_simulation(track_outline, frame_index, driver_index, driver_color_map,
                   driver_roster_map, unique_timestamps, total_frames)

# ---- Bottom Horizontal Driver Roster ----
render_driver_roster(valid_driver_numbers, driver_roster_map, st.session_state.selected_driver)