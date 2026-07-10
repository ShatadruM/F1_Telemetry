# 🏎️ F1 Digital Twin Simulation
<img width="1816" height="866" alt="ChatGPT Image Jul 11, 2026, 12_52_30 AM" src="https://github.com/user-attachments/assets/2b4d2dec-1a9a-4758-ada6-1ddd38b43efb" />



An interactive, live-playback dashboard that reconstructs Formula 1 race sessions using synchronized telemetry, spatial mapping, and environmental data. Built with Python, Streamlit, and Plotly, this project processes millions of raw data points into a seamless "Digital Twin" experience.

---

## 📑 Table of Contents
1. [Project Overview](#-project-overview)
2. [Data Architecture (Medallion Pattern)](#-data-architecture-medallion-pattern)
3. [Data Cleaning & Processing](#-data-cleaning--processing)
4. [Feature Selection](#-feature-selection)
5. [Dashboard Application](#-dashboard-application)
6. [Installation & Usage](#-installation--usage)
7. [Future Optimizations](#-future-optimizations)

---

## 🏁 Project Overview

The goal of this project is to create an interactive digital replica of historic F1 races. By synchronizing high-frequency car telemetry (speed, RPM, braking) with geospatial track coordinates (X/Y) and weather data, the dashboard allows users to replay a race frame-by-frame and click on individual drivers to analyze their real-time performance metrics.

---

## 🏗️ Data Architecture (Medallion Pattern)

The data pipeline is structured using a Medallion Architecture (Bronze > Silver > Gold) to ensure data quality and fast dashboard rendering.

*   **Bronze / Raw Data:** Raw API extractions of session info, driver metadata, and unsynchronized telemetry.
*   **Silver / Dimensional (DIM):** Cleaned lookup tables defining the entities.
    *   `master_dim_sessions.csv`: Maps circuits, years, and session types.
    *   `master_dim_drivers.csv`: Driver registry, car numbers, team colors, and acronyms.
*   **Gold / Compiled:** Heavily optimized, query-ready datasets.
    *   `master_env_summary.csv`: Aggregated track and air temperatures per session.
    *   `race_sim_{session_key}.parquet`: The final, synchronized telemetry files combining positional data and car metrics, saved in Parquet format for rapid I/O.

---

## 🧹 Data Cleaning & Processing

F1 telemetry is inherently noisy and collected at varying frequencies. Preparing it for a frame-by-frame simulation required rigorous processing:

1.  **Timestamp Synchronization:** Telemetry (car sensors) and Positional data (GPS) are recorded at different intervals. We used forward-filling and interpolation to align all data points to a universal `sync_timestamp`.
2.  **Handling Missing Data:** Dropped rows where critical positional data was permanently missing. For temporary sensor dropouts (e.g., passing through a tunnel), missing values were linearly interpolated.
3.  **Track Outline Generation:** Extracted a 500-point random sample of spatial coordinates (`x`, `y`) from the telemetry to draw a lightweight static track map, avoiding the need for external mapping APIs.
4.  **Data Type Optimization:** Downcast 64-bit floats to 32-bit where precision allowed, and converted timestamps to native DateTime objects to shrink the final Parquet file size and speed up Pandas operations.

---

## 🎯 Feature Selection

To balance detailed analysis with application performance, we isolated the most critical features for the simulation:

### Geospatial & State Features
*   **`x`, `y`**: Essential for mapping the cars on the 2D track plane.
*   **`sync_timestamp`**: The primary key for the animation loop.
*   **`lap_number` & `lap_distance`**: Contextual markers to track race progress.

### Live Telemetry Features (The 6-Graph Grid)
*   **`speed` (km/h)**: The ultimate indicator of performance.
*   **`rpm`**: Engine output and gear-shifting behavior.
*   **`throttle` (%)**: Driver aggression and acceleration profiles out of corners.
*   **`brake` (%)**: Deceleration points and trail-braking analysis.
*   **`drs`**: Binary indicator of Drag Reduction System deployment on straights.

---

## 🖥️ Dashboard Application

The Streamlit dashboard is designed for high-density information display using a **40/60 split layout**:

*   **Simulation Control (Left - 40%):** 
    *   Playback controls (Play, Pause, Restart, Speed Multiplier).
    *   Interactive Plotly track map. Cars move frame-by-frame.
    *   **Click-to-Inspect:** Click any driver marker on the track map to isolate their data.
*   **Telemetry Hub (Right - 60%):** 
    *   A vertically stacked 6x1 Plotly grid displaying the selected driver's live telemetry window. 
    *   Dynamically updates to trace lines as the time slider moves forward.
*   **Roster (Bottom):** 
    *   A horizontal chip-based roster of all active drivers, styled dynamically with actual F1 team hex colors.

---

## 🚀 Installation & Usage

### Prerequisites
*   Python 3.9+
*   Required libraries: `streamlit`, `pandas`, `plotly`, `numpy`, `fastparquet` or `pyarrow`.

