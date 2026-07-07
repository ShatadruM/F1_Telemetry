import os
import time
import requests
import pandas as pd
from requests.adapters import HTTPAdapter
from requests.packages.urllib3.util.retry import Retry

# --- CONFIGURATION ---
BASE_URL = "https://api.openf1.org/v1"
PILOT_SESSION_KEY = 7953  # Sakhir (Bahrain) 2023 Race
DATA_DIR = "./data"

# Setup robust HTTP session with retries and exponential backoff
session = requests.Session()
retries = Retry(
    total=5,
    backoff_factor=1,  # Waits 1s, 2s, 4s, 8s, 16s
    status_forcelist=[429, 500, 502, 503, 504]
)
session.mount("https://", HTTPAdapter(max_retries=retries))


def polite_get(endpoint, params=None):
    """Makes a rate-limited, crash-resistant GET request."""
    url = f"{BASE_URL}/{endpoint}"
    try:
        response = session.get(url, params=params, timeout=30)
        response.raise_for_status()
        
        # Mandatory delay to respect the 3 requests/sec rate limit
        time.sleep(0.4) 
        
        # OpenF1 returns an empty list if no data exists
        return response.json() if response.text else []
    except Exception as e:
        print(f"⚠️ Error fetching {url} with params {params}: {e}")
        return []


def ensure_directories():
    """Creates the target folders for our star schema."""
    subdirs = [
        "dim_sessions", 
        "dim_drivers", 
        "fact_lap_times", 
        "fact_telemetry", 
        "fact_environment"
    ]
    for subdir in subdirs:
        os.makedirs(os.path.join(DATA_DIR, subdir), exist_ok=True)


def ingest_pilot():
    ensure_directories()
    print(f"🏎️ Starting F1 Data Lake Pilot Ingestion for Session: {PILOT_SESSION_KEY}\n" + "-"*60)

    # ==========================================
    # STEP 1: DIM_SESSIONS
    # ==========================================
    session_file = os.path.join(DATA_DIR, "dim_sessions", f"session_{PILOT_SESSION_KEY}.csv")
    if not os.path.exists(session_file):
        print("📥 Fetching Session Metadata...")
        session_data = polite_get("sessions", params={"session_key": PILOT_SESSION_KEY})
        if session_data:
            df_sess = pd.DataFrame(session_data)
            # Filter for columns matching our schema
            cols = ["session_key", "meeting_key", "year", "circuit_short_name", "country_name", "session_type"]
            df_sess = df_sess[[c for c in cols if c in df_sess.columns]]
            df_sess.to_csv(session_file, index=False)
            print(f"✅ Saved: {session_file}")
    else:
        print("⏭️ Session Metadata already exists. Skipping.")

    # ==========================================
    # STEP 2: DIM_DRIVERS
    # ==========================================
    drivers_file = os.path.join(DATA_DIR, "dim_drivers", f"drivers_{PILOT_SESSION_KEY}.csv")
    active_drivers = []
    
    if not os.path.exists(drivers_file):
        print("📥 Fetching Driver Lineup...")
        drivers_data = polite_get("drivers", params={"session_key": PILOT_SESSION_KEY})
        if drivers_data:
            df_drivers = pd.DataFrame(drivers_data)
            cols = ["session_key", "driver_number", "full_name", "team_name", "team_colour", "name_acronym"]
            df_drivers = df_drivers[[c for c in cols if c in df_drivers.columns]]
            df_drivers.to_csv(drivers_file, index=False)
            active_drivers = df_drivers["driver_number"].tolist()
            print(f"✅ Saved: {drivers_file} ({len(active_drivers)} drivers mapped)")
    else:
        print("⏭️ Driver Lineup already exists. Reading local active driver list.")
        df_drivers = pd.read_csv(drivers_file)
        active_drivers = df_drivers["driver_number"].tolist()

    # ==========================================
    # STEP 3: FACT_ENVIRONMENT (Weather & Status)
    # ==========================================
    env_file = os.path.join(DATA_DIR, "fact_environment", f"weather_{PILOT_SESSION_KEY}.csv")
    if not os.path.exists(env_file):
        print("📥 Fetching Weather & Track Environment data...")
        weather_data = polite_get("weather", params={"session_key": PILOT_SESSION_KEY})
        if weather_data:
            df_weather = pd.DataFrame(weather_data)
            cols = ["session_key", "date", "track_temperature", "air_temperature", "rainfall"]
            df_weather = df_weather[[c for c in cols if c in df_weather.columns]]
            df_weather.rename(columns={"date": "timestamp"}, inplace=True)
            df_weather.to_csv(env_file, index=False)
            print(f"✅ Saved: {env_file}")
    else:
        print("⏭️ Environment data already exists. Skipping.")

    # ==========================================
    # STEP 4: FACT_LAP_TIMES
    # ==========================================
    laps_file = os.path.join(DATA_DIR, "fact_lap_times", f"laps_{PILOT_SESSION_KEY}.csv")
    if not os.path.exists(laps_file):
        print("📥 Fetching Lap Times...")
        laps_data = polite_get("laps", params={"session_key": PILOT_SESSION_KEY})
        if laps_data:
            df_laps = pd.DataFrame(laps_data)
            cols = ["session_key", "driver_number", "lap_number", "lap_duration", 
                    "duration_sector_1", "duration_sector_2", "duration_sector_3", "i_pit_out", "date_start"]
            df_laps = df_laps[[c for c in cols if c in df_laps.columns]]
            df_laps.to_csv(laps_file, index=False)
            print(f"✅ Saved: {laps_file}")
    else:
        print("⏭️ Lap Times already exists. Skipping.")

    # ==========================================
    # STEP 5: FACT_TELEMETRY (The High-Velocity Loop)
    # ==========================================
    print(f"⚡ Processing High-Frequency Telemetry loop for {len(active_drivers)} drivers...")
    
    for driver in active_drivers:
        telemetry_file = os.path.join(DATA_DIR, "fact_telemetry", f"tel_{PILOT_SESSION_KEY}_drv_{driver}.csv")
        
        # Idempotency checkpoint check
        if os.path.exists(telemetry_file):
            print(f"  ⏭️ Telemetry for Driver {driver} already exists. Skipping.")
            continue
            
        print(f"  📥 Fetching Telemetry for Driver {driver}...")
        tel_data = polite_get("car_data", params={"session_key": PILOT_SESSION_KEY, "driver_number": driver})
        
        if tel_data:
            df_tel = pd.DataFrame(tel_data)
            cols = ["session_key", "driver_number", "date", "speed", "rpm", "gear", "throttle", "brake", "drs"]
            df_tel = df_tel[[c for c in cols if c in df_tel.columns]]
            df_tel.rename(columns={"date": "timestamp"}, inplace=True)
            
            df_tel.to_csv(telemetry_file, index=False)
            print(f"  ✅ Saved: {telemetry_file} ({len(df_tel)} samples extracted)")
        else:
            print(f"  ⚠️ No telemetry data returned for Driver {driver}")

    print("\n🏁 Pilot Ingestion Complete! Check your 'data/' directory.")


if __name__ == "__main__":
    # Make sure pandas is installed (`pip install pandas requests`)
    start_time = time.time()
    ingest_pilot()
    print(f"⏱️ Total Execution Time: {round(time.time() - start_time, 2)} seconds")