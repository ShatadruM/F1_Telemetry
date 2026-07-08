import os
import time
import requests
import pandas as pd
from requests.adapters import HTTPAdapter
from requests.packages.urllib3.util.retry import Retry

# --- CONFIGURATION ---
BASE_URL = "https://api.openf1.org/v1"
TARGET_YEAR = 2026  # You can change this to 2024, 2025, etc.
DATA_DIR = "./data"

# Setup robust HTTP session with retries and exponential backoff
session = requests.Session()
retries = Retry(
    total=5,
    backoff_factor=1.5,  # Waits 1.5s, 3s, 6s, 12s, 24s between failures
    status_forcelist=[429, 500, 502, 503, 504]
)
session.mount("https://", HTTPAdapter(max_retries=retries))


def polite_get(endpoint, params=None):
    """Makes a rate-limited, crash-resistant GET request."""
    url = f"{BASE_URL}/{endpoint}"
    try:
        response = session.get(url, params=params, timeout=45)
        response.raise_for_status()
        
        # Mandatory 400ms delay to respect the 3 requests/sec rate limit
        time.sleep(0.4) 
        
        return response.json() if response.text else []
    except Exception as e:
        print(f"⚠️ Error fetching {url} with params {params}: {e}")
        return []


def ensure_directories():
    """Creates the target folders for our star schema if they don't exist."""
    subdirs = [
        "dim_sessions", 
        "dim_drivers", 
        "fact_lap_times", 
        "fact_telemetry", 
        "fact_environment"
    ]
    for subdir in subdirs:
        os.makedirs(os.path.join(DATA_DIR, subdir), exist_ok=True)


def get_all_races_for_year(year):
    """Fetches all valid, non-cancelled Race sessions for the target year."""
    print(f"🔍 Discovering all Grand Prix Race sessions for {year}...")
    sessions_data = polite_get("sessions", params={"year": year, "session_type": "Race"})
    
    if not sessions_data:
        print("❌ No sessions found or API error occurred.")
        return []
        
    df_all_sess = pd.DataFrame(sessions_data)
    
    # Filter out cancelled sessions if the column exists
    if "is_cancelled" in df_all_sess.columns:
        df_all_sess = df_all_sess[df_all_sess["is_cancelled"] == False]
        
    race_sessions = df_all_sess.to_dict(orient="records")
    print(f"🏁 Found {len(race_sessions)} active Race sessions to ingest.\n")
    return race_sessions


def ingest_all_data():
    ensure_directories()
    race_sessions = get_all_races_for_year(TARGET_YEAR)
    
    if not race_sessions:
        return

    for idx, race in enumerate(race_sessions, 1):
        session_key = race["session_key"]
        location = race.get("circuit_short_name", race.get("location", "Unknown"))
        
        print("\n" + "="*70)
        print(f"📦 [{idx}/{len(race_sessions)}] PROCESSING: {TARGET_YEAR} {location} GP (Session: {session_key})")
        print("="*70)

        # ==========================================
        # STEP 1: DIM_SESSIONS
        # ==========================================
        session_file = os.path.join(DATA_DIR, "dim_sessions", f"session_{session_key}.csv")
        if not os.path.exists(session_file):
            df_sess = pd.DataFrame([race])
            cols = ["session_key", "meeting_key", "year", "circuit_short_name", "country_name", "session_type"]
            df_sess = df_sess[[c for c in cols if c in df_sess.columns]]
            df_sess.to_csv(session_file, index=False)
            print(f"✅ Saved Session Metadata -> {session_file}")
        else:
            print("⏭️ Session Metadata already exists. Skipping.")

        # ==========================================
        # STEP 2: DIM_DRIVERS
        # ==========================================
        drivers_file = os.path.join(DATA_DIR, "dim_drivers", f"drivers_{session_key}.csv")
        active_drivers = []
        
        if not os.path.exists(drivers_file):
            print("📥 Fetching Driver Lineup...")
            drivers_data = polite_get("drivers", params={"session_key": session_key})
            if drivers_data:
                df_drivers = pd.DataFrame(drivers_data)
                cols = ["session_key", "driver_number", "full_name", "team_name", "team_colour", "name_acronym"]
                df_drivers = df_drivers[[c for c in cols if c in df_drivers.columns]]
                df_drivers.to_csv(drivers_file, index=False)
                active_drivers = df_drivers["driver_number"].tolist()
                print(f"✅ Saved Driver Lineup ({len(active_drivers)} drivers mapped)")
        else:
            print("⏭️ Driver Lineup already exists. Loading local driver numbers.")
            df_drivers = pd.read_csv(drivers_file)
            active_drivers = df_drivers["driver_number"].tolist()

        if not active_drivers:
            print(f"⚠️ No active drivers found for session {session_key}. Moving to next race.")
            continue

        # ==========================================
        # STEP 3: FACT_ENVIRONMENT (Weather)
        # ==========================================
        env_file = os.path.join(DATA_DIR, "fact_environment", f"weather_{session_key}.csv")
        if not os.path.exists(env_file):
            print("📥 Fetching Weather metrics...")
            weather_data = polite_get("weather", params={"session_key": session_key})
            if weather_data:
                df_weather = pd.DataFrame(weather_data)
                cols = ["session_key", "date", "track_temperature", "air_temperature", "rainfall"]
                df_weather = df_weather[[c for c in cols if c in df_weather.columns]]
                df_weather.rename(columns={"date": "timestamp"}, inplace=True)
                df_weather.to_csv(env_file, index=False)
                print(f"✅ Saved Weather Profile -> {env_file}")
        else:
            print("⏭️ Environment data already exists. Skipping.")

        # ==========================================
        # STEP 4: FACT_LAP_TIMES
        # ==========================================
        laps_file = os.path.join(DATA_DIR, "fact_lap_times", f"laps_{session_key}.csv")
        if not os.path.exists(laps_file):
            print("📥 Fetching Lap Logs...")
            laps_data = polite_get("laps", params={"session_key": session_key})
            if laps_data:
                df_laps = pd.DataFrame(laps_data)
                cols = ["session_key", "driver_number", "lap_number", "lap_duration", 
                        "duration_sector_1", "duration_sector_2", "duration_sector_3", "i_pit_out", "date_start"]
                df_laps = df_laps[[c for c in cols if c in df_laps.columns]]
                df_laps.to_csv(laps_file, index=False)
                print(f"✅ Saved Lap Timings -> {laps_file}")
        else:
            print("⏭️ Lap Times already exists. Skipping.")

        # ==========================================
        # STEP 5: FACT_TELEMETRY (High-Frequency Loop)
        # ==========================================
        print(f"⚡ Crawling high-velocity telemetry streams for {len(active_drivers)} cars...")
        for driver in active_drivers:
            telemetry_file = os.path.join(DATA_DIR, "fact_telemetry", f"tel_{session_key}_drv_{driver}.csv")
            
            # Idempotency checkpoint check
            if os.path.exists(telemetry_file):
                print(f"  ⏭️ Car {driver} telemetry already archived. Skipping.")
                continue
                
            print(f"  📥 Pulling Telemetry -> Car {driver}...")
            tel_data = polite_get("car_data", params={"session_key": session_key, "driver_number": driver})
            
            if tel_data:
                df_tel = pd.DataFrame(tel_data)
                cols = ["session_key", "driver_number", "date", "speed", "rpm", "gear", "throttle", "brake", "drs"]
                df_tel = df_tel[[c for c in cols if c in df_tel.columns]]
                df_tel.rename(columns={"date": "timestamp"}, inplace=True)
                
                df_tel.to_csv(telemetry_file, index=False)
                print(f"  ✅ Archived Car {driver} ({len(df_tel)} packets saved)")
            else:
                print(f"  ⚠️ Empty telemetry payload returned for Car {driver}")


if __name__ == "__main__":
    start_time = time.time()
    try:
        ingest_all_data()
        print(f"\n🏆 MASS INGESTION COMPLETION SUCCESSFUL!")
    except KeyboardInterrupt:
        print("\n🛑 Ingestion paused by user. Progress saved up to the last completed file.")
    
    elapsed = time.time() - start_time
    print(f"⏱️ Ingestion Run Duration: {round(elapsed / 60, 2)} minutes")