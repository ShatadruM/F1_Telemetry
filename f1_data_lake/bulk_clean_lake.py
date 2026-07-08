import os
import glob
import pandas as pd
import time

# --- CONFIGURATION ---
DATA_DIR = "./data"
RAW_TEL_DIR = os.path.join(DATA_DIR, "fact_telemetry")
RAW_LAPS_DIR = os.path.join(DATA_DIR, "fact_lap_times")
SILVER_DIR = os.path.join(DATA_DIR, "silver_clean")

def bulk_clean_telemetry():
    os.makedirs(SILVER_DIR, exist_ok=True)
    
    raw_files = glob.glob(os.path.join(RAW_TEL_DIR, "tel_*_drv_*.csv"))
    total_files = len(raw_files)
    
    print(f"🚀 Found {total_files} raw telemetry files to clean and align.")
    print("⏳ Processing with enhanced date-safety filters...\n" + "-"*60)
    
    start_time = time.time()
    success_count = 0
    
    for idx, filepath in enumerate(raw_files, 1):
        filename = os.path.basename(filepath)
        
        parts = filename.replace(".csv", "").split("_")
        session_key = int(parts[1])
        driver_number = int(parts[3])
        
        output_path = os.path.join(SILVER_DIR, f"clean_{filename}")
        
        if os.path.exists(output_path):
            success_count += 1
            continue
            
        laps_file = os.path.join(RAW_LAPS_DIR, f"laps_{session_key}.csv")
        if not os.path.exists(laps_file):
            continue
            
        try:
            # 1. Load Data
            df_tel = pd.read_csv(filepath)
            df_laps = pd.read_csv(laps_file)
            df_laps = df_laps[df_laps["driver_number"] == driver_number]
            
            if df_tel.empty or df_laps.empty:
                continue
                
            # 2. Convert to Datetime and Handle Nulls/Timezones
            df_tel["timestamp"] = pd.to_datetime(df_tel["timestamp"], format="ISO8601")
            df_laps["date_start"] = pd.to_datetime(df_laps["date_start"], format="ISO8601")
            
            # Critical Safety Check: Drop any rows missing time keys entirely
            df_tel = df_tel.dropna(subset=["timestamp"])
            df_laps = df_laps.dropna(subset=["date_start"])
            
            if df_tel.empty or df_laps.empty:
                continue

            # Force both timelines to be timezone-naive to avoid compatibility crashes
            if df_tel["timestamp"].dt.tz is not None:
                df_tel["timestamp"] = df_tel["timestamp"].dt.tz_localize(None)
            if df_laps["date_start"].dt.tz is not None:
                df_laps["date_start"] = df_laps["date_start"].dt.tz_localize(None)
            
            # Sort chronologically for merge_asof
            df_tel = df_tel.sort_values("timestamp")
            df_laps = df_laps.sort_values("date_start")
            
            # 3. As-Of Time Series Join
            cleaned_df = pd.merge_asof(
                df_tel,
                df_laps[["date_start", "lap_number"]],
                left_on="timestamp",
                right_on="date_start",
                direction="backward"
            )
            
            cleaned_df = cleaned_df.dropna(subset=["lap_number"])
            cleaned_df["lap_number"] = cleaned_df["lap_number"].astype(int)
            
           # 4. Handle Signal Interpolation (Crash-proof version)
            existing_continuous = [col for col in ["speed", "rpm", "throttle"] if col in cleaned_df.columns]
            if existing_continuous:
                cleaned_df[existing_continuous] = cleaned_df[existing_continuous].interpolate(method="linear")

            existing_discrete = [col for col in ["gear", "drs", "brake"] if col in cleaned_df.columns]
            if existing_discrete:
                cleaned_df[existing_discrete] = cleaned_df[existing_discrete].ffill().bfill()
            # 5. Distance Axis Math
            cleaned_df["dt"] = cleaned_df["timestamp"].diff().dt.total_seconds().fillna(0)
            cleaned_df["lap_distance"] = (cleaned_df["speed"] / 3.6) * cleaned_df["dt"]
            cleaned_df["lap_distance"] = cleaned_df.groupby("lap_number")["lap_distance"].cumsum()
            
            # 6. Export clean dataset
            cleaned_df = cleaned_df.drop(columns=["date_start", "dt"])
            cleaned_df.to_csv(output_path, index=False)
            
            success_count += 1
            if idx % 50 == 0 or idx == total_files:
                print(f"📦 Progress: [{idx}/{total_files}] files organized.")
                
        except Exception as e:
            print(f"❌ Failed to process {filename}: {str(e)}")
            
    elapsed = time.time() - start_time
    print("-"*60 + f"\n🎉 Done! Successfully cleaned {success_count}/{total_files} streams.")
    print(f"⏱️ Total processing time: {round(elapsed / 60, 2)} minutes")

if __name__ == "__main__":
    bulk_clean_telemetry()