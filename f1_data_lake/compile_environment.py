import os
import glob
import pandas as pd

# --- CONFIGURATION ---
ENV_DIR = "./data/fact_environment"
GOLD_DIR = "./data/gold_races"

# Ensure Gold directory exists
os.makedirs(GOLD_DIR, exist_ok=True)

def compile_environment_metadata():
    print("🌤️  Initializing Environment Synthesis Engine...")
    
    env_files = glob.glob(os.path.join(ENV_DIR, "*.csv"))
    if not env_files:
        print(f"❌ Error: No environmental files discovered inside '{ENV_DIR}'")
        return

    summary_records = []

    for filepath in env_files:
        filename = os.path.basename(filepath)
        try:
            df = pd.read_csv(filepath)
            if df.empty:
                continue
                
            # Group by session_key in case files house multiple sessions
            for session_key, group in df.groupby("session_key"):
                
                # 1. Compute macro temperature averages
                avg_track = round(group["track_temperature"].mean(), 1)
                avg_air = round(group["air_temperature"].mean(), 1)
                
                # 2. Extract precise rainfall ratios
                total_data_points = len(group)
                rain_active_points = (group["rainfall"] == 1).sum()
                rain_percentage = (rain_active_points / total_data_points) * 100
                
                # 3. Apply your logical conditional bounds
                if rain_percentage > 75:
                    weather_state = "Heavy Rain 🌧️"
                elif 25 <= rain_percentage <= 75:
                    weather_state = "Light Rain 🌦️"
                else:
                    weather_state = "Clear / Dry ☀️"
                    
                summary_records.append({
                    "session_key": int(session_key),
                    "avg_track_temp": avg_track,
                    "avg_air_temp": avg_air,
                    "weather_condition": weather_state
                })
        except Exception as e:
            print(f"❌ Failed processing environmental matrix {filename}: {e}")

    if summary_records:
        # Convert to DataFrame and drop duplicates if overlapping entries exist
        df_master_env = pd.DataFrame(summary_records).drop_duplicates(subset=["session_key"])
        
        output_filepath = os.path.join(GOLD_DIR, "master_env_summary.csv")
        df_master_env.to_csv(output_filepath, index=False)
        
        print("-" * 65)
        print(f"✅ SUCCESS: Saved lookup index for {len(df_master_env)} sessions -> {output_filepath}")
    else:
        print("⚠️ Processing complete: Zero metadata structures assembled.")

if __name__ == "__main__":
    compile_environment_metadata()