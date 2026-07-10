import os
import glob
import pandas as pd
import time

# --- CONFIGURATION ---
SILVER_DIR = "./data/silver_clean"
GOLD_DIR = "./data/gold_races"

# Ensure the output directory exists
os.makedirs(GOLD_DIR, exist_ok=True)

def compile_gold_parquet_files():
    print("🚀 Initializing Gold Layer Compilation Engine...")
    start_time = time.time()
    
    # 1. Scan and parse all clean telemetry files
    silver_files = glob.glob(os.path.join(SILVER_DIR, "clean_tel_*.csv"))
    if not silver_files:
        print("❌ No Silver telemetry files found! Ensure add_locations.py has run successfully.")
        return
        
    # Group file paths by session_key
    session_groups = {}
    for filepath in silver_files:
        filename = os.path.basename(filepath)
        parts = filename.replace(".csv", "").split("_")
        session_key = int(parts[2])
        
        if session_key not in session_groups:
            session_groups[session_key] = []
        session_groups[session_key].append(filepath)
        
    print(f"📦 Identified {len(session_groups)} unique Grand Prix sessions to process.\n" + "-"*75)

    # 2. Process each session separately
    for session_idx, (session_key, file_paths) in enumerate(session_groups.items(), 1):
        print(f"🏎️  [{session_idx}/{len(session_groups)}] Compiling Race Session: {session_key}")
        print(f"       Stitching data for {len(file_paths)} drivers...")
        
        race_dfs = []
        
        for filepath in file_paths:
            try:
                df = pd.read_csv(filepath)
                
                # Verify file contains our upgraded coordinates before compiling
                if "x" not in df.columns or "y" not in df.columns:
                    continue
                    
                # Convert timestamp column to datetime
                df["timestamp"] = pd.to_datetime(df["timestamp"], format="ISO8601")
                
                # --- MASTER TIMELINE SYNCHRONIZATION ---
                # Round to nearest 500ms to snap all 20 cars to an identical time grid
                df["sync_timestamp"] = df["timestamp"].dt.round("500ms")
                
                # Deduplicate to guarantee exactly 1 state per car per 500ms window
                df = df.drop_duplicates(subset=["sync_timestamp"])
                
                # Drop old fluctuating timestamp to keep dataset lightweight
                df = df.drop(columns=["timestamp"])
                
                race_dfs.append(df)
            except Exception as e:
                print(f"       ❌ Error parsing driver file {os.path.basename(filepath)}: {e}")

        if not race_dfs:
            print(f"       ⚠️  Skipping Session {session_key}: No drivers had coordinate matrices.")
            continue

        # 3. Combine all driver frames into a single long DataFrame
        df_master_race = pd.concat(race_dfs, ignore_index=True)
        
        # Sort chronologically so playback flows sequentially down the file structure
        df_master_race = df_master_race.sort_values(by=["sync_timestamp", "driver_number"])
        
        # 4. Save as highly optimized Columnar Parquet
        output_file = os.path.join(GOLD_DIR, f"race_sim_{session_key}.parquet")
        df_master_race.to_parquet(output_file, index=False, compression="snappy")
        
        # Performance stat calculations
        file_size_mb = round(os.path.getsize(output_file) / (1024 * 1024), 2)
        print(f"       ✅ SUCCESS: Compiled {len(df_master_race):,} frames into -> {output_file} ({file_size_mb} MB)")
        
    elapsed = time.time() - start_time
    print("-" * 75)
    print(f"🎉 Gold Layer Pipeline Complete! All sessions optimized into parquet volumes.")
    print(f"⏱️  Total processing execution time: {round(elapsed, 2)} seconds")

if __name__ == "__main__":
    compile_gold_parquet_files()