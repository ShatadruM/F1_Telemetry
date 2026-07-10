import os
import glob
import pandas as pd
import requests
import time

# --- CONFIGURATION ---
SILVER_DIR = "./data/silver_clean"

def add_locations_to_all_silver():
    silver_files = glob.glob(os.path.join(SILVER_DIR, "clean_tel_*.csv"))
    total_files = len(silver_files)
    
    print(f"🌍 Found {total_files} Silver telemetry files.")
    print("🛰️ Commencing full automated GPS upgrade loop...")
    print("🛑 Delay added between active downloads to respect OpenF1 API rate limits.")
    print("-" * 75)
    
    start_time = time.time()
    success_count = 0
    skip_count = 0
    fail_count = 0
    
    for idx, filepath in enumerate(silver_files, 1):
        filename = os.path.basename(filepath)
        
        # Parse session_key and driver_number safely
        try:
            parts = filename.replace(".csv", "").split("_")
            session_key = int(parts[2])
            driver_number = int(parts[4])
        except Exception:
            print(f"⚠️  [{idx}/{total_files}] Malformed filename format: {filename}")
            continue

        try:
            # 1. Read existing file
            df_tel = pd.read_csv(filepath)
            
            # Idempotency Protection: If columns exist, skip instantly (takes 0.01 seconds)
            if "x" in df_tel.columns and "y" in df_tel.columns:
                skip_count += 1
                print(f"⏭️  [{idx}/{total_files}] SKIPPED: {filename} (Already contains GPS)")
                continue
                
            # 2. Fetch missing GPS data with built-in retry logic
            url = f"https://api.openf1.org/v1/location?session_key={session_key}&driver_number={driver_number}"
            
            max_retries = 3
            response = None
            for attempt in range(max_retries):
                try:
                    response = requests.get(url, timeout=15)
                    if response.status_code == 429:
                        print(f"🛑 [{idx}/{total_files}] Rate limited (429)! Cooling down for 10 seconds...")
                        time.sleep(10)
                        continue
                    response.raise_for_status()
                    break
                except requests.exceptions.RequestException as e:
                    if attempt == max_retries - 1:
                        raise Exception(f"API failed after {max_retries} attempts: {e}")
                    time.sleep(3)
            
            if not response or not response.json():
                print(f"⚠️  [{idx}/{total_files}] EMPTY API: No coordinate data found for {filename}")
                continue
                
            df_loc = pd.DataFrame(response.json())
            
            # 3. Standardize timelines and forcefully strip timezones (The fix from the trial)
            df_loc["date"] = pd.to_datetime(df_loc["date"], format="ISO8601")
            if df_loc["date"].dt.tz is not None:
                df_loc["date"] = df_loc["date"].dt.tz_localize(None)
            df_loc = df_loc.sort_values("date")

            df_tel["timestamp"] = pd.to_datetime(df_tel["timestamp"], format="ISO8601")
            if df_tel["timestamp"].dt.tz is not None:
                df_tel["timestamp"] = df_tel["timestamp"].dt.tz_localize(None)
            df_tel = df_tel.sort_values("timestamp")
            
            # 4. Closest match time-series merge
            df_final = pd.merge_asof(
                df_tel,
                df_loc[["date", "x", "y", "z"]],
                left_on="timestamp",
                right_on="date",
                direction="nearest"
            )
            df_final = df_final.drop(columns=["date"])
            
            # 5. Save the upgraded file back to disk
            df_final.to_csv(filepath, index=False)
            success_count += 1
            print(f"✅ [{idx}/{total_files}] UPGRADED: {filename} written to disk.")
            
            # Rate limit mitigation for the public OpenF1 API tier
            time.sleep(1.5)
            
        except Exception as e:
            fail_count += 1
            print(f"❌ [{idx}/{total_files}] FAILED {filename}: {str(e)}")
            
    elapsed = time.time() - start_time
    print("-" * 75)
    print(f"🏁 Full Database Automation Complete!")
    print(f"📦 Total Files Checked: {total_files}")
    print(f"✅ Upgraded Files: {success_count}")
    print(f"⏭️  Skipped Files: {skip_count}")
    print(f"❌ Failed Files: {fail_count}")
    print(f"⏱️ Total Execution Time: {round(elapsed / 60, 2)} minutes")

if __name__ == "__main__":
    add_locations_to_all_silver()