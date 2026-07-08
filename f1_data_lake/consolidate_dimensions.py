import os
import glob
import pandas as pd

DATA_DIR = "./data"

def consolidate_dimensions():
    print("🔄 Starting dimension table consolidation...\n" + "-"*50)
    
    # ==========================================================
    # 1. CONSOLIDATE DIM_SESSIONS
    # ==========================================================
    sessions_folder = os.path.join(DATA_DIR, "dim_sessions")
    session_files = glob.glob(os.path.join(sessions_folder, "session_*.csv"))
    
    if session_files:
        print(f"📁 Found {len(session_files)} individual session files.")
        session_df_list = []
        
        for file in session_files:
            df = pd.read_csv(file)
            session_df_list.append(df)
            
        # Combine all dataframes
        master_sessions = pd.concat(session_df_list, ignore_index=True)
        
        # Remove duplicates based on the unique session_key
        initial_count = len(master_sessions)
        master_sessions = master_sessions.drop_duplicates(subset=["session_key"])
        final_count = len(master_sessions)
        
        # Save master file
        master_sessions_path = os.path.join(DATA_DIR, "master_dim_sessions.csv")
        master_sessions.to_csv(master_sessions_path, index=False)
        print(f"✅ Consolidated into: {master_sessions_path}")
        print(f"📊 Total Unique Sessions Indexed: {final_count} (Dropped {initial_count - final_count} duplicates)")
    else:
        print("⚠️ No session files found to consolidate.")

    print("-"*50)

    # ==========================================================
    # 2. CONSOLIDATE DIM_DRIVERS
    # ==========================================================
    drivers_folder = os.path.join(DATA_DIR, "dim_drivers")
    driver_files = glob.glob(os.path.join(drivers_folder, "drivers_*.csv"))
    
    if driver_files:
        print(f"📁 Found {len(driver_files)} individual driver files.")
        driver_df_list = []
        
        for file in driver_files:
            df = pd.read_csv(file)
            driver_df_list.append(df)
            
        # Combine all dataframes
        master_drivers = pd.concat(driver_df_list, ignore_index=True)
        
        # Remove duplicates based on session_key AND driver_number
        # (This preserves historical data if a driver changes teams mid-season or colors change)
        initial_count = len(master_drivers)
        master_drivers = master_drivers.drop_duplicates(subset=["session_key", "driver_number"])
        final_count = len(master_drivers)
        
        # Save master file
        master_drivers_path = os.path.join(DATA_DIR, "master_dim_drivers.csv")
        master_drivers.to_csv(master_drivers_path, index=False)
        print(f"✅ Consolidated into: {master_drivers_path}")
        print(f"📊 Total Driver-Session Records Indexed: {final_count} (Dropped {initial_count - final_count} duplicates)")
    else:
        print("⚠️ No driver files found to consolidate.")
        
    print("-"*50 + "\n🎉 Consolidation Complete!")

if __name__ == "__main__":
    consolidate_dimensions()