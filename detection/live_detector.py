import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import time
import pandas as pd
import joblib
from features.navigation_filter import add_k_sogl
from features.window_features import add_window_features
from data.fetch_opensky import fetch_all_states   # or fetch_live_boeing_states

# Load model
model = joblib.load("models/spoofing_detector.pkl")

# Cache per aircraft: list of recent messages (dicts)
cache = {}

def main():
    print("Starting live detector... (press Ctrl+C to stop)")
    while True:
        df = fetch_all_states()   # replace with fetch_live_boeing_states() if you want Boeing only
        if df.empty:
            time.sleep(5)
            continue

        # Process each aircraft separately
        for icao, group in df.groupby("icao24"):
            msgs = group.to_dict(orient="records")
            if icao not in cache:
                cache[icao] = []
            # Add new messages (avoid duplicates by time)
            existing_times = {m["time_position"] for m in cache[icao]}
            new_msgs = [m for m in msgs if m["time_position"] not in existing_times]
            if not new_msgs:
                continue
            cache[icao].extend(new_msgs)
            # Keep last 20 messages
            cache[icao] = sorted(cache[icao], key=lambda x: x["time_position"])[-20:]
            # Build DataFrame for this aircraft
            df_icao = pd.DataFrame(cache[icao])
            df_icao = add_k_sogl(df_icao)
            df_icao = add_window_features(df_icao, window=min(10, len(df_icao)))
            # Use the last message for prediction
            last = df_icao.iloc[-1]
            features = [last["K_sogl"], last["K_mean"], last["K_std"],
                        last["K_min"], last["K_max"], last["acc"],
                        last["jerk"], last["velocity"], last["vertical_rate"]]
            pred = model.predict([features])[0]
            if pred == 1:
                print(f"ALERT: Spoofing detected for {icao} at {last['time_position']}")
        time.sleep(5)

if __name__ == "__main__":
    main()