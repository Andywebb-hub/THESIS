import pandas as pd
import numpy as np
from data.fetch_opensky import fetch_opensky_states
from features.navigation_filter import add_k_sogl
from features.window_features import add_window_features
from data.attack_generator import inject_random_jump, inject_gradual_drift, inject_ghost_flight
from datetime import datetime, timedelta

def build_dataset(output_file="data/dataset.csv", time_window_minutes=30):
    # Fetch flights from the last `time_window_minutes` minutes
    end_time = datetime.utcnow()
    start_time = end_time - timedelta(minutes=time_window_minutes)
    print(f"Fetching flights from {start_time} to {end_time}...")
    df = fetch_opensky_states(start_time, end_time)
    if df.empty:
        print("No flights found. Try a larger time window.")
        return
    # Group by aircraft
    all_processed = []
    for icao, group in df.groupby("icao24"):
        if len(group) < 3:
            continue
        # Legitimate trajectory
        legit = group.copy()
        legit["is_spoofed"] = 0
        all_processed.append(legit)
        # Create attack versions
        # Random jump
        jumped = inject_random_jump(group.copy(), prob=0.1, max_jump_km=50)
        jumped["is_spoofed"] = 1
        all_processed.append(jumped)
        # Gradual drift
        drifted = inject_gradual_drift(group.copy(), drift_rate_deg=0.0005, start_after=5)
        drifted["is_spoofed"] = 1
        all_processed.append(drifted)
        # Ghost flight (replace middle segment)
        ghosted = inject_ghost_flight(group.copy(), start_idx=5, ghost_len=10)
        ghosted["is_spoofed"] = 1
        all_processed.append(ghosted)
    dataset = pd.concat(all_processed, ignore_index=True)
    # Add K_sogl and window features
    dataset = add_k_sogl(dataset)
    dataset = add_window_features(dataset)
    # Save
    dataset.to_csv(output_file, index=False)
    print(f"Dataset saved to {output_file}. Shape: {dataset.shape}")