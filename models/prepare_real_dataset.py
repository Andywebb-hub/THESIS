import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pandas as pd
import numpy as np
from data.attack_generator import inject_random_jump, inject_gradual_drift, inject_ghost_flight
from features.navigation_filter import add_k_sogl
from features.window_features import add_window_features

def split_into_flights(df, time_gap_seconds=300):
    """Split by ICAO24 and time gaps > time_gap_seconds."""
    flights = []
    for icao, group in df.groupby("icao24"):
        group = group.sort_values("time_position")
        last_time = None
        current_flight = []
        for _, row in group.iterrows():
            if last_time is None or (row["time_position"] - last_time).total_seconds() > time_gap_seconds:
                if current_flight:
                    flights.append(pd.DataFrame(current_flight))
                current_flight = []
            current_flight.append(row)
            last_time = row["time_position"]
        if current_flight:
            flights.append(pd.DataFrame(current_flight))
    return flights

def prepare_dataset(real_csv, output_csv):
    df = pd.read_csv(real_csv, parse_dates=["time_position"])
    flights = split_into_flights(df)
    print(f"Found {len(flights)} flights")

    all_data = []
    for i, flight in enumerate(flights):
        if len(flight) < 5:  # skip very short flights
            continue
        # Legitimate
        legit = flight.copy()
        legit["is_spoofed"] = 0
        all_data.append(legit)

        # Inject attacks (one per attack type)
        # Random jump
        jumped = inject_random_jump(flight.copy())
        jumped["is_spoofed"] = 1
        all_data.append(jumped)

        # Gradual drift
        drifted = inject_gradual_drift(flight.copy())
        drifted["is_spoofed"] = 1
        all_data.append(drifted)

        # Ghost flight
        ghosted = inject_ghost_flight(flight.copy())
        ghosted["is_spoofed"] = 1
        all_data.append(ghosted)

        if i % 10 == 0:
            print(f"Processed {i} flights")

    combined = pd.concat(all_data, ignore_index=True)
    combined = add_k_sogl(combined)
    combined = add_window_features(combined)
    combined.to_csv(output_csv, index=False)
    print(f"Dataset saved to {output_csv}")

if __name__ == "__main__":
    prepare_dataset("data/real_boeing_flights.csv", "data/real_dataset.csv")