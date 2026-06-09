import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import pandas as pd
from data.attack_generator import create_dummy_flight, inject_random_jump, inject_gradual_drift, inject_ghost_flight
from features.navigation_filter import add_k_sogl
from features.window_features import add_window_features

def create_dummy_dataset(num_flights=10):
    all_data = []
    for i in range(num_flights):
        flight = create_dummy_flight(icao=f"DUMMY_{i}")
        # Legitimate
        legit = flight.copy()
        legit["is_spoofed"] = 0
        all_data.append(legit)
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
    df = pd.concat(all_data, ignore_index=True)
    df = add_k_sogl(df)
    df = add_window_features(df)
    return df

if __name__ == "__main__":
    df = create_dummy_dataset(num_flights=50)  # adjust number
    df.to_csv("data/dummy_dataset.csv", index=False)
    print("Dataset saved to data/dummy_dataset.csv")