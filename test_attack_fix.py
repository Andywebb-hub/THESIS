#!/usr/bin/env python
"""
Simple test for attack generator
"""
import sys
import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Add current directory to path
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

print("Testing Attack Generator Fix...")
print("=" * 50)

# Import the fixed attack generator
from src.data.attack_generator import AttackGenerator

# Create synthetic trajectory with proper data types
times = [datetime.now() - timedelta(seconds=i*5) for i in range(20, 0, -1)]
df = pd.DataFrame({
    "time_position": times,
    "latitude": [55.0 + i*0.01 for i in range(20)],
    "longitude": [37.0 + i*0.01 for i in range(20)],
    "baro_altitude": [10000.0 + i*50.0 for i in range(20)],  # Note: using floats
    "velocity": [250.0 + i*0.5 for i in range(20)],
    "heading": [90.0] * 20,
    "vertical_rate": [5.0] * 20
})

print(f"Original trajectory: {len(df)} messages")
print(f"Altitude type: {df['baro_altitude'].dtype}")
print(f"Velocity type: {df['velocity'].dtype}")

# Initialize generator
generator = AttackGenerator()

# Test random jump
try:
    attacked = generator.random_jump(df, jump_probability=0.1)
    print(f"✓ Random jump: {len(attacked)} messages")
except Exception as e:
    print(f"✗ Random jump failed: {e}")

# Test gradual drift
try:
    drifted = generator.gradual_drift(df)
    print(f"✓ Gradual drift: {len(drifted)} messages")
except Exception as e:
    print(f"✗ Gradual drift failed: {e}")

# Test ghost flight
try:
    ghosted = generator.ghost_flight(df, start_idx=10, duration_msgs=10)
    print(f"✓ Ghost flight: {len(ghosted)} messages")
except Exception as e:
    print(f"✗ Ghost flight failed: {e}")

# Test full labeled dataset
try:
    labeled = generator.generate_labeled_dataset(df)
    print(f"✓ Labeled dataset: {len(labeled)} messages")
    print(f"  Legitimate: {(labeled['is_spoofed']==0).sum()}")
    print(f"  Spoofed: {(labeled['is_spoofed']==1).sum()}")
except Exception as e:
    print(f"✗ Labeled dataset failed: {e}")

print("=" * 50)
print("Test complete!")
