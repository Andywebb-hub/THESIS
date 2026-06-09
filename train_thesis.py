#!/usr/bin/env python
"""
Thesis-based training script using proper physics invariants
"""
import os
import sys
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.features.navigation_filter import NavigationFilter
from src.features.window_features import FeatureExtractor
from src.models.train_model import SpoofingDetector

def create_legitimate_flight(flight_id, start_lat, start_lon):
    """Create legitimate flight that follows physics constraints"""
    duration_messages = 40
    times = [datetime.now() - timedelta(seconds=i*5) for i in range(duration_messages, 0, -1)]
    
    # Smooth, physically possible motion
    t = np.linspace(0, 1, duration_messages)
    
    # Gradual acceleration and deceleration (respects a_max = 3 m/s²)
    velocity = 200 + 80 * np.sin(t * np.pi)  # Smooth speed profile
    
    # Smooth altitude changes (respects Vz_max = 30 m/s)
    altitude = 8000 + 3000 * np.sin(t * np.pi)
    
    # Smooth turns (respects turn rate limits)
    heading = 90 + 30 * np.sin(t * 2)
    
    df = pd.DataFrame({
        "icao24": [flight_id] * duration_messages,
        "time_position": times,
        "latitude": start_lat + t * 1.2 + np.sin(t * np.pi) * 0.1,
        "longitude": start_lon + t * 0.9 + np.cos(t * 1.5) * 0.1,
        "baro_altitude": altitude,
        "velocity": velocity,
        "heading": heading,
        "vertical_rate": np.gradient(altitude, 5)
    })
    return df

def create_spoofed_flight(legitimate_df, attack_type='random'):
    """Create spoofed flight by violating physics constraints"""
    df = legitimate_df.copy()
    
    if attack_type == 'random':
        # Random jump - violates V_max and a_max
        jump_idx = len(df) // 2
        df.loc[jump_idx:, 'latitude'] += np.random.uniform(2, 5)
        df.loc[jump_idx:, 'longitude'] += np.random.uniform(2, 5)
        df.loc[jump_idx:, 'velocity'] = np.random.uniform(400, 600)
        
    elif attack_type == 'drift':
        # Gradual drift - accumulates but stays within limits initially
        drift_amount = np.linspace(0, 2, len(df))
        df['latitude'] = df['latitude'] + drift_amount * 0.5
        df['longitude'] = df['longitude'] + drift_amount * 0.3
        
    elif attack_type == 'ghost':
        # Ghost flight - completely synthetic with impossible maneuvers
        t = np.linspace(0, 1, len(df))
        df['latitude'] = df['latitude'].iloc[0] + t * 5  # Too fast
        df['longitude'] = df['longitude'].iloc[0] + t * 4
        df['velocity'] = np.random.uniform(350, 450, len(df))  # Exceeds V_max
        df['heading'] = np.random.uniform(0, 360, len(df))  # Random turns
    
    df['is_spoofed'] = 1
    df['attack_type'] = attack_type
    return df

def main():
    print("=" * 60)
    print("THESIS-BASED SPOOFING DETECTION TRAINING")
    print("=" * 60)
    
    nav_filter = NavigationFilter()
    feature_extractor = FeatureExtractor()
    
    all_data = []
    
    # Create legitimate and spoofed flights
    print("\n1. Creating training data...")
    
    for i in range(30):  # 30 flights
        if i % 10 == 0:
            print(f"   Progress: {i}/30")
        
        # Create legitimate flight
        legit_flight = create_legitimate_flight(
            flight_id=f"LEGIT_{i:03d}",
            start_lat=40.0 + np.random.uniform(-5, 5),
            start_lon=-100.0 + np.random.uniform(-5, 5)
        )
        
        # Compute K_sogl for legitimate flight
        legit_flight = nav_filter.process_trajectory(legit_flight)
        legit_flight['is_spoofed'] = 0
        legit_flight['attack_type'] = 'legitimate'
        all_data.append(legit_flight)
        
        # Create spoofed versions
        for attack_type in ['random', 'drift', 'ghost']:
            spoofed = create_spoofed_flight(legit_flight, attack_type)
            spoofed = nav_filter.process_trajectory(spoofed)
            all_data.append(spoofed)
    
    # Combine all data
    print("\n2. Combining and processing data...")
    training_df = pd.concat(all_data, ignore_index=True)
    training_df = feature_extractor.extract_all_features(training_df)
    
    print(f"   Total samples: {len(training_df)}")
    print(f"   Legitimate: {(training_df['is_spoofed'] == 0).sum()}")
    print(f"   Spoofed: {(training_df['is_spoofed'] == 1).sum()}")
    
    # Check K_sogl difference between classes
    legit_k = training_df[training_df['is_spoofed'] == 0]['K_sogl'].mean()
    spoofed_k = training_df[training_df['is_spoofed'] == 1]['K_sogl'].mean()
    print(f"\n   Average K_sogl (legitimate): {legit_k:.4f}")
    print(f"   Average K_sogl (spoofed): {spoofed_k:.4f}")
    print(f"   Difference: {legit_k - spoofed_k:.4f}")
    
    if legit_k - spoofed_k < 0.1:
        print("\n   ⚠ WARNING: K_sogl difference is small. Adjust attack parameters!")
    
    # Balance dataset
    legit_samples = training_df[training_df['is_spoofed'] == 0]
    spoofed_samples = training_df[training_df['is_spoofed'] == 1]
    min_samples = min(len(legit_samples), len(spoofed_samples))
    
    balanced_df = pd.concat([
        legit_samples.sample(n=min_samples, random_state=42),
        spoofed_samples.sample(n=min_samples, random_state=42)
    ], ignore_index=True)
    
    # Train model
    print("\n3. Training XGBoost model...")
    detector = SpoofingDetector(feature_extractor)
    results = detector.train(balanced_df, hyperparameter_tuning=False)
    
    # Save model
    print("\n4. Saving model...")
    os.makedirs('models', exist_ok=True)
    detector.save('models/spoofing_detector.pkl')
    
    # Print results
    print("\n" + "=" * 60)
    print("TRAINING RESULTS")
    print("=" * 60)
    print(f"ROC AUC: {results['roc_auc']:.3f}")
    print(f"Accuracy: {results['classification_report']['accuracy']:.3f}")
    
    if results['roc_auc'] < 0.7:
        print("\n⚠ WARNING: Model performance is poor.")
        print("This may be because the synthetic attacks need to be more aggressive.")
        print("\nFor your thesis, you should:")
        print("1. Use real OpenSky data for legitimate flights")
        print("2. Create more distinct attack patterns that violate physics limits")
        print("3. Ensure K_sogl clearly separates legitimate from spoofed")
    
    print("\n✅ Model saved to: models/spoofing_detector.pkl")

if __name__ == "__main__":
    main()
