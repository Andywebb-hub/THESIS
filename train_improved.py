#!/usr/bin/env python
"""
Improved training script with better synthetic data
"""
import os
import sys
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.features.navigation_filter import NavigationFilter
from src.features.window_features import FeatureExtractor
from src.data.attack_generator import AttackGenerator
from src.models.train_model import SpoofingDetector

def create_realistic_flight(flight_id, start_lat, start_lon, duration_messages=50):
    """Create a realistic flight trajectory with proper physics"""
    times = [datetime.now() - timedelta(seconds=i*5) for i in range(duration_messages, 0, -1)]
    
    # Create smooth trajectory with acceleration and deceleration phases
    t = np.linspace(0, 1, duration_messages)
    
    # Speed profile: takeoff -> cruise -> landing
    speed_profile = 50 + 200 * np.sin(t * np.pi)  # Start and end slower, fast in middle
    
    # Altitude profile: climb -> cruise -> descend
    altitude_profile = 0 + 10000 * np.sin(t * np.pi)
    
    # Add some noise to make it realistic
    noise = np.random.normal(0, 0.01, duration_messages)
    
    df = pd.DataFrame({
        "icao24": [flight_id] * duration_messages,
        "time_position": times,
        "latitude": start_lat + t * 1.0 + noise,
        "longitude": start_lon + t * 0.8 + noise * 0.5,
        "baro_altitude": altitude_profile + np.random.normal(0, 50, duration_messages),
        "velocity": speed_profile + np.random.normal(0, 5, duration_messages),
        "heading": [90.0 + np.random.normal(0, 2) for _ in range(duration_messages)],
        "vertical_rate": np.gradient(altitude_profile, 5) + np.random.normal(0, 1, duration_messages)
    })
    
    # Ensure positive values
    df['velocity'] = df['velocity'].clip(50, 300)
    df['baro_altitude'] = df['baro_altitude'].clip(0, 12000)
    
    return df

def main():
    print("=" * 60)
    print("ADS-B SPOOFING DETECTION - IMPROVED TRAINING")
    print("=" * 60)
    
    # Create realistic flights
    print("\n1. Creating realistic flight data...")
    flights = []
    for i in range(20):  # Create 20 flights
        flight = create_realistic_flight(
            flight_id=f"FL{i:03d}",
            start_lat=40.0 + i * 0.3,
            start_lon=-100.0 + i * 0.2
        )
        flights.append(flight)
    print(f"   Created {len(flights)} realistic flights")
    
    # Process each flight
    print("\n2. Processing flights and generating attacks...")
    nav_filter = NavigationFilter()
    attack_gen = AttackGenerator()
    feature_extractor = FeatureExtractor()
    
    all_data = []
    
    for i, flight in enumerate(flights):
        print(f"   Processing flight {i+1}/{len(flights)}...")
        
        # Compute K_sogl
        flight = nav_filter.process_trajectory(flight)
        
        # Generate attacks
        labeled_df = attack_gen.generate_labeled_dataset(flight)
        
        # Extract features
        for attack_type in labeled_df["attack_type"].unique():
            subset = labeled_df[labeled_df["attack_type"] == attack_type].copy()
            subset = feature_extractor.extract_all_features(subset)
            all_data.append(subset)
    
    # Combine all data
    print("\n3. Combining data...")
    training_df = pd.concat(all_data, ignore_index=True)
    
    print(f"   Total samples: {len(training_df)}")
    print(f"   Legitimate: {(training_df['is_spoofed'] == 0).sum()}")
    print(f"   Spoofed: {(training_df['is_spoofed'] == 1).sum()}")
    
    # Balance the dataset (take equal samples from each class)
    legit_samples = training_df[training_df['is_spoofed'] == 0]
    spoofed_samples = training_df[training_df['is_spoofed'] == 1]
    
    min_samples = min(len(legit_samples), len(spoofed_samples))
    legit_balanced = legit_samples.sample(n=min_samples, random_state=42)
    spoofed_balanced = spoofed_samples.sample(n=min_samples, random_state=42)
    
    balanced_df = pd.concat([legit_balanced, spoofed_balanced], ignore_index=True)
    
    print(f"   Balanced dataset: {len(balanced_df)} samples")
    print(f"   Legitimate: {(balanced_df['is_spoofed'] == 0).sum()}")
    print(f"   Spoofed: {(balanced_df['is_spoofed'] == 1).sum()}")
    
    # Train model
    print("\n4. Training XGBoost model...")
    detector = SpoofingDetector(feature_extractor)
    results = detector.train(balanced_df, hyperparameter_tuning=False)
    
    # Save model
    print("\n5. Saving model...")
    os.makedirs('models', exist_ok=True)
    detector.save('models/spoofing_detector.pkl')
    
    # Print results
    print("\n" + "=" * 60)
    print("TRAINING RESULTS")
    print("=" * 60)
    print(f"ROC AUC: {results['roc_auc']:.3f}")
    print(f"Accuracy: {results['classification_report']['accuracy']:.3f}")
    if '1' in results['classification_report']:
        print(f"Precision (spoofed): {results['classification_report']['1']['precision']:.3f}")
        print(f"Recall (spoofed): {results['classification_report']['1']['recall']:.3f}")
        print(f"F1-Score (spoofed): {results['classification_report']['1']['f1-score']:.3f}")
    
    print("\n✅ Model training complete!")
    print("Model saved to: models/spoofing_detector.pkl")
    print("\nNow run: python detect_realtime.py")

if __name__ == "__main__":
    main()
