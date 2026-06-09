#!/usr/bin/env python
"""
Simple training script using synthetic data only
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

def create_synthetic_flight(flight_id, start_lat, start_lon, duration_messages=30):
    """Create a synthetic flight trajectory"""
    times = [datetime.now() - timedelta(seconds=i*5) for i in range(duration_messages, 0, -1)]
    
    # Smooth trajectory
    t = np.linspace(0, 1, duration_messages)
    
    df = pd.DataFrame({
        "icao24": [flight_id] * duration_messages,
        "time_position": times,
        "latitude": start_lat + t * 0.5,
        "longitude": start_lon + t * 0.3,
        "baro_altitude": 10000 + t * 500,
        "velocity": 250 + t * 20,
        "heading": [90.0] * duration_messages,
        "vertical_rate": [5.0] * duration_messages
    })
    return df

def main():
    print("=" * 60)
    print("ADS-B SPOOFING DETECTION - SIMPLE TRAINING")
    print("=" * 60)
    
    # Create synthetic flights
    print("\n1. Creating synthetic flight data...")
    flights = []
    for i in range(10):  # Create 10 flights
        flight = create_synthetic_flight(
            flight_id=f"FL{i:03d}",
            start_lat=40.0 + i * 0.5,
            start_lon=-100.0 + i * 0.3
        )
        flights.append(flight)
    print(f"   Created {len(flights)} synthetic flights")
    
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
    
    # Check if we have both classes
    if training_df['is_spoofed'].nunique() < 2:
        print("\n   Error: Only one class present in training data!")
        return
    
    # Train model
    print("\n4. Training XGBoost model...")
    detector = SpoofingDetector(feature_extractor)
    results = detector.train(training_df, hyperparameter_tuning=False)
    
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
