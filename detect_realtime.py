#!/usr/bin/env python
"""
Real-time detection script for ADS-B spoofing
"""
import os
import sys
import time
import pandas as pd
from datetime import datetime
import logging

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.data.opensky_client import OpenSkyClient
from src.features.navigation_filter import NavigationFilter
from src.features.window_features import FeatureExtractor
from src.models.train_model import SpoofingDetector

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class RealtimeDetector:
    def __init__(self, model_path: str):
        self.detector = SpoofingDetector()
        self.detector.load(model_path)
        self.nav_filter = NavigationFilter()
        self.feature_extractor = FeatureExtractor()
        self.aircraft_cache = {}
        
    def process_message(self, row):
        """Process single aircraft message"""
        icao24 = row['icao24']
        
        msg = {
            'time_position': row['time_position'],
            'latitude': float(row['latitude']),
            'longitude': float(row['longitude']),
            'baro_altitude': float(row['baro_altitude']),
            'velocity': float(row['velocity']),
            'heading': float(row['heading']),
            'vertical_rate': float(row['vertical_rate'])
        }
        
        # Update cache
        if icao24 not in self.aircraft_cache:
            self.aircraft_cache[icao24] = []
        
        self.aircraft_cache[icao24].append(msg)
        
        # Keep last 20 messages
        if len(self.aircraft_cache[icao24]) > 20:
            self.aircraft_cache[icao24] = self.aircraft_cache[icao24][-20:]
        
        # Need at least 2 messages
        if len(self.aircraft_cache[icao24]) < 2:
            return None
        
        # Create DataFrame
        df = pd.DataFrame(self.aircraft_cache[icao24])
        df = self.nav_filter.process_trajectory(df)
        df = self.feature_extractor.extract_all_features(df)
        
        # Get latest features
        latest = df.iloc[-1:].copy()
        
        # Predict
        is_spoofed = self.detector.predict(latest)[0]
        confidence = self.detector.predict_proba(latest)[0]
        
        return {
            'icao24': icao24,
            'timestamp': row['time_position'],
            'spoofed': bool(is_spoofed),
            'confidence': float(confidence),
            'k_sogl': float(latest['K_sogl'].iloc[0])
        }
    
    def run(self, duration_minutes=10):
        """Run real-time detection"""
        opensky = OpenSkyClient()
        start_time = datetime.now()
        
        logger.info(f"Starting real-time detection for {duration_minutes} minutes...")
        
        alerts = []
        
        while (datetime.now() - start_time).total_seconds() < duration_minutes * 60:
            try:
                states = opensky.get_states()
                
                if states.empty:
                    logger.info("No aircraft data received")
                    time.sleep(5)
                    continue
                
                for _, row in states.iterrows():
                    result = self.process_message(row)
                    if result and result['spoofed']:
                        alerts.append(result)
                        logger.warning(f"🚨 SPOOFING ALERT! Aircraft: {result['icao24']}, "
                                     f"Confidence: {result['confidence']:.3f}, "
                                     f"K_sogl: {result['k_sogl']:.3f}")
                
                logger.info(f"Monitoring {len(self.aircraft_cache)} aircraft, "
                           f"{len(alerts)} alerts so far")
                
                time.sleep(5)
                
            except KeyboardInterrupt:
                logger.info("Stopping...")
                break
            except Exception as e:
                logger.error(f"Error: {e}")
                time.sleep(5)
        
        # Summary
        logger.info("=" * 50)
        logger.info("DETECTION SUMMARY")
        logger.info(f"Total alerts: {len(alerts)}")
        if alerts:
            alert_df = pd.DataFrame(alerts)
            logger.info(f"Unique aircraft with alerts: {alert_df['icao24'].nunique()}")
        logger.info("=" * 50)

def main():
    model_path = 'models/spoofing_detector.pkl'
    
    if not os.path.exists(model_path):
        logger.error(f"Model not found: {model_path}")
        logger.info("Please run train_simple.py or train.py first to train a model")
        return
    
    detector = RealtimeDetector(model_path)
    detector.run(duration_minutes=10)

if __name__ == "__main__":
    main()
