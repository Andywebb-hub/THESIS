"""
Real-time spoofing detection system
"""
import time
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from collections import defaultdict
from typing import Dict, List, Optional
import logging

from src.data.opensky_client import OpenSkyClient
from src.features.navigation_filter import NavigationFilter
from src.features.window_features import FeatureExtractor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class RealtimeDetector:
    """
    Real-time ADS-B spoofing detector using trained model
    """
    
    def __init__(self, model_path: str):
        """
        Args:
            model_path: Path to saved trained model
        """
        from src.models.train_model import SpoofingDetector
        
        self.detector = SpoofingDetector()
        self.detector.load(model_path)
        
        self.nav_filter = NavigationFilter()
        self.feature_extractor = FeatureExtractor()
        
        # Cache for each aircraft
        self.aircraft_cache: Dict[str, pd.DataFrame] = {}
        
        # Alert history
        self.alert_history: Dict[str, List[datetime]] = defaultdict(list)
        
        # Statistics
        self.stats = {
            "total_messages": 0,
            "alerts": 0,
            "aircraft_tracked": set()
        }
    
    def process_message(self, 
                       icao24: str,
                       timestamp: datetime,
                       latitude: float,
                       longitude: float,
                       altitude: float,
                       velocity: float,
                       heading: float,
                       vertical_rate: float) -> Dict:
        """
        Process single ADS-B message and detect spoofing
        
        Returns:
            Dictionary with detection results
        """
        self.stats["total_messages"] += 1
        self.stats["aircraft_tracked"].add(icao24)
        
        # Create message dict
        msg = {
            "time_position": timestamp,
            "latitude": latitude,
            "longitude": longitude,
            "baro_altitude": altitude,
            "velocity": velocity,
            "heading": heading,
            "vertical_rate": vertical_rate
        }
        
        # Update cache
        if icao24 not in self.aircraft_cache:
            self.aircraft_cache[icao24] = pd.DataFrame([msg])
        else:
            self.aircraft_cache[icao24] = pd.concat(
                [self.aircraft_cache[icao24], pd.DataFrame([msg])], 
                ignore_index=True
            )
            # Keep only last 50 messages
            self.aircraft_cache[icao24] = self.aircraft_cache[icao24].tail(50)
        
        # Need at least 2 messages to compute K_sogl
        if len(self.aircraft_cache[icao24]) < 2:
            return {
                "icao24": icao24,
                "timestamp": timestamp,
                "detection": "insufficient_data",
                "spoofed": False,
                "confidence": 0.0
            }
        
        # Compute K_sogl for new message
        df = self.aircraft_cache[icao24].copy()
        df = self.nav_filter.process_trajectory(df)
        
        # Extract features
        df = self.feature_extractor.extract_all_features(df)
        
        # Get latest features
        latest_features = df.iloc[-1:].copy()
        
        # Predict
        try:
            is_spoofed = self.detector.predict(latest_features)[0]
            confidence = self.detector.predict_proba(latest_features)[0]
            
            # Record alert
            if is_spoofed == 1:
                self.stats["alerts"] += 1
                self.alert_history[icao24].append(timestamp)
                
                logger.warning(f"🚨 SPOOFING DETECTED - Aircraft: {icao24}, "
                             f"Time: {timestamp}, Confidence: {confidence:.3f}")
            
            return {
                "icao24": icao24,
                "timestamp": timestamp,
                "detection": "analyzed",
                "spoofed": bool(is_spoofed),
                "confidence": float(confidence),
                "K_sogl": float(df.iloc[-1]["K_sogl"]),
                "alert_rate": len(self.alert_history[icao24]) / max(1, len(df))
            }
            
        except Exception as e:
            logger.error(f"Prediction error for {icao24}: {e}")
            return {
                "icao24": icao24,
                "timestamp": timestamp,
                "detection": "error",
                "spoofed": False,
                "confidence": 0.0,
                "error": str(e)
            }
    
    def run_streaming(self, 
                     duration_minutes: int = 60,
                     update_interval: int = 5):
        """
        Run real-time detection on live OpenSky stream
        
        Args:
            duration_minutes: How long to run (None for infinite)
            update_interval: Seconds between API calls
        """
        opensky = OpenSkyClient()
        
        logger.info(f"Starting real-time detection for {duration_minutes} minutes")
        start_time = datetime.now()
        
        try:
            while True:
                # Check duration
                if duration_minutes:
                    elapsed = (datetime.now() - start_time).total_seconds() / 60
                    if elapsed >= duration_minutes:
                        logger.info(f"Finished {duration_minutes} minutes of monitoring")
                        break
                
                # Fetch current states
                states = opensky.get_states()
                
                if states.empty:
                    logger.info("No aircraft data received")
                    time.sleep(update_interval)
                    continue
                
                # Process each aircraft
                for _, row in states.iterrows():
                    result = self.process_message(
                        icao24=row["icao24"],
                        timestamp=row["time_position"],
                        latitude=row["latitude"],
                        longitude=row["longitude"],
                        altitude=row["baro_altitude"],
                        velocity=row["velocity"],
                        heading=row["heading"],
                        vertical_rate=row["vertical_rate"]
                    )
                    
                    # Optionally, log alerts to file
                    if result.get("spoofed"):
                        self.log_alert(result)
                
                # Display stats
                self.print_stats()
                
                time.sleep(update_interval)
                
        except KeyboardInterrupt:
            logger.info("Streaming stopped by user")
        finally:
            self.print_final_stats()
    
    def log_alert(self, alert: Dict):
        """Log alert to file"""
        with open("alerts.log", "a") as f:
            f.write(f"{alert['timestamp']},{alert['icao24']},"
                   f"{alert['confidence']:.3f},{alert.get('K_sogl', 'N/A')}\n")
    
    def print_stats(self):
        """Print current statistics"""
        logger.info(f"Stats: {self.stats['total_messages']} msgs, "
                   f"{self.stats['alerts']} alerts, "
                   f"{len(self.stats['aircraft_tracked'])} aircraft")
    
    def print_final_stats(self):
        """Print final statistics"""
        logger.info("=" * 50)
        logger.info("FINAL STATISTICS")
        logger.info(f"Total messages processed: {self.stats['total_messages']}")
        logger.info(f"Total alerts raised: {self.stats['alerts']}")
        logger.info(f"Aircraft tracked: {len(self.stats['aircraft_tracked'])}")
        if self.stats['total_messages'] > 0:
            logger.info(f"Alert rate: {self.stats['alerts']/self.stats['total_messages']*100:.2f}%")
        logger.info("=" * 50)