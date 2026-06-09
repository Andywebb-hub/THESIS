"""
Complete data pipeline: fetch, process, label, and feature extract
"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Optional, Tuple, List
import logging

from src.data.opensky_client import OpenSkyClient
from src.data.attack_generator import AttackGenerator
from src.features.navigation_filter import NavigationFilter
from src.features.window_features import FeatureExtractor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DataPipeline:
    """
    End-to-end pipeline for preparing training data
    """
    
    def __init__(self, 
                 opensky_username: Optional[str] = None,
                 opensky_password: Optional[str] = None):
        self.opensky = OpenSkyClient(opensky_username, opensky_password)
        self.nav_filter = NavigationFilter()
        self.attack_gen = AttackGenerator()
        self.feature_extractor = FeatureExtractor()
    
    def fetch_recent_trajectories(self, 
                                  duration_minutes: int = 30,
                                  min_points: int = 20) -> List[pd.DataFrame]:
        """
        Fetch multiple trajectories from recent OpenSky data
        """
        trajectories = []
        
        # Get current states
        current_states = self.opensky.get_states()
        
        if current_states.empty:
            logger.warning("No data received from OpenSky")
            return trajectories
        
        # Group by aircraft
        for icao24, group in current_states.groupby("icao24"):
            if len(group) >= min_points:
                trajectories.append(group.sort_values("time_position"))
                logger.info(f"Collected trajectory for {icao24} with {len(group)} points")
        
        logger.info(f"Total trajectories collected: {len(trajectories)}")
        return trajectories
    
    def process_trajectory(self, 
                          trajectory: pd.DataFrame,
                          generate_attacks: bool = True) -> pd.DataFrame:
        """
        Process single trajectory through the entire pipeline
        
        Steps:
        1. Sort by time
        2. Apply navigation filter (compute K_sogl)
        3. Generate attacks (if requested)
        4. Extract features
        5. Return labeled dataset
        """
        # Sort by time
        trajectory = trajectory.sort_values("time_position").reset_index(drop=True)
        
        # Compute K_sogl
        trajectory = self.nav_filter.process_trajectory(trajectory)
        
        if generate_attacks:
            # Generate labeled dataset with attacks
            labeled_df = self.attack_gen.generate_labeled_dataset(trajectory)
            
            # Extract features for each version
            all_features = []
            for attack_type in labeled_df["attack_type"].unique():
                subset = labeled_df[labeled_df["attack_type"] == attack_type].copy()
                subset = self.feature_extractor.extract_all_features(subset)
                all_features.append(subset)
            
            result = pd.concat(all_features, ignore_index=True)
        else:
            # Just legitimate data
            result = self.feature_extractor.extract_all_features(trajectory)
            result["is_spoofed"] = 0
            result["attack_type"] = "legitimate"
        
        return result
    
    def create_synthetic_trajectory(self) -> pd.DataFrame:
        """Create synthetic trajectory for testing when no real data available"""
        times = [datetime.now() - timedelta(seconds=i*5) for i in range(30, 0, -1)]
        df = pd.DataFrame({
            "icao24": ["TEST001"] * 30,
            "time_position": times,
            "latitude": [55.0 + i*0.005 for i in range(30)],
            "longitude": [37.0 + i*0.005 for i in range(30)],
            "baro_altitude": [10000.0 + i*10.0 for i in range(30)],
            "velocity": [250.0 + i*0.2 for i in range(30)],
            "heading": [90.0] * 30,
            "vertical_rate": [5.0] * 30
        })
        logger.info("Created synthetic trajectory for testing")
        return df
    
    def create_training_dataset(self,
                               num_trajectories: int = 10,
                               save_path: Optional[str] = None) -> pd.DataFrame:
        """
        Create complete training dataset from multiple trajectories
        
        Args:
            num_trajectories: Number of trajectories to collect
            save_path: Optional path to save CSV
        
        Returns:
            DataFrame with all features and labels
        """
        all_data = []
        
        # Fetch trajectories
        trajectories = self.fetch_recent_trajectories()
        
        # Limit to requested number
        trajectories = trajectories[:num_trajectories]
        
        if len(trajectories) == 0:
            logger.warning("No trajectories found. Creating synthetic data for testing...")
            # Create multiple synthetic trajectories
            for i in range(min(num_trajectories, 5)):
                synthetic_df = self.create_synthetic_trajectory()
                # Modify each slightly for variety
                synthetic_df['latitude'] = synthetic_df['latitude'] + np.random.uniform(-0.5, 0.5)
                synthetic_df['longitude'] = synthetic_df['longitude'] + np.random.uniform(-0.5, 0.5)
                trajectories.append(synthetic_df)
        
        for i, traj in enumerate(trajectories):
            logger.info(f"Processing trajectory {i+1}/{len(trajectories)}")
            try:
                processed = self.process_trajectory(traj, generate_attacks=True)
                all_data.append(processed)
            except Exception as e:
                logger.error(f"Error processing trajectory: {e}")
                import traceback
                traceback.print_exc()
                continue
        
        if not all_data:
            logger.error("No data processed successfully")
            return pd.DataFrame()
        
        # Combine all data
        final_df = pd.concat(all_data, ignore_index=True)
        
        # Save if path provided
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            final_df.to_csv(save_path, index=False)
            logger.info(f"Saved dataset to {save_path}")
        
        logger.info(f"Dataset created: {len(final_df)} samples, "
                   f"{final_df['is_spoofed'].sum()} spoofed samples")
        
        return final_df
