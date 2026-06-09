"""
Window-based feature engineering for ML model
Extracts rolling statistics from K_sogl and motion parameters
"""
import pandas as pd
import numpy as np
from typing import List, Dict, Optional

class FeatureExtractor:
    """
    Extracts features from ADS-B trajectory for ML classification
    """
    
    def __init__(self, window_size: int = 10):
        """
        Args:
            window_size: Size of rolling window for statistics
        """
        self.window_size = window_size
    
    def add_rolling_statistics(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add rolling statistics for K_sogl and other parameters
        
        Features added:
        - K_mean, K_std, K_min, K_max: Statistics of K_sogl in window
        - K_range: Range of K_sogl values
        - K_slope: Linear trend of K_sogl
        - K_anomaly_count: Number of low K_sogl values in window
        """
        df = df.copy()
        
        # Rolling statistics for K_sogl
        df["K_mean"] = df["K_sogl"].rolling(self.window_size, min_periods=1).mean()
        df["K_std"] = df["K_sogl"].rolling(self.window_size, min_periods=1).std().fillna(0)
        df["K_min"] = df["K_sogl"].rolling(self.window_size, min_periods=1).min()
        df["K_max"] = df["K_sogl"].rolling(self.window_size, min_periods=1).max()
        df["K_range"] = df["K_max"] - df["K_min"]
        
        # Count of low consistency values in window
        df["K_low_count"] = df["K_sogl"].rolling(self.window_size, min_periods=1).apply(
            lambda x: sum(1 for v in x if v < 0.3), raw=True
        )
        
        # Rate of change of K_sogl (first derivative)
        df["K_derivative"] = df["K_sogl"].diff() / df["time_position"].diff().dt.total_seconds()
        df["K_derivative"] = df["K_derivative"].fillna(0)
        
        return df
    
    def add_motion_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add motion-based features (acceleration, jerk, etc.)
        """
        df = df.copy()
        
        # Ensure time difference is positive
        time_diff = df["time_position"].diff().dt.total_seconds()
        time_diff = time_diff.replace(0, 0.001)  # Avoid division by zero
        
        # Acceleration (change in velocity over time)
        df["acceleration"] = df["velocity"].diff() / time_diff
        df["acceleration"] = df["acceleration"].fillna(0)
        
        # Jerk (change in acceleration)
        df["jerk"] = df["acceleration"].diff() / time_diff
        df["jerk"] = df["jerk"].fillna(0)
        
        # Vertical acceleration
        df["vertical_acceleration"] = df["vertical_rate"].diff() / time_diff
        df["vertical_acceleration"] = df["vertical_acceleration"].fillna(0)
        
        # Smoothness metrics
        df["velocity_smoothness"] = df["velocity"].rolling(3, min_periods=1).std()
        df["altitude_smoothness"] = df["baro_altitude"].rolling(3, min_periods=1).std()
        
        return df
    
    def extract_all_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Extract all features for ML model
        
        Args:
            df: DataFrame with at least: K_sogl, velocity, baro_altitude,
                vertical_rate, time_position
        
        Returns:
            DataFrame with all features added
        """
        df = self.add_rolling_statistics(df)
        df = self.add_motion_features(df)
        
        # Handle NaN values
        df = df.fillna(0)
        df = df.replace([np.inf, -np.inf], 0)
        
        return df
    
    def get_feature_columns(self) -> List[str]:
        """
        Return list of feature column names for model training
        """
        return [
            # K_sogl features
            "K_sogl", "K_mean", "K_std", "K_min", "K_max", "K_range", 
            "K_low_count", "K_derivative",
            
            # Motion features
            "velocity", "vertical_rate", "heading",
            "acceleration", "jerk", "vertical_acceleration",
            "velocity_smoothness", "altitude_smoothness"
        ]