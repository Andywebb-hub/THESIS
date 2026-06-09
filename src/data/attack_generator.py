"""
Implementation of attacker model from thesis Section 2.3
Generates three types of spoofing attacks:
1. Random jump
2. Gradual drift
3. Ghost flight
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)

class AttackGenerator:
    """
    Generates synthetic spoofing attacks for training data
    Implements the three attack types from thesis Section 2.3
    """
    
    def __init__(self, seed: int = 42):
        np.random.seed(seed)
    
    def random_jump(self, 
                   trajectory: pd.DataFrame,
                   jump_probability: float = 0.05,
                   max_jump_km: float = 50.0) -> pd.DataFrame:
        """
        Type 1: Random jump attack
        
        From thesis: δ_attack(t_i) = C_random, where |C_random| >> 0
        
        Args:
            trajectory: Original legitimate trajectory
            jump_probability: Probability of injecting jump at each point
            max_jump_km: Maximum jump distance in km
        
        Returns:
            Attacked trajectory with random jumps
        """
        df = trajectory.copy()
        
        # Convert to float to avoid integer issues
        df['latitude'] = df['latitude'].astype(float)
        df['longitude'] = df['longitude'].astype(float)
        df['baro_altitude'] = df['baro_altitude'].astype(float)
        
        # Convert km to degrees (approximately)
        jump_deg = max_jump_km / 111.0
        
        attack_indices = np.random.choice(
            df.index, 
            size=int(len(df) * jump_probability),
            replace=False
        )
        
        for idx in attack_indices:
            # Random offset
            lat_offset = np.random.uniform(-jump_deg, jump_deg)
            lon_offset = np.random.uniform(-jump_deg, jump_deg)
            
            df.loc[idx, "latitude"] = float(df.loc[idx, "latitude"] + lat_offset)
            df.loc[idx, "longitude"] = float(df.loc[idx, "longitude"] + lon_offset)
            
            # Optionally also modify altitude
            if np.random.random() > 0.5:
                alt_offset = np.random.uniform(-1000, 1000)
                df.loc[idx, "baro_altitude"] = float(df.loc[idx, "baro_altitude"] + alt_offset)
        
        logger.info(f"Random jump attack: modified {len(attack_indices)} messages")
        return df
    
    def gradual_drift(self,
                     trajectory: pd.DataFrame,
                     drift_rate: float = 0.0005,
                     start_after: int = 10) -> pd.DataFrame:
        """
        Type 2: Gradual drift attack
        
        From thesis: δ_attack(t_i) = δ_attack(t_i-1) + Δδ(t_i)
        Accumulating small errors that stay within physical limits
        
        Args:
            trajectory: Original legitimate trajectory
            drift_rate: Rate of drift per message (degrees)
            start_after: Start drift after this many messages
        
        Returns:
            Attacked trajectory with gradual position drift
        """
        df = trajectory.copy()
        
        # Convert to float to avoid integer issues
        df['latitude'] = df['latitude'].astype(float)
        df['longitude'] = df['longitude'].astype(float)
        df['baro_altitude'] = df['baro_altitude'].astype(float)
        
        if len(df) <= start_after:
            return df
        
        # Initialize drift
        lat_drift = 0.0
        lon_drift = 0.0
        
        for i in range(start_after, len(df)):
            # Add small increment each step
            lat_drift += np.random.normal(0, drift_rate)
            lon_drift += np.random.normal(0, drift_rate)
            
            # Apply accumulated drift
            df.iloc[i, df.columns.get_loc("latitude")] = float(df.iloc[i, df.columns.get_loc("latitude")] + lat_drift)
            df.iloc[i, df.columns.get_loc("longitude")] = float(df.iloc[i, df.columns.get_loc("longitude")] + lon_drift)
            
            # Drift in altitude too
            if np.random.random() > 0.7:
                alt_drift = np.random.normal(0, drift_rate * 100)
                df.iloc[i, df.columns.get_loc("baro_altitude")] = float(df.iloc[i, df.columns.get_loc("baro_altitude")] + alt_drift)
        
        logger.info(f"Gradual drift attack: started at message {start_after}, "
                   f"final drift: lat={lat_drift:.4f}°, lon={lon_drift:.4f}°")
        return df
    
    def ghost_flight(self,
                    trajectory: pd.DataFrame,
                    start_idx: int,
                    duration_msgs: int = 20,
                    fake_speed: Optional[float] = None) -> pd.DataFrame:
        """
        Type 3: Ghost flight attack
        
        Generates completely synthetic trajectory for a segment
        
        Args:
            trajectory: Original trajectory (used only for ICAO and start point)
            start_idx: Index where ghost flight begins
            duration_msgs: Number of messages for ghost flight
            fake_speed: Speed for ghost flight (m/s), uses original if None
        
        Returns:
            Attacked trajectory with synthetic segment
        """
        df = trajectory.copy()
        
        # Convert to float to avoid integer issues
        df['latitude'] = df['latitude'].astype(float)
        df['longitude'] = df['longitude'].astype(float)
        df['baro_altitude'] = df['baro_altitude'].astype(float)
        df['velocity'] = df['velocity'].astype(float)
        df['heading'] = df['heading'].astype(float)
        
        if start_idx + duration_msgs > len(df):
            duration_msgs = len(df) - start_idx
        
        # Get start point
        start_lat = float(df.iloc[start_idx]["latitude"])
        start_lon = float(df.iloc[start_idx]["longitude"])
        start_alt = float(df.iloc[start_idx]["baro_altitude"])
        
        # Determine fake heading and speed
        heading = np.random.uniform(0, 360)
        speed = fake_speed if fake_speed else float(df.iloc[start_idx]["velocity"])
        
        if np.isnan(speed):
            speed = 250.0  # Default ~900 km/h
        
        # Time between messages (assuming 5 seconds typical)
        dt = 5.0
        
        # Generate synthetic positions
        for i in range(duration_msgs):
            idx = start_idx + i
            if idx >= len(df):
                break
            
            # Distance traveled
            distance = speed * dt * i
            
            # Convert heading to radians
            heading_rad = np.radians(heading)
            
            # Approximate displacement in degrees
            delta_lat = (distance * np.cos(heading_rad)) / 111111.0
            delta_lon = (distance * np.sin(heading_rad)) / (111111.0 * np.cos(np.radians(start_lat)))
            
            # Set new position
            df.loc[idx, "latitude"] = float(start_lat + delta_lat)
            df.loc[idx, "longitude"] = float(start_lon + delta_lon)
            
            # Constant altitude or slight change
            alt_change = 0 if np.random.random() > 0.3 else np.random.uniform(-50, 50) * i
            df.loc[idx, "baro_altitude"] = float(start_alt + alt_change)
            
            # Constant speed
            df.loc[idx, "velocity"] = float(speed)
            
            # Constant heading
            df.loc[idx, "heading"] = float(heading)
        
        logger.info(f"Ghost flight attack: inserted {duration_msgs} synthetic messages "
                   f"starting at index {start_idx}")
        return df
    
    def generate_labeled_dataset(self, 
                                legitimate_df: pd.DataFrame,
                                attack_types: List[str] = ["random", "drift", "ghost"]) -> pd.DataFrame:
        """
        Generate complete labeled dataset with multiple attack types
        
        Args:
            legitimate_df: Original legitimate trajectory
            attack_types: List of attacks to generate
        
        Returns:
            DataFrame with all messages and 'is_spoofed' label
        """
        all_messages = []
        
        # Convert to float for all numeric columns
        legitimate_df = legitimate_df.copy()
        for col in ['latitude', 'longitude', 'baro_altitude', 'velocity', 'heading', 'vertical_rate']:
            if col in legitimate_df.columns:
                legitimate_df[col] = legitimate_df[col].astype(float)
        
        # Add legitimate messages with label 0
        legit_copy = legitimate_df.copy()
        legit_copy["is_spoofed"] = 0
        legit_copy["attack_type"] = "legitimate"
        all_messages.append(legit_copy)
        
        # Generate each attack type
        if "random" in attack_types:
            random_attack = self.random_jump(legitimate_df)
            random_attack["is_spoofed"] = 1
            random_attack["attack_type"] = "random_jump"
            all_messages.append(random_attack)
        
        if "drift" in attack_types:
            drift_attack = self.gradual_drift(legitimate_df)
            drift_attack["is_spoofed"] = 1
            drift_attack["attack_type"] = "gradual_drift"
            all_messages.append(drift_attack)
        
        if "ghost" in attack_types:
            ghost_attack = self.ghost_flight(legitimate_df, start_idx=min(20, len(legitimate_df)//2), duration_msgs=min(20, len(legitimate_df)//4))
            ghost_attack["is_spoofed"] = 1
            ghost_attack["attack_type"] = "ghost_flight"
            all_messages.append(ghost_attack)
        
        return pd.concat(all_messages, ignore_index=True)
