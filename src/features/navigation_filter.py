"""
Navigation Filter implementation from thesis
Computes Consistency Coefficient K_sogl based on physical invariants
"""
import numpy as np
import pandas as pd
from geopy.distance import geodesic
from typing import Dict, Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class NavigationFilter:
    """
    Implements the Navigation Filter from the thesis.
    Computes K_sogl (Consistency Coefficient) for ADS-B messages.
    """
    
    def __init__(self, aircraft_type: str = "B737-800"):
        """
        Initialize filter with aircraft-specific physical limits
        
        From thesis Section 2.1:
        - V_max: Maximum ground speed (300 m/s for B737-800)
        - a_max: Maximum longitudinal acceleration (3 m/s²)
        - Vz_max: Maximum vertical speed (30 m/s)
        """
        self.aircraft_type = aircraft_type
        
        # Physical limits for B737-800 (from thesis)
        self.limits = {
            "B737-800": {
                "V_max": 300.0,      # m/s (1080 km/h)
                "a_max": 3.0,        # m/s² (0.3g)
                "Vz_max": 30.0,      # m/s
                "omega_max": 5.0     # deg/s (turn rate)
            }
        }
        
        self.V_max = self.limits[aircraft_type]["V_max"]
        self.a_max = self.limits[aircraft_type]["a_max"]
        self.Vz_max = self.limits[aircraft_type]["Vz_max"]
        self.omega_max = self.limits[aircraft_type]["omega_max"]
        
        # Weights for coefficient calculation (from thesis)
        self.weights = {
            "velocity": 0.4,    # ω₁
            "acceleration": 0.4, # ω₂
            "vertical": 0.2      # ω₃
        }
    
    def compute_distance(self, lat1: float, lon1: float, 
                        lat2: float, lon2: float) -> float:
        """
        Compute great-circle distance between two points
        
        Args:
            lat1, lon1: First point coordinates
            lat2, lon2: Second point coordinates
        
        Returns:
            Distance in meters
        """
        return geodesic((lat1, lon1), (lat2, lon2)).meters
    
    def compute_subcoefficient_velocity(self, V_calc: float) -> float:
        """
        Compute velocity sub-coefficient k_v
        
        From thesis: k_v = max(0, 1 - V_calc/V_max)
        """
        return max(0.0, 1.0 - (V_calc / self.V_max))
    
    def compute_subcoefficient_acceleration(self, a_calc: float) -> float:
        """
        Compute acceleration sub-coefficient k_a
        
        From thesis: k_a = max(0, 1 - a_calc/a_max)
        """
        return max(0.0, 1.0 - (a_calc / self.a_max))
    
    def compute_subcoefficient_vertical(self, Vz_calc: float) -> float:
        """
        Compute vertical speed sub-coefficient k_z
        
        From thesis: k_z = max(0, 1 - Vz_calc/Vz_max)
        """
        return max(0.0, 1.0 - (Vz_calc / self.Vz_max))
    
    def compute_consistency_coefficient(self, 
                                       prev_msg: Dict,
                                       curr_msg: Dict) -> float:
        """
        Compute K_sogl - the main consistency coefficient
        
        From thesis Section 2.4:
        K_sogl = ω₁·k_v + ω₂·k_a + ω₃·k_z
        
        Args:
            prev_msg: Previous message with keys: lat, lon, alt, vel, time
            curr_msg: Current message with same keys
        
        Returns:
            K_sogl in range [0, 1], where 1 = perfectly consistent
        """
        # Time difference
        dt = (curr_msg["time"] - prev_msg["time"]).total_seconds()
        
        if dt <= 0:
            logger.warning(f"Invalid time difference: {dt}")
            return 1.0
        
        # 1. Calculate actual distance and ground speed
        delta_D = self.compute_distance(
            prev_msg["lat"], prev_msg["lon"],
            curr_msg["lat"], curr_msg["lon"]
        )
        V_calc = delta_D / dt
        
        # 2. Calculate acceleration
        a_calc = abs(curr_msg["vel"] - prev_msg["vel"]) / dt
        
        # 3. Calculate vertical speed
        Vz_calc = abs(curr_msg["alt"] - prev_msg["alt"]) / dt
        
        # 4. Compute sub-coefficients
        k_v = self.compute_subcoefficient_velocity(V_calc)
        k_a = self.compute_subcoefficient_acceleration(a_calc)
        k_z = self.compute_subcoefficient_vertical(Vz_calc)
        
        # 5. Calculate weighted sum
        K_sogl = (self.weights["velocity"] * k_v +
                 self.weights["acceleration"] * k_a +
                 self.weights["vertical"] * k_z)
        
        # Log anomalies
        if K_sogl < 0.5:
            logger.debug(f"Low consistency: K={K_sogl:.3f}, "
                        f"V={V_calc:.1f}m/s, a={a_calc:.2f}m/s², Vz={Vz_calc:.1f}m/s")
        
        return K_sogl
    
    def process_trajectory(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Process entire trajectory and add K_sogl column
        
        Args:
            df: DataFrame with columns: latitude, longitude, baro_altitude,
                velocity, time_position
        
        Returns:
            DataFrame with added 'K_sogl' column
        """
        if len(df) < 2:
            df["K_sogl"] = 1.0
            return df
        
        K_sogl_values = [1.0]  # First message has no previous
        
        for i in range(1, len(df)):
            prev_msg = {
                "lat": df.iloc[i-1]["latitude"],
                "lon": df.iloc[i-1]["longitude"],
                "alt": df.iloc[i-1]["baro_altitude"],
                "vel": df.iloc[i-1]["velocity"],
                "time": df.iloc[i-1]["time_position"]
            }
            curr_msg = {
                "lat": df.iloc[i]["latitude"],
                "lon": df.iloc[i]["longitude"],
                "alt": df.iloc[i]["baro_altitude"],
                "vel": df.iloc[i]["velocity"],
                "time": df.iloc[i]["time_position"]
            }
            
            K = self.compute_consistency_coefficient(prev_msg, curr_msg)
            K_sogl_values.append(K)
        
        df["K_sogl"] = K_sogl_values
        return df
