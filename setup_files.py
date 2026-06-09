"""
Script to create all necessary Python files for the project
Run this first to set up the project structure
"""
import os

# Create directories if they don't exist
dirs = [
    'src',
    'src/data',
    'src/features',
    'src/models',
    'src/detection',
    'data/raw',
    'data/processed',
    'models',
    'tests'
]

for d in dirs:
    os.makedirs(d, exist_ok=True)
    print(f"Created directory: {d}")

# Create __init__.py files
init_files = [
    'src/__init__.py',
    'src/data/__init__.py',
    'src/features/__init__.py',
    'src/models/__init__.py',
    'src/detection/__init__.py'
]

for init_file in init_files:
    with open(init_file, 'w') as f:
        f.write('# Init file for Python package\n')
    print(f"Created: {init_file}")

# Create navigation_filter.py
nav_filter_content = '''"""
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
'''

with open('src/features/navigation_filter.py', 'w', encoding='utf-8') as f:
    f.write(nav_filter_content)
print("Created: src/features/navigation_filter.py")

# Create attack_generator.py
attack_gen_content = '''"""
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
            
            df.loc[idx, "latitude"] += lat_offset
            df.loc[idx, "longitude"] += lon_offset
            
            # Optionally also modify altitude
            if np.random.random() > 0.5:
                alt_offset = np.random.uniform(-1000, 1000)
                df.loc[idx, "baro_altitude"] += alt_offset
        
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
            df.iloc[i, df.columns.get_loc("latitude")] += lat_drift
            df.iloc[i, df.columns.get_loc("longitude")] += lon_drift
            
            # Drift in altitude too
            if np.random.random() > 0.7:
                alt_drift = np.random.normal(0, drift_rate * 100)
                df.iloc[i, df.columns.get_loc("baro_altitude")] += alt_drift
        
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
        
        if start_idx + duration_msgs > len(df):
            duration_msgs = len(df) - start_idx
        
        # Get start point
        start_lat = df.iloc[start_idx]["latitude"]
        start_lon = df.iloc[start_idx]["longitude"]
        start_alt = df.iloc[start_idx]["baro_altitude"]
        
        # Determine fake heading and speed
        heading = np.random.uniform(0, 360)
        speed = fake_speed if fake_speed else df.iloc[start_idx]["velocity"]
        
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
            df.loc[idx, "latitude"] = start_lat + delta_lat
            df.loc[idx, "longitude"] = start_lon + delta_lon
            
            # Constant altitude or slight change
            alt_change = 0 if np.random.random() > 0.3 else np.random.uniform(-50, 50) * i
            df.loc[idx, "baro_altitude"] = start_alt + alt_change
            
            # Constant speed
            df.loc[idx, "velocity"] = speed
            
            # Constant heading
            df.loc[idx, "heading"] = heading
        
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
            ghost_attack = self.ghost_flight(legitimate_df, start_idx=20)
            ghost_attack["is_spoofed"] = 1
            ghost_attack["attack_type"] = "ghost_flight"
            all_messages.append(ghost_attack)
        
        return pd.concat(all_messages, ignore_index=True)
'''

with open('src/data/attack_generator.py', 'w', encoding='utf-8') as f:
    f.write(attack_gen_content)
print("Created: src/data/attack_generator.py")

# Create opensky_client.py
opensky_content = '''"""
OpenSky Network API client for fetching ADS-B data
"""
import requests
import pandas as pd
import time
from datetime import datetime, timedelta
from typing import Optional, Tuple, List, Dict
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class OpenSkyClient:
    """Client for OpenSky Network API"""
    
    def __init__(self, username: Optional[str] = None, password: Optional[str] = None):
        """
        Initialize OpenSky client.
        Optional: add credentials for higher rate limits
        """
        self.username = username
        self.password = password
        self.base_url = "https://opensky-network.org/api"
        self.session = requests.Session()
        if username and password:
            self.session.auth = (username, password)
    
    def get_states(self, 
                   time_sec: Optional[int] = None,
                   bbox: Optional[Tuple[float, float, float, float]] = None,
                   icao24: Optional[str] = None) -> pd.DataFrame:
        """
        Get current states for all aircraft or filtered
        
        Args:
            time_sec: Unix timestamp (seconds)
            bbox: (min_lat, max_lat, min_lon, max_lon)
            icao24: Specific aircraft ICAO24 address
        
        Returns:
            DataFrame with aircraft states
        """
        url = f"{self.base_url}/states/all"
        params = {}
        
        if time_sec:
            params["time"] = time_sec
        if bbox:
            params["lamin"], params["lamax"], params["lomin"], params["lomax"] = bbox
        if icao24:
            params["icao24"] = icao24
        
        try:
            response = self.session.get(url, params=params, timeout=10)
            response.raise_for_status()
            data = response.json()
            
            if not data.get("states"):
                return pd.DataFrame()
            
            # Define columns based on OpenSky API
            columns = [
                "icao24", "callsign", "origin_country", "time_position",
                "last_contact", "longitude", "latitude", "baro_altitude",
                "on_ground", "velocity", "heading", "vertical_rate",
                "sensors", "geo_altitude", "squawk", "spi", "position_source"
            ]
            
            df = pd.DataFrame(data["states"], columns=columns)
            
            # Convert time to datetime
            df["time_position"] = pd.to_datetime(df["time_position"], unit='s')
            
            # Filter for airborne aircraft only (not on ground)
            df = df[df["on_ground"] == False]
            
            # Keep only necessary columns
            keep_cols = ["icao24", "callsign", "time_position", "latitude", 
                        "longitude", "baro_altitude", "velocity", "heading", 
                        "vertical_rate"]
            df = df[keep_cols].dropna(subset=["latitude", "longitude", "time_position"])
            
            logger.info(f"Fetched {len(df)} aircraft states")
            return df
            
        except Exception as e:
            logger.error(f"Error fetching data: {e}")
            return pd.DataFrame()
'''

with open('src/data/opensky_client.py', 'w', encoding='utf-8') as f:
    f.write(opensky_content)
print("Created: src/data/opensky_client.py")

print("\n" + "="*50)
print("All files created successfully!")
print("="*50)
print("\nNow run: python test_system.py")