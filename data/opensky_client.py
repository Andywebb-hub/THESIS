"""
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
    
    def get_trajectory(self, icao24: str, 
                      start_time: datetime, 
                      end_time: datetime) -> pd.DataFrame:
        """
        Get historical trajectory for a specific aircraft
        
        Note: This requires OpenSky's historical data access
        For demo, we'll use current states over multiple requests
        """
        # This is simplified - for full historical data, you'd need
        # to use OpenSky's Impala database or download their dataset
        logger.warning("Historical trajectory retrieval limited without Impala access")
        
        trajectories = []
        current_time = start_time
        
        while current_time < end_time:
            states = self.get_states(time_sec=int(current_time.timestamp()))
            aircraft_states = states[states["icao24"] == icao24]
            if not aircraft_states.empty:
                trajectories.append(aircraft_states)
            current_time += timedelta(minutes=1)
            time.sleep(0.5)  # Rate limiting
        
        if trajectories:
            return pd.concat(trajectories, ignore_index=True)
        return pd.DataFrame()