import requests
import base64
import time
import pandas as pd
from datetime import datetime

# Your credentials
CLIENT_ID = "anderson_1994-api-client"
CLIENT_SECRET = "MRA2rd5Kzx4lDvlu67YrcgG7LZJb2Dre"

def get_access_token():
    """Obtain OAuth2 token using client credentials."""
    auth_url = "https://opensky-network.org/api/oauth/token"
    auth_str = f"{CLIENT_ID}:{CLIENT_SECRET}"
    auth_bytes = auth_str.encode('ascii')
    b64_auth = base64.b64encode(auth_bytes).decode('ascii')
    headers = {"Authorization": f"Basic {b64_auth}"}
    data = {"grant_type": "client_credentials"}
    try:
        response = requests.post(auth_url, headers=headers, data=data, timeout=10)
        if response.status_code == 200:
            return response.json().get("access_token")
        else:
            print(f"Token request failed: {response.status_code} {response.text}")
            return None
    except Exception as e:
        print(f"Token error: {e}")
        return None

def process_states_data(data):
    """Convert OpenSky states JSON to DataFrame."""
    states = data.get("states", [])
    all_states = []
    for s in states:
        if s[5] is None or s[6] is None:
            continue
        all_states.append({
            "icao24": s[0],
            "time_position": s[3],
            "latitude": s[6],
            "longitude": s[5],
            "baro_altitude": s[7],
            "on_ground": s[8],
            "velocity": s[9],
            "heading": s[10],
            "vertical_rate": s[11]
        })
    df = pd.DataFrame(all_states)
    if not df.empty:
        df["time_position"] = pd.to_datetime(df["time_position"], unit='s')
        df.sort_values(["icao24", "time_position"], inplace=True)
    return df

def fetch_all_states_auth():
    """Authenticated fetch with higher rate limits."""
    token = get_access_token()
    if not token:
        print("Authentication failed, falling back to public endpoint.")
        return fetch_all_states_public()
    url = "https://opensky-network.org/api/states/all"
    headers = {"Authorization": f"Bearer {token}"}
    try:
        response = requests.get(url, headers=headers, timeout=10)
        if response.status_code == 200:
            return process_states_data(response.json())
        else:
            print(f"Authenticated request failed with {response.status_code}, falling back.")
            return fetch_all_states_public()
    except Exception as e:
        print(f"Error: {e}, falling back.")
        return fetch_all_states_public()

def fetch_all_states_public(retries=3, delay=5):
    """Public endpoint with rate limit handling (exponential backoff)."""
    url = "https://opensky-network.org/api/states/all"
    for attempt in range(retries):
        try:
            response = requests.get(url, timeout=10)
            if response.status_code == 200:
                return process_states_data(response.json())
            elif response.status_code == 429:
                wait = delay * (2 ** attempt)
                print(f"Rate limited (429). Waiting {wait}s...")
                time.sleep(wait)
                continue
            else:
                print(f"Status {response.status_code}, attempt {attempt+1}")
        except Exception as e:
            print(f"Attempt {attempt+1} failed: {e}")
        if attempt < retries - 1:
            time.sleep(delay)
    print("All retries failed.")
    return pd.DataFrame()

# Main function: try auth, fallback to public
def fetch_all_states():
    return fetch_all_states_auth()