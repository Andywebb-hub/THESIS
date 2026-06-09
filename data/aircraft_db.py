import requests

CLIENT_ID = "anderson_1994-api-client"
CLIENT_SECRET = "MRA2rd5Kzx4lDvlu67YrcgG7LZJb2Dre"
TOKEN_URL = "https://opensky-network.org/api/oauth/token"
AIRCRAFT_URL = "https://opensky-network.org/api/aircraft"

aircraft_cache = {}

def get_access_token():
    response = requests.post(TOKEN_URL, data={
        "client_id": CLIENT_ID,
        "client_secret": CLIENT_SECRET,
        "grant_type": "client_credentials"
    })
    if response.status_code == 200:
        return response.json().get("access_token")
    else:
        print("Failed to get token:", response.text)
        return None

def get_aircraft_type(icao24, token):
    headers = {"Authorization": f"Bearer {token}"}
    params = {"icao24": icao24}
    response = requests.get(AIRCRAFT_URL, headers=headers, params=params)
    if response.status_code == 200:
        data = response.json()
        if data:
            return data[0].get("type")
    else:
        pass
    return None

def is_boeing(icao24, token):
    if icao24 in aircraft_cache:
        return aircraft_cache[icao24]
    a_type = get_aircraft_type(icao24, token)
    if a_type and "Boeing" in a_type:
        aircraft_cache[icao24] = True
        return True
    aircraft_cache[icao24] = False
    return False