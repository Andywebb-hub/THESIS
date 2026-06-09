import requests

url = "https://opensky-network.org/aircraft-database/export"
params = {"type": "csv"}
resp = requests.get(url, params=params, stream=True)

with open("data/aircraft_db.csv", "wb") as f:
    for chunk in resp.iter_content(chunk_size=8192):
        f.write(chunk)

print("Database downloaded to data/aircraft_db.csv")