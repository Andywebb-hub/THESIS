import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import time
import pandas as pd
from datetime import datetime
from data.fetch_opensky import fetch_all_states
from data.boeing_icao_prefixes import is_boeing_by_icao24

def collect_boeing_data(duration_hours=2, output_file="data/real_boeing_flights.csv"):
    all_flights = []
    start_time = datetime.now()
    fetch_interval = 60   # seconds – be kind to the API
    print(f"Collecting Boeing data for {duration_hours} hours... (fetch every {fetch_interval}s)")
    while (datetime.now() - start_time).total_seconds() < duration_hours * 3600:
        df = fetch_all_states()   # now uses authenticated endpoint
        if not df.empty:
            # Filter Boeing by ICAO24 prefix
            df_boeing = df[df["icao24"].apply(is_boeing_by_icao24)]
            if not df_boeing.empty:
                all_flights.append(df_boeing)
                print(f"Fetched {len(df_boeing)} Boeing records at {datetime.now()}")
            else:
                print(f"No Boeing aircraft at {datetime.now()}")
        else:
            print(f"Empty response at {datetime.now()}")
        time.sleep(fetch_interval)
    
    if all_flights:
        combined = pd.concat(all_flights, ignore_index=True)
        combined.to_csv(output_file, index=False)
        print(f"Saved {len(combined)} records to {output_file}")
    else:
        print("No data collected.")

if __name__ == "__main__":
    collect_boeing_data(duration_hours=0.1)   # test for 6 minutes first