"""Download NASA POWER daily weather for the 5 AgroTwin zones and save one CSV per zone into data/.
Run:  python download_data.py      (needs internet + pandas + requests)
Existing files are kept, so an interrupted download can be run again."""
import os, time
from pathlib import Path
import numpy as np, pandas as pd, requests

ZONES = {
    "zone_delta_01":  {"lat": 30.79, "lon": 31.00},   # Nile Delta (Tanta)
    "zone_giza_01":   {"lat": 30.04, "lon": 31.24},   # Greater Cairo / Giza
    "zone_fayoum_01": {"lat": 29.31, "lon": 30.84},   # Fayoum
    "zone_minya_01":  {"lat": 28.11, "lon": 30.75},   # Minya
    "zone_aswan_01":  {"lat": 24.09, "lon": 32.90},   # Aswan
}
START, END = "20000101", "20251231"
PARAMS = ["T2M", "T2M_MAX", "T2M_MIN", "RH2M", "PRECTOTCORR", "WS2M", "ALLSKY_SFC_SW_DWN", "PS"]
URL = "https://power.larc.nasa.gov/api/temporal/daily/point"

DATA = Path(__file__).resolve().parent / "data"
DATA.mkdir(exist_ok=True)
for zid, z in ZONES.items():
    path = DATA / f"{zid}.csv"
    if os.path.exists(path):
        print("skip (exists):", path); continue
    q = {"parameters": ",".join(PARAMS), "community": "AG", "longitude": z["lon"],
         "latitude": z["lat"], "start": START, "end": END, "format": "JSON"}
    for attempt in range(3):
        try:
            r = requests.get(URL, params=q, timeout=120); r.raise_for_status(); break
        except requests.RequestException as e:
            print("retry", zid, e); time.sleep(3)
    else:
        raise SystemExit(f"failed: {zid}")
    df = pd.DataFrame(r.json()["properties"]["parameter"])
    df.index = pd.to_datetime(df.index, format="%Y%m%d"); df.index.name = "timestamp"
    df = df.replace(-999, np.nan).reset_index()
    df.insert(0, "zone_id", zid); df["latitude"], df["longitude"] = z["lat"], z["lon"]
    df.to_csv(path, index=False); print("saved", path, df.shape)
