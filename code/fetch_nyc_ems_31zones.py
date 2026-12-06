#!/usr/bin/env python3
"""
Fetch 2021-2024 NYC Official FDNY EMS Incident Dispatch Data (6.32M+ incidents)
aggregated on Socrata servers into 30-minute counts across all 31 official
FDNY EMS dispatch areas (B1-B5, K1-K7, M1-M9, Q1-Q7, S1-S3).

Zero third-party dependencies (stdlib + curl). Outputs:
  - nyc_ems_31zones_30m_counts.bin  (float32 array shape [T, 31], little-endian)
  - nyc_ems_31zones_30m_meta.json   (timestamps, zone names, coords, travel_min, stats)
"""
import csv
import io
import json
import math
import struct
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path

BASE_URL = "https://data.cityofnewyork.us/resource/76xm-jjuj.csv"

# All 31 official FDNY EMS Dispatch Areas with geographic centroids (lat, lon)
# Ordered by borough: Bronx (B1-B5), Brooklyn (K1-K7), Manhattan (M1-M9), Queens (Q1-Q7), Staten Island (S1-S3)
ZONES = [
    ("B1", "Bronx_South_MottHaven",      40.8116, -73.9182),
    ("B2", "Bronx_Central_Concourse",    40.8405, -73.9102),
    ("B3", "Bronx_East_Soundview",       40.8290, -73.8650),
    ("B4", "Bronx_NorthEast_Pelham",     40.8755, -73.8475),
    ("B5", "Bronx_NorthWest_Fordham",    40.8720, -73.8980),
    ("K1", "Brooklyn_South_ConeyIsland", 40.5850, -73.9600),
    ("K2", "Brooklyn_Flatbush_Midwood",  40.6320, -73.9490),
    ("K3", "Brooklyn_EastNewYork",       40.6650, -73.8820),
    ("K4", "Brooklyn_CrownHeights_Brownsville", 40.6690, -73.9280),
    ("K5", "Brooklyn_BedStuy_Bushwick",  40.6920, -73.9250),
    ("K6", "Brooklyn_Downtown_ParkSlope",40.6840, -73.9820),
    ("K7", "Brooklyn_Williamsburg_Greenpoint", 40.7140, -73.9510),
    ("M1", "Manhattan_Lower_FiDi",       40.7130, -74.0060),
    ("M2", "Manhattan_MidtownSouth_LES", 40.7310, -73.9910),
    ("M3", "Manhattan_MidtownWest",      40.7550, -73.9910),
    ("M4", "Manhattan_MidtownEast",      40.7550, -73.9710),
    ("M5", "Manhattan_UpperWestSide",    40.7850, -73.9750),
    ("M6", "Manhattan_UpperEastSide",    40.7740, -73.9560),
    ("M7", "Manhattan_CentralHarlem",    40.8110, -73.9460),
    ("M8", "Manhattan_EastHarlem",       40.7960, -73.9410),
    ("M9", "Manhattan_WashingtonHeights",40.8480, -73.9380),
    ("Q1", "Queens_Rockaways",           40.5920, -73.8020),
    ("Q2", "Queens_Jamaica_SouthEast",   40.6980, -73.7920),
    ("Q3", "Queens_OzonePark_Woodhaven", 40.6820, -73.8450),
    ("Q4", "Queens_Flushing_NorthEast",  40.7590, -73.8160),
    ("Q5", "Queens_ForestHills_RegoPark",40.7220, -73.8460),
    ("Q6", "Queens_Elmhurst_Corona",     40.7440, -73.8760),
    ("Q7", "Queens_Astoria_LIC",         40.7640, -73.9230),
    ("S1", "StatenIsland_NorthShore",    40.6320, -74.1150),
    ("S2", "StatenIsland_MidIsland",     40.5850, -74.1480),
    ("S3", "StatenIsland_SouthShore",    40.5320, -74.2020),
]

ZONE_IDX = {z[0]: i for i, z in enumerate(ZONES)}


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def fetch_month(year, month):
    start = f"{year:04d}-{month:02d}-01T00:00:00"
    if month == 12:
        end = f"{year + 1:04d}-01-01T00:00:00"
    else:
        end = f"{year:04d}-{month + 1:02d}-01T00:00:00"

    select = (
        "date_trunc_ymd(incident_datetime) as d, "
        "date_extract_hh(incident_datetime) as h, "
        "case(date_extract_mm(incident_datetime) < 30, 0, true, 1) as half, "
        "incident_dispatch_area as z, "
        "count(*) as cnt"
    )
    where = f"incident_datetime >= '{start}' AND incident_datetime < '{end}'"

    cmd = [
        "curl", "-skG", "--retry", "3", "--retry-delay", "2", "--max-time", "90",
        BASE_URL,
        "--data-urlencode", f"$select={select}",
        "--data-urlencode", f"$where={where}",
        "--data-urlencode", "$group=d, h, half, z",
        "--data-urlencode", "$limit=60000",
    ]
    for attempt in range(3):
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode == 0 and proc.stdout.startswith('"d","h"'):
            rows = []
            reader = csv.DictReader(io.StringIO(proc.stdout))
            for r in reader:
                z = r["z"]
                if z not in ZONE_IDX:
                    continue
                d_str = r["d"][:10]
                h = int(r["h"])
                half = int(r["half"])
                cnt = int(r["cnt"])
                rows.append((d_str, h, half, ZONE_IDX[z], cnt))
            return (year, month, rows)
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Failed fetching {year}-{month:02d}: rc={proc.returncode} err={proc.stderr[:200]}")


def main():
    out_dir = Path("/Users/aoxiang/Desktop/智能交通调度/PulseDispatch/data/nyc_ems")
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    start_dt = datetime(2021, 1, 1, 0, 0)
    end_dt = datetime(2025, 1, 1, 0, 0)
    total_steps = int((end_dt - start_dt).total_seconds() // 1800)  # 70,128
    n_zones = len(ZONES)
    print(f"[NYC EMS] Fetching 2021-2024 (T={total_steps}, N={n_zones} official dispatch areas)...", flush=True)

    # Pre-allocate flat array [T * N]
    counts = [0.0] * (total_steps * n_zones)
    date_to_day_idx = {}
    cur = start_dt
    for day_i in range(total_steps // 48):
        date_to_day_idx[cur.strftime("%Y-%m-%d")] = day_i
        cur += timedelta(days=1)

    months = [(y, m) for y in range(2021, 2025) for m in range(1, 13)]
    total_events = 0
    done = 0

    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(fetch_month, y, m): (y, m) for y, m in months}
        for fut in as_completed(futs):
            y, m, rows = fut.result()
            m_sum = 0
            for d_str, h, half, zi, cnt in rows:
                day_i = date_to_day_idx.get(d_str)
                if day_i is None:
                    continue
                t_idx = day_i * 48 + h * 2 + half
                counts[t_idx * n_zones + zi] += float(cnt)
                m_sum += cnt
            total_events += m_sum
            done += 1
            if done % 8 == 0 or done == len(months):
                print(f"  [{done:2d}/{len(months)}] {y}-{m:02d}: {m_sum:,} events | cumulative={total_events:,} ({time.time()-t0:.1f}s)", flush=True)

    # Write raw float32 binary
    bin_path = out_dir / "nyc_ems_31zones_30m_counts.bin"
    with open(bin_path, "wb") as f:
        f.write(struct.pack(f"<{len(counts)}f", *counts))

    # Build geographic travel time matrix (minutes): NYC urban EMS speed ~22 km/h, road detour 1.35x, intra-zone ~4.5 min
    travel_min = []
    for i in range(n_zones):
        row = []
        for j in range(n_zones):
            if i == j:
                row.append(4.5)
            else:
                km = haversine_km(ZONES[i][2], ZONES[i][3], ZONES[j][2], ZONES[j][3])
                # Urban road detour 1.35x, avg ambulance speed 24 km/h + 2.0 min dispatch/turnout
                mins = round(2.0 + (km * 1.35) / 24.0 * 60.0, 2)
                row.append(mins)
        travel_min.append(row)

    # Per-year & per-zone totals
    year_totals = {}
    for y in range(2021, 2025):
        s_day = date_to_day_idx[f"{y}-01-01"]
        e_day = date_to_day_idx.get(f"{y+1}-01-01", total_steps // 48)
        s_val = sum(counts[s_day * 48 * n_zones : e_day * 48 * n_zones])
        year_totals[str(y)] = int(s_val)

    zone_totals = {}
    for zi, z in enumerate(ZONES):
        z_sum = sum(counts[t * n_zones + zi] for t in range(total_steps))
        zone_totals[f"{z[0]}_{z[1]}"] = int(z_sum)

    meta = {
        "dataset": "NYC FDNY EMS Incident Dispatch Data (2021-2024)",
        "source_url": "https://data.cityofnewyork.us/resource/76xm-jjuj",
        "start_iso": "2021-01-01T00:00:00",
        "step_minutes": 30,
        "T": total_steps,
        "N": n_zones,
        "total_events": int(total_events),
        "year_totals": year_totals,
        "zones": [f"{z[0]}_{z[1]}" for z in ZONES],
        "zone_codes": [z[0] for z in ZONES],
        "coords": [[z[2], z[3]] for z in ZONES],
        "travel_min": travel_min,
        "zone_totals": zone_totals,
    }
    meta_path = out_dir / "nyc_ems_31zones_30m_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[DONE] Saved {bin_path.name} ({bin_path.stat().st_size/1e6:.2f} MB) + meta | Total events={total_events:,} | Years={year_totals} | Elapsed={time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
