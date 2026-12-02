#!/usr/bin/env python3
"""
Build Twin-Cities (Taipei + New Taipei) 8-Zone 1h & 30m .npz datasets
from tw_nationwide_accidents/raw/y2021..y2024.
"""
import csv, datetime, glob, json, math, os, re
from collections import defaultdict
import numpy as np


def main():
    base = "/Users/aoxiang/Desktop/智能交通调度/系统归档_SF8大区_20261201"
    raw_root = os.path.join(base, "data", "tw_nationwide_accidents", "raw")
    out_dir = os.path.join(base, "code", "tw_8zones_data")
    os.makedirs(out_dir, exist_ok=True)

    years = [2021, 2022, 2023, 2024]
    t0 = datetime.datetime(2021, 1, 1, 0, 0, 0)
    t_end = datetime.datetime(2025, 1, 1, 0, 0, 0)
    total_hours = int((t_end - t0).total_seconds() // 3600)  # 35064
    total_30m = total_hours * 2  # 70128

    by_dist = defaultdict(list)
    stats = {"rows_scanned": 0, "seq1_shuangbei": 0, "bad_coord": 0, "bad_time": 0, "taipei": 0, "new_taipei": 0}

    for yr in years:
        y_dir = os.path.join(raw_root, f"y{yr}")
        files = sorted(glob.glob(os.path.join(y_dir, "*.csv")))
        print(f"[Parse] y{yr}: {len(files)} CSV files ...", flush=True)
        for fp in files:
            with open(fp, "r", encoding="utf-8-sig", errors="ignore") as f:
                for row in csv.DictReader(f):
                    stats["rows_scanned"] += 1
                    if str(row.get("當事者順位", "")).strip() != "1":
                        continue
                    loc = str(row.get("發生地點", "")).strip().replace("台", "臺")
                    if loc.startswith("臺北市"):
                        city = "臺北市"
                    elif loc.startswith("新北市"):
                        city = "新北市"
                    else:
                        continue

                    try:
                        lon = float(row.get("經度", ""))
                        lat = float(row.get("緯度", ""))
                    except (ValueError, TypeError):
                        stats["bad_coord"] += 1
                        continue
                    # Greater Taipei / New Taipei WGS84 bounding box
                    if not (24.65 <= lat <= 25.35 and 121.25 <= lon <= 122.05):
                        stats["bad_coord"] += 1
                        continue

                    d_s = str(row.get("發生日期", "")).strip()
                    t_s = str(row.get("發生時間", "")).strip().zfill(6)
                    if len(d_s) != 8 or not d_s.isdigit():
                        stats["bad_time"] += 1
                        continue
                    try:
                        dt = datetime.datetime(
                            int(d_s[:4]), int(d_s[4:6]), int(d_s[6:8]),
                            min(int(t_s[:2]), 23), min(int(t_s[2:4]), 59), min(int(t_s[4:6]), 59)
                        )
                    except ValueError:
                        stats["bad_time"] += 1
                        continue

                    m = re.match(r"^(?:臺北市|新北市)(.{1,4}?[區鄉鎮市])", loc)
                    dist_name = f"{city[:2]}_{m.group(1)}" if m else f"{city[:2]}_其他"

                    stats["seq1_shuangbei"] += 1
                    if city == "臺北市":
                        stats["taipei"] += 1
                    else:
                        stats["new_taipei"] += 1
                    by_dist[dist_name].append((dt, lat, lon))

    print(f"[Stats] {stats}", flush=True)
    nodes = sorted([k for k, v in by_dist.items() if len(v) >= 50])
    N_sub = len(nodes)
    print(f"[Sub-districts] {N_sub} districts kept (>=50 events)", flush=True)

    centroids = np.zeros((N_sub, 2), dtype=np.float32)
    counts_1h = np.zeros((total_hours, N_sub), dtype=np.float32)
    for i, name in enumerate(nodes):
        pts = by_dist[name]
        centroids[i, 0] = np.mean([p[1] for p in pts])
        centroids[i, 1] = np.mean([p[2] for p in pts])
        for dt, _, _ in pts:
            h_idx = int((dt - t0).total_seconds() // 3600)
            if 0 <= h_idx < total_hours:
                counts_1h[h_idx, i] += 1.0

    cal_1h = np.zeros((total_hours + 192, 2), dtype=np.int64)
    for t in range(total_hours + 192):
        dt = t0 + datetime.timedelta(hours=t)
        cal_1h[t, 0] = dt.hour * 60
        cal_1h[t, 1] = dt.weekday() + 1

    unified_path = os.path.join(out_dir, "tw_双北_unified_1h.npz")
    np.savez_compressed(unified_path, counts=counts_1h, cal_ext=cal_1h, centroids=centroids, nodes=np.array(nodes))

    # Volume-weighted K-Means clustering (8 balanced spatial dispatch zones)
    G = 8
    tr_vol = np.maximum(counts_1h[:17520].mean(0), 1e-6)
    rng_km = np.random.default_rng(2026)
    best_assign, best_inertia = None, 1e18
    for _ in range(30):
        # Weighted k-means++ init
        c_list = [centroids[int(rng_km.choice(N_sub, p=tr_vol / tr_vol.sum()))]]
        for _ in range(G - 1):
            d2 = np.min([((centroids - c) ** 2).sum(1) for c in c_list], axis=0)
            probs = (d2 * tr_vol)
            probs = probs / max(probs.sum(), 1e-12)
            c_list.append(centroids[int(rng_km.choice(N_sub, p=probs))])
        centers = np.array(c_list)
        for _ in range(40):
            assign = np.argmin(((centroids[:, None, :] - centers[None, :, :]) ** 2).sum(2), axis=1)
            new_centers = centers.copy()
            for z in range(G):
                m = np.where(assign == z)[0]
                if len(m) > 0:
                    w = tr_vol[m]
                    new_centers[z] = (centroids[m] * w[:, None]).sum(0) / w.sum()
            if np.allclose(new_centers, centers, atol=1e-6):
                break
            centers = new_centers
        inertia = float(np.sum(tr_vol * np.min(((centroids[:, None, :] - centers[None, :, :]) ** 2).sum(2), axis=1)))
        if inertia < best_inertia:
            best_inertia = inertia
            best_assign = assign.copy()
    assign = best_assign

    zone_cen = np.zeros((G, 2), dtype=np.float32)
    zone_intra_km = np.zeros(G, dtype=np.float32)
    zone_names = []
    cos_lat = math.cos(math.radians(25.03))
    dist_to_zone = {}

    for z in range(G):
        members = np.where(assign == z)[0]
        w = np.maximum(tr_vol[members], 1e-6)
        zone_cen[z] = (centroids[members] * w[:, None]).sum(0) / w.sum()
        dlat = (centroids[members, 0] - zone_cen[z, 0]) * 111.0
        dlon = (centroids[members, 1] - zone_cen[z, 1]) * 111.0 * cos_lat
        dkm = np.sqrt(dlat ** 2 + dlon ** 2)
        zone_intra_km[z] = max(1.5, float((dkm * w).sum() / w.sum()) + 1.0)
        top_nb = members[np.argmax(tr_vol[members])]
        zone_names.append(f"Zone{z}_{nodes[top_nb]}")
        for m_idx in members:
            dist_to_zone[nodes[m_idx]] = z

    dlat = (zone_cen[:, None, 0] - zone_cen[None, :, 0]) * 111.0
    dlon = (zone_cen[:, None, 1] - zone_cen[None, :, 1]) * 111.0 * cos_lat
    dist_km = np.sqrt(dlat ** 2 + dlon ** 2).astype(np.float32)
    for z in range(G):
        dist_km[z, z] = zone_intra_km[z]

    sigma = float(np.median(dist_km[dist_km > 0]))
    W = np.exp(-(dist_km ** 2) / (2.0 * (0.5 * sigma) ** 2))
    dinv = 1.0 / np.sqrt(np.maximum(W.sum(1), 1e-6))
    adj = (dinv[:, None] * W * dinv[None, :]).astype(np.float32)

    counts_30m = np.zeros((total_30m, G), dtype=np.float32)
    for dname, z in dist_to_zone.items():
        for dt, _, _ in by_dist[dname]:
            step = int((dt - t0).total_seconds() // 1800)
            if 0 <= step < total_30m:
                counts_30m[step, z] += 1.0

    cal_30m = np.zeros((total_30m + 192, 2), dtype=np.int64)
    for t in range(total_30m + 192):
        dt = t0 + datetime.timedelta(minutes=30 * t)
        cal_30m[t, 0] = dt.hour * 2 + (dt.minute // 30)
        cal_30m[t, 1] = dt.weekday()

    splits = json.dumps({
        "train": [0, 35040],
        "val_model": [35040, 43800],
        "val_ppo": [35040, 52560],
        "test": [52560, 70128],
    })

    ppo_npz_path = os.path.join(out_dir, "tw_双北_8zones_30m.npz")
    np.savez_compressed(
        ppo_npz_path,
        counts=counts_30m,
        cal_ext=cal_30m,
        dist_km=dist_km,
        adj=adj,
        splits=splits,
        zone_names=np.array(zone_names),
        zone_centroids=zone_cen,
    )

    c2h = counts_30m.reshape(17532, 4, 8).sum(1)
    summary = {
        "scope": "雙北（臺北市 + 新北市）",
        "years": [2021, 2024],
        "stats": stats,
        "sub_districts": N_sub,
        "zone_names": zone_names,
        "district_to_zone": dist_to_zone,
        "dist_km_diag": [round(float(x), 2) for x in np.diag(dist_km)],
        "dist_km_offdiag_minmax": [round(float(dist_km[dist_km > 0].min()), 2), round(float(dist_km.max()), 2)],
        "total_30m_events": int(counts_30m.sum()),
        "mean_30m_per_zone": round(float(counts_30m.mean()), 4),
        "zero_rate_30m_pct": round(float((counts_30m == 0).mean() * 100), 2),
        "zero_rate_2h_pct": round(float((c2h == 0).mean() * 100), 2),
    }
    with open(os.path.join(out_dir, "tw_双北_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n=== Twin-Cities 8-Zone Build Complete ===")
    print(f"  Total events : {int(counts_30m.sum()):,} (Taipei={stats['taipei']:,}, NewTaipei={stats['new_taipei']:,})")
    print(f"  8 Zones      : {zone_names}")
    print(f"  dist_km diag : {summary['dist_km_diag']}")
    print(f"  30m zero%    : {summary['zero_rate_30m_pct']}% | 2h zero%: {summary['zero_rate_2h_pct']}%")


if __name__ == "__main__":
    main()
