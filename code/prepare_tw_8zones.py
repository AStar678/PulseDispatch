#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
prepare_tw_8zones.py
====================
把「臺北市死傷交通事故資料」(data.gov.tw dataset/130110 -> data.taipei) 预处理成
可直接喂给 run_sf_8zones_2h.py / run_sf8_30m_ppo.py 的 npz。

数据源
------
dataset 130110 页面上的 14 个 CSV 资源，实际存储于 data.taipei：
  https://data.taipei/api/dataset/2f238b4f-1b27-4085-93e9-d684ef0e2735/resource/<rid>/download
每个资源对应一个「發生年度」(民國年，+1911 = 西元)。

注意：原始 CSV 的 schema 随年份漂移（101-104 年 18 列、105-108 年 20 列、
109 年起 50 列，且 光線/道路照明設備 会换名），所以这里一律按表头名称取值，
不做按列号切片。

输出
----
tw_台北_unified_1h.npz   # 对应 build_8zones_2h() 的输入
    counts     (35064, 12) float32   12 个行政区逐小时「事故件数」
    cal_ext    (35256,  2) int64     [当日分钟数(0-1439), 星期(1-7)]
    centroids  (12, 2)     float32   [纬度, 经度]  (注意顺序：build_8zones_2h 按 [0]=lat)
    nodes      (12,)       <U      行政区名

tw_台北_8zones_30m.npz   # 对应 build_8zones_30m() 的返回值
    counts     (70128, 8)  float32   8 大区 30 分钟事故件数
    cal_ext    (70320, 2)  int64     [当日 30min 槽位(0-47), 星期(0-6)]
    dist_km    (8, 8)      float32   大区间距离(km)，对角=区内半径
    adj        (8, 8)      float32   高斯核归一化邻接
    splits     json str              train/val_model/val_ppo/test 步数区间

用法
----
  python3 prepare_tw_8zones.py --city 台北 --start-year 2021 --end-year 2024 --auto-download
  python3 prepare_tw_8zones.py --raw-dir /path/to/raw      # 已有 CSV 时走本地
"""
import os
import sys
import csv
import io
import json
import math
import gzip
import argparse
import datetime
import urllib.request

import numpy as np

# ----------------------------------------------------------------------------
# 常量
# ----------------------------------------------------------------------------
DATASET_PAGE = "https://data.gov.tw/dataset/130110"
DATA_TAIPEI_DS = "2f238b4f-1b27-4085-93e9-d684ef0e2735"

# 台北市 12 个行政区，按 區序 编码 01..12
DISTRICTS = [
    "大同區", "萬華區", "中山區", "大安區", "中正區", "松山區",
    "信義區", "士林區", "北投區", "文山區", "南港區", "內湖區",
]
DIST_TO_IDX = {d: i for i, d in enumerate(DISTRICTS)}

# 规范字段名（跨年份不变的核心列）
F_YEAR, F_MON, F_DAY = "發生年度", "發生月", "發生日"
F_HOUR, F_MIN = "發生時-Hours", "發生分"
F_DIST, F_LOC = "區序", "肇事地點"
F_DEAD, F_INJ = "死亡人數", "受傷人數"
F_SEQ = "當事人序號"
F_LON, F_LAT = "座標-X", "座標-Y"

G = 8          # 8 大区
LAT_TPE = 25.05  # 台北纬度，用于经度距离缩放


# ----------------------------------------------------------------------------
# 1. 下载
# ----------------------------------------------------------------------------
def _http_get(url, timeout=300):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def discover_resources():
    """从 dataset 页面的 JSON-LD 里取出全部 CSV 资源 URL。"""
    import re
    html = _http_get(DATASET_PAGE, timeout=60).decode("utf-8", "ignore")
    blocks = re.findall(r'<script[^>]*application/ld\+json[^>]*>(.*?)</script>', html, re.S)
    for b in blocks:
        try:
            obj = json.loads(b)
        except Exception:
            continue
        seq = obj if isinstance(obj, list) else [obj]
        for it in seq:
            if isinstance(it, dict) and it.get("@type") == "Dataset" and it.get("distribution"):
                return [d["contentUrl"] for d in it["distribution"]]
    raise RuntimeError("未能从页面解析出 distribution，请检查页面结构是否变化")


def peep_year(path):
    """读一行数据判断该文件属于民国哪一年。"""
    with open(path, encoding="utf-8-sig", newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            v = (row.get(F_YEAR) or "").strip()
            if v.isdigit():
                return int(v)
    return None


def download_all(raw_dir, force=False):
    os.makedirs(raw_dir, exist_ok=True)
    urls = discover_resources()
    print(f"[下载] 发现 {len(urls)} 个 CSV 资源")
    for i, u in enumerate(urls):
        tmp = os.path.join(raw_dir, f"_tmp_{i:02d}.csv")
        if force or not os.path.exists(tmp):
            print(f"  [{i+1}/{len(urls)}] GET {u[-36:]}", flush=True)
            data = _http_get(u)
            if len(data) < 5000:
                print(f"    !! 体积异常({len(data)}B)，跳过")
                continue
            with open(tmp, "wb") as f:
                f.write(data)
        roc = peep_year(tmp)
        if roc is None:
            print(f"    !! 无法识别年份，保留为 parts_{i:02d}.csv")
            os.replace(tmp, os.path.join(raw_dir, f"parts_{i:02d}.csv"))
            continue
        dst = os.path.join(raw_dir, f"taipei_accident_{roc}roc_{roc + 1911}ad.csv")
        os.replace(tmp, dst)
        print(f"    -> {os.path.basename(dst)}  ({os.path.getsize(dst)/1e6:.1f} MB)")


# ----------------------------------------------------------------------------
# 2. 解析
# ----------------------------------------------------------------------------
def iter_rows(raw_dir):
    """遍历 raw 目录下所有 CSV，按表头取字段，返回规范化后的行。"""
    files = sorted(
        os.path.join(raw_dir, f) for f in os.listdir(raw_dir)
        if f.lower().endswith(".csv") and not f.startswith("_tmp")
    )
    if not files:
        raise RuntimeError(f"{raw_dir} 下没有 CSV，先加 --auto-download")
    for path in files:
        with open(path, encoding="utf-8-sig", newline="") as fh:
            r = csv.DictReader(fh)
            hdr = r.fieldnames or []
            missing = [c for c in (F_YEAR, F_MON, F_DAY, F_HOUR, F_DIST) if c not in hdr]
            if missing:
                print(f"  !! {os.path.basename(path)} 缺字段 {missing}，跳过")
                continue
            n = 0
            for row in r:
                n += 1
                yield path, row, hdr
            print(f"  {os.path.basename(path)}: {n} 行, {len(hdr)} 列")


def _int(s, default=0):
    s = (s or "").strip()
    if not s:
        return default
    try:
        return int(float(s))
    except Exception:
        return default


def build_hourly(raw_dir, start_year, end_year):
    """逐小时 / 逐 30 分钟分箱，返回 (counts_1h, counts_30m, centroids, ncoord, stats)"""
    t0 = datetime.datetime(start_year, 1, 1)
    t1 = datetime.datetime(end_year + 1, 1, 1)
    T = int((t1 - t0).total_seconds() // 3600)
    D = len(DISTRICTS)

    counts = np.zeros((T, D), dtype=np.float32)
    counts30 = np.zeros((T * 2, D), dtype=np.float32)
    lat_sum = np.zeros(D); lon_sum = np.zeros(D); ncoord = np.zeros(D, dtype=np.int64)

    seen = set()          # 事故去重键
    stats = {
        "rows_total": 0, "rows_out_of_range": 0, "accidents": 0,
        "dead_total": 0, "inj_total": 0, "dup_skipped": 0,
        "bad_time": 0, "unknown_district": 0, "seq_ne_1": 0,
    }

    for path, row, hdr in iter_rows(raw_dir):
        stats["rows_total"] += 1
        roc = _int(row.get(F_YEAR), -1)
        if roc < 0:
            stats["bad_time"] += 1
            continue
        y = roc + 1911
        if not (start_year <= y <= end_year):
            stats["rows_out_of_range"] += 1
            continue
        mo = _int(row.get(F_MON), -1); dy = _int(row.get(F_DAY), -1)
        hh = _int(row.get(F_HOUR), -1); mi = _int(row.get(F_MIN), -1)
        if not (1 <= mo <= 12 and 1 <= dy <= 31 and 0 <= hh <= 23):
            stats["bad_time"] += 1
            continue
        if mi < 0 or mi > 59:
            mi = 0

        dname = (row.get(F_DIST) or "").strip()
        dname = dname[2:] if dname[:2].isdigit() else dname   # "01大同區" -> "大同區"
        di = DIST_TO_IDX.get(dname)
        if di is None:
            stats["unknown_district"] += 1
            continue

        # 去重：同一事故在同一年月日时分同区同地点会有多条（按当事人），只计一次
        loc = (row.get(F_LOC) or "").strip()
        key = (y, mo, dy, hh, mi, dname, loc)
        if key in seen:
            stats["dup_skipped"] += 1
            continue
        seen.add(key)

        try:
            dt = datetime.datetime(y, mo, dy, hh, mi)
        except ValueError:
            stats["bad_time"] += 1
            continue
        step = int((dt - t0).total_seconds() // 3600)
        if not (0 <= step < T):
            stats["rows_out_of_range"] += 1
            continue

        counts[step, di] += 1.0
        counts30[step * 2 + (1 if mi >= 30 else 0), di] += 1.0
        stats["accidents"] += 1
        stats["dead_total"] += _int(row.get(F_DEAD), 0)
        stats["inj_total"] += _int(row.get(F_INJ), 0)

        lat = row.get(F_LAT); lon = row.get(F_LON)
        if lat and lon:
            try:
                fl, fo = float(lat), float(lon)
                if 24.0 < fl < 26.0 and 120.0 < fo < 123.0:
                    lat_sum[di] += fl; lon_sum[di] += fo; ncoord[di] += 1
            except Exception:
                pass

    # 缺坐标的区用全市均值兜底
    lat_mean = lat_sum.sum() / max(ncoord.sum(), 1)
    lon_mean = lon_sum.sum() / max(ncoord.sum(), 1)
    cen = np.zeros((D, 2), dtype=np.float32)
    for i in range(D):
        if ncoord[i] > 0:
            cen[i, 0] = lat_sum[i] / ncoord[i]
            cen[i, 1] = lon_sum[i] / ncoord[i]
        else:
            cen[i, 0] = lat_mean; cen[i, 1] = lon_mean
    stats["coord_missing_districts"] = [DISTRICTS[i] for i in range(D) if ncoord[i] == 0]
    return counts, counts30, cen, ncoord, stats


# ----------------------------------------------------------------------------
# 3. 8 大区聚合（与 run_sf_8zones_2h.build_8zones_2h 完全一致的聚类规则）
# ----------------------------------------------------------------------------
def cluster_8zones(cen, tr_vol):
    """farthest-point 采样选 8 个中心 + 最近邻分配（复刻原脚本逻辑）。"""
    centers = [cen[int(np.argmax(tr_vol))]]
    for _ in range(G - 1):
        dist = np.min([((cen - c) ** 2).sum(1) for c in centers], axis=0)
        centers.append(cen[int(np.argmax(dist))])
    centers = np.array(centers)
    assign = np.argmin(((cen[:, None, :] - centers[None, :, :]) ** 2).sum(2), axis=1)
    return assign


def zone_geometry(cen, assign, tr_vol):
    D = cen.shape[0]
    zone_cen = np.zeros((G, 2), dtype=np.float32)
    zone_intra_km = np.zeros(G, dtype=np.float32)
    for z in range(G):
        members = np.where(assign == z)[0]
        w = np.maximum(tr_vol[members], 1e-6)
        zone_cen[z] = (cen[members] * w[:, None]).sum(0) / w.sum()
        dlat = (cen[members, 0] - zone_cen[z, 0]) * 111.0
        dlon = (cen[members, 1] - zone_cen[z, 1]) * 111.0 * math.cos(math.radians(LAT_TPE))
        dkm = np.sqrt(dlat ** 2 + dlon ** 2)
        zone_intra_km[z] = max(1.2, float((dkm * w).sum() / w.sum()) + 0.8)

    dlat = (zone_cen[:, None, 0] - zone_cen[None, :, 0]) * 111.0
    dlon = (zone_cen[:, None, 1] - zone_cen[None, :, 1]) * 111.0 * math.cos(math.radians(LAT_TPE))
    dist_km = np.sqrt(dlat ** 2 + dlon ** 2).astype(np.float32)
    for z in range(G):
        dist_km[z, z] = zone_intra_km[z]

    sigma = float(np.median(dist_km[dist_km > 0]))
    W = np.exp(-(dist_km ** 2) / (2.0 * (0.5 * sigma) ** 2))
    dinv = 1.0 / np.sqrt(np.maximum(W.sum(1), 1e-6))
    adj = (dinv[:, None] * W * dinv[None, :]).astype(np.float32)
    return zone_cen, dist_km, adj


# ----------------------------------------------------------------------------
# 4. 写盘
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", default="台北")
    ap.add_argument("--start-year", type=int, default=2021)
    ap.add_argument("--end-year", type=int, default=2024)
    ap.add_argument("--out-dir", default=None, help="默认为脚本同级的 tw_8zones_data/")
    ap.add_argument("--raw-dir", default=None, help="默认为 ../data/tw_taipei_130110/raw")
    ap.add_argument("--auto-download", action="store_true")
    ap.add_argument("--force-download", action="store_true")
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    out_dir = args.out_dir or os.path.join(here, "tw_8zones_data")
    raw_dir = args.raw_dir or os.path.join(root, "data", "tw_taipei_130110", "raw")
    os.makedirs(out_dir, exist_ok=True)

    print(f"[配置] {args.start_year}-{args.end_year}  city={args.city}")
    print(f"[配置] raw_dir={raw_dir}")
    print(f"[配置] out_dir={out_dir}")

    if args.auto_download or not os.path.isdir(raw_dir) or not any(
            f.endswith(".csv") for f in os.listdir(raw_dir)):
        download_all(raw_dir, force=args.force_download)

    print("[解析] 读取 CSV ...")
    counts_1h, counts_30d, cen, ncoord, stats = build_hourly(raw_dir, args.start_year, args.end_year)
    T, D = counts_1h.shape
    exp_T = (datetime.datetime(args.end_year + 1, 1, 1) -
             datetime.datetime(args.start_year, 1, 1)).days * 24
    print(f"[解析] 事故 {stats['accidents']} 件 / 死亡 {stats['dead_total']} / 受伤 {stats['inj_total']}")
    print(f"[解析] 时序长度 {T}（应为 {exp_T}）{'OK' if T == exp_T else '!! 不一致'}")
    print(f"[解析] 去重跳过 {stats['dup_skipped']} 行，越界 {stats['rows_out_of_range']} 行，时间非法 {stats['bad_time']}")

    # calendar: [当日分钟数, 星期(1-7)]
    t0 = datetime.datetime(args.start_year, 1, 1)
    T_cal = T + 192
    cal_ext = np.zeros((T_cal, 2), dtype=np.int64)
    for t in range(T_cal):
        dt = t0 + datetime.timedelta(hours=t)
        cal_ext[t, 0] = dt.hour * 60 + dt.minute
        cal_ext[t, 1] = dt.isoweekday()

    unified = os.path.join(out_dir, f"tw_{args.city}_unified_1h.npz")
    np.savez_compressed(
        unified,
        counts=counts_1h,
        cal_ext=cal_ext,
        centroids=cen,
        nodes=np.array(DISTRICTS),
        start_year=np.int64(args.start_year),
    )
    print(f"[写盘] {unified}  ({os.path.getsize(unified)/1e6:.2f} MB)")

    # ---- 8 大区 ----
    tr_h = min(17520, T)
    tr_vol = counts_1h[:tr_h].mean(0)
    assign = cluster_8zones(cen, tr_vol)
    zone_cen, dist_km, adj = zone_geometry(cen, assign, tr_vol)

    zone_names = []
    for z in range(G):
        members = np.where(assign == z)[0]
        top = members[int(np.argmax(tr_vol[members]))]
        zone_names.append(f"Zone{z}_{DISTRICTS[top]}")

    T_30 = T * 2
    counts_30 = np.zeros((T_30, G), dtype=np.float32)
    for z in range(G):
        members = np.where(assign == z)[0]
        counts_30[:, z] = counts_30d[:, members].sum(1)

    cal_30 = np.zeros((T_30 + 192, 2), dtype=np.int64)
    for t in range(T_30 + 192):
        dt = t0 + datetime.timedelta(minutes=30 * t)
        cal_30[t, 0] = dt.hour * 2 + (dt.minute // 30)
        cal_30[t, 1] = dt.weekday()

    # 4 年制的固定切分（与 run_sf8_30m_ppo.py 内部一致）
    splits = json.dumps({
        "train": [0, 35040],
        "val_model": [35040, 43800],
        "val_ppo": [35040, 52560],
        "test": [52560, 70128],
    })

    z30 = os.path.join(out_dir, f"tw_{args.city}_8zones_30m.npz")
    np.savez_compressed(z30, counts=counts_30, cal_ext=cal_30, dist_km=dist_km,
                        adj=adj, splits=splits, zone_names=np.array(zone_names))
    print(f"[写盘] {z30}  ({os.path.getsize(z30)/1e6:.2f} MB)")

    print("\n[8大区映射]")
    for z in range(G):
        members = np.where(assign == z)[0]
        print(f"  {zone_names[z]:<22} <- {[DISTRICTS[i] for i in members]}")

    per_day = stats["accidents"] / max((T / 24.0), 1)
    rate_h = counts_1h.mean(0)
    zero_frac = float((counts_30 == 0).mean())
    summary = {
        "city": args.city,
        "years": [args.start_year, args.end_year],
        "hours": int(T),
        "districts": DISTRICTS,
        "zone_names": zone_names,
        "district_to_zone": {DISTRICTS[i]: int(assign[i]) for i in range(D)},
        "accidents": stats["accidents"],
        "deaths": stats["dead_total"],
        "injuries": stats["inj_total"],
        "accidents_per_day_citywide": round(per_day, 2),
        "mean_hourly_per_district": [round(float(x), 4) for x in rate_h],
        "thirty_min_bin_zero_fraction": round(zero_frac, 4),
        "peak_day_hour": int(np.argmax(counts_1h.sum(1)) % 24),
        "stats_raw": {k: v for k, v in stats.items() if isinstance(v, (int, float))},
        "note": "counts = 事故件数(去重后)，非车流量；年分已由民国年+1911 换算",
    }
    sj = os.path.join(out_dir, f"tw_{args.city}_summary.json")
    with open(sj, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[写盘] {sj}")
    print(f"\n[密度] 全市 {per_day:.1f} 件/日；30min×8区 空箱占比 {zero_frac*100:.1f}%")


if __name__ == "__main__":
    main()
