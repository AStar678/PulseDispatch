#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
统计全台「傷亡道路交通事故資料」(107-114 年) 的实际内容：
行数、事故数、县市分布、时间粒度、坐标有效性、逐年字段一致性。
只做扫描统计，不改动原文件。
"""
import csv, os, re, json, glob, sys, collections

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                    "..", "data", "tw_nationwide_accidents", "raw")

COUNTY_RE = re.compile(r"^(.{2,3}?[市縣])")
DIST_RE = re.compile(r"^(.{2,3}?[市縣])(.{1,4}?[區鄉鎮市])")
def norm(s):
    return (s.replace("臺", "台").strip()) if s else ""

def scan_year(y):
    d = os.path.join(ROOT, f"y{y}")
    files = sorted(glob.glob(os.path.join(d, "*.csv")))
    a1 = [f for f in files if "A1" in f]
    a2 = [f for f in files if "A2" in f]
    res = dict(year=y, files=len(files), n_a1=len(a1), n_a2=len(a2),
               rows=0, acc=0, a1_rows=0, a1_acc=0,
               county=collections.Counter(), dist_missing=0,
               bad_coord=0, time_fmt=collections.Counter(),
               has_second=0, hour=collections.Counter(),
               death=0, injury=0, cols=None, cols_warn=[])
    for path in files:
        kind = "A1" if "A1" in os.path.basename(path) else "A2"
        with open(path, encoding="utf-8-sig", newline="") as f:
            rd = csv.DictReader(f)
            if res["cols"] is None:
                res["cols"] = rd.fieldnames
            elif rd.fieldnames != res["cols"]:
                res["cols_warn"].append(os.path.basename(path))
            for row in rd:
                res["rows"] += 1
                if kind == "A1":
                    res["a1_rows"] += 1
                loc = row.get("發生地點") or ""
                m = COUNTY_RE.match(norm(loc)) or COUNTY_RE.match(norm(row.get("處理單位名稱警局層") or ""))
                c = m.group(1) if m else "未知"
                res["county"][c] += 1
                if not DIST_RE.match(norm(loc)):
                    res["dist_missing"] += 1
                t = (row.get("發生時間") or "").strip()
                res["time_fmt"][f"{len(t)}位"] += 1
                if len(t) >= 6 and t[-2:] != "00":
                    res["has_second"] += 1
                if len(t) >= 2:
                    try:
                        res["hour"][int(t[:2])] += 1
                    except ValueError:
                        pass
                try:
                    lo, la = float(row.get("經度") or "nan"), float(row.get("緯度") or "nan")
                    if not (119 <= lo <= 123 and 21 <= la <= 26):
                        res["bad_coord"] += 1
                except ValueError:
                    res["bad_coord"] += 1
                # 事故级计数：当事人顺位=1 记为一起
                if (row.get("當事者順位") or "").strip() in ("1", "1.0"):
                    res["acc"] += 1
                    if kind == "A1":
                        res["a1_acc"] += 1
                    di = row.get("死亡受傷人數") or ""
                    m2 = re.search(r"死亡(\d+)", di); m3 = re.search(r"受傷(\d+)", di)
                    res["death"] += int(m2.group(1)) if m2 else 0
                    res["injury"] += int(m3.group(1)) if m3 else 0
        print(f"  {y} {os.path.basename(path)} rows={res['rows']:,}", flush=True)
    res["county"] = dict(res["county"].most_common())
    res["time_fmt"] = dict(res["time_fmt"])
    res["hour"] = {str(k): v for k, v in sorted(res["hour"].items())}
    return res

if __name__ == "__main__":
    years = [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]
    out = []
    for y in years:
        print(f"扫描 {y} ...", flush=True)
        out.append(scan_year(y))
    dest = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tw_nationwide_profile.json")
    with open(dest, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("\n===== 汇总 =====")
    for r in out:
        print(f"{r['year']} 行={r['rows']:>9,} 事故={r['acc']:>7,} A1={r['a1_acc']:>6,} "
              f"死={r['death']:>5,} 伤={r['injury']:>7,} 坏坐标={r['bad_coord']:>4,} "
              f"字段变动={len(r['cols_warn'])}")
    print("\n写入", dest)
