#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
从全台「傷亡道路交通事故資料」(107-114 年) 生成两份可直接用的台账：
1) tw_nationwide_county_year.csv —— 县市 × 年度 的事故数/死亡/受伤/坐标缺失
2) tw_nationwide_30m_density.csv —— 全台与各县市 30 分钟粒度的密度诊断
   （均值件数/箱、零事件箱占比、峰值箱），用于判断调度仿真会不会退化。
事故级去重口径：當事者順位 == 1（一起事故一行当事人记录里的首位）。
"""
import csv, os, re, glob, json, collections
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "data", "tw_nationwide_accidents", "raw")
OUT = os.path.join(HERE, "..", "data", "tw_nationwide_accidents")

COUNTY_RE = re.compile(r"^(.{2,3}?[市縣])")
def norm(s): return s.replace("臺", "台").strip() if s else ""

Y0, Y1 = 2018, 2025
import datetime
N30 = int((datetime.datetime(Y1 + 1, 1, 1) - datetime.datetime(Y0, 1, 1)).total_seconds() // 1800)  # 真实箱数
def bin30(y, mo, d, hh, mi):
    # 以 2018-01-01 00:00 为原点的 30 分钟箱号（按日历年累计，闰年时箱号会漂移但统计不受影响）
    import datetime
    t = datetime.datetime(y, mo, d, hh, mi)
    return int((t - datetime.datetime(Y0, 1, 1)).total_seconds() // 1800)

def main():
    tab = collections.defaultdict(lambda: dict(acc=0, death=0, injury=0, nocoord=0, rows=0))
    nat = np.zeros(N30, dtype=np.int32)
    cty = {}
    years = list(range(Y0, Y1 + 1))
    for y in years:
        d = os.path.join(ROOT, f"y{y}")
        files = sorted(glob.glob(os.path.join(d, "*.csv")))
        for path in files:
            with open(path, encoding="utf-8-sig", newline="") as f:
                for row in csv.DictReader(f):
                    loc = row.get("發生地點") or ""
                    m = COUNTY_RE.match(norm(loc)) or COUNTY_RE.match(norm(row.get("處理單位名稱警局層") or ""))
                    c = m.group(1) if m else "未知"
                    k = (c, y)
                    tab[k]["rows"] += 1
                    if (row.get("當事者順位") or "").strip() not in ("1", "1.0"):
                        continue
                    tab[k]["acc"] += 1
                    di = row.get("死亡受傷人數") or ""
                    m2 = re.search(r"死亡(\d+)", di); m3 = re.search(r"受傷(\d+)", di)
                    tab[k]["death"] += int(m2.group(1)) if m2 else 0
                    tab[k]["injury"] += int(m3.group(1)) if m3 else 0
                    lo, la = row.get("經度") or "", row.get("緯度") or ""
                    try:
                        if not (119 <= float(lo) <= 123 and 21 <= float(la) <= 26):
                            tab[k]["nocoord"] += 1
                    except ValueError:
                        tab[k]["nocoord"] += 1
                    # 时间分箱
                    t = (row.get("發生時間") or "").strip()
                    try:
                        hh, mi = int(t[:2]), int(t[2:4]) if len(t) >= 4 else 0
                        mo = int(row.get("發生月份") or 0)
                        ds = (row.get("發生日期") or "").strip()
                        dd = int(ds[6:8]) if len(ds) == 8 else 1
                        b = bin30(y, mo, dd, hh, mi)
                    except Exception:
                        continue
                    if 0 <= b < len(nat):
                        nat[b] += 1
                        if c not in cty:
                            cty[c] = np.zeros(N30, dtype=np.int32)
                        cty[c][b] += 1
        print(f"{y} 完成", flush=True)

    # 台账
    p1 = os.path.join(OUT, "tw_nationwide_county_year.csv")
    with open(p1, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["county", "year", "accidents", "deaths", "injuries", "rows", "no_coord"])
        for (c, y), v in sorted(tab.items()):
            w.writerow([c, y, v["acc"], v["death"], v["injury"], v["rows"], v["nocoord"]])
    print("写入", p1)

    # 密度诊断
    def stat(a):
        nz = a[a > 0]
        return dict(bins=int(len(a)), total=int(a.sum()), mean=float(a.mean()),
                    zero_ratio=float((a == 0).mean()),
                    p50=float(np.percentile(a, 50)), p95=float(np.percentile(a, 95)),
                    peak=int(a.max()), peak_ratio=float(a.max() / a.mean()) if a.mean() > 0 else 0.0)
    p2 = os.path.join(OUT, "tw_nationwide_30m_density.csv")
    with open(p2, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scope", "bins", "accidents", "mean_per_bin", "zero_ratio", "p50", "p95", "peak", "peak_over_mean"])
        for scope, a in [("全台", nat)] + sorted(cty.items(), key=lambda kv: -kv[1].sum()):
            s = stat(a)
            w.writerow([scope, s["bins"], s["total"], round(s["mean"], 4), round(s["zero_ratio"], 4),
                        s["p50"], s["p95"], s["peak"], round(s["peak_ratio"], 2)])
    print("写入", p2)
    p3 = os.path.join(OUT, "tw_nationwide_30m_series.npz")
    np.savez_compressed(p3, t0=np.array([f"{Y0}-01-01T00:00"], dtype="U20"),
                        bin_seconds=np.array([1800]),
                        national=nat, county_names=np.array(sorted(cty), dtype="U8"),
                        county_stack=np.stack([cty[c] for c in sorted(cty)]))
    print("写入", p3)
    print("\n=== 30 分钟密度（全台）===")
    s = stat(nat)
    print(f"  8年事故 {s['total']:,} | 均值 {s['mean']:.2f} 件/30min | 零箱占比 {s['zero_ratio']*100:.2f}% "
          f"| P95 {s['p95']:.0f} | 峰值 {s['peak']} | 峰均比 {s['peak_ratio']:.1f}")

if __name__ == "__main__":
    main()
