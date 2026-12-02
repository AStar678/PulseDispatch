#!/usr/bin/env python3
"""
Build demo_data.js for the 3-city interactive replay UI:
  1. San Francisco (20 vehicles, 2024-05-01 ~ 2024-05-07)
  2. Taipei City   (8 vehicles,  2024-05-01 ~ 2024-05-07)
  3. Twin-Cities   (14 vehicles, 2024-05-01 ~ 2024-05-07)
Uses real .npz data, real STCountNet+DA-TTA predictions, and real MaskablePPO weights!
"""
import datetime, json, math, os, sys
import numpy as np
import torch

BASE = "/Users/aoxiang/Desktop/智能交通调度/系统归档_SF8大区_20261201"
sys.path.insert(0, os.path.join(BASE, "code"))
import run_sf8_30m_ppo as sf_mod
import run_tw8_30m_ppo as tw_mod


def get_sf_zones():
    u = np.load(os.path.join(BASE, "data", "sf_ems_unified.npz"), allow_pickle=True)
    cnt_1h = u["counts"]
    cen_39 = u["centroids"]
    nodes_39 = [str(x) for x in u["nodes"]]
    G = 8
    tr_vol_39 = cnt_1h[:17520].mean(0)
    centers = [cen_39[np.argmax(tr_vol_39)]]
    for _ in range(G - 1):
        dist = np.min([((cen_39 - c) ** 2).sum(1) for c in centers], axis=0)
        centers.append(cen_39[np.argmax(dist)])
    centers = np.array(centers)
    assign = np.argmin(((cen_39[:, None, :] - centers[None, :, :]) ** 2).sum(2), axis=1)
    zone_cen = np.zeros((G, 2), dtype=np.float32)
    zone_names = []
    for z in range(G):
        members = np.where(assign == z)[0]
        w = np.maximum(tr_vol_39[members], 1e-6)
        zone_cen[z] = (cen_39[members] * w[:, None]).sum(0) / w.sum()
        top_nb = members[np.argmax(tr_vol_39[members])]
        zone_names.append(f"Zone{z}_{nodes_39[top_nb].split('/')[0]}")
    return zone_names, zone_cen


def infer_sf_preds(sf_data):
    sp = json.loads(str(sf_data["splits"]))
    L, H, spd = 96, 4, 48
    counts = torch.from_numpy(sf_data["counts"]).float()
    counts_pad = torch.cat([counts, counts[-H:]], dim=0)
    cal = torch.from_numpy(sf_data["cal_ext"]).long()
    mu_node = sf_data["counts"][sp["train"][0]:sp["train"][1]].mean(0)
    model = sf_mod.STCountNet(8, sf_data["adj"], mu_node, L, H, spd)
    ckpt = torch.load(os.path.join(BASE, "weights", "stcountnet_8zones_30m_best.pt"), map_location="cpu", weights_only=False)
    st = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt))
    model.load_state_dict(st)
    model.eval()

    dl_te = torch.utils.data.DataLoader(
        sf_mod.WindowDS(counts_pad, cal, np.arange(sp["test"][0], sp["test"][1]), L, H),
        batch_size=1024, shuffle=False,
    )
    ps = []
    with torch.no_grad():
        for x, ch, cf, _, _ in dl_te:
            ps.append(model(x, ch, cf).numpy())
    p_2024_raw = np.concatenate(ps)
    y_2024 = sf_data["counts"][sp["test"][0]:sp["test"][1]]

    # Causal DA-TTA
    T, _, N = p_2024_raw.shape
    a = np.zeros(N, dtype=np.float64)
    p_2024_da = np.zeros_like(p_2024_raw)
    L_mat = np.eye(N) - sf_data["adj"]
    for t in range(T):
        if t - 1 >= 0:
            pm = np.maximum(p_2024_raw[t - 1, 0].astype(np.float64), 1e-6)
            ym = y_2024[t - 1].astype(np.float64)
            grad = (pm * np.exp(a) - ym) + 0.05 * a + 0.02 * (L_mat @ a)
            a -= 2e-3 * np.clip(grad, -3.0, 3.0)
            a = np.clip(a, -0.7, 0.7)
        p_2024_da[t] = p_2024_raw[t] * np.exp(a)[None, :].astype(np.float32)
    return y_2024, p_2024_da


def simulate_trace(env_cls, ac_cls, y_2024, p_2024_da, cal_2024, dist_km, tr_mean, n_vehicles, ppo_pt_path,
                   window_start=5760, window_len=336):
    # Static baseline trace
    env_st = env_cls(y_2024, p_2024_da, cal_2024, dist_km, tr_mean, n_vehicles=n_vehicles)
    obs, mask = env_st.reset()
    st_cum = []
    st_step_resp = []
    for t in range(window_start + window_len):
        n_before = len(env_st.resp_times)
        obs, mask, _, done = env_st.step(0, return_home=False)
        n_after = len(env_st.resp_times)
        if t >= window_start:
            step_r = float(np.mean(env_st.resp_times[n_before:n_after])) if n_after > n_before else None
            st_step_resp.append(round(step_r, 2) if step_r is not None else None)
            st_cum.append(round(float(np.mean(env_st.resp_times)) if env_st.resp_times else 0.0, 2))

    # MaskablePPO trace
    ac = ac_cls(52, 57, 128)
    ckpt_ppo = torch.load(ppo_pt_path, map_location="cpu", weights_only=False)
    ac.load_state_dict(ckpt_ppo.get("model_state_dict", ckpt_ppo.get("state_dict", ckpt_ppo)))
    ac.eval()
    env_ppo = env_cls(y_2024, p_2024_da, cal_2024, dist_km, tr_mean, n_vehicles=n_vehicles)
    obs, mask = env_ppo.reset()

    t0_2024 = datetime.datetime(2024, 1, 1, 0, 0, 0)
    steps = []
    for t in range(window_start + window_len):
        with torch.no_grad():
            logits, _ = ac(torch.from_numpy(obs).unsqueeze(0), torch.from_numpy(mask).unsqueeze(0))
            act = int(torch.argmax(logits, dim=-1).item())
        veh_counts = np.bincount(env_ppo.veh_zone, minlength=8).astype(int).tolist()
        move = list(env_ppo.actions[act]) if act > 0 else None
        n_before = len(env_ppo.resp_times)
        obs, mask, _, done = env_ppo.step(act, return_home=False)
        n_after = len(env_ppo.resp_times)
        if t >= window_start:
            idx = t - window_start
            dt = t0_2024 + datetime.timedelta(minutes=30 * t)
            step_r = float(np.mean(env_ppo.resp_times[n_before:n_after])) if n_after > n_before else None
            steps.append({
                "ts": dt.strftime("%Y-%m-%d %H:%M"),
                "y": [int(v) for v in y_2024[t]],
                "pred": [round(float(v), 2) for v in p_2024_da[t, 0]],
                "veh": veh_counts,
                "move": move,
                "ppo_step_r": round(step_r, 2) if step_r is not None else None,
                "st_step_r": st_step_resp[idx],
                "ppo_cum_r": round(float(np.mean(env_ppo.resp_times)) if env_ppo.resp_times else 0.0, 2),
                "st_cum_r": st_cum[idx],
                "moves": int(env_ppo.redeploys),
            })
    return steps


def main():
    demo_dir = os.path.join(BASE, "demo")
    os.makedirs(demo_dir, exist_ok=True)
    out = {}

    # 1. San Francisco
    print("[1/3] Building San Francisco demo trace ...", flush=True)
    sf_d = np.load(os.path.join(BASE, "data", "sf_8zones_30m.npz"), allow_pickle=True)
    sf_data = {k: sf_d[k] for k in sf_d.files}
    sf_names, sf_cen = get_sf_zones()
    y24_sf, p24_sf = infer_sf_preds(sf_data)
    sp_sf = json.loads(str(sf_data["splits"]))
    tr_sf = sf_data["counts"][sp_sf["train"][0]:sp_sf["train"][1]].mean(0)
    cal24_sf = sf_data["cal_ext"][sp_sf["test"][0]:sp_sf["test"][1]]
    steps_sf = simulate_trace(
        sf_mod.Dispatch30mEnv, sf_mod.ActorCritic, y24_sf, p24_sf, cal24_sf,
        sf_data["dist_km"], tr_sf, 20, os.path.join(BASE, "weights", "maskable_ppo_30m_best.pt")
    )
    out["sf"] = {
        "id": "sf",
        "name": "旧金山 (San Francisco)",
        "subtitle": "SF Fire & EMS 急救呼救 · 8 大区 · 20 辆车 · 30 分钟粒度",
        "vehicles": 20,
        "total_2024_events": int(y24_sf.sum()),
        "zones": [{"name": sf_names[i], "lat": round(float(sf_cen[i, 0]), 5), "lon": round(float(sf_cen[i, 1]), 5)} for i in range(8)],
        "adj": [[round(float(x), 3) for x in row] for row in sf_data["adj"]],
        "benchmarks": json.load(open(os.path.join(BASE, "results", "ppo_30m_results.json"))),
        "steps": steps_sf,
    }

    # 2. Taipei City
    print("[2/3] Building Taipei City demo trace ...", flush=True)
    tp_d = np.load(os.path.join(BASE, "code", "tw_8zones_data", "tw_台北_8zones_30m.npz"), allow_pickle=True)
    tp_data = {k: tp_d[k] for k in tp_d.files}
    tp_preds = np.load(os.path.join(BASE, "results", "tw_台北_8zones_30m_v6", "stcountnet_30m_preds.npz"))
    sp_tp = json.loads(str(tp_data["splits"]))
    tr_tp = tp_data["counts"][sp_tp["train"][0]:sp_tp["train"][1]].mean(0)
    cal24_tp = tp_data["cal_ext"][sp_tp["test"][0]:sp_tp["test"][1]]
    steps_tp = simulate_trace(
        tw_mod.Dispatch30mEnv, tw_mod.ActorCritic, tp_preds["y_2024"], tp_preds["p_2024_da"], cal24_tp,
        tp_data["dist_km"], tr_tp, 8, os.path.join(BASE, "results", "tw_台北_8zones_30m_v8", "maskable_ppo_30m_v8.pt")
    )
    tp_u = np.load(os.path.join(BASE, "code", "tw_8zones_data", "tw_台北_unified_1h.npz"), allow_pickle=True)
    tp_sum = json.load(open(os.path.join(BASE, "code", "tw_8zones_data", "tw_台北_summary.json"), encoding="utf-8"))
    tp_nodes = [str(x) for x in tp_u["nodes"]]
    tp_d2z = tp_sum["district_to_zone"]
    tp_cen = np.zeros((8, 2), dtype=np.float32)
    for z in range(8):
        idxs = [idx for idx, n in enumerate(tp_nodes) if tp_d2z.get(n) == z]
        tp_cen[z] = tp_u["centroids"][idxs].mean(0)
    out["taipei"] = {
        "id": "taipei",
        "name": "台北市 (Taipei City)",
        "subtitle": "台北 A1/A2 交通事故 · 8 大区 · 8 辆车 · 30 分钟粒度",
        "vehicles": 8,
        "total_2024_events": int(tp_preds["y_2024"].sum()),
        "zones": [{"name": str(tp_data["zone_names"][i]), "lat": round(float(tp_cen[i, 0]), 5), "lon": round(float(tp_cen[i, 1]), 5)} for i in range(8)],
        "adj": [[round(float(x), 3) for x in row] for row in tp_data["adj"]],
        "benchmarks": json.load(open(os.path.join(BASE, "results", "tw_台北_8zones_30m_v8", "ppo_30m_results.json"))),
        "steps": steps_tp,
    }

    # 3. Twin-Cities (Taipei + New Taipei)
    print("[3/3] Building Twin-Cities demo trace ...", flush=True)
    sb_d = np.load(os.path.join(BASE, "code", "tw_8zones_data", "tw_双北_8zones_30m.npz"), allow_pickle=True)
    sb_data = {k: sb_d[k] for k in sb_d.files}
    sb_preds = np.load(os.path.join(BASE, "results", "tw_双北_8zones_30m_v14", "stcountnet_30m_preds.npz"))
    sp_sb = json.loads(str(sb_data["splits"]))
    tr_sb = sb_data["counts"][sp_sb["train"][0]:sp_sb["train"][1]].mean(0)
    cal24_sb = sb_data["cal_ext"][sp_sb["test"][0]:sp_sb["test"][1]]
    steps_sb = simulate_trace(
        tw_mod.Dispatch30mEnv, tw_mod.ActorCritic, sb_preds["y_2024"], sb_preds["p_2024_da"], cal24_sb,
        sb_data["dist_km"], tr_sb, 14, os.path.join(BASE, "results", "tw_双北_8zones_30m_v14", "maskable_ppo_30m_v14.pt")
    )
    out["shuangbei"] = {
        "id": "shuangbei",
        "name": "双北都会区 (台北+新北)",
        "subtitle": "双北 A1/A2 交通事故 · 8 大区 · 14 辆车 · 30 分钟粒度",
        "vehicles": 14,
        "total_2024_events": int(sb_preds["y_2024"].sum()),
        "zones": [{"name": str(sb_data["zone_names"][i]), "lat": round(float(sb_data["zone_centroids"][i, 0]), 5), "lon": round(float(sb_data["zone_centroids"][i, 1]), 5)} for i in range(8)],
        "adj": [[round(float(x), 3) for x in row] for row in sb_data["adj"]],
        "benchmarks": json.load(open(os.path.join(BASE, "results", "tw_双北_8zones_30m_v14", "ppo_30m_results.json"))),
        "steps": steps_sb,
    }

    js_path = os.path.join(demo_dir, "demo_data.js")
    with open(js_path, "w", encoding="utf-8") as f:
        f.write("window.DEMO_DATA = ")
        json.dump(out, f, ensure_ascii=False, separators=(",", ":"))
        f.write(";\n")
    print(f"Saved {js_path} ({os.path.getsize(js_path)/1024:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()
