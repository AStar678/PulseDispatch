#!/usr/bin/env python3
"""
SF Fire & EMS (8 Dispatch Zones x 2h) System Benchmark:
- STCountNet (3 seeds) + DA-TTA vs Strong Baselines
- Metrics: R2, RMSE, MAE, Poisson NLL, Top-3 Coverage, BiasRatio
- Dispatch Simulation (28 Ambulances): Static vs WeekdaySlot vs Frozen vs STCountNet+DA-TTA
"""
import os, json, math, time, random, argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

EPS = 1e-6

# 经度→公里 的纬度缩放系数。SF 固定 37.77；换城市时用 --lat 覆盖（台北 25.05）
LAT_DEG = 37.77


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def build_8zones_2h(unified_npz, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    d = np.load(unified_npz, allow_pickle=True)
    cnt_1h = d["counts"]        # (35064, 39)
    cal_1h = d["cal_ext"]       # (35256, 2)
    cen_39 = d["centroids"]     # (39, 2)
    nodes_39 = [str(x) for x in d["nodes"]]

    # Cluster 39 neighborhoods into 8 spatial dispatch zones (farthest-point + nearest)
    G = 8
    tr_vol_39 = cnt_1h[:17520].mean(0)
    centers = [cen_39[np.argmax(tr_vol_39)]]
    for _ in range(G - 1):
        dist = np.min([((cen_39 - c) ** 2).sum(1) for c in centers], axis=0)
        centers.append(cen_39[np.argmax(dist)])
    centers = np.array(centers)
    assign = np.argmin(((cen_39[:, None, :] - centers[None, :, :]) ** 2).sum(2), axis=1)

    # Aggregate counts to 8 zones
    cnt_z_1h = np.zeros((cnt_1h.shape[0], G), dtype=np.float32)
    zone_names = []
    zone_cen = np.zeros((G, 2), dtype=np.float32)
    zone_intra_km = np.zeros(G, dtype=np.float32)

    for z in range(G):
        members = np.where(assign == z)[0]
        cnt_z_1h[:, z] = cnt_1h[:, members].sum(1)
        w = np.maximum(tr_vol_39[members], 1e-6)
        zone_cen[z] = (cen_39[members] * w[:, None]).sum(0) / w.sum()
        # Intra-zone average radius (km)
        dlat = (cen_39[members, 0] - zone_cen[z, 0]) * 111.0
        dlon = (cen_39[members, 1] - zone_cen[z, 1]) * 111.0 * math.cos(math.radians(LAT_DEG))
        dkm = np.sqrt(dlat ** 2 + dlon ** 2)
        zone_intra_km[z] = max(1.2, float((dkm * w).sum() / w.sum()) + 0.8)
        top_nb = members[np.argmax(tr_vol_39[members])]
        zone_names.append(f"Zone{z}_{nodes_39[top_nb].split('/')[0]}")

    # Aggregate 2h windows
    h = 2
    T_2h = cnt_z_1h.shape[0] // h
    counts = cnt_z_1h[:T_2h * h].reshape(T_2h, h, G).sum(1)  # (17532, 8)
    cal_ext = np.zeros((T_2h + 96, 2), dtype=np.int64)
    for t in range(T_2h + 96):
        t1h = min(t * h, cal_1h.shape[0] - 1)
        cal_ext[t, 0] = int(cal_1h[t1h, 0] // 120)  # 0..11 slot of day
        cal_ext[t, 1] = int(cal_1h[t1h, 1]) - 1     # 0..6 weekday

    # Inter-zone distance matrix (km), diagonal = intra-zone radius
    dlat = (zone_cen[:, None, 0] - zone_cen[None, :, 0]) * 111.0
    dlon = (zone_cen[:, None, 1] - zone_cen[None, :, 1]) * 111.0 * math.cos(math.radians(LAT_DEG))
    dist_km = np.sqrt(dlat ** 2 + dlon ** 2).astype(np.float32)
    for z in range(G):
        dist_km[z, z] = zone_intra_km[z]

    sigma = float(np.median(dist_km[dist_km > 0]))
    W = np.exp(-(dist_km ** 2) / (2.0 * (0.5 * sigma) ** 2))
    deg = W.sum(1)
    dinv = 1.0 / np.sqrt(np.maximum(deg, 1e-6))
    adj_gauss = (dinv[:, None] * W * dinv[None, :]).astype(np.float32)

    splits = {
        "train": [0, 17520 // h],
        "val_model": [17520 // h, 21900 // h],
        "val_tune": [21900 // h, 26280 // h],
        "test": [26280 // h, 35064 // h],
    }
    return dict(counts=counts, cal_ext=cal_ext, dist_km=dist_km, adj=adj_gauss,
                zone_names=zone_names, splits=splits, L=84, H=4, spd=12)


class WindowDS(Dataset):
    def __init__(self, counts, cal_ext, starts, L=84, H=4):
        self.counts, self.cal, self.starts, self.L, self.H = counts, cal_ext, starts, L, H

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, i):
        t = int(self.starts[i])
        return self.counts[t - self.L:t], self.cal[t - self.L:t], self.cal[t:t + self.H], self.counts[t:t + self.H], t


def cal_to_sincos(cal, spd=12):
    ang_d = 2.0 * math.pi * cal[..., 0].float() / float(spd)
    ang_w = 2.0 * math.pi * cal[..., 1].float() / 7.0
    return torch.stack([torch.sin(ang_d), torch.cos(ang_d), torch.sin(ang_w), torch.cos(ang_w)], dim=-1)


class GatedSTBlock(nn.Module):
    def __init__(self, d_model, kernel_size=3, dilation=1, dropout=0.1):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.t_conv = nn.Conv1d(d_model, 2 * d_model, kernel_size=kernel_size, dilation=dilation)
        self.g_lin = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, adj):
        B, L, N, D = x.shape
        res = x
        xt = F.pad(x.permute(0, 2, 3, 1).reshape(B * N, D, L), (self.pad, 0))
        a, b = self.t_conv(xt).chunk(2, dim=1)
        ht = (torch.tanh(a) * torch.sigmoid(b)).reshape(B, N, D, L).permute(0, 3, 1, 2)
        hg = self.drop(self.g_lin(torch.einsum("ij,bljd->blid", adj, ht)))
        return self.norm(res + hg)


class STCountNet(nn.Module):
    def __init__(self, n_nodes, adj, mu_node, L=84, H=4, spd=12, d_model=64, dropout=0.1):
        super().__init__()
        self.L, self.H, self.spd = L, H, spd
        self.register_buffer("adj", torch.as_tensor(adj, dtype=torch.float32))
        self.node_emb = nn.Parameter(torch.randn(n_nodes, d_model) * 0.02)
        self.in_proj = nn.Linear(6, d_model)
        self.blocks = nn.ModuleList([GatedSTBlock(d_model, 3, d, dropout) for d in [1, 2, 4, 8]])
        self.head = nn.Sequential(nn.Linear(d_model * 3 + 4, d_model), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.node_bias = nn.Parameter(torch.as_tensor(np.log(np.expm1(np.maximum(mu_node, 1e-4) + 1e-6)), dtype=torch.float32))

    def forward(self, x, ch, cf):
        B, L, N = x.shape
        sc_h = cal_to_sincos(ch, self.spd).unsqueeze(2).expand(B, L, N, 4)
        feats = torch.cat([x.unsqueeze(-1), torch.log1p(x.clamp(min=0)).unsqueeze(-1), sc_h], dim=-1)
        h = self.in_proj(feats) + self.node_emb.view(1, 1, N, -1)
        for blk in self.blocks:
            h = blk(h, self.adj)
        h_cat = torch.cat([h[:, -1], h[:, -self.spd:].mean(1), h.mean(1)], dim=-1)
        sc_f = cal_to_sincos(cf, self.spd)
        logits = self.head(torch.cat([h_cat.unsqueeze(1).expand(B, self.H, N, -1), sc_f.unsqueeze(2).expand(B, self.H, N, 4)], dim=-1)).squeeze(-1)
        return F.softplus(logits + self.node_bias.view(1, 1, N)) + EPS


def train_seed(data, seed, device):
    set_seed(seed)
    sp = data["splits"]
    L, H, spd = data["L"], data["H"], data["spd"]
    counts = torch.from_numpy(data["counts"]).float()
    cal = torch.from_numpy(data["cal_ext"]).long()
    N = counts.shape[1]

    def mk(s):
        lo, hi = sp[s]
        return np.arange(max(lo, L), hi - H + 1)

    dl_tr = DataLoader(WindowDS(counts, cal, mk("train"), L, H), batch_size=128, shuffle=True, drop_last=True)
    dl_vm = DataLoader(WindowDS(counts, cal, mk("val_model"), L, H), batch_size=256, shuffle=False)
    dl_vt = DataLoader(WindowDS(counts, cal, mk("val_tune"), L, H), batch_size=256, shuffle=False)
    dl_te = DataLoader(WindowDS(counts, cal, mk("test"), L, H), batch_size=256, shuffle=False)

    mu_node = data["counts"][sp["train"][0]:sp["train"][1]].mean(0)
    model = STCountNet(N, data["adj"], mu_node, L, H, spd).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    epochs = 25
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_nll, best_st, wait = 1e18, None, 0

    for ep in range(1, epochs + 1):
        model.train()
        for x, ch, cf, y, _ in dl_tr:
            x, ch, cf, y = x.to(device), ch.to(device), cf.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            lam = model(x, ch, cf)
            loss = (lam - y * torch.log(lam + EPS)).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()
        model.eval()
        vn, vc = 0.0, 0
        with torch.no_grad():
            for x, ch, cf, y, _ in dl_vm:
                lam = model(x.to(device), ch.to(device), cf.to(device))
                vn += float((lam - y.to(device) * torch.log(lam + EPS)).mean()) * x.size(0)
                vc += x.size(0)
        vn /= vc
        if vn < best_nll - 1e-5:
            best_nll = vn
            best_st = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if ep >= 10 and wait >= 5:
                break

    model.load_state_dict(best_st)
    model.eval()
    def infer(dl):
        ps, ys, ts = [], [], []
        with torch.no_grad():
            for x, ch, cf, y, t in dl:
                ps.append(model(x.to(device), ch.to(device), cf.to(device)).cpu().numpy())
                ys.append(y.numpy()); ts.append(t.numpy())
        return np.concatenate(ps), np.concatenate(ys), np.concatenate(ts)
    return infer(dl_vt), infer(dl_te)


def eval_metrics(pred, y):
    pred = np.maximum(pred, EPS)
    diff = pred - y
    mse = float(np.mean(diff ** 2))
    rmse = math.sqrt(mse)
    mae = float(np.mean(np.abs(diff)))
    r2 = float(1.0 - mse / max(float(np.var(y)), 1e-9))
    nll = float(np.mean(pred - y * np.log(pred)))
    bias = float(pred.sum() / max(float(y.sum()), 1e-9))
    idx3 = np.argpartition(-pred, 2, axis=1)[:, :3]
    cov3 = float(np.take_along_axis(y, idx3, axis=1).sum() / max(float(y.sum()), 1e-9))
    return dict(R2=r2, RMSE=rmse, MAE=mae, NLL=nll, Top3Cov=cov3, BiasRatio=bias)


def run_da_tta(p_base, y_true, weights, adj, lr, mu, spatial_gamma=0.02, drift_tau=None, delay=1):
    T, N = p_base.shape
    a = np.zeros(N, dtype=np.float64)
    out = np.zeros((T, N), dtype=np.float32)
    gains = np.ones((T, N), dtype=np.float32)
    L_mat = np.eye(N) - adj
    ema_loss = None
    for t in range(T):
        t_m = t - delay
        if t_m >= 0:
            pm = np.maximum(p_base[t_m].astype(np.float64), EPS)
            ym = y_true[t_m].astype(np.float64)
            wm = weights[t_m].astype(np.float64) if weights is not None else np.ones(N)
            lam_init = pm * np.exp(a)
            loss_t = float(np.mean(lam_init - ym * np.log(lam_init + EPS)))
            ema_loss = loss_t if ema_loss is None else (0.95 * ema_loss + 0.05 * loss_t)
            n_steps = 3 if (drift_tau is not None and ema_loss > drift_tau) else 1
            for _ in range(n_steps):
                lam_m = pm * np.exp(a)
                grad = wm * (lam_m - ym) + mu * a + spatial_gamma * (L_mat @ a)
                a -= lr * np.clip(grad, -5.0, 5.0)
                a = np.clip(a, -0.8, 0.8)
        gains[t] = np.exp(a).astype(np.float32)
        out[t] = p_base[t] * gains[t]
    return out, gains


def simulate_dispatch_2h(pred_stream, y_true, dist_km, train_zone_mean,
                         n_vehicles=28, speed_kmh=32.0, service_min=32.0,
                         t_target=8.0, redeploy=True):
    """
    28-ambulance event-driven dispatch simulation on 8 SF Zones (2h decision steps).
    - Step duration = 120 min.
    - At start of each 2h step, proactively redeploy up to 2 idle vehicles to highest predicted demand-deficit zones.
    - Events within the 2h step arrive uniformly in [t_min, t_min + 120) and are dispatched to earliest-arriving ambulance.
    """
    T, N = y_true.shape
    probs = train_zone_mean / train_zone_mean.sum()
    veh_counts = np.floor(probs * n_vehicles).astype(int)
    rem = n_vehicles - veh_counts.sum()
    for idx in np.argsort(-probs)[:rem]:
        veh_counts[idx] += 1

    vehicles = []
    for zid, c in enumerate(veh_counts):
        for _ in range(c):
            vehicles.append([int(zid), 0.0])

    travel_min = (dist_km / speed_kmh) * 60.0 + 1.5  # 1.5 min dispatch turnout
    weights = np.ones((T, N), dtype=np.float32)
    resp_times = []
    redeploy_count = 0
    rng = np.random.default_rng(2026)

    for t in range(T):
        t_min = t * 120.0
        idle_per_zone = np.zeros(N, dtype=int)
        for v in vehicles:
            if v[1] <= t_min:
                idle_per_zone[v[0]] += 1

        has_idle = idle_per_zone > 0
        if has_idle.any():
            tmin_a0 = travel_min[:, has_idle].min(axis=1)
        else:
            soonest = min(vehicles, key=lambda x: x[1])
            tmin_a0 = travel_min[:, soonest[0]] + max(0.0, soonest[1] - t_min)

        c_a0 = np.clip((tmin_a0 - t_target) / t_target, 0.0, 1.0)
        q_i = np.maximum(c_a0 - 0.0, 0.0)
        w = 1.0 + 1.0 * c_a0 + 1.0 * q_i
        weights[t] = (N * w / np.maximum(w.sum(), 1e-9)).astype(np.float32)

        # Proactive redeployment (up to 2 idle vehicles per 2h step if predicted demand/coverage mismatch)
        if redeploy and pred_stream is not None:
            for _ in range(2):
                idle_per_zone = np.zeros(N, dtype=int)
                for v in vehicles:
                    if v[1] <= t_min:
                        idle_per_zone[v[0]] += 1
                if (idle_per_zone > 0).sum() < 2:
                    break
                # Predicted demand per currently positioned vehicle
                demand_per_veh = pred_stream[t] / (idle_per_zone + 0.5)
                dst = int(np.argmax(demand_per_veh))
                src_cands = [z for z in range(N) if idle_per_zone[z] > 0 and z != dst]
                if not src_cands:
                    break
                src = min(src_cands, key=lambda z: pred_stream[t, z] / max(1, idle_per_zone[z]))
                if demand_per_veh[dst] > (pred_stream[t, src] / max(0.5, idle_per_zone[src] - 0.5)) * 1.2:
                    for v in vehicles:
                        if v[0] == src and v[1] <= t_min:
                            v[0] = dst
                            v[1] = t_min + float(travel_min[src, dst]) * 0.5
                            redeploy_count += 1
                            break

        # Dispatch all events in this 2h window
        arrivals = []
        for zid in np.nonzero(y_true[t] > 0)[0]:
            for _ in range(int(y_true[t, zid])):
                arrivals.append((t_min + float(rng.uniform(0.0, 120.0)), int(zid)))
        arrivals.sort(key=lambda x: x[0])

        for arr_t, zid in arrivals:
            best_v, best_arr = None, 1e18
            for v in vehicles:
                on_scene = max(arr_t, v[1]) + float(travel_min[v[0], zid])
                if on_scene < best_arr:
                    best_arr = on_scene
                    best_v = v
            resp_times.append(best_arr - arr_t)
            best_v[0] = zid
            best_v[1] = best_arr + service_min

    rt = np.array(resp_times, dtype=np.float64)
    return weights, dict(
        MeanRespMin=float(rt.mean()),
        MedianRespMin=float(np.median(rt)),
        P90RespMin=float(np.percentile(rt, 90)),
        Timeout10Pct=float((rt > 10.0).mean() * 100.0),
        Timeout15Pct=float((rt > 15.0).mean() * 100.0),
        Redeploys=redeploy_count,
    )


def main():
    global LAT_DEG
    ap = argparse.ArgumentParser()
    ap.add_argument("--unified", default="/hy-tmp/sf_ems_exp/sf_ems_unified.npz",
                    help="unified 1h npz (counts/cal_ext/centroids/nodes)")
    ap.add_argument("--out-dir", default="/hy-tmp/sf_ems_exp/sf_8zones_2h")
    ap.add_argument("--lat", type=float, default=37.77, help="城市纬度，台北 25.05")
    args, _unknown = ap.parse_known_args()
    LAT_DEG = args.lat

    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = build_8zones_2h(args.unified, out_dir)
    print("Zones:", data["zone_names"], flush=True)
    print("Dist_km diag (intra):", np.round(np.diag(data["dist_km"]), 2), flush=True)

    sp = data["splits"]
    tr_mean = data["counts"][sp["train"][0]:sp["train"][1]].mean(0)
    seeds = [20261130, 20261201, 20261202]

    all_metrics = []
    all_disp = []
    sample_plot = None

    for s in seeds:
        (p_vt, y_vt, t_vt), (p_te, y_te, t_te) = train_seed(data, s, device)
        p_vt0, y_vt0 = p_vt[:, 0], y_vt[:, 0]
        p_te0, y_te0 = p_te[:, 0], y_te[:, 0]

        # Zero-GPU baselines (computed once)
        if s == seeds[0]:
            slots = data["spd"] * 7
            wh_sum = np.zeros((slots, 8), dtype=np.float64)
            wh_cnt = np.zeros(slots, dtype=np.float64)
            for t in range(sp["train"][0], sp["train"][1]):
                wh_sum[t % slots] += data["counts"][t]
                wh_cnt[t % slots] += 1.0
            wh = (wh_sum / wh_cnt[:, None]).astype(np.float32)
            p_wh_vt = np.array([wh[t % slots] for t in t_vt])
            g_wh = float(y_vt0.sum() / max(p_wh_vt.sum(), 1e-9))
            p_wh = np.array([wh[t % slots] for t in t_te])
            p_wh_cal = p_wh * g_wh
            p_hist = np.broadcast_to(tr_mean[None, :], p_te0.shape).copy()

        # Static SN calibration on val_tune
        g_sg = float(y_vt0.sum() / max(p_vt0.sum(), 1e-9))
        sn_gain = np.clip((y_vt0.sum(0) + 24 * g_sg * p_vt0.mean(0)) / (p_vt0.sum(0) + 24 * p_vt0.mean(0)), 0.3, 3.0)
        p_te_sn = p_te0 * sn_gain

        # Dispatch weights on val_tune and test
        w_vt, _ = simulate_dispatch_2h(p_vt0 * sn_gain, y_vt0, data["dist_km"], tr_mean, n_vehicles=28)
        w_te, disp_sn = simulate_dispatch_2h(p_te_sn, y_te0, data["dist_km"], tr_mean, n_vehicles=28)

        vt_losses = (p_vt0 - y_vt0 * np.log(np.maximum(p_vt0, EPS))).mean(1)
        drift_tau = float(np.percentile(vt_losses, 80))

        best_cfg, best_nll = (3e-3, 0.02, 0.02), 1e18
        for lr in [1e-3, 3e-3, 1e-2]:
            for mu in [0.02, 0.05, 0.2]:
                pv, _ = run_da_tta(p_vt0, y_vt0, w_vt, data["adj"], lr=lr, mu=mu, spatial_gamma=0.02, drift_tau=drift_tau)
                nll_v = eval_metrics(pv, y_vt0)["NLL"]
                if nll_v < best_nll:
                    best_nll = nll_v
                    best_cfg = (lr, mu, 0.02)

        p_da, gains_da = run_da_tta(p_te0, y_te0, w_te, data["adj"], lr=best_cfg[0], mu=best_cfg[1],
                                    spatial_gamma=best_cfg[2], drift_tau=drift_tau, delay=1)
        p_perm = p_te0 * gains_da[np.random.default_rng(12345).permutation(len(gains_da))]

        m_seed = {
            "hist_mean": eval_metrics(p_hist, y_te0),
            "weekday_slot": eval_metrics(p_wh, y_te0),
            "weekday_slot_cal": eval_metrics(p_wh_cal, y_te0),
            "STCountNet_frozen": eval_metrics(p_te0, y_te0),
            "STCountNet_static_SN": eval_metrics(p_te_sn, y_te0),
            "STCountNet_DA_TTA": eval_metrics(p_da, y_te0),
            "DA_TTA_perm": eval_metrics(p_perm, y_te0),
        }
        all_metrics.append(m_seed)

        _, d_static_noredep = simulate_dispatch_2h(None, y_te0, data["dist_km"], tr_mean, n_vehicles=28, redeploy=False)
        _, d_wh = simulate_dispatch_2h(p_wh_cal, y_te0, data["dist_km"], tr_mean, n_vehicles=28, redeploy=True)
        _, d_fr = simulate_dispatch_2h(p_te0, y_te0, data["dist_km"], tr_mean, n_vehicles=28, redeploy=True)
        _, d_da = simulate_dispatch_2h(p_da, y_te0, data["dist_km"], tr_mean, n_vehicles=28, redeploy=True)
        all_disp.append({
            "Static_NoRedeploy": d_static_noredep,
            "WeekdaySlot_Redeploy": d_wh,
            "STCountNet_Frozen_Redeploy": d_fr,
            "STCountNet_DA_TTA_Redeploy": d_da,
        })
        if s == seeds[0]:
            sample_plot = (y_te0, p_wh, p_te0, p_da, gains_da)
        print(f"Seed {s} | DA-TTA R2={m_seed['STCountNet_DA_TTA']['R2']:.4f} RMSE={m_seed['STCountNet_DA_TTA']['RMSE']:.3f} MAE={m_seed['STCountNet_DA_TTA']['MAE']:.3f} Top3={m_seed['STCountNet_DA_TTA']['Top3Cov']*100:.1f}% | Resp: Static={d_static_noredep['MeanRespMin']:.2f}m -> DA_TTA={d_da['MeanRespMin']:.2f}m", flush=True)

    # 3-seed mean
    mean_m = {k: {mk: float(np.mean([x[k][mk] for x in all_metrics])) for mk in all_metrics[0][k]} for k in all_metrics[0]}
    mean_d = {k: {dk: float(np.mean([x[k][dk] for x in all_disp])) for dk in all_disp[0][k]} for k in all_disp[0]}
    out_json = os.path.join(out_dir, "summary_8zones_2h.json")
    json.dump({"zones": data["zone_names"], "metrics": mean_m, "dispatch_28veh": mean_d}, open(out_json, "w"), indent=2)
    print("\n=== 3-SEED MEAN METRICS (SF 8 Zones x 2h) ===")
    for k, v in mean_m.items():
        print(f"  {k:24s} | R2={v['R2']:.4f} | RMSE={v['RMSE']:.3f} | MAE={v['MAE']:.3f} | NLL={v['NLL']:.3f} | Top3={v['Top3Cov']*100:.1f}% | Bias={v['BiasRatio']:.3f}")
    print("\n=== 28-AMBULANCE DISPATCH SIMULATION ===")
    for k, v in mean_d.items():
        print(f"  {k:28s} | Mean={v['MeanRespMin']:.2f}m | P90={v['P90RespMin']:.2f}m | >10m={v['Timeout10Pct']:.1f}% | >15m={v['Timeout15Pct']:.1f}% | Redeploys={v['Redeploys']:.0f}")

    # Plot clean dashboard figure
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        y_te0, p_wh, p_te0, p_da, gains_da = sample_plot
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=150)

        # Panel 1: Citywide 2-week demand tracking (2h steps, 168 steps = 14 days)
        sl = slice(0, 168)
        x_days = np.arange(168) / 12.0
        axes[0].plot(x_days, y_te0[sl].sum(1), label="Ground Truth", color="#1f2937", lw=1.8)
        axes[0].plot(x_days, p_wh[sl].sum(1), label=f"Weekday-Slot (R2={mean_m['weekday_slot']['R2']:.3f})", color="#9ca3af", ls="--", lw=1.3)
        axes[0].plot(x_days, p_da[sl].sum(1), label=f"STCountNet+DA-TTA (R2={mean_m['STCountNet_DA_TTA']['R2']:.3f})", color="#2563eb", lw=1.8)
        axes[0].set_title("SF Citywide EMS Demand (First 14 Days of 2024)", fontsize=11, fontweight="bold")
        axes[0].set_xlabel("Days in 2024")
        axes[0].set_ylabel("Calls / 2h")
        axes[0].legend(fontsize=8)
        axes[0].grid(alpha=0.25)

        # Panel 2: Online Adaptation Gain Trajectory across 2024
        axes[1].plot(np.arange(len(gains_da)) / 12.0, gains_da.mean(1), color="#dc2626", lw=1.5, label="Mean Online Gain exp(a)")
        axes[1].fill_between(np.arange(len(gains_da)) / 12.0, gains_da.min(1), gains_da.max(1), color="#fca5a5", alpha=0.35, label="Min-Max Across 8 Zones")
        axes[1].axhline(1.0, color="#6b7280", ls=":", lw=1.0)
        axes[1].set_title("DA-TTA Online Gain Adaptation (2024)", fontsize=11, fontweight="bold")
        axes[1].set_xlabel("Days in 2024")
        axes[1].set_ylabel("Multiplicative Gain")
        axes[1].legend(fontsize=8)
        axes[1].grid(alpha=0.25)

        # Panel 3: 28-Ambulance Mean Response Time & Timeout Rate
        labels = ["Static\nNo-Redep", "WeekdaySlot\nRedep", "STCountNet\nFrozen", "STCountNet\n+DA-TTA"]
        keys = ["Static_NoRedeploy", "WeekdaySlot_Redeploy", "STCountNet_Frozen_Redeploy", "STCountNet_DA_TTA_Redeploy"]
        means = [mean_d[k]["MeanRespMin"] for k in keys]
        colors = ["#9ca3af", "#60a5fa", "#3b82f6", "#16a34a"]
        bars = axes[2].bar(labels, means, color=colors, width=0.55)
        for b, m in zip(bars, means):
            axes[2].text(b.get_x() + b.get_width()/2, m + 0.15, f"{m:.2f}m", ha="center", va="bottom", fontsize=9, fontweight="bold")
        axes[2].set_ylim(min(means)*0.85, max(means)*1.12)
        axes[2].set_title("28-Ambulance Mean Response Time", fontsize=11, fontweight="bold")
        axes[2].set_ylabel("Minutes")
        axes[2].grid(axis="y", alpha=0.25)

        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "sf_8zones_2h_dashboard.png"), dpi=150)
        print("Saved dashboard plot!", flush=True)
    except Exception as e:
        print("Plot skipped:", e)


if __name__ == "__main__":
    main()
