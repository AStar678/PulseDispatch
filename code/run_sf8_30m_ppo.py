#!/usr/bin/env python3
"""
SF 8 Dispatch Zones | 30-Minute Decision Interval | 20 Ambulances
Compare:
  1. Reactive_ReturnHome
  2. Static_Equal
  3. Static_Proportional
  4. Heuristic_WeekdaySlot_30m
  5. Heuristic_DATTA_30m
  6. MaskablePPO_DATTA_30m (trained on 2023, blind-tested on 2024)
"""
import os, re, csv, gzip, json, math, time, random, argparse
import datetime
from collections import Counter
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

EPS = 1e-6

# 经度→公里 的纬度缩放系数（--lat 覆盖，台北 25.05）
LAT_DEG = 37.77


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


# ==================== 1. Build 30-min x 8 Zones Data ====================

def build_8zones_30m(raw_gz, unified_npz, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    cache = os.path.join(out_dir, "sf_8zones_30m.npz")
    if os.path.exists(cache):
        d = np.load(cache, allow_pickle=True)
        return {k: d[k] for k in d.files}

    u = np.load(unified_npz, allow_pickle=True)
    cnt_1h = u["counts"]
    cen_39 = u["centroids"]
    nodes_39 = [str(x) for x in u["nodes"]]

    # Same 8-zone clustering as 2h benchmark
    G = 8
    tr_vol_39 = cnt_1h[:17520].mean(0)
    centers = [cen_39[np.argmax(tr_vol_39)]]
    for _ in range(G - 1):
        dist = np.min([((cen_39 - c) ** 2).sum(1) for c in centers], axis=0)
        centers.append(cen_39[np.argmax(dist)])
    centers = np.array(centers)
    assign = np.argmin(((cen_39[:, None, :] - centers[None, :, :]) ** 2).sum(2), axis=1)
    nb_to_zone = {nodes_39[i]: int(assign[i]) for i in range(len(nodes_39))}

    zone_cen = np.zeros((G, 2), dtype=np.float32)
    zone_intra_km = np.zeros(G, dtype=np.float32)
    for z in range(G):
        members = np.where(assign == z)[0]
        w = np.maximum(tr_vol_39[members], 1e-6)
        zone_cen[z] = (cen_39[members] * w[:, None]).sum(0) / w.sum()
        dlat = (cen_39[members, 0] - zone_cen[z, 0]) * 111.0
        dlon = (cen_39[members, 1] - zone_cen[z, 1]) * 111.0 * math.cos(math.radians(LAT_DEG))
        dkm = np.sqrt(dlat ** 2 + dlon ** 2)
        zone_intra_km[z] = max(1.2, float((dkm * w).sum() / w.sum()) + 0.8)

    dlat = (zone_cen[:, None, 0] - zone_cen[None, :, 0]) * 111.0
    dlon = (zone_cen[:, None, 1] - zone_cen[None, :, 1]) * 111.0 * math.cos(math.radians(LAT_DEG))
    dist_km = np.sqrt(dlat ** 2 + dlon ** 2).astype(np.float32)
    for z in range(G):
        dist_km[z, z] = zone_intra_km[z]

    sigma = float(np.median(dist_km[dist_km > 0]))
    W = np.exp(-(dist_km ** 2) / (2.0 * (0.5 * sigma) ** 2))
    deg = W.sum(1)
    dinv = 1.0 / np.sqrt(np.maximum(deg, 1e-6))
    adj = (dinv[:, None] * W * dinv[None, :]).astype(np.float32)

    # Parse raw events into 30-min bins (70128 steps = 35064h * 2)
    t0_dt = datetime.datetime(2021, 1, 1, 0, 0, 0)
    T_30m = 35064 * 2
    counts = np.zeros((T_30m, G), dtype=np.float32)

    with gzip.open(raw_gz, "rt", encoding="utf-8", errors="ignore") as f:
        for row in csv.DictReader(f):
            dt_s = row.get("received_dttm", "")
            if len(dt_s) < 19: continue
            try: dt = datetime.datetime.strptime(dt_s[:19], "%Y-%m-%dT%H:%M:%S")
            except: continue
            step = int((dt - t0_dt).total_seconds() // 1800)
            if not (0 <= step < T_30m): continue
            nb = row.get("neighborhoods_analysis_boundaries", "").strip()
            z = nb_to_zone.get(nb, -1)
            if z >= 0:
                counts[step, z] += 1.0

    # Calendar [slot_of_day 0..47, weekday 0..6]
    cal_ext = np.zeros((T_30m + 192, 2), dtype=np.int64)
    for t in range(T_30m + 192):
        dt = t0_dt + datetime.timedelta(minutes=30 * t)
        cal_ext[t, 0] = dt.hour * 2 + (dt.minute // 30)
        cal_ext[t, 1] = dt.weekday()

    # Splits (30m steps):
    # train: 2021-2022 [0, 35040)
    # val_2023: 2023 [35040, 52560)  (first half for STCountNet val_model, full 2023 for PPO training!)
    # test_2024: 2024 [52560, 70128)
    splits = json.dumps({
        "train": [0, 35040],
        "val_model": [35040, 43800],
        "val_ppo": [35040, 52560],
        "test": [52560, 70128],
    })
    np.savez_compressed(cache, counts=counts, cal_ext=cal_ext, dist_km=dist_km, adj=adj, splits=splits)
    d = np.load(cache, allow_pickle=True)
    return {k: d[k] for k in d.files}


# ==================== 2. 30-min STCountNet + DA-TTA ====================

class WindowDS(Dataset):
    def __init__(self, counts, cal_ext, starts, L=96, H=4):
        self.counts, self.cal, self.starts, self.L, self.H = counts, cal_ext, starts, L, H
    def __len__(self): return len(self.starts)
    def __getitem__(self, i):
        t = int(self.starts[i])
        return self.counts[t - self.L:t], self.cal[t - self.L:t], self.cal[t:t + self.H], self.counts[t:t + self.H], t


def cal_to_sincos(cal, spd=48):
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
        return self.norm(res + self.drop(self.g_lin(torch.einsum("ij,bljd->blid", adj, ht))))


class STCountNet(nn.Module):
    def __init__(self, n_nodes, adj, mu_node, L=96, H=4, spd=48, d_model=64, dropout=0.1):
        super().__init__()
        self.L, self.H, self.spd = L, H, spd
        self.register_buffer("adj", torch.as_tensor(adj, dtype=torch.float32))
        self.node_emb = nn.Parameter(torch.randn(n_nodes, d_model) * 0.02)
        self.in_proj = nn.Linear(6, d_model)
        self.blocks = nn.ModuleList([GatedSTBlock(d_model, 3, d, dropout) for d in [1, 2, 4, 8, 16]])
        self.head = nn.Sequential(nn.Linear(d_model * 3 + 4, d_model), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, 1))
        nn.init.zeros_(self.head[-1].weight); nn.init.zeros_(self.head[-1].bias)
        self.node_bias = nn.Parameter(torch.as_tensor(np.log(np.expm1(np.maximum(mu_node, 1e-4) + 1e-6)), dtype=torch.float32))
    def forward(self, x, ch, cf):
        B, L, N = x.shape
        sc_h = cal_to_sincos(ch, self.spd).unsqueeze(2).expand(B, L, N, 4)
        feats = torch.cat([x.unsqueeze(-1), torch.log1p(x.clamp(min=0)).unsqueeze(-1), sc_h], dim=-1)
        h = self.in_proj(feats) + self.node_emb.view(1, 1, N, -1)
        for blk in self.blocks: h = blk(h, self.adj)
        h_cat = torch.cat([h[:, -1], h[:, -self.spd:].mean(1), h.mean(1)], dim=-1)
        sc_f = cal_to_sincos(cf, self.spd)
        logits = self.head(torch.cat([h_cat.unsqueeze(1).expand(B, self.H, N, -1), sc_f.unsqueeze(2).expand(B, self.H, N, 4)], dim=-1)).squeeze(-1)
        return F.softplus(logits + self.node_bias.view(1, 1, N)) + EPS


def train_and_adapt_30m(data, device, out_dir):
    cache = os.path.join(out_dir, "stcountnet_30m_preds.npz")
    if os.path.exists(cache):
        d = np.load(cache)
        return {k: d[k] for k in d.files}

    set_seed(20261130)
    sp = json.loads(str(data["splits"]))
    L, H, spd = 96, 4, 48
    counts = torch.from_numpy(data["counts"]).float()
    counts_pad = torch.cat([counts, counts[-H:]], dim=0)
    cal = torch.from_numpy(data["cal_ext"]).long()
    mk = lambda s: np.arange(max(sp[s][0], L), sp[s][1] - H + 1)

    dl_tr = DataLoader(WindowDS(counts_pad, cal, mk("train"), L, H), batch_size=256, shuffle=True, drop_last=True)
    dl_vm = DataLoader(WindowDS(counts_pad, cal, mk("val_model"), L, H), batch_size=512, shuffle=False)
    dl_vp = DataLoader(WindowDS(counts_pad, cal, np.arange(sp["val_ppo"][0], sp["val_ppo"][1]), L, H), batch_size=512, shuffle=False)
    dl_te = DataLoader(WindowDS(counts_pad, cal, np.arange(sp["test"][0], sp["test"][1]), L, H), batch_size=512, shuffle=False)

    mu_node = data["counts"][sp["train"][0]:sp["train"][1]].mean(0)
    model = STCountNet(8, data["adj"], mu_node, L, H, spd).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=18)
    best_nll, best_st, wait = 1e18, None, 0
    t0 = time.time()

    for ep in range(1, 19):
        model.train()
        for x, ch, cf, y, _ in dl_tr:
            x, ch, cf, y = x.to(device), ch.to(device), cf.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                lam = model(x, ch, cf)
                loss = (lam.float() - y * torch.log(lam.float() + EPS)).mean()
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
        sched.step()
        model.eval(); vn, vc = 0.0, 0
        with torch.no_grad():
            for x, ch, cf, y, _ in dl_vm:
                lam = model(x.to(device), ch.to(device), cf.to(device))
                vn += float((lam - y.to(device) * torch.log(lam + EPS)).mean()) * x.size(0); vc += x.size(0)
        if vn / vc < best_nll - 1e-5:
            best_nll = vn / vc; best_st = {k: v.cpu().clone() for k, v in model.state_dict().items()}; wait = 0
        else:
            wait += 1
            if ep >= 8 and wait >= 4: break

    model.load_state_dict(best_st); model.eval()
    def infer(dl):
        ps = []
        with torch.no_grad():
            for x, ch, cf, _, _ in dl:
                ps.append(model(x.to(device), ch.to(device), cf.to(device)).cpu().numpy())
        return np.concatenate(ps)

    p_2023_raw = infer(dl_vp)  # (17520, 4, 8)
    p_2024_raw = infer(dl_te)  # (17568, 4, 8)
    y_2023 = data["counts"][sp["val_ppo"][0]:sp["val_ppo"][1]]
    y_2024 = data["counts"][sp["test"][0]:sp["test"][1]]

    # Causal DA-TTA sequentially across 2023 -> 2024
    def apply_datta(p_raw, y_true, a_init=None):
        T, H_s, N = p_raw.shape
        a = np.zeros(N, dtype=np.float64) if a_init is None else a_init.copy()
        out = np.zeros_like(p_raw)
        L_mat = np.eye(N) - data["adj"]
        lr, mu, sg = 2e-3, 0.05, 0.02
        for t in range(T):
            if t - 1 >= 0:
                pm = np.maximum(p_raw[t - 1, 0].astype(np.float64), EPS)
                ym = y_true[t - 1].astype(np.float64)
                grad = (pm * np.exp(a) - ym) + mu * a + sg * (L_mat @ a)
                a -= lr * np.clip(grad, -3.0, 3.0)
                a = np.clip(a, -0.7, 0.7)
            out[t] = p_raw[t] * np.exp(a)[None, :].astype(np.float32)
        return out, a

    p_2023_da, a_end = apply_datta(p_2023_raw, y_2023)
    p_2024_da, _ = apply_datta(p_2024_raw, y_2024, a_end)

    # Weekday-slot 30m baseline
    slots = 48 * 7
    wh_sum = np.zeros((slots, 8), np.float64); wh_cnt = np.zeros(slots, np.float64)
    for t in range(sp["train"][0], sp["train"][1]):
        wh_sum[t % slots] += data["counts"][t]; wh_cnt[t % slots] += 1.0
    wh = (wh_sum / wh_cnt[:, None]).astype(np.float32)
    t23 = np.arange(sp["val_ppo"][0], sp["val_ppo"][1])
    t24 = np.arange(sp["test"][0], sp["test"][1])
    p_2023_wh = np.array([wh[t % slots] for t in t23])
    g_wh = float(y_2023.sum() / max(p_2023_wh.sum(), 1e-9))
    p_2024_wh = np.array([wh[t % slots] for t in t24]) * g_wh

    print(f"[30m STCountNet+DA-TTA] trained in {time.time()-t0:.1f}s | 2024 Frozen Bias={p_2024_raw[:,0].sum()/y_2024.sum():.3f} -> DA-TTA Bias={p_2024_da[:,0].sum()/y_2024.sum():.3f}", flush=True)
    np.savez_compressed(cache, p_2023_da=p_2023_da, p_2024_da=p_2024_da, p_2024_wh=p_2024_wh, y_2023=y_2023, y_2024=y_2024)
    return dict(p_2023_da=p_2023_da, p_2024_da=p_2024_da, p_2024_wh=p_2024_wh, y_2023=y_2023, y_2024=y_2024)


# ==================== 3. 30-min Dispatch Environment & MaskablePPO ====================

class Dispatch30mEnv:
    """Fast 30-minute dispatch & proactive redeployment simulator (N=8 zones, M=20 vehicles)."""
    def __init__(self, y_stream, pred_stream, cal_slice, dist_km, tr_mean, n_vehicles=20, seed=2026):
        self.y = y_stream
        self.pred = pred_stream  # (T, 4, 8)
        self.cal = cal_slice     # (T, 2)
        self.dist_km = dist_km
        self.tr_share = (tr_mean / tr_mean.sum()).astype(np.float32)
        self.N = 8
        self.M = n_vehicles
        self.travel_min = (dist_km / 30.0) * 60.0 + 1.5
        self.service_min = 34.0
        self.T = len(y_stream)
        self.seed = seed

        # Action map: 0 = No-Op, 1..56 = (src, dst) with src != dst
        self.actions = [None]
        for s in range(self.N):
            for d in range(self.N):
                if s != d:
                    self.actions.append((s, d))
        self.n_actions = len(self.actions)

        # Pre-generate deterministic arrival schedule for reproducible fair comparison
        rng = np.random.default_rng(seed)
        self.arrivals_by_step = []
        for t in range(self.T):
            t_min = t * 30.0
            arr = []
            for zid in np.nonzero(self.y[t] > 0)[0]:
                for _ in range(int(self.y[t, zid])):
                    arr.append((t_min + float(rng.uniform(0.0, 30.0)), int(zid)))
            arr.sort(key=lambda x: x[0])
            self.arrivals_by_step.append(arr)

        self.reset()

    def reset(self):
        counts = np.floor(self.tr_share * self.M).astype(int)
        for idx in np.argsort(-self.tr_share)[:(self.M - counts.sum())]:
            counts[idx] += 1
        self.veh_zone = np.zeros(self.M, dtype=np.int64)
        self.veh_free = np.zeros(self.M, dtype=np.float64)
        self.veh_home = np.zeros(self.M, dtype=np.int64)
        k = 0
        for zid, c in enumerate(counts):
            for _ in range(c):
                self.veh_zone[k] = zid
                self.veh_home[k] = zid
                k += 1
        self.t = 0
        self.resp_times = []
        self.redeploys = 0
        return self._get_obs(), self._get_mask()

    def _get_idle_counts(self):
        t_min = self.t * 30.0
        idle = np.zeros(self.N, dtype=np.float32)
        for k in range(self.M):
            if self.veh_free[k] <= t_min:
                idle[self.veh_zone[k]] += 1.0
        return idle

    def _get_mask(self):
        idle = self._get_idle_counts()
        mask = np.zeros(self.n_actions, dtype=bool)
        mask[0] = True
        for a_idx in range(1, self.n_actions):
            src, _ = self.actions[a_idx]
            if idle[src] >= 2.0:
                mask[a_idx] = True
        return mask

    def _get_obs(self):
        t_min = self.t * 30.0
        idle = self._get_idle_counts()
        total_at = np.bincount(self.veh_zone, minlength=self.N).astype(np.float32)
        # Earliest expected response time per zone
        wait = np.maximum(0.0, self.veh_free - t_min)  # (M,)
        tmin_z = np.min(wait[:, None] + self.travel_min[self.veh_zone, :], axis=0).astype(np.float32)
        p_30 = self.pred[self.t, 0]
        p_2h = self.pred[self.t].mean(0)
        node_feats = np.stack([
            idle / 5.0,
            total_at / 5.0,
            tmin_z / 30.0,
            p_30 / 5.0,
            p_2h / 5.0,
            self.tr_share,
        ], axis=1).ravel()  # 48
        ang_d = 2.0 * math.pi * self.cal[self.t, 0] / 48.0
        ang_w = 2.0 * math.pi * self.cal[self.t, 1] / 7.0
        glob = np.array([idle.sum() / self.M, math.sin(ang_d), math.cos(ang_d), math.sin(ang_w)], dtype=np.float32)
        return np.concatenate([node_feats, glob]).astype(np.float32)  # 52

    def step(self, action_idx, return_home=False):
        t_min = self.t * 30.0
        moved = False
        if action_idx > 0:
            src, dst = self.actions[action_idx]
            for k in range(self.M):
                if self.veh_zone[k] == src and self.veh_free[k] <= t_min:
                    self.veh_zone[k] = dst
                    self.veh_free[k] = t_min + float(self.travel_min[src, dst]) * 0.7
                    self.redeploys += 1
                    moved = True
                    break

        step_resps = []
        for arr_t, zid in self.arrivals_by_step[self.t]:
            # Vectorized nearest-arrival vehicle selection
            start_t = np.maximum(arr_t, self.veh_free)
            on_scene = start_t + self.travel_min[self.veh_zone, zid]
            k_best = int(np.argmin(on_scene))
            best_arr = float(on_scene[k_best])
            resp = best_arr - arr_t
            step_resps.append(resp)
            self.resp_times.append(resp)
            if return_home:
                h = self.veh_home[k_best]
                self.veh_zone[k_best] = h
                self.veh_free[k_best] = best_arr + self.service_min + float(self.travel_min[zid, h]) * 0.4
            else:
                self.veh_zone[k_best] = zid
                self.veh_free[k_best] = best_arr + self.service_min

        # Reward: negative response time + timeout penalty - small move cost
        if step_resps:
            r_arr = np.array(step_resps)
            cost = float(np.sum(r_arr + 2.0 * (r_arr > 10.0))) / 100.0
        else:
            cost = 0.0
        reward = -cost - (0.10 if moved else 0.0)

        self.t += 1
        done = (self.t >= self.T)
        if not done:
            return self._get_obs(), self._get_mask(), reward, done
        return np.zeros(52, dtype=np.float32), np.zeros(self.n_actions, dtype=bool), reward, done

    def summary(self):
        rt = np.array(self.resp_times, dtype=np.float64)
        return dict(
            MeanRespMin=float(rt.mean()),
            MedianRespMin=float(np.median(rt)),
            P90RespMin=float(np.percentile(rt, 90)),
            Timeout10Pct=float((rt > 10.0).mean() * 100.0),
            Timeout15Pct=float((rt > 15.0).mean() * 100.0),
            Redeploys=int(self.redeploys),
        )


class ActorCritic(nn.Module):
    def __init__(self, obs_dim=52, n_actions=57, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
        )
        self.pi = nn.Linear(hidden, n_actions)
        self.v = nn.Linear(hidden, 1)

    def forward(self, obs, mask):
        h = self.net(obs)
        logits = self.pi(h).masked_fill(~mask, -1e9)
        return logits, self.v(h).squeeze(-1)



def collect_heuristic_demos(env, gamma=0.98):
    obs, mask = env.reset()
    obss, masks, acts, rews = [], [], [], []
    done = False
    while not done:
        act = 0
        idle = env._get_idle_counts()
        if (idle > 0).sum() >= 2:
            demand = env.pred[env.t].mean(0)
            score = demand / (idle + 0.25)
            dst = int(np.argmax(score))
            src_cands = [z for z in range(env.N) if idle[z] >= 2 and z != dst]
            if src_cands:
                src = min(src_cands, key=lambda z: demand[z] / idle[z])
                if score[dst] > (demand[src] / (idle[src] - 0.75)) * 1.8:
                    act = env.actions.index((src, dst))
        obss.append(obs); masks.append(mask); acts.append(act)
        obs, mask, r, done = env.step(act, return_home=False)
        rews.append(r)
    # Discounted returns for value warm-start
    rets = np.zeros(len(rews), dtype=np.float32)
    g = 0.0
    for k in reversed(range(len(rews))):
        g = rews[k] + gamma * g
        rets[k] = g
    sm = env.summary()
    print(f"  [BC Demo 2023] Mean={sm['MeanRespMin']:.2f}m >10m={sm['Timeout10Pct']:.1f}% Moves={sm['Redeploys']}", flush=True)
    return np.array(obss), np.array(masks), np.array(acts), rets


def train_maskable_ppo(env, device, n_episodes=30, batch_steps=2190, ppo_epochs=4, lr=1.5e-4):
    device = torch.device('cpu')
    set_seed(20261130)
    ac = ActorCritic(52, env.n_actions, 128).to(device)
    gamma, lam_gae, clip_eps = 0.98, 0.95, 0.15

    # Behavior Cloning + Value Warm-Start on 2023 Heuristic Demonstrations
    d_obs, d_mk, d_act, d_ret = collect_heuristic_demos(env, gamma=gamma)
    bc_opt = torch.optim.Adam(ac.parameters(), lr=1e-3)
    ds_bc = torch.utils.data.TensorDataset(
        torch.from_numpy(d_obs), torch.from_numpy(d_mk),
        torch.from_numpy(d_act).long(), torch.from_numpy(d_ret)
    )
    dl_bc = DataLoader(ds_bc, batch_size=512, shuffle=True)
    for _ in range(25):
        for bo, bm, ba, br in dl_bc:
            logits, val = ac(bo, bm)
            loss = F.cross_entropy(logits, ba) + 0.25 * F.mse_loss(val, br)
            bc_opt.zero_grad(); loss.backward(); bc_opt.step()

    opt = torch.optim.Adam(ac.parameters(), lr=lr)

    t0 = time.time()
    best_resp = 1e18
    best_st = None
    for ep in range(1, n_episodes + 1):
        obs, mask = env.reset()
        buf_obs, buf_mask, buf_act, buf_logp, buf_rew, buf_val = [], [], [], [], [], []
        done = False
        while not done:
            ob_t = torch.from_numpy(obs).unsqueeze(0).to(device)
            mk_t = torch.from_numpy(mask).unsqueeze(0).to(device)
            with torch.no_grad():
                logits, val = ac(ob_t, mk_t)
                dist = torch.distributions.Categorical(logits=logits)
                act = dist.sample()
                logp = dist.log_prob(act)
            n_obs, n_mask, rew, done = env.step(int(act.item()))
            buf_obs.append(obs); buf_mask.append(mask); buf_act.append(int(act.item()))
            buf_logp.append(float(logp.item())); buf_rew.append(rew); buf_val.append(float(val.item()))
            obs, mask = n_obs, n_mask

            if len(buf_obs) >= batch_steps or done:
                # Compute GAE
                T_b = len(buf_rew)
                adv = np.zeros(T_b, dtype=np.float32)
                last_gae = 0.0
                next_val = 0.0 if done else float(ac(torch.from_numpy(obs).unsqueeze(0).to(device),
                                                       torch.from_numpy(mask).unsqueeze(0).to(device))[1].item())
                for k in reversed(range(T_b)):
                    nv = next_val if k == T_b - 1 else buf_val[k + 1]
                    delta = buf_rew[k] + gamma * nv - buf_val[k]
                    last_gae = delta + gamma * lam_gae * last_gae
                    adv[k] = last_gae
                ret = adv + np.array(buf_val, dtype=np.float32)
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)

                b_obs = torch.from_numpy(np.array(buf_obs)).to(device)
                b_mk = torch.from_numpy(np.array(buf_mask)).to(device)
                b_act = torch.from_numpy(np.array(buf_act)).long().to(device)
                b_oldlp = torch.from_numpy(np.array(buf_logp)).float().to(device)
                b_adv = torch.from_numpy(adv).float().to(device)
                b_ret = torch.from_numpy(ret).float().to(device)

                for _ in range(ppo_epochs):
                    logits, vals = ac(b_obs, b_mk)
                    dist = torch.distributions.Categorical(logits=logits)
                    new_lp = dist.log_prob(b_act)
                    ratio = torch.exp(new_lp - b_oldlp)
                    s1 = ratio * b_adv
                    s2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * b_adv
                    loss_pi = -torch.min(s1, s2).mean()
                    loss_v = 0.5 * F.mse_loss(vals, b_ret)
                    loss_ent = -0.002 * dist.entropy().mean()
                    loss = loss_pi + 0.5 * loss_v + loss_ent
                    opt.zero_grad(); loss.backward()
                    torch.nn.utils.clip_grad_norm_(ac.parameters(), 0.5); opt.step()

                buf_obs.clear(); buf_mask.clear(); buf_act.clear(); buf_logp.clear(); buf_rew.clear(); buf_val.clear()

        sm = env.summary()
        if sm['MeanRespMin'] < best_resp:
            best_resp = sm['MeanRespMin']
            best_st = {k: v.clone() for k, v in ac.state_dict().items()}
        if ep % 3 == 0 or ep == 1:
            print(f"  [PPO ep {ep:2d}/{n_episodes}] 2023 Val Mean={sm['MeanRespMin']:.2f}m P90={sm['P90RespMin']:.2f}m >10m={sm['Timeout10Pct']:.1f}% Moves={sm['Redeploys']} ({time.time()-t0:.1f}s)", flush=True)
    if best_st is not None:
        ac.load_state_dict(best_st)
    return ac


def eval_heuristic_30m(env, mode="datta"):
    obs, mask = env.reset()
    done = False
    while not done:
        act = 0
        if mode in ("weekday", "datta"):
            idle = env._get_idle_counts()
            if (idle > 0).sum() >= 2:
                # 2h lookahead demand vs current idle vehicles
                demand = env.pred[env.t].mean(0)
                score = demand / (idle + 0.25)
                dst = int(np.argmax(score))
                src_cands = [z for z in range(env.N) if idle[z] >= 2 and z != dst]
                if src_cands:
                    src = min(src_cands, key=lambda z: demand[z] / idle[z])
                    if score[dst] > (demand[src] / (idle[src] - 0.75)) * 1.8:
                        act = env.actions.index((src, dst))
        obs, mask, _, done = env.step(act, return_home=(mode == "reactive_home"))
    return env.summary()


def eval_ppo_30m(env, ac, device):
    ac.eval()
    obs, mask = env.reset()
    done = False
    while not done:
        with torch.no_grad():
            logits, _ = ac(torch.from_numpy(obs).unsqueeze(0).to(device),
                           torch.from_numpy(mask).unsqueeze(0).to(device))
            act = int(torch.argmax(logits, dim=-1).item())
        obs, mask, _, done = env.step(act, return_home=False)
    return env.summary()


def main():
    global LAT_DEG
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default=None,
                    help="直接加载已构建的 8 大区 30min npz（跳过原始事件解析）")
    ap.add_argument("--raw-gz", default="/hy-tmp/sf_ems_exp/sf_ems_2021_2024.csv.gz")
    ap.add_argument("--unified", default="/hy-tmp/sf_ems_exp/sf_ems_unified.npz")
    ap.add_argument("--out-dir", default="/hy-tmp/sf_ems_exp/sf_8zones_30m_ppo")
    ap.add_argument("--lat", type=float, default=37.77, help="城市纬度，台北 25.05")
    ap.add_argument("--vehicles", type=int, default=20, help="调度车队规模")
    args, _unknown = ap.parse_known_args()
    LAT_DEG = args.lat
    NV = args.vehicles

    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.npz:
        _d = np.load(args.npz, allow_pickle=True)
        data = {k: _d[k] for k in _d.files}
        print(f"[data] 直接加载 {args.npz}: counts={data['counts'].shape}", flush=True)
    else:
        data = build_8zones_30m(args.raw_gz, args.unified, out_dir)
    preds = train_and_adapt_30m(data, device, out_dir)

    sp = json.loads(str(data["splits"]))
    tr_mean = data["counts"][sp["train"][0]:sp["train"][1]].mean(0)
    cal_2023 = data["cal_ext"][sp["val_ppo"][0]:sp["val_ppo"][1]]
    cal_2024 = data["cal_ext"][sp["test"][0]:sp["test"][1]]

    # Train MaskablePPO on 2023
    env_train = Dispatch30mEnv(preds["y_2023"], preds["p_2023_da"], cal_2023, data["dist_km"], tr_mean, n_vehicles=NV)
    ac = train_maskable_ppo(env_train, torch.device('cpu'), n_episodes=30)

    # Evaluate all strategies on 2024 blind test (20 ambulances, 30-min decisions)
    p_wh_4 = np.repeat(preds["p_2024_wh"][:, None, :], 4, axis=1)
    env_test_da = Dispatch30mEnv(preds["y_2024"], preds["p_2024_da"], cal_2024, data["dist_km"], tr_mean, n_vehicles=NV)
    env_test_wh = Dispatch30mEnv(preds["y_2024"], p_wh_4, cal_2024, data["dist_km"], tr_mean, n_vehicles=NV)

    # Equal vehicles baseline
    env_eq = Dispatch30mEnv(preds["y_2024"], preds["p_2024_da"], cal_2024, data["dist_km"], np.ones(8, np.float32), n_vehicles=NV)

    results = {
        "1_Reactive_ReturnHome": eval_heuristic_30m(env_test_da, mode="reactive_home"),
        "2_Static_Equal": eval_heuristic_30m(env_eq, mode="static"),
        "3_Static_Proportional": eval_heuristic_30m(env_test_da, mode="static"),
        "4_Heuristic_WeekdaySlot_30m": eval_heuristic_30m(env_test_wh, mode="weekday"),
        "5_Heuristic_DATTA_30m": eval_heuristic_30m(env_test_da, mode="datta"),
        "6_MaskablePPO_DATTA_30m": eval_ppo_30m(env_test_da, ac, torch.device('cpu')),
    }

    print("\n=== 2024 BLIND TEST: 30-MIN DISPATCH (20 AMBULANCES, SF 8 ZONES) ===", flush=True)
    for k, v in results.items():
        print(f"  {k:28s} | Mean={v['MeanRespMin']:.2f}m | Med={v['MedianRespMin']:.2f}m | P90={v['P90RespMin']:.2f}m | >10m={v['Timeout10Pct']:.1f}% | >15m={v['Timeout15Pct']:.1f}% | Moves={v['Redeploys']}")

    json.dump(results, open(os.path.join(out_dir, "ppo_30m_results.json"), "w"), indent=2)

    # Plot comparison
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.0), dpi=150)
    names = ["Reactive\nHome", "Static\nEqual", "Static\nProp", "Heuristic\nWeekday", "Heuristic\nDA-TTA", "MaskablePPO\n+ DA-TTA"]
    keys = list(results.keys())
    means = [results[k]["MeanRespMin"] for k in keys]
    t10 = [results[k]["Timeout10Pct"] for k in keys]
    cols = ["#ef4444", "#9ca3af", "#6b7280", "#60a5fa", "#3b82f6", "#16a34a"]

    b1 = ax1.bar(names, means, color=cols, width=0.55)
    for b, m in zip(b1, means):
        ax1.text(b.get_x() + b.get_width()/2, m + 0.25, f"{m:.2f}m", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax1.set_ylim(0, max(means) * 1.15)
    ax1.set_title("Mean Response Time (30-min Decision, 20 Vehicles)", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Minutes (Lower is Better)")
    ax1.grid(axis="y", alpha=0.25)

    b2 = ax2.bar(names, t10, color=cols, width=0.55)
    for b, v in zip(b2, t10):
        ax2.text(b.get_x() + b.get_width()/2, v + 0.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax2.set_ylim(0, max(t10) * 1.15)
    ax2.set_title("Timeout Rate > 10 min (2024 Full Year)", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Percentage % (Lower is Better)")
    ax2.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "ppo_30m_comparison.png"), dpi=150)
    print("Saved ppo_30m_comparison.png!", flush=True)


if __name__ == "__main__":
    main()
