#!/usr/bin/env python3
"""
Large-Scale NYC Official FDNY EMS Benchmark Suite (RTX 4080 / CUDA):
  Dataset: 2021-2024 NYC EMS Incident Dispatch Data (~6.32M real incidents,
           31 official FDNY dispatch areas: B1-B5, K1-K7, M1-M9, Q1-Q7, S1-S3)
  Part 1:  31-Zone x 2h Forecasting Benchmark (L=84, d_model=64, 3 seeds, 13 models)
           Evaluates R2, RMSE, MAE, NLL, Top-5 & Top-10 Hotspot Coverage, BiasRatio
  Part 2:  31-Zone x 30m Full GPU STCountNet + DA-TTA + Safe MaskablePPO
           (931 discrete actions = 31*30 + 1, C-accelerated exact event simulator)
           - 6-variant Ablation at 160 ambulances (2024 full-year blind test, ~1.58M events)
           - Fleet-Size Sensitivity across 140, 160, 180, 200 ambulances
"""
import argparse, ctypes, json, math, os, random, subprocess, tempfile, time
from datetime import datetime, timedelta
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

EPS = 1e-6


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


# ==================== DATA LOADING (31 OFFICIAL FDNY ZONES) ====================

def load_nyc_30m(bin_path, meta_path):
    meta = json.loads(open(meta_path, encoding="utf-8").read())
    T, N = int(meta["T"]), int(meta["N"])
    counts = np.fromfile(bin_path, dtype="<f4").reshape(T, N).astype(np.float32)
    travel_min = np.array(meta["travel_min"], dtype=np.float32)
    coords = np.array(meta["coords"], dtype=np.float32)

    # Row-normalized geographic adjacency (Gaussian kernel on travel time, self-loop included)
    sigma = float(np.median(travel_min[travel_min > 5.0]))
    W = np.exp(-((travel_min / max(sigma, 1.0)) ** 2)).astype(np.float32)
    W[travel_min > sigma * 2.0] = 0.0
    np.fill_diagonal(W, 1.0)
    adj = W / np.maximum(W.sum(axis=1, keepdims=True), 1e-6)

    # Calendar [slot_of_day (0..47), day_of_week (0..6)]
    start_dt = datetime.fromisoformat(meta["start_iso"])
    cal_ext = np.zeros((T + 192, 2), dtype=np.int64)
    for t in range(T + 192):
        dt = start_dt + timedelta(minutes=30 * t)
        cal_ext[t, 0] = dt.hour * 2 + (1 if dt.minute >= 30 else 0)
        cal_ext[t, 1] = dt.weekday()

    # Exact calendar splits: 2021-2022 train, 2023H1 val_model, 2023H2 val_ppo/tune, 2024 full-year blind test
    # 2021 (365d) + 2022 (365d) = 730d = 35,040 steps; 2023 (365d) = 17,520 steps; 2024 (366d) = 17,568 steps
    splits_30m = {
        "train": [0, 35040],
        "val_model": [35040, 43800],
        "val_ppo": [43800, 52560],
        "test": [52560, T],
    }
    return dict(counts=counts, cal_ext=cal_ext, adj=adj, travel_min=travel_min,
                coords=coords, zone_names=meta["zones"], meta=meta, splits=splits_30m)


def build_2h_from_30m(d30):
    cnt_30m, cal_30m = d30["counts"], d30["cal_ext"]
    N = cnt_30m.shape[1]
    T_2h = cnt_30m.shape[0] // 4
    counts = cnt_30m[:T_2h * 4].reshape(T_2h, 4, N).sum(1)
    cal_ext = np.zeros((T_2h + 96, 2), dtype=np.int64)
    for t in range(T_2h + 96):
        idx = min(t * 4, cal_30m.shape[0] - 1)
        cal_ext[t, 0] = int(cal_30m[idx, 0] // 4)
        cal_ext[t, 1] = int(cal_30m[idx, 1])

    splits = {
        "train": [0, 8760],
        "val_model": [8760, 10950],
        "val_tune": [10950, 13140],
        "test": [13140, T_2h],
    }
    return dict(counts=counts, cal_ext=cal_ext, adj=d30["adj"],
                zone_names=d30["zone_names"], splits=splits, L=84, H=4, spd=12)


def eval_metrics(pred, y):
    pred = np.maximum(pred, EPS)
    diff = pred - y
    mse = float(np.mean(diff ** 2))
    rmse = math.sqrt(mse)
    mae = float(np.mean(np.abs(diff)))
    r2 = float(1.0 - mse / max(float(np.var(y)), 1e-9))
    nll = float(np.mean(pred - y * np.log(pred)))
    bias = float(pred.sum() / max(float(y.sum()), 1e-9))
    idx5 = np.argpartition(-pred, 4, axis=1)[:, :5]
    cov5 = float(np.take_along_axis(y, idx5, axis=1).sum() / max(float(y.sum()), 1e-9))
    idx10 = np.argpartition(-pred, 9, axis=1)[:, :10]
    cov10 = float(np.take_along_axis(y, idx10, axis=1).sum() / max(float(y.sum()), 1e-9))
    return dict(R2=r2, RMSE=rmse, MAE=mae, NLL=nll, Top5Cov=cov5, Top10Cov=cov10, BiasRatio=bias)


# ==================== MODELS (IDENTICAL ARCHITECTURE TO 8-ZONE SUITE) ====================

class WindowDS(Dataset):
    def __init__(self, counts, cal_ext, starts, L=84, H=4, wh_prior=None):
        self.counts, self.cal, self.starts, self.L, self.H = counts, cal_ext, starts, L, H
        self.wh_prior = wh_prior
    def __len__(self): return len(self.starts)
    def __getitem__(self, i):
        t = int(self.starts[i])
        if self.wh_prior is not None:
            return self.counts[t - self.L:t], self.cal[t - self.L:t], self.cal[t:t + self.H], self.counts[t:t + self.H], self.wh_prior[t:t + self.H], t
        return self.counts[t - self.L:t], self.cal[t - self.L:t], self.cal[t:t + self.H], self.counts[t:t + self.H], t


def cal_to_sincos(cal, spd=12):
    ang_d = 2.0 * math.pi * cal[..., 0].float() / float(spd)
    ang_w = 2.0 * math.pi * cal[..., 1].float() / 7.0
    return torch.stack([torch.sin(ang_d), torch.cos(ang_d), torch.sin(ang_w), torch.cos(ang_w)], dim=-1)


def compute_train_wh_prior(counts, splits, spd=12):
    slots = spd * 7
    wh_sum = np.zeros((slots, counts.shape[1]), np.float64)
    wh_cnt = np.zeros(slots, np.float64)
    for t in range(splits["train"][0], splits["train"][1]):
        wh_sum[t % slots] += counts[t]
        wh_cnt[t % slots] += 1.0
    wh = np.maximum((wh_sum / np.maximum(wh_cnt[:, None], 1.0)).astype(np.float32), 1e-4)
    T = counts.shape[0] + 192
    prior = np.array([wh[t % slots] for t in range(T)], dtype=np.float32)
    return wh, prior


def run_ridge_baseline(data):
    sp, cnt, cal = data["splits"], data["counts"], data["cal_ext"]
    spd, L = data["spd"], data["L"]
    lags = [1, 2, 3, 12, 24, 84]

    def make_xy(lo, hi):
        ts = np.arange(max(lo, L), hi - 4 + 1)
        Xs, Ys = [], []
        for t in ts:
            ang_d = 2.0 * math.pi * cal[t, 0] / float(spd)
            ang_w = 2.0 * math.pi * cal[t, 1] / 7.0
            sc = np.array([math.sin(ang_d), math.cos(ang_d), math.sin(ang_w), math.cos(ang_w)], dtype=np.float32)
            lag_feats = np.stack([cnt[t - l] for l in lags], axis=1)
            sc_rep = np.repeat(sc[None, :], cnt.shape[1], axis=0)
            Xs.append(np.concatenate([lag_feats, sc_rep, np.ones((cnt.shape[1], 1), np.float32)], axis=1))
            Ys.append(cnt[t])
        return np.array(Xs), np.array(Ys), ts

    X_tr, Y_tr, _ = make_xy(*sp["train"])
    X_te, Y_te, _ = make_xy(*sp["test"])
    preds = np.zeros_like(Y_te)
    for j in range(cnt.shape[1]):
        X, y = X_tr[:, j, :], Y_tr[:, j]
        w = np.linalg.solve(X.T @ X + 10.0 * np.eye(X.shape[1]), X.T @ y)
        preds[:, j] = np.maximum(X_te[:, j, :] @ w, EPS)
    return preds


class DLinearNet(nn.Module):
    def __init__(self, L=84, H=4, kernel=13):
        super().__init__()
        self.pad = kernel // 2
        self.pool = nn.AvgPool1d(kernel, stride=1)
        self.lin_s = nn.Linear(L, H)
        self.lin_t = nn.Linear(L, H)
    def forward(self, x, ch, cf):
        xt = x.permute(0, 2, 1)
        trend = self.pool(F.pad(xt, (self.pad, self.pad), mode="replicate"))
        seas = xt - trend
        out = (self.lin_s(seas) + self.lin_t(trend)).permute(0, 2, 1)
        return F.softplus(out) + EPS


class RNNNet(nn.Module):
    def __init__(self, n_nodes, rnn_type="lstm", hidden=128, spd=12):
        super().__init__()
        self.spd = spd
        cls = nn.LSTM if rnn_type == "lstm" else nn.GRU
        self.rnn = cls(n_nodes + 4, hidden, num_layers=2, batch_first=True, dropout=0.1)
        self.head = nn.Linear(hidden + 4, n_nodes)
    def forward(self, x, ch, cf):
        sc_h = cal_to_sincos(ch, self.spd)
        out, _ = self.rnn(torch.cat([x, sc_h], dim=-1))
        sc_f = cal_to_sincos(cf[:, 0], self.spd)
        return F.softplus(self.head(torch.cat([out[:, -1], sc_f], dim=-1))) + EPS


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


class STCountNetPrior(nn.Module):
    def __init__(self, n_nodes, adj, L=84, H=4, spd=12, d_model=64, dilations=(1, 2, 4, 8), dropout=0.15):
        super().__init__()
        self.L, self.H, self.spd = L, H, spd
        self.register_buffer("adj", torch.as_tensor(adj, dtype=torch.float32))
        self.node_emb = nn.Parameter(torch.randn(n_nodes, d_model) * 0.02)
        self.in_proj = nn.Linear(6, d_model)
        self.blocks = nn.ModuleList([GatedSTBlock(d_model, 3, d, dropout) for d in dilations])
        self.head = nn.Sequential(nn.Linear(d_model * 3 + 5, d_model), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x, ch, cf, prior_f):
        B, L, N = x.shape
        sc_h = cal_to_sincos(ch, self.spd).unsqueeze(2).expand(B, L, N, 4)
        feats = torch.cat([x.unsqueeze(-1), torch.log1p(x.clamp(min=0)).unsqueeze(-1), sc_h], dim=-1)
        h = self.in_proj(feats) + self.node_emb.view(1, 1, N, -1)
        for blk in self.blocks:
            h = blk(h, self.adj)
        h_cat = torch.cat([h[:, -1], h[:, -self.spd:].mean(1), h.mean(1)], dim=-1)
        sc_f = cal_to_sincos(cf, self.spd).unsqueeze(2).expand(B, self.H, N, 4)
        log_prior = torch.log(torch.expm1(prior_f.clamp(min=1e-4)) + 1e-6)
        head_in = torch.cat([h_cat.unsqueeze(1).expand(B, self.H, N, -1), sc_f, torch.log1p(prior_f).unsqueeze(-1)], dim=-1)
        delta = self.head(head_in).squeeze(-1)
        return F.softplus(log_prior + delta) + EPS


def train_generic_baseline(data, kind, seed, device):
    set_seed(seed)
    sp, L, H, spd = data["splits"], data["L"], data["H"], data["spd"]
    counts = torch.from_numpy(data["counts"]).float()
    cal = torch.from_numpy(data["cal_ext"]).long()
    mk = lambda s: np.arange(max(sp[s][0], L), sp[s][1] - H + 1)
    dl_tr = DataLoader(WindowDS(counts, cal, mk("train"), L, H), batch_size=128, shuffle=True, drop_last=True)
    dl_vm = DataLoader(WindowDS(counts, cal, mk("val_model"), L, H), batch_size=256, shuffle=False)
    dl_te = DataLoader(WindowDS(counts, cal, mk("test"), L, H), batch_size=256, shuffle=False)

    model = DLinearNet(L, H).to(device) if kind == "dlinear" else RNNNet(counts.shape[1], rnn_type=kind, hidden=128, spd=spd).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    best_nll, best_st, wait = 1e18, None, 0
    for ep in range(1, 25):
        model.train()
        for x, ch, cf, y, _ in dl_tr:
            x, ch, cf, y = x.to(device), ch.to(device), cf.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            lam = model(x, ch, cf)
            yt = y if kind == "dlinear" else y[:, 0]
            loss = (lam - yt * torch.log(lam + EPS)).mean()
            loss.backward(); opt.step()
        model.eval(); vn, vc = 0.0, 0
        with torch.no_grad():
            for x, ch, cf, y, _ in dl_vm:
                x, ch, cf, y = x.to(device), ch.to(device), cf.to(device), y.to(device)
                lam = model(x, ch, cf)
                yt = y if kind == "dlinear" else y[:, 0]
                vn += float((lam - yt * torch.log(lam + EPS)).mean()) * x.size(0); vc += x.size(0)
        if vn / vc < best_nll - 1e-4:
            best_nll = vn / vc; best_st = {k: v.cpu().clone() for k, v in model.state_dict().items()}; wait = 0
        else:
            wait += 1
            if ep >= 8 and wait >= 5: break
    model.load_state_dict(best_st); model.eval()
    ps = []
    with torch.no_grad():
        for x, ch, cf, _, _ in dl_te:
            out = model(x.to(device), ch.to(device), cf.to(device))
            ps.append((out[:, 0] if kind == "dlinear" else out).cpu().numpy())
    return np.concatenate(ps)


def train_stcountnet_prior(data, prior_arr, seed, device, epochs=25):
    set_seed(seed)
    sp, L, H, spd = data["splits"], data["L"], data["H"], data["spd"]
    counts = torch.from_numpy(data["counts"]).float()
    cal = torch.from_numpy(data["cal_ext"]).long()
    prior_t = torch.from_numpy(prior_arr).float()
    mk = lambda s: np.arange(max(sp[s][0], L), sp[s][1] - H + 1)
    dl_tr = DataLoader(WindowDS(counts, cal, mk("train"), L, H, prior_t), batch_size=128, shuffle=True, drop_last=True)
    dl_vm = DataLoader(WindowDS(counts, cal, mk("val_model"), L, H, prior_t), batch_size=256, shuffle=False)
    dl_vt = DataLoader(WindowDS(counts, cal, mk("val_tune"), L, H, prior_t), batch_size=256, shuffle=False)
    dl_te = DataLoader(WindowDS(counts, cal, mk("test"), L, H, prior_t), batch_size=256, shuffle=False)

    model = STCountNetPrior(counts.shape[1], data["adj"], L=L, H=H, spd=spd, d_model=64, dilations=(1, 2, 4, 8)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_nll, best_st, wait = 1e18, None, 0
    for ep in range(1, epochs + 1):
        model.train()
        for x, ch, cf, y, pf, _ in dl_tr:
            x, ch, cf, y, pf = x.to(device), ch.to(device), cf.to(device), y.to(device), pf.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                lam = model(x, ch, cf, pf)
                loss = (lam.float() - y * torch.log(lam.float() + EPS)).mean()
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
        sched.step()
        model.eval(); vn, vc = 0.0, 0
        with torch.no_grad():
            for x, ch, cf, y, pf, _ in dl_vm:
                lam = model(x.to(device), ch.to(device), cf.to(device), pf.to(device))
                vn += float((lam - y.to(device) * torch.log(lam + EPS)).mean()) * x.size(0); vc += x.size(0)
        if vn / vc < best_nll - 1e-5:
            best_nll = vn / vc; best_st = {k: v.cpu().clone() for k, v in model.state_dict().items()}; wait = 0
        else:
            wait += 1
            if ep >= 10 and wait >= 5: break
    model.load_state_dict(best_st); model.eval()
    def infer(dl):
        ps, ys = [], []
        with torch.no_grad():
            for x, ch, cf, y, pf, _ in dl:
                ps.append(model(x.to(device), ch.to(device), cf.to(device), pf.to(device))[:, 0].cpu().numpy())
                ys.append(y[:, 0].numpy())
        return np.concatenate(ps), np.concatenate(ys)
    return infer(dl_vt), infer(dl_te)


def run_da_tta(p_base, y_true, adj, lr=2e-3, mu=0.05, spatial_gamma=0.02, drift_tau=None, delay=1):
    T, N = p_base.shape
    a = np.zeros(N, dtype=np.float64)
    out = np.zeros((T, N), dtype=np.float32)
    gains = np.ones((T, N), dtype=np.float32)
    L_mat = np.eye(N) - adj
    ema = None
    for t in range(T):
        tm = t - delay
        if tm >= 0:
            pm = np.maximum(p_base[tm].astype(np.float64), EPS)
            ym = y_true[tm].astype(np.float64)
            lt = float(np.mean(pm * np.exp(a) - ym * np.log(pm * np.exp(a) + EPS)))
            ema = lt if ema is None else 0.95 * ema + 0.05 * lt
            steps = 3 if (drift_tau is not None and ema > drift_tau) else 1
            for _ in range(steps):
                grad = (pm * np.exp(a) - ym) + mu * a + spatial_gamma * (L_mat @ a)
                a -= lr * np.clip(grad, -5.0, 5.0)
                a = np.clip(a, -0.8, 0.8)
        gains[t] = np.exp(a).astype(np.float32)
        out[t] = p_base[t] * gains[t]
    return out, gains


def run_part1_nyc_2h(d30, out_json_path, device):
    t0 = time.time()
    data = build_2h_from_30m(d30)
    sp, L, H, spd = data["splits"], data["L"], data["H"], data["spd"]
    tr_mean = data["counts"][sp["train"][0]:sp["train"][1]].mean(0)
    te_starts = np.arange(sp["test"][0], sp["test"][1] - H + 1)
    vt_starts = np.arange(sp["val_tune"][0], sp["val_tune"][1] - H + 1)
    y_te0 = data["counts"][te_starts]
    y_vt0 = data["counts"][vt_starts]

    wh, prior_arr = compute_train_wh_prior(data["counts"], sp, spd)
    slots = spd * 7
    p_repeat = data["counts"][te_starts - 1]
    p_ha = np.broadcast_to(tr_mean[None, :], y_te0.shape).copy()
    p_rec7d = np.array([data["counts"][t - L:t].mean(0) for t in te_starts], dtype=np.float32)
    p_ridge = run_ridge_baseline(data)
    p_wh = np.array([wh[t % slots] for t in te_starts])
    g_wh = float(y_vt0.sum() / max(np.array([wh[t % slots] for t in vt_starts]).sum(), 1e-9))
    p_wh_cal = p_wh * g_wh

    results = {
        "1_Repeat_Last": eval_metrics(p_repeat, y_te0),
        "2_Historical_Avg": eval_metrics(p_ha, y_te0),
        "3_Recent_7d": eval_metrics(p_rec7d, y_te0),
        "4_Ridge_Regression": eval_metrics(p_ridge, y_te0),
        "5_Weekday_Slot": eval_metrics(p_wh, y_te0),
        "6_Weekday_Slot_Cal": eval_metrics(p_wh_cal, y_te0),
    }

    seeds = [20261130, 20261201, 20261202]
    m_dl, m_lstm, m_gru, m_fr, m_sn, m_da, m_perm = [], [], [], [], [], [], []
    for s in seeds:
        m_dl.append(eval_metrics(train_generic_baseline(data, "dlinear", s, device), y_te0))
        m_lstm.append(eval_metrics(train_generic_baseline(data, "lstm", s, device), y_te0))
        m_gru.append(eval_metrics(train_generic_baseline(data, "gru", s, device), y_te0))

        (p_vt_st, _), (p_te_st, _) = train_stcountnet_prior(data, prior_arr, s, device, epochs=25)
        m_fr.append(eval_metrics(p_te_st, y_te0))

        g_sg = float(y_vt0.sum() / max(p_vt_st.sum(), 1e-9))
        sn_gain = np.clip((y_vt0.sum(0) + 24 * g_sg * p_vt_st.mean(0)) / (p_vt_st.sum(0) + 24 * p_vt_st.mean(0)), 0.3, 3.0)
        m_sn.append(eval_metrics(p_te_st * sn_gain, y_te0))

        vt_loss = (p_vt_st - y_vt0 * np.log(np.maximum(p_vt_st, EPS))).mean(1)
        tau = float(np.percentile(vt_loss, 80))
        best_cfg, best_nll = (1e-3, 0.05), 1e18
        for lr in [5e-4, 1e-3, 2e-3]:
            for mu in [0.02, 0.05, 0.2]:
                pv, _ = run_da_tta(p_vt_st, y_vt0, data["adj"], lr=lr, mu=mu, spatial_gamma=0.02, drift_tau=tau)
                nv = eval_metrics(pv, y_vt0)["NLL"]
                if nv < best_nll: best_nll = nv; best_cfg = (lr, mu)

        p_da, gains_da = run_da_tta(p_te_st, y_te0, data["adj"], lr=best_cfg[0], mu=best_cfg[1], spatial_gamma=0.02, drift_tau=tau)
        m_da.append(eval_metrics(p_da, y_te0))
        p_perm = p_te_st * gains_da[np.random.default_rng(12345).permutation(len(gains_da))]
        m_perm.append(eval_metrics(p_perm, y_te0))
        print(f"  [NYC-31 Seed {s}] DLinear={m_dl[-1]['R2']:.4f} | LSTM={m_lstm[-1]['R2']:.4f} | GRU={m_gru[-1]['R2']:.4f} | ST-Frozen={m_fr[-1]['R2']:.4f} | ST+DA-TTA={m_da[-1]['R2']:.4f} (Bias={m_da[-1]['BiasRatio']:.3f})", flush=True)

    mean_d = lambda lst: {k: float(np.mean([x[k] for x in lst])) for k in lst[0]}
    results["7_DLinear"] = mean_d(m_dl)
    results["8_LSTM"] = mean_d(m_lstm)
    results["9_GRU"] = mean_d(m_gru)
    results["10_STCountNet_Frozen"] = mean_d(m_fr)
    results["11_STCountNet_StaticSN"] = mean_d(m_sn)
    results["12_STCountNet_DA_TTA"] = mean_d(m_da)
    results["13_DA_TTA_Permuted"] = mean_d(m_perm)

    print(f"\n=== NYC EMS 3-SEED MEAN (31 Official Zones x 2h, 6.32M events, {time.time()-t0:.1f}s) ===", flush=True)
    for k, v in results.items():
        print(f"  {k:24s} | R2={v['R2']:.4f} | RMSE={v['RMSE']:.3f} | MAE={v['MAE']:.3f} | NLL={v['NLL']:.3f} | Top5={v['Top5Cov']*100:.1f}% | Top10={v['Top10Cov']*100:.1f}% | Bias={v['BiasRatio']:.3f}")

    json.dump({"city": "NYC_EMS_31Zones", "total_events_2021_2024": int(d30["meta"]["total_events"]),
               "test_events_2024": int(y_te0.sum()), "zones": data["zone_names"], "prediction": results},
              open(out_json_path, "w", encoding="utf-8"), indent=2)
    return results


# ==================== PART 2: C-ACCELERATED 31-ZONE 30m SAFE RL SIMULATOR ====================

C_SIM_SRC = r"""
#include <math.h>
void sim_step_c(
    int M, int N,
    const double *arr_t, const int *arr_z, int n_arr,
    int *veh_zone, double *veh_free, const int *veh_home,
    const float *travel_min, double service_min, int return_home,
    double *out_resps, double *out_cost
) {
    double cost = 0.0;
    for (int i = 0; i < n_arr; ++i) {
        double at = arr_t[i];
        int zid = arr_z[i];
        int k_best = 0;
        double best_arr = 1e30;
        for (int k = 0; k < M; ++k) {
            double st = veh_free[k] > at ? veh_free[k] : at;
            double on_s = st + (double)travel_min[veh_zone[k] * N + zid];
            if (on_s < best_arr) {
                best_arr = on_s;
                k_best = k;
            }
        }
        double resp = best_arr - at;
        out_resps[i] = resp;
        cost += resp + (resp > 10.0 ? 2.0 : 0.0);
        if (return_home) {
            int h = veh_home[k_best];
            veh_zone[k_best] = h;
            veh_free[k_best] = best_arr + service_min + (double)travel_min[zid * N + h] * 0.4;
        } else {
            veh_zone[k_best] = zid;
            veh_free[k_best] = best_arr + service_min;
        }
    }
    *out_cost = cost / 100.0;
}
"""


def compile_c_sim():
    tmp = tempfile.mkdtemp(prefix="nyc_sim_")
    c_path = os.path.join(tmp, "sim_nyc.c")
    so_path = os.path.join(tmp, "libsim_nyc.so")
    open(c_path, "w").write(C_SIM_SRC)
    subprocess.run(["gcc", "-O3", "-shared", "-fPIC", c_path, "-o", so_path, "-lm"], check=True)
    lib = ctypes.CDLL(so_path)
    lib.sim_step_c.argtypes = [
        ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int), ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_float), ctypes.c_double, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    return lib


class NYCDispatch31Env:
    def __init__(self, y_stream, pred_stream, cal_slice, travel_min, tr_mean, c_lib,
                 n_vehicles=160, min_src_idle=2.0, service_min=35.0, seed=2026):
        self.y, self.pred, self.cal = y_stream, pred_stream, cal_slice
        self.travel_min = np.ascontiguousarray(travel_min, dtype=np.float32)
        self.tr_share = (tr_mean / tr_mean.sum()).astype(np.float32)
        self.N = int(y_stream.shape[1])  # 31
        self.M = int(n_vehicles)
        self.min_src_idle = float(min_src_idle)
        self.service_min = float(service_min)
        self.c_lib = c_lib
        self.T = len(y_stream)
        self.obs_dim = self.N * 6 + 4  # 190
        self.actions = [None] + [(s, d) for s in range(self.N) for d in range(self.N) if s != d]
        self.n_actions = len(self.actions)  # 931
        self.action_src = np.array([-1] + [s for s, _ in self.actions[1:]], dtype=np.int32)
        self.pair_to_act = {pair: idx for idx, pair in enumerate(self.actions) if pair is not None}

        # Pre-generate all ~1.58M arrivals into flat C-contiguous arrays + step offsets
        rng = np.random.default_rng(seed)
        tot = int(np.sum(self.y))
        self.all_arr_t = np.empty(tot, dtype=np.float64)
        self.all_arr_z = np.empty(tot, dtype=np.int32)
        self.step_offsets = np.zeros(self.T + 1, dtype=np.int64)
        pos = 0
        for t in range(self.T):
            t_min = t * 30.0
            row = self.y[t]
            n_t = int(row.sum())
            if n_t > 0:
                zs = np.repeat(np.arange(self.N, dtype=np.int32), row.astype(np.int32))
                ts = t_min + rng.uniform(0.0, 30.0, size=n_t)
                order = np.argsort(ts)
                self.all_arr_t[pos:pos + n_t] = ts[order]
                self.all_arr_z[pos:pos + n_t] = zs[order]
                pos += n_t
            self.step_offsets[t + 1] = pos
        self.resp_buf = np.empty(tot, dtype=np.float64)
        self.reset()

    def reset(self):
        counts = np.floor(self.tr_share * self.M).astype(int)
        # Ensure at least 1 vehicle per zone
        counts = np.maximum(counts, 1)
        diff = self.M - int(counts.sum())
        if diff > 0:
            for idx in np.argsort(-self.tr_share)[:diff]:
                counts[idx] += 1
        elif diff < 0:
            for idx in np.argsort(-counts):
                if diff == 0: break
                if counts[idx] > 1:
                    counts[idx] -= 1; diff += 1
        self.veh_zone = np.empty(self.M, dtype=np.int32)
        self.veh_free = np.zeros(self.M, dtype=np.float64)
        self.veh_home = np.empty(self.M, dtype=np.int32)
        k = 0
        for zid, c in enumerate(counts):
            self.veh_zone[k:k + c] = zid
            self.veh_home[k:k + c] = zid
            k += c
        self.t = 0
        self.redeploys = 0
        return self._get_obs(), self._get_mask()

    def _get_idle_counts(self):
        t_min = self.t * 30.0
        idle_mask = self.veh_free <= t_min
        return np.bincount(self.veh_zone[idle_mask], minlength=self.N).astype(np.float32)

    def _get_mask(self):
        idle = self._get_idle_counts()
        mask = np.zeros(self.n_actions, dtype=bool)
        mask[0] = True
        valid_src = idle >= self.min_src_idle
        mask[1:] = valid_src[self.action_src[1:]]
        return mask

    def _get_obs(self):
        t_min = self.t * 30.0
        idle = self._get_idle_counts()
        total_at = np.bincount(self.veh_zone, minlength=self.N).astype(np.float32)
        wait = np.maximum(0.0, self.veh_free - t_min)
        tmin_z = np.min(wait[:, None] + self.travel_min[self.veh_zone, :], axis=0).astype(np.float32)
        p_30 = self.pred[self.t, 0]
        p_2h = self.pred[self.t].mean(0)
        node_feats = np.stack([idle / 6.0, total_at / 6.0, tmin_z / 30.0, p_30 / 5.0, p_2h / 5.0, self.tr_share * 10.0], axis=1).ravel()
        ang_d = 2.0 * math.pi * self.cal[self.t, 0] / 48.0
        ang_w = 2.0 * math.pi * self.cal[self.t, 1] / 7.0
        glob = np.array([idle.sum() / self.M, math.sin(ang_d), math.cos(ang_d), math.sin(ang_w)], dtype=np.float32)
        return np.concatenate([node_feats, glob]).astype(np.float32)

    def step(self, action_idx, return_home=False):
        t_min = self.t * 30.0
        moved = False
        if action_idx > 0:
            src, dst = self.actions[action_idx]
            cands = np.nonzero((self.veh_zone == src) & (self.veh_free <= t_min))[0]
            if len(cands) > 0:
                k = int(cands[0])
                self.veh_zone[k] = dst
                self.veh_free[k] = t_min + float(self.travel_min[src, dst]) * 0.7
                self.redeploys += 1
                moved = True

        s0, s1 = int(self.step_offsets[self.t]), int(self.step_offsets[self.t + 1])
        n_arr = s1 - s0
        c_cost = ctypes.c_double(0.0)
        if n_arr > 0:
            self.c_lib.sim_step_c(
                self.M, self.N,
                self.all_arr_t[s0:s1].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                self.all_arr_z[s0:s1].ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                n_arr,
                self.veh_zone.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                self.veh_free.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                self.veh_home.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                self.travel_min.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                self.service_min, 1 if return_home else 0,
                self.resp_buf[s0:s1].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.byref(c_cost),
            )

        reward = -float(c_cost.value) - (0.05 if moved else 0.0)
        self.t += 1
        done = (self.t >= self.T)
        if not done:
            return self._get_obs(), self._get_mask(), reward, done
        return np.zeros(self.obs_dim, dtype=np.float32), np.zeros(self.n_actions, dtype=bool), reward, done

    def summary(self):
        rt = self.resp_buf[:int(self.step_offsets[self.T])]
        return dict(
            Events=int(len(rt)),
            MeanRespMin=float(rt.mean()),
            MedianRespMin=float(np.median(rt)),
            P90RespMin=float(np.percentile(rt, 90)),
            Timeout10Pct=float((rt > 10.0).mean() * 100.0),
            Timeout15Pct=float((rt > 15.0).mean() * 100.0),
            Redeploys=int(self.redeploys),
        )


class LargeActorCritic(nn.Module):
    def __init__(self, obs_dim=190, n_actions=931, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
        )
        self.pi = nn.Linear(hidden, n_actions)
        self.v = nn.Linear(hidden, 1)
    def forward(self, obs, mask):
        h = self.net(obs)
        return self.pi(h).masked_fill(~mask, -1e9), self.v(h).squeeze(-1)


def heuristic_action_nyc(env):
    idle = env._get_idle_counts()
    if (idle > 0).sum() < 2:
        return 0
    demand = env.pred[env.t].mean(0)
    score = demand / (idle + 0.5)
    dst = int(np.argmax(score))
    src_cands = np.nonzero((idle >= env.min_src_idle) & (np.arange(env.N) != dst))[0]
    if len(src_cands) == 0:
        return 0
    src_ratios = demand[src_cands] / idle[src_cands]
    src = int(src_cands[int(np.argmin(src_ratios))])
    if score[dst] > (demand[src] / max(0.5, idle[src] - 0.75)) * 1.8:
        return env.pair_to_act[(src, dst)]
    return 0


def eval_heuristic_nyc(env, mode="datta"):
    obs, mask = env.reset(); done = False
    while not done:
        act = heuristic_action_nyc(env) if mode == "datta" else 0
        obs, mask, _, done = env.step(act, return_home=(mode == "reactive_home"))
    return env.summary()


def train_ppo_nyc(env, device, use_bc=True, n_episodes=20):
    set_seed(20261130)
    ac = LargeActorCritic(env.obs_dim, env.n_actions, 256).to(device)
    gamma, lam_gae, clip_eps = 0.98, 0.95, 0.15

    if use_bc:
        obs, mask = env.reset()
        obss, masks, acts, rews = [], [], [], []
        done = False
        while not done:
            act = heuristic_action_nyc(env)
            obss.append(obs); masks.append(mask); acts.append(act)
            obs, mask, r, done = env.step(act)
            rews.append(r)
        rets = np.zeros(len(rews), dtype=np.float32); g = 0.0
        for k in reversed(range(len(rews))):
            g = rews[k] + gamma * g; rets[k] = g
        bc_opt = torch.optim.Adam(ac.parameters(), lr=1e-3)
        dl_bc = DataLoader(torch.utils.data.TensorDataset(
            torch.from_numpy(np.array(obss)), torch.from_numpy(np.array(masks)),
            torch.from_numpy(np.array(acts)).long(), torch.from_numpy(rets)),
            batch_size=512, shuffle=True)
        for _ in range(18):
            for bo, bm, ba, br in dl_bc:
                bo, bm, ba, br = bo.to(device), bm.to(device), ba.to(device), br.to(device)
                logits, val = ac(bo, bm)
                loss = F.cross_entropy(logits, ba) + 0.1 * F.mse_loss(val, br)
                bc_opt.zero_grad(); loss.backward(); bc_opt.step()

    opt = torch.optim.Adam(ac.parameters(), lr=1.5e-4)
    best_resp, best_st = 1e18, None
    for ep in range(1, n_episodes + 1):
        obs, mask = env.reset()
        buf_obs, buf_mask, buf_act, buf_logp, buf_rew, buf_val = [], [], [], [], [], []
        done = False
        while not done:
            with torch.no_grad():
                ot = torch.from_numpy(obs).unsqueeze(0).to(device)
                mt = torch.from_numpy(mask).unsqueeze(0).to(device)
                logits, val = ac(ot, mt)
                dist = torch.distributions.Categorical(logits=logits)
                act = dist.sample(); logp = dist.log_prob(act)
            n_obs, n_mask, rew, done = env.step(int(act.item()))
            buf_obs.append(obs); buf_mask.append(mask); buf_act.append(int(act.item()))
            buf_logp.append(float(logp.item())); buf_rew.append(rew); buf_val.append(float(val.item()))
            obs, mask = n_obs, n_mask
            if len(buf_obs) >= 2190 or done:
                T_b = len(buf_rew); adv = np.zeros(T_b, dtype=np.float32); last_gae = 0.0
                if done:
                    next_val = 0.0
                else:
                    with torch.no_grad():
                        next_val = float(ac(torch.from_numpy(obs).unsqueeze(0).to(device),
                                            torch.from_numpy(mask).unsqueeze(0).to(device))[1].item())
                for k in reversed(range(T_b)):
                    nv = next_val if k == T_b - 1 else buf_val[k + 1]
                    last_gae = (buf_rew[k] + gamma * nv - buf_val[k]) + gamma * lam_gae * last_gae
                    adv[k] = last_gae
                ret = adv + np.array(buf_val, dtype=np.float32)
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                b_obs = torch.from_numpy(np.array(buf_obs)).to(device)
                b_mk = torch.from_numpy(np.array(buf_mask)).to(device)
                b_act = torch.from_numpy(np.array(buf_act)).long().to(device)
                b_oldlp = torch.from_numpy(np.array(buf_logp)).float().to(device)
                b_adv = torch.from_numpy(adv).float().to(device)
                b_ret = torch.from_numpy(ret).float().to(device)
                for _ in range(4):
                    logits, vals = ac(b_obs, b_mk)
                    dist = torch.distributions.Categorical(logits=logits)
                    ratio = torch.exp(dist.log_prob(b_act) - b_oldlp)
                    loss = (-torch.min(ratio * b_adv, torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * b_adv).mean()
                            + 0.5 * F.mse_loss(vals, b_ret) - 0.002 * dist.entropy().mean())
                    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(ac.parameters(), 0.5); opt.step()
                buf_obs.clear(); buf_mask.clear(); buf_act.clear(); buf_logp.clear(); buf_rew.clear(); buf_val.clear()
        sm = env.summary()
        if sm["MeanRespMin"] < best_resp:
            best_resp = sm["MeanRespMin"]; best_st = {k: v.cpu().clone() for k, v in ac.state_dict().items()}
    if best_st is not None:
        ac.load_state_dict(best_st)
    return ac


def eval_ppo_nyc(env, ac, device):
    ac.eval(); obs, mask = env.reset(); done = False
    while not done:
        with torch.no_grad():
            logits, _ = ac(torch.from_numpy(obs).unsqueeze(0).to(device),
                           torch.from_numpy(mask).unsqueeze(0).to(device))
            act = int(torch.argmax(logits, dim=-1).item())
        obs, mask, _, done = env.step(act)
    return env.summary()


def run_part2_nyc_30m(d30, out_dir, device):
    print("\n=== PART 2: NYC EMS 31-Zone 30m Full GPU STCountNet + 931-Action MaskablePPO ===", flush=True)
    counts_np, cal_np, adj, travel_min = d30["counts"], d30["cal_ext"], d30["adj"], d30["travel_min"]
    sp = d30["splits"]
    N = counts_np.shape[1]

    L, H, spd = 96, 4, 48
    _, prior_30m = compute_train_wh_prior(counts_np, sp, spd=48)
    counts_t = torch.from_numpy(counts_np).float()
    counts_pad = torch.cat([counts_t, counts_t[-H:]], dim=0)
    cal_t = torch.from_numpy(cal_np).long()
    prior_t = torch.from_numpy(prior_30m).float()
    mk = lambda s: np.arange(max(sp[s][0], L), sp[s][1] - H + 1)

    dl_tr = DataLoader(WindowDS(counts_pad, cal_t, mk("train"), L, H, prior_t), batch_size=256, shuffle=True, drop_last=True)
    dl_vm = DataLoader(WindowDS(counts_pad, cal_t, mk("val_model"), L, H, prior_t), batch_size=512, shuffle=False)
    dl_vp = DataLoader(WindowDS(counts_pad, cal_t, np.arange(sp["val_ppo"][0], sp["val_ppo"][1]), L, H, prior_t), batch_size=512, shuffle=False)
    dl_te = DataLoader(WindowDS(counts_pad, cal_t, np.arange(sp["test"][0], sp["test"][1]), L, H, prior_t), batch_size=512, shuffle=False)

    set_seed(20261130)
    model = STCountNetPrior(N, adj, L=L, H=H, spd=spd, d_model=64, dilations=(1, 2, 4, 8, 16)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=15)
    best_nll, best_st, wait = 1e18, None, 0
    t0 = time.time()
    for ep in range(1, 16):
        model.train()
        for x, ch, cf, y, pf, _ in dl_tr:
            x, ch, cf, y, pf = x.to(device), ch.to(device), cf.to(device), y.to(device), pf.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                lam = model(x, ch, cf, pf)
                loss = (lam.float() - y * torch.log(lam.float() + EPS)).mean()
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
        sched.step()
        model.eval(); vn, vc = 0.0, 0
        with torch.no_grad():
            for x, ch, cf, y, pf, _ in dl_vm:
                lam = model(x.to(device), ch.to(device), cf.to(device), pf.to(device))
                vn += float((lam - y.to(device) * torch.log(lam + EPS)).mean()) * x.size(0); vc += x.size(0)
        if vn / vc < best_nll - 1e-5:
            best_nll = vn / vc; best_st = {k: v.cpu().clone() for k, v in model.state_dict().items()}; wait = 0
        else:
            wait += 1
            if ep >= 7 and wait >= 4: break
    model.load_state_dict(best_st); model.eval()
    torch.save(best_st, os.path.join(out_dir, "stcountnet_nyc31_30m_best.pt"))

    def infer(dl):
        ps = []
        with torch.no_grad():
            for x, ch, cf, _, pf, _ in dl:
                ps.append(model(x.to(device), ch.to(device), cf.to(device), pf.to(device)).cpu().numpy())
        return np.concatenate(ps)

    p_23_raw, p_24_raw = infer(dl_vp), infer(dl_te)
    y_23 = counts_np[sp["val_ppo"][0]:sp["val_ppo"][1]]
    y_24 = counts_np[sp["test"][0]:sp["test"][1]]
    cal_23 = cal_np[sp["val_ppo"][0]:sp["val_ppo"][1]]
    cal_24 = cal_np[sp["test"][0]:sp["test"][1]]
    tr_mean = counts_np[sp["train"][0]:sp["train"][1]].mean(0)

    def apply_datta_30m(p_raw, y_true, a_init=None):
        T_s, _, N_s = p_raw.shape
        a = np.zeros(N_s, dtype=np.float64) if a_init is None else a_init.copy()
        out = np.zeros_like(p_raw)
        L_mat = np.eye(N_s) - adj
        for t in range(T_s):
            if t - 1 >= 0:
                pm = np.maximum(p_raw[t - 1, 0].astype(np.float64), EPS)
                ym = y_true[t - 1].astype(np.float64)
                grad = (pm * np.exp(a) - ym) + 0.05 * a + 0.02 * (L_mat @ a)
                a -= 1e-3 * np.clip(grad, -3.0, 3.0)
                a = np.clip(a, -0.7, 0.7)
            out[t] = p_raw[t] * np.exp(a)[None, :].astype(np.float32)
        return out, a

    p_23_da, a_end = apply_datta_30m(p_23_raw, y_23)
    p_24_da, _ = apply_datta_30m(p_24_raw, y_24, a_end)
    print(f"[NYC-31 30m STCountNet+DA-TTA] trained in {time.time()-t0:.1f}s | 2024 Bias {p_24_raw[:,0].sum()/y_24.sum():.3f} -> {p_24_da[:,0].sum()/y_24.sum():.3f}", flush=True)

    c_lib = compile_c_sim()
    print("[C Simulator] Compiled libsim_nyc.so successfully.", flush=True)

    # 2A. 6-Variant Ablation at 160 ambulances (realistic FDNY peak tour scale)
    ablation = {}
    env_te_m2 = NYCDispatch31Env(y_24, p_24_da, cal_24, travel_min, tr_mean, c_lib, n_vehicles=160, min_src_idle=2.0)
    env_te_m1 = NYCDispatch31Env(y_24, p_24_da, cal_24, travel_min, tr_mean, c_lib, n_vehicles=160, min_src_idle=1.0)
    ablation["1_Static_Proportional"] = eval_heuristic_nyc(env_te_m2, mode="static")
    ablation["2_Heuristic_DATTA_30m"] = eval_heuristic_nyc(env_te_m2, mode="datta")
    print(f"  [NYC Ablation 160v] 1_Static_Proportional    | Mean={ablation['1_Static_Proportional']['MeanRespMin']:.2f}m | P90={ablation['1_Static_Proportional']['P90RespMin']:.2f}m | >10m={ablation['1_Static_Proportional']['Timeout10Pct']:.1f}% | Moves=0", flush=True)
    print(f"  [NYC Ablation 160v] 2_Heuristic_DATTA_30m    | Mean={ablation['2_Heuristic_DATTA_30m']['MeanRespMin']:.2f}m | P90={ablation['2_Heuristic_DATTA_30m']['P90RespMin']:.2f}m | >10m={ablation['2_Heuristic_DATTA_30m']['Timeout10Pct']:.1f}% | Moves={ablation['2_Heuristic_DATTA_30m']['Redeploys']}", flush=True)

    for name, use_bc, min_idle in [
        ("3_PPO_NoMask_NoBC", False, 1.0),
        ("4_PPO_Mask_NoBC", False, 2.0),
        ("5_PPO_BC_NoMask", True, 1.0),
        ("6_MaskablePPO_Full", True, 2.0),
    ]:
        env_tr = NYCDispatch31Env(y_23, p_23_da, cal_23, travel_min, tr_mean, c_lib, n_vehicles=160, min_src_idle=min_idle)
        ac = train_ppo_nyc(env_tr, device, use_bc=use_bc, n_episodes=20)
        if name == "6_MaskablePPO_Full":
            torch.save(ac.state_dict(), os.path.join(out_dir, "maskable_ppo_nyc31_160v.pt"))
        env_eval = env_te_m2 if min_idle >= 2.0 else env_te_m1
        ablation[name] = eval_ppo_nyc(env_eval, ac, device)
        print(f"  [NYC Ablation 160v] {name:24s} | Mean={ablation[name]['MeanRespMin']:.2f}m | P90={ablation[name]['P90RespMin']:.2f}m | >10m={ablation[name]['Timeout10Pct']:.1f}% | Moves={ablation[name]['Redeploys']}", flush=True)

    # 2B. Fleet-Size Sensitivity across 140, 160, 180, 200 ambulances
    sensitivity = {}
    for nv in [140, 160, 180, 200]:
        env_tr = NYCDispatch31Env(y_23, p_23_da, cal_23, travel_min, tr_mean, c_lib, n_vehicles=nv, min_src_idle=2.0)
        env_te = NYCDispatch31Env(y_24, p_24_da, cal_24, travel_min, tr_mean, c_lib, n_vehicles=nv, min_src_idle=2.0)
        ac = train_ppo_nyc(env_tr, device, use_bc=True, n_episodes=20)
        sensitivity[str(nv)] = {
            "Reactive_ReturnHome": eval_heuristic_nyc(env_te, mode="reactive_home"),
            "Static_Proportional": eval_heuristic_nyc(env_te, mode="static"),
            "Heuristic_DATTA_30m": eval_heuristic_nyc(env_te, mode="datta"),
            "MaskablePPO_Full": eval_ppo_nyc(env_te, ac, device),
        }
        s_nv = sensitivity[str(nv)]
        print(f"  [NYC Sens {nv:3d}v] React={s_nv['Reactive_ReturnHome']['MeanRespMin']:.2f}m | Static={s_nv['Static_Proportional']['MeanRespMin']:.2f}m | Heur={s_nv['Heuristic_DATTA_30m']['MeanRespMin']:.2f}m ({s_nv['Heuristic_DATTA_30m']['Redeploys']}) | PPO={s_nv['MaskablePPO_Full']['MeanRespMin']:.2f}m ({s_nv['MaskablePPO_Full']['Redeploys']})", flush=True)

    out_path = os.path.join(out_dir, "nyc31_ablation_sensitivity.json")
    json.dump({"ablation_160v": ablation, "sensitivity": sensitivity}, open(out_path, "w"), indent=2)
    return ablation, sensitivity


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin-path", required=True)
    ap.add_argument("--meta-path", required=True)
    ap.add_argument("--out-dir", default="/hy-tmp/nyc31_suite/outputs")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] {device}", flush=True)

    d30 = load_nyc_30m(args.bin_path, args.meta_path)
    print(f"[Loaded NYC EMS] shape={d30['counts'].shape} | total_events={int(d30['counts'].sum()):,} | 2024_events={int(d30['counts'][d30['splits']['test'][0]:].sum()):,}", flush=True)
    run_part1_nyc_2h(d30, os.path.join(args.out_dir, "nyc31_baselines_2h.json"), device)
    run_part2_nyc_30m(d30, args.out_dir, device)
    print("\n=== ALL NYC-31 LARGE-SCALE GPU EXPERIMENTS COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
