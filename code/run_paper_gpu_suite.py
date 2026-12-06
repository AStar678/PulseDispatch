#!/usr/bin/env python3
"""
Full GPU Paper Experiment Suite (RTX 4080 / CUDA):
  Part 1: 8-Zone x 2h Prediction Baselines (Twin-Cities & Taipei, L=84, d_model=64, 3 seeds)
          Repeat_Last, Historical_Avg, Recent_7d, Ridge, Weekday_Slot, Weekday_Slot_Cal,
          DLinear, LSTM, GRU, STCountNet (Frozen / StaticSN / DA-TTA / Permuted)
  Part 2: Twin-Cities 30m Full STCountNet + DA-TTA + MaskablePPO Ablation (14 veh)
          & Fleet-Size Sensitivity (12, 14, 16, 18 vehicles) on 2024 blind test
"""
import argparse, json, math, os, random, time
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


def load_2h_from_30m_npz(npz_path):
    d = np.load(npz_path, allow_pickle=True)
    cnt_30m = d["counts"].astype(np.float32)
    cal_30m = d["cal_ext"].astype(np.int64)
    adj = d["adj"].astype(np.float32)
    dist_km = d["dist_km"].astype(np.float32)
    zone_names = [str(x) for x in d["zone_names"]] if "zone_names" in d.files else [f"Z{i}" for i in range(8)]

    T_2h = cnt_30m.shape[0] // 4
    counts = cnt_30m[:T_2h * 4].reshape(T_2h, 4, 8).sum(1)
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
    return dict(counts=counts, cal_ext=cal_ext, adj=adj, dist_km=dist_km,
                zone_names=zone_names, splits=splits, L=84, H=4, spd=12)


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
    X_te, Y_te, t_te = make_xy(*sp["test"])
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
        # x: (B, L, N)
        xt = x.permute(0, 2, 1)  # (B, N, L)
        trend = self.pool(F.pad(xt, (self.pad, self.pad), mode="replicate"))
        seas = xt - trend
        out = (self.lin_s(seas) + self.lin_t(trend)).permute(0, 2, 1)
        return F.softplus(out) + EPS


class RNNNet(nn.Module):
    def __init__(self, n_nodes, rnn_type="lstm", hidden=64, spd=12):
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
    """STCountNet anchored to training-split weekly-slot prior so it learns spatiotemporal deviations cleanly."""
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
    sp = data["splits"]
    L, H, spd = data["L"], data["H"], data["spd"]
    counts = torch.from_numpy(data["counts"]).float()
    cal = torch.from_numpy(data["cal_ext"]).long()
    mk = lambda s: np.arange(max(sp[s][0], L), sp[s][1] - H + 1)
    dl_tr = DataLoader(WindowDS(counts, cal, mk("train"), L, H), batch_size=128, shuffle=True, drop_last=True)
    dl_vm = DataLoader(WindowDS(counts, cal, mk("val_model"), L, H), batch_size=256, shuffle=False)
    dl_te = DataLoader(WindowDS(counts, cal, mk("test"), L, H), batch_size=256, shuffle=False)

    if kind == "dlinear":
        model = DLinearNet(L, H).to(device)
    else:
        model = RNNNet(counts.shape[1], rnn_type=kind, hidden=64, spd=spd).to(device)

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
    sp = data["splits"]
    L, H, spd = data["L"], data["H"], data["spd"]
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
            lam = model(x, ch, cf, pf)
            loss = (lam - y * torch.log(lam + EPS)).mean()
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


def run_da_tta(p_base, y_true, adj, lr=3e-3, mu=0.05, spatial_gamma=0.02, drift_tau=None, delay=1):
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


def run_part1_city(npz_path, out_json_path, city_label, device):
    t0 = time.time()
    data = load_2h_from_30m_npz(npz_path)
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
        best_cfg, best_nll = (2e-3, 0.05), 1e18
        for lr in [1e-3, 2e-3, 5e-3]:
            for mu in [0.02, 0.05, 0.2]:
                pv, _ = run_da_tta(p_vt_st, y_vt0, data["adj"], lr=lr, mu=mu, spatial_gamma=0.02, drift_tau=tau)
                nv = eval_metrics(pv, y_vt0)["NLL"]
                if nv < best_nll: best_nll = nv; best_cfg = (lr, mu)

        p_da, gains_da = run_da_tta(p_te_st, y_te0, data["adj"], lr=best_cfg[0], mu=best_cfg[1], spatial_gamma=0.02, drift_tau=tau)
        m_da.append(eval_metrics(p_da, y_te0))
        p_perm = p_te_st * gains_da[np.random.default_rng(12345).permutation(len(gains_da))]
        m_perm.append(eval_metrics(p_perm, y_te0))
        print(f"  [{city_label} Seed {s}] DLinear={m_dl[-1]['R2']:.4f} | LSTM={m_lstm[-1]['R2']:.4f} | GRU={m_gru[-1]['R2']:.4f} | ST-Frozen={m_fr[-1]['R2']:.4f} | ST+DA-TTA={m_da[-1]['R2']:.4f} (Bias={m_da[-1]['BiasRatio']:.3f})", flush=True)

    mean_d = lambda lst: {k: float(np.mean([x[k] for x in lst])) for k in lst[0]}
    results["7_DLinear"] = mean_d(m_dl)
    results["8_LSTM"] = mean_d(m_lstm)
    results["9_GRU"] = mean_d(m_gru)
    results["10_STCountNet_Frozen"] = mean_d(m_fr)
    results["11_STCountNet_StaticSN"] = mean_d(m_sn)
    results["12_STCountNet_DA_TTA"] = mean_d(m_da)
    results["13_DA_TTA_Permuted"] = mean_d(m_perm)

    print(f"\n=== {city_label} 3-SEED MEAN (8 Zones x 2h, {time.time()-t0:.1f}s) ===", flush=True)
    for k, v in results.items():
        print(f"  {k:24s} | R2={v['R2']:.4f} | RMSE={v['RMSE']:.3f} | MAE={v['MAE']:.3f} | NLL={v['NLL']:.3f} | Top3={v['Top3Cov']*100:.1f}% | Bias={v['BiasRatio']:.3f}")

    json.dump({"city": city_label, "zones": data["zone_names"], "prediction": results}, open(out_json_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    return results


# ==================== PART 2: 30m Full GPU STCountNet + MaskablePPO Ablation & Sensitivity ====================

class Dispatch30mEnv:
    def __init__(self, y_stream, pred_stream, cal_slice, dist_km, tr_mean, n_vehicles=14, min_src_idle=2.0, seed=2026):
        self.y, self.pred, self.cal, self.dist_km = y_stream, pred_stream, cal_slice, dist_km
        self.tr_share = (tr_mean / tr_mean.sum()).astype(np.float32)
        self.N, self.M, self.min_src_idle = 8, n_vehicles, float(min_src_idle)
        self.travel_min = (dist_km / 30.0) * 60.0 + 1.5
        self.service_min = 34.0
        self.T = len(y_stream)
        self.actions = [None] + [(s, d) for s in range(self.N) for d in range(self.N) if s != d]
        self.n_actions = len(self.actions)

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
                self.veh_zone[k] = zid; self.veh_home[k] = zid; k += 1
        self.t = 0; self.resp_times = []; self.redeploys = 0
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
            if idle[self.actions[a_idx][0]] >= self.min_src_idle:
                mask[a_idx] = True
        return mask

    def _get_obs(self):
        t_min = self.t * 30.0
        idle = self._get_idle_counts()
        total_at = np.bincount(self.veh_zone, minlength=self.N).astype(np.float32)
        wait = np.maximum(0.0, self.veh_free - t_min)
        tmin_z = np.min(wait[:, None] + self.travel_min[self.veh_zone, :], axis=0).astype(np.float32)
        p_30, p_2h = self.pred[self.t, 0], self.pred[self.t].mean(0)
        node_feats = np.stack([idle / 3.0, total_at / 3.0, tmin_z / 30.0, p_30 / 2.0, p_2h / 2.0, self.tr_share], axis=1).ravel()
        ang_d = 2.0 * math.pi * self.cal[self.t, 0] / 48.0
        ang_w = 2.0 * math.pi * self.cal[self.t, 1] / 7.0
        glob = np.array([idle.sum() / self.M, math.sin(ang_d), math.cos(ang_d), math.sin(ang_w)], dtype=np.float32)
        return np.concatenate([node_feats, glob]).astype(np.float32)

    def step(self, action_idx, return_home=False):
        t_min = self.t * 30.0
        moved = False
        if action_idx > 0:
            src, dst = self.actions[action_idx]
            for k in range(self.M):
                if self.veh_zone[k] == src and self.veh_free[k] <= t_min:
                    self.veh_zone[k] = dst
                    self.veh_free[k] = t_min + float(self.travel_min[src, dst]) * 0.7
                    self.redeploys += 1; moved = True; break

        step_resps = []
        for arr_t, zid in self.arrivals_by_step[self.t]:
            start_t = np.maximum(arr_t, self.veh_free)
            on_scene = start_t + self.travel_min[self.veh_zone, zid]
            k_best = int(np.argmin(on_scene))
            best_arr = float(on_scene[k_best])
            resp = best_arr - arr_t
            step_resps.append(resp); self.resp_times.append(resp)
            if return_home:
                h = self.veh_home[k_best]
                self.veh_zone[k_best] = h
                self.veh_free[k_best] = best_arr + self.service_min + float(self.travel_min[zid, h]) * 0.4
            else:
                self.veh_zone[k_best] = zid
                self.veh_free[k_best] = best_arr + self.service_min

        cost = float(np.sum(np.array(step_resps) + 2.0 * (np.array(step_resps) > 10.0))) / 100.0 if step_resps else 0.0
        reward = -cost - (0.05 if moved else 0.0)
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
        self.net = nn.Sequential(nn.Linear(obs_dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh())
        self.pi = nn.Linear(hidden, n_actions)
        self.v = nn.Linear(hidden, 1)
    def forward(self, obs, mask):
        h = self.net(obs)
        return self.pi(h).masked_fill(~mask, -1e9), self.v(h).squeeze(-1)


def eval_heuristic_30m(env, mode="datta"):
    obs, mask = env.reset(); done = False
    while not done:
        act = 0
        if mode == "datta":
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
        obs, mask, _, done = env.step(act, return_home=(mode == "reactive_home"))
    return env.summary()


def train_ppo_variant(env, use_bc=True, n_episodes=25):
    set_seed(20261130)
    ac = ActorCritic(52, env.n_actions, 128)
    gamma, lam_gae, clip_eps = 0.98, 0.95, 0.15

    if use_bc:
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
                src_cands = [z for z in range(env.N) if idle[z] >= env.min_src_idle and z != dst]
                if src_cands:
                    src = min(src_cands, key=lambda z: demand[z] / idle[z])
                    if score[dst] > (demand[src] / max(0.5, idle[src] - 0.75)) * 1.8:
                        act = env.actions.index((src, dst))
            obss.append(obs); masks.append(mask); acts.append(act)
            obs, mask, r, done = env.step(act)
            rews.append(r)
        rets = np.zeros(len(rews), dtype=np.float32); g = 0.0
        for k in reversed(range(len(rews))):
            g = rews[k] + gamma * g; rets[k] = g
        bc_opt = torch.optim.Adam(ac.parameters(), lr=1e-3)
        dl_bc = DataLoader(torch.utils.data.TensorDataset(torch.from_numpy(np.array(obss)), torch.from_numpy(np.array(masks)), torch.from_numpy(np.array(acts)).long(), torch.from_numpy(rets)), batch_size=512, shuffle=True)
        for _ in range(20):
            for bo, bm, ba, br in dl_bc:
                logits, val = ac(bo, bm)
                loss = F.cross_entropy(logits, ba) + 0.25 * F.mse_loss(val, br)
                bc_opt.zero_grad(); loss.backward(); bc_opt.step()

    opt = torch.optim.Adam(ac.parameters(), lr=1.5e-4)
    best_resp, best_st = 1e18, None
    for ep in range(1, n_episodes + 1):
        obs, mask = env.reset()
        buf_obs, buf_mask, buf_act, buf_logp, buf_rew, buf_val = [], [], [], [], [], []
        done = False
        while not done:
            with torch.no_grad():
                logits, val = ac(torch.from_numpy(obs).unsqueeze(0), torch.from_numpy(mask).unsqueeze(0))
                dist = torch.distributions.Categorical(logits=logits)
                act = dist.sample(); logp = dist.log_prob(act)
            n_obs, n_mask, rew, done = env.step(int(act.item()))
            buf_obs.append(obs); buf_mask.append(mask); buf_act.append(int(act.item()))
            buf_logp.append(float(logp.item())); buf_rew.append(rew); buf_val.append(float(val.item()))
            obs, mask = n_obs, n_mask
            if len(buf_obs) >= 2190 or done:
                T_b = len(buf_rew); adv = np.zeros(T_b, dtype=np.float32); last_gae = 0.0
                next_val = 0.0 if done else float(ac(torch.from_numpy(obs).unsqueeze(0), torch.from_numpy(mask).unsqueeze(0))[1].item())
                for k in reversed(range(T_b)):
                    nv = next_val if k == T_b - 1 else buf_val[k + 1]
                    last_gae = (buf_rew[k] + gamma * nv - buf_val[k]) + gamma * lam_gae * last_gae
                    adv[k] = last_gae
                ret = adv + np.array(buf_val, dtype=np.float32)
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                b_obs, b_mk = torch.from_numpy(np.array(buf_obs)), torch.from_numpy(np.array(buf_mask))
                b_act, b_oldlp = torch.from_numpy(np.array(buf_act)).long(), torch.from_numpy(np.array(buf_logp)).float()
                b_adv, b_ret = torch.from_numpy(adv).float(), torch.from_numpy(ret).float()
                for _ in range(4):
                    logits, vals = ac(b_obs, b_mk)
                    dist = torch.distributions.Categorical(logits=logits)
                    ratio = torch.exp(dist.log_prob(b_act) - b_oldlp)
                    loss = -torch.min(ratio * b_adv, torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * b_adv).mean() + 0.5 * F.mse_loss(vals, b_ret) - 0.002 * dist.entropy().mean()
                    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(ac.parameters(), 0.5); opt.step()
                buf_obs.clear(); buf_mask.clear(); buf_act.clear(); buf_logp.clear(); buf_rew.clear(); buf_val.clear()
        sm = env.summary()
        if sm["MeanRespMin"] < best_resp:
            best_resp = sm["MeanRespMin"]; best_st = {k: v.clone() for k, v in ac.state_dict().items()}
    if best_st is not None:
        ac.load_state_dict(best_st)
    return ac


def eval_ppo_30m(env, ac):
    ac.eval(); obs, mask = env.reset(); done = False
    while not done:
        with torch.no_grad():
            logits, _ = ac(torch.from_numpy(obs).unsqueeze(0), torch.from_numpy(mask).unsqueeze(0))
            act = int(torch.argmax(logits, dim=-1).item())
        obs, mask, _, done = env.step(act)
    return env.summary()


def run_part2_shuangbei_30m(npz_path, out_dir, device):
    print("\n=== PART 2: Twin-Cities 30m Full GPU STCountNet + PPO Ablation & Sensitivity ===", flush=True)
    d = np.load(npz_path, allow_pickle=True)
    counts_np = d["counts"].astype(np.float32)
    cal_np = d["cal_ext"].astype(np.int64)
    dist_km = d["dist_km"].astype(np.float32)
    adj = d["adj"].astype(np.float32)
    sp = json.loads(str(d["splits"]))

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
    model = STCountNetPrior(8, adj, L=L, H=H, spd=spd, d_model=64, dilations=(1, 2, 4, 8, 16)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=18)
    best_nll, best_st, wait = 1e18, None, 0
    t0 = time.time()
    for ep in range(1, 19):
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
            if ep >= 8 and wait >= 4: break
    model.load_state_dict(best_st); model.eval()
    torch.save(best_st, os.path.join(out_dir, "stcountnet_shuangbei_30m_best.pt"))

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
        T, _, N = p_raw.shape
        a = np.zeros(N, dtype=np.float64) if a_init is None else a_init.copy()
        out = np.zeros_like(p_raw)
        L_mat = np.eye(N) - adj
        for t in range(T):
            if t - 1 >= 0:
                pm = np.maximum(p_raw[t - 1, 0].astype(np.float64), EPS)
                ym = y_true[t - 1].astype(np.float64)
                grad = (pm * np.exp(a) - ym) + 0.05 * a + 0.02 * (L_mat @ a)
                a -= 2e-3 * np.clip(grad, -3.0, 3.0)
                a = np.clip(a, -0.7, 0.7)
            out[t] = p_raw[t] * np.exp(a)[None, :].astype(np.float32)
        return out, a

    p_23_da, a_end = apply_datta_30m(p_23_raw, y_23)
    p_24_da, _ = apply_datta_30m(p_24_raw, y_24, a_end)
    print(f"[30m GPU STCountNet+DA-TTA] trained in {time.time()-t0:.1f}s | 2024 Bias {p_24_raw[:,0].sum()/y_24.sum():.3f} -> {p_24_da[:,0].sum()/y_24.sum():.3f}", flush=True)

    # 2A. Ablation at 14 vehicles
    ablation = {}
    env_te_m2 = Dispatch30mEnv(y_24, p_24_da, cal_24, dist_km, tr_mean, n_vehicles=14, min_src_idle=2.0)
    env_te_m1 = Dispatch30mEnv(y_24, p_24_da, cal_24, dist_km, tr_mean, n_vehicles=14, min_src_idle=1.0)
    ablation["1_Static_Proportional"] = eval_heuristic_30m(env_te_m2, mode="static")
    ablation["2_Heuristic_DATTA_30m"] = eval_heuristic_30m(env_te_m2, mode="datta")

    for name, use_bc, min_idle in [
        ("3_PPO_NoMask_NoBC", False, 1.0),
        ("4_PPO_Mask_NoBC", False, 2.0),
        ("5_PPO_BC_NoMask", True, 1.0),
        ("6_MaskablePPO_Full", True, 2.0),
    ]:
        env_tr = Dispatch30mEnv(y_23, p_23_da, cal_23, dist_km, tr_mean, n_vehicles=14, min_src_idle=min_idle)
        ac = train_ppo_variant(env_tr, use_bc=use_bc, n_episodes=25)
        env_eval = env_te_m2 if min_idle >= 2.0 else env_te_m1
        ablation[name] = eval_ppo_30m(env_eval, ac)
        print(f"  [Ablation 14v] {name:24s} | Mean={ablation[name]['MeanRespMin']:.2f}m | P90={ablation[name]['P90RespMin']:.2f}m | >10m={ablation[name]['Timeout10Pct']:.1f}% | Moves={ablation[name]['Redeploys']}", flush=True)

    # 2B. Fleet-Size Sensitivity (12, 14, 16, 18 vehicles)
    sensitivity = {}
    for nv in [12, 14, 16, 18]:
        env_tr = Dispatch30mEnv(y_23, p_23_da, cal_23, dist_km, tr_mean, n_vehicles=nv, min_src_idle=2.0)
        env_te = Dispatch30mEnv(y_24, p_24_da, cal_24, dist_km, tr_mean, n_vehicles=nv, min_src_idle=2.0)
        ac = train_ppo_variant(env_tr, use_bc=True, n_episodes=25)
        sensitivity[str(nv)] = {
            "Reactive_ReturnHome": eval_heuristic_30m(env_te, mode="reactive_home"),
            "Static_Proportional": eval_heuristic_30m(env_te, mode="static"),
            "Heuristic_DATTA_30m": eval_heuristic_30m(env_te, mode="datta"),
            "MaskablePPO_Full": eval_ppo_30m(env_te, ac),
        }
        s_nv = sensitivity[str(nv)]
        print(f"  [Sens {nv:2d}v] React={s_nv['Reactive_ReturnHome']['MeanRespMin']:.2f}m | Static={s_nv['Static_Proportional']['MeanRespMin']:.2f}m | Heur={s_nv['Heuristic_DATTA_30m']['MeanRespMin']:.2f}m ({s_nv['Heuristic_DATTA_30m']['Redeploys']}) | PPO={s_nv['MaskablePPO_Full']['MeanRespMin']:.2f}m ({s_nv['MaskablePPO_Full']['Redeploys']})", flush=True)

    out_path = os.path.join(out_dir, "tw_shuangbei_ablation_sensitivity.json")
    json.dump({"ablation_14v": ablation, "sensitivity": sensitivity}, open(out_path, "w"), indent=2)
    return ablation, sensitivity


def plot_paper_figures(res_sb, res_tp, ablation, sensitivity, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Fig 1: Twin-Cities & Taipei Prediction R2 comparison
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 4.8), dpi=180)
    keys = ["2_Historical_Avg", "4_Ridge_Regression", "6_Weekday_Slot_Cal", "7_DLinear", "8_LSTM", "9_GRU", "10_STCountNet_Frozen", "12_STCountNet_DA_TTA"]
    labels = ["Hist\nAvg", "Ridge", "Weekday\nSlot(Cal)", "DLinear", "LSTM", "GRU", "STCountNet\n(Frozen)", "STCountNet\n+DA-TTA"]
    cols = ["#9ca3af", "#60a5fa", "#60a5fa", "#3b82f6", "#3b82f6", "#3b82f6", "#2563eb", "#16a34a"]

    for ax, res, title in [(ax1, res_sb, "Twin-Cities 8 Zones × 2h (2024)"), (ax2, res_tp, "Taipei City 8 Zones × 2h (2024)")]:
        vals = [res[k]["R2"] for k in keys]
        bars = ax.bar(labels, vals, color=cols, width=0.58)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width()/2, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax.set_ylim(0, max(vals) + 0.12)
        ax.set_title(f"Prediction R² — {title}", fontsize=11, fontweight="bold")
        ax.set_ylabel("R² (Higher is Better)")
        ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "paper_pred_baselines_tw.png"), dpi=180)

    # Fig 2: Fleet-Size Sensitivity + Pareto Frontier (Mean Response Time vs Moves)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4.8), dpi=180)
    nvs = [12, 14, 16, 18]
    ax1.plot(nvs, [sensitivity[str(n)]["Reactive_ReturnHome"]["MeanRespMin"] for n in nvs], "o--", color="#ef4444", lw=2, label="Reactive ReturnHome")
    ax1.plot(nvs, [sensitivity[str(n)]["Static_Proportional"]["MeanRespMin"] for n in nvs], "s--", color="#6b7280", lw=2, label="Static Proportional")
    ax1.plot(nvs, [sensitivity[str(n)]["Heuristic_DATTA_30m"]["MeanRespMin"] for n in nvs], "^-", color="#3b82f6", lw=2.2, label="Heuristic + DA-TTA")
    ax1.plot(nvs, [sensitivity[str(n)]["MaskablePPO_Full"]["MeanRespMin"] for n in nvs], "D-", color="#16a34a", lw=2.4, label="MaskablePPO + DA-TTA")
    ax1.set_xticks(nvs)
    ax1.set_xlabel("Fleet Size (Number of Vehicles)")
    ax1.set_ylabel("Mean Response Time (Minutes)")
    ax1.set_title("Twin-Cities Fleet-Size Sensitivity (2024 Blind Test)", fontsize=11, fontweight="bold")
    ax1.legend(fontsize=8.5)
    ax1.grid(alpha=0.25)

    # Right: Ablation Pareto at 14 vehicles (Moves vs MeanRespMin)
    ab_colors = {"1_Static_Proportional": "#6b7280", "2_Heuristic_DATTA_30m": "#3b82f6", "3_PPO_NoMask_NoBC": "#ef4444",
                 "4_PPO_Mask_NoBC": "#f59e0b", "5_PPO_BC_NoMask": "#8b5cf6", "6_MaskablePPO_Full": "#16a34a"}
    for k, v in ablation.items():
        ax2.scatter(v["Redeploys"], v["MeanRespMin"], s=110, color=ab_colors[k], zorder=5)
        ax2.annotate(k.split("_", 1)[1], (v["Redeploys"], v["MeanRespMin"]), textcoords="offset points", xytext=(6, 4), fontsize=8.5, fontweight="bold")
    ax2.set_xlabel("Annual Cross-Zone Redeployments (Lower is Better)")
    ax2.set_ylabel("Mean Response Time (Minutes, Lower is Better)")
    ax2.set_title("14-Vehicle Dispatch Ablation & Pareto Trade-Off", fontsize=11, fontweight="bold")
    ax2.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "paper_dispatch_ablation_sensitivity.png"), dpi=180)
    print("Saved paper_pred_baselines_tw.png and paper_dispatch_ablation_sensitivity.png!", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shuangbei-npz", required=True)
    ap.add_argument("--taipei-npz", required=True)
    ap.add_argument("--out-dir", default="/hy-tmp/paper_suite/outputs")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] {device}", flush=True)

    res_sb = run_part1_city(args.shuangbei_npz, os.path.join(args.out_dir, "tw_shuangbei_baselines_2h.json"), "Twin-Cities", device)
    res_tp = run_part1_city(args.taipei_npz, os.path.join(args.out_dir, "tw_taipei_baselines_2h.json"), "Taipei", device)
    ablation, sensitivity = run_part2_shuangbei_30m(args.shuangbei_npz, args.out_dir, device)
    plot_paper_figures(res_sb, res_tp, ablation, sensitivity, args.out_dir)
    print("\n=== ALL PAPER GPU EXPERIMENTS COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
