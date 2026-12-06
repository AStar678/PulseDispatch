#!/usr/bin/env python3
"""
Prediction Baselines & DA-TTA Ablation on Twin-Cities / Taipei (8 Zones x 2h, 2024 Blind Test)
Apples-to-apples metric parity with run_sf8_baselines.py:
  R2, RMSE, MAE, Poisson NLL, Top-3 Coverage, BiasRatio (3-seed mean for deep models)

Models:
  1. Repeat_Last
  2. Historical_Avg
  3. Recent_7d
  4. Ridge_Regression
  5. Weekday_Slot
  6. Weekday_Slot_Cal
  7. LSTM (3 seeds)
  8. GRU (3 seeds)
  9. STCountNet_Frozen (3 seeds)
 10. STCountNet_StaticSN (val_tune per-node calibration ablation)
 11. STCountNet_DA_TTA (Causal online adaptation)
 12. DA_TTA_Permuted (Causality sanity check)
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


def load_2h_from_30m_npz(npz_path):
    d = np.load(npz_path, allow_pickle=True)
    cnt_30m = d["counts"].astype(np.float32)     # (70128, 8)
    cal_30m = d["cal_ext"].astype(np.int64)      # (70320, 2)
    adj = d["adj"].astype(np.float32)            # (8, 8)
    dist_km = d["dist_km"].astype(np.float32)
    zone_names = [str(x) for x in d["zone_names"]] if "zone_names" in d.files else [f"Z{i}" for i in range(8)]

    T_2h = cnt_30m.shape[0] // 4  # 17532
    counts = cnt_30m[:T_2h * 4].reshape(T_2h, 4, 8).sum(1)
    cal_ext = np.zeros((T_2h + 96, 2), dtype=np.int64)
    for t in range(T_2h + 96):
        idx = min(t * 4, cal_30m.shape[0] - 1)
        cal_ext[t, 0] = int(cal_30m[idx, 0] // 4)  # 0..11
        cal_ext[t, 1] = int(cal_30m[idx, 1])       # 0..6

    splits = {
        "train": [0, 8760],
        "val_model": [8760, 10950],
        "val_tune": [10950, 13140],
        "test": [13140, T_2h],
    }
    return dict(counts=counts, cal_ext=cal_ext, adj=adj, dist_km=dist_km,
                zone_names=zone_names, splits=splits, L=48, H=4, spd=12)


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
    def __init__(self, counts, cal_ext, starts, L=84, H=4):
        self.counts, self.cal, self.starts, self.L, self.H = counts, cal_ext, starts, L, H
    def __len__(self): return len(self.starts)
    def __getitem__(self, i):
        t = int(self.starts[i])
        return self.counts[t - self.L:t], self.cal[t - self.L:t], self.cal[t:t + self.H], self.counts[t:t + self.H], t


def cal_to_sincos(cal, spd=12):
    ang_d = 2.0 * math.pi * cal[..., 0].float() / float(spd)
    ang_w = 2.0 * math.pi * cal[..., 1].float() / 7.0
    return torch.stack([torch.sin(ang_d), torch.cos(ang_d), torch.sin(ang_w), torch.cos(ang_w)], dim=-1)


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
    return preds, Y_te, t_te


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


def run_rnn(data, rnn_type, seed, epochs=10):
    set_seed(seed)
    sp = data["splits"]
    L, H, spd = data["L"], data["H"], data["spd"]
    counts = torch.from_numpy(data["counts"]).float()
    cal = torch.from_numpy(data["cal_ext"]).long()
    mk = lambda s, st=1: np.arange(max(sp[s][0], L), sp[s][1] - H + 1, st)
    dl_tr = DataLoader(WindowDS(counts, cal, mk("train", 2), L, H), batch_size=256, shuffle=True, drop_last=False)
    dl_vm = DataLoader(WindowDS(counts, cal, mk("val_model"), L, H), batch_size=512, shuffle=False)
    dl_te = DataLoader(WindowDS(counts, cal, mk("test"), L, H), batch_size=512, shuffle=False)

    model = RNNNet(counts.shape[1], rnn_type=rnn_type, hidden=64, spd=spd)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    best_nll, best_st, wait = 1e18, None, 0
    for ep in range(1, epochs + 1):
        model.train()
        for x, ch, cf, y, _ in dl_tr:
            opt.zero_grad(set_to_none=True)
            lam = model(x, ch, cf)
            loss = (lam - y[:, 0] * torch.log(lam + EPS)).mean()
            loss.backward(); opt.step()
        model.eval(); vn, vc = 0.0, 0
        with torch.no_grad():
            for x, ch, cf, y, _ in dl_vm:
                lam = model(x, ch, cf)
                vn += float((lam - y[:, 0] * torch.log(lam + EPS)).mean()) * x.size(0); vc += x.size(0)
        if vn / vc < best_nll - 1e-4:
            best_nll = vn / vc; best_st = {k: v.clone() for k, v in model.state_dict().items()}; wait = 0
        else:
            wait += 1
            if ep >= 6 and wait >= 3: break
    model.load_state_dict(best_st); model.eval()
    ps = []
    with torch.no_grad():
        for x, ch, cf, _, _ in dl_te:
            ps.append(model(x, ch, cf).numpy())
    return np.concatenate(ps)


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
    def __init__(self, n_nodes, adj, mu_node, L=48, H=4, spd=12, d_model=32, dropout=0.1):
        super().__init__()
        self.L, self.H, self.spd = L, H, spd
        self.register_buffer("adj", torch.as_tensor(adj, dtype=torch.float32))
        self.node_emb = nn.Parameter(torch.randn(n_nodes, d_model) * 0.02)
        self.in_proj = nn.Linear(6, d_model)
        self.blocks = nn.ModuleList([GatedSTBlock(d_model, 3, d, dropout) for d in [1, 2, 4]])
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


def run_stcountnet(data, seed, epochs=12):
    set_seed(seed)
    sp = data["splits"]
    L, H, spd = data["L"], data["H"], data["spd"]
    counts = torch.from_numpy(data["counts"]).float()
    cal = torch.from_numpy(data["cal_ext"]).long()
    mk = lambda s, st=1: np.arange(max(sp[s][0], L), sp[s][1] - H + 1, st)
    dl_tr = DataLoader(WindowDS(counts, cal, mk("train", 2), L, H), batch_size=256, shuffle=True, drop_last=False)
    dl_vm = DataLoader(WindowDS(counts, cal, mk("val_model"), L, H), batch_size=512, shuffle=False)
    dl_vt = DataLoader(WindowDS(counts, cal, mk("val_tune"), L, H), batch_size=512, shuffle=False)
    dl_te = DataLoader(WindowDS(counts, cal, mk("test"), L, H), batch_size=512, shuffle=False)

    mu_node = data["counts"][sp["train"][0]:sp["train"][1]].mean(0)
    model = STCountNet(counts.shape[1], data["adj"], mu_node, L, H, spd, d_model=32)
    opt = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_nll, best_st, wait = 1e18, None, 0
    for ep in range(1, epochs + 1):
        model.train()
        for x, ch, cf, y, _ in dl_tr:
            opt.zero_grad(set_to_none=True)
            lam = model(x, ch, cf)
            loss = (lam - y * torch.log(lam + EPS)).mean()
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
        sched.step()
        model.eval(); vn, vc = 0.0, 0
        with torch.no_grad():
            for x, ch, cf, y, _ in dl_vm:
                lam = model(x, ch, cf)
                vn += float((lam - y * torch.log(lam + EPS)).mean()) * x.size(0); vc += x.size(0)
        if vn / vc < best_nll - 1e-5:
            best_nll = vn / vc; best_st = {k: v.clone() for k, v in model.state_dict().items()}; wait = 0
        else:
            wait += 1
            if ep >= 8 and wait >= 3: break
    model.load_state_dict(best_st); model.eval()
    def infer(dl):
        ps, ys = [], []
        with torch.no_grad():
            for x, ch, cf, y, _ in dl:
                ps.append(model(x, ch, cf)[:, 0].numpy())
                ys.append(y[:, 0].numpy())
        return np.concatenate(ps), np.concatenate(ys)
    return infer(dl_vt), infer(dl_te)


def run_da_tta(p_base, y_true, adj, lr=3e-3, mu=0.02, spatial_gamma=0.02, drift_tau=None, delay=1):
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--title", default="Twin-Cities (8 Zones x 2h, 2024)")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()
    data = load_2h_from_30m_npz(args.npz)
    sp = data["splits"]
    tr_mean = data["counts"][sp["train"][0]:sp["train"][1]].mean(0)
    L, H, spd = data["L"], data["H"], data["spd"]
    te_starts = np.arange(sp["test"][0], sp["test"][1] - H + 1)
    vt_starts = np.arange(sp["val_tune"][0], sp["val_tune"][1] - H + 1)
    y_te0 = data["counts"][te_starts]
    y_vt0 = data["counts"][vt_starts]

    # 1. Deterministic baselines
    p_repeat = data["counts"][te_starts - 1]
    p_ha = np.broadcast_to(tr_mean[None, :], y_te0.shape).copy()
    p_rec7d = np.array([data["counts"][t - L:t].mean(0) for t in te_starts], dtype=np.float32)
    p_ridge, _, _ = run_ridge_baseline(data)

    slots = spd * 7
    wh_sum = np.zeros((slots, 8), np.float64); wh_cnt = np.zeros(slots, np.float64)
    for t in range(sp["train"][0], sp["train"][1]):
        wh_sum[t % slots] += data["counts"][t]; wh_cnt[t % slots] += 1.0
    wh = (wh_sum / wh_cnt[:, None]).astype(np.float32)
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
    print(f"[Classic Baselines Done in {time.time()-t0:.1f}s] Weekday_Slot_Cal R2={results['6_Weekday_Slot_Cal']['R2']:.4f}", flush=True)

    # 2. Deep baselines (3 seeds)
    seeds = [20261130, 20261201, 20261202]
    lstm_m, gru_m, st_fr_m, st_sn_m, st_da_m, st_perm_m = [], [], [], [], [], []

    for s in seeds:
        ts = time.time()
        p_lstm = run_rnn(data, "lstm", s)
        lstm_m.append(eval_metrics(p_lstm, y_te0))

        p_gru = run_rnn(data, "gru", s)
        gru_m.append(eval_metrics(p_gru, y_te0))

        (p_vt_st, _), (p_te_st, _) = run_stcountnet(data, s)
        st_fr_m.append(eval_metrics(p_te_st, y_te0))

        # Static SN calibration ablation
        g_sg = float(y_vt0.sum() / max(p_vt_st.sum(), 1e-9))
        sn_gain = np.clip((y_vt0.sum(0) + 24 * g_sg * p_vt_st.mean(0)) / (p_vt_st.sum(0) + 24 * p_vt_st.mean(0)), 0.3, 3.0)
        st_sn_m.append(eval_metrics(p_te_st * sn_gain, y_te0))

        # Tune DA-TTA on val_tune
        vt_loss = (p_vt_st - y_vt0 * np.log(np.maximum(p_vt_st, EPS))).mean(1)
        tau = float(np.percentile(vt_loss, 80))
        best_cfg, best_nll = (3e-3, 0.05), 1e18
        for lr in [1e-3, 3e-3, 1e-2]:
            for mu in [0.02, 0.05, 0.2]:
                pv, _ = run_da_tta(p_vt_st, y_vt0, data["adj"], lr=lr, mu=mu, spatial_gamma=0.02, drift_tau=tau)
                nll_v = eval_metrics(pv, y_vt0)["NLL"]
                if nll_v < best_nll:
                    best_nll = nll_v; best_cfg = (lr, mu)

        p_da, gains_da = run_da_tta(p_te_st, y_te0, data["adj"], lr=best_cfg[0], mu=best_cfg[1], spatial_gamma=0.02, drift_tau=tau)
        st_da_m.append(eval_metrics(p_da, y_te0))
        p_perm = p_te_st * gains_da[np.random.default_rng(12345).permutation(len(gains_da))]
        st_perm_m.append(eval_metrics(p_perm, y_te0))

        print(f"  Seed {s} ({time.time()-ts:.1f}s) | LSTM={lstm_m[-1]['R2']:.4f} | GRU={gru_m[-1]['R2']:.4f} | ST-Frozen={st_fr_m[-1]['R2']:.4f} | ST-SN={st_sn_m[-1]['R2']:.4f} | ST+DA-TTA={st_da_m[-1]['R2']:.4f} (Bias={st_da_m[-1]['BiasRatio']:.3f})", flush=True)

    mean_d = lambda lst: {k: float(np.mean([x[k] for x in lst])) for k in lst[0]}
    results["7_LSTM"] = mean_d(lstm_m)
    results["8_GRU"] = mean_d(gru_m)
    results["9_STCountNet_Frozen"] = mean_d(st_fr_m)
    results["10_STCountNet_StaticSN"] = mean_d(st_sn_m)
    results["11_STCountNet_DA_TTA"] = mean_d(st_da_m)
    results["12_DA_TTA_Permuted"] = mean_d(st_perm_m)

    print(f"\n=== 3-SEED PREDICTION BASELINES ({args.title}) ===")
    for k, v in results.items():
        print(f"  {k:24s} | R2={v['R2']:.4f} | RMSE={v['RMSE']:.3f} | MAE={v['MAE']:.3f} | NLL={v['NLL']:.3f} | Top3={v['Top3Cov']*100:.1f}% | Bias={v['BiasRatio']:.3f}")

    out_json = os.path.join(args.out_dir, "baselines_2h_summary.json")
    json.dump({"title": args.title, "zones": data["zone_names"], "prediction": results}, open(out_json, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    # Plot comparison figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4.8), dpi=150)

    keys = ["1_Repeat_Last", "2_Historical_Avg", "3_Recent_7d", "4_Ridge_Regression", "6_Weekday_Slot_Cal", "7_LSTM", "8_GRU", "9_STCountNet_Frozen", "11_STCountNet_DA_TTA"]
    labels = ["Repeat\nLast", "Hist\nAvg", "Recent\n7d", "Ridge", "Weekday\nSlot(Cal)", "LSTM", "GRU", "STCountNet\n(Frozen)", "STCountNet\n+DA-TTA"]
    r2s = [results[k]["R2"] for k in keys]
    maes = [results[k]["MAE"] for k in keys]
    cols = ["#d1d5db", "#9ca3af", "#9ca3af", "#60a5fa", "#60a5fa", "#3b82f6", "#3b82f6", "#2563eb", "#16a34a"]

    b1 = ax1.bar(labels, r2s, color=cols, width=0.58)
    for b, v in zip(b1, r2s):
        ax1.text(b.get_x() + b.get_width()/2, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax1.set_ylim(min(0, min(r2s) - 0.05), max(r2s) + 0.12)
    ax1.set_title(f"Prediction R² ({args.title})", fontsize=11, fontweight="bold")
    ax1.set_ylabel("R² (Higher is Better)")
    ax1.grid(axis="y", alpha=0.25)

    b2 = ax2.bar(labels, maes, color=cols, width=0.58)
    for b, v in zip(b2, maes):
        ax2.text(b.get_x() + b.get_width()/2, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.set_ylim(0, max(maes) * 1.16)
    ax2.set_title(f"Prediction MAE ({args.title})", fontsize=11, fontweight="bold")
    ax2.set_ylabel("MAE (Lower is Better)")
    ax2.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "baselines_2h_comparison.png"), dpi=150)
    print(f"Saved {out_json} and baselines_2h_comparison.png ({time.time()-t0:.1f}s total)", flush=True)


if __name__ == "__main__":
    main()
