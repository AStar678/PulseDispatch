#!/usr/bin/env python3
"""
Comprehensive Prediction & Dispatch Baselines Comparison on SF Fire & EMS (8 Zones x 2h)
Prediction Baselines:
  1. Repeat-Last (Persistence)
  2. Historical Average (HA)
  3. Recent-7d Rolling Mean
  4. Ridge Regression (AR + Calendar)
  5. Weekday-Slot (Weekly Periodic)
  6. LSTM (2-layer Sequence Model)
  7. MG-STNET (Multi-Graph ST Network, val_tune calibrated)
  8. OpenCity (Pretrained ST Foundation Model, Stage A+B)
  9. STCountNet (Frozen)
 10. STCountNet + DA-TTA (Causal Online Adaptation)

Dispatch Baselines (2024 Test Event Stream, N=8 Zones, 20 Ambulances):
  1. Static_Equal (uniform allocation, no redeployment)
  2. Static_Proportional (demand-proportional allocation, no redeployment)
  3. Reactive_Coverage (return to least-covered zone after service, no proactive move)
  4. WeekdaySlot_Redeploy (proactive move driven by static weekday-slot forecast)
  5. STCountNet_DA_TTA_Dispatch (smart thresholded redeployment driven by DA-TTA forecast)
"""
import os, sys, json, math, time, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

OC_MAIN = "/root/traffic_accident_research/nyc_chicago_opencity/20261129T1550Z_opencity_nycchi/code/OpenCity-main"
OC_ACC = "/root/traffic_accident_research/nyc_chicago_opencity/20261129T1550Z_opencity_nycchi/code/accident"
OC_CKPT = "/root/traffic_accident_research/nyc_chicago_opencity/20261129T1550Z_opencity_nycchi/weights/OpenCity-base.pth"
MG_ROOT = "/root/traffic_accident_research/nyc_chicago_opencity/20261129T1550Z_opencity_nycchi/code/extra/Traffic-accident-prediction-main/MG-STNET"

EPS = 1e-6


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def load_8zones_2h(unified_npz):
    d = np.load(unified_npz, allow_pickle=True)
    cnt_1h = d["counts"]
    cal_1h = d["cal_ext"]
    cen_39 = d["centroids"]
    nodes_39 = [str(x) for x in d["nodes"]]

    G = 8
    tr_vol_39 = cnt_1h[:17520].mean(0)
    centers = [cen_39[np.argmax(tr_vol_39)]]
    for _ in range(G - 1):
        dist = np.min([((cen_39 - c) ** 2).sum(1) for c in centers], axis=0)
        centers.append(cen_39[np.argmax(dist)])
    centers = np.array(centers)
    assign = np.argmin(((cen_39[:, None, :] - centers[None, :, :]) ** 2).sum(2), axis=1)

    cnt_z_1h = np.zeros((cnt_1h.shape[0], G), dtype=np.float32)
    zone_names = []
    zone_cen = np.zeros((G, 2), dtype=np.float32)
    zone_intra_km = np.zeros(G, dtype=np.float32)

    for z in range(G):
        members = np.where(assign == z)[0]
        cnt_z_1h[:, z] = cnt_1h[:, members].sum(1)
        w = np.maximum(tr_vol_39[members], 1e-6)
        zone_cen[z] = (cen_39[members] * w[:, None]).sum(0) / w.sum()
        dlat = (cen_39[members, 0] - zone_cen[z, 0]) * 111.0
        dlon = (cen_39[members, 1] - zone_cen[z, 1]) * 111.0 * math.cos(math.radians(37.77))
        dkm = np.sqrt(dlat ** 2 + dlon ** 2)
        zone_intra_km[z] = max(1.2, float((dkm * w).sum() / w.sum()) + 0.8)
        top_nb = members[np.argmax(tr_vol_39[members])]
        zone_names.append(f"Z{z}_{nodes_39[top_nb].split('/')[0]}")

    h = 2
    T_2h = cnt_z_1h.shape[0] // h
    counts = cnt_z_1h[:T_2h * h].reshape(T_2h, h, G).sum(1)
    cal_ext = np.zeros((T_2h + 96, 2), dtype=np.int64)
    cal_oc = np.zeros((T_2h + 96, 2), dtype=np.int64)
    for t in range(T_2h + 96):
        t1h = min(t * h, cal_1h.shape[0] - 1)
        cal_ext[t, 0] = int(cal_1h[t1h, 0] // 120)  # 0..11
        cal_ext[t, 1] = int(cal_1h[t1h, 1]) - 1     # 0..6
        cal_oc[t, 0] = int(cal_1h[t1h, 0])          # minute 0..1439
        cal_oc[t, 1] = int(cal_1h[t1h, 1])          # 1..7

    dlat = (zone_cen[:, None, 0] - zone_cen[None, :, 0]) * 111.0
    dlon = (zone_cen[:, None, 1] - zone_cen[None, :, 1]) * 111.0 * math.cos(math.radians(37.77))
    dist_km = np.sqrt(dlat ** 2 + dlon ** 2).astype(np.float32)
    for z in range(G):
        dist_km[z, z] = zone_intra_km[z]

    sigma = float(np.median(dist_km[dist_km > 0]))
    W = np.exp(-(dist_km ** 2) / (2.0 * (0.5 * sigma) ** 2))
    deg = W.sum(1)
    dinv = 1.0 / np.sqrt(np.maximum(deg, 1e-6))
    adj_gauss = (dinv[:, None] * W * dinv[None, :]).astype(np.float32)

    # OpenCity graph (fully connected top-4 neighbors)
    adj_bin = np.zeros((G, G), dtype=np.float32)
    for i in range(G):
        nbrs = np.argsort(dist_km[i])[1:5]
        adj_bin[i, nbrs] = 1.0
    adj_bin = np.maximum(adj_bin, adj_bin.T)
    A_self = adj_bin + np.eye(G, dtype=np.float32)
    d_self = A_self.sum(1)
    dinv_oc = 1.0 / np.sqrt(np.maximum(d_self, 1e-6))
    adj_oc = (np.eye(G, dtype=np.float32) + (A_self * dinv_oc[:, None]) * dinv_oc[None, :]).astype(np.float32)
    # Simple hop & laplacian for N=8
    sh = np.where(adj_bin > 0, 1.0, 2.0).astype(np.float32)
    np.fill_diagonal(sh, 0.0)
    lap_mat = np.eye(G) - (A_self * dinv_oc[:, None]) * dinv_oc[None, :]
    _, v = np.linalg.eigh((lap_mat + lap_mat.T) / 2)
    lap = np.zeros((G, 8), dtype=np.float32)
    lap[:, :min(7, G-1)] = v[:, 1:min(8, G)]

    splits = {
        "train": [0, 17520 // h],
        "val_model": [17520 // h, 21900 // h],
        "val_tune": [21900 // h, 26280 // h],
        "test": [26280 // h, 35064 // h],
    }
    return dict(counts=counts, cal_ext=cal_ext, cal_oc=cal_oc, dist_km=dist_km,
                adj=adj_gauss, adj_bin=adj_bin, adj_oc=adj_oc, sh=sh, lap=lap,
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


# ---------- Simple & Classic Baselines ----------

def run_ridge_baseline(data):
    sp = data["splits"]
    cnt = data["counts"]
    cal = data["cal_ext"]
    spd, L = data["spd"], data["L"]
    lags = [1, 2, 3, 12, 24, 84]  # 2h, 4h, 6h, 1d, 2d, 7d

    def make_xy(lo, hi):
        ts = np.arange(max(lo, L), hi - 4 + 1)
        Xs, Ys = [], []
        for t in ts:
            ang_d = 2.0 * math.pi * cal[t, 0] / float(spd)
            ang_w = 2.0 * math.pi * cal[t, 1] / 7.0
            sc = np.array([math.sin(ang_d), math.cos(ang_d), math.sin(ang_w), math.cos(ang_w)], dtype=np.float32)
            # per-node lag features + calendar
            lag_feats = np.stack([cnt[t - l] for l in lags], axis=1)  # (N, 6)
            sc_rep = np.repeat(sc[None, :], cnt.shape[1], axis=0)
            Xs.append(np.concatenate([lag_feats, sc_rep, np.ones((cnt.shape[1], 1), np.float32)], axis=1))
            Ys.append(cnt[t])
        return np.array(Xs), np.array(Ys), ts

    X_tr, Y_tr, _ = make_xy(*sp["train"])
    X_te, Y_te, t_te = make_xy(*sp["test"])
    N = cnt.shape[1]
    preds = np.zeros_like(Y_te)
    for j in range(N):
        X = X_tr[:, j, :]
        y = Y_tr[:, j]
        w = np.linalg.solve(X.T @ X + 10.0 * np.eye(X.shape[1]), X.T @ y)
        preds[:, j] = np.maximum(X_te[:, j, :] @ w, EPS)
    return preds, Y_te, t_te


class LSTMNet(nn.Module):
    def __init__(self, n_nodes, hidden=64, spd=12):
        super().__init__()
        self.spd = spd
        self.lstm = nn.LSTM(n_nodes + 4, hidden, num_layers=2, batch_first=True, dropout=0.1)
        self.head = nn.Linear(hidden + 4, n_nodes)
    def forward(self, x, ch, cf):
        sc_h = cal_to_sincos(ch, self.spd)
        out, _ = self.lstm(torch.cat([x, sc_h], dim=-1))
        sc_f = cal_to_sincos(cf[:, 0], self.spd)
        return F.softplus(self.head(torch.cat([out[:, -1], sc_f], dim=-1))) + EPS


def run_lstm(data, seed, device):
    set_seed(seed)
    sp = data["splits"]
    L, H, spd = data["L"], data["H"], data["spd"]
    counts = torch.from_numpy(data["counts"]).float()
    cal = torch.from_numpy(data["cal_ext"]).long()
    mk = lambda s: np.arange(max(sp[s][0], L), sp[s][1] - H + 1)
    dl_tr = DataLoader(WindowDS(counts, cal, mk("train"), L, H), batch_size=128, shuffle=True, drop_last=True)
    dl_vm = DataLoader(WindowDS(counts, cal, mk("val_model"), L, H), batch_size=256, shuffle=False)
    dl_te = DataLoader(WindowDS(counts, cal, mk("test"), L, H), batch_size=256, shuffle=False)

    model = LSTMNet(counts.shape[1], 64, spd).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    best_nll, best_st, wait = 1e18, None, 0
    for ep in range(1, 22):
        model.train()
        for x, ch, cf, y, _ in dl_tr:
            x, ch, cf, y = x.to(device), ch.to(device), cf.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            lam = model(x, ch, cf)
            loss = (lam - y[:, 0] * torch.log(lam + EPS)).mean()
            loss.backward(); opt.step()
        model.eval(); vn = 0.0; vc = 0
        with torch.no_grad():
            for x, ch, cf, y, _ in dl_vm:
                lam = model(x.to(device), ch.to(device), cf.to(device))
                vn += float((lam - y[:, 0].to(device) * torch.log(lam + EPS)).mean()) * x.size(0); vc += x.size(0)
        if vn / vc < best_nll - 1e-4:
            best_nll = vn / vc; best_st = {k: v.cpu().clone() for k, v in model.state_dict().items()}; wait = 0
        else:
            wait += 1
            if ep >= 8 and wait >= 5: break
    model.load_state_dict(best_st); model.eval()
    ps = []
    with torch.no_grad():
        for x, ch, cf, _, _ in dl_te:
            ps.append(model(x.to(device), ch.to(device), cf.to(device)).cpu().numpy())
    return np.concatenate(ps)


# ---------- STCountNet ----------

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
    def __init__(self, n_nodes, adj, mu_node, L=84, H=4, spd=12, d_model=64, dropout=0.1):
        super().__init__()
        self.L, self.H, self.spd = L, H, spd
        self.register_buffer("adj", torch.as_tensor(adj, dtype=torch.float32))
        self.node_emb = nn.Parameter(torch.randn(n_nodes, d_model) * 0.02)
        self.in_proj = nn.Linear(6, d_model)
        self.blocks = nn.ModuleList([GatedSTBlock(d_model, 3, d, dropout) for d in [1, 2, 4, 8]])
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


def run_stcountnet(data, seed, device):
    set_seed(seed)
    sp = data["splits"]
    L, H, spd = data["L"], data["H"], data["spd"]
    counts = torch.from_numpy(data["counts"]).float()
    cal = torch.from_numpy(data["cal_ext"]).long()
    mk = lambda s: np.arange(max(sp[s][0], L), sp[s][1] - H + 1)
    dl_tr = DataLoader(WindowDS(counts, cal, mk("train"), L, H), batch_size=128, shuffle=True, drop_last=True)
    dl_vm = DataLoader(WindowDS(counts, cal, mk("val_model"), L, H), batch_size=256, shuffle=False)
    dl_vt = DataLoader(WindowDS(counts, cal, mk("val_tune"), L, H), batch_size=256, shuffle=False)
    dl_te = DataLoader(WindowDS(counts, cal, mk("test"), L, H), batch_size=256, shuffle=False)
    mu_node = data["counts"][sp["train"][0]:sp["train"][1]].mean(0)
    model = STCountNet(counts.shape[1], data["adj"], mu_node, L, H, spd).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=25)
    best_nll, best_st, wait = 1e18, None, 0
    for ep in range(1, 26):
        model.train()
        for x, ch, cf, y, _ in dl_tr:
            x, ch, cf, y = x.to(device), ch.to(device), cf.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            lam = model(x, ch, cf)
            loss = (lam - y * torch.log(lam + EPS)).mean()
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
            if ep >= 10 and wait >= 5: break
    model.load_state_dict(best_st); model.eval()
    def infer(dl):
        ps, ys = [], []
        with torch.no_grad():
            for x, ch, cf, y, _ in dl:
                ps.append(model(x.to(device), ch.to(device), cf.to(device))[:, 0].cpu().numpy())
                ys.append(y[:, 0].numpy())
        return np.concatenate(ps), np.concatenate(ys)
    return infer(dl_vt), infer(dl_te)


# ---------- OpenCity (Stage A+B) ----------

class OCDS(Dataset):
    def __init__(self, counts, cal_oc, starts, L=84, H=4):
        self.counts, self.cal, self.starts, self.L, self.H = counts, cal_oc, starts, L, H
    def __len__(self): return len(self.starts)
    def __getitem__(self, i):
        t = int(self.starts[i])
        return self.counts[t - self.L:t].unsqueeze(-1), self.cal[t - self.L:t].float(), self.cal[t:t + self.L].float(), self.counts[t:t + self.H]


def run_opencity(data, seed, device):
    sys.path.insert(0, OC_MAIN); sys.path.insert(0, OC_ACC)
    from amodel import AccidentOpenCity
    set_seed(seed)
    sp = data["splits"]
    L, H = data["L"], data["H"]
    counts = torch.from_numpy(data["counts"]).float()
    cal = torch.from_numpy(data["cal_oc"]).long()
    mk = lambda s: np.arange(max(sp[s][0], L), sp[s][1] - H + 1)
    dl_tr = DataLoader(OCDS(counts, cal, mk("train"), L, H), batch_size=64, shuffle=True, drop_last=True)
    dl_vm = DataLoader(OCDS(counts, cal, mk("val_model"), L, H), batch_size=128, shuffle=False)
    dl_vt = DataLoader(OCDS(counts, cal, mk("val_tune"), L, H), batch_size=128, shuffle=False)
    dl_te = DataLoader(OCDS(counts, cal, mk("test"), L, H), batch_size=128, shuffle=False)

    mu_node = data["counts"][sp["train"][0]:sp["train"][1]].mean(0)
    model = AccidentOpenCity(counts.shape[1], data["adj_oc"], data["sh"], data["lap"], mu_node, L=L, H=H, device=str(device)).to(device)
    model.load_pretrained(OC_CKPT, verbose=False)
    head_params = list(model.head.parameters()) + list(model.head_norm.parameters()) + [model.node_bias]
    bb_params = list(model.backbone.parameters())
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    def stg(epochs, groups):
        opt = torch.optim.AdamW(groups, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        best_nll, best_st, wait = 1e18, None, 0
        for ep in range(1, epochs + 1):
            model.train()
            for x, ch, cf, y in dl_tr:
                x, ch, cf, y = x.to(device), ch.to(device), cf.to(device), y.to(device)
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                    lam = model(x, ch, cf)
                    loss = (lam.float() - y * torch.log(lam.float() + EPS)).mean()
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            sched.step(); model.eval(); vn, vc = 0.0, 0
            with torch.no_grad():
                for x, ch, cf, y in dl_vm:
                    lam = model(x.to(device), ch.to(device), cf.to(device))
                    vn += float((lam - y.to(device) * torch.log(lam + EPS)).mean()) * x.size(0); vc += x.size(0)
            if vn / vc < best_nll - 1e-4:
                best_nll = vn / vc; best_st = {k: v.cpu().clone() for k, v in model.state_dict().items()}; wait = 0
            else:
                wait += 1
                if ep >= 4 and wait >= 4: break
        if best_st: model.load_state_dict(best_st)

    for p in bb_params: p.requires_grad_(False)
    stg(10, [{"params": head_params, "lr": 1e-3}])
    for p in model.backbone.encoder_blocks[-1].parameters(): p.requires_grad_(True)
    stg(10, [{"params": head_params, "lr": 5e-4}, {"params": [p for p in bb_params if p.requires_grad], "lr": 1e-5}])
    model.eval()
    def infer(dl):
        ps = []
        with torch.no_grad():
            for x, ch, cf, _ in dl:
                ps.append(model(x.to(device), ch.to(device), cf.to(device))[:, 0].cpu().numpy())
        return np.concatenate(ps)
    return infer(dl_vt), infer(dl_te)


# ---------- MG-STNET ----------

class MGDS(Dataset):
    def __init__(self, ts, gc_n, cn, TF, static_n, valid_n, lag=(336, 252, 168, 84, 3, 2, 1)):
        self.ts, self.gc_n, self.cn, self.TF, self.static_n, self.valid_n, self.lag = ts, gc_n, cn, TF, static_n, valid_n, lag
    def __len__(self): return len(self.ts)
    def __getitem__(self, i):
        T = int(self.ts[i]); idx = [T - l for l in self.lag]
        return (torch.from_numpy(self.gc_n[idx][:, None]),
                torch.from_numpy(self.TF[np.array(idx + [T])]),
                torch.from_numpy(np.stack([self.cn[idx], np.repeat(self.static_n[None], 7, 0), np.repeat(self.valid_n[None], 7, 0)], 1)),
                torch.from_numpy(self.gc_n[T][None]))


def run_mgstnet(data, seed, device):
    sys.path.insert(0, MG_ROOT)
    from model.MGSTNET import MGSTNET
    from lib.utils import mask_loss
    from lib.dataloader import asym_adj
    set_seed(seed)
    sp = data["splits"]
    counts = data["counts"].astype(np.float32)
    cal = data["cal_oc"][:counts.shape[0]].astype(np.int64)
    T, R = counts.shape
    nrow, ncol = 3, 3
    rows, cols = np.arange(R) // ncol, np.arange(R) % ncol
    mu = float(counts[sp["train"][0]:sp["train"][1]].mean())
    sd = float(counts[sp["train"][0]:sp["train"][1]].std()) + 1e-6
    gc = np.zeros((T, nrow, ncol), np.float32); gc[:, rows, cols] = counts
    gc_n, cn = (gc - mu) / sd, (counts - mu) / sd
    risk_mask = np.zeros((nrow, ncol), np.float32); risk_mask[rows, cols] = 1.0
    static_n = (counts[sp["train"][0]:sp["train"][1]].mean(0) - mu) / sd
    TF = np.zeros((T, 32), np.float32)
    TF[np.arange(T), (cal[:, 0] // 60) % 24] = 1.0
    TF[np.arange(T), 24 + (cal[:, 1] - 1)] = 1.0
    TF[:, 31] = ((cal[:, 1] - 1) >= 5).astype(np.float32)
    adj_bin = data["adj_bin"].astype(np.float32)
    sup = [torch.from_numpy(x).float().to(device) for x in [asym_adj(adj_bin), asym_adj(adj_bin.T)]]
    gmap = np.zeros((nrow * ncol, R), np.float32); gmap[rows * ncol + cols, np.arange(R)] = 1.0
    mk = lambda s: np.arange(max(sp[s][0], 336) if s == "train" else sp[s][0], sp[s][1] - 4 + 1)
    dl_tr = DataLoader(MGDS(mk("train"), gc_n, cn, TF, static_n, np.ones(R, np.float32)), batch_size=64, shuffle=True, drop_last=True)
    dl_vm = DataLoader(MGDS(mk("val_model"), gc_n, cn, TF, static_n, np.ones(R, np.float32)), batch_size=128, shuffle=False)
    dl_vt = DataLoader(MGDS(mk("val_tune"), gc_n, cn, TF, static_n, np.ones(R, np.float32)), batch_size=128, shuffle=False)
    dl_te = DataLoader(MGDS(mk("test"), gc_n, cn, TF, static_n, np.ones(R, np.float32)), batch_size=128, shuffle=False)
    model = MGSTNET(1, 7, 1, 64, 32, 3, [64, 64], nrow, ncol, [sup, sup, sup], [sup[0], sup[0], sup[0]], device=device).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=5e-4)
    best_rmse, best_st, wait = 1e18, None, 0
    def infer(dl):
        model.eval(); ps, ys = [], []
        with torch.no_grad():
            for g, tf, gf, lb in dl:
                out = model(g.to(device), tf.to(device), gf.to(device), gmap)
                ps.append(np.maximum((out[:, 0].cpu().numpy() * sd + mu)[:, rows, cols], EPS))
                ys.append((lb[:, 0].numpy() * sd + mu)[:, rows, cols])
        return np.concatenate(ps), np.concatenate(ys)
    for ep in range(1, 18):
        model.train()
        for g, tf, gf, lb in dl_tr:
            opt.zero_grad(); loss = mask_loss(model(g.to(device), tf.to(device), gf.to(device), gmap), lb.to(device), risk_mask, data_type="nyc")
            loss.backward(); opt.step()
        vp, vy = infer(dl_vm)
        vr = float(np.sqrt(np.mean((vp - vy) ** 2)))
        if vr < best_rmse - 1e-3: best_rmse = vr; best_st = {k: v.cpu().clone() for k, v in model.state_dict().items()}; wait = 0
        else:
            wait += 1
            if ep >= 5 and wait >= 4: break
    model.load_state_dict(best_st)
    p_vt, y_vt = infer(dl_vt); p_te, _ = infer(dl_te)
    # Calibrate per-node on val_tune
    g_sg = float(y_vt.sum() / max(p_vt.sum(), 1e-9))
    sn = np.clip((y_vt.sum(0) + 24 * g_sg * p_vt.mean(0)) / (p_vt.sum(0) + 24 * p_vt.mean(0)), 0.2, 5.0)
    return p_vt * sn, p_te * sn


def run_da_tta(p_base, y_true, weights, adj, lr=3e-3, mu=0.02, spatial_gamma=0.02, drift_tau=None, delay=1):
    T, N = p_base.shape
    a = np.zeros(N, dtype=np.float64)
    out = np.zeros((T, N), dtype=np.float32)
    L_mat = np.eye(N) - adj
    ema = None
    for t in range(T):
        tm = t - delay
        if tm >= 0:
            pm = np.maximum(p_base[tm].astype(np.float64), EPS)
            ym = y_true[tm].astype(np.float64)
            wm = weights[tm].astype(np.float64) if weights is not None else np.ones(N)
            lt = float(np.mean(pm * np.exp(a) - ym * np.log(pm * np.exp(a) + EPS)))
            ema = lt if ema is None else 0.95 * ema + 0.05 * lt
            steps = 3 if (drift_tau is not None and ema > drift_tau) else 1
            for _ in range(steps):
                grad = wm * (pm * np.exp(a) - ym) + mu * a + spatial_gamma * (L_mat @ a)
                a -= lr * np.clip(grad, -5.0, 5.0)
                a = np.clip(a, -0.8, 0.8)
        out[t] = p_base[t] * np.exp(a).astype(np.float32)
    return out


# ---------- Dispatch Baselines (20 Ambulances) ----------

def simulate_dispatch_baseline(mode, pred_stream, y_true, dist_km, train_zone_mean, n_vehicles=20):
    """
    20-ambulance dispatch simulation on SF 8 Zones (2h steps, 2024 full year = 178,684 events).
    mode:
      - 'static_equal': equal vehicles per zone, no redeployment
      - 'static_prop': proportional to historical demand, no redeployment
      - 'reactive_home': proportional home bases, busy vehicles return to home base after service
      - 'weekday_redeploy': proactive redeployment using weekday-slot forecast (thresholded)
      - 'datta_smart': smart coverage-deficit redeployment driven by STCountNet+DA-TTA
    """
    T, N = y_true.shape
    if mode == "static_equal":
        veh_counts = np.full(N, n_vehicles // N, dtype=int)
        for i in range(n_vehicles % N): veh_counts[i] += 1
    else:
        probs = train_zone_mean / train_zone_mean.sum()
        veh_counts = np.floor(probs * n_vehicles).astype(int)
        for idx in np.argsort(-probs)[:(n_vehicles - veh_counts.sum())]:
            veh_counts[idx] += 1

    vehicles = []
    for zid, c in enumerate(veh_counts):
        for _ in range(c):
            vehicles.append([int(zid), 0.0, int(zid)])  # [curr_zone, free_min, home_zone]

    travel_min = (dist_km / 30.0) * 60.0 + 1.5
    service_min = 34.0
    resp_times = []
    rng = np.random.default_rng(2026)
    redeploys = 0

    for t in range(T):
        t_min = t * 120.0
        if mode in ("weekday_redeploy", "datta_smart") and pred_stream is not None:
            # Move at most 1 idle vehicle only when a zone has 0 idle vehicles & high predicted demand
            idle_cnt = np.zeros(N, dtype=int)
            for v in vehicles:
                if v[1] <= t_min:
                    idle_cnt[v[0]] += 1
            if (idle_cnt > 0).sum() >= 2:
                # Expected uncovered demand = pred / (idle + 0.25)
                score = pred_stream[t] / (idle_cnt + 0.25)
                dst = int(np.argmax(score))
                src_cands = [z for z in range(N) if idle_cnt[z] >= 2 and z != dst]
                if src_cands:
                    src = min(src_cands, key=lambda z: pred_stream[t, z] / idle_cnt[z])
                    # Threshold: move only if dst score is > 1.8x src post-move score
                    if score[dst] > (pred_stream[t, src] / (idle_cnt[src] - 0.75)) * 1.8:
                        for v in vehicles:
                            if v[0] == src and v[1] <= t_min:
                                v[0] = dst
                                v[1] = t_min + float(travel_min[src, dst]) * 0.5
                                redeploys += 1
                                break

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
            if mode == "reactive_home":
                best_v[0] = best_v[2]  # returns to home base
                best_v[1] = best_arr + service_min + float(travel_min[zid, best_v[2]]) * 0.4
            else:
                best_v[0] = zid
                best_v[1] = best_arr + service_min

    rt = np.array(resp_times, dtype=np.float64)
    return dict(
        MeanRespMin=float(rt.mean()),
        P90RespMin=float(np.percentile(rt, 90)),
        Timeout10Pct=float((rt > 10.0).mean() * 100.0),
        Timeout15Pct=float((rt > 15.0).mean() * 100.0),
        Redeploys=redeploys,
    )


def main():
    out_dir = "/hy-tmp/sf_ems_exp/sf_8zones_baselines"
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load_8zones_2h("/hy-tmp/sf_ems_exp/sf_ems_unified.npz")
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

    # 2. Deep baselines (3 seeds)
    seeds = [20261130, 20261201, 20261202]
    lstm_list, mg_list, oc_list, st_fr_list, st_da_list = [], [], [], [], []
    best_da_pred = None

    for s in seeds:
        p_lstm = run_lstm(data, s, device)
        lstm_list.append(eval_metrics(p_lstm, y_te0))

        _, p_mg = run_mgstnet(data, s, device)
        mg_list.append(eval_metrics(p_mg, y_te0))

        _, p_oc = run_opencity(data, s, device)
        oc_list.append(eval_metrics(p_oc, y_te0))

        (p_vt_st, _), (p_te_st, _) = run_stcountnet(data, s, device)
        st_fr_list.append(eval_metrics(p_te_st, y_te0))

        vt_loss = (p_vt_st - y_vt0 * np.log(np.maximum(p_vt_st, EPS))).mean(1)
        tau = float(np.percentile(vt_loss, 80))
        p_da = run_da_tta(p_te_st, y_te0, None, data["adj"], lr=3e-3, mu=0.02, spatial_gamma=0.02, drift_tau=tau, delay=1)
        st_da_list.append(eval_metrics(p_da, y_te0))
        if s == seeds[0]:
            best_da_pred = p_da
        print(f"Seed {s} done | LSTM R2={lstm_list[-1]['R2']:.4f} | MG R2={mg_list[-1]['R2']:.4f} | OC R2={oc_list[-1]['R2']:.4f} | ST-Frozen R2={st_fr_list[-1]['R2']:.4f} | ST+DA-TTA R2={st_da_list[-1]['R2']:.4f}", flush=True)

    mean_d = lambda lst: {k: float(np.mean([x[k] for x in lst])) for k in lst[0]}
    results["7_LSTM"] = mean_d(lstm_list)
    results["8_MG_STNET_Cal"] = mean_d(mg_list)
    results["9_OpenCity_StageAB"] = mean_d(oc_list)
    results["10_STCountNet_Frozen"] = mean_d(st_fr_list)
    results["11_STCountNet_DA_TTA"] = mean_d(st_da_list)

    print("\n=== PREDICTION BASELINES COMPARISON (SF 8 Zones x 2h, 2024 Test) ===")
    for k, v in results.items():
        print(f"  {k:24s} | R2={v['R2']:.4f} | RMSE={v['RMSE']:.3f} | MAE={v['MAE']:.3f} | Top3={v['Top3Cov']*100:.1f}% | Bias={v['BiasRatio']:.3f}")

    # 3. Dispatch Baselines (20 Ambulances)
    disp_res = {}
    for mname, pstream in [
        ("1_Static_Equal_20veh", None),
        ("2_Static_Proportional_20veh", None),
        ("3_Reactive_ReturnHome_20veh", None),
        ("4_WeekdaySlot_Redeploy_20veh", p_wh_cal),
        ("5_STCountNet_DA_TTA_Smart_20veh", best_da_pred),
    ]:
        mode_map = {
            "1_Static_Equal_20veh": "static_equal",
            "2_Static_Proportional_20veh": "static_prop",
            "3_Reactive_ReturnHome_20veh": "reactive_home",
            "4_WeekdaySlot_Redeploy_20veh": "weekday_redeploy",
            "5_STCountNet_DA_TTA_Smart_20veh": "datta_smart",
        }
        disp_res[mname] = simulate_dispatch_baseline(mode_map[mname], pstream, y_te0, data["dist_km"], tr_mean, n_vehicles=20)

    print("\n=== DISPATCH BASELINES COMPARISON (20 Ambulances, 2024 Full Year) ===")
    for k, v in disp_res.items():
        print(f"  {k:32s} | Mean={v['MeanRespMin']:.2f}m | P90={v['P90RespMin']:.2f}m | >10m={v['Timeout10Pct']:.1f}% | >15m={v['Timeout15Pct']:.1f}% | Moves={v['Redeploys']}")

    json.dump({"prediction": results, "dispatch_20veh": disp_res}, open(os.path.join(out_dir, "baselines_summary.json"), "w"), indent=2)

    # Plot 2-panel comparison chart
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.2), dpi=150)

    # Left: Prediction R2 across baselines
    p_names = ["Repeat\nLast", "Hist\nAvg", "Recent\n7d", "Ridge", "Weekday\nSlot", "MG-STNET\n(Cal)", "LSTM", "OpenCity\n(StageAB)", "STCountNet\n+DA-TTA"]
    p_keys = ["1_Repeat_Last", "2_Historical_Avg", "3_Recent_7d", "4_Ridge_Regression", "5_Weekday_Slot", "8_MG_STNET_Cal", "7_LSTM", "9_OpenCity_StageAB", "11_STCountNet_DA_TTA"]
    r2_vals = [results[k]["R2"] for k in p_keys]
    cols1 = ["#d1d5db", "#9ca3af", "#9ca3af", "#60a5fa", "#60a5fa", "#3b82f6", "#3b82f6", "#2563eb", "#16a34a"]
    bars1 = ax1.bar(p_names, r2_vals, color=cols1, width=0.6)
    for b, val in zip(bars1, r2_vals):
        ax1.text(b.get_x() + b.get_width()/2, val + 0.008, f"{val:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax1.set_ylim(max(0, min(r2_vals) - 0.1), 1.0)
    ax1.set_title("Prediction R² Across 9 Models (SF 8 Zones × 2h, 2024)", fontsize=11, fontweight="bold")
    ax1.set_ylabel("R² Score (Higher is Better)")
    ax1.grid(axis="y", alpha=0.25)

    # Right: Dispatch Mean Response Time (20 Ambulances)
    d_names = ["Reactive\nHome", "Static\nEqual", "Static\nProp", "WeekdaySlot\nRedeploy", "STCountNet+\nDA-TTA"]
    d_keys = ["3_Reactive_ReturnHome_20veh", "1_Static_Equal_20veh", "2_Static_Proportional_20veh", "4_WeekdaySlot_Redeploy_20veh", "5_STCountNet_DA_TTA_Smart_20veh"]
    resp_vals = [disp_res[k]["MeanRespMin"] for k in d_keys]
    cols2 = ["#ef4444", "#9ca3af", "#60a5fa", "#3b82f6", "#16a34a"]
    bars2 = ax2.bar(d_names, resp_vals, color=cols2, width=0.55)
    for b, val in zip(bars2, resp_vals):
        ax2.text(b.get_x() + b.get_width()/2, val + 0.12, f"{val:.2f}m", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax2.set_ylim(min(resp_vals)*0.85, max(resp_vals)*1.12)
    ax2.set_title("20-Ambulance Mean Response Time (2024 Full Year)", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Response Time (Minutes, Lower is Better)")
    ax2.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "baselines_comparison.png"), dpi=150)
    print("Saved baselines_comparison.png!", flush=True)


if __name__ == "__main__":
    main()
