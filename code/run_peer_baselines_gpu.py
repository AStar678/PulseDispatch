#!/usr/bin/env python3
"""
Peer-Method Quantitative Baselines Suite (RTX 4080 / CUDA) for EAAI Paper:
  Part A (Forecasting Peer Baselines, 2h, 3-seed mean, 2024 blind test):
    - STGCN (Yu et al., IJCAI 2018)
    - GraphWaveNet (Wu et al., IJCAI 2019, adaptive adjacency + dilated gated TCN)
    - PatchTST (Nie et al., ICLR 2023, channel-independent patched Transformer)
    - RevIN-DLinear (Kim et al., ICLR 2022 + Zeng et al., AAAI 2023, instance norm vs. DA-TTA)
    Run on BOTH Twin-Cities (8 zones) and NYC FDNY EMS (31 zones, 6.32M events).

  Part B (Dispatch Peer Baselines, 30m, 2024 full-year blind test):
    - MCLP_Greedy (Operations Research: rolling-horizon 10-min max-coverage redeployment)
    - BC_Only (Imitation Learning: Stage-1 BC without Stage-2 PPO fine-tuning)
    - Masked_DQN (Value-based DRL: Double-DQN + replay buffer + safety mask, Ji et al. paradigm)
    - Lagrangian_PPO (Soft-Constraint Safe RL: primal-dual Lagrangian multiplier, reports SafetyViolations!)
    Run on BOTH Twin-Cities (14v, 57 actions) and NYC FDNY EMS (160v, 931 actions, 1.63M events via C kernel).
"""
import argparse, ctypes, json, math, os, random, subprocess, sys, tempfile, time
from collections import deque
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


# ==================== DATA LOADERS ====================

def load_shuangbei_30m(npz_path):
    d = np.load(npz_path, allow_pickle=True)
    counts = d["counts"].astype(np.float32)
    cal = d["cal_ext"].astype(np.int64)
    adj = d["adj"].astype(np.float32)
    dist_km = d["dist_km"].astype(np.float32)
    travel_min = (dist_km / 30.0) * 60.0 + 1.5
    sp = json.loads(str(d["splits"]))
    return dict(counts=counts, cal_ext=cal, adj=adj, travel_min=travel_min.astype(np.float32), splits=sp, service_min=34.0)


def load_nyc_30m(bin_path, meta_path):
    meta = json.loads(open(meta_path, encoding="utf-8").read())
    T, N = int(meta["T"]), int(meta["N"])
    counts = np.fromfile(bin_path, dtype="<f4").reshape(T, N).astype(np.float32)
    travel_min = np.array(meta["travel_min"], dtype=np.float32)
    sigma = float(np.median(travel_min[travel_min > 5.0]))
    W = np.exp(-((travel_min / max(sigma, 1.0)) ** 2)).astype(np.float32)
    W[travel_min > sigma * 2.0] = 0.0
    np.fill_diagonal(W, 1.0)
    adj = W / np.maximum(W.sum(axis=1, keepdims=True), 1e-6)
    start_dt = datetime.fromisoformat(meta["start_iso"])
    cal_ext = np.zeros((T + 192, 2), dtype=np.int64)
    for t in range(T + 192):
        dt = start_dt + timedelta(minutes=30 * t)
        cal_ext[t, 0] = dt.hour * 2 + (1 if dt.minute >= 30 else 0)
        cal_ext[t, 1] = dt.weekday()
    sp = {"train": [0, 35040], "val_model": [35040, 43800], "val_ppo": [43800, 52560], "test": [52560, T]}
    return dict(counts=counts, cal_ext=cal_ext, adj=adj, travel_min=travel_min, splits=sp, service_min=35.0)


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
    splits = {"train": [0, 8760], "val_model": [8760, 10950], "val_tune": [10950, 13140], "test": [13140, T_2h]}
    return dict(counts=counts, cal_ext=cal_ext, adj=d30["adj"], splits=splits, L=84, H=4, spd=12)


def eval_pred_metrics(pred, y, topk=3):
    pred = np.maximum(pred, EPS)
    diff = pred - y
    mse = float(np.mean(diff ** 2))
    rmse = math.sqrt(mse)
    mae = float(np.mean(np.abs(diff)))
    r2 = float(1.0 - mse / max(float(np.var(y)), 1e-9))
    nll = float(np.mean(pred - y * np.log(pred)))
    bias = float(pred.sum() / max(float(y.sum()), 1e-9))
    idxk = np.argpartition(-pred, topk - 1, axis=1)[:, :topk]
    covk = float(np.take_along_axis(y, idxk, axis=1).sum() / max(float(y.sum()), 1e-9))
    return dict(R2=r2, RMSE=rmse, MAE=mae, NLL=nll, TopKCov=covk, BiasRatio=bias)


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


# ==================== PART A: PEER FORECASTING MODELS ====================

class STGCNBlock(nn.Module):
    def __init__(self, c_in, c_out, k=3):
        super().__init__()
        self.pad = k - 1
        self.t1 = nn.Conv1d(c_in, 2 * c_out, kernel_size=k)
        self.g = nn.Linear(c_out, c_out)
        self.t2 = nn.Conv1d(c_out, 2 * c_out, kernel_size=k)
        self.res = nn.Linear(c_in, c_out) if c_in != c_out else nn.Identity()
        self.norm = nn.LayerNorm(c_out)
    def forward(self, x, adj):
        # x: (B, L, N, C)
        B, L, N, C = x.shape
        r = self.res(x)
        xt = F.pad(x.permute(0, 2, 3, 1).reshape(B * N, C, L), (self.pad, 0))
        a, b = self.t1(xt).chunk(2, dim=1)
        h = (a * torch.sigmoid(b)).reshape(B, N, -1, L).permute(0, 3, 1, 2)
        h = F.relu(self.g(torch.einsum("ij,bljd->blid", adj, h)))
        C2 = h.shape[-1]
        ht = F.pad(h.permute(0, 2, 3, 1).reshape(B * N, C2, L), (self.pad, 0))
        a2, b2 = self.t2(ht).chunk(2, dim=1)
        h2 = (a2 * torch.sigmoid(b2)).reshape(B, N, C2, L).permute(0, 3, 1, 2)
        return self.norm(r + h2)


class STGCNNet(nn.Module):
    """STGCN (Yu et al., IJCAI 2018) adapted with Poisson softplus output."""
    def __init__(self, n_nodes, adj, L=84, H=4, spd=12, hidden=48):
        super().__init__()
        self.spd, self.H = spd, H
        self.register_buffer("adj", torch.as_tensor(adj, dtype=torch.float32))
        self.in_proj = nn.Linear(5, hidden)
        self.b1 = STGCNBlock(hidden, hidden, k=3)
        self.b2 = STGCNBlock(hidden, hidden, k=3)
        self.head = nn.Sequential(nn.Linear(hidden * 2 + 4, hidden), nn.ReLU(), nn.Linear(hidden, 1))
    def forward(self, x, ch, cf):
        B, L, N = x.shape
        sc_h = cal_to_sincos(ch, self.spd).unsqueeze(2).expand(B, L, N, 4)
        h = self.in_proj(torch.cat([x.unsqueeze(-1), sc_h], dim=-1))
        h = self.b2(self.b1(h, self.adj), self.adj)
        h_pool = torch.cat([h[:, -1], h[:, -self.spd:].mean(1)], dim=-1)
        sc_f = cal_to_sincos(cf, self.spd).unsqueeze(2).expand(B, self.H, N, 4)
        out = self.head(torch.cat([h_pool.unsqueeze(1).expand(B, self.H, N, -1), sc_f], dim=-1)).squeeze(-1)
        return F.softplus(out) + EPS


class GraphWaveNet(nn.Module):
    """Graph WaveNet (Wu et al., IJCAI 2019): adaptive adjacency + dilated gated TCN."""
    def __init__(self, n_nodes, adj, L=84, H=4, spd=12, hidden=48, emb_dim=10):
        super().__init__()
        self.spd, self.H = spd, H
        self.register_buffer("adj", torch.as_tensor(adj, dtype=torch.float32))
        self.nodevec1 = nn.Parameter(torch.randn(n_nodes, emb_dim) * 0.1)
        self.nodevec2 = nn.Parameter(torch.randn(emb_dim, n_nodes) * 0.1)
        self.in_proj = nn.Linear(5, hidden)
        self.dilations = [1, 2, 4, 8]
        self.f_convs = nn.ModuleList([nn.Conv1d(hidden, hidden, 3, dilation=d) for d in self.dilations])
        self.g_convs = nn.ModuleList([nn.Conv1d(hidden, hidden, 3, dilation=d) for d in self.dilations])
        self.gcn_lin = nn.ModuleList([nn.Linear(hidden * 3, hidden) for _ in self.dilations])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in self.dilations])
        self.head = nn.Sequential(nn.Linear(hidden + 4, hidden), nn.ReLU(), nn.Linear(hidden, 1))
    def forward(self, x, ch, cf):
        B, L, N = x.shape
        adp = F.softmax(F.relu(self.nodevec1 @ self.nodevec2), dim=-1)
        sc_h = cal_to_sincos(ch, self.spd).unsqueeze(2).expand(B, L, N, 4)
        h = self.in_proj(torch.cat([x.unsqueeze(-1), sc_h], dim=-1))
        skip = 0.0
        for d, fc, gc, gl, nm in zip(self.dilations, self.f_convs, self.g_convs, self.gcn_lin, self.norms):
            pad = 2 * d
            xt = F.pad(h.permute(0, 2, 3, 1).reshape(B * N, -1, L), (pad, 0))
            ht = (torch.tanh(fc(xt)) * torch.sigmoid(gc(xt))).reshape(B, N, -1, L).permute(0, 3, 1, 2)
            skip = skip + ht[:, -1]
            g_cat = torch.cat([ht, torch.einsum("ij,bljd->blid", self.adj, ht), torch.einsum("ij,bljd->blid", adp, ht)], dim=-1)
            h = nm(h + gl(g_cat))
        sc_f = cal_to_sincos(cf, self.spd).unsqueeze(2).expand(B, self.H, N, 4)
        out = self.head(torch.cat([skip.unsqueeze(1).expand(B, self.H, N, -1), sc_f], dim=-1)).squeeze(-1)
        return F.softplus(out) + EPS


class PatchTSTNet(nn.Module):
    """PatchTST (Nie et al., ICLR 2023): channel-independent patched Transformer + RevIN."""
    def __init__(self, L=84, H=4, patch_len=12, stride=6, d_model=48, nhead=4, nlayers=2):
        super().__init__()
        self.patch_len, self.stride, self.H = patch_len, stride, H
        self.n_patches = (L - patch_len) // stride + 1
        self.patch_proj = nn.Linear(patch_len, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, self.n_patches, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
                                               dropout=0.1, batch_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=nlayers)
        self.head = nn.Linear(self.n_patches * d_model, H)
    def forward(self, x, ch, cf):
        # x: (B, L, N)
        B, L, N = x.shape
        mean = x.mean(dim=1, keepdim=True)
        std = x.std(dim=1, keepdim=True).clamp(min=1e-3)
        xn = (x - mean) / std
        xt = xn.permute(0, 2, 1).reshape(B * N, L)
        patches = xt.unfold(dimension=1, size=self.patch_len, step=self.stride)  # (B*N, P, patch_len)
        h = self.encoder(self.patch_proj(patches) + self.pos_emb)
        out = self.head(h.reshape(B * N, -1)).reshape(B, N, self.H).permute(0, 2, 1)
        out = out * std + mean
        return F.softplus(out) + EPS


class RevINDLinearNet(nn.Module):
    """RevIN (Kim et al., ICLR 2022) + DLinear (Zeng et al., AAAI 2023) for non-stationary shift."""
    def __init__(self, L=84, H=4, kernel=13):
        super().__init__()
        self.pad = kernel // 2
        self.pool = nn.AvgPool1d(kernel, stride=1)
        self.lin_s = nn.Linear(L, H)
        self.lin_t = nn.Linear(L, H)
    def forward(self, x, ch, cf):
        mean = x.mean(dim=1, keepdim=True)
        std = x.std(dim=1, keepdim=True).clamp(min=1e-3)
        xn = (x - mean) / std
        xt = xn.permute(0, 2, 1)
        trend = self.pool(F.pad(xt, (self.pad, self.pad), mode="replicate"))
        seas = xt - trend
        out = (self.lin_s(seas) + self.lin_t(trend)).permute(0, 2, 1)
        out = out * std + mean
        return F.softplus(out) + EPS


def train_peer_forecaster(data, name, seed, device, epochs=22):
    set_seed(seed)
    sp, L, H, spd = data["splits"], data["L"], data["H"], data["spd"]
    counts = torch.from_numpy(data["counts"]).float()
    cal = torch.from_numpy(data["cal_ext"]).long()
    mk = lambda s: np.arange(max(sp[s][0], L), sp[s][1] - H + 1)
    dl_tr = DataLoader(WindowDS(counts, cal, mk("train"), L, H), batch_size=128, shuffle=True, drop_last=True)
    dl_vm = DataLoader(WindowDS(counts, cal, mk("val_model"), L, H), batch_size=256, shuffle=False)
    dl_te = DataLoader(WindowDS(counts, cal, mk("test"), L, H), batch_size=256, shuffle=False)
    N = counts.shape[1]

    if name == "STGCN":
        model = STGCNNet(N, data["adj"], L=L, H=H, spd=spd).to(device)
    elif name == "GraphWaveNet":
        model = GraphWaveNet(N, data["adj"], L=L, H=H, spd=spd).to(device)
    elif name == "PatchTST":
        model = PatchTSTNet(L=L, H=H).to(device)
    elif name == "RevIN_DLinear":
        model = RevINDLinearNet(L=L, H=H).to(device)
    else:
        raise ValueError(name)

    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_nll, best_st, wait = 1e18, None, 0
    for ep in range(1, epochs + 1):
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
            if ep >= 8 and wait >= 5: break
    model.load_state_dict(best_st); model.eval()
    ps = []
    with torch.no_grad():
        for x, ch, cf, _, _ in dl_te:
            ps.append(model(x.to(device), ch.to(device), cf.to(device))[:, 0].cpu().numpy())
    return np.concatenate(ps)


def run_partA_city(d30, city_name, topk, device):
    t0 = time.time()
    data = build_2h_from_30m(d30)
    sp, H = data["splits"], data["H"]
    y_te0 = data["counts"][np.arange(sp["test"][0], sp["test"][1] - H + 1)]
    seeds = [20261130, 20261201, 20261202]
    out = {}
    for mname in ["STGCN", "GraphWaveNet", "PatchTST", "RevIN_DLinear"]:
        ms = []
        for s in seeds:
            pred = train_peer_forecaster(data, mname, s, device)
            ms.append(eval_pred_metrics(pred, y_te0, topk=topk))
        out[mname] = {k: float(np.mean([x[k] for x in ms])) for k in ms[0]}
        v = out[mname]
        print(f"  [PartA {city_name:11s}] {mname:14s} | R2={v['R2']:.4f} | RMSE={v['RMSE']:.3f} | MAE={v['MAE']:.3f} | NLL={v['NLL']:.3f} | Top{topk}={v['TopKCov']*100:.1f}% | Bias={v['BiasRatio']:.3f}", flush=True)
    print(f"  [PartA {city_name} done in {time.time()-t0:.1f}s]", flush=True)
    return out


# ==================== PART B: PEER DISPATCH BASELINES (C-ACCELERATED) ====================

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
    def __init__(self, n_nodes, adj, L=96, H=4, spd=48, d_model=64, dilations=(1, 2, 4, 8, 16), dropout=0.15):
        super().__init__()
        self.L, self.H, self.spd = L, H, spd
        self.register_buffer("adj", torch.as_tensor(adj, dtype=torch.float32))
        self.node_emb = nn.Parameter(torch.randn(n_nodes, d_model) * 0.02)
        self.in_proj = nn.Linear(6, d_model)
        self.blocks = nn.ModuleList([GatedSTBlock(d_model, 3, d, dropout) for d in dilations])
        self.head = nn.Sequential(nn.Linear(d_model * 3 + 5, d_model), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, 1))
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


def infer_datta_30m_from_ckpt(d30, ckpt_path, device, da_lr=2e-3):
    counts_np, cal_np, adj, sp = d30["counts"], d30["cal_ext"], d30["adj"], d30["splits"]
    N, L, H, spd = counts_np.shape[1], 96, 4, 48
    slots = spd * 7
    wh_sum = np.zeros((slots, N), np.float64); wh_cnt = np.zeros(slots, np.float64)
    for t in range(sp["train"][0], sp["train"][1]):
        wh_sum[t % slots] += counts_np[t]; wh_cnt[t % slots] += 1.0
    wh = np.maximum((wh_sum / np.maximum(wh_cnt[:, None], 1.0)).astype(np.float32), 1e-4)
    prior_30m = np.array([wh[t % slots] for t in range(counts_np.shape[0] + 192)], dtype=np.float32)

    counts_t = torch.from_numpy(counts_np).float()
    counts_pad = torch.cat([counts_t, counts_t[-H:]], dim=0)
    cal_t, prior_t = torch.from_numpy(cal_np).long(), torch.from_numpy(prior_30m).float()
    dl_vp = DataLoader(WindowDS(counts_pad, cal_t, np.arange(sp["val_ppo"][0], sp["val_ppo"][1]), L, H, prior_t), batch_size=512, shuffle=False)
    dl_te = DataLoader(WindowDS(counts_pad, cal_t, np.arange(sp["test"][0], sp["test"][1]), L, H, prior_t), batch_size=512, shuffle=False)

    model = STCountNetPrior(N, adj, L=L, H=H, spd=spd, d_model=64, dilations=(1, 2, 4, 8, 16)).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
    model.eval()
    def infer(dl):
        ps = []
        with torch.no_grad():
            for x, ch, cf, _, pf, _ in dl:
                ps.append(model(x.to(device), ch.to(device), cf.to(device), pf.to(device)).cpu().numpy())
        return np.concatenate(ps)
    p_23_raw, p_24_raw = infer(dl_vp), infer(dl_te)
    y_23 = counts_np[sp["val_ppo"][0]:sp["val_ppo"][1]]
    y_24 = counts_np[sp["test"][0]:sp["test"][1]]

    def apply_da(p_raw, y_true, a_init=None):
        T_s, _, N_s = p_raw.shape
        a = np.zeros(N_s, dtype=np.float64) if a_init is None else a_init.copy()
        out = np.zeros_like(p_raw); L_mat = np.eye(N_s) - adj
        for t in range(T_s):
            if t - 1 >= 0:
                pm = np.maximum(p_raw[t - 1, 0].astype(np.float64), EPS)
                ym = y_true[t - 1].astype(np.float64)
                grad = (pm * np.exp(a) - ym) + 0.05 * a + 0.02 * (L_mat @ a)
                a -= da_lr * np.clip(grad, -3.0, 3.0)
                a = np.clip(a, -0.7, 0.7)
            out[t] = p_raw[t] * np.exp(a)[None, :].astype(np.float32)
        return out, a

    p_23_da, a_end = apply_da(p_23_raw, y_23)
    p_24_da, _ = apply_da(p_24_raw, y_24, a_end)
    return y_23, p_23_da, cal_np[sp["val_ppo"][0]:sp["val_ppo"][1]], y_24, p_24_da, cal_np[sp["test"][0]:sp["test"][1]]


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
            if (on_s < best_arr) { best_arr = on_s; k_best = k; }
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
    tmp = tempfile.mkdtemp(prefix="peer_sim_")
    c_path, so_path = os.path.join(tmp, "sim.c"), os.path.join(tmp, "libsim.so")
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


class FastDispatchEnv:
    def __init__(self, y_stream, pred_stream, cal_slice, travel_min, tr_mean, c_lib,
                 n_vehicles=14, min_src_idle=2.0, service_min=34.0, seed=2026):
        self.y, self.pred, self.cal = y_stream, pred_stream, cal_slice
        self.travel_min = np.ascontiguousarray(travel_min, dtype=np.float32)
        self.tr_share = (tr_mean / tr_mean.sum()).astype(np.float32)
        self.N, self.M = int(y_stream.shape[1]), int(n_vehicles)
        self.min_src_idle, self.service_min, self.c_lib = float(min_src_idle), float(service_min), c_lib
        self.T = len(y_stream)
        self.obs_dim = self.N * 6 + 4
        self.actions = [None] + [(s, d) for s in range(self.N) for d in range(self.N) if s != d]
        self.n_actions = len(self.actions)
        self.action_src = np.array([-1] + [s for s, _ in self.actions[1:]], dtype=np.int32)
        self.pair_to_act = {pair: idx for idx, pair in enumerate(self.actions) if pair is not None}

        rng = np.random.default_rng(seed)
        tot = int(np.sum(self.y))
        self.all_arr_t = np.empty(tot, dtype=np.float64)
        self.all_arr_z = np.empty(tot, dtype=np.int32)
        self.step_offsets = np.zeros(self.T + 1, dtype=np.int64)
        pos = 0
        for t in range(self.T):
            t_min = t * 30.0; row = self.y[t]; n_t = int(row.sum())
            if n_t > 0:
                zs = np.repeat(np.arange(self.N, dtype=np.int32), row.astype(np.int32))
                ts = t_min + rng.uniform(0.0, 30.0, size=n_t)
                order = np.argsort(ts)
                self.all_arr_t[pos:pos + n_t] = ts[order]; self.all_arr_z[pos:pos + n_t] = zs[order]
                pos += n_t
            self.step_offsets[t + 1] = pos
        self.resp_buf = np.empty(tot, dtype=np.float64)
        self.reset()

    def reset(self):
        counts = np.maximum(np.floor(self.tr_share * self.M).astype(int), 1)
        diff = self.M - int(counts.sum())
        if diff > 0:
            for idx in np.argsort(-self.tr_share)[:diff]: counts[idx] += 1
        elif diff < 0:
            for idx in np.argsort(-counts):
                if diff == 0: break
                if counts[idx] > 1: counts[idx] -= 1; diff += 1
        self.veh_zone = np.empty(self.M, dtype=np.int32)
        self.veh_free = np.zeros(self.M, dtype=np.float64)
        self.veh_home = np.empty(self.M, dtype=np.int32)
        k = 0
        for zid, c in enumerate(counts):
            self.veh_zone[k:k + c] = zid; self.veh_home[k:k + c] = zid; k += c
        self.t = 0; self.redeploys = 0; self.safety_violations = 0
        return self._get_obs(), self._get_mask()

    def _get_idle_counts(self):
        return np.bincount(self.veh_zone[self.veh_free <= self.t * 30.0], minlength=self.N).astype(np.float32)

    def _get_mask(self, min_idle_override=None):
        thr = self.min_src_idle if min_idle_override is None else float(min_idle_override)
        idle = self._get_idle_counts()
        mask = np.zeros(self.n_actions, dtype=bool); mask[0] = True
        mask[1:] = (idle >= thr)[self.action_src[1:]]
        return mask

    def _get_obs(self):
        t_min = self.t * 30.0; idle = self._get_idle_counts()
        total_at = np.bincount(self.veh_zone, minlength=self.N).astype(np.float32)
        wait = np.maximum(0.0, self.veh_free - t_min)
        tmin_z = np.min(wait[:, None] + self.travel_min[self.veh_zone, :], axis=0).astype(np.float32)
        scale_v = 6.0 if self.N > 10 else 3.0
        scale_p = 5.0 if self.N > 10 else 2.0
        share_s = 10.0 if self.N > 10 else 1.0
        node_feats = np.stack([idle / scale_v, total_at / scale_v, tmin_z / 30.0,
                               self.pred[self.t, 0] / scale_p, self.pred[self.t].mean(0) / scale_p,
                               self.tr_share * share_s], axis=1).ravel()
        ang_d = 2.0 * math.pi * self.cal[self.t, 0] / 48.0
        ang_w = 2.0 * math.pi * self.cal[self.t, 1] / 7.0
        glob = np.array([idle.sum() / self.M, math.sin(ang_d), math.cos(ang_d), math.sin(ang_w)], dtype=np.float32)
        return np.concatenate([node_feats, glob]).astype(np.float32)

    def step(self, action_idx):
        t_min = self.t * 30.0
        moved, violated = False, False
        if action_idx > 0:
            src, dst = self.actions[action_idx]
            cands = np.nonzero((self.veh_zone == src) & (self.veh_free <= t_min))[0]
            if len(cands) > 0:
                if len(cands) < 2:
                    violated = True
                    self.safety_violations += 1
                k = int(cands[0])
                self.veh_zone[k] = dst
                self.veh_free[k] = t_min + float(self.travel_min[src, dst]) * 0.7
                self.redeploys += 1; moved = True

        s0, s1 = int(self.step_offsets[self.t]), int(self.step_offsets[self.t + 1])
        n_arr = s1 - s0
        c_cost = ctypes.c_double(0.0)
        if n_arr > 0:
            self.c_lib.sim_step_c(
                self.M, self.N,
                self.all_arr_t[s0:s1].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                self.all_arr_z[s0:s1].ctypes.data_as(ctypes.POINTER(ctypes.c_int)), n_arr,
                self.veh_zone.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                self.veh_free.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                self.veh_home.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                self.travel_min.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                self.service_min, 0,
                self.resp_buf[s0:s1].ctypes.data_as(ctypes.POINTER(ctypes.c_double)), ctypes.byref(c_cost),
            )
        reward = -float(c_cost.value) - (0.05 if moved else 0.0)
        self.t += 1
        done = (self.t >= self.T)
        if not done:
            return self._get_obs(), self._get_mask(), reward, done, violated
        return np.zeros(self.obs_dim, dtype=np.float32), np.zeros(self.n_actions, dtype=bool), reward, done, violated

    def summary(self):
        rt = self.resp_buf[:int(self.step_offsets[self.T])]
        return dict(
            MeanRespMin=float(rt.mean()),
            P90RespMin=float(np.percentile(rt, 90)),
            Timeout10Pct=float((rt > 10.0).mean() * 100.0),
            Redeploys=int(self.redeploys),
            SafetyViolations=int(self.safety_violations),
        )


def eval_mclp_greedy(env):
    """Operations Research baseline: Rolling-Horizon 10-min Maximum Coverage Location Problem (MCLP)."""
    obs, mask = env.reset(); done = False
    cov_mat = (env.travel_min <= 10.0).astype(np.float32)  # (N, N): can zone i cover zone j within 10 min?
    while not done:
        act = 0
        idle = env._get_idle_counts()
        src_cands = np.nonzero(idle >= 2.0)[0]
        if len(src_cands) > 0:
            demand = env.pred[env.t].mean(0)
            has_idle = (idle > 0).astype(np.float32)
            base_cov = (has_idle @ cov_mat > 0).astype(np.float32)
            uncovered = (1.0 - base_cov) * demand
            if uncovered.sum() > 0.25:
                # Pick dst that covers maximum currently uncovered demand within 10 min
                dst_gain = cov_mat @ uncovered
                dst = int(np.argmax(dst_gain))
                if dst_gain[dst] > 0.25:
                    # Pick src with idle >= 2 and lowest local demand/idle ratio
                    valid_srcs = [s for s in src_cands if s != dst]
                    if valid_srcs:
                        src = min(valid_srcs, key=lambda s: demand[s] / idle[s])
                        act = env.pair_to_act[(src, dst)]
        obs, mask, _, done, _ = env.step(act)
    return env.summary()


class ACNet(nn.Module):
    def __init__(self, obs_dim, n_actions, hidden=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(obs_dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh())
        self.pi = nn.Linear(hidden, n_actions)
        self.v = nn.Linear(hidden, 1)
    def forward(self, obs, mask):
        h = self.net(obs)
        return self.pi(h).masked_fill(~mask, -1e9), self.v(h).squeeze(-1)


class QNet(nn.Module):
    def __init__(self, obs_dim, n_actions, hidden=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(obs_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, n_actions))
    def forward(self, obs):
        return self.net(obs)


def expert_action(env):
    idle = env._get_idle_counts()
    if (idle > 0).sum() < 2: return 0
    demand = env.pred[env.t].mean(0)
    denom = 0.5 if env.N > 10 else 0.25
    score = demand / (idle + denom)
    dst = int(np.argmax(score))
    src_cands = np.nonzero((idle >= 2.0) & (np.arange(env.N) != dst))[0]
    if len(src_cands) == 0: return 0
    src = int(src_cands[int(np.argmin(demand[src_cands] / idle[src_cands]))])
    if score[dst] > (demand[src] / max(0.5, idle[src] - 0.75)) * 1.8:
        return env.pair_to_act[(src, dst)]
    return 0


def train_and_eval_bc_only(env_tr, env_te, device, hidden=128):
    set_seed(20261130)
    ac = ACNet(env_tr.obs_dim, env_tr.n_actions, hidden).to(device)
    obs, mask = env_tr.reset()
    obss, masks, acts = [], [], []
    done = False
    while not done:
        act = expert_action(env_tr)
        obss.append(obs); masks.append(mask); acts.append(act)
        obs, mask, _, done, _ = env_tr.step(act)
    opt = torch.optim.Adam(ac.parameters(), lr=1e-3)
    dl = DataLoader(torch.utils.data.TensorDataset(
        torch.from_numpy(np.array(obss)), torch.from_numpy(np.array(masks)), torch.from_numpy(np.array(acts)).long()),
        batch_size=512, shuffle=True)
    for _ in range(20):
        for bo, bm, ba in dl:
            logits, _ = ac(bo.to(device), bm.to(device))
            loss = F.cross_entropy(logits, ba.to(device))
            opt.zero_grad(); loss.backward(); opt.step()
    ac.eval(); obs, mask = env_te.reset(); done = False
    while not done:
        with torch.no_grad():
            logits, _ = ac(torch.from_numpy(obs).unsqueeze(0).to(device), torch.from_numpy(mask).unsqueeze(0).to(device))
            act = int(torch.argmax(logits, dim=-1).item())
        obs, mask, _, done, _ = env_te.step(act)
    return env_te.summary()


def train_and_eval_masked_dqn(env_tr, env_te, device, hidden=128, n_episodes=15):
    """Value-based DRL baseline: Double-DQN with replay buffer, target net, and safety mask."""
    set_seed(20261130)
    q = QNet(env_tr.obs_dim, env_tr.n_actions, hidden).to(device)
    qt = QNet(env_tr.obs_dim, env_tr.n_actions, hidden).to(device)
    qt.load_state_dict(q.state_dict())
    opt = torch.optim.Adam(q.parameters(), lr=5e-4)
    buf = deque(maxlen=40000)
    gamma, step_i = 0.98, 0
    best_resp, best_st = 1e18, None

    for ep in range(1, n_episodes + 1):
        eps = max(0.05, 0.40 * (1.0 - ep / n_episodes))
        obs, mask = env_tr.reset(); done = False
        while not done:
            if random.random() < eps:
                valid = np.nonzero(mask)[0]
                act = int(valid[random.randrange(len(valid))])
            else:
                with torch.no_grad():
                    qv = q(torch.from_numpy(obs).unsqueeze(0).to(device)).squeeze(0)
                    qv[~torch.from_numpy(mask).to(device)] = -1e9
                    act = int(torch.argmax(qv).item())
            n_obs, n_mask, rew, done, _ = env_tr.step(act)
            buf.append((obs, act, rew, n_obs, n_mask, float(done)))
            obs, mask = n_obs, n_mask
            step_i += 1
            if len(buf) >= 2048 and step_i % 16 == 0:
                batch = random.sample(buf, 256)
                bo = torch.from_numpy(np.array([b[0] for b in batch])).to(device)
                ba = torch.tensor([b[1] for b in batch], dtype=torch.long, device=device)
                br = torch.tensor([b[2] for b in batch], dtype=torch.float32, device=device)
                bno = torch.from_numpy(np.array([b[3] for b in batch])).to(device)
                bnm = torch.from_numpy(np.array([b[4] for b in batch])).to(device)
                bd = torch.tensor([b[5] for b in batch], dtype=torch.float32, device=device)
                with torch.no_grad():
                    q_next_online = q(bno).masked_fill(~bnm, -1e9)
                    a_next = q_next_online.argmax(dim=-1)
                    q_next = qt(bno).gather(1, a_next.unsqueeze(1)).squeeze(1)
                    target = br + gamma * (1.0 - bd) * q_next
                q_pred = q(bo).gather(1, ba.unsqueeze(1)).squeeze(1)
                loss = F.smooth_l1_loss(q_pred, target)
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(q.parameters(), 5.0); opt.step()
            if step_i % 1000 == 0:
                qt.load_state_dict(q.state_dict())
        sm = env_tr.summary()
        if sm["MeanRespMin"] < best_resp:
            best_resp = sm["MeanRespMin"]; best_st = {k: v.cpu().clone() for k, v in q.state_dict().items()}
    if best_st is not None: q.load_state_dict(best_st)
    q.eval(); obs, mask = env_te.reset(); done = False
    while not done:
        with torch.no_grad():
            qv = q(torch.from_numpy(obs).unsqueeze(0).to(device)).squeeze(0)
            qv[~torch.from_numpy(mask).to(device)] = -1e9
            act = int(torch.argmax(qv).item())
        obs, mask, _, done, _ = env_te.step(act)
    return env_te.summary()


def train_and_eval_lagrangian_ppo(env_tr, env_te, device, hidden=128, n_episodes=20):
    """Soft-Constraint Safe RL: Primal-Dual Lagrangian PPO (min_src_idle=1, penalizes idle<2 violations)."""
    set_seed(20261130)
    ac = ACNet(env_tr.obs_dim, env_tr.n_actions, hidden).to(device)
    gamma, lam_gae, clip_eps = 0.98, 0.95, 0.15

    # BC warm-start on unconstrained (idle>=1) mask so it's a fair soft-constraint comparison!
    obs, mask = env_tr.reset()
    obss, masks, acts, rews = [], [], [], []
    done = False
    while not done:
        act = expert_action(env_tr)
        obss.append(obs); masks.append(mask); acts.append(act)
        obs, mask, r, done, _ = env_tr.step(act)
        rews.append(r)
    rets = np.zeros(len(rews), dtype=np.float32); g = 0.0
    for k in reversed(range(len(rews))): g = rews[k] + gamma * g; rets[k] = g
    bc_opt = torch.optim.Adam(ac.parameters(), lr=1e-3)
    dl_bc = DataLoader(torch.utils.data.TensorDataset(
        torch.from_numpy(np.array(obss)), torch.from_numpy(np.array(masks)),
        torch.from_numpy(np.array(acts)).long(), torch.from_numpy(rets)), batch_size=512, shuffle=True)
    for _ in range(18):
        for bo, bm, ba, br in dl_bc:
            logits, val = ac(bo.to(device), bm.to(device))
            loss = F.cross_entropy(logits, ba.to(device)) + 0.1 * F.mse_loss(val, br.to(device))
            bc_opt.zero_grad(); loss.backward(); bc_opt.step()

    opt = torch.optim.Adam(ac.parameters(), lr=1.5e-4)
    lag_mult = 0.5  # dual multiplier for safety violation cost
    best_score, best_st = 1e18, None

    for ep in range(1, n_episodes + 1):
        obs, mask = env_tr.reset()
        buf_obs, buf_mask, buf_act, buf_logp, buf_rew, buf_val = [], [], [], [], [], []
        done = False
        while not done:
            with torch.no_grad():
                logits, val = ac(torch.from_numpy(obs).unsqueeze(0).to(device), torch.from_numpy(mask).unsqueeze(0).to(device))
                dist = torch.distributions.Categorical(logits=logits)
                act = dist.sample(); logp = dist.log_prob(act)
            n_obs, n_mask, rew, done, violated = env_tr.step(int(act.item()))
            eff_rew = rew - (lag_mult * 1.0 if violated else 0.0)
            buf_obs.append(obs); buf_mask.append(mask); buf_act.append(int(act.item()))
            buf_logp.append(float(logp.item())); buf_rew.append(eff_rew); buf_val.append(float(val.item()))
            obs, mask = n_obs, n_mask
            if len(buf_obs) >= 2190 or done:
                T_b = len(buf_rew); adv = np.zeros(T_b, dtype=np.float32); last_gae = 0.0
                next_val = 0.0 if done else float(ac(torch.from_numpy(obs).unsqueeze(0).to(device), torch.from_numpy(mask).unsqueeze(0).to(device))[1].item())
                for k in reversed(range(T_b)):
                    nv = next_val if k == T_b - 1 else buf_val[k + 1]
                    last_gae = (buf_rew[k] + gamma * nv - buf_val[k]) + gamma * lam_gae * last_gae
                    adv[k] = last_gae
                ret = adv + np.array(buf_val, dtype=np.float32)
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                bo, bm = torch.from_numpy(np.array(buf_obs)).to(device), torch.from_numpy(np.array(buf_mask)).to(device)
                ba, bold = torch.from_numpy(np.array(buf_act)).long().to(device), torch.from_numpy(np.array(buf_logp)).float().to(device)
                badv, bret = torch.from_numpy(adv).float().to(device), torch.from_numpy(ret).float().to(device)
                for _ in range(4):
                    logits, vals = ac(bo, bm)
                    dist = torch.distributions.Categorical(logits=logits)
                    ratio = torch.exp(dist.log_prob(ba) - bold)
                    loss = (-torch.min(ratio * badv, torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * badv).mean()
                            + 0.5 * F.mse_loss(vals, bret) - 0.002 * dist.entropy().mean())
                    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(ac.parameters(), 0.5); opt.step()
                buf_obs.clear(); buf_mask.clear(); buf_act.clear(); buf_logp.clear(); buf_rew.clear(); buf_val.clear()
        sm = env_tr.summary()
        viol_rate = sm["SafetyViolations"] / float(env_tr.T)
        lag_mult = float(np.clip(lag_mult + 2.0 * (viol_rate - 0.005), 0.0, 10.0))
        if sm["MeanRespMin"] < best_score:
            best_score = sm["MeanRespMin"]; best_st = {k: v.cpu().clone() for k, v in ac.state_dict().items()}
    if best_st is not None: ac.load_state_dict(best_st)
    ac.eval(); obs, mask = env_te.reset(); done = False
    while not done:
        with torch.no_grad():
            logits, _ = ac(torch.from_numpy(obs).unsqueeze(0).to(device), torch.from_numpy(mask).unsqueeze(0).to(device))
            act = int(torch.argmax(logits, dim=-1).item())
        obs, mask, _, done, _ = env_te.step(act)
    return env_te.summary()


def run_partB_city(d30, ckpt_path, c_lib, city_name, n_veh, da_lr, hidden, device):
    print(f"\n=== Part B Dispatch Peer Baselines: {city_name} ({n_veh} vehicles) ===", flush=True)
    y_23, p_23, cal_23, y_24, p_24, cal_24 = infer_datta_30m_from_ckpt(d30, ckpt_path, device, da_lr=da_lr)
    tr_mean = d30["counts"][d30["splits"]["train"][0]:d30["splits"]["train"][1]].mean(0)
    t_min, svc = d30["travel_min"], d30["service_min"]

    env_tr_m2 = FastDispatchEnv(y_23, p_23, cal_23, t_min, tr_mean, c_lib, n_vehicles=n_veh, min_src_idle=2.0, service_min=svc)
    env_te_m2 = FastDispatchEnv(y_24, p_24, cal_24, t_min, tr_mean, c_lib, n_vehicles=n_veh, min_src_idle=2.0, service_min=svc)
    env_tr_m1 = FastDispatchEnv(y_23, p_23, cal_23, t_min, tr_mean, c_lib, n_vehicles=n_veh, min_src_idle=1.0, service_min=svc)
    env_te_m1 = FastDispatchEnv(y_24, p_24, cal_24, t_min, tr_mean, c_lib, n_vehicles=n_veh, min_src_idle=1.0, service_min=svc)

    res = {}
    res["MCLP_Greedy"] = eval_mclp_greedy(env_te_m2)
    print(f"  [{city_name}] MCLP_Greedy    | Mean={res['MCLP_Greedy']['MeanRespMin']:.2f}m | P90={res['MCLP_Greedy']['P90RespMin']:.2f}m | >10m={res['MCLP_Greedy']['Timeout10Pct']:.1f}% | Moves={res['MCLP_Greedy']['Redeploys']} | Viol={res['MCLP_Greedy']['SafetyViolations']}", flush=True)

    res["BC_Only"] = train_and_eval_bc_only(env_tr_m2, env_te_m2, device, hidden=hidden)
    print(f"  [{city_name}] BC_Only        | Mean={res['BC_Only']['MeanRespMin']:.2f}m | P90={res['BC_Only']['P90RespMin']:.2f}m | >10m={res['BC_Only']['Timeout10Pct']:.1f}% | Moves={res['BC_Only']['Redeploys']} | Viol={res['BC_Only']['SafetyViolations']}", flush=True)

    res["Masked_DQN"] = train_and_eval_masked_dqn(env_tr_m2, env_te_m2, device, hidden=hidden, n_episodes=15)
    print(f"  [{city_name}] Masked_DQN     | Mean={res['Masked_DQN']['MeanRespMin']:.2f}m | P90={res['Masked_DQN']['P90RespMin']:.2f}m | >10m={res['Masked_DQN']['Timeout10Pct']:.1f}% | Moves={res['Masked_DQN']['Redeploys']} | Viol={res['Masked_DQN']['SafetyViolations']}", flush=True)

    res["Lagrangian_PPO"] = train_and_eval_lagrangian_ppo(env_tr_m1, env_te_m1, device, hidden=hidden, n_episodes=20)
    print(f"  [{city_name}] Lagrangian_PPO | Mean={res['Lagrangian_PPO']['MeanRespMin']:.2f}m | P90={res['Lagrangian_PPO']['P90RespMin']:.2f}m | >10m={res['Lagrangian_PPO']['Timeout10Pct']:.1f}% | Moves={res['Lagrangian_PPO']['Redeploys']} | Viol={res['Lagrangian_PPO']['SafetyViolations']}", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sb-npz", default="/hy-tmp/paper_suite/shuangbei_8zones_30m.npz")
    ap.add_argument("--sb-ckpt", default="/hy-tmp/paper_suite/outputs/stcountnet_shuangbei_30m_best.pt")
    ap.add_argument("--nyc-bin", default="/hy-tmp/nyc31_suite/nyc_ems_31zones_30m_counts.bin")
    ap.add_argument("--nyc-meta", default="/hy-tmp/nyc31_suite/nyc_ems_31zones_30m_meta.json")
    ap.add_argument("--nyc-ckpt", default="/hy-tmp/nyc31_suite/outputs/stcountnet_nyc31_30m_best.pt")
    ap.add_argument("--out-dir", default="/hy-tmp/peer_suite/outputs")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] {device}", flush=True)

    d_sb = load_shuangbei_30m(args.sb_npz)
    d_nyc = load_nyc_30m(args.nyc_bin, args.nyc_meta)

    print("\n=== PART A: Peer Forecasting Baselines (STGCN, GraphWaveNet, PatchTST, RevIN-DLinear) ===", flush=True)
    pred_sb = run_partA_city(d_sb, "Twin-Cities", topk=3, device=device)
    pred_nyc = run_partA_city(d_nyc, "NYC_31Zones", topk=10, device=device)
    json.dump({"Twin-Cities": pred_sb, "NYC_31Zones": pred_nyc},
              open(os.path.join(args.out_dir, "peer_forecasting_baselines.json"), "w"), indent=2)

    c_lib = compile_c_sim()
    disp_sb = run_partB_city(d_sb, args.sb_ckpt, c_lib, "Twin-Cities_14v", n_veh=14, da_lr=2e-3, hidden=128, device=device)
    disp_nyc = run_partB_city(d_nyc, args.nyc_ckpt, c_lib, "NYC_31Zones_160v", n_veh=160, da_lr=1e-3, hidden=256, device=device)
    json.dump({"Twin-Cities_14v": disp_sb, "NYC_31Zones_160v": disp_nyc},
              open(os.path.join(args.out_dir, "peer_dispatch_baselines.json"), "w"), indent=2)

    print("\n=== ALL PEER BASELINES COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
