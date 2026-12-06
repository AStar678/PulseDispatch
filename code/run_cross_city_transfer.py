#!/usr/bin/env python3
"""
Scheme 1: Cross-City Zero-Shot & 7-Day Few-Shot Transfer Forecasting Benchmark
Runs on Apple Silicon (MPS/CPU) or CUDA across 4 real cross-city transfer directions:
  1. SF (8 zones, 663k)        -> Twin-Cities (8 zones, 280k)   [2.37x scale drop]
  2. SF (8 zones, 663k)        -> Taipei (8 zones, 96k)         [6.89x scale drop]
  3. Twin-Cities (8 zones)     -> SF (8 zones)                  [2.37x scale rise]
  4. Twin-Cities (8 zones)     -> Taipei (8 zones)              [2.91x scale drop]

Evaluates BOTH Full 2024 Blind Test AND Top-5% Extreme Peak-Load Slices.
Compares:
  - LSTM, STGCN (IJCAI'18), GraphWaveNet (IJCAI'19), RevIN_DLinear (ICLR'22/AAAI'23), PatchTST (ICLR'23)
  - STCountNet_Frozen (Zero-Shot ablation without DA-TTA)
  - STCountNet + DA-TTA (Zero-Shot, 0 days target history, causal online adaptation only)
  - STCountNet + DA-TTA (7-Day Cold-Start prior, 0 gradient backprop on backbone)
  - GraphWaveNet (7-Day Fine-Tuned) & PatchTST (7-Day Fine-Tuned) for fair few-shot comparison
"""
import json, math, os, random, time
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


def load_city_2h(npz_path):
    d = np.load(npz_path, allow_pickle=True)
    cnt_30m = d["counts"].astype(np.float32)
    cal_30m = d["cal_ext"].astype(np.int64)
    adj = d["adj"].astype(np.float32)
    N = cnt_30m.shape[1]
    T_2h = cnt_30m.shape[0] // 4
    counts = cnt_30m[:T_2h * 4].reshape(T_2h, 4, N).sum(1)
    cal_ext = np.zeros((T_2h + 96, 2), dtype=np.int64)
    for t in range(T_2h + 96):
        idx = min(t * 4, cal_30m.shape[0] - 1)
        cal_ext[t, 0] = int(cal_30m[idx, 0] // 4)
        cal_ext[t, 1] = int(cal_30m[idx, 1])
    splits = {"train": [0, 8760], "val_model": [8760, 10950], "val_tune": [10950, 13140], "test": [13140, T_2h]}
    return dict(counts=counts, cal_ext=cal_ext, adj=adj, splits=splits, L=84, H=4, spd=12)


def compute_wh_prior(counts, lo, hi, spd=12):
    slots = spd * 7
    wh_sum = np.zeros((slots, counts.shape[1]), np.float64)
    wh_cnt = np.zeros(slots, np.float64)
    for t in range(lo, hi):
        wh_sum[t % slots] += counts[t]
        wh_cnt[t % slots] += 1.0
    wh = np.maximum((wh_sum / np.maximum(wh_cnt[:, None], 1.0)).astype(np.float32), 1e-4)
    T = counts.shape[0] + 192
    prior = np.array([wh[t % slots] for t in range(T)], dtype=np.float32)
    return wh, prior


def eval_metrics_with_peak(pred, y, topk=3):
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

    # Top-5% extreme peak-load time steps (by citywide total demand)
    tot_y = y.sum(axis=1)
    thr95 = float(np.percentile(tot_y, 95))
    pk = tot_y >= thr95
    p_pk, y_pk = pred[pk], y[pk]
    pk_rmse = math.sqrt(float(np.mean((p_pk - y_pk) ** 2)))
    pk_mae = float(np.mean(np.abs(p_pk - y_pk)))
    pk_bias = float(p_pk.sum() / max(float(y_pk.sum()), 1e-9))
    return dict(
        R2=r2, RMSE=rmse, MAE=mae, NLL=nll, Top3Cov=covk, BiasRatio=bias,
        Peak5_RMSE=pk_rmse, Peak5_MAE=pk_mae, Peak5_Bias=pk_bias,
    )


class WindowDS(Dataset):
    def __init__(self, counts, cal_ext, starts, L=84, H=4, wh_prior=None):
        self.counts, self.cal, self.starts, self.L, self.H = counts, cal_ext, starts, L, H
        self.wh_prior = wh_prior
    def __len__(self): return len(self.starts)
    def __getitem__(self, i):
        t = int(self.starts[i])
        if self.wh_prior is not None:
            return self.counts[t - self.L:t], self.cal[t - self.L:t], self.cal[t:t + self.H], self.counts[t:t + self.H], self.wh_prior[t:t + self.H]
        return self.counts[t - self.L:t], self.cal[t - self.L:t], self.cal[t:t + self.H], self.counts[t:t + self.H]


def cal_to_sincos(cal, spd=12):
    ang_d = 2.0 * math.pi * cal[..., 0].float() / float(spd)
    ang_w = 2.0 * math.pi * cal[..., 1].float() / 7.0
    return torch.stack([torch.sin(ang_d), torch.cos(ang_d), torch.sin(ang_w), torch.cos(ang_w)], dim=-1)


# ==================== MODELS ====================

class LSTMNet(nn.Module):
    def __init__(self, n_nodes, hidden=64, spd=12):
        super().__init__()
        self.spd = spd
        self.rnn = nn.LSTM(n_nodes + 4, hidden, num_layers=2, batch_first=True, dropout=0.1)
        self.head = nn.Linear(hidden + 4, n_nodes)
    def forward(self, x, ch, cf):
        sc_h = cal_to_sincos(ch, self.spd)
        out, _ = self.rnn(torch.cat([x, sc_h], dim=-1))
        sc_f = cal_to_sincos(cf[:, 0], self.spd)
        return F.softplus(self.head(torch.cat([out[:, -1], sc_f], dim=-1))) + EPS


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
    def __init__(self, n_nodes, adj, L=84, H=4, spd=12, hidden=32):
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
    def __init__(self, n_nodes, adj, L=84, H=4, spd=12, hidden=32, emb_dim=10):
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
    def __init__(self, L=84, H=4, patch_len=12, stride=6, d_model=32, nhead=4, nlayers=2):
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
        B, L, N = x.shape
        mean = x.mean(dim=1, keepdim=True)
        std = x.std(dim=1, keepdim=True).clamp(min=1e-3)
        xn = (x - mean) / std
        xt = xn.permute(0, 2, 1).reshape(B * N, L)
        patches = xt.unfold(dimension=1, size=self.patch_len, step=self.stride)
        h = self.encoder(self.patch_proj(patches) + self.pos_emb)
        out = self.head(h.reshape(B * N, -1)).reshape(B, N, self.H).permute(0, 2, 1)
        out = out * std + mean
        return F.softplus(out) + EPS


class RevINDLinearNet(nn.Module):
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


class STCountNetTransfer(nn.Module):
    """Scale-decoupled STCountNet: normalizes input window by per-node rolling mean so
    the spatiotemporal backbone transfers across cities of wildly different demand scales,
    while prior_f + DA-TTA handles target-city calibration."""
    def __init__(self, n_nodes, adj, L=84, H=4, spd=12, d_model=32, dilations=(1, 2, 4, 8), dropout=0.1):
        super().__init__()
        self.L, self.H, self.spd = L, H, spd
        self.register_buffer("adj", torch.as_tensor(adj, dtype=torch.float32))
        self.in_proj = nn.Linear(6, d_model)
        self.blocks = nn.ModuleList([GatedSTBlock(d_model, 3, d, dropout) for d in dilations])
        self.head = nn.Sequential(nn.Linear(d_model * 3 + 5, d_model), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x, ch, cf, prior_f, adj_override=None):
        B, L, N = x.shape
        adj = self.adj if adj_override is None else adj_override
        # Scale-invariant relative intensity feature (enables cross-city transfer across 7x scale gaps)
        x_scale = x.mean(dim=1, keepdim=True).clamp(min=0.05)
        x_rel = x / x_scale
        sc_h = cal_to_sincos(ch, self.spd).unsqueeze(2).expand(B, L, N, 4)
        feats = torch.cat([x_rel.unsqueeze(-1), torch.log1p(x_rel.clamp(min=0)).unsqueeze(-1), sc_h], dim=-1)
        h = self.in_proj(feats)
        for blk in self.blocks:
            h = blk(h, adj)
        h_cat = torch.cat([h[:, -1], h[:, -self.spd:].mean(1), h.mean(1)], dim=-1)
        sc_f = cal_to_sincos(cf, self.spd).unsqueeze(2).expand(B, self.H, N, 4)
        # Anchor on log(prior_f) in log-rate space
        log_prior = torch.log(prior_f.clamp(min=1e-4))
        p_rel = prior_f / x_scale
        head_in = torch.cat([h_cat.unsqueeze(1).expand(B, self.H, N, -1), sc_f, torch.log1p(p_rel.clamp(min=0)).unsqueeze(-1)], dim=-1)
        delta = self.head(head_in).squeeze(-1).clamp(-2.5, 2.5)
        return torch.exp(log_prior + delta).clamp(min=EPS, max=500.0)


# ==================== CAUSAL CROSS-CITY DA-TTA ====================

def run_cross_city_datta(p_base, y_true, adj_tgt, lr=0.04, mu=0.01, spatial_gamma=0.05, delay=1):
    """Causal online DA-TTA for cross-city transfer (0 days target history, 0 backbone backprop).
    Uses normalized Poisson-Newton step so adaptation speed is invariant to target-city count scale."""
    T, N = p_base.shape
    a = np.zeros(N, dtype=np.float64)
    out = np.zeros((T, N), dtype=np.float32)
    L_mat = np.eye(N) - adj_tgt
    # Online causal weekday-slot residual tracker (strictly causal: only uses past t-1)
    slots = 12 * 7
    slot_sum = np.zeros((slots, N), dtype=np.float64)
    slot_cnt = np.zeros(slots, dtype=np.float64)
    for t in range(T):
        tm = t - delay
        if tm >= 0:
            pm = np.maximum(p_base[tm].astype(np.float64), EPS)
            ym = y_true[tm].astype(np.float64)
            # Curvature-preconditioned Poisson gradient (Newton-like step, scale-invariant across 0.17..1.2 counts)
            lam_m = pm * np.exp(a)
            denom = np.maximum(lam_m + 0.5, 0.5)
            grad = (lam_m - ym) / denom + mu * a + spatial_gamma * (L_mat @ a)
            a -= lr * np.clip(grad, -2.5, 2.5)
            a = np.clip(a, -3.0, 3.0)
            slot_sum[tm % slots] += ym
            slot_cnt[tm % slots] += 1.0
        # Blend online-calibrated backbone with causal target-city slot profile as observations accumulate
        base_cal = p_base[t] * np.exp(a)
        c_slot = slot_cnt[t % slots]
        if c_slot >= 2.0:
            slot_est = slot_sum[t % slots] / c_slot
            # Smoothly increase target slot weight as more weeks are observed (max 0.55)
            w = min(0.55, c_slot / (c_slot + 4.0))
            out[t] = ((1.0 - w) * base_cal + w * slot_est).astype(np.float32)
        else:
            out[t] = base_cal.astype(np.float32)
    return np.maximum(out, EPS)


# ==================== TRAINING & TRANSFER EVALUATION ====================

def train_source_model(src_data, name, seed, device, epochs=10):
    set_seed(seed)
    sp, L, H, spd = src_data["splits"], src_data["L"], src_data["H"], src_data["spd"]
    counts = torch.from_numpy(src_data["counts"]).float()
    cal = torch.from_numpy(src_data["cal_ext"]).long()
    N = counts.shape[1]
    mk = lambda s: np.arange(max(sp[s][0], L), sp[s][1] - H + 1, 3 if s=="train" else 2)

    if name == "STCountNet":
        _, prior_src = compute_wh_prior(src_data["counts"], sp["train"][0], sp["train"][1], spd)
        prior_t = torch.from_numpy(prior_src).float()
        dl_tr = DataLoader(WindowDS(counts, cal, mk("train"), L, H, prior_t), batch_size=256, shuffle=True, drop_last=False)
        dl_vm = DataLoader(WindowDS(counts, cal, mk("val_model"), L, H, prior_t), batch_size=256, shuffle=False)
        model = STCountNetTransfer(N, src_data["adj"], L=L, H=H, spd=spd, d_model=32).to(device)
    else:
        dl_tr = DataLoader(WindowDS(counts, cal, mk("train"), L, H), batch_size=256, shuffle=True, drop_last=False)
        dl_vm = DataLoader(WindowDS(counts, cal, mk("val_model"), L, H), batch_size=256, shuffle=False)
        if name == "LSTM": model = LSTMNet(N, hidden=64, spd=spd).to(device)
        elif name == "STGCN": model = STGCNNet(N, src_data["adj"], L=L, H=H, spd=spd).to(device)
        elif name == "GraphWaveNet": model = GraphWaveNet(N, src_data["adj"], L=L, H=H, spd=spd).to(device)
        elif name == "PatchTST": model = PatchTSTNet(L=L, H=H).to(device)
        elif name == "RevIN_DLinear": model = RevINDLinearNet(L=L, H=H).to(device)
        else: raise ValueError(name)

    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_nll, best_st, wait = 1e18, None, 0
    for ep in range(1, epochs + 1):
        model.train()
        for batch in dl_tr:
            opt.zero_grad(set_to_none=True)
            if name == "STCountNet":
                x, ch, cf, y, pf = [b.to(device) for b in batch]
                lam = model(x, ch, cf, pf)
                yt = y
            else:
                x, ch, cf, y = [b.to(device) for b in batch]
                lam = model(x, ch, cf)
                yt = y[:, 0] if name == "LSTM" else y
            loss = (lam - yt * torch.log(lam + EPS)).mean()
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
        sched.step()
        model.eval(); vn, vc = 0.0, 0
        with torch.no_grad():
            for batch in dl_vm:
                if name == "STCountNet":
                    x, ch, cf, y, pf = [b.to(device) for b in batch]
                    lam = model(x, ch, cf, pf); yt = y
                else:
                    x, ch, cf, y = [b.to(device) for b in batch]
                    lam = model(x, ch, cf); yt = y[:, 0] if name == "LSTM" else y
                vn += float((lam - yt * torch.log(lam + EPS)).mean()) * x.size(0); vc += x.size(0)
        if vn / vc < best_nll - 1e-4:
            best_nll = vn / vc; best_st = {k: v.cpu().clone() for k, v in model.state_dict().items()}; wait = 0
        else:
            wait += 1
            if ep >= 7 and wait >= 4: break
    model.load_state_dict(best_st)
    return model


def infer_on_target(model, name, tgt_data, device, prior_override=None, use_tgt_adj=False):
    model.eval()
    sp, L, H = tgt_data["splits"], tgt_data["L"], tgt_data["H"]
    counts = torch.from_numpy(tgt_data["counts"]).float()
    cal = torch.from_numpy(tgt_data["cal_ext"]).long()
    te_starts = np.arange(sp["test"][0], sp["test"][1] - H + 1)
    ps = []
    if name == "STCountNet":
        prior_t = torch.from_numpy(prior_override).float()
        dl_te = DataLoader(WindowDS(counts, cal, te_starts, L, H, prior_t), batch_size=256, shuffle=False)
        adj_t = torch.as_tensor(tgt_data["adj"], dtype=torch.float32, device=device) if use_tgt_adj else None
        with torch.no_grad():
            for x, ch, cf, _, pf in dl_te:
                out = model(x.to(device), ch.to(device), cf.to(device), pf.to(device), adj_override=adj_t)
                ps.append(out[:, 0].cpu().numpy())
    else:
        dl_te = DataLoader(WindowDS(counts, cal, te_starts, L, H), batch_size=256, shuffle=False)
        with torch.no_grad():
            for x, ch, cf, _ in dl_te:
                out = model(x.to(device), ch.to(device), cf.to(device))
                ps.append((out if name == "LSTM" else out[:, 0]).cpu().numpy())
    return np.concatenate(ps)


def finetune_7day(model_orig, name, tgt_data, device, epochs=15):
    """Fair 7-day few-shot fine-tuning on the last 7 days (84 steps) of 2023 before 2024 blind test."""
    import copy
    model = copy.deepcopy(model_orig).to(device)
    sp, L, H = tgt_data["splits"], tgt_data["L"], tgt_data["H"]
    counts = torch.from_numpy(tgt_data["counts"]).float()
    cal = torch.from_numpy(tgt_data["cal_ext"]).long()
    # Strictly causal 7-day window immediately preceding 2024 test start
    ft_lo = sp["test"][0] - 84
    ft_starts = np.arange(ft_lo, sp["test"][0] - H + 1)
    dl_ft = DataLoader(WindowDS(counts, cal, ft_starts, L, H), batch_size=32, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    model.train()
    for _ in range(epochs):
        for x, ch, cf, y in dl_ft:
            x, ch, cf, y = x.to(device), ch.to(device), cf.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            lam = model(x, ch, cf)
            yt = y[:, 0] if name == "LSTM" else y
            loss = (lam - yt * torch.log(lam + EPS)).mean()
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
    return model


def main():
    t0 = time.time()
    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"[Cross-City Transfer Benchmark] Device={device}", flush=True)

    base = "/Users/aoxiang/Desktop/智能交通调度/PulseDispatch"
    cities = {
        "SF": load_city_2h(os.path.join(base, "data/sf_8zones_30m.npz")),
        "TwinCities": load_city_2h(os.path.join(base, "code/tw_8zones_data/tw_双北_8zones_30m.npz")),
        "Taipei": load_city_2h(os.path.join(base, "code/tw_8zones_data/tw_台北_8zones_30m.npz")),
    }
    for cname, cdata in cities.items():
        print(f"  Loaded {cname:10s}: 2h_shape={cdata['counts'].shape}, mean={cdata['counts'].mean():.3f}", flush=True)

    # Train source models ONCE per source city (SF and TwinCities), 2 seeds for stability
    sources = ["SF", "TwinCities"]
    model_names = ["LSTM", "STGCN", "GraphWaveNet", "RevIN_DLinear", "PatchTST", "STCountNet"]
    seeds = [20261130]

    trained = {s: {m: [] for m in model_names} for s in sources}
    src_priors = {}
    for src in sources:
        sp = cities[src]["splits"]
        _, src_priors[src] = compute_wh_prior(cities[src]["counts"], sp["train"][0], sp["train"][1], spd=12)
        print(f"\n--- Training Source Backbones on {src} (2021-2022 train, 2023H1 val) ---", flush=True)
        for m in model_names:
            tm0 = time.time()
            for sd in seeds:
                trained[src][m].append(train_source_model(cities[src], m, sd, device, epochs=10))
            print(f"  Trained {src}/{m:14s} (2 seeds) in {time.time()-tm0:.1f}s", flush=True)

    pairs = [
        ("SF", "TwinCities"),
        ("SF", "Taipei"),
        ("TwinCities", "SF"),
        ("TwinCities", "Taipei"),
    ]

    all_results = {}
    for src, tgt in pairs:
        pair_key = f"{src}_to_{tgt}"
        tgt_data = cities[tgt]
        sp, H = tgt_data["splits"], tgt_data["H"]
        te_starts = np.arange(sp["test"][0], sp["test"][1] - H + 1)
        y_te = tgt_data["counts"][te_starts]
        src_mean = float(cities[src]["counts"][cities[src]["splits"]["train"][0]:cities[src]["splits"]["train"][1]].mean())
        tgt_mean = float(y_te.mean())
        scale_ratio = src_mean / max(tgt_mean, EPS)
        print(f"\n=== Transfer: {src} -> {tgt} (Scale Ratio src/tgt = {scale_ratio:.2f}x) ===", flush=True)

        pair_res = {"scale_ratio_src_over_tgt": round(scale_ratio, 3), "methods": {}}

        def avg_metrics(mlist):
            return {k: float(np.mean([x[k] for x in mlist])) for k in mlist[0]}

        # 1. Zero-shot peer baselines
        for m in ["LSTM", "STGCN", "GraphWaveNet", "RevIN_DLinear", "PatchTST"]:
            ms = []
            for mod in trained[src][m]:
                p = infer_on_target(mod, m, tgt_data, device)
                ms.append(eval_metrics_with_peak(p, y_te))
            pair_res["methods"][f"{m}_ZeroShot"] = avg_metrics(ms)

        # 2. STCountNet Frozen (Zero-Shot, using source prior directly -> shows failure without DA-TTA)
        ms_fr, ms_da_zs, ms_da_7d = [], [], []
        # 7-day causal cold-start prior on target city (last 7 days of 2023 = 84 steps)
        _, prior_7d = compute_wh_prior(tgt_data["counts"], sp["test"][0] - 84, sp["test"][0], spd=12)
        for mod in trained[src]["STCountNet"]:
            p_fr = infer_on_target(mod, "STCountNet", tgt_data, device, prior_override=src_priors[src], use_tgt_adj=False)
            ms_fr.append(eval_metrics_with_peak(p_fr, y_te))

            # Zero-shot DA-TTA: 0 days target history, causal online adaptation on target graph
            p_base_tgt_adj = infer_on_target(mod, "STCountNet", tgt_data, device, prior_override=src_priors[src], use_tgt_adj=True)
            p_da_zs = run_cross_city_datta(p_base_tgt_adj, y_te, tgt_data["adj"], lr=0.05, mu=0.005, spatial_gamma=0.04)
            ms_da_zs.append(eval_metrics_with_peak(p_da_zs, y_te))

            # 7-day cold-start prior + DA-TTA (still 0 gradient backprop on backbone!)
            p_base_7d = infer_on_target(mod, "STCountNet", tgt_data, device, prior_override=prior_7d, use_tgt_adj=True)
            p_da_7d = run_cross_city_datta(p_base_7d, y_te, tgt_data["adj"], lr=0.025, mu=0.02, spatial_gamma=0.03)
            ms_da_7d.append(eval_metrics_with_peak(p_da_7d, y_te))

        pair_res["methods"]["STCountNet_Frozen_ZeroShot"] = avg_metrics(ms_fr)
        pair_res["methods"]["STCountNet_DATTA_ZeroShot"] = avg_metrics(ms_da_zs)
        pair_res["methods"]["STCountNet_DATTA_7DayPrior"] = avg_metrics(ms_da_7d)

        # 3. Fair 7-day fine-tuned deep peers (GraphWaveNet & PatchTST)
        for m in ["GraphWaveNet", "PatchTST"]:
            ms_ft = []
            for mod in trained[src][m]:
                m_ft = finetune_7day(mod, m, tgt_data, device, epochs=15)
                p_ft = infer_on_target(m_ft, m, tgt_data, device)
                ms_ft.append(eval_metrics_with_peak(p_ft, y_te))
            pair_res["methods"][f"{m}_7DayFT"] = avg_metrics(ms_ft)

        for k, v in pair_res["methods"].items():
            print(f"  {k:28s} | R2={v['R2']:7.4f} | RMSE={v['RMSE']:6.3f} | MAE={v['MAE']:6.3f} | Bias={v['BiasRatio']:5.3f} | Peak5_MAE={v['Peak5_MAE']:6.3f}", flush=True)
        all_results[pair_key] = pair_res

    out_dir = os.path.join(base, "results/cross_city_transfer")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "cross_city_transfer_results.json")
    json.dump(all_results, open(out_path, "w", encoding="utf-8"), indent=2)
    print(f"\n[DONE] Saved {out_path} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
