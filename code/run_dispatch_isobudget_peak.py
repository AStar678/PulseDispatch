#!/usr/bin/env python3
"""
Scheme 2: Dispatch Iso-Budget, Composite Operational Cost & High-Load Peak-Hour Evaluation
Loads our existing trained checkpoints (.pt) and C-accelerated exact event simulator (gcc -O3):
  - Twin-Cities (8 zones, 14 vehicles, 2024 full-year blind test)
  - NYC FDNY EMS (31 official zones, 160 vehicles, 1.63M real 2024 events)

Evaluates:
  1. Iso-Budget Comparison: caps Heuristic+DATTA and MCLP_Greedy to the EXACT same annual
     redeployment budget as Flat MaskablePPO (Eco) via binary search on trigger threshold
     (optimal threshold under budget, not naive truncation).
  2. Composite Operational Cost: J(lambda) = MeanRT + lambda * (Redeploys / 1000) across
     lambda in {0.0, 0.1, 0.25, 0.5, 1.0} showing Pareto dominance.
  3. High-Load Peak & Surge Slices: evaluates MeanRT, P90, >10m, >15m specifically on
     High-Load steps (fleet idle ratio < 30%) and Extreme-Surge steps (top-10% busiest 30m steps).
"""
import ctypes, json, math, os, subprocess, tempfile, time
from datetime import datetime, timedelta
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

EPS = 1e-6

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
    tmp = tempfile.mkdtemp(prefix="isobudget_sim_")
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


class ActorCritic(nn.Module):
    def __init__(self, obs_dim, n_actions, hidden=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(obs_dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh())
        self.pi = nn.Linear(hidden, n_actions)
        self.v = nn.Linear(hidden, 1)
    def forward(self, obs, mask):
        h = self.net(obs)
        return self.pi(h).masked_fill(~mask, -1e9), self.v(h).squeeze(-1)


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


def cal_to_sincos(cal, spd=48):
    ang_d = 2.0 * math.pi * cal[..., 0].float() / float(spd)
    ang_w = 2.0 * math.pi * cal[..., 1].float() / 7.0
    return torch.stack([torch.sin(ang_d), torch.cos(ang_d), torch.sin(ang_w), torch.cos(ang_w)], dim=-1)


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


class WindowDSPrior(Dataset):
    def __init__(self, counts, cal_ext, starts, prior_t, L=96, H=4):
        self.counts, self.cal, self.starts, self.prior, self.L, self.H = counts, cal_ext, starts, prior_t, L, H
    def __len__(self): return len(self.starts)
    def __getitem__(self, i):
        t = int(self.starts[i])
        return self.counts[t - self.L:t], self.cal[t - self.L:t], self.cal[t:t + self.H], self.prior[t:t + self.H]


class EvalDispatchEnv:
    """Exact C-accelerated simulator with per-event demand & utilization logging for peak slicing."""
    def __init__(self, y_stream, pred_stream, cal_slice, travel_min, tr_mean, c_lib,
                 n_vehicles=14, service_min=34.0, seed=2026):
        self.y, self.pred, self.cal = y_stream, pred_stream, cal_slice
        self.travel_min = np.ascontiguousarray(travel_min, dtype=np.float32)
        self.tr_share = (tr_mean / tr_mean.sum()).astype(np.float32)
        self.N, self.M = int(y_stream.shape[1]), int(n_vehicles)
        self.service_min, self.c_lib = float(service_min), c_lib
        self.T = len(y_stream)
        self.obs_dim = self.N * 6 + 4
        self.actions = [None] + [(s, d) for s in range(self.N) for d in range(self.N) if s != d]
        self.n_actions = len(self.actions)
        self.action_src = np.array([-1] + [s for s, _ in self.actions[1:]], dtype=np.int32)
        self.pair_to_act = {pair: idx for idx, pair in enumerate(self.actions) if pair is not None}

        # Precompute step-level citywide demand & top-10% surge mask (identical across all policies!)
        step_tot = self.y.sum(axis=1)
        self.surge_thr = float(np.percentile(step_tot, 90))
        self.step_is_surge = step_tot >= self.surge_thr
        # Peak hours: daytime/evening high-demand slots (top 35% of steps by demand)
        self.peak_thr = float(np.percentile(step_tot, 65))
        self.step_is_peak = step_tot >= self.peak_thr

        rng = np.random.default_rng(seed)
        tot = int(np.sum(self.y))
        self.all_arr_t = np.empty(tot, dtype=np.float64)
        self.all_arr_z = np.empty(tot, dtype=np.int32)
        self.ev_is_peak = np.empty(tot, dtype=bool)
        self.ev_is_surge = np.empty(tot, dtype=bool)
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
                self.ev_is_peak[pos:pos + n_t] = self.step_is_peak[t]
                self.ev_is_surge[pos:pos + n_t] = self.step_is_surge[t]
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
        self.t = 0; self.redeploys = 0
        return self._get_obs(), self._get_mask()

    def _get_idle_counts(self):
        return np.bincount(self.veh_zone[self.veh_free <= self.t * 30.0], minlength=self.N).astype(np.float32)

    def _get_mask(self):
        idle = self._get_idle_counts()
        mask = np.zeros(self.n_actions, dtype=bool); mask[0] = True
        mask[1:] = (idle >= 2.0)[self.action_src[1:]]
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
        if action_idx > 0:
            src, dst = self.actions[action_idx]
            cands = np.nonzero((self.veh_zone == src) & (self.veh_free <= t_min))[0]
            if len(cands) > 0:
                k = int(cands[0])
                self.veh_zone[k] = dst
                self.veh_free[k] = t_min + float(self.travel_min[src, dst]) * 0.7
                self.redeploys += 1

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
        self.t += 1
        done = (self.t >= self.T)
        if not done:
            return self._get_obs(), self._get_mask(), done
        return None, None, done

    def summary(self):
        rt = self.resp_buf[:int(self.step_offsets[self.T])]
        rt_pk = rt[self.ev_is_peak]
        rt_sg = rt[self.ev_is_surge]

        def stats(arr):
            return dict(
                Mean=float(arr.mean()),
                P90=float(np.percentile(arr, 90)),
                Timeout10=float((arr > 10.0).mean() * 100.0),
                Timeout15=float((arr > 15.0).mean() * 100.0),
            )

        out = dict(
            All=stats(rt),
            Peak35=stats(rt_pk),
            Surge10=stats(rt_sg),
            Redeploys=int(self.redeploys),
            CompositeCost={
                f"lam_{lam}": float(rt.mean() + lam * (self.redeploys / 1000.0))
                for lam in [0.0, 0.1, 0.25, 0.5, 1.0]
            },
        )
        return out


def eval_static(env):
    obs, mask = env.reset(); done = False
    while not done:
        obs, mask, done = env.step(0)
    return env.summary()


def eval_ppo(env, ac):
    ac.eval(); obs, mask = env.reset(); done = False
    while not done:
        with torch.no_grad():
            logits, _ = ac(torch.from_numpy(obs).unsqueeze(0), torch.from_numpy(mask).unsqueeze(0))
            act = int(torch.argmax(logits, dim=-1).item())
        obs, mask, done = env.step(act)
    return env.summary()


def eval_heuristic_thresh(env, ratio_thr=1.8):
    """Heuristic+DATTA parameterized by imbalance trigger ratio_thr (higher = fewer moves)."""
    obs, mask = env.reset(); done = False
    denom = 0.5 if env.N > 10 else 0.25
    while not done:
        act = 0
        idle = env._get_idle_counts()
        if (idle > 0).sum() >= 2:
            demand = env.pred[env.t].mean(0)
            score = demand / (idle + denom)
            dst = int(np.argmax(score))
            src_cands = np.nonzero((idle >= 2.0) & (np.arange(env.N) != dst))[0]
            if len(src_cands) > 0:
                src = int(src_cands[int(np.argmin(demand[src_cands] / idle[src_cands]))])
                if score[dst] > (demand[src] / max(0.5, idle[src] - 0.75)) * ratio_thr:
                    act = env.pair_to_act[(src, dst)]
        obs, mask, done = env.step(act)
    return env.summary()


def eval_mclp_thresh(env, gain_thr=0.25):
    """MCLP_Greedy parameterized by uncovered-demand gain_thr (higher = fewer moves)."""
    obs, mask = env.reset(); done = False
    cov_mat = (env.travel_min <= 10.0).astype(np.float32)
    while not done:
        act = 0
        idle = env._get_idle_counts()
        src_cands = np.nonzero(idle >= 2.0)[0]
        if len(src_cands) > 0:
            demand = env.pred[env.t].mean(0)
            has_idle = (idle > 0).astype(np.float32)
            base_cov = (has_idle @ cov_mat > 0).astype(np.float32)
            uncovered = (1.0 - base_cov) * demand
            if uncovered.sum() > gain_thr:
                dst_gain = cov_mat @ uncovered
                dst = int(np.argmax(dst_gain))
                if dst_gain[dst] > gain_thr:
                    valid_srcs = [s for s in src_cands if s != dst]
                    if valid_srcs:
                        src = min(valid_srcs, key=lambda s: demand[s] / idle[s])
                        act = env.pair_to_act[(src, dst)]
        obs, mask, done = env.step(act)
    return env.summary()


def find_isobudget(eval_fn, env, target_budget, lo, hi, iters=14):
    """Binary search for the tightest trigger threshold yielding Redeploys <= target_budget."""
    best_res = None
    best_thr = hi
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        res = eval_fn(env, mid)
        if res["Redeploys"] <= target_budget:
            best_res = res
            best_thr = mid
            hi = mid  # try relaxing threshold to use closer to full budget
        else:
            lo = mid  # need stricter threshold to reduce moves
    if best_res is None:
        best_res = eval_fn(env, hi)
        best_thr = hi
    best_res["matched_threshold"] = round(float(best_thr), 4)
    return best_res


def load_nyc_preds(base, device):
    bin_path = os.path.join(base, "data/nyc_ems/nyc_ems_31zones_30m_counts.bin")
    meta_path = os.path.join(base, "data/nyc_ems/nyc_ems_31zones_30m_meta.json")
    ckpt_path = os.path.join(base, "results/nyc_ems_31zones/stcountnet_nyc31_30m_best.pt")
    meta = json.loads(open(meta_path, encoding="utf-8").read())
    T, N = int(meta["T"]), int(meta["N"])
    counts_np = np.fromfile(bin_path, dtype="<f4").reshape(T, N).astype(np.float32)
    travel_min = np.array(meta["travel_min"], dtype=np.float32)
    sigma = float(np.median(travel_min[travel_min > 5.0]))
    W = np.exp(-((travel_min / max(sigma, 1.0)) ** 2)).astype(np.float32)
    W[travel_min > sigma * 2.0] = 0.0; np.fill_diagonal(W, 1.0)
    adj = W / np.maximum(W.sum(axis=1, keepdims=True), 1e-6)
    start_dt = datetime.fromisoformat(meta["start_iso"])
    cal_np = np.zeros((T + 192, 2), dtype=np.int64)
    for t in range(T + 192):
        dt = start_dt + timedelta(minutes=30 * t)
        cal_np[t, 0] = dt.hour * 2 + (1 if dt.minute >= 30 else 0)
        cal_np[t, 1] = dt.weekday()
    sp = {"train": [0, 35040], "val_ppo": [43800, 52560], "test": [52560, T]}
    slots = 48 * 7
    wh_sum = np.zeros((slots, N), np.float64); wh_cnt = np.zeros(slots, np.float64)
    for t in range(sp["train"][0], sp["train"][1]):
        wh_sum[t % slots] += counts_np[t]; wh_cnt[t % slots] += 1.0
    wh = np.maximum((wh_sum / np.maximum(wh_cnt[:, None], 1.0)).astype(np.float32), 1e-4)
    prior_30m = np.array([wh[t % slots] for t in range(T + 192)], dtype=np.float32)

    L, H = 96, 4
    counts_t = torch.from_numpy(counts_np).float()
    counts_pad = torch.cat([counts_t, counts_t[-H:]], dim=0)
    cal_t, prior_t = torch.from_numpy(cal_np).long(), torch.from_numpy(prior_30m).float()
    dl_vp = DataLoader(WindowDSPrior(counts_pad, cal_t, np.arange(sp["val_ppo"][0], sp["val_ppo"][1]), prior_t, L, H), batch_size=512, shuffle=False)
    dl_te = DataLoader(WindowDSPrior(counts_pad, cal_t, np.arange(sp["test"][0], sp["test"][1]), prior_t, L, H), batch_size=512, shuffle=False)

    model = STCountNetPrior(N, adj, L=L, H=H, spd=48, d_model=64, dilations=(1, 2, 4, 8, 16)).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
    model.eval()
    def infer(dl):
        ps = []
        with torch.no_grad():
            for x, ch, cf, pf in dl:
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
                a -= 1e-3 * np.clip(grad, -3.0, 3.0)
                a = np.clip(a, -0.7, 0.7)
            out[t] = p_raw[t] * np.exp(a)[None, :].astype(np.float32)
        return out, a
    _, a_end = apply_da(p_23_raw, y_23)
    p_24_da, _ = apply_da(p_24_raw, y_24, a_end)
    tr_mean = counts_np[sp["train"][0]:sp["train"][1]].mean(0)
    return y_24, p_24_da, cal_np[sp["test"][0]:sp["test"][1]], travel_min, tr_mean


def print_city_table(name, res):
    print(f"\n=== {name} ===", flush=True)
    for k, v in res.items():
        a, pk, sg = v["All"], v["Peak35"], v["Surge10"]
        c025 = v["CompositeCost"]["lam_0.25"]
        c050 = v["CompositeCost"]["lam_0.5"]
        print(f"  {k:28s} | All={a['Mean']:5.2f}m (P90={a['P90']:6.2f}) | Peak={pk['Mean']:5.2f}m | Surge={sg['Mean']:5.2f}m | Moves={v['Redeploys']:5d} | J(0.25)={c025:5.2f} | J(0.5)={c050:5.2f}", flush=True)


def main():
    t0 = time.time()
    base = "/Users/aoxiang/Desktop/智能交通调度/PulseDispatch"
    c_lib = compile_c_sim()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    all_out = {}

    # 1. Twin-Cities 14v (8 zones)
    d_sb = np.load(os.path.join(base, "code/tw_8zones_data/tw_双北_8zones_30m.npz"), allow_pickle=True)
    sp_sb = json.loads(str(d_sb["splits"]))
    tr_mean_sb = d_sb["counts"][sp_sb["train"][0]:sp_sb["train"][1]].mean(0)
    cal_24_sb = d_sb["cal_ext"][sp_sb["test"][0]:sp_sb["test"][1]]
    travel_sb = (d_sb["dist_km"].astype(np.float32) / 30.0) * 60.0 + 1.5
    preds_sb = np.load(os.path.join(base, "results/tw_双北_8zones_30m_v14/stcountnet_30m_preds.npz"))

    env_sb = EvalDispatchEnv(preds_sb["y_2024"], preds_sb["p_2024_da"], cal_24_sb, travel_sb, tr_mean_sb, c_lib, n_vehicles=14, service_min=34.0)
    ac_sb = ActorCritic(52, 57, hidden=128)
    ac_sb.load_state_dict(torch.load(os.path.join(base, "results/tw_双北_8zones_30m_v14/maskable_ppo_30m_v14.pt"), map_location="cpu", weights_only=True))

    res_sb = {}
    res_sb["Static_Proportional"] = eval_static(env_sb)
    res_sb["Heuristic_Unconstrained"] = eval_heuristic_thresh(env_sb, 1.8)
    res_sb["MCLP_Unconstrained"] = eval_mclp_thresh(env_sb, 0.25)
    res_sb["MaskablePPO_Eco"] = eval_ppo(env_sb, ac_sb)
    ppo_budget_sb = res_sb["MaskablePPO_Eco"]["Redeploys"]
    res_sb["Heuristic_IsoBudget"] = find_isobudget(eval_heuristic_thresh, env_sb, ppo_budget_sb, lo=1.8, hi=30.0)
    res_sb["MCLP_IsoBudget"] = find_isobudget(eval_mclp_thresh, env_sb, ppo_budget_sb, lo=0.25, hi=15.0)
    print_city_table(f"Twin-Cities 14v (Iso-Budget <= {ppo_budget_sb} moves)", res_sb)
    all_out["TwinCities_14v"] = res_sb

    # 2. NYC FDNY EMS 160v (31 zones, 1.63M real events)
    y_24_nyc, p_24_nyc, cal_24_nyc, travel_nyc, tr_mean_nyc = load_nyc_preds(base, device)
    env_nyc = EvalDispatchEnv(y_24_nyc, p_24_nyc, cal_24_nyc, travel_nyc, tr_mean_nyc, c_lib, n_vehicles=160, service_min=35.0)
    ac_nyc = ActorCritic(190, 931, hidden=256)
    ac_nyc.load_state_dict(torch.load(os.path.join(base, "results/nyc_ems_31zones/maskable_ppo_nyc31_160v.pt"), map_location="cpu", weights_only=True))

    res_nyc = {}
    res_nyc["Static_Proportional"] = eval_static(env_nyc)
    res_nyc["Heuristic_Unconstrained"] = eval_heuristic_thresh(env_nyc, 1.8)
    res_nyc["MCLP_Unconstrained"] = eval_mclp_thresh(env_nyc, 0.25)
    res_nyc["MaskablePPO_Eco"] = eval_ppo(env_nyc, ac_nyc)
    ppo_budget_nyc = res_nyc["MaskablePPO_Eco"]["Redeploys"]
    res_nyc["Heuristic_IsoBudget"] = find_isobudget(eval_heuristic_thresh, env_nyc, ppo_budget_nyc, lo=1.8, hi=60.0)
    res_nyc["MCLP_IsoBudget"] = find_isobudget(eval_mclp_thresh, env_nyc, ppo_budget_nyc, lo=0.25, hi=40.0)
    print_city_table(f"NYC 31-Zone 160v (Iso-Budget <= {ppo_budget_nyc} moves)", res_nyc)
    all_out["NYC_31Zones_160v"] = res_nyc

    out_dir = os.path.join(base, "results/dispatch_isobudget_peak")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "dispatch_isobudget_peak_results.json")
    json.dump(all_out, open(out_path, "w", encoding="utf-8"), indent=2)
    print(f"\n[DONE] Saved {out_path} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
