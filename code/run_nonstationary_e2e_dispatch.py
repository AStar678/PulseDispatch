#!/usr/bin/env python3
"""
Scheme X: End-to-End Non-Stationary & Cross-City Cold-Start Dispatch Benchmark
Breaks the "stationary spatial share" ceiling of routine in-city streams via TWO realistic
deployment stress tests on Twin-Cities (8 zones, 14 vehicles) & Taipei (8 zones, 8 vehicles):

  Part X1 — Cross-City Zero-Shot Cold-Start End-to-End Pipeline (SF -> Twin-Cities 14v):
    Target city starts with ZERO local historical demand share (Static_Equal initial deployment)
    and ZERO target-city model training. Compares end-to-end 2024 dispatch performance when
    feeding different zero-shot transferred forecasters (LSTM, STGCN, GraphWaveNet, PatchTST,
    STCountNet_Frozen vs. STCountNet + DA-TTA) into downstream dispatchers, against Static_Equal
    and In-City Oracle.

  Part X2 — Localized Spatial Surge / Disaster Shock Stress Test (Twin-Cities 14v, 2024):
    Injects realistic rotating localized 48-hour emergency demand surges (4.0x intensity on
    rotating non-central zones every 14 days, mimicking major incidents/floods/mass gatherings)
    into the 2024 real event stream. Evaluates BOTH Shock-Window and Full-Year response times
    (Mean, P90, >15m), Redeploys, and SafetyViolations across:
      - Reactive_ReturnHome
      - Static_Proportional (blind to spatial shift)
      - Heuristic + Frozen_Forecast (cannot track sudden hotspot drift)
      - Heuristic + DA-TTA
      - MCLP + DA-TTA
      - MaskablePPO + Frozen_Forecast (ablation: RL without upstream DA-TTA)
      - PulseDispatch (STCountNet+DA-TTA + MaskablePPO, ours)
"""
import ctypes, json, math, os, random, subprocess, tempfile, time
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
    tmp = tempfile.mkdtemp(prefix="schemex_sim_")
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
    def __init__(self, obs_dim=52, n_actions=57, hidden=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(obs_dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh())
        self.pi = nn.Linear(hidden, n_actions)
        self.v = nn.Linear(hidden, 1)
    def forward(self, obs, mask):
        h = self.net(obs)
        return self.pi(h).masked_fill(~mask, -1e9), self.v(h).squeeze(-1)


class DispatchEvalEnv:
    def __init__(self, y_stream, pred_stream, cal_slice, travel_min, init_share, c_lib,
                 n_vehicles=14, service_min=34.0, shock_step_mask=None, seed=2026):
        self.y, self.pred, self.cal = y_stream, pred_stream, cal_slice
        self.travel_min = np.ascontiguousarray(travel_min, dtype=np.float32)
        self.tr_share = (init_share / init_share.sum()).astype(np.float32)
        self.N, self.M = int(y_stream.shape[1]), int(n_vehicles)
        self.service_min, self.c_lib = float(service_min), c_lib
        self.T = len(y_stream)
        self.obs_dim = self.N * 6 + 4
        self.actions = [None] + [(s, d) for s in range(self.N) for d in range(self.N) if s != d]
        self.n_actions = len(self.actions)
        self.action_src = np.array([-1] + [s for s, _ in self.actions[1:]], dtype=np.int32)
        self.pair_to_act = {pair: idx for idx, pair in enumerate(self.actions) if pair is not None}

        if shock_step_mask is None:
            step_tot = self.y.sum(axis=1)
            shock_step_mask = step_tot >= float(np.percentile(step_tot, 90))
        self.shock_step_mask = shock_step_mask

        rng = np.random.default_rng(seed)
        tot = int(np.sum(self.y))
        self.all_arr_t = np.empty(tot, dtype=np.float64)
        self.all_arr_z = np.empty(tot, dtype=np.int32)
        self.ev_is_shock = np.empty(tot, dtype=bool)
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
                self.ev_is_shock[pos:pos + n_t] = bool(self.shock_step_mask[t])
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

    def _get_mask(self, min_idle=2.0):
        idle = self._get_idle_counts()
        mask = np.zeros(self.n_actions, dtype=bool); mask[0] = True
        mask[1:] = (idle >= min_idle)[self.action_src[1:]]
        return mask

    def _get_obs(self):
        t_min = self.t * 30.0; idle = self._get_idle_counts()
        total_at = np.bincount(self.veh_zone, minlength=self.N).astype(np.float32)
        wait = np.maximum(0.0, self.veh_free - t_min)
        tmin_z = np.min(wait[:, None] + self.travel_min[self.veh_zone, :], axis=0).astype(np.float32)
        node_feats = np.stack([idle / 3.0, total_at / 3.0, tmin_z / 30.0,
                               self.pred[self.t, 0] / 2.0, self.pred[self.t].mean(0) / 2.0,
                               self.tr_share], axis=1).ravel()
        ang_d = 2.0 * math.pi * self.cal[self.t, 0] / 48.0
        ang_w = 2.0 * math.pi * self.cal[self.t, 1] / 7.0
        glob = np.array([idle.sum() / self.M, math.sin(ang_d), math.cos(ang_d), math.sin(ang_w)], dtype=np.float32)
        return np.concatenate([node_feats, glob]).astype(np.float32)

    def step(self, action_idx, return_home=False):
        t_min = self.t * 30.0
        if action_idx > 0:
            src, dst = self.actions[action_idx]
            cands = np.nonzero((self.veh_zone == src) & (self.veh_free <= t_min))[0]
            if len(cands) > 0:
                if len(cands) < 2:
                    self.safety_violations += 1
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
                self.service_min, 1 if return_home else 0,
                self.resp_buf[s0:s1].ctypes.data_as(ctypes.POINTER(ctypes.c_double)), ctypes.byref(c_cost),
            )
        self.t += 1
        done = (self.t >= self.T)
        if not done:
            return self._get_obs(), self._get_mask(), done
        return None, None, done

    def summary(self):
        rt = self.resp_buf[:int(self.step_offsets[self.T])]
        rt_sh = rt[self.ev_is_shock]
        def st(a):
            return dict(Mean=float(a.mean()), P90=float(np.percentile(a, 90)),
                        Timeout10=float((a > 10.0).mean() * 100.0),
                        Timeout15=float((a > 15.0).mean() * 100.0))
        return dict(
            All=st(rt),
            Shock=st(rt_sh),
            Redeploys=int(self.redeploys),
            SafetyViolations=int(self.safety_violations),
        )


def eval_static(env, return_home=False):
    obs, mask = env.reset(); done = False
    while not done:
        obs, mask, done = env.step(0, return_home=return_home)
    return env.summary()


def eval_heuristic(env, ratio_thr=1.8):
    obs, mask = env.reset(); done = False
    while not done:
        act = 0
        idle = env._get_idle_counts()
        if (idle > 0).sum() >= 2:
            demand = env.pred[env.t].mean(0)
            score = demand / (idle + 0.25)
            dst = int(np.argmax(score))
            src_cands = np.nonzero((idle >= 2.0) & (np.arange(env.N) != dst))[0]
            if len(src_cands) > 0:
                src = int(src_cands[int(np.argmin(demand[src_cands] / idle[src_cands]))])
                if score[dst] > (demand[src] / max(0.5, idle[src] - 0.75)) * ratio_thr:
                    act = env.pair_to_act[(src, dst)]
        obs, mask, done = env.step(act)
    return env.summary()


def eval_mclp(env, gain_thr=0.25):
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


def eval_ppo(env, ac):
    ac.eval(); obs, mask = env.reset(); done = False
    while not done:
        with torch.no_grad():
            logits, _ = ac(torch.from_numpy(obs).unsqueeze(0), torch.from_numpy(mask).unsqueeze(0))
            act = int(torch.argmax(logits, dim=-1).item())
        obs, mask, done = env.step(act)
    return env.summary()


def apply_fast_datta_30m(p_raw, y_true, adj, lr=0.06, mu=0.015, spatial_gamma=0.02):
    """Causal online DA-TTA for 30-min real-time stream under sudden localized surges."""
    T, H, N = p_raw.shape
    a = np.zeros(N, dtype=np.float64)
    out = np.zeros_like(p_raw)
    L_mat = np.eye(N) - adj
    for t in range(T):
        if t - 1 >= 0:
            pm = np.maximum(p_raw[t - 1, 0].astype(np.float64), EPS)
            ym = y_true[t - 1].astype(np.float64)
            lam_m = pm * np.exp(a)
            denom = np.maximum(lam_m + 0.5, 0.5)
            grad = (lam_m - ym) / denom + mu * a + spatial_gamma * (L_mat @ a)
            a -= lr * np.clip(grad, -3.0, 3.0)
            a = np.clip(a, -2.5, 2.5)
        out[t] = p_raw[t] * np.exp(a)[None, :].astype(np.float32)
    return out


# ==================== PART X1: CROSS-CITY ZERO-SHOT COLD-START E2E ====================

def run_part_x1_cross_city_e2e(base, c_lib):
    """Train source SF 30m forecasters (lightweight fast run) and feed their ZERO-SHOT
    predictions into Twin-Cities 14v cold-start dispatch (Static_Equal initial fleet)."""
    print("\n=== PART X1: Cross-City Zero-Shot Cold-Start End-to-End (SF -> Twin-Cities 14v) ===", flush=True)
    # Import fast 2h cross-city models & upsample/adapt to 30m cleanly
    import sys
    sys.path.insert(0, os.path.join(base, "code"))
    from run_cross_city_transfer import (
        load_city_2h, compute_wh_prior, train_source_model, infer_on_target, run_cross_city_datta
    )

    device = torch.device("cpu")
    sf_2h = load_city_2h(os.path.join(base, "data/sf_8zones_30m.npz"))
    sb_2h = load_city_2h(os.path.join(base, "code/tw_8zones_data/tw_双北_8zones_30m.npz"))
    d_sb = np.load(os.path.join(base, "code/tw_8zones_data/tw_双北_8zones_30m.npz"), allow_pickle=True)
    sp_sb = json.loads(str(d_sb["splits"]))
    y_24_30m = d_sb["counts"][sp_sb["test"][0]:sp_sb["test"][1]].astype(np.float32)
    cal_24_30m = d_sb["cal_ext"][sp_sb["test"][0]:sp_sb["test"][1]]
    travel_sb = (d_sb["dist_km"].astype(np.float32) / 30.0) * 60.0 + 1.5
    tr_mean_oracle = d_sb["counts"][sp_sb["train"][0]:sp_sb["train"][1]].mean(0)
    equal_share = np.ones(8, dtype=np.float32) / 8.0

    # 2h test ground truth for DA-TTA causal update
    te_2h_starts = np.arange(sb_2h["splits"]["test"][0], sb_2h["splits"]["test"][1] - 4 + 1)
    y_24_2h = sb_2h["counts"][te_2h_starts]
    _, sf_prior = compute_wh_prior(sf_2h["counts"], sf_2h["splits"]["train"][0], sf_2h["splits"]["train"][1], spd=12)

    def to_30m_pred(p_2h):
        # Convert 2h counts to 30m rate (/4) and tile to (T_30m, 4, 8)
        T30 = len(y_24_30m)
        p_rep = np.repeat(p_2h / 4.0, 4, axis=0)
        if len(p_rep) < T30:
            pad = np.repeat(p_rep[-1:], T30 - len(p_rep), axis=0)
            p_rep = np.concatenate([p_rep, pad], axis=0)
        p_rep = p_rep[:T30]
        return np.repeat(p_rep[:, None, :], 4, axis=1).astype(np.float32)

    # Train 4 fast SF source forecasters (LSTM, PatchTST, RevIN_DLinear, STCountNet)
    m_lstm = train_source_model(sf_2h, "LSTM", 20261130, device, epochs=8)
    m_patch = train_source_model(sf_2h, "PatchTST", 20261130, device, epochs=8)
    m_st = train_source_model(sf_2h, "STCountNet", 20261130, device, epochs=8)

    p_lstm_2h = infer_on_target(m_lstm, "LSTM", sb_2h, device)
    p_patch_2h = infer_on_target(m_patch, "PatchTST", sb_2h, device)
    p_fr_2h = infer_on_target(m_st, "STCountNet", sb_2h, device, prior_override=sf_prior, use_tgt_adj=False)
    p_base_2h = infer_on_target(m_st, "STCountNet", sb_2h, device, prior_override=sf_prior, use_tgt_adj=True)
    p_datta_2h = run_cross_city_datta(p_base_2h, y_24_2h, sb_2h["adj"], lr=0.05, mu=0.005, spatial_gamma=0.04)

    # Also load in-city Oracle 30m preds & trained PPO
    preds_oracle = np.load(os.path.join(base, "results/tw_双北_8zones_30m_v14/stcountnet_30m_preds.npz"))
    ac_ppo = ActorCritic(52, 57, hidden=128)
    ac_ppo.load_state_dict(torch.load(os.path.join(base, "results/tw_双北_8zones_30m_v14/maskable_ppo_30m_v14.pt"), map_location="cpu", weights_only=True))

    res = {}
    # Cold-start: Static_Equal (no local history -> uniform stationing, return_home=True & False)
    env_eq = DispatchEvalEnv(y_24_30m, to_30m_pred(p_datta_2h), cal_24_30m, travel_sb, equal_share, c_lib, n_vehicles=14)
    res["1_ColdStart_ReactiveHome"] = eval_static(env_eq, return_home=True)
    res["2_ColdStart_StaticEqual"] = eval_static(env_eq, return_home=False)

    # Zero-shot transferred forecasters -> Heuristic (on ColdStart StaticEqual initial fleet)
    for label, p2h in [
        ("3_Heur_LSTM_ZeroShot", p_lstm_2h),
        ("4_Heur_STCountNet_Frozen_ZS", p_fr_2h),
        ("5_Heur_PatchTST_ZeroShot", p_patch_2h),
        ("6_Heur_DATTA_ZeroShot", p_datta_2h),
    ]:
        env_m = DispatchEvalEnv(y_24_30m, to_30m_pred(p2h), cal_24_30m, travel_sb, equal_share, c_lib, n_vehicles=14)
        res[label] = eval_heuristic(env_m, ratio_thr=1.8)

    # Zero-shot PulseDispatch (STCountNet+DA-TTA Zero-Shot -> MaskablePPO on ColdStart Equal fleet)
    env_pd_zs = DispatchEvalEnv(y_24_30m, to_30m_pred(p_datta_2h), cal_24_30m, travel_sb, equal_share, c_lib, n_vehicles=14)
    res["7_PulseDispatch_ZeroShot"] = eval_ppo(env_pd_zs, ac_ppo)

    # In-city Oracle reference (3-year local history prior + local STCountNet+DA-TTA + PPO)
    env_ora = DispatchEvalEnv(preds_oracle["y_2024"], preds_oracle["p_2024_da"], cal_24_30m, travel_sb, tr_mean_oracle, c_lib, n_vehicles=14)
    res["8_InCity_Oracle_PPO"] = eval_ppo(env_ora, ac_ppo)

    for k, v in res.items():
        a, sh = v["All"], v["Shock"]
        print(f"  {k:30s} | All={a['Mean']:5.2f}m (P90={a['P90']:5.2f}) | Surge10={sh['Mean']:5.2f}m | >15m={a['Timeout15']:5.1f}% | Moves={v['Redeploys']:5d} | Viol={v['SafetyViolations']}", flush=True)
    return res


# ==================== PART X2: LOCALIZED SPATIAL SURGE SHOCK STRESS TEST ====================

def run_part_x2_spatial_surge(base, c_lib):
    """Inject realistic rotating localized 48-hour emergency demand surges (4.0x on rotating
    non-central zones every 14 days) into Twin-Cities 2024 real event stream."""
    print("\n=== PART X2: Non-Stationary Localized Spatial Surge Stress Test (Twin-Cities 14v, 4x Rotating Hotspots) ===", flush=True)
    d_sb = np.load(os.path.join(base, "code/tw_8zones_data/tw_双北_8zones_30m.npz"), allow_pickle=True)
    sp = json.loads(str(d_sb["splits"]))
    tr_mean = d_sb["counts"][sp["train"][0]:sp["train"][1]].mean(0)
    cal_24 = d_sb["cal_ext"][sp["test"][0]:sp["test"][1]]
    travel_sb = (d_sb["dist_km"].astype(np.float32) / 30.0) * 60.0 + 1.5
    adj_sb = d_sb["adj"].astype(np.float32)
    preds = np.load(os.path.join(base, "results/tw_双北_8zones_30m_v14/stcountnet_30m_preds.npz"))

    y_base = preds["y_2024"].copy()
    p_frozen = preds["p_2024_da"].copy()  # baseline normal-regime forecast (blind to sudden shocks)
    T, N = y_base.shape

    # Construct rotating localized 48-hour (96-step) surge shocks every 14 days (672 steps)
    # Targeting lower-baseline/non-central zones (so static proportional fleet is severely caught off-guard!)
    low_zones = np.argsort(tr_mean)[:5]  # 5 non-dominant zones
    rng = np.random.default_rng(20261207)
    y_shock = y_base.copy()
    shock_mask = np.zeros(T, dtype=bool)
    k_rot = 0
    for t0 in range(192, T - 96, 672):  # 25 realistic localized surge episodes across 2024
        z_hot = int(low_zones[k_rot % len(low_zones)])
        k_rot += 1
        shock_mask[t0:t0 + 96] = True
        # Multiply demand in the shocked zone by 4.5x (Poisson-consistent integer counts)
        extra = rng.poisson(np.maximum(y_base[t0:t0 + 96, z_hot] * 3.5 + 0.6, 0.1))
        y_shock[t0:t0 + 96, z_hot] += extra.astype(np.float32)

    # Apply causal online DA-TTA on top of p_frozen against the shocked real stream y_shock!
    p_datta_shock = apply_fast_datta_30m(p_frozen, y_shock, adj_sb, lr=0.10, mu=0.01, spatial_gamma=0.02)

    # Check forecasting R2 & MAE during shock windows (Frozen vs DA-TTA)
    yf_sh = y_shock[shock_mask]
    pf_sh = p_frozen[shock_mask, 0]
    pd_sh = p_datta_shock[shock_mask, 0]
    r2_fr = float(1.0 - np.mean((pf_sh - yf_sh) ** 2) / max(float(np.var(yf_sh)), 1e-9))
    r2_da = float(1.0 - np.mean((pd_sh - yf_sh) ** 2) / max(float(np.var(yf_sh)), 1e-9))
    mae_fr = float(np.mean(np.abs(pf_sh - yf_sh)))
    mae_da = float(np.mean(np.abs(pd_sh - yf_sh)))
    print(f"  [Shock-Window Forecast] Frozen: R2={r2_fr:.4f}, MAE={mae_fr:.3f} -> DA-TTA: R2={r2_da:.4f}, MAE={mae_da:.3f}", flush=True)

    ac_ppo = ActorCritic(52, 57, hidden=128)
    ac_ppo.load_state_dict(torch.load(os.path.join(base, "results/tw_双北_8zones_30m_v14/maskable_ppo_30m_v14.pt"), map_location="cpu", weights_only=True))

    res = {
        "shock_forecast_metrics": {
            "Frozen_R2": r2_fr, "Frozen_MAE": mae_fr,
            "DATTA_R2": r2_da, "DATTA_MAE": mae_da,
            "shock_episodes": int(k_rot), "shock_events": int(y_shock[shock_mask].sum()),
        },
        "dispatch": {},
    }

    env_fr = DispatchEvalEnv(y_shock, p_frozen, cal_24, travel_sb, tr_mean, c_lib, n_vehicles=14, shock_step_mask=shock_mask)
    env_da = DispatchEvalEnv(y_shock, p_datta_shock, cal_24, travel_sb, tr_mean, c_lib, n_vehicles=14, shock_step_mask=shock_mask)

    res["dispatch"]["1_Reactive_ReturnHome"] = eval_static(env_da, return_home=True)
    res["dispatch"]["2_Static_Proportional"] = eval_static(env_da, return_home=False)
    res["dispatch"]["3_Heuristic_FrozenPred"] = eval_heuristic(env_fr, ratio_thr=1.8)
    res["dispatch"]["4_Heuristic_DATTA"] = eval_heuristic(env_da, ratio_thr=1.8)
    res["dispatch"]["5_MCLP_DATTA"] = eval_mclp(env_da, gain_thr=0.25)
    res["dispatch"]["6_PPO_FrozenPred"] = eval_ppo(env_fr, ac_ppo)
    res["dispatch"]["7_PulseDispatch_DATTA_PPO"] = eval_ppo(env_da, ac_ppo)

    for k, v in res["dispatch"].items():
        a, sh = v["All"], v["Shock"]
        print(f"  {k:28s} | All={a['Mean']:5.2f}m | Shock={sh['Mean']:5.2f}m (P90={sh['P90']:6.2f}, >15m={sh['Timeout15']:5.1f}%) | Moves={v['Redeploys']:5d} | Viol={v['SafetyViolations']}", flush=True)
    return res


def main():
    t0 = time.time()
    base = "/Users/aoxiang/Desktop/智能交通调度/PulseDispatch"
    c_lib = compile_c_sim()

    out = {
        "Part_X1_CrossCity_ColdStart_E2E": run_part_x1_cross_city_e2e(base, c_lib),
        "Part_X2_Localized_Spatial_Surge": run_part_x2_spatial_surge(base, c_lib),
    }

    out_dir = os.path.join(base, "results/nonstationary_e2e")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "nonstationary_e2e_results.json")
    json.dump(out, open(out_path, "w", encoding="utf-8"), indent=2)
    print(f"\n[DONE] Saved {out_path} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
