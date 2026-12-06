#!/usr/bin/env python3
"""
Path B: Multi-Vehicle Sequential Coordinated Redeployment (K=3 moves per 30-min step)
with Realistic In-Transit Unavailability (1.0x travel_min) & Hard Safety Mask (idle[src] >= 2).

Evaluates on Twin-Cities (8 zones, 2024 full-year blind test) under TWO realistic fleet regimes:
  1. High-Pressure Scarce Fleet (12 vehicles, K=3)
  2. Standard Operational Fleet (14 vehicles, K=3)

Compares:
  - Reactive_ReturnHome
  - Static_Proportional
  - MultiStep_Heuristic (K=3, greedy imbalance ratio)
  - MultiStep_MCLP (K=3, rolling-horizon 10-min max coverage)
  - MultiVeh_PPO_NoMask (ablation without hard safety mask)
  - MultiVeh_MaskablePPO (ours: sequential sub-step autoregressive RL with lookahead slope
    features pred[t, 0..3], hard safety mask, light BC warm-start + 40-ep PPO optimization)

All strategies share identical DA-TTA forecasts, identical arrival streams, and identical C-kernel simulator.
"""
import ctypes, json, math, os, random, subprocess, tempfile, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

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
        cost += resp + (resp > 10.0 ? 2.5 : 0.0) + (resp > 15.0 ? 3.5 : 0.0);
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
    tmp = tempfile.mkdtemp(prefix="multiveh_sim_")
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


class MultiVehDispatchEnv:
    """Each 30-min decision period allows up to K sequential vehicle redeployments.
    Sub-steps k = 0..K-1 execute immediately at t_min (updating idle counts & mask);
    if action == 0 (stop early) or k == K-1, the 30-min event arrivals are simulated via C kernel."""
    def __init__(self, y_stream, pred_stream, cal_slice, travel_min, tr_mean, c_lib,
                 n_vehicles=12, max_k=3, min_src_idle=2.0, service_min=34.0,
                 transit_factor=1.0, move_pen=0.03, seed=2026):
        self.y, self.pred, self.cal = y_stream, pred_stream, cal_slice
        self.travel_min = np.ascontiguousarray(travel_min, dtype=np.float32)
        self.tr_share = (tr_mean / tr_mean.sum()).astype(np.float32)
        self.N, self.M, self.K = int(y_stream.shape[1]), int(n_vehicles), int(max_k)
        self.min_src_idle, self.service_min = float(min_src_idle), float(service_min)
        self.transit_factor, self.move_pen = float(transit_factor), float(move_pen)
        self.c_lib = c_lib
        self.T = len(y_stream)
        # 8 features per node (idle, total, tmin, p0, p1, p2, p3, tr_share) + 5 global
        self.obs_dim = self.N * 8 + 5
        self.actions = [None] + [(s, d) for s in range(self.N) for d in range(self.N) if s != d]
        self.n_actions = len(self.actions)
        self.action_src = np.array([-1] + [s for s, _ in self.actions[1:]], dtype=np.int32)
        self.pair_to_act = {pair: idx for idx, pair in enumerate(self.actions) if pair is not None}

        step_tot = self.y.sum(axis=1)
        self.step_is_peak = step_tot >= float(np.percentile(step_tot, 65))
        self.step_is_surge = step_tot >= float(np.percentile(step_tot, 90))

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
        self.t = 0
        self.sub_k = 0
        self.redeploys = 0
        self.safety_violations = 0
        self.total_empty_min = 0.0
        return self._get_obs(), self._get_mask()

    def _get_idle_counts(self):
        return np.bincount(self.veh_zone[self.veh_free <= self.t * 30.0], minlength=self.N).astype(np.float32)

    def _get_mask(self):
        idle = self._get_idle_counts()
        mask = np.zeros(self.n_actions, dtype=bool); mask[0] = True
        mask[1:] = (idle >= self.min_src_idle)[self.action_src[1:]]
        return mask

    def _get_obs(self):
        t_min = self.t * 30.0
        idle = self._get_idle_counts()
        total_at = np.bincount(self.veh_zone, minlength=self.N).astype(np.float32)
        wait = np.maximum(0.0, self.veh_free - t_min)
        tmin_z = np.min(wait[:, None] + self.travel_min[self.veh_zone, :], axis=0).astype(np.float32)
        p = self.pred[self.t]  # (4, N): full 30m, 60m, 90m, 120m forecast trajectory
        node_feats = np.stack([
            idle / 3.0, total_at / 3.0, tmin_z / 30.0,
            p[0] / 2.0, p[1] / 2.0, p[2] / 2.0, p[3] / 2.0,
            self.tr_share,
        ], axis=1).ravel()
        ang_d = 2.0 * math.pi * self.cal[self.t, 0] / 48.0
        ang_w = 2.0 * math.pi * self.cal[self.t, 1] / 7.0
        glob = np.array([
            idle.sum() / self.M,
            float(self.sub_k) / float(self.K),
            math.sin(ang_d), math.cos(ang_d), math.sin(ang_w),
        ], dtype=np.float32)
        return np.concatenate([node_feats, glob]).astype(np.float32)

    def step(self, action_idx, return_home=False):
        t_min = self.t * 30.0
        moved = False
        move_dist_min = 0.0
        if action_idx > 0:
            src, dst = self.actions[action_idx]
            cands = np.nonzero((self.veh_zone == src) & (self.veh_free <= t_min))[0]
            if len(cands) > 0:
                if len(cands) < 2:
                    self.safety_violations += 1
                k = int(cands[0])
                move_dist_min = float(self.travel_min[src, dst]) * self.transit_factor
                self.veh_zone[k] = dst
                self.veh_free[k] = t_min + move_dist_min
                self.redeploys += 1
                self.total_empty_min += move_dist_min
                moved = True

        # Check if we finish the 30-min decision window (early stop on act=0, or reached K moves)
        end_window = (action_idx == 0) or (self.sub_k + 1 >= self.K) or (not moved)
        reward = -(self.move_pen + 0.002 * move_dist_min) if moved else 0.0

        if not end_window:
            self.sub_k += 1
            return self._get_obs(), self._get_mask(), reward, False

        # Simulate all real arrivals in [t*30, (t+1)*30)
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
        reward -= float(c_cost.value)
        self.t += 1
        self.sub_k = 0
        done = (self.t >= self.T)
        if not done:
            return self._get_obs(), self._get_mask(), reward, done
        return np.zeros(self.obs_dim, dtype=np.float32), np.zeros(self.n_actions, dtype=bool), reward, done

    def summary(self):
        rt = self.resp_buf[:int(self.step_offsets[self.T])]
        rt_pk = rt[self.ev_is_peak]
        rt_sg = rt[self.ev_is_surge]
        def st(a):
            return dict(Mean=float(a.mean()), P90=float(np.percentile(a, 90)),
                        Timeout10=float((a > 10.0).mean() * 100.0),
                        Timeout15=float((a > 15.0).mean() * 100.0))
        return dict(
            All=st(rt), Peak35=st(rt_pk), Surge10=st(rt_sg),
            Redeploys=int(self.redeploys),
            EmptyHours=round(self.total_empty_min / 60.0, 1),
            SafetyViolations=int(self.safety_violations),
        )


# ==================== BASELINE POLICIES (MULTI-STEP K=3) ====================

def heuristic_act(env, ratio_thr=1.5):
    idle = env._get_idle_counts()
    if (idle > 0).sum() < 2: return 0
    demand = env.pred[env.t].mean(0)
    score = demand / (idle + 0.25)
    dst = int(np.argmax(score))
    src_cands = np.nonzero((idle >= env.min_src_idle) & (np.arange(env.N) != dst))[0]
    if len(src_cands) == 0: return 0
    src = int(src_cands[int(np.argmin(demand[src_cands] / idle[src_cands]))])
    if score[dst] > (demand[src] / max(0.5, idle[src] - 0.75)) * ratio_thr:
        return env.pair_to_act[(src, dst)]
    return 0


def mclp_act(env, gain_thr=0.20):
    cov_mat = (env.travel_min <= 10.0).astype(np.float32)
    idle = env._get_idle_counts()
    src_cands = np.nonzero(idle >= env.min_src_idle)[0]
    if len(src_cands) == 0: return 0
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
                return env.pair_to_act[(src, dst)]
    return 0


def eval_policy(env, mode="static"):
    obs, mask = env.reset(); done = False
    while not done:
        if mode == "static" or mode == "reactive_home":
            act = 0
        elif mode == "heuristic":
            act = heuristic_act(env, ratio_thr=1.5)
        elif mode == "mclp":
            act = mclp_act(env, gain_thr=0.20)
        else:
            raise ValueError(mode)
        obs, mask, _, done = env.step(act, return_home=(mode == "reactive_home"))
    return env.summary()


# ==================== MULTI-VEHICLE MASKABLE PPO ====================

class MultiVehAC(nn.Module):
    def __init__(self, obs_dim, n_actions, hidden=192):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.LayerNorm(hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.Tanh(),
        )
        self.pi = nn.Linear(hidden, n_actions)
        self.v = nn.Linear(hidden, 1)
    def forward(self, obs, mask):
        h = self.net(obs)
        return self.pi(h).masked_fill(~mask, -1e9), self.v(h).squeeze(-1)


def train_multiveh_ppo(env_tr, env_te, use_bc=True, n_episodes=36, lr=3e-4):
    set_seed(20261130)
    ac = MultiVehAC(env_tr.obs_dim, env_tr.n_actions, hidden=192)
    gamma, lam_gae, clip_eps = 0.985, 0.95, 0.20

    if use_bc:
        # Light 5-epoch BC warm-start so PPO breaks out of heuristic local optimum!
        obs, mask = env_tr.reset()
        obss, masks, acts, rews = [], [], [], []
        done = False
        while not done:
            act = heuristic_act(env_tr, ratio_thr=1.8)
            obss.append(obs); masks.append(mask); acts.append(act)
            obs, mask, r, done = env_tr.step(act)
            rews.append(r)
        rets = np.zeros(len(rews), dtype=np.float32); g = 0.0
        for k in reversed(range(len(rews))): g = rews[k] + gamma * g; rets[k] = g
        bc_opt = torch.optim.Adam(ac.parameters(), lr=1e-3)
        dl = DataLoader(TensorDataset(torch.from_numpy(np.array(obss)), torch.from_numpy(np.array(masks)),
                                      torch.from_numpy(np.array(acts)).long(), torch.from_numpy(rets)),
                        batch_size=512, shuffle=True)
        for _ in range(5):
            for bo, bm, ba, br in dl:
                logits, val = ac(bo, bm)
                loss = F.cross_entropy(logits, ba) + 0.1 * F.mse_loss(val, br)
                bc_opt.zero_grad(); loss.backward(); bc_opt.step()

    opt = torch.optim.Adam(ac.parameters(), lr=lr)
    best_val_resp, best_st = 1e18, None
    t0 = time.time()

    for ep in range(1, n_episodes + 1):
        ent_coef = 0.012 * (1.0 - ep / n_episodes) + 0.002
        obs, mask = env_tr.reset()
        b_obs, b_mk, b_act, b_lp, b_rew, b_val = [], [], [], [], [], []
        done = False
        while not done:
            with torch.no_grad():
                logits, val = ac(torch.from_numpy(obs).unsqueeze(0), torch.from_numpy(mask).unsqueeze(0))
                dist = torch.distributions.Categorical(logits=logits)
                act = dist.sample(); lp = dist.log_prob(act)
            n_obs, n_mask, rew, done = env_tr.step(int(act.item()))
            b_obs.append(obs); b_mk.append(mask); b_act.append(int(act.item()))
            b_lp.append(float(lp.item())); b_rew.append(rew); b_val.append(float(val.item()))
            obs, mask = n_obs, n_mask
            if len(b_obs) >= 3000 or done:
                T_b = len(b_rew); adv = np.zeros(T_b, dtype=np.float32); last_gae = 0.0
                next_val = 0.0 if done else float(ac(torch.from_numpy(obs).unsqueeze(0), torch.from_numpy(mask).unsqueeze(0))[1].item())
                for k in reversed(range(T_b)):
                    nv = next_val if k == T_b - 1 else b_val[k + 1]
                    last_gae = (b_rew[k] + gamma * nv - b_val[k]) + gamma * lam_gae * last_gae
                    adv[k] = last_gae
                ret = adv + np.array(b_val, dtype=np.float32)
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                to, tm = torch.from_numpy(np.array(b_obs)), torch.from_numpy(np.array(b_mk))
                ta, tlp = torch.from_numpy(np.array(b_act)).long(), torch.from_numpy(np.array(b_lp)).float()
                tadv, tret = torch.from_numpy(adv).float(), torch.from_numpy(ret).float()
                for _ in range(4):
                    idx = torch.randperm(T_b)
                    for i0 in range(0, T_b, 512):
                        sl = idx[i0:i0 + 512]
                        logits, vals = ac(to[sl], tm[sl])
                        dist = torch.distributions.Categorical(logits=logits)
                        ratio = torch.exp(dist.log_prob(ta[sl]) - tlp[sl])
                        loss = (-torch.min(ratio * tadv[sl], torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * tadv[sl]).mean()
                                + 0.5 * F.mse_loss(vals, tret[sl]) - ent_coef * dist.entropy().mean())
                        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(ac.parameters(), 0.5); opt.step()
                b_obs.clear(); b_mk.clear(); b_act.clear(); b_lp.clear(); b_rew.clear(); b_val.clear()

        # Deterministic validation check on 2023 every 4 episodes
        if ep % 4 == 0 or ep == n_episodes:
            ac.eval(); o, m = env_tr.reset(); d = False
            while not d:
                with torch.no_grad():
                    lg, _ = ac(torch.from_numpy(o).unsqueeze(0), torch.from_numpy(m).unsqueeze(0))
                    a = int(torch.argmax(lg, dim=-1).item())
                o, m, _, d = env_tr.step(a)
            sm = env_tr.summary()
            if sm["All"]["Mean"] < best_val_resp:
                best_val_resp = sm["All"]["Mean"]
                best_st = {k: v.clone() for k, v in ac.state_dict().items()}
            print(f"    [ep {ep:2d}/{n_episodes}] 2023-Det Mean={sm['All']['Mean']:.2f}m | Surge={sm['Surge10']['Mean']:.2f}m | Moves={sm['Redeploys']} ({time.time()-t0:.1f}s)", flush=True)
            ac.train()

    if best_st is not None:
        ac.load_state_dict(best_st)
    ac.eval(); obs, mask = env_te.reset(); done = False
    while not done:
        with torch.no_grad():
            logits, _ = ac(torch.from_numpy(obs).unsqueeze(0), torch.from_numpy(mask).unsqueeze(0))
            act = int(torch.argmax(logits, dim=-1).item())
        obs, mask, _, done = env_te.step(act)
    return env_te.summary(), ac


def run_fleet(base, c_lib, n_veh, max_k=3):
    d_sb = np.load(os.path.join(base, "code/tw_8zones_data/tw_双北_8zones_30m.npz"), allow_pickle=True)
    sp = json.loads(str(d_sb["splits"]))
    tr_mean = d_sb["counts"][sp["train"][0]:sp["train"][1]].mean(0)
    cal_23 = d_sb["cal_ext"][sp["val_ppo"][0]:sp["val_ppo"][1]]
    cal_24 = d_sb["cal_ext"][sp["test"][0]:sp["test"][1]]
    travel_min = (d_sb["dist_km"].astype(np.float32) / 30.0) * 60.0 + 1.5
    preds = np.load(os.path.join(base, "results/tw_双北_8zones_30m_v14/stcountnet_30m_preds.npz"))

    env_tr_m2 = MultiVehDispatchEnv(preds["y_2023"], preds["p_2023_da"], cal_23, travel_min, tr_mean, c_lib, n_vehicles=n_veh, max_k=max_k, min_src_idle=2.0)
    env_te_m2 = MultiVehDispatchEnv(preds["y_2024"], preds["p_2024_da"], cal_24, travel_min, tr_mean, c_lib, n_vehicles=n_veh, max_k=max_k, min_src_idle=2.0)
    env_tr_m1 = MultiVehDispatchEnv(preds["y_2023"], preds["p_2023_da"], cal_23, travel_min, tr_mean, c_lib, n_vehicles=n_veh, max_k=max_k, min_src_idle=1.0)
    env_te_m1 = MultiVehDispatchEnv(preds["y_2024"], preds["p_2024_da"], cal_24, travel_min, tr_mean, c_lib, n_vehicles=n_veh, max_k=max_k, min_src_idle=1.0)

    print(f"\n=== Multi-Vehicle Coordinated Dispatch: Twin-Cities {n_veh}v (K={max_k} moves/step, 1.0x transit) ===", flush=True)
    res = {}
    res["1_Reactive_ReturnHome"] = eval_policy(env_te_m2, "reactive_home")
    res["2_Static_Proportional"] = eval_policy(env_te_m2, "static")
    res["3_MultiStep_Heuristic"] = eval_policy(env_te_m2, "heuristic")
    res["4_MultiStep_MCLP"] = eval_policy(env_te_m2, "mclp")
    print("  Training MultiVeh_PPO_NoMask (ablation)...", flush=True)
    res["5_MultiVeh_PPO_NoMask"], _ = train_multiveh_ppo(env_tr_m1, env_te_m1, use_bc=False, n_episodes=24)
    print("  Training MultiVeh_MaskablePPO (ours)...", flush=True)
    res["6_MultiVeh_MaskablePPO"], ac = train_multiveh_ppo(env_tr_m2, env_te_m2, use_bc=True, n_episodes=36)

    for k, v in res.items():
        a, pk, sg = v["All"], v["Peak35"], v["Surge10"]
        print(f"  {k:26s} | All={a['Mean']:6.2f}m (P90={a['P90']:6.2f}) | Peak={pk['Mean']:6.2f}m | Surge={sg['Mean']:6.2f}m | Moves={v['Redeploys']:5d} | EmptyH={v['EmptyHours']:6.1f}h | Viol={v['SafetyViolations']}", flush=True)
    return res, ac


def main():
    t0 = time.time()
    base = "/Users/aoxiang/Desktop/智能交通调度/PulseDispatch"
    c_lib = compile_c_sim()
    out = {}
    out_dir = os.path.join(base, "results/multiveh_dispatch")
    os.makedirs(out_dir, exist_ok=True)

    for nv in [12, 14]:
        res, ac = run_fleet(base, c_lib, n_veh=nv, max_k=3)
        out[f"TwinCities_{nv}v_K3"] = res
        torch.save(ac.state_dict(), os.path.join(out_dir, f"multiveh_mppo_tw_{nv}v_k3.pt"))

    out_path = os.path.join(out_dir, "multiveh_dispatch_results.json")
    json.dump(out, open(out_path, "w", encoding="utf-8"), indent=2)
    print(f"\n[DONE] Saved {out_path} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
