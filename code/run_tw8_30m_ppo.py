#!/usr/bin/env python3
"""
Taipei 8 Dispatch Zones | 30-Minute Decision Interval | 6 or 8 Vehicles
CPU-efficient training (stride=4, d_model=32, L=48) + full 30-min causal DA-TTA + MaskablePPO (30 ep)
Compare all 6 strategies on 2024 blind test:
  1. Reactive_ReturnHome
  2. Static_Equal
  3. Static_Proportional
  4. Heuristic_WeekdaySlot_30m
  5. Heuristic_DATTA_30m
  6. MaskablePPO_DATTA_30m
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


class WindowDS(Dataset):
    def __init__(self, counts, cal_ext, starts, L=48, H=4):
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
    def __init__(self, n_nodes, adj, mu_node, L=48, H=4, spd=48, d_model=32, dropout=0.1):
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
        for blk in self.blocks:
            h = blk(h, self.adj)
        h_cat = torch.cat([h[:, -1], h[:, -self.spd:].mean(1), h.mean(1)], dim=-1)
        sc_f = cal_to_sincos(cf, self.spd)
        logits = self.head(torch.cat([h_cat.unsqueeze(1).expand(B, self.H, N, -1), sc_f.unsqueeze(2).expand(B, self.H, N, 4)], dim=-1)).squeeze(-1)
        return F.softplus(logits + self.node_bias.view(1, 1, N)) + EPS


def train_and_adapt_30m(data, out_dir, cache_path=None):
    cache = cache_path or os.path.join(out_dir, "stcountnet_30m_preds.npz")
    if os.path.exists(cache):
        print(f"[Cache] Loading predictions from {cache}", flush=True)
        d = np.load(cache)
        return {k: d[k] for k in d.files}

    set_seed(20261130)
    sp = json.loads(str(data["splits"]))
    L, H, spd = 48, 4, 48
    counts = torch.from_numpy(data["counts"]).float()
    counts_pad = torch.cat([counts, counts[-H:]], dim=0)
    cal = torch.from_numpy(data["cal_ext"]).long()

    tr_starts = np.arange(max(sp["train"][0], L), sp["train"][1] - H + 1, 4)
    vm_starts = np.arange(max(sp["val_model"][0], L), sp["val_model"][1] - H + 1, 4)
    dl_tr = DataLoader(WindowDS(counts_pad, cal, tr_starts, L, H), batch_size=512, shuffle=True, drop_last=False)
    dl_vm = DataLoader(WindowDS(counts_pad, cal, vm_starts, L, H), batch_size=512, shuffle=False)
    dl_vp = DataLoader(WindowDS(counts_pad, cal, np.arange(sp["val_ppo"][0], sp["val_ppo"][1]), L, H), batch_size=1024, shuffle=False)
    dl_te = DataLoader(WindowDS(counts_pad, cal, np.arange(sp["test"][0], sp["test"][1]), L, H), batch_size=1024, shuffle=False)

    mu_node = data["counts"][sp["train"][0]:sp["train"][1]].mean(0)
    model = STCountNet(8, data["adj"], mu_node, L, H, spd, d_model=32)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=1e-4)
    epochs = 6
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_nll, best_st = 1e18, None
    t0 = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        for x, ch, cf, y, _ in dl_tr:
            opt.zero_grad(set_to_none=True)
            lam = model(x, ch, cf)
            loss = (lam - y * torch.log(lam + EPS)).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()
        model.eval()
        vn, vc = 0.0, 0
        with torch.no_grad():
            for x, ch, cf, y, _ in dl_vm:
                lam = model(x, ch, cf)
                vn += float((lam - y * torch.log(lam + EPS)).mean()) * x.size(0)
                vc += x.size(0)
        vn /= vc
        print(f"  [STCountNet ep {ep}/{epochs}] val_nll={vn:.4f} ({time.time()-t0:.1f}s)", flush=True)
        if vn < best_nll:
            best_nll = vn
            best_st = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_st)
    model.eval()
    def infer(dl):
        ps = []
        with torch.no_grad():
            for x, ch, cf, _, _ in dl:
                ps.append(model(x, ch, cf).numpy())
        return np.concatenate(ps)

    p_2023_raw = infer(dl_vp)
    p_2024_raw = infer(dl_te)
    y_2023 = data["counts"][sp["val_ppo"][0]:sp["val_ppo"][1]]
    y_2024 = data["counts"][sp["test"][0]:sp["test"][1]]

    def apply_datta(p_raw, y_true, a_init=None):
        T, _, N = p_raw.shape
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

    print(f"[30m STCountNet+DA-TTA] Done in {time.time()-t0:.1f}s | 2024 Frozen Bias={p_2024_raw[:,0].sum()/y_2024.sum():.3f} -> DA-TTA Bias={p_2024_da[:,0].sum()/y_2024.sum():.3f}", flush=True)
    np.savez_compressed(cache, p_2023_da=p_2023_da, p_2024_da=p_2024_da, p_2024_wh=p_2024_wh, y_2023=y_2023, y_2024=y_2024)
    return dict(p_2023_da=p_2023_da, p_2024_da=p_2024_da, p_2024_wh=p_2024_wh, y_2023=y_2023, y_2024=y_2024)


class Dispatch30mEnv:
    def __init__(self, y_stream, pred_stream, cal_slice, dist_km, tr_mean, n_vehicles=6, seed=2026):
        self.y, self.pred, self.cal, self.dist_km = y_stream, pred_stream, cal_slice, dist_km
        self.tr_share = (tr_mean / tr_mean.sum()).astype(np.float32)
        self.N, self.M = 8, n_vehicles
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
            if idle[self.actions[a_idx][0]] >= 2.0:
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
    rets = np.zeros(len(rews), dtype=np.float32); g = 0.0
    for k in reversed(range(len(rews))):
        g = rews[k] + gamma * g; rets[k] = g
    sm = env.summary()
    print(f"  [BC Demo 2023] Mean={sm['MeanRespMin']:.2f}m >10m={sm['Timeout10Pct']:.1f}% Moves={sm['Redeploys']}", flush=True)
    return np.array(obss), np.array(masks), np.array(acts), rets


def train_maskable_ppo(env, n_episodes=20, batch_steps=2190, ppo_epochs=4, lr=1.5e-4):
    set_seed(20261130)
    ac = ActorCritic(52, env.n_actions, 128)
    gamma, lam_gae, clip_eps = 0.98, 0.95, 0.15
    d_obs, d_mk, d_act, d_ret = collect_heuristic_demos(env, gamma=gamma)
    bc_opt = torch.optim.Adam(ac.parameters(), lr=1e-3)
    dl_bc = DataLoader(torch.utils.data.TensorDataset(torch.from_numpy(d_obs), torch.from_numpy(d_mk), torch.from_numpy(d_act).long(), torch.from_numpy(d_ret)), batch_size=512, shuffle=True)
    for _ in range(20):
        for bo, bm, ba, br in dl_bc:
            logits, val = ac(bo, bm)
            loss = F.cross_entropy(logits, ba) + 0.25 * F.mse_loss(val, br)
            bc_opt.zero_grad(); loss.backward(); bc_opt.step()

    opt = torch.optim.Adam(ac.parameters(), lr=lr)
    t0 = time.time(); best_resp = 1e18; best_st = None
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
            if len(buf_obs) >= batch_steps or done:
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
                for _ in range(ppo_epochs):
                    logits, vals = ac(b_obs, b_mk)
                    dist = torch.distributions.Categorical(logits=logits)
                    ratio = torch.exp(dist.log_prob(b_act) - b_oldlp)
                    loss = -torch.min(ratio * b_adv, torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * b_adv).mean() + 0.5 * F.mse_loss(vals, b_ret) - 0.002 * dist.entropy().mean()
                    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(ac.parameters(), 0.5); opt.step()
                buf_obs.clear(); buf_mask.clear(); buf_act.clear(); buf_logp.clear(); buf_rew.clear(); buf_val.clear()
        sm = env.summary()
        if sm['MeanRespMin'] < best_resp:
            best_resp = sm['MeanRespMin']; best_st = {k: v.clone() for k, v in ac.state_dict().items()}
        if ep % 5 == 0 or ep == 1:
            print(f"  [PPO ep {ep:2d}/{n_episodes}] 2023 Val Mean={sm['MeanRespMin']:.2f}m P90={sm['P90RespMin']:.2f}m >10m={sm['Timeout10Pct']:.1f}% Moves={sm['Redeploys']} ({time.time()-t0:.1f}s)", flush=True)
    if best_st is not None:
        ac.load_state_dict(best_st)
    return ac


def eval_heuristic_30m(env, mode="datta"):
    obs, mask = env.reset(); done = False
    while not done:
        act = 0
        if mode in ("weekday", "datta"):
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


def eval_ppo_30m(env, ac):
    ac.eval(); obs, mask = env.reset(); done = False
    while not done:
        with torch.no_grad():
            logits, _ = ac(torch.from_numpy(obs).unsqueeze(0), torch.from_numpy(mask).unsqueeze(0))
            act = int(torch.argmax(logits, dim=-1).item())
        obs, mask, _, done = env.step(act, return_home=False)
    return env.summary()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--preds-cache", default=None)
    ap.add_argument("--vehicles", type=int, default=6)
    ap.add_argument("--episodes", type=int, default=20)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    _d = np.load(args.npz, allow_pickle=True)
    data = {k: _d[k] for k in _d.files}
    preds = train_and_adapt_30m(data, args.out_dir, cache_path=args.preds_cache)

    sp = json.loads(str(data["splits"]))
    tr_mean = data["counts"][sp["train"][0]:sp["train"][1]].mean(0)
    cal_2023 = data["cal_ext"][sp["val_ppo"][0]:sp["val_ppo"][1]]
    cal_2024 = data["cal_ext"][sp["test"][0]:sp["test"][1]]

    print(f"\n=== Training MaskablePPO (Vehicles={args.vehicles}, Episodes={args.episodes}) ===", flush=True)
    env_train = Dispatch30mEnv(preds["y_2023"], preds["p_2023_da"], cal_2023, data["dist_km"], tr_mean, n_vehicles=args.vehicles)
    ac = train_maskable_ppo(env_train, n_episodes=args.episodes)

    p_wh_4 = np.repeat(preds["p_2024_wh"][:, None, :], 4, axis=1)
    env_test_da = Dispatch30mEnv(preds["y_2024"], preds["p_2024_da"], cal_2024, data["dist_km"], tr_mean, n_vehicles=args.vehicles)
    env_test_wh = Dispatch30mEnv(preds["y_2024"], p_wh_4, cal_2024, data["dist_km"], tr_mean, n_vehicles=args.vehicles)
    env_eq = Dispatch30mEnv(preds["y_2024"], preds["p_2024_da"], cal_2024, data["dist_km"], np.ones(8, np.float32), n_vehicles=args.vehicles)

    results = {
        "1_Reactive_ReturnHome": eval_heuristic_30m(env_test_da, mode="reactive_home"),
        "2_Static_Equal": eval_heuristic_30m(env_eq, mode="static"),
        "3_Static_Proportional": eval_heuristic_30m(env_test_da, mode="static"),
        "4_Heuristic_WeekdaySlot_30m": eval_heuristic_30m(env_test_wh, mode="weekday"),
        "5_Heuristic_DATTA_30m": eval_heuristic_30m(env_test_da, mode="datta"),
        "6_MaskablePPO_DATTA_30m": eval_ppo_30m(env_test_da, ac),
    }

    print(f"\n=== 2024 BLIND TEST: TAIPEI 30-MIN DISPATCH ({args.vehicles} VEHICLES, 8 ZONES) ===", flush=True)
    for k, v in results.items():
        print(f"  {k:28s} | Mean={v['MeanRespMin']:.2f}m | Med={v['MedianRespMin']:.2f}m | P90={v['P90RespMin']:.2f}m | >10m={v['Timeout10Pct']:.1f}% | >15m={v['Timeout15Pct']:.1f}% | Moves={v['Redeploys']}")

    json.dump(results, open(os.path.join(args.out_dir, "ppo_30m_results.json"), "w"), indent=2)
    torch.save(ac.state_dict(), os.path.join(args.out_dir, f"maskable_ppo_30m_v{args.vehicles}.pt"))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8), dpi=150)
    names = ["Reactive\nHome", "Static\nEqual", "Static\nProp", "Heuristic\nWeekday", "Heuristic\nDA-TTA", "MaskablePPO\n+ DA-TTA"]
    keys = list(results.keys())
    means = [results[k]["MeanRespMin"] for k in keys]
    t10 = [results[k]["Timeout10Pct"] for k in keys]
    cols = ["#ef4444", "#9ca3af", "#6b7280", "#60a5fa", "#3b82f6", "#16a34a"]

    b1 = ax1.bar(names, means, color=cols, width=0.55)
    for b, m in zip(b1, means):
        ax1.text(b.get_x() + b.get_width()/2, m + 0.15, f"{m:.2f}m", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax1.set_ylim(0, max(means) * 1.18)
    ax1.set_title(f"Taipei 8-Zone Mean Response Time ({args.vehicles} Vehicles, 30m)", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Minutes (Lower is Better)")
    ax1.grid(axis="y", alpha=0.25)

    b2 = ax2.bar(names, t10, color=cols, width=0.55)
    for b, v in zip(b2, t10):
        ax2.text(b.get_x() + b.get_width()/2, v + 0.4, f"{v:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax2.set_ylim(0, max(t10) * 1.18)
    ax2.set_title(f"Timeout Rate > 10 min ({args.vehicles} Vehicles, 2024)", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Percentage % (Lower is Better)")
    ax2.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "ppo_30m_comparison.png"), dpi=150)
    print(f"Saved ppo_30m_results.json and ppo_30m_comparison.png to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
