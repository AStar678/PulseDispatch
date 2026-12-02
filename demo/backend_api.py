#!/usr/bin/env python3
"""
FastAPI Real-Time Inference Backend for Urban Emergency Dispatch System
- Loads real PyTorch .pt weights (STCountNet + MaskablePPO) on CPU
- Runs real-time STCountNet forward pass + causal DA-TTA online update + MaskablePPO action selection
- Serves both REST API (/api/*) and the interactive Leaflet frontend (/)

Install & Run:
  cd /Users/aoxiang/Desktop/智能交通调度/系统归档_SF8大区_20261201
  code/.venv/bin/pip install fastapi uvicorn
  code/.venv/bin/uvicorn backend_api:app --app-dir demo --host 127.0.0.1 --port 8000
"""
import datetime
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional

import numpy as np
import torch

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEMO_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE, "code"))

import run_sf8_30m_ppo as sf_mod
import run_tw8_30m_ppo as tw_mod

EPS = 1e-6


def _load_state_dict(pt_path: str):
    ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict):
        return ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt))
    return ckpt


def _compute_sf_zones():
    u = np.load(os.path.join(BASE, "data", "sf_ems_unified.npz"), allow_pickle=True)
    cnt_1h, cen_39 = u["counts"], u["centroids"]
    nodes_39 = [str(x) for x in u["nodes"]]
    G = 8
    tr_vol = cnt_1h[:17520].mean(0)
    centers = [cen_39[np.argmax(tr_vol)]]
    for _ in range(G - 1):
        dist = np.min([((cen_39 - c) ** 2).sum(1) for c in centers], axis=0)
        centers.append(cen_39[np.argmax(dist)])
    centers = np.array(centers)
    assign = np.argmin(((cen_39[:, None, :] - centers[None, :, :]) ** 2).sum(2), axis=1)
    zones = []
    for z in range(G):
        members = np.where(assign == z)[0]
        w = np.maximum(tr_vol[members], 1e-6)
        zc = (cen_39[members] * w[:, None]).sum(0) / w.sum()
        top_nb = members[np.argmax(tr_vol[members])]
        zones.append({
            "name": f"Zone{z}_{nodes_39[top_nb].split('/')[0]}",
            "lat": round(float(zc[0]), 5),
            "lon": round(float(zc[1]), 5),
        })
    return zones


def _compute_taipei_zones(tp_data):
    tp_u = np.load(os.path.join(BASE, "code", "tw_8zones_data", "tw_台北_unified_1h.npz"), allow_pickle=True)
    tp_sum = json.load(open(os.path.join(BASE, "code", "tw_8zones_data", "tw_台北_summary.json"), encoding="utf-8"))
    tp_nodes = [str(x) for x in tp_u["nodes"]]
    tp_d2z = tp_sum["district_to_zone"]
    zones = []
    for z in range(8):
        idxs = [idx for idx, n in enumerate(tp_nodes) if tp_d2z.get(n) == z]
        zc = tp_u["centroids"][idxs].mean(0)
        zones.append({
            "name": str(tp_data["zone_names"][z]),
            "lat": round(float(zc[0]), 5),
            "lon": round(float(zc[1]), 5),
        })
    return zones


class CityBundle:
    """Holds one city's dataset, STCountNet (if .pt available), MaskablePPO .pt, and metadata."""

    def __init__(self, city_id: str, name: str, subtitle: str, default_vehicles: int,
                 npz_path: str, ppo_pt_path: str, bench_json_path: str, zones: List[dict],
                 st_pt_path: Optional[str] = None, preds_npz_path: Optional[str] = None,
                 env_cls=tw_mod.Dispatch30mEnv, ac_cls=tw_mod.ActorCritic):
        self.city_id = city_id
        self.name = name
        self.subtitle = subtitle
        self.default_vehicles = default_vehicles
        self.zones = zones
        self.env_cls = env_cls

        d = np.load(npz_path, allow_pickle=True)
        self.counts = d["counts"].astype(np.float32)
        self.cal_ext = d["cal_ext"].astype(np.int64)
        self.dist_km = d["dist_km"].astype(np.float32)
        self.adj = d["adj"].astype(np.float32)
        self.splits = json.loads(str(d["splits"]))

        t_tr0, t_tr1 = self.splits["train"]
        t_te0, t_te1 = self.splits["test"]
        self.test_start = t_te0
        self.test_len = t_te1 - t_te0
        self.tr_mean = self.counts[t_tr0:t_tr1].mean(0)
        self.y_2024 = self.counts[t_te0:t_te1]
        self.cal_2024 = self.cal_ext[t_te0:t_te1]
        self.benchmarks = json.load(open(bench_json_path, encoding="utf-8"))

        # Load MaskablePPO real .pt weights
        self.ac = ac_cls(52, 57, 128)
        self.ac.load_state_dict(_load_state_dict(ppo_pt_path))
        self.ac.eval()
        self.ppo_pt_name = os.path.basename(ppo_pt_path)

        # Load STCountNet real .pt weights (SF) or cached base predictions (Taipei / Twin-Cities)
        self.st_model = None
        self.st_pt_name = None
        self.p_base_2024 = None
        if st_pt_path and os.path.exists(st_pt_path):
            self.st_model = sf_mod.STCountNet(8, self.adj, self.tr_mean, L=96, H=4, spd=48)
            self.st_model.load_state_dict(_load_state_dict(st_pt_path))
            self.st_model.eval()
            self.st_pt_name = os.path.basename(st_pt_path)
        elif preds_npz_path and os.path.exists(preds_npz_path):
            pd = np.load(preds_npz_path)
            self.p_base_2024 = pd["p_2024_da"].astype(np.float32)
            self.st_pt_name = os.path.basename(preds_npz_path)

    def predict_base_step(self, rel_t: int) -> tuple:
        """Return (pred_4x8, st_ms) for 2024 relative step rel_t."""
        t0 = time.perf_counter()
        if self.st_model is not None:
            abs_t = self.test_start + rel_t
            L, H = 96, 4
            x = torch.from_numpy(self.counts[abs_t - L:abs_t]).unsqueeze(0)
            ch = torch.from_numpy(self.cal_ext[abs_t - L:abs_t]).unsqueeze(0)
            cf = torch.from_numpy(self.cal_ext[abs_t:abs_t + H]).unsqueeze(0)
            with torch.no_grad():
                pred = self.st_model(x, ch, cf).squeeze(0).numpy()
        else:
            pred = self.p_base_2024[rel_t].copy()
        st_ms = (time.perf_counter() - t0) * 1000.0
        return pred, st_ms


class LiveSimulationSession:
    """Stateful real-time step-by-step simulator running live PyTorch inference."""

    def __init__(self, bundle: CityBundle, start_step: int = 5760,
                 n_vehicles: Optional[int] = None, policy: str = "ppo", enable_datta: bool = True,
                 window_steps: int = 672):
        self.bundle = bundle
        self.n_vehicles = int(n_vehicles or bundle.default_vehicles)
        self.policy = policy
        self.enable_datta = bool(enable_datta)
        self.start_step = max(0, min(int(start_step), bundle.test_len - 2))
        self.rel_t = self.start_step
        end_step = min(self.start_step + window_steps, bundle.test_len)

        # Slice a 14-day (672-step) simulation window for sub-20ms reset
        window_y = bundle.y_2024[self.start_step:end_step]
        dummy_pred = np.ones((len(window_y), 4, 8), dtype=np.float32)
        window_cal = bundle.cal_2024[self.start_step:end_step]

        self.env_active = bundle.env_cls(window_y, dummy_pred, window_cal, bundle.dist_km, bundle.tr_mean, n_vehicles=self.n_vehicles)
        self.env_static = bundle.env_cls(window_y, dummy_pred, window_cal, bundle.dist_km, bundle.tr_mean, n_vehicles=self.n_vehicles)
        self.env_active.reset()
        self.env_static.reset()

        # Causal DA-TTA online state
        self.a = np.zeros(8, dtype=np.float64)
        self.L_mat = np.eye(8, dtype=np.float64) - bundle.adj.astype(np.float64)
        self.prev_pred0 = None
        self.prev_y = None
        self.t0_2024 = datetime.datetime(2024, 1, 1, 0, 0, 0)
        self.history: List[dict] = []

    def step(self) -> dict:
        if self.env_active.t >= self.env_active.T:
            return {"done": True, "rel_t": self.rel_t}

        local_t = self.env_active.t
        rel_t = self.start_step + local_t

        # 1. Live STCountNet inference
        pred_raw, st_ms = self.bundle.predict_base_step(rel_t)

        # 2. Live causal DA-TTA online adaptation
        t_da0 = time.perf_counter()
        if self.enable_datta and self.prev_pred0 is not None and self.prev_y is not None:
            pm = np.maximum(self.prev_pred0.astype(np.float64), EPS)
            ym = self.prev_y.astype(np.float64)
            grad = (pm * np.exp(self.a) - ym) + 0.05 * self.a + 0.02 * (self.L_mat @ self.a)
            self.a -= 2e-3 * np.clip(grad, -3.0, 3.0)
            self.a = np.clip(self.a, -0.7, 0.7)
        gains = np.exp(self.a).astype(np.float32) if self.enable_datta else np.ones(8, dtype=np.float32)
        pred_adapted = pred_raw * gains[None, :]
        datta_ms = (time.perf_counter() - t_da0) * 1000.0

        # Inject live prediction into env_active for observation building
        self.env_active.pred[local_t] = pred_adapted
        obs = self.env_active._get_obs()
        mask = self.env_active._get_mask()

        # 3. Live policy inference (MaskablePPO / Heuristic / Static)
        t_p0 = time.perf_counter()
        act = 0
        act_prob = 1.0
        if self.policy == "ppo":
            with torch.no_grad():
                logits, _ = self.bundle.ac(torch.from_numpy(obs).unsqueeze(0), torch.from_numpy(mask).unsqueeze(0))
                probs = torch.softmax(logits, dim=-1).squeeze(0)
                act = int(torch.argmax(logits, dim=-1).item())
                act_prob = float(probs[act].item())
        elif self.policy == "heuristic":
            idle = self.env_active._get_idle_counts()
            if (idle > 0).sum() >= 2:
                demand = pred_adapted.mean(0)
                score = demand / (idle + 0.25)
                dst = int(np.argmax(score))
                src_cands = [z for z in range(8) if idle[z] >= 2 and z != dst]
                if src_cands:
                    src = min(src_cands, key=lambda z: demand[z] / idle[z])
                    if score[dst] > (demand[src] / (idle[src] - 0.75)) * 1.8:
                        act = self.env_active.actions.index((src, dst))
        ppo_ms = (time.perf_counter() - t_p0) * 1000.0

        veh_counts = np.bincount(self.env_active.veh_zone, minlength=8).astype(int).tolist()
        move = list(self.env_active.actions[act]) if act > 0 else None

        # 4. Step both active and static environments
        n_a0 = len(self.env_active.resp_times)
        _, _, _, done = self.env_active.step(act, return_home=False)
        n_a1 = len(self.env_active.resp_times)

        n_s0 = len(self.env_static.resp_times)
        self.env_static.step(0, return_home=False)
        n_s1 = len(self.env_static.resp_times)

        y_now = self.bundle.y_2024[rel_t]
        self.prev_pred0 = pred_raw[0]
        self.prev_y = y_now
        self.rel_t = rel_t + 1

        dt = self.t0_2024 + datetime.timedelta(minutes=30 * rel_t)
        ppo_step_r = round(float(np.mean(self.env_active.resp_times[n_a0:n_a1])), 2) if n_a1 > n_a0 else None
        st_step_r = round(float(np.mean(self.env_static.resp_times[n_s0:n_s1])), 2) if n_s1 > n_s0 else None
        ppo_cum_r = round(float(np.mean(self.env_active.resp_times)), 2) if self.env_active.resp_times else 0.0
        st_cum_r = round(float(np.mean(self.env_static.resp_times)), 2) if self.env_static.resp_times else 0.0

        rec = {
            "done": bool(done),
            "step_idx": local_t,
            "rel_t": rel_t,
            "ts": dt.strftime("%Y-%m-%d %H:%M"),
            "y": [int(v) for v in y_now],
            "pred": [round(float(v), 2) for v in pred_adapted[0]],
            "gains": [round(float(g), 3) for g in gains],
            "veh": veh_counts,
            "move": move,
            "act_prob": round(act_prob, 3),
            "ppo_step_r": ppo_step_r,
            "st_step_r": st_step_r,
            "ppo_cum_r": ppo_cum_r,
            "st_cum_r": st_cum_r,
            "moves": int(self.env_active.redeploys),
            "latency_ms": {
                "st": round(st_ms, 3),
                "datta": round(datta_ms, 3),
                "ppo": round(ppo_ms, 3),
                "total": round(st_ms + datta_ms + ppo_ms, 3),
            },
        }
        self.history.append(rec)
        return rec


class DispatchBackendManager:
    def __init__(self):
        self.bundles: Dict[str, CityBundle] = {}
        self.sessions: Dict[str, LiveSimulationSession] = {}
        self._load_all()

    def _load_all(self):
        # 1. San Francisco
        self.bundles["sf"] = CityBundle(
            city_id="sf",
            name="旧金山 (San Francisco)",
            subtitle="SF Fire & EMS 急救呼救 · 8 大区 · 30 分钟粒度 (PyTorch 实时推理)",
            default_vehicles=20,
            npz_path=os.path.join(BASE, "data", "sf_8zones_30m.npz"),
            st_pt_path=os.path.join(BASE, "weights", "stcountnet_8zones_30m_best.pt"),
            ppo_pt_path=os.path.join(BASE, "weights", "maskable_ppo_30m_best.pt"),
            bench_json_path=os.path.join(BASE, "results", "ppo_30m_results.json"),
            zones=_compute_sf_zones(),
            env_cls=sf_mod.Dispatch30mEnv,
            ac_cls=sf_mod.ActorCritic,
        )
        # 2. Taipei City
        tp_npz = os.path.join(BASE, "code", "tw_8zones_data", "tw_台北_8zones_30m.npz")
        tp_d = np.load(tp_npz, allow_pickle=True)
        self.bundles["taipei"] = CityBundle(
            city_id="taipei",
            name="台北市 (Taipei City)",
            subtitle="台北 A1/A2 交通事故 · 8 大区 · 30 分钟粒度 (PyTorch 实时推理)",
            default_vehicles=8,
            npz_path=tp_npz,
            preds_npz_path=os.path.join(BASE, "results", "tw_台北_8zones_30m_v6", "stcountnet_30m_preds.npz"),
            ppo_pt_path=os.path.join(BASE, "results", "tw_台北_8zones_30m_v8", "maskable_ppo_30m_v8.pt"),
            bench_json_path=os.path.join(BASE, "results", "tw_台北_8zones_30m_v8", "ppo_30m_results.json"),
            zones=_compute_taipei_zones(tp_d),
            env_cls=tw_mod.Dispatch30mEnv,
            ac_cls=tw_mod.ActorCritic,
        )
        # 3. Twin-Cities (Taipei + New Taipei)
        sb_npz = os.path.join(BASE, "code", "tw_8zones_data", "tw_双北_8zones_30m.npz")
        sb_d = np.load(sb_npz, allow_pickle=True)
        sb_zones = [
            {"name": str(sb_d["zone_names"][i]), "lat": round(float(sb_d["zone_centroids"][i, 0]), 5), "lon": round(float(sb_d["zone_centroids"][i, 1]), 5)}
            for i in range(8)
        ]
        self.bundles["shuangbei"] = CityBundle(
            city_id="shuangbei",
            name="双北都会区 (台北+新北)",
            subtitle="双北 A1/A2 交通事故 · 8 大区 · 30 分钟粒度 (PyTorch 实时推理)",
            default_vehicles=14,
            npz_path=sb_npz,
            preds_npz_path=os.path.join(BASE, "results", "tw_双北_8zones_30m_v14", "stcountnet_30m_preds.npz"),
            ppo_pt_path=os.path.join(BASE, "results", "tw_双北_8zones_30m_v14", "maskable_ppo_30m_v14.pt"),
            bench_json_path=os.path.join(BASE, "results", "tw_双北_8zones_30m_v14", "ppo_30m_results.json"),
            zones=sb_zones,
            env_cls=tw_mod.Dispatch30mEnv,
            ac_cls=tw_mod.ActorCritic,
        )

    def get_cities_meta(self) -> dict:
        out = {}
        for k, b in self.bundles.items():
            out[k] = {
                "id": b.city_id,
                "name": b.name,
                "subtitle": b.subtitle,
                "vehicles": b.default_vehicles,
                "total_2024_events": int(b.y_2024.sum()),
                "test_len": b.test_len,
                "st_weights": b.st_pt_name,
                "ppo_weights": b.ppo_pt_name,
                "zones": b.zones,
                "adj": [[round(float(x), 3) for x in row] for row in b.adj],
                "benchmarks": b.benchmarks,
            }
        return out

    def reset_session(self, city: str, start_step: int = 5760, n_vehicles: Optional[int] = None,
                      policy: str = "ppo", enable_datta: bool = True) -> dict:
        if city not in self.bundles:
            raise KeyError(f"Unknown city: {city}")
        sess = LiveSimulationSession(self.bundles[city], start_step=start_step, n_vehicles=n_vehicles,
                                     policy=policy, enable_datta=enable_datta)
        self.sessions[city] = sess
        first_step = sess.step()
        return {"city": city, "n_vehicles": sess.n_vehicles, "policy": sess.policy, "enable_datta": sess.enable_datta, "step": first_step}

    def step_session(self, city: str, n_steps: int = 1) -> dict:
        if city not in self.sessions:
            self.reset_session(city)
        sess = self.sessions[city]
        steps = [sess.step() for _ in range(max(1, min(n_steps, 48)))]
        return {"city": city, "steps": steps, "latest": steps[-1]}

    def jump_next_move(self, city: str, max_lookahead: int = 48) -> dict:
        if city not in self.sessions:
            self.reset_session(city)
        sess = self.sessions[city]
        steps = []
        for _ in range(max_lookahead):
            rec = sess.step()
            steps.append(rec)
            if rec.get("move") or rec.get("done"):
                break
        return {"city": city, "steps": steps, "latest": steps[-1]}


# ==================== FastAPI Application ====================
try:
    from fastapi import FastAPI, HTTPException
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.staticfiles import StaticFiles
    from pydantic import BaseModel

    app = FastAPI(title="智驭调度 · 城市应急智能调度 API", version="1.0.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    manager = DispatchBackendManager()

    class ResetReq(BaseModel):
        city: str = "sf"
        start_step: int = 5760
        n_vehicles: Optional[int] = None
        policy: str = "ppo"
        enable_datta: bool = True

    class StepReq(BaseModel):
        city: str = "sf"
        n_steps: int = 1

    @app.get("/api/health")
    def api_health():
        return {
            "status": "online",
            "torch_version": torch.__version__,
            "device": "cpu",
            "cities": list(manager.bundles.keys()),
            "models": {k: {"st": b.st_pt_name, "ppo": b.ppo_pt_name} for k, b in manager.bundles.items()},
        }

    @app.get("/api/cities")
    def api_cities():
        return manager.get_cities_meta()

    @app.post("/api/session/reset")
    def api_reset(req: ResetReq):
        try:
            return manager.reset_session(req.city, req.start_step, req.n_vehicles, req.policy, req.enable_datta)
        except KeyError as e:
            raise HTTPException(status_code=404, detail=str(e))

    @app.post("/api/session/step")
    def api_step(req: StepReq):
        try:
            return manager.step_session(req.city, req.n_steps)
        except KeyError as e:
            raise HTTPException(status_code=404, detail=str(e))

    @app.post("/api/session/jump_next_move")
    def api_jump_next_move(req: StepReq):
        try:
            return manager.jump_next_move(req.city)
        except KeyError as e:
            raise HTTPException(status_code=404, detail=str(e))

    # Serve frontend static files on the same origin
    app.mount("/", StaticFiles(directory=DEMO_DIR, html=True), name="static")

except ImportError:
    app = None


if __name__ == "__main__":
    # Built-in self-test when run directly with Python (works even before installing fastapi)
    print("[Self-Test] Loading all 3 cities + real PyTorch .pt weights ...")
    mgr = DispatchBackendManager()
    for cid in ("sf", "taipei", "shuangbei"):
        res = mgr.reset_session(cid, start_step=5760, policy="ppo", enable_datta=True)
        st = res["step"]
        print(f"  {cid:10s} | ts={st['ts']} | pred={sum(st['pred']):.2f} y={sum(st['y'])} | move={st['move']} | latency={st['latency_ms']}")
    print("[Self-Test] Passed!")
