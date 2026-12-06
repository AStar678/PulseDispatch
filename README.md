# PulseDispatch（脉动智调）

> **面向都市应急救护的跨城可迁移时空预测与安全强化学习调度系统**  
> `STCountNet`（量级解耦图门控计数网络）+ `DA-TTA`（无反向传播因果在线校准）+ `MaskablePPO`（硬安全掩码与 $O(2N)$ 分解式安全强化学习）

已在横跨北美与东亚的 **4 座真实城市**（纽约市官方急救 632 万起、旧金山 66 万+起、双北都会区 28 万起、台北 9.6 万起，累计超 740 万起真实事件）上完成 2024 全年严格盲测，并内置 **FastAPI 实时推理后端 + Leaflet 真实城市地图指挥大屏**（纯 CPU 单步 `4.67 ms`）。通俗成果说明见：[项目核心成果白话说明.md](./项目核心成果白话说明.md)。

## 五大核心成绩一键复现

所有中文论文主表核心数字均已通过根目录的 [`reproduce_all.py`](./reproduce_all.py) 统一封装：

- **成绩一（跨城零样本迁移预测）**：大城迁中小城 3 个方向 $R^2$ 相对顶刊零样本基线提升 **+14.4% ~ +187%**（零样本击败 7 天微调）；反向升量级前 5% 极端高峰 MAE 降 **18.8%–22.1%**（`code/run_cross_city_transfer.py`）
- **成绩二（跨城零样本冷启动端到端联动）**：旧金山 $\to$ 双北 14 车冷启动较无校准方案提速 **2.65 分钟（-11.2%）**、较 PatchTST 零样本 P90 快 **1.62 分钟**、爆发期快 **1.07 分钟**、空驶直降 **75.1%**，几乎 100% 追平同城 3 年全量上限（`code/run_nonstationary_e2e_dispatch.py`）
- **成绩三（非平稳局部突发热点涌浪追踪）**：26 轮 48 小时 4.5× 热点冲击窗口内预测 $R^2$ 提升 **+251%（翻 3.5 倍）**，下游空驶较启发式降 **72.8%**、较 MCLP 降 **58.1%**（`code/run_nonstationary_e2e_dispatch.py`）
- **成绩四（同类人工智能派车对比与零违规不坍缩）**：纽约 31 区 160 车较同类 DRL / 无掩码消融提速 **1.55–3.94 分钟**，避免软约束零动作坍缩与 Masked-DQN 负优化，并将多车并发无掩码下的 **18,244–18,802 次**防区抽空违规降至 **0 次**（`code/run_multiveh_dispatch.py`、`code/run_peer_baselines_gpu.py`、`code/run_factored_mppo_gpu.py`）
- **成绩五（大幅压降空驶内耗与等预算帕累托统治）**：双北全车队谱段空驶降 **75.5%–86.4%**、综合代价降 **13.7%**；纽约 31 区节能档空驶直降 **88.8%–89.0%**（年省 8,300+ 次空驶）、综合代价降 **6.8%**；纽约 140 车过载快启发式 **37.5 分钟**（`code/run_dispatch_isobudget_peak.py`、`code/run_nyc_ems_31zones_gpu.py`）

## 快速复现与启动

### 方式一：一键核验或重跑五大核心成绩

```bash
# 快速核验已落盘的五大核心成绩真实结果（约 1 秒）
python3 reproduce_all.py --summary

# 按编号重新运行对应实验（1=跨城预测, 2/3=跨城端到端与涌浪, 4=多车安全压测, 5=等预算与空驶压降, all=全部）
python3 reproduce_all.py --run 1
python3 reproduce_all.py --run 2 3
python3 reproduce_all.py --run 5
```

### 方式二：完整前后端部署（FastAPI + PyTorch 实时推理）

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

uvicorn backend_api:app --app-dir demo --host 127.0.0.1 --port 8000
