# PulseDispatch（脉动智调）

> **城市应急资源时空预测与智能调度系统**  
> `STCountNet`（门控时空图卷积网络）+ `DA-TTA`（因果在线测试时适应）+ `MaskablePPO`（带安全动作掩码的强化学习调度）

已在**旧金山**、**台北市**、**双北都会区（台北 + 新北）**三个真实城市数据集上完成 2024 全年因果盲测，并内置 **FastAPI 实时推理后端 + Leaflet 真实城市地图指挥大屏**（全仓约 `12 MB`，纯 CPU 毫秒级运行）。

## 核心特性

* **轻量高精度预测与在线校准**：`STCountNet` 权重仅 `518–633 KB`，结合因果 `DA-TTA` 在线增益自适应，在旧金山 8 大区 × 2 小时基准上实现 **$R^2 = 0.9098$**、Top-3 热点覆盖率 **`81.1%`**、总量比 **`0.995`**。
* **安全动作掩码强化学习调度**：`MaskablePPO` 策略网络仅 `123 KB`，引入源区空闲车 ≥ 2 辆的安全掩码与行为克隆（BC）热启动，在保持或优于启发式均响的同时显著降低跨区空驶调动（旧金山减少 **`26.2%`**，双北减少 **`75.5%`**）。
* **纯 CPU 毫秒级实时推理**：单步完整链路（`STCountNet` + `DA-TTA` + `MaskablePPO`）纯 CPU 平均耗时 **`4.67 ms`**，无需 GPU 即可本地部署。
* **生产级交互指挥大屏**：内置 FastAPI REST API 与全简体中文真实地图前端，支持多底图切换、60fps 贝塞尔飞线与应急车行驶动画、突发警情雷达波纹、实时调度建议采纳及全年策略评估看板。

## 快速启动

### 方式一：完整前后端部署（FastAPI + PyTorch 实时推理）

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

uvicorn backend_api:app --app-dir demo --host 127.0.0.1 --port 8000
