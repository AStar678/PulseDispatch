# PulseDispatch 本地 Android Studio 部署指南（不上传 Git）

## 1. 本地打开工程（不关联 Git）
1. 解压本压缩包到本地任意目录（不要放进已有 `.git` 仓库目录内，避免误提交）。
2. 在 Android Studio 中选择 **Open**，打开解压后的 `PulseDispatch_Android_Framework` 目录。
3. 等待 Gradle 同步完成，选择横屏平板/手机模拟器或真机直接点击 **Run**。

## 2. 保留你原有的封面页
- 本工程中的 `CoverActivity.kt` 仅为占位示例。
- 如果你已有现成封面页，**无需修改封面**，只需把你封面页里“进入大厅”的跳转目标指向 `HallActivity` 即可。

## 3. 两种大厅运行模式
- **模式 A（开箱即用演示模式，默认）**：`HallActivity.kt` 中 `USE_LIVE_FASTAPI = false`，直接加载 `app/src/main/assets/hall/index.html`（仿 `24301001/transfer` 的全屏地图 + 左右悬浮可折叠面板大厅）。
- **模式 B（对接 PulseDispatch 原版 FastAPI + PyTorch CPU 实时推理）**：
  1. 在电脑本地启动原仓库后端（注意 `--host 0.0.0.0` 允许局域网/模拟器访问）：
     ```bash
     uvicorn backend_api:app --app-dir demo --host 0.0.0.0 --port 8000
     ```
  2. 将 `app/src/main/assets/hall/index.html` 覆盖或融合到你本地的 `PulseDispatch/demo/index.html`（仅本地使用，勿 `git push`）。
  3. 在 `HallActivity.kt` 中把 `USE_LIVE_FASTAPI` 改为 `true`：
     - Android 模拟器访问本机保持 `http://10.0.2.2:8000/`
     - 真机/平板与电脑连同一 Wi-Fi 时改为 `http://<电脑局域网IP>:8000/`
  4. 若后端未启动，`HallActivity` 会自动降级回本地大厅，防止演示现场白屏。
