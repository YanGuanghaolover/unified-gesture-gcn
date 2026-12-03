# Unified Static & Dynamic Hand Gesture GCN (Plan A)

[![查看简明更新日志](https://img.shields.io/badge/%E6%9B%B4%E6%96%B0%E6%97%A5%E5%BF%97(%E7%AE%80%E6%98%8E%E7%89%88)-UPDATES.md-10b981?style=for-the-badge&logo=bookstack&logoColor=white)](UPDATES.md)
[![查看开发者详细日志](https://img.shields.io/badge/%E5%BC%80%E5%8F%91%E8%AF%A6%E7%BB%86%E6%97%A5%E5%BF%97-CHANGELOG.md-0ea5e9?style=for-the-badge&logo=readthedocs&logoColor=white)](CHANGELOG.md)
[![查看待解决问题与功能层级](https://img.shields.io/badge/%E5%BE%85%E8%A7%A3%E5%86%B3%E9%97%AE%E9%A2%98%E4%B8%8E%E5%8A%9F%E8%83%BD%E5%B1%82%E7%BA%A7-ROADMAP.md-f59e0b?style=for-the-badge&logo=github&logoColor=white)](ROADMAP.md)

> [!TIP]
> **想快速看懂最新功能与体验变化？** 👉 **[查看普通更新日志（UPDATES.md）](UPDATES.md)** ｜ 如需逐条提交的技术细节，请参阅 **[开发者详细日志（CHANGELOG.md）](CHANGELOG.md)**

面向**静态 + 动态统一骨架手势识别**的轻量级 PyTorch 工程框架与实时摄像头 Web Studio，融合三篇前沿论文的核心设计：

1. **DA-GCN (2025)**：4 层轻量骨干 + **ARU（注意力拓扑）** + **DRU（差分拓扑）** + 通道/时间双流融合（CTF）。
2. **DSTSA-GCN (2025)**：**分组可学习静态拓扑**（消除局部偏置，强化静态指尖远距离交互）+ **MS-TCN**（多尺度膨胀卷积 + Shortcut，兼容静/动态不同速度）。
3. **Doodle to Detect / SKETCH (NeurIPS)**：安全窗口归一化 + **DRE（Dynamic Range Embedding，动态范围嵌入）**，显式保留窗口运动幅度以区分静态与动态手势，并结合 **Joint + Bone Early Fusion**。

---

## 待解决问题与后续优化

> 完整项目功能层级（手势识别 / 人机交互 / 场景应用）及详细规划请见 👉 **[ROADMAP.md（功能层级与待解决问题）](ROADMAP.md)**

- [ ] **误触发问题（不想触发功能时意外触发）**：日常演讲或手部自然经过镜头时易误触发翻页/缩放，需优化智能唤醒门控与意图过滤机制。
- [ ] **PPT 控制跟手度不足**：翻页与缩放的响应流畅度与即时性仍不够跟手，需进一步降低触发延迟并优化动态起止点与防抖参数。
- [ ] **具体课程教学场景深度定制（小学基础科学场景）**：针对小学基础科学教学场景进行优化，例如制作可交互的科学 HTML 页面，根据课程内容展示对应科学模型（如太阳系、简单电路、杠杆滑轮等）并支持手势交互控制。
- [ ] **是否可以增加一个录入手势的功能**：评估并完善面向普通用户的自定义手势录入体验（引导式录制、少样本快速生效，并与控制动作映射无缝联动）。
- [ ] **远距离识别精度问题**：解决手部距离摄像头较远（画面占比小）时关键点抖动、漏检及识别率下降的问题，提升讲台/大屏隔空操控稳定性。

---

## 最近更新（普通日志速览）

- **2026-12-03 · 单指误识别修复**：新增单指几何检测与「未识别」出口，伸出食指不再被误判为握拳/剪刀手（也不会误触发控制）；剪刀手追加指尖间距与夹角约束、握拳要求四指全部收拢，低置信度时自动弃权。
- **2026-12-02 · 语义手势 API 与小学科学互动实验室**：新增手势交互抽象层（`/ws/actions` + `/api/actions` + 前端零依赖 `gesture-sdk.js`）及**小学基础科学手势互动实验室**（`/science`，内置「太阳系与四季昼夜」与「水的三态与微观 H₂O 水分子」两大隔空互动实验）。
- **2026-11-30 · 圆形液体悬浮窗与操控总开关**：新增**半透明单圆左右半球液体悬浮窗**（全屏 PPT/WPS 置顶不抢焦点，液位展示识别精度、居中大字显示功能名、下方小字显示手势类别，支持自由勾选显示项与滚轮调透明度）及网页顶部**醒目手势操控总开关**（快捷键 `G`）。
- **2026-11-29 · 双手缩放与重置升级**：支持**双手拉开/合拢**连续缩放（自带防误翻页）、**握拳移动换位离合**、**双手原地「握拳 → 张掌」**一键重置页面大小；新增浏览器后台防降频与画中画保活；全面提速并消除原地握拳/张掌与捏合、剪刀手、推拉的误判。
- **2026-11-27 · 形状识别与跨平台操控**：上线相对形状分支与训练进度条、BlazeFace 防人脸误检、暗光自适应提亮、默认权重随仓开箱即用，以及 Windows / macOS 跨平台手势控电脑客户端。
- **2026-11-25 · 双手界面与提速**：上线全中文双手独立识别界面，双手合并推理速度提升 2 倍以上。
- **2026-11-23 · 首个版本发布**：发布统一静/动态手势识别 GCN 框架、实时摄像头 Web Studio 与 Docker 部署支持。

> 完整易读版请见 [**UPDATES.md（普通更新日志）**](UPDATES.md) ｜ 完整技术明细请见 [**CHANGELOG.md（开发详细日志）**](CHANGELOG.md)

---

## 文件与目录功能速查

### 核心目录

| 目录 | 功能说明 |
| :--- | :--- |
| [`checkpoints/`](checkpoints/) | 默认 11 类静态+动态手势预训练权重（`unified_gesture_gcn.pt`，默认启用相对形状分支） |
| [`configs/`](configs/) | 模型/训练配置（[`default.yaml`](configs/default.yaml)）与手势控电脑按键映射（[`pc_control.yaml`](configs/pc_control.yaml)） |
| [`src/gesture_gcn/`](src/gesture_gcn/) | 核心源码：骨架预处理（`data/`）、GCN + 相对形状分支网络（`models/`）、训练引擎（`engine/`）、实时推理与事件防抖（`inference/`）、半透明圆形悬浮窗（`overlay/`）、Web Studio 界面与接口（`web/`） |
| [`scripts/`](scripts/) | 命令行脚本：下载本地 MediaPipe 资源（`download_assets.py`）、启动网页端（`run_web.py`）、手势控电脑客户端（`pc_controller.py`）、圆形状态悬浮窗（`gesture_overlay.py`）、基准演示（`run_demo.py`） |
| [`tests/`](tests/) | 自动化测试套件（模型消融、相对形状分支、TorchScript 编译、Web/WebSocket 与控制器单测） |

### 一键启动与项目文件

| 文件 | 功能说明 |
| :--- | :--- |
| [`start_web.sh`](start_web.sh) / [`start_web.bat`](start_web.bat) | macOS·Linux / Windows 一键启动实时摄像头手势识别 Web Studio |
| [`start_pc_controller.sh`](start_pc_controller.sh) / [`start_pc_controller.bat`](start_pc_controller.bat) | macOS·Linux / Windows 一键启动手势操控电脑客户端（PPT 翻页、缩放、音量等） |
| [`start_overlay.sh`](start_overlay.sh) / [`start_overlay.bat`](start_overlay.bat) | macOS·Linux / Windows 一键启动桌面半透明圆形液体状态悬浮窗（也可在网页端一键开启） |
| [`UPDATES.md`](UPDATES.md) | 面向用户的普通更新日志（简明易读，按日期汇总新功能与体验改进） |
| [`CHANGELOG.md`](CHANGELOG.md) | 开发者详细更新日志（按时间倒序记录每次提交的技术细节、参数调整与修复） |
| [`README.md`](README.md) | 项目首页说明、功能速查与本地/云端快速上手指南 |
| [`AGENT.md`](AGENT.md) / [`AGENT_DEPLOY.md`](AGENT_DEPLOY.md) | 自动化部署、验收清单、排错指南与协作提交规范 |
| [`pyproject.toml`](pyproject.toml) | Python 项目元数据、依赖清单以及 `pytest` / `ruff` 工具配置 |
| [`Dockerfile`](Dockerfile) / [`.dockerignore`](.dockerignore) | Docker 容器化构建配置（支持 Hugging Face Spaces / Render 一键云端部署） |
| [`LICENSE`](LICENSE) | 项目开源许可证（MIT License） |

---

## 快速开始（本地运行：Windows / macOS / Linux）

推荐使用 Python 3.10–3.12：

```bash
# 1. 创建虚拟环境并安装 PyTorch
python3 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# macOS（Intel & Apple Silicon M1–M4，自动支持 MPS 加速）：
pip install torch
# Windows / Linux（CPU 版示例；如有 NVIDIA GPU 可装对应 CUDA 版）：
# pip install torch --index-url https://download.pytorch.org/whl/cpu

# 2. 安装本项目及 Web/测试依赖
pip install -e ".[web,dev]"

# 3. 下载本地 MediaPipe Hands 静态资源（约 24MB，避免国内访问 CDN 超时）
python scripts/download_assets.py

# 4. 运行全部自动化测试
pytest -v

# 5. 启动实时摄像头手势识别 Web Studio
python scripts/run_web.py --host 127.0.0.1 --port 8000
# 或一键启动：
#   macOS / Linux: bash start_web.sh
#   Windows:       双击 start_web.bat
```

### 手势操控电脑客户端（Windows / macOS 跨平台）

在 Web Studio 运行后，可在新终端启动独立的手势控电脑客户端（默认支持 PPT/Keynote 翻页、缩放、放映开关等，规则见 `configs/pc_control.yaml`）：

```bash
# macOS / Linux:
bash start_pc_controller.sh
# Windows:
# 双击 start_pc_controller.bat 或运行 python scripts/pc_controller.py
```

> **macOS 权限提示**：首次运行手势控电脑客户端时，需要前往 **系统设置 -> 隐私与安全性 -> 辅助功能**，为当前使用的终端（如 Terminal / iTerm2 / VS Code）开启权限后重启终端，CoreGraphics 模拟按键才会生效。可先用 `python scripts/pc_controller.py --dry-run` 验证事件连通性。

浏览器打开 **`http://localhost:8000`** 即可：
- 实时 21 点 3D 手部骨架追踪 + `UnifiedGestureGCN` 推理 + DRE 动/静态能量指示；
- 自动跳过虚拟摄像头，并支持下拉框实时切换物理摄像头；
- 网页端直接录制自己的真实静/动态手势样本并一键训练、热更新模型权重。

---

## 云端部署（Docker / Hugging Face Spaces / Render）

项目根目录已内置 [Dockerfile](Dockerfile)，支持一键构建并自带 HTTPS（满足浏览器调用摄像头的安全上下文要求）：

### 本地 Docker 运行
```bash
docker build -t unified-gesture-gcn .
docker run -p 7860:7860 unified-gesture-gcn
# 浏览器打开 http://localhost:7860
```

### 部署到 Hugging Face Spaces（免费公网 HTTPS）
1. 在 [Hugging Face Spaces](https://huggingface.co/new-space) 新建 Space，SDK 选择 **Docker (Blank)**。
2. 将本 GitHub 仓库关联或推送到该 Space，平台会自动按 `Dockerfile` 构建并监听 `7860` 端口。

### 部署到 Render
1. 在 [Render](https://render.com/) 选择 **New Web Service** -> 连接本 GitHub 仓库。
2. Runtime 自动识别为 **Docker**，`Dockerfile` 已自动兼容 Render 注入的 `$PORT` 环境变量。

---

## 论文消融与二次开发

* **消融实验**：复制修改 `configs/default.yaml` 中的 `use_aru`、`use_dru`、`use_dre`、`use_mstcn`、`use_bone_fusion`、`num_groups`，无需改动模型代码。
* **接入真实数据集（SHREC'17 / DHG-14/28 等）**：在 `src/gesture_gcn/data/` 新增 `Dataset` 读取 `(3, T, N)` 序列并传入 `SkeletonPreprocessor(spec)` 即可直接复用训练与推理管线。
