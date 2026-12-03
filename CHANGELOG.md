# 项目功能更新日志（CHANGELOG）

本文件按时间倒序（最新在前）记录 `unified-gesture-gcn` 项目的每次功能迭代、Bug 修复、性能优化与文档变更。

> **维护规范**：每次执行 `git commit` 以及上传（`git push`）到 GitHub 前，必须将本次改动的时间与核心内容写入本文件并一并提交（详见 `AGENT.md` 第 8 节）。

---

## 2026-12-03

### 2026-12-03 19:59 | `refactor`: 「未识别」出口复用标签集自带 idle 类，消除与 `recognizer.labels` 的不一致
- **idle 标签解析**（[src/gesture_gcn/inference/recognizer.py](src/gesture_gcn/inference/recognizer.py)）：新增 `self._unknown_label`，优先取标签集中属于 `IDLE_LABELS` 的项，取不到才回退到模块级 `UNKNOWN_LABEL`。此前一律硬编码 `static_idle`，而 [src/gesture_gcn/data/synthetic.py](src/gesture_gcn/data/synthetic.py) 的 `GESTURE_LABELS` 只有 6 类、不含 idle，导致 Web 端输出的标签落在 `recognizer.labels` 之外，下游任何「label ∈ labels」的假设都会失效。现在标签集自带 idle 类时直接复用，保证 `pred.label in recognizer.labels` 恒成立。
- **OOD 自排除**（同文件）：`_is_ood_result()` 追加两条短路——非静态标签集直接返回 `False`，且 top-1 本身是 idle 标签时返回 `False`，避免把兜底目标再判成 OOD 而重复改写。
- **常量归位**（[src/gesture_gcn/inference/recognizer.py](src/gesture_gcn/inference/recognizer.py)、[src/gesture_gcn/inference/events.py](src/gesture_gcn/inference/events.py)）：`IDLE_LABELS` 由 `events.py` 下沉到 `recognizer.py`，`events.py` 改为 `from ... import IDLE_LABELS, PredictionResult`。原有依赖方向是 events → recognizer，若 recognizer 反向 import events 会构成循环导入（实测 `ImportError: cannot import name 'PredictionResult' from partially initialized module`），下沉后依赖方向保持不变。
- **中文显示名**（[src/gesture_gcn/inference/actions.py](src/gesture_gcn/inference/actions.py)）：`GESTURE_ZH_NAMES` 补 `"static_idle": "无动作"`。此前语义动作层用 `.get(source_gesture, source_gesture)` 兜底不会报错，但会把原始英文标签透出给前端。
- **回归验证**：`tests/test_inference_and_web.py` 的 `test_single_point_geometry_and_ood_fallback()` 追加第 6 组断言（标签集自带 idle 时复用该标签、`predict` 结果仍落在 `labels` 内、idle 胜出不会被判为 OOD）；`pytest -q` 22 项通过，`scripts/single_point_acceptance_probe.py` 单指 50/50、剪刀手 30/30、握拳 30/30、OK 30/30 全部保持。

### 2026-12-03 19:51 | `fix`: 单指姿态不再误判为握拳/剪刀手，新增单指几何检测与「未识别」出口（issue #7）
- **单指几何检测**（[src/gesture_gcn/inference/recognizer.py](src/gesture_gcn/inference/recognizer.py)）：新增 `_finger_geometry()` 统一计算 `r_idx`/`r_mid`/`r_ring`/`r_pinky`（指尖到腕距离比）、`tip_gap`（食中指尖间距，单位掌长）与 `angle_deg`（食中两指方向夹角）；由 `_is_single_point_pose()` 按 `r_idx >= 1.45`、其余三指 `<= 1.30`、`tip_gap >= 1.00`、`angle_deg >= 35°` 判定单指候选。
- **命中单指候选后的压制**：权重循环内新增分支，`static_fist` ×0.05、`static_peace` ×0.05、`static_ok_pinch` ×0.10；强平移/缩放场景下不生效，避免削弱真实动态手势。
- **「未识别」出口**：新增模块级 `UNKNOWN_LABEL = "static_idle"`；`_single_point_fallback()` 在标签集尚无单指类时把单指候选整窗降级，`_is_ood_result()` 对静态类做 OOD 兜底（最高概率 < 0.60 且与次高差 < 0.15），二者在 `predict_batch` 中合并为 `unknown` 传入 `_format_result()`，最终输出 `static_idle`。该标签属于 `events.IDLE_LABELS`，天然不触发任何控制事件，动态类完全不受影响。
- **修剪刀手判据**：`is_peace_pose` 追加 `tip_gap >= 0.80` 掌长、食中夹角 ∈ [25°, 75°] 且非单指候选，两指粘连或仅单指伸出时不再判剪刀手。
- **修握拳判据**：`is_fist_pose` 追加 `r_idx <= 1.30`（四指全部收拢），避免仅靠后三指收拢即判拳。
- **阈值可调**：9 个阈值（`single_point_min_index_ratio`、`single_point_max_other_ratio`、`single_point_min_tip_gap`、`single_point_min_angle_deg`、`peace_min_tip_gap`、`peace_angle_deg`、`fist_max_index_ratio`、`ood_max_confidence`、`ood_min_margin`）全部提升为 `GestureRecognizer.__init__` 关键字参数，默认值即 issue #7 的 P0 标定值。
- **单元测试**（[tests/test_inference_and_web.py](tests/test_inference_and_web.py)）：新增 `test_single_point_geometry_and_ood_fallback()`，覆盖单指几何判定、单指压制对照、`static_idle` 出口、两指并拢 vs 分开、中指半伸、OOD 阈值与「动态类不走静态兜底」等边界；原剪刀手回归用例的中指指尖由 `(0.52, 0.32)` 调整为 `(0.69, 0.32)`（原姿态两指尖仅 0.206 掌长、夹角 13.1°，正属本次明令不再判剪刀手的粘连退化姿态）。全量 `pytest -q` 22 项通过。
- **验收探针**（[scripts/single_point_acceptance_probe.py](scripts/single_point_acceptance_probe.py)，新增）：随机化合成 21 点姿态（尺度 0.16~0.27、旋转 ±18°、随机平移、高斯噪声、24 帧），实测单指 50/50 不再判握拳/剪刀手（50/50 均被降级为 `static_idle`）、剪刀手 30/30、握拳 30/30、OK 捏合 30/30 全部正确。

## 2026-12-02

### 2026-12-02 16:53 | `fix`: 美化 Web Studio「小学科学互动实验室」入口按钮样式
- 修复 [src/gesture_gcn/web/static/index.html](src/gesture_gcn/web/static/index.html) 中 `<a>` 入口链接未命中 `button.orb-btn` 选择器导致渲染为默认紫色超链接文字的问题，新增专属 `a.science-btn` 星云紫粉渐变胶囊按钮样式（覆盖 `:link`/`:visited`，带柔和发光阴影、悬停微浮动画与外链箭头 `↗`）。
- 同步加固 [src/gesture_gcn/web/static/science_lab.html](src/gesture_gcn/web/static/science_lab.html) 顶部返回链接 `.studio-link` 的 `:visited` 与悬停高亮样式。

### 2026-12-02 16:45 | `feat`: 抽象手势语义交互 API（`/ws/actions` + `gesture-sdk.js`）并新增小学科学互动实验室（`/science`）
- **语义手势交互抽象层**（[src/gesture_gcn/inference/actions.py](src/gesture_gcn/inference/actions.py)、[src/gesture_gcn/web/app.py](src/gesture_gcn/web/app.py)、[src/gesture_gcn/web/static/gesture-sdk.js](src/gesture_gcn/web/static/gesture-sdk.js)）：
  - 将底层原始手势事件解耦翻译为 7 类跨场景通用语义动作：`navigate`、`adjust`、`zoom`、`toggle_play`、`toggle_info`、`confirm`、`reset`。
  - 后端新增 `GET /api/actions`（语义动作 Schema 发现）、`POST /api/actions/trigger`（调试/远程触发动作广播）与 `WS /ws/actions`（标准化语义动作事件流），与原有 `/ws/events` 100% 兼容并行运行。
  - 前端新增零依赖 `GestureControlClient` SDK（`static/gesture-sdk.js`），自动处理 WebSocket 连接、断线指数退避重连、心跳保活、场景自定义手势覆盖及键盘/鼠标兜底演示。
- **小学基础科学手势互动实验室**（[src/gesture_gcn/web/static/science_lab.html](src/gesture_gcn/web/static/science_lab.html)，路由 `GET /science`）：
  - **实验 1 · 太阳系与四季昼夜**：八大行星与月球公转动画、双手缩放聚焦行星（地球特写展示 23.5° 倾斜地轴、昼夜晨昏线、太阳平行光线与北半球四季）、左右划切换聚焦星球、上下划调节公转流速、握拳/张掌定格与恢复、剪刀手切换科学原理卡片。
  - **实验 2 · 水的三态与水分子**：宏观烧杯热力学动画（-20℃ ~ 120℃ 冰块融化、水波沸腾气泡、水蒸气与冷玻璃片液化水珠）+ 微观 36 个 H₂O 水分子实时物理仿真（固态六角晶格振动 → 液态自由流动 → 气态高速飞散）；上下划隔空升降温，双手拉开放大进入微观水分子显微镜视野。
  - 在 [src/gesture_gcn/web/static/index.html](src/gesture_gcn/web/static/index.html) 控制栏新增「🔬 小学科学互动实验室」一键入口，并在 [tests/test_inference_and_web.py](tests/test_inference_and_web.py) 补充语义动作 API 与 `/science` 自动化单元测试。

## 2026-11-30

### 2026-11-30 17:04 | `feat`: 新增网页端醒目手势操控总开关与单圆左右分屏半透明液体悬浮窗
- **网页端醒目手势操控总开关**（[src/gesture_gcn/web/static/index.html](src/gesture_gcn/web/static/index.html)）：在摄像头画面正上方新增高对比度拨动开关横幅（支持点击整条横幅或按快捷键 `G` 切换），暂停操控时保留实时骨架追踪与识别但阻断 `/ws/events` 操控指令推送，并在视频右上角显示 `⏸ 手势操控已暂停` 徽章，与右侧控制面板及后端 `/api/control/config` 双向同步。
- **半透明单圆左右半球液体状态悬浮窗**（[src/gesture_gcn/overlay/](src/gesture_gcn/overlay/)、[scripts/gesture_overlay.py](scripts/gesture_overlay.py)、[start_overlay.sh](start_overlay.sh)、[start_overlay.bat](start_overlay.bat)）：
  - **跨平台全屏置顶不抢焦点**：macOS 端通过 `swiftc` 自动编译缓存原生 AppKit `NSPanel`（`.nonactivatingPanel` + `.canJoinAllSpaces` + `.fullScreenAuxiliary`），支持常驻悬浮在 WPS / Keynote / PowerPoint 全屏放映空间之上且拖动不抢焦点；Windows / Linux 端提供 Tkinter + Win32 `WS_EX_LAYERED | WS_EX_NOACTIVATE` 半圆裁剪波浪多边形回退实现。
  - **单圆左右半球布局与功能名映射**：左半圆（青蓝波浪液体）展示左手，右半圆（橙色波浪液体）展示右手，液位高度实时对应识别精度；自动读取并热监听 [configs/pc_control.yaml](configs/pc_control.yaml) 映射，居中大字展示精炼功能名（`下一页`、`上一页`、`放映`、`放大`、`缩小`、`重置`、`缩放`、`离合`、`待命`、`待机`），手势类别以小字置于下方；支持鼠标拖动、滚轮无级调透明度及右键快捷菜单。
  - **自定义显示内容与实时流接口**（[src/gesture_gcn/web/app.py](src/gesture_gcn/web/app.py)）：新增 `WS /ws/overlay` 连续状态流、`GET /api/overlay/status`、`POST /api/overlay/toggle`、`POST /api/overlay/stop` 与 `GET/POST /api/overlay/display` 接口；网页端控制栏新增「🫧 圆形状态悬浮窗」一键开关（快捷键 `O`）及 5 项显示内容勾选栏（功能名称、手势类别、液体填充精度、精度数值、左右手标签），与悬浮窗右键菜单及 `localStorage` 双向实时同步，并在手部离开画面 8 帧后主动通知排空液位。
- **测试与忽略规则**：在 [.gitignore](.gitignore) 中忽略本地编译产物 `src/gesture_gcn/overlay/.bin/`，并在 [tests/test_inference_and_web.py](tests/test_inference_and_web.py) 新增悬浮窗状态流、功能名解析、显示项热更新与半圆波浪几何边界单元测试（全量 20 项单测通过）。

## 2026-11-29

### 2026-11-29 18:27 | `docs`: 新增面向用户的简明更新日志 UPDATES.md 并在 README 中嵌入普通日志入口与速览
- 新增根目录 [UPDATES.md](UPDATES.md) 作为可读性更强、面向普通用户的简明更新日志，按日期汇总重要功能与体验改进，原有开发者详细日志 [CHANGELOG.md](CHANGELOG.md) 完整保留。
- 更新 [README.md](README.md)：在顶部增加「更新日志（简明版）`UPDATES.md`」与「开发详细日志 `CHANGELOG.md`」双入口徽章与提示条，新增「最近更新（普通日志速览）」小节，并将文件速查表同步更新（含默认权重类别数 `11 类` 校准与 `UPDATES.md` 说明）。
- 同步更新 [AGENT.md](AGENT.md) 第 6.1 节与第 8 节，明确后续用户可感知改动同步维护 `UPDATES.md` 与 `README.md` 速览。

### 2026-11-29 18:23 | `feat`: 将重置页面大小改为双手原地「握拳→张掌」1 次触发，并兼容握拳移动换位离合 (`4dfa6e4`)
- 在 [src/gesture_gcn/inference/events.py](src/gesture_gcn/inference/events.py) 中升级双手交互状态机，新增 `combo_two_hand_fist_palm`：双手同时握拳（`open4 <= 1.05`）并在原地（位移/间距变化 `< 0.085`）同时张开手掌（`open4 >= 1.45` 且最短指 `>= 1.22`）即可触发重置页面大小，兼容左右手 1–2 帧自然张开不同步，并在触发后提供 `0.35s` 缩放静默保护期防止手部回弹误放大。
- 握拳期间若双手发生明显移动换位（`>= 0.085`），仍严格按离合器处理（仅重置缩放锚点，不触发重置）；同步移除单手 `combo_fist_palm_x2` 触发逻辑，避免单手动作误报重置。
- 在 [configs/pc_control.yaml](configs/pc_control.yaml) 中将 `zoom_reset` 默认绑定切换至 `combo_two_hand_fist_palm`，在 [src/gesture_gcn/web/static/index.html](src/gesture_gcn/web/static/index.html) 补充中文名与双手握拳时的画布琥珀色提示，并更新 [tests/test_inference_and_web.py](tests/test_inference_and_web.py) 单元测试。

### 2026-11-29 18:15 | `feat`: 实现 Plan A「双手拉开/合拢连续步进缩放」及握拳离合重置手位机制 (`c5fccda`)
- 在 [src/gesture_gcn/inference/events.py](src/gesture_gcn/inference/events.py) 中新增 `GestureEventEngine.process_two_hand_zoom` 与 `reset_two_hand_zoom`：双手同时入镜且均未握拳（`open4 >= 1.20`）时，基于双掌心 2D 欧氏距离的 EMA 平滑值按固定步长（`0.065` 归一化间距、最小步进间隔 `0.16s`）连续触发 `combo_two_hand_zoom_in`（拉开）与 `combo_two_hand_zoom_out`（合拢）。
- **防误翻页与握拳离合**：双手缩放激活期间自动屏蔽单手左右滑动事件，退出双手模式瞬间自动截断单手滑动窗口尾部残影；任意一只手握拳即作为离合器暂停并重置锚点，方便双手合回原点继续连续放大而不反向缩小；当开启「左手张掌安全锁」时自动让位不冲突。
- 在 [src/gesture_gcn/web/app.py](src/gesture_gcn/web/app.py) 中接入 `/ws/predict` 双手批量推断链路，向 `/ws/events` 广播双手缩放事件并返回 `two_hand_zoom` 状态；在 [configs/pc_control.yaml](configs/pc_control.yaml) 中默认绑定 `combo_two_hand_zoom_in` / `combo_two_hand_zoom_out` 到 `zoom_in` / `zoom_out`（`zoom_steps: 1`，单手前推/后拉注释保留可随时按需恢复）。
- 在前端 [src/gesture_gcn/web/static/index.html](src/gesture_gcn/web/static/index.html) 中补充中文名称、顶层双手触发事件展示及画布双掌心虚线缩放指示器，并在 [tests/test_inference_and_web.py](tests/test_inference_and_web.py) 补充双手连续缩放、防滑动串扰、握拳离合与安全锁让位单元测试。

### 2026-11-29 18:04 | `fix`: 引入手腕 2D 位移与刚性掌宽双判据彻底隔离原地握拳↔张掌与前推/后拉 (`976a18e`)
- 在 [src/gesture_gcn/inference/recognizer.py](src/gesture_gcn/inference/recognizer.py) 中基于真实样本标定为 `dynamic_push` / `dynamic_pull` 新增联合约束：必须同时满足手腕 2D 移动范围 `wrist_range >= 0.040`、掌长 `d(0,9)` 缩放 `>= 28%` 且刚性掌宽 `d(5,17)` 同步缩放（前推 `>= +32%`、后拉 `<= -28%`）。
- 当检测到手腕基本静止（`wrist_range < 0.045`）且手指大幅开合（`open_span >= 0.38`）的原地握拳↔张掌切换时，将误触发的推拉权重压至 `×0.01`，并为当前物理姿态（`static_fist` / `static_open_palm`）提供可靠置信度下限，防止小样本 Softmax 饱和抢占。

### 2026-11-29 17:57 | `fix`: 消除原地握拳↔张掌连续切换时因掌骨投影伸缩导致的误判前推/后拉 (`e2f82ff`)
- 在 [src/gesture_gcn/inference/recognizer.py](src/gesture_gcn/inference/recognizer.py) 中计算窗口手指开合跨度 `open_span`，当检测到原地手指大幅开合（`open_span >= 0.40` 且手腕平移 `< 0.10`）时，将 `dynamic_push` / `dynamic_pull` 缩放门槛自动收紧至 `0.42`（普通场景提升至 `0.24`，真实推拉实测为 `0.53–0.76`），同时不再错误触发 `is_strong_translation_or_zoom` 压制静态握拳/张掌，彻底避免握拳↔张掌连做时误触发放大/缩小。
- 在 [tests/test_inference_and_web.py](tests/test_inference_and_web.py) 中补充含 ±25% 掌骨尺度抖动的原地握拳↔张掌抗推拉误判回归测试。

### 2026-11-29 17:53 | `fix`: 全面优化全手势动静解耦、双尺度滑动位移、推拉隔离与四静态手势双向互斥约束 (`70e5127`)
- **双尺度滑动位移**（[src/gesture_gcn/inference/recognizer.py](src/gesture_gcn/inference/recognizer.py)）：同时检查近 12 帧与全窗 24 帧位移（方向一致时取更强有效位移），修复快速滑动后末尾短暂停顿导致被误降权的问题（如 `dynamic_swipe_up`）。
- **动静解耦**：明显平移或推拉（`motion_energy >= 0.095` 且有明显位移/缩放）时停止增益并适度压制静态类（`×0.35`），防止滑动/推拉期间 `static_open_palm` 抢占权重，同时保留原地快速握拳↔张掌切换的静态增益。
- **收紧推拉与滑动隔离**：将 `dynamic_push` / `dynamic_pull` 掌骨缩放门槛从 `0.06` 提高至 `0.15` 且要求不被大幅 XY 滑动主导，避免挥手倾掌误触推拉。
- **补齐 4 静态手势双向互斥**：真 `static_ok_pinch` 时反向压制 `static_open_palm`（`×0.08`），真 `static_peace` 时反向压制 `static_fist`（`×0.08`），并补充对应单元测试。

### 2026-11-29 17:51 | `fix`: 为剪刀手补充食/中指与无名/小指伸直差几何先验，消除张开手掌误判剪刀手 (`4d95dc8`)
- 在 [src/gesture_gcn/inference/recognizer.py](src/gesture_gcn/inference/recognizer.py) 中基于真实样本标定补充 `static_peace` 几何判定：必须满足食/中指伸直（`>= 1.45`）、无名/小指卷曲（`<= 1.25`）且两者差值 `>= 0.45`，否则将 `static_peace` 权重乘以 `0.06` 强抑制，彻底解决张开手掌被误识别为剪刀手的问题。
- 在 [tests/test_inference_and_web.py](tests/test_inference_and_web.py) 中补充张开手掌压制剪刀手与真剪刀手放行的回归测试。

### 2026-11-29 17:45 | `feat`: 增强握拳/张掌/捏合静态几何先验并新增「握拳↔张掌×2」重置页面大小组合手势 (`091aeb3`)
- 在 [src/gesture_gcn/inference/recognizer.py](src/gesture_gcn/inference/recognizer.py) 中基于真实录手数据标定的最新 2 帧指尖/掌骨比例，新增 `static_ok_pinch`、`static_fist`、`static_open_palm` 静态几何先验：真捏合必须同时满足拇食指间距 `<= 0.38`、其余三指伸直 `>= 1.38` 且三指显著高于食指（`>= 0.18`），彻底消除握拳↔张掌快速切换时误判为「拇指食指捏合」的问题。
- 在 [src/gesture_gcn/inference/events.py](src/gesture_gcn/inference/events.py) 中新增 `combo_fist_palm_x2` 组合手势状态机：3.2 秒内同一只手连续完成 2 次「握拳 ↔ 张开手掌」（兼容 `static_fist` 与 `dynamic_grab_close` 握合过渡态）即可触发 `combo_fist_palm_x2` 事件（带 1.5s 防连发冷却，且触发后自动截断旧窗口）。
- 在 [configs/pc_control.yaml](configs/pc_control.yaml) 中默认将 `combo_fist_palm_x2` 绑定至 `zoom_reset`（macOS `Cmd+0` / Windows `Ctrl+0`），并在前端 [index.html](src/gesture_gcn/web/static/index.html) 补充中文名显示与 [tests/test_inference_and_web.py](tests/test_inference_and_web.py) 单元测试。

### 2026-11-29 17:27 | `perf`: 移除画圈手势、优化连续操作窗口截断并加速相对形状分支推理 (`39d0b6f`)
- **移除画圈干扰类**：从 [src/gesture_gcn/inference/events.py](src/gesture_gcn/inference/events.py) 与 [src/gesture_gcn/web/static/index.html](src/gesture_gcn/web/static/index.html) 预设中移除 `dynamic_circle_wave`，清理 [src/gesture_gcn/inference/recognizer.py](src/gesture_gcn/inference/recognizer.py) 中的画圈先验计算，并基于 11 类真实样本重训更新 [checkpoints/unified_gesture_gcn.pt](checkpoints/unified_gesture_gcn.pt)（24 帧短窗、含相对形状分支、22 轮准确率 `100.0%`）。
- **连续操作专项提速与防污染**：
  - 在 [src/gesture_gcn/inference/buffer.py](src/gesture_gcn/inference/buffer.py) 新增 `SlidingWindowBuffer.truncate(keep_last=3)`，并在 [src/gesture_gcn/web/app.py](src/gesture_gcn/web/app.py) 动态手势触发瞬间自动截断历史窗口并重置 EMA（同时保留回手抑制守卫），消除上一动作残影对连续操作的影响；
  - 将 [configs/default.yaml](configs/default.yaml) 滑动窗口由 32 帧缩减至 24 帧（~0.92s），[src/gesture_gcn/inference/recorder.py](src/gesture_gcn/inference/recorder.py) 自动重采样兼容旧录制数据；前端录制时长同步调整为 1.0 秒，默认防抖/冷却参数调整为 `hold_frames=3`、`cooldown_sec=0.55s`、`opposite_cooldown_sec=1.25s`。
- **相对形状分支与 Apple Silicon 推理加速**：
  - 在 [src/gesture_gcn/models/shape.py](src/gesture_gcn/models/shape.py) 中对逐帧轮廓/指尖软光栅化采用步长 4 时间下采样（计算量降低约 75%，扫掠轨迹仍保持全帧率）；
  - 在 [src/gesture_gcn/web/app.py](src/gesture_gcn/web/app.py) 中当 `device: "auto"` 检测到 Apple Silicon MPS 时，自动采用「训练走 MPS、实时推理走 CPU + TorchScript」分离策略，避免与浏览器 WebGL 争抢统一 GPU（实测单手推理 `3.06 ms`、双手 `5.79 ms`）。

### 2026-11-29 17:04 | `feat`: 新增浏览器后台防降频 Web Worker 定时器与一键画中画保活 (`2a5bd0e`)
- 在 [src/gesture_gcn/web/static/index.html](src/gesture_gcn/web/static/index.html) 中引入内联 `Blob` Web Worker 定时器驱动 `loopFrame`，绕开浏览器切后台或被 Keynote / PPT 窗口遮挡时将主线程 `setTimeout` 降频至 1 FPS 的限制，并在页面不可见时自动跳过可见骨架重绘以降低开销。
- 新增「画中画后台保活」按钮（兼容 Chrome/Edge 标准 `requestPictureInPicture` 与 Safari `webkitSetPresentationMode`），全屏放映 Keynote / PPT 时可通过悬浮小窗防止浏览器休眠摄像头解码器并实时确认手部入镜状态。
- 在 [tests/test_inference_and_web.py](tests/test_inference_and_web.py) 中补充前端后台保活控件与 Worker 定时器断言。

### 2026-11-29 16:58 | `fix`: 修复在线训练 500 报错吞异常、MPS 并发冲突及原子保存权重 (`0618f9c`)
- 在 [src/gesture_gcn/web/app.py](src/gesture_gcn/web/app.py) 中将编译与保存权重纳入 `/api/train` 统一 `try/except`，确保异常时必定释放 `running` 状态（避免后续 409 死锁）并返回标准 JSON 错误详情，同时在训练期间暂停 Apple Silicon MPS 实时推理以避免 Metal 多线程并发崩溃。
- 在 [src/gesture_gcn/inference/recognizer.py](src/gesture_gcn/inference/recognizer.py) 中将 `save_checkpoint` 改为先转移权重至 CPU 再通过临时文件原子替换写入，提升 MPS/跨平台保存稳定性。
- 在 [src/gesture_gcn/web/static/index.html](src/gesture_gcn/web/static/index.html) 中增强 `/api/train` 响应解析以兼容非 JSON 错误文本（不再出现 `Unexpected token 'I', "Internal S"... is not valid JSON`），并兼容训练期 `status: "training"` 暂停回包。

---

## 2026-11-27

### 2026-11-27 20:30 | `docs`: 将 README 目录说明升级为可点击的文件与目录功能速查表
- 将 [README.md](README.md) 原纯文本目录树替换为「核心目录」与「一键启动与项目文件」两张带直达链接的功能速查表，完整覆盖 `checkpoints/`、`configs/`、`src/gesture_gcn/`、`scripts/`、`tests/` 及跨平台启动脚本与文档说明。

### 2026-11-27 20:13 | `docs`: 在 README 顶部新增显眼的更新日志跳转按钮与提示入口
- 在 [README.md](README.md) 顶部标题下方新增醒目的 `CHANGELOG.md` 徽章按钮与 GitHub `[!TIP]` 高亮跳转入口，并在目录结构中补充 `CHANGELOG.md` 说明。

### 2026-11-27 20:11 | `feat`: 默认启用相对形状分支并更新 12 类真实手势预训练权重
- 将 [configs/default.yaml](configs/default.yaml) 中的 `use_shape_branch` 调整为默认 `true`（保留 `ModelConfig` 默认回退 `false` 以确保历史旧权重向后兼容），同步更新 [tests/test_inference_and_web.py](tests/test_inference_and_web.py) 对应默认状态断言。
- 基于 12 类真实录制手势样本启用 `RelativeShapeBranch` 重新训练（22 轮，训练集准确率 `100.00%`，参数量 `0.332M`）并更新默认权重 [checkpoints/unified_gesture_gcn.pt](checkpoints/unified_gesture_gcn.pt)（约 `1.34 MB`），启动 Web Studio 后默认即开启「启用相对形状分支检测」。

### 2026-11-27 20:01 | `feat`: 新增手势区域相对形状分支、网页端开关与实时训练可视进度条
- 新增 [src/gesture_gcn/models/shape.py](src/gesture_gcn/models/shape.py) 实现 `RelativeShapeBranch`：基于窗口归一化骨架提取 4 通道局部 `8×8` 高斯软光栅网格（手部轮廓占据、指尖轮廓、扫掠轨迹密度、带时间先后的 MHI 运动历史网格）与 21 维相对几何描述子（兼顾轴对齐宽高比/有向位移与旋转不变 2D PCA 细长度、刚性掌骨尺度归一化指尖展开度与分散度、环形空心度及有向绕转角），通过样本自适应残差门控融合进 `UnifiedGestureGCN`，完整支持 TorchScript 动态 Batch 编译与旧权重向后兼容。
- 在 [src/gesture_gcn/config.py](src/gesture_gcn/config.py) 与 [configs/default.yaml](configs/default.yaml) 中新增 `use_shape_branch`（默认 `false`）和 `shape_grid_size` 配置开关，并在 [src/gesture_gcn/models/network.py](src/gesture_gcn/models/network.py) 接入分支装配。
- 在 [src/gesture_gcn/engine/trainer.py](src/gesture_gcn/engine/trainer.py)、[src/gesture_gcn/inference/recorder.py](src/gesture_gcn/inference/recorder.py) 与 [src/gesture_gcn/web/app.py](src/gesture_gcn/web/app.py) 中新增 Epoch 级进度回调、`GET /api/train/progress` 实时训练进度接口，以及 `POST /api/train` 的 `use_shape_branch` 动态训练参数与 `/api/status` 状态透出。
- 在 Web Studio 前端 [src/gesture_gcn/web/static/index.html](src/gesture_gcn/web/static/index.html) 新增「启用相对形状分支检测」开关、状态提示与实时可视训练进度条（展示阶段、当前轮次、准确率、Loss、耗时与流光动画）。
- 在 [tests/test_modules.py](tests/test_modules.py) 与 [tests/test_inference_and_web.py](tests/test_inference_and_web.py) 补充时间方向性、45° 旋转不变性、SHREC-22、TorchScript 编译与 Web 训练开关/进度接口端到端测试（全量 17 项通过）。

### 2026-11-27 18:54 | `chore`: 更新 12 类真实手势预训练权重 checkpoints/unified_gesture_gcn.pt
- 更新默认模型权重 [checkpoints/unified_gesture_gcn.pt](checkpoints/unified_gesture_gcn.pt)（约 1.2 MB，9 通道 Joint+Bone+Velocity、32 帧窗口），包含在 macOS 环境下新训练的 12 类完整静态+动态手势（`static_open_palm`、`static_fist`、`static_ok_pinch`、`static_peace`、`dynamic_swipe_left/right/up/down`、`dynamic_push`、`dynamic_pull`、`dynamic_grab_close`、`dynamic_circle_wave`）。

### 2026-11-27 18:43 | `docs`: 新增项目功能更新日志并在 AGENT.md 中补充日志维护规范 (`6bcf443`)
- 新增根目录 [CHANGELOG.md](CHANGELOG.md)，完整回溯并记录项目自首个版本以来的全部功能演进与修复历史。
- 更新 [AGENT.md](AGENT.md) 第 6.1 节与第 8 节，明确要求每次 `git commit` 以及上传（`git push`）到 GitHub 时，必须同步将改动时间与具体内容写入 `CHANGELOG.md` 并一并提交。

### 2026-11-27 18:38 | `fix`: 为画圈挥动增加 2D 轨迹绕转几何先验以消除过渡动作误判 (`16c04ab`)
- 在 `GestureRecognizer._apply_kinematic_prior` 中基于掌心 2D 轨迹计算 X/Y 双向跨度、纵横比、路径曲折度（路程/净位移）以及绕轨迹质心的累计有向转角与绕转一致性。
- 仅当满足真实画圈几何特征（双向跨度 `>= 0.065`、纵横比 `>= 0.32`、总路程 `>= 0.24`、曲折度 `>= 1.65`、累计净转角 `>= 200°` 且绕转一致性 `>= 0.55`）时才放行 `dynamic_circle_wave`，否则乘以 `0.08` 抑制，并在挥手回手保护期内额外收紧。
- 检测到真实完整画圈时反向抑制四向直线滑动（`×0.20`），防止画圈过程误触发翻页。
- 补充斜向抬手抑制与完整 360° 画圈放行的单元测试。

### 2026-11-27 18:18 | `fix`: 接入 BlazeFace 人脸区域过滤并加固几何/轨迹防人脸误检机制 (`4bcfbb3`)
- 集成轻量级 MediaPipe `FaceDetector`（`blaze_face_short_range.tflite`，约 230 KB，每 8 帧 CPU 节流检测），前端新增默认开启的「防人脸误检」开关，拦截凭空生成在人脸/下巴/颈部区域的误检，同时允许脸外已确认的真手平滑经过脸部前方。
- 提高 `HandLandmarker` 初始检测与存在置信度阈值（`0.78/0.74`，高精度档 `0.82/0.78`），抑制肤色区域误触发。
- 修复单手离开后大半径轨迹（`0.58`）导致人脸误检劫持放宽阈值的问题，引入紧邻半径（`0.22`）与画幅宽高比校正的掌骨/指节弧几何校验。
- 同步更新 `scripts/download_assets.py`、`start_web.sh`、`AGENT.md` 与单元测试。

### 2026-11-27 18:04 | `fix`: 统一新旧 MediaPipe 左右手输出语义并修复默认左右手颠倒问题 (`38bc408`)
- 新版 `@mediapipe/tasks-vision` `HandLandmarker` 内部已将标签映射反转为 `0=Right / 1=Left`，在未镜像原始帧上直接输出真实解剖学左右手，取消前端 `swapHands` 默认勾选。
- 在旧版 `@mediapipe/hands` 回退回调中统一翻转 `multiHandedness` 标签，确保新旧引擎在 macOS 与 Windows 上左右手语义完全一致。
- 迁移 `localStorage` 键名至 `swapHandsV2` 并清理旧键，避免旧缓存残留导致左右依旧颠倒。
- 补充前端左右手默认配置与回退归一化单元测试。

### 2026-11-27 17:36 | `feat`: 将默认训练权重 unified_gesture_gcn.pt 纳入仓库以便跨平台开箱即用 (`5cf546f`)
- 更新 `.gitignore` 放行 `checkpoints/unified_gesture_gcn.pt`（约 1.15 MB），其余临时权重与 `data/` 仍保持忽略。
- 提交已训练好的 12 类真实手势模型权重，解决迁移到 macOS / 新设备时因缺少权重回退合成模型导致识别异常的问题。
- 同步更新 `AGENT.md` 说明默认权重跟踪规则。

### 2026-11-27 00:15 | `feat`: 升级 HandLandmarker 并增加暗光自适应提亮增强与中文提交规范 (`eb557ce`)
- 升级 `scripts/download_assets.py`，支持下载新版 `@mediapipe/tasks-vision` 运行时与 `hand_landmarker.task` 至本地离线目录。
- 前端检测引擎优先启用新版 `HandLandmarker`（WebGL GPU 加速，支持 CPU 与旧版 `@mediapipe/hands` 自动回退），提升手背/侧手/遮挡精度。
- 在离屏推理画布加入自适应手部区域测光与暗部/逆光提亮对比度增强开关，不改变可见预览画面。
- 后端 `app.py` 显式注册 `.mjs` 与 `.wasm` 的 MIME 类型以兼容 ES 模块加载。
- 在 `AGENT.md` 中补充每次改动验收通过后用中文 `git commit` 的协作规范。

### 2026-11-27 00:06 | `feat`: 新增跨平台手势控电脑扩展、macOS 适配与 AGENT 部署指南 (`943eb03`)
- 新增解耦手势事件引擎（`/ws/events`）、连续帧防抖、冷却、左手张掌安全锁与挥手回手抑制。
- 适配 Windows（Win32 `SendInput`）与 macOS（CoreGraphics `CGEventPost` + `osascript`）双平台电脑操控客户端（`scripts/pc_controller.py` + `configs/pc_control.yaml`）。
- 新增 Apple Silicon MPS 设备支持及 macOS/Linux 一键启动脚本（`start_web.sh`、`start_pc_controller.sh`）。
- 新增 `AGENT.md` 自动化部署验收指南并补充单元测试。

---

## 2026-11-25

### 2026-11-25 23:42 | `perf`: 双手识别加速（TorchScript、Batch=2 合并推理与自适应 26 FPS 循环） (`0c874f5`)
- 将模型中的 `einsum` 替换为直接矩阵乘法并优化静态拓扑广播（零精度损失）。
- 推理器启用 TorchScript `trace + optimize_for_inference`、`inference_mode`、CPU 4 线程限制、双手合并 `predict_batch (B=2)` 与自适应 EMA 平滑（双手推理延迟由 `19.93ms` 降至 `8.44ms`，提速 `2.36x`）。
- 后端 `/ws/predict` 新增双手打包协议并保持单手协议向后兼容；前端合并双手单帧请求，目标帧率提升至 ~26 FPS。

### 2026-11-25 23:19 | `feat`: 新增双手独立识别面板与全中文界面 (`38d8d93`)
- 后端 `/ws/predict` 为左右手分别维护独立的滑动窗口缓冲与 EMA 平滑状态，共享同一模型权重。
- 前端新增左右手并排实时识别窗口、中文化手势名称映射（`LABEL_ZH`）、分色骨架渲染与镜像文字修正、高精度/交换左右开关，以及 Windows 一键启动脚本 `start_web.bat`。

---

## 2026-11-23

### 2026-11-23 20:59 | `feat`: 首个版本发布——统一静+动态手势识别 GCN 框架与实时 Web Studio (`ab1ed60`)
- 实现融合 DA-GCN（ARU/DRU/CTF）、DSTSA-GCN（分组静态拓扑 + MS-TCN）与 DRE（动态范围嵌入）的 `UnifiedGestureGCN` 核心网络与训练/评估引擎。
- 提供 FastAPI + WebSocket 实时摄像头识别与在线录制训练 Web Studio、本地 MediaPipe 静态资源下载脚本、合成基准 Demo、Docker 一键部署及全套自动化测试。
