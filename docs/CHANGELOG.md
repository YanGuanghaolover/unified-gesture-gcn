# 项目功能更新日志（CHANGELOG）

本文件按时间倒序（最新在前）记录 `unified-gesture-gcn` 项目的每次功能迭代、Bug 修复、性能优化与文档变更。

> **维护规范**：每次执行 `git commit` 以及上传（`git push`）到 GitHub 前，必须将本次改动的时间与核心内容写入本文件并一并提交（详见 `AGENT.md` 第 8 节）。

---

## 2026-12-04

### 2026-12-04 16:30 | `fix`: 非握拳多指组合与点赞不再被误判为握拳（issue #8）
- **问题现象**：#7 落地后"仅伸食指"已能正确降级为无动作，但伸出食指以外的任意组合（单伸无名指 / 小拇指 / 中指、食+小拇指、食+中+无名指、中+无名指）仍被判为 `static_fist` 并触发误控；点赞（竖拇指、四指收拢）同样被判握拳。
- **根因**：`_is_single_point_pose` 是白名单式判据，只认"仅食指伸出"；`is_fist_pose` 名义上是四指上限、实际只有 `r_idx` 一条被检查；命中后还会被 ×1.35 / ×3.0 放大，并叠加 0.18 兜底地板，压制形同虚设；fist 被压下后 `dynamic_grab_close` 会在静止窗口顶替（幻影抓握换标重演）。整套姿态判据里没有"这根手指到底伸直没有"的单一事实来源。
- **统一伸直判据（两轨取高者）**（[src/gesture_gcn/inference/recognizer.py](src/gesture_gcn/inference/recognizer.py)）：
  - 距离轨：`r_f = 指尖到腕距离 ÷ 掌长 ≥ 1.45`；
  - 骨骼轨：`s_f = dist(MCP, TIP) ÷ (|MCP-PIP| + |PIP-DIP| + |DIP-TIP|) ≥ 0.85`，由原 `_apply_kinematic_prior` 内嵌的 `_finger_straightness` 抽为模块级 `_bone_straightness()` 并扩展到四指；侧位/手背视角下伸直手指因透视被距离轨漏掉时由骨骼轨补上，链退化（`path < 0.25×掌长` 或 PIP 全零）返回 None 按"不伸直"处理。
  - 新增 `FINGER_CHAINS` 与 `_is_finger_extended()`，新增 `_is_nonfist_pose()`：**任意一根**手指伸直即判非握拳组合——这是从"特定手指"升级为"任意手指"的核心。
  - `_is_single_point_pose` 改写：食指走统一判据（保留 `single_point_min_index_ratio=1.45` 独立标定），其余三指须"距离 ≤ 1.30 且统一判据不伸直"，去掉 `tip_gap ≥ 1.00` 硬门槛（食指沿中指根部下指时天然很小）。
- **拇指三重门（点赞修复）**：`_is_nonfist_pose` 追加 `_is_thumb_extended()`，三道门全过才算拇指竖起，每道门都有对抗性握拳样本承重——伸直度门 `s_thumb ≥ 0.85`（拦"拇指搭在指背上"的握拳）、方向门 `|thumb_axis_cos| ≥ 0.82`（拦"拇指沿指侧伸展"的放松握拳，cos≈0.67）、净空门 `thumb_tip_clearance ≥ 0.38`（拦"拇指贴着伸直食指"的握拳）。新增 `THUMB_CHAIN=(1,2,3,4)` 与 `_thumb_geometry()`，与四指几何共享同一实现。
- **六处拦截**：`is_fist_pose` 追加 `and not is_nonfist_pose`；`static_fist` 分支命中非握拳组合压 ×0.04 且不进入 ×1.35/×3.0 加权；`dynamic_grab_close` 改为 `is_peace_pose or (max_close_drop < 0.14 and (motion_energy < 0.030 or is_nonfist_pose))` → ×0.04；其余静态标签（peace / open_palm / ok_pinch）在自身几何判据未命中时同样 ×0.04（乘法保序，`static_idle` 除外——它正是非握拳组合的正确出口）；兜底地板追加 `and not is_nonfist_pose`；OOD 安全网：静态 top-1 为 `static_fist` 且命中非握拳组合 → 直接输出 `static_idle`，不硬猜第二名。
- **参数化**：`__init__` 新增 5 个阈值（`nonfist_min_ratio=1.45`、`nonfist_min_straightness=0.85`、`nonfist_fist_weight=0.04`、`thumb_min_tip_clearance=0.38`、`thumb_axis_min_cos=0.82`），`from_checkpoint` 不传新参保持兼容；两个探针的 `make_stub()` 同步补齐字段。
- **验收**：6 类多指组合各 40 组 → 6×40/40 全部 `static_idle`；合成点赞 40 组 → 40/40 `static_idle`；对抗拇指握拳两类各 30 组 → 30/30 仍判 `static_fist`；真握拳 30/30、剪刀手 30/30、OK 捏合 30/30、单指 50/50 零退化；滑动回归矩阵 576/576 全过；`pytest tests/test_inference_and_web.py -q` 10 passed。
- **实施中的两个坑**：`static_idle` 若一并 ×0.04 会让四静态标签塌到同权（归一化后 0.25/0.25/0.25/0.25），必须保持全权；探针 curl 模板若把 PIP 也折向掌心会造出 `chord/path ≈ 0.96` 的假弯曲，导致真握拳被骨骼轨误判为伸直（4/30 被降级），修正为"PIP 保持原位、只折 DIP/TIP"后恢复 30/30。
- **未做**：真人摄像头手测（本环境无摄像头）、第 12 类组合手势的真实训练数据（P1）、开放集识别与逐指伸展度显式特征（P2）。

### 2026-12-04 12:30 | `fix`: 远距离手势识别彻底修复（候选定位链路从未生效 + ROI 推理图永久失效）
- **问题现象**：用户反馈"一旦距离过远就识别不到手势了，甚至连手都识别不到了"。上一轮引入的"肤色/运动候选定位 + 紧裁放大"方案**在代码层面从未真正运行过**，因此远距离识别没有任何改善。

- **根因 1（致命）**：`findSkinBlobs()` 与 `findMotionPeaks()` 中 `const workH = Math.max(1, Math.round(workH * srcH / srcW));` —— `workH` 在**自身初始化器**中被引用，触发 JavaScript 暂时性死区（TDZ）`ReferenceError`。该异常被上层 `catch (_) {}` **静默吞掉**，导致整套候选定位链路每次调用都直接失败。
  - 修复：改用 `srcW` 计算 `workH`。
  - 验证：修复后肤色块定位中心误差 < 1%（真值 cx=0.497 / 实测 cx=0.497），手占画面 3% 时仍能定位到 32px 宽的连通块。

- **根因 2（致命）**：ROI 实例使用 `runningMode: "VIDEO"`，而 MediaPipe VIDEO 模式有两个致命约束：
  1. **时间戳必须严格递增**——同一候选要多尺度试探（`probeCandidate` 试 3 尺度 × 最多 5 候选）极易复用同一 `ts`，触发 `Packet timestamp mismatch`，**使整个推理图永久失效**；
  2. **按图像相似度做帧去重**——相邻 ROI 裁剪图高度相似，被判为"同一帧"直接跳过，精修静默失效。
  - 修复：ROI 实例改为**无状态 `runningMode: "IMAGE"`**。ROI 探测本质是"对已知位置的裁剪图做一次独立分类"，不需要时序跟踪，从根上消除这两类问题；同时 `detectInRoi()` 改用 `detect()` 调用，检出阈值放宽到 `0.35/0.30/0.30`。主检测实例仍保留 `VIDEO` 模式以利用时序跟踪稳定关键点。

- **根因 3**：运动检测**从未把当前帧写回"上一帧"缓存**（`motionPrevCanvas` 只在初始化时写过一次），导致 `prev` 永远是第一帧，运动峰值完全失去意义。
  - 修复：在 `findMotionPeaks()` 末尾回写 `motionPrevCanvas`。

- **根因 4**：运动检测阈值 `thr = mean * 2.5` **没有绝对下限**。静止画面时 `mean = 0` → `thr = 0` → 每个像素都是"局部极大"，一次性吐出 **13904** 个假峰，把后续所有探测预算耗在噪声上。
  - 修复：`thr = Math.max(mean * 2.5, 12)`，并增加贪心 NMS（半径 8）把连续变化区域压成单个峰。

- **根因 5**：NMS 的贪心循环**在达到 `peaksLimit` 时提前退出**。手移动时"旧手位置"与"新手位置"两块区域差值强度**完全相等**，排序时旧位置（像素索引小）排在前面，一旦达到上限就提前退出，真正的新手位置永远拿不到候选（表现为"手一动就跟丢"）。
  - 修复：先做完整 NMS，最后再按强度截断。

- **根因 6**：`isPlausibleHand()` 的 `relaxed` 分支 `minPalmLen = 0.020` / `minSpan = 0.014`。实测远距离手掌长可低至 **0.0154**、包围盒宽 **0.0161**，被**二次丢弃**——表现为"定位器明明命中了，但界面上就是没有手"。
  - 修复：`relaxed` 下限放宽至 `0.004`（ROI 候选的手掌几何已被 MediaPipe 在放大图上验证过，尺寸下限只用于剔除完全坍缩的噪声）。

- **根因 7**：新入场的手需**连续 3 帧**（`HAND_CONFIRM_FRAMES`）才确认。远距离手的检出天然是间断性的，永远凑不满 3 帧 → 识别不到。
  - 修复：`roiFlag`（ROI 独立验证过的候选）随候选传入 `resolveHandAssignments`，`onHandResults` 中 ROI 确认的候选**跳过 3 帧门槛**，1 帧即生效。

- **根因 8**：候选合并缺失——肤色块与运动峰经常指向同一个手，未去重导致同一只手占用 2~3 个候选名额，把有限探测预算浪费在一处。
  - 修复：`scanGridForHand()` 增加空间重叠合并（肤色候选优先，因其带尺寸信息）。

- **新能力 · 第 5 级滑动窗口扫描**（`slideWindowScan()`）：
  - **实测数据**（1280×720 合成帧，手宽占画面宽度比例）：

    | 手占比 | 手像素宽 | 整帧检测 | 192px 滑窗 | 肤色定位+紧裁 |
    |---|---|---|---|---|
    | 40% | 512px | HIT | MISS | HIT |
    | 8% | 102px | HIT | HIT | HIT |
    | 5% | 64px | MISS | HIT | HIT |
    | 3% | 38px | MISS | HIT | HIT |
    | 2% | 26px | MISS | HIT | HIT |

  - **原理**：MediaPipe 手掌检测器把输入缩放到 ~192px 宽，检出条件是"手宽 / 输入画布宽 ≥ 5%~6%"。整帧 1280 宽需 173px 宽的手；而切成 **192px 小窗**送进去，同样的手只需 **26px** 即可检出——**检出下限压低 6.6 倍**。
  - **与旧 3×3 网格的本质区别**：旧网格把画面切成 9 个 426px 大块，手在块内相对比例几乎不变，且手在格线上会被切成两半（命中率 1/25）；本实现用 **192px 小窗 + 96px 步长（50% 重叠）**，既提升相对比例又避免边界截断，实测 5 档全部 HIT。
  - **性能**：单窗推理 ~4ms；每帧只扫 1 行（8 窗）摊销开销，8 帧扫完全图，冷启动延迟 ~130ms。

- **摄像头采集分辨率**：`requestCameraStream()` 从固定 640×480 改为**优先请求 1280×720**（依次降级 960×540 → 640×480 → 默认）。手越远其绝对像素数越少，采集分辨率越高，同距离下紧裁放大能恢复的细节越多，检出下限越低。

- **肤色块过滤**：新增尺寸上限（宽/高 ≤ 0.55），剔除"脸部/裸露手臂"形成的巨大肤色块，避免其占满候选预算导致真正的小手排不上队。

- **端到端实测**（真实手部照片，完整走 `findSkinBlobs → 紧裁放大 → HandLandmarker → isPlausibleHand`）：

  | 手占画面宽度 | 手像素宽 | 整帧检测 | 候选定位 | 紧裁检出 | 手掌长 | `isPlausibleHand(relaxed)` |
  |---|---|---|---|---|---|---|
  | 40% | 512px | HIT | 1 块 | HIT | 0.2823 | PASS |
  | 8% | 102px | HIT | 1 块 | HIT | 0.0519 | PASS |
  | 5% | 64px | MISS | 1 块 | HIT | 0.0353 | PASS |
  | 3% | 38px | MISS | 1 块 | HIT | 0.0215 | PASS |
  | 2% | 26px | MISS | 1 块 | HIT | 0.0154 | PASS |

  **结论**：手占画面宽度低至 **2%（26px）** 仍可被完整检出并通过几何过滤，而整帧检测在 5% 以下即失效。

- **文件**：[src/gesture_gcn/web/static/index.html](src/gesture_gcn/web/static/index.html)

### 2026-12-04 10:05 | `feat`: 手部 ROI 二次放大（远距离手势识别增强）
- **问题定位**：前端视频循环把摄像头画面统一缩放到 `MAX_PROC_WIDTH_FAST=320` / `MAX_PROC_WIDTH_HQ=480` 再送入 MediaPipe。手在画面中占比过小（远距离）时，缩放后仅剩十几像素，导致 `HandLandmarker` 直接漏检或关键点剧烈抖动，表现为"远处完全识别不到"。同时前端 `isPlausibleHand()` 的手掌尺寸下限（`palmLen < 0.048`）会把远处小手直接过滤掉。
- **ROI 二次放大机制**（[src/gesture_gcn/web/static/index.html](src/gesture_gcn/web/static/index.html)）：
  - 新增 `handBoundingBox()` / `palmAspectRatio()` / `remapLandmarksToFullFrame()` / `detectInRoi()` / `refineHandWithRoi()` / `applyRoiRefinement()` / `searchHandInTrackedRoi()` 共 7 个辅助函数，以及可复用的 `roiCanvas` 离屏画布。
  - **精修模式**：整帧检测到手后，若手掌长度/画面对角线 < `ROI_MAX_PALM_RATIO`(0.115)，围绕手框裁剪 `ROI_PAD_FACTOR`(1.85) 倍的 ROI，放大到 `ROI_TARGET_PX`(480px) 后再跑一次 `HandLandmarker`，取与原手位置最接近的那只（避免双手同框时张冠李戴），最后把 ROI 内归一化坐标反变换回整帧坐标系。
  - **追踪式 ROI 搜索**：整帧完全漏检时，沿用上一帧手位框在 ROI 内继续搜索（`ROI_TRACK_MAX_AGE_MS=900`），打破"检不到 → 无 ROI → 永远检不到"的死锁，让极远处的手也能持续被跟住。
  - **坐标契约不变**：ROI 内关键点经 `remapLandmarksToFullFrame()` 反变换回整帧归一化坐标（`full_x = roi_x0 + roi_x * roiW`，z 按放大倍数还原），后端 WebSocket 协议与模型输入格式完全无需改动。
- **配套修复与健壮性**：
  - **MediaPipe 时间戳冲突修复**（关键 Bug）：`detectForVideo` 要求所有输入帧时间戳严格递增，原实现中 ROI 复检使用 `ts+1`/`ts+2` 但未同步 `lastVideoTs`，导致下一帧整帧检测时间戳与 ROI 复检重复，抛出 `Packet timestamp mismatch` 并使整个推理图永久失效。新增 `nextMpegTs()` 统一分配全局单调递增时间戳，整帧检测与 ROI 复检共用同一条序列。
  - **推理图自愈**：ROI 精修或整帧检测抛错时标记 `handLandmarkerNeedsRebuild`，下一帧自动重建 `HandLandmarker` 实例（新增可复用的 `createHandLandmarker()`），避免一次异常导致手部识别永久失效。
  - **阈值放宽**：`isPlausibleHand()` 新增 `relaxed` 参数，仅对来自 ROI 精修/追踪搜索的候选放宽手掌尺寸下限（0.048→0.020）、掌宽比与指节弧长约束；新入场的手仍保持严格阈值，防人脸/背景误检能力不变。
  - **质量校验**：ROI 精修结果需通过位置漂移校验（≤ROI 尺寸 35%）与手掌尺度一致性校验（相对偏差 ≤85%），否则丢弃并沿用整帧结果。
- **UI**：高级设置新增「手部 ROI 二次放大（远距离识别）」开关（默认开启，持久化至 `localStorage`），关闭时自动清空 ROI 追踪状态。
- **实测效果**（真实手部图像，320×240 处理画布）：手掌占比 0.048 / 0.038 时 ROI 精修成功，反变换后位置漂移仅 0.0007~0.0028、尺度一致；极远场景（整帧漏检）经追踪式 ROI 成功找回 21 个关键点。模型层面置信度对比：极远距离下 0.796 → **0.833**（+4.7%），中远距离 0.870 → **0.884**（+1.6%），分类结果保持一致。

---

## 2026-12-03

### 2026-12-03 23:32 | `chore`: 整理项目目录结构，归档文档、跨平台启动脚本与回归探针
- **文档归档至 `docs/`**：将根目录的 `AGENT.md`、`AGENT_DEPLOY.md`、`CHANGELOG.md`、`ROADMAP.md`、`UPDATES.md` 统一收归到 `docs/`，根目录仅保留 `README.md`。
- **启动脚本按系统分目录存放**：新建 `launchers/macos/`（存放 `start_web.sh`、`start_pc_controller.sh`、`start_overlay.sh`）与 `launchers/windows/`（存放 `start_web.bat`、`start_pc_controller.bat`、`start_overlay.bat`），并同步修正脚本内部定位项目根目录的相对路径（`../..` / `..\..`）。
- **探针、备份与单测同步**：将 `scripts/single_point_acceptance_probe.py`、`scripts/swipe_regression_probe.py` 移至 `scripts/probes/` 并修正模块导入路径；将旧版备份 `data/custom_gestures.bak_12cls.json` 归档至 `data/backups/`；同步更新 `README.md`、`docs/AGENT.md`、`docs/ROADMAP.md`、前端连接失败提示中的路径引用，并更新 `tests/test_inference_and_web.py` 中首页入口断言至 `/cases`。

### 2026-12-03 23:20 | `feat`: 统一「🔬 互动实验室」入口至案例共享平台（`/cases`）并同步全量文档
- 将 [src/gesture_gcn/web/static/index.html](src/gesture_gcn/web/static/index.html) 顶栏入口按钮更名为 `🔬 互动实验室 ↗` 并直接指向案例平台 `/cases`。
- 调整 [src/gesture_gcn/web/static/cases_hub.html](src/gesture_gcn/web/static/cases_hub.html) 顶栏标题为 `🔬 互动实验室 · 案例平台`，移除冗余直跳按钮，统一从平台卡片点击 `▶ 进入教学案例` 打开官方标杆或教师上传案例；在 [src/gesture_gcn/web/static/science_lab.html](src/gesture_gcn/web/static/science_lab.html) 顶栏提供 `← 返回互动实验室` 返回入口。

### 2026-12-03 23:19 | `feat`: 升级多角度手势录制、3D 视角数据增强、左右手镜像与录制方法指南 (`f73feab`)
- **3D 视角数据增强与可选左右手镜像**（[src/gesture_gcn/inference/recorder.py](src/gesture_gcn/inference/recorder.py)、[src/gesture_gcn/inference/custom_registry.py](src/gesture_gcn/inference/custom_registry.py)）：
  - 升级 `_augment_raw_sequence`：绕手部局部质心执行 **3D 偏航（Yaw ±22°）+ 俯仰（Pitch ±16°）+ 滚转（Roll ±10°）** 视角旋转，保留划动方向性的同时显著提升偏角与站位鲁棒性。
  - 新增 `mirror_raw_sequence` 与自定义手势 `mirror_hands` 配置（静态手势默认开启，动态手势默认关闭可手动切换），单手录制后自动水平镜像覆盖左右手。
  - 新增 `CustomGestureStore.add_multi_angle_clips()`，支持将 1 次连续慢转手腕录制自动切分为 4 个重叠视角片段（`num_slices=4`）。
- **多视角原型匹配升级**（[src/gesture_gcn/inference/recognizer.py](src/gesture_gcn/inference/recognizer.py)）：
  - `CustomPrototype` 将静态几何特征从单一均值升级为多视角集合 `sample_finger_profiles`（取最佳匹配视角得分），并在 `build_prototype` 中按需自动注入镜像样本，避免正/侧/背面视角互相平均糊掉。
- **Web Studio 多角度引导录制与自动方法提示**（[src/gesture_gcn/web/static/index.html](src/gesture_gcn/web/static/index.html)、[src/gesture_gcn/web/app.py](src/gesture_gcn/web/app.py)）：
  - **静态手势（6 秒慢转 · 自动切 4 视角）**：1 次录制 6 秒（每角度 1.5 秒），画面顶部正中显示醒目悬浮引导横幅 `.rec-guide-banner`（`正面 → 向左转 → 向右转 → 微倾/翻背`）；补录模式为 4 秒 2 视角。
  - **动态手势（3 条独立连录 · 防回手污染）**：自定义与内置 11 类校准页签均按动/静态自动切换录制模式，动态手势采用 3 次独立 1 秒录制 + 停顿回手 + 方向校验，避免回手动作污染方向样本。
  - **录制方法指南弹窗**：点击「✨ 自定义手势录入」或「🧪 内置 11 类校准」页签时自动弹出指南卡片，并在弹窗底部与「⚙️ 高级设置」提供双向同步的「不再自动弹出 / 立即查看指南」开关（持久化至 `localStorage`）。
  - 同步优化 [src/gesture_gcn/web/static/cases_hub.html](src/gesture_gcn/web/static/cases_hub.html) 与 [src/gesture_gcn/web/static/science_lab.html](src/gesture_gcn/web/static/science_lab.html) 导航入口文案，并在 [tests/test_custom_enrollment.py](tests/test_custom_enrollment.py) 新增 3D 视角增强、64 帧自动切 4 视角与左右手镜像原型识别端到端测试。

### 2026-12-03 20:59 | `feat`: 新增面向用户的自定义手势录入、双模式高精度识别与双端动作热绑定 (`06fae33`)
- **双模式识别架构（完整保留内置 11 类手势）**（[src/gesture_gcn/models/network.py](src/gesture_gcn/models/network.py)、[src/gesture_gcn/inference/recognizer.py](src/gesture_gcn/inference/recognizer.py)、[src/gesture_gcn/inference/recorder.py](src/gesture_gcn/inference/recorder.py)）：
  - **秒级原型匹配**：模型新增 `extract_embedding` / `forward_with_embedding`，识别器新增 `CustomPrototype` 融合推理（GCN 嵌入余弦相似度 + 6 维尺度无关手指几何特征 + 动静态运动能量门控），录完 0 秒激活且不覆盖原有 11 类手势。
  - **热启动增量融合训练**：新增 `CustomGestureStore.train_incremental()`，迁移预训练骨干与相对形状分支权重、直拷旧类分类头行、对新类执行原型权重印刻（Weight Imprinting），并与内置 11 类真实样本联合回放微调。
- **自定义手势注册表与双端热绑定**（[src/gesture_gcn/inference/custom_registry.py](src/gesture_gcn/inference/custom_registry.py)、[src/gesture_gcn/inference/actions.py](src/gesture_gcn/inference/actions.py)、[src/gesture_gcn/overlay/manager.py](src/gesture_gcn/overlay/manager.py)、[scripts/pc_controller.py](scripts/pc_controller.py)）：
  - 持久化至 `data/custom_gesture_registry.json`，保护内置 11 类 ID 不可覆盖；支持同时绑定 **电脑/PPT 动作（含自定义组合热键）** 与 **科学实验语义动作（`/ws/actions`）**，通过 `/ws/events` 内联 `pc_action` 实现免重启热生效，并在桌面圆形悬浮窗自动显示自定义中文名与功能简称。
  - 新增 `/api/custom-gestures` 全套 CRUD、样本采集与 `/api/custom-gestures/finetune` 接口，并在 Web Studio 右侧面板上线浅色主题适配的「✨ 自定义手势录入」与「🧪 内置 11 类校准」双页签界面及 [tests/test_custom_enrollment.py](tests/test_custom_enrollment.py) 单元测试。

### 2026-12-03 16:39 | `docs`: 沉淀 `science-teaching-case` AI 教学案例生成 Skill（`5fa6d29`）
- 新增 [.agents/skills/science-teaching-case/SKILL.md](.agents/skills/science-teaching-case/SKILL.md)、标准化插件协议 [references/case-plugin-spec.md](.agents/skills/science-teaching-case/references/case-plugin-spec.md)（`ScienceCase v1.0`）与开箱即用单文件模板 [examples/case-template.html](.agents/skills/science-teaching-case/examples/case-template.html)，沉淀离线 3D/2D 渲染、7 类语义手势映射、物理防卡死与零遮挡 UI 规范。

### 2026-12-03 16:36 | `feat`: 精修 3D 太阳系与水分子物理实验室并搭建教师案例共享上传平台（`45cd6b6`）
- **离线 3D 太阳系升级**（[src/gesture_gcn/web/static/science_lab.html](src/gesture_gcn/web/static/science_lab.html)、[src/gesture_gcn/web/static/vendor/three.min.js](src/gesture_gcn/web/static/vendor/three.min.js)）：本地离线打包 Three.js r149，构建真 3D 太阳系（程序化星球贴图、地球云层与菲涅尔大气光晕、土星卡西尼环缝、火星-木星小行星带、1800 颗 3D 星空及鼠标拖拽 3D 旋转视角）；地球特写新增恒定 23.5° 地轴倾斜、太阳平行光束及左下角联动 **☀️ 操场立竿见影** 与 **🌙 实时月相** 小窗。
- **水的三态物理与视觉精修**（[src/gesture_gcn/web/static/science_lab.html](src/gesture_gcn/web/static/science_lab.html)）：宏观烧杯补齐硼硅玻璃高光、50–200 mL 刻度、结冰体积膨胀约 9%、沸腾前气泡上升变小 vs 沸腾时由小变大涟漪与冷玻璃片液化滴落；微观水分子升级为固态六边形中空晶格与液/气态恒温器驱动弹性碰撞、热对流及逐步蒸发；新增 **📈 实时温度—时间曲线**、**🎯 课堂互动闯关**、**🔊 Web Audio 拟真音效** 与 **📺 投影纯净模式**（快捷键 `F`）。
- **教师科学案例共享与上传平台原型**（[src/gesture_gcn/web/case_store.py](src/gesture_gcn/web/case_store.py)、[src/gesture_gcn/web/app.py](src/gesture_gcn/web/app.py)、[src/gesture_gcn/web/static/cases_hub.html](src/gesture_gcn/web/static/cases_hub.html)）：新增 `GET /cases`（`/hub`）、`GET /cases/{case_id}`、`GET /api/cases`、`POST /api/cases/upload`、`DELETE /api/cases/{case_id}` 与 `GET /api/cases/prompt-template`，自动安全解析 `window.SCIENCE_CASE_MANIFEST` 并校验离线与手势 SDK 合规性；补充 [tests/test_cases_platform.py](tests/test_cases_platform.py) 5 项单测全绿。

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
