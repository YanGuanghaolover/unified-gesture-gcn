"""Tests for real-time inference buffer, recognizer checkpoint I/O, and FastAPI endpoints."""

from __future__ import annotations

from pathlib import Path

import torch
from fastapi.testclient import TestClient

from gesture_gcn.config import DataConfig, ModelConfig
from gesture_gcn.data.skeleton import get_skeleton_spec
from gesture_gcn.data.transforms import SkeletonPreprocessor
from gesture_gcn.inference.buffer import SlidingWindowBuffer
from gesture_gcn.inference.events import IDLE_LABELS, ControlConfig, GestureEventEngine
from gesture_gcn.inference.recognizer import GestureRecognizer, PredictionResult
from gesture_gcn.models.network import UnifiedGestureGCN
from gesture_gcn.web.app import create_app


def test_sliding_window_buffer_and_checkpoint(tmp_path: Path) -> None:
    buf = SlidingWindowBuffer(seq_len=16, num_joints=21)
    for _ in range(5):
        buf.push(torch.randn(21, 3))
    seq = buf.get_sequence()
    assert seq.shape == (3, 16, 21)
    buf.truncate(keep_last=3)
    assert len(buf) == 3

    spec = get_skeleton_spec("mediapipe_21")
    data_cfg = DataConfig(seq_len=16)
    model_cfg = ModelConfig(num_classes=4, channels=[32, 32], num_groups=4)
    pre = SkeletonPreprocessor(spec, use_bone_fusion=True)
    model = UnifiedGestureGCN(cfg=model_cfg, spec=spec, in_channels=pre.out_channels)
    labels = ["open", "fist", "swipe", "grab"]

    rec = GestureRecognizer(model, pre, labels, torch.device("cpu"))
    pred = rec.predict(seq)
    assert pred.label in labels
    assert 0.0 <= pred.confidence <= 1.0

    ckpt = rec.save_checkpoint(tmp_path / "test.pt", data_cfg)
    loaded, loaded_data_cfg = GestureRecognizer.from_checkpoint(ckpt, torch.device("cpu"))
    assert loaded.labels == labels
    assert loaded_data_cfg.seq_len == 16


def test_web_app_status_and_websocket(tmp_path: Path) -> None:
    app = create_app(
        checkpoint_path=tmp_path / "ckpt.pt",
        custom_store_path=tmp_path / "custom.json",
    )
    client = TestClient(app)

    res = client.get("/api/status")
    assert res.status_code == 200
    body = res.json()
    assert body["num_joints"] == 21
    assert len(body["labels"]) == 6
    assert body["use_shape_branch"] is True

    # Frontend handedness alignment: HandLandmarker outputs anatomical Left/Right on unmirrored frames,
    # so swapHands must default to unchecked and legacy @mediapipe/hands fallback must normalize labels.
    index_res = client.get("/")
    assert index_res.status_code == 200
    html = index_res.text
    assert '<input type="checkbox" id="swapHands" />' in html
    assert 'id="swapHands" checked' not in html
    assert 'label: h && h.label === "Left" ? "Right" : "Left"' in html
    assert '<input type="checkbox" id="antiFace" checked />' in html
    assert "blaze_face_short_range.tflite" in html
    assert 'id="useShapeBranch"' in html
    assert "启用相对形状分支检测" in html
    assert 'id="trainProgressWrap"' in html
    assert "/api/train/progress" in html
    assert 'id="btnPip"' in html
    assert "initBgTimerWorker" in html
    assert "combo_two_hand_zoom_in" in html
    assert "combo_two_hand_fist_palm" in html
    assert "drawTwoHandZoomOverlay" in html
    assert 'id="heroControlToggle"' in html
    assert "手势操控总开关" in html
    assert 'id="stagePauseBadge"' in html
    assert 'id="btnOverlay"' in html
    assert "圆形状态悬浮窗" in html
    assert 'id="overlayDisplayBar"' in html
    assert 'id="ovShowFunction"' in html
    assert 'id="ovShowGesture"' in html

    with client.websocket_connect("/ws/predict") as ws:
        frame = [[0.5, 0.5, 0.0] for _ in range(21)]
        ws.send_json({"landmarks": frame})
        out = ws.receive_json()
        assert "label" in out
        assert "motion_energy" in out
        assert "latency_ms" in out

        # Batched two-hand inference protocol
        ws.send_json({"hands": {"Left": frame, "Right": frame}})
        batched = ws.receive_json()
        assert "results" in batched
        assert set(batched["results"].keys()) == {"Left", "Right"}
        assert "label" in batched["results"]["Left"]
        assert "label" in batched["results"]["Right"]

    # Gesture catalog & control config APIs
    gestures_res = client.get("/api/gestures")
    assert gestures_res.status_code == 200
    preset_ids = {g["id"] for g in gestures_res.json()["presets"]}
    assert {"static_peace", "dynamic_swipe_up", "dynamic_swipe_down", "dynamic_push", "dynamic_pull"}.issubset(
        preset_ids
    )
    assert "dynamic_circle_wave" not in preset_ids

    cfg_res = client.post(
        "/api/control/config",
        json={
            "enabled": True,
            "confidence_threshold": 0.30,
            "hold_frames": 1,
            "cooldown_sec": 0.1,
            "require_left_lock": False,
            "lock_gesture": "static_open_palm",
        },
    )
    assert cfg_res.status_code == 200
    assert cfg_res.json()["hold_frames"] == 1

    # End-to-end decoupled event broadcast: /ws/predict -> /ws/events
    with client.websocket_connect("/ws/events") as ev_ws:
        hello = ev_ws.receive_json()
        assert hello["event"] == "connected"

        with client.websocket_connect("/ws/predict") as pred_ws:
            frame = [[0.5, 0.5, 0.0] for _ in range(21)]
            pred_ws.send_json({"hands": {"Right": frame}})
            pred_out = pred_ws.receive_json()
            assert pred_out["subscribers"] >= 1
            assert "triggered_event" in pred_out["results"]["Right"]

        ev = ev_ws.receive_json()
        assert ev["event"] == "gesture_triggered"
        assert ev["hand"] == "Right"

    # End-to-end training with relative shape branch toggle + live progress endpoint
    clip_a = [[[0.5 + 0.01 * i, 0.5, 0.0] for i in range(21)] for _ in range(8)]
    clip_b = [[[0.4 + 0.02 * t, 0.5, 0.0] for _ in range(21)] for t in range(8)]
    assert client.post("/api/samples", json={"label": "static_open_palm", "frames": clip_a}).status_code == 200
    assert client.post("/api/samples", json={"label": "dynamic_swipe_left", "frames": clip_b}).status_code == 200

    train_res = client.post("/api/train", json={"epochs": 4, "use_shape_branch": True})
    assert train_res.status_code == 200
    train_body = train_res.json()
    assert train_body["use_shape_branch"] is True
    assert set(train_body["labels"]) == {"static_open_palm", "dynamic_swipe_left"}

    prog_res = client.get("/api/train/progress")
    assert prog_res.status_code == 200
    prog_body = prog_res.json()
    assert prog_body["running"] is False
    assert prog_body["stage"] == "done"
    assert prog_body["progress"] == 1.0
    assert prog_body["use_shape_branch"] is True

    status_after = client.get("/api/status").json()
    assert status_after["use_shape_branch"] is True


def test_gesture_event_engine_debounce_cooldown_and_lock() -> None:
    engine = GestureEventEngine(
        ControlConfig(
            enabled=True,
            confidence_threshold=0.75,
            hold_frames=2,
            cooldown_sec=1.0,
            require_left_lock=False,
        )
    )
    push = PredictionResult("dynamic_push", 0.90, {"dynamic_push": 0.90}, 0.15, True, 5.0)
    peace = PredictionResult("static_peace", 0.90, {"static_peace": 0.90}, 0.02, False, 5.0)
    idle = PredictionResult("static_idle", 0.95, {"static_idle": 0.95}, 0.01, False, 5.0)

    # Needs 2 consecutive frames to fire
    assert engine.process("Right", push, now=10.0) is None
    ev1 = engine.process("Right", push, now=10.05)
    assert ev1 is not None and ev1["gesture"] == "dynamic_push"

    # Cooldown suppresses rapid re-trigger
    assert engine.process("Right", push, now=10.20) is None
    assert engine.process("Right", push, now=10.25) is None

    # After cooldown, dynamic gesture can fire again
    assert engine.process("Right", push, now=11.10) is None
    ev2 = engine.process("Right", push, now=11.15)
    assert ev2 is not None and ev2["gesture"] == "dynamic_push"

    # Static gesture latches until pose changes or idle
    assert engine.process("Right", peace, now=12.50) is None
    ev3 = engine.process("Right", peace, now=12.55)
    assert ev3 is not None and ev3["gesture"] == "static_peace"
    assert engine.process("Right", peace, now=15.00) is None
    assert engine.process("Right", peace, now=15.05) is None
    assert engine.process("Right", idle, now=15.10) is None
    assert engine.process("Right", peace, now=15.20) is None
    ev4 = engine.process("Right", peace, now=15.25)
    assert ev4 is not None and ev4["gesture"] == "static_peace"

    # Left-hand safety lock blocks Right until Left holds lock_gesture
    engine.update_config(
        ControlConfig(
            enabled=True,
            confidence_threshold=0.75,
            hold_frames=1,
            cooldown_sec=0.1,
            require_left_lock=True,
            lock_gesture="static_open_palm",
        )
    )
    engine.reset()
    palm = PredictionResult("static_open_palm", 0.92, {"static_open_palm": 0.92}, 0.02, False, 5.0)
    assert engine.process("Right", push, now=20.0) is None
    assert engine.process("Left", palm, now=20.1) is None
    ev5 = engine.process("Right", push, now=20.2)
    assert ev5 is not None and ev5["gesture"] == "dynamic_push"


def test_velocity_preprocessor_and_kinematic_prior() -> None:
    spec = get_skeleton_spec("mediapipe_21")
    pre = SkeletonPreprocessor(spec, use_bone_fusion=True, use_velocity=True)
    assert pre.out_channels == 9

    # Build an open-hand clip moving clearly to screen-right (raw x decreasing)
    seq = torch.zeros(3, 32, 21)
    # Wrist at x=0.7 -> 0.3, y=0.5; middle MCP at (wrist.x, wrist.y - 0.15); fingertips far from wrist
    xs = torch.linspace(0.7, 0.3, 32)
    for t in range(32):
        seq[0, t, :] = xs[t]
        seq[1, t, 0] = 0.5
        seq[1, t, 9] = 0.35
        for tip in (8, 12, 16, 20):
            seq[1, t, tip] = 0.15  # open ratio ~ 0.35 / 0.15 = 2.33

    feat, dr = pre(seq)
    assert feat.shape == (9, 32, 21)

    labels = [
        "dynamic_swipe_left",
        "dynamic_swipe_right",
        "dynamic_swipe_up",
        "dynamic_swipe_down",
        "dynamic_grab_close",
        "static_open_palm",
    ]
    model_cfg = ModelConfig(num_classes=len(labels), channels=[32, 32], num_groups=4)
    model = UnifiedGestureGCN(cfg=model_cfg, spec=spec, in_channels=9)
    rec = GestureRecognizer(model, pre, labels, torch.device("cpu"))

    uniform = torch.full((len(labels),), 1.0 / len(labels))
    refined = rec._apply_kinematic_prior(seq, uniform, float(dr.mean().item()))
    # Moving screen-right with wide-open fingers must prefer swipe_right over swipe_left and grab_close
    assert refined[1] > refined[0] * 4.0
    assert refined[1] > refined[4] * 4.0

    # Return-stroke suppression: immediately after swipe_right, returning left is damped,
    # and reset_smoothing(..., keep_swipe_guard=True) clears EMA while keeping return-stroke guard.
    rec._ema_by_hand["Right"] = uniform.clone()
    rec._swipe_guard["Right"] = ("dynamic_swipe_right", 100.0, 0)
    rec.reset_smoothing("Right", keep_swipe_guard=True)
    assert "Right" not in rec._ema_by_hand
    assert "Right" in rec._swipe_guard
    seq_left = seq.clone()
    seq_left[0] = torch.linspace(0.3, 0.7, 32).view(32, 1)
    refined_ret = rec._apply_kinematic_prior(seq_left, uniform, 0.18, hand="Right", now=100.5)
    assert refined_ret[0] < 0.20

    # Event engine opposite-direction cooldown blocks return-stroke left swipe, clears after brief pause
    ev_engine = GestureEventEngine(
        ControlConfig(
            enabled=True,
            confidence_threshold=0.75,
            hold_frames=1,
            cooldown_sec=0.5,
            opposite_cooldown_sec=1.6,
        )
    )
    sw_r = PredictionResult("dynamic_swipe_right", 0.90, {"dynamic_swipe_right": 0.90}, 0.16, True, 5.0)
    sw_l = PredictionResult("dynamic_swipe_left", 0.90, {"dynamic_swipe_left": 0.90}, 0.16, True, 5.0)
    still = PredictionResult("static_idle", 0.90, {"static_idle": 0.90}, 0.01, False, 5.0)
    assert ev_engine.process("Right", sw_r, now=50.0) is not None
    # At 50.8s (> cooldown_sec 0.5s, < opposite_cooldown_sec 1.6s), opposite return stroke is blocked
    assert ev_engine.process("Right", sw_l, now=50.8) is None
    # After 6 stationary frames (brief pause), intentional reverse swipe works immediately
    for i in range(6):
        ev_engine.process("Right", still, now=50.85 + 0.04 * i)
    ev_rev = ev_engine.process("Right", sw_l, now=51.2)
    assert ev_rev is not None and ev_rev["gesture"] == "dynamic_swipe_left"


def test_mps_device_config_and_cross_platform_controller() -> None:
    import importlib.util

    from gesture_gcn.config import ExperimentConfig
    from gesture_gcn.engine.trainer import resolve_device

    cfg = ExperimentConfig(device="mps")
    assert cfg.device == "mps"
    assert resolve_device("mps").type == "mps"
    assert resolve_device("cpu").type == "cpu"

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "pc_controller.py"
    spec = importlib.util.spec_from_file_location("pc_controller", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    mac_exec = mod.create_executor(platform_name="darwin", zoom_steps=2, dry_run=True)
    assert isinstance(mac_exec, mod.MacActionExecutor)
    assert "PageDown" in mac_exec.execute({"action": "ppt_next"})
    assert "Cmd+Return" in mac_exec.execute({"action": "ppt_toggle_show"})
    assert "Esc" in mac_exec.execute({"action": "ppt_toggle_show"})
    assert "Cmd+'+'" in mac_exec.execute({"action": "zoom_in"})
    assert "Cmd+'-'" in mac_exec.execute({"action": "zoom_out"})
    assert "Cmd+0" in mac_exec.execute({"action": "zoom_reset"})
    assert "音量 +" in mac_exec.execute({"action": "volume_up"})
    assert "cmd+alt+p" in mac_exec.execute({"action": "hotkey", "keys": ["cmd", "alt", "p"]})

    win_exec = mod.create_executor(platform_name="win32", zoom_steps=2, dry_run=True)
    assert isinstance(win_exec, mod.Win32ActionExecutor)
    assert "Shift+F5" in win_exec.execute({"action": "ppt_toggle_show"})
    assert "Esc" in win_exec.execute({"action": "ppt_toggle_show"})
    assert "Ctrl+滚轮上" in win_exec.execute({"action": "zoom_in"})


def test_static_finger_prior_and_fist_palm_x2_combo() -> None:
    import yaml

    spec = get_skeleton_spec("mediapipe_21")
    pre = SkeletonPreprocessor(spec, use_bone_fusion=True, use_velocity=True)
    labels = ["static_fist", "static_open_palm", "static_ok_pinch", "static_peace"]
    model_cfg = ModelConfig(num_classes=len(labels), channels=[32, 32], num_groups=4)
    model = UnifiedGestureGCN(cfg=model_cfg, spec=spec, in_channels=9)
    rec = GestureRecognizer(model, pre, labels, torch.device("cpu"))
    uniform = torch.full((len(labels),), 1.0 / len(labels))

    def make_pose(
        thumb_xy: tuple[float, float],
        idx_xy: tuple[float, float],
        other3_xy: tuple[float, float],
    ) -> torch.Tensor:
        seq = torch.zeros(3, 24, 21)
        # Wrist at (0.5, 0.7), middle MCP at (0.5, 0.5) => palm_scale = 0.2
        seq[0, :, 0] = 0.5
        seq[1, :, 0] = 0.7
        seq[0, :, 9] = 0.5
        seq[1, :, 9] = 0.5
        seq[0, :, 5] = 0.42
        seq[1, :, 5] = 0.5
        seq[0, :, 17] = 0.58
        seq[1, :, 17] = 0.5
        seq[0, :, 4], seq[1, :, 4] = thumb_xy
        seq[0, :, 8], seq[1, :, 8] = idx_xy
        for tip in (12, 16, 20):
            seq[0, :, tip], seq[1, :, tip] = other3_xy
        return seq

    # 1. Fist: all fingertips curled close to wrist (r ~ 0.75) -> must crush ok_pinch and open_palm
    seq_fist = make_pose((0.52, 0.56), (0.50, 0.55), (0.50, 0.56))
    p_fist = rec._apply_kinematic_prior(seq_fist, uniform, 0.02)
    assert p_fist[0] > p_fist[2] * 8.0
    assert p_fist[0] > p_fist[1] * 8.0

    # 2. Half-open transition (all 4 fingers partially open at r ~ 1.25) -> must NOT look like ok_pinch
    seq_mid = make_pose((0.51, 0.46), (0.50, 0.45), (0.50, 0.45))
    p_mid = rec._apply_kinematic_prior(seq_mid, uniform, 0.04)
    assert p_mid[2] < 0.08

    # 3. Open palm: all 4 fingertips extended (r ~ 1.75), thumb wide apart -> must crush both ok_pinch and peace
    seq_palm = make_pose((0.36, 0.42), (0.50, 0.35), (0.50, 0.35))
    p_palm = rec._apply_kinematic_prior(seq_palm, uniform, 0.02)
    assert p_palm[1] > p_palm[2] * 8.0
    assert p_palm[1] > p_palm[0] * 8.0
    assert p_palm[1] > p_palm[3] * 8.0

    # 3b. True peace: index+middle extended (r ~ 1.85), ring+pinky curled (r ~ 0.75) -> must prefer peace over open_palm
    seq_peace = make_pose((0.52, 0.56), (0.48, 0.33), (0.50, 0.55))
    # issue-07 P0: a genuine peace sign needs the two extended fingers clearly separated
    # (>= 0.45 palm gap, 14-75 deg). Glued fingers are no longer accepted as peace.
    seq_peace[0, :, 12], seq_peace[1, :, 12] = 0.69, 0.32  # middle extended + splayed
    p_peace = rec._apply_kinematic_prior(seq_peace, uniform, 0.02)
    assert p_peace[3] > p_peace[1] * 8.0
    assert p_peace[3] > p_peace[0] * 8.0

    # 4. True OK pinch: thumb+index close (pinch ~ 0.10), index lower (r=1.20), middle/ring/pinky extended (r=1.75)
    seq_ok = make_pose((0.50, 0.46), (0.52, 0.46), (0.50, 0.35))
    p_ok = rec._apply_kinematic_prior(seq_ok, uniform, 0.02)
    assert p_ok[2] > p_ok[0] * 4.0
    assert p_ok[2] > p_ok[1] * 8.0
    assert p_ok[2] > p_ok[3] * 8.0

    # 4b. In-place fist <-> open_palm with +/-25% palm scale wiggle must NOT be hijacked by push/pull
    labels_fp = ["static_fist", "static_open_palm", "dynamic_push", "dynamic_pull"]
    rec_fp = GestureRecognizer(
        UnifiedGestureGCN(
            cfg=ModelConfig(num_classes=len(labels_fp), channels=[32, 32], num_groups=4),
            spec=spec,
            in_channels=9,
        ),
        pre,
        labels_fp,
        torch.device("cpu"),
    )
    unif_fp = torch.full((len(labels_fp),), 1.0 / len(labels_fp))
    # Transition open palm -> fist where palm_scale shrinks by 22% (mimics metacarpal curl)
    seq_close = seq_palm.clone()
    seq_close[:, 12:, :] = seq_fist[:, 12:, :]
    seq_close[1, 12:, 9] = 0.7 - 0.156  # palm_scale 0.20 -> 0.156 (ds = -0.22)
    p_close = rec_fp._apply_kinematic_prior(seq_close, unif_fp, 0.14)
    assert p_close[0] > p_close[3] * 8.0  # static_fist beats dynamic_pull
    # Transition fist -> open palm where palm_scale re-expands by +25%
    seq_open = seq_fist.clone()
    seq_open[1, :12, 9] = 0.7 - 0.16  # palm_scale 0.16 -> 0.20 (ds = +0.25)
    seq_open[:, 12:, :] = seq_palm[:, 12:, :]
    p_open = rec_fp._apply_kinematic_prior(seq_open, unif_fp, 0.14)
    assert p_open[1] > p_open[2] * 8.0  # static_open_palm beats dynamic_push

    # 5. Single-hand fist <-> open_palm no longer fires zoom_reset (moved to two-hand fist->palm)
    engine = GestureEventEngine(
        ControlConfig(enabled=True, confidence_threshold=0.72, hold_frames=3, cooldown_sec=0.55)
    )
    fist_p = PredictionResult("static_fist", 0.85, {"static_fist": 0.85}, 0.03, False, 3.0)
    palm_p = PredictionResult("static_open_palm", 0.88, {"static_open_palm": 0.88}, 0.03, False, 3.0)
    single_fired: list[str] = []
    for t, p in [
        (10.00, fist_p),
        (10.04, fist_p),
        (10.30, palm_p),
        (10.34, palm_p),
        (10.65, fist_p),
        (10.69, fist_p),
        (11.00, palm_p),
        (11.04, palm_p),
    ]:
        ev = engine.process("Right", p, now=t)
        if ev is not None:
            single_fired.append(ev["gesture"])
    assert "combo_fist_palm_x2" not in single_fired

    # Verify pc_control.yaml binds two-hand zoom & two-hand fist->palm reset
    pc_cfg = yaml.safe_load(
        (Path(__file__).resolve().parents[1] / "configs" / "pc_control.yaml").read_text(encoding="utf-8")
    )
    assert pc_cfg["mappings"]["combo_two_hand_fist_palm"]["action"] == "zoom_reset"
    assert pc_cfg["mappings"]["combo_two_hand_zoom_in"]["action"] == "zoom_in"
    assert pc_cfg["mappings"]["combo_two_hand_zoom_out"]["action"] == "zoom_out"
    assert pc_cfg["zoom_steps"] == 1


def test_single_point_geometry_and_ood_fallback() -> None:
    """issue-07 P0: a lone extended index finger must not read as fist / peace / OK."""
    spec = get_skeleton_spec("mediapipe_21")
    pre = SkeletonPreprocessor(spec, use_bone_fusion=True, use_velocity=True)
    labels = ["static_fist", "static_open_palm", "static_ok_pinch", "static_peace"]
    model = UnifiedGestureGCN(
        cfg=ModelConfig(num_classes=len(labels), channels=[32, 32], num_groups=4),
        spec=spec,
        in_channels=9,
    )
    rec = GestureRecognizer(model, pre, labels, torch.device("cpu"))
    uniform = torch.full((len(labels),), 1.0 / len(labels))

    def make_pose(
        idx_tip: tuple[float, float],
        mid_tip: tuple[float, float],
        other_tip: tuple[float, float],
        thumb: tuple[float, float] = (0.52, 0.56),
    ) -> torch.Tensor:
        seq = torch.zeros(3, 24, 21)
        seq[0, :, 0], seq[1, :, 0] = 0.5, 0.7  # wrist
        seq[0, :, 9], seq[1, :, 9] = 0.5, 0.5  # middle MCP -> palm_scale = 0.2
        seq[0, :, 5], seq[1, :, 5] = 0.42, 0.5  # index MCP
        seq[0, :, 17], seq[1, :, 17] = 0.58, 0.5  # pinky MCP
        seq[0, :, 4], seq[1, :, 4] = thumb
        seq[0, :, 8], seq[1, :, 8] = idx_tip
        seq[0, :, 12], seq[1, :, 12] = mid_tip
        for tip in (16, 20):
            seq[0, :, tip], seq[1, :, tip] = other_tip
        return seq

    # 1. Single extended index (r_idx ~ 1.85), middle/ring/pinky curled (r ~ 0.70)
    seq_point = make_pose((0.50, 0.33), (0.50, 0.56), (0.50, 0.56))
    geo = rec._finger_geometry(seq_point)
    assert geo["r_idx"] > 1.45
    assert max(geo["r_mid"], geo["r_ring"], geo["r_pinky"]) <= 1.30
    assert geo["tip_gap"] >= 1.00
    assert geo["angle_deg"] >= 35.0
    assert rec._is_single_point_pose(geo) is True

    p_point = rec._apply_kinematic_prior(seq_point, uniform, 0.02)
    rec_off = GestureRecognizer(
        UnifiedGestureGCN(
            cfg=ModelConfig(num_classes=len(labels), channels=[32, 32], num_groups=4),
            spec=spec,
            in_channels=9,
        ),
        pre,
        labels,
        torch.device("cpu"),
        single_point_min_index_ratio=99.0,
    )
    p_off = rec_off._apply_kinematic_prior(seq_point, uniform, 0.02)
    assert p_point[0] < p_off[0] * 0.5
    assert p_point[3] < p_off[3] * 0.5
    assert p_point[2] < p_off[2]

    assert rec.predict(seq_point).label == "static_idle"
    assert "static_idle" in IDLE_LABELS

    # 2. Two fingers glued together is NOT a peace sign (tip gap ~ 0.21 palm),
    #    while both a relaxed V sign (~18 deg) and a wide V sign pass cleanly.
    seq_glued = make_pose((0.48, 0.33), (0.52, 0.32), (0.50, 0.55))
    assert rec._finger_geometry(seq_glued)["tip_gap"] < rec.peace_min_tip_gap
    p_glued = rec._apply_kinematic_prior(seq_glued, uniform, 0.02)
    seq_relaxed_v = make_pose((0.40, 0.33), (0.56, 0.32), (0.50, 0.55))
    p_relaxed_v = rec._apply_kinematic_prior(seq_relaxed_v, uniform, 0.02)
    seq_v = make_pose((0.48, 0.33), (0.69, 0.32), (0.50, 0.55))
    p_v = rec._apply_kinematic_prior(seq_v, uniform, 0.02)
    assert p_glued[3] < 0.25 < p_relaxed_v[3]
    assert p_glued[3] < 0.25 < p_v[3]

    # 3. Half-extended middle finger is NOT a single-point pose
    seq_half = make_pose((0.50, 0.33), (0.50, 0.42), (0.50, 0.56))
    assert rec._finger_geometry(seq_half)["r_mid"] > 1.30
    assert rec._is_single_point_pose(rec._finger_geometry(seq_half)) is False

    # 4. Without a pointing class in the taxonomy the window degrades to "no action"
    assert rec._single_point_fallback(seq_point) is True
    assert rec._single_point_fallback(seq_glued) is False
    rec_point = GestureRecognizer(
        UnifiedGestureGCN(
            cfg=ModelConfig(num_classes=len(labels), channels=[32, 32], num_groups=4),
            spec=spec,
            in_channels=9,
        ),
        pre,
        labels + ["static_point"],
        torch.device("cpu"),
    )
    assert rec_point._single_point_fallback(seq_point) is False

    # 5. OOD gate: flat, low-confidence softmax -> unknown; confident or genuine dynamic kept;
    #    stationary phantom dynamic_swipe -> rejected as OOD.
    flat = torch.full((len(labels),), 0.25)
    assert rec._is_unknown_pose(flat) is True
    confident = torch.tensor([0.70, 0.10, 0.10, 0.10])
    assert rec._is_unknown_pose(confident) is False
    dyn_labels = ["static_fist", "static_open_palm", "dynamic_swipe_up", "dynamic_pull"]
    rec_dyn = GestureRecognizer(
        UnifiedGestureGCN(
            cfg=ModelConfig(num_classes=len(dyn_labels), channels=[32, 32], num_groups=4),
            spec=spec,
            in_channels=9,
        ),
        pre,
        dyn_labels,
        torch.device("cpu"),
    )
    ambiguous_dyn = torch.tensor([0.10, 0.10, 0.40, 0.40])
    assert rec_dyn._is_unknown_pose(ambiguous_dyn) is True
    assert rec_dyn._is_ood_result(ambiguous_dyn) is False
    assert rec_dyn._is_ood_result(ambiguous_dyn, motion_energy=0.12) is False
    assert rec_dyn._is_ood_result(ambiguous_dyn, motion_energy=0.01) is True

    rec_plain = GestureRecognizer(
        UnifiedGestureGCN(
            cfg=ModelConfig(num_classes=4, channels=[32, 32], num_groups=4),
            spec=spec,
            in_channels=9,
        ),
        pre,
        ["open", "fist", "swipe", "grab"],
        torch.device("cpu"),
    )
    assert rec_plain._is_unknown_pose(torch.full((4,), 0.25)) is False
    assert rec_plain._single_point_fallback(seq_point) is True

    # 6. Taxonomy with its own idle class reuses it and never flags idle itself as OOD
    idle_labels = ["static_idle", "static_fist", "static_open_palm"]
    rec_idle = GestureRecognizer(
        UnifiedGestureGCN(
            cfg=ModelConfig(num_classes=len(idle_labels), channels=[32, 32], num_groups=4),
            spec=spec,
            in_channels=9,
        ),
        pre,
        idle_labels,
        torch.device("cpu"),
    )
    assert rec_idle._unknown_label == "static_idle"
    assert rec_idle.predict(seq_point).label in rec_idle.labels
    flat3 = torch.full((len(idle_labels),), 1.0 / len(idle_labels))
    assert rec_idle._is_unknown_pose(flat3) is True
    assert rec_idle._is_ood_result(flat3) is False

    # 7. Non-fist combinations (ring / pinky / middle out and mixed sets) must never
    #    read as fist: the run degrades to the unknown label (static_idle). Poses are
    #    built on a full 21-joint hand so the bone-straightness track is live -- this
    #    is the regression risk called out by the fix doc (a curled finger whose
    #    chord/path >= 0.85 would be misread as extended).
    def make_full_hand(
        open_fingers: set[str], thumb_tip: tuple[float, float] | None = None
    ) -> torch.Tensor:
        """21-joint hand in palm units: wrist at origin, +y towards the fingers.

        `thumb_tip` (palm units) rebuilds joints 2-4 collinear from the CMC (joint 1)
        toward that point, the mechanism behind the thumbs-up / thumb-aside variants.
        """
        base = {
            0: (0.00, 0.00),
            1: (-0.15, 0.35), 2: (-0.35, 0.65), 3: (-0.55, 0.85), 4: (-0.70, 1.00),
            5: (0.25, 1.00), 6: (0.28, 1.70), 7: (0.30, 2.20), 8: (0.32, 2.60),
            9: (0.05, 1.05), 10: (0.05, 1.85), 11: (0.05, 2.45), 12: (0.05, 2.90),
            13: (-0.15, 1.00), 14: (-0.15, 1.75), 15: (-0.15, 2.30), 16: (-0.15, 2.70),
            17: (-0.35, 0.95), 18: (-0.38, 1.50), 19: (-0.40, 1.90), 20: (-0.42, 2.20),
        }
        curled_tip = {
            "index": (0.02, 1.02),
            "middle": (0.00, 1.00),
            "ring": (-0.10, 1.02),
            "pinky": (-0.28, 1.05),
        }
        chains = {
            "index": (5, 6, 7, 8),
            "middle": (9, 10, 11, 12),
            "ring": (13, 14, 15, 16),
            "pinky": (17, 18, 19, 20),
        }
        pts = dict(base)
        for name, chain in chains.items():
            if name in open_fingers:
                continue
            pip = chain[1]
            target = curled_tip[name]
            for frac, joint in zip((0.30, 1.0), chain[2:]):
                pts[joint] = (
                    base[pip][0] + (target[0] - base[pip][0]) * frac,
                    base[pip][1] + (target[1] - base[pip][1]) * frac,
                )
        if thumb_tip is not None:
            cmc = base[1]
            for frac, joint in zip((0.35, 0.70, 1.0), (2, 3, 4)):
                pts[joint] = (
                    cmc[0] + (thumb_tip[0] - cmc[0]) * frac,
                    cmc[1] + (thumb_tip[1] - cmc[1]) * frac,
                )
        seq = torch.zeros(3, 24, 21)
        scale, ox, oy = 0.22, 0.45, 0.50
        for joint, (x, y) in pts.items():
            seq[0, :, joint] = x * scale + ox
            seq[1, :, joint] = y * scale + oy
        return seq

    for combo in (
        {"ring"},
        {"pinky"},
        {"middle"},
        {"index", "pinky"},
        {"index", "middle", "ring"},
        {"middle", "ring"},
    ):
        seq_combo = make_full_hand(combo)
        geo_combo = rec._finger_geometry(seq_combo)
        assert rec._is_nonfist_pose(geo_combo) is True, combo
        out_combo = rec.predict(seq_combo)
        assert out_combo.label == "static_idle", (combo, out_combo.label)

    # 8. Thumbs-up (点赞): thumb raised straight up + four fingers curled must NOT
    #    read as fist -- it degrades to the unknown label (static_idle) like every
    #    other non-fist combination the taxonomy cannot name. The three thumb gates
    #    each get an adversarial fist variant proving the gate is load-bearing:
    #    direction (side thumb), clearance (thumb alongside the fingers), and
    #    straightness (thumb folded over the finger mass).
    seq_thumb_up = make_full_hand(set(), thumb_tip=(0.46, 1.46))
    geo_thumb = rec._finger_geometry(seq_thumb_up)
    assert geo_thumb["s_thumb"] >= 0.85, geo_thumb
    assert abs(geo_thumb["thumb_axis_cos"]) >= 0.82, geo_thumb
    assert geo_thumb["thumb_tip_clearance"] >= 0.38, geo_thumb
    assert rec._is_thumb_extended(geo_thumb) is True
    assert rec._is_nonfist_pose(geo_thumb) is True
    out_thumb = rec.predict(seq_thumb_up)
    assert out_thumb.label == "static_idle", out_thumb.label

    # Side thumb (the open-hand BASE thumb, ~48 deg off the palm axis): straight and
    # clear, but the direction gate must keep this a fist -- the classic relaxed-fist
    # thumb position. This is also the OOD safety net's release case.
    seq_side = make_full_hand(set())
    geo_side = rec._finger_geometry(seq_side)
    assert geo_side["s_thumb"] >= 0.85, geo_side
    assert abs(geo_side["thumb_axis_cos"]) < 0.82, geo_side
    assert rec._is_thumb_extended(geo_side) is False
    assert rec._is_nonfist_pose(geo_side) is False

    # Thumb glued alongside the index finger: straight, axis-aligned, close -- the
    # clearance gate is the only blocker, and the pose must still read as fist.
    seq_along = make_full_hand(set(), thumb_tip=(0.20, 1.15))
    geo_along = rec._finger_geometry(seq_along)
    assert geo_along["s_thumb"] >= 0.85, geo_along
    assert abs(geo_along["thumb_axis_cos"]) >= 0.82, geo_along
    assert geo_along["thumb_tip_clearance"] < 0.38, geo_along
    assert rec._is_thumb_extended(geo_along) is False
    assert rec.predict(seq_along).label == "static_fist"

    # Thumb folded over the finger mass (a bent chain): axis-aligned and close, but
    # the straightness gate collapses. Joints are overwritten in screen units because
    # make_full_hand's thumb_tip mechanism can only build straight collinear chains.
    seq_bent = make_full_hand(set())
    for joint, (x, y) in {2: (-0.05, 0.60), 3: (0.10, 0.85), 4: (-0.25, 0.75)}.items():
        seq_bent[0, :, joint] = x * 0.22 + 0.45
        seq_bent[1, :, joint] = y * 0.22 + 0.50
    geo_bent = rec._finger_geometry(seq_bent)
    assert geo_bent["s_thumb"] < 0.85, geo_bent
    assert rec._is_thumb_extended(geo_bent) is False

    # The OOD safety net must fire for the exact reported failure mode: a confident
    # fist prediction on a thumbs-up sequence (and stay silent on a real fist).
    fist_heavy = torch.tensor([0.70, 0.10, 0.10, 0.10])
    assert rec._is_ood_result(fist_heavy, motion_energy=0.02, raw_seq=seq_thumb_up) is True
    assert rec._is_ood_result(fist_heavy, motion_energy=0.02, raw_seq=seq_side) is False


def test_two_hand_continuous_step_zoom_and_clutch() -> None:
    def make_hand(cx: float, cy: float = 0.5, *, is_fist: bool = False) -> list[list[float]]:
        lms = [[cx, cy, 0.0] for _ in range(21)]
        # Wrist at (cx, cy + 0.05), middle MCP at (cx, cy - 0.05) => palm_scale = 0.10, center = (cx, cy)
        lms[0] = [cx, cy + 0.05, 0.0]
        lms[9] = [cx, cy - 0.05, 0.0]
        tip_dy = -0.07 if is_fist else -0.17  # open4: 0.70 (fist) vs 1.70 (open palm)
        for tip in (8, 12, 16, 20):
            lms[tip] = [cx, lms[0][1] + tip_dy, 0.0]
        return lms

    engine = GestureEventEngine(ControlConfig(enabled=True, require_left_lock=False))
    # Deliberately feed swipe_left / swipe_right predictions during spread to verify suppression
    sw_l = PredictionResult("dynamic_swipe_left", 0.92, {"dynamic_swipe_left": 0.92}, 0.15, True, 3.0)
    sw_r = PredictionResult("dynamic_swipe_right", 0.92, {"dynamic_swipe_right": 0.92}, 0.15, True, 3.0)
    palm = PredictionResult("static_open_palm", 0.90, {"static_open_palm": 0.90}, 0.02, False, 3.0)
    fist = PredictionResult("static_fist", 0.90, {"static_fist": 0.90}, 0.02, False, 3.0)

    # 1. Spread hands from distance 0.20 -> 0.56 over ~1s: triggers multiple zoom_in steps & suppresses swipes
    zoom_in_events: list[dict] = []
    t = 100.0
    for dist in [0.20, 0.22, 0.28, 0.32, 0.38, 0.44, 0.50, 0.56]:
        lm_l = make_hand(0.5 - dist / 2)
        lm_r = make_hand(0.5 + dist / 2)
        suppress, evt, ui = engine.process_two_hand_zoom(lm_l, lm_r, sw_l, sw_r, now=t)
        assert suppress is True
        assert ui["active"] is True
        if evt is not None:
            zoom_in_events.append(evt)
        t += 0.12
    assert len(zoom_in_events) >= 3
    assert all(e["gesture"] == "combo_two_hand_zoom_in" and e["hand"] == "Both" for e in zoom_in_events)

    # 2. Fist clutch with movement: clench both hands wide (0.56), move closer (0.20), re-open
    #    -> must fire NEITHER zoom_out NOR combo_two_hand_fist_palm!
    for dist in [0.56, 0.40, 0.20]:
        suppress_c, evt_c, ui_c = engine.process_two_hand_zoom(
            make_hand(0.5 - dist / 2, is_fist=True),
            make_hand(0.5 + dist / 2, is_fist=True),
            fist,
            fist,
            now=t,
        )
        assert evt_c is None
        assert ui_c.get("clutched") is True
        t += 0.08

    # Re-open at narrow distance 0.20 (2 frames) -> fresh anchor, no reset and no zoom_out
    for _ in range(2):
        suppress_o, evt_o, ui_o = engine.process_two_hand_zoom(
            make_hand(0.40), make_hand(0.60), palm, palm, now=t
        )
        assert suppress_o is True
        assert evt_o is None
        assert ui_o["active"] is True
        t += 0.08

    # 3. In-place two-hand fist -> open palm (tolerating 1-frame async opening) -> fires combo_two_hand_fist_palm!
    t += 0.50
    for _ in range(2):
        _, ev_f, ui_f = engine.process_two_hand_zoom(
            make_hand(0.35, is_fist=True), make_hand(0.65, is_fist=True), fist, fist, now=t
        )
        assert ev_f is None
        t += 0.06
    assert ui_f.get("reset_armed") is True

    # Left opens 1 frame before Right (natural human asymmetry)
    _, ev_async, _ = engine.process_two_hand_zoom(
        make_hand(0.35, is_fist=False), make_hand(0.65, is_fist=True), palm, fist, now=t
    )
    assert ev_async is None
    t += 0.06

    # Both open in place (tiny 0.01 natural hand wobble) for 2 frames -> fires zoom_reset!
    reset_ev = None
    for _ in range(2):
        suppress_r, ev_r, _ = engine.process_two_hand_zoom(
            make_hand(0.34, is_fist=False), make_hand(0.66, is_fist=False), palm, palm, now=t
        )
        assert suppress_r is True
        if ev_r is not None:
            reset_ev = ev_r
        t += 0.06
    assert reset_ev is not None
    assert reset_ev["gesture"] == "combo_two_hand_fist_palm"
    assert reset_ev["hand"] == "Both"

    # During post-reset grace holdoff (~0.35s), minor drift does not immediately fire zoom_in
    _, ev_grace, _ = engine.process_two_hand_zoom(
        make_hand(0.30), make_hand(0.70), palm, palm, now=t + 0.10
    )
    assert ev_grace is None

    # 4. Pinch hands closer from 0.44 -> 0.16 (after holdoff): triggers zoom_out steps
    t += 0.60
    engine.reset_two_hand_zoom()
    zoom_out_events: list[dict] = []
    for dist in [0.44, 0.40, 0.34, 0.28, 0.22, 0.16]:
        suppress, evt, _ = engine.process_two_hand_zoom(
            make_hand(0.5 - dist / 2), make_hand(0.5 + dist / 2), palm, palm, now=t
        )
        assert suppress is True
        if evt is not None:
            zoom_out_events.append(evt)
        t += 0.12
    assert len(zoom_out_events) >= 2
    assert all(e["gesture"] == "combo_two_hand_zoom_out" and e["hand"] == "Both" for e in zoom_out_events)

    # 5. Left-hand safety lock disables two-hand zoom completely
    engine.update_config(ControlConfig(enabled=True, require_left_lock=True))
    suppress_lock, evt_lock, ui_lock = engine.process_two_hand_zoom(
        make_hand(0.20), make_hand(0.80), palm, palm, now=t + 0.1
    )
    assert suppress_lock is False
    assert evt_lock is None
    assert ui_lock["active"] is False


def test_overlay_websocket_stream_and_liquid_geometry(tmp_path: Path) -> None:
    import importlib.util
    import math
    import shutil

    default_ckpt = Path(__file__).resolve().parents[1] / "checkpoints" / "unified_gesture_gcn.pt"
    ckpt_copy = tmp_path / "ckpt.pt"
    if default_ckpt.exists():
        shutil.copy(default_ckpt, ckpt_copy)

    app = create_app(
        checkpoint_path=ckpt_copy,
        custom_store_path=tmp_path / "custom.json",
    )
    client = TestClient(app)

    st = client.get("/api/overlay/status")
    assert st.status_code == 200
    assert st.json()["running"] is False
    assert st.json()["display"]["show_function"] is True
    assert st.json()["display"]["show_gesture"] is True

    # Verify concise function-name resolution from pc_control.yaml
    from gesture_gcn.overlay import OverlayStateHub

    hub = OverlayStateHub(
        control_enabled=True,
        pc_control_path=Path(__file__).resolve().parents[1] / "configs" / "pc_control.yaml",
    )
    assert hub.resolve_function_zh("Right", "dynamic_swipe_right") == "下一页"
    assert hub.resolve_function_zh("Right", "dynamic_swipe_up") == "上一页"
    assert hub.resolve_function_zh("Right", "static_peace") == "放映"
    assert hub.resolve_function_zh("Right", "static_idle") == "待机"
    assert hub.resolve_function_zh("Right", "static_open_palm") == "待命"

    with client.websocket_connect("/ws/overlay") as ov_ws:
        init_snap = ov_ws.receive_json()
        assert init_snap["event"] == "overlay_state"
        assert init_snap["Left"]["detected"] is False
        assert init_snap["Right"]["detected"] is False
        assert init_snap["control_enabled"] is True
        assert init_snap["display"]["show_function"] is True

        with client.websocket_connect("/ws/predict") as pred_ws:
            frame = [[0.5, 0.5, 0.0] for _ in range(21)]
            pred_ws.send_json({"hands": {"Left": frame, "Right": frame}})
            pred_resp = pred_ws.receive_json()
            assert pred_resp["overlay_running"] is True

            live_snap = ov_ws.receive_json()
            assert live_snap["Left"]["detected"] is True
            assert live_snap["Right"]["detected"] is True
            assert 0.0 <= live_snap["Left"]["confidence"] <= 1.0
            assert len(live_snap["Left"]["zh"]) >= 1
            assert len(live_snap["Left"]["func_zh"]) >= 1

            # Hand leaving camera triggers hands_idle -> drains Left orb immediately
            pred_ws.send_json({"action": "hands_idle", "hand": "Left"})
            assert pred_ws.receive_json()["status"] == "hands_idle"
            idle_snap = ov_ws.receive_json()
            assert idle_snap["Left"]["detected"] is False
            assert idle_snap["Left"]["confidence"] == 0.0
            assert idle_snap["Right"]["detected"] is True

        # Disconnecting /ws/predict resets both hands to idle
        disconnect_snap = ov_ws.receive_json()
        assert disconnect_snap["Left"]["detected"] is False
        assert disconnect_snap["Right"]["detected"] is False

        # Overlay context menu can toggle control_enabled and individual display fields
        ov_ws.send_json({"action": "toggle_control"})
        toggled_snap = ov_ws.receive_json()
        assert toggled_snap["control_enabled"] is False

        ov_ws.send_json({"action": "toggle_display", "field": "show_accuracy_text"})
        disp_snap = ov_ws.receive_json()
        assert disp_snap["display"]["show_accuracy_text"] is False

        # Web UI /api/overlay/display endpoint updates and broadcasts immediately
        post_disp = client.post(
            "/api/overlay/display",
            json={
                "show_function": True,
                "show_gesture": False,
                "show_liquid": True,
                "show_accuracy_text": False,
                "show_hand_title": True,
            },
        )
        assert post_disp.status_code == 200
        api_snap = ov_ws.receive_json()
        assert api_snap["display"]["show_gesture"] is False

    # Verify circular liquid polygon stays strictly bounded inside the orb circle
    overlay_script = Path(__file__).resolve().parents[1] / "scripts" / "gesture_overlay.py"
    spec = importlib.util.spec_from_file_location("gesture_overlay", overlay_script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    cx, cy, r = 96.0, 96.0, 82.0
    assert mod.build_semicircle_liquid_polygon(cx, cy, r, "Left", 0.0, 0.0) == []
    assert mod.build_semicircle_liquid_polygon(cx, cy, r, "Right", 0.0, 0.0) == []
    for side in ("Left", "Right"):
        for lvl in (0.08, 0.25, 0.50, 0.82, 1.0):
            pts = mod.build_semicircle_liquid_polygon(cx, cy, r, side, lvl, phase=1.2)
            assert len(pts) >= 10 and len(pts) % 2 == 0
            for i in range(0, len(pts), 2):
                x, y = pts[i], pts[i + 1]
                dist = math.hypot(x - cx, y - cy)
                assert dist <= r + 1e-3
                if side == "Left":
                    assert x <= cx + 1e-3
                else:
                    assert x >= cx - 1e-3


def test_semantic_actions_api_and_science_lab(tmp_path: Path) -> None:
    from gesture_gcn.inference.actions import translate_gesture_event

    # Unit-test raw gesture -> semantic action translation
    evt = translate_gesture_event(
        {
            "event": "gesture_triggered",
            "hand": "Both",
            "gesture": "combo_two_hand_zoom_in",
            "confidence": 0.96,
            "timestamp": 1234.5,
        }
    )
    assert evt is not None
    assert evt["event"] == "action_triggered"
    assert evt["action"] == "zoom"
    assert evt["params"] == {"delta": 1}
    assert evt["source_gesture"] == "combo_two_hand_zoom_in"
    assert translate_gesture_event({"event": "connected"}) is None

    app = create_app(
        checkpoint_path=tmp_path / "ckpt.pt",
        custom_store_path=tmp_path / "custom.json",
    )
    client = TestClient(app)

    # REST discovery schema & static SDK / science lab HTML
    actions_res = client.get("/api/actions")
    assert actions_res.status_code == 200
    schema = actions_res.json()
    assert schema["ws_endpoint"] == "/ws/actions"
    action_names = {a["action"] for a in schema["actions"]}
    assert {"navigate", "adjust", "zoom", "toggle_play", "toggle_info", "confirm", "reset"}.issubset(
        action_names
    )

    sdk_res = client.get("/static/gesture-sdk.js")
    assert sdk_res.status_code == 200
    assert "class GestureControlClient" in sdk_res.text

    sci_res = client.get("/science")
    assert sci_res.status_code == 200
    assert "小学科学手势互动实验室" in sci_res.text
    assert "/static/gesture-sdk.js" in sci_res.text
    assert "太阳系与四季昼夜" in sci_res.text
    assert "水的三态与水分子" in sci_res.text

    idx_res = client.get("/")
    assert idx_res.status_code == 200
    assert 'href="/cases"' in idx_res.text

    # WebSocket /ws/actions handshake, ping/pong, and REST trigger dispatch
    with client.websocket_connect("/ws/actions") as ws:
        hello = ws.receive_json()
        assert hello["event"] == "connected"
        assert "schema" in hello

        ws.send_json({"action": "ping"})
        assert ws.receive_json() == {"event": "pong"}

        trig = client.post(
            "/api/actions/trigger",
            json={"action": "adjust", "params": {"delta": 1}, "source_gesture": "dynamic_swipe_up"},
        )
        assert trig.status_code == 200
        assert trig.json()["dispatched"] is True

        pushed = ws.receive_json()
        assert pushed["event"] == "action_triggered"
        assert pushed["action"] == "adjust"
        assert pushed["params"] == {"delta": 1}
        assert pushed["source_gesture"] == "dynamic_swipe_up"

