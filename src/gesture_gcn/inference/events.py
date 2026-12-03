"""Gesture catalog, debounced event trigger engine, and async WebSocket event broadcaster."""

from __future__ import annotations

import asyncio
import math
import time
from dataclasses import dataclass
from typing import Any

from fastapi import WebSocket
from pydantic import BaseModel, Field

from gesture_gcn.inference.recognizer import IDLE_LABELS, PredictionResult

# Canonical gesture catalog (internal label -> Chinese display metadata)
PRESET_GESTURES: list[dict[str, str]] = [
    {"id": "static_open_palm", "zh": "张开手掌", "kind": "static"},
    {"id": "static_fist", "zh": "握拳", "kind": "static"},
    {"id": "static_ok_pinch", "zh": "拇指食指捏合", "kind": "static"},
    {"id": "static_peace", "zh": "剪刀手", "kind": "static"},
    {"id": "dynamic_swipe_right", "zh": "向右划", "kind": "dynamic"},
    {"id": "dynamic_swipe_left", "zh": "向左划", "kind": "dynamic"},
    {"id": "dynamic_swipe_up", "zh": "向上划", "kind": "dynamic"},
    {"id": "dynamic_swipe_down", "zh": "向下划", "kind": "dynamic"},
    {"id": "dynamic_push", "zh": "前推", "kind": "dynamic"},
    {"id": "dynamic_pull", "zh": "后拉", "kind": "dynamic"},
    {"id": "dynamic_grab_close", "zh": "抓握", "kind": "dynamic"},
    {"id": "static_idle", "zh": "无动作", "kind": "static"},
]

OPPOSITE_GESTURES: dict[str, str] = {
    "dynamic_swipe_right": "dynamic_swipe_left",
    "dynamic_swipe_left": "dynamic_swipe_right",
    "dynamic_swipe_up": "dynamic_swipe_down",
    "dynamic_swipe_down": "dynamic_swipe_up",
    "dynamic_push": "dynamic_pull",
    "dynamic_pull": "dynamic_push",
}


class ControlConfig(BaseModel):
    """Runtime configuration for gesture-to-event triggering (exposed via REST API)."""

    enabled: bool = True
    confidence_threshold: float = Field(default=0.72, ge=0.30, le=0.99)
    # Dynamic swipes are short and transient: accept a lower bar than static poses (P0-6)
    dynamic_confidence_threshold: float = Field(default=0.65, ge=0.30, le=0.99)
    hold_frames: int = Field(default=4, ge=1, le=20)
    cooldown_sec: float = Field(default=0.55, ge=0.1, le=5.0)
    opposite_cooldown_sec: float = Field(default=1.25, ge=0.1, le=5.0)
    require_left_lock: bool = False
    lock_gesture: str = "static_open_palm"


@dataclass
class _HandTracker:
    streak_label: str = ""
    streak_count: int = 0
    last_trigger_ts: float = 0.0
    last_trigger_label: str = ""
    still_frames: int = 0
    latched_static_label: str = ""
    latest_label: str = ""
    latest_conf: float = 0.0
    latest_ts: float = 0.0


# Two-hand continuous step zoom & in-place reset parameters (Plan A)
TWO_HAND_OPEN_MIN: float = 1.20            # Both hands must be non-fist for zoom (fist ~ 0.5-0.8, palm ~ 1.7)
TWO_HAND_FIST_MAX: float = 1.05            # Both hands clearly clenched for in-place fist->palm reset
TWO_HAND_PALM_MIN: float = 1.45            # Mean 4-finger openness for full open palm reset release
TWO_HAND_PALM_MIN_FINGER: float = 1.22     # Shortest of the 4 fingers must also be extended (blocks peace/pinch)
TWO_HAND_ZOOM_STEP: float = 0.065          # Normalized 2D palm-center distance delta per zoom step
TWO_HAND_STEP_COOLDOWN: float = 0.16       # Min seconds between consecutive zoom steps (~6 steps/s cap)
TWO_HAND_GAP_RESET: float = 0.45           # Re-anchor if two-hand tracking was interrupted > 0.45s
TWO_HAND_EMA_ALPHA: float = 0.55           # Light EMA smoothing on 2D inter-palm distance
TWO_HAND_RESET_WINDOW_SEC: float = 1.10    # Max time between both-fist hold and both-palm open
TWO_HAND_RESET_MAX_SHIFT: float = 0.085    # Hands moving >= 0.085 during fist counts as clutch, not reset
TWO_HAND_RESET_COOLDOWN: float = 1.20      # Min seconds between consecutive zoom_reset triggers
TWO_HAND_POST_RESET_HOLDOFF: float = 0.35  # Grace window after reset so settling hands don't immediately zoom


def _hand_open4_stats(landmarks: list[list[float]]) -> tuple[float, float]:
    """Return (mean_open4, min_open4) 2D fingertip-to-wrist ratios normalized by palm scale."""
    wx, wy = float(landmarks[0][0]), float(landmarks[0][1])
    mx, my = float(landmarks[9][0]), float(landmarks[9][1])
    palm_scale = max(math.hypot(mx - wx, my - wy), 1e-3)
    ratios = [
        math.hypot(float(landmarks[tip][0]) - wx, float(landmarks[tip][1]) - wy) / palm_scale
        for tip in (8, 12, 16, 20)
    ]
    return sum(ratios) / 4.0, min(ratios)


def _palm_center_2d(landmarks: list[list[float]]) -> tuple[float, float]:
    """Stable 2D palm center midpoint between wrist (0) and middle MCP (9)."""
    return (
        0.5 * (float(landmarks[0][0]) + float(landmarks[9][0])),
        0.5 * (float(landmarks[0][1]) + float(landmarks[9][1])),
    )


class GestureEventEngine:
    """Converts noisy per-frame predictions into clean, debounced gesture trigger events."""

    def __init__(self, config: ControlConfig | None = None) -> None:
        self.config = config or ControlConfig()
        self._trackers: dict[str, _HandTracker] = {}
        self._two_hand_anchor: float | None = None
        self._two_hand_smooth_dist: float | None = None
        self._two_hand_last_ts: float = 0.0
        self._two_hand_last_step_ts: float = 0.0
        self._two_hand_engage_frames: int = 0
        self._two_hand_zoom_holdoff_until: float = 0.0
        # Two-hand in-place fist -> open_palm reset state
        self._two_hand_fist_frames: int = 0
        self._two_hand_fist_start_pos: tuple[tuple[float, float], tuple[float, float]] | None = None
        self._two_hand_fist_start_dist: float = 0.0
        self._two_hand_fist_max_shift: float = 0.0
        self._two_hand_fist_ts: float = 0.0
        self._two_hand_palm_frames: int = 0
        self._two_hand_last_reset_ts: float = 0.0

    def update_config(self, new_cfg: ControlConfig) -> ControlConfig:
        self.config = new_cfg
        if not new_cfg.enabled or new_cfg.require_left_lock:
            self.reset_two_hand_zoom()
        return self.config

    def _clear_two_hand_zoom_anchor(self) -> None:
        """Clear only the two-hand zoom anchor/EMA while preserving fist->palm reset arming."""
        self._two_hand_anchor = None
        self._two_hand_smooth_dist = None
        self._two_hand_engage_frames = 0

    def _clear_two_hand_fist_state(self) -> None:
        """Clear two-hand in-place fist->palm reset tracking state."""
        self._two_hand_fist_frames = 0
        self._two_hand_fist_start_pos = None
        self._two_hand_fist_start_dist = 0.0
        self._two_hand_fist_max_shift = 0.0
        self._two_hand_fist_ts = 0.0
        self._two_hand_palm_frames = 0

    def reset_two_hand_zoom(self) -> None:
        """Clear all two-hand zoom and two-hand fist->palm reset state."""
        self._clear_two_hand_zoom_anchor()
        self._two_hand_last_ts = 0.0
        self._two_hand_zoom_holdoff_until = 0.0
        self._clear_two_hand_fist_state()

    def reset(self, hand: str | None = None) -> None:
        if hand is None:
            self._trackers.clear()
        else:
            self._trackers.pop(hand, None)
        self.reset_two_hand_zoom()

    def _clear_single_hand_streaks(
        self,
        left_pred: PredictionResult,
        right_pred: PredictionResult,
        ts: float,
    ) -> None:
        for side, pred in (("Left", left_pred), ("Right", right_pred)):
            tr = self._trackers.setdefault(side, _HandTracker())
            tr.latest_label = pred.label
            tr.latest_conf = pred.confidence
            tr.latest_ts = ts
            tr.streak_label = ""
            tr.streak_count = 0

    def _record_fist_shift(
        self,
        lc: tuple[float, float],
        rc: tuple[float, float],
        raw_dist: float,
    ) -> float:
        if self._two_hand_fist_start_pos is None:
            return 0.0
        start_l, start_r = self._two_hand_fist_start_pos
        shift_l = math.hypot(lc[0] - start_l[0], lc[1] - start_l[1])
        shift_r = math.hypot(rc[0] - start_r[0], rc[1] - start_r[1])
        dist_delta = abs(raw_dist - self._two_hand_fist_start_dist)
        self._two_hand_fist_max_shift = max(self._two_hand_fist_max_shift, shift_l, shift_r, dist_delta)
        return self._two_hand_fist_max_shift

    def process_two_hand_zoom(
        self,
        left_landmarks: list[list[float]],
        right_landmarks: list[list[float]],
        left_pred: PredictionResult,
        right_pred: PredictionResult,
        now: float | None = None,
    ) -> tuple[bool, dict[str, Any] | None, dict[str, Any]]:
        """Process two-hand 2D palm distance for continuous step zoom & in-place fist->palm reset.

        - Both hands open & spreading/pinching -> continuous `combo_two_hand_zoom_in` / `combo_two_hand_zoom_out`.
        - Both hands clenched in place then opened in place (shift < 0.085) -> `combo_two_hand_fist_palm` (`zoom_reset`).
        - Clenching either/both hands and moving noticeably (>= 0.085) acts as a clutch to reposition without zooming or resetting.

        Returns:
            (suppress_single_hand, triggered_event, ui_state)
        """
        ts = time.time() if now is None else now
        if not self.config.enabled or self.config.require_left_lock:
            self.reset_two_hand_zoom()
            return False, None, {"active": False}

        if len(left_landmarks) < 21 or len(right_landmarks) < 21:
            self.reset_two_hand_zoom()
            return False, None, {"active": False}

        if self._two_hand_last_ts > 0.0 and (ts - self._two_hand_last_ts) > TWO_HAND_GAP_RESET:
            self.reset_two_hand_zoom()
        self._two_hand_last_ts = ts

        left_open, left_min4 = _hand_open4_stats(left_landmarks)
        right_open, right_min4 = _hand_open4_stats(right_landmarks)
        lc = _palm_center_2d(left_landmarks)
        rc = _palm_center_2d(right_landmarks)
        raw_dist = math.hypot(rc[0] - lc[0], rc[1] - lc[1])

        is_both_fist = left_open <= TWO_HAND_FIST_MAX and right_open <= TWO_HAND_FIST_MAX
        is_either_fist = (
            left_open < TWO_HAND_OPEN_MIN
            or right_open < TWO_HAND_OPEN_MIN
            or left_pred.label == "static_fist"
            or right_pred.label == "static_fist"
        )
        is_both_open_palm = (
            left_open >= TWO_HAND_PALM_MIN
            and left_min4 >= TWO_HAND_PALM_MIN_FINGER
            and right_open >= TWO_HAND_PALM_MIN
            and right_min4 >= TWO_HAND_PALM_MIN_FINGER
        )

        # 1. Both hands clenched into fists -> arm in-place reset (unless hands move significantly = clutch)
        if is_both_fist:
            self._clear_two_hand_zoom_anchor()
            self._clear_single_hand_streaks(left_pred, right_pred, ts)
            if self._two_hand_fist_frames == 0:
                self._two_hand_fist_start_pos = (lc, rc)
                self._two_hand_fist_start_dist = raw_dist
                self._two_hand_fist_max_shift = 0.0
            else:
                self._record_fist_shift(lc, rc, raw_dist)
            self._two_hand_fist_frames += 1
            self._two_hand_fist_ts = ts
            self._two_hand_palm_frames = 0
            return True, None, {
                "active": False,
                "clutched": True,
                "reset_armed": self._two_hand_fist_frames >= 2 and self._two_hand_fist_max_shift < TWO_HAND_RESET_MAX_SHIFT,
            }

        # Expire stale fist arming if user didn't open within the reset window
        if self._two_hand_fist_frames > 0 and (ts - self._two_hand_fist_ts) > TWO_HAND_RESET_WINDOW_SEC:
            self._clear_two_hand_fist_state()

        # 2. Only one hand is a fist (either single-hand clutch or 1-2 frame async opening after both-fist)
        if is_either_fist:
            self._clear_two_hand_zoom_anchor()
            if self._two_hand_fist_frames > 0:
                # Preserve arming across brief asynchronous opening while still tracking hand movement
                self._record_fist_shift(lc, rc, raw_dist)
                self._two_hand_palm_frames = 0
            return False, None, {"active": False, "clutched": True}

        # 3. Both hands are now open! First check if an armed in-place both-fist just opened into both-palm
        self._clear_single_hand_streaks(left_pred, right_pred, ts)
        if self._two_hand_fist_frames >= 2:
            max_shift = self._record_fist_shift(lc, rc, raw_dist)
            if max_shift >= TWO_HAND_RESET_MAX_SHIFT:
                # Hands moved noticeably while clenched -> treat strictly as clutch repositioning, no reset!
                self._clear_two_hand_fist_state()
            elif is_both_open_palm:
                self._two_hand_palm_frames += 1
                if (
                    self._two_hand_palm_frames >= 2
                    and (ts - self._two_hand_last_reset_ts) >= TWO_HAND_RESET_COOLDOWN
                ):
                    self._clear_two_hand_fist_state()
                    self._two_hand_last_reset_ts = ts
                    self._two_hand_smooth_dist = raw_dist
                    self._two_hand_anchor = raw_dist
                    self._two_hand_engage_frames = 1
                    self._two_hand_zoom_holdoff_until = ts + TWO_HAND_POST_RESET_HOLDOFF
                    evt: dict[str, Any] = {
                        "event": "gesture_triggered",
                        "hand": "Both",
                        "gesture": "combo_two_hand_fist_palm",
                        "confidence": 0.96,
                        "is_dynamic": True,
                        "motion_energy": round(max(left_pred.motion_energy, right_pred.motion_energy), 4),
                        "timestamp": round(ts, 3),
                    }
                    return True, evt, {
                        "active": True,
                        "distance": round(raw_dist, 4),
                        "delta": 0.0,
                        "step": TWO_HAND_ZOOM_STEP,
                        "last_gesture": "combo_two_hand_fist_palm",
                    }
                # Wait for 2nd confirmation frame of open palm without prematurely firing zoom
                self._two_hand_smooth_dist = raw_dist
                self._two_hand_anchor = raw_dist
                self._two_hand_engage_frames = 1
                return True, None, {
                    "active": True,
                    "distance": round(raw_dist, 4),
                    "delta": 0.0,
                    "step": TWO_HAND_ZOOM_STEP,
                }

        # 4. Post-reset grace period: keep re-anchoring so fingers settling open never fire an unintended zoom step
        if ts < self._two_hand_zoom_holdoff_until:
            self._two_hand_smooth_dist = raw_dist
            self._two_hand_anchor = raw_dist
            self._two_hand_engage_frames = 1
            return True, None, {
                "active": True,
                "distance": round(raw_dist, 4),
                "delta": 0.0,
                "step": TWO_HAND_ZOOM_STEP,
            }

        # 5. Normal two-hand continuous step zoom
        if self._two_hand_smooth_dist is None:
            self._two_hand_smooth_dist = raw_dist
            self._two_hand_anchor = raw_dist
            self._two_hand_engage_frames = 1
        else:
            self._two_hand_smooth_dist = (
                TWO_HAND_EMA_ALPHA * raw_dist + (1.0 - TWO_HAND_EMA_ALPHA) * self._two_hand_smooth_dist
            )
            self._two_hand_engage_frames += 1

        assert self._two_hand_anchor is not None
        delta = self._two_hand_smooth_dist - self._two_hand_anchor
        ui_state: dict[str, Any] = {
            "active": True,
            "distance": round(self._two_hand_smooth_dist, 4),
            "delta": round(delta, 4),
            "step": TWO_HAND_ZOOM_STEP,
        }

        # Require at least 2 consecutive frames before emitting a step (filters 1-frame glitches)
        if self._two_hand_engage_frames < 2:
            return True, None, ui_state

        if abs(delta) >= TWO_HAND_ZOOM_STEP and (ts - self._two_hand_last_step_ts) >= TWO_HAND_STEP_COOLDOWN:
            gesture = "combo_two_hand_zoom_in" if delta > 0.0 else "combo_two_hand_zoom_out"
            self._two_hand_anchor = self._two_hand_smooth_dist
            self._two_hand_last_step_ts = ts
            self._clear_two_hand_fist_state()
            ui_state["delta"] = 0.0
            ui_state["last_gesture"] = gesture
            conf = min(0.99, max(0.92, min(left_pred.confidence, right_pred.confidence)))
            evt = {
                "event": "gesture_triggered",
                "hand": "Both",
                "gesture": gesture,
                "confidence": round(conf, 4),
                "is_dynamic": True,
                "motion_energy": round(max(left_pred.motion_energy, right_pred.motion_energy), 4),
                "timestamp": round(ts, 3),
            }
            return True, evt, ui_state

        return True, None, ui_state

    def _is_left_lock_active(self, now: float) -> bool:
        left = self._trackers.get("Left")
        if left is None:
            return False
        return (
            left.latest_label == self.config.lock_gesture
            and left.latest_conf >= self.config.confidence_threshold
            and (now - left.latest_ts) <= 0.65
        )

    def process(
        self,
        hand: str,
        pred: PredictionResult,
        now: float | None = None,
    ) -> dict[str, Any] | None:
        """Feed one hand's PredictionResult and return a gesture_triggered event dict if fired."""
        ts = time.time() if now is None else now
        tr = self._trackers.setdefault(hand, _HandTracker())
        tr.latest_label = pred.label
        tr.latest_conf = pred.confidence
        tr.latest_ts = ts

        if not self.config.enabled:
            return None

        # Optional two-hand safety lock: Left hand acts as dead-man's switch for Right hand actions
        if self.config.require_left_lock:
            if hand == "Left":
                return None
            if not self._is_left_lock_active(ts):
                tr.streak_label = ""
                tr.streak_count = 0
                return None

        # Brief stationary pause (~0.25s) clears the return-stroke opposite lock so intentional reverse works fast
        if pred.motion_energy < 0.05:
            tr.still_frames += 1
            if tr.still_frames >= 6:
                tr.last_trigger_label = ""
        else:
            tr.still_frames = 0

        # Ignore idle/background poses and release any latched static gesture
        # P0-6: dynamic swipes use a lower acceptance bar than static poses
        is_dynamic_pred = pred.is_dynamic or pred.label.startswith("dynamic_")
        eff_threshold = self.config.confidence_threshold
        if is_dynamic_pred:
            eff_threshold = min(eff_threshold, self.config.dynamic_confidence_threshold)
        if pred.label in IDLE_LABELS or pred.confidence < eff_threshold:
            tr.streak_label = ""
            tr.streak_count = 0
            if pred.label in IDLE_LABELS:
                tr.latched_static_label = ""
            return None

        # Suppress immediate opposite-direction return stroke (e.g. swipe_right -> returning hand left)
        if (
            tr.last_trigger_label
            and pred.label == OPPOSITE_GESTURES.get(tr.last_trigger_label)
            and (ts - tr.last_trigger_ts) < self.config.opposite_cooldown_sec
        ):
            tr.streak_label = ""
            tr.streak_count = 0
            return None

        if (ts - tr.last_trigger_ts) < self.config.cooldown_sec:
            tr.streak_label = ""
            tr.streak_count = 0
            return None

        if pred.label == tr.streak_label:
            tr.streak_count += 1
        else:
            tr.streak_label = pred.label
            tr.streak_count = 1
            if tr.latched_static_label and pred.label != tr.latched_static_label:
                tr.latched_static_label = ""

        if tr.streak_count < self.config.hold_frames:
            return None

        is_dynamic_gesture = pred.is_dynamic or pred.label.startswith("dynamic_")

        # Static gestures latch until hand leaves or switches pose (avoids spamming F5/Esc)
        if not is_dynamic_gesture and tr.latched_static_label == pred.label:
            return None

        tr.last_trigger_ts = ts
        tr.last_trigger_label = pred.label
        tr.still_frames = 0
        tr.streak_count = 0
        if not is_dynamic_gesture:
            tr.latched_static_label = pred.label

        return {
            "event": "gesture_triggered",
            "hand": hand,
            "gesture": pred.label,
            "confidence": round(pred.confidence, 4),
            "is_dynamic": bool(is_dynamic_gesture),
            "motion_energy": pred.motion_energy,
            "timestamp": round(ts, 3),
        }


class EventBroadcaster:
    """Async pub/sub hub broadcasting gesture trigger events to external /ws/events clients."""

    def __init__(self) -> None:
        self._clients: set[WebSocket] = set()

    @property
    def subscriber_count(self) -> int:
        return len(self._clients)

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        self._clients.add(websocket)

    def disconnect(self, websocket: WebSocket) -> None:
        self._clients.discard(websocket)

    async def broadcast(self, payload: dict[str, Any]) -> None:
        if not self._clients:
            return
        dead: list[WebSocket] = []
        await asyncio.gather(
            *(self._safe_send(ws, payload, dead) for ws in list(self._clients))
        )
        for ws in dead:
            self._clients.discard(ws)

    async def _safe_send(
        self,
        ws: WebSocket,
        payload: dict[str, Any],
        dead: list[WebSocket],
    ) -> None:
        try:
            await ws.send_json(payload)
        except Exception:
            dead.append(ws)
