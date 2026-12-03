"""Real-time gesture recognizer with checkpoint I/O, TorchScript acceleration, batched multi-hand inference, and adaptive EMA smoothing."""

from __future__ import annotations

import copy
import math
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

import torch

from gesture_gcn.config import DataConfig, ModelConfig
from gesture_gcn.data.skeleton import HandSkeletonSpec, get_skeleton_spec
from gesture_gcn.data.transforms import SkeletonPreprocessor
from gesture_gcn.models.network import UnifiedGestureGCN


OPPOSITE_GESTURES: dict[str, str] = {
    "dynamic_swipe_right": "dynamic_swipe_left",
    "dynamic_swipe_left": "dynamic_swipe_right",
    "dynamic_swipe_up": "dynamic_swipe_down",
    "dynamic_swipe_down": "dynamic_swipe_up",
    "dynamic_push": "dynamic_pull",
    "dynamic_pull": "dynamic_push",
}


# Labels that mean "no action" for every downstream consumer (event engine, overlay, web UI).
IDLE_LABELS: frozenset[str] = frozenset({"static_idle", "idle", "none", "无动作"})

# issue-07 P0: when a single-index-point pose is detected but the trained taxonomy has no
# pointing class, the whole window degrades to "no action" so no control event can fire.
UNKNOWN_LABEL = "static_idle"

# Label spellings that count as "this taxonomy already knows the pointing class".
SINGLE_POINT_LABEL_CANDIDATES: tuple[str, ...] = (
    "static_point",
    "single_point",
    "static_single_point",
    "static_index_point",
)


@dataclass(frozen=True)
class PredictionResult:
    label: str
    confidence: float
    probabilities: dict[str, float]
    motion_energy: float
    is_dynamic: bool
    latency_ms: float


class GestureRecognizer:
    """Fast inference wrapper around UnifiedGestureGCN with TorchScript & multi-hand batching."""

    def __init__(
        self,
        model: UnifiedGestureGCN,
        preprocessor: SkeletonPreprocessor,
        labels: list[str],
        device: torch.device,
        ema_alpha: float = 0.45,
        ema_fast_alpha: float = 0.72,
        dynamic_threshold: float = 0.08,
        optimize_inference: bool = True,
        use_kinematic_prior: bool = True,
        single_point_min_index_ratio: float = 1.45,
        single_point_max_other_ratio: float = 1.30,
        single_point_min_tip_gap: float = 1.00,
        single_point_min_angle_deg: float = 35.0,
        peace_min_tip_gap: float = 0.80,
        peace_angle_deg: tuple[float, float] = (25.0, 75.0),
        fist_max_index_ratio: float = 1.30,
        ood_max_confidence: float = 0.60,
        ood_min_margin: float = 0.15,
    ) -> None:
        self.model = model.to(device).eval()
        self.preprocessor = preprocessor
        self.labels = list(labels)
        self.device = device
        self.ema_alpha = ema_alpha
        self.ema_fast_alpha = max(ema_alpha, ema_fast_alpha)
        self.dynamic_threshold = dynamic_threshold
        self._ema_by_hand: dict[str, torch.Tensor] = {}
        self._swipe_guard: dict[str, tuple[str, float, int]] = {}  # hand -> (label, ts, still_frames)
        self._optimize_inference = optimize_inference
        self._use_kinematic_prior = use_kinematic_prior
        self._fast_runners: dict[int, torch.jit.ScriptModule] = {}

        # issue-07 P0 geometry / open-set thresholds (see GitHub-Issues/issue-07)
        self.single_point_min_index_ratio = single_point_min_index_ratio
        self.single_point_max_other_ratio = single_point_max_other_ratio
        self.single_point_min_tip_gap = single_point_min_tip_gap
        self.single_point_min_angle_deg = single_point_min_angle_deg
        self.peace_min_tip_gap = peace_min_tip_gap
        self.peace_angle_deg = (float(peace_angle_deg[0]), float(peace_angle_deg[1]))
        self.fist_max_index_ratio = fist_max_index_ratio
        self.ood_max_confidence = ood_max_confidence
        self.ood_min_margin = ood_min_margin
        # The "no action" fallback only makes sense for a static taxonomy: label sets without
        # any static_* entry (unit tests / custom models) keep their original behaviour.
        self._static_taxonomy = any(lbl.startswith("static_") for lbl in self.labels)
        # Prefer the taxonomy's own idle label so "pred.label in recognizer.labels" keeps holding
        # for downstream consumers; fall back to the canonical constant for static taxonomies that
        # never trained an idle class.
        self._unknown_label: str = next(
            (lbl for lbl in self.labels if lbl in IDLE_LABELS), UNKNOWN_LABEL
        )
        self._single_point_label: str | None = next(
            (lbl for lbl in self.labels if lbl in SINGLE_POINT_LABEL_CANDIDATES), None
        )

        # Small 0.6M-param GCNs suffer from OpenMP thread contention when PyTorch spawns many threads
        if device.type == "cpu" and torch.get_num_threads() > 4:
            torch.set_num_threads(4)

    def reset_smoothing(self, hand: str | None = None, keep_swipe_guard: bool = False) -> None:
        if hand is None:
            self._ema_by_hand.clear()
            if not keep_swipe_guard:
                self._swipe_guard.clear()
        else:
            self._ema_by_hand.pop(hand, None)
            if not keep_swipe_guard:
                self._swipe_guard.pop(hand, None)

    def compile_for_inference(self, seq_len: int) -> bool:
        """Trace and optimize the model for a given temporal window length (supports dynamic batch size)."""
        if not self._optimize_inference or self.device.type == "mps":
            return False
        if seq_len in self._fast_runners:
            return True
        try:
            num_joints = self.preprocessor.spec.num_joints
            in_ch = self.preprocessor.out_channels
            dummy_x = torch.zeros(1, in_ch, seq_len, num_joints, device=self.device)
            dummy_dr = torch.zeros(1, 3, num_joints, device=self.device)
            with torch.inference_mode(), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                traced = torch.jit.trace(self.model, (dummy_x, dummy_dr), check_trace=False)
                optimized = torch.jit.optimize_for_inference(traced)
                # Warmup both B=1 and B=2 to verify dynamic batch support
                _ = optimized(dummy_x, dummy_dr)
                _ = optimized(dummy_x.repeat(2, 1, 1, 1), dummy_dr.repeat(2, 1, 1))
            self._fast_runners[seq_len] = optimized
            return True
        except Exception:
            return False

    def _forward(self, x: torch.Tensor, dr: torch.Tensor) -> torch.Tensor:
        seq_len = int(x.shape[2])
        runner = self._fast_runners.get(seq_len)
        if runner is None and self._optimize_inference:
            self.compile_for_inference(seq_len)
            runner = self._fast_runners.get(seq_len)
        if runner is not None:
            return runner(x, dr)
        return self.model(x, dr)

    def _update_ema(self, hand: str, probs: torch.Tensor) -> torch.Tensor:
        prev = self._ema_by_hand.get(hand)
        if prev is None or prev.shape != probs.shape:
            smoothed = probs
        else:
            raw_conf, raw_idx = probs.max(dim=0)
            prev_idx = prev.argmax(dim=0)
            # Adaptive EMA: respond faster when confident or cleanly switching gesture, stay smooth on jitter
            if raw_conf.item() >= 0.72 and (raw_idx.item() != prev_idx.item() or raw_conf.item() >= 0.85):
                alpha = self.ema_fast_alpha
            else:
                alpha = self.ema_alpha
            smoothed = alpha * probs + (1.0 - alpha) * prev
        self._ema_by_hand[hand] = smoothed
        return smoothed

    def _format_result(
        self,
        smoothed: torch.Tensor,
        motion_energy: float,
        latency_ms: float,
        unknown: bool = False,
    ) -> PredictionResult:
        conf, idx = smoothed.max(dim=0)
        prob_map = {
            self.labels[i]: round(float(smoothed[i].item()), 4)
            for i in range(len(self.labels))
        }
        label = self._unknown_label if unknown else self.labels[int(idx.item())]
        return PredictionResult(
            label=label,
            confidence=float(conf.item()),
            probabilities=prob_map,
            motion_energy=round(motion_energy, 4),
            is_dynamic=motion_energy >= self.dynamic_threshold,
            latency_ms=round(latency_ms, 2),
        )

    def _finger_geometry(self, raw_seq: torch.Tensor) -> dict[str, float]:
        """Palm-normalised fingertip geometry of the latest frames (issue-07 P0 helpers).

        Returns r_idx / r_mid / r_ring / r_pinky = fingertip-to-wrist distance divided by palm
        length, tip_gap = index-to-middle fingertip distance divided by palm length, and angle_deg
        = the angle between the index and middle finger directions (MCP -> tip).
        """
        t_len = int(raw_seq.shape[1])
        palm_scales = torch.linalg.norm(raw_seq[:2, :, 9] - raw_seq[:2, :, 0], dim=0).clamp(min=1e-4)
        tips = raw_seq[:2, :, (8, 12, 16, 20)] - raw_seq[:2, :, 0:1]
        tip_norms = torch.linalg.norm(tips, dim=0) / palm_scales.unsqueeze(1)
        tail = min(2, t_len)
        tail_tips = tip_norms[-tail:].mean(dim=0)

        gap_vec = raw_seq[:2, -tail:, 8] - raw_seq[:2, -tail:, 12]
        tip_gap = float(
            (torch.linalg.norm(gap_vec, dim=0) / palm_scales[-tail:]).mean().item()
        )
        dir_idx = (raw_seq[:2, -tail:, 8] - raw_seq[:2, -tail:, 5]).mean(dim=1)
        dir_mid = (raw_seq[:2, -tail:, 12] - raw_seq[:2, -tail:, 9]).mean(dim=1)
        cos_ang = torch.dot(dir_idx, dir_mid) / (
            torch.linalg.norm(dir_idx) * torch.linalg.norm(dir_mid)
        ).clamp(min=1e-6)
        angle_deg = float(torch.rad2deg(torch.acos(cos_ang.clamp(-1.0, 1.0))).item())

        return {
            "r_idx": float(tail_tips[0].item()),
            "r_mid": float(tail_tips[1].item()),
            "r_ring": float(tail_tips[2].item()),
            "r_pinky": float(tail_tips[3].item()),
            "tip_gap": tip_gap,
            "angle_deg": angle_deg,
        }

    def _is_single_point_pose(self, geo: dict[str, float]) -> bool:
        """Only the index finger extended, clearly separated from a curled middle finger."""
        return (
            geo["r_idx"] >= self.single_point_min_index_ratio
            and geo["r_mid"] <= self.single_point_max_other_ratio
            and geo["r_ring"] <= self.single_point_max_other_ratio
            and geo["r_pinky"] <= self.single_point_max_other_ratio
            and geo["tip_gap"] >= self.single_point_min_tip_gap
            and geo["angle_deg"] >= self.single_point_min_angle_deg
        )

    def _is_unknown_pose(self, smoothed: torch.Tensor) -> bool:
        """Open-set confidence gate: low top-1 probability without a clear runner-up margin."""
        if not self._static_taxonomy:
            return False
        top2 = torch.topk(smoothed, k=min(2, int(smoothed.numel())))
        top1_conf = float(top2.values[0].item())
        if top1_conf >= self.ood_max_confidence:
            return False
        margin = top1_conf - float(top2.values[-1].item())
        return margin < self.ood_min_margin

    def _is_ood_result(self, smoothed: torch.Tensor) -> bool:
        """OOD fallback that never overrides a dynamic gesture prediction."""
        if not self._static_taxonomy:
            return False
        top_idx = int(smoothed.argmax().item())
        if self.labels[top_idx] in IDLE_LABELS:
            return False
        if self.labels[top_idx].startswith("dynamic_"):
            return False
        return self._is_unknown_pose(smoothed)

    def _single_point_fallback(self, raw_seq: torch.Tensor) -> bool:
        """True when the window is a single-index pose the taxonomy cannot name yet."""
        if self._single_point_label is not None:
            return False
        if raw_seq.shape[2] != 21 or raw_seq.shape[1] < 4:
            return False
        return self._is_single_point_pose(self._finger_geometry(raw_seq))

    @torch.inference_mode()
    def predict(self, raw_seq: torch.Tensor, hand: str = "default") -> PredictionResult:
        """Run inference on a single raw skeleton sequence of shape (3, T, N)."""
        return self.predict_batch({hand: raw_seq})[hand]

    def _apply_kinematic_prior(
        self,
        raw_seq: torch.Tensor,
        probs: torch.Tensor,
        motion_energy: float,
        hand: str | None = None,
        now: float | None = None,
    ) -> torch.Tensor:
        """Enforce axis/direction isolation, suppress return strokes, and block phantom grabs."""
        if not self._use_kinematic_prior or raw_seq.shape[2] != 21 or raw_seq.shape[1] < 4:
            return probs

        ts = time.perf_counter() if now is None else now
        t_len = int(raw_seq.shape[1])
        k = min(12, t_len)
        # Check both recent (~0.45s) and full-window (~0.9s) wrist displacement so fast swipes
        # that briefly pause at the end don't get falsely penalized.
        dx_rec = float((raw_seq[0, -1, 0] - raw_seq[0, -k, 0]).item())
        dy_rec = float((raw_seq[1, -1, 0] - raw_seq[1, -k, 0]).item())
        dx_full = float((raw_seq[0, -1, 0] - raw_seq[0, 0, 0]).item())
        dy_full = float((raw_seq[1, -1, 0] - raw_seq[1, 0, 0]).item())
        # Use the stronger displacement along each axis unless recent motion clearly reversed sign
        dx = dx_full if (abs(dx_full) > abs(dx_rec) and dx_rec * dx_full >= -0.004) else dx_rec
        dy = dy_full if (abs(dy_full) > abs(dy_rec) and dy_rec * dy_full >= -0.004) else dy_rec
        abs_dx = abs(dx)
        abs_dy = abs(dy)
        disp_xy = (dx * dx + dy * dy) ** 0.5

        # Wrist 2D motion range across window: genuine push/pull shifts wrist in perspective (>=0.06),
        # whereas in-place fist <-> open_palm keeps the wrist nearly stationary (~0.01-0.03).
        wrist_xy = raw_seq[:2, :, 0]  # (2, T)
        wrist_range = float((wrist_xy.max(dim=1).values - wrist_xy.min(dim=1).values).norm().item())

        # 2D palm length (0 -> 9) AND rigid palm width (5 -> 17):
        # True depth push/pull scales BOTH length and width together, whereas clenching a fist
        # only foreshortens (0 -> 9) while keeping palm width (5 -> 17) nearly constant.
        palm_vecs = raw_seq[:2, :, 9] - raw_seq[:2, :, 0]  # (2, T)
        palm_scales = torch.linalg.norm(palm_vecs, dim=0).clamp(min=1e-4)  # (T,)
        s_start = float(palm_scales[0].item())
        s_recent = float(palm_scales[-k].item())
        s_end = float(palm_scales[-1].item())
        ds_rec = (s_end - s_recent) / max(s_recent, 0.05)
        ds_full = (s_end - s_start) / max(s_start, 0.05)
        ds = ds_full if (abs(ds_full) > abs(ds_rec) and ds_rec * ds_full >= -0.01) else ds_rec

        palm_widths = torch.linalg.norm(raw_seq[:2, :, 17] - raw_seq[:2, :, 5], dim=0).clamp(min=1e-4)
        w_start = float(palm_widths[0].item())
        w_recent = float(palm_widths[-k].item())
        w_end = float(palm_widths[-1].item())
        dw_rec = (w_end - w_recent) / max(w_recent, 0.04)
        dw_full = (w_end - w_start) / max(w_start, 0.04)
        ds_wid = dw_full if (abs(dw_full) > abs(dw_rec) and dw_rec * dw_full >= -0.01) else dw_rec

        # Finger openness: average distance from fingertips (8,12,16,20) to wrist (0) / palm_scale
        tips = raw_seq[:2, :, (8, 12, 16, 20)] - raw_seq[:2, :, 0:1]  # (2, T, 4)
        tip_norms = torch.linalg.norm(tips, dim=0) / palm_scales.unsqueeze(1)  # (T, 4)
        open_curve = tip_norms.mean(dim=1)  # (T,)
        open_start_full = float(open_curve[: min(3, t_len)].mean().item())
        open_start_recent = float(open_curve[-k].item())
        open_end = float(open_curve[-min(2, t_len) :].mean().item())
        max_close_drop = max(open_start_full - open_end, open_start_recent - open_end)
        open_span = float((open_curve.max() - open_curve.min()).item())

        # P0-2: palm-relative motion threshold -- the old absolute 0.08 gate punished
        # far/small hands and never scaled with hand size.
        palm_scale_med = float(palm_scales.median().item())
        move_thresh = max(0.045, 0.30 * palm_scale_med)
        # P0-4: principal axis of the wrist XY trajectory (closed-form 2x2 PCA) so
        # arced strokes keep their dominant direction instead of being killed by an
        # endpoint-dominance ratio alone.
        wc = wrist_xy - wrist_xy.mean(dim=1, keepdim=True)
        var_xx = float((wc[0] * wc[0]).mean().item())
        var_xy = float((wc[0] * wc[1]).mean().item())
        var_yy = float((wc[1] * wc[1]).mean().item())
        half = (((var_xx - var_yy) * 0.5) ** 2 + var_xy * var_xy) ** 0.5
        lam1 = 0.5 * (var_xx + var_yy) + half
        lam2 = max(0.5 * (var_xx + var_yy) - half, 1e-12)
        theta = 0.5 * math.atan2(2.0 * var_xy, var_xx - var_yy)
        ux = math.cos(theta)
        uy = math.sin(theta)
        axis_ratio = lam1 / lam2
        is_clear_translation = disp_xy >= move_thresh and axis_ratio >= 1.6
        is_clear_translation_h = is_clear_translation and abs(ux) >= abs(uy)
        is_clear_translation_v = is_clear_translation and abs(uy) > abs(ux)

        # Genuine depth push/pull requires: (1) wrist actually moves in perspective (wrist_range >= 0.040),
        # (2) BOTH palm length AND rigid palm width scale together, and (3) not dominated by XY swipe.
        is_genuine_push = (
            wrist_range >= 0.040
            and ds >= 0.28
            and ds_wid >= 0.32
            and abs(ds) >= 0.9 * disp_xy
            and open_end >= 1.25
        )
        is_genuine_pull = (
            wrist_range >= 0.040
            and ds <= -0.28
            and ds_wid <= -0.28
            and abs(ds) >= 0.9 * disp_xy
        )
        is_in_place_finger_flex = open_span >= 0.38 and wrist_range < 0.045 and disp_xy < 0.08
        is_strong_translation_or_zoom = (
            motion_energy >= 0.095
            and (disp_xy >= 0.7 * palm_scale_med or is_genuine_push or is_genuine_pull)
        )

        # P0-4: stroke principal axis decides which swipe direction gets boosted.
        # Direction comes from the displacement sign itself (dx<=-thresh is screen-right,
        # dy<=-thresh is screen-up -- same convention as the weight loop below); the PCA
        # axis only decides horizontal vs vertical dominance.
        pca_boost: str | None = None
        if is_clear_translation_h:
            pca_boost = "dynamic_swipe_right" if dx < 0.0 else "dynamic_swipe_left"
        elif is_clear_translation_v:
            pca_boost = "dynamic_swipe_up" if dy < 0.0 else "dynamic_swipe_down"

        # Latest 2-frame static finger geometry (calibrated on 21-point MediaPipe hands):
        # cleanly separates OK-pinch vs fist vs open-palm during rapid fist<->palm transitions.
        tail = min(2, t_len)
        tail_tips = tip_norms[-tail:].mean(dim=0)  # [index, middle, ring, pinky]
        r_idx = float(tail_tips[0].item())
        r_mid = float(tail_tips[1].item())
        r_ring = float(tail_tips[2].item())
        r_pinky = float(tail_tips[3].item())
        r_three = (r_mid + r_ring + r_pinky) / 3.0
        r_front2 = 0.5 * (r_idx + r_mid)
        r_back2 = 0.5 * (r_ring + r_pinky)
        r_min4 = float(tail_tips.min().item())
        r_max4 = float(tail_tips.max().item())
        pinch_vec = raw_seq[:2, -tail:, 4] - raw_seq[:2, -tail:, 8]  # (2, tail)
        pinch_dist = float(
            (torch.linalg.norm(pinch_vec, dim=0) / palm_scales[-tail:]).mean().item()
        )

        # issue-07 P0: index/middle tip separation + finger-direction angle. These disambiguate
        # "index only" and "two fingers glued together" from a genuine peace sign.
        gap_vec = raw_seq[:2, -tail:, 8] - raw_seq[:2, -tail:, 12]
        tip_gap = float(
            (torch.linalg.norm(gap_vec, dim=0) / palm_scales[-tail:]).mean().item()
        )
        dir_idx = (raw_seq[:2, -tail:, 8] - raw_seq[:2, -tail:, 5]).mean(dim=1)
        dir_mid = (raw_seq[:2, -tail:, 12] - raw_seq[:2, -tail:, 9]).mean(dim=1)
        cos_finger_ang = torch.dot(dir_idx, dir_mid) / (
            torch.linalg.norm(dir_idx) * torch.linalg.norm(dir_mid)
        ).clamp(min=1e-6)
        finger_angle_deg = float(
            torch.rad2deg(torch.acos(cos_finger_ang.clamp(-1.0, 1.0))).item()
        )

        geo = {
            "r_idx": r_idx,
            "r_mid": r_mid,
            "r_ring": r_ring,
            "r_pinky": r_pinky,
            "tip_gap": tip_gap,
            "angle_deg": finger_angle_deg,
        }
        is_single_point_pose = self._is_single_point_pose(geo)

        peace_angle_lo, peace_angle_hi = self.peace_angle_deg
        is_ok_pinch_pose = pinch_dist <= 0.38 and r_three >= 1.38 and (r_three - r_idx) >= 0.18
        is_fist_pose = (
            open_end <= 1.15 and r_max4 <= 1.32 and r_idx <= self.fist_max_index_ratio
        )
        is_open_palm_pose = open_end >= 1.48 and r_min4 >= 1.25 and pinch_dist >= 0.40
        is_peace_pose = (
            r_front2 >= 1.45
            and r_back2 <= 1.25
            and (r_front2 - r_back2) >= 0.45
            and tip_gap >= self.peace_min_tip_gap
            and peace_angle_lo <= finger_angle_deg <= peace_angle_hi
            and not is_single_point_pose
        )

        # Check active return-stroke guard for this hand (clears quickly after a brief stationary pause)
        suppressed_opposite: str | None = None
        if hand is not None and hand in self._swipe_guard:
            prev_lbl, prev_ts, still_cnt = self._swipe_guard[hand]
            if (ts - prev_ts) > 1.35:
                self._swipe_guard.pop(hand, None)
            elif motion_energy < 0.05:
                still_cnt += 1
                if still_cnt >= 5:
                    self._swipe_guard.pop(hand, None)
                else:
                    self._swipe_guard[hand] = (prev_lbl, prev_ts, still_cnt)
                    suppressed_opposite = OPPOSITE_GESTURES.get(prev_lbl)
            else:
                self._swipe_guard[hand] = (prev_lbl, prev_ts, 0)
                suppressed_opposite = OPPOSITE_GESTURES.get(prev_lbl)

        weights = torch.ones_like(probs)
        for i, lbl in enumerate(self.labels):
            if lbl == "dynamic_swipe_right":
                # Require genuine screen-right displacement (dx <= -0.08) and horizontal dominance
                if dx > -move_thresh or abs_dx < 1.10 * abs_dy:
                    weights[i] *= 0.10
                elif pca_boost == "dynamic_swipe_right" and lbl != suppressed_opposite:
                    weights[i] *= 2.0
                elif pca_boost is not None:
                    weights[i] *= 0.10
            elif lbl == "dynamic_swipe_left":
                # Require genuine screen-left displacement (dx >= +0.08) and horizontal dominance
                if dx < move_thresh or abs_dx < 1.10 * abs_dy:
                    weights[i] *= 0.10
                elif pca_boost == "dynamic_swipe_left" and lbl != suppressed_opposite:
                    weights[i] *= 2.0
                elif pca_boost is not None:
                    weights[i] *= 0.10
            elif lbl == "dynamic_swipe_up":
                # Require genuine upward displacement (dy <= -0.08) and vertical dominance
                if dy > -move_thresh or abs_dy < 1.10 * abs_dx:
                    weights[i] *= 0.10
                elif pca_boost == "dynamic_swipe_up" and lbl != suppressed_opposite:
                    weights[i] *= 2.0
                elif pca_boost is not None:
                    weights[i] *= 0.10
            elif lbl == "dynamic_swipe_down":
                # Require genuine downward displacement (dy >= +0.08) and vertical dominance
                if dy < move_thresh or abs_dy < 1.10 * abs_dx:
                    weights[i] *= 0.10
                elif pca_boost == "dynamic_swipe_down" and lbl != suppressed_opposite:
                    weights[i] *= 2.0
                elif pca_boost is not None:
                    weights[i] *= 0.10
            elif lbl == "dynamic_push":
                if not is_genuine_push:
                    weights[i] *= 0.01 if is_in_place_finger_flex else 0.06
            elif lbl == "dynamic_pull":
                if not is_genuine_pull:
                    weights[i] *= 0.01 if is_in_place_finger_flex else 0.06
            elif lbl == "dynamic_grab_close":
                # Genuine grab must actually close fingers and end relatively closed
                # ... and must not ride on a clear directional stroke (P0-3)
                if open_end > 1.50 or max_close_drop < 0.14 or is_clear_translation:
                    weights[i] *= 0.12
            elif lbl == "static_ok_pinch":
                # Genuine OK pinch requires thumb+index close AND middle/ring/pinky extended above index
                if not is_ok_pinch_pose:
                    weights[i] *= 0.06
                elif not is_strong_translation_or_zoom:
                    weights[i] *= 1.35
            elif lbl == "static_fist":
                if open_end > 1.28 or is_peace_pose:
                    weights[i] *= 0.08
                elif is_fist_pose and not is_strong_translation_or_zoom and disp_xy < 0.6 * palm_scale_med:
                    weights[i] *= 3.0 if is_in_place_finger_flex else 1.35
                elif is_clear_translation:
                    # Half-closed hand at the end of a clear stroke is a swipe, not a fist hold.
                    weights[i] *= 0.10
                if lbl == "static_fist" and is_clear_translation:
                    # Any clear directional stroke demotes fist further (adversarial
                    # priors give fist a 12x head start; one x0.08 is not enough).
                    weights[i] *= 0.30
            elif lbl == "static_open_palm":
                if open_end < 1.32 or r_min4 < 1.05 or is_ok_pinch_pose:
                    weights[i] *= 0.08
                elif is_open_palm_pose and not is_strong_translation_or_zoom and not is_clear_translation:
                    weights[i] *= 3.0 if is_in_place_finger_flex else 1.35
            elif lbl == "static_peace":
                # Genuine peace requires index+middle extended AND ring+pinky curled
                if not is_peace_pose:
                    weights[i] *= 0.06
                elif not is_strong_translation_or_zoom:
                    weights[i] *= 1.35

            # issue-07 P0: a single extended index finger must never be read as fist / peace / OK.
            # These multipliers stack on top of the pose branches above (e.g. fist 0.08 * 0.05).
            if is_single_point_pose and not is_strong_translation_or_zoom:
                if lbl in ("static_fist", "static_peace"):
                    weights[i] *= 0.05
                elif lbl == "static_ok_pinch":
                    weights[i] *= 0.10

            # During strong translation/zoom, damp static labels so dynamic gestures fire crisply
            if lbl.startswith("static_") and (is_strong_translation_or_zoom or is_clear_translation):
                weights[i] *= 0.35

            # Return-stroke suppression: damp opposite direction immediately after a swipe/push/pull
            if suppressed_opposite is not None and lbl == suppressed_opposite:
                weights[i] *= 0.06

            # Suppress dynamic labels when hand is practically stationary
            if lbl.startswith("dynamic_") and motion_energy < 0.055 and max_close_drop < 0.18:
                weights[i] *= 0.30

            # Cross-direction penalty: a stroke with a clear principal axis is ONE
            # direction -- rival swipes must not survive an adversarial prior head start.
            if lbl.startswith("dynamic_swipe") and pca_boost is not None and lbl != pca_boost:
                weights[i] *= 0.03

        adjusted = probs * weights
        # During rapid in-place fist <-> open_palm cycling (stationary wrist), ensure the physically
        # observed end pose (fist or open palm) gets a clean floor so raw push/pull softmax saturation
        # from small training sets cannot drown out the true static pose.
        if is_in_place_finger_flex and not is_strong_translation_or_zoom:
            for i, lbl in enumerate(self.labels):
                if lbl == "static_fist" and is_fist_pose:
                    adjusted[i] = max(float(adjusted[i].item()), 0.18)
                elif lbl == "static_open_palm" and is_open_palm_pose:
                    adjusted[i] = max(float(adjusted[i].item()), 0.18)
        denom = float(adjusted.sum().item())
        return adjusted / denom if denom > 1e-8 else probs

    @torch.inference_mode()
    def predict_batch(self, seqs_by_hand: dict[str, torch.Tensor]) -> dict[str, PredictionResult]:
        """Run one batched forward pass for 1 or more hands (e.g. Left + Right -> Batch=2)."""
        if not seqs_by_hand:
            return {}
        start = time.perf_counter()
        hand_names = list(seqs_by_hand.keys())
        feats: list[torch.Tensor] = []
        drs: list[torch.Tensor] = []
        energies: list[float] = []

        for hand in hand_names:
            feat, dr = self.preprocessor(seqs_by_hand[hand])
            feats.append(feat)
            drs.append(dr)
            energies.append(float(dr.mean().item()))

        x = torch.stack(feats, dim=0).to(self.device)
        dr_batch = torch.stack(drs, dim=0).to(self.device)

        logits = self._forward(x, dr_batch)
        probs_batch = torch.softmax(logits, dim=-1).cpu()
        now = time.perf_counter()
        latency_ms = (now - start) * 1000.0

        results: dict[str, PredictionResult] = {}
        for i, hand in enumerate(hand_names):
            refined = self._apply_kinematic_prior(
                seqs_by_hand[hand],
                probs_batch[i],
                energies[i],
                hand=hand,
                now=now,
            )
            smoothed = self._update_ema(hand, refined)
            unknown = self._single_point_fallback(seqs_by_hand[hand]) or self._is_ood_result(
                smoothed
            )
            res = self._format_result(smoothed, energies[i], latency_ms, unknown=unknown)
            if res.label in OPPOSITE_GESTURES and res.confidence >= 0.58:
                self._swipe_guard[hand] = (res.label, now, 0)
            results[hand] = res
        return results

    def save_checkpoint(self, path: str | Path, data_cfg: DataConfig) -> Path:
        ckpt_path = Path(path)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        cpu_state = {k: v.detach().cpu() for k, v in self.model.state_dict().items()}
        payload = {
            "model_state": cpu_state,
            "model_cfg": self.model.cfg.model_dump(),
            "data_cfg": data_cfg.model_dump(),
            "labels": self.labels,
            "in_channels": self.preprocessor.out_channels,
        }
        tmp_path = ckpt_path.with_suffix(ckpt_path.suffix + ".tmp")
        torch.save(payload, tmp_path)
        tmp_path.replace(ckpt_path)
        return ckpt_path

    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path,
        device: torch.device,
        pick_device_by_latency: bool = False,
    ) -> tuple[GestureRecognizer, DataConfig]:
        if pick_device_by_latency:
            device = cls._pick_fastest_device(path)
        payload = torch.load(Path(path), map_location=device, weights_only=False)
        model_cfg = ModelConfig.model_validate(payload["model_cfg"])
        data_cfg = DataConfig.model_validate(payload["data_cfg"])
        labels: list[str] = list(payload["labels"])
        in_channels: int = int(payload["in_channels"])

        spec: HandSkeletonSpec = get_skeleton_spec(data_cfg.skeleton_type)
        base_ch = 6 if data_cfg.use_bone_fusion else 3
        use_velocity = data_cfg.use_velocity or (in_channels == base_ch + 3)
        preprocessor = SkeletonPreprocessor(
            spec=spec,
            use_bone_fusion=data_cfg.use_bone_fusion,
            scale_floor=data_cfg.norm_scale_floor,
            use_velocity=use_velocity,
        )
        model = UnifiedGestureGCN(cfg=model_cfg, spec=spec, in_channels=in_channels)
        model.load_state_dict(payload["model_state"])
        recognizer = cls(
            model=model,
            preprocessor=preprocessor,
            labels=labels,
            device=device,
        )
        recognizer.compile_for_inference(data_cfg.seq_len)
        return recognizer, data_cfg

    @classmethod
    def _pick_fastest_device(cls, path: str | Path) -> torch.device:
        """Choose between CPU and CUDA by measured B=1 serving-path latency (P0-5).

        Small GCNs are often slower on CUDA than CPU for single-sample interactive
        inference, especially after TorchScript tracing, so each candidate device is
        benchmarked through the exact compiled forward the recognizer would serve.
        """
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        model_cfg = ModelConfig.model_validate(payload["model_cfg"])
        data_cfg = DataConfig.model_validate(payload["data_cfg"])
        labels: list[str] = list(payload["labels"])
        in_channels = int(payload["in_channels"])
        spec = get_skeleton_spec(data_cfg.skeleton_type)
        base_ch = 6 if data_cfg.use_bone_fusion else 3
        use_velocity = data_cfg.use_velocity or (in_channels == base_ch + 3)
        preprocessor = SkeletonPreprocessor(
            spec=spec,
            use_bone_fusion=data_cfg.use_bone_fusion,
            scale_floor=data_cfg.norm_scale_floor,
            use_velocity=use_velocity,
        )
        model = UnifiedGestureGCN(cfg=model_cfg, spec=spec, in_channels=in_channels)
        model.load_state_dict(payload["model_state"])

        from gesture_gcn.engine.trainer import median_forward_ms

        candidates = [torch.device("cpu")]
        if torch.cuda.is_available():
            candidates.append(torch.device("cuda"))
        best_device = candidates[0]
        best_ms = float("inf")
        seq_len = data_cfg.seq_len
        for cand in candidates:
            try:
                probe = cls(
                    model=copy.deepcopy(model),
                    preprocessor=preprocessor,
                    labels=labels,
                    device=cand,
                )
                probe.compile_for_inference(seq_len)
                x = torch.zeros(1, in_channels, seq_len, spec.num_joints, device=cand)
                dr = torch.zeros(1, 3, spec.num_joints, device=cand)
                ms = median_forward_ms(probe._forward, x, dr)
            except Exception as exc:  # noqa: BLE001 - any device/compile failure skips the candidate
                warnings.warn(f"device probe failed for {cand}: {exc}")
                continue
            if ms < best_ms:
                best_ms = ms
                best_device = cand
        return best_device
