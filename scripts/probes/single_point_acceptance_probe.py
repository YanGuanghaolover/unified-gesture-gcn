"""Synthetic acceptance probe for issue-07/08 (single finger, combos, thumbs-up vs fist).

Builds randomised 21-joint hand poses - pointing index finger, V sign, fist,
OK pinch, non-fist finger combinations, thumbs-up and its adversarial
thumb-alongside fist - feeds them through
`GestureRecognizer._apply_kinematic_prior`, and reports how often the rule
layer still mislabels a non-fist hand as fist.

Also replays the end-to-end "unknown" decision (single-point fallback + OOD
gate) that `predict_batch` applies on top of the smoothed distribution.

Usage:
    python scripts/probes/single_point_acceptance_probe.py
"""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from gesture_gcn.inference.recognizer import UNKNOWN_LABEL, GestureRecognizer  # noqa: E402

LABELS = [
    "static_open_palm",
    "static_fist",
    "static_ok_pinch",
    "static_peace",
    "dynamic_swipe_right",
    "dynamic_swipe_left",
    "dynamic_swipe_up",
    "dynamic_swipe_down",
    "dynamic_push",
    "dynamic_pull",
    "dynamic_grab_close",
    "static_idle",
]

# MediaPipe-topology hand in palm units (wrist at origin, +y towards the fingers).
BASE: dict[int, tuple[float, float]] = {
    0: (0.00, 0.00),
    1: (-0.15, 0.35), 2: (-0.35, 0.65), 3: (-0.55, 0.85), 4: (-0.70, 1.00),
    5: (0.25, 1.00), 6: (0.28, 1.70), 7: (0.30, 2.20), 8: (0.32, 2.60),
    9: (0.05, 1.05), 10: (0.05, 1.85), 11: (0.05, 2.45), 12: (0.05, 2.90),
    13: (-0.15, 1.00), 14: (-0.15, 1.75), 15: (-0.15, 2.30), 16: (-0.15, 2.70),
    17: (-0.35, 0.95), 18: (-0.38, 1.50), 19: (-0.40, 1.90), 20: (-0.42, 2.20),
}

FINGERS = {
    "index": (5, 6, 7, 8),
    "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16),
    "pinky": (17, 18, 19, 20),
}
CURLED_TIP = {
    "index": (0.02, 1.02),
    "middle": (0.00, 1.00),
    "ring": (-0.10, 1.02),
    "pinky": (-0.28, 1.05),
}

# Scenario definitions: per finger either "open" or an explicit tip target.
SCENARIOS: dict[str, dict[str, object]] = {
    "single_point": {
        "index": "open", "middle": "curl", "ring": "curl", "pinky": "curl",
    },
    "peace": {
        "index": "open", "middle": (1.20, 2.40), "ring": "curl", "pinky": "curl",
    },
    "fist": {
        "index": "curl", "middle": "curl", "ring": "curl", "pinky": "curl",
    },
    "ok_pinch": {
        "index": (0.20, 1.60), "middle": "open", "ring": "open", "pinky": "open",
        "thumb_tip": (0.18, 1.55),
    },
    # Non-fist combinations (the main complaint of this fix): any single or mixed
    # extended-finger configuration must never win as fist / grab / fist-floor.
    "ring_only": {
        "index": "curl", "middle": "curl", "ring": "open", "pinky": "curl",
    },
    "pinky_only": {
        "index": "curl", "middle": "curl", "ring": "curl", "pinky": "open",
    },
    "middle_only": {
        "index": "curl", "middle": "open", "ring": "curl", "pinky": "curl",
    },
    "index_pinky": {
        "index": "open", "middle": "curl", "ring": "curl", "pinky": "open",
    },
    "index_middle_ring": {
        "index": "open", "middle": "open", "ring": "open", "pinky": "curl",
    },
    "middle_ring": {
        "index": "curl", "middle": "open", "ring": "open", "pinky": "curl",
    },
    # Thumbs-up (点赞) and its adversarial fist variant: the raised-thumb track
    # of issue-08. A thumbs-up curls all four fingers but raises the thumb
    # straight along the palm axis; the alongside variant keeps the thumb
    # straight and axis-aligned but glued to the finger mass (clearance gate).
    "thumbs_up": {
        "index": "curl", "middle": "curl", "ring": "curl", "pinky": "curl",
        "thumb_tip": (0.46, 1.46),
    },
    "fist_thumb_alongside": {
        "index": "curl", "middle": "curl", "ring": "curl", "pinky": "curl",
        "thumb_tip": (0.20, 1.15),
    },
}


def _pose(spec: dict[str, object]) -> dict[int, tuple[float, float]]:
    pts = dict(BASE)
    for finger, joints in FINGERS.items():
        want = spec.get(finger, "curl")
        mcp, pip = joints[0], joints[1]
        anchor = BASE[mcp]
        if want == "open":
            continue
        target = CURLED_TIP[finger] if want == "curl" else want
        # Real fingers curl at the DIP/TIP joints while the PIP stays near the
        # MCP row; folding PIP itself turns the whole chain into a straight
        # collapsed segment (chord/path ~ 1.0), which no real fist looks like.
        pts[pip] = BASE[pip]
        for frac, joint in zip((0.30, 1.0), joints[2:]):
            pts[joint] = (
                BASE[pip][0] + (target[0] - BASE[pip][0]) * frac,
                BASE[pip][1] + (target[1] - BASE[pip][1]) * frac,
            )
    thumb_tip = spec.get("thumb_tip")
    if thumb_tip is not None:
        anchor = BASE[1]
        for frac, joint in zip((0.35, 0.7, 1.0), (2, 3, 4)):
            pts[joint] = (
                anchor[0] + (thumb_tip[0] - anchor[0]) * frac,
                anchor[1] + (thumb_tip[1] - anchor[1]) * frac,
            )
    return pts


def _to_seq(
    pts: dict[int, tuple[float, float]],
    *,
    scale: float,
    angle_deg: float,
    offset: tuple[float, float],
    noise: float,
    rng: random.Random,
    t_len: int = 24,
    ramp_frames: int = 0,
) -> torch.Tensor:
    """Stack `t_len` frames; `ramp_frames` closes the fingers at the start."""
    cos_a = math.cos(math.radians(angle_deg))
    sin_a = math.sin(math.radians(angle_deg))
    frames = []
    for i in range(t_len):
        mix = 1.0
        if ramp_frames and i < ramp_frames:
            mix = 0.55 + 0.45 * (i / ramp_frames)
        pts_i = {}
        for joint, (x, y) in pts.items():
            rx = x * cos_a - y * sin_a
            ry = x * sin_a + y * cos_a
            if ramp_frames and i < ramp_frames and joint in (6, 7, 8, 10, 11, 12):
                base_x, base_y = BASE[joint]
                rx = (base_x * (1.0 - mix) + x * mix) * 1.0
                ry = (base_y * (1.0 - mix) + y * mix) * 1.0
                rx = rx * cos_a - ry * sin_a
                ry = rx * sin_a + ry * cos_a
            px = rx * scale + offset[0] + rng.gauss(0.0, noise)
            py = ry * scale + offset[1] + rng.gauss(0.0, noise)
            pts_i[joint] = (px, py)
        frame = torch.zeros(3, 21)
        for joint, (px, py) in pts_i.items():
            frame[0, joint] = px
            frame[1, joint] = py
        frames.append(frame)
    return torch.stack(frames, dim=1)  # (3, T, 21)


def make_stub() -> GestureRecognizer:
    rec = object.__new__(GestureRecognizer)
    rec._use_kinematic_prior = True
    rec._swipe_guard = {}
    rec.labels = LABELS
    rec.single_point_min_index_ratio = 1.45
    rec.single_point_max_other_ratio = 1.30
    rec.single_point_min_tip_gap = 1.00
    rec.single_point_min_angle_deg = 35.0
    rec.nonfist_min_ratio = 1.45
    rec.nonfist_min_straightness = 0.85
    rec.nonfist_fist_weight = 0.04
    rec.thumb_min_tip_clearance = 0.38
    rec.thumb_axis_min_cos = 0.82
    rec.peace_min_tip_gap = 0.80
    rec.peace_angle_deg = (25.0, 75.0)
    rec.fist_max_index_ratio = 1.30
    rec.ood_max_confidence = 0.60
    rec.ood_min_margin = 0.15
    rec._static_taxonomy = any(lbl.startswith("static_") for lbl in LABELS)
    rec._single_point_label = None
    return rec


def main() -> int:
    rec = make_stub()
    uniform = torch.full((len(LABELS),), 1.0 / len(LABELS))
    truth = {
        "single_point": None,          # no pointing class: must not be fist/peace
        "peace": "static_peace",
        "fist": "static_fist",
        "ok_pinch": "static_ok_pinch",
        # Non-fist combos: the window must degrade to unknown/static_idle -- anything
        # else (fist in particular) is a failure of this fix.
        "ring_only": UNKNOWN_LABEL,
        "pinky_only": UNKNOWN_LABEL,
        "middle_only": UNKNOWN_LABEL,
        "index_pinky": UNKNOWN_LABEL,
        "index_middle_ring": UNKNOWN_LABEL,
        "middle_ring": UNKNOWN_LABEL,
        "thumbs_up": UNKNOWN_LABEL,
        "fist_thumb_alongside": "static_fist",
    }
    counts = {
        "single_point": 50, "peace": 30, "fist": 30, "ok_pinch": 30,
        "ring_only": 40, "pinky_only": 40, "middle_only": 40,
        "index_pinky": 40, "index_middle_ring": 40, "middle_ring": 40,
        "thumbs_up": 40, "fist_thumb_alongside": 30,
    }

    failures: list[str] = []
    for name, n in counts.items():
        rng = random.Random(20261203 + len(name))
        pose = _pose(SCENARIOS[name])
        hit = 0
        idle = 0
        winner_hist: dict[str, int] = {}
        for k in range(n):
            seq = _to_seq(
                pose,
                scale=rng.uniform(0.16, 0.27),
                angle_deg=rng.uniform(-18.0, 18.0),
                offset=(rng.uniform(0.30, 0.62), rng.uniform(0.34, 0.62)),
                noise=rng.uniform(0.0008, 0.0045),
                rng=rng,
                ramp_frames=8 if name == "single_point" else 0,
            )
            out = rec._apply_kinematic_prior(seq, uniform.clone(), 0.02)
            winner = LABELS[int(out.argmax().item())]
            winner_hist[winner] = winner_hist.get(winner, 0) + 1

            unknown = rec._single_point_fallback(seq) or rec._is_ood_result(out)
            final = UNKNOWN_LABEL if unknown else winner

            want = truth[name]
            if want is None:
                ok = winner not in ("static_fist", "static_peace")
            else:
                ok = winner == want
            idle += int(final == UNKNOWN_LABEL)
            hit += int(ok)
            if not ok:
                failures.append(f"FAIL {name}#{k}: got={winner} ({float(out.max()):.3f})")

        rate = 100.0 * hit / n
        extra = ""
        if name == "single_point":
            extra = f" | suppressed-to-idle {idle}/{n} ({100.0 * idle / n:.0f}%)"
        elif want == UNKNOWN_LABEL:
            extra = f" | final-idle {idle}/{n} ({100.0 * idle / n:.0f}%)"
        print(
            f"{name:12s} {hit}/{n} ({rate:5.1f}%){extra} | winners="
            f"{dict(sorted(winner_hist.items(), key=lambda kv: -kv[1]))}"
        )

    if failures:
        print("--- failures (first 20) ---")
        for line in failures[:20]:
            print(line)
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
