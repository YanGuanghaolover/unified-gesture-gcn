"""Synthetic trajectory regression probe for the kinematic prior (P0 fixes).

Builds synthetic 21-joint swipe trajectories (direction x amplitude x arc shape
x hand scale x end-curl) plus in-place fist/palm controls, feeds them through
GestureRecognizer._apply_kinematic_prior, and reports per-scenario winners.

Usage:
    python scripts/probes/swipe_regression_probe.py
"""

from __future__ import annotations

import sys

import torch

from gesture_gcn.inference.recognizer import GestureRecognizer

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

# Rough MediaPipe-topology hand template in palm units (wrist at origin, +y down).
OPEN_TMPL: list[tuple[float, float, float]] = [
    (0.00, 0.00, 0.00),   # 0 wrist
    (-0.15, 0.35, 0.00),  # 1 thumb CMC
    (-0.35, 0.65, 0.00),
    (-0.55, 0.85, 0.00),
    (-0.70, 1.00, 0.00),  # 4 thumb tip
    (0.25, 1.00, 0.00),   # 5 index MCP
    (0.28, 1.70, 0.00),
    (0.30, 2.20, 0.00),
    (0.32, 2.60, 0.00),   # 8 index tip
    (0.05, 1.05, 0.00),   # 9 middle MCP
    (0.05, 1.85, 0.00),
    (0.05, 2.45, 0.00),
    (0.05, 2.90, 0.00),   # 12 middle tip
    (-0.15, 1.00, 0.00),  # 13 ring MCP
    (-0.15, 1.75, 0.00),
    (-0.15, 2.30, 0.00),
    (-0.15, 2.70, 0.00),  # 16 ring tip
    (-0.35, 0.95, 0.00),  # 17 pinky MCP
    (-0.38, 1.50, 0.00),
    (-0.40, 1.90, 0.00),
    (-0.42, 2.20, 0.00),  # 20 pinky tip
]

TIP_JOINTS = (4, 8, 12, 16, 20)
PIPE_JOINTS = (6, 10, 14, 18)


def _hand_frame(openness: float, palm_scale: float, wx: float, wy: float) -> torch.Tensor:
    """One frame of 21 joints (3, N) with fingers interpolated open(1.0) -> fist(0.0)."""
    pts = []
    for j, (x, y, _z) in enumerate(OPEN_TMPL):
        if j in TIP_JOINTS:
            fx = -0.05
            fy = 1.05
        elif j in PIPE_JOINTS:
            fx = -0.02
            fy = 1.02
        else:
            fx = x
            fy = y
        px = x * openness + fx * (1.0 - openness)
        py = y * openness + fy * (1.0 - openness)
        pts.append((px * palm_scale + wx, py * palm_scale + wy, 0.0))
    return torch.tensor(pts, dtype=torch.float32).transpose(0, 1)  # (3, 21)


def _curve(n: int, ease: bool = True) -> list[float]:
    ts = [i / (n - 1) for i in range(n)]
    if ease:
        return [0.5 - 0.5 * __import__("math").cos(__import__("math").pi * t) for t in ts]
    return ts


def build_swipe(
    axis: str,           # "h" or "v"
    sign: int,           # +1 or -1 (screen direction per existing conventions)
    amp: float,
    slope: float,        # tilt as fraction of amp
    bow: float,          # arc bump as fraction of amp
    scale_factor: float,
    curl: float,         # end-of-stroke finger curl amount 0..1
    t_len: int = 24,
) -> torch.Tensor:
    base_scale = 0.20 * scale_factor
    wrist = _curve(t_len)
    frames = []
    for i, w in enumerate(wrist):
        travel = sign * amp * w
        tilt = slope * amp * (i / (t_len - 1))
        bump = bow * amp * __import__("math").sin(__import__("math").pi * (i / (t_len - 1)))
        openness = 1.0
        if curl > 0.0 and i >= t_len - 6:
            openness = 1.0 - curl * (i - (t_len - 7)) / 6.0
        if axis == "h":
            wx = travel
            wy = tilt + bump
        else:
            wx = tilt + bump
            wy = travel
        frames.append(_hand_frame(openness, base_scale, wx, wy))
    return torch.stack(frames, dim=1)  # (3, T, 21)


def build_in_place_flex(t_len: int = 24) -> torch.Tensor:
    frames = []
    for i in range(t_len):
        openness = 1.0 if i < t_len // 2 else max(0.0, 1.0 - (i - t_len // 2 + 1) / 6.0)
        jitter_x = 0.004 * __import__("math").sin(i)
        frames.append(_hand_frame(openness, 0.20, jitter_x, 0.0))
    return torch.stack(frames, dim=1)


def build_open_palm_hold(t_len: int = 24) -> torch.Tensor:
    """In-place open->open hold: fingers start half closed, fully open by mid-clip, keep open."""
    frames = []
    for i in range(t_len):
        if i < 4:
            openness = 0.45 + 0.55 * (i / 4.0)
        else:
            openness = 1.0
        jitter_x = 0.004 * __import__("math").sin(i)
        frames.append(_hand_frame(openness, 0.20, jitter_x, 0.0))
    return torch.stack(frames, dim=1)


def make_stub() -> GestureRecognizer:
    rec = object.__new__(GestureRecognizer)
    rec._use_kinematic_prior = True
    rec._swipe_guard = {}
    rec.labels = LABELS
    # issue-07 geometry / open-set thresholds read by _apply_kinematic_prior.
    # Keep in sync with GestureRecognizer.__init__ defaults.
    rec.single_point_min_index_ratio = 1.45
    rec.single_point_max_other_ratio = 1.30
    rec.single_point_min_tip_gap = 1.00
    rec.single_point_min_angle_deg = 35.0
    rec.nonfist_min_ratio = 1.45
    rec.nonfist_min_straightness = 0.85
    rec.nonfist_fist_weight = 0.04
    # issue-08 thumbs-up track (closed thumbs here never pass these gates).
    rec.thumb_min_tip_clearance = 0.38
    rec.thumb_axis_min_cos = 0.82
    rec.peace_min_tip_gap = 0.80
    rec.peace_angle_deg = (25.0, 75.0)
    rec.fist_max_index_ratio = 1.30
    rec.ood_max_confidence = 0.60
    rec.ood_min_margin = 0.15
    rec._static_taxonomy = any(lbl.startswith("static_") for lbl in LABELS)
    rec._single_point_label = None
    rec._unknown_label = "static_idle"
    return rec


def run_matrix() -> int:
    rec = make_stub()
    uniform = torch.full((len(LABELS),), 1.0 / len(LABELS))
    adversarial = torch.full((len(LABELS),), 0.02)
    adversarial[LABELS.index("static_fist")] = 0.40
    adversarial[LABELS.index("dynamic_swipe_up")] = 0.25

    swipe_idx = {name: i for i, name in enumerate(LABELS)}

    def check_swipe_margins(out: torch.Tensor, truth: str) -> list[str]:
        """Return issues if the true swipe loses to a static/grab rival or a rival swipe."""
        true_idx = swipe_idx[truth]
        issues = []
        true_p = float(out[true_idx].item())
        for name in ("static_fist", "static_open_palm", "dynamic_grab_close"):
            if float(out[swipe_idx[name]].item()) >= true_p:
                issues.append(f"{name}>=truth")
        for name in swipe_idx:
            rival_p = float(out[swipe_idx[name]].item())
            if (
                name.startswith("dynamic_swipe_")
                and name != truth
                and rival_p > 0.25 * true_p
            ):
                issues.append(f"{name}>25%truth")
        return issues

    swipe_true = {
        ("h", +1): "dynamic_swipe_left",
        ("h", -1): "dynamic_swipe_right",
        ("v", +1): "dynamic_swipe_down",
        ("v", -1): "dynamic_swipe_up",
    }

    scenarios: list[tuple[str, torch.Tensor, float, str, torch.Tensor]] = []
    arcs = [(0.0, 0.0), (0.35, 0.0), (0.6, 0.0), (0.35, 0.3), (0.6, 0.3), (0.8, 0.0)]
    for axis in ("h", "v"):
        for sign in (+1, -1):
            for amp in (0.075, 0.18, 0.30):
                for slope, bow in arcs:
                    for sf in (1.0, 0.55):
                        for curl in (0.0, 0.5):
                            seq = build_swipe(axis, sign, amp, slope, bow, sf, curl)
                            tag = f"{axis}{sign:+d} amp{amp} slope{slope} bow{bow} sf{sf} curl{curl}"
                            scenarios.append((tag, seq, 0.10, swipe_true[(axis, sign)], uniform))
                            scenarios.append((tag + " ADV", seq, 0.10, swipe_true[(axis, sign)], adversarial))

    controls = [
        ("in_place_flex", build_in_place_flex(), 0.06, "static_fist", adversarial),
        ("open_palm_hold", build_open_palm_hold(), 0.02, "static_open_palm", uniform),
    ]

    failures: list[str] = []
    n_pass = 0
    margin_fail: dict[str, int] = {}
    winner_fail: dict[str, int] = {}
    for tag, seq, energy, truth, probs in scenarios:
        out = rec._apply_kinematic_prior(seq, probs.clone(), energy, hand=None, now=None)
        winner = LABELS[int(out.argmax().item())]
        issues = check_swipe_margins(out, truth)
        ok = winner == truth and not issues
        n_pass += int(ok)
        if winner != truth:
            key = winner.replace("dynamic_", "").replace("static_", "")
            winner_fail[key] = winner_fail.get(key, 0) + 1
        for issue in issues:
            base = issue.split(">")[0].split(">=")[0]
            margin_fail[base] = margin_fail.get(base, 0) + 1
        if not ok:
            failures.append(f"FAIL {tag}: want={truth} got={winner}({out.max().item():.3f}) truth_p={out[LABELS.index(truth)].item():.3f} issues={issues}")
    control_results = []
    for tag, seq, energy, truth, probs in controls:
        out = rec._apply_kinematic_prior(seq, probs.clone(), energy, hand=None, now=None)
        winner = LABELS[int(out.argmax().item())]
        control_results.append(f"{'PASS' if winner == truth else 'FAIL'} {tag}: got={winner}")
        if winner != truth:
            failures.append(f"CONTROL-FAIL {tag}: want={truth} got={winner}")

    total = len(scenarios)
    rate = 100.0 * n_pass / total
    print(f"swipe matrix: {n_pass}/{total} passed ({rate:.1f}%)")
    print(f"winner-fail by predicted: {dict(sorted(winner_fail.items(), key=lambda kv: -kv[1]))}")
    print(f"margin-fail by rival: {dict(sorted(margin_fail.items(), key=lambda kv: -kv[1]))}")
    for line in control_results:
        print(line)
    if failures:
        print("--- failures (first 30) ---")
        for line in failures[:30]:
            print(line)
    return 0 if (rate >= 90.0 and not failures) else 1


if __name__ == "__main__":
    sys.exit(run_matrix())
