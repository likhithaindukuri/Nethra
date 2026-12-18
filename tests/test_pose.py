"""Tests for guided-capture head-pose logic, using a simple 3D face model.

Coordinates: x = image right (the person's LEFT when they face the camera),
y = image down, z = towards the camera. Run:  python -m pytest -q
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cctvface import config  # noqa: E402
from cctvface.face_engine import DetectedFace  # noqa: E402
from cctvface.pose import STEPS, Baseline, GuidedCapture, check_step, estimate_pose  # noqa: E402

# eyes, nose tip, mouth corners (cm, head-centred)
MODEL = {
    "eye_r": (-3.15, 0.0, 0.0), "eye_l": (3.15, 0.0, 0.0),
    "nose": (0.0, 4.0, 2.5),
    "mouth_r": (-2.5, 7.0, 1.0), "mouth_l": (2.5, 7.0, 1.0),
}
FRAME_W, FRAME_H = 1280, 720


def face_row(turn_left_deg=0.0, up_deg=0.0, roll_deg=0.0, scale=14.0, center=(640, 330)):
    """YuNet-style row for a head turned to its left / tilted up / rolled."""
    a, b, r = map(math.radians, (turn_left_deg, up_deg, roll_deg))
    pts = {}
    for k, (x, y, z) in MODEL.items():
        x, z = x * math.cos(a) + z * math.sin(a), -x * math.sin(a) + z * math.cos(a)  # yaw
        y, z = y * math.cos(b) - z * math.sin(b), y * math.sin(b) + z * math.cos(b)   # pitch (chin up)
        x, y = x * math.cos(r) - y * math.sin(r), x * math.sin(r) + y * math.cos(r)   # roll
        pts[k] = (center[0] + x * scale, center[1] + (y - 3.5) * scale)
    xs = [p[0] for p in pts.values()]
    ys = [p[1] for p in pts.values()]
    w = (max(xs) - min(xs)) * 1.6
    h = (max(ys) - min(ys)) * 2.4
    box = (center[0] - w / 2, center[1] - h / 2, w, h)
    lm = [c for k in ("eye_r", "eye_l", "nose", "mouth_r", "mouth_l") for c in pts[k]]
    return np.array(list(box) + lm + [0.95], np.float32)


def faces_for(**kw):
    row = face_row(**kw)
    box = tuple(int(round(v)) for v in row[:4])
    return [DetectedFace(box, 0.95, row)]


def test_straight_pose_is_centred():
    p = estimate_pose(face_row())
    assert abs(p.yaw) < 1e-6
    assert 0.4 < p.pitch < 0.7


def test_turn_left_is_positive_yaw_and_right_negative():
    assert estimate_pose(face_row(turn_left_deg=25)).yaw > 0.12
    assert estimate_pose(face_row(turn_left_deg=-25)).yaw < -0.12


def test_tilt_up_lowers_pitch():
    base = estimate_pose(face_row()).pitch
    assert base - estimate_pose(face_row(up_deg=20)).pitch > 0.08
    assert estimate_pose(face_row(up_deg=-20)).pitch > base  # looking down


def test_roll_does_not_fake_a_turn():
    p = estimate_pose(face_row(roll_deg=20))
    assert abs(p.yaw) < 1e-4


def test_landmark_order_does_not_matter():
    row = face_row(turn_left_deg=25)
    swapped = row.copy()
    swapped[4:8] = np.concatenate([row[6:8], row[4:6]])
    assert abs(estimate_pose(swapped).yaw - estimate_pose(row).yaw) < 1e-6


def test_check_step_messages():
    ok, _, p = check_step("straight", faces_for(), FRAME_W, FRAME_H, None)
    assert ok
    base = Baseline(p.yaw, p.pitch)
    assert check_step("left", faces_for(turn_left_deg=30), FRAME_W, FRAME_H, base)[0]
    ok, msg, _ = check_step("left", faces_for(turn_left_deg=-30), FRAME_W, FRAME_H, base)
    assert not ok and "Other way" in msg
    assert not check_step("left", faces_for(turn_left_deg=5), FRAME_W, FRAME_H, base)[0]
    assert check_step("right", faces_for(turn_left_deg=-30), FRAME_W, FRAME_H, base)[0]
    assert check_step("up", faces_for(up_deg=20), FRAME_W, FRAME_H, base)[0]
    ok, msg, _ = check_step("up", faces_for(up_deg=-20), FRAME_W, FRAME_H, base)
    assert not ok and "UP" in msg
    assert not check_step("straight", faces_for(turn_left_deg=30), FRAME_W, FRAME_H, None)[0]


def test_placement_checks():
    msg = check_step("straight", faces_for(scale=5), FRAME_W, FRAME_H, None)[1]
    assert "closer" in msg
    msg = check_step("straight", faces_for(center=(1100, 330)), FRAME_W, FRAME_H, None)[1]
    assert "oval" in msg
    assert "No face" in check_step("straight", [], FRAME_W, FRAME_H, None)[1]
    two = faces_for() + faces_for(center=(700, 330))
    assert "one person" in check_step("straight", two, FRAME_W, FRAME_H, None)[1]
    assert check_step("straight", faces_for(), FRAME_W, FRAME_H, None, sharpness=1.0)[1] == "Hold still"


def test_guided_capture_full_sequence():
    g = GuidedCapture(hold_frames=3)
    frame = np.zeros((FRAME_H, FRAME_W, 3), np.uint8)
    poses = {"straight": {}, "left": {"turn_left_deg": 30}, "right": {"turn_left_deg": -30}, "up": {"up_deg": 20}}
    captured = []
    for step in STEPS:
        # a few wrong frames first: nothing is captured and the hold count resets
        for _ in range(5):
            assert g.feed(frame, faces_for(turn_left_deg=-40 if step == "left" else 40))[2] is None
        for i in range(3):
            _, _, cap = g.feed(frame, faces_for(**poses[step]))
            if i < 2:
                assert cap is None
        captured.append(cap)
    assert captured == STEPS and g.done and set(g.captures) == set(STEPS)
    g.restart()
    assert g.step == "straight" and not g.captures
