"""Head-pose checks for guided registration (straight -> left -> right -> up).

Pose is estimated from YuNet's 5 landmarks (eyes, nose tip, mouth corners):

* yaw   = horizontal offset of the nose from the eye midpoint, divided by the
          eye distance. Measured on the raw (un-mirrored) camera frame, a
          positive value means the person turned to THEIR left.
* pitch = how far the nose sits between the eye line (0) and the mouth line
          (1). Tilting the head up makes it smaller.

The image is first rotated so the eye line is horizontal, so a tilted head
(roll) doesn't distort the numbers. Left/right/up are judged relative to the
person's own "straight" capture, which removes most person-to-person
differences.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from . import config

STEPS = ["straight", "left", "right", "up"]

PROMPTS = {
    "straight": "Look straight at the camera",
    "left": "Slowly turn your head to your left",
    "right": "Now slowly turn your head to your right",
    "up": "Now tilt your head up a little",
}

# Face-guide oval, in fractions of frame height, centred horizontally.
OVAL = {"cx": 0.5, "cy": 0.47, "rx_h": 0.27, "ry_h": 0.38}


@dataclass
class Pose:
    yaw: float
    pitch: float


@dataclass
class Baseline:
    yaw: float
    pitch: float


def estimate_pose(raw) -> Pose:
    """`raw` is a YuNet row: box(4), right eye, left eye, nose, mouth R, mouth L (x, y each)."""
    e1, e2 = (float(raw[4]), float(raw[5])), (float(raw[6]), float(raw[7]))
    if e1[0] > e2[0]:  # make the eye vector point towards +x
        e1, e2 = e2, e1
    nose = (float(raw[8]), float(raw[9]))
    mouth = ((float(raw[10]) + float(raw[12])) / 2, (float(raw[11]) + float(raw[13])) / 2)
    mx, my = (e1[0] + e2[0]) / 2, (e1[1] + e2[1]) / 2
    dx, dy = e2[0] - e1[0], e2[1] - e1[1]
    eye_dist = math.hypot(dx, dy) or 1.0
    c, s = dx / eye_dist, dy / eye_dist

    def rot(p):  # into the eye-aligned frame, origin at eye midpoint
        x, y = p[0] - mx, p[1] - my
        return x * c + y * s, -x * s + y * c

    nx, ny = rot(nose)
    _, mouth_y = rot(mouth)
    pitch = ny / mouth_y if mouth_y > 1e-6 else 0.5
    return Pose(yaw=nx / eye_dist, pitch=pitch)


def placement_problem(box, frame_w: int, frame_h: int, tolerance: float = 0.35) -> str | None:
    """None if the face is inside the guide oval at a good distance, else a hint."""
    x, y, w, h = box
    if h < config.GUIDE_MIN_FACE_FRAC * frame_h or min(w, h) < config.MIN_REGISTRATION_FACE_SIZE:
        return "Move closer to the camera"
    if h > config.GUIDE_MAX_FACE_FRAC * frame_h:
        return "Move back a little"
    ox, oy = OVAL["cx"] * frame_w, OVAL["cy"] * frame_h
    rx, ry = OVAL["rx_h"] * frame_h, OVAL["ry_h"] * frame_h
    fx, fy = x + w / 2, y + h / 2
    if ((fx - ox) / rx) ** 2 + ((fy - oy) / ry) ** 2 > tolerance:
        return "Move your face inside the oval"
    return None


def check_step(step: str, faces, frame_w: int, frame_h: int, baseline: Baseline | None,
               sharpness: float | None = None):
    """Decide whether the current frame is a good capture for `step`.

    Returns (ok, message, pose_or_None). `faces` is the detector output.
    """
    if not faces:
        return False, "No face found - look at the camera", None
    if len(faces) > 1 and faces[1].area > 0.25 * faces[0].area:
        return False, "Only one person should be in view", None
    face = faces[0]
    pose = estimate_pose(face.raw)
    tol = 0.35 if step == "straight" else 0.6
    problem = placement_problem(face.box, frame_w, frame_h, tol)
    if problem:
        return False, problem, pose
    if sharpness is not None and sharpness < config.MIN_SHARPNESS:
        return False, "Hold still", pose

    if step == "straight" or baseline is None:
        if abs(pose.yaw) > config.POSE_STRAIGHT_MAX_YAW:
            return False, "Face the camera straight on", pose
        return True, "Hold still", pose

    dyaw = pose.yaw - baseline.yaw
    dpitch = baseline.pitch - pose.pitch  # positive = head tilted up
    if step == "left":
        if dyaw >= config.POSE_TURN_MIN_YAW:
            return True, "Hold it there", pose
        if dyaw <= -config.POSE_TURN_MIN_YAW / 2:
            return False, "Other way - turn to your LEFT", pose
        return False, "Turn a bit more to your left", pose
    if step == "right":
        if -dyaw >= config.POSE_TURN_MIN_YAW:
            return True, "Hold it there", pose
        if -dyaw <= -config.POSE_TURN_MIN_YAW / 2:
            return False, "Other way - turn to your RIGHT", pose
        return False, "Turn a bit more to your right", pose
    if step == "up":
        if abs(dyaw) > config.POSE_TURN_MIN_YAW:
            return False, "Face forward, then tilt your head up", pose
        if dpitch >= config.POSE_UP_MIN_PITCH:
            return True, "Hold it there", pose
        if dpitch <= -config.POSE_UP_MIN_PITCH:
            return False, "That's down - tilt your head UP", pose
        return False, "Tilt your head up a bit more", pose
    raise ValueError(f"unknown step {step!r}")


class GuidedCapture:
    """Step machine used by the CLI: feed frames, it says what to show/capture."""

    def __init__(self, hold_frames: int | None = None):
        self.hold_frames = hold_frames or config.GUIDE_HOLD_FRAMES
        self.index = 0
        self.held = 0
        self.baseline: Baseline | None = None
        self.captures: dict[str, object] = {}

    @property
    def done(self) -> bool:
        return self.index >= len(STEPS)

    @property
    def step(self) -> str | None:
        return None if self.done else STEPS[self.index]

    def feed(self, frame, faces, sharpness: float | None = None):
        """Returns (ok, message, captured_step_or_None)."""
        if self.done:
            return True, "Done", None
        h, w = frame.shape[:2]
        ok, msg, pose = check_step(self.step, faces, w, h, self.baseline, sharpness)
        self.held = self.held + 1 if ok else 0
        if self.held < self.hold_frames:
            return ok, msg, None
        step = self.step
        self.captures[step] = frame.copy()
        if step == "straight":
            self.baseline = Baseline(pose.yaw, pose.pitch)
        self.index += 1
        self.held = 0
        return True, "Captured", step

    def restart(self) -> None:
        self.__init__(self.hold_frames)
