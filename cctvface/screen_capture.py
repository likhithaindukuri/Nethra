"""Use part of the screen as a camera.

For when the CCTV picture is only available inside viewing software (e.g. CP
Plus KVMS Pro) and the camera's own stream can't be opened directly. Open the
camera full-screen (or large) in that software, pick its area once, and this
class hands frames to the recognition pipeline like cv2.VideoCapture does.

Uses `mss` (fast) when installed, otherwise Pillow's ImageGrab.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

from . import config

REGION_FILE = config.DATA_DIR / "screen_region.json"


class _Grabber:
    def __init__(self):
        try:
            import mss  # noqa: F401

            self._mss = __import__("mss").mss()
            self.backend = "mss"
        except ImportError:
            from PIL import ImageGrab  # noqa: F401

            self._mss = None
            self.backend = "pillow"
            try:  # make Windows report real pixels on scaled (125%/150%) displays
                import ctypes

                ctypes.windll.shcore.SetProcessDpiAwareness(2)
            except Exception:
                pass

    def grab(self, region=None) -> np.ndarray:
        """BGR image of `region` (x, y, w, h) or of the whole screen."""
        if self._mss is not None:
            if region:
                x, y, w, h = region
                mon = {"left": x, "top": y, "width": w, "height": h}
            else:
                mon = self._mss.monitors[0]  # all monitors together
            shot = np.asarray(self._mss.grab(mon))  # BGRA
            return cv2.cvtColor(shot, cv2.COLOR_BGRA2BGR)
        from PIL import ImageGrab

        bbox = None if not region else (region[0], region[1], region[0] + region[2], region[1] + region[3])
        try:
            img = ImageGrab.grab(bbox=bbox, all_screens=True)
        except TypeError:  # older Pillow / non-Windows
            img = ImageGrab.grab(bbox=bbox)
        return cv2.cvtColor(np.asarray(img.convert("RGB")), cv2.COLOR_RGB2BGR)

    def close(self):
        if self._mss is not None:
            self._mss.close()


def parse_region(text: str) -> tuple[int, int, int, int]:
    parts = [int(float(p)) for p in str(text).replace(" ", "").split(",")]
    if len(parts) != 4 or parts[2] < 32 or parts[3] < 32 or parts[0] < 0 or parts[1] < 0:
        raise ValueError("region must be x,y,width,height (e.g. 0,80,1600,900)")
    return tuple(parts)  # type: ignore[return-value]


def load_region() -> tuple[int, int, int, int] | None:
    try:
        return parse_region(json.loads(REGION_FILE.read_text())["region"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def save_region(region) -> None:
    REGION_FILE.parent.mkdir(parents=True, exist_ok=True)
    REGION_FILE.write_text(json.dumps({"region": ",".join(map(str, region))}))


def pick_region(grabber: _Grabber, delay: float = 3.0) -> tuple[int, int, int, int] | None:
    """Show a screenshot and let the user drag a box over the camera picture."""
    print(f"Taking a screenshot in {delay:.0f} s - bring the camera software to the front now...")
    time.sleep(delay)
    full = grabber.grab()
    h, w = full.shape[:2]
    scale = min(1.0, 1400 / w, 800 / h)  # fit the picker window on screen
    view = cv2.resize(full, (int(w * scale), int(h * scale))) if scale < 1 else full
    title = "Drag a box around the camera picture, then press ENTER (C = cancel)"
    x, y, bw, bh = cv2.selectROI(title, view, showCrosshair=False, fromCenter=False)
    cv2.destroyWindow(title)
    if bw < 10 or bh < 10:
        return None
    return int(x / scale), int(y / scale), int(bw / scale), int(bh / scale)


class ScreenCapture:
    """Drop-in for cv2.VideoCapture: read() -> (ok, BGR frame)."""

    def __init__(self, region=None, pick: bool = False, max_fps: float = 15.0):
        self._grabber = _Grabber()
        self.backend = self._grabber.backend
        if region is None and not pick:
            region = load_region()
        if region is None:
            region = pick_region(self._grabber)
            if region:
                save_region(region)
        self.region = region
        self._min_interval = 1.0 / max_fps if max_fps > 0 else 0.0
        self._last = 0.0
        self._open = region is not None

    def isOpened(self) -> bool:  # noqa: N802 (OpenCV-style name)
        return self._open

    def read(self):
        if not self._open:
            return False, None
        wait = self._min_interval - (time.time() - self._last)
        if wait > 0:
            time.sleep(wait)
        self._last = time.time()
        try:
            return True, self._grabber.grab(self.region)
        except Exception as exc:  # screen locked, region off-screen, ...
            print(f"[warn] screen grab failed: {exc}")
            time.sleep(0.5)
            return False, None

    def get(self, prop):
        if prop == cv2.CAP_PROP_FPS:
            return 1.0 / self._min_interval if self._min_interval else 0.0
        return 0.0

    def set(self, prop, value):
        return False

    def release(self) -> None:
        self._open = False
        self._grabber.close()
