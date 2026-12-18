"""Small image helpers."""
from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def read_image(path) -> np.ndarray | None:
    """cv2.imread that also works with non-ASCII paths on Windows."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    return decode_image(data.tobytes())


def decode_image(data: bytes) -> np.ndarray | None:
    if not data:
        return None
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    return image


def encode_jpeg(image: np.ndarray, quality: int = 90) -> bytes:
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("Could not encode image as JPEG")
    return buf.tobytes()


def resize_max_width(frame: np.ndarray, max_width: int) -> np.ndarray:
    h, w = frame.shape[:2]
    if max_width <= 0 or w <= max_width:
        return frame
    scale = max_width / w
    return cv2.resize(frame, (max_width, int(round(h * scale))), interpolation=cv2.INTER_AREA)


def crop_face(frame: np.ndarray, box, margin: float = 0.35) -> np.ndarray:
    x, y, w, h = box
    fh, fw = frame.shape[:2]
    mx, my = int(w * margin), int(h * margin)
    x0, y0 = max(0, x - mx), max(0, y - my)
    x1, y1 = min(fw, x + w + mx), min(fh, y + h + my)
    return frame[y0:y1, x0:x1].copy()


def collect_image_paths(items) -> list[Path]:
    paths: list[Path] = []
    for item in items:
        p = Path(item)
        if p.is_dir():
            paths.extend(sorted(c for c in p.iterdir() if c.suffix.lower() in IMAGE_EXTENSIONS))
        elif p.is_file():
            paths.append(p)
    return paths


_speech_proc = None


def speak(text: str) -> None:
    """Say `text` aloud without blocking, using the OS's built-in voice. Silently does nothing if unavailable."""
    import shutil
    import subprocess
    import sys

    global _speech_proc
    try:
        if _speech_proc is not None and _speech_proc.poll() is None:
            _speech_proc.kill()  # cut off the previous sentence
        safe = text.replace("'", "").replace('"', "")
        if sys.platform.startswith("win"):
            cmd = ["powershell", "-NoProfile", "-Command",
                   "Add-Type -AssemblyName System.Speech; "
                   f"(New-Object System.Speech.Synthesis.SpeechSynthesizer).Speak('{safe}')"]
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            _speech_proc = subprocess.Popen(cmd, creationflags=flags,
                                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        elif sys.platform == "darwin":
            _speech_proc = subprocess.Popen(["say", safe])
        else:
            tool = shutil.which("spd-say") or shutil.which("espeak")
            if tool:
                _speech_proc = subprocess.Popen([tool, safe], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        pass


def write_atomic(path: Path, data: bytes) -> bool:
    """Write via temp file + rename. Returns False if the target is locked (Windows)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    try:
        os.replace(tmp, path)
        return True
    except PermissionError:
        tmp.unlink(missing_ok=True)
        return False
