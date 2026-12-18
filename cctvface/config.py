"""Central configuration.

Every value can be overridden with an environment variable or a `.env` file in
the project root (copy `.env.example` to `.env`).
"""
from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

try:  # optional: load .env if python-dotenv is installed
    from dotenv import load_dotenv

    load_dotenv(BASE_DIR / ".env")
except ImportError:  # pragma: no cover
    pass


def _env(name: str, default: str) -> str:
    value = os.environ.get(name)
    return default if value is None or value.strip() == "" else value.strip()


def _flag(name: str, default: bool) -> bool:
    return _env(name, "1" if default else "0").lower() in {"1", "true", "yes", "on"}


def _path(name: str, default: Path) -> Path:
    p = Path(_env(name, str(default)))
    return p if p.is_absolute() else (BASE_DIR / p)


def camera_source(value):
    """'0' -> 0 (webcam index); anything else stays a path / RTSP URL."""
    value = str(value).strip()
    return int(value) if value.isdigit() else value


# --- Paths -------------------------------------------------------------------
DATA_DIR = _path("CCTV_DATA_DIR", BASE_DIR / "data")
MODELS_DIR = _path("CCTV_MODELS_DIR", BASE_DIR / "models")
DB_PATH = DATA_DIR / "cctv.db"
STORAGE_DIR = DATA_DIR / "storage"
LIVE_FRAME_PATH = DATA_DIR / "live_frame.jpg"

# --- Models (OpenCV Zoo: YuNet detector + SFace recognizer) --------------------
DETECTOR_MODEL = MODELS_DIR / "face_detection_yunet_2023mar.onnx"
RECOGNIZER_MODEL = MODELS_DIR / "face_recognition_sface_2021dec.onnx"
MODEL_URLS = {
    DETECTOR_MODEL: "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx",
    RECOGNIZER_MODEL: "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_recognition_sface/face_recognition_sface_2021dec.onnx",
}

# --- Camera --------------------------------------------------------------------
CAMERA_SOURCE = camera_source(_env("CCTV_CAMERA_SOURCE", "0"))
CAMERA_ID = _env("CCTV_CAMERA_ID", "cam-01")
# Human-readable place shown in logs and search results ("where was this person").
CAMERA_LOCATION = _env("CCTV_CAMERA_LOCATION", "Main entrance")
FRAME_MAX_WIDTH = int(_env("CCTV_FRAME_MAX_WIDTH", "960"))

# --- Detection / recognition ---------------------------------------------------
DETECTION_SCORE_THRESHOLD = float(_env("CCTV_DETECTION_SCORE", "0.85"))
# Cosine similarity on L2-normalised SFace embeddings. 0.363 is the threshold
# published with the SFace model; raise it to reduce false matches.
MATCH_THRESHOLD = float(_env("CCTV_MATCH_THRESHOLD", "0.363"))
MIN_FACE_SIZE = int(_env("CCTV_MIN_FACE_SIZE", "50"))  # px, live recognition

# --- Registration quality checks ----------------------------------------------
MIN_REGISTRATION_FACE_SIZE = int(_env("CCTV_MIN_REG_FACE_SIZE", "80"))
MIN_REGISTRATION_SAMPLES = int(_env("CCTV_MIN_REG_SAMPLES", "3"))
MIN_SHARPNESS = float(_env("CCTV_MIN_SHARPNESS", "20"))
# Turned / tilted samples look less like each other than frontal ones, so the
# "same person in every photo" check uses a slightly lower bar than matching.
REG_CONSISTENCY_THRESHOLD = float(_env("CCTV_REG_CONSISTENCY", "0.28"))

# --- Registration from an uploaded (passport-size) photo -------------------------
MIN_PHOTO_FACE_SIZE = int(_env("CCTV_MIN_PHOTO_FACE_SIZE", "60"))

# --- Unregistered visitors -------------------------------------------------------
# Unknown faces are grouped into "visitors" (V0001, V0002, ...) so the same
# unregistered person seen again keeps one ID and can be searched by photo.
VISITOR_MATCH_THRESHOLD = float(_env("CCTV_VISITOR_MATCH_THRESHOLD", "0.40"))
# Search-by-photo: similarity needed to call a result a match.
SEARCH_THRESHOLD = float(_env("CCTV_SEARCH_THRESHOLD", "0.363"))

# --- Guided capture (straight -> left -> right -> up) ----------------------------
POSE_STRAIGHT_MAX_YAW = float(_env("CCTV_POSE_STRAIGHT_MAX_YAW", "0.10"))  # ~ +-12 deg
POSE_TURN_MIN_YAW = float(_env("CCTV_POSE_TURN_MIN_YAW", "0.15"))  # ~ 25 deg turn
POSE_UP_MIN_PITCH = float(_env("CCTV_POSE_UP_MIN_PITCH", "0.08"))  # ~ 15 deg tilt
GUIDE_MIN_FACE_FRAC = float(_env("CCTV_GUIDE_MIN_FACE", "0.25"))  # face height / frame height
GUIDE_MAX_FACE_FRAC = float(_env("CCTV_GUIDE_MAX_FACE", "0.80"))
GUIDE_HOLD_FRAMES = int(_env("CCTV_GUIDE_HOLD_FRAMES", "4"))  # CLI: frames the pose must be held

# --- Entry-event logic ---------------------------------------------------------
CONFIRM_FRAMES = int(_env("CCTV_CONFIRM_FRAMES", "3"))  # matching frames to confirm a person
UNKNOWN_FRAMES = int(_env("CCTV_UNKNOWN_FRAMES", "8"))  # non-matching frames to call "unknown"
ENTRY_COOLDOWN_SECONDS = int(_env("CCTV_ENTRY_COOLDOWN", "120"))
TRACK_MAX_AGE_SECONDS = float(_env("CCTV_TRACK_MAX_AGE", "1.5"))
SAVE_ENTRY_SNAPSHOTS = _flag("CCTV_SAVE_ENTRY_SNAPSHOTS", False)
SAVE_UNKNOWN_SNAPSHOTS = _flag("CCTV_SAVE_UNKNOWN_SNAPSHOTS", True)
SNAPSHOT_RETENTION_DAYS = int(_env("CCTV_SNAPSHOT_RETENTION_DAYS", "30"))

# --- Security ------------------------------------------------------------------
# Fernet key -> face images and snapshots are encrypted at rest.
# Generate one with:  python manage.py gen-key
STORAGE_KEY = _env("CCTV_STORAGE_KEY", "")
API_KEY = _env("CCTV_API_KEY", "")  # enables POST /api/recognize when set
DASHBOARD_PASSWORD = _env("CCTV_DASHBOARD_PASSWORD", "")
SECRET_KEY = _env("CCTV_SECRET_KEY", "change-me-" + str(BASE_DIR))
DASHBOARD_HOST = _env("CCTV_HOST", "127.0.0.1")
DASHBOARD_PORT = int(_env("CCTV_PORT", "5000"))
