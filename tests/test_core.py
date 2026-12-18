"""Unit tests. Run:  python -m pytest -q

The last test needs the models (python manage.py download-models) and
scikit-image; it is skipped otherwise.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cctvface import config  # noqa: E402
from cctvface.db import Database  # noqa: E402
from cctvface.face_engine import DetectedFace  # noqa: E402
from cctvface.gallery import FaceGallery  # noqa: E402
from cctvface.model_files import missing_models  # noqa: E402
from cctvface.pipeline import IoUTracker, RecognitionPipeline, iou  # noqa: E402
from cctvface.storage import LocalStorage  # noqa: E402


def unit(seed: int) -> np.ndarray:
    v = np.random.default_rng(seed).normal(size=128).astype(np.float32)
    return v / np.linalg.norm(v)


@pytest.fixture
def db(tmp_path):
    return Database(tmp_path / "test.db")


@pytest.fixture
def storage(tmp_path):
    return LocalStorage(tmp_path / "store", key="")


# -- storage ----------------------------------------------------------------------
def test_storage_roundtrip_plain(storage):
    img = np.full((20, 20, 3), 128, np.uint8)
    key = storage.save_image("faces/P1", img)
    assert key.endswith(".jpg")
    assert storage.load_image(key).shape == (20, 20, 3)
    storage.delete(key)
    with pytest.raises(FileNotFoundError):
        storage.get_bytes(key)


def test_storage_encrypted(tmp_path):
    from cryptography.fernet import Fernet

    s = LocalStorage(tmp_path / "enc", key=Fernet.generate_key().decode())
    key = s.save_image("faces/P1", np.zeros((10, 10, 3), np.uint8))
    assert key.endswith(".jpg.enc")
    raw = (tmp_path / "enc" / key).read_bytes()
    assert not raw.startswith(b"\xff\xd8")  # not a readable JPEG on disk
    assert s.get_bytes(key).startswith(b"\xff\xd8")


def test_storage_rejects_path_traversal(storage):
    with pytest.raises(ValueError):
        storage.get_bytes("../../etc/passwd")


# -- database & gallery ------------------------------------------------------------
def test_person_lifecycle(db):
    v0 = db.gallery_version()
    pid = db.add_person("Asha", "granted")
    db.add_sample(pid, "faces/x.jpg", unit(1))
    db.bump_gallery_version()
    assert db.gallery_version() == v0 + 1
    assert db.list_persons()[0]["samples"] == 1
    assert db.media_key_known("faces/x.jpg")
    assert db.delete_person(pid) == ["faces/x.jpg"]
    assert db.list_persons() == [] and db.load_embeddings() == []


def test_gallery_matching(db):
    a = db.add_person("A"); db.add_sample(a, "k1", unit(1))
    b = db.add_person("B"); db.add_sample(b, "k2", unit(2))
    g = FaceGallery(db, threshold=0.5)
    near_a = unit(1) + 0.2 * unit(9); near_a /= np.linalg.norm(near_a)
    m = g.match(near_a)
    assert m.known and m.person_id == a
    assert not g.match(unit(50)).known
    c = db.add_person("C"); db.add_sample(c, "k3", unit(3)); db.bump_gallery_version()
    assert g.refresh_if_changed() and g.person_count == 3


def test_logs_and_filters(db):
    db.add_log("entry", "P1", "A", "cam-01", 1, 0.8, None, ts_epoch=1000.0)
    db.add_log("unknown", None, None, "cam-02", 2, None, None, ts_epoch=2000.0)
    assert len(db.query_logs()) == 2
    assert db.query_logs(event_type="unknown")[0]["camera_id"] == "cam-02"
    assert db.last_entry_epoch("P1") == 1000.0


# -- tracker -----------------------------------------------------------------------
def test_iou():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert iou((0, 0, 10, 10), (20, 20, 5, 5)) == 0.0


def test_tracker_keeps_ids():
    t = IoUTracker(max_age=1.0)
    a, b = t.update([(0, 0, 50, 50), (200, 0, 50, 50)], 0.0)
    a2, b2 = t.update([(203, 2, 50, 50), (4, 3, 50, 50)], 0.1)  # order swapped, slight motion
    assert a2.track_id == b.track_id and b2.track_id == a.track_id
    (c,) = t.update([(0, 0, 50, 50)], 5.0)  # old tracks expired
    assert c.track_id not in (a.track_id, b.track_id)


# -- pipeline with a fake engine ---------------------------------------------------
class FakeEngine:
    """Faces are given per frame as (box, embedding)."""

    def __init__(self):
        self.frame_faces = []

    def detect(self, frame):
        return [DetectedFace(box, 0.99, np.zeros(15, np.float32)) for box, _ in self.frame_faces]

    def embed(self, frame, face):
        return dict(self.frame_faces)[face.box]


def make_pipeline(db, storage):
    pid = db.add_person("Asha")
    db.add_sample(pid, "k", unit(1))
    eng = FakeEngine()
    pipe = RecognitionPipeline(eng, db, storage, FaceGallery(db), camera_id="cam-t")
    return pid, eng, pipe


def test_known_person_logged_once_then_cooldown(db, storage, monkeypatch):
    monkeypatch.setattr(config, "CONFIRM_FRAMES", 3)
    monkeypatch.setattr(config, "ENTRY_COOLDOWN_SECONDS", 60)
    pid, eng, pipe = make_pipeline(db, storage)
    frame = np.zeros((480, 640, 3), np.uint8)
    eng.frame_faces = [((100, 100, 80, 80), unit(1))]
    events = []
    for i in range(10):
        events += pipe.process(frame, now=100 + i * 0.1)[1]
    assert [e["event_type"] for e in events] == ["entry"] and events[0]["person_id"] == pid
    # leaves, comes back 20 s later as a new track -> inside cooldown, not logged
    events = []
    for i in range(5):
        events += pipe.process(frame, now=120 + i * 0.1)[1]
    assert events == []
    # 2 minutes later -> logged again
    for i in range(5):
        events += pipe.process(frame, now=200 + i * 0.1)[1]
    assert [e["event_type"] for e in events] == ["entry"]
    assert len(db.query_logs(event_type="entry")) == 2


def test_unknown_logged_once_with_snapshot(db, storage, monkeypatch):
    monkeypatch.setattr(config, "UNKNOWN_FRAMES", 4)
    monkeypatch.setattr(config, "SAVE_UNKNOWN_SNAPSHOTS", True)
    _, eng, pipe = make_pipeline(db, storage)
    frame = np.zeros((480, 640, 3), np.uint8)
    eng.frame_faces = [((300, 100, 80, 80), unit(77))]
    events = []
    for i in range(12):
        events += pipe.process(frame, now=50 + i * 0.1)[1]
    assert [e["event_type"] for e in events] == ["unknown"]
    log = db.query_logs(event_type="unknown")[0]
    assert log["snapshot_key"] and storage.load_image(log["snapshot_key"]) is not None


def test_tiny_faces_ignored(db, storage):
    _, eng, pipe = make_pipeline(db, storage)
    eng.frame_faces = [((10, 10, 12, 12), unit(1))]
    results, events = pipe.process(np.zeros((100, 100, 3), np.uint8), now=1.0)
    assert results == [] and events == []


# -- real models (optional) ---------------------------------------------------------
@pytest.mark.skipif(bool(missing_models()), reason="models not downloaded")
def test_real_models_register_and_recognise(db, storage):
    skimage_data = pytest.importorskip("skimage.data")
    import cv2

    from cctvface.face_engine import FaceEngine
    from cctvface.registration import RegistrationError, RegistrationService

    engine = FaceEngine()
    img = cv2.cvtColor(skimage_data.astronaut(), cv2.COLOR_RGB2BGR)
    svc = RegistrationService(engine, db, storage)
    with pytest.raises(RegistrationError):
        svc.register("No Consent", [img] * 3, consent=False)
    with pytest.raises(RegistrationError):
        svc.register("Blank", [np.zeros((300, 300, 3), np.uint8)] * 3, consent=True)
    variants = [cv2.convertScaleAbs(img, alpha=a, beta=b) for a, b in [(1, 0), (1.1, 10), (0.9, -10)]]
    res = svc.register("Astronaut", variants, consent=True)
    assert res.samples_saved == 3
    with pytest.raises(RegistrationError, match="already matches"):
        svc.register("Astronaut again", variants, consent=True)
    probe = cv2.resize(img, None, fx=0.6, fy=0.6)
    face = engine.detect(probe)[0]
    m = FaceGallery(db).match(engine.embed(probe, face))
    assert m.known and m.person_id == res.person_id
