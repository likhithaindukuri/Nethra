"""Tests for photo registration, visitor tracking, search by photo and the database upgrade.

Run:  python -m pytest -q
The real-model tests need the models (python manage.py download-models) and two sample
photos that ship with scikit-image and matplotlib; they are skipped if those are missing.
"""
from __future__ import annotations

import sqlite3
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
from cctvface.pipeline import RecognitionPipeline  # noqa: E402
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


# -- database upgrade ---------------------------------------------------------------
OLD_SCHEMA = """
CREATE TABLE persons (person_id TEXT PRIMARY KEY, name TEXT NOT NULL, consent_status TEXT NOT NULL,
                      consent_note TEXT, created_at TEXT NOT NULL);
CREATE TABLE face_samples (sample_id INTEGER PRIMARY KEY AUTOINCREMENT, person_id TEXT NOT NULL,
                           image_key TEXT NOT NULL, embedding BLOB NOT NULL, model TEXT NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE entry_logs (log_id INTEGER PRIMARY KEY AUTOINCREMENT, event_type TEXT NOT NULL, person_id TEXT,
                         person_name TEXT, camera_id TEXT NOT NULL, track_id INTEGER, similarity REAL,
                         snapshot_key TEXT, ts_epoch REAL NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
INSERT INTO meta VALUES ('gallery_version', '7');
INSERT INTO persons VALUES ('P1', 'Old Person', 'granted', '', '2026-10-10T10:00:00+05:30');
INSERT INTO entry_logs (event_type, person_id, person_name, camera_id, track_id, similarity, snapshot_key, ts_epoch, created_at)
  VALUES ('entry', 'P1', 'Old Person', 'cam-01', 1, 0.8, NULL, 1000, '2026-10-10T10:00:00+05:30');
"""


def test_old_database_is_upgraded_in_place(tmp_path):
    path = tmp_path / "old.db"
    with sqlite3.connect(path) as c:
        c.executescript(OLD_SCHEMA)
    db = Database(path)
    assert db.gallery_version() == 7
    person = db.list_persons()[0]
    assert person["name"] == "Old Person" and person["reg_method"] == "camera"
    log = db.query_logs()[0]
    assert log["person_name"] == "Old Person" and log["visitor_id"] is None and log["location"] is None
    assert db.list_visitors() == []
    Database(path)  # opening again is harmless


# -- visitors -------------------------------------------------------------------------
def test_visitor_ids_group_the_same_face(db):
    a1, new1 = db.assign_visitor(unit(1), 100.0)
    near = unit(1) + 0.15 * unit(9)
    a2, new2 = db.assign_visitor(near / np.linalg.norm(near), 200.0)
    b, new3 = db.assign_visitor(unit(2), 300.0)
    assert (a1, new1) == ("V0001", True)
    assert (a2, new2) == ("V0001", False)
    assert (b, new3) == ("V0002", True)
    v = db.get_visitor("V0001")
    assert v["first_seen"] == 100.0 and v["last_seen"] == 200.0 and v["samples"] == 2


class FakeEngine:
    def __init__(self):
        self.frame_faces = []

    def detect(self, frame):
        return [DetectedFace(box, 0.99, np.zeros(15, np.float32)) for box, _ in self.frame_faces]

    def embed(self, frame, face):
        return dict(self.frame_faces)[face.box]


def run(pipe, eng, faces, start, n=10):
    eng.frame_faces = faces
    events = []
    for i in range(n):
        events += pipe.process(np.zeros((480, 640, 3), np.uint8), now=start + i * 0.1)[1]
    return events


def test_unknown_person_gets_a_visitor_id_and_cooldown(db, storage, monkeypatch):
    monkeypatch.setattr(config, "UNKNOWN_FRAMES", 4)
    monkeypatch.setattr(config, "ENTRY_COOLDOWN_SECONDS", 60)
    monkeypatch.setattr(config, "SAVE_UNKNOWN_SNAPSHOTS", True)
    eng = FakeEngine()
    pipe = RecognitionPipeline(eng, db, storage, FaceGallery(db), camera_id="cam-t", location="Lobby")
    ev = run(pipe, eng, [((100, 100, 80, 80), unit(5))], 100)
    assert [e["visitor_id"] for e in ev] == ["V0001"]
    log = db.query_logs()[0]
    assert log["visitor_id"] == "V0001" and log["location"] == "Lobby" and log["snapshot_key"]
    assert db.get_visitor("V0001")["thumb_key"] == log["snapshot_key"]
    # same person, new track, 20 s later: grouped, but not logged again (cooldown)
    assert run(pipe, eng, [((300, 100, 80, 80), unit(5))], 120) == []
    # 2 minutes later: logged again under the same visitor ID
    ev = run(pipe, eng, [((100, 100, 80, 80), unit(5))], 200)
    assert [e["visitor_id"] for e in ev] == ["V0001"]
    # a different unregistered face gets a new ID
    ev = run(pipe, eng, [((100, 100, 80, 80), unit(6))], 400)
    assert [e["visitor_id"] for e in ev] == ["V0002"]
    assert db.get_visitor("V0001")["sightings"] == 2


def test_registered_entry_stores_location_and_embedding(db, storage, monkeypatch):
    monkeypatch.setattr(config, "CONFIRM_FRAMES", 3)
    pid = db.add_person("Asha")
    db.add_sample(pid, "k", unit(1))
    eng = FakeEngine()
    pipe = RecognitionPipeline(eng, db, storage, FaceGallery(db), camera_id="cam-t", location="Gate 2")
    ev = run(pipe, eng, [((100, 100, 80, 80), unit(1))], 100)
    assert ev[0]["person_id"] == pid and ev[0]["location"] == "Gate 2"
    assert db.query_logs(person_id=pid)[0]["location"] == "Gate 2"


def test_delete_visitor_removes_photos_but_keeps_log_rows(db, storage):
    key = storage.save_image("snapshots/x", np.zeros((40, 40, 3), np.uint8))
    vid, _ = db.assign_visitor(unit(3), 10.0, thumb_key=key, quality=50)
    db.add_log("unknown", None, None, "cam-01", 1, None, key, 10.0, visitor_id=vid, embedding=unit(3))
    keys = db.delete_visitor(vid)
    assert keys == [key]
    assert db.get_visitor(vid) is None
    row = db.query_logs()[0]
    assert row["visitor_id"] is None and row["snapshot_key"] is None


# -- real models ----------------------------------------------------------------------------
def _sample_faces():
    skdata = pytest.importorskip("skimage.data")
    import cv2
    import matplotlib.cbook as cbook

    with cbook.get_sample_data("grace_hopper.jpg") as fh:
        hopper = cv2.imdecode(np.frombuffer(fh.read(), np.uint8), cv2.IMREAD_COLOR)
    astro = cv2.cvtColor(skdata.astronaut(), cv2.COLOR_RGB2BGR)
    return astro, hopper


@pytest.mark.skipif(bool(missing_models()), reason="models not downloaded")
def test_photo_registration_search_and_visitor_flow(db, storage, monkeypatch):
    pytest.importorskip("matplotlib")
    import cv2

    from cctvface.face_engine import FaceEngine
    from cctvface.registration import RegistrationError, RegistrationService
    from cctvface.search import backfill_visitors, register_visitor, search_by_photo

    monkeypatch.setattr(config, "SAVE_UNKNOWN_SNAPSHOTS", True)
    astro, hopper = _sample_faces()
    engine = FaceEngine()
    svc = RegistrationService(engine, db, storage)

    # 1. one passport-style photo is enough
    with pytest.raises(RegistrationError):
        svc.register_from_photos("No Consent", [astro], consent=False)
    res = svc.register_from_photos("Eileen Collins", [astro], consent=True)
    assert res.samples_saved == 2  # photo + its mirror image
    assert db.get_person(res.person_id)["reg_method"] == "photo"

    # 2. the photo-registered person is recognised on "camera" frames and logged with a location
    gallery = FaceGallery(db)
    pipe = RecognitionPipeline(engine, db, storage, gallery, camera_id="cam-01", location="Reception")
    frame = cv2.resize(cv2.convertScaleAbs(astro, alpha=0.9, beta=10), (640, 640))
    events = []
    for i in range(6):
        events += pipe.process(frame, now=1000 + i * 0.1)[1]
    assert [e["event_type"] for e in events] == ["entry"] and events[0]["person_id"] == res.person_id

    # 3. an unregistered person becomes visitor V0001
    events = []
    hframe = cv2.resize(hopper, (480, 560))
    for i in range(12):
        events += pipe.process(hframe, now=2000 + i * 0.1)[1]
    assert [(e["event_type"], e["visitor_id"]) for e in events] == [("unknown", "V0001")]

    # 4. search by photo: registered person -> their name and timeline
    r = search_by_photo(engine, db, gallery, cv2.resize(astro, (300, 300)))
    assert r["match"]["kind"] == "person" and r["match"]["id"] == res.person_id
    assert r["summary"]["sightings"] == 1 and r["logs"][0]["location"] == "Reception"

    # 5. search by photo: unregistered person -> visitor and where/when they were seen
    r = search_by_photo(engine, db, gallery, cv2.convertScaleAbs(hopper, alpha=1.1, beta=5))
    assert r["match"]["kind"] == "visitor" and r["match"]["id"] == "V0001"
    assert r["logs"][0]["visitor_id"] == "V0001"

    # 6. the visitor is registered from their snapshots; past sightings take the name
    reg, relabelled = register_visitor(svc, db, storage, "V0001", "Grace Hopper", consent=True)
    assert relabelled == 1
    assert db.get_visitor("V0001")["status"] == "registered"
    gallery.refresh_if_changed()
    r = search_by_photo(engine, db, gallery, hopper)
    assert r["match"]["kind"] == "person" and r["match"]["id"] == reg.person_id
    assert r["logs"][0]["person_name"] == "Grace Hopper"

    # 7. a blank image has no face
    from cctvface.search import SearchError
    with pytest.raises(SearchError):
        search_by_photo(engine, db, gallery, np.zeros((200, 200, 3), np.uint8))

    # 8. older unknown logs (from before visitor tracking) get a visitor ID from their snapshot
    from cctvface.utils import crop_face
    f = engine.detect(hopper)[0]
    key = storage.save_image("snapshots/old", crop_face(hopper, f.box))
    db.add_log("unknown", None, None, "cam-01", 9, None, key, 50.0)
    assert backfill_visitors(engine, db, storage) == 1
    assert db.query_logs(event_type="unknown")[-1]["visitor_id"] is not None


@pytest.mark.skipif(bool(missing_models()), reason="models not downloaded")
def test_search_with_no_match(db, storage):
    pytest.importorskip("matplotlib")
    from cctvface.face_engine import FaceEngine
    from cctvface.registration import RegistrationService
    from cctvface.search import search_by_photo

    astro, hopper = _sample_faces()
    engine = FaceEngine()
    RegistrationService(engine, db, storage).register_from_photos("Eileen Collins", [astro], consent=True)
    r = search_by_photo(engine, db, FaceGallery(db), hopper)
    assert r["match"] is None and r["candidates"][0]["similarity"] < config.SEARCH_THRESHOLD
