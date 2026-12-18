"""Modules 3-5: live recognition, face tracking and entry-event logging.

Each face is followed across frames by a simple IoU tracker. A track becomes
an *entry* once it matches the same registered person in CONFIRM_FRAMES
frames, and is logged once (plus a per-person cooldown so someone standing in
front of the camera isn't logged every second). A track that keeps failing to
match is logged once as *unknown*.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import config
from .utils import crop_face


def iou(a, b) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


@dataclass
class Track:
    track_id: int
    box: tuple
    first_seen: float
    last_seen: float
    votes: dict = field(default_factory=dict)  # person_id -> matching frames
    names: dict = field(default_factory=dict)
    best_similarity: dict = field(default_factory=dict)
    unknown_hits: int = 0
    frames: int = 0
    decided: bool = False
    person_id: str | None = None
    status: str = "pending"  # pending | known | cooldown | unknown
    label: str = "Checking..."
    visitor_id: str | None = None
    emb_sum: object = None  # running sum of this track's face embeddings
    emb_n: int = 0

    def observe(self, match, embedding=None) -> None:
        self.frames += 1
        if embedding is not None:
            e = np.asarray(embedding, dtype=np.float32)
            self.emb_sum = e.copy() if self.emb_sum is None else self.emb_sum + e
            self.emb_n += 1
        if match.known:
            pid = match.person_id
            self.votes[pid] = self.votes.get(pid, 0) + 1
            self.names[pid] = match.name
            self.best_similarity[pid] = max(self.best_similarity.get(pid, 0.0), match.similarity)
        else:
            self.unknown_hits += 1

    def mean_embedding(self):
        if self.emb_sum is None:
            return None
        m = self.emb_sum / max(1, self.emb_n)
        return m / (np.linalg.norm(m) + 1e-12)

    def leader(self) -> tuple[str | None, int]:
        if not self.votes:
            return None, 0
        pid = max(self.votes, key=self.votes.get)
        return pid, self.votes[pid]


class IoUTracker:
    def __init__(self, iou_threshold: float = 0.3, max_age: float | None = None):
        self.iou_threshold = iou_threshold
        self.max_age = config.TRACK_MAX_AGE_SECONDS if max_age is None else max_age
        self.tracks: dict[int, Track] = {}
        self._next_id = 1

    def update(self, boxes: list, now: float) -> list[Track]:
        for tid in [t for t, tr in self.tracks.items() if now - tr.last_seen > self.max_age]:
            del self.tracks[tid]
        pairs = sorted(
            ((iou(tr.box, b), tid, i) for tid, tr in self.tracks.items() for i, b in enumerate(boxes)),
            reverse=True,
        )
        assigned: dict[int, int] = {}
        used: set[int] = set()
        for score, tid, i in pairs:
            if score < self.iou_threshold:
                break
            if tid in used or i in assigned:
                continue
            assigned[i] = tid
            used.add(tid)
        result = []
        for i, box in enumerate(boxes):
            if i in assigned:
                tr = self.tracks[assigned[i]]
                tr.box, tr.last_seen = box, now
            else:
                tr = Track(self._next_id, box, now, now)
                self.tracks[tr.track_id] = tr
                self._next_id += 1
            result.append(tr)
        return result


class RecognitionPipeline:
    def __init__(self, engine, db, storage, gallery, camera_id: str | None = None, clock=time.time,
                 location: str | None = None):
        self.engine = engine
        self.db = db
        self.storage = storage
        self.gallery = gallery
        self.camera_id = camera_id or config.CAMERA_ID
        self.location = location or config.CAMERA_LOCATION
        self.clock = clock
        self.tracker = IoUTracker()
        self._last_entry: dict[str, float] = {}
        self._last_visitor: dict[str, float] = {}

    def process(self, frame, now: float | None = None):
        """Returns ([(face, track), ...], [event dict, ...]) for this frame."""
        now = self.clock() if now is None else now
        faces = [f for f in self.engine.detect(frame) if f.size >= config.MIN_FACE_SIZE]
        tracks = self.tracker.update([f.box for f in faces], now)
        results, events = [], []
        for face, track in zip(faces, tracks):
            if not track.decided:  # once decided, skip the (expensive) embedding step
                emb = self.engine.embed(frame, face)
                track.observe(self.gallery.match(emb), emb)
                event = self._decide(frame, face, track, now)
                if event:
                    events.append(event)
            results.append((face, track))
        return results, events

    def _snapshot(self, frame, face, enabled: bool) -> str | None:
        if not enabled:
            return None
        day = time.strftime("%Y-%m-%d")
        return self.storage.save_image(f"snapshots/{day}", crop_face(frame, face.box), quality=85)

    def _decide(self, frame, face, track: Track, now: float):
        pid, votes = track.leader()
        if pid and votes >= config.CONFIRM_FRAMES:
            name = track.names[pid]
            track.decided, track.person_id, track.label = True, pid, name
            last = self._last_entry.get(pid)
            if last is None:
                last = self.db.last_entry_epoch(pid)
            if last is not None and now - last < config.ENTRY_COOLDOWN_SECONDS:
                track.status = "cooldown"
                return None
            sim = track.best_similarity[pid]
            snap = self._snapshot(frame, face, config.SAVE_ENTRY_SNAPSHOTS)
            log_id = self.db.add_log("entry", pid, name, self.camera_id, track.track_id, sim, snap, now,
                                     location=self.location, embedding=track.mean_embedding())
            self._last_entry[pid] = now
            track.status = "known"
            return {"log_id": log_id, "event_type": "entry", "person_id": pid, "name": name,
                    "similarity": sim, "track_id": track.track_id, "ts": now, "location": self.location}

        if track.unknown_hits >= config.UNKNOWN_FRAMES:
            track.decided, track.status, track.label = True, "unknown", "Unknown"
            # Group this unregistered face with earlier sightings of the same person (V0001, ...).
            emb = track.mean_embedding()
            vid = None
            if emb is not None:
                vid, _ = self.db.assign_visitor(emb, now)
                track.visitor_id, track.label = vid, f"Unknown {vid}"
                last = self._last_visitor.get(vid)
                if last is None:
                    last = self.db.last_visitor_epoch(vid)
                if last is not None and now - last < config.ENTRY_COOLDOWN_SECONDS:
                    return None  # same visitor seen moments ago: keep one log row
                self._last_visitor[vid] = now
            snap = self._snapshot(frame, face, config.SAVE_UNKNOWN_SNAPSHOTS)
            if vid and snap:
                self.db.update_visitor_thumb(vid, snap, float(face.size))
            log_id = self.db.add_log("unknown", None, None, self.camera_id, track.track_id, None, snap, now,
                                     visitor_id=vid, location=self.location, embedding=emb)
            return {"log_id": log_id, "event_type": "unknown", "person_id": None, "name": None,
                    "similarity": None, "track_id": track.track_id, "ts": now,
                    "visitor_id": vid, "location": self.location}

        track.label = f"{track.names[pid]}?" if pid else "Checking..."
        return None


COLORS = {"known": (60, 200, 60), "cooldown": (60, 200, 60), "unknown": (40, 40, 230), "pending": (0, 200, 230)}


def draw_results(frame, results) -> None:
    for face, track in results:
        x, y, w, h = face.box
        color = COLORS.get(track.status, (200, 200, 200))
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        text = f"{track.label}  #{track.track_id}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        ty = max(th + 6, y)
        cv2.rectangle(frame, (x, ty - th - 6), (x + tw + 6, ty), color, -1)
        cv2.putText(frame, text, (x + 3, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
