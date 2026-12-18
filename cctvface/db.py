"""SQLite storage for people, face embeddings, unregistered visitors and entry logs.

Everything lives in one file: data/cctv.db (see README, "Where is the data?").
Older databases are upgraded automatically when the program starts.
"""
from __future__ import annotations

import sqlite3
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from . import config

MODEL_NAME = "sface_2021dec"

SCHEMA = """
CREATE TABLE IF NOT EXISTS persons (
    person_id      TEXT PRIMARY KEY,
    name           TEXT NOT NULL,
    consent_status TEXT NOT NULL,
    consent_note   TEXT,
    created_at     TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS face_samples (
    sample_id  INTEGER PRIMARY KEY AUTOINCREMENT,
    person_id  TEXT NOT NULL REFERENCES persons(person_id) ON DELETE CASCADE,
    image_key  TEXT NOT NULL,
    embedding  BLOB NOT NULL,
    model      TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_samples_person ON face_samples(person_id);
CREATE TABLE IF NOT EXISTS entry_logs (
    log_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    event_type   TEXT NOT NULL,          -- 'entry' | 'unknown'
    person_id    TEXT,
    person_name  TEXT,
    camera_id    TEXT NOT NULL,
    track_id     INTEGER,
    similarity   REAL,
    snapshot_key TEXT,
    ts_epoch     REAL NOT NULL,
    created_at   TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_logs_ts ON entry_logs(ts_epoch);
CREATE INDEX IF NOT EXISTS idx_logs_person ON entry_logs(person_id, ts_epoch);
CREATE TABLE IF NOT EXISTS visitors (
    visitor_id      TEXT PRIMARY KEY,      -- V0001, V0002, ...
    embedding       BLOB NOT NULL,         -- running average of their faces
    samples         INTEGER NOT NULL DEFAULT 1,
    sightings       INTEGER NOT NULL DEFAULT 0,
    first_seen      REAL NOT NULL,
    last_seen       REAL NOT NULL,
    thumb_key       TEXT,                  -- clearest snapshot so far
    thumb_quality   REAL NOT NULL DEFAULT 0,
    status          TEXT NOT NULL DEFAULT 'unregistered',  -- 'unregistered' | 'registered'
    person_id       TEXT,                  -- set when the visitor is registered
    model           TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""

# Columns added after the first release: (table, column, SQL type). Added in place on old databases.
MIGRATIONS = [
    ("persons", "reg_method", "TEXT NOT NULL DEFAULT 'camera'"),   # camera | photo | visitor | upload
    ("entry_logs", "visitor_id", "TEXT"),
    ("entry_logs", "location", "TEXT"),
    ("entry_logs", "embedding", "BLOB"),
]


def local_iso(epoch: float | None = None) -> str:
    dt = datetime.fromtimestamp(time.time() if epoch is None else epoch).astimezone()
    return dt.isoformat(timespec="seconds")


def _vec(blob) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32)


def _blob(vec) -> bytes:
    return np.asarray(vec, dtype=np.float32).tobytes()


class Database:
    def __init__(self, path: Path | str | None = None):
        self.path = Path(path or config.DB_PATH)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(SCHEMA)
            for table, column, sqltype in MIGRATIONS:
                cols = {r["name"] for r in conn.execute(f"PRAGMA table_info({table})")}
                if column not in cols:
                    conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {sqltype}")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_logs_visitor ON entry_logs(visitor_id, ts_epoch)")
            conn.execute("INSERT OR IGNORE INTO meta(key, value) VALUES ('gallery_version', '0')")

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(self.path, timeout=15)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA journal_mode = WAL")  # live.py writes while the dashboard reads
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    # -- gallery version (lets running processes notice new registrations) -------
    def gallery_version(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT value FROM meta WHERE key = 'gallery_version'").fetchone()
        return int(row["value"]) if row else 0

    def bump_gallery_version(self) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE meta SET value = CAST(value AS INTEGER) + 1 WHERE key = 'gallery_version'"
            )

    # -- persons ----------------------------------------------------------------
    def add_person(self, name: str, consent_status: str = "granted", consent_note: str = "",
                   reg_method: str = "camera") -> str:
        person_id = "P" + uuid.uuid4().hex[:10].upper()
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO persons(person_id, name, consent_status, consent_note, created_at, reg_method) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (person_id, name, consent_status, consent_note, local_iso(), reg_method),
            )
        return person_id

    def add_sample(self, person_id: str, image_key: str, embedding: np.ndarray) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO face_samples(person_id, image_key, embedding, model, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (person_id, image_key, _blob(embedding), MODEL_NAME, local_iso()),
            )
            return int(cur.lastrowid)

    def get_person(self, person_id: str) -> dict | None:
        sql = """
        SELECT p.*,
               (SELECT COUNT(*) FROM face_samples s WHERE s.person_id = p.person_id) AS samples,
               (SELECT image_key FROM face_samples s WHERE s.person_id = p.person_id
                 ORDER BY sample_id LIMIT 1) AS thumb_key
        FROM persons p WHERE p.person_id = ?
        """
        with self._connect() as conn:
            row = conn.execute(sql, (person_id,)).fetchone()
        return dict(row) if row else None

    def list_persons(self) -> list[dict]:
        sql = """
        SELECT p.*,
               (SELECT COUNT(*) FROM face_samples s WHERE s.person_id = p.person_id) AS samples,
               (SELECT image_key FROM face_samples s WHERE s.person_id = p.person_id
                 ORDER BY sample_id LIMIT 1) AS thumb_key,
               (SELECT created_at FROM entry_logs l WHERE l.person_id = p.person_id
                 ORDER BY ts_epoch DESC LIMIT 1) AS last_seen,
               (SELECT COUNT(*) FROM entry_logs l WHERE l.person_id = p.person_id) AS sightings
        FROM persons p ORDER BY p.name COLLATE NOCASE
        """
        with self._connect() as conn:
            return [dict(r) for r in conn.execute(sql)]

    def delete_person(self, person_id: str) -> list[str]:
        """Delete a person and their face samples. Returns the storage keys to remove."""
        with self._connect() as conn:
            keys = [
                r["image_key"]
                for r in conn.execute("SELECT image_key FROM face_samples WHERE person_id = ?", (person_id,))
            ]
            conn.execute("DELETE FROM persons WHERE person_id = ?", (person_id,))
            conn.execute("UPDATE visitors SET status = 'unregistered', person_id = NULL WHERE person_id = ?",
                         (person_id,))
        self.bump_gallery_version()
        return list(dict.fromkeys(keys))

    def load_embeddings(self) -> list[tuple[str, str, np.ndarray]]:
        """(person_id, name, embedding) for every sample of a consented person."""
        sql = """
        SELECT s.person_id, p.name, s.embedding FROM face_samples s
        JOIN persons p ON p.person_id = s.person_id
        WHERE p.consent_status = 'granted' AND s.model = ?
        """
        with self._connect() as conn:
            rows = conn.execute(sql, (MODEL_NAME,)).fetchall()
        return [(r["person_id"], r["name"], _vec(r["embedding"])) for r in rows]

    # -- unregistered visitors -----------------------------------------------------
    def _next_visitor_id(self, conn) -> str:
        row = conn.execute(
            "SELECT MAX(CAST(SUBSTR(visitor_id, 2) AS INTEGER)) AS n FROM visitors"
        ).fetchone()
        return f"V{(row['n'] or 0) + 1:04d}"

    def visitor_embeddings(self, include_registered: bool = False) -> list[tuple[str, np.ndarray]]:
        sql = "SELECT visitor_id, embedding FROM visitors WHERE model = ?"
        if not include_registered:
            sql += " AND status = 'unregistered'"
        with self._connect() as conn:
            return [(r["visitor_id"], _vec(r["embedding"])) for r in conn.execute(sql, (MODEL_NAME,))]

    def match_visitor(self, embedding: np.ndarray, threshold: float | None = None,
                      include_registered: bool = False) -> tuple[str | None, float]:
        thr = config.VISITOR_MATCH_THRESHOLD if threshold is None else threshold
        rows = self.visitor_embeddings(include_registered)
        if not rows:
            return None, 0.0
        sims = np.vstack([v for _, v in rows]) @ np.asarray(embedding, dtype=np.float32)
        i = int(np.argmax(sims))
        return (rows[i][0], float(sims[i])) if sims[i] >= thr else (None, float(sims[i]))

    def assign_visitor(self, embedding: np.ndarray, ts: float, thumb_key: str | None = None,
                       quality: float = 0.0, threshold: float | None = None) -> tuple[str, bool]:
        """Find the visitor this face belongs to, or create a new one. Returns (visitor_id, is_new)."""
        emb = np.asarray(embedding, dtype=np.float32)
        emb = emb / (np.linalg.norm(emb) + 1e-12)
        vid, _ = self.match_visitor(emb, threshold)
        with self._connect() as conn:
            if vid is None:
                vid = self._next_visitor_id(conn)
                conn.execute(
                    "INSERT INTO visitors(visitor_id, embedding, samples, sightings, first_seen, last_seen, "
                    "thumb_key, thumb_quality, model) VALUES (?, ?, 1, 0, ?, ?, ?, ?, ?)",
                    (vid, _blob(emb), ts, ts, thumb_key, quality if thumb_key else 0.0, MODEL_NAME),
                )
                return vid, True
            row = conn.execute("SELECT * FROM visitors WHERE visitor_id = ?", (vid,)).fetchone()
            n = min(int(row["samples"]), 20)  # recent faces keep some weight
            new = (_vec(row["embedding"]) * n + emb) / (n + 1)
            new /= np.linalg.norm(new) + 1e-12
            better_thumb = thumb_key is not None and quality >= float(row["thumb_quality"])
            conn.execute(
                "UPDATE visitors SET embedding = ?, samples = samples + 1, "
                "first_seen = MIN(first_seen, ?), last_seen = MAX(last_seen, ?), "
                "thumb_key = CASE WHEN ? THEN ? ELSE thumb_key END, "
                "thumb_quality = CASE WHEN ? THEN ? ELSE thumb_quality END WHERE visitor_id = ?",
                (_blob(new), ts, ts, better_thumb, thumb_key, better_thumb, quality, vid),
            )
            return vid, False

    def update_visitor_thumb(self, visitor_id: str, thumb_key: str, quality: float) -> bool:
        """Use this snapshot as the visitor's picture if it is the clearest so far."""
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE visitors SET thumb_key = ?, thumb_quality = ? WHERE visitor_id = ? "
                "AND (thumb_key IS NULL OR thumb_quality <= ?)", (thumb_key, quality, visitor_id, quality))
            return cur.rowcount > 0

    def get_visitor(self, visitor_id: str) -> dict | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT v.*, (SELECT COUNT(*) FROM entry_logs l WHERE l.visitor_id = v.visitor_id) AS events, "
                "(SELECT location FROM entry_logs l WHERE l.visitor_id = v.visitor_id "
                " ORDER BY ts_epoch DESC LIMIT 1) AS last_location, "
                "(SELECT camera_id FROM entry_logs l WHERE l.visitor_id = v.visitor_id "
                " ORDER BY ts_epoch DESC LIMIT 1) AS last_camera "
                "FROM visitors v WHERE v.visitor_id = ?", (visitor_id,)).fetchone()
        return self._visitor_dict(row) if row else None

    def list_visitors(self, status: str | None = "unregistered") -> list[dict]:
        sql = ("SELECT v.*, (SELECT COUNT(*) FROM entry_logs l WHERE l.visitor_id = v.visitor_id) AS events, "
               "(SELECT location FROM entry_logs l WHERE l.visitor_id = v.visitor_id "
               " ORDER BY ts_epoch DESC LIMIT 1) AS last_location, "
               "(SELECT camera_id FROM entry_logs l WHERE l.visitor_id = v.visitor_id "
               " ORDER BY ts_epoch DESC LIMIT 1) AS last_camera FROM visitors v")
        args: list = []
        if status:
            sql += " WHERE v.status = ?"
            args.append(status)
        sql += " ORDER BY v.last_seen DESC"
        with self._connect() as conn:
            return [self._visitor_dict(r) for r in conn.execute(sql, args)]

    @staticmethod
    def _visitor_dict(row) -> dict:
        d = dict(row)
        d.pop("embedding", None)
        d["first_seen_at"] = local_iso(d["first_seen"])
        d["last_seen_at"] = local_iso(d["last_seen"])
        return d

    def set_visitor_registered(self, visitor_id: str, person_id: str, name: str) -> int:
        """Link a visitor (and all their past sightings) to a newly registered person."""
        with self._connect() as conn:
            conn.execute("UPDATE visitors SET status = 'registered', person_id = ? WHERE visitor_id = ?",
                         (person_id, visitor_id))
            cur = conn.execute("UPDATE entry_logs SET person_id = ?, person_name = ? WHERE visitor_id = ?",
                               (person_id, name, visitor_id))
            return cur.rowcount

    def delete_visitor(self, visitor_id: str) -> list[str]:
        """Forget a visitor: removes their face template and snapshots; log rows stay without a photo."""
        with self._connect() as conn:
            keys = [r["snapshot_key"] for r in conn.execute(
                "SELECT snapshot_key FROM entry_logs WHERE visitor_id = ? AND snapshot_key IS NOT NULL",
                (visitor_id,))]
            row = conn.execute("SELECT thumb_key FROM visitors WHERE visitor_id = ?", (visitor_id,)).fetchone()
            if row and row["thumb_key"]:
                keys.append(row["thumb_key"])
            conn.execute("UPDATE entry_logs SET snapshot_key = NULL, embedding = NULL, visitor_id = NULL "
                         "WHERE visitor_id = ?", (visitor_id,))
            conn.execute("DELETE FROM visitors WHERE visitor_id = ?", (visitor_id,))
        return list(dict.fromkeys(keys))

    # -- logs -------------------------------------------------------------------
    def add_log(
        self,
        event_type: str,
        person_id: str | None,
        person_name: str | None,
        camera_id: str,
        track_id: int | None,
        similarity: float | None,
        snapshot_key: str | None,
        ts_epoch: float | None = None,
        visitor_id: str | None = None,
        location: str | None = None,
        embedding: np.ndarray | None = None,
    ) -> int:
        ts = time.time() if ts_epoch is None else ts_epoch
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO entry_logs(event_type, person_id, person_name, camera_id, track_id, "
                "similarity, snapshot_key, ts_epoch, created_at, visitor_id, location, embedding) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (event_type, person_id, person_name, camera_id, track_id,
                 None if similarity is None else round(float(similarity), 4),
                 snapshot_key, ts, local_iso(ts), visitor_id, location,
                 None if embedding is None else _blob(embedding)),
            )
            if visitor_id:
                conn.execute("UPDATE visitors SET sightings = sightings + 1 WHERE visitor_id = ?", (visitor_id,))
            return int(cur.lastrowid)

    def last_entry_epoch(self, person_id: str) -> float | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT MAX(ts_epoch) AS t FROM entry_logs WHERE person_id = ? AND event_type = 'entry'",
                (person_id,),
            ).fetchone()
        return row["t"] if row and row["t"] is not None else None

    def last_visitor_epoch(self, visitor_id: str) -> float | None:
        with self._connect() as conn:
            row = conn.execute("SELECT MAX(ts_epoch) AS t FROM entry_logs WHERE visitor_id = ?",
                               (visitor_id,)).fetchone()
        return row["t"] if row and row["t"] is not None else None

    def query_logs(
        self,
        limit: int = 200,
        person_id: str | None = None,
        event_type: str | None = None,
        date: str | None = None,  # YYYY-MM-DD, local
        camera_id: str | None = None,
        visitor_id: str | None = None,
    ) -> list[dict]:
        where, args = [], []
        if person_id:
            where.append("person_id = ?"); args.append(person_id)
        if visitor_id:
            where.append("visitor_id = ?"); args.append(visitor_id)
        if event_type:
            where.append("event_type = ?"); args.append(event_type)
        if camera_id:
            where.append("camera_id = ?"); args.append(camera_id)
        if date:
            start = datetime.strptime(date, "%Y-%m-%d")
            where.append("ts_epoch >= ? AND ts_epoch < ?")
            args += [start.timestamp(), (start + timedelta(days=1)).timestamp()]
        sql = ("SELECT log_id, event_type, person_id, person_name, camera_id, track_id, similarity, "
               "snapshot_key, ts_epoch, created_at, visitor_id, location FROM entry_logs")
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY ts_epoch DESC, log_id DESC LIMIT ?"
        args.append(int(limit))
        with self._connect() as conn:
            return [dict(r) for r in conn.execute(sql, args)]

    def unknown_logs_without_visitor(self) -> list[dict]:
        with self._connect() as conn:
            return [dict(r) for r in conn.execute(
                "SELECT log_id, snapshot_key, ts_epoch FROM entry_logs WHERE event_type = 'unknown' "
                "AND visitor_id IS NULL AND snapshot_key IS NOT NULL ORDER BY ts_epoch")]

    def attach_visitor_to_log(self, log_id: int, visitor_id: str, embedding: np.ndarray) -> None:
        with self._connect() as conn:
            conn.execute("UPDATE entry_logs SET visitor_id = ?, embedding = ? WHERE log_id = ?",
                         (visitor_id, _blob(embedding), log_id))
            conn.execute("UPDATE visitors SET sightings = sightings + 1 WHERE visitor_id = ?", (visitor_id,))

    def stats(self) -> dict:
        midnight = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
        with self._connect() as conn:
            one = lambda sql, *a: conn.execute(sql, a).fetchone()[0]  # noqa: E731
            return {
                "persons": one("SELECT COUNT(*) FROM persons"),
                "samples": one("SELECT COUNT(*) FROM face_samples"),
                "entries_today": one(
                    "SELECT COUNT(*) FROM entry_logs WHERE event_type='entry' AND ts_epoch >= ?", midnight),
                "unknown_today": one(
                    "SELECT COUNT(*) FROM entry_logs WHERE event_type='unknown' AND ts_epoch >= ?", midnight),
                "total_logs": one("SELECT COUNT(*) FROM entry_logs"),
                "visitors": one("SELECT COUNT(*) FROM visitors WHERE status = 'unregistered'"),
                "visitors_today": one(
                    "SELECT COUNT(*) FROM visitors WHERE status = 'unregistered' AND last_seen >= ?", midnight),
            }

    def media_key_known(self, key: str) -> bool:
        with self._connect() as conn:
            if conn.execute("SELECT 1 FROM face_samples WHERE image_key = ?", (key,)).fetchone():
                return True
            if conn.execute("SELECT 1 FROM visitors WHERE thumb_key = ?", (key,)).fetchone():
                return True
            return conn.execute("SELECT 1 FROM entry_logs WHERE snapshot_key = ?", (key,)).fetchone() is not None

    def expire_snapshots(self, older_than_days: int) -> list[str]:
        cutoff = time.time() - older_than_days * 86400
        with self._connect() as conn:
            keys = [
                r["snapshot_key"]
                for r in conn.execute(
                    "SELECT snapshot_key FROM entry_logs WHERE snapshot_key IS NOT NULL AND ts_epoch < ?",
                    (cutoff,),
                )
            ]
            in_use = {r["thumb_key"] for r in conn.execute("SELECT thumb_key FROM visitors WHERE thumb_key IS NOT NULL")}
            conn.execute(
                "UPDATE entry_logs SET snapshot_key = NULL WHERE snapshot_key IS NOT NULL AND ts_epoch < ?",
                (cutoff,),
            )
        return [k for k in keys if k not in in_use]
