"""In-memory matrix of registered embeddings for fast matching."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import config
from .face_engine import EMBEDDING_DIM


@dataclass
class Match:
    person_id: str | None
    name: str | None
    similarity: float

    @property
    def known(self) -> bool:
        return self.person_id is not None


class FaceGallery:
    def __init__(self, db, threshold: float | None = None):
        self.db = db
        self.threshold = config.MATCH_THRESHOLD if threshold is None else threshold
        self.version = -1
        self._ids: list[str] = []
        self._names: list[str] = []
        self._matrix = np.zeros((0, EMBEDDING_DIM), dtype=np.float32)
        self.reload()

    def reload(self) -> None:
        version = self.db.gallery_version()
        rows = self.db.load_embeddings()
        self._ids = [r[0] for r in rows]
        self._names = [r[1] for r in rows]
        self._matrix = (
            np.vstack([r[2] for r in rows]).astype(np.float32)
            if rows else np.zeros((0, EMBEDDING_DIM), dtype=np.float32)
        )
        self.version = version

    def refresh_if_changed(self) -> bool:
        if self.db.gallery_version() != self.version:
            self.reload()
            return True
        return False

    @property
    def person_count(self) -> int:
        return len(set(self._ids))

    def match(self, embedding: np.ndarray) -> Match:
        if self._matrix.shape[0] == 0:
            return Match(None, None, 0.0)
        sims = self._matrix @ np.asarray(embedding, dtype=np.float32)
        i = int(np.argmax(sims))
        score = float(sims[i])
        if score >= self.threshold:
            return Match(self._ids[i], self._names[i], score)
        return Match(None, None, score)

    def rank(self, embedding: np.ndarray, k: int = 5) -> list[Match]:
        """Best score per registered person, highest first (no threshold applied)."""
        if self._matrix.shape[0] == 0:
            return []
        sims = self._matrix @ np.asarray(embedding, dtype=np.float32)
        best: dict[str, Match] = {}
        for pid, name, score in zip(self._ids, self._names, sims):
            if pid not in best or score > best[pid].similarity:
                best[pid] = Match(pid, name, float(score))
        return sorted(best.values(), key=lambda m: m.similarity, reverse=True)[:k]
