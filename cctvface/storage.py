"""Private image storage.

`LocalStorage` keeps images under data/storage/, optionally encrypted with a
Fernet key. Anything exposing the same four methods (put_bytes, get_bytes,
delete, save_image) can replace it - e.g. an S3 or institutional-storage
backend when you move to the server.
"""
from __future__ import annotations

import uuid
from datetime import datetime
from pathlib import Path

import numpy as np

from . import config
from .utils import decode_image, encode_jpeg, write_atomic


class LocalStorage:
    def __init__(self, root: Path | str | None = None, key: str | None = None):
        self.root = Path(root or config.STORAGE_DIR).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        key = config.STORAGE_KEY if key is None else key
        self._fernet = None
        if key:
            from cryptography.fernet import Fernet

            self._fernet = Fernet(key.encode() if isinstance(key, str) else key)

    @property
    def encrypted(self) -> bool:
        return self._fernet is not None

    def _path(self, key: str) -> Path:
        path = (self.root / key).resolve()
        if self.root not in path.parents:
            raise ValueError(f"Invalid storage key: {key!r}")
        return path

    def put_bytes(self, key: str, data: bytes) -> None:
        if self._fernet:
            data = self._fernet.encrypt(data)
        write_atomic(self._path(key), data)

    def get_bytes(self, key: str) -> bytes:
        data = self._path(key).read_bytes()
        if key.endswith(".enc"):
            if not self._fernet:
                raise RuntimeError("This file is encrypted; set CCTV_STORAGE_KEY to read it")
            data = self._fernet.decrypt(data)
        return data

    def delete(self, key: str) -> None:
        self._path(key).unlink(missing_ok=True)

    def save_image(self, prefix: str, image: np.ndarray, quality: int = 92) -> str:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        key = f"{prefix.strip('/')}/{stamp}_{uuid.uuid4().hex[:8]}.jpg"
        if self._fernet:
            key += ".enc"
        self.put_bytes(key, encode_jpeg(image, quality))
        return key

    def load_image(self, key: str) -> np.ndarray | None:
        return decode_image(self.get_bytes(key))
