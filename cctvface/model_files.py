"""Download and verify the ONNX model files."""
from __future__ import annotations

import urllib.request
from pathlib import Path

from . import config

_MIN_BYTES = 100_000  # both models are well above this; guards against LFS pointer files


def missing_models() -> list[Path]:
    return [p for p in config.MODEL_URLS if not p.exists() or p.stat().st_size < _MIN_BYTES]


def download_models(verbose: bool = True) -> None:
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for path, url in config.MODEL_URLS.items():
        if path.exists() and path.stat().st_size >= _MIN_BYTES:
            if verbose:
                print(f"[ok] {path.name} already present")
            continue
        if verbose:
            print(f"[..] downloading {path.name}")
        tmp = path.with_suffix(".part")
        req = urllib.request.Request(url, headers={"User-Agent": "cctvface/1.0"})
        with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as fh:
            while chunk := resp.read(1 << 16):
                fh.write(chunk)
        if tmp.stat().st_size < _MIN_BYTES:
            head = tmp.read_bytes()[:200]
            tmp.unlink(missing_ok=True)
            raise RuntimeError(
                f"Download of {path.name} looks wrong ({len(head)} bytes: {head[:60]!r}). "
                f"Download it manually from {url} into {config.MODELS_DIR}"
            )
        tmp.replace(path)
        if verbose:
            print(f"[ok] {path.name} ({path.stat().st_size // 1024} KB)")
