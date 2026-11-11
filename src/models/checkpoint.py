"""Save and reload fitted forecasters with a recorded SHA-256.

Checkpoints use joblib (pickle). Loading a pickle can execute code, so a
checkpoint is loaded only if its hash matches the value recorded when this
project saved it. Never load checkpoints from other sources.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import joblib


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_checkpoint(forecaster, path: Path) -> str:
    """Write the forecaster and return the file's SHA-256."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite checkpoint {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(forecaster, path)
    return _sha256(path)


def load_checkpoint(path: Path, expected_sha256: str):
    """Load a checkpoint only after its hash matches the recorded value."""
    path = Path(path)
    actual = _sha256(path)
    if actual != expected_sha256:
        raise ValueError(f"Checkpoint hash mismatch for {path}: refusing to load")
    return joblib.load(path)
