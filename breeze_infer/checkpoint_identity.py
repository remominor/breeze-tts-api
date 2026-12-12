"""Stable identity for the checkpoint files actually selected by the server."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def checkpoint_digest(model_dir: Path, weights_path: Path | None = None) -> str:
    if weights_path is not None:
        paths = [weights_path]
    else:
        index = model_dir / "model.safetensors.index.json"
        if index.is_file():
            paths = [model_dir / name for name in sorted(set(
                json.loads(index.read_text())["weight_map"].values()
            ))]
        else:
            paths = sorted(model_dir.glob("*.safetensors"))
            if not paths:
                paths = sorted(model_dir.glob("pytorch_model*.bin"))
    if not paths:
        raise FileNotFoundError("No checkpoint weight files found")
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode())
        digest.update(b"\0")
        with path.open("rb") as handle:
            while block := handle.read(8 * 1024 * 1024):
                digest.update(block)
    return f"sha256:{digest.hexdigest()}"
