"""Stable identity for the checkpoint files actually selected by the server."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def _digest_paths(root: Path, paths: list[Path]) -> str:
    if not paths:
        raise FileNotFoundError("No identity files found")
    digest = hashlib.sha256()
    for path in paths:
        digest.update(str(path.relative_to(root)).encode())
        digest.update(b"\0")
        with path.open("rb") as handle:
            while block := handle.read(8 * 1024 * 1024):
                digest.update(block)
    return f"sha256:{digest.hexdigest()}"


def checkpoint_digest(model_dir: Path, weights_path: Path | None = None) -> str:
    if weights_path is not None:
        # Overrides may live outside model_dir; hash the filename and bytes.
        return _digest_paths(weights_path.parent, [weights_path])
    index = model_dir / "model.safetensors.index.json"
    if index.is_file():
        names = sorted(set(json.loads(index.read_text())["weight_map"].values()))
        paths = [index, *(model_dir / name for name in names)]
    else:
        paths = sorted(model_dir.glob("*.safetensors"))
        if not paths:
            paths = sorted(model_dir.glob("pytorch_model*.bin"))
    if not paths:
        raise FileNotFoundError("No checkpoint weight files found")
    return _digest_paths(model_dir, paths)


def model_config_digest(model_dir: Path) -> str:
    return _digest_paths(model_dir, [model_dir / "config.json"])


def codec_digest(model_dir: Path) -> str:
    root = model_dir / "audio_tokenizer"
    paths = sorted(path for path in root.rglob("*") if path.is_file()
                   and not any(part.startswith(".") for part in path.relative_to(root).parts))
    return _digest_paths(root, paths)
