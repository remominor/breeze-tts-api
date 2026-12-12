import json

from breeze_infer.checkpoint_identity import checkpoint_digest


def test_checkpoint_digest_tracks_selected_weights(tmp_path) -> None:
    (tmp_path / "a.safetensors").write_bytes(b"first")
    (tmp_path / "b.safetensors").write_bytes(b"second")
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {"left": "a.safetensors", "right": "b.safetensors"},
    }))
    first = checkpoint_digest(tmp_path)
    assert first.startswith("sha256:")
    assert checkpoint_digest(tmp_path) == first
    (tmp_path / "b.safetensors").write_bytes(b"changed")
    assert checkpoint_digest(tmp_path) != first
    hybrid = tmp_path / "override.safetensors"
    hybrid.write_bytes(b"quantized")
    assert checkpoint_digest(tmp_path, hybrid) != checkpoint_digest(tmp_path)
