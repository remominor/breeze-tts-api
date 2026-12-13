import json

from breeze_infer.checkpoint_identity import (
    checkpoint_digest,
    codec_digest,
    model_config_digest,
)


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


def test_index_config_and_codec_changes_have_separate_identities(tmp_path) -> None:
    (tmp_path / "a.safetensors").write_bytes(b"weights")
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": {"layer": "a.safetensors"}}))
    checkpoint = checkpoint_digest(tmp_path)
    index.write_text(json.dumps({"weight_map": {"other_layer": "a.safetensors"}}))
    assert checkpoint_digest(tmp_path) != checkpoint

    config = tmp_path / "config.json"
    config.write_text('{"setting":1}')
    config_id = model_config_digest(tmp_path)
    config.write_text('{"setting":2}')
    assert model_config_digest(tmp_path) != config_id

    codec = tmp_path / "audio_tokenizer"
    codec.mkdir()
    (codec / "config.json").write_text("codec")
    (codec / "model.safetensors").write_bytes(b"codec-weights")
    codec_id = codec_digest(tmp_path)
    (codec / "model.safetensors").write_bytes(b"new-codec-weights")
    assert codec_digest(tmp_path) != codec_id
