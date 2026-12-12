from __future__ import annotations

import json
from pathlib import Path

import pytest

from models.warmup_profile import load_warmup_profile, parse_warmup_profile

REPO_ROOT = Path(__file__).resolve().parents[1]


def _payload() -> dict:
    return json.loads((REPO_ROOT / "configs" / "fast.json").read_text())


def test_bundled_config_covers_no_cfg_and_guided_fast_paths() -> None:
    profile = load_warmup_profile(REPO_ROOT / "configs" / "fast.json")

    assert profile.cfg_scales == (1.0, 4.0)
    assert profile.cfg_modes == ("no_cfg", "single_cfg")
    assert profile.backbone_decode_branch_batch_sizes == (1, 2)
    assert profile.depth_decoder_batch_sizes == (1, 2)
    assert profile.codec_num_lanes == 1
    assert profile.codec_chunk_frames == 1
    assert profile.freeze_after_warmup is True
    assert {graph.branch_batch_size for graph in profile.backbone_prefill_graphs} == {
        1,
        2,
    }
    no_cfg_text_lengths = [
        graph.token_length
        for graph in profile.text_encoder_graphs
        if graph.batch_size == 1
    ]
    assert no_cfg_text_lengths == list(range(32, 513, 32))
    cfg_guided_text_lengths = [
        graph.token_length
        for graph in profile.text_encoder_graphs
        if graph.batch_size == 2
    ]
    assert cfg_guided_text_lengths == list(range(32, 513, 32))
    voice_direction_text_lengths = [
        graph.token_length
        for graph in profile.text_encoder_graphs
        if graph.batch_size == 4
    ]
    # ref_edit_tata merges the two positive and two negative text segments.
    assert voice_direction_text_lengths == [32, 64, 96, 128, 160, 256]


@pytest.mark.parametrize("declared", [[1, 2], [2, 1], [1, 2, 1]])
def test_depth_batches_are_canonical_in_warmup_and_serialization(declared) -> None:
    payload = _payload()
    payload["stages"]["depth_decoder"]["graphs"] = [
        {"batch_size": size} for size in declared
    ]
    profile = parse_warmup_profile(payload)
    assert profile.depth_decoder_batch_sizes == (1, 2)
    serialized = profile.to_dict()
    assert serialized["stages"]["depth_decoder"]["graphs"] == [
        {"batch_size": 1}, {"batch_size": 2},
    ]
    assert parse_warmup_profile(serialized).depth_decoder_batch_sizes == (1, 2)


def test_config_requires_decode_graph_for_each_cfg_shape() -> None:
    payload = _payload()
    payload["service"]["cfg_scales"] = [1.0, 4.0]
    payload["stages"]["backbone_decode"]["graphs"] = [{"branch_batch_size": 2}]

    with pytest.raises(ValueError, match="must match cfg_scales"):
        parse_warmup_profile(payload)


def test_config_requires_prefill_graphs_for_each_cfg_shape() -> None:
    payload = _payload()
    payload["service"]["cfg_scales"] = [1.0, 4.0]
    payload["stages"]["backbone_prefill"]["graphs"] = [
        graph
        for graph in payload["stages"]["backbone_prefill"]["graphs"]
        if graph["branch_batch_size"] == 2
    ]

    with pytest.raises(ValueError, match="backbone_(decode|prefill)"):
        parse_warmup_profile(payload)


def test_config_rejects_unaligned_bucket() -> None:
    payload = _payload()
    payload["stages"]["text_encoder"]["graphs"][0]["token_length"] = 33

    with pytest.raises(ValueError, match="multiples of 32"):
        parse_warmup_profile(payload)


def test_config_requires_synthetic_request() -> None:
    payload = _payload()
    del payload["warmup_request"]

    with pytest.raises(ValueError, match="warmup_request"):
        parse_warmup_profile(payload)
