from __future__ import annotations

import asyncio
import base64
import gc
import inspect
import json
import logging
import shutil
import subprocess
import threading
import time
import weakref
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from fastapi import HTTPException
from fastapi.testclient import TestClient
from starlette.requests import ClientDisconnect

from breeze_infer.api import (
    DEFAULT_CFG_SCALE,
    _lifespan,
    _load_app,
    _normalise_instruction_for_cfg,
    _parse_seed,
    _parse_stream,
    _pcm16,
    _profile_request,
    _prompt_token_count,
    _quiet_expected_torch_compile_warnings,
    _release_cuda_memory,
    _unload_app,
    _validate_speakable_text,
    _voice_item,
    app,
    health,
    load_model,
    metrics,
    speech,
    unload_model,
    voices,
)
from breeze_infer.api import (
    MAX_NEW_TOKENS as API_MAX_NEW_TOKENS,
)
from breeze_infer.api import (
    MAX_SEQ_LEN as API_MAX_SEQ_LEN,
)
from breeze_infer.observability import new_service_metrics
from breeze_infer.profiles import ProfileStore
from breeze_infer.speech_contract import normalize_speech_fields
from infer import MAX_NEW_TOKENS as CLI_MAX_NEW_TOKENS
from infer import MAX_SEQ_LEN as CLI_MAX_SEQ_LEN


class _JsonRequest:
    def __init__(self, body: dict):
        self.body = body
        self.headers = {"content-type": "application/json"}

    async def stream(self):
        yield json.dumps(self.body).encode()

    async def is_disconnected(self) -> bool:
        return False


class _FormRequest(_JsonRequest):
    def __init__(self, body: dict):
        super().__init__(body)
        self.headers = {"content-type": "multipart/form-data"}

    async def form(self) -> dict:
        return self.body


class _Upload:
    filename = "reference.wav"

    async def read(self, _limit: int) -> bytes:
        return b"audio"


class _Tokenizer:
    def __call__(self, text: str, **_kwargs):
        return {"input_ids": list(range(max(1, len(text.split()))))}

    def convert_ids_to_tokens(self, ids):
        return ["token"] * len(ids)


def _configure_fake_speech_state(monkeypatch, *, runtime_error: bool = False) -> None:
    import breeze_infer.api as api_module

    class _Runtime:
        fast_enabled = True
        sample_rate = 24_000

        def iter_audio_chunks(self, _inputs, *, request_id, seed=None, cancel_event=None):
            if runtime_error:
                raise RuntimeError(f"failed {request_id}")
            yield SimpleNamespace(audio=np.array([0.25, -0.25], dtype=np.float32))

    app.state.metrics = new_service_metrics()
    app.state.profiles = _MissingProfileStore()
    app.state.runtime = _Runtime()
    app.state.tokenizer = _Tokenizer()
    app.state.audio_tokenizer = object()
    app.state.model = object()
    app.state.cfg = SimpleNamespace(
        max_ref_audio_bytes=1024,
        weights=None,
        fast_all=None,
        fast_text_encoder=False,
        fast_backbone_prefill=False,
        fast_backbone_decode=True,
        fast_depth_decoder=False,
        fast_codec=False,
    )
    app.state.start_time = time.monotonic()
    monkeypatch.setattr(api_module, "set_all_seeds", lambda _seed: None)
    monkeypatch.setattr(
        api_module,
        "prepare_inputs",
        lambda *_args, **_kwargs: {
            "input_ids": torch.zeros((1, 8), dtype=torch.long),
            "cfg_negative_prompt_ids": torch.zeros((1, 8), dtype=torch.long),
        },
    )


def test_api_exposes_only_health_and_streaming_speech() -> None:
    paths = {
        route.path
        for route in app.routes
        if getattr(route, "path", "").startswith("/")
    }

    assert "/health" in paths
    assert "/v1/audio/speech" in paths
    assert "/v1/model/load" in paths
    assert "/v1/model/unload" in paths
    assert "/internal/model/load" in paths
    assert "/internal/model/unload" in paths
    assert "/api/ref-audio-codes" not in paths


def test_model_lifecycle_internal_routes_are_aliases() -> None:
    routes = {
        route.path: route.endpoint
        for route in app.routes
        if hasattr(route, "path") and hasattr(route, "endpoint")
    }

    assert routes["/internal/model/load"] is routes["/v1/model/load"]
    assert routes["/internal/model/unload"] is routes["/v1/model/unload"]


def test_health_reports_initialized_cuda_allocator_usage(monkeypatch) -> None:
    import breeze_infer.api as api_module

    _configure_fake_speech_state(monkeypatch)
    monkeypatch.setattr(
        api_module,
        "cuda_snapshot",
        lambda: {
            "available": True,
            "initialized": True,
            "device_index": 1,
            "allocated_mb": 1842.4,
            "reserved_mb": 2015.6,
        },
    )

    payload = json.loads(health().body)

    assert payload["device"] == "cuda:1"
    assert payload["vram_allocated_mb"] == 1842
    assert payload["vram_reserved_mb"] == 2016


def test_health_omits_cuda_fields_before_cuda_initialization(monkeypatch) -> None:
    import breeze_infer.api as api_module

    _configure_fake_speech_state(monkeypatch)
    monkeypatch.setattr(
        api_module,
        "cuda_snapshot",
        lambda: {"available": True, "initialized": False},
    )

    payload = json.loads(health().body)

    assert "device" not in payload
    assert "vram_allocated_mb" not in payload
    assert "vram_reserved_mb" not in payload


def test_unloaded_health_still_reports_initialized_cuda_usage(monkeypatch) -> None:
    import breeze_infer.api as api_module

    _configure_fake_speech_state(monkeypatch)
    app.state.runtime = None
    monkeypatch.setattr(
        api_module,
        "cuda_snapshot",
        lambda: {
            "available": True,
            "initialized": True,
            "device_index": 1,
            "allocated_mb": 1842.4,
            "reserved_mb": 2015.6,
        },
    )

    response = health()
    payload = json.loads(response.body)

    assert response.status_code == 503
    assert payload["device"] == "cuda:1"
    assert payload["vram_allocated_mb"] == 1842
    assert payload["vram_reserved_mb"] == 2016


def test_speech_accepts_a_request_object() -> None:
    assert list(inspect.signature(speech).parameters) == ["request"]


def test_api_cfg_defaults_to_one() -> None:
    assert DEFAULT_CFG_SCALE == 1.0


@pytest.mark.parametrize("instruction", ["", "   ", ".", "!? —", "123"])
def test_cfg_without_alphabetic_instruction_falls_back_to_plain_cfg_one(
    instruction: str,
) -> None:
    assert _normalise_instruction_for_cfg(instruction, "4") == ("", 1.0)


def test_cfg_one_without_direction_remains_plain() -> None:
    instruction, scale = _normalise_instruction_for_cfg("", "1")

    assert instruction == ""
    assert scale == 1.0


def test_automatic_request_defaults_to_plain_cfg_one() -> None:
    instruction, scale = _normalise_instruction_for_cfg("", "")

    assert instruction == ""
    assert scale == 1.0


@pytest.mark.parametrize("instruction", ["b", "你好", "... calm ..."])
def test_alphabetic_instruction_remains_valid(instruction: str) -> None:
    assert _normalise_instruction_for_cfg(instruction, "2.5") == (instruction, 2.5)


def test_valid_instruction_defaults_to_cfg_four() -> None:
    assert _normalise_instruction_for_cfg("Calm", None) == ("Calm", 4.0)


@pytest.mark.parametrize("text", [".", "...", "!? —"])
def test_punctuation_only_text_is_rejected_before_synthesis(text: str) -> None:
    with pytest.raises(HTTPException, match="letter or digit") as exc_info:
        _validate_speakable_text(text.strip())

    assert exc_info.value.status_code == 422


def test_unicode_speakable_text_is_accepted() -> None:
    assert _validate_speakable_text("你好。") == "你好。"


def test_speech_rejects_punctuation_only_text_before_generation(monkeypatch) -> None:
    _configure_fake_speech_state(monkeypatch)

    with pytest.raises(HTTPException, match="letter or digit") as exc_info:
        asyncio.run(
            speech(
                _JsonRequest(
                    {"input": ".", "instructions": "Warm and conversational."}
                )
            )
        )

    assert exc_info.value.status_code == 422


def test_speech_rejects_reference_text_without_reference_audio(monkeypatch) -> None:
    _configure_fake_speech_state(monkeypatch)

    with pytest.raises(HTTPException, match="ref_audio is required") as exc_info:
        asyncio.run(
            speech(_JsonRequest({"input": "hello", "reference_text": "reference"}))
        )

    assert exc_info.value.status_code == 422


def test_speech_rejects_reference_audio_without_reference_text(monkeypatch) -> None:
    _configure_fake_speech_state(monkeypatch)

    with pytest.raises(HTTPException, match="ref_text is required") as exc_info:
        asyncio.run(speech(_FormRequest({"input": "hello", "ref_audio": _Upload()})))

    assert exc_info.value.status_code == 422


@pytest.mark.parametrize("value", ["bad", object()])
def test_invalid_cfg_values_return_422(value: object) -> None:
    with pytest.raises(HTTPException) as exc_info:
        _normalise_instruction_for_cfg("", value)

    assert exc_info.value.status_code == 422


def test_automatic_cfg_none_remains_supported() -> None:
    assert _normalise_instruction_for_cfg("", None) == ("", 1.0)


def test_seed_and_stream_parsing_report_client_errors() -> None:
    assert _parse_seed("17") == 17
    assert _parse_stream("TRUE") is True
    assert _parse_stream(None) is False

    with pytest.raises(HTTPException, match="seed") as seed_error:
        _parse_seed("seventeen")
    with pytest.raises(HTTPException, match="stream") as stream_error:
        _parse_stream("sometimes")
    assert seed_error.value.status_code == 422
    assert stream_error.value.status_code == 422


def test_prompt_token_count_uses_longest_cfg_branch() -> None:
    inputs = {
        "input_ids": torch.zeros((1, 10)),
        "cfg_negative_prompt_ids": torch.zeros((1, 14)),
    }

    assert _prompt_token_count(inputs) == 14


def test_expected_torch_compile_warnings_are_quieted() -> None:
    _quiet_expected_torch_compile_warnings()

    assert (
        logging.getLogger("torch.fx.experimental.symbolic_shapes").level
        == logging.ERROR
    )
    assert logging.getLogger("torch._inductor.utils").level == logging.ERROR


class _MissingProfileStore:
    def list(self) -> list:
        return []

    def resolve(self, _identifier: str) -> str:
        from breeze_infer.profiles import ProfileNotFoundError

        raise ProfileNotFoundError


def test_unknown_clone_voice_does_not_silently_use_voice_design() -> None:
    with pytest.raises(HTTPException) as exc_info:
        _profile_request(
            _MissingProfileStore(),
            "clone:missing",
            ref_text=None,
            instruction="",
        )

    assert exc_info.value.status_code == 404


def test_default_voice_can_fall_back_to_voice_design() -> None:
    request, template = _profile_request(
        _MissingProfileStore(), "default", ref_text=None, instruction=""
    )

    assert request == {"speaker": "S0"}
    assert template == "tts_plain"


def test_blank_ref_text_uses_stored_profile_transcript(tmp_path) -> None:
    store = ProfileStore(tmp_path)
    store.save("alice", b"reference", "stored transcript")

    request, template = _profile_request(store, "alice", ref_text="   ", instruction="")

    assert request["ref_text"] == "stored transcript"
    assert template == "ref_clone_tata"


def test_voice_item_uses_stable_profile_id_not_editable_name() -> None:
    item = _voice_item(
        {"profile_id": "profile-123", "name": "Renamed Voice", "ref_text": "hi"}
    )

    assert item["id"] == "profile-123"
    assert item["voice_id"] == "profile-123"
    assert item["name"] == "Renamed Voice"


def test_voices_returns_openai_and_llama_swap_compatible_lists(monkeypatch) -> None:
    monkeypatch.setattr(app.state, "profiles", _MissingProfileStore(), raising=False)

    response = voices()

    assert response["object"] == "list"
    assert response["data"] == response["voices"]
    assert response["data"][0]["id"] == "voice-design"


def test_cli_and_api_support_1500_generated_tokens() -> None:
    assert CLI_MAX_NEW_TOKENS == API_MAX_NEW_TOKENS == 1500
    assert CLI_MAX_SEQ_LEN == 2048
    assert API_MAX_SEQ_LEN == 2048


def test_pcm16_clips_and_encodes_little_endian() -> None:
    encoded = _pcm16(np.array([-2.0, 0.0, 2.0], dtype=np.float32))

    assert np.frombuffer(encoded, dtype="<i2").tolist() == [-32767, 0, 32767]


@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
                    reason="ffmpeg and ffprobe are required")
@pytest.mark.parametrize(
    ("audio_format", "media_type", "codec", "output_rate"),
    [
        ("mp3", "audio/mpeg", "mp3", 24_000),
        ("opus", "audio/ogg", "opus", 48_000),
        ("aac", "audio/aac", "aac", 24_000),
    ],
)
def test_nonstreaming_speech_returns_decodable_compressed_audio(
    monkeypatch, audio_format, media_type, codec, output_rate
) -> None:
    import breeze_infer.api as api_module

    _configure_fake_speech_state(monkeypatch)
    monkeypatch.setattr(api_module, "_pcm16", lambda _audio: bytes(2400 * 2))

    response = asyncio.run(
        speech(_JsonRequest({"input": "hello", "response_format": audio_format}))
    )
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_name,sample_rate,channels",
         "-of", "json", "-i", "pipe:0"],
        input=response.body, capture_output=True, check=True,
    )
    stream = json.loads(probe.stdout)["streams"][0]
    decoded = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", "pipe:0", "-f", "s16le", "pipe:1"],
        input=response.body, capture_output=True, check=True,
    )

    assert response.media_type == media_type
    assert response.headers["x-sample-rate"] == str(output_rate)
    assert response.headers["x-audio-sample-rate"] == str(output_rate)
    assert stream == {"codec_name": codec, "sample_rate": str(output_rate), "channels": 1}
    assert decoded.stdout


@pytest.mark.parametrize("audio_format", ["wav", "pcm"])
def test_nonstreaming_speech_keeps_existing_formats(monkeypatch, audio_format) -> None:
    _configure_fake_speech_state(monkeypatch)
    response = asyncio.run(
        speech(_JsonRequest({"input": "hello", "response_format": audio_format}))
    )

    assert response.media_type == f"audio/{audio_format}"
    assert response.headers["x-sample-rate"] == "24000"
    if audio_format == "wav":
        assert response.body.startswith(b"RIFF")
    else:
        assert response.body == _pcm16(np.array([0.25, -0.25], dtype=np.float32))


def test_multipart_speech_accepts_compressed_format(monkeypatch) -> None:
    _configure_fake_speech_state(monkeypatch)
    response = asyncio.run(
        speech(_FormRequest({"input": "hello", "response_format": "mp3"}))
    )

    assert response.media_type == "audio/mpeg"
    assert response.body


def test_invalid_speech_format_returns_422(monkeypatch) -> None:
    _configure_fake_speech_state(monkeypatch)
    with pytest.raises(HTTPException) as error:
        asyncio.run(speech(_JsonRequest({"input": "hello", "response_format": "flac"})))
    assert error.value.status_code == 422


@pytest.mark.parametrize("audio_format", ["mp3", "opus", "aac"])
@pytest.mark.parametrize("stream_fields", [{"stream": True}, {"stream_format": "sse"}])
def test_streaming_rejects_compressed_formats(monkeypatch, audio_format, stream_fields) -> None:
    _configure_fake_speech_state(monkeypatch)
    with pytest.raises(HTTPException) as error:
        asyncio.run(speech(_JsonRequest({"input": "hello", "response_format": audio_format,
                                         **stream_fields})))
    assert error.value.status_code == 422


def test_speech_encoder_failure_is_not_recorded_as_success(monkeypatch) -> None:
    import breeze_infer.api as api_module

    _configure_fake_speech_state(monkeypatch)
    monkeypatch.setattr(
        api_module.subprocess, "run",
        lambda *_args, **_kwargs: SimpleNamespace(returncode=1, stdout=b"", stderr=b"encoder failed"),
    )
    with pytest.raises(HTTPException, match="mp3 encoding failed") as error:
        asyncio.run(speech(_JsonRequest({"input": "hello", "response_format": "mp3"})))

    assert error.value.status_code == 500
    assert app.state.metrics["requests_success"] == 0
    assert app.state.metrics["requests_error"] == 1
    assert not api_module._request_lock.locked()


def test_model_load_and_unload_endpoints_manage_runtime(monkeypatch) -> None:
    import breeze_infer.api as api_module

    _configure_fake_speech_state(monkeypatch)
    reexecs = []
    monkeypatch.setattr(
        api_module, "_reexec_unloaded_process", lambda: reexecs.append(True)
    )
    response = unload_model()
    assert json.loads(response.body) == {
        "status": "unloaded",
        "model_loaded": False,
        "was_loaded": True,
    }
    assert response.background is not None
    asyncio.run(response.background())
    assert reexecs == [True]
    assert app.state.runtime is None

    def fake_load(target_app, _settings):
        target_app.state.runtime = SimpleNamespace(fast_enabled=False)

    monkeypatch.setattr(api_module, "_load_app", fake_load)
    assert load_model() == {
        "status": "loaded",
        "model_loaded": True,
        "already_loaded": False,
    }
    assert load_model()["already_loaded"] is True


def test_repeated_unload_does_not_restart_idle_process(monkeypatch) -> None:
    import breeze_infer.api as api_module

    _configure_fake_speech_state(monkeypatch)
    monkeypatch.setattr(api_module, "_release_cuda_memory", lambda: None)
    first = unload_model()
    second = unload_model()

    assert first.background is not None
    assert json.loads(second.body) == {
        "status": "unloaded",
        "model_loaded": False,
        "was_loaded": False,
    }
    assert second.background is None


def test_unload_reexec_preserves_cli_and_requests_unloaded_start(monkeypatch) -> None:
    import breeze_infer.api as api_module

    called = {}
    monkeypatch.setattr(api_module.sys, "argv", ["api.py", "model", "--port", "9000"])
    monkeypatch.setattr(api_module.sys, "executable", "/venv/bin/python")
    monkeypatch.setattr(
        api_module.os,
        "execve",
        lambda executable, argv, environment: called.update(
            executable=executable, argv=argv, environment=environment
        ),
    )

    api_module._reexec_unloaded_process()

    assert called["executable"] == "/venv/bin/python"
    assert called["argv"] == [
        "/venv/bin/python",
        "-m",
        "breeze_infer.api",
        "model",
        "--port",
        "9000",
    ]
    assert called["environment"][api_module._START_UNLOADED_ENV] == "1"


def test_failed_runtime_warmup_releases_partial_model_before_reraise(monkeypatch) -> None:
    import breeze_infer.api as api_module

    model_ref = None

    class _Model:
        pass

    class _Runtime:
        fast_enabled = True
        codec_chunk_frames = 1

        def __init__(self, model, *_args, **_kwargs) -> None:
            self.model = model

        def warmup_from_profile(self, _profile) -> None:
            raise RuntimeError("warmup OOM")

    def fake_load_runtime(*_args, **_kwargs):
        nonlocal model_ref
        model = _Model()
        model_ref = weakref.ref(model)
        return object(), model, object()

    def assert_partial_model_is_released() -> None:
        gc.collect()
        assert model_ref is not None
        assert model_ref() is None

    settings = SimpleNamespace(
        model=None,
        weights=None,
        hybrid_scale_mode="bf16_compat",
        fast_all=None,
        fast_text_encoder=False,
        fast_backbone_prefill=False,
        fast_backbone_decode=False,
        fast_depth_decoder=False,
        fast_codec=False,
        continuation_ttl_seconds=30.0,
        continuation_mismatch_policy="reject",
    )
    monkeypatch.setattr(api_module, "load_runtime", fake_load_runtime)
    monkeypatch.setattr(api_module, "update_generation_config_for_breeze", lambda _: None)
    monkeypatch.setattr(api_module, "FastBreezeStreamingRuntime", _Runtime)
    monkeypatch.setattr(api_module, "_release_cuda_memory", assert_partial_model_is_released)

    with pytest.raises(RuntimeError, match="warmup OOM"):
        _load_app(app, settings)


def test_unload_drops_continuation_manager_before_cuda_cleanup(monkeypatch) -> None:
    _configure_fake_speech_state(monkeypatch)

    class _Manager:
        def __init__(self, runtime) -> None:
            self.runtime = runtime

        def cleanup_idle(self) -> None:
            pass

    manager = _Manager(app.state.runtime)
    manager_ref = weakref.ref(manager)
    app.state.continuations = manager
    del manager

    def assert_manager_released() -> None:
        assert manager_ref() is None

    monkeypatch.setattr("breeze_infer.api._release_cuda_memory", assert_manager_released)

    assert _unload_app(app) is True


def test_unload_closes_runtime_before_cuda_cleanup(monkeypatch) -> None:
    import breeze_infer.api as api_module

    _configure_fake_speech_state(monkeypatch)
    events = []

    class _Runtime:
        def close(self) -> None:
            events.append("runtime")

    app.state.runtime = _Runtime()
    monkeypatch.setattr(api_module, "_release_cuda_memory", lambda: events.append("cuda"))

    assert _unload_app(app) is True
    assert events == ["runtime", "cuda"]


def test_cuda_release_clears_graph_compiler_and_cublas_caches(monkeypatch) -> None:
    events = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: events.append("sync"))
    monkeypatch.setattr(
        "torch._inductor.cudagraph_trees.reset_cudagraph_trees",
        lambda: events.append("inductor-graphs"),
    )
    monkeypatch.setattr(torch.compiler, "reset", lambda: events.append("compiler"))
    monkeypatch.setattr(
        torch._C,
        "_cuda_clearCublasWorkspaces",
        lambda: events.append("cublas"),
        raising=False,
    )
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: events.append("empty"))

    _release_cuda_memory()

    assert events == [
        "sync",
        "inductor-graphs",
        "compiler",
        "cublas",
        "empty",
    ]


def test_cuda_release_continues_when_inductor_graph_reset_fails(monkeypatch) -> None:
    events = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(
        "torch._inductor.cudagraph_trees.reset_cudagraph_trees",
        lambda: (_ for _ in ()).throw(RuntimeError("tree shutdown failed")),
    )
    monkeypatch.setattr(torch.compiler, "reset", lambda: events.append("compiler"))
    monkeypatch.setattr(
        torch._C,
        "_cuda_clearCublasWorkspaces",
        lambda: events.append("cublas"),
        raising=False,
    )
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: events.append("empty"))

    _release_cuda_memory()

    assert events == ["compiler", "cublas", "empty"]


def test_unloaded_speech_lazily_loads_and_load_errors_are_http_500(monkeypatch) -> None:
    import breeze_infer.api as api_module

    _configure_fake_speech_state(monkeypatch)
    runtime = app.state.runtime
    app.state.runtime = None

    def fake_load(target_app, _settings):
        target_app.state.runtime = runtime

    monkeypatch.setattr(api_module, "_load_app", fake_load)
    response = asyncio.run(speech(_JsonRequest({"input": "hello"})))
    assert response.status_code == 200

    app.state.runtime = None
    monkeypatch.setattr(
        api_module,
        "_load_app",
        lambda *_args: (_ for _ in ()).throw(RuntimeError("GPU unavailable")),
    )
    with pytest.raises(HTTPException, match="Model load failed") as exc_info:
        asyncio.run(speech(_JsonRequest({"input": "hello"})))
    assert exc_info.value.status_code == 500


def test_successful_request_records_bounded_cfg_and_rtf_metrics(monkeypatch) -> None:
    _configure_fake_speech_state(monkeypatch)

    response = asyncio.run(
        speech(_JsonRequest({"input": "hello", "guidance_scale": 1}))
    )

    assert response.status_code == 200
    assert app.state.metrics["cfg_no_cfg_requests"] == 1
    assert app.state.metrics["cfg_guided_requests"] == 0
    assert app.state.metrics["latency_ms"].count == 1
    assert app.state.metrics["rtf"].count == 1
    assert app.state.metrics["last_request"]["cfg_mode"] == "no_cfg"
    assert app.state.metrics["last_request"]["runtime_path"] == "fast"


def test_metrics_preserves_legacy_fields_and_adds_structured_data(monkeypatch) -> None:
    import breeze_infer.api as api_module

    _configure_fake_speech_state(monkeypatch)
    monkeypatch.setattr(
        api_module,
        "cuda_snapshot",
        lambda: {"available": True, "initialized": False},
    )

    payload = metrics()

    assert payload["requests_total"] == 0
    assert payload["latency_ms_mean"] == 0.0
    assert payload["memory_rss_mb"] == payload["process"]["rss_mb"]
    assert payload["cuda"] == {"available": True, "initialized": False}
    assert payload["model"]["loaded"] is True
    assert payload["model"]["fast_stages"]["backbone_decode"] is True
    assert payload["model_lifecycle"]["load_attempts"] == 0
    assert payload["inference"]["rtf"]["count"] == 0


def test_startup_load_failure_keeps_server_idle_for_later_retry(
    monkeypatch, tmp_path
) -> None:
    import breeze_infer.api as api_module

    monkeypatch.setattr(api_module, "_settings", SimpleNamespace(voice_dir=tmp_path))
    monkeypatch.setattr(
        api_module,
        "_load_app",
        lambda *_args: (_ for _ in ()).throw(RuntimeError("CUDA out of memory")),
    )

    async def start_server() -> None:
        async with _lifespan(app):
            assert app.state.runtime is None
            assert app.state.model_load_error == "CUDA out of memory"

    asyncio.run(start_server())


def test_reexec_start_skips_automatic_model_load(monkeypatch, tmp_path) -> None:
    import breeze_infer.api as api_module

    settings = SimpleNamespace(voice_dir=tmp_path, continuation_ttl_seconds=30.0)
    load_calls = []
    monkeypatch.setattr(api_module, "_settings", settings)
    monkeypatch.setenv(api_module._START_UNLOADED_ENV, "1")
    monkeypatch.setattr(
        api_module, "_ensure_model_loaded", lambda *_args: load_calls.append(True)
    )

    async def start_server() -> None:
        async with _lifespan(app):
            assert app.state.runtime is None
            assert api_module._START_UNLOADED_ENV not in api_module.os.environ

    asyncio.run(start_server())
    assert load_calls == []


def test_abandoned_stream_background_releases_inference_lock(monkeypatch) -> None:
    import breeze_infer.api as api_module

    _configure_fake_speech_state(monkeypatch)
    response = asyncio.run(speech(_JsonRequest({"input": "hello", "stream": True})))
    assert api_module._request_lock.locked()

    asyncio.run(response.background())

    assert not api_module._request_lock.locked()


def test_asgi_disconnect_before_stream_body_releases_inference_lock(monkeypatch) -> None:
    import breeze_infer.api as api_module

    _configure_fake_speech_state(monkeypatch)
    response = asyncio.run(speech(_JsonRequest({"input": "hello", "stream": True})))

    async def exercise() -> None:
        async def receive():
            return {"type": "http.disconnect"}

        async def send(_message):
            # Keep response.start pending so the disconnect wins before the
            # body generator can start.
            await asyncio.Event().wait()

        await response(
            {"type": "http", "asgi": {"spec_version": "2.3"}}, receive, send
        )

    asyncio.run(exercise())
    assert not api_module._request_lock.locked()
    assert asyncio.run(speech(_JsonRequest({"input": "again"}))).body


@pytest.mark.parametrize("send_error", [OSError("disconnected"), RuntimeError("send failed")])
def test_asgi_send_error_closes_stream_and_releases_lock(monkeypatch, send_error) -> None:
    import breeze_infer.api as api_module

    _configure_fake_speech_state(monkeypatch)
    iterator_closed = threading.Event()

    class _TrackingRuntime:
        fast_enabled = True
        sample_rate = 24_000

        def iter_audio_chunks(self, _inputs, *, request_id, seed=None, cancel_event=None):
            try:
                yield SimpleNamespace(audio=np.array([0.25], dtype=np.float32))
                yield SimpleNamespace(audio=np.array([0.25], dtype=np.float32))
            finally:
                iterator_closed.set()

    app.state.runtime = _TrackingRuntime()
    response = asyncio.run(speech(_JsonRequest({"input": "hello", "stream": True})))

    async def exercise() -> None:
        async def receive():
            await asyncio.Event().wait()

        async def send(message):
            if message["type"] == "http.response.body":
                raise send_error

        with pytest.raises((ClientDisconnect, RuntimeError)):
            await response(
                {"type": "http", "asgi": {"spec_version": "2.4"}}, receive, send
            )

    asyncio.run(exercise())
    assert iterator_closed.is_set()
    assert not api_module._request_lock.locked()
    assert asyncio.run(speech(_JsonRequest({"input": "again"}))).body


def test_asgi_stream_completion_releases_lock(monkeypatch) -> None:
    import breeze_infer.api as api_module

    _configure_fake_speech_state(monkeypatch)
    response = asyncio.run(speech(_JsonRequest({"input": "hello", "stream": True})))
    sent = []

    async def exercise() -> None:
        async def receive():
            await asyncio.Event().wait()

        async def send(message):
            sent.append(message)

        await response(
            {"type": "http", "asgi": {"spec_version": "2.4"}}, receive, send
        )

    asyncio.run(exercise())
    assert any(message.get("body") for message in sent)
    assert not api_module._request_lock.locked()


def test_asgi_disconnect_waits_for_inflight_model_step(monkeypatch) -> None:
    import breeze_infer.api as api_module

    _configure_fake_speech_state(monkeypatch)
    entered = threading.Event()
    release = threading.Event()

    class _SlowRuntime:
        fast_enabled = True
        sample_rate = 24_000

        def iter_audio_chunks(self, _inputs, *, request_id, seed=None, cancel_event=None):
            yield SimpleNamespace(audio=np.array([0.25], dtype=np.float32))
            entered.set()
            release.wait(2)

    app.state.runtime = _SlowRuntime()
    response = asyncio.run(speech(_JsonRequest({"input": "hello", "stream": True})))

    async def exercise() -> None:
        async def receive():
            await asyncio.to_thread(entered.wait, 2)
            return {"type": "http.disconnect"}

        async def send(_message):
            pass

        task = asyncio.create_task(
            response(
                {"type": "http", "asgi": {"spec_version": "2.3"}}, receive, send
            )
        )
        try:
            assert await asyncio.to_thread(entered.wait, 2)
            await asyncio.sleep(0.05)
            assert not task.done()
            assert api_module._request_lock.locked()
        finally:
            release.set()
        await asyncio.wait_for(task, 2)

    asyncio.run(exercise())
    assert not api_module._request_lock.locked()


def test_cancelled_reference_upload_releases_inference_lock(monkeypatch) -> None:
    import breeze_infer.api as api_module

    _configure_fake_speech_state(monkeypatch)
    entered = asyncio.Event()

    class _SlowUpload:
        filename = "reference.wav"

        async def read(self, _limit):
            entered.set()
            await asyncio.Event().wait()

    async def exercise() -> None:
        task = asyncio.create_task(
            speech(
                _FormRequest(
                    {"input": "hello", "ref_text": "reference", "ref_audio": _SlowUpload()}
                )
            )
        )
        await asyncio.wait_for(entered.wait(), 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(exercise())
    assert not api_module._request_lock.locked()
    assert asyncio.run(speech(_JsonRequest({"input": "again"}))).body


def test_reference_cleanup_error_does_not_strand_inference_lock(
    monkeypatch, tmp_path
) -> None:
    import breeze_infer.api as api_module

    _configure_fake_speech_state(monkeypatch)
    monkeypatch.setattr(
        api_module, "encode_prompt_audio", lambda *_args: torch.zeros((1, 1))
    )
    named_temporary_file = api_module.tempfile.NamedTemporaryFile
    monkeypatch.setattr(
        api_module.tempfile,
        "NamedTemporaryFile",
        lambda *args, **kwargs: named_temporary_file(*args, **kwargs, dir=tmp_path),
    )
    original_unlink = api_module.Path.unlink

    def failing_unlink(path, *args, **kwargs):
        if path.parent == tmp_path:
            raise OSError("temporary file could not be removed")
        return original_unlink(path, *args, **kwargs)

    monkeypatch.setattr(api_module.Path, "unlink", failing_unlink)

    class _Upload:
        filename = "reference.wav"

        async def read(self, _limit):
            return b"reference audio"

    try:
        response = asyncio.run(
            speech(
                _FormRequest(
                    {"input": "hello", "ref_text": "reference", "ref_audio": _Upload()}
                )
            )
        )
        assert response.body
        assert not api_module._request_lock.locked()
    finally:
        for path in tmp_path.iterdir():
            original_unlink(path)


def test_cancelled_stream_defers_generator_close_until_worker_finishes(
    monkeypatch,
) -> None:
    import breeze_infer.api as api_module

    _configure_fake_speech_state(monkeypatch)

    class _CancellableRuntime:
        fast_enabled = True
        sample_rate = 24_000

        def __init__(self) -> None:
            self.cancel_seen = threading.Event()

        def iter_audio_chunks(
            self, _inputs, *, request_id, seed=None, cancel_event=None
        ):
            yield SimpleNamespace(audio=np.array([0.25, -0.25], dtype=np.float32))
            while True:
                time.sleep(0.02)
                if cancel_event is not None and cancel_event.is_set():
                    self.cancel_seen.set()
                    return
                yield SimpleNamespace(
                    audio=np.array([0.25, -0.25], dtype=np.float32)
                )

    runtime = _CancellableRuntime()
    app.state.runtime = runtime
    response = asyncio.run(
        speech(_JsonRequest({"input": "hello", "stream": True}))
    )

    async def cancel_generation() -> None:
        iterator = response.body_iterator
        assert await anext(iterator)
        pending = asyncio.create_task(anext(iterator))
        await asyncio.sleep(0.01)
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
        assert await asyncio.to_thread(runtime.cancel_seen.wait, 2)
        await response.background()

    asyncio.run(cancel_generation())

    assert not api_module._request_lock.locked()


def test_raw_stream_runtime_failure_is_not_reported_as_success(monkeypatch) -> None:
    import breeze_infer.api as api_module

    _configure_fake_speech_state(monkeypatch, runtime_error=True)
    response = asyncio.run(speech(_JsonRequest({"input": "hello", "stream": True})))

    async def consume() -> None:
        async for _chunk in response.body_iterator:
            pass

    try:
        with pytest.raises(RuntimeError, match="failed api-"):
            asyncio.run(consume())
    finally:
        asyncio.run(response.background())

    assert app.state.metrics["requests_total"] == 1
    assert app.state.metrics["requests_success"] == 0
    assert app.state.metrics["requests_error"] == 1
    assert not api_module._request_lock.locked()


def test_openai_sse_sends_pcm_before_requesting_next_chunk(monkeypatch) -> None:
    _configure_fake_speech_state(monkeypatch)
    first_event_sent = threading.Event()

    def chunks(*_args, **_kwargs):
        yield SimpleNamespace(audio=np.array([0.25, -0.25], dtype=np.float32))
        assert first_event_sent.is_set()
        yield SimpleNamespace(audio=np.array([0.25, -0.25], dtype=np.float32))

    monkeypatch.setattr(app.state.runtime, "iter_audio_chunks", chunks)

    async def consume():
        response = await speech(_JsonRequest({
            "model": "gpt-4o-mini-tts", "input": "Hello", "stream_format": "sse",
            "include_timing": True,
        }))
        try:
            first = await anext(response.body_iterator)
            first_event_sent.set()
            return first + b"".join([part async for part in response.body_iterator])
        finally:
            await response.body_iterator.aclose()
            await response.background()

    lines = [line.removeprefix(b"data: ") for line in asyncio.run(consume()).splitlines() if line]
    first, second, done = map(json.loads, lines[:-1])
    assert first == second == {
        "type": "speech.audio.delta",
        "audio": base64.b64encode(_pcm16(np.array([0.25, -0.25], dtype=np.float32))).decode(),
    }
    assert done["type"] == "speech.audio.done"
    assert set(done["usage"]) == {"input_tokens", "output_tokens", "total_tokens"}
    assert 0 <= done["timing"]["first_audio_ms"] <= done["timing"]["total_ms"]
    assert done["timing"]["first_audio_ms"] <= done["timing"]["first_emission_ms"]
    assert lines[-1] == b"[DONE]"


def test_http_speech_contract_and_discovery(monkeypatch) -> None:
    _configure_fake_speech_state(monkeypatch)
    client = TestClient(app)
    request = {"input": "Hello", "model": "gpt-4o-mini-tts"}
    response = client.post("/v1/audio/speech", json={**request, "typo": True, "stream_format": "sse"})
    assert response.status_code == 200
    assert json.loads(response.headers["X-Breeze-Unknown-Fields"]) == ["typo"]
    assert response.headers["X-Sample-Format"] == "s16le"
    assert "speech.audio.done" in response.text
    assert '"timing"' not in response.text
    for path in ("/v1/audio/speech", "/v1/audio/speech/clone"):
        assert client.post(path, json={**request, "stream_format": "sse", "response_format": "pcm"}).is_success
        assert client.post(path, json={**request, "stream_format": "sse", "response_format": "wav"}).status_code == 422
    assert client.post("/v1/audio/speech", json={**request, "text": "Different"}).status_code == 422

    plain = client.get("/v1/models").json()["data"][0]
    assert "parameters" not in plain
    detailed = client.get("/v1/models?include_params=true").json()["data"][0]
    assert detailed["model_aliases"] == ["gpt-4o-mini-tts"]
    assert detailed["parameters"]["response_format"]["sse_default"] == "pcm"
    assert detailed["parameters"]["instructions"]["aliases"] == ["instruction", "instruct"]
    assert detailed["parameters"]["guidance_scale"]["instruction_default"] == 4.0
    assert detailed["parameters"]["response_format"]["stream_default"] == "pcm"


def test_model_discovery_separates_loaded_identities_and_runtime_config(monkeypatch) -> None:
    import breeze_infer.api as api_module

    _configure_fake_speech_state(monkeypatch)
    app.state.cfg.hybrid_scale_mode = "bf16_compat"
    app.state.runtime.config = SimpleNamespace(
        max_new_tokens=1500, max_seq_len=2048, stage_fast=lambda stage: stage == "codec"
    )
    app.state.runtime.codec_chunk_frames = 1
    app.state.runtime.request_sampling = lambda _override: (
        {"temperature": 0.9, "top_k": 50, "top_p": 1.0},
        {"temperature": 0.9, "top_k": 50, "top_p": 1.0}, 1.1,
    )
    app.state.model_identity = {
        "checkpoint_digest": "sha256:weights",
        "model_config_digest": "sha256:config",
        "codec_digest": "sha256:codec",
    }
    model = api_module.models(include_params=True)["data"][0]
    assert model["checkpoint_digest"] == "sha256:weights"
    assert model["model_config_digest"] == "sha256:config"
    assert model["codec_digest"] == "sha256:codec"
    assert model["runtime_config"]["hybrid_scale_mode"] == "bf16_compat"
    assert model["runtime_config"]["fast_stages"]["codec"] is True
    assert model["effective_settings"]["sampling"]["repetition_penalty"] == 1.1


def test_strict_fields_and_nested_generation_options(monkeypatch) -> None:
    _configure_fake_speech_state(monkeypatch)
    observed = []

    def synthesize(_inputs, *, sampling, **_kwargs):
        observed.append(sampling.temperature)
        yield SimpleNamespace(audio=np.array([0.25], dtype=np.float32), codec_frames=1)

    monkeypatch.setattr(app.state.runtime, "iter_audio_chunks", synthesize)
    client = TestClient(app)
    base = {"input": "Hello", "response_format": "pcm"}
    response = client.post("/v1/audio/speech", json={
        **base, "options": {"temperature": 0.7, "extra": 1},
        "temperature": 0.8, "extra_top": 1,
    })
    assert response.status_code == 200
    assert observed == [0.8]
    assert json.loads(response.headers["X-Breeze-Unknown-Fields"]) == [
        "extra_top", "options.extra",
    ]
    strict = client.post("/v1/audio/speech", json={
        **base, "options": {"temperature": 0.7, "extra": 1},
        "strict_fields": True,
    })
    assert strict.status_code == 422
    assert "options.extra" in strict.text
    assert client.post("/v1/audio/speech", json={
        **base, "options": {"max_frames": 2, "temperature": 0.6},
    }).status_code == 200
    assert observed[-1] == 0.6


def test_nested_voice_instructions_and_reference_text_follow_precedence() -> None:
    fields, warnings = normalize_speech_fields({
        "input": "Welcome", "strict_fields": True,
        "options": {"instruct": "Calm voice", "ref_text": "Example"},
    })
    assert fields["instructions"] == "Calm voice"
    assert fields["reference_text"] == "Example"
    assert warnings == {}
    fields, _ = normalize_speech_fields({
        "input": "Welcome", "instructions": "Top-level",
        "options": {"instruct": "Nested"},
    })
    assert fields["instructions"] == "Top-level"


def test_completion_headers_are_exposed_to_browser_clients(monkeypatch) -> None:
    _configure_fake_speech_state(monkeypatch)
    response = TestClient(app).post(
        "/v1/audio/speech", json={"input": "Hello", "max_tokens": 1},
        headers={"Origin": "http://localhost:7860"},
    )
    exposed = response.headers["Access-Control-Expose-Headers"]
    assert "X-Breeze-Finish-Reason" in exposed
    assert "X-Breeze-Generated-Frames" in exposed


@pytest.mark.parametrize("reason", ["length", "context_limit"])
def test_runtime_termination_reason_reaches_completed_and_sse(monkeypatch, reason) -> None:
    _configure_fake_speech_state(monkeypatch)

    def synthesize(_inputs, **_kwargs):
        app.state.runtime.last_finish_reason = reason
        yield SimpleNamespace(audio=np.array([0.25], dtype=np.float32), codec_frames=1)

    monkeypatch.setattr(app.state.runtime, "iter_audio_chunks", synthesize)
    client = TestClient(app)
    payload = {"input": "Hello", "max_tokens": 10}
    completed = client.post("/v1/audio/speech", json={**payload, "response_format": "b64_json"})
    assert completed.json()["finish_reason"] == reason
    sse = client.post("/v1/audio/speech", json={**payload, "stream_format": "sse"})
    assert f'"finish_reason":"{reason}"' in sse.text


def test_raw_stream_defaults_to_pcm_and_rejects_wav(monkeypatch) -> None:
    _configure_fake_speech_state(monkeypatch)
    client = TestClient(app)
    response = client.post("/v1/audio/speech", json={"input": "Hello", "stream": True})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("audio/pcm")
    rejected = client.post("/v1/audio/speech", json={
        "input": "Hello", "stream": True, "response_format": "wav",
    })
    assert rejected.status_code == 422


def test_frame_limit_completion_in_sse_and_completed_audio(monkeypatch) -> None:
    _configure_fake_speech_state(monkeypatch)

    def synthesize(_inputs, **_kwargs):
        yield SimpleNamespace(audio=np.array([0.25], dtype=np.float32), codec_frames=1)

    monkeypatch.setattr(app.state.runtime, "iter_audio_chunks", synthesize)
    client = TestClient(app)
    payload = {"input": "Hello", "max_tokens": 1}
    sse = client.post("/v1/audio/speech", json={**payload, "stream_format": "sse"})
    done = next(
        json.loads(line[6:]) for line in sse.text.splitlines()
        if line.startswith("data: {") and "speech.audio.done" in line
    )
    assert done["finish_reason"] == "length"
    assert done["generated_frames"] == 1
    completed = client.post("/v1/audio/speech", json={
        **payload, "response_format": "b64_json",
    })
    assert completed.json()["finish_reason"] == "length"
    assert completed.json()["generated_frames"] == 1
    assert completed.headers["X-Breeze-Finish-Reason"] == "length"
    assert completed.headers["X-Breeze-Generated-Frames"] == "1"


def test_generation_options_use_effective_runtime_defaults() -> None:
    import breeze_infer.api as api_module

    class Runtime:
        def request_sampling(self, override):
            return (
                {"temperature": override.temperature or 0.6, "top_k": 7, "top_p": 0.8},
                {"temperature": 0.7, "top_k": 9, "top_p": 0.9},
                1.2,
            )

    omitted, omitted_identity = api_module._generation_options({}, Runtime())
    explicit, explicit_identity = api_module._generation_options(
        {"temperature": 0.9}, Runtime()
    )
    _, same_identity = api_module._generation_options(
        {"temperature": 0.6}, Runtime()
    )
    assert omitted["sampling"].temperature == 0.6
    assert explicit["sampling"].temperature == 0.9
    assert same_identity == omitted_identity
    assert explicit_identity != omitted_identity


def test_inline_reference_standalone_and_base64_output(monkeypatch) -> None:
    import breeze_infer.api as api_module

    _configure_fake_speech_state(monkeypatch)
    monkeypatch.setattr(api_module, "encode_prompt_audio", lambda _tokenizer, path: path.read_bytes())
    client = TestClient(app)
    voice_ref = {"type": "base64", "data": base64.b64encode(b"reference").decode()}
    payload = {"input": "Hello", "reference_text": "Reference", "voice_ref": voice_ref,
               "response_format": "b64_json"}
    response = client.post("/v1/audio/speech", json=payload)
    assert response.status_code == 200
    assert response.json()["format"] == "wav"
    assert base64.b64decode(response.json()["audio"]).startswith(b"RIFF")
    assert "total;dur=" in response.headers["Server-Timing"]
    assert client.post("/v1/audio/speech", json={**payload, "continuation_id": "test"}).status_code == 422
    too_large = {"type": "base64", "data": base64.b64encode(b"x" * 1025).decode()}
    assert client.post("/v1/audio/speech", json={**payload, "voice_ref": too_large}).status_code == 413
    assert client.post("/v1/audio/speech", json={**payload, "voice_ref": {"type": "base64", "data": "!"}}).status_code == 422


def test_configured_voice_mapping_and_profile_collision(monkeypatch, tmp_path) -> None:
    _configure_fake_speech_state(monkeypatch)
    store = ProfileStore(tmp_path)
    store.save("sky", b"reference", "Original transcript")
    store.save_codes("sky", torch.zeros((2, 8), dtype=torch.int16))
    app.state.profiles = store
    app.state.cfg.voice_aliases = (("alloy", "clone:sky"),)
    client = TestClient(app)
    assert client.post("/v1/audio/speech", json={"input": "Hello", "voice": "alloy"}).is_success
    store.save("alloy", b"reference", "Native transcript")
    assert client.post("/v1/audio/speech", json={"input": "Hello", "voice": "alloy"}).status_code == 422
    assert client.post("/v1/audio/speech", json={"input": "Hello", "voice": "clone:sky"}).is_success


def test_sse_error_does_not_report_completion(monkeypatch) -> None:
    _configure_fake_speech_state(monkeypatch, runtime_error=True)
    response = TestClient(app).post("/v1/audio/speech", json={"input": "Hello", "stream_format": "sse"})
    assert json.loads(response.text.removeprefix("data: "))["type"] == "error"
    assert "speech.audio.done" not in response.text
    assert "[DONE]" not in response.text


@pytest.mark.parametrize("stream", [False, True])
def test_generation_limit_is_shared_across_standalone_segments(monkeypatch, stream) -> None:
    import breeze_infer.api as api_module

    _configure_fake_speech_state(monkeypatch)
    monkeypatch.setattr(api_module, "estimate_speech_frames", lambda _tokenizer, text: 1500 if text == "Long prompt" else 1)
    monkeypatch.setattr(api_module, "split_text_to_fit", lambda *_args: ["One", "Two", "Three"])
    limits = []

    def synthesize(_inputs, *, max_frames, sampling, **_kwargs):
        limits.append(max_frames)
        assert sampling.temperature == 0.65
        for _ in range(min(max_frames, 2)):
            yield SimpleNamespace(audio=np.array([0.25], dtype=np.float32), codec_frames=1)

    monkeypatch.setattr(app.state.runtime, "iter_audio_chunks", synthesize)
    response = TestClient(app).post("/v1/audio/speech", json={
        "input": "Long prompt", "max_tokens": 3, "temperature": 0.65,
        "response_format": "pcm", "stream": stream,
    })
    assert response.status_code == 200
    assert limits == [3, 1]
    assert len(response.content) == 6


@pytest.mark.parametrize(("policy", "lengths"), [("fixed", [1, 4, 3]), ("grow", [1, 2, 4, 1])])
def test_coalesced_sse_keeps_audio_bytes_and_flushes_tail(monkeypatch, policy, lengths) -> None:
    _configure_fake_speech_state(monkeypatch)

    def synthesize(*_args, **_kwargs):
        for index in range(8):
            yield SimpleNamespace(audio=np.array([index / 10], dtype=np.float32), codec_frames=1)

    monkeypatch.setattr(app.state.runtime, "iter_audio_chunks", synthesize)
    client = TestClient(app)
    request = {"input": "Hello", "stream_format": "sse"}
    baseline = client.post("/v1/audio/speech", json=request)

    def pcm_events(response):
        decoded = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: {")]
        return [base64.b64decode(event["audio"]) for event in decoded if event["type"] == "speech.audio.delta"]

    response = client.post("/v1/audio/speech", json={
        **request, "stream_frames_per_event": 4, "stream_chunk_policy": policy,
    })
    parts = pcm_events(response)
    assert [len(part) // 2 for part in parts] == lengths
    assert b"".join(parts) == b"".join(pcm_events(baseline))


def test_initial_buffer_only_delays_first_audio_event(monkeypatch) -> None:
    _configure_fake_speech_state(monkeypatch)

    def synthesize(*_args, **_kwargs):
        for index in range(5):
            yield SimpleNamespace(audio=np.array([index / 10], dtype=np.float32), codec_frames=1)

    monkeypatch.setattr(app.state.runtime, "iter_audio_chunks", synthesize)
    client = TestClient(app)
    response = client.post("/v1/audio/speech", json={
        "input": "Hello", "stream_format": "sse", "stream_initial_buffer_frames": 3,
        "include_timing": True,
    })
    events = [json.loads(line[6:]) for line in response.text.splitlines()
              if line.startswith("data: {")]
    audio = [base64.b64decode(event["audio"]) for event in events
             if event["type"] == "speech.audio.delta"]
    assert [len(part) // 2 for part in audio] == [3, 1, 1]
    assert app.state.metrics["last_request"]["generated_frames"] == 5
    assert app.state.metrics["last_request"]["codec_chunks"] == 5
    assert app.state.metrics["last_request"]["emitted_audio_events"] == 3
    done = events[-1]
    assert done["timing"]["first_audio_ms"] <= done["timing"]["first_emission_ms"]
