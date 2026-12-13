"""OpenAI/OmniVoice-shaped HTTP API for Breeze TTS 2."""

from __future__ import annotations

import argparse
import asyncio
import base64
import gc
import json
import logging
import os
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, replace
from pathlib import Path
from urllib.request import urlopen

import anyio
import numpy as np
import psutil
import soundfile
import uvicorn
from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.background import BackgroundTask
from starlette.types import Receive, Scope, Send

from breeze_infer.audio import encode_prompt_audio
from breeze_infer.checkpoint_identity import (
    checkpoint_digest,
    codec_digest,
    model_config_digest,
)
from breeze_infer.continuation import (
    ContinuationBusyError,
    ContinuationFingerprint,
    ContinuationManager,
    ContinuationMismatchError,
    reference_code_identity,
)
from breeze_infer.observability import (
    cuda_snapshot,
    new_service_metrics,
    observe,
    process_snapshot,
    stats_snapshot,
)
from breeze_infer.profiles import ProfileExistsError, ProfileNotFoundError, ProfileStore
from breeze_infer.runtime import (
    HYBRID_SCALE_MODES,
    load_runtime,
    resolve_device,
    set_all_seeds,
    update_generation_config_for_breeze,
)
from breeze_infer.speech_contract import (
    ALIASES,
    AUDIO_FORMATS,
    MAX_GENERATION_FRAMES,
    MODEL_ALIASES,
    MODEL_ID,
    PARAMETERS,
    SAMPLING_PARAMETERS,
    PcmChunks,
    decode_voice_ref,
    normalize_speech_fields,
    read_speech_request,
    sse_delta,
    sse_done,
    sse_event,
    timing,
)
from breeze_infer.templates import get_template, prepare_inputs
from breeze_infer.text_chunks import estimate_speech_frames, split_text_to_fit
from breeze_infer.webui import router as webui_router
from models.continuation_streaming import (
    ContinuationContextError,
    ContinuationStreamingRuntime,
)
from models.fast_streaming import (
    FastBreezeStreamingRuntime,
    FastStreamingConfig,
    SamplingOverrides,
)
from models.warmup_profile import load_warmup_profile

REPO_ROOT = Path(__file__).resolve().parents[1]
FAST_CONFIG = REPO_ROOT / "configs" / "fast.json"
DEFAULT_CFG_SCALE = 1.0
MAX_NEW_TOKENS = MAX_GENERATION_FRAMES
MAX_SEQ_LEN = 2048
REPETITION_PENALTY = 1.1
CONTEXT_SAFETY_FRAMES = 64
logger = logging.getLogger(__name__)
_START_UNLOADED_ENV = "BREEZE_START_UNLOADED_ONCE"


@dataclass(frozen=True)
class ApiSettings:
    model: Path
    weights: Path | None = None
    hybrid_scale_mode: str = "bf16_compat"
    voice_dir: Path = Path.home() / ".local/share/breeze-tts/voices"
    max_ref_audio_bytes: int = 25 * 1024 * 1024
    cors_origins: tuple[str, ...] = ("http://localhost:7860", "http://127.0.0.1:7860")
    fast_all: bool | None = None
    fast_text_encoder: bool = False
    fast_backbone_prefill: bool = False
    fast_backbone_decode: bool = False
    fast_depth_decoder: bool = False
    fast_codec: bool = False
    voice_aliases: tuple[tuple[str, str], ...] = ()
    continuation_ttl_seconds: float = 30.0
    continuation_mismatch_policy: str = "reject"
    continuation_segment_gap_ms: float = 120.0


_settings: ApiSettings | None = None
_request_lock = threading.Lock()


class _InferenceStreamingResponse(StreamingResponse):
    """Finish inference even when ASGI stops before the body is exhausted."""

    def __init__(
        self,
        body: AsyncIterator[bytes],
        finalize: Callable[[], Awaitable[None]],
        **kwargs,
    ) -> None:
        super().__init__(body, **kwargs)
        self._finalize = finalize

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            # Starlette skips background tasks on send errors. A disconnect can
            # also happen before the body generator starts, so its own finally
            # block is not enough to release the request.
            with anyio.CancelScope(shield=True):
                try:
                    await self.body_iterator.aclose()
                finally:
                    await self._finalize()


def _quiet_expected_torch_compile_warnings() -> None:
    """Hide expected dynamic-shape/compiler chatter from the eager CFG=1 path."""
    # These warnings are emitted while torch.compile specializes the codec and
    # first eager backbone request.  They do not indicate a synthesis error;
    # keep the rest of torch and API logging at their normal levels.
    logging.getLogger("torch.fx.experimental.symbolic_shapes").setLevel(logging.ERROR)
    logging.getLogger("torch._inductor.utils").setLevel(logging.ERROR)
    try:
        import torch

        torch._logging.set_logs(dynamic=logging.ERROR, inductor=logging.ERROR)
    except (AttributeError, ImportError):
        # Older torch releases do not expose torch._logging.  The logger-level
        # filters above still cover the known messages.
        pass


def _pcm16(audio: np.ndarray) -> bytes:
    values = np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0)
    return (values * 32767.0).astype("<i2", copy=False).tobytes()


def _silence_pcm(duration_ms: float, sample_rate: int) -> bytes:
    """Return exact mono signed-16 PCM silence at the codec output rate."""
    sample_count = max(0, round(sample_rate * duration_ms / 1000.0))
    return np.zeros(sample_count, dtype="<i2").tobytes()


def _wav(pcm: bytes, sample_rate: int) -> bytes:
    import struct

    return (
        b"RIFF"
        + struct.pack("<I", 36 + len(pcm))
        + b"WAVEfmt "
        + struct.pack("<IHHIIHH", 16, 1, 1, sample_rate, sample_rate * 2, 2, 16)
        + b"data"
        + struct.pack("<I", len(pcm))
        + pcm
    )


def _speech_delivery(form: dict) -> tuple[str, bool, str, bool]:
    stream_format = (form.get("stream_format") or "audio").lower()
    if stream_format not in PARAMETERS["stream_format"]["enum"]:
        raise HTTPException(422, "stream_format must be audio or sse")
    stream = _parse_stream(form.get("stream", False)) or stream_format == "sse"
    audio_format = (form.get("response_format") or ("pcm" if stream else "wav")).lower()
    if audio_format not in AUDIO_FORMATS:
        raise HTTPException(422, f"Unsupported response_format: {audio_format}")
    if stream_format == "sse" and audio_format != "pcm":
        raise HTTPException(422, "SSE requires response_format=pcm")
    if stream and audio_format != "pcm":
        raise HTTPException(422, "Streaming requires response_format=pcm")
    if not stream and any(name in form for name in (
        "stream_frames_per_event", "stream_chunk_policy", "stream_initial_buffer_frames"
    )):
        raise HTTPException(422, "Chunk options require streaming")
    if "stream_chunk_policy" in form and "stream_frames_per_event" not in form:
        raise HTTPException(422, "stream_chunk_policy requires stream_frames_per_event")
    try:
        include_timing = _parse_stream(form.get("include_timing", False))
    except HTTPException as exc:
        raise HTTPException(422, "include_timing must be a boolean") from exc
    return stream_format, stream, audio_format, include_timing


def _generation_options(form: dict, runtime=None) -> tuple[dict, tuple]:
    requested = {key: form[key] for key in SAMPLING_PARAMETERS if key in form}
    if runtime is not None and hasattr(runtime, "request_sampling"):
        backbone, depth, penalty = runtime.request_sampling(
            SamplingOverrides(**requested)
        )
        effective = {
            **{key: backbone[key] for key in ("temperature", "top_k", "top_p")},
            **{f"depth_{key}": depth[key] for key in ("temperature", "top_k", "top_p")},
            "repetition_penalty": penalty,
        }
    else:
        effective = {
            key: requested.get(key, spec["default"])
            for key, spec in SAMPLING_PARAMETERS.items()
        }
    has_runtime_sampling = runtime is not None and hasattr(runtime, "request_sampling")
    options = (
        {"sampling": SamplingOverrides(**effective)}
        if requested or has_runtime_sampling else {}
    )
    if "max_tokens" in form:
        options["max_frames"] = form["max_tokens"]
    return options, tuple(sorted(effective.items()))


def _response_timing_headers(started: float, first_audio_at: float | None) -> dict[str, str]:
    return {"Server-Timing": ", ".join(
        f"{key.removesuffix('_ms')};dur={value}"
        for key, value in timing(started, first_audio_at).items() if value is not None
    )}


def _completion_metadata(
    generated_frames: int, max_frames: int | None,
    finish_reason: str | None = None,
) -> dict[str, str | int]:
    reason = finish_reason or (
        "length" if max_frames is not None and generated_frames >= max_frames else "eos"
    )
    return {"finish_reason": reason, "generated_frames": generated_frames}


def _merge_finish_reason(previous: str | None, current: str | None) -> str | None:
    priority = {None: 0, "eos": 1, "length": 2, "context_limit": 3}
    return current if priority.get(current, 0) > priority.get(previous, 0) else previous


def _completion_headers(completion: dict[str, str | int]) -> dict[str, str]:
    return {
        "X-Breeze-Finish-Reason": str(completion["finish_reason"]),
        "X-Breeze-Generated-Frames": str(completion["generated_frames"]),
    }


def _encode_audio_response(
    pcm: bytes, sample_rate: int, audio_format: str,
    completion: dict[str, str | int] | None = None,
) -> tuple[bytes, str, int]:
    if audio_format == "wav":
        return _wav(pcm, sample_rate), "audio/wav", sample_rate
    if audio_format == "pcm":
        return pcm, "audio/pcm", sample_rate
    if audio_format == "b64_json":
        output = {"audio": base64.b64encode(_wav(pcm, sample_rate)).decode(), "format": "wav"}
        if completion:
            output.update(completion)
        return json.dumps(output).encode(), "application/json", sample_rate

    codec, container, media_type = {
        "mp3": ("libmp3lame", "mp3", "audio/mpeg"),
        "opus": ("libopus", "ogg", "audio/ogg"),
        "aac": ("aac", "adts", "audio/aac"),
    }[audio_format]
    output_rate = 48_000 if audio_format == "opus" else sample_rate
    command = [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
        "-f", "s16le", "-ar", str(sample_rate), "-ac", "1", "-i", "pipe:0",
        "-c:a", codec, "-ar", str(output_rate), "-f", container, "pipe:1",
    ]
    result = subprocess.run(command, input=pcm, capture_output=True, check=False)
    if result.returncode != 0 or not result.stdout:
        detail = result.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"{audio_format} encoding failed: {detail or 'empty output'}")
    return result.stdout, media_type, output_rate


def _prompt_token_count(inputs: dict) -> int:
    prompt_keys = (
        "input_ids",
        "cfg_negative_prompt_ids",
        "cfg_uncond_prompt_ids",
        "cfg_ref_prompt_ids",
        "cfg_ins_prompt_ids",
    )
    lengths = [
        int(inputs[key].shape[1]) for key in prompt_keys if inputs.get(key) is not None
    ]
    return max(lengths, default=0)


def _parse_seed(value: object) -> int:
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise HTTPException(422, "seed must be an integer") from exc


def _validate_speakable_text(text: str) -> str:
    """Reject empty and punctuation-only prompts before acoustic generation."""
    if not text:
        raise HTTPException(422, "input/text is required")
    if not any(char.isalnum() for char in text):
        raise HTTPException(
            422, "input/text must contain at least one letter or digit"
        )
    return text


def _parse_stream(value: object) -> bool:
    if value is None:
        return False
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in {0, 1}:
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes", "on"}:
            return True
        if normalized in {"false", "0", "no", "off", ""}:
            return False
    raise HTTPException(422, "stream must be a boolean")


def _download_voice_url(url: str, limit: int) -> bytes:
    with urlopen(url, timeout=30) as response:
        return response.read(limit + 1)


def _encode_reference_bytes(audio_tokenizer, data: bytes):
    with tempfile.NamedTemporaryFile(prefix="breeze-upload-", suffix=".wav") as handle:
        handle.write(data)
        handle.flush()
        return encode_prompt_audio(audio_tokenizer, Path(handle.name))


async def _upload_bytes(upload: UploadFile | None, limit: int) -> bytes | None:
    if upload is None or not upload.filename:
        return None
    data = await upload.read(limit + 1)
    if not data:
        raise HTTPException(422, "Reference audio is empty")
    if len(data) > limit:
        raise HTTPException(413, "Reference audio exceeds the configured size limit")
    return data


def _profile_request(
    store: ProfileStore,
    voice: str | None,
    *,
    ref_text: str | None,
    instruction: str | None,
) -> tuple[dict, str]:
    voice = (voice or "voice-design").strip()
    try:
        profile_id = store.resolve(voice.removeprefix("clone:"))
    except (ProfileNotFoundError, ValueError):
        profile_id = None
    if profile_id:
        profile = store.get(profile_id)
        effective_ref_text = (
            ref_text.strip() if ref_text and ref_text.strip() else profile["ref_text"]
        )
        request = {"ref_text": effective_ref_text, "speaker": "S0"}
        codes = store.load_codes(profile_id)
        if codes is not None:
            request["ref_audio_codes"] = codes
        else:
            request["ref_audio_path"] = str(store.audio_path(profile_id))
        request["profile_id"] = profile_id
        return request, "ref_edit_tata" if instruction else "ref_clone_tata"
    if voice not in {"default", "voice-design"}:
        raise HTTPException(404, f"Voice '{voice}' not found")
    return {"speaker": "S0"}, "tts_instruction" if instruction else "tts_plain"


def _mapped_voice(voice: str) -> str:
    voice = voice.strip()
    target = dict(getattr(app.state.cfg, "voice_aliases", ())).get(voice)
    if target is None or voice.startswith("clone:"):
        return voice
    if voice in {"default", "voice-design"}:
        raise HTTPException(422, f"Voice alias '{voice}' collides with a native voice")
    try:
        app.state.profiles.resolve(voice)
    except (ProfileNotFoundError, ValueError):
        return target
    raise HTTPException(422, f"Voice alias '{voice}' collides with a saved profile")


def _normalise_instruction_for_cfg(
    instruction: str,
    cfg_value: object,
) -> tuple[str, float]:
    """Normalize instruction content and return a template-valid CFG pairing."""
    instruction = instruction.strip()
    if not any(character.isalpha() for character in instruction):
        instruction = ""
    try:
        scale = (
            float(cfg_value)
            if cfg_value is not None and str(cfg_value).strip() != ""
            else (4.0 if instruction else 1.0)
        )
    except (TypeError, ValueError) as exc:
        raise HTTPException(422, "guidance_scale/cfg_scale must be a number") from exc
    if not np.isfinite(scale) or scale <= 0:
        raise HTTPException(
            422, "guidance_scale/cfg_scale must be finite and greater than 0"
        )
    # Plain TTS and Voice Clone have no negative prompt branch, so CFG cannot
    # be applied without changing the request into Design or Direction. Keep
    # the user's intended mode and fall back to its valid conditional path.
    if not instruction:
        return "", 1.0
    return instruction, scale


def _load_app(app: FastAPI, settings: ApiSettings) -> None:
    """Load and publish a complete runtime, releasing partial loads on failure."""
    tokenizer = model = audio_tokenizer = runtime = continuations = None
    load_failure: str | None = None
    try:
        _quiet_expected_torch_compile_warnings()
        tokenizer, model, audio_tokenizer = load_runtime(
            settings.model,
            device=resolve_device(),
            attn_implementation="eager",
            weights_path=settings.weights,
            hybrid_scale_mode=settings.hybrid_scale_mode,
        )
        update_generation_config_for_breeze(model)
        runtime = FastBreezeStreamingRuntime(
            model,
            audio_tokenizer,
            FastStreamingConfig(
                max_new_tokens=MAX_NEW_TOKENS,
                max_seq_len=MAX_SEQ_LEN,
                fast_all=settings.fast_all,
                fast_text_encoder=settings.fast_text_encoder,
                fast_backbone_prefill=settings.fast_backbone_prefill,
                fast_backbone_decode=settings.fast_backbone_decode,
                fast_depth_decoder=settings.fast_depth_decoder,
                fast_codec=settings.fast_codec,
                repetition_penalty=REPETITION_PENALTY,
            ),
            tokenizer=tokenizer,
        )
        if runtime.fast_enabled:
            profile = replace(
                load_warmup_profile(FAST_CONFIG),
                codec_chunk_frames=runtime.codec_chunk_frames,
            )
            runtime.warmup_from_profile(profile)
        continuations = ContinuationManager(
            ContinuationStreamingRuntime(runtime, audio_eos=True),
            ttl_seconds=settings.continuation_ttl_seconds,
            mismatch_policy=settings.continuation_mismatch_policy,
        )
        identity_started = time.perf_counter()
        identity = {
            "checkpoint_digest": checkpoint_digest(settings.model, settings.weights),
            "model_config_digest": model_config_digest(settings.model),
            "codec_digest": codec_digest(settings.model),
        }
        identity_ms = (time.perf_counter() - identity_started) * 1000
    except Exception as exc:  # noqa: BLE001 - cleanup must cover all load failures
        # A failed warmup's traceback contains graph/runtime ``self`` values.
        # Let this handler finish before cache cleanup so its exception frame
        # cannot keep the partially loaded model alive through the next retry.
        load_failure = str(exc)
        # Do not log ``exc_info`` here: async/retaining log handlers can keep
        # its traceback (and therefore the model) alive after this handler.
        logger.error(
            "Breeze runtime initialization failed; releasing partial load: %s",
            load_failure,
        )
        tokenizer = model = audio_tokenizer = runtime = continuations = None
    if load_failure is not None:
        _release_cuda_memory()
        raise RuntimeError(load_failure)
    (
        app.state.tokenizer,
        app.state.model,
        app.state.audio_tokenizer,
        app.state.runtime,
        app.state.continuations,
    ) = tokenizer, model, audio_tokenizer, runtime, continuations
    app.state.model_identity = identity
    app.state.model_identity_ms = identity_ms


def _model_is_loaded(app: FastAPI) -> bool:
    return getattr(app.state, "runtime", None) is not None


def _cleanup_idle_continuation() -> bool:
    manager = getattr(app.state, "continuations", None)
    if manager is None or manager.session is None:
        return False
    session = manager.session
    cleaned = manager.cleanup_idle()
    if cleaned:
        _record_closed_continuation(session, "replaced")
    return cleaned


def _record_closed_continuation(session, status: str) -> None:
    values = app.state.metrics["continuation"]
    if status == "expired":
        values["sessions_expired"] += 1
    elif status == "cancelled":
        values["sessions_cancelled"] += 1
    elif status == "failed":
        values["sessions_failed"] += 1
    else:
        values["sessions_completed"] += 1
    if session.total_audio_seconds > 0:
        observe(
            values,
            "session_rtf",
            session.total_wall_seconds / session.total_audio_seconds,
        )
    values["last_session"] = {
        "continuation_id": session.continuation_id,
        "status": status,
        "chunks": session.successful_chunks,
        "audio_seconds": round(session.total_audio_seconds, 4),
        "wall_ms": round(session.total_wall_seconds * 1000.0, 2),
    }


def _ensure_model_loaded(app: FastAPI) -> bool:
    """Load model resources when absent; callers must hold ``_request_lock``."""
    if _model_is_loaded(app):
        return False
    metrics = app.state.metrics
    metrics["model_load_attempts"] += 1
    started = time.perf_counter()
    try:
        _load_app(app, app.state.cfg)
    except Exception as exc:
        # ``_load_app`` publishes state only after all components are ready,
        # but a failed CUDA allocation can leave allocator cache behind.
        app.state.model_load_error = str(exc)
        metrics["model_load_failures"] += 1
        _release_cuda_memory()
        raise
    finally:
        observe(metrics, "model_load_ms", (time.perf_counter() - started) * 1000)
    app.state.model_load_error = None
    metrics["model_load_successes"] += 1
    return True


def _release_cuda_memory() -> None:
    """Best-effort release of model, CUDA graph, and compiler allocations."""
    gc.collect()
    try:
        import torch

        cuda_available = torch.cuda.is_available()
        if cuda_available:
            torch.cuda.synchronize()
        if cuda_available:
            # ``torch.compiler.reset()`` only resets Dynamo's compilation
            # cache.  It does not tear down Inductor's CUDA-graph trees, whose
            # private pools are driver allocations and therefore invisible to
            # ``torch.cuda.memory_allocated()``.  Explicitly shut them down
            # before emptying the allocator cache so repeated load/unload
            # cycles do not retain a graph pool per generation.
            try:
                from torch._inductor.cudagraph_trees import reset_cudagraph_trees

                reset_cudagraph_trees()
            except Exception as exc:  # noqa: BLE001 - optional internal cleanup
                # This internal API can fail while releasing a graph tree. It
                # must never stop the mandatory compiler/allocator cleanup
                # below, or every subsequent model load retains the old pool.
                logger.warning("Inductor CUDA graph-tree cleanup failed: %s", exc)
            # Compiled modules are cached globally by torch. Resetting that
            # cache releases references to the unloaded model and its graphs.
            torch.compiler.reset()
            # cuBLAS retains workspaces outside model ownership. Graph capture
            # can make them tens of MiB, so release them before emptying the
            # allocator cache as part of an explicit unload.
            clear_cublas_workspaces = getattr(
                torch._C, "_cuda_clearCublasWorkspaces", None
            )
            if clear_cublas_workspaces is not None:
                clear_cublas_workspaces()
            gc.collect()
            torch.cuda.empty_cache()
    except Exception:
        logger.warning(
            "CUDA cleanup after model transition was incomplete", exc_info=True
        )


def _unload_app(app: FastAPI) -> bool:
    """Release all model and CUDA-graph references; caller holds the lock."""
    if not _model_is_loaded(app):
        return False

    started = time.perf_counter()
    manager = getattr(app.state, "continuations", None)
    runtime = getattr(app.state, "runtime", None)
    if manager is not None:
        manager.cleanup_idle()
    # Clear application references before collecting so compiled modules and
    # CUDA graph pools can be reclaimed instead of remaining reachable.
    app.state.runtime = None
    app.state.tokenizer = None
    app.state.model = None
    app.state.audio_tokenizer = None
    app.state.continuations = None
    app.state.model_identity = None
    app.state.model_identity_ms = None
    app.state.model_load_error = None
    # ``manager`` owns a continuation runtime, which owns the model. Drop the
    # local reference before collecting; clearing app.state alone is not enough.
    manager = None
    # The fast runtime owns CUDA graph objects and dynamically compiled module
    # wrappers.  Drop those references before resetting compiler caches: graph
    # pools alone do not release tensors still reachable through a runtime.
    if runtime is not None:
        close = getattr(runtime, "close", None)
        if callable(close):
            close()
    runtime = None
    _release_cuda_memory()
    app.state.metrics["model_unloads"] += 1
    observe(
        app.state.metrics,
        "model_unload_ms",
        (time.perf_counter() - started) * 1000,
    )
    return True


def _reexec_unloaded_process() -> None:
    """Replace this process so CUDA driver state is released completely."""
    environment = os.environ.copy()
    environment[_START_UNLOADED_ENV] = "1"
    argv = [sys.executable, "-m", "breeze_infer.api", *sys.argv[1:]]
    os.execve(sys.executable, argv, environment)


async def _reexec_unloaded_after_response() -> None:
    """Re-exec only after Starlette has finished sending the unload response."""
    await asyncio.sleep(0)
    _reexec_unloaded_process()


@asynccontextmanager
async def _lifespan(app: FastAPI):
    if _settings is None:
        raise RuntimeError("API settings are not initialized")
    app.state.cfg = _settings
    app.state.profiles = ProfileStore(_settings.voice_dir)
    app.state.metrics = new_service_metrics()
    app.state.runtime = None
    app.state.tokenizer = None
    app.state.model = None
    app.state.audio_tokenizer = None
    app.state.continuations = None
    app.state.model_identity = None
    app.state.model_identity_ms = None
    app.state.model_load_error = None
    app.state.start_time = time.monotonic()
    start_unloaded = os.environ.pop(_START_UNLOADED_ENV, None) == "1"
    if not start_unloaded:
        try:
            _ensure_model_loaded(app)
        except Exception:
            # Keep the HTTP service alive after e.g. a transient CUDA OOM. The
            # explicit load endpoint and GPU-using requests can retry later.
            logger.exception("Breeze model was not loaded at startup; server is idle")
    async def expire_continuations() -> None:
        while True:
            await asyncio.sleep(min(1.0, _settings.continuation_ttl_seconds))
            manager = getattr(app.state, "continuations", None)
            if manager is None or not _request_lock.acquire(blocking=False):
                continue
            try:
                session = manager.session
                if manager.expire():
                    _record_closed_continuation(session, "expired")
            except Exception:
                # Cleanup must not terminate the expiry task or strand the
                # admission lock if codec/KV teardown reports an error.
                logger.exception("Breeze continuation expiry cleanup failed")
            finally:
                _request_lock.release()

    expiry_task = asyncio.create_task(expire_continuations())
    try:
        yield
    finally:
        expiry_task.cancel()
        with suppress(asyncio.CancelledError):
            await expiry_task
        if _model_is_loaded(app):
            _unload_app(app)


app = FastAPI(title="Breeze TTS API", lifespan=_lifespan)
app.include_router(webui_router)


@app.middleware("http")
async def cors_middleware(request: Request, call_next):
    origin = request.headers.get("origin")
    configured = (
        _settings.cors_origins if _settings is not None else ApiSettings.cors_origins
    )
    allowed = origin and ("*" in configured or origin in configured)
    if request.method == "OPTIONS" and allowed:
        response = Response(status_code=204)
    else:
        response = await call_next(request)
    if allowed:
        response.headers["Access-Control-Allow-Origin"] = (
            "*" if "*" in configured else origin
        )
        response.headers["Access-Control-Allow-Methods"] = "*"
        response.headers["Access-Control-Allow-Headers"] = "*"
        response.headers["Access-Control-Expose-Headers"] = (
            "X-Sample-Rate, X-Audio-Sample-Rate, X-Request-Id, X-Sample-Format, "
            "X-Continuation-Id, X-Continuation-Chunk-Index, "
            "X-Continuation-Restarted, X-Continuation-Gap-Ms, X-Breeze-Unknown-Fields, "
            "X-Breeze-Finish-Reason, X-Breeze-Generated-Frames, Server-Timing"
        )
        response.headers["Vary"] = "Origin"
    return response


@app.get("/health")
def health() -> JSONResponse:
    cuda = cuda_snapshot()
    cuda_health = {}
    if cuda.get("initialized") and cuda.get("device_index") is not None:
        cuda_health = {
            "device": f"cuda:{cuda['device_index']}",
            "vram_allocated_mb": round(cuda["allocated_mb"]),
            "vram_reserved_mb": round(cuda["reserved_mb"]),
        }
    if not _model_is_loaded(app):
        status = (
            "load_failed"
            if getattr(app.state, "model_load_error", None)
            else "unloaded"
        )
        return JSONResponse(
            {
                "status": status,
                "ready": False,
                "model_loaded": False,
                **cuda_health,
            },
            status_code=503,
        )
    runtime = app.state.runtime
    return JSONResponse(
        {
            "status": "healthy",
            "ready": True,
            "model_loaded": True,
            "uptime_s": round(time.monotonic() - app.state.start_time, 1),
            "model_id": "breeze-tts-2",
            "sample_rate": runtime.sample_rate,
            "hybrid_quantized": app.state.cfg.weights is not None,
            "fast_enabled": runtime.fast_enabled,
            "profile_count": len(app.state.profiles.list()),
            "memory_rss_mb": round(psutil.Process().memory_info().rss / 1024 / 1024, 1),
            **cuda_health,
        }
    )


@app.post("/internal/model/load")
@app.post("/v1/model/load")
def load_model() -> dict:
    """Load Breeze onto the configured device, including enabled fast graphs."""
    if not _request_lock.acquire(blocking=False):
        raise HTTPException(
            409, "An inference request or model transition is already running."
        )
    try:
        loaded = _ensure_model_loaded(app)
    except Exception as exc:
        logger.exception("Breeze model load failed")
        raise HTTPException(500, f"Model load failed: {exc}") from exc
    finally:
        _request_lock.release()
    return {"status": "loaded", "model_loaded": True, "already_loaded": not loaded}


@app.post("/internal/model/unload")
@app.post("/v1/model/unload")
def unload_model() -> JSONResponse:
    """Unload Breeze and restart idle so the CUDA context is destroyed."""
    if not _request_lock.acquire(blocking=False):
        raise HTTPException(
            409, "An inference request or model transition is already running."
        )
    try:
        unloaded = _unload_app(app)
    finally:
        _request_lock.release()
    return JSONResponse(
        {"status": "unloaded", "model_loaded": False, "was_loaded": unloaded},
        background=(
            BackgroundTask(_reexec_unloaded_after_response) if unloaded else None
        ),
    )


@app.get("/metrics")
def metrics() -> dict:
    values = app.state.metrics
    latency = stats_snapshot(values, "latency_ms")
    ttfa = stats_snapshot(values, "ttfa_ms")
    rtf = stats_snapshot(values, "rtf")
    process = process_snapshot(app.state.start_time)
    cuda = cuda_snapshot()
    counters = {
        key: value for key, value in values.items() if isinstance(value, (int, float))
    }
    settings = app.state.cfg
    continuation = values["continuation"]
    fast_stages = {
        stage: (
            bool(settings.fast_all)
            if settings.fast_all is not None
            else bool(getattr(settings, f"fast_{stage}", False))
        )
        for stage in (
            "text_encoder",
            "backbone_prefill",
            "backbone_decode",
            "depth_decoder",
            "codec",
        )
    }
    return {
        **counters,
        "latency_ms_mean": latency["mean"] or 0.0,
        "streaming_ttfa_ms_mean": ttfa["mean"] or 0.0,
        "memory_rss_mb": process["rss_mb"],
        "profile_cache_entries": sum(
            1 for profile in app.state.profiles.list() if profile.get("cached")
        ),
        "process": process,
        "cuda": cuda,
        "model": {
            "id": "breeze-tts-2",
            "loaded": _model_is_loaded(app),
            "weights_file": (
                Path(settings.weights).name if settings.weights is not None else None
            ),
            "hybrid_quantized": settings.weights is not None,
            "fast_enabled": any(fast_stages.values()),
            "fast_stages": fast_stages,
            "warmup_profile": FAST_CONFIG.name if any(fast_stages.values()) else None,
            "identity_ms": getattr(app.state, "model_identity_ms", None),
        },
        "model_lifecycle": {
            "load_attempts": values["model_load_attempts"],
            "load_successes": values["model_load_successes"],
            "load_failures": values["model_load_failures"],
            "unloads": values["model_unloads"],
            "load_ms": stats_snapshot(values, "model_load_ms"),
            "unload_ms": stats_snapshot(values, "model_unload_ms"),
        },
        "inference": {
            "cfg_no_cfg_requests": values["cfg_no_cfg_requests"],
            "cfg_guided_requests": values["cfg_guided_requests"],
            "generated_audio_seconds_total": round(
                values["generated_audio_seconds_total"], 3
            ),
            "latency_ms": latency,
            "ttfa_ms": ttfa,
            "rtf": rtf,
            "generated_frames": stats_snapshot(values, "generated_frames"),
            "codec_chunks": stats_snapshot(values, "codec_chunks"),
            "emitted_audio_events": stats_snapshot(values, "emitted_audio_events"),
        },
        "continuation": {
            **{
                key: value
                for key, value in continuation.items()
                if isinstance(value, (int, float))
            },
            "append_text_ms": stats_snapshot(continuation, "append_text_ms"),
            "session_rtf": stats_snapshot(continuation, "session_rtf"),
            "last_chunk": continuation["last_chunk"],
            "last_session": continuation["last_session"],
        },
        "last_request": values["last_request"],
    }


@app.get("/v1/audio/models")
@app.get("/v1/models")
def models(include_params: bool = False) -> dict:
    model = {"id": MODEL_ID, "object": "model", "owned_by": "breezeblue"}
    if include_params is True:
        cfg = app.state.cfg
        runtime = getattr(app.state, "runtime", None)
        effective_settings = None
        if runtime is not None and hasattr(runtime, "request_sampling"):
            backbone, depth, penalty = runtime.request_sampling(SamplingOverrides())
            runtime_config = {
                "hybrid_scale_mode": cfg.hybrid_scale_mode,
                "max_new_tokens": runtime.config.max_new_tokens,
                "max_seq_len": runtime.config.max_seq_len,
                "codec_chunk_frames": runtime.codec_chunk_frames,
                "fast_stages": {
                    stage: runtime.config.stage_fast(stage)
                    for stage in ("text_encoder", "backbone_prefill", "backbone_decode",
                                  "depth_decoder", "codec")
                },
            }
            effective_settings = {
                "sampling": {**backbone, "depth": depth, "repetition_penalty": penalty},
                "sample_rate": runtime.sample_rate,
                "fast_enabled": runtime.fast_enabled,
            }
        else:
            runtime_config = None
        identity = getattr(app.state, "model_identity", None) or {}
        model.update(
            parameters={
                name: {**spec, "aliases": ALIASES.get(name, ())}
                for name, spec in PARAMETERS.items()
            },
            model_aliases=list(MODEL_ALIASES),
            voice_aliases=dict(getattr(cfg, "voice_aliases", ())),
            capabilities={"voice_design": True, "cloning": True, "continuation": True},
            limits={"context_tokens": MAX_SEQ_LEN, "generation_frames": MAX_NEW_TOKENS,
                    "reference_audio_bytes": cfg.max_ref_audio_bytes},
            checkpoint_digest=identity.get("checkpoint_digest"),
            model_config_digest=identity.get("model_config_digest"),
            codec_digest=identity.get("codec_digest"),
            runtime_config=runtime_config,
            effective_settings=effective_settings,
        )
    return {"object": "list", "data": [model]}


def _voice_item(profile: dict) -> dict:
    return {
        "id": profile["profile_id"],
        "voice_id": profile["profile_id"],
        "name": profile["name"],
        "object": "voice",
        "owned_by": "breezeblue",
        "ref_text": profile.get("ref_text", ""),
        "cached": profile.get("cached", False),
    }


@app.get("/v1/audio/voices")
def voices() -> dict:
    builtins = [
        {
            "id": "voice-design",
            "voice_id": "voice-design",
            "name": "voice-design",
            "object": "voice",
            "owned_by": "breezeblue",
        }
    ]
    voice_list = builtins + [_voice_item(p) for p in app.state.profiles.list()]
    return {
        "object": "list",
        "data": voice_list,
        "voices": voice_list,
    }


@app.post("/upload_voice")
@app.post("/v1/upload_voice")
async def upload_voice(request: Request) -> dict:
    form = await request.form()
    upload = form.get("voice_file")
    data = await _upload_bytes(
        upload if hasattr(upload, "read") else None, app.state.cfg.max_ref_audio_bytes
    )
    if data is None:
        url = str(form.get("voice_url") or "").strip()
        if not url.startswith(("http://", "https://")):
            raise HTTPException(400, "voice_file or voice_url is required")
        try:
            data = await asyncio.to_thread(
                _download_voice_url, url, app.state.cfg.max_ref_audio_bytes
            )
        except (OSError, ValueError) as exc:
            raise HTTPException(400, f"Unable to download voice_url: {exc}") from exc
        if len(data) > app.state.cfg.max_ref_audio_bytes:
            raise HTTPException(
                413, "voice_url response exceeds the configured size limit"
            )
    ref_text = str(form.get("ref_text") or form.get("reference_text") or "").strip()
    if not ref_text:
        raise HTTPException(422, "ref_text is required for Breeze voice profiles")
    name = str(
        form.get("name") or form.get("voice_name") or uuid.uuid4().hex[:12]
    ).strip()
    profile_id = (
        name
        if all(c.isalnum() or c in "-_" for c in name) and len(name) <= 64
        else uuid.uuid4().hex
    )
    overwrite = str(form.get("overwrite", "false")).lower() == "true"
    if not overwrite:
        try:
            app.state.profiles.get(profile_id)
        except ProfileNotFoundError:
            pass
        else:
            raise HTTPException(409, "Voice profile already exists")
    preload = str(form.get("preload", "true")).lower() != "false"
    reference_codes = None
    if preload:
        if not _request_lock.acquire(blocking=False):
            raise HTTPException(409, "An inference request is already running.")
        try:
            try:
                _ensure_model_loaded(app)
            except Exception as exc:
                logger.exception("Breeze model load failed while preloading voice")
                raise HTTPException(500, f"Model load failed: {exc}") from exc
            _cleanup_idle_continuation()
            reference_codes = await asyncio.to_thread(
                _encode_reference_bytes, app.state.audio_tokenizer, data
            )
        except (OSError, ValueError) as exc:
            raise HTTPException(422, f"Invalid reference audio: {exc}") from exc
        finally:
            _request_lock.release()
    try:
        result = app.state.profiles.save(
            profile_id, data, ref_text, name=name, overwrite=overwrite
        )
    except ProfileExistsError:
        raise HTTPException(409, "Voice profile already exists")
    if reference_codes is not None:
        app.state.profiles.save_codes(profile_id, reference_codes)
        result = app.state.profiles.get(profile_id)
    return {
        "voice_id": profile_id,
        "id": profile_id,
        "name": result["name"],
        "cached": result.get("cached", False),
    }


def _profile_id(voice_id: str) -> str:
    try:
        return app.state.profiles.resolve(voice_id)
    except (ProfileNotFoundError, ValueError) as exc:
        raise HTTPException(404, f"Voice '{voice_id}' not found") from exc


@app.get("/v1/audio/voices/{voice_id}")
def get_voice(voice_id: str) -> dict:
    if voice_id == "voice-design":
        return voices()["data"][0]
    return _voice_item(app.state.profiles.get(_profile_id(voice_id)))


@app.patch("/v1/audio/voices/{voice_id}")
async def update_voice(voice_id: str, request: Request) -> dict:
    if voice_id == "voice-design":
        raise HTTPException(403, "Built-in voices cannot be modified")
    profile_id = _profile_id(voice_id)
    body = await request.json()
    result = app.state.profiles.update(
        profile_id, ref_text=body.get("ref_text"), name=body.get("name")
    )
    return _voice_item(result)


@app.delete("/v1/audio/voices/{voice_id}")
def delete_voice(voice_id: str) -> dict:
    if voice_id == "voice-design":
        raise HTTPException(403, "Built-in voices cannot be modified")
    profile_id = _profile_id(voice_id)
    app.state.profiles.delete(profile_id)
    return {"deleted": True, "voice_id": profile_id}


@app.post("/v1/voices/profiles")
async def create_profile(request: Request) -> dict:
    form = await request.form()
    upload = form.get("ref_audio")
    data = await _upload_bytes(
        upload if hasattr(upload, "read") else None, app.state.cfg.max_ref_audio_bytes
    )
    profile_id = str(form.get("profile_id") or "").strip()
    ref_text = str(form.get("ref_text") or "").strip()
    if not profile_id or not data or not ref_text:
        raise HTTPException(422, "profile_id, ref_audio, and ref_text are required")
    try:
        result = app.state.profiles.save(
            profile_id,
            data,
            ref_text,
            overwrite=str(form.get("overwrite", "false")).lower() == "true",
        )
    except ProfileExistsError as exc:
        raise HTTPException(409, "Voice profile already exists") from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return result


@app.get("/v1/voices/profiles")
def list_profiles() -> dict:
    return {
        "profiles": app.state.profiles.list(),
        "total": len(app.state.profiles.list()),
    }


@app.get("/v1/voices/profiles/{profile_id}")
def get_profile(profile_id: str) -> dict:
    return app.state.profiles.get(_profile_id(profile_id))


@app.patch("/v1/voices/profiles/{profile_id}")
async def patch_profile(profile_id: str, request: Request) -> dict:
    pid = _profile_id(profile_id)
    form = await request.form()
    upload = form.get("ref_audio")
    data = await _upload_bytes(
        upload if hasattr(upload, "read") else None, app.state.cfg.max_ref_audio_bytes
    )
    return app.state.profiles.update(
        pid, audio=data, ref_text=str(form["ref_text"]) if "ref_text" in form else None
    )


@app.delete("/v1/voices/profiles/{profile_id}")
def remove_profile(profile_id: str) -> Response:
    app.state.profiles.delete(_profile_id(profile_id))
    return Response(status_code=204)


def _collect_chunk_timings(totals: dict[str, float], chunk: object) -> None:
    timing = getattr(chunk, "timing", None)
    if not isinstance(timing, dict):
        return
    for name in ("codec_launch_ms", "audio_d2h_ms", "decode_launch_ms"):
        value = timing.get(name)
        if isinstance(value, (int, float)):
            totals[name] = totals.get(name, 0.0) + float(value)
    for name in ("prefill_gpu_ms", "ttfa_internal_ms"):
        value = timing.get(name)
        if isinstance(value, (int, float)) and name not in totals:
            totals[name] = float(value)


def _record_successful_request(
    *,
    request_id: str,
    started: float,
    first_audio_at: float | None,
    pcm_bytes: int,
    sample_rate: int,
    scale: float,
    streaming: bool,
    clone: bool,
    segments: int,
    chunks: int,
    generated_frames: int,
    emitted_events: int,
    first_emission_at: float | None,
    internal_timings: dict[str, float],
) -> None:
    values = app.state.metrics
    wall_ms = (time.perf_counter() - started) * 1000
    audio_seconds = pcm_bytes / (2 * sample_rate)
    rtf = wall_ms / 1000 / audio_seconds
    ttfa_ms = (first_audio_at - started) * 1000 if first_audio_at is not None else None
    values["requests_success"] += 1
    values["generated_audio_seconds_total"] += audio_seconds
    observe(values, "latency_ms", wall_ms)
    observe(values, "rtf", rtf)
    observe(values, "generated_frames", generated_frames)
    observe(values, "codec_chunks", chunks)
    observe(values, "emitted_audio_events", emitted_events)
    if streaming and ttfa_ms is not None:
        observe(values, "ttfa_ms", ttfa_ms)
    values["last_request"] = {
        "request_id": request_id,
        "status": "success",
        "cfg_mode": "no_cfg" if scale == 1.0 else "single_cfg",
        "guidance_scale": scale,
        "runtime_path": "fast" if app.state.runtime.fast_enabled else "eager",
        "streaming": streaming,
        "clone": clone,
        "segments": segments,
        "chunks": chunks,
        "generated_frames": generated_frames,
        "codec_chunks": chunks,
        "emitted_audio_events": emitted_events,
        "first_emission_ms": (
            round((first_emission_at - started) * 1000, 2)
            if first_emission_at is not None else None
        ),
        "wall_ms": round(wall_ms, 1),
        "ttfa_ms": round(ttfa_ms, 1) if ttfa_ms is not None else None,
        "audio_seconds": round(audio_seconds, 3),
        "rtf": round(rtf, 4),
        "internal_timing_ms": {
            name: round(value, 2) for name, value in internal_timings.items()
        },
    }


def _record_failed_request(
    *, request_id: str, started: float, scale: float, streaming: bool, error: Exception
) -> None:
    app.state.metrics["last_request"] = {
        "request_id": request_id,
        "status": "error",
        "cfg_mode": "no_cfg" if scale == 1.0 else "single_cfg",
        "guidance_scale": scale,
        "runtime_path": "fast" if app.state.runtime.fast_enabled else "eager",
        "streaming": streaming,
        "wall_ms": round((time.perf_counter() - started) * 1000, 1),
        "error": str(error),
    }


@app.post("/v1/audio/speech")
@app.post("/v1/audio/speech/clone")
async def speech(request: Request):
    values = await read_speech_request(request, app.state.cfg.max_ref_audio_bytes)
    if isinstance(values.get("continuation_id"), str) and values["continuation_id"].strip():
        return await _continuation_speech(request, values)
    form, response_headers = normalize_speech_fields(values)
    stream_format, stream, response_format, include_timing = _speech_delivery(form)
    upload = form.get("ref_audio")
    inline_ref = form.get("voice_ref")
    if inline_ref is not None and hasattr(upload, "read"):
        raise HTTPException(422, "Supply only one reference audio source")

    app.state.metrics["requests_total"] += 1
    if not _request_lock.acquire(blocking=False):
        app.state.metrics["requests_busy"] += 1
        raise HTTPException(409, "An inference request is already running.")
    temp_path: Path | None = None
    started = time.perf_counter()
    finish_guard = threading.Lock()
    finished = False
    pending_cleanup: asyncio.Future[None] | None = None

    def finish_request() -> None:
        nonlocal finished
        with finish_guard:
            if finished:
                return
            finished = True
            try:
                if temp_path is not None:
                    temp_path.unlink(missing_ok=True)
            except OSError:
                logger.exception("Breeze reference upload cleanup failed")
            finally:
                _request_lock.release()

    async def finish_stream_background() -> None:
        if pending_cleanup is not None:
            await pending_cleanup
        finish_request()

    try:
        try:
            _ensure_model_loaded(app)
        except Exception as exc:
            logger.exception("Breeze model load failed while serving request")
            raise HTTPException(500, f"Model load failed: {exc}") from exc
        generation, _ = _generation_options(form, app.state.runtime)
        try:
            _cleanup_idle_continuation()
        except ContinuationBusyError as exc:
            raise HTTPException(409, "A continuation request is pending or running.") from exc
        text = _validate_speakable_text(
            (form.get("input") or "").strip()
        )
        instruction = (form.get("instructions") or "").strip()
        ref_text = form.get("reference_text")
        ref_text = str(ref_text).strip() if ref_text is not None else None
        cfg_value = form.get("guidance_scale")
        voice = str(form.get("voice") or "voice-design")
        instruction, scale = _normalise_instruction_for_cfg(instruction, cfg_value)
        app.state.metrics[
            "cfg_no_cfg_requests" if scale == 1.0 else "cfg_guided_requests"
        ] += 1
        one_off_reference = hasattr(upload, "read") or inline_ref is not None
        if one_off_reference:
            if not ref_text:
                raise HTTPException(422, "ref_text is required with reference audio")
            data = (
                decode_voice_ref(inline_ref, app.state.cfg.max_ref_audio_bytes)
                if inline_ref is not None
                else await _upload_bytes(upload, app.state.cfg.max_ref_audio_bytes)
            )
            ref_request = {}
            with tempfile.NamedTemporaryFile(
                prefix="breeze-ref-", suffix=".wav", delete=False
            ) as handle:
                handle.write(data or b"")
                temp_path = Path(handle.name)
            ref_request.update(ref_audio_path=str(temp_path), ref_text=ref_text)
            template_name = "ref_edit_tata" if instruction else "ref_clone_tata"
        else:
            ref_request, template_name = _profile_request(
                app.state.profiles, _mapped_voice(voice), ref_text=ref_text, instruction=instruction
            )
            if ref_text and not ref_request.get("profile_id"):
                raise HTTPException(422, "ref_audio is required with ref_text")
        # Encode any uncached profile or one-off upload exactly once.  Adaptive
        # fit probes and split segments must all reuse identical reference
        # codes rather than repeatedly invoking the codec encoder.
        if ref_request.get("ref_audio_path"):
            try:
                reference_codes = encode_prompt_audio(
                    app.state.audio_tokenizer, Path(ref_request["ref_audio_path"])
                )
            except soundfile.LibsndfileError as exc:
                if not one_off_reference:
                    raise
                raise HTTPException(422, "Unable to read the reference audio") from exc
            ref_request["ref_audio_codes"] = reference_codes
            ref_request.pop("ref_audio_path", None)
            if ref_request.get("profile_id"):
                app.state.profiles.save_codes(
                    ref_request["profile_id"], reference_codes
                )
        ref_request.update(id=uuid.uuid4().hex, instruction=instruction, speaker="S0")
        seed = _parse_seed(form.get("seed", 42))
        set_all_seeds(seed)

        def prepare_segment(segment_text: str, segment_index: int = 0):
            segment_request = {
                **ref_request,
                "id": f"{ref_request['id']}-{segment_index}",
                "text": segment_text,
            }
            return prepare_inputs(
                app.state.tokenizer,
                app.state.audio_tokenizer,
                app.state.model,
                [segment_request],
                get_template(template_name),
                guidance_scale=scale,
                guidance_scale_ref=None,
                guidance_scale_ins=None,
            )

        def segment_fits(segment_text: str, inputs: dict | None = None) -> bool:
            prepared = inputs if inputs is not None else prepare_segment(segment_text)
            prompt_tokens = _prompt_token_count(prepared)
            available_frames = min(MAX_NEW_TOKENS, MAX_SEQ_LEN - 1 - prompt_tokens)
            estimated_frames = estimate_speech_frames(app.state.tokenizer, segment_text)
            return estimated_frames + CONTEXT_SAFETY_FRAMES <= available_frames

        # Keep native streaming as one generation whenever the actual prompt
        # and estimated speech fit the model's 2048-token context.  Only then
        # fall back to sentence-aware long-form segmentation.
        full_inputs = prepare_segment(text)
        if segment_fits(text, full_inputs):
            text_segments = [text]
            inputs_by_segment = [full_inputs]
        else:
            text_segments = split_text_to_fit(text, segment_fits)
            inputs_by_segment = [
                prepare_segment(segment_text, segment_index)
                for segment_index, segment_text in enumerate(text_segments)
            ]
            if any(
                not segment_fits(segment_text, inputs)
                for segment_text, inputs in zip(text_segments, inputs_by_segment)
            ):
                raise HTTPException(
                    422,
                    "Reference/instruction prompt leaves too little context for synthesis",
                )
        logger.info(
            "Breeze request plan: segments=%d prompt_tokens=%d "
            "estimated_frames=%d max_seq_len=%d",
            len(text_segments),
            _prompt_token_count(inputs_by_segment[0]),
            estimate_speech_frames(app.state.tokenizer, text_segments[0]),
            MAX_SEQ_LEN,
        )
        # Every prompt is constructed before sending a streaming response, so
        # invalid combinations cannot become truncated responses after headers.
        request_id = f"api-{uuid.uuid4().hex}"
        sample_rate = app.state.runtime.sample_rate
        if stream:
            app.state.metrics["streaming_total"] += 1
            app.state.metrics[
                "streaming_clone" if "ref_text" in ref_request else "streaming_design"
            ] += 1

            async def stream_body() -> AsyncIterator[bytes]:
                nonlocal pending_cleanup
                chunk_count = 0
                generated_frames = 0
                finish_reason: str | None = None
                emitted_events = 0
                first_emission_at: float | None = None
                pcm_bytes = 0
                first_audio_at: float | None = None
                internal_timings: dict[str, float] = {}
                cancel_event = threading.Event()
                sentinel = object()
                deferred_finish = False
                output = PcmChunks(
                    form.get("stream_frames_per_event"), form.get("stream_chunk_policy", "grow"),
                    form.get("stream_initial_buffer_frames", 0),
                )
                remaining_frames = generation.get("max_frames")
                segment_options = generation.copy()

                def finish_after_pending_next(
                    pending_task: asyncio.Task, pending_iterator
                ) -> None:
                    # A response disconnect can cancel this task while the
                    # worker thread is still inside next(iterator).  Do not
                    # close the generator or release the admission lock until
                    # that call has returned; closing it concurrently raises
                    # ``ValueError: generator already executing`` and can
                    # strand the ASGI request.
                    if not pending_task.cancelled() and (
                        pending_error := pending_task.exception()
                    ) is not None:
                        logger.debug(
                            "Breeze pending generation ended with an error: %s",
                            pending_error,
                        )
                    try:
                        pending_iterator.close()
                    except Exception:
                        logger.exception(
                            "Breeze streaming iterator cleanup failed"
                        )
                    finally:
                        try:
                            finish_request()
                        finally:
                            if pending_cleanup is not None and not pending_cleanup.done():
                                pending_cleanup.set_result(None)

                async def watch_disconnect() -> None:
                    while not cancel_event.is_set():
                        if await request.is_disconnected():
                            cancel_event.set()
                            logger.info(
                                "Breeze client disconnected; cancelling generation: "
                                "request_id=%s",
                                request_id,
                            )
                            return
                        await asyncio.sleep(0.05)

                disconnect_watcher = asyncio.create_task(watch_disconnect())
                try:
                    active_runtime = app.state.runtime
                    for segment_index, inputs in enumerate(inputs_by_segment):
                        if remaining_frames is not None:
                            if remaining_frames <= 0:
                                break
                            segment_options["max_frames"] = remaining_frames
                        segment_request_id = f"{request_id}-{segment_index}"
                        # Breeze sampling can drift noticeably when one long
                        # request carries RNG state across independent model
                        # calls.  Restart each segment from the request seed;
                        # its different text still produces different speech,
                        # while the cloned speaker remains much more stable.
                        set_all_seeds(seed)
                        logger.info(
                            "Breeze segment synthesis: request_id=%s "
                            "segment=%d/%d clone=%s profile_id=%s "
                            "cached_ref_codes=%s",
                            request_id,
                            segment_index + 1,
                            len(inputs_by_segment),
                            "ref_text" in ref_request,
                            ref_request.get("profile_id"),
                            "ref_audio_codes" in ref_request,
                        )
                        chunk_iterator = active_runtime.iter_audio_chunks(
                            inputs,
                            request_id=segment_request_id,
                            seed=seed,
                            cancel_event=cancel_event,
                            **segment_options,
                        )
                        try:
                            while not cancel_event.is_set():
                                next_chunk = asyncio.create_task(
                                    asyncio.to_thread(next, chunk_iterator, sentinel)
                                )
                                try:
                                    chunk = await asyncio.shield(next_chunk)
                                except asyncio.CancelledError:
                                    # Starlette cancels the response task on a
                                    # disconnect. Let the worker finish the
                                    # current CUDA call and observe this event.
                                    cancel_event.set()
                                    app.state.metrics["streaming_cancelled"] += 1
                                    if not next_chunk.done():
                                        deferred_finish = True
                                        pending_cleanup = asyncio.get_running_loop().create_future()
                                        next_chunk.add_done_callback(
                                            lambda task, iterator=chunk_iterator: finish_after_pending_next(
                                                task, iterator
                                            )
                                        )
                                    raise
                                if chunk is sentinel:
                                    break
                                if cancel_event.is_set():
                                    break
                                if remaining_frames is not None:
                                    remaining_frames -= chunk.codec_frames
                                generated_frames += getattr(chunk, "codec_frames", 1)
                                item = _pcm16(chunk.audio)
                                if not item:
                                    continue
                                if first_audio_at is None:
                                    first_audio_at = time.perf_counter()
                                pcm_bytes += len(item)
                                _collect_chunk_timings(internal_timings, chunk)
                                chunk_count += 1
                                for pcm in output.push(item, getattr(chunk, "codec_frames", 1)):
                                    emitted_events += 1
                                    if first_emission_at is None:
                                        first_emission_at = time.perf_counter()
                                    yield sse_delta(pcm) if stream_format == "sse" else pcm
                        finally:
                            # Close on send errors as well as disconnects;
                            # a paused async response otherwise leaves the
                            # synchronous codec iterator open.
                            if not deferred_finish:
                                try:
                                    chunk_iterator.close()
                                except Exception:
                                    logger.exception(
                                        "Breeze streaming iterator cleanup failed"
                                    )
                        finish_reason = _merge_finish_reason(
                            finish_reason, getattr(active_runtime, "last_finish_reason", None)
                        )
                        if cancel_event.is_set():
                            app.state.metrics["streaming_cancelled"] += 1
                            return
                    if chunk_count == 0:
                        raise RuntimeError("Breeze produced an empty audio response")
                    for pcm in output.flush():
                        emitted_events += 1
                        if first_emission_at is None:
                            first_emission_at = time.perf_counter()
                        yield sse_delta(pcm) if stream_format == "sse" else pcm
                    if stream_format == "sse":
                        yield sse_done(
                            started, first_audio_at, include_timing,
                            _completion_metadata(
                                generated_frames, generation.get("max_frames"), finish_reason
                            ),
                            first_emission_at,
                        )
                    _record_successful_request(
                        request_id=request_id,
                        started=started,
                        first_audio_at=first_audio_at,
                        pcm_bytes=pcm_bytes,
                        sample_rate=sample_rate,
                        scale=scale,
                        streaming=True,
                        clone="ref_text" in ref_request,
                        segments=len(inputs_by_segment),
                        chunks=chunk_count,
                        generated_frames=generated_frames,
                        emitted_events=emitted_events,
                        first_emission_at=first_emission_at,
                        internal_timings=internal_timings,
                    )
                except Exception as exc:
                    app.state.metrics["requests_error"] += 1
                    _record_failed_request(
                        request_id=request_id,
                        started=started,
                        scale=scale,
                        streaming=True,
                        error=exc,
                    )
                    logger.exception("Breeze streaming synthesis failed")
                    if stream_format == "sse":
                        yield sse_event({"type": "error", "message": str(exc)})
                    else:
                        raise
                finally:
                    cancel_event.set()
                    disconnect_watcher.cancel()
                    with suppress(asyncio.CancelledError):
                        await disconnect_watcher
                    if not deferred_finish:
                        finish_request()

            media = "text/event-stream" if stream_format == "sse" else "audio/pcm"
            handoff = True
            return _InferenceStreamingResponse(
                stream_body(),
                finish_stream_background,
                media_type=media,
                headers={
                    **response_headers,
                    "Cache-Control": "no-cache",
                    "X-Sample-Rate": str(sample_rate),
                    "X-Audio-Sample-Rate": str(sample_rate),
                    "X-Sample-Format": "s16le",
                    "X-Request-Id": request_id,
                },
                background=BackgroundTask(finish_stream_background),
            )
        active_runtime = app.state.runtime
        chunks = []
        generated_frames = 0
        finish_reason: str | None = None
        first_audio_at: float | None = None
        internal_timings: dict[str, float] = {}
        remaining_frames = generation.get("max_frames")
        segment_options = generation.copy()
        for segment_index, inputs in enumerate(inputs_by_segment):
            if remaining_frames is not None:
                if remaining_frames <= 0:
                    break
                segment_options["max_frames"] = remaining_frames
            set_all_seeds(seed)
            logger.info(
                "Breeze segment synthesis: request_id=%s segment=%d/%d "
                "clone=%s profile_id=%s cached_ref_codes=%s",
                request_id,
                segment_index + 1,
                len(inputs_by_segment),
                "ref_text" in ref_request,
                ref_request.get("profile_id"),
                "ref_audio_codes" in ref_request,
            )
            for chunk in active_runtime.iter_audio_chunks(
                inputs, request_id=f"{request_id}-{segment_index}", seed=seed, **segment_options
            ):
                if remaining_frames is not None:
                    remaining_frames -= chunk.codec_frames
                generated_frames += getattr(chunk, "codec_frames", 1)
                item = _pcm16(chunk.audio)
                if item:
                    if first_audio_at is None:
                        first_audio_at = time.perf_counter()
                    _collect_chunk_timings(internal_timings, chunk)
                    chunks.append(item)
            finish_reason = _merge_finish_reason(
                finish_reason, getattr(active_runtime, "last_finish_reason", None)
            )
        pcm = b"".join(chunks)
        if not pcm:
            raise RuntimeError("Breeze produced an empty audio response")
        completion = _completion_metadata(
            generated_frames, generation.get("max_frames"), finish_reason
        )
        output, media_type, output_rate = _encode_audio_response(
            pcm, sample_rate, response_format, completion
        )
        _record_successful_request(
            request_id=request_id,
            started=started,
            first_audio_at=first_audio_at,
            pcm_bytes=len(pcm),
            sample_rate=sample_rate,
            scale=scale,
            streaming=False,
            clone="ref_text" in ref_request,
            segments=len(inputs_by_segment),
            chunks=len(chunks),
            generated_frames=generated_frames,
            emitted_events=1,
            first_emission_at=None,
            internal_timings=internal_timings,
        )
        return Response(
            output,
            media_type=media_type,
            headers={
                **response_headers,
                **_response_timing_headers(started, first_audio_at),
                **_completion_headers(completion),
                "X-Sample-Rate": str(output_rate),
                "X-Audio-Sample-Rate": str(output_rate),
                "X-Request-Id": request_id,
            },
        )
    except HTTPException as exc:
        app.state.metrics["requests_error"] += 1
        if "request_id" in locals() and "scale" in locals():
            _record_failed_request(
                request_id=request_id,
                started=started,
                scale=scale,
                streaming=False,
                error=exc,
            )
        raise
    except Exception as exc:
        app.state.metrics["requests_error"] += 1
        if "request_id" in locals() and "scale" in locals():
            _record_failed_request(
                request_id=request_id,
                started=started,
                scale=scale,
                streaming=False,
                error=exc,
            )
        raise HTTPException(500, f"Synthesis failed: {exc}") from exc
    finally:
        if not locals().get("handoff", False):
            finish_request()


@app.post("/v1/audio/speech/continuation")
async def continuation_speech(request: Request):
    values = await read_speech_request(request, app.state.cfg.max_ref_audio_bytes)
    return await _continuation_speech(request, values)


async def _continuation_speech(request: Request, values: dict):
    """Generate one complete text chunk on a retained Breeze causal history."""
    form, response_headers = normalize_speech_fields(values)
    stream_format, stream, response_format, include_timing = _speech_delivery(form)
    upload = form.get("ref_audio")
    if (hasattr(upload, "filename") and upload.filename) or form.get("voice_ref") is not None:
        raise HTTPException(422, "Continuation supports voice design and saved clone profiles only")
    continuation_metrics = app.state.metrics["continuation"]
    if not _request_lock.acquire(blocking=False):
        continuation_metrics["busy_rejections"] += 1
        raise HTTPException(409, "An inference request is already running.")

    started = time.perf_counter()
    finish_guard = threading.Lock()
    lock_held = True
    finished = False
    managed = None
    request_succeeded = False
    failure_status = "failed"
    handoff = False
    pending_cleanup: asyncio.Future[None] | None = None

    def finish_request() -> None:
        nonlocal finished, lock_held
        with finish_guard:
            if finished:
                return
            finished = True
            try:
                if managed is not None and not request_succeeded:
                    try:
                        app.state.continuations.fail_request(managed)
                    except Exception:
                        logger.exception("Breeze continuation failure cleanup failed")
                    try:
                        _record_closed_continuation(managed, failure_status)
                    except Exception:
                        logger.exception("Breeze continuation metrics cleanup failed")
            finally:
                if lock_held:
                    _request_lock.release()
                    lock_held = False

    async def finish_stream_background() -> None:
        if pending_cleanup is not None:
            await pending_cleanup
        finish_request()

    def release_request_lock() -> None:
        nonlocal lock_held
        with finish_guard:
            if lock_held:
                _request_lock.release()
                lock_held = False

    def acquire_stream_lock() -> bool:
        nonlocal lock_held
        with finish_guard:
            if finished or not _request_lock.acquire(blocking=False):
                return False
            lock_held = True
            return True

    try:
        try:
            _ensure_model_loaded(app)
        except Exception as exc:
            logger.exception("Breeze model load failed while serving continuation")
            raise HTTPException(500, f"Model load failed: {exc}") from exc
        generation, sampling_fingerprint = _generation_options(form, app.state.runtime)

        continuation_id = str(form.get("continuation_id") or "").strip()
        if not continuation_id:
            raise HTTPException(422, "continuation_id is required")
        if len(continuation_id) > 128:
            raise HTTPException(422, "continuation_id must be at most 128 characters")
        text = _validate_speakable_text(
            (form.get("input") or "").strip()
        )
        instruction = (form.get("instructions") or "").strip()
        ref_text = form.get("reference_text")
        ref_text = str(ref_text).strip() if ref_text is not None else None
        voice = str(form.get("voice") or "voice-design")
        instruction, scale = _normalise_instruction_for_cfg(
            instruction, form.get("guidance_scale")
        )
        seed = _parse_seed(form.get("seed", 42))
        ref_request, template_name = _profile_request(
            app.state.profiles,
            _mapped_voice(voice),
            ref_text=ref_text,
            instruction=instruction,
        )
        if ref_text and not ref_request.get("profile_id"):
            raise HTTPException(422, "ref_audio is required with ref_text")
        if ref_request.get("ref_audio_path"):
            codes = encode_prompt_audio(
                app.state.audio_tokenizer, Path(ref_request["ref_audio_path"])
            )
            ref_request["ref_audio_codes"] = codes
            ref_request.pop("ref_audio_path", None)
            if ref_request.get("profile_id"):
                app.state.profiles.save_codes(ref_request["profile_id"], codes)

        # Continuation owns the codec runtime. Use its rate for framing and
        # inserted PCM so the boundary bytes match the retained decoder output.
        sample_rate = app.state.continuations.runtime.sample_rate
        fingerprint = ContinuationFingerprint(
            voice_identity=str(ref_request.get("profile_id") or "voice-design"),
            effective_ref_text=ref_request.get("ref_text"),
            reference_code_identity=reference_code_identity(
                ref_request.get("ref_audio_codes")
            ),
            template=template_name,
            instruction=instruction,
            guidance_scale=scale,
            seed=seed,
            cfg_mode="no_cfg" if scale == 1.0 else "single_cfg",
            sample_rate=sample_rate,
            sampling=sampling_fingerprint,
        )
        try:
            operation, restarted = app.state.continuations.classify(
                continuation_id, fingerprint
            )
        except ContinuationBusyError as exc:
            continuation_metrics["busy_rejections"] += 1
            raise HTTPException(409, str(exc)) from exc
        except ContinuationMismatchError as exc:
            continuation_metrics["mismatches"] += 1
            raise HTTPException(409, str(exc)) from exc
        replaced_session = app.state.continuations.session if restarted else None

        estimated_frames = estimate_speech_frames(app.state.tokenizer, text)
        if "max_frames" in generation:
            estimated_frames = min(estimated_frames, generation["max_frames"])
        inputs = None
        if operation == "start":
            initial_request = {
                **ref_request,
                "id": f"continuation-{continuation_id}-0",
                "text": text,
                "instruction": instruction,
                "speaker": "S0",
            }
            inputs = prepare_inputs(
                app.state.tokenizer,
                app.state.audio_tokenizer,
                app.state.model,
                [initial_request],
                get_template(template_name),
                guidance_scale=scale,
                guidance_scale_ref=None,
                guidance_scale_ins=None,
            )
            prompt_tokens = _prompt_token_count(inputs)
            if (
                prompt_tokens + estimated_frames + CONTEXT_SAFETY_FRAMES
                >= MAX_SEQ_LEN
            ):
                raise HTTPException(
                    409, "continuation context limit exceeded for initial chunk"
                )
            managed = app.state.continuations.start(
                continuation_id, fingerprint, inputs
            )
            if replaced_session is not None:
                _record_closed_continuation(replaced_session, "replaced")
            continuation_metrics["sessions_started"] += 1
            if restarted:
                continuation_metrics["fresh_starts"] += 1
        else:
            managed = app.state.continuations.continue_session(continuation_id)

        prepared_text_inputs = None
        if operation == "continue":
            prepared_text_inputs = app.state.continuations.runtime.preflight_continue(
                managed.runtime_state,
                text,
                estimated_audio_frames=estimated_frames,
                context_safety_frames=CONTEXT_SAFETY_FRAMES,
            )

        segment_gap_ms = (
            max(
                0.0,
                float(getattr(app.state.cfg, "continuation_segment_gap_ms", 120.0)),
            )
            if operation == "continue"
            else 0.0
        )
        segment_gap_pcm = _silence_pcm(segment_gap_ms, sample_rate)

        request_id = f"continuation-api-{uuid.uuid4().hex}"
        chunk_index = managed.runtime_state.chunk_index

        def runtime_chunks(cancel_event: threading.Event | None = None):
            if operation == "start":
                return app.state.continuations.runtime.iter_start(
                    managed.runtime_state,
                    inputs,
                    seed=seed,
                    estimated_audio_frames=estimated_frames,
                    context_safety_frames=CONTEXT_SAFETY_FRAMES,
                    cancel_event=cancel_event,
                    **generation,
                )
            return app.state.continuations.runtime.iter_continue(
                managed.runtime_state,
                text,
                estimated_audio_frames=estimated_frames,
                context_safety_frames=CONTEXT_SAFETY_FRAMES,
                cancel_event=cancel_event,
                prepared_text_inputs=prepared_text_inputs,
                **generation,
            )

        def completion_metadata(fallback_frames: int) -> dict[str, str | int]:
            timing = managed.runtime_state.last_timing
            return _completion_metadata(
                int(timing.get("generated_frames", fallback_frames)),
                generation.get("max_frames"),
                timing.get("finish_reason"),
            )

        def record_success(
            *, pcm_bytes: int, first_audio_at: float | None, chunks: int,
            generated_frames: int, emitted_events: int,
            first_emission_at: float | None,
        ) -> None:
            nonlocal request_succeeded
            request_succeeded = True
            wall_ms = (time.perf_counter() - started) * 1000.0
            output_audio_seconds = pcm_bytes / (2 * sample_rate)
            audio_seconds = (pcm_bytes - len(segment_gap_pcm)) / (2 * sample_rate)
            app.state.continuations.finish_request(
                managed,
                audio_seconds=audio_seconds,
                wall_seconds=wall_ms / 1000.0,
            )
            timing = managed.runtime_state.last_timing
            append_ms = float(timing.get("text_encoder_ms", 0.0)) + float(
                timing.get("append_prefill_ms", 0.0)
            )
            if operation == "continue":
                observe(continuation_metrics, "append_text_ms", append_ms)
            continuation_metrics["last_chunk"] = {
                "continuation_id": continuation_id,
                "chunk_index": chunk_index,
                "operation": operation,
                "restarted": restarted,
                "segment_gap_ms": segment_gap_ms,
                "wall_ms": round(wall_ms, 2),
                "ttfa_ms": (
                    round((first_audio_at - started) * 1000.0, 2)
                    if first_audio_at is not None
                    else None
                ),
                "audio_seconds": round(audio_seconds, 4),
                "output_audio_seconds": round(output_audio_seconds, 4),
                "rtf": round(wall_ms / 1000.0 / audio_seconds, 4),
                "chunks": chunks,
                "generated_frames": generated_frames,
                "codec_chunks": chunks,
                "emitted_audio_events": emitted_events,
                "first_emission_ms": (
                    round((first_emission_at - started) * 1000.0, 2)
                    if first_emission_at is not None else None
                ),
                **timing,
            }

        if stream:
            async def stream_body() -> AsyncIterator[bytes]:
                nonlocal failure_status, pending_cleanup
                if not acquire_stream_lock():
                    failure_status = "failed"
                    finish_request()
                    if stream_format == "sse":
                        yield sse_event({"type": "error", "message": "inference busy"})
                    return
                if not app.state.continuations.begin_stream(managed):
                    failure_status = "cancelled"
                    finish_request()
                    return
                pcm_bytes = 0
                generated_chunk_count = 0
                generated_frames = 0
                emitted_events = 0
                first_emission_at: float | None = None
                output = PcmChunks(
                    form.get("stream_frames_per_event"), form.get("stream_chunk_policy", "grow"),
                    form.get("stream_initial_buffer_frames", 0),
                )
                first_audio_at: float | None = None
                gap_prefix = segment_gap_pcm
                cancel_event = threading.Event()
                disconnected = False
                sentinel = object()
                deferred_finish = False

                def finish_after_pending_next(
                    pending_task: asyncio.Task, pending_iterator
                ) -> None:
                    # The response task may be cancelled while the worker
                    # thread is executing next(iterator).  Wait for that
                    # operation via the task callback before touching the
                    # generator or releasing the single-inference lock.
                    if not pending_task.cancelled() and (
                        pending_error := pending_task.exception()
                    ) is not None:
                        logger.debug(
                            "Breeze pending continuation ended with an error: %s",
                            pending_error,
                        )
                    try:
                        pending_iterator.close()
                    except Exception:
                        logger.exception(
                            "Breeze continuation iterator cleanup failed"
                        )
                    finally:
                        try:
                            finish_request()
                        finally:
                            if pending_cleanup is not None and not pending_cleanup.done():
                                pending_cleanup.set_result(None)

                async def watch_disconnect() -> None:
                    nonlocal disconnected, failure_status
                    while not cancel_event.is_set():
                        if await request.is_disconnected():
                            disconnected = True
                            failure_status = "cancelled"
                            cancel_event.set()
                            return
                        await asyncio.sleep(0.05)

                watcher = asyncio.create_task(watch_disconnect())
                iterator = runtime_chunks(cancel_event)
                try:
                    while not cancel_event.is_set():
                        next_chunk = asyncio.create_task(
                            asyncio.to_thread(next, iterator, sentinel)
                        )
                        try:
                            chunk = await asyncio.shield(next_chunk)
                        except asyncio.CancelledError:
                            failure_status = "cancelled"
                            cancel_event.set()
                            if not next_chunk.done():
                                deferred_finish = True
                                pending_cleanup = asyncio.get_running_loop().create_future()
                                next_chunk.add_done_callback(
                                    lambda task, pending_iterator=iterator: finish_after_pending_next(
                                        task, pending_iterator
                                    )
                                )
                            raise
                        if chunk is sentinel or cancel_event.is_set():
                            break
                        generated_frames += getattr(chunk, "codec_frames", 1)
                        item = _pcm16(chunk.audio)
                        if not item:
                            continue
                        if gap_prefix:
                            # Keep padding in the same PCM buffer as the first
                            # generated audio. Consumers may frame each buffer
                            # independently; a standalone silence buffer can
                            # create a boundary artifact.
                            item = gap_prefix + item
                            gap_prefix = b""
                        if first_audio_at is None:
                            first_audio_at = time.perf_counter()
                        pcm_bytes += len(item)
                        for pcm in output.push(item, getattr(chunk, "codec_frames", 1)):
                            emitted_events += 1
                            if first_emission_at is None:
                                first_emission_at = time.perf_counter()
                            yield sse_delta(pcm) if stream_format == "sse" else pcm
                        generated_chunk_count += 1
                        if disconnected:
                            failure_status = "cancelled"
                            return
                    if disconnected:
                        failure_status = "cancelled"
                        return
                    if generated_chunk_count == 0:
                        raise RuntimeError("Breeze produced an empty audio response")
                    for pcm in output.flush():
                        emitted_events += 1
                        if first_emission_at is None:
                            first_emission_at = time.perf_counter()
                        yield sse_delta(pcm) if stream_format == "sse" else pcm
                    if stream_format == "sse":
                        yield sse_done(
                            started, first_audio_at, include_timing,
                            completion_metadata(generated_frames),
                            first_emission_at,
                        )
                    if disconnected:
                        failure_status = "cancelled"
                        return
                    record_success(
                        pcm_bytes=pcm_bytes,
                        first_audio_at=first_audio_at,
                        chunks=generated_chunk_count,
                        generated_frames=generated_frames,
                        emitted_events=emitted_events,
                        first_emission_at=first_emission_at,
                    )
                except Exception as exc:
                    if isinstance(exc, ContinuationContextError):
                        logger.warning("Breeze continuation exhausted context: %s", exc)
                    else:
                        logger.exception("Breeze continuation streaming failed")
                    if stream_format == "sse" and not disconnected:
                        yield sse_event({"type": "error", "message": str(exc)})
                    elif not disconnected:
                        raise
                finally:
                    cancel_event.set()
                    if not deferred_finish:
                        try:
                            iterator.close()
                        except Exception:
                            logger.exception(
                                "Breeze continuation iterator cleanup failed"
                            )
                    watcher.cancel()
                    with suppress(asyncio.CancelledError):
                        await watcher
                    if not deferred_finish:
                        finish_request()

            media = "text/event-stream" if stream_format == "sse" else "audio/pcm"
            release_request_lock()
            handoff = True
            return _InferenceStreamingResponse(
                stream_body(),
                finish_stream_background,
                media_type=media,
                headers={
                    **response_headers,
                    "Cache-Control": "no-cache",
                    "X-Sample-Rate": str(sample_rate),
                    "X-Audio-Sample-Rate": str(sample_rate),
                    "X-Sample-Format": "s16le",
                    "X-Request-Id": request_id,
                    "X-Continuation-Id": continuation_id,
                    "X-Continuation-Chunk-Index": str(chunk_index),
                    "X-Continuation-Restarted": str(restarted).lower(),
                    "X-Continuation-Gap-Ms": str(segment_gap_ms),
                },
                background=BackgroundTask(finish_stream_background),
            )

        generated_chunks = []
        generated_frames = 0
        first_audio_at = None
        for chunk in runtime_chunks():
            generated_frames += getattr(chunk, "codec_frames", 1)
            item = _pcm16(chunk.audio)
            if item:
                if first_audio_at is None:
                    first_audio_at = time.perf_counter()
                generated_chunks.append(item)
        if not generated_chunks:
            raise RuntimeError("Breeze produced an empty audio response")
        chunks = ([segment_gap_pcm] if segment_gap_pcm else []) + generated_chunks
        pcm = b"".join(chunks)
        completion = completion_metadata(generated_frames)
        output, media_type, output_rate = _encode_audio_response(
            pcm, sample_rate, response_format, completion
        )
        record_success(
            pcm_bytes=len(pcm),
            first_audio_at=first_audio_at,
            chunks=len(generated_chunks),
            generated_frames=generated_frames,
            emitted_events=1,
            first_emission_at=None,
        )
        return Response(
            output,
            media_type=media_type,
            headers={
                **response_headers,
                **_response_timing_headers(started, first_audio_at),
                **_completion_headers(completion),
                "X-Sample-Rate": str(output_rate),
                "X-Audio-Sample-Rate": str(output_rate),
                "X-Request-Id": request_id,
                "X-Continuation-Id": continuation_id,
                "X-Continuation-Chunk-Index": str(chunk_index),
                "X-Continuation-Restarted": str(restarted).lower(),
                "X-Continuation-Gap-Ms": str(segment_gap_ms),
            },
        )
    except HTTPException:
        raise
    except ContinuationContextError as exc:
        raise HTTPException(409, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(500, f"Continuation synthesis failed: {exc}") from exc
    finally:
        if not handoff:
            finish_request()


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve Breeze TTS 2")
    parser.add_argument("model", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument(
        "--hybrid-scale-mode",
        choices=sorted(HYBRID_SCALE_MODES),
        default="bf16_compat",
        help="ConvRot scale-value policy for hybrid weights.",
    )
    parser.add_argument(
        "--voice-aliases", default=os.environ.get("BREEZE_VOICE_ALIASES", "{}"),
        help='JSON object mapping OpenAI voice IDs to saved Breeze profile IDs',
    )
    parser.add_argument("--voice-dir", type=Path, default=ApiSettings.voice_dir)
    parser.add_argument("--max-ref-audio-mb", type=int, default=25)
    parser.add_argument("--cors-origins", default=",".join(ApiSettings.cors_origins))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--continuation-ttl-seconds", type=float, default=30.0)
    parser.add_argument("--continuation-segment-gap-ms", type=float, default=120.0)
    parser.add_argument(
        "--continuation-mismatch-policy",
        choices=("reject", "fresh_start"),
        default="reject",
    )
    for flag in (
        "fast-all",
        "fast-text-encoder",
        "fast-backbone-prefill",
        "fast-backbone-decode",
        "fast-depth-decoder",
        "fast-codec",
    ):
        parser.add_argument(
            f"--{flag}",
            action=argparse.BooleanOptionalAction,
            default=None if flag == "fast-all" else False,
        )
    args = parser.parse_args()
    try:
        aliases = json.loads(args.voice_aliases)
        if not isinstance(aliases, dict) or not all(
            key.strip() and isinstance(value, str) and value.strip()
            and key not in {"default", "voice-design"} and not key.startswith("clone:")
            for key, value in aliases.items()
        ):
            raise ValueError
    except ValueError:
        parser.error("--voice-aliases must map non-native names to saved Breeze profiles")
    global _settings
    _settings = ApiSettings(
        model=args.model,
        weights=args.weights,
        hybrid_scale_mode=args.hybrid_scale_mode,
        voice_dir=args.voice_dir,
        voice_aliases=tuple(
            (key, value if value.startswith("clone:") else f"clone:{value}")
            for key, value in aliases.items()
        ),
        max_ref_audio_bytes=args.max_ref_audio_mb * 1024 * 1024,
        cors_origins=tuple(
            x.strip() for x in args.cors_origins.split(",") if x.strip()
        ),
        fast_all=args.fast_all,
        fast_text_encoder=args.fast_text_encoder,
        fast_backbone_prefill=args.fast_backbone_prefill,
        fast_backbone_decode=args.fast_backbone_decode,
        fast_depth_decoder=args.fast_depth_decoder,
        fast_codec=args.fast_codec,
        continuation_ttl_seconds=args.continuation_ttl_seconds,
        continuation_mismatch_policy=args.continuation_mismatch_policy,
        continuation_segment_gap_ms=args.continuation_segment_gap_ms,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
