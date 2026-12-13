"""HTTP request and event contract shared by Breeze speech routes."""

import base64
import binascii
import json
import math
import time

from fastapi import HTTPException, Request

MODEL_ID = "breeze-tts-2"
MODEL_ALIASES = {"gpt-4o-mini-tts": MODEL_ID}
AUDIO_FORMATS = ("wav", "pcm", "mp3", "opus", "aac", "b64_json")
ALIASES = {
    "input": ("text",),
    "instructions": ("instruction", "instruct"),
    "reference_text": ("ref_text",),
    "guidance_scale": ("cfg_scale",),
    "max_tokens": ("max_frames",),
}
MAX_GENERATION_FRAMES = 1500
SAMPLING_PARAMETERS = {
    "temperature": {"type": "number", "exclusive_minimum": 0, "maximum": 10, "default": 0.9},
    "top_k": {"type": "integer", "minimum": 0, "maximum": 1024, "default": 50},
    "top_p": {"type": "number", "exclusive_minimum": 0, "maximum": 1, "default": 1.0},
    "depth_temperature": {"type": "number", "exclusive_minimum": 0, "maximum": 10, "default": 0.9},
    "depth_top_k": {"type": "integer", "minimum": 1, "maximum": 1024, "default": 50},
    "depth_top_p": {"type": "number", "exclusive_minimum": 0, "maximum": 1, "default": 1.0},
    "repetition_penalty": {"type": "number", "exclusive_minimum": 0, "maximum": 10, "default": 1.1},
}
GENERATION_PARAMETERS = {
    **SAMPLING_PARAMETERS,
    "max_tokens": {"type": "integer", "minimum": 1, "maximum": MAX_GENERATION_FRAMES,
                   "unit": "acoustic_frames"},
    "stream_frames_per_event": {"type": "integer", "minimum": 1, "maximum": 128,
                                "streaming_only": True},
    "stream_chunk_policy": {"type": "string", "enum": ["fixed", "grow"],
                            "default": "grow", "streaming_only": True},
    "stream_initial_buffer_frames": {"type": "integer", "minimum": 0, "maximum": 128,
                                     "default": 0, "streaming_only": True},
}
NESTED_OPTIONS = set(GENERATION_PARAMETERS) | {
    "guidance_scale", "seed", "instructions", "reference_text",
}
PARAMETERS = {
    **GENERATION_PARAMETERS,
    "model": {"type": "string", "default": MODEL_ID},
    "input": {"type": "string", "required": True},
    "instructions": {"type": "string"},
    "reference_text": {"type": "string"},
    "guidance_scale": {"type": "number", "default": 1.0,
                       "instruction_default": 4.0,
                       "description": "Defaults to 4 with a meaningful instruction, otherwise 1."},
    "voice": {"type": "string", "default": "voice-design"},
    "seed": {"type": "integer", "default": 42, "minimum": 0, "maximum": 2**32 - 1},
    "stream": {"type": "boolean", "default": False},
    "stream_format": {"type": "string", "enum": ["audio", "sse"], "default": "audio"},
    "response_format": {"type": "string", "enum": list(AUDIO_FORMATS), "default": "wav",
                        "stream_default": "pcm", "sse_default": "pcm", "sse_enum": ["pcm"]},
    "continuation_id": {"type": "string", "max_length": 128},
    "ref_audio": {"type": "file", "multipart_only": True},
    "voice_ref": {"type": "object", "standalone_only": True},
    "include_timing": {"type": "boolean", "default": False},
    "strict_fields": {"type": "boolean", "default": False},
    "options": {"type": "object", "fields": sorted(NESTED_OPTIONS),
                "top_level_precedence": True},
}


async def read_speech_request(request: Request, max_ref_bytes: int) -> dict:
    if "application/json" not in request.headers.get("content-type", ""):
        values = dict(await request.form())
        if "voice_ref" in values:
            raise HTTPException(422, "voice_ref requires a JSON request")
        if "ref_audio" in values and not hasattr(values["ref_audio"], "read"):
            raise HTTPException(422, "ref_audio must be a multipart file")
        return values
    try:
        limit = 4 * ((max_ref_bytes + 2) // 3) + 1024 * 1024
        body = bytearray()
        async for chunk in request.stream():
            if len(body) + len(chunk) > limit:
                raise HTTPException(413, "Speech JSON exceeds the request size limit")
            body.extend(chunk)
        values = json.loads(body)
    except (ValueError, RecursionError) as exc:
        raise HTTPException(422, "Invalid speech JSON") from exc
    if not isinstance(values, dict):
        raise HTTPException(422, "Speech request must be an object")
    if "ref_audio" in values:
        raise HTTPException(422, "Use voice_ref for inline JSON reference audio")
    return values


def _normalize_aliases(values: dict, allowed: set[str] | None = None) -> dict:
    values = values.copy()
    for field, aliases in ALIASES.items():
        if allowed is not None and field not in allowed:
            continue
        for alias in aliases:
            if alias not in values:
                continue
            value = values.pop(alias)
            if values.get(field) is not None and value is not None and values[field] != value:
                raise HTTPException(422, f"Conflicting values for {field} and {alias}")
            if values.get(field) is None:
                values[field] = value
    return values


def _strict_enabled(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in {"true", "1", "yes", "on"}:
        return True
    if isinstance(value, str) and value.strip().lower() in {"false", "0", "no", "off"}:
        return False
    if value in (0, 1):
        return bool(value)
    raise HTTPException(422, "strict_fields must be a boolean")


def normalize_speech_fields(values: dict) -> tuple[dict, dict[str, str]]:
    values = _normalize_aliases(values)
    nested = values.pop("options", None)
    if isinstance(nested, str):
        try:
            nested = json.loads(nested)
        except (ValueError, RecursionError) as exc:
            raise HTTPException(422, "options must be a JSON object") from exc
    if nested is not None and not isinstance(nested, dict):
        raise HTTPException(422, "options must be an object")
    nested = _normalize_aliases(nested or {}, NESTED_OPTIONS)
    strict = _strict_enabled(values.get("strict_fields", False))
    values["strict_fields"] = strict
    nested_unknown = sorted(key for key in nested if key not in NESTED_OPTIONS)
    for key in NESTED_OPTIONS:
        if key in nested and key not in values:
            values[key] = nested[key]

    unknown = sorted(values.keys() - PARAMETERS.keys()) + [
        f"options.{key}" for key in nested_unknown
    ]
    unknown.sort()
    if unknown and strict:
        raise HTTPException(422, f"Unknown speech fields: {', '.join(unknown)}")
    headers = {"X-Breeze-Unknown-Fields": json.dumps(unknown)} if unknown else {}
    for field in values.keys() - PARAMETERS.keys():
        del values[field]
    for field, spec in PARAMETERS.items():
        value = values.get(field)
        if value is not None and spec["type"] == "string" and not isinstance(value, str):
            raise HTTPException(422, f"{field} must be a string")
    model = values.get("model")
    if model is not None and model != MODEL_ID and model not in MODEL_ALIASES:
        raise HTTPException(404, f"Model '{model}' not found")
    seed = values.get("seed")
    if seed is not None:
        try:
            if isinstance(seed, bool) or not isinstance(seed, (int, str)):
                raise TypeError
            seed = int(seed)
            if not 0 <= seed <= 2**32 - 1:
                raise ValueError
        except (TypeError, ValueError) as exc:
            raise HTTPException(422, "seed must be an integer from 0 to 4294967295") from exc
        values["seed"] = seed
    scale = values.get("guidance_scale")
    if scale is not None:
        try:
            if isinstance(scale, bool) or not math.isfinite(float(scale)):
                raise ValueError
        except (ValueError, TypeError, OverflowError) as exc:
            raise HTTPException(422, "guidance_scale must be a finite number") from exc
    for field, spec in GENERATION_PARAMETERS.items():
        value = values.get(field)
        if value is None:
            values.pop(field, None)
            continue
        try:
            if spec["type"] == "integer":
                if isinstance(value, bool) or not isinstance(value, (int, str)):
                    raise ValueError
                value = int(value)
            elif spec["type"] == "number":
                if isinstance(value, bool):
                    raise ValueError
                value = float(value)
            if "enum" in spec and value not in spec["enum"]:
                raise ValueError
            if "maximum" in spec and not math.isfinite(value):
                raise ValueError
            if "maximum" in spec and value > spec["maximum"]:
                raise ValueError
            if "minimum" in spec and value < spec["minimum"]:
                raise ValueError
            if "exclusive_minimum" in spec and value <= spec["exclusive_minimum"]:
                raise ValueError
        except (TypeError, ValueError, OverflowError) as exc:
            raise HTTPException(422, f"Invalid {field}; see model parameter limits") from exc
        values[field] = value
    return values, headers


class PcmChunks:
    """Optionally buffer the first write, then combine later codec chunks."""

    def __init__(self, frame_limit: int | None, policy: str,
                 initial_buffer_frames: int = 0) -> None:
        self.frame_limit = frame_limit or 0
        self.target = min(self.frame_limit, 2) if policy == "grow" else self.frame_limit
        self.initial_buffer_frames = initial_buffer_frames
        self._pending = bytearray()
        self._frames = 0
        self._sent_first = False

    def push(self, pcm: bytes, frames: int) -> tuple[bytes, ...]:
        if not self._sent_first and self.initial_buffer_frames:
            self._pending.extend(pcm)
            self._frames += frames
            if self._frames < self.initial_buffer_frames:
                return ()
            self._sent_first = True
            return self.flush()
        if not self.target or not self._sent_first:
            self._sent_first = True
            return (pcm,)
        ready = self.flush() if self._frames + frames > self.target else ()
        self._pending.extend(pcm)
        self._frames += frames
        return ready + (self.flush() if self._frames >= self.target else ())

    def flush(self) -> tuple[bytes, ...]:
        if not self._pending:
            return ()
        ready = bytes(self._pending)
        self._pending.clear()
        self._frames = 0
        self.target = min(self.frame_limit, self.target * 2)
        return (ready,)


def decode_voice_ref(value: object, limit: int) -> bytes:
    if (
        not isinstance(value, dict)
        or set(value) != {"type", "data"}
        or value["type"] != "base64"
        or not isinstance(value["data"], str)
    ):
        raise HTTPException(422, "voice_ref must contain type='base64' and a data string")
    data = value["data"]
    if len(data) > 4 * ((limit + 2) // 3):
        raise HTTPException(413, "Reference audio exceeds the upload size limit")
    try:
        decoded = base64.b64decode(data, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise HTTPException(422, "voice_ref.data must be valid Base64") from exc
    if len(decoded) > limit:
        raise HTTPException(413, "Reference audio exceeds the upload size limit")
    if not decoded:
        raise HTTPException(422, "voice_ref.data must contain audio")
    return decoded


def sse_event(event: dict) -> bytes:
    return f"data: {json.dumps(event, separators=(',', ':'))}\n\n".encode()


def sse_delta(pcm: bytes) -> bytes:
    return sse_event({"type": "speech.audio.delta", "audio": base64.b64encode(pcm).decode()})


def sse_done(
    started: float, first_audio_at: float | None, include_timing: bool,
    completion: dict[str, str | int] | None = None,
    first_emission_at: float | None = None,
) -> bytes:
    # Breeze exposes no OpenAI-equivalent output token count.
    event = {"type": "speech.audio.done", "usage": {
        "input_tokens": 0, "output_tokens": 0, "total_tokens": 0,
    }}
    if completion:
        event.update(completion)
    if include_timing:
        event["timing"] = timing(started, first_audio_at)
        event["timing"]["first_emission_ms"] = (
            round((first_emission_at - started) * 1000, 2)
            if first_emission_at is not None else None
        )
    return sse_event(event) + b"data: [DONE]\n\n"


def timing(started: float, first_audio_at: float | None) -> dict:
    return {
        "first_audio_ms": round((first_audio_at - started) * 1000, 2)
        if first_audio_at is not None else None,
        "total_ms": round((time.perf_counter() - started) * 1000, 2),
    }
