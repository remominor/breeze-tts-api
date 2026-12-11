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
}
PARAMETERS = {
    "model": {"type": "string", "default": MODEL_ID},
    "input": {"type": "string", "required": True},
    "instructions": {"type": "string"},
    "reference_text": {"type": "string"},
    "guidance_scale": {"type": "number", "default": 1.0},
    "voice": {"type": "string", "default": "voice-design"},
    "seed": {"type": "integer", "default": 42},
    "stream": {"type": "boolean", "default": False},
    "stream_format": {"type": "string", "enum": ["audio", "sse"], "default": "audio"},
    "response_format": {"type": "string", "enum": list(AUDIO_FORMATS), "default": "wav",
                        "sse_default": "pcm", "sse_enum": ["pcm"]},
    "continuation_id": {"type": "string", "max_length": 128},
    "ref_audio": {"type": "file", "multipart_only": True},
    "voice_ref": {"type": "object", "standalone_only": True},
    "include_timing": {"type": "boolean", "default": False},
}


async def read_speech_request(request: Request, max_ref_bytes: int) -> dict:
    if "application/json" not in request.headers.get("content-type", ""):
        return dict(await request.form())
    try:
        if isinstance(request, Request):
            limit = 4 * ((max_ref_bytes + 2) // 3) + 1024 * 1024
            body = bytearray()
            async for chunk in request.stream():
                if len(body) + len(chunk) > limit:
                    raise HTTPException(413, "Speech JSON exceeds the request size limit")
                body.extend(chunk)
            values = json.loads(body)
        else:
            values = await request.json()
    except (ValueError, RecursionError) as exc:
        raise HTTPException(422, "Invalid speech JSON") from exc
    if not isinstance(values, dict):
        raise HTTPException(422, "Speech request must be an object")
    if "ref_audio" in values:
        raise HTTPException(422, "Use voice_ref for inline JSON reference audio")
    return values


def normalize_speech_fields(values: dict) -> tuple[dict, dict[str, str]]:
    values = values.copy()
    for field, aliases in ALIASES.items():
        for alias in aliases:
            if alias not in values:
                continue
            value = values.pop(alias)
            if values.get(field) is not None and value is not None and values[field] != value:
                raise HTTPException(422, f"Conflicting values for {field} and {alias}")
            if values.get(field) is None:
                values[field] = value

    unknown = sorted(values.keys() - PARAMETERS.keys())
    headers = {"X-Breeze-Unknown-Fields": json.dumps(unknown)} if unknown else {}
    for field, spec in PARAMETERS.items():
        value = values.get(field)
        if value is not None and spec["type"] == "string" and not isinstance(value, str):
            raise HTTPException(422, f"{field} must be a string")
    model = values.get("model")
    if model is not None and model != MODEL_ID and model not in MODEL_ALIASES:
        raise HTTPException(404, f"Model '{model}' not found")
    seed = values.get("seed")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, (int, str))):
        raise HTTPException(422, "seed must be an integer")
    scale = values.get("guidance_scale")
    if scale is not None:
        try:
            if isinstance(scale, bool) or not math.isfinite(float(scale)):
                raise ValueError
        except (ValueError, TypeError, OverflowError) as exc:
            raise HTTPException(422, "guidance_scale must be a finite number") from exc
    return values, headers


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


def sse_done(started: float, first_audio_at: float | None, include_timing: bool) -> bytes:
    # Breeze exposes no OpenAI-equivalent output token count.
    event = {"type": "speech.audio.done", "usage": {
        "input_tokens": 0, "output_tokens": 0, "total_tokens": 0,
    }}
    if include_timing:
        event["timing"] = timing(started, first_audio_at)
    return sse_event(event) + b"data: [DONE]\n\n"


def timing(started: float, first_audio_at: float | None) -> dict:
    return {
        "first_audio_ms": round((first_audio_at - started) * 1000, 2)
        if first_audio_at is not None else None,
        "total_ms": round((time.perf_counter() - started) * 1000, 2),
    }
