# Breeze TTS API

An OpenAI-shaped, single-GPU HTTP server for Breeze TTS 2. This project adapts
the upstream inference code for API serving and uses the ConvRot INT8 hybrid
checkpoint from the ComfyUI ecosystem to reduce VRAM use.

It supports voice design, reference voice cloning/direction, streaming PCM or
SSE audio, persistent voice profiles, long-text splitting, CUDA-graph fast
paths, and explicit GPU model load/unload controls.

> [!IMPORTANT]
> The server code is Apache-2.0. Breeze model weights, derivative checkpoints,
> and generated outputs are governed by the BreezeBlue research/non-commercial
> license in [MODEL_LICENSE](MODEL_LICENSE). Obtain all necessary rights and
> consent before using reference audio or cloning a voice.

## Highlights

- `POST /v1/audio/speech` for voice design, cloning, and direction.
- Experimental stateful continuation across complete client-chunked requests.
- Hybrid INT8 ConvRot backbone/text encoder with BF16 depth decoder.
- Lean service loader omits the checkpoint's unused legacy Mimi codec and
  fallback text embedding, saving roughly 1.2 GiB of model VRAM.
- Automatic download of missing default model assets from
  [`drbaph/Breeze-TTS-2-comfyui`](https://huggingface.co/drbaph/Breeze-TTS-2-comfyui).
- 24 kHz mono PCM streaming or SSE audio chunks.
- Persistent profiles and cached reference audio codes.
- Explicit GPU model lifecycle: load on demand and fully release VRAM on unload.
- Swagger UI at `http://HOST:7860/docs`.

## Requirements

- Linux, NVIDIA CUDA GPU, and a compatible NVIDIA driver.
- An 8 GB NVIDIA GPU is the practical target for the default hybrid fast
  configuration. Exact usage varies by GPU, driver, and enabled graph stages.
- Python 3.12 is used by the Docker image. A local install needs compatible
  CUDA PyTorch, compiler tooling, and Python dependencies.
- Internet access on the first default-model load, unless files are present.

## Model files and automatic download

All model assets are stored together:

```text
models/Breeze-TTS-2/
├── Breeze-TTS-2-int8-hybrid.safetensors
├── config.json
├── tokenizer.json
├── tokenizer_config.json
├── special_tokens_map.json
└── audio_tokenizer/
    ├── config.json
    ├── model.safetensors
    └── preprocessor_config.json
```

When the default `Breeze-TTS-2-int8-hybrid.safetensors` is selected, missing
files are downloaded automatically. This includes the Qwen audio-tokenizer
codec needed to encode reference audio and decode generated speech. The
`qwen-tts` Python package is installed as a runtime dependency.

Automatic download does not apply to custom `--weights` or
`BREEZE_WEIGHTS_PATH` values; provide all custom-checkpoint assets yourself.

## Local deployment

Install a CUDA PyTorch build appropriate for your host, then install project
dependencies. The Dockerfile is the tested CUDA 12.8 configuration.

```bash
git clone https://github.com/remominor/breeze-tts-api.git
cd breeze-tts-api
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Start the API. The first launch downloads missing default assets to
`models/Breeze-TTS-2/`.

```bash
python -m breeze_infer.api \
  models/Breeze-TTS-2 \
  --weights models/Breeze-TTS-2/Breeze-TTS-2-int8-hybrid.safetensors \
  --host 0.0.0.0 --port 7860 \
  --fast-backbone-decode --fast-depth-decoder --fast-codec
```

Useful URLs:

- `http://127.0.0.1:7860/` — built-in speech WebUI
- `http://127.0.0.1:7860/docs` — interactive API documentation
- `http://127.0.0.1:7860/health` — readiness and model state
- `http://127.0.0.1:7860/metrics` — process/request metrics

If the initial load fails, such as after a CUDA OOM, the API stays running in
an unloaded `503` state. Free VRAM and retry `POST /v1/model/load` (or its
`POST /internal/model/load` alias), or send a
GPU-using request; a failed retry returns HTTP 500.

## Docker and Compose deployment

Docker is recommended: the image pins and verifies its CUDA, PyTorch,
FlashAttention, and `comfy-kitchen` setup.

```bash
docker compose up -d --build
docker compose logs -f breeze-tts-api
```

Compose persists these host paths:

```text
./models  -> /models        # writable: first-run model download persists here
./voices  -> /data/profiles # voice profiles and cached reference codes
./cache   -> /cache         # Hugging Face, Triton, and TorchInductor caches
```

For Unraid or another managed host:

```bash
BREEZE_MODELS_HOST_PATH=/mnt/user/appdata/breeze-tts/models \
BREEZE_PROFILES_HOST_PATH=/mnt/user/appdata/breeze-tts/profiles \
BREEZE_CACHE_HOST_PATH=/mnt/user/appdata/breeze-tts/cache \
docker compose up -d --build
```

Common overrides:

```text
BREEZE_HOST_PORT=7860
BREEZE_MODEL_DIR=/models/Breeze-TTS-2
BREEZE_WEIGHTS_FILE=Breeze-TTS-2-int8-hybrid.safetensors
BREEZE_WEIGHTS_PATH=/models/custom.safetensors  # custom: no auto-download
BREEZE_HYBRID_SCALE_MODE=bf16_compat            # production hybrid policy
BREEZE_PROFILE_DIR=/data/profiles
BREEZE_STT_BASE_URL=http://host.docker.internal:5092/v1
BREEZE_STT_API_KEY=optional-secret
NVIDIA_VISIBLE_DEVICES=0
```

The model mount must be writable when automatic download is enabled.

### Built-in WebUI and transcription

Open `http://<docker-host>:7860/` for voice upload and management, reference
audio transcription, speech generation with live playback and WAV download,
and model load/unload controls with GPU memory status. The WebUI uses the
same server for TTS. The model loads automatically at startup; speech requests
and voice uploads with **Preload voice cache** can also load it after an unload.

Set `BREEZE_STT_BASE_URL` to the default external OpenAI-compatible STT root
or `/v1` URL. This address must be reachable **from inside the TTS container**.
For another Compose service, use its service name and container port; for a
host service, use a reachable host address such as `host.docker.internal` when
that hostname is configured. The STT URL can also be changed in the WebUI.
The optional `BREEZE_STT_API_KEY` is used only for the configured default URL
and is never returned to the browser. A key entered in the WebUI applies to
that transcription request only and is not saved. The browser keeps up to 20
recent STT URLs, but no keys.

Transcription sends only the selected reference file to the STT server. It
uses the first model advertised by `/v1/models`, or `whisper-1` if discovery
fails, and fills the reference transcript from `/v1/audio/transcriptions`.

For the bundled ConvRot hybrid checkpoint, production explicitly pins
`BREEZE_HYBRID_SCALE_MODE=bf16_compat`. It retains FP32 scale buffers required
by the INT8 kernel while using BF16-rounded scale values for
continuation-quality compatibility. Use `exact_fp32` only for controlled
numerical evaluation; it can select different autoregressive audio trajectories
without changing the hybrid VRAM footprint. See
[`docs/hybrid-continuation-quality.md`](docs/hybrid-continuation-quality.md).

## API examples

### Voice design

```bash
curl -X POST http://127.0.0.1:7860/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{
    "input": "Welcome aboard. Your journey begins now.",
    "instructions": "A warm, calm narrator with a clear, thoughtful delivery.",
    "guidance_scale": 4,
    "seed": 42,
    "response_format": "wav"
  }' --output voice-design.wav
```

`guidance_scale=1` uses the conditional branch only. With a meaningful
instruction, values other than 1 use the guided conditional/unconditional
path. Instructions containing no alphabetic character are treated as empty;
plain and clone requests always fall back to CFG 1 because those templates do
not have an unconditional branch. The fast profile prewarms both shapes.

### Voice clone or direction

Reference audio requires its exact transcript. Add an instruction and CFG 4 to
direct the cloned delivery.

```bash
curl -X POST http://127.0.0.1:7860/v1/audio/speech \
  -F 'ref_audio=@reference.wav' \
  -F 'ref_text=This is the exact transcript of the reference audio.' \
  -F 'text=We need to discuss what happened last night.' \
  -F 'instruction=Speak slowly with a restrained, serious tone.' \
  -F 'cfg_scale=4' -F 'seed=42' -F 'response_format=wav' \
  --output directed-clone.wav
```

Use `stream=true` for raw PCM streaming. The `X-Sample-Rate` and
`X-Sample-Format` headers describe the output.

#### Speech SSE migration in v2.0.0

Request `stream_format: "sse"` on the existing speech, clone, and continuation
routes. SSE defaults to raw signed 16-bit little-endian PCM. You can also send
`response_format: "pcm"`. An explicit non-PCM format returns HTTP 422 for SSE.

```text
data: {"type":"speech.audio.delta","audio":"<base64 PCM>"}

data: {"type":"speech.audio.done","usage":{"input_tokens":0,"output_tokens":0,"total_tokens":0},"finish_reason":"eos","generated_frames":42}

data: [DONE]
```

Replace readers of `audio.chunk.data` and the `final` flag with a reader for
`speech.audio.delta.audio` and a separate `speech.audio.done` event. Decode
the deltas in order, using the response headers for the sample rate and sample
format. Build a WAV container after the stream if needed. A stream that sends
an error or closes before `speech.audio.done` is incomplete. Breeze does not
report OpenAI-equivalent token usage and returns zero in those fields.

Add `include_timing: true` to include Breeze timing in the successful SSE
completion event. The `first_audio_ms` and `total_ms` values measure time on
the server. Completed audio responses expose timing in `Server-Timing`.
The SSE completion event always includes `finish_reason` (`eos`, `length`, or
`context_limit`)
and `generated_frames`. Completed binary audio includes the same values in
`X-Breeze-Finish-Reason` and `X-Breeze-Generated-Frames`; `b64_json` includes
them as JSON fields. Raw PCM streams carry audio bytes only.
With `include_timing: true`, SSE includes both `first_audio_ms` (first generated
audio) and `first_emission_ms` (first audio event sent after optional buffering).

#### Request options and Base64 audio

Use `GET /v1/models?include_params=true` to discover accepted request fields,
aliases, formats, and limits. Breeze accepts `breeze-tts-2` and the model alias
`gpt-4o-mini-tts`. Map OpenAI voice IDs to installed Breeze voice profiles with
`--voice-aliases '{"alloy":"clone:sky"}'` or the `BREEZE_VOICE_ALIASES`
environment variable. Alias names cannot replace native voices or saved
profile names. Existing request aliases remain available, and `instruct` is
an alias for `instructions`. Conflicting values for a field and its alias
return HTTP 422. Unknown fields are ignored during the transition and listed
as a JSON array in the `X-Breeze-Unknown-Fields` response header.
Set `strict_fields: true` in the request body to reject unknown top-level or
nested fields with HTTP 422. Generation settings may be grouped under
`options`; a top-level value takes precedence over the same nested value.
Nested `instruct`/`instruction` and `ref_text` aliases are accepted.
The discovery response reports separate SHA-256 digests for selected model
weights, model configuration, and audio tokenizer contents, plus effective
runtime settings when a model is loaded. `/metrics` reports how long identity
hashing added to model load.

For a complete response, `response_format` accepts `wav` (default), `pcm`,
`mp3`, `opus`, `aac`, and `b64_json`. The JSON result has an `audio` field
containing a Base64 WAV and a `format` field set to `wav`. For standalone
cloning with a JSON request, pass
`"voice_ref": {"type": "base64", "data": "<base64 audio>"}` and
`"reference_text": "<reference transcript>"`.
Inline audio uses the configured reference upload limit. Continuation accepts
voice design and saved voice profiles.

MP3 is returned as `audio/mpeg`, Opus in an Ogg container as `audio/ogg`, and
ADTS AAC as `audio/aac`. The compressed formats require `ffmpeg` with the
corresponding encoders, which the Docker image includes. Opus output is
48 kHz, while the other formats use the model's sample rate.

#### Generation and streaming controls

Set `temperature`, `top_k`, `top_p`, or `repetition_penalty` to tune backbone
sampling. Use `depth_temperature`, `depth_top_k`, and `depth_top_p` to tune
the depth decoder separately. Omitted options retain the server's existing
sampling defaults. See model parameter discovery for bounds.

Set `max_tokens` (alias `max_frames`) to cap new acoustic frames. A standalone
request shares one budget across all text segments. Each continuation append
gets a fresh budget. Sampling settings are part of the continuation identity,
so changes follow the configured continuation mismatch policy. Frame budgets
and HTTP chunk sizes can change per append.

For SSE or raw streaming, `stream_frames_per_event` sets the target audio chunk
size in generated frames. Set `stream_chunk_policy` to `fixed` for a constant
target or `grow` to start with smaller chunks and increase to the target.
The first codec chunk is sent immediately by default. Set
`stream_initial_buffer_frames` to buffer only the first event until at least
that many generated frames are available. Breeze combines later codec chunks
without splitting them or changing the PCM samples. One codec chunk can exceed
the target if it already contains several frames.
`/metrics` reports generated frames, codec chunks, and emitted audio events
separately, including the last request's first emission time.

Native Breeze generation accepts a supplied `audio_tokenizer` for audio output.
It applies repetition penalty to generated audio tokens and rejects unsupported
N-gram blocking. Code-only generation does not require an audio decoder.

### Experimental stateful continuation

Pass `continuation_id` to `POST /v1/audio/speech` to keep the Breeze backbone,
CFG, RNG, repetition, and streaming-codec state between complete HTTP
requests. `POST /v1/audio/speech/continuation` is an equivalent explicit alias.
The client still decides sentence/clause boundaries and sends only one request
at a time; the server does not accept streamed text and does not queue
inference.

Send a client-generated `continuation_id` with every chunk. The first request
for an ID starts a trajectory and later requests with the same effective
voice, instruction, guidance scale, and seed append text to it. No start/end
action is needed:

```bash
for text in \
  "I think that's probably the best approach." \
  "There is one thing we should test first." \
  "After that, we should know whether it is worth pursuing."
do
  curl -sS http://127.0.0.1:7860/v1/audio/speech \
    -H 'Content-Type: application/json' \
    -d "$(jq -n --arg text "$text" '{
      input: $text,
      voice: "clone:sky",
      instructions: "Warm, conversational and engaged.",
      guidance_scale: 4,
      seed: 42,
      continuation_id: "assistant-response-123",
      stream: true,
      response_format: "pcm"
    }')" >> response.pcm
done
```

A different continuation ID or a normal speech request replaces idle retained
state. A request arriving during GPU work receives `409` and is never queued.
The default 30-second idle TTL also releases abandoned state. Same-ID
configuration mismatches return `409`; set
`BREEZE_CONTINUATION_MISMATCH_POLICY=fresh_start` to replace instead. The
experimental endpoint supports saved clone profiles and voice design, but not
one-off multipart reference uploads.

Follow-up responses begin with 120 ms of PCM silence to keep sentence
transitions from sounding crowded without changing retained model or codec
state. Set `BREEZE_CONTINUATION_SEGMENT_GAP_MS` to tune the gap, or `0` to
disable it.

Repetition-penalty history resets at each submitted text segment; the retained
backbone KV, RNG progression, and codec state remain continuous.

### GPU model lifecycle

```bash
curl -X POST http://127.0.0.1:7860/v1/model/unload
curl -X POST http://127.0.0.1:7860/v1/model/load
# Equivalent internal endpoints:
curl -X POST http://127.0.0.1:7860/internal/model/unload
curl -X POST http://127.0.0.1:7860/internal/model/load
```

Only GPU-using requests auto-load: speech synthesis and voice upload with
`preload=true`. Health, metrics, model metadata, and voice/profile CRUD remain
available while unloaded. A successful unload briefly restarts the API process
after sending its response. This process boundary releases the CUDA context and
driver-owned VRAM that PyTorch cannot return from a live process; service
metrics and uptime restart with it. A repeated unload while already unloaded
does not restart the process.

Run the host-visible VRAM regression check on a GPU machine with production
flags after lifecycle changes:

```bash
uv run python scripts/test_model_lifecycle_gpu.py \
  models/Breeze-TTS-2 \
  --weights models/Breeze-TTS-2/Breeze-TTS-2-int8-hybrid.safetensors \
  --cycles 3 -- \
  --hybrid-scale-mode bf16_compat \
  --fast-backbone-decode --fast-depth-decoder --fast-codec
```

### Metrics and benchmarking

`GET /metrics` retains the original flat request counters and also reports
structured `process`, `cuda`, `model_lifecycle`, `inference`, and
`last_request` data. CUDA data includes PyTorch allocator figures and, when
NVML is available, nvidia-smi-style memory attributed to this server process.
Reading metrics while unloaded does not load the model or create a CUDA
context.

When CUDA has been initialized, `GET /health` also reports the active device
and PyTorch allocator usage as `device`, `vram_allocated_mb`, and
`vram_reserved_mb` (whole MiB). These fields are omitted before CUDA is
initialized or when it is unavailable.

Compare the prewarmed CFG paths against a running server:

```bash
python scripts/benchmark_api.py --guidance-scale 1 --runs 3 \
  --output benchmark-cfg1.json
python scripts/benchmark_api.py --guidance-scale 4 \
  --instruction "Speak clearly and naturally." --runs 3 \
  --output benchmark-cfg4.json
```

Include an unload/reload measurement with `--reload-before-first`. Benchmark
JSON records the request, client timing, server timing, generated duration,
RTF, process/GPU snapshot, and model lifecycle timing. Keep prompts, seed,
fast flags, model checkpoint, GPU, and driver identical when comparing runs.

Capture a seed sweep and compare identical codec codes through full, eager
streaming, and CUDA-graph streaming decode paths:

```bash
python scripts/diagnose_startup_audio.py \
  --label dtype-preserving-loader --seed-start 42 --seed-count 20
```

The diagnostic writes complete WAVs, first-200-ms clips, initial codec frames,
and a JSON report below `outputs/startup-audio/<label>/`. Supply matching
`--ref-audio` and `--ref-text` arguments to diagnose voice cloning.

## Profiles and endpoint summary

`POST /upload_voice` or `POST /v1/upload_voice` saves a named profile. Its
default `preload=true` encodes reference audio immediately; set `preload=false`
to save it without loading the model.

| Endpoint | Purpose |
| --- | --- |
| `GET /health` | Readiness and model state |
| `GET /` | Built-in WebUI |
| `GET /webui/config` | Public WebUI defaults (no secrets) |
| `POST /webui/transcribe` | Relay a reference file to external STT |
| `GET /docs` | Swagger UI |
| `POST /v1/audio/speech` | Design, clone, or direct speech |
| `POST /v1/audio/speech/continuation` | Append a complete text chunk to retained generation state |
| `POST /v1/model/load` | Load the model onto GPU |
| `POST /v1/model/unload` | Release model and CUDA-graph memory |
| `POST /internal/model/load` | Alias for `/v1/model/load` |
| `POST /internal/model/unload` | Alias for `/v1/model/unload` |
| `GET /v1/audio/voices` | List built-in and saved voices |
| `POST /v1/upload_voice` | Create a reusable voice profile |

`GET /v1/audio/voices` returns the voice objects under both `data` (the
OpenAI-style list field) and `voices` (for clients such as llama-swap's Speech
UI). The two arrays contain identical entries.

## Fast inference switches

The Docker entrypoint enables fast backbone decode, depth decoder, and codec
stages. Local deployments can opt in individually or use `--fast-all` when
there is enough VRAM:

```text
--fast-text-encoder
--fast-backbone-prefill
--fast-backbone-decode
--fast-depth-decoder
--fast-codec
--fast-all
```

Fast modes warm CUDA graphs before serving and are single-concurrency by
design. Use eager stages when debugging or conserving VRAM.

### Intentional context budget

The server deliberately keeps `MAX_SEQ_LEN=2048`. Reducing it saves static
backbone KV-cache VRAM, but testing showed that the resulting sentence
splitting harms voice and delivery consistency: Breeze performs best when a
long passage is generated in one streaming session with unchanged conditioning.
Keep the 2048-token budget for quality unless a deployment explicitly accepts
that trade-off. The lean loader above should be exhausted before lowering this
limit.

## Development

```bash
uv run --offline python -m pytest -q tests
uv run --offline python -m ruff check breeze_infer models tests infer.py
```

Do not commit checkpoints, voice profiles, or generated audio containing user
data.

## License and responsible use

Source code is [Apache License 2.0](LICENSE). Model materials, checkpoints,
derivatives, and self-hosted outputs are governed by [MODEL_LICENSE](MODEL_LICENSE),
including its research/non-commercial terms. You are responsible for legal
compliance and permission to use all reference voices and audio inputs.
