import test from 'node:test';
import assert from 'node:assert/strict';
import { buildSpeechPayload, pcmToWav, wavToPcm, parseSseBlock, readSpeechStream } from '../breeze_infer/webui_assets/webui.mjs';

test('generation payload preserves Gradio request controls', () => {
  const payload = buildSpeechPayload({ model: 'breeze-tts-2', voice: 'voice-a', text: 'Hello there', instructions: 'Speak warmly', guidanceScale: '4', seed: '42', requestMode: 'streaming', streamFormat: 'sse' });
  assert.deepEqual(payload, { model: 'breeze-tts-2', voice: 'voice-a', input: 'Hello there', response_format: 'pcm', stream: true, instructions: 'Speak warmly', guidance_scale: 4, seed: 42, stream_format: 'sse' });
  const completed = buildSpeechPayload({ model: 'breeze-tts-2', text: 'Hello', requestMode: 'non-streaming', streamFormat: 'sse' });
  assert.equal(completed.stream, false);
  assert.equal(completed.response_format, 'wav');
  assert.equal(completed.stream_format, undefined);
  const raw = buildSpeechPayload({ model: 'breeze-tts-2', text: 'Hello', requestMode: 'streaming', streamFormat: 'default' });
  assert.equal(raw.response_format, 'pcm');
  assert.throws(() => buildSpeechPayload({ model: 'breeze-tts-2', text: '?!' }), /letter or digit/);
});

test('PCM chunks become a replayable WAV', () => {
  const wav = pcmToWav([new Uint8Array([0, 0]), new Uint8Array([255, 127])], 24000);
  const decoded = wavToPcm(wav);
  assert.equal(decoded.sampleRate, 24000);
  assert.deepEqual([...decoded.pcm], [0, 0, 255, 127]);
});

test('SSE parser reads split WAV chunks and completion event', async () => {
  const wav = pcmToWav([new Uint8Array([0, 0, 255, 127])], 24000);
  const event = JSON.stringify({ type: 'audio.chunk', data: Buffer.from(wav).toString('base64'), format: 'wav', sample_rate: 24000 });
  const sse = `data: ${event}\n\ndata: {"type":"done"}\n\ndata: [DONE]\n\n`;
  assert.equal(parseSseBlock('data: [DONE]').type, 'done_marker');
  const bytes = new TextEncoder().encode(sse);
  const stream = new ReadableStream({ start(controller) { controller.enqueue(bytes.subarray(0, 17)); controller.enqueue(bytes.subarray(17)); controller.close(); } });
  const response = new Response(stream, { headers: { 'Content-Type': 'text/event-stream' } });
  const chunks = [];
  await readSpeechStream(response, (pcm, rate) => chunks.push({ pcm, rate }));
  assert.equal(chunks.length, 1);
  assert.equal(chunks[0].rate, 24000);
  assert.deepEqual([...chunks[0].pcm], [0, 0, 255, 127]);
});

test('raw PCM stream handles sample boundaries', async () => {
  const stream = new ReadableStream({ start(controller) { controller.enqueue(new Uint8Array([1])); controller.enqueue(new Uint8Array([2, 3, 4])); controller.close(); } });
  const response = new Response(stream, { headers: { 'Content-Type': 'audio/pcm', 'X-Sample-Rate': '24000' } });
  const chunks = [];
  await readSpeechStream(response, (pcm) => chunks.push(pcm));
  assert.deepEqual([...chunks[0]], [1, 2, 3, 4]);
});

test('SSE PCM uses the response sample rate and requires successful completion', async () => {
  const delta = 'data: {"type":"speech.audio.delta","audio":"AQIDBA=="}\n\n';
  const headers = { 'Content-Type': 'text/event-stream', 'X-Sample-Rate': '22050' };
  const chunks = [];
  await readSpeechStream(new Response(delta + 'data: {"type":"speech.audio.done"}\n\ndata: [DONE]\n\n', { headers }),
    (pcm, rate) => chunks.push({ pcm: [...pcm], rate }));
  assert.deepEqual(chunks, [{ pcm: [1, 2, 3, 4], rate: 22050 }]);
  await assert.rejects(readSpeechStream(new Response(delta + 'data: [DONE]\n\n', { headers }), () => {}), /before completion/);
});
