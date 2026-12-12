from types import SimpleNamespace

import pytest
import torch
from transformers.generation import GenerationConfig, GenerationMixin
from transformers.generation.logits_process import (
    LogitsProcessorList,
    NoRepeatNGramLogitsProcessor,
)

from models.generation_breeze import BreezeGenerationMixin
from models.logits_process import GeneratedTokenRepetitionPenaltyLogitsProcessor


class _Model(BreezeGenerationMixin):
    config = SimpleNamespace(
        num_codebooks=2,
        codebook_pad_token_id=8,
        codec_config=SimpleNamespace(codebook_size=8),
    )


def _processors(penalty=1.0, custom=None, **kwargs):
    config = GenerationConfig(repetition_penalty=penalty, **kwargs)
    config._eos_token_tensor = None
    return _Model()._get_logits_processor(
        config,
        input_ids_seq_length=2,
        encoder_input_ids=torch.tensor([[262146, 100]]),
        logits_processor=LogitsProcessorList(custom or []),
        device="cpu",
    )


def test_native_penalty_applies_only_to_generated_audio_tokens() -> None:
    processors = _processors(2.0)
    scores = torch.tensor([[2.0, -2.0, 3.0]])
    torch.testing.assert_close(processors(torch.tensor([[262146, 1]]), scores), scores)
    history = torch.tensor([[[1, 2], [0, 2]]])
    torch.testing.assert_close(
        processors(history, scores), torch.tensor([[1.0, -4.0, 3.0]])
    )


def test_equal_native_and_custom_penalties_apply_once() -> None:
    configured = _processors(
        2.0, [GeneratedTokenRepetitionPenaltyLogitsProcessor(2.0)]
    )
    assert len(configured) == 1
    with pytest.raises(ValueError, match="Conflicting repetition penalties"):
        _processors(1.1, [GeneratedTokenRepetitionPenaltyLogitsProcessor(2.0)])


def test_ngram_blocking_is_rejected_before_sampling() -> None:
    with pytest.raises(ValueError, match="no_repeat_ngram_size is not supported"):
        _processors(no_repeat_ngram_size=2)
    with pytest.raises(ValueError, match="N-gram blocking processors"):
        _processors(custom=[NoRepeatNGramLogitsProcessor(2)])


def test_missing_decoder_fails_before_generation_but_code_only_works(monkeypatch) -> None:
    def unexpected(*_args, **_kwargs):
        pytest.fail("generation started without its audio decoder")

    monkeypatch.setattr(GenerationMixin, "generate", unexpected)
    with pytest.raises(ValueError, match="audio_tokenizer is required"):
        _Model().generate(torch.tensor([[262146]]), output_audio=True)

    codes = torch.tensor([[[1, 2], [2, 3]]])
    monkeypatch.setattr(GenerationMixin, "generate", lambda *_args, **_kwargs: codes)
    assert _Model().generate(torch.tensor([[262146]]), output_audio=False) is codes


def test_audio_generation_uses_supplied_decoder(monkeypatch) -> None:
    codes = torch.tensor([[[1, 2], [2, 3]]])
    monkeypatch.setattr(GenerationMixin, "generate", lambda *_args, **_kwargs: codes)
    decoded = []

    def decode(payload):
        decoded.append(payload["audio_codes"][0])
        return torch.ones(1, 48)

    audio = _Model().generate(
        output_audio=True, audio_tokenizer=SimpleNamespace(decode=decode)
    )
    torch.testing.assert_close(decoded[0], codes[0])
    assert audio[0].shape == (48,)
