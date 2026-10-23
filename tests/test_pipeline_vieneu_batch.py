"""Pipeline batching is limited to uncached offline VieNeu clips."""
from __future__ import annotations

import wave

from autodub.config import Settings
from autodub.languages import get_target
from autodub.pipeline import DubPipeline
from autodub.speech.tts.base import TTSBatchItem, TTSResult
from autodub.speech.tts import voices
from autodub.utils import seg_wav_path


def _write_wav(path: str) -> None:
    with wave.open(path, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(24_000)
        wav.writeframes(b"\0\0" * 24)


class _BatchSynth:
    batch_synthesis_enabled = True
    batch_size = 32
    recommended_threads = 1

    def __init__(self):
        self.calls: list[tuple[list[TTSBatchItem], str | None]] = []

    def synthesize_batch(self, items, *, voice_name=None):
        self.calls.append((list(items), voice_name))
        for item in items:
            _write_wav(item.output_path)
        return [TTSResult(item.output_path, 0.001, False, "1.0x")
                for item in items]


def _segments(n: int) -> list[dict]:
    return [{"id": index + 1, "text_vi": f"câu {index + 1}",
             "duration": 1.0}
            for index in range(n)]


def test_gpu_pipeline_splits_70_uncached_offline_items_into_configured_batches(
        tmp_path, monkeypatch):
    monkeypatch.setattr(voices, "resolve", lambda _settings, name=None: name or "Giọng chính")
    synth = _BatchSynth()
    pipeline = DubPipeline(Settings())

    results = pipeline._synthesize_segments(get_target("vi"), "Giọng chính",
                                             _segments(70), str(tmp_path), synth=synth)

    assert [len(items) for items, _voice in synth.calls] == [32, 32, 6]
    assert [result["path"] for result in results] == [
        seg_wav_path(str(tmp_path), index + 1) for index in range(70)
    ]


def test_invalid_wav_cache_is_rebuilt_instead_of_being_reported_as_cached(
        tmp_path, monkeypatch):
    monkeypatch.setattr(voices, "resolve", lambda _settings, name=None: name or "Giọng chính")
    bad_cache = seg_wav_path(str(tmp_path), 1)
    with open(bad_cache, "wb") as f:
        f.write(b"not a wav")
    synth = _BatchSynth()

    results = DubPipeline(Settings())._synthesize_segments(
        get_target("vi"), "Giọng chính", _segments(1), str(tmp_path), synth=synth)

    assert [len(items) for items, _voice in synth.calls] == [1]
    assert results[0]["rate_applied"] == "1.0x"


def test_synth_cache_does_not_retain_gpu_synths_between_videos(monkeypatch):
    from autodub.speech import tts

    created = []

    class GPU:
        batch_synthesis_enabled = True

    monkeypatch.setattr(tts, "get_synthesizer", lambda *_args: created.append(GPU()) or created[-1])
    cache = tts.SynthCache()
    target = get_target("vi")
    settings = Settings()

    assert cache.get(target, settings, "Giọng chính") is not cache.get(target, settings, "Giọng chính")
    assert len(created) == 2
