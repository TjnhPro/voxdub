"""VieNeu worker helpers preserve the JSON-line contract without loading a model."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import types

import numpy as np


_WORKER_PATH = Path(__file__).parents[1] / "autodub" / "speech" / "tts" / "vieneu_worker.py"
_SPEC = importlib.util.spec_from_file_location("vieneu_worker_test", _WORKER_PATH)
worker = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(worker)


def test_create_tts_passes_explicit_gpu_backend_contract(monkeypatch):
    """Dropping cuda/max batch arguments would silently turn GPU mode into auto mode."""
    received = {}

    def factory(**kwargs):
        received.update(kwargs)
        return object()

    monkeypatch.setitem(sys.modules, "vieneu", types.SimpleNamespace(Vieneu=factory))
    worker._create_tts("pytorch", "cuda", 32)

    assert received == {"backend": "pytorch", "device": "cuda", "max_batch_size": 32}


def test_single_request_keeps_legacy_shape_and_uses_requested_voice(tmp_path):
    """Existing parents omit `op`; a voice override must not require a second worker."""
    written = []

    class FakeTTS:
        sample_rate = 10

        def infer(self, text, **kwargs):
            assert text == "xin chào"
            assert kwargs["voice"] == "Giọng phụ"
            return np.ones(3, dtype=np.float32)

    result = worker.handle_request(
        FakeTTS(), {"text": "xin chào", "out": str(tmp_path / "one.wav"),
                    "voice": "Giọng phụ"},
        default_voice="Giọng chính", style="tu_nhien", max_batch_size=32,
        write_wav=lambda path, audio, sample_rate: written.append((path, len(audio), sample_rate)),
    )

    assert result == {"ok": True, "duration": 0.3}
    assert written == [(str(tmp_path / "one.wav"), 3, 10)]


def test_batch_request_returns_durations_in_input_order(tmp_path):
    """Returning durations in model order would attach audio to the wrong subtitle."""
    written = []

    class FakeTTS:
        sample_rate = 10

        def infer_batch(self, texts, **kwargs):
            assert texts == ["câu một", "câu hai"]
            assert kwargs["voice"] == "Phạm Tuyên"
            assert kwargs["batch_size"] == 16
            return [np.ones(10, dtype=np.float32), np.ones(20, dtype=np.float32)]

    result = worker.handle_request(
        FakeTTS(), {"op": "batch", "voice": "Phạm Tuyên", "batch_size": 16,
                    "items": [{"text": "câu một", "out": str(tmp_path / "1.wav")},
                              {"text": "câu hai", "out": str(tmp_path / "2.wav")} ]},
        default_voice="Giọng chính", style="tu_nhien", max_batch_size=32,
        write_wav=lambda path, audio, sample_rate: written.append((Path(path).name, len(audio))),
    )

    assert result == {"ok": True, "durations": [1.0, 2.0]}
    assert written == [("1.wav", 10), ("2.wav", 20)]


def test_cuda_failure_is_structured_for_parent_fallback():
    """A generic request error must not accidentally trigger a CPU fallback."""
    class FakeTTS:
        sample_rate = 48000

        def infer(self, *_args, **_kwargs):
            raise RuntimeError("CUDA out of memory")

    result = worker.handle_request(
        FakeTTS(), {"text": "câu", "out": "ignored.wav"},
        default_voice="Giọng chính", style="tu_nhien", max_batch_size=32,
    )

    assert result == {"ok": False, "kind": "cuda_runtime",
                      "error": "RuntimeError: CUDA out of memory"}


def test_write_wav_atomic_replaces_destination_after_success(tmp_path, monkeypatch):
    output = tmp_path / "nested" / "voice.wav"
    output.parent.mkdir()
    output.write_bytes(b"old")

    def fake_write(path, audio, sample_rate):
        assert sample_rate == 24_000
        assert list(audio) == [1.0]
        Path(path).write_bytes(b"new")

    monkeypatch.setitem(sys.modules, "soundfile", types.SimpleNamespace(write=fake_write))

    worker._write_wav_atomic(str(output), np.ones(1), 24_000)

    assert output.read_bytes() == b"new"
    assert not list(output.parent.glob(".vieneu-*.wav"))
