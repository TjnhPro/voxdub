"""GPU batch synthesis preserves request order and a single alternate voice."""
from __future__ import annotations

from pathlib import Path

from autodub.config import Settings
from autodub.speech.tts import TTSBatchItem as PublicTTSBatchItem
from autodub.speech.tts.base import TTSBatchItem, TTSResult
from autodub.speech.tts import vieneu_runtime as runtime
from autodub.speech.tts import vieneu_vi


def _gpu_synth(tmp_path, monkeypatch):
    decision = runtime.VieNeuBackendDecision("auto", "pytorch", "cuda", "ready")
    monkeypatch.setattr(vieneu_vi, "resolve_vieneu_backend", lambda _settings: decision)
    return vieneu_vi.VieNeuSynthesizer(
        Settings(vieneu_backend="auto", vieneu_gpu_batch_size=16,
                 vieneu_model_dir=str(tmp_path / "models")),
        "Giọng chính", num_workers=4,
    )


def test_batch_item_is_available_from_the_public_tts_package():
    assert PublicTTSBatchItem is TTSBatchItem


def test_gpu_batch_uses_one_worker_and_returns_results_in_input_order(tmp_path, monkeypatch):
    synth = _gpu_synth(tmp_path, monkeypatch)
    calls = []

    def render_batch(items, *, voice_name, batch_size):
        calls.append((items, voice_name, batch_size))
        return [1.2, 0.4]

    monkeypatch.setattr(synth._workers[0], "render_batch", render_batch)
    items = [
        TTSBatchItem("câu một", str(tmp_path / "1.wav")),
        TTSBatchItem("câu hai", str(tmp_path / "2.wav")),
    ]

    result = synth.synthesize_batch(items, voice_name="Giọng phụ")

    assert [x.actual_duration for x in result] == [1.2, 0.4]
    assert [x.path for x in result] == [item.output_path for item in items]
    assert calls == [(items, "Giọng phụ", 16)]
    synth.close()


def test_gpu_batch_writes_blank_items_as_silence_without_sending_them_to_model(tmp_path, monkeypatch):
    synth = _gpu_synth(tmp_path, monkeypatch)
    received = []

    def render_batch(items, **_kwargs):
        received.extend(items)
        return [0.7]

    monkeypatch.setattr(synth._workers[0], "render_batch", render_batch)
    items = [
        TTSBatchItem("  ,,, ", str(tmp_path / "blank.wav")),
        TTSBatchItem("câu nói", str(tmp_path / "spoken.wav")),
    ]

    result = synth.synthesize_batch(items)

    assert result[0].rate_applied == "silence"
    assert Path(result[0].path).is_file()
    assert result[1].actual_duration == 0.7
    assert received == [items[1]]
    synth.close()


def test_cuda_batch_error_falls_back_and_retries_same_items_on_cpu(tmp_path, monkeypatch):
    synth = _gpu_synth(tmp_path, monkeypatch)
    old_worker = synth._workers[0]
    monkeypatch.setattr(old_worker, "close", lambda: None)
    monkeypatch.setattr(old_worker, "render_batch",
                        lambda *_args, **_kwargs: (_ for _ in ()).throw(
                            RuntimeError("CUDA out of memory")))

    def cpu_render(text, output_path, voice_name):
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_path).write_bytes(b"wav")
        return TTSResult(output_path, 0.9 if text == "câu một" else 0.5,
                         False, "1.0x")

    monkeypatch.setattr(synth, "_synthesize_for_voice", cpu_render)
    items = [
        TTSBatchItem("câu một", str(tmp_path / "1.wav")),
        TTSBatchItem("câu hai", str(tmp_path / "2.wav")),
    ]

    result = synth.synthesize_batch(items)

    assert synth.active_backend == "onnx"
    assert [x.actual_duration for x in result] == [0.9, 0.5]
    synth.close()
