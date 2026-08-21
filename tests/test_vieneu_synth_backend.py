"""VieNeu selects a single CUDA worker and can permanently fall back to CPU."""
from __future__ import annotations

import pytest

from autodub.config import Settings
from autodub.speech.tts import vieneu_runtime as runtime
from autodub.speech.tts import vieneu_vi


def _settings(tmp_path, backend: str = "auto") -> Settings:
    return Settings(
        vieneu_backend=backend,
        vieneu_gpu_batch_size=32,
        vieneu_venv_python=str(tmp_path / "vieneu-python"),
        vieneu_model_dir=str(tmp_path / "models"),
    )


def test_gpu_decision_uses_one_worker_and_explicit_cuda_command(tmp_path, monkeypatch):
    decision = runtime.VieNeuBackendDecision("auto", "pytorch", "cuda", "ready")
    monkeypatch.setattr(vieneu_vi, "resolve_vieneu_backend", lambda _settings: decision)

    synth = vieneu_vi.VieNeuSynthesizer(_settings(tmp_path), "Phạm Tuyên", num_workers=6)

    assert synth.active_backend == "pytorch"
    assert synth.recommended_threads == 1
    assert synth.batch_synthesis_enabled is True
    assert len(synth._workers) == 1
    assert synth._workers[0]._command()[-6:] == [
        "--backend", "pytorch", "--device", "cuda", "--batch-size", "32",
    ]
    synth.close()


def test_cpu_decision_keeps_requested_pool_and_onnx_command(tmp_path, monkeypatch):
    decision = runtime.VieNeuBackendDecision("cpu", "onnx", "cpu", "forced")
    monkeypatch.setattr(vieneu_vi, "resolve_vieneu_backend", lambda _settings: decision)

    synth = vieneu_vi.VieNeuSynthesizer(_settings(tmp_path, "cpu"), "Phạm Tuyên", num_workers=3)

    assert synth.active_backend == "onnx"
    assert synth.recommended_threads == 3
    assert synth.batch_synthesis_enabled is False
    assert len(synth._workers) == 3
    assert synth._workers[0]._command()[-6:] == [
        "--backend", "onnx", "--device", "cpu", "--batch-size", "32",
    ]
    synth.close()


def test_forced_gpu_unavailable_propagates_before_any_worker_is_created(tmp_path, monkeypatch):
    def unavailable(_settings):
        raise runtime.VieNeuBackendError("CUDA runtime unavailable")

    monkeypatch.setattr(vieneu_vi, "resolve_vieneu_backend", unavailable)

    with pytest.raises(runtime.VieNeuBackendError, match="unavailable"):
        vieneu_vi.VieNeuSynthesizer(_settings(tmp_path, "gpu"), "Phạm Tuyên")


def test_auto_gpu_fallback_replaces_one_worker_with_cpu_pool(tmp_path, monkeypatch, caplog):
    decision = runtime.VieNeuBackendDecision("auto", "pytorch", "cuda", "ready")
    monkeypatch.setattr(vieneu_vi, "resolve_vieneu_backend", lambda _settings: decision)

    synth = vieneu_vi.VieNeuSynthesizer(_settings(tmp_path), "Phạm Tuyên", num_workers=2)
    old_worker = synth._workers[0]
    closed = []
    monkeypatch.setattr(old_worker, "close", lambda: closed.append(True))

    synth._fallback_to_cpu("CUDA out of memory")

    assert synth.active_backend == "onnx"
    assert synth.recommended_threads == 2
    assert len(synth._workers) == 2
    assert closed == [True]
    assert "chuyển sang CPU/ONNX" in caplog.text
    synth.close()


def test_forced_gpu_never_silently_falls_back(tmp_path, monkeypatch):
    decision = runtime.VieNeuBackendDecision("gpu", "pytorch", "cuda", "ready")
    monkeypatch.setattr(vieneu_vi, "resolve_vieneu_backend", lambda _settings: decision)
    synth = vieneu_vi.VieNeuSynthesizer(_settings(tmp_path, "gpu"), "Phạm Tuyên")

    with pytest.raises(runtime.VieNeuBackendError, match="CUDA out of memory"):
        synth._fallback_to_cpu("CUDA out of memory")
    assert synth.active_backend == "pytorch"
    synth.close()
