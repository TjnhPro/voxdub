"""Backend resolution happens outside the application process's Python runtime."""
from __future__ import annotations

import subprocess

import pytest

from autodub.config import Settings
from autodub.speech.tts import vieneu_runtime as runtime


def _settings(**changes) -> Settings:
    values = {"vieneu_venv_python": "vieneu-python", "vieneu_backend": "auto"}
    values.update(changes)
    return Settings(**values)


def test_cpu_mode_resolves_without_running_gpu_probe(monkeypatch):
    """Forced CPU is usable on a torch-free machine and never starts a probe."""
    monkeypatch.setattr(runtime.subprocess, "run", lambda *a, **kw: pytest.fail("probe"))

    decision = runtime.resolve_vieneu_backend(_settings(vieneu_backend="cpu"))

    assert (decision.backend, decision.device, decision.reason) == (
        "onnx", "cpu", "forced by setting")


def test_auto_mode_selects_cuda_only_after_venv_probe_reports_batch_support(monkeypatch):
    """A CUDA device without VieNeu's batch API is not a viable GPU runtime."""
    payload = (
        '{"available": true, "device_name": "RTX", "torch_version": "2.8.0", '
        '"cuda_version": "12.8", "vieneu_version": "3.3.0", "batch_supported": true}'
    )

    monkeypatch.setattr(runtime.subprocess, "run", lambda *a, **kw: subprocess.CompletedProcess(
        a[0], 0, stdout=payload + "\n", stderr=""))

    decision = runtime.resolve_vieneu_backend(_settings())

    assert (decision.backend, decision.device) == ("pytorch", "cuda")
    assert "RTX" in decision.reason


def test_forced_gpu_reports_probe_failure_instead_of_silent_cpu(monkeypatch):
    """Changing forced GPU to CPU would hide a user-visible configuration error."""
    monkeypatch.setattr(runtime.subprocess, "run", lambda *a, **kw: subprocess.CompletedProcess(
        a[0], 0, stdout='{"available": false, "error": "torch missing"}\n', stderr=""))

    with pytest.raises(runtime.VieNeuBackendError, match="torch missing"):
        runtime.resolve_vieneu_backend(_settings(vieneu_backend="gpu"))


@pytest.mark.parametrize("message", [
    "CUDA out of memory", "CUBLAS_STATUS_ALLOC_FAILED", "cuDNN error",
    "device-side assert triggered",
])
def test_gpu_runtime_error_classifier_only_matches_cuda_failures(message):
    assert runtime.is_gpu_runtime_error(message) is True


def test_gpu_runtime_error_classifier_rejects_regular_request_errors():
    assert runtime.is_gpu_runtime_error("ValueError: unknown voice") is False
