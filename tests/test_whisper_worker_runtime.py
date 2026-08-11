"""Unit tests for the standalone faster-whisper worker runtime selector."""
import importlib.util
from pathlib import Path
from unittest import mock
import builtins

from autodub.config import Settings
from autodub.speech import transcriber


_WORKER_PATH = (Path(__file__).parents[1] / "autodub" / "speech"
                / "asr_whisper_worker.py")
_SPEC = importlib.util.spec_from_file_location("asr_whisper_worker", _WORKER_PATH)
worker = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(worker)


def _runtime(devices=1):
    return {
        "python": "worker-python", "ctranslate2": "4.8.1",
        "cuda_devices": devices, "cuda_compute": ["float16", "int8"],
        "device": "cpu", "compute_type": "int8", "model": "",
        "fallback_reason": "",
    }


def test_model_resolver_keeps_explicit_model_and_adapts_auto():
    assert worker._resolve_model("auto", True) == "large-v3"
    assert worker._resolve_model("auto", False) == "medium"
    assert worker._resolve_model("large-v3", True) == "large-v3"
    assert worker._resolve_model("large-v3", False) == "large-v3"


def test_cuda_falls_back_to_int8_float16_in_order():
    calls = []

    def fake_model(model, *, device, compute_type, download_root):
        calls.append((model, device, compute_type, download_root))
        if compute_type == "float16":
            raise RuntimeError("not enough VRAM")
        return object()

    runtime = _runtime()
    loaded = worker._load_whisper_model(fake_model, "auto", "models", runtime)

    assert loaded is not None
    assert calls == [
        ("large-v3", "cuda", "float16", "models"),
        ("large-v3", "cuda", "int8_float16", "models"),
    ]
    assert runtime["model"] == "large-v3"
    assert runtime["device"] == "cuda"
    assert runtime["compute_type"] == "int8_float16"


def test_all_cuda_failures_use_cpu_and_keep_explicit_model():
    calls = []

    def fake_model(model, *, device, compute_type, download_root):
        calls.append((model, device, compute_type))
        if device == "cuda":
            raise RuntimeError("CUDA load failure")
        return object()

    runtime = _runtime()
    worker._load_whisper_model(fake_model, "large-v3", None, runtime)

    assert [call[2] for call in calls] == ["float16", "int8_float16", "int8", "int8"]
    assert calls[-1] == ("large-v3", "cpu", "int8")
    assert runtime["device"] == "cpu"
    assert runtime["compute_type"] == "int8"
    assert "CUDA float16/int8_float16/int8 failed" in runtime["fallback_reason"]


def test_forced_cpu_skips_cuda_and_keeps_auto_at_medium():
    calls = []

    def fake_model(model, *, device, compute_type, download_root):
        calls.append((model, device, compute_type))
        return object()

    runtime = _runtime()
    worker._load_whisper_model(fake_model, "auto", None, runtime, allow_cuda=False)

    assert calls == [("medium", "cpu", "int8")]
    assert runtime["fallback_reason"] == "CUDA disabled by request"


def test_cuda_probe_exception_becomes_cpu_fallback_diagnostic(monkeypatch):
    original_import = builtins.__import__

    def failing_import(name, *args, **kwargs):
        if name == "ctranslate2":
            raise RuntimeError("broken CUDA probe")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", failing_import)
    runtime = worker._runtime_metadata()
    calls = []

    def fake_model(model, *, device, compute_type, download_root):
        calls.append((model, device, compute_type))
        return object()

    worker._load_whisper_model(fake_model, "auto", None, runtime)

    assert calls == [("medium", "cpu", "int8")]
    assert "CUDA probe failed: broken CUDA probe" in runtime["fallback_reason"]


def test_ready_runtime_protocol_contains_diagnostics():
    runtime = _runtime()
    runtime.update(model="large-v3", device="cuda", compute_type="float16")
    ready = {"ready": True, **runtime}

    assert {"device", "compute_type", "model", "ctranslate2", "cuda_devices"} <= ready.keys()


def test_parent_logs_actual_runtime_and_prediction_mismatch():
    ready = {
        "ready": True, "python": "worker-python", "model": "large-v3",
        "device": "cuda", "compute_type": "float16", "ctranslate2": "4.8.1",
        "cuda_devices": 1, "fallback_reason": "",
    }
    with mock.patch.object(transcriber.logger, "info") as info, \
         mock.patch.object(transcriber.logger, "warning") as warning:
        transcriber._log_whisper_worker_runtime(ready, predicted_gpu=False)

    assert info.call_count == 1
    assert warning.call_count == 1
    assert "scheduler predicted CPU" in warning.call_args.args[0]


def test_configured_whisper_uses_worker_even_when_a_cache_is_supplied():
    settings = Settings.load()
    settings.asr_engine = "whisper"
    cache = mock.Mock()
    raw_segments = [{"id": 1, "text": "hello", "start": 0.0, "end": 1.0,
                     "duration": 1.0}]
    with mock.patch.object(Settings, "whisper_venv_configured", return_value=True), \
         mock.patch.object(transcriber, "_transcribe_whisper_subprocess",
                           return_value=raw_segments) as worker_path, \
         mock.patch.object(transcriber, "_transcribe_whisper") as inprocess_path:
        result = transcriber.transcribe("audio.wav", "en", settings, cache)

    assert result[0]["text"] == "hello"
    worker_path.assert_called_once_with("audio.wav", "en", settings)
    inprocess_path.assert_not_called()
