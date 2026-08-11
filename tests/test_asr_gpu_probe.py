"""ASR scheduler prediction is based on the Whisper worker's own venv."""
import subprocess
from unittest import mock

import pytest

from autodub.config import Settings
from autodub.speech import transcriber


def _settings(**kw) -> Settings:
    s = Settings.load()
    for k, v in kw.items():
        setattr(s, k, v)
    return s


@pytest.fixture(autouse=True)
def _clear_whisper_probe_cache():
    transcriber._WHISPER_CUDA_PROBE = None
    yield
    transcriber._WHISPER_CUDA_PROBE = None


def _mock_probe(value: bool):
    output = ('{"ctranslate2": "4.8.1", "cuda_devices": 1, '
              '"cuda_compute": ["float16", "int8_float16"]}\n'
              if value else
              '{"ctranslate2": "4.8.1", "cuda_devices": 0, '
              '"cuda_compute": []}\n')
    return mock.patch.object(
        transcriber.subprocess, "run",
        return_value=subprocess.CompletedProcess([], 0, stdout=output, stderr=""),
    )


def test_paraformer_zh_configured_means_cpu():
    s = _settings(asr_engine="paraformer")
    with mock.patch.object(Settings, "paraformer_configured", return_value=True):
        assert transcriber.asr_will_use_gpu(s, "zh") is False


def test_paraformer_wrong_language_falls_back_to_whisper_probe():
    s = _settings(asr_engine="paraformer")
    with mock.patch.object(Settings, "paraformer_configured", return_value=True), \
         mock.patch.object(Settings, "whisper_venv_configured", return_value=True), \
         _mock_probe(True):
        assert transcriber.asr_will_use_gpu(s, "en") is True


def test_paraformer_not_installed_falls_back_to_whisper_probe():
    s = _settings(asr_engine="paraformer")
    with mock.patch.object(Settings, "paraformer_configured", return_value=False), \
         mock.patch.object(Settings, "whisper_venv_configured", return_value=True), \
         _mock_probe(True):
        assert transcriber.asr_will_use_gpu(s, "zh") is True


def test_whisper_probe_false_means_cpu():
    s = _settings(asr_engine="whisper")
    with mock.patch.object(Settings, "whisper_venv_configured", return_value=True), \
         _mock_probe(False):
        assert transcriber.asr_will_use_gpu(s, "zh") is False


def test_whisper_probe_true_means_gpu():
    s = _settings(asr_engine="whisper")
    with mock.patch.object(Settings, "whisper_venv_configured", return_value=True), \
         _mock_probe(True):
        assert transcriber.asr_will_use_gpu(s, "en") is True


def test_whisper_probe_runs_once_per_process():
    s = _settings(asr_engine="whisper")
    with mock.patch.object(Settings, "whisper_venv_configured", return_value=True), \
         _mock_probe(True) as run:
        assert transcriber.whisper_cuda_available(s) is True
        assert transcriber.whisper_cuda_available(s) is True

    assert run.call_count == 1
