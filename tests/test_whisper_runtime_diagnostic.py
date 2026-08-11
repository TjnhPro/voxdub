"""Whisper's user-facing diagnostic describes the worker venv, not Torch."""
from autodub.config import Settings
from autodub_gui.pages.settings_panels import _whisper_runtime_text


def test_cuda_diagnostic_shows_live_runtime_defaults():
    text, _color = _whisper_runtime_text(
        {"configured": True, "ok": True, "ctranslate2": "4.8.1",
         "cuda_devices": 1, "cuda_compute": ["float16"]}, Settings())

    assert "CTranslate2 4.8.1" in text
    assert "NVIDIA CUDA: 1 GPU" in text
    assert "large-v3 / CUDA / float16" in text


def test_unavailable_diagnostic_has_problem_cause_and_action():
    text, _color = _whisper_runtime_text(
        {"configured": False, "ok": False, "error": ""}, Settings())

    assert "chưa sẵn sàng" in text
    assert "Nguyên nhân:" in text
    assert "Việc cần làm:" in text
