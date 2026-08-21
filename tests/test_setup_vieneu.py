"""The VieNeu installer keeps the required CPU runtime independent of CUDA."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import subprocess


_SETUP_PATH = Path(__file__).parents[1] / "scripts" / "setup_vieneu.py"
_SPEC = importlib.util.spec_from_file_location("setup_vieneu", _SETUP_PATH)
setup_vieneu = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(setup_vieneu)


def test_marker_keeps_cpu_ready_when_optional_gpu_smoke_fails():
    """A failed optional CUDA check must not turn a working ONNX install off."""
    marker = setup_vieneu._marker(
        {"sample_rate": 48000, "vieneu": "3.2.0"},
        {"ok": False, "error": "CUDA out of memory"},
    )

    assert marker["ok"] is True
    assert marker["cpu"] == {"ok": True, "backend": "onnx", "sample_rate": 48000}
    assert marker["gpu"] == {"installed": True, "smoke_ok": False,
                             "device": "", "error": "CUDA out of memory"}


def test_gpu_install_uses_pinned_cuda_wheels_after_core_is_present(monkeypatch):
    """`--gpu` must install its own dependencies even when `vieneu` imports."""
    commands: list[list[str]] = []

    def fake_run(command, **kwargs):
        commands.append(command)
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setattr(setup_vieneu.subprocess, "run", fake_run)
    setup_vieneu.step_install_gpu()

    assert commands == [[
        setup_vieneu.VENV_PY, "-m", "pip", "install", "--quiet",
        "torch==2.8.0", "torchaudio==2.8.0",
        "--index-url", "https://download.pytorch.org/whl/cu128",
    ], [
        setup_vieneu.VENV_PY, "-m", "pip", "install", "--quiet",
        "transformers==4.57.6",
    ]]
