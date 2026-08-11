"""The Whisper installer distinguishes required CPU from optional CUDA smoke."""
import importlib.util
from pathlib import Path
import subprocess


_SETUP_PATH = Path(__file__).parents[1] / "scripts" / "setup_whisper.py"
_SPEC = importlib.util.spec_from_file_location("setup_whisper", _SETUP_PATH)
setup_whisper = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(setup_whisper)


def test_smoke_sends_valid_json_line_to_worker(monkeypatch):
    received = {}

    def fake_run(command, **kwargs):
        received["command"] = command
        received["input"] = kwargs["input"]
        return subprocess.CompletedProcess(
            command, 0,
            stdout='{"ready": true, "device": "cpu"}\n{"done": true}\n',
            stderr="",
        )

    monkeypatch.setattr(setup_whisper.subprocess, "run", fake_run)
    ready = setup_whisper._run_smoke("smoke.wav", force_cpu=True)

    assert "--device" in received["command"]
    assert received["input"] == '{"audio": "smoke.wav", "language": "zh", "beam_size": 1}\n'
    assert ready["device"] == "cpu"


def test_marker_keeps_cpu_and_cuda_facts_separate():
    cpu = {"compute_type": "int8", "ctranslate2": "4.8.1", "cuda_devices": 1}
    cuda = {"device": "cuda", "compute_type": "float16", "ctranslate2": "4.8.1",
            "cuda_devices": 1, "fallback_reason": ""}

    marker = setup_whisper._marker(cpu, cuda)

    assert marker["ok"] is True
    assert marker["cpu"] == {"ok": True, "compute_type": "int8"}
    assert marker["cuda"]["available"] is True
    assert marker["cuda"]["load_ok"] is True
    assert marker["cuda"]["compute_type"] == "float16"
