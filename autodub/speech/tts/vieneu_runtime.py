"""Select VieNeu's private ONNX or CUDA runtime without importing Torch here."""
from __future__ import annotations

from dataclasses import dataclass
import json
import subprocess

from autodub.config import Settings


@dataclass(frozen=True)
class VieNeuGPUProbe:
    available: bool
    device_name: str = ""
    torch_version: str = ""
    cuda_version: str = ""
    vieneu_version: str = ""
    batch_supported: bool = False
    error: str = ""


@dataclass(frozen=True)
class VieNeuBackendDecision:
    requested: str
    backend: str
    device: str
    reason: str


class VieNeuBackendError(RuntimeError):
    """The user forced a GPU runtime which cannot be started."""


_GPU_PROBE_CODE = r'''
import json
from importlib.metadata import version
try:
    import torch
    from vieneu.v3turbo import V3TurboVieNeuTTS
    cuda_ok = bool(torch.cuda.is_available())
    batch_ok = bool(hasattr(V3TurboVieNeuTTS, "infer_batch"))
    error = ""
    if not cuda_ok:
        error = "torch.cuda.is_available() = false"
    elif not batch_ok:
        error = "VieNeu v3 does not expose infer_batch()"
    print(json.dumps({
        "available": cuda_ok and batch_ok,
        "device_name": torch.cuda.get_device_name(0) if cuda_ok else "",
        "torch_version": str(torch.__version__),
        "cuda_version": str(torch.version.cuda or ""),
        "vieneu_version": version("vieneu"),
        "batch_supported": batch_ok,
        "error": error,
    }, ensure_ascii=False))
except Exception as e:
    print(json.dumps({"available": False, "error": f"{type(e).__name__}: {e}"},
                     ensure_ascii=False))
'''


def probe_vieneu_gpu(settings: Settings) -> VieNeuGPUProbe:
    """Run the probe through VieNeu's interpreter; malformed output is safe."""
    try:
        proc = subprocess.run(
            [settings.vieneu_venv_python_path(), "-c", _GPU_PROBE_CODE],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=15,
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        return VieNeuGPUProbe(False, error=f"GPU probe failed: {type(e).__name__}: {e}")
    if proc.returncode:
        detail = (proc.stderr or proc.stdout or "GPU probe exited non-zero").strip()
        return VieNeuGPUProbe(False, error=detail[-1000:])
    try:
        payload = json.loads((proc.stdout or "").splitlines()[-1])
    except (IndexError, json.JSONDecodeError) as e:
        return VieNeuGPUProbe(False, error=f"GPU probe returned invalid JSON: {e}")
    return VieNeuGPUProbe(
        available=bool(payload.get("available")),
        device_name=str(payload.get("device_name", "")),
        torch_version=str(payload.get("torch_version", "")),
        cuda_version=str(payload.get("cuda_version", "")),
        vieneu_version=str(payload.get("vieneu_version", "")),
        batch_supported=bool(payload.get("batch_supported")),
        error=str(payload.get("error", "")),
    )


def resolve_vieneu_backend(settings: Settings) -> VieNeuBackendDecision:
    """Return the desired worker runtime; worker startup verifies it for real."""
    requested = settings.vieneu_backend
    if requested == "cpu":
        return VieNeuBackendDecision("cpu", "onnx", "cpu", "forced by setting")
    probe = probe_vieneu_gpu(settings)
    if probe.available:
        return VieNeuBackendDecision(
            requested, "pytorch", "cuda",
            f"CUDA ready: {probe.device_name or 'NVIDIA GPU'}",
        )
    if requested == "gpu":
        raise VieNeuBackendError(probe.error or "VieNeu CUDA runtime unavailable")
    return VieNeuBackendDecision(
        "auto", "onnx", "cpu", probe.error or "GPU unavailable",
    )


def is_gpu_runtime_error(message: str) -> bool:
    """Recognize fatal CUDA failures without mistaking request errors for them."""
    value = message.lower()
    return any(token in value for token in (
        "cuda out of memory", "cublas", "cudnn", "device-side assert",
        "cuda error", "cuda driver", "out of memory on cuda",
    ))
