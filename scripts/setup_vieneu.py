"""Cài đặt VieNeu-TTS — CPU mặc định, CUDA là lựa chọn riêng.

Chạy 1 lần:  py scripts/setup_vieneu.py
GPU NVIDIA:  py scripts/setup_vieneu.py --gpu

Các bước đều resume-safe — chạy lại script sẽ bỏ qua phần đã xong:
  1. Tạo virtualenv .venv-vieneu
  2. pip install vieneu (ONNX Runtime — KHÔNG cài torch/GPU)
  3. Tải model VieNeu-TTS-v3-Turbo về models/vieneu (~300 MB)
  4. Ghi danh sách 14 giọng đọc (voices.json) cho GUI
  5. Render thử 1 câu (smoke test) → installed_ok.json
"""
import argparse
import json
import os
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VENV_DIR = os.path.join(PROJECT_ROOT, ".venv-vieneu")
VENV_PY = os.path.join(VENV_DIR, "Scripts" if os.name == "nt" else "bin",
                       "python.exe" if os.name == "nt" else "python")
MODEL_DIR = os.path.join(PROJECT_ROOT, "models", "vieneu")
MARKER = os.path.join(MODEL_DIR, "installed_ok.json")
VOICES_JSON = os.path.join(MODEL_DIR, "voices.json")

#: The worker protocol depends on v3's explicit backend and infer_batch API.
#: Pin the audited release rather than accepting a future incompatible 3.x wheel.
_VIENEU_SPEC = "vieneu==3.3.0"
_TORCH_PACKAGES = ("torch==2.8.0", "torchaudio==2.8.0")
_TORCH_INDEX = "https://download.pytorch.org/whl/cu128"
_TRANSFORMERS_SPEC = "transformers==4.57.6"


def log(msg: str) -> None:
    print(f"[setup-vieneu] {msg}", flush=True)


def step_venv() -> None:
    if os.path.isfile(VENV_PY):
        log("venv .venv-vieneu đã có — bỏ qua")
        return
    log("tạo virtualenv .venv-vieneu ...")
    subprocess.run([sys.executable, "-m", "venv", VENV_DIR], check=True)


def step_install() -> None:
    probe = subprocess.run([VENV_PY, "-c", (
        "import importlib.metadata as m; "
        f"raise SystemExit(0 if m.version('vieneu') == {_VIENEU_SPEC.split('==')[1]!r} else 1)"
    )],
                           capture_output=True)
    if probe.returncode == 0:
        log("package vieneu đã cài — bỏ qua")
        return
    log("cài vieneu (ONNX, không cần GPU) ...")
    # Chặn trần major: bản 2.x có thể đổi API worker (vieneu_worker.py gọi
    # thẳng) — nâng trần sau khi đã thử, đừng để pip tự nhảy phiên bản lớn.
    subprocess.run([VENV_PY, "-m", "pip", "install", "--quiet", _VIENEU_SPEC],
                   check=True)


def step_install_gpu() -> None:
    """Install the optional CUDA dependencies in the VieNeu venv only."""
    log("cài PyTorch CUDA cho VieNeu (tùy chọn) ...")
    subprocess.run([VENV_PY, "-m", "pip", "install", "--quiet",
                    *_TORCH_PACKAGES, "--index-url", _TORCH_INDEX], check=True)
    subprocess.run([VENV_PY, "-m", "pip", "install", "--quiet",
                    _TRANSFORMERS_SPEC], check=True)


def _marker(cpu: dict, gpu: dict | None = None) -> dict:
    """Persist required CPU and optional GPU readiness as independent facts."""
    gpu = gpu or {}
    return {
        "ok": True,
        "model": "VieNeu-TTS-v3-Turbo",
        "vieneu": cpu.get("vieneu", ""),
        "cpu": {
            "ok": True,
            "backend": "onnx",
            "sample_rate": int(cpu.get("sample_rate", 48000)),
        },
        "gpu": {
            "installed": bool(gpu),
            "smoke_ok": bool(gpu.get("ok")),
            "device": str(gpu.get("device", "")),
            "error": str(gpu.get("error", "")),
        },
    }


def _write_marker(cpu: dict, gpu: dict | None = None) -> None:
    with open(MARKER, "w", encoding="utf-8") as f:
        json.dump(_marker(cpu, gpu), f, ensure_ascii=False, indent=2)


def step_model_and_voices() -> dict:
    if os.path.isfile(VOICES_JSON) and os.path.isfile(MARKER):
        log("model + voices.json đã có — bỏ qua")
        with open(MARKER, encoding="utf-8") as f:
            marker = json.load(f)
        return {
            "sample_rate": marker.get("cpu", {}).get("sample_rate", 48000),
            "vieneu": marker.get("vieneu", ""),
        }
    log("tải model VieNeu-TTS-v3-Turbo (~300 MB, lần đầu hơi lâu) ...")
    os.makedirs(MODEL_DIR, exist_ok=True)
    code = f"""
import json, os, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
os.environ["HF_HOME"] = {MODEL_DIR!r}
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
from vieneu import Vieneu
v = Vieneu(backend="onnx")
voices = v.list_preset_voices()
json.dump([{{"label": l, "name": n}} for l, n in voices],
          open({VOICES_JSON!r}, "w", encoding="utf-8"),
          ensure_ascii=False, indent=2)
# Smoke: render 1 câu có số để chắc chắn model đọc được
import soundfile as sf
audio = v.infer("xin chào, hai nghìn không trăm hai mươi sáu", voice=voices[0][1])
smoke = os.path.join({MODEL_DIR!r}, "smoke_test.wav")
sf.write(smoke, audio, v.sample_rate)
assert os.path.getsize(smoke) > 10000
facts = {{"sample_rate": v.sample_rate}}
try:
    from importlib.metadata import version
    facts["vieneu"] = version("vieneu")
except Exception:
    facts["vieneu"] = ""
json.dump(facts, open({MARKER!r} + ".cpu", "w", encoding="utf-8"),
          ensure_ascii=False, indent=2)
print("model OK,", len(voices), "giọng")
"""
    subprocess.run([VENV_PY, "-c", code], check=True)
    with open(MARKER + ".cpu", encoding="utf-8") as f:
        cpu = json.load(f)
    try:
        os.remove(MARKER + ".cpu")
    except OSError:
        pass
    _write_marker(cpu)
    return cpu


def step_gpu_smoke() -> dict:
    """Prove the CUDA VieNeu path, including the public batch API, works."""
    code = r'''
import json
import torch
from vieneu import Vieneu
if not torch.cuda.is_available():
    raise RuntimeError("torch.cuda.is_available() = false")
tts = Vieneu(backend="pytorch", device="cuda", max_batch_size=2)
voices = tts.list_preset_voices()
if not voices:
    raise RuntimeError("VieNeu has no preset voice")
audios = tts.infer_batch(["xin chào", "chào bạn"], voice=voices[0][1], batch_size=2)
if len(audios) != 2 or any(len(audio) == 0 for audio in audios):
    raise RuntimeError("infer_batch returned invalid audio")
print(json.dumps({"ok": True, "device": torch.cuda.get_device_name(0)}))
'''
    proc = subprocess.run([VENV_PY, "-c", code], capture_output=True,
                          encoding="utf-8", errors="replace", timeout=600)
    if proc.returncode:
        return {"ok": False, "error": (proc.stderr or proc.stdout).strip()[-1000:]}
    try:
        return json.loads((proc.stdout or "").splitlines()[-1])
    except (IndexError, json.JSONDecodeError) as e:
        return {"ok": False, "error": f"GPU smoke emitted invalid JSON: {e}"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", action="store_true",
                        help="cài và kiểm tra PyTorch CUDA tùy chọn")
    args = parser.parse_args()
    log("Cài đặt VieNeu-TTS — mặc định chạy CPU/ONNX")
    log("Model: pnnbao-ump/VieNeu-TTS-v3-Turbo (kiểm tra license trên "
        "HuggingFace trước khi dùng thương mại)")
    step_venv()
    step_install()
    cpu = step_model_and_voices()
    if args.gpu:
        step_install_gpu()
        gpu = step_gpu_smoke()
        _write_marker(cpu, gpu)
        if not gpu.get("ok"):
            raise SystemExit(
                "GPU setup không đạt; VieNeu CPU vẫn dùng được. Chi tiết: "
                + str(gpu.get("error", "không rõ lỗi")))
        log(f"GPU smoke test PASS ({gpu.get('device', '')})")
    log("XONG — mở app, giọng đọc VieNeu được dùng tự động (14 giọng nam/nữ).")
    if not args.gpu:
        log("Có NVIDIA GPU tương thích? Cài CUDA tùy chọn bằng: "
            "py scripts/setup_vieneu.py --gpu")


if __name__ == "__main__":
    main()
