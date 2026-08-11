"""Cài đặt Whisper ASR vào virtualenv riêng (.venv-whisper).

Chạy 1 lần:  py scripts/setup_whisper.py

Sau khi cài, faster-whisper + ctranslate2 chạy trong .venv-whisper qua
tiến trình con (asr_whisper_worker.py) — không cần bundle trong exe,
giảm ~112 MB kích thước bản phân phối.

Các bước đều resume-safe — chạy lại sẽ bỏ qua phần đã xong:
  1. Tạo virtualenv .venv-whisper (Python hiện tại)
  2. pip install faster-whisper<2.0
  3. Tải model Whisper về models/whisper/ (smoke test kéo về lần đầu)
  4. CPU smoke test bắt buộc; CUDA smoke test ghi nhận capability riêng
"""
import json
import os
import subprocess
import sys
import wave

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VENV_DIR = os.path.join(PROJECT_ROOT, ".venv-whisper")
VENV_PY = os.path.join(VENV_DIR, "Scripts" if os.name == "nt" else "bin",
                       "python.exe" if os.name == "nt" else "python")
MODEL_DIR = os.path.join(PROJECT_ROOT, "models", "whisper")
MARKER = os.path.join(MODEL_DIR, "installed_ok.json")

#: Chốt trần major — ctranslate2 (dep của faster-whisper) thay đổi
#: API subprocess protocol giữa major version.
_WHISPER_SPEC = "faster-whisper<2.0"

# Worker script của app — dùng để smoke test
WORKER = os.path.join(PROJECT_ROOT, "autodub", "speech",
                      "asr_whisper_worker.py")
if not os.path.isfile(WORKER):
    for _d in ("data", "_internal"):
        _c = os.path.join(PROJECT_ROOT, _d, "autodub", "speech",
                          "asr_whisper_worker.py")
        if os.path.isfile(_c):
            WORKER = _c
            break


def log(msg: str) -> None:
    print(f"[setup-whisper] {msg}", flush=True)


def step_venv() -> None:
    if os.path.isfile(VENV_PY):
        log("venv .venv-whisper đã có — bỏ qua")
        return
    log("tạo virtualenv .venv-whisper ...")
    subprocess.run([sys.executable, "-m", "venv", VENV_DIR], check=True)


def step_install() -> None:
    probe = subprocess.run([VENV_PY, "-c", "import faster_whisper"],
                           capture_output=True)
    if probe.returncode == 0:
        log("faster-whisper đã cài — bỏ qua")
        return
    log("cài faster-whisper (ctranslate2, CPU/GPU) ...")
    subprocess.run([VENV_PY, "-m", "pip", "install", "--quiet",
                    _WHISPER_SPEC], check=True)


def _run_smoke(smoke_wav: str, force_cpu: bool) -> dict:
    """Run one valid JSON-line worker request and return its ready metadata."""
    cmd = [
        VENV_PY, WORKER,
        "--audio", smoke_wav,
        "--model", "medium",
        "--language", "zh",
        "--model-dir", MODEL_DIR,
    ]
    if force_cpu:
        cmd += ["--device", "cpu"]
    proc = subprocess.run(
        cmd,
        input=json.dumps({"audio": smoke_wav, "language": "zh", "beam_size": 1}) + "\n",
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=600,
    )
    messages = []
    for line in (proc.stdout or "").splitlines():
        try:
            messages.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    ready = next((message for message in messages if message.get("ready")), None)
    done = any(message.get("done") for message in messages)
    if proc.returncode != 0 or ready is None or not done:
        raise RuntimeError(
            f"exit {proc.returncode}:\n{proc.stdout[-500:]}\n{proc.stderr[-300:]}")
    return ready


def _marker(cpu: dict, cuda: dict | None) -> dict:
    cuda_devices = int((cuda or cpu).get("cuda_devices", 0) or 0)
    cuda_loaded = bool(cuda and cuda.get("device") == "cuda")
    return {
        "ok": True,
        "backend": "faster-whisper",
        "ctranslate2": (cuda or cpu).get("ctranslate2", ""),
        "cpu": {"ok": True, "compute_type": cpu.get("compute_type", "int8")},
        "cuda": {
            "available": cuda_devices > 0,
            "device_count": cuda_devices,
            "load_ok": cuda_loaded,
            "compute_type": cuda.get("compute_type", "") if cuda_loaded else "",
            "fallback_reason": cuda.get("fallback_reason", "") if cuda else "CUDA smoke failed",
        },
    }


def step_smoke() -> None:
    if os.path.isfile(MARKER):
        log("smoke test đã đạt — bỏ qua")
        return

    if not os.path.isfile(WORKER):
        raise SystemExit(f"!! không thấy worker script: {WORKER}")

    os.makedirs(MODEL_DIR, exist_ok=True)

    # Tạo 2 giây im lặng 16 kHz để test pipeline (model tự tải về lần đầu)
    smoke_wav = os.path.join(MODEL_DIR, "smoke_test.wav")
    with wave.open(smoke_wav, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * 32000)

    log("chạy CPU smoke test (tải model lần đầu có thể mất vài phút) ...")
    try:
        cpu = _run_smoke(smoke_wav, force_cpu=True)
        log("CPU smoke test PASS")
        cuda = None
        try:
            log("chạy CUDA capability smoke test ...")
            cuda = _run_smoke(smoke_wav, force_cpu=False)
            if cuda.get("device") == "cuda":
                log(f"CUDA smoke test PASS ({cuda.get('compute_type', '')})")
            else:
                log("CUDA không dùng được; Whisper vẫn sẵn sàng trên CPU")
        except (RuntimeError, subprocess.TimeoutExpired) as e:
            log(f"CUDA smoke test không đạt; giữ cài đặt CPU: {e}")
    finally:
        try:
            os.remove(smoke_wav)
        except OSError:
            pass

    with open(MARKER, "w", encoding="utf-8") as f:
        json.dump(_marker(cpu, cuda), f,
                  ensure_ascii=False, indent=2)
    log("smoke test PASS — CPU readiness và CUDA capability đã được ghi riêng")


def main() -> None:
    log("Cài đặt Whisper ASR vào venv riêng — giảm ~112 MB kích thước exe")
    log(f"Model cache: {MODEL_DIR}")
    step_venv()
    step_install()
    step_smoke()
    log("XONG — Whisper chạy trong .venv-whisper (không bundle trong exe).")


if __name__ == "__main__":
    main()
