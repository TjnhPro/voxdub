"""Whisper ASR worker — runs INSIDE the dedicated .venv-whisper virtualenv.

Standalone script: must NOT import anything from ``autodub`` (different env).
Wraps faster-whisper with the same JSON-line protocol used by the Paraformer
worker so ``transcriber.py`` can drive both the same way.

CLI:
    python asr_whisper_worker.py --audio in.wav --model <name|auto>
        [--language zh-CN] [--beam-size 5] [--model-dir models/whisper]
        [--cuda-dll-dir path/to/torch/lib]

stdout protocol (one JSON per line, everything else goes to stderr):
    {"ready": true, "model": "large-v3", "device": "cuda", ...}
    {"seg": true, "id": 1, "text": "...", "start": 1.02, "end": 4.31,
     "words": [{"word": "...", "start": 1.02, "end": 1.30}]}
    {"done": true, "num_segments": 42, "language": "zh", "language_prob": 0.99}
  | {"error": "..."}   then exit code 1

Design note: The worker loads the model once, prints {"ready": true}, then
reads ONE JSON request from stdin and transcribes. Single-shot like Paraformer
(ASR is one call per pipeline run — persistent pool would be overkill).
"""
import argparse
import json
import os
import sys


_CUDA_COMPUTE_TYPES = ("float16", "int8_float16", "int8")


def _die(proto_out, msg: str) -> None:
    print(json.dumps({"error": msg}, ensure_ascii=False),
          file=proto_out, flush=True)
    sys.exit(1)


def _resolve_model(model_arg: str, cuda_ok: bool) -> str:
    if model_arg.strip().lower() != "auto":
        return model_arg.strip()
    return "large-v3" if cuda_ok else "medium"


def _runtime_metadata() -> dict:
    """Probe the CTranslate2 runtime that executes this worker.

    CUDA probing is diagnostic only: a positive probe still has to be proven
    by loading a model, and a broken probe must never prevent CPU fallback.
    """
    runtime = {
        "python": sys.executable,
        "ctranslate2": "",
        "cuda_devices": 0,
        "cuda_compute": [],
        "device": "cpu",
        "compute_type": "int8",
        "model": "",
        "fallback_reason": "",
    }
    try:
        import ctranslate2

        runtime["ctranslate2"] = getattr(ctranslate2, "__version__", "")
        runtime["cuda_devices"] = int(ctranslate2.get_cuda_device_count())
        runtime["cuda_compute"] = sorted(
            ctranslate2.get_supported_compute_types("cuda"))
    except Exception as e:
        runtime["fallback_reason"] = f"CUDA probe failed: {e}"
        print(runtime["fallback_reason"], file=sys.stderr, flush=True)
    return runtime


def _try_load_cuda_dlls(dll_dir: str) -> bool:
    """Optionally assist Windows DLL discovery; this is not a CUDA gate."""
    if not dll_dir or not os.path.isdir(dll_dir):
        return False
    import ctypes
    import glob

    try:
        os.add_dll_directory(dll_dir)
        matches = glob.glob(os.path.join(dll_dir, "cublas64_*.dll"))
        if matches:
            ctypes.CDLL(matches[0])
            return True
    except OSError:
        pass
    return False


def _load_whisper_model(whisper_model, model_arg: str, download_root: str | None,
                        runtime: dict, allow_cuda: bool = True):
    """Load CUDA when its own CTranslate2 runtime can do so, else CPU."""
    cuda_model = _resolve_model(model_arg, cuda_ok=True)
    cuda_errors = []
    if allow_cuda and runtime["cuda_devices"] > 0:
        for compute in _CUDA_COMPUTE_TYPES:
            try:
                model = whisper_model(cuda_model, device="cuda",
                                      compute_type=compute,
                                      download_root=download_root)
                runtime.update(device="cuda", compute_type=compute,
                               model=cuda_model, fallback_reason="")
                print(f"Whisper '{cuda_model}' on GPU (CUDA, {compute})",
                      file=sys.stderr, flush=True)
                return model
            except Exception as e:
                message = f"CUDA {compute} failed: {e}"
                cuda_errors.append(message)
                print(message, file=sys.stderr, flush=True)
    elif not allow_cuda:
        runtime["fallback_reason"] = "CUDA disabled by request"
    elif not runtime["fallback_reason"]:
        runtime["fallback_reason"] = "CUDA unavailable: CTranslate2 reports 0 devices"

    model_name = _resolve_model(model_arg, cuda_ok=False)
    if cuda_errors:
        runtime["fallback_reason"] = (
            "CUDA float16/int8_float16/int8 failed: "
            + "; ".join(cuda_errors))
    runtime.update(device="cpu", compute_type="int8", model=model_name)
    model = whisper_model(model_name, device="cpu", compute_type="int8",
                          download_root=download_root)
    print(f"Whisper '{model_name}' on CPU", file=sys.stderr, flush=True)
    return model


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    proto_out = sys.stdout
    sys.stdout = sys.stderr   # thư viện in ra stderr, không lẫn vào JSON

    parser = argparse.ArgumentParser()
    parser.add_argument("--audio",      required=True)
    parser.add_argument("--model",      default="auto")
    parser.add_argument("--language",   default="")
    parser.add_argument("--beam-size",  type=int, default=5)
    parser.add_argument("--model-dir",  default="",
                        help="Thư mục cache model; rỗng = HuggingFace default")
    parser.add_argument("--cuda-dll-dir", default="",
                        help="Thư mục torch/lib chứa cublas64_*.dll (Windows)")
    parser.add_argument("--device", choices=("auto", "cpu"), default="auto",
                        help="auto thử CUDA rồi fallback CPU; cpu chỉ dùng CPU")
    args = parser.parse_args()

    # An optional DLL directory may help a Windows installation, but CTranslate2
    # in this venv is the only authority for deciding whether CUDA is attempted.
    if os.name == "nt" and args.cuda_dll_dir:
        if not _try_load_cuda_dlls(args.cuda_dll_dir):
            print("Optional CUDA DLL assist was unavailable", flush=True)

    try:
        from faster_whisper import WhisperModel
    except ImportError as e:
        _die(proto_out, f"faster-whisper chưa cài trong .venv-whisper: {e}")

    download_root = args.model_dir if args.model_dir else None
    runtime = _runtime_metadata()

    try:
        model = _load_whisper_model(WhisperModel, args.model, download_root,
                                    runtime, allow_cuda=args.device != "cpu")
    except Exception as e:
        _die(proto_out, f"Không nạp được model Whisper '{runtime['model'] or args.model}': {e}")

    # Model sẵn sàng
    print(json.dumps({"ready": True, **runtime}), file=proto_out, flush=True)

    # Đọc request từ stdin
    try:
        raw = sys.stdin.readline()
    except (EOFError, OSError):
        _die(proto_out, "stdin đóng trước khi nhận request")

    try:
        req = json.loads(raw)
    except (json.JSONDecodeError, ValueError) as e:
        _die(proto_out, f"Request JSON không hợp lệ: {e}")

    audio_path = req.get("audio") or args.audio
    language   = req.get("language") or args.language or None
    beam_size  = req.get("beam_size", args.beam_size)

    # Normalize language: "zh-CN" → "zh"
    if language:
        language = language.split("-")[0].lower()
        if language == "auto":
            language = None

    try:
        raw_segments, info = model.transcribe(
            audio_path,
            language=language,
            beam_size=beam_size,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 500},
            word_timestamps=True,
        )
    except Exception as e:
        _die(proto_out, f"Lỗi khi nhận dạng: {e}")

    detected_lang = getattr(info, "language", "") or ""
    detected_prob = getattr(info, "language_probability", 0.0)
    if not language and detected_lang:
        print(f"Ngôn ngữ tự nhận: {detected_lang} ({detected_prob:.0%})",
              flush=True)

    seg_id = 0
    for seg in raw_segments:
        text = (seg.text or "").strip()
        if not text:
            continue
        seg_id += 1
        words = []
        for w in (getattr(seg, "words", None) or []):
            words.append({"word": w.word,
                          "start": round(w.start, 3),
                          "end":   round(w.end, 3)})
        out = {
            "seg":   True,
            "id":    seg_id,
            "text":  text,
            "start": round(seg.start, 3),
            "end":   round(seg.end, 3),
            "words": words,
        }
        print(json.dumps(out, ensure_ascii=False), file=proto_out, flush=True)

    print(json.dumps({
        "done":         True,
        "num_segments": seg_id,
        "language":     detected_lang,
        "language_prob": round(detected_prob, 3),
    }), file=proto_out, flush=True)


if __name__ == "__main__":
    main()
