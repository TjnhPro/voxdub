# Whisper CUDA Runtime: Manual Windows/NVIDIA Verification

Recorded 2026-08-11 on Windows with NVIDIA GeForce RTX 4060 Ti (16,380 MiB),
driver 610.62, `.venv-whisper`, and CTranslate2 4.8.1.

## Installation and scheduler probe

`python scripts/setup_whisper.py` passed both required CPU smoke and optional
CUDA smoke. The generated `models/whisper/installed_ok.json` records:

```json
{
  "cpu": {"ok": true, "compute_type": "int8"},
  "cuda": {"available": true, "device_count": 1, "load_ok": true,
            "compute_type": "float16"}
}
```

After installation, `whisper_cuda_available(settings)` and
`asr_will_use_gpu(settings, "en")` both returned `True`.

## GPU ASR pass

The worker transcribed the first 30 seconds of a real Chinese source audio
with `--model auto --beam-size 1`:

```text
python       D:\python_code\voxdub\.venv-whisper\Scripts\python.exe
model        large-v3
device       cuda
compute_type float16
ctranslate2  4.8.1
cuda_devices 1
segments     14
```

GPU memory rose from 758 MiB to 5,006 MiB during the run, proving that the
worker used CUDA rather than only traversing a CPU code path.

## CPU fallback pass

CUDA was explicitly disabled through the worker's test-only `--device cpu`
mode. Both runs completed on the same 30-second input:

| Requested model | Actual model | Device / compute | Fallback reason | Segments |
| --- | --- | --- | --- | --- |
| `auto` | `medium` | `cpu / int8` | CUDA disabled by request | 13 |
| `large-v3` | `large-v3` | `cpu / int8` | CUDA disabled by request | 14 |

This confirms CPU fallback completes, adapts only `auto` to `medium`, and
preserves an explicit model name.

## Scheduler pass

The automated scheduler tests cover the three overlap decisions:

- Whisper CUDA prediction blocks Demucs GPU overlap.
- Whisper CPU prediction permits Demucs GPU overlap.
- Configured Chinese Paraformer is always predicted CPU and permits overlap.

The full test suite passed after these checks.
