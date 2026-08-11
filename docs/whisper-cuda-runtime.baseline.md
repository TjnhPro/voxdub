# Whisper CUDA Runtime Baseline

Recorded 2026-08-11 on branch `fix/Whisper-gpu`, before production changes.

## `.venv-whisper` CTranslate2 probe

```text
D:\python_code\voxdub\.venv-whisper\Scripts\python.exe
CTranslate2: 4.8.1
CUDA GPUs: 1
CUDA compute: {'int8_float32', 'int8_float16', 'float32', 'float16', 'int8_bfloat16', 'int8', 'bfloat16'}
```

## NVIDIA status

```text
NVIDIA GeForce RTX 4060 Ti, 16380 MiB, 610.62
```

## Current parent-process prediction

```text
_enable_cuda_dlls(): False
asr_will_use_gpu(Settings(asr_engine='whisper'), 'en'): False
whisper_venv_configured(): False
```

This establishes the failure mode: the runtime that executes Whisper detects
CUDA, while the parent-process Torch/.venv-gpu gate predicts CPU.
