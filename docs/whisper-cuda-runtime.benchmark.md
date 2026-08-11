# Whisper CUDA Runtime Benchmark

Recorded 2026-08-11. Every case used the same first 30.0 seconds of a real
16 kHz mono Chinese source WAV, with beam size 1 and warm model files. GPU
memory is sampled from `nvidia-smi --query-gpu=memory.used` and CPU figures
are whole-machine samples, so they are comparative notes rather than a
per-process profile.

| Case | Actual runtime | ASR wall time | Peak GPU memory | CPU average / peak | Segments |
| --- | --- | ---: | ---: | ---: | ---: |
| `auto` | `large-v3 / cuda / float16` | 8.065 s | 5,006 MiB (758 MiB baseline) | 22.3% / 35.1% | 14 |
| forced CPU `auto` | `medium / cpu / int8` | 14.167 s | 881 MiB (no increase) | 47.3% / 72.2% | 13 |
| forced CPU explicit `large-v3` | `large-v3 / cpu / int8` | 24.546 s | 866 MiB (no material increase) | 44.9% / 79.0% | 14 |

The GPU `auto` path was 1.76× faster than the forced-CPU `auto` path despite
running the larger `large-v3` model. It visibly allocated about 4.25 GiB of
additional VRAM and completed successfully, so no performance exception is
needed for this environment.

The explicit-model CPU result also confirms the intended fallback policy:
`large-v3` stays `large-v3`; only `auto` adapts to `medium` on CPU.
