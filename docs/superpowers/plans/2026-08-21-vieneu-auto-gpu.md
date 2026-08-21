# VieNeu Auto GPU Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Let VieNeu select CUDA automatically when its private runtime is capable, batch eligible Vietnamese segments on one GPU model, and safely fall back to the existing ONNX/CPU path.

**Architecture:** The main process resolves an intended backend by probing only `.venv-vieneu`; the worker's ready message is authoritative for actual startup. A GPU run has one worker and supports voice-overridden batch requests, while CPU retains the current pool. A synchronized one-way `auto` fallback replaces the GPU worker with the existing ONNX pool. The pipeline validates cache files, batches only pending VieNeu clips, and leaves CapCut on its current path.

**Tech Stack:** Python 3.10+, VieNeu v3 Turbo, ONNX Runtime, optional PyTorch CUDA, PySide6, pytest.

**Spec:** `docs/2026-08-21-vieneu-auto-gpu.md` and the approved design discussion on 2026-08-21.

## Global Constraints

- `auto`, `cpu`, and `gpu` are the only VieNeu backend modes; `auto` is default.
- Torch is imported only inside `.venv-vieneu` subprocesses.
- GPU means one worker and one model per pipeline video; CPU keeps the current worker-pool behavior.
- CapCut remains individual/API synthesis.
- GPU synths are not retained across videos by `SynthCache`, so a retained model cannot starve the next video’s Demucs run of VRAM.
- Every production behavior is introduced test-first and each phase is committed only after its focused tests pass.

---

### Phase 0: Freeze a compatible upstream runtime

**Files:**
- Modify: `scripts/setup_vieneu.py`
- Test: `tests/test_setup_vieneu.py`

- [ ] Write tests for distinct CPU/GPU installer probes and marker facts.
- [ ] Verify the tests fail because the GPU installer contract does not exist.
- [ ] Pin the audited VieNeu source/version and optional CUDA stack; add a real GPU smoke command that proves `Vieneu(backend="pytorch", device="cuda")` and `infer_batch()` work.
- [ ] Preserve a valid CPU install if the optional GPU command fails.
- [ ] Run `pytest tests/test_setup_vieneu.py -q` and commit `test: lock VieNeu GPU runtime contract`.

### Phase 1: Settings and runtime resolution

**Files:**
- Modify: `autodub/config.py`
- Modify: `.env.example`
- Modify: `autodub_gui/pages/settings_fields.py`
- Create: `autodub/speech/tts/vieneu_runtime.py`
- Test: `tests/test_config.py`
- Test: `tests/test_settings_fields.py`
- Test: `tests/test_vieneu_runtime.py`

- [ ] Add failing tests for default/validated backend mode, batch-size clamping, no probe in CPU mode, CUDA probe success/failure, and forced-GPU failure.
- [ ] Implement config fields and a subprocess-only probe carrying Torch/VieNeu versions, CUDA status, and batch API capability.
- [ ] Resolve a candidate backend without importing Torch in the application process; let worker startup remain authoritative.
- [ ] Run the three focused test files and commit `feat: resolve VieNeu CPU or GPU runtime`.

### Phase 2: Explicit worker protocol and safe outputs

**Files:**
- Modify: `autodub/speech/tts/vieneu_worker.py`
- Test: `tests/test_vieneu_worker_protocol.py`

- [ ] Add failing protocol tests for explicit ONNX/PyTorch constructor arguments, actual ready metadata, per-request voice selection, batch ordering, structured CUDA errors, and atomic writes.
- [ ] Keep enrollment hard-coded to its existing ONNX implementation.
- [ ] Implement explicit `--backend`, `--device`, and `--batch-size` worker arguments plus single and `op=batch` requests.
- [ ] Write all WAVs via same-directory temporary files followed by replace.
- [ ] Run `pytest tests/test_vieneu_worker_protocol.py -q` and commit `feat: add GPU-ready VieNeu worker protocol`.

### Phase 3: Backend-aware synthesizer and fallback

**Files:**
- Modify: `autodub/speech/tts/base.py`
- Modify: `autodub/speech/tts/vieneu_vi.py`
- Modify: `autodub/speech/tts/__init__.py`
- Test: `tests/test_vieneu_synth_backend.py`
- Test: `tests/test_vieneu_synth_batch.py`

- [ ] Add failing tests for one GPU worker, CPU worker count, worker command arguments, lazy authoritative startup, forced-GPU failure, GPU-to-CPU fallback, and voice override.
- [ ] Add `TTSBatchItem`; keep old `synthesize()` behavior as a compatibility wrapper.
- [ ] Serialize pool replacement and wrap GPU startup/render calls with `GPU_LOCK`; do not start GPU warm-up during Demucs work.
- [ ] Implement one-way fallback for `auto` only, retrying only unfinished items through CPU.
- [ ] Run both focused test files and commit `feat: add VieNeu GPU batching and CPU fallback`.

### Phase 4: Pipeline scheduling and lifecycle

**Files:**
- Modify: `autodub/pipeline.py`
- Modify: `autodub/speech/tts/__init__.py`
- Test: `tests/test_pipeline_vieneu_batch.py`
- Test: `tests/test_batch.py`

- [ ] Add failing tests for valid WAV cache detection, 70 pending items becoming `32,32,6`, mixed offline voices using one synth, CapCut remaining individual, order preservation, cancellation, and no retained GPU synth across batch videos.
- [ ] Validate cache with WAV duration rather than only non-zero size.
- [ ] Batch pending offline VieNeu items by resolved voice and reassemble results by original index; preserve the old ThreadPool path for CPU/non-batch synthesis.
- [ ] Make GPU synth lifecycle per-video while preserving existing CPU `SynthCache` reuse.
- [ ] Run `pytest tests/test_pipeline_vieneu_batch.py tests/test_batch.py -q` and commit `feat: batch pending VieNeu segments on GPU`.

### Phase 5: User-facing install, diagnostics, and docs

**Files:**
- Modify: `cai_dat.bat`
- Modify: `README.md`
- Modify: `.env.example`
- Modify: `autodub/speech/tts/vieneu_vi.py`
- Test: `tests/test_vieneu_synth_backend.py`

- [ ] Add tests for one backend-selection log and fallback diagnostic where behavior is observable.
- [ ] Keep normal installation CPU-only; print the opt-in `setup_vieneu.py --gpu` command.
- [ ] Document backend modes, batch-size guidance, CPU-only behavior, and troubleshooting command.
- [ ] Run focused tests and commit `docs: document VieNeu GPU runtime`.

### Phase 6: Regression and hardware verification

**Files:** No planned production changes.

- [ ] Run the focused feature tests and `py -m pytest -q`.
- [ ] Run `py -m compileall autodub autodub_gui scripts tests`.
- [ ] Verify `git grep -n "import torch" -- autodub autodub_gui` has no direct main-process Torch import.
- [ ] Execute and record the CPU, CUDA auto, forced CPU, forced-GPU failure, OOM fallback, resume cache, mixed-voice, and CapCut hardware matrix.
- [ ] Commit only documentation/results created by this phase.
