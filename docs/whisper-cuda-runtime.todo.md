# VoxDub Whisper CUDA Runtime TODO

Generated: 2026-08-11
Branch: `fix/Whisper-gpu`
Mode: Autoplan HOLD SCOPE, engineering-heavy review

## Problem Statement

Whisper in VoxDub currently runs in `.venv-whisper`, but GPU capability is still gated by `.venv-gpu` and Torch CUDA DLL discovery. On the current machine, `.venv-whisper` can see CUDA through CTranslate2:

```text
.venv-whisper\Scripts\python.exe
CTranslate2: 4.8.1
CUDA GPUs: 1
CUDA compute: {'float16', 'int8_float16', ...}
```

At the same time, `.venv-gpu` is absent, so current VoxDub logic returns:

```text
_enable_cuda_dlls = False
asr_will_use_gpu = False
whisper_venv_configured = False
```

Root cause: the source of truth for Whisper CUDA is wrong. Whisper capability must be decided by the runtime that actually runs Whisper: `.venv-whisper` and its installed CTranslate2/faster-whisper stack.

## Scope

In scope:

- Make the Whisper worker choose CUDA by probing and loading through `.venv-whisper`.
- Preserve CPU fallback and explicit user model choices.
- Report actual runtime metadata from worker to parent process.
- Align Demucs/ASR scheduling with Whisper's real CUDA capability.
- Fix Whisper installer/smoke marker so CPU-ready and CUDA-ready are separate facts.
- Fix batch/cache behavior so it does not silently bypass the corrected worker path.
- Add automated tests and manual Windows/NVIDIA verification.

Not in scope for the first implementation:

- Redesigning the GUI settings page.
- Changing Demucs implementation beyond scheduler/coupling boundaries.
- Changing Paraformer behavior except preserving its CPU-only scheduling rule.
- Refactoring all GPU locking architecture globally.

Deferred but tracked:

- UI diagnostic panel for Whisper runtime.
- Alignment CUDA decoupling in `autodub/speech/align.py`, unless implementation touches shared helpers in a way that makes it cheap and safe.

## Existing Code Map

Primary ASR files:

- `autodub/speech/asr_whisper_worker.py`
  - Runs inside `.venv-whisper`.
  - Currently gates CUDA with `--cuda-dll-dir`.
  - Currently emits only `{"ready": true}`.
  - Currently changes explicit model to `medium` on GPU fallback in one path.

- `autodub/speech/transcriber.py`
  - Owns in-process Whisper load, subprocess launch, `WhisperCache`, and `asr_will_use_gpu()`.
  - `_enable_cuda_dlls()` uses `.venv-gpu`.
  - Subprocess path passes CUDA DLL dir from `.venv-gpu`.

- `autodub/pipeline.py`
  - Starts background separation before ASR.
  - Allows Demucs/ASR overlap only when `asr_will_use_gpu()` predicts ASR CPU.

- `scripts/setup_whisper.py`
  - Creates `.venv-whisper`.
  - Installs `faster-whisper<2.0`.
  - Runs smoke test and writes `models/whisper/installed_ok.json`.
  - Current smoke test sends empty stdin although worker expects JSON.

Secondary related files:

- `autodub/config.py`
  - `Settings.resolved_whisper_model(cuda_available)` already models `auto -> large-v3/medium`.
  - `whisper_venv_configured()` depends on `installed_ok.json`.

- `autodub/utils.py`
  - `GPU_VENVS = (".venv-gpu",)` is valid for Demucs/Torch, but misleading for Whisper.

- `autodub/media/vocal_separator.py`
  - `.venv-gpu` remains the Demucs GPU runtime.

- `autodub/speech/align.py`
  - Still uses `_enable_cuda_dlls()` for Whisper alignment; track explicitly.

## Architecture Target

```text
                 parent process
        autodub.speech.transcriber
                         |
                         | spawn
                         v
              .venv-whisper python.exe
        autodub/speech/asr_whisper_worker.py
                         |
        +----------------+----------------+
        | probe ctranslate2 in this venv  |
        | try WhisperModel(device="cuda") |
        | fallback to CPU if needed       |
        +----------------+----------------+
                         |
                         v
        ready metadata: model/device/compute/runtime
                         |
                         v
              parent logs actual runtime
```

Scheduling prediction:

```text
Pipeline needs to know if ASR may use GPU before ASR starts.

Paraformer zh configured
  -> ASR CPU
  -> Demucs GPU overlap allowed

Whisper
  -> probe .venv-whisper CTranslate2 once per process
  -> if CUDA load likely: treat ASR as GPU
  -> if CUDA unavailable: treat ASR as CPU

Actual truth still comes from worker ready metadata.
If prediction and actual metadata disagree, log a warning and prefer safety next time.
```

## Phase 0 - Baseline And Safety Harness

Goal: Capture the current failure mode and keep implementation bounded.

Tasks:

- [ ] Record `.venv-whisper` probe output:

```bat
.venv-whisper\Scripts\python.exe -c "import sys, ctranslate2; print(sys.executable); print('CTranslate2:', ctranslate2.__version__); print('CUDA GPUs:', ctranslate2.get_cuda_device_count()); print('CUDA compute:', ctranslate2.get_supported_compute_types('cuda'))"
```

- [ ] Record NVIDIA status:

```bat
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
```

- [ ] Record current app-side prediction:

```bat
python -c "from autodub.config import Settings; from autodub.speech.transcriber import _enable_cuda_dlls, asr_will_use_gpu; s=Settings.load(); s.asr_engine='whisper'; print(_enable_cuda_dlls()); print(asr_will_use_gpu(s, 'en')); print(s.whisper_venv_configured())"
```

- [ ] Save these outputs in the PR description or implementation notes.

Acceptance criteria:

- [ ] Baseline proves whether `.venv-whisper` sees CUDA.
- [ ] Baseline proves whether parent process currently predicts CPU/GPU.
- [ ] No production code changed in this phase.

## Phase 1 - Fix Worker Runtime Selection

Goal: Make `asr_whisper_worker.py` the source of truth for Whisper CUDA.

Files:

- `autodub/speech/asr_whisper_worker.py`

Implementation tasks:

- [ ] Add a small internal runtime metadata structure:

```python
{
    "python": sys.executable,
    "ctranslate2": "...",
    "cuda_devices": 0,
    "cuda_compute": [],
    "device": "cpu",
    "compute_type": "int8",
    "model": "medium",
    "fallback_reason": "",
}
```

- [ ] Import `ctranslate2` after `faster_whisper` import succeeds, or independently if available.
- [ ] Probe:
  - `ctranslate2.__version__`
  - `ctranslate2.get_cuda_device_count()`
  - `ctranslate2.get_supported_compute_types("cuda")`
- [ ] Treat `--cuda-dll-dir` only as an optional Windows DLL assist, not as a GPU gate.
- [ ] Resolve model by intended device:
  - `auto + CUDA attempt -> large-v3`
  - `auto + CPU fallback -> medium`
  - explicit model -> preserve exact model name across fallback
- [ ] Try CUDA compute types in this order:
  - `float16`
  - `int8_float16`
  - `int8`
- [ ] Consider CUDA successful only after `WhisperModel(..., device="cuda", compute_type=...)` loads.
- [ ] If every CUDA attempt fails, load CPU `compute_type="int8"`.
- [ ] Log every failed CUDA compute attempt to stderr.
- [ ] Never crash when CUDA probe itself fails; convert probe failure into diagnostic metadata and continue CPU fallback.

Acceptance criteria:

- [ ] On CUDA-capable `.venv-whisper`, worker attempts GPU even without `.venv-gpu`.
- [ ] If `float16` succeeds, selected runtime is `large-v3/cuda/float16` for `model=auto`.
- [ ] If `float16` fails and `int8_float16` succeeds, selected runtime is CUDA `int8_float16`.
- [ ] If all CUDA attempts fail, selected runtime is CPU `int8`.
- [ ] Explicit `--model large-v3` falls back to `large-v3/cpu/int8`, not `medium`.

## Phase 2 - Extend Worker Protocol And Parent Logging

Goal: Parent process logs the runtime that actually loaded, not what it guessed.

Files:

- `autodub/speech/asr_whisper_worker.py`
- `autodub/speech/transcriber.py`

Protocol change:

Worker ready message must become:

```json
{
  "ready": true,
  "python": "D:\\python_code\\voxdub\\.venv-whisper\\Scripts\\python.exe",
  "model": "large-v3",
  "device": "cuda",
  "compute_type": "float16",
  "ctranslate2": "4.8.1",
  "cuda_devices": 1,
  "cuda_compute": ["float16", "int8_float16", "int8"]
}
```

Fallback example:

```json
{
  "ready": true,
  "model": "medium",
  "device": "cpu",
  "compute_type": "int8",
  "ctranslate2": "4.8.1",
  "cuda_devices": 1,
  "fallback_reason": "CUDA float16/int8_float16/int8 failed"
}
```

Implementation tasks:

- [ ] Parent accepts old `{"ready": true}` only if needed for backward compatibility during tests; new worker must emit metadata.
- [ ] Parent logs at INFO:
  - Python executable.
  - Model.
  - Device.
  - Compute type.
  - CTranslate2 version.
  - CUDA device count.
  - Fallback reason, if any.
- [ ] Worker stderr lines can stay DEBUG in parent, but runtime summary must be INFO.
- [ ] If scheduler predicted ASR CPU but worker reports CUDA, log WARNING because Demucs overlap decision may have been unsafe.
- [ ] If scheduler predicted ASR GPU but worker reports CPU, log INFO/WARNING because performance could have been improved by overlap.

Acceptance criteria:

- [ ] `logs/voxdub.log` is enough to answer: CPU or GPU, model, compute type, CTranslate2 version.
- [ ] Fallback is visible without checking Task Manager.
- [ ] JSON protocol remains line-delimited and compatible with segment streaming.

## Phase 3 - Replace Scheduler Probe

Goal: `asr_will_use_gpu()` should predict Whisper GPU based on `.venv-whisper`, not `.venv-gpu`.

Files:

- `autodub/speech/transcriber.py`
- `autodub/pipeline.py`
- `tests/test_asr_gpu_probe.py`

Implementation tasks:

- [ ] Add `whisper_cuda_available(settings: Settings) -> bool`.
- [ ] Run subprocess with `settings.whisper_venv_python_path()`:

```bat
.venv-whisper\Scripts\python.exe -c "import ctranslate2; print(ctranslate2.get_cuda_device_count()); print(ctranslate2.get_supported_compute_types('cuda'))"
```

- [ ] Cache result per process:

```python
_WHISPER_CUDA_PROBE: bool | None = None
```

- [ ] Include timeout, no console window, and robust exception handling.
- [ ] Return `False` if `.venv-whisper` is not configured.
- [ ] Keep Paraformer rule:
  - `asr_engine == "paraformer"`
  - language starts with `zh`
  - `settings.paraformer_configured()`
  - result is CPU, so `asr_will_use_gpu()` returns `False`.
- [ ] For all other ASR paths, use the new Whisper probe.
- [ ] Update pipeline comments to say `.venv-whisper` prediction, not cuBLAS from `.venv-gpu`.

Important caveat:

`get_cuda_device_count() > 0` is a scheduler prediction, not final truth. Worker load success remains final truth.

Acceptance criteria:

- [ ] `asr_will_use_gpu()` returns `True` on this machine when `.venv-whisper` sees CUDA.
- [ ] Pipeline does not overlap Demucs GPU with Whisper GPU.
- [ ] Pipeline can overlap Demucs GPU with Whisper CPU/Paraformer CPU.
- [ ] Tests mock subprocess probe rather than `_enable_cuda_dlls()`.

## Phase 4 - Fix Installer And Capability Marker

Goal: `scripts/setup_whisper.py` should prove CPU readiness and separately record CUDA capability.

Files:

- `scripts/setup_whisper.py`
- `autodub/config.py`
- tests for marker compatibility if added

Implementation tasks:

- [ ] Fix smoke test stdin. Worker expects one JSON request, so send:

```json
{"audio": "path/to/smoke_test.wav", "language": "zh", "beam_size": 1}
```

- [ ] CPU smoke is mandatory.
- [ ] CUDA smoke is a capability test:
  - If NVIDIA/CTranslate2 CUDA is present and load succeeds, record CUDA ready.
  - If CUDA fails but CPU passes, installation still succeeds with CUDA unavailable.
- [ ] Write marker with separated facts:

```json
{
  "ok": true,
  "backend": "faster-whisper",
  "ctranslate2": "4.8.1",
  "cpu": {
    "ok": true,
    "compute_type": "int8"
  },
  "cuda": {
    "available": true,
    "device_count": 1,
    "load_ok": true,
    "compute_type": "float16"
  }
}
```

- [ ] Keep `Settings.whisper_venv_configured()` checking only install validity, not CUDA readiness.
- [ ] Add helper if needed to read marker later, but do not let stale marker override live runtime probe.

Acceptance criteria:

- [ ] Running setup creates `models/whisper/installed_ok.json` after CPU smoke pass.
- [ ] Marker distinguishes "Whisper installed" from "Whisper CUDA usable".
- [ ] Existing installs without new marker shape either continue working or force re-smoke with clear message.

## Phase 5 - Resolve Batch And WhisperCache Behavior

Goal: Batch must not bypass the corrected `.venv-whisper` behavior.

Files:

- `autodub/batch.py`
- `autodub/speech/transcriber.py`
- tests around cache behavior

Current risk:

`batch.py` creates `WhisperCache` for multi-video runs. `transcribe()` uses subprocess only when `whisper_cache is None`; with cache present, it falls back to in-process `_load_whisper_model()`. That path depends on the main Python environment and `_enable_cuda_dlls()`, so batch can behave differently from single-run.

Preferred implementation:

- [ ] Disable `WhisperCache` when `.venv-whisper` is configured.
- [ ] Keep subprocess worker as the canonical path for packaged/runtime use.
- [ ] Keep in-process path only for dev fallback when `.venv-whisper` is not configured.
- [ ] If retaining cache is important later, implement a separate persistent worker/cache design as a later feature.

Alternative implementation, only if batch performance requires it now:

- [ ] Introduce `WhisperWorkerCache` that keeps a worker process alive across videos.
- [ ] This is more complex and should not be mixed into the first fix unless benchmark proves it is necessary.

Acceptance criteria:

- [ ] Single-run and batch use the same runtime selection rules.
- [ ] Batch no longer silently runs CPU because `.venv-gpu` is missing.
- [ ] Packaged app does not require faster-whisper in the main executable environment.

## Phase 6 - Reduce Torch/Demucs Coupling

Goal: Make naming and ownership reflect reality.

Files:

- `autodub/utils.py`
- `autodub/speech/transcriber.py`
- `autodub/media/vocal_separator.py`
- optionally `autodub/speech/align.py`

Implementation tasks:

- [ ] Update `utils.py` comments so `.venv-gpu` is described as Torch/Demucs runtime, not Whisper source-of-truth.
- [ ] Stop importing `gpu_venv_dir()` in Whisper subprocess path unless used only for optional DLL assist.
- [ ] Rename or narrow `_enable_cuda_dlls()` if it remains:
  - acceptable: `_enable_torch_cuda_dlls_for_inprocess_whisper()`
  - acceptable: `_try_load_torch_cuda_dlls()`
- [ ] Decide explicit policy for `align.py`:
  - Option A: leave as-is and add TODO note.
  - Option B: reuse new CTranslate2 probe/load helper if simple.

Recommendation:

Use Option A in the first PR unless shared helper extraction makes Option B trivial. Alignment is related but not the root bug for ASR scheduling.

Acceptance criteria:

- [ ] `.venv-gpu` is only authoritative for Demucs/Torch.
- [ ] `.venv-whisper` is authoritative for Whisper/CTranslate2.
- [ ] Comments and function names no longer imply Torch CUDA equals Whisper CUDA.

## Phase 7 - Automated Tests

Goal: Lock the behavior without needing a real GPU in CI.

Test files:

- `tests/test_asr_gpu_probe.py`
- new `tests/test_whisper_worker_runtime.py`
- optional `tests/test_setup_whisper_marker.py`

Required tests:

- [ ] Model resolver:
  - `auto + gpu -> large-v3`
  - `auto + cpu -> medium`
  - `explicit large-v3 + gpu -> large-v3`
  - `explicit large-v3 + cpu fallback -> large-v3`

- [ ] Worker fallback order using mocked `WhisperModel`:
  - `float16` fail, `int8_float16` success -> CUDA `int8_float16`
  - all CUDA fail -> CPU `int8`
  - CUDA probe exception -> CPU fallback with diagnostic

- [ ] Ready protocol:
  - includes `device`
  - includes `compute_type`
  - includes `model`
  - includes `ctranslate2`
  - includes `cuda_devices`

- [ ] Scheduler:
  - Paraformer zh configured -> `False`
  - Paraformer wrong language -> Whisper probe result
  - Paraformer missing -> Whisper probe result
  - Whisper probe true -> `True`
  - Whisper probe false -> `False`
  - probe called once due to cache

- [ ] Installer smoke protocol:
  - setup sends valid JSON request to worker
  - marker separates CPU and CUDA facts

Test strategy notes:

- Do not download real Whisper models in unit tests.
- Do not require a real NVIDIA GPU in CI.
- Use subprocess mocking or function extraction to keep tests deterministic.
- A manual GPU test remains required for actual CUDA verification.

Acceptance criteria:

- [ ] Existing tests still pass.
- [ ] New tests fail against old behavior.
- [ ] New tests pass after implementation.

## Phase 8 - Manual Windows NVIDIA Verification

Goal: Prove that the fix uses real GPU hardware, not just code paths.

Environment:

- Windows 10/11.
- NVIDIA GPU.
- `.venv-whisper` installed.
- Test audio/video with enough speech for ASR to run at least 30 seconds.

Commands:

```bat
nvidia-smi -l 1
```

Run one VoxDub ASR job with no cached transcript.

GPU pass criteria:

- [ ] `logs/voxdub.log` shows:
  - `device=cuda`
  - `compute_type=float16` or accepted fallback compute
  - `model=large-v3` when `WHISPER_MODEL=auto`
  - CTranslate2 version
  - CUDA device count
- [ ] `.venv-whisper\Scripts\python.exe` appears in `nvidia-smi`.
- [ ] GPU VRAM rises during ASR.
- [ ] ASR completes successfully.

CPU fallback pass criteria:

- [ ] Force CUDA failure or test no-CUDA machine.
- [ ] Log shows CPU fallback with reason.
- [ ] ASR completes using CPU `int8`.
- [ ] `auto` resolves to `medium` only for CPU fallback.

Scheduler pass criteria:

- [ ] Whisper GPU + Demucs GPU does not overlap.
- [ ] Whisper CPU + Demucs GPU may overlap.
- [ ] Paraformer zh + Demucs GPU may overlap.

## Phase 9 - Benchmark

Goal: Ensure correctness does not hide a severe performance regression.

Use the same input file for all runs.

Record:

- [ ] Audio/video duration.
- [ ] Model.
- [ ] Device.
- [ ] Compute type.
- [ ] Beam size.
- [ ] ASR wall time.
- [ ] Peak VRAM.
- [ ] CPU utilization notes.

Benchmark cases:

- [ ] `auto -> large-v3 / cuda / float16`
- [ ] forced CPU `medium / cpu / int8`
- [ ] explicit `large-v3` fallback behavior if CUDA disabled

Acceptance criteria:

- [ ] GPU path shows expected VRAM usage.
- [ ] GPU path is materially faster than comparable CPU model path, or any exception is documented.
- [ ] No benchmark uses different input files.

## Phase 10 - Optional UI Diagnostics

Goal: Reduce support burden for non-technical users.

This phase is deferred from the first fix unless time allows.

Possible UI copy:

```text
Whisper
OK .venv-whisper
OK faster-whisper
OK CTranslate2 4.8.1
OK NVIDIA CUDA: 1 GPU
Default: large-v3 / CUDA / float16
```

CPU state:

```text
Whisper
OK .venv-whisper
OK faster-whisper
WARN CUDA not available
Default: medium / CPU / int8
```

Acceptance criteria:

- [ ] User can tell CPU vs GPU without opening terminal.
- [ ] UI reads actual runtime/probe data, not `.venv-gpu`.
- [ ] Error state includes problem, cause, and next action.

## Commit Plan

Commit 1:

```text
fix(asr): let whisper worker select CUDA from its own runtime
```

- Phase 1 worker model loading.
- Preserve explicit model fallback.
- Basic unit tests for resolver/load order.

Commit 2:

```text
fix(asr): report actual whisper runtime metadata
```

- Phase 2 ready protocol.
- Parent INFO logs.
- Protocol tests.

Commit 3:

```text
fix(pipeline): schedule demucs against whisper cuda probe
```

- Phase 3 scheduler probe.
- Updated `test_asr_gpu_probe.py`.

Commit 4:

```text
fix(setup): verify whisper install and cuda capability separately
```

- Phase 4 setup smoke fix.
- New marker shape.

Commit 5:

```text
fix(batch): keep whisper batch runs on the canonical runtime
```

- Phase 5 batch/cache policy.
- Tests for runtime path selection.

Commit 6:

```text
test(asr): cover whisper cuda fallback and runtime diagnostics
```

- Any remaining test coverage.
- Manual verification notes can be in PR body rather than committed if no docs update is needed.

## Definition Of Done

- [ ] `.venv-whisper` CUDA availability causes VoxDub to actually try `device="cuda"`.
- [ ] CUDA success runs Whisper on GPU.
- [ ] `float16` is preferred.
- [ ] `int8_float16` and `int8` are GPU fallback compute types.
- [ ] CPU fallback does not crash.
- [ ] `WHISPER_MODEL=auto` chooses `large-v3` only when CUDA load succeeds.
- [ ] `WHISPER_MODEL=auto` chooses `medium` when final runtime is CPU.
- [ ] Explicit model names are not silently changed during fallback.
- [ ] Parent log shows actual device/model/compute/runtime metadata.
- [ ] Scheduler and worker no longer disagree in normal stable environments.
- [ ] Demucs GPU does not run in parallel with Whisper GPU.
- [ ] Demucs GPU may overlap with Whisper CPU or Paraformer CPU.
- [ ] Installer marker separates CPU readiness from CUDA readiness.
- [ ] Batch behavior matches single-run behavior.
- [ ] Automated tests cover resolver, fallback, protocol, scheduler, setup marker, and batch path.
- [ ] Manual Windows/NVIDIA verification confirms GPU VRAM activity.
- [ ] No code depends on `.venv-gpu` as the sole source of truth for `.venv-whisper` CUDA.

## Risks And Mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| CTranslate2 reports CUDA devices but model load fails | False scheduler prediction | Treat worker load as final truth; log mismatch; CPU fallback |
| Setup smoke downloads large model during tests | Slow CI/dev loop | Unit-test logic with mocks; manual smoke for real install |
| Batch loses Whisper model reuse performance | Slower multi-video runs | Prefer correctness first; benchmark; add persistent worker later if needed |
| Explicit model CPU fallback is too slow | User waits long time | Preserve explicit intent; log warning; document `auto` recommendation |
| Old marker format breaks configured detection | Whisper subprocess skipped | Keep compatibility or regenerate marker with clear setup action |
| GPU lock is held too broadly | Pipeline stalls | Keep lock around GPU load/worker critical sections only; do not lock full ASR unless current code already requires it |

## Decision Audit Trail

| # | Phase | Decision | Classification | Principle | Rationale | Rejected |
|---|---|---|---|---|---|---|
| 1 | CEO | Hold scope around Whisper runtime correctness | Auto-decided | Directly solve user pain | Root cause is runtime source-of-truth, not feature breadth | UI diagnostics in first PR |
| 2 | Eng | Make `.venv-whisper` the authoritative Whisper CUDA runtime | Auto-decided | Boring, explicit architecture | Worker runs there; CTranslate2 lives there | `.venv-gpu`/Torch DLL as gate |
| 3 | Eng | Preserve explicit model on CPU fallback | Auto-decided | Respect user intent | `auto` may adapt; explicit config must not be silently rewritten | Always fallback to medium |
| 4 | Eng | Disable or bypass in-process `WhisperCache` when `.venv-whisper` is configured | Auto-decided | Same path for same behavior | Batch must not differ from single-run | Keep current batch cache unchanged |
| 5 | DX | Fix installer marker and smoke JSON before relying on configured state | Auto-decided | Time-to-working matters | Current marker can be absent because smoke protocol is wrong | Treat CUDA smoke as install success gate |

## Autoplan Review Summary

CEO review:

- Verdict: The plan solves a real user-facing performance and correctness issue.
- Scope posture: HOLD SCOPE. Avoid turning this into a GUI/support redesign until runtime correctness is fixed.
- Key product outcome: users with valid NVIDIA/CTranslate2 CUDA should actually get GPU Whisper without installing unrelated `.venv-gpu`.

Design review:

- Skipped for first implementation because there is no required UI change in the core fix.
- Deferred phase exists for a settings/system diagnostic panel.

Engineering review:

- Main architectural gap in the original plan was batch/cache behavior.
- Secondary gap was setup smoke protocol.
- Tertiary gap was alignment using the old helper.
- The implementation should keep worker load as final truth and scheduler probe as prediction only.

DX review:

- Developer-facing surface is installer/setup and logs.
- Error messages must state problem, cause, and next action.
- Logs must be usable by support without asking the user to inspect Task Manager.

## GSTACK REVIEW REPORT

| Run | Status | Findings |
|---|---|---|
| CEO | clean | Core scope is right; UI diagnostic deferred |
| Design | skipped | No first-PR UI scope |
| Engineering | issues_absorbed | Added batch/cache, setup smoke, explicit model, scheduler prediction caveat |
| DX | issues_absorbed | Added marker schema, log requirements, actionable fallback diagnostics |

VERDICT: APPROVED PLAN FOR IMPLEMENTATION

NO UNRESOLVED DECISIONS
