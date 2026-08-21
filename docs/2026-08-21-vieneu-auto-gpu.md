# VieNeu Auto GPU Fallback Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Mở rộng VoxDub để VieNeu hỗ trợ `auto | cpu | gpu`, tự dùng NVIDIA CUDA khi phù hợp, batch nhiều segment trên GPU, và tự fallback sang CPU/ONNX trong chế độ `auto` mà không làm hỏng cache/resume hiện tại.

**Architecture:** Giữ nguyên CPU path hiện tại làm đường an toàn. Thêm một lớp runtime resolver trong process chính để probe CUDA bên trong `.venv-vieneu` mà không import Torch vào app chính; `auto` chọn PyTorch/GPU khi probe thành công, còn không thì ONNX/CPU. GPU dùng đúng một worker VieNeu và `infer_batch()` theo lô; CPU tiếp tục dùng nhiều ONNX worker. Nếu GPU fail khi startup hoặc gặp lỗi CUDA nghiêm trọng trong lúc chạy và người dùng chọn `auto`, synthesizer đóng GPU worker, dựng lại CPU pool và retry phần việc chưa hoàn tất.

**Tech Stack:** Python 3.10+, VieNeu v3 Turbo, ONNX Runtime CPU, PyTorch CUDA, `transformers`, subprocess JSON-lines worker protocol, PySide6, pytest.

**Spec:** Thiết kế đã duyệt trong cuộc trao đổi ngày 2026-08-21: `auto` không khóa cứng backend, GPU dùng batching thật, CPU là fallback an toàn.

## Global Constraints

- `VIENEU_BACKEND=auto` là mặc định; giá trị hợp lệ: `auto`, `cpu`, `gpu`.
- `auto`: ưu tiên GPU khi `.venv-vieneu` có Torch CUDA và `torch.cuda.is_available()` là true; fallback CPU nếu probe fail, GPU startup fail, worker GPU chết lặp lại, CUDA OOM, hoặc lỗi runtime CUDA tương đương.
- `cpu`: ép ONNX/CPU; không probe Torch và không yêu cầu GPU package.
- `gpu`: ép PyTorch/CUDA; nếu GPU không dùng được thì fail rõ ràng, không âm thầm đổi sang CPU.
- `VIENEU_GPU_BATCH_SIZE=32`; clamp 1..64. Chỉ áp dụng cho PyTorch/GPU.
- `VIENEU_MAX_WORKERS` chỉ áp dụng cho CPU/ONNX. GPU luôn đúng 1 worker process để tránh nhân bản model/VRAM.
- Default installer vẫn phải cài được CPU-only, torch-free như hiện tại. GPU install là opt-in (`scripts/setup_vieneu.py --gpu`).
- CPU code path hiện tại phải tiếp tục chạy và giữ behavior/cache/resume hiện có.
- Không import `torch` trong process GUI/main app; mọi probe GPU phải chạy qua interpreter của `.venv-vieneu`.
- Không bundle Torch/CUDA vào executable chính; chúng chỉ sống trong `.venv-vieneu`.
- Batch GPU phải giữ đúng thứ tự segment và không render lại WAV cache hợp lệ.
- Một GPU model phải phục vụ được nhiều VieNeu voice trong cùng run; không mở thêm GPU process cho từng giọng phụ.
- CapCut voice vẫn đi đường cũ; không đưa vào VieNeu GPU batch.
- Mọi thay đổi thực hiện theo TDD: test fail trước, code tối thiểu sau, chạy test mục tiêu rồi test suite liên quan, commit nhỏ theo phase.

---

## Phase 0 — Baseline, worktree và contract freeze

### Task 0.1: Tạo môi trường triển khai cô lập và ghi baseline

**Files:**
- No code changes.
- At implementation time create worktree/branch: `feature/vieneu-auto-gpu`.

**Interfaces frozen by this task:**

```python
# autodub/config.py
Settings.vieneu_backend: str          # "auto" | "cpu" | "gpu"
Settings.vieneu_gpu_batch_size: int   # 1..64

# autodub/speech/tts/vieneu_runtime.py
@dataclass(frozen=True)
class VieNeuGPUProbe:
    available: bool
    device_name: str = ""
    torch_version: str = ""
    cuda_version: str = ""
    error: str = ""

@dataclass(frozen=True)
class VieNeuBackendDecision:
    requested: str                    # auto|cpu|gpu
    backend: str                      # onnx|pytorch
    device: str                       # cpu|cuda
    reason: str

class VieNeuBackendError(RuntimeError):
    pass

def probe_vieneu_gpu(settings: Settings) -> VieNeuGPUProbe: ...
def resolve_vieneu_backend(settings: Settings) -> VieNeuBackendDecision: ...
def is_gpu_runtime_error(message: str) -> bool: ...

# autodub/speech/tts/base.py
@dataclass(frozen=True)
class TTSBatchItem:
    text: str
    output_path: str

# autodub/speech/tts/vieneu_vi.py
VieNeuSynthesizer.batch_synthesis_enabled: bool
VieNeuSynthesizer.batch_size: int
VieNeuSynthesizer.active_backend: str  # "onnx" | "pytorch"

def synthesize_batch(
    self,
    items: list[TTSBatchItem],
    *,
    voice_name: str | None = None,
) -> list[TTSResult]: ...
```

- [ ] **Step 1:** Create isolated worktree using `superpowers:using-git-worktrees`.
- [ ] **Step 2:** Run baseline tests:

```bash
pytest -q
```

- [ ] **Step 3:** Run focused current TTS/config tests and record results in implementation notes:

```bash
pytest tests/test_config.py tests/test_settings_fields.py tests/test_voices.py -q
```

- [ ] **Step 4:** Do not change behavior yet. Commit only if a plan/spec file is intentionally added to the repo.

**Exit gate:** baseline failures are known before feature work starts; the exact interfaces above are not renamed in later phases.

---

## Phase 1 — Configuration and GPU capability resolver

### Task 1.1: Add `auto|cpu|gpu` settings without touching worker behavior

**Files:**
- Modify: `autodub/config.py`
- Modify: `.env.example`
- Modify: `autodub_gui/pages/settings_fields.py`
- Test: `tests/test_config.py`
- Test: `tests/test_settings_fields.py`

**Produces:**
- `Settings.vieneu_backend`
- `Settings.vieneu_gpu_batch_size`

- [ ] **Step 1: Write failing config tests** for defaults, normalization, invalid fallback, and batch clamp:

```python
def test_vieneu_backend_defaults_to_auto(monkeypatch):
    monkeypatch.delenv("VIENEU_BACKEND", raising=False)
    assert Settings.load().vieneu_backend == "auto"


def test_vieneu_backend_accepts_cpu_gpu_auto(monkeypatch):
    for value in ("auto", "cpu", "gpu"):
        monkeypatch.setenv("VIENEU_BACKEND", value)
        assert Settings.load().vieneu_backend == value


def test_invalid_vieneu_backend_falls_back_to_auto(monkeypatch):
    monkeypatch.setenv("VIENEU_BACKEND", "cuda-fast")
    assert Settings.load().vieneu_backend == "auto"


def test_vieneu_gpu_batch_size_is_clamped(monkeypatch):
    monkeypatch.setenv("VIENEU_GPU_BATCH_SIZE", "999")
    assert Settings.load().vieneu_gpu_batch_size == 64
```

- [ ] **Step 2:** Run the four new tests; expect FAIL because fields do not exist.
- [ ] **Step 3:** Add dataclass defaults and loader wiring:

```python
vieneu_backend: str = "auto"
vieneu_gpu_batch_size: int = 32
```

and in `Settings.load()`:

```python
vieneu_backend=_one_of(
    env("VIENEU_BACKEND", "auto"),
    ("auto", "cpu", "gpu"),
    "auto",
),
vieneu_gpu_batch_size=max(
    1, min(64, env_int("VIENEU_GPU_BATCH_SIZE", "32"))
),
```

- [ ] **Step 4:** Add `.env.example` keys:

```dotenv
# auto = dùng GPU NVIDIA nếu môi trường VieNeu hỗ trợ, lỗi thì quay về CPU
# cpu  = ép ONNX/CPU
# gpu  = ép PyTorch/CUDA, không có GPU thì báo lỗi
VIENEU_BACKEND=auto
# Số chunk tối đa gộp trong một forward GPU. Chỉ dùng khi backend là GPU.
VIENEU_GPU_BATCH_SIZE=32
```

Update `VIENEU_MAX_WORKERS` comment to say it applies only to CPU.

- [ ] **Step 5:** Add GUI fields under `TAB_PERF`:

```python
_VIENEU_BACKENDS = [
    ("Tự động — ưu tiên GPU, lỗi thì dùng CPU", "auto"),
    ("CPU — ONNX, ít phụ thuộc nhất", "cpu"),
    ("NVIDIA GPU — CUDA bắt buộc", "gpu"),
]

Field("VIENEU_BACKEND", COMBO, "Bộ xử lý VieNeu", TAB_PERF,
      "Hiệu năng", "auto",
      "Tự động sẽ dùng NVIDIA GPU khi khả dụng và quay về CPU nếu GPU lỗi.",
      options=_VIENEU_BACKENDS),
Field("VIENEU_GPU_BATCH_SIZE", NUMBER, "Kích thước lô GPU", TAB_PERF,
      "Hiệu năng", "32",
      "Số phần việc VieNeu tối đa gộp trong một lượt CUDA.",
      minimum=1, maximum=64, step=1, decimals=0),
```

Change `VIENEU_MAX_WORKERS` hint to explicitly say “chỉ dùng khi VieNeu chạy CPU”.

- [ ] **Step 6:** Run:

```bash
pytest tests/test_config.py tests/test_settings_fields.py -q
```

Expected: PASS.

- [ ] **Step 7: Commit**

```bash
git add autodub/config.py .env.example autodub_gui/pages/settings_fields.py tests/test_config.py tests/test_settings_fields.py
git commit -m "feat: add VieNeu backend and GPU batch settings"
```

### Task 1.2: Add GPU probe/resolver in a focused module

**Files:**
- Create: `autodub/speech/tts/vieneu_runtime.py`
- Create: `tests/test_vieneu_runtime.py`

**Consumes:** `Settings.vieneu_backend`, `Settings.vieneu_venv_python_path()`

**Produces:** `probe_vieneu_gpu`, `resolve_vieneu_backend`, `is_gpu_runtime_error`

- [ ] **Step 1: Write failing resolver tests** with `subprocess.run` mocked. Cover:
  - `cpu` returns ONNX without invoking subprocess.
  - `auto` + CUDA available => PyTorch/CUDA.
  - `auto` + missing Torch => ONNX/CPU.
  - `gpu` + CUDA unavailable => `VieNeuBackendError`.
  - probe JSON parse failure => unavailable with reason, not crash.
  - runtime error classifier recognizes `CUDA out of memory`, `CUBLAS`, `cuDNN`, `device-side assert`, and does not classify ordinary text `ValueError`.

- [ ] **Step 2:** Run:

```bash
pytest tests/test_vieneu_runtime.py -q
```

Expected: FAIL because module does not exist.

- [ ] **Step 3: Implement probe** using the VieNeu venv interpreter only:

```python
_GPU_PROBE_CODE = r'''
import json
try:
    import torch
    ok = bool(torch.cuda.is_available())
    payload = {
        "available": ok,
        "device_name": torch.cuda.get_device_name(0) if ok else "",
        "torch_version": str(torch.__version__),
        "cuda_version": str(torch.version.cuda or ""),
        "error": "" if ok else "torch.cuda.is_available() = false",
    }
except Exception as e:
    payload = {"available": False, "error": f"{type(e).__name__}: {e}"}
print(json.dumps(payload, ensure_ascii=False))
'''
```

Use a bounded timeout (15 seconds), `capture_output=True`, `text=True`, UTF-8.

- [ ] **Step 4: Implement resolver semantics exactly**:

```python
if requested == "cpu":
    return VieNeuBackendDecision("cpu", "onnx", "cpu", "forced by setting")
probe = probe_vieneu_gpu(settings)
if requested == "gpu":
    if not probe.available:
        raise VieNeuBackendError(...)
    return VieNeuBackendDecision("gpu", "pytorch", "cuda", ...)
# auto
if probe.available:
    return VieNeuBackendDecision("auto", "pytorch", "cuda", ...)
return VieNeuBackendDecision("auto", "onnx", "cpu", probe.error or "GPU unavailable")
```

- [ ] **Step 5:** Run test file, then config tests.
- [ ] **Step 6: Commit**

```bash
git add autodub/speech/tts/vieneu_runtime.py tests/test_vieneu_runtime.py
git commit -m "feat: resolve VieNeu CPU or GPU at runtime"
```

**Phase 1 exit gate:** Setting `auto` can resolve to CPU on a machine with no Torch/GPU without importing Torch into the main process. No existing synthesis behavior has changed yet.

---

## Phase 2 — Worker protocol: dynamic backend + batch inference

### Task 2.1: Remove the hard-coded ONNX backend from `vieneu_worker.py`

**Files:**
- Modify: `autodub/speech/tts/vieneu_worker.py`
- Create: `tests/test_vieneu_worker_protocol.py`

**Consumes:** explicit worker args from parent: `--backend onnx|pytorch`, `--device cpu|cuda`, `--batch-size N`

**Produces:** dynamic ready payload and backward-compatible single request protocol.

- [ ] **Step 1:** Write tests around pure helpers/fake TTS so no real model is loaded. Extract testable helpers rather than spawning VieNeu.

Expected constructor contract:

```python
def _create_tts(backend: str, device: str, batch_size: int):
    from vieneu import Vieneu
    return Vieneu(
        backend=backend,
        device=device,
        max_batch_size=batch_size,
    )
```

Ready payload contract:

```python
{
    "ready": True,
    "backend": tts.backend,
    "device": "cuda" if tts.backend == "pytorch" else "cpu",
    "voice": args.voice,
    "batch_size": args.batch_size,
}
```

- [ ] **Step 2:** Run protocol tests; expect FAIL.
- [ ] **Step 3:** Add CLI args:

```python
parser.add_argument("--backend", choices=("onnx", "pytorch"), default="onnx")
parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
parser.add_argument("--batch-size", type=int, default=32)
```

Keep default `onnx/cpu` so direct/manual old invocation remains safe.

- [ ] **Step 4:** Replace `Vieneu(backend="onnx")` with `_create_tts(...)` and remove hard-coded ready backend.
- [ ] **Step 5:** Keep old request shape working. Missing `op` must still mean single synthesis:

```json
{"text":"xin chào","out":".../seg.wav"}
```

- [ ] **Step 6:** Run tests and commit.

### Task 2.2: Add batch request support and atomic WAV writes

**Files:**
- Modify: `autodub/speech/tts/vieneu_worker.py`
- Modify: `tests/test_vieneu_worker_protocol.py`

**Batch request contract:**

```json
{
  "op": "batch",
  "voice": "Phạm Tuyên",
  "batch_size": 32,
  "items": [
    {"text": "Câu một", "out": ".../1.wav"},
    {"text": "Câu hai", "out": ".../2.wav"}
  ]
}
```

**Batch response contract:**

```json
{"ok": true, "durations": [1.23, 1.87]}
```

- [ ] **Step 1:** Write fake-TTS test asserting one `infer_batch()` call receives all texts and the requested voice, with `batch_size` passed through.
- [ ] **Step 2:** Write test asserting response duration order matches input order.
- [ ] **Step 3:** Write test for alternate VieNeu voice on a worker whose startup voice is different.
- [ ] **Step 4:** Add atomic writer:

```python
def _write_wav_atomic(path: str, audio, sample_rate: int) -> None:
    import tempfile
    import soundfile as sf
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".vieneu-", suffix=".wav", dir=directory)
    os.close(fd)
    try:
        sf.write(tmp, audio, sample_rate)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
```

Use it for both single and batch outputs so a crashed process never leaves a half-written file that resume logic later mistakes for valid cache.

- [ ] **Step 5:** Implement `op == "batch"`:

```python
voice = req.get("voice") or args.voice
items = req["items"]
texts = [item["text"] for item in items]
audios = tts.infer_batch(
    texts,
    voice=voice,
    batch_size=max(1, min(args.batch_size, int(req.get("batch_size", args.batch_size)))),
)
if len(audios) != len(items):
    raise RuntimeError("VieNeu infer_batch returned wrong number of outputs")
```

Trim edges and write each output atomically; return durations in the same order.

- [ ] **Step 6:** Run:

```bash
pytest tests/test_vieneu_worker_protocol.py -q
```

Expected: PASS.

- [ ] **Step 7: Commit**

```bash
git add autodub/speech/tts/vieneu_worker.py tests/test_vieneu_worker_protocol.py
git commit -m "feat: add batched VieNeu worker protocol"
```

**Phase 2 exit gate:** Worker can be explicitly ONNX or PyTorch, single protocol still works, batch protocol uses `infer_batch`, and output files are atomic.

---

## Phase 3 — VieNeuSynthesizer orchestration and fallback state machine

### Task 3.1: Make worker count depend on resolved backend

**Files:**
- Modify: `autodub/speech/tts/vieneu_vi.py`
- Modify: `autodub/speech/tts/__init__.py`
- Modify: `autodub/speech/tts/base.py`
- Create: `tests/test_vieneu_synth_backend.py`

**Consumes:** `resolve_vieneu_backend()`

**Produces:** one GPU worker vs N CPU workers, backend properties, `TTSBatchItem`.

- [ ] **Step 1:** Add `TTSBatchItem` to `base.py`:

```python
@dataclass(frozen=True)
class TTSBatchItem:
    text: str
    output_path: str
```

- [ ] **Step 2:** Write tests:
  - auto→GPU creates exactly one worker even when `num_workers=6`.
  - cpu creates requested N workers.
  - gpu explicit unavailable propagates `VieNeuBackendError`.
  - `recommended_threads == 1` while GPU is active.
  - worker command contains `--backend pytorch --device cuda --batch-size 32` on GPU.
  - worker command contains `--backend onnx --device cpu` on CPU.

- [ ] **Step 3:** In `VieNeuSynthesizer.__init__`, store:

```python
self.requested_backend = settings.vieneu_backend
self._cpu_worker_count = max(1, num_workers)
self._decision = resolve_vieneu_backend(settings)
self._active_backend = self._decision.backend
self._mode_lock = threading.RLock()
```

Create one worker if PyTorch, otherwise `_cpu_worker_count` workers.

- [ ] **Step 4:** Add public properties:

```python
@property
def active_backend(self) -> str:
    return self._active_backend

@property
def batch_synthesis_enabled(self) -> bool:
    return self._active_backend == "pytorch"

@property
def batch_size(self) -> int:
    return self.settings.vieneu_gpu_batch_size
```

- [ ] **Step 5:** Update `get_synthesizer()` logging. Replace the current hard-coded “CPU” message with backend intent/result, e.g. “VieNeu auto → GPU/CUDA” or “VieNeu auto → CPU/ONNX”. Do not change CapCut path.
- [ ] **Step 6:** Run focused tests and commit.

### Task 3.2: Add one-way GPU→CPU fallback for `auto`

**Files:**
- Modify: `autodub/speech/tts/vieneu_vi.py`
- Modify: `tests/test_vieneu_synth_backend.py`

**Produces:** `_fallback_to_cpu(reason)` and retry behavior.

- [ ] **Step 1:** Write failing tests:
  - auto/GPU startup failure closes GPU worker, rebuilds N CPU workers, retries successfully.
  - gpu-forced startup failure raises and does not fallback.
  - auto/GPU CUDA OOM during batch flips permanently to ONNX for the rest of synth instance.
  - ordinary `ValueError: unknown voice` does not trigger CPU fallback.
  - fallback is idempotent under two concurrent callers.

- [ ] **Step 2:** Implement:

```python
def _fallback_to_cpu(self, reason: str) -> None:
    with self._mode_lock:
        if self._active_backend == "onnx":
            return
        if self.requested_backend != "auto":
            raise VieNeuBackendError(reason)
        old_workers = list(self._workers)
        self._active_backend = "onnx"
        self._decision = VieNeuBackendDecision(
            requested="auto", backend="onnx", device="cpu",
            reason=f"GPU fallback: {reason}",
        )
        self._rebuild_workers(self._cpu_worker_count)
    for worker in old_workers:
        worker.close()
```

`_rebuild_workers()` must replace `_workers` and `_free` atomically under pool/mode locks.

- [ ] **Step 3:** In GPU warm-up/startup, catch failure. If requested `auto`, fallback; if `gpu`, propagate.
- [ ] **Step 4:** In GPU batch render, fallback only when the worker died or `is_gpu_runtime_error(error)` is true.
- [ ] **Step 5:** Run concurrency/fallback tests and commit.

**Phase 3 exit gate:** `auto` can start on GPU and transparently become CPU once; forced `gpu` never silently hides a GPU problem.

---

## Phase 4 — GPU batch API in `VieNeuSynthesizer`

### Task 4.1: Add batch render path with voice override and CPU retry

**Files:**
- Modify: `autodub/speech/tts/vieneu_vi.py`
- Modify: `tests/test_vieneu_synth_batch.py`

**Consumes:** worker batch protocol, `TTSBatchItem`, fallback state machine.

**Produces:** `synthesize_batch(items, voice_name=...)`.

- [ ] **Step 1:** Write tests for:
  - `synthesize_batch` sends one batch request to GPU worker and returns `TTSResult` in input order.
  - punctuation-only item is rendered via `write_silence` and removed from GPU request.
  - alternate VieNeu voice is included in batch request without constructing a second worker/model.
  - auto fallback on CUDA failure retries the same items through CPU pool and preserves order.
  - explicit gpu error is propagated.

- [ ] **Step 2:** Extend `_VieNeuWorker`:

```python
def render_batch(
    self,
    items: list[TTSBatchItem],
    *,
    voice_name: str,
    batch_size: int,
) -> list[float]: ...
```

Send JSON request with `op=batch`; validate response duration count.

- [ ] **Step 3:** Generalize single request to include optional `voice` so a CPU pool created after GPU fallback can render any VieNeu voice without spawning a second model pool:

```python
req = {"text": text, "out": output_path, "voice": voice_name}
```

- [ ] **Step 4:** Implement a private normalized single render method:

```python
def _synthesize_for_voice(
    self, text: str, output_path: str, voice_name: str
) -> TTSResult: ...
```

Existing `synthesize()` delegates to it with `self.voice_name`.

- [ ] **Step 5:** Implement batch logic:

```python
def synthesize_batch(self, items, *, voice_name=None):
    voice = voice_name or self.voice_name
    # normalize text, split blank items, preserve positions
    # GPU: one worker.render_batch(...)
    # CPU/fallback: ThreadPoolExecutor over _synthesize_for_voice
    # reassemble result order
```

CPU retry must use `max_workers=self.recommended_threads` and must not recursively call the batch path.

- [ ] **Step 6:** Run:

```bash
pytest tests/test_vieneu_synth_batch.py tests/test_vieneu_synth_backend.py -q
```

- [ ] **Step 7: Commit**

```bash
git add autodub/speech/tts/vieneu_vi.py tests/test_vieneu_synth_batch.py
git commit -m "feat: batch VieNeu synthesis on GPU with CPU retry"
```

**Phase 4 exit gate:** Batch API is independently usable before the pipeline is changed. It can serve different VieNeu voices on one GPU model and recover to CPU in auto mode.

---

## Phase 5 — Pipeline integration: batch only uncached VieNeu segments

### Task 5.1: Route GPU-capable VieNeu segments through bounded batches

**Files:**
- Modify: `autodub/pipeline.py`
- Create: `tests/test_pipeline_vieneu_batch.py`

**Consumes:** `batch_synthesis_enabled`, `batch_size`, `synthesize_batch()`.

**Behavior contract:**
- If primary synth is not batch-capable, run the existing per-segment ThreadPool path unchanged.
- If primary synth is batch-capable, only non-cached VieNeu segments are batched.
- Segments using CapCut voice stay on the existing individual path.
- Multiple VieNeu voices are grouped by resolved voice and sent through the same primary VieNeu synthesizer, one group at a time in chunks of `batch_size`.
- Result list order remains identical to input segment order.

- [ ] **Step 1:** Write integration-style unit tests with fake synths:
  - 70 pending VieNeu segments at batch size 32 => calls of 32, 32, 6.
  - cached WAVs are never present in batch input.
  - batch results are written back to the original segment indexes.
  - two VieNeu voices are grouped separately but call the same primary synth object.
  - CapCut per-segment voice is not sent to VieNeu batch.
  - `batch_synthesis_enabled=False` executes old individual path.
  - cancellation is checked before every batch.

- [ ] **Step 2:** Add a small local helper in `_synthesize_segments()` to resolve each segment voice once:

```python
def _resolved_voice(seg: dict) -> str:
    raw = str(seg.get("voice", "")).strip()
    return voice_catalog.resolve(self.settings, raw or voice)
```

- [ ] **Step 3:** Pre-fill valid cache results before scheduling new work. Reuse the current WAV-header duration logic. Cached entries count toward progress but are never submitted.

- [ ] **Step 4:** Batch branch pseudocode:

```python
batch_fn = getattr(synth, "synthesize_batch", None)
batch_enabled = bool(getattr(synth, "batch_synthesis_enabled", False))

if batch_fn and batch_enabled:
    vie_groups: dict[str, list[int]] = {}
    individual: list[int] = []
    for i in pending_indexes:
        name = _resolved_voice(segments[i])
        if voice_catalog.is_capcut_voice(name):
            individual.append(i)
        else:
            vie_groups.setdefault(name, []).append(i)

    for voice_name, indexes in vie_groups.items():
        for chunk in chunked(indexes, synth.batch_size):
            rep.check_cancelled()
            items = [TTSBatchItem(...)]
            batch_results = synth.synthesize_batch(items, voice_name=voice_name)
            # assign by zip(chunk, batch_results), update progress per result

    # render `individual` through the old _synth_for/ThreadPool path
else:
    # existing path unchanged
```

Use a local `chunked()` helper or `range(0, len(indexes), batch_size)`; do not add a general utility unless another caller needs it.

- [ ] **Step 5:** Preserve existing longest-text-first scheduling for the non-batch path. Do not sort GPU batches by text length; VieNeu upstream already length-buckets chunks internally.
- [ ] **Step 6:** Run:

```bash
pytest tests/test_pipeline_vieneu_batch.py -q
pytest tests/test_batch.py tests/test_editor.py tests/test_editor_segments.py -q
```

- [ ] **Step 7: Commit**

```bash
git add autodub/pipeline.py tests/test_pipeline_vieneu_batch.py
git commit -m "feat: batch uncached VieNeu segments on GPU"
```

**Phase 5 exit gate:** A normal CPU/CapCut run uses the previous scheduling path. A GPU VieNeu run performs real multi-segment batching and keeps cache, ordering, per-segment voice, and cancellation semantics.

---

## Phase 6 — Installer and dependency UX

### Task 6.1: Make GPU installation opt-in and idempotent

**Files:**
- Modify: `scripts/setup_vieneu.py`
- Modify: `requirements.txt`
- Modify: `cai_dat.bat`
- Create: `tests/test_setup_vieneu.py`

**Installer semantics:**

```text
py scripts/setup_vieneu.py
    => core VieNeu + ONNX CPU only, same lightweight default as today

py scripts/setup_vieneu.py --gpu
    => ensure CPU core first, then install/validate optional NVIDIA GPU stack
```

**GPU pins initially follow upstream tested stack:**

```text
torch==2.8.0
torchaudio==2.8.0
transformers==4.57.6
PyTorch index: https://download.pytorch.org/whl/cu128
```

- [ ] **Step 1:** Refactor setup into `step_install_core()` and `step_install_gpu()`; test command construction with `subprocess.run` mocked.
- [ ] **Step 2:** Ensure `--gpu` does not get skipped merely because `import vieneu` already works. GPU dependencies require their own probe:

```python
import torch, transformers
assert torch.cuda.is_available()
```

- [ ] **Step 3:** CPU smoke must always run first. GPU smoke runs only for `--gpu` and constructs:

```python
v = Vieneu(backend="pytorch", device="cuda", max_batch_size=2)
audios = v.infer_batch(["xin chào", "chào bạn"], voice=voices[0][1], batch_size=2)
assert len(audios) == 2
```

- [ ] **Step 4:** Expand `installed_ok.json` for diagnostics but never use it as the runtime source of truth:

```json
{
  "ok": true,
  "model": "VieNeu-TTS-v3-Turbo",
  "cpu_backend": "onnx",
  "sample_rate": 48000,
  "gpu_installed": true,
  "gpu_smoke_ok": true,
  "gpu_device": "..."
}
```

A later driver change can invalidate GPU, so runtime still probes live.

- [ ] **Step 5:** If `--gpu` validation fails, keep CPU installation intact, print a clear message that VoxDub `auto` will use CPU, and return non-zero for the GPU setup command so automation can detect the failure.
- [ ] **Step 6:** Update `requirements.txt` comment to document optional GPU command; do not add Torch to main requirements.
- [ ] **Step 7:** Keep `cai_dat.bat` default install CPU-safe. After VieNeu core install, print an optional command for NVIDIA users instead of silently downloading multi-GB CUDA wheels:

```text
Tăng tốc VieNeu bằng NVIDIA GPU (tùy chọn):
    py scripts\setup_vieneu.py --gpu
```

- [ ] **Step 8:** Run tests and commit.

**Phase 6 exit gate:** Fresh users still get a small CPU installation. GPU users have one explicit supported command. Failed GPU setup never destroys CPU fallback capability.

---

## Phase 7 — Diagnostics, logs, GUI status, and docs

### Task 7.1: Make backend selection observable

**Files:**
- Modify: `autodub/speech/tts/vieneu_vi.py`
- Modify: `autodub/speech/tts/__init__.py`
- Modify: `README.md`
- Modify: `.env.example` comments if needed
- Test: `tests/test_vieneu_synth_backend.py`

- [ ] **Step 1:** Add exactly one clear selection log per synthesizer instance, examples:

```text
VieNeu: auto → GPU/CUDA (NVIDIA GeForce RTX 4070), batch=32, workers=1
VieNeu: auto → CPU/ONNX (torch not installed), workers=4
VieNeu: GPU lỗi (CUDA out of memory) → fallback CPU/ONNX, workers=4
VieNeu: gpu bắt buộc nhưng CUDA không khả dụng
```

- [ ] **Step 2:** Do not log every probe/request; avoid GUI log spam.
- [ ] **Step 3:** README section must explain:
  - default `auto` behavior;
  - CPU-only install remains supported;
  - `setup_vieneu.py --gpu` for NVIDIA;
  - `gpu` means forced/no fallback; `auto` is recommended;
  - batch size guidance (start at 32; lower if VRAM constrained);
  - `VIENEU_MAX_WORKERS` is CPU-only.
- [ ] **Step 4:** Add troubleshooting commands:

```bash
.venv-vieneu/Scripts/python.exe -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

and note that normal users should rely on app logs rather than manually forcing GPU.

- [ ] **Step 5:** Run focused tests and commit.

---

## Phase 8 — Verification matrix, performance gate, and release readiness

### Task 8.1: Automated regression suite

**Files:**
- No new production files unless a test uncovers a defect.

- [ ] **Step 1:** Run all focused tests:

```bash
pytest \
  tests/test_config.py \
  tests/test_settings_fields.py \
  tests/test_vieneu_runtime.py \
  tests/test_vieneu_worker_protocol.py \
  tests/test_vieneu_synth_backend.py \
  tests/test_vieneu_synth_batch.py \
  tests/test_pipeline_vieneu_batch.py \
  -q
```

- [ ] **Step 2:** Run full suite:

```bash
pytest -q
```

- [ ] **Step 3:** Run static import/syntax smoke:

```bash
python -m compileall autodub autodub_gui scripts tests
```

- [ ] **Step 4:** Review diff for accidental Torch imports outside worker/setup/runtime probe command strings:

```bash
git grep -n "import torch" -- autodub autodub_gui scripts
```

Expected: no `import torch` in GUI/main runtime modules; direct import is allowed only inside subprocess code strings/setup helper executed by `.venv-vieneu`.

### Task 8.2: Manual hardware matrix

Run the same short test project in these modes and record logs/result integrity:

| Scenario | Expected |
|---|---|
| CPU-only machine, `auto` | ONNX CPU, N workers, success |
| NVIDIA machine without Torch in `.venv-vieneu`, `auto` | ONNX CPU, success |
| NVIDIA + GPU stack, `auto` | PyTorch CUDA, 1 worker, batch calls visible in log, success |
| NVIDIA + GPU stack, `cpu` | ONNX CPU, no GPU probe/use |
| No usable CUDA, `gpu` | clear failure before render, no silent CPU |
| CUDA available then simulated/real OOM in `auto` | one fallback log, remaining render on CPU |
| CUDA OOM in forced `gpu` | clear failure, no fallback |
| Project with cached segment WAVs | cached files untouched; only missing files rendered |
| Project with two VieNeu voices | one GPU process/model, voice groups rendered correctly |
| Project mixing VieNeu + CapCut voices | VieNeu batched, CapCut remains individual/API |

### Task 8.3: Performance acceptance

Use a representative set of at least 100 short subtitle lines and capture:

```text
backend
GPU name / CPU cores
VIENEU_GPU_BATCH_SIZE
number of texts
wall time
sum of generated audio duration
RTF = wall_time / audio_duration
peak VRAM (GPU run)
```

Acceptance criteria:
- GPU run must demonstrate actual batch calls (`infer_batch`, more than one text per request).
- GPU must use one VieNeu worker process regardless of `VIENEU_MAX_WORKERS`.
- CPU auto fallback must complete the same workload successfully.
- No output-order mismatch and no missing WAVs.
- Peak VRAM must not scale linearly with number of voices.
- If batch size 32 OOMs on the target card, test 16 and document the recommended setting; do not add automatic dynamic batch shrinking in this feature unless measurements prove it is necessary.

### Task 8.4: Final review and commit/PR

- [ ] Run `superpowers:verification-before-completion`.
- [ ] Request code review with `superpowers:requesting-code-review`.
- [ ] Ensure each phase commit is independently understandable.
- [ ] PR description must include architecture, fallback semantics, install command, test matrix, and measured CPU/GPU benchmark.

---

## Rollback strategy

The design deliberately keeps rollback simple:

1. Runtime emergency rollback requires only `VIENEU_BACKEND=cpu`; CPU ONNX path remains supported throughout all phases.
2. GPU packages can remain installed in `.venv-vieneu`; forcing `cpu` bypasses them.
3. If pipeline batching causes a regression, disabling `batch_synthesis_enabled` or reverting Phase 5 returns scheduling to the existing per-segment path while leaving backend resolver/worker improvements intact.
4. Because batch outputs are written atomically and cache paths are unchanged, rollback does not require project data migration.

## Recommended implementation order

Execute strictly Phase 0 → 8. Do not start pipeline batching before worker protocol and synthesizer fallback tests are green. The highest-risk change is Phase 5; by reaching it only after Phases 1–4 are independently tested, any pipeline regression can be separated from CUDA/backend problems.
