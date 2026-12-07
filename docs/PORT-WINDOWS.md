# Native Windows port (XDNA on MCDM/KMT)

Scope: run this server on Windows 11 x86-64 (Strix Halo, NPU `VEN_1022&DEV_17F0`)
using the **Windows HRX/Loom SDK** (`libamdf` over MCDM/KMT) instead of the Linux
`amdxdna` + `/dev/accel` path. This is a build + shim + validation port, not an
engine rewrite.

Status: **validated end-to-end on toth (2026-12-04).** `libxdna_hal.dll` (HAL +
ported CPU engine) builds with clang-cl, loads, `xdna_open("xdna://0?columns=8")`
returns a live NPU handle on `amd.xdna.strix_halo.17f0_11`, all 28 SO4/i8 ELFs are
admitted on MCDM, `LFM3-1.7B-HTR-SO4` runs with numeric parity (hybrid VNNI decode
is bit-exact vs pure-NPU, cos=1.000000, max_diff=0.0), and the OpenAI server serves
`/health` + `/v1/chat/completions` at ~74 tok/s decode.

---

## 1. What is (and is not) Linux-specific

The engine never touches the driver directly. Device access is inside
`libiree` + `libamdf`, reached only through the HRX HAL C API. The Linux-only
surface is therefore small and bounded.

| Layer | Linux-only | Notes |
|---|---|---|
| `src/xdna_hal.c` | none | IREE/HRX HAL C API only: `iree_hal_amd_driver_module_register`, `"xdna"` driver, `iree_hal_device_spec_executables`, `iree_hal_pool_*`, `IREE_HAL_BUFFER_INTERFACE_XDNA_SHIM_DMA`, `iree_async_*`. Same symbols in the Windows SDK. |
| `src/lfm3_so4_engine.c` | `pthread.h` (29 uses), `clock_gettime(CLOCK_MONOTONIC)` (1), `#pragma omp` (52) | CPU-side; portable with shims. |
| `src/xdna_combined.c` | `<immintrin.h>` AVX-512 (~1065 `_mm512/_mm256`), `<omp.h>`, `<time.h>` | MSVC `clang-cl -mavx512f` / `cl /arch:AVX512`. |
| kernels | none | Bundled `kernels/**/*.xdna` are **Loom-compiled** (`loom-compile --target=amd.xdna.aie2p:amd.xdna.strix_halo.17f0_11`), i.e. the same toolchain that emits the Windows-executable XDNA ELF. No OS-specific field in the blob. |
| `src/*.py` | `ctypes.CDLL("libxdna_hal.so")` | Fix to pick `.dll` + `os.add_dll_directory`. Everything else (`torch` CPU, `fastapi`, `uvicorn`, `av`, `huggingface_hub`) is cross-platform. |
| `scripts/build_hal.sh` | `gcc -shared -fPIC -fopenmp ... -lpthread -Wl,-rpath` | Replace with `scripts/build_hal.ps1`. |

Direct driver artifacts (`/dev/accel`, `libxdna_hal.so`, `-lpthread`, `-Wl,-rpath`)
appear only in `scripts/build_hal.sh` and the Python `.so` literal.

## 2. Why this is a build, not a rewrite

Decisive evidence, from the code and from `ROCm/hrx-system`:

1. **Kernel generators emit HRX/Loom IR, not MLIR-AIE.** Every file under
   `kernels/generators/` writes `low.func.def target<amd.xdna.aie2p.core>` and
   shells out to `loom-compile --target=amd.xdna.aie2p:amd.xdna.strix_halo.17f0_11`
   (`gen_so4_prefill_m256.py:14,629`). `strix_halo.17f0_11` is exactly the
   NPU5 profile Loom documents for Windows XDNA execution. The `.xdna` blobs are
   Loom XDNA ELFs, the same executable format the Windows loader consumes.
2. **The HAL API is the HRX fork of IREE, not upstream IREE.** Symbols like
   `iree_hal_pool_t`, `iree_hal_device_spec_executables`,
   `iree_hal_executable_target_t`, `iree_async_proactor_pool_t` only exist in
   `hrx-system`. `README.md:54` names `hrx-loom` as the runtime that supplies
   `libiree`. The server was built against that exact fork.
3. **The HRX/Loom SDK ships a qualified Windows build.** Loom v0.3.0 publishes
   `hrx_loom-0.3.0-py3-none-win_amd64.whl` (18.3 MB, 2026-11-21) plus
   `loom-serve-0.3.0rc1-win_amd64.zip`. Platform requirement is only
   "Windows 11 x86-64 + MSVC v14 x64 Redistributable"; no ROCm SDK.
4. **`libamdf` supports XDNA on Windows via MCDM/KMT** (NPU4/5/6, resident
   data, context-private instruction storage, native transaction-interpreter
   submission) — `libamdf/README.md`.

Consequence: `libiree` + `libamdf` for XDNA on Windows are **shipped, not to be
ported**. Our work is compiling `xdna_hal` against that SDK and porting the CPU C.

## 3. Build

### 3.1 The native SDK

```
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install 'hrx-loom[hf]'
loom-run --list_drivers      # expect: task amdgpu xdna vulkan
loom-run --list_devices=xdna # NPU must appear (discovery != open permission)
```

`loom-run --list_devices=xdna` proves host discovery, not execution. Execution
needs the AMD NPU driver package for the processor (see `libamdf/README.md`
"Windows"), installed with `npu_sw_installer.exe` and a reboot; Device Manager
must list the NPU under **Compute accelerators** with a working driver.

### 3.2 `libxdna_hal.dll`

`scripts/build_hal.ps1` (parallel to `scripts/build_hal.sh`) compiles
`src/xdna_combined.c` (which `#include`s `xdna_hal.c` + `lfm3_so4_engine.c`)
into `libxdna_hal.dll`, linking the Windows `iree` runtime.

Inputs it needs:

- **IREE C headers** (`iree/hal/api.h`, `iree/async/*`). The wheel ships native
  libs, not C headers — point `IREE_HEADERS_DIR` at an `hrx-system` checkout
  (`build-tools`/`runtime` headers) or install them.
- **Windows `iree` runtime DLL** — the one bundled with the installed
  `hrx-loom` wheel (`IREE_LIB` / auto-glob under `site-packages`). Exact file
  name to confirm on first install (`iree.dll` / `libiree.dll`).
- **`libamdf` DLL** — bundled by the wheel; loaded by `iree` at runtime, must be
  on the DLL search path next to `libxdna_hal.dll` or via `add_dll_directory`.

Toolchain: **clang-cl is required** (LLVM for Windows, ships `libomp`). `cl.exe`
cannot build the engine: MSVC's OpenMP 2.0 parser rejects GNU loop forms
(`size_t` indices, `collapse(2)`) with C3015/C3929, and MSVC forbids the
GCC-style vector reinterpret casts `(__m512i)__m512bh` / `(__m256i)__m256bh`
(C2440) used in the BF16 paths. clang-cl accepts both unchanged. Required ISA
flags: `-mavx512f -mavx512bw -mavx512dq -mavx512vl -mavx512vnni -mavx512bf16
-mavx512vbmi -mavx512vbmi2 -mavx512bitalg -mavx512vpopcntdq -mavx512ifma
-mavx512cd -mclflushopt -mfma` plus `/openmp` + `libomp.lib`.

#### 3.2.1 Validated build (toth, 2026-12-04)

`scripts/build_hal.ps1` run on toth (clang-cl 22.1.3 at `C:\Program Files\LLVM`):

- compile `src/xdna_combined.c` -> exit 0
- link -> `libxdna_hal.dll` (~472 KiB); dependents `iree.dll`, `libomp.dll`, `KERNEL32.dll`
- `iree.dll` + `libomp.dll` staged next to the DLL
- `scripts/xdna_hal.def` exports **57** symbols: all `xdna_*` HAL calls **and** all
  `so4_engine_*` entry points the Python scheduler binds (the initial `.def` only
  covered the 17 `xdna_*`; regenerate from the object with `llvm-nm` if it drifts)
- Python ctypes: `xdna_open(b"xdna://0?columns=8")` -> non-null handle; `xdna_close` OK

Ported CPU surface: `win_compat.h` (pthread -> Win32 `CRITICAL_SECTION` /
`CONDITION_VARIABLE` / `CreateThread`; `clock_gettime` -> QPC), `platform_compat.h`
(`SO4_ALIGNED`, `__restrict__`), `aligned_alloc` -> `_aligned_malloc` family, the one
GNU asm VNNI microkernel rewritten as AVX-512 intrinsics, and 76
`__attribute__((aligned))` -> `__declspec(align)`.

#### 3.2.2 Runtime validation (LFM3-1.7B-HTR-SO4)

`python src/so4_runner.py --model models/LFM3-1.7B-HTR-SO4 --tokenizer models/LFM3-1.7B-HTR-SO4/tokenizer.json`:

- 28 NPU kernels loaded (`5 i8_64`, `5 i8_128`); engine 24L, H=2048, I=7680, V=128000
- `[PARITY Hybrid VNNI+NPU vs Pure-NPU]` M=1 and M=8: **cos=1.000000, max_diff=0.00e+00,
  top-1 exact** — the intrinsics rewrite is bit-identical to the original asm
- 64-tok prefill vs M=8 decode: cos=0.999491; turbo-i8 vs so4 prefill: cos≈0.998–0.999
- prefill up to ~6.3k tok/s; hybrid decode ~96 tok/s; lossless M=8 spec `exact=True`

#### 3.2.3 Serving

```
.\.venv\Scripts\python.exe openai_server.py --model-dir models\LFM3-1.7B-HTR-SO4 --host 127.0.0.1 --port 8098
```

- `GET /health` -> `{"status":"ok","active_model":"LFM3-1.7B-HTR-SO4",...}`
- `POST /v1/chat/completions` -> `content:"4"` + `reasoning_content`, `finish_reason:"stop"`,
  ~74 tok/s decode (`xdna_metrics` in the response)
- The launcher loads `src/openai_server.py` under a distinct module name, so it works
  even when `PYTHONPATH` already contains `src` (avoids a name collision with the launcher).
- **OpenMP:** torch/oneDNN (`libomp140`) and the engine DLL (`libomp`) coexist in-process;
  the server sets `KMP_DUPLICATE_LIB_OK=TRUE` by default to avoid OMP Error #15.

### 3.3 POSIX shims (CPU C)

- `pthread_*` -> `pthreads-win32` or C11 `threads.h`. Count: 29 uses, all in
  `lfm3_so4_engine.c` (`thrs[]`, `mutex`, two `cond`s, `create/join`).
- `clock_gettime(CLOCK_MONOTONIC)` -> `QueryPerformanceCounter` (1 site).
- `#pragma omp` (52) -> keep; MSVC `/openmp:llvm` or clang libomp.
- AVX-512 dequant/VNNI paths -> `-mavx512f -mavx512bw -mavx512vnni
  -mavx512bf16` (the code comments assume Zen 5 VNNI + BF16).

Prefer a thin `compat.h` selected by `#ifdef _WIN32` over touching 29 call sites.

## 4. Runtime wiring

- Loader: on Windows use `libxdna_hal.dll` and call `os.add_dll_directory` on
  the dir holding `libxdna_hal.dll`, `iree.dll`, `libamdf.dll` before
  `ctypes.CDLL`. (Applied additively in `src/so4_runner.py`,
  `src/engine_scheduler.py`.)
- URI `xdna://0?columns=8` is preserved; the Windows XDNA HAL resolves it to the
  MCDM device.
- Env scrub (`ROCR/HIP/CUDA_VISIBLE_DEVICES=""`) is a no-op on Windows but
  harmless; keep it so the iGPU stays untouched.

## 5. Validation order (1.7B text first) — DONE on toth

1. `loom-run --list_devices=xdna` — discovery. ✔ (`amdf-info --device=xdna --activate`: AIE2P, activation OK)
2. Build `libxdna_hal.dll`; `ctypes.CDLL` it and call `xdna_open` — device + pool +
   semaphore creation. ✔
3. `xdna_load_elf` on bundled `kernels/so4/*.xdna` and `so4_engine_create` — ELF
   admission on MCDM. ✔ (28 kernels admitted)
4. Single `so4_engine_prefill`/`step` on `LFM3-1.7B-HTR-SO4` — numeric parity. ✔
   (hybrid VNNI vs pure-NPU bit-exact, cos=1.000000)
5. Omni (vision/audio) and d1 Decisions; hot-swap/batching. — not yet exercised on
   Windows (text path only).

## 6. Open risks

- **ELF admission on MCDM — RESOLVED.** Loom AIE2P ELFs for `strix_halo.17f0_11`
  are admitted and executed on Windows via MCDM (28 kernels loaded, correct output).
- **Quadratic VNNI BF16** on Windows: `_mm512_dpbf16_ps` is available under
  clang-cl with `-mavx512bf16`; the hybrid decode path validated bit-exact.
- **Dual OpenMP runtime.** torch/oneDNN (`libomp140`) + engine (`libomp`) coexist;
  set `KMP_DUPLICATE_LIB_OK=TRUE` (the server does). Long-term, building the engine
  without a second OpenMP runtime would remove the workaround.
- **Headers in the wheel**: may need an `hrx-system` checkout for C HAL headers.
- **Sandbox**: `d1` imports Python modules from the HF model dir; `omni` fetches
  URLs and runs `ffmpeg`. Run untrusted checkpoints sandboxed.

## 7. Qwen4-35B-A3B-HTR-SO4 (PLE-on-SSD model)

Status: **serving on the NPU on toth (2026-12-07)**, including long context up to
the configured `max_seq`. Separate engine (`src/qwen4_so4_engine.c`, DLL
`libqwen4_so4.dll`), separate build (`scripts/build_qwen4.ps1`) and its own
`.def` (`scripts/qwen4_so4.def`, 45 exports).

Run:

```
scripts\build_qwen4.ps1        # clang-cl, RC=0, libqwen4_so4.dll 1.5 MiB
python -u src\qwen4_server.py --host 127.0.0.1 --port 8102 ^
  --model-dir C:\Users\ai\models\hf\hstolte\Qwen4-35B-A3B-HTR-SO4 ^
  --max-seq 8192 --max-batch 1 --ple-cache-mb 1024 --prefix-cache-mb 1024 ^
  --lm-mode 2 --no-vision
```

Startup: `Loaded 40 layers in 12-17 s | Dense: SO4-K5.0 | Native MTP: ON
(~344 MiB) | PLE SSD: 160,003,584 rows (38.15 GiB on NVMe) | Hot PLE LRU Cache:
977.8 MiB`. Decode 34-37 tok/s.

The PLE sidecar is eight shards `ple_bf16_00..07.bin` at 5,120,114,688 B each.
They must be fully materialized: a sparse shard returns zeros silently, so the
model answers fluently but wrongly. `fsutil file queryvaliddata <f>` on each
shard is the check.

### 7.1 Two bugs fixed during bring-up

**PLE gather `rc=-1` -> `abort()` -> IREE `FIRMWARE status 0x8`.**
Several gather threads shared one `FILE_FLAG_OVERLAPPED` handle with
`hEvent == NULL`. With no event, completion is signalled on the file handle, so
a thread could reap *another* thread's completion: `GetOverlappedResult`
returned TRUE with 0 bytes, the gather reported a short read, and
`q4_ple_async_wait()` aborted. The abort then surfaced as a secondary IREE
`driver_failure ... FIRMWARE status 0x00000008`, which reads as an NPU fault and
sends you chasing the device instead of the I/O path.

Fix: a thread-local `HANDLE` event, `ResetEvent` before each `ReadFile`,
`ov.hEvent` set per call. A second real defect hid behind it: `meta_bytes`
accounted a descriptor as 4 bytes while `ple_file_t` is 8 on Windows, which
undersized the scratch buffer by 4 bytes per unique row.

**Long-context crash: HTTP 400 `stack overflow` / `access violation writing
0x...B80000`.** The address being a 2 MiB multiple means "just past a
`q4_alloc_huge()` region". Two independent causes:

1. `e->sc_Hn` was allocated for `Q4_MAX_CHUNK` (512) rows, but the layer-outer
   macro-prefill path indexes it by `M` up to `Q4_MAX_LO_M` (4096).
   `q4_precompute_hc_inj()` reads it as `M` full float rows
   (`Hn + m * Q4_HC_H`), so a 4096-token chunk overran a 16 MiB buffer by
   ~128 MiB. `sc_H`, `sc_in`, `sc_out`, `sc_xbf16` and `sc_hc_inj` were all
   already sized for `Q4_MAX_LO_M`; only `sc_Hn` was missed. **Cross-platform
   defect**, it would hit Linux identically.
2. The `qwen4-engine` worker thread ran on the default stack, 1 MB on Windows,
   while `q4_run_moe_lo()` keeps ~278 KiB of `Q4_MAX_LO_M`-sized arrays on the
   stack (`top_idx`, `top_w`, `sh_gate_arr`). Fixed with
   `threading.stack_size(64 MB)` before the thread starts.

Both symptoms are SEH exceptions raised in native code and surface through
ctypes as `str(payload)`, so they arrive as HTTP 400 — the message text does not
exist anywhere in the sources. Do not grep for it; correlate with the address.

Measured before/after, cold, single request, temperature 0:

| prompt tokens | before | after |
|---|---|---|
| 1135 / 1335 / 1535 / 1735 / 1935 | FAIL | OK, correct answer |
| 2535 | — | 1.8 s |
| 4035 | — | 2.2 s |
| 6035 | — | 3.4 s |
| 9035 | — | rejected by `max_seq=8192`, not a crash |

### 7.2 Not yet done

- Loaded-module scan of the live process to prove every runtime DLL comes from
  the intended dist.
- `PLE_GATHER_MAX_THREADS=1` control run on a long prompt, to close out the
  gather-vs-engine question independently.
- Long-context prefix-cache / continuation reuse probe.
- `max_seq` above 8192 is neither raised nor validated.
- Omni (vision/audio), d1 decisions, hot-swap and batching are not exercised for
  this model on Windows; the server runs `--no-vision`.

## 8. References

- `hrx-system` (Loom, `libamdf`, Windows wheel):
  https://github.com/ROCm/hrx-system (`libamdf/README.md`, `releases`, targets).
- XDNA execution semantics: `docs/reference/amd/xdna/execution.md`.
- Acquiring Loom (Windows): `loom/getting-started/acquiring-loom`.
- NPU driver (Windows): `libamdf/README.md` -> `npu_sw_installer.exe`.
- Upstream server: https://github.com/HawgAuto/HTR-xdna-server
