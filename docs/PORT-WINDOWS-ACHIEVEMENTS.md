# Windows port — achievements & validation report

Native Windows port of the HTR-XDNA server on AMD XDNA2, using the HRX/Loom SDK
(`libamdf` over MCDM/KMT) instead of the Linux `amdxdna` + `/dev/accel` path.
Build + shim + validation only — no engine logic changes.

Status: **complete and validated end-to-end on real NPU silicon** (2026-12-04).
PR: https://github.com/HawgAuto/HTR-NPU-Engine-/pull/2

## Environment

| | |
|---|---|
| Host | toth — AMD Ryzen AI MAX+ 395 (Strix Halo), Windows 11 x86-64 |
| NPU | `amd.xdna.strix_halo.17f0_11` (AIE2P), PCI `0000:c6:00.1`, `Activation: OK` |
| Driver | AMD Ryzen AI SW 1.8.0, NPU driver `32.0.20102.3930` |
| Compiler | clang-cl 22.1.3 (`C:\Program Files\LLVM`), `libomp` |
| Model | `hstolte/LFM3-1.7B-HTR-SO4` (1,400.6 MB total; `weights_so4.bin` = 648,019,968 B) |

## Deliverables

| File | Purpose |
|---|---|
| `scripts/build_hal.ps1` | clang-cl build of `src/xdna_combined.c` → `libxdna_hal.dll`; auto import-lib from `iree.dll`, stages `iree.dll`/`libomp.dll` |
| `scripts/xdna_hal.def` | 57 exports: all `xdna_*` HAL calls + all `so4_engine_*` entry points |
| `src/win_compat.h` | pthread → Win32 (`CRITICAL_SECTION`/`CONDITION_VARIABLE`/`CreateThread`), `clock_gettime` → QPC, `aligned_alloc`/`malloc`/`calloc` → `_aligned_*` |
| `src/platform_compat.h` | `SO4_ALIGNED`, `__restrict__` portability shims |
| `src/lfm3_so4_engine.c` | GNU-asm VNNI microkernel → AVX-512 intrinsics; 76 `__attribute__((aligned))` → `__declspec(align)` |
| `src/xdna_hal.c` | 2 aligned locals ported |
| `src/{so4_runner,engine_scheduler}.py` | `.dll` loading + `os.add_dll_directory` |
| `openai_server.py`, `src/openai_server.py` | robust launcher; `KMP_DUPLICATE_LIB_OK` default |
| `docs/PORT-WINDOWS.md` | port plan, toolchain, validated build/run |

## Validation results

**Build & load**
- `build_hal.ps1` → exit 0; `libxdna_hal.dll` 483,328 B; dependents `iree.dll`, `libomp.dll`.
- 57 exports present, incl. `so4_engine_create`.
- `xdna_open("xdna://0?columns=8")` → live handle; `xdna_close` OK.

**Engine & ELF admission (MCDM)**
- 28 NPU kernels admitted (`5 i8_64`, `5 i8_128`).
- Engine 24 layers, H=2048, I=7680, V=128000; weight slab 648 MB loaded in 129–340 ms.

**Numeric parity (`so4_runner.py`)**
| Check | Result |
|---|---|
| Hybrid VNNI+NPU vs Pure-NPU (M=1, M=8) | **cos = 1.000000, max_diff = 0.00e+00, top-1 exact** |
| 64-tok prefill vs M=8 decode | cos = 0.999491 |
| Turbo i8 vs on-NPU so4 (M=300 / M=1024) | cos = 0.997634 / 0.999093, top-1 match |
| Lossless M=8 speculative decode | `exact=True` |

The intrinsics rewrite of the asm VNNI kernel is **bit-identical** to the original.

**Performance**
| Path | Throughput |
|---|---|
| Prefill M=256 / 512 / 1024 / 2048 | 2229 / 2691 / 6230 / 6296 tok/s |
| Decode M=1 pure-NPU / hybrid-VNNI | 25.1 / 96.6 tok/s |
| M=8 verify (128 tok) pure / hybrid | 160 / 274 tok/s |

**Server (OpenAI-compatible)**
- `GET /health` → `{"status":"ok","active_model":"LFM3-1.7B-HTR-SO4",...}`.
- `POST /v1/chat/completions` → correct answers, `finish_reason:"stop"`, ~74–79 tok/s decode.

**Model quality**
- Held-out PPL ≈ **10.28** (511 tok, encyclopedic text) — sane for a 1.7B model.
- "17 sheep, all but 9 run away" → **"9 sheep remain."** (correct).
- Capital of Australia → **Canberra**, with correct 1908 Sydney/Melbourne rationale.
- (Reasoning model: hard prompts need a larger `max_tokens` budget or `finish_reason`
  is `length` with empty `content` — that is truncation, not wrong output.)

## Reproduce

```powershell
# build (clang-cl required)
$env:IREE_LIB = 'C:\src\_htr-build\iree.lib'   # or point at iree.dll
./scripts/build_hal.ps1

# parity + benchmarks
.\.venv\Scripts\python.exe src\so4_runner.py `
  --model models\LFM3-1.7B-HTR-SO4 `
  --tokenizer models\LFM3-1.7B-HTR-SO4\tokenizer.json

# serve
.\.venv\Scripts\python.exe openai_server.py `
  --model-dir models\LFM3-1.7B-HTR-SO4 --host 127.0.0.1 --port 8098
```

## Known limitations / next steps

- **clang-cl required**: MSVC `cl.exe` rejects GNU OpenMP loop forms (C3015/C3929) and
  bf16 vector casts (C2440).
- **Dual OpenMP runtime**: torch/oneDNN (`libomp140`) + engine (`libomp`); server sets
  `KMP_DUPLICATE_LIB_OK=TRUE`. Long-term, drop the second runtime.
- **Not yet exercised on Windows**: Omni (vision/audio) and d1 decisions; hot-swap/batching.
  The text path is fully validated.
