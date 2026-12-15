# Research & References

`HTR-XDNA2-server-` serves **Qwen4-35B-A3B**, **Inkling-2-Mini**, and **LFM3 / d1** models on **AMD Strix Halo** (`XDNA2` `AIE2P` NPU + Zen 5 CPU, zero GPU). This page tracks the published research papers, hardware manuals, and open-source systems whose ideas or algorithms are directly incorporated into this repository.

For the underlying `SO4` trellis quantization codec and calibration bibliography (`QTIP`, `QuIP#`, `CurveTQ`, `MaCa`, `MoEQuant`), see [`HawgAuto/HTR-HaloTrellis-Quantizer/docs/REFERENCES.md`](https://github.com/HawgAuto/HTR-HaloTrellis-Quantizer/blob/main/docs/REFERENCES.md) and [`LINEAGE.md`](https://github.com/HawgAuto/HTR-HaloTrellis-Quantizer/blob/main/docs/LINEAGE.md).

---

## 1. Per-Layer Embedding (PLE) Compression & Unified-Memory Systems

| Method / Component | Paper / Source | Link | How it connects to `HTR-XDNA2-server-` |
|---|---|---|---|
| **4-Bit Gaussian Lloyd-Max Layer-1 PLE (`ple_lm4`)** | ALDRISE Engine v5.9 (`Aldrise/aldrise-qwen4-spark`, Apache-2.0, `q4_ple_4bit_format.h`); S. P. Lloyd (1982), *Least Squares Quantization in PCM*; J. Max (1960), *Quantizing for Minimum Distortion* | [Aldrise/aldrise-qwen4-spark](https://github.com/Aldrise/aldrise-qwen4-spark) · [IEEE Trans. IT 1982](https://doi.org/10.1109/TIT.1982.1056489) | Directly inspired `ple_lm4` (`scripts/q4_ple_lm4_convert.py`, `src/qwen4_ple_ssd.c`): compresses Qwen4's 160M×128 BF16 PLE table (`38.15 GiB`) by 4× to a 16-centroid 4-bit Lloyd-Max table (`9.54 GiB`, `64 B/row`, AVX-512BW `vpermw`), enabling optional full UMA RAM residency (`--ple-storage ram`) or 4× lighter `io_uring` SSD gather (`--ple-storage ssd`). |
| **Global-Scaled `FP8G` PLE & Reasoning-Aware Prefix Snapshotting (`Halogen`)** | `peonist-ai/halogen-flash-server` & `peonist-ai/halogen-qwen4-35b-a3b-ht4` (Apache-2.0) | [halogen-flash-server](https://github.com/peonist-ai/halogen-flash-server) · [halogen-qwen4-ht4](https://huggingface.co/peonist-ai/halogen-qwen4-35b-a3b-ht4) | Directly inspired `--ple-format fp8g` (`19.07 GiB`, IEEE/OCP FP8 E4M3FN + single global FP32 scale, `31.53 dB` SQNR in `src/qwen4_ple_ssd.c`), reasoning-omitted multi-turn GDN prefix snapshotting, and dynamic `spec_cost` draft-depth concepts. |
| **Async `io_uring` NVMe Gather** | Linux `io_uring` asynchronous I/O interface | [Linux `io_uring`](https://kernel.dk/io_uring.pdf) | Persistent 1-thread `io_uring` (`QD=256`) cold PLE gather (`src/qwen4_ple_ssd.c`) avoiding OpenMP contention and `POSIX_FADV_DONTNEED` inode-lock stalls. |

---

## 2. Speculative Decoding, Suffix Drafting & Coarse LM-Head Screening

| Method / Component | Paper / Source | Link | How it connects to `HTR-XDNA2-server-` |
|---|---|---|---|
| **Dual-SAM (Bounded Suffix-Automaton Drafter)** | ALDRISE Engine (`Aldrise/aldrise-qwen4-spark`, Apache-2.0); Y. Hu et al., *SAM-Decoding*; G. Oliaro et al., *SuffixDecoding* | [Aldrise/aldrise-qwen4-spark](https://github.com/Aldrise/aldrise-qwen4-spark) · [arXiv:2411.10666](https://arxiv.org/abs/2411.10666) · [arXiv:2411.04975](https://arxiv.org/abs/2411.04975) | Directly inspired the bounded `Dual-SAM` suffix-automaton drafter with length-adaptive caps and most-recent `endpos` tracking (`src/qwen4_so4_engine.c`, commits `bd57972` / `3858b2e`). |
| **2-Bit Coarse LM-Head Screening (`head_screen`)** | `powderluv/plasm` (`head_screen` 2-bit Lloyd-Max coarse vocab screening) | [powderluv/plasm](https://github.com/powderluv/plasm) | Directly inspired our `2-bit` `g=128+H128` coarse `TGT_LM` / `MTP` screen and L3-fit `514`-block Tier-0 coarse screening with exact `SO4` re-scoring (`src/qwen4_so4_engine.c`, commits `f7115dc` / `879f99a` / `c6ab443`). |
| **Speculative Decoding (`T > 0` Exact Rejection Sampling)** | Y. Leviathan, M. Kalman, Y. Matias, *Fast Inference from Transformers via Speculative Decoding*; C. Chen et al., *Accelerating Large Language Model Decoding with Speculative Sampling* | ICML 2023 · [arXiv:2211.17192](https://arxiv.org/abs/2211.17192) · [arXiv:2302.01318](https://arxiv.org/abs/2302.01318) | Lossless (`0-TV`) rejection sampling and residual resampling for MTP and Dual-SAM speculative verification (`src/qwen4_so4_engine.c`). |

---

## 3. Hybrid Linear Attention (`GDN`), Sparse Attention (`QSA`) & Prefix Caching

| Method / Component | Paper / Source | Link | How it connects to `HTR-XDNA2-server-` |
|---|---|---|---|
| **Gated DeltaNet (`GDN`) & WY / Tree-WY Speculative Verification** | S. Yang, J. Kautz, A. Hatamizadeh, *Gated Delta Networks: Improving Mamba2 with Delta Rule*; C. Bischof & C. Van Loan (1987), *The WY Representation for Products of Householder Matrices*; *TreeWY* / ALDRISE `Tree-WY` | ICLR 2025 · [arXiv:2412.06464](https://arxiv.org/abs/2412.06464) · [arXiv:2608.20961](https://arxiv.org/abs/2608.20961) · [Aldrise/aldrise-qwen4-spark](https://github.com/Aldrise/aldrise-qwen4-spark) | Underlies Qwen4's 3:1 Gated DeltaNet layers and motivates our zero-backup deferred-flush Rank-K GDN speculative verify and pipelined `sk0` lookahead (`src/qwen4_so4_engine.c`, commits `ea47f2b` / `04fd6fd`). |
| **Radix Prefix Caching** | L. Zheng et al., *SGLang: Efficient Execution of Structured Language Model Programs* | NeurIPS 2024 · [arXiv:2312.07104](https://arxiv.org/abs/2312.07104) | Rolling SHA-256 16-token block radix prefix cache for text and multimodal sessions (`src/engine_scheduler.py`, `src/qwen4_so4_engine.c`). |
| **Max-Anchored `nobin0` Radix Top-K Selection (`CIRU`)** | CIRU Strix Halo (`ciru-ai` / `Ciru G4`); vectorized Zen 5 AVX-512 `O(N)` radix selection (`src/q4_radix_select.h`) | [ciru-ai](https://github.com/ciru-ai) · [CIRU-IU4](https://huggingface.co/jcbtc/Qwen3.8-Flash-CIRU-STRIX-IU4) | Replaces `O(N log N)` `qsort` across QSA sparse-attention block selection and vocabulary candidate filtering with strictly `O(N)` zero-allocation AVX-512 radix passes. |

---

## 4. `SO4` Trellis Quantization & `XDNA2` (`AIE2P`) NPU Lineage

| Method / Component | Paper / Source | Link | How it connects to `HTR-XDNA2-server-` |
|---|---|---|---|
| **HTR `SO4-3.00` / `SO4-K5.0` Trellis Codec** | `HawgAuto/HTR-HaloTrellis-Quantizer`; built on **QTIP** (NeurIPS 2024), **QuIP#** (ICML 2024), & **CurveTQ** | [HTR-HaloTrellis-Quantizer](https://github.com/HawgAuto/HTR-HaloTrellis-Quantizer) · [arXiv:2406.11235](https://arxiv.org/abs/2406.11235) · [arXiv:2402.04396](https://arxiv.org/abs/2402.04396) · [arXiv:2610.09212](https://arxiv.org/abs/2610.09212) | Defines the 11-bit (`2048`-entry) LUT trellis format and `SO4-K5.0` dense / `SO4-K3.0` MoE kernels (`src/quantize_qwen4_so4.py`, `kernels/qwen4/`). |
| **AMD `XDNA2` (`AIE2P`), `HRX / Loom` & `FastFlowLM`** | AMD *AIE-ML v2 Architecture Manual* (`AM027`); `ROCm/hrx-system`; `ROCm/FastFlowLM` | [AMD AM027](https://docs.amd.com/r/en-US/am027-versal-aie-ml-v2/Overview) · [ROCm/hrx-system](https://github.com/ROCm/hrx-system) · [ROCm/FastFlowLM](https://github.com/ROCm/FastFlowLM) | Powers the XRT-free native `amdxdna` HAL (`src/xdna_hal.c`), persistent 32-tile `retain` `AIE2P` ring kernels (`kernels/qwen4/resident_*.loom`), and Mem-Tile `64 B`-aligned DMA pipelines. |
