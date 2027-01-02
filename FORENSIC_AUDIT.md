# Forensic Audit & v6.1 Verification Report

## 1. v6.1 (Public Release v3.0.0 — "TRUE APEX") Verification

Hard constraints satisfied:
- **Zero bloat on low-D (`D < 256`)** via `FastScanMode::Auto` (`orig_dim >= 256U`), eliminating ~625 MiB of unused `fastscan_blocks_` on 1M×128-D indexes while activating inline `FastScan-32` automatically on high-D (`D >= 256`) and skipping redundant duplicate `hub_fastscan_` / `hub_words_` allocations when inline FastScan-32 covers every vertex.
- **MAD-ANNS 2-stage software prefetching** (`_MM_HINT_T0` / `__builtin_prefetch` on x86/ARM64): Stage-1 beam loop prefetches the next unexpanded vertex's `fastscan_offsets_`, `f_add_ptr`, and `fastscan_blocks_` header + first code cache line; Stage-2 `FP32` and `Nested8` rerank loops use a 2-ahead (`i + 2`) prefetch pipeline.
- **Release LTO (`-flto=auto`, gracefully guarded)** enabled on `bench_bitstrata` and native `libbitstrata.so` (`shared-portable` omits `-flto=auto` to avoid GCC 12 `lto1` pragma-drop on multi-target `avx512fintrin.h` macros under `-Werror`).
- **All 6 Mandatory Regression Guards preserved and verified** (40/40 prior tests + 2 new tests = **42/42**, `bs_add` `raw_ptr` computed after `reserve()`, `bs_drop_raw` rejects unfitted index, Python `nq > 0` & `rerank_mode` validation, real `quay.io/pypa/manylinux_2_28_x86_64` wheel workflow, zero warnings under `-std=c++20 -Wall -Wextra -Wpedantic -Wshadow -Werror`).

### Cross-ISA & Sanitizer Verification Matrix (v6.1 / v3.0.0)

| Target | Flags | Result |
|---|---|---|
| Native | `-O3 -march=native -Werror` (+ `-flto=auto` on bench/native `.so`) | `42/42 PASS` (0 warnings) |
| Portable AVX2 | `-O3 -mavx2 -mfma -mpopcnt -Werror` | `42/42 PASS` (0 warnings) |
| Scalar | `-O3 -DBITSTRATA_FORCE_SCALAR -Werror` | `42/42 PASS` (0 warnings) |
| Runtime Dispatch | `-O3 -DBITSTRATA_RUNTIME_DISPATCH -Werror` | `42/42 PASS` (`simd=avx2_fma`, 0 warnings) |
| Shared Library (native LTO) | `make shared` (`-flto=auto -march=native -fPIC -shared`) | `PASS` (19/19 `bs_*` symbols) |
| Shared Library (portable) | `make shared-portable` (`-fPIC -shared -DBITSTRATA_RUNTIME_DISPATCH`) | `PASS` (19/19 `bs_*` symbols, `ctypes` tri-state + Guard 2 PASS) |
| AVX-512F/BW/VL/VPOPCNTDQ/VNNI | `-Werror -fsyntax-only` (3 TUs) | `PASS` (0 warnings; syntax-only on AVX2 host) |
| ASan + UBSan + LSan | `-O1 -g -fsanitize=address,undefined -Werror` | `42/42 PASS` (0 errors, 0 leaks) |
| ThreadSanitizer (TSan) | `-O2 -march=native -g -fsanitize=thread -Werror` | `42/42 PASS` (0 data races, 0 warnings) |
| Python API | `python3 -m py_compile` + `ctypes` | `PASS` (`numpy` not installed in container) |

### Key Measured v6.1 Highlights (AVX2+FMA+POPCNT Host)
- **Zero-Bloat `fastscan=auto` (`[TEST 41]`, `N=512`)**:
  - `D=128`: `auto = 0 B`, `on = 559,108 B` (`BSTRv600` save/load round-trip preserves exact bytes & checksums).
  - `D=384`: `auto = 1,345,540 B`, `off = 0 B` (`BSTRv600` save/load round-trip preserves exact bytes & checksums).
  - `D=960` (`[TEST 42]`, `N=1024`): `auto = 4,788,228 B` (`1T == 8T == reversed` PASS, exact `R@10` parity vs `Off`).
- **High-D `D=960` `FastScan-32` + 2-Stage Prefetch (`N=2048, Q=48, T=4, R=48`)**:
  - `ef=96 elastic r32`: **23,555.8 QPS** (P99 `177.2 us`, `Stage2%=80.6%`, `R@10=1.0000`) vs `fastscan=0` `21,059.5 QPS` (P99 `187.1 us`, `Stage2%=94.5%`) — **+11.9% QPS**.
  - `ef=128 elastic r32`: **20,602.9 QPS** (P99 `199.4 us`, `Stage2%=70.7%`, `R@10=1.0000`) vs `fastscan=0` `18,375.4 QPS` (P99 `258.0 us`, `Stage2%=92.1%`) — **+12.1% QPS, -22.7% P99**.
  - `ef=192 elastic r32`: **16,495.1 QPS** (P99 `212.9 us`, `Stage2%=67.0%`, `R@10=1.0000`) vs `fastscan=0` `15,992.2 QPS` (P99 `257.0 us`, `Stage2%=90.8%`) — **-17.2% P99**.
- **Low-D `D=128` (`N=4096, Q=80, T=4, R=32`)**:
  - `fastscan=auto (active=0)`: **0 B** FastScan overhead (`VmRSS=19.7 MiB` vs `24.3 MiB` with `fastscan=1`).
  - Explicit `fastscan=1`: **82,918.2 QPS** at `ef=64 elastic r0` (`R@10=0.8962`), **76,163.0 QPS** at `ef=48 elastic r32` (`R@10=1.0000`).

### Real Issues Caught & Fixed in v6.1
- **V61-01 (P0 — High-D FastScan Gate Bug)**: `hub_graph.hpp` previously blocked `build_inline_fs` and `use_inline_fs` whenever `hub_uses_turboslice_` (`d_pad >= 512`) was true, preventing `FastScan-32` from ever building on `D=384+`/`D=960` GIST1M. Removed the `!hub_uses_turboslice_` / `!use_turboslice` blockers so high-D uses inline `FastScan-32` Stage-1 **plus** `refine_turboslice_nibbles` Stage-2.
- **V61-02 (P1 — Memory Bloat)**: Unconditional `fastscan_blocks_` allocated ~625 MiB on `D=128` 1M-vector indexes and duplicated `hub_fastscan_`/`hub_words_` for hubs. Implemented `FastScanMode::Auto` (`dim >= 256`) and skipped duplicate hub tables when inline FastScan-32 covers every vertex.
- **V61-03 (P1 — GCC 12 LTO Compatibility)**: GCC 12.2 `lto1` drops `#pragma GCC diagnostic ignored` inside `__attribute__((target("avx512*")))` intrinsics headers under `-Werror`. Kept `-flto=auto` enabled on `bench_bitstrata` and native `libbitstrata.so` while omitting `-flto=auto` only on `shared-portable` (`-DBITSTRATA_RUNTIME_DISPATCH`).

## 2. Retained v6.0, v5.0 & v4.2 Audit History
- **V6-01..V6-06**: `PdxIndex::build_with_codec()` odd-dim `centroid_buf()` bounds fix, `FastScan-32` Stage-1 gate + sparse-tail skip, `ensure_mutable_overlay()` `mmap(PROT_READ)` copy-on-write, Guards 1–3 (`bs_add`, `bs_drop_raw`, Python `Index.search`).
- **V5-01..V5-03**: `FileHeaderV500` 128B layout, `payload_fnv32` integrity verification on `mmap`, GCC `-Waggressive-loop-optimizations` fix in `dot_f32_*`.
- **RT-01..RT-10 (P0–P3)**: Bounds-checked `AlignedBuffer`/`CompressedCSR`/`load_fvecs`/`load_ivecs`, transactional `load_index()`, `NaN`/`Inf`/overflow guards, strict `float32` Python surface, `catch (...)` C-ABI parity. All verified under `[TEST 1]..[TEST 42]`.
