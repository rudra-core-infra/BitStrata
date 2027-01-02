# Changelog

All notable changes to **BitStrata** (`rudra-core-infra/BitStrata`) are documented here.

## [6.1 / Public v3.0.0] — "TRUE APEX"

### Added
- **Zero-Bloat `fastscan=auto` Policy (`hub_graph.hpp`, `c_api.h`, `bitstrata_c_api.cpp`, `bench_bitstrata.cpp`, `python/bitstrata/__init__.py`)**:
  - Added `FastScanMode { Auto, On, Off }` (`Auto` activates inline `FastScan-32` iff `orig_dim >= 256`).
  - `D=128` indexes allocate **0 B** of `fastscan_blocks_` under `auto` or `off`, eliminating ~625 MiB of unused index/RSS bloat at 1M vectors.
  - Skips duplicate `hub_fastscan_` / `hub_words_` allocations when inline `FastScan-32` covers every vertex.
  - C-ABI `bs_set_fastscan(idx, enabled)` keeps its exact signature with tri-state semantics (`< 0` = auto, `0` = off, `> 0` = on); Python accepts `fastscan="auto" | True | False`.
- **MAD-ANNS 2-Stage Software Prefetching (`hub_graph.hpp`)**:
  - Stage-1 beam loop prefetches the next unexpanded vertex's `fastscan_offsets_`, `f_add_ptr`, and `fastscan_blocks_` header + first code cache line via `_MM_HINT_T0` / `__builtin_prefetch`.
  - Stage-2 `FP32` and `Nested8` rerank loops use a 2-ahead (`i + 2`) prefetch pipeline.
- **Release LTO & Native Apple Silicon CI**:
  - Enabled gracefully guarded `-flto=auto` on `bench_bitstrata` and native `libbitstrata.so` in `Makefile` and `CMakeLists.txt` (`shared-portable` omits `-flto=auto` to avoid GCC 12 `lto1` pragma-drop on multi-target AVX-512 intrinsics headers).
  - Added native `macos-15` (Apple Silicon ARM64 NEON) job to `.github/workflows/ci.yml`.
- **Verification Expansion (`40/40` → `42/42`)**:
  - `[TEST 41]`: Zero-bloat `fastscan=auto` (`D=128` == 0 B, `D=384` > 0 B, explicit `On`/`Off` overrides, `BSTRv600` save/load round-trip).
  - `[TEST 42]`: High-D `D=960` `FastScan-32` + 2-stage prefetch (`1T == 8T == reversed`, recall parity vs `Off`, `Nested8` determinism).

### Fixed
- Removed `!hub_uses_turboslice_` / `!use_turboslice` blockers so `D >= 512` (`D=768/960/1536`) actually builds and executes inline `FastScan-32` Stage-1 alongside `TurboSlice` Stage-2 refinement.

## [6.0 / Public v3.0.0] — "APEX / Leaderboard Breaker Edition"
- Inline neighbor `FastScan-32` SIMD LUT engine (`fastscan32.hpp`), `PDX` vertical 4-dim progressive early-exit scanner (`pdx_scanner.hpp`), native `ColBERT`/`ColPali` `MaxSim`, ARM64 NEON backend, `BSTRv600` zero-copy `mmap`, `VIBE` adapter, manylinux wheel CI, Guards 1–3, and 40/40 verification suite.

## [5.0 / Public v2.0.0] — "2027 Monster Upgrade"
- Native `L2` / `Cosine` / `IP` (MIPS) metrics, cache-aware vertex reordering, filtered ANNS (`search_filtered`), dynamic `add`/`remove`/`compact`, zero-copy `BSTRv500` `mmap`, and 32/32 verification suite.

## [4.2 / Public v1.1.1] — Red-Team Forensic Hardening
- Resolved RT-01..RT-10 (P0–P3) across persistence, overflow guards, strong exception safety, degenerate inputs, Python strict `float32`, and C-ABI hygiene. Expanded suite to 24/24 with ASan+UBSan and TSan.
