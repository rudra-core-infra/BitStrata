# Changelog

## v1.0.0 (Engine v4.0) — 2026-12-29
- **Initial public release** of BitStrata — zero-dependency pure C++20 ANNS engine.
- **`PiPNN` Partition-Local Graph Builder (`AVX-512 VNNI`):** Deterministic overlapping ball-carving + cache-resident leaf all-pairs GEMM (`_mm512_dpbusd_epi32` / widened `_mm256_maddubs_epi16`) + DiskANN `RobustPrune`. Cuts 8T build time to `44.3s` on SIFT1M and `118.3s` on GIST1M.
- **`TurboSlice` Prefix-4-Bit High-D Prefilter (`D_pad >= 512`):** Tuning-free JL lower-bound filtering on the leading 256 rotated dimensions (2 cache lines) before fetching suffix nibbles.
- **`Nested 4+4` (8-Bit Residual) Zero-FP32 Reranking:** Separate cold 4-bit residual plane (`u4_residual`) enabling `--drop-raw` high-recall reranking in `444 MiB` (SIFT1M) and `1,334 MiB` (GIST1M — `5.74x` less RAM than FAISS/HNSWlib).
- **L1D Visited Hash Set & `alignas(64)` Zero-False-Sharing Workspaces:** `32 KiB` L1D-resident visited set with overflow fallback + dynamic chunk work-stealing.
- **Forensic SIMD Safety:** Zero `int16_t` saturation up to `D_pad=1536`, `BSTRv400` binary save/load (backward compatible with `BSTRv310`), and `18/18` verification suites passing across Native, Portable AVX2+FMA, Scalar, and ASan+UBSan.
