# Changelog

## v1.1.0 (Engine v4.1) — 2026-12-29
- **Bounded-Memory Streaming `PiPNN` Construction:** Deterministic 256-leaf batches merged into fixed `max(96, 2R)` per-vertex reservoirs.
  - `SIFT1M` (8T): Build time dropped `44.30s -> 27.22s` (`2.54x` faster than HNSWlib, `3.61x` vs FAISS), peak `VmHWM` dropped `8,686 MiB -> 1,615 MiB` (`5.38x` reduction), and `ef=128` QPS jumped to `48,284.9 @ 0.9759`.
  - `GIST1M` (8T, `R=48`): Build time dropped `118.26s -> 85.35s` (`3.87x` faster than HNSWlib, `5.37x` vs FAISS), peak `VmHWM` dropped `10,407 MiB -> 5,834 MiB` (`-4.57 GiB`), holding `0.9254` R@10.
- **Portable Runtime-Dispatched C-ABI (`libbitstrata.so`, 221 KiB):** Single binary built without `-march=native` (`-DBITSTRATA_RUNTIME_DISPATCH`) exposes 9 `bs_*` symbols and automatically selects `avx512_vnni`, `avx512_vpopcnt`, `avx2_fma`, or `scalar` at runtime.
- **Zero-Binding Python Package (`bitstrata`):** `ctypes` + NumPy API (`fit`, `search`, `drop_raw`, `save`, `load`, `active_simd`) + `tests/test_python_api.py` + `pyproject.toml`.
- **GitHub Actions CI & Test 19:** Added `.github/workflows/ci.yml` and 19th verification suite covering streaming `PiPNN` determinism and C-ABI round-trips (`19/19` PASS across Native, Portable AVX2, Scalar, Runtime Dispatch, and ASan+UBSan).

## v1.0.0 (Engine v4.0) — 2026-12-29
- Initial public release of BitStrata — zero-dependency pure C++20 ANNS engine with `PiPNN` VNNI, `TurboSlice`, `Nested 4+4`, `32 KiB` L1D visited set, and `BSTRv400` / `BSTRv310` compatibility.
