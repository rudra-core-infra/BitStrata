# BitStrata (`v1.0.0` / Engine v4.0)

**Zero-dependency, pure C++20 high-dimensional vector search (ANNS) engine** combining `PiPNN`-style partition-local graph construction, `TurboSlice` rotated 4-bit prefix prefiltering, `Nested 4+4` (8-bit residual) zero-FP32 reranking, `32 KiB` L1D-resident visited hashing, delta-varint CSR compression, and native Zen-4 `AVX-512` (`VNNI` + `VPOPCNTDQ`) micro-kernels.

- **Zero external dependencies:** Pure C++20 STL + `<immintrin.h>` + `<thread>`/`<atomic>` only.
- **Bit-exact determinism:** Identical result checksums across `1T == 2T == 8T == reversed query order`.
- **Portable SIMD matrix:** Native `AVX-512` (`VNNI` `vpdpbusd` + `VPOPCNTDQ` `vpopcntq`), Portable `AVX2+FMA+POPCNT`, and Pure Scalar fallbacks — zero warnings under `-std=c++20 -Wall -Wextra -Wpedantic -Wshadow -Werror`.
- **Verified:** `18/18` test suites passing across Native, Portable AVX2, Scalar, and `ASan+UBSan` (0 errors, 0 leaks).

## Verified Real-Silicon Benchmarks

Measured apples-to-apples on **AMD Ryzen 5 8600G Zen 4 (6C/12T, AVX-512F/BW/VL/VPOPCNTDQ/VNNI, 16 GB DDR5-5200, Ubuntu WSL2)** using OS `/proc/self/status` `VmRSS`. Full tables & baseline scripts in [`BENCHMARKS.md`](BENCHMARKS.md).

### SIFT1M (`1,000,000 × 128-D`, `Q=10,000`, `k=10`)

| Metric / Bracket | BitStrata v4.0 | HNSWlib (`M=16`) | FAISS 1.16.1 (`HNSW32`) |
|---|---:|---:|---:|
| **Build Time (8T)** | **44.30 s** (`PiPNN`) | 69.24 s | 98.39 s |
| **~96% R@10 (8T)** | **84,724.7 QPS** @ 0.9610 (`870 MiB`) | 34,378.4 QPS @ 0.9634 (`1,302 MiB`) | 32,203.7 QPS @ 0.9686 (`1,383 MiB`) |
| **~99.1% R@10 (8T)** | **33,921.5 QPS** @ 0.9912 (`870 MiB`) | 18,942.2 QPS @ 0.9892 (`1,302 MiB`) | 18,060.9 QPS @ 0.9914 (`1,383 MiB`) |
| **Zero-FP32 `Nested8`** | **31,210.0 QPS** @ 0.9576 (**444 MiB**) | — | — |

### GIST1M (`1,000,000 × 960-D`, `Q=1,000`, `k=10`)

| Metric / Bracket | BitStrata v4.0 (`PiPNN R=48`) | HNSWlib (`M=16`) | FAISS 1.16.1 (`HNSW32`) |
|---|---:|---:|---:|
| **Build Time (8T)** | **118.26 s** | 329.89 s | 458.38 s |
| **~88.5% R@10 (8T)** | **9,634.1 QPS** @ 0.8866 (`4,996 MiB`) | 3,010.5 QPS @ 0.8998 (`7,612 MiB`) | 3,682.9 QPS @ 0.8834 (`7,653 MiB`) |
| **~92.5% R@10 (1T / 8T)** | **1,320.7 / 6,892.6 QPS** @ 0.9254 | — | 974.8 / 2,998.7 QPS @ 0.9103 |
| **~94.7% R@10 (1T / 8T)** | **1,110.6 / 3,150.6 QPS** @ 0.9474 | — | 676.3 / 2,152.6 QPS @ 0.9423 |
| **Zero-FP32 `Nested8`** | **6,820.8 QPS** @ 0.9092 (**1,334 MiB**) | 3,010.5 QPS @ 0.8998 (`7,612 MiB`) | 2,998.7 QPS @ 0.9103 (`7,653 MiB`) |

*Honest Engineering Notes:*
- On `SIFT1M`, `--builder pipnn` builds in `44.3s` (`74.2k` QPS @ `93.5%`, `44.6k` @ `97.5%`), while `--builder vamana` builds in `206.3s` for peak low-D recall (`84.7k` QPS @ `96.1%`, `33.9k` @ `99.1%`). Both builders are included.
- During `PiPNN` construction, temporary edge-merge buffers currently peak at `VmHWM ~8.7–10.4 GiB` before dropping to steady-state RSS (`444–933 MiB` SIFT1M; `1,334–4,996 MiB` GIST1M). Streaming edge merge (`<5.5 GiB` peak) and Python bindings (for VIBE 2026) are scheduled for `v1.1.0`.

## Quick Start

    # Build native binary & run all 18 verification suites
    make clean && make test && make -j8

    # Portable AVX2+FMA build
    make clean && make PORTABLE=1 test

    # GIST1M with PiPNN + TurboSlice + zero-FP32 Nested8 reranking (~1.30 GiB RAM)
    ./build/bench_bitstrata --mode graph --builder pipnn --prefilter turboslice \
      --fvecs data/gist1m/gist_base.fvecs --query data/gist1m/gist_query.fvecs \
      --gt data/gist1m/gist_groundtruth.ivecs \
      --save-index data/gist1m/gist1m_v40.bstr \
      --k 10 --bq 2 --kernel auto --threads 8 --fixed-ef 192 --rerank-k 64 --rerank-mode nested8 --drop-raw

## License

Dual-licensed under **AGPL-3.0-only** and a **Commercial License**. See [`LICENSE`](LICENSE) and [`COMMERCIAL_LICENSE.md`](COMMERCIAL_LICENSE.md).
