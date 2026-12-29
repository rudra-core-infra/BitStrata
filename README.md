# BitStrata (`v1.1.0` / Engine v4.1)

**Zero-dependency, pure C++20 high-dimensional vector search (ANNS) engine** combining streaming `PiPNN` partition-local graph construction, `TurboSlice` rotated 4-bit prefix prefiltering, `Nested 4+4` (8-bit residual) zero-FP32 reranking, `32 KiB` L1D-resident visited hashing, delta-varint CSR compression, and runtime-dispatched `AVX-512` (`VNNI` + `VPOPCNTDQ`) / `AVX2+FMA` micro-kernels.

- **Zero external dependencies:** Pure C++20 STL + `<immintrin.h>` + `<thread>`/`<atomic>` only.
- **Universal Runtime-Dispatched C-ABI & Python API:** A single `221 KiB` `libbitstrata.so` runs safely on any x86_64 Linux CPU and automatically activates Zen-4 `avx512_vnni` when available.
- **Bit-exact determinism:** Identical checksums across `1T == 2T == 8T == reversed query order`.
- **Verified:** `19/19` test suites passing across Native Zen-4, Portable AVX2+FMA, Scalar, Runtime Dispatch, and `ASan+UBSan` (0 errors, 0 leaks).

## Verified Real-Silicon Benchmarks

Measured apples-to-apples on **AMD Ryzen 5 8600G Zen 4 (6C/12T, AVX-512F/BW/VL/VPOPCNTDQ/VNNI, 16 GB DDR5-5200, Ubuntu WSL2)** using OS `/proc/self/status` `VmRSS` & `VmHWM`. Full tables in [`BENCHMARKS.md`](BENCHMARKS.md).

### SIFT1M (`1,000,000 x 128-D`, `Q=10,000`, `k=10`)

| Metric / Bracket | BitStrata v4.1 (`v1.1.0`) | HNSWlib (`M=16`) | FAISS 1.16.1 (`HNSW32`) |
|---|---:|---:|---:|
| **Build Time (8T)** | **27.22 s** (`PiPNN`, `1.61 GiB` peak) | 69.24 s | 98.39 s |
| **~96% R@10 (8T)** | **84,724.7 QPS** @ 0.9610 (`870 MiB`) | 34,378.4 QPS @ 0.9634 (`1,302 MiB`) | 32,203.7 QPS @ 0.9686 (`1,383 MiB`) |
| **~97.6% R@10 (8T)** | **48,284.9 QPS** @ 0.9759 (`PiPNN`) | — | — |
| **~99.1% R@10 (8T)** | **33,921.5 QPS** @ 0.9912 (`870 MiB`) | 18,942.2 QPS @ 0.9892 (`1,302 MiB`) | 18,060.9 QPS @ 0.9914 (`1,383 MiB`) |
| **Zero-FP32 `Nested8`** | **31,210.0 QPS** @ 0.9576 (**444 MiB**) | — | — |

### GIST1M (`1,000,000 x 960-D`, `Q=1,000`, `k=10`)

| Metric / Bracket | BitStrata v4.1 (`PiPNN R=48`) | HNSWlib (`M=16`) | FAISS 1.16.1 (`HNSW32`) |
|---|---:|---:|---:|
| **Build Time (8T)** | **85.35 s** (`5.83 GiB` peak) | 329.89 s | 458.38 s |
| **~88.5% R@10 (8T)** | **9,634.1 QPS** @ 0.8866 (`4,996 MiB`) | 3,010.5 QPS @ 0.8998 (`7,612 MiB`) | 3,682.9 QPS @ 0.8834 (`7,653 MiB`) |
| **~92.5% R@10 (1T / 8T)** | **1,320.7 / 6,892.6 QPS** @ 0.9254 | — | 974.8 / 2,998.7 QPS @ 0.9103 |
| **~94.7% R@10 (1T / 8T)** | **1,110.6 / 3,150.6 QPS** @ 0.9474 | — | 676.3 / 2,152.6 QPS @ 0.9423 |
| **Zero-FP32 `Nested8`** | **6,820.8 QPS** @ 0.9092 (**1,334 MiB**) | 3,010.5 QPS @ 0.8998 (`7,612 MiB`) | 2,998.7 QPS @ 0.9103 (`7,653 MiB`) |

## Quick Start (Python & C++20)

    # C++20 native build & 19/19 verification suites
    make clean && make test && make -j8

    # Portable runtime-dispatched shared library + Python API
    make shared-portable
    cp build/libbitstrata.so python/bitstrata/
    PYTHONPATH=python python3 tests/test_python_api.py

    # Python usage
    import numpy as np, bitstrata
    idx = bitstrata.Index(dim=128, builder="pipnn")
    idx.fit(xb, threads=8)
    ids, dists = idx.search(xq, k=10, ef=64, rerank_k=32)

## License

Dual-licensed under **AGPL-3.0-only** and a **Commercial License**. See [`LICENSE`](LICENSE) and [`COMMERCIAL_LICENSE.md`](COMMERCIAL_LICENSE.md).
