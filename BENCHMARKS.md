# BitStrata v1.0.0 (Engine v4.0) — Reproducible Benchmark Report

## Hardware & Environment
- **CPU:** AMD Ryzen 5 8600G (Zen 4, 6C/12T, AVX-512F/BW/VL/VPOPCNTDQ/VNNI)
- **RAM:** 16 GB DDR5-5200
- **OS:** Ubuntu Linux (WSL2)
- **Compiler:** `g++` C++20 (`-O3 -march=native -std=c++20 -Wall -Wextra -Wpedantic -Wshadow -Werror`)
- **Zen-4 Disassembly Proof:** `vpdpbusd` = 19 instructions, `vpopcntq` = 28 instructions in `build/bench_bitstrata`
- **Memory Metric:** Honest OS `/proc/self/status` `VmRSS`
- **Baselines:** `hnswlib` (`M=16, ef_construction=200`) and `faiss-cpu 1.16.1` (`IndexHNSWFlat`, `M=32, efConstruction=200`), run via `benchmarks/run_sift1m_baselines.py` and `benchmarks/run_gist1m_baselines.py` on the exact same machine and datasets.

## 1. SIFT1M (`N=1,000,000`, `D=128`, `Q=10,000`, `k=10`)

| Engine & Config | Build (8T) | T | QPS | R@10 | TailP99 | VmRSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| **BitStrata v4.0 (`Vamana`, `ef=64, r32`)** | 206.30 s | 8 | **84,724.7** | **0.9610** | 0.6000 | **869.7** |
| **BitStrata v4.0 (`Vamana`, `ef=192, r32`)** | 206.30 s | 8 | **33,921.5** | **0.9912** | 0.8000 | **869.7** |
| **BitStrata v4.0 (`PiPNN`, `ef=64, r32`)** | **44.30 s** | 8 | 74,159.6 | 0.9347 | 0.5000 | 932.7 |
| **BitStrata v4.0 (`PiPNN`, `ef=128, r32`)** | **44.30 s** | 8 | 44,617.5 | 0.9754 | 0.7000 | 932.7 |
| **BitStrata v4.0 (`PiPNN`, `ef=192, r32`)** | **44.30 s** | 8 | 29,516.9 | 0.9871 | 0.8000 | 932.7 |
| **BitStrata v4.0 (`PiPNN Nested8 --drop-raw, ef=64`)** | **44.30 s** | 8 | **84,900.0** | 0.9136 | 0.5000 | **444.3** |
| **BitStrata v4.0 (`PiPNN Nested8 --drop-raw, ef=192`)** | **44.30 s** | 8 | **31,210.0** | 0.9576 | 0.8000 | **444.4** |
| HNSWlib-M16 (`ef=64`) | 69.24 s | 8 | 34,378.4 | 0.9634 | 0.7000 | 1,302.0 |
| HNSWlib-M16 (`ef=128`) | 69.24 s | 8 | 18,942.2 | 0.9892 | 0.8000 | 1,302.0 |
| FAISS 1.16.1 HNSW32 (`ef=48`) | 98.39 s | 8 | 32,203.7 | 0.9686 | 0.7000 | 1,382.5 |
| FAISS 1.16.1 HNSW32 (`ef=96`) | 98.39 s | 8 | 18,060.9 | 0.9914 | 0.8000 | 1,382.5 |

## 2. GIST1M (`N=1,000,000`, `D=960`, `Q=1,000`, `k=10`)

| Engine & Config | Build (8T) | T | QPS | R@10 | TailP99 | VmRSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| **BitStrata v4.0 (`PiPNN R=48`, `ef=128, r64`)** | **118.26 s** | 8 | **9,634.1** | **0.8866** | 0.4000 | **4,996.3** |
| **BitStrata v4.0 (`PiPNN R=48`, `ef=192, r64`)** | **118.26 s** | 1 | **1,320.7** | **0.9254** | 0.5000 | **4,969.1** |
| **BitStrata v4.0 (`PiPNN R=48`, `ef=192, r64`)** | **118.26 s** | 8 | **6,892.6** | **0.9254** | 0.5000 | **4,996.3** |
| **BitStrata v4.0 (`PiPNN R=48`, `ef=256, r64`)** | **118.26 s** | 1 | **1,110.6** | **0.9474** | 0.6000 | **4,969.1** |
| **BitStrata v4.0 (`PiPNN R=48`, `ef=256, r64`)** | **118.26 s** | 8 | **3,150.6** | **0.9474** | 0.6000 | **4,996.3** |
| **BitStrata v4.0 (`Nested8 --drop-raw, ef=192`)** | **118.26 s** | 8 | **6,820.8** | **0.9092** | 0.5000 | **1,334.2** |
| **BitStrata v4.0 (`Nested8 --drop-raw, ef=256`)** | **118.26 s** | 8 | **3,746.8** | **0.9281** | 0.6000 | **1,334.2** |
| HNSWlib-M16 (`ef=192`) | 329.89 s | 1 / 8 | 727.1 / 3,010.5 | 0.8998 | 0.5000 | 7,611.7 |
| FAISS 1.16.1 HNSW32 (`ef=96`) | 458.38 s | 1 / 8 | 1,253.2 / 3,682.9 | 0.8834 | 0.4000 | 7,652.9 |
| FAISS 1.16.1 HNSW32 (`ef=128`) | 458.38 s | 1 / 8 | 974.8 / 2,998.7 | 0.9103 | 0.5000 | 7,652.9 |
| FAISS 1.16.1 HNSW32 (`ef=192`) | 458.38 s | 1 / 8 | 676.3 / 2,152.6 | 0.9423 | 0.6000 | 7,652.9 |

## 3. v1.1.0 (Engine v4.1) Streaming PiPNN Peak-RAM Verification (8T)

| Dataset | Builder | v4.0 Build (8T) | v4.1 Build (8T) | v4.0 Peak `VmHWM` | v4.1 Peak `VmHWM` | Verified QPS / R@10 |
|---|---|---:|---:|---:|---:|---|
| SIFT1M (`1M x 128-D`) | Streaming `PiPNN` (`R=32`) | 44.30 s | **27.22 s** | 8,685.9 MiB | **1,614.9 MiB** | **48,284.9 QPS** @ **0.9759** (`ef=128`) |
| GIST1M (`1M x 960-D`) | Streaming `PiPNN` (`R=48`) | 118.26 s | **85.35 s** | 10,406.7 MiB | **5,834.3 MiB** | **0.9254** R@10 (`ef=192`) |

Runtime-dispatched `libbitstrata.so` (`221 KiB`, built via `make shared-portable` without `-march=native`) auto-detected `avx512_vnni` on Ryzen 5 8600G and passed `tests/test_python_api.py` (`pure4 0.7984`, `nested8 0.9062`, `fp32 0.9531`, `1T==4T=PASS`, `save/load=PASS`).
