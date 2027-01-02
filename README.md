# BitStrata v6.1 (Public Release v3.0.0)

Zero-dependency C++20 Split-Bit Progressive Extended-RaBitQ & PiPNN vector search engine (`rudra-core-infra/BitStrata`) featuring:
- **Zero-Bloat `fastscan=auto` + Inline Neighbor `FastScan-32`** SIMD LUT scanning (AVX-512BW, AVX2, ARM64 NEON `vqtbl1q_u8`, Scalar): automatically enables inline `FastScan-32` for `D >= 256` (**0 B** overhead on `D=128`), eliminates duplicate hub tables, and pairs with `TurboSlice` Stage-2 on `D >= 512`.
- **`MAD-ANNS` 2-Stage Software Prefetching**: Stage-1 beam loop prefetches the next unexpanded vertex's `FastScan-32` metadata & code lines; Stage-2 `FP32` and `Nested8` rerank loops use a 2-ahead (`i + 2`) prefetch pipeline.
- **`PDX` Vertical 4-Dim Progressive Early-Exit** scanner with overflow-proof `[1..127]` × `[-127..127]` arithmetic.
- **Native Multi-Vector `ColBERT` / `ColPali` `MaxSim`** late-interaction retrieval (FP32 & quantized `drop_raw()` modes).
- **Full ARM64 NEON Backend** (native `macos-15` CI) + release `-flto=auto` + `BSTRv600` zero-copy POSIX `mmap` + drop-in **`VIBE` adapter** (`benchmarks/vibe_bitstrata.py`).
- **Backward Compatible:** Writes 64-byte-aligned `BSTRv600` indexes with `payload_fnv32` integrity verification and seamlessly loads legacy `BSTRv500`, `BSTRv400`, and `BSTRv310` files with zero rebuild.

## Verified v6.1 Highlights (AVX2+FMA+POPCNT Host)

- **42 / 42 C++20 Verification Suites PASS (0 warnings)** across Native, Portable AVX2+FMA+POPCNT, Scalar, Runtime Dispatch (`avx2_fma`), AVX-512F/BW/VL/VPOPCNTDQ/VNNI (`-fsyntax-only`), ASan+UBSan+LSan (0 errors, 0 leaks), and TSan (0 data races).
- **19 / 19 C-ABI `bs_*` symbols** exported from both native LTO `libbitstrata.so` and portable runtime-dispatch `libbitstrata.so`; `ctypes` tri-state `bs_set_fastscan(-1/0/1)` + Guard 2 + `py_compile` PASS (`numpy` not installed in container).
- **Zero-Bloat `fastscan=auto`**: `D=128` = **0 B** (`on` = `559,108 B` on `N=512`); `D=384` = **1,345,540 B** (`off` = `0 B`); `D=960` = **4,788,228 B** (`N=1024`, `1T == 8T == reversed`).
- **High-D `D=960` `FastScan-32` + 2-Stage Prefetch** (`N=2048, Q=48, T=4, R=48`): **23,555.8 QPS** vs `21,059.5 QPS` at `ef=96 elastic r32` (**+11.9%**, `Stage2%=80.6%` vs `94.5%`, `R@10=1.0000`), **20,602.9 QPS** vs `18,375.4 QPS` at `ef=128 elastic r32` (**+12.1% QPS, -22.7% P99**).
- **`PDX` Vertical Pruning** (`D=256, N=2048`): **44.23% dims pruned** (`R@10=1.0000` w/ rerank-32, `zero_loss_vs_full=1.0000`).
- **`ColBERT` / `ColPali` `MaxSim`**: **FP32 `R@10=0.9938`**, **Quantized (`drop_raw`) `R@10=0.9437`**, descending order verified.

See `FORENSIC_AUDIT.md` for full audit notes (`V61-01..V61-03`, `V6-01..V6-06`, and retained `RT-01..RT-10`) and `CHANGELOG.md` for release history.

## Build & Run

```bash
# C++20 CLI, tests & benchmarks
make all && make test
make clean && make portable && make test
make clean && make scalar && make test
make asan
make tsan

# Shared library (portable runtime-dispatched or native LTO)
make shared-portable
make shared

# Python API end-to-end & adversarial test suite (requires numpy)
python3 tests/test_python_api.py

# Benchmarks (--fastscan auto|1|0)
./build/bench_bitstrata --shootout --n 8192 --q 48
./build/bench_bitstrata --graph-ablation --n 4096 --d 128 --q 80 --threads 4 --fastscan auto
./build/bench_bitstrata --mode graph --pareto-sweep --n 4096 --d 128 --q 80 --threads 4 --prefilter plane0 --fastscan auto
./build/bench_bitstrata --mode graph --pareto-sweep --n 2048 --d 960 --q 48 --threads 4 --fastscan auto
```

## Verification Suites (42 / 42)

- **1–32**: Core FHT-Kac, Stage-1 kernels, 3-bit packing, FAISS 1.15.1 bug proof, determinism, pure 4-bit R@10, `t*` clipping, GINGER CSR, hub-selective memory, elastic `ef_search`, nibble 4-bit SIMD, `L1VisitedSet`, `D=1024` saturation, `TurboSlice`, `Nested 4+4`, streaming `PiPNN`, degenerate/weird-dim/fuzzing, `Cosine`/`IP`, vertex reordering, filtered ANNS, dynamic add/remove/compact, `BSTRv500` `mmap`, static `<false, false>` L2 sanity.
- **33–40 (v6.0)**: `FastScan-32` bit-exactness & graph speedup, `PDX` vertical progressive pruning, `ColBERT`/`ColPali` `MaxSim`, `BSTRv600` persistence & `v500/v400/v310` compat, `bs_add` MIPS norm-spike UAF guard & `bs_drop_raw` guard, `mmap(PROT_READ)` dynamic lifecycle to empty sentinels, 24 odd-dim × metric combos.
- **41–42 (v6.1)**: Zero-bloat `fastscan=auto` (`D=128` == 0 B, `D=384` > 0 B, `On`/`Off` overrides, `BSTRv600` round-trip) and high-D `D=960` `FastScan-32` + `MAD-ANNS` 2-stage prefetch (`1T == 8T == reversed`, recall parity vs `Off`, `Nested8` determinism).
