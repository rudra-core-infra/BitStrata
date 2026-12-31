# BitStrata v5.0 (Public Release v2.0.0)

Zero-dependency C++20 Split-Bit Progressive Extended-RaBitQ & PiPNN vector search engine (`rudra-core-infra/BitStrata`) featuring dual-path x86_64 SIMD micro-kernels (AVX-512F/BW/VL/VPOPCNTDQ/VNNI, AVX2+FMA+POPCNT, and Scalar fallbacks), `TurboSlice` prefix-4-bit high-D prefiltering, `Nested 4+4` zero-FP32 residual reranking, bounded-memory streaming `PiPNN`, runtime-dispatched C-ABI shared library (`libbitstrata.so`), and Python `ctypes` + NumPy package (`bitstrata`).

**Backward Compatible:** Writes 64-byte-aligned `BSTRv500` indexes (with FNV-1a payload integrity checksum and optional POSIX zero-copy `mmap`) and seamlessly loads legacy `BSTRv400` and `BSTRv310` files with zero rebuild.

## What's New in v5.0 (v2.0.0)

1. **Native Metrics (`L2`, `Cosine`, `IP/MIPS`)**:
   - `Cosine`: L2-normalized with zero-vector (`< 1e-12f`) NaN safety, returning `1 - dot(u, v)` clamped `[0, 2]`.
   - `IP` (MIPS): norm-preserving 1D augmentation (`M = max ||v||_2 * 1.05f`), returning `-dot(q, v)`.
   - Available via CLI `--metric l2|cosine|ip`, C-ABI `bs_create_ex(...)`, and Python `Index(..., metric=...)`.
2. **Cache-Aware Vertex Reordering**:
   - Permutes internal IDs by `PiPNN` leaf cluster order (or BFS from medoid for `Vamana`) across RaBitQ, Nested8, TurboSlice, hubs, and CSR; translates external IDs strictly at final Top-K write.
3. **Filtered ANNS (`search_filtered`)**:
   - Exact `popcountll` selectivity routing: `0%` → sentinels, ultra-low selectivity (`< 1.5%` or `<= max(512, 4 * ef)`) → direct `ctzll` scan, mid/high → predicate-aware entry seeding + bounded 2-hop tunneling. Zero filter leaks across 50%..0% sweeps.
4. **Dynamic Online Updates (`add`, `remove`, `compact`)**:
   - Online vector appends, OOB-checked tombstone deletes with local neighborhood repair overlay, and `compact()` restoring the static `<false, false>` fast path.
5. **Zero-Copy `mmap` & `BSTRv500` Persistence**:
   - 64-byte-aligned sectioned format with `payload_fnv32` integrity verification, POSIX `mmap(PROT_READ, MAP_PRIVATE)` + `madvise(MADV_WILLNEED)` / `MADV_RANDOM`, RAII `munmap`, and clean non-Unix heap fallback.
6. **Zero Unfiltered L2 Hot-Loop Regression**:
   - Compile-time `search_impl<bool HasFilter, bool HasDeletes>` template specialization preserves pure branch-free static `<false, false>` L2 traversal.

See `FORENSIC_AUDIT.md` for RT-01..RT-10 audit notes and the full v5.0 cross-ISA/sanitizer matrix, and `CHANGELOG.md` for release history.

## Build & Run

```bash
# C++20 CLI, tests & benchmarks
make all && make test
make clean && make portable && make test
make clean && make scalar && make test
make asan
make tsan

# Shared library (portable runtime-dispatched or native)
make shared-portable
make shared

# Python API end-to-end & adversarial test suite (requires numpy)
python3 tests/test_python_api.py

# Benchmark shootout, graph ablation, and Pareto sweep
./build/bench_bitstrata --shootout --n 8192 --q 48
./build/bench_bitstrata --graph-ablation --n 4096 --d 128 --q 80 --threads 4
./build/bench_bitstrata --mode graph --pareto-sweep --n 4096 --d 128 --q 80 --threads 4
```

## Verification Suites (32 / 32)

- **1–14**: Core BitStrata v3.2 suites (FHT-Kac, Stage-1 kernels, 3-bit packing, FAISS 1.15.1 bug proof, flat determinism, pure 4-bit R@10, `t*` clipping, GINGER CSR, graph determinism, hub-selective memory, round-trip, elastic `ef_search`, nibble 4-bit SIMD, `L1VisitedSet` + `direct_cold`).
- **15–19**: `D=1024` `int16_t` saturation stress, `TurboSlice` `D=960` recall/elastic parity, `Nested 4+4` reranking, `PiPNN` determinism + legacy `BSTRv400`/`BSTRv310` compat, streaming bounded `PiPNN` + C-ABI round-trip.
- **20–24**: Degenerate data stress, weird dims × tiny graphs (`k > N`, `ef < k`), adversarial `.bstr` corruption fuzzing, `L1VisitedSet` >70k wraparound + `ef=2048`, hostile C-ABI lifecycle abuse.
- **25–32**: Native Cosine (+ zero-vec guard), native IP/MIPS (1D augmentation), cache-aware vertex reordering (`1T == 8T == rev`), filtered ANNS sweep (50%..0%, 0 leaks), dynamic churn (`+20%/-30%/+20%` + `compact()`), `BSTRv500` heap+`mmap` + integrity fuzz + `BSTRv400`/`BSTRv310` compat, C-ABI v5.0 hostile inputs & round-trip, static `<false, false>` L2 hot-loop sanity.
