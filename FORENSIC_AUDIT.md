# Forensic Audit & v4.2 Red-Team Hardening Report

## 1. v4.1 → v4.2 (Public Release v1.1.1) Surface-to-DNA Red-Team Audit

Hard constraint satisfied: **ZERO hot-loop regression** — zero branches, exceptions, or heap allocations were added inside inner SIMD distance kernels or hot beam-search neighbor loops. All validation, sanitization, and bounds verification live at the C-ABI / Python / CLI / `build()` / `load_index()` boundaries.

| ID | Severity | Layer | Finding & Failure Mode | Fix Location & Resolution | Status |
|---|---|---|---|---|---|
| RT-01 | **P0** | Persistence | `AlignedBuffer::read_binary()` trusted serialized counts without checking remaining file bytes or `count * sizeof(T)` overflow, enabling OOM/truncation UB on hostile `.bstr` files. | `include/bitstrata/aligned_alloc.hpp`: Added `remaining_bytes` parameter, `count` multiplication overflow checks, `round_up_alignment(0)` guard, and reset on short read. | Fixed (`[TEST 22]`) |
| RT-02 | **P0** | Persistence | `CompressedCSR::read_binary()` did not validate header size, `offsets_`/`degrees_` sizes, monotonic arena offsets, `deg <= 64`, LEB128 terminator/shift (`<= 28`), delta `uint32_t` overflow, or `id < N`. | `include/bitstrata/compressed_csr.hpp`: Added strict boundary decoding checks with zero overhead inside `decode_neighbors()`. | Fixed (`[TEST 22]`) |
| RT-03 | **P0** | Persistence | `HubGraphIndex::load_index()` lacked header/medoid/hub/codec/fastscan size checks and mutated `*this` in place (partial corruption on failed load). | `include/bitstrata/hub_graph.hpp`: Parses into temporary `HubGraphIndex tmp` with full validation (`dim`, `d_pad`, `num_vectors`, `num_hubs <= N`, `ep_ < N`, `valid_deg <= 32`, `neighbor_ids < N`, buffer sizes) before move-assigning `*this = std::move(tmp)` (strong exception safety). | Fixed (`[TEST 22]`) |
| RT-04 | **P0** | Persistence | `dataset_io.hpp` (`load_fvecs`/`load_ivecs`) cast negative `tellg()` to `SIZE_MAX` and lacked `dim`/`k` record-byte and element-count overflow checks. | `include/bitstrata/dataset_io.hpp`: Rejects `end_pos <= 0` and guards `record_bytes`, `count * dim`, and `count * k` against overflow. | Fixed (`[TEST 22]`) |
| RT-05 | **P1** | Math / Graph | `run_vamana_pass()` crashed/UB on empty `gbeam.back()` when `L_build == 0`. | `include/bitstrata/hub_graph.hpp`: Falls back `if (L_build == 0U) L_build = min(N, max(1, effective_R_))` with zero change for `L_build > 0`. | Fixed (`[TEST 21]`) |
| RT-06 | **P1** | Boundary | `build()`, `bs_fit()`, and `bs_load()` did not reject `NaN`/`Inf` inputs or guard `n * dim` / `nq * k` multiplication overflow; `bs_load()` accepted half-null `(optional_xb, optional_n)` pairs and partially mutated state when `optional_n != N`. | `include/bitstrata/hub_graph.hpp`, `src/bitstrata_c_api.cpp`: Added `check_all_finite()`, integer overflow guards, strict `(optional_xb, optional_n)` pairing, `optional_n == num_vectors`, and transactional swap into `tmp_graph`/`tmp_raw`. | Fixed (`[TEST 20]`, `[TEST 24]`) |
| RT-07 | **P1** | Python Surface | `bitstrata.Index` silently coerced non-`float32` arrays (`float64`/`int32`) and initialized `self._handle` only after `bs_create` returned (risking unsafe `__del__`). | `python/bitstrata/__init__.py`: Pre-initializes `self._lib = None` and `self._handle = None`; enforces strict `isinstance(arr, np.ndarray)` + `arr.dtype == np.float32` (raising `TypeError` otherwise) while accepting non-contiguous `float32` slices via `np.ascontiguousarray`. | Fixed (`test_python_api.py`) |
| RT-08 | **P2** | Persistence | `HubGraphIndex::build()` did not reset `loaded_format_version_` after loading a legacy `BSTRv310` index and rebuilding. | `include/bitstrata/hub_graph.hpp`: Resets `loaded_format_version_ = kFormatVersionV400` in `build()`. | Fixed (`[TEST 24]`) |
| RT-09 | **P2** | Quantization | `rabitq_codec.hpp` did not guard `!std::isfinite(norm_o * norm_o)` under extreme magnitudes (`1e12` / `1e-12`) or clamp `popcnt_b_` to `uint16_t`. | `include/bitstrata/rabitq_codec.hpp`: Guards non-finite/subnormal norms and clamps `popcnt_b_`; adds `read_binary()`/`read_binary_v4()` bounds checks. | Fixed (`[TEST 20]`, `[TEST 22]`) |
| RT-10 | **P3** | C-ABI Hygiene | `bs_drop_raw()` lacked `catch (...)` parity with sibling `bs_*` entry points. | `src/bitstrata_c_api.cpp`: Added `catch (...)` returning error code and updating `g_last_error`. | Fixed (`[TEST 24]`) |

### Verified Edge Case: Tiny Directed Vamana Graph Connectivity (`d=3, n=5`)
During `[TEST 21]` execution, directed `Vamana` RobustPrune (`alpha=1.2`) on a 5-point 3D cloud left 1 vertex with in-degree 0 from the medoid `ep_` across `L_build = {0, 5, 16}` (expected directed RNG-pruned graph behavior). Search cleanly returns a contiguous prefix of unique valid IDs `< N` with finite distances followed by exact `(UINT32_MAX, +inf)` sentinels, with zero UB or corruption. `PiPNN` and `n == 1` return all `min(N, k)` valid nodes.

## 2. Retained v3.2 → v4.1 Core Resolutions

- **Bounded-Memory Streaming `PiPNN` Edge Merge (v4.1)**: Processes leaves in deterministic 256-leaf batches into a fixed-capacity per-vertex sorted/deduplicated reservoir (`cap = max(96, 2 * R)`), freeing intermediate buffers before reverse-edge symmetrization while preserving bit-exact `1T == 4T == 8T` determinism.
- **Runtime x86_64 SIMD Dispatch (v4.1)**: `make shared-portable` compiles `libbitstrata.so` without file-scope `-march=native`, dispatching across `avx512_vnni`, `avx512_vpopcnt`, `avx2_fma`, and `scalar` via `__builtin_cpu_supports(...)` with zero `SIGILL`.
- **High-D `int16_t` Saturation (`D_pad >= 512`, v4.0)**: Every 64-dim `maddubs_epi16` chunk widens immediately into `int32_t` (native `_mm512_dpbusd_epi32` on AVX-512 VNNI); zero mismatches across `D_pad = {512, 1024, 1536}` vs exact `int64` (`[TEST 15]`).
- **`TurboSlice`, `Nested 4+4`, & Elastic Parity (v4.0)**: Prefix-256D JL lower-bound gate (`z=2.2`), zero-unpack 4+4 residual reranking, and dual `BSTRv400`/`BSTRv310` persistence (`[TEST 16]`, `[TEST 17]`, `[TEST 18]`).

## 3. Cross-ISA & Sanitizer Verification Matrix (v4.2 / v1.1.1)

| Target | Flags | Result |
|---|---|---|
| Native | `-O3 -march=native -Werror` | `24/24 PASS` (0 warnings) |
| Portable AVX2 | `-O3 -mavx2 -mfma -mpopcnt -Werror` | `24/24 PASS` (0 warnings) |
| Scalar | `-O3 -DBITSTRATA_FORCE_SCALAR -Werror` | `24/24 PASS` (0 warnings) |
| Runtime Dispatch | `-O3 -DBITSTRATA_RUNTIME_DISPATCH -Werror` | `24/24 PASS` (`simd=avx2_fma`) |
| Shared Library | `make shared-portable` (`-fPIC -shared`) | `PASS` (9 `bs_*` symbols, 233 KB, `ctypes` smoke PASS) |
| AVX-512F/BW/VL/VPOPCNTDQ/VNNI | `-Werror -fsyntax-only` | `PASS` (0 warnings across all 3 TUs; syntax-only on AVX2 host) |
| ASan + UBSan | `-fsanitize=address,undefined -Werror` | `24/24 PASS` (0 errors, 0 leaks) |
| ThreadSanitizer (TSan) | `-fsanitize=thread -O1 -g -Werror` | `24/24 PASS` (0 data races, 0 warnings) |
