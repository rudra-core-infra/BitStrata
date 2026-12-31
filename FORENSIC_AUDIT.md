# Forensic Audit & v5.0 Verification Report

## 1. v5.0 (Public Release v2.0.0) Verification & Hardening

Hard constraint satisfied: **ZERO unfiltered L2 hot-loop regression** via compile-time `search_impl<bool HasFilter, bool HasDeletes>` template specialization. All validation, metric transformation, boundary checks, and checksum verification execute outside the inner SIMD distance kernels and static `<false, false>` beam-search loops.

### Cross-ISA & Sanitizer Verification Matrix (v5.0 / v2.0.0)

| Target | Flags | Result |
|---|---|---|
| Native | `-O3 -march=native -Werror` | `32/32 PASS` (0 warnings) |
| Portable AVX2 | `-O3 -mavx2 -mfma -mpopcnt -Werror` | `32/32 PASS` (0 warnings) |
| Scalar | `-O3 -DBITSTRATA_FORCE_SCALAR -Werror` | `32/32 PASS` (0 warnings) |
| Runtime Dispatch | `-O3 -DBITSTRATA_RUNTIME_DISPATCH -Werror` | `32/32 PASS` (`simd=avx2_fma`, 0 warnings) |
| Shared Library | `make shared-portable` (`-fPIC -shared`) | `PASS` (16/16 `bs_*` symbols, 389 KB, `ctypes` smoke PASS) |
| AVX-512F/BW/VL/VPOPCNTDQ/VNNI | `-Werror -fsyntax-only` | `PASS` (0 warnings across all 3 TUs; syntax-only on AVX2 host) |
| ASan + UBSan | `-fsanitize=address,undefined -Werror` | `32/32 PASS` (0 errors, 0 leaks) |
| ThreadSanitizer (TSan) | `-O2 -march=native -fsanitize=thread -Werror` | `32/32 PASS` (0 data races, 0 warnings) |

### Additional v5.0 Fixes Discovered During Red-Team Verification
- **V5-01 (P1)**: `FileHeaderV500` packed `version` (`uint16_t`), `metric` (`uint8_t`), and `builder` (`uint8_t`) to satisfy strict `sizeof(FileHeaderV500) == 128`.
- **V5-02 (P1)**: Added `payload_fnv32` integrity verification in `BSTRv500` `save_index()` / `load_index_v500()` so single-bit payload corruptions are rejected even on `mmap=true` loads.
- **V5-03 (P2)**: Replaced loop-carried index `i` with masked `vec_end` in `dot_f32_avx512f` and `dot_f32_avx2` to eliminate GCC `-Werror=aggressive-loop-optimizations` under `-DBITSTRATA_RUNTIME_DISPATCH`.

## 2. Retained v4.1 → v4.2 (Public Release v1.1.1) RT-01..RT-10 Audit Table

| ID | Severity | Layer | Finding & Resolution | Status |
|---|---|---|---|---|
| RT-01 | **P0** | Persistence | `AlignedBuffer::read_binary()` validates remaining bytes, overflow checks, and `round_up_alignment(0)` guard. | Fixed (`[TEST 22]`) |
| RT-02 | **P0** | Persistence | `CompressedCSR::read_binary()` validates offsets, `deg <= 64`, LEB128 shift/terminator, delta overflow, and `id < N`. | Fixed (`[TEST 22]`) |
| RT-03 | **P0** | Persistence | `HubGraphIndex::load_index()` validates into temporary object before transactional `std::move`. | Fixed (`[TEST 22]`) |
| RT-04 | **P0** | Persistence | `dataset_io.hpp` guards negative `tellg()` and record/element overflow in `load_fvecs`/`load_ivecs`. | Fixed (`[TEST 22]`) |
| RT-05 | **P1** | Math / Graph | `run_vamana_pass()` guards `L_build == 0`. | Fixed (`[TEST 21]`) |
| RT-06 | **P1** | Boundary | Rejects `NaN`/`Inf`, multiplication overflow, half-null `(optional_xb, optional_n)`, and mismatched `optional_n`. | Fixed (`[TEST 20]`, `[TEST 24]`) |
| RT-07 | **P1** | Python Surface | Strict `float32` dtype enforcement and safe pre-initialized `__del__` cleanup. | Fixed (`test_python_api.py`) |
| RT-08 | **P2** | Persistence | `build()` resets `loaded_format_version_`. | Fixed (`[TEST 24]`) |
| RT-09 | **P2** | Quantization | Extreme-magnitude `!std::isfinite` norm guards and `popcnt_b_` clamping in `rabitq_codec.hpp`. | Fixed (`[TEST 20]`, `[TEST 22]`) |
| RT-10 | **P3** | C-ABI Hygiene | `catch (...)` parity in `bs_drop_raw()` and all v5.0 `bs_*` entry points. | Fixed (`[TEST 24]`, `[TEST 31]`) |
