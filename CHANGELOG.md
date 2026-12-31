# Changelog

All notable changes to **BitStrata** (`rudra-core-infra/BitStrata`) are documented here.

## [5.0 / Public v2.0.0] — "2027 Monster Upgrade"

### Added
- **Native Multi-Metric Support (`Metric::{L2, Cosine, IP}`)**:
  - `Cosine`: L2-normalizes DB and query vectors (`norm < 1e-12f` → zero vector, never NaN) and returns `1.0f - dot(u, v)` clamped to `[0.0f, 2.0f]`.
  - `IP` (MIPS): norm-preserving 1D augmentation (`M = max_i ||v_i||_2 * 1.05f` with 5% headroom for dynamic inserts), appending `sqrt(max(0, M^2 - ||v_i||^2))` for DB and `0.0f` for query, returning `-dot(q, v)`.
  - Exposed via CLI `--metric l2|cosine|ip`, C-ABI `bs_create_ex(...)`, and Python `Index(..., metric="l2"|"cosine"|"ip")`.
- **Cache-Aware Vertex Reordering**:
  - Permutes internal IDs by `PiPNN` leaf cluster order (or deterministic BFS from medoid for `Vamana`), rebuilding/permuting RaBitQ, Nested8, TurboSlice, hubs, and CSR while storing `ext_ids_` & `ext_to_int_`. External ID translation executes strictly at final Top-K write.
- **Filtered ANNS (`search_filtered`)**:
  - Exact `popcountll` selectivity routing: empty (`0%`) returns exact `(UINT32_MAX, +inf)` sentinels; ultra-low selectivity (`s < 0.015` or `allowed_count <= max(512, 4 * ef)`) executes direct `ctzll` scan; mid/high selectivity uses predicate-aware entry point seeding and bounded 2-hop predicate tunneling.
  - Exposed via C-ABI `bs_search_filtered(...)` and Python `Index.search(..., filter_mask=...)` (1D `bool` or packed `uint64` array).
- **Dynamic Online Updates (`add`, `remove`, `compact`)**:
  - Supports online inserts (`add`), OOB-checked tombstone deletes (`remove`) with MERIT-style local neighborhood repair overlay, and `compact()` restoring the clean contiguous static fast path (`!has_dynamic() && !has_deletes()`).
  - Exposed via C-ABI `bs_add`, `bs_remove`, `bs_compact`, `bs_live_count` and Python `add()`, `remove()`, `compact()`, `live_count`.
- **Zero-Copy `mmap` & `BSTRv500` Persistence**:
  - 64-byte-aligned sectioned `BSTRv500` binary format (`FileHeaderV500` 128 B, `SectionDescV500` 32 B, `CodecMetaV500` 64 B) with FNV-1a `payload_fnv32` integrity verification.
  - POSIX `mmap(PROT_READ, MAP_PRIVATE)` + `madvise(MADV_WILLNEED)` / `MADV_RANDOM` (raw FP32) + RAII `munmap` + aligned heap fallback on non-Unix.
  - Seamless backward-compatible loading of `BSTRv310` and `BSTRv400` indexes.
  - Exposed via C-ABI `bs_load_mmap(...)` and Python `Index.load(path, xb=None, mmap=False)`.
- **Zero Unfiltered L2 Hot-Loop Regression**:
  - Compile-time template specialization `search_impl<bool HasFilter, bool HasDeletes>` keeps the `<false, false>` static L2 traversal loop branch-free and allocation-free.
- **Verification & CI**:
  - Added C++ verification suites `[TEST 25]..[TEST 32]` (32/32 total).
  - Fixed GCC `-Waggressive-loop-optimizations` in `dot_f32_avx512f`/`dot_f32_avx2` under `-DBITSTRATA_RUNTIME_DISPATCH`.
  - Updated `.github/workflows/ci.yml` to Node 24-compatible actions and 32/32 matrix including TSan; added `.github/workflows/manylinux-wheel.yml`.

## [4.2 / Public v1.1.1] — Red-Team Forensic Hardening
- Resolved RT-01..RT-10 (P0–P3) across persistence, overflow guards, strong exception safety, degenerate inputs, Python strict `float32`, and C-ABI hygiene. Expanded suite to 24/24 with ASan+UBSan and TSan.
