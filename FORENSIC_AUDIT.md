# Forensic Audit & v4.0 Silicon Resolutions

## 1. v3.2 → v4.0 Core Bug Fixes (Part A)

1. **Silent High-D `int16_t` Saturation (`D_pad >= 512`)**:
   In v3.2, accumulating `_mm256_maddubs_epi16` / `_mm512_maddubs_epi16` directly in `int16_t` could silently saturate past `32,767` on `GIST1M` (`D_pad = 1024`, 32 iterations). **Fix**: Every 64-dim chunk now widens immediately into `int32_t` via `madd_epi16(prod, ones16)` + `add_epi32` (and uses native `_mm512_dpbusd_epi32` on AVX-512 VNNI). Verified with zero mismatches across `D_pad = {512, 1024, 1536}` against exact `int64` (`[TEST 15]`).
2. **8T Contention & Cold Post-Build Timing**:
   **Fix**: `alignas(64)` padded `GraphQueryStats` (`static_assert(sizeof == 64)`) and `GraphQueryWorkspace` eliminate false sharing across worker threads; `search_batch()` uses dynamic atomic chunk stealing (`chunk_size = 8` for `Q <= 2000`, `32` for `Q > 2000`) preceded by a 32-query unmeasured warmup pass.
3. **High-D Elastic `ef_search` Premature Early-Stop**:
   High-D flat distance shells caused v3.2 elastic stopping to exit before traversing inter-cluster bridges. **Fix**: Removed the `1.35x` cutoff, enforced `beam_len >= ef_cap` and `ws.beam[pick].dist > ws.beam[k - 1].dist`, switched tracking to the full beam (`watch_k = ef_cap`), and scaled `eff_ef_min` / `eff_patience` for `D_pad >= 512` (`0.75 * ef_max`, `max(patience, ef_max / 2)`). Low-D (`D=128`) still terminates at `62.7` hops (`< 0.80 * 128`) with exact Recall@10 parity; high-D (`D=960`) matches `--fixed-ef` exactly at both `ef=128` and `ef=192` (`[TEST 12]`, `[TEST 16]`).
4. **Unaligned AVX-512 Loads & High-D `HubColC` Duplication**:
   Replaced `_mm512_load_si512` with `_mm512_loadu_si512` wherever lane strides (`num_words * 8`) are only 16B-aligned. On `D_pad >= 512`, `hub_words_` and `hub_fastscan_` are omitted and `hub_meta_` only inlines `deg <= 32` hubs so `R=48` CSR edges are never truncated.

## 2. v4.0 Upgrades & Format Compatibility

- **`TurboSlice` (`--prefilter auto|turboslice|plane0|none`, `--slice-z 2.2`)**: Prefix-256D (128 B) JL lower-bound gate for `D_pad >= 512`; `auto` disables prefiltering for `D_pad <= 256` to preserve SIFT1M direct-cold latency.
- **`Nested 4+4` (`--rerank-mode auto|fp32|nested8|none`)**: Zero-unpack `(dot(c4, q_i8) << 4) + dot(r4, q_i8)` residual reranking (`u8 = (c4 << 4) | r4`) invoked strictly in Phase C, enabling `--drop-raw` recall recovery (`+8.26%` on `D=128`, `+5.84%` on `D=960` vs pure 4-bit).
- **`PiPNN` (`--builder pipnn|vamana`, `--degree 0`, `--polish-l 0`)**: Deterministic partition-local builder (`1T == 4T` bit-exact, `2.3x` faster than Vamana on `D=128` and `1.86x` faster on `D=960` at identical recall).
- **`BSTRv400` / `BSTRv310`**: Native `BSTRv400` persistence with seamless backward-compatible loading of legacy `BSTRv310` indexes (`has_nested8 = false`).
- **Cross-ISA Matrix**: Native (`-march=native`), Portable AVX2+FMA+POPCNT, Scalar (`-DBITSTRATA_FORCE_SCALAR`), AVX-512F/BW/VL/VPOPCNTDQ/VNNI (`-Werror -fsyntax-only`), and ASan+UBSan (0 errors, 0 leaks) all pass with zero warnings under `-Wall -Wextra -Wpedantic -Wshadow -Werror`.
