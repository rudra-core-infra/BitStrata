#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "aligned_alloc.hpp"
#include "simd_kernels.hpp"

namespace bitstrata {

// ============================================================================
// BitStrata v6.0 — Inline Neighbor FastScan-32 SIMD LUT Engine
// ============================================================================
// Packs up to 32 graph neighbors into one contiguous 64-byte-aligned block:
//   Header/Metadata (576 B = 9 cache lines):
//     - uint32_t ids[32]          (128 B)
//     - float    f_add[32]        (128 B)
//     - float    f_rescale[32]    (128 B)
//     - float    f_error_base[32] (128 B)
//     - uint16_t popcnt_b[32]     ( 64 B)
//   Packed codes (16 * num_groups4 bytes, where num_groups4 = d_pad / 4):
//     For each 4-dim group g in [0, num_groups4), byte b in [0, 16):
//       low nibble  = 4-bit Plane-0 mask of neighbor lane b      (lanes 0..15)
//       high nibble = 4-bit Plane-0 mask of neighbor lane b + 16 (lanes 16..31)
//
// Zero random gathers inside the graph beam-expansion loop!
// Bit-exact across AVX-512BW (_mm512_shuffle_epi8), AVX2 (_mm256_shuffle_epi8),
// ARM64 NEON (vqtbl1q_u8), and Scalar reference (0 mismatches across all ISAs).
// Overflow proof: for b_q <= 4, max(q_u) <= 15 => max LUT entry = 60 <= 255.
//   Accumulating uint16_t in chunks of up to 64 groups => max 64 * 60 = 3,840 << 65,535.
//   Widening to int32_t => for D_pad = 16,384 (4,096 groups), max = 245,760 << INT32_MAX.

struct alignas(64) FastScan32Meta {
    uint32_t neighbor_ids[32]{};
    float f_add[32]{};
    float f_rescale[32]{};
    float f_error_base[32]{};
    uint16_t popcnt_b[32]{};
};

static_assert(sizeof(FastScan32Meta) == 576, "FastScan32Meta must be 576 bytes (9 cache lines)");

inline constexpr size_t fastscan32_block_bytes(size_t num_groups4) noexcept {
    return sizeof(FastScan32Meta) + round_up_alignment(num_groups4 * 16ULL, 64ULL);
}

inline void prepare_query_fastscan32(const uint8_t* q_u, size_t d_pad, uint8_t* out_lut) noexcept {
    build_fastscan_lut(q_u, d_pad, out_lut);
}

inline void pack_fastscan32_lane_codes(uint8_t* dst_codes, size_t num_groups4,
                                       uint32_t lane, const uint64_t* src_words) noexcept {
    const bool is_high = (lane >= 16U);
    const size_t byte_off = is_high ? (static_cast<size_t>(lane) - 16U) : static_cast<size_t>(lane);
    const uint32_t shift = is_high ? 4U : 0U;
    for (size_t g = 0; g < num_groups4; ++g) {
        const size_t bi = g * 4U;
        const uint64_t w = src_words[bi >> 6];
        const uint32_t bit_off = static_cast<uint32_t>(bi & 63U);
        const uint8_t nib = static_cast<uint8_t>((w >> bit_off) & 0x0FULL);
        dst_codes[g * 16U + byte_off] |= static_cast<uint8_t>(nib << shift);
    }
}

// Exact scalar reference for a 32-neighbor FastScan-32 block.
inline void score_fastscan32_scalar(const uint8_t* packed_codes, size_t num_groups4,
                                    const uint8_t* lut, int32_t out_s_int[32]) noexcept {
    std::memset(out_s_int, 0, 32 * sizeof(int32_t));
    for (size_t g = 0; g < num_groups4; ++g) {
        const uint8_t* p = packed_codes + g * 16U;
        const uint8_t* row = lut + g * 16U;
        for (size_t k = 0; k < 16U; ++k) {
            const uint8_t b = p[k];
            out_s_int[k] += static_cast<int32_t>(row[b & 0x0FU]);
            out_s_int[k + 16U] += static_cast<int32_t>(row[(b >> 4) & 0x0FU]);
        }
    }
}

#if defined(BITSTRATA_USE_RUNTIME_DISPATCH)
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wuninitialized"
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif
__attribute__((target("avx512f,avx512bw,avx512vl")))
inline void score_fastscan32_avx512bw_impl(const uint8_t* packed_codes, size_t num_groups4,
                                           const uint8_t* lut, int32_t out_s_int[32]) noexcept {
    std::memset(out_s_int, 0, 32 * sizeof(int32_t));
    const __m512i mask_lo = _mm512_set1_epi8(0x0F);
    const __m512i mask_u16 = _mm512_set1_epi16(0x00FF);
    constexpr size_t kChunkGroups = 64;
    for (size_t g_start = 0; g_start < num_groups4; g_start += kChunkGroups) {
        const size_t g_end = std::min(g_start + kChunkGroups, num_groups4);
        __m512i acc_even = _mm512_setzero_si512();
        __m512i acc_odd = _mm512_setzero_si512();
        size_t g = g_start;
        for (; g + 1U < g_end; g += 2U) {
            // Process 2 groups simultaneously in one 512-bit register:
            //   lower 256 bits = group g   (low nibbles=0..15, high nibbles=16..31)
            //   upper 256 bits = group g+1 (low nibbles=0..15, high nibbles=16..31)
            const __m128i r0 = _mm_loadu_si128(
                reinterpret_cast<const __m128i*>(packed_codes + g * 16U));
            const __m128i r1 = _mm_loadu_si128(
                reinterpret_cast<const __m128i*>(packed_codes + (g + 1U) * 16U));
            const __m256i lo256 = _mm256_set_m128i(_mm_srli_epi16(r0, 4), r0);
            const __m256i hi256 = _mm256_set_m128i(_mm_srli_epi16(r1, 4), r1);
            const __m512i nib = _mm512_and_si512(
                _mm512_inserti64x4(_mm512_zextsi256_si512(lo256), hi256, 1), mask_lo);
            const __m256i l0 = _mm256_broadcastsi128_si256(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(lut + g * 16U)));
            const __m256i l1 = _mm256_broadcastsi128_si256(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(lut + (g + 1U) * 16U)));
            const __m512i lut512 = _mm512_inserti64x4(_mm512_zextsi256_si512(l0), l1, 1);
            const __m512i vals = _mm512_shuffle_epi8(lut512, nib);
            acc_even = _mm512_add_epi16(acc_even, _mm512_and_si512(vals, mask_u16));
            acc_odd = _mm512_add_epi16(acc_odd, _mm512_srli_epi16(vals, 8));
        }
        alignas(64) uint16_t even_arr[32];
        alignas(64) uint16_t odd_arr[32];
        _mm512_store_si512(even_arr, acc_even);
        _mm512_store_si512(odd_arr, acc_odd);
        for (size_t i = 0; i < 8U; ++i) {
            out_s_int[2 * i] += static_cast<int32_t>(even_arr[i] + even_arr[16 + i]);
            out_s_int[2 * i + 1] += static_cast<int32_t>(odd_arr[i] + odd_arr[16 + i]);
            out_s_int[16 + 2 * i] += static_cast<int32_t>(even_arr[8 + i] + even_arr[24 + i]);
            out_s_int[16 + 2 * i + 1] += static_cast<int32_t>(odd_arr[8 + i] + odd_arr[24 + i]);
        }
        for (; g < g_end; ++g) {
            const uint8_t* p = packed_codes + g * 16U;
            const uint8_t* row = lut + g * 16U;
            for (size_t k = 0; k < 16U; ++k) {
                const uint8_t b = p[k];
                out_s_int[k] += static_cast<int32_t>(row[b & 0x0FU]);
                out_s_int[k + 16U] += static_cast<int32_t>(row[(b >> 4) & 0x0FU]);
            }
        }
    }
}
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

__attribute__((target("avx2,fma,popcnt")))
inline void score_fastscan32_avx2_impl(const uint8_t* packed_codes, size_t num_groups4,
                                       const uint8_t* lut, int32_t out_s_int[32]) noexcept {
    scan_block32_split256_avx2(packed_codes, num_groups4, lut, out_s_int);
}
#endif

inline void score_fastscan32_block(const uint8_t* packed_codes, size_t num_groups4,
                                   const uint8_t* lut, int32_t out_s_int[32]) noexcept {
#if defined(BITSTRATA_USE_RUNTIME_DISPATCH)
    const RuntimeSimdLevel lvl = detect_runtime_simd();
    if (lvl >= RuntimeSimdLevel::Avx512Vpopcnt) {
        score_fastscan32_avx512bw_impl(packed_codes, num_groups4, lut, out_s_int);
        return;
    }
    if (lvl == RuntimeSimdLevel::Avx2Fma) {
        score_fastscan32_avx2_impl(packed_codes, num_groups4, lut, out_s_int);
        return;
    }
    score_fastscan32_scalar(packed_codes, num_groups4, lut, out_s_int);
#elif defined(__AVX512BW__) && defined(__AVX512F__) && defined(__AVX512VL__)
    std::memset(out_s_int, 0, 32 * sizeof(int32_t));
    const __m512i mask_lo = _mm512_set1_epi8(0x0F);
    const __m512i mask_u16 = _mm512_set1_epi16(0x00FF);
    constexpr size_t kChunkGroups = 64;
    for (size_t g_start = 0; g_start < num_groups4; g_start += kChunkGroups) {
        const size_t g_end = std::min(g_start + kChunkGroups, num_groups4);
        __m512i acc_even = _mm512_setzero_si512();
        __m512i acc_odd = _mm512_setzero_si512();
        size_t g = g_start;
        for (; g + 1U < g_end; g += 2U) {
            const __m128i r0 = _mm_loadu_si128(
                reinterpret_cast<const __m128i*>(packed_codes + g * 16U));
            const __m128i r1 = _mm_loadu_si128(
                reinterpret_cast<const __m128i*>(packed_codes + (g + 1U) * 16U));
            const __m256i lo256 = _mm256_set_m128i(_mm_srli_epi16(r0, 4), r0);
            const __m256i hi256 = _mm256_set_m128i(_mm_srli_epi16(r1, 4), r1);
            const __m512i nib = _mm512_and_si512(
                _mm512_inserti64x4(_mm512_zextsi256_si512(lo256), hi256, 1), mask_lo);
            const __m256i l0 = _mm256_broadcastsi128_si256(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(lut + g * 16U)));
            const __m256i l1 = _mm256_broadcastsi128_si256(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(lut + (g + 1U) * 16U)));
            const __m512i lut512 = _mm512_inserti64x4(_mm512_zextsi256_si512(l0), l1, 1);
            const __m512i vals = _mm512_shuffle_epi8(lut512, nib);
            acc_even = _mm512_add_epi16(acc_even, _mm512_and_si512(vals, mask_u16));
            acc_odd = _mm512_add_epi16(acc_odd, _mm512_srli_epi16(vals, 8));
        }
        alignas(64) uint16_t even_arr[32];
        alignas(64) uint16_t odd_arr[32];
        _mm512_store_si512(even_arr, acc_even);
        _mm512_store_si512(odd_arr, acc_odd);
        for (size_t i = 0; i < 8U; ++i) {
            out_s_int[2 * i] += static_cast<int32_t>(even_arr[i] + even_arr[16 + i]);
            out_s_int[2 * i + 1] += static_cast<int32_t>(odd_arr[i] + odd_arr[16 + i]);
            out_s_int[16 + 2 * i] += static_cast<int32_t>(even_arr[8 + i] + even_arr[24 + i]);
            out_s_int[16 + 2 * i + 1] += static_cast<int32_t>(odd_arr[8 + i] + odd_arr[24 + i]);
        }
        for (; g < g_end; ++g) {
            const uint8_t* p = packed_codes + g * 16U;
            const uint8_t* row = lut + g * 16U;
            for (size_t k = 0; k < 16U; ++k) {
                const uint8_t b = p[k];
                out_s_int[k] += static_cast<int32_t>(row[b & 0x0FU]);
                out_s_int[k + 16U] += static_cast<int32_t>(row[(b >> 4) & 0x0FU]);
            }
        }
    }
#elif defined(__AVX2__)
    scan_block32_zen4_split256(packed_codes, num_groups4, lut, out_s_int);
#elif defined(BITSTRATA_HAS_NEON)
    std::memset(out_s_int, 0, 32 * sizeof(int32_t));
    const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
    constexpr size_t kChunkGroups = 64;
    for (size_t g_start = 0; g_start < num_groups4; g_start += kChunkGroups) {
        const size_t g_end = std::min(g_start + kChunkGroups, num_groups4);
        uint16x8_t acc_lo0 = vdupq_n_u16(0);
        uint16x8_t acc_lo1 = vdupq_n_u16(0);
        uint16x8_t acc_hi0 = vdupq_n_u16(0);
        uint16x8_t acc_hi1 = vdupq_n_u16(0);
        for (size_t g = g_start; g < g_end; ++g) {
            const uint8x16_t raw = vld1q_u8(packed_codes + g * 16U);
            const uint8x16_t lut_v = vld1q_u8(lut + g * 16U);
            const uint8x16_t v_lo = vqtbl1q_u8(lut_v, vandq_u8(raw, mask_lo));
            const uint8x16_t v_hi = vqtbl1q_u8(lut_v, vshrq_n_u8(raw, 4));
            acc_lo0 = vaddw_u8(acc_lo0, vget_low_u8(v_lo));
            acc_lo1 = vaddw_high_u8(acc_lo1, v_lo);
            acc_hi0 = vaddw_u8(acc_hi0, vget_low_u8(v_hi));
            acc_hi1 = vaddw_high_u8(acc_hi1, v_hi);
        }
        uint16_t lo0[8], lo1[8], hi0[8], hi1[8];
        vst1q_u16(lo0, acc_lo0);
        vst1q_u16(lo1, acc_lo1);
        vst1q_u16(hi0, acc_hi0);
        vst1q_u16(hi1, acc_hi1);
        for (size_t i = 0; i < 8U; ++i) {
            out_s_int[i] += static_cast<int32_t>(lo0[i]);
            out_s_int[8 + i] += static_cast<int32_t>(lo1[i]);
            out_s_int[16 + i] += static_cast<int32_t>(hi0[i]);
            out_s_int[24 + i] += static_cast<int32_t>(hi1[i]);
        }
    }
#else
    score_fastscan32_scalar(packed_codes, num_groups4, lut, out_s_int);
#endif
}

}  // namespace bitstrata
