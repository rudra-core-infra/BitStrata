#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "aligned_alloc.hpp"
#include "progressive_scanner.hpp"
#include "rabitq_codec.hpp"
#include "simd_kernels.hpp"

namespace bitstrata {

// ============================================================================
// BitStrata v6.0 — PDX Vertical 4-Dim Progressive Early-Exit Scanner
// ============================================================================
// Organizes FHT-Kac rotated vectors into 64-vector vertical tiles split into
// 4 x 16-vector SIMD sub-tiles with 4 rotated dimensions interleaved per lane.
//
// Quantization (ZERO int16 saturation across AVX-512VNNI / AVX-512BW / AVX2 / NEON):
//   - DB vector: x_rot[d] ≈ scale_v * (u_v[d] - 64),  u_v[d] in [1..127] (0x7F max)
//   - Query:     q_rot[d] ≈ q_scale * q_i8[d],        q_i8[d] in [-127..127]
//   - Max single-pair product magnitude in maddubs_epi16: 2 * 127 * 127 = 32,258 < 32,767!
//   - Fits signed int8_t directly for ARM64 NEON vdotq_s32 without widening!
//
// Progressive pruning:
//   Every 64 rotated dims (16 groups of 4 dims), checks running partial distance
//   against current k-th threshold with a conservative FHT isotropic tail lower bound:
//     d2_lb = ||x_v||^2 + ||q||^2 - 2 * (ip_hat + z * sigma_rem)
//   and immediately drops dead candidates so they skip all remaining dim blocks.

struct PdxScanStats {
    uint64_t candidates_checked = 0;
    uint64_t candidates_pruned = 0;
    uint64_t dims_evaluated = 0;
    uint64_t dims_total = 0;

    double dim_prune_ratio() const noexcept {
        if (dims_total == 0) return 0.0;
        return 1.0 - static_cast<double>(dims_evaluated) / static_cast<double>(dims_total);
    }
};

#if defined(BITSTRATA_USE_RUNTIME_DISPATCH)
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wuninitialized"
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni")))
inline void pdx_accum_subtile16_avx512_vnni(const uint8_t* tile_ptr, size_t g_start, size_t g_end,
                                            const int8_t* q_i8, int32_t acc16[16]) noexcept {
    __m512i v_acc = _mm512_loadu_si512(acc16);
    for (size_t g = g_start; g < g_end; ++g) {
        int32_t q4 = 0;
        std::memcpy(&q4, q_i8 + g * 4U, sizeof(int32_t));
        const __m512i v_q = _mm512_set1_epi32(q4);
        const __m512i v_c = _mm512_loadu_si512(tile_ptr + g * 64U);
        v_acc = _mm512_dpbusd_epi32(v_acc, v_c, v_q);
    }
    _mm512_storeu_si512(acc16, v_acc);
}

__attribute__((target("avx512f,avx512bw,avx512vl")))
inline void pdx_accum_subtile16_avx512_bw(const uint8_t* tile_ptr, size_t g_start, size_t g_end,
                                          const int8_t* q_i8, int32_t acc16[16]) noexcept {
    const __m512i ones16 = _mm512_set1_epi16(1);
    __m512i v_acc = _mm512_loadu_si512(acc16);
    for (size_t g = g_start; g < g_end; ++g) {
        int32_t q4 = 0;
        std::memcpy(&q4, q_i8 + g * 4U, sizeof(int32_t));
        const __m512i v_q = _mm512_set1_epi32(q4);
        const __m512i v_c = _mm512_loadu_si512(tile_ptr + g * 64U);
        const __m512i p16 = _mm512_maddubs_epi16(v_c, v_q);
        v_acc = _mm512_add_epi32(v_acc, _mm512_madd_epi16(p16, ones16));
    }
    _mm512_storeu_si512(acc16, v_acc);
}
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

__attribute__((target("avx2,fma")))
inline void pdx_accum_subtile16_avx2(const uint8_t* tile_ptr, size_t g_start, size_t g_end,
                                     const int8_t* q_i8, int32_t acc16[16]) noexcept {
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256i acc_lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc16));
    __m256i acc_hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc16 + 8));
    for (size_t g = g_start; g < g_end; ++g) {
        int32_t q4 = 0;
        std::memcpy(&q4, q_i8 + g * 4U, sizeof(int32_t));
        const __m256i v_q = _mm256_set1_epi32(q4);
        const __m256i v_c0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tile_ptr + g * 64U));
        const __m256i v_c1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tile_ptr + g * 64U + 32U));
        acc_lo = _mm256_add_epi32(acc_lo, _mm256_madd_epi16(_mm256_maddubs_epi16(v_c0, v_q), ones16));
        acc_hi = _mm256_add_epi32(acc_hi, _mm256_madd_epi16(_mm256_maddubs_epi16(v_c1, v_q), ones16));
    }
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc16), acc_lo);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc16 + 8), acc_hi);
}
#endif

inline void pdx_accum_subtile16_scalar(const uint8_t* tile_ptr, size_t g_start, size_t g_end,
                                       const int8_t* q_i8, int32_t acc16[16]) noexcept {
    for (size_t g = g_start; g < g_end; ++g) {
        const uint8_t* c = tile_ptr + g * 64U;
        const int32_t q0 = static_cast<int32_t>(q_i8[g * 4U + 0U]);
        const int32_t q1 = static_cast<int32_t>(q_i8[g * 4U + 1U]);
        const int32_t q2 = static_cast<int32_t>(q_i8[g * 4U + 2U]);
        const int32_t q3 = static_cast<int32_t>(q_i8[g * 4U + 3U]);
        for (size_t lane = 0; lane < 16U; ++lane) {
            const uint8_t* p = c + lane * 4U;
            acc16[lane] += static_cast<int32_t>(p[0]) * q0 +
                           static_cast<int32_t>(p[1]) * q1 +
                           static_cast<int32_t>(p[2]) * q2 +
                           static_cast<int32_t>(p[3]) * q3;
        }
    }
}

// Bit-exact across AVX-512VNNI, AVX-512BW, AVX2, ARM64 NEON DotProd/NEON, and Scalar.
inline void pdx_accum_subtile16(const uint8_t* tile_ptr, size_t g_start, size_t g_end,
                                const int8_t* q_i8, int32_t acc16[16]) noexcept {
#if defined(BITSTRATA_USE_RUNTIME_DISPATCH)
    const RuntimeSimdLevel lvl = detect_runtime_simd();
    if (lvl == RuntimeSimdLevel::Avx512Vnni) {
        pdx_accum_subtile16_avx512_vnni(tile_ptr, g_start, g_end, q_i8, acc16);
        return;
    }
    if (lvl == RuntimeSimdLevel::Avx512Vpopcnt) {
        pdx_accum_subtile16_avx512_bw(tile_ptr, g_start, g_end, q_i8, acc16);
        return;
    }
    if (lvl == RuntimeSimdLevel::Avx2Fma) {
        pdx_accum_subtile16_avx2(tile_ptr, g_start, g_end, q_i8, acc16);
        return;
    }
    pdx_accum_subtile16_scalar(tile_ptr, g_start, g_end, q_i8, acc16);
#elif defined(__AVX512VNNI__) && defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
    __m512i v_acc = _mm512_loadu_si512(acc16);
    for (size_t g = g_start; g < g_end; ++g) {
        int32_t q4 = 0;
        std::memcpy(&q4, q_i8 + g * 4U, sizeof(int32_t));
        const __m512i v_q = _mm512_set1_epi32(q4);
        const __m512i v_c = _mm512_loadu_si512(tile_ptr + g * 64U);
        v_acc = _mm512_dpbusd_epi32(v_acc, v_c, v_q);
    }
    _mm512_storeu_si512(acc16, v_acc);
#elif defined(__AVX512BW__) && defined(__AVX512F__) && defined(__AVX512VL__)
    const __m512i ones16 = _mm512_set1_epi16(1);
    __m512i v_acc = _mm512_loadu_si512(acc16);
    for (size_t g = g_start; g < g_end; ++g) {
        int32_t q4 = 0;
        std::memcpy(&q4, q_i8 + g * 4U, sizeof(int32_t));
        const __m512i v_q = _mm512_set1_epi32(q4);
        const __m512i v_c = _mm512_loadu_si512(tile_ptr + g * 64U);
        const __m512i p16 = _mm512_maddubs_epi16(v_c, v_q);
        v_acc = _mm512_add_epi32(v_acc, _mm512_madd_epi16(p16, ones16));
    }
    _mm512_storeu_si512(acc16, v_acc);
#elif defined(__AVX2__)
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256i acc_lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc16));
    __m256i acc_hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc16 + 8));
    for (size_t g = g_start; g < g_end; ++g) {
        int32_t q4 = 0;
        std::memcpy(&q4, q_i8 + g * 4U, sizeof(int32_t));
        const __m256i v_q = _mm256_set1_epi32(q4);
        const __m256i v_c0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tile_ptr + g * 64U));
        const __m256i v_c1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tile_ptr + g * 64U + 32U));
        acc_lo = _mm256_add_epi32(acc_lo, _mm256_madd_epi16(_mm256_maddubs_epi16(v_c0, v_q), ones16));
        acc_hi = _mm256_add_epi32(acc_hi, _mm256_madd_epi16(_mm256_maddubs_epi16(v_c1, v_q), ones16));
    }
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc16), acc_lo);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc16 + 8), acc_hi);
#elif defined(BITSTRATA_HAS_NEON_DOTPROD)
    int32x4_t a0 = vld1q_s32(acc16 + 0);
    int32x4_t a1 = vld1q_s32(acc16 + 4);
    int32x4_t a2 = vld1q_s32(acc16 + 8);
    int32x4_t a3 = vld1q_s32(acc16 + 12);
    for (size_t g = g_start; g < g_end; ++g) {
        int32_t q4 = 0;
        std::memcpy(&q4, q_i8 + g * 4U, sizeof(int32_t));
        const int8x16_t v_q = vreinterpretq_s8_s32(vdupq_n_s32(q4));
        const uint8_t* c = tile_ptr + g * 64U;
        // All tile codes are in [1..127] so reinterpret as signed int8 is exact.
        a0 = vdotq_s32(a0, vreinterpretq_s8_u8(vld1q_u8(c + 0)), v_q);
        a1 = vdotq_s32(a1, vreinterpretq_s8_u8(vld1q_u8(c + 16)), v_q);
        a2 = vdotq_s32(a2, vreinterpretq_s8_u8(vld1q_u8(c + 32)), v_q);
        a3 = vdotq_s32(a3, vreinterpretq_s8_u8(vld1q_u8(c + 48)), v_q);
    }
    vst1q_s32(acc16 + 0, a0);
    vst1q_s32(acc16 + 4, a1);
    vst1q_s32(acc16 + 8, a2);
    vst1q_s32(acc16 + 12, a3);
#else
    pdx_accum_subtile16_scalar(tile_ptr, g_start, g_end, q_i8, acc16);
#endif
}

class PdxIndex {
public:
    static constexpr size_t kTileWidth = 64;
    static constexpr size_t kSubTileWidth = 16;
    static constexpr size_t kSubTilesPerTile = 4;
    static constexpr size_t kDimStep = 64;
    static constexpr size_t kGroupsPerStep = kDimStep / 4;  // 16

    void clear() noexcept {
        num_vectors_ = 0;
        d_pad_ = 0;
        num_groups4_ = 0;
        num_tiles_ = 0;
        subtile_bytes_ = 0;
        tile_bytes_ = 0;
        tiles_.reset();
        scales_.reset();
        norm_sq_.reset();
        norms_.reset();
    }

    // Build vertical 4-dim PDX layout from already centered & FHT-Kac rotated vectors.
    // rot_vecs has shape [num_vectors, d_pad].
    void build_from_rotated(const float* rot_vecs, size_t num_vectors, size_t d_pad) {
        clear();
        if (num_vectors == 0 || d_pad == 0) return;
        num_vectors_ = num_vectors;
        d_pad_ = d_pad;
        num_groups4_ = d_pad / 4U;
        num_tiles_ = (num_vectors + kTileWidth - 1U) / kTileWidth;
        subtile_bytes_ = num_groups4_ * 64U;
        tile_bytes_ = kSubTilesPerTile * subtile_bytes_;

        tiles_.allocate(num_tiles_ * tile_bytes_);
        scales_.allocate(num_vectors_);
        norm_sq_.allocate(num_vectors_);
        norms_.allocate(num_vectors_);

        std::memset(tiles_.data(), 64, tiles_.size_bytes());

        for (size_t id = 0; id < num_vectors; ++id) {
            const float* v = rot_vecs + id * d_pad;
            double n2 = 0.0;
            float max_abs = 0.0f;
            for (size_t d = 0; d < d_pad; ++d) {
                const float x = v[d];
                n2 += static_cast<double>(x) * static_cast<double>(x);
                const float ax = std::fabs(x);
                if (ax > max_abs) max_abs = ax;
            }
            const float nsq = static_cast<float>(n2);
            norm_sq_[id] = nsq;
            norms_[id] = std::sqrt(nsq);
            const float sc = max_abs * (1.0f / 63.0f);
            scales_[id] = sc;
            const float inv_sc = (max_abs > 1e-12f) ? (63.0f / max_abs) : 0.0f;

            const size_t tile = id / kTileWidth;
            const size_t in_tile = id % kTileWidth;
            const size_t sub = in_tile / kSubTileWidth;
            const size_t lane = in_tile % kSubTileWidth;
            uint8_t* st_ptr = tiles_.data() + tile * tile_bytes_ + sub * subtile_bytes_;

            for (size_t g = 0; g < num_groups4_; ++g) {
                uint8_t* dst = st_ptr + g * 64U + lane * 4U;
                for (size_t k = 0; k < 4U; ++k) {
                    const long q = std::clamp<long>(
                        std::lrintf(v[g * 4U + k] * inv_sc) + 64L, 1L, 127L);
                    dst[k] = static_cast<uint8_t>(q);
                }
            }
        }
    }

    // Build directly from raw vectors using an existing RaBitQIndex's centroid + FHT-Kac rotation.
    void build_with_codec(const float* raw_internal, size_t num_vectors, size_t internal_dim,
                          const RaBitQIndex& codec) {
        const size_t d_pad = codec.d_pad();
        AlignedBuffer<float> rot_buf;
        rot_buf.allocate(num_vectors * d_pad);
        std::vector<float> tmp(d_pad, 0.0f);
        const float* centroid = codec.centroid_buf().data();
        const size_t c_len = std::min(internal_dim, codec.centroid_buf().size());
        for (size_t i = 0; i < num_vectors; ++i) {
            const float* src = raw_internal + i * internal_dim;
            for (size_t d = 0; d < c_len; ++d) {
                tmp[d] = src[d] - centroid[d];
            }
            for (size_t d = c_len; d < internal_dim; ++d) {
                tmp[d] = src[d];
            }
            for (size_t d = internal_dim; d < d_pad; ++d) {
                tmp[d] = 0.0f;
            }
            codec.rotator().rotate_padded(tmp.data(), d_pad, rot_buf.data() + i * d_pad);
        }
        build_from_rotated(rot_buf.data(), num_vectors, d_pad);
    }

    // Exhaustive vertical PDX scan with progressive 64-dim early exit.
    // Returns top-k (internal_id, approx_l2_sq) sorted ascending by distance.
    // If optional_raw_fp32 != nullptr and rerank_k > 0, caller can rerank top candidates.
    PdxScanStats scan_progressive(const float* q_rot, const int8_t* q_i8, float q_scale,
                                  float q_norm, uint32_t k, float prune_z,
                                  const uint64_t* allowed_internal_bitset,
                                  size_t bitset_words,
                                  Candidate* out_topk) const noexcept {
        PdxScanStats st;
        const uint32_t ck = std::max<uint32_t>(1U, k);
        for (uint32_t i = 0; i < ck; ++i) {
            out_topk[i].id = std::numeric_limits<uint32_t>::max();
            out_topk[i].dist = std::numeric_limits<float>::infinity();
        }
        if (num_vectors_ == 0 || d_pad_ == 0) return st;

        const float q_norm_sq = q_norm * q_norm;
        const size_t n_steps = (num_groups4_ + kGroupsPerStep - 1U) / kGroupsPerStep;
        std::vector<int32_t> prefix_q_sum(n_steps + 1U, 0);
        for (size_t s = 0; s < n_steps; ++s) {
            const size_t d_lo = s * kDimStep;
            const size_t d_hi = std::min(d_lo + kDimStep, d_pad_);
            int32_t acc_s = prefix_q_sum[s];
            for (size_t d = d_lo; d < d_hi; ++d) acc_s += static_cast<int32_t>(q_i8[d]);
            prefix_q_sum[s + 1U] = acc_s;
        }

        // Precompute conservative FHT tail sigma factor per step.
        std::vector<float> extrap_step(n_steps, 1.0f);
        std::vector<float> sigma_step(n_steps, 0.0f);
        for (size_t s = 0; s < n_steps; ++s) {
            const size_t dims_done = std::min((s + 1U) * kDimStep, d_pad_);
            extrap_step[s] = static_cast<float>(d_pad_) / static_cast<float>(dims_done);
            if (dims_done < d_pad_) {
                sigma_step[s] = 2.0f * prune_z * q_norm *
                                std::sqrt(static_cast<float>(d_pad_ - dims_done) /
                                          (static_cast<float>(d_pad_) * static_cast<float>(dims_done)));
            }
        }

        const bool has_filter = (allowed_internal_bitset != nullptr);

        auto insert_topk = [&](float d, uint32_t id) noexcept {
            if (d > out_topk[ck - 1U].dist ||
                (d == out_topk[ck - 1U].dist && id >= out_topk[ck - 1U].id)) {
                return;
            }
            uint32_t pos = ck - 1U;
            while (pos > 0U &&
                   (d < out_topk[pos - 1U].dist ||
                    (d == out_topk[pos - 1U].dist && id < out_topk[pos - 1U].id))) {
                out_topk[pos] = out_topk[pos - 1U];
                --pos;
            }
            out_topk[pos].dist = d;
            out_topk[pos].id = id;
        };

        for (size_t tile = 0; tile < num_tiles_; ++tile) {
            const size_t tile_base = tile * kTileWidth;
            const size_t tile_cnt = std::min(kTileWidth, num_vectors_ - tile_base);
            const uint8_t* t_ptr = tiles_.data() + tile * tile_bytes_;

            alignas(64) int32_t acc[kTileWidth]{};
            uint8_t active[kTileWidth]{};
            size_t active_cnt = 0;

            for (size_t j = 0; j < tile_cnt; ++j) {
                const uint32_t id = static_cast<uint32_t>(tile_base + j);
                bool ok = true;
                if (has_filter) {
                    const size_t w = id >> 6;
                    ok = (w < bitset_words) &&
                         (((allowed_internal_bitset[w] >> (id & 63U)) & 1ULL) != 0ULL);
                }
                if (ok) {
                    active[j] = 1U;
                    ++active_cnt;
                }
            }
            if (active_cnt == 0) continue;

            st.candidates_checked += active_cnt;
            st.dims_total += static_cast<uint64_t>(active_cnt) * static_cast<uint64_t>(d_pad_);

            const size_t num_subs = (tile_cnt + kSubTileWidth - 1U) / kSubTileWidth;

            for (size_t s = 0; s < n_steps; ++s) {
                const size_t g_lo = s * kGroupsPerStep;
                const size_t g_hi = std::min(g_lo + kGroupsPerStep, num_groups4_);
                const size_t step_dims = (g_hi - g_lo) * 4U;
                const int32_t q_sum_done = prefix_q_sum[s + 1U];
                const float extrap = extrap_step[s];
                const float sig_fac = sigma_step[s];
                const bool is_last = (s + 1U == n_steps);

                for (size_t sub = 0; sub < num_subs; ++sub) {
                    const size_t s_base = sub * kSubTileWidth;
                    bool any_active = false;
                    for (size_t l = 0; l < kSubTileWidth && (s_base + l) < tile_cnt; ++l) {
                        if (active[s_base + l]) {
                            any_active = true;
                            st.dims_evaluated += static_cast<uint64_t>(step_dims);
                        }
                    }
                    if (!any_active) continue;

                    const uint8_t* st_ptr = t_ptr + sub * subtile_bytes_;
                    pdx_accum_subtile16(st_ptr, g_lo, g_hi, q_i8, acc + s_base);

                    const float kth_thresh = out_topk[ck - 1U].dist;
                    const bool can_prune = (!is_last && std::isfinite(kth_thresh));

                    for (size_t l = 0; l < kSubTileWidth && (s_base + l) < tile_cnt; ++l) {
                        const size_t j = s_base + l;
                        if (!active[j]) continue;
                        const uint32_t id = static_cast<uint32_t>(tile_base + j);
                        const float dot_p = scales_[id] * q_scale *
                                            static_cast<float>(acc[j] - 64 * q_sum_done);
                        if (is_last) {
                            const float d2 = std::max(0.0f, norm_sq_[id] + q_norm_sq - 2.0f * dot_p);
                            insert_topk(d2, id);
                        } else if (can_prune) {
                            const float ip_hat = dot_p * extrap;
                            const float d2_lb = norm_sq_[id] + q_norm_sq -
                                                2.0f * ip_hat - sig_fac * norms_[id];
                            if (d2_lb > kth_thresh) {
                                active[j] = 0U;
                                ++st.candidates_pruned;
                            }
                        }
                    }
                }
            }
        }
        (void)q_rot;
        return st;
    }

    size_t num_vectors() const noexcept { return num_vectors_; }
    size_t d_pad() const noexcept { return d_pad_; }
    size_t size_bytes() const noexcept {
        return tiles_.size_bytes() + scales_.size_bytes() +
               norm_sq_.size_bytes() + norms_.size_bytes();
    }
    bool empty() const noexcept { return num_vectors_ == 0; }

private:
    size_t num_vectors_ = 0;
    size_t d_pad_ = 0;
    size_t num_groups4_ = 0;
    size_t num_tiles_ = 0;
    size_t subtile_bytes_ = 0;
    size_t tile_bytes_ = 0;
    AlignedBuffer<uint8_t> tiles_;
    AlignedBuffer<float> scales_;
    AlignedBuffer<float> norm_sq_;
    AlignedBuffer<float> norms_;
};

}  // namespace bitstrata
