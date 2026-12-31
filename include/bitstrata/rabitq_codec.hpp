#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>

#include "aligned_alloc.hpp"
#include "fht_kac.hpp"
#include "simd_kernels.hpp"

#if defined(__AVX512F__) || defined(__AVX512BW__) || defined(__AVX512VL__) || defined(__AVX512VPOPCNTDQ__) || defined(__AVX512VNNI__) || defined(__AVX2__)
#include <immintrin.h>
#endif

namespace bitstrata {

inline uint64_t splitmix64_next(uint64_t& state) noexcept {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

inline float splitmix64_uniform01(uint64_t& state) noexcept {
    const uint64_t r = splitmix64_next(state);
    return static_cast<float>(r >> 40) * (1.0f / 16777216.0f);
}

// Pack 8 x 3-bit values [0..7] into 3 contiguous bytes (zero wasted padding).
inline void pack_ex3_block8(const uint8_t* src8, uint8_t* dst3) noexcept {
    const uint32_t w = (static_cast<uint32_t>(src8[0] & 0x7U)) |
                       (static_cast<uint32_t>(src8[1] & 0x7U) << 3) |
                       (static_cast<uint32_t>(src8[2] & 0x7U) << 6) |
                       (static_cast<uint32_t>(src8[3] & 0x7U) << 9) |
                       (static_cast<uint32_t>(src8[4] & 0x7U) << 12) |
                       (static_cast<uint32_t>(src8[5] & 0x7U) << 15) |
                       (static_cast<uint32_t>(src8[6] & 0x7U) << 18) |
                       (static_cast<uint32_t>(src8[7] & 0x7U) << 21);
    dst3[0] = static_cast<uint8_t>(w & 0xFFU);
    dst3[1] = static_cast<uint8_t>((w >> 8) & 0xFFU);
    dst3[2] = static_cast<uint8_t>((w >> 16) & 0xFFU);
}

inline void unpack_ex3_block8(const uint8_t* src3, uint8_t* dst8) noexcept {
    const uint32_t w = static_cast<uint32_t>(src3[0]) |
                       (static_cast<uint32_t>(src3[1]) << 8) |
                       (static_cast<uint32_t>(src3[2]) << 16);
    dst8[0] = static_cast<uint8_t>(w & 0x7U);
    dst8[1] = static_cast<uint8_t>((w >> 3) & 0x7U);
    dst8[2] = static_cast<uint8_t>((w >> 6) & 0x7U);
    dst8[3] = static_cast<uint8_t>((w >> 9) & 0x7U);
    dst8[4] = static_cast<uint8_t>((w >> 12) & 0x7U);
    dst8[5] = static_cast<uint8_t>((w >> 15) & 0x7U);
    dst8[6] = static_cast<uint8_t>((w >> 18) & 0x7U);
    dst8[7] = static_cast<uint8_t>((w >> 21) & 0x7U);
}

inline void pack_ex3(const uint8_t* x_ex, size_t d_pad, uint8_t* dst) noexcept {
    const size_t n_groups = d_pad / 8;
    for (size_t g = 0; g < n_groups; ++g) {
        pack_ex3_block8(x_ex + g * 8, dst + g * 3);
    }
}

inline void unpack_ex3(const uint8_t* src, size_t d_pad, uint8_t* x_ex) noexcept {
    const size_t n_groups = d_pad / 8;
    for (size_t g = 0; g < n_groups; ++g) {
        unpack_ex3_block8(src + g * 3, x_ex + g * 8);
    }
}

struct QueryQuantized {
    float norm_q = 0.0f;
    float g_add = 0.0f;
    float sum_q_rot = 0.0f;
    float v_l = 0.0f;
    float v_u = 0.0f;
    float delta_q = 0.0f;
    float inv_sqrt_d = 1.0f;
    float q_scale = 0.0f;
    int32_t sum_q_i8 = 0;
    int32_t sum_q_i8_prefix = 0;
    int32_t s_q = 0;
    uint32_t b_q = 4;
    bool legacy_deterministic_mode = false;
};

struct RaBitQParams {
    float eps_data = 1.9f;
    float eps_query = 2.5f;
    uint32_t rot_seed = 0x51A7F329U;
    uint64_t quant_seed = 0xA5A55A5AF00DBABEU;
    bool use_optimal_clipping = true;  // v2.0: 16-point optimal 1D clipping scale t*
    bool build_fastscan_layout = true; // Allow graph engine to skip redundant layout copies
    bool build_ex3_layout = true;      // Allow graph engine to use 64B-aligned u4_nibbles only
};

class RaBitQIndex {
public:
    static constexpr size_t kBlockSize = 32;

    RaBitQIndex() = default;

    void build(const float* base_vectors, size_t num_vectors, size_t dim,
               const RaBitQParams& params = RaBitQParams{},
               bool build_nested8 = false) {
        if (num_vectors == 0 || dim == 0) {
            throw std::invalid_argument("RaBitQIndex::build requires num_vectors > 0 and dim > 0");
        }
        has_nested8_ = build_nested8;
        dim_ = dim;
        num_vectors_ = num_vectors;
        params_ = params;
        rotator_.init(dim, params.rot_seed);
        d_pad_ = rotator_.d_pad();
        num_words_ = d_pad_ / 64;
        num_groups4_ = d_pad_ / 4;
        bytes_per_vec_ex_ = (d_pad_ / 8) * 3;
        bytes_per_vec_nibbles_ = d_pad_ / 2;
        num_blocks_ = (num_vectors_ + kBlockSize - 1) / kBlockSize;
        n_pad_ = num_blocks_ * kBlockSize;
        sum_ip4_ = 0.0;
        nonzero_count_ = 0;

        // 1. Compute dataset centroid in FP64 for numerical stability.
        AlignedBuffer<double> sum_c(dim_);
        for (size_t id = 0; id < num_vectors_; ++id) {
            const float* v = base_vectors + id * dim_;
            for (size_t d = 0; d < dim_; ++d) {
                sum_c[d] += static_cast<double>(v[d]);
            }
        }
        centroid_.allocate(dim_);
        const double inv_n = 1.0 / static_cast<double>(num_vectors_);
        for (size_t d = 0; d < dim_; ++d) {
            centroid_[d] = static_cast<float>(sum_c[d] * inv_n);
        }

        // 2. Allocate Split-Bit Plane-0 (word + optional transposed FastScan) and Plane-1 (ex3 / u4_nibbles).
        plane0_words_.allocate(num_blocks_ * kBlockSize * num_words_);
        if (params_.build_fastscan_layout) {
            plane0_fastscan_.allocate(num_blocks_ * num_groups4_ * 16);
        } else {
            plane0_fastscan_.reset();
        }
        if (params_.build_ex3_layout) {
            plane1_ex3_.allocate(n_pad_ * bytes_per_vec_ex_);
        } else {
            plane1_ex3_.reset();
        }
        plane1_u4_nibbles_.allocate(n_pad_ * bytes_per_vec_nibbles_);
        if (has_nested8_) {
            plane1_u4_residual_.allocate(n_pad_ * bytes_per_vec_nibbles_);
            f_rescale_n8_.allocate(n_pad_);
        } else {
            plane1_u4_residual_.reset();
            f_rescale_n8_.reset();
        }

        f_add_.allocate(n_pad_);
        f_rescale_.allocate(n_pad_);
        f_error_base_.allocate(n_pad_);
        f_rescale_ex_.allocate(n_pad_);
        popcnt_b_.allocate(n_pad_);

        AlignedBuffer<float> residual(dim_);
        AlignedBuffer<float> o_rot(d_pad_);
        AlignedBuffer<uint8_t> x_b(d_pad_);
        AlignedBuffer<uint8_t> x_ex(d_pad_);
        AlignedBuffer<uint8_t> u4_best(d_pad_);
        AlignedBuffer<uint8_t> u4_cand(d_pad_);
        AlignedBuffer<uint8_t> r4_buf(has_nested8_ ? d_pad_ : 0);

        const float inv_sqrt_d = rotator_.inv_sqrt_d();
        const float denom_err = std::sqrt(static_cast<float>(d_pad_ - 1));

        for (size_t id = 0; id < num_vectors_; ++id) {
            const float* v = base_vectors + id * dim_;
            double norm_sq = 0.0;
            for (size_t d = 0; d < dim_; ++d) {
                const float r = v[d] - centroid_[d];
                residual[d] = r;
                norm_sq += static_cast<double>(r) * static_cast<double>(r);
            }
            const float norm_o = static_cast<float>(std::sqrt(norm_sq));
            if (!std::isfinite(norm_o) || norm_o < 1e-12f || !std::isfinite(norm_o * norm_o)) {
                f_add_[id] = std::isfinite(norm_o) ? 0.0f : std::numeric_limits<float>::max();
                f_rescale_[id] = 0.0f;
                f_error_base_[id] = 0.0f;
                f_rescale_ex_[id] = 0.0f;
                popcnt_b_[id] = 0;
                continue;
            }

            const float inv_norm = 1.0f / norm_o;
            for (size_t d = 0; d < dim_; ++d) {
                residual[d] *= inv_norm;
            }
            rotator_.rotate_padded(residual.data(), dim_, o_rot.data());

            // Plane-0: Hot 1-bit MSB Sign Code
            const size_t block = id / kBlockSize;
            const size_t lane = id % kBlockSize;
            uint64_t* dst_words = plane0_words_.data() + (block * kBlockSize + lane) * num_words_;

            uint32_t c_b = 0;
            double sum_abs = 0.0;
            float max_abs = 0.0f;
            for (size_t i = 0; i < d_pad_; ++i) {
                const float val = o_rot[i];
                const uint8_t bit = (val >= 0.0f) ? 1U : 0U;
                x_b[i] = bit;
                if (bit != 0U) {
                    dst_words[i >> 6] |= (uint64_t{1} << (i & 63));
                    ++c_b;
                }
                const float av = std::fabs(val);
                sum_abs += static_cast<double>(av);
                if (av > max_abs) {
                    max_abs = av;
                }
            }

            const float ip_1 = std::max(static_cast<float>(sum_abs) * inv_sqrt_d, 1e-7f);
            f_add_[id] = norm_o * norm_o;
            f_rescale_[id] = -2.0f * norm_o / ip_1;
            const float rad = std::max(0.0f, 1.0f - ip_1 * ip_1);
            f_error_base_[id] = (2.0f * norm_o / ip_1) * (std::sqrt(rad) / denom_err);
            popcnt_b_[id] = static_cast<uint16_t>(std::min<uint32_t>(c_b, 65535U));

            if (params_.build_fastscan_layout) {
                uint8_t* blk_fs = plane0_fastscan_.data() + block * num_groups4_ * 16;
                const bool is_high = (lane >= 16);
                const size_t byte_off = is_high ? (lane - 16) : lane;
                const uint32_t shift = is_high ? 4U : 0U;
                for (size_t g = 0; g < num_groups4_; ++g) {
                    const size_t base_i = g * 4;
                    const uint8_t nibble = static_cast<uint8_t>(
                        (x_b[base_i + 0] << 0) |
                        (x_b[base_i + 1] << 1) |
                        (x_b[base_i + 2] << 2) |
                        (x_b[base_i + 3] << 3));
                    blk_fs[g * 16 + byte_off] |= static_cast<uint8_t>(nibble << shift);
                }
            }

            // Plane-1: Cold 3-bit Residual ex-code on symmetric 16-level shifted grid {-7.5..+7.5}.
            if (max_abs < 1e-12f) {
                std::memset(u4_best.data(), 0, d_pad_);
                std::memset(x_ex.data(), 0, d_pad_);
                f_rescale_ex_[id] = 0.0f;
                if (has_nested8_) {
                    f_rescale_n8_[id] = 0.0f;
                }
            } else {
                const int k_start = params_.use_optimal_clipping ? 0 : 15;
                float best_cos2 = -1.0f;
                float best_t_k = max_abs;
                double best_num = 0.0;
                double best_den2 = 0.0;

                for (int k_grid = k_start; k_grid <= 15; ++k_grid) {
                    const float t_k = max_abs * (0.40f + 0.04f * static_cast<float>(k_grid));
                    const float inv_t = 7.5f / t_k;
                    double num = 0.0;
                    double den2 = 0.0;

                    for (size_t i = 0; i < d_pad_; ++i) {
                        const float vf = std::clamp(o_rot[i] * inv_t + 7.5f, 0.0f, 15.0f);
                        int q = static_cast<int>(std::floor(vf + 0.5f));
                        if (x_b[i] == 1U) {
                            q = std::clamp(q, 8, 15);
                        } else {
                            q = std::clamp(q, 0, 7);
                        }
                        u4_cand[i] = static_cast<uint8_t>(q);
                        const double gi = static_cast<double>(q) - 7.5;
                        num += gi * static_cast<double>(o_rot[i]);
                        den2 += gi * gi;
                    }

                    const float cos2 = static_cast<float>((num * num) / (den2 + 1e-12));
                    if (cos2 > best_cos2) {
                        best_cos2 = cos2;
                        best_t_k = t_k;
                        best_num = num;
                        best_den2 = den2;
                        std::memcpy(u4_best.data(), u4_cand.data(), d_pad_);
                    }
                }

                if (params_.build_ex3_layout) {
                    for (size_t i = 0; i < d_pad_; ++i) {
                        x_ex[i] = static_cast<uint8_t>(u4_best[i] & 0x7U);
                    }
                }

                const float z4 = static_cast<float>(std::sqrt(best_den2));
                if (z4 < 1e-12f) {
                    f_rescale_ex_[id] = 0.0f;
                } else {
                    const float ip_4 = std::max(
                        static_cast<float>(best_num / static_cast<double>(z4)), 1e-7f);
                    f_rescale_ex_[id] = -2.0f * norm_o / (ip_4 * z4);
                    sum_ip4_ += static_cast<double>(ip_4);
                    ++nonzero_count_;
                }
                // Nested 4+4 (8-bit residual): split each 4-bit bin c4 in [0..15] into 16 uniform
                // sub-levels r4 in [0..15] so u8 = (c4 << 4) | r4 spans all 256 levels seamlessly.
                if (has_nested8_) {
                    const float inv_t8 = 7.5f / best_t_k;
                    double num8 = 0.0;
                    double den8 = 0.0;
                    for (size_t i = 0; i < d_pad_; ++i) {
                        const uint32_t c4 = static_cast<uint32_t>(u4_best[i]);
                        const float pos = o_rot[i] * inv_t8 + 8.0f - static_cast<float>(c4);
                        const float pos_c = std::clamp(pos, 0.0f, 1.0f);
                        const int r4 = std::clamp(static_cast<int>(std::floor(pos_c * 16.0f)), 0, 15);
                        r4_buf[i] = static_cast<uint8_t>(r4);
                        const double g8 = static_cast<double>((c4 << 4) | static_cast<uint32_t>(r4)) - 127.5;
                        num8 += g8 * static_cast<double>(o_rot[i]);
                        den8 += g8 * g8;
                    }
                    const float z8 = static_cast<float>(std::sqrt(den8));
                    if (z8 < 1e-12f) {
                        f_rescale_n8_[id] = 0.0f;
                    } else {
                        const float ip_8 = std::max(
                            static_cast<float>(num8 / static_cast<double>(z8)), 1e-7f);
                        f_rescale_n8_[id] = -2.0f * norm_o / (ip_8 * z8);
                    }
                    pack_u4_nibbles(r4_buf.data(), d_pad_,
                                    plane1_u4_residual_.data() + id * bytes_per_vec_nibbles_);
                }
            }
            if (params_.build_ex3_layout) {
                pack_ex3(x_ex.data(), d_pad_, plane1_ex3_.data() + id * bytes_per_vec_ex_);
            }
            pack_u4_nibbles(u4_best.data(), d_pad_,
                            plane1_u4_nibbles_.data() + id * bytes_per_vec_nibbles_);
        }
    }

    QueryQuantized prepare_query(const float* query, uint64_t query_id, uint32_t b_q,
                                 bool legacy_deterministic_mode,
                                 float* out_q_rot, uint8_t* out_q_u) const noexcept {
        QueryQuantized qq;
        qq.b_q = b_q;
        qq.inv_sqrt_d = rotator_.inv_sqrt_d();
        qq.legacy_deterministic_mode = legacy_deterministic_mode;

        double norm_sq = 0.0;
        for (size_t d = 0; d < dim_; ++d) {
            const float r = query[d] - centroid_[d];
            out_q_rot[d] = r;
            norm_sq += static_cast<double>(r) * static_cast<double>(r);
        }
        const float norm_q = static_cast<float>(std::sqrt(norm_sq));
        qq.norm_q = norm_q;
        qq.g_add = norm_q * norm_q;

        if (norm_q < 1e-12f) {
            std::memset(out_q_rot, 0, d_pad_ * sizeof(float));
            std::memset(out_q_u, 0, d_pad_);
            return qq;
        }

        const float inv_norm = 1.0f / norm_q;
        for (size_t d = 0; d < dim_; ++d) {
            out_q_rot[d] *= inv_norm;
        }
        if (dim_ < d_pad_) {
            std::memset(out_q_rot + dim_, 0, (d_pad_ - dim_) * sizeof(float));
        }
        rotator_.rotate_in_place(out_q_rot);

        float v_l = out_q_rot[0];
        float v_u = out_q_rot[0];
        double sum_q_rot = 0.0;
        for (size_t i = 0; i < d_pad_; ++i) {
            const float val = out_q_rot[i];
            if (val < v_l) v_l = val;
            if (val > v_u) v_u = val;
            sum_q_rot += static_cast<double>(val);
        }
        const uint32_t levels = (1U << b_q) - 1U;
        const float delta_q = (v_u - v_l) / static_cast<float>(levels);
        const float inv_delta = (delta_q > 0.0f) ? (1.0f / delta_q) : 0.0f;

        qq.v_l = v_l;
        qq.v_u = v_u;
        qq.delta_q = delta_q;
        qq.sum_q_rot = static_cast<float>(sum_q_rot);

        uint64_t rng_state = params_.quant_seed ^ (query_id * 0x9E3779B97F4A7C15ULL);
        int32_t s_q = 0;
        const int max_lvl = static_cast<int>(levels);
        for (size_t i = 0; i < d_pad_; ++i) {
            const float t = (delta_q > 0.0f) ? ((out_q_rot[i] - v_l) * inv_delta) : 0.0f;
            const float u = legacy_deterministic_mode ? 0.5f : splitmix64_uniform01(rng_state);
            const int q = std::clamp(static_cast<int>(std::floor(t + u)), 0, max_lvl);
            out_q_u[i] = static_cast<uint8_t>(q);
            s_q += q;
        }
        qq.s_q = s_q;
        return qq;
    }

    // Reconstruct exact Stage-1 integer dot product S_int for a single vector (cold graph nodes).
    int32_t score_single_plane0_vpop(uint32_t id, const uint64_t* q_planes, uint32_t b_q) const noexcept {
        const size_t block = id / kBlockSize;
        const size_t lane = id % kBlockSize;
        const uint64_t* vec_w = plane0_words_.data() + (block * kBlockSize + lane) * num_words_;

        int32_t s_int = 0;
        for (uint32_t b = 0; b < b_q; ++b) {
            const uint64_t* qp = q_planes + static_cast<size_t>(b) * num_words_;
            uint64_t cnt = 0;
            size_t w = 0;
#if defined(__AVX512VPOPCNTDQ__) && defined(__AVX512F__)
            __m512i acc = _mm512_setzero_si512();
            for (; w + 8 <= num_words_; w += 8) {
                acc = _mm512_add_epi64(acc, _mm512_popcnt_epi64(
                    _mm512_and_si512(_mm512_loadu_si512(vec_w + w), _mm512_loadu_si512(qp + w))));
            }
            cnt = static_cast<uint64_t>(_mm512_reduce_add_epi64(acc));
#endif
            for (; w < num_words_; ++w) {
                cnt += static_cast<uint64_t>(__builtin_popcountll(vec_w[w] & qp[w]));
            }
            s_int += static_cast<int32_t>(cnt << b);
        }
        return s_int;
    }

    // Decode a vector's 4-bit code u4[0..d_pad-1] from Plane-0 + Plane-1 only.
    void decode_u4(uint32_t id, uint8_t* out_u4) const noexcept {
        const size_t block = id / kBlockSize;
        const size_t lane = id % kBlockSize;
        const uint64_t* words = plane0_words_.data() + (block * kBlockSize + lane) * num_words_;
        const uint8_t* ex_ptr = plane1_ex3_.data() + static_cast<size_t>(id) * bytes_per_vec_ex_;

        unpack_ex3(ex_ptr, d_pad_, out_u4);
        for (size_t w = 0; w < num_words_; ++w) {
            const uint64_t word = words[w];
            const size_t base = w * 64;
            for (size_t b = 0; b < 64; ++b) {
                out_u4[base + b] = static_cast<uint8_t>(
                    out_u4[base + b] | (((word >> b) & uint64_t{1}) << 3));
            }
        }
    }

    // Exact Stage-2 distance using 64-byte aligned zero-shuffle u4_nibbles and int8 query (v3.1/v4.0).
    float refine_stage2_nibbles(uint32_t id, const QueryQuantized& qq,
                                const int8_t* q_i8) const noexcept {
        const int32_t dot = dot_u4_q_i8_simd(vec_nibbles(id), q_i8, d_pad_);
        return f_add_[id] + qq.g_add +
               (f_rescale_ex_[id] * qq.norm_q * qq.q_scale) *
                   (static_cast<float>(dot) - 7.5f * static_cast<float>(qq.sum_q_i8));
    }

    // TurboSlice Prefix-4-Bit High-D Prefilter (BitStrata v4.0, D_pad >= 512).
    // Returns true if the full suffix was scored and out_d2_ex is exact 4-bit distance;
    // returns false if pruned by the isotropic JL lower bound d2_lb > beam_worst.
    bool refine_turboslice_nibbles(uint32_t id, const QueryQuantized& qq,
                                   const int8_t* q_i8, size_t prefix_chunks,
                                   float slice_z, float slice_std_factor,
                                   bool beam_full, float beam_worst,
                                   float& out_d2_ex) const noexcept {
        const uint8_t* nib = vec_nibbles(id);
        const size_t n_chunks = d_pad_ / 64;
        const int32_t dot_prefix = dot_u4_q_i8_range_simd(nib, q_i8, 0, prefix_chunks);

        const float f_add_id = f_add_[id];
        const float rs_q_scale = f_rescale_ex_[id] * qq.norm_q * qq.q_scale;
        if (beam_full) {
            const float dot_p_centered =
                static_cast<float>(dot_prefix) - 7.5f * static_cast<float>(qq.sum_q_i8_prefix);
            const float extrap = static_cast<float>(n_chunks) / static_cast<float>(prefix_chunks);
            const float ip_hat = (-0.5f * rs_q_scale) * dot_p_centered * extrap;
            const float sigma_slice = std::sqrt(f_add_id) * qq.norm_q * slice_std_factor;
            const float d2_lb = f_add_id + qq.g_add - 2.0f * (ip_hat + slice_z * sigma_slice);
            if (d2_lb > beam_worst) {
                return false;
            }
        }

        const int32_t dot_suffix = dot_u4_q_i8_range_simd(nib, q_i8, prefix_chunks, n_chunks);
        const int32_t dot_total = dot_prefix + dot_suffix;
        out_d2_ex = f_add_id + qq.g_add +
                    rs_q_scale * (static_cast<float>(dot_total) - 7.5f * static_cast<float>(qq.sum_q_i8));
        return true;
    }

    // Nested 4+4 (8-bit residual) zero-FP32 reranking distance (Phase C only, never touched in graph traversal).
    float refine_nested8(uint32_t id, const QueryQuantized& qq,
                         const int8_t* q_i8) const noexcept {
        const int32_t dot8 = dot_nested8_q_i8_simd(vec_nibbles(id), vec_residual(id), q_i8, d_pad_);
        return f_add_[id] + qq.g_add +
               (f_rescale_n8_[id] * qq.norm_q * qq.q_scale) *
                   (static_cast<float>(dot8) - 127.5f * static_cast<float>(qq.sum_q_i8));
    }

    // Fast symmetric 4-bit distance using u's pre-unpacked centered int8 code g_u = 2*u4 - 15
    // and dot_u4_q_i8_simd on v's packed nibble block (zero FP32 distance calls during build).
    float dist_u4_nibbles_from_centered_i8(uint32_t v, const int8_t* g_u, int32_t sum_g_u,
                                           float f_add_u, float scale_u) const noexcept {
        const int32_t dot = dot_u4_q_i8_simd(vec_nibbles(v), g_u, d_pad_);
        const float dot_g_g = 0.25f * static_cast<float>(2 * dot - 15 * sum_g_u);
        const float scale_v = -0.5f * f_rescale_ex_[v];
        const float d2 = f_add_u + f_add_[v] - 2.0f * (scale_u * scale_v) * dot_g_g;
        return d2 > 0.0f ? d2 : 0.0f;
    }

    // Prepare query including 8-bit asymmetric signed q_i8 quantization and prefix sum for TurboSlice.
    QueryQuantized prepare_query_i8(const float* query, uint64_t query_id, uint32_t b_q,
                                    bool legacy_deterministic_mode,
                                    float* out_q_rot, uint8_t* out_q_u,
                                    int8_t* out_q_i8, size_t d_prefix = 0) const noexcept {
        QueryQuantized qq = prepare_query(query, query_id, b_q, legacy_deterministic_mode,
                                          out_q_rot, out_q_u);
        if (qq.norm_q < 1e-12f) {
            std::memset(out_q_i8, 0, d_pad_);
            qq.q_scale = 0.0f;
            qq.sum_q_i8 = 0;
            qq.sum_q_i8_prefix = 0;
            return qq;
        }
        qq.q_scale = quantize_query_i8(out_q_rot, d_pad_, out_q_i8, qq.sum_q_i8);
        if (d_prefix > 0 && d_prefix <= d_pad_) {
            qq.sum_q_i8_prefix = sum_i8_range(out_q_i8, d_prefix);
        } else {
            qq.sum_q_i8_prefix = qq.sum_q_i8;
        }
        return qq;
    }

    // Exact Stage-2 distance between query and indexed vector (ZERO raw FP32 access).
    float refine_stage2(uint32_t id, const QueryQuantized& qq, const float* q_rot,
                        uint8_t* scratch_u4) const noexcept {
        decode_u4(id, scratch_u4);
        const float dot_u4_q = dot_u8_f32(scratch_u4, q_rot, d_pad_);
        return f_add_[id] + qq.g_add +
               (f_rescale_ex_[id] * qq.norm_q) * (dot_u4_q - 7.5f * qq.sum_q_rot);
    }

    // Pure 4-bit symmetric distance between two indexed vectors (used for Vamana graph build).
    float dist_4bit_pair(uint32_t u, uint32_t v, uint8_t* scratch_u, uint8_t* scratch_v) const noexcept {
        decode_u4(u, scratch_u);
        decode_u4(v, scratch_v);

        int32_t dot_2g = 0;
        for (size_t i = 0; i < d_pad_; ++i) {
            const int32_t gu = static_cast<int32_t>(scratch_u[i]) * 2 - 15;
            const int32_t gv = static_cast<int32_t>(scratch_v[i]) * 2 - 15;
            dot_2g += gu * gv;
        }
        const float dot_g_g = 0.25f * static_cast<float>(dot_2g);
        const float scale_u = -0.5f * f_rescale_ex_[u];
        const float scale_v = -0.5f * f_rescale_ex_[v];
        const float d2 = f_add_[u] + f_add_[v] - 2.0f * (scale_u * scale_v) * dot_g_g;
        return d2 > 0.0f ? d2 : 0.0f;
    }

    static float dot_u8_f32(const uint8_t* u4, const float* q, size_t n) noexcept {
        size_t i = 0;
#if defined(__AVX512F__)
        __m512 acc0 = _mm512_setzero_ps();
        __m512 acc1 = _mm512_setzero_ps();
        for (; i + 32 <= n; i += 32) {
            const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(u4 + i));
            const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(u4 + i + 16));
            const __m512 f0 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(b0));
            const __m512 f1 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(b1));
            acc0 = _mm512_fmadd_ps(f0, _mm512_loadu_ps(q + i), acc0);
            acc1 = _mm512_fmadd_ps(f1, _mm512_loadu_ps(q + i + 16), acc1);
        }
        float sum = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
#elif defined(__AVX2__)
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        for (; i + 16 <= n; i += 16) {
            const __m128i lo = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(u4 + i));
            const __m128i hi = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(u4 + i + 8));
            const __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo));
            const __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi));
            acc0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(q + i), acc0);
            acc1 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(q + i + 8), acc1);
        }
        const __m256 s256 = _mm256_add_ps(acc0, acc1);
        const __m128 s128 = _mm_add_ps(_mm256_castps256_ps128(s256),
                                       _mm256_extractf128_ps(s256, 1));
        const __m128 shuf = _mm_movehdup_ps(s128);
        const __m128 sums = _mm_add_ps(s128, shuf);
        const __m128 shuf2 = _mm_movehl_ps(sums, sums);
        float sum = _mm_cvtss_f32(_mm_add_ss(sums, shuf2));
#else
        float sum = 0.0f;
#endif
        for (; i < n; ++i) {
            sum += static_cast<float>(u4[i]) * q[i];
        }
        return sum;
    }

    size_t dim() const noexcept { return dim_; }
    size_t d_pad() const noexcept { return d_pad_; }
    size_t num_vectors() const noexcept { return num_vectors_; }
    size_t n_pad() const noexcept { return n_pad_; }
    size_t num_blocks() const noexcept { return num_blocks_; }
    size_t num_words() const noexcept { return num_words_; }
    size_t num_groups4() const noexcept { return num_groups4_; }
    size_t bytes_per_vec_ex() const noexcept { return bytes_per_vec_ex_; }
    size_t bytes_per_vec_nibbles() const noexcept { return bytes_per_vec_nibbles_; }
    const RaBitQParams& params() const noexcept { return params_; }
    const FhtKacRotator& rotator() const noexcept { return rotator_; }

    double mean_ip4() const noexcept {
        return nonzero_count_ > 0 ? (sum_ip4_ / static_cast<double>(nonzero_count_)) : 0.0;
    }

    const uint64_t* block_words(size_t block) const noexcept {
        return plane0_words_.data() + block * kBlockSize * num_words_;
    }

    const uint64_t* vec_words(uint32_t id) const noexcept {
        const size_t block = id / kBlockSize;
        const size_t lane = id % kBlockSize;
        return plane0_words_.data() + (block * kBlockSize + lane) * num_words_;
    }

    const uint8_t* block_fastscan(size_t block) const noexcept {
        return plane0_fastscan_.data() + block * num_groups4_ * 16;
    }

    bool has_fastscan_layout() const noexcept {
        return !plane0_fastscan_.empty();
    }

    const uint8_t* vec_ex3(uint32_t id) const noexcept {
        return plane1_ex3_.data() + static_cast<size_t>(id) * bytes_per_vec_ex_;
    }

    const uint8_t* vec_nibbles(uint32_t id) const noexcept {
        return plane1_u4_nibbles_.data() + static_cast<size_t>(id) * bytes_per_vec_nibbles_;
    }

    const uint8_t* vec_residual(uint32_t id) const noexcept {
        return plane1_u4_residual_.data() + static_cast<size_t>(id) * bytes_per_vec_nibbles_;
    }

    bool has_nested8() const noexcept { return has_nested8_; }

    float f_add(uint32_t id) const noexcept { return f_add_[id]; }
    const float* f_add_ptr(uint32_t id) const noexcept { return f_add_.data() + id; }
    float f_rescale(uint32_t id) const noexcept { return f_rescale_[id]; }
    float f_error_base(uint32_t id) const noexcept { return f_error_base_[id]; }
    float f_rescale_ex(uint32_t id) const noexcept { return f_rescale_ex_[id]; }
    const float* f_rescale_ex_ptr(uint32_t id) const noexcept { return f_rescale_ex_.data() + id; }
    float f_rescale_n8(uint32_t id) const noexcept { return f_rescale_n8_[id]; }
    uint16_t popcnt_b(uint32_t id) const noexcept { return popcnt_b_[id]; }

    const float* centroid() const noexcept { return centroid_.data(); }

    size_t stage1_bytes_per_block() const noexcept {
        return kBlockSize * num_words_ * sizeof(uint64_t) +
               kBlockSize * (3 * sizeof(float) + sizeof(uint16_t));
    }

    size_t stage2_bytes_per_vector() const noexcept {
        return bytes_per_vec_ex_ + sizeof(float);
    }

    size_t plane0_bytes() const noexcept {
        return plane0_words_.size_bytes() + plane0_fastscan_.size_bytes();
    }

    size_t plane1_bytes() const noexcept {
        return plane1_ex3_.size_bytes() + plane1_u4_nibbles_.size_bytes();
    }

    size_t nested8_bytes() const noexcept {
        return plane1_u4_residual_.size_bytes() + f_rescale_n8_.size_bytes();
    }

    size_t metadata_bytes() const noexcept {
        return f_add_.size_bytes() + f_rescale_.size_bytes() + f_error_base_.size_bytes() +
               f_rescale_ex_.size_bytes() + popcnt_b_.size_bytes() + centroid_.size_bytes() +
               f_rescale_n8_.size_bytes();
    }

    // Fast Stage-1 Plane-0 symmetric distance between two indexed vectors (Pass-1 Vamana search).
    float dist_stage1_pair(uint32_t u, uint32_t v) const noexcept {
        const uint64_t* wu = vec_words(u);
        const uint64_t* wv = vec_words(v);
        uint64_t ham = 0;
        for (size_t w = 0; w < num_words_; ++w) {
            ham += static_cast<uint64_t>(__builtin_popcountll(wu[w] ^ wv[w]));
        }
        const float d_pad_f = static_cast<float>(d_pad_);
        const float cos_est = (d_pad_f - 2.0f * static_cast<float>(ham)) / d_pad_f;
        const float su = -0.5f * f_rescale_[u];
        const float sv = -0.5f * f_rescale_[v];
        const float d2 = f_add_[u] + f_add_[v] - 2.0f * su * sv * cos_est;
        return d2 > 0.0f ? d2 : 0.0f;
    }

    template <typename OStream>
    void write_binary(OStream& os) const {
        const uint64_t hdr[9] = {
            static_cast<uint64_t>(dim_),
            static_cast<uint64_t>(d_pad_),
            static_cast<uint64_t>(num_vectors_),
            static_cast<uint64_t>(n_pad_),
            static_cast<uint64_t>(num_blocks_),
            static_cast<uint64_t>(num_words_),
            static_cast<uint64_t>(num_groups4_),
            static_cast<uint64_t>(bytes_per_vec_ex_),
            static_cast<uint64_t>(bytes_per_vec_nibbles_),
        };
        os.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
        os.write(reinterpret_cast<const char*>(&sum_ip4_), sizeof(sum_ip4_));
        const uint64_t nz = static_cast<uint64_t>(nonzero_count_);
        os.write(reinterpret_cast<const char*>(&nz), sizeof(nz));
        os.write(reinterpret_cast<const char*>(&params_), sizeof(params_));

        centroid_.write_binary(os);
        plane0_words_.write_binary(os);
        plane0_fastscan_.write_binary(os);
        plane1_ex3_.write_binary(os);
        plane1_u4_nibbles_.write_binary(os);
        f_add_.write_binary(os);
        f_rescale_.write_binary(os);
        f_error_base_.write_binary(os);
        f_rescale_ex_.write_binary(os);
        popcnt_b_.write_binary(os);
    }

    template <typename IStream>
    void read_binary(IStream& is, uint64_t remaining_bytes = UINT64_MAX) {
        uint64_t hdr[9] = {};
        if (remaining_bytes < sizeof(hdr) ||
            !is.read(reinterpret_cast<char*>(hdr), sizeof(hdr))) {
            throw std::runtime_error("Truncated RaBitQIndex header");
        }
        uint64_t rem = remaining_bytes - sizeof(hdr);

        const uint64_t dim_u64 = hdr[0];
        const uint64_t dpad_u64 = hdr[1];
        const uint64_t n_u64 = hdr[2];
        const uint64_t npad_u64 = hdr[3];
        const uint64_t nblk_u64 = hdr[4];
        const uint64_t nword_u64 = hdr[5];
        const uint64_t ng4_u64 = hdr[6];
        const uint64_t bpv_ex_u64 = hdr[7];
        const uint64_t bpv_nib_u64 = hdr[8];

        if (dim_u64 == 0 || dim_u64 > (1ULL << 20)) {
            throw std::runtime_error("Corrupt RaBitQIndex dimension");
        }
        if (n_u64 == 0 || n_u64 > static_cast<uint64_t>(0x7FFFFFFFU)) {
            throw std::runtime_error("Corrupt RaBitQIndex vector count");
        }
        const size_t expected_dpad = compute_d_pad(static_cast<size_t>(dim_u64));
        const size_t expected_nblk = (static_cast<size_t>(n_u64) + kBlockSize - 1) / kBlockSize;
        const size_t expected_npad = expected_nblk * kBlockSize;
        if (dpad_u64 != static_cast<uint64_t>(expected_dpad) ||
            nblk_u64 != static_cast<uint64_t>(expected_nblk) ||
            npad_u64 != static_cast<uint64_t>(expected_npad) ||
            nword_u64 != static_cast<uint64_t>(expected_dpad / 64) ||
            ng4_u64 != static_cast<uint64_t>(expected_dpad / 4) ||
            bpv_ex_u64 != static_cast<uint64_t>((expected_dpad / 8) * 3) ||
            bpv_nib_u64 != static_cast<uint64_t>(expected_dpad / 2)) {
            throw std::runtime_error("Corrupt RaBitQIndex derived geometry mismatch");
        }

        dim_ = static_cast<size_t>(dim_u64);
        d_pad_ = expected_dpad;
        num_vectors_ = static_cast<size_t>(n_u64);
        n_pad_ = expected_npad;
        num_blocks_ = expected_nblk;
        num_words_ = expected_dpad / 64;
        num_groups4_ = expected_dpad / 4;
        bytes_per_vec_ex_ = (expected_dpad / 8) * 3;
        bytes_per_vec_nibbles_ = expected_dpad / 2;

        uint64_t nz = 0;
        const uint64_t params_need = sizeof(sum_ip4_) + sizeof(nz) + sizeof(params_);
        if (rem < params_need ||
            !is.read(reinterpret_cast<char*>(&sum_ip4_), sizeof(sum_ip4_)) ||
            !is.read(reinterpret_cast<char*>(&nz), sizeof(nz)) ||
            !is.read(reinterpret_cast<char*>(&params_), sizeof(params_))) {
            throw std::runtime_error("Truncated RaBitQIndex params");
        }
        rem -= params_need;
        nonzero_count_ = static_cast<size_t>(nz);
        rotator_.init(dim_, params_.rot_seed);

        auto consume = [&](uint64_t bytes) {
            rem = (rem >= bytes) ? (rem - bytes) : 0;
        };

        centroid_.read_binary(is, rem);
        if (centroid_.size() != dim_) throw std::runtime_error("Corrupt RaBitQIndex centroid size");
        consume(sizeof(uint64_t) + centroid_.size_bytes());

        plane0_words_.read_binary(is, rem);
        if (plane0_words_.size() != n_pad_ * num_words_) {
            throw std::runtime_error("Corrupt RaBitQIndex plane0_words size");
        }
        consume(sizeof(uint64_t) + plane0_words_.size_bytes());

        plane0_fastscan_.read_binary(is, rem);
        if (!plane0_fastscan_.empty() &&
            plane0_fastscan_.size() != num_blocks_ * num_groups4_ * 16) {
            throw std::runtime_error("Corrupt RaBitQIndex plane0_fastscan size");
        }
        consume(sizeof(uint64_t) + plane0_fastscan_.size_bytes());

        plane1_ex3_.read_binary(is, rem);
        if (!plane1_ex3_.empty() && plane1_ex3_.size() != n_pad_ * bytes_per_vec_ex_) {
            throw std::runtime_error("Corrupt RaBitQIndex plane1_ex3 size");
        }
        consume(sizeof(uint64_t) + plane1_ex3_.size_bytes());

        plane1_u4_nibbles_.read_binary(is, rem);
        if (plane1_u4_nibbles_.size() != n_pad_ * bytes_per_vec_nibbles_) {
            throw std::runtime_error("Corrupt RaBitQIndex plane1_u4_nibbles size");
        }
        consume(sizeof(uint64_t) + plane1_u4_nibbles_.size_bytes());

        f_add_.read_binary(is, rem);
        if (f_add_.size() != n_pad_) throw std::runtime_error("Corrupt RaBitQIndex f_add size");
        consume(sizeof(uint64_t) + f_add_.size_bytes());

        f_rescale_.read_binary(is, rem);
        if (f_rescale_.size() != n_pad_) throw std::runtime_error("Corrupt RaBitQIndex f_rescale size");
        consume(sizeof(uint64_t) + f_rescale_.size_bytes());

        f_error_base_.read_binary(is, rem);
        if (f_error_base_.size() != n_pad_) throw std::runtime_error("Corrupt RaBitQIndex f_error_base size");
        consume(sizeof(uint64_t) + f_error_base_.size_bytes());

        f_rescale_ex_.read_binary(is, rem);
        if (f_rescale_ex_.size() != n_pad_) throw std::runtime_error("Corrupt RaBitQIndex f_rescale_ex size");
        consume(sizeof(uint64_t) + f_rescale_ex_.size_bytes());

        popcnt_b_.read_binary(is, rem);
        if (popcnt_b_.size() != n_pad_) throw std::runtime_error("Corrupt RaBitQIndex popcnt_b size");

        plane1_u4_residual_.reset();
        f_rescale_n8_.reset();
        has_nested8_ = false;
    }

    template <typename OStream>
    void write_binary_v4(OStream& os) const {
        write_binary(os);
        if (has_nested8_) {
            plane1_u4_residual_.write_binary(os);
            f_rescale_n8_.write_binary(os);
        }
    }

    template <typename IStream>
    void read_binary_v4(IStream& is, bool has_nested8, uint64_t remaining_bytes = UINT64_MAX) {
        const auto pos0 = is.tellg();
        read_binary(is, remaining_bytes);
        has_nested8_ = has_nested8;
        if (has_nested8_) {
            uint64_t rem = remaining_bytes;
            const auto pos1 = is.tellg();
            if (remaining_bytes != UINT64_MAX && pos0 >= 0 && pos1 >= pos0) {
                const uint64_t used = static_cast<uint64_t>(pos1 - pos0);
                rem = (remaining_bytes >= used) ? (remaining_bytes - used) : 0;
            }
            plane1_u4_residual_.read_binary(is, rem);
            if (plane1_u4_residual_.size() != n_pad_ * bytes_per_vec_nibbles_) {
                throw std::runtime_error("Corrupt RaBitQIndex plane1_u4_residual size");
            }
            const uint64_t rbytes = sizeof(uint64_t) + plane1_u4_residual_.size_bytes();
            rem = (rem >= rbytes) ? (rem - rbytes) : 0;

            f_rescale_n8_.read_binary(is, rem);
            if (f_rescale_n8_.size() != n_pad_) {
                throw std::runtime_error("Corrupt RaBitQIndex f_rescale_n8 size");
            }
        }
    }

    struct V5Views {
        size_t dim = 0;
        size_t num_vectors = 0;
        double sum_ip4 = 0.0;
        size_t nonzero_count = 0;
        bool has_nested8 = false;
        RaBitQParams params{};
        const float* centroid = nullptr;
        const uint64_t* plane0_words = nullptr;
        const uint8_t* plane0_fastscan = nullptr;
        size_t plane0_fastscan_count = 0;
        const uint8_t* plane1_ex3 = nullptr;
        size_t plane1_ex3_count = 0;
        const uint8_t* plane1_u4_nibbles = nullptr;
        const uint8_t* plane1_u4_residual = nullptr;
        const float* f_add = nullptr;
        const float* f_rescale = nullptr;
        const float* f_error_base = nullptr;
        const float* f_rescale_ex = nullptr;
        const float* f_rescale_n8 = nullptr;
        const uint16_t* popcnt_b = nullptr;
    };

    void attach_v5_views(const V5Views& v) {
        if (v.dim == 0 || v.dim > (1ULL << 20)) {
            throw std::runtime_error("Corrupt BSTRv500 RaBitQ dim");
        }
        if (v.num_vectors == 0 || v.num_vectors > static_cast<size_t>(0x7FFFFFFFU)) {
            throw std::runtime_error("Corrupt BSTRv500 RaBitQ num_vectors");
        }
        dim_ = v.dim;
        num_vectors_ = v.num_vectors;
        params_ = v.params;
        rotator_.init(dim_, params_.rot_seed);
        d_pad_ = rotator_.d_pad();
        num_words_ = d_pad_ / 64;
        num_groups4_ = d_pad_ / 4;
        bytes_per_vec_ex_ = (d_pad_ / 8) * 3;
        bytes_per_vec_nibbles_ = d_pad_ / 2;
        num_blocks_ = (num_vectors_ + kBlockSize - 1) / kBlockSize;
        n_pad_ = num_blocks_ * kBlockSize;
        sum_ip4_ = v.sum_ip4;
        nonzero_count_ = v.nonzero_count;
        has_nested8_ = v.has_nested8;

        centroid_.attach_view(v.centroid, dim_);
        plane0_words_.attach_view(v.plane0_words, n_pad_ * num_words_);
        if (v.plane0_fastscan != nullptr && v.plane0_fastscan_count > 0) {
            if (v.plane0_fastscan_count != num_blocks_ * num_groups4_ * 16) {
                throw std::runtime_error("Corrupt BSTRv500 plane0_fastscan count");
            }
            plane0_fastscan_.attach_view(v.plane0_fastscan, v.plane0_fastscan_count);
        } else {
            plane0_fastscan_.reset();
        }
        if (v.plane1_ex3 != nullptr && v.plane1_ex3_count > 0) {
            if (v.plane1_ex3_count != n_pad_ * bytes_per_vec_ex_) {
                throw std::runtime_error("Corrupt BSTRv500 plane1_ex3 count");
            }
            plane1_ex3_.attach_view(v.plane1_ex3, v.plane1_ex3_count);
        } else {
            plane1_ex3_.reset();
        }
        plane1_u4_nibbles_.attach_view(v.plane1_u4_nibbles, n_pad_ * bytes_per_vec_nibbles_);
        if (has_nested8_) {
            plane1_u4_residual_.attach_view(v.plane1_u4_residual, n_pad_ * bytes_per_vec_nibbles_);
            f_rescale_n8_.attach_view(v.f_rescale_n8, n_pad_);
        } else {
            plane1_u4_residual_.reset();
            f_rescale_n8_.reset();
        }
        f_add_.attach_view(v.f_add, n_pad_);
        f_rescale_.attach_view(v.f_rescale, n_pad_);
        f_error_base_.attach_view(v.f_error_base, n_pad_);
        f_rescale_ex_.attach_view(v.f_rescale_ex, n_pad_);
        popcnt_b_.attach_view(v.popcnt_b, n_pad_);
    }

    // Build a compacted RaBitQIndex containing only the selected old internal IDs (zero raw FP32 needed).
    void compact_from(const RaBitQIndex& src, const size_t* keep_old_ids, size_t new_n) {
        if (new_n == 0) {
            throw std::invalid_argument("RaBitQIndex::compact_from requires new_n > 0");
        }
        dim_ = src.dim_;
        d_pad_ = src.d_pad_;
        num_vectors_ = new_n;
        num_blocks_ = (new_n + kBlockSize - 1) / kBlockSize;
        n_pad_ = num_blocks_ * kBlockSize;
        num_words_ = src.num_words_;
        num_groups4_ = src.num_groups4_;
        bytes_per_vec_ex_ = src.bytes_per_vec_ex_;
        bytes_per_vec_nibbles_ = src.bytes_per_vec_nibbles_;
        sum_ip4_ = src.sum_ip4_;
        nonzero_count_ = new_n;
        has_nested8_ = src.has_nested8_;
        params_ = src.params_;
        params_.build_fastscan_layout = false;
        params_.build_ex3_layout = false;
        rotator_.init(dim_, params_.rot_seed);

        centroid_.allocate(dim_);
        std::memcpy(centroid_.data(), src.centroid_.data(), dim_ * sizeof(float));
        plane0_words_.allocate(n_pad_ * num_words_);
        plane0_fastscan_.reset();
        plane1_ex3_.reset();
        plane1_u4_nibbles_.allocate(n_pad_ * bytes_per_vec_nibbles_);
        if (has_nested8_) {
            plane1_u4_residual_.allocate(n_pad_ * bytes_per_vec_nibbles_);
            f_rescale_n8_.allocate(n_pad_);
        } else {
            plane1_u4_residual_.reset();
            f_rescale_n8_.reset();
        }
        f_add_.allocate(n_pad_);
        f_rescale_.allocate(n_pad_);
        f_error_base_.allocate(n_pad_);
        f_rescale_ex_.allocate(n_pad_);
        popcnt_b_.allocate(n_pad_);

        for (size_t nid = 0; nid < new_n; ++nid) {
            const size_t oid = keep_old_ids[nid];
            const size_t dst_row = (nid / kBlockSize) * kBlockSize + (nid % kBlockSize);
            const size_t src_row = (oid / kBlockSize) * kBlockSize + (oid % kBlockSize);
            std::memcpy(plane0_words_.data() + dst_row * num_words_,
                        src.plane0_words_.data() + src_row * num_words_,
                        num_words_ * sizeof(uint64_t));
            std::memcpy(plane1_u4_nibbles_.data() + nid * bytes_per_vec_nibbles_,
                        src.plane1_u4_nibbles_.data() + oid * bytes_per_vec_nibbles_,
                        bytes_per_vec_nibbles_);
            if (has_nested8_) {
                std::memcpy(plane1_u4_residual_.data() + nid * bytes_per_vec_nibbles_,
                            src.plane1_u4_residual_.data() + oid * bytes_per_vec_nibbles_,
                            bytes_per_vec_nibbles_);
                f_rescale_n8_[nid] = src.f_rescale_n8_[oid];
            }
            f_add_[nid] = src.f_add_[oid];
            f_rescale_[nid] = src.f_rescale_[oid];
            f_error_base_[nid] = src.f_error_base_[oid];
            f_rescale_ex_[nid] = src.f_rescale_ex_[oid];
            popcnt_b_[nid] = src.popcnt_b_[oid];
        }
    }

    double raw_sum_ip4() const noexcept { return sum_ip4_; }
    size_t raw_nonzero_count() const noexcept { return nonzero_count_; }
    const AlignedBuffer<float>& centroid_buf() const noexcept { return centroid_; }
    const AlignedBuffer<uint64_t>& plane0_words_buf() const noexcept { return plane0_words_; }
    const AlignedBuffer<uint8_t>& plane0_fastscan_buf() const noexcept { return plane0_fastscan_; }
    const AlignedBuffer<uint8_t>& plane1_ex3_buf() const noexcept { return plane1_ex3_; }
    const AlignedBuffer<uint8_t>& plane1_u4_nibbles_buf() const noexcept { return plane1_u4_nibbles_; }
    const AlignedBuffer<uint8_t>& plane1_u4_residual_buf() const noexcept { return plane1_u4_residual_; }
    const AlignedBuffer<float>& f_add_buf() const noexcept { return f_add_; }
    const AlignedBuffer<float>& f_rescale_buf() const noexcept { return f_rescale_; }
    const AlignedBuffer<float>& f_error_base_buf() const noexcept { return f_error_base_; }
    const AlignedBuffer<float>& f_rescale_ex_buf() const noexcept { return f_rescale_ex_; }
    const AlignedBuffer<float>& f_rescale_n8_buf() const noexcept { return f_rescale_n8_; }
    const AlignedBuffer<uint16_t>& popcnt_b_buf() const noexcept { return popcnt_b_; }

private:
    size_t dim_ = 0;
    size_t d_pad_ = 0;
    size_t num_vectors_ = 0;
    size_t n_pad_ = 0;
    size_t num_blocks_ = 0;
    size_t num_words_ = 0;
    size_t num_groups4_ = 0;
    size_t bytes_per_vec_ex_ = 0;
    size_t bytes_per_vec_nibbles_ = 0;
    double sum_ip4_ = 0.0;
    size_t nonzero_count_ = 0;
    bool has_nested8_ = false;
    RaBitQParams params_{};
    FhtKacRotator rotator_{};

    AlignedBuffer<float> centroid_;
    AlignedBuffer<uint64_t> plane0_words_;
    AlignedBuffer<uint8_t> plane0_fastscan_;
    AlignedBuffer<uint8_t> plane1_ex3_;
    AlignedBuffer<uint8_t> plane1_u4_nibbles_;
    AlignedBuffer<uint8_t> plane1_u4_residual_;
    AlignedBuffer<float> f_add_;
    AlignedBuffer<float> f_rescale_;
    AlignedBuffer<float> f_error_base_;
    AlignedBuffer<float> f_rescale_ex_;
    AlignedBuffer<float> f_rescale_n8_;
    AlignedBuffer<uint16_t> popcnt_b_;
};

}  // namespace bitstrata
