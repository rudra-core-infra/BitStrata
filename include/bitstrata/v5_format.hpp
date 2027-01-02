#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "simd_kernels.hpp"

namespace bitstrata {

enum class Metric : uint8_t {
    L2 = 0,
    Cosine = 1,
    IP = 2,
};

inline const char* metric_name(Metric m) noexcept {
    switch (m) {
        case Metric::L2: return "l2";
        case Metric::Cosine: return "cosine";
        case Metric::IP: return "ip";
    }
    return "unknown";
}

inline bool parse_metric_str(const char* s, Metric& out) noexcept {
    if (s == nullptr || s[0] == '\0' || std::strcmp(s, "l2") == 0) {
        out = Metric::L2;
        return true;
    }
    if (std::strcmp(s, "cosine") == 0) {
        out = Metric::Cosine;
        return true;
    }
    if (std::strcmp(s, "ip") == 0) {
        out = Metric::IP;
        return true;
    }
    return false;
}

// Transform a single raw vector (length orig_dim) into internal search space (length internal_dim).
// - L2:     identity
// - Cosine: L2-normalized (norm < 1e-12 -> all zeros, never NaN)
// - IP:     MIPS norm-preserving 1D augmentation [v, sqrt(max(0, M^2 - ||v||^2))] for DB,
//           [q, 0.0f] for query.
inline void transform_vector_to_internal(const float* src, size_t orig_dim,
                                         Metric metric, float mips_max_norm,
                                         bool is_query, float* dst) noexcept {
    if (metric == Metric::L2) {
        std::memcpy(dst, src, orig_dim * sizeof(float));
        return;
    }
    if (metric == Metric::Cosine) {
        double norm_sq = 0.0;
        for (size_t d = 0; d < orig_dim; ++d) {
            const double v = static_cast<double>(src[d]);
            norm_sq += v * v;
        }
        const float norm = static_cast<float>(std::sqrt(norm_sq));
        if (!std::isfinite(norm) || norm < 1e-12f) {
            std::memset(dst, 0, orig_dim * sizeof(float));
        } else {
            const float inv = 1.0f / norm;
            for (size_t d = 0; d < orig_dim; ++d) {
                dst[d] = src[d] * inv;
            }
        }
        return;
    }
    // Metric::IP (MIPS)
    std::memcpy(dst, src, orig_dim * sizeof(float));
    if (is_query) {
        dst[orig_dim] = 0.0f;
    } else {
        double norm_sq = 0.0;
        for (size_t d = 0; d < orig_dim; ++d) {
            const double v = static_cast<double>(src[d]);
            norm_sq += v * v;
        }
        const double m_sq = static_cast<double>(mips_max_norm) * static_cast<double>(mips_max_norm);
        const double rem = std::max(0.0, m_sq - norm_sq);
        dst[orig_dim] = static_cast<float>(std::sqrt(rem));
    }
}

inline float compute_mips_max_norm(const float* base_f32, size_t n, size_t orig_dim) noexcept {
    double max_norm_sq = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const float* v = base_f32 + i * orig_dim;
        double norm_sq = 0.0;
        for (size_t d = 0; d < orig_dim; ++d) {
            const double x = static_cast<double>(v[d]);
            norm_sq += x * x;
        }
        if (norm_sq > max_norm_sq) {
            max_norm_sq = norm_sq;
        }
    }
    const float max_n = static_cast<float>(std::sqrt(max_norm_sq));
    if (!std::isfinite(max_n) || max_n < 1e-12f) {
        return 1.0f;
    }
    return max_n * 1.05f;  // 5% headroom for dynamic inserts without re-augmenting
}

inline float compute_vec_norm(const float* v, size_t dim) noexcept {
    double norm_sq = 0.0;
    for (size_t d = 0; d < dim; ++d) {
        const double x = static_cast<double>(v[d]);
        norm_sq += x * x;
    }
    return static_cast<float>(std::sqrt(norm_sq));
}

inline float compute_vec_norm_sq(const float* v, size_t dim) noexcept {
    double norm_sq = 0.0;
    for (size_t d = 0; d < dim; ++d) {
        const double x = static_cast<double>(v[d]);
        norm_sq += x * x;
    }
    return static_cast<float>(norm_sq);
}

// Convert approximate internal L2^2 distance to public metric distance (lower = closer).
inline float internal_l2_to_metric_dist(float d2_internal, Metric metric,
                                        float query_norm_sq, float mips_max_norm) noexcept {
    if (metric == Metric::L2) {
        return d2_internal;
    }
    if (metric == Metric::Cosine) {
        return std::clamp(0.5f * d2_internal, 0.0f, 2.0f);
    }
    // Metric::IP: ||q_aug - v_aug||^2 = ||q||^2 + M^2 - 2<q,v> => -<q,v> = 0.5 * (d2 - ||q||^2 - M^2)
    return 0.5f * (d2_internal - query_norm_sq - mips_max_norm * mips_max_norm);
}

// Compute exact distance between a raw query (orig_dim) and a raw DB vector (orig_dim).
inline float exact_metric_dist_from_raw(const float* q_orig, const float* q_norm_opt,
                                        float q_is_zero, const float* v_orig,
                                        size_t orig_dim, Metric metric) noexcept {
    if (metric == Metric::L2) {
        float sum = 0.0f;
        for (size_t d = 0; d < orig_dim; ++d) {
            const float diff = v_orig[d] - q_orig[d];
            sum += diff * diff;
        }
        return sum;
    }
    if (metric == Metric::Cosine) {
        if (q_is_zero != 0.0f) {
            return 1.0f;
        }
        const float v_norm = compute_vec_norm(v_orig, orig_dim);
        if (!std::isfinite(v_norm) || v_norm < 1e-12f) {
            return 1.0f;
        }
        const float ip = dot_f32_simd(v_orig, q_norm_opt, orig_dim) / v_norm;
        return std::clamp(1.0f - ip, 0.0f, 2.0f);
    }
    // Metric::IP: lower = closer => -dot(q, v)
    return -dot_f32_simd(v_orig, q_orig, orig_dim);
}

// Exact BSTRv500 128-byte aligned file header & 32-byte section descriptors.
enum V5SectionId : uint32_t {
    kSecCodecMeta        = 1,
    kSecExtIds           = 2,
    kSecExtToInt         = 3,
    kSecCentroid         = 4,
    kSecPlane0Words      = 5,
    kSecPlane0FastScan   = 6,
    kSecPlane1Ex3        = 7,
    kSecPlane1U4Nibbles  = 8,
    kSecPlane1U4Residual = 9,
    kSecFAdd             = 10,
    kSecFRescale         = 11,
    kSecFErrorBase       = 12,
    kSecFRescaleEx       = 13,
    kSecFRescaleN8       = 14,
    kSecPopcntB          = 15,
    kSecCsrOffsets       = 16,
    kSecCsrDegrees       = 17,
    kSecCsrArena         = 18,
    kSecHubSlot          = 19,
    kSecHubMeta          = 20,
    kSecHubFastScan      = 21,
    kSecHubWords         = 22,
    kSecTombstones       = 23,
    kSecRawFp32          = 24,
    kSecFastScanOffsets  = 25,
    kSecFastScanBlocks   = 26,
    kSecDocOffsets       = 27,
};

enum V5Flags : uint32_t {
    kV5FlagNested8         = 1U << 0,
    kV5FlagTurboSlice      = 1U << 1,
    kV5FlagHasDeletes      = 1U << 2,
    kV5FlagFastScan        = 1U << 3,
    kV5FlagEx3             = 1U << 4,
    kV5FlagReordered       = 1U << 5,
    kV5FlagHasRawFp32      = 1U << 6,
    kV6FlagInlineFastScan  = 1U << 7,
    kV6FlagDocOffsets      = 1U << 8,
};

inline constexpr uint16_t kFormatVersionV600 = 60U;

struct alignas(8) FileHeaderV500 {
    char magic[8]{};
    uint16_t version = 50U;
    uint8_t metric = 0U;
    uint8_t builder = 0U;
    uint32_t orig_dim = 0U;
    uint32_t internal_dim = 0U;
    uint32_t d_pad = 0U;
    uint32_t ep = 0U;
    uint32_t hub_kernel = 0U;
    uint32_t effective_R = 32U;
    uint32_t d_prefix = 0U;
    uint32_t flags = 0U;
    uint32_t section_count = 0U;
    uint64_t num_vectors = 0U;
    uint64_t num_hubs = 0U;
    uint64_t live_count = 0U;
    uint64_t next_ext_id = 0U;
    uint64_t csr_raw_adj_bytes = 0U;
    double build_seconds = 0.0;
    float mips_max_norm = 0.0f;
    float hub_ratio = 0.15f;
    float alpha_pass1 = 1.0f;
    float alpha_pass2 = 1.2f;
    uint32_t L_build = 100U;
    uint32_t seed = 42U;
    uint32_t polish_l = 0U;
    uint32_t payload_fnv32 = 0U;
};

static_assert(sizeof(FileHeaderV500) == 128, "FileHeaderV500 must be exactly 128 bytes");

inline uint32_t fnv1a_32_update(uint32_t h, const void* data, size_t bytes) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < bytes; ++i) {
        h ^= static_cast<uint32_t>(p[i]);
        h *= 16777619U;
    }
    return h;
}

struct alignas(8) SectionDescV500 {
    uint32_t id = 0U;
    uint32_t reserved = 0U;
    uint64_t offset = 0U;
    uint64_t count = 0U;
    uint64_t bytes = 0U;
};

static_assert(sizeof(SectionDescV500) == 32, "SectionDescV500 must be exactly 32 bytes");

struct alignas(8) CodecMetaV500 {
    double sum_ip4 = 0.0;
    uint64_t nonzero_count = 0U;
    uint64_t quant_seed = 0xA5A55A5AF00DBABEU;
    uint32_t rot_seed = 0x51A7F329U;
    float eps_data = 1.9f;
    float eps_query = 2.5f;
    uint32_t use_optimal_clipping = 1U;
    uint64_t reserved[3]{};
};

static_assert(sizeof(CodecMetaV500) == 64, "CodecMetaV500 must be exactly 64 bytes");

}  // namespace bitstrata
