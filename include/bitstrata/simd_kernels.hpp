#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(BITSTRATA_RUNTIME_DISPATCH) && !defined(BITSTRATA_FORCE_SCALAR) && \
    (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#define BITSTRATA_USE_RUNTIME_DISPATCH 1
#endif

#if defined(BITSTRATA_USE_RUNTIME_DISPATCH) || \
    defined(__AVX512F__) || defined(__AVX512BW__) || defined(__AVX512VL__) || \
    defined(__AVX512VPOPCNTDQ__) || defined(__AVX512VNNI__) || defined(__AVX2__)
#include <immintrin.h>
#endif

#if defined(__aarch64__) && !defined(BITSTRATA_FORCE_SCALAR)
#include <arm_neon.h>
#if defined(__linux__) && defined(__ARM_FEATURE_DOTPROD)
#define BITSTRATA_HAS_NEON_DOTPROD 1
#elif defined(__ARM_FEATURE_DOTPROD)
#define BITSTRATA_HAS_NEON_DOTPROD 1
#endif
#define BITSTRATA_HAS_NEON 1
#endif

namespace bitstrata {

enum class RuntimeSimdLevel : uint8_t {
    Scalar = 0,
    Avx2Fma = 1,
    Avx512Vpopcnt = 2,
    Avx512Vnni = 3,
    Neon = 4,
    NeonDotProd = 5,
};

inline RuntimeSimdLevel detect_runtime_simd() noexcept {
#if defined(BITSTRATA_FORCE_SCALAR)
    return RuntimeSimdLevel::Scalar;
#elif defined(BITSTRATA_USE_RUNTIME_DISPATCH)
    static const RuntimeSimdLevel kLevel = []() noexcept -> RuntimeSimdLevel {
#if defined(__GNUC__) && !defined(__clang__)
        __builtin_cpu_init();
#endif
        const bool has_f = (__builtin_cpu_supports("avx512f") != 0);
        const bool has_bw = (__builtin_cpu_supports("avx512bw") != 0);
        const bool has_vl = (__builtin_cpu_supports("avx512vl") != 0);
        const bool has_vpop = (__builtin_cpu_supports("avx512vpopcntdq") != 0);
        const bool has_vnni = (__builtin_cpu_supports("avx512vnni") != 0);
        if (has_f && has_bw && has_vl && has_vpop && has_vnni) {
            return RuntimeSimdLevel::Avx512Vnni;
        }
        if (has_f && has_bw && has_vl && has_vpop) {
            return RuntimeSimdLevel::Avx512Vpopcnt;
        }
        if ((__builtin_cpu_supports("avx2") != 0) &&
            (__builtin_cpu_supports("fma") != 0) &&
            (__builtin_cpu_supports("popcnt") != 0)) {
            return RuntimeSimdLevel::Avx2Fma;
        }
        return RuntimeSimdLevel::Scalar;
    }();
    return kLevel;
#elif defined(__AVX512VNNI__) && defined(__AVX512VPOPCNTDQ__) && \
    defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
    return RuntimeSimdLevel::Avx512Vnni;
#elif defined(__AVX512VPOPCNTDQ__) && defined(__AVX512F__) && \
    defined(__AVX512BW__) && defined(__AVX512VL__)
    return RuntimeSimdLevel::Avx512Vpopcnt;
#elif defined(__AVX2__)
    return RuntimeSimdLevel::Avx2Fma;
#elif defined(BITSTRATA_HAS_NEON_DOTPROD)
    return RuntimeSimdLevel::NeonDotProd;
#elif defined(BITSTRATA_HAS_NEON)
    return RuntimeSimdLevel::Neon;
#else
    return RuntimeSimdLevel::Scalar;
#endif
}

inline const char* active_simd_name() noexcept {
    switch (detect_runtime_simd()) {
        case RuntimeSimdLevel::Avx512Vnni: return "avx512_vnni";
        case RuntimeSimdLevel::Avx512Vpopcnt: return "avx512_vpopcnt";
        case RuntimeSimdLevel::Avx2Fma: return "avx2_fma";
        case RuntimeSimdLevel::NeonDotProd: return "neon_dotprod";
        case RuntimeSimdLevel::Neon: return "neon";
        case RuntimeSimdLevel::Scalar: return "scalar";
    }
    return "scalar";
}

enum class KernelKind : uint8_t {
    Scalar = 0,
    Split256 = 1,
    Vpopcnt = 2,
    Auto = 3,
};

inline KernelKind resolve_kernel(KernelKind k, size_t d_pad) noexcept {
    if (k == KernelKind::Auto) {
        return (d_pad <= 256) ? KernelKind::Split256 : KernelKind::Vpopcnt;
    }
    return k;
}

inline const char* kernel_name(KernelKind k) noexcept {
    switch (k) {
        case KernelKind::Scalar: return "scalar";
        case KernelKind::Split256: return "split256";
        case KernelKind::Vpopcnt: return "vpopcnt";
        case KernelKind::Auto: return "auto";
    }
    return "unknown";
}

#if defined(BITSTRATA_USE_RUNTIME_DISPATCH)
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wuninitialized"
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif
__attribute__((target("avx512f")))
inline float dot_f32_avx512f(const float* a, const float* b, size_t dim) noexcept {
    const size_t vec_end = dim & ~size_t{31};
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    for (size_t i = 0; i < vec_end; i += 32) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc0);
        acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16), acc1);
    }
    float sum = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
    for (size_t j = vec_end; j < dim; ++j) sum += a[j] * b[j];
    return sum;
}
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

__attribute__((target("avx2,fma")))
inline float dot_f32_avx2(const float* a, const float* b, size_t dim) noexcept {
    const size_t vec_end = dim & ~size_t{15};
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    for (size_t i = 0; i < vec_end; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
    }
    const __m256 s256 = _mm256_add_ps(acc0, acc1);
    const __m128 s128 = _mm_add_ps(_mm256_castps256_ps128(s256),
                                   _mm256_extractf128_ps(s256, 1));
    const __m128 shuf = _mm_movehdup_ps(s128);
    const __m128 sums = _mm_add_ps(s128, shuf);
    const __m128 shuf2 = _mm_movehl_ps(sums, sums);
    float sum = _mm_cvtss_f32(_mm_add_ss(sums, shuf2));
    for (size_t j = vec_end; j < dim; ++j) sum += a[j] * b[j];
    return sum;
}
#endif

inline float dot_f32_simd(const float* a, const float* b, size_t dim) noexcept {
#if defined(BITSTRATA_USE_RUNTIME_DISPATCH)
    const RuntimeSimdLevel lvl = detect_runtime_simd();
    if (lvl >= RuntimeSimdLevel::Avx512Vpopcnt) {
        return dot_f32_avx512f(a, b, dim);
    }
    if (lvl == RuntimeSimdLevel::Avx2Fma) {
        return dot_f32_avx2(a, b, dim);
    }
    float sum = 0.0f;
    for (size_t i = 0; i < dim; ++i) sum += a[i] * b[i];
    return sum;
#else
    size_t i = 0;
#if defined(__AVX512F__)
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    for (; i + 32 <= dim; i += 32) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc0);
        acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16), acc1);
    }
    float sum = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
#elif defined(__AVX2__)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    for (; i + 16 <= dim; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
    }
    const __m256 s256 = _mm256_add_ps(acc0, acc1);
    const __m128 s128 = _mm_add_ps(_mm256_castps256_ps128(s256),
                                   _mm256_extractf128_ps(s256, 1));
    const __m128 shuf = _mm_movehdup_ps(s128);
    const __m128 sums = _mm_add_ps(s128, shuf);
    const __m128 shuf2 = _mm_movehl_ps(sums, sums);
    float sum = _mm_cvtss_f32(_mm_add_ss(sums, shuf2));
#elif defined(BITSTRATA_HAS_NEON)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    for (; i + 8 <= dim; i += 8) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    }
    float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
#else
    float sum = 0.0f;
#endif
    for (; i < dim; ++i) sum += a[i] * b[i];
    return sum;
#endif
}

// Decompose quantized query q_u[0..d_pad-1] into B_q bit-planes of uint64_t words.
// out_planes layout: [b * num_words + w] for b in [0, b_q), w in [0, num_words).
inline void build_query_bitplanes(const uint8_t* q_u, size_t d_pad, uint32_t b_q,
                                  uint64_t* out_planes) noexcept {
    const size_t num_words = d_pad / 64;
    std::memset(out_planes, 0, static_cast<size_t>(b_q) * num_words * sizeof(uint64_t));
    for (size_t i = 0; i < d_pad; ++i) {
        const uint32_t val = q_u[i];
        const size_t w = i >> 6;
        const uint64_t bit_mask = uint64_t{1} << (i & 63);
        for (uint32_t b = 0; b < b_q; ++b) {
            if ((val >> b) & 1U) {
                out_planes[static_cast<size_t>(b) * num_words + w] |= bit_mask;
            }
        }
    }
}

// Build 16-entry uint8_t FastScan LUT per 4-dim group:
// lut[g * 16 + mask4] = sum_{k=0..3} ((mask4 >> k) & 1) * q_u[4*g + k].
// Overflow proof: max(q_u) <= 15 for B_q <= 4 => max entry = 4 * 15 = 60 <= 255.
inline void build_fastscan_lut(const uint8_t* q_u, size_t d_pad, uint8_t* out_lut) noexcept {
    const size_t num_groups = d_pad / 4;
    for (size_t g = 0; g < num_groups; ++g) {
        const uint8_t q0 = q_u[g * 4 + 0];
        const uint8_t q1 = q_u[g * 4 + 1];
        const uint8_t q2 = q_u[g * 4 + 2];
        const uint8_t q3 = q_u[g * 4 + 3];
        uint8_t* row = out_lut + g * 16;
        row[0]  = 0;
        row[1]  = q0;
        row[2]  = q1;
        row[3]  = static_cast<uint8_t>(q0 + q1);
        row[4]  = q2;
        row[5]  = static_cast<uint8_t>(q0 + q2);
        row[6]  = static_cast<uint8_t>(q1 + q2);
        row[7]  = static_cast<uint8_t>(q0 + q1 + q2);
        row[8]  = q3;
        row[9]  = static_cast<uint8_t>(q0 + q3);
        row[10] = static_cast<uint8_t>(q1 + q3);
        row[11] = static_cast<uint8_t>(q0 + q1 + q3);
        row[12] = static_cast<uint8_t>(q2 + q3);
        row[13] = static_cast<uint8_t>(q0 + q2 + q3);
        row[14] = static_cast<uint8_t>(q1 + q2 + q3);
        row[15] = static_cast<uint8_t>(q0 + q1 + q2 + q3);
    }
}

// Kernel 1: Exact scalar reference over a 32-vector block.
inline void scan_block32_scalar(const uint64_t* code_words, size_t num_words,
                                const uint8_t* q_u, int32_t out_s_int[32]) noexcept {
    for (size_t j = 0; j < 32; ++j) {
        const uint64_t* vec_w = code_words + j * num_words;
        int32_t acc = 0;
        for (size_t w = 0; w < num_words; ++w) {
            const uint64_t word = vec_w[w];
            const size_t base = w * 64;
            for (size_t b = 0; b < 64; ++b) {
                if ((word >> b) & uint64_t{1}) {
                    acc += static_cast<int32_t>(q_u[base + b]);
                }
            }
        }
        out_s_int[j] = acc;
    }
}

// Kernel 2: Bit-plane VPOPCNT (AVX-512VPOPCNTDQ native / 4x-unrolled 64-bit POPCNT fallback).
// Exact algebraic identity: S_int(j) = sum_{b=0..B_q-1} (popcnt(code_words[j] & q_plane[b]) << b).
#if defined(BITSTRATA_USE_RUNTIME_DISPATCH)
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wuninitialized"
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vpopcntdq")))
inline void scan_block32_vpopcnt_avx512(const uint64_t* code_words, size_t num_words,
                                        const uint64_t* q_planes, uint32_t b_q,
                                        int32_t out_s_int[32]) noexcept {
    for (size_t j = 0; j < 32; j += 4) {
        const uint64_t* v0 = code_words + (j + 0) * num_words;
        const uint64_t* v1 = code_words + (j + 1) * num_words;
        const uint64_t* v2 = code_words + (j + 2) * num_words;
        const uint64_t* v3 = code_words + (j + 3) * num_words;
        int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        for (uint32_t b = 0; b < b_q; ++b) {
            const uint64_t* qp = q_planes + static_cast<size_t>(b) * num_words;
            __m512i acc0 = _mm512_setzero_si512();
            __m512i acc1 = _mm512_setzero_si512();
            __m512i acc2 = _mm512_setzero_si512();
            __m512i acc3 = _mm512_setzero_si512();
            size_t w = 0;
            for (; w + 8 <= num_words; w += 8) {
                const __m512i qv = _mm512_loadu_si512(qp + w);
                acc0 = _mm512_add_epi64(acc0, _mm512_popcnt_epi64(_mm512_and_si512(_mm512_loadu_si512(v0 + w), qv)));
                acc1 = _mm512_add_epi64(acc1, _mm512_popcnt_epi64(_mm512_and_si512(_mm512_loadu_si512(v1 + w), qv)));
                acc2 = _mm512_add_epi64(acc2, _mm512_popcnt_epi64(_mm512_and_si512(_mm512_loadu_si512(v2 + w), qv)));
                acc3 = _mm512_add_epi64(acc3, _mm512_popcnt_epi64(_mm512_and_si512(_mm512_loadu_si512(v3 + w), qv)));
            }
            uint64_t c0 = static_cast<uint64_t>(_mm512_reduce_add_epi64(acc0));
            uint64_t c1 = static_cast<uint64_t>(_mm512_reduce_add_epi64(acc1));
            uint64_t c2 = static_cast<uint64_t>(_mm512_reduce_add_epi64(acc2));
            uint64_t c3 = static_cast<uint64_t>(_mm512_reduce_add_epi64(acc3));
            for (; w < num_words; ++w) {
                const uint64_t qw = qp[w];
                c0 += static_cast<uint64_t>(__builtin_popcountll(v0[w] & qw));
                c1 += static_cast<uint64_t>(__builtin_popcountll(v1[w] & qw));
                c2 += static_cast<uint64_t>(__builtin_popcountll(v2[w] & qw));
                c3 += static_cast<uint64_t>(__builtin_popcountll(v3[w] & qw));
            }
            s0 += static_cast<int32_t>(c0 << b);
            s1 += static_cast<int32_t>(c1 << b);
            s2 += static_cast<int32_t>(c2 << b);
            s3 += static_cast<int32_t>(c3 << b);
        }
        out_s_int[j + 0] = s0;
        out_s_int[j + 1] = s1;
        out_s_int[j + 2] = s2;
        out_s_int[j + 3] = s3;
    }
}
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

__attribute__((target("popcnt")))
inline void scan_block32_vpopcnt_popcnt(const uint64_t* code_words, size_t num_words,
                                        const uint64_t* q_planes, uint32_t b_q,
                                        int32_t out_s_int[32]) noexcept {
    for (size_t j = 0; j < 32; j += 4) {
        const uint64_t* v0 = code_words + (j + 0) * num_words;
        const uint64_t* v1 = code_words + (j + 1) * num_words;
        const uint64_t* v2 = code_words + (j + 2) * num_words;
        const uint64_t* v3 = code_words + (j + 3) * num_words;
        int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        for (uint32_t b = 0; b < b_q; ++b) {
            const uint64_t* qp = q_planes + static_cast<size_t>(b) * num_words;
            uint64_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;
            size_t w = 0;
            for (; w + 4 <= num_words; w += 4) {
                const uint64_t qw0 = qp[w + 0], qw1 = qp[w + 1], qw2 = qp[w + 2], qw3 = qp[w + 3];
                c0 += static_cast<uint64_t>(__builtin_popcountll(v0[w + 0] & qw0)) +
                      static_cast<uint64_t>(__builtin_popcountll(v0[w + 1] & qw1)) +
                      static_cast<uint64_t>(__builtin_popcountll(v0[w + 2] & qw2)) +
                      static_cast<uint64_t>(__builtin_popcountll(v0[w + 3] & qw3));
                c1 += static_cast<uint64_t>(__builtin_popcountll(v1[w + 0] & qw0)) +
                      static_cast<uint64_t>(__builtin_popcountll(v1[w + 1] & qw1)) +
                      static_cast<uint64_t>(__builtin_popcountll(v1[w + 2] & qw2)) +
                      static_cast<uint64_t>(__builtin_popcountll(v1[w + 3] & qw3));
                c2 += static_cast<uint64_t>(__builtin_popcountll(v2[w + 0] & qw0)) +
                      static_cast<uint64_t>(__builtin_popcountll(v2[w + 1] & qw1)) +
                      static_cast<uint64_t>(__builtin_popcountll(v2[w + 2] & qw2)) +
                      static_cast<uint64_t>(__builtin_popcountll(v2[w + 3] & qw3));
                c3 += static_cast<uint64_t>(__builtin_popcountll(v3[w + 0] & qw0)) +
                      static_cast<uint64_t>(__builtin_popcountll(v3[w + 1] & qw1)) +
                      static_cast<uint64_t>(__builtin_popcountll(v3[w + 2] & qw2)) +
                      static_cast<uint64_t>(__builtin_popcountll(v3[w + 3] & qw3));
            }
            for (; w < num_words; ++w) {
                const uint64_t qw = qp[w];
                c0 += static_cast<uint64_t>(__builtin_popcountll(v0[w] & qw));
                c1 += static_cast<uint64_t>(__builtin_popcountll(v1[w] & qw));
                c2 += static_cast<uint64_t>(__builtin_popcountll(v2[w] & qw));
                c3 += static_cast<uint64_t>(__builtin_popcountll(v3[w] & qw));
            }
            s0 += static_cast<int32_t>(c0 << b);
            s1 += static_cast<int32_t>(c1 << b);
            s2 += static_cast<int32_t>(c2 << b);
            s3 += static_cast<int32_t>(c3 << b);
        }
        out_s_int[j + 0] = s0;
        out_s_int[j + 1] = s1;
        out_s_int[j + 2] = s2;
        out_s_int[j + 3] = s3;
    }
}
#endif

inline void scan_block32_avx512_vpopcnt(const uint64_t* code_words, size_t num_words,
                                        const uint64_t* q_planes, uint32_t b_q,
                                        int32_t out_s_int[32]) noexcept {
#if defined(BITSTRATA_USE_RUNTIME_DISPATCH)
    if (detect_runtime_simd() >= RuntimeSimdLevel::Avx512Vpopcnt) {
        scan_block32_vpopcnt_avx512(code_words, num_words, q_planes, b_q, out_s_int);
        return;
    }
    if (detect_runtime_simd() >= RuntimeSimdLevel::Avx2Fma) {
        scan_block32_vpopcnt_popcnt(code_words, num_words, q_planes, b_q, out_s_int);
        return;
    }
#endif
#if defined(__AVX512VPOPCNTDQ__) && defined(__AVX512F__)
    for (size_t j = 0; j < 32; j += 4) {
        const uint64_t* v0 = code_words + (j + 0) * num_words;
        const uint64_t* v1 = code_words + (j + 1) * num_words;
        const uint64_t* v2 = code_words + (j + 2) * num_words;
        const uint64_t* v3 = code_words + (j + 3) * num_words;

        int32_t s0 = 0;
        int32_t s1 = 0;
        int32_t s2 = 0;
        int32_t s3 = 0;

        for (uint32_t b = 0; b < b_q; ++b) {
            const uint64_t* qp = q_planes + static_cast<size_t>(b) * num_words;
            __m512i acc0 = _mm512_setzero_si512();
            __m512i acc1 = _mm512_setzero_si512();
            __m512i acc2 = _mm512_setzero_si512();
            __m512i acc3 = _mm512_setzero_si512();

            size_t w = 0;
            for (; w + 8 <= num_words; w += 8) {
                const __m512i qv = _mm512_loadu_si512(qp + w);
                acc0 = _mm512_add_epi64(acc0, _mm512_popcnt_epi64(
                    _mm512_and_si512(_mm512_loadu_si512(v0 + w), qv)));
                acc1 = _mm512_add_epi64(acc1, _mm512_popcnt_epi64(
                    _mm512_and_si512(_mm512_loadu_si512(v1 + w), qv)));
                acc2 = _mm512_add_epi64(acc2, _mm512_popcnt_epi64(
                    _mm512_and_si512(_mm512_loadu_si512(v2 + w), qv)));
                acc3 = _mm512_add_epi64(acc3, _mm512_popcnt_epi64(
                    _mm512_and_si512(_mm512_loadu_si512(v3 + w), qv)));
            }

            uint64_t c0 = static_cast<uint64_t>(_mm512_reduce_add_epi64(acc0));
            uint64_t c1 = static_cast<uint64_t>(_mm512_reduce_add_epi64(acc1));
            uint64_t c2 = static_cast<uint64_t>(_mm512_reduce_add_epi64(acc2));
            uint64_t c3 = static_cast<uint64_t>(_mm512_reduce_add_epi64(acc3));

            for (; w < num_words; ++w) {
                const uint64_t qw = qp[w];
                c0 += static_cast<uint64_t>(__builtin_popcountll(v0[w] & qw));
                c1 += static_cast<uint64_t>(__builtin_popcountll(v1[w] & qw));
                c2 += static_cast<uint64_t>(__builtin_popcountll(v2[w] & qw));
                c3 += static_cast<uint64_t>(__builtin_popcountll(v3[w] & qw));
            }

            s0 += static_cast<int32_t>(c0 << b);
            s1 += static_cast<int32_t>(c1 << b);
            s2 += static_cast<int32_t>(c2 << b);
            s3 += static_cast<int32_t>(c3 << b);
        }

        out_s_int[j + 0] = s0;
        out_s_int[j + 1] = s1;
        out_s_int[j + 2] = s2;
        out_s_int[j + 3] = s3;
    }
#elif defined(BITSTRATA_HAS_NEON)
    for (size_t j = 0; j < 32; j += 4) {
        const uint64_t* v0 = code_words + (j + 0) * num_words;
        const uint64_t* v1 = code_words + (j + 1) * num_words;
        const uint64_t* v2 = code_words + (j + 2) * num_words;
        const uint64_t* v3 = code_words + (j + 3) * num_words;
        int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        for (uint32_t b = 0; b < b_q; ++b) {
            const uint64_t* qp = q_planes + static_cast<size_t>(b) * num_words;
            uint32x4_t a0 = vdupq_n_u32(0), a1 = vdupq_n_u32(0);
            uint32x4_t a2 = vdupq_n_u32(0), a3 = vdupq_n_u32(0);
            size_t w = 0;
            for (; w + 2 <= num_words; w += 2) {
                const uint8x16_t qv = vreinterpretq_u8_u64(vld1q_u64(qp + w));
                a0 = vpadalq_u16(a0, vpaddlq_u8(vcntq_u8(vandq_u8(vreinterpretq_u8_u64(vld1q_u64(v0 + w)), qv))));
                a1 = vpadalq_u16(a1, vpaddlq_u8(vcntq_u8(vandq_u8(vreinterpretq_u8_u64(vld1q_u64(v1 + w)), qv))));
                a2 = vpadalq_u16(a2, vpaddlq_u8(vcntq_u8(vandq_u8(vreinterpretq_u8_u64(vld1q_u64(v2 + w)), qv))));
                a3 = vpadalq_u16(a3, vpaddlq_u8(vcntq_u8(vandq_u8(vreinterpretq_u8_u64(vld1q_u64(v3 + w)), qv))));
            }
            uint64_t c0 = vaddvq_u32(a0), c1 = vaddvq_u32(a1);
            uint64_t c2 = vaddvq_u32(a2), c3 = vaddvq_u32(a3);
            for (; w < num_words; ++w) {
                const uint64_t qw = qp[w];
                c0 += static_cast<uint64_t>(__builtin_popcountll(v0[w] & qw));
                c1 += static_cast<uint64_t>(__builtin_popcountll(v1[w] & qw));
                c2 += static_cast<uint64_t>(__builtin_popcountll(v2[w] & qw));
                c3 += static_cast<uint64_t>(__builtin_popcountll(v3[w] & qw));
            }
            s0 += static_cast<int32_t>(c0 << b);
            s1 += static_cast<int32_t>(c1 << b);
            s2 += static_cast<int32_t>(c2 << b);
            s3 += static_cast<int32_t>(c3 << b);
        }
        out_s_int[j + 0] = s0;
        out_s_int[j + 1] = s1;
        out_s_int[j + 2] = s2;
        out_s_int[j + 3] = s3;
    }
#else
    for (size_t j = 0; j < 32; j += 4) {
        const uint64_t* v0 = code_words + (j + 0) * num_words;
        const uint64_t* v1 = code_words + (j + 1) * num_words;
        const uint64_t* v2 = code_words + (j + 2) * num_words;
        const uint64_t* v3 = code_words + (j + 3) * num_words;

        int32_t s0 = 0;
        int32_t s1 = 0;
        int32_t s2 = 0;
        int32_t s3 = 0;

        for (uint32_t b = 0; b < b_q; ++b) {
            const uint64_t* qp = q_planes + static_cast<size_t>(b) * num_words;
            uint64_t c0 = 0;
            uint64_t c1 = 0;
            uint64_t c2 = 0;
            uint64_t c3 = 0;

            size_t w = 0;
            for (; w + 4 <= num_words; w += 4) {
                const uint64_t qw0 = qp[w + 0];
                const uint64_t qw1 = qp[w + 1];
                const uint64_t qw2 = qp[w + 2];
                const uint64_t qw3 = qp[w + 3];

                c0 += static_cast<uint64_t>(__builtin_popcountll(v0[w + 0] & qw0)) +
                      static_cast<uint64_t>(__builtin_popcountll(v0[w + 1] & qw1)) +
                      static_cast<uint64_t>(__builtin_popcountll(v0[w + 2] & qw2)) +
                      static_cast<uint64_t>(__builtin_popcountll(v0[w + 3] & qw3));
                c1 += static_cast<uint64_t>(__builtin_popcountll(v1[w + 0] & qw0)) +
                      static_cast<uint64_t>(__builtin_popcountll(v1[w + 1] & qw1)) +
                      static_cast<uint64_t>(__builtin_popcountll(v1[w + 2] & qw2)) +
                      static_cast<uint64_t>(__builtin_popcountll(v1[w + 3] & qw3));
                c2 += static_cast<uint64_t>(__builtin_popcountll(v2[w + 0] & qw0)) +
                      static_cast<uint64_t>(__builtin_popcountll(v2[w + 1] & qw1)) +
                      static_cast<uint64_t>(__builtin_popcountll(v2[w + 2] & qw2)) +
                      static_cast<uint64_t>(__builtin_popcountll(v2[w + 3] & qw3));
                c3 += static_cast<uint64_t>(__builtin_popcountll(v3[w + 0] & qw0)) +
                      static_cast<uint64_t>(__builtin_popcountll(v3[w + 1] & qw1)) +
                      static_cast<uint64_t>(__builtin_popcountll(v3[w + 2] & qw2)) +
                      static_cast<uint64_t>(__builtin_popcountll(v3[w + 3] & qw3));
            }
            for (; w < num_words; ++w) {
                const uint64_t qw = qp[w];
                c0 += static_cast<uint64_t>(__builtin_popcountll(v0[w] & qw));
                c1 += static_cast<uint64_t>(__builtin_popcountll(v1[w] & qw));
                c2 += static_cast<uint64_t>(__builtin_popcountll(v2[w] & qw));
                c3 += static_cast<uint64_t>(__builtin_popcountll(v3[w] & qw));
            }

            s0 += static_cast<int32_t>(c0 << b);
            s1 += static_cast<int32_t>(c1 << b);
            s2 += static_cast<int32_t>(c2 << b);
            s3 += static_cast<int32_t>(c3 << b);
        }

        out_s_int[j + 0] = s0;
        out_s_int[j + 1] = s1;
        out_s_int[j + 2] = s2;
        out_s_int[j + 3] = s3;
    }
#endif
}

// Kernel 3: Zen-4 Dual-Pumped 256-bit FastScan LUT (strictly YMM registers, zero ZMM spills).
// Accumulates into uint16_t in chunks of up to 64 groups (max 64 * 60 = 3840 << 65535),
// widening cleanly to int32_t for arbitrary D_pad with zero overflow risk.
#if defined(BITSTRATA_USE_RUNTIME_DISPATCH)
__attribute__((target("avx2,fma,popcnt")))
inline void scan_block32_split256_avx2(const uint8_t* packed_nibbles, size_t num_groups4,
                                       const uint8_t* lut, int32_t out_s_int[32]) noexcept {
    std::memset(out_s_int, 0, 32 * sizeof(int32_t));
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const __m256i mask_u16 = _mm256_set1_epi16(0x00FF);
    constexpr size_t kChunkGroups = 64;
    for (size_t g_start = 0; g_start < num_groups4; g_start += kChunkGroups) {
        const size_t g_end = (g_start + kChunkGroups < num_groups4)
                                 ? (g_start + kChunkGroups)
                                 : num_groups4;
        __m256i acc_even = _mm256_setzero_si256();
        __m256i acc_odd = _mm256_setzero_si256();
        for (size_t g = g_start; g < g_end; ++g) {
            const __m128i raw16 = _mm_loadu_si128(
                reinterpret_cast<const __m128i*>(packed_nibbles + g * 16));
            const __m128i hi16 = _mm_srli_epi16(raw16, 4);
            const __m256i nib = _mm256_and_si256(_mm256_set_m128i(hi16, raw16), mask_lo);
            const __m256i lut256 = _mm256_broadcastsi128_si256(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(lut + g * 16)));
            const __m256i vals = _mm256_shuffle_epi8(lut256, nib);
            acc_even = _mm256_add_epi16(acc_even, _mm256_and_si256(vals, mask_u16));
            acc_odd = _mm256_add_epi16(acc_odd, _mm256_srli_epi16(vals, 8));
        }
        alignas(32) uint16_t even_arr[16];
        alignas(32) uint16_t odd_arr[16];
        _mm256_store_si256(reinterpret_cast<__m256i*>(even_arr), acc_even);
        _mm256_store_si256(reinterpret_cast<__m256i*>(odd_arr), acc_odd);
        for (size_t i = 0; i < 8; ++i) {
            out_s_int[2 * i] += static_cast<int32_t>(even_arr[i]);
            out_s_int[2 * i + 1] += static_cast<int32_t>(odd_arr[i]);
            out_s_int[16 + 2 * i] += static_cast<int32_t>(even_arr[8 + i]);
            out_s_int[16 + 2 * i + 1] += static_cast<int32_t>(odd_arr[8 + i]);
        }
    }
}
#endif

inline void scan_block32_zen4_split256(const uint8_t* packed_nibbles, size_t num_groups4,
                                       const uint8_t* lut, int32_t out_s_int[32]) noexcept {
#if defined(BITSTRATA_USE_RUNTIME_DISPATCH)
    if (detect_runtime_simd() >= RuntimeSimdLevel::Avx2Fma) {
        scan_block32_split256_avx2(packed_nibbles, num_groups4, lut, out_s_int);
        return;
    }
#endif
#if defined(__AVX2__)
    std::memset(out_s_int, 0, 32 * sizeof(int32_t));
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const __m256i mask_u16 = _mm256_set1_epi16(0x00FF);

    constexpr size_t kChunkGroups = 64;
    for (size_t g_start = 0; g_start < num_groups4; g_start += kChunkGroups) {
        const size_t g_end = (g_start + kChunkGroups < num_groups4)
                                 ? (g_start + kChunkGroups)
                                 : num_groups4;
        __m256i acc_even = _mm256_setzero_si256();
        __m256i acc_odd = _mm256_setzero_si256();

        for (size_t g = g_start; g < g_end; ++g) {
            const __m128i raw16 = _mm_loadu_si128(
                reinterpret_cast<const __m128i*>(packed_nibbles + g * 16));
            const __m128i hi16 = _mm_srli_epi16(raw16, 4);
            const __m256i nib = _mm256_and_si256(
                _mm256_set_m128i(hi16, raw16), mask_lo);
            const __m256i lut256 = _mm256_broadcastsi128_si256(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(lut + g * 16)));
            const __m256i vals = _mm256_shuffle_epi8(lut256, nib);

            acc_even = _mm256_add_epi16(acc_even, _mm256_and_si256(vals, mask_u16));
            acc_odd = _mm256_add_epi16(acc_odd, _mm256_srli_epi16(vals, 8));
        }

        alignas(32) uint16_t even_arr[16];
        alignas(32) uint16_t odd_arr[16];
        _mm256_store_si256(reinterpret_cast<__m256i*>(even_arr), acc_even);
        _mm256_store_si256(reinterpret_cast<__m256i*>(odd_arr), acc_odd);

        for (size_t i = 0; i < 8; ++i) {
            out_s_int[2 * i] += static_cast<int32_t>(even_arr[i]);
            out_s_int[2 * i + 1] += static_cast<int32_t>(odd_arr[i]);
            out_s_int[16 + 2 * i] += static_cast<int32_t>(even_arr[8 + i]);
            out_s_int[16 + 2 * i + 1] += static_cast<int32_t>(odd_arr[8 + i]);
        }
    }
#elif defined(BITSTRATA_HAS_NEON)
    std::memset(out_s_int, 0, 32 * sizeof(int32_t));
    const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
    constexpr size_t kChunkGroups = 64;
    for (size_t g_start = 0; g_start < num_groups4; g_start += kChunkGroups) {
        const size_t g_end = std::min(g_start + kChunkGroups, num_groups4);
        uint16x8_t acc_lo0 = vdupq_n_u16(0), acc_lo1 = vdupq_n_u16(0);
        uint16x8_t acc_hi0 = vdupq_n_u16(0), acc_hi1 = vdupq_n_u16(0);
        for (size_t g = g_start; g < g_end; ++g) {
            const uint8x16_t raw = vld1q_u8(packed_nibbles + g * 16U);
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
    std::memset(out_s_int, 0, 32 * sizeof(int32_t));
    for (size_t g = 0; g < num_groups4; ++g) {
        const uint8_t* p = packed_nibbles + g * 16;
        const uint8_t* row = lut + g * 16;
        for (size_t k = 0; k < 16; ++k) {
            const uint8_t byte_val = p[k];
            out_s_int[k] += static_cast<int32_t>(row[byte_val & 0x0FU]);
            out_s_int[k + 16] += static_cast<int32_t>(row[(byte_val >> 4) & 0x0FU]);
        }
    }
#endif
}

// Pack u4[0..d_pad-1] (values in [0..15]) into zero-shuffle 64-dim chunks (32 bytes/chunk):
// For chunk c in [0, d_pad/64), byte b in [0, 32):
//   low nibble  = u4[64*c + b]      (dims 0..31)
//   high nibble = u4[64*c + 32 + b] (dims 32..63)
inline void pack_u4_nibbles(const uint8_t* src_u4, size_t d_pad, uint8_t* dst_nibbles) noexcept {
    const size_t n_chunks = d_pad / 64;
    for (size_t c = 0; c < n_chunks; ++c) {
        const uint8_t* s_lo = src_u4 + c * 64;
        const uint8_t* s_hi = s_lo + 32;
        uint8_t* d = dst_nibbles + c * 32;
        for (size_t b = 0; b < 32; ++b) {
            d[b] = static_cast<uint8_t>((s_lo[b] & 0x0FU) | ((s_hi[b] & 0x0FU) << 4));
        }
    }
}

// Unpack a vector's zero-shuffle nibble representation into centered int8_t codes (2*u4 - 15 in [-15..+15]).
inline int32_t unpack_u4_nibbles_to_centered_i8(const uint8_t* src_nibbles, size_t d_pad,
                                                int8_t* dst_g_i8) noexcept {
    const size_t n_chunks = d_pad / 64;
    int32_t sum_g = 0;
    for (size_t c = 0; c < n_chunks; ++c) {
        const uint8_t* nib = src_nibbles + c * 32;
        int8_t* d_lo = dst_g_i8 + c * 64;
        int8_t* d_hi = d_lo + 32;
        for (size_t b = 0; b < 32; ++b) {
            const uint8_t byte_val = nib[b];
            const int32_t g0 = static_cast<int32_t>(byte_val & 0x0FU) * 2 - 15;
            const int32_t g1 = static_cast<int32_t>(byte_val >> 4) * 2 - 15;
            d_lo[b] = static_cast<int8_t>(g0);
            d_hi[b] = static_cast<int8_t>(g1);
            sum_g += g0 + g1;
        }
    }
    return sum_g;
}

// 8-bit asymmetric signed query quantization (computed once per query).
// Returns q_scale = max(|q_rot|) / 127.0f and writes sum_q_i8 = sum_i q_i8[i].
inline float quantize_query_i8(const float* q_rot, size_t d_pad,
                               int8_t* out_q_i8, int32_t& out_sum_q_i8) noexcept {
    float q_max = 0.0f;
    for (size_t i = 0; i < d_pad; ++i) {
        const float av = std::fabs(q_rot[i]);
        if (av > q_max) {
            q_max = av;
        }
    }
    const float q_scale = q_max * (1.0f / 127.0f);
    const float inv_q_scale = (q_max > 1e-12f) ? (127.0f / q_max) : 0.0f;
    int32_t sum_q = 0;
    for (size_t i = 0; i < d_pad; ++i) {
        const long qi = std::clamp<long>(std::lrintf(q_rot[i] * inv_q_scale), -127L, 127L);
        out_q_i8[i] = static_cast<int8_t>(qi);
        sum_q += static_cast<int32_t>(qi);
    }
    out_sum_q_i8 = sum_q;
    return q_scale;
}

// Exact int64 scalar reference for packed nibble 4-bit chunk range [start_chunk, end_chunk) dot signed int8 query.
inline int64_t dot_u4_q_i8_range_i64(const uint8_t* u4_nibbles, const int8_t* q_i8,
                                     size_t start_chunk, size_t end_chunk) noexcept {
    int64_t acc = 0;
    for (size_t c = start_chunk; c < end_chunk; ++c) {
        const uint8_t* nib = u4_nibbles + c * 32;
        const int8_t* q_lo = q_i8 + c * 64;
        const int8_t* q_hi = q_lo + 32;
        for (size_t b = 0; b < 32; ++b) {
            const uint8_t byte_val = nib[b];
            acc += static_cast<int64_t>(byte_val & 0x0FU) * static_cast<int64_t>(q_lo[b]);
            acc += static_cast<int64_t>(byte_val >> 4) * static_cast<int64_t>(q_hi[b]);
        }
    }
    return acc;
}

// Exact scalar reference for packed nibble 4-bit chunk range [start_chunk, end_chunk) dot signed int8 query.
inline int32_t dot_u4_q_i8_range_scalar(const uint8_t* u4_nibbles, const int8_t* q_i8,
                                        size_t start_chunk, size_t end_chunk) noexcept {
    int32_t acc = 0;
    for (size_t c = start_chunk; c < end_chunk; ++c) {
        const uint8_t* nib = u4_nibbles + c * 32;
        const int8_t* q_lo = q_i8 + c * 64;
        const int8_t* q_hi = q_lo + 32;
        for (size_t b = 0; b < 32; ++b) {
            const uint8_t byte_val = nib[b];
            acc += static_cast<int32_t>(byte_val & 0x0FU) * static_cast<int32_t>(q_lo[b]);
            acc += static_cast<int32_t>(byte_val >> 4) * static_cast<int32_t>(q_hi[b]);
        }
    }
    return acc;
}

// Exact scalar reference for full packed nibble 4-bit (u4 in [0..15]) dot signed int8 query.
inline int32_t dot_u4_q_i8_scalar(const uint8_t* u4_nibbles, const int8_t* q_i8,
                                  size_t d_pad) noexcept {
    return dot_u4_q_i8_range_scalar(u4_nibbles, q_i8, 0, d_pad / 64);
}

// SIMD packed nibble 4-bit chunk range [start_chunk, end_chunk) dot signed int8 query.
// Zero saturation proof (BitStrata v4.0):
//   - AVX-512 VNNI: native _mm512_dpbusd_epi32 accumulates directly in 32-bit lanes.
//   - AVX-512BW / AVX2: EVERY maddubs_epi16 step (max pair magnitude 15*128*2 = 3,840 << 32,767)
//     is widened IMMEDIATELY into int32_t via madd_epi16(prod, ones16) + add_epi32.
//   - Max full dot for D_pad=16384: 16384 * 15 * 128 = 31,457,280 << INT32_MAX (2,147,483,647).
#if defined(BITSTRATA_USE_RUNTIME_DISPATCH)
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wuninitialized"
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vpopcntdq,avx512vnni")))
inline int32_t dot_u4_q_i8_range_avx512_vnni(const uint8_t* u4_nibbles, const int8_t* q_i8,
                                             size_t start_chunk, size_t end_chunk) noexcept {
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    __m512i acc32 = _mm512_setzero_si512();
    for (size_t k = start_chunk; k < end_chunk; ++k) {
        const __m256i raw = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(u4_nibbles + k * 32));
        const __m256i lo = _mm256_and_si256(raw, mask_lo);
        const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_lo);
        const __m512i u4_512 = _mm512_inserti64x4(_mm512_zextsi256_si512(lo), hi, 1);
        const __m512i q_512 = _mm512_loadu_si512(q_i8 + k * 64);
        acc32 = _mm512_dpbusd_epi32(acc32, u4_512, q_512);
    }
    return _mm512_reduce_add_epi32(acc32);
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vpopcntdq")))
inline int32_t dot_u4_q_i8_range_avx512_bw(const uint8_t* u4_nibbles, const int8_t* q_i8,
                                           size_t start_chunk, size_t end_chunk) noexcept {
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const __m512i ones16 = _mm512_set1_epi16(1);
    __m512i acc32 = _mm512_setzero_si512();
    for (size_t k = start_chunk; k < end_chunk; ++k) {
        const __m256i raw = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(u4_nibbles + k * 32));
        const __m256i lo = _mm256_and_si256(raw, mask_lo);
        const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_lo);
        const __m512i u4_512 = _mm512_inserti64x4(_mm512_zextsi256_si512(lo), hi, 1);
        const __m512i q_512 = _mm512_loadu_si512(q_i8 + k * 64);
        const __m512i prod16 = _mm512_maddubs_epi16(u4_512, q_512);
        acc32 = _mm512_add_epi32(acc32, _mm512_madd_epi16(prod16, ones16));
    }
    return _mm512_reduce_add_epi32(acc32);
}
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

__attribute__((target("avx2,fma,popcnt")))
inline int32_t dot_u4_q_i8_range_avx2(const uint8_t* u4_nibbles, const int8_t* q_i8,
                                      size_t start_chunk, size_t end_chunk) noexcept {
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256i acc32_lo = _mm256_setzero_si256();
    __m256i acc32_hi = _mm256_setzero_si256();
    for (size_t k = start_chunk; k < end_chunk; ++k) {
        const __m256i raw = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(u4_nibbles + k * 32));
        const __m256i lo = _mm256_and_si256(raw, mask_lo);
        const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_lo);
        const __m256i q_lo = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(q_i8 + k * 64));
        const __m256i q_hi = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(q_i8 + k * 64 + 32));
        const __m256i p_lo = _mm256_maddubs_epi16(lo, q_lo);
        const __m256i p_hi = _mm256_maddubs_epi16(hi, q_hi);
        acc32_lo = _mm256_add_epi32(acc32_lo, _mm256_madd_epi16(p_lo, ones16));
        acc32_hi = _mm256_add_epi32(acc32_hi, _mm256_madd_epi16(p_hi, ones16));
    }
    const __m256i acc32 = _mm256_add_epi32(acc32_lo, acc32_hi);
    const __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(acc32),
                                       _mm256_extracti128_si256(acc32, 1));
    const __m128i s64 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, _MM_SHUFFLE(1, 0, 3, 2)));
    const __m128i s32 = _mm_add_epi32(s64, _mm_shuffle_epi32(s64, _MM_SHUFFLE(0, 1, 0, 1)));
    return _mm_cvtsi128_si32(s32);
}
#endif

inline int32_t dot_u4_q_i8_range_simd(const uint8_t* u4_nibbles, const int8_t* q_i8,
                                      size_t start_chunk, size_t end_chunk) noexcept {
#if defined(BITSTRATA_USE_RUNTIME_DISPATCH)
    const RuntimeSimdLevel lvl = detect_runtime_simd();
    if (lvl == RuntimeSimdLevel::Avx512Vnni) {
        return dot_u4_q_i8_range_avx512_vnni(u4_nibbles, q_i8, start_chunk, end_chunk);
    }
    if (lvl == RuntimeSimdLevel::Avx512Vpopcnt) {
        return dot_u4_q_i8_range_avx512_bw(u4_nibbles, q_i8, start_chunk, end_chunk);
    }
    if (lvl == RuntimeSimdLevel::Avx2Fma) {
        return dot_u4_q_i8_range_avx2(u4_nibbles, q_i8, start_chunk, end_chunk);
    }
    return dot_u4_q_i8_range_scalar(u4_nibbles, q_i8, start_chunk, end_chunk);
#else
#if defined(__AVX512VNNI__) && defined(__AVX512F__) && defined(__AVX512BW__)
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    __m512i acc32 = _mm512_setzero_si512();
    for (size_t k = start_chunk; k < end_chunk; ++k) {
        const __m256i raw = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(u4_nibbles + k * 32));
        const __m256i lo = _mm256_and_si256(raw, mask_lo);
        const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_lo);
        const __m512i u4_512 = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
        const __m512i q_512 = _mm512_loadu_si512(q_i8 + k * 64);
        acc32 = _mm512_dpbusd_epi32(acc32, u4_512, q_512);
    }
    return _mm512_reduce_add_epi32(acc32);
#elif defined(__AVX512BW__) && defined(__AVX512F__)
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const __m512i ones16 = _mm512_set1_epi16(1);
    __m512i acc32 = _mm512_setzero_si512();
    for (size_t k = start_chunk; k < end_chunk; ++k) {
        const __m256i raw = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(u4_nibbles + k * 32));
        const __m256i lo = _mm256_and_si256(raw, mask_lo);
        const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_lo);
        const __m512i u4_512 = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
        const __m512i q_512 = _mm512_loadu_si512(q_i8 + k * 64);
        const __m512i prod16 = _mm512_maddubs_epi16(u4_512, q_512);
        acc32 = _mm512_add_epi32(acc32, _mm512_madd_epi16(prod16, ones16));
    }
    return _mm512_reduce_add_epi32(acc32);
#elif defined(__AVX2__)
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256i acc32_lo = _mm256_setzero_si256();
    __m256i acc32_hi = _mm256_setzero_si256();
    for (size_t k = start_chunk; k < end_chunk; ++k) {
        const __m256i raw = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(u4_nibbles + k * 32));
        const __m256i lo = _mm256_and_si256(raw, mask_lo);
        const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_lo);
        const __m256i q_lo = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(q_i8 + k * 64));
        const __m256i q_hi = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(q_i8 + k * 64 + 32));
        const __m256i p_lo = _mm256_maddubs_epi16(lo, q_lo);
        const __m256i p_hi = _mm256_maddubs_epi16(hi, q_hi);
        acc32_lo = _mm256_add_epi32(acc32_lo, _mm256_madd_epi16(p_lo, ones16));
        acc32_hi = _mm256_add_epi32(acc32_hi, _mm256_madd_epi16(p_hi, ones16));
    }
    const __m256i acc32 = _mm256_add_epi32(acc32_lo, acc32_hi);
    const __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(acc32),
                                       _mm256_extracti128_si256(acc32, 1));
    const __m128i s64 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, _MM_SHUFFLE(1, 0, 3, 2)));
    const __m128i s32 = _mm_add_epi32(s64, _mm_shuffle_epi32(s64, _MM_SHUFFLE(0, 1, 0, 1)));
    return _mm_cvtsi128_si32(s32);
#elif defined(BITSTRATA_HAS_NEON_DOTPROD)
    const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
    int32x4_t acc0 = vdupq_n_s32(0);
    int32x4_t acc1 = vdupq_n_s32(0);
    for (size_t k = start_chunk; k < end_chunk; ++k) {
        const uint8_t* nib = u4_nibbles + k * 32;
        const int8_t* q_lo = q_i8 + k * 64;
        const int8_t* q_hi = q_lo + 32;
        const uint8x16_t r0 = vld1q_u8(nib);
        const uint8x16_t r1 = vld1q_u8(nib + 16);
        acc0 = vdotq_s32(acc0, vreinterpretq_s8_u8(vandq_u8(r0, mask_lo)), vld1q_s8(q_lo));
        acc1 = vdotq_s32(acc1, vreinterpretq_s8_u8(vandq_u8(r1, mask_lo)), vld1q_s8(q_lo + 16));
        acc0 = vdotq_s32(acc0, vreinterpretq_s8_u8(vshrq_n_u8(r0, 4)), vld1q_s8(q_hi));
        acc1 = vdotq_s32(acc1, vreinterpretq_s8_u8(vshrq_n_u8(r1, 4)), vld1q_s8(q_hi + 16));
    }
    return vaddvq_s32(vaddq_s32(acc0, acc1));
#elif defined(BITSTRATA_HAS_NEON)
    const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
    int32x4_t acc = vdupq_n_s32(0);
    for (size_t k = start_chunk; k < end_chunk; ++k) {
        const uint8_t* nib = u4_nibbles + k * 32;
        const int8_t* q_lo = q_i8 + k * 64;
        const int8_t* q_hi = q_lo + 32;
        for (size_t half = 0; half < 2; ++half) {
            const uint8x16_t r = vld1q_u8(nib + half * 16);
            const int8x16_t u_lo = vreinterpretq_s8_u8(vandq_u8(r, mask_lo));
            const int8x16_t u_hi = vreinterpretq_s8_u8(vshrq_n_u8(r, 4));
            const int8x16_t ql = vld1q_s8(q_lo + half * 16);
            const int8x16_t qh = vld1q_s8(q_hi + half * 16);
            acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(u_lo), vget_low_s8(ql)));
            acc = vpadalq_s16(acc, vmull_high_s8(u_lo, ql));
            acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(u_hi), vget_low_s8(qh)));
            acc = vpadalq_s16(acc, vmull_high_s8(u_hi, qh));
        }
    }
    return vaddvq_s32(acc);
#else
    return dot_u4_q_i8_range_scalar(u4_nibbles, q_i8, start_chunk, end_chunk);
#endif
#endif
}

inline int32_t dot_u4_q_i8_simd(const uint8_t* u4_nibbles, const int8_t* q_i8,
                                size_t d_pad) noexcept {
    return dot_u4_q_i8_range_simd(u4_nibbles, q_i8, 0, d_pad / 64);
}

// Nested 4+4 (full 8-bit u8 = (c4 << 4) | r4) dot signed int8 query.
// Algebraic identity: dot(u8, q_i8) = 16 * dot(c4, q_i8) + dot(r4, q_i8).
// Reuses dot_u4_q_i8_range_simd directly: zero unpacking and zero int16_t saturation risk!
inline int32_t dot_nested8_q_i8_simd(const uint8_t* u4_nibbles, const uint8_t* u4_residual,
                                     const int8_t* q_i8, size_t d_pad) noexcept {
    const size_t n_chunks = d_pad / 64;
    const int32_t dot_c4 = dot_u4_q_i8_range_simd(u4_nibbles, q_i8, 0, n_chunks);
    const int32_t dot_r4 = dot_u4_q_i8_range_simd(u4_residual, q_i8, 0, n_chunks);
    return (dot_c4 << 4) + dot_r4;
}

inline int32_t sum_i8_range(const int8_t* q_i8, size_t count) noexcept {
    int32_t s = 0;
    for (size_t i = 0; i < count; ++i) {
        s += static_cast<int32_t>(q_i8[i]);
    }
    return s;
}

}  // namespace bitstrata
