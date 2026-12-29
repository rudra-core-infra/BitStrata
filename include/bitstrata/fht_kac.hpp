#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <random>

#include "aligned_alloc.hpp"

#if (defined(BITSTRATA_RUNTIME_DISPATCH) && !defined(BITSTRATA_FORCE_SCALAR) && \
     (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))) || \
    defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif

namespace bitstrata {

inline size_t next_power_of_two(size_t n) noexcept {
    if (n <= 1) {
        return 1;
    }
    size_t p = 1;
    while (p < n) {
        p <<= 1;
    }
    return p;
}

inline size_t compute_d_pad(size_t dim) noexcept {
    const size_t p2 = next_power_of_two(dim);
    return p2 < 64 ? 64 : p2;
}

class FhtKacRotator {
public:
    static constexpr size_t kRounds = 3;

    FhtKacRotator() = default;

    explicit FhtKacRotator(size_t dim, uint32_t seed = 0x51A7F329U) {
        init(dim, seed);
    }

    void init(size_t dim, uint32_t seed = 0x51A7F329U) {
        dim_ = dim;
        d_pad_ = compute_d_pad(dim);
        inv_sqrt_d_ = 1.0f / std::sqrt(static_cast<float>(d_pad_));
        seed_ = seed;

        std::mt19937 rng(seed);
        for (size_t r = 0; r < kRounds; ++r) {
            signs_[r].allocate(d_pad_);
            float* sr = signs_[r].data();
            for (size_t i = 0; i < d_pad_; ++i) {
                sr[i] = (rng() & 1U) ? 1.0f : -1.0f;
            }
        }
    }

    size_t dim() const noexcept { return dim_; }
    size_t d_pad() const noexcept { return d_pad_; }
    float inv_sqrt_d() const noexcept { return inv_sqrt_d_; }
    uint32_t seed() const noexcept { return seed_; }

    void rotate_in_place(float* x) const noexcept {
        const size_t n = d_pad_;
        const float scale = inv_sqrt_d_;

        for (size_t r = 0; r < kRounds; ++r) {
            const float* s = signs_[r].data();
            apply_signs(x, s, n);
            fwht_in_place(x, n);
            apply_scale(x, scale, n);
        }
    }

    void rotate_padded(const float* src, size_t src_dim, float* dst) const noexcept {
        const size_t copy_dim = std::min(src_dim, d_pad_);
        std::memcpy(dst, src, copy_dim * sizeof(float));
        if (copy_dim < d_pad_) {
            std::memset(dst + copy_dim, 0, (d_pad_ - copy_dim) * sizeof(float));
        }
        rotate_in_place(dst);
    }

private:
#if defined(BITSTRATA_RUNTIME_DISPATCH) && !defined(BITSTRATA_FORCE_SCALAR) && \
    (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
    __attribute__((target("avx512f")))
    static void apply_signs_avx512(float* x, const float* s, size_t n) noexcept {
        size_t i = 0;
        for (; i + 16 <= n; i += 16) {
            _mm512_storeu_ps(x + i, _mm512_mul_ps(_mm512_loadu_ps(x + i), _mm512_loadu_ps(s + i)));
        }
        for (; i < n; ++i) x[i] *= s[i];
    }
    __attribute__((target("avx2,fma")))
    static void apply_signs_avx2(float* x, const float* s, size_t n) noexcept {
        size_t i = 0;
        for (; i + 8 <= n; i += 8) {
            _mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(s + i)));
        }
        for (; i < n; ++i) x[i] *= s[i];
    }
    __attribute__((target("avx512f")))
    static void apply_scale_avx512(float* x, float scale, size_t n) noexcept {
        const __m512 vscale = _mm512_set1_ps(scale);
        size_t i = 0;
        for (; i + 16 <= n; i += 16) {
            _mm512_storeu_ps(x + i, _mm512_mul_ps(_mm512_loadu_ps(x + i), vscale));
        }
        for (; i < n; ++i) x[i] *= scale;
    }
    __attribute__((target("avx2,fma")))
    static void apply_scale_avx2(float* x, float scale, size_t n) noexcept {
        const __m256 vscale = _mm256_set1_ps(scale);
        size_t i = 0;
        for (; i + 8 <= n; i += 8) {
            _mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), vscale));
        }
        for (; i < n; ++i) x[i] *= scale;
    }
    __attribute__((target("avx512f")))
    static void fwht_in_place_avx512(float* x, size_t n) noexcept {
        for (size_t len = 1; len < n; len <<= 1) {
            const size_t step = len << 1;
            if (len >= 16) {
                for (size_t base = 0; base < n; base += step) {
                    for (size_t off = 0; off < len; off += 16) {
                        const __m512 u = _mm512_loadu_ps(x + base + off);
                        const __m512 v = _mm512_loadu_ps(x + base + off + len);
                        _mm512_storeu_ps(x + base + off, _mm512_add_ps(u, v));
                        _mm512_storeu_ps(x + base + off + len, _mm512_sub_ps(u, v));
                    }
                }
                continue;
            }
            for (size_t base = 0; base < n; base += step) {
                for (size_t off = 0; off < len; ++off) {
                    const float u = x[base + off];
                    const float v = x[base + off + len];
                    x[base + off] = u + v;
                    x[base + off + len] = u - v;
                }
            }
        }
    }
    __attribute__((target("avx2,fma")))
    static void fwht_in_place_avx2(float* x, size_t n) noexcept {
        for (size_t len = 1; len < n; len <<= 1) {
            const size_t step = len << 1;
            if (len >= 8) {
                for (size_t base = 0; base < n; base += step) {
                    for (size_t off = 0; off < len; off += 8) {
                        const __m256 u = _mm256_loadu_ps(x + base + off);
                        const __m256 v = _mm256_loadu_ps(x + base + off + len);
                        _mm256_storeu_ps(x + base + off, _mm256_add_ps(u, v));
                        _mm256_storeu_ps(x + base + off + len, _mm256_sub_ps(u, v));
                    }
                }
                continue;
            }
            for (size_t base = 0; base < n; base += step) {
                for (size_t off = 0; off < len; ++off) {
                    const float u = x[base + off];
                    const float v = x[base + off + len];
                    x[base + off] = u + v;
                    x[base + off + len] = u - v;
                }
            }
        }
    }
    static bool runtime_has_avx512f() noexcept {
        static const bool v = []() noexcept -> bool {
#if defined(__GNUC__) && !defined(__clang__)
            __builtin_cpu_init();
#endif
            return __builtin_cpu_supports("avx512f") != 0;
        }();
        return v;
    }
    static bool runtime_has_avx2_fma() noexcept {
        static const bool v = []() noexcept -> bool {
#if defined(__GNUC__) && !defined(__clang__)
            __builtin_cpu_init();
#endif
            return (__builtin_cpu_supports("avx2") != 0) && (__builtin_cpu_supports("fma") != 0);
        }();
        return v;
    }
#endif

    static void apply_signs(float* x, const float* s, size_t n) noexcept {
#if defined(BITSTRATA_RUNTIME_DISPATCH) && !defined(BITSTRATA_FORCE_SCALAR) && \
    (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
        if (runtime_has_avx512f()) { apply_signs_avx512(x, s, n); return; }
        if (runtime_has_avx2_fma()) { apply_signs_avx2(x, s, n); return; }
#endif
        size_t i = 0;
#if defined(__AVX512F__)
        for (; i + 16 <= n; i += 16) {
            const __m512 vx = _mm512_loadu_ps(x + i);
            const __m512 vs = _mm512_loadu_ps(s + i);
            _mm512_storeu_ps(x + i, _mm512_mul_ps(vx, vs));
        }
#elif defined(__AVX2__)
        for (; i + 8 <= n; i += 8) {
            const __m256 vx = _mm256_loadu_ps(x + i);
            const __m256 vs = _mm256_loadu_ps(s + i);
            _mm256_storeu_ps(x + i, _mm256_mul_ps(vx, vs));
        }
#endif
        for (; i < n; ++i) {
            x[i] *= s[i];
        }
    }

    static void apply_scale(float* x, float scale, size_t n) noexcept {
#if defined(BITSTRATA_RUNTIME_DISPATCH) && !defined(BITSTRATA_FORCE_SCALAR) && \
    (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
        if (runtime_has_avx512f()) { apply_scale_avx512(x, scale, n); return; }
        if (runtime_has_avx2_fma()) { apply_scale_avx2(x, scale, n); return; }
#endif
        size_t i = 0;
#if defined(__AVX512F__)
        const __m512 vscale = _mm512_set1_ps(scale);
        for (; i + 16 <= n; i += 16) {
            const __m512 vx = _mm512_loadu_ps(x + i);
            _mm512_storeu_ps(x + i, _mm512_mul_ps(vx, vscale));
        }
#elif defined(__AVX2__)
        const __m256 vscale = _mm256_set1_ps(scale);
        for (; i + 8 <= n; i += 8) {
            const __m256 vx = _mm256_loadu_ps(x + i);
            _mm256_storeu_ps(x + i, _mm256_mul_ps(vx, vscale));
        }
#endif
        for (; i < n; ++i) {
            x[i] *= scale;
        }
    }

    static void fwht_in_place(float* x, size_t n) noexcept {
#if defined(BITSTRATA_RUNTIME_DISPATCH) && !defined(BITSTRATA_FORCE_SCALAR) && \
    (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
        if (runtime_has_avx512f()) { fwht_in_place_avx512(x, n); return; }
        if (runtime_has_avx2_fma()) { fwht_in_place_avx2(x, n); return; }
#endif
        for (size_t len = 1; len < n; len <<= 1) {
            const size_t step = len << 1;
#if defined(__AVX512F__)
            if (len >= 16) {
                for (size_t base = 0; base < n; base += step) {
                    for (size_t off = 0; off < len; off += 16) {
                        const __m512 u = _mm512_loadu_ps(x + base + off);
                        const __m512 v = _mm512_loadu_ps(x + base + off + len);
                        _mm512_storeu_ps(x + base + off, _mm512_add_ps(u, v));
                        _mm512_storeu_ps(x + base + off + len, _mm512_sub_ps(u, v));
                    }
                }
                continue;
            }
#elif defined(__AVX2__)
            if (len >= 8) {
                for (size_t base = 0; base < n; base += step) {
                    for (size_t off = 0; off < len; off += 8) {
                        const __m256 u = _mm256_loadu_ps(x + base + off);
                        const __m256 v = _mm256_loadu_ps(x + base + off + len);
                        _mm256_storeu_ps(x + base + off, _mm256_add_ps(u, v));
                        _mm256_storeu_ps(x + base + off + len, _mm256_sub_ps(u, v));
                    }
                }
                continue;
            }
#endif
            for (size_t base = 0; base < n; base += step) {
                for (size_t off = 0; off < len; ++off) {
                    const float u = x[base + off];
                    const float v = x[base + off + len];
                    x[base + off] = u + v;
                    x[base + off + len] = u - v;
                }
            }
        }
    }

    size_t dim_ = 0;
    size_t d_pad_ = 0;
    float inv_sqrt_d_ = 1.0f;
    uint32_t seed_ = 0;
    AlignedBuffer<float> signs_[kRounds];
};

}  // namespace bitstrata
