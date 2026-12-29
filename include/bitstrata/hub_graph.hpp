#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "aligned_alloc.hpp"
#include "compressed_csr.hpp"
#include "dataset_io.hpp"
#include "l1_visited.hpp"
#include "progressive_scanner.hpp"
#include "rabitq_codec.hpp"
#include "simd_kernels.hpp"

#if defined(__AVX512F__) || defined(__AVX512BW__) || defined(__AVX512VL__) || defined(__AVX512VPOPCNTDQ__) || defined(__AVX512VNNI__) || defined(__AVX2__)
#include <immintrin.h>
#endif
#if defined(__SSE__) || defined(__x86_64__)
#include <xmmintrin.h>
#endif

namespace bitstrata {

#if defined(BITSTRATA_USE_RUNTIME_DISPATCH)
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wuninitialized"
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif
__attribute__((target("avx512f")))
inline float l2_sq_f32_avx512f(const float* a, const float* b, size_t dim) noexcept {
    size_t i = 0;
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    for (; i + 32 <= dim; i += 32) {
        const __m512 d0 = _mm512_sub_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i));
        const __m512 d1 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16));
        acc0 = _mm512_fmadd_ps(d0, d0, acc0);
        acc1 = _mm512_fmadd_ps(d1, d1, acc1);
    }
    float sum = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
    for (; i < dim; ++i) {
        const float d = a[i] - b[i];
        sum += d * d;
    }
    return sum;
}
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

__attribute__((target("avx2,fma")))
inline float l2_sq_f32_avx2(const float* a, const float* b, size_t dim) noexcept {
    size_t i = 0;
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    for (; i + 16 <= dim; i += 16) {
        const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
        const __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8));
        acc0 = _mm256_fmadd_ps(d0, d0, acc0);
        acc1 = _mm256_fmadd_ps(d1, d1, acc1);
    }
    const __m256 s256 = _mm256_add_ps(acc0, acc1);
    const __m128 s128 = _mm_add_ps(_mm256_castps256_ps128(s256),
                                   _mm256_extractf128_ps(s256, 1));
    const __m128 shuf = _mm_movehdup_ps(s128);
    const __m128 sums = _mm_add_ps(s128, shuf);
    const __m128 shuf2 = _mm_movehl_ps(sums, sums);
    float sum = _mm_cvtss_f32(_mm_add_ss(sums, shuf2));
    for (; i < dim; ++i) {
        const float d = a[i] - b[i];
        sum += d * d;
    }
    return sum;
}
#endif

inline float l2_sq_f32_simd(const float* a, const float* b, size_t dim) noexcept {
#if defined(BITSTRATA_USE_RUNTIME_DISPATCH)
    const RuntimeSimdLevel lvl = detect_runtime_simd();
    if (lvl >= RuntimeSimdLevel::Avx512Vpopcnt) {
        return l2_sq_f32_avx512f(a, b, dim);
    }
    if (lvl == RuntimeSimdLevel::Avx2Fma) {
        return l2_sq_f32_avx2(a, b, dim);
    }
    float sum = 0.0f;
    for (size_t i = 0; i < dim; ++i) {
        const float d = a[i] - b[i];
        sum += d * d;
    }
    return sum;
#else
    size_t i = 0;
#if defined(__AVX512F__)
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    for (; i + 32 <= dim; i += 32) {
        const __m512 d0 = _mm512_sub_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i));
        const __m512 d1 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16));
        acc0 = _mm512_fmadd_ps(d0, d0, acc0);
        acc1 = _mm512_fmadd_ps(d1, d1, acc1);
    }
    float sum = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
#elif defined(__AVX2__)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    for (; i + 16 <= dim; i += 16) {
        const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
        const __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8));
        acc0 = _mm256_fmadd_ps(d0, d0, acc0);
        acc1 = _mm256_fmadd_ps(d1, d1, acc1);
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
    for (; i < dim; ++i) {
        const float d = a[i] - b[i];
        sum += d * d;
    }
    return sum;
#endif
}

enum class BuilderKind : uint8_t {
    PiPNN = 0,
    Vamana = 1,
};

inline const char* builder_name(BuilderKind b) noexcept {
    return (b == BuilderKind::PiPNN) ? "pipnn" : "vamana";
}

enum class PrefilterMode : uint8_t {
    Auto = 0,
    TurboSlice = 1,
    Plane0 = 2,
    None = 3,
};

inline const char* prefilter_name(PrefilterMode p) noexcept {
    switch (p) {
        case PrefilterMode::Auto: return "auto";
        case PrefilterMode::TurboSlice: return "turboslice";
        case PrefilterMode::Plane0: return "plane0";
        case PrefilterMode::None: return "none";
    }
    return "unknown";
}

enum class RerankMode : uint8_t {
    Auto = 0,
    Fp32 = 1,
    Nested8 = 2,
    None = 3,
};

inline const char* rerank_mode_name(RerankMode m) noexcept {
    switch (m) {
        case RerankMode::Auto: return "auto";
        case RerankMode::Fp32: return "fp32";
        case RerankMode::Nested8: return "nested8";
        case RerankMode::None: return "none";
    }
    return "unknown";
}

enum class DirectCold4BitMode : uint8_t {
    Auto = 0,
    Off = 1,
    On = 2,
};

// Exact v3.1/v3.2 serialized HubGraphConfig layout for byte-compatible BSTRv310 loading.
struct LegacyHubGraphConfigV31 {
    uint32_t R = 32;
    uint32_t L_build = 100;
    float alpha_pass1 = 1.0f;
    float alpha_pass2 = 1.2f;
    float hub_ratio = 0.15f;
    uint32_t seed = 42U;
    uint32_t build_threads = 0;
    bool use_optimal_clipping = true;
    float eps_data = 1.9f;
    float eps_query = 2.5f;
    uint64_t quant_seed = 0xA5A55A5AF00DBABEU;
};

struct HubGraphConfig {
    uint32_t R = 0;  // 0 = auto (32 for D_pad <= 256, 48 for D_pad >= 512)
    uint32_t L_build = 100;
    float alpha_pass1 = 1.0f;
    float alpha_pass2 = 1.2f;
    float hub_ratio = 0.15f;
    uint32_t seed = 42U;
    uint32_t build_threads = 0;  // 0 = auto
    bool use_optimal_clipping = true;
    float eps_data = 1.9f;
    float eps_query = 2.5f;
    uint64_t quant_seed = 0xA5A55A5AF00DBABEU;
    BuilderKind builder = BuilderKind::PiPNN;
    bool build_nested8 = true;
    uint32_t polish_l = 0;
};

struct HubIndexMemory {
    size_t plane0_bytes = 0;
    size_t plane1_bytes = 0;
    size_t nested8_bytes = 0;
    size_t metadata_bytes = 0;
    size_t hub_coloc_bytes = 0;
    size_t csr_bytes = 0;
    size_t csr_raw_adj_bytes = 0;
    size_t total_index_bytes = 0;
    double csr_compression_ratio = 1.0;
    size_t num_hubs = 0;
    size_t num_cold = 0;
};

// Hot Hub metadata block (640 B = 10 cache lines per hub, 64-byte aligned, unchanged for BSTRv310).
struct alignas(64) HubMetaBlock {
    uint32_t neighbor_ids[32]{};
    float f_add[32]{};
    float f_rescale[32]{};
    float f_error_base[32]{};
    uint16_t popcnt_b[32]{};
    uint8_t valid_deg = 0;
};

struct GraphSearchConfig {
    uint32_t k = 10;
    uint32_t b_q = 4;
    KernelKind kernel = KernelKind::Auto;
    uint32_t threads = 1;
    uint32_t ef_min = 32;
    uint32_t ef_max = 128;
    uint32_t patience = 14;
    uint32_t refine_m = 64;
    float gate_gamma = 1.15f;
    float slice_z = 2.2f;
    PrefilterMode prefilter = PrefilterMode::Auto;
    RerankMode rerank_mode = RerankMode::Auto;
    DirectCold4BitMode direct_cold = DirectCold4BitMode::Auto;
    bool adaptive_ef = true;
    uint32_t rerank_k = 0;
    bool legacy_deterministic_mode = false;
    float eps_data = 1.9f;
    float eps_query = 2.5f;
    bool reverse_order = false;
};

// Cache-line aligned & padded per-query stats (zero false sharing on 8T runs).
struct alignas(64) GraphQueryStats {
    uint64_t hops = 0;
    uint64_t hub_hits = 0;
    uint64_t stage1_scored = 0;
    uint64_t stage2_refined = 0;
    double latency_us = 0.0;
    uint64_t pad_[3]{};
};

static_assert(sizeof(GraphQueryStats) == 64, "GraphQueryStats must be 64 bytes to prevent false sharing");

struct GraphSearchMetrics {
    size_t num_queries = 0;
    double build_seconds = 0.0;
    double total_ms = 0.0;
    double avg_us = 0.0;
    double p99_us = 0.0;
    double qps = 0.0;
    double recall_at_k = 0.0;
    double tail_p99_recall_at_k = 0.0;
    double avg_hops = 0.0;
    double hub_hit_pct = 0.0;
    double stage2_ratio_pct = 0.0;
    double avg_stage2_per_query = 0.0;
    double vm_rss_mib = 0.0;
    double vm_hwm_mib = 0.0;
    uint64_t checksum = 0;
};

// Compact 8-byte beam entry ordered strictly by exact 4-bit d2_ex.
struct BeamEntry {
    static constexpr uint32_t kExpandedBit = 0x80000000U;
    static constexpr uint32_t kIdMask = 0x7FFFFFFFU;

    float dist = std::numeric_limits<float>::infinity();
    uint32_t id_exp = kIdMask;

    uint32_t id() const noexcept { return id_exp & kIdMask; }
    bool is_expanded() const noexcept { return (id_exp & kExpandedBit) != 0U; }
    void mark_expanded() noexcept { id_exp |= kExpandedBit; }
    void set(float d, uint32_t raw_id) noexcept {
        dist = d;
        id_exp = raw_id & kIdMask;
    }
};

static_assert(sizeof(BeamEntry) == 8, "BeamEntry must be strictly 8 bytes");

inline bool beam_better(float d, uint32_t id, const BeamEntry& other) noexcept {
    return (d < other.dist) || (d == other.dist && id < other.id());
}

// Pre-allocated, cache-line aligned zero-allocation query workspace reused per thread.
struct alignas(64) GraphQueryWorkspace {
    static constexpr size_t kMaxEf = 512;
    static constexpr size_t kMaxK = 128;

    AlignedBuffer<float> q_rot;
    AlignedBuffer<uint8_t> q_u;
    AlignedBuffer<int8_t> q_i8;
    AlignedBuffer<uint64_t> q_planes;
    AlignedBuffer<uint8_t> lut_fastscan;
    L1VisitedSet visited;

    alignas(64) int32_t s_int[32];
    alignas(64) uint32_t nbr_buf[64];
    alignas(64) uint32_t unvis_buf[64];
    alignas(64) uint32_t surv_ids[64];
    alignas(64) BeamEntry beam[kMaxEf];
    alignas(64) Candidate topk[kMaxK];

    void init(size_t num_vectors, size_t d_pad, size_t num_words, size_t num_groups4, uint32_t b_q) {
        q_rot.allocate(d_pad);
        q_u.allocate(d_pad);
        q_i8.allocate(d_pad);
        q_planes.allocate(static_cast<size_t>(b_q) * num_words);
        lut_fastscan.allocate(num_groups4 * 16);
        visited.init(num_vectors);
        std::memset(s_int, 0, sizeof(s_int));
        std::memset(nbr_buf, 0, sizeof(nbr_buf));
        std::memset(unvis_buf, 0, sizeof(unvis_buf));
        std::memset(surv_ids, 0, sizeof(surv_ids));
    }
};

class HubGraphIndex {
public:
    static constexpr char kMagicV400[8] = {'B', 'S', 'T', 'R', 'v', '4', '0', '0'};
    static constexpr char kMagicV310[8] = {'B', 'S', 'T', 'R', 'v', '3', '1', '0'};
    static constexpr uint32_t kFormatVersionV400 = 40U;
    static constexpr uint32_t kFormatVersionV310 = 31U;
    static constexpr uint32_t kTurboSlicePrefixDims = 256U;

    HubGraphIndex() = default;

    double build(const float* base_f32, size_t num_vectors, size_t dim,
                 const HubGraphConfig& cfg_in = HubGraphConfig{}) {
        if (base_f32 == nullptr || num_vectors == 0 || dim == 0) {
            throw std::invalid_argument("HubGraphIndex::build requires non-null data, num_vectors > 0, and dim > 0");
        }
        if (num_vectors > static_cast<size_t>(0x7FFFFFFFU)) {
            throw std::invalid_argument("HubGraphIndex::build exceeds max 31-bit vector count");
        }
        if (dim > (1ULL << 20)) {
            throw std::invalid_argument("HubGraphIndex::build exceeds max supported dimension");
        }
        if (num_vectors > static_cast<size_t>(-1) / dim) {
            throw std::overflow_error("HubGraphIndex::build input size overflow");
        }
        const size_t total_floats = num_vectors * dim;
        for (size_t i = 0; i < total_floats; ++i) {
            if (!std::isfinite(base_f32[i])) {
                throw std::invalid_argument("HubGraphIndex::build rejected NaN/Inf input value");
            }
        }
        const auto t_start = std::chrono::steady_clock::now();
        cfg_ = cfg_in;
        num_vectors_ = num_vectors;
        dim_ = dim;
        loaded_format_version_ = kFormatVersionV400;

        // Step 1: Encode all vectors into Plane-0 + 64B-aligned u4_nibbles (+ optional Nested8 residual).
        RaBitQParams qp;
        qp.eps_data = cfg_.eps_data;
        qp.eps_query = cfg_.eps_query;
        qp.quant_seed = cfg_.quant_seed;
        qp.use_optimal_clipping = cfg_.use_optimal_clipping;
        qp.build_fastscan_layout = false;
        qp.build_ex3_layout = false;
        codec_.build(base_f32, num_vectors, dim, qp, cfg_.build_nested8);

        const size_t d_pad = codec_.d_pad();
        d_prefix_ = (d_pad >= 512) ? std::min<size_t>(kTurboSlicePrefixDims, d_pad) : 0U;
        hub_uses_turboslice_ = (d_pad >= 512);
        hub_kernel_ = resolve_kernel(KernelKind::Auto, d_pad);

        // Auto degree: 32 for D_pad <= 256, 48 for D_pad >= 512.
        if (cfg_.R == 0) {
            cfg_.R = (d_pad <= 256) ? 32U : 48U;
        }
        if (cfg_.R > 64) {
            throw std::invalid_argument("HubGraphIndex requires 1 <= R <= 64");
        }
        effective_R_ = cfg_.R;

        // Step 2: Medoid entry point (node closest to dataset centroid).
        ep_ = 0;
        float best_c_dist = codec_.f_add(0);
        for (size_t id = 1; id < num_vectors; ++id) {
            const float d = codec_.f_add(static_cast<uint32_t>(id));
            if (d < best_c_dist) {
                best_c_dist = d;
                ep_ = static_cast<uint32_t>(id);
            }
        }

        const uint32_t n_threads = (cfg_.build_threads > 0)
                                       ? cfg_.build_threads
                                       : std::min<uint32_t>(8U, std::max<uint32_t>(1U, std::thread::hardware_concurrency()));

        // Step 3: Build graph using PiPNN (default) or Vamana (for A/B comparisons).
        std::vector<std::vector<uint32_t>> adj;
        if (cfg_.builder == BuilderKind::PiPNN) {
            adj = build_pipnn_graph(n_threads, d_pad);
            if (cfg_.polish_l > 0) {
                run_vamana_pass(adj, cfg_.polish_l, cfg_.alpha_pass2, n_threads, d_pad);
            }
        } else {
            adj = build_vamana_graph(n_threads, d_pad);
        }

        // Step 4: Hub-Selective Partial Co-Location.
        // High-D (D_pad >= 512): omit duplicated hub_words_ / hub_fastscan_ so HubColC stays compact
        // and aligns with TurboSlice prefix scoring directly from u4_nibbles.
        // Also never truncate edges when deg > 32 (keep overflow nodes in compressed CSR).
        std::vector<uint32_t> indeg(num_vectors, 0);
        for (size_t u = 0; u < num_vectors; ++u) {
            for (uint32_t nb : adj[u]) {
                ++indeg[nb];
            }
        }

        std::vector<uint32_t> order(num_vectors);
        std::iota(order.begin(), order.end(), 0U);
        std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
            if (indeg[a] != indeg[b]) return indeg[a] > indeg[b];
            return a < b;
        });

        const float clamped_ratio = std::clamp(cfg_.hub_ratio, 0.0f, 1.0f);
        const size_t target_hubs = std::min(
            num_vectors, static_cast<size_t>(std::llround(static_cast<double>(num_vectors) * clamped_ratio)));

        hub_slot_.allocate(num_vectors);
        for (size_t id = 0; id < num_vectors; ++id) {
            hub_slot_[id] = -1;
        }

        std::vector<uint32_t> chosen_hubs;
        chosen_hubs.reserve(target_hubs);
        for (size_t i = 0; i < num_vectors && chosen_hubs.size() < target_hubs; ++i) {
            const uint32_t v = order[i];
            if (adj[v].size() <= 32U) {
                chosen_hubs.push_back(v);
            }
        }
        num_hubs_ = chosen_hubs.size();
        hub_meta_.allocate(num_hubs_);

        const size_t num_words = codec_.num_words();
        const size_t num_groups4 = codec_.num_groups4();
        if (hub_uses_turboslice_) {
            hub_fastscan_.reset();
            hub_words_.reset();
        } else if (hub_kernel_ == KernelKind::Split256) {
            hub_fastscan_.allocate(num_hubs_ * num_groups4 * 16);
            hub_words_.reset();
        } else {
            hub_words_.allocate(num_hubs_ * 32 * num_words);
            hub_fastscan_.reset();
        }

        for (size_t h = 0; h < num_hubs_; ++h) {
            const uint32_t v = chosen_hubs[h];
            hub_slot_[v] = static_cast<int32_t>(h);

            HubMetaBlock& hm = hub_meta_[h];
            const auto& nbrs = adj[v];
            const uint32_t deg = static_cast<uint32_t>(std::min<size_t>(nbrs.size(), 32));
            hm.valid_deg = static_cast<uint8_t>(deg);

            for (uint32_t lane = 0; lane < deg; ++lane) {
                const uint32_t nb = nbrs[lane];
                hm.neighbor_ids[lane] = nb;
                hm.f_add[lane] = codec_.f_add(nb);
                hm.f_rescale[lane] = codec_.f_rescale(nb);
                hm.f_error_base[lane] = codec_.f_error_base(nb);
                hm.popcnt_b[lane] = codec_.popcnt_b(nb);

                if (!hub_uses_turboslice_) {
                    const uint64_t* src_w = codec_.vec_words(nb);
                    if (hub_kernel_ == KernelKind::Split256) {
                        uint8_t* blk_fs = hub_fastscan_.data() + h * num_groups4 * 16;
                        const bool is_high = (lane >= 16);
                        const size_t byte_off = is_high ? (lane - 16) : lane;
                        const uint32_t shift = is_high ? 4U : 0U;
                        for (size_t g = 0; g < num_groups4; ++g) {
                            const size_t bi = g * 4;
                            const uint64_t w = src_w[bi >> 6];
                            const uint32_t bit_off = static_cast<uint32_t>(bi & 63);
                            const uint8_t nib = static_cast<uint8_t>((w >> bit_off) & 0x0FULL);
                            blk_fs[g * 16 + byte_off] |= static_cast<uint8_t>(nib << shift);
                        }
                    } else {
                        uint64_t* dst_w = hub_words_.data() + (h * 32 + lane) * num_words;
                        std::memcpy(dst_w, src_w, num_words * sizeof(uint64_t));
                    }
                }
            }
            for (uint32_t lane = deg; lane < 32; ++lane) {
                hm.neighbor_ids[lane] = std::numeric_limits<uint32_t>::max();
            }
        }

        std::vector<std::vector<uint32_t>> cold_adj(num_vectors);
        for (size_t u = 0; u < num_vectors; ++u) {
            if (hub_slot_[u] < 0) {
                cold_adj[u] = adj[u];
            }
        }
        csr_.build(cold_adj);

        const auto t_end = std::chrono::steady_clock::now();
        build_seconds_ = std::chrono::duration<double>(t_end - t_start).count();
        return build_seconds_;
    }

    // Save in BitStrata v4.0 ("BSTRv400") format.
    void save_index(const std::string& path) const {
        std::ofstream os(path, std::ios::binary | std::ios::trunc);
        if (!os) {
            throw std::runtime_error("Failed to open index file for writing: " + path);
        }
        os.write(kMagicV400, sizeof(kMagicV400));
        const uint32_t hdr_u32[10] = {
            kFormatVersionV400,
            static_cast<uint32_t>(dim_),
            static_cast<uint32_t>(codec_.d_pad()),
            ep_,
            static_cast<uint32_t>(hub_kernel_),
            effective_R_,
            static_cast<uint32_t>(d_prefix_),
            codec_.has_nested8() ? 1U : 0U,
            static_cast<uint32_t>(cfg_.builder),
            hub_uses_turboslice_ ? 1U : 0U,
        };
        os.write(reinterpret_cast<const char*>(hdr_u32), sizeof(hdr_u32));
        const uint64_t hdr_u64[2] = {
            static_cast<uint64_t>(num_vectors_),
            static_cast<uint64_t>(num_hubs_),
        };
        os.write(reinterpret_cast<const char*>(hdr_u64), sizeof(hdr_u64));
        os.write(reinterpret_cast<const char*>(&cfg_), sizeof(cfg_));
        os.write(reinterpret_cast<const char*>(&build_seconds_), sizeof(build_seconds_));

        codec_.write_binary_v4(os);
        csr_.write_binary(os);
        hub_slot_.write_binary(os);
        hub_meta_.write_binary(os);
        hub_fastscan_.write_binary(os);
        hub_words_.write_binary(os);
        if (!os) {
            throw std::runtime_error("I/O error writing index file: " + path);
        }
    }

    // Load seamlessly from either BSTRv400 or legacy BSTRv310 indexes with strict untrusted-file
    // validation and strong exception safety (parse into temp before committing).
    void load_index(const std::string& path) {
        std::ifstream is(path, std::ios::binary);
        if (!is) {
            throw std::runtime_error("Failed to open index file for reading: " + path);
        }
        is.seekg(0, std::ios::end);
        const std::streamoff end_pos = is.tellg();
        if (end_pos < static_cast<std::streamoff>(8)) {
            throw std::runtime_error("Truncated or invalid BitStrata index file size: " + path);
        }
        const uint64_t file_size = static_cast<uint64_t>(end_pos);
        is.seekg(0, std::ios::beg);

        auto rem_bytes = [&]() -> uint64_t {
            const std::streamoff cur = is.tellg();
            if (cur < 0 || static_cast<uint64_t>(cur) > file_size) {
                return 0;
            }
            return file_size - static_cast<uint64_t>(cur);
        };

        char magic[8] = {};
        if (!is.read(magic, sizeof(magic))) {
            throw std::runtime_error("Truncated BitStrata index magic: " + path);
        }

        HubGraphIndex tmp;
        if (std::memcmp(magic, kMagicV400, sizeof(kMagicV400)) == 0) {
            uint32_t hdr_u32[10] = {};
            uint64_t hdr_u64[2] = {};
            const uint64_t hdr_need = sizeof(hdr_u32) + sizeof(hdr_u64) + sizeof(tmp.cfg_) + sizeof(tmp.build_seconds_);
            if (rem_bytes() < hdr_need ||
                !is.read(reinterpret_cast<char*>(hdr_u32), sizeof(hdr_u32)) ||
                !is.read(reinterpret_cast<char*>(hdr_u64), sizeof(hdr_u64)) ||
                !is.read(reinterpret_cast<char*>(&tmp.cfg_), sizeof(tmp.cfg_)) ||
                !is.read(reinterpret_cast<char*>(&tmp.build_seconds_), sizeof(tmp.build_seconds_))) {
                throw std::runtime_error("Truncated BitStrata v4.0 index header: " + path);
            }
            if (hdr_u32[0] != kFormatVersionV400) {
                throw std::runtime_error("Unsupported BitStrata v4.0 index version");
            }
            if (hdr_u32[1] == 0 || hdr_u32[1] > (1U << 20)) {
                throw std::runtime_error("Corrupt BitStrata v4.0 index dimension");
            }
            if (hdr_u64[0] == 0 || hdr_u64[0] > static_cast<uint64_t>(0x7FFFFFFFU)) {
                throw std::runtime_error("Corrupt BitStrata v4.0 index vector count");
            }
            if (hdr_u64[1] > hdr_u64[0]) {
                throw std::runtime_error("Corrupt BitStrata v4.0 index hub_count > num_vectors");
            }
            if (hdr_u32[3] >= hdr_u64[0]) {
                throw std::runtime_error("Corrupt BitStrata v4.0 medoid out of bounds");
            }
            if (hdr_u32[4] > static_cast<uint32_t>(KernelKind::Auto)) {
                throw std::runtime_error("Corrupt BitStrata v4.0 kernel kind");
            }
            if (hdr_u32[5] == 0 || hdr_u32[5] > 64U) {
                throw std::runtime_error("Corrupt BitStrata v4.0 degree out of bounds");
            }
            if (hdr_u32[2] != static_cast<uint32_t>(compute_d_pad(hdr_u32[1]))) {
                throw std::runtime_error("Corrupt BitStrata v4.0 d_pad mismatch");
            }
            tmp.dim_ = static_cast<size_t>(hdr_u32[1]);
            tmp.ep_ = hdr_u32[3];
            tmp.hub_kernel_ = static_cast<KernelKind>(hdr_u32[4]);
            tmp.effective_R_ = hdr_u32[5];
            tmp.d_prefix_ = static_cast<size_t>(hdr_u32[6]);
            const bool has_nested8 = (hdr_u32[7] != 0U);
            tmp.hub_uses_turboslice_ = (hdr_u32[9] != 0U);
            tmp.num_vectors_ = static_cast<size_t>(hdr_u64[0]);
            tmp.num_hubs_ = static_cast<size_t>(hdr_u64[1]);

            tmp.codec_.read_binary_v4(is, has_nested8, rem_bytes());
            if (tmp.codec_.num_vectors() != tmp.num_vectors_ || tmp.codec_.dim() != tmp.dim_) {
                throw std::runtime_error("Corrupt BitStrata v4.0 codec geometry mismatch");
            }
            tmp.csr_.read_binary(is, rem_bytes(), tmp.num_vectors_);
            tmp.hub_slot_.read_binary(is, rem_bytes());
            tmp.hub_meta_.read_binary(is, rem_bytes());
            tmp.hub_fastscan_.read_binary(is, rem_bytes());
            tmp.hub_words_.read_binary(is, rem_bytes());
            tmp.loaded_format_version_ = kFormatVersionV400;
        } else if (std::memcmp(magic, kMagicV310, sizeof(kMagicV310)) == 0) {
            uint32_t hdr_u32[5] = {};
            uint64_t hdr_u64[2] = {};
            LegacyHubGraphConfigV31 legacy_cfg{};
            const uint64_t hdr_need = sizeof(hdr_u32) + sizeof(hdr_u64) + sizeof(legacy_cfg) + sizeof(tmp.build_seconds_);
            if (rem_bytes() < hdr_need ||
                !is.read(reinterpret_cast<char*>(hdr_u32), sizeof(hdr_u32)) ||
                !is.read(reinterpret_cast<char*>(hdr_u64), sizeof(hdr_u64)) ||
                !is.read(reinterpret_cast<char*>(&legacy_cfg), sizeof(legacy_cfg)) ||
                !is.read(reinterpret_cast<char*>(&tmp.build_seconds_), sizeof(tmp.build_seconds_))) {
                throw std::runtime_error("Truncated BitStrata v3.1 index header: " + path);
            }
            if (hdr_u32[0] != kFormatVersionV310) {
                throw std::runtime_error("Unsupported BitStrata v3.1 index version");
            }
            if (hdr_u32[1] == 0 || hdr_u32[1] > (1U << 20)) {
                throw std::runtime_error("Corrupt BitStrata v3.1 index dimension");
            }
            if (hdr_u64[0] == 0 || hdr_u64[0] > static_cast<uint64_t>(0x7FFFFFFFU)) {
                throw std::runtime_error("Corrupt BitStrata v3.1 index vector count");
            }
            if (hdr_u64[1] > hdr_u64[0]) {
                throw std::runtime_error("Corrupt BitStrata v3.1 index hub_count > num_vectors");
            }
            if (hdr_u32[3] >= hdr_u64[0]) {
                throw std::runtime_error("Corrupt BitStrata v3.1 medoid out of bounds");
            }
            if (hdr_u32[4] > static_cast<uint32_t>(KernelKind::Auto)) {
                throw std::runtime_error("Corrupt BitStrata v3.1 kernel kind");
            }
            if (hdr_u32[2] != static_cast<uint32_t>(compute_d_pad(hdr_u32[1]))) {
                throw std::runtime_error("Corrupt BitStrata v3.1 d_pad mismatch");
            }
            tmp.dim_ = static_cast<size_t>(hdr_u32[1]);
            tmp.ep_ = hdr_u32[3];
            tmp.hub_kernel_ = static_cast<KernelKind>(hdr_u32[4]);
            tmp.num_vectors_ = static_cast<size_t>(hdr_u64[0]);
            tmp.num_hubs_ = static_cast<size_t>(hdr_u64[1]);
            tmp.effective_R_ = legacy_cfg.R;

            tmp.cfg_.R = legacy_cfg.R;
            tmp.cfg_.L_build = legacy_cfg.L_build;
            tmp.cfg_.alpha_pass1 = legacy_cfg.alpha_pass1;
            tmp.cfg_.alpha_pass2 = legacy_cfg.alpha_pass2;
            tmp.cfg_.hub_ratio = legacy_cfg.hub_ratio;
            tmp.cfg_.seed = legacy_cfg.seed;
            tmp.cfg_.build_threads = legacy_cfg.build_threads;
            tmp.cfg_.use_optimal_clipping = legacy_cfg.use_optimal_clipping;
            tmp.cfg_.eps_data = legacy_cfg.eps_data;
            tmp.cfg_.eps_query = legacy_cfg.eps_query;
            tmp.cfg_.quant_seed = legacy_cfg.quant_seed;
            tmp.cfg_.builder = BuilderKind::Vamana;
            tmp.cfg_.build_nested8 = false;
            tmp.cfg_.polish_l = 0;

            tmp.codec_.read_binary(is, rem_bytes());
            if (tmp.codec_.num_vectors() != tmp.num_vectors_ || tmp.codec_.dim() != tmp.dim_) {
                throw std::runtime_error("Corrupt BitStrata v3.1 codec geometry mismatch");
            }
            tmp.csr_.read_binary(is, rem_bytes(), tmp.num_vectors_);
            tmp.hub_slot_.read_binary(is, rem_bytes());
            tmp.hub_meta_.read_binary(is, rem_bytes());
            tmp.hub_fastscan_.read_binary(is, rem_bytes());
            tmp.hub_words_.read_binary(is, rem_bytes());
            tmp.d_prefix_ = (tmp.codec_.d_pad() >= 512)
                                ? std::min<size_t>(kTurboSlicePrefixDims, tmp.codec_.d_pad())
                                : 0U;
            tmp.hub_uses_turboslice_ = tmp.hub_words_.empty() && tmp.hub_fastscan_.empty() &&
                                       (tmp.codec_.d_pad() >= 512);
            tmp.loaded_format_version_ = kFormatVersionV310;
        } else {
            throw std::runtime_error("Invalid BitStrata index magic (expected BSTRv400 or BSTRv310): " + path);
        }

        // Strict hub metadata & slot bounds verification (zero hot-loop cost).
        if (tmp.hub_slot_.size() != tmp.num_vectors_) {
            throw std::runtime_error("Corrupt BitStrata hub_slot size mismatch");
        }
        if (tmp.hub_meta_.size() != tmp.num_hubs_) {
            throw std::runtime_error("Corrupt BitStrata hub_meta size mismatch");
        }
        for (size_t u = 0; u < tmp.num_vectors_; ++u) {
            const int32_t slot = tmp.hub_slot_[u];
            if (slot < -1 || (slot >= 0 && static_cast<size_t>(slot) >= tmp.num_hubs_)) {
                throw std::runtime_error("Corrupt BitStrata hub_slot entry out of bounds");
            }
        }
        if (!tmp.hub_fastscan_.empty() &&
            tmp.hub_fastscan_.size() != tmp.num_hubs_ * tmp.codec_.num_groups4() * 16) {
            throw std::runtime_error("Corrupt BitStrata hub_fastscan size mismatch");
        }
        if (!tmp.hub_words_.empty() &&
            tmp.hub_words_.size() != tmp.num_hubs_ * 32 * tmp.codec_.num_words()) {
            throw std::runtime_error("Corrupt BitStrata hub_words size mismatch");
        }
        for (size_t h = 0; h < tmp.num_hubs_; ++h) {
            const HubMetaBlock& hm = tmp.hub_meta_[h];
            if (hm.valid_deg > 32U) {
                throw std::runtime_error("Corrupt BitStrata hub valid_deg > 32");
            }
            for (uint32_t lane = 0; lane < static_cast<uint32_t>(hm.valid_deg); ++lane) {
                if (static_cast<size_t>(hm.neighbor_ids[lane]) >= tmp.num_vectors_) {
                    throw std::runtime_error("Corrupt BitStrata hub neighbor ID out of bounds");
                }
            }
        }
        *this = std::move(tmp);
    }

    // Legacy v3.1 writer helper used in tests to prove strict BSTRv310 backward compatibility.
    void save_index_legacy_v310(const std::string& path) const {
        std::ofstream os(path, std::ios::binary | std::ios::trunc);
        if (!os) {
            throw std::runtime_error("Failed to open legacy index file for writing: " + path);
        }
        os.write(kMagicV310, sizeof(kMagicV310));
        const uint32_t hdr_u32[5] = {
            kFormatVersionV310,
            static_cast<uint32_t>(dim_),
            static_cast<uint32_t>(codec_.d_pad()),
            ep_,
            static_cast<uint32_t>(hub_kernel_),
        };
        os.write(reinterpret_cast<const char*>(hdr_u32), sizeof(hdr_u32));
        const uint64_t hdr_u64[2] = {
            static_cast<uint64_t>(num_vectors_),
            static_cast<uint64_t>(num_hubs_),
        };
        os.write(reinterpret_cast<const char*>(hdr_u64), sizeof(hdr_u64));
        LegacyHubGraphConfigV31 legacy_cfg{};
        legacy_cfg.R = effective_R_;
        legacy_cfg.L_build = cfg_.L_build;
        legacy_cfg.alpha_pass1 = cfg_.alpha_pass1;
        legacy_cfg.alpha_pass2 = cfg_.alpha_pass2;
        legacy_cfg.hub_ratio = cfg_.hub_ratio;
        legacy_cfg.seed = cfg_.seed;
        legacy_cfg.build_threads = cfg_.build_threads;
        legacy_cfg.use_optimal_clipping = cfg_.use_optimal_clipping;
        legacy_cfg.eps_data = cfg_.eps_data;
        legacy_cfg.eps_query = cfg_.eps_query;
        legacy_cfg.quant_seed = cfg_.quant_seed;
        os.write(reinterpret_cast<const char*>(&legacy_cfg), sizeof(legacy_cfg));
        os.write(reinterpret_cast<const char*>(&build_seconds_), sizeof(build_seconds_));

        codec_.write_binary(os);
        csr_.write_binary(os);
        hub_slot_.write_binary(os);
        hub_meta_.write_binary(os);
        hub_fastscan_.write_binary(os);
        hub_words_.write_binary(os);
        if (!os) {
            throw std::runtime_error("I/O error writing legacy index file: " + path);
        }
    }

    HubIndexMemory index_memory_bytes() const noexcept {
        HubIndexMemory m;
        m.plane0_bytes = codec_.plane0_bytes();
        m.plane1_bytes = codec_.plane1_bytes();
        m.nested8_bytes = codec_.nested8_bytes();
        m.metadata_bytes = codec_.metadata_bytes() + hub_slot_.size_bytes();
        m.hub_coloc_bytes = hub_meta_.size_bytes() + hub_fastscan_.size_bytes() + hub_words_.size_bytes();
        m.csr_bytes = csr_.total_bytes();
        m.csr_raw_adj_bytes = csr_.raw_adj_bytes();
        m.total_index_bytes = m.plane0_bytes + m.plane1_bytes + m.nested8_bytes +
                              m.metadata_bytes + m.hub_coloc_bytes + m.csr_bytes;
        m.csr_compression_ratio = csr_.csr_compression_ratio();
        m.num_hubs = num_hubs_;
        m.num_cold = num_vectors_ - num_hubs_;
        return m;
    }

    // Zero-Allocation 4-Bit Beam Search with L1D Visited Hash Set, 8B BeamEntry,
    // Low-D Direct Cold-Node Path, High-D TurboSlice Prefix-4-Bit Filter,
    // Fixed Elastic Convergence Termination, and Optional Nested8 / FP32 Reranking.
    GraphQueryStats search_graph_one(const float* query,
                                     uint64_t query_id,
                                     const GraphSearchConfig& cfg,
                                     GraphQueryWorkspace& ws,
                                     Candidate* out_topk,
                                     const float* optional_raw_fp32 = nullptr) const noexcept {
        GraphQueryStats st;
        const auto t0 = std::chrono::steady_clock::now();

        const uint32_t k = std::clamp<uint32_t>(
            cfg.k, 1U, static_cast<uint32_t>(GraphQueryWorkspace::kMaxK));
        const uint32_t ef_max = std::clamp<uint32_t>(
            std::max<uint32_t>(k, cfg.ef_max), 1U, static_cast<uint32_t>(GraphQueryWorkspace::kMaxEf));
        const uint32_t ef_min = std::clamp<uint32_t>(std::max<uint32_t>(k, cfg.ef_min), 1U, ef_max);
        const uint32_t ef_cap = ef_max;
        const size_t d_pad = codec_.d_pad();
        const bool is_high_d = (d_pad >= 512U);
        const uint32_t eff_ef_min =
            is_high_d ? std::max<uint32_t>(ef_min, (ef_max * 3U) / 4U)
                      : std::max<uint32_t>(ef_min, (ef_max * 3U) / 10U);
        const uint32_t eff_patience =
            is_high_d ? std::max<uint32_t>(cfg.patience, ef_max / 2U)
                      : std::max<uint32_t>(cfg.patience, ef_max / 8U);
        const uint32_t watch_k = ef_cap;
        PrefilterMode eff_prefilter = cfg.prefilter;
        if (eff_prefilter == PrefilterMode::Auto) {
            if (cfg.direct_cold == DirectCold4BitMode::On) {
                eff_prefilter = PrefilterMode::None;
            } else if (cfg.direct_cold == DirectCold4BitMode::Off && d_pad >= 512) {
                eff_prefilter = PrefilterMode::TurboSlice;
            } else if (cfg.direct_cold == DirectCold4BitMode::Off) {
                eff_prefilter = PrefilterMode::Plane0;
            } else {
                eff_prefilter = (d_pad >= 512) ? PrefilterMode::TurboSlice : PrefilterMode::None;
            }
        }
        const bool use_turboslice = (eff_prefilter == PrefilterMode::TurboSlice) && (d_pad >= 128);
        const bool use_plane0_cold = (eff_prefilter == PrefilterMode::Plane0);
        const size_t prefix_dims = use_turboslice
                                       ? ((d_prefix_ > 0 && d_prefix_ < d_pad)
                                              ? d_prefix_
                                              : std::min<size_t>(kTurboSlicePrefixDims, d_pad / 2))
                                       : 0U;
        const size_t prefix_chunks = prefix_dims / 64;
        const float slice_std_factor =
            (use_turboslice && prefix_dims > 0 && prefix_dims < d_pad)
                ? std::sqrt(static_cast<float>(d_pad - prefix_dims) /
                            (static_cast<float>(d_pad) * static_cast<float>(prefix_dims)))
                : 0.0f;

        ws.visited.reset();

        const QueryQuantized qq = codec_.prepare_query_i8(
            query, query_id, cfg.b_q, cfg.legacy_deterministic_mode,
            ws.q_rot.data(), ws.q_u.data(), ws.q_i8.data(), prefix_dims);

        const KernelKind eff_kernel = resolve_kernel(cfg.kernel, d_pad);
        const bool hub_can_fastscan = (!hub_uses_turboslice_ && !hub_fastscan_.empty() &&
                                       hub_kernel_ == KernelKind::Split256);
        const bool hub_can_vpop = (!hub_uses_turboslice_ && !hub_words_.empty() &&
                                   hub_kernel_ == KernelKind::Vpopcnt);

        if ((eff_kernel == KernelKind::Split256 && !hub_uses_turboslice_) || hub_can_fastscan) {
            build_fastscan_lut(ws.q_u.data(), d_pad, ws.lut_fastscan.data());
        }
        if (use_plane0_cold || hub_can_vpop || (eff_prefilter == PrefilterMode::Plane0 && num_hubs_ > 0)) {
            build_query_bitplanes(ws.q_u.data(), d_pad, cfg.b_q, ws.q_planes.data());
        }

        const float delta_q = qq.delta_q;
        const float v_l = qq.v_l;
        const float s_q_f = static_cast<float>(qq.s_q);
        const float d_pad_f = static_cast<float>(d_pad);
        const float inv_sqrt_d = qq.inv_sqrt_d;
        const float norm_q = qq.norm_q;
        const float g_add = qq.g_add;
        const float gate_scale = cfg.gate_gamma * norm_q;

        uint32_t beam_len = 0;
        uint32_t first_unexpanded = 0;

        auto insert_beam = [&](float d2_ex, uint32_t id) noexcept -> bool {
            if (ef_cap == 0U || ef_cap > GraphQueryWorkspace::kMaxEf) {
                return false;
            }
            if (beam_len >= ef_cap) {
                const size_t last_idx = static_cast<size_t>(ef_cap - 1U);
                if (!beam_better(d2_ex, id, ws.beam[last_idx])) {
                    return false;
                }
                size_t lo = 0;
                size_t hi = last_idx;
                while (lo < hi) {
                    const size_t mid = lo + ((hi - lo) >> 1);
                    if (beam_better(d2_ex, id, ws.beam[mid])) {
                        hi = mid;
                    } else {
                        lo = mid + 1;
                    }
                }
                if (lo < last_idx) {
                    std::memmove(&ws.beam[lo + 1], &ws.beam[lo],
                                 (last_idx - lo) * sizeof(BeamEntry));
                }
                ws.beam[lo].set(d2_ex, id);
                if (lo < static_cast<size_t>(first_unexpanded)) {
                    first_unexpanded = static_cast<uint32_t>(lo);
                }
                return lo < static_cast<size_t>(watch_k);
            }

            const size_t len = static_cast<size_t>(beam_len);
            size_t lo = 0;
            size_t hi = len;
            while (lo < hi) {
                const size_t mid = lo + ((hi - lo) >> 1);
                if (beam_better(d2_ex, id, ws.beam[mid])) {
                    hi = mid;
                } else {
                    lo = mid + 1;
                }
            }
            if (lo < len) {
                std::memmove(&ws.beam[lo + 1], &ws.beam[lo],
                             (len - lo) * sizeof(BeamEntry));
            }
            ws.beam[lo].set(d2_ex, id);
            ++beam_len;
            if (lo < static_cast<size_t>(first_unexpanded)) {
                first_unexpanded = static_cast<uint32_t>(lo);
            }
            return lo < static_cast<size_t>(watch_k);
        };

        auto eval_stage1 = [&](float f_add, float f_rescale, uint16_t pop_b, int32_t s_int) noexcept -> float {
            const float f_rescale_q = f_rescale * norm_q;
            const float pop_term = static_cast<float>(2 * static_cast<int32_t>(pop_b)) - d_pad_f;
            const float s_term = static_cast<float>(2 * s_int) - s_q_f;
            const float ip_hat = inv_sqrt_d * (delta_q * s_term + v_l * pop_term);
            return f_add + g_add + f_rescale_q * ip_hat;
        };

        auto prefetch_cand4 = [&](uint32_t id) noexcept {
#if defined(__SSE__) || defined(__x86_64__)
            const char* np = reinterpret_cast<const char*>(codec_.vec_nibbles(id));
            _mm_prefetch(np, _MM_HINT_T0);
            if (prefix_dims >= 128U) {
                _mm_prefetch(np + 64, _MM_HINT_T0);
            }
            _mm_prefetch(reinterpret_cast<const char*>(codec_.f_add_ptr(id)), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(codec_.f_rescale_ex_ptr(id)), _MM_HINT_T0);
#else
            (void)id;
#endif
        };

        auto score_unvis_list = [&](const uint32_t* ids, uint32_t cnt,
                                    bool beam_full_now, float beam_worst_now,
                                    bool& topk_changed_flag) noexcept {
            const uint32_t pf_init = std::min<uint32_t>(4U, cnt);
            for (uint32_t i = 0; i < pf_init; ++i) {
                prefetch_cand4(ids[i]);
            }
            for (uint32_t i = 0; i < cnt; ++i) {
                if (i + 4U < cnt) {
                    prefetch_cand4(ids[i + 4U]);
                }
                const uint32_t cid = ids[i];
                ++st.stage1_scored;
                float d2_ex = 0.0f;
                if (use_turboslice) {
                    const float cur_worst =
                        (beam_len >= ef_cap && ef_cap > 0U && ef_cap <= GraphQueryWorkspace::kMaxEf)
                            ? ws.beam[ef_cap - 1U].dist
                            : beam_worst_now;
                    const bool full_now = beam_full_now || (beam_len >= ef_cap);
                    if (!codec_.refine_turboslice_nibbles(cid, qq, ws.q_i8.data(),
                                                          prefix_chunks, cfg.slice_z,
                                                          slice_std_factor, full_now,
                                                          cur_worst, d2_ex)) {
                        continue;
                    }
                } else {
                    d2_ex = codec_.refine_stage2_nibbles(cid, qq, ws.q_i8.data());
                }
                ++st.stage2_refined;
                if (beam_len >= ef_cap && ef_cap > 0U && ef_cap <= GraphQueryWorkspace::kMaxEf) {
                    if (d2_ex > ws.beam[ef_cap - 1U].dist) continue;
                }
                if (insert_beam(d2_ex, cid)) {
                    topk_changed_flag = true;
                }
            }
        };

        // Seed entry point directly with exact 4-bit nibble distance.
        {
            (void)ws.visited.test_and_set(ep_);
            const float d2_ep = codec_.refine_stage2_nibbles(ep_, qq, ws.q_i8.data());
            (void)insert_beam(d2_ep, ep_);
            ++st.stage1_scored;
            ++st.stage2_refined;
        }

        uint32_t no_improve_hops = 0;
        float best_kth_dist = std::numeric_limits<float>::infinity();
        const size_t num_words = codec_.num_words();
        const size_t num_groups4 = codec_.num_groups4();

        while (st.hops < ef_max) {
            while (first_unexpanded < beam_len && ws.beam[first_unexpanded].is_expanded()) {
                ++first_unexpanded;
            }
            if (first_unexpanded >= beam_len) {
                break;
            }
            const uint32_t pick = first_unexpanded;

            // Fixed elastic early termination (v4.0):
            // - Never stops before eff_ef_min = max(ef_min, 0.30 * ef_max) or before beam is full.
            // - Never stops while unexpanded candidates remain closer than the current k-th result.
            // - Tracks genuine improvement across the full beam window (watch_k = ef_cap) with scaled patience.
            if (cfg.adaptive_ef && st.hops >= eff_ef_min && no_improve_hops >= eff_patience &&
                beam_len >= ef_cap && beam_len >= k &&
                ws.beam[pick].dist > ws.beam[k - 1U].dist) {
                break;
            }

            ws.beam[pick].mark_expanded();
            const uint32_t u = ws.beam[pick].id();
            ++first_unexpanded;
            ++st.hops;
            bool topk_changed = false;
            const uint32_t prev_beam_len = beam_len;

            const bool beam_full = (beam_len >= ef_cap && ef_cap > 0U && ef_cap <= GraphQueryWorkspace::kMaxEf);
            const float beam_worst = beam_full ? ws.beam[ef_cap - 1U].dist
                                               : std::numeric_limits<float>::infinity();

            const int32_t hslot = hub_slot_[u];
            if (hslot >= 0) {
                ++st.hub_hits;
                const size_t h = static_cast<size_t>(hslot);
                const HubMetaBlock& hm = hub_meta_[h];
                const uint32_t deg = static_cast<uint32_t>(hm.valid_deg);

                if (hub_can_fastscan && !use_turboslice && eff_prefilter != PrefilterMode::None) {
                    scan_block32_zen4_split256(hub_fastscan_.data() + h * num_groups4 * 16,
                                               num_groups4, ws.lut_fastscan.data(), ws.s_int);
                    uint32_t surv_count = 0;
                    for (uint32_t lane = 0; lane < deg; ++lane) {
                        const uint32_t nb = hm.neighbor_ids[lane];
                        if (ws.visited.test_and_set(nb)) continue;
                        ++st.stage1_scored;
                        const float d2_hat = eval_stage1(hm.f_add[lane], hm.f_rescale[lane],
                                                         hm.popcnt_b[lane], ws.s_int[lane]);
                        const float gate = beam_worst + gate_scale * hm.f_error_base[lane];
                        if (d2_hat < gate && surv_count < 32U) {
                            ws.surv_ids[surv_count++] = nb;
                        }
                    }
                    const uint32_t pf_init = std::min<uint32_t>(4U, surv_count);
                    for (uint32_t s = 0; s < pf_init; ++s) prefetch_cand4(ws.surv_ids[s]);
                    for (uint32_t s = 0; s < surv_count; ++s) {
                        if (s + 4U < surv_count) prefetch_cand4(ws.surv_ids[s + 4U]);
                        const uint32_t cid = ws.surv_ids[s];
                        const float d2_ex = codec_.refine_stage2_nibbles(cid, qq, ws.q_i8.data());
                        ++st.stage2_refined;
                        if (beam_len >= ef_cap && ef_cap > 0U && ef_cap <= GraphQueryWorkspace::kMaxEf) {
                            if (d2_ex > ws.beam[ef_cap - 1U].dist) continue;
                        }
                        if (insert_beam(d2_ex, cid)) topk_changed = true;
                    }
                } else if (hub_can_vpop && use_plane0_cold) {
                    scan_block32_avx512_vpopcnt(hub_words_.data() + h * 32 * num_words,
                                                num_words, ws.q_planes.data(), cfg.b_q, ws.s_int);
                    uint32_t surv_count = 0;
                    for (uint32_t lane = 0; lane < deg; ++lane) {
                        const uint32_t nb = hm.neighbor_ids[lane];
                        if (ws.visited.test_and_set(nb)) continue;
                        ++st.stage1_scored;
                        const float d2_hat = eval_stage1(hm.f_add[lane], hm.f_rescale[lane],
                                                         hm.popcnt_b[lane], ws.s_int[lane]);
                        const float gate = beam_worst + gate_scale * hm.f_error_base[lane];
                        if (d2_hat < gate && surv_count < 32U) {
                            ws.surv_ids[surv_count++] = nb;
                        }
                    }
                    const uint32_t pf_init = std::min<uint32_t>(4U, surv_count);
                    for (uint32_t s = 0; s < pf_init; ++s) prefetch_cand4(ws.surv_ids[s]);
                    for (uint32_t s = 0; s < surv_count; ++s) {
                        if (s + 4U < surv_count) prefetch_cand4(ws.surv_ids[s + 4U]);
                        const uint32_t cid = ws.surv_ids[s];
                        const float d2_ex = codec_.refine_stage2_nibbles(cid, qq, ws.q_i8.data());
                        ++st.stage2_refined;
                        if (beam_len >= ef_cap && ef_cap > 0U && ef_cap <= GraphQueryWorkspace::kMaxEf) {
                            if (d2_ex > ws.beam[ef_cap - 1U].dist) continue;
                        }
                        if (insert_beam(d2_ex, cid)) topk_changed = true;
                    }
                } else if (use_plane0_cold) {
                    // Explicit --prefilter plane0 on high-D TurboSlice hub index without duplicated hub_words_.
                    uint32_t unvis_cnt = 0;
                    for (uint32_t lane = 0; lane < deg; ++lane) {
                        const uint32_t nb = hm.neighbor_ids[lane];
                        if (!ws.visited.test_and_set(nb) && unvis_cnt < 32U) {
                            ws.unvis_buf[unvis_cnt++] = nb;
                        }
                    }
                    uint32_t surv_count = 0;
                    for (uint32_t i = 0; i < unvis_cnt; ++i) {
                        const uint32_t nb = ws.unvis_buf[i];
                        ++st.stage1_scored;
                        const int32_t s_nb = codec_.score_single_plane0_vpop(nb, ws.q_planes.data(), cfg.b_q);
                        const float d2_hat = eval_stage1(codec_.f_add(nb), codec_.f_rescale(nb),
                                                         codec_.popcnt_b(nb), s_nb);
                        const float gate = beam_worst + gate_scale * codec_.f_error_base(nb);
                        if (d2_hat < gate && surv_count < 32U) {
                            ws.surv_ids[surv_count++] = nb;
                        }
                    }
                    const uint32_t pf_init = std::min<uint32_t>(4U, surv_count);
                    for (uint32_t s = 0; s < pf_init; ++s) prefetch_cand4(ws.surv_ids[s]);
                    for (uint32_t s = 0; s < surv_count; ++s) {
                        if (s + 4U < surv_count) prefetch_cand4(ws.surv_ids[s + 4U]);
                        const uint32_t cid = ws.surv_ids[s];
                        const float d2_ex = codec_.refine_stage2_nibbles(cid, qq, ws.q_i8.data());
                        ++st.stage2_refined;
                        if (beam_len >= ef_cap && ef_cap > 0U && ef_cap <= GraphQueryWorkspace::kMaxEf) {
                            if (d2_ex > ws.beam[ef_cap - 1U].dist) continue;
                        }
                        if (insert_beam(d2_ex, cid)) topk_changed = true;
                    }
                } else {
                    // Hub TurboSlice (high-D) or direct 4-bit (prefilter=none).
                    uint32_t unvis_cnt = 0;
                    for (uint32_t lane = 0; lane < deg; ++lane) {
                        const uint32_t nb = hm.neighbor_ids[lane];
                        if (!ws.visited.test_and_set(nb) && unvis_cnt < 32U) {
                            ws.unvis_buf[unvis_cnt++] = nb;
                        }
                    }
                    score_unvis_list(ws.unvis_buf, unvis_cnt, beam_full, beam_worst, topk_changed);
                }
            } else if (!use_plane0_cold) {
                // Cold-node path: either Direct 4-bit (D_pad <= 256) or TurboSlice Prefix-4-bit (D_pad >= 512).
                const uint32_t deg = csr_.decode_neighbors(u, ws.nbr_buf);
                uint32_t unvis_cnt = 0;
                for (uint32_t j = 0; j < deg; ++j) {
                    const uint32_t nb = ws.nbr_buf[j];
                    if (!ws.visited.test_and_set(nb) && unvis_cnt < 64U) {
                        ws.unvis_buf[unvis_cnt++] = nb;
                    }
                }
                score_unvis_list(ws.unvis_buf, unvis_cnt, beam_full, beam_worst, topk_changed);
            } else {
                // Legacy Plane-0 two-stage cold-node path (--prefilter plane0 or --direct-cold 0 on low-D).
                const uint32_t deg = csr_.decode_neighbors(u, ws.nbr_buf);
                uint32_t unvis_cnt = 0;
                for (uint32_t j = 0; j < deg; ++j) {
                    const uint32_t nb = ws.nbr_buf[j];
                    if (!ws.visited.test_and_set(nb) && unvis_cnt < 64U) {
                        ws.unvis_buf[unvis_cnt++] = nb;
                    }
                }
                uint32_t surv_count = 0;
                for (uint32_t i = 0; i < unvis_cnt; ++i) {
#if defined(__SSE__) || defined(__x86_64__)
                    if (i + 2U < unvis_cnt) {
                        _mm_prefetch(reinterpret_cast<const char*>(codec_.vec_words(ws.unvis_buf[i + 2U])), _MM_HINT_T0);
                    }
#endif
                    const uint32_t nb = ws.unvis_buf[i];
                    ++st.stage1_scored;
                    const int32_t s_nb = codec_.score_single_plane0_vpop(nb, ws.q_planes.data(), cfg.b_q);
                    const float d2_hat = eval_stage1(codec_.f_add(nb), codec_.f_rescale(nb),
                                                     codec_.popcnt_b(nb), s_nb);
                    const float gate = beam_worst + gate_scale * codec_.f_error_base(nb);
                    if (d2_hat < gate && surv_count < 64U) {
                        ws.surv_ids[surv_count++] = nb;
                    }
                }
                const uint32_t pf_init = std::min<uint32_t>(4U, surv_count);
                for (uint32_t s = 0; s < pf_init; ++s) prefetch_cand4(ws.surv_ids[s]);
                for (uint32_t s = 0; s < surv_count; ++s) {
                    if (s + 4U < surv_count) prefetch_cand4(ws.surv_ids[s + 4U]);
                    const uint32_t cid = ws.surv_ids[s];
                    const float d2_ex = codec_.refine_stage2_nibbles(cid, qq, ws.q_i8.data());
                    ++st.stage2_refined;
                    if (beam_len >= ef_cap && ef_cap > 0U && ef_cap <= GraphQueryWorkspace::kMaxEf) {
                        if (d2_ex > ws.beam[ef_cap - 1U].dist) continue;
                    }
                    if (insert_beam(d2_ex, cid)) topk_changed = true;
                }
            }

            if (beam_len >= k) {
                const float cur_kth = ws.beam[k - 1U].dist;
                const bool rel_improved = (cur_kth < best_kth_dist * (1.0f - 1e-4f));
                if (rel_improved) {
                    best_kth_dist = cur_kth;
                }
                if (topk_changed || prev_beam_len < k || rel_improved) {
                    no_improve_hops = 0U;
                } else {
                    ++no_improve_hops;
                }
            } else {
                no_improve_hops = 0U;
            }
        }

        // Phase C: Reranking dispatch (auto -> fp32 if raw resident, else nested8 if available).
        RerankMode eff_rerank = cfg.rerank_mode;
        if (eff_rerank == RerankMode::Auto) {
            if (cfg.rerank_k > 0) {
                if (optional_raw_fp32 != nullptr) {
                    eff_rerank = RerankMode::Fp32;
                } else if (codec_.has_nested8()) {
                    eff_rerank = RerankMode::Nested8;
                } else {
                    eff_rerank = RerankMode::None;
                }
            } else {
                eff_rerank = RerankMode::None;
            }
        }

        if (cfg.rerank_k > 0 && eff_rerank == RerankMode::Fp32 && optional_raw_fp32 != nullptr) {
            const uint32_t rerank_n = std::min<uint32_t>(
                beam_len, std::max<uint32_t>(k, cfg.rerank_k));
            for (uint32_t i = 0; i < k; ++i) {
                ws.topk[i].dist = std::numeric_limits<float>::infinity();
                ws.topk[i].id = std::numeric_limits<uint32_t>::max();
            }
            for (uint32_t i = 0; i < rerank_n; ++i) {
                const uint32_t cid = ws.beam[i].id();
                const float exact_d2 = l2_sq_f32_simd(
                    optional_raw_fp32 + static_cast<size_t>(cid) * dim_, query, dim_);
                if (candidate_better(exact_d2, cid, ws.topk[k - 1])) {
                    uint32_t pos = k - 1;
                    while (pos > 0 && candidate_better(exact_d2, cid, ws.topk[pos - 1])) {
                        ws.topk[pos] = ws.topk[pos - 1];
                        --pos;
                    }
                    ws.topk[pos].dist = exact_d2;
                    ws.topk[pos].id = cid;
                }
            }
        } else if (cfg.rerank_k > 0 && eff_rerank == RerankMode::Nested8 && codec_.has_nested8()) {
            const uint32_t rerank_n = std::min<uint32_t>(
                beam_len, std::max<uint32_t>(k, cfg.rerank_k));
            for (uint32_t i = 0; i < k; ++i) {
                ws.topk[i].dist = std::numeric_limits<float>::infinity();
                ws.topk[i].id = std::numeric_limits<uint32_t>::max();
            }
            for (uint32_t i = 0; i < rerank_n; ++i) {
                const uint32_t cid = ws.beam[i].id();
                const float n8_d2 = codec_.refine_nested8(cid, qq, ws.q_i8.data());
                if (candidate_better(n8_d2, cid, ws.topk[k - 1])) {
                    uint32_t pos = k - 1;
                    while (pos > 0 && candidate_better(n8_d2, cid, ws.topk[pos - 1])) {
                        ws.topk[pos] = ws.topk[pos - 1];
                        --pos;
                    }
                    ws.topk[pos].dist = n8_d2;
                    ws.topk[pos].id = cid;
                }
            }
        } else {
            const uint32_t copy_n = std::min<uint32_t>(beam_len, k);
            for (uint32_t i = 0; i < copy_n; ++i) {
                ws.topk[i].dist = ws.beam[i].dist;
                ws.topk[i].id = ws.beam[i].id();
            }
            for (uint32_t i = copy_n; i < k; ++i) {
                ws.topk[i].dist = std::numeric_limits<float>::infinity();
                ws.topk[i].id = std::numeric_limits<uint32_t>::max();
            }
        }

        std::memcpy(out_topk, ws.topk, static_cast<size_t>(k) * sizeof(Candidate));
        const auto t1 = std::chrono::steady_clock::now();
        st.latency_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        return st;
    }

    // Zero-copy raw pointer batch search for C-ABI & Python ctypes bindings.
    void search_batch_raw(const float* queries_f32, size_t q_count,
                          const GraphSearchConfig& cfg,
                          Candidate* out_results,
                          const float* optional_raw_fp32 = nullptr) const {
        if (q_count == 0 || queries_f32 == nullptr || out_results == nullptr) {
            return;
        }
        const uint32_t k = cfg.k;
        const uint32_t n_threads = std::max<uint32_t>(
            1U, std::min<uint32_t>(cfg.threads, static_cast<uint32_t>(q_count)));
        const size_t chunk_size = (q_count <= 2000) ? 8U : 32U;
        std::atomic<size_t> next_idx{0};

        if (n_threads == 1) {
            GraphQueryWorkspace ws;
            ws.init(num_vectors_, codec_.d_pad(), codec_.num_words(), codec_.num_groups4(), cfg.b_q);
            for (size_t qi = 0; qi < q_count; ++qi) {
                (void)search_graph_one(
                    queries_f32 + qi * dim_, static_cast<uint64_t>(qi),
                    cfg, ws, out_results + qi * k, optional_raw_fp32);
            }
        } else {
            std::vector<std::thread> pool;
            pool.reserve(n_threads);
            for (uint32_t tid = 0; tid < n_threads; ++tid) {
                pool.emplace_back([&]() {
                    GraphQueryWorkspace ws;
                    ws.init(num_vectors_, codec_.d_pad(), codec_.num_words(), codec_.num_groups4(), cfg.b_q);
                    while (true) {
                        const size_t start = next_idx.fetch_add(chunk_size, std::memory_order_relaxed);
                        if (start >= q_count) break;
                        const size_t end = std::min(q_count, start + chunk_size);
                        for (size_t qi = start; qi < end; ++qi) {
                            (void)search_graph_one(
                                queries_f32 + qi * dim_, static_cast<uint64_t>(qi),
                                cfg, ws, out_results + qi * k, optional_raw_fp32);
                        }
                    }
                });
            }
            for (auto& th : pool) th.join();
        }
    }

    // Dynamic atomic chunk stealing + alignas(64) workspaces/stats + 32-query unmeasured warmup.
    GraphSearchMetrics search_batch(const VectorSetF32& queries,
                                    const GraphSearchConfig& cfg,
                                    std::vector<Candidate>& out_results,
                                    const GroundTruthI32* gt = nullptr,
                                    const float* optional_raw_fp32 = nullptr) const {
        const size_t q_count = queries.count;
        const uint32_t k = cfg.k;
        out_results.assign(q_count * k, Candidate{});

        const uint32_t n_threads = std::max<uint32_t>(
            1U, std::min<uint32_t>(cfg.threads, static_cast<uint32_t>(std::max<size_t>(1, q_count))));

        std::vector<size_t> order(q_count);
        for (size_t i = 0; i < q_count; ++i) {
            order[i] = cfg.reverse_order ? (q_count - 1 - i) : i;
        }
        AlignedBuffer<GraphQueryStats> stats(q_count);

        // Fixed 32-query unmeasured warmup pass eliminates cold post-build TLB/cache dip.
        if (q_count > 0) {
            const size_t warmup_n = std::min<size_t>(32, q_count);
            GraphQueryWorkspace warm_ws;
            warm_ws.init(num_vectors_, codec_.d_pad(), codec_.num_words(), codec_.num_groups4(), cfg.b_q);
            std::vector<Candidate> warm_out(k);
            for (size_t wi = 0; wi < warmup_n; ++wi) {
                const size_t qi = order[wi];
                const GraphQueryStats ws_st = search_graph_one(
                    queries.row(qi), static_cast<uint64_t>(qi), cfg, warm_ws, warm_out.data(),
                    optional_raw_fp32);
                const uint64_t prev = g_bitstrata_dce_sink;
                g_bitstrata_dce_sink = prev ^ ws_st.stage1_scored ^ warm_out[0].id;
            }
        }

        const size_t chunk_size = (q_count <= 2000) ? 8U : 32U;
        std::atomic<size_t> next_idx{0};

        const auto wall_t0 = std::chrono::steady_clock::now();
        if (n_threads == 1) {
            GraphQueryWorkspace ws;
            ws.init(num_vectors_, codec_.d_pad(), codec_.num_words(), codec_.num_groups4(), cfg.b_q);
            for (size_t idx = 0; idx < q_count; ++idx) {
                const size_t qi = order[idx];
                stats[qi] = search_graph_one(queries.row(qi), static_cast<uint64_t>(qi),
                                             cfg, ws, out_results.data() + qi * k,
                                             optional_raw_fp32);
            }
        } else {
            std::vector<std::thread> pool;
            pool.reserve(n_threads);
            for (uint32_t tid = 0; tid < n_threads; ++tid) {
                pool.emplace_back([&]() {
                    GraphQueryWorkspace ws;
                    ws.init(num_vectors_, codec_.d_pad(), codec_.num_words(), codec_.num_groups4(), cfg.b_q);
                    while (true) {
                        const size_t start = next_idx.fetch_add(chunk_size, std::memory_order_relaxed);
                        if (start >= q_count) break;
                        const size_t end = std::min(q_count, start + chunk_size);
                        for (size_t idx = start; idx < end; ++idx) {
                            const size_t qi = order[idx];
                            stats[qi] = search_graph_one(queries.row(qi), static_cast<uint64_t>(qi),
                                                         cfg, ws, out_results.data() + qi * k,
                                                         optional_raw_fp32);
                        }
                    }
                });
            }
            for (auto& th : pool) th.join();
        }
        const auto wall_t1 = std::chrono::steady_clock::now();

        GraphSearchMetrics m;
        m.num_queries = q_count;
        m.build_seconds = build_seconds_;
        m.total_ms = std::chrono::duration<double, std::milli>(wall_t1 - wall_t0).count();

        std::vector<double> lats;
        std::vector<double> recalls;
        lats.reserve(q_count);
        recalls.reserve(q_count);

        uint64_t total_hops = 0;
        uint64_t total_hub_hits = 0;
        uint64_t total_s1 = 0;
        uint64_t total_s2 = 0;
        uint64_t checksum = 0;

        for (size_t qi = 0; qi < q_count; ++qi) {
            total_hops += stats[qi].hops;
            total_hub_hits += stats[qi].hub_hits;
            total_s1 += stats[qi].stage1_scored;
            total_s2 += stats[qi].stage2_refined;
            lats.push_back(stats[qi].latency_us);

            const Candidate* res = out_results.data() + qi * k;
            for (uint32_t j = 0; j < k; ++j) {
                checksum ^= (static_cast<uint64_t>(res[j].id) * 0x9E3779B97F4A7C15ULL) +
                            static_cast<uint64_t>(j + 1);
                uint32_t dbits = 0;
                std::memcpy(&dbits, &res[j].dist, sizeof(uint32_t));
                checksum = (checksum << 7) | (checksum >> 57);
                checksum ^= static_cast<uint64_t>(dbits);
            }

            if (gt != nullptr && qi < gt->count) {
                const size_t eval_k = std::min(static_cast<size_t>(k), gt->k);
                const int32_t* gt_row = gt->row(qi);
                size_t hits = 0;
                for (uint32_t j = 0; j < k; ++j) {
                    const int32_t pred = static_cast<int32_t>(res[j].id);
                    for (size_t g = 0; g < eval_k; ++g) {
                        if (gt_row[g] == pred) {
                            ++hits;
                            break;
                        }
                    }
                }
                recalls.push_back(static_cast<double>(hits) / static_cast<double>(eval_k));
            }
        }

        const uint64_t prev_sink = g_bitstrata_dce_sink;
        g_bitstrata_dce_sink = prev_sink ^ checksum;
        m.checksum = checksum;

        if (q_count > 0) {
            m.avg_hops = static_cast<double>(total_hops) / static_cast<double>(q_count);
            m.avg_stage2_per_query = static_cast<double>(total_s2) / static_cast<double>(q_count);
        }
        if (total_hops > 0) {
            m.hub_hit_pct = 100.0 * static_cast<double>(total_hub_hits) / static_cast<double>(total_hops);
        }
        if (total_s1 > 0) {
            m.stage2_ratio_pct = 100.0 * static_cast<double>(total_s2) / static_cast<double>(total_s1);
        }
        if (!lats.empty()) {
            double sum_u = 0.0;
            for (double v : lats) sum_u += v;
            m.avg_us = sum_u / static_cast<double>(lats.size());
            std::sort(lats.begin(), lats.end());
            const size_t p99_i = std::min(lats.size() - 1,
                                          static_cast<size_t>(std::floor(0.99 * static_cast<double>(lats.size()))));
            m.p99_us = lats[p99_i];
        }
        if (m.total_ms > 0.0) {
            m.qps = static_cast<double>(q_count) / (m.total_ms * 1e-3);
        }
        if (!recalls.empty()) {
            double sum_r = 0.0;
            for (double r : recalls) sum_r += r;
            m.recall_at_k = sum_r / static_cast<double>(recalls.size());
            std::sort(recalls.begin(), recalls.end());
            const size_t p01_i = std::min(recalls.size() - 1,
                                          static_cast<size_t>(std::floor(0.01 * static_cast<double>(recalls.size()))));
            m.tail_p99_recall_at_k = recalls[p01_i];
        }

        const MemoryUsageMiB mem = read_linux_memory_mib();
        m.vm_rss_mib = mem.vm_rss_mib;
        m.vm_hwm_mib = mem.vm_hwm_mib;
        return m;
    }

    const RaBitQIndex& codec() const noexcept { return codec_; }
    const CompressedCSR& csr() const noexcept { return csr_; }
    uint32_t medoid() const noexcept { return ep_; }
    uint32_t degree() const noexcept { return effective_R_; }
    size_t num_hubs() const noexcept { return num_hubs_; }
    size_t num_vectors() const noexcept { return num_vectors_; }
    size_t dim() const noexcept { return dim_; }
    size_t d_prefix() const noexcept { return d_prefix_; }
    uint32_t loaded_format_version() const noexcept { return loaded_format_version_; }
    bool hub_uses_turboslice() const noexcept { return hub_uses_turboslice_; }
    KernelKind hub_kernel() const noexcept { return hub_kernel_; }
    BuilderKind builder_kind() const noexcept { return cfg_.builder; }

private:
    // ========================================================================
    // PiPNN-Style Deterministic Partition-Local Fast Graph Builder (v4.0)
    // ========================================================================
    std::vector<std::vector<uint32_t>> build_pipnn_graph(uint32_t n_threads, size_t d_pad) {
        constexpr size_t kCMin = 64;
        constexpr size_t kCMax = 384;
        constexpr size_t kLeafK = 48;
        constexpr size_t kMaxDepth = 6;
        const uint32_t R = effective_R_;
        const float alpha = cfg_.alpha_pass2;

        // Phase 1: Deterministic Recursive Overlapping Ball Carving.
        struct PartJob {
            uint32_t depth = 0;
            uint32_t pid = 0;
            std::vector<uint32_t> pts;
        };

        std::vector<PartJob> current_level;
        {
            PartJob root;
            root.depth = 0;
            root.pid = 0;
            root.pts.resize(num_vectors_);
            std::iota(root.pts.begin(), root.pts.end(), 0U);
            current_level.push_back(std::move(root));
        }

        std::vector<std::vector<uint32_t>> leaves;
        uint32_t next_pid = 1U;

        auto push_chunked_leaves = [&](const std::vector<uint32_t>& pts) {
            const size_t stride = (kCMax > kCMin) ? (kCMax - kCMin) : kCMax;
            for (size_t start = 0; start < pts.size(); start += stride) {
                const size_t end = std::min(pts.size(), start + kCMax);
                leaves.emplace_back(pts.begin() + static_cast<std::ptrdiff_t>(start),
                                    pts.begin() + static_cast<std::ptrdiff_t>(end));
                if (end == pts.size()) break;
            }
        };

        while (!current_level.empty()) {
            std::vector<PartJob> next_level;
            for (auto& job : current_level) {
                const size_t n_pts = job.pts.size();
                if (n_pts <= kCMax) {
                    if (!job.pts.empty()) {
                        leaves.push_back(std::move(job.pts));
                    }
                    continue;
                }
                if (job.depth >= kMaxDepth) {
                    push_chunked_leaves(job.pts);
                    continue;
                }

                const size_t sq = static_cast<size_t>(std::sqrt(static_cast<double>(n_pts)));
                const size_t L = std::min<size_t>(n_pts, std::clamp<size_t>(sq, 8U, 64U));
                const size_t fanout = std::min<size_t>(
                    L, (job.depth == 0U) ? 4U : ((job.depth == 1U) ? 2U : 1U));

                // Deterministic leader selection seeded strictly by (seed, depth, pid).
                uint64_t rng = static_cast<uint64_t>(cfg_.seed) ^
                               (static_cast<uint64_t>(job.depth + 1U) * 0x9E3779B97F4A7C15ULL) ^
                               (static_cast<uint64_t>(job.pid + 1U) * 0xBF58476D1CE4E5B9ULL);
                std::vector<uint32_t> leaders;
                leaders.reserve(L);
                std::vector<uint8_t> chosen(n_pts, 0);
                while (leaders.size() < L) {
                    const size_t pick = static_cast<size_t>(splitmix64_next(rng) % n_pts);
                    if (!chosen[pick]) {
                        chosen[pick] = 1;
                        leaders.push_back(job.pts[pick]);
                    }
                }

                AlignedBuffer<int8_t> leader_g(L * d_pad);
                std::vector<int32_t> leader_sum_g(L, 0);
                std::vector<float> leader_f_add(L, 0.0f);
                std::vector<float> leader_scale(L, 0.0f);
                for (size_t li = 0; li < L; ++li) {
                    const uint32_t lid = leaders[li];
                    leader_sum_g[li] = unpack_u4_nibbles_to_centered_i8(
                        codec_.vec_nibbles(lid), d_pad, leader_g.data() + li * d_pad);
                    leader_f_add[li] = codec_.f_add(lid);
                    leader_scale[li] = -0.5f * codec_.f_rescale_ex(lid);
                }

                // Parallel top-fanout leader assignment (each i writes strictly to its own slot).
                std::vector<uint32_t> assign(n_pts * fanout, 0);
                auto assign_worker = [&](uint32_t tid) {
                    std::pair<float, uint32_t> best[4];
                    for (size_t i = tid; i < n_pts; i += n_threads) {
                        const uint32_t vid = job.pts[i];
                        for (size_t f = 0; f < fanout; ++f) {
                            best[f] = {std::numeric_limits<float>::infinity(),
                                       std::numeric_limits<uint32_t>::max()};
                        }
                        for (size_t li = 0; li < L; ++li) {
                            const float d = codec_.dist_u4_nibbles_from_centered_i8(
                                vid, leader_g.data() + li * d_pad, leader_sum_g[li],
                                leader_f_add[li], leader_scale[li]);
                            const auto lidx = static_cast<uint32_t>(li);
                            if (d < best[fanout - 1].first ||
                                (d == best[fanout - 1].first && lidx < best[fanout - 1].second)) {
                                size_t pos = fanout - 1;
                                while (pos > 0 &&
                                       (d < best[pos - 1].first ||
                                        (d == best[pos - 1].first && lidx < best[pos - 1].second))) {
                                    best[pos] = best[pos - 1];
                                    --pos;
                                }
                                best[pos] = {d, lidx};
                            }
                        }
                        for (size_t f = 0; f < fanout; ++f) {
                            assign[i * fanout + f] = best[f].second;
                        }
                    }
                };
                run_parallel(n_threads, (n_pts >= 128), assign_worker);

                // Deterministic bucket gather in original point order.
                std::vector<std::vector<uint32_t>> buckets(L);
                for (size_t i = 0; i < n_pts; ++i) {
                    const uint32_t vid = job.pts[i];
                    for (size_t f = 0; f < fanout; ++f) {
                        buckets[assign[i * fanout + f]].push_back(vid);
                    }
                }

                const size_t shrink_limit = (n_pts * 9U) / 10U;
                for (size_t li = 0; li < L; ++li) {
                    if (buckets[li].empty()) continue;
                    if (buckets[li].size() <= kCMax) {
                        leaves.push_back(std::move(buckets[li]));
                    } else if (buckets[li].size() >= shrink_limit) {
                        push_chunked_leaves(buckets[li]);
                    } else {
                        PartJob child;
                        child.depth = job.depth + 1U;
                        child.pid = next_pid++;
                        child.pts = std::move(buckets[li]);
                        next_level.push_back(std::move(child));
                    }
                }
            }
            current_level = std::move(next_level);
        }

        // Phase 2 (v4.1): Bounded-Memory Streaming Leaf All-Pairs + Deterministic Reservoir Merge.
        // Instead of materializing all leaf edges simultaneously (8.7–10.4 GiB peak on 1M datasets),
        // process leaves in deterministic batches of 256 into a fixed-capacity per-vertex reservoir
        // (cap = max(96, 2 * R), 8 B/entry => ~732 MiB contiguous for N=1M). 100% bit-exact 1T == 8T!
        struct LeafEdge {
            uint32_t src = 0;
            uint32_t dst = 0;
            float dist = 0.0f;
        };
        static_assert(sizeof(Candidate) == 8, "Candidate must be 8 bytes for bounded PiPNN reservoir");

        const size_t num_leaves = leaves.size();
        const size_t cand_cap = std::max<size_t>(96U, static_cast<size_t>(R) * 2U);
        constexpr size_t kLeafBatchSize = 256U;

        AlignedBuffer<Candidate> cand_pool(num_vectors_ * cand_cap);
        std::vector<uint32_t> cand_len(num_vectors_, 0U);

        std::vector<std::vector<LeafEdge>> batch_edges(std::min<size_t>(kLeafBatchSize, num_leaves));

        for (size_t b_start = 0; b_start < num_leaves; b_start += kLeafBatchSize) {
            const size_t b_end = std::min(num_leaves, b_start + kLeafBatchSize);
            const size_t b_len = b_end - b_start;
            for (size_t bi = 0; bi < b_len; ++bi) {
                batch_edges[bi].clear();
            }

            std::atomic<size_t> next_in_batch{0};
            auto leaf_worker = [&](uint32_t) {
                AlignedBuffer<int8_t> g_buf(kCMax * d_pad);
                std::vector<int32_t> sum_g(kCMax, 0);
                std::vector<float> f_add_l(kCMax, 0.0f);
                std::vector<float> scale_l(kCMax, 0.0f);
                std::vector<std::vector<std::pair<float, uint32_t>>> topk_l(kCMax);

                while (true) {
                    const size_t bi = next_in_batch.fetch_add(1, std::memory_order_relaxed);
                    if (bi >= b_len) break;
                    const auto& pts = leaves[b_start + bi];
                    const size_t m = pts.size();
                    if (m <= 1) continue;

                    for (size_t i = 0; i < m; ++i) {
                        const uint32_t vid = pts[i];
                        sum_g[i] = unpack_u4_nibbles_to_centered_i8(
                            codec_.vec_nibbles(vid), d_pad, g_buf.data() + i * d_pad);
                        f_add_l[i] = codec_.f_add(vid);
                        scale_l[i] = -0.5f * codec_.f_rescale_ex(vid);
                        topk_l[i].clear();
                        topk_l[i].reserve(std::min<size_t>(kLeafK + 1, m));
                    }

                    auto push_top = [&](std::vector<std::pair<float, uint32_t>>& list,
                                        float d, uint32_t id) noexcept {
                        if (list.size() < kLeafK) {
                            list.emplace_back(d, id);
                            size_t pos = list.size() - 1;
                            while (pos > 0 && (d < list[pos - 1].first ||
                                               (d == list[pos - 1].first && id < list[pos - 1].second))) {
                                list[pos] = list[pos - 1];
                                --pos;
                            }
                            list[pos] = {d, id};
                        } else if (d < list.back().first ||
                                   (d == list.back().first && id < list.back().second)) {
                            size_t pos = list.size() - 1;
                            while (pos > 0 && (d < list[pos - 1].first ||
                                               (d == list[pos - 1].first && id < list[pos - 1].second))) {
                                list[pos] = list[pos - 1];
                                --pos;
                            }
                            list[pos] = {d, id};
                        }
                    };

                    for (size_t i = 0; i < m; ++i) {
                        const int8_t* gi = g_buf.data() + i * d_pad;
                        const int32_t sg_i = sum_g[i];
                        const float fa_i = f_add_l[i];
                        const float sc_i = scale_l[i];
                        const uint32_t id_i = pts[i];
                        for (size_t j = i + 1; j < m; ++j) {
                            const uint32_t id_j = pts[j];
                            if (id_i == id_j) continue;
                            const float d = codec_.dist_u4_nibbles_from_centered_i8(
                                id_j, gi, sg_i, fa_i, sc_i);
                            push_top(topk_l[i], d, id_j);
                            push_top(topk_l[j], d, id_i);
                        }
                    }

                    auto& out = batch_edges[bi];
                    size_t total_e = 0;
                    for (size_t i = 0; i < m; ++i) total_e += topk_l[i].size();
                    out.reserve(total_e);
                    for (size_t i = 0; i < m; ++i) {
                        const uint32_t src = pts[i];
                        for (const auto& pr : topk_l[i]) {
                            out.push_back(LeafEdge{src, pr.second, pr.first});
                        }
                    }
                }
            };
            run_parallel(n_threads, (b_len >= 2), leaf_worker);

            // Deterministic merge of this batch strictly in leaf order into bounded reservoirs.
            for (size_t bi = 0; bi < b_len; ++bi) {
                for (const auto& e : batch_edges[bi]) {
                    if (e.dst == e.src) continue;
                    Candidate* slot = cand_pool.data() + static_cast<size_t>(e.src) * cand_cap;
                    uint32_t len = cand_len[e.src];
                    if (len == static_cast<uint32_t>(cand_cap) &&
                        !candidate_better(e.dist, e.dst, slot[len - 1U])) {
                        continue;
                    }
                    // Deduplicate existing neighbor ID; update only if strictly closer.
                    size_t dup_idx = static_cast<size_t>(len);
                    for (size_t p = 0; p < len; ++p) {
                        if (slot[p].id == e.dst) {
                            dup_idx = p;
                            break;
                        }
                    }
                    if (dup_idx < static_cast<size_t>(len)) {
                        if (e.dist < slot[dup_idx].dist) {
                            size_t pos = dup_idx;
                            while (pos > 0 && candidate_better(e.dist, e.dst, slot[pos - 1])) {
                                slot[pos] = slot[pos - 1];
                                --pos;
                            }
                            slot[pos].dist = e.dist;
                            slot[pos].id = e.dst;
                        }
                        continue;
                    }
                    // Binary-search sorted insertion position.
                    size_t lo = 0;
                    size_t hi = static_cast<size_t>(len);
                    while (lo < hi) {
                        const size_t mid = lo + ((hi - lo) >> 1);
                        if (candidate_better(e.dist, e.dst, slot[mid])) {
                            hi = mid;
                        } else {
                            lo = mid + 1;
                        }
                    }
                    if (len < static_cast<uint32_t>(cand_cap)) {
                        if (lo < static_cast<size_t>(len)) {
                            std::memmove(&slot[lo + 1], &slot[lo],
                                         (static_cast<size_t>(len) - lo) * sizeof(Candidate));
                        }
                        slot[lo].dist = e.dist;
                        slot[lo].id = e.dst;
                        cand_len[e.src] = len + 1U;
                    } else {
                        const size_t last = cand_cap - 1U;
                        if (lo < last) {
                            std::memmove(&slot[lo + 1], &slot[lo], (last - lo) * sizeof(Candidate));
                        }
                        slot[lo].dist = e.dist;
                        slot[lo].id = e.dst;
                    }
                }
                batch_edges[bi].clear();
            }
        }
        std::vector<std::vector<LeafEdge>>().swap(batch_edges);
        std::vector<std::vector<uint32_t>>().swap(leaves);

        // Parallel RobustPrune per vertex (100% deterministic over sorted deduplicated reservoirs).
        std::vector<std::vector<uint32_t>> adj(num_vectors_);
        auto prune_worker = [&](uint32_t tid) {
            AlignedBuffer<int8_t> prune_g(static_cast<size_t>(R) * d_pad);
            std::vector<int32_t> prune_sum_g(R, 0);
            std::vector<float> prune_f_add(R, 0.0f);
            std::vector<float> prune_scale(R, 0.0f);
            std::vector<std::pair<float, uint32_t>> uniq;
            uniq.reserve(cand_cap);

            for (size_t u = tid; u < num_vectors_; u += n_threads) {
                const uint32_t len = cand_len[u];
                if (len == 0U) continue;
                const Candidate* slot = cand_pool.data() + u * cand_cap;
                uniq.clear();
                for (uint32_t p = 0; p < len; ++p) {
                    uniq.emplace_back(slot[p].dist, slot[p].id);
                }
                adj[u] = robust_prune_nibbles(
                    uniq, alpha, R, d_pad,
                    prune_g.data(), prune_sum_g.data(), prune_f_add.data(), prune_scale.data());
            }
        };
        run_parallel(n_threads, (num_vectors_ >= 64), prune_worker);
        // Release bounded reservoir immediately before reverse-edge symmetrization.
        cand_pool.reset();
        std::vector<uint32_t>().swap(cand_len);

        // Deterministic reverse-edge addition & parallel prune.
        std::vector<std::vector<uint32_t>> rev_in(num_vectors_);
        for (size_t u = 0; u < num_vectors_; ++u) {
            for (uint32_t nb : adj[u]) {
                rev_in[nb].push_back(static_cast<uint32_t>(u));
            }
        }
        auto rev_worker = [&](uint32_t tid) {
            AlignedBuffer<int8_t> g_t(d_pad);
            AlignedBuffer<int8_t> prune_g(static_cast<size_t>(R) * d_pad);
            std::vector<int32_t> prune_sum_g(R, 0);
            std::vector<float> prune_f_add(R, 0.0f);
            std::vector<float> prune_scale(R, 0.0f);
            std::vector<std::pair<float, uint32_t>> rev_cands;

            for (size_t t = tid; t < num_vectors_; t += n_threads) {
                auto& rv = rev_in[t];
                if (rv.empty()) continue;
                std::sort(rv.begin(), rv.end());
                rv.erase(std::unique(rv.begin(), rv.end()), rv.end());
                bool modified = false;
                for (uint32_t src : rv) {
                    if (src == t) continue;
                    if (std::find(adj[t].begin(), adj[t].end(), src) == adj[t].end()) {
                        adj[t].push_back(src);
                        modified = true;
                    }
                }
                if (modified && adj[t].size() > R) {
                    const uint32_t tid32 = static_cast<uint32_t>(t);
                    const int32_t sum_g_t = unpack_u4_nibbles_to_centered_i8(
                        codec_.vec_nibbles(tid32), d_pad, g_t.data());
                    const float fa_t = codec_.f_add(tid32);
                    const float sc_t = -0.5f * codec_.f_rescale_ex(tid32);
                    rev_cands.clear();
                    rev_cands.reserve(adj[t].size());
                    for (uint32_t nb : adj[t]) {
                        const float d = codec_.dist_u4_nibbles_from_centered_i8(
                            nb, g_t.data(), sum_g_t, fa_t, sc_t);
                        rev_cands.emplace_back(d, nb);
                    }
                    adj[t] = robust_prune_nibbles(
                        rev_cands, alpha, R, d_pad,
                        prune_g.data(), prune_sum_g.data(), prune_f_add.data(), prune_scale.data());
                }
            }
        };
        run_parallel(n_threads, (num_vectors_ >= 64), rev_worker);

        // Phase 3: Global Connectivity Guarantee from medoid ep_.
        ensure_connected(adj, R, d_pad);
        return adj;
    }

    std::vector<std::vector<uint32_t>> build_vamana_graph(uint32_t n_threads, size_t d_pad) {
        const uint32_t R = effective_R_;
        const uint32_t init_deg = static_cast<uint32_t>(
            std::min<size_t>(R, num_vectors_ > 1 ? num_vectors_ - 1 : 0));
        std::vector<std::vector<uint32_t>> adj(num_vectors_);
        for (size_t u = 0; u < num_vectors_; ++u) {
            adj[u].reserve(init_deg);
            uint64_t rng = static_cast<uint64_t>(cfg_.seed) ^
                           (static_cast<uint64_t>(u) * 0x9E3779B97F4A7C15ULL);
            uint32_t tries = 0;
            while (adj[u].size() < init_deg && tries < init_deg * 16 + 32) {
                ++tries;
                const uint32_t cand = static_cast<uint32_t>(splitmix64_next(rng) % num_vectors_);
                if (cand == u) continue;
                bool dup = false;
                for (uint32_t ex : adj[u]) {
                    if (ex == cand) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) adj[u].push_back(cand);
            }
        }
        run_vamana_pass(adj, cfg_.L_build, cfg_.alpha_pass1, n_threads, d_pad);
        run_vamana_pass(adj, cfg_.L_build, cfg_.alpha_pass2, n_threads, d_pad);
        return adj;
    }

    void run_vamana_pass(std::vector<std::vector<uint32_t>>& adj,
                         uint32_t L_build, float alpha,
                         uint32_t n_threads, size_t d_pad) {
        const uint32_t R = effective_R_;
        if (L_build == 0U) {
            L_build = std::min<uint32_t>(
                static_cast<uint32_t>(num_vectors_), std::max<uint32_t>(1U, R));
        }
        const size_t batch_size = 256;

        for (size_t b_start = 0; b_start < num_vectors_; b_start += batch_size) {
            const size_t b_end = std::min(num_vectors_, b_start + batch_size);
            const size_t b_len = b_end - b_start;

            std::vector<std::vector<uint32_t>> new_lists(b_len);
            std::vector<std::vector<std::pair<uint32_t, uint32_t>>> thread_rev(n_threads);

            auto worker = [&](uint32_t tid) {
                std::vector<uint32_t> vis_tag(num_vectors_, 0);
                uint32_t tag = 0;
                std::vector<std::pair<float, uint32_t>> cands;
                std::vector<BeamEntry> gbeam;
                gbeam.reserve(L_build + 1);
                cands.reserve(L_build + R + 8);

                AlignedBuffer<int8_t> g_u(d_pad);
                AlignedBuffer<int8_t> prune_g(static_cast<size_t>(R) * d_pad);
                std::vector<int32_t> prune_sum_g(R, 0);
                std::vector<float> prune_f_add(R, 0.0f);
                std::vector<float> prune_scale(R, 0.0f);

                for (size_t off = tid; off < b_len; off += n_threads) {
                    const uint32_t u = static_cast<uint32_t>(b_start + off);
                    ++tag;
                    if (tag == 0) {
                        std::fill(vis_tag.begin(), vis_tag.end(), 0);
                        tag = 1;
                    }
                    gbeam.clear();
                    cands.clear();

                    const int32_t sum_g_u = unpack_u4_nibbles_to_centered_i8(
                        codec_.vec_nibbles(u), d_pad, g_u.data());
                    const float f_add_u = codec_.f_add(u);
                    const float scale_u = -0.5f * codec_.f_rescale_ex(u);

                    auto add_cand = [&](uint32_t v) noexcept {
                        if (v == u || vis_tag[v] == tag) return;
                        vis_tag[v] = tag;
                        const float d = codec_.dist_u4_nibbles_from_centered_i8(
                            v, g_u.data(), sum_g_u, f_add_u, scale_u);
                        cands.emplace_back(d, v);

                        BeamEntry be;
                        be.set(d, v);

                        if (gbeam.size() < L_build) {
                            gbeam.push_back(be);
                            size_t pos = gbeam.size() - 1;
                            while (pos > 0 && beam_better(d, v, gbeam[pos - 1])) {
                                gbeam[pos] = gbeam[pos - 1];
                                --pos;
                            }
                            gbeam[pos] = be;
                        } else if (beam_better(d, v, gbeam.back())) {
                            size_t pos = gbeam.size() - 1;
                            while (pos > 0 && beam_better(d, v, gbeam[pos - 1])) {
                                gbeam[pos] = gbeam[pos - 1];
                                --pos;
                            }
                            gbeam[pos] = be;
                        }
                    };

                    add_cand(ep_);
                    for (uint32_t ex : adj[u]) add_cand(ex);

                    while (true) {
                        size_t pick = gbeam.size();
                        for (size_t i = 0; i < gbeam.size(); ++i) {
                            if (!gbeam[i].is_expanded()) {
                                pick = i;
                                break;
                            }
                        }
                        if (pick == gbeam.size()) break;
                        gbeam[pick].mark_expanded();
                        const uint32_t cur = gbeam[pick].id();
                        for (uint32_t nb : adj[cur]) {
                            add_cand(nb);
                        }
                    }

                    new_lists[off] = robust_prune_nibbles(
                        cands, alpha, R, d_pad,
                        prune_g.data(), prune_sum_g.data(),
                        prune_f_add.data(), prune_scale.data());
                    for (uint32_t nb : new_lists[off]) {
                        thread_rev[tid].emplace_back(nb, u);
                    }
                }
            };

            run_parallel(n_threads, (b_len >= 16), worker);

            for (size_t off = 0; off < b_len; ++off) {
                adj[b_start + off] = std::move(new_lists[off]);
            }

            std::vector<std::pair<uint32_t, uint32_t>> all_rev;
            for (const auto& tr : thread_rev) {
                all_rev.insert(all_rev.end(), tr.begin(), tr.end());
            }
            std::sort(all_rev.begin(), all_rev.end());
            all_rev.erase(std::unique(all_rev.begin(), all_rev.end()), all_rev.end());

            size_t idx = 0;
            std::vector<std::pair<float, uint32_t>> rev_cands;
            AlignedBuffer<int8_t> g_target(d_pad);
            AlignedBuffer<int8_t> prune_g(static_cast<size_t>(R) * d_pad);
            std::vector<int32_t> prune_sum_g(R, 0);
            std::vector<float> prune_f_add(R, 0.0f);
            std::vector<float> prune_scale(R, 0.0f);

            while (idx < all_rev.size()) {
                const uint32_t target = all_rev[idx].first;
                size_t end = idx;
                while (end < all_rev.size() && all_rev[end].first == target) ++end;

                bool modified = false;
                for (size_t p = idx; p < end; ++p) {
                    const uint32_t src = all_rev[p].second;
                    if (src == target) continue;
                    if (std::find(adj[target].begin(), adj[target].end(), src) == adj[target].end()) {
                        adj[target].push_back(src);
                        modified = true;
                    }
                }
                if (modified && adj[target].size() > R) {
                    const int32_t sum_g_t = unpack_u4_nibbles_to_centered_i8(
                        codec_.vec_nibbles(target), d_pad, g_target.data());
                    const float f_add_t = codec_.f_add(target);
                    const float scale_t = -0.5f * codec_.f_rescale_ex(target);

                    rev_cands.clear();
                    rev_cands.reserve(adj[target].size());
                    for (uint32_t nb : adj[target]) {
                        const float d = codec_.dist_u4_nibbles_from_centered_i8(
                            nb, g_target.data(), sum_g_t, f_add_t, scale_t);
                        rev_cands.emplace_back(d, nb);
                    }
                    adj[target] = robust_prune_nibbles(
                        rev_cands, alpha, R, d_pad,
                        prune_g.data(), prune_sum_g.data(),
                        prune_f_add.data(), prune_scale.data());
                }
                idx = end;
            }
        }
    }

    void ensure_connected(std::vector<std::vector<uint32_t>>& adj, uint32_t R, size_t d_pad) const {
        std::vector<uint8_t> seen(num_vectors_, 0);
        std::vector<uint32_t> q;
        q.reserve(num_vectors_);
        seen[ep_] = 1;
        q.push_back(ep_);

        size_t head = 0;
        while (head < q.size()) {
            const uint32_t u = q[head++];
            for (uint32_t nb : adj[u]) {
                if (!seen[nb]) {
                    seen[nb] = 1;
                    q.push_back(nb);
                }
            }
        }
        if (q.size() == num_vectors_) return;

        AlignedBuffer<int8_t> g_ep(d_pad);
        const int32_t sg_ep = unpack_u4_nibbles_to_centered_i8(
            codec_.vec_nibbles(ep_), d_pad, g_ep.data());
        const float fa_ep = codec_.f_add(ep_);
        const float sc_ep = -0.5f * codec_.f_rescale_ex(ep_);
        (void)sg_ep; (void)fa_ep; (void)sc_ep;

        // Deterministically attach any unreachable vertex back into the main component.
        for (size_t u = 0; u < num_vectors_; ++u) {
            if (seen[u]) continue;
            const uint32_t anchor = q[u % q.size()];
            if (adj[anchor].size() < R &&
                std::find(adj[anchor].begin(), adj[anchor].end(), static_cast<uint32_t>(u)) == adj[anchor].end()) {
                adj[anchor].push_back(static_cast<uint32_t>(u));
            } else if (!adj[anchor].empty()) {
                adj[anchor].back() = static_cast<uint32_t>(u);
            }
            if (adj[u].size() < R &&
                std::find(adj[u].begin(), adj[u].end(), anchor) == adj[u].end()) {
                adj[u].push_back(anchor);
            }
            seen[u] = 1;
            q.push_back(static_cast<uint32_t>(u));
            while (head < q.size()) {
                const uint32_t cur = q[head++];
                for (uint32_t nb : adj[cur]) {
                    if (!seen[nb]) {
                        seen[nb] = 1;
                        q.push_back(nb);
                    }
                }
            }
        }
    }

    template <typename Fn>
    static void run_parallel(uint32_t n_threads, bool enable, Fn&& fn) {
        if (n_threads <= 1 || !enable) {
            fn(0U);
            return;
        }
        std::vector<std::thread> pool;
        pool.reserve(n_threads);
        for (uint32_t tid = 0; tid < n_threads; ++tid) {
            pool.emplace_back(fn, tid);
        }
        for (auto& th : pool) th.join();
    }

    std::vector<uint32_t> robust_prune_nibbles(std::vector<std::pair<float, uint32_t>>& cands,
                                               float alpha, uint32_t R, size_t d_pad,
                                               int8_t* prune_g, int32_t* prune_sum_g,
                                               float* prune_f_add, float* prune_scale) const noexcept {
        std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first < b.first;
            return a.second < b.second;
        });
        std::vector<uint32_t> result;
        result.reserve(R);
        for (const auto& cand : cands) {
            const float d_u_p = cand.first;
            const uint32_t p = cand.second;
            bool dup = false;
            for (uint32_t ex : result) {
                if (ex == p) {
                    dup = true;
                    break;
                }
            }
            if (dup) continue;

            bool occluded = false;
            for (size_t r = 0; r < result.size(); ++r) {
                const float d_ex_p = codec_.dist_u4_nibbles_from_centered_i8(
                    p, prune_g + r * d_pad, prune_sum_g[r], prune_f_add[r], prune_scale[r]);
                if (alpha * d_ex_p <= d_u_p) {
                    occluded = true;
                    break;
                }
            }
            if (!occluded) {
                const size_t slot = result.size();
                prune_sum_g[slot] = unpack_u4_nibbles_to_centered_i8(
                    codec_.vec_nibbles(p), d_pad, prune_g + slot * d_pad);
                prune_f_add[slot] = codec_.f_add(p);
                prune_scale[slot] = -0.5f * codec_.f_rescale_ex(p);
                result.push_back(p);
                if (result.size() >= R) break;
            }
        }
        return result;
    }

    HubGraphConfig cfg_{};
    size_t num_vectors_ = 0;
    size_t dim_ = 0;
    uint32_t ep_ = 0;
    uint32_t effective_R_ = 32U;
    size_t d_prefix_ = 0;
    size_t num_hubs_ = 0;
    uint32_t loaded_format_version_ = kFormatVersionV400;
    bool hub_uses_turboslice_ = false;
    KernelKind hub_kernel_ = KernelKind::Split256;
    double build_seconds_ = 0.0;

    RaBitQIndex codec_{};
    CompressedCSR csr_{};
    AlignedBuffer<int32_t> hub_slot_;
    AlignedBuffer<HubMetaBlock> hub_meta_;
    AlignedBuffer<uint8_t> hub_fastscan_;
    AlignedBuffer<uint64_t> hub_words_;
};

}  // namespace bitstrata
