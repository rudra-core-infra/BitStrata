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
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "aligned_alloc.hpp"
#include "compressed_csr.hpp"
#include "dataset_io.hpp"
#include "fastscan32.hpp"
#include "l1_visited.hpp"
#include "pdx_scanner.hpp"
#include "progressive_scanner.hpp"
#include "rabitq_codec.hpp"
#include "simd_kernels.hpp"
#include "v5_format.hpp"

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
#elif defined(BITSTRATA_HAS_NEON)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    for (; i + 8 <= dim; i += 8) {
        const float32x4_t d0 = vsubq_f32(vld1q_f32(a + i), vld1q_f32(b + i));
        const float32x4_t d1 = vsubq_f32(vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
        acc0 = vfmaq_f32(acc0, d0, d0);
        acc1 = vfmaq_f32(acc1, d1, d1);
    }
    float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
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

// Exact v4.0–v4.2 serialized HubGraphConfig layout for byte-compatible BSTRv400 loading.
struct LegacyHubGraphConfigV40 {
    uint32_t R = 0;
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
    BuilderKind builder = BuilderKind::PiPNN;
    bool build_nested8 = true;
    uint32_t polish_l = 0;
};

enum class FastScanMode : uint8_t {
    Auto = 0,
    On = 1,
    Off = 2,
};

inline bool resolve_fastscan(FastScanMode mode, size_t orig_dim) noexcept {
    if (mode == FastScanMode::On) return true;
    if (mode == FastScanMode::Off) return false;
    return orig_dim >= 256U;
}

inline void prefetch_t0(const void* ptr) noexcept {
#if defined(__SSE__) || defined(__x86_64__)
    _mm_prefetch(reinterpret_cast<const char*>(ptr), _MM_HINT_T0);
#elif defined(__aarch64__)
    __builtin_prefetch(ptr, 0, 3);
#else
    (void)ptr;
#endif
}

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
    Metric metric = Metric::L2;
    bool enable_reordering = true;
    FastScanMode fastscan_mode = FastScanMode::Auto;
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

// Hot Hub metadata block (640 B = 10 cache lines per hub, 64-byte aligned, unchanged for BSTRv310/v400/v500).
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
    FastScanMode fastscan_mode = FastScanMode::Auto;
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
    AlignedBuffer<float> q_internal;
    L1VisitedSet visited;

    alignas(64) int32_t s_int[32];
    alignas(64) uint32_t nbr_buf[64];
    alignas(64) uint32_t unvis_buf[64];
    alignas(64) uint32_t surv_ids[64];
    alignas(64) uint32_t tunnel_buf[64];
    alignas(64) uint32_t tunnel_nbr[64];
    alignas(64) BeamEntry beam[kMaxEf];
    alignas(64) Candidate topk[kMaxK];

    void init(size_t num_vectors, size_t d_pad, size_t num_words, size_t num_groups4,
              uint32_t b_q, size_t internal_dim = 0) {
        q_rot.allocate(d_pad);
        q_u.allocate(d_pad);
        q_i8.allocate(d_pad);
        q_planes.allocate(static_cast<size_t>(b_q) * num_words);
        lut_fastscan.allocate(num_groups4 * 16);
        q_internal.allocate(std::max<size_t>(d_pad, internal_dim));
        visited.init(num_vectors);
        std::memset(s_int, 0, sizeof(s_int));
        std::memset(nbr_buf, 0, sizeof(nbr_buf));
        std::memset(unvis_buf, 0, sizeof(unvis_buf));
        std::memset(surv_ids, 0, sizeof(surv_ids));
        std::memset(tunnel_buf, 0, sizeof(tunnel_buf));
        std::memset(tunnel_nbr, 0, sizeof(tunnel_nbr));
    }
};

class HubGraphIndex {
public:
    static constexpr char kMagicV600[8] = {'B', 'S', 'T', 'R', 'v', '6', '0', '0'};
    static constexpr char kMagicV500[8] = {'B', 'S', 'T', 'R', 'v', '5', '0', '0'};
    static constexpr char kMagicV400[8] = {'B', 'S', 'T', 'R', 'v', '4', '0', '0'};
    static constexpr char kMagicV310[8] = {'B', 'S', 'T', 'R', 'v', '3', '1', '0'};
    static constexpr uint32_t kFormatVersionV500 = 50U;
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
        if (num_vectors > static_cast<size_t>(-1) / (dim + 1)) {
            throw std::overflow_error("HubGraphIndex::build input size overflow");
        }
        const size_t total_floats = num_vectors * dim;
        for (size_t i = 0; i < total_floats; ++i) {
            if (!std::isfinite(base_f32[i])) {
                throw std::invalid_argument("HubGraphIndex::build rejected NaN/Inf input value");
            }
        }
        std::vector<uint64_t> seq_ids(num_vectors);
        std::iota(seq_ids.begin(), seq_ids.end(), uint64_t{0});
        return build_with_ext_ids(base_f32, seq_ids.data(), num_vectors, dim, cfg_in, num_vectors);
    }

    // Internal/advanced builder preserving arbitrary unique external IDs (used by compact()).
    double build_with_ext_ids(const float* base_f32, const uint64_t* ext_id_list,
                              size_t num_vectors, size_t dim,
                              const HubGraphConfig& cfg_in, uint64_t next_ext_id) {
        const auto t_start = std::chrono::steady_clock::now();

        // Release any prior mmap/dynamic/tombstone state cleanly.
        mmap_region_.reset();
        deleted_bitset_.reset();
        delta_nodes_.clear();
        extra_adj_.clear();
        has_deletes_ = false;
        has_dynamic_ = false;

        cfg_ = cfg_in;
        metric_ = cfg_.metric;
        num_vectors_ = num_vectors;
        dim_ = dim;
        orig_dim_ = dim;
        internal_dim_ = (metric_ == Metric::IP) ? (dim + 1) : dim;
        loaded_format_version_ = kFormatVersionV500;
        live_count_ = num_vectors;
        next_ext_id_ = next_ext_id;

        if (metric_ == Metric::IP) {
            mips_max_norm_ = compute_mips_max_norm(base_f32, num_vectors, orig_dim_);
        } else {
            mips_max_norm_ = 0.0f;
        }

        // Step 1: Transform base vectors into internal metric space.
        AlignedBuffer<float> transformed(num_vectors * internal_dim_);
        for (size_t i = 0; i < num_vectors; ++i) {
            transform_vector_to_internal(
                base_f32 + i * orig_dim_, orig_dim_, metric_, mips_max_norm_,
                false, transformed.data() + i * internal_dim_);
        }

        // Step 2: Initial RaBitQ encoding to construct the graph topology.
        RaBitQParams qp;
        qp.eps_data = cfg_.eps_data;
        qp.eps_query = cfg_.eps_query;
        qp.quant_seed = cfg_.quant_seed;
        qp.use_optimal_clipping = cfg_.use_optimal_clipping;
        qp.build_fastscan_layout = false;
        qp.build_ex3_layout = false;
        codec_.build(transformed.data(), num_vectors, internal_dim_, qp, cfg_.build_nested8);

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

        // Medoid entry point (node closest to dataset centroid).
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

        // Step 3: Build graph using PiPNN (default) or Vamana.
        std::vector<uint32_t> pipnn_order;
        std::vector<std::vector<uint32_t>> adj;
        if (cfg_.builder == BuilderKind::PiPNN) {
            adj = build_pipnn_graph(n_threads, d_pad, &pipnn_order);
            if (cfg_.polish_l > 0) {
                run_vamana_pass(adj, cfg_.polish_l, cfg_.alpha_pass2, n_threads, d_pad);
            }
        } else {
            adj = build_vamana_graph(n_threads, d_pad);
        }

        // Step 4 (Pillar 2): Cache-Aware Vertex Reordering.
        // Permute all internal arrays (RaBitQ codes, Nested8, TurboSlice, hubs, CSR) into
        // contiguous spatial-locality order; translate internal_id -> ext_ids_ ONLY at Top-K output.
        std::vector<uint32_t> perm(num_vectors);
        std::vector<uint32_t> inv_perm(num_vectors);
        if (cfg_.enable_reordering && num_vectors > 1) {
            if (cfg_.builder == BuilderKind::PiPNN && pipnn_order.size() == num_vectors) {
                perm = std::move(pipnn_order);
            } else {
                // Deterministic BFS from medoid ep_ for Vamana (neighbors sorted ascending).
                std::vector<uint8_t> seen(num_vectors, 0);
                std::vector<uint32_t> bfs;
                bfs.reserve(num_vectors);
                std::vector<uint32_t> tmp_nbrs;
                seen[ep_] = 1;
                bfs.push_back(ep_);
                size_t head = 0;
                while (head < bfs.size()) {
                    const uint32_t u = bfs[head++];
                    tmp_nbrs = adj[u];
                    std::sort(tmp_nbrs.begin(), tmp_nbrs.end());
                    for (uint32_t nb : tmp_nbrs) {
                        if (!seen[nb]) {
                            seen[nb] = 1;
                            bfs.push_back(nb);
                        }
                    }
                }
                for (uint32_t u = 0; u < static_cast<uint32_t>(num_vectors); ++u) {
                    if (!seen[u]) bfs.push_back(u);
                }
                perm = std::move(bfs);
            }
            for (uint32_t new_id = 0; new_id < static_cast<uint32_t>(num_vectors); ++new_id) {
                inv_perm[perm[new_id]] = new_id;
            }
            reordered_ = true;
        } else {
            std::iota(perm.begin(), perm.end(), 0U);
            std::iota(inv_perm.begin(), inv_perm.end(), 0U);
            reordered_ = false;
        }

        // Rebuild RaBitQ directly in permuted order so codes, Nested8 & TurboSlice are contiguous.
        if (reordered_) {
            std::vector<size_t> keep_ids(num_vectors);
            for (size_t new_id = 0; new_id < num_vectors; ++new_id) {
                keep_ids[new_id] = static_cast<size_t>(perm[new_id]);
            }
            RaBitQIndex permuted_codec;
            permuted_codec.compact_from(codec_, keep_ids.data(), num_vectors);
            codec_ = std::move(permuted_codec);

            std::vector<std::vector<uint32_t>> adj_new(num_vectors);
            for (size_t old_u = 0; old_u < num_vectors; ++old_u) {
                const uint32_t new_u = inv_perm[old_u];
                adj_new[new_u].reserve(adj[old_u].size());
                for (uint32_t nb : adj[old_u]) {
                    adj_new[new_u].push_back(inv_perm[nb]);
                }
            }
            adj = std::move(adj_new);
            ep_ = inv_perm[ep_];
        }

        // Populate external <-> internal ID mapping tables.
        ext_ids_.allocate(num_vectors);
        ext_to_int_.allocate(static_cast<size_t>(next_ext_id));
        for (size_t e = 0; e < static_cast<size_t>(next_ext_id); ++e) {
            ext_to_int_[e] = kInvalidId;
        }
        for (size_t new_id = 0; new_id < num_vectors; ++new_id) {
            const uint64_t eid = ext_id_list[perm[new_id]];
            ext_ids_[new_id] = eid;
            if (eid < next_ext_id) {
                ext_to_int_[static_cast<size_t>(eid)] = static_cast<uint32_t>(new_id);
            }
        }

        // Step 5: Hub-Selective Partial Co-Location + Compressed CSR on permuted graph.
        build_hubs_and_csr(adj);

        const auto t_end = std::chrono::steady_clock::now();
        build_seconds_ = std::chrono::duration<double>(t_end - t_start).count();
        return build_seconds_;
    }

    // ========================================================================
    // Pillar 4: Dynamic Online Updates (add / remove / compact)
    // ========================================================================

    // Add count new vectors (shape: count x orig_dim_).
    // Returns starting external ID assigned to the newly added batch.
    // If Metric::IP encounters a vector with norm > mips_max_norm_ and optional_base_raw is provided,
    // transparently expands M and rebuilds to preserve exact MIPS ordering.
    uint64_t add(const float* x_new, size_t count, const float* optional_base_raw = nullptr) {
        if (num_vectors_ == 0 && !has_dynamic_) {
            throw std::runtime_error("Cannot add to an uninitialized index; call build() first");
        }
        if (x_new == nullptr || count == 0) {
            throw std::invalid_argument("HubGraphIndex::add requires non-null data and count > 0");
        }
        if (count > static_cast<size_t>(-1) / orig_dim_) {
            throw std::overflow_error("HubGraphIndex::add size overflow");
        }
        const size_t total_floats = count * orig_dim_;
        for (size_t i = 0; i < total_floats; ++i) {
            if (!std::isfinite(x_new[i])) {
                throw std::invalid_argument("HubGraphIndex::add rejected NaN/Inf input value");
            }
        }
        if (next_ext_id_ + count > static_cast<uint64_t>(0x7FFFFFFFU)) {
            throw std::overflow_error("HubGraphIndex::add exceeds max 31-bit external ID count");
        }

        // Check MIPS norm expansion for IP metric.
        if (metric_ == Metric::IP) {
            float batch_max = 0.0f;
            for (size_t i = 0; i < count; ++i) {
                const float nrm = compute_vec_norm(x_new + i * orig_dim_, orig_dim_);
                if (nrm > batch_max) batch_max = nrm;
            }
            if (batch_max > mips_max_norm_) {
                if (optional_base_raw != nullptr) {
                    // Build combined exact dataset preserving live IDs, then rebuild cleanly.
                    std::vector<uint64_t> live_eids;
                    std::vector<float> live_vecs;
                    live_eids.reserve(live_count_ + count);
                    live_vecs.reserve((live_count_ + count) * orig_dim_);
                    for (size_t nid = 0; nid < num_vectors_; ++nid) {
                        if (!is_base_deleted(static_cast<uint32_t>(nid))) {
                            const uint64_t eid = ext_ids_[nid];
                            live_eids.push_back(eid);
                            const float* row = optional_base_raw + static_cast<size_t>(eid) * orig_dim_;
                            live_vecs.insert(live_vecs.end(), row, row + orig_dim_);
                        }
                    }
                    for (const auto& dn : delta_nodes_) {
                        if (!dn.deleted) {
                            live_eids.push_back(dn.ext_id);
                            live_vecs.insert(live_vecs.end(), dn.raw_orig.begin(), dn.raw_orig.end());
                        }
                    }
                    const uint64_t start_eid = next_ext_id_;
                    for (size_t i = 0; i < count; ++i) {
                        live_eids.push_back(start_eid + i);
                        const float* row = x_new + i * orig_dim_;
                        live_vecs.insert(live_vecs.end(), row, row + orig_dim_);
                    }
                    const uint64_t new_next = start_eid + count;
                    HubGraphConfig hc = cfg_;
                    hc.metric = metric_;
                    (void)build_with_ext_ids(live_vecs.data(), live_eids.data(),
                                             live_eids.size(), orig_dim_, hc, new_next);
                    return start_eid;
                }
                mips_max_norm_ = batch_max * 1.05f;
            }
        }

        ensure_mutable_overlay();
        const uint64_t start_eid = next_ext_id_;
        const size_t old_ext_cap = ext_to_int_.size();
        const size_t new_ext_cap = static_cast<size_t>(next_ext_id_ + count);
        AlignedBuffer<uint32_t> new_map(new_ext_cap);
        if (old_ext_cap > 0) {
            std::memcpy(new_map.data(), ext_to_int_.data(), old_ext_cap * sizeof(uint32_t));
        }
        for (size_t i = old_ext_cap; i < new_ext_cap; ++i) {
            new_map[i] = kInvalidId;
        }
        ext_to_int_ = std::move(new_map);

        GraphQueryWorkspace ws;
        ws.init(std::max<size_t>(1, num_vectors_), codec_.d_pad(),
                codec_.num_words(), codec_.num_groups4(), 4U, internal_dim_);

        const uint32_t link_ef = std::max<uint32_t>(64U, effective_R_ * 2U);
        const uint32_t R = effective_R_;
        std::vector<Candidate> found(std::min<uint32_t>(link_ef, static_cast<uint32_t>(GraphQueryWorkspace::kMaxK)));
        std::vector<float> q_int(internal_dim_);

        for (size_t i = 0; i < count; ++i) {
            const float* raw = x_new + i * orig_dim_;
            const uint64_t eid = next_ext_id_++;
            const uint32_t d_idx = static_cast<uint32_t>(delta_nodes_.size());
            const uint32_t unified_id = static_cast<uint32_t>(num_vectors_) + d_idx;

            DeltaNode dn;
            dn.ext_id = eid;
            dn.deleted = false;
            dn.raw_orig.assign(raw, raw + orig_dim_);
            dn.vec_internal.resize(internal_dim_);
            transform_vector_to_internal(raw, orig_dim_, metric_, mips_max_norm_,
                                         false, dn.vec_internal.data());

            // Find candidate neighbors in existing base + delta graph (unified IDs).
            GraphSearchConfig sc;
            sc.k = static_cast<uint32_t>(found.size());
            sc.ef_min = link_ef;
            sc.ef_max = link_ef;
            sc.adaptive_ef = false;
            sc.rerank_k = 0;
            sc.rerank_mode = RerankMode::None;
            sc.b_q = 4;

            std::memcpy(q_int.data(), dn.vec_internal.data(), internal_dim_ * sizeof(float));
            // Collect internal unified IDs (base + live delta).
            const size_t cand_n = search_for_link(raw, dn.vec_internal.data(), sc, ws, found.data());
            dn.adj.reserve(R);
            for (size_t j = 0; j < cand_n && dn.adj.size() < R; ++j) {
                const uint32_t nb = found[j].id;
                if (nb == unified_id || nb == kInvalidId) continue;
                if (std::find(dn.adj.begin(), dn.adj.end(), nb) == dn.adj.end()) {
                    dn.adj.push_back(nb);
                }
            }

            // Append delta node first so reverse edges can reference unified_id.
            delta_nodes_.push_back(std::move(dn));
            ext_to_int_[static_cast<size_t>(eid)] = unified_id;
            has_dynamic_ = true;
            ++live_count_;

            // Wire bounded reverse edges into surviving neighbors for graph reachability.
            const auto& fwd = delta_nodes_.back().adj;
            for (uint32_t nb : fwd) {
                add_overlay_edge(nb, unified_id, R);
            }
        }
        return start_eid;
    }

    // Mark external IDs as deleted and perform MERIT-style local neighborhood repair.
    // Throws std::out_of_range BEFORE mutating state if any ext_id is invalid (>= next_ext_id_).
    size_t remove(const uint64_t* ext_id_list, size_t count) {
        if (ext_id_list == nullptr || count == 0) {
            return 0;
        }
        for (size_t i = 0; i < count; ++i) {
            if (ext_id_list[i] >= next_ext_id_) {
                throw std::out_of_range("HubGraphIndex::remove external ID out of range");
            }
        }

        ensure_mutable_overlay();
        if (deleted_bitset_.empty()) {
            const size_t words = (num_vectors_ + 63U) / 64U;
            deleted_bitset_.allocate(words);
        }

        size_t removed_now = 0;
        const uint32_t R = effective_R_;
        std::vector<uint32_t> surv_nbrs;
        uint32_t csr_tmp[64];

        for (size_t i = 0; i < count; ++i) {
            const uint64_t eid = ext_id_list[i];
            const uint32_t uid = ext_to_int_[static_cast<size_t>(eid)];
            if (uid == kInvalidId) {
                continue;  // already compacted out or never existed
            }

            if (uid < static_cast<uint32_t>(num_vectors_)) {
                if (is_base_deleted(uid)) {
                    continue;  // idempotent double remove
                }
                deleted_bitset_[uid >> 6] |= (uint64_t{1} << (uid & 63U));
                has_deletes_ = true;
            } else {
                const size_t d_idx = static_cast<size_t>(uid) - num_vectors_;
                if (d_idx >= delta_nodes_.size() || delta_nodes_[d_idx].deleted) {
                    continue;
                }
                delta_nodes_[d_idx].deleted = true;
            }
            if (live_count_ > 0) --live_count_;
            ++removed_now;

            // MERIT-style local neighborhood repair: stitch surviving neighbors locally
            // so connectivity and recall survive sustained deletion churn.
            surv_nbrs.clear();
            gather_unified_neighbors(uid, csr_tmp, surv_nbrs);
            // Keep only live surviving neighbors.
            surv_nbrs.erase(
                std::remove_if(surv_nbrs.begin(), surv_nbrs.end(),
                               [&](uint32_t nb) { return nb == uid || is_unified_deleted(nb); }),
                surv_nbrs.end());
            std::sort(surv_nbrs.begin(), surv_nbrs.end());
            surv_nbrs.erase(std::unique(surv_nbrs.begin(), surv_nbrs.end()), surv_nbrs.end());

            const size_t m = std::min<size_t>(surv_nbrs.size(), 16U);
            for (size_t a = 0; a < m; ++a) {
                // Connect ring + chord bridges between surviving neighbors (bounded degree).
                const uint32_t u = surv_nbrs[a];
                const uint32_t v1 = surv_nbrs[(a + 1U) % m];
                if (u != v1) add_overlay_edge(u, v1, R);
                if (m >= 4U) {
                    const uint32_t v2 = surv_nbrs[(a + m / 2U) % m];
                    if (u != v2 && v2 != v1) add_overlay_edge(u, v2, R);
                }
            }
        }
        return removed_now;
    }

    // Rebuild clean contiguous cache-reordered graph without deleted nodes, clearing all tombstones
    // and dynamic deltas to restore the zero-overhead <false, false> static fast path.
    double compact(uint32_t threads = 0, const float* optional_base_raw = nullptr) {
        if (!has_deletes_ && !has_dynamic_) {
            return 0.0;
        }
        if (live_count_ == 0) {
            mmap_region_.reset();
            deleted_bitset_.reset();
            delta_nodes_.clear();
            extra_adj_.clear();
            fastscan_offsets_.reset();
            fastscan_blocks_.reset();
            fastscan_block_stride_ = 0;
            doc_offsets_.reset();
            has_deletes_ = false;
            has_dynamic_ = false;
            num_vectors_ = 0;
            num_hubs_ = 0;
            return 0.0;
        }

        const uint32_t n_threads = (threads > 0)
                                       ? threads
                                       : std::min<uint32_t>(8U, std::max<uint32_t>(1U, std::thread::hardware_concurrency()));

        // Fast exact rebuild when caller supplies base raw FP32 (e.g., C-ABI / Python / tests).
        if (optional_base_raw != nullptr) {
            std::vector<uint64_t> live_eids;
            std::vector<float> live_vecs;
            live_eids.reserve(live_count_);
            live_vecs.reserve(live_count_ * orig_dim_);

            for (size_t nid = 0; nid < num_vectors_; ++nid) {
                if (!is_base_deleted(static_cast<uint32_t>(nid))) {
                    const uint64_t eid = ext_ids_[nid];
                    live_eids.push_back(eid);
                    const float* row = optional_base_raw + static_cast<size_t>(eid) * orig_dim_;
                    live_vecs.insert(live_vecs.end(), row, row + orig_dim_);
                }
            }
            for (const auto& dn : delta_nodes_) {
                if (!dn.deleted) {
                    live_eids.push_back(dn.ext_id);
                    live_vecs.insert(live_vecs.end(), dn.raw_orig.begin(), dn.raw_orig.end());
                }
            }

            HubGraphConfig hc = cfg_;
            hc.build_threads = n_threads;
            hc.metric = metric_;
            const uint64_t keep_next = next_ext_id_;
            HubGraphIndex tmp;
            const double sec = tmp.build_with_ext_ids(
                live_vecs.data(), live_eids.data(), live_eids.size(), orig_dim_, hc, keep_next);
            *this = std::move(tmp);
            return sec;
        }

        // Zero-raw-FP32 compaction path (when base raw was dropped and only tombstones exist).
        const auto t0 = std::chrono::steady_clock::now();
        if (!has_dynamic_) {
            std::vector<size_t> keep_old;
            keep_old.reserve(live_count_);
            std::vector<uint32_t> old_to_new(num_vectors_, kInvalidId);
            for (size_t u = 0; u < num_vectors_; ++u) {
                if (!is_base_deleted(static_cast<uint32_t>(u))) {
                    old_to_new[u] = static_cast<uint32_t>(keep_old.size());
                    keep_old.push_back(u);
                }
            }
            const size_t new_n = keep_old.size();
            RaBitQIndex new_codec;
            new_codec.compact_from(codec_, keep_old.data(), new_n);

            std::vector<std::vector<uint32_t>> new_adj(new_n);
            uint32_t csr_tmp[64];
            std::vector<uint32_t> raw_nbrs;
            for (size_t nid = 0; nid < new_n; ++nid) {
                const uint32_t oid = static_cast<uint32_t>(keep_old[nid]);
                raw_nbrs.clear();
                gather_unified_neighbors(oid, csr_tmp, raw_nbrs);
                for (uint32_t nb : raw_nbrs) {
                    if (nb < num_vectors_ && old_to_new[nb] != kInvalidId && old_to_new[nb] != nid) {
                        const uint32_t mapped = old_to_new[nb];
                        if (std::find(new_adj[nid].begin(), new_adj[nid].end(), mapped) == new_adj[nid].end()) {
                            new_adj[nid].push_back(mapped);
                        }
                    }
                }
                if (new_adj[nid].size() > effective_R_) {
                    new_adj[nid].resize(effective_R_);
                }
            }

            AlignedBuffer<uint64_t> new_ext_ids(new_n);
            AlignedBuffer<uint32_t> new_ext_to_int(static_cast<size_t>(next_ext_id_));
            for (size_t e = 0; e < static_cast<size_t>(next_ext_id_); ++e) {
                new_ext_to_int[e] = kInvalidId;
            }
            for (size_t nid = 0; nid < new_n; ++nid) {
                const uint64_t eid = ext_ids_[keep_old[nid]];
                new_ext_ids[nid] = eid;
                if (eid < next_ext_id_) {
                    new_ext_to_int[static_cast<size_t>(eid)] = static_cast<uint32_t>(nid);
                }
            }

            mmap_region_.reset();
            codec_ = std::move(new_codec);
            num_vectors_ = new_n;
            live_count_ = new_n;
            ext_ids_ = std::move(new_ext_ids);
            ext_to_int_ = std::move(new_ext_to_int);
            ep_ = (old_to_new[ep_] != kInvalidId) ? old_to_new[ep_] : 0U;
            deleted_bitset_.reset();
            extra_adj_.clear();
            has_deletes_ = false;
            has_dynamic_ = false;

            ensure_connected(new_adj, effective_R_, codec_.d_pad());
            build_hubs_and_csr(new_adj);
            const auto t1 = std::chrono::steady_clock::now();
            return std::chrono::duration<double>(t1 - t0).count();
        }

        // If raw base was dropped AND delta nodes exist, preserve live delta vectors by copying base
        // surviving codes + keeping only live delta nodes (still clears all tombstones!).
        std::vector<size_t> keep_old;
        std::vector<uint32_t> old_to_new(num_vectors_, kInvalidId);
        for (size_t u = 0; u < num_vectors_; ++u) {
            if (!is_base_deleted(static_cast<uint32_t>(u))) {
                old_to_new[u] = static_cast<uint32_t>(keep_old.size());
                keep_old.push_back(u);
            }
        }
        std::vector<DeltaNode> live_delta;
        std::vector<uint32_t> delta_old_to_new(delta_nodes_.size(), kInvalidId);
        for (size_t d = 0; d < delta_nodes_.size(); ++d) {
            if (!delta_nodes_[d].deleted) {
                delta_old_to_new[d] = static_cast<uint32_t>(keep_old.size() + live_delta.size());
                live_delta.push_back(std::move(delta_nodes_[d]));
            }
        }
        if (keep_old.empty()) {
            std::vector<uint64_t> eids;
            std::vector<float> vecs;
            eids.reserve(live_delta.size());
            vecs.reserve(live_delta.size() * orig_dim_);
            for (const auto& dn : live_delta) {
                eids.push_back(dn.ext_id);
                vecs.insert(vecs.end(), dn.raw_orig.begin(), dn.raw_orig.end());
            }
            HubGraphConfig hc = cfg_;
            hc.build_threads = n_threads;
            hc.metric = metric_;
            HubGraphIndex tmp;
            const double sec = tmp.build_with_ext_ids(
                vecs.data(), eids.data(), eids.size(), orig_dim_, hc, next_ext_id_);
            *this = std::move(tmp);
            return sec;
        }
        // Remap surviving base + live delta cleanly.
        const size_t new_n = keep_old.size();
        RaBitQIndex new_codec;
        new_codec.compact_from(codec_, keep_old.data(), new_n);
        auto remap_uid = [&](uint32_t uid) -> uint32_t {
            if (uid < num_vectors_) return old_to_new[uid];
            const size_t di = static_cast<size_t>(uid) - num_vectors_;
            return (di < delta_old_to_new.size()) ? delta_old_to_new[di] : kInvalidId;
        };
        std::vector<std::vector<uint32_t>> new_adj(new_n);
        uint32_t csr_tmp[64];
        std::vector<uint32_t> raw_nbrs;
        for (size_t nid = 0; nid < new_n; ++nid) {
            raw_nbrs.clear();
            gather_unified_neighbors(static_cast<uint32_t>(keep_old[nid]), csr_tmp, raw_nbrs);
            for (uint32_t nb : raw_nbrs) {
                if (nb < num_vectors_ && old_to_new[nb] != kInvalidId && old_to_new[nb] != nid) {
                    const uint32_t mapped = old_to_new[nb];
                    if (std::find(new_adj[nid].begin(), new_adj[nid].end(), mapped) == new_adj[nid].end()) {
                        new_adj[nid].push_back(mapped);
                    }
                }
            }
            if (new_adj[nid].size() > effective_R_) new_adj[nid].resize(effective_R_);
        }
        for (auto& dn : live_delta) {
            std::vector<uint32_t> remapped;
            for (uint32_t nb : dn.adj) {
                const uint32_t m = remap_uid(nb);
                if (m != kInvalidId) remapped.push_back(m);
            }
            dn.adj = std::move(remapped);
        }
        AlignedBuffer<uint64_t> new_ext_ids(new_n);
        AlignedBuffer<uint32_t> new_ext_to_int(static_cast<size_t>(next_ext_id_));
        for (size_t e = 0; e < static_cast<size_t>(next_ext_id_); ++e) new_ext_to_int[e] = kInvalidId;
        for (size_t nid = 0; nid < new_n; ++nid) {
            const uint64_t eid = ext_ids_[keep_old[nid]];
            new_ext_ids[nid] = eid;
            new_ext_to_int[static_cast<size_t>(eid)] = static_cast<uint32_t>(nid);
        }
        for (size_t d = 0; d < live_delta.size(); ++d) {
            new_ext_to_int[static_cast<size_t>(live_delta[d].ext_id)] = static_cast<uint32_t>(new_n + d);
        }
        mmap_region_.reset();
        codec_ = std::move(new_codec);
        num_vectors_ = new_n;
        delta_nodes_ = std::move(live_delta);
        live_count_ = new_n + delta_nodes_.size();
        ext_ids_ = std::move(new_ext_ids);
        ext_to_int_ = std::move(new_ext_to_int);
        ep_ = (old_to_new[ep_] != kInvalidId) ? old_to_new[ep_] : 0U;
        deleted_bitset_.reset();
        extra_adj_.clear();
        has_deletes_ = false;
        has_dynamic_ = !delta_nodes_.empty();
        ensure_connected(new_adj, effective_R_, codec_.d_pad());
        build_hubs_and_csr(new_adj);
        const auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double>(t1 - t0).count();
    }

    // ========================================================================
    // Pillar 5 / v6.0: 64-Byte Aligned BSTRv600 Persistence + Zero-Copy mmap
    // ========================================================================
    void save_index(const std::string& path, const float* optional_raw_fp32 = nullptr) const {
        save_index_v5_or_v6(path, optional_raw_fp32, true);
    }

    void save_index_legacy_v500(const std::string& path, const float* optional_raw_fp32 = nullptr) const {
        save_index_v5_or_v6(path, optional_raw_fp32, false);
    }

    void save_index_v5_or_v6(const std::string& path, const float* optional_raw_fp32,
                             bool write_v600) const {
        if (has_dynamic_) {
            throw std::runtime_error(
                "Call compact() before save_index() when dynamic add() vectors are pending");
        }
        std::ofstream os(path, std::ios::binary | std::ios::trunc);
        if (!os) {
            throw std::runtime_error("Failed to open index file for writing: " + path);
        }

        // Collect 64-byte-aligned payload sections.
        struct SecWrite {
            uint32_t id = 0;
            uint64_t count = 0;
            uint64_t bytes = 0;
            const void* ptr = nullptr;
        };

        CodecMetaV500 cmeta{};
        cmeta.sum_ip4 = codec_.raw_sum_ip4();
        cmeta.nonzero_count = static_cast<uint64_t>(codec_.raw_nonzero_count());
        cmeta.quant_seed = codec_.params().quant_seed;
        cmeta.rot_seed = codec_.params().rot_seed;
        cmeta.eps_data = codec_.params().eps_data;
        cmeta.eps_query = codec_.params().eps_query;
        cmeta.use_optimal_clipping = codec_.params().use_optimal_clipping ? 1U : 0U;

        std::vector<SecWrite> secs;
        auto push_sec = [&](uint32_t id, uint64_t count, uint64_t bytes, const void* ptr) {
            if (bytes > 0 && ptr != nullptr) {
                secs.push_back(SecWrite{id, count, bytes, ptr});
            }
        };

        push_sec(kSecCodecMeta, 1ULL, sizeof(cmeta), &cmeta);
        push_sec(kSecExtIds, ext_ids_.size(), ext_ids_.size_bytes(), ext_ids_.data());
        push_sec(kSecExtToInt, ext_to_int_.size(), ext_to_int_.size_bytes(), ext_to_int_.data());
        push_sec(kSecCentroid, codec_.centroid_buf().size(), codec_.centroid_buf().size_bytes(), codec_.centroid_buf().data());
        push_sec(kSecPlane0Words, codec_.plane0_words_buf().size(), codec_.plane0_words_buf().size_bytes(), codec_.plane0_words_buf().data());
        push_sec(kSecPlane0FastScan, codec_.plane0_fastscan_buf().size(), codec_.plane0_fastscan_buf().size_bytes(), codec_.plane0_fastscan_buf().data());
        push_sec(kSecPlane1Ex3, codec_.plane1_ex3_buf().size(), codec_.plane1_ex3_buf().size_bytes(), codec_.plane1_ex3_buf().data());
        push_sec(kSecPlane1U4Nibbles, codec_.plane1_u4_nibbles_buf().size(), codec_.plane1_u4_nibbles_buf().size_bytes(), codec_.plane1_u4_nibbles_buf().data());
        push_sec(kSecPlane1U4Residual, codec_.plane1_u4_residual_buf().size(), codec_.plane1_u4_residual_buf().size_bytes(), codec_.plane1_u4_residual_buf().data());
        push_sec(kSecFAdd, codec_.f_add_buf().size(), codec_.f_add_buf().size_bytes(), codec_.f_add_buf().data());
        push_sec(kSecFRescale, codec_.f_rescale_buf().size(), codec_.f_rescale_buf().size_bytes(), codec_.f_rescale_buf().data());
        push_sec(kSecFErrorBase, codec_.f_error_base_buf().size(), codec_.f_error_base_buf().size_bytes(), codec_.f_error_base_buf().data());
        push_sec(kSecFRescaleEx, codec_.f_rescale_ex_buf().size(), codec_.f_rescale_ex_buf().size_bytes(), codec_.f_rescale_ex_buf().data());
        push_sec(kSecFRescaleN8, codec_.f_rescale_n8_buf().size(), codec_.f_rescale_n8_buf().size_bytes(), codec_.f_rescale_n8_buf().data());
        push_sec(kSecPopcntB, codec_.popcnt_b_buf().size(), codec_.popcnt_b_buf().size_bytes(), codec_.popcnt_b_buf().data());
        push_sec(kSecCsrOffsets, csr_.offsets_buf().size(), csr_.offsets_buf().size_bytes(), csr_.offsets_buf().data());
        push_sec(kSecCsrDegrees, csr_.degrees_buf().size(), csr_.degrees_buf().size_bytes(), csr_.degrees_buf().data());
        push_sec(kSecCsrArena, csr_.arena_buf().size(), csr_.arena_buf().size_bytes(), csr_.arena_buf().data());
        push_sec(kSecHubSlot, hub_slot_.size(), hub_slot_.size_bytes(), hub_slot_.data());
        push_sec(kSecHubMeta, hub_meta_.size(), hub_meta_.size_bytes(), hub_meta_.data());
        push_sec(kSecHubFastScan, hub_fastscan_.size(), hub_fastscan_.size_bytes(), hub_fastscan_.data());
        push_sec(kSecHubWords, hub_words_.size(), hub_words_.size_bytes(), hub_words_.data());
        if (has_deletes_ && !deleted_bitset_.empty()) {
            push_sec(kSecTombstones, deleted_bitset_.size(), deleted_bitset_.size_bytes(), deleted_bitset_.data());
        }
        if (optional_raw_fp32 != nullptr && num_vectors_ > 0) {
            const uint64_t raw_cnt = static_cast<uint64_t>(next_ext_id_) * static_cast<uint64_t>(orig_dim_);
            push_sec(kSecRawFp32, raw_cnt, raw_cnt * sizeof(float), optional_raw_fp32);
        }
        if (write_v600 && has_inline_fastscan()) {
            push_sec(kSecFastScanOffsets, fastscan_offsets_.size(), fastscan_offsets_.size_bytes(), fastscan_offsets_.data());
            push_sec(kSecFastScanBlocks, fastscan_blocks_.size(), fastscan_blocks_.size_bytes(), fastscan_blocks_.data());
        }
        if (write_v600 && has_doc_offsets()) {
            push_sec(kSecDocOffsets, doc_offsets_.size(), doc_offsets_.size_bytes(), doc_offsets_.data());
        }

        uint32_t flags = 0U;
        if (codec_.has_nested8()) flags |= kV5FlagNested8;
        if (hub_uses_turboslice_) flags |= kV5FlagTurboSlice;
        if (has_deletes_ && !deleted_bitset_.empty()) flags |= kV5FlagHasDeletes;
        if (codec_.has_fastscan_layout()) flags |= kV5FlagFastScan;
        if (!codec_.plane1_ex3_buf().empty()) flags |= kV5FlagEx3;
        if (reordered_) flags |= kV5FlagReordered;
        if (optional_raw_fp32 != nullptr && num_vectors_ > 0) flags |= kV5FlagHasRawFp32;
        if (write_v600 && has_inline_fastscan()) flags |= kV6FlagInlineFastScan;
        if (write_v600 && has_doc_offsets()) flags |= kV6FlagDocOffsets;

        FileHeaderV500 hdr{};
        if (write_v600) {
            std::memcpy(hdr.magic, kMagicV600, sizeof(kMagicV600));
            hdr.version = kFormatVersionV600;
        } else {
            std::memcpy(hdr.magic, kMagicV500, sizeof(kMagicV500));
            hdr.version = kFormatVersionV500;
        }
        hdr.metric = static_cast<uint8_t>(metric_);
        hdr.orig_dim = static_cast<uint32_t>(orig_dim_);
        hdr.internal_dim = static_cast<uint32_t>(internal_dim_);
        hdr.d_pad = static_cast<uint32_t>(codec_.d_pad());
        hdr.ep = ep_;
        hdr.hub_kernel = static_cast<uint32_t>(hub_kernel_);
        hdr.effective_R = effective_R_;
        hdr.d_prefix = static_cast<uint32_t>(d_prefix_);
        hdr.flags = flags;
        hdr.builder = static_cast<uint32_t>(cfg_.builder);
        hdr.section_count = static_cast<uint32_t>(secs.size());
        hdr.num_vectors = static_cast<uint64_t>(num_vectors_);
        hdr.num_hubs = static_cast<uint64_t>(num_hubs_);
        hdr.live_count = static_cast<uint64_t>(live_count_);
        hdr.next_ext_id = next_ext_id_;
        hdr.csr_raw_adj_bytes = static_cast<uint64_t>(csr_.raw_adj_bytes());
        hdr.build_seconds = build_seconds_;
        hdr.mips_max_norm = mips_max_norm_;
        hdr.hub_ratio = cfg_.hub_ratio;
        hdr.alpha_pass1 = cfg_.alpha_pass1;
        hdr.alpha_pass2 = cfg_.alpha_pass2;
        hdr.L_build = cfg_.L_build;
        hdr.seed = cfg_.seed;
        hdr.polish_l = cfg_.polish_l;

        const uint64_t table_end = sizeof(FileHeaderV500) + secs.size() * sizeof(SectionDescV500);
        uint64_t cur_off = round_up_alignment(table_end, 64);

        std::vector<SectionDescV500> descs(secs.size());
        for (size_t i = 0; i < secs.size(); ++i) {
            descs[i].id = secs[i].id;
            descs[i].reserved = 0U;
            descs[i].offset = cur_off;
            descs[i].count = secs[i].count;
            descs[i].bytes = secs[i].bytes;
            cur_off = round_up_alignment(cur_off + secs[i].bytes, 64);
        }

        static const char kZeroPad[64]{};
        uint32_t fnv = 2166136261U;
        if (!descs.empty()) {
            fnv = fnv1a_32_update(fnv, descs.data(), descs.size() * sizeof(SectionDescV500));
        }
        uint64_t written = table_end;
        for (size_t i = 0; i < secs.size(); ++i) {
            if (descs[i].offset > written) {
                const uint64_t pad = descs[i].offset - written;
                fnv = fnv1a_32_update(fnv, kZeroPad, static_cast<size_t>(pad));
                written += pad;
            }
            fnv = fnv1a_32_update(fnv, secs[i].ptr, static_cast<size_t>(secs[i].bytes));
            written += secs[i].bytes;
        }
        if (cur_off > written) {
            fnv = fnv1a_32_update(fnv, kZeroPad, static_cast<size_t>(cur_off - written));
        }
        hdr.payload_fnv32 = fnv;

        os.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        if (!descs.empty()) {
            os.write(reinterpret_cast<const char*>(descs.data()),
                     static_cast<std::streamsize>(descs.size() * sizeof(SectionDescV500)));
        }

        written = table_end;
        for (size_t i = 0; i < secs.size(); ++i) {
            if (descs[i].offset > written) {
                const uint64_t pad = descs[i].offset - written;
                os.write(kZeroPad, static_cast<std::streamsize>(pad));
                written += pad;
            }
            os.write(reinterpret_cast<const char*>(secs[i].ptr),
                     static_cast<std::streamsize>(secs[i].bytes));
            written += secs[i].bytes;
        }
        if (cur_off > written) {
            os.write(kZeroPad, static_cast<std::streamsize>(cur_off - written));
        }
        if (!os) {
            throw std::runtime_error("I/O error writing BSTRv500 index file: " + path);
        }
    }

    // Load seamlessly from BSTRv500 (with optional POSIX zero-copy mmap), BSTRv400, or BSTRv310.
    // Strong exception safety: validates everything into tmp before committing *this = std::move(tmp).
    void load_index(const std::string& path, bool use_mmap = false) {
        std::ifstream probe(path, std::ios::binary | std::ios::ate);
        if (!probe) {
            throw std::runtime_error("Failed to open index file for reading: " + path);
        }
        const std::streamoff end_pos = probe.tellg();
        if (end_pos < static_cast<std::streamoff>(8)) {
            throw std::runtime_error("Truncated or invalid BitStrata index file size: " + path);
        }
        const uint64_t file_size = static_cast<uint64_t>(end_pos);
        probe.seekg(0, std::ios::beg);
        char magic[8] = {};
        if (!probe.read(magic, sizeof(magic))) {
            throw std::runtime_error("Truncated BitStrata index magic: " + path);
        }
        probe.close();

        if (std::memcmp(magic, kMagicV600, sizeof(kMagicV600)) == 0) {
            load_index_v500(path, file_size, use_mmap, true);
            return;
        }
        if (std::memcmp(magic, kMagicV500, sizeof(kMagicV500)) == 0) {
            load_index_v500(path, file_size, use_mmap, false);
            return;
        }

        // Legacy BSTRv400 / BSTRv310 path (always stream-parsed cleanly even if use_mmap=true).
        std::ifstream is(path, std::ios::binary);
        if (!is) {
            throw std::runtime_error("Failed to open legacy index file for reading: " + path);
        }
        auto rem_bytes = [&]() -> uint64_t {
            const std::streamoff cur = is.tellg();
            if (cur < 0 || static_cast<uint64_t>(cur) > file_size) return 0;
            return file_size - static_cast<uint64_t>(cur);
        };
        char leg_magic[8] = {};
        if (!is.read(leg_magic, sizeof(leg_magic))) {
            throw std::runtime_error("Truncated legacy BitStrata magic: " + path);
        }

        HubGraphIndex tmp;
        if (std::memcmp(leg_magic, kMagicV400, sizeof(kMagicV400)) == 0) {
            uint32_t hdr_u32[10] = {};
            uint64_t hdr_u64[2] = {};
            LegacyHubGraphConfigV40 v4_cfg{};
            const uint64_t hdr_need = sizeof(hdr_u32) + sizeof(hdr_u64) + sizeof(v4_cfg) + sizeof(tmp.build_seconds_);
            if (rem_bytes() < hdr_need ||
                !is.read(reinterpret_cast<char*>(hdr_u32), sizeof(hdr_u32)) ||
                !is.read(reinterpret_cast<char*>(hdr_u64), sizeof(hdr_u64)) ||
                !is.read(reinterpret_cast<char*>(&v4_cfg), sizeof(v4_cfg)) ||
                !is.read(reinterpret_cast<char*>(&tmp.build_seconds_), sizeof(tmp.build_seconds_))) {
                throw std::runtime_error("Truncated BitStrata v4.0 index header: " + path);
            }
            if (hdr_u32[0] != kFormatVersionV400) throw std::runtime_error("Unsupported BitStrata v4.0 version");
            if (hdr_u32[1] == 0 || hdr_u32[1] > (1U << 20)) throw std::runtime_error("Corrupt BSTRv400 dim");
            if (hdr_u64[0] == 0 || hdr_u64[0] > static_cast<uint64_t>(0x7FFFFFFFU)) throw std::runtime_error("Corrupt BSTRv400 N");
            if (hdr_u64[1] > hdr_u64[0]) throw std::runtime_error("Corrupt BSTRv400 hub_count > N");
            if (hdr_u32[3] >= hdr_u64[0]) throw std::runtime_error("Corrupt BSTRv400 medoid out of bounds");
            if (hdr_u32[4] > static_cast<uint32_t>(KernelKind::Auto)) throw std::runtime_error("Corrupt BSTRv400 kernel kind");
            if (hdr_u32[5] == 0 || hdr_u32[5] > 64U) throw std::runtime_error("Corrupt BSTRv400 degree");
            if (hdr_u32[2] != static_cast<uint32_t>(compute_d_pad(hdr_u32[1]))) throw std::runtime_error("Corrupt BSTRv400 d_pad");

            tmp.dim_ = static_cast<size_t>(hdr_u32[1]);
            tmp.orig_dim_ = tmp.dim_;
            tmp.internal_dim_ = tmp.dim_;
            tmp.metric_ = Metric::L2;
            tmp.ep_ = hdr_u32[3];
            tmp.hub_kernel_ = static_cast<KernelKind>(hdr_u32[4]);
            tmp.effective_R_ = hdr_u32[5];
            tmp.d_prefix_ = static_cast<size_t>(hdr_u32[6]);
            const bool has_nested8 = (hdr_u32[7] != 0U);
            tmp.hub_uses_turboslice_ = (hdr_u32[9] != 0U);
            tmp.num_vectors_ = static_cast<size_t>(hdr_u64[0]);
            tmp.num_hubs_ = static_cast<size_t>(hdr_u64[1]);
            tmp.live_count_ = tmp.num_vectors_;
            tmp.next_ext_id_ = static_cast<uint64_t>(tmp.num_vectors_);

            tmp.cfg_.R = v4_cfg.R;
            tmp.cfg_.L_build = v4_cfg.L_build;
            tmp.cfg_.alpha_pass1 = v4_cfg.alpha_pass1;
            tmp.cfg_.alpha_pass2 = v4_cfg.alpha_pass2;
            tmp.cfg_.hub_ratio = v4_cfg.hub_ratio;
            tmp.cfg_.seed = v4_cfg.seed;
            tmp.cfg_.build_threads = v4_cfg.build_threads;
            tmp.cfg_.use_optimal_clipping = v4_cfg.use_optimal_clipping;
            tmp.cfg_.eps_data = v4_cfg.eps_data;
            tmp.cfg_.eps_query = v4_cfg.eps_query;
            tmp.cfg_.quant_seed = v4_cfg.quant_seed;
            tmp.cfg_.builder = v4_cfg.builder;
            tmp.cfg_.build_nested8 = v4_cfg.build_nested8;
            tmp.cfg_.polish_l = v4_cfg.polish_l;
            tmp.cfg_.metric = Metric::L2;
            tmp.cfg_.enable_reordering = false;

            tmp.codec_.read_binary_v4(is, has_nested8, rem_bytes());
            if (tmp.codec_.num_vectors() != tmp.num_vectors_ || tmp.codec_.dim() != tmp.dim_) {
                throw std::runtime_error("Corrupt BSTRv400 codec geometry mismatch");
            }
            tmp.csr_.read_binary(is, rem_bytes(), tmp.num_vectors_);
            tmp.hub_slot_.read_binary(is, rem_bytes());
            tmp.hub_meta_.read_binary(is, rem_bytes());
            tmp.hub_fastscan_.read_binary(is, rem_bytes());
            tmp.hub_words_.read_binary(is, rem_bytes());
            tmp.loaded_format_version_ = kFormatVersionV400;
        } else if (std::memcmp(leg_magic, kMagicV310, sizeof(kMagicV310)) == 0) {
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
            if (hdr_u32[0] != kFormatVersionV310) throw std::runtime_error("Unsupported BSTRv310 version");
            if (hdr_u32[1] == 0 || hdr_u32[1] > (1U << 20)) throw std::runtime_error("Corrupt BSTRv310 dim");
            if (hdr_u64[0] == 0 || hdr_u64[0] > static_cast<uint64_t>(0x7FFFFFFFU)) throw std::runtime_error("Corrupt BSTRv310 N");
            if (hdr_u64[1] > hdr_u64[0]) throw std::runtime_error("Corrupt BSTRv310 hub_count > N");
            if (hdr_u32[3] >= hdr_u64[0]) throw std::runtime_error("Corrupt BSTRv310 medoid out of bounds");
            if (hdr_u32[4] > static_cast<uint32_t>(KernelKind::Auto)) throw std::runtime_error("Corrupt BSTRv310 kernel kind");
            if (hdr_u32[2] != static_cast<uint32_t>(compute_d_pad(hdr_u32[1]))) throw std::runtime_error("Corrupt BSTRv310 d_pad");

            tmp.dim_ = static_cast<size_t>(hdr_u32[1]);
            tmp.orig_dim_ = tmp.dim_;
            tmp.internal_dim_ = tmp.dim_;
            tmp.metric_ = Metric::L2;
            tmp.ep_ = hdr_u32[3];
            tmp.hub_kernel_ = static_cast<KernelKind>(hdr_u32[4]);
            tmp.num_vectors_ = static_cast<size_t>(hdr_u64[0]);
            tmp.num_hubs_ = static_cast<size_t>(hdr_u64[1]);
            tmp.live_count_ = tmp.num_vectors_;
            tmp.next_ext_id_ = static_cast<uint64_t>(tmp.num_vectors_);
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
            tmp.cfg_.metric = Metric::L2;
            tmp.cfg_.enable_reordering = false;

            tmp.codec_.read_binary(is, rem_bytes());
            if (tmp.codec_.num_vectors() != tmp.num_vectors_ || tmp.codec_.dim() != tmp.dim_) {
                throw std::runtime_error("Corrupt BSTRv310 codec geometry mismatch");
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
            throw std::runtime_error("Invalid BitStrata index magic (expected BSTRv500, BSTRv400, or BSTRv310): " + path);
        }

        // Legacy formats use identity external <-> internal IDs.
        tmp.ext_ids_.allocate(tmp.num_vectors_);
        tmp.ext_to_int_.allocate(tmp.num_vectors_);
        for (size_t i = 0; i < tmp.num_vectors_; ++i) {
            tmp.ext_ids_[i] = static_cast<uint64_t>(i);
            tmp.ext_to_int_[i] = static_cast<uint32_t>(i);
        }
        tmp.validate_hub_and_ids();
        *this = std::move(tmp);
    }

    // Legacy v4.0 writer helper used in tests to prove BSTRv400 backward compatibility.
    void save_index_legacy_v400(const std::string& path) const {
        std::ofstream os(path, std::ios::binary | std::ios::trunc);
        if (!os) throw std::runtime_error("Failed to open legacy v400 file: " + path);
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
        const uint64_t hdr_u64[2] = {static_cast<uint64_t>(num_vectors_), static_cast<uint64_t>(num_hubs_)};
        os.write(reinterpret_cast<const char*>(hdr_u64), sizeof(hdr_u64));
        LegacyHubGraphConfigV40 v4_cfg{};
        v4_cfg.R = effective_R_;
        v4_cfg.L_build = cfg_.L_build;
        v4_cfg.alpha_pass1 = cfg_.alpha_pass1;
        v4_cfg.alpha_pass2 = cfg_.alpha_pass2;
        v4_cfg.hub_ratio = cfg_.hub_ratio;
        v4_cfg.seed = cfg_.seed;
        v4_cfg.build_threads = cfg_.build_threads;
        v4_cfg.use_optimal_clipping = cfg_.use_optimal_clipping;
        v4_cfg.eps_data = cfg_.eps_data;
        v4_cfg.eps_query = cfg_.eps_query;
        v4_cfg.quant_seed = cfg_.quant_seed;
        v4_cfg.builder = cfg_.builder;
        v4_cfg.build_nested8 = cfg_.build_nested8;
        v4_cfg.polish_l = cfg_.polish_l;
        os.write(reinterpret_cast<const char*>(&v4_cfg), sizeof(v4_cfg));
        os.write(reinterpret_cast<const char*>(&build_seconds_), sizeof(build_seconds_));
        codec_.write_binary_v4(os);
        csr_.write_binary(os);
        hub_slot_.write_binary(os);
        hub_meta_.write_binary(os);
        hub_fastscan_.write_binary(os);
        hub_words_.write_binary(os);
        if (!os) throw std::runtime_error("I/O error writing legacy v400 file: " + path);
    }

    // Legacy v3.1 writer helper used in tests to prove strict BSTRv310 backward compatibility.
    void save_index_legacy_v310(const std::string& path) const {
        std::ofstream os(path, std::ios::binary | std::ios::trunc);
        if (!os) throw std::runtime_error("Failed to open legacy index file for writing: " + path);
        os.write(kMagicV310, sizeof(kMagicV310));
        const uint32_t hdr_u32[5] = {
            kFormatVersionV310,
            static_cast<uint32_t>(dim_),
            static_cast<uint32_t>(codec_.d_pad()),
            ep_,
            static_cast<uint32_t>(hub_kernel_),
        };
        os.write(reinterpret_cast<const char*>(hdr_u32), sizeof(hdr_u32));
        const uint64_t hdr_u64[2] = {static_cast<uint64_t>(num_vectors_), static_cast<uint64_t>(num_hubs_)};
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
        if (!os) throw std::runtime_error("I/O error writing legacy index file: " + path);
    }

    HubIndexMemory index_memory_bytes() const noexcept {
        HubIndexMemory m;
        m.plane0_bytes = codec_.plane0_bytes();
        m.plane1_bytes = codec_.plane1_bytes();
        m.nested8_bytes = codec_.nested8_bytes();
        m.metadata_bytes = codec_.metadata_bytes() + hub_slot_.size_bytes() + ext_ids_.size_bytes();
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

    // ========================================================================
    // Zero-Overhead Compile-Time Specialized Search (Pillar 3)
    // ========================================================================
    GraphQueryStats search_graph_one(const float* query,
                                     uint64_t query_id,
                                     const GraphSearchConfig& cfg,
                                     GraphQueryWorkspace& ws,
                                     Candidate* out_topk,
                                     const float* optional_raw_fp32 = nullptr) const noexcept {
        if (has_dynamic_) {
            return search_dynamic_one<false>(query, query_id, nullptr, 0, cfg, ws, out_topk, optional_raw_fp32);
        }
        if (has_deletes_) {
            return search_impl<false, true>(query, query_id, nullptr, 0, cfg, ws, out_topk, optional_raw_fp32);
        }
        return search_impl<false, false>(query, query_id, nullptr, 0, cfg, ws, out_topk, optional_raw_fp32);
    }

    GraphQueryStats search_filtered_one(const float* query,
                                        uint64_t query_id,
                                        const uint64_t* allowed_bitset,
                                        size_t bitset_words,
                                        const GraphSearchConfig& cfg,
                                        GraphQueryWorkspace& ws,
                                        Candidate* out_topk,
                                        const float* optional_raw_fp32 = nullptr) const noexcept {
        if (allowed_bitset == nullptr || bitset_words == 0) {
            fill_sentinel_topk(out_topk, cfg.k);
            return GraphQueryStats{};
        }
        if (has_dynamic_) {
            return search_dynamic_one<true>(query, query_id, allowed_bitset, bitset_words, cfg, ws, out_topk, optional_raw_fp32);
        }
        if (has_deletes_) {
            return search_impl<true, true>(query, query_id, allowed_bitset, bitset_words, cfg, ws, out_topk, optional_raw_fp32);
        }
        return search_impl<true, false>(query, query_id, allowed_bitset, bitset_words, cfg, ws, out_topk, optional_raw_fp32);
    }

    // Zero-copy raw pointer batch search for C-ABI & Python ctypes bindings.
    void search_batch_raw(const float* queries_f32, size_t q_count,
                          const GraphSearchConfig& cfg,
                          Candidate* out_results,
                          const float* optional_raw_fp32 = nullptr) const {
        if (q_count == 0 || queries_f32 == nullptr || out_results == nullptr) return;
        const float* raw_ptr = (optional_raw_fp32 != nullptr) ? optional_raw_fp32 : mmapped_raw_fp32_;
        const uint32_t k = cfg.k;
        const uint32_t n_threads = std::max<uint32_t>(
            1U, std::min<uint32_t>(cfg.threads, static_cast<uint32_t>(q_count)));
        const size_t chunk_size = (q_count <= 2000) ? 8U : 32U;
        std::atomic<size_t> next_idx{0};

        auto run_chunk = [&](GraphQueryWorkspace& ws, size_t start, size_t end) {
            for (size_t qi = start; qi < end; ++qi) {
                (void)search_graph_one(
                    queries_f32 + qi * orig_dim_, static_cast<uint64_t>(qi),
                    cfg, ws, out_results + qi * k, raw_ptr);
            }
        };

        if (n_threads == 1) {
            GraphQueryWorkspace ws;
            ws.init(std::max<size_t>(1, num_vectors_), codec_.d_pad(), codec_.num_words(),
                    codec_.num_groups4(), cfg.b_q, internal_dim_);
            run_chunk(ws, 0, q_count);
        } else {
            std::vector<std::thread> pool;
            pool.reserve(n_threads);
            for (uint32_t tid = 0; tid < n_threads; ++tid) {
                pool.emplace_back([&]() {
                    GraphQueryWorkspace ws;
                    ws.init(std::max<size_t>(1, num_vectors_), codec_.d_pad(), codec_.num_words(),
                            codec_.num_groups4(), cfg.b_q, internal_dim_);
                    while (true) {
                        const size_t start = next_idx.fetch_add(chunk_size, std::memory_order_relaxed);
                        if (start >= q_count) break;
                        run_chunk(ws, start, std::min(q_count, start + chunk_size));
                    }
                });
            }
            for (auto& th : pool) th.join();
        }
    }

    void search_filtered_batch_raw(const float* queries_f32, size_t q_count,
                                   const uint64_t* allowed_bitset, size_t bitset_words,
                                   const GraphSearchConfig& cfg,
                                   Candidate* out_results,
                                   const float* optional_raw_fp32 = nullptr) const {
        if (q_count == 0 || queries_f32 == nullptr || out_results == nullptr) return;
        const float* raw_ptr = (optional_raw_fp32 != nullptr) ? optional_raw_fp32 : mmapped_raw_fp32_;
        const uint32_t k = cfg.k;
        const uint32_t n_threads = std::max<uint32_t>(
            1U, std::min<uint32_t>(cfg.threads, static_cast<uint32_t>(q_count)));
        const size_t chunk_size = (q_count <= 2000) ? 8U : 32U;
        std::atomic<size_t> next_idx{0};

        if (n_threads == 1) {
            GraphQueryWorkspace ws;
            ws.init(std::max<size_t>(1, num_vectors_), codec_.d_pad(), codec_.num_words(),
                    codec_.num_groups4(), cfg.b_q, internal_dim_);
            for (size_t qi = 0; qi < q_count; ++qi) {
                (void)search_filtered_one(
                    queries_f32 + qi * orig_dim_, static_cast<uint64_t>(qi),
                    allowed_bitset, bitset_words, cfg, ws, out_results + qi * k, raw_ptr);
            }
        } else {
            std::vector<std::thread> pool;
            pool.reserve(n_threads);
            for (uint32_t tid = 0; tid < n_threads; ++tid) {
                pool.emplace_back([&]() {
                    GraphQueryWorkspace ws;
                    ws.init(std::max<size_t>(1, num_vectors_), codec_.d_pad(), codec_.num_words(),
                            codec_.num_groups4(), cfg.b_q, internal_dim_);
                    while (true) {
                        const size_t start = next_idx.fetch_add(chunk_size, std::memory_order_relaxed);
                        if (start >= q_count) break;
                        const size_t end = std::min(q_count, start + chunk_size);
                        for (size_t qi = start; qi < end; ++qi) {
                            (void)search_filtered_one(
                                queries_f32 + qi * orig_dim_, static_cast<uint64_t>(qi),
                                allowed_bitset, bitset_words, cfg, ws, out_results + qi * k, raw_ptr);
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
        const float* raw_ptr = (optional_raw_fp32 != nullptr) ? optional_raw_fp32 : mmapped_raw_fp32_;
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

        if (q_count > 0) {
            const size_t warmup_n = std::min<size_t>(32, q_count);
            GraphQueryWorkspace warm_ws;
            warm_ws.init(std::max<size_t>(1, num_vectors_), codec_.d_pad(), codec_.num_words(),
                         codec_.num_groups4(), cfg.b_q, internal_dim_);
            std::vector<Candidate> warm_out(k);
            for (size_t wi = 0; wi < warmup_n; ++wi) {
                const size_t qi = order[wi];
                const GraphQueryStats ws_st = search_graph_one(
                    queries.row(qi), static_cast<uint64_t>(qi), cfg, warm_ws, warm_out.data(), raw_ptr);
                const uint64_t prev = g_bitstrata_dce_sink;
                g_bitstrata_dce_sink = prev ^ ws_st.stage1_scored ^ warm_out[0].id;
            }
        }

        const size_t chunk_size = (q_count <= 2000) ? 8U : 32U;
        std::atomic<size_t> next_idx{0};

        const auto wall_t0 = std::chrono::steady_clock::now();
        if (n_threads == 1) {
            GraphQueryWorkspace ws;
            ws.init(std::max<size_t>(1, num_vectors_), codec_.d_pad(), codec_.num_words(),
                    codec_.num_groups4(), cfg.b_q, internal_dim_);
            for (size_t idx = 0; idx < q_count; ++idx) {
                const size_t qi = order[idx];
                stats[qi] = search_graph_one(queries.row(qi), static_cast<uint64_t>(qi),
                                             cfg, ws, out_results.data() + qi * k, raw_ptr);
            }
        } else {
            std::vector<std::thread> pool;
            pool.reserve(n_threads);
            for (uint32_t tid = 0; tid < n_threads; ++tid) {
                pool.emplace_back([&]() {
                    GraphQueryWorkspace ws;
                    ws.init(std::max<size_t>(1, num_vectors_), codec_.d_pad(), codec_.num_words(),
                            codec_.num_groups4(), cfg.b_q, internal_dim_);
                    while (true) {
                        const size_t start = next_idx.fetch_add(chunk_size, std::memory_order_relaxed);
                        if (start >= q_count) break;
                        const size_t end = std::min(q_count, start + chunk_size);
                        for (size_t idx = start; idx < end; ++idx) {
                            const size_t qi = order[idx];
                            stats[qi] = search_graph_one(queries.row(qi), static_cast<uint64_t>(qi),
                                                         cfg, ws, out_results.data() + qi * k, raw_ptr);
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
    size_t live_count() const noexcept { return live_count_; }
    uint64_t next_ext_id() const noexcept { return next_ext_id_; }
    size_t dim() const noexcept { return dim_; }
    size_t internal_dim() const noexcept { return internal_dim_; }
    size_t d_prefix() const noexcept { return d_prefix_; }
    uint32_t loaded_format_version() const noexcept { return loaded_format_version_; }
    bool hub_uses_turboslice() const noexcept { return hub_uses_turboslice_; }
    bool is_reordered() const noexcept { return reordered_; }
    bool is_mmapped() const noexcept { return mmap_region_ != nullptr && mmap_region_->is_open(); }
    bool has_deletes() const noexcept { return has_deletes_; }
    bool has_dynamic() const noexcept { return has_dynamic_; }
    bool has_inline_fastscan() const noexcept {
        return !fastscan_blocks_.empty() && fastscan_offsets_.size() == num_vectors_ + 1U &&
               fastscan_block_stride_ > 0U;
    }
    bool has_doc_offsets() const noexcept { return doc_offsets_.size() >= 2U; }
    size_t num_docs() const noexcept { return (doc_offsets_.size() >= 2U) ? (doc_offsets_.size() - 1U) : 0U; }
    size_t fastscan_bytes() const noexcept {
        return fastscan_offsets_.size_bytes() + fastscan_blocks_.size_bytes();
    }

    // Set contiguous document token boundary offsets (length num_docs + 1).
    void set_doc_offsets(const uint64_t* offsets, size_t num_docs) {
        if (num_docs == 0) {
            doc_offsets_.reset();
            return;
        }
        if (offsets == nullptr) {
            throw std::invalid_argument("doc_offsets cannot be null when num_docs > 0");
        }
        if (offsets[0] != 0ULL) {
            throw std::invalid_argument("doc_offsets[0] must be 0");
        }
        for (size_t i = 1; i <= num_docs; ++i) {
            if (offsets[i] < offsets[i - 1]) {
                throw std::invalid_argument("doc_offsets must be monotonically non-decreasing");
            }
        }
        if (offsets[num_docs] > static_cast<uint64_t>(next_ext_id_)) {
            throw std::invalid_argument("doc_offsets[num_docs] exceeds indexed token count");
        }
        AlignedBuffer<uint64_t> tmp(num_docs + 1U);
        std::memcpy(tmp.data(), offsets, (num_docs + 1U) * sizeof(uint64_t));
        doc_offsets_ = std::move(tmp);
    }

    // Native Multi-Vector ColBERT / ColPali Late-Interaction MaxSim Retrieval.
    // Stage 1: parallel ANN search per query token + flat bitset doc_id dedup.
    // Stage 2: exact FP32 (when optional_raw_fp32 != nullptr) or quantized MaxSim scoring.
    // Returns top k_docs sorted DESCENDING by MaxSim score (tie-break ascending doc_id).
    void search_multivector(const float* q_tokens, size_t n_q_tokens,
                            uint32_t k_docs, uint32_t cand_per_token,
                            uint32_t ef, uint32_t threads,
                            uint32_t* out_doc_ids, float* out_scores,
                            const float* optional_raw_fp32 = nullptr) const {
        if (k_docs == 0) return;
        for (uint32_t i = 0; i < k_docs; ++i) {
            out_doc_ids[i] = kInvalidId;
            out_scores[i] = -std::numeric_limits<float>::infinity();
        }
        const size_t n_docs = num_docs();
        if (n_docs == 0 || n_q_tokens == 0 || num_vectors_ == 0 || q_tokens == nullptr) {
            return;
        }
        const uint32_t n_threads = (threads > 0U)
                                       ? threads
                                       : std::min<uint32_t>(8U, std::max<uint32_t>(1U, std::thread::hardware_concurrency()));
        const uint32_t tok_k = std::clamp<uint32_t>(
            cand_per_token, 1U, static_cast<uint32_t>(GraphQueryWorkspace::kMaxK));
        const uint32_t tok_ef = std::clamp<uint32_t>(
            std::max<uint32_t>(tok_k, ef), 1U, static_cast<uint32_t>(GraphQueryWorkspace::kMaxEf));

        // Stage 1: parallel per-token search.
        GraphSearchConfig sc;
        sc.k = tok_k;
        sc.ef_min = tok_ef;
        sc.ef_max = tok_ef;
        sc.adaptive_ef = false;
        sc.rerank_k = std::min<uint32_t>(tok_ef, static_cast<uint32_t>(GraphQueryWorkspace::kMaxK));
        sc.rerank_mode = (optional_raw_fp32 != nullptr) ? RerankMode::Fp32 : RerankMode::Auto;
        sc.threads = n_threads;
        sc.b_q = 4U;

        std::vector<Candidate> tok_cands(n_q_tokens * static_cast<size_t>(tok_k));
        search_batch_raw(q_tokens, n_q_tokens, sc, tok_cands.data(), optional_raw_fp32);

        // Deduplicate candidate doc_ids via flat bitset.
        const size_t bs_words = (n_docs + 63U) / 64U;
        std::vector<uint64_t> doc_seen(bs_words, 0ULL);
        std::vector<uint32_t> cand_docs;
        cand_docs.reserve(std::min<size_t>(n_docs, tok_cands.size()));
        const uint64_t* off_ptr = doc_offsets_.data();
        const uint64_t off_end = off_ptr[n_docs];

        for (size_t i = 0; i < tok_cands.size(); ++i) {
            const uint32_t eid = tok_cands[i].id;
            if (eid == kInvalidId || static_cast<uint64_t>(eid) >= off_end) continue;
            const auto it = std::upper_bound(off_ptr, off_ptr + n_docs + 1U, static_cast<uint64_t>(eid));
            if (it == off_ptr) continue;
            const size_t doc_id = static_cast<size_t>((it - off_ptr) - 1);
            if (doc_id >= n_docs) continue;
            const uint64_t bit = uint64_t{1} << (doc_id & 63U);
            if ((doc_seen[doc_id >> 6] & bit) == 0ULL) {
                doc_seen[doc_id >> 6] |= bit;
                cand_docs.push_back(static_cast<uint32_t>(doc_id));
            }
        }
        if (cand_docs.empty()) return;

        // Stage 2: Exact FP32 or Quantized MaxSim scoring across candidate docs.
        std::vector<std::pair<float, uint32_t>> scored(cand_docs.size());
        if (optional_raw_fp32 != nullptr) {
            run_parallel(n_threads, cand_docs.size() >= 16U, [&](uint32_t tid) {
                const size_t step = (n_threads > 1U && cand_docs.size() >= 16U) ? n_threads : 1U;
                for (size_t idx = tid; idx < cand_docs.size(); idx += step) {
                    const uint32_t did = cand_docs[idx];
                    const uint64_t d_beg = off_ptr[did];
                    const uint64_t d_end = off_ptr[did + 1U];
                    float total = 0.0f;
                    for (size_t qi = 0; qi < n_q_tokens; ++qi) {
                        const float* qv = q_tokens + qi * orig_dim_;
                        float best = -std::numeric_limits<float>::infinity();
                        for (uint64_t eid = d_beg; eid < d_end; ++eid) {
                            const float* dv = optional_raw_fp32 + static_cast<size_t>(eid) * orig_dim_;
                            const float s = dot_f32_simd(qv, dv, orig_dim_);
                            if (s > best) best = s;
                        }
                        if (d_end > d_beg) total += best;
                    }
                    scored[idx] = {total, did};
                }
            });
        } else {
            // Pre-quantize all query tokens once for zero-FP32 MaxSim reranking.
            const size_t d_pad = codec_.d_pad();
            AlignedBuffer<float> q_rot_all(n_q_tokens * d_pad);
            AlignedBuffer<uint8_t> q_u_all(n_q_tokens * d_pad);
            AlignedBuffer<int8_t> q_i8_all(n_q_tokens * d_pad);
            std::vector<QueryQuantized> qq_all(n_q_tokens);
            std::vector<float> q_norm_sq_all(n_q_tokens, 0.0f);
            std::vector<float> q_dot_c_all(n_q_tokens, 0.0f);
            std::vector<float> q_int_buf(internal_dim_, 0.0f);
            const float* centroid = codec_.centroid_buf().data();

            for (size_t qi = 0; qi < n_q_tokens; ++qi) {
                const float* qv = q_tokens + qi * orig_dim_;
                q_norm_sq_all[qi] = compute_vec_norm_sq(qv, orig_dim_);
                const float* q_for_c = qv;
                if (metric_ != Metric::L2) {
                    transform_vector_to_internal(qv, orig_dim_, metric_, mips_max_norm_,
                                                 true, q_int_buf.data());
                    q_for_c = q_int_buf.data();
                }
                qq_all[qi] = codec_.prepare_query_i8(
                    q_for_c, static_cast<uint64_t>(qi), 4U, false,
                    q_rot_all.data() + qi * d_pad,
                    q_u_all.data() + qi * d_pad,
                    q_i8_all.data() + qi * d_pad, 0);
                q_dot_c_all[qi] = dot_f32_simd(q_for_c, centroid, internal_dim_);
            }

            run_parallel(n_threads, cand_docs.size() >= 16U, [&](uint32_t tid) {
                const size_t step = (n_threads > 1U && cand_docs.size() >= 16U) ? n_threads : 1U;
                for (size_t idx = tid; idx < cand_docs.size(); idx += step) {
                    const uint32_t did = cand_docs[idx];
                    const uint64_t d_beg = off_ptr[did];
                    const uint64_t d_end = off_ptr[did + 1U];
                    float total = 0.0f;
                    for (size_t qi = 0; qi < n_q_tokens; ++qi) {
                        const QueryQuantized& qq = qq_all[qi];
                        const int8_t* qi8 = q_i8_all.data() + qi * d_pad;
                        const float qns = q_norm_sq_all[qi];
                        const float q_norm = std::sqrt(qns);
                        float best = -std::numeric_limits<float>::infinity();
                        for (uint64_t eid = d_beg; eid < d_end; ++eid) {
                            if (eid >= ext_to_int_.size()) continue;
                            const uint32_t uid = ext_to_int_[static_cast<size_t>(eid)];
                            if (uid == kInvalidId || uid >= static_cast<uint32_t>(num_vectors_) ||
                                is_base_deleted(uid)) {
                                continue;
                            }
                            const float d2 = codec_.refine_stage2_nibbles(uid, qq, qi8);
                            float s = 0.0f;
                            if (metric_ == Metric::Cosine) {
                                s = q_norm * (1.0f - 0.5f * d2);
                            } else if (metric_ == Metric::IP) {
                                s = 0.5f * (qns + mips_max_norm_ * mips_max_norm_ - d2);
                            } else {
                                // L2 fallback: reconstruct inner product from centroid + residual
                                s = 0.5f * (qns + codec_.f_add(uid) - d2) + q_dot_c_all[qi];
                            }
                            if (s > best) best = s;
                        }
                        if (std::isfinite(best)) total += best;
                    }
                    scored[idx] = {total, did};
                }
            });
        }

        std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        });
        const size_t out_n = std::min<size_t>(k_docs, scored.size());
        for (size_t i = 0; i < out_n; ++i) {
            out_scores[i] = scored[i].first;
            out_doc_ids[i] = scored[i].second;
        }
    }

    // Build a PDX vertical 4-dim progressive index aligned to this codec's FHT-Kac rotation.
    void build_pdx_index(const float* raw_f32, size_t n, size_t orig_dim, PdxIndex& out_pdx) const {
        if (n == 0 || orig_dim == 0 || raw_f32 == nullptr) {
            out_pdx.clear();
            return;
        }
        if (metric_ == Metric::L2) {
            out_pdx.build_with_codec(raw_f32, n, orig_dim, codec_);
        } else {
            AlignedBuffer<float> transformed(n * internal_dim_);
            for (size_t i = 0; i < n; ++i) {
                transform_vector_to_internal(raw_f32 + i * orig_dim, orig_dim,
                                             metric_, mips_max_norm_, false,
                                             transformed.data() + i * internal_dim_);
            }
            out_pdx.build_with_codec(transformed.data(), n, internal_dim_, codec_);
        }
    }
    Metric metric() const noexcept { return metric_; }
    float mips_max_norm() const noexcept { return mips_max_norm_; }
    const float* mmapped_raw_fp32() const noexcept { return mmapped_raw_fp32_; }
    KernelKind hub_kernel() const noexcept { return hub_kernel_; }
    BuilderKind builder_kind() const noexcept { return cfg_.builder; }
    uint64_t external_id(uint32_t internal_id) const noexcept { return ext_ids_[internal_id]; }

private:
    static constexpr uint32_t kInvalidId = std::numeric_limits<uint32_t>::max();

    struct DeltaNode {
        uint64_t ext_id = 0;
        bool deleted = false;
        std::vector<float> raw_orig;
        std::vector<float> vec_internal;
        std::vector<uint32_t> adj;
    };

    static void fill_sentinel_topk(Candidate* out_topk, uint32_t k) noexcept {
        const uint32_t ck = std::clamp<uint32_t>(k, 1U, static_cast<uint32_t>(GraphQueryWorkspace::kMaxK));
        for (uint32_t i = 0; i < ck; ++i) {
            out_topk[i].dist = std::numeric_limits<float>::infinity();
            out_topk[i].id = kInvalidId;
        }
    }

    bool is_base_deleted(uint32_t internal_id) const noexcept {
        if (!has_deletes_ || deleted_bitset_.empty()) return false;
        return ((deleted_bitset_[internal_id >> 6] >> (internal_id & 63U)) & uint64_t{1}) != 0ULL;
    }

    bool is_unified_deleted(uint32_t uid) const noexcept {
        if (uid < static_cast<uint32_t>(num_vectors_)) {
            return is_base_deleted(uid);
        }
        const size_t di = static_cast<size_t>(uid) - num_vectors_;
        return (di >= delta_nodes_.size()) || delta_nodes_[di].deleted;
    }

    bool is_ext_allowed(uint64_t eid, const uint64_t* allowed_bitset, size_t bitset_words) const noexcept {
        const size_t w = static_cast<size_t>(eid >> 6);
        if (w >= bitset_words) return false;
        return ((allowed_bitset[w] >> (eid & 63U)) & uint64_t{1}) != 0ULL;
    }

    bool is_internal_allowed(uint32_t internal_id, const uint64_t* allowed_bitset, size_t bitset_words) const noexcept {
        return is_ext_allowed(ext_ids_[internal_id], allowed_bitset, bitset_words);
    }

    size_t count_allowed_live(const uint64_t* allowed_bitset, size_t bitset_words) const noexcept {
        const size_t max_words = (static_cast<size_t>(next_ext_id_) + 63U) / 64U;
        const size_t lim = std::min(bitset_words, max_words);
        size_t total = 0;
        for (size_t w = 0; w < lim; ++w) {
            uint64_t word = allowed_bitset[w];
            if (w + 1 == max_words) {
                const uint32_t tail = static_cast<uint32_t>(next_ext_id_ & 63U);
                if (tail != 0U) {
                    word &= (uint64_t{1} << tail) - 1ULL;
                }
            }
            if (!has_deletes_ && !has_dynamic_ && ext_to_int_.size() == num_vectors_) {
                total += static_cast<size_t>(__builtin_popcountll(word));
            } else {
                while (word != 0ULL) {
                    const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(word));
                    word &= (word - 1ULL);
                    const uint64_t eid = (static_cast<uint64_t>(w) << 6) | bit;
                    if (eid < ext_to_int_.size()) {
                        const uint32_t uid = ext_to_int_[static_cast<size_t>(eid)];
                        if (uid != kInvalidId && !is_unified_deleted(uid)) {
                            ++total;
                        }
                    }
                }
            }
        }
        return total;
    }

    // Core compile-time specialized graph search (Pillar 3).
    // When <HasFilter=false, HasDeletes=false>, zero filter/tombstone branches exist in the inner loops!
    template <bool HasFilter, bool HasDeletes>
    GraphQueryStats search_impl(const float* query,
                                uint64_t query_id,
                                const uint64_t* allowed_bitset,
                                size_t bitset_words,
                                const GraphSearchConfig& cfg,
                                GraphQueryWorkspace& ws,
                                Candidate* out_topk,
                                const float* optional_raw_fp32) const noexcept {
        GraphQueryStats st;
        const auto t0 = std::chrono::steady_clock::now();

        const uint32_t k = std::clamp<uint32_t>(
            cfg.k, 1U, static_cast<uint32_t>(GraphQueryWorkspace::kMaxK));
        if (num_vectors_ == 0) {
            fill_sentinel_topk(out_topk, k);
            return st;
        }
        const uint32_t ef_max = std::clamp<uint32_t>(
            std::max<uint32_t>(k, cfg.ef_max), 1U, static_cast<uint32_t>(GraphQueryWorkspace::kMaxEf));
        const uint32_t ef_min = std::clamp<uint32_t>(std::max<uint32_t>(k, cfg.ef_min), 1U, ef_max);
        const uint32_t ef_cap = ef_max;
        const size_t d_pad = codec_.d_pad();

        // Prepare query in internal metric space (L2: zero copy!).
        const float* q_for_codec = query;
        float q_norm_sq = 0.0f;
        float q_is_zero = 0.0f;
        if (metric_ != Metric::L2) {
            transform_vector_to_internal(query, orig_dim_, metric_, mips_max_norm_,
                                         true, ws.q_internal.data());
            q_for_codec = ws.q_internal.data();
            if (metric_ == Metric::IP) {
                q_norm_sq = compute_vec_norm_sq(query, orig_dim_);
            } else {
                q_is_zero = (compute_vec_norm(query, orig_dim_) < 1e-12f) ? 1.0f : 0.0f;
            }
        }

        // Direct exact/quantized low-selectivity filter fast path (Pillar 3).
        if constexpr (HasFilter) {
            const size_t allowed_count = count_allowed_live(allowed_bitset, bitset_words);
            if (allowed_count == 0) {
                fill_sentinel_topk(out_topk, k);
                const auto t1 = std::chrono::steady_clock::now();
                st.latency_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
                return st;
            }
            const double selectivity =
                (live_count_ > 0) ? (static_cast<double>(allowed_count) / static_cast<double>(live_count_)) : 0.0;
            if (selectivity < 0.015 || allowed_count <= std::max<size_t>(512U, static_cast<size_t>(ef_max) * 4U)) {
                return search_filtered_direct_scan(
                    query, q_for_codec, q_norm_sq, q_is_zero, query_id,
                    allowed_bitset, bitset_words, cfg, ws, out_topk, optional_raw_fp32, st, t0);
            }
        }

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
            q_for_codec, query_id, cfg.b_q, cfg.legacy_deterministic_mode,
            ws.q_rot.data(), ws.q_u.data(), ws.q_i8.data(), prefix_dims);

        const bool use_inline_fs = (!HasFilter && !HasDeletes &&
                                    resolve_fastscan(cfg.fastscan_mode, orig_dim_) &&
                                    has_inline_fastscan() && cfg.b_q == 4U &&
                                    eff_prefilter != PrefilterMode::None);
        const bool hub_can_fastscan = (!hub_uses_turboslice_ && !hub_fastscan_.empty() &&
                                       hub_kernel_ == KernelKind::Split256);
        const bool hub_can_vpop = (!hub_uses_turboslice_ && !hub_words_.empty() &&
                                   hub_kernel_ == KernelKind::Vpopcnt);

        if (use_inline_fs || (hub_can_fastscan && !use_turboslice && eff_prefilter != PrefilterMode::None)) {
            prepare_query_fastscan32(ws.q_u.data(), d_pad, ws.lut_fastscan.data());
        }
        if (!use_inline_fs && (use_plane0_cold || hub_can_vpop || (eff_prefilter == PrefilterMode::Plane0 && num_hubs_ > 0))) {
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
            if (ef_cap == 0U || ef_cap > GraphQueryWorkspace::kMaxEf) return false;
            if (beam_len >= ef_cap) {
                const size_t last_idx = static_cast<size_t>(ef_cap - 1U);
                if (!beam_better(d2_ex, id, ws.beam[last_idx])) return false;
                size_t lo = 0;
                size_t hi = last_idx;
                while (lo < hi) {
                    const size_t mid = lo + ((hi - lo) >> 1);
                    if (beam_better(d2_ex, id, ws.beam[mid])) hi = mid;
                    else lo = mid + 1;
                }
                if (lo < last_idx) {
                    std::memmove(&ws.beam[lo + 1], &ws.beam[lo], (last_idx - lo) * sizeof(BeamEntry));
                }
                ws.beam[lo].set(d2_ex, id);
                if (lo < static_cast<size_t>(first_unexpanded)) first_unexpanded = static_cast<uint32_t>(lo);
                return lo < static_cast<size_t>(watch_k);
            }
            const size_t len = static_cast<size_t>(beam_len);
            size_t lo = 0;
            size_t hi = len;
            while (lo < hi) {
                const size_t mid = lo + ((hi - lo) >> 1);
                if (beam_better(d2_ex, id, ws.beam[mid])) hi = mid;
                else lo = mid + 1;
            }
            if (lo < len) {
                std::memmove(&ws.beam[lo + 1], &ws.beam[lo], (len - lo) * sizeof(BeamEntry));
            }
            ws.beam[lo].set(d2_ex, id);
            ++beam_len;
            if (lo < static_cast<size_t>(first_unexpanded)) first_unexpanded = static_cast<uint32_t>(lo);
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
            if (prefix_dims >= 128U) _mm_prefetch(np + 64, _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(codec_.f_add_ptr(id)), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(codec_.f_rescale_ex_ptr(id)), _MM_HINT_T0);
#else
            (void)id;
#endif
        };

        auto node_admissible = [&](uint32_t id) noexcept -> bool {
            if constexpr (HasDeletes) {
                if (is_base_deleted(id)) return false;
            }
            if constexpr (HasFilter) {
                if (!is_internal_allowed(id, allowed_bitset, bitset_words)) return false;
            }
            (void)id;
            return true;
        };

        auto score_unvis_list = [&](const uint32_t* ids, uint32_t cnt,
                                    bool beam_full_now, float beam_worst_now,
                                    bool& topk_changed_flag) noexcept {
            const uint32_t pf_init = std::min<uint32_t>(4U, cnt);
            for (uint32_t i = 0; i < pf_init; ++i) prefetch_cand4(ids[i]);
            for (uint32_t i = 0; i < cnt; ++i) {
                if (i + 4U < cnt) prefetch_cand4(ids[i + 4U]);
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
                if (insert_beam(d2_ex, cid)) topk_changed_flag = true;
            }
        };

        // Predicate-aware entry point seeding.
        if constexpr (!HasFilter && !HasDeletes) {
            (void)ws.visited.test_and_set(ep_);
            const float d2_ep = codec_.refine_stage2_nibbles(ep_, qq, ws.q_i8.data());
            (void)insert_beam(d2_ep, ep_);
            ++st.stage1_scored;
            ++st.stage2_refined;
        } else {
            uint32_t seeded = 0;
            if (node_admissible(ep_)) {
                (void)ws.visited.test_and_set(ep_);
                const float d2_ep = codec_.refine_stage2_nibbles(ep_, qq, ws.q_i8.data());
                (void)insert_beam(d2_ep, ep_);
                ++st.stage1_scored;
                ++st.stage2_refined;
                ++seeded;
            }
            const size_t stride = std::max<size_t>(1, num_vectors_ / 32U);
            for (size_t id = 0; id < num_vectors_ && seeded < 16U; id += stride) {
                const uint32_t uid = static_cast<uint32_t>(id);
                if (node_admissible(uid) && !ws.visited.test_and_set(uid)) {
                    const float d2 = codec_.refine_stage2_nibbles(uid, qq, ws.q_i8.data());
                    (void)insert_beam(d2, uid);
                    ++st.stage1_scored;
                    ++st.stage2_refined;
                    ++seeded;
                }
            }
            if (seeded == 0) {
                for (size_t id = 0; id < num_vectors_ && seeded < 8U; ++id) {
                    const uint32_t uid = static_cast<uint32_t>(id);
                    if (node_admissible(uid) && !ws.visited.test_and_set(uid)) {
                        const float d2 = codec_.refine_stage2_nibbles(uid, qq, ws.q_i8.data());
                        (void)insert_beam(d2, uid);
                        ++st.stage1_scored;
                        ++st.stage2_refined;
                        ++seeded;
                    }
                }
            }
        }

        uint32_t no_improve_hops = 0;
        float best_kth_dist = std::numeric_limits<float>::infinity();
        const size_t num_words = codec_.num_words();
        const size_t num_groups4 = codec_.num_groups4();

        while (st.hops < ef_max) {
            while (first_unexpanded < beam_len && ws.beam[first_unexpanded].is_expanded()) {
                ++first_unexpanded;
            }
            if (first_unexpanded >= beam_len) break;
            const uint32_t pick = first_unexpanded;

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

            if constexpr (!HasFilter && !HasDeletes) {
                if (use_inline_fs) {
                    if (hub_slot_[u] >= 0) ++st.hub_hits;
                    // MAD-ANNS Stage-1 prefetch: warm the next unexpanded beam entry's
                    // FastScan-32 offset, block header/codes, and norm metadata.
                    uint32_t next_pick = pick + 1U;
                    while (next_pick < beam_len && ws.beam[next_pick].is_expanded()) {
                        ++next_pick;
                    }
                    if (next_pick < beam_len) {
                        const uint32_t next_u = ws.beam[next_pick].id();
                        prefetch_t0(fastscan_offsets_.data() + next_u);
                        prefetch_t0(codec_.f_add_ptr(next_u));
                        const uint32_t next_bi = fastscan_offsets_[next_u];
                        if (next_bi < fastscan_offsets_[next_u + 1U]) {
                            const uint8_t* next_blk = fastscan_blocks_.data() +
                                                      static_cast<size_t>(next_bi) * fastscan_block_stride_;
                            prefetch_t0(next_blk);
                            prefetch_t0(next_blk + sizeof(FastScan32Meta));
                        }
                    }

                    const uint32_t blk_beg = fastscan_offsets_[u];
                    const uint32_t blk_end = fastscan_offsets_[u + 1U];
                    uint32_t surv_count = 0;
                    for (uint32_t bi = blk_beg; bi < blk_end; ++bi) {
                        const uint8_t* blk_ptr = fastscan_blocks_.data() + static_cast<size_t>(bi) * fastscan_block_stride_;
                        const auto* meta = reinterpret_cast<const FastScan32Meta*>(blk_ptr);
                        uint32_t unvis_mask = 0U;
                        for (uint32_t lane = 0; lane < 32U; ++lane) {
                            const uint32_t nb = meta->neighbor_ids[lane];
                            if (nb == kInvalidId) break;
                            if (!ws.visited.test_and_set(nb)) {
                                unvis_mask |= (uint32_t{1} << lane);
                            }
                        }
                        if (unvis_mask == 0U) continue;
                        if (!beam_full || __builtin_popcount(unvis_mask) < 6) {
                            uint32_t m = unvis_mask;
                            while (m != 0U) {
                                const uint32_t lane = static_cast<uint32_t>(__builtin_ctz(m));
                                m &= (m - 1U);
                                ++st.stage1_scored;
                                if (surv_count < 64U) ws.surv_ids[surv_count++] = meta->neighbor_ids[lane];
                            }
                        } else {
                            score_fastscan32_block(blk_ptr + sizeof(FastScan32Meta), num_groups4,
                                                   ws.lut_fastscan.data(), ws.s_int);
                            uint32_t m = unvis_mask;
                            while (m != 0U) {
                                const uint32_t lane = static_cast<uint32_t>(__builtin_ctz(m));
                                m &= (m - 1U);
                                ++st.stage1_scored;
                                const float d2_hat = eval_stage1(meta->f_add[lane], meta->f_rescale[lane],
                                                                 meta->popcnt_b[lane], ws.s_int[lane]);
                                const float gate = beam_worst + gate_scale * meta->f_error_base[lane];
                                if (d2_hat < gate && surv_count < 64U) ws.surv_ids[surv_count++] = meta->neighbor_ids[lane];
                            }
                        }
                    }
                    const uint32_t pf_init = std::min<uint32_t>(4U, surv_count);
                    for (uint32_t s = 0; s < pf_init; ++s) prefetch_cand4(ws.surv_ids[s]);
                    for (uint32_t s = 0; s < surv_count; ++s) {
                        if (s + 4U < surv_count) prefetch_cand4(ws.surv_ids[s + 4U]);
                        const uint32_t cid = ws.surv_ids[s];
                        float d2_ex = 0.0f;
                        if (use_turboslice) {
                            const float cur_worst =
                                (beam_len >= ef_cap && ef_cap > 0U && ef_cap <= GraphQueryWorkspace::kMaxEf)
                                    ? ws.beam[ef_cap - 1U].dist
                                    : beam_worst;
                            const bool full_now = beam_full || (beam_len >= ef_cap);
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
                        if (insert_beam(d2_ex, cid)) topk_changed = true;
                    }
                } else {
                // PURE ZERO-OVERHEAD STATIC PATH (identical to BitStrata v4.2/v5.0).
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
                            if (d2_hat < gate && surv_count < 32U) ws.surv_ids[surv_count++] = nb;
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
                            if (d2_hat < gate && surv_count < 32U) ws.surv_ids[surv_count++] = nb;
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
                        uint32_t unvis_cnt = 0;
                        for (uint32_t lane = 0; lane < deg; ++lane) {
                            const uint32_t nb = hm.neighbor_ids[lane];
                            if (!ws.visited.test_and_set(nb) && unvis_cnt < 32U) ws.unvis_buf[unvis_cnt++] = nb;
                        }
                        uint32_t surv_count = 0;
                        for (uint32_t i = 0; i < unvis_cnt; ++i) {
                            const uint32_t nb = ws.unvis_buf[i];
                            ++st.stage1_scored;
                            const int32_t s_nb = codec_.score_single_plane0_vpop(nb, ws.q_planes.data(), cfg.b_q);
                            const float d2_hat = eval_stage1(codec_.f_add(nb), codec_.f_rescale(nb),
                                                             codec_.popcnt_b(nb), s_nb);
                            const float gate = beam_worst + gate_scale * codec_.f_error_base(nb);
                            if (d2_hat < gate && surv_count < 32U) ws.surv_ids[surv_count++] = nb;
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
                        uint32_t unvis_cnt = 0;
                        for (uint32_t lane = 0; lane < deg; ++lane) {
                            const uint32_t nb = hm.neighbor_ids[lane];
                            if (!ws.visited.test_and_set(nb) && unvis_cnt < 32U) ws.unvis_buf[unvis_cnt++] = nb;
                        }
                        score_unvis_list(ws.unvis_buf, unvis_cnt, beam_full, beam_worst, topk_changed);
                    }
                } else if (!use_plane0_cold) {
                    const uint32_t deg = csr_.decode_neighbors(u, ws.nbr_buf);
                    uint32_t unvis_cnt = 0;
                    for (uint32_t j = 0; j < deg; ++j) {
                        const uint32_t nb = ws.nbr_buf[j];
                        if (!ws.visited.test_and_set(nb) && unvis_cnt < 64U) ws.unvis_buf[unvis_cnt++] = nb;
                    }
                    score_unvis_list(ws.unvis_buf, unvis_cnt, beam_full, beam_worst, topk_changed);
                } else {
                    const uint32_t deg = csr_.decode_neighbors(u, ws.nbr_buf);
                    uint32_t unvis_cnt = 0;
                    for (uint32_t j = 0; j < deg; ++j) {
                        const uint32_t nb = ws.nbr_buf[j];
                        if (!ws.visited.test_and_set(nb) && unvis_cnt < 64U) ws.unvis_buf[unvis_cnt++] = nb;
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
                        if (d2_hat < gate && surv_count < 64U) ws.surv_ids[surv_count++] = nb;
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
                }  // end !use_inline_fs
            } else {
                // Filtered and/or tombstone-aware expansion with bounded 2-hop predicate tunneling.
                uint32_t deg = 0;
                const int32_t hslot = hub_slot_[u];
                if (hslot >= 0) {
                    ++st.hub_hits;
                    const HubMetaBlock& hm = hub_meta_[static_cast<size_t>(hslot)];
                    deg = static_cast<uint32_t>(hm.valid_deg);
                    std::memcpy(ws.nbr_buf, hm.neighbor_ids, deg * sizeof(uint32_t));
                } else {
                    deg = csr_.decode_neighbors(u, ws.nbr_buf);
                }

                uint32_t unvis_cnt = 0;
                uint32_t tun_cnt = 0;
                for (uint32_t j = 0; j < deg; ++j) {
                    const uint32_t nb = ws.nbr_buf[j];
                    if (ws.visited.test_and_set(nb)) continue;
                    if (node_admissible(nb)) {
                        if (unvis_cnt < 64U) ws.unvis_buf[unvis_cnt++] = nb;
                    } else if (tun_cnt < 32U) {
                        ws.tunnel_buf[tun_cnt++] = nb;
                    }
                }
                // Include MERIT repair overlay edges if present after deletions.
                if constexpr (HasDeletes) {
                    if (u < extra_adj_.size()) {
                        for (uint32_t nb : extra_adj_[u]) {
                            if (nb >= num_vectors_ || ws.visited.test_and_set(nb)) continue;
                            if (node_admissible(nb)) {
                                if (unvis_cnt < 64U) ws.unvis_buf[unvis_cnt++] = nb;
                            } else if (tun_cnt < 32U) {
                                ws.tunnel_buf[tun_cnt++] = nb;
                            }
                        }
                    }
                }
                // Bounded 2-hop tunneling through disallowed/deleted neighbors.
                for (uint32_t ti = 0; ti < tun_cnt && unvis_cnt < 64U; ++ti) {
                    const uint32_t tnode = ws.tunnel_buf[ti];
                    uint32_t tdeg = 0;
                    const int32_t th = hub_slot_[tnode];
                    if (th >= 0) {
                        const HubMetaBlock& thm = hub_meta_[static_cast<size_t>(th)];
                        tdeg = static_cast<uint32_t>(thm.valid_deg);
                        std::memcpy(ws.tunnel_nbr, thm.neighbor_ids, tdeg * sizeof(uint32_t));
                    } else {
                        tdeg = csr_.decode_neighbors(tnode, ws.tunnel_nbr);
                    }
                    for (uint32_t j = 0; j < tdeg && unvis_cnt < 64U; ++j) {
                        const uint32_t nb2 = ws.tunnel_nbr[j];
                        if (ws.visited.test_and_set(nb2)) continue;
                        if (node_admissible(nb2)) {
                            ws.unvis_buf[unvis_cnt++] = nb2;
                        }
                    }
                }
                score_unvis_list(ws.unvis_buf, unvis_cnt, beam_full, beam_worst, topk_changed);
            }

            if (beam_len >= k) {
                const float cur_kth = ws.beam[k - 1U].dist;
                const bool rel_improved = (cur_kth < best_kth_dist * (1.0f - 1e-4f));
                if (rel_improved) best_kth_dist = cur_kth;
                if (topk_changed || prev_beam_len < k || rel_improved) no_improve_hops = 0U;
                else ++no_improve_hops;
            } else {
                no_improve_hops = 0U;
            }
        }

        // Phase C: Reranking dispatch + metric distance conversion + external ID translation.
        finalize_topk(query, q_norm_sq, q_is_zero, qq, beam_len, k, cfg, ws, out_topk, optional_raw_fp32);

        const auto t1 = std::chrono::steady_clock::now();
        st.latency_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        return st;
    }

    void finalize_topk(const float* query, float q_norm_sq, float q_is_zero,
                       const QueryQuantized& qq, uint32_t beam_len, uint32_t k,
                       const GraphSearchConfig& cfg, GraphQueryWorkspace& ws,
                       Candidate* out_topk, const float* optional_raw_fp32) const noexcept {
        RerankMode eff_rerank = cfg.rerank_mode;
        if (eff_rerank == RerankMode::Auto) {
            if (cfg.rerank_k > 0) {
                if (optional_raw_fp32 != nullptr) eff_rerank = RerankMode::Fp32;
                else if (codec_.has_nested8()) eff_rerank = RerankMode::Nested8;
                else eff_rerank = RerankMode::None;
            } else {
                eff_rerank = RerankMode::None;
            }
        }

        if (cfg.rerank_k > 0 && eff_rerank == RerankMode::Fp32 && optional_raw_fp32 != nullptr) {
            const uint32_t rerank_n = std::min<uint32_t>(beam_len, std::max<uint32_t>(k, cfg.rerank_k));
            for (uint32_t i = 0; i < k; ++i) {
                ws.topk[i].dist = std::numeric_limits<float>::infinity();
                ws.topk[i].id = kInvalidId;
            }
            // MAD-ANNS Stage-2 2-ahead prefetch pipeline for FP32 reranking.
            const uint32_t pf_warm = std::min<uint32_t>(2U, rerank_n);
            for (uint32_t w = 0; w < pf_warm; ++w) {
                const uint64_t weid = ext_ids_[ws.beam[w].id()];
                const float* wptr = optional_raw_fp32 + static_cast<size_t>(weid) * orig_dim_;
                prefetch_t0(wptr);
                if (orig_dim_ >= 32U) prefetch_t0(wptr + 16);
            }
            for (uint32_t i = 0; i < rerank_n; ++i) {
                if (i + 2U < rerank_n) {
                    const uint64_t peid = ext_ids_[ws.beam[i + 2U].id()];
                    const float* pptr = optional_raw_fp32 + static_cast<size_t>(peid) * orig_dim_;
                    prefetch_t0(pptr);
                    if (orig_dim_ >= 32U) prefetch_t0(pptr + 16);
                }
                const uint32_t cid = ws.beam[i].id();
                const uint64_t eid = ext_ids_[cid];
                const float* raw_vec = optional_raw_fp32 + static_cast<size_t>(eid) * orig_dim_;
                const float exact_d = (metric_ == Metric::L2)
                    ? l2_sq_f32_simd(raw_vec, query, orig_dim_)
                    : exact_metric_dist_from_raw(query, ws.q_internal.data(), q_is_zero, raw_vec, orig_dim_, metric_);
                const uint32_t out_id = static_cast<uint32_t>(eid);
                if (candidate_better(exact_d, out_id, ws.topk[k - 1])) {
                    uint32_t pos = k - 1;
                    while (pos > 0 && candidate_better(exact_d, out_id, ws.topk[pos - 1])) {
                        ws.topk[pos] = ws.topk[pos - 1];
                        --pos;
                    }
                    ws.topk[pos].dist = exact_d;
                    ws.topk[pos].id = out_id;
                }
            }
        } else if (cfg.rerank_k > 0 && eff_rerank == RerankMode::Nested8 && codec_.has_nested8()) {
            const uint32_t rerank_n = std::min<uint32_t>(beam_len, std::max<uint32_t>(k, cfg.rerank_k));
            for (uint32_t i = 0; i < k; ++i) {
                ws.topk[i].dist = std::numeric_limits<float>::infinity();
                ws.topk[i].id = kInvalidId;
            }
            // MAD-ANNS Stage-2 2-ahead prefetch pipeline for Nested8 reranking.
            const uint32_t pf_warm = std::min<uint32_t>(2U, rerank_n);
            for (uint32_t w = 0; w < pf_warm; ++w) {
                const uint32_t wcid = ws.beam[w].id();
                prefetch_t0(codec_.vec_nibbles(wcid));
                prefetch_t0(codec_.vec_residual(wcid));
                prefetch_t0(codec_.f_add_ptr(wcid));
            }
            for (uint32_t i = 0; i < rerank_n; ++i) {
                if (i + 2U < rerank_n) {
                    const uint32_t pcid = ws.beam[i + 2U].id();
                    prefetch_t0(codec_.vec_nibbles(pcid));
                    prefetch_t0(codec_.vec_residual(pcid));
                    prefetch_t0(codec_.f_add_ptr(pcid));
                }
                const uint32_t cid = ws.beam[i].id();
                const float n8_d2 = codec_.refine_nested8(cid, qq, ws.q_i8.data());
                const float out_d = internal_l2_to_metric_dist(n8_d2, metric_, q_norm_sq, mips_max_norm_);
                const uint32_t out_id = static_cast<uint32_t>(ext_ids_[cid]);
                if (candidate_better(out_d, out_id, ws.topk[k - 1])) {
                    uint32_t pos = k - 1;
                    while (pos > 0 && candidate_better(out_d, out_id, ws.topk[pos - 1])) {
                        ws.topk[pos] = ws.topk[pos - 1];
                        --pos;
                    }
                    ws.topk[pos].dist = out_d;
                    ws.topk[pos].id = out_id;
                }
            }
        } else {
            const uint32_t copy_n = std::min<uint32_t>(beam_len, k);
            for (uint32_t i = 0; i < copy_n; ++i) {
                ws.topk[i].dist = internal_l2_to_metric_dist(ws.beam[i].dist, metric_, q_norm_sq, mips_max_norm_);
                ws.topk[i].id = static_cast<uint32_t>(ext_ids_[ws.beam[i].id()]);
            }
            for (uint32_t i = copy_n; i < k; ++i) {
                ws.topk[i].dist = std::numeric_limits<float>::infinity();
                ws.topk[i].id = kInvalidId;
            }
        }
        std::memcpy(out_topk, ws.topk, static_cast<size_t>(k) * sizeof(Candidate));
    }

    // Ultra-low selectivity direct ctzll scan over allowed live IDs.
    GraphQueryStats search_filtered_direct_scan(
        const float* query, const float* q_for_codec, float q_norm_sq, float q_is_zero,
        uint64_t query_id, const uint64_t* allowed_bitset, size_t bitset_words,
        const GraphSearchConfig& cfg, GraphQueryWorkspace& ws,
        Candidate* out_topk, const float* optional_raw_fp32,
        GraphQueryStats& st, std::chrono::steady_clock::time_point t0) const noexcept {
        const uint32_t k = std::clamp<uint32_t>(
            cfg.k, 1U, static_cast<uint32_t>(GraphQueryWorkspace::kMaxK));
        const QueryQuantized qq = codec_.prepare_query_i8(
            q_for_codec, query_id, cfg.b_q, cfg.legacy_deterministic_mode,
            ws.q_rot.data(), ws.q_u.data(), ws.q_i8.data(), 0);
        const bool use_fp32 = (optional_raw_fp32 != nullptr && cfg.rerank_mode != RerankMode::None &&
                               cfg.rerank_mode != RerankMode::Nested8);
        const bool use_n8 = (!use_fp32 && codec_.has_nested8() && cfg.rerank_mode != RerankMode::None);

        for (uint32_t i = 0; i < k; ++i) {
            ws.topk[i].dist = std::numeric_limits<float>::infinity();
            ws.topk[i].id = kInvalidId;
        }

        const size_t max_words = (static_cast<size_t>(next_ext_id_) + 63U) / 64U;
        const size_t lim = std::min(bitset_words, max_words);
        for (size_t w = 0; w < lim; ++w) {
            uint64_t word = allowed_bitset[w];
            if (w + 1 == max_words) {
                const uint32_t tail = static_cast<uint32_t>(next_ext_id_ & 63U);
                if (tail != 0U) word &= (uint64_t{1} << tail) - 1ULL;
            }
            while (word != 0ULL) {
                const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(word));
                word &= (word - 1ULL);
                const uint64_t eid = (static_cast<uint64_t>(w) << 6) | bit;
                if (eid >= ext_to_int_.size()) continue;
                const uint32_t uid = ext_to_int_[static_cast<size_t>(eid)];
                if (uid == kInvalidId || uid >= static_cast<uint32_t>(num_vectors_) || is_base_deleted(uid)) {
                    continue;
                }
                ++st.stage1_scored;
                ++st.stage2_refined;
                float dist = 0.0f;
                if (use_fp32) {
                    const float* raw_vec = optional_raw_fp32 + static_cast<size_t>(eid) * orig_dim_;
                    dist = (metric_ == Metric::L2)
                        ? l2_sq_f32_simd(raw_vec, query, orig_dim_)
                        : exact_metric_dist_from_raw(query, ws.q_internal.data(), q_is_zero, raw_vec, orig_dim_, metric_);
                } else if (use_n8) {
                    dist = internal_l2_to_metric_dist(
                        codec_.refine_nested8(uid, qq, ws.q_i8.data()), metric_, q_norm_sq, mips_max_norm_);
                } else {
                    dist = internal_l2_to_metric_dist(
                        codec_.refine_stage2_nibbles(uid, qq, ws.q_i8.data()), metric_, q_norm_sq, mips_max_norm_);
                }
                const uint32_t out_id = static_cast<uint32_t>(eid);
                if (candidate_better(dist, out_id, ws.topk[k - 1])) {
                    uint32_t pos = k - 1;
                    while (pos > 0 && candidate_better(dist, out_id, ws.topk[pos - 1])) {
                        ws.topk[pos] = ws.topk[pos - 1];
                        --pos;
                    }
                    ws.topk[pos].dist = dist;
                    ws.topk[pos].id = out_id;
                }
            }
        }
        std::memcpy(out_topk, ws.topk, static_cast<size_t>(k) * sizeof(Candidate));
        const auto t1 = std::chrono::steady_clock::now();
        st.latency_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        return st;
    }

    // Dynamic search path handling base + delta nodes + tombstones + optional filter bitset.
    template <bool HasFilter>
    GraphQueryStats search_dynamic_one(const float* query, uint64_t query_id,
                                       const uint64_t* allowed_bitset, size_t bitset_words,
                                       const GraphSearchConfig& cfg, GraphQueryWorkspace& ws,
                                       Candidate* out_topk, const float* optional_raw_fp32) const noexcept {
        GraphQueryStats st;
        const auto t0 = std::chrono::steady_clock::now();
        const uint32_t k = std::clamp<uint32_t>(
            cfg.k, 1U, static_cast<uint32_t>(GraphQueryWorkspace::kMaxK));
        const uint32_t ef_max = std::clamp<uint32_t>(
            std::max<uint32_t>(k, cfg.ef_max), 1U, static_cast<uint32_t>(GraphQueryWorkspace::kMaxEf));

        float q_norm_sq = 0.0f;
        float q_is_zero = 0.0f;
        const float* q_int = query;
        if (metric_ != Metric::L2) {
            transform_vector_to_internal(query, orig_dim_, metric_, mips_max_norm_, true, ws.q_internal.data());
            q_int = ws.q_internal.data();
            if (metric_ == Metric::IP) q_norm_sq = compute_vec_norm_sq(query, orig_dim_);
            else q_is_zero = (compute_vec_norm(query, orig_dim_) < 1e-12f) ? 1.0f : 0.0f;
        }
        const QueryQuantized qq = codec_.prepare_query_i8(
            q_int, query_id, cfg.b_q, cfg.legacy_deterministic_mode,
            ws.q_rot.data(), ws.q_u.data(), ws.q_i8.data(), 0);

        // Compute base results via unified dynamic traversal (unified IDs -> ext_ids).
        const uint32_t total_u = static_cast<uint32_t>(num_vectors_ + delta_nodes_.size());
        auto uid_to_eid = [&](uint32_t uid) noexcept -> uint64_t {
            if (uid < static_cast<uint32_t>(num_vectors_)) return ext_ids_[uid];
            return delta_nodes_[static_cast<size_t>(uid) - num_vectors_].ext_id;
        };
        auto uid_admissible = [&](uint32_t uid) noexcept -> bool {
            if (is_unified_deleted(uid)) return false;
            if constexpr (HasFilter) {
                if (!is_ext_allowed(uid_to_eid(uid), allowed_bitset, bitset_words)) return false;
            }
            return true;
        };
        auto score_uid = [&](uint32_t uid) noexcept -> float {
            if (uid < static_cast<uint32_t>(num_vectors_)) {
                return codec_.refine_stage2_nibbles(uid, qq, ws.q_i8.data());
            }
            const auto& dn = delta_nodes_[static_cast<size_t>(uid) - num_vectors_];
            return l2_sq_f32_simd(dn.vec_internal.data(), q_int, internal_dim_);
        };

        std::vector<uint8_t> seen(total_u, 0);
        uint32_t beam_len = 0;
        auto push_beam = [&](float d, uint32_t uid) noexcept {
            if (beam_len >= ef_max) {
                if (!beam_better(d, uid, ws.beam[ef_max - 1U])) return;
                size_t lo = 0, hi = ef_max - 1U;
                while (lo < hi) {
                    const size_t mid = lo + ((hi - lo) >> 1);
                    if (beam_better(d, uid, ws.beam[mid])) hi = mid;
                    else lo = mid + 1;
                }
                if (lo < ef_max - 1U) {
                    std::memmove(&ws.beam[lo + 1], &ws.beam[lo], (ef_max - 1U - lo) * sizeof(BeamEntry));
                }
                ws.beam[lo].set(d, uid);
            } else {
                size_t lo = 0, hi = beam_len;
                while (lo < hi) {
                    const size_t mid = lo + ((hi - lo) >> 1);
                    if (beam_better(d, uid, ws.beam[mid])) hi = mid;
                    else lo = mid + 1;
                }
                if (lo < beam_len) {
                    std::memmove(&ws.beam[lo + 1], &ws.beam[lo], (beam_len - lo) * sizeof(BeamEntry));
                }
                ws.beam[lo].set(d, uid);
                ++beam_len;
            }
        };

        // Seed medoid + sampled live base & delta entry points.
        if (num_vectors_ > 0 && ep_ < total_u && uid_admissible(ep_)) {
            seen[ep_] = 1;
            push_beam(score_uid(ep_), ep_);
        }
        const size_t step = std::max<size_t>(1, total_u / 16U);
        for (size_t u = 0; u < total_u && beam_len < 16U; u += step) {
            const uint32_t uid = static_cast<uint32_t>(u);
            if (!seen[uid] && uid_admissible(uid)) {
                seen[uid] = 1;
                push_beam(score_uid(uid), uid);
            }
        }
        if (beam_len == 0) {
            for (uint32_t uid = 0; uid < total_u && beam_len < 4U; ++uid) {
                if (!seen[uid] && uid_admissible(uid)) {
                    seen[uid] = 1;
                    push_beam(score_uid(uid), uid);
                }
            }
        }

        uint32_t csr_tmp[64];
        std::vector<uint32_t> nbrs;
        while (st.hops < ef_max) {
            uint32_t pick = beam_len;
            for (uint32_t i = 0; i < beam_len; ++i) {
                if (!ws.beam[i].is_expanded()) {
                    pick = i;
                    break;
                }
            }
            if (pick >= beam_len) break;
            ws.beam[pick].mark_expanded();
            const uint32_t u = ws.beam[pick].id();
            ++st.hops;

            nbrs.clear();
            gather_unified_neighbors(u, csr_tmp, nbrs);
            for (uint32_t nb : nbrs) {
                if (nb >= total_u || seen[nb]) continue;
                seen[nb] = 1;
                if (uid_admissible(nb)) {
                    ++st.stage1_scored;
                    ++st.stage2_refined;
                    push_beam(score_uid(nb), nb);
                } else {
                    // 1-hop bridge through deleted/filtered vertex.
                    uint32_t t_tmp[64];
                    std::vector<uint32_t> tn;
                    gather_unified_neighbors(nb, t_tmp, tn);
                    for (uint32_t nb2 : tn) {
                        if (nb2 >= total_u || seen[nb2]) continue;
                        seen[nb2] = 1;
                        if (uid_admissible(nb2)) {
                            ++st.stage1_scored;
                            ++st.stage2_refined;
                            push_beam(score_uid(nb2), nb2);
                        }
                    }
                }
            }
        }

        // Also scan all live delta nodes directly when small delta count guarantees exact recall on new inserts.
        for (size_t di = 0; di < delta_nodes_.size(); ++di) {
            const uint32_t uid = static_cast<uint32_t>(num_vectors_ + di);
            if (!seen[uid] && uid_admissible(uid)) {
                seen[uid] = 1;
                push_beam(score_uid(uid), uid);
            }
        }

        for (uint32_t i = 0; i < k; ++i) {
            ws.topk[i].dist = std::numeric_limits<float>::infinity();
            ws.topk[i].id = kInvalidId;
        }
        const uint32_t rerank_n = std::min<uint32_t>(beam_len, std::max<uint32_t>(k, cfg.rerank_k > 0 ? cfg.rerank_k : k));
        for (uint32_t i = 0; i < rerank_n; ++i) {
            const uint32_t uid = ws.beam[i].id();
            const uint64_t eid = uid_to_eid(uid);
            float dist = 0.0f;
            if (uid >= static_cast<uint32_t>(num_vectors_)) {
                const auto& dn = delta_nodes_[static_cast<size_t>(uid) - num_vectors_];
                dist = (metric_ == Metric::L2)
                    ? l2_sq_f32_simd(dn.raw_orig.data(), query, orig_dim_)
                    : exact_metric_dist_from_raw(query, ws.q_internal.data(), q_is_zero, dn.raw_orig.data(), orig_dim_, metric_);
            } else if (optional_raw_fp32 != nullptr && cfg.rerank_k > 0 && cfg.rerank_mode != RerankMode::None && cfg.rerank_mode != RerankMode::Nested8) {
                const float* rv = optional_raw_fp32 + static_cast<size_t>(eid) * orig_dim_;
                dist = (metric_ == Metric::L2)
                    ? l2_sq_f32_simd(rv, query, orig_dim_)
                    : exact_metric_dist_from_raw(query, ws.q_internal.data(), q_is_zero, rv, orig_dim_, metric_);
            } else if (codec_.has_nested8() && cfg.rerank_k > 0 && cfg.rerank_mode != RerankMode::None) {
                dist = internal_l2_to_metric_dist(codec_.refine_nested8(uid, qq, ws.q_i8.data()), metric_, q_norm_sq, mips_max_norm_);
            } else {
                dist = internal_l2_to_metric_dist(ws.beam[i].dist, metric_, q_norm_sq, mips_max_norm_);
            }
            const uint32_t out_id = static_cast<uint32_t>(eid);
            if (candidate_better(dist, out_id, ws.topk[k - 1])) {
                uint32_t pos = k - 1;
                while (pos > 0 && candidate_better(dist, out_id, ws.topk[pos - 1])) {
                    ws.topk[pos] = ws.topk[pos - 1];
                    --pos;
                }
                ws.topk[pos].dist = dist;
                ws.topk[pos].id = out_id;
            }
        }
        std::memcpy(out_topk, ws.topk, static_cast<size_t>(k) * sizeof(Candidate));
        const auto t1 = std::chrono::steady_clock::now();
        st.latency_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        return st;
    }

    size_t search_for_link(const float* raw_orig, const float* vec_internal,
                           const GraphSearchConfig& sc, GraphQueryWorkspace& ws,
                           Candidate* out_unified) const noexcept {
        const uint32_t k = std::min<uint32_t>(sc.k, static_cast<uint32_t>(GraphQueryWorkspace::kMaxK));
        const uint32_t total_u = static_cast<uint32_t>(num_vectors_ + delta_nodes_.size());
        if (total_u == 0) return 0;

        const QueryQuantized qq = codec_.prepare_query_i8(
            vec_internal, 0xD1A70ULL, 4U, false,
            ws.q_rot.data(), ws.q_u.data(), ws.q_i8.data(), 0);
        auto score_uid = [&](uint32_t uid) noexcept -> float {
            if (uid < static_cast<uint32_t>(num_vectors_)) {
                return codec_.refine_stage2_nibbles(uid, qq, ws.q_i8.data());
            }
            const auto& dn = delta_nodes_[static_cast<size_t>(uid) - num_vectors_];
            return l2_sq_f32_simd(dn.vec_internal.data(), vec_internal, internal_dim_);
        };
        (void)raw_orig;

        std::vector<uint8_t> seen(total_u, 0);
        uint32_t beam_len = 0;
        const uint32_t ef_cap = std::min<uint32_t>(sc.ef_max, static_cast<uint32_t>(GraphQueryWorkspace::kMaxEf));
        auto push_b = [&](float d, uint32_t uid) noexcept {
            if (beam_len >= ef_cap) {
                if (!beam_better(d, uid, ws.beam[ef_cap - 1U])) return;
                size_t lo = 0, hi = ef_cap - 1U;
                while (lo < hi) {
                    const size_t mid = lo + ((hi - lo) >> 1);
                    if (beam_better(d, uid, ws.beam[mid])) hi = mid;
                    else lo = mid + 1;
                }
                if (lo < ef_cap - 1U) {
                    std::memmove(&ws.beam[lo + 1], &ws.beam[lo], (ef_cap - 1U - lo) * sizeof(BeamEntry));
                }
                ws.beam[lo].set(d, uid);
            } else {
                size_t lo = 0, hi = beam_len;
                while (lo < hi) {
                    const size_t mid = lo + ((hi - lo) >> 1);
                    if (beam_better(d, uid, ws.beam[mid])) hi = mid;
                    else lo = mid + 1;
                }
                if (lo < beam_len) {
                    std::memmove(&ws.beam[lo + 1], &ws.beam[lo], (beam_len - lo) * sizeof(BeamEntry));
                }
                ws.beam[lo].set(d, uid);
                ++beam_len;
            }
        };

        if (num_vectors_ > 0 && ep_ < total_u) {
            seen[ep_] = 1;
            push_b(score_uid(ep_), ep_);
        }
        uint32_t hops = 0;
        uint32_t csr_tmp[64];
        std::vector<uint32_t> nbrs;
        while (hops < ef_cap) {
            uint32_t pick = beam_len;
            for (uint32_t i = 0; i < beam_len; ++i) {
                if (!ws.beam[i].is_expanded()) { pick = i; break; }
            }
            if (pick >= beam_len) break;
            ws.beam[pick].mark_expanded();
            const uint32_t u = ws.beam[pick].id();
            ++hops;
            nbrs.clear();
            gather_unified_neighbors(u, csr_tmp, nbrs);
            for (uint32_t nb : nbrs) {
                if (nb >= total_u || seen[nb]) continue;
                seen[nb] = 1;
                if (!is_unified_deleted(nb)) push_b(score_uid(nb), nb);
            }
        }
        const uint32_t out_n = std::min<uint32_t>(beam_len, k);
        for (uint32_t i = 0; i < out_n; ++i) {
            out_unified[i].id = ws.beam[i].id();
            out_unified[i].dist = ws.beam[i].dist;
        }
        return static_cast<size_t>(out_n);
    }

    void ensure_mutable_overlay() {
        ext_to_int_.materialize_copy();
        deleted_bitset_.materialize_copy();
        if (extra_adj_.empty() && num_vectors_ > 0) {
            extra_adj_.resize(num_vectors_);
        }
    }

    void gather_unified_neighbors(uint32_t uid, uint32_t* csr_tmp,
                                  std::vector<uint32_t>& out) const {
        if (uid < static_cast<uint32_t>(num_vectors_)) {
            const int32_t hs = hub_slot_[uid];
            if (hs >= 0) {
                const HubMetaBlock& hm = hub_meta_[static_cast<size_t>(hs)];
                for (uint32_t l = 0; l < static_cast<uint32_t>(hm.valid_deg); ++l) {
                    out.push_back(hm.neighbor_ids[l]);
                }
            } else {
                const uint32_t deg = csr_.decode_neighbors(uid, csr_tmp);
                for (uint32_t j = 0; j < deg; ++j) out.push_back(csr_tmp[j]);
            }
            if (uid < extra_adj_.size()) {
                for (uint32_t nb : extra_adj_[uid]) out.push_back(nb);
            }
        } else {
            const size_t di = static_cast<size_t>(uid) - num_vectors_;
            if (di < delta_nodes_.size()) {
                for (uint32_t nb : delta_nodes_[di].adj) out.push_back(nb);
            }
        }
    }

    void add_overlay_edge(uint32_t u, uint32_t v, uint32_t max_r) {
        if (u == v) return;
        const size_t max_extra = std::max<size_t>(16U, max_r);
        if (u < static_cast<uint32_t>(num_vectors_)) {
            if (u >= extra_adj_.size()) return;
            auto& lst = extra_adj_[u];
            if (std::find(lst.begin(), lst.end(), v) == lst.end()) {
                if (lst.size() < max_extra) lst.push_back(v);
                else lst[static_cast<size_t>(v) % max_extra] = v;
            }
        } else {
            const size_t di = static_cast<size_t>(u) - num_vectors_;
            if (di >= delta_nodes_.size()) return;
            auto& lst = delta_nodes_[di].adj;
            if (std::find(lst.begin(), lst.end(), v) == lst.end()) {
                if (lst.size() < max_extra) lst.push_back(v);
                else lst[static_cast<size_t>(v) % max_extra] = v;
            }
        }
    }

    void build_hubs_and_csr(const std::vector<std::vector<uint32_t>>& adj) {
        std::vector<uint32_t> indeg(num_vectors_, 0);
        for (size_t u = 0; u < num_vectors_; ++u) {
            for (uint32_t nb : adj[u]) ++indeg[nb];
        }
        std::vector<uint32_t> order(num_vectors_);
        std::iota(order.begin(), order.end(), 0U);
        std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
            if (indeg[a] != indeg[b]) return indeg[a] > indeg[b];
            return a < b;
        });

        const float clamped_ratio = std::clamp(cfg_.hub_ratio, 0.0f, 1.0f);
        const size_t target_hubs = std::min(
            num_vectors_, static_cast<size_t>(std::llround(static_cast<double>(num_vectors_) * clamped_ratio)));

        hub_slot_.allocate(num_vectors_);
        for (size_t id = 0; id < num_vectors_; ++id) hub_slot_[id] = -1;

        std::vector<uint32_t> chosen_hubs;
        chosen_hubs.reserve(target_hubs);
        for (size_t i = 0; i < num_vectors_ && chosen_hubs.size() < target_hubs; ++i) {
            const uint32_t v = order[i];
            if (adj[v].size() <= 32U) chosen_hubs.push_back(v);
        }
        num_hubs_ = chosen_hubs.size();
        hub_meta_.allocate(num_hubs_);

        const size_t num_words = codec_.num_words();
        const size_t num_groups4 = codec_.num_groups4();
        const bool build_inline_fs = resolve_fastscan(cfg_.fastscan_mode, orig_dim_) &&
                                     num_vectors_ > 0 && num_groups4 > 0;
        // Skip duplicate hub Stage-1 probing tables when inline FastScan-32 covers every vertex.
        if (hub_uses_turboslice_ || build_inline_fs) {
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

                if (!hub_uses_turboslice_ && !build_inline_fs) {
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
            for (uint32_t lane = deg; lane < 32; ++lane) hm.neighbor_ids[lane] = kInvalidId;
        }

        std::vector<std::vector<uint32_t>> cold_adj(num_vectors_);
        for (size_t u = 0; u < num_vectors_; ++u) {
            if (hub_slot_[u] < 0) cold_adj[u] = adj[u];
        }
        csr_.build(cold_adj);

        // BitStrata v6.1: Zero-bloat inline FastScan-32 blocks (auto ON for D >= 256 or explicit On).
        fastscan_offsets_.reset();
        fastscan_blocks_.reset();
        fastscan_block_stride_ = 0;
        if (build_inline_fs) {
            fastscan_block_stride_ = fastscan32_block_bytes(num_groups4);
            fastscan_offsets_.allocate(num_vectors_ + 1U);
            size_t total_blocks = 0;
            for (size_t u = 0; u < num_vectors_; ++u) {
                fastscan_offsets_[u] = static_cast<uint32_t>(total_blocks);
                const size_t deg = std::min<size_t>(adj[u].size(), 64U);
                total_blocks += (deg + 31U) / 32U;
            }
            fastscan_offsets_[num_vectors_] = static_cast<uint32_t>(total_blocks);
            if (total_blocks > 0) {
                fastscan_blocks_.allocate(total_blocks * fastscan_block_stride_);
                std::memset(fastscan_blocks_.data(), 0, fastscan_blocks_.size_bytes());
                for (size_t u = 0; u < num_vectors_; ++u) {
                    const size_t deg = std::min<size_t>(adj[u].size(), 64U);
                    const uint32_t blk_base = fastscan_offsets_[u];
                    for (size_t i = 0; i < deg; ++i) {
                        const uint32_t bi = blk_base + static_cast<uint32_t>(i / 32U);
                        const uint32_t lane = static_cast<uint32_t>(i % 32U);
                        const uint32_t nb = adj[u][i];
                        uint8_t* blk_ptr = fastscan_blocks_.data() + static_cast<size_t>(bi) * fastscan_block_stride_;
                        auto* meta = reinterpret_cast<FastScan32Meta*>(blk_ptr);
                        meta->neighbor_ids[lane] = nb;
                        meta->f_add[lane] = codec_.f_add(nb);
                        meta->f_rescale[lane] = codec_.f_rescale(nb);
                        meta->f_error_base[lane] = codec_.f_error_base(nb);
                        meta->popcnt_b[lane] = codec_.popcnt_b(nb);
                        pack_fastscan32_lane_codes(blk_ptr + sizeof(FastScan32Meta),
                                                   num_groups4, lane, codec_.vec_words(nb));
                    }
                    const uint32_t n_blk = fastscan_offsets_[u + 1U] - blk_base;
                    for (uint32_t b = 0; b < n_blk; ++b) {
                        const size_t filled = (b + 1U == n_blk) ? (deg - static_cast<size_t>(b) * 32U) : 32U;
                        uint8_t* blk_ptr = fastscan_blocks_.data() + static_cast<size_t>(blk_base + b) * fastscan_block_stride_;
                        auto* meta = reinterpret_cast<FastScan32Meta*>(blk_ptr);
                        for (size_t lane = filled; lane < 32U; ++lane) {
                            meta->neighbor_ids[lane] = kInvalidId;
                        }
                    }
                }
            }
        }
    }

    void validate_hub_and_ids() const {
        if (hub_slot_.size() != num_vectors_) throw std::runtime_error("Corrupt hub_slot size mismatch");
        if (hub_meta_.size() != num_hubs_) throw std::runtime_error("Corrupt hub_meta size mismatch");
        if (ext_ids_.size() != num_vectors_) throw std::runtime_error("Corrupt ext_ids size mismatch");
        for (size_t u = 0; u < num_vectors_; ++u) {
            const int32_t slot = hub_slot_[u];
            if (slot < -1 || (slot >= 0 && static_cast<size_t>(slot) >= num_hubs_)) {
                throw std::runtime_error("Corrupt hub_slot entry out of bounds");
            }
            if (ext_ids_[u] >= next_ext_id_) {
                throw std::runtime_error("Corrupt ext_ids entry out of bounds");
            }
        }
        if (!hub_fastscan_.empty() &&
            hub_fastscan_.size() != num_hubs_ * codec_.num_groups4() * 16) {
            throw std::runtime_error("Corrupt hub_fastscan size mismatch");
        }
        if (!hub_words_.empty() &&
            hub_words_.size() != num_hubs_ * 32 * codec_.num_words()) {
            throw std::runtime_error("Corrupt hub_words size mismatch");
        }
        for (size_t h = 0; h < num_hubs_; ++h) {
            const HubMetaBlock& hm = hub_meta_[h];
            if (hm.valid_deg > 32U) throw std::runtime_error("Corrupt hub valid_deg > 32");
            for (uint32_t lane = 0; lane < static_cast<uint32_t>(hm.valid_deg); ++lane) {
                if (static_cast<size_t>(hm.neighbor_ids[lane]) >= num_vectors_) {
                    throw std::runtime_error("Corrupt hub neighbor ID out of bounds");
                }
            }
        }
        if (has_inline_fastscan()) {
            const size_t n_blocks = fastscan_blocks_.size() / fastscan_block_stride_;
            if (fastscan_offsets_[0] != 0U || fastscan_offsets_[num_vectors_] > n_blocks) {
                throw std::runtime_error("Corrupt fastscan_offsets range");
            }
            for (size_t u = 0; u < num_vectors_; ++u) {
                if (fastscan_offsets_[u] > fastscan_offsets_[u + 1U]) {
                    throw std::runtime_error("Corrupt non-monotonic fastscan_offsets");
                }
            }
            for (size_t bi = 0; bi < n_blocks; ++bi) {
                const auto* meta = reinterpret_cast<const FastScan32Meta*>(
                    fastscan_blocks_.data() + bi * fastscan_block_stride_);
                for (size_t lane = 0; lane < 32U; ++lane) {
                    const uint32_t nb = meta->neighbor_ids[lane];
                    if (nb == kInvalidId) break;
                    if (static_cast<size_t>(nb) >= num_vectors_) {
                        throw std::runtime_error("Corrupt fastscan neighbor ID out of bounds");
                    }
                }
            }
        }
        if (has_doc_offsets()) {
            if (doc_offsets_[0] != 0ULL) {
                throw std::runtime_error("Corrupt doc_offsets[0] != 0");
            }
            for (size_t i = 1; i < doc_offsets_.size(); ++i) {
                if (doc_offsets_[i] < doc_offsets_[i - 1U]) {
                    throw std::runtime_error("Corrupt non-monotonic doc_offsets");
                }
            }
            if (doc_offsets_[doc_offsets_.size() - 1U] > static_cast<uint64_t>(next_ext_id_)) {
                throw std::runtime_error("Corrupt doc_offsets exceeds next_ext_id");
            }
        }
    }

    void load_index_v500(const std::string& path, uint64_t file_size, bool use_mmap, bool is_v600) {
        if (file_size < sizeof(FileHeaderV500)) {
            throw std::runtime_error("Truncated BSTRv500/v600 header: " + path);
        }

        auto region = std::make_unique<MmapRegion>();
        std::vector<uint8_t> owned_bytes;
        const uint8_t* base_ptr = nullptr;
        size_t total_sz = 0;

        if (use_mmap) {
            region->open_read_only(path);
            base_ptr = region->data();
            total_sz = region->size();
        } else {
            region.reset();
            total_sz = static_cast<size_t>(file_size);
            owned_bytes.resize(total_sz);
            std::ifstream is(path, std::ios::binary);
            if (!is || !is.read(reinterpret_cast<char*>(owned_bytes.data()), static_cast<std::streamsize>(total_sz))) {
                throw std::runtime_error("Short read loading BSTRv500/v600 index: " + path);
            }
            base_ptr = owned_bytes.data();
        }

        FileHeaderV500 hdr{};
        std::memcpy(&hdr, base_ptr, sizeof(hdr));
        const bool magic_ok = is_v600
            ? (std::memcmp(hdr.magic, kMagicV600, sizeof(kMagicV600)) == 0 && hdr.version == kFormatVersionV600)
            : (std::memcmp(hdr.magic, kMagicV500, sizeof(kMagicV500)) == 0 && hdr.version == kFormatVersionV500);
        if (!magic_ok) {
            throw std::runtime_error("Corrupt BSTRv500/v600 magic or version");
        }
        if (hdr.metric > static_cast<uint32_t>(Metric::IP)) {
            throw std::runtime_error("Corrupt BSTRv500 metric");
        }
        if (hdr.orig_dim == 0 || hdr.orig_dim > (1U << 20)) {
            throw std::runtime_error("Corrupt BSTRv500 orig_dim");
        }
        const uint32_t expected_int_dim = (hdr.metric == static_cast<uint32_t>(Metric::IP))
                                              ? (hdr.orig_dim + 1U)
                                              : hdr.orig_dim;
        if (hdr.internal_dim != expected_int_dim) {
            throw std::runtime_error("Corrupt BSTRv500 internal_dim mismatch");
        }
        if (hdr.d_pad != static_cast<uint32_t>(compute_d_pad(hdr.internal_dim))) {
            throw std::runtime_error("Corrupt BSTRv500 d_pad mismatch");
        }
        if (hdr.num_vectors == 0 || hdr.num_vectors > static_cast<uint64_t>(0x7FFFFFFFU)) {
            throw std::runtime_error("Corrupt BSTRv500 num_vectors");
        }
        if (hdr.num_hubs > hdr.num_vectors) {
            throw std::runtime_error("Corrupt BSTRv500 num_hubs > num_vectors");
        }
        if (hdr.ep >= hdr.num_vectors) {
            throw std::runtime_error("Corrupt BSTRv500 medoid out of bounds");
        }
        if (hdr.hub_kernel > static_cast<uint32_t>(KernelKind::Auto)) {
            throw std::runtime_error("Corrupt BSTRv500 kernel kind");
        }
        if (hdr.effective_R == 0 || hdr.effective_R > 64U) {
            throw std::runtime_error("Corrupt BSTRv500 degree");
        }
        if (hdr.section_count > 64U) {
            throw std::runtime_error("Corrupt BSTRv500 section_count");
        }
        if (hdr.payload_fnv32 != 0U) {
            const uint32_t got_fnv = fnv1a_32_update(
                2166136261U, base_ptr + sizeof(FileHeaderV500), total_sz - sizeof(FileHeaderV500));
            if (got_fnv != hdr.payload_fnv32) {
                throw std::runtime_error("Corrupt BSTRv500 payload checksum mismatch");
            }
        }
        const uint64_t table_bytes = sizeof(FileHeaderV500) + static_cast<uint64_t>(hdr.section_count) * sizeof(SectionDescV500);
        if (table_bytes > total_sz) {
            throw std::runtime_error("Truncated BSTRv500 section table");
        }

        const SectionDescV500* descs = reinterpret_cast<const SectionDescV500*>(base_ptr + sizeof(FileHeaderV500));
        auto find_sec = [&](uint32_t id) -> const SectionDescV500* {
            for (uint32_t i = 0; i < hdr.section_count; ++i) {
                if (descs[i].id == id) return &descs[i];
            }
            return nullptr;
        };

        // Validate every section descriptor alignment, overflow, and file bounds up front.
        for (uint32_t i = 0; i < hdr.section_count; ++i) {
            const auto& d = descs[i];
            if ((d.offset & 63ULL) != 0ULL) {
                throw std::runtime_error("Corrupt BSTRv500 section not 64-byte aligned");
            }
            if (d.offset < table_bytes || d.offset > total_sz || d.bytes > total_sz - d.offset) {
                throw std::runtime_error("Corrupt BSTRv500 section out of bounds");
            }
            if (use_mmap && region != nullptr) {
                if (d.id == kSecRawFp32) {
                    region->advise_random(static_cast<size_t>(d.offset), static_cast<size_t>(d.bytes));
                } else {
                    region->advise_willneed(static_cast<size_t>(d.offset), static_cast<size_t>(d.bytes));
                }
            }
        }

        auto req_sec = [&](uint32_t id, size_t elem_sz) -> const SectionDescV500* {
            const auto* s = find_sec(id);
            if (s == nullptr) throw std::runtime_error("Missing required BSTRv500 section");
            if (s->count > static_cast<uint64_t>(-1) / elem_sz || s->count * elem_sz != s->bytes) {
                throw std::runtime_error("Corrupt BSTRv500 section element size mismatch");
            }
            return s;
        };
        auto opt_sec = [&](uint32_t id, size_t elem_sz) -> const SectionDescV500* {
            const auto* s = find_sec(id);
            if (s != nullptr && (s->count > static_cast<uint64_t>(-1) / elem_sz || s->count * elem_sz != s->bytes)) {
                throw std::runtime_error("Corrupt BSTRv500 optional section size mismatch");
            }
            return s;
        };

        const auto* s_cmeta = req_sec(kSecCodecMeta, sizeof(CodecMetaV500));
        if (s_cmeta->count != 1ULL) throw std::runtime_error("Corrupt BSTRv500 codec meta count");
        CodecMetaV500 cmeta{};
        std::memcpy(&cmeta, base_ptr + s_cmeta->offset, sizeof(cmeta));

        const auto* s_ext_ids = req_sec(kSecExtIds, sizeof(uint64_t));
        const auto* s_ext_map = req_sec(kSecExtToInt, sizeof(uint32_t));
        const auto* s_centroid = req_sec(kSecCentroid, sizeof(float));
        const auto* s_p0w = req_sec(kSecPlane0Words, sizeof(uint64_t));
        const auto* s_p0fs = opt_sec(kSecPlane0FastScan, sizeof(uint8_t));
        const auto* s_p1ex3 = opt_sec(kSecPlane1Ex3, sizeof(uint8_t));
        const auto* s_p1nib = req_sec(kSecPlane1U4Nibbles, sizeof(uint8_t));
        const auto* s_p1res = opt_sec(kSecPlane1U4Residual, sizeof(uint8_t));
        const auto* s_fadd = req_sec(kSecFAdd, sizeof(float));
        const auto* s_fres = req_sec(kSecFRescale, sizeof(float));
        const auto* s_ferr = req_sec(kSecFErrorBase, sizeof(float));
        const auto* s_frex = req_sec(kSecFRescaleEx, sizeof(float));
        const auto* s_fn8 = opt_sec(kSecFRescaleN8, sizeof(float));
        const auto* s_pop = req_sec(kSecPopcntB, sizeof(uint16_t));
        const auto* s_csroff = req_sec(kSecCsrOffsets, sizeof(uint64_t));
        const auto* s_csrdeg = req_sec(kSecCsrDegrees, sizeof(uint8_t));
        const auto* s_csrarn = opt_sec(kSecCsrArena, sizeof(uint8_t));
        const auto* s_hslot = req_sec(kSecHubSlot, sizeof(int32_t));
        const auto* s_hmeta = opt_sec(kSecHubMeta, sizeof(HubMetaBlock));
        const auto* s_hfs = opt_sec(kSecHubFastScan, sizeof(uint8_t));
        const auto* s_hw = opt_sec(kSecHubWords, sizeof(uint64_t));
        const auto* s_tomb = opt_sec(kSecTombstones, sizeof(uint64_t));
        const auto* s_raw = opt_sec(kSecRawFp32, sizeof(float));
        const auto* s_fsoff = opt_sec(kSecFastScanOffsets, sizeof(uint32_t));
        const auto* s_fsblk = opt_sec(kSecFastScanBlocks, sizeof(uint8_t));
        const auto* s_docoff = opt_sec(kSecDocOffsets, sizeof(uint64_t));

        const size_t n = static_cast<size_t>(hdr.num_vectors);
        const size_t d_int = static_cast<size_t>(hdr.internal_dim);
        const size_t d_pad = static_cast<size_t>(hdr.d_pad);
        const size_t n_blk = (n + RaBitQIndex::kBlockSize - 1) / RaBitQIndex::kBlockSize;
        const size_t n_pad = n_blk * RaBitQIndex::kBlockSize;
        const size_t bpv_nib = d_pad / 2;
        const size_t n_words = d_pad / 64;
        const bool has_n8 = (hdr.flags & kV5FlagNested8) != 0U;

        if (s_ext_ids->count != n || s_ext_map->count < hdr.next_ext_id ||
            s_centroid->count != d_int || s_p0w->count != n_pad * n_words ||
            s_p1nib->count != n_pad * bpv_nib || s_fadd->count != n_pad ||
            s_fres->count != n_pad || s_ferr->count != n_pad ||
            s_frex->count != n_pad || s_pop->count != n_pad) {
            throw std::runtime_error("Corrupt BSTRv500 payload dimensions mismatch");
        }
        if (has_n8 && (s_p1res == nullptr || s_p1res->count != n_pad * bpv_nib ||
                       s_fn8 == nullptr || s_fn8->count != n_pad)) {
            throw std::runtime_error("Corrupt BSTRv500 nested8 section mismatch");
        }
        if (hdr.num_hubs > 0 && (s_hmeta == nullptr || s_hmeta->count != hdr.num_hubs)) {
            throw std::runtime_error("Corrupt BSTRv500 hub_meta section mismatch");
        }
        if (s_hslot->count != n) {
            throw std::runtime_error("Corrupt BSTRv500 hub_slot count mismatch");
        }

        HubGraphIndex tmp;
        tmp.loaded_format_version_ = is_v600 ? kFormatVersionV600 : kFormatVersionV500;
        tmp.metric_ = static_cast<Metric>(hdr.metric);
        tmp.orig_dim_ = static_cast<size_t>(hdr.orig_dim);
        tmp.dim_ = tmp.orig_dim_;
        tmp.internal_dim_ = d_int;
        tmp.ep_ = hdr.ep;
        tmp.hub_kernel_ = static_cast<KernelKind>(hdr.hub_kernel);
        tmp.effective_R_ = hdr.effective_R;
        tmp.d_prefix_ = static_cast<size_t>(hdr.d_prefix);
        tmp.hub_uses_turboslice_ = (hdr.flags & kV5FlagTurboSlice) != 0U;
        tmp.reordered_ = (hdr.flags & kV5FlagReordered) != 0U;
        tmp.num_vectors_ = n;
        tmp.num_hubs_ = static_cast<size_t>(hdr.num_hubs);
        tmp.live_count_ = static_cast<size_t>(hdr.live_count);
        tmp.next_ext_id_ = hdr.next_ext_id;
        tmp.build_seconds_ = hdr.build_seconds;
        tmp.mips_max_norm_ = hdr.mips_max_norm;
        tmp.cfg_.R = hdr.effective_R;
        tmp.cfg_.L_build = hdr.L_build;
        tmp.cfg_.alpha_pass1 = hdr.alpha_pass1;
        tmp.cfg_.alpha_pass2 = hdr.alpha_pass2;
        tmp.cfg_.hub_ratio = hdr.hub_ratio;
        tmp.cfg_.seed = hdr.seed;
        tmp.cfg_.polish_l = hdr.polish_l;
        tmp.cfg_.builder = static_cast<BuilderKind>(hdr.builder);
        tmp.cfg_.build_nested8 = has_n8;
        tmp.cfg_.metric = tmp.metric_;
        tmp.cfg_.enable_reordering = tmp.reordered_;
        tmp.cfg_.eps_data = cmeta.eps_data;
        tmp.cfg_.eps_query = cmeta.eps_query;
        tmp.cfg_.quant_seed = cmeta.quant_seed;
        tmp.cfg_.use_optimal_clipping = (cmeta.use_optimal_clipping != 0U);

        RaBitQParams qp;
        qp.eps_data = cmeta.eps_data;
        qp.eps_query = cmeta.eps_query;
        qp.quant_seed = cmeta.quant_seed;
        qp.rot_seed = cmeta.rot_seed;
        qp.use_optimal_clipping = (cmeta.use_optimal_clipping != 0U);
        qp.build_fastscan_layout = (s_p0fs != nullptr);
        qp.build_ex3_layout = (s_p1ex3 != nullptr);

        if (use_mmap) {
            RaBitQIndex::V5Views v;
            v.dim = d_int;
            v.num_vectors = n;
            v.sum_ip4 = cmeta.sum_ip4;
            v.nonzero_count = static_cast<size_t>(cmeta.nonzero_count);
            v.has_nested8 = has_n8;
            v.params = qp;
            v.centroid = reinterpret_cast<const float*>(base_ptr + s_centroid->offset);
            v.plane0_words = reinterpret_cast<const uint64_t*>(base_ptr + s_p0w->offset);
            v.plane0_fastscan = s_p0fs ? (base_ptr + s_p0fs->offset) : nullptr;
            v.plane0_fastscan_count = s_p0fs ? static_cast<size_t>(s_p0fs->count) : 0;
            v.plane1_ex3 = s_p1ex3 ? (base_ptr + s_p1ex3->offset) : nullptr;
            v.plane1_ex3_count = s_p1ex3 ? static_cast<size_t>(s_p1ex3->count) : 0;
            v.plane1_u4_nibbles = base_ptr + s_p1nib->offset;
            v.plane1_u4_residual = has_n8 ? (base_ptr + s_p1res->offset) : nullptr;
            v.f_add = reinterpret_cast<const float*>(base_ptr + s_fadd->offset);
            v.f_rescale = reinterpret_cast<const float*>(base_ptr + s_fres->offset);
            v.f_error_base = reinterpret_cast<const float*>(base_ptr + s_ferr->offset);
            v.f_rescale_ex = reinterpret_cast<const float*>(base_ptr + s_frex->offset);
            v.f_rescale_n8 = has_n8 ? reinterpret_cast<const float*>(base_ptr + s_fn8->offset) : nullptr;
            v.popcnt_b = reinterpret_cast<const uint16_t*>(base_ptr + s_pop->offset);
            tmp.codec_.attach_v5_views(v);

            tmp.ext_ids_.attach_view(reinterpret_cast<const uint64_t*>(base_ptr + s_ext_ids->offset), n);
            tmp.ext_to_int_.attach_view(reinterpret_cast<const uint32_t*>(base_ptr + s_ext_map->offset),
                                        static_cast<size_t>(s_ext_map->count));
            tmp.csr_.attach_views(n,
                                  reinterpret_cast<const uint64_t*>(base_ptr + s_csroff->offset),
                                  static_cast<size_t>(s_csroff->count),
                                  base_ptr + s_csrdeg->offset,
                                  static_cast<size_t>(s_csrdeg->count),
                                  s_csrarn ? (base_ptr + s_csrarn->offset) : nullptr,
                                  s_csrarn ? static_cast<size_t>(s_csrarn->count) : 0,
                                  static_cast<size_t>(hdr.csr_raw_adj_bytes));
            tmp.hub_slot_.attach_view(reinterpret_cast<const int32_t*>(base_ptr + s_hslot->offset), n);
            if (tmp.num_hubs_ > 0 && s_hmeta != nullptr) {
                tmp.hub_meta_.attach_view(reinterpret_cast<const HubMetaBlock*>(base_ptr + s_hmeta->offset),
                                          tmp.num_hubs_);
            }
            if (s_hfs != nullptr) {
                tmp.hub_fastscan_.attach_view(base_ptr + s_hfs->offset, static_cast<size_t>(s_hfs->count));
            }
            if (s_hw != nullptr) {
                tmp.hub_words_.attach_view(reinterpret_cast<const uint64_t*>(base_ptr + s_hw->offset),
                                           static_cast<size_t>(s_hw->count));
            }
            if (s_tomb != nullptr && s_tomb->count > 0) {
                tmp.deleted_bitset_.attach_view(reinterpret_cast<const uint64_t*>(base_ptr + s_tomb->offset),
                                                static_cast<size_t>(s_tomb->count));
                tmp.has_deletes_ = true;
            }
            if (s_raw != nullptr && s_raw->count == hdr.next_ext_id * tmp.orig_dim_) {
                tmp.mmapped_raw_fp32_ = reinterpret_cast<const float*>(base_ptr + s_raw->offset);
            }
            if (is_v600 && s_fsoff != nullptr && s_fsblk != nullptr &&
                s_fsoff->count == n + 1U && d_pad >= 4U) {
                const size_t stride = fastscan32_block_bytes(d_pad / 4U);
                if (stride > 0 && (s_fsblk->bytes % stride) == 0) {
                    tmp.fastscan_block_stride_ = stride;
                    tmp.fastscan_offsets_.attach_view(
                        reinterpret_cast<const uint32_t*>(base_ptr + s_fsoff->offset),
                        static_cast<size_t>(s_fsoff->count));
                    tmp.fastscan_blocks_.attach_view(
                        base_ptr + s_fsblk->offset,
                        static_cast<size_t>(s_fsblk->count));
                }
            }
            if (is_v600 && s_docoff != nullptr && s_docoff->count >= 2U) {
                tmp.doc_offsets_.attach_view(
                    reinterpret_cast<const uint64_t*>(base_ptr + s_docoff->offset),
                    static_cast<size_t>(s_docoff->count));
            }
            tmp.mmap_region_ = std::move(region);
        } else {
            // Owned heap copy mode (safe even if file is deleted immediately after load).
            RaBitQIndex::V5Views v;
            v.dim = d_int; v.num_vectors = n; v.sum_ip4 = cmeta.sum_ip4;
            v.nonzero_count = static_cast<size_t>(cmeta.nonzero_count);
            v.has_nested8 = has_n8; v.params = qp;
            v.centroid = reinterpret_cast<const float*>(base_ptr + s_centroid->offset);
            v.plane0_words = reinterpret_cast<const uint64_t*>(base_ptr + s_p0w->offset);
            v.plane0_fastscan = s_p0fs ? (base_ptr + s_p0fs->offset) : nullptr;
            v.plane0_fastscan_count = s_p0fs ? static_cast<size_t>(s_p0fs->count) : 0;
            v.plane1_ex3 = s_p1ex3 ? (base_ptr + s_p1ex3->offset) : nullptr;
            v.plane1_ex3_count = s_p1ex3 ? static_cast<size_t>(s_p1ex3->count) : 0;
            v.plane1_u4_nibbles = base_ptr + s_p1nib->offset;
            v.plane1_u4_residual = has_n8 ? (base_ptr + s_p1res->offset) : nullptr;
            v.f_add = reinterpret_cast<const float*>(base_ptr + s_fadd->offset);
            v.f_rescale = reinterpret_cast<const float*>(base_ptr + s_fres->offset);
            v.f_error_base = reinterpret_cast<const float*>(base_ptr + s_ferr->offset);
            v.f_rescale_ex = reinterpret_cast<const float*>(base_ptr + s_frex->offset);
            v.f_rescale_n8 = has_n8 ? reinterpret_cast<const float*>(base_ptr + s_fn8->offset) : nullptr;
            v.popcnt_b = reinterpret_cast<const uint16_t*>(base_ptr + s_pop->offset);
            tmp.codec_.attach_v5_views(v);

            // Materialize owned copies cleanly via AlignedBuffer::materialize_copy().
            const_cast<AlignedBuffer<float>&>(tmp.codec_.centroid_buf()).materialize_copy();
            const_cast<AlignedBuffer<uint64_t>&>(tmp.codec_.plane0_words_buf()).materialize_copy();
            const_cast<AlignedBuffer<uint8_t>&>(tmp.codec_.plane0_fastscan_buf()).materialize_copy();
            const_cast<AlignedBuffer<uint8_t>&>(tmp.codec_.plane1_ex3_buf()).materialize_copy();
            const_cast<AlignedBuffer<uint8_t>&>(tmp.codec_.plane1_u4_nibbles_buf()).materialize_copy();
            const_cast<AlignedBuffer<uint8_t>&>(tmp.codec_.plane1_u4_residual_buf()).materialize_copy();
            const_cast<AlignedBuffer<float>&>(tmp.codec_.f_add_buf()).materialize_copy();
            const_cast<AlignedBuffer<float>&>(tmp.codec_.f_rescale_buf()).materialize_copy();
            const_cast<AlignedBuffer<float>&>(tmp.codec_.f_error_base_buf()).materialize_copy();
            const_cast<AlignedBuffer<float>&>(tmp.codec_.f_rescale_ex_buf()).materialize_copy();
            const_cast<AlignedBuffer<float>&>(tmp.codec_.f_rescale_n8_buf()).materialize_copy();
            const_cast<AlignedBuffer<uint16_t>&>(tmp.codec_.popcnt_b_buf()).materialize_copy();

            tmp.ext_ids_.allocate(n);
            std::memcpy(tmp.ext_ids_.data(), base_ptr + s_ext_ids->offset, s_ext_ids->bytes);
            tmp.ext_to_int_.allocate(static_cast<size_t>(s_ext_map->count));
            std::memcpy(tmp.ext_to_int_.data(), base_ptr + s_ext_map->offset, s_ext_map->bytes);

            tmp.csr_.attach_views(n,
                                  reinterpret_cast<const uint64_t*>(base_ptr + s_csroff->offset),
                                  static_cast<size_t>(s_csroff->count),
                                  base_ptr + s_csrdeg->offset,
                                  static_cast<size_t>(s_csrdeg->count),
                                  s_csrarn ? (base_ptr + s_csrarn->offset) : nullptr,
                                  s_csrarn ? static_cast<size_t>(s_csrarn->count) : 0,
                                  static_cast<size_t>(hdr.csr_raw_adj_bytes));
            const_cast<AlignedBuffer<uint64_t>&>(tmp.csr_.offsets_buf()).materialize_copy();
            const_cast<AlignedBuffer<uint8_t>&>(tmp.csr_.degrees_buf()).materialize_copy();
            const_cast<AlignedBuffer<uint8_t>&>(tmp.csr_.arena_buf()).materialize_copy();

            tmp.hub_slot_.allocate(n);
            std::memcpy(tmp.hub_slot_.data(), base_ptr + s_hslot->offset, s_hslot->bytes);
            if (tmp.num_hubs_ > 0 && s_hmeta != nullptr) {
                tmp.hub_meta_.allocate(tmp.num_hubs_);
                std::memcpy(tmp.hub_meta_.data(), base_ptr + s_hmeta->offset, s_hmeta->bytes);
            }
            if (s_hfs != nullptr) {
                tmp.hub_fastscan_.allocate(static_cast<size_t>(s_hfs->count));
                std::memcpy(tmp.hub_fastscan_.data(), base_ptr + s_hfs->offset, s_hfs->bytes);
            }
            if (s_hw != nullptr) {
                tmp.hub_words_.allocate(static_cast<size_t>(s_hw->count));
                std::memcpy(tmp.hub_words_.data(), base_ptr + s_hw->offset, s_hw->bytes);
            }
            if (s_tomb != nullptr && s_tomb->count > 0) {
                tmp.deleted_bitset_.allocate(static_cast<size_t>(s_tomb->count));
                std::memcpy(tmp.deleted_bitset_.data(), base_ptr + s_tomb->offset, s_tomb->bytes);
                tmp.has_deletes_ = true;
            }
            if (is_v600 && s_fsoff != nullptr && s_fsblk != nullptr &&
                s_fsoff->count == n + 1U && d_pad >= 4U) {
                const size_t stride = fastscan32_block_bytes(d_pad / 4U);
                if (stride > 0 && (s_fsblk->bytes % stride) == 0) {
                    tmp.fastscan_block_stride_ = stride;
                    tmp.fastscan_offsets_.allocate(static_cast<size_t>(s_fsoff->count));
                    std::memcpy(tmp.fastscan_offsets_.data(), base_ptr + s_fsoff->offset, s_fsoff->bytes);
                    tmp.fastscan_blocks_.allocate(static_cast<size_t>(s_fsblk->count));
                    std::memcpy(tmp.fastscan_blocks_.data(), base_ptr + s_fsblk->offset, s_fsblk->bytes);
                }
            }
            if (is_v600 && s_docoff != nullptr && s_docoff->count >= 2U) {
                tmp.doc_offsets_.allocate(static_cast<size_t>(s_docoff->count));
                std::memcpy(tmp.doc_offsets_.data(), base_ptr + s_docoff->offset, s_docoff->bytes);
            }
        }

        tmp.validate_hub_and_ids();
        *this = std::move(tmp);
    }

    // ========================================================================
    // PiPNN-Style Deterministic Partition-Local Fast Graph Builder
    // ========================================================================
    std::vector<std::vector<uint32_t>> build_pipnn_graph(
        uint32_t n_threads, size_t d_pad, std::vector<uint32_t>* out_cluster_order = nullptr) {
        constexpr size_t kCMin = 64;
        constexpr size_t kCMax = 384;
        constexpr size_t kLeafK = 48;
        constexpr size_t kMaxDepth = 6;
        const uint32_t R = effective_R_;
        const float alpha = cfg_.alpha_pass2;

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
                    if (!job.pts.empty()) leaves.push_back(std::move(job.pts));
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

                std::vector<uint32_t> assign(n_pts * fanout, 0);
                auto assign_worker = [&](uint32_t tid) {
                    std::pair<float, uint32_t> best[4];
                    for (size_t i = tid; i < n_pts; i += n_threads) {
                        const uint32_t vid = job.pts[i];
                        for (size_t f = 0; f < fanout; ++f) {
                            best[f] = {std::numeric_limits<float>::infinity(), kInvalidId};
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
                        for (size_t f = 0; f < fanout; ++f) assign[i * fanout + f] = best[f].second;
                    }
                };
                run_parallel(n_threads, (n_pts >= 128), assign_worker);

                std::vector<std::vector<uint32_t>> buckets(L);
                for (size_t i = 0; i < n_pts; ++i) {
                    const uint32_t vid = job.pts[i];
                    for (size_t f = 0; f < fanout; ++f) buckets[assign[i * fanout + f]].push_back(vid);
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

        // Capture deterministic PiPNN leaf cluster ordering for cache-aware vertex reordering (Pillar 2).
        if (out_cluster_order != nullptr) {
            out_cluster_order->clear();
            out_cluster_order->reserve(num_vectors_);
            std::vector<uint8_t> placed(num_vectors_, 0);
            for (const auto& lf : leaves) {
                for (uint32_t vid : lf) {
                    if (!placed[vid]) {
                        placed[vid] = 1;
                        out_cluster_order->push_back(vid);
                    }
                }
            }
            for (uint32_t vid = 0; vid < static_cast<uint32_t>(num_vectors_); ++vid) {
                if (!placed[vid]) out_cluster_order->push_back(vid);
            }
        }

        // Phase 2: Bounded-Memory Streaming Leaf All-Pairs + Deterministic Reservoir Merge.
        struct LeafEdge {
            uint32_t src = 0;
            uint32_t dst = 0;
            float dist = 0.0f;
        };
        static_assert(sizeof(Candidate) == 8, "Candidate must be 8 bytes");

        const size_t num_leaves = leaves.size();
        const size_t cand_cap = std::max<size_t>(96U, static_cast<size_t>(R) * 2U);
        constexpr size_t kLeafBatchSize = 256U;

        AlignedBuffer<Candidate> cand_pool(num_vectors_ * cand_cap);
        std::vector<uint32_t> cand_len(num_vectors_, 0U);
        std::vector<std::vector<LeafEdge>> batch_edges(std::min<size_t>(kLeafBatchSize, num_leaves));

        for (size_t b_start = 0; b_start < num_leaves; b_start += kLeafBatchSize) {
            const size_t b_end = std::min(num_leaves, b_start + kLeafBatchSize);
            const size_t b_len = b_end - b_start;
            for (size_t bi = 0; bi < b_len; ++bi) batch_edges[bi].clear();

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
                        for (const auto& pr : topk_l[i]) out.push_back(LeafEdge{src, pr.second, pr.first});
                    }
                }
            };
            run_parallel(n_threads, (b_len >= 2), leaf_worker);

            for (size_t bi = 0; bi < b_len; ++bi) {
                for (const auto& e : batch_edges[bi]) {
                    if (e.dst == e.src) continue;
                    Candidate* slot = cand_pool.data() + static_cast<size_t>(e.src) * cand_cap;
                    uint32_t len = cand_len[e.src];
                    if (len == static_cast<uint32_t>(cand_cap) &&
                        !candidate_better(e.dist, e.dst, slot[len - 1U])) {
                        continue;
                    }
                    size_t dup_idx = static_cast<size_t>(len);
                    for (size_t p = 0; p < len; ++p) {
                        if (slot[p].id == e.dst) { dup_idx = p; break; }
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
                    size_t lo = 0, hi = static_cast<size_t>(len);
                    while (lo < hi) {
                        const size_t mid = lo + ((hi - lo) >> 1);
                        if (candidate_better(e.dist, e.dst, slot[mid])) hi = mid;
                        else lo = mid + 1;
                    }
                    if (len < static_cast<uint32_t>(cand_cap)) {
                        if (lo < static_cast<size_t>(len)) {
                            std::memmove(&slot[lo + 1], &slot[lo], (static_cast<size_t>(len) - lo) * sizeof(Candidate));
                        }
                        slot[lo].dist = e.dist;
                        slot[lo].id = e.dst;
                        cand_len[e.src] = len + 1U;
                    } else {
                        const size_t last = cand_cap - 1U;
                        if (lo < last) std::memmove(&slot[lo + 1], &slot[lo], (last - lo) * sizeof(Candidate));
                        slot[lo].dist = e.dist;
                        slot[lo].id = e.dst;
                    }
                }
                batch_edges[bi].clear();
            }
        }
        std::vector<std::vector<LeafEdge>>().swap(batch_edges);
        std::vector<std::vector<uint32_t>>().swap(leaves);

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
                for (uint32_t p = 0; p < len; ++p) uniq.emplace_back(slot[p].dist, slot[p].id);
                adj[u] = robust_prune_nibbles(
                    uniq, alpha, R, d_pad,
                    prune_g.data(), prune_sum_g.data(), prune_f_add.data(), prune_scale.data());
            }
        };
        run_parallel(n_threads, (num_vectors_ >= 64), prune_worker);
        cand_pool.reset();
        std::vector<uint32_t>().swap(cand_len);

        std::vector<std::vector<uint32_t>> rev_in(num_vectors_);
        for (size_t u = 0; u < num_vectors_; ++u) {
            for (uint32_t nb : adj[u]) rev_in[nb].push_back(static_cast<uint32_t>(u));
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
                if (std::find(adj[u].begin(), adj[u].end(), cand) == adj[u].end()) {
                    adj[u].push_back(cand);
                }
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
                    if (tag == 0) { std::fill(vis_tag.begin(), vis_tag.end(), 0); tag = 1; }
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
                                gbeam[pos] = gbeam[pos - 1]; --pos;
                            }
                            gbeam[pos] = be;
                        } else if (beam_better(d, v, gbeam.back())) {
                            size_t pos = gbeam.size() - 1;
                            while (pos > 0 && beam_better(d, v, gbeam[pos - 1])) {
                                gbeam[pos] = gbeam[pos - 1]; --pos;
                            }
                            gbeam[pos] = be;
                        }
                    };
                    add_cand(ep_);
                    for (uint32_t ex : adj[u]) add_cand(ex);
                    while (true) {
                        size_t pick = gbeam.size();
                        for (size_t i = 0; i < gbeam.size(); ++i) {
                            if (!gbeam[i].is_expanded()) { pick = i; break; }
                        }
                        if (pick == gbeam.size()) break;
                        gbeam[pick].mark_expanded();
                        const uint32_t cur = gbeam[pick].id();
                        for (uint32_t nb : adj[cur]) add_cand(nb);
                    }
                    new_lists[off] = robust_prune_nibbles(
                        cands, alpha, R, d_pad,
                        prune_g.data(), prune_sum_g.data(), prune_f_add.data(), prune_scale.data());
                    for (uint32_t nb : new_lists[off]) thread_rev[tid].emplace_back(nb, u);
                }
            };
            run_parallel(n_threads, (b_len >= 16), worker);
            for (size_t off = 0; off < b_len; ++off) adj[b_start + off] = std::move(new_lists[off]);

            std::vector<std::pair<uint32_t, uint32_t>> all_rev;
            for (const auto& tr : thread_rev) all_rev.insert(all_rev.end(), tr.begin(), tr.end());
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
                        prune_g.data(), prune_sum_g.data(), prune_f_add.data(), prune_scale.data());
                }
                idx = end;
            }
        }
    }

    void ensure_connected(std::vector<std::vector<uint32_t>>& adj, uint32_t R, size_t d_pad) const {
        (void)d_pad;
        if (num_vectors_ == 0) return;
        std::vector<uint8_t> seen(num_vectors_, 0);
        std::vector<uint32_t> q;
        q.reserve(num_vectors_);
        seen[ep_] = 1;
        q.push_back(ep_);
        size_t head = 0;
        while (head < q.size()) {
            const uint32_t u = q[head++];
            for (uint32_t nb : adj[u]) {
                if (!seen[nb]) { seen[nb] = 1; q.push_back(nb); }
            }
        }
        if (q.size() == num_vectors_) return;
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
                    if (!seen[nb]) { seen[nb] = 1; q.push_back(nb); }
                }
            }
        }
    }

    template <typename Fn>
    static void run_parallel(uint32_t n_threads, bool enable, Fn&& fn) {
        if (n_threads <= 1 || !enable) { fn(0U); return; }
        std::vector<std::thread> pool;
        pool.reserve(n_threads);
        for (uint32_t tid = 0; tid < n_threads; ++tid) pool.emplace_back(fn, tid);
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
            if (std::find(result.begin(), result.end(), p) != result.end()) continue;
            bool occluded = false;
            for (size_t r = 0; r < result.size(); ++r) {
                const float d_ex_p = codec_.dist_u4_nibbles_from_centered_i8(
                    p, prune_g + r * d_pad, prune_sum_g[r], prune_f_add[r], prune_scale[r]);
                if (alpha * d_ex_p <= d_u_p) { occluded = true; break; }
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
    Metric metric_ = Metric::L2;
    size_t num_vectors_ = 0;
    size_t orig_dim_ = 0;
    size_t internal_dim_ = 0;
    size_t dim_ = 0;
    uint32_t ep_ = 0;
    uint32_t effective_R_ = 32U;
    size_t d_prefix_ = 0;
    size_t num_hubs_ = 0;
    size_t live_count_ = 0;
    uint64_t next_ext_id_ = 0;
    float mips_max_norm_ = 0.0f;
    uint32_t loaded_format_version_ = kFormatVersionV600;
    bool hub_uses_turboslice_ = false;
    bool reordered_ = false;
    bool has_deletes_ = false;
    bool has_dynamic_ = false;
    KernelKind hub_kernel_ = KernelKind::Split256;
    double build_seconds_ = 0.0;
    const float* mmapped_raw_fp32_ = nullptr;

    std::unique_ptr<MmapRegion> mmap_region_;
    RaBitQIndex codec_{};
    CompressedCSR csr_{};
    AlignedBuffer<uint64_t> ext_ids_;
    AlignedBuffer<uint32_t> ext_to_int_;
    AlignedBuffer<int32_t> hub_slot_;
    AlignedBuffer<HubMetaBlock> hub_meta_;
    AlignedBuffer<uint8_t> hub_fastscan_;
    AlignedBuffer<uint64_t> hub_words_;
    AlignedBuffer<uint64_t> deleted_bitset_;
    std::vector<DeltaNode> delta_nodes_;
    std::vector<std::vector<uint32_t>> extra_adj_;
    AlignedBuffer<uint32_t> fastscan_offsets_;
    AlignedBuffer<uint8_t> fastscan_blocks_;
    size_t fastscan_block_stride_ = 0;
    AlignedBuffer<uint64_t> doc_offsets_;
};

}  // namespace bitstrata
