#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <thread>
#include <vector>

#include "aligned_alloc.hpp"
#include "dataset_io.hpp"
#include "rabitq_codec.hpp"
#include "simd_kernels.hpp"

namespace bitstrata {

inline volatile uint64_t g_bitstrata_dce_sink = 0;

struct Candidate {
    float dist = std::numeric_limits<float>::infinity();
    uint32_t id = std::numeric_limits<uint32_t>::max();
};

inline bool candidate_better(float d, uint32_t id, const Candidate& other) noexcept {
    return (d < other.dist) || (d == other.dist && id < other.id);
}

struct MemoryUsageMiB {
    double vm_rss_mib = 0.0;
    double vm_hwm_mib = 0.0;
};

inline MemoryUsageMiB read_linux_memory_mib() noexcept {
    MemoryUsageMiB m;
    std::ifstream ifs("/proc/self/status");
    if (!ifs) {
        return m;
    }
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.rfind("VmRSS:", 0) == 0) {
            const char* p = line.c_str() + 6;
            m.vm_rss_mib = static_cast<double>(std::strtoull(p, nullptr, 10)) / 1024.0;
        } else if (line.rfind("VmHWM:", 0) == 0) {
            const char* p = line.c_str() + 6;
            m.vm_hwm_mib = static_cast<double>(std::strtoull(p, nullptr, 10)) / 1024.0;
        }
    }
    return m;
}

struct SearchConfig {
    uint32_t k = 10;
    uint32_t b_q = 4;
    KernelKind kernel = KernelKind::Split256;
    uint32_t threads = 1;
    bool legacy_deterministic_mode = false;
    bool disable_stage1_pruning = false;
    float eps_data = 1.9f;
    float eps_query = 2.5f;
    bool reverse_order = false;
};

struct SearchMetrics {
    size_t num_queries = 0;
    uint64_t total_candidates_eval = 0;
    uint64_t total_survivors = 0;
    uint64_t s1_bytes_read = 0;
    uint64_t s2_bytes_read = 0;
    uint64_t full_s2_bytes = 0;
    uint64_t gt_total = 0;
    uint64_t gt_false_pruned = 0;
    double survivor_rate_pct = 0.0;
    double bytes_saved_pct = 0.0;
    double false_prune_rate_pct = 0.0;
    double total_ms = 0.0;
    double avg_us = 0.0;
    double p99_us = 0.0;
    double ns_per_block32 = 0.0;
    double qps = 0.0;
    double recall_at_k = 0.0;
    double tail_p99_recall_at_k = 0.0;
    double vm_rss_mib = 0.0;
    double vm_hwm_mib = 0.0;
    uint64_t checksum = 0;
};

// Zero-allocation per-thread query workspace.
struct QueryWorkspace {
    static constexpr size_t kFastTopKCap = 64;

    AlignedBuffer<float> q_rot;
    AlignedBuffer<uint8_t> q_u;
    AlignedBuffer<uint64_t> q_planes;
    AlignedBuffer<uint8_t> lut_fastscan;
    AlignedBuffer<uint8_t> u4_tmp;
    AlignedBuffer<Candidate> heap_topk;
    alignas(64) Candidate fast_topk[kFastTopKCap];
    alignas(64) int32_t s_int[32];

    void init(const RaBitQIndex& index, uint32_t b_q, uint32_t k) {
        const size_t d_pad = index.d_pad();
        q_rot.allocate(d_pad);
        q_u.allocate(d_pad);
        q_planes.allocate(static_cast<size_t>(b_q) * index.num_words());
        lut_fastscan.allocate(index.num_groups4() * 16);
        u4_tmp.allocate(d_pad);
        if (k > kFastTopKCap) {
            heap_topk.allocate(k);
        }
        std::memset(s_int, 0, sizeof(s_int));
    }

    Candidate* topk_ptr(uint32_t k) noexcept {
        return (k <= kFastTopKCap) ? fast_topk : heap_topk.data();
    }

    void reset_topk(uint32_t k) noexcept {
        Candidate* tk = topk_ptr(k);
        for (uint32_t i = 0; i < k; ++i) {
            tk[i].dist = std::numeric_limits<float>::infinity();
            tk[i].id = std::numeric_limits<uint32_t>::max();
        }
    }

    void insert_topk(uint32_t k, float dist, uint32_t id) noexcept {
        Candidate* tk = topk_ptr(k);
        if (!candidate_better(dist, id, tk[k - 1])) {
            return;
        }
        uint32_t pos = k - 1;
        while (pos > 0 && candidate_better(dist, id, tk[pos - 1])) {
            tk[pos] = tk[pos - 1];
            --pos;
        }
        tk[pos].dist = dist;
        tk[pos].id = id;
    }
};

struct QueryStats {
    uint64_t candidates_eval = 0;
    uint64_t survivors = 0;
    uint64_t s1_bytes = 0;
    uint64_t s2_bytes = 0;
    uint64_t gt_false_pruned = 0;
    uint64_t gt_checked = 0;
    double latency_us = 0.0;
};

// Executes one query with ZERO heap allocations inside the hot loop.
inline QueryStats search_one(const RaBitQIndex& index,
                             const float* query,
                             uint64_t query_id,
                             const SearchConfig& cfg,
                             QueryWorkspace& ws,
                             Candidate* out_topk,
                             const int32_t* optional_gt_row = nullptr,
                             size_t optional_gt_k = 0) noexcept {
    QueryStats st;
    const auto t0 = std::chrono::steady_clock::now();

    const uint32_t k = cfg.k;
    ws.reset_topk(k);

    const QueryQuantized qq = index.prepare_query(
        query, query_id, cfg.b_q, cfg.legacy_deterministic_mode,
        ws.q_rot.data(), ws.q_u.data());

    const KernelKind eff_kernel = resolve_kernel(cfg.kernel, index.d_pad());
    if (eff_kernel == KernelKind::Vpopcnt) {
        build_query_bitplanes(ws.q_u.data(), index.d_pad(), cfg.b_q, ws.q_planes.data());
    } else if (eff_kernel == KernelKind::Split256) {
        build_fastscan_lut(ws.q_u.data(), index.d_pad(), ws.lut_fastscan.data());
    }

    const size_t num_vectors = index.num_vectors();
    const size_t num_blocks = index.num_blocks();
    const size_t num_words = index.num_words();
    const size_t num_groups4 = index.num_groups4();
    const size_t s1_blk_bytes = index.stage1_bytes_per_block();
    const size_t s2_vec_bytes = index.stage2_bytes_per_vector();

    const float delta_q = qq.delta_q;
    const float v_l = qq.v_l;
    const float s_q_f = static_cast<float>(qq.s_q);
    const float d_pad_f = static_cast<float>(index.d_pad());
    const float inv_sqrt_d = qq.inv_sqrt_d;
    const float norm_q = qq.norm_q;
    const float g_add = qq.g_add;
    const float eps_data = cfg.eps_data;
    const float eps_query_eff = cfg.legacy_deterministic_mode ? 0.0f : cfg.eps_query;

    const size_t gt_check_n = (optional_gt_row != nullptr)
                                  ? std::min(optional_gt_k, static_cast<size_t>(k))
                                  : 0;
    st.gt_checked = gt_check_n;

    Candidate* tk = ws.topk_ptr(k);
    const bool prune_enabled = !cfg.disable_stage1_pruning;

    for (size_t blk = 0; blk < num_blocks; ++blk) {
        switch (eff_kernel) {
            case KernelKind::Scalar:
                scan_block32_scalar(index.block_words(blk), num_words, ws.q_u.data(), ws.s_int);
                break;
            case KernelKind::Vpopcnt:
                scan_block32_avx512_vpopcnt(index.block_words(blk), num_words,
                                            ws.q_planes.data(), cfg.b_q, ws.s_int);
                break;
            case KernelKind::Split256:
            case KernelKind::Auto:
                scan_block32_zen4_split256(index.block_fastscan(blk), num_groups4,
                                           ws.lut_fastscan.data(), ws.s_int);
                break;
        }
        st.s1_bytes += s1_blk_bytes;

        const size_t base_id = blk * RaBitQIndex::kBlockSize;
        const size_t valid = std::min(RaBitQIndex::kBlockSize, num_vectors - base_id);
        st.candidates_eval += valid;

        for (size_t lane = 0; lane < valid; ++lane) {
            const uint32_t id = static_cast<uint32_t>(base_id + lane);
            const float f_rescale_q = index.f_rescale(id) * norm_q;
            const float pop_term = static_cast<float>(2 * static_cast<int32_t>(index.popcnt_b(id))) - d_pad_f;
            const float s_term = static_cast<float>(2 * ws.s_int[lane]) - s_q_f;
            const float ip_hat = inv_sqrt_d * (delta_q * s_term + v_l * pop_term);
            const float d2_hat = index.f_add(id) + g_add + f_rescale_q * ip_hat;

            const float e_data = (index.f_error_base(id) * norm_q) * eps_data;
            const float e_query = std::fabs(f_rescale_q) * (0.5f * delta_q) * eps_query_eff;
            const float lb_1bit = d2_hat - (e_data + e_query);

            const float kth = tk[k - 1].dist;
            if (!prune_enabled || lb_1bit < kth) {
                ++st.survivors;
                st.s2_bytes += s2_vec_bytes;
                const float d2_ex = index.refine_stage2(id, qq, ws.q_rot.data(), ws.u4_tmp.data());
                ws.insert_topk(k, d2_ex, id);
            } else if (gt_check_n > 0) {
                for (size_t g = 0; g < gt_check_n; ++g) {
                    if (optional_gt_row[g] == static_cast<int32_t>(id)) {
                        ++st.gt_false_pruned;
                        break;
                    }
                }
            }
        }
    }

    std::memcpy(out_topk, tk, static_cast<size_t>(k) * sizeof(Candidate));
    const auto t1 = std::chrono::steady_clock::now();
    st.latency_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    return st;
}

inline SearchMetrics search_batch(const RaBitQIndex& index,
                                  const VectorSetF32& queries,
                                  const SearchConfig& cfg,
                                  std::vector<Candidate>& out_results,
                                  const GroundTruthI32* gt = nullptr) {
    const size_t q_count = queries.count;
    const uint32_t k = cfg.k;
    out_results.assign(q_count * k, Candidate{});

    const uint32_t n_threads = std::max<uint32_t>(
        1U, std::min<uint32_t>(cfg.threads, static_cast<uint32_t>(std::max<size_t>(1, q_count))));

    std::vector<size_t> order(q_count);
    for (size_t i = 0; i < q_count; ++i) {
        order[i] = cfg.reverse_order ? (q_count - 1 - i) : i;
    }

    std::vector<QueryStats> stats(q_count);

    const auto wall_t0 = std::chrono::steady_clock::now();
    if (n_threads == 1) {
        QueryWorkspace ws;
        ws.init(index, cfg.b_q, k);
        for (size_t idx = 0; idx < q_count; ++idx) {
            const size_t qi = order[idx];
            const int32_t* gt_row = (gt != nullptr && qi < gt->count) ? gt->row(qi) : nullptr;
            const size_t gt_k = (gt != nullptr) ? gt->k : 0;
            stats[qi] = search_one(index, queries.row(qi), static_cast<uint64_t>(qi),
                                   cfg, ws, out_results.data() + qi * k, gt_row, gt_k);
        }
    } else {
        std::vector<std::thread> pool;
        pool.reserve(n_threads);
        for (uint32_t tid = 0; tid < n_threads; ++tid) {
            pool.emplace_back([&, tid]() {
                QueryWorkspace ws;
                ws.init(index, cfg.b_q, k);
                for (size_t idx = tid; idx < q_count; idx += n_threads) {
                    const size_t qi = order[idx];
                    const int32_t* gt_row = (gt != nullptr && qi < gt->count) ? gt->row(qi) : nullptr;
                    const size_t gt_k = (gt != nullptr) ? gt->k : 0;
                    stats[qi] = search_one(index, queries.row(qi), static_cast<uint64_t>(qi),
                                           cfg, ws, out_results.data() + qi * k, gt_row, gt_k);
                }
            });
        }
        for (auto& th : pool) {
            th.join();
        }
    }
    const auto wall_t1 = std::chrono::steady_clock::now();

    SearchMetrics metrics;
    metrics.num_queries = q_count;
    metrics.total_ms = std::chrono::duration<double, std::milli>(wall_t1 - wall_t0).count();

    std::vector<double> latencies;
    latencies.reserve(q_count);
    std::vector<double> recalls;
    recalls.reserve(q_count);

    uint64_t checksum = 0;
    for (size_t qi = 0; qi < q_count; ++qi) {
        const QueryStats& st = stats[qi];
        metrics.total_candidates_eval += st.candidates_eval;
        metrics.total_survivors += st.survivors;
        metrics.s1_bytes_read += st.s1_bytes;
        metrics.s2_bytes_read += st.s2_bytes;
        metrics.gt_false_pruned += st.gt_false_pruned;
        metrics.gt_total += st.gt_checked;
        latencies.push_back(st.latency_us);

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
    metrics.checksum = checksum;
    metrics.full_s2_bytes = metrics.total_candidates_eval * index.stage2_bytes_per_vector();

    if (metrics.total_candidates_eval > 0) {
        metrics.survivor_rate_pct =
            100.0 * static_cast<double>(metrics.total_survivors) /
            static_cast<double>(metrics.total_candidates_eval);
    }
    if (metrics.full_s2_bytes > 0) {
        metrics.bytes_saved_pct =
            100.0 * (1.0 - static_cast<double>(metrics.s2_bytes_read) /
                               static_cast<double>(metrics.full_s2_bytes));
    }
    if (metrics.gt_total > 0) {
        metrics.false_prune_rate_pct =
            100.0 * static_cast<double>(metrics.gt_false_pruned) /
            static_cast<double>(metrics.gt_total);
    }
    if (!latencies.empty()) {
        double sum_us = 0.0;
        for (double v : latencies) sum_us += v;
        metrics.avg_us = sum_us / static_cast<double>(latencies.size());
        std::sort(latencies.begin(), latencies.end());
        const size_t p99_idx = std::min(latencies.size() - 1,
                                        static_cast<size_t>(std::floor(0.99 * static_cast<double>(latencies.size()))));
        metrics.p99_us = latencies[p99_idx];
    }
    if (metrics.total_ms > 0.0) {
        metrics.qps = static_cast<double>(q_count) / (metrics.total_ms * 1e-3);
        const double total_blocks = static_cast<double>(q_count) * static_cast<double>(index.num_blocks());
        if (total_blocks > 0.0) {
            metrics.ns_per_block32 = (metrics.total_ms * 1e6) / total_blocks;
        }
    }
    if (!recalls.empty()) {
        double sum_r = 0.0;
        for (double r : recalls) sum_r += r;
        metrics.recall_at_k = sum_r / static_cast<double>(recalls.size());
        std::sort(recalls.begin(), recalls.end());
        const size_t p01_idx = std::min(recalls.size() - 1,
                                        static_cast<size_t>(std::floor(0.01 * static_cast<double>(recalls.size()))));
        metrics.tail_p99_recall_at_k = recalls[p01_idx];
    }

    const MemoryUsageMiB mem = read_linux_memory_mib();
    metrics.vm_rss_mib = mem.vm_rss_mib;
    metrics.vm_hwm_mib = mem.vm_hwm_mib;
    return metrics;
}

}  // namespace bitstrata
