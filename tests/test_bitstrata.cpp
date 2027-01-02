#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <random>
#include <unordered_set>
#include <vector>

#include "bitstrata/aligned_alloc.hpp"
#include "bitstrata/c_api.h"
#include "bitstrata/compressed_csr.hpp"
#include "bitstrata/dataset_io.hpp"
#include "bitstrata/fastscan32.hpp"
#include "bitstrata/fht_kac.hpp"
#include "bitstrata/hub_graph.hpp"
#include "bitstrata/l1_visited.hpp"
#include "bitstrata/pdx_scanner.hpp"
#include "bitstrata/progressive_scanner.hpp"
#include "bitstrata/rabitq_codec.hpp"
#include "bitstrata/simd_kernels.hpp"

using namespace bitstrata;

static int g_failures = 0;

static void check_true(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        ++g_failures;
    }
}

static void test_fht_kac_orthogonality() {
    std::cout << "[TEST 1] FHT-Kac 3-round norm & inner-product invariance...\n";
    const size_t dims[] = {64, 128, 768, 960, 1536};
    std::mt19937 rng(12345U);
    std::normal_distribution<float> gauss(0.0f, 1.0f);

    double worst_norm_err = 0.0;
    double worst_ip_err = 0.0;

    for (size_t dim : dims) {
        FhtKacRotator rot(dim, 0xCAFEBABEU);
        const size_t d_pad = rot.d_pad();

        std::vector<float> x(dim);
        std::vector<float> y(dim);
        AlignedBuffer<float> rx(d_pad);
        AlignedBuffer<float> ry(d_pad);

        for (int trial = 0; trial < 8; ++trial) {
            double nx_sq = 0.0;
            double ny_sq = 0.0;
            double ip_xy = 0.0;
            for (size_t i = 0; i < dim; ++i) {
                x[i] = gauss(rng);
                y[i] = gauss(rng);
                nx_sq += static_cast<double>(x[i]) * static_cast<double>(x[i]);
                ny_sq += static_cast<double>(y[i]) * static_cast<double>(y[i]);
                ip_xy += static_cast<double>(x[i]) * static_cast<double>(y[i]);
            }
            rot.rotate_padded(x.data(), dim, rx.data());
            rot.rotate_padded(y.data(), dim, ry.data());

            double rnx_sq = 0.0;
            double ip_rxy = 0.0;
            for (size_t i = 0; i < d_pad; ++i) {
                rnx_sq += static_cast<double>(rx[i]) * static_cast<double>(rx[i]);
                ip_rxy += static_cast<double>(rx[i]) * static_cast<double>(ry[i]);
            }
            const double nx = std::sqrt(nx_sq);
            const double ny = std::sqrt(ny_sq);
            const double rnx = std::sqrt(rnx_sq);
            const double norm_err = std::fabs(rnx - nx) / (nx + 1e-12);
            const double ip_err = std::fabs(ip_rxy - ip_xy) / (nx * ny + 1e-12);
            worst_norm_err = std::max(worst_norm_err, norm_err);
            worst_ip_err = std::max(worst_ip_err, ip_err);

            if (norm_err >= 1e-5 || ip_err >= 1e-5) {
                std::cerr << "  dim=" << dim << " norm_err=" << norm_err
                          << " ip_err=" << ip_err << "\n";
                check_true(false, "FHT-Kac invariance exceeded 1e-5");
            }
        }
    }
    std::cout << "  PASS (worst_norm_err=" << std::scientific << worst_norm_err
              << ", worst_ip_err=" << worst_ip_err << std::defaultfloat << ")\n";
}

static void test_kernel_bit_exactness() {
    std::cout << "[TEST 2] Kernel bit-exactness (scalar == split256 == vpopcnt)...\n";
    const size_t dims[] = {64, 128, 768, 960, 1536};
    const uint32_t bqs[] = {2, 4};

    for (size_t dim : dims) {
        SyntheticConfig cfg;
        cfg.num_base = 64;
        cfg.num_queries = 4;
        cfg.dim = dim;
        cfg.num_clusters = 8;
        cfg.seed = static_cast<uint32_t>(dim + 7);
        const auto ds = generate_clustered_anisotropic(cfg);

        RaBitQIndex idx;
        idx.build(ds.base.data.data(), ds.base.count, dim);

        for (uint32_t bq : bqs) {
            AlignedBuffer<float> q_rot(idx.d_pad());
            AlignedBuffer<uint8_t> q_u(idx.d_pad());
            AlignedBuffer<uint64_t> q_planes(static_cast<size_t>(bq) * idx.num_words());
            AlignedBuffer<uint8_t> lut(idx.num_groups4() * 16);

            for (size_t qi = 0; qi < ds.queries.count; ++qi) {
                (void)idx.prepare_query(ds.queries.row(qi), qi, bq, false,
                                        q_rot.data(), q_u.data());
                build_query_bitplanes(q_u.data(), idx.d_pad(), bq, q_planes.data());
                build_fastscan_lut(q_u.data(), idx.d_pad(), lut.data());

                for (size_t blk = 0; blk < idx.num_blocks(); ++blk) {
                    alignas(64) int32_t s_ref[32];
                    alignas(64) int32_t s_vpop[32];
                    alignas(64) int32_t s_fs[32];

                    scan_block32_scalar(idx.block_words(blk), idx.num_words(),
                                        q_u.data(), s_ref);
                    scan_block32_avx512_vpopcnt(idx.block_words(blk), idx.num_words(),
                                                q_planes.data(), bq, s_vpop);
                    scan_block32_zen4_split256(idx.block_fastscan(blk), idx.num_groups4(),
                                               lut.data(), s_fs);

                    for (size_t j = 0; j < 32; ++j) {
                        if (s_ref[j] != s_vpop[j] || s_ref[j] != s_fs[j]) {
                            std::cerr << "  Mismatch dim=" << dim << " bq=" << bq
                                      << " blk=" << blk << " j=" << j << "\n";
                            check_true(false, "Kernel mismatch detected");
                            return;
                        }
                    }
                }
            }
        }
    }
    std::cout << "  PASS (0 mismatches across D={64,128,768,960,1536}, B_q={2,4})\n";
}

static void test_ex3_packing_and_msb_consistency() {
    std::cout << "[TEST 3] Plane-0/Plane-1 3-bit packing round-trip & MSB consistency...\n";
    constexpr size_t d_pad = 128;
    std::mt19937 rng(999U);
    AlignedBuffer<uint8_t> src(d_pad);
    AlignedBuffer<uint8_t> packed((d_pad / 8) * 3);
    AlignedBuffer<uint8_t> dst(d_pad);

    for (int t = 0; t < 16; ++t) {
        for (size_t i = 0; i < d_pad; ++i) {
            src[i] = static_cast<uint8_t>(rng() & 0x7U);
        }
        pack_ex3(src.data(), d_pad, packed.data());
        unpack_ex3(packed.data(), d_pad, dst.data());
        check_true(std::memcmp(src.data(), dst.data(), d_pad) == 0,
                   "pack_ex3/unpack_ex3 round-trip mismatch");
    }

    SyntheticConfig cfg;
    cfg.num_base = 128;
    cfg.num_queries = 4;
    cfg.dim = 128;
    const auto ds = generate_clustered_anisotropic(cfg);
    RaBitQIndex idx;
    idx.build(ds.base.data.data(), ds.base.count, cfg.dim);

    AlignedBuffer<uint8_t> ex(idx.d_pad());
    for (size_t id = 0; id < idx.num_vectors(); ++id) {
        unpack_ex3(idx.vec_ex3(static_cast<uint32_t>(id)), idx.d_pad(), ex.data());
        const uint64_t* words = idx.vec_words(static_cast<uint32_t>(id));
        uint32_t c_check = 0;
        for (size_t i = 0; i < idx.d_pad(); ++i) {
            const uint8_t msb = static_cast<uint8_t>((words[i >> 6] >> (i & 63)) & uint64_t{1});
            c_check += msb;
            const uint8_t u4 = static_cast<uint8_t>((msb << 3) | ex[i]);
            check_true((u4 >> 3) == msb, "MSB consistency violated");
            if (msb == 1U) {
                check_true(u4 >= 8U && u4 <= 15U, "Positive sign u4 out of [8,15]");
            } else {
                check_true(u4 <= 7U, "Negative sign u4 out of [0,7]");
            }
        }
        check_true(c_check == idx.popcnt_b(static_cast<uint32_t>(id)),
                   "popcnt_b mismatch with Plane-0 words");
    }
    std::cout << "  PASS (3-bit packing exact, MSB sign consistency & popcnt verified)\n";
}

static void test_forensic_faiss_bug_audit() {
    std::cout << "[TEST 4] Forensic FAISS 1.15.1 bug reproduction (B_q=2)...\n";
    SyntheticConfig cfg;
    cfg.num_base = 4096;
    cfg.num_queries = 100;
    cfg.dim = 128;
    cfg.num_clusters = 32;
    cfg.cluster_spread = 2.0f;
    cfg.intra_std = 0.22f;
    cfg.anisotropy_ratio = 12.0f;
    cfg.ood_query_shift = 0.4f;
    cfg.seed = 2025U;

    const auto ds = generate_clustered_anisotropic(cfg);
    const auto gt = compute_exact_gt(ds.base, ds.queries, 10);

    RaBitQIndex idx;
    idx.build(ds.base.data.data(), ds.base.count, cfg.dim);

    std::vector<Candidate> res_legacy;
    std::vector<Candidate> res_safe;

    SearchConfig sc_legacy;
    sc_legacy.k = 10;
    sc_legacy.b_q = 2;
    sc_legacy.kernel = KernelKind::Split256;
    sc_legacy.legacy_deterministic_mode = true;

    SearchConfig sc_safe = sc_legacy;
    sc_safe.legacy_deterministic_mode = false;

    const SearchMetrics m_legacy = search_batch(idx, ds.queries, sc_legacy, res_legacy, &gt);
    const SearchMetrics m_safe = search_batch(idx, ds.queries, sc_safe, res_safe, &gt);

    std::cout << "  Legacy Det (e_query=0):   false_prune=" << std::fixed << std::setprecision(2)
              << m_legacy.false_prune_rate_pct << "%  Recall@10=" << m_legacy.recall_at_k
              << "  Tail-P99 R@10=" << m_legacy.tail_p99_recall_at_k
              << "  Survivor=" << m_legacy.survivor_rate_pct << "%\n";
    std::cout << "  Safe Rand  (e_query>0):   false_prune=" << m_safe.false_prune_rate_pct
              << "%  Recall@10=" << m_safe.recall_at_k
              << "  Tail-P99 R@10=" << m_safe.tail_p99_recall_at_k
              << "  Survivor=" << m_safe.survivor_rate_pct << "%\n";

    check_true(m_safe.false_prune_rate_pct <= m_legacy.false_prune_rate_pct,
               "Safe randomized bound did not reduce/match false prunes vs legacy mode");
    check_true(m_safe.recall_at_k >= m_legacy.recall_at_k - 1e-4,
               "Safe randomized bound degraded Recall@10 vs legacy mode");
    std::cout << "  PASS (Safe randomized bound verified against legacy FAISS omission)\n";
}

static void test_multithread_determinism() {
    std::cout << "[TEST 5] Flat multi-thread determinism (1T == 2T == 8T == reversed)...\n";
    SyntheticConfig cfg;
    cfg.num_base = 2048;
    cfg.num_queries = 64;
    cfg.dim = 128;
    cfg.seed = 777U;
    const auto ds = generate_clustered_anisotropic(cfg);

    RaBitQIndex idx;
    idx.build(ds.base.data.data(), ds.base.count, cfg.dim);

    SearchConfig base_cfg;
    base_cfg.k = 10;
    base_cfg.b_q = 4;
    base_cfg.kernel = KernelKind::Auto;

    std::vector<Candidate> r1, r2, r8, rr;
    base_cfg.threads = 1; base_cfg.reverse_order = false;
    const auto m1 = search_batch(idx, ds.queries, base_cfg, r1);
    base_cfg.threads = 2;
    const auto m2 = search_batch(idx, ds.queries, base_cfg, r2);
    base_cfg.threads = 8;
    const auto m8 = search_batch(idx, ds.queries, base_cfg, r8);
    base_cfg.reverse_order = true;
    const auto mr = search_batch(idx, ds.queries, base_cfg, rr);

    for (size_t i = 0; i < r1.size(); ++i) {
        check_true(r1[i].id == r2[i].id && r1[i].dist == r2[i].dist, "1T != 2T");
        check_true(r1[i].id == r8[i].id && r1[i].dist == r8[i].dist, "1T != 8T");
        check_true(r1[i].id == rr[i].id && r1[i].dist == rr[i].dist, "1T != reversed 8T");
    }
    check_true(m1.checksum == m2.checksum && m1.checksum == m8.checksum && m1.checksum == mr.checksum,
               "Deterministic checksum mismatch");
    std::cout << "  PASS (checksum=0x" << std::hex << m1.checksum << std::dec << ")\n";
}

static void test_pure_4bit_recall() {
    std::cout << "[TEST 6] Pure 4-bit compressed Recall@10 (ZERO FP32 reranking)...\n";
    SyntheticConfig cfg;
    cfg.num_base = 4096;
    cfg.num_queries = 80;
    cfg.dim = 128;
    cfg.num_clusters = 16;
    cfg.cluster_spread = 1.0f;
    cfg.intra_std = 0.8f;
    cfg.anisotropy_ratio = 4.0f;
    cfg.ood_query_shift = 0.2f;
    cfg.seed = 31415U;

    const auto ds = generate_clustered_anisotropic(cfg);
    const auto gt = compute_exact_gt(ds.base, ds.queries, 10);

    RaBitQIndex idx;
    idx.build(ds.base.data.data(), ds.base.count, cfg.dim);

    SearchConfig sc;
    sc.k = 10;
    sc.b_q = 4;
    sc.kernel = KernelKind::Auto;
    sc.threads = 4;
    std::vector<Candidate> res;
    const auto m = search_batch(idx, ds.queries, sc, res, &gt);
    sc.disable_stage1_pruning = true;
    const auto m_unpruned = search_batch(idx, ds.queries, sc, res, &gt);

    std::cout << "  Pure 4-bit Recall@10=" << std::fixed << std::setprecision(4)
              << m.recall_at_k << " (unpruned=" << m_unpruned.recall_at_k
              << ")  Tail-P99 R@10=" << m.tail_p99_recall_at_k
              << "  Survivor=" << std::setprecision(2) << m.survivor_rate_pct
              << "%  BytesSaved=" << m.bytes_saved_pct
              << "%  FalsePrune=" << m.false_prune_rate_pct << "%\n";
    check_true(m.recall_at_k >= 0.85, "Pure 4-bit Recall@10 below 0.85 threshold");
    check_true(m.recall_at_k >= m_unpruned.recall_at_k - 0.01,
               "Stage-1 pruning degraded Recall@10 by > 0.01 vs unpruned Stage-2");
    std::cout << "  PASS\n";
}

static void test_optimal_clipping_t_star() {
    std::cout << "[TEST 7] Extended-RaBitQ optimal 1D clipping scale t* vs max_abs...\n";
    SyntheticConfig cfg;
    cfg.num_base = 4096;
    cfg.num_queries = 100;
    cfg.dim = 768;
    cfg.num_clusters = 16;
    cfg.cluster_spread = 0.8f;
    cfg.intra_std = 0.9f;
    cfg.anisotropy_ratio = 8.0f;
    cfg.ood_query_shift = 0.15f;
    cfg.seed = 2026U;

    const auto ds = generate_clustered_anisotropic(cfg);
    const auto gt = compute_exact_gt(ds.base, ds.queries, 10);

    RaBitQParams p_max;
    p_max.use_optimal_clipping = false;
    RaBitQIndex idx_max;
    idx_max.build(ds.base.data.data(), ds.base.count, cfg.dim, p_max);

    RaBitQParams p_opt;
    p_opt.use_optimal_clipping = true;
    RaBitQIndex idx_opt;
    idx_opt.build(ds.base.data.data(), ds.base.count, cfg.dim, p_opt);

    SearchConfig sc;
    sc.k = 10;
    sc.b_q = 4;
    sc.kernel = KernelKind::Auto;
    sc.threads = 4;
    std::vector<Candidate> r_max, r_opt;
    const auto m_max = search_batch(idx_max, ds.queries, sc, r_max, &gt);
    const auto m_opt = search_batch(idx_opt, ds.queries, sc, r_opt, &gt);

    std::cout << "  max_abs: mean_ip4=" << std::fixed << std::setprecision(5) << idx_max.mean_ip4()
              << "  Recall@10=" << std::setprecision(4) << m_max.recall_at_k << "\n";
    std::cout << "  t* opt:  mean_ip4=" << std::fixed << std::setprecision(5) << idx_opt.mean_ip4()
              << "  Recall@10=" << std::setprecision(4) << m_opt.recall_at_k << "\n";

    check_true(idx_opt.mean_ip4() > idx_max.mean_ip4(),
               "t* optimal clipping did not strictly improve mean <o_bar4, o_rot>");
    check_true(m_opt.recall_at_k >= m_max.recall_at_k,
               "t* optimal clipping degraded Recall@10 vs max_abs");
    std::cout << "  PASS (t* strictly improved quantization cosine)\n";
}

static void test_ginger_compressed_csr() {
    std::cout << "[TEST 8] GINGER delta-varint CSR round-trip & compression ratio...\n";
    constexpr size_t N = 10000;
    constexpr size_t deg = 32;
    std::mt19937 rng(4242U);
    std::uniform_int_distribution<uint32_t> dist_id(0, static_cast<uint32_t>(N - 1));

    std::vector<std::vector<uint32_t>> adj(N);
    for (size_t u = 0; u < N; ++u) {
        adj[u].reserve(deg);
        while (adj[u].size() < deg) {
            const uint32_t cand = dist_id(rng);
            if (cand != u && std::find(adj[u].begin(), adj[u].end(), cand) == adj[u].end()) {
                adj[u].push_back(cand);
            }
        }
        std::sort(adj[u].begin(), adj[u].end());
    }

    CompressedCSR csr;
    csr.build(adj);

    uint32_t buf[64];
    for (size_t u = 0; u < N; ++u) {
        const uint32_t decoded = csr.decode_neighbors(static_cast<uint32_t>(u), buf);
        check_true(decoded == adj[u].size(), "CSR degree mismatch");
        for (uint32_t j = 0; j < decoded; ++j) {
            check_true(buf[j] == adj[u][j], "CSR decoded neighbor mismatch");
        }
    }
    const double ratio = csr.csr_compression_ratio();
    std::cout << "  raw=" << csr.raw_adj_bytes() << " B  compressed=" << csr.compressed_adj_bytes()
              << " B  ratio=" << std::fixed << std::setprecision(2) << ratio << "x\n";
    check_true(ratio > 1.5, "GINGER CSR compression ratio <= 1.5x");
    std::cout << "  PASS (100% exact round-trip, ratio > 1.5x)\n";
}

static void test_hub_graph_determinism() {
    std::cout << "[TEST 9] Hub-Graph multi-thread determinism (1T == 2T == 8T == reversed)...\n";
    SyntheticConfig cfg;
    cfg.num_base = 1024;
    cfg.num_queries = 48;
    cfg.dim = 128;
    cfg.num_clusters = 12;
    cfg.cluster_spread = 1.0f;
    cfg.intra_std = 0.7f;
    cfg.seed = 8080U;
    const auto ds = generate_clustered_anisotropic(cfg);

    HubGraphConfig hc;
    hc.R = 32;
    hc.L_build = 64;
    hc.hub_ratio = 0.15f;
    hc.build_threads = 4;
    HubGraphIndex graph;
    (void)graph.build(ds.base.data.data(), ds.base.count, cfg.dim, hc);

    GraphSearchConfig gc;
    gc.k = 10;
    gc.b_q = 4;
    gc.kernel = KernelKind::Auto;
    gc.ef_min = 32;
    gc.ef_max = 128;
    gc.patience = 8;
    gc.adaptive_ef = true;

    std::vector<Candidate> r1, r2, r8, rr;
    gc.threads = 1; gc.reverse_order = false;
    const auto m1 = graph.search_batch(ds.queries, gc, r1);
    gc.threads = 2;
    const auto m2 = graph.search_batch(ds.queries, gc, r2);
    gc.threads = 8;
    const auto m8 = graph.search_batch(ds.queries, gc, r8);
    gc.reverse_order = true;
    const auto mr = graph.search_batch(ds.queries, gc, rr);

    for (size_t i = 0; i < r1.size(); ++i) {
        check_true(r1[i].id == r2[i].id && r1[i].dist == r2[i].dist, "Graph 1T != 2T");
        check_true(r1[i].id == r8[i].id && r1[i].dist == r8[i].dist, "Graph 1T != 8T");
        check_true(r1[i].id == rr[i].id && r1[i].dist == rr[i].dist, "Graph 1T != reversed 8T");
    }
    check_true(m1.checksum == m2.checksum && m1.checksum == m8.checksum && m1.checksum == mr.checksum,
               "Graph checksum mismatch");
    std::cout << "  PASS (checksum=0x" << std::hex << m1.checksum << std::dec
              << ", avg_hops=" << std::fixed << std::setprecision(1) << m1.avg_hops
              << ", hub_hit=" << m1.hub_hit_pct << "%)\n";
}

static void test_hub_selective_memory() {
    std::cout << "[TEST 10] Hub-Selective Partial Co-Location memory (< 0.35x full)...\n";
    SyntheticConfig cfg;
    cfg.num_base = 1024;
    cfg.num_queries = 48;
    cfg.dim = 128;
    cfg.num_clusters = 12;
    cfg.cluster_spread = 1.0f;
    cfg.intra_std = 0.7f;
    cfg.seed = 9090U;
    const auto ds = generate_clustered_anisotropic(cfg);
    const auto gt = compute_exact_gt(ds.base, ds.queries, 10);

    HubGraphConfig hc15;
    hc15.R = 32;
    hc15.L_build = 64;
    hc15.hub_ratio = 0.15f;
    HubGraphIndex g15;
    (void)g15.build(ds.base.data.data(), ds.base.count, cfg.dim, hc15);

    HubGraphConfig hc100 = hc15;
    hc100.hub_ratio = 1.0f;
    HubGraphIndex g100;
    (void)g100.build(ds.base.data.data(), ds.base.count, cfg.dim, hc100);

    const auto mem15 = g15.index_memory_bytes();
    const auto mem100 = g100.index_memory_bytes();
    const double coloc_ratio = static_cast<double>(mem15.hub_coloc_bytes) /
                               static_cast<double>(mem100.hub_coloc_bytes);

    GraphSearchConfig gc;
    gc.k = 10;
    gc.b_q = 4;
    gc.ef_min = 48;
    gc.ef_max = 160;
    gc.threads = 4;
    std::vector<Candidate> r15, r100;
    const auto m15 = g15.search_batch(ds.queries, gc, r15, &gt);
    const auto m100 = g100.search_batch(ds.queries, gc, r100, &gt);

    std::cout << "  hub_ratio=0.15: coloc=" << mem15.hub_coloc_bytes << " B  CSR=" << mem15.csr_bytes
              << " B  Recall@10=" << std::fixed << std::setprecision(4) << m15.recall_at_k << "\n";
    std::cout << "  hub_ratio=1.00: coloc=" << mem100.hub_coloc_bytes << " B  CSR=" << mem100.csr_bytes
              << " B  Recall@10=" << m100.recall_at_k
              << "  coloc_ratio=" << std::setprecision(3) << coloc_ratio << "x\n";

    check_true(coloc_ratio < 0.35, "Hub-selective co-location bytes >= 0.35x full replication");
    check_true(std::fabs(m15.recall_at_k - m100.recall_at_k) <= 0.02,
               "Hub-selective Recall@10 diverged significantly from full co-location");
    std::cout << "  PASS (coloc_ratio < 0.35x while preserving Recall@10)\n";
}

static void test_binary_save_load_roundtrip() {
    std::cout << "[TEST 11] Binary save_index / load_index round-trip (BSTRv400)...\n";
    SyntheticConfig cfg;
    cfg.num_base = 1024;
    cfg.num_queries = 48;
    cfg.dim = 128;
    cfg.num_clusters = 12;
    cfg.cluster_spread = 1.0f;
    cfg.intra_std = 0.7f;
    cfg.seed = 11111U;
    const auto ds = generate_clustered_anisotropic(cfg);

    HubGraphConfig hc;
    hc.R = 32;
    hc.L_build = 64;
    hc.hub_ratio = 0.15f;
    hc.build_threads = 4;
    HubGraphIndex built;
    (void)built.build(ds.base.data.data(), ds.base.count, cfg.dim, hc);

    const std::string tmp_path = "/tmp/bitstrata_v31_roundtrip_test.bstr";
    built.save_index(tmp_path);

    HubGraphIndex loaded;
    loaded.load_index(tmp_path);
    std::remove(tmp_path.c_str());

    GraphSearchConfig gc;
    gc.k = 10;
    gc.b_q = 4;
    gc.kernel = KernelKind::Auto;
    gc.ef_min = 32;
    gc.ef_max = 128;
    gc.patience = 6;
    gc.refine_m = 64;
    gc.threads = 4;

    std::vector<Candidate> r_built, r_loaded;
    const auto m_built = built.search_batch(ds.queries, gc, r_built);
    const auto m_loaded = loaded.search_batch(ds.queries, gc, r_loaded);

    check_true(r_built.size() == r_loaded.size(), "Loaded result size mismatch");
    for (size_t i = 0; i < r_built.size(); ++i) {
        check_true(r_built[i].id == r_loaded[i].id && r_built[i].dist == r_loaded[i].dist,
                   "Loaded index search result diverged from freshly built index");
    }
    check_true(m_built.checksum == m_loaded.checksum, "Loaded index checksum mismatch");
    std::cout << "  PASS (checksum=0x" << std::hex << m_loaded.checksum << std::dec << ")\n";
}

static void test_elastic_ef_activation() {
    std::cout << "[TEST 12] Convergence-driven elastic ef_search activation (< 0.80 * ef_max)...\n";
    SyntheticConfig cfg;
    cfg.num_base = 2048;
    cfg.num_queries = 64;
    cfg.dim = 128;
    cfg.num_clusters = 16;
    cfg.cluster_spread = 1.2f;
    cfg.intra_std = 0.65f;
    cfg.seed = 12121U;
    const auto ds = generate_clustered_anisotropic(cfg);
    const auto gt = compute_exact_gt(ds.base, ds.queries, 10);

    HubGraphConfig hc;
    hc.R = 32;
    hc.L_build = 64;
    hc.hub_ratio = 0.15f;
    hc.build_threads = 4;
    HubGraphIndex graph;
    (void)graph.build(ds.base.data.data(), ds.base.count, cfg.dim, hc);

    GraphSearchConfig gc_elastic;
    gc_elastic.k = 10;
    gc_elastic.b_q = 4;
    gc_elastic.kernel = KernelKind::Auto;
    gc_elastic.ef_min = 32;
    gc_elastic.ef_max = 128;
    gc_elastic.patience = 14;
    gc_elastic.gate_gamma = 1.15f;
    gc_elastic.adaptive_ef = true;
    gc_elastic.threads = 4;

    GraphSearchConfig gc_fixed = gc_elastic;
    gc_fixed.adaptive_ef = false;

    std::vector<Candidate> r_el, r_fx;
    const auto m_el = graph.search_batch(ds.queries, gc_elastic, r_el, &gt);
    const auto m_fx = graph.search_batch(ds.queries, gc_fixed, r_fx, &gt);

    std::cout << "  elastic: avg_hops=" << std::fixed << std::setprecision(1) << m_el.avg_hops
              << "  Stage2/q=" << m_el.avg_stage2_per_query
              << "  Recall@10=" << std::setprecision(4) << m_el.recall_at_k << "\n";
    std::cout << "  fixed:   avg_hops=" << std::fixed << std::setprecision(1) << m_fx.avg_hops
              << "  Stage2/q=" << m_fx.avg_stage2_per_query
              << "  Recall@10=" << std::setprecision(4) << m_fx.recall_at_k << "\n";

    check_true(m_el.avg_hops < static_cast<double>(gc_elastic.ef_max) * 0.80,
               "Elastic ef_search did not terminate below 0.80 * ef_max");
    check_true(m_el.recall_at_k >= m_fx.recall_at_k - 0.02,
               "Elastic ef_search degraded Recall@10 by > 0.02 vs fixed ef_max");
    std::cout << "  PASS (avg_hops < 0.80 * ef_max while preserving Recall@10)\n";
}

static void test_nibble_4bit_simd_and_monotonic_recall() {
    std::cout << "[TEST 13] Packed Nibble 4-bit SIMD bit-exactness & monotonic Recall@10...\n";
    const size_t dims[] = {64, 128, 768, 960, 1536};
    std::mt19937 rng(13131U);
    size_t mismatches = 0;

    for (size_t dim : dims) {
        const size_t d_pad = std::max<size_t>(64, next_power_of_two(dim));
        AlignedBuffer<uint8_t> u4_raw(d_pad);
        AlignedBuffer<uint8_t> u4_nib(d_pad / 2);
        AlignedBuffer<int8_t> q_i8(d_pad);

        // 1. Random trials covering full [0..15] x [-127..127] range.
        for (int trial = 0; trial < 32; ++trial) {
            for (size_t i = 0; i < d_pad; ++i) {
                u4_raw[i] = static_cast<uint8_t>(rng() & 0x0FU);
                q_i8[i] = static_cast<int8_t>(static_cast<int>(rng() % 255U) - 127);
            }
            pack_u4_nibbles(u4_raw.data(), d_pad, u4_nib.data());
            const int32_t s_ref = dot_u4_q_i8_scalar(u4_nib.data(), q_i8.data(), d_pad);
            const int32_t s_simd = dot_u4_q_i8_simd(u4_nib.data(), q_i8.data(), d_pad);
            if (s_ref != s_simd) {
                ++mismatches;
                std::cerr << "  Mismatch dim=" << dim << " trial=" << trial
                          << " ref=" << s_ref << " simd=" << s_simd << "\n";
            }
        }

        // 2. Worst-case overflow stress: all u4=15, all q_i8=+127 and all q_i8=-127.
        for (int sign : {1, -1}) {
            for (size_t i = 0; i < d_pad; ++i) {
                u4_raw[i] = 15U;
                q_i8[i] = static_cast<int8_t>(sign * 127);
            }
            pack_u4_nibbles(u4_raw.data(), d_pad, u4_nib.data());
            const int32_t expected = static_cast<int32_t>(d_pad) * 15 * (sign * 127);
            const int32_t s_ref = dot_u4_q_i8_scalar(u4_nib.data(), q_i8.data(), d_pad);
            const int32_t s_simd = dot_u4_q_i8_simd(u4_nib.data(), q_i8.data(), d_pad);
            if (s_ref != expected || s_simd != expected) {
                ++mismatches;
                std::cerr << "  Overflow stress mismatch dim=" << dim << " sign=" << sign
                          << " expected=" << expected << " ref=" << s_ref << " simd=" << s_simd << "\n";
            }
        }
    }
    check_true(mismatches == 0, "dot_u4_q_i8_scalar != dot_u4_q_i8_simd");

    // 3. Monotonic Recall@10 check across ef=32 -> 64 -> 128 (zero false-positive crowding).
    SyntheticConfig cfg;
    cfg.num_base = 6144;
    cfg.num_queries = 120;
    cfg.dim = 128;
    cfg.num_clusters = 4;
    cfg.cluster_spread = 0.4f;
    cfg.intra_std = 1.0f;
    cfg.anisotropy_ratio = 6.0f;
    cfg.ood_query_shift = 0.35f;
    cfg.seed = 2026U;
    const auto ds = generate_clustered_anisotropic(cfg);
    const auto gt = compute_exact_gt(ds.base, ds.queries, 10);

    HubGraphConfig hc;
    hc.R = 16;
    hc.L_build = 48;
    hc.hub_ratio = 0.15f;
    hc.build_threads = 4;
    HubGraphIndex graph;
    (void)graph.build(ds.base.data.data(), ds.base.count, cfg.dim, hc);

    const uint32_t efs[3] = {32, 64, 128};
    double recalls[3] = {0.0, 0.0, 0.0};
    double s2_pct[3] = {0.0, 0.0, 0.0};
    std::vector<Candidate> res;

    for (int i = 0; i < 3; ++i) {
        GraphSearchConfig gc;
        gc.k = 10;
        gc.b_q = 4;
        gc.kernel = KernelKind::Auto;
        gc.threads = 4;
        gc.ef_min = efs[i];
        gc.ef_max = efs[i];
        gc.patience = efs[i];
        gc.gate_gamma = 1.15f;
        gc.adaptive_ef = false;
        const auto m = graph.search_batch(ds.queries, gc, res, &gt);
        recalls[i] = m.recall_at_k;
        s2_pct[i] = m.stage2_ratio_pct;
    }

    std::cout << "  0 mismatches across D={64,128,768,960,1536} (incl. saturation stress)\n";
    std::cout << "  ef=32:  R@10=" << std::fixed << std::setprecision(4) << recalls[0]
              << "  Stage2%=" << std::setprecision(1) << s2_pct[0] << "%\n";
    std::cout << "  ef=64:  R@10=" << std::setprecision(4) << recalls[1]
              << "  Stage2%=" << std::setprecision(1) << s2_pct[1] << "%\n";
    std::cout << "  ef=128: R@10=" << std::setprecision(4) << recalls[2]
              << "  Stage2%=" << std::setprecision(1) << s2_pct[2] << "%\n";

    check_true(recalls[1] >= recalls[0] - 1e-6, "Recall@10 dropped from ef=32 to ef=64");
    check_true(recalls[2] >= recalls[1] - 1e-6, "Recall@10 dropped from ef=64 to ef=128");
    check_true(recalls[2] > recalls[0], "Recall@10 failed to improve from ef=32 to ef=128");
    std::cout << "  PASS (bit-exact nibble SIMD & strictly monotonic Recall@10)\n";
}

static void test_l1_visited_and_direct_cold() {
    std::cout << "[TEST 14] L1VisitedSet exactness, overflow (>6144) & direct_cold proof...\n";
    // 1. Verify L1VisitedSet matches std::unordered_set 100% across 10,000 random inserts + overflow.
    constexpr size_t kUniverse = 20000;
    L1VisitedSet l1;
    l1.init(kUniverse);
    std::unordered_set<uint32_t> ref;
    std::mt19937 rng(14141U);
    std::uniform_int_distribution<uint32_t> id_dist(0, static_cast<uint32_t>(kUniverse - 1));

    bool saw_overflow = false;
    size_t inserts = 0;
    size_t duplicates = 0;
    for (int step = 0; step < 12000; ++step) {
        const uint32_t id = id_dist(rng);
        const bool ref_seen = (ref.find(id) != ref.end());
        if (!ref_seen) {
            ref.insert(id);
            ++inserts;
        } else {
            ++duplicates;
        }
        const bool got_seen = l1.test_and_set(id);
        check_true(got_seen == ref_seen, "L1VisitedSet diverged from std::unordered_set");
        if (l1.is_overflowed()) {
            saw_overflow = true;
        }
    }
    check_true(saw_overflow && ref.size() > L1VisitedSet::kMaxLoad,
               "L1VisitedSet did not exercise overflow fallback (>6144 unique entries)");
    // Re-check every entry inserted both pre- and post-overflow.
    for (uint32_t id : ref) {
        check_true(l1.test_and_set(id), "L1VisitedSet lost an entry after overflow transition");
    }
    // Verify reset clears cleanly back to L1 mode.
    l1.reset();
    check_true(!l1.is_overflowed() && l1.active_count() == 0U, "L1VisitedSet reset failed");
    const uint32_t probe_id = 42U;
    check_true(!l1.test_and_set(probe_id), "L1VisitedSet false hit after reset");
    check_true(l1.test_and_set(probe_id), "L1VisitedSet missed repeat hit after reset");

    // 2. Verify BSTRv310 load compatibility + direct_cold=1 vs direct_cold=0 + 1T == 8T determinism.
    SyntheticConfig cfg;
    cfg.num_base = 2048;
    cfg.num_queries = 64;
    cfg.dim = 128;
    cfg.num_clusters = 16;
    cfg.cluster_spread = 1.0f;
    cfg.intra_std = 0.7f;
    cfg.anisotropy_ratio = 6.0f;
    cfg.seed = 14242U;
    const auto ds = generate_clustered_anisotropic(cfg);
    const auto gt = compute_exact_gt(ds.base, ds.queries, 10);

    HubGraphConfig hc;
    hc.R = 32;
    hc.L_build = 64;
    hc.hub_ratio = 0.15f;
    hc.build_threads = 4;
    HubGraphIndex built;
    (void)built.build(ds.base.data.data(), ds.base.count, cfg.dim, hc);

    const std::string tmp_path = "/tmp/bitstrata_v32_bstrv310_compat.bstr";
    built.save_index(tmp_path);
    HubGraphIndex loaded;
    loaded.load_index(tmp_path);
    std::remove(tmp_path.c_str());

    GraphSearchConfig gc_off;
    gc_off.k = 10;
    gc_off.b_q = 4;
    gc_off.kernel = KernelKind::Auto;
    gc_off.ef_min = 32;
    gc_off.ef_max = 128;
    gc_off.patience = 14;
    gc_off.gate_gamma = 1.15f;
    gc_off.direct_cold = DirectCold4BitMode::Off;
    gc_off.threads = 1;

    GraphSearchConfig gc_on1 = gc_off;
    gc_on1.direct_cold = DirectCold4BitMode::On;
    gc_on1.threads = 1;

    GraphSearchConfig gc_on8 = gc_on1;
    gc_on8.threads = 8;
    gc_on8.reverse_order = true;

    std::vector<Candidate> r_off, r_on1, r_on8;
    const auto m_off = loaded.search_batch(ds.queries, gc_off, r_off, &gt);
    const auto m_on1 = loaded.search_batch(ds.queries, gc_on1, r_on1, &gt);
    const auto m_on8 = loaded.search_batch(ds.queries, gc_on8, r_on8, &gt);

    for (size_t i = 0; i < r_on1.size(); ++i) {
        check_true(r_on1[i].id == r_on8[i].id && r_on1[i].dist == r_on8[i].dist,
                   "direct_cold=1 1T != 8T reversed");
    }
    check_true(m_on1.checksum == m_on8.checksum, "direct_cold=1 checksum mismatch");
    check_true(m_on1.recall_at_k >= m_off.recall_at_k - 1e-6,
               "direct_cold=1 Recall@10 dropped below direct_cold=0");

    std::cout << "  L1VisitedSet: unique=" << inserts << " dup=" << duplicates
              << " overflow=PASS  reset=PASS\n";
    std::cout << "  BSTRv310 direct_cold=0: R@10=" << std::fixed << std::setprecision(4)
              << m_off.recall_at_k << "  direct_cold=1: R@10=" << m_on1.recall_at_k
              << "  1T==8T_rev checksum=0x" << std::hex << m_on1.checksum << std::dec << "\n";
    std::cout << "  PASS (L1VisitedSet exact + overflow safe + direct_cold verified)\n";
}

static void test_d1024_simd_saturation_stress() {
    std::cout << "[TEST 15] D=1024 SIMD int16 saturation stress vs exact int64 scalar...\n";
    const size_t dims[] = {512, 1024, 1536};
    std::mt19937 rng(15151U);
    size_t mismatches = 0;

    for (size_t d_pad : dims) {
        const size_t n_chunks = d_pad / 64;
        AlignedBuffer<uint8_t> u4_raw(d_pad);
        AlignedBuffer<uint8_t> r4_raw(d_pad);
        AlignedBuffer<uint8_t> u4_nib(d_pad / 2);
        AlignedBuffer<uint8_t> r4_nib(d_pad / 2);
        AlignedBuffer<int8_t> q_i8(d_pad);

        // 1. All-max nibbles x extreme signed query bytes (+127, -127, -128).
        for (int qv : {127, -127, -128}) {
            std::memset(u4_raw.data(), 15, d_pad);
            std::memset(r4_raw.data(), 15, d_pad);
            std::memset(q_i8.data(), qv, d_pad);
            pack_u4_nibbles(u4_raw.data(), d_pad, u4_nib.data());
            pack_u4_nibbles(r4_raw.data(), d_pad, r4_nib.data());

            const int64_t exp4 = static_cast<int64_t>(d_pad) * 15LL * static_cast<int64_t>(qv);
            const int64_t got4_i64 = dot_u4_q_i8_range_i64(u4_nib.data(), q_i8.data(), 0, n_chunks);
            const int32_t got4_simd = dot_u4_q_i8_simd(u4_nib.data(), q_i8.data(), d_pad);
            if (got4_i64 != exp4 || static_cast<int64_t>(got4_simd) != exp4) {
                ++mismatches;
                std::cerr << "  u4 stress mismatch D=" << d_pad << " qv=" << qv
                          << " exp=" << exp4 << " got=" << got4_simd << "\n";
            }

            const int64_t exp8 = static_cast<int64_t>(d_pad) * 255LL * static_cast<int64_t>(qv);
            const int32_t got8_simd = dot_nested8_q_i8_simd(u4_nib.data(), r4_nib.data(), q_i8.data(), d_pad);
            if (static_cast<int64_t>(got8_simd) != exp8) {
                ++mismatches;
                std::cerr << "  nested8 stress mismatch D=" << d_pad << " qv=" << qv
                          << " exp=" << exp8 << " got=" << got8_simd << "\n";
            }
        }

        // 2. Random full-range trials verifying range prefix+suffix == full == int64 ref.
        for (int t = 0; t < 24; ++t) {
            for (size_t i = 0; i < d_pad; ++i) {
                u4_raw[i] = static_cast<uint8_t>(rng() & 0x0FU);
                r4_raw[i] = static_cast<uint8_t>(rng() & 0x0FU);
                q_i8[i] = static_cast<int8_t>(static_cast<int>(rng() % 256U) - 128);
            }
            pack_u4_nibbles(u4_raw.data(), d_pad, u4_nib.data());
            pack_u4_nibbles(r4_raw.data(), d_pad, r4_nib.data());

            const int64_t ref_full = dot_u4_q_i8_range_i64(u4_nib.data(), q_i8.data(), 0, n_chunks);
            const int32_t simd_full = dot_u4_q_i8_simd(u4_nib.data(), q_i8.data(), d_pad);
            const size_t p_chunks = std::min<size_t>(4, n_chunks / 2);
            const int32_t simd_pre = dot_u4_q_i8_range_simd(u4_nib.data(), q_i8.data(), 0, p_chunks);
            const int32_t simd_suf = dot_u4_q_i8_range_simd(u4_nib.data(), q_i8.data(), p_chunks, n_chunks);
            if (static_cast<int64_t>(simd_full) != ref_full || (simd_pre + simd_suf) != simd_full) {
                ++mismatches;
            }
            int64_t ref8 = 0;
            for (size_t i = 0; i < d_pad; ++i) {
                const int64_t u8 = static_cast<int64_t>((u4_raw[i] << 4) | r4_raw[i]);
                ref8 += u8 * static_cast<int64_t>(q_i8[i]);
            }
            const int32_t simd8 = dot_nested8_q_i8_simd(u4_nib.data(), r4_nib.data(), q_i8.data(), d_pad);
            if (static_cast<int64_t>(simd8) != ref8) {
                ++mismatches;
            }
        }
    }
    check_true(mismatches == 0, "D=1024 SIMD int16 saturation stress mismatch");
    std::cout << "  PASS (0 mismatches across D_pad={512,1024,1536}, u4/u8 max stress & prefix+suffix)\n";
}

static void test_turboslice_and_elastic_parity() {
    std::cout << "[TEST 16] TurboSlice D=960 recall equivalence & elastic parity vs fixed-ef...\n";
    SyntheticConfig cfg;
    cfg.num_base = 1536;
    cfg.num_queries = 48;
    cfg.dim = 960;
    cfg.num_clusters = 16;
    cfg.cluster_spread = 1.0f;
    cfg.intra_std = 0.7f;
    cfg.anisotropy_ratio = 6.0f;
    cfg.ood_query_shift = 0.2f;
    cfg.seed = 16161U;
    const auto ds = generate_clustered_anisotropic(cfg);
    const auto gt = compute_exact_gt(ds.base, ds.queries, 10);

    HubGraphConfig hc;
    hc.R = 0;  // auto -> 48 for D_pad=1024
    hc.hub_ratio = 0.15f;
    hc.build_threads = 4;
    hc.builder = BuilderKind::PiPNN;
    hc.build_nested8 = true;
    HubGraphIndex graph;
    (void)graph.build(ds.base.data.data(), ds.base.count, cfg.dim, hc);
    check_true(graph.degree() == 48U, "Auto degree for D=960 should be 48");
    check_true(graph.hub_uses_turboslice(), "High-D hub should use TurboSlice without duplicating hub_words_");

    GraphSearchConfig gc_none;
    gc_none.k = 10; gc_none.b_q = 4; gc_none.threads = 4;
    gc_none.ef_min = 32; gc_none.ef_max = 128; gc_none.patience = 14;
    gc_none.prefilter = PrefilterMode::None;
    gc_none.adaptive_ef = false;

    GraphSearchConfig gc_ts = gc_none;
    gc_ts.prefilter = PrefilterMode::TurboSlice;
    gc_ts.slice_z = 2.2f;

    GraphSearchConfig gc_el = gc_ts;
    gc_el.adaptive_ef = true;

    std::vector<Candidate> r_none, r_ts, r_el;
    const auto m_none = graph.search_batch(ds.queries, gc_none, r_none, &gt);
    const auto m_ts = graph.search_batch(ds.queries, gc_ts, r_ts, &gt);
    const auto m_el = graph.search_batch(ds.queries, gc_el, r_el, &gt);

    // Check high-ef (ef=192) elastic recall parity <= 0.3% vs fixed-ef.
    GraphSearchConfig gc_fx192 = gc_ts;
    gc_fx192.ef_max = 192; gc_fx192.ef_min = 192; gc_fx192.adaptive_ef = false;
    GraphSearchConfig gc_el192 = gc_ts;
    gc_el192.ef_max = 192; gc_el192.ef_min = 32; gc_el192.adaptive_ef = true;
    std::vector<Candidate> r_fx192, r_el192;
    const auto m_fx192 = graph.search_batch(ds.queries, gc_fx192, r_fx192, &gt);
    const auto m_el192 = graph.search_batch(ds.queries, gc_el192, r_el192, &gt);

    std::cout << "  D=960 full4: R@10=" << std::fixed << std::setprecision(4) << m_none.recall_at_k
              << "  TurboSlice(z=2.2): R@10=" << m_ts.recall_at_k
              << " (Stage2%=" << std::setprecision(1) << m_ts.stage2_ratio_pct << "%)\n";
    std::cout << "  ef=128 fixed: R@10=" << std::setprecision(4) << m_ts.recall_at_k
              << "  elastic: R@10=" << m_el.recall_at_k
              << " (hops=" << std::setprecision(1) << m_el.avg_hops << ")\n";
    std::cout << "  ef=192 fixed: R@10=" << std::setprecision(4) << m_fx192.recall_at_k
              << "  elastic: R@10=" << m_el192.recall_at_k
              << " (hops=" << std::setprecision(1) << m_el192.avg_hops << ")\n";

    check_true(m_ts.recall_at_k >= m_none.recall_at_k - 0.01,
               "TurboSlice degraded D=960 Recall@10 by > 0.01 vs full 4-bit");
    check_true(m_el.recall_at_k >= m_ts.recall_at_k - 0.003,
               "Elastic ef=128 recall dropped > 0.3% vs fixed ef=128");
    check_true(m_el192.recall_at_k >= m_fx192.recall_at_k - 0.003,
               "Elastic ef=192 recall dropped > 0.3% vs fixed ef=192");
    std::cout << "  PASS (TurboSlice accurate + elastic within <= 0.3% of fixed-ef)\n";
}

static void test_nested8_rerank_and_determinism() {
    std::cout << "[TEST 17] Nested 4+4 (8-bit residual) reranking accuracy & determinism...\n";
    SyntheticConfig cfg;
    cfg.num_base = 2048;
    cfg.num_queries = 64;
    cfg.dim = 128;
    cfg.num_clusters = 16;
    cfg.cluster_spread = 0.8f;
    cfg.intra_std = 0.9f;
    cfg.anisotropy_ratio = 8.0f;
    cfg.ood_query_shift = 0.25f;
    cfg.seed = 17171U;
    const auto ds = generate_clustered_anisotropic(cfg);
    const auto gt = compute_exact_gt(ds.base, ds.queries, 10);

    HubGraphConfig hc;
    hc.R = 32;
    hc.hub_ratio = 0.15f;
    hc.build_threads = 4;
    hc.builder = BuilderKind::PiPNN;
    hc.build_nested8 = true;
    HubGraphIndex graph;
    (void)graph.build(ds.base.data.data(), ds.base.count, cfg.dim, hc);
    const auto mem = graph.index_memory_bytes();

    GraphSearchConfig gc;
    gc.k = 10; gc.b_q = 4; gc.ef_min = 48; gc.ef_max = 128; gc.patience = 14;
    gc.rerank_k = 0; gc.threads = 1;
    std::vector<Candidate> r4, rn1, rn2, rn4, rnr, rf;
    const auto m4 = graph.search_batch(ds.queries, gc, r4, &gt, nullptr);

    gc.rerank_k = 64;
    gc.rerank_mode = RerankMode::Auto;  // raw==nullptr -> auto selects nested8!
    gc.threads = 1; gc.reverse_order = false;
    const auto mn1 = graph.search_batch(ds.queries, gc, rn1, &gt, nullptr);
    gc.threads = 2;
    const auto mn2 = graph.search_batch(ds.queries, gc, rn2, &gt, nullptr);
    gc.threads = 4;
    const auto mn4 = graph.search_batch(ds.queries, gc, rn4, &gt, nullptr);
    gc.reverse_order = true;
    const auto mnr = graph.search_batch(ds.queries, gc, rnr, &gt, nullptr);

    gc.rerank_mode = RerankMode::Fp32;
    gc.reverse_order = false;
    const auto mf = graph.search_batch(ds.queries, gc, rf, &gt, ds.base.data.data());

    for (size_t i = 0; i < rn1.size(); ++i) {
        check_true(rn1[i].id == rn2[i].id && rn1[i].dist == rn2[i].dist, "Nested8 1T != 2T");
        check_true(rn1[i].id == rn4[i].id && rn1[i].dist == rn4[i].dist, "Nested8 1T != 4T");
        check_true(rn1[i].id == rnr[i].id && rn1[i].dist == rnr[i].dist, "Nested8 1T != rev 4T");
    }
    check_true(mn1.checksum == mn2.checksum && mn1.checksum == mn4.checksum && mn1.checksum == mnr.checksum,
               "Nested8 checksum mismatch");
    check_true(mem.nested8_bytes > 0, "Nested8 residual buffer empty");
    check_true(mn1.recall_at_k > m4.recall_at_k,
               "Nested8 reranking failed to improve Recall@10 over pure 4-bit");
    check_true(mn1.recall_at_k >= mf.recall_at_k - 0.03,
               "Nested8 recall lagged > 3% behind FP32 rerank");

    std::cout << "  pure4: R@10=" << std::fixed << std::setprecision(4) << m4.recall_at_k
              << "  nested8(auto): R@10=" << mn1.recall_at_k
              << "  fp32: R@10=" << mf.recall_at_k
              << "  n8_bytes=" << mem.nested8_bytes
              << "  1T==4T_rev=PASS\n";
    std::cout << "  PASS (Nested8 beats pure 4-bit, near FP32, bit-exact deterministic)\n";
}

static void test_pipnn_determinism_and_bstrv400_compat() {
    std::cout << "[TEST 18] PiPNN 1T==4T determinism, Vamana parity & BSTRv400/v310 round-trip...\n";
    SyntheticConfig cfg;
    cfg.num_base = 1536;
    cfg.num_queries = 48;
    cfg.dim = 128;
    cfg.num_clusters = 16;
    cfg.cluster_spread = 1.0f;
    cfg.intra_std = 0.7f;
    cfg.anisotropy_ratio = 6.0f;
    cfg.seed = 18181U;
    const auto ds = generate_clustered_anisotropic(cfg);
    const auto gt = compute_exact_gt(ds.base, ds.queries, 10);

    HubGraphConfig hc1;
    hc1.R = 32;
    hc1.L_build = 64;
    hc1.hub_ratio = 0.15f;
    hc1.builder = BuilderKind::PiPNN;
    hc1.build_nested8 = true;
    hc1.build_threads = 1;
    hc1.enable_reordering = false;  // Legacy BSTRv310 format has no ext_ids_ table

    HubGraphConfig hc4 = hc1;
    hc4.build_threads = 4;

    HubGraphConfig hcv = hc4;
    hcv.builder = BuilderKind::Vamana;

    HubGraphIndex g1, g4, gv;
    (void)g1.build(ds.base.data.data(), ds.base.count, cfg.dim, hc1);
    (void)g4.build(ds.base.data.data(), ds.base.count, cfg.dim, hc4);
    (void)gv.build(ds.base.data.data(), ds.base.count, cfg.dim, hcv);

    GraphSearchConfig gc;
    gc.k = 10; gc.b_q = 4; gc.ef_min = 32; gc.ef_max = 128; gc.patience = 14;
    gc.threads = 4; gc.rerank_k = 32; gc.rerank_mode = RerankMode::Nested8;

    std::vector<Candidate> r1, r4, rv, r_v4, r_v3;
    const auto m1 = g1.search_batch(ds.queries, gc, r1, &gt, nullptr);
    const auto m4 = g4.search_batch(ds.queries, gc, r4, &gt, nullptr);
    const auto mv = gv.search_batch(ds.queries, gc, rv, &gt, nullptr);

    check_true(m1.checksum == m4.checksum, "PiPNN 1T build != 4T build checksum");
    for (size_t i = 0; i < r1.size(); ++i) {
        check_true(r1[i].id == r4[i].id && r1[i].dist == r4[i].dist,
                   "PiPNN 1T vs 4T graph result diverged");
    }
    check_true(m4.recall_at_k >= mv.recall_at_k - 0.05,
               "PiPNN Recall@10 lagged > 5% behind Vamana");

    // BSTRv400 legacy backward-compat round-trip (with nested8).
    const std::string path_v4 = "/tmp/bitstrata_v400_test.bstr";
    g4.save_index_legacy_v400(path_v4);
    HubGraphIndex loaded_v4;
    loaded_v4.load_index(path_v4);
    std::remove(path_v4.c_str());
    check_true(loaded_v4.loaded_format_version() == HubGraphIndex::kFormatVersionV400,
               "Expected BSTRv400 version");
    check_true(loaded_v4.codec().has_nested8(), "BSTRv400 lost has_nested8");
    const auto m_v4 = loaded_v4.search_batch(ds.queries, gc, r_v4, &gt, nullptr);
    check_true(m_v4.checksum == m4.checksum, "BSTRv400 round-trip checksum mismatch");

    // Legacy BSTRv310 backward-compatible load (has_nested8 == false).
    const std::string path_v3 = "/tmp/bitstrata_v310_legacy_test.bstr";
    g4.save_index_legacy_v310(path_v3);
    HubGraphIndex loaded_v3;
    loaded_v3.load_index(path_v3);
    std::remove(path_v3.c_str());
    check_true(loaded_v3.loaded_format_version() == HubGraphIndex::kFormatVersionV310,
               "Expected BSTRv310 version");
    check_true(!loaded_v3.codec().has_nested8(), "BSTRv310 unexpectedly set has_nested8=true");
    gc.rerank_k = 0; gc.rerank_mode = RerankMode::None;
    const auto m_v3 = loaded_v3.search_batch(ds.queries, gc, r_v3, &gt, nullptr);
    const auto m4_r0 = g4.search_batch(ds.queries, gc, r4, &gt, nullptr);
    check_true(m_v3.checksum == m4_r0.checksum, "BSTRv310 backward-compat checksum mismatch");

    std::cout << "  PiPNN 1T==4T checksum=0x" << std::hex << m4.checksum << std::dec
              << "  PiPNN R@10=" << std::fixed << std::setprecision(4) << m4.recall_at_k
              << "  Vamana R@10=" << mv.recall_at_k
              << "  BSTRv400=PASS  BSTRv310=PASS\n";
    std::cout << "  PASS (PiPNN deterministic + Vamana parity + BSTRv400/BSTRv310 verified)\n";
}

static void test_streaming_pipnn_and_c_api() {
    std::cout << "[TEST 19] Streaming bounded PiPNN (1T==4T) & C-ABI round-trip...\n";
    SyntheticConfig cfg;
    cfg.num_base = 2048;
    cfg.num_queries = 48;
    cfg.dim = 128;
    cfg.num_clusters = 16;
    cfg.cluster_spread = 1.0f;
    cfg.intra_std = 0.65f;
    cfg.anisotropy_ratio = 5.0f;
    cfg.seed = 19191U;
    const auto ds = generate_clustered_anisotropic(cfg);
    const auto gt = compute_exact_gt(ds.base, ds.queries, 10);

    // 1. Validate streaming bounded PiPNN build determinism via C-ABI (1T build == 4T build).
    const char* simd = bs_active_simd();
    check_true(simd != nullptr && simd[0] != '\0', "bs_active_simd returned null/empty");

    // Verify invalid argument error handling without throwing across C boundary.
    bs_index_t* bad = bs_create(0, 0, "pipnn", "auto", 4, 2.2f);
    check_true(bad == nullptr && bs_last_error()[0] != '\0', "bs_create(dim=0) should fail");

    bs_index_t* idx1 = bs_create(static_cast<int>(cfg.dim), 0, "pipnn", "auto", 4, 2.2f);
    bs_index_t* idx4 = bs_create(static_cast<int>(cfg.dim), 0, "pipnn", "auto", 4, 2.2f);
    check_true(idx1 != nullptr && idx4 != nullptr, "bs_create failed");

    check_true(bs_fit(idx1, ds.base.data.data(), ds.base.count, 1) == 0, bs_last_error());
    check_true(bs_fit(idx4, ds.base.data.data(), ds.base.count, 4) == 0, bs_last_error());

    const uint32_t k = 10;
    const size_t total = cfg.num_queries * k;
    std::vector<uint32_t> ids1(total), ids4(total), ids_n8_1(total), ids_n8_4(total), ids_ld(total), ids_lfp(total);
    std::vector<float> d1(total), d4(total), dn8_1(total), dn8_4(total), dld(total), dlfp(total);

    check_true(bs_search(idx1, ds.queries.data.data(), cfg.num_queries, static_cast<int>(k),
                         128, 32, "auto", 1, 1, ids1.data(), d1.data()) == 0, bs_last_error());
    check_true(bs_search(idx4, ds.queries.data.data(), cfg.num_queries, static_cast<int>(k),
                         128, 32, "auto", 1, 4, ids4.data(), d4.data()) == 0, bs_last_error());

    for (size_t i = 0; i < total; ++i) {
        check_true(ids1[i] == ids4[i] && d1[i] == d4[i],
                   "Streaming PiPNN C-ABI 1T != 4T result mismatch");
    }

    // 2. bs_drop_raw -> auto switches to Nested 4+4 with 1T == 4T determinism.
    check_true(bs_drop_raw(idx4) == 0, bs_last_error());
    check_true(bs_search(idx4, ds.queries.data.data(), cfg.num_queries, static_cast<int>(k),
                         128, 32, "auto", 1, 1, ids_n8_1.data(), dn8_1.data()) == 0, bs_last_error());
    check_true(bs_search(idx4, ds.queries.data.data(), cfg.num_queries, static_cast<int>(k),
                         128, 32, "auto", 1, 4, ids_n8_4.data(), dn8_4.data()) == 0, bs_last_error());
    for (size_t i = 0; i < total; ++i) {
        check_true(ids_n8_1[i] == ids_n8_4[i] && dn8_1[i] == dn8_4[i],
                   "C-ABI Nested8 1T != 4T mismatch");
    }

    // Compute recalls vs exact ground truth.
    auto compute_recall = [&](const std::vector<uint32_t>& got) -> double {
        size_t hits = 0;
        for (size_t q = 0; q < cfg.num_queries; ++q) {
            for (size_t j = 0; j < k; ++j) {
                const int32_t gid = static_cast<int32_t>(got[q * k + j]);
                for (size_t g = 0; g < k; ++g) {
                    if (gt.row(q)[g] == gid) {
                        ++hits;
                        break;
                    }
                }
            }
        }
        return static_cast<double>(hits) / static_cast<double>(cfg.num_queries * k);
    };

    const double r_fp32 = compute_recall(ids4);
    const double r_n8 = compute_recall(ids_n8_4);
    check_true(r_fp32 >= 0.95, "C-ABI FP32 recall < 0.95");
    check_true(r_n8 >= 0.90, "C-ABI Nested8 recall < 0.90");

    // 3. bs_save / bs_load round-trip (without and with optional_xb).
    const std::string tmp_path = "/tmp/bitstrata_v41_capi_test.bstr";
    check_true(bs_save(idx4, tmp_path.c_str()) == 0, bs_last_error());

    bs_index_t* loaded_n8 = bs_create(static_cast<int>(cfg.dim), 0, "pipnn", "auto", 4, 2.2f);
    check_true(bs_load(loaded_n8, tmp_path.c_str(), nullptr, 0) == 0, bs_last_error());
    check_true(bs_search(loaded_n8, ds.queries.data.data(), cfg.num_queries, static_cast<int>(k),
                         128, 32, "auto", 1, 4, ids_ld.data(), dld.data()) == 0, bs_last_error());
    for (size_t i = 0; i < total; ++i) {
        check_true(ids_ld[i] == ids_n8_4[i] && dld[i] == dn8_4[i],
                   "C-ABI bs_load(nested8) mismatch");
    }

    bs_index_t* loaded_fp = bs_create(static_cast<int>(cfg.dim), 0, "pipnn", "auto", 4, 2.2f);
    check_true(bs_load(loaded_fp, tmp_path.c_str(), ds.base.data.data(), ds.base.count) == 0, bs_last_error());
    check_true(bs_search(loaded_fp, ds.queries.data.data(), cfg.num_queries, static_cast<int>(k),
                         128, 32, "auto", 1, 4, ids_lfp.data(), dlfp.data()) == 0, bs_last_error());
    for (size_t i = 0; i < total; ++i) {
        check_true(ids_lfp[i] == ids4[i] && dlfp[i] == d4[i],
                   "C-ABI bs_load(fp32) mismatch");
    }
    std::remove(tmp_path.c_str());

    bs_destroy(loaded_fp);
    bs_destroy(loaded_n8);
    bs_destroy(idx4);
    bs_destroy(idx1);

    std::cout << "  simd=" << simd
              << "  fp32 R@10=" << std::fixed << std::setprecision(4) << r_fp32
              << "  nested8 R@10=" << r_n8
              << "  1T==4T=PASS  save/load=PASS\n";
    std::cout << "  PASS (Streaming PiPNN deterministic + full C-ABI lifecycle verified)\n";
}

static void test_degenerate_data_stress() {
    std::cout << "[TEST 20] Degenerate data stress (zeros, duplicates, extremes, NaN/Inf reject)...\n";
    constexpr size_t N = 96;
    constexpr size_t D = 128;
    constexpr size_t Q = 16;

    // 1. All-zero vectors & queries.
    std::vector<float> zeros(N * D, 0.0f);
    std::vector<float> qzeros(Q * D, 0.0f);
    HubGraphConfig hc;
    hc.R = 16;
    hc.builder = BuilderKind::PiPNN;
    hc.build_nested8 = true;
    hc.build_threads = 4;

    HubGraphIndex g_zero;
    (void)g_zero.build(zeros.data(), N, D, hc);
    VectorSetF32 qz_set{Q, D, qzeros};
    GraphSearchConfig gc;
    gc.k = 10; gc.ef_min = 32; gc.ef_max = 64; gc.threads = 4; gc.rerank_k = 32;
    std::vector<Candidate> r1, r4;
    gc.threads = 1;
    const auto mz1 = g_zero.search_batch(qz_set, gc, r1, nullptr, zeros.data());
    gc.threads = 4;
    const auto mz4 = g_zero.search_batch(qz_set, gc, r4, nullptr, zeros.data());
    check_true(mz1.checksum == mz4.checksum, "All-zero 1T != 4T determinism failed");
    for (const auto& c : r4) {
        check_true(std::isfinite(c.dist), "All-zero search produced NaN/Inf distance");
        check_true(c.id < N, "All-zero search produced out-of-range ID");
    }

    // 2. 100% identical duplicate non-zero vectors (leader collapse stress for PiPNN).
    std::vector<float> dups(N * D, 0.0f);
    for (size_t i = 0; i < N; ++i) {
        for (size_t d = 0; d < D; ++d) {
            dups[i * D + d] = std::sin(static_cast<float>(d + 1) * 0.13f);
        }
    }
    std::vector<float> qdup(dups.begin(), dups.begin() + static_cast<std::ptrdiff_t>(Q * D));
    HubGraphIndex g_dup;
    (void)g_dup.build(dups.data(), N, D, hc);
    VectorSetF32 qd_set{Q, D, qdup};
    std::vector<Candidate> rd;
    (void)g_dup.search_batch(qd_set, gc, rd, nullptr, nullptr);
    for (const auto& c : rd) {
        check_true(std::isfinite(c.dist), "Duplicate-vector search produced NaN/Inf distance");
        check_true(c.id < N, "Duplicate-vector search produced out-of-range ID");
    }

    // 3. Extreme magnitudes (1e12 and 1e-12) without NaN/Inf or overflow.
    std::mt19937 rng(20202U);
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    std::vector<float> big(N * D), qbig(Q * D), tiny(N * D), qtiny(Q * D);
    for (size_t i = 0; i < N * D; ++i) {
        const float v = gauss(rng);
        big[i] = v * 1e12f;
        tiny[i] = v * 1e-12f;
    }
    for (size_t i = 0; i < Q * D; ++i) {
        const float v = gauss(rng);
        qbig[i] = v * 1e12f;
        qtiny[i] = v * 1e-12f;
    }
    HubGraphIndex g_big, g_tiny;
    (void)g_big.build(big.data(), N, D, hc);
    (void)g_tiny.build(tiny.data(), N, D, hc);
    std::vector<Candidate> rb, rt;
    (void)g_big.search_batch(VectorSetF32{Q, D, qbig}, gc, rb, nullptr, nullptr);
    (void)g_tiny.search_batch(VectorSetF32{Q, D, qtiny}, gc, rt, nullptr, nullptr);
    for (const auto& c : rb) {
        check_true(std::isfinite(c.dist), "1e12 search produced non-finite dist");
    }
    for (const auto& c : rt) {
        check_true(std::isfinite(c.dist), "1e-12 search produced non-finite dist");
    }

    // 4. NaN / Inf rejection at build() and C-ABI boundaries.
    std::vector<float> poisoned = dups;
    poisoned[7] = std::numeric_limits<float>::quiet_NaN();
    bool threw_nan = false;
    try {
        HubGraphIndex bad;
        (void)bad.build(poisoned.data(), N, D, hc);
    } catch (const std::invalid_argument&) {
        threw_nan = true;
    }
    check_true(threw_nan, "HubGraphIndex::build did not reject NaN");

    poisoned[7] = std::numeric_limits<float>::infinity();
    bool threw_inf = false;
    try {
        HubGraphIndex bad;
        (void)bad.build(poisoned.data(), N, D, hc);
    } catch (const std::invalid_argument&) {
        threw_inf = true;
    }
    check_true(threw_inf, "HubGraphIndex::build did not reject Inf");

    std::cout << "  PASS (zeros, 100% duplicates, 1e12/1e-12, NaN/Inf reject all verified)\n";
}

static void test_weird_dims_and_tiny_graphs() {
    std::cout << "[TEST 21] Weird dimensions & tiny graphs (pipnn + vamana, k>N, ef<k)...\n";
    const std::vector<size_t> dims = {1, 3, 7, 63, 65, 127, 257, 513};
    const std::vector<size_t> sizes = {1, 2, 5, 32};
    std::mt19937 rng(21212U);
    std::normal_distribution<float> gauss(0.0f, 1.0f);

    for (size_t d : dims) {
        for (size_t n : sizes) {
            std::vector<float> xb(n * d);
            std::vector<float> xq(4 * d);
            for (float& v : xb) v = gauss(rng);
            for (float& v : xq) v = gauss(rng);
            VectorSetF32 qset{4, d, xq};

            for (BuilderKind bk : {BuilderKind::PiPNN, BuilderKind::Vamana}) {
                HubGraphConfig hc;
                hc.R = 8;
                hc.L_build = 0;  // Stress L_build == 0 guard on Vamana!
                hc.builder = bk;
                hc.build_nested8 = true;
                hc.build_threads = 2;

                HubGraphIndex g;
                (void)g.build(xb.data(), n, d, hc);

                // k=10 > n for n in {1,2,5}, and ef=2 < k!
                GraphSearchConfig gc;
                gc.k = 10;
                gc.ef_min = 2;
                gc.ef_max = 2;
                gc.rerank_k = 16;
                gc.rerank_mode = RerankMode::Auto;  // Nested8 path (raw == nullptr)
                gc.threads = 2;

                std::vector<Candidate> out;
                (void)g.search_batch(qset, gc, out, nullptr, nullptr);
                for (size_t qi = 0; qi < 4; ++qi) {
                    const size_t max_valid = std::min<size_t>(n, 10);
                    bool saw_sentinel = false;
                    size_t valid_count = 0;
                    uint64_t seen_mask = 0;
                    for (size_t j = 0; j < 10; ++j) {
                        const Candidate& c = out[qi * 10 + j];
                        if (c.id == std::numeric_limits<uint32_t>::max()) {
                            saw_sentinel = true;
                            check_true(!std::isfinite(c.dist),
                                       "Weird dim/tiny graph sentinel must have +inf dist");
                        } else {
                            check_true(!saw_sentinel,
                                       "Weird dim/tiny graph valid slot appeared after sentinel");
                            check_true(c.id < n && std::isfinite(c.dist),
                                       "Weird dim/tiny graph valid slot invalid");
                            const uint64_t bit = uint64_t{1} << c.id;
                            check_true((seen_mask & bit) == 0,
                                       "Weird dim/tiny graph duplicate ID in top-k");
                            seen_mask |= bit;
                            ++valid_count;
                        }
                    }
                    check_true(valid_count >= 1 && valid_count <= max_valid,
                               "Weird dim/tiny graph invalid valid_count");
                    if (n == 1 || bk == BuilderKind::PiPNN) {
                        check_true(valid_count == max_valid,
                                   "Weird dim/tiny graph expected full reachable top-k");
                    }
                }
            }
        }
    }
    std::cout << "  PASS (64 weird-dim x tiny-N x builder configs verified, k>N & ef<k safe)\n";
}

static void test_corrupt_bstr_fuzzing() {
    std::cout << "[TEST 22] Adversarial .bstr corruption & fuzzing...\n";
    SyntheticConfig cfg;
    cfg.num_base = 128;
    cfg.num_queries = 8;
    cfg.dim = 64;
    cfg.num_clusters = 4;
    cfg.seed = 22222U;
    const auto ds = generate_clustered_anisotropic(cfg);

    HubGraphConfig hc;
    hc.R = 16;
    hc.hub_ratio = 0.2f;
    hc.builder = BuilderKind::PiPNN;
    hc.build_nested8 = true;
    hc.build_threads = 2;
    HubGraphIndex g;
    (void)g.build(ds.base.data.data(), ds.base.count, cfg.dim, hc);

    const std::string valid_path = "/tmp/bitstrata_fuzz_valid.bstr";
    const std::string bad_path = "/tmp/bitstrata_fuzz_bad.bstr";
    g.save_index(valid_path);

    std::vector<uint8_t> good_bytes;
    {
        std::ifstream ifs(valid_path, std::ios::binary | std::ios::ate);
        const auto sz = static_cast<size_t>(ifs.tellg());
        ifs.seekg(0, std::ios::beg);
        good_bytes.resize(sz);
        ifs.read(reinterpret_cast<char*>(good_bytes.data()), static_cast<std::streamsize>(sz));
    }

    auto expect_reject = [&](const std::vector<uint8_t>& buf, const char* label) {
        {
            std::ofstream ofs(bad_path, std::ios::binary | std::ios::trunc);
            if (!buf.empty()) {
                ofs.write(reinterpret_cast<const char*>(buf.data()),
                          static_cast<std::streamsize>(buf.size()));
            }
        }
        bool threw = false;
        try {
            HubGraphIndex loaded;
            loaded.load_index(bad_path);
        } catch (const std::exception&) {
            threw = true;
        }
        check_true(threw, label);
    };

    // 1. Empty & truncated files.
    expect_reject({}, "Empty .bstr not rejected");
    expect_reject(std::vector<uint8_t>(good_bytes.begin(), good_bytes.begin() + 4), "4-byte .bstr not rejected");
    expect_reject(std::vector<uint8_t>(good_bytes.begin(), good_bytes.begin() + 40), "40-byte .bstr not rejected");
    expect_reject(std::vector<uint8_t>(good_bytes.begin(), good_bytes.end() - 16), "Truncated tail .bstr not rejected");

    // 2. Bad magic.
    {
        auto b = good_bytes;
        b[0] = 'X';
        expect_reject(b, "Bad magic .bstr not rejected");
    }
    // 3. Huge overflow header N (offset 8 + 40 = 48).
    {
        auto b = good_bytes;
        const uint64_t huge_n = 1000000000000000ULL;
        std::memcpy(b.data() + 48, &huge_n, sizeof(huge_n));
        expect_reject(b, "Huge overflow N header not rejected");
    }
    // 4. Out-of-bounds medoid ep_ (offset 8 + 12 = 20).
    {
        auto b = good_bytes;
        const uint32_t bad_ep = 999999U;
        std::memcpy(b.data() + 20, &bad_ep, sizeof(bad_ep));
        expect_reject(b, "Out-of-bounds medoid not rejected");
    }
    // 5. Corrupt LEB128 CSR bytes (locate CSR arena by scanning header of CompressedCSR).
    // Verify corrupting fvecs negative/empty file also fails cleanly.
    const std::string bad_fvecs = "/tmp/bitstrata_bad.fvecs";
    {
        std::ofstream ofs(bad_fvecs, std::ios::binary | std::ios::trunc);
        const int32_t bad_dim = 0x7FFFFFF0;
        ofs.write(reinterpret_cast<const char*>(&bad_dim), sizeof(bad_dim));
    }
    bool fvecs_threw = false;
    try {
        (void)load_fvecs(bad_fvecs);
    } catch (const std::exception&) {
        fvecs_threw = true;
    }
    check_true(fvecs_threw, "Overflow fvecs dim header not rejected");
    std::remove(bad_fvecs.c_str());

    // 6. Verify C-ABI bs_load preserves previous valid index on corrupt file.
    bs_index_t* holder = bs_create(64, 0, "pipnn", "auto", 4, 2.2f);
    check_true(bs_load(holder, valid_path.c_str(), nullptr, 0) == 0, bs_last_error());
    {
        auto b = good_bytes;
        b[0] = 'Z';
        std::ofstream ofs(bad_path, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(b.data()), static_cast<std::streamsize>(b.size()));
    }
    check_true(bs_load(holder, bad_path.c_str(), nullptr, 0) != 0,
               "bs_load should fail on corrupt magic");
    std::vector<uint32_t> ids(4 * 5);
    std::vector<float> dists(4 * 5);
    check_true(bs_search(holder, ds.queries.data.data(), 4, 5, 32, 0, "none", 1, 1,
                         ids.data(), dists.data()) == 0,
               "Previous valid index corrupted after failed bs_load");
    bs_destroy(holder);

    // 7. Corrupt csr neighbor ID directly via raw CompressedCSR stream.
    {
        std::vector<std::vector<uint32_t>> adj(16);
        adj[0] = {1, 2, 3};
        CompressedCSR csr;
        csr.build(adj);
        std::string csr_path = "/tmp/bitstrata_bad_csr.bin";
        {
            std::ofstream ofs(csr_path, std::ios::binary | std::ios::trunc);
            csr.write_binary(ofs);
        }
        std::vector<uint8_t> cbuf;
        {
            std::ifstream ifs(csr_path, std::ios::binary | std::ios::ate);
            const auto sz = static_cast<size_t>(ifs.tellg());
            ifs.seekg(0, std::ios::beg);
            cbuf.resize(sz);
            ifs.read(reinterpret_cast<char*>(cbuf.data()), static_cast<std::streamsize>(sz));
        }
        // Last 3 bytes are varints {1, 1, 1}; set first to 0x7F (127 >= 16)!
        cbuf[cbuf.size() - 3] = 0x7FU;
        {
            std::ofstream ofs(csr_path, std::ios::binary | std::ios::trunc);
            ofs.write(reinterpret_cast<const char*>(cbuf.data()), static_cast<std::streamsize>(cbuf.size()));
        }
        bool csr_threw = false;
        try {
            std::ifstream ifs(csr_path, std::ios::binary);
            CompressedCSR bad_csr;
            bad_csr.read_binary(ifs, cbuf.size(), 16);
        } catch (const std::exception&) {
            csr_threw = true;
        }
        check_true(csr_threw, "Out-of-range CSR neighbor ID not rejected");

        // Unterminated LEB128 varint (MSB set on final byte).
        cbuf[cbuf.size() - 1] = 0x81U;
        {
            std::ofstream ofs(csr_path, std::ios::binary | std::ios::trunc);
            ofs.write(reinterpret_cast<const char*>(cbuf.data()), static_cast<std::streamsize>(cbuf.size()));
        }
        bool leb_threw = false;
        try {
            std::ifstream ifs(csr_path, std::ios::binary);
            CompressedCSR bad_csr;
            bad_csr.read_binary(ifs, cbuf.size(), 16);
        } catch (const std::exception&) {
            leb_threw = true;
        }
        check_true(leb_threw, "Unterminated LEB128 varint not rejected");
        std::remove(csr_path.c_str());
    }

    std::remove(valid_path.c_str());
    std::remove(bad_path.c_str());
    std::cout << "  PASS (truncation, bad magic, overflow N/medoid/fvecs, bad CSR ID & LEB128 rejected)\n";
}

static void test_l1_visited_wraparound_and_high_ef() {
    std::cout << "[TEST 23] L1VisitedSet >70k reset wraparound & high-ef stress...\n";
    constexpr size_t N = 12000;
    L1VisitedSet vis;
    vis.init(N);

    // 70,000 resets with forced overflow past uint16_t wraparound boundary (65,535 -> 0).
    for (uint32_t iter = 0; iter < 70000U; ++iter) {
        vis.reset();
        const uint32_t probe = (iter * 37U) % static_cast<uint32_t>(N);
        check_true(!vis.test_and_set(probe), "Stale hit detected after reset()");
        check_true(vis.test_and_set(probe), "Duplicate hit missed within same query");
        if ((iter % 17500U) == 0U) {
            for (uint32_t id = 0; id < 6300U; ++id) {
                (void)vis.test_and_set(id);
            }
            check_true(vis.is_overflowed(), "Expected L1VisitedSet overflow past 6144");
            check_true(vis.test_and_set(probe % 6300U), "Overflowed set lost entry");
            check_true(!vis.test_and_set(9999U), "Overflowed set falsely marked unseen ID");
        }
    }

    // Also stress graph search with ef=2048 (clamped safely to kMaxEf=512).
    SyntheticConfig cfg;
    cfg.num_base = 640;
    cfg.num_queries = 16;
    cfg.dim = 128;
    cfg.num_clusters = 8;
    cfg.seed = 23232U;
    const auto ds = generate_clustered_anisotropic(cfg);
    HubGraphIndex g;
    HubGraphConfig hc;
    hc.R = 32;
    hc.builder = BuilderKind::PiPNN;
    hc.build_threads = 2;
    (void)g.build(ds.base.data.data(), ds.base.count, cfg.dim, hc);

    GraphSearchConfig gc;
    gc.k = 10;
    gc.ef_min = 512;
    gc.ef_max = 2048;
    gc.threads = 2;
    std::vector<Candidate> out;
    (void)g.search_batch(ds.queries, gc, out, nullptr, ds.base.data.data());
    for (const auto& c : out) {
        check_true(c.id < cfg.num_base && std::isfinite(c.dist), "High-ef search output invalid");
    }
    std::cout << "  PASS (70,000 resets, overflow transitions, and ef=2048 clamp verified)\n";
}

static void test_c_api_hostile_lifecycle_abuse() {
    std::cout << "[TEST 24] C-ABI hostile lifecycle abuse (nulls, double-fit, double-drop, bad args)...\n";
    // Null destroys and invalid create calls.
    bs_destroy(nullptr);
    check_true(bs_create(0, 0, "pipnn", "auto", 4, 2.2f) == nullptr, "dim=0 accepted");
    check_true(bs_create(-4, 0, "pipnn", "auto", 4, 2.2f) == nullptr, "dim<0 accepted");
    check_true(bs_create(128, -1, "pipnn", "auto", 4, 2.2f) == nullptr, "degree<0 accepted");
    check_true(bs_create(128, 65, "pipnn", "auto", 4, 2.2f) == nullptr, "degree>64 accepted");
    check_true(bs_create(128, 0, "bogus", "auto", 4, 2.2f) == nullptr, "bad builder accepted");
    check_true(bs_create(128, 0, "pipnn", "bogus", 4, 2.2f) == nullptr, "bad prefilter accepted");
    check_true(bs_create(128, 0, "pipnn", "auto", 3, 2.2f) == nullptr, "bq=3 accepted");
    check_true(bs_create(128, 0, "pipnn", "auto", 4, std::numeric_limits<float>::quiet_NaN()) == nullptr,
               "NaN slice_z accepted");
    check_true(bs_create(128, 0, "pipnn", "auto", 4, -1.0f) == nullptr, "negative slice_z accepted");

    // Null calls on remaining API.
    check_true(bs_fit(nullptr, nullptr, 0, 1) != 0, "bs_fit(nullptr) accepted");
    check_true(bs_search(nullptr, nullptr, 1, 10, 32, 0, "auto", 1, 1, nullptr, nullptr) != 0,
               "bs_search(nullptr) accepted");
    check_true(bs_drop_raw(nullptr) != 0, "bs_drop_raw(nullptr) accepted");
    check_true(bs_save(nullptr, "/tmp/never.bstr") != 0, "bs_save(nullptr) accepted");
    check_true(bs_load(nullptr, "/tmp/never.bstr", nullptr, 0) != 0, "bs_load(nullptr) accepted");

    bs_index_t* idx = bs_create(64, 0, "pipnn", "auto", 4, 2.2f);
    check_true(idx != nullptr, bs_last_error());

    // Search & save before fit must fail cleanly.
    std::vector<float> xb(32 * 64, 0.25f);
    std::vector<float> xq(4 * 64, 0.25f);
    std::vector<uint32_t> ids(4 * 5);
    std::vector<float> dists(4 * 5);
    check_true(bs_search(idx, xq.data(), 4, 5, 32, 0, "auto", 1, 1, ids.data(), dists.data()) != 0,
               "search before fit accepted");
    check_true(bs_save(idx, "/tmp/never_fit.bstr") != 0, "save before fit accepted");

    // Fit twice (must cleanly replace state with 0 leaks).
    check_true(bs_fit(idx, xb.data(), 32, -1) != 0, "negative threads accepted in bs_fit");
    check_true(bs_fit(idx, xb.data(), 32, 2) == 0, bs_last_error());
    xb[0] = 1.5f;
    check_true(bs_fit(idx, xb.data(), 32, 2) == 0, bs_last_error());

    // Failing re-fit with NaN must fail cleanly AND keep previous index searchable!
    std::vector<float> bad_xb = xb;
    bad_xb[3] = std::numeric_limits<float>::quiet_NaN();
    check_true(bs_fit(idx, bad_xb.data(), 32, 1) != 0, "NaN bs_fit accepted");

    // Invalid search params.
    check_true(bs_search(idx, xq.data(), 4, 0, 32, 0, "auto", 1, 1, ids.data(), dists.data()) != 0, "k=0 accepted");
    check_true(bs_search(idx, xq.data(), 4, 5, 0, 0, "auto", 1, 1, ids.data(), dists.data()) != 0, "ef=0 accepted");
    check_true(bs_search(idx, xq.data(), 4, 5, 32, 0, "bogus", 1, 1, ids.data(), dists.data()) != 0, "bad rerank accepted");
    check_true(bs_search(idx, xq.data(), 4, 5, 32, 0, "auto", 1, -2, ids.data(), dists.data()) != 0, "threads<0 accepted");
    check_true(bs_search(idx, nullptr, 0, 5, 32, 0, "auto", 1, 1, nullptr, nullptr) == 0, "nq=0 should succeed");

    std::vector<float> bad_xq = xq;
    bad_xq[1] = std::numeric_limits<float>::infinity();
    check_true(bs_search(idx, bad_xq.data(), 4, 5, 32, 0, "auto", 1, 1, ids.data(), dists.data()) != 0,
               "Inf query accepted");

    // Double drop_raw is idempotent.
    check_true(bs_drop_raw(idx) == 0, bs_last_error());
    check_true(bs_drop_raw(idx) == 0, bs_last_error());

    // Save, then test bs_load with mismatched optional_n / null-pair violations.
    const std::string p = "/tmp/bitstrata_v42_lifecycle.bstr";
    check_true(bs_save(idx, p.c_str()) == 0, bs_last_error());
    check_true(bs_load(idx, p.c_str(), xb.data(), 0) != 0, "optional_xb with n=0 accepted");
    check_true(bs_load(idx, p.c_str(), nullptr, 32) != 0, "null optional_xb with n=32 accepted");
    check_true(bs_load(idx, p.c_str(), xb.data(), 16) != 0, "mismatched optional_n accepted");
    check_true(bs_search(idx, xq.data(), 4, 5, 32, 0, "auto", 1, 2, ids.data(), dists.data()) == 0,
               "search after double drop_raw failed");
    std::remove(p.c_str());

    bs_destroy(idx);
    std::cout << "  PASS (all hostile C-ABI lifecycle & boundary abuse cases cleanly rejected)\n";
}

// Local exact metric GT helper for v5.0 verification tests.
static std::vector<std::vector<uint32_t>> compute_metric_gt_local(
    const float* xb, size_t n, const float* xq, size_t nq, size_t d,
    size_t k, Metric metric, const uint64_t* allowed_bitset = nullptr,
    size_t bitset_words = 0, const std::vector<uint8_t>* alive = nullptr) {
    std::vector<std::vector<uint32_t>> gt(nq);
    std::vector<float> q_norm(d, 0.0f);
    for (size_t qi = 0; qi < nq; ++qi) {
        const float* q = xq + qi * d;
        float q_is_zero = 0.0f;
        if (metric == Metric::Cosine) {
            const float norm = compute_vec_norm(q, d);
            if (!std::isfinite(norm) || norm < 1e-12f) {
                std::fill(q_norm.begin(), q_norm.end(), 0.0f);
                q_is_zero = 1.0f;
            } else {
                const float inv = 1.0f / norm;
                for (size_t j = 0; j < d; ++j) q_norm[j] = q[j] * inv;
            }
        }
        std::vector<std::pair<float, uint32_t>> scored;
        scored.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            if (alive != nullptr && !(*alive)[i]) continue;
            if (allowed_bitset != nullptr) {
                const size_t w = i >> 6;
                if (w >= bitset_words || ((allowed_bitset[w] >> (i & 63U)) & 1ULL) == 0ULL) {
                    continue;
                }
            }
            const float dist = exact_metric_dist_from_raw(
                q, (metric == Metric::Cosine) ? q_norm.data() : q,
                q_is_zero, xb + i * d, d, metric);
            scored.emplace_back(dist, static_cast<uint32_t>(i));
        }
        std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first < b.first;
            return a.second < b.second;
        });
        const size_t take = std::min(k, scored.size());
        gt[qi].resize(take);
        for (size_t j = 0; j < take; ++j) {
            gt[qi][j] = scored[j].second;
        }
    }
    return gt;
}

static double compute_recall_vs_vec_gt(const std::vector<Candidate>& got,
                                       const std::vector<std::vector<uint32_t>>& gt,
                                       size_t k) {
    size_t hits = 0;
    size_t denom = 0;
    for (size_t qi = 0; qi < gt.size(); ++qi) {
        const auto& row = gt[qi];
        denom += row.size();
        for (size_t j = 0; j < k; ++j) {
            const uint32_t id = got[qi * k + j].id;
            if (id == std::numeric_limits<uint32_t>::max()) continue;
            for (uint32_t g : row) {
                if (id == g) {
                    ++hits;
                    break;
                }
            }
        }
    }
    return (denom > 0) ? (static_cast<double>(hits) / static_cast<double>(denom)) : 1.0;
}

static void test_native_cosine_metric() {
    std::cout << "[TEST 25] Native Cosine metric (varied norms + zero-vector NaN guard)...\n";
    constexpr size_t N = 1536;
    constexpr size_t D = 128;
    constexpr size_t Q = 48;
    constexpr size_t K = 10;

    SyntheticConfig sc;
    sc.num_base = N;
    sc.num_queries = Q;
    sc.dim = D;
    sc.num_clusters = 16;
    sc.cluster_spread = 1.2f;
    sc.intra_std = 0.4f;
    sc.anisotropy_ratio = 4.0f;
    sc.seed = 25251U;
    auto ds = generate_clustered_anisotropic(sc);

    // Rescale vectors aggressively (0.05x .. 20.0x) so raw L2 != Cosine!
    std::mt19937 rng(25252U);
    std::uniform_real_distribution<float> scale_dist(0.05f, 20.0f);
    for (size_t i = 0; i < N; ++i) {
        const float s = scale_dist(rng);
        for (size_t d = 0; d < D; ++d) ds.base.data[i * D + d] *= s;
    }
    for (size_t i = 0; i < Q; ++i) {
        const float s = scale_dist(rng);
        for (size_t d = 0; d < D; ++d) ds.queries.data[i * D + d] *= s;
    }
    // Inject exact zero vectors in DB and query to test zero-norm safety.
    std::fill_n(ds.base.data.data() + 7 * D, D, 0.0f);
    std::fill_n(ds.queries.data.data() + 0 * D, D, 0.0f);

    const auto gt = compute_metric_gt_local(
        ds.base.data.data(), N, ds.queries.data.data(), Q, D, K, Metric::Cosine);

    HubGraphConfig hc;
    hc.R = 32;
    hc.L_build = 80;
    hc.builder = BuilderKind::PiPNN;
    hc.metric = Metric::Cosine;
    hc.build_nested8 = true;
    hc.build_threads = 4;

    HubGraphIndex g;
    (void)g.build(ds.base.data.data(), N, D, hc);
    check_true(g.metric() == Metric::Cosine, "Index lost Metric::Cosine");

    GraphSearchConfig gc;
    gc.k = K; gc.ef_min = 64; gc.ef_max = 128; gc.patience = 24;
    gc.rerank_k = 32; gc.rerank_mode = RerankMode::Fp32; gc.adaptive_ef = false; gc.threads = 4;

    std::vector<Candidate> r1(Q * K), r4(Q * K);
    gc.threads = 1;
    g.search_batch_raw(ds.queries.data.data(), Q, gc, r1.data(), ds.base.data.data());
    gc.threads = 4;
    g.search_batch_raw(ds.queries.data.data(), Q, gc, r4.data(), ds.base.data.data());

    for (size_t i = 0; i < Q * K; ++i) {
        check_true(r1[i].id == r4[i].id && r1[i].dist == r4[i].dist, "Cosine 1T != 4T");
        check_true(std::isfinite(r4[i].dist), "Cosine produced non-finite distance");
        check_true(r4[i].dist >= -1e-5f && r4[i].dist <= 2.0f + 1e-5f,
                   "Cosine distance outside [0, 2]");
    }
    const double recall = compute_recall_vs_vec_gt(r4, gt, K);
    check_true(recall >= 0.95, "Cosine R@10 < 0.95");

    std::cout << "  Cosine R@10=" << std::fixed << std::setprecision(4) << recall
              << "  zero-vec-guard=PASS  1T==4T=PASS\n";
    std::cout << "  PASS (Native Cosine verified)\n";
}

static void test_native_ip_mips_metric() {
    std::cout << "[TEST 26] Native IP/MIPS metric (norm-preserving 1D augmentation)...\n";
    constexpr size_t N = 1536;
    constexpr size_t D = 128;
    constexpr size_t Q = 48;
    constexpr size_t K = 10;

    SyntheticConfig sc;
    sc.num_base = N;
    sc.num_queries = Q;
    sc.dim = D;
    sc.num_clusters = 16;
    sc.cluster_spread = 1.2f;
    sc.intra_std = 0.45f;
    sc.anisotropy_ratio = 4.0f;
    sc.seed = 26261U;
    auto ds = generate_clustered_anisotropic(sc);

    std::mt19937 rng(26262U);
    std::uniform_real_distribution<float> norm_dist(0.2f, 8.0f);
    std::vector<float> xb = ds.base.data;
    std::vector<float> xq = ds.queries.data;
    for (size_t i = 0; i < N; ++i) {
        double sq = 0.0;
        for (size_t d = 0; d < D; ++d) {
            const float v = xb[i * D + d];
            sq += static_cast<double>(v) * static_cast<double>(v);
        }
        const float target = norm_dist(rng);
        const float scale = target / std::max(1e-6f, static_cast<float>(std::sqrt(sq)));
        for (size_t d = 0; d < D; ++d) xb[i * D + d] *= scale;
    }

    const auto gt = compute_metric_gt_local(xb.data(), N, xq.data(), Q, D, K, Metric::IP);

    HubGraphConfig hc;
    hc.R = 48;
    hc.L_build = 100;
    hc.builder = BuilderKind::PiPNN;
    hc.metric = Metric::IP;
    hc.build_nested8 = true;
    hc.build_threads = 4;

    HubGraphIndex g;
    (void)g.build(xb.data(), N, D, hc);
    check_true(g.metric() == Metric::IP && g.internal_dim() == D + 1,
               "IP index missing +1 MIPS augmentation dimension");

    GraphSearchConfig gc;
    gc.k = K; gc.ef_min = 128; gc.ef_max = 192; gc.patience = 32;
    gc.rerank_k = 64; gc.rerank_mode = RerankMode::Fp32; gc.adaptive_ef = false; gc.threads = 4;

    std::vector<Candidate> r1(Q * K), r4(Q * K);
    gc.threads = 1;
    g.search_batch_raw(xq.data(), Q, gc, r1.data(), xb.data());
    gc.threads = 4;
    g.search_batch_raw(xq.data(), Q, gc, r4.data(), xb.data());

    for (size_t i = 0; i < Q * K; ++i) {
        check_true(r1[i].id == r4[i].id && r1[i].dist == r4[i].dist, "IP 1T != 4T");
        check_true(std::isfinite(r4[i].dist), "IP produced non-finite distance");
    }
    check_true(r4[0].dist < 0.0f, "Expected negative -dot(q,v) for top MIPS match");
    const double recall = compute_recall_vs_vec_gt(r4, gt, K);
    check_true(recall >= 0.95, "IP/MIPS R@10 < 0.95");

    std::cout << "  IP/MIPS R@10=" << std::fixed << std::setprecision(4) << recall
              << "  internal_dim=" << g.internal_dim()
              << "  top_dist=" << r4[0].dist << "  1T==4T=PASS\n";
    std::cout << "  PASS (Native IP/MIPS verified)\n";
}

static void test_vertex_reordering_determinism() {
    std::cout << "[TEST 27] Cache-aware vertex reordering (PiPNN + Vamana, 1T==8T==rev)...\n";
    SyntheticConfig sc;
    sc.num_base = 2048;
    sc.num_queries = 48;
    sc.dim = 128;
    sc.num_clusters = 24;
    sc.cluster_spread = 1.0f;
    sc.intra_std = 0.65f;
    sc.anisotropy_ratio = 5.0f;
    sc.seed = 27271U;
    const auto ds = generate_clustered_anisotropic(sc);
    const auto gt = compute_exact_gt(ds.base, ds.queries, 10);

    for (BuilderKind bk : {BuilderKind::PiPNN, BuilderKind::Vamana}) {
        HubGraphConfig hc_off;
        hc_off.R = 32; hc_off.L_build = 80; hc_off.builder = bk;
        hc_off.build_nested8 = true; hc_off.build_threads = 4;
        hc_off.enable_reordering = false;

        HubGraphConfig hc_on = hc_off;
        hc_on.enable_reordering = true;

        HubGraphIndex g_off, g_on;
        (void)g_off.build(ds.base.data.data(), ds.base.count, sc.dim, hc_off);
        (void)g_on.build(ds.base.data.data(), ds.base.count, sc.dim, hc_on);
        check_true(!g_off.is_reordered(), "Expected enable_reordering=false");
        check_true(g_on.is_reordered(), "Expected enable_reordering=true");

        GraphSearchConfig gc;
        gc.k = 10; gc.ef_min = 64; gc.ef_max = 128; gc.patience = 24;
        gc.adaptive_ef = false; gc.rerank_k = 32; gc.rerank_mode = RerankMode::Fp32;

        std::vector<Candidate> r_off, r1, r8, rrev;
        gc.threads = 4; gc.reverse_order = false;
        const auto m_off = g_off.search_batch(ds.queries, gc, r_off, &gt, ds.base.data.data());
        gc.threads = 1;
        const auto m1 = g_on.search_batch(ds.queries, gc, r1, &gt, ds.base.data.data());
        gc.threads = 8;
        const auto m8 = g_on.search_batch(ds.queries, gc, r8, &gt, ds.base.data.data());
        gc.reverse_order = true;
        const auto mrev = g_on.search_batch(ds.queries, gc, rrev, &gt, ds.base.data.data());

        check_true(m1.checksum == m8.checksum && m1.checksum == mrev.checksum,
                   "Reordered graph 1T != 8T != rev");
        for (size_t i = 0; i < r1.size(); ++i) {
            check_true(r1[i].id == r8[i].id && r1[i].dist == r8[i].dist, "Reordered 1T != 8T");
            check_true(r1[i].id == rrev[i].id && r1[i].dist == rrev[i].dist, "Reordered 1T != rev");
        }
        check_true(m1.recall_at_k >= m_off.recall_at_k - 0.03,
                   "Reordered graph recall dropped > 3% vs non-reordered");
        std::cout << "  " << builder_name(bk)
                  << " off=" << std::fixed << std::setprecision(4) << m_off.recall_at_k
                  << "  on=" << m1.recall_at_k << "  1T==8T==rev=PASS\n";
    }
    std::cout << "  PASS (PiPNN & Vamana reordering bit-exact + recall parity verified)\n";
}

static void test_filtered_anns_selectivity_sweep() {
    std::cout << "[TEST 28] Filtered ANNS selectivity sweep (50%, 10%, 2%, 0.5%, 0%)...\n";
    constexpr size_t N = 2048;
    constexpr size_t D = 128;
    constexpr size_t Q = 48;
    constexpr size_t K = 10;

    SyntheticConfig sc;
    sc.num_base = N;
    sc.num_queries = Q;
    sc.dim = D;
    sc.num_clusters = 16;
    sc.cluster_spread = 1.0f;
    sc.intra_std = 0.65f;
    sc.anisotropy_ratio = 5.0f;
    sc.seed = 28281U;
    const auto ds = generate_clustered_anisotropic(sc);

    HubGraphConfig hc;
    hc.R = 32; hc.L_build = 80; hc.builder = BuilderKind::PiPNN;
    hc.build_nested8 = true; hc.build_threads = 4;
    HubGraphIndex g;
    (void)g.build(ds.base.data.data(), N, D, hc);

    const size_t words = (N + 63U) / 64U;
    std::mt19937 rng(28282U);
    const double selectivities[] = {0.50, 0.10, 0.02, 0.005, 0.0};

    GraphSearchConfig gc;
    gc.k = K; gc.ef_min = 96; gc.ef_max = 160; gc.patience = 24;
    gc.adaptive_ef = false; gc.rerank_k = 32; gc.rerank_mode = RerankMode::Fp32; gc.threads = 4;

    for (double sel : selectivities) {
        std::vector<uint64_t> mask(words, 0ULL);
        std::vector<uint32_t> perm(N);
        std::iota(perm.begin(), perm.end(), 0U);
        std::shuffle(perm.begin(), perm.end(), rng);
        const size_t keep = static_cast<size_t>(std::llround(sel * static_cast<double>(N)));
        for (size_t i = 0; i < keep; ++i) {
            mask[perm[i] >> 6] |= (1ULL << (perm[i] & 63U));
        }

        std::vector<Candidate> out(Q * K);
        g.search_filtered_batch_raw(ds.queries.data.data(), Q, mask.data(), words,
                                    gc, out.data(), ds.base.data.data());

        if (keep == 0) {
            for (const auto& c : out) {
                check_true(c.id == std::numeric_limits<uint32_t>::max() && !std::isfinite(c.dist),
                           "0% selectivity must return exact sentinels");
            }
            std::cout << "  sel=0.0%   keep=0     sentinels=PASS\n";
            continue;
        }

        // Verify zero filter leaks across every single query & result slot.
        for (const auto& c : out) {
            if (c.id == std::numeric_limits<uint32_t>::max()) continue;
            check_true(c.id < N, "Filtered search returned OOB ID");
            const bool allowed = ((mask[c.id >> 6] >> (c.id & 63U)) & 1ULL) != 0ULL;
            check_true(allowed, "FILTER LEAK: disallowed ID returned!");
        }

        const auto gt = compute_metric_gt_local(
            ds.base.data.data(), N, ds.queries.data.data(), Q, D, K,
            Metric::L2, mask.data(), words, nullptr);
        const double recall = compute_recall_vs_vec_gt(out, gt, K);
        check_true(recall >= 0.90, "Filtered ANNS R@10 < 0.90");
        std::cout << "  sel=" << std::fixed << std::setprecision(1) << (sel * 100.0) << "%"
                  << "  keep=" << std::setw(4) << keep
                  << "  R@10=" << std::setprecision(4) << recall << "  leaks=0\n";
    }
    std::cout << "  PASS (Filtered ANNS sweep 50%..0% verified, 0 leaks)\n";
}

static void test_dynamic_add_remove_compact() {
    std::cout << "[TEST 29] Dynamic add/remove churn (+20%/-30%/+20%) & compact()...\n";
    constexpr size_t N0 = 1024;
    constexpr size_t ADD1 = 205;
    constexpr size_t REM1 = 307;
    constexpr size_t ADD2 = 205;
    constexpr size_t N_ALL = N0 + ADD1 + ADD2;
    constexpr size_t D = 128;
    constexpr size_t Q = 40;
    constexpr size_t K = 10;

    SyntheticConfig sc;
    sc.num_base = N_ALL;
    sc.num_queries = Q;
    sc.dim = D;
    sc.num_clusters = 16;
    sc.cluster_spread = 1.0f;
    sc.intra_std = 0.65f;
    sc.anisotropy_ratio = 5.0f;
    sc.seed = 29291U;
    const auto ds = generate_clustered_anisotropic(sc);

    HubGraphConfig hc;
    hc.R = 32; hc.L_build = 80; hc.builder = BuilderKind::PiPNN;
    hc.build_nested8 = true; hc.build_threads = 4;

    HubGraphIndex g;
    (void)g.build(ds.base.data.data(), N0, D, hc);
    check_true(g.live_count() == N0, "Initial live_count mismatch");
    check_true(!g.has_dynamic() && !g.has_deletes(), "Fresh index should be static");

    // +20% add
    const uint64_t s1 = g.add(ds.base.data.data() + N0 * D, ADD1, ds.base.data.data());
    check_true(s1 == N0 && g.live_count() == N0 + ADD1 && g.has_dynamic(),
               "First add() metadata mismatch");

    // -30% remove (mix of old & newly added IDs)
    std::vector<uint8_t> alive(N_ALL, 1);
    std::vector<uint64_t> del_ids;
    del_ids.reserve(REM1);
    for (size_t i = 0; i < REM1; ++i) {
        const uint64_t eid = (i * 4U) % (N0 + ADD1);
        if (alive[eid]) {
            alive[eid] = 0;
            del_ids.push_back(eid);
        }
    }
    const size_t removed = g.remove(del_ids.data(), del_ids.size());
    check_true(removed == del_ids.size(), "remove() count mismatch");
    check_true(g.live_count() == (N0 + ADD1 - del_ids.size()) && g.has_deletes(),
               "live_count/has_deletes mismatch after remove()");

    // +20% add
    const uint64_t s2 = g.add(ds.base.data.data() + (N0 + ADD1) * D, ADD2, ds.base.data.data());
    check_true(s2 == N0 + ADD1, "Second add() start ID mismatch");
    const size_t expected_live = N_ALL - del_ids.size();
    check_true(g.live_count() == expected_live, "live_count mismatch after second add()");

    GraphSearchConfig gc;
    gc.k = K; gc.ef_min = 96; gc.ef_max = 160; gc.patience = 24;
    gc.adaptive_ef = false; gc.rerank_k = 32; gc.rerank_mode = RerankMode::Fp32; gc.threads = 4;

    const auto gt_live = compute_metric_gt_local(
        ds.base.data.data(), N_ALL, ds.queries.data.data(), Q, D, K,
        Metric::L2, nullptr, 0, &alive);

    std::vector<Candidate> out_dyn(Q * K);
    g.search_batch_raw(ds.queries.data.data(), Q, gc, out_dyn.data(), ds.base.data.data());
    for (const auto& c : out_dyn) {
        check_true(c.id < N_ALL && alive[c.id], "Deleted ID leaked in dynamic search!");
    }
    const double r_dyn = compute_recall_vs_vec_gt(out_dyn, gt_live, K);
    check_true(r_dyn >= 0.90, "Dynamic churn R@10 < 0.90");

    // compact() must restore clean static <false, false> fast path!
    (void)g.compact(4, ds.base.data.data());
    check_true(!g.has_dynamic() && !g.has_deletes(), "compact() did not restore static fast path");
    check_true(g.live_count() == expected_live && g.num_vectors() == expected_live,
               "compact() vector count mismatch");

    std::vector<Candidate> out_cmp(Q * K);
    g.search_batch_raw(ds.queries.data.data(), Q, gc, out_cmp.data(), ds.base.data.data());
    for (const auto& c : out_cmp) {
        check_true(c.id < N_ALL && alive[c.id], "Deleted ID leaked after compact()!");
    }
    const double r_cmp = compute_recall_vs_vec_gt(out_cmp, gt_live, K);
    check_true(r_cmp >= 0.90, "Post-compact R@10 < 0.90");

    std::cout << "  live=" << expected_live << "  dyn R@10=" << std::fixed << std::setprecision(4)
              << r_dyn << "  compact R@10=" << r_cmp << "  deleted_leaks=0\n";
    std::cout << "  PASS (Dynamic add/remove churn + compact() static restore verified)\n";
}

static void test_bstrv500_mmap_and_legacy_compat() {
    std::cout << "[TEST 30] BSTRv500 save/load + mmap zero-copy + v310/v400 compat + fuzz...\n";
    SyntheticConfig sc;
    sc.num_base = 1024;
    sc.num_queries = 32;
    sc.dim = 128;
    sc.num_clusters = 16;
    sc.seed = 30301U;
    const auto ds = generate_clustered_anisotropic(sc);

    HubGraphConfig hc;
    hc.R = 32; hc.L_build = 80; hc.builder = BuilderKind::PiPNN;
    hc.metric = Metric::L2; hc.build_nested8 = true; hc.build_threads = 4;
    HubGraphIndex g;
    (void)g.build(ds.base.data.data(), sc.num_base, sc.dim, hc);

    const std::string p_v5 = "/tmp/bitstrata_v500_test.bstr";
    const std::string p_v4 = "/tmp/bitstrata_v400_compat.bstr";
    const std::string p_v3 = "/tmp/bitstrata_v310_compat.bstr";
    const std::string p_bad = "/tmp/bitstrata_v500_bad.bstr";

    g.save_index_legacy_v500(p_v5);
    g.save_index_legacy_v400(p_v4);
    g.save_index_legacy_v310(p_v3);

    GraphSearchConfig gc;
    gc.k = 10; gc.ef_min = 64; gc.ef_max = 128; gc.patience = 24;
    gc.adaptive_ef = false; gc.rerank_k = 32; gc.rerank_mode = RerankMode::Nested8; gc.threads = 4;

    std::vector<Candidate> r_ref, r_heap, r_mmap, r_v4, r_v3;
    const auto m_ref = g.search_batch(ds.queries, gc, r_ref, nullptr, nullptr);

    HubGraphIndex g_heap, g_mmap, g_v4, g_v3;
    g_heap.load_index(p_v5, false);
    g_mmap.load_index(p_v5, true);
    check_true(g_heap.loaded_format_version() == HubGraphIndex::kFormatVersionV500, "Expected v500");
    check_true(!g_heap.is_mmapped(), "Heap load unexpectedly mmapped");
    check_true(g_mmap.loaded_format_version() == HubGraphIndex::kFormatVersionV500, "Expected v500 mmap");
    check_true(g_mmap.is_mmapped(), "mmap=true did not map file");

    const auto m_heap = g_heap.search_batch(ds.queries, gc, r_heap, nullptr, nullptr);
    const auto m_mmap = g_mmap.search_batch(ds.queries, gc, r_mmap, nullptr, nullptr);
    check_true(m_heap.checksum == m_ref.checksum, "BSTRv500 heap checksum mismatch");
    check_true(m_mmap.checksum == m_ref.checksum, "BSTRv500 mmap checksum mismatch");

    g_v4.load_index(p_v4, false);
    g_v3.load_index(p_v3, false);
    check_true(g_v4.loaded_format_version() == HubGraphIndex::kFormatVersionV400, "Expected v400");
    check_true(g_v3.loaded_format_version() == HubGraphIndex::kFormatVersionV310, "Expected v310");
    (void)g_v4.search_batch(ds.queries, gc, r_v4, nullptr, nullptr);
    gc.rerank_k = 0; gc.rerank_mode = RerankMode::None;
    (void)g_v3.search_batch(ds.queries, gc, r_v3, nullptr, nullptr);

    // Hostile truncated & corrupt BSTRv500 rejection.
    std::vector<uint8_t> good_bytes;
    {
        std::ifstream ifs(p_v5, std::ios::binary | std::ios::ate);
        const auto sz = static_cast<size_t>(ifs.tellg());
        ifs.seekg(0, std::ios::beg);
        good_bytes.resize(sz);
        ifs.read(reinterpret_cast<char*>(good_bytes.data()), static_cast<std::streamsize>(sz));
    }
    auto expect_bad = [&](const std::vector<uint8_t>& buf, const char* msg) {
        {
            std::ofstream ofs(p_bad, std::ios::binary | std::ios::trunc);
            ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
        }
        bool threw = false;
        try {
            HubGraphIndex bad;
            bad.load_index(p_bad, true);
        } catch (const std::exception&) {
            threw = true;
        }
        check_true(threw, msg);
    };
    expect_bad(std::vector<uint8_t>(good_bytes.begin(), good_bytes.begin() + 64), "Truncated BSTRv500 accepted");
    {
        auto b = good_bytes;
        b[b.size() - 1] ^= 0xFFU;
        expect_bad(b, "Corrupted BSTRv500 payload accepted");
    }

    std::remove(p_v5.c_str());
    std::remove(p_v4.c_str());
    std::remove(p_v3.c_str());
    std::remove(p_bad.c_str());
    std::cout << "  BSTRv500(heap+mmap)=PASS  BSTRv400=PASS  BSTRv310=PASS  fuzz=PASS\n";
    std::cout << "  PASS (Zero-copy mmap + backward compat + hostile rejection verified)\n";
}

static void test_c_api_v5_hostile_and_roundtrip() {
    std::cout << "[TEST 31] C-ABI v5.0 APIs (metric, filtered, dynamic, mmap) & hostile inputs...\n";
    check_true(bs_create_ex(64, 0, "pipnn", "auto", 4, 2.2f, "bogus") == nullptr,
               "Invalid metric accepted");

    bs_index_t* empty = bs_create_ex(64, 0, "pipnn", "auto", 4, 2.2f, "cosine");
    check_true(empty != nullptr, bs_last_error());
    uint64_t live = 999;
    check_true(bs_live_count(empty, &live) != 0, "bs_live_count before fit accepted");
    check_true(bs_add(empty, nullptr, 1, nullptr) != 0, "bs_add before fit accepted");
    check_true(bs_remove(empty, nullptr, 1) != 0, "bs_remove before fit accepted");
    check_true(bs_compact(empty, 1) != 0, "bs_compact before fit accepted");
    bs_destroy(empty);

    constexpr size_t N = 256;
    constexpr size_t D = 64;
    constexpr size_t Q = 12;
    constexpr size_t K = 5;
    std::mt19937 rng(31311U);
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    std::vector<float> xb(N * D), xadd(16 * D), xq(Q * D);
    for (float& v : xb) v = gauss(rng);
    for (float& v : xadd) v = gauss(rng);
    for (float& v : xq) v = gauss(rng);

    bs_index_t* idx = bs_create_ex(static_cast<int>(D), 0, "pipnn", "auto", 4, 2.2f, "cosine");
    check_true(idx != nullptr, bs_last_error());
    check_true(bs_fit(idx, xb.data(), N, 2) == 0, bs_last_error());
    check_true(bs_live_count(idx, &live) == 0 && live == N, "bs_live_count mismatch");

    // Hostile NaN add & OOB remove & null filtered mask.
    std::vector<float> bad_add = xadd;
    bad_add[3] = std::numeric_limits<float>::quiet_NaN();
    check_true(bs_add(idx, bad_add.data(), 16, nullptr) != 0, "NaN bs_add accepted");
    uint64_t oob = 999999ULL;
    check_true(bs_remove(idx, &oob, 1) != 0, "OOB bs_remove accepted");
    std::vector<uint32_t> ids(Q * K);
    std::vector<float> dists(Q * K);
    check_true(bs_search_filtered(idx, xq.data(), Q, K, 64, 16, "auto", 1, 2,
                                  nullptr, 4, ids.data(), dists.data()) != 0,
               "null bitset with words>0 accepted");

    // Valid add + remove + filtered search + compact + save + mmap load.
    uint64_t start_id = 0;
    check_true(bs_add(idx, xadd.data(), 16, &start_id) == 0 && start_id == N, bs_last_error());
    check_true(bs_live_count(idx, &live) == 0 && live == N + 16, "live_count after add");
    const uint64_t del[2] = {3ULL, N + 1ULL};
    check_true(bs_remove(idx, del, 2) == 0, bs_last_error());
    check_true(bs_live_count(idx, &live) == 0 && live == N + 14, "live_count after remove");

    const size_t words = ((N + 16) + 63U) / 64U;
    std::vector<uint64_t> mask(words, ~0ULL);
    check_true(bs_search_filtered(idx, xq.data(), Q, K, 64, 16, "auto", 1, 2,
                                  mask.data(), words, ids.data(), dists.data()) == 0, bs_last_error());
    for (uint32_t id : ids) {
        check_true(id != 3U && id != static_cast<uint32_t>(N + 1), "Deleted ID leaked in C-ABI filtered search");
    }

    check_true(bs_compact(idx, 2) == 0, bs_last_error());
    const std::string p = "/tmp/bitstrata_v50_capi_mmap.bstr";
    check_true(bs_save(idx, p.c_str()) == 0, bs_last_error());

    bs_index_t* loaded = bs_create_ex(static_cast<int>(D), 0, "pipnn", "auto", 4, 2.2f, "cosine");
    check_true(bs_load_mmap(loaded, p.c_str(), nullptr, 0, 1) == 0, bs_last_error());
    check_true(bs_search(loaded, xq.data(), Q, K, 64, 16, "auto", 1, 2,
                         ids.data(), dists.data()) == 0, bs_last_error());
    std::remove(p.c_str());

    bs_destroy(loaded);
    bs_destroy(idx);
    std::cout << "  PASS (C-ABI v5.0 lifecycle, hostile inputs & mmap round-trip verified)\n";
}

static void test_static_l2_hotloop_sanity() {
    std::cout << "[TEST 32] Unfiltered static L2 hot-loop zero-regression sanity...\n";
    SyntheticConfig sc;
    sc.num_base = 2048;
    sc.num_queries = 64;
    sc.dim = 128;
    sc.num_clusters = 16;
    sc.cluster_spread = 1.0f;
    sc.intra_std = 0.65f;
    sc.anisotropy_ratio = 5.0f;
    sc.seed = 32321U;
    const auto ds = generate_clustered_anisotropic(sc);
    const auto gt = compute_exact_gt(ds.base, ds.queries, 10);

    HubGraphConfig hc;
    hc.R = 32; hc.L_build = 80; hc.builder = BuilderKind::PiPNN;
    hc.build_nested8 = true; hc.build_threads = 4;
    HubGraphIndex g;
    (void)g.build(ds.base.data.data(), ds.base.count, sc.dim, hc);
    check_true(!g.has_dynamic() && !g.has_deletes(), "Static L2 path not active");

    GraphSearchConfig gc;
    gc.k = 10; gc.ef_min = 64; gc.ef_max = 128; gc.patience = 24;
    gc.adaptive_ef = false; gc.rerank_k = 32; gc.rerank_mode = RerankMode::Fp32;
    std::vector<Candidate> r1, r4;
    gc.threads = 1;
    const auto m1 = g.search_batch(ds.queries, gc, r1, &gt, ds.base.data.data());
    gc.threads = 4;
    const auto m4 = g.search_batch(ds.queries, gc, r4, &gt, ds.base.data.data());
    check_true(m1.checksum == m4.checksum, "Static L2 1T != 4T");
    check_true(m4.recall_at_k >= 0.97, "Static L2 R@10 < 0.97");
    check_true(std::isfinite(m4.qps) && m4.qps > 0.0, "Static L2 QPS invalid");

    std::cout << "  Static L2: R@10=" << std::fixed << std::setprecision(4) << m4.recall_at_k
              << "  QPS(4T)=" << std::setprecision(1) << m4.qps << "  1T==4T=PASS\n";
    std::cout << "  PASS (Static <false, false> L2 hot-loop sanity verified)\n";
}

static void test_fastscan32_bit_exactness() {
    std::cout << "[TEST 33] FastScan-32 SIMD LUT bit-exactness across D={64,128,768,960,1536}...\n";
    const size_t dims[] = {64, 128, 768, 960, 1536};
    std::mt19937 rng(33331U);
    std::uniform_int_distribution<int> qdist(0, 15);
    std::uniform_int_distribution<int> bdist(0, 1);

    size_t mismatches = 0;
    for (size_t dim : dims) {
        const size_t d_pad = round_up_alignment(dim, 64ULL);
        const size_t num_groups4 = d_pad / 4U;
        const size_t num_words = d_pad / 64U;

        std::vector<uint8_t> packed(num_groups4 * 16U, 0);
        for (uint32_t lane = 0; lane < 32U; ++lane) {
            std::vector<uint64_t> words(num_words, 0ULL);
            for (size_t bi = 0; bi < d_pad; ++bi) {
                if (bdist(rng)) words[bi >> 6] |= (1ULL << (bi & 63U));
            }
            pack_fastscan32_lane_codes(packed.data(), num_groups4, lane, words.data());
        }

        std::vector<uint8_t> q_u(d_pad, 0);
        for (size_t i = 0; i < d_pad; ++i) q_u[i] = static_cast<uint8_t>(qdist(rng));
        std::vector<uint8_t> lut(num_groups4 * 16U, 0);
        prepare_query_fastscan32(q_u.data(), d_pad, lut.data());

        int32_t ref[32]{};
        int32_t got[32]{};
        score_fastscan32_scalar(packed.data(), num_groups4, lut.data(), ref);
        score_fastscan32_block(packed.data(), num_groups4, lut.data(), got);
        for (int i = 0; i < 32; ++i) {
            if (ref[i] != got[i]) ++mismatches;
        }
    }
    check_true(mismatches == 0, "FastScan-32 SIMD != scalar reference");
    std::cout << "  simd=" << active_simd_name() << "  mismatches=" << mismatches << "\n";
    std::cout << "  PASS (FastScan-32 bit-exact across 5 dimensions)\n";
}

static void test_fastscan32_graph_determinism_and_qps() {
    std::cout << "[TEST 34] FastScan-32 graph search (R@10 >= 0.95, 1T==8T==rev, QPS vs off)...\n";
    SyntheticConfig sc;
    sc.num_base = 2048;
    sc.num_queries = 64;
    sc.dim = 128;
    sc.num_clusters = 16;
    sc.cluster_spread = 1.0f;
    sc.intra_std = 0.65f;
    sc.anisotropy_ratio = 5.0f;
    sc.seed = 34341U;
    const auto ds = generate_clustered_anisotropic(sc);
    const auto gt = compute_exact_gt(ds.base, ds.queries, 10);

    HubGraphConfig hc;
    hc.R = 32; hc.L_build = 80; hc.builder = BuilderKind::PiPNN;
    hc.build_nested8 = true; hc.build_threads = 4; hc.fastscan_mode = FastScanMode::On;
    HubGraphIndex g;
    (void)g.build(ds.base.data.data(), ds.base.count, sc.dim, hc);
    check_true(g.has_inline_fastscan(), "Expected inline FastScan-32 blocks to be built");
    check_true(g.fastscan_bytes() > 0, "Expected non-zero fastscan_bytes()");

    GraphSearchConfig gc;
    gc.k = 10; gc.ef_min = 64; gc.ef_max = 128; gc.patience = 24;
    gc.adaptive_ef = false; gc.rerank_k = 32; gc.rerank_mode = RerankMode::Fp32;

    std::vector<Candidate> r1, r8, rrev, roff;
    gc.prefilter = PrefilterMode::Plane0;
    gc.fastscan_mode = FastScanMode::On;
    gc.threads = 1;
    const auto m1 = g.search_batch(ds.queries, gc, r1, &gt, ds.base.data.data());
    gc.threads = 8;
    const auto m8 = g.search_batch(ds.queries, gc, r8, &gt, ds.base.data.data());

    // Reversed query order determinism check.
    VectorSetF32 rev_q;
    rev_q.count = ds.queries.count;
    rev_q.dim = ds.queries.dim;
    rev_q.data.resize(ds.queries.data.size());
    for (size_t i = 0; i < rev_q.count; ++i) {
        const size_t src_i = rev_q.count - 1U - i;
        std::memcpy(rev_q.data.data() + i * rev_q.dim,
                    ds.queries.data.data() + src_i * rev_q.dim,
                    rev_q.dim * sizeof(float));
    }
    const auto mrev = g.search_batch(rev_q, gc, rrev, nullptr, ds.base.data.data());
    (void)mrev;
    bool rev_ok = true;
    for (size_t i = 0; i < rev_q.count; ++i) {
        const size_t src_i = rev_q.count - 1U - i;
        for (size_t j = 0; j < gc.k; ++j) {
            const auto& a = r1[src_i * gc.k + j];
            const auto& b = rrev[i * gc.k + j];
            if (a.id != b.id || std::memcmp(&a.dist, &b.dist, sizeof(float)) != 0) {
                rev_ok = false;
            }
        }
    }
    check_true(m1.checksum == m8.checksum, "FastScan-32 1T != 8T");
    check_true(rev_ok, "FastScan-32 reversed query order mismatch");
    check_true(m8.recall_at_k >= 0.95, "FastScan-32 R@10 < 0.95");

    gc.fastscan_mode = FastScanMode::Off;
    gc.threads = 8;
    const auto moff = g.search_batch(ds.queries, gc, roff, &gt, ds.base.data.data());

    std::cout << "  FS32=ON:  R@10=" << std::fixed << std::setprecision(4) << m8.recall_at_k
              << "  QPS(8T)=" << std::setprecision(1) << m8.qps
              << "  bytes=" << g.fastscan_bytes() << "\n"
              << "  Plane0:   R@10=" << std::setprecision(4) << moff.recall_at_k
              << "  QPS(8T)=" << std::setprecision(1) << moff.qps
              << "  1T==8T==rev=PASS\n";
    std::cout << "  PASS (FastScan-32 graph search verified)\n";
}

static void test_pdx_vertical_pruning() {
    std::cout << "[TEST 35] PDX vertical 4-dim progressive early-exit pruning (D=256)...\n";
    constexpr size_t N = 2048;
    constexpr size_t D = 256;
    constexpr size_t Q = 32;
    constexpr uint32_t K = 10;

    SyntheticConfig sc;
    sc.num_base = N;
    sc.num_queries = Q;
    sc.dim = D;
    sc.num_clusters = 32;
    sc.cluster_spread = 2.0f;
    sc.intra_std = 0.5f;
    sc.anisotropy_ratio = 4.0f;
    sc.seed = 35351U;
    const auto ds = generate_clustered_anisotropic(sc);
    const auto gt = compute_exact_gt(ds.base, ds.queries, K);

    RaBitQParams rp;
    rp.rot_seed = 35352U;
    RaBitQIndex codec;
    codec.build(ds.base.data.data(), N, D, rp);

    PdxIndex pdx;
    pdx.build_with_codec(ds.base.data.data(), N, D, codec);
    check_true(!pdx.empty() && pdx.num_vectors() == N && pdx.d_pad() == codec.d_pad(),
               "PdxIndex build metadata mismatch");

    const size_t d_pad = codec.d_pad();
    std::vector<float> q_centered(d_pad, 0.0f);
    std::vector<float> q_rot(d_pad, 0.0f);
    std::vector<int8_t> q_i8(d_pad, 0);
    constexpr uint32_t kCand = 32;
    std::vector<Candidate> top_cand(kCand);
    std::vector<Candidate> top_full(kCand);

    PdxScanStats total;
    size_t hits_rerank = 0;
    size_t hits_vs_full = 0;
    const float* centroid = codec.centroid_buf().data();
    for (size_t qi = 0; qi < Q; ++qi) {
        const float* q = ds.queries.data.data() + qi * D;
        for (size_t d = 0; d < D; ++d) q_centered[d] = q[d] - centroid[d];
        for (size_t d = D; d < d_pad; ++d) q_centered[d] = 0.0f;
        codec.rotator().rotate_padded(q_centered.data(), d_pad, q_rot.data());

        double qn2 = 0.0;
        float q_max = 0.0f;
        for (size_t d = 0; d < d_pad; ++d) {
            qn2 += static_cast<double>(q_rot[d]) * static_cast<double>(q_rot[d]);
            q_max = std::max(q_max, std::fabs(q_rot[d]));
        }
        const float q_norm = static_cast<float>(std::sqrt(qn2));
        const float q_scale = q_max * (1.0f / 127.0f);
        const float inv_qs = (q_max > 1e-12f) ? (127.0f / q_max) : 0.0f;
        for (size_t d = 0; d < d_pad; ++d) {
            q_i8[d] = static_cast<int8_t>(std::clamp<long>(std::lrintf(q_rot[d] * inv_qs), -127L, 127L));
        }

        const PdxScanStats st = pdx.scan_progressive(
            q_rot.data(), q_i8.data(), q_scale, q_norm, kCand, 4.0f, nullptr, 0, top_cand.data());
        (void)pdx.scan_progressive(
            q_rot.data(), q_i8.data(), q_scale, q_norm, kCand, 100.0f, nullptr, 0, top_full.data());
        total.candidates_checked += st.candidates_checked;
        total.candidates_pruned += st.candidates_pruned;
        total.dims_evaluated += st.dims_evaluated;
        total.dims_total += st.dims_total;

        // Zero-loss check: top-K pruned == top-K unpruned quantized PDX scan.
        std::unordered_set<uint32_t> full_set;
        for (uint32_t j = 0; j < K; ++j) full_set.insert(top_full[j].id);
        for (uint32_t j = 0; j < K; ++j) {
            if (full_set.count(top_cand[j].id)) ++hits_vs_full;
        }

        // Exact FP32 rerank of the kCand=32 PDX survivors.
        std::vector<Candidate> reranked(kCand);
        for (uint32_t j = 0; j < kCand; ++j) {
            const uint32_t cid = top_cand[j].id;
            const float* bv = ds.base.data.data() + static_cast<size_t>(cid) * D;
            float dist = 0.0f;
            for (size_t d = 0; d < D; ++d) {
                const float diff = q[d] - bv[d];
                dist += diff * diff;
            }
            reranked[j] = Candidate{dist, cid};
        }
        std::sort(reranked.begin(), reranked.end(), [](const Candidate& a, const Candidate& b) {
            if (a.dist != b.dist) return a.dist < b.dist;
            return a.id < b.id;
        });

        std::unordered_set<uint32_t> gt_set;
        for (size_t j = 0; j < K; ++j) gt_set.insert(static_cast<uint32_t>(gt.data[qi * K + j]));
        for (uint32_t j = 0; j < K; ++j) {
            if (gt_set.count(reranked[j].id)) ++hits_rerank;
        }
    }

    const double recall_rerank = static_cast<double>(hits_rerank) / static_cast<double>(Q * K);
    const double recall_vs_full = static_cast<double>(hits_vs_full) / static_cast<double>(Q * K);
    const double prune_ratio = total.dim_prune_ratio();
    check_true(recall_vs_full >= 0.999, "PDX progressive pruning lost exact quantized top-10");
    check_true(recall_rerank >= 0.99, "PDX progressive + FP32 rerank R@10 < 0.99");
    check_true(prune_ratio > 0.0, "PDX dim_prune_ratio must be > 0");
    std::cout << "  R@10(rerank32)=" << std::fixed << std::setprecision(4) << recall_rerank
              << "  zero_loss_vs_full=" << recall_vs_full
              << "  dim_prune=" << std::setprecision(2) << (prune_ratio * 100.0) << "%"
              << "  pruned_cands=" << total.candidates_pruned << "/" << total.candidates_checked
              << "  bytes=" << pdx.size_bytes() << "\n";
    std::cout << "  PASS (PDX vertical 4-dim progressive pruning verified)\n";
}

static void test_multivector_colbert_maxsim() {
    std::cout << "[TEST 36] Native Multi-Vector ColBERT/ColPali MaxSim (FP32 + drop_raw)...\n";
    constexpr size_t N_DOCS = 80;
    constexpr size_t TOKS_PER_DOC = 8;
    constexpr size_t N_TOKS = N_DOCS * TOKS_PER_DOC;
    constexpr size_t D = 64;
    constexpr size_t N_Q = 16;
    constexpr size_t Q_TOKS = 4;
    constexpr uint32_t K_DOCS = 10;

    std::mt19937 rng(36361U);
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    std::normal_distribution<float> noise(0.0f, 0.25f);

    std::vector<float> doc_tokens(N_TOKS * D);
    std::vector<uint64_t> doc_offsets(N_DOCS + 1U, 0ULL);
    for (size_t d_i = 0; d_i < N_DOCS; ++d_i) {
        doc_offsets[d_i] = static_cast<uint64_t>(d_i * TOKS_PER_DOC);
        std::vector<float> topic(D);
        for (size_t c = 0; c < D; ++c) topic[c] = gauss(rng);
        for (size_t t = 0; t < TOKS_PER_DOC; ++t) {
            float* dst = doc_tokens.data() + (d_i * TOKS_PER_DOC + t) * D;
            double n2 = 0.0;
            for (size_t c = 0; c < D; ++c) {
                dst[c] = topic[c] + noise(rng);
                n2 += static_cast<double>(dst[c]) * static_cast<double>(dst[c]);
            }
            const float inv = 1.0f / static_cast<float>(std::sqrt(n2));
            for (size_t c = 0; c < D; ++c) dst[c] *= inv;
        }
    }
    doc_offsets[N_DOCS] = static_cast<uint64_t>(N_TOKS);

    HubGraphConfig hc;
    hc.R = 32; hc.L_build = 80; hc.builder = BuilderKind::PiPNN;
    hc.metric = Metric::Cosine; hc.build_nested8 = true; hc.build_threads = 4;
    HubGraphIndex g;
    (void)g.build(doc_tokens.data(), N_TOKS, D, hc);
    g.set_doc_offsets(doc_offsets.data(), N_DOCS);
    check_true(g.has_doc_offsets() && g.num_docs() == N_DOCS, "doc_offsets metadata mismatch");

    size_t hits_fp32 = 0;
    size_t hits_quant = 0;
    for (size_t qi = 0; qi < N_Q; ++qi) {
        const size_t target_doc = (qi * 5U) % N_DOCS;
        std::vector<float> q_toks(Q_TOKS * D);
        for (size_t qt = 0; qt < Q_TOKS; ++qt) {
            const float* src = doc_tokens.data() + (target_doc * TOKS_PER_DOC + (qt % TOKS_PER_DOC)) * D;
            float* dst = q_toks.data() + qt * D;
            double n2 = 0.0;
            for (size_t c = 0; c < D; ++c) {
                dst[c] = src[c] + 0.08f * gauss(rng);
                n2 += static_cast<double>(dst[c]) * static_cast<double>(dst[c]);
            }
            const float inv = 1.0f / static_cast<float>(std::sqrt(n2));
            for (size_t c = 0; c < D; ++c) dst[c] *= inv;
        }

        // Exact brute-force MaxSim ground truth.
        std::vector<std::pair<float, uint32_t>> bf;
        bf.reserve(N_DOCS);
        for (size_t di = 0; di < N_DOCS; ++di) {
            float score = 0.0f;
            for (size_t qt = 0; qt < Q_TOKS; ++qt) {
                const float* qv = q_toks.data() + qt * D;
                float best = -std::numeric_limits<float>::infinity();
                for (uint64_t ti = doc_offsets[di]; ti < doc_offsets[di + 1U]; ++ti) {
                    const float* dv = doc_tokens.data() + ti * D;
                    float dot = 0.0f;
                    for (size_t c = 0; c < D; ++c) dot += qv[c] * dv[c];
                    if (dot > best) best = dot;
                }
                score += best;
            }
            bf.emplace_back(score, static_cast<uint32_t>(di));
        }
        std::sort(bf.begin(), bf.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        });
        std::unordered_set<uint32_t> gt_set;
        for (uint32_t k = 0; k < K_DOCS; ++k) gt_set.insert(bf[k].second);

        uint32_t ids_fp32[K_DOCS]{}, ids_quant[K_DOCS]{};
        float sc_fp32[K_DOCS]{}, sc_quant[K_DOCS]{};
        g.search_multivector(q_toks.data(), Q_TOKS, K_DOCS, 48, 96, 4,
                             ids_fp32, sc_fp32, doc_tokens.data());
        g.search_multivector(q_toks.data(), Q_TOKS, K_DOCS, 48, 96, 4,
                             ids_quant, sc_quant, nullptr);

        for (uint32_t k = 0; k < K_DOCS; ++k) {
            if (k > 0) {
                check_true(sc_fp32[k - 1] >= sc_fp32[k], "FP32 MaxSim scores not descending");
                check_true(sc_quant[k - 1] >= sc_quant[k], "Quantized MaxSim scores not descending");
            }
            if (gt_set.count(ids_fp32[k])) ++hits_fp32;
            if (gt_set.count(ids_quant[k])) ++hits_quant;
        }
    }

    const double r_fp32 = static_cast<double>(hits_fp32) / static_cast<double>(N_Q * K_DOCS);
    const double r_quant = static_cast<double>(hits_quant) / static_cast<double>(N_Q * K_DOCS);
    check_true(r_fp32 >= 0.95, "MaxSim FP32 R@10 < 0.95");
    check_true(r_quant >= 0.90, "MaxSim quantized (drop_raw) R@10 < 0.90");
    std::cout << "  MaxSim FP32 R@10=" << std::fixed << std::setprecision(4) << r_fp32
              << "  Quantized R@10=" << r_quant << "  descending=PASS\n";
    std::cout << "  PASS (Native ColBERT/ColPali MaxSim verified)\n";
}

static void test_bstrv600_persistence_and_compat() {
    std::cout << "[TEST 37] BSTRv600 persistence (FastScan+doc_offsets+mmap) & v500/v400/v310 compat...\n";
    SyntheticConfig sc;
    sc.num_base = 512;
    sc.num_queries = 24;
    sc.dim = 128;
    sc.num_clusters = 16;
    sc.seed = 37371U;
    const auto ds = generate_clustered_anisotropic(sc);

    HubGraphConfig hc;
    hc.R = 32; hc.L_build = 80; hc.builder = BuilderKind::PiPNN;
    hc.metric = Metric::L2; hc.build_nested8 = true; hc.build_threads = 4;
    hc.fastscan_mode = FastScanMode::On;
    HubGraphIndex g;
    (void)g.build(ds.base.data.data(), sc.num_base, sc.dim, hc);

    std::vector<uint64_t> doc_offsets(65);
    for (size_t i = 0; i <= 64; ++i) doc_offsets[i] = static_cast<uint64_t>(i * 8U);
    g.set_doc_offsets(doc_offsets.data(), 64);

    const std::string p_v6 = "/tmp/bitstrata_v600_test.bstr";
    const std::string p_v5 = "/tmp/bitstrata_v600_c_v5.bstr";
    const std::string p_v4 = "/tmp/bitstrata_v600_c_v4.bstr";
    const std::string p_v3 = "/tmp/bitstrata_v600_c_v3.bstr";
    const std::string p_bad = "/tmp/bitstrata_v600_bad.bstr";

    g.save_index(p_v6);
    g.save_index_legacy_v500(p_v5);
    g.save_index_legacy_v400(p_v4);
    g.save_index_legacy_v310(p_v3);

    GraphSearchConfig gc;
    gc.k = 10; gc.ef_min = 64; gc.ef_max = 128; gc.patience = 24;
    gc.adaptive_ef = false; gc.rerank_k = 32; gc.rerank_mode = RerankMode::Nested8;
    gc.fastscan_mode = FastScanMode::On; gc.threads = 4;

    std::vector<Candidate> r_ref, r_heap, r_mmap, r_v5, r_v4, r_v3;
    const auto m_ref = g.search_batch(ds.queries, gc, r_ref, nullptr, nullptr);

    HubGraphIndex g_heap, g_mmap, g_v5, g_v4, g_v3;
    g_heap.load_index(p_v6, false);
    g_mmap.load_index(p_v6, true);
    check_true(g_heap.loaded_format_version() == kFormatVersionV600, "Expected v600");
    check_true(g_heap.has_inline_fastscan() && g_heap.has_doc_offsets() && g_heap.num_docs() == 64,
               "BSTRv600 heap load lost FastScan or doc_offsets");
    check_true(g_mmap.loaded_format_version() == kFormatVersionV600, "Expected v600 mmap");
    check_true(g_mmap.is_mmapped() && g_mmap.has_inline_fastscan() && g_mmap.has_doc_offsets(),
               "BSTRv600 mmap load lost mmap/FastScan/doc_offsets");

    const auto m_heap = g_heap.search_batch(ds.queries, gc, r_heap, nullptr, nullptr);
    const auto m_mmap = g_mmap.search_batch(ds.queries, gc, r_mmap, nullptr, nullptr);
    check_true(m_heap.checksum == m_ref.checksum, "BSTRv600 heap checksum mismatch");
    check_true(m_mmap.checksum == m_ref.checksum, "BSTRv600 mmap checksum mismatch");

    // Verify backward compatibility with v500, v400, and v310.
    g_v5.load_index(p_v5, false);
    g_v4.load_index(p_v4, false);
    g_v3.load_index(p_v3, false);
    check_true(g_v5.loaded_format_version() == HubGraphIndex::kFormatVersionV500, "Expected v500");
    check_true(g_v4.loaded_format_version() == HubGraphIndex::kFormatVersionV400, "Expected v400");
    check_true(g_v3.loaded_format_version() == HubGraphIndex::kFormatVersionV310, "Expected v310");
    (void)g_v5.search_batch(ds.queries, gc, r_v5, nullptr, nullptr);
    (void)g_v4.search_batch(ds.queries, gc, r_v4, nullptr, nullptr);
    gc.rerank_k = 0; gc.rerank_mode = RerankMode::None;
    (void)g_v3.search_batch(ds.queries, gc, r_v3, nullptr, nullptr);

    // Corrupt header, payload bit-flip, and truncated file must all throw.
    std::vector<uint8_t> good;
    {
        std::ifstream ifs(p_v6, std::ios::binary | std::ios::ate);
        const auto sz = static_cast<size_t>(ifs.tellg());
        ifs.seekg(0, std::ios::beg);
        good.resize(sz);
        ifs.read(reinterpret_cast<char*>(good.data()), static_cast<std::streamsize>(sz));
    }
    auto expect_bad = [&](const std::vector<uint8_t>& buf, const char* msg) {
        {
            std::ofstream ofs(p_bad, std::ios::binary | std::ios::trunc);
            ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
        }
        bool threw = false;
        try {
            HubGraphIndex bad;
            bad.load_index(p_bad, true);
        } catch (const std::exception&) {
            threw = true;
        }
        check_true(threw, msg);
    };
    expect_bad(std::vector<uint8_t>(good.begin(), good.begin() + 64), "Truncated BSTRv600 accepted");
    {
        auto b = good;
        b[0] ^= 0x01U;  // corrupt magic header
        expect_bad(b, "Corrupt BSTRv600 header accepted");
    }
    {
        auto b = good;
        b[b.size() - 1U] ^= 0x5AU;  // flip payload byte
        expect_bad(b, "Corrupt BSTRv600 payload accepted");
    }
    {
        // Corrupt a byte inside the FastScan/doc_offsets tail region.
        auto b = good;
        const size_t pos = b.size() > 16U ? (b.size() - 12U) : 0U;
        b[pos] ^= 0xFFU;
        expect_bad(b, "Corrupt BSTRv600 tail section accepted");
    }

    std::remove(p_v6.c_str());
    std::remove(p_v5.c_str());
    std::remove(p_v4.c_str());
    std::remove(p_v3.c_str());
    std::remove(p_bad.c_str());
    std::cout << "  BSTRv600(heap+mmap)=PASS  v500/v400/v310=PASS  corrupt_reject=PASS\n";
    std::cout << "  PASS (BSTRv600 persistence & backward compat verified)\n";
}

static void test_c_api_bs_add_mips_spike_and_guards() {
    std::cout << "[TEST 38] C-ABI bs_add MIPS 10x norm-spike UAF guard & bs_drop_raw guard...\n";
    bs_index_t* unfitted = bs_create_ex(64, 0, "pipnn", "auto", 4, 2.2f, "ip");
    check_true(unfitted != nullptr, bs_last_error());
    // Guard 2: bs_drop_raw must reject unfitted index (as well as nullptr).
    check_true(bs_drop_raw(nullptr) != 0, "bs_drop_raw(nullptr) accepted");
    check_true(bs_drop_raw(unfitted) != 0, "bs_drop_raw on unfitted index accepted");

    constexpr size_t N = 128;
    constexpr size_t D = 64;
    constexpr size_t K = 5;
    std::mt19937 rng(38381U);
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    std::vector<float> xb(N * D);
    for (float& v : xb) v = gauss(rng);

    check_true(bs_fit(unfitted, xb.data(), N, 2) == 0, bs_last_error());
    check_true(bs_set_fastscan(unfitted, 1) == 0, bs_last_error());

    // Guard 1: Trigger MIPS norm-spike rebuild while raw_fp32 reallocates via reserve().
    // Adding 128 vectors with 10x norm forces both vector reallocation and max-norm rebuild.
    std::vector<float> spike(128 * D);
    for (size_t i = 0; i < spike.size(); ++i) spike[i] = gauss(rng) * 10.0f;
    uint64_t start_id = 0;
    check_true(bs_add(unfitted, spike.data(), 128, &start_id) == 0 && start_id == N, bs_last_error());

    uint64_t live = 0;
    check_true(bs_live_count(unfitted, &live) == 0 && live == N + 128, "live_count after MIPS spike");

    uint32_t ids[K]{};
    float dists[K]{};
    check_true(bs_search(unfitted, spike.data(), 1, K, 64, 16, "fp32", 1, 2, ids, dists) == 0,
               bs_last_error());
    check_true(ids[0] == static_cast<uint32_t>(N), "MIPS spike top-1 should match inserted vector");

    check_true(bs_drop_raw(unfitted) == 0, bs_last_error());
    bs_destroy(unfitted);
    std::cout << "  PASS (bs_add MIPS norm-spike UAF guard & bs_drop_raw guard verified)\n";
}

static void test_mmap_dynamic_lifecycle_to_empty() {
    std::cout << "[TEST 39] C-ABI mmap(PROT_READ) -> remove -> add -> compact -> 100% delete -> empty search...\n";
    constexpr size_t N = 128;
    constexpr size_t D = 64;
    constexpr size_t Q = 4;
    constexpr size_t K = 5;
    std::mt19937 rng(39391U);
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    std::vector<float> xb(N * D), xadd(16 * D), xq(Q * D);
    for (float& v : xb) v = gauss(rng);
    for (float& v : xadd) v = gauss(rng);
    for (float& v : xq) v = gauss(rng);

    const std::string path = "/tmp/bitstrata_v60_mmap_dyn.bstr";
    {
        bs_index_t* src = bs_create_ex(static_cast<int>(D), 0, "pipnn", "auto", 4, 2.2f, "l2");
        check_true(src != nullptr, bs_last_error());
        check_true(bs_fit(src, xb.data(), N, 2) == 0, bs_last_error());
        check_true(bs_save(src, path.c_str()) == 0, bs_last_error());
        bs_destroy(src);
    }

    bs_index_t* idx = bs_create_ex(static_cast<int>(D), 0, "pipnn", "auto", 4, 2.2f, "l2");
    check_true(bs_load_mmap(idx, path.c_str(), nullptr, 0, 1) == 0, bs_last_error());

    // Mutate mmap-loaded index: remove, add, compact, then delete 100% and compact.
    std::vector<uint64_t> del_first = {0, 1, 2, 3, 4, 5};
    check_true(bs_remove(idx, del_first.data(), del_first.size()) == 0, bs_last_error());
    uint64_t add_start = 0;
    check_true(bs_add(idx, xadd.data(), 16, &add_start) == 0, bs_last_error());
    check_true(bs_compact(idx, 2) == 0, bs_last_error());

    uint64_t live = 0;
    check_true(bs_live_count(idx, &live) == 0 && live == (N - 6 + 16), "Post-compact live count mismatch");

    // Delete 100% of remaining vectors (compact preserves original external IDs).
    std::vector<uint64_t> all_ids;
    all_ids.reserve(live);
    for (uint64_t i = 6; i < N; ++i) all_ids.push_back(i);
    for (uint64_t i = 0; i < 16; ++i) all_ids.push_back(add_start + i);
    check_true(bs_remove(idx, all_ids.data(), all_ids.size()) == 0, bs_last_error());
    check_true(bs_compact(idx, 2) == 0, bs_last_error());
    check_true(bs_live_count(idx, &live) == 0 && live == 0, "Expected 0 live vectors after 100% delete");

    std::vector<uint32_t> ids(Q * K, 0);
    std::vector<float> dists(Q * K, 0.0f);
    check_true(bs_search(idx, xq.data(), Q, K, 32, 0, "none", 1, 2, ids.data(), dists.data()) == 0,
               bs_last_error());
    for (size_t i = 0; i < Q * K; ++i) {
        check_true(ids[i] == std::numeric_limits<uint32_t>::max() &&
                       std::isinf(dists[i]) && dists[i] > 0.0f,
                   "Empty index search must return (UINT32_MAX, +inf) sentinels");
    }

    bs_destroy(idx);
    std::remove(path.c_str());
    std::cout << "  PASS (mmap PROT_READ -> remove/add/compact -> 100% delete -> sentinels verified)\n";
}

static void test_odd_dims_x_metrics_v6() {
    std::cout << "[TEST 40] Odd dims {1,3,7,17,33,65,129,257} x {l2,cosine,ip} (FS32+PDX+MaxSim)...\n";
    const size_t dims[] = {1, 3, 7, 17, 33, 65, 129, 257};
    const Metric metrics[] = {Metric::L2, Metric::Cosine, Metric::IP};
    constexpr size_t N = 96;
    constexpr size_t Q = 6;
    constexpr uint32_t K = 5;

    std::mt19937 rng(40401U);
    std::normal_distribution<float> gauss(0.0f, 1.0f);

    for (size_t dim : dims) {
        VectorSetF32 base, queries;
        base.count = N; base.dim = dim; base.data.resize(N * dim);
        queries.count = Q; queries.dim = dim; queries.data.resize(Q * dim);
        for (float& v : base.data) v = gauss(rng);
        for (float& v : queries.data) v = gauss(rng);

        for (Metric metric : metrics) {
            HubGraphConfig hc;
            hc.R = 16; hc.L_build = 32; hc.builder = BuilderKind::PiPNN;
            hc.metric = metric; hc.build_nested8 = true; hc.build_threads = 2;
            hc.fastscan_mode = FastScanMode::On;
            HubGraphIndex g;
            (void)g.build(base.data.data(), N, dim, hc);

            GraphSearchConfig gc;
            gc.k = K; gc.ef_min = 32; gc.ef_max = 64; gc.patience = 16;
            gc.adaptive_ef = false; gc.rerank_k = 16; gc.rerank_mode = RerankMode::Fp32;
            gc.fastscan_mode = FastScanMode::On; gc.threads = 2;
            std::vector<Candidate> out;
            (void)g.search_batch(queries, gc, out, nullptr, base.data.data());
            for (const auto& c : out) {
                check_true(c.id < N && std::isfinite(c.dist), "Odd-dim FastScan-32 search produced bad output");
            }

            // MaxSim sanity (12 docs x 8 tokens = 96).
            std::vector<uint64_t> doc_offs(13);
            for (size_t i = 0; i <= 12; ++i) doc_offs[i] = static_cast<uint64_t>(i * 8U);
            g.set_doc_offsets(doc_offs.data(), 12);
            uint32_t dids[K]{};
            float dscores[K]{};
            g.search_multivector(queries.data.data(), 2, K, 16, 32, 2, dids, dscores, base.data.data());
            for (uint32_t j = 0; j < K; ++j) {
                check_true(dids[j] < 12U && std::isfinite(dscores[j]),
                           "Odd-dim MaxSim produced invalid doc_id/score");
            }

            // PDX progressive scan sanity on L2.
            if (metric == Metric::L2) {
                PdxIndex pdx;
                g.build_pdx_index(base.data.data(), N, dim, pdx);
                check_true(pdx.num_vectors() == N, "Odd-dim PdxIndex vector count mismatch");
                const size_t d_pad = pdx.d_pad();
                std::vector<float> q_rot(d_pad, 0.0f);
                std::vector<int8_t> q_i8(d_pad, 0);
                for (size_t d = 0; d < dim; ++d) {
                    q_rot[d] = queries.data[d];
                    q_i8[d] = static_cast<int8_t>(std::clamp<long>(std::lrintf(queries.data[d] * 32.0f), -127L, 127L));
                }
                Candidate topk[K]{};
                const auto st = pdx.scan_progressive(q_rot.data(), q_i8.data(), 1.0f / 32.0f,
                                                     1.0f, K, 4.0f, nullptr, 0, topk);
                check_true(st.candidates_checked == N && topk[0].id < N,
                           "Odd-dim PDX scan produced invalid output");
            }
        }
    }
    std::cout << "  PASS (24 odd-dim x metric combos with FastScan-32 + PDX + MaxSim verified)\n";
}

static void test_zero_bloat_fastscan_auto() {
    std::cout << "[TEST 41] Zero-bloat fastscan=auto (D=128 -> 0 B, D=384+ -> >0 B, On/Off overrides, BSTRv600 round-trip)...\n";
    auto make_ds = [](size_t n, size_t d, size_t q, uint32_t seed) {
        SyntheticConfig sc;
        sc.num_base = n;
        sc.num_queries = q;
        sc.dim = d;
        sc.num_clusters = 16;
        sc.cluster_spread = 1.0f;
        sc.intra_std = 0.65f;
        sc.anisotropy_ratio = 4.0f;
        sc.seed = seed;
        return generate_clustered_anisotropic(sc);
    };

    const auto ds128 = make_ds(512, 128, 16, 41411U);
    const auto ds384 = make_ds(512, 384, 16, 41412U);

    auto run_case = [](const SyntheticDataset& ds, FastScanMode mode, bool expect_fs, const char* path, const char* label) {
        HubGraphConfig hc;
        hc.R = 24; hc.L_build = 64; hc.builder = BuilderKind::PiPNN;
        hc.build_nested8 = true; hc.build_threads = 4;
        hc.fastscan_mode = mode;
        HubGraphIndex g;
        (void)g.build(ds.base.data.data(), ds.base.count, ds.base.dim, hc);
        if (expect_fs) {
            check_true(g.has_inline_fastscan() && g.fastscan_bytes() > 0,
                       (std::string(label) + ": expected non-zero fastscan_bytes()").c_str());
        } else {
            check_true(!g.has_inline_fastscan() && g.fastscan_bytes() == 0,
                       (std::string(label) + ": expected zero fastscan_bytes()").c_str());
        }

        g.save_index(path);
        HubGraphIndex loaded;
        loaded.load_index(path, false);
        check_true(loaded.loaded_format_version() == kFormatVersionV600,
                   (std::string(label) + ": expected BSTRv600 on reload").c_str());
        check_true(loaded.has_inline_fastscan() == expect_fs && loaded.fastscan_bytes() == g.fastscan_bytes(),
                   (std::string(label) + ": reload fastscan_bytes mismatch").c_str());

        GraphSearchConfig gc;
        gc.k = 10; gc.ef_min = 32; gc.ef_max = 64; gc.patience = 16;
        gc.adaptive_ef = false; gc.rerank_k = 24; gc.rerank_mode = RerankMode::Fp32;
        gc.fastscan_mode = mode; gc.threads = 4;
        std::vector<Candidate> r0, r1;
        const auto m0 = g.search_batch(ds.queries, gc, r0, nullptr, ds.base.data.data());
        const auto m1 = loaded.search_batch(ds.queries, gc, r1, nullptr, ds.base.data.data());
        check_true(m0.checksum == m1.checksum, (std::string(label) + ": save/load checksum mismatch").c_str());
        std::remove(path);
        return g.fastscan_bytes();
    };

    const size_t b_128_auto = run_case(ds128, FastScanMode::Auto, false, "/tmp/bs_t41_128_auto.bstr", "D=128 Auto");
    const size_t b_128_on   = run_case(ds128, FastScanMode::On,   true,  "/tmp/bs_t41_128_on.bstr",   "D=128 On");
    const size_t b_384_auto = run_case(ds384, FastScanMode::Auto, true,  "/tmp/bs_t41_384_auto.bstr", "D=384 Auto");
    const size_t b_384_off  = run_case(ds384, FastScanMode::Off,  false, "/tmp/bs_t41_384_off.bstr",  "D=384 Off");

    std::cout << "  D=128: auto=" << b_128_auto << " B, on=" << b_128_on << " B"
              << " | D=384: auto=" << b_384_auto << " B, off=" << b_384_off << " B\n";
    std::cout << "  PASS (zero-bloat fastscan=auto policy & BSTRv600 round-trip verified)\n";
}

static void test_high_d_960_fastscan_prefetch_determinism() {
    std::cout << "[TEST 42] High-D D=960 FastScan-32 + MAD-ANNS 2-stage prefetch (1T==8T==rev, recall eq)...\n";
    SyntheticConfig sc;
    sc.num_base = 1024;
    sc.num_queries = 48;
    sc.dim = 960;
    sc.num_clusters = 16;
    sc.cluster_spread = 1.0f;
    sc.intra_std = 0.65f;
    sc.anisotropy_ratio = 5.0f;
    sc.seed = 42421U;
    const auto ds = generate_clustered_anisotropic(sc);
    const auto gt = compute_exact_gt(ds.base, ds.queries, 10);

    HubGraphConfig hc;
    hc.R = 32; hc.L_build = 80; hc.builder = BuilderKind::PiPNN;
    hc.build_nested8 = true; hc.build_threads = 4;
    hc.fastscan_mode = FastScanMode::Auto;
    HubGraphIndex g;
    (void)g.build(ds.base.data.data(), ds.base.count, sc.dim, hc);
    check_true(g.has_inline_fastscan() && g.fastscan_bytes() > 0,
               "Expected inline FastScan-32 to be enabled automatically at D=960");

    GraphSearchConfig gc;
    gc.k = 10; gc.ef_min = 64; gc.ef_max = 128; gc.patience = 24;
    gc.adaptive_ef = false; gc.rerank_k = 32; gc.rerank_mode = RerankMode::Fp32;
    gc.prefilter = PrefilterMode::Auto;
    gc.fastscan_mode = FastScanMode::Auto;

    std::vector<Candidate> r1, r8, rrev, roff;
    gc.threads = 1;
    const auto m1 = g.search_batch(ds.queries, gc, r1, &gt, ds.base.data.data());
    gc.threads = 8;
    const auto m8 = g.search_batch(ds.queries, gc, r8, &gt, ds.base.data.data());

    VectorSetF32 rev_q;
    rev_q.count = ds.queries.count;
    rev_q.dim = ds.queries.dim;
    rev_q.data.resize(ds.queries.data.size());
    for (size_t i = 0; i < rev_q.count; ++i) {
        const size_t src_i = rev_q.count - 1U - i;
        std::memcpy(rev_q.data.data() + i * rev_q.dim,
                    ds.queries.data.data() + src_i * rev_q.dim,
                    rev_q.dim * sizeof(float));
    }
    (void)g.search_batch(rev_q, gc, rrev, nullptr, ds.base.data.data());
    bool rev_ok = true;
    for (size_t i = 0; i < rev_q.count; ++i) {
        const size_t src_i = rev_q.count - 1U - i;
        for (size_t j = 0; j < gc.k; ++j) {
            const auto& a = r1[src_i * gc.k + j];
            const auto& b = rrev[i * gc.k + j];
            if (a.id != b.id || std::memcmp(&a.dist, &b.dist, sizeof(float)) != 0) {
                rev_ok = false;
            }
        }
    }
    check_true(m1.checksum == m8.checksum, "D=960 FastScan-32 Auto 1T != 8T");
    check_true(rev_ok, "D=960 FastScan-32 Auto reversed query order mismatch");

    gc.fastscan_mode = FastScanMode::Off;
    gc.threads = 8;
    const auto moff = g.search_batch(ds.queries, gc, roff, &gt, ds.base.data.data());
    const double diff = std::fabs(m8.recall_at_k - moff.recall_at_k);
    check_true(diff <= 0.01, "D=960 FastScan-32 Auto recall diverged > 0.01 vs Off");

    // Also confirm Nested8 Stage-2 prefetch path is deterministic on D=960.
    gc.fastscan_mode = FastScanMode::Auto;
    gc.rerank_mode = RerankMode::Nested8;
    gc.threads = 1;
    std::vector<Candidate> rn1, rn8;
    const auto mn1 = g.search_batch(ds.queries, gc, rn1, &gt, nullptr);
    gc.threads = 8;
    const auto mn8 = g.search_batch(ds.queries, gc, rn8, &gt, nullptr);
    check_true(mn1.checksum == mn8.checksum, "D=960 Nested8 prefetch 1T != 8T");

    std::cout << "  D=960 FS32=Auto: bytes=" << g.fastscan_bytes()
              << "  R@10=" << std::fixed << std::setprecision(4) << m8.recall_at_k
              << "  QPS(8T)=" << std::setprecision(1) << m8.qps
              << " | Off: R@10=" << std::setprecision(4) << moff.recall_at_k
              << "  QPS(8T)=" << std::setprecision(1) << moff.qps
              << " | N8 R@10=" << std::setprecision(4) << mn8.recall_at_k
              << "  1T==8T==rev=PASS\n";
    std::cout << "  PASS (high-D D=960 FastScan-32 + 2-stage prefetch verified)\n";
}

int main() {
    std::cout << "=== BitStrata v6.1 (v3.0.0) Verification Suite ===\n";
    test_fht_kac_orthogonality();
    test_kernel_bit_exactness();
    test_ex3_packing_and_msb_consistency();
    test_forensic_faiss_bug_audit();
    test_multithread_determinism();
    test_pure_4bit_recall();
    test_optimal_clipping_t_star();
    test_ginger_compressed_csr();
    test_hub_graph_determinism();
    test_hub_selective_memory();
    test_binary_save_load_roundtrip();
    test_elastic_ef_activation();
    test_nibble_4bit_simd_and_monotonic_recall();
    test_l1_visited_and_direct_cold();
    test_d1024_simd_saturation_stress();
    test_turboslice_and_elastic_parity();
    test_nested8_rerank_and_determinism();
    test_pipnn_determinism_and_bstrv400_compat();
    test_streaming_pipnn_and_c_api();
    test_degenerate_data_stress();
    test_weird_dims_and_tiny_graphs();
    test_corrupt_bstr_fuzzing();
    test_l1_visited_wraparound_and_high_ef();
    test_c_api_hostile_lifecycle_abuse();
    test_native_cosine_metric();
    test_native_ip_mips_metric();
    test_vertex_reordering_determinism();
    test_filtered_anns_selectivity_sweep();
    test_dynamic_add_remove_compact();
    test_bstrv500_mmap_and_legacy_compat();
    test_c_api_v5_hostile_and_roundtrip();
    test_static_l2_hotloop_sanity();
    test_fastscan32_bit_exactness();
    test_fastscan32_graph_determinism_and_qps();
    test_pdx_vertical_pruning();
    test_multivector_colbert_maxsim();
    test_bstrv600_persistence_and_compat();
    test_c_api_bs_add_mips_spike_and_guards();
    test_mmap_dynamic_lifecycle_to_empty();
    test_odd_dims_x_metrics_v6();
    test_zero_bloat_fastscan_auto();
    test_high_d_960_fastscan_prefetch_determinism();

    if (g_failures > 0) {
        std::cerr << "\nFAILED with " << g_failures << " failure(s).\n";
        return 1;
    }
    std::cout << "\nALL 42 VERIFICATION SUITES PASSED (0 failures).\n";
    return 0;
}
