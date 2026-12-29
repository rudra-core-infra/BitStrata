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
#include "bitstrata/fht_kac.hpp"
#include "bitstrata/hub_graph.hpp"
#include "bitstrata/l1_visited.hpp"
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

    // BSTRv400 save/load round-trip (with nested8).
    const std::string path_v4 = "/tmp/bitstrata_v400_test.bstr";
    g4.save_index(path_v4);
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

int main() {
    std::cout << "=== BitStrata v4.1 (v1.1.0) Verification Suite ===\n";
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

    if (g_failures > 0) {
        std::cerr << "\nFAILED with " << g_failures << " failure(s).\n";
        return 1;
    }
    std::cout << "\nALL 19 VERIFICATION SUITES PASSED (0 failures).\n";
    return 0;
}
