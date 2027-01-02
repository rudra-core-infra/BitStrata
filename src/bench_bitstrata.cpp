#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "bitstrata/dataset_io.hpp"
#include "bitstrata/hub_graph.hpp"
#include "bitstrata/progressive_scanner.hpp"
#include "bitstrata/rabitq_codec.hpp"
#include "bitstrata/simd_kernels.hpp"

using namespace bitstrata;

static KernelKind parse_kernel(const std::string& s) {
    if (s == "scalar") return KernelKind::Scalar;
    if (s == "split256") return KernelKind::Split256;
    if (s == "vpopcnt") return KernelKind::Vpopcnt;
    if (s == "auto") return KernelKind::Auto;
    throw std::invalid_argument("Unknown kernel: " + s);
}

static DirectCold4BitMode parse_direct_cold(const std::string& s) {
    if (s == "auto") return DirectCold4BitMode::Auto;
    if (s == "0" || s == "off") return DirectCold4BitMode::Off;
    if (s == "1" || s == "on") return DirectCold4BitMode::On;
    throw std::invalid_argument("Unknown --direct-cold mode: " + s);
}

static FastScanMode parse_fastscan_mode(const std::string& s) {
    if (s == "auto") return FastScanMode::Auto;
    if (s == "0" || s == "off" || s == "false") return FastScanMode::Off;
    if (s == "1" || s == "on" || s == "true") return FastScanMode::On;
    throw std::invalid_argument("Unknown --fastscan mode: " + s + " (expected auto|1|0)");
}

static const char* fastscan_mode_name(FastScanMode m) noexcept {
    switch (m) {
        case FastScanMode::Auto: return "auto";
        case FastScanMode::On:   return "1";
        case FastScanMode::Off:  return "0";
    }
    return "auto";
}

static PrefilterMode parse_prefilter(const std::string& s) {
    if (s == "auto") return PrefilterMode::Auto;
    if (s == "turboslice") return PrefilterMode::TurboSlice;
    if (s == "plane0") return PrefilterMode::Plane0;
    if (s == "none") return PrefilterMode::None;
    throw std::invalid_argument("Unknown --prefilter mode: " + s);
}

static RerankMode parse_rerank_mode(const std::string& s) {
    if (s == "auto") return RerankMode::Auto;
    if (s == "fp32") return RerankMode::Fp32;
    if (s == "nested8") return RerankMode::Nested8;
    if (s == "none") return RerankMode::None;
    throw std::invalid_argument("Unknown --rerank-mode: " + s);
}

static BuilderKind parse_builder(const std::string& s) {
    if (s == "pipnn") return BuilderKind::PiPNN;
    if (s == "vamana") return BuilderKind::Vamana;
    throw std::invalid_argument("Unknown --builder: " + s);
}

static Metric parse_metric_cli(const std::string& s) {
    Metric m = Metric::L2;
    if (!parse_metric_str(s.c_str(), m)) {
        throw std::invalid_argument("Unknown --metric: " + s + " (expected l2|cosine|ip)");
    }
    return m;
}

static void print_flat_header() {
    std::cout << "| Kernel   |    D | Bq | T | ns/32-vecs |      QPS | Recall@10 | Tail-P99 R@10 | Survivor% | Bytes Saved% | VmRSS MiB |\n";
    std::cout << "|----------|-----:|---:|--:|-----------:|---------:|----------:|--------------:|----------:|-------------:|----------:|\n";
}

static void print_flat_row(const char* kernel, size_t dim, uint32_t bq, uint32_t threads,
                           const SearchMetrics& m) {
    std::cout << "| " << std::left << std::setw(8) << kernel << " | "
              << std::right << std::setw(4) << dim << " | "
              << std::setw(2) << bq << " | "
              << std::setw(1) << threads << " | "
              << std::fixed << std::setprecision(1) << std::setw(10) << m.ns_per_block32 << " | "
              << std::setprecision(1) << std::setw(8) << m.qps << " | "
              << std::setprecision(4) << std::setw(9) << m.recall_at_k << " | "
              << std::setprecision(4) << std::setw(13) << m.tail_p99_recall_at_k << " | "
              << std::setprecision(2) << std::setw(8) << m.survivor_rate_pct << "% | "
              << std::setprecision(2) << std::setw(11) << m.bytes_saved_pct << "% | "
              << std::setprecision(1) << std::setw(9) << m.vm_rss_mib << " |\n";
}

static void print_pareto_header() {
    std::cout << "| Config                     | T |      QPS |  Avg us |  P99 us |  R@10  | TailP99 | Avg Hops | HubHit% | Stage2% | IdxMiB | VmRSS |\n";
    std::cout << "|----------------------------|--:|---------:|--------:|--------:|-------:|--------:|---------:|--------:|--------:|-------:|------:|\n";
}

static void print_pareto_row(const char* label, uint32_t threads,
                             const HubIndexMemory& mem, const GraphSearchMetrics& m) {
    const double to_mib = 1.0 / (1024.0 * 1024.0);
    std::cout << "| " << std::left << std::setw(26) << label << " | "
              << std::right << std::setw(1) << threads << " | "
              << std::fixed << std::setprecision(1) << std::setw(8) << m.qps << " | "
              << std::setw(7) << m.avg_us << " | "
              << std::setw(7) << m.p99_us << " | "
              << std::setprecision(4) << std::setw(6) << m.recall_at_k << " | "
              << std::setw(7) << m.tail_p99_recall_at_k << " | "
              << std::setprecision(1) << std::setw(8) << m.avg_hops << " | "
              << std::setw(6) << m.hub_hit_pct << "% | "
              << std::setw(6) << m.stage2_ratio_pct << "% | "
              << std::setprecision(2) << std::setw(6) << (mem.total_index_bytes * to_mib) << " | "
              << std::setprecision(1) << std::setw(5) << m.vm_rss_mib << " |\n";
}

static void print_graph_header() {
    std::cout << "| Config                     | BuildS | Plane0 | Plane1 | HubColC |   CSR | IdxMiB |      QPS |  Avg us |  P99 us |  R@10  | TailP99 |  Hops |  HubHit | Stage2% | VmRSS  |\n";
    std::cout << "|----------------------------|-------:|-------:|-------:|--------:|------:|-------:|---------:|--------:|--------:|-------:|--------:|------:|--------:|--------:|-------:|\n";
}

static void print_graph_summary(const HubIndexMemory& mem, const GraphSearchMetrics& m,
                                const char* label) {
    const double to_mib = 1.0 / (1024.0 * 1024.0);
    std::cout << "| " << std::left << std::setw(26) << label << " | "
              << std::right << std::fixed << std::setprecision(2)
              << std::setw(6) << m.build_seconds << " | "
              << std::setw(6) << (mem.plane0_bytes * to_mib) << " | "
              << std::setw(6) << (mem.plane1_bytes * to_mib) << " | "
              << std::setw(7) << (mem.hub_coloc_bytes * to_mib) << " | "
              << std::setw(5) << (mem.csr_bytes * to_mib) << " | "
              << std::setw(6) << (mem.total_index_bytes * to_mib) << " | "
              << std::setprecision(1) << std::setw(8) << m.qps << " | "
              << std::setw(7) << m.avg_us << " | "
              << std::setw(7) << m.p99_us << " | "
              << std::setprecision(4) << std::setw(6) << m.recall_at_k << " | "
              << std::setw(7) << m.tail_p99_recall_at_k << " | "
              << std::setprecision(1) << std::setw(5) << m.avg_hops << " | "
              << std::setw(6) << m.hub_hit_pct << "% | "
              << std::setw(6) << m.stage2_ratio_pct << "% | "
              << std::setw(6) << m.vm_rss_mib << " |\n";
}

static int run_shootout(size_t n_base, size_t n_queries) {
    const size_t dims[] = {128, 768, 960, 1536};
    const uint32_t bqs[] = {2, 4};
    const uint32_t thread_counts[] = {1, 8};
    const KernelKind kernels[] = {KernelKind::Scalar, KernelKind::Split256, KernelKind::Vpopcnt};

    std::cout << "# BitStrata v6.0 Dual-Path SIMD Flat Shootout\n";
    std::cout << "Config: N=" << n_base << ", Q=" << n_queries << ", k=10, clipping=t*\n\n";
    print_flat_header();

    for (size_t dim : dims) {
        SyntheticConfig scfg;
        scfg.num_base = n_base;
        scfg.num_queries = n_queries;
        scfg.dim = dim;
        scfg.num_clusters = 64;
        scfg.seed = static_cast<uint32_t>(1000 + dim);

        const auto ds = generate_clustered_anisotropic(scfg);
        const auto gt = compute_exact_gt(ds.base, ds.queries, 10);

        RaBitQIndex idx;
        idx.build(ds.base.data.data(), ds.base.count, dim);

        for (uint32_t bq : bqs) {
            for (uint32_t threads : thread_counts) {
                for (KernelKind kk : kernels) {
                    SearchConfig cfg;
                    cfg.k = 10;
                    cfg.b_q = bq;
                    cfg.kernel = kk;
                    cfg.threads = threads;
                    std::vector<Candidate> results;
                    const SearchMetrics m = search_batch(idx, ds.queries, cfg, results, &gt);
                    print_flat_row(kernel_name(kk), dim, bq, threads, m);
                }
            }
        }
    }
    return 0;
}

static int run_pareto_sweep(const HubGraphIndex& graph,
                            const VectorSetF32& queries,
                            const GroundTruthI32* gt,
                            const float* raw_fp32,
                            const GraphSearchConfig& base_cfg) {
    const uint32_t efs[] = {32, 48, 64, 96, 128, 192};
    const auto mem = graph.index_memory_bytes();

    std::cout << "# BitStrata v6.1 Pareto Sweep (PiPNN + FastScan-32 + MAD-ANNS Prefetch + TurboSlice + Nested8 + Fixed Elastic)\n";
    std::cout << "Config: N=" << graph.num_vectors() << ", D=" << graph.dim()
              << ", metric=" << metric_name(graph.metric())
              << ", Q=" << queries.count << ", k=" << base_cfg.k
              << ", builder=" << builder_name(graph.builder_kind())
              << ", R=" << graph.degree()
              << ", fastscan=" << fastscan_mode_name(base_cfg.fastscan_mode)
              << " (active=" << (resolve_fastscan(base_cfg.fastscan_mode, graph.dim()) && graph.has_inline_fastscan() ? "1" : "0") << ")"
              << ", prefilter=" << prefilter_name(base_cfg.prefilter)
              << ", slice_z=" << std::fixed << std::setprecision(2) << base_cfg.slice_z
              << ", T=" << base_cfg.threads << ", hubs=" << mem.num_hubs << "\n\n";
    print_pareto_header();

    std::vector<Candidate> res;
    for (uint32_t ef : efs) {
        GraphSearchConfig gc = base_cfg;
        gc.ef_max = ef;
        gc.ef_min = std::min<uint32_t>(32U, ef);
        gc.adaptive_ef = true;
        gc.rerank_k = 0;
        const auto m0 = graph.search_batch(queries, gc, res, gt, nullptr);
        const std::string lbl0 = "ef=" + std::to_string(ef) + " elastic r0";
        print_pareto_row(lbl0.c_str(), gc.threads, mem, m0);

        if (raw_fp32 != nullptr) {
            gc.rerank_k = 32;
            gc.rerank_mode = RerankMode::Fp32;
            const auto mr = graph.search_batch(queries, gc, res, gt, raw_fp32);
            const std::string lblr = "ef=" + std::to_string(ef) + " elastic r32";
            print_pareto_row(lblr.c_str(), gc.threads, mem, mr);
        } else if (graph.codec().has_nested8()) {
            gc.rerank_k = 32;
            gc.rerank_mode = RerankMode::Nested8;
            const auto mn = graph.search_batch(queries, gc, res, gt, nullptr);
            const std::string lbln = "ef=" + std::to_string(ef) + " nested8 r32";
            print_pareto_row(lbln.c_str(), gc.threads, mem, mn);
        }
    }
    return 0;
}

static int run_graph_ablation(const std::string& base_path,
                              const std::string& query_path,
                              const std::string& gt_path,
                              size_t syn_n,
                              size_t syn_q,
                              size_t syn_d,
                              uint32_t threads,
                              float gate_gamma,
                              float slice_z,
                              uint32_t degree,
                              FastScanMode fastscan_mode) {
    VectorSetF32 base;
    VectorSetF32 queries;
    GroundTruthI32 gt;

    if (!base_path.empty() && !query_path.empty()) {
        base = load_fvecs(base_path);
        queries = load_fvecs(query_path);
        gt = !gt_path.empty() ? load_ivecs(gt_path) : compute_exact_gt(base, queries, 10);
    } else {
        SyntheticConfig sc;
        sc.num_base = syn_n;
        sc.num_queries = syn_q;
        sc.dim = syn_d;
        sc.num_clusters = 32;
        sc.cluster_spread = 1.0f;
        sc.intra_std = 0.7f;
        sc.anisotropy_ratio = 6.0f;
        sc.ood_query_shift = 0.2f;
        sc.seed = 2026U;
        auto ds = generate_clustered_anisotropic(sc);
        base = std::move(ds.base);
        queries = std::move(ds.queries);
        gt = compute_exact_gt(base, queries, 10);
    }

    std::cout << "# BitStrata v6.1 Graph Ablation (PiPNN vs Vamana, FastScan-32 Auto, MAD-ANNS Prefetch, Nested8 vs FP32)\n";
    std::cout << "Config: N=" << base.count << ", D=" << base.dim
              << ", Q=" << queries.count << ", T=" << threads
              << ", fastscan=" << fastscan_mode_name(fastscan_mode)
              << " (active=" << (resolve_fastscan(fastscan_mode, base.dim) ? "1" : "0") << ")"
              << ", gate_gamma=" << std::fixed << std::setprecision(2) << gate_gamma
              << ", slice_z=" << slice_z << ", patience=14, k=10, clipping=t*\n\n";
    print_graph_header();

    std::vector<Candidate> res;

    // 1. PiPNN hr=0.00
    {
        HubGraphConfig hc;
        hc.R = degree;
        hc.L_build = 80;
        hc.hub_ratio = 0.0f;
        hc.build_threads = threads;
        hc.builder = BuilderKind::PiPNN;
        hc.build_nested8 = true;
        hc.fastscan_mode = fastscan_mode;
        HubGraphIndex g;
        (void)g.build(base.data.data(), base.count, base.dim, hc);
        const auto mem = g.index_memory_bytes();

        GraphSearchConfig gc;
        gc.k = 10; gc.b_q = 4; gc.kernel = KernelKind::Auto; gc.threads = threads;
        gc.ef_min = 32; gc.ef_max = 128; gc.patience = 14;
        gc.gate_gamma = gate_gamma; gc.slice_z = slice_z;
        gc.prefilter = PrefilterMode::Auto; gc.adaptive_ef = true;
        gc.fastscan_mode = fastscan_mode;
        auto m = g.search_batch(queries, gc, res, &gt, nullptr);
        print_graph_summary(mem, m, "hr=0.00 pipnn elastic r0");
    }

    // 2. PiPNN hr=0.15 (elastic r0, fixed128 r0, nested8 r32, fp32 r32)
    {
        HubGraphConfig hc;
        hc.R = degree;
        hc.L_build = 80;
        hc.hub_ratio = 0.15f;
        hc.build_threads = threads;
        hc.builder = BuilderKind::PiPNN;
        hc.build_nested8 = true;
        hc.fastscan_mode = fastscan_mode;
        HubGraphIndex g;
        (void)g.build(base.data.data(), base.count, base.dim, hc);
        const auto mem = g.index_memory_bytes();

        GraphSearchConfig gc;
        gc.k = 10; gc.b_q = 4; gc.kernel = KernelKind::Auto; gc.threads = threads;
        gc.ef_min = 32; gc.ef_max = 128; gc.patience = 14;
        gc.gate_gamma = gate_gamma; gc.slice_z = slice_z;
        gc.prefilter = PrefilterMode::Auto; gc.adaptive_ef = true;
        gc.fastscan_mode = fastscan_mode;
        auto m = g.search_batch(queries, gc, res, &gt, nullptr);
        print_graph_summary(mem, m, "hr=0.15 pipnn elastic r0");

        gc.adaptive_ef = false;
        auto mf = g.search_batch(queries, gc, res, &gt, nullptr);
        print_graph_summary(mem, mf, "hr=0.15 pipnn fixed128 r0");

        gc.adaptive_ef = true;
        gc.rerank_k = 32;
        gc.rerank_mode = RerankMode::Nested8;
        auto mn = g.search_batch(queries, gc, res, &gt, nullptr);
        print_graph_summary(mem, mn, "hr=0.15 pipnn nested8 r32");

        gc.rerank_mode = RerankMode::Fp32;
        auto mr = g.search_batch(queries, gc, res, &gt, base.data.data());
        print_graph_summary(mem, mr, "hr=0.15 pipnn fp32 r32");
    }

    // 3. Vamana hr=0.15 (A/B baseline build-time & recall comparison)
    {
        HubGraphConfig hc;
        hc.R = degree;
        hc.L_build = 80;
        hc.hub_ratio = 0.15f;
        hc.build_threads = threads;
        hc.builder = BuilderKind::Vamana;
        hc.build_nested8 = true;
        hc.fastscan_mode = fastscan_mode;
        HubGraphIndex g;
        (void)g.build(base.data.data(), base.count, base.dim, hc);
        const auto mem = g.index_memory_bytes();

        GraphSearchConfig gc;
        gc.k = 10; gc.b_q = 4; gc.kernel = KernelKind::Auto; gc.threads = threads;
        gc.ef_min = 32; gc.ef_max = 128; gc.patience = 14;
        gc.gate_gamma = gate_gamma; gc.slice_z = slice_z;
        gc.prefilter = PrefilterMode::Auto; gc.adaptive_ef = true;
        gc.fastscan_mode = fastscan_mode;
        auto m = g.search_batch(queries, gc, res, &gt, nullptr);
        print_graph_summary(mem, m, "hr=0.15 vamana elastic r0");
    }

    return 0;
}

static void print_usage(const char* prog) {
    std::cout << "Usage:\n"
              << "  " << prog << " --shootout [--n 100000] [--q 200]\n"
              << "  " << prog << " --graph-ablation [--fvecs b --query q --gt g] [--n 4096] [--d 128] [--q 80] [--threads 4] [--gate-gamma 1.15] [--slice-z 2.2] [--degree 0]\n"
              << "  " << prog << " --mode <flat|graph> [--fvecs base.fvecs] --query query.fvecs [--gt gt.ivecs]\n"
              << "       [--save-index idx.bstr] [--load-index idx.bstr] [--pareto-sweep]\n"
              << "       --k 10 --bq <2|4> --kernel <scalar|split256|vpopcnt|auto> --threads <1|8>\n"
              << "       [--builder <pipnn|vamana>] [--metric <l2|cosine|ip>] [--degree <0|R>] [--polish-l 0] [--hub-ratio 0.15]\n"
              << "       [--prefilter <auto|turboslice|plane0|none>] [--slice-z 2.2] [--direct-cold <auto|0|1>] [--fastscan <auto|1|0>]\n"
              << "       [--rerank-mode <auto|fp32|nested8|none>] [--rerank-k 0] [--drop-raw]\n"
              << "       [--ef-min 32] [--ef-max 128] [--fixed-ef N] [--gate-gamma 1.15] [--patience 14]\n";
}

int main(int argc, char** argv) {
    bool shootout = false;
    bool graph_ablation = false;
    bool pareto_sweep = false;
    bool drop_raw = false;
    std::string mode = "flat";
    size_t n_base = 10000;
    size_t n_queries = 100;
    size_t syn_dim = 128;
    std::string base_path;
    std::string query_path;
    std::string gt_path;
    std::string save_index_path;
    std::string load_index_path;
    SearchConfig flat_cfg;
    GraphSearchConfig graph_cfg;
    HubGraphConfig build_cfg;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--shootout") {
            shootout = true;
        } else if (arg == "--graph-ablation") {
            graph_ablation = true;
        } else if (arg == "--pareto-sweep") {
            pareto_sweep = true;
        } else if (arg == "--drop-raw") {
            drop_raw = true;
        } else if (arg == "--mode" && i + 1 < argc) {
            mode = argv[++i];
        } else if (arg == "--n" && i + 1 < argc) {
            n_base = std::strtoull(argv[++i], nullptr, 10);
        } else if (arg == "--q" && i + 1 < argc) {
            n_queries = std::strtoull(argv[++i], nullptr, 10);
        } else if (arg == "--d" && i + 1 < argc) {
            syn_dim = std::strtoull(argv[++i], nullptr, 10);
        } else if (arg == "--fvecs" && i + 1 < argc) {
            base_path = argv[++i];
        } else if (arg == "--query" && i + 1 < argc) {
            query_path = argv[++i];
        } else if (arg == "--gt" && i + 1 < argc) {
            gt_path = argv[++i];
        } else if (arg == "--save-index" && i + 1 < argc) {
            save_index_path = argv[++i];
        } else if (arg == "--load-index" && i + 1 < argc) {
            load_index_path = argv[++i];
        } else if (arg == "--k" && i + 1 < argc) {
            const uint32_t k = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
            flat_cfg.k = k;
            graph_cfg.k = k;
        } else if (arg == "--bq" && i + 1 < argc) {
            const uint32_t bq = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
            flat_cfg.b_q = bq;
            graph_cfg.b_q = bq;
        } else if (arg == "--kernel" && i + 1 < argc) {
            const KernelKind kk = parse_kernel(argv[++i]);
            flat_cfg.kernel = kk;
            graph_cfg.kernel = kk;
        } else if (arg == "--threads" && i + 1 < argc) {
            const uint32_t t = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
            flat_cfg.threads = t;
            graph_cfg.threads = t;
        } else if (arg == "--hub-ratio" && i + 1 < argc) {
            build_cfg.hub_ratio = std::strtof(argv[++i], nullptr);
        } else if (arg == "--builder" && i + 1 < argc) {
            build_cfg.builder = parse_builder(argv[++i]);
        } else if (arg == "--metric" && i + 1 < argc) {
            build_cfg.metric = parse_metric_cli(argv[++i]);
        } else if (arg == "--degree" && i + 1 < argc) {
            build_cfg.R = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (arg == "--polish-l" && i + 1 < argc) {
            build_cfg.polish_l = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (arg == "--ef-min" && i + 1 < argc) {
            graph_cfg.ef_min = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (arg == "--ef-max" && i + 1 < argc) {
            graph_cfg.ef_max = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (arg == "--fixed-ef" && i + 1 < argc) {
            const uint32_t n = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
            graph_cfg.ef_min = n;
            graph_cfg.ef_max = n;
            graph_cfg.patience = n;
            graph_cfg.adaptive_ef = false;
        } else if (arg == "--refine-m" && i + 1 < argc) {
            graph_cfg.refine_m = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (arg == "--gate-gamma" && i + 1 < argc) {
            graph_cfg.gate_gamma = std::strtof(argv[++i], nullptr);
        } else if (arg == "--slice-z" && i + 1 < argc) {
            graph_cfg.slice_z = std::strtof(argv[++i], nullptr);
        } else if (arg == "--prefilter" && i + 1 < argc) {
            graph_cfg.prefilter = parse_prefilter(argv[++i]);
        } else if (arg == "--rerank-mode" && i + 1 < argc) {
            graph_cfg.rerank_mode = parse_rerank_mode(argv[++i]);
        } else if (arg == "--patience" && i + 1 < argc) {
            graph_cfg.patience = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (arg == "--direct-cold" && i + 1 < argc) {
            graph_cfg.direct_cold = parse_direct_cold(argv[++i]);
        } else if (arg == "--fastscan" && i + 1 < argc) {
            const FastScanMode fm = parse_fastscan_mode(argv[++i]);
            build_cfg.fastscan_mode = fm;
            graph_cfg.fastscan_mode = fm;
        } else if (arg == "--rerank-k" && i + 1 < argc) {
            graph_cfg.rerank_k = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (arg == "--legacy-det") {
            flat_cfg.legacy_deterministic_mode = true;
            graph_cfg.legacy_deterministic_mode = true;
        } else if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::cerr << "Unknown or incomplete option: " << arg << "\n";
            print_usage(argv[0]);
            return 1;
        }
    }

    if (shootout) {
        return run_shootout(n_base, n_queries);
    }
    if (graph_ablation) {
        return run_graph_ablation(base_path, query_path, gt_path, n_base, n_queries, syn_dim,
                                  graph_cfg.threads, graph_cfg.gate_gamma, graph_cfg.slice_z,
                                  build_cfg.R, graph_cfg.fastscan_mode);
    }

    if (pareto_sweep && mode == "graph" && !load_index_path.empty()) {
        HubGraphIndex graph;
        graph.load_index(load_index_path);
        VectorSetF32 queries;
        VectorSetF32 base;
        GroundTruthI32 gt;
        const GroundTruthI32* gt_ptr = nullptr;
        const float* raw_ptr = nullptr;

        if (!query_path.empty()) {
            queries = load_fvecs(query_path);
            if (!base_path.empty() && !drop_raw) {
                base = load_fvecs(base_path);
                raw_ptr = base.data.data();
            }
            if (!gt_path.empty()) {
                gt = load_ivecs(gt_path);
                gt_ptr = &gt;
            }
        } else {
            print_usage(argv[0]);
            return 1;
        }
        return run_pareto_sweep(graph, queries, gt_ptr, raw_ptr, graph_cfg);
    }

    if (mode == "graph" && pareto_sweep && base_path.empty()) {
        SyntheticConfig sc;
        sc.num_base = n_base;
        sc.num_queries = n_queries;
        sc.dim = syn_dim;
        sc.num_clusters = 32;
        sc.cluster_spread = 1.0f;
        sc.intra_std = 0.7f;
        sc.anisotropy_ratio = 6.0f;
        sc.ood_query_shift = 0.2f;
        sc.seed = 2026U;
        auto ds = generate_clustered_anisotropic(sc);
        const auto gt = compute_exact_gt(ds.base, ds.queries, graph_cfg.k);
        build_cfg.build_threads = graph_cfg.threads;
        HubGraphIndex graph;
        (void)graph.build(ds.base.data.data(), ds.base.count, ds.base.dim, build_cfg);
        return run_pareto_sweep(graph, ds.queries, &gt,
                                drop_raw ? nullptr : ds.base.data.data(), graph_cfg);
    }

    if (mode == "graph") {
        HubGraphIndex graph;
        VectorSetF32 base;
        if (!load_index_path.empty()) {
            graph.load_index(load_index_path);
            if (!base_path.empty() && !drop_raw && graph_cfg.rerank_k > 0 &&
                graph_cfg.rerank_mode != RerankMode::Nested8) {
                base = load_fvecs(base_path);
            }
        } else {
            if (base_path.empty()) {
                print_usage(argv[0]);
                return 1;
            }
            base = load_fvecs(base_path);
            build_cfg.build_threads = graph_cfg.threads;
            (void)graph.build(base.data.data(), base.count, base.dim, build_cfg);
            if (!save_index_path.empty()) {
                graph.save_index(save_index_path);
            }
        }
        if (query_path.empty()) {
            std::cout << "Saved index to " << save_index_path << "\n";
            return 0;
        }
        const VectorSetF32 queries = load_fvecs(query_path);
        GroundTruthI32 gt;
        const GroundTruthI32* gt_ptr = nullptr;
        if (!gt_path.empty()) {
            gt = load_ivecs(gt_path);
            gt_ptr = &gt;
        }
        const float* raw_ptr = base.data.empty() ? nullptr : base.data.data();
        if (drop_raw) {
            std::vector<float>().swap(base.data);
            raw_ptr = nullptr;
        }
        const auto mem = graph.index_memory_bytes();
        std::vector<Candidate> results;
        const auto m = graph.search_batch(queries, graph_cfg, results, gt_ptr, raw_ptr);
        print_graph_header();
        print_graph_summary(mem, m, drop_raw ? "graph (raw dropped)" : "graph");
        std::cout << "\nbuilder=" << builder_name(graph.builder_kind())
                  << "  metric=" << metric_name(graph.metric())
                  << "  reordered=" << (graph.is_reordered() ? "true" : "false")
                  << "  R=" << graph.degree()
                  << "  nested8_MiB=" << std::fixed << std::setprecision(2)
                  << (mem.nested8_bytes / (1024.0 * 1024.0))
                  << "  CSR_comp=" << mem.csr_compression_ratio << "x"
                  << "  hubs=" << mem.num_hubs
                  << "  cold=" << mem.num_cold
                  << "  Stage2/q=" << std::setprecision(1) << m.avg_stage2_per_query
                  << "  VmHWM_MiB=" << m.vm_hwm_mib
                  << "  checksum=0x" << std::hex << m.checksum << std::dec << "\n";
        return 0;
    }

    if (base_path.empty() || query_path.empty()) {
        print_usage(argv[0]);
        return 1;
    }

    const VectorSetF32 base = load_fvecs(base_path);
    const VectorSetF32 queries = load_fvecs(query_path);
    GroundTruthI32 gt;
    const GroundTruthI32* gt_ptr = nullptr;
    if (!gt_path.empty()) {
        gt = load_ivecs(gt_path);
        gt_ptr = &gt;
    }

    RaBitQIndex idx;
    idx.build(base.data.data(), base.count, base.dim);
    std::vector<Candidate> results;
    const SearchMetrics m = search_batch(idx, queries, flat_cfg, results, gt_ptr);

    print_flat_header();
    print_flat_row(kernel_name(resolve_kernel(flat_cfg.kernel, idx.d_pad())),
                   base.dim, flat_cfg.b_q, flat_cfg.threads, m);
    std::cout << "\navg_us=" << std::fixed << std::setprecision(2) << m.avg_us
              << "  p99_us=" << m.p99_us
              << "  false_prune%=" << m.false_prune_rate_pct
              << "  VmHWM_MiB=" << m.vm_hwm_mib
              << "  checksum=0x" << std::hex << m.checksum << std::dec << "\n";
    if (idx.d_pad() >= 128 && base.count >= 64) {
        PdxIndex pdx;
        pdx.build_with_codec(base.data.data(), base.count, base.dim, idx);
        const size_t d_pad = idx.d_pad();
        std::vector<float> q_rot(d_pad);
        std::vector<uint8_t> q_u(d_pad);
        std::vector<int8_t> q_i8(d_pad);
        std::vector<Candidate> topk(flat_cfg.k);
        uint64_t eval_d = 0, tot_d = 0;
        for (size_t qi = 0; qi < queries.count; ++qi) {
            const QueryQuantized qq = idx.prepare_query_i8(
                queries.row(qi), qi, 4U, false, q_rot.data(), q_u.data(), q_i8.data(), 0);
            const auto pst = pdx.scan_progressive(
                q_rot.data(), q_i8.data(), qq.q_scale, qq.norm_q,
                flat_cfg.k, 2.9f, nullptr, 0, topk.data());
            eval_d += pst.dims_evaluated;
            tot_d += pst.dims_total;
        }
        const double prune_pct = (tot_d > 0) ? (100.0 * (1.0 - static_cast<double>(eval_d) / static_cast<double>(tot_d))) : 0.0;
        std::cout << "pdx_dim_prune%=" << std::fixed << std::setprecision(1) << prune_pct << "\n";
    }
    return 0;
}
