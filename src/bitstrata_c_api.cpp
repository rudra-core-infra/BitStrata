#include "bitstrata/c_api.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <exception>
#include <limits>
#include <string>
#include <thread>
#include <vector>

#include "bitstrata/hub_graph.hpp"

struct bs_index {
    int dim = 0;
    int degree = 0;
    int bq = 4;
    float slice_z = 2.2f;
    bitstrata::Metric metric = bitstrata::Metric::L2;
    bitstrata::BuilderKind builder = bitstrata::BuilderKind::PiPNN;
    bitstrata::PrefilterMode prefilter = bitstrata::PrefilterMode::Auto;
    bitstrata::HubGraphIndex graph;
    std::vector<float> raw_fp32;  // Indexed by ext_id (size == next_ext_id * dim when present)
    bool fitted = false;
    bitstrata::FastScanMode fastscan = bitstrata::FastScanMode::Auto;
};

namespace {

thread_local std::string g_last_error;

void set_error(const char* msg) {
    g_last_error = (msg != nullptr) ? msg : "unknown error";
}

bool check_all_finite(const float* data, size_t count) noexcept {
    for (size_t i = 0; i < count; ++i) {
        if (!std::isfinite(data[i])) {
            return false;
        }
    }
    return true;
}

bool parse_builder(const char* s, bitstrata::BuilderKind& out) {
    if (s == nullptr || s[0] == '\0' || std::strcmp(s, "pipnn") == 0) {
        out = bitstrata::BuilderKind::PiPNN;
        return true;
    }
    if (std::strcmp(s, "vamana") == 0) {
        out = bitstrata::BuilderKind::Vamana;
        return true;
    }
    return false;
}

bool parse_prefilter(const char* s, bitstrata::PrefilterMode& out) {
    if (s == nullptr || s[0] == '\0' || std::strcmp(s, "auto") == 0) {
        out = bitstrata::PrefilterMode::Auto;
        return true;
    }
    if (std::strcmp(s, "turboslice") == 0) {
        out = bitstrata::PrefilterMode::TurboSlice;
        return true;
    }
    if (std::strcmp(s, "plane0") == 0) {
        out = bitstrata::PrefilterMode::Plane0;
        return true;
    }
    if (std::strcmp(s, "none") == 0) {
        out = bitstrata::PrefilterMode::None;
        return true;
    }
    return false;
}

bool parse_rerank_mode(const char* s, bitstrata::RerankMode& out) {
    if (s == nullptr || s[0] == '\0' || std::strcmp(s, "auto") == 0) {
        out = bitstrata::RerankMode::Auto;
        return true;
    }
    if (std::strcmp(s, "fp32") == 0) {
        out = bitstrata::RerankMode::Fp32;
        return true;
    }
    if (std::strcmp(s, "nested8") == 0) {
        out = bitstrata::RerankMode::Nested8;
        return true;
    }
    if (std::strcmp(s, "none") == 0) {
        out = bitstrata::RerankMode::None;
        return true;
    }
    return false;
}

uint32_t resolve_threads(int threads) {
    if (threads > 0) {
        return static_cast<uint32_t>(threads);
    }
    return std::min<uint32_t>(8U, std::max<uint32_t>(1U, std::thread::hardware_concurrency()));
}

int validate_search_common(const bs_index_t* idx, const float* xq, uint64_t nq,
                           int k, int ef, int rerank_k, const char* rerank_mode,
                           int threads, uint32_t* out_ids, float* out_dists,
                           bitstrata::RerankMode& rm_out) {
    if (idx == nullptr || !idx->fitted) {
        set_error("index is null or not fitted/loaded");
        return -1;
    }
    if (threads < 0) {
        set_error("threads must be >= 0");
        return -1;
    }
    if (k <= 0 || static_cast<size_t>(k) > bitstrata::GraphQueryWorkspace::kMaxK) {
        set_error("k out of valid range [1, 128]");
        return -1;
    }
    if (ef <= 0) {
        set_error("ef must be > 0");
        return -1;
    }
    if (rerank_k < 0) {
        set_error("rerank_k must be >= 0");
        return -1;
    }
    if (!parse_rerank_mode(rerank_mode, rm_out)) {
        set_error("invalid rerank_mode (expected 'auto', 'fp32', 'nested8', or 'none')");
        return -1;
    }
    if (nq == 0) {
        return 1;  // Early-out success for empty query batch
    }
    if (xq == nullptr || out_ids == nullptr || out_dists == nullptr) {
        set_error("null pointer passed to search");
        return -1;
    }
    const size_t nq_sz = static_cast<size_t>(nq);
    const size_t dim_sz = static_cast<size_t>(idx->dim);
    const size_t k_sz = static_cast<size_t>(k);
    if (nq_sz > std::numeric_limits<size_t>::max() / dim_sz ||
        nq_sz > std::numeric_limits<size_t>::max() / k_sz) {
        set_error("query buffer size overflows size_t in search");
        return -1;
    }
    if (!check_all_finite(xq, nq_sz * dim_sz)) {
        set_error("search rejected NaN/Inf query value");
        return -1;
    }
    return 0;
}

bitstrata::GraphSearchConfig make_search_config(const bs_index_t* idx, int k, int ef,
                                                int rerank_k, bitstrata::RerankMode rm,
                                                int fixed_ef, int threads) {
    bitstrata::GraphSearchConfig sc;
    sc.k = static_cast<uint32_t>(k);
    sc.b_q = static_cast<uint32_t>(idx->bq);
    sc.ef_max = std::clamp<uint32_t>(
        std::max<uint32_t>(sc.k, static_cast<uint32_t>(ef)),
        1U, static_cast<uint32_t>(bitstrata::GraphQueryWorkspace::kMaxEf));
    sc.ef_min = (fixed_ef != 0) ? sc.ef_max
                                : std::min<uint32_t>(sc.ef_max, std::max<uint32_t>(sc.k, 32U));
    sc.adaptive_ef = (fixed_ef == 0);
    sc.rerank_k = static_cast<uint32_t>(rerank_k);
    sc.rerank_mode = rm;
    sc.prefilter = idx->prefilter;
    sc.slice_z = idx->slice_z;
    sc.threads = resolve_threads(threads);
    sc.fastscan_mode = idx->fastscan;
    return sc;
}

}  // namespace

extern "C" {

bs_index_t* bs_create_ex(int dim, int degree, const char* builder,
                         const char* prefilter, int bq, float slice_z,
                         const char* metric) {
    try {
        if (dim <= 0 || dim > (1 << 20)) {
            set_error("dim must be in [1, 1048576]");
            return nullptr;
        }
        if (degree < 0 || degree > 64) {
            set_error("degree must be in [0, 64]");
            return nullptr;
        }
        if (bq != 2 && bq != 4) {
            set_error("bq must be 2 or 4");
            return nullptr;
        }
        if (!std::isfinite(slice_z) || slice_z < 0.0f) {
            set_error("slice_z must be finite and >= 0");
            return nullptr;
        }
        bitstrata::BuilderKind bk = bitstrata::BuilderKind::PiPNN;
        if (!parse_builder(builder, bk)) {
            set_error("invalid builder (expected 'pipnn' or 'vamana')");
            return nullptr;
        }
        bitstrata::PrefilterMode pm = bitstrata::PrefilterMode::Auto;
        if (!parse_prefilter(prefilter, pm)) {
            set_error("invalid prefilter (expected 'auto', 'turboslice', 'plane0', or 'none')");
            return nullptr;
        }
        bitstrata::Metric mk = bitstrata::Metric::L2;
        if (!bitstrata::parse_metric_str(metric, mk)) {
            set_error("invalid metric (expected 'l2', 'cosine', or 'ip')");
            return nullptr;
        }
        auto* idx = new bs_index();
        idx->dim = dim;
        idx->degree = degree;
        idx->bq = bq;
        idx->slice_z = slice_z;
        idx->metric = mk;
        idx->builder = bk;
        idx->prefilter = pm;
        g_last_error.clear();
        return idx;
    } catch (const std::exception& e) {
        set_error(e.what());
        return nullptr;
    } catch (...) {
        set_error("unexpected exception in bs_create_ex");
        return nullptr;
    }
}

bs_index_t* bs_create(int dim, int degree, const char* builder,
                      const char* prefilter, int bq, float slice_z) {
    return bs_create_ex(dim, degree, builder, prefilter, bq, slice_z, "l2");
}

void bs_destroy(bs_index_t* idx) {
    delete idx;
}

int bs_fit(bs_index_t* idx, const float* xb, uint64_t n, int threads) {
    try {
        if (idx == nullptr || xb == nullptr || n == 0) {
            set_error("invalid argument to bs_fit");
            return -1;
        }
        if (threads < 0) {
            set_error("threads must be >= 0");
            return -1;
        }
        if (n > static_cast<uint64_t>(0x7FFFFFFFU)) {
            set_error("n exceeds max supported 31-bit vector count");
            return -1;
        }
        const size_t n_sz = static_cast<size_t>(n);
        const size_t dim_sz = static_cast<size_t>(idx->dim);
        if (n_sz > std::numeric_limits<size_t>::max() / dim_sz) {
            set_error("n * dim overflows size_t in bs_fit");
            return -1;
        }
        const size_t total_floats = n_sz * dim_sz;
        if (!check_all_finite(xb, total_floats)) {
            set_error("bs_fit rejected NaN/Inf input value");
            return -1;
        }

        bitstrata::HubGraphConfig hc;
        hc.R = static_cast<uint32_t>(idx->degree);
        hc.builder = idx->builder;
        hc.build_nested8 = true;
        hc.build_threads = resolve_threads(threads);
        hc.metric = idx->metric;
        hc.enable_reordering = true;
        hc.fastscan_mode = idx->fastscan;

        // Build into temporary state so a failing re-fit leaves previous state intact.
        bitstrata::HubGraphIndex tmp_graph;
        (void)tmp_graph.build(xb, n_sz, dim_sz, hc);
        std::vector<float> tmp_raw(xb, xb + total_floats);

        idx->graph = std::move(tmp_graph);
        idx->raw_fp32 = std::move(tmp_raw);
        idx->fitted = true;
        g_last_error.clear();
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    } catch (...) {
        set_error("unexpected exception in bs_fit");
        return -1;
    }
}

int bs_set_fastscan(bs_index_t* idx, int enabled) {
    if (idx == nullptr) {
        set_error("index is null");
        return -1;
    }
    if (enabled < 0) {
        idx->fastscan = bitstrata::FastScanMode::Auto;
    } else if (enabled == 0) {
        idx->fastscan = bitstrata::FastScanMode::Off;
    } else {
        idx->fastscan = bitstrata::FastScanMode::On;
    }
    g_last_error.clear();
    return 0;
}

int bs_set_doc_offsets(bs_index_t* idx, const uint64_t* doc_offsets, uint64_t num_docs) {
    try {
        if (idx == nullptr || !idx->fitted) {
            set_error("index is null or not fitted/loaded");
            return -1;
        }
        if (num_docs > 0 && doc_offsets == nullptr) {
            set_error("doc_offsets is null while num_docs > 0");
            return -1;
        }
        idx->graph.set_doc_offsets(doc_offsets, static_cast<size_t>(num_docs));
        g_last_error.clear();
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    } catch (...) {
        set_error("unexpected exception in bs_set_doc_offsets");
        return -1;
    }
}

int bs_search_multivector(const bs_index_t* idx, const float* q_tokens,
                          uint64_t n_q_tokens, int k_docs,
                          int cand_per_token, int ef, int threads,
                          uint32_t* out_doc_ids, float* out_scores) {
    try {
        if (idx == nullptr || !idx->fitted) {
            set_error("index is null or not fitted/loaded");
            return -1;
        }
        if (!idx->graph.has_doc_offsets()) {
            set_error("doc_offsets not set; call bs_set_doc_offsets first");
            return -1;
        }
        if (n_q_tokens == 0) {
            set_error("n_q_tokens must be > 0");
            return -1;
        }
        if (k_docs <= 0 || cand_per_token <= 0 || ef <= 0 || threads < 0) {
            set_error("invalid k_docs/cand_per_token/ef/threads in bs_search_multivector");
            return -1;
        }
        if (q_tokens == nullptr || out_doc_ids == nullptr || out_scores == nullptr) {
            set_error("null pointer passed to bs_search_multivector");
            return -1;
        }
        const size_t nq_sz = static_cast<size_t>(n_q_tokens);
        const size_t dim_sz = static_cast<size_t>(idx->dim);
        if (nq_sz > std::numeric_limits<size_t>::max() / dim_sz) {
            set_error("q_tokens buffer size overflows size_t");
            return -1;
        }
        if (!check_all_finite(q_tokens, nq_sz * dim_sz)) {
            set_error("bs_search_multivector rejected NaN/Inf query token value");
            return -1;
        }
        const float* raw_ptr = idx->raw_fp32.empty() ? nullptr : idx->raw_fp32.data();
        idx->graph.search_multivector(
            q_tokens, nq_sz, static_cast<uint32_t>(k_docs),
            static_cast<uint32_t>(cand_per_token), static_cast<uint32_t>(ef),
            resolve_threads(threads), out_doc_ids, out_scores, raw_ptr);
        g_last_error.clear();
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    } catch (...) {
        set_error("unexpected exception in bs_search_multivector");
        return -1;
    }
}

int bs_search(const bs_index_t* idx, const float* xq, uint64_t nq,
              int k, int ef, int rerank_k, const char* rerank_mode,
              int fixed_ef, int threads,
              uint32_t* out_ids, float* out_dists) {
    try {
        bitstrata::RerankMode rm = bitstrata::RerankMode::Auto;
        const int vrc = validate_search_common(
            idx, xq, nq, k, ef, rerank_k, rerank_mode, threads, out_ids, out_dists, rm);
        if (vrc < 0) return -1;
        if (vrc > 0) {
            g_last_error.clear();
            return 0;
        }

        const auto sc = make_search_config(idx, k, ef, rerank_k, rm, fixed_ef, threads);
        const float* raw_ptr = idx->raw_fp32.empty() ? nullptr : idx->raw_fp32.data();
        const size_t nq_sz = static_cast<size_t>(nq);
        const size_t total = nq_sz * static_cast<size_t>(k);
        std::vector<bitstrata::Candidate> cands(total);
        idx->graph.search_batch_raw(xq, nq_sz, sc, cands.data(), raw_ptr);

        for (size_t i = 0; i < total; ++i) {
            out_ids[i] = cands[i].id;
            out_dists[i] = cands[i].dist;
        }
        g_last_error.clear();
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    } catch (...) {
        set_error("unexpected exception in bs_search");
        return -1;
    }
}

int bs_search_filtered(const bs_index_t* idx, const float* xq, uint64_t nq,
                       int k, int ef, int rerank_k, const char* rerank_mode,
                       int fixed_ef, int threads,
                       const uint64_t* allowed_bitset, uint64_t bitset_words,
                       uint32_t* out_ids, float* out_dists) {
    try {
        bitstrata::RerankMode rm = bitstrata::RerankMode::Auto;
        const int vrc = validate_search_common(
            idx, xq, nq, k, ef, rerank_k, rerank_mode, threads, out_ids, out_dists, rm);
        if (vrc < 0) return -1;
        if (vrc > 0) {
            g_last_error.clear();
            return 0;
        }
        if (bitset_words > 0 && allowed_bitset == nullptr) {
            set_error("allowed_bitset is null while bitset_words > 0");
            return -1;
        }

        const auto sc = make_search_config(idx, k, ef, rerank_k, rm, fixed_ef, threads);
        const float* raw_ptr = idx->raw_fp32.empty() ? nullptr : idx->raw_fp32.data();
        const size_t nq_sz = static_cast<size_t>(nq);
        const size_t total = nq_sz * static_cast<size_t>(k);
        std::vector<bitstrata::Candidate> cands(total);
        idx->graph.search_filtered_batch_raw(
            xq, nq_sz, allowed_bitset, static_cast<size_t>(bitset_words),
            sc, cands.data(), raw_ptr);

        for (size_t i = 0; i < total; ++i) {
            out_ids[i] = cands[i].id;
            out_dists[i] = cands[i].dist;
        }
        g_last_error.clear();
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    } catch (...) {
        set_error("unexpected exception in bs_search_filtered");
        return -1;
    }
}

int bs_add(bs_index_t* idx, const float* x_new, uint64_t count,
           uint64_t* out_start_id) {
    try {
        if (idx == nullptr || !idx->fitted) {
            set_error("index is null or not fitted/loaded");
            return -1;
        }
        if (count == 0) {
            if (out_start_id != nullptr) {
                *out_start_id = idx->graph.next_ext_id();
            }
            g_last_error.clear();
            return 0;
        }
        if (x_new == nullptr) {
            set_error("x_new is null while count > 0");
            return -1;
        }
        const size_t c_sz = static_cast<size_t>(count);
        const size_t dim_sz = static_cast<size_t>(idx->dim);
        if (c_sz > std::numeric_limits<size_t>::max() / dim_sz) {
            set_error("count * dim overflows size_t in bs_add");
            return -1;
        }
        const size_t add_floats = c_sz * dim_sz;
        if (!check_all_finite(x_new, add_floats)) {
            set_error("bs_add rejected NaN/Inf input value");
            return -1;
        }

        const bool keep_raw = !idx->raw_fp32.empty();
        const size_t expected_next = keep_raw ? (idx->raw_fp32.size() / dim_sz) : 0;
        if (keep_raw) {
            const size_t cur_next = static_cast<size_t>(idx->graph.next_ext_id());
            if (expected_next != cur_next) {
                set_error("internal raw_fp32 buffer size mismatch in bs_add");
                return -1;
            }
            if (c_sz > (std::numeric_limits<size_t>::max() / dim_sz) - cur_next) {
                set_error("raw_fp32 resize overflow in bs_add");
                return -1;
            }
            idx->raw_fp32.reserve((cur_next + c_sz) * dim_sz);
        }
        // MANDATORY GUARD 1: compute raw_ptr AFTER reserve() to avoid heap-use-after-free on reallocation.
        const float* raw_ptr = keep_raw ? idx->raw_fp32.data() : nullptr;

        const uint64_t start_id = idx->graph.add(x_new, c_sz, raw_ptr);
        if (keep_raw) {
            idx->raw_fp32.insert(idx->raw_fp32.end(), x_new, x_new + add_floats);
        }
        if (out_start_id != nullptr) {
            *out_start_id = start_id;
        }
        g_last_error.clear();
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    } catch (...) {
        set_error("unexpected exception in bs_add");
        return -1;
    }
}

int bs_remove(bs_index_t* idx, const uint64_t* ext_ids, uint64_t count) {
    try {
        if (idx == nullptr || !idx->fitted) {
            set_error("index is null or not fitted/loaded");
            return -1;
        }
        if (count == 0) {
            g_last_error.clear();
            return 0;
        }
        if (ext_ids == nullptr) {
            set_error("ext_ids is null while count > 0");
            return -1;
        }
        (void)idx->graph.remove(ext_ids, static_cast<size_t>(count));
        g_last_error.clear();
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    } catch (...) {
        set_error("unexpected exception in bs_remove");
        return -1;
    }
}

int bs_compact(bs_index_t* idx, int threads) {
    try {
        if (idx == nullptr || !idx->fitted) {
            set_error("index is null or not fitted/loaded");
            return -1;
        }
        if (threads < 0) {
            set_error("threads must be >= 0");
            return -1;
        }
        const float* raw_ptr = idx->raw_fp32.empty() ? nullptr : idx->raw_fp32.data();
        (void)idx->graph.compact(resolve_threads(threads), raw_ptr);
        g_last_error.clear();
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    } catch (...) {
        set_error("unexpected exception in bs_compact");
        return -1;
    }
}

int bs_live_count(const bs_index_t* idx, uint64_t* out_count) {
    try {
        if (idx == nullptr || !idx->fitted || out_count == nullptr) {
            set_error("invalid argument to bs_live_count");
            return -1;
        }
        *out_count = static_cast<uint64_t>(idx->graph.live_count());
        g_last_error.clear();
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    } catch (...) {
        set_error("unexpected exception in bs_live_count");
        return -1;
    }
}

int bs_drop_raw(bs_index_t* idx) {
    try {
        // MANDATORY GUARD 2: reject null or unfitted index.
        if (idx == nullptr || !idx->fitted) {
            set_error("index is null or not fitted/loaded");
            return -1;
        }
        std::vector<float>().swap(idx->raw_fp32);
        g_last_error.clear();
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    } catch (...) {
        set_error("unexpected exception in bs_drop_raw");
        return -1;
    }
}

int bs_save(const bs_index_t* idx, const char* path) {
    try {
        if (idx == nullptr || !idx->fitted || path == nullptr || path[0] == '\0') {
            set_error("invalid argument to bs_save");
            return -1;
        }
        idx->graph.save_index(path);
        g_last_error.clear();
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    } catch (...) {
        set_error("unexpected exception in bs_save");
        return -1;
    }
}

int bs_load_mmap(bs_index_t* idx, const char* path,
                 const float* optional_xb, uint64_t optional_n,
                 int use_mmap) {
    try {
        if (idx == nullptr || path == nullptr || path[0] == '\0') {
            set_error("invalid argument to bs_load_mmap");
            return -1;
        }
        if ((optional_xb != nullptr && optional_n == 0) ||
            (optional_xb == nullptr && optional_n > 0)) {
            set_error("optional_xb and optional_n must both be provided or both be null/0");
            return -1;
        }

        bitstrata::HubGraphIndex tmp_graph;
        tmp_graph.load_index(path, use_mmap != 0);

        std::vector<float> tmp_raw;
        if (optional_xb != nullptr) {
            if (static_cast<size_t>(optional_n) != static_cast<size_t>(tmp_graph.next_ext_id()) &&
                static_cast<size_t>(optional_n) != tmp_graph.num_vectors()) {
                set_error("optional_n does not match loaded index vector count");
                return -1;
            }
            const size_t n_sz = static_cast<size_t>(optional_n);
            const size_t dim_sz = tmp_graph.dim();
            if (n_sz > std::numeric_limits<size_t>::max() / dim_sz) {
                set_error("optional_n * dim overflows size_t in bs_load_mmap");
                return -1;
            }
            const size_t total_floats = n_sz * dim_sz;
            if (!check_all_finite(optional_xb, total_floats)) {
                set_error("bs_load_mmap rejected NaN/Inf value in optional_xb");
                return -1;
            }
            tmp_raw.assign(optional_xb, optional_xb + total_floats);
        }

        idx->graph = std::move(tmp_graph);
        idx->dim = static_cast<int>(idx->graph.dim());
        idx->degree = static_cast<int>(idx->graph.degree());
        idx->metric = idx->graph.metric();
        idx->raw_fp32 = std::move(tmp_raw);
        idx->fitted = true;
        g_last_error.clear();
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    } catch (...) {
        set_error("unexpected exception in bs_load_mmap");
        return -1;
    }
}

int bs_load(bs_index_t* idx, const char* path,
            const float* optional_xb, uint64_t optional_n) {
    return bs_load_mmap(idx, path, optional_xb, optional_n, 0);
}

const char* bs_active_simd(void) {
    return bitstrata::active_simd_name();
}

const char* bs_last_error(void) {
    return g_last_error.c_str();
}

}  // extern "C"
