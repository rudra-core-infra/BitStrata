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
    bitstrata::BuilderKind builder = bitstrata::BuilderKind::PiPNN;
    bitstrata::PrefilterMode prefilter = bitstrata::PrefilterMode::Auto;
    bitstrata::HubGraphIndex graph;
    std::vector<float> raw_fp32;
    bool fitted = false;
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

}  // namespace

extern "C" {

bs_index_t* bs_create(int dim, int degree, const char* builder,
                      const char* prefilter, int bq, float slice_z) {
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
        auto* idx = new bs_index();
        idx->dim = dim;
        idx->degree = degree;
        idx->bq = bq;
        idx->slice_z = slice_z;
        idx->builder = bk;
        idx->prefilter = pm;
        g_last_error.clear();
        return idx;
    } catch (const std::exception& e) {
        set_error(e.what());
        return nullptr;
    } catch (...) {
        set_error("unexpected exception in bs_create");
        return nullptr;
    }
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

int bs_search(const bs_index_t* idx, const float* xq, uint64_t nq,
              int k, int ef, int rerank_k, const char* rerank_mode,
              int fixed_ef, int threads,
              uint32_t* out_ids, float* out_dists) {
    try {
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
        bitstrata::RerankMode rm = bitstrata::RerankMode::Auto;
        if (!parse_rerank_mode(rerank_mode, rm)) {
            set_error("invalid rerank_mode (expected 'auto', 'fp32', 'nested8', or 'none')");
            return -1;
        }
        if (nq == 0) {
            g_last_error.clear();
            return 0;
        }
        if (xq == nullptr || out_ids == nullptr || out_dists == nullptr) {
            set_error("null pointer passed to bs_search");
            return -1;
        }
        const size_t nq_sz = static_cast<size_t>(nq);
        const size_t dim_sz = static_cast<size_t>(idx->dim);
        const size_t k_sz = static_cast<size_t>(k);
        if (nq_sz > std::numeric_limits<size_t>::max() / dim_sz ||
            nq_sz > std::numeric_limits<size_t>::max() / k_sz) {
            set_error("query buffer size overflows size_t in bs_search");
            return -1;
        }
        if (!check_all_finite(xq, nq_sz * dim_sz)) {
            set_error("bs_search rejected NaN/Inf query value");
            return -1;
        }

        bitstrata::GraphSearchConfig sc;
        sc.k = static_cast<uint32_t>(k);
        sc.b_q = static_cast<uint32_t>(idx->bq);
        sc.ef_max = std::clamp<uint32_t>(
            std::max<uint32_t>(sc.k, static_cast<uint32_t>(ef)),
            1U, static_cast<uint32_t>(bitstrata::GraphQueryWorkspace::kMaxEf));
        sc.ef_min = (fixed_ef != 0) ? sc.ef_max : std::min<uint32_t>(sc.ef_max, std::max<uint32_t>(sc.k, 32U));
        sc.adaptive_ef = (fixed_ef == 0);
        sc.rerank_k = static_cast<uint32_t>(rerank_k);
        sc.rerank_mode = rm;
        sc.prefilter = idx->prefilter;
        sc.slice_z = idx->slice_z;
        sc.threads = resolve_threads(threads);

        const float* raw_ptr = idx->raw_fp32.empty() ? nullptr : idx->raw_fp32.data();
        const size_t total = nq_sz * k_sz;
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

int bs_drop_raw(bs_index_t* idx) {
    try {
        if (idx == nullptr || !idx->fitted) {
            set_error("index is null");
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

int bs_load(bs_index_t* idx, const char* path,
            const float* optional_xb, uint64_t optional_n) {
    try {
        if (idx == nullptr || path == nullptr || path[0] == '\0') {
            set_error("invalid argument to bs_load");
            return -1;
        }
        if ((optional_xb != nullptr && optional_n == 0) ||
            (optional_xb == nullptr && optional_n > 0)) {
            set_error("optional_xb and optional_n must both be provided or both be null/0");
            return -1;
        }

        bitstrata::HubGraphIndex tmp_graph;
        tmp_graph.load_index(path);

        std::vector<float> tmp_raw;
        if (optional_xb != nullptr) {
            if (static_cast<size_t>(optional_n) != tmp_graph.num_vectors()) {
                set_error("optional_n does not match loaded index vector count");
                return -1;
            }
            const size_t n_sz = static_cast<size_t>(optional_n);
            const size_t dim_sz = tmp_graph.dim();
            if (n_sz > std::numeric_limits<size_t>::max() / dim_sz) {
                set_error("optional_n * dim overflows size_t in bs_load");
                return -1;
            }
            const size_t total_floats = n_sz * dim_sz;
            if (!check_all_finite(optional_xb, total_floats)) {
                set_error("bs_load rejected NaN/Inf value in optional_xb");
                return -1;
            }
            tmp_raw.assign(optional_xb, optional_xb + total_floats);
        }

        idx->graph = std::move(tmp_graph);
        idx->dim = static_cast<int>(idx->graph.dim());
        idx->degree = static_cast<int>(idx->graph.degree());
        idx->raw_fp32 = std::move(tmp_raw);
        idx->fitted = true;
        g_last_error.clear();
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    } catch (...) {
        set_error("unexpected exception in bs_load");
        return -1;
    }
}

const char* bs_active_simd(void) {
    return bitstrata::active_simd_name();
}

const char* bs_last_error(void) {
    return g_last_error.c_str();
}

}  // extern "C"
