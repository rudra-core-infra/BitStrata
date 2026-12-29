#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace bitstrata {

struct VectorSetF32 {
    size_t count = 0;
    size_t dim = 0;
    std::vector<float> data;

    const float* row(size_t i) const noexcept { return data.data() + i * dim; }
    float* row(size_t i) noexcept { return data.data() + i * dim; }
};

struct GroundTruthI32 {
    size_t count = 0;
    size_t k = 0;
    std::vector<int32_t> data;

    const int32_t* row(size_t i) const noexcept { return data.data() + i * k; }
    int32_t* row(size_t i) noexcept { return data.data() + i * k; }
};

inline VectorSetF32 load_fvecs(const std::string& path, size_t max_vectors = 0) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        throw std::runtime_error("Failed to open fvecs file: " + path);
    }

    int32_t dim_i32 = 0;
    if (!ifs.read(reinterpret_cast<char*>(&dim_i32), sizeof(int32_t)) || dim_i32 <= 0) {
        throw std::runtime_error("Invalid dimension header in fvecs file: " + path);
    }
    const size_t dim = static_cast<size_t>(dim_i32);
    if (dim > (static_cast<size_t>(-1) - sizeof(int32_t)) / sizeof(float)) {
        throw std::runtime_error("Overflowing dimension header in fvecs file: " + path);
    }
    const size_t record_bytes = sizeof(int32_t) + dim * sizeof(float);

    ifs.seekg(0, std::ios::end);
    const std::streamoff end_pos = ifs.tellg();
    if (end_pos <= 0) {
        throw std::runtime_error("Failed to determine valid file size for fvecs: " + path);
    }
    const auto file_size = static_cast<size_t>(end_pos);
    if (file_size % record_bytes != 0) {
        throw std::runtime_error("Corrupt fvecs file size (not multiple of record bytes): " + path);
    }
    size_t count = file_size / record_bytes;
    if (max_vectors > 0 && max_vectors < count) {
        count = max_vectors;
    }
    if (count > static_cast<size_t>(-1) / dim) {
        throw std::runtime_error("Vector count overflow in fvecs file: " + path);
    }

    VectorSetF32 out;
    out.count = count;
    out.dim = dim;
    out.data.resize(count * dim);

    ifs.seekg(0, std::ios::beg);
    for (size_t i = 0; i < count; ++i) {
        int32_t d = 0;
        if (!ifs.read(reinterpret_cast<char*>(&d), sizeof(int32_t)) ||
            static_cast<size_t>(d) != dim) {
            throw std::runtime_error("Inconsistent dimension in fvecs file at row " + std::to_string(i));
        }
        if (!ifs.read(reinterpret_cast<char*>(out.row(i)),
                      static_cast<std::streamsize>(dim * sizeof(float)))) {
            throw std::runtime_error("Truncated read in fvecs file at row " + std::to_string(i));
        }
    }
    return out;
}

inline GroundTruthI32 load_ivecs(const std::string& path, size_t max_queries = 0) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        throw std::runtime_error("Failed to open ivecs file: " + path);
    }

    int32_t k_i32 = 0;
    if (!ifs.read(reinterpret_cast<char*>(&k_i32), sizeof(int32_t)) || k_i32 <= 0) {
        throw std::runtime_error("Invalid k header in ivecs file: " + path);
    }
    const size_t k = static_cast<size_t>(k_i32);
    if (k > (static_cast<size_t>(-1) - sizeof(int32_t)) / sizeof(int32_t)) {
        throw std::runtime_error("Overflowing k header in ivecs file: " + path);
    }
    const size_t record_bytes = sizeof(int32_t) + k * sizeof(int32_t);

    ifs.seekg(0, std::ios::end);
    const std::streamoff end_pos = ifs.tellg();
    if (end_pos <= 0) {
        throw std::runtime_error("Failed to determine valid file size for ivecs: " + path);
    }
    const auto file_size = static_cast<size_t>(end_pos);
    if (file_size % record_bytes != 0) {
        throw std::runtime_error("Corrupt ivecs file size (not multiple of record bytes): " + path);
    }
    size_t count = file_size / record_bytes;
    if (max_queries > 0 && max_queries < count) {
        count = max_queries;
    }
    if (count > static_cast<size_t>(-1) / k) {
        throw std::runtime_error("Query count overflow in ivecs file: " + path);
    }

    GroundTruthI32 out;
    out.count = count;
    out.k = k;
    out.data.resize(count * k);

    ifs.seekg(0, std::ios::beg);
    for (size_t i = 0; i < count; ++i) {
        int32_t row_k = 0;
        if (!ifs.read(reinterpret_cast<char*>(&row_k), sizeof(int32_t)) ||
            static_cast<size_t>(row_k) != k) {
            throw std::runtime_error("Inconsistent k in ivecs file at row " + std::to_string(i));
        }
        if (!ifs.read(reinterpret_cast<char*>(out.row(i)),
                      static_cast<std::streamsize>(k * sizeof(int32_t)))) {
            throw std::runtime_error("Truncated read in ivecs file at row " + std::to_string(i));
        }
    }
    return out;
}

struct SyntheticConfig {
    size_t num_base = 10000;
    size_t num_queries = 200;
    size_t dim = 128;
    size_t num_clusters = 32;
    float cluster_spread = 1.6f;
    float intra_std = 0.25f;
    float anisotropy_ratio = 8.0f;
    float ood_query_shift = 0.35f;
    uint32_t seed = 42U;
};

struct SyntheticDataset {
    VectorSetF32 base;
    VectorSetF32 queries;
};

inline SyntheticDataset generate_clustered_anisotropic(const SyntheticConfig& cfg) {
    if (cfg.num_base == 0 || cfg.num_queries == 0 || cfg.dim == 0 || cfg.num_clusters == 0) {
        throw std::invalid_argument("SyntheticConfig counts and dim must be > 0");
    }

    std::mt19937 rng(cfg.seed);
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    std::uniform_int_distribution<size_t> pick_cluster(0, cfg.num_clusters - 1);

    // Build anisotropic per-dimension scale spectrum.
    std::vector<float> dim_scale(cfg.dim);
    const float log_ratio = std::log(std::max(1.0f, cfg.anisotropy_ratio));
    for (size_t d = 0; d < cfg.dim; ++d) {
        const float frac = (cfg.dim > 1)
                               ? (static_cast<float>(d) / static_cast<float>(cfg.dim - 1))
                               : 0.0f;
        dim_scale[d] = std::exp(-log_ratio * frac);
    }

    // Generate cluster centers with anisotropic covariance.
    std::vector<float> centers(cfg.num_clusters * cfg.dim);
    for (size_t c = 0; c < cfg.num_clusters; ++c) {
        for (size_t d = 0; d < cfg.dim; ++d) {
            centers[c * cfg.dim + d] = gauss(rng) * cfg.cluster_spread * dim_scale[d];
        }
    }

    SyntheticDataset ds;
    ds.base.count = cfg.num_base;
    ds.base.dim = cfg.dim;
    ds.base.data.resize(cfg.num_base * cfg.dim);
    for (size_t i = 0; i < cfg.num_base; ++i) {
        const size_t c = pick_cluster(rng);
        const float* center = centers.data() + c * cfg.dim;
        float* dst = ds.base.row(i);
        for (size_t d = 0; d < cfg.dim; ++d) {
            dst[d] = center[d] + gauss(rng) * cfg.intra_std * dim_scale[d];
        }
    }

    ds.queries.count = cfg.num_queries;
    ds.queries.dim = cfg.dim;
    ds.queries.data.resize(cfg.num_queries * cfg.dim);
    for (size_t q = 0; q < cfg.num_queries; ++q) {
        const size_t c = pick_cluster(rng);
        const float* center = centers.data() + c * cfg.dim;
        float* dst = ds.queries.row(q);
        for (size_t d = 0; d < cfg.dim; ++d) {
            const float shift = (d < cfg.dim / 4) ? cfg.ood_query_shift : 0.0f;
            dst[d] = center[d] + shift + gauss(rng) * (cfg.intra_std * 1.15f) * dim_scale[d];
        }
    }

    return ds;
}

inline GroundTruthI32 compute_exact_gt(const VectorSetF32& base,
                                       const VectorSetF32& queries,
                                       size_t k) {
    GroundTruthI32 gt;
    gt.count = queries.count;
    gt.k = k;
    gt.data.resize(queries.count * k, -1);

    const size_t dim = base.dim;
    std::vector<float> best_d(k);
    std::vector<int32_t> best_id(k);

    for (size_t qi = 0; qi < queries.count; ++qi) {
        const float* qv = queries.row(qi);
        for (size_t j = 0; j < k; ++j) {
            best_d[j] = std::numeric_limits<float>::infinity();
            best_id[j] = std::numeric_limits<int32_t>::max();
        }
        for (size_t id = 0; id < base.count; ++id) {
            const float* bv = base.row(id);
            float dist = 0.0f;
            for (size_t d = 0; d < dim; ++d) {
                const float diff = bv[d] - qv[d];
                dist += diff * diff;
            }
            const int32_t id_i32 = static_cast<int32_t>(id);
            if (dist < best_d[k - 1] || (dist == best_d[k - 1] && id_i32 < best_id[k - 1])) {
                size_t pos = k - 1;
                while (pos > 0 &&
                       (dist < best_d[pos - 1] ||
                        (dist == best_d[pos - 1] && id_i32 < best_id[pos - 1]))) {
                    best_d[pos] = best_d[pos - 1];
                    best_id[pos] = best_id[pos - 1];
                    --pos;
                }
                best_d[pos] = dist;
                best_id[pos] = id_i32;
            }
        }
        int32_t* out = gt.row(qi);
        for (size_t j = 0; j < k; ++j) {
            out[j] = best_id[j];
        }
    }
    return gt;
}

}  // namespace bitstrata
