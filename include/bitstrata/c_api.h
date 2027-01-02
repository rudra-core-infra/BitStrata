#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__GNUC__) || defined(__clang__)
#define BS_API __attribute__((visibility("default")))
#else
#define BS_API
#endif

/* BitStrata v6.1 (Public Release v3.0.0) C-ABI */
typedef struct bs_index bs_index_t;

BS_API bs_index_t* bs_create(int dim, int degree, const char* builder,
                             const char* prefilter, int bq, float slice_z);
BS_API bs_index_t* bs_create_ex(int dim, int degree, const char* builder,
                                const char* prefilter, int bq, float slice_z,
                                const char* metric);
BS_API void bs_destroy(bs_index_t* idx);
BS_API int bs_fit(bs_index_t* idx, const float* xb, uint64_t n, int threads);
/* enabled: < 0 = auto (dim >= 256), 0 = off, > 0 = on */
BS_API int bs_set_fastscan(bs_index_t* idx, int enabled);
BS_API int bs_set_doc_offsets(bs_index_t* idx, const uint64_t* doc_offsets, uint64_t num_docs);
BS_API int bs_search(const bs_index_t* idx, const float* xq, uint64_t nq,
                     int k, int ef, int rerank_k, const char* rerank_mode,
                     int fixed_ef, int threads,
                     uint32_t* out_ids, float* out_dists);
BS_API int bs_search_filtered(const bs_index_t* idx, const float* xq, uint64_t nq,
                              int k, int ef, int rerank_k, const char* rerank_mode,
                              int fixed_ef, int threads,
                              const uint64_t* allowed_bitset, uint64_t bitset_words,
                              uint32_t* out_ids, float* out_dists);
BS_API int bs_search_multivector(const bs_index_t* idx, const float* q_tokens,
                                 uint64_t n_q_tokens, int k_docs,
                                 int cand_per_token, int ef, int threads,
                                 uint32_t* out_doc_ids, float* out_scores);
BS_API int bs_add(bs_index_t* idx, const float* x_new, uint64_t count,
                  uint64_t* out_start_id);
BS_API int bs_remove(bs_index_t* idx, const uint64_t* ext_ids, uint64_t count);
BS_API int bs_compact(bs_index_t* idx, int threads);
BS_API int bs_live_count(const bs_index_t* idx, uint64_t* out_count);
BS_API int bs_drop_raw(bs_index_t* idx);
BS_API int bs_save(const bs_index_t* idx, const char* path);
BS_API int bs_load(bs_index_t* idx, const char* path,
                   const float* optional_xb, uint64_t optional_n);
BS_API int bs_load_mmap(bs_index_t* idx, const char* path,
                        const float* optional_xb, uint64_t optional_n,
                        int use_mmap);
BS_API const char* bs_active_simd(void);
BS_API const char* bs_last_error(void);

#ifdef __cplusplus
}
#endif
