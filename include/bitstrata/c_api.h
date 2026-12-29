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

typedef struct bs_index bs_index_t;

BS_API bs_index_t* bs_create(int dim, int degree, const char* builder,
                             const char* prefilter, int bq, float slice_z);
BS_API void bs_destroy(bs_index_t* idx);
BS_API int bs_fit(bs_index_t* idx, const float* xb, uint64_t n, int threads);
BS_API int bs_search(const bs_index_t* idx, const float* xq, uint64_t nq,
                     int k, int ef, int rerank_k, const char* rerank_mode,
                     int fixed_ef, int threads,
                     uint32_t* out_ids, float* out_dists);
BS_API int bs_drop_raw(bs_index_t* idx);
BS_API int bs_save(const bs_index_t* idx, const char* path);
BS_API int bs_load(bs_index_t* idx, const char* path,
                   const float* optional_xb, uint64_t optional_n);
BS_API const char* bs_active_simd(void);
BS_API const char* bs_last_error(void);

#ifdef __cplusplus
}
#endif
