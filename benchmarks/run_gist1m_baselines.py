import sys, time, numpy as np

def read_fvecs_mmap(path):
    mm = np.memmap(path, dtype='int32', mode='r')
    d = int(mm[0])
    return np.memmap(path, dtype='float32', mode='r').reshape(-1, d + 1)[:, 1:]

def read_ivecs(path):
    a = np.fromfile(path, dtype='int32')
    d = int(a[0])
    return a.reshape(-1, d + 1)[:, 1:].copy()

def rss_mib():
    with open('/proc/self/status') as f:
        for line in f:
            if line.startswith('VmRSS:'):
                return int(line.split()[1]) / 1024.0
    return 0.0

def eval_recall(I, gt10):
    recs = [len(set(I[j]).intersection(gt10[j])) / 10.0 for j in range(len(I))]
    return float(np.mean(recs)), float(np.percentile(recs, 1))

mode = sys.argv[1]
xb = read_fvecs_mmap('data/gist1m/gist_base.fvecs')
xq = np.ascontiguousarray(read_fvecs_mmap('data/gist1m/gist_query.fvecs'))
gt10 = read_ivecs('data/gist1m/gist_groundtruth.ivecs')[:, :10]
N, D = xb.shape
Q = xq.shape[0]
chunk = 100000

if mode == 'hnswlib':
    import hnswlib
    idx = hnswlib.Index(space='l2', dim=D)
    idx.init_index(max_elements=N, ef_construction=200, M=16)
    idx.set_num_threads(8)
    t0 = time.perf_counter()
    for i in range(0, N, chunk):
        j = min(i + chunk, N)
        idx.add_items(np.ascontiguousarray(xb[i:j]), np.arange(i, j, dtype=np.int64))
    bt = time.perf_counter() - t0
    print(f"\n=== 1. HNSWlib-M16 on GIST1M (N={N}, D={D}, Q={Q}) ===")
    print(f"Build(8T)={bt:.2f}s | VmRSS={rss_mib():.1f} MiB")
    print("| Engine | ef | T | QPS | R@10 | TailP99 | VmRSS |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for T in (1, 8):
        idx.set_num_threads(T)
        for ef in (32, 64, 96, 128, 192):
            idx.set_ef(ef)
            idx.knn_query(xq[:32], k=10)
            t1 = time.perf_counter()
            I, _ = idx.knn_query(xq, k=10)
            dt = time.perf_counter() - t1
            r10, tp99 = eval_recall(I, gt10)
            print(f"| HNSWlib-M16 | {ef} | {T} | {Q/dt:.1f} | {r10:.4f} | {tp99:.4f} | {rss_mib():.1f} |")

elif mode == 'faiss':
    import faiss
    idx = faiss.IndexHNSWFlat(D, 32)
    idx.hnsw.efConstruction = 200
    faiss.omp_set_num_threads(8)
    t0 = time.perf_counter()
    for i in range(0, N, chunk):
        j = min(i + chunk, N)
        idx.add(np.ascontiguousarray(xb[i:j]))
    bt = time.perf_counter() - t0
    print(f"\n=== 2. FAISS-HNSW32 on GIST1M (N={N}, D={D}, Q={Q}) ===")
    print(f"Build(8T)={bt:.2f}s | VmRSS={rss_mib():.1f} MiB")
    print("| Engine | ef | T | QPS | R@10 | TailP99 | VmRSS |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for T in (1, 8):
        faiss.omp_set_num_threads(T)
        for ef in (32, 64, 96, 128, 192):
            idx.hnsw.efSearch = ef
            idx.search(xq[:32], 10)
            t1 = time.perf_counter()
            _, I = idx.search(xq, 10)
            dt = time.perf_counter() - t1
            r10, tp99 = eval_recall(I, gt10)
            print(f"| FAISS-HNSW32 | {ef} | {T} | {Q/dt:.1f} | {r10:.4f} | {tp99:.4f} | {rss_mib():.1f} |")
