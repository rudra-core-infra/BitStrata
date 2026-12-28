import time, os, numpy as np, hnswlib, faiss

def read_fvecs(fname):
    a = np.fromfile(fname, dtype='int32')
    d = a[0]
    return a.reshape(-1, d + 1)[:, 1:].copy().view('float32')

def read_ivecs(fname):
    a = np.fromfile(fname, dtype='int32')
    d = a[0]
    return a.reshape(-1, d + 1)[:, 1:].copy()

def get_rss_mib():
    with open('/proc/self/status') as f:
        for line in f:
            if line.startswith('VmRSS:'):
                return int(line.split()[1]) / 1024.0
    return 0.0

def eval_recall(I, gt, k=10):
    gt_k = gt[:, :k]
    recalls = np.array([len(set(I[i, :k]) & set(gt_k[i])) / float(k) for i in range(len(I))])
    return float(recalls.mean()), float(np.percentile(recalls, 1))

xb = read_fvecs('data/sift1m/sift_base.fvecs')
xq = read_fvecs('data/sift1m/sift_query.fvecs')
gt = read_ivecs('data/sift1m/sift_groundtruth.ivecs')
N, D = xb.shape
Q = xq.shape[0]
print(f"Loaded SIFT1M: N={N}, D={D}, Q={Q} | faiss={faiss.__version__} | base_RSS={get_rss_mib():.1f} MiB\n")

print("=== 1. HNSWlib (M=16, ef_construction=200) ===")
t0 = time.perf_counter()
idx = hnswlib.Index(space='l2', dim=D)
idx.init_index(max_elements=N, ef_construction=200, M=16, random_seed=42)
idx.set_num_threads(8)
idx.add_items(xb, np.arange(N))
build_s = time.perf_counter() - t0
rss = get_rss_mib()
print(f"Build(8T)={build_s:.2f}s | VmRSS={rss:.1f} MiB")
print("| Engine | ef | T | QPS | R@10 | TailP99 | VmRSS |")
print("|---|---:|---:|---:|---:|---:|---:|")
for T in [1, 8]:
    idx.set_num_threads(T)
    for ef in [32, 48, 64, 96, 128, 192]:
        idx.set_ef(ef)
        _ = idx.knn_query(xq[:100], k=10)
        t0 = time.perf_counter()
        I, _ = idx.knn_query(xq, k=10)
        dt = time.perf_counter() - t0
        r10, tp99 = eval_recall(I, gt, 10)
        print(f"| HNSWlib-M16 | {ef} | {T} | {Q/dt:.1f} | {r10:.4f} | {tp99:.4f} | {get_rss_mib():.1f} |")
del idx

print("\n=== 2. FAISS IndexHNSWFlat (M=32, efConstruction=200) ===")
faiss.omp_set_num_threads(8)
t0 = time.perf_counter()
fidx = faiss.IndexHNSWFlat(D, 32)
fidx.hnsw.efConstruction = 200
fidx.add(xb)
build_s = time.perf_counter() - t0
rss = get_rss_mib()
print(f"Build(8T)={build_s:.2f}s | VmRSS={rss:.1f} MiB")
print("| Engine | ef | T | QPS | R@10 | TailP99 | VmRSS |")
print("|---|---:|---:|---:|---:|---:|---:|")
for T in [1, 8]:
    faiss.omp_set_num_threads(T)
    for ef in [32, 48, 64, 96, 128, 192]:
        fidx.hnsw.efSearch = ef
        _, _ = fidx.search(xq[:100], 10)
        t0 = time.perf_counter()
        _, I = fidx.search(xq, 10)
        dt = time.perf_counter() - t0
        r10, tp99 = eval_recall(I, gt, 10)
        print(f"| FAISS-HNSW32 | {ef} | {T} | {Q/dt:.1f} | {r10:.4f} | {tp99:.4f} | {get_rss_mib():.1f} |")
del fidx

if hasattr(faiss, 'IndexIVFRaBitQ'):
    print("\n=== 3. FAISS IndexIVFRaBitQ (nlist=1024, qb=4) ===")
    faiss.omp_set_num_threads(8)
    t0 = time.perf_counter()
    quant = faiss.IndexFlatL2(D)
    ridx = faiss.IndexIVFRaBitQ(quant, D, 1024)
    ridx.train(xb[:100000])
    ridx.add(xb)
    build_s = time.perf_counter() - t0
    print(f"Build(8T)={build_s:.2f}s | VmRSS={get_rss_mib():.1f} MiB")
    print("| Engine | nprobe | T | QPS | R@10 | TailP99 | VmRSS |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    params = faiss.IVFRaBitQSearchParameters()
    params.qb = 4
    for T in [1, 8]:
        faiss.omp_set_num_threads(T)
        for npb in [16, 32, 64, 128]:
            params.nprobe = npb
            _, _ = ridx.search(xq[:100], 10, params=params)
            t0 = time.perf_counter()
            _, I = ridx.search(xq, 10, params=params)
            dt = time.perf_counter() - t0
            r10, tp99 = eval_recall(I, gt, 10)
            print(f"| FAISS-IVFRaBitQ | {npb} | {T} | {Q/dt:.1f} | {r10:.4f} | {tp99:.4f} | {get_rss_mib():.1f} |")
else:
    print("\n[Note] Installed faiss-cpu does not expose IndexIVFRaBitQ.")
