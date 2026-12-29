"""End-to-end Python ctypes + NumPy verification suite for BitStrata v4.1 (v1.1.0)."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))

import bitstrata  # noqa: E402


def compute_exact_gt(xb: np.ndarray, xq: np.ndarray, k: int) -> np.ndarray:
    xb_sq = np.sum(xb * xb, axis=1, keepdims=True).T
    xq_sq = np.sum(xq * xq, axis=1, keepdims=True)
    d2 = xq_sq + xb_sq - 2.0 * (xq @ xb.T)
    return np.argsort(d2, axis=1)[:, :k]


def recall_at_k(ids: np.ndarray, gt: np.ndarray) -> float:
    hits = 0
    k = ids.shape[1]
    for i in range(ids.shape[0]):
        hits += len(set(ids[i].tolist()) & set(gt[i, :k].tolist()))
    return hits / (ids.shape[0] * k)


def main() -> None:
    simd = bitstrata.active_simd()
    assert simd in {"avx512_vnni", "avx512_vpopcnt", "avx2_fma", "scalar"}, f"unexpected simd: {simd}"
    print(f"[PY] active_simd = {simd}")

    rng = np.random.default_rng(4141)
    n, d, nq, k, clusters = 2048, 128, 64, 10, 16
    centers = rng.normal(0.0, 1.0, size=(clusters, d)).astype(np.float32)
    assign = rng.integers(0, clusters, size=n)
    xb = (centers[assign] + rng.normal(0.0, 0.55, size=(n, d))).astype(np.float32)
    q_assign = rng.integers(0, clusters, size=nq)
    xq = (centers[q_assign] + rng.normal(0.0, 0.60, size=(nq, d))).astype(np.float32)
    gt = compute_exact_gt(xb, xq, k)

    with bitstrata.Index(dim=d, degree=0, builder="pipnn", prefilter="auto", bq=4, slice_z=2.2) as idx:
        idx.fit(xb, threads=4)

        ids1, dists1 = idx.search(xq, k=k, ef=128, rerank_k=32, rerank_mode="auto", fixed_ef=True, threads=1)
        ids4, dists4 = idx.search(xq, k=k, ef=128, rerank_k=32, rerank_mode="auto", fixed_ef=True, threads=4)
        assert ids1.dtype == np.uint32 and dists1.dtype == np.float32
        assert ids1.shape == (nq, k) and dists1.shape == (nq, k)
        assert np.array_equal(ids1, ids4), "1T != 4T ids"
        assert np.array_equal(dists1, dists4), "1T != 4T dists"
        r_fp32 = recall_at_k(ids1, gt)

        # Drop raw FP32 -> auto rerank routes to Nested 4+4.
        idx.drop_raw()
        ids_n8_1, dists_n8_1 = idx.search(xq, k=k, ef=128, rerank_k=32, rerank_mode="auto", fixed_ef=True, threads=1)
        ids_n8_4, dists_n8_4 = idx.search(xq, k=k, ef=128, rerank_k=32, rerank_mode="auto", fixed_ef=True, threads=4)
        assert np.array_equal(ids_n8_1, ids_n8_4), "Nested8 1T != 4T ids"
        assert np.array_equal(dists_n8_1, dists_n8_4), "Nested8 1T != 4T dists"
        r_n8 = recall_at_k(ids_n8_1, gt)

        ids_p4, _ = idx.search(xq, k=k, ef=128, rerank_k=0, rerank_mode="none", fixed_ef=True, threads=4)
        r_p4 = recall_at_k(ids_p4, gt)

        assert r_fp32 >= 0.95, f"FP32 recall too low: {r_fp32:.4f}"
        assert r_n8 >= r_p4, f"Nested8 ({r_n8:.4f}) failed to match/beat pure4 ({r_p4:.4f})"

        with tempfile.TemporaryDirectory() as tmp:
            index_path = os.path.join(tmp, "test.bstr")
            idx.save(index_path)

            with bitstrata.Index(dim=d) as loaded_n8:
                loaded_n8.load(index_path, xb=None)
                ids_l, dists_l = loaded_n8.search(
                    xq, k=k, ef=128, rerank_k=32, rerank_mode="auto", fixed_ef=True, threads=4
                )
                assert np.array_equal(ids_n8_4, ids_l), "save/load Nested8 ids mismatch"
                assert np.array_equal(dists_n8_4, dists_l), "save/load Nested8 dists mismatch"

            with bitstrata.Index(dim=d) as loaded_fp:
                loaded_fp.load(index_path, xb=xb)
                ids_lf, dists_lf = loaded_fp.search(
                    xq, k=k, ef=128, rerank_k=32, rerank_mode="auto", fixed_ef=True, threads=4
                )
                assert np.array_equal(ids1, ids_lf), "save/load FP32 ids mismatch"
                assert np.array_equal(dists1, dists_lf), "save/load FP32 dists mismatch"

    print(
        f"[PY] PASS: pure4 R@10={r_p4:.4f}  nested8 R@10={r_n8:.4f}  "
        f"fp32 R@10={r_fp32:.4f}  1T==4T=PASS  save/load=PASS"
    )


if __name__ == "__main__":
    main()
