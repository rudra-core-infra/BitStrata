"""End-to-end & adversarial Python ctypes + NumPy suite for BitStrata v6.0 (v3.0.0)."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))

import bitstrata  # noqa: E402


def compute_exact_gt(
    xb: np.ndarray,
    xq: np.ndarray,
    k: int,
    metric: str = "l2",
    allowed: np.ndarray | None = None,
) -> np.ndarray:
    if metric == "l2":
        xb_sq = np.sum(xb * xb, axis=1, keepdims=True).T
        xq_sq = np.sum(xq * xq, axis=1, keepdims=True)
        d = xq_sq + xb_sq - 2.0 * (xq @ xb.T)
    elif metric == "cosine":
        xb_n = np.linalg.norm(xb, axis=1, keepdims=True)
        xq_n = np.linalg.norm(xq, axis=1, keepdims=True)
        u = np.where(xb_n > 1e-12, xb / np.maximum(xb_n, 1e-12), 0.0)
        q = np.where(xq_n > 1e-12, xq / np.maximum(xq_n, 1e-12), 0.0)
        d = 1.0 - (q @ u.T)
    elif metric == "ip":
        d = -(xq @ xb.T)
    else:
        raise ValueError(metric)
    if allowed is not None:
        d = np.where(allowed[None, :], d, np.inf)
    return np.argsort(d, axis=1)[:, :k]


def recall_at_k(ids: np.ndarray, gt: np.ndarray) -> float:
    hits = 0
    k = ids.shape[1]
    for i in range(ids.shape[0]):
        hits += len(set(ids[i].tolist()) & set(gt[i, :k].tolist()))
    return hits / (ids.shape[0] * k)


def expect_raises(exc_type: type[BaseException], fn, label: str) -> None:
    try:
        fn()
    except exc_type:
        return
    raise AssertionError(f"Expected {exc_type.__name__} for {label}")


def run_hostile_boundary_tests(xb: np.ndarray, xq: np.ndarray, d: int) -> None:
    # Invalid constructor arguments must fail cleanly without leaking/crashing __del__.
    for kwargs, label in [
        ({"dim": 0}, "dim=0"),
        ({"dim": -16}, "dim=-16"),
        ({"dim": 2_000_000}, "dim>max"),
        ({"dim": d, "slice_z": -1.0}, "negative slice_z"),
        ({"dim": d, "slice_z": float("nan")}, "NaN slice_z"),
        ({"dim": d, "slice_z": float("inf")}, "Inf slice_z"),
        ({"dim": d, "builder": "bogus"}, "invalid builder"),
        ({"dim": d, "prefilter": "bogus"}, "invalid prefilter"),
        ({"dim": d, "metric": "manhattan"}, "invalid metric"),
    ]:
        expect_raises((ValueError, RuntimeError), lambda kw=kwargs: bitstrata.Index(**kw), label)

    # Operations before fit must raise RuntimeError cleanly.
    with bitstrata.Index(dim=d) as empty_idx:
        expect_raises(RuntimeError, lambda: empty_idx.search(xq, k=10), "search before fit")
        expect_raises(RuntimeError, lambda: empty_idx.drop_raw(), "drop_raw before fit")
        expect_raises(RuntimeError, lambda: _get_live(empty_idx), "live_count before fit")
        expect_raises(RuntimeError, lambda: empty_idx.add(xb[:4]), "add before fit")
        expect_raises(RuntimeError, lambda: empty_idx.remove(np.array([0], dtype=np.uint64)), "remove before fit")
        expect_raises(RuntimeError, lambda: empty_idx.compact(), "compact before fit")
        with tempfile.TemporaryDirectory() as tmp:
            expect_raises(
                RuntimeError,
                lambda: empty_idx.save(os.path.join(tmp, "empty.bstr")),
                "save before fit",
            )

    # Double close must be safe and subsequent operations must fail cleanly.
    closed_idx = bitstrata.Index(dim=d)
    closed_idx.close()
    closed_idx.close()
    expect_raises(RuntimeError, lambda: closed_idx.fit(xb), "fit after close")
    expect_raises(RuntimeError, lambda: closed_idx.search(xq, k=10), "search after close")

    # Strict float32 dtype enforcement & hostile inputs.
    with bitstrata.Index(dim=d, builder="pipnn") as idx:
        expect_raises(TypeError, lambda: idx.fit(xb.astype(np.float64)), "fit float64")
        expect_raises(TypeError, lambda: idx.fit(xb.astype(np.int32)), "fit int32")
        expect_raises(TypeError, lambda: idx.fit(xb.tolist()), "fit python list")
        expect_raises(ValueError, lambda: idx.fit(xb[0]), "fit 1D array")
        expect_raises(ValueError, lambda: idx.fit(xb[:, :-1]), "fit mismatched dim")
        expect_raises(ValueError, lambda: idx.fit(xb[:0]), "fit empty n=0")
        expect_raises(ValueError, lambda: idx.fit(xb, threads=-1), "fit negative threads")

        xb_nan = xb.copy()
        xb_nan[7, 3] = np.float32("nan")
        expect_raises((ValueError, RuntimeError), lambda: idx.fit(xb_nan), "fit NaN")

        xb_inf = xb.copy()
        xb_inf[12, 5] = np.float32("inf")
        expect_raises((ValueError, RuntimeError), lambda: idx.fit(xb_inf), "fit Inf")

        # Non-contiguous float32 slices must succeed transparently.
        xb_strided = xb[::2]
        assert not xb_strided.flags["C_CONTIGUOUS"]
        idx.fit(xb_strided, threads=2)

        xq_strided = xq[::2]
        assert not xq_strided.flags["C_CONTIGUOUS"]
        ids_s, dists_s = idx.search(xq_strided, k=5, ef=64, threads=2)
        assert ids_s.shape == (xq_strided.shape[0], 5)
        assert dists_s.shape == (xq_strided.shape[0], 5)

        # Hostile filter_mask & remove/compact arguments.
        expect_raises(TypeError, lambda: idx.search(xq[:4], filter_mask=[True, False]), "list filter_mask")
        expect_raises(TypeError, lambda: idx.search(xq[:4], filter_mask=np.ones(16, dtype=np.int32)), "int32 filter_mask")
        expect_raises(ValueError, lambda: idx.search(xq[:4], filter_mask=np.ones((4, 4), dtype=np.bool_)), "2D filter_mask")
        expect_raises(ValueError, lambda: idx.remove(np.array([-1], dtype=np.int64)), "negative remove id")
        expect_raises(TypeError, lambda: idx.remove(np.array([1.0], dtype=np.float32)), "float remove id")
        expect_raises(ValueError, lambda: idx.compact(threads=-1), "compact negative threads")
        expect_raises(RuntimeError, lambda: idx.remove(np.array([999999], dtype=np.uint64)), "OOB remove id")

        xq_nan = xq[:4].copy()
        xq_nan[2, 1] = np.float32("nan")
        expect_raises((ValueError, RuntimeError), lambda: idx.search(xq_nan, k=5), "search NaN")

        # Mandatory Guard 3: nq == 0 and invalid rerank_mode must raise ValueError.
        expect_raises(ValueError, lambda: idx.search(xq[:0], k=5), "search nq=0")
        expect_raises(ValueError, lambda: idx.search(xq[:4], k=5, rerank_mode="bogus"), "search invalid rerank_mode")

        # Double drop_raw must remain idempotent and safe.
        idx.drop_raw()
        idx.drop_raw()

        # Corrupt file load (both heap and mmap) must fail cleanly without poisoning index.
        with tempfile.TemporaryDirectory() as tmp:
            bad_path = os.path.join(tmp, "corrupt.bstr")
            with open(bad_path, "wb") as fh:
                fh.write(b"BSTRv600\x00\x00\x00\x00\xff\xff\xff\x7f")
            expect_raises(RuntimeError, lambda: idx.load(bad_path, mmap=False), "load corrupt heap")
            expect_raises(RuntimeError, lambda: idx.load(bad_path, mmap=True), "load corrupt mmap")
            ids_after, _ = idx.search(xq[:4], k=4, ef=32, threads=1)
            assert ids_after.shape == (4, 4)


def _get_live(idx: bitstrata.Index) -> int:
    return idx.live_count


def main() -> None:
    assert bitstrata.__version__ == "3.0.0", f"Expected 3.0.0, got {bitstrata.__version__}"
    simd = bitstrata.active_simd()
    assert simd in {
        "avx512_vnni",
        "avx512_vpopcnt",
        "avx2_fma",
        "neon_dotprod",
        "neon",
        "scalar",
    }, f"unexpected simd: {simd}"
    print(f"[PY] active_simd = {simd}  version = {bitstrata.__version__}")

    rng = np.random.default_rng(4242)
    n, d, nq, k, clusters = 2048, 128, 64, 10, 16
    centers = rng.normal(0.0, 1.0, size=(clusters, d)).astype(np.float32)
    assign = rng.integers(0, clusters, size=n)
    xb = (centers[assign] + rng.normal(0.0, 0.55, size=(n, d))).astype(np.float32)
    q_assign = rng.integers(0, clusters, size=nq)
    xq = (centers[q_assign] + rng.normal(0.0, 0.60, size=(nq, d))).astype(np.float32)
    gt = compute_exact_gt(xb, xq, k, metric="l2")

    # 1. Core L2 + FastScan-32 + Nested8 + BSTRv600 save/load (heap & mmap=True)
    with bitstrata.Index(dim=d, degree=0, builder="pipnn", prefilter="auto", bq=4, slice_z=2.2, fastscan=True) as idx:
        idx.fit(xb, threads=4)
        assert idx.live_count == n

        ids1, dists1 = idx.search(xq, k=k, ef=128, rerank_k=32, rerank_mode="auto", fixed_ef=True, threads=1)
        ids4, dists4 = idx.search(xq, k=k, ef=128, rerank_k=32, rerank_mode="auto", fixed_ef=True, threads=4)
        assert np.array_equal(ids1, ids4) and np.array_equal(dists1, dists4)
        r_fp32 = recall_at_k(ids1, gt)
        assert r_fp32 >= 0.90, f"l2 R@10 too low: {r_fp32:.4f}"

        # FastScan-32 toggle check (on vs off)
        ids_nofs, _ = idx.search(xq, k=k, ef=128, rerank_k=32, rerank_mode="auto", fixed_ef=True, threads=4, fastscan=False)
        assert recall_at_k(ids_nofs, gt) >= 0.90

        # Filtered search (10% bool mask + packed uint64 mask)
        mask_bool = np.zeros(n, dtype=np.bool_)
        mask_bool[rng.choice(n, size=n // 10, replace=False)] = True
        gt_f = compute_exact_gt(xb, xq, k, metric="l2", allowed=mask_bool)
        ids_f, _ = idx.search(xq, k=k, ef=160, rerank_k=32, filter_mask=mask_bool, threads=4)
        assert np.all(mask_bool[ids_f]), "Python filter leak!"
        r_filt = recall_at_k(ids_f, gt_f)
        assert r_filt >= 0.90

        idx.drop_raw()
        ids_n8, dists_n8 = idx.search(xq, k=k, ef=128, rerank_k=32, rerank_mode="auto", fixed_ef=True, threads=4)
        with tempfile.TemporaryDirectory() as tmp:
            index_path = os.path.join(tmp, "test_v6.bstr")
            idx.save(index_path)

            with bitstrata.Index(dim=d) as loaded_mmap:
                loaded_mmap.load(index_path, xb=None, mmap=True)
                ids_m, dists_m = loaded_mmap.search(
                    xq, k=k, ef=128, rerank_k=32, rerank_mode="auto", fixed_ef=True, threads=4
                )
                assert np.array_equal(ids_n8, ids_m) and np.array_equal(dists_n8, dists_m)

    # 2. Cosine & IP/MIPS native metrics (calibrated ef=384, rerank_k=64)
    for metric in ("cosine", "ip"):
        with bitstrata.Index(dim=d, builder="pipnn", metric=metric, fastscan=True) as m_idx:
            m_idx.fit(xb, threads=4)
            ids_m, dists_m = m_idx.search(xq, k=k, ef=384, rerank_k=64, fixed_ef=True, threads=4)
            gt_m = compute_exact_gt(xb, xq, k, metric=metric)
            rm = recall_at_k(ids_m, gt_m)
            assert rm >= 0.94, f"{metric} recall too low: {rm:.4f}"
            assert np.all(np.isfinite(dists_m))

    # 3. Multi-Vector ColBERT / MaxSim retrieval
    num_docs = 64
    toks_per_doc = 8
    docs = [
        (rng.normal(0.0, 1.0, size=(toks_per_doc, d)).astype(np.float32))
        for _ in range(num_docs)
    ]
    for i in range(num_docs):
        docs[i] /= np.maximum(np.linalg.norm(docs[i], axis=1, keepdims=True), 1e-6)
    q_toks = docs[7][:4].copy()
    with bitstrata.Index(dim=d, builder="pipnn", metric="ip", fastscan=True) as mv_idx:
        mv_idx.fit_multivector(docs, threads=4)
        doc_ids, doc_scores = mv_idx.search_multivector(q_toks, k=5, cand_per_token=32, ef=64, threads=4)
        assert doc_ids[0] == 7, f"Expected top MaxSim doc 7, got {doc_ids[0]}"
        assert np.all(doc_scores[:-1] >= doc_scores[1:])

    # 4. Dynamic add / remove / compact
    with bitstrata.Index(dim=d, builder="pipnn", metric="l2") as d_idx:
        d_idx.fit(xb[:1024], threads=4)
        s = d_idx.add(xb[1024:1280])
        assert s == 1024 and d_idx.live_count == 1280
        del_ids = np.arange(0, 200, dtype=np.uint64)
        d_idx.remove(del_ids)
        assert d_idx.live_count == 1080
        ids_d, _ = d_idx.search(xq, k=k, ef=128, rerank_k=32, threads=4)
        assert np.all(ids_d >= 200), "Deleted ID leaked in Python dynamic search!"
        d_idx.compact(threads=4)
        assert d_idx.live_count == 1080

    run_hostile_boundary_tests(xb, xq, d)
    print(f"[PY] PASS: v{bitstrata.__version__} l2 R@10={r_fp32:.4f} filt10%={r_filt:.4f} mmap=PASS maxsim=PASS metrics=PASS dynamic=PASS hostile=PASS")


if __name__ == "__main__":
    main()
