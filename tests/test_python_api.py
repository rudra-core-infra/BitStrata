"""End-to-end & adversarial Python ctypes + NumPy suite for BitStrata v4.2 (v1.1.1)."""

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
    ]:
        expect_raises((ValueError, RuntimeError), lambda kw=kwargs: bitstrata.Index(**kw), label)

    # Search/save/drop_raw before fit must raise RuntimeError cleanly.
    with bitstrata.Index(dim=d) as empty_idx:
        expect_raises(RuntimeError, lambda: empty_idx.search(xq, k=10), "search before fit")
        expect_raises(RuntimeError, lambda: empty_idx.drop_raw(), "drop_raw before fit")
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

    # Strict float32 dtype enforcement (reject float64, int32, lists, 1D arrays, mismatched dim).
    with bitstrata.Index(dim=d, builder="pipnn") as idx:
        expect_raises(TypeError, lambda: idx.fit(xb.astype(np.float64)), "fit float64")
        expect_raises(TypeError, lambda: idx.fit(xb.astype(np.int32)), "fit int32")
        expect_raises(TypeError, lambda: idx.fit(xb.tolist()), "fit python list")
        expect_raises(ValueError, lambda: idx.fit(xb[0]), "fit 1D array")
        expect_raises(ValueError, lambda: idx.fit(xb[:, :-1]), "fit mismatched dim")
        expect_raises(ValueError, lambda: idx.fit(xb[:0]), "fit empty n=0")
        expect_raises(ValueError, lambda: idx.fit(xb, threads=-1), "fit negative threads")

        # NaN / Inf rejection at boundary.
        xb_nan = xb.copy()
        xb_nan[7, 3] = np.float32("nan")
        expect_raises((ValueError, RuntimeError), lambda: idx.fit(xb_nan), "fit NaN")

        xb_inf = xb.copy()
        xb_inf[12, 5] = np.float32("inf")
        expect_raises((ValueError, RuntimeError), lambda: idx.fit(xb_inf), "fit Inf")

        # Non-contiguous float32 slices (strided + Fortran/transposed) must succeed transparently.
        xb_strided = xb[::2]
        assert not xb_strided.flags["C_CONTIGUOUS"]
        idx.fit(xb_strided, threads=2)

        xq_strided = xq[::2]
        assert not xq_strided.flags["C_CONTIGUOUS"]
        ids_s, dists_s = idx.search(xq_strided, k=5, ef=64, threads=2)
        assert ids_s.shape == (xq_strided.shape[0], 5)
        assert dists_s.shape == (xq_strided.shape[0], 5)

        xb_fortran = np.asfortranarray(xb[:256])
        assert not xb_fortran.flags["C_CONTIGUOUS"]
        idx.fit(xb_fortran, threads=2)
        xq_t = np.ascontiguousarray(xq[:16].T).T
        assert not xq_t.flags["C_CONTIGUOUS"]
        ids_t, dists_t = idx.search(xq_t, k=5, ef=64, threads=2)
        assert ids_t.shape == (16, 5) and dists_t.shape == (16, 5)

        # Search input validation.
        expect_raises(TypeError, lambda: idx.search(xq.astype(np.float64), k=5), "search float64")
        expect_raises(TypeError, lambda: idx.search(xq.astype(np.int32), k=5), "search int32")
        expect_raises(ValueError, lambda: idx.search(xq[0], k=5), "search 1D query")
        expect_raises(ValueError, lambda: idx.search(xq[:, :-1], k=5), "search mismatched dim")
        expect_raises(ValueError, lambda: idx.search(xq[:0], k=5), "search nq=0")
        expect_raises(ValueError, lambda: idx.search(xq, k=0), "search k=0")
        expect_raises(ValueError, lambda: idx.search(xq, k=129), "search k=129")
        expect_raises(ValueError, lambda: idx.search(xq, k=5, ef=0), "search ef=0")
        expect_raises(ValueError, lambda: idx.search(xq, k=5, rerank_k=-1), "search rerank_k<0")
        expect_raises(ValueError, lambda: idx.search(xq, k=5, threads=-1), "search threads<0")
        expect_raises(ValueError, lambda: idx.search(xq, k=5, rerank_mode="bogus"), "search mode")

        xq_nan = xq[:4].copy()
        xq_nan[2, 1] = np.float32("nan")
        expect_raises((ValueError, RuntimeError), lambda: idx.search(xq_nan, k=5), "search NaN")

        # k > n on tiny dataset must be rejected cleanly or padded without UB.
        xb_tiny = xb[:4].copy()
        with bitstrata.Index(dim=d, builder="pipnn") as tiny_idx:
            tiny_idx.fit(xb_tiny, threads=1)
            ids_k, dists_k = tiny_idx.search(xq[:4], k=10, ef=16, threads=1)
            assert ids_k.shape == (4, 10) and dists_k.shape == (4, 10)
            assert np.all(ids_k[:, :4] < 4)

        # Double drop_raw must remain idempotent and safe.
        idx.drop_raw()
        idx.drop_raw()

        # Corrupt file load must fail cleanly without poisoning an already-fitted index.
        with tempfile.TemporaryDirectory() as tmp:
            bad_path = os.path.join(tmp, "corrupt.bstr")
            with open(bad_path, "wb") as fh:
                fh.write(b"BSTRv400\x00\x00\x00\x00\xff\xff\xff\x7f")
            expect_raises(RuntimeError, lambda: idx.load(bad_path), "load corrupt bstr")
            ids_after, _ = idx.search(xq[:4], k=4, ef=32, threads=1)
            assert ids_after.shape == (4, 4)

            good_path = os.path.join(tmp, "good.bstr")
            idx.save(good_path)
            expect_raises(
                (ValueError, RuntimeError, TypeError),
                lambda: idx.load(good_path, xb=xb[:10]),
                "load mismatched optional xb count",
            )


def main() -> None:
    simd = bitstrata.active_simd()
    assert simd in {"avx512_vnni", "avx512_vpopcnt", "avx2_fma", "scalar"}, f"unexpected simd: {simd}"
    print(f"[PY] active_simd = {simd}  version = {bitstrata.__version__}")

    rng = np.random.default_rng(4242)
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

        assert r_fp32 >= 0.90 and r_fp32 >= r_n8, f"FP32 recall too low: {r_fp32:.4f}"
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

    run_hostile_boundary_tests(xb, xq, d)

    print(
        f"[PY] PASS: pure4 R@10={r_p4:.4f}  nested8 R@10={r_n8:.4f}  "
        f"fp32 R@10={r_fp32:.4f}  1T==4T=PASS  save/load=PASS  hostile=PASS"
    )


if __name__ == "__main__":
    main()
