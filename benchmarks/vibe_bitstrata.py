"""VIBE benchmark adapter for BitStrata v6.0 (Public Release v3.0.0)."""

from __future__ import annotations

import os
from typing import Any, List, Optional, Tuple

import numpy as np

from bitstrata import Index


def _map_metric(distance_metric: str) -> str:
    m = distance_metric.strip().lower()
    if m in ("euclidean", "l2"):
        return "l2"
    if m in ("cosine", "angular"):
        return "cosine"
    if m in ("ip", "dot", "inner_product", "mips"):
        return "ip"
    raise ValueError(f"Unsupported VIBE distance metric for BitStrata: {distance_metric!r}")


def _rss_bytes() -> int:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return int(parts[1]) * 1024
    except OSError:
        pass
    return 0


class BitStrataVIBE:
    """Drop-in VIBE-compatible ANN benchmark wrapper for BitStrata v6.0."""

    def __init__(
        self,
        metric: str = "euclidean",
        degree: int = 32,
        builder: str = "pipnn",
        prefilter: str = "auto",
        bq: int = 4,
        fastscan: bool = True,
        drop_raw: bool = False,
        threads: int = 0,
    ) -> None:
        self.vibe_metric = metric
        self.metric = _map_metric(metric)
        self.degree = int(degree)
        self.builder = builder
        self.prefilter = prefilter
        self.bq = int(bq)
        self.fastscan = bool(fastscan)
        self.drop_raw = bool(drop_raw)
        self.threads = int(threads)
        self.ef = 64
        self.rerank_k = 32
        self.rerank_mode = "auto"
        self.fixed_ef = True
        self._index: Optional[Index] = None
        self._last_ids: Optional[np.ndarray] = None
        self._last_dists: Optional[np.ndarray] = None
        self._rss_before = 0
        self._rss_after = 0

    def fit(self, X: np.ndarray) -> None:
        xb = np.ascontiguousarray(X, dtype=np.float32)
        if xb.ndim != 2 or xb.shape[0] == 0:
            raise ValueError(f"Expected non-empty 2D float32 array, got shape {xb.shape}")
        self._rss_before = _rss_bytes()
        idx = Index(
            dim=int(xb.shape[1]),
            degree=self.degree,
            builder=self.builder,
            prefilter=self.prefilter,
            bq=self.bq,
            metric=self.metric,
            fastscan=self.fastscan,
        )
        idx.fit(xb, threads=self.threads)
        if self.drop_raw:
            idx.drop_raw()
        self._index = idx
        self._rss_after = _rss_bytes()

    def set_query_arguments(
        self,
        ef: int = 64,
        rerank_k: int = 32,
        rerank_mode: str = "auto",
        fixed_ef: bool = True,
        fastscan: Optional[bool] = None,
    ) -> None:
        self.ef = int(ef)
        self.rerank_k = int(rerank_k)
        self.rerank_mode = str(rerank_mode)
        self.fixed_ef = bool(fixed_ef)
        if fastscan is not None:
            self.fastscan = bool(fastscan)

    def query(self, v: np.ndarray, n: int) -> np.ndarray:
        if self._index is None:
            raise RuntimeError("BitStrataVIBE.fit() must be called before query()")
        q = np.ascontiguousarray(np.asarray(v, dtype=np.float32).reshape(1, -1))
        ids, _ = self._index.search(
            q,
            k=int(n),
            ef=self.ef,
            rerank_k=self.rerank_k,
            rerank_mode=self.rerank_mode,
            fixed_ef=self.fixed_ef,
            threads=1,
            fastscan=self.fastscan,
        )
        return ids[0]

    def batch_query(self, X: np.ndarray, n: int) -> Tuple[np.ndarray, np.ndarray]:
        if self._index is None:
            raise RuntimeError("BitStrataVIBE.fit() must be called before batch_query()")
        xq = np.ascontiguousarray(X, dtype=np.float32)
        ids, dists = self._index.search(
            xq,
            k=int(n),
            ef=self.ef,
            rerank_k=self.rerank_k,
            rerank_mode=self.rerank_mode,
            fixed_ef=self.fixed_ef,
            threads=self.threads,
            fastscan=self.fastscan,
        )
        self._last_ids = ids
        self._last_dists = dists
        return ids, dists

    def get_batch_results(self) -> Optional[np.ndarray]:
        return self._last_ids

    def get_memory_usage(self) -> int:
        cur = _rss_bytes()
        if cur > 0 and self._rss_before > 0 and cur >= self._rss_before:
            return cur - self._rss_before
        return self._rss_after if self._rss_after > 0 else cur

    def __str__(self) -> str:
        return (
            f"BitStrataVIBE(metric={self.vibe_metric}, R={self.degree}, "
            f"builder={self.builder}, fastscan={self.fastscan}, "
            f"ef={self.ef}, rerank_k={self.rerank_k}, mode={self.rerank_mode})"
        )
