"""Zero-binding-dependency ctypes + NumPy interface for BitStrata v4.2 (v1.1.1)."""

from __future__ import annotations

import ctypes
import math
import os
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

__version__ = "1.1.1"
__all__ = ["Index", "active_simd", "BitStrataError", "__version__"]


class BitStrataError(RuntimeError):
    """Raised when a native libbitstrata call returns an error."""


def _find_library() -> Path:
    env_path = os.environ.get("BITSTRATA_LIB")
    if env_path:
        p = Path(env_path).expanduser().resolve()
        if p.is_file():
            return p
        raise BitStrataError(f"BITSTRATA_LIB points to missing file: {p}")

    pkg_dir = Path(__file__).resolve().parent
    candidates = [
        pkg_dir / "libbitstrata.so",
        pkg_dir.parent.parent / "build" / "libbitstrata.so",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    raise BitStrataError(
        "Could not locate libbitstrata.so. Build with `make shared-portable` "
        "or set BITSTRATA_LIB."
    )


def _load_lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(_find_library()))

    lib.bs_create.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_float,
    ]
    lib.bs_create.restype = ctypes.c_void_p

    lib.bs_destroy.argtypes = [ctypes.c_void_p]
    lib.bs_destroy.restype = None

    lib.bs_fit.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint64,
        ctypes.c_int,
    ]
    lib.bs_fit.restype = ctypes.c_int

    lib.bs_search.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint64,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.bs_search.restype = ctypes.c_int

    lib.bs_drop_raw.argtypes = [ctypes.c_void_p]
    lib.bs_drop_raw.restype = ctypes.c_int

    lib.bs_save.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.bs_save.restype = ctypes.c_int

    lib.bs_load.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint64,
    ]
    lib.bs_load.restype = ctypes.c_int

    lib.bs_active_simd.argtypes = []
    lib.bs_active_simd.restype = ctypes.c_char_p

    lib.bs_last_error.argtypes = []
    lib.bs_last_error.restype = ctypes.c_char_p

    return lib


_LIB: Optional[ctypes.CDLL] = None


def _get_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        _LIB = _load_lib()
    return _LIB


def _last_error(lib: ctypes.CDLL) -> str:
    raw = lib.bs_last_error()
    return raw.decode("utf-8", errors="replace") if raw else "unknown error"


def active_simd() -> str:
    """Return the active runtime SIMD backend name."""
    lib = _get_lib()
    raw = lib.bs_active_simd()
    return raw.decode("utf-8") if raw else "scalar"


class Index:
    """High-dimensional BitStrata v4.2 (Split-Bit Extended-RaBitQ + PiPNN) index."""

    def __init__(
        self,
        dim: int,
        degree: int = 0,
        builder: str = "pipnn",
        prefilter: str = "auto",
        bq: int = 4,
        slice_z: float = 2.2,
    ) -> None:
        self._lib: Optional[ctypes.CDLL] = None
        self._handle: Optional[int] = None
        self.dim = int(dim)
        if not math.isfinite(float(slice_z)) or float(slice_z) < 0.0:
            raise ValueError("slice_z must be finite and >= 0")
        lib = _get_lib()
        self._lib = lib
        handle = lib.bs_create(
            self.dim,
            int(degree),
            builder.encode("utf-8"),
            prefilter.encode("utf-8"),
            int(bq),
            ctypes.c_float(float(slice_z)),
        )
        if not handle:
            raise BitStrataError(f"bs_create failed: {_last_error(lib)}")
        self._handle = int(handle)

    def _ptr(self) -> ctypes.c_void_p:
        if self._handle is None or self._lib is None:
            raise BitStrataError("Index has been closed")
        return ctypes.c_void_p(self._handle)

    def close(self) -> None:
        if self._handle is not None and self._lib is not None:
            self._lib.bs_destroy(ctypes.c_void_p(self._handle))
            self._handle = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def __enter__(self) -> "Index":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def _validate_matrix(self, arr: np.ndarray, name: str) -> np.ndarray:
        if not isinstance(arr, np.ndarray):
            raise TypeError(f"{name} must be a numpy.ndarray of dtype float32")
        if arr.dtype != np.float32:
            raise TypeError(f"{name} must have dtype float32, got {arr.dtype}")
        if arr.ndim != 2 or arr.shape[1] != self.dim:
            raise ValueError(f"{name} must have shape (N, {self.dim}), got {arr.shape}")
        if not arr.flags["C_CONTIGUOUS"]:
            return np.ascontiguousarray(arr, dtype=np.float32)
        return arr

    def fit(self, xb: np.ndarray, threads: int = 0) -> "Index":
        xb_c = self._validate_matrix(xb, "xb")
        if xb_c.shape[0] == 0:
            raise ValueError("xb must contain at least one vector")
        t_i = int(threads)
        if t_i < 0:
            raise ValueError("threads must be >= 0")
        ptr = self._ptr()
        assert self._lib is not None
        rc = self._lib.bs_fit(
            ptr,
            xb_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_uint64(xb_c.shape[0]),
            t_i,
        )
        if rc != 0:
            raise BitStrataError(f"bs_fit failed: {_last_error(self._lib)}")
        return self

    def search(
        self,
        xq: np.ndarray,
        k: int = 10,
        ef: int = 64,
        rerank_k: int = 32,
        rerank_mode: str = "auto",
        fixed_ef: bool = True,
        threads: int = 0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        xq_c = self._validate_matrix(xq, "xq")
        nq = int(xq_c.shape[0])
        if nq <= 0:
            raise ValueError(f"xq must have at least 1 query row, got {nq}")
        k_i = int(k)
        ef_i = int(ef)
        rk_i = int(rerank_k)
        t_i = int(threads)
        if k_i <= 0 or k_i > 128:
            raise ValueError(f"k must be in [1, 128], got {k_i}")
        if ef_i <= 0:
            raise ValueError(f"ef must be > 0, got {ef_i}")
        if rk_i < 0:
            raise ValueError(f"rerank_k must be >= 0, got {rk_i}")
        if t_i < 0:
            raise ValueError(f"threads must be >= 0, got {t_i}")
        if rerank_mode not in ("auto", "fp32", "nested8", "none"):
            raise ValueError(
                f"rerank_mode must be one of 'auto', 'fp32', 'nested8', 'none', got {rerank_mode!r}"
            )
        out_ids = np.empty((nq, k_i), dtype=np.uint32)
        out_dists = np.empty((nq, k_i), dtype=np.float32)
        ptr = self._ptr()
        assert self._lib is not None
        if nq == 0:
            return out_ids, out_dists
        rc = self._lib.bs_search(
            ptr,
            xq_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_uint64(nq),
            k_i,
            ef_i,
            rk_i,
            rerank_mode.encode("utf-8"),
            1 if fixed_ef else 0,
            t_i,
            out_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            out_dists.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if rc != 0:
            raise BitStrataError(f"bs_search failed: {_last_error(self._lib)}")
        return out_ids, out_dists

    def drop_raw(self) -> None:
        ptr = self._ptr()
        assert self._lib is not None
        rc = self._lib.bs_drop_raw(ptr)
        if rc != 0:
            raise BitStrataError(f"bs_drop_raw failed: {_last_error(self._lib)}")

    def save(self, path: str | os.PathLike[str]) -> None:
        ptr = self._ptr()
        assert self._lib is not None
        rc = self._lib.bs_save(ptr, os.fspath(path).encode("utf-8"))
        if rc != 0:
            raise BitStrataError(f"bs_save failed: {_last_error(self._lib)}")

    def load(
        self,
        path: str | os.PathLike[str],
        xb: Optional[np.ndarray] = None,
    ) -> "Index":
        ptr = self._ptr()
        assert self._lib is not None
        if xb is None:
            xb_ptr = ctypes.POINTER(ctypes.c_float)()
            xb_n = ctypes.c_uint64(0)
        else:
            xb_c = self._validate_matrix(xb, "xb")
            xb_ptr = xb_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            xb_n = ctypes.c_uint64(xb_c.shape[0])
        rc = self._lib.bs_load(ptr, os.fspath(path).encode("utf-8"), xb_ptr, xb_n)
        if rc != 0:
            raise BitStrataError(f"bs_load failed: {_last_error(self._lib)}")
        return self
