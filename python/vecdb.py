"""Python wrapper around libvecdb (C++). Vectors go in and out as numpy arrays."""
import ctypes as C
import os
import sys

import numpy as np

L2, COSINE = 0, 1
_METRICS = {"l2": L2, "cosine": COSINE}


def _load():
    here = os.path.dirname(os.path.abspath(__file__))
    ext = "dylib" if sys.platform == "darwin" else "so"
    path = os.environ.get("VECDB_LIB") or os.path.join(here, "..", "build", f"libvecdb.{ext}")
    lib = C.CDLL(path)
    f32p, i64p, u8p = C.POINTER(C.c_float), C.POINTER(C.c_int64), C.POINTER(C.c_uint8)
    lib.vdb_create.restype = C.c_void_p
    lib.vdb_create.argtypes = [C.c_int, C.c_int, C.c_int, C.c_int, C.c_uint64]
    lib.vdb_free.argtypes = [C.c_void_p]
    lib.vdb_add.restype = C.c_int64
    lib.vdb_add.argtypes = [C.c_void_p, f32p, C.c_size_t, C.c_int]
    lib.vdb_repair.restype = C.c_size_t
    lib.vdb_repair.argtypes = [C.c_void_p]
    lib.vdb_size.restype = C.c_size_t
    lib.vdb_size.argtypes = [C.c_void_p]
    lib.vdb_dim.argtypes = [C.c_void_p]
    lib.vdb_metric.argtypes = [C.c_void_p]
    for fn in (lib.vdb_search,):
        fn.restype = None
        fn.argtypes = [C.c_void_p, f32p, C.c_size_t, C.c_int, C.c_int, u8p, i64p, f32p, C.c_int]
    lib.vdb_search_exact.restype = None
    lib.vdb_search_exact.argtypes = [C.c_void_p, f32p, C.c_size_t, C.c_int, u8p, i64p, f32p, C.c_int]
    lib.vdb_save.argtypes = [C.c_void_p, C.c_char_p]
    lib.vdb_load.restype = C.c_void_p
    lib.vdb_load.argtypes = [C.c_char_p]
    lib.vdb_last_error.restype = C.c_char_p
    lib.vdb_stats.argtypes = [C.c_void_p, C.POINTER(C.c_uint64)]
    return lib


_lib = _load()


def _f32(a, dim):
    a = np.ascontiguousarray(a, dtype=np.float32)
    if a.ndim == 1:
        a = a[None, :]
    if a.ndim != 2 or a.shape[1] != dim:
        raise ValueError(f"expected vectors of length {dim}, got shape {a.shape}")
    return a


class Index:
    """HNSW index. metric is "l2" or "cosine"."""

    def __init__(self, dim, metric="cosine", M=16, ef_construction=200, seed=42, _handle=None):
        if _handle is None:
            _handle = _lib.vdb_create(dim, _METRICS[metric], M, ef_construction, seed)
            if not _handle:
                raise ValueError(_lib.vdb_last_error().decode())
        self._h = _handle
        self.dim = _lib.vdb_dim(self._h)
        self.metric = "cosine" if _lib.vdb_metric(self._h) == COSINE else "l2"

    def __del__(self):
        if getattr(self, "_h", None):
            _lib.vdb_free(self._h)
            self._h = None

    def __len__(self):
        return _lib.vdb_size(self._h)

    def add(self, vectors, threads=0):
        """Add rows; returns the id of the first one (ids count up from there)."""
        v = _f32(vectors, self.dim)
        first = _lib.vdb_add(self._h, v.ctypes.data_as(C.POINTER(C.c_float)), len(v), threads)
        if first < 0:
            raise MemoryError(_lib.vdb_last_error().decode())
        return first

    def _mask(self, allow):
        if allow is None:
            return None, None
        allow = np.asarray(allow)
        if allow.dtype == bool:
            if len(allow) != len(self):
                raise ValueError("boolean allow needs one entry per stored vector")
            bits = allow
        else:
            bits = np.zeros(len(self), dtype=bool)
            bits[allow] = True
        packed = np.packbits(bits, bitorder="little")
        return packed, packed.ctypes.data_as(C.POINTER(C.c_uint8))

    def search(self, queries, k=10, ef=64, allow=None, threads=1, exact=False):
        """Return (ids, distances), each shaped (number of queries, k).

        allow: optional list of ids (or a boolean array, one entry per stored vector)
        that results are limited to. exact=True checks every vector.
        """
        q = _f32(queries, self.dim)
        ids = np.empty((len(q), k), dtype=np.int64)
        dist = np.empty((len(q), k), dtype=np.float32)
        keep, mask = self._mask(allow)
        qp = q.ctypes.data_as(C.POINTER(C.c_float))
        ip, dp = ids.ctypes.data_as(C.POINTER(C.c_int64)), dist.ctypes.data_as(C.POINTER(C.c_float))
        if exact:
            _lib.vdb_search_exact(self._h, qp, len(q), k, mask, ip, dp, threads)
        else:
            _lib.vdb_search(self._h, qp, len(q), k, ef, mask, ip, dp, threads)
        del keep
        return ids, dist

    def repair(self):
        """Re-link any vector no search could reach; returns how many there were."""
        return _lib.vdb_repair(self._h)

    def save(self, path):
        if _lib.vdb_save(self._h, os.fsencode(path)) != 0:
            raise OSError(_lib.vdb_last_error().decode())

    @classmethod
    def load(cls, path):
        h = _lib.vdb_load(os.fsencode(path))
        if not h:
            raise OSError(_lib.vdb_last_error().decode())
        return cls(0, _handle=h)

    def stats(self):
        out = (C.c_uint64 * 4)()
        _lib.vdb_stats(self._h, out)
        n = len(self)
        return {"max_level": C.c_int64(out[0]).value, "entry": out[1],
                "avg_links": out[2] / n if n else 0.0, "reachable": out[3], "size": n}
