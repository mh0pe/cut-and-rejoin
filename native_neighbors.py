# SPDX-License-Identifier: MIT
# Copyright (c) 2026 mh0pe
"""Optional CPU implementation of traces.cells and traces.nearest.

Build libnative_neighbors.so alongside this module as shown in native_neighbors.c.
There is no compilation at import time.
"""
import ctypes as ct
from pathlib import Path

import numpy as np


_BACKEND = "local"
try:
    _lib = ct.CDLL(str(Path(__file__).resolve().with_name("libnative_neighbors.so")))
except OSError as exc:
    try:
        from native import kernels as _vk  # type: ignore
        _lib = None
        _BACKEND = "vesuvius_core"
    except ImportError:
        raise ImportError(f"Native neighbor library unavailable: {exc}") from exc

_ptr = ct.c_void_p
_size = ct.c_int64
if _BACKEND == "local":
    try:
        _keys = {np.float32: _lib.keys_cpu_f32, np.float64: _lib.keys_cpu_f64}
        _search = {np.float32: _lib.nearest_hash_cpu_f32, np.float64: _lib.nearest_hash_cpu_f64}
    except AttributeError as exc:
        raise ImportError("Rebuild libnative_neighbors.so from native_neighbors.c") from exc
    for _fn in _keys.values():
        _fn.argtypes = [_ptr, _size, _ptr]
        _fn.restype = None
    for _fn in _search.values():
        _fn.argtypes = [_ptr, _size, _ptr, _ptr, _ptr, _size, ct.c_double, _ptr]
        _fn.restype = None


def _points(a, dtype):
    a = np.require(a, dtype=dtype, requirements=["C", "A"])
    if a.ndim != 2 or a.shape[1] != 3:
        raise ValueError("Expected an (N, 3) array of z, y, x coordinates")
    # Coordinates are cast to int64 in C. Leave room for the adjacent cells.
    if a.size and not (-2**62 < a.min() and a.max() < 2**62):
        raise ValueError("Coordinates must be finite and in range")
    return a


def cells(P):
    """Return the key of the eight-voxel cell containing each point."""
    if _BACKEND == "vesuvius_core":
        return _vk.cells(P)
    dtype = np.float32 if np.asarray(P).dtype == np.float32 else np.float64
    P = _points(P, dtype)
    out = np.empty(len(P), dtype=np.int64)
    _keys[dtype](P.ctypes.data, len(P), out.ctypes.data)
    return out


def nearest(Q, P, K, I, reach=5.5):
    """Closest index in P for each query in Q, or -1 when outside reach.

    I is a stable sort of the cell keys of P and K holds those keys in
    sorted order. The search visits the query cell and its 26 neighbors.
    """
    if _BACKEND == "vesuvius_core":
        return _vk.nearest(Q, P, K, I, reach=reach)
    single = np.asarray(Q).dtype == np.float32 and np.asarray(P).dtype == np.float32
    dtype = np.float32 if single else np.float64
    Q, P = _points(Q, dtype), _points(P, dtype)
    K = np.require(K, dtype=np.int64, requirements=["C", "A"])
    I = np.require(I, dtype=np.int64, requirements=["C", "A"])
    if K.ndim != 1 or K.shape != I.shape:
        raise ValueError("Sorted keys and indices must be matching vectors")
    if I.size and (I.min() < 0 or I.max() >= len(P)):
        raise ValueError("Point index outside P")
    out = np.empty(len(Q), dtype=np.int64)
    _search[dtype](Q.ctypes.data, len(Q), P.ctypes.data, K.ctypes.data,
                   I.ctypes.data, len(K), float(reach), out.ctypes.data)
    return out
