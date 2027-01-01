"""Equivalence tests for cut-and-rejoin refactor & shared vesuvius_spatial_core.h."""
import hashlib
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import native_neighbors
import scans


def _py_cells(P):
    c = np.floor_divide(P.astype(np.int64), 8)
    return (c[:, 0] << 40) | (c[:, 1] << 20) | c[:, 2]


def _py_nearest(Q, P, K, I, reach=5.5):
    rad2 = float(reach) * float(reach)
    out = np.full(len(Q), -1, dtype=np.int64)
    for i in range(len(Q)):
        q0, q1, q2 = Q[i, 0], Q[i, 1], Q[i, 2]
        b0, b1, b2 = int(q0) // 8, int(q1) // 8, int(q2) // 8
        best = rad2
        for a in (-1, 0, 1):
            c0 = b0 + a
            if c0 < 0:
                continue
            for b in (-1, 0, 1):
                c1 = b1 + b
                if c1 < 0:
                    continue
                for e in (-1, 0, 1):
                    c2 = b2 + e
                    if c2 < 0:
                        continue
                    kk = (c0 << 40) | (c1 << 20) | c2
                    j = int(np.searchsorted(K, kk))
                    while j < len(K) and K[j] == kk:
                        w = int(I[j])
                        j += 1
                        d0 = P[w, 0] - q0
                        d1 = P[w, 1] - q1
                        d2 = P[w, 2] - q2
                        r = (d0 * d0 + d1 * d1) + d2 * d2
                        if float(r) < best:
                            best = float(r)
                            out[i] = w
    return out


def test_shared_header_sha256_matches_vesuvius_accelerators():
    peer = next(
        (
            ROOT.parent / name / "native" / "vesuvius_spatial_core.h"
            for name in ("vesuvius-accelerators", "verda-offload")
            if (ROOT.parent / name / "native" / "vesuvius_spatial_core.h").exists()
        ),
        None,
    )
    local = ROOT / "vesuvius_spatial_core.h"
    if peer is None:
        pytest.skip("vesuvius-accelerators sibling fork not present")
    assert hashlib.sha256(local.read_bytes()).digest() == hashlib.sha256(peer.read_bytes()).digest()


def test_native_neighbors_matches_reference():
    rng = np.random.default_rng(2026)
    P32 = rng.uniform(0.0, 200.0, size=(512, 3)).astype(np.float32)
    Q32 = rng.uniform(0.0, 200.0, size=(128, 3)).astype(np.float32)
    k_nat = native_neighbors.cells(P32)
    np.testing.assert_array_equal(k_nat, _py_cells(P32))
    order = np.argsort(k_nat, kind="stable")
    K, I = k_nat[order], order.astype(np.int64)
    np.testing.assert_array_equal(
        native_neighbors.nearest(Q32, P32, K, I, reach=5.5),
        _py_nearest(Q32, P32, K, I, reach=5.5),
    )
    # Also float64 including exact tie cases
    P64 = np.array([[10.0, 10.0, 10.0], [12.0, 10.0, 10.0], [10.0, 12.0, 10.0]], dtype=np.float64)
    Q64 = np.array([[11.0, 11.0, 10.0], [100.0, 100.0, 100.0]], dtype=np.float64)
    k64 = native_neighbors.cells(P64)
    o64 = np.argsort(k64, kind="stable")
    np.testing.assert_array_equal(
        native_neighbors.nearest(Q64, P64, k64[o64], o64.astype(np.int64), reach=5.5),
        _py_nearest(Q64, P64, k64[o64], o64.astype(np.int64), reach=5.5),
    )


def test_native_neighbors_matches_numba_traces_if_installed():
    pytest.importorskip("numba")
    import traces

    rng = np.random.default_rng(2026)
    P32 = rng.uniform(0.0, 200.0, size=(256, 3)).astype(np.float32)
    Q32 = rng.uniform(0.0, 200.0, size=(128, 3)).astype(np.float32)
    k_nat = native_neighbors.cells(P32)
    np.testing.assert_array_equal(k_nat, traces.cells(P32))
    order = np.argsort(k_nat, kind="stable")
    K, I = k_nat[order], order.astype(np.int64)
    np.testing.assert_array_equal(
        native_neighbors.nearest(Q32, P32, K, I, reach=5.5),
        traces.nearest(Q32, P32, K, I, reach=5.5),
    )


def test_known_npz_and_sheet_recovery_import():
    known = sorted((ROOT / "known").glob("*.npz"))
    assert len(known) >= 1
    with np.load(known[0]) as z:
        assert {"name", "grid", "zyx"}.issubset(set(z.files))
    assert hasattr(scans, "Scan")
    # sheet_recovery_v3.flat uses numba decorator at import time
    pytest.importorskip("numba")
    import sheet_recovery_v3
    assert hasattr(sheet_recovery_v3, "flat")
    assert hasattr(sheet_recovery_v3, "layers")
    assert hasattr(sheet_recovery_v3, "wrapping")
