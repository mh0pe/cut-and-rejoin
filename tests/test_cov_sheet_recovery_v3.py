"""Comprehensive offline synthetic unit tests for sheet_recovery_v3, scans, and results.charts."""
from __future__ import annotations

import ctypes
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import runpy
import shutil
import sys
import types
import urllib.error

import numcodecs
import numpy as np
from PIL import Image
import pytest
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from results import charts
import scans
import sheet_recovery_v3
from sheet_recovery_v3 import flat, layers, wrapping


# ---------------------------------------------------------------------------
# 1. sheet_recovery_v3/__init__.py
# ---------------------------------------------------------------------------


def test_package_exports():
    assert sheet_recovery_v3.__all__ == ["flat", "layers", "wrapping"]
    assert sheet_recovery_v3.flat is flat
    assert sheet_recovery_v3.layers is layers
    assert sheet_recovery_v3.wrapping is wrapping


# ---------------------------------------------------------------------------
# 2. sheet_recovery_v3/flat.py
# ---------------------------------------------------------------------------


def _make_curved_grid(H: int = 20, W: int = 25, step: float = 2.0) -> np.ndarray:
    """Synthetic curved sheet with mild non-uniform parametrization (st = 4 * step)."""
    st = 4.0 * step
    rr, cc = np.meshgrid(np.arange(H, dtype=np.float64), np.arange(W, dtype=np.float64), indexing="ij")
    # Mildly compressed on left, mildly stretched on right so layout iterates > 2 rounds
    s_arc = np.where(cc < W / 2, cc * (0.82 * st), (W / 2) * (0.82 * st) + (cc - W / 2) * (1.18 * st))
    radius = 120.0
    theta = s_arc / radius
    z = rr * st + 3.0 * np.sin(rr / 4.0) * np.cos(cc / 5.0)
    y = radius * np.sin(theta)
    x = radius * (1.0 - np.cos(theta))
    return np.stack([z, y, x], axis=-1).astype(np.float32)


def test_flat_filled_and_stretch_edge_cases():
    # Interior hole in regular grid
    P = _make_curved_grid(10, 12, step=2.0).astype(np.float64)
    ok = np.ones((10, 12), dtype=bool)
    ok[3:6, 4:8] = False
    out = flat.filled(P, ok, sweeps=6)
    assert out.shape == (10, 12, 3)
    assert np.isfinite(out).all()
    np.testing.assert_allclose(out[ok], P[ok])

    # Rectangular (2, 8) grid with one half empty hits coarsest-level partial fill branch
    P_rect = np.ones((2, 8, 3), dtype=np.float64) * 7.0
    ok_rect = np.zeros((2, 8), dtype=bool)
    ok_rect[:, :3] = True
    out_rect = flat.filled(P_rect, ok_rect, sweeps=3)
    np.testing.assert_allclose(out_rect, 7.0)

    # All-empty ok mask hits fallback 0.0 branch cleanly
    ok_none = np.zeros((4, 4), dtype=bool)
    out_none = flat.filled(np.ones((4, 4, 3), dtype=np.float64), ok_none, sweeps=2)
    np.testing.assert_allclose(out_none, 0.0)

    # Stretch singular values for orthogonal 3D derivatives of lengths 3 and 2
    gr = np.array([[[3.0, 0.0, 0.0]]])
    gc = np.array([[[0.0, 2.0, 0.0]]])
    s_hi, s_lo = flat.stretch(gr, gc)
    np.testing.assert_allclose(s_hi, [[3.0]])
    np.testing.assert_allclose(s_lo, [[2.0]])


def test_flat_twice_branches():
    # Branch 1: < 200 valid cells returns all-False immediately
    P_small = _make_curved_grid(10, 12, step=2.0).astype(np.float64)
    ok_small = np.ones((10, 12), dtype=bool)
    deep_small = np.ones((10, 12), dtype=np.float64)
    assert not flat.twice(P_small, ok_small, deep_small).any()

    # Branch 2: >= 200 valid cells with no 3D self-overlap
    P_clean = _make_curved_grid(16, 16, step=2.0).astype(np.float64)
    ok_clean = np.ones((16, 16), dtype=bool)
    deep_clean = np.full((16, 16), 5.0)
    assert not flat.twice(P_clean, ok_clean, deep_clean).any()

    # Branch 3: >= 200 valid cells where a 20x8 strip duplicates columns 0..7 at lower depth
    P_dup = _make_curved_grid(20, 26, step=2.0).astype(np.float64)
    P_dup[:, 18:26, :] = P_dup[:, 0:8, :] + np.array([0.5, 0.0, 0.0])
    ok_dup = np.ones((20, 26), dtype=bool)
    deep_dup = np.full((20, 26), 10.0)
    deep_dup[:, 18:26] = 1.0
    bad = flat.twice(P_dup, ok_dup, deep_dup)
    assert bad[:, 18:26].sum() >= 60
    assert not bad[:, :18].any()


def test_flat_raster_and_bil_direct():
    # 2x2 quad mesh with one active quad, one inactive quad, and one degenerate (collinear) quad
    Y = np.array(
        [
            [[0.0, 0.0], [0.0, 4.0], [0.0, 4.0]],
            [[4.0, 0.0], [4.0, 4.0], [4.0, 4.0]],
        ],
        dtype=np.float64,
    )
    use = np.array([[True, True]], dtype=bool)
    O = flat.raster(Y, use, 0.0, 0.0, 2.0, 3, 3)
    assert O.shape == (3, 3, 2)
    assert np.isfinite(O[1, 1]).all()

    use_off = np.array([[False, False]], dtype=bool)
    O_off = flat.raster(Y, use_off, 0.0, 0.0, 2.0, 3, 3)
    assert np.isnan(O_off).all()

    Z = np.arange(12, dtype=np.float64).reshape(3, 2, 2)
    rc = np.array([[0.5, 0.5]])
    interp = flat.bil(Z, rc)
    np.testing.assert_allclose(interp, [[Z[:2, :2, 0].mean(), Z[:2, :2, 1].mean()]])


def test_flat_flatten_early_returns_and_full_pipeline():
    # 1. Too few valid cells / min(H, W) < 6
    assert flat.flatten(np.zeros((5, 5, 3), dtype=np.float32), step=2.0) is None

    # 2. n0 >= 60, but connected kept components are all < 40 cells -> keep.sum() < 60
    V_islands = _make_curved_grid(12, 12, step=2.0)
    V_islands[:, 3, :] = np.nan
    V_islands[:, 7, :] = np.nan
    V_islands[5, :, :] = np.nan
    assert np.isfinite(V_islands).all(-1).sum() >= 60
    assert flat.flatten(V_islands, step=2.0) is None

    # 3. Comb mask: >= 60 connected valid cells, zero 2x2 valid quads -> g.sum() < 60
    V_comb = np.full((12, 12, 3), np.nan, dtype=np.float32)
    base = _make_curved_grid(12, 12, step=2.0)
    V_comb[0, :, :] = base[0, :, :]
    for col in (0, 2, 4, 6, 8, 10):
        V_comb[:, col, :] = base[:, col, :]
    assert np.isfinite(V_comb).all(-1).sum() >= 60
    assert flat.flatten(V_comb, step=2.0) is None

    # 4. Huge layout span across a bridged gap -> Hn * Wn > 6e7 guard triggers cleanly
    V_huge = _make_curved_grid(10, 12, step=2.0)
    V_huge[:, 5:7, :] = np.nan
    V_huge[:, 7:, :] += np.array([0.0, 2.0e5, 2.0e5], dtype=np.float32)
    assert flat.flatten(V_huge, step=2.0) is None

    # 5. Full curved surface with a hole, squashed cells, a jump, and a duplicate folded flap
    V = _make_curved_grid(22, 28, step=2.0)
    # Interior small hole
    V[9:11, 6:8, :] = np.nan
    # Locally squashed cell along row 4, col 10 (displaced > LOSS*st = 20 from both neighbors, < JUMP*st = 40)
    V[4, 10, 0] += 24.0
    # Duplicate folded strip on cols 21..27 separated by a jump at col 20->21, duplicating cols 2..8
    V[:, 21:28, :] = V[:, 2:9, :] + np.array([1.0, 0.0, 0.0], dtype=np.float32)

    res = flat.flatten(V, step=2.0)
    assert res is not None
    N, O_px, info = res
    assert N.ndim == 3 and N.shape[2] == 3
    assert O_px.shape[:2] == N.shape[:2] and O_px.shape[2] == 2
    assert info["kept"] >= 60
    assert info["squashed"] >= 1
    assert info["twice"] >= 60
    assert info["jumps"] >= 1
    assert info["was"] == (22, 28)
    assert 0.0 <= info["within10"] <= 1.0


# ---------------------------------------------------------------------------
# 3. sheet_recovery_v3/layers.py
# ---------------------------------------------------------------------------


class _InProcessPool:
    """Deterministic in-process replacement for multiprocessing fork Pool."""

    def __init__(self, procs=None):
        self.procs = procs

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def imap_unordered(self, fn, iterable, chunksize=1):
        return [fn(item) for item in iterable]


class _InProcessContext:
    def Pool(self, procs=None):
        return _InProcessPool(procs)


class FakePiece:
    """Minimal synthetic Piece matching the interface expected by sheet_recovery_v3.layers."""

    def __init__(self, name: str, P: np.ndarray, step: float = 10.0):
        self.name = name
        self.P = P.astype(np.float32)
        self.step = float(step)
        self.ok = np.isfinite(self.P).all(-1)
        # Normal along +z (axis 0) everywhere valid
        n = np.zeros_like(self.P, dtype=np.float32)
        n[..., 0] = 1.0
        self.n = np.where(self.ok[..., None], n, 0.0).astype(np.float32)
        self.rc = np.argwhere(self.ok)
        self.X = self.P[self.ok].astype(np.float32)
        self._tree = None

    def tree(self):
        if self._tree is None:
            self._tree = cKDTree(self.X)
        return self._tree


def _plane_grid(H: int, W: int, z0: float, y0: float = 0.0, x0: float = 0.0, spacing: float = 6.0) -> np.ndarray:
    rr, cc = np.meshgrid(np.arange(H, dtype=np.float32), np.arange(W, dtype=np.float32), indexing="ij")
    z = np.full((H, W), z0, dtype=np.float32)
    y = y0 + rr * spacing
    x = x0 + cc * spacing
    return np.stack([z, y, x], axis=-1)


def test_layers_divide_and_low_level_helpers():
    # Mutex watershed: negative edges block positive merges; foe sets merge with size swap; cycle skips
    edges = [
        (-5.0, 0, 1),
        (-4.0, 2, 3),
        (-3.5, 2, 4),  # node 2 has 2 foes {3, 4}, node 0 has 1 foe {1} -> triggers len(fa) < len(fb) swap
        (2.5, 0, 2),   # merge {0} and {2}
        (2.0, 0, 1),   # blocked because 1 is foe of {0, 2}
        (1.8, 3, 2),   # blocked because 3 is foe of {0, 2}
        (1.5, 0, 2),   # already same root -> cycle continue
        (1.2, 1, 3),   # valid merge
    ]
    roots = layers.divide(edges, 5)
    assert roots[0] == roots[2]
    assert roots[1] == roots[3]
    assert roots[0] != roots[1]
    assert roots[4] != roots[0]

    # foot() when target surface is beyond FAR returns empty indices
    c_far = FakePiece("far", _plane_grid(6, 6, z0=200.0))
    m, j, h = layers.foot(np.array([[0.0, 6.0, 6.0]]), np.array([[1.0, 0.0, 0.0]]), c_far)
    assert len(m) == 0 and len(j) == 0 and len(h) == 0

    # thick() on 0-column table returns default 15.0
    t_empty = layers.thick(np.empty((4, 0), dtype=np.float32))
    np.testing.assert_allclose(t_empty, 15.0)

    # pairs() when offset exceeds small patch grid
    g_tiny = {"R": 2, "Q": 2, "ok": np.ones(4, dtype=bool)}
    pa, pb = layers.pairs(g_tiny, (0, 3))
    assert len(pa) == 0 and len(pb) == 0


def test_layers_cut_masks_parts_and_bond(monkeypatch):
    monkeypatch.setattr(layers, "get_context", lambda mode="fork": _InProcessContext())

    H, W = 27, 27  # With step=10.0, patch size n=3 -> 9x9 = 81 patches
    # Four parallel smooth witness sheets at z = -30, -15, +15, +30
    witnesses = [FakePiece(f"w_{idx}", _plane_grid(H, W, z0=z0)) for idx, z0 in enumerate((-30.0, -15.0, 15.0, 30.0))]

    # Stepped target sheet: left half at z = 0, right half steps up by a layer to z = +15
    V_step = _plane_grid(H, W, z0=0.0)
    V_step[:, 15:, 0] = 15.0
    V_step[6:, 12:15, 0] = 15.0
    # Small 2-patch pocket (rows 0..5, cols 12..14) at z = -15 (< SMALL = 0.3 cm2, merged into big neighbor)
    V_step[:6, 12:15, 0] = -15.0
    # Two 1-patch interior holes: one inside flat z=0 region, one spanning the z=0 -> z=15 step
    V_step[12:15, 3:6, :] = np.nan
    V_step[12:15, 12:15, :] = np.nan
    p_stepped = FakePiece("stepped", V_step)

    # Co-planar companion sheet meeting the left half of p_stepped along col 0..9 at z = 0
    p_mate = FakePiece("mate", _plane_grid(H, 15, z0=0.0))

    # Isolated small valid piece (< SMALL area -> hits `if not big:` & empty ROW table)
    p_iso = FakePiece("iso", _plane_grid(6, 6, z0=0.0, y0=800.0, x0=800.0))

    # Sparse neighbor near y=1600, x=1600 that lands in D27 hash range with <3 points per patch
    V_sparse_a = _plane_grid(6, 6, z0=0.0, y0=1600.0, x0=1600.0)
    V_sparse_b = np.full((9, 9, 3), np.nan, dtype=np.float32)
    # 5 valid cells in a single patch far in z (= 61.5, mostly > 60 after h check) so len(m_) < 3 or n < 3
    V_sparse_b[:3, :3, :] = _plane_grid(3, 3, z0=58.0, y0=1600.0, x0=1616.0)
    p_sparse_a = FakePiece("sparse_a", V_sparse_a)
    p_sparse_b = FakePiece("sparse_b", V_sparse_b)

    # Empty all-NaN piece (hits empty _occ, _rows len(X)<4, _cut not g['ok'].any())
    p_empty = FakePiece("empty", np.full((6, 6, 3), np.nan, dtype=np.float32))

    pieces = [p_stepped, p_mate, *witnesses, p_iso, p_sparse_a, p_sparse_b, p_empty]
    logs = []
    lab = layers.cut(pieces, um=20.0, procs=1, rounds=3, say=lambda *a: logs.append(a))
    assert len(lab) == len(pieces)
    assert len(logs) >= 2
    # p_stepped must be cut into 2 parts (labels 0 and 1), while witnesses stay in 1 piece
    assert int(lab[0].max()) >= 1
    for wi in range(2, 6):
        assert int(lab[wi].max()) == 0
    assert (lab[-1] == -1).all()

    # Check masks() on uncut witness vs cut stepped sheet (including rim=0 and rim=1)
    assert layers.masks(2, rim=1) == [None]
    m_cut = layers.masks(0, rim=1)
    assert len(m_cut) >= 2 and all(m is not None for m in m_cut)
    m_cut_norim = layers.masks(0, rim=0)
    assert len(m_cut_norim) == len(m_cut)

    # Build piece dicts for parts() including 'at' and 'grown' fields; also test tiny-mask skip (<60 cells)
    A = []
    for p in pieces:
        d = {
            "name": p.name,
            "V": p.P.copy(),
            "step": p.step,
            "grown": True,
            "at": np.zeros((p.P.shape[0], p.P.shape[1], 2), dtype=np.float32),
        }
        A.append(d)
    split_pieces = layers.parts(A, rim=1)
    names = [b["name"] for b in split_pieces]
    assert "stepped" in names and "stepped#2" in names
    stepped_entries = [b for b in split_pieces if b["name"].startswith("stepped")]
    for b in stepped_entries:
        assert "grown" not in b
        assert "at" in b and len(b["digest"]) == 24

    # High rim erodes cut masks below 60 cells to cover `if m.sum() < 60: continue`
    _ = layers.parts(A, rim=20)
    # Restore normal WHO mapping with rim=1
    split_pieces = layers.parts(A, rim=1)
    idx_step0 = next(i for i, b in enumerate(split_pieces) if b["name"] == "stepped" or (b["name"].startswith("stepped") and layers.WHO[i] == (0, int(lab[0][0]))))
    idx_mate = next(i for i, b in enumerate(split_pieces) if b["name"] == "mate")

    # Seam coordinates in map pixels (step=10.0, patch centers around 15..240 px)
    seam_pts = np.array([[y_px, 45.0, y_px, 45.0] for y_px in np.linspace(20.0, 220.0, 12)], dtype=np.float64)
    c_step = split_pieces[idx_step0].get("corner", (0, 0))
    c_mate = split_pieces[idx_mate].get("corner", (0, 0))

    # Case 1: valid meeting seam; Case 2: seam far from patches (empty ik/il); Case 3: huge translation (empty u)
    far_seam = np.array([[9000.0, 9000.0, 9000.0, 9000.0]], dtype=np.float64)
    jobs = [
        (idx_step0, idx_mate, seam_pts, np.eye(2), np.zeros(2), c_step, c_mate),
        (idx_step0, idx_mate, far_seam, np.eye(2), np.zeros(2), c_step, c_mate),
        (idx_step0, idx_mate, seam_pts, np.eye(2), np.array([5000.0, 5000.0]), c_step, c_mate),
    ]
    bonds = layers.bond(jobs, procs=1)
    assert len(bonds) == 3
    by_pairs = sorted(bonds, key=lambda d: d["pairs"], reverse=True)
    assert by_pairs[0]["pairs"] > 0 and by_pairs[0]["score"] is not None
    assert by_pairs[0]["votes"] is not None and len(by_pairs[0]["votes"]) == 4
    assert by_pairs[1]["pairs"] == 0 and by_pairs[1]["score"] is None
    assert by_pairs[2]["pairs"] == 0 and by_pairs[2]["score"] is None

    # Also exercise >4000 pair subsampling branch in _bond by using dense 9x9 vs 9x9 patches with small UM
    idx_w0 = next(i for i, b in enumerate(split_pieces) if b["name"] == "w_0")
    idx_w1 = next(i for i, b in enumerate(split_pieces) if b["name"] == "w_1")
    monkeypatch.setattr(layers, "UM", 0.5)  # mm = 500 px/mm -> all 81x81 = 6561 patch pairs fall in [0, 6] mm
    dense_seam = np.array([[120.0, 120.0, 120.0, 120.0]], dtype=np.float64)
    # Offset translation by 600 px (= 1.2 mm >= 1.0 mm and <= 6.0 mm) so >4000 pairs qualify
    dense_bond = layers.bond([(idx_w0, idx_w1, dense_seam, np.eye(2), np.array([600.0, 0.0]), (0, 0), (0, 0))], procs=1)[0]
    assert dense_bond["pairs"] == 4000


# ---------------------------------------------------------------------------
# 4. sheet_recovery_v3/wrapping.py
# ---------------------------------------------------------------------------


def _install_fake_urllib3(monkeypatch, responses: dict[str, tuple[int, bytes]]):
    class FakeResponse:
        def __init__(self, status: int, data: bytes):
            self.status = status
            self.data = data

    class FakeRetry:
        def __init__(self, *args, **kwargs):
            pass

    class FakePoolManager:
        def __init__(self, *args, **kwargs):
            pass

        def request(self, method: str, url: str, timeout: float = 60.0):
            assert method == "GET"
            for suffix, (status, payload) in responses.items():
                if url.endswith(suffix):
                    return FakeResponse(status, payload)
            return FakeResponse(404, b"")

    fake_mod = types.ModuleType("urllib3")
    fake_mod.PoolManager = FakePoolManager
    fake_mod.Retry = FakeRetry
    monkeypatch.setitem(sys.modules, "urllib3", fake_mod)


def test_wrapping_whole_air_across_speaks_beside_judge_and_main(monkeypatch, tmp_path):
    # 1. whole(): compressed Zarr store with one present chunk, one 404 chunk, and an HTTP 500 error test
    codec = numcodecs.Zlib(level=1)
    chunk0 = np.arange(64, dtype=np.uint8).reshape(4, 4, 4)
    zarray_bytes = json.dumps(
        {
            "shape": [4, 4, 8],
            "chunks": [4, 4, 4],
            "dtype": "|u1",
            "compressor": codec.get_config(),
            "dimension_separator": ".",
        }
    ).encode()
    base_prefix = "SYNTH01/volumes/volA-masked.zarr/3/"
    _install_fake_urllib3(
        monkeypatch,
        {
            base_prefix + ".zarray": (200, zarray_bytes),
            base_prefix + "0.0.0": (200, bytes(codec.encode(chunk0.tobytes()))),
            base_prefix + "0.0.1": (404, b""),
            "ERR/volumes/volE-masked.zarr/3/.zarray": (500, b"boom"),
        },
    )

    A_dl = wrapping.whole("SYNTH01", threads=2, scan_map={"SYNTH01": ("volA", 0)})
    assert A_dl.shape == (4, 4, 8)
    np.testing.assert_array_equal(A_dl[:, :, :4], chunk0)
    np.testing.assert_array_equal(A_dl[:, :, 4:], 0)

    with pytest.raises(RuntimeError, match="500"):
        wrapping.whole("ERR", threads=1, scan_map={"ERR": ("volE", 0)})

    # 2. air(): bimodal synthetic histogram (air around 25, papyrus around 160, bright mineral at 250)
    hist = np.zeros(256, dtype=np.int64)
    hist[0] = 50000
    hist[20:35] = 2000
    hist[150:175] = 1800
    hist[245:255] = 400
    T = wrapping.air(hist, g=160)
    assert 35 <= T <= 150

    # 3. Synthetic 1/8-scale scan volume (48x48x48 => 384^3 scan voxels) for across(), speaks(), beside(), judge()
    A = np.full((48, 48, 48), 20, dtype=np.uint8)  # background air = 20
    # Concentric planar papyrus layers inside z in [16..32] (scan z in [128..256])
    for z_idx in (16, 19, 22, 25, 28, 31):
        A[z_idx : z_idx + 2, 6:42, 6:42] = 165
    # Outer wrapping shell at z = 6 (scan z = 50): air for z < 6 (nothing further out) and air gap z in 8..15
    A[6:7, 6:42, 6:42] = 155

    rng = np.random.default_rng(7)
    yy = rng.uniform(96.0, 280.0, size=30)
    xx = rng.uniform(96.0, 280.0, size=30)
    normals = np.tile(np.array([[-1.0, 0.0, 0.0]]), (30, 1))  # pointing outward toward -z

    # Surface 1: entirely on outer wrapping (scan z = 50)
    P_wrap = np.column_stack([np.full(30, 50.0), yy, xx])
    o_wrap = wrapping.across(A, P_wrap, normals)
    assert o_wrap.shape == (30, len(wrapping.D))
    sh_wrap, sh_free, sh_out = wrapping.beside(o_wrap, T)
    assert sh_wrap >= wrapping.WHOLE and sh_free > 0.5 and sh_out > 0.5

    # Surface 2: plain interior papyrus (scan z = 180, surrounded by layers on both sides)
    P_inner = np.column_stack([np.full(30, 180.0), yy, xx])
    o_inner = wrapping.across(A, P_inner, normals)
    assert wrapping.beside(o_inner, T)[0] < wrapping.SHARE

    # Surface 3: partially on the wrapping (10 points on wrapping, 20 points interior -> share = 0.333 in [0.2, 0.44))
    P_part = np.vstack([P_wrap[:10], P_inner[10:]])
    o_part = wrapping.across(A, P_part, normals)
    part_share = wrapping.beside(o_part, T)[0]
    assert wrapping.SHARE <= part_share < wrapping.WHOLE

    W_list, Q_list = wrapping.judge(
        "SYNTH01",
        7.91,
        ["surf_wrap", "surf_part", "surf_inner"],
        [12.5, 8.2, 19.4],
        [o_wrap, o_part, o_inner],
        hist,
        at=[P_wrap, P_part, P_inner],
        geo_dir=str(tmp_path),
    )
    assert [w["name"] for w in W_list] == ["surf_wrap"]
    assert [q["name"] for q in Q_list] == ["surf_part"]
    out_json = json.loads((tmp_path / "SYNTH01-wrapping.json").read_text(encoding="utf-8"))
    assert out_json["on_the_wrapping"] == ["surf_wrap"]
    assert "surf_part" in out_json["in_part"]
    assert len(out_json["in_part"]["surf_part"]["on"]) == 30

    # 4. Exercise main() end-to-end offline with mocked geo, pieces, and whole()
    fake_geo = types.ModuleType("geo")
    fake_geo.Piece = FakePiece
    fake_geo.many = lambda fn, items: [fn(x) for x in items]
    fake_geo.big_pages = lambda: None

    V_surf = _plane_grid(6, 6, z0=50.0, y0=100.0, x0=100.0, spacing=6.0)
    fake_pieces = types.ModuleType("pieces")
    fake_pieces.load = lambda sc, procs, shell=True: (
        [{"name": "s_shell", "V": V_surf, "step": 2.0, "drawn": True}],
        7.91,
        None,
    )
    monkeypatch.setitem(sys.modules, "geo", fake_geo)
    monkeypatch.setitem(sys.modules, "pieces", fake_pieces)
    monkeypatch.setattr(wrapping, "GEO", str(tmp_path))
    monkeypatch.setattr(wrapping, "whole", lambda sc: A)

    wrapping.main("SYNTH_MAIN", 1)
    assert (tmp_path / "SYNTH_MAIN-wrapping.json").exists()

    # 5. Exercise __main__ CLI entrypoint offline
    import inspect

    def load_for_cli(sc, procs, shell=True):
        caller_globals = inspect.currentframe().f_back.f_globals
        caller_globals["SCAN"][sc] = ("volA", 0)
        caller_globals["GEO"] = str(tmp_path)
        return ([], 7.91, None)

    fake_pieces.load = load_for_cli
    monkeypatch.setattr(sys, "argv", ["wrapping.py", "SYNTH01", "1"])
    runpy.run_path(str(Path(wrapping.__file__)), run_name="__main__")


# ---------------------------------------------------------------------------
# 5. scans.py (local Zarr v2, Zarr v3 .vcd3d.zarr, vesuvius_core, HTTP Range/retry/404)
# ---------------------------------------------------------------------------


def test_scans_vesuvius_core_reexport_branch(monkeypatch):
    fake_vc = types.ModuleType("vesuvius_core")
    fake_vc_scans = types.ModuleType("vesuvius_core.scans")
    fake_vc_scans.STORE = "https://fake.store/"
    fake_vc_scans.Scan = object
    fake_vc_scans._pool = lambda: None
    fake_vc_scans._pools = {}
    fake_vc_scans._unpacker = lambda: None
    fake_vc_scans.read = lambda path, span=None, tries=5: b"ok"
    monkeypatch.setitem(sys.modules, "vesuvius_core", fake_vc)
    monkeypatch.setitem(sys.modules, "vesuvius_core.scans", fake_vc_scans)

    spec = importlib.util.spec_from_file_location("_scans_vc_branch", scans.__file__)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod._USING_VESUVIUS_CORE is True
    assert mod.STORE == "https://fake.store/"


def test_scans_read_local_and_http_range_retry_404(monkeypatch, tmp_path):
    # Local missing file
    assert scans.read(str(tmp_path / "does_not_exist.bin")) is None

    # Local full read, positive byte span, and negative tail span (both absolute and relative existing file)
    f_path = tmp_path / "sample.bin"
    f_path.write_bytes(b"0123456789ABCDEF")
    assert scans.read(str(f_path)) == b"0123456789ABCDEF"
    assert scans.read(str(f_path), span=(2, 5)) == b"2345"
    assert scans.read(str(f_path), span=(-4, 0)) == b"CDEF"

    monkeypatch.chdir(tmp_path)
    assert scans.read("sample.bin", span=(0, 3)) == b"0123"

    # Mocked HTTP Range, transient failure + retry, 404 -> None, and persistent 500 -> IOError
    sleeps = []
    monkeypatch.setattr(scans.time, "sleep", lambda s: sleeps.append(s))

    seen_requests = []
    attempts = {"count": 0}

    class DummyHTTPResp:
        def __init__(self, payload: bytes):
            self._payload = payload

        def read(self):
            return self._payload

    def fake_urlopen(req, timeout=20):
        seen_requests.append((req.full_url, dict(req.header_items())))
        if req.full_url.endswith("missing.bin"):
            raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, io.BytesIO(b""))
        if req.full_url.endswith("fail.bin"):
            raise urllib.error.HTTPError(req.full_url, 500, "Server Error", {}, io.BytesIO(b""))
        if req.full_url.endswith("flaky.bin"):
            attempts["count"] += 1
            if attempts["count"] == 1:
                raise ConnectionResetError("transient reset")
            return DummyHTTPResp(b"RECOVERED")
        return DummyHTTPResp(b"REMOTE_OK")

    monkeypatch.setattr(scans.urllib.request, "urlopen", fake_urlopen)

    # Relative store key with positive Range
    assert scans.read("scrollA/chunk0", span=(10, 19), tries=2) == b"REMOTE_OK"
    assert seen_requests[-1][0] == scans.STORE + "scrollA/chunk0"
    assert seen_requests[-1][1].get("Range") == "bytes=10-19"

    # Full URL with negative tail Range + retry after transient error
    assert scans.read("https://example.test/flaky.bin", span=(-32, 0), tries=3) == b"RECOVERED"
    assert seen_requests[-1][1].get("Range") == "bytes=-32"
    assert len(sleeps) >= 1

    # 404 returns None without retrying
    assert scans.read("https://example.test/missing.bin", tries=3) is None

    # Persistent error exhausts retries and raises IOError
    with pytest.raises(IOError, match="could not read"):
        scans.read("https://example.test/fail.bin", tries=2)


def test_scans_unpacker_python_and_ctypes_branches(monkeypatch):
    # Branch 1: Python vc_delta3d package (mocked cleanly in sys.modules)
    monkeypatch.delenv("VC_DELTA3D_LIB", raising=False)
    fake_vcd = types.ModuleType("vc_delta3d")

    class FakeDelta3D:
        def decode(self, b):
            arr = np.frombuffer(b, dtype=np.uint8)
            return (arr ^ np.uint8(0x5A)).tobytes()

    fake_vcd.Delta3D = FakeDelta3D
    monkeypatch.setitem(sys.modules, "vc_delta3d", fake_vcd)

    unpack_py = scans._unpacker()
    expected = np.arange(8, dtype=np.uint8).reshape(2, 2, 2)
    packed = (expected.ravel() ^ np.uint8(0x5A)).tobytes()
    np.testing.assert_array_equal(unpack_py(packed, 2), expected)

    # Branch 2: VC_DELTA3D_LIB shared library via ctypes.CDLL (success and failure)
    monkeypatch.setenv("VC_DELTA3D_LIB", "/fake/libvc_delta3d.so")
    state = {"rc": 1}

    class FakeCDLL:
        def __init__(self, path):
            self.path = path

            def vc_decompress(src, src_len, dst_ptr, dst_len):
                if state["rc"] != 1:
                    return 0
                buf = (ctypes.c_uint8 * dst_len).from_address(dst_ptr)
                for idx in range(dst_len):
                    buf[idx] = src[idx % src_len]
                return 1

            self.vc_decompress = vc_decompress

    monkeypatch.setattr(ctypes, "CDLL", FakeCDLL)
    unpack_c = scans._unpacker()
    out_c = unpack_c(b"\x07", 2)
    assert out_c.shape == (2, 2, 2) and (out_c == 7).all()

    state["rc"] = 0
    with pytest.raises(ValueError, match="could not unpack"):
        unpack_c(b"\x07", 2)


def test_scans_local_zarr_v2_and_v3_vcd3d(monkeypatch, tmp_path):
    # Missing metadata raises FileNotFoundError
    with pytest.raises(FileNotFoundError):
        scans.Scan(str(tmp_path / "nonexistent.zarr"), level=0)

    # 1. Local Zarr v2 with zlib compressor, present chunks, missing chunk, corrupt chunk, out-of-bounds box & forget()
    z2_dir = tmp_path / "vol_v2.zarr" / "0"
    z2_dir.mkdir(parents=True)
    codec = numcodecs.Zlib(level=1)
    (z2_dir / ".zarray").write_text(
        json.dumps(
            {
                "shape": [8, 8, 8],
                "chunks": [4, 4, 4],
                "dtype": "|u1",
                "compressor": codec.get_config(),
                "dimension_separator": ".",
            }
        ),
        encoding="utf-8",
    )
    c000 = np.full((4, 4, 4), 42, dtype=np.uint8)
    c001 = np.arange(64, dtype=np.uint8).reshape(4, 4, 4)
    (z2_dir / "0.0.0").write_bytes(bytes(codec.encode(c000.tobytes())))
    (z2_dir / "0.0.1").write_bytes(bytes(codec.encode(c001.tobytes())))
    # Corrupt wrong-size chunk at 0.1.0 -> ignored cleanly as None
    (z2_dir / "0.1.0").write_bytes(bytes(codec.encode(b"short")))

    s2 = scans.Scan(str(tmp_path / "vol_v2.zarr"), level=0)
    box = s2.box((-2, 0, 2), (6, 8, 6))
    assert box.shape == (6, 8, 6)
    # z in [-2, 0) is out-of-bounds 0; z in [0, 4), y in [0, 4), x in [2, 4) comes from c000 (=42)
    assert (box[:2] == 0).all()
    assert (box[2:6, 0:4, 0:2] == 42).all()
    np.testing.assert_array_equal(box[2:6, 0:4, 2:6], c001[:, :, :4])
    assert (box[2:6, 4:8, :] == 0).all()
    # Scalar size + cache hit + forget()
    np.testing.assert_array_equal(s2.box((0, 0, 0), 4), c000)
    assert (0, 0, 0) in s2.cache
    assert s2.chunk((0, 0, 0)) is s2.cache[(0, 0, 0)]
    s2.forget()
    assert len(s2.cache) == 0

    # 2. Local Zarr v3 (.vcd3d.zarr) with shard index, empty sentinel (2**64 - 1), and missing shard
    monkeypatch.delenv("VC_DELTA3D_LIB", raising=False)
    fake_vcd = types.ModuleType("vc_delta3d")

    class IdentityDelta3D:
        def decode(self, b):
            return b

    fake_vcd.Delta3D = IdentityDelta3D
    monkeypatch.setitem(sys.modules, "vc_delta3d", fake_vcd)

    z3_dir = tmp_path / "vol_v3.vcd3d.zarr" / "0"
    (z3_dir / "c" / "0" / "0").mkdir(parents=True)
    (z3_dir / "zarr.json").write_text(
        json.dumps(
            {
                "shape": [16, 8, 8],
                "chunk_grid": {"configuration": {"chunk_shape": [8, 8, 8]}},
                "codecs": [{"configuration": {"chunk_shape": [4, 4, 4]}}],
            }
        ),
        encoding="utf-8",
    )
    # Shard (0, 0, 0) holds 2x2x2 = 8 chunks of 4x4x4; populate (0,0,0) and (0,0,1), sentinel elsewhere
    p0 = np.full((4, 4, 4), 99, dtype=np.uint8).tobytes()
    p1 = np.full((4, 4, 4), 17, dtype=np.uint8).tobytes()
    empty_sentinel = np.uint64(2**64 - 1)
    idx_table = np.full((2, 2, 2, 2), empty_sentinel, dtype="<u8")
    idx_table[0, 0, 0] = [0, len(p0)]
    idx_table[0, 0, 1] = [len(p0), len(p1)]
    shard_bytes = p0 + p1 + idx_table.tobytes() + b"\x00\x00\x00\x00"
    (z3_dir / "c" / "0" / "0" / "0").write_bytes(shard_bytes)
    # Shard (1, 0, 0) intentionally absent on disk -> _shard returns None

    s3 = scans.Scan(str(tmp_path / "vol_v3.vcd3d.zarr"), level=0)
    box3 = s3.box((0, 0, 0), (12, 8, 8))
    assert box3.shape == (12, 8, 8)
    assert (box3[0:4, 0:4, 0:4] == 99).all()
    assert (box3[0:4, 0:4, 4:8] == 17).all()
    assert (box3[0:4, 4:8, :] == 0).all()
    assert (box3[8:12, :, :] == 0).all()


# ---------------------------------------------------------------------------
# 6. results/charts.py (strictly rendering into tmp_path without touching repo PNGs)
# ---------------------------------------------------------------------------


def test_results_charts_renders_to_tmp_path_without_dirtying_repo(monkeypatch, tmp_path):
    repo_results = ROOT / "results"
    png_names = ("four-scrolls.png", "wider-scrolls.png")
    before_hashes = {
        name: hashlib.sha256((repo_results / name).read_bytes()).hexdigest()
        for name in png_names
        if (repo_results / name).exists()
    }

    for csv_name in ("four-scrolls.csv", "multi_scroll.csv"):
        shutil.copy2(repo_results / csv_name, tmp_path / csv_name)

    monkeypatch.setattr(charts, "ROOT", tmp_path)
    charts.four_scrolls()
    charts.wider_scrolls()

    # Also exercise Chart.bar(length <= 0) and Chart.vline() directly into tmp_path
    fig = charts.Chart(140, "Synthetic Header", "Subtitle")
    fig.bar(10, 90, 0, charts.BLUE)
    fig.bar(10, 90, -5, charts.RED)
    fig.vline(50, 80, 120, charts.GRID, width=2)
    fig.save("unit-extra.png")

    for out_name in (*png_names, "unit-extra.png"):
        p = tmp_path / out_name
        assert p.exists() and p.stat().st_size > 0
        with Image.open(p) as im:
            assert im.size[0] == charts.W * charts.S

    # Also cover __main__ entrypoint while redirecting Image.save away from repo_results
    orig_save = Image.Image.save
    main_dir = tmp_path / "main_out"
    main_dir.mkdir()

    def safe_save(self, fp, *args, **kwargs):
        target = Path(fp)
        if target.resolve().parent == repo_results.resolve():
            target = main_dir / target.name
        return orig_save(self, target, *args, **kwargs)

    monkeypatch.setattr(Image.Image, "save", safe_save)
    runpy.run_path(str(repo_results / "charts.py"), run_name="__main__")
    for name in png_names:
        assert (main_dir / name).exists()

    # Verify repo PNGs were never modified
    after_hashes = {
        name: hashlib.sha256((repo_results / name).read_bytes()).hexdigest()
        for name in png_names
        if (repo_results / name).exists()
    }
    assert after_hashes == before_hashes
