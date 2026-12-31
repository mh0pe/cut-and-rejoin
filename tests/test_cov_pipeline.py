"""Comprehensive synthetic coverage tests for cut-and-rejoin core pipeline modules."""
from __future__ import annotations

import ctypes as ct
import importlib.util
import json
from pathlib import Path
import runpy
import sys
import types

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import count_jumps
import cut as cut_mod
import join as join_mod
import native_neighbors
from scans import Scan
import to_tifxyz
import traces


class _InlinePool:
    """Deterministic single-process pool replacement so coverage traces worker bodies."""

    def __init__(self, *_args, **_kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False

    def imap(self, fn, iterable):
        return [fn(x) for x in iterable]


class _InlineCtx:
    def __init__(self, real_ctx):
        self._real_ctx = real_ctx

    def Pool(self, *args, **kwargs):
        return _InlinePool(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._real_ctx, name)


def _write_rolls_json(tmp_path: Path, *, cy: float = 128.0, cx: float = 128.0) -> Path:
    cfg = {
        "SYNTH": {
            "scan": str(tmp_path / "synth.zarr/0"),
            "voxel_um": 8.0,
            "curl": 1,
            "axis": [[0.0, cy, cx], [512.0, cy, cx]],
        }
    }
    p = tmp_path / "rolls.json"
    p.write_text(json.dumps(cfg), encoding="utf-8")
    return p


def _make_cyl_patch(
    roll: traces.Roll,
    z_vals: np.ndarray,
    theta_vals: np.ndarray,
    radius: float,
    turn: int,
    part_id: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    zz, tt = np.meshgrid(z_vals, theta_vals, indexing="ij")
    z = zz.ravel().astype(np.float32)
    th = tt.ravel().astype(np.float32)
    cy, cx = roll.middle(z)
    y = (cy + radius * np.sin(th)).astype(np.float32)
    x = (cx + radius * np.cos(th)).astype(np.float32)
    P = np.stack([z, y, x], axis=1)
    phi = (roll.theta(P) + roll.curl * traces.TWO * turn).astype(np.float32)
    part = np.full(len(P), part_id, dtype=np.int32)
    return P, phi, part


def _load_fresh_module(mod_name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(mod_name, file_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_native_neighbors_validation_and_fallbacks(monkeypatch):
    P = np.array([[8.0, 8.0, 8.0], [16.0, 16.0, 16.0]], dtype=np.float32)
    Q64 = np.array([[8.5, 8.5, 8.5]], dtype=np.float64)
    k = native_neighbors.cells(P)
    order = np.argsort(k, kind="stable")
    K, I = k[order], order.astype(np.int64)
    # Mixed float64 query + float32 points exercises single=False path
    res = native_neighbors.nearest(Q64, P, K, I, reach=5.5)
    assert res.tolist() == [0]

    with pytest.raises(ValueError, match="Expected an \\(N, 3\\) array"):
        native_neighbors.cells(np.zeros(6, dtype=np.float32))
    with pytest.raises(ValueError, match="Coordinates must be finite"):
        native_neighbors.cells(np.array([[np.inf, 0.0, 0.0]], dtype=np.float64))
    with pytest.raises(ValueError, match="Sorted keys and indices"):
        native_neighbors.nearest(P, P, K, I[:1], reach=5.5)
    with pytest.raises(ValueError, match="Point index outside P"):
        native_neighbors.nearest(P, P, K, np.array([0, 99], dtype=np.int64), reach=5.5)

    # Fallback 1: CDLL fails, vesuvius_core native.kernels available
    def _fail_cdll(_path):
        raise OSError("simulated missing .so")

    fake_kernels = types.ModuleType("native.kernels")
    fake_kernels.cells = lambda pts: np.arange(len(pts), dtype=np.int64)
    fake_kernels.nearest = lambda q, p, kk, ii, reach=5.5: np.zeros(len(q), dtype=np.int64)
    fake_native_pkg = types.ModuleType("native")
    fake_native_pkg.kernels = fake_kernels

    with monkeypatch.context() as m:
        m.setattr(ct, "CDLL", _fail_cdll)
        m.setitem(sys.modules, "native", fake_native_pkg)
        m.setitem(sys.modules, "native.kernels", fake_kernels)
        fb_mod = _load_fresh_module("_nn_fb_vc", ROOT / "native_neighbors.py")
        assert fb_mod._BACKEND == "vesuvius_core"
        assert fb_mod.cells(P).tolist() == [0, 1]
        assert fb_mod.nearest(P, P, K, I, reach=5.5).tolist() == [0, 0]

    # Fallback 2: CDLL fails and native.kernels unavailable -> ImportError
    with monkeypatch.context() as m:
        m.setattr(ct, "CDLL", _fail_cdll)
        m.setitem(sys.modules, "native", None)
        m.setitem(sys.modules, "native.kernels", None)
        with pytest.raises(ImportError, match="Native neighbor library unavailable"):
            _load_fresh_module("_nn_fb_err", ROOT / "native_neighbors.py")

    # Fallback 3: CDLL returns incomplete library missing symbols -> ImportError
    with monkeypatch.context() as m:
        m.setattr(ct, "CDLL", lambda _path: types.SimpleNamespace())
        with pytest.raises(ImportError, match="Rebuild libnative_neighbors.so"):
            _load_fresh_module("_nn_fb_attr", ROOT / "native_neighbors.py")


def test_traces_roll_surfels_and_numba_lookup(tmp_path):
    rolls_path = _write_rolls_json(tmp_path)
    roll = traces.Roll(str(rolls_path), "SYNTH")

    single_path = tmp_path / "single_roll.json"
    single_path.write_text(
        json.dumps({"voxel_um": 8.0, "curl": 1, "axis": [[0.0, 128.0, 128.0], [256.0, 128.0, 128.0]]}),
        encoding="utf-8",
    )
    single_roll = traces.Roll(str(single_path))
    assert single_roll.cm2_a_point() == pytest.approx(roll.cm2_a_point())

    assert traces.slices("dir/unit_z0100_0260/") == (100, 260)
    assert traces.slices("unit_z0180_0340.npz") == (180, 340)

    # Save & load .npz (including mirrored=True)
    P0, phi0, part0 = _make_cyl_patch(
        roll,
        np.array([100.0, 108.0], dtype=np.float32),
        np.array([0.1, 0.2], dtype=np.float32),
        radius=60.0,
        turn=2,
        part_id=0,
    )
    npz_file = tmp_path / "unit_z0100_0120.npz"
    traces.save(str(npz_file), P0, phi0, part0, roll, lowest=60)
    P_loaded, phi_loaded, part_loaded = traces.load(str(npz_file), roll, mirrored=False)
    np.testing.assert_allclose(P_loaded, P0, atol=0.2)
    assert part_loaded.tolist() == [0, 0, 0, 0]
    _, phi_mir, _ = traces.load(str(npz_file), roll, mirrored=True)
    assert not np.allclose(phi_mir, phi_loaded)

    # Raw HerculeX folder containing surfels.bin (with an excluded part == -1 row)
    raw_dir = tmp_path / "unit_z0100_0140"
    raw_dir.mkdir()
    n = len(P0) + 1
    s = np.zeros(n, dtype=traces.SURFEL)
    s["z"][:-1], s["y"][:-1], s["x"][:-1] = P0[:, 0], P0[:, 1], P0[:, 2]
    s["theta"][:-1] = roll.theta(P0).astype("<f4")
    s["winding"][:-1] = 2
    raw_parts = np.array([0, 0, 1, 1, -1], dtype="<i4")
    header = np.array([n, 0], dtype="<i8")
    with (raw_dir / "surfels.bin").open("wb") as fh:
        fh.write(header.tobytes())
        fh.write(s.tobytes())
        fh.write(raw_parts.tobytes())
    P_raw, phi_raw, part_raw = traces.load(str(raw_dir), roll)
    assert len(P_raw) == 4
    assert part_raw.tolist() == [0, 0, 1, 1]
    np.testing.assert_allclose(phi_raw, phi0, atol=1e-4)

    # Direct traces.cells and traces.nearest (including boundary cell < 8 and unmatched query)
    pts = np.array([[2.0, 2.0, 2.0], [40.0, 40.0, 40.0]], dtype=np.float32)
    ks = traces.cells(pts)
    ord_k = np.argsort(ks, kind="stable")
    queries = np.array([[2.5, 2.5, 2.5], [150.0, 150.0, 150.0]], dtype=np.float32)
    found = traces.nearest(queries, pts, ks[ord_k], ord_k.astype(np.int64), reach=5.5)
    assert found.tolist() == [0, -1]


def _build_two_trace_slab(
    tmp_path: Path,
    roll: traces.Roll,
    name: str,
    z0: float,
    z1: float,
) -> tuple[Path, Path]:
    """Create compact synthetic first & second slab traces with a layer disagreement,
    a small island (<130 pts), an isolated point, a boundary quad near <16, and an outer turn.
    """
    z_vals = np.arange(z0, z1, 8.0, dtype=np.float32)  # 20 rows
    dth = 8.0 / 96.0
    th_vals = np.arange(26, dtype=np.float32) * dth  # 26 cols -> 520 pts

    # Primary sheet on turn 1 (radius 96)
    P1_main, phi1_main, part1_main = _make_cyl_patch(roll, z_vals, th_vals, radius=96.0, turn=1, part_id=0)
    # Outer sheet on turn 2 (radius 116) so join.py sees turns rising outward cleanly
    P1_outer, phi1_outer, part1_outer = _make_cyl_patch(
        roll, z_vals[:12], th_vals[:14], radius=116.0, turn=2, part_id=1
    )
    # Small island (3x4 = 12 pts < 130) + 5-point corner patch near y,x < 16 (has valid normal & hits b1+b < 0) + isolated point
    P1_small, phi1_small, part1_small = _make_cyl_patch(
        roll, z_vals[:3], np.array([2.5, 2.58, 2.66, 2.74], dtype=np.float32), radius=96.0, turn=1, part_id=2
    )
    P_corner = np.array(
        [
            [z0 + 4.0, 6.0, 6.0],
            [z0 + 4.0, 12.0, 6.0],
            [z0 + 10.0, 6.0, 6.0],
            [z0 + 10.0, 12.0, 6.0],
            [z0 + 2.0, 80.0, 80.0],  # isolated point (m < 3)
        ],
        dtype=np.float32,
    )
    phi_corner = (roll.theta(P_corner) + traces.TWO).astype(np.float32)
    part_corner = np.array([3, 3, 3, 3, 4], dtype=np.int32)

    P1 = np.concatenate([P1_main, P1_outer, P1_small, P_corner], axis=0)
    phi1 = np.concatenate([phi1_main, phi1_outer, phi1_small, phi_corner], axis=0)
    part1 = np.concatenate([part1_main, part1_outer, part1_small, part_corner], axis=0)

    # In trace 2, place part2=0 on cols 0..8 plus a slightly shifted col at 8.8 (1.6 vox from col 9, 9.6 vox > 9.0 from col 10),
    # and part2=1 starting at col 10.2 (1.6 vox from col 10, 9.6 vox > 9.0 from col 9) through col 25.
    # Thus col 9 has sole witness part2=0 and col 10 has sole witness part2=1 -> genuine s==1 disagreement!
    th_left = np.r_[th_vals[:9], np.float32(8.8 * dth)]
    th_right = np.r_[np.float32(10.2 * dth), th_vals[11:]]
    P2_left, phi2_left, part2_left = _make_cyl_patch(roll, z_vals, th_left, radius=96.0, turn=1, part_id=0)
    P2_right, phi2_right, part2_right = _make_cyl_patch(roll, z_vals, th_right, radius=96.0, turn=1, part_id=1)

    # Add duplicate witness point (same part2=0) and conflicting extra witness (part2=9) on point 0
    P2_dup_same = P2_left[:1].copy()
    phi2_dup_same = phi2_left[:1].copy()
    part2_dup_same = np.array([0], dtype=np.int32)

    P2_dup_two = P2_left[:1].copy() + np.array([[0.0, 0.5, 0.0]], dtype=np.float32)
    phi2_dup_two = phi2_left[:1].copy()
    part2_dup_two = np.array([9], dtype=np.int32)

    P2 = np.concatenate([P2_left, P2_right, P1_outer, P1_small, P2_dup_same, P2_dup_two], axis=0)
    phi2 = np.concatenate([phi2_left, phi2_right, phi1_outer.copy(), phi1_small.copy(), phi2_dup_same, phi2_dup_two], axis=0)
    part2 = np.concatenate(
        [
            part2_left,
            part2_right,
            np.full(len(P1_outer), 2, dtype=np.int32),
            np.full(len(P1_small), 3, dtype=np.int32),
            part2_dup_same,
            part2_dup_two,
        ],
        axis=0,
    )

    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"
    first_dir.mkdir(exist_ok=True)
    second_dir.mkdir(exist_ok=True)
    f_path = first_dir / f"{name}.npz"
    s_path = second_dir / f"{name}.npz"
    traces.save(str(f_path), P1, phi1, part1, roll, lowest=int(z0) - 40)
    traces.save(str(s_path), P2, phi2, part2, roll, lowest=int(z0) - 40)
    return f_path, s_path


def test_cut_join_and_to_tifxyz_pipeline_and_cli(tmp_path, monkeypatch):
    rolls_path = _write_rolls_json(tmp_path)
    roll = traces.Roll(str(rolls_path), "SYNTH")

    f1, s1 = _build_two_trace_slab(tmp_path, roll, "unit_z0100_0292", 100.0, 292.0)
    f2, s2 = _build_two_trace_slab(tmp_path, roll, "unit_z0196_0388", 196.0, 388.0)
    cut_out = tmp_path / "cut_out"

    # Run slab 1 via CLI (__main__) and slab 2 via cut_mod.cut
    monkeypatch.setattr(
        sys,
        "argv",
        ["cut.py", str(f1), str(s1), str(cut_out), "--roll", str(rolls_path), "--scroll", "SYNTH"],
    )
    runpy.run_path(str(ROOT / "cut.py"), run_name="__main__")
    cut_mod.cut(str(f2), str(s2), str(cut_out), roll, mirrored=False)

    slab1_npz = cut_out / "unit_z0100_0292.npz"
    slab2_npz = cut_out / "unit_z0196_0388.npz"
    assert slab1_npz.is_file() and slab2_npz.is_file()
    with np.load(slab1_npz) as z1:
        assert len(z1["votes"]) >= 1

    # Also test carry early break when all nodes are already labeled
    L_full = np.zeros(4, dtype=np.int64)
    T_full = np.zeros(4, dtype=np.int64)
    o_full = np.array([[1, -1], [0, -1], [3, -1], [2, -1]], dtype=np.int32)
    Lc, _ = cut_mod.carry(L_full, T_full, o_full, 3)
    assert Lc.tolist() == [0, 0, 0, 0]
    # Exercise meet(b < a) branch where higher-labeled part appears at lower index
    L_swap = np.array([2, 1], dtype=np.int64)
    T_swap = np.array([3, 1], dtype=np.int64)
    o_swap = np.array([[1, -1], [0, -1]], dtype=np.int32)
    m_swap = cut_mod.meet(L_swap, T_swap, o_swap)
    assert m_swap.tolist() == [[1, 2, -2]]

    # Exercise cut.py and join.py fallback imports when native_neighbors is absent
    with monkeypatch.context() as m:
        m.setitem(sys.modules, "native_neighbors", None)
        cut_fb = _load_fresh_module("_cut_fb", ROOT / "cut.py")
        join_fb = _load_fresh_module("_join_fb", ROOT / "join.py")
        assert cut_fb.cells is traces.cells
        assert join_fb.cells is traces.cells

    # Run join.join in-process (via _InlineCtx) so coverage traces table() completely
    sheets_npz = tmp_path / "sheets.npz"
    real_get_context = join_mod.mp.get_context
    with monkeypatch.context() as m:
        m.setattr(join_mod.mp, "get_context", lambda mode=None: _InlineCtx(real_get_context(mode)))
        join_mod.join([str(slab1_npz), str(slab2_npz)], str(sheets_npz), roll, least_cm2=0.0, jobs=2)
    assert sheets_npz.is_file()

    # Also run join.py CLI (__main__) with --unjoined
    unjoined_npz = tmp_path / "unjoined.npz"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "join.py",
            str(unjoined_npz),
            str(slab1_npz),
            str(slab2_npz),
            "--roll",
            str(rolls_path),
            "--scroll",
            "SYNTH",
            "--unjoined",
            "--jobs",
            "1",
        ],
    )
    runpy.run_path(str(ROOT / "join.py"), run_name="__main__")
    assert unjoined_npz.is_file()

    # Run to_tifxyz.py CLI (__main__) with --least-cm2 0.005 so joined sheets are meshed, while tiny fragments break
    meshes_dir = tmp_path / "meshes"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "to_tifxyz.py",
            str(sheets_npz),
            str(meshes_dir),
            "--roll",
            str(rolls_path),
            "--scroll",
            "SYNTH",
            "--least-cm2",
            "0.005",
        ],
    )
    runpy.run_path(str(ROOT / "to_tifxyz.py"), run_name="__main__")
    assert (meshes_dir / "SHEETS.csv").is_file()

    # Also run with higher least_cm2 to hit the `if c[g] * roll.cm2_a_point() < least_cm2: break` branch
    meshes_high = tmp_path / "meshes_high"
    to_tifxyz.main(str(unjoined_npz), str(meshes_high), roll, "SYNTH", least_cm2=0.2)
    assert (meshes_high / "SHEETS.csv").is_file()

    # Exercise to_tifxyz.write delegation to vesuvius_core.surfaces.save_tifxyz when installed
    saved_calls = []
    fake_surfaces = types.ModuleType("vesuvius_core.surfaces")
    fake_surfaces.save_tifxyz = lambda folder, V, meta: saved_calls.append((folder, V.shape, meta["uuid"]))
    fake_vc = types.ModuleType("vesuvius_core")
    fake_vc.surfaces = fake_surfaces
    with monkeypatch.context() as m:
        m.setitem(sys.modules, "vesuvius_core", fake_vc)
        m.setitem(sys.modules, "vesuvius_core.surfaces", fake_surfaces)
        V_dummy = np.ones((4, 4, 3), dtype=np.float32)
        to_tifxyz.write(V_dummy, str(tmp_path / "vc_mesh"), "u1", 8.0, "scan0")
        assert saved_calls == [(str(tmp_path / "vc_mesh"), (4, 4, 3), "u1")]


def test_join_unite_branches_rings_refusals_and_large_fits_many():
    # Construct compact synthetic cell columns to cover all branches in join.fits / fits_many / unite:
    # - small sheet fits (good, bad gap > 6, wrong radial order)
    # - ring closure rightly (a == b, d == 0) and wrongly (a == b, d != 0)
    # - size[b] > size[a] swap
    # - refused cache hit on repeated link
    # - large sheet (size[b] >= 1500) fits_many + early hopeless-link exit
    n_parts = 5
    # Part 0: 10 cells in cols 0..9, turn 1, radius [50, 52]
    # Part 1: 12 cells in cols 0..11, turn 1, radius [50, 52] (compatible with Part 0, larger -> triggers swap)
    # Part 2: 10 cells in cols 0..9, turn 1, radius [80, 82] (same turn, gap > 6 -> bad -> refused!)
    # Part 3: 10 cells in cols 0..9, turn 2, radius [30, 32] (higher turn, smaller radius for outward=1 -> order error -> refused!)
    # Part 4: 1550 cells: first 300 in cols 0..9 at radius [90, 92] (bad gap vs Part 0 -> early hopeless-link break in fits_many!)
    cols_list = [
        np.arange(10, dtype=np.int64),
        np.arange(12, dtype=np.int64),
        np.arange(10, dtype=np.int64),
        np.arange(10, dtype=np.int64),
        np.arange(1550, dtype=np.int64) % 10,
    ]
    turns_list = [
        np.ones(10, dtype=np.int64),
        np.ones(12, dtype=np.int64),
        np.ones(10, dtype=np.int64),
        np.full(10, 2, dtype=np.int64),
        np.ones(1550, dtype=np.int64),
    ]
    near_list = [
        np.full(10, 50.0, dtype=np.float32),
        np.full(12, 50.0, dtype=np.float32),
        np.full(10, 80.0, dtype=np.float32),
        np.full(10, 30.0, dtype=np.float32),
        np.full(1550, 90.0, dtype=np.float32),
    ]
    far_list = [x + 2.0 for x in near_list]
    parts_list = [np.full(len(c), idx, dtype=np.int64) for idx, c in enumerate(cols_list)]

    part = np.concatenate(parts_list)
    col = np.concatenate(cols_list)
    turn = np.concatenate(turns_list)
    near = np.concatenate(near_list)
    far = np.concatenate(far_list)

    ps = np.searchsorted(part, np.arange(n_parts))
    pe = np.searchsorted(part, np.arange(n_parts), "right")
    o = np.argsort(col, kind="stable")
    cs = np.searchsorted(col[o], np.arange(int(col.max()) + 2))

    # Links:
    # 0 -> 1 (d=0): swaps because size[1] > size[0], joins!
    # 0 -> 1 (d=0): now a == b and d == 0 -> ring closed rightly (st[0])
    # 0 -> 1 (d=1): now a == b and d != 0 -> ring closed wrongly (st[1])
    # 1 -> 2 (d=0): refused due to bad gap > 6 (st[2])
    # 1 -> 2 (d=0): hits refused cache immediately (st[2])
    # 1 -> 3 (d=0): refused due to wrong radial turn order (st[2])
    # 4 -> 1 (d=0): Part 4 has 1550 > size[1]=22 so a=4, b=1; add another big part 5 to force size[b] >= 1500!
    # Add parts 5 (1700 cells at r=50), 6 (800 bad cells at r=90), 7 (800 bad cells at r=90).
    # First join 6 + 7 (size 1600 >= 1500, chained after[6]=7), then try joining 5 (1700) with (6+7) (1600):
    # J has chunks for t=6 followed by chunks for t=7 -> after t=6's bad chunks, loop hits `go = False; break`!
    extra_parts = [
        (5, 1700, 50.0),
        (6, 800, 90.0),
        (7, 800, 90.0),
    ]
    for pid, cnt, r0 in extra_parts:
        part = np.concatenate([part, np.full(cnt, pid, dtype=np.int64)])
        col = np.concatenate([col, np.arange(cnt, dtype=np.int64) % 10])
        turn = np.concatenate([turn, np.ones(cnt, dtype=np.int64)])
        near = np.concatenate([near, np.full(cnt, r0, dtype=np.float32)])
        far = np.concatenate([far, np.full(cnt, r0 + 2.0, dtype=np.float32)])
    n_parts = 8
    ps = np.searchsorted(part, np.arange(n_parts))
    pe = np.searchsorted(part, np.arange(n_parts), "right")
    o = np.argsort(col, kind="stable")
    cs = np.searchsorted(col[o], np.arange(int(col.max()) + 2))

    A = np.array([0, 0, 0, 1, 1, 1, 6, 5, 5], dtype=np.int64)
    B = np.array([1, 1, 1, 2, 2, 3, 7, 6, 1], dtype=np.int64)
    D = np.array([0, 0, 1, 0, 0, 0, 0, 0, 0], dtype=np.int64)

    R, O, st = join_mod.unite(
        A, B, D, n_parts, ps, pe, col, turn, near, far, cs, part[o], turn[o], near[o], far[o], 1
    )
    assert st[0] == 1  # right ring
    assert st[1] == 1  # wrong ring
    assert st[2] >= 4  # refusals (bad gap, cache hit, order, fits_many chained hopeless link)
    assert st[3] == 3  # joins (0+1, 6+7, and 5+(0+1))
    assert R[0] == R[1] == R[5]


def _write_synthetic_zarr_v2(zarr_level_dir: Path, cy: float = 128.0, cx: float = 128.0):
    """Create a 256^3 local Zarr v2 uint8 volume with concentric bright cylindrical papyrus layers."""
    zarr_level_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "chunks": [64, 64, 64],
        "compressor": None,
        "dtype": "|u1",
        "fill_value": 0,
        "filters": None,
        "order": "C",
        "shape": [256, 256, 256],
        "zarr_format": 2,
    }
    (zarr_level_dir / ".zarray").write_text(json.dumps(meta), encoding="utf-8")

    yy, xx = np.meshgrid(np.arange(256, dtype=np.float32), np.arange(256, dtype=np.float32), indexing="ij")
    rr = np.hypot(yy - cy, xx - cx)
    slice_2d = np.full((256, 256), 25, dtype=np.uint8)
    for rad in (72.0, 84.0, 96.0):
        slice_2d[np.abs(rr - rad) <= 2.0] = 210

    for cz in range(4):
        for cy_i in range(4):
            for cx_i in range(4):
                sub_2d = slice_2d[cy_i * 64 : (cy_i + 1) * 64, cx_i * 64 : (cx_i + 1) * 64]
                chunk = np.broadcast_to(sub_2d[None, :, :], (64, 64, 64)).copy()
                (zarr_level_dir / f"{cz}.{cy_i}.{cx_i}").write_bytes(chunk.tobytes())


def test_count_jumps_synthetic_scan_and_cli(tmp_path, monkeypatch):
    rolls_path = _write_rolls_json(tmp_path)
    roll = traces.Roll(str(rolls_path), "SYNTH")
    zarr_level0 = tmp_path / "synth.zarr" / "0"
    _write_synthetic_zarr_v2(zarr_level0)
    scan = Scan(str(tmp_path / "synth.zarr"), 0)

    # Boundary out-of-range check in count_jumps.in_line (lo < 0 -> nan)
    assert np.isnan(
        count_jumps.in_line(
            scan,
            np.array([2.0, 2.0, 2.0]),
            np.array([6.0, 2.0, 2.0]),
            np.array([0.0, 1.0, 0.0]),
        )
    )

    # Build known.npz with 1 tiny skipped piece (4x4 < 50) + 1 valid cylindrical piece (12x12 at r=72)
    tiny_zyx = np.zeros((4, 4, 3), dtype=np.float32)
    z_grid = np.arange(80.0, 80.0 + 12 * 8.0, 8.0, dtype=np.float32)  # 80..168
    th_grid = np.arange(12, dtype=np.float32) * (8.0 / 72.0)
    zz, tt = np.meshgrid(z_grid, th_grid, indexing="ij")
    cy, cx = roll.middle(zz)
    known_piece = np.stack([zz, cy + 72.0 * np.sin(tt), cx + 72.0 * np.cos(tt)], axis=-1).astype(np.float32)

    known_npz = tmp_path / "known.npz"
    np.savez(
        known_npz,
        name=np.array(["tiny", "main"]),
        grid=np.array([[4, 4], [12, 12]], dtype=np.int32),
        zyx=np.concatenate([tiny_zyx.reshape(-1, 3), known_piece.reshape(-1, 3)], axis=0),
    )

    # Zero-overlap SystemExit check + sparse (< 20 matches) continue branch
    S_valid = count_jumps.known_pieces(str(known_npz), roll, 72, 184)
    sparse_match = [(np.zeros(5, int), np.zeros(5, int), np.zeros(5, int), np.zeros(5, dtype=np.float32))]
    with pytest.raises(SystemExit, match="No overlapping sheet points"):
        count_jumps.steps(S_valid, sparse_match)

    def _save_sheet_set(path: Path, include_disputed: bool):
        pts_list, phi_list, sh_list = [], [], []
        p0, f0, _ = _make_cyl_patch(roll, z_grid, th_grid, radius=72.0, turn=1, part_id=0)
        pts_list.append(p0); phi_list.append(f0); sh_list.append(np.zeros(len(p0), dtype=np.int32))
        p1, f1, _ = _make_cyl_patch(roll, z_grid, th_grid, radius=84.0, turn=2, part_id=1)
        pts_list.append(p1); phi_list.append(f1); sh_list.append(np.ones(len(p1), dtype=np.int32))

        if include_disputed:
            p2a, f2a, _ = _make_cyl_patch(roll, z_grid[:6], th_grid, radius=72.0, turn=1, part_id=2)
            p2b, f2b, _ = _make_cyl_patch(roll, z_grid[6:], th_grid, radius=84.0, turn=1, part_id=2)
            p2 = np.concatenate([p2a, p2b], axis=0)
            f2 = np.concatenate([f2a, f2b], axis=0)
            pts_list.append(p2); phi_list.append(f2); sh_list.append(np.full(len(p2), 2, dtype=np.int32))

            p3a, f3a, _ = _make_cyl_patch(roll, z_grid[:6], th_grid[:6], radius=72.0, turn=1, part_id=3)
            p3b, f3b, _ = _make_cyl_patch(roll, z_grid[:6], th_grid[6:], radius=80.0, turn=1, part_id=3)
            p3 = np.concatenate([p3a, p3b], axis=0)
            f3 = np.concatenate([f3a, f3b], axis=0)
            pts_list.append(p3); phi_list.append(f3); sh_list.append(np.full(len(p3), 3, dtype=np.int32))

            p4a, f4a, _ = _make_cyl_patch(roll, z_grid[6:], th_grid[:6], radius=72.0, turn=1, part_id=4)
            p4b, f4b, _ = _make_cyl_patch(roll, z_grid[6:], th_grid[6:], radius=96.0, turn=1, part_id=4)
            p4 = np.concatenate([p4a, p4b], axis=0)
            f4 = np.concatenate([f4a, f4b], axis=0)
            pts_list.append(p4); phi_list.append(f4); sh_list.append(np.full(len(p4), 4, dtype=np.int32))

            p5a, f5a, _ = _make_cyl_patch(roll, z_grid[:6], th_grid[:6], radius=72.0, turn=2, part_id=5)
            p5b, f5b, _ = _make_cyl_patch(roll, z_grid[6:], th_grid[:6], radius=84.0, turn=2, part_id=5)
            p5 = np.concatenate([p5a, p5b], axis=0)
            f5 = np.concatenate([f5a, f5b], axis=0)
            pts_list.append(p5); phi_list.append(f5); sh_list.append(np.full(len(p5), 5, dtype=np.int32))

        P_all = np.rint(np.concatenate(pts_list, axis=0) * 8.0).astype(np.int32)
        phi_all = np.concatenate(phi_list, axis=0).astype(np.float32)
        sh_all = np.concatenate(sh_list, axis=0).astype(np.int32)
        np.savez(path, P=P_all, phi=phi_all, sheet=sh_all, outward=1, slices=(64, 224))

    set_a = tmp_path / "set_a.npz"
    set_b = tmp_path / "set_b.npz"
    _save_sheet_set(set_a, include_disputed=True)
    _save_sheet_set(set_b, include_disputed=False)

    out_json = tmp_path / "jumps_report.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "count_jumps.py",
            str(set_a),
            str(set_b),
            "--roll",
            str(rolls_path),
            "--scroll",
            "SYNTH",
            "--known",
            str(known_npz),
            "--scan",
            f"{tmp_path / 'synth.zarr'}/0",
            "--out",
            str(out_json),
        ],
    )
    runpy.run_path(str(ROOT / "count_jumps.py"), run_name="__main__")
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(report) == 2
    assert "jumps_against_the_first_set_range" in report[1]["equal_area"]
