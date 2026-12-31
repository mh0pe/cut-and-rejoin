"""Synthetic unit tests for turn_placement (ordered_turns, native_turns, sheet_numbers, sheet_identity)."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest
import tifffile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import turn_placement
from turn_placement import native_turns, ordered_turns, sheet_identity, sheet_numbers


# ---------------------------------------------------------------------------
# Package exports
# ---------------------------------------------------------------------------


def test_package_exports() -> None:
    for attr in turn_placement.__all__:
        assert hasattr(turn_placement, attr), f"Missing export {attr}"
    assert turn_placement.solve_ordered_surfaces is ordered_turns.solve
    assert turn_placement.solve_banded_turns is native_turns.solve_banded
    assert turn_placement.solve_stacked_turns is native_turns.solve_stacked
    assert turn_placement.solve_sheet_numbers is sheet_numbers.solve


# ---------------------------------------------------------------------------
# ordered_turns: exact solver, coarse-to-fine tracker, stack solver & scorer
# ---------------------------------------------------------------------------


def test_ordered_turns_matches_brute_and_lp() -> None:
    rng = np.random.default_rng(101)
    for trial in range(8):
        Z = 2 if trial % 2 == 0 else 1
        M, R, C = 2, (3 if Z == 2 else 4), 2
        cost = rng.normal(0.0, 1.8, size=(M, Z, R, C))
        if trial % 3 == 0:
            cost[0, 0, 0, 0] = ordered_turns.FORBIDDEN * 2.0
            cost[1, 0, R - 1, -1] = ordered_turns.FORBIDDEN * 2.0
            cost[0, 0, 1, 1] = ordered_turns.FORBIDDEN * 2.0
        pairs = [(0, 1, 1, R - 1)]
        step = 1 + (trial % 2)
        step_z = 1
        smooth = 0.35 if trial % 4 != 0 else 0.0
        smooth_z = 0.25 if Z > 1 else 0.0
        follow = [1, None] if trial % 2 == 0 else None
        soft = (
            [(0, 1, 2, 0.4, "lo"), (0, 1, 2, 0.3, "hi"), (0, 1, 2, 0.0, "lo")]
            if trial % 3 == 1
            else ()
        )
        if trial % 2 == 1:
            go = np.sort(rng.integers(0, R + 1, size=(Z, R, C)), axis=1)
            bk = np.sort(rng.integers(0, R + 1, size=(Z, R, C)), axis=1)
            lead = (go, bk)
        else:
            lead = None

        e_brute, s_brute = ordered_turns.brute(
            cost, pairs, step, smooth, follow, step_z, smooth_z, soft, lead
        )
        if s_brute is None:
            with pytest.raises(ValueError):
                ordered_turns.solve(cost, pairs, step, smooth, follow, step_z, smooth_z, soft, lead)
            with pytest.raises(ValueError):
                ordered_turns.solve_lp(cost, pairs, step, smooth, follow, step_z, smooth_z, soft, lead)
        else:
            s_mf, e_mf = ordered_turns.solve(
                cost, pairs, step, smooth, follow, step_z, smooth_z, soft, lead
            )
            s_lp, e_lp = ordered_turns.solve_lp(
                cost, pairs, step, smooth, follow, step_z, smooth_z, soft, lead
            )
            assert ordered_turns.check(s_mf, pairs, step, follow, step_z)
            assert ordered_turns.check(s_lp, pairs, step, follow, step_z)
            assert e_mf == pytest.approx(e_brute, abs=1e-3)
            assert e_lp == pytest.approx(e_brute, abs=1e-3)


def test_ordered_turns_error_and_fallback_branches() -> None:
    # LP fallback when max_int32_bound is small
    cost = np.array([[[[1.0, 2.0], [0.0, 0.5], [2.0, 1.0]]]])
    n, T, H, P, hard_cap = ordered_turns.graph(cost, (), 1, 0.2, None, 1, 0.0)
    side = ordered_turns._solve_min_cut(n, T, H, P, hard_cap=hard_cap, max_int32_bound=1)
    S, e = ordered_turns.finish(cost, side, (), 1, 0.2, None, 1, 0.0)
    assert S.shape == (1, 1, 2) and np.isfinite(e)

    # Very tiny positive smooth that rounds to 0
    S_tiny, _ = ordered_turns.solve(cost, (), 1, smooth=1e-5)
    assert S_tiny.shape == (1, 1, 2)

    # Column with all rows forbidden
    bad_col = np.full((1, 1, 3, 2), ordered_turns.BIG)
    with pytest.raises(ValueError, match="no allowed row"):
        ordered_turns.solve(bad_col, (), 1)

    # Negative pair lower bound & invalid soft threshold
    with pytest.raises(ValueError, match="non-negative"):
        ordered_turns.graph(cost, [(0, 0, -1, None)], 1, 0.0, None, 1, 0.0)
    with pytest.raises(ValueError, match="out of range"):
        ordered_turns.graph(cost, (), 1, 0.0, None, 1, 0.0, soft=[(0, 0, 99, 1.0, "lo")])

    # Direct terminal conflict (lo > hi) in both maxflow and LP
    c2 = np.zeros((2, 1, 3, 2))
    with pytest.raises(ValueError):
        ordered_turns.solve(c2, [(0, 1, 4, None)], 1)
    with pytest.raises(ValueError):
        ordered_turns.solve_lp(c2, [(0, 1, 4, None)], 1)

    # Internal slope conflict in LP where terminal bounds lo <= hi still hold
    c_slope = np.zeros((1, 1, 4, 2))
    c_slope[0, 0, 1:, 0] = ordered_turns.BIG  # col 0 forced to row 0
    c_slope[0, 0, :3, 1] = ordered_turns.BIG  # col 1 forced to row 3
    with pytest.raises(ValueError):
        ordered_turns.solve_lp(c_slope, (), step=1)

    # Invalid side vector passed to finish
    with pytest.raises(ValueError):
        ordered_turns.finish(cost, np.zeros(cost.size, dtype=bool), (), 1, 0.0, None, 1, 0.0)


def _synthetic_polar_maps(Z: int = 2, R: int = 42, C: int = 48, n_turns: int = 3) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build clean synthetic polar edge-evidence E and brightness X for n_turns spiral sheets."""
    E = np.zeros((Z, R, C), dtype=np.float32)
    X = np.full((Z, R, C), -0.4, dtype=np.float32)
    ref = np.full((n_turns, C), np.nan, dtype=np.float32)
    cols = np.arange(C, dtype=np.float32)
    for k in range(n_turns):
        # Outer face climbs smoothly across angle so turn k wraps into turn k+1
        o_row = 8.0 + k * 10.0 + 10.0 * (cols / C)
        i_row = o_row - 4.0
        ref[k] = o_row
        rr = np.arange(R, dtype=np.float32)[:, None]
        inside = (rr >= i_row[None, :]) & (rr <= o_row[None, :])
        line = np.exp(-0.5 * ((rr - o_row[None, :]) / 1.0) ** 2) * 11.0
        for z in range(Z):
            X[z] = np.where(inside, 1.8, X[z])
            E[z] = np.maximum(E[z], line)
    return E, X, ref


def test_ordered_turns_track_stack_and_scoring(tmp_path: Path) -> None:
    E, X, ref = _synthetic_polar_maps(Z=2, R=42, C=48, n_turns=3)
    custom_w = {
        **ordered_turns.WEIGHTS,
        "near": [0.2, 0.1, 0.0, 0.0],
        "wide": [0.1, 0.1],
    }
    w_file = tmp_path / "prices.json"
    w_file.write_text(json.dumps({"weights": custom_w}), encoding="utf-8")
    loaded_w = ordered_turns.load_weights(w_file)
    assert loaded_w["near"][0] == 0.2

    geom = dict(dr=16.0, rows=2, cols=4, gap_min=64.0, thick_min=16.0, thick_max=160.0, air_max=240.0)
    res_2d = ordered_turns.track(
        E[0],
        X[0],
        turns=(2, 3),
        finer=((1, 2, 6),),
        weights=loaded_w,
        noise=(0.1, np.random.default_rng(3)),
        keep=True,
        direction=True,
        **geom,
    )
    assert res_2d["O"].shape == (res_2d["K"], 1, 24)
    assert "coarse" in res_2d

    res_nodir = ordered_turns.track(
        E,
        X,
        turns=(3,),
        finer=(),
        weights=loaded_w,
        direction=False,
        **geom,
    )
    assert res_nodir["K"] == 3

    # Force band-widening failure when band=0 on impossible extra cost
    e_p = ordered_turns.pool(E[:1], 2, 4)
    x_p = ordered_turns.pool(X[:1], 2, 4, "mean")
    extra = np.zeros((6, 1, e_p.shape[1] + 2 * ordered_turns.parking({**ordered_turns.GEOMETRY, **geom}, 32.0), e_p.shape[2]))
    S_lvl, _ = ordered_turns.solve_level(
        e_p, x_p, 3, loaded_w, {**ordered_turns.GEOMETRY, **geom}, 32.0, 120.0, extra=extra
    )
    assert S_lvl.shape[0] == 6

    # Coarse step succeeds (step covers whole height), fine step with band=0 fails on steep jump
    E_steep = np.zeros((2, 24, 16), dtype=np.float32)
    X_steep = np.full((2, 24, 16), -0.5, dtype=np.float32)
    E_steep[:, 4, :8] = 13.0
    X_steep[:, 2:5, :8] = 2.5
    E_steep[:, 20, 8:] = 13.0
    X_steep[:, 18:21, 8:] = 2.5
    steep_kw = dict(rows=2, cols=8, dr=4.0, slope=0.02, gap_min=16.0, thick_min=4.0)
    with pytest.raises(ValueError):
        ordered_turns.track(E_steep[:1], X_steep[:1], turns=(2,), finer=((1, 1, 0),), **steep_kw)

    # Stack tracker (both coarse-only and fine)
    logs: list[tuple] = []
    st_coarse = ordered_turns.track_stack(
        E,
        X,
        w=loaded_w,
        turns=(2, 3),
        fine=None,
        noise=(0.05, np.random.default_rng(9)),
        log=lambda *a: logs.append(a),
        **geom,
    )
    assert st_coarse["O"].shape[1] == 2 and len(logs) >= 3

    st_fine = ordered_turns.track_stack(E, X, w=loaded_w, turns=(3,), fine=(1, 2, 6), **geom)
    assert st_fine["O"].shape == (3, 2, 24)

    with pytest.raises(ValueError):
        ordered_turns.track_stack(E_steep, X_steep, turns=(2,), fine=(1, 1, 0), **steep_kw)

    # Map I/O helpers: read, shuffled, picture
    for idx, z in enumerate((100, 104)):
        np.savez(
            tmp_path / f"{z}.npz",
            E=E[idx],
            X=X[idx],
            EA=E[idx],
            XA=X[idx],
            EB=E[idx],
            XB=X[idx],
            r=np.arange(E.shape[1], dtype=np.float32) + idx * 2.0,
        )
    E_rd, X_rd, r0 = ordered_turns.read(tmp_path, [100, 104])
    assert E_rd.shape == E.shape and len(r0) == 2
    assert ordered_turns.picture(tmp_path, [100, 104], "main")[3] is None
    assert ordered_turns.picture(tmp_path, [100, 104], "first")[3] is None
    assert ordered_turns.picture(tmp_path, [100, 104], "xn0")[3] is not None

    np.savez(tmp_path / "200.npz", E=E[0], X=X[0], r=np.arange(E.shape[1], dtype=np.float32) + 50.0)
    with pytest.raises(ValueError, match="do not fit together"):
        ordered_turns.read(tmp_path, [100, 200])

    # Consensus judging and scoring
    O_ref = ordered_turns.fold(ref, 24)
    inner_ref = O_ref - 4.0
    k_ans, p_ans, e_ans, d_ans = ordered_turns.answer(O_ref, float(O_ref[0, 0]))
    assert k_ans == 0 and d_ans == 0.0 and np.isfinite(e_ans)
    assert ordered_turns.answer(np.full((2, 8), np.nan), 5.0)[0] == -1
    assert ordered_turns.steep(p_ans, e_ans) == 0

    replicates = [O_ref + 0.2 * i for i in range(5)]
    _, _, _, sup_mask, is_res = ordered_turns.judged(replicates, float(O_ref[0, 0]), need=3)
    assert is_res and sup_mask.all()
    assert ordered_turns.support(p_ans, e_ans, [], need=1) == (
        pytest.approx(np.zeros(len(p_ans), dtype=bool)),
        False,
    )

    own_arr = ordered_turns.owner(
        O_ref, np.array([O_ref[0, 0] - 10.0, O_ref[0, 1], 999.0, np.nan] + [O_ref[0, 0]] * 20), outside=2.0, inner=inner_ref
    )
    assert own_arr[0] == ordered_turns.AIR and own_arr[2] == -2 and own_arr[3] == -1
    assert ordered_turns.nearest(O_ref, O_ref[1])[0] == 1

    j_ok = ordered_turns.judge(O_ref, float(O_ref[0, 0]), O_ref[0], float(O_ref[1, 0]), outside=3.0, inner=inner_ref)
    assert j_ok["judgeable"] and j_ok["correct"] and j_ok["jumps"] == 0

    # Jump detection & line=True & unjudgeable cases
    jumped_path = np.where(np.arange(24) < 12, O_ref[0], O_ref[1])
    j_jump = ordered_turns.judge(
        O_ref, float(O_ref[0, 0]), jumped_path, np.nan, line=True, given=np.ones(24, dtype=bool)
    )
    assert j_jump["judgeable"] and not j_jump["correct"] and j_jump["jumps"] == 1
    assert not ordered_turns.judge(O_ref, 999.0, O_ref[0], float(O_ref[1, 0]))["judgeable"]
    assert not ordered_turns.judge(O_ref, float(O_ref[-1, 0]), O_ref[-1], np.nan, outside=3.0)["judgeable"]

    n_merges, bad_ids = ordered_turns.merges([O_ref[0], O_ref[0] + 1.0, O_ref[2]], [0, 1, 2], close=3.0)
    assert n_merges == 1 and bad_ids == [0, 1]

    le = ordered_turns.line_error(O_ref, O_ref + 1.0, tol=3.0)
    assert le["shift"] == 0 and le["within"] == 1.0 and le["on_other"] == 0.0


# ---------------------------------------------------------------------------
# native_turns: marching squares, windings, profiles, seams, banded & stacked
# ---------------------------------------------------------------------------


def test_native_turns_contours_windings_profiles_and_seams(tmp_path: Path) -> None:
    # Degenerate < 2x2 contour input + saddle cases 5 and 10 + closed loop
    assert native_turns._find_contours_2d(np.zeros((1, 3)), 0.5) == []
    saddle_hi = np.array([[1.0, 0.0], [0.0, 1.0]])
    saddle_lo = np.array([[0.0, 1.0], [1.0, 0.0]])
    assert len(native_turns._find_contours_2d(saddle_hi, 0.2)) == 2
    assert len(native_turns._find_contours_2d(saddle_hi, 0.8)) == 2
    assert len(native_turns._find_contours_2d(saddle_lo, 0.2)) == 2
    assert len(native_turns._find_contours_2d(saddle_lo, 0.8)) == 2

    rr, cc = np.mgrid[:20, :20]
    cone = np.hypot(rr - 10.0, cc - 10.0)
    loops = native_turns._find_contours_2d(cone, 5.0)
    assert any(np.allclose(lp[0], lp[-1]) for lp in loops)

    # Axis control points JSON
    axis_json = tmp_path / "axis.json"
    axis_json.write_text(
        json.dumps({"control_points": [{"x": 100, "y": 200, "z": 10}, {"x": 110, "y": 210, "z": 50}]}),
        encoding="utf-8",
    )
    ay, ax = native_turns.axis_at(30.0, axis_json, transform=np.eye(3, 4))
    assert ay == pytest.approx(205.0) and ax == pytest.approx(105.0)

    # Synthetic 3D winding meshes saved as w001_t2 and w002_t2 (1.11 turns each with seam overlap)
    cy, cx = 140.0, 140.0
    H_g, W_g = 24, 90
    z_grid = np.repeat(np.linspace(10.0, 90.0, H_g)[:, None], W_g, axis=1)
    for w_num, (ang_start, ang_end, r_start, r_end) in (
        (1, (0.0, 400.0, 76.0, 64.0)),
        (2, (0.0, 400.0, 88.0, 74.8)),
    ):
        ang_deg = np.linspace(ang_start, ang_end, W_g)[None, :]
        rad = np.linspace(r_start, r_end, W_g)[None, :]
        X = np.broadcast_to(cx + rad * np.cos(np.radians(ang_deg)), (H_g, W_g)).copy()
        Y = np.broadcast_to(cy + rad * np.sin(np.radians(ang_deg)), (H_g, W_g)).copy()
        Z = z_grid.copy()
        if w_num == 1:
            # Inject one masked hole pixel to test <= 0 masking & multi-piece continuation
            X[0, 0] = -1.0
        w_dir = tmp_path / f"w00{w_num}_t2"
        w_dir.mkdir()
        for name, arr in (("x", X), ("y", Y), ("z", Z)):
            tifffile.imwrite(w_dir / f"{name}.tif", arr.astype(np.float32))

    W_loaded = native_turns.load_windings(tmp_path)
    assert set(W_loaded) == {1, 2} and np.isnan(W_loaded[1][0][0, 0])

    # Also test reverse column order & multi-piece gap in cut_winding / curve
    X1, Y1, Z1 = W_loaded[1]
    X_rev = X1[:, ::-1]
    Y_rev = Y1[:, ::-1]
    c_rev = native_turns.curve(X_rev, Y_rev, Z1, 50.0, cy, cx)
    assert c_rev is not None

    X_gap = X1.copy()
    Z_gap = Z1.copy()
    X_gap[:, 40:44] = np.nan
    Z_gap[:, 40:44] = np.nan
    c_gap = native_turns.curve(X_gap, Y1, Z_gap, 50.0, cy, cx)
    assert c_gap is not None and int(c_gap["new"].sum()) == 2
    assert native_turns.curve(X1, Y1, Z1, 999.0, cy, cx) is None

    # Closed-loop bump in Z is ignored by cut_winding; reverse-column contour is flipped to ascending k
    Z_bump = 50.0 + cone
    X_bump, Y_bump = cc * 10.0, rr * 10.0
    assert native_turns.cut_winding(X_bump, Y_bump, Z_bump, 55.0) == []
    Z_diag = (rr * 2.0 + cc * 1.0).astype(float)
    pieces_diag = native_turns.cut_winding(cc * 5.0 + 10.0, rr * 5.0 + 10.0, Z_diag, 22.0)
    assert len(pieces_diag) == 1 and pieces_diag[0][2][0] <= pieces_diag[0][2][-1]

    curves = {n: native_turns.curve(*W_loaded[n], 50.0, cy, cx) for n in (1, 2)}
    assert curves[1] is not None and curves[2] is not None
    cov_deg, span_deg = native_turns.coverage(curves[1])
    assert cov_deg >= 340.0 and span_deg > 380.0

    # Synthetic cross-section CT slice with bright spiral bands along both windings
    img = np.full((280, 280), 50.0, dtype=np.float32)
    yy, xx = np.mgrid[:280, :280]
    for c_dict in curves.values():
        assert c_dict is not None
        pts = np.c_[c_dict["row"], c_dict["col"]]
        d_to_curve, _ = native_turns.cKDTree(pts).query(np.c_[yy.ravel(), xx.ravel()])
        img = np.where(d_to_curve.reshape(280, 280) <= 2.2, 125.0, img)

    P1 = native_turns.profiles(img, curves[1], 0.0, 0.0, cy, cx)
    sup = native_turns.sheet_support(P1)
    assert sup["ok"].mean() > 0.9

    # Bright line DP with an injected dark gap
    P_dark = P1.copy()
    P_dark[10:16, :] = 45.0
    bl = native_turns.bright_line([P1, P_dark], off=native_turns.OFF)
    assert len(bl) == 2 and bl[1][1][10:16].any()

    # Seam verification, duplicate check, spiral joining, inter-turn gaps & further sheets
    assert native_turns.duplicate(curves[1], curves[1]) == 1.0
    s_no_ov = native_turns.seam(
        {"row": np.zeros(5), "col": np.zeros(5), "ang": np.linspace(100.0, 120.0, 5)},
        {"row": np.zeros(5), "col": np.zeros(5), "ang": np.linspace(0.0, 50.0, 5)},
    )
    assert native_turns.verdict(s_no_ov) == "no overlap"
    assert native_turns.verdict(
        dict(overlap_deg=20.0, median=2.0, inside=np.nan, outside=np.nan)
    ) == "unclear"
    assert native_turns.verdict(
        dict(overlap_deg=20.0, median=9.0, inside=10.0, outside=10.0)
    ) == "not the same sheet"
    assert native_turns.verdict(
        dict(overlap_deg=20.0, median=5.0, inside=10.0, outside=10.0)
    ) == "unclear"

    keep, seam_recs = native_turns.join({1: curves[1], 2: curves[2]}, drop=set(), missing=set())
    assert keep == [1, 2] and seam_recs[0]["verdict"] == "same sheet" and seam_recs[0]["joined"] == 1

    F = native_turns.spiral({1: curves[1], 2: curves[2]}, keep)
    ot = native_turns.other_turn(F, reach=30.0)
    assert np.isfinite(ot).any()
    # Single-point spiral edge case for other_turn
    F_one = {k: v[:1] for k, v in F.items()}
    assert np.isnan(native_turns.other_turn(F_one))[0]

    idx_g, g_dist = native_turns.gaps(F, cy, cx, step=4)
    assert np.isfinite(g_dist).any()
    tbl = native_turns.order_table(F, idx_g, g_dist)
    assert len(tbl) >= 1 and tbl[0]["median"] < 0 or tbl[0]["median"] > 0

    k_e, A_pts, B_pts = native_turns.ends(F, idx_g, np.abs(g_dist))
    assert len(k_e) > 5
    # Paint an intermediate bright sheet halfway between A_pts and B_pts to exercise further() > 0
    img_extra = img.copy()
    mid_pts = 0.5 * (A_pts + B_pts)
    d_mid, _ = native_turns.cKDTree(mid_pts).query(np.c_[yy.ravel(), xx.ravel()])
    img_extra = np.where(d_mid.reshape(280, 280) <= 1.6, 120.0, img_extra)
    n_between = native_turns.further(img_extra, A_pts[:20], B_pts[:20])
    assert (n_between >= 0).any()
    # Dark image branch in further()
    assert (native_turns.further(np.zeros((40, 40), dtype=np.float32), A_pts[:3] * 0 + 5, B_pts[:3] * 0 + 15) == -1).all()
    sn = native_turns.share_near(F, idx_g[k_e[:20]], n_between, window=30.0, least=2)
    assert np.isfinite(sn).any()


def test_native_turns_banded_stacked_and_joint_solvers() -> None:
    rng = np.random.default_rng(202)
    # 1. Banded exactness against brute_banded
    for trial in range(5):
        K, J, B = 2, 3, 3
        cost = rng.normal(0.0, 1.5, size=(K, J, B))
        base = np.array([[0, 0, 1], [3, 3, 4]])
        least = 2
        step = 2
        move = 0.35
        soft = [(0.25, 3, "lo"), (0.2, 4, "hi")] if trial % 2 == 0 else ()
        if trial % 2 == 1:
            go = np.sort(rng.integers(0, 8, size=(8, J)), axis=0)
            bk = np.sort(rng.integers(0, 8, size=(8, J)), axis=0)
        else:
            go = bk = None

        e_br, s_br = native_turns.brute_banded(cost, base, least, step, move, soft, go, bk)
        if s_br is None:
            with pytest.raises(ValueError):
                native_turns.solve_banded(cost, base, least, step, move, soft, go, bk)
        else:
            s_sol, e_sol = native_turns.solve_banded(cost, base, least, step, move, soft, go, bk)
            assert native_turns.check_banded(s_sol, least, step, go, bk)
            assert e_sol == pytest.approx(e_br, abs=1e-3)

    # Infeasible banded case (bands force S[1] < S[0] + least)
    with pytest.raises(ValueError):
        native_turns.solve_banded(np.zeros((2, 2, 2)), base=np.array([[5, 5], [0, 0]]), least=3, step=1)

    # 2. Stacked exactness against brute_stacked (Z=1 and Z=2)
    for Z in (1, 2):
        K, J, B = 2, 2, 3
        cost_s = rng.normal(0.0, 1.2, size=(Z, K, J, B))
        base_s = np.broadcast_to(np.array([[[0, 0], [3, 3]]]), (Z, K, J)).copy()
        go_s = np.sort(rng.integers(0, 7, size=(7, Z * J)), axis=0)
        bk_s = np.sort(rng.integers(0, 7, size=(7, Z * J)), axis=0)
        up_s = np.sort(rng.integers(0, 7, size=(7, Z * J)), axis=0) if Z > 1 else None
        dn_s = np.sort(rng.integers(0, 7, size=(7, Z * J)), axis=0) if Z > 1 else None
        soft_s = [(0.3, 4, "lo"), (0.2, 3, "hi")]
        logged: list[tuple] = []
        e_br_s, s_br_s = native_turns.brute_stacked(
            cost_s, base_s, 2, 4, move=0.3, soft=soft_s, go=go_s, back=bk_s, across=0.25, up=up_s, down=dn_s
        )
        assert s_br_s is not None
        s_st, e_st = native_turns.solve_stacked(
            cost_s,
            base_s,
            2,
            4,
            move=0.3,
            soft=soft_s,
            go=go_s,
            back=bk_s,
            across=0.25,
            up=up_s,
            down=dn_s,
            log=lambda *a: logged.append(a),
        )
        assert len(logged) == 1
        assert native_turns.check_stacked(s_st, 2, 4, go_s, bk_s)
        assert e_st == pytest.approx(e_br_s, abs=1e-3)

    with pytest.raises(ValueError):
        native_turns.solve_stacked(
            np.zeros((1, 2, 2, 2)), base=np.array([[[5, 5], [0, 0]]]), least=3, step=1
        )

    # 3. Polar-flattened joint cross-section tracker & path tracing
    yy, xx = np.mgrid[:160, :160]
    cy, cx = 80.0, 80.0
    rr = np.hypot(yy - cy, xx - cx)
    ang = np.mod(-np.arctan2(yy - cy, xx - cx), 2.0 * np.pi)
    # Archimedean spiral brightness field with pitch 12 voxels
    phase = (rr - 18.0 - 12.0 * ang / (2.0 * np.pi)) / 12.0
    spiral_plane = np.where(
        (rr >= 14.0) & (rr <= 68.0),
        52.0 + 70.0 * np.exp(-0.5 * (np.sin(np.pi * phase) / 0.35) ** 2),
        0.0,
    ).astype(np.float32)

    U, R_map, _, _ = native_turns.radial_field(spiral_plane, cy, cx)
    assert native_turns.radial_levels(U, R_map, np.array([20.0, 30.0]), J=32).shape == (2, 32)
    f_pic = native_turns.flat_picture(spiral_plane[None], cy, cx, lo=16.0, du=1.0, J=64)
    # Exercise hi <= lo + du guard
    f_high_lo = native_turns.flat_picture(spiral_plane, cy, cx, lo=500.0, du=1.0, J=32)
    assert f_high_lo["b"].shape[1] == 32

    Q, b_col, stats = native_turns.track_joint(
        f_pic, gap=12.0, rows=2, cols=4, band=16, finer=((1, 2, 8),), extra=2, lean=True
    )
    assert Q.shape[1] == 32 and len(stats) == 2
    Q_nolean, _, _ = native_turns.track_joint(
        f_pic, gap=12.0, rows=2, cols=4, band=16, finer=(), extra=2, lean=False
    )
    assert Q_nolean.shape[1] == 16

    traced_paths = native_turns.paths(
        f_pic, Q, b_col, starts=[(cy, cx + 30.0), (cy, cx + 2.0)], cy=cy, cx=cx, reach=8.0
    )
    assert len(traced_paths[0]) > 100 and len(traced_paths[1]) == 0


# ---------------------------------------------------------------------------
# sheet_numbers: Poisson height, carrier flattening, fibre bands & solver
# ---------------------------------------------------------------------------


def test_sheet_numbers_end_to_end() -> None:
    # 1. DCT Poisson height recovery on synthetic gradient field
    zz, xx = np.mgrid[:24, :28]
    true_h = 2.5 * np.cos(np.pi * zz / 24.0) + 1.5 * np.cos(np.pi * xx / 28.0)
    true_h -= true_h.mean()
    p_grad = np.zeros_like(true_h)
    q_grad = np.zeros_like(true_h)
    p_grad[:-1] = np.diff(true_h, axis=0)
    p_grad[-1] = p_grad[-2]
    q_grad[:, :-1] = np.diff(true_h, axis=1)
    q_grad[:, -1] = q_grad[:, -2]
    rec_h = sheet_numbers.height(p_grad, q_grad)
    assert np.corrcoef(true_h.ravel(), rec_h.ravel())[0, 1] > 0.99

    # 2. Synthetic 3D CT box (z, y, x) with 2 tilted two-layer papyrus sheets separated by air
    Z, Y, X = 32, 44, 32
    zz3, yy3, xx3 = np.mgrid[:Z, :Y, :X]
    tilt = 0.08 * (zz3 - Z / 2.0) + 0.06 * (xx3 - X / 2.0)
    y_rel = yy3 - tilt
    vol = np.full((Z, Y, X), 40.0, dtype=np.float32)  # air = 40
    for y0 in (12.0, 25.0):
        # Written side [y0, y0+5): fibres along x (vary rapidly along z, smooth along x -> ez > ex -> t > 0)
        written_mask = (y_rel >= y0) & (y_rel < y0 + 5.0)
        written_tex = 140.0 + 32.0 * np.sin(1.4 * zz3)
        # Back side [y0+5, y0+10): fibres along z (vary rapidly along x, smooth along z -> ex > ez -> t < 0)
        back_mask = (y_rel >= y0 + 5.0) & (y_rel < y0 + 10.0)
        back_tex = 140.0 + 32.0 * np.sin(1.4 * xx3)
        vol = np.where(written_mask, written_tex, np.where(back_mask, back_tex, vol)).astype(np.float32)

    r_car = sheet_numbers.carrier(vol, centre=22.0, half=2, turns=4, wide=8.0)
    assert r_car.shape == (Z, X)
    flat_vol = sheet_numbers.flatten(vol, r_car, reach=18, outward=1)
    assert flat_vol.shape == (Z, 37, X)

    t_fib, p_sl, q_sl, g_grey = sheet_numbers.fibres(flat_vol, along=6.0)
    air_lv, pap_lv = sheet_numbers.levels(flat_vol)
    assert air_lv < 90.0 < pap_lv
    # Degenerate constant positive levels check
    a_c, b_c = sheet_numbers.levels(np.ones((4, 4, 4), dtype=np.float32) * 50.0)
    assert np.isfinite(a_c) and np.isfinite(b_c)

    cls = sheet_numbers.classes(g_grey, t_fib, air=(air_lv + pap_lv) / 2.0, limit=0.08)
    with pytest.raises(ValueError, match="even numbers"):
        sheet_numbers.Bands(cls, p_sl, q_sl, step=3)

    # Empty bands check
    empty_b = sheet_numbers.Bands(np.zeros_like(cls), p_sl, q_sl, step=4)
    assert empty_b.n == 0
    empty_t = sheet_numbers.Terms(empty_b)
    assert len(sheet_numbers.start(empty_t)) == 0
    assert len(sheet_numbers.move(empty_t, np.zeros(0, dtype=int), 1)) == 0

    b_obj = sheet_numbers.Bands(cls, p_sl, q_sl, step=4, first=0, least=2)
    assert b_obj.n >= 4 and len(b_obj.a) > 0
    terms = sheet_numbers.Terms(b_obj, links=np.arange(len(b_obj.a)), full=6)
    terms_nofull = sheet_numbers.Terms(b_obj, full=0)
    assert terms_nofull.n == b_obj.n

    step_logs: list[tuple] = []
    labels, min_e = sheet_numbers.solve(terms, log=lambda *a: step_logs.append(a))
    assert len(labels) == b_obj.n and len(step_logs) >= 2
    # Outward transition from sheet 0 back to sheet 1 written must increase sheet number
    if b_obj.sure.any():
        assert (labels[b_obj.v[b_obj.sure]] >= labels[b_obj.u[b_obj.sure]] + 1).all()

    # Budget exhaustion RuntimeError when starting far from optimum with most=1
    with pytest.raises(RuntimeError, match="allowed number of steps"):
        sheet_numbers.solve(terms, n_labels=np.arange(b_obj.n) * 10, most=1)

    # Price of optimal vs perturbed group assignment
    main_grp = [0]
    other_grp = [b_obj.n - 1]
    assert sheet_numbers.price(terms, labels, other_grp, main_grp, int(labels[-1])) == 0
    assert sheet_numbers.price(terms, labels, other_grp, main_grp, int(labels[-1]) + 3) > 0


# ---------------------------------------------------------------------------
# sheet_identity: frame, chart straighten, follow, fibres, identity, gap, rim
# ---------------------------------------------------------------------------


def test_sheet_identity_frame_and_chart(tmp_path: Path) -> None:
    # 1. Axial spline frame
    angles = np.linspace(0.0, 0.8, 25)
    yx = np.c_[50.0 + 40.0 * np.sin(angles), 50.0 + 40.0 * np.cos(angles)]
    pts, nrm = sheet_identity.frame_curve(yx, inward=(-1.0, -1.0), smooth=0.2, extend=(3, 4))
    assert len(pts) > 25 and np.allclose(np.linalg.norm(nrm, axis=1), 1.0, atol=1e-5)

    vol = np.ones((12, 110, 110), dtype=np.float32) * 80.0
    blk = sheet_identity.straighten_frame(vol, origin=(10, 0, 0), points=pts, normals=nrm, rows=[9, 12, 15], depths=np.arange(-3, 4))
    assert np.isnan(blk[0]).all() and np.allclose(blk[1], 80.0)

    loc_yx = sheet_identity.frame_locate(pts, nrm, np.array([10.0, 15.0]), np.array([2.0, -1.5]))
    placed = sheet_identity.frame_place(pts, nrm, np.vstack([loc_yx, [[999.0, 999.0]], pts[:1]]))
    assert np.allclose(placed[:2, 1], [2.0, -1.5], atol=0.35)
    assert np.isnan(placed[2]).all() and np.isnan(placed[3]).all()

    # 2. 3D chart-normal resampling (no internal guard dependency)
    H_c, W_c = 12, 14
    mask = np.ones((H_c, W_c), dtype=bool)
    mask[0, 0] = False
    rr, cc = np.nonzero(mask)
    # xyz stored as (x, y, z)
    xyz = np.c_[cc * 2.0 + 5.0, np.full(len(rr), 15.0), rr * 2.0 + 5.0]
    chart_path = tmp_path / "chart.npz"
    np.savez(chart_path, mask=mask, xyz=xyz)
    x_zyx = sheet_identity.chart_grid(chart_path)
    assert x_zyx.shape == (H_c, W_c, 3) and np.isnan(x_zyx[0, 0, 0])
    n_pos = sheet_identity.chart_normals(x_zyx, towards=(0.0, 1.0, 0.0))
    n_neg = sheet_identity.chart_normals(x_zyx, towards=(0.0, -1.0, 0.0))
    assert np.nanmedian(n_pos[..., 1]) > 0.9 and np.nanmedian(n_neg[..., 1]) < -0.9

    crop = np.zeros((36, 36, 36), dtype=np.float32)
    crop[:, 14:17, :] = 200.0
    res_st = sheet_identity.straighten_chart(crop, origin=(0, 0, 0), x=x_zyx, n=n_pos, depths=np.array([-4, 0, 4]))
    assert res_st.shape == (3, H_c, W_c) and float(np.nanmean(res_st[1, 2:-2, 2:-2])) > 180.0


def test_sheet_identity_follow_fibres_and_attribution() -> None:
    rng = np.random.default_rng(303)
    # Synthetic straightened block (nt=48, nl=104, nd=92): two sheets with persistent axial fibre patterns
    nt, nl, nd = 48, 104, 92
    air, papyrus = 40.0, 160.0
    vol = np.full((nt, nl, nd), air, dtype=np.float32)
    # Sheet A: d in [16..34], inner face at d=34; Sheet B: d in [54..72], inner face at d=72
    fib_a = rng.normal(0.0, 22.0, size=(1, nl, 1)).astype(np.float32)
    fib_b = rng.normal(0.0, 22.0, size=(1, nl, 1)).astype(np.float32)
    vol[:, :, 16:35] = papyrus + fib_a + rng.normal(0.0, 3.0, size=(nt, nl, 19)).astype(np.float32)
    vol[:, :, 54:73] = papyrus + fib_b + rng.normal(0.0, 3.0, size=(nt, nl, 19)).astype(np.float32)

    # 1. Inner-face DP router & surface composition
    recs = sheet_identity.follow_faces(vol, air, papyrus, own=34.0)
    # Also test band where own is far from any detected face
    recs_miss = sheet_identity.follow_faces(vol, air, papyrus, own=2.0, near=1)
    assert all(r["start"] is None for r in recs_miss)

    surf, followed = sheet_identity.compose(recs, (nt, nl), margin=5.0, share=0.5)
    assert followed.sum() > 50 and np.nanmedian(surf[:, followed]) == pytest.approx(34.0, abs=1.5)
    # Test wider bridge (4 < y - x <= 28)
    sparse_recs = [r for r in recs if r["column"] in (16, 32)]
    surf_br, fol_br = sheet_identity.compose(sparse_recs, (nt, nl), margin=5.0, share=0.5)
    assert np.isfinite(surf_br[:, 24]).all() and not fol_br.any()

    # Lateral single-slice face tracker beside() including boundary break & blind stop
    sl_2d = vol[:4].mean(0)
    lat = sheet_identity.beside(sl_2d, air, papyrus, column=6, start_d=34.0, reach=20)
    assert np.isfinite(lat[:20]).all()
    flat_air = np.full((30, 40), air, dtype=np.float32)
    lat_blind = sheet_identity.beside(flat_air, air, papyrus, column=15, start_d=20.0, reach=14, stop=3)
    assert np.isnan(lat_blind[20])

    # 2. Fibre ribbons, round-trip back(), direction(), and chance_limit()
    s_sl, ins_sl = sheet_identity.slices(vol, air, papyrus)
    l0 = np.arange(20.0, 100.0, 6.0)
    d0 = np.full_like(l0, 24.0)
    rib = sheet_identity.ribbon(s_sl, ins_sl, l0, d0)
    drift = sheet_identity.ribbon_back(s_sl, ins_sl, rib)
    assert float(np.median(drift)) < 2.0

    # Exercise along_only=True in _compare_pieces and out-of-range agreement
    p_v, wp_v = sheet_identity.flat_pieces(s_sl[0], ins_sl[0], l0, d0)
    corr_ao = sheet_identity._compare_pieces(p_v[20, 44], wp_v[20, 44], p_v[20, 44], wp_v[20, 44], True)
    assert float(corr_ao) > 0.99
    m_un, w_un, _ = sheet_identity.unroll_ribbon(s_sl, ins_sl, rib)
    sb_test, _ = sheet_identity.blocks(sheet_identity.fine_fibres(m_un, w_un), w_un, size=3)
    assert np.isnan(sheet_identity.agreement(sb_test, width=25, shift_u=500)).all()
    assert np.isinf(sheet_identity.chance_limit(np.array([0.1, 0.2]), np.array([0.1]), least=10))

    # Fibre direction anisotropy: axial stripes vs short solid skip
    face_map = np.full((nt, nl), 34.0)
    idx_dir, sh_dir = sheet_identity.fibre_direction(vol, face_map, air, papyrus, depths=np.array([0, 8]))
    assert sh_dir[1] > 0.5 and idx_dir[1] > 0.2  # axial fibres vary along l -> along_l > along_t -> positive
    idx_empty, _ = sheet_identity.fibre_direction(
        np.full((12, 12, 12), air, dtype=np.float32), np.full((12, 12), 6.0), air, papyrus, depths=np.array([2])
    )
    assert np.isnan(idx_empty[0])

    # 3. Row-by-row sheet attribution (Rule, sheet_ribbons, surface_part, judge_identity)
    rule = sheet_identity.Rule(width=25, size=3, depths=(10,), beside=12)
    faces_dict = {
        "A": np.full(nl, 34.0),
        "B": np.full(nl, 72.0),
        "TooShort": np.full(nl, np.nan),
    }
    found = sheet_identity.sheet_ribbons(vol, air, papyrus, faces_dict, rule=rule, level=None)
    assert set(found["ribbons"]) == {"A", "B"}
    # Also exercise explicit level branch & at_column with empty u
    found_lvl = sheet_identity.sheet_ribbons(vol, air, papyrus, {"A": np.full(nl, 34.0)}, rule=rule, level=0.2)
    q_empty = {**found_lvl["ribbons"]["A"][0], "u": np.zeros(0)}
    assert np.isnan(sheet_identity.at_column(q_empty, 50, found_lvl["ribbons"]["A"][0]["run"])).all()

    judged = sheet_identity.judge_identity(found_lvl, surf, column=52, rule=rule)
    mid_verdicts = judged["verdict"][3:9]
    assert all(v == ("A", "inner face") for v in mid_verdicts)

    # Exercise remaining surface_part & _identity_verdict branches
    k_ax = np.arange(-20, 7)
    mid_g = 100.0
    prof_ok = np.where(k_ax <= 0, 150.0, 50.0)
    assert sheet_identity.surface_part(prof_ok, k_ax, np.nan, mid_g, 10.0, rule) == (False, "surface not known")
    assert sheet_identity.surface_part(prof_ok, k_ax, 50.0, mid_g, 10.0, rule) == (
        False,
        "surface is not on this sheet",
    )
    assert sheet_identity.surface_part(np.full_like(prof_ok, 40.0), k_ax, 10.0, mid_g, 10.0, rule) == (
        False,
        "surface lies in a gap",
    )
    prof_gap_between = prof_ok.copy()
    prof_gap_between[(k_ax >= -9) & (k_ax <= -4)] = 30.0
    assert sheet_identity.surface_part(prof_gap_between, k_ax, 12.0, mid_g, 10.0, rule) == (
        False,
        "a gap lies between the surface and this sheet",
    )
    assert sheet_identity.surface_part(np.full_like(prof_ok, 150.0), k_ax, 10.0, mid_g, 10.0, rule) == (
        True,
        "papyrus on both sides",
    )
    assert sheet_identity.surface_part(prof_ok, k_ax, 3.0, mid_g, 12.0, rule) == (True, "bared outer layer")

    # _identity_verdict tie, unheld on-sheet, and unknown surface
    tie_res = sheet_identity._identity_verdict(
        {
            "S1": dict(part=[(True, "inner face")], joined=[True], why=[""], distance=[10.0], depth=10.0),
            "S2": dict(part=[(True, "inner face")], joined=[True], why=[""], distance=[10.0], depth=10.0),
        },
        0,
    )
    assert tie_res[0] is None and "two sheets fit" in tie_res[1]
    unheld_res = sheet_identity._identity_verdict(
        {"S1": dict(part=[(True, "inner face")], joined=[False], why=["fibres do not run on"], distance=[10.0], depth=10.0)},
        0,
    )
    assert unheld_res == (None, "fibres do not run on")
    unk_surf = np.full((nt, nl), np.nan)
    j_unk = sheet_identity.judge_identity(found_lvl, unk_surf, column=60, rule=rule)
    assert j_unk["verdict"][0] == (None, "surface not known")


def test_sheet_identity_gap_and_rim() -> None:
    # 1. Dual-scan gap module
    um = 40.0  # 40 um/voxel so THIN=65 -> r=0.81, REACH=160 -> 4 px, SHEET=160 -> 4 px
    ns, nb, nd = 56, 2, 44
    one = np.full((ns, nb, nd), 30.0, dtype=np.float32)
    two = np.full((ns, nb, nd), 30.0, dtype=np.float32)
    # Shared papyrus band at d=26..34 across all rows, plus an edge step at row 28
    one[:28, :, 22:32] = 150.0
    one[28:, :, 28:38] = 150.0
    two[:, :, :] = sheet_identity.moved(one, (1, -1))
    two[two == 0] = 30.0

    # Degenerate otsu_levels & empty near_to
    assert sheet_identity.otsu_levels(np.full((10, 10), 50.0)) == (50.0, 50.0)
    assert not sheet_identity.near_to(np.zeros((6, 6), dtype=bool), 2.0).any()

    # Case & liner helpers
    plane_case = np.full((90, 90), 125.0, dtype=np.float32)
    assert sheet_identity.case(plane_case).all()
    liner_mask = np.zeros((220, 20), dtype=int)
    liner_mask[5:215, 3:17] = 1
    assert sheet_identity.even(liner_mask, 1, np.full((220, 20), 0.8)) == [1]

    wall = np.zeros((ns, nb, nd), dtype=bool)
    wall[:14, :, 6:18] = True
    one_with_wall = one.copy()
    one_with_wall[:14, :, 6:18] = 148.0

    p1 = sheet_identity.gap_part(one_with_wall, two, um, wall=wall)
    p2 = sheet_identity.gap_part(one, two, um, wall=None)
    assert p1["score"] > 0.5 and not p1["at_limit"]

    line_e = sheet_identity.outline(p2["one"])
    jumps = sheet_identity.outline_edges(line_e[:, 0], um)
    assert len(jumps) >= 1
    assert len(sheet_identity.border(p2["one"])) > 0
    assert sheet_identity.meet(line_e, line_e + 1.0) == 1.0
    pc = sheet_identity.nearest_piece(p2["one"], (20, 0, 25), sheet_identity.PAPYRUS, um)
    assert pc is not None and pc["thickness_um"] is not None
    assert sheet_identity.nearest_piece(p2["one"], (20, 0, 25), sheet_identity.MASKED, um) is None

    # Planted positive control: blocked where papyrus sits vs room in empty foreground (d=10)
    assert (
        sheet_identity.planted(
            one, two, p2["solid"], p2["seen"], line_e, (28, 0, 30), 12, (2, 0), um, (30.0, 30.0)
        )
        is None
    )
    pl_pair = sheet_identity.planted(
        one, two, p2["solid"], p2["seen"], line_e, (36, 0, 10), 12, (2, 0), um, (30.0, 30.0)
    )
    assert pl_pair is not None
    ctrl_p = sheet_identity.gap_part(pl_pair[0], pl_pair[1], um)

    # gap_verdict outcomes: papyrus, empty, at_limit, control=None, missed control, partial papyrus, masked, mount (ALONE & BUILT), moved piece
    assert sheet_identity.gap_verdict([p2, p2], [ctrl_p, ctrl_p], [(15, 0, 26), (15, 0, 26)], 100.0, um, 40.0)[0] == "papyrus"
    assert sheet_identity.gap_verdict([p2, p2], [ctrl_p, ctrl_p], [(36, 0, 10), (36, 0, 10)], 80.0, um, 40.0)[0] == "empty"
    assert sheet_identity.gap_verdict([{**p2, "at_limit": True}], [ctrl_p], [(36, 0, 10)], 80.0, um, 40.0)[0] == "unresolved"
    assert sheet_identity.gap_verdict([p2], None, [(36, 0, 10)], 80.0, um, 40.0)[0] == "unresolved"
    empty_ctrl = {**p2, "one": np.zeros_like(p2["one"])}
    assert sheet_identity.gap_verdict([p2], [empty_ctrl], [(36, 0, 10)], 80.0, um, 40.0)[0] == "unresolved"
    # Partial papyrus (papyrus present in only one voxel of the zone -> < 50% mean)
    c_partial = np.zeros_like(p2["one"])
    c_partial[36, 0, 10] = sheet_identity.PAPYRUS
    p_partial = {**p2, "one": c_partial, "two": np.zeros_like(c_partial)}
    assert sheet_identity.gap_verdict([p_partial], [ctrl_p], [(36, 0, 10)], 80.0, um, 40.0)[0] == "unresolved"
    # Masked material
    p_masked = {**p2, "one": np.full_like(p2["one"], sheet_identity.MASKED), "two": np.zeros_like(p2["two"])}
    assert sheet_identity.gap_verdict([p_masked], [ctrl_p], [(36, 0, 10)], 80.0, um, 40.0)[0] == "unresolved"
    # ALONE in scan 1 only -> mount; with ALONE in scan 2 too -> unresolved moved piece
    c_alone = np.zeros_like(p2["one"])
    c_alone[34:39, :, 8:13] = sheet_identity.ALONE
    p_alone_only = {**p2, "one": c_alone, "two": np.zeros_like(c_alone)}
    assert sheet_identity.gap_verdict([p_alone_only], [ctrl_p], [(36, 0, 10)], 80.0, um, 40.0)[0] == "mount"
    p_alone_both = {**p2, "one": c_alone, "two": c_alone}
    assert sheet_identity.gap_verdict([p_alone_both], [ctrl_p], [(36, 0, 10)], 80.0, um, 40.0)[0] == "unresolved"
    # BUILT in scan 1 -> mount
    c_built = np.zeros_like(p2["one"])
    c_built[34:39, :, 8:13] = sheet_identity.BUILT
    p_built = {**p2, "one": c_built, "two": np.zeros_like(c_built)}
    assert sheet_identity.gap_verdict([p_built], [ctrl_p], [(36, 0, 10)], 80.0, um, 40.0)[0] == "mount"

    # Single-scan gap_part_alone & gap_verdict_alone
    pa = sheet_identity.gap_part_alone(one_with_wall, um, wall)
    ctrl_alone = {**pa, "one": np.full_like(pa["one"], sheet_identity.GAP_OTHER)}
    assert sheet_identity.gap_verdict_alone([pa], [ctrl_alone], [(36, 0, 32)], 80.0, um, 40.0)[0] == "other material"
    assert sheet_identity.gap_verdict_alone([pa], None, [(36, 0, 10)], 80.0, um, 40.0)[0] == "unresolved"
    assert sheet_identity.gap_verdict_alone([pa], [empty_ctrl], [(36, 0, 10)], 80.0, um, 40.0)[0] == "unresolved"
    pa_case = {**pa, "one": c_built}
    assert sheet_identity.gap_verdict_alone([pa_case], [ctrl_alone], [(36, 0, 10)], 80.0, um, 40.0)[0] == "case"
    pa_empty = {**pa, "one": np.zeros_like(pa["one"])}
    assert sheet_identity.gap_verdict_alone([pa_empty], [ctrl_alone], [(36, 0, 10)], 80.0, um, 40.0)[0] == "empty"

    # 2. Bidirectional rim outer-surface module
    # Build synthetic 3D volume (20, 90, 90) and straight ruler along y=10..70 at x=10, inward=(0, 1)
    vol_rim = np.full((20, 90, 90), 40.0, dtype=np.float32)
    # Two outer-to-inner layered papyrus sheets at x=25..37 and x=47..59 (with alternating layers deeper in)
    vol_rim[:, :, 25:37] = 160.0
    vol_rim[:, :, 47:59] = 160.0
    vol_rim[:, :, 66:76] = 160.0
    pts_r, nrm_r = sheet_identity.frame_curve(
        np.c_[np.linspace(10.0, 74.0, 33), np.full(33, 10.0)], inward=(0.0, 1.0), smooth=0.01
    )
    depths_r = np.arange(0.0, 72.0)
    blk_r = sheet_identity.slabs(
        vol_rim, origin=(0, 0, 0), points=pts_r, normals=nrm_r, zs=[1, 8, 12], depths=depths_r, half=3
    )
    assert np.isnan(blk_r[:, 0]).all()  # z=1 with half=3 is out-of-bounds

    win = (20, 44)
    found_bands = []
    for b_idx in (1, 2):
        left_r, right_r = sheet_identity.rim_both(blk_r[:, b_idx], 40.0, 160.0, window=win)
        found_bands.append(sheet_identity.meeting(left_r, right_r))
    surfs_r = sheet_identity.rim_surfaces(found_bands, least=0.5)
    assert len(surfs_r) >= 2

    k_prof, prof_r = sheet_identity.rim_below(blk_r[:, 1:], {
        "bands": np.array([0, 1]),
        "depth": surfs_r[0]["depth"],
    }, window=win, reach=45)
    kind_word, thick_px, strength = sheet_identity.rim_kind(k_prof, prof_r, 40.0, 160.0)
    assert kind_word == "papyrus" and thick_px >= sheet_identity.FILM and strength >= sheet_identity.LAYERS

    # Also test 'film' and 'unlayered' classifications in rim_kind
    k_short = np.arange(-4, 30)
    film_prof = np.where((k_short >= 0) & (k_short <= 4), 160.0, 40.0).astype(float)
    assert sheet_identity.rim_kind(k_short, film_prof, 40.0, 160.0)[0] == "film"
    unlay_prof = np.where(k_short >= 0, 160.0, 40.0).astype(float)
    assert sheet_identity.rim_kind(k_short, unlay_prof, 40.0, 160.0)[0] == "unlayered"

    zyx_samples = sheet_identity.rim_positions(
        {"bands": np.array([0, 1]), "depth": surfs_r[0]["depth"]},
        window=win,
        points=pts_r,
        normals=nrm_r,
        depths=depths_r,
        zs=[8, 12],
    )
    d_near, pt_near = sheet_identity.rim_nearest(zyx_samples[0] + np.array([0.0, 3.0, 4.0]), zyx_samples)
    assert d_near <= 5.0 + 1e-5 and len(pt_near) == 3
