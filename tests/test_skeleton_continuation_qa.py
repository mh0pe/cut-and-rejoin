"""Synthetic unit tests for `unroll_skeleton`, `continuation`, and `geometry_qa`."""

from __future__ import annotations

from collections import Counter
import dataclasses
from fractions import Fraction
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import continuation
from continuation import (
    ADMIT_MIN,
    ARMS,
    CAP,
    COLUMNS,
    STEPS,
    STOP_REASONS,
    ColumnTrace,
    Grid,
    Stencil,
    admit_cube,
    area_quotas,
    cpu_correction,
    distances,
    dyad_axis,
    edge_weights,
    finite_dyad_scan,
    group,
    make_finite_dyad_scan,
    match_one,
    nearest_scores,
    neighbors,
    normal_axes,
    occupancy,
    orient_column_normal,
    reconstruct,
    refine_principal_axis,
    sample_cohort,
    stack_at,
    trace_column,
)
from continuation import harmonic_gap
import geometry_qa
from geometry_qa import (
    ABSENT,
    DELTA_MIN,
    EXCLUDED_A1,
    EXCLUDED_UMBILICUS,
    KIND_REL,
    KIND_SAME,
    MODE_CONSTRAINTS,
    MODE_FIELD,
    MODE_LABEL,
    OUTCOME_COMPARED,
    OUTCOME_FAILED,
    PURPOSE_SUCCESSOR_TRIAL,
    PURPOSE_SYNTHETIC_CONTROL,
    STRATEGY_ALL_TRANSPOSITIONS,
    STRATEGY_REMAP,
    STRATEGY_SAMPLED,
    UNREPRESENTABLE_ABS,
    CubeConstraints,
    LegIntervalRefused,
    NonCrossingError,
    PairConstraint,
    UVInjectivityError,
    WindingIntegralityError,
    all_transpositions,
    apply_mapping,
    apply_permutation,
    build_cube_constraints,
    compare_outputs,
    draw_permutations,
    leg_difference_interval,
    line_box_distance,
    mapping_digest,
    measure_relabel_invariance,
    non_crossing_inputs,
    paired_group_bootstrap_interval,
    permutation_digest,
    quantize_half_even,
    score_pair,
    uv_injectivity,
    winding_integrality_inputs,
)
from geometry_qa import bcpa as bcpa_mod
from geometry_qa import uv_injectivity_mod as uv_inj_mod
import unroll_skeleton
from unroll_skeleton import (
    CPAPoint,
    CheckpointJournal,
    Constraint,
    GuardResult,
    NON_CROSSING_UNDERIVABLE,
    PassThroughCache,
    PlanDescriptorMismatch,
    RegionOutOfBoundsError,
    ScoreReport,
    SimulatedInterrupt,
    SolverIdentity,
    SolverSConfig,
    SubnormalDomainError,
    TraversalPlan,
    UnrollOutput,
    agreement_coverage_curve,
    build_edge_lookup,
    combined_confidence,
    consistency_guard,
    covering_chunks,
    generate_staircase_path,
    identity,
    intensity_valley_edges,
    intensity_valley_edges_depth_weighted,
    local_plane_flatness,
    normal_field_consistency,
    opposing_normal_funnel_score,
    parabolic_valley_refinement,
    parabolic_valley_refinement_eager,
    parse_wrap_labels,
    path_integrate,
    plan_descriptor,
    plan_revisit_traversal,
    quantize_field,
    run_pipeline,
    run_pipeline_chunked,
    score_constraints,
    solve,
    synthesize_constraints,
    traverse,
)
from unroll_skeleton import cpa as cpa_mod
from unroll_skeleton import solver_s as solver_s_mod
from unroll_skeleton import surface_coherence as sc_mod


# ===========================================================================
# 1. unroll_skeleton: contract & traversal
# ===========================================================================


def test_contract_types_and_validations():
    assert hasattr(unroll_skeleton, "solve")
    assert hasattr(continuation, "trace_column")
    assert hasattr(geometry_qa, "uv_injectivity")

    w = np.zeros((2, 3), dtype=np.float64)
    m = np.array([[True, False, False], [False, True, False]], dtype=bool)
    out = UnrollOutput(w=w, mask=m, diagnostics={"ok": True})
    assert pytest.approx(out.abstention_rate) == 2.0 / 6.0

    empty_out = UnrollOutput(
        w=np.zeros((0,), dtype=np.float64), mask=np.zeros((0,), dtype=bool)
    )
    assert empty_out.abstention_rate == 0.0

    with pytest.raises(ValueError, match="shape"):
        UnrollOutput(w=np.zeros((2, 2)), mask=np.zeros((2, 3), dtype=bool))
    with pytest.raises(ValueError, match="boolean"):
        UnrollOutput(w=np.zeros((2, 2)), mask=np.zeros((2, 2), dtype=np.int32))

    c_abs = Constraint("absolute_winding", ((1, 2, 3),), "col-0", offset=4)
    assert c_abs.offset == 4
    c_same = Constraint("same_winding", ((0, 0), (0, 1)), "col-0")
    assert c_same.offset == 0
    c_rel = Constraint("relative_winding", ((0, 0), (1, 0)), "col-0", offset=-1)
    assert c_rel.offset == -1

    with pytest.raises(ValueError, match="point"):
        Constraint("absolute_winding", ((0, 0), (0, 1)), "col-0")
    with pytest.raises(ValueError, match="point"):
        Constraint("same_winding", ((0, 0),), "col-0")
    with pytest.raises(ValueError, match="offset"):
        Constraint("same_winding", ((0, 0), (0, 1)), "col-0", offset=2)

    sid = SolverIdentity("s", "abc123", 7, ("k1",))
    assert sid.as_string() == "s@abc123/seed=7"

    pt = CPAPoint(0.5, 1.0, 2, 0, 2, 4)
    gr = GuardResult(0.0, -1, "src", False, 10)
    rep = ScoreReport(
        curve=(pt,), guard=gr, solver_identity=sid.as_string(), abstention_rate=0.25
    )
    assert rep.exploratory is True


def test_traversal_planning_and_journal_resumability(tmp_path: Path):
    shim = SimpleNamespace(shape=(10, 12, 8), chunks=(4, 4, 4))
    cov = covering_chunks(shim, (1, 4, 0), (5, 4, 8))
    assert cov == [(0, 1, 0), (0, 1, 1), (1, 1, 0), (1, 1, 1)]
    assert covering_chunks(shim, (2, 2, 2), (0, 3, 3)) == []

    with pytest.raises(ValueError):
        covering_chunks(SimpleNamespace(shape=(10, 10), chunks=(4, 4, 4)), (0, 0, 0), (1, 1, 1))
    with pytest.raises(ValueError):
        covering_chunks(SimpleNamespace(shape=(10, 10, 10), chunks=(4, 0, 4)), (0, 0, 0), (1, 1, 1))
    with pytest.raises(ValueError):
        covering_chunks(shim, (0, 0), (1, 1, 1))
    with pytest.raises(RegionOutOfBoundsError):
        covering_chunks(shim, (-1, 0, 0), (2, 2, 2))
    with pytest.raises(RegionOutOfBoundsError):
        covering_chunks(shim, (8, 0, 0), (4, 2, 2))

    with pytest.raises(ValueError, match="n_passes"):
        plan_revisit_traversal((8, 8, 8), (4, 4, 4), ((0, 0, 0), (4, 4, 4)), n_passes=0, seed=0)

    with pytest.raises(ValueError, match="same length"):
        TraversalPlan(
            arr_shape=(4, 4, 4),
            chunk_shape=(4, 4, 4),
            region=((0, 0, 0), (4, 4, 4)),
            chunk_grid=(1, 1, 1),
            region_chunks=((0, 0, 0),),
            coords=((0, 0, 0),),
            pass_indices=(),
            n_passes=1,
            seed=0,
        )

    empty_plan = plan_revisit_traversal(
        (8, 8, 8), (4, 4, 4), ((0, 0, 0), (0, 4, 4)), n_passes=2, seed=1
    )
    assert empty_plan.revisit_ratio == 0.0
    assert empty_plan.total_visits == 0

    plan = plan_revisit_traversal(
        (8, 8, 8), (4, 4, 4), ((0, 0, 0), (8, 8, 4)), n_passes=3, seed=42
    )
    assert plan.distinct_chunks == 4
    assert plan.total_visits == 12
    assert plan.revisit_ratio == 3.0
    assert plan_descriptor(plan)["n_passes"] == 3

    jpath = tmp_path / "visits.journal"
    seen_chunks = []
    cache1 = PassThroughCache()
    with CheckpointJournal(jpath) as journal1:
        assert journal1.descriptor is None
        with pytest.raises(SimulatedInterrupt):
            traverse(
                plan,
                cache1,
                "arr",
                journal1,
                on_chunk=lambda ck, res: seen_chunks.append((ck, res)),
                stop_after=5,
                stats_snapshot_fn=lambda: {"calls_before_crash": cache1.call_count},
            )
        assert journal1.descriptor is not None
        assert journal1.last_stats_snapshot() == {"calls_before_crash": 5}
        # Duplicate mark_done is a no-op
        journal1.mark_done(plan.visits[0])

    # Inject corrupt/partial lines and stray tags to verify crash-safe reload
    with open(jpath, "ab") as fh:
        fh.write(b"\n")
        fh.write(b"V,bad,line\n")
        fh.write(b"V,0,a,b,c,123\n")
        fh.write(b"V,0,0,0,0,999999\n")
        fh.write(b"H,onlytwo\n")
        fh.write(b"H,payload,notint\n")
        fh.write(b"H,payload,12345\n")
        # Valid CRC over invalid base64
        import zlib
        bad_b64 = b"***not_base64***"
        fh.write(f"S,{bad_b64.decode()},{zlib.crc32(bad_b64)}\n".encode("ascii"))
        # Duplicate header ignored
        fh.write(b"X,unknown,tag\n")
        fh.write(b"V,1,0,0")  # truncated trailing fragment without newline

    cache2 = PassThroughCache(fetch_fn=lambda arr, cz, cy, cx: f"{arr}:{cz},{cy},{cx}")
    with CheckpointJournal.resume_from(jpath) as journal2:
        assert len(journal2.completed()) == 5
        assert journal2.last_stats_snapshot() == {"calls_before_crash": 5}

        other_plan = plan_revisit_traversal(
            (8, 8, 8), (4, 4, 4), ((0, 0, 0), (8, 8, 4)), n_passes=2, seed=42
        )
        with pytest.raises(PlanDescriptorMismatch):
            traverse(other_plan, cache2, "arr", journal2)

        stats2 = traverse(plan, cache2, "arr", journal2)
        assert stats2.total_visits == 12
        assert stats2.skipped_due_to_journal == 5
        assert stats2.cache_calls == 7
        assert cache1.call_count + cache2.call_count == 12


# ===========================================================================
# 2. unroll_skeleton: solver_s, cpa, edge_classifier, surface_coherence, composite
# ===========================================================================


def _synthetic_layered_volume(shape=(10, 14, 14)) -> tuple[np.ndarray, np.ndarray]:
    zz, yy, xx = np.meshgrid(
        *[np.arange(s, dtype=np.float64) for s in shape], indexing="ij"
    )
    r = np.hypot(yy - (shape[1] - 1) / 2.0, xx - (shape[2] - 1) / 2.0)
    vol = 0.5 + 0.5 * np.cos(2.0 * np.pi * r / 4.2)
    truth = np.floor(r / 4.2).astype(np.int64)
    return vol, truth


def test_solver_s_and_kernels(monkeypatch):
    # Half-to-even rounding
    q = quantize_field(np.array([-1.5, -0.5, 0.5, 1.5, 2.5]))
    np.testing.assert_array_equal(q, np.array([-2, 0, 0, 2, 2]))

    # build_axis_edges thin axis & periodic axis
    ia0, ib0, ca0, cb0, wrap0 = solver_s_mod.build_axis_edges((1, 3, 3), 0, periodic=True)
    assert len(ia0) == 0 and ca0.shape == (0, 3) and len(wrap0) == 0
    iap, ibp, cap, cbp, wrapp = solver_s_mod.build_axis_edges((3, 4), 1, periodic=True)
    assert int(wrapp.sum()) == 3
    assert len(iap) == 12

    # Constant volume -> 0 oriented points -> 100% distance abstention
    const_vol = np.ones((6, 6, 6), dtype=np.float64)
    pts_c, nrm_c, conf_c, aw_c = solver_s_mod.extract_oriented_points(const_vol)
    assert len(pts_c) == 0
    out_const = solve(const_vol, SolverSConfig(abstain_by_distance=True))
    assert out_const.abstention_rate == 1.0

    # Thin-axis (< 3) volume with negative-mean spike where no ridge > mean
    thin_vol = np.zeros((2, 2, 2), dtype=np.float64)
    thin_vol[0, 0, 0] = 1.0
    pts_t, _, _, _ = solver_s_mod.extract_oriented_points(thin_vol)
    assert len(pts_t) == 0

    # Layered synthetic volume: chunked vs unchunked bit-exactness
    vol, _truth = _synthetic_layered_volume((8, 12, 12))
    cfg = SolverSConfig(
        periodic_axes=(0,),
        abstain_by_distance=True,
        max_evidence_distance=3.5,
        abstain_by_ambiguity=True,
        ambiguity_threshold=0.35,
    )
    out_chunked = solve(vol, cfg, voxel_chunk=64)
    out_unchunked = solve(vol, cfg, voxel_chunk=None)
    np.testing.assert_array_equal(out_chunked.w, out_unchunked.w)
    np.testing.assert_array_equal(out_chunked.mask, out_unchunked.mask)
    assert identity(cfg).seed == cfg.seed

    # Explicit truncation_radius, custom points, embed_points, use_unsigned_gwn, anchor_mask
    cfg_exp = SolverSConfig(truncation_radius=6.0)
    assert solver_s_mod._resolve_truncation_radius(cfg_exp, vol.shape) == 6.0

    grids = np.meshgrid(
        *[np.arange(s, dtype=np.float64) for s in (6, 6)], indexing="ij"
    )
    emb = np.stack(grids, axis=-1)
    v2d = 0.5 + 0.5 * np.cos(2.0 * np.pi * grids[1] / 3.0)
    pts2, nrm2, _, _ = solver_s_mod.extract_oriented_points(
        v2d, periodic_axes=(1,), embed_points=emb
    )
    assert len(pts2) > 0

    # Explicit points including exact voxel center (dist_sq == 0) & out-of-range chunk
    custom_pts = np.array([[0.0, 0.0], [2.5, 2.5]], dtype=np.float64)
    custom_nrm = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
    anchor = np.zeros((6, 6), dtype=bool)
    anchor[0, 0] = True
    res_pipe = run_pipeline(
        v2d,
        periodic_axes=(1,),
        anchor_mask=anchor,
        points=custom_pts,
        normals=custom_nrm,
        use_unsigned_gwn=True,
        embed_points=emb,
        embed_normals=custom_nrm,
    )
    assert res_pipe["w"].shape == (6, 6)
    res_pipe2 = run_pipeline_chunked(
        v2d,
        periodic_axes=(1,),
        points=custom_pts,
        normals=custom_nrm,
        truncation_radius=None,
        voxel_chunk=10,
    )
    assert res_pipe2["rounded"].shape == (6, 6)

    # Empty chunk query radius in gwn_field & connected_instances edge cases
    gwn_zero, _ = solver_s_mod.gwn_field(
        np.array([[100.0, 100.0]]),
        np.array([[1.0, 0.0]]),
        np.array([1.0]),
        (3, 3),
        truncation_radius=0.5,
        voxel_chunk=4,
    )
    assert np.all(gwn_zero == 0.0)
    gwn_self, _ = solver_s_mod.gwn_field(
        np.array([[0.0, 0.0]]),
        np.array([[1.0, 0.0]]),
        np.array([1.0]),
        (2, 2),
        truncation_radius=0.1,
        voxel_chunk=1,
    )
    assert np.all(gwn_self == 0.0)

    assert solver_s_mod.connected_instances(
        np.zeros((0,), dtype=np.int64), []
    ).shape == (0,)
    inst_isolated = solver_s_mod.connected_instances(
        np.array([0, 1], dtype=np.int64),
        [(np.array([0]), np.array([1]), np.array([True]))],
    )
    assert inst_isolated.shape == (2,)

    # NaN refusal & CG failure full-volume abstention
    bad_vol = vol.copy()
    bad_vol[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN/Inf"):
        solve(bad_vol, cfg)

    monkeypatch.setattr(
        solver_s_mod,
        "run_pipeline_chunked",
        lambda *a, **kw: {
            "w": np.zeros((3, 3), dtype=np.float64),
            "rounded": np.zeros((3, 3), dtype=np.int64),
            "points": np.zeros((0, 2), dtype=np.float64),
            "cg_converged": False,
            "cg_info": 10,
            "n_points": 0,
            "n_crossing_edges": 0,
            "n_edges": 12,
            "non_crossing_violations": 0,
        },
    )
    out_fail = solve(np.ones((3, 3)), SolverSConfig(abstain_on_cg_failure=True))
    assert out_fail.abstention_rate == 1.0


def test_cpa_scoring_curves_and_consistency_guard():
    truth = np.array(
        [[[0, 0, 1, 2], [0, 1, 1, 2]], [[0, 0, 1, 3], [0, 1, 2, 3]]],
        dtype=np.int64,
    )
    cons = synthesize_constraints(
        truth, n_collections=3, points_per_collection=2, seed=11
    )
    assert len(cons) == 18

    with pytest.raises(ValueError):
        synthesize_constraints(truth, n_collections=0, points_per_collection=1, seed=0)
    with pytest.raises(ValueError):
        synthesize_constraints(truth, n_collections=1, points_per_collection=0, seed=0)
    with pytest.raises(ValueError):
        synthesize_constraints(
            truth, n_collections=1, points_per_collection=1, seed=0, kinds=("bad",)  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match=">= 2 voxels"):
        synthesize_constraints(
            np.array([0, 1, 2]), n_collections=1, points_per_collection=1, seed=0
        )
    with pytest.raises(ValueError, match="< 2 distinct"):
        synthesize_constraints(
            np.zeros((2, 2), dtype=int),
            n_collections=1,
            points_per_collection=1,
            seed=0,
        )

    # parse_wrap_labels round-trip and validation
    records = [
        {"cid": "g1", "p": [0, 0, 0], "wind_a": 0},
        {"cid": "g1", "p": [0, 0, 0], "wind_a": 0},  # duplicate point skipped
        {"cid": "g1", "p": [0, 0, 1], "wind_a": 0},
        {"cid": "g1", "p": [0, 0, 2], "wind_a": 1},
    ]
    parsed = parse_wrap_labels({"records": records}, collection_key="cid")
    assert len(parsed) == 5

    with pytest.raises(ValueError):
        parse_wrap_labels({"a": [], "b": []}, collection_key="cid")
    with pytest.raises(TypeError):
        parse_wrap_labels(123, collection_key="cid")
    with pytest.raises(KeyError):
        parse_wrap_labels([{"p": [0, 0], "wind_a": 0}], collection_key="cid")
    with pytest.raises(KeyError):
        parse_wrap_labels([{"cid": 1, "wind_a": 0}], collection_key="cid")
    with pytest.raises(KeyError):
        parse_wrap_labels([{"cid": 1, "p": [0, 0]}], collection_key="cid")

    # Perfect unroll output (with NaN safely masked under M at one unused or masked voxel)
    mask = np.zeros(truth.shape, dtype=bool)
    mask[1, 1, 3] = True
    w = truth.astype(np.float64) + 0.1
    w[1, 1, 3] = np.nan
    uo = UnrollOutput(w=w, mask=mask)

    verdicts = score_constraints(uo, cons)
    assert all(v.verdict in ("satisfied", "abstained") for v in verdicts)
    parsed_verdicts = score_constraints(uo, parsed)
    assert all(v.verdict == "satisfied" for v in parsed_verdicts)

    # Violated branch + curve + out-of-range grid refusal + non-finite unmasked refusal
    uo_bad = UnrollOutput(w=np.zeros(truth.shape, dtype=np.float64), mask=np.zeros(truth.shape, dtype=bool))
    v_bad = score_constraints(uo_bad, cons)
    assert any(v.verdict == "violated" for v in v_bad)

    curve = agreement_coverage_curve(uo, cons, coverage_grid=(0.0, 0.5, 1.0))
    assert np.isnan(curve[0].agreement)
    assert curve[-1].agreement == 1.0

    empty_curve = agreement_coverage_curve(uo, (), coverage_grid=(0.0, 1.0))
    assert np.isnan(empty_curve[0].coverage)

    with pytest.raises(ValueError, match="coverage_grid"):
        agreement_coverage_curve(uo, cons, coverage_grid=(-0.1,))

    with pytest.raises(ValueError, match="non-finite"):
        score_constraints(
            UnrollOutput(w=w, mask=np.zeros(truth.shape, dtype=bool)), cons
        )

    # consistency_guard: 2-D col_periodic sensitivity, 3-D, and error paths
    w2d = np.array([[0.0, 1.0, 3.0], [0.0, 1.0, 3.0]], dtype=np.float64)
    m2d = np.zeros((2, 3), dtype=bool)
    uo2d = UnrollOutput(w=w2d, mask=m2d)
    g_nonper = consistency_guard(uo2d, col_periodic=False, periodic_axes=())
    g_per = consistency_guard(uo2d, col_periodic=True, periodic_axes=(1,))
    assert g_nonper.col_periodic is False
    assert g_per.col_periodic is True
    assert g_per.winding_jump_fraction > g_nonper.winding_jump_fraction
    assert g_per.non_crossing_violations == NON_CROSSING_UNDERIVABLE

    g_3d = consistency_guard(uo, col_periodic=True, periodic_axes=(2,))
    assert g_3d.col_periodic is None
    assert g_3d.evaluated_voxels == truth.size - 1

    # Thin/all-masked 2D & 3D & invalid ndim checks
    all_masked_2d = UnrollOutput(w=np.zeros((1, 1)), mask=np.ones((1, 1), dtype=bool))
    assert consistency_guard(all_masked_2d, col_periodic=True, periodic_axes=()).winding_jump_fraction == 0.0
    all_masked_3d = UnrollOutput(w=np.zeros((1, 2, 2)), mask=np.ones((1, 2, 2), dtype=bool))
    assert consistency_guard(all_masked_3d, col_periodic=False, periodic_axes=()).winding_jump_fraction == 0.0

    with pytest.raises(ValueError):
        cpa_mod.winding_jump_pair_stats(np.zeros((2, 2, 2), dtype=np.int64))
    with pytest.raises(ValueError):
        cpa_mod.compute_wjf_3d(np.zeros((2, 2), dtype=np.int64))
    with pytest.raises(ValueError, match="ndim"):
        consistency_guard(
            UnrollOutput(w=np.zeros((4,)), mask=np.zeros((4,), dtype=bool)),
            col_periodic=False,
            periodic_axes=(),
        )


def test_edge_classifier_surface_coherence_and_composite():
    assert issubclass(SubnormalDomainError, ValueError)

    # 1-D valley profile extruded to 2-D: [3, 1, 2, 4, 0.5, 3]
    line = np.array([3.0, 1.0, 2.0, 4.0, 0.5, 3.0], dtype=np.float64)
    vol2 = np.tile(line, (2, 1))
    hc, conf = intensity_valley_edges(vol2, vol2.shape, periodic_axes=(1,))
    assert hc.dtype == np.bool_ and conf.dtype == np.float64
    assert int(hc.sum()) >= 4

    hc_dw, conf_dw = intensity_valley_edges_depth_weighted(vol2, vol2.shape)
    assert hc_dw.shape == conf_dw.shape
    assert float(conf_dw.max()) == pytest.approx(1.0)

    # Thin size=1 axis & flat volume & 0-D volume
    thin = np.ones((1, 3), dtype=np.float64)
    hc_t, _ = intensity_valley_edges(thin, thin.shape)
    assert len(hc_t) == 2
    hc_tdw, conf_tdw = intensity_valley_edges_depth_weighted(thin, thin.shape)
    assert np.all(conf_tdw == 0.0) and len(hc_tdw) == 2

    v0 = np.array(1.0, dtype=np.float64)
    assert len(intensity_valley_edges(v0, ())[0]) == 0
    assert len(intensity_valley_edges_depth_weighted(v0, ())[0]) == 0
    assert len(parabolic_valley_refinement(v0, ())[0]) == 0

    hc_p, off_p, dep_p = parabolic_valley_refinement(vol2, vol2.shape, impl="auto")
    hc_f, off_f, dep_f = parabolic_valley_refinement(vol2, vol2.shape, impl="fused")
    hc_e, off_e, dep_e = parabolic_valley_refinement_eager(vol2, vol2.shape)
    np.testing.assert_array_equal(hc_p, hc_e)
    np.testing.assert_array_equal(off_p, off_f)
    np.testing.assert_array_equal(dep_p, dep_e)
    assert np.all((off_p >= -0.5) & (off_p <= 0.5))
    assert np.any(dep_p > 0.0)

    # Thin axis < 3 in parabolic refinement
    hc_s, _, _ = parabolic_valley_refinement(np.ones((2, 2)), (2, 2), impl="eager")
    assert not np.any(hc_s)

    with pytest.raises(NotImplementedError):
        intensity_valley_edges_depth_weighted(vol2, vol2.shape, periodic_axes=(1,))
    with pytest.raises(ValueError, match="NaN/Inf"):
        intensity_valley_edges(np.array([1.0, np.nan]), (2,))
    with pytest.raises(ValueError, match="grid_shape"):
        intensity_valley_edges(vol2, (3, 3))
    with pytest.raises(ValueError, match="impl"):
        parabolic_valley_refinement(vol2, vol2.shape, impl="unknown")

    # Negative grid_shape dimension error via mismatched object check
    with pytest.raises(ValueError):
        parabolic_valley_refinement_eager(np.zeros((0,)), (-1,))

    # surface_coherence
    yy, xx = np.meshgrid(np.linspace(0, 4, 5), np.linspace(0, 4, 5), indexing="ij")
    pts_plane1 = np.column_stack([np.full(25, 1.0), yy.ravel(), xx.ravel()])
    nrm_plane1 = np.tile(np.array([[1.0, 0.0, 0.0]]), (25, 1))
    pts_plane2 = np.column_stack([np.full(25, 3.0), yy.ravel(), xx.ravel()])
    nrm_plane2 = np.tile(np.array([[-1.0, 0.0, 0.0]]), (25, 1))
    pts_all = np.vstack([pts_plane1, pts_plane2])
    nrm_all = np.vstack([nrm_plane1, nrm_plane2])

    mids = np.array([[2.0, 2.0, 2.0], [0.2, 2.0, 2.0]], dtype=np.float64)
    axes_e = np.array([0, 0], dtype=np.int64)
    nfc = normal_field_consistency(pts_all, nrm_all, mids, k=8)
    assert nfc.shape == (2,)
    assert normal_field_consistency(pts_all, nrm_all, mids, k=1).shape == (2,)
    flat = local_plane_flatness(pts_all, mids, k=8)
    assert flat.shape == (2,) and flat[1] < 0.01
    funnel, valid = opposing_normal_funnel_score(pts_all, nrm_all, mids, axes_e, k=16)
    assert bool(valid[0]) is True and funnel[0] > 0.5
    assert bool(valid[1]) is False and funnel[1] == 0.0

    comb = combined_confidence(
        pts_all, nrm_all, np.array([0.8, 0.2]), mids, axes_e, k=16
    )
    assert comb.shape == (2,) and np.all((comb >= 0.0) & (comb <= 1.0))

    empty_mids = np.zeros((0, 3), dtype=np.float64)
    comb_empty = combined_confidence(
        pts_all, nrm_all, np.zeros(0), empty_mids, np.zeros(0, dtype=np.int64), k=4
    )
    assert comb_empty.shape == (0,)

    with pytest.raises(ValueError, match="k must"):
        normal_field_consistency(pts_all, nrm_all, mids, k=0)
    with pytest.raises(IndexError):
        sc_mod._gather_rows(pts_all, np.array([999]))
    with pytest.raises(IndexError):
        sc_mod._gather_rows(pts_all, np.array([True]))  # wrong boolean mask length

    # winding_gradient_composite: exact discrete gradient path independence
    grid_shape = (4, 5, 6)
    phi = np.arange(int(np.prod(grid_shape)), dtype=np.float64).reshape(grid_shape) * 0.25
    ia_list, ib_list = [], []
    for ax in range(3):
        ia, ib, _, _, _ = solver_s_mod.build_axis_edges(grid_shape, ax, periodic=False)
        ia_list.append(ia)
        ib_list.append(ib)
    all_ia = np.concatenate(ia_list)
    all_ib = np.concatenate(ib_list)
    # Mix edge direction on first edge to exercise reverse canonical sign (`a > b`)
    ia_mixed = all_ia.copy()
    ib_mixed = all_ib.copy()
    ia_mixed[0], ib_mixed[0] = ib_mixed[0], ia_mixed[0]
    comp = phi.ravel()[ib_mixed] - phi.ravel()[ia_mixed]

    lookup = build_edge_lookup(ia_mixed, ib_mixed)
    p_012 = generate_staircase_path((0, 0, 0), (3, 4, 5), grid_shape, axis_order=(0, 1, 2))
    p_210 = generate_staircase_path((3, 4, 5), (0, 0, 0), grid_shape)
    int_fwd = path_integrate(comp, lookup, p_012)
    int_rev = path_integrate(comp, lookup, p_210)
    expected_diff = float(phi[3, 4, 5] - phi[0, 0, 0])
    assert int_fwd == pytest.approx(expected_diff)
    assert int_rev == pytest.approx(-expected_diff)
    assert path_integrate(comp, lookup, [0]) == 0.0
    assert generate_staircase_path((), (), ()) == [0]

    with pytest.raises(ValueError, match="shape"):
        build_edge_lookup(np.array([0, 1]), np.array([1]))
    with pytest.raises(ValueError, match="permutation"):
        generate_staircase_path((0, 0), (1, 1), (3, 3), axis_order=(0, 0))
    with pytest.raises(ValueError, match="match"):
        generate_staircase_path((0,), (1, 1), (3, 3))
    with pytest.raises(KeyError):
        path_integrate(comp, lookup, [0, int(np.prod(grid_shape)) - 1])


# ===========================================================================
# 3. continuation: finite_columns, physical_dyad, harmonic_gap, trace_continuation
# ===========================================================================


def test_finite_columns_and_physical_dyad(monkeypatch):
    # orient_column_normal 1-D and batched 2-D
    vec, ok = orient_column_normal(np.array([-2.0, 0.0, 0.0]))
    assert ok is True and vec == (1.0, 0.0, 0.0)
    vec2, ok2 = orient_column_normal(np.array([-1.0, 0.0, 0.0]), np.array([-1.0, 0.0, 0.0]))
    assert ok2 is True and vec2 == (-1.0, 0.0, 0.0)
    _, ok_orth = orient_column_normal(np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0]))
    assert ok_orth is False
    _, ok_zero = orient_column_normal(np.zeros(3))
    assert ok_zero is False

    b_vecs, b_ok = orient_column_normal(
        np.array([[-3.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
    )
    assert list(b_ok) == [True, False] and float(b_vecs[0][0]) == 1.0

    # Full 160-step column pass
    field = np.zeros((170, 6, 6, 3), dtype=np.float64)
    field[..., 0] = 1.0
    sup = np.ones((170, 6, 6), dtype=bool)
    tr_ok = trace_column(field, (2.0, 2.5, 2.5), support=sup)
    assert tr_ok.passes_original_style_gate is True
    assert tr_ok.positions_zyx.shape == (STEPS + 1, 3)

    # admit_cube
    with pytest.raises(ValueError, match="256"):
        admit_cube([tr_ok])
    tr_fail = ColumnTrace(
        np.empty((0, 3)), np.empty((0, 3)), "absent_support", 0, None
    )
    assert admit_cube([tr_ok] * ADMIT_MIN + [tr_fail] * (COLUMNS - ADMIT_MIN)) is True
    assert admit_cube([tr_ok] * (ADMIT_MIN - 1) + [tr_fail] * (COLUMNS - ADMIT_MIN + 1)) is False

    # Input validation & stop reasons on trace_column
    with pytest.raises(ValueError, match="principal field"):
        trace_column(np.zeros((4, 4, 4)), (1, 1, 1))
    with pytest.raises(ValueError, match="support mask"):
        trace_column(field, (1, 1, 1), support=np.ones((4, 4, 4), dtype=int))
    with pytest.raises(ValueError, match="seed"):
        trace_column(field, (1, 1))

    assert trace_column(field, (-1.0, 2.0, 2.0)).stop_reason == "seed_outside_volume"
    assert trace_column(field, (168.5, 2.0, 2.0)).stop_reason == "step_outside_volume"

    sup_hole = sup.copy()
    sup_hole[2, 2, 2] = False
    assert trace_column(field, (2.0, 2.0, 2.0), support=sup_hole).stop_reason == "absent_support"
    sup_mid = sup.copy()
    sup_mid[5, :, :] = False
    tr_mid = trace_column(field, (2.0, 2.5, 2.5), support=sup_mid)
    assert tr_mid.stop_reason == "absent_support" and tr_mid.stop_step == 2

    # Invalid direction at seed, degenerate top eigenspace, >60 degree turn, orthogonal stop
    f_zero = field.copy()
    f_zero[2, 2, 2] = 0.0
    assert trace_column(f_zero, (2.0, 2.0, 2.0)).stop_reason == "invalid_direction"

    f_deg = np.zeros((10, 4, 4, 3), dtype=np.float64)
    f_deg[:, :, 0, :] = [1.0, 0.0, 0.0]
    f_deg[:, :, 1, :] = [0.0, 1.0, 0.0]
    assert trace_column(f_deg, (2.0, 1.0, 0.5)).stop_reason == "degenerate_top_eigenspace"

    # Sharp > 60 deg bend (cos ~ 0.3 -> ~72.5 deg)
    f_turn = np.zeros((30, 30, 6, 3), dtype=np.float64)
    f_turn[:5, :, :, :] = [1.0, 0.0, 0.0]
    f_turn[5:, :, :, :] = [0.3, 0.953939, 0.0]
    tr_turn = trace_column(f_turn, (2.0, 2.0, 2.0))
    assert tr_turn.first_turn_gt60 is not None
    assert tr_turn.passes_original_style_gate is False

    # Exact 90 deg flip -> orient_column_normal returns usable=False -> invalid_direction
    f_orth = np.zeros((20, 20, 6, 3), dtype=np.float64)
    f_orth[:5, :, :, :] = [1.0, 0.0, 0.0]
    f_orth[5:, :, :, :] = [0.0, 1.0, 0.0]
    tr_orth = trace_column(f_orth, (2.0, 2.0, 2.0))
    assert tr_orth.stop_reason == "invalid_direction" and tr_orth.stop_step is not None

    # zero_step guard via monkeypatched orient_column_normal
    with monkeypatch.context() as mp:
        mp.setattr(
            continuation.finite_columns,
            "orient_column_normal",
            lambda axis, prev=None, **kw: ((0.0, 0.0, 0.0), True),
        )
        tr_z = trace_column(field, (2.0, 2.0, 2.0))
        assert tr_z.stop_reason == "zero_step" and tr_z.stop_step == 0

    # physical_dyad vectorized scan & refine_principal_axis
    mat = np.array([[[2.0, 0.1, 0.0], [0.1, 1.0, 0.0], [0.0, 0.0, 0.5]]], dtype=np.float64)
    vals, vecs = np.linalg.eigh(mat)
    # Perturb top eigenvector slightly to exercise improvement branch in refine_principal_axis
    perturbed = vecs[:, :, -1].copy()
    perturbed[0] = perturbed[0] + np.array([0.0, 0.05, 0.02])
    perturbed /= np.linalg.norm(perturbed, axis=-1, keepdims=True)
    refined = refine_principal_axis(mat, vals, perturbed)
    assert np.allclose(np.abs(np.sum(refined * vecs[:, :, -1], axis=-1)), 1.0, atol=1e-10)

    scanner = make_finite_dyad_scan(steps=STEPS)
    empty_scan = scanner(field, None, np.zeros((0, 3), dtype=np.float64))
    assert empty_scan["positions_zyx"].shape == (0, STEPS + 1, 3)

    seeds = np.array(
        [
            [2.0, 3.5, 3.5],    # complete (away from sup_hole[2, 2, 2])
            [-1.0, 2.0, 2.0],   # seed_outside
            [168.5, 2.0, 2.0],  # step_outside
            [2.0, 2.0, 2.0],    # absent_support under sup_hole
        ],
        dtype=np.float64,
    )
    batch = scanner(field, sup_hole, seeds)
    assert bool(batch["passes_original_style_gate"][0]) is True
    assert STOP_REASONS[int(batch["stop_reason"][1])] == "seed_outside_volume"
    assert STOP_REASONS[int(batch["stop_reason"][2])] == "step_outside_volume"
    assert STOP_REASONS[int(batch["stop_reason"][3])] == "absent_support"

    batch_turn = finite_dyad_scan(f_turn, None, np.array([[2.0, 2.0, 2.0]]), steps=12)
    assert int(batch_turn["first_turn_gt60"][0]) >= 1

    with pytest.raises(ValueError):
        finite_dyad_scan(np.zeros((3, 3, 3)), None, np.zeros((1, 3)))
    with pytest.raises(ValueError):
        finite_dyad_scan(field, np.ones((2, 2, 2), dtype=bool), np.zeros((1, 3)))
    with pytest.raises(ValueError):
        finite_dyad_scan(field, None, np.zeros((3,)))


def test_harmonic_gap_and_trace_continuation(tmp_path: Path, monkeypatch):
    # Synthetic CT slab with horizontal papyrus layers (strong y gradient) and a constant corner
    zz, yy, xx = np.meshgrid(
        np.arange(10, dtype=np.float64),
        np.arange(12, dtype=np.float64),
        np.arange(12, dtype=np.float64),
        indexing="ij",
    )
    ct = np.cos(2.0 * np.pi * yy / 4.0)
    normals, tied_count = normal_axes(ct, window=(slice(1, 7), slice(1, 11), slice(1, 11)))
    assert normals.shape == (6, 10, 10, 3)
    assert isinstance(tied_count, int)
    _, tied_const = normal_axes(np.zeros((6, 6, 6)))
    assert tied_const == 216

    for arm in ARMS:
        w = edge_weights(normals, arm=arm)
        assert len(w) == 3
    with pytest.raises(ValueError, match="arm"):
        edge_weights(normals, arm="bad_arm")

    stencil = Stencil.from_weights(edge_weights(normals, arm="anisotropic"))
    # Interior has 6-2 = 4 hidden z-planes of shape (10, 10)
    faces = np.zeros((2, 10, 10), dtype=bool)
    faces[0, 3:6, 2:8] = True
    faces[1, 4:7, 2:8] = True

    scores, info = harmonic_gap.solve(stencil, faces, backend="cpu")
    assert scores.shape == (4, 10, 10)
    assert float(info["residual_max_abs"]) <= harmonic_gap.TOLERANCE

    # Zero rhs early return & cpu_correction zero-denom guard
    zero_vals, zero_iters = cpu_correction(stencil, np.zeros_like(stencil.diagonal))
    assert zero_iters == 0 and np.all(zero_vals == 0.0)

    zero_edge_stencil = Stencil(
        diagonal=np.ones((2, 2, 2)),
        edges=(np.zeros((1, 2, 2)), np.zeros((2, 1, 2)), np.zeros((2, 2, 1))),
        face_edges=(np.ones((2, 2)), np.ones((2, 2))),
    )
    zero_edge_stencil_zero_apply = dataclasses.replace(zero_edge_stencil)
    monkeypatch.setattr(zero_edge_stencil_zero_apply, "apply", lambda v: np.zeros_like(v))
    _, it_denom = cpu_correction(zero_edge_stencil_zero_apply, np.ones((2, 2, 2)))
    assert it_denom == 0

    with pytest.raises(ValueError, match="cpu"):
        harmonic_gap.solve(stencil, faces, backend="gpu")
    with pytest.raises(ArithmeticError, match="did not converge"):
        harmonic_gap.solve(stencil, faces, backend="cpu", max_outer=1, max_inner=0)
    with monkeypatch.context() as mp:
        mp.setattr(
            harmonic_gap,
            "cpu_correction",
            lambda st, r, tol, **kw: (np.full_like(r, np.nan), 1),
        )
        with pytest.raises(ArithmeticError, match="Nonfinite"):
            harmonic_gap.solve(stencil, faces, backend="cpu")

    n_scores = nearest_scores(faces, hidden_planes=4)
    assert n_scores.shape == (4, 10, 10)
    with pytest.raises(ValueError, match="both boundary masks"):
        nearest_scores(np.zeros((2, 4, 4), dtype=bool), hidden_planes=2)

    quotas = area_quotas(faces, hidden_planes=4)
    assert quotas.shape == (4,)
    masks_f, cut_f = reconstruct(scores, quotas, reverse=False)
    masks_r, cut_r = reconstruct(scores, quotas, reverse=True)
    assert masks_f.shape == (4, 10, 10) and len(cut_f) == 4 and len(cut_r) == 4

    masks_z, cut_z = reconstruct(scores[:1], np.array([0]))
    assert not masks_z.any() and cut_z[0]["score"] is None
    with pytest.raises(ValueError):
        reconstruct(scores[:1], np.array([-1]))

    # distances & occupancy (including empty source and empty target planes)
    src_d = np.array(
        [[[False, False], [False, False]], [[True, False], [False, False]], [[True, False], [False, False]]]
    )
    tgt_d = np.array(
        [[[True, False], [False, False]], [[False, False], [False, False]], [[False, True], [False, False]]]
    )
    d_sum = distances(src_d, tgt_d)
    assert d_sum["empty_source_planes"] == 1
    assert d_sum["missing_count"] == 1
    assert d_sum["finite_count"] == 1

    truth_occ = np.zeros((4, 10, 10), dtype=np.int64)
    truth_occ[:, 3:6, 2:8] = 1
    truth_occ[:, 7:9, 2:8] = 2
    truth_occ[:, 0, 0] = 3
    occ = occupancy(masks_f, truth_occ, label=1, other=2)
    assert occ["recall"] > 0.5 and 0.0 <= occ["leakage"] <= 1.0

    # trace_continuation: synthetic stacked horizontal sheets (x, y, z)
    rr, cc = np.meshgrid(
        np.arange(16, dtype=np.float32), np.arange(16, dtype=np.float32), indexing="ij"
    )
    sheet_lo = np.stack([cc * 2.0 + 4.0, np.full_like(rr, 10.0), rr * 2.0 + 4.0], axis=-1)
    sheet_hi = np.stack([cc * 2.0 + 4.0, np.full_like(rr, 15.5), rr * 2.0 + 4.0], axis=-1)

    npy_path = tmp_path / "sheet_lo.npy"
    np.save(npy_path, sheet_lo)
    g_lo = Grid(npy_path, pitch=7.91, shape=(60, 60, 60), stride=(1, 1))
    g_hi = Grid(sheet_hi, pitch=7.91, shape=(60, 60, 60), stride=(1, 1))
    g_default_stride = Grid(np.tile(sheet_lo, (5, 1, 1)), pitch=7.91)
    assert len(g_default_stride.p) > 0
    g_empty = Grid(np.zeros((2, 2, 3), dtype=np.float32), stride=(1, 1))
    assert g_empty.tree is None

    with pytest.raises(ValueError):
        Grid(np.zeros((4, 4)), stride=(1, 1))
    with pytest.raises(ValueError):
        Grid(sheet_lo, pitch=0.0)
    with pytest.raises(ValueError):
        Grid(sheet_lo, stride=(0, 1))

    assert np.linalg.norm(g_lo.normal(0)) == pytest.approx(1.0)
    assert g_lo.connected(0, 5, span=20.0) is True
    assert g_lo.connected(0, len(g_lo.p) - 1, span=1.0) is False

    # Disconnected grid with invalid middle row/col so neither Manhattan route is ok
    broken_arr = sheet_lo.copy()
    broken_arr[5, :, 0] = -10.0
    broken_arr[:, 5, 0] = -10.0
    g_broken = Grid(broken_arr, stride=(1, 1))
    assert g_broken.connected(0, len(g_broken.p) - 1, span=100.0) is False

    grids = {"s0": g_lo, "s1": g_hi, "empty": g_empty}
    st = stack_at(g_lo.p[10], grids)
    assert len(st) == 2 and neighbors(st, "s0") is not None
    assert neighbors(st, "missing") is None
    assert neighbors(st, "s1") is None
    assert neighbors([(10.0, "a", 0), (10.1, "b", 1)], "a") is None
    assert neighbors([(9.9, "z", 0), (10.0, "a", 1), (15.0, "b", 2)], "a") is None
    assert neighbors([(10.0, "a", 0), (15.0, "b", 1), (15.1, "c", 2)], "a") is None

    assert group(1.0, 2.0) == "fused"
    assert group(4.0, 7.0) == "touching"
    assert group(10.0, 12.0) == "apart"
    assert group(2.0, 6.0) == "mixed"
    assert group(4.0, 20.0) is None

    assert match_one("empty", 0, grids, np.random.default_rng(0), Counter()) is None
    # Far upper sheet (gap_a > 16)
    sheet_far = np.stack([cc * 2.0 + 4.0, np.full_like(rr, 35.0), rr * 2.0 + 4.0], axis=-1)
    g_far = Grid(sheet_far, stride=(1, 1))
    assert match_one("s0", 0, {"s0": g_lo, "far": g_far}, np.random.default_rng(0), Counter()) is None
    # Tiny upper patch (no candidate with dist >= 16)
    rr_s, cc_s = np.meshgrid(
        np.arange(4, dtype=np.float32), np.arange(4, dtype=np.float32), indexing="ij"
    )
    sheet_tiny_hi = np.stack([cc_s * 2.0 + 4.0, np.full_like(rr_s, 15.0), rr_s * 2.0 + 4.0], axis=-1)
    sheet_tiny_lo = np.stack([cc_s * 2.0 + 4.0, np.full_like(rr_s, 10.0), rr_s * 2.0 + 4.0], axis=-1)
    g_tiny_hi = Grid(sheet_tiny_hi, stride=(1, 1))
    g_tiny_lo = Grid(sheet_tiny_lo, stride=(1, 1))
    assert match_one("s0", 0, {"s0": g_lo, "tiny": g_tiny_hi}, np.random.default_rng(0), Counter()) is None
    # Upper extends beyond lower so `again` at b has no lower stack partner (`again is None`)
    assert match_one("tlo", 0, {"tlo": g_tiny_lo, "hi": g_hi}, np.random.default_rng(0), Counter()) is None
    # Lower patch too small to hold same-distance `other` point (`possible` empty after |dist - length| <= 1)
    rr_m, cc_m = np.meshgrid(
        np.arange(6, dtype=np.float32), np.arange(16, dtype=np.float32), indexing="ij"
    )
    sheet_strip_lo = np.stack([cc_m * 2.0 + 4.0, np.full_like(rr_m, 10.0), rr_m * 1.0 + 4.0], axis=-1)
    sheet_strip_hi = np.stack([cc_m * 2.0 + 4.0, np.full_like(rr_m, 15.0), rr_m * 4.0 + 4.0], axis=-1)
    assert (
        match_one(
            "slo",
            0,
            {"slo": Grid(sheet_strip_lo, stride=(1, 1)), "shi": Grid(sheet_strip_hi, stride=(1, 1))},
            np.random.default_rng(1),
            Counter(),
        )
        is None
    )

    cohort = sample_cohort(
        {"s0": g_lo, "s1": g_hi}, seed=7, max_inspect=150, min_anchor_spacing=8.0, caps=CAP
    )
    assert cohort["site_count"] >= 1
    assert cohort["sites"][0]["stratum"] == "touching"


# ===========================================================================
# 4. geometry_qa: non_crossing, uv_injectivity, winding_integrality
# ===========================================================================


def test_non_crossing_and_winding_integrality():
    # non_crossing_inputs
    nc_single = non_crossing_inputs(np.array([[5, 6, 7]], dtype=np.int64))
    assert nc_single.absent is True
    assert nc_single.coverage is None
    assert nc_single.endpoint_args() == (None, None)

    nc_all_abs = non_crossing_inputs(np.full((2, 3), ABSENT, dtype=np.int64))
    assert nc_all_abs.absent is True
    assert nc_all_abs.coverage == 0.0

    surf = np.array([[10, 15, -1, 10], [20, 15, 20, 8]], dtype=np.int64)
    nc = non_crossing_inputs(surf, tolerance=0.0)
    assert nc.n_possible == 4
    assert nc.n_supported == 3
    assert nc.abstentions == 1
    assert nc.coverage == pytest.approx(0.75)
    np.testing.assert_array_equal(nc.residual, np.array([0, 1, 1], dtype=np.int8))
    assert nc.endpoint_args()[0] is not None

    with pytest.raises(NonCrossingError):
        non_crossing_inputs(np.zeros((2, 2, 2), dtype=np.int64))
    with pytest.raises(NonCrossingError):
        non_crossing_inputs(np.zeros((2, 2), dtype=np.float64))
    with pytest.raises(NonCrossingError):
        non_crossing_inputs(np.array([[1], [-2]], dtype=np.int64))
    with pytest.raises(NonCrossingError):
        non_crossing_inputs(surf, tolerance=-0.5)

    # winding_integrality_inputs
    wi_single = winding_integrality_inputs(
        np.array([[5, 6]], dtype=np.int64), np.zeros((1, 2, 20), dtype=np.float64)
    )
    assert wi_single.absent is True
    assert wi_single.coverage is None
    assert wi_single.endpoint_args() == (None, None)

    # Column 0: clean (10 -> 24, no trough inside [21..13] empty window or weak interior)
    # Column 1: skipped wrap (10 -> 40, strong trough at depth 25)
    # Column 2: inverted (20 -> 15, hi <= lo -> supported, 0 residual)
    # Column 3: absent (-1 -> 30 -> abstained)
    wi_surf = np.array([[10, 10, 20, -1], [20, 40, 15, 30]], dtype=np.int64)
    cost = np.zeros((2, 4, 50), dtype=np.float64)
    cost[:, :, 10] = -1.0
    cost[:, :, 20] = -1.0
    cost[:, :, 40] = -1.0
    cost[:, 1, 25] = -1.5  # hidden wrap stronger than chosen surfaces!
    wi = winding_integrality_inputs(wi_surf, cost, delta_min=DELTA_MIN)
    assert wi.n_possible == 4
    assert wi.n_supported == 3
    assert wi.abstentions == 1
    assert wi.coverage == pytest.approx(0.75)
    np.testing.assert_array_equal(wi.residual, np.array([0, 1, 0], dtype=np.int8))
    assert wi.endpoint_args()[0] is not None

    with pytest.raises(WindingIntegralityError):
        winding_integrality_inputs(np.zeros((2,), dtype=int), cost)
    with pytest.raises(WindingIntegralityError):
        winding_integrality_inputs(np.zeros((2, 4), dtype=float), cost)
    with pytest.raises(WindingIntegralityError):
        winding_integrality_inputs(wi_surf, np.zeros((2, 4)))
    with pytest.raises(WindingIntegralityError):
        winding_integrality_inputs(wi_surf, np.zeros((2, 4, 50), dtype=int))
    with pytest.raises(WindingIntegralityError):
        winding_integrality_inputs(wi_surf, np.zeros((3, 4, 50)))
    with pytest.raises(WindingIntegralityError):
        winding_integrality_inputs(wi_surf, cost, delta_min=-1)
    bad_cost = cost.copy()
    bad_cost[0, 0, 0] = np.nan
    with pytest.raises(WindingIntegralityError):
        winding_integrality_inputs(wi_surf, bad_cost)
    with pytest.raises(WindingIntegralityError):
        winding_integrality_inputs(np.zeros((2, 1), dtype=int), np.zeros((2, 1, 0)))
    with pytest.raises(WindingIntegralityError):
        winding_integrality_inputs(np.array([[0], [60]], dtype=int), np.zeros((2, 1, 50)))


def test_uv_injectivity_exact_and_validation():
    # Empty mesh
    empty_res = uv_injectivity(
        np.zeros((0, 3), dtype=np.int64),
        np.zeros((0, 2), dtype=np.float64),
        area_tol=0,
        max_listed_pairs=10,
    )
    assert empty_res.available is False
    assert empty_res.as_dict()["available"] is False

    # All degenerate mesh -> total_uv_area == 0.0, overlap_area_fraction is None
    uv_deg = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]], dtype=np.float64)
    f_deg = np.array([[0, 1, 2], [0, 0, 1]], dtype=np.int64)
    res_deg = uv_injectivity(f_deg, uv_deg, area_tol=Fraction(0), max_listed_pairs=5)
    assert res_deg.n_degenerate == 2
    assert res_deg.overlap_area_fraction is None

    # Clean square + flipped triangle + non-adjacent overlap + adjacent fold-over
    uv = np.array(
        [
            [0.0, 0.0],
            [2.0, 0.0],
            [2.0, 2.0],
            [0.0, 2.0],
            # Non-adjacent overlapping triangle inside [0.5, 1.5]^2
            [0.5, 0.5],
            [1.5, 0.5],
            [0.5, 1.5],
            # Adjacent folded-over vertex on edge (0, 1)
            [1.0, 1.0],
            # Nearly collinear perturbation triggering Shewchuk Fraction fallback
            [1.0, 1e-17],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 1, 2],  # CCW
            [0, 3, 2],  # CW (flipped!)
            [4, 5, 6],  # non-adjacent overlap with face 0 and face 1
            [0, 1, 7],  # shares edge (0, 1) with face 0 and folds over its interior
            [0, 1, 8],  # near-collinear exact sign check
        ],
        dtype=np.int64,
    )
    res = uv_injectivity(faces, uv, area_tol=0.0, max_listed_pairs=10)
    assert res.available is True
    assert res.n_flipped == 1
    assert res.n_nonadjacent_overlapping_pairs >= 1
    assert res.n_adjacent_overlapping_pairs >= 1
    assert res.overlap_area_fraction is not None and res.overlap_area_fraction > 0.0
    d = res.as_dict()
    assert isinstance(d["overlapping_pairs"], list)

    # Broad-phase grid vs brute parity & cell-doubling branch (large triangles over fine median)
    rng = np.random.default_rng(123)
    uv_many = rng.uniform(0.0, 1.0, size=(60, 2))
    faces_many = np.arange(54, dtype=np.int64).reshape(18, 3)
    # Add one huge triangle spanning [0, 100] while others are tiny in [0, 0.01]
    uv_scale = np.vstack(
        [rng.uniform(0.0, 0.001, size=(30, 2)), np.array([[0.0, 0.0], [100.0, 0.0], [0.0, 100.0]])]
    )
    faces_scale = np.vstack(
        [np.arange(30, dtype=np.int64).reshape(10, 3), np.array([[30, 31, 32]], dtype=np.int64)]
    )
    c_grid = uv_inj_mod._candidate_pairs(faces_scale, uv_scale, broad_phase="grid")
    c_brute = uv_inj_mod._candidate_pairs(faces_scale, uv_scale, broad_phase="brute")
    np.testing.assert_array_equal(c_grid, c_brute)
    c_g2 = uv_inj_mod._candidate_pairs(faces_many, uv_many, broad_phase="grid")
    c_b2 = uv_inj_mod._candidate_pairs(faces_many, uv_many, broad_phase="brute")
    np.testing.assert_array_equal(c_g2, c_b2)
    with pytest.raises(ValueError, match="broad_phase"):
        uv_inj_mod._candidate_pairs(faces, uv, broad_phase="invalid")

    # Input validation refusals
    with pytest.raises(UVInjectivityError):
        uv_injectivity(np.array([[0.0, 1.0, 2.0]]), uv)
    with pytest.raises(UVInjectivityError):
        uv_injectivity(np.array([[0, 1]]), uv)
    with pytest.raises(UVInjectivityError):
        uv_injectivity(faces, np.zeros((9, 3)))
    with pytest.raises(UVInjectivityError):
        uv_injectivity(faces, np.zeros((9, 2), dtype=np.int64))
    if np.dtype(np.longdouble).itemsize > 8:
        with pytest.raises(UVInjectivityError):
            uv_injectivity(faces, uv.astype(np.longdouble))
        with pytest.raises(UVInjectivityError):
            uv_injectivity(faces, uv, area_tol=np.longdouble(0.1))
    with pytest.raises(UVInjectivityError):
        uv_injectivity(faces, np.array([[np.nan, 0.0]] * 9))
    with pytest.raises(UVInjectivityError):
        uv_injectivity(faces, np.array([[2.0**505, 0.0]] * 9))
    with pytest.raises(UVInjectivityError):
        uv_injectivity(np.array([[0, 1, 99]]), uv)
    with pytest.raises(UVInjectivityError):
        uv_injectivity(faces, uv, area_tol=True)
    with pytest.raises(UVInjectivityError):
        uv_injectivity(faces, uv, area_tol=-0.01)
    with pytest.raises(UVInjectivityError):
        uv_injectivity(faces, uv, area_tol=float("inf"))
    with pytest.raises(UVInjectivityError):
        uv_injectivity(faces, uv, area_tol=10**400)
    with pytest.raises(UVInjectivityError):
        uv_inj_mod._exact_tolerance("bad")
    with pytest.raises(UVInjectivityError):
        uv_injectivity(faces, uv, max_listed_pairs=True)
    with pytest.raises(UVInjectivityError):
        uv_injectivity(faces, uv, max_listed_pairs=-1)


# ===========================================================================
# 5. geometry_qa: constraints, bcpa, interval, relabel_invariance
# ===========================================================================


def _make_layered_instance_cube() -> tuple[np.ndarray, np.ndarray]:
    """Build a (10, 10, 14) cube with two clean 26-neighbor-eligible sheet slabs along x."""
    L = np.zeros((10, 10, 14), dtype=np.int64)
    L[:, :, 1:5] = 1
    L[:, :, 8:12] = 2
    U = np.zeros_like(L, dtype=bool)
    return L, U


def test_constraints_bcpa_and_intervals():
    # line_box_distance: intersecting & oblique exterior
    assert line_box_distance((2, 2, 2), (1, 0, 0), (5, 5, 5)) == 0.0
    d_ext = line_box_distance((-5, -5, 2), (1, -1, 0.5), (5, 5, 5))
    assert d_ext > 0.0

    L, U = _make_layered_instance_cube()

    # Umbilicus exclusion
    c_umb = build_cube_constraints(
        L,
        U,
        e_c=(0, 0, 1),
        umbilicus_point=(5, 5, 5),
        umbilicus_direction=(1, 0, 0),
        rho_u=2.0,
        g=2,
        r_min=2,
        cube_id="c_umb",
        group_id="g0",
    )
    assert c_umb.admitted is False and c_umb.exclusion_reason == EXCLUDED_UMBILICUS
    assert dict(c_umb.counts) == {}

    # Thin cube (< 3) admitted with 0 constraints
    c_thin = build_cube_constraints(
        np.ones((2, 6, 6), dtype=np.int64),
        np.zeros((2, 6, 6), dtype=np.int64),
        e_c=(0, 0, -1),
        umbilicus_point=(-20, -20, -20),
        umbilicus_direction=(1, 0, 0),
        rho_u=2.0,
        g=2,
        r_min=1,
        cube_id="c_thin",
        group_id="g_thin",
    )
    assert c_thin.admitted is True and len(c_thin.constraints) == 0

    # Refold drop and dirty-gap drop
    L_refold = np.zeros((8, 8, 18), dtype=np.int64)
    L_refold[:, :, 1:5] = 1
    L_refold[:, :, 7:11] = 2
    L_refold[:, :, 13:17] = 1  # id 1 appears twice along x -> refold!
    c_refold = build_cube_constraints(
        L_refold,
        np.zeros_like(L_refold),
        e_c=(0, 0, 1),
        umbilicus_point=(-20, -20, -20),
        umbilicus_direction=(1, 0, 0),
        rho_u=1.0,
        g=2,
        r_min=1,
        cube_id="c_ref",
        group_id="g0",
    )
    assert c_refold.counts["lines_dropped_refold"] > 0

    U_dirty = U.copy()
    U_dirty[:, :, 6] = True  # uncertain voxel in gap between id 1 and id 2
    c_gap = build_cube_constraints(
        L,
        U_dirty,
        e_c=(0, 0, 1),
        umbilicus_point=(-20, -20, -20),
        umbilicus_direction=(1, 0, 0),
        rho_u=1.0,
        g=2,
        r_min=1,
        cube_id="c_gap",
        group_id="g0",
    )
    assert c_gap.counts["pairs_dropped_gap"] > 0

    # A1 inconsistency: top half has 1 -> 2, bottom half has 2 -> 1 along x
    L_a1 = np.zeros((10, 10, 14), dtype=np.int64)
    L_a1[:5, :, 1:5] = 1
    L_a1[:5, :, 8:12] = 2
    L_a1[5:, :, 1:5] = 2
    L_a1[5:, :, 8:12] = 1
    c_a1 = build_cube_constraints(
        L_a1,
        np.zeros_like(L_a1),
        e_c=(0, 0, 1),
        umbilicus_point=(-20, -20, -20),
        umbilicus_direction=(1, 0, 0),
        rho_u=1.0,
        g=2,
        r_min=1,
        cube_id="c_a1",
        group_id="g0",
    )
    assert c_a1.admitted is False and c_a1.exclusion_reason == EXCLUDED_A1

    # Validation refusals on build_cube_constraints
    with pytest.raises(ValueError):
        line_box_distance("bad", (1, 0, 0), (4, 4, 4))
    with pytest.raises(ValueError):
        line_box_distance((0, 0), (1, 0, 0), (4, 4, 4))
    with pytest.raises(ValueError):
        line_box_distance((np.nan, 0, 0), (1, 0, 0), (4, 4, 4))
    with pytest.raises(ValueError):
        line_box_distance((0, 0, 0), (0, 0, 0), (4, 4, 4))
    with pytest.raises(ValueError):
        build_cube_constraints(
            np.zeros((3, 3)), np.zeros((3, 3)), e_c=(1, 0, 0), umbilicus_point=(0, 0, 0),
            umbilicus_direction=(1, 0, 0), rho_u=1.0, g=1, r_min=1, cube_id="x", group_id="g"
        )
    with pytest.raises(ValueError):
        build_cube_constraints(
            np.zeros((3, 3, 3), dtype=bool), np.zeros((3, 3, 3), dtype=bool), e_c=(1, 0, 0),
            umbilicus_point=(0, 0, 0), umbilicus_direction=(1, 0, 0), rho_u=1.0, g=1, r_min=1,
            cube_id="x", group_id="g"
        )
    with pytest.raises(ValueError):
        build_cube_constraints(
            np.full((3, 3, 3), -1), np.zeros((3, 3, 3), dtype=bool), e_c=(1, 0, 0),
            umbilicus_point=(0, 0, 0), umbilicus_direction=(1, 0, 0), rho_u=1.0, g=1, r_min=1,
            cube_id="x", group_id="g"
        )
    with pytest.raises(ValueError):
        build_cube_constraints(
            np.full((3, 3, 3), np.uint64(2**63), dtype=np.uint64), np.zeros((3, 3, 3), dtype=bool),
            e_c=(1, 0, 0), umbilicus_point=(0, 0, 0), umbilicus_direction=(1, 0, 0),
            rho_u=1.0, g=1, r_min=1, cube_id="x", group_id="g"
        )
    with pytest.raises(ValueError):
        build_cube_constraints(
            L, np.zeros((2, 2, 2), dtype=bool), e_c=(1, 0, 0), umbilicus_point=(0, 0, 0),
            umbilicus_direction=(1, 0, 0), rho_u=1.0, g=1, r_min=1, cube_id="x", group_id="g"
        )
    with pytest.raises(ValueError):
        build_cube_constraints(
            L, np.zeros_like(L, dtype=np.float64), e_c=(1, 0, 0), umbilicus_point=(0, 0, 0),
            umbilicus_direction=(1, 0, 0), rho_u=1.0, g=1, r_min=1, cube_id="x", group_id="g"
        )
    with pytest.raises(ValueError):
        build_cube_constraints(
            L, np.full_like(L, 2), e_c=(1, 0, 0), umbilicus_point=(0, 0, 0),
            umbilicus_direction=(1, 0, 0), rho_u=1.0, g=1, r_min=1, cube_id="x", group_id="g"
        )
    with pytest.raises(ValueError):
        build_cube_constraints(
            L, U, e_c=(1, 0, 0), umbilicus_point=(0, 0, 0), umbilicus_direction=(1, 0, 0),
            rho_u=-1.0, g=1, r_min=1, cube_id="x", group_id="g"
        )
    with pytest.raises(ValueError):
        build_cube_constraints(
            L, U, e_c=(1, 0, 0), umbilicus_point=(0, 0, 0), umbilicus_direction=(1, 0, 0),
            rho_u=1.0, g=0, r_min=1, cube_id="x", group_id="g"
        )

    # Admitted cubes across 3 groups (plus 1 group missing REL class) for BCPA & interval
    c1 = build_cube_constraints(
        L, U, e_c=(0, 0, 1), umbilicus_point=(-20, -20, -20), umbilicus_direction=(1, 0, 0),
        rho_u=1.0, g=3, r_min=1, cube_id="c1", group_id="g1"
    )
    c2 = build_cube_constraints(
        L, U, e_c=(0, 0, 1), umbilicus_point=(-20, -20, -20), umbilicus_direction=(1, 0, 0),
        rho_u=1.0, g=3, r_min=1, cube_id="c2", group_id="g2"
    )
    c3 = build_cube_constraints(
        L, U, e_c=(0, 0, 1), umbilicus_point=(-20, -20, -20), umbilicus_direction=(1, 0, 0),
        rho_u=1.0, g=3, r_min=1, cube_id="c3", group_id="g3"
    )
    c_only_same = CubeConstraints(
        cube_id="c4",
        group_id="g_incomplete",
        shape=L.shape,
        admitted=True,
        exclusion_reason=None,
        constraints=(PairConstraint(KIND_SAME, (2, 2, 2), (4, 4, 2)),),
        counts={},
    )
    assert c1.admitted and c1.counts["n_rel"] > 0 and c1.counts["n_same"] > 0

    # Arm X matches truth (+1 across x), Arm Y is mirrored (-1 across x) with some abstentions
    wx = np.where(L == 2, 2.0, np.where(L == 1, 1.0, 0.0))
    wy = -wx.copy()
    mx = np.zeros(L.shape, dtype=bool)
    my = np.zeros(L.shape, dtype=bool)

    # Inject masked, nonfinite, and unrepresentable voxels on cube c3 for arm Y and arm X
    wx_c3 = wx.copy()
    wy_c3 = wy.copy()
    mx_c3 = mx.copy()
    my_c3 = my.copy()
    p0 = c3.constraints[0].p
    p1 = c3.constraints[1].p
    p2 = c3.constraints[2].p
    my_c3[p0] = True
    wy_c3[p1] = np.nan
    wx_c3[p2] = UNREPRESENTABLE_ABS * 2.0

    outputs_x = {
        "c1": SimpleNamespace(w=wx, mask=mx),
        "c2": SimpleNamespace(w=wx, mask=mx),
        "c3": SimpleNamespace(w=wx_c3, mask=mx_c3),
        "c4": SimpleNamespace(w=wx, mask=mx),
    }
    outputs_y = {
        "c1": SimpleNamespace(w=wy, mask=my),
        "c2": SimpleNamespace(w=wy, mask=my),
        "c3": SimpleNamespace(w=wy_c3, mask=my_c3),
        "c4": SimpleNamespace(w=wy, mask=my),
    }

    res_pair = score_pair(
        [c_umb, c_a1, c1, c2, c3, c_only_same],
        outputs_x,
        outputs_y,
        sigma=1,
        min_groups=2,
    )
    assert res_pair.available is True
    assert res_pair.delta is not None and res_pair.delta > 0.4
    assert res_pair.n_groups_defined == 3
    assert res_pair.groups_excluded_missing_class == 1
    assert res_pair.nonfinite_abstained_y >= 1
    assert res_pair.unrepresentable_abstained_x >= 1
    assert res_pair.mirror_rate_y is not None and res_pair.mirror_rate_y > 0.5
    d_pair = res_pair.as_dict()
    assert d_pair["available"] is True

    assert quantize_half_even(np.array([0.5, 1.5])).tolist() == [0, 2]
    assert bcpa_mod._plain(np.bool_(True)) is True
    with pytest.raises(TypeError):
        bcpa_mod._plain(object())

    # BCPA error branches
    with pytest.raises(ValueError, match="sigma"):
        score_pair([c1], outputs_x, outputs_y, sigma=2, min_groups=2)
    with pytest.raises(ValueError, match="min_groups"):
        score_pair([c1], outputs_x, outputs_y, sigma=1, min_groups=1)
    with pytest.raises(ValueError, match="CubeConstraints"):
        score_pair(["bad"], outputs_x, outputs_y, sigma=1, min_groups=2)  # type: ignore[list-item]
    with pytest.raises(ValueError, match="duplicate"):
        score_pair([c1, c1], outputs_x, outputs_y, sigma=1, min_groups=2)
    with pytest.raises(ValueError, match="tuple"):
        score_pair(
            [dataclasses.replace(c1, constraints=list(c1.constraints))],  # type: ignore[arg-type]
            outputs_x,
            outputs_y,
            sigma=1,
            min_groups=2,
        )
    with pytest.raises(ValueError, match="no arm Y output"):
        score_pair([c1], outputs_x, {}, sigma=1, min_groups=2)
    with pytest.raises(ValueError, match="no .w/.mask"):
        score_pair([c1], {"c1": object()}, outputs_y, sigma=1, min_groups=2)
    with pytest.raises(ValueError, match="MaskedArray"):
        score_pair(
            [c1],
            {"c1": SimpleNamespace(w=np.ma.array(wx), mask=mx)},
            outputs_y,
            sigma=1,
            min_groups=2,
        )
    with pytest.raises(ValueError, match="floating"):
        score_pair(
            [c1],
            {"c1": SimpleNamespace(w=L, mask=mx)},
            outputs_y,
            sigma=1,
            min_groups=2,
        )
    with pytest.raises(ValueError, match="boolean"):
        score_pair(
            [c1],
            {"c1": SimpleNamespace(w=wx, mask=L)},
            outputs_y,
            sigma=1,
            min_groups=2,
        )
    with pytest.raises(ValueError, match="cube shape"):
        score_pair(
            [c1],
            {"c1": SimpleNamespace(w=np.zeros((2, 2, 2)), mask=np.zeros((2, 2, 2), dtype=bool))},
            outputs_y,
            sigma=1,
            min_groups=2,
        )
    c_oob = CubeConstraints(
        "oob", "g1", (2, 2, 2), True, None, (PairConstraint(KIND_SAME, (0, 0, 0), (5, 0, 0)),), {}
    )
    with pytest.raises(ValueError, match="outside shape"):
        score_pair(
            [c_oob],
            {"oob": SimpleNamespace(w=np.zeros((2, 2, 2)), mask=np.zeros((2, 2, 2), dtype=bool))},
            {"oob": SimpleNamespace(w=np.zeros((2, 2, 2)), mask=np.zeros((2, 2, 2), dtype=bool))},
            sigma=1,
            min_groups=2,
        )

    # interval.py: paired_group_bootstrap_interval & leg_difference_interval
    lo_1s, hi_1s = paired_group_bootstrap_interval(
        [0.4, 0.5, 0.6], alpha=0.05, two_sided=False, resamples=100, seed=3
    )
    assert 0.4 <= lo_1s <= hi_1s <= 0.6
    with pytest.raises(ValueError):
        paired_group_bootstrap_interval([], alpha=0.05)
    with pytest.raises(ValueError):
        paired_group_bootstrap_interval([0.1], alpha=1.5)
    with pytest.raises(ValueError):
        paired_group_bootstrap_interval([0.1], alpha=0.05, resamples=0)
    with pytest.raises(ValueError):
        paired_group_bootstrap_interval([0.1], alpha=0.05, seed=-1)

    iv = leg_difference_interval(
        res_pair,
        member_alpha=0.05,
        resamples=10000,
        seed=9,
        purpose=PURPOSE_SYNTHETIC_CONTROL,
        doctrine_text=None,
    )
    assert iv.available is True and iv.lower is not None and iv.upper is not None
    assert iv.as_dict()["available"] is True

    unavail_pair = score_pair([c1], outputs_x, outputs_y, sigma=1, min_groups=5)
    iv_unavail = leg_difference_interval(
        unavail_pair,
        member_alpha=0.05,
        resamples=10000,
        seed=9,
        purpose=PURPOSE_SYNTHETIC_CONTROL,
        doctrine_text=None,
    )
    assert iv_unavail.available is False and iv_unavail.lower is None
    assert iv_unavail.as_dict()["lower"] is None

    defined_doc = "| leg | definition |\n| --- | --- |\n| `unrolling_endpoint` | `UNROLL-BCPA-T3` |\n"
    iv_succ = leg_difference_interval(
        res_pair,
        member_alpha=0.05,
        resamples=10000,
        seed=9,
        purpose=PURPOSE_SUCCESSOR_TRIAL,
        doctrine_text=defined_doc,
    )
    assert iv_succ.available is True

    unset_doc = "| leg | definition |\n| --- | --- |\n| `unrolling_endpoint` | UNSET |\n"
    missing_doc = "| leg | definition |\n| --- | --- |\n| `other_leg` | defined |\n"
    with pytest.raises(LegIntervalRefused):
        leg_difference_interval(
            res_pair, member_alpha=0.05, resamples=10000, seed=1,
            purpose=PURPOSE_SUCCESSOR_TRIAL, doctrine_text=unset_doc
        )
    with pytest.raises(LegIntervalRefused):
        leg_difference_interval(
            res_pair, member_alpha=0.05, resamples=10000, seed=1,
            purpose=PURPOSE_SUCCESSOR_TRIAL, doctrine_text=missing_doc
        )
    with pytest.raises(LegIntervalRefused):
        leg_difference_interval(
            res_pair, member_alpha=0.05, resamples=10000, seed=1,
            purpose=PURPOSE_SUCCESSOR_TRIAL, doctrine_text="no table here\n| singlecell |"
        )

    with pytest.raises(TypeError):
        leg_difference_interval("bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        leg_difference_interval(res_pair, member_alpha=True)
    with pytest.raises(ValueError):
        leg_difference_interval(res_pair, resamples=9999)
    with pytest.raises(ValueError):
        leg_difference_interval(res_pair, seed=-1)
    with pytest.raises(ValueError):
        leg_difference_interval(res_pair, purpose="unknown")
    with pytest.raises(ValueError):
        leg_difference_interval(res_pair, purpose=PURPOSE_SYNTHETIC_CONTROL, doctrine_text="txt")
    with pytest.raises(ValueError):
        leg_difference_interval(res_pair, purpose=PURPOSE_SUCCESSOR_TRIAL, doctrine_text=None)


def test_relabel_invariance_modes_strategies_and_guards():
    ids = np.array([1, 2, 5], dtype=np.int64)
    perms = draw_permutations(np.array([10, 20]), seed=0, n_permutations=6)
    assert len(perms) == 6 and all(list(p) == [20, 10] for p in perms)
    trans = all_transpositions(ids)
    assert len(trans) == 3
    assert len(permutation_digest(ids, trans[0])) == 64
    assert len(mapping_digest(ids, np.array([10, 20, 30]))) == 64

    labels = np.array([[0, 1, 2], [5, 0, 1]], dtype=np.int64)
    assert np.array_equal(
        apply_mapping(labels, np.zeros(0, dtype=int), np.zeros(0, dtype=int), background=0),
        labels,
    )
    perm_applied = apply_permutation(labels, ids, trans[0], background=0)
    assert perm_applied[0, 1] == 2 and perm_applied[0, 2] == 1

    # Validation errors on helpers
    with pytest.raises(ValueError):
        draw_permutations(ids, seed=-1, n_permutations=2)
    with pytest.raises(ValueError):
        draw_permutations(ids, seed=0, n_permutations=0)
    with pytest.raises(ValueError):
        draw_permutations(np.array([1]), seed=0, n_permutations=1)
    with pytest.raises(ValueError):
        mapping_digest(np.array([[1, 2]]), np.array([[1, 2]]))
    with pytest.raises(ValueError):
        mapping_digest(np.array([2, 1]), np.array([3, 4]))
    with pytest.raises(ValueError):
        mapping_digest(np.array([1, 2]), np.array([3, 3]))
    with pytest.raises(ValueError):
        mapping_digest(np.array([1], dtype=np.uint64), np.array([2**63], dtype=np.uint64))
    with pytest.raises(ValueError):
        permutation_digest(np.array([1, 2]), np.array([1, 3]))
    with pytest.raises(ValueError):
        apply_mapping("not_array", ids, trans[0], background=0)
    with pytest.raises(ValueError):
        apply_mapping(np.array(1), ids, trans[0], background=0)
    with pytest.raises(ValueError):
        apply_mapping(np.array([True, False]), ids, trans[0], background=0)
    with pytest.raises(ValueError):
        apply_mapping(np.array([np.uint64(2**63)], dtype=np.uint64), ids, trans[0], background=0)
    with pytest.raises(ValueError):
        apply_mapping(labels, ids, trans[0], background=True)
    with pytest.raises(ValueError):
        apply_mapping(labels, ids, trans[0], background=1)
    with pytest.raises(ValueError):
        apply_mapping(labels.astype(np.int8), ids, np.array([10, 20, 200]), background=0)

    # compare_outputs across modes & edge cases
    ref_f = np.array([1.0, np.nan, 3.0], dtype=np.float64)
    cmp_nan = compare_outputs(ref_f, ref_f.copy(), mode=MODE_FIELD, back_map=None)
    assert cmp_nan.identical is True
    assert compare_outputs(ref_f, "bad", mode=MODE_FIELD, back_map=None).fraction_differing == 1.0
    assert compare_outputs(ref_f, np.zeros((2,)), mode=MODE_FIELD, back_map=None).fraction_differing == 1.0

    with pytest.raises(ValueError):
        compare_outputs(ref_f, ref_f, mode="bad_mode")
    with pytest.raises(ValueError):
        compare_outputs(labels, labels, mode=MODE_LABEL, back_map=None)
    with pytest.raises(ValueError):
        compare_outputs(ref_f, ref_f, mode=MODE_FIELD, back_map=(ids, trans[0]))
    with pytest.raises(ValueError):
        compare_outputs("bad_ref", ref_f, mode=MODE_FIELD, back_map=None)
    with pytest.raises(ValueError):
        compare_outputs(np.ma.array([1, 2]), labels, mode=MODE_LABEL, back_map=(ids, trans[0]))
    with pytest.raises(ValueError):
        compare_outputs("not_cc", "not_cc", mode=MODE_CONSTRAINTS, back_map=None)

    # measure_relabel_invariance: FIELD (sampled), LABEL (remap), CONSTRAINTS (all_transpositions)
    r_field = measure_relabel_invariance(
        lambda x, scale=1.0: np.where(x > 0, scale, np.nan),
        labels,
        kwargs={"scale": 2.5},
        background=0,
        seed=4,
        n_permutations=3,
        mode=MODE_FIELD,
        strategy=STRATEGY_SAMPLED,
    )
    assert r_field.available is True and r_field.invariant is True
    assert r_field.as_dict()["invariant"] is True

    r_label = measure_relabel_invariance(
        lambda x: x.copy(),
        labels,
        background=0,
        seed=None,
        n_permutations=None,
        mode=MODE_LABEL,
        strategy=STRATEGY_REMAP,
        target_ids=[10, 20, 30],
    )
    assert r_label.invariant is True

    L_cube, U_cube = _make_layered_instance_cube()
    r_cons = measure_relabel_invariance(
        lambda x: build_cube_constraints(
            x, U_cube, e_c=(0, 0, 1), umbilicus_point=(-20, -20, -20),
            umbilicus_direction=(1, 0, 0), rho_u=1.0, g=4, r_min=1,
            cube_id="c", group_id="g"
        ),
        L_cube,
        background=0,
        seed=None,
        n_permutations=None,
        mode=MODE_CONSTRAINTS,
        strategy=STRATEGY_ALL_TRANSPOSITIONS,
    )
    assert r_cons.invariant is True

    # Constraints metadata difference & non-CubeConstraints candidate
    def _f_meta_diff(x):
        cc = build_cube_constraints(
            x, U_cube, e_c=(0, 0, 1), umbilicus_point=(-20, -20, -20),
            umbilicus_direction=(1, 0, 0), rho_u=1.0, g=4, r_min=1,
            cube_id=f"id_{int(x[0, 0, 2])}", group_id="g"
        )
        return cc

    r_meta = measure_relabel_invariance(
        _f_meta_diff, L_cube, background=0, mode=MODE_CONSTRAINTS, strategy=STRATEGY_ALL_TRANSPOSITIONS
    )
    assert r_meta.invariant is False and "cube_id" in r_meta.rows[0].metadata_differences

    assert compare_outputs(
        _f_meta_diff(L_cube), "not_cc", mode=MODE_CONSTRAINTS, back_map=None
    ).fraction_differing == 1.0

    # Fewer than 2 non-background IDs -> available=False
    r_single = measure_relabel_invariance(
        lambda x: x, np.array([0, 1, 1]), background=0, mode=MODE_FIELD, strategy=STRATEGY_ALL_TRANSPOSITIONS
    )
    assert r_single.available is False and r_single.invariant is None

    # Identity failure (exception), in-place mutation, unsnapshottable output, relabeled failure, caller mutation
    r_id_exc = measure_relabel_invariance(
        lambda x: (_ for _ in ()).throw(RuntimeError("boom")),
        labels, background=0, mode=MODE_FIELD, strategy=STRATEGY_ALL_TRANSPOSITIONS,
    )
    assert r_id_exc.invariant is False and r_id_exc.n_permutations_run == 0
    assert r_id_exc.rows[0].outcome == OUTCOME_FAILED

    def _mutate_inplace(x):
        x[0, 0] = 99
        return x

    r_mut = measure_relabel_invariance(
        _mutate_inplace, labels, background=0, mode=MODE_FIELD, strategy=STRATEGY_ALL_TRANSPOSITIONS
    )
    assert r_mut.invariant is False and "mutated" in (r_mut.rows[0].reason or "")

    def _bad_snapshot(x):
        return CubeConstraints("c", "g", (2, 2, 2), True, None, (), counts=123)  # type: ignore[arg-type]

    r_snap = measure_relabel_invariance(
        _bad_snapshot, labels, background=0, mode=MODE_CONSTRAINTS, strategy=STRATEGY_ALL_TRANSPOSITIONS
    )
    assert r_snap.invariant is False

    calls = {"n": 0}
    caller_arr = labels.copy()

    def _fail_on_relabel_and_touch_caller(x):
        calls["n"] += 1
        if calls["n"] == 2:
            caller_arr[0, 0] = 77
            raise ValueError("relabel boom")
        if calls["n"] == 3:
            return np.ma.array(x)  # type disagreement on compared row
        return (x > 0).astype(np.int64)

    r_rel_fail = measure_relabel_invariance(
        _fail_on_relabel_and_touch_caller,
        caller_arr,
        background=0,
        mode=MODE_FIELD,
        strategy=STRATEGY_ALL_TRANSPOSITIONS,
    )
    assert r_rel_fail.invariant is False
    assert any(r.outcome == OUTCOME_FAILED for r in r_rel_fail.rows)
    assert any(r.outcome == OUTCOME_COMPARED and not r.invariant for r in r_rel_fail.rows)
    assert len(r_rel_fail.reasons) >= 1

    # Argument validation errors on measure_relabel_invariance
    with pytest.raises(ValueError):
        measure_relabel_invariance("not_callable", labels)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        measure_relabel_invariance(lambda x: x, labels, background=True)
    with pytest.raises(ValueError):
        measure_relabel_invariance(lambda x: x, labels, mode="bad")
    with pytest.raises(ValueError):
        measure_relabel_invariance(lambda x: x, labels, strategy="bad")
    with pytest.raises(ValueError):
        measure_relabel_invariance(lambda x: x, labels, strategy=STRATEGY_SAMPLED, seed=None, n_permutations=2)
    with pytest.raises(ValueError):
        measure_relabel_invariance(lambda x: x, labels, strategy=STRATEGY_SAMPLED, seed=0, n_permutations=0)
    with pytest.raises(ValueError):
        measure_relabel_invariance(lambda x: x, labels, strategy=STRATEGY_ALL_TRANSPOSITIONS, seed=1)
    with pytest.raises(ValueError):
        measure_relabel_invariance(lambda x: x, labels, strategy=STRATEGY_ALL_TRANSPOSITIONS, n_permutations=2)
    with pytest.raises(ValueError):
        measure_relabel_invariance(lambda x: x, labels, strategy=STRATEGY_REMAP, target_ids=None)
    with pytest.raises(ValueError):
        measure_relabel_invariance(lambda x: x, labels, strategy=STRATEGY_ALL_TRANSPOSITIONS, target_ids=[10, 20, 30])
    with pytest.raises(ValueError):
        measure_relabel_invariance(lambda x: x, labels, args=[1])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        measure_relabel_invariance(lambda x: x, labels, kwargs="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        measure_relabel_invariance(lambda x: x, labels, background=999)
    with pytest.raises(ValueError):
        measure_relabel_invariance(lambda x: x, labels, strategy=STRATEGY_REMAP, target_ids=[[1, 2, 3]])
    with pytest.raises(ValueError):
        measure_relabel_invariance(
            lambda x: x, labels, strategy=STRATEGY_REMAP,
            target_ids=np.array([10, 20, 2**63], dtype=np.uint64)
        )
    with pytest.raises(ValueError):
        measure_relabel_invariance(lambda x: x, labels, strategy=STRATEGY_REMAP, target_ids=[10, 20])
    with pytest.raises(ValueError):
        measure_relabel_invariance(lambda x: x, labels, strategy=STRATEGY_REMAP, target_ids=[30, 20, 10])
    with pytest.raises(ValueError):
        measure_relabel_invariance(lambda x: x, labels, strategy=STRATEGY_REMAP, target_ids=[1, 2, 5])
    with pytest.raises(ValueError):
        measure_relabel_invariance(lambda x: x, labels, strategy=STRATEGY_REMAP, target_ids=[-1, 0, 10])
    with pytest.raises(ValueError):
        measure_relabel_invariance(
            lambda x: x, labels.astype(np.int8), strategy=STRATEGY_REMAP, target_ids=[10, 20, 200]
        )
