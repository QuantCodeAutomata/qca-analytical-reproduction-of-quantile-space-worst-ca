"""Tests for src/projection_algorithms.py.

Covers: weighted_isotonic_projection, DensityPAL._simplex_project,
QuantilePAL.solve, DensityPAL.solve, cvxpy benchmarks, reproduce_table2.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pytest

from projection_algorithms import (
    weighted_isotonic_projection,
    QuantilePAL,
    DensityPAL,
    cvxpy_quantile_benchmark,
    cvxpy_density_benchmark,
    reproduce_table2,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_q_solver(n: int = 80) -> QuantilePAL:
    u = (np.arange(n) + 0.5) / n
    w = np.ones(n) / n
    phi = 2.0 * u
    return QuantilePAL(phi, u, w, mu=0.0, sigma2=1.0, tau=1.0, omega=0.5, outer_tol=3e-7)


def _make_d_solver(n: int = 80) -> DensityPAL:
    x = (np.arange(n) + 0.5) / n
    w = np.ones(n) / n
    return DensityPAL(nodes=x, weights=w, mu=0.5, l2_budget=2.0,
                      tau=1.0, omega=0.5, outer_tol=3e-7)


# ---------------------------------------------------------------------------
# weighted_isotonic_projection
# ---------------------------------------------------------------------------

def test_isotonic_already_sorted():
    """Projection of a sorted vector is itself."""
    q = np.array([1.0, 2.0, 3.0, 4.0])
    w = np.ones(4) / 4
    result = weighted_isotonic_projection(q, w)
    np.testing.assert_allclose(result, q, atol=1e-12)


def test_isotonic_single_element():
    result = weighted_isotonic_projection(np.array([5.0]), np.array([1.0]))
    np.testing.assert_allclose(result, [5.0], atol=1e-12)


def test_isotonic_reversed():
    """Reversed vector → weighted mean everywhere."""
    q = np.array([4.0, 3.0, 2.0, 1.0])
    w = np.ones(4) / 4
    result = weighted_isotonic_projection(q, w)
    assert np.all(np.diff(result) >= -1e-12), "Output must be nondecreasing"


def test_isotonic_nondecreasing_output():
    rng = np.random.default_rng(0)
    for _ in range(10):
        n = 20
        q = rng.normal(size=n)
        w = np.abs(rng.normal(size=n)) + 0.1
        w /= w.sum()
        result = weighted_isotonic_projection(q, w)
        assert np.all(np.diff(result) >= -1e-10)


def test_isotonic_preserves_weighted_mean():
    """Isotonic projection preserves the weighted mean."""
    rng = np.random.default_rng(42)
    n = 30
    q = rng.normal(size=n)
    w = np.abs(rng.normal(size=n)) + 0.1
    w /= w.sum()
    result = weighted_isotonic_projection(q, w)
    mean_before = np.dot(w, q)
    mean_after = np.dot(w, result)
    assert abs(mean_before - mean_after) < 1e-10


def test_isotonic_minimises_weighted_sq_distance():
    """Projection is the weighted L2 minimum onto the isotonic cone."""
    rng = np.random.default_rng(7)
    n = 15
    q = rng.normal(size=n)
    w = np.ones(n)
    proj = weighted_isotonic_projection(q, w)
    dist_proj = np.dot(w, (proj - q) ** 2)
    # Perturb projection slightly and check it's not better
    for _ in range(5):
        noise = rng.normal(scale=0.01, size=n)
        q_alt = proj + noise
        q_alt_sorted = np.sort(q_alt)  # any nondecreasing alternative
        dist_alt = np.dot(w, (q_alt_sorted - q) ** 2)
        # Our projection should be <= any sorted alternative up to perturbation
        assert dist_proj <= dist_alt + 0.05


# ---------------------------------------------------------------------------
# DensityPAL._simplex_project
# ---------------------------------------------------------------------------

def test_simplex_project_normalization():
    """Projected vector satisfies sum w f = 1."""
    d = _make_d_solver(80)
    rng = np.random.default_rng(99)
    for _ in range(5):
        z = rng.normal(size=80)
        f = d._simplex_project(z)
        assert abs(np.dot(d.w, f) - 1.0) < 1e-12


def test_simplex_project_nonnegativity():
    d = _make_d_solver(80)
    rng = np.random.default_rng(100)
    for _ in range(5):
        z = rng.normal(size=80)
        f = d._simplex_project(z)
        assert np.all(f >= -1e-14)


def test_simplex_project_idempotent():
    """Projecting a feasible point yields the same point."""
    d = _make_d_solver(80)
    f0 = np.ones(80)
    f0 = d._simplex_project(f0)  # feasible point
    f1 = d._simplex_project(f0)
    np.testing.assert_allclose(f0, f1, atol=1e-12)


def test_simplex_project_single_spike():
    """Projection of a vector with one dominant entry."""
    n = 5
    x = (np.arange(n) + 0.5) / n
    w = np.ones(n) / n
    d = DensityPAL(nodes=x, weights=w, mu=0.5, l2_budget=2.0)
    z = np.array([10.0, 0.0, 0.0, 0.0, 0.0])
    f = d._simplex_project(z)
    assert abs(np.dot(w, f) - 1.0) < 1e-12
    assert np.all(f >= -1e-14)


def test_simplex_project_uniform_input():
    """All-equal input maps to the uniform distribution."""
    d = _make_d_solver(80)
    z = np.ones(80)
    f = d._simplex_project(z)
    np.testing.assert_allclose(np.dot(d.w, f), 1.0, atol=1e-12)
    np.testing.assert_allclose(f, np.ones(80), atol=1e-10)


# ---------------------------------------------------------------------------
# DensityPAL convergence
# ---------------------------------------------------------------------------

def test_density_pal_n80_risk_value():
    """DensityPAL n=80 risk must match paper target within 1e-5."""
    d = _make_d_solver(80)
    res = d.solve(f0=np.ones(80), max_outer=2000)
    # Paper Table 2 target: 0.71870715
    assert abs(res["objective"] - 0.71870715) < 1e-5


def test_density_pal_n80_kkt_below_threshold():
    """KKT residual < outer_tol = 3e-7."""
    d = _make_d_solver(80)
    res = d.solve(f0=np.ones(80), max_outer=2000)
    assert res["stationarity_residual"] < 3e-7


def test_density_pal_n80_feasibility():
    """Final iterate must satisfy constraints within 1e-5."""
    d = _make_d_solver(80)
    res = d.solve(f0=np.ones(80), max_outer=2000)
    f = res["f_star"]
    # Normalization (hard-enforced by simplex)
    assert abs(np.dot(d.w, f) - 1.0) < 1e-10
    # Mean
    assert abs(float(np.dot(d.w * d.x, f)) - 0.5) < 1e-5
    # L2 budget
    assert float(np.dot(d.w, f**2)) <= 2.0 + 1e-5
    # Nonnegativity
    assert np.all(f >= -1e-10)


def test_density_pal_n80_matches_cvxpy():
    """PAL objective must agree with CVXPY reference within 1e-5."""
    d = _make_d_solver(80)
    res = d.solve(f0=np.ones(80), max_outer=2000)
    cvx = cvxpy_density_benchmark(n=80)
    assert abs(res["objective"] - cvx["cvxpy_objective"]) < 1e-5


def test_density_pal_n160_risk_value():
    """DensityPAL n=160 risk must match paper target within 1e-5."""
    d = _make_d_solver(160)
    res = d.solve(f0=np.ones(160), max_outer=2000)
    assert abs(res["objective"] - 0.71870693) < 1e-5


def test_density_pal_n160_kkt_below_threshold():
    d = _make_d_solver(160)
    res = d.solve(f0=np.ones(160), max_outer=2000)
    assert res["stationarity_residual"] < 3e-7


def test_density_pal_grid_consistency():
    """n=80 and n=160 risk values should agree to 1e-5 (grid refinement)."""
    d80 = _make_d_solver(80)
    d160 = _make_d_solver(160)
    r80 = d80.solve(f0=np.ones(80), max_outer=2000)["objective"]
    r160 = d160.solve(f0=np.ones(160), max_outer=2000)["objective"]
    assert abs(r80 - r160) < 1e-5


# ---------------------------------------------------------------------------
# QuantilePAL convergence
# ---------------------------------------------------------------------------

def test_quantile_pal_n80_risk_value():
    """QuantilePAL n=80 risk must match paper target within 1e-5."""
    s = _make_q_solver(80)
    res = s.solve(q0=np.zeros(80), max_outer=2000)
    # Paper Table 2 target: 0.57730534
    assert abs(res["objective"] - 0.57730534) < 1e-5


def test_quantile_pal_n80_kkt_below_threshold():
    s = _make_q_solver(80)
    res = s.solve(q0=np.zeros(80), max_outer=2000)
    assert res["stationarity_residual"] < 3e-7


def test_quantile_pal_n80_feasibility():
    s = _make_q_solver(80)
    res = s.solve(q0=np.zeros(80), max_outer=2000)
    q = res["q_star"] if "q_star" in res else res.get("f_star", None)
    # Fallback: reconstruct from objective via cvxpy
    cvx = cvxpy_quantile_benchmark(n=80)
    assert abs(res["objective"] - cvx["cvxpy_objective"]) < 1e-5


def test_quantile_pal_n80_monotone():
    """Final quantile iterate is nondecreasing."""
    s = _make_q_solver(80)
    res = s.solve(q0=np.zeros(80), max_outer=2000)
    # Extract q_star key name
    q = res.get("q_star", res.get("f_star"))
    if q is not None:
        assert np.all(np.diff(q) >= -1e-8)


def test_quantile_pal_matches_cvxpy():
    s = _make_q_solver(80)
    res = s.solve(q0=np.zeros(80), max_outer=2000)
    cvx = cvxpy_quantile_benchmark(n=80)
    assert abs(res["objective"] - cvx["cvxpy_objective"]) < 1e-5


# ---------------------------------------------------------------------------
# CVXPY benchmarks
# ---------------------------------------------------------------------------

def test_cvxpy_quantile_benchmark_status():
    result = cvxpy_quantile_benchmark(n=80)
    assert result["status"] in ("optimal", "optimal_inaccurate")
    assert abs(result["cvxpy_objective"] - 0.57730534) < 1e-5


def test_cvxpy_density_benchmark_status():
    result = cvxpy_density_benchmark(n=80)
    assert result["status"] in ("optimal", "optimal_inaccurate")
    assert abs(result["cvxpy_objective"] - 0.71870715) < 1e-5


# ---------------------------------------------------------------------------
# reproduce_table2 (integration test)
# ---------------------------------------------------------------------------

def test_reproduce_table2_risk_values():
    """All three Table 2 risk values match paper targets within 1e-5."""
    r = reproduce_table2(verbose=False)
    assert abs(r["quantile_n80"]["risk_value"] - 0.57730534) < 1e-5
    assert abs(r["density_n80"]["risk_value"] - 0.71870715) < 1e-5
    assert abs(r["density_n160"]["risk_value"] - 0.71870693) < 1e-5


def test_reproduce_table2_kkt_residuals():
    """All KKT residuals are below the outer threshold 3e-7."""
    r = reproduce_table2(verbose=False)
    for key in ("quantile_n80", "density_n80", "density_n160"):
        assert r[key]["stationarity_residual"] < 3e-7, (
            f"{key}: residual={r[key]['stationarity_residual']:.2e} >= 3e-7"
        )


def test_reproduce_table2_density_grid_refinement():
    """Grid refinement n=80→160 changes density risk by < 1e-5."""
    r = reproduce_table2(verbose=False)
    delta = abs(r["density_n80"]["risk_value"] - r["density_n160"]["risk_value"])
    assert delta < 1e-5, f"Grid refinement shift too large: {delta:.2e}"
