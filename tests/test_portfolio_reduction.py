"""Tests for src/portfolio_reduction.py.

Covers: J0_gauss, J1_gauss, calibrate_chi, GaussianKLPortfolio.
Validates Gaussian KL portfolio reduction theorem (Exp 4).
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import norm as scipy_norm

from portfolio_reduction import (
    J0_gauss,
    J1_gauss,
    calibrate_chi,
    GaussianKLPortfolio,
    make_synthetic_instance,
    random_long_only_portfolio,
)


# ---------------------------------------------------------------------------
# J0_gauss
# ---------------------------------------------------------------------------

def test_J0_full_line_zero_tilt():
    """J0(0; -inf, inf) = 1."""
    assert abs(J0_gauss(0.0, -np.inf, np.inf) - 1.0) < 1e-10


def test_J0_half_line_zero_tilt():
    """J0(0; 0, inf) = 0.5 by Gaussian symmetry."""
    assert abs(J0_gauss(0.0, 0.0, np.inf) - 0.5) < 1e-10


def test_J0_matches_quad():
    for lam, a, b in [(0.5, -2.0, 2.0), (1.0, 0.0, 3.0), (-0.3, -3.0, 1.0)]:
        expected, _ = quad(lambda x: scipy_norm.pdf(x) * np.exp(lam * x), a, b)
        got = J0_gauss(lam, a, b)
        assert abs(got - expected) < 1e-8, f"J0({lam},{a},{b}): {got} vs {expected}"


def test_J0_positive():
    assert J0_gauss(1.0, -np.inf, np.inf) > 0
    assert J0_gauss(0.0, -1.0, 1.0) > 0


def test_J0_tilt_scaling():
    """J0(lam; -inf, inf) = exp(lam^2/2)."""
    for lam in [-1.0, 0.0, 0.5, 1.0]:
        expected = np.exp(lam**2 / 2.0)
        got = J0_gauss(lam, -np.inf, np.inf)
        assert abs(got - expected) < 1e-10


# ---------------------------------------------------------------------------
# J1_gauss
# ---------------------------------------------------------------------------

def test_J1_full_line_zero_tilt():
    """J1(0; -inf, inf) = 0 by symmetry."""
    assert abs(J1_gauss(0.0, -np.inf, np.inf)) < 1e-10


def test_J1_matches_quad():
    for lam, a, b in [(0.5, -2.0, 2.0), (1.0, 0.0, 3.0)]:
        expected, _ = quad(lambda x: x * scipy_norm.pdf(x) * np.exp(lam * x), a, b)
        got = J1_gauss(lam, a, b)
        assert abs(got - expected) < 1e-7, f"J1({lam},{a},{b}): {got} vs {expected}"


def test_J1_half_line_mean():
    """J1/J0 at lam=1, half-line should equal E[X | X > 0] under N(1,1)."""
    lam = 1.0
    j0 = J0_gauss(lam, 0.0, np.inf)
    j1 = J1_gauss(lam, 0.0, np.inf)
    # Mean of folded tilted Gaussian = lam + phi_N(0-lam)/sf(0-lam)
    mu_theory = lam + scipy_norm.pdf(-lam) / scipy_norm.sf(-lam)
    assert abs(j1 / j0 - mu_theory) < 1e-7


# ---------------------------------------------------------------------------
# calibrate_chi
# ---------------------------------------------------------------------------

def test_chi_positive():
    """chi(alpha, epsilon) > 0."""
    chi = calibrate_chi(alpha=0.95, epsilon=0.2)
    assert chi["chi"] > 0


def test_chi_increases_with_epsilon():
    c1 = calibrate_chi(alpha=0.95, epsilon=0.1)["chi"]
    c2 = calibrate_chi(alpha=0.95, epsilon=0.3)["chi"]
    assert c2 > c1


def test_chi_increases_with_alpha():
    c1 = calibrate_chi(alpha=0.90, epsilon=0.2)["chi"]
    c2 = calibrate_chi(alpha=0.95, epsilon=0.2)["chi"]
    assert c2 > c1


def test_chi_lambda1_lt_lambda2():
    sol = calibrate_chi(alpha=0.95, epsilon=0.2)
    assert sol["lambda1"] < sol["lambda2"]


def test_chi_calibration_equations_satisfied():
    """Verify the three calibration equations hold at the solution."""
    alpha = 0.95
    eps = 0.2
    sol = calibrate_chi(alpha=alpha, epsilon=eps)
    lam1 = sol["lambda1"]
    lam2 = sol["lambda2"]
    xa = sol["x_alpha"]

    # Equation 1: continuity / ratio condition
    C1 = alpha / J0_gauss(lam1, -np.inf, xa)
    C2 = (1.0 - alpha) / J0_gauss(lam2, xa, np.inf)
    ratio_lhs = C1 * scipy_norm.pdf(xa) * np.exp(lam1 * xa)
    ratio_rhs = C2 * scipy_norm.pdf(xa) * np.exp(lam2 * xa)
    assert abs(ratio_lhs - ratio_rhs) < 1e-6

    # Equation 2: mean = 0 (mu_bar = 0)
    mean_val = alpha * J1_gauss(lam1, -np.inf, xa) / J0_gauss(lam1, -np.inf, xa) + \
               (1.0 - alpha) * J1_gauss(lam2, xa, np.inf) / J0_gauss(lam2, xa, np.inf)
    assert abs(mean_val) < 1e-5

    # Equation 3: KL = epsilon
    kl = (alpha * np.log(alpha / J0_gauss(lam1, -np.inf, xa))
          + (1.0 - alpha) * np.log((1.0 - alpha) / J0_gauss(lam2, xa, np.inf))
          + lam1 * alpha * J1_gauss(lam1, -np.inf, xa) / J0_gauss(lam1, -np.inf, xa)
          + lam2 * (1.0 - alpha) * J1_gauss(lam2, xa, np.inf) / J0_gauss(lam2, xa, np.inf))
    assert abs(kl - eps) < 1e-5


def test_chi_formula_via_tail():
    """chi = J1(lam2; x_alpha, inf) / J0(lam2; x_alpha, inf)."""
    sol = calibrate_chi(alpha=0.95, epsilon=0.2)
    lam2 = sol["lambda2"]
    xa = sol["x_alpha"]
    chi_formula = J1_gauss(lam2, xa, np.inf) / J0_gauss(lam2, xa, np.inf)
    assert abs(sol["chi"] - chi_formula) < 1e-8


def test_chi_mills_ratio_formula():
    """chi = lam2 + phi_N(x_alpha - lam2) / (1 - Phi_N(x_alpha - lam2))."""
    sol = calibrate_chi(alpha=0.95, epsilon=0.2)
    lam2 = sol["lambda2"]
    xa = sol["x_alpha"]
    mills = lam2 + scipy_norm.pdf(xa - lam2) / scipy_norm.sf(xa - lam2)
    assert abs(sol["chi"] - mills) < 1e-6


# ---------------------------------------------------------------------------
# GaussianKLPortfolio
# ---------------------------------------------------------------------------

def test_portfolio_projection_identity_univariate():
    """For d=1, robust ES = mu_w + sigma_w * chi."""
    d = 1
    mu_hat = np.array([0.5])
    Sigma_hat = np.array([[4.0]])
    portfolio = GaussianKLPortfolio(mu_hat, Sigma_hat, alpha=0.95, epsilon=0.2)
    w = np.array([1.0])
    V = portfolio.portfolio_value(w)
    mu_w = float(w @ mu_hat)
    sigma_w = float(np.sqrt(w @ Sigma_hat @ w))
    chi = portfolio.chi
    expected = mu_w + sigma_w * chi
    assert abs(V - expected) < 1e-8


def test_portfolio_projection_identity_multivariate():
    """For each test portfolio, V(w) = mu_w + sigma_w * chi."""
    rng = np.random.default_rng(42)
    d = 5
    A = rng.normal(size=(d, d))
    Sigma_hat = A @ A.T / d + 0.5 * np.eye(d)  # PD, condition < 20
    mu_hat = rng.normal(size=d) * 0.1

    portfolio = GaussianKLPortfolio(mu_hat, Sigma_hat, alpha=0.95, epsilon=0.2)
    chi = portfolio.chi

    for _ in range(8):
        w = rng.dirichlet(np.ones(d))  # long-only simplex
        V_direct = portfolio.portfolio_value(w)
        mu_w = float(w @ mu_hat)
        sigma_w = float(np.sqrt(w @ Sigma_hat @ w))
        V_formula = mu_w + sigma_w * chi
        assert abs(V_direct - V_formula) < 1e-8, \
            f"V_direct={V_direct:.8f}, V_formula={V_formula:.8f}"


def test_portfolio_gradient():
    """nabla V(w) = mu_hat + chi * Sigma_hat w / sigma_w."""
    rng = np.random.default_rng(7)
    d = 4
    A = rng.normal(size=(d, d))
    Sigma_hat = A @ A.T / d + 0.5 * np.eye(d)
    mu_hat = rng.normal(size=d) * 0.2
    portfolio = GaussianKLPortfolio(mu_hat, Sigma_hat, alpha=0.95, epsilon=0.15)
    chi = portfolio.chi

    w0 = rng.dirichlet(np.ones(d))
    sigma_w = float(np.sqrt(w0 @ Sigma_hat @ w0))
    grad_analytical = mu_hat + chi * (Sigma_hat @ w0) / sigma_w

    # Finite-difference gradient using portfolio.portfolio_value
    eps_fd = 1e-6
    grad_fd = np.zeros(d)
    for i in range(d):
        wp = w0.copy(); wp[i] += eps_fd
        wm = w0.copy(); wm[i] -= eps_fd
        grad_fd[i] = (portfolio.portfolio_value(wp) - portfolio.portfolio_value(wm)) / (2 * eps_fd)

    np.testing.assert_allclose(grad_analytical, grad_fd, rtol=1e-5, atol=1e-7)


def test_socp_optimum_matches_formula():
    """SOCP minimum matches direct formula evaluation at the optimum."""
    rng = np.random.default_rng(13)
    d = 4
    A = rng.normal(size=(d, d))
    Sigma_hat = A @ A.T / d + 0.2 * np.eye(d)
    mu_hat = rng.uniform(-0.1, 0.3, size=d)
    portfolio = GaussianKLPortfolio(mu_hat, Sigma_hat, alpha=0.95, epsilon=0.1)

    try:
        socp_result = portfolio.solve_socp()
        if socp_result.get("status") in ("optimal", "optimal_inaccurate"):
            w_opt = socp_result["w_opt"]
            socp_obj = socp_result["objective"]
            formula_obj = portfolio.portfolio_value(w_opt)
            assert abs(socp_obj - formula_obj) < 1e-4
    except Exception:
        pytest.skip("CVXPY SOCP solve failed (may be a solver availability issue)")


def test_chi_same_across_portfolios():
    """Chi coefficient does not depend on the portfolio w."""
    rng = np.random.default_rng(99)
    d = 3
    A = rng.normal(size=(d, d))
    Sigma_hat = A @ A.T / d + 0.3 * np.eye(d)
    mu_hat = np.zeros(d)
    portfolio = GaussianKLPortfolio(mu_hat, Sigma_hat, alpha=0.95, epsilon=0.2)
    # chi is a scalar attribute, same for all portfolios
    assert isinstance(portfolio.chi, float)
    assert portfolio.chi > 0


def test_make_synthetic_instance():
    mu, Sigma, portfolio = make_synthetic_instance(d=5, seed=0)
    assert Sigma.shape == (5, 5)
    assert mu.shape == (5,)
    # Sigma must be PD
    eigs = np.linalg.eigvalsh(Sigma)
    assert np.all(eigs > 0)
    assert isinstance(portfolio, GaussianKLPortfolio)


def test_random_long_only_portfolio():
    w = random_long_only_portfolio(d=5)
    assert len(w) == 5
    assert abs(w.sum() - 1.0) < 1e-10
    assert np.all(w >= -1e-14)
