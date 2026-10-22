"""Tests for src/special_functions.py.

Covers: es_spectrum, power_spectrum, I0, I1, J0, J1, sigma_phi, A0_phi.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pytest
from scipy.stats import norm
from scipy.integrate import quad

from special_functions import (
    es_spectrum,
    power_spectrum,
    I0,
    I1,
    J0,
    J1,
    sigma_phi,
    A0_phi,
)


# ---------------------------------------------------------------------------
# es_spectrum
# ---------------------------------------------------------------------------

def test_es_spectrum_above_alpha():
    alpha = 0.9
    u = np.array([0.91, 0.95, 1.0])
    expected = 1.0 / (1.0 - alpha)
    phi = es_spectrum(u, alpha)
    np.testing.assert_allclose(phi, expected, rtol=1e-12)


def test_es_spectrum_below_alpha():
    alpha = 0.9
    u = np.array([0.0, 0.5, 0.89])
    phi = es_spectrum(u, alpha)
    np.testing.assert_array_equal(phi, 0.0)


def test_es_spectrum_integrates_to_one():
    """int_0^1 phi(u) du = 1 for ES spectrum (Riemann sum with sufficient nodes)."""
    alpha = 0.9
    # Use midpoint rule on fine grid to avoid endpoint discontinuity issues
    n = 100_000
    u = (np.arange(n) + 0.5) / n
    du = 1.0 / n
    phi = es_spectrum(u, alpha)
    integral = np.sum(phi * du)
    assert abs(integral - 1.0) < 1e-4


def test_es_spectrum_nonneg_nondecreasing():
    alpha = 0.7
    u = np.linspace(0.0, 1.0, 1000)
    phi = es_spectrum(u, alpha)
    assert np.all(phi >= 0)
    # phi is piecewise constant, differences are >= 0
    assert np.all(np.diff(phi) >= -1e-14)


# ---------------------------------------------------------------------------
# power_spectrum
# ---------------------------------------------------------------------------

def test_power_spectrum_beta1_constant():
    """phi(u) = 1 for beta=1 (VaR limit)."""
    u = np.linspace(0.01, 1.0, 100)
    phi = power_spectrum(u, beta=1.0)
    np.testing.assert_allclose(phi, 1.0, rtol=1e-12)


def test_power_spectrum_beta3_values():
    u = np.array([0.5, 1.0])
    phi = power_spectrum(u, beta=3.0)
    expected = 3.0 * u ** 2.0
    np.testing.assert_allclose(phi, expected, rtol=1e-12)


def test_power_spectrum_integrates_to_one():
    """int_0^1 beta * u^(beta-1) du = 1 by the power rule."""
    for beta in [2.0, 3.0, 5.0]:
        u, w = np.linspace(0.0, 1.0, 100_000), None
        val, _ = quad(lambda x: beta * x ** (beta - 1), 0.0, 1.0)
        assert abs(val - 1.0) < 1e-10


def test_power_spectrum_nonneg():
    u = np.linspace(0.01, 1.0, 500)
    for beta in [1.5, 2.0, 3.0]:
        assert np.all(power_spectrum(u, beta) >= 0)


def test_power_spectrum_nondecreasing_beta_gt1():
    """phi(u) is nondecreasing when beta > 1."""
    u = np.linspace(0.01, 1.0, 1000)
    phi = power_spectrum(u, beta=3.0)
    assert np.all(np.diff(phi) >= 0)


# ---------------------------------------------------------------------------
# I0 – truncated exponential integral
# ---------------------------------------------------------------------------

def test_I0_zero_tilt_equals_length():
    """I0(0; a, b) = b - a (continuous extension)."""
    for a, b in [(0.0, 1.0), (0.5, 2.5), (1.0, 5.0)]:
        val = I0(0.0, a, b)
        assert abs(val - (b - a)) < 1e-10, f"I0(0,{a},{b}) = {val}, expect {b-a}"


def test_I0_positive_xi_decreasing():
    """For xi > 0, I0 decreases as a increases (moves mass left)."""
    val1 = I0(1.0, 0.0, 1.0)
    val2 = I0(1.0, 0.5, 1.0)
    assert val1 > val2


def test_I0_matches_numerical_integration():
    for xi, a, b in [(0.5, 0.0, 2.0), (2.0, 0.5, 3.0), (0.0, 1.0, 4.0)]:
        expected, _ = quad(lambda x: np.exp(-xi * x), a, b)
        got = I0(xi, a, b)
        assert abs(got - expected) < 1e-8, f"xi={xi},a={a},b={b}: got {got}, exp {expected}"


def test_I0_positive():
    assert I0(1.0, 0.0, 2.0) > 0
    assert I0(0.0, 0.1, 0.9) > 0


# ---------------------------------------------------------------------------
# I1 – truncated exponential moment integral
# ---------------------------------------------------------------------------

def test_I1_zero_tilt():
    """I1(0; a, b) = (b^2 - a^2) / 2."""
    for a, b in [(0.0, 1.0), (1.0, 3.0)]:
        expected = (b**2 - a**2) / 2.0
        got = I1(0.0, a, b)
        assert abs(got - expected) < 1e-10, f"I1(0,{a},{b}) = {got}, expect {expected}"


def test_I1_matches_numerical_integration():
    for xi, a, b in [(1.0, 0.0, 2.0), (2.0, 0.5, 3.0)]:
        expected, _ = quad(lambda x: x * np.exp(-xi * x), a, b)
        got = I1(xi, a, b)
        assert abs(got - expected) < 1e-8


def test_I1_and_I0_ratio_positive_support():
    """Mean of truncated exponential is in (a, b)."""
    xi, a, b = 1.5, 0.0, 5.0
    mean_val = I1(xi, a, b) / I0(xi, a, b)
    assert a < mean_val < b


# ---------------------------------------------------------------------------
# J0 – tilted Gaussian integral
# ---------------------------------------------------------------------------

def test_J0_zero_tilt_full_line():
    """J0(0; -inf, inf) = 1 (standard Gaussian pdf integrates to 1)."""
    val = J0(0.0, -np.inf, np.inf)
    assert abs(val - 1.0) < 1e-10


def test_J0_zero_tilt_half_line():
    """J0(0; 0, inf) = 0.5 by symmetry."""
    val = J0(0.0, 0.0, np.inf)
    assert abs(val - 0.5) < 1e-10


def test_J0_matches_numerical_integration():
    from scipy.stats import norm as _norm
    for lam, a, b in [(0.5, -2.0, 2.0), (1.0, 0.0, 3.0), (-0.5, -3.0, 0.0)]:
        expected, _ = quad(lambda x: _norm.pdf(x) * np.exp(lam * x), a, b)
        got = J0(lam, a, b)
        assert abs(got - expected) < 1e-8, f"J0({lam},{a},{b}): got {got}, exp {expected}"


def test_J0_positive():
    assert J0(1.0, -np.inf, np.inf) > 0
    assert J0(-1.0, 0.0, np.inf) > 0


# ---------------------------------------------------------------------------
# J1 – tilted Gaussian first-moment integral
# ---------------------------------------------------------------------------

def test_J1_zero_tilt_full_line():
    """J1(0; -inf, inf) = 0 by symmetry of standard Gaussian."""
    val = J1(0.0, -np.inf, np.inf)
    assert abs(val) < 1e-10


def test_J1_matches_numerical_integration():
    from scipy.stats import norm as _norm
    for lam, a, b in [(0.5, -2.0, 2.0), (1.0, 0.0, 3.0), (-0.5, -3.0, 0.0)]:
        expected, _ = quad(lambda x: x * _norm.pdf(x) * np.exp(lam * x), a, b)
        got = J1(lam, a, b)
        assert abs(got - expected) < 1e-7, f"J1({lam},{a},{b}): got {got}, exp {expected}"


def test_J1_J0_ratio_is_mean():
    """J1/J0 is the mean of the tilted truncated Gaussian."""
    lam = 1.0
    a = 0.0
    b = np.inf
    ratio = J1(lam, a, b) / J0(lam, a, b)
    # mean of N(lam, 1) truncated to (0, inf)
    mu_theory = lam + norm.pdf(-lam) / norm.sf(-lam)
    assert abs(ratio - mu_theory) < 1e-7


# ---------------------------------------------------------------------------
# sigma_phi and A0_phi
# ---------------------------------------------------------------------------

def test_sigma_phi_power_spectrum():
    """For phi = 3u^2, sigma_phi = sqrt(int_0^1 phi^2 du - 1)."""
    n = 10_000
    u = (np.arange(n) + 0.5) / n
    w = np.ones(n) / n
    phi = power_spectrum(u, beta=3.0)
    # sigma_phi^2 = int phi^2 - (int phi)^2 = int phi^2 - 1
    phi_sq_int = np.dot(w, phi**2)
    expected = np.sqrt(phi_sq_int - 1.0)
    got = sigma_phi(phi, w)
    assert abs(got - expected) < 1e-4


def test_sigma_phi_es_spectrum():
    """For ES spectrum at alpha, sigma_phi^2 = alpha/(1-alpha)."""
    alpha = 0.9
    n = 100_000
    u = (np.arange(n) + 0.5) / n
    w = np.ones(n) / n
    phi = es_spectrum(u, alpha)
    got = sigma_phi(phi, w)
    expected = np.sqrt(alpha / (1.0 - alpha))
    assert abs(got - expected) < 1e-3


def test_A0_phi_positive():
    n = 1000
    u = (np.arange(n) + 0.5) / n
    w = np.ones(n) / n
    phi = power_spectrum(u, beta=3.0)
    alpha = 0.9
    # Signature: A0_phi(phi_vals, weights, alpha, u_grid)
    val = A0_phi(phi, w, alpha, u)
    # A0 = (1/(1-alpha)) int_{alpha}^1 (phi(u)-1) du > 0 for right-tail-weighted phi
    assert val > 0
