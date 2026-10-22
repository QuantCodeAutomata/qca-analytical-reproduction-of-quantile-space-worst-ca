"""
special_functions.py
====================
Shared mathematical utilities for quantile-space and distribution-space
worst-case spectral risk models.
"""

import numpy as np
from scipy.stats import norm


# ---------------------------------------------------------------------------
# Spectrum functions
# ---------------------------------------------------------------------------

def es_spectrum(u: np.ndarray, alpha: float) -> np.ndarray:
    """Expected-Shortfall (ES/CVaR) spectrum.

    Parameters
    ----------
    u : array_like
        Probability levels in [0, 1].
    alpha : float
        Confidence level in (0, 1).

    Returns
    -------
    np.ndarray
        phi(u) = 1/(1-alpha) * 1{u >= alpha}.
    """
    u = np.asarray(u, dtype=float)
    return np.where(u >= alpha, 1.0 / (1.0 - alpha), 0.0)


def power_spectrum(u: np.ndarray, beta: float) -> np.ndarray:
    """Power (Kusuoka) spectrum.

    Parameters
    ----------
    u : array_like
        Probability levels in (0, 1].
    beta : float
        Shape parameter > 0.  beta=1 recovers the identity (VaR).

    Returns
    -------
    np.ndarray
        phi(u) = beta * u^(beta-1).
    """
    u = np.asarray(u, dtype=float)
    return beta * u ** (beta - 1.0)


# ---------------------------------------------------------------------------
# I0, I1 – exponentially tilted integrals
# ---------------------------------------------------------------------------

def I0(xi: float, a: float, b: float) -> float:
    r"""Integral of exp(-xi*x) from a to b.

    .. math::
        I_0(\xi; a, b) = \int_a^b e^{-\xi x}\,dx

    Continuous extension at xi=0 gives b-a.

    Parameters
    ----------
    xi : float
        Tilt parameter.
    a, b : float
        Integration limits.

    Returns
    -------
    float
    """
    if abs(xi) < 1e-14:
        return b - a
    return (np.exp(-xi * a) - np.exp(-xi * b)) / xi


def I1(xi: float, a: float, b: float) -> float:
    r"""Integral of x*exp(-xi*x) from a to b.

    .. math::
        I_1(\xi; a, b) = \int_a^b x\,e^{-\xi x}\,dx

    Continuous extension at xi=0 gives (b^2-a^2)/2.

    Parameters
    ----------
    xi : float
        Tilt parameter.
    a, b : float
        Integration limits.

    Returns
    -------
    float
    """
    if abs(xi) < 1e-14:
        return (b ** 2 - a ** 2) / 2.0
    # Antiderivative: -(x/xi + 1/xi^2)*exp(-xi*x)
    def _antideriv(x: float) -> float:
        return -(x / xi + 1.0 / xi ** 2) * np.exp(-xi * x)
    return _antideriv(b) - _antideriv(a)


# ---------------------------------------------------------------------------
# J0, J1 – Gaussian-tilted integrals
# ---------------------------------------------------------------------------

def J0(lam: float, a: float, b: float) -> float:
    r"""Integral of phi_N(x)*exp(lam*x) from a to b.

    .. math::
        J_0(\lambda; a, b)
            = \int_a^b \varphi(x)\,e^{\lambda x}\,dx
            = e^{\lambda^2/2}\bigl[\Phi(b-\lambda)-\Phi(a-\lambda)\bigr]

    where phi_N is the standard-normal pdf and Phi the CDF.

    Parameters
    ----------
    lam : float
        Tilt parameter.
    a, b : float
        Integration limits (use -np.inf / np.inf for unbounded).

    Returns
    -------
    float
    """
    scale = np.exp(0.5 * lam ** 2)
    return scale * (norm.cdf(b - lam) - norm.cdf(a - lam))


def J1(lam: float, a: float, b: float) -> float:
    r"""Integral of x*phi_N(x)*exp(lam*x) from a to b.

    Derived via integration by parts:
    .. math::
        J_1(\lambda; a, b)
            = \varphi(a)\,e^{\lambda a} - \varphi(b)\,e^{\lambda b}
              + \lambda\,J_0(\lambda; a, b)

    Parameters
    ----------
    lam : float
        Tilt parameter.
    a, b : float
        Integration limits (use -np.inf / np.inf for unbounded).

    Returns
    -------
    float
    """
    fa = norm.pdf(a) * np.exp(lam * a) if np.isfinite(a) else 0.0
    fb = norm.pdf(b) * np.exp(lam * b) if np.isfinite(b) else 0.0
    return fa - fb + lam * J0(lam, a, b)


# ---------------------------------------------------------------------------
# Grid-based summary statistics
# ---------------------------------------------------------------------------

def sigma_phi(phi_vals: np.ndarray, weights: np.ndarray) -> float:
    r"""Weighted L2 norm of spectrum minus 1.

    .. math::
        \sigma_\phi = \sqrt{\sum_i w_i\,\phi_i^2 - 1}

    This equals ||phi - 1||_2 when int phi(u) du = 1, because
    ||phi||^2 - 2*int phi + 1 = ||phi||^2 - 1.

    Parameters
    ----------
    phi_vals : array_like
        Spectrum evaluated on the quadrature grid.
    weights : array_like
        Quadrature weights summing to 1.

    Returns
    -------
    float
    """
    phi_vals = np.asarray(phi_vals, dtype=float)
    weights = np.asarray(weights, dtype=float)
    val = np.dot(weights, phi_vals ** 2) - 1.0
    assert val >= -1e-10, f"sigma_phi: negative radicand {val:.3e}"
    return float(np.sqrt(max(val, 0.0)))


def A0_phi(
    phi_vals: np.ndarray,
    weights: np.ndarray,
    alpha: float,
    u_grid: np.ndarray,
) -> float:
    r"""ES-type integral of (phi - 1) above the alpha quantile.

    .. math::
        A_0 = \frac{1}{1-\alpha}\sum_{u_i \ge \alpha} w_i\,(\phi_i - 1)

    Parameters
    ----------
    phi_vals : array_like
        Spectrum evaluated on the quadrature grid.
    weights : array_like
        Quadrature weights summing to 1.
    alpha : float
        Confidence level.
    u_grid : array_like
        Quadrature nodes in [0, 1].

    Returns
    -------
    float
    """
    phi_vals = np.asarray(phi_vals, dtype=float)
    weights = np.asarray(weights, dtype=float)
    u_grid = np.asarray(u_grid, dtype=float)
    mask = u_grid >= alpha
    return float(np.dot(weights[mask], phi_vals[mask] - 1.0) / (1.0 - alpha))
