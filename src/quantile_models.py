"""
quantile_models.py
==================
Quantile-space worst-case spectral risk models.

Three models are implemented:
  A. CentralMomentModel  – central kappa-moment ambiguity
  B. WassersteinESModel  – Wasserstein ball + ES floor
  C. MeanVarianceESBandModel – mean-variance + two-sided ES band

A standalone ``numerical_validation_cvxpy`` function provides a CVXPY-based
discretised check for all three models.
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq, fsolve, root_scalar
from typing import Callable

import cvxpy as cp

from special_functions import (
    A0_phi,
    sigma_phi,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_grid(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Return midpoint quadrature nodes and uniform weights on (0,1)."""
    u = (np.arange(1, n + 1) - 0.5) / n
    w = np.ones(n) / n
    return u, w


def _phi_integral(phi_func: Callable, a: float, b: float) -> float:
    """Numerical integral of phi_func over [a, b]."""
    val, _ = quad(phi_func, a, b, limit=200)
    return val


# ---------------------------------------------------------------------------
# Part A: Central-moment ambiguity model
# ---------------------------------------------------------------------------

class CentralMomentModel:
    """Worst-case spectral risk under a kappa-th central-moment constraint.

    The distribution set is
        M = {Q : int_0^1 Q du = mu, E_Q[|X-mu|^kappa] <= m_kappa}.

    The worst-case risk measure is
        R* = sup_{Q in M} int_0^1 phi(u) Q(u) du.

    Parameters
    ----------
    phi_func : callable
        Spectrum phi(u), u in (0,1). Must satisfy int phi = 1.
    mu : float
        Mean constraint.
    m_kappa : float
        Bound on the kappa-th central moment (> 0).
    kappa : float
        Moment order (>= 2).
    n_grid : int
        Number of midpoint quadrature nodes.
    """

    def __init__(
        self,
        phi_func: Callable[[np.ndarray], np.ndarray],
        mu: float,
        m_kappa: float,
        kappa: float,
        n_grid: int = 1000,
    ) -> None:
        assert kappa >= 2, "kappa must be >= 2"
        assert m_kappa > 0, "m_kappa must be positive"
        self.phi_func = phi_func
        self.mu = mu
        self.m_kappa = m_kappa
        self.kappa = kappa
        self.n_grid = n_grid
        self.u_grid, self.weights = _make_grid(n_grid)
        self.phi_vals = phi_func(self.u_grid)

    # ------------------------------------------------------------------
    def _F(self, gamma1: float) -> float:
        """Root equation for the Lagrange multiplier gamma1.

        F(gamma1) = int_0^1 |phi(u)-gamma1|^{1/(kappa-1)} sign(phi(u)-gamma1) du.
        """
        kappa = self.kappa
        exp = 1.0 / (kappa - 1.0)
        diff = self.phi_vals - gamma1
        integrand = np.abs(diff) ** exp * np.sign(diff)
        return float(np.dot(self.weights, integrand))

    def solve(self) -> dict:
        """Compute the worst-case quantile function and risk value.

        Returns
        -------
        dict with keys:
            gamma1_star, lambda1_star, Q_star (array), R_star
        """
        kappa = self.kappa
        phi = self.phi_vals
        w = self.weights

        # Step 1: solve F(gamma1) = 0
        # F is strictly decreasing; bracket search
        phi_min, phi_max = float(phi.min()), float(phi.max())
        # Evaluate near the boundaries to get a bracket
        f_lo = self._F(phi_min - 1.0)
        f_hi = self._F(phi_max + 1.0)
        assert f_lo > 0 and f_hi < 0, (
            "Cannot bracket root for gamma1; check phi_func."
        )
        gamma1_star = brentq(self._F, phi_min - 1.0, phi_max + 1.0, xtol=1e-12)

        # Step 2: compute lambda1*
        exp_inner = kappa / (kappa - 1.0)
        diff = phi - gamma1_star
        inner_integral = float(np.dot(w, np.abs(diff) ** exp_inner))

        lambda1_star = (
            (1.0 / kappa)
            * (inner_integral / self.m_kappa) ** ((kappa - 1.0) / kappa)
        )

        # Step 3: Q*(u)
        exp_Q = 1.0 / (kappa - 1.0)
        factor = (1.0 / (kappa * lambda1_star)) ** exp_Q
        Q_star = self.mu + factor * np.abs(diff) ** exp_Q * np.sign(diff)

        # Step 4: R*
        R_star = self.mu + (self.m_kappa ** (1.0 / kappa)) * (inner_integral ** ((kappa - 1.0) / kappa))

        # Verify Q* is monotone (phi is non-decreasing → Q* is non-decreasing)
        dQ = np.diff(Q_star)
        assert np.all(dQ >= -1e-8 * np.abs(Q_star[:-1]).mean()), \
            "Q_star is not monotone — check phi_func."

        return {
            "gamma1_star": gamma1_star,
            "lambda1_star": lambda1_star,
            "Q_star": Q_star,
            "R_star": R_star,
        }

    def mean_variance_case(self, sigma: float) -> dict:
        """Analytical mean-variance case (kappa=2).

        The worst-case quantile function is
            Q*(u) = mu + (sigma/sigma_phi) * (phi(u) - 1)
        and the worst-case risk is R* = mu + sigma * sigma_phi.

        If phi is the ES spectrum at level alpha, then
            R* = mu + sigma * sqrt(alpha / (1-alpha)).

        Parameters
        ----------
        sigma : float
            Standard-deviation budget (> 0).

        Returns
        -------
        dict with keys: sigma_phi, Q_star, R_star
        """
        sp = sigma_phi(self.phi_vals, self.weights)
        Q_star = self.mu + (sigma / sp) * (self.phi_vals - 1.0)
        R_star = self.mu + sigma * sp
        return {"sigma_phi": sp, "Q_star": Q_star, "R_star": R_star}

    def verify_kkt(self, sol: dict) -> dict:
        """Check KKT conditions for the solution.

        Returns
        -------
        dict of residuals (all should be close to zero or satisfy inequalities)
        """
        Q = sol["Q_star"]
        w = self.weights

        mean_res = float(np.dot(w, Q)) - self.mu
        moment_val = float(np.dot(w, np.abs(Q - self.mu) ** self.kappa))
        moment_res = moment_val - self.m_kappa   # should be ~0 (binding)
        mono_ok = bool(np.all(np.diff(Q) >= -1e-8))

        return {
            "mean_residual": mean_res,
            "moment_binding_residual": moment_res,
            "Q_monotone": mono_ok,
        }


# ---------------------------------------------------------------------------
# Part B: Wasserstein + ES stress model
# ---------------------------------------------------------------------------

class WassersteinESModel:
    """Worst-case spectral risk over a Wasserstein ball with an ES floor.

    Primal problem:
        max_{Q} int phi(u) Q(u) du
        s.t.   (int (Q-Q_G)^2 du)^{1/2} <= epsilon      [Wasserstein]
               (1/(1-alpha)) int_{alpha}^1 Q(u) du >= c  [ES floor]

    Parameters
    ----------
    phi_func : callable
        Risk spectrum phi(u).
    Q_G_func : callable
        Reference quantile function Q_G(u), e.g. Q_G(u) = -log(1-u).
    alpha : float
        ES confidence level.
    epsilon : float
        Wasserstein radius (> 0).
    c : float
        ES floor level.
    n_grid : int
        Number of quadrature nodes.
    """

    def __init__(
        self,
        phi_func: Callable,
        alpha: float,
        epsilon: float,
        c: float,
        n_grid: int = 2000,
        Q_G_func: Callable = None,
    ) -> None:
        # Default reference quantile: standard exponential Q_G(u) = -ln(1-u)
        self.Q_G_func = Q_G_func if Q_G_func is not None else (lambda u: -np.log(1.0 - u))
        self.phi_func = phi_func
        self.alpha = alpha
        self.epsilon = epsilon
        self.c = c
        self.n_grid = n_grid

        self.u_grid, self.weights = _make_grid(n_grid)
        self.phi_vals = phi_func(self.u_grid)
        self.Q_G_vals = self.Q_G_func(self.u_grid)

        # Pre-compute key scalars
        w = self.weights
        u = self.u_grid
        alpha = self.alpha
        self._B = float(np.dot(w, self.phi_vals ** 2))    # int phi^2
        self._A = float(np.dot(w[u >= alpha], self.phi_vals[u >= alpha]))  # int_{alpha}^1 phi
        self._c_G = (
            float(np.dot(w[u >= alpha], self.Q_G_vals[u >= alpha])) / (1.0 - alpha)
        )

    def compute_threshold(self) -> dict:
        """Compute c_dagger and feasibility bound.

        c_dagger is the threshold above which both constraints are active.
        The ES floor is slack for c <= c_dagger.

        Returns
        -------
        dict with keys: c_G, A, B, c_dagger, c_max
        """
        A, B = self._A, self._B
        alpha = self.alpha
        eps = self.epsilon
        c_G = self._c_G
        c_dagger = c_G + eps * A / ((1.0 - alpha) * np.sqrt(B))
        c_max = c_G + eps / np.sqrt(1.0 - alpha)
        return {"c_G": c_G, "A": A, "B": B, "c_dagger": c_dagger, "c_max": c_max}

    def _solve_at(self, c: float, epsilon: float) -> dict:
        """Compute optimal multipliers and Q* for given (c, epsilon)."""
        alpha = self.alpha
        A, B = self._A, self._B
        c_G = self._c_G
        thresh = self.compute_threshold()
        c_dagger = c_G + epsilon * A / ((1.0 - alpha) * np.sqrt(B))
        c_max = c_G + epsilon / np.sqrt(1.0 - alpha)

        feasible = c <= c_max + 1e-12
        if not feasible:
            return {"feasible": False, "R_star": np.nan}

        phi = self.phi_vals
        Q_G = self.Q_G_vals
        w = self.weights
        u = self.u_grid

        mask = u >= alpha

        if c <= c_dagger + 1e-14:
            # Regime 1: ES constraint is slack
            lambda_c = 0.0
            lambda_w = np.sqrt(B) / (2.0 * epsilon)
        else:
            # Regime 2: both constraints active
            D = (1.0 - alpha) * (c - c_G) / epsilon

            def _residual(lam_c: float) -> float:
                B_c = B + 2.0 * lam_c * A / (1.0 - alpha) + lam_c ** 2 / (1.0 - alpha)
                return D * np.sqrt(B_c) - (A + lam_c)

            # Bracket: at lam_c=0, residual = D*sqrt(B) - A > 0 (since c > c_dagger)
            # As lam_c -> inf, sqrt(B_c) ~ lam_c/sqrt(1-alpha), so residual ~ D*lam_c/sqrt(1-alpha) - lam_c
            # This is > 0 if D > sqrt(1-alpha).  We need to find upper bound.
            lam_c_hi = 10.0 * max(A, 1.0)
            while _residual(lam_c_hi) > 0:
                lam_c_hi *= 10
            lambda_c = brentq(_residual, 0.0, lam_c_hi, xtol=1e-12)
            B_c_star = B + 2.0 * lambda_c * A / (1.0 - alpha) + lambda_c ** 2 / (1.0 - alpha)
            lambda_w = np.sqrt(B_c_star) / (2.0 * epsilon)

        # Q*(u) = Q_G(u) + [phi(u) + lambda_c/(1-alpha) * 1{u>=alpha}] / (2*lambda_w)
        psi = phi.copy()
        psi[mask] = psi[mask] + lambda_c / (1.0 - alpha)
        Q_star = Q_G + psi / (2.0 * lambda_w)

        # R* = int phi * Q_G du + (1/(2*lambda_w)) * [B + lambda_c*A/(1-alpha)]
        base = float(np.dot(w, phi * Q_G))
        correction = (B + lambda_c * A / (1.0 - alpha)) / (2.0 * lambda_w)
        R_star = base + correction

        return {
            "feasible": True,
            "lambda_c": lambda_c,
            "lambda_w": lambda_w,
            "Q_star": Q_star,
            "R_star": R_star,
            "regime": 1 if lambda_c < 1e-12 else 2,
        }

    def solve(self) -> dict:
        """Solve at the stored (c, epsilon) parameters."""
        return self._solve_at(self.c, self.epsilon)

    def figure1_sweep(
        self,
        c_range: np.ndarray | None = None,
        eps_range: np.ndarray | None = None,
    ) -> dict:
        """Generate Figure 1 sweep data.

        Panel (a): sweep c with fixed epsilon=0.35.
        Panel (b): sweep epsilon with fixed c=4.05.

        Parameters
        ----------
        c_range : array, optional
            c values for panel (a).  Defaults to linspace(c_G, c_max, 200).
        eps_range : array, optional
            epsilon values for panel (b).  Defaults to linspace(0, 0.5, 200).

        Returns
        -------
        dict with keys:
            panel_a: {c_vals, R_vals, c_dagger, c_max, regime}
            panel_b: {eps_vals, R_vals, eps_threshold}
        """
        thresh = self.compute_threshold()
        c_G, c_max = thresh["c_G"], thresh["c_max"]
        c_dagger = thresh["c_dagger"]

        # Panel (a): sweep c
        if c_range is None:
            c_range = np.linspace(c_G, c_max * 0.9999, 200)

        R_a, regime_a = [], []
        for cv in c_range:
            res = self._solve_at(cv, self.epsilon)
            R_a.append(res["R_star"] if res["feasible"] else np.nan)
            regime_a.append(res.get("regime", 0) if res["feasible"] else 0)

        # Panel (b): sweep epsilon
        if eps_range is None:
            eps_range = np.linspace(0.01, 0.6, 200)

        c_fixed = 4.05
        R_b = []
        for eps in eps_range:
            # Recompute c_G and c_dagger for this epsilon
            res = self._solve_at(c_fixed, eps)
            R_b.append(res["R_star"] if res["feasible"] else np.nan)

        return {
            "panel_a": {
                "c_vals": c_range,
                "R_vals": np.array(R_a),
                "c_dagger": c_dagger,
                "c_max": c_max,
                "regime": np.array(regime_a),
            },
            "panel_b": {
                "eps_vals": eps_range,
                "R_vals": np.array(R_b),
            },
        }

    def verify_kkt(self, sol: dict) -> dict:
        """Verify KKT conditions for the solution.

        Returns
        -------
        dict of residuals
        """
        if not sol.get("feasible", True):
            return {"error": "infeasible"}

        Q = sol["Q_star"]
        Q_G = self.Q_G_vals
        w = self.weights
        u = self.u_grid
        alpha = self.alpha
        eps = self.epsilon
        mask = u >= alpha

        wass_val = np.sqrt(float(np.dot(w, (Q - Q_G) ** 2)))
        wass_res = wass_val - eps  # should be <=0 (or ==0 if active)

        es_val = float(np.dot(w[mask], Q[mask])) / (1.0 - alpha)
        es_res = es_val - self.c  # >=0 (floor)

        lambda_c = sol.get("lambda_c", 0.0)
        cs_wass = (wass_val - eps) * sol["lambda_w"]  # complementary slackness
        cs_es = es_res * lambda_c

        return {
            "wasserstein_norm": wass_val,
            "wasserstein_residual": wass_res,
            "es_value": es_val,
            "es_floor_slack": es_res,
            "cs_wasserstein": cs_wass,
            "cs_es": cs_es,
        }


# ---------------------------------------------------------------------------
# Part C: Mean-variance + two-sided ES band model
# ---------------------------------------------------------------------------

class MeanVarianceESBandModel:
    """Worst-case spectral risk under mean-variance constraint and ES band.

    Primal problem:
        max_Q  int phi(u) Q(u) du
        s.t.   int Q(u) du = mu
               int (Q(u)-mu)^2 du <= sigma^2
               c_l <= (1/(1-alpha)) int_{alpha}^1 Q(u) du <= c_u

    Parameters
    ----------
    phi_func : callable
        Risk spectrum phi(u).
    mu : float
        Mean constraint.
    sigma : float
        Standard-deviation budget.
    alpha : float
        ES confidence level.
    c_l : float
        ES floor.
    c_u : float
        ES cap.
    n_grid : int
        Number of quadrature nodes.
    """

    def __init__(
        self,
        phi_func: Callable,
        mu: float,
        sigma: float,
        alpha: float,
        c_l: float,
        c_u: float,
        n_grid: int = 2000,
    ) -> None:
        self.phi_func = phi_func
        self.mu = mu
        self.sigma = sigma
        self.alpha = alpha
        self.c_l = c_l
        self.c_u = c_u
        self.n_grid = n_grid

        self.u_grid, self.weights = _make_grid(n_grid)
        self.phi_vals = phi_func(self.u_grid)

    # ------------------------------------------------------------------
    def compute_benchmark(self) -> dict:
        """Compute the unconstrained mean-variance optimal Q_diamond.

        Returns
        -------
        dict with keys: sigma_phi, Q_diamond, A0, bar_c, M_alpha
        """
        phi = self.phi_vals
        w = self.weights
        u = self.u_grid
        mu, sigma, alpha = self.mu, self.sigma, self.alpha

        sp = sigma_phi(phi, w)
        Q_diamond = mu + (sigma / sp) * (phi - 1.0)

        A0 = A0_phi(phi, w, alpha, u)
        bar_c = mu + sigma * A0 / sp
        M_alpha = mu + sigma * np.sqrt(alpha / (1.0 - alpha))

        return {
            "sigma_phi": sp,
            "Q_diamond": Q_diamond,
            "A0": A0,
            "bar_c": bar_c,
            "M_alpha": M_alpha,
        }

    # ------------------------------------------------------------------
    def _es_of(self, Q: np.ndarray) -> float:
        """Compute ES at level alpha of quantile function Q on the grid."""
        w = self.weights
        u = self.u_grid
        mask = u >= alpha if (alpha := self.alpha) else slice(None)
        mask = u >= self.alpha
        return float(np.dot(w[mask], Q[mask])) / (1.0 - self.alpha)

    def _mean_of(self, Q: np.ndarray) -> float:
        return float(np.dot(self.weights, Q))

    def _variance_of(self, Q: np.ndarray) -> float:
        return float(np.dot(self.weights, (Q - self.mu) ** 2))

    # ------------------------------------------------------------------
    def _psi_lam(self, lam: float) -> np.ndarray:
        """psi_lam(u) = (phi(u)-1) + lam*(1{u>=alpha}/(1-alpha) - 1)."""
        phi = self.phi_vals
        u = self.u_grid
        alpha = self.alpha
        mask = u >= alpha
        psi = phi - 1.0
        psi[mask] += lam / (1.0 - alpha)
        psi -= lam   # subtract lam everywhere (so that int psi du = 0)
        return psi

    def _T(self, lam: float, bm: dict) -> float:
        """ES of Q*(lam) when floor is active.

        T(lam) = mu + sigma * (A0 + lam*alpha/(1-alpha)) /
                 sqrt(sigma_phi^2 + 2*lam*A0 + lam^2*alpha/(1-alpha))
        """
        A0 = bm["A0"]
        sp = bm["sigma_phi"]
        alpha = self.alpha
        num = A0 + lam * alpha / (1.0 - alpha)
        den = np.sqrt(sp ** 2 + 2.0 * lam * A0 + lam ** 2 * alpha / (1.0 - alpha))
        return self.mu + self.sigma * num / den

    # ------------------------------------------------------------------
    def _build_Q_plateau(
        self,
        t1: float,
        t2: float,
    ) -> tuple[np.ndarray | None, float, float, float]:
        """Build Q* for a plateau in [t1, t2].

        Works for both interior plateau (t2 < 1) and right-boundary
        plateau (t2 = 1, meaning Q*(u) = q_p for all u >= t1).

        Returns (Q, lambda1, lambda_u, gamma1) or (None, ...) on failure.
        """
        phi_func = self.phi_func
        alpha = self.alpha
        mu, sigma = self.mu, self.sigma
        u = self.u_grid
        phi_v = self.phi_vals

        phi_t1 = float(phi_func(t1))

        # lambda_u = (1-alpha)*(phi(t2)-phi(t1)) when t2 < 1.
        # When t2 = 1 (right-boundary), there is no "above" region so
        # the Lagrange multiplier for the ES must be inferred differently.
        # In both cases, the KKT condition means lambda_u = (1-alpha)*(phi(t2)-phi(t1))
        # but when t2=1, Q* = q_p on [t1,1] so there is no smooth above region.
        phi_t2 = float(phi_func(t2))
        lam_u = (1.0 - alpha) * (phi_t2 - phi_t1)

        phi_int = _phi_integral

        def phi2_int(a: float, b: float) -> float:
            v, _ = quad(lambda x: phi_func(x) ** 2, a, b, limit=200)
            return v

        # Mean constraint: gamma1 = int_0^t1 phi + (t2-t1)*phi(t1) + int_t2^1 (phi - lam_u/(1-alpha))
        # Note: if t2 = 1, the last term is 0.
        gamma1 = (
            phi_int(phi_func, 0.0, t1)
            + (t2 - t1) * phi_t1
            + phi_int(phi_func, t2, 1.0)
            - lam_u * (1.0 - t2) / (1.0 - alpha)
        )

        # Variance numerator N = 4*lambda1^2*sigma^2
        I_below = (
            phi2_int(0.0, t1)
            - 2.0 * gamma1 * phi_int(phi_func, 0.0, t1)
            + gamma1 ** 2 * t1
        )
        plat = (t2 - t1) * (phi_t1 - gamma1) ** 2
        if t2 < 1.0 - 1e-12:
            gam_above = gamma1 + lam_u / (1.0 - alpha)
            I_above = (
                phi2_int(t2, 1.0)
                - 2.0 * gam_above * phi_int(phi_func, t2, 1.0)
                + gam_above ** 2 * (1.0 - t2)
            )
        else:
            I_above = 0.0

        N = I_below + plat + I_above
        if N <= 1e-20:
            return None, np.nan, np.nan, np.nan
        lam1 = np.sqrt(N) / (2.0 * sigma)

        q_p = mu + (phi_t1 - gamma1) / (2.0 * lam1)
        Q = np.empty_like(u)
        m1 = u <= t1
        m2 = (u > t1) & (u <= t2)
        m3 = u > t2
        Q[m1] = mu + (phi_v[m1] - gamma1) / (2.0 * lam1)
        Q[m2] = q_p
        if t2 < 1.0 - 1e-12:
            gam_above = gamma1 + lam_u / (1.0 - alpha)
            Q[m3] = mu + (phi_v[m3] - gam_above) / (2.0 * lam1)
        # else: m3 is empty
        return Q, lam1, lam_u, gamma1

    def _find_t2_for_interior(self, t1: float) -> float | None:
        """Find t2 in (alpha, 1) such that Pi(t2) = 0 (normal-cone condition)."""
        phi_func = self.phi_func
        alpha = self.alpha
        phi_t1 = float(phi_func(t1))

        def _G(t2: float) -> float:
            I1, _ = quad(lambda u: phi_func(u) - phi_t1, t1, alpha, limit=200)
            phi_t2 = float(phi_func(t2))
            I2, _ = quad(lambda u: phi_func(u) - phi_t2, alpha, t2, limit=200)
            return I1 + I2

        G1 = _G(1.0 - 1e-9)
        if G1 >= 0:
            return None
        try:
            return brentq(_G, alpha + 1e-9, 1.0 - 1e-9, xtol=1e-10)
        except ValueError:
            return None

    def _find_t1_min_interior(self) -> float | None:
        """Find the minimum t1 such that an interior plateau solution exists.

        Returns the t1 at which G(t1, 1) = 0 (i.e., t2 just touches 1).
        """
        alpha = self.alpha
        phi_func = self.phi_func

        def _G_at1(t1: float) -> float:
            phi_t1 = float(phi_func(t1))
            I1, _ = quad(lambda u: phi_func(u) - phi_t1, t1, alpha, limit=200)
            phi_1 = float(phi_func(1.0 - 1e-9))
            I2, _ = quad(lambda u: phi_func(u) - phi_1, alpha, 1.0 - 1e-9, limit=200)
            return I1 + I2

        # Search for sign change in [0, alpha)
        t1_test = np.linspace(1e-3, alpha - 1e-3, 50)
        g_vals = np.array([_G_at1(t) for t in t1_test])
        idx = np.where(np.diff(np.sign(g_vals)) < 0)[0]
        if len(idx) == 0:
            return None
        i = idx[0]
        try:
            return brentq(_G_at1, t1_test[i], t1_test[i + 1], xtol=1e-8)
        except ValueError:
            return None

    def _solve_case3_interior(
        self, bm: dict
    ) -> tuple[np.ndarray, float, float, float, float] | None:
        """Case 3a: interior plateau (t1 in (0,alpha), t2 in (alpha,1)).

        Returns (Q_star, lambda1, lambda_u, gamma1, R_star) or None.
        """
        alpha = self.alpha
        c_u = self.c_u
        w = self.weights

        # Find t1_min: the smallest t1 for which an interior t2 exists
        t1_min = self._find_t1_min_interior()
        if t1_min is None:
            return None

        def _es_residual(t1: float) -> float:
            t2 = self._find_t2_for_interior(t1)
            if t2 is None:
                return np.nan
            Q, lam1, lam_u, gamma1 = self._build_Q_plateau(t1, t2)
            if Q is None:
                return np.nan
            return self._es_of(Q) - c_u

        # Sweep t1 in (t1_min, alpha) — valid range
        t1_lo = t1_min + 1e-5
        t1_hi = alpha - 1e-5
        t1_vals = np.linspace(t1_lo, t1_hi, 60)
        res_vals = np.array([_es_residual(t) for t in t1_vals])

        # Drop nans before sign change detection
        valid = ~np.isnan(res_vals)
        if valid.sum() < 2:
            return None
        tv, rv = t1_vals[valid], res_vals[valid]

        # Find −→+ sign change (ES residual goes from negative to positive as t1 ↑)
        signs = np.sign(rv)
        idx = np.where(np.diff(signs) > 0)[0]
        if len(idx) == 0:
            return None

        i = idx[0]
        t1_star = brentq(_es_residual, tv[i], tv[i + 1], xtol=1e-10)
        t2_star = self._find_t2_for_interior(t1_star)
        if t2_star is None:
            return None
        Q_star, lam1_star, lam_u_star, gamma1_star = self._build_Q_plateau(t1_star, t2_star)
        if Q_star is None:
            return None

        R_star = float(np.dot(w, self.phi_vals * Q_star))
        return Q_star, lam1_star, lam_u_star, gamma1_star, R_star

    def _solve_case3_right_boundary(
        self,
    ) -> tuple[np.ndarray, float, float, float, float] | None:
        """Case 3b: right-boundary plateau (plateau extends to u=1, t2→1).

        Q*(u) = h_below(u)  for u in [0, t1]
        Q*(u) = q_p         for u in [t1, 1]

        Here lambda_u = 0 (no ES-above-alpha penalisation needed since the
        plateau absorbs the entire right tail), and the KKT condition at t1
        requires h_below(t1) = q_p.

        Returns (Q_star, lambda1, lambda_u=0, gamma1, R_star) or None.
        """
        c_u = self.c_u
        alpha = self.alpha
        w = self.weights

        def _es_residual_rb(t1: float) -> float:
            # t2 = 1: build Q with plateau from t1 to 1
            Q, lam1, lam_u, gamma1 = self._build_Q_plateau(t1, 1.0 - 1e-12)
            if Q is None:
                return np.nan
            return self._es_of(Q) - c_u

        t1_vals = np.linspace(1e-4, alpha - 1e-5, 80)
        res_vals = np.array([_es_residual_rb(t) for t in t1_vals])
        valid = ~np.isnan(res_vals)
        if valid.sum() < 2:
            return None
        tv, rv = t1_vals[valid], res_vals[valid]
        signs = np.sign(rv)
        idx = np.where(np.diff(signs) > 0)[0]
        if len(idx) == 0:
            return None
        i = idx[0]
        t1_star = brentq(_es_residual_rb, tv[i], tv[i + 1], xtol=1e-10)
        Q_star, lam1_star, lam_u_star, gamma1_star = self._build_Q_plateau(
            t1_star, 1.0 - 1e-12
        )
        if Q_star is None:
            return None
        R_star = float(np.dot(w, self.phi_vals * Q_star))
        return Q_star, lam1_star, 0.0, gamma1_star, R_star

    # ------------------------------------------------------------------
    def solve(self) -> dict:
        """Compute the worst-case quantile function and risk value.

        Returns
        -------
        dict with keys: Q_star, R_star, case, lambda1, lambda_l, lambda_u,
            gamma1, and diagnostics.
        """
        mu, sigma, alpha = self.mu, self.sigma, self.alpha
        c_l, c_u = self.c_l, self.c_u
        w = self.weights
        u = self.u_grid

        bm = self.compute_benchmark()
        sp = bm["sigma_phi"]
        bar_c = bm["bar_c"]
        M_alpha = bm["M_alpha"]
        A0 = bm["A0"]

        # Feasibility checks – return gracefully instead of raising
        _infeasible = {"Q_star": None, "R_star": np.nan, "case": -1, "feasible": False}
        if mu > c_u:
            return _infeasible
        if c_l > M_alpha + 1e-10:
            return _infeasible
        if c_l >= c_u:
            return _infeasible

        # Case 1: unconstrained optimum satisfies both ES constraints
        if c_l <= bar_c <= c_u:
            Q_star = bm["Q_diamond"].copy()
            R_star = float(np.dot(w, self.phi_vals * Q_star))
            return {
                "Q_star": Q_star,
                "R_star": R_star,
                "case": 1,
                "lambda1": sigma / (2.0 * sp ** 2),
                "lambda_l": 0.0,
                "lambda_u": 0.0,
                "gamma1": 1.0 - 2.0 * (sigma / (2.0 * sp ** 2)) * (-mu) if False else 1.0,
                "bar_c": bar_c,
            }

        # Case 2: ES floor is active (bar_c < c_l)
        if bar_c < c_l:
            T0 = self._T(0.0, bm)  # = bar_c < c_l
            T_large = self._T(1e6, bm)

            assert T_large > c_l - 1e-6, (
                f"ES floor {c_l} is above M_alpha={M_alpha:.4f}; infeasible."
            )

            def _T_res(lam: float) -> float:
                return self._T(lam, bm) - c_l

            lam_l_star = brentq(_T_res, 0.0, 1e8, xtol=1e-10)
            psi = self._psi_lam(lam_l_star)
            psi_norm = float(np.sqrt(np.dot(w, psi ** 2)))
            Q_star = mu + sigma * psi / psi_norm

            R_star = float(np.dot(w, self.phi_vals * Q_star))
            return {
                "Q_star": Q_star,
                "R_star": R_star,
                "case": 2,
                "lambda_l": lam_l_star,
                "lambda_u": 0.0,
                "lambda1": sigma / (2.0 * psi_norm),
                "gamma1": 1.0 - lam_l_star,
                "bar_c": bar_c,
            }

        # Case 3: ES cap is active (c_u < bar_c)
        # First try the interior plateau (c_u > c_u_dagger)
        res3 = self._solve_case3_interior(bm)
        if res3 is not None:
            Q_star, lam1, lam_u, gamma1, R_star = res3
            return {
                "Q_star": Q_star,
                "R_star": R_star,
                "case": "3_interior",
                "lambda1": lam1,
                "lambda_l": 0.0,
                "lambda_u": lam_u,
                "gamma1": gamma1,
                "bar_c": bar_c,
            }

        # Try the right-boundary plateau (c_u <= c_u_dagger)
        res3b = self._solve_case3_right_boundary()
        if res3b is not None:
            Q_star, lam1, lam_u, gamma1, R_star = res3b
            return {
                "Q_star": Q_star,
                "R_star": R_star,
                "case": "3_right_boundary",
                "lambda1": lam1,
                "lambda_l": 0.0,
                "lambda_u": lam_u,
                "gamma1": gamma1,
                "bar_c": bar_c,
            }

        # Final fallback: CVXPY (small grid, any remaining cases)
        result_cvx = numerical_validation_cvxpy(
            "mv_es_band",
            {
                "phi_func": self.phi_func,
                "mu": mu,
                "sigma": sigma,
                "alpha": alpha,
                "c_l": c_l,
                "c_u": c_u,
            },
            n_grid=200,
        )
        return {
            "Q_star": result_cvx["Q_star"],
            "R_star": result_cvx["R_star"],
            "case": "3_numerical",
            "lambda1": np.nan,
            "lambda_l": 0.0,
            "lambda_u": np.nan,
            "gamma1": np.nan,
            "bar_c": bar_c,
        }

    def normal_cone_check(
        self,
        Q_star: np.ndarray,
        lambda1: float,
        lambda_l: float,
        lambda_u: float,
        gamma1: float,
    ) -> dict:
        """Validate the normal-cone (KKT) conditions.

        g*(u) = phi(u) - gamma1 - 2*lambda1*(Q*(u)-mu)
                + (lambda_l - lambda_u)/(1-alpha) * 1{u>=alpha}
        Pi(u) = cumulative integral of g* from 0 to u.

        Parameters
        ----------
        Q_star : array
            Optimal quantile function on self.u_grid.
        lambda1, lambda_l, lambda_u, gamma1 : float
            Lagrange multipliers.

        Returns
        -------
        dict of diagnostics
        """
        phi = self.phi_vals
        w = self.weights
        u = self.u_grid
        alpha = self.alpha
        mu = self.mu
        mask = u >= alpha
        Lambda = lambda_l - lambda_u

        g_star = (
            phi
            - gamma1
            - 2.0 * lambda1 * (Q_star - mu)
        )
        g_star[mask] += Lambda / (1.0 - alpha)

        Pi = np.cumsum(g_star * w)

        # Complementary slackness: int Pi dQ* = 0
        cs = float(np.dot(Pi, np.diff(np.append(0.0, Q_star))))

        return {
            "Pi_min": float(Pi.min()),
            "Pi_max": float(Pi.max()),
            "Pi_terminal": float(Pi[-1]),
            "g_star_norm": float(np.dot(w, g_star ** 2)),
            "complementary_slackness": cs,
        }

    def figure2_sweep(self, c_u_range: np.ndarray | None = None) -> dict:
        """Sweep c_u and compute R* for each value.

        Identifies the thresholds bar_c (Case 1/3 boundary) and
        c_u_dagger (within Case 3, plateau-structure transition).

        Parameters
        ----------
        c_u_range : array, optional
            c_u values to sweep.

        Returns
        -------
        dict with keys: c_u_vals, R_vals, bar_c, cases
        """
        bm = self.compute_benchmark()
        bar_c = bm["bar_c"]

        if c_u_range is None:
            c_u_range = np.linspace(self.mu + 0.5, bar_c + 5.0, 120)

        R_vals, cases = [], []
        for cv in c_u_range:
            # Temporarily override c_u
            old = self.c_u
            self.c_u = cv
            try:
                sol = self.solve()
                R_vals.append(sol["R_star"])
                cases.append(sol["case"])
            except Exception:
                R_vals.append(np.nan)
                cases.append("error")
            finally:
                self.c_u = old

        return {
            "c_u_vals": c_u_range,
            "R_vals": np.array(R_vals),
            "bar_c": bar_c,
            "cases": cases,
        }


# ---------------------------------------------------------------------------
# Numerical validation via CVXPY
# ---------------------------------------------------------------------------

def numerical_validation_cvxpy(
    model_type: str,
    params: dict,
    n_grid: int = 80,
) -> dict:
    """Discretise and solve the worst-case risk problem with CVXPY.

    Solves on a uniform midpoint grid of size n_grid and compares against
    any analytical solution in params.

    Parameters
    ----------
    model_type : str
        One of ``'central_moment'``, ``'wasserstein_es'``, ``'mv_es_band'``.
    params : dict
        Model parameters.  Must include 'phi_func' and model-specific keys.
    n_grid : int
        Discretisation size.

    Returns
    -------
    dict with keys: Q_star, R_star, status, residuals (vs analytical)
    """
    u, w = _make_grid(n_grid)
    phi_func = params["phi_func"]
    phi = phi_func(u)

    Q = cp.Variable(n_grid)
    # Use cp.sum(cp.multiply(...)) to avoid numpy/CVXPY broadcasting issues
    objective = cp.Maximize(cp.sum(cp.multiply(w * phi, Q)))
    constraints = []

    # Monotonicity
    constraints.append(cp.diff(Q) >= 0)

    if model_type == "central_moment":
        mu = params["mu"]
        m_kappa = params["m_kappa"]
        kappa = int(params.get("kappa", 2))
        constraints.append(cp.sum(cp.multiply(w, Q)) == mu)
        if kappa == 2:
            constraints.append(
                cp.sum(cp.multiply(w, cp.square(Q - mu))) <= m_kappa
            )
        else:
            raise NotImplementedError(
                "CVXPY validation only supports kappa=2 for central_moment model."
            )

    elif model_type == "wasserstein_es":
        Q_G_func = params["Q_G_func"]
        alpha = params["alpha"]
        epsilon = params["epsilon"]
        c = params["c"]
        Q_G = Q_G_func(u)
        w_above = w * (u >= alpha).astype(float)

        # Wasserstein (L2) constraint: ||Q - Q_G||_{w,2} <= epsilon
        constraints.append(
            cp.sum(cp.multiply(w, cp.square(Q - Q_G))) <= epsilon ** 2
        )
        # ES floor
        constraints.append(
            cp.sum(cp.multiply(w_above, Q)) / (1.0 - alpha) >= c
        )

    elif model_type == "mv_es_band":
        mu = params["mu"]
        sigma = params["sigma"]
        alpha = params["alpha"]
        c_l = params["c_l"]
        c_u = params["c_u"]
        w_above = w * (u >= alpha).astype(float)

        constraints.append(cp.sum(cp.multiply(w, Q)) == mu)
        constraints.append(
            cp.sum(cp.multiply(w, cp.square(Q - mu))) <= sigma ** 2
        )
        if c_l > -np.inf:
            constraints.append(
                cp.sum(cp.multiply(w_above, Q)) / (1.0 - alpha) >= c_l
            )
        if c_u < np.inf:
            constraints.append(
                cp.sum(cp.multiply(w_above, Q)) / (1.0 - alpha) <= c_u
            )
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    prob = cp.Problem(objective, constraints)
    prob.solve(solver=cp.CLARABEL, verbose=False)

    if prob.status not in ("optimal", "optimal_inaccurate"):
        return {
            "Q_star": None,
            "R_star": np.nan,
            "status": prob.status,
            "residuals": {},
        }

    Q_star = Q.value
    R_star = float(w @ (phi * Q_star))

    # Compare with analytical if provided
    residuals = {}
    if "Q_star_analytical" in params:
        Q_an = params["Q_star_analytical"]
        if Q_an is not None and len(Q_an) == n_grid:
            residuals["Q_max_err"] = float(np.max(np.abs(Q_star - Q_an)))
    if "R_star_analytical" in params:
        R_an = params["R_star_analytical"]
        if not np.isnan(R_an):
            residuals["R_err"] = float(R_star - R_an)

    return {
        "Q_star": Q_star,
        "R_star": R_star,
        "status": prob.status,
        "residuals": residuals,
    }
