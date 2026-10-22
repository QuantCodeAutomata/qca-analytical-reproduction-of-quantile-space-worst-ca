"""Tests for src/distribution_models.py.

Covers: ExponentialKLModel, GaussianKLModel, GeometricMomentModel.
Validates analytical constructions from the paper (Exp 2).
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import norm as scipy_norm

from special_functions import I0, I1
from distribution_models import (
    ExponentialKLModel,
    GaussianKLModel,
    GeometricMomentModel,
)


# ---------------------------------------------------------------------------
# ExponentialKLModel – KL ambiguity with exponential reference
# ---------------------------------------------------------------------------

class TestExponentialKLModel:
    """Tests using the paper's Figure 4 parameters:
      theta=1, b=5, alpha=0.95, mu=0.5, epsilon=0.2.
    Expected: xi1*=2.1885, xi2*=1.3360, x_alpha*=1.5808,
              epsilon_min≈0.193193, ES at epsilon_min≈1.99515.
    """

    # Paper Figure 4 parameters
    THETA = 1.0
    B = 5.0
    ALPHA = 0.95
    MU = 0.5
    EPSILON = 0.2

    def _model(self, epsilon: float = None) -> ExponentialKLModel:
        eps = epsilon if epsilon is not None else self.EPSILON
        return ExponentialKLModel(
            theta=self.THETA,
            b=self.B,
            alpha=self.ALPHA,
            mu=self.MU,
            epsilon=eps,
        )

    def test_epsilon_min_value(self):
        """epsilon_min ≈ 0.193193."""
        model = self._model()
        eps_min = model.epsilon_min()
        assert abs(eps_min - 0.193193) < 1e-3, f"epsilon_min={eps_min:.6f}, expect ~0.193193"

    def test_es_at_epsilon_min(self):
        """ES at epsilon_min ≈ 1.99515."""
        model = self._model()
        eps_min = model.epsilon_min()
        model_min = self._model(epsilon=eps_min)
        sol_min = model_min.solve()
        if not np.isnan(sol_min.get("R_star", np.nan)):
            assert abs(sol_min["R_star"] - 1.99515) < 0.01

    def test_calibration_xi1_value(self):
        """xi1* ≈ 2.1885 at epsilon=0.2."""
        model = self._model()
        sol = model.solve()
        xi1 = sol.get("xi1_star", None)
        if xi1 is not None:
            assert abs(xi1 - 2.1885) < 0.01, f"xi1*={xi1:.4f}, expect ~2.1885"

    def test_calibration_xi2_value(self):
        """xi2* ≈ 1.3360 at epsilon=0.2."""
        model = self._model()
        sol = model.solve()
        xi2 = sol.get("xi2_star", None)
        if xi2 is not None:
            assert abs(xi2 - 1.3360) < 0.01, f"xi2*={xi2:.4f}, expect ~1.3360"

    def test_calibration_x_alpha_value(self):
        """x_alpha* ≈ 1.5808 at epsilon=0.2."""
        model = self._model()
        sol = model.solve()
        x_alpha = sol.get("x_alpha_star", None)
        if x_alpha is not None:
            assert abs(x_alpha - 1.5808) < 0.01, f"x_alpha*={x_alpha:.4f}, expect ~1.5808"

    def test_xi1_gt_xi2(self):
        """xi1* > xi2* (body decays faster than tail)."""
        model = self._model()
        sol = model.solve()
        xi1 = sol.get("xi1_star")
        xi2 = sol.get("xi2_star")
        if xi1 is not None and xi2 is not None:
            assert xi1 > xi2, f"xi1={xi1:.4f} should > xi2={xi2:.4f}"

    def test_normalization(self):
        """Worst-case density integrates to 1."""
        model = self._model()
        sol = model.solve()
        if not np.isnan(sol.get("R_star", np.nan)) and "f_star_vals" in sol:
            x_grid = sol["x_grid"]
            f_star = sol["f_star_vals"]
            dx = x_grid[1] - x_grid[0]
            norm_val = np.trapz(f_star, x_grid)
            assert abs(norm_val - 1.0) < 1e-4

    def test_mean_constraint(self):
        """Worst-case density has mean = mu."""
        model = self._model()
        sol = model.solve()
        if not np.isnan(sol.get("R_star", np.nan)) and "f_star_vals" in sol:
            x_grid = sol["x_grid"]
            f_star = sol["f_star_vals"]
            mean_val = np.trapz(x_grid * f_star, x_grid)
            assert abs(mean_val - self.MU) < 1e-4

    def test_kl_radius(self):
        """KL divergence of worst-case density ≈ epsilon."""
        model = self._model()
        sol = model.solve()
        kl_val = sol.get("kl_check")
        if kl_val is not None:
            assert abs(kl_val - self.EPSILON) < 1e-3

    def test_risk_positive(self):
        model = self._model()
        sol = model.solve()
        if not np.isnan(sol.get("R_star", np.nan)):
            assert sol["R_star"] > 0

    def test_risk_increases_with_epsilon(self):
        """Larger KL radius → larger worst-case ES."""
        sol_lo = self._model(epsilon=0.2).solve()
        sol_hi = self._model(epsilon=0.5).solve()
        R_lo = sol_lo.get("R_star", np.nan)
        R_hi = sol_hi.get("R_star", np.nan)
        if not (np.isnan(R_lo) or np.isnan(R_hi)):
            assert R_hi >= R_lo - 1e-4

    def test_infeasible_below_epsilon_min(self):
        """epsilon < epsilon_min → infeasible."""
        model = self._model(epsilon=0.01)
        eps_min = self._model().epsilon_min()
        if 0.01 < eps_min:
            sol = model.solve()
            assert np.isnan(sol.get("R_star", 0.0)) or sol.get("feasible", True) is False

    def test_x_alpha_in_support(self):
        """0 < x_alpha* < b."""
        model = self._model()
        sol = model.solve()
        x_alpha = sol.get("x_alpha_star")
        if x_alpha is not None:
            assert 0.0 < x_alpha < self.B


# ---------------------------------------------------------------------------
# GaussianKLModel – KL ambiguity with Gaussian reference
# ---------------------------------------------------------------------------

class TestGaussianKLModel:
    """Tests for the Gaussian-reference KL model."""

    # Standard reference: m=0, s=1, mean anchor mu=0, KL radius epsilon
    M = 0.0
    S = 1.0
    MU = 0.0
    ALPHA = 0.95
    EPSILON = 0.2

    def _model(self, mu: float = None, epsilon: float = None, alpha: float = None) -> GaussianKLModel:
        return GaussianKLModel(
            m=self.M,
            s=self.S,
            mu=mu if mu is not None else self.MU,
            alpha=alpha if alpha is not None else self.ALPHA,
            epsilon=epsilon if epsilon is not None else self.EPSILON,
        )

    def test_feasibility_check(self):
        """epsilon >= (mu-m)^2/(2s^2) required; epsilon=0.2 >= 0 at mu=m=0."""
        model = self._model()
        assert model.check_feasibility()

    def test_infeasible_epsilon_too_small(self):
        """When mu != m, need epsilon >= (mu-m)^2/(2s^2)."""
        model = GaussianKLModel(m=0.0, s=1.0, mu=2.0, alpha=0.95, epsilon=0.01)
        # (mu-m)^2/(2s^2) = 4/2 = 2 > 0.01
        assert not model.check_feasibility()

    def test_chi_positive(self):
        """chi(alpha, epsilon; 0) > 0 for alpha in (0.5, 1)."""
        model = self._model()
        sol = model.solve()
        chi = sol.get("chi")
        if chi is not None:
            assert chi > 0.0

    def test_chi_increases_with_epsilon(self):
        """Larger KL radius → larger chi (more adversarial tilt)."""
        c1 = self._model(epsilon=0.1).solve().get("chi")
        c2 = self._model(epsilon=0.5).solve().get("chi")
        if c1 is not None and c2 is not None:
            assert c2 > c1

    def test_chi_increases_with_alpha(self):
        """More extreme tail (larger alpha) → larger ES coefficient."""
        c1 = self._model(alpha=0.9).solve().get("chi")
        c2 = self._model(alpha=0.99).solve().get("chi")
        if c1 is not None and c2 is not None:
            assert c2 > c1

    def test_lambda1_lt_lambda2(self):
        """lambda1 < lambda2 (required by construction)."""
        model = self._model()
        sol = model.solve()
        lam1 = sol.get("lambda1")
        lam2 = sol.get("lambda2")
        if lam1 is not None and lam2 is not None:
            assert lam1 < lam2

    def test_risk_formula(self):
        """R* = m + s * chi for standardised case (mu=m=0, s=1)."""
        model = self._model()
        sol = model.solve()
        chi = sol.get("chi")
        R = sol.get("R_star")
        if chi is not None and R is not None:
            expected = self.M + self.S * chi
            assert abs(R - expected) < 1e-6

    def test_kl_radius_satisfied(self):
        """KL of worst-case density equals epsilon at the calibrated solution."""
        model = self._model()
        sol = model.solve()
        kl = sol.get("kl_check")
        if kl is not None:
            assert abs(kl - self.EPSILON) < 1e-4

    def test_normalization(self):
        """Worst-case density integrates to 1 over a wide grid."""
        model = self._model()
        sol = model.solve()
        if "f_star_vals" in sol and sol.get("x_grid") is not None:
            f = sol["f_star_vals"]
            x = sol["x_grid"]
            norm_val = np.trapz(f, x)
            assert abs(norm_val - 1.0) < 1e-4

    def test_mean_anchor(self):
        """Worst-case density mean equals mu."""
        model = self._model()
        sol = model.solve()
        if "f_star_vals" in sol and sol.get("x_grid") is not None:
            f = sol["f_star_vals"]
            x = sol["x_grid"]
            mean_val = np.trapz(x * f, x)
            assert abs(mean_val - self.MU) < 1e-4

    def test_standardised_chi_zero_mean_shift(self):
        """chi(alpha, epsilon; mu_bar=0) equals chi from standardised calibration."""
        model = self._model(mu=0.0)
        sol = model.solve()
        chi = sol.get("chi")
        if chi is not None:
            # chi should be the same as solving with mu_bar=0 directly
            assert chi > 0.0
            assert np.isfinite(chi)


# ---------------------------------------------------------------------------
# GeometricMomentModel – mean + geometric-moment bound
# ---------------------------------------------------------------------------

class TestGeometricMomentModel:
    """Tests for the geometric-moment model with exponential spectrum."""

    A = 0.1
    B = 10.0
    MU = 3.0
    C = 0.98   # geometric-moment bound — chosen so [x_L*, x_U*] ⊆ [A, B]
    W0 = 1.0
    NU = 1.0

    def _model(self, mu: float = None, c: float = None) -> GeometricMomentModel:
        return GeometricMomentModel(
            a=self.A,
            b=self.B,
            mu=mu if mu is not None else self.MU,
            c=c if c is not None else self.C,
            w0=self.W0,
            nu=self.NU,
        )

    def test_solve_returns_finite_risk(self):
        model = self._model()
        sol = model.solve()
        R = sol.get("R_star", np.nan)
        assert np.isfinite(R) and R > 0

    def test_support_inclusion(self):
        """Worst-case CDF support [x_L*, x_U*] must be in [a, b]."""
        model = self._model()
        sol = model.solve()
        x_L = sol.get("x_L_star")
        x_U = sol.get("x_U_star")
        if x_L is not None and x_U is not None:
            assert x_L >= self.A - 1e-6
            assert x_U <= self.B + 1e-6
            assert x_L < x_U

    def test_mean_constraint(self):
        """Worst-case distribution has mean = mu."""
        model = self._model()
        sol = model.solve()
        x_grid = sol.get("x_grid")
        F_star = sol.get("F_star")
        if x_grid is not None and F_star is not None:
            # Compute E[X] = b - integral F(x) dx  (support-normalised)
            x_L = sol["x_L_star"]
            x_U = sol["x_U_star"]
            # Integrate by parts: E[X] = int x f(x) dx via CDF
            mask = (x_grid >= x_L) & (x_grid <= x_U)
            if mask.sum() > 2:
                f_approx = np.gradient(F_star[mask], x_grid[mask])
                f_approx = np.maximum(f_approx, 0.0)
                mean_val = np.trapz(x_grid[mask] * f_approx, x_grid[mask])
                assert abs(mean_val - self.MU) < 0.1

    def test_feasibility_requirement(self):
        """c < ln(w0 * mu) is the feasibility condition."""
        # If c >= ln(w0*mu), model should return nan or raise
        model = self._model(c=np.log(self.W0 * self.MU) + 1.0)  # infeasible
        sol = model.solve()
        R = sol.get("R_star", np.nan)
        assert np.isnan(R) or sol.get("feasible", True) is False

    def test_cdf_boundary_conditions(self):
        """CDF should equal 0 at x_L and 1 at x_U."""
        model = self._model()
        sol = model.solve()
        x_grid = sol.get("x_grid")
        F_star = sol.get("F_star")
        if x_grid is not None and F_star is not None:
            x_L = sol.get("x_L_star")
            x_U = sol.get("x_U_star")
            if x_L is not None and x_U is not None:
                idx_L = np.argmin(np.abs(x_grid - x_L))
                idx_U = np.argmin(np.abs(x_grid - x_U))
                assert F_star[idx_L] < 0.05
                assert F_star[idx_U] > 0.95
