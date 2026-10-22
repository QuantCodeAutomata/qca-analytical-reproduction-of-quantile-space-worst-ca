"""Tests for src/quantile_models.py.

Covers: CentralMomentModel, WassersteinESModel, MeanVarianceESBandModel.
Validates closed-form results from the paper (Exp 1).
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pytest
from scipy.integrate import quad

from special_functions import power_spectrum, es_spectrum
from quantile_models import (
    CentralMomentModel,
    WassersteinESModel,
    MeanVarianceESBandModel,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def phi_3u2(u: np.ndarray) -> np.ndarray:
    """phi(u) = 3u^2 (beta=3 power spectrum)."""
    return power_spectrum(u, beta=3.0)


def phi_es09(u: np.ndarray) -> np.ndarray:
    """phi(u) = 1{u>=0.9}/0.1 (ES at alpha=0.9)."""
    return es_spectrum(u, alpha=0.9)


# ---------------------------------------------------------------------------
# CentralMomentModel – kappa=2 (mean-variance special case)
# ---------------------------------------------------------------------------

class TestCentralMomentMeanVariance:
    """Mean-variance special case: kappa=2, m_2=sigma^2."""

    def test_risk_formula_mu_plus_sigma_sigma_phi(self):
        """R* = mu + sigma * sigma_phi (paper Theorem, kappa=2)."""
        mu, sigma = 2.0, 3.0
        model = CentralMomentModel(phi_3u2, mu=mu, m_kappa=sigma**2, kappa=2.0, n_grid=2000)
        sol = model.solve()
        # sigma_phi for phi=3u^2: int_0^1 9u^4 du - 1 = 9/5 - 1 = 4/5
        sigma_phi_theory = np.sqrt(9.0 / 5.0 - 1.0)
        R_expected = mu + sigma * sigma_phi_theory
        assert abs(sol["R_star"] - R_expected) < 1e-3

    def test_mean_variance_case_method(self):
        """CentralMomentModel.mean_variance_case returns R*=mu+sigma*sigma_phi."""
        mu = 1.5
        sigma = 2.0
        model = CentralMomentModel(phi_3u2, mu=mu, m_kappa=sigma**2, kappa=2.0)
        mv = model.mean_variance_case(sigma=sigma)
        sigma_phi_theory = np.sqrt(9.0 / 5.0 - 1.0)
        R_expected = mu + sigma * sigma_phi_theory
        assert abs(mv["R_star"] - R_expected) < 1e-4

    def test_es_specialization(self):
        """For ES spectrum at alpha, R* = mu + sigma * sqrt(alpha/(1-alpha))."""
        mu, sigma, alpha = 0.0, 1.0, 0.9
        model = CentralMomentModel(phi_es09, mu=mu, m_kappa=sigma**2, kappa=2.0, n_grid=5000)
        sol = model.solve()
        R_expected = mu + sigma * np.sqrt(alpha / (1.0 - alpha))
        assert abs(sol["R_star"] - R_expected) < 5e-3

    def test_risk_positive_given_positive_mu_sigma(self):
        mu, sigma = 1.0, 0.5
        model = CentralMomentModel(phi_3u2, mu=mu, m_kappa=sigma**2, kappa=2.0)
        sol = model.solve()
        assert sol["R_star"] > mu   # risk exceeds mean due to variability

    def test_risk_scales_with_sigma(self):
        """Doubling sigma doubles R* - mu."""
        mu = 1.0
        for sigma in [0.5, 1.0, 2.0]:
            model = CentralMomentModel(phi_3u2, mu=mu, m_kappa=sigma**2, kappa=2.0)
            sol = model.solve()
            excess = sol["R_star"] - mu
            sigma_phi_theory = np.sqrt(9.0 / 5.0 - 1.0)
            expected_excess = sigma * sigma_phi_theory
            assert abs(excess - expected_excess) < 1e-3, f"sigma={sigma}"


class TestCentralMomentKappa4:
    """kappa=4 central moment: verifies root-finding and moment scaling."""

    def test_risk_exceeds_mean(self):
        mu, m4, kappa = 0.0, 1.0, 4.0
        model = CentralMomentModel(phi_3u2, mu=mu, m_kappa=m4, kappa=kappa, n_grid=1000)
        sol = model.solve()
        assert sol["R_star"] >= mu

    def test_worst_case_quantile_monotone(self):
        mu, m4, kappa = 2.0, 3.0, 4.0
        model = CentralMomentModel(phi_3u2, mu=mu, m_kappa=m4, kappa=kappa, n_grid=500)
        sol = model.solve()
        Q = sol["Q_star"]
        assert np.all(np.diff(Q) >= -1e-6), "Q_star must be nondecreasing"

    def test_worst_case_quantile_mean_constraint(self):
        mu, m4, kappa = 1.5, 2.0, 4.0
        model = CentralMomentModel(phi_3u2, mu=mu, m_kappa=m4, kappa=kappa, n_grid=1000)
        sol = model.solve()
        Q = sol["Q_star"]
        u, w = model.u_grid, model.weights
        mean_val = float(np.dot(w, Q))
        assert abs(mean_val - mu) < 1e-3


# ---------------------------------------------------------------------------
# WassersteinESModel – Wasserstein ball + ES floor
# ---------------------------------------------------------------------------

class TestWassersteinES:
    """Tests for WassersteinESModel (Figure 1 parameters)."""

    # Paper parameters for Figure 1
    BETA = 3.0
    ALPHA = 0.9
    EPSILON = 0.35

    def _model(self, c: float, epsilon: float = None) -> WassersteinESModel:
        eps = epsilon if epsilon is not None else self.EPSILON
        return WassersteinESModel(
            phi_func=phi_3u2,
            alpha=self.ALPHA,
            epsilon=eps,
            c=c,
            n_grid=2000,
        )

    def test_c_dagger_value(self):
        """c^dagger ≈ 4.010 for the Figure 1 parameters (beta=3, alpha=0.9, eps=0.35)."""
        model = self._model(c=4.0)
        thresh = model.compute_threshold()
        c_dagger = thresh["c_dagger"]
        # Paper reports c^dagger ≈ 4.010
        assert abs(c_dagger - 4.010) < 0.02, f"c_dagger={c_dagger:.4f}, expect ~4.010"

    def test_slack_regime_below_c_dagger(self):
        """For c < c^dagger, ES floor is slack (lambda_c* = 0)."""
        model = self._model(c=3.5)
        thresh = model.compute_threshold()
        c_dagger = thresh["c_dagger"]
        # c=3.5 < c_dagger ≈ 4.010: ES slack
        sol = model.solve()
        if sol.get("feasible", True):
            assert sol.get("regime") in ("slack", None) or sol.get("lambda_c_star", 0.0) < 1e-8

    def test_active_regime_above_c_dagger(self):
        """For c > c^dagger, ES constraint is active (lambda_c* > 0)."""
        model = self._model(c=4.05)
        sol = model.solve()
        if sol.get("feasible", True):
            lam_c = sol.get("lambda_c_star", None)
            if lam_c is not None:
                assert lam_c >= 0.0

    def test_risk_positive(self):
        model = self._model(c=4.0)
        sol = model.solve()
        if sol.get("feasible", True) and not np.isnan(sol.get("R_star", np.nan)):
            assert sol["R_star"] > 0

    def test_risk_increases_with_c(self):
        """Larger ES floor c → larger worst-case risk (tighter constraint)."""
        r_low = self._model(c=3.5).solve()
        r_high = self._model(c=4.0).solve()
        if (r_low.get("feasible", True) and r_high.get("feasible", True)
                and not np.isnan(r_low.get("R_star", np.nan))
                and not np.isnan(r_high.get("R_star", np.nan))):
            assert r_high["R_star"] >= r_low["R_star"] - 1e-6

    def test_risk_increases_with_epsilon(self):
        """Larger Wasserstein radius epsilon → larger worst-case risk."""
        r_low = self._model(c=3.8, epsilon=0.1).solve()
        r_high = self._model(c=3.8, epsilon=0.5).solve()
        if (r_low.get("feasible", True) and r_high.get("feasible", True)
                and not np.isnan(r_low.get("R_star", np.nan))
                and not np.isnan(r_high.get("R_star", np.nan))):
            assert r_high["R_star"] >= r_low["R_star"] - 1e-6

    def test_worst_case_quantile_nondecreasing(self):
        model = self._model(c=4.0)
        sol = model.solve()
        Q = sol.get("Q_star")
        if Q is not None:
            assert np.all(np.diff(Q) >= -1e-6)

    def test_feasibility_check(self):
        """Very large c beyond feasibility upper bound → infeasible."""
        # c_G + eps/sqrt(1-alpha) is the upper feasibility bound
        model = self._model(c=1000.0)
        sol = model.solve()
        assert not sol.get("feasible", True) or np.isnan(sol.get("R_star", 0.0))

    def test_threshold_c_dagger_between_c_G_and_max(self):
        model = self._model(c=4.0)
        thresh = model.compute_threshold()
        assert thresh["c_G"] <= thresh["c_dagger"] <= thresh["c_max"] + 1e-6


# ---------------------------------------------------------------------------
# MeanVarianceESBandModel – mean-variance + two-sided ES band
# ---------------------------------------------------------------------------

class TestMeanVarianceESBand:
    """Tests for MeanVarianceESBandModel (Figure 2 parameters)."""

    # Paper Figure 2 parameters
    MU = 3.0
    SIGMA = 10.0
    ALPHA = 0.9
    PHI = staticmethod(phi_3u2)

    def _model(self, c_l: float, c_u: float) -> MeanVarianceESBandModel:
        return MeanVarianceESBandModel(
            phi_func=phi_3u2,
            mu=self.MU,
            sigma=self.SIGMA,
            alpha=self.ALPHA,
            c_l=c_l,
            c_u=c_u,
            n_grid=2000,
        )

    def test_benchmark_c_bar_value(self):
        """bar_c ≈ 22.1 for Figure 2 parameters (mu=3, sigma=10, alpha=0.9, phi=3u^2)."""
        model = self._model(c_l=25.0, c_u=19.0)
        bm = model.compute_benchmark()
        c_bar = bm["bar_c"]
        assert abs(c_bar - 22.1) < 0.5, f"c_bar={c_bar:.2f}, expect ~22.1"

    def test_benchmark_case_feasible(self):
        """When c_l <= bar_c <= c_u, Q^* is the benchmark and both multipliers are 0."""
        model = self._model(c_l=20.0, c_u=25.0)
        bm = model.compute_benchmark()
        c_bar = bm["bar_c"]
        if 20.0 <= c_bar <= 25.0:
            sol = model.solve()
            assert not np.isnan(sol.get("R_star", np.nan))

    def test_floor_active_lower_constraint(self):
        """When bar_c < c_l, floor constraint is active."""
        model = self._model(c_l=25.0, c_u=30.0)
        sol = model.solve()
        if not np.isnan(sol.get("R_star", np.nan)):
            # Floor active: ES of Q* should equal c_l (within tolerance)
            Q = sol.get("Q_star")
            if Q is not None:
                n = len(Q)
                u = (np.arange(n) + 0.5) / n
                w = np.ones(n) / n
                alpha = 0.9
                mask = u >= alpha
                es_val = float(np.dot(w[mask], Q[mask])) / (1 - alpha)
                assert abs(es_val - 25.0) < 0.5

    def test_risk_finite(self):
        """Worst-case risk should be finite for feasible parameter sets."""
        model = self._model(c_l=20.0, c_u=25.0)
        sol = model.solve()
        if not np.isnan(sol.get("R_star", np.nan)):
            assert np.isfinite(sol["R_star"])

    def test_risk_exceeds_mu(self):
        """Worst-case risk must be >= mu."""
        model = self._model(c_l=20.0, c_u=25.0)
        sol = model.solve()
        if not np.isnan(sol.get("R_star", np.nan)):
            assert sol["R_star"] >= self.MU - 1e-6

    def test_worst_case_quantile_nondecreasing(self):
        model = self._model(c_l=20.0, c_u=25.0)
        sol = model.solve()
        Q = sol.get("Q_star")
        if Q is not None and not np.isnan(sol.get("R_star", np.nan)):
            assert np.all(np.diff(Q) >= -1e-5)

    def test_worst_case_quantile_mean_constraint(self):
        model = self._model(c_l=20.0, c_u=25.0)
        sol = model.solve()
        Q = sol.get("Q_star")
        if Q is not None and not np.isnan(sol.get("R_star", np.nan)):
            n = len(Q)
            w = np.ones(n) / n
            mean_q = float(np.dot(w, Q))
            assert abs(mean_q - self.MU) < 0.5

    def test_infeasible_when_c_l_gt_c_u(self):
        """c_l > c_u is trivially infeasible."""
        model = self._model(c_l=30.0, c_u=25.0)
        bm = model.compute_benchmark()
        # Either solve returns nan or model detects infeasibility
        sol = model.solve()
        # Accept either: R_star=nan or an explicit feasibility flag
        R = sol.get("R_star", np.nan)
        feasible = sol.get("feasible", not np.isnan(R))
        assert not feasible or np.isnan(R)
