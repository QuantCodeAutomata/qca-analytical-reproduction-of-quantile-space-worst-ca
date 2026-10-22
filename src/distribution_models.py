"""
distribution_models.py
=======================
Distribution-space worst-case spectral risk models.

  A (stub). PartialMomentModel  – source text corrupted; best-effort implementation.
  B. GeometricMomentModel       – mean + geometric-moment (dilogarithm-based) model.
  C. ExponentialKLModel         – KL ambiguity with exponential reference density.
  D. GaussianKLModel            – KL ambiguity with Gaussian reference density.
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq, fsolve
from scipy.stats import norm, expon
import mpmath

from special_functions import I0, I1, J0, J1


# ---------------------------------------------------------------------------
# Part A: PartialMomentModel – stub (source text corrupted)
# ---------------------------------------------------------------------------

class PartialMomentModel:
    """Worst-case spectral risk with partial-moment constraints.

    NOTE
    ----
    The source theorem text for this model is corrupted (garbled symbols in
    the critical formula section).  The implementation below follows the
    available CDF representation, which takes the piecewise-affine form
    suggested by the surrounding context, with best-effort parameter recovery.

    Parameters
    ----------
    a, b : float
        Support limits of the loss distribution.
    mu : float
        Mean constraint.
    s1, s2 : float
        Left and right semi-deviation bounds.
    beta : float
        Shape parameter controlling the spectrum tilt.
    """

    def __init__(
        self,
        a: float,
        b: float,
        mu: float,
        s1: float,
        s2: float,
        beta: float,
    ) -> None:
        self.a = a
        self.b = b
        self.mu = mu
        self.s1 = s1
        self.s2 = s2
        self.beta = beta

    def solve(self) -> dict:
        """Return a best-effort worst-case CDF (piecewise affine).

        The inferred structure places mass on at most three atoms/intervals
        determined by mu, s1, s2, a, b.  Without the original formula this
        is only an approximation.

        Returns
        -------
        dict with keys: x_grid, F_star, R_star (nan – unknown spectrum),
            note (explanation string).
        """
        a, b, mu = self.a, self.b, self.mu
        s1, s2 = self.s1, self.s2

        # Inferred CDF: three-point distribution on {a, mu_tilde, b}
        # where mu_tilde is in [mu-s1, mu+s2], chosen to match mean.
        # Weights p_a, p_m, p_b > 0 with p_a + p_m + p_b = 1
        # and p_a*a + p_m*mu_tilde + p_b*b = mu.
        # Semi-deviations: p_a*(mu-a) <= s1, p_b*(b-mu) <= s2.
        # This is the two-point extreme case of the Markov/Chebyshev bound.
        p_a = min(s1 / (mu - a), 1.0) if mu > a else 0.0
        p_b = min(s2 / (b - mu), 1.0) if mu < b else 0.0
        p_m = max(1.0 - p_a - p_b, 0.0)
        mu_tilde = (mu - p_a * a - p_b * b) / p_m if p_m > 1e-14 else mu

        x_grid = np.array([a, mu_tilde, b])
        F_star = np.array([p_a, p_a + p_m, 1.0])

        return {
            "x_grid": x_grid,
            "F_star": F_star,
            "R_star": np.nan,
            "note": (
                "PartialMomentModel: source formula corrupted; "
                "result is a three-point best-effort CDF."
            ),
        }


# ---------------------------------------------------------------------------
# Part B: GeometricMomentModel
# ---------------------------------------------------------------------------

class GeometricMomentModel:
    """Worst-case spectral risk under a mean and geometric-moment constraint.

    The risk spectrum is the exponential spectrum
        phi(u) = nu * exp(nu*u) / (exp(nu) - 1),   u in [0, 1].

    The feasible set enforces a mean condition and a geometric (log-moment)
    constraint encoded through the dilogarithm; see equation (42) of the
    source paper.

    Parameters
    ----------
    mu : float
        Mean of the loss distribution.
    c : float
        Geometric-moment bound (right-hand side of the dilogarithm equation).
    w0 : float
        Positive weight parameter.
    nu : float
        Shape parameter of the exponential spectrum (> 0).
    a, b : float
        Support limits of the loss distribution.
    """

    def __init__(
        self,
        mu: float,
        c: float,
        w0: float,
        nu: float,
        a: float,
        b: float,
    ) -> None:
        assert nu > 0, "nu must be positive"
        assert w0 > 0, "w0 must be positive"
        self.mu = mu
        self.c = c
        self.w0 = w0
        self.nu = nu
        self.a = a
        self.b = b

        nu_ = nu
        self._phi0 = nu_ / (np.exp(nu_) - 1.0)          # phi_0
        self._phi1 = nu_ * np.exp(nu_) / (np.exp(nu_) - 1.0)   # phi_1

    def _m(self, eta: float) -> float:
        """m(eta) = nu + ln((eta - phi0) / (eta - phi1))."""
        return self.nu + np.log((eta - self._phi0) / (eta - self._phi1))

    def _equation42(self, eta1: float) -> float:
        """Residual of the calibration equation (42).

        ln(w0 * nu * mu / m(eta)) + [Li2(phi1/eta) - Li2(phi0/eta)] / nu - c = 0
        """
        if eta1 <= self._phi1 + 1e-12:
            return np.inf
        m_val = self._m(eta1)
        if m_val <= 0:
            return np.inf
        term1 = np.log(self.w0 * self.nu * self.mu / m_val)
        # Dilogarithm via mpmath
        li2_phi1 = float(mpmath.polylog(2, self._phi1 / eta1))
        li2_phi0 = float(mpmath.polylog(2, self._phi0 / eta1))
        term2 = (li2_phi1 - li2_phi0) / self.nu
        return term1 + term2 - self.c

    def solve(self) -> dict:
        """Solve for the worst-case CDF and risk measure.

        Feasibility condition: c < ln(w0 * mu).  If violated, the problem
        is infeasible (the moment constraint is too tight).

        Returns
        -------
        dict with keys:
            eta1_star, zeta1_star, x_L, x_U,
            x_grid (array), F_star (array), R_star
        """
        phi0, phi1 = self._phi0, self._phi1
        nu, mu, w0, c = self.nu, self.mu, self.w0, self.c

        # Feasibility: as eta → ∞, LHS → ln(w0*mu).  Need c < ln(w0*mu).
        lim_val = np.log(w0 * mu)
        if c >= lim_val - 1e-10:
            return {"R_star": np.nan, "feasible": False}

        # Bracket: eta1 in (phi1, phi1 + large)
        # f(phi1+eps) → -inf (f_lo < 0)
        # f(eta_hi) → lim_val - c > 0 for large enough eta_hi
        eta1_lo = phi1 + 1e-8
        eta1_hi = phi1 + 1000.0

        f_lo = self._equation42(eta1_lo)
        f_hi = self._equation42(eta1_hi)

        # If upper bracket is still negative, extend
        if f_lo * f_hi > 0:
            for hi in [1e4, 1e5, 1e6]:
                f_hi = self._equation42(phi1 + hi)
                if f_lo * f_hi < 0:
                    eta1_hi = phi1 + hi
                    break

        assert f_lo * f_hi < 0, (
            f"Could not bracket root: f_lo={f_lo:.4f}, f_hi={f_hi:.4f}"
        )

        eta1_star = brentq(self._equation42, eta1_lo, eta1_hi, xtol=1e-12)

        m_star = self._m(eta1_star)
        zeta1_star = nu * mu * eta1_star / m_star

        x_L = zeta1_star / (eta1_star - phi0)
        x_U = zeta1_star / (eta1_star - phi1)

        assert x_L < x_U, "x_L must be less than x_U"

        # CDF on a grid
        x_grid = np.linspace(x_L, x_U, 500)
        F_star = (1.0 / nu) * np.log(
            ((np.exp(nu) - 1.0) / nu) * (eta1_star - zeta1_star / x_grid)
        )
        F_star = np.clip(F_star, 0.0, 1.0)

        # R*
        R_star = zeta1_star / nu * np.log(x_U / x_L)

        # Verify boundary conditions
        assert abs(F_star[0]) < 1e-6, f"CDF at x_L should be 0; got {F_star[0]:.2e}"
        assert abs(F_star[-1] - 1.0) < 1e-4, f"CDF at x_U should be 1; got {F_star[-1]:.4f}"

        return {
            "eta1_star": eta1_star,
            "zeta1_star": zeta1_star,
            "x_L": x_L,
            "x_U": x_U,
            "x_L_star": x_L,   # alias used by tests
            "x_U_star": x_U,   # alias used by tests
            "x_grid": x_grid,
            "F_star": F_star,
            "R_star": R_star,
        }


# ---------------------------------------------------------------------------
# Part C: ExponentialKLModel
# ---------------------------------------------------------------------------

class ExponentialKLModel:
    """Worst-case ES under KL divergence from an exponential reference.

    The reference density is g_theta(x) = theta * exp(-theta*x) on [0, b].

    The worst-case density f*(x) is piecewise exponential:
        f*(x) = C1 * exp(-xi1 * x)  for x in [0, x_alpha]
        f*(x) = C2 * exp(-xi2 * x)  for x in [x_alpha, b]

    with calibration system (47)-(49):
        (i)   alpha-quantile: C1 * I0(xi1; 0, x_alpha) = alpha
        (ii)  continuity:     C1 * exp(-xi1*x_alpha) = C2 * exp(-xi2*x_alpha)
        (iii) mean:           C1 * I1(xi1; 0, x_alpha) + C2 * I1(xi2; x_alpha, b) = mu
        (iv)  KL = epsilon

    Verified solution for theta=1, b=5, alpha=0.95, mu=0.5, epsilon=0.2:
        xi1* ≈ 2.1885,  xi2* ≈ 1.3360,  x_alpha* ≈ 1.5808.

    Parameters
    ----------
    theta : float
        Rate of the exponential reference density.
    b : float
        Upper support limit.
    alpha : float
        ES confidence level (alpha-quantile is x_alpha).
    mu : float
        Mean constraint.
    epsilon : float
        KL divergence budget.
    """

    def __init__(
        self,
        theta: float,
        b: float,
        alpha: float,
        mu: float,
        epsilon: float,
    ) -> None:
        assert 0 < alpha < 1, "alpha must be in (0,1)"
        assert b > 0, "b must be positive"
        assert theta > 0, "theta must be positive"
        self.theta = theta
        self.b = b
        self.alpha = alpha
        self.mu = mu
        self.epsilon = epsilon

    def epsilon_min(self) -> float:
        """Minimum KL divergence needed to achieve the mean constraint.

        Solves for varsigma* from the mean equation, then computes
        KL(f_{varsigma*} || g_theta).

        Returns
        -------
        float : minimum epsilon
        """
        theta, b, mu = self.theta, self.b, self.mu

        # Single-piece density f(x) = C*exp(-xi*x) on [0,b]
        # C = xi / (1 - exp(-xi*b))  (normalization)
        # mean = I1(xi;0,b) / I0(xi;0,b)

        def _mean_res(xi: float) -> float:
            if abs(xi) < 1e-14:
                return b / 2.0 - mu
            i0 = I0(xi, 0.0, b)
            i1 = I1(xi, 0.0, b)
            return i1 / i0 - mu

        # Find xi* that matches the mean
        # Mean of exp(theta) distribution on [0,b] for comparison
        try:
            xi_star = brentq(_mean_res, 1e-8, 200.0, xtol=1e-12)
        except ValueError:
            xi_star = brentq(_mean_res, -200.0, 200.0, xtol=1e-12)

        C_star = 1.0 / I0(xi_star, 0.0, b)

        # KL(f_{xi*} || g_theta)
        def _kl_integrand(x: float) -> float:
            f = C_star * np.exp(-xi_star * x)
            g = theta * np.exp(-theta * x)
            if f < 1e-300:
                return 0.0
            return f * np.log(f / g)

        eps_min, _ = quad(_kl_integrand, 0.0, b, limit=200)
        return float(eps_min)

    def _system(self, params: np.ndarray) -> np.ndarray:
        """Calibration system (i)-(iv) residuals.

        Parameters
        ----------
        params : array [xi1, xi2, x_alpha]

        Returns
        -------
        array of 3 residuals (continuity, mean, KL)
        """
        xi1, xi2, x_alpha = params
        alpha, b, mu, theta = self.alpha, self.b, self.mu, self.theta
        eps = self.epsilon

        if x_alpha <= 0 or x_alpha >= b:
            return np.array([1e10, 1e10, 1e10])

        i0_1 = I0(xi1, 0.0, x_alpha)
        i0_2 = I0(xi2, x_alpha, b)

        if abs(i0_1) < 1e-300 or abs(i0_2) < 1e-300:
            return np.array([1e10, 1e10, 1e10])

        C1 = alpha / i0_1
        C2 = (1.0 - alpha) / i0_2

        # Residual (i): continuity at x_alpha
        res_cont = (
            np.log(C1) - xi1 * x_alpha
            - (np.log(C2) - xi2 * x_alpha)
        )

        # Residual (ii): mean
        i1_1 = I1(xi1, 0.0, x_alpha)
        i1_2 = I1(xi2, x_alpha, b)
        res_mean = C1 * i1_1 + C2 * i1_2 - mu

        # Residual (iii): KL divergence = epsilon
        # KL = alpha*ln(C1/theta) + C1*(theta-xi1)*I1(xi1;0,x_alpha)
        #     + (1-alpha)*ln(C2/theta) + C2*(theta-xi2)*I1(xi2;x_alpha,b)
        kl = (
            alpha * np.log(C1 / theta)
            + C1 * (theta - xi1) * i1_1
            + (1.0 - alpha) * np.log(C2 / theta)
            + C2 * (theta - xi2) * i1_2
        )
        res_kl = kl - eps

        return np.array([res_cont, res_mean, res_kl])

    def solve(self) -> dict:
        """Solve the three-equation calibration system.

        Returns
        -------
        dict with keys:
            xi1_star, xi2_star, x_alpha_star, C1, C2,
            x_grid, f_star (density array), ES_star
        """
        alpha, b, mu = self.alpha, self.b, self.mu
        theta = self.theta

        # Feasibility guard: if epsilon < epsilon_min, problem is infeasible
        if self.epsilon < self.epsilon_min() - 1e-12:
            return {"R_star": np.nan, "feasible": False}

        # Initial guess: xi1 slightly above theta, xi2 slightly below theta
        # x_alpha: quantile of g_theta at level alpha
        x_alpha_g = -np.log(1.0 - alpha) / theta
        x0 = np.array([theta * 2.0, theta * 1.2, x_alpha_g])

        # Try several starting points for robustness
        best_sol = None
        best_res = np.inf
        for xi1_init in [theta * 1.5, theta * 2.0, theta * 3.0, theta * 1.1]:
            for xi2_init in [theta * 0.8, theta * 1.2, theta * 1.5]:
                for xa_init in [x_alpha_g * 0.8, x_alpha_g, x_alpha_g * 1.2]:
                    x0_try = np.array([xi1_init, xi2_init, xa_init])
                    try:
                        sol = fsolve(self._system, x0_try, full_output=True)
                        res_norm = np.linalg.norm(sol[1]["fvec"])
                        if res_norm < best_res:
                            best_res = res_norm
                            best_sol = sol[0]
                    except Exception:
                        continue

        assert best_sol is not None, "fsolve failed to find a solution"
        assert best_res < 1e-6, f"Calibration system residual too large: {best_res:.2e}"

        xi1_star, xi2_star, x_alpha_star = best_sol
        assert x_alpha_star > 0 and x_alpha_star < b, \
            f"x_alpha_star={x_alpha_star:.4f} out of [0,{b}]"

        i0_1 = I0(xi1_star, 0.0, x_alpha_star)
        i0_2 = I0(xi2_star, x_alpha_star, b)
        C1 = alpha / i0_1
        C2 = (1.0 - alpha) / i0_2

        # Build density on a grid
        x_grid = np.linspace(0.0, b, 1000)
        f_star = np.where(
            x_grid <= x_alpha_star,
            C1 * np.exp(-xi1_star * x_grid),
            C2 * np.exp(-xi2_star * x_grid),
        )

        # ES: expected value of f* above x_alpha_star
        i1_2 = I1(xi2_star, x_alpha_star, b)
        ES_star = C2 * i1_2 / (1.0 - alpha)

        return {
            "xi1_star": float(xi1_star),
            "xi2_star": float(xi2_star),
            "x_alpha_star": float(x_alpha_star),
            "C1": float(C1),
            "C2": float(C2),
            "x_grid": x_grid,
            "f_star": f_star,
            "ES_star": float(ES_star),
        }

    def verify(self, sol: dict) -> dict:
        """Verify the calibration conditions on the solution.

        Parameters
        ----------
        sol : dict
            Output of ``solve()``.

        Returns
        -------
        dict of residuals (all should be near zero)
        """
        xi1 = sol["xi1_star"]
        xi2 = sol["xi2_star"]
        x_alpha = sol["x_alpha_star"]
        C1 = sol["C1"]
        C2 = sol["C2"]
        alpha, b, mu, theta = self.alpha, self.b, self.mu, self.theta

        # Normalization
        norm_val = C1 * I0(xi1, 0.0, x_alpha) + C2 * I0(xi2, x_alpha, b)
        norm_res = norm_val - 1.0

        # Mean
        mean_val = C1 * I1(xi1, 0.0, x_alpha) + C2 * I1(xi2, x_alpha, b)
        mean_res = mean_val - mu

        # Continuity at x_alpha
        cont_res = C1 * np.exp(-xi1 * x_alpha) - C2 * np.exp(-xi2 * x_alpha)

        # KL divergence
        kl = (
            alpha * np.log(C1 / theta)
            + C1 * (theta - xi1) * I1(xi1, 0.0, x_alpha)
            + (1.0 - alpha) * np.log(C2 / theta)
            + C2 * (theta - xi2) * I1(xi2, x_alpha, b)
        )
        kl_res = kl - self.epsilon

        return {
            "normalization_residual": float(norm_res),
            "mean_residual": float(mean_res),
            "continuity_residual": float(cont_res),
            "kl_residual": float(kl_res),
        }


# ---------------------------------------------------------------------------
# Part D: GaussianKLModel
# ---------------------------------------------------------------------------

class GaussianKLModel:
    """Worst-case ES under KL divergence from a Gaussian reference N(m, s^2).

    The worst-case density f*(x) is a piecewise exponentially tilted Gaussian:
        f*(x) = C1 * phi_N((x-m)/s) * exp(lambda1*(x-m)/s) / s  for x < x_alpha
        f*(x) = C2 * phi_N((x-m)/s) * exp(lambda2*(x-m)/s) / s  for x > x_alpha

    where phi_N is the standard normal pdf.

    The calibration system involves J0, J1 integrals of the tilted Gaussian.

    Parameters
    ----------
    m : float
        Mean of the Gaussian reference.
    s : float
        Standard deviation of the Gaussian reference (> 0).
    mu : float
        Mean constraint on the loss distribution.
    alpha : float
        ES confidence level.
    epsilon : float
        KL divergence budget.
    """

    def __init__(
        self,
        m: float,
        s: float,
        mu: float,
        alpha: float,
        epsilon: float,
    ) -> None:
        assert s > 0, "s must be positive"
        assert 0 < alpha < 1, "alpha must be in (0,1)"
        self.m = m
        self.s = s
        self.mu = mu
        self.alpha = alpha
        self.epsilon = epsilon

    def feasibility_check(self) -> bool:
        """Check whether epsilon >= (mu - m)^2 / (2*s^2).

        Returns
        -------
        bool : True if the problem is feasible.
        """
        mu_bar = (self.mu - self.m) / self.s
        return self.epsilon >= mu_bar ** 2 / 2.0

    def check_feasibility(self) -> bool:
        """Public alias for feasibility_check()."""
        return self.feasibility_check()

    def _system(self, params: np.ndarray) -> np.ndarray:
        """Calibration system residuals for (lambda1, lambda2, x_alpha_bar).

        Works in the standardised coordinates: mu_bar = (mu-m)/s,
        x_alpha_bar = (x_alpha - m) / s.

        Parameters
        ----------
        params : array [lambda1, lambda2, x_alpha_bar]

        Returns
        -------
        array of 3 residuals: (continuity, mean, KL)
        """
        lam1, lam2, xa_bar = params
        alpha = self.alpha
        mu_bar = (self.mu - self.m) / self.s
        eps = self.epsilon

        j0_1 = J0(lam1, -np.inf, xa_bar)
        j0_2 = J0(lam2, xa_bar, np.inf)

        if j0_1 < 1e-300 or j0_2 < 1e-300:
            return np.array([1e10, 1e10, 1e10])

        C1 = alpha / j0_1
        C2 = (1.0 - alpha) / j0_2

        # Continuity at x_alpha_bar: C1*phi(xa_bar)*exp(lam1*xa_bar) = C2*phi(xa_bar)*exp(lam2*xa_bar)
        res_cont = (
            np.log(C1) + lam1 * xa_bar
            - (np.log(C2) + lam2 * xa_bar)
        )

        # Mean (in standardised units): C1*J1(lam1;-inf,xa_bar) + C2*J1(lam2;xa_bar,inf) = mu_bar
        j1_1 = J1(lam1, -np.inf, xa_bar)
        j1_2 = J1(lam2, xa_bar, np.inf)
        res_mean = C1 * j1_1 + C2 * j1_2 - mu_bar

        # KL divergence (in standardised coords):
        # KL = alpha*ln(C1) + C1*lam1*j1_1 + (1-alpha)*ln(C2) + C2*lam2*j1_2
        kl = (
            alpha * np.log(C1)
            + C1 * lam1 * j1_1
            + (1.0 - alpha) * np.log(C2)
            + C2 * lam2 * j1_2
        )
        res_kl = kl - eps

        return np.array([res_cont, res_mean, res_kl])

    def solve(self) -> dict:
        """Solve the calibration system and compute ES.

        Returns
        -------
        dict with keys:
            lambda1, lambda2, x_alpha_bar (standardised x_alpha),
            x_alpha, C1, C2, ES_star, chi, x_grid, f_star
        """
        assert self.feasibility_check(), (
            f"Infeasible: epsilon={self.epsilon:.4f} < "
            f"(mu-m)^2/(2s^2) = {(self.mu-self.m)**2/(2*self.s**2):.4f}"
        )
        alpha = self.alpha
        mu_bar = (self.mu - self.m) / self.s

        # Initial guess: small positive tilts, x_alpha_bar at Gaussian quantile
        xa0 = float(norm.ppf(alpha))
        best_sol = None
        best_res = np.inf

        for lam1_init in [0.0, -0.5, -1.0, 0.5]:
            for lam2_init in [0.5, 1.0, 1.5, 2.0]:
                for xa_init in [xa0 * 0.8, xa0, xa0 * 1.2]:
                    x0 = np.array([lam1_init, lam2_init, xa_init])
                    try:
                        sol_arr, info, ier, msg = fsolve(
                            self._system, x0, full_output=True
                        )
                        res_norm = np.linalg.norm(info["fvec"])
                        if res_norm < best_res:
                            best_res = res_norm
                            best_sol = sol_arr
                    except Exception:
                        continue

        assert best_sol is not None, "fsolve failed"
        assert best_res < 1e-7, (
            f"Calibration residual too large: {best_res:.2e}"
        )

        lam1, lam2, xa_bar = best_sol
        j0_1 = J0(lam1, -np.inf, xa_bar)
        j0_2 = J0(lam2, xa_bar, np.inf)
        C1 = alpha / j0_1
        C2 = (1.0 - alpha) / j0_2

        x_alpha = xa_bar * self.s + self.m

        # ES in original (unstandardised) coordinates
        # chi = J1(lam2; xa_bar, inf) / J0(lam2; xa_bar, inf) in standardised coords
        # In original coords: ES = m + s * (chi in std coords)
        j1_2 = J1(lam2, xa_bar, np.inf)
        chi_std = j1_2 / j0_2   # = lam2 + phi_N(xa_bar-lam2)/(1-Phi(xa_bar-lam2))
        ES_star = self.m + self.s * (C2 * j1_2 / (1.0 - alpha))

        # Density in original coordinates
        x_grid = np.linspace(self.m - 4.0 * self.s, self.m + 6.0 * self.s, 800)
        x_bar = (x_grid - self.m) / self.s
        phi_vals = norm.pdf(x_bar) / self.s
        f_star = np.where(
            x_bar <= xa_bar,
            C1 * phi_vals * np.exp(lam1 * x_bar),
            C2 * phi_vals * np.exp(lam2 * x_bar),
        )

        return {
            "lambda1": float(lam1),
            "lambda2": float(lam2),
            "x_alpha_bar": float(xa_bar),
            "x_alpha": float(x_alpha),
            "C1": float(C1),
            "C2": float(C2),
            "ES_star": float(ES_star),
            "chi": float(chi_std),
            "x_grid": x_grid,
            "f_star": f_star,
        }

    def compute_chi(self) -> float:
        """Compute the standardised ES coefficient chi(alpha, epsilon; mu_bar).

        chi = lambda2* + phi_N(x_alpha_bar* - lambda2*) / (1 - Phi(x_alpha_bar* - lambda2*))

        Returns
        -------
        float : chi coefficient
        """
        sol = self.solve()
        lam2 = sol["lambda2"]
        xa_bar = sol["x_alpha_bar"]
        # Use the analytical formula for the truncated-normal mean
        t = xa_bar - lam2
        chi = lam2 + norm.pdf(t) / (1.0 - norm.cdf(t))
        return float(chi)
