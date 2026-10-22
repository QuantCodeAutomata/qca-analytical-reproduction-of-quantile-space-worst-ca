"""
projection_algorithms.py
========================
Fixed-grid projection algorithms for worst-case spectral risk problems.

Implements the proximal augmented Lagrangian (proximal method of multipliers)
from Appendix E of the paper, together with:
  - Weighted pool-adjacent-violators (PAV) isotonic projection
  - Density-feasible set projection
  - Quantile-space and density-space PAL solvers
  - Table 2 reproduction function

Custom - Context7 found no library equivalent for Appendix E algorithm.
"""

from __future__ import annotations

import numpy as np
from typing import Optional
from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# Projection utilities
# ---------------------------------------------------------------------------

def weighted_isotonic_projection(z: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Weighted isotonic projection onto the nondecreasing cone.

    Solves min_{q1<=...<=qn} 0.5 * sum_i w_i * (q_i - z_i)^2
    via the pool-adjacent-violators (PAV) algorithm.

    Args:
        z: Input vector to project.
        weights: Positive quadrature weights, same length as z.

    Returns:
        Nondecreasing vector q achieving the projection.
    """
    n = len(z)
    assert len(weights) == n, "z and weights must have same length"
    assert np.all(weights > 0), "All weights must be positive"

    # Represent as blocks: list of [weighted_mean, total_weight, start_idx, end_idx]
    blocks: list[list] = [[float(z[i]), float(weights[i]), i, i] for i in range(n)]

    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] > blocks[i + 1][0]:
            # Merge block i and i+1
            w_i, w_j = blocks[i][1], blocks[i + 1][1]
            new_weight = w_i + w_j
            new_mean = (w_i * blocks[i][0] + w_j * blocks[i + 1][0]) / new_weight
            blocks[i][0] = new_mean
            blocks[i][1] = new_weight
            blocks[i][3] = blocks[i + 1][3]  # extend end index
            blocks.pop(i + 1)
            if i > 0:
                i -= 1
        else:
            i += 1

    # Reconstruct result from blocks
    result = np.empty(n)
    for blk in blocks:
        result[blk[2] : blk[3] + 1] = blk[0]
    return result


def project_density_nonneg(f: np.ndarray) -> np.ndarray:
    """Project onto f >= 0 by clamping."""
    return np.maximum(f, 0.0)


def project_onto_affine_nonneg(
    f: np.ndarray,
    weights: np.ndarray,
    x_nodes: np.ndarray,
    norm_target: float = 1.0,
    mean_target: float = 0.5,
    tol: float = 1e-12,
    max_iter: int = 500,
) -> np.ndarray:
    """Project f onto {f >= 0, sum w_i f_i = norm, sum w_i x_i f_i = mean}.

    Uses a Dykstra-type alternating projection between the nonnegative
    orthant and the affine subspace, converging to the constrained projection.

    Args:
        f: Initial density vector.
        weights: Positive quadrature weights.
        x_nodes: Node locations.
        norm_target: Target normalization (default 1.0).
        mean_target: Target mean (default 0.5).
        tol: Convergence tolerance.
        max_iter: Maximum iterations.

    Returns:
        Projected density satisfying nonnegativity and affine constraints.
    """
    n = len(f)
    p = f.copy()
    # Build the affine projection matrix via Gram-Schmidt on {w, w*x}
    # Project onto hyperplane {sum w*f=norm, sum w*x*f=mean} via least-squares correction
    # Using Lagrange multipliers: p = f - lam1*w - lam2*w*x
    A = np.array([
        [np.dot(weights, weights), np.dot(weights, weights * x_nodes)],
        [np.dot(weights, weights * x_nodes), np.dot(weights * x_nodes, weights * x_nodes)],
    ])
    # Solve for Lagrange multipliers
    for _ in range(max_iter):
        # Step 1: project onto affine subspace
        b_vec = np.array([
            np.dot(weights, p) - norm_target,
            np.dot(weights * x_nodes, p) - mean_target,
        ])
        try:
            lam = np.linalg.solve(A, b_vec)
        except np.linalg.LinAlgError:
            lam = np.linalg.lstsq(A, b_vec, rcond=None)[0]
        p_aff = p - lam[0] * weights - lam[1] * weights * x_nodes

        # Step 2: project onto nonneg orthant
        p_new = np.maximum(p_aff, 0.0)

        if np.max(np.abs(p_new - p)) < tol:
            p = p_new
            break
        p = p_new

    # Final affine correction
    b_vec = np.array([
        np.dot(weights, p) - norm_target,
        np.dot(weights * x_nodes, p) - mean_target,
    ])
    try:
        lam = np.linalg.solve(A, b_vec)
    except np.linalg.LinAlgError:
        lam = np.linalg.lstsq(A, b_vec, rcond=None)[0]
    p = p - lam[0] * weights - lam[1] * weights * x_nodes
    p = np.maximum(p, 0.0)
    return p


# ---------------------------------------------------------------------------
# Quantile-space solver
# ---------------------------------------------------------------------------

class QuantilePAL:
    """Proximal Augmented Lagrangian for quantile-space spectral risk programs.

    Solves:
        min_{q in Q_0} sum_i w_i phi_i q_i
        s.t.  sum_i w_i q_i = mu         (mean equality)
              sum_i w_i q_i^2 <= sigma^2 (variance budget)

    where Q_0 is the cone of nondecreasing quantile functions on the grid.

    Algorithm follows Appendix E (proximal method of multipliers):
        - tau: proximal parameter
        - omega: multiplier update step (damping)
        - Inner tolerance: 2e-3 * (k+1)^(-1.6)
        - Outer stopping: primal KKT residual < outer_tol

    Args:
        phi_vals: Spectrum values phi(u_i) at grid nodes.
        nodes: Grid nodes u_i.
        weights: Positive quadrature weights w_i.
        mu: Mean target.
        sigma2: Variance budget.
        tau: Proximal penalty parameter.
        omega: Multiplier update damping factor.
        outer_tol: Outer stopping threshold for KKT residual.
    """

    def __init__(
        self,
        phi_vals: np.ndarray,
        nodes: np.ndarray,
        weights: np.ndarray,
        mu: float = 0.0,
        sigma2: float = 1.0,
        tau: float = 1.0,
        omega: float = 0.5,
        outer_tol: float = 3e-7,
    ) -> None:
        self.phi = phi_vals.astype(float)
        self.u = nodes.astype(float)
        self.w = weights.astype(float)
        self.mu = float(mu)
        self.sigma2 = float(sigma2)
        self.tau = float(tau)
        self.omega = float(omega)
        self.outer_tol = float(outer_tol)
        self.n = len(nodes)

    def _inner_tol(self, k: int) -> float:
        """Inner tolerance schedule: 2e-3 * (k+1)^(-1.6)."""
        return 2e-3 * (k + 1) ** (-1.6)

    def _objective(self, q: np.ndarray) -> float:
        """Discrete spectral risk objective."""
        return float(np.dot(self.w * self.phi, q))

    def _kkt_residual(
        self, q: np.ndarray, lam_eq: float, lam_ineq: float
    ) -> float:
        """Primal KKT residual: max of mean violation and variance violation."""
        mean_res = abs(np.dot(self.w, q) - self.mu)
        var_val = np.dot(self.w, (q - self.mu) ** 2)
        var_res = max(var_val - self.sigma2, 0.0)
        return max(mean_res, var_res)

    def _inner_solve(
        self,
        q_init: np.ndarray,
        lam_eq: float,
        lam_ineq: float,
        tol: float,
    ) -> tuple[np.ndarray, int]:
        """Inner proximal gradient with isotonic projection.

        We solve the MAXIMIZATION problem:
            max_{q nondecreasing} sum_i w_i phi_i q_i
            s.t. sum w_i q_i = mu, sum w_i (q_i-mu)^2 <= sigma^2

        Equivalently, MINIMIZE the augmented Lagrangian (PMM convention):
            A(q) = -phi^T(w*q)                       [negated objective]
                   + lam_eq * (w^T q - mu)            [equality dual]
                   + (tau/2) * (w^T q - mu)^2         [equality penalty]
                   + lam_ineq * max(var-sigma^2, 0)   [inequality dual]
                   + (tau/2) * max(var-sigma^2, 0)^2  [inequality penalty]

        Gradient of A w.r.t. q_i:
            dA/dq_i = -w_i phi_i + (lam_eq + tau*(w^T q-mu)) * w_i
                      + (lam_ineq + tau*(var-sigma^2)) * 2*w_i*(q_i-mu)  [if active]

        Uses projected gradient descent: q <- isotonic_proj(q - step * grad).

        Args:
            q_init: Starting point for inner iterations.
            lam_eq: Current equality multiplier.
            lam_ineq: Current inequality multiplier (>= 0).
            tol: Inner convergence tolerance.

        Returns:
            (q_updated, num_iterations)
        """
        q = q_init.copy()
        for it in range(3000):
            mean_res = np.dot(self.w, q) - self.mu
            var_val = np.dot(self.w, (q - self.mu) ** 2)
            var_res = var_val - self.sigma2

            ineq_active = var_res > -lam_ineq / max(self.tau, 1e-12)

            # Gradient of augmented Lagrangian (NEGATED objective = maximization)
            grad = -self.w * self.phi + (lam_eq + self.tau * mean_res) * self.w
            if ineq_active:
                grad += (lam_ineq + self.tau * var_res) * 2.0 * self.w * (q - self.mu)

            # Lipschitz constant: linear (phi) + equality quadratic + inequality quadratic
            L_eq = self.tau * float(np.dot(self.w, self.w))
            if ineq_active:
                # Second-order term from variance penalty: diagonal Hessian bound
                L_ineq = ((abs(lam_ineq) + self.tau * abs(var_res)) * 2.0
                          * float(np.max(self.w))
                          + self.tau * 4.0
                          * float(np.dot(self.w, (q - self.mu) ** 2))
                          * float(np.max(self.w)))
            else:
                L_ineq = 0.0
            step = 1.0 / max(L_eq + L_ineq, 1e-12)
            step = min(step, 100.0)

            q_new = weighted_isotonic_projection(q - step * grad, self.w)

            delta = float(np.max(np.abs(q_new - q)))
            q = q_new
            if delta < tol:
                break
        return q, it + 1

    def solve(
        self,
        q0: Optional[np.ndarray] = None,
        max_outer: int = 1000,
        verbose: bool = False,
    ) -> dict:
        """Run the proximal augmented Lagrangian outer loop.

        Args:
            q0: Initial quantile vector (default: zeros).
            max_outer: Maximum outer iterations.
            verbose: Print progress every 20 iterations.

        Returns:
            dict with keys:
                q_star, objective, outer_iters, stationarity_residual,
                mean_residual, var_residual, history.
        """
        q = np.zeros(self.n) if q0 is None else q0.copy()
        # Ensure initial q is monotone
        q = weighted_isotonic_projection(q, self.w)

        lam_eq = 0.0
        lam_ineq = 0.0

        history: list[dict] = []
        obj = self._objective(q)

        for k in range(max_outer):
            tol_k = self._inner_tol(k)
            q, n_inner = self._inner_solve(q, lam_eq, lam_ineq, tol_k)

            mean_res = np.dot(self.w, q) - self.mu
            var_val = np.dot(self.w, (q - self.mu) ** 2)
            var_res = max(var_val - self.sigma2, 0.0)
            kkt_res = self._kkt_residual(q, lam_eq, lam_ineq)
            obj = self._objective(q)

            history.append({
                "k": k, "obj": obj, "mean_res": abs(mean_res),
                "var_res": var_res, "kkt_res": kkt_res,
            })

            if verbose and k % 20 == 0:
                print(f"  k={k:4d}  obj={obj:.8f}  kkt={kkt_res:.2e}")

            # Multiplier updates (omega-damped gradient ascent)
            lam_eq = lam_eq + self.omega * self.tau * mean_res
            lam_ineq = max(0.0, lam_ineq + self.omega * self.tau * (var_val - self.sigma2))

            if kkt_res < self.outer_tol and k >= 5:
                break

        return {
            "q_star": q,
            "objective": obj,
            "outer_iters": k + 1,
            "stationarity_residual": kkt_res,
            "mean_residual": abs(mean_res),
            "var_residual": var_res,
            "history": history,
        }


# ---------------------------------------------------------------------------
# Density-space solver
# ---------------------------------------------------------------------------

class DensityPAL:
    """Proximal Augmented Lagrangian for density-space spectral risk programs.

    Solves (for phi(u) = 2u):
        max_f  1 - sum_i w_i F_i^2       [SRM with phi=2u, support [a,b]]
        s.t.   sum_i w_i f_i = 1          (normalization — enforced exactly by simplex proj)
               sum_i w_i x_i f_i = mu     (mean — penalised in ALM)
               f_i >= 0                   (nonnegativity — enforced exactly by simplex proj)
               sum_i w_i f_i^2 <= L2      (L2 budget — penalised in ALM)

    where F_i is the staggered midpoint CDF:
        F_i = sum_{j<i} w_j f_j + (w_i/2) f_i.

    Normalization and nonnegativity are enforced exactly at every inner step
    via the density-simplex projection (Appendix E).  Only the mean and L2
    constraints use augmented-Lagrangian multipliers, which eliminates the
    normalization-drift oscillation that arises if all three are penalised.

    Step size accounts for the rank-1 L2-penalty Hessian term (4*tau*||w*f||^2)
    missing from a diagonal-only bound — this term dominates when L2 is active.

    Args:
        nodes: Grid nodes x_i.
        weights: Positive quadrature weights w_i.
        mu: Target mean.
        l2_budget: L2 budget for density.
        tau: Proximal penalty parameter (Appendix E default 1).
        omega: Multiplier update damping (Appendix E default 0.5).
        outer_tol: Outer stopping threshold (Appendix E default 3e-7).
    """

    def __init__(
        self,
        nodes: np.ndarray,
        weights: np.ndarray,
        mu: float = 0.5,
        l2_budget: float = 2.0,
        tau: float = 1.0,
        omega: float = 0.5,
        outer_tol: float = 3e-7,
    ) -> None:
        self.x = nodes.astype(float)
        self.w = weights.astype(float)
        self.mu = float(mu)
        self.l2_budget = float(l2_budget)
        self.tau = float(tau)
        self.omega = float(omega)
        self.outer_tol = float(outer_tol)
        self.n = len(nodes)

        # Staggered midpoint CDF matrix: L_stagger[i,j] = 1 if j<i, 0.5 if j==i, 0 if j>i
        # Equivalently: L_stagger = tril(ones) - 0.5*I
        self._L_stagger = np.tril(np.ones((self.n, self.n))) - 0.5 * np.eye(self.n)

        # Precompute Lipschitz constant of grad(-R) = max eigenvalue of Hessian of (-R).
        # Hessian of (-R)(f) = 2 * (L_s * diag(w))^T * diag(w) * (L_s * diag(w))
        W = self.w
        L_s = self._L_stagger
        A = L_s * W[None, :]          # A[i,j] = L_s[i,j]*w[j]
        M = A.T @ (W[:, None] * A)    # M = A^T diag(w) A
        eigvals = np.linalg.eigvalsh(2.0 * M)
        self._L_obj = float(eigvals[-1])

        # Precomputed Lipschitz contribution from mean penalty (static):
        # tau * ||w*x||^2  (rank-1 term from mean equality)
        self._L_mean = float(self.tau * np.dot(self.w * self.x, self.w * self.x))

    def _inner_tol(self, k: int) -> float:
        """Inner tolerance schedule: 2e-3 * (k+1)^(-1.6)."""
        return 2e-3 * (k + 1) ** (-1.6)

    def _cdf(self, f: np.ndarray) -> np.ndarray:
        """Staggered midpoint CDF: F = L_stagger @ (w * f)."""
        return self._L_stagger @ (self.w * f)

    def _objective(self, f: np.ndarray) -> float:
        """SRM objective: 1 - sum_i w_i F_i^2  (maximised over f)."""
        F = self._cdf(f)
        return 1.0 - float(np.dot(self.w, F ** 2))

    def _obj_gradient(self, f: np.ndarray) -> np.ndarray:
        """Gradient of (-R) w.r.t. f for the PAL inner minimisation.

        d(-R)/df_k = 2 w_k [rev_cumsum_k - 0.5 * w_k * F_k]
        where rev_cumsum_k = sum_{i>=k} w_i F_i.
        """
        F = self._cdf(f)
        wF = self.w * F
        rev_cumsum = np.cumsum(wF[::-1])[::-1]
        return 2.0 * self.w * (rev_cumsum - 0.5 * wF)

    def _simplex_project(self, z: np.ndarray) -> np.ndarray:
        """Project z onto the density simplex {f >= 0, sum_i w_i f_i = 1}.

        Solves: argmin_{f>=0, w^T f=1} ||f - z||_2^2
        Solution: f_i = max(z_i + nu, 0) where nu is the unique root of
            g(nu) = sum_i w_i max(z_i + nu, 0) - 1 = 0.

        Uses bisection on nu in 100 steps (double-precision accurate).

        Args:
            z: Unconstrained vector after gradient step.

        Returns:
            Projected density satisfying f >= 0, sum w f = 1.
        """
        def g(nu: float) -> float:
            return float(np.dot(self.w, np.maximum(z + nu, 0.0))) - 1.0

        # nu_lo: all components clipped → sum=0 < 1  (need larger nu)
        nu_lo = -float(np.max(z)) - 1e-12
        # nu_hi: shift large enough that all components are active and sum > 1
        nu_hi = float(np.abs(z).max()) + 1.0 / float(np.min(self.w))
        # Ensure g(nu_hi) > 0
        while g(nu_hi) < 0:
            nu_hi *= 2.0

        for _ in range(100):
            nu_mid = 0.5 * (nu_lo + nu_hi)
            if g(nu_mid) <= 0.0:
                nu_lo = nu_mid
            else:
                nu_hi = nu_mid
            if abs(nu_hi - nu_lo) < 1e-14 * (1.0 + abs(nu_lo)):
                break

        return np.maximum(z + 0.5 * (nu_lo + nu_hi), 0.0)

    def _kkt_residual(self, f: np.ndarray) -> float:
        """Outer primal infeasibility (mean and L2 only; norm enforced exactly)."""
        mean_res = abs(float(np.dot(self.w * self.x, f)) - self.mu)
        l2_val = float(np.dot(self.w, f ** 2))
        l2_res = max(l2_val - self.l2_budget, 0.0)
        return max(mean_res, l2_res)

    def _inner_solve(
        self,
        f_init: np.ndarray,
        lam_mean: float,
        lam_l2: float,
        tol: float,
    ) -> tuple[np.ndarray, int]:
        """Inner projected-gradient with density-simplex projection.

        Minimises the partial augmented Lagrangian over the density simplex
        {f >= 0, sum w f = 1}:

            A(f) = (-R)(f)
                   + lam_mean*(w*x^T f - mu) + (tau/2)*(w*x^T f - mu)^2
                   + [l2 active] lam_l2*(w^T f^2 - L2) + (tau/2)*(w^T f^2 - L2)^2

        Normalisation is NOT in the penalty: it is enforced exactly by
        ``_simplex_project`` after each gradient step.

        Step size: 1/L where L accounts for the objective Hessian, the rank-1
        mean-penalty Hessian, and (when L2 is active) both the diagonal and the
        rank-1 terms of the L2-penalty Hessian.

        The rank-1 L2 term  4*tau*||w*f||^2  (≈0.1 at binding budget)
        dominates the diagonal term (≈0.001/n) and must NOT be omitted.

        Args:
            f_init: Starting density (sum w f = 1 guaranteed by simplex proj).
            lam_mean: Current mean multiplier.
            lam_l2: Current L2 multiplier (>= 0).
            tol: Inner convergence tolerance (delta criterion).

        Returns:
            (f_updated, num_iterations)
        """
        f = f_init.copy()
        for it in range(10_000):
            mean_res = float(np.dot(self.w * self.x, f)) - self.mu
            l2_val = float(np.dot(self.w, f ** 2))
            l2_res = l2_val - self.l2_budget
            l2_active = l2_res > -lam_l2 / max(self.tau, 1e-15)

            # Gradient of partial ALM (no normalisation term)
            grad = self._obj_gradient(f)
            grad = grad + (lam_mean + self.tau * mean_res) * (self.w * self.x)
            if l2_active:
                grad = grad + (lam_l2 + self.tau * l2_res) * 2.0 * (self.w * f)

            # Lipschitz constant:
            #   L_obj      : from objective Hessian (precomputed)
            #   L_mean     : tau*||w*x||^2  (rank-1 from mean penalty, precomputed)
            #   L_l2_diag  : 2*(|lam_l2|+tau*|l2_res|)*max(w)  (diagonal from d/df of grad_h)
            #   L_l2_rank1 : 4*tau*||w*f||^2  (rank-1 from tau*(grad h)(grad h)^T)
            L = self._L_obj + self._L_mean
            if l2_active:
                wf_sq_norm = float(np.dot(self.w * f, self.w * f))   # ||w*f||^2
                L_l2_diag = ((abs(lam_l2) + self.tau * abs(l2_res))
                             * 2.0 * float(np.max(self.w)))
                L_l2_rank1 = 4.0 * self.tau * wf_sq_norm
                L = L + L_l2_diag + L_l2_rank1

            step = 1.0 / max(L, 1e-15)

            # Projected gradient step onto density simplex
            f_new = self._simplex_project(f - step * grad)

            delta = float(np.max(np.abs(f_new - f)))
            f = f_new
            if delta < tol:
                break

        return f, it + 1

    def solve(
        self,
        f0: Optional[np.ndarray] = None,
        max_outer: int = 2000,
        verbose: bool = False,
    ) -> dict:
        """Run the proximal augmented Lagrangian outer loop for density.

        Args:
            f0: Initial density (default: uniform f=1).
            max_outer: Maximum outer iterations.
            verbose: Print progress every 20 iterations.

        Returns:
            dict with keys:
                f_star, objective, outer_iters, stationarity_residual,
                norm_residual, mean_residual, l2_residual, history.
        """
        # Initialise density on the simplex
        if f0 is None:
            f = np.ones(self.n)
        else:
            f = np.maximum(f0.copy(), 0.0)
        f = self._simplex_project(f)   # enforce sum w f = 1 from the start

        lam_mean = 0.0
        lam_l2 = 0.0

        history: list[dict] = []
        obj = self._objective(f)
        kkt_res = self._kkt_residual(f)

        for k in range(max_outer):
            tol_k = self._inner_tol(k)
            f, _n_inner = self._inner_solve(f, lam_mean, lam_l2, tol_k)

            norm_res = float(np.dot(self.w, f)) - 1.0   # ≈ 0 by construction
            mean_res = float(np.dot(self.w * self.x, f)) - self.mu
            l2_val = float(np.dot(self.w, f ** 2))
            l2_res = max(l2_val - self.l2_budget, 0.0)
            kkt_res = self._kkt_residual(f)
            obj = self._objective(f)

            history.append({
                "k": k, "obj": obj,
                "norm_res": abs(norm_res),
                "mean_res": abs(mean_res),
                "l2_res": l2_res,
                "kkt_res": kkt_res,
            })

            if verbose and k % 20 == 0:
                print(f"  k={k:4d}  obj={obj:.8f}  kkt={kkt_res:.2e}")

            # Multiplier updates (omega-damped gradient ascent, no lam_norm)
            lam_mean = lam_mean + self.omega * self.tau * mean_res
            lam_l2 = max(0.0, lam_l2 + self.omega * self.tau * (l2_val - self.l2_budget))

            if kkt_res < self.outer_tol and k >= 5:
                break

        return {
            "f_star": f,
            "objective": obj,
            "outer_iters": k + 1,
            "stationarity_residual": kkt_res,
            "norm_residual": abs(norm_res),
            "mean_residual": abs(mean_res),
            "l2_residual": l2_res,
            "history": history,
        }


# ---------------------------------------------------------------------------
# Table 2 reproduction
# ---------------------------------------------------------------------------

def reproduce_table2(verbose: bool = True) -> dict:
    """Reproduce Table 2 from the paper (Appendix E numerical results).

    Settings:
        - Spectrum phi(u) = 2u
        - tau=1, omega=0.5, zero initial multipliers
        - Inner tol: 2e-3*(k+1)^(-1.6)
        - Outer stopping: 3e-7
        - Quantile: n=80, mean=0, variance<=1
        - Density: n=80 and n=160, support [0,1], mean=0.5, L2<=2

    Expected (Table 2):
        Quantile n=80:   iters~60,  R~0.57730534, residual~2.94e-7
        Density  n=80:  iters~261, R~0.71870715, residual~2.99e-7
        Density  n=160: iters~261, R~0.71870693, residual~2.98e-7

    Args:
        verbose: If True, print results to console.

    Returns:
        dict mapping run identifier to result dict.
    """
    results: dict = {}

    # --- Quantile test (n=80) ---
    n_q = 80
    u_nodes = (np.arange(n_q) + 0.5) / n_q
    w_q = np.ones(n_q) / n_q
    phi_vals = 2.0 * u_nodes

    solver_q = QuantilePAL(
        phi_vals, u_nodes, w_q,
        mu=0.0, sigma2=1.0,
        tau=1.0, omega=0.5, outer_tol=3e-7,
    )
    res_q = solver_q.solve(q0=np.zeros(n_q), max_outer=2000)
    results["quantile_n80"] = {
        "model": "Quantile",
        "n": n_q,
        "outer_iters": res_q["outer_iters"],
        "risk_value": res_q["objective"],
        "stationarity_residual": res_q["stationarity_residual"],
        "expected_iters": 60,
        "expected_risk": 0.57730534,
        "expected_residual": 2.94e-7,
    }
    if verbose:
        r = results["quantile_n80"]
        print(f"Quantile n={n_q}:")
        print(f"  Got:      iters={r['outer_iters']:4d}  R={r['risk_value']:.8f}  "
              f"res={r['stationarity_residual']:.2e}")
        print(f"  Expected: iters~{r['expected_iters']}   "
              f"R={r['expected_risk']:.8f}  res~{r['expected_residual']:.2e}")

    # --- Density tests (n=80, n=160) ---
    expected = {
        80:  (261, 0.71870715, 2.99e-7),
        160: (261, 0.71870693, 2.98e-7),
    }
    for n_d in [80, 160]:
        x_nodes = (np.arange(n_d) + 0.5) / n_d
        w_d = np.ones(n_d) / n_d
        f0 = np.ones(n_d)  # initial density = 1 (uniform)

        solver_d = DensityPAL(
            x_nodes, w_d,
            mu=0.5, l2_budget=2.0,
            tau=1.0, omega=0.5, outer_tol=3e-7,
        )
        res_d = solver_d.solve(f0=f0, max_outer=2000)
        exp_it, exp_R, exp_res = expected[n_d]
        results[f"density_n{n_d}"] = {
            "model": "Density",
            "n": n_d,
            "outer_iters": res_d["outer_iters"],
            "risk_value": res_d["objective"],
            "stationarity_residual": res_d["stationarity_residual"],
            "expected_iters": exp_it,
            "expected_risk": exp_R,
            "expected_residual": exp_res,
        }
        if verbose:
            r = results[f"density_n{n_d}"]
            print(f"Density n={n_d}:")
            print(f"  Got:      iters={r['outer_iters']:4d}  R={r['risk_value']:.8f}  "
                  f"res={r['stationarity_residual']:.2e}")
            print(f"  Expected: iters~{exp_it}   "
                  f"R={exp_R:.8f}  res~{exp_res:.2e}")

    return results


# ---------------------------------------------------------------------------
# CVXPY benchmark
# ---------------------------------------------------------------------------

def cvxpy_quantile_benchmark(n: int = 80) -> dict:
    """Solve the quantile-space worst-case SRM with CVXPY for validation.

    Uses the same problem data as the Table 2 quantile test:
        max phi^T (w*q) s.t. w^T q = 0, w^T q^2 <= 1, q nondecreasing.

    phi(u) = 2u, mu=0, sigma^2=1.

    Args:
        n: Number of grid nodes.

    Returns:
        dict with cvxpy_objective, q_opt, status.
    """
    try:
        import cvxpy as cp
    except ImportError:
        return {"error": "cvxpy not available"}

    u = (np.arange(n) + 0.5) / n
    w = np.ones(n) / n
    phi = 2.0 * u

    q = cp.Variable(n)
    obj = cp.Maximize(cp.sum(cp.multiply(w * phi, q)))
    constraints = [
        cp.sum(cp.multiply(w, q)) == 0.0,
        cp.sum(cp.multiply(w, cp.square(q))) <= 1.0,
        q[1:] >= q[:-1],  # monotone
    ]
    prob = cp.Problem(obj, constraints)
    try:
        prob.solve(solver=cp.CLARABEL)
    except Exception:
        prob.solve()

    return {
        "cvxpy_objective": prob.value,
        "q_opt": q.value,
        "status": prob.status,
    }


def cvxpy_density_benchmark(n: int = 80) -> dict:
    """Solve the density-space program with CVXPY for validation.

    Uses the same problem data as the Table 2 density test.

    Args:
        n: Number of grid nodes.

    Returns:
        dict with cvxpy_objective, f_opt.
    """
    try:
        import cvxpy as cp
    except ImportError:
        return {"error": "cvxpy not available"}

    x = (np.arange(n) + 0.5) / n
    w = np.ones(n) / n

    f = cp.Variable(n, nonneg=True)
    # Staggered midpoint CDF: F_i = sum_{j<i} w_j f_j + (w_i/2) f_i
    # = (tril(ones) - 0.5*I) @ (w*f)  — gives exact match to paper's Table 2
    L = np.tril(np.ones((n, n))) - 0.5 * np.eye(n)
    F = L @ cp.multiply(w, f)
    obj_val = 1.0 - cp.sum(cp.multiply(w, cp.square(F)))
    obj = cp.Maximize(obj_val)
    constraints = [
        cp.sum(cp.multiply(w, f)) == 1.0,
        cp.sum(cp.multiply(w * x, f)) == 0.5,
        cp.sum(cp.multiply(w, cp.square(f))) <= 2.0,
    ]
    prob = cp.Problem(obj, constraints)
    try:
        prob.solve(solver=cp.CLARABEL)
    except Exception:
        prob.solve()

    return {
        "cvxpy_objective": prob.value,
        "f_opt": f.value,
        "status": prob.status,
    }
