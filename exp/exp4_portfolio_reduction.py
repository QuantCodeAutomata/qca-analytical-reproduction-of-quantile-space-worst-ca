"""
exp4_portfolio_reduction.py
============================
Experiment 4: Validation of Gaussian joint KL portfolio reduction and
SOCP reformulation.

Validates:
  - Universal chi(alpha, epsilon) calibration
  - Projection identity for multiple test portfolios
  - SOCP reformulation for long-only constraint
  - Gradient formula vs finite differences

Usage:
    python exp/exp4_portfolio_reduction.py
"""

from __future__ import annotations

import json
import os
import sys
import warnings

import matplotlib.pyplot as plt
import numpy as np

# Allow imports from src/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from portfolio_reduction import (
    calibrate_chi,
    GaussianKLPortfolio,
    make_synthetic_instance,
    random_long_only_portfolio,
)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Part A: chi(alpha, epsilon) calibration
# ---------------------------------------------------------------------------

def part_a_chi_calibration(alpha: float = 0.95, epsilon: float = 0.2) -> dict:
    """Calibrate chi(alpha, epsilon) and display key parameters."""
    print("\n=== Part A: Universal chi Calibration ===")
    cal = calibrate_chi(alpha, epsilon, mu_bar=0.0)
    print(f"  alpha={alpha}, epsilon={epsilon}, mu_bar=0")
    print(f"  lambda1  = {cal['lambda1']:.6f}")
    print(f"  lambda2  = {cal['lambda2']:.6f}")
    print(f"  x_alpha  = {cal['x_alpha']:.6f}")
    print(f"  chi      = {cal['chi']:.6f}")
    print(f"  chi_alt  = {cal['chi_alt']:.6f}  (lambda2 + Mills ratio)")
    print(f"  Eq residual: {cal['residual']:.2e}")
    print(f"  lam1 < lam2: {cal['lambda1'] < cal['lambda2']}")
    assert cal["lambda1"] < cal["lambda2"], "lambda1 must be less than lambda2"
    assert abs(cal["chi"] - cal["chi_alt"]) < 1e-6, "chi formulas mismatch"
    return cal


# ---------------------------------------------------------------------------
# Part B: Projection identity validation
# ---------------------------------------------------------------------------

def part_b_projection_identity(
    portfolio: GaussianKLPortfolio,
    n_portfolios: int = 10,
    seed: int = 42,
) -> list[dict]:
    """Validate the projection identity for n_portfolios random portfolios."""
    print("\n=== Part B: Projection Identity Validation ===")
    rng = np.random.default_rng(seed)
    d = portfolio.d
    validation_results = []

    print(f"  {'#':>3} {'mu_w':>8} {'sigma_w':>8} {'V_uni':>10} {'V_direct':>10} "
          f"{'|diff|':>10}")
    print("  " + "-" * 60)

    for i in range(n_portfolios):
        # Random long-only portfolio
        w = random_long_only_portfolio(d, seed_offset=seed + i)
        res = portfolio.validate_projection_identity(w)
        validation_results.append({
            "portfolio_idx": i,
            "mu_w": float(res["mu_w"]),
            "sigma_w": float(res["sigma_w"]),
            "V_uni": float(res["V_uni"]),
            "V_direct": float(res["V_direct"]),
            "abs_diff": float(res["abs_diff"]),
        })
        print(f"  {i:>3} {res['mu_w']:>8.4f} {res['sigma_w']:>8.4f} "
              f"{res['V_uni']:>10.6f} {res['V_direct']:>10.6f} "
              f"{res['abs_diff']:>10.2e}")

    max_diff = max(r["abs_diff"] for r in validation_results)
    print(f"\n  Max |diff| over {n_portfolios} portfolios: {max_diff:.2e}")
    print("  (Exact by theorem: all diffs should be 0)")
    return validation_results


# ---------------------------------------------------------------------------
# Part C: SOCP validation
# ---------------------------------------------------------------------------

def part_c_socp_validation(portfolio: GaussianKLPortfolio) -> dict:
    """Solve SOCP and compare against direct portfolio evaluation."""
    print("\n=== Part C: SOCP Reformulation Validation ===")
    sol = portfolio.solve_socp(W_type="long_only")
    print(f"  Status: {sol['status']}")
    print(f"  chi = {sol['chi']:.6f}")

    if sol["w_opt"] is not None:
        w_opt = sol["w_opt"]
        print(f"  w_opt  = {np.array2string(w_opt, precision=4)}")
        print(f"  SOCP objective = {sol['obj_value']:.8f}")
        print(f"  Direct V(w*)   = {sol['V_direct']:.8f}")
        gap = abs(sol["obj_value"] - sol["V_direct"])
        print(f"  |SOCP obj - Direct V| = {gap:.2e}")
        assert gap < 1e-6, f"SOCP and direct evaluations disagree: {gap:.2e}"

        # Verify optimality: test some random portfolios
        d = portfolio.d
        rng = np.random.default_rng(1234)
        improvements = 0
        for i in range(30):
            w_rand = random_long_only_portfolio(d, seed_offset=1000 + i)
            V_rand = portfolio.portfolio_value(w_rand)
            if V_rand < sol["V_direct"] - 1e-5:
                improvements += 1
        print(f"  Portfolios that beat SOCP solution: {improvements}/30  (expected 0)")
    else:
        gap = None
        print("  SOCP solver returned None (check cvxpy installation)")
    return sol


# ---------------------------------------------------------------------------
# Part D: Gradient validation
# ---------------------------------------------------------------------------

def part_d_gradient_validation(
    portfolio: GaussianKLPortfolio,
    n_test: int = 5,
    seed: int = 99,
) -> list[dict]:
    """Compare analytical gradient with finite differences."""
    print("\n=== Part D: Gradient Validation ===")
    d = portfolio.d
    grad_results = []

    print(f"  {'#':>3} {'max|grad_err|':>16} {'rel_err':>12}")
    print("  " + "-" * 40)

    for i in range(n_test):
        w = random_long_only_portfolio(d, seed_offset=2000 + i)
        # Ensure sigma_w > 0 (guaranteed for random long-only with positive Sigma)
        res = portfolio.validate_gradient(w)
        grad_results.append({
            "portfolio_idx": i,
            "max_abs_err": float(res["max_abs_err"]),
            "relative_err": float(res["relative_err"]),
        })
        print(f"  {i:>3} {res['max_abs_err']:>16.2e} {res['relative_err']:>12.2e}")

    max_err = max(r["max_abs_err"] for r in grad_results)
    print(f"\n  Max gradient error: {max_err:.2e}  (expected < 1e-5)")
    assert max_err < 1e-5, f"Gradient validation failed: {max_err:.2e}"
    return grad_results


# ---------------------------------------------------------------------------
# Part E: chi(alpha, epsilon) sweep and plot
# ---------------------------------------------------------------------------

def part_e_chi_sweep(alpha: float = 0.95) -> None:
    """Plot chi(alpha, epsilon) vs epsilon for fixed alpha."""
    print("\n=== Part E: chi(alpha, epsilon) Sweep ===")
    eps_vals = np.linspace(0.01, 1.0, 40)
    chi_vals = []
    lam2_vals = []

    for eps in eps_vals:
        try:
            cal = calibrate_chi(alpha, eps, mu_bar=0.0)
            chi_vals.append(cal["chi"])
            lam2_vals.append(cal["lambda2"])
        except Exception:
            chi_vals.append(np.nan)
            lam2_vals.append(np.nan)

    chi_arr = np.array(chi_vals)
    lam2_arr = np.array(lam2_vals)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(eps_vals, chi_arr, "b-o", ms=4, lw=2, label=r"$\chi(\alpha,\epsilon)$")
    axes[0].set_xlabel(r"$\epsilon$ (KL radius)", fontsize=12)
    axes[0].set_ylabel(r"$\chi(\alpha,\epsilon)$", fontsize=12)
    axes[0].set_title(rf"Universal ES Coefficient $\chi$ vs $\epsilon$  ($\alpha={alpha}$)",
                      fontsize=13)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=10)

    axes[1].plot(eps_vals, lam2_arr, "r-s", ms=4, lw=2, label=r"$\lambda_2^*$")
    axes[1].set_xlabel(r"$\epsilon$ (KL radius)", fontsize=12)
    axes[1].set_ylabel(r"$\lambda_2^*$", fontsize=12)
    axes[1].set_title(rf"Tilt Parameter $\lambda_2^*$ vs $\epsilon$  ($\alpha={alpha}$)",
                      fontsize=13)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=10)

    plt.suptitle("Gaussian KL Universal Coefficient Calibration", fontsize=14,
                 fontweight="bold")
    plt.tight_layout()
    out_path = os.path.join(RESULTS_DIR, "exp4_chi_sweep.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved chi sweep plot to {out_path}")
    return {"eps_vals": eps_vals.tolist(), "chi_vals": chi_arr.tolist()}


def part_e_socp_frontier(portfolio: GaussianKLPortfolio) -> None:
    """Plot the robust efficient frontier: V(w_SOCP) vs chi."""
    print("  Computing robust value for SOCP solution across epsilon sweep...")
    d = portfolio.d
    eps_vals = np.linspace(0.02, 0.8, 20)
    V_socp_vals = []

    for eps in eps_vals:
        try:
            pf_tmp = GaussianKLPortfolio(portfolio.mu, portfolio.Sigma,
                                         portfolio.alpha, eps)
            sol = pf_tmp.solve_socp(W_type="long_only")
            V_socp_vals.append(sol["obj_value"] if sol["obj_value"] is not None else np.nan)
        except Exception:
            V_socp_vals.append(np.nan)

    V_arr = np.array(V_socp_vals)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(eps_vals, V_arr, "g-o", ms=5, lw=2)
    ax.set_xlabel(r"$\epsilon$ (KL radius)", fontsize=12)
    ax.set_ylabel(r"Robust ES (SOCP optimum)", fontsize=12)
    ax.set_title(rf"Robust Portfolio: Optimal ES vs $\epsilon$  ($\alpha={portfolio.alpha}$)",
                 fontsize=13)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out_path = os.path.join(RESULTS_DIR, "exp4_socp_frontier.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved SOCP frontier to {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """Run the full Experiment 4."""
    print("=" * 70)
    print("Experiment 4: Gaussian Joint KL Portfolio Reduction and SOCP")
    print("=" * 70)

    alpha = 0.95
    epsilon = 0.2
    d = 5

    all_results: dict = {"alpha": alpha, "epsilon": epsilon, "d": d}

    # Part A: Calibrate chi
    cal = part_a_chi_calibration(alpha, epsilon)
    all_results["chi_calibration"] = {
        k: float(v) if isinstance(v, (float, np.floating)) else v
        for k, v in cal.items()
    }

    # Build synthetic portfolio
    print(f"\n  Building synthetic d={d} portfolio instance...")
    mu_hat, Sigma_hat, portfolio = make_synthetic_instance(
        d=d, seed=42, alpha=alpha, epsilon=epsilon
    )
    print(f"  mu_hat  = {np.array2string(mu_hat, precision=4)}")
    print(f"  Sigma eigenvalues: {np.array2string(np.linalg.eigvalsh(Sigma_hat), precision=4)}")
    print(f"  Condition number: {np.linalg.cond(Sigma_hat):.2f}")

    all_results["portfolio"] = {
        "mu_hat": mu_hat.tolist(),
        "Sigma_hat": Sigma_hat.tolist(),
        "chi": float(portfolio.chi),
        "condition_number": float(np.linalg.cond(Sigma_hat)),
    }

    # Part B: Projection identity
    id_results = part_b_projection_identity(portfolio, n_portfolios=10)
    all_results["projection_identity"] = id_results

    # Part C: SOCP
    socp_res = part_c_socp_validation(portfolio)
    all_results["socp"] = {
        k: v.tolist() if isinstance(v, np.ndarray) else v
        for k, v in socp_res.items()
    }

    # Part D: Gradient
    grad_results = part_d_gradient_validation(portfolio, n_test=5)
    all_results["gradient_validation"] = grad_results

    # Part E: chi sweep
    chi_sweep = part_e_chi_sweep(alpha=alpha)
    all_results["chi_sweep_alpha"] = float(alpha)
    part_e_socp_frontier(portfolio)

    # Summary
    print("\n=== Summary ===")
    print(f"  chi({alpha}, {epsilon}) = {portfolio.chi:.6f}")
    print(f"  lambda1 = {cal['lambda1']:.6f}, lambda2 = {cal['lambda2']:.6f}, "
          f"x_alpha = {cal['x_alpha']:.6f}")
    max_id_diff = max(r["abs_diff"] for r in id_results)
    max_grad_err = max(r["max_abs_err"] for r in grad_results)
    print(f"  Max projection identity error: {max_id_diff:.2e}")
    print(f"  Max gradient error (vs FD):    {max_grad_err:.2e}")
    if socp_res.get("obj_value") is not None:
        print(f"  SOCP objective: {socp_res['obj_value']:.8f}")

    # Save results
    metrics_path = os.path.join(RESULTS_DIR, "exp4_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\n  Saved metrics to {metrics_path}")
    print("\nExperiment 4 complete.")


if __name__ == "__main__":
    main()
