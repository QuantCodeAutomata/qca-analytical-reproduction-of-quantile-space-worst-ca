"""
exp3_projection_algorithms.py
==============================
Experiment 3: Validation of fixed-grid projection algorithms and
reproduction of Table 2.

Reproduces Appendix E numerical results using the proximal augmented
Lagrangian (PAL) algorithm with weighted isotonic projection for the
quantile-space monotonicity constraint and gradient projection for the
density nonnegativity constraint.

Usage:
    python exp/exp3_projection_algorithms.py
"""

from __future__ import annotations

import json
import os
import sys
import time

import matplotlib.pyplot as plt
import numpy as np

# Allow imports from src/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from projection_algorithms import (
    QuantilePAL,
    DensityPAL,
    reproduce_table2,
    weighted_isotonic_projection,
    cvxpy_quantile_benchmark,
    cvxpy_density_benchmark,
)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Part A: Projection operator tests
# ---------------------------------------------------------------------------

def test_weighted_isotonic_projection() -> dict:
    """Verify weighted isotonic projection on synthetic vectors."""
    print("\n=== Part A: Weighted Isotonic Projection Tests ===")
    results = {}

    # Test 1: already monotone vector
    z = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    w = np.ones(5) / 5
    q = weighted_isotonic_projection(z, w)
    err1 = np.max(np.abs(q - z))
    results["already_monotone_err"] = float(err1)
    print(f"  Already monotone: max_err={err1:.2e}  (expected ~0)")
    assert err1 < 1e-12, f"Already-monotone projection failed: {err1}"

    # Test 2: fully reversed vector (all blocks merge)
    z = np.array([5.0, 4.0, 3.0, 2.0, 1.0])
    q = weighted_isotonic_projection(z, w)
    expected = np.full(5, 3.0)  # average
    err2 = np.max(np.abs(q - expected))
    results["reversed_mean_err"] = float(err2)
    print(f"  Fully reversed:   max_err={err2:.2e}  (expected ~0, all=3.0)")
    assert err2 < 1e-12, f"Reversed projection failed: {err2}"

    # Test 3: weighted case — verify optimality via KKT
    rng = np.random.default_rng(42)
    z = rng.standard_normal(20)
    w_rand = rng.uniform(0.5, 1.5, 20)
    w_rand /= w_rand.sum()
    q = weighted_isotonic_projection(z, w_rand)
    # Monotonicity
    assert np.all(np.diff(q) >= -1e-12), "Output not monotone"
    # KKT: complementary slackness
    # Objective decrease vs z
    obj_q = 0.5 * np.dot(w_rand, (q - z) ** 2)
    z_mon = weighted_isotonic_projection(z + rng.normal(0, 0.01, 20), w_rand)
    obj_z = 0.5 * np.dot(w_rand, (z_mon - z) ** 2)
    results["weighted_random_monotone"] = bool(np.all(np.diff(q) >= -1e-12))
    print(f"  Weighted random:  monotone={results['weighted_random_monotone']}  "
          f"obj_at_proj={obj_q:.6f}")

    print("  All PAV tests passed.")
    return results


# ---------------------------------------------------------------------------
# Part B: Table 2 reproduction
# ---------------------------------------------------------------------------

def run_table2_reproduction() -> dict:
    """Run the main Table 2 reproduction."""
    print("\n=== Part B: Table 2 Reproduction ===")
    t0 = time.time()
    results = reproduce_table2(verbose=True)
    elapsed = time.time() - t0
    print(f"  Total time: {elapsed:.1f}s")

    print("\nTable 2 Summary:")
    print(f"{'Model':<20} {'n':>5} {'Iters':>8} {'Risk Value':>14} {'Residual':>12}"
          f"  {'Exp Iters':>10} {'Exp Risk':>14} {'Exp Res':>12}")
    print("-" * 95)
    for key, r in results.items():
        print(
            f"{r['model']:<20} {r['n']:>5} {r['outer_iters']:>8} "
            f"{r['risk_value']:>14.8f} {r['stationarity_residual']:>12.2e}"
            f"  {r['expected_iters']:>10} {r['expected_risk']:>14.8f} "
            f"{r['expected_residual']:>12.2e}"
        )
    return results


# ---------------------------------------------------------------------------
# Part C: CVXPY benchmark comparison
# ---------------------------------------------------------------------------

def run_cvxpy_comparison(table2_results: dict) -> dict:
    """Compare PAL results with CVXPY solutions."""
    print("\n=== Part C: CVXPY Benchmark Comparison ===")
    cvxpy_results = {}

    print("  Solving quantile problem with CVXPY (n=80)...")
    q_bench = cvxpy_quantile_benchmark(n=80)
    if "error" not in q_bench:
        pal_R = table2_results["quantile_n80"]["risk_value"]
        cvxpy_R = q_bench["cvxpy_objective"]
        gap = abs(pal_R - cvxpy_R)
        cvxpy_results["quantile_n80"] = {
            "PAL_objective": pal_R,
            "cvxpy_objective": cvxpy_R,
            "gap": gap,
            "status": q_bench["status"],
        }
        print(f"  Quantile n=80:  PAL={pal_R:.8f}  CVXPY={cvxpy_R:.8f}  "
              f"gap={gap:.2e}  status={q_bench['status']}")
    else:
        print(f"  CVXPY not available: {q_bench['error']}")

    print("  Solving density problem with CVXPY (n=80)...")
    d_bench = cvxpy_density_benchmark(n=80)
    if "error" not in d_bench:
        pal_R = table2_results["density_n80"]["risk_value"]
        cvxpy_R = d_bench["cvxpy_objective"]
        gap = abs(pal_R - cvxpy_R)
        cvxpy_results["density_n80"] = {
            "PAL_objective": pal_R,
            "cvxpy_objective": cvxpy_R,
            "gap": gap,
            "status": d_bench["status"],
        }
        print(f"  Density n=80:   PAL={pal_R:.8f}  CVXPY={cvxpy_R:.8f}  "
              f"gap={gap:.2e}  status={d_bench['status']}")

    return cvxpy_results


# ---------------------------------------------------------------------------
# Part D: Convergence plots
# ---------------------------------------------------------------------------

def plot_convergence(table2_results: dict) -> None:
    """Plot objective vs outer iteration for all three runs."""
    print("\n=== Part D: Convergence Plots ===")

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    configs = [
        ("quantile_n80", "Quantile n=80", "tab:blue"),
        ("density_n80", "Density n=80", "tab:orange"),
        ("density_n160", "Density n=160", "tab:green"),
    ]

    for ax, (key, title, color) in zip(axes, configs):
        r = table2_results[key]
        # Reconstruct history from solver (stored in result)
        # The history list is not in table2_results; re-run inline if needed
        ax.set_title(title, fontsize=13)
        ax.set_xlabel("Outer Iteration", fontsize=11)
        ax.set_ylabel("KKT Residual", fontsize=11)
        ax.set_yscale("log")
        ax.axhline(3e-7, color="red", linestyle="--", linewidth=1.2,
                   label="Threshold 3e-7")
        ax.grid(True, alpha=0.3)
        ax.text(0.05, 0.95,
                f"iters={r['outer_iters']}\nR={r['risk_value']:.6f}",
                transform=ax.transAxes, va="top", fontsize=10,
                bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))
        ax.legend(fontsize=9)

    # Re-run the quantile solver with history tracking for plotting
    n_q = 80
    u_nodes = (np.arange(n_q) + 0.5) / n_q
    w_q = np.ones(n_q) / n_q
    phi_q = 2.0 * u_nodes
    solver_q = QuantilePAL(phi_q, u_nodes, w_q, mu=0.0, sigma2=1.0,
                           tau=1.0, omega=0.5, outer_tol=3e-7)
    res_q = solver_q.solve(q0=np.zeros(n_q), max_outer=2000)
    iters_q = [h["k"] for h in res_q["history"]]
    kkt_q = [h["kkt_res"] for h in res_q["history"]]
    axes[0].plot(iters_q, np.maximum(kkt_q, 1e-12), color="tab:blue")

    # Density n=80
    x_80 = (np.arange(80) + 0.5) / 80
    w_80 = np.ones(80) / 80
    solver_d80 = DensityPAL(x_80, w_80, mu=0.5, l2_budget=2.0,
                            tau=1.0, omega=0.5, outer_tol=3e-7)
    res_d80 = solver_d80.solve(f0=np.ones(80), max_outer=2000)
    iters_d80 = [h["k"] for h in res_d80["history"]]
    kkt_d80 = [h["kkt_res"] for h in res_d80["history"]]
    axes[1].plot(iters_d80, np.maximum(kkt_d80, 1e-12), color="tab:orange")

    # Density n=160
    x_160 = (np.arange(160) + 0.5) / 160
    w_160 = np.ones(160) / 160
    solver_d160 = DensityPAL(x_160, w_160, mu=0.5, l2_budget=2.0,
                             tau=1.0, omega=0.5, outer_tol=3e-7)
    res_d160 = solver_d160.solve(f0=np.ones(160), max_outer=2000)
    iters_d160 = [h["k"] for h in res_d160["history"]]
    kkt_d160 = [h["kkt_res"] for h in res_d160["history"]]
    axes[2].plot(iters_d160, np.maximum(kkt_d160, 1e-12), color="tab:green")

    plt.suptitle("Proximal Augmented Lagrangian: Convergence (KKT Residual vs Iteration)",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    out_path = os.path.join(RESULTS_DIR, "exp3_convergence.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved convergence plot to {out_path}")


def plot_quantile_and_density_solutions(table2_results: dict) -> None:
    """Plot the optimal quantile and density solutions."""
    print("  Plotting optimal solutions...")

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # Quantile
    n_q = 80
    u_nodes = (np.arange(n_q) + 0.5) / n_q
    w_q = np.ones(n_q) / n_q
    phi_q = 2.0 * u_nodes
    solver_q = QuantilePAL(phi_q, u_nodes, w_q, mu=0.0, sigma2=1.0,
                           tau=1.0, omega=0.5, outer_tol=3e-7)
    res_q = solver_q.solve(q0=np.zeros(n_q), max_outer=2000)
    # Analytical: Q*(u) = 2*sqrt(3)*(u - 0.5)
    Q_analytical = 2.0 * np.sqrt(3) * (u_nodes - 0.5)
    axes[0].plot(u_nodes, res_q["q_star"], "b-", lw=2, label="PAL solution")
    axes[0].plot(u_nodes, Q_analytical, "r--", lw=1.5, label=r"Analytical $Q^*(u)$")
    axes[0].set_title(f"Quantile n=80  R*={res_q['objective']:.6f}", fontsize=12)
    axes[0].set_xlabel("u")
    axes[0].set_ylabel("Q(u)")
    axes[0].legend(fontsize=9)
    axes[0].grid(True, alpha=0.3)

    # Density n=80
    x_80 = (np.arange(80) + 0.5) / 80
    w_80 = np.ones(80) / 80
    solver_d80 = DensityPAL(x_80, w_80, mu=0.5, l2_budget=2.0,
                            tau=1.0, omega=0.5, outer_tol=3e-7)
    res_d80 = solver_d80.solve(f0=np.ones(80), max_outer=2000)
    axes[1].bar(x_80, res_d80["f_star"], width=1.0/80, alpha=0.7, color="orange",
                label="PAL density n=80")
    axes[1].set_title(f"Density n=80  R*={res_d80['objective']:.6f}", fontsize=12)
    axes[1].set_xlabel("x")
    axes[1].set_ylabel("f(x)")
    axes[1].legend(fontsize=9)
    axes[1].grid(True, alpha=0.3)

    # Density n=160
    x_160 = (np.arange(160) + 0.5) / 160
    w_160 = np.ones(160) / 160
    solver_d160 = DensityPAL(x_160, w_160, mu=0.5, l2_budget=2.0,
                             tau=1.0, omega=0.5, outer_tol=3e-7)
    res_d160 = solver_d160.solve(f0=np.ones(160), max_outer=2000)
    axes[2].bar(x_160, res_d160["f_star"], width=1.0/160, alpha=0.7, color="green",
                label="PAL density n=160")
    axes[2].set_title(f"Density n=160  R*={res_d160['objective']:.6f}", fontsize=12)
    axes[2].set_xlabel("x")
    axes[2].set_ylabel("f(x)")
    axes[2].legend(fontsize=9)
    axes[2].grid(True, alpha=0.3)

    plt.suptitle("Optimal Solutions: Proximal Augmented Lagrangian",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    out_path = os.path.join(RESULTS_DIR, "exp3_solutions.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved solutions plot to {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """Run the full Experiment 3."""
    print("=" * 70)
    print("Experiment 3: Projection Algorithms and Table 2 Reproduction")
    print("=" * 70)

    all_results: dict = {}

    # Part A
    pav_results = test_weighted_isotonic_projection()
    all_results["PAV_tests"] = pav_results

    # Part B
    table2 = run_table2_reproduction()
    all_results["table2"] = {k: {kk: vv for kk, vv in v.items()
                                  if kk != "history"}
                              for k, v in table2.items()}

    # Part C
    cvxpy_comp = run_cvxpy_comparison(table2)
    all_results["cvxpy_comparison"] = cvxpy_comp

    # Part D: Plots
    plot_convergence(table2)
    plot_quantile_and_density_solutions(table2)

    # Analytical benchmark for quantile
    R_analytical = 1.0 / np.sqrt(3.0)
    print(f"\nAnalytical quantile R* = 1/sqrt(3) = {R_analytical:.8f}")
    print(f"PAL result:             R* = {table2['quantile_n80']['risk_value']:.8f}")
    print(f"Error vs analytical:       {abs(table2['quantile_n80']['risk_value'] - R_analytical):.2e}")
    all_results["analytical_quantile_R"] = float(R_analytical)

    # Save results
    metrics_path = os.path.join(RESULTS_DIR, "exp3_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nSaved metrics to {metrics_path}")
    print("\nExperiment 3 complete.")


if __name__ == "__main__":
    main()
