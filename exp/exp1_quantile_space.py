"""
exp1_quantile_space.py
======================
Experiment script for quantile-space worst-case spectral risk models.

  Part A  –  CentralMomentModel (kappa=3 power spectrum + kappa=2 ES check)
  Part B  –  WassersteinESModel  (Figure 1)
  Part C  –  MeanVarianceESBandModel (Figure 2)
  Part D  –  CVXPY numerical validation

Figures are saved to /workspace/project/results/.
Metrics are saved to /workspace/project/results/exp1_metrics.json.
"""

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Make src importable regardless of the working directory
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from special_functions import es_spectrum, power_spectrum
from quantile_models import (
    CentralMomentModel,
    MeanVarianceESBandModel,
    WassersteinESModel,
    numerical_validation_cvxpy,
)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

metrics: dict = {}

# ---------------------------------------------------------------------------
# Part A – CentralMomentModel
# ---------------------------------------------------------------------------
print("=" * 60)
print("PART A: CentralMomentModel")
print("=" * 60)

# kappa=3, power spectrum phi(u)=3u^2
phi_power3 = lambda u: power_spectrum(u, beta=3.0)
model_A = CentralMomentModel(
    phi_func=phi_power3,
    mu=0.0,
    m_kappa=1.0,
    kappa=3,
    n_grid=2000,
)
sol_A = model_A.solve()
print(f"  gamma1*  = {sol_A['gamma1_star']:.6f}")
print(f"  lambda1* = {sol_A['lambda1_star']:.6f}")
print(f"  Q* shape : {sol_A['Q_star'].shape}")
print(f"  R*       = {sol_A['R_star']:.6f}")

kkt_A = model_A.verify_kkt(sol_A)
print(f"  KKT mean residual      = {kkt_A['mean_residual']:.2e}")
print(f"  KKT moment binding res = {kkt_A['moment_binding_residual']:.2e}")
print(f"  Q* monotone            = {kkt_A['Q_monotone']}")

metrics["partA_kappa3"] = {
    "gamma1_star": sol_A["gamma1_star"],
    "lambda1_star": sol_A["lambda1_star"],
    "R_star": sol_A["R_star"],
    "mean_residual": kkt_A["mean_residual"],
}

# kappa=2 mean-variance special case with phi = ES spectrum at alpha=0.9
alpha_mv = 0.9
phi_es = lambda u: es_spectrum(u, alpha_mv)
sigma_test = 2.0
model_A2 = CentralMomentModel(
    phi_func=phi_es,
    mu=1.0,
    m_kappa=sigma_test ** 2,
    kappa=2,
    n_grid=2000,
)
mv_result = model_A2.mean_variance_case(sigma=sigma_test)
R_mv_analytical = 1.0 + sigma_test * np.sqrt(alpha_mv / (1.0 - alpha_mv))

print(f"\n  Mean-variance ES (alpha={alpha_mv}, sigma={sigma_test}):")
print(f"    sigma_phi     = {mv_result['sigma_phi']:.6f}")
print(f"    R* (model)    = {mv_result['R_star']:.6f}")
print(f"    R* (formula)  = {R_mv_analytical:.6f}")
print(f"    Match:          {abs(mv_result['R_star'] - R_mv_analytical) < 1e-6}")

metrics["partA_mv_case"] = {
    "sigma_phi": mv_result["sigma_phi"],
    "R_star_model": mv_result["R_star"],
    "R_star_formula": R_mv_analytical,
    "match": bool(abs(mv_result["R_star"] - R_mv_analytical) < 1e-6),
}

# Plot Q*(u) for kappa=3
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
u_grid = model_A.u_grid
axes[0].plot(u_grid, sol_A["Q_star"], "b-", lw=2, label=r"$Q^*(u)$, $\kappa=3$")
axes[0].set_xlabel("$u$")
axes[0].set_ylabel("$Q^*(u)$")
axes[0].set_title("Central Moment Model – Worst-Case Quantile Function")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(u_grid, model_A2.u_grid, "k--", lw=1.5, label="uniform")
axes[1].plot(u_grid, mv_result["Q_star"] / (sigma_test / mv_result["sigma_phi"]) + 1.0,
             "r-", lw=2, label=r"$Q^*(u)$, MV")
axes[1].set_xlabel("$u$")
axes[1].set_ylabel("$Q^*(u)$")
axes[1].set_title("Mean-Variance Case – ES Spectrum")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "fig_A_central_moment.png"), dpi=120)
plt.close()
print("\n  Figure saved: fig_A_central_moment.png")


# ---------------------------------------------------------------------------
# Part B – WassersteinESModel (Figure 1)
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("PART B: WassersteinESModel")
print("=" * 60)

phi_func_B = lambda u: power_spectrum(u, beta=3.0)   # phi(u) = 3u^2
Q_G_func = lambda u: -np.log(1.0 - u)               # Exp(1) quantile

alpha_B = 0.9
eps_B = 0.35
c_B = 3.5

model_B = WassersteinESModel(
    phi_func=phi_func_B,
    Q_G_func=Q_G_func,
    alpha=alpha_B,
    epsilon=eps_B,
    c=c_B,
)

thresh_B = model_B.compute_threshold()
print(f"  c_G      = {thresh_B['c_G']:.6f}")
print(f"  A        = {thresh_B['A']:.6f}")
print(f"  B        = {thresh_B['B']:.6f}")
print(f"  c_dagger = {thresh_B['c_dagger']:.6f}  (expected ≈ 4.010)")
print(f"  c_max    = {thresh_B['c_max']:.6f}")

sol_B = model_B.solve()
print(f"\n  Solving at c={c_B}, epsilon={eps_B}:")
print(f"    regime   = {sol_B['regime']}")
print(f"    lambda_c = {sol_B['lambda_c']:.6f}")
print(f"    lambda_w = {sol_B['lambda_w']:.6f}")
print(f"    R*       = {sol_B['R_star']:.6f}")

kkt_B = model_B.verify_kkt(sol_B)
print(f"    Wasserstein norm   = {kkt_B['wasserstein_norm']:.6f}  (≤ {eps_B})")
print(f"    ES floor slack     = {kkt_B['es_floor_slack']:.6e}")
print(f"    CS Wasserstein     = {kkt_B['cs_wasserstein']:.2e}")

metrics["partB"] = {
    "c_dagger": thresh_B["c_dagger"],
    "c_G": thresh_B["c_G"],
    "R_star_at_c35": sol_B["R_star"],
    "regime": sol_B["regime"],
}

# Figure 1
fig1_data = model_B.figure1_sweep()

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Panel (a): R* vs c
panel_a = fig1_data["panel_a"]
axes[0].plot(panel_a["c_vals"], panel_a["R_vals"], "b-", lw=2)
axes[0].axvline(panel_a["c_dagger"], color="r", ls="--", lw=1.5, label=r"$c^\dagger$")
axes[0].axvline(panel_a["c_max"], color="g", ls="--", lw=1.5, label=r"$c_{\max}$")
axes[0].scatter([c_B], [sol_B["R_star"]], color="k", zorder=5, s=60, label=f"c={c_B}")
axes[0].set_xlabel("ES floor $c$")
axes[0].set_ylabel(r"$R^*$")
axes[0].set_title("Figure 1(a): Worst-Case Risk vs ES Floor")
axes[0].legend(fontsize=9)
axes[0].grid(True, alpha=0.3)

# Panel (b): R* vs epsilon
panel_b = fig1_data["panel_b"]
valid = ~np.isnan(panel_b["R_vals"])
axes[1].plot(panel_b["eps_vals"][valid], panel_b["R_vals"][valid], "b-", lw=2)
axes[1].axvline(eps_B, color="r", ls="--", lw=1.5, label=f"eps={eps_B}")
axes[1].set_xlabel(r"Wasserstein radius $\epsilon$")
axes[1].set_ylabel(r"$R^*$")
axes[1].set_title("Figure 1(b): Worst-Case Risk vs Wasserstein Radius")
axes[1].legend(fontsize=9)
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "fig_B_wasserstein_es.png"), dpi=120)
plt.close()
print("\n  Figure 1 saved: fig_B_wasserstein_es.png")


# ---------------------------------------------------------------------------
# Part C – MeanVarianceESBandModel (Figure 2)
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("PART C: MeanVarianceESBandModel")
print("=" * 60)

mu_C = 3.0
sigma_C = 10.0
alpha_C = 0.9
phi_C = lambda u: power_spectrum(u, beta=3.0)

# ---- Case 1: both constraints inactive (19 <= bar_c <= 25) ----
# bar_c ≈ 22.1, so c_l=19 <= bar_c <= c_u=25 → Case 1
model_C1 = MeanVarianceESBandModel(
    phi_func=phi_C, mu=mu_C, sigma=sigma_C, alpha=alpha_C,
    c_l=19.0, c_u=25.0,
)
bm_C = model_C1.compute_benchmark()
print(f"  sigma_phi = {bm_C['sigma_phi']:.6f}")
print(f"  bar_c     = {bm_C['bar_c']:.6f}  (expected ≈ 22.1)")
print(f"  M_alpha   = {bm_C['M_alpha']:.6f}  (expected = 33.0)")

sol_C1 = model_C1.solve()
print(f"\n  Case 1 (c_l=19, c_u=25): case={sol_C1['case']}, R*={sol_C1['R_star']:.4f}")

# ---- Case 2: floor active (c_l=25 > bar_c=22.1, c_u=35 > bar_c) ----
model_C2 = MeanVarianceESBandModel(
    phi_func=phi_C, mu=mu_C, sigma=sigma_C, alpha=alpha_C,
    c_l=25.0, c_u=35.0,
)
sol_C2 = model_C2.solve()
print(f"  Case 2 (c_l=25, c_u=35): case={sol_C2['case']}, R*={sol_C2['R_star']:.4f}, "
      f"lambda_l={sol_C2['lambda_l']:.4f}")

# ---- Case 3: cap active (c_l=5 < bar_c, c_u=19 < bar_c) ----
model_C3 = MeanVarianceESBandModel(
    phi_func=phi_C, mu=mu_C, sigma=sigma_C, alpha=alpha_C,
    c_l=5.0, c_u=19.0,
)
sol_C3 = model_C3.solve()
print(f"  Case 3 (c_l=5, c_u=19):  case={sol_C3['case']}, R*={sol_C3['R_star']:.4f}")

# Normal-cone check for Case 3
if not np.isnan(sol_C3.get("lambda1", np.nan)):
    nc = model_C3.normal_cone_check(
        sol_C3["Q_star"],
        sol_C3["lambda1"],
        sol_C3["lambda_l"],
        sol_C3["lambda_u"],
        sol_C3["gamma1"],
    )
    print(f"    Normal-cone Pi_min={nc['Pi_min']:.2e}, Pi_max={nc['Pi_max']:.2e}, "
          f"Pi_terminal={nc['Pi_terminal']:.2e}")

metrics["partC"] = {
    "bar_c": bm_C["bar_c"],
    "M_alpha": bm_C["M_alpha"],
    "R_star_case1": sol_C1["R_star"],
    "R_star_case2": sol_C2["R_star"],
    "R_star_case3": sol_C3["R_star"],
    "case3_type": str(sol_C3["case"]),
}

# Figure 2: sweep c_u
print("\n  Generating Figure 2 sweep...")
c_u_range = np.linspace(mu_C + 1.0, bm_C["bar_c"] + 6.0, 100)
model_fig2 = MeanVarianceESBandModel(
    phi_func=phi_C, mu=mu_C, sigma=sigma_C, alpha=alpha_C,
    c_l=5.0, c_u=bm_C["bar_c"],  # placeholder c_u
)
sweep2 = model_fig2.figure2_sweep(c_u_range=c_u_range)

fig2, ax2 = plt.subplots(figsize=(8, 5))
valid2 = ~np.isnan(sweep2["R_vals"])
ax2.plot(sweep2["c_u_vals"][valid2], sweep2["R_vals"][valid2], "b-", lw=2)
ax2.axvline(sweep2["bar_c"], color="r", ls="--", lw=1.5,
            label=r"$\bar{c}\approx 22.1$")
ax2.axhline(sol_C1["R_star"], color="g", ls=":", lw=1.5,
            label=r"$R^*$ (Case 1)")
ax2.scatter([19.0], [sol_C3["R_star"]], color="k", zorder=5, s=60,
            label=r"$c_u=19$")
ax2.set_xlabel(r"ES cap $c_u$")
ax2.set_ylabel(r"$R^*$")
ax2.set_title("Figure 2: Worst-Case Risk vs ES Cap\n"
              r"$\mu=3,\sigma=10,\alpha=0.9,\phi(u)=3u^2$")
ax2.legend(fontsize=9)
ax2.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "fig_C_mv_es_band.png"), dpi=120)
plt.close()
print("  Figure 2 saved: fig_C_mv_es_band.png")


# ---------------------------------------------------------------------------
# Part D – CVXPY numerical validation
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("PART D: CVXPY Numerical Validation")
print("=" * 60)

# -- Model A: central moment (kappa=2 only for CVXPY) --
print("\n  [A] Central moment model (kappa=2, phi=3u^2):")
phi_pow3 = lambda u: power_spectrum(u, beta=3.0)
cvxpy_A = numerical_validation_cvxpy(
    "central_moment",
    {
        "phi_func": phi_pow3,
        "mu": 0.0,
        "m_kappa": 1.0,
        "kappa": 2,
    },
    n_grid=80,
)
# Analytical: R* = mu + sqrt(m_kappa) * sigma_phi = 0 + 1 * sigma_phi
from special_functions import sigma_phi as _sp
from quantile_models import _make_grid
u80, w80 = _make_grid(80)
phi80 = phi_pow3(u80)
sp80 = _sp(phi80, w80)
R_an_A = 0.0 + 1.0 * sp80  # kappa=2, sigma=sqrt(m_kappa)=1
print(f"    CVXPY R*     = {cvxpy_A['R_star']:.6f}")
print(f"    Analytical R*= {R_an_A:.6f}")
print(f"    Difference   = {abs(cvxpy_A['R_star'] - R_an_A):.2e}")
print(f"    CVXPY status = {cvxpy_A['status']}")

metrics["partD_central_moment"] = {
    "cvxpy_R_star": cvxpy_A["R_star"],
    "analytical_R_star": R_an_A,
    "diff": abs(cvxpy_A["R_star"] - R_an_A),
    "status": cvxpy_A["status"],
}

# -- Model B: Wasserstein + ES --
print("\n  [B] Wasserstein+ES model (alpha=0.9, epsilon=0.35, c=3.5):")
cvxpy_B = numerical_validation_cvxpy(
    "wasserstein_es",
    {
        "phi_func": phi_func_B,
        "Q_G_func": Q_G_func,
        "alpha": alpha_B,
        "epsilon": eps_B,
        "c": c_B,
        "R_star_analytical": sol_B["R_star"],
    },
    n_grid=80,
)
print(f"    CVXPY R*     = {cvxpy_B['R_star']:.6f}")
print(f"    Analytical R*= {sol_B['R_star']:.6f}")
print(f"    Difference   = {abs(cvxpy_B['R_star'] - sol_B['R_star']):.2e}")
print(f"    CVXPY status = {cvxpy_B['status']}")

metrics["partD_wasserstein_es"] = {
    "cvxpy_R_star": cvxpy_B["R_star"],
    "analytical_R_star": sol_B["R_star"],
    "diff": abs(cvxpy_B["R_star"] - sol_B["R_star"]),
    "status": cvxpy_B["status"],
}

# -- Model C: Mean-variance + ES band (Case 3) --
print("\n  [C] Mean-variance+ES band model (Case 3, c_l=5, c_u=19):")
cvxpy_C = numerical_validation_cvxpy(
    "mv_es_band",
    {
        "phi_func": phi_C,
        "mu": mu_C,
        "sigma": sigma_C,
        "alpha": alpha_C,
        "c_l": 5.0,
        "c_u": 19.0,
        "R_star_analytical": sol_C3["R_star"],
    },
    n_grid=80,
)
print(f"    CVXPY R*     = {cvxpy_C['R_star']:.6f}")
print(f"    Analytical R*= {sol_C3['R_star']:.6f}")
print(f"    Difference   = {abs(cvxpy_C['R_star'] - sol_C3['R_star']):.2e}")
print(f"    CVXPY status = {cvxpy_C['status']}")

metrics["partD_mv_es_band"] = {
    "cvxpy_R_star": cvxpy_C["R_star"],
    "analytical_R_star": sol_C3["R_star"],
    "diff": abs(cvxpy_C["R_star"] - sol_C3["R_star"]),
    "status": cvxpy_C["status"],
}

# Plot Q* comparison for Model C
fig3, ax3 = plt.subplots(figsize=(8, 5))
u80, w80 = _make_grid(80)
ax3.plot(u80, cvxpy_C["Q_star"], "b-", lw=2, label="CVXPY")
# Interpolate analytical Q* to the 80-node grid
from scipy.interpolate import interp1d
if sol_C3["Q_star"] is not None:
    interp_Q = interp1d(model_C3.u_grid, sol_C3["Q_star"], bounds_error=False,
                        fill_value="extrapolate")
    Q_an_80 = interp_Q(u80)
    ax3.plot(u80, Q_an_80, "r--", lw=2, label="Analytical")
ax3.set_xlabel("$u$")
ax3.set_ylabel("$Q^*(u)$")
ax3.set_title("Case 3: CVXPY vs Analytical Q* (c_l=5, c_u=19)")
ax3.legend()
ax3.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "fig_D_cvxpy_comparison.png"), dpi=120)
plt.close()
print("\n  Figure saved: fig_D_cvxpy_comparison.png")


# ---------------------------------------------------------------------------
# Save metrics
# ---------------------------------------------------------------------------
metrics_file = os.path.join(RESULTS_DIR, "exp1_metrics.json")
with open(metrics_file, "w") as f:
    json.dump(metrics, f, indent=2, default=float)
print(f"\nMetrics saved to {metrics_file}")

print("\n" + "=" * 60)
print("exp1_quantile_space.py COMPLETED SUCCESSFULLY")
print("=" * 60)
