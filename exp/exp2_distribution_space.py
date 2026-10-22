"""
exp2_distribution_space.py
==========================
Experiment script for distribution-space worst-case spectral risk models.

  Part B  –  GeometricMomentModel
  Part C  –  ExponentialKLModel (verifying xi1*≈2.1885, xi2*≈1.3360,
                                   x_alpha*≈1.5808, epsilon_min≈0.1932)
  Part D  –  GaussianKLModel

Figures are saved to /workspace/project/results/.
Metrics are saved to /workspace/project/results/exp2_metrics.json.
"""

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from special_functions import I0, I1, J0, J1
from distribution_models import (
    GeometricMomentModel,
    ExponentialKLModel,
    GaussianKLModel,
    PartialMomentModel,
)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

metrics: dict = {}

# ---------------------------------------------------------------------------
# Part B – GeometricMomentModel
# ---------------------------------------------------------------------------
print("=" * 60)
print("PART B: GeometricMomentModel")
print("=" * 60)


# Feasibility: need c < ln(w0 * mu).
# With w0=2, mu=1, nu=2: feasible for c < ln(2) ≈ 0.693.
# Use c=0.3 to demonstrate the geometric moment constraint.
model_B = GeometricMomentModel(
    mu=1.0,
    c=0.3,
    w0=2.0,
    nu=2.0,
    a=0.5,
    b=3.0,
)

sol_B = model_B.solve()
print(f"  eta1*   = {sol_B['eta1_star']:.6f}")
print(f"  zeta1*  = {sol_B['zeta1_star']:.6f}")
print(f"  x_L*    = {sol_B['x_L']:.6f}")
print(f"  x_U*    = {sol_B['x_U']:.6f}")
print(f"  R*      = {sol_B['R_star']:.6f}")
print(f"  CDF grid shape: {sol_B['x_grid'].shape}, F values in [{sol_B['F_star'].min():.4f}, {sol_B['F_star'].max():.4f}]")

# Verify CDF is monotone
assert np.all(np.diff(sol_B["F_star"]) >= -1e-8), "CDF must be non-decreasing"
print("  CDF is non-decreasing: OK")

metrics["partB"] = {
    "eta1_star": sol_B["eta1_star"],
    "zeta1_star": sol_B["zeta1_star"],
    "x_L": sol_B["x_L"],
    "x_U": sol_B["x_U"],
    "R_star": sol_B["R_star"],
}

# Figure: worst-case CDF
fig_B, axes_B = plt.subplots(1, 2, figsize=(12, 4))
axes_B[0].plot(sol_B["x_grid"], sol_B["F_star"], "b-", lw=2)
axes_B[0].axvline(sol_B["x_L"], color="g", ls="--", lw=1.2, label=r"$x_L^*$")
axes_B[0].axvline(sol_B["x_U"], color="r", ls="--", lw=1.2, label=r"$x_U^*$")
axes_B[0].set_xlabel("$x$")
axes_B[0].set_ylabel("$F^*(x)$")
axes_B[0].set_title("Geometric Moment Model – Worst-Case CDF")
axes_B[0].legend(fontsize=9)
axes_B[0].grid(True, alpha=0.3)

# Density (dF*/dx) via finite differences
dx = np.diff(sol_B["x_grid"])
dF = np.diff(sol_B["F_star"])
f_approx = dF / dx
x_mid = 0.5 * (sol_B["x_grid"][:-1] + sol_B["x_grid"][1:])
axes_B[1].plot(x_mid, f_approx, "b-", lw=2)
axes_B[1].set_xlabel("$x$")
axes_B[1].set_ylabel("$f^*(x)$")
axes_B[1].set_title("Geometric Moment Model – Worst-Case Density (approx)")
axes_B[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "fig_B_geometric_moment.png"), dpi=120)
plt.close()
print("  Figure saved: fig_B_geometric_moment.png")


# ---------------------------------------------------------------------------
# Part C – ExponentialKLModel (Figure 4)
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("PART C: ExponentialKLModel")
print("=" * 60)

theta_C = 1.0
b_C = 5.0
alpha_C = 0.95
mu_C = 0.5
eps_C = 0.2

model_C = ExponentialKLModel(
    theta=theta_C, b=b_C, alpha=alpha_C, mu=mu_C, epsilon=eps_C
)

# Minimum epsilon
eps_min = model_C.epsilon_min()
print(f"  epsilon_min = {eps_min:.6f}  (expected ≈ 0.1932)")

sol_C = model_C.solve()
print(f"  xi1*        = {sol_C['xi1_star']:.6f}  (expected ≈ 2.1885)")
print(f"  xi2*        = {sol_C['xi2_star']:.6f}  (expected ≈ 1.3360)")
print(f"  x_alpha*    = {sol_C['x_alpha_star']:.6f}  (expected ≈ 1.5808)")
print(f"  ES*         = {sol_C['ES_star']:.6f}")

# Verification
ver_C = model_C.verify(sol_C)
print(f"\n  Verification residuals:")
for k, v in ver_C.items():
    print(f"    {k:30s} = {v:.2e}")

# Tolerance checks
assert abs(sol_C["xi1_star"] - 2.1885) < 0.01, \
    f"xi1* mismatch: {sol_C['xi1_star']:.4f} vs 2.1885"
assert abs(sol_C["xi2_star"] - 1.3360) < 0.01, \
    f"xi2* mismatch: {sol_C['xi2_star']:.4f} vs 1.3360"
assert abs(sol_C["x_alpha_star"] - 1.5808) < 0.01, \
    f"x_alpha* mismatch: {sol_C['x_alpha_star']:.4f} vs 1.5808"
assert abs(eps_min - 0.193193) < 0.005, \
    f"eps_min mismatch: {eps_min:.6f} vs 0.1932"
print("\n  All parameter checks PASSED.")

metrics["partC"] = {
    "xi1_star": sol_C["xi1_star"],
    "xi2_star": sol_C["xi2_star"],
    "x_alpha_star": sol_C["x_alpha_star"],
    "ES_star": sol_C["ES_star"],
    "epsilon_min": eps_min,
    **{k: float(v) for k, v in ver_C.items()},
}

# Figure 4: worst-case density and reference
x_C = sol_C["x_grid"]
f_C = sol_C["f_star"]
g_ref = theta_C * np.exp(-theta_C * x_C)

fig4, axes4 = plt.subplots(1, 2, figsize=(12, 5))

axes4[0].plot(x_C, f_C, "b-", lw=2, label=r"$f^*(x)$")
axes4[0].plot(x_C, g_ref, "r--", lw=1.5, label=r"$g_\theta(x)$")
axes4[0].axvline(sol_C["x_alpha_star"], color="g", ls=":", lw=1.5,
                 label=r"$x_{\alpha}^*$")
axes4[0].set_xlabel("$x$")
axes4[0].set_ylabel("Density")
axes4[0].set_title(f"Figure 4: Exponential KL Model\n"
                   f"Worst-Case vs Reference Density\n"
                   fr"$\theta={theta_C},b={b_C},\alpha={alpha_C},\mu={mu_C},\varepsilon={eps_C}$")
axes4[0].legend(fontsize=9)
axes4[0].grid(True, alpha=0.3)

# Epsilon sensitivity: vary epsilon
eps_range = np.linspace(eps_min + 0.001, 0.5, 40)
xi1_vals, xi2_vals, ES_vals = [], [], []
for eps_v in eps_range:
    try:
        m_tmp = ExponentialKLModel(theta_C, b_C, alpha_C, mu_C, eps_v)
        s_tmp = m_tmp.solve()
        xi1_vals.append(s_tmp["xi1_star"])
        xi2_vals.append(s_tmp["xi2_star"])
        ES_vals.append(s_tmp["ES_star"])
    except Exception:
        xi1_vals.append(np.nan)
        xi2_vals.append(np.nan)
        ES_vals.append(np.nan)

axes4[1].plot(eps_range, ES_vals, "b-", lw=2, label=r"$ES^*$")
axes4[1].axvline(eps_C, color="r", ls="--", lw=1.2, label=r"$\varepsilon=0.2$")
axes4[1].axvline(eps_min, color="g", ls=":", lw=1.2,
                 label=fr"$\varepsilon_{{\min}}\approx{eps_min:.4f}$")
axes4[1].set_xlabel(r"KL budget $\varepsilon$")
axes4[1].set_ylabel(r"$ES^*$")
axes4[1].set_title("ES* vs KL Budget")
axes4[1].legend(fontsize=9)
axes4[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "fig_C_exponential_kl.png"), dpi=120)
plt.close()
print("  Figure 4 saved: fig_C_exponential_kl.png")


# ---------------------------------------------------------------------------
# Part D – GaussianKLModel
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("PART D: GaussianKLModel")
print("=" * 60)

m_D = 0.0
s_D = 1.0
mu_D = 0.0
alpha_D = 0.95
eps_D = 0.2

model_D = GaussianKLModel(m=m_D, s=s_D, mu=mu_D, alpha=alpha_D, epsilon=eps_D)

feas = model_D.feasibility_check()
mu_bar = (mu_D - m_D) / s_D
eps_threshold = mu_bar ** 2 / 2.0
print(f"  mu_bar = {mu_bar:.4f}")
print(f"  Feasibility threshold (mu_bar^2/2) = {eps_threshold:.6f}")
print(f"  epsilon = {eps_D:.4f} >= threshold: {feas}")

sol_D = model_D.solve()
print(f"\n  lambda1     = {sol_D['lambda1']:.6f}")
print(f"  lambda2     = {sol_D['lambda2']:.6f}")
print(f"  x_alpha_bar = {sol_D['x_alpha_bar']:.6f}")
print(f"  x_alpha     = {sol_D['x_alpha']:.6f}")
print(f"  ES*         = {sol_D['ES_star']:.6f}")
print(f"  chi         = {sol_D['chi']:.6f}")

# Compute chi via the standalone method
chi_standalone = model_D.compute_chi()
print(f"  chi (standalone) = {chi_standalone:.6f}")
assert abs(chi_standalone - sol_D["chi"]) < 1e-8, "chi mismatch"
print("  chi consistency check: PASSED")

# Verify density integrates to 1 and has correct mean
from scipy.integrate import quad as _quad
def _f_density(x: float) -> float:
    x_bar = (x - m_D) / s_D
    from scipy.stats import norm as _norm
    phi_val = _norm.pdf(x_bar) / s_D
    xa_bar = sol_D["x_alpha_bar"]
    if x_bar <= xa_bar:
        return sol_D["C1"] * phi_val * np.exp(sol_D["lambda1"] * x_bar)
    else:
        return sol_D["C2"] * phi_val * np.exp(sol_D["lambda2"] * x_bar)

norm_check, _ = _quad(_f_density, -20.0, 20.0)
mean_check, _ = _quad(lambda x: x * _f_density(x), -20.0, 20.0)
print(f"\n  Normalization check: {norm_check:.8f}  (should be 1)")
print(f"  Mean check:          {mean_check:.8f}  (should be {mu_D})")

metrics["partD"] = {
    "lambda1": sol_D["lambda1"],
    "lambda2": sol_D["lambda2"],
    "x_alpha_bar": sol_D["x_alpha_bar"],
    "ES_star": sol_D["ES_star"],
    "chi": sol_D["chi"],
    "normalization_check": float(norm_check),
    "mean_check": float(mean_check),
}

# Epsilon sweep for chi
print("\n  Computing chi vs epsilon sweep...")
eps_range_D = np.linspace(eps_threshold + 0.001, 0.8, 50)
chi_vals = []
ES_D_vals = []
for eps_v in eps_range_D:
    try:
        m_tmp = GaussianKLModel(m_D, s_D, mu_D, alpha_D, eps_v)
        if m_tmp.feasibility_check():
            s_tmp = m_tmp.solve()
            chi_vals.append(s_tmp["chi"])
            ES_D_vals.append(s_tmp["ES_star"])
        else:
            chi_vals.append(np.nan)
            ES_D_vals.append(np.nan)
    except Exception:
        chi_vals.append(np.nan)
        ES_D_vals.append(np.nan)

fig_D, axes_D = plt.subplots(1, 2, figsize=(12, 5))

# Panel (a): worst-case density
x_D = sol_D["x_grid"]
f_D = sol_D["f_star"]
from scipy.stats import norm as _norm_stats
g_D = _norm_stats.pdf((x_D - m_D) / s_D) / s_D

axes_D[0].plot(x_D, f_D, "b-", lw=2, label=r"$f^*(x)$ worst-case")
axes_D[0].plot(x_D, g_D, "r--", lw=1.5, label=r"$g_{m,s}(x)$ reference")
axes_D[0].axvline(sol_D["x_alpha"], color="g", ls=":", lw=1.5,
                  label=fr"$x_\alpha^*={sol_D['x_alpha']:.3f}$")
axes_D[0].set_xlabel("$x$")
axes_D[0].set_ylabel("Density")
axes_D[0].set_title(
    f"Gaussian KL Model – Worst-Case Density\n"
    fr"$m={m_D},s={s_D},\mu={mu_D},\alpha={alpha_D},\varepsilon={eps_D}$"
)
axes_D[0].legend(fontsize=9)
axes_D[0].grid(True, alpha=0.3)

# Panel (b): chi and ES* vs epsilon
valid_D = ~np.isnan(chi_vals)
ax_chi = axes_D[1]
ax_ES = ax_chi.twinx()
line1, = ax_chi.plot(eps_range_D[valid_D], np.array(chi_vals)[valid_D],
                     "b-", lw=2, label=r"$\chi(\alpha,\varepsilon;\bar\mu)$")
line2, = ax_ES.plot(eps_range_D[valid_D], np.array(ES_D_vals)[valid_D],
                    "r-", lw=2, label=r"$ES^*$")
ax_chi.axvline(eps_D, color="k", ls="--", lw=1.2,
               label=fr"$\varepsilon={eps_D}$")
ax_chi.set_xlabel(r"KL budget $\varepsilon$")
ax_chi.set_ylabel(r"$\chi$", color="b")
ax_ES.set_ylabel(r"$ES^*$", color="r")
ax_chi.set_title(r"$\chi$ and $ES^*$ vs KL Budget")
lines = [line1, line2]
labels = [l.get_label() for l in lines]
ax_chi.legend(lines, labels, fontsize=9)
ax_chi.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "fig_D_gaussian_kl.png"), dpi=120)
plt.close()
print("  Figure saved: fig_D_gaussian_kl.png")


# ---------------------------------------------------------------------------
# Save metrics
# ---------------------------------------------------------------------------
metrics_file = os.path.join(RESULTS_DIR, "exp2_metrics.json")
with open(metrics_file, "w") as f:
    json.dump(metrics, f, indent=2, default=float)
print(f"\nMetrics saved to {metrics_file}")

print("\n" + "=" * 60)
print("exp2_distribution_space.py COMPLETED SUCCESSFULLY")
print("=" * 60)
