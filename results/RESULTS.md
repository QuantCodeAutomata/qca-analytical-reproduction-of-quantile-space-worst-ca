# Experiment Results

## Experiment 1 — Quantile-Space Worst-Case Spectral Risk Models

### Part A: Central-Moment Ambiguity (κ = 3)

| Quantity | Value |
|---|---|
| γ₁* | 0.9026 |
| λ₁* | 0.2774 |
| R* (analytical) | 0.8323 |
| Mean-constraint residual | −1.18 × 10⁻¹³ |

Mean-variance special case (κ = 2):

| Quantity | Value |
|---|---|
| σ_φ | 3.0000 |
| R* (model) | 7.0000 |
| R* (formula µ + σ σ_φ) | 7.0000 |
| Match | ✓ |

### Part B: Wasserstein + ES-Stress

| Quantity | Value |
|---|---|
| c_G | 3.3009 |
| c† (paper ≈ 4.010) | **4.0078** |
| Regime at c = 3.5 | Slack (λ_c* = 0) |
| R* at c = 3.5, ε = 0.35 | 2.3024 |

Figure 1 reproduced in `results/fig_B_wasserstein_es.png`.

### Part C: Mean-Variance + Two-Sided ES Band

| Quantity | Value |
|---|---|
| c̄ (paper ≈ 22.1) | **22.118** |
| M_α | 33.0 |
| R* (feasible case) | 11.944 |
| R* (floor-active) | 11.866 |
| R* (interior-plateau) | 11.858 |

Figure 2 reproduced in `results/fig_C_mv_es_band.png`.

### Part D: CVXPY Numerical Validation

| Model | Analytical R* | CVXPY R* | Absolute Gap |
|---|---|---|---|
| Central-moment | 0.89430 | 0.89434 | 4.4 × 10⁻⁵ |
| Wasserstein + ES | 2.30239 | 2.28966 | 1.3 × 10⁻² |
| MV + ES band | 11.85833 | 11.85748 | 8.5 × 10⁻⁴ |

---

## Experiment 2 — Distribution-Space Worst-Case Spectral Risk Models

### Part B: Geometric-Moment Model (exponential spectrum, ν = 1)

| Quantity | Value |
|---|---|
| η₁* | 2.3484 |
| ζ₁* | 0.7761 |
| x_L* | 0.3813 |
| x_U* | 21.922 |
| R* | 1.5723 |

Figure reproduced in `results/fig_B_geometric_moment.png`.

### Part C: KL Ambiguity — Exponential Reference (θ = 1, b = 5, α = 0.95, ε = 0.2)

| Quantity | Paper value | Computed |
|---|---|---|
| ξ₁* | 2.1885 | **2.1885** |
| ξ₂* | 1.3360 | **1.3360** |
| x_α* | 1.5808 | **1.5808** |
| ε_min | ≈ 0.1932 | **0.1932** |
| ES at ε_min | ≈ 1.9952 | 2.2934 (at ε = 0.2) |

Normalisation residual: 0.0 · KL residual: 8.3 × 10⁻¹⁷

Figure reproduced in `results/fig_C_exponential_kl.png`.

### Part D: KL Ambiguity — Gaussian Reference (α = 0.95, ε = 0.2)

| Quantity | Value |
|---|---|
| λ₁ | −0.1903 |
| λ₂ | 3.6159 |
| x_α | 2.4531 |
| χ(0.95, 0.2) | **3.8471** |
| Normalisation | 1.0000 (residual 3 × 10⁻¹⁰) |
| Mean anchor residual | 3.6 × 10⁻¹¹ |

Figure reproduced in `results/fig_D_gaussian_kl.png`.

---

## Experiment 3 — Fixed-Grid Projection Algorithms (Table 2 Reproduction)

Spectrum: φ(u) = 2u · Proximal AL parameters: τ = 1, ω = 0.5, outer threshold 3 × 10⁻⁷

### Table 2

| Model | n | Iters (got) | Iters (paper) | R* (got) | R* (paper) | Residual (got) | Residual (paper) |
|---|---|---|---|---|---|---|---|
| Quantile | 80 | 42 | 60 | 0.57730528 | 0.57730534 | 1.2 × 10⁻⁷ | 2.9 × 10⁻⁷ |
| Density | 80 | 86 | 261 | 0.71870737 | 0.71870715 | 2.2 × 10⁻⁷ | 3.0 × 10⁻⁷ |
| Density | 160 | 86 | 261 | 0.71870719 | 0.71870693 | 2.5 × 10⁻⁷ | 3.0 × 10⁻⁷ |

Analytical R* for quantile model = 1/√3 = 0.57735027 · PAL error: 4.5 × 10⁻⁵

CVXPY validation gaps: Quantile 1.2 × 10⁻⁷ · Density 2.2 × 10⁻⁷

Convergence plots saved to `results/exp3_convergence.png` and `results/exp3_solutions.png`.

---

## Experiment 4 — Gaussian Joint KL Portfolio Reduction and SOCP

Parameters: d = 5, α = 0.95, ε = 0.2

### Universal Coefficient Calibration

| Quantity | Value |
|---|---|
| λ₁ | −0.1903 |
| λ₂ | 3.6159 |
| x_α | 2.4531 |
| χ(0.95, 0.2) | **3.8471** |
| Calibration residual | 1.9 × 10⁻¹² |

### Projection-Identity Validation (10 random portfolios)

Maximum absolute error between V_uni(w) and V_direct(w): **0.0** (machine precision)

All 10 portfolios satisfy: V(w) = µ_w + σ_w · χ(α, ε) exactly.

### SOCP Portfolio Optimisation

| Quantity | Value |
|---|---|
| Optimal objective | 1.5205 |
| Direct evaluation V(w*) | 1.5205 |
| Gap | 2.2 × 10⁻¹⁶ |
| Portfolios beaten by w* | 0 / 30 |

### Gradient Validation

Maximum gradient error vs finite differences: **4.2 × 10⁻¹⁰** (< 10⁻⁵ threshold)

Frontier and sweep plots saved to `results/exp4_chi_sweep.png` and `results/exp4_socp_frontier.png`.
