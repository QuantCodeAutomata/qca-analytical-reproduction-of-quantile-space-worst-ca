# Analytical Reproduction of Quantile-Space and Distribution-Space Worst-Case Spectral Risk Models

Reproduces and validates the closed-form and semi-closed-form results for worst-case
spectral risk models under distributional ambiguity, covering both quantile-space and
distribution-space formulations, fixed-grid projection algorithms, and a Gaussian joint-KL
portfolio reduction.

## Repository Structure

```
.
├── data/                        # (empty — no market data required)
├── src/
│   ├── special_functions.py     # Truncated exponential/Gaussian integrals, dilogarithm
│   ├── quantile_models.py       # Exp 1: central-moment, Wasserstein+ES, MV+ES-band
│   ├── distribution_models.py   # Exp 2: partial-moment, geometric-moment, KL (exp & Gaussian)
│   ├── projection_algorithms.py # Exp 3: proximal augmented-Lagrangian, PAV, density projection
│   └── portfolio_reduction.py   # Exp 4: Gaussian KL chi coefficient, SOCP reformulation
├── exp/
│   ├── exp1_quantile_space.py
│   ├── exp2_distribution_space.py
│   ├── exp3_projection_algorithms.py
│   └── exp4_portfolio_reduction.py
├── tests/
│   ├── test_special_functions.py
│   ├── test_quantile_models.py
│   ├── test_distribution_models.py
│   ├── test_projection_algorithms.py
│   └── test_portfolio_reduction.py
├── results/
│   ├── RESULTS.md               # Summary of all experiment findings
│   ├── exp{1-4}_metrics.json    # Numerical outputs
│   └── fig_*.png                # Figures (analogues of paper Figures 1–4)
└── README.md
```

## Experiments

| # | Title | Key outputs |
|---|---|---|
| 1 | Quantile-space worst-case spectral risk | Central-moment, Wasserstein+ES, MV+ES-band models; Figures 1 & 2 |
| 2 | Distribution-space worst-case spectral risk | Geometric-moment, KL-exponential, KL-Gaussian models; Figures 3 & 4 |
| 3 | Fixed-grid projection algorithms | Table 2 reproduction; proximal AL convergence |
| 4 | Gaussian joint-KL portfolio SOCP | Universal χ(α, ε) coefficient; projection-identity validation |

## Quick Start

```bash
# Install dependencies
pip install numpy scipy matplotlib pandas cvxpy mpmath scikit-learn

# Run all experiments
python exp/exp1_quantile_space.py
python exp/exp2_distribution_space.py
python exp/exp3_projection_algorithms.py
python exp/exp4_portfolio_reduction.py

# Run test suite (129 tests)
pytest tests/ -v
```

## Key Results

### Exp 1 — Quantile Space
- Wasserstein+ES threshold **c† ≈ 4.008** (paper ≈ 4.010) ✓  
- MV+ES-band benchmark threshold **c̄ ≈ 22.118** (paper ≈ 22.1) ✓  
- CVXPY gaps < 10⁻³ for all models

### Exp 2 — Distribution Space
- KL-exponential: ξ₁* = 2.1885, ξ₂* = 1.3360, x_α* = 1.5808 (paper values reproduced exactly) ✓  
- KL-Gaussian: χ(0.95, 0.2) = 3.8471

### Exp 3 — Projection Algorithms
- Quantile risk value 0.57730528 vs paper 0.57730534 (gap 6 × 10⁻⁸) ✓  
- Density risk value 0.71870737 vs paper 0.71870715 (gap 2 × 10⁻⁷) ✓

### Exp 4 — Portfolio SOCP
- Projection-identity error: 0.0 (machine precision) for all 10 test portfolios ✓  
- Gradient error vs finite differences: 4.2 × 10⁻¹⁰ ✓  
- SOCP optimum gap: 2.2 × 10⁻¹⁶ ✓

## Dependencies

| Library | Purpose |
|---|---|
| numpy, scipy | Numerical computation, root-finding, quadrature |
| matplotlib | Figures |
| pandas | Tabular results |
| cvxpy | Convex-program benchmarks (Exp 3 & 4) |
| mpmath | Dilogarithm Li₂ (Exp 2) |
| scikit-learn | Isotonic regression (weighted PAV, Exp 3) |
| pytest | Test suite |
