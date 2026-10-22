# Project Knowledge – Spectral Risk Models

## Overview
Quantile-space and distribution-space worst-case spectral risk models. All
implementations are analytically derived; CVXPY is used only for cross-
validation.

## File Layout
```
src/
  special_functions.py    – shared math utilities (spectra, I0/I1/J0/J1, grid stats)
  quantile_models.py      – quantile-space models A/B/C + CVXPY validation
  distribution_models.py  – distribution-space models A(stub)/B/C/D
exp/
  exp1_quantile_space.py  – runs all three quantile-space models + validation
  exp2_distribution_space.py – runs all distribution-space models
results/                  – figures (PNG) and metrics (JSON) written here
```

## Running
```bash
cd /workspace/project
python3 exp/exp1_quantile_space.py   # ~30-60 s
python3 exp/exp2_distribution_space.py  # ~30-60 s
```

## Key Mathematical Notes

### special_functions.py
- `I0(xi, a, b)` = (exp(-xi*a)-exp(-xi*b))/xi; continuous at xi=0 → b-a
- `I1(xi, a, b)` = -(b/xi+1/xi²)exp(-xi*b)+(a/xi+1/xi²)exp(-xi*a); xi=0 → (b²-a²)/2
- `J0(lam,a,b)` = exp(lam²/2)*(Phi(b-lam)-Phi(a-lam))
- `J1(lam,a,b)` = phi_N(a)*exp(lam*a) - phi_N(b)*exp(lam*b) + lam*J0(lam,a,b)
- `sigma_phi` = sqrt(∫phi²du - 1)
- `A0_phi` = (1/(1-alpha))*∫_{u≥alpha}(phi-1)du

### quantile_models.py – CentralMomentModel
- gamma1* solves F(gamma1) = ∫|phi-gamma1|^{1/(κ-1)} sign(phi-gamma1) du = 0
- lambda1* = (1/κ)*(∫|phi-gamma1*|^{κ/(κ-1)} du / m_κ)^{(κ-1)/κ}
- Q*(u) = mu + (1/(κ*lambda1*))^{1/(κ-1)} * |phi-gamma1*|^{1/(κ-1)} * sign(phi-gamma1*)
- R* = mu + m_κ^{1/κ} * (∫|phi-gamma1*|^{κ/(κ-1)} du)^{(κ-1)/κ}
- Special case κ=2: Q*(u) = mu + sigma/sigma_phi*(phi(u)-1), R* = mu + sigma*sigma_phi

### quantile_models.py – WassersteinESModel (phi=3u², Q_G=-ln(1-u))
- c_G = ES of reference ≈ 3.3009; c_dagger ≈ 4.0078 (expected 4.010)
- Regime 1 (c ≤ c_dagger): lambda_c=0, lambda_w=sqrt(B)/(2*eps)
- Regime 2 (c_dagger < c < c_max): solve 1D root equation for lambda_c

### quantile_models.py – MeanVarianceESBandModel (phi=3u²)
- sigma_phi = sqrt(0.8) ≈ 0.8944; A0 ≈ 1.707; bar_c ≈ 22.118; M_alpha = 33.0
- Case 1 (c_l ≤ bar_c ≤ c_u): Q* = Q_diamond = mu + sigma/sigma_phi*(phi-1)
- Case 2 (floor active, bar_c < c_l): T(lambda_l) = c_l solved by brentq
- Case 3a (interior plateau): t1_min ≈ 0.792 (G(t1,1)=0); c_u_dagger ≈ 16.93
  - Valid for c_u ∈ (c_u_dagger, bar_c): t1 ∈ (0.792, 0.9)
  - gamma1 = int_0^t1 phi + (t2-t1)*phi(t1) + int_t2^1(phi - lam_u/(1-alpha))
  - N = variance numerator; lambda1 = sqrt(N)/(2*sigma)
- Case 3b (right-boundary plateau, c_u ≤ c_u_dagger): Q*=q_p on [t1,1]

### distribution_models.py – GeometricMomentModel
- Feasibility: c < ln(w0 * mu)  [critical: c=0 with w0=mu=1 is infeasible!]
- Experiment uses nu=2, mu=1, w0=2, c=0.3
- eta1* found by 1D root of eq(42) using brentq
- Uses mpmath.polylog(2, z) for Li2 dilogarithm

### distribution_models.py – ExponentialKLModel
- Verified params: theta=1, b=5, alpha=0.95, mu=0.5, eps=0.2
- xi1*=2.1885, xi2*=1.3360, x_alpha*=1.5808, eps_min=0.1932
- Solve 3-equation system (continuity, mean, KL) with fsolve
- KL formula: alpha*ln(C1/theta) + C1*(theta-xi1)*I1_1 + (1-alpha)*ln(C2/theta) + C2*(theta-xi2)*I1_2

### distribution_models.py – GaussianKLModel
- lambda1 < lambda2, lambda1 typically negative (for mu=m=0, eps=0.2, alpha=0.95)
- chi = lambda2 + phi_N(xa_bar-lambda2)/(1-Phi(xa_bar-lambda2))
- For standardized case (m=0,s=1,mu=0): chi = ES* (standardized ES coefficient)
- Overflow warnings from fsolve initial guesses are harmless

## CVXPY Notes
- Use `cp.sum(cp.multiply(w*phi, Q))` for objective (not `w@(phi*Q)`)
- Use `cp.sum(cp.multiply(w_above, Q))/(1-alpha)` for ES constraints
- Boolean masks: cast to float: `w * (u >= alpha).astype(float)`
- Solver: CLARABEL works for all three model types

## Dependencies
numpy 1.26.4, scipy 1.14.1, cvxpy 1.7.5, mpmath 1.3.0, matplotlib 3.11.1
