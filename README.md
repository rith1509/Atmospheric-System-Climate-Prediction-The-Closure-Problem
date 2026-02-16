# Chaotic Climate Prediction via Stochastic Closure Modeling

> **Long-horizon climate emulation for Lorenz-96 macro variables using learned stochastic parameterization**

This repository documents my solution for the **Beginner's Hypothesis 2026** intra-college competition, achieving **4th place**. The challenge: generate 5,000 autoregressive climate steps that preserve correct long-term statistics despite chaotic dynamics that make trajectory prediction impossible.

---

## Table of Contents

- [Problem Overview](#problem-overview)
- [Key Results](#key-results)
- [Core Innovation](#core-innovation)
- [Final Solution](#final-solution)
- [Research Journey](#research-journey)
- [Repository Structure](#repository-structure)
- [Quick Start](#quick-start)
- [Key Learnings](#key-learnings)
- [Acknowledgments](#acknowledgments)

---

## Problem Overview

### The Challenge

Given only **macro-scale variables** from a Lorenz-96-inspired atmospheric system, generate realistic long-horizon climate predictions:

**Input:** 100-step history window  
**Task:** Generate next 5,000 steps autoregressively  
**Constraint:** Preserve attractor statistics (chaos prevents trajectory accuracy)

### Dataset

```
train_ensemble.npy    →  (4000, 1000, 11)  # 4000 trajectories, 1000 steps each, 11 variables
test_history.npy      →  (500, 100, 11)    # 500 initial conditions
```

### Evaluation Metric

```
Climate Score = 0.5 × Wasserstein Distance + 0.5 × PSD Error
                      (Distribution matching)   (Temporal spectrum)
```

**Lower is better.** The metric strongly penalizes:
- Variance collapse (overly smooth trajectories)
- Divergence (unphysical blow-up)
- White noise artifacts (flat power spectral density)

---

## Key Results

| Metric | Score | Rank |
|--------|-------|------|
| **Final Leaderboard** | **4 / 13** | Top 30% |
| Offline Climate Score | ~2.6 | Best classical baseline |
| Final GRU Score | Improved | Production submission |

### What Worked

- **Stochastic GRU** with learned mean + variance  
- **Gaussian NLL loss** instead of MSE  
- **Noise scheduling** for long-horizon stability  
- **Spectral smoothing** to match power spectral density  

### What Didn't Work

- Pure deterministic models → variance collapse  
- White noise injection → flat PSD spectrum  
- ESN residual models → numerical instability  

---

## Core Innovation

### The Closure Problem

This is fundamentally a **closure modeling** challenge:

> Hidden micro-scale forcing injects energy into observed macro variables.  
> Success requires learning both **deterministic drift** and **stochastic forcing**.

Most models fail by being:
- **Too deterministic** → collapse to mean dynamics
- **Too stochastic** → noisy garbage with wrong spectrum

### The Solution Philosophy

Model the system as:

```
x(t+1) = μ(x_t) + σ(x_t) · ε
         ↳ drift   ↳ state-dependent noise
```

This neural stochastic parameterization captures the missing physics without explicitly modeling micro-scales.

---

## Final Solution

### Architecture: Stochastic GRU Generator

```python
class StochasticGRU(nn.Module):
    def forward(self, x):
        hidden = self.gru(x)
        mu = self.mean_head(hidden)      # Deterministic drift
        log_sigma = self.var_head(hidden)  # Learned uncertainty
        return mu, torch.exp(log_sigma)
```

**Sampling:**
```python
x_next = mu + sigma * torch.randn_like(mu) * noise_schedule(t)
```

### Training Strategy

**Loss Function:** Gaussian Negative Log-Likelihood
```python
loss = 0.5 * ((x_true - mu) / sigma)**2 + torch.log(sigma)
```

**Why not MSE?**  
MSE encourages mean prediction and destroys attractor variance. NLL forces the model to learn uncertainty.

### Inference Pipeline

1. **Autoregressive Rollout** with stochastic sampling
2. **Noise Annealing** (`α = √(decay_factor)`) for late-horizon stability
3. **Two-Pass Savitzky-Golay Filtering** to stabilize PSD and reduce high-frequency artifacts

This combination achieved the best tradeoff between Wasserstein distance and temporal spectrum matching.

---

## Research Journey

Complete experimental timeline (chronological order):

### 1. Deterministic NGRC
**Method:** Next-Generation Reservoir Computing with polynomial expansion + delay embedding

**Result:** Numerically stable but too smooth  
**Score:** Variance collapse, PSD mismatch

---

### 2. NGRC + White Noise
**Method:** Inject Gaussian noise to prevent collapse

**Result:** Improved variance but wrong spectrum  
**Score:** Flat PSD (white noise signature)

---

### 3. Hyperparameter Discovery
**Method:** Systematic sweep of delay embedding parameters

**Key Finding:** `DELAY = 2` dramatically improved attractor coverage  
**Score:** ~3.3 (offline)

---

### 4. NGRC + AR(1) Colored Noise
**Method:** Temporally correlated forcing via autoregressive noise

```python
ε_t = ρ * ε_{t-1} + √(1-ρ²) * η_t
```

**Result:** Best classical baseline (`ρ ≈ 0.85`)  
**Score:** ~2.6 (offline)

---

### 5. ESN Residual Model
**Method:** Echo State Network for residual dynamics

**Result:** Unstable long rollout, difficult tuning  
**Score:** Numerical instability at 5000 steps

---

### 6. Heteroskedastic Neural Model
**Method:** Learn state-dependent variance σ(x)

**Result:** Physically meaningful, improved spatial statistics  
**Score:** Still lacks temporal correlation

---

### 7. Stochastic GRU + Spectral Stabilization (Final)
**Method:** GRU with learned mean/variance + noise scheduling + smoothing

**Result:** Best overall metric tradeoff  
**Score:** Final submission

---

## Repository Structure

```
.
├── README.md                                    # This file
│
├── spectral-kinetic-closure-model.ipynb         # Spectral/kinetic energy closure
├── best-ngrc-result.ipynb                       # Best NGRC + delay embedding
├── ngrcstochastic.ipynb                         # NGRC stochastic variants
│
├── stochastic-gru-spectral-smoothing.ipynb      # Main GRU experiments
├── stochastic-gru-spectral-smoothing (1).ipynb  # Tuning iterations
├── stochastic-gru-spectral-smoothing (2).ipynb  # Tuning iterations
│
├── bestgru.ipynb                                # Final GRU implementation
├── bestconfigisnoiseend.ipynb                   # Noise schedule experiments
├── bestconfig-stencil-loading.ipynb             # Stencil feature loading
├── bestconfig-stencil-loading 2.ipynb           # Stencil variants
│
└── bh2026esn-4ensemble (1).ipynb                # ESN ensemble experiments
```

---

## Quick Start

### Prerequisites

```bash
pip install numpy torch scipy tqdm scikit-learn
```

### Dataset Setup

This project was developed on Kaggle. Expected dataset paths:

```
/kaggle/input/bh-2026/
├── train_ensemble.npy
└── test_history.npy
```

### Running the Final Model

1. Open `bestgru.ipynb` or `stochastic-gru-spectral-smoothing.ipynb`
2. Ensure dataset paths point to your data location
3. Run all cells to:
   - Train the stochastic GRU model
   - Generate 5000-step climate predictions
   - Apply spectral smoothing
   - Create `submission.npy`

### Submission Format

```python
submission.shape = (500, 5100, 11)
# [:, 0:100]    = test_history (copied)
# [:, 100:5100] = generated predictions (scored)
```

---

## Key Learnings

### 1. Climate ≠ Weather Forecasting

The hardest part isn't drift prediction — it's **learning the correct stochastic forcing structure**.

### 2. Loss Function Matters

MSE optimizes for mean prediction and destroys variance. **Gaussian NLL** allows the model to learn uncertainty, which is critical for long-horizon climate statistics.

### 3. Spectral Fidelity is Critical

Chaotic rollouts develop high-frequency numerical artifacts. The PSD metric penalizes this heavily, making **spectral post-processing** essential.

### 4. GRU as Physics Proxy

GRU hidden states act like an implicit latent representation of unresolved physics, making them naturally suited for closure-like dynamics.

### 5. The Stability-Variance Tradeoff

```
Too deterministic → variance collapse
Too stochastic   → white noise PSD
Sweet spot       → learned state-dependent stochasticity
```

---

## Future Directions

If this project were extended, the most promising improvements would be:

1. **Longer training rollouts** (100–500 steps) to better capture long-term dependencies
2. **Explicit PSD loss** during training instead of post-hoc smoothing
3. **Learned colored noise processes** (Ornstein-Uhlenbeck, neural SDEs)
4. **Latent diffusion models** for more sophisticated stochastic generation
5. **Multi-scale modeling** to explicitly capture micro-macro interactions

---


## License

MIT License

---

<div align="center">

**[⬆ Back to Top](#chaotic-climate-prediction-via-stochastic-closure-modeling)**

Made with chaos theory | 2026

</div>
