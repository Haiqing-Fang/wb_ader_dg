# Full-Order Face-Coupled Well-Balanced ADER-DG with Imaginary-Axis Stabilized Predictor Weights and Multi-Rate Local Time Stepping (`FC-WB-ADER-LTS`)

**Author:** Haiqing Fang  
**Affiliation:** Department of Earth and Space Sciences, Southern University of Science and Technology (SUSTech), Shenzhen 518055, China  
**ORCID:** [0009-0008-2800-3541](https://orcid.org/0009-0008-2800-3541)  
**Priority Release:** `v0.9-core-proof` (November 29, 2026)  
**Repository:** [https://github.com/Haiqing-Fang/wb_ader_dg](https://github.com/Haiqing-Fang/wb_ader_dg)

---

## Overview

High-order Arbitrary high-order DERivatives Discontinuous Galerkin (ADER-DG) solvers for frictional dynamic rupture with velocity-only **Well-Balanced (WB)** interior fluxes ($\alpha_v = 1, \alpha_\sigma = 0$, zero traction-jump dissipation) suffer from two fundamental time-integration obstructions:

1. **Element-local Cauchy–Kovalevskaya (CK) predictor instability and $O(\Delta t^2)$ equilibrium drift:** Omitting face coupling in $d^{(k)} = \mathcal{L}_{\mathrm{loc}}^k q^n$ destroys discrete static frictional equilibria with $[s_n(q_s)] \neq 0$ and produces unconditional linear Bloch instability at all Courant numbers.
2. **First-stage-only residual coupling (`lagged`) order collapse and coarse-LTS stiff damping blowup:** Replacing only $d^{(1)} = \mathcal{L}(q^n; D^n)$ collapses temporal convergence to **2nd order** ($O(\Delta t^2)$) and still leaves $\varepsilon = 0$ linearly unstable, forcing artificial global modal velocity damping whose dimensionless stiffness $\Gamma \Delta t_\ell = 2^\ell \Gamma \Delta t_0$ blows up on coarse clusters in multi-rate Local Time Stepping (LTS).

This repository introduces **`FC-WB-ADER-LTS` ($\varepsilon \equiv 0$)**—a **Full-Order Face-Coupled Well-Balanced ADER-DG** predictor-corrector formulation with **Multi-Rate Flux-Buffer Local Time Stepping** and **closed-form 1-extra-stage imaginary-axis stabilized predictor weights**—achieving simultaneously:

- **Exact machine-precision preservation ($\sim 10^{-16}$) of arbitrary discontinuous static frictional equilibria** across GTS and arbitrary $2^L$ multi-rate LTS clusters (**Theorem 1**),
- **Full $(N+1)$-th order space-time accuracy** ($O(\Delta t^4), O(\Delta t^5), O(\Delta t^6)$ for $N = 3, 4, 5$) in both GTS and multi-rate LTS (**Theorem 2(a)**), and
- **Strict linear spectral stability ($\max|\lambda| - 1 \le 2.22 \times 10^{-16}$) up to normal Courant numbers ($C \le 0.50$) with zero traction-jump dissipation ($\alpha_\sigma = 0$) and zero artificial volume damping ($\varepsilon \equiv 0$)** (**Theorem 2(b)**).

---

## Core Mathematical Results (`docs/THEORY_FC_WB_ADER_LTS.md`)

### 1. Full-Order Face-Coupled Predictor & Multi-Rate LTS Coupling (Theorem 1)
Starting from $(q^n, D^n)$ with zero artificial damping ($\varepsilon \equiv 0$):
$$
d^{(1)} = \mathcal{L}_{\mathrm{WB}}(q^n; D^n), \qquad
d^{(k)} = \mathcal{L}_{\mathrm{WB,lin}}(\chi_{\mathrm{slide}}^n)\, d^{(k-1)} \quad (k = 2, \dots, K_{\mathrm{pred}}),
$$
$$
\tilde{q}(\tau) = q^n + \sum_{k=1}^{K_{\mathrm{pred}}} c_k^{\mathrm{pred}}\, \tau^k\, d^{(k)}, \qquad \tau \in [0, \Delta t],
$$
where across coarse-to-fine LTS interfaces ($\ell, \ell+1$) at local substep offset $\tau_{\mathrm{sub}} = t_{\mathrm{start}} - t_{\mathrm{anchor}, c}$, finer clusters read exact coarse polynomial time derivatives:
$$
d_c^{[r]}(\tau_{\mathrm{sub}}) := \frac{d^r \tilde{q}_c}{d\tau^r}(\tau_{\mathrm{sub}}) = \sum_{m=r}^{K_{\mathrm{pred}}} c_m^{\mathrm{pred}}\frac{m!}{(m-r)!}\,\tau_{\mathrm{sub}}^{m-r}\, d_c^{(m)} \qquad (r = 0, \dots, K_{\mathrm{pred}} - 1),
$$
paired with conservative Gauss–Legendre flux buffers ($Q_t = N+1$). By induction across arbitrary $2^{L_{\max}}$ LTS clusters, any discrete equilibrium $(q_s, D_s)$ with $\mathcal{L}_{\mathrm{WB}}(q_s; D_s) = \mathbf{0}$ satisfies $d_\ell^{(k)} \equiv \mathbf{0}$ for all $\ell, k \ge 1$ and $(q^{n+1}, D^{n+1}) = (q_s, D_s)$ identically.

### 2. Imaginary-Axis $M \pmod 4$ Stability Dichotomy & Exact $\varepsilon = 0$ Stabilized Weights (Theorem 2)
Under WB fluxes ($\alpha_v = 1, \alpha_\sigma = 0, \varepsilon = 0$), undamped shear modes with $[v] = 0$ lie directly on the imaginary axis $z = iy$. Standard Taylor amplification polynomials $P_M^{\mathrm{Tay}}(z) = \sum_{m=0}^M z^m/m!$ obey an exact $M \pmod 4$ stability dichotomy:
- **$M \equiv 3, 0 \pmod 4$ (Orders 3 & 4, $N = 2, 3$):** $|P_3^{\mathrm{Tay}}(iy)|^2 = 1 - \frac{y^4}{12} + \dots \le 1$ and $|P_4^{\mathrm{Tay}}(iy)|^2 = 1 - \frac{y^6}{72} + \dots \le 1$ (stable).
- **$M \equiv 1, 2 \pmod 4$ (Orders 5 & 6, $N = 4, 5$):** $|P_5^{\mathrm{Tay}}(iy)|^2 = 1 + \frac{y^6}{360} + \dots > 1$ and $|P_6^{\mathrm{Tay}}(iy)|^2 = 1 + \frac{y^8}{2880} + \dots > 1$ (**unconditionally unstable on undamped shear modes**).

This theorem directly explains the empirical stability wall reported in open `SeisSol/SeisSol` Pull Request `#1530` (updated November 27, 2026), where dropping tangential traction damping (`'1 1 1 0'`) kept Orders 3–4 stable yet caused Orders 5–6 to blow up within 1–2 s on TPV5 LTS.

Adding **one stabilized predictor stage** ($K_{\mathrm{pred}} = N+1 \le 2Q_t - 1$) at $N = 4, 5$ preserves exact $(N+1)$-th order temporal accuracy while restoring strict $|P_M(iy)| \le 1$ at $\varepsilon \equiv 0$:

| Degree $N$ | Space-Time Order | $K_{\mathrm{pred}}$ | Exact Predictor Weights $c^{\mathrm{pred}} = (c_1, \dots, c_{K_{\mathrm{pred}}})$ | $Y_{\mathrm{im}}$ | $X_{\mathrm{re}}$ |
|---|---|---|---|---|---|
| **$N = 3$** | **4** | $3$ | $\left(1,\ \frac{1}{2},\ \frac{1}{6}\right)$ | $2.8284$ | $2.7852$ |
| **$N = 4$** | **5** | $5$ | $\left(1,\ \frac{1}{2},\ \frac{1}{6},\ \frac{1}{24},\ \mathbf{\frac{2}{125}}\right)$ | $1.3689$ | $2.8684$ |
| **$N = 5$** | **6 (SeisSol O6)** | $6$ | $\left(1,\ \frac{1}{2},\ \frac{1}{6},\ \frac{1}{24},\ \frac{1}{120},\ \mathbf{\frac{7}{4320}}\right)$ | $2.2785$ | $3.7502$ |

### 3. Compatible Nullspace Stress Initialization (Corollary 2.1) & SeisSol C++/GPU Hook Architecture
Initializing $\boldsymbol{\sigma}_h(0) = \mathcal{G}_h^{\mathrm{WB}}(\Pi_h u_0)$ eliminates $O(h^N)$ static-nullspace projection residuals on unstructured simplices and recovers full $(N+1)$-th order space-time wave convergence. Section 5 of [`docs/THEORY_FC_WB_ADER_LTS.md`](docs/THEORY_FC_WB_ADER_LTS.md) provides exact file/function hook specifications for `SeisSol-v1.1.3` (`generated_code/aderdg.py`, `Time.cpp`, `ElasticSetup.h`, and `TimeCluster.cpp`).

---

## Verified 2D Unstructured Multi-Rate LTS Benchmarks (`code/theory_2d/`)

All benchmarks below run on genuinely non-axis-aligned oblique unstructured triangular meshes and are archived in [`code/theory_2d/results/g2_convergence.json`](code/theory_2d/results/g2_convergence.json) and [`code/theory_2d/results/g3_spectra_and_p4b.json`](code/theory_2d/results/g3_spectra_and_p4b.json):

### Temporal & Multi-Rate LTS Convergence (`g2_convergence.json`, $C \in \{0.44, 0.22, 0.11, 0.055\}$, $\varepsilon = 0$)

| Mode & Degree | `FC-WB-ADER` ($\varepsilon = 0$) Orders | `wb + lagged` ($\varepsilon = 0$) Orders |
|---|---|---|
| **GTS $N=3$ (Order 4)** | **4.01, 4.01, 4.00** | 2.04, 2.01, 2.00 |
| **GTS $N=4$ (Order 5)** | **5.03, 5.01, 5.01** | 2.10, 2.01, 2.00 |
| **GTS $N=5$ (Order 6)** | **6.21, 6.07, 6.02** | 2.14, 2.02, 2.00 |
| **2:1 LTS $N=3$ (Order 4)** | **4.01, 4.01, 4.00** | 2.02, 2.00, 2.00 |
| **2:1 LTS $N=4$ (Order 5)** | **5.05, 5.02, 5.01** | 2.03, 2.00, 2.00 |
| **2:1 LTS $N=5$ (Order 6)** | **6.42, 6.14, 6.05** | 2.07, 2.01, 2.00 |

### Spectral Stability & 6-Level LTS (`1:2:4:8:16:32`) Stiff-Damping Comparison (`g3_spectra_and_p4b.json`)

| Test Case (Unstructured Triangles) | `wb + local_ck` | `wb + lagged` | `FC-WB-ADER-LTS` ($\varepsilon \equiv 0$) |
|---|---|---|---|
| **Bloch $\max\|\lambda\| - 1$, $N=3$ ($C=0.05..0.50$)** | `+1.85e-3` .. `+1.71e-1` (unstable) | `+2.15e-6` .. `+2.15e-2` (unstable) | **`2.22e-16`** (stable, defect `2.12e-16`) |
| **Bloch $\max\|\lambda\| - 1$, $N=4$ ($C=0.05..0.50$)** | unstable | unstable | **`2.22e-16`** (stable, defect `3.32e-16`) |
| **Bloch $\max\|\lambda\| - 1$, $N=5$ ($C=0.05..0.50$)** | `+3.54e-3` .. `+3.14e-1` (unstable) | `+7.26e-6` .. `+7.09e-2` (unstable) | **`2.22e-16`** (stable, defect `3.78e-16`) |
| **Full-Mesh 2:1 LTS Spectrum ($K=36$, $N=3, 5$, $C=0.45$)** | `+3.87e-2` / `+1.45e-1` (`C=0.35`) | 2nd-order only | **`2.66e-15` / `4.88e-15`** (defect $\le 1.87\times 10^{-15}$) |
| **6-Level `1:2:4:8:16:32` LTS Energy ($N=5, C=0.45$, 2048 steps, $E_0=1.0137$)** | blows up | `lagged+global_eps`: **`5.17e+46`** (blows up!) | **`0.5056` $\le E_0$** (monotonically stable) |

---

## Quick Reproduction

Requirements: Python 3.9+, `numpy`, `scipy`.

```bash
python3 code/theory_2d/self_test_dg_tri2d.py
python3 code/theory_2d/run_g2_convergence.py
python3 code/theory_2d/run_g3_spectra_and_p4b.py
```

---

## Release Roadmap

- **`v0.9-core-proof` (this release, 2026-11-29):** Complete mathematical proofs (`docs/THEORY_FC_WB_ADER_LTS.md`), exact $\varepsilon \equiv 0$ stabilized predictor weights ($c_5 = 2/125, c_6 = 7/4320$), production SeisSol C++/GPU hook specification, and verified 2D unstructured non-aligned triangular multi-rate LTS convergence & spectral benchmark suite (`code/theory_2d/`).
- **`v1.0-preprint` (upcoming release):** Full *Journal of Computational Physics*-format preprint manuscript (`manuscript/paper2_jcp/main.pdf`), 2D unstructured 1:2:4 LTS dynamic rupture benchmarks, and native FP64 CUDA C++ 3D unstructured tetrahedral + multi-rate LTS GPU engine (`wb_ader3d_gpu`).

---

## Licensing & Citation

- **Source Code (`code/`):** GNU General Public License v3.0 only (`GPL-3.0-only`), see [`LICENSE`](LICENSE).
- **Proofs, Documentation, and Manuscript (`docs/`, `manuscript/`):** Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International (`CC BY-NC-ND 4.0`), see [`LICENSE-MANUSCRIPT`](LICENSE-MANUSCRIPT).
- **Integrity Verification:** Cryptographic SHA-256 digests of all released files are recorded in [`SHA256SUMS.txt`](SHA256SUMS.txt).
- **How to Cite:** See [`CITATION.cff`](CITATION.cff) or use GitHub's *"Cite this repository"* button.
