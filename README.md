# Full-Order Face-Coupled Well-Balanced ADER-DG with Imaginary-Axis Stabilized Predictor Weights and Multi-Rate Local Time Stepping (`FC-WB-ADER-LTS`)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24651989.svg)](https://doi.org/10.5281/zenodo.24651989)

**Author:** Haiqing Fang ([ORCID: 0009-0008-2800-3541](https://orcid.org/0009-0008-2800-3541))  
**Affiliation:** Department of Earth and Space Sciences, Southern University of Science and Technology (SUSTech), Shenzhen 518055, China  
**Version:** `v1.6.0-preprint` (November 30, 2026)  
**Zenodo CERN Archive DOI:** [10.5281/zenodo.24653350](https://doi.org/10.5281/zenodo.24653350) (Concept DOI, all versions: [10.5281/zenodo.24651989](https://doi.org/10.5281/zenodo.24651989))  
**Elsevier SSRN Preprint:** [SSRN Abstract ID: 7767378](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7767378)  
**Project Website:** [https://haiqing-fang.github.io/wb_ader_dg/](https://haiqing-fang.github.io/wb_ader_dg/)  
**Companion Domain-Hybrid Extension (`H-WB-ADER-LTS`):** [https://github.com/Haiqing-Fang/hybrid_wb_ader_dg](https://github.com/Haiqing-Fang/hybrid_wb_ader_dg) · [Project Page](https://haiqing-fang.github.io/hybrid_wb_ader_dg/)

![Graphical Abstract: FC-WB-ADER-LTS](figures/paper2_fc_wb_ader_lts/fig0_graphical_abstract_fc_wb_ader_lts.png)

---

## Preprints

| Manuscript | Authors | Format | PDF |
|---|---|---|---|
| **Full-Order Face-Coupled Well-Balanced ADER-DG with Imaginary-Axis Stabilized Predictor Weights and Multi-Rate Local Time Stepping for Frictional Dynamic Rupture** | Haiqing Fang (2026) | *J. Comput. Phys.* manuscript, 28 pp (15 figs) | [`Paper2_Fang_2026_FC_WB_ADER_LTS_Preprint.pdf`](papers/Paper2_Fang_2026_FC_WB_ADER_LTS_Preprint.pdf) · [SSRN 7767378](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7767378) |
| **Upwind-Type Dissipation of Stress Causes Spurious Slip on Frictional Faults in Dynamic Rupture Simulations** *(Companion Paper I)* | Haiqing Fang, Changjiang Fang, Wenqiang Zhang, Zijia Wang, Zhenguo Zhang (2026) | Companion manuscript (in preparation, v4) | [`Paper1_Fang_etal_2026_Upwind_Stress_Dissipation_Spurious_Slip.pdf`](papers/Paper1_Fang_etal_2026_Upwind_Stress_Dissipation_Spurious_Slip.pdf) |
| **Supporting Information for Companion Paper I** | Haiqing Fang et al. (2026) | Companion SI (in preparation, v4) | [`Paper1_Fang_etal_2026_Supporting_Information.pdf`](papers/Paper1_Fang_etal_2026_Supporting_Information.pdf) |
| **Domain-Hybrid Well-Balanced ADER-DG with Zero Far-Field Predictor Communication and Multi-Rate Local Time Stepping (`H-WB-ADER-LTS`)** *(Companion Paper III)* | Haiqing Fang (2026) | Companion *J. Comput. Phys.* manuscript (9 figs) | [GitHub: `Haiqing-Fang/hybrid_wb_ader_dg`](https://github.com/Haiqing-Fang/hybrid_wb_ader_dg) · [Web](https://haiqing-fang.github.io/hybrid_wb_ader_dg/) |

---

## Core Technical Breakthroughs

In dynamic earthquake rupture simulations, upwind numerical fluxes penalize both velocity jumps $[v]$ and normal traction jumps $[s_n]$. As demonstrated across CG-FDM, SBP-SAT, nodal DG, and modal ADER-DG in our companion study ([Paper I](papers/Paper1_Fang_etal_2026_Upwind_Stress_Dissipation_Spurious_Slip.pdf)), smoothing static traction discontinuities sustained by sub-threshold fault friction drives spurious post-arrest slip, grid-scale oscillations, and false barrier breakthroughs. Velocity-only well-balanced (WB) fluxes ($\alpha_v = 1, \alpha_\sigma = 0$) remove this spatial forcing at rest, yet transferring them into high-order one-step ADER-DG with multi-rate Local Time Stepping (LTS) encountered severe time-integration obstructions: element-local Cauchy–Kovalevskaya predictors induce $O(\Delta t^2)$ static drift and unconditional Bloch instability, first-stage-only lagged predictors collapse to second order and blow up under multi-rate LTS due to coarse-cluster damping stiffness ($\Gamma\Delta t_\ell = 2^\ell \Gamma\Delta t_0$), and standard Taylor predictors fail on pure-imaginary shear modes at Orders 5–6.

**`FC-WB-ADER-LTS` ($\varepsilon \equiv 0$)** resolves all five technical bottlenecks simultaneously:

1. **Exact Equilibrium Preservation under Arbitrary $2^L$ Multi-Rate LTS and Bimaterial Interfaces (Theorem 1):** Recursive full-operator face-coupled prediction ($d^{(1)} = \mathcal{L}_{\mathrm{WB}}(q^n; D^n)$, $d^{(k)} = \mathcal{L}_{\mathrm{WB,lin}}(\chi_{\mathrm{slide}}^n) d^{(k-1)}$), coarse-to-fine Taylor time-derivative coupling $d_c^{[r]}(\tau_{\mathrm{sub}}) = \frac{d^r \tilde{q}_c}{d\tau^r}(\tau_{\mathrm{sub}})$, conservative $Q_t = N+1$ Gauss–Legendre flux buffers, and the dual heterogeneous/bimaterial ($Z^- \neq Z^+$) WB flux preserve arbitrary discontinuous static frictional equilibria to IEEE FP64 machine precision ($\sim 10^{-16}\text{--}10^{-14}$) across GTS and arbitrary $2^L$ LTS clusters with exact semi-discrete energy dissipation ($\dot{E}_{\mathrm{face}} = -\frac{Z^- Z^+}{Z^- + Z^+}[v]^2 \le 0$, verified to `rel_err = 0.00e+00`).
2. **Imaginary-Axis Stability of the Full-Operator Predictor & Closed-Form $\varepsilon \equiv 0$ Stabilized Weights (Theorem 2):** Applies the classical imaginary-axis property of truncated Taylor polynomials (the stability polynomials of explicit Runge–Kutta methods of order $p = s \le 4$ and of Taylor-series methods; Hairer & Wanner; Kinnmark & Gray) to the undamped pure-imaginary shear modes of the WB predictor: standard Taylor weights are stable there at Orders 3–4 ($M \equiv 3, 0 \pmod 4$) but not at Orders 5–6 ($M \equiv 1, 2 \pmod 4$, with $|P_6^{\mathrm{Tay}}(iy)|^2 > 1$ for all $y \neq 0$). We derive one-extra-stage stabilized weights **$c_5 = 2/125$ ($N=4$, Order 5)** and **$c_6 = 7/4320$ ($N=5$, Order 6)** restoring exact $(N+1)$-th order temporal accuracy and $\max|\lambda|-1 = 2.22\times 10^{-16}$ up to $\mathrm{CFL} = 0.50$ with **zero traction damping ($\alpha_\sigma = 0$) and zero volume damping ($\varepsilon \equiv 0$)**.
3. **Friction-Law-Universal $(N+1)$-th Order Active Nonlinear Accuracy (Theorem 3):** Pairs node-local implicit-function Cauchy-product Taylor-jet fault prediction with the exact $Q_t = N+1$ Gauss–Legendre spectral integration matrix ($A^{\mathrm{GL}}$) Picard collocation corrector (`coupled_gl`), overcoming the 1st- and 2nd-order active-sliding collapse of `frozen_fwd` and `frozen_gl` for **any smooth constitutive DAE** ($\tau_{\mathrm{lock}} - \eta_{\mathrm{rad}} V = \mathcal{T}(V, \bm{\theta}, \sigma_n)$, $\dot{\bm{\theta}} = \bm{\mathcal{G}}$ with $\eta_{\mathrm{rad}} + \partial_V \mathcal{T} > 0$). Achieves **Orders `4.03–4.08` ($N=3$), `5.05–5.14` ($N=4$), and `6.11–6.24` ($N=5$)** across linear/exponential slip-weakening AND regularized Dieterich–Ruina rate-and-state Aging and Slip laws (including 3D variable normal stress $\sigma_n(t)$ and rotating 3D rake $\bm{e}(t)$ in GTS and 2:1 LTS, reducing 3D error down to **`5.02e-14` for LSW (`2.09e9×` gain)** and **`4.69e-14` for RSF-Aging (`3.65e8×` gain)**, plus **`1.4e11×–1.5e11×` lower quasi-static RSF slip error** and **`9.6e10×–4.1e12×` lower stress error** vs. `upwind`) while leaving Theorems 1–2 identically invariant.
4. **Full 30 s 3D SCEC TPV5 Dynamic Rupture under 5-Cluster Tetrahedral LTS (`116,142` Tets, `20.9M` FP64 DOFs, Exact Zero Post-Arrest Creep & `7.01×` Reference Validation):** On a graded 3D unstructured tetrahedral TPV5 mesh (`1:2:4:8:16` LTS, `CFL = 0.38`), `wb + lagged + global_eps` blows up at $t = 0.305\,\mathrm{s}$, `wb + local_ck` blows up at $t = 2.541\,\mathrm{s}$, and `upwind + local_ck` produces localized stress-jump spikes (`14.11 m`), differs from the WB reference by `0.655 m` RMS slip (`+4.20%` seismic moment; this is mainly the effect of the face flux, see Paper I, not a time-integration error), and shows `0.811 m` (`9.31e4 m³` potency) of post-arrest creep (`20–30 s`) across `1,795` fault nodes. **`FC-WB-ADER-LTS` ($\varepsilon \equiv 0$)** completes all `30.0 s` in **`429.4 s` (`7.16 min`, `1.07 GiB` VRAM on 1 NVIDIA A100)** — **`7.01×` faster** than the full 30 s `3,010.9 s` (`50.18 min`) `GTS CFL = 0.10` reference computed with the same WB flux (element-local CK predictor) — matching all `41,837` active fault nodes to **`8.16e-5 m` RMS (`0.0022%` rel. $L^2$)** and **`0.0016%` seismic moment ($M_0 = 4.9211\times 10^{19}$ vs. $4.9212\times 10^{19}\,\mathrm{N\cdot m}$)** with **exact `0.000000e+00 m` (`0.0 m³`) post-arrest creep over `20–30 s`** (the WB reference shows the same zero; the gain of the full-operator predictor in this benchmark is that it makes 5-cluster LTS at `CFL = 0.38` possible, where `wb + local_ck` diverges at `2.54 s`).
5. **Three-Tier Multi-Rate LTS, Normal-CFL, and Native FP64 A100 GPU Speedup (`41.1×–44.5×` Combined Acceleration):** By simultaneously unlocking 5-cluster multi-rate LTS (`1.62×–2.60×` over GTS at identical CFL), normal Courant numbers (`4.98×–7.17×` end-to-end speedup over the small-CFL GTS fallback `CFL = 0.08–0.10`), and native FP64 CUDA execution (`7.45×–8.77×` over a dual-socket 48-core AMD EPYC 7F72 server, `218×–249×` over 1 core, verified to $\le 2.79\times 10^{-13}$ residual agreement), `FC-WB-ADER-LTS` reduces the `30 s` 3D TPV5 Order 4 simulation from **`5.05 hours`** (48-core CPU `CFL = 0.10` GTS) to **`7.16 minutes`** on a single A100 GPU.

---

## Two Orthogonal Time-Integration Design Axes (`Axis A` vs. `Axis B`)

`FC-WB-ADER-LTS` is not an incremental patch to element-local Cauchy–Kovalevskaya (CK) ADER-DG; the two schemes occupy **orthogonal design axes** tailored to distinct physical objectives (Section 4.3, Table 1, and Figure 13 of the preprint):

| Design Dimension | **Axis A: Element-Local CK ADER-DG-LTS** *(Classical Wave-Propagation Paradigm)* | **Axis B: `FC-WB-ADER-LTS` (This Work)** *(Exact Equilibrium-Preserving Full-Operator Paradigm)* |
|---|---|---|
| **Primary Design Goal** | Maximize wave-solver throughput with **zero predictor communication** (purely element-local CK tensor contractions) | Guarantee **exact discontinuous static equilibrium** ($\alpha_\sigma = 0, \varepsilon \equiv 0$) and **O4–O6 nonlinear LSW/RSF accuracy** under $2^L$ LTS |
| **Interior Face Flux** | Upwind Godunov ($\alpha_v = 1, \alpha_\sigma = 1$) or small residual $\alpha_\sigma > 0$ damping | Strictly velocity-only Well-Balanced ($\alpha_v = 1, \alpha_\sigma = 0$) + dual bimaterial ($Z^- \neq Z^+$) WB flux |
| **Predictor & LTS Interface** | Purely local CK ($d^{(k)} = \mathcal{L}_{\mathrm{loc}}^k q^n$); no face communication during prediction | Stage-synchronous full-operator WB prediction ($d^{(k)} = \mathcal{L}_{\mathrm{WB,lin}} d^{(k-1)}$) with coarse-to-fine derivatives $d_c^{[r]}(\tau_{\mathrm{sub}})$ & paired GL flux buffers |
| **High-Order Stability ($N=4,5$)** | Relies on upwind / $\alpha_\sigma > 0$ face damping or explicit interior damping | Exact $M \bmod 4$ imaginary-axis stabilized weights ($c_5 = 2/125,\ c_6 = 7/4320$) with $\varepsilon \equiv 0$ ($\max|\lambda|-1 = 2.22\times 10^{-16}$) |
| **Active Nonlinear Friction** | Frozen-traction or substepped local predictor | Implicit-function Cauchy-product Taylor-jet + $A^{\mathrm{GL}}$ Picard collocation (`coupled_gl`, friction-law-universal O4–O6 across LSW & RSF) |
| **Natural Trade-Off** | Zero predictor halo exchanges; accepts finite $\alpha_\sigma > 0$ static traction dissipation | Trades $K_{\mathrm{pred}}$ face halo exchanges per step for exact $O(10^{-16})$ static equilibria, `0.0 m` post-arrest creep, and `41–45×` GPU+LTS acceleration |

### Relation to Runge–Kutta DG

For a linear autonomous operator (linear elasticity with locked faults), one `FC-WB-ADER` step is $q^{n+1} = P_M(\Delta t\,L)\,q^n$; with Taylor weights this is the stability polynomial of an explicit Runge–Kutta method of order $M$ (for $N = 3$ it coincides with classical RK4 to $2.22\times 10^{-16}$ in independent 1D modal DG checks). Explicit Runge–Kutta DG (Cockburn & Shu, 2001) with the WB flux therefore also preserves discrete equilibria exactly. In total bulk cost, `FC-WB-ADER` evaluates $K_{\mathrm{pred}}$ predictor stages plus one linear time-integrated bulk corrector ($M = K_{\mathrm{pred}} + 1 = 4, 6, 7$ bulk evaluations at Orders $4, 5, 6$), matching the classical Butcher nonlinear stage lower bounds $s_{\min}(4)=4, s_{\min}(5)=6, s_{\min}(6)=7$ while guaranteeing $\varepsilon \equiv 0$ imaginary-axis stability and confining all nonlinear friction collocation strictly to codimension-1 fault nodes (Theorem 3). In [`verify_theorems_1d_and_mr_rk.py`](code/theory_2d/verify_theorems_1d_and_mr_rk.py) (`independent_1d_and_mrrk_check.json`), we compare `FC-WB-ADER-LTS` directly against both naive linear-interpolated $2{:}1$ multirate RK4 (`2.00` order, `8.30e-7`) and a **genuine 4th-order conservative dense-output multirate WB Runge–Kutta DG scheme (`MR-WB-RK4-LTS`**; cf. Constantinescu & Sandu, 2007): while `MR-WB-RK4-LTS` also preserves $1{:}2{:}4$ bimaterial equilibria (`8.15e-16` 1-step / `8.33e-15` 50-step) and achieves 4th-order $2{:}1$ LTS accuracy on waves (`3.99`) and active RSF-Aging (`4.02`), `FC-WB-ADER-LTS` (i) requires only `1` bulk-coupled `arcsinh` Newton solve per fine substep (`0` higher-stage Newton solves via closed-form 1-division Taylor jets) vs. `4` (`6, 7` at O5–O6) in `MR-WB-RKDG`, (ii) extends seamlessly to Orders 5–6 (`3.99, 4.96, 5.99`) without multi-stage telescoping buffer trees (`134` vs. `160` stage halo reads/macro already at O4), and (iii) uniquely admits zero-communication far-field CK hybridization in [`H-WB-ADER-LTS`](https://github.com/Haiqing-Fang/hybrid_wb_ader_dg) (`1` vs. `4, 6, 7` stage halo exchanges per far-field step).

### Relation to SeisSol PR #1530

[SeisSol PR #1530](https://github.com/SeisSol/SeisSol/pull/1530) (D. Schneller, open) makes the damping shares of the Godunov flux configurable inside SeisSol's element-local CK ADER-DG; it changes the face flux only, not the predictor, and restores high-order LTS stability by retaining a fraction of Rusanov damping, which still dissipates traction jumps. `FC-WB-ADER-LTS` instead keeps the strictly velocity-only flux and changes the time predictor. The order-dependent stability pattern reported in the PR resembles the classical Taylor-polynomial property above, but the element-local CK amplification operator is not a polynomial in $\Delta t\,L$, so we do not claim to explain those experiments.

---

## Hardware-Measured Three-Tier Speedup Ratios (`code/cuda3d/results/test4_speedup_bench_3d.json`)

Measured in native IEEE FP64 precision on **1× NVIDIA A100-SXM4-80GB GPU** vs. **Dual-Socket 48-Core AMD EPYC 7F72 OpenMP CPU** (exact CPU/GPU operator residual relative $L^\infty$ agreement: `8.90e-14` at O4, `1.50e-13` at O5, `2.79e-13` at O6):

| 3D Tetrahedral Mesh & Order (5-Cluster LTS) | FP64 DOFs | GPU VRAM | Eff. A100 Throughput | **LTS vs. GTS** (same CFL) | **vs. `ck`-GTS** (`C=0.10`) | **vs. `ck`-GTS** (`C=0.08`) | **A100 vs. 48c EPYC** | **A100 vs. 1c EPYC** | **Combined Speedup** (vs. 48c `C=0.10`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`h500` Order 4** ($N=3$, `116,142` tets, $R_{\mathrm{th}}=3.02\times$) | `20.9M` | `1.07 GiB` | `3.48 GDOF/s` | **`2.18×`** | **`5.74×`** | **`7.17×`** | **`7.45×`** | `249×` | **`42.7×`** (`5.05 hr` $\to$ `7.16 min`) |
| **`h500` Order 5** ($N=4$, `116,142` tets, $R_{\mathrm{th}}=3.02\times$) | `36.6M` | `2.36 GiB` | `1.91 GDOF/s` | **`2.23×`** | **`4.98×`** | **`6.22×`** | **`8.25×`** | `230×` | **`41.1×`** |
| **`h500` Order 6** ($N=5$, `116,142` tets, $R_{\mathrm{th}}=3.02\times$) | `58.5M` | `4.17 GiB` | `1.34 GDOF/s` | **`2.60×`** | **`5.07×`** | **`6.34×`** | **`8.77×`** | `218×` | **`44.5×`** |
| **`h300` Order 4** ($N=3$, `300,209` tets, $R_{\mathrm{th}}=2.32\times$) | `54.0M` | `2.74 GiB` | `2.74 GDOF/s` | **`1.62×`** | **`4.56×`** | **`5.69×`** | — | — | — |
| **`h300` Order 5** ($N=4$, `300,209` tets, $R_{\mathrm{th}}=2.32\times$) | `94.6M` | `6.08 GiB` | `1.51 GDOF/s` | **`1.74×`** | **`4.12×`** | **`5.15×`** | — | — | — |
| **`h300` Order 6** ($N=5$, `300,209` tets, $R_{\mathrm{th}}=2.32\times$) | `151.3M` | `10.78 GiB` | `1.59 GDOF/s` | **`2.14×`** | **`4.44×`** | **`5.55×`** | — | — | — |

---

## Closed-Form $\varepsilon \equiv 0$ Predictor Weights (Theorem 2)

Complete proofs are provided in [`docs/THEORY_FC_WB_ADER_LTS.md`](docs/THEORY_FC_WB_ADER_LTS.md) and [`Paper2_Fang_2026_FC_WB_ADER_LTS_Preprint.pdf`](papers/Paper2_Fang_2026_FC_WB_ADER_LTS_Preprint.pdf).

| Degree $N$ | Order | $K_{\mathrm{pred}}$ | Exact Predictor Weights $c^{\mathrm{pred}} = (c_1, \dots, c_{K_{\mathrm{pred}}})$ | $Y_{\mathrm{im}}$ | $X_{\mathrm{re}}$ | Bloch $\max|\lambda|-1$ ($C=0.05..0.50$) |
|---|---|---|---|---|---|---|
| **$N = 3$** | **4** | $3$ | $\left(1,\ \frac{1}{2},\ \frac{1}{6}\right)$ | $2.8284$ | $2.7853$ | `2.22e-16` |
| **$N = 4$** | **5** | $5$ | $\left(1,\ \frac{1}{2},\ \frac{1}{6},\ \frac{1}{24},\ \frac{2}{125}\right)$ | $1.3690$ | $2.8685$ | `2.22e-16` |
| **$N = 5$** | **6** | $6$ | $\left(1,\ \frac{1}{2},\ \frac{1}{6},\ \frac{1}{24},\ \frac{1}{120},\ \frac{7}{4320}\right)$ | $2.2785$ | $3.7503$ | `2.22e-16` |

---

## Verification Results & Figures (`FC-WB-ADER-LTS`)

All 15 multi-panel figures (`.png` and `.pdf` in [`figures/paper2_fc_wb_ader_lts/`](figures/paper2_fc_wb_ader_lts/)) are generated directly from the archived 2D and 3D GPU benchmark outputs via [`code/plot_paper2_figures.py`](code/plot_paper2_figures.py) (Figures 1–13 & 15) and [`code/theory_2d/run_complete_rsf_demo.py`](code/theory_2d/run_complete_rsf_demo.py) (Figure 14).

### Figure 1: Complex Stability Regions and Taylor Imaginary-Axis Stability ($M \bmod 4$)
![Figure 1: Imaginary-axis stability regions and amplification excess](figures/paper2_fc_wb_ader_lts/fig1_imaginary_axis_stability.png)

### Figure 2: 2D Unstructured Triangular and 3D CUDA Tetrahedral GTS / Multi-Rate LTS Convergence
![Figure 2: 2D and 3D GPU high-order convergence](figures/paper2_fc_wb_ader_lts/fig2_convergence_2d_3d.png)

### Figure 3: Unstructured Oblique-Triangle Bloch Scan and Full-Mesh 2:1 LTS Matrix Spectrum
![Figure 3: Bloch stability scan and full 2:1 LTS spectrum](figures/paper2_fc_wb_ader_lts/fig3_bloch_and_lts_spectra.png)

### Figure 4: 2D 6-Level LTS and 3D NVIDIA A100 5-Cluster TPV5 Tetrahedral LTS Stability (O4 & O6)
![Figure 4: 2D 6-level LTS and 3D 5-cluster TPV5 tetrahedral LTS stability](figures/paper2_fc_wb_ader_lts/fig4_multirate_lts_stability_2d_3d.png)

### Figure 5: Discontinuous Static Equilibrium Drift and Near-Critical Fault Barrier ($\delta = 10^{-4}$) in 2D & 3D
![Figure 5: Equilibrium fixed-point drift and 2D/3D near-critical barrier spurious slip](figures/paper2_fc_wb_ader_lts/fig5_equilibrium_and_3d_barrier.png)

### Figure 6: 2D 80 s Dynamic Rupture under 1:2:4 Graded Unstructured LTS ($K = 2208$, Zero Sponge)
![Figure 6: 80-second dynamic rupture under 1:2:4 LTS](figures/paper2_fc_wb_ader_lts/fig6_dynamic_rupture_80s_lts.png)

### Figure 7: Full 30 s 3D SCEC TPV5 Dynamic Rupture under 5-Cluster Tetrahedral LTS (`116,142` Tets, NVIDIA A100)
![Figure 7: Full 30-second 3D SCEC TPV5 dynamic rupture and exact zero post-arrest creep](figures/paper2_fc_wb_ader_lts/fig7_3d_tpv5_rupture_lts.png)

### Figure 8: Three-Tier Multi-Rate LTS, Normal-CFL, and 1× A100 vs. 48-Core EPYC Speedup Analysis
![Figure 8: Three-tier LTS, CFL, and A100 GPU vs 48-core EPYC CPU speedup ratios](figures/paper2_fc_wb_ader_lts/fig8_multirate_lts_gpu_speedup.png)

### Figure 9: Friction-Law-Universal Orders 4–6 (Theorem 3: LSW & Rate-and-State), Bimaterial WB ($Z^+/Z^- = 2.5$), and 30 s 3D TPV5 Accuracy vs. GTS Reference
![Figure 9: Theorem 3 friction-law-universal convergence, bimaterial WB equilibria, and 30 s 3D TPV5 pointwise slip accuracy](figures/paper2_fc_wb_ader_lts/fig9_coupled_gl_weakening_and_bimaterial.png)

### Figure 10: Rate-and-State Friction (Aging & Slip Laws) Work–Precision & Quasi-Static Post-Arrest Creep Suppression
![Figure 10: Rate-and-state friction Aging and Slip law convergence, 3D A100 work-precision Pareto curve, and 1:2:4 LTS quasi-static creep suppression](figures/paper2_fc_wb_ader_lts/fig10_rsf_universality_and_quasistatic_afterslip.png)

### Figure 11: 3D SCEC TPV5 Full-Fault Spatial Anatomy, Pointwise Error Map, and Along-Strike / Down-Dip Transects
![Figure 11: 3D SCEC TPV5 upwind edge spikes, pointwise difference map vs GTS reference, and along-strike/down-dip transects](figures/paper2_fc_wb_ader_lts/fig11_3d_tpv5_spatial_fault_and_transects.png)

### Figure 12: 5-Cluster (1:2:4:8:16) LTS Workload Distribution, 30 s Wavefield Energy Evolution, and Peak Slip Lock-In
![Figure 12: 5-cluster LTS workload distribution, 30 s elastic energy history, and peak slip lock-in with A100 scaling](figures/paper2_fc_wb_ader_lts/fig12_3d_tpv5_energetics_and_clusters.png)

### Figure 13: Two Orthogonal Time-Integration Design Axes — Axis A (Element-Local CK ADER-DG-LTS) vs. Axis B (`FC-WB-ADER-LTS`)
![Figure 13: Orthogonal time-integration design axes comparing Axis A element-local CK ADER-DG-LTS and Axis B FC-WB-ADER-LTS](figures/paper2_fc_wb_ader_lts/fig13_architectural_paradigm_comparison.png)

### Figure 14: End-to-End 24 s Rate-and-State Friction (RSF Aging) Bilateral Rupture, Barrier Arrest, and Post-Seismic Afterslip (`1:2:4` LTS)
![Figure 14: Complete 24 s RSF Aging bilateral dynamic rupture to barrier arrest and post-seismic afterslip under 1:2:4 LTS](figures/paper2_fc_wb_ader_lts/fig14_complete_rsf_rupture_demo.png)

#### Live Animation: 24 s RSF Rupture Propagation Across `1:2:4` Multi-Rate LTS Mesh
![Animated 24 s RSF bilateral dynamic rupture propagation across 1:2:4 LTS clusters](figures/paper2_fc_wb_ader_lts/fig14_rsf_rupture_propagation.gif)

### Figure 15: 3D NVIDIA A100 Curved-Fault Rate-and-State Friction (RSF Aging) Spontaneous Rupture, Free-Surface Breakout, Barrier Arrest, and Post-Seismic Afterslip (`1:2:4` LTS)
![Figure 15: 3D NVIDIA A100 curved-fault RSF Aging spontaneous rupture to barrier arrest and post-seismic afterslip under 1:2:4 tetrahedral LTS](figures/paper2_fc_wb_ader_lts/fig15_3d_rsf_rupture_to_afterslip.png)

#### Live Animation: 3D A100 Curved-Fault RSF Rupture, Free-Surface Breakout, and Barrier Afterslip (`1:2:4` LTS)
![Animated 3D curved-fault RSF dynamic rupture-to-afterslip propagation on NVIDIA A100](figures/paper2_fc_wb_ader_lts/fig15_3d_rsf_rupture_propagation.gif)

---

## Selected Figures from Companion Paper I (Fang et al., 2026)

All 18 revised figures from [`Paper1_Fang_etal_2026_Upwind_Stress_Dissipation_Spurious_Slip.pdf`](papers/Paper1_Fang_etal_2026_Upwind_Stress_Dissipation_Spurious_Slip.pdf) are archived in [`figures/paper1_spurious_slip/`](figures/paper1_spurious_slip/).

| Arrested-Front Spurious Slip Across Four Methods | DG Face-Flux Mechanism |
|---|---|
| ![Paper I Arrest Maps](figures/paper1_spurious_slip/FIG_J_arrest_maps.png) | ![Paper I DG Face Mechanism](figures/paper1_spurious_slip/FIG_J_dgfaces_v5.png) |
| **Causal On/Off Switch Experiment** | **Cross-Code Well-Balanced Verification** |
| ![Paper I Switch Experiment](figures/paper1_spurious_slip/FIG_J_switch_main.png) | ![Paper I Cross-Code Fix](figures/paper1_spurious_slip/FIG_J_v5_codes_fix.png) |
| **Restraining Double-Bend Breakthrough** | **Rate-and-State Friction Afterslip** |
| ![Paper I Double Bend](figures/paper1_spurious_slip/FIG_J_dbend_v7.png) | ![Paper I Rate-and-State](figures/paper1_spurious_slip/FIG_rs_afterslip_en.png) |
| **2004 Parkfield Benchmark (TPV35)** | **Multi-Method Propagation Comparison** |
| ![Paper I Parkfield TPV35](figures/paper1_spurious_slip/FIG_J_tpv35.png) | ![Paper I Propagation](figures/paper1_spurious_slip/FIG_J_v5_propagation.png) |

---

## Summary of Quantitative Verification Benchmarks

| Benchmark | Baseline (`wb + local_ck` / `upwind` / `lagged + eps`) | `FC-WB-ADER-LTS` ($\varepsilon \equiv 0$) | Data |
|---|---|---|---|
| **2D GTS & 2:1 LTS Temporal Order ($N=3, 4, 5$)** | `wb + lagged`: `2.00` across all $N$ | GTS `4.00, 5.01, 6.02`; 2:1 LTS `4.00, 5.01, 6.05` | [`g2_convergence.json`](code/theory_2d/results/g2_convergence.json) |
| **3D CUDA A100 GTS / 2:1 / 4:1 LTS Order ($N=3, 4, 5$)** | `wb + lagged`: `2.00` across all $N$ | GTS `4.01, 5.01, 6.02`; 2:1 LTS `4.01, 4.99, 6.01`; 4:1 LTS `4.00` | [`test1_wave_conv_3d.json`](code/cuda3d/results/test1_wave_conv_3d.json) |
| **2D Bloch & Full 2:1 LTS Spectrum ($C = 0.05..0.50$)** | `local_ck`, `lagged`, unstab. $M=5,6$: unstable | Bloch `2.22e-16`; 2:1 LTS $\le$ `5.11e-15` (defect $\le$ `1.87e-15`) | [`g3_spectra_and_p4b.json`](code/theory_2d/results/g3_spectra_and_p4b.json) |
| **2D 6-Level `1:2:4:8:16:32` LTS ($N=5$, 2048 steps)** | `lagged + global_eps`: blows up (`5.17e+46`) | Stable (`0.506 E_0`) | [`g3_spectra_and_p4b.json`](code/theory_2d/results/g3_spectra_and_p4b.json) |
| **3D A100 5-Cluster TPV5 Tet LTS (`h500`, O4 & O6)** | `wb+local_ck` (`5.3e10x`) & `lagged+eps` (`7.5e13x`): blow up | Stable (`0.405 E_0` at O4, `0.503 E_0` at O6) | [`test_g3_p4b_lts_3d.json`](code/cuda3d/results/test_g3_p4b_lts_3d.json) |
| **2D Discontinuous Eq. & 80 s Rupture + Barrier** | `wb+local_ck` blows up ($t=6.32$ s); `upwind` slips `2.89e-2` | 1-step drift `5.4e-16`–`1.7e-15`; barrier slip `0.000000e+00` | [`g1_g4_fault_rupture_lts.json`](code/theory_2d/results/g1_g4_fault_rupture_lts.json) |
| **3D A100 Static Eq. & 40-Node Barrier ($\delta=10^{-4}$ MPa)** | `upwind` LTS4 slips `7.19e-2 m` (40/40 nodes); `wb+local_ck` `2.85e-4 m` | 1-step drift `2.89e-15`–`1.32e-13`; barrier slip `0.000000e+00 m` (0/40) | [`test2_eq_fixed_point_3d.json`](code/cuda3d/results/test2_eq_fixed_point_3d.json) |
| **3D A100 Full 30 s SCEC TPV5 Rupture (`116,142` Tets)** | `lagged` blows up (`0.305 s`); `wb+local_ck` (`2.54 s`); `upwind` differs `0.655 m` RMS (`+4.20%` $M_0$, creeps `0.811 m`) | `429.4 s` (`7.01×` faster than `3,010.9 s` WB GTS `C=0.10`), `8.16e-5 m` RMS, `0.0016%` $M_0$, exact `0.0 m` creep | [`tpv5_3d_gts010_comparison_summary.json`](code/cuda3d/results/tpv5_3d_gts010_comparison_summary.json) |
| **Theorem 3 Universal Active Friction (LSW + RSF Aging/Slip, 2D & 3D CUDA)** | `frozen_fwd`: `0.95–1.36`; `frozen_gl`: `2.00–2.02` | `coupled_gl`: `4.03–4.08` ($N=3$), `5.05–5.14` ($N=4$), `6.11–6.24` ($N=5$; 3D LSW `5.02e-14`, 3D RSF-Aging `4.69e-14`) | [`test5_coupled_gl_3d.json`](code/cuda3d/results/test5_coupled_gl_3d.json) |
| **2D Quasi-Static RSF Afterslip & Bimaterial WB ($Z^+/Z^- = 2.5$, 1:2:4 LTS)** | `upwind` inflates RSF creep `+30.0–48.5%` (`5.33–5.48e-9` err on $\Delta D_{\mathrm{ref}} = 1.13\text{--}1.78\times 10^{-8}`) & bimat slip `1.17e-3` | Exact energy identity `0.00e+00`; bimat barrier slip `0.0`; RSF creep rel. err `1.98–3.55e-12` (`3.52–4.01e-20` abs., `1.5e11×` better) | [`g5_coupled_gl_and_bimaterial.json`](code/theory_2d/results/g5_coupled_gl_and_bimaterial.json) |
| **3D A100 Bimaterial WB ($Z^+/Z^- = 2.5$ Fault & $1.8\times$ Oblique Interior, 1:2:4 & 2:1 LTS)** | `wb+local_ck` 1:2:4 LTS slips `3.00e-5 m` (25/800); `upwind` slips `3.28e-3 m` (116/800); `frozen_fwd/gl`: `1.01–2.00` | Energy identity rel. err `6.41e-17`–`2.28e-16`; 1-step drift `1.34–4.86e-16`; exact `0.0 m` barrier slip ($N=3,4,5$); `coupled_gl` `4.03, 5.07, 6.16–6.17` down to `4.64e-14` | [`test7_bimaterial_3d.json`](code/cuda3d/results/test7_bimaterial_3d.json) |
| **2D 24 s Full-Cycle RSF Aging Bilateral Rupture → Arrest → Afterslip (1:2:4 LTS)** | `wb+local_ck` blows up at `19.83 s`; `upwind` static-jump discrepancy: slip RMS `9.12e-4`, barrier afterslip RMS `7.30e-4` | Matches unperturbed GTS WB-RK4 ref: slip RMS `3.51e-8`, barrier afterslip RMS `3.10e-8` | [`complete_rsf_demo_summary.json`](code/theory_2d/results/complete_rsf_demo_summary.json) |
| **3D A100 Curved-Fault RSF Aging Rupture → Arrest → Afterslip (1:2:4 LTS, `3,600` Tets)** | `wb+local_ck` blows up at `5.39 s`; `upwind` static-jump discrepancy: slip RMS `8.44e-3`, barrier afterslip RMS `1.12e-3` | Matches unperturbed 3D GTS WB-SSP-RK3 ref in `3.14 s`: slip RMS `5.15e-10`, barrier afterslip RMS `2.35e-11` | [`test6_rsf_rupture_3d.json`](code/cuda3d/results/test6_rsf_rupture_3d.json) |
| **Independent 1D Modal DG Audit (Thm 1 `1:2:4` Bimaterial, Thm 3 `2:1` LSW/RSF, Genuine `MR-WB-RK4-LTS`)** | `local_ck` drift `0.19–0.25`; naive linear-interp `2:1` MR-RK4: `2.00` (`8.30e-7`); genuine `MR-WB-RK4-LTS`: `3.99` wave / `4.02` RSF (`8.15e-16` eq, `4` RSF Newton solves/substep, `160` halos) | Thm 1 drift `4.75–8.29e-16`, LTS wave `3.99/4.96/5.99`; Thm 3 `4.02–6.12` (`1` RSF Newton solve/substep, `134` halos) | [`independent_1d_and_mrrk_check.json`](code/theory_2d/results/independent_1d_and_mrrk_check.json) |
| **3-Tier Speedup (A100 up to `151.3M` DOFs vs. GTS / `C=0.10` / 48-Core EPYC)** | 48-core EPYC `C=0.10` GTS: `5.05 hr` for 30 s TPV5 | `1.62–2.60×` LTS/GTS (`151.3M` DOFs in `10.78 GiB`); `4.12–7.17×` vs. `C=0.10/0.08`; `7.45–8.77×` vs. 48c EPYC (`41.1–44.5×` combined) | [`test4_speedup_bench_3d.json`](code/cuda3d/results/test4_speedup_bench_3d.json) |

---

## Reproducibility

### 2D Unstructured Multi-Rate LTS Suite, Independent 1D Audit & Figure Generation (Python 3.9+, `numpy`, `matplotlib`, `pillow`)
```bash
python3 code/theory_2d/self_test_dg_tri2d.py
python3 code/theory_2d/verify_theorems_1d_and_mr_rk.py
python3 code/theory_2d/run_g2_convergence.py
python3 code/theory_2d/run_g3_spectra_and_p4b.py
python3 code/theory_2d/run_g1_g4_fault_rupture_lts.py
python3 code/theory_2d/run_g5_coupled_gl_and_bimaterial.py
python3 code/theory_2d/run_complete_rsf_demo.py
python3 code/theory_2d/make_fig14_animation.py
python3 code/plot_paper2_figures.py
```

### 3D Native FP64 CUDA C++ Tetrahedral Multi-Rate LTS Solver & Speedup Suite (NVIDIA GPU + `nvcc` + OpenMP)
```bash
cd code/cuda3d
make
python3 scripts/gen_tpv5_meshes.py h500 h300
CUDA_VISIBLE_DEVICES=0 ./wb_ader3d_gpu --test=coupled_gl_3d --out_json=results/test5_coupled_gl_3d.json
CUDA_VISIBLE_DEVICES=0 ./wb_ader3d_gpu --test=bimaterial_3d --out_json=results/test7_bimaterial_3d.json
CUDA_VISIBLE_DEVICES=0 ./wb_ader3d_gpu --test=rsf_rupture_3d --out_json=results/test6_rsf_rupture_3d.json --out_bin=/tmp/test6_snaps.json
python3 scripts/make_fig15_3d_animation.py /tmp/test6_snaps.json
CUDA_VISIBLE_DEVICES=0 ./wb_ader3d_gpu --test=p4b_lts_blowup --mesh=meshes/tpv5_lts_h500.msh --out_json=results/test_g3_p4b_lts_3d.json
CUDA_VISIBLE_DEVICES=0 ./wb_ader3d_gpu --test=speedup_bench --mesh_dir=meshes --out_json=results/test4_speedup_bench_3d.json
CUDA_VISIBLE_DEVICES=0 ./wb_ader3d_gpu --test=tpv5 --mesh=meshes/tpv5_lts_h500.msh --flux=wb --pred=fc_ader --fault=frozen_fwd --ts=lts --lts_levels=5 --cfl=0.38 --eps=0.0 --tend=30.0 --out_json=results/tpv5_h500_wb_fc_ader_lts_cfl038.json
```

---

## Citation & Licensing

- **Citation:** See [`CITATION.cff`](CITATION.cff) or use the GitHub *Cite this repository* metadata.
- **Source Code (`code/`):** GNU General Public License v3.0 only (`GPL-3.0-only`), see [`LICENSE`](LICENSE).
- **Preprints, Proofs, Figures, and Documentation (`papers/`, `docs/`, `figures/`):** Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International (`CC BY-NC-ND 4.0`), see [`LICENSE-MANUSCRIPT`](LICENSE-MANUSCRIPT).
- **Checksums:** SHA-256 verification digests are provided in [`SHA256SUMS.txt`](SHA256SUMS.txt).
