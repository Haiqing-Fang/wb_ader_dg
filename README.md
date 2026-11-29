# Full-Order Face-Coupled Well-Balanced ADER-DG with Imaginary-Axis Stabilized Predictor Weights and Multi-Rate Local Time Stepping (`FC-WB-ADER-LTS`)

**Author:** Haiqing Fang ([ORCID: 0009-0008-2800-3541](https://orcid.org/0009-0008-2800-3541))  
**Affiliation:** Department of Earth and Space Sciences, Southern University of Science and Technology (SUSTech), Shenzhen 518055, China  
**Version:** `v1.0-preprint` (November 29, 2026)  
**Project Website:** [https://haiqing-fang.github.io/wb_ader_dg/](https://haiqing-fang.github.io/wb_ader_dg/)

---

## Preprints

| Manuscript | Authors | Format | PDF |
|---|---|---|---|
| **Full-Order Face-Coupled Well-Balanced ADER-DG with Imaginary-Axis Stabilized Predictor Weights and Multi-Rate Local Time Stepping for Frictional Dynamic Rupture** | Haiqing Fang (2026) | *J. Comput. Phys.* preprint, 16 pp | [`Paper2_Fang_2026_FC_WB_ADER_LTS_Preprint.pdf`](papers/Paper2_Fang_2026_FC_WB_ADER_LTS_Preprint.pdf) |
| **Upwind-Type Dissipation of Stress Causes Spurious Slip on Frictional Faults in Dynamic Rupture Simulations** *(Companion Paper I)* | Haiqing Fang, Changjiang Fang, Wenqiang Zhang, Zijia Wang, Zhenguo Zhang (2026) | *JGR: Solid Earth* manuscript (v4) | [`Paper1_Fang_etal_2026_Upwind_Stress_Dissipation_Spurious_Slip.pdf`](papers/Paper1_Fang_etal_2026_Upwind_Stress_Dissipation_Spurious_Slip.pdf) |
| **Supporting Information for Companion Paper I** | Haiqing Fang et al. (2026) | *JGR: Solid Earth* SI (v4) | [`Paper1_Fang_etal_2026_Supporting_Information.pdf`](papers/Paper1_Fang_etal_2026_Supporting_Information.pdf) |

---

## Core Technical Breakthroughs

In dynamic earthquake rupture simulations, upwind numerical fluxes penalize both velocity jumps $[v]$ and normal traction jumps $[s_n]$. As demonstrated across CG-FDM, SBP-SAT, nodal DG, and modal ADER-DG in our companion study ([Paper I](papers/Paper1_Fang_etal_2026_Upwind_Stress_Dissipation_Spurious_Slip.pdf)), smoothing static traction discontinuities sustained by sub-threshold fault friction drives spurious post-arrest slip, grid-scale oscillations, and false barrier breakthroughs. Velocity-only well-balanced (WB) fluxes ($\alpha_v = 1, \alpha_\sigma = 0$) remove this spatial forcing at rest, yet transferring them into high-order one-step ADER-DG with multi-rate Local Time Stepping (LTS) encountered severe time-integration obstructions: element-local Cauchy–Kovalevskaya predictors induce $O(\Delta t^2)$ static drift and unconditional Bloch instability, first-stage-only lagged predictors collapse to second order and blow up under multi-rate LTS due to coarse-cluster damping stiffness ($\Gamma\Delta t_\ell = 2^\ell \Gamma\Delta t_0$), and standard Taylor predictors fail on pure-imaginary shear modes at Orders 5–6.

**`FC-WB-ADER-LTS` ($\varepsilon \equiv 0$)** resolves all four technical bottlenecks simultaneously:

1. **Exact Equilibrium Preservation under Arbitrary $2^L$ Multi-Rate LTS (Theorem 1):** Recursive full-operator face-coupled prediction ($d^{(1)} = \mathcal{L}_{\mathrm{WB}}(q^n; D^n)$, $d^{(k)} = \mathcal{L}_{\mathrm{WB,lin}}(\chi_{\mathrm{slide}}^n) d^{(k-1)}$) paired with coarse-to-fine Taylor time-derivative coupling $d_c^{[r]}(\tau_{\mathrm{sub}}) = \frac{d^r \tilde{q}_c}{d\tau^r}(\tau_{\mathrm{sub}})$ and conservative $Q_t = N+1$ Gauss–Legendre flux buffers preserves arbitrary discontinuous static frictional equilibria to IEEE FP64 machine precision ($\sim 10^{-16}\text{--}10^{-14}$) across GTS and arbitrary $2^L$ LTS clusters.
2. **Exact $M \bmod 4$ Imaginary-Axis Dichotomy & Closed-Form $\varepsilon \equiv 0$ Stabilized Weights (Theorem 2):** Proves why centered and shear-centered fluxes (including open `SeisSol/SeisSol` Pull Request `#1530`) remain stable at Orders 3–4 ($M \equiv 3, 0 \pmod 4$) yet blow up at Orders 5–6 ($M \equiv 1, 2 \pmod 4$, with $|P_6^{\mathrm{Tay}}(iy)|^2 > 1$ for all $y \neq 0$), and derives exact one-extra-stage stabilized weights **$c_5 = 2/125$ ($N=4$, Order 5)** and **$c_6 = 7/4320$ ($N=5$, Order 6)** restoring exact $(N+1)$-th order temporal accuracy and $\max|\lambda|-1 = 2.22\times 10^{-16}$ up to $\mathrm{CFL} = 0.50$ with **zero traction damping ($\alpha_\sigma = 0$) and zero volume damping ($\varepsilon \equiv 0$)**.
3. **Full 30 s 3D SCEC TPV5 Dynamic Rupture under 5-Cluster Tetrahedral LTS (`116,142` Tets, `20.9M` FP64 DOFs, Exact Zero Post-Arrest Creep):** On a graded 3D unstructured tetrahedral TPV5 mesh (`1:2:4:8:16` LTS, `CFL = 0.38`), `wb + lagged + global_eps` blows up at $t = 0.305\,\mathrm{s}$, `wb + local_ck` blows up at $t = 2.541\,\mathrm{s}$, and `upwind + local_ck` produces localized stress-jump slip spikes (`14.11 m`) and `0.811 m` of spurious post-arrest creep (`20–30 s`) across `1,795` fault nodes. **`FC-WB-ADER-LTS` ($\varepsilon \equiv 0$)** completes all `30.0 s` in **`429.4 s` (`7.16 min`, `1.09 GB` VRAM on 1 NVIDIA A100)** with smooth physical slip (`5.7215 m`, matching GTS `CFL = 0.10` to 5 digits) and **exact `0.000000e+00 m` post-arrest creep across all `41,837` active fault nodes during `20–30 s` (`max|V|(30 s) = 0.0 m/s`)**.
4. **Three-Tier Multi-Rate LTS, Normal-CFL, and Native FP64 A100 GPU Speedup (`41.1×–44.5×` Combined Acceleration):** By simultaneously unlocking 5-cluster multi-rate LTS (`1.62×–2.60×` over GTS at identical CFL), normal Courant numbers (`4.98×–7.17×` end-to-end speedup over the small-CFL GTS fallback `CFL = 0.08–0.10`), and native FP64 CUDA execution (`7.45×–8.77×` over a dual-socket 48-core AMD EPYC 7F72 server, `218×–249×` over 1 core, verified to $\le 2.79\times 10^{-13}$ residual agreement), `FC-WB-ADER-LTS` reduces the `30 s` 3D TPV5 Order 4 simulation from **`5.05 hours`** (48-core CPU `CFL = 0.10` GTS) to **`7.16 minutes`** on a single A100 GPU.

---

## Hardware-Measured Three-Tier Speedup Ratios (`code/cuda3d/results/test4_speedup_bench_3d.json`)

Measured in native IEEE FP64 precision on **1× NVIDIA A100-SXM4-80GB GPU** vs. **Dual-Socket 48-Core AMD EPYC 7F72 OpenMP CPU** (exact CPU/GPU operator residual relative $L^\infty$ agreement: `8.90e-14` at O4, `1.50e-13` at O5, `2.79e-13` at O6):

| 3D Tetrahedral Mesh & Order (5-Cluster LTS) | FP64 DOFs | GPU VRAM | Eff. A100 Throughput | **LTS vs. GTS** (same CFL) | **vs. `ck`-GTS** (`C=0.10`) | **vs. `ck`-GTS** (`C=0.08`) | **A100 vs. 48c EPYC** | **A100 vs. 1c EPYC** | **Combined Speedup** (vs. 48c `C=0.10`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`h500` Order 4** ($N=3$, `116,142` tets, $R_{\mathrm{th}}=3.02\times$) | `20.9M` | `1.07 GB` | `3.48 GDOF/s` | **`2.18×`** | **`5.74×`** | **`7.17×`** | **`7.45×`** | `249×` | **`42.7×`** (`5.05 hr` $\to$ `7.16 min`) |
| **`h500` Order 5** ($N=4$, `116,142` tets, $R_{\mathrm{th}}=3.02\times$) | `36.6M` | `2.36 GB` | `1.91 GDOF/s` | **`2.23×`** | **`4.98×`** | **`6.22×`** | **`8.25×`** | `230×` | **`41.1×`** |
| **`h500` Order 6** ($N=5$, `116,142` tets, $R_{\mathrm{th}}=3.02\times$) | `58.5M` | `4.17 GB` | `1.34 GDOF/s` | **`2.60×`** | **`5.07×`** | **`6.34×`** | **`8.77×`** | `218×` | **`44.5×`** |
| **`h300` Order 4** ($N=3$, `300,209` tets, $R_{\mathrm{th}}=2.32\times$) | `54.0M` | `2.74 GB` | `2.74 GDOF/s` | **`1.62×`** | **`4.56×`** | **`5.69×`** | — | — | — |
| **`h300` Order 5** ($N=4$, `300,209` tets, $R_{\mathrm{th}}=2.32\times$) | `94.6M` | `6.08 GB` | `1.51 GDOF/s` | **`1.74×`** | **`4.12×`** | **`5.15×`** | — | — | — |

---

## Closed-Form $\varepsilon \equiv 0$ Predictor Weights (Theorem 2)

Complete proofs are provided in [`docs/THEORY_FC_WB_ADER_LTS.md`](docs/THEORY_FC_WB_ADER_LTS.md) and [`Paper2_Fang_2026_FC_WB_ADER_LTS_Preprint.pdf`](papers/Paper2_Fang_2026_FC_WB_ADER_LTS_Preprint.pdf).

| Degree $N$ | Order | $K_{\mathrm{pred}}$ | Exact Predictor Weights $c^{\mathrm{pred}} = (c_1, \dots, c_{K_{\mathrm{pred}}})$ | $Y_{\mathrm{im}}$ | $X_{\mathrm{re}}$ | Bloch $\max|\lambda|-1$ ($C=0.05..0.50$) |
|---|---|---|---|---|---|---|
| **$N = 3$** | **4** | $3$ | $\left(1,\ \frac{1}{2},\ \frac{1}{6}\right)$ | $2.8284$ | $2.7853$ | `2.22e-16` |
| **$N = 4$** | **5** | $5$ | $\left(1,\ \frac{1}{2},\ \frac{1}{6},\ \frac{1}{24},\ \frac{2}{125}\right)$ | $1.3690$ | $2.8685$ | `2.22e-16` |
| **$N = 5$** | **6 (SeisSol O6)** | $6$ | $\left(1,\ \frac{1}{2},\ \frac{1}{6},\ \frac{1}{24},\ \frac{1}{120},\ \frac{7}{4320}\right)$ | $2.2785$ | $3.7503$ | `2.22e-16` |

---

## Verification Results & Figures (`FC-WB-ADER-LTS`)

All 8 multi-panel figures (`.png` and `.pdf` in [`figures/paper2_fc_wb_ader_lts/`](figures/paper2_fc_wb_ader_lts/)) are generated directly from the archived 2D and 3D GPU benchmark outputs via [`code/plot_paper2_figures.py`](code/plot_paper2_figures.py).

### Figure 1: Complex Stability Regions and Imaginary-Axis $M \bmod 4$ Dichotomy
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
| **3D A100 Full 30 s SCEC TPV5 Rupture (`116,142` Tets)** | `lagged` blows up (`0.305 s`); `wb+local_ck` (`2.54 s`); `upwind` creeps `0.811 m` (`1,795` nodes) | `429.4 s` (`1.09 GB`), `max D = 5.7215 m`, exact `0.000000e+00 m` creep (`20–30 s`, `0/41,837` nodes) | [`tpv5_h500_wb_fc_ader_lts_cfl038.json`](code/cuda3d/results/tpv5_h500_wb_fc_ader_lts_cfl038.json) |
| **3-Tier Speedup (A100 vs. GTS / `C=0.10` / 48-Core EPYC)** | 48-core EPYC `C=0.10` GTS: `5.05 hr` for 30 s TPV5 | `2.18–2.60×` LTS/GTS; `4.98–7.17×` vs. `C=0.10/0.08`; `7.45–8.77×` vs. 48c EPYC (`42.7×` combined) | [`test4_speedup_bench_3d.json`](code/cuda3d/results/test4_speedup_bench_3d.json) |

---

## Reproducibility

### 2D Unstructured Multi-Rate LTS Suite & Figure Generation (Python 3.9+, `numpy`, `scipy`, `matplotlib`)
```bash
python3 code/theory_2d/self_test_dg_tri2d.py
python3 code/theory_2d/run_g2_convergence.py
python3 code/theory_2d/run_g3_spectra_and_p4b.py
python3 code/theory_2d/run_g1_g4_fault_rupture_lts.py
python3 code/plot_paper2_figures.py
```

### 3D Native FP64 CUDA C++ Tetrahedral Multi-Rate LTS Solver & Speedup Suite (NVIDIA GPU + `nvcc` + OpenMP)
```bash
cd code/cuda3d
make
python3 scripts/gen_tpv5_meshes.py h500 h300
CUDA_VISIBLE_DEVICES=0 ./wb_ader3d_gpu --test=p4b_lts_blowup --mesh=meshes/tpv5_lts_h500.msh --out_json=results/test_g3_p4b_lts_3d.json
CUDA_VISIBLE_DEVICES=0 ./wb_ader3d_gpu --test=speedup_bench --mesh_dir=meshes --out_json=results/test4_speedup_bench_3d.json
CUDA_VISIBLE_DEVICES=0 ./wb_ader3d_gpu --test=tpv5 --mesh=meshes/tpv5_lts_h500.msh --flux=wb --pred=fc_ader --ts=lts --lts_levels=5 --cfl=0.38 --eps=0.0 --tend=30.0 --out_json=results/tpv5_h500_wb_fc_ader_lts_cfl038.json
```

---

## Citation & Licensing

- **Citation:** See [`CITATION.cff`](CITATION.cff) or use the GitHub *Cite this repository* metadata.
- **Source Code (`code/`):** GNU General Public License v3.0 only (`GPL-3.0-only`), see [`LICENSE`](LICENSE).
- **Preprints, Proofs, Figures, and Documentation (`papers/`, `docs/`, `figures/`):** Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International (`CC BY-NC-ND 4.0`), see [`LICENSE-MANUSCRIPT`](LICENSE-MANUSCRIPT).
- **Checksums:** SHA-256 verification digests are provided in [`SHA256SUMS.txt`](SHA256SUMS.txt).
