# `wb_ader3d_gpu` — 3D High-Order Face-Coupled Well-Balanced ADER-DG + Multi-Rate LTS Engine (CUDA C++ FP64)

Native FP64 CUDA C++ solver for 3D isotropic velocity–stress elastodynamics and dynamic earthquake rupture on unstructured graded 3D tetrahedral meshes with **Full-Order Face-Coupled Well-Balanced ADER (`FC-WB-ADER`)** and **Equilibrium-Preserving Multi-Rate Local Time Stepping (`LTS`)**.

## Key Algorithmic Features
1. **3D Nodal Tetrahedral High-Order Discretization (`N = 3, 4, 5` -> Orders 4, 5, 6)**:
   - 9 velocity–stress variables $(v_x, v_y, v_z, \sigma_{xx}, \sigma_{yy}, \sigma_{zz}, \sigma_{xy}, \sigma_{yz}, \sigma_{xz})$.
   - Orthonormal Proriol–Koornwinder–Dubiner (PKD) modal basis and Hesthaven–Warburton Warp & Blend nodes ($N_p = 20, 35, 56$) satisfying exact discrete 3D Summation-By-Parts on arbitrary straight-sided tetrahedra.
   - Exact Cartesian vector formulation of the 3D Riemann numerical flux ($\alpha_v = 1$, selectable $\alpha_\sigma \in \{0, 1\}$) and exact Godunov linear slip-weakening dynamic rupture solver with a **single shared slip/state per matched fault node pair** (zero two-sided state divergence).
2. **Full-Order Face-Coupled Well-Balanced Predictor (`--flux=wb --pred=fc_ader --eps=0.0`)**:
   - Stage $k = 1$: $d^{(1)} = \mathcal{L}(q^n; D^n)$ (full semi-discrete residual including WB interior fluxes and exact nonlinear fault friction solve at $t^n$).
   - Stages $k = 2, \dots, K_{\text{pred}}$: $d^{(k)} = \mathcal{L}_{\text{WB,lin}}\, d^{(k-1)}$ (full volume + WB interior face flux + linearized fault coupling, **strictly zero artificial volume damping $\varepsilon = 0$**).
   - Imaginary-axis-stabilized predictor weights $c_k^{\text{pred}}$:
     - $N = 3$ (4th order, $K_{\text{pred}} = 3$): $\{1,\ 1/2,\ 1/6\}$
     - $N = 4$ (5th order, $K_{\text{pred}} = 5$): $\{1,\ 1/2,\ 1/6,\ 1/24,\ 2/125\}$
     - $N = 5$ (6th order, $K_{\text{pred}} = 6$): $\{1,\ 1/2,\ 1/6,\ 1/24,\ 1/120,\ 7/4320\}$
3. **Equilibrium-Preserving Multi-Rate Clustered LTS (`--ts=lts`)**:
   - Automatic inscribed-radius clustering ($\Delta t_\ell = 2^\ell \Delta t_0$) with strict 1-level neighbor grading and contiguous per-cluster element ordering for 100% coalesced GPU warps.
   - Exact high-order coarse-to-fine substep Taylor derivative evaluation $d_c^{[k-1]}(\tau_{\text{sub}}) = \frac{d^{k-1}\tilde{q}_c}{d\tau^{k-1}}(\tau_{\text{sub}})$ and race-free conservative fine-to-coarse flux buffers.
   - Preserves arbitrary discontinuous 3D static frictional equilibria to rounding precision ($\sim 10^{-15}$) across all LTS clusters while completely eliminating the coarse-cluster explicit volume-damping blowup of lagged predictors.

## Build & Reproduction

```bash
# 1. Compile native FP64 CUDA binary (target NVIDIA Ampere SM 8.0+, 0 warnings)
make -j4

# 2. Generate unstructured graded 3D Gmsh TPV5 meshes (h_fault = 500 m and 300 m)
python3 scripts/gen_tpv5_meshes.py h500 h300

# 3. Run full 3D GPU verification & benchmark suite (VRAM < 3 GB on 1 GPU)
CUDA_VISIBLE_DEVICES=0 python3 scripts/run_all_3d_gpu.py
```

## Individual CLI Modes
- `--test=eq_fixed_point`: Gate G1 — 3D discontinuous static stress & near-critical barrier ($\delta = 10^{-4}\text{ MPa}$) fixed-point test under GTS, 2:1 LTS, and 4:1 LTS.
- `--test=wave_conv`: Gate G2 — 3D oblique P+S wave convergence for $N = 3, 4, 5$ under GTS, 2:1 LTS, and 4:1 LTS.
- `--test=p4b_lts_blowup`: Gate G3 — Multi-level 3D LTS stability test reproducing coarse-cluster blowup of `wb + lagged + global_eps` vs boundedness of `FC-WB-ADER-LTS` ($\varepsilon = 0$).
- `--test=tpv5 --mesh=meshes/tpv5_lts_h500.msh --flux=wb|upwind --pred=local_ck|lagged|fc_ader --ts=gts|lts`: Gate G4 — Full 30 s 3D SCEC TPV5 dynamic rupture and A100 throughput benchmark.
- `--test=speedup_bench --mesh_dir=meshes --out_json=results/test4_speedup_bench_3d.json`: 3-tier hardware speedup benchmark (multi-rate 5-cluster LTS vs GTS, normal-CFL LTS vs small-CFL GTS fallback, and 1× NVIDIA A100 FP64 CUDA GPU vs 1-core and 48-core OpenMP FP64 CPU verified to $< 10^{-12}$ residual agreement).
- `--test=coupled_gl_3d --out_json=results/test5_coupled_gl_3d.json`: Theorem 3 friction-law-universal active nonlinear 3D convergence (Orders 4–6 in GTS and 2:1 LTS across oblique slip-weakening and regularized Dieterich–Ruina rate-and-state Aging law with variable normal stress and 3D rake rotation).
- `--test=rsf_rupture_3d --out_json=results/test6_rsf_rupture_3d.json`: End-to-end 3D curved-fault rate-and-state (Aging law) spontaneous rupture, free-surface breakout, barrier arrest, and post-seismic afterslip under 3-cluster `1:2:4` LTS with discontinuous 3D static stress $q_{\mathrm{eq}} \in \ker(\mathcal{L}_{\mathrm{WB}})$ vs. independent 3D GTS `WB-SSP-RK3`.
