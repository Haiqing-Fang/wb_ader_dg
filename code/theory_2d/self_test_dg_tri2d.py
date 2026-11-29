#!/usr/bin/env python3
"""Quick algebraic & conservation self-test for dg_tri2d.py and meshes_tri2d.py."""
import math
import numpy as np
from meshes_tri2d import (
    make_periodic_unstructured_tri_mesh,
    make_periodic_graded_lts_tri_mesh,
    make_graded_fault_tri_mesh,
)
from dg_tri2d import TriDG2D

rng = np.random.default_rng(20261129)

# 1. Discrete SBP check on distorted unstructured triangles for N = 3, 4, 5
for N in (3, 4, 5):
    mesh = make_periodic_unstructured_tri_mesh(Mx=6, My=6, distort=0.14)
    dg = TriDG2D(mesh, N=N, flux='wb')
    Dr, Ds = dg.ref['Dr'], dg.ref['Ds']
    Phi_f, wf = dg.ref['Phi_f'], dg.ref['w_f']
    max_sbp_err = 0.0
    for e in range(dg.K):
        Dx = dg.rx[e] * Dr + dg.sx[e] * Ds
        Dy = dg.ry[e] * Dr + dg.sy[e] * Ds
        Bx = sum(0.5 * dg.elen[e, f] * dg.nx[e, f] * (Phi_f[f].T * wf[None, :]) @ Phi_f[f] for f in range(3))
        By = sum(0.5 * dg.elen[e, f] * dg.ny[e, f] * (Phi_f[f].T * wf[None, :]) @ Phi_f[f] for f in range(3))
        err_x = np.max(np.abs(dg.J[e] * (Dx + Dx.T) - Bx))
        err_y = np.max(np.abs(dg.J[e] * (Dy + Dy.T) - By))
        max_sbp_err = max(max_sbp_err, err_x, err_y)
    # Energy non-increasing check on random discontinuous state
    q_rand = rng.standard_normal((3, dg.K, dg.Np))
    _, D0 = dg.zero_state()
    dq_wb, _, _ = dg.Lfull(q_rand, D0)
    dE_wb = float(np.sum(dg.J[:, None] * (q_rand[0] * dq_wb[0] + q_rand[1] * dq_wb[1] + q_rand[2] * dq_wb[2])))
    dg_up = TriDG2D(mesh, N=N, flux='upwind')
    dq_up, _, _ = dg_up.Lfull(q_rand, D0)
    dE_up = float(np.sum(dg.J[:, None] * (q_rand[0] * dq_up[0] + q_rand[1] * dq_up[1] + q_rand[2] * dq_up[2])))
    print(f"[N={N}] SBP max error = {max_sbp_err:.2e} | random dE/dt: wb={dE_wb:+.4e} (<=0), upwind={dE_up:+.4e} (<=0)")
    assert max_sbp_err < 1e-13 and dE_wb <= 1e-13 and dE_up <= 1e-13

# 2. Conservation & Static Equilibrium check on 2:1 Graded Periodic LTS Mesh and 1:2:4 Graded Fault LTS Mesh
mesh_lts = make_periodic_graded_lts_tri_mesh(M_coarse=4, distort=0.08)
dg_lts = TriDG2D(mesh_lts, N=5, flux='wb')
print(f"[Periodic LTS mesh] K={dg_lts.K}, cluster counts={[len(c) for c in dg_lts.level_cells]}")
q_rand = rng.standard_normal((3, dg_lts.K, dg_lts.Np))
_, D0 = dg_lts.zero_state()
# Total momentum int rho*v dx = sum_e J_e * sqrt(2) * q[0, e, 0] (since psi_0 = 1/sqrt(2)!)
mom0 = float(np.sum(dg_lts.J * q_rand[0, :, 0]))
q_after, _ = dg_lts.step_lts_macro(q_rand, D0, dg_lts.dt_min_of(0.35), pred='fc_ader')
mom1 = float(np.sum(dg_lts.J * q_after[0, :, 0]))
print(f"[2:1 LTS Conservation N=5] |mom1 - mom0| = {abs(mom1 - mom0):.2e}")
assert abs(mom1 - mom0) < 1e-13

# 3. Check oblique interior faces touching fault on graded 1:2:4 fault mesh!
fmesh = make_graded_fault_tri_mesh(hf=1.0, Lx_half=24.0, Ly_half=24.0, XB=16.0, lts_levels=3)
dg_f = TriDG2D(fmesh, N=3, flux='wb')
# Inspect |ny| on interior faces of fault-adjacent triangles!
fault_elems = np.unique(np.concatenate([dg_f.fault_eA, dg_f.fault_eB]))
oblique_nys = []
for e in fault_elems:
    for f in range(3):
        if dg_f.ftype[e, f] == 0:
            oblique_nys.append(abs(dg_f.ny[e, f]))
print(f"[1:2:4 Fault Mesh] K={dg_f.K}, n_fault={dg_f.n_fault}, clusters={[len(c) for c in dg_f.level_cells]}, "
      f"min|ny| on fault-cell interior faces = {min(oblique_nys):.4f} (>0 => ZERO axis-aligned vertical faces!)")
assert min(oblique_nys) > 0.25
print("ALL SELF-TESTS PASSED!")
