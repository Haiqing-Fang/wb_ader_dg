#!/usr/bin/env python3
"""
Gate G5 (Theorem 3 & Bimaterial Well-Balanced Verification):
  Part A: Full (N+1)-th order (Orders 4, 5, 6) temporal convergence on active nonlinear
          slip-weakening faults (both linear and smooth exponential weakening laws) across
          non-axis-aligned unstructured triangles in GTS and 2:1 LTS:
            - frozen_fwd  (frozen predictor + forward-sum corrector)  -> collapses to 1st order
            - frozen_gl   (frozen predictor + A^{GL} collocation)     -> collapses to 2nd order
            - coupled_gl  (Theorem 3 coupled Taylor-jet + A^{GL})     -> restores full 4th, 5th, 6th order!
  Part B: Heterogeneous / Bimaterial (Z^- != Z^+, contrast up to 2.5x across both fault and
          oblique interior faces) exact semi-discrete energy identity, discontinuous static
          equilibrium preservation (~1e-15), and exact zero near-critical barrier slip in
          GTS, 2:1 LTS, and 1:2:4 LTS with coupled_gl and eps = 0.
"""
import json
import math
import os
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from meshes_tri2d import build_mesh_connectivity, make_graded_fault_tri_mesh
from dg_tri2d import TriDG2D, build_gl_collocation_matrix

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
os.makedirs(OUT_DIR, exist_ok=True)


def make_oblique_fault_lts2_mesh():
    """
    Compact genuinely non-axis-aligned unstructured fault mesh with 2:1 LTS clusters:
      - Fault segment on y = 0, x in [-1, 1], flanked by oblique triangles (level 0)
      - Larger outer oblique triangles (level 1, 2x step size) sharing non-aligned interior faces.
    """
    verts = np.array([
        [-1.00,  0.00],  # 0: fault left
        [ 0.05,  0.00],  # 1: fault mid (asymmetric)
        [ 1.00,  0.00],  # 2: fault right
        [-0.42,  0.78],  # 3: upper inner left
        [ 0.52,  0.84],  # 4: upper inner right
        [-0.48, -0.82],  # 5: lower inner left
        [ 0.44, -0.76],  # 6: lower inner right
        [-1.65,  1.20],  # 7: upper outer left
        [ 0.08,  2.25],  # 8: upper outer top
        [ 1.72,  1.35],  # 9: upper outer right
        [-1.70, -1.25],  # 10: lower outer left
        [-0.06, -2.30],  # 11: lower outer bottom
        [ 1.68, -1.30],  # 12: lower outer right
    ], dtype=np.float64)
    tris = np.array([
        # Level 0: fault-adjacent oblique triangles (y > 0 and y < 0)
        [0, 1, 3],
        [1, 4, 3],
        [1, 2, 4],
        [0, 5, 1],
        [1, 5, 6],
        [1, 6, 2],
        # Level 1: coarser outer triangles (2:1 LTS)
        [0, 3, 7],
        [3, 8, 7],
        [3, 4, 8],
        [4, 9, 8],
        [2, 9, 4],
        [0, 10, 5],
        [5, 10, 11],
        [5, 11, 6],
        [6, 11, 12],
        [2, 6, 12],
    ], dtype=np.int64)
    levels = np.array([0, 0, 0, 0, 0, 0,  1, 1, 1, 1, 1,  1, 1, 1, 1, 1], dtype=np.int64)
    m = build_mesh_connectivity(verts, tris, fault_segment=1.01)
    m['levels'] = levels
    return m


def run_part_a_active_weakening():
    print("=== Gate G5 Part A: Theorem 3 Active Nonlinear Slip-Weakening Temporal Order (GTS & 2:1 LTS) ===")
    mesh_lts2 = make_oblique_fault_lts2_mesh()
    mesh_gts = dict(mesh_lts2)
    mesh_gts['levels'] = np.zeros(mesh_lts2['K'], dtype=np.int64)

    # Verify GL collocation matrix exactness up to Q_t = 6
    gl_checks = {}
    for Qt in (4, 5, 6):
        tau_u, w_u, A_gl = build_gl_collocation_matrix(Qt)
        row_err = float(np.max(np.abs(A_gl.sum(axis=1) - tau_u)))
        quad_err = float(np.max(np.abs(w_u @ A_gl - w_u * (1.0 - tau_u))))
        assert row_err < 1e-14 and quad_err < 1e-14
        gl_checks[f'Qt_{Qt}'] = {'row_sum_err': row_err, 'adjoint_quad_err': quad_err}

    results = {'gl_matrix_checks': gl_checks, 'cases': {}}

    configs = [
        ('gts_linear',  mesh_gts,  'linear', False),
        ('lts2_linear', mesh_lts2, 'linear', True),
        ('lts2_exp',    mesh_lts2, 'exp',    True),
    ]

    for cname, msh, law, is_lts in configs:
        results['cases'][cname] = {}
        for N in (3, 4, 5):
            tau0_fn = lambda xf: 1.55 + 0.12 * np.cos(0.9 * xf)
            mus_fn = lambda xf: 0.90 + 0.05 * np.sin(0.7 * xf)
            dg = TriDG2D(
                msh, N=N, flux='wb', bc='rigid', rho=1.0, mu=1.0, eps=0.0,
                tau0_fn=tau0_fn, mus_fn=mus_fn, mud=0.30, Dc=0.55, weakening_law=law,
            )

            # Smooth non-trivial initial velocity-stress field + small initial slip D0 > 0
            # so every fault quadrature point stays strictly in active weakening (0 < D < Dc, V > 0) over [0, T]!
            def init_fn(x, y):
                v0 = 0.06 * np.sin(1.1 * x + 0.7 * y)
                sx0 = 0.08 * np.cos(0.8 * x - 0.5 * y)
                sy0 = 0.05 * np.sin(0.6 * x) * np.cos(0.9 * y)
                return v0, sx0, sy0

            q0 = dg.project_function(init_fn)
            D0 = np.full((dg.n_fault, dg.Qf), 0.04, dtype=np.float64)

            # Choose T so coarsest step respects CFL <= 0.36 for both GTS and 2:1 LTS
            dt_cfl = dg.dt_min_of(0.32)
            # Macro step for 2:1 LTS is 2*dt0, so ensure dt0 <= dt_cfl
            n_macros_list = [4, 8, 16, 32]
            if is_lts:
                T_end = n_macros_list[0] * (2.0 * dt_cfl)
            else:
                T_end = n_macros_list[0] * dt_cfl
            # Cap T_end so D(T_end) stays strictly below Dc = 0.55 (around 0.15 - 0.30)
            T_end = min(T_end, 0.12)

            # Independent machine-precision ground-truth reference via tiny-step RK4 (cross-checked by step halving)
            n_rk_half = 1024
            q_rk_h, D_rk_h = q0.copy(), D0.copy()
            dt_rk_h = T_end / n_rk_half
            min_V_seen = 1e99
            max_D_seen = 0.0
            for _ in range(n_rk_half):
                _, V_chk, _ = dg.Lfull(q_rk_h, D_rk_h)
                min_V_seen = min(min_V_seen, float(np.min(V_chk)))
                max_D_seen = max(max_D_seen, float(np.max(D_rk_h)))
                q_rk_h, D_rk_h = dg.step_gts(q_rk_h, D_rk_h, dt_rk_h, pred='rk4')
            _, V_end, _ = dg.Lfull(q_rk_h, D_rk_h)
            min_V_seen = min(min_V_seen, float(np.min(V_end)))
            max_D_seen = max(max_D_seen, float(np.max(D_rk_h)))
            assert min_V_seen > 0.1 and max_D_seen < dg.Dc * 0.92, (
                f"Active weakening window violated: min_V={min_V_seen}, max_D={max_D_seen}, Dc={dg.Dc}"
            )

            n_rk = 2048
            q_ref, D_ref = q0.copy(), D0.copy()
            dt_rk = T_end / n_rk
            for _ in range(n_rk):
                q_ref, D_ref = dg.step_gts(q_ref, D_ref, dt_rk, pred='rk4')
            ref_norm = float(np.linalg.norm(np.r_[q_ref.ravel(), D_ref.ravel()]))
            ref_rel_diff = float(np.linalg.norm(np.r_[(q_ref - q_rk_h).ravel(), (D_ref - D_rk_h).ravel()]) / ref_norm)
            assert ref_rel_diff < 5e-13, f"RK4 reference convergence error too large: {ref_rel_diff}"

            case_entry = {
                'N': N, 'order_target': N + 1, 'T_end': T_end,
                'min_V_active': min_V_seen, 'max_D_active': max_D_seen,
                'Dc': dg.Dc, 'ref_vs_rk4_rel_diff': ref_rel_diff,
                'n_macros': n_macros_list, 'dt0_list': [T_end / (nm * (2 ** dg.max_level)) for nm in n_macros_list],
                'modes': {},
            }
            for fmode in ('frozen_fwd', 'frozen_gl', 'coupled_gl'):
                errs_joint = []
                errs_q = []
                errs_D = []
                for nm in n_macros_list:
                    dt0 = T_end / (nm * (2 ** dg.max_level))
                    qw, Dw = q0.copy(), D0.copy()
                    for _ in range(nm):
                        qw, Dw = dg.step_lts_macro(qw, Dw, dt0, pred='fc_ader', fault_mode=fmode)
                    eq = float(np.linalg.norm((qw - q_ref).ravel()) / np.linalg.norm(q_ref.ravel()))
                    eD = float(np.linalg.norm((Dw - D_ref).ravel()) / np.linalg.norm(D_ref.ravel()))
                    ej = float(np.linalg.norm(np.r_[(qw - q_ref).ravel(), (Dw - D_ref).ravel()]) / ref_norm)
                    errs_q.append(eq); errs_D.append(eD); errs_joint.append(ej)
                orders_joint = [float(math.log2(errs_joint[i] / errs_joint[i + 1])) for i in range(len(errs_joint) - 1)]
                orders_D = [float(math.log2(errs_D[i] / errs_D[i + 1])) for i in range(len(errs_D) - 1)]
                case_entry['modes'][fmode] = {
                    'errs_joint': errs_joint, 'errs_q': errs_q, 'errs_D': errs_D,
                    'orders_joint': orders_joint, 'orders_D': orders_D,
                    'finest_order_joint': orders_joint[-1],
                }
                print(
                    f"  [{cname:11s} N={N}] {fmode:10s}: errs={[f'{e:.2e}' for e in errs_joint]} "
                    f"| orders={[round(o, 2) for o in orders_joint]} (finest={orders_joint[-1]:.2f})"
                )
            # Sanity assertions on Theorem 3
            assert case_entry['modes']['frozen_fwd']['finest_order_joint'] < 1.15
            assert 1.85 < case_entry['modes']['frozen_gl']['finest_order_joint'] < 2.20
            assert case_entry['modes']['coupled_gl']['finest_order_joint'] > (N + 1) - 0.15
            results['cases'][cname][f'N{N}'] = case_entry

    return results


def build_bimaterial_profile(mesh):
    """
    Assign piecewise-constant heterogeneous material properties (Z contrast up to 2.5x)
    across BOTH the frictional fault (y = 0) AND oblique interior faces (x > 0, y < 0):
      - Upper half-space (y > 0):          rho = 1.5625, mu = 4.00 => c = 1.60, Z = 2.50
      - Lower-left quadrant (y < 0, x<=0): rho = 1.0000, mu = 1.00 => c = 1.00, Z = 1.00
      - Lower-right quadrant (y < 0, x>0): rho = 1.4400, mu = 2.25 => c = 1.25, Z = 1.80
    """
    xc = mesh['centroids'][:, 0]
    yc = mesh['centroids'][:, 1]
    rho = np.where(yc > 0.0, 1.5625, np.where(xc > 0.0, 1.44, 1.0))
    mu = np.where(yc > 0.0, 4.0, np.where(xc > 0.0, 2.25, 1.0))
    return rho, mu


def build_exact_bimaterial_wb_equilibrium(mesh, N, rho, mu, require_bimat=True):
    """Construct exact discontinuous bimaterial static equilibrium q_s in ker(L_WB)."""
    tau0_sub = lambda xf: np.full_like(xf, 0.50)
    dg = TriDG2D(mesh, N=N, flux='wb', rho=rho, mu=mu, eps=0.0, tau0_fn=tau0_sub)
    K, Np = dg.K, dg.Np
    _, D0 = dg.zero_state()

    xc, yc = mesh['centroids'][:, 0], mesh['centroids'][:, 1]
    patch_elems = np.where((np.abs(xc) <= 5.5) & (np.abs(yc) <= 3.8))[0]
    nbrs = dg.nbr_e[patch_elems].ravel()
    aff_elems = np.unique(np.concatenate([patch_elems, nbrs]))

    Kp, Ka = len(patch_elems), len(aff_elems)
    n_stress = 2 * Kp * Np
    n_res = 3 * Ka * Np
    M = np.zeros((n_res, n_stress), dtype=np.float64)
    for col in range(n_stress):
        v_idx = col // (Kp * Np)
        rem = col % (Kp * Np)
        pe = patch_elems[rem // Np]
        pm = rem % Np
        q_try = np.zeros((3, K, Np), dtype=np.float64)
        q_try[1 + v_idx, pe, pm] = 1.0
        rq, _, _ = dg.Lfull(q_try, D0)
        M[:, col] = rq[:, aff_elems, :].ravel()

    s_seed_arr = np.zeros((2, Kp, Np), dtype=np.float64)
    s_seed_arr[0, :, 0] = 0.25 * np.sign(xc[patch_elems] + 0.13)
    s_seed_arr[1, :, 0] = -0.16 * np.cos(0.4 * xc[patch_elems]) * np.cos(0.5 * yc[patch_elems])
    if Np > 2:
        s_seed_arr[0, :, 1] = 0.08
        s_seed_arr[1, :, 2] = -0.06
    s_seed = s_seed_arr.ravel()

    _, sv, vh = np.linalg.svd(M, full_matrices=False)
    rank = int(np.sum(sv > 1e-11 * sv[0]))
    V_row = vh[:rank, :]
    s_eq = (s_seed - V_row.T @ (V_row @ s_seed)).reshape(2, Kp, Np)

    q_s = np.zeros((3, K, Np), dtype=np.float64)
    q_s[1, patch_elems, :] = s_eq[0]
    q_s[2, patch_elems, :] = s_eq[1]

    r_wb, _, _ = dg.Lfull(q_s, D0)
    res_wb = float(np.max(np.abs(r_wb)))
    tr = dg._traces(q_s)
    sn_m = dg.nx_d * tr[1] + dg.ny_d * tr[2]
    tr_p = tr[:, dg.nbr_e_d, dg.nbr_f_d, ::-1]
    sn_p = dg.nx_d * tr_p[1] + dg.ny_d * tr_p[2]
    int_jump = np.where((dg.ftype_d == 0)[..., None], np.abs(sn_p - sn_m), 0.0)
    bimat_face = (dg.ftype_d == 0) & (np.abs(dg.Z_elem[:, None] - dg.Z_elem[dg.nbr_e]) > 0.1)
    max_jump = float(np.max(int_jump))
    max_bimat_jump = float(np.max(np.where(bimat_face[..., None], np.abs(sn_p - sn_m), 0.0)))
    assert res_wb < 1e-13 and max_jump > 1e-2 and ((not require_bimat) or max_bimat_jump > 1e-3), (
        f"Unexpected bimaterial eq: res={res_wb}, max_jump={max_jump}, max_bimat_jump={max_bimat_jump}"
    )
    return q_s, D0, res_wb, max_jump, max_bimat_jump


def run_part_b_bimaterial_wb():
    print("\n=== Gate G5 Part B: Bimaterial (Z+/Z- = 2.5) Exact Energy Identity, Equilibrium & Near-Critical Barrier ===")
    mesh_lts3 = make_graded_fault_tri_mesh(hf=2.5, Lx_half=15.0, Ly_half=16.0, XB=10.0, lts_levels=3)
    mesh_lts2 = dict(mesh_lts3); mesh_lts2['levels'] = np.minimum(mesh_lts3['levels'], 1)
    mesh_gts = dict(mesh_lts3); mesh_gts['levels'] = np.zeros(mesh_lts3['K'], dtype=np.int64)
    rho, mu = build_bimaterial_profile(mesh_lts3)

    # 1. Verify exact bimaterial semi-discrete energy identity dE/dt = -sum_int int (Z-Z+/(Z-+Z+)) [v]^2 ds - sum_bnd int Z v^2 ds
    rng = np.random.default_rng(20261129)
    energy_checks = {}
    for N in (3, 5):
        dg_e = TriDG2D(
            mesh_gts, N=N, flux='wb', bc='rigid', rho=rho, mu=mu, eps=0.0,
            tau0_fn=lambda xf: np.zeros_like(xf), mus_fn=lambda xf: np.full_like(xf, 1e6),
        )
        q_rand = rng.standard_normal((3, dg_e.K, dg_e.Np))
        _, D0 = dg_e.zero_state()
        rq, _, _ = dg_e.Lfull(q_rand, D0)
        # dE/dt numerical = sum_e J_e (rho_e v . rv + (sx . rsx + sy . rsy) / mu_e)
        dE_num = float(np.sum(
            dg_e.J[:, None] * (dg_e.rho_d * q_rand[0] * rq[0] + (q_rand[1] * rq[1] + q_rand[2] * rq[2]) / dg_e.mu_d)
        ))
        # Exact theoretical dissipation:
        #   - interior bimaterial WB faces (alpha_v=1, alpha_s=0): -(Z-Z+/(Z-+Z+)) [v]^2
        #   - locked fault Godunov faces (alpha_v=1, alpha_s=1):   -(Z-Z+/(Z-+Z+)) [v]^2 - (1/(Z-+Z+)) [s_n]^2
        #   - rigid boundaries (v*=0):                             -Z v^2
        tr = dg_e._traces(q_rand)
        v_m = tr[0]
        v_p = tr[0, dg_e.nbr_e_d, dg_e.nbr_f_d, ::-1]
        sn_m = dg_e.nx_d * tr[1] + dg_e.ny_d * tr[2]
        tr_p = tr[:, dg_e.nbr_e_d, dg_e.nbr_f_d, ::-1]
        sn_p = dg_e.nx_d * tr_p[1] + dg_e.ny_d * tr_p[2]
        wq = dg_e.ref['w_f']  # reference [-1,1] weights; physical ds = (elen/2)*wq
        ds = 0.5 * dg_e.elen[:, :, None] * wq[None, None, :]
        eta_face = (dg_e.Zm_d * dg_e.Zp_d) / dg_e.Zsum_d
        is_int = (dg_e.ftype_d == 0)
        is_fault = (dg_e.ftype_d == 2) | (dg_e.ftype_d == 3)
        is_bnd = (dg_e.ftype_d == 1)
        diss_int = -0.5 * float(np.sum(np.where(is_int[..., None], ds * eta_face * ((v_p - v_m) ** 2), 0.0)))
        diss_fault = -0.5 * float(np.sum(np.where(
            is_fault[..., None],
            ds * (eta_face * ((v_p - v_m) ** 2) + ((sn_p - sn_m) ** 2) / dg_e.Zsum_d),
            0.0,
        )))
        diss_bnd = -float(np.sum(np.where(is_bnd[..., None], ds * dg_e.Zm_d * (v_m ** 2), 0.0)))
        dE_theory = diss_int + diss_fault + diss_bnd
        rel_err = abs(dE_num - dE_theory) / max(abs(dE_theory), 1e-30)
        assert dE_num <= 0.0 and rel_err < 1e-13, f"Bimaterial energy identity failed: dE_num={dE_num}, dE_th={dE_theory}"
        energy_checks[f'N{N}'] = {
            'dE_dt_numerical': dE_num, 'dE_dt_theoretical': dE_theory, 'rel_error': rel_err
        }
        print(f"  [Energy Identity N={N}] dE/dt_num={dE_num:.8e}, dE/dt_theory={dE_theory:.8e}, rel_err={rel_err:.2e}")

    # 2. Discontinuous bimaterial equilibrium drift & near-critical barrier test (N=3, 5)
    out = {'Z_contrast_max': 2.5, 'energy_identity': energy_checks, 'degrees': {}}
    for N in (3, 5):
        q_s, D_s, res0, max_jump, max_bimat_jump = build_exact_bimaterial_wb_equilibrium(mesh_lts3, N, rho, mu)
        q_norm = float(np.max(np.abs(q_s)))
        print(f"  [Bimat Eq N={N}] ||q_s||_inf={q_norm:.3e}, max|[s_n]|={max_jump:.3e} (bimat face={max_bimat_jump:.3e}), res={res0:.2e}")

        tau0_sub = lambda xf: np.full_like(xf, 0.50)
        dg_gts_wb = TriDG2D(mesh_gts, N=N, flux='wb', rho=rho, mu=mu, eps=0.0, tau0_fn=tau0_sub)
        dg_lts2_wb = TriDG2D(mesh_lts2, N=N, flux='wb', rho=rho, mu=mu, eps=0.0, tau0_fn=tau0_sub)
        dg_lts3_wb = TriDG2D(mesh_lts3, N=N, flux='wb', rho=rho, mu=mu, eps=0.0, tau0_fn=tau0_sub)
        dg_lts3_up = TriDG2D(mesh_lts3, N=N, flux='upwind', rho=rho, mu=mu, eps=0.0, tau0_fn=tau0_sub)

        c_scan = [0.025, 0.05, 0.10, 0.20, 0.38]
        drift = {'wb_local_ck_gts': {}, 'fc_coupled_gts': {}, 'fc_coupled_lts2': {}, 'fc_coupled_lts4': {}}
        for C in c_scan:
            dt0 = dg_gts_wb.dt_min_of(C)
            q1, _ = dg_gts_wb.step_gts(q_s, D_s, dt0, pred='local_ck')
            drift['wb_local_ck_gts'][str(C)] = float(np.max(np.abs(q1 - q_s)) / q_norm)

            q2, _ = dg_gts_wb.step_gts(q_s, D_s, dt0, pred='fc_ader', fault_mode='coupled_gl')
            drift['fc_coupled_gts'][str(C)] = float(np.max(np.abs(q2 - q_s)) / q_norm)

            q3, _ = dg_lts2_wb.step_lts_macro(q_s, D_s, dt0, pred='fc_ader', fault_mode='coupled_gl')
            drift['fc_coupled_lts2'][str(C)] = float(np.max(np.abs(q3 - q_s)) / q_norm)

            q4, _ = dg_lts3_wb.step_lts_macro(q_s, D_s, dt0, pred='fc_ader', fault_mode='coupled_gl')
            drift['fc_coupled_lts4'][str(C)] = float(np.max(np.abs(q4 - q_s)) / q_norm)

        ratios_ck = [
            drift['wb_local_ck_gts'][str(c_scan[i + 1])] / drift['wb_local_ck_gts'][str(c_scan[i])]
            for i in range(3)
        ]

        # Near-critical bimaterial barrier test (delta = 1e-4) over 40 macrosteps
        tr = dg_lts3_wb._traces(q_s)
        eA, fA = dg_lts3_wb.fault_eA, dg_lts3_wb.fault_fA
        eB, fB = dg_lts3_wb.fault_eB, dg_lts3_wb.fault_fB
        sA = tr[2, eA, fA, ::-1]
        sB = tr[2, eB, fB]
        ZA = dg_lts3_wb.Z_elem[eA][:, None]
        ZB = dg_lts3_wb.Z_elem[eB][:, None]
        P_eq = 0.50 + (ZB * sA + ZA * sB) / (ZA + ZB)
        delta = 1.0e-4
        mus_crit = np.abs(P_eq) + delta

        def run_barrier(dg_inst, pred_m, fmode, C_val, n_steps):
            dg_inst.mus_d = mus_crit.copy()
            dt0 = dg_inst.dt_min_of(C_val)
            qw, Dw = q_s.copy(), D_s.copy()
            for _ in range(n_steps):
                qw, Dw = dg_inst.step_lts_macro(qw, Dw, dt0, pred=pred_m, fault_mode=fmode)
            return float(np.max(np.abs(Dw))), float(np.max(np.abs(qw - q_s)) / q_norm)

        slip_ck, drift_ck = run_barrier(dg_gts_wb, 'local_ck', 'frozen_fwd', 0.05, 40)
        slip_up, drift_up = run_barrier(dg_lts3_up, 'local_ck', 'frozen_fwd', 0.38, 40)
        slip_fc_gts, drift_fc_gts = run_barrier(dg_gts_wb, 'fc_ader', 'coupled_gl', 0.38, 40)
        slip_fc_lts2, drift_fc_lts2 = run_barrier(dg_lts2_wb, 'fc_ader', 'coupled_gl', 0.38, 40)
        slip_fc_lts4, drift_fc_lts4 = run_barrier(dg_lts3_wb, 'fc_ader', 'coupled_gl', 0.38, 40)

        assert slip_fc_gts == 0.0 and slip_fc_lts2 == 0.0 and slip_fc_lts4 == 0.0
        assert drift['fc_coupled_lts4']['0.38'] < 1e-13
        assert slip_up > 1e-4

        print(f"  [Bimat Barrier N={N}, delta=1e-4] wb+local_ck(C=0.05): slip={slip_ck:.2e}, ratios={[round(r, 2) for r in ratios_ck]}")
        print(f"                                   upwind+local_ck(LTS4): slip={slip_up:.2e}")
        print(f"                                   FC-WB-ADER-LTS(coupled_gl, C=0.38): GTS={slip_fc_gts:.1e}, LTS2={slip_fc_lts2:.1e}, LTS4={slip_fc_lts4:.1e}, 1-step drift={drift['fc_coupled_lts4']['0.38']:.2e}")

        out['degrees'][f'N{N}'] = {
            'N': N, 'K': int(mesh_lts3['K']),
            'res_wb': res0, 'max_interior_jump': max_jump, 'max_bimat_face_jump': max_bimat_jump,
            'one_step_drift': drift, 'local_ck_doubling_ratios': ratios_ck,
            'barrier_40steps_delta_1e4': {
                'wb_local_ck_gts_C005': {'max_slip': slip_ck, 'rel_drift': drift_ck},
                'upwind_local_ck_lts4_C038': {'max_slip': slip_up, 'rel_drift': drift_up},
                'fc_coupled_gts_C038': {'max_slip': slip_fc_gts, 'rel_drift': drift_fc_gts},
                'fc_coupled_lts2_C038': {'max_slip': slip_fc_lts2, 'rel_drift': drift_fc_lts2},
                'fc_coupled_lts4_C038': {'max_slip': slip_fc_lts4, 'rel_drift': drift_fc_lts4},
            },
        }
    return out


def run_part_c_rsf_universality():
    print("\n=== Gate G5 Part C: Rate-and-State Friction Universality (Aging & Slip Laws, 2:1 LTS Orders 4-6 + Spurious Afterslip) ===")
    mesh_lts2 = make_oblique_fault_lts2_mesh()
    results = {'convergence_lts2': {}, 'quasistatic_spurious_afterslip': {}}

    for law in ('rsf_aging', 'rsf_slip'):
        results['convergence_lts2'][law] = {}
        for N in (3, 4, 5):
            tau0_fn = lambda xf: 1.85 + 0.12 * np.cos(0.9 * xf)
            dg = TriDG2D(
                mesh_lts2, N=N, flux='wb', bc='rigid', rho=1.0, mu=1.0, eps=0.0,
                tau0_fn=tau0_fn, Dc=0.25, weakening_law=law,
                rsf_a=0.015, rsf_b=0.028, rsf_V0=1.0, rsf_f0=0.60, sigma_n0=2.0,
            )

            def init_fn(x, y):
                v0 = 0.05 * np.sin(1.1 * x + 0.7 * y)
                sx0 = 0.07 * np.cos(0.8 * x - 0.5 * y)
                sy0 = 0.05 * np.sin(0.6 * x) * np.cos(0.9 * y)
                return v0, sx0, sy0

            q0 = dg.project_function(init_fn)
            state0 = np.zeros((2, dg.n_fault, dg.Qf), dtype=np.float64)
            state0[0] = 0.02
            state0[1] = 0.72 + 0.03 * np.sin(0.8 * dg.xf_fault)

            n_macros_list = [4, 8, 16, 32]
            dt_cfl = dg.dt_min_of(0.32)
            T_end = min(n_macros_list[0] * (2.0 * dt_cfl), 0.12)

            # Independent machine-precision RK4 reference (cross-checked 1024 vs 2048 steps)
            q_h, s_h = q0.copy(), state0.copy()
            for _ in range(1024):
                q_h, s_h = dg.step_gts(q_h, s_h, T_end / 1024.0, pred='rk4')
            q_ref, s_ref = q0.copy(), state0.copy()
            for _ in range(2048):
                q_ref, s_ref = dg.step_gts(q_ref, s_ref, T_end / 2048.0, pred='rk4')
            ref_norm = float(np.linalg.norm(np.r_[q_ref.ravel(), s_ref.ravel()]))
            ref_rel_diff = float(np.linalg.norm(np.r_[(q_ref - q_h).ravel(), (s_ref - s_h).ravel()]) / ref_norm)
            assert ref_rel_diff < 5e-13, f"RSF RK4 ref diff too large: {ref_rel_diff}"

            entry = {'N': N, 'order_target': N + 1, 'T_end': T_end, 'ref_vs_rk4_half_diff': ref_rel_diff, 'modes': {}}
            for fmode in ('frozen_fwd', 'frozen_gl', 'coupled_gl'):
                errs_joint = []
                for nm in n_macros_list:
                    dt0 = T_end / (nm * (2 ** dg.max_level))
                    qw, sw = q0.copy(), state0.copy()
                    for _ in range(nm):
                        qw, sw = dg.step_lts_macro(qw, sw, dt0, pred='fc_ader', fault_mode=fmode)
                    ej = float(np.linalg.norm(np.r_[(qw - q_ref).ravel(), (sw - s_ref).ravel()]) / ref_norm)
                    errs_joint.append(ej)
                orders = [float(math.log2(errs_joint[i] / errs_joint[i + 1])) for i in range(len(errs_joint) - 1)]
                entry['modes'][fmode] = {
                    'errs_joint': errs_joint, 'orders_joint': orders, 'finest_order_joint': orders[-1]
                }
                print(
                    f"  [lts2_{law:9s} N={N}] {fmode:10s}: errs={[f'{e:.2e}' for e in errs_joint]} "
                    f"| orders={[round(o, 2) for o in orders]} (finest={orders[-1]:.2f})"
                )
            assert entry['modes']['frozen_fwd']['finest_order_joint'] < 1.15
            assert 1.85 < entry['modes']['frozen_gl']['finest_order_joint'] < 2.20
            assert entry['modes']['coupled_gl']['finest_order_joint'] > (N + 1) - 0.15
            results['convergence_lts2'][law][f'N{N}'] = entry

    # Quasi-static post-seismic RSF discontinuous-stress test on K=366 graded 1:2:4 unstructured fault mesh
    mesh_lts3 = make_graded_fault_tri_mesh(hf=2.5, Lx_half=15.0, Ly_half=16.0, XB=10.0, lts_levels=3)
    rho_h, mu_h = np.ones(mesh_lts3['K']), np.ones(mesh_lts3['K'])
    for N in (3, 5):
        # Reuse discontinuous WB static equilibrium q_s (||L_WB(q_s)|| < 1e-14, max|[s_n]| ~ 0.1)
        q_s0, _, res0, max_jump0, _ = build_exact_bimaterial_wb_equilibrium(mesh_lts3, N, rho_h, mu_h, require_bimat=False)
        q_s = 5.0 * q_s0  # ~10% sigma_n discontinuous static stress jump in ker(L_WB)
        q_norm = float(np.max(np.abs(q_s)))
        tau0_fn = lambda xf: np.full_like(xf, 0.55)
        dg_wb = TriDG2D(
            mesh_lts3, N=N, flux='wb', eps=0.0, tau0_fn=tau0_fn, Dc=0.10,
            weakening_law='rsf_aging', rsf_a=0.010, rsf_b=0.015, rsf_V0=1e-6, rsf_f0=0.45, sigma_n0=1.0,
        )
        dg_up = TriDG2D(
            mesh_lts3, N=N, flux='upwind', eps=0.0, tau0_fn=tau0_fn, Dc=0.10,
            weakening_law='rsf_aging', rsf_a=0.010, rsf_b=0.015, rsf_V0=1e-6, rsf_f0=0.45, sigma_n0=1.0,
        )
        tr = dg_wb._traces(q_s)
        eA, fA = dg_wb.fault_eA, dg_wb.fault_fA
        eB, fB = dg_wb.fault_eB, dg_wb.fault_fB
        P_eq = 0.55 + 0.5 * (tr[2, eA, fA, ::-1] + tr[2, eB, fB])
        # Locked interseismic / post-arrest RSF state psi >= f0 (non-stiff healing, background creep ~1e-9)
        state0 = np.zeros((2, dg_wb.n_fault, dg_wb.Qf), dtype=np.float64)
        state0[1] = np.maximum(np.abs(P_eq), 0.50) + 0.06
        dt0 = dg_wb.dt_min_of(0.38)
        n_macros = 40
        T_qs = n_macros * (4.0 * dt0)

        qw_wb, sw_wb = q_s.copy(), state0.copy()
        qw_up, sw_up = q_s.copy(), state0.copy()
        for _ in range(n_macros):
            qw_wb, sw_wb = dg_wb.step_lts_macro(qw_wb, sw_wb, dt0, pred='fc_ader', fault_mode='coupled_gl')
            qw_up, sw_up = dg_up.step_lts_macro(qw_up, sw_up, dt0, pred='local_ck', fault_mode='frozen_fwd')

        # Independent GTS RK4 physical-creep reference for the same WB operator
        q_ref, s_ref = q_s.copy(), state0.copy()
        n_rk = n_macros * 16
        for _ in range(n_rk):
            q_ref, s_ref = dg_wb.step_gts(q_ref, s_ref, T_qs / n_rk, pred='rk4')

        slip_phys = float(np.max(np.abs(s_ref[0])))
        slip_err_wb = float(np.max(np.abs(sw_wb[0] - s_ref[0])))
        slip_err_up = float(np.max(np.abs(sw_up[0] - s_ref[0])))
        dq_wb = float(np.max(np.abs(qw_wb - q_ref)) / q_norm)
        dq_up = float(np.max(np.abs(qw_up - q_ref)) / q_norm)
        slip_err_ratio = slip_err_up / max(slip_err_wb, 1e-30)
        stress_drift_ratio = dq_up / max(dq_wb, 1e-30)
        print(
            f"  [Quasi-Static RSF 1:2:4 LTS N={N}] phys_creep={slip_phys:.3e} | "
            f"slip_err: FC-WB={slip_err_wb:.2e} vs upwind={slip_err_up:.2e} ({slip_err_ratio:.1e}x) | "
            f"stress_err: FC-WB={dq_wb:.2e} vs upwind={dq_up:.2e} ({stress_drift_ratio:.1e}x)"
        )
        assert dq_wb < 1e-12 and dq_up > 1e-3 and slip_err_ratio > 1e5
        results['quasistatic_spurious_afterslip'][f'N{N}'] = {
            'max_interior_jump': float(5.0 * max_jump0),
            'physical_creep_ref': slip_phys,
            'max_slip_err_fc_wb_lts4': slip_err_wb,
            'max_slip_err_upwind_lts4': slip_err_up,
            'slip_error_suppression_ratio': slip_err_ratio,
            'rel_stress_err_fc_wb_lts4': dq_wb,
            'rel_stress_err_upwind_lts4': dq_up,
            'stress_error_suppression_ratio': stress_drift_ratio,
        }
    return results


def main():
    t0 = time.time()
    part_a = run_part_a_active_weakening()
    part_b = run_part_b_bimaterial_wb()
    part_c = run_part_c_rsf_universality()
    payload = {
        'gate': 'G5_coupled_gl_bimaterial_and_rsf_2d',
        'elapsed_s': time.time() - t0,
        'part_a_active_weakening': part_a,
        'part_b_bimaterial_wb': part_b,
        'part_c_rsf_universality': part_c,
    }
    out_path = os.path.join(OUT_DIR, 'g5_coupled_gl_and_bimaterial.json')
    with open(out_path, 'w') as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved Gate G5 JSON to {out_path} ({payload['elapsed_s']:.1f} s)")


if __name__ == '__main__':
    main()
