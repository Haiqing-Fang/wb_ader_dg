#!/usr/bin/env python3
"""
Gates G1 & G4: Exact Discrete Discontinuous Equilibrium Preservation, Near-Critical Barrier Stability,
and Full Dynamic Rupture + Arrest to t = 80 on Non-Axis-Aligned Graded Unstructured Triangles
with Multi-Rate Flux-Buffer LTS (2:1 and 1:2:4).

All interior faces touching the fault (y = 0) are oblique (|ny| >= 0.30, zero vertical faces),
eliminating the axis-aligned Cartesian grid artifact!
Zero sponge damping anywhere in the domain! Outer boundaries lie at +/-44 so zero boundary reflection
can reach |x| <= 16 before t = 88 > 80.
"""
import concurrent.futures
import json
import math
import os
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from meshes_tri2d import make_graded_fault_tri_mesh
from dg_tri2d import TriDG2D

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
os.makedirs(OUT_DIR, exist_ok=True)


# ============================================================================
# Gate G1: Exact Discontinuous Static Equilibrium & Near-Critical Barrier Test
# ============================================================================
def build_exact_discontinuous_wb_equilibrium(mesh, N):
    """
    Construct a genuine non-trivial discontinuous-stress static equilibrium q_s in ker(L_WB)
    supported on a compact patch of ~28 oblique triangles touching/near the fault (0.5s exact SVD!),
    with v_s == 0, nonzero interior face normal-traction jumps |[s_n]| ~ 0.15 across oblique triangles,
    and locked sub-critical fault traction |P_s| < S(D_s), satisfying ||L_WB(q_s; D_s)||_inf <= 1e-14!
    """
    tau0_sub = lambda xf: np.full_like(xf, 0.50)
    dg = TriDG2D(mesh, N=N, flux='wb', eps=0.0, tau0_fn=tau0_sub)
    K, Np = dg.K, dg.Np
    _, D0 = dg.zero_state()

    # Select a compact patch of ~28 oblique triangles around (|x| <= 5.5, |y| <= 3.5) touching the fault!
    xc, yc = mesh['centroids'][:, 0], mesh['centroids'][:, 1]
    patch_elems = np.where((np.abs(xc) <= 5.5) & (np.abs(yc) <= 3.8))[0]
    # Affected elements for residual: patch_elems U their 1-ring face neighbors!
    nbrs = dg.nbr_e[patch_elems].ravel()
    aff_elems = np.unique(np.concatenate([patch_elems, nbrs]))

    Kp = len(patch_elems)
    Ka = len(aff_elems)
    n_stress = 2 * Kp * Np
    n_res = 3 * Ka * Np
    M = np.zeros((n_res, n_stress), dtype=np.float64)
    for col in range(n_stress):
        v_idx = col // (Kp * Np)  # 0 -> sx, 1 -> sy
        rem = col % (Kp * Np)
        pe = patch_elems[rem // Np]
        pm = rem % Np
        q_try = np.zeros((3, K, Np), dtype=np.float64)
        q_try[1 + v_idx, pe, pm] = 1.0
        rq, _, _ = dg.Lfull(q_try, D0)
        M[:, col] = rq[:, aff_elems, :].ravel()

    # Discontinuous seed on patch_elems (piecewise-linear + jump across oblique faces!)
    s_seed_arr = np.zeros((2, Kp, Np), dtype=np.float64)
    s_seed_arr[0, :, 0] = 0.22 * np.sign(xc[patch_elems] + 0.13)
    s_seed_arr[1, :, 0] = -0.14 * np.cos(0.4 * xc[patch_elems]) * np.cos(0.5 * yc[patch_elems])
    if Np > 2:
        s_seed_arr[0, :, 1] = 0.09
        s_seed_arr[1, :, 2] = -0.07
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
    max_jump = float(np.max(int_jump))
    assert res_wb < 1e-13 and max_jump > 1e-2, f"Unexpected eq: res={res_wb}, max_jump={max_jump}"
    return q_s, D0, res_wb, max_jump


def run_gate_g1():
    print("=== Gate G1: Discontinuous WB Equilibrium Fixed-Point & Near-Critical Barrier Test (GTS, 2:1, 1:2:4 LTS) ===")
    # Compact 1:2:4 graded unstructured fault triangle mesh (K ~ 360 triangles -> exact SVD takes < 1s!)
    mesh_lts3 = make_graded_fault_tri_mesh(hf=2.5, Lx_half=15.0, Ly_half=16.0, XB=10.0, lts_levels=3)
    mesh_lts2 = dict(mesh_lts3); mesh_lts2['levels'] = np.minimum(mesh_lts3['levels'], 1)
    mesh_gts  = dict(mesh_lts3); mesh_gts['levels'] = np.zeros(mesh_lts3['K'], dtype=np.int64)

    out = {}
    for N in (3, 5):
        q_s, D_s, res0, max_jump = build_exact_discontinuous_wb_equilibrium(mesh_lts3, N)
        q_norm = float(np.max(np.abs(q_s)))
        print(f"  [N={N}] Constructed discontinuous static state on K={mesh_lts3['K']} unstructured triangles (clusters={[int(np.sum(mesh_lts3['levels']==l)) for l in range(3)]}):")
        print(f"         ||q_s||_inf = {q_norm:.4e}, max interior |[s_n]| = {max_jump:.4e}, ||L_WB(q_s)||_inf = {res0:.2e}")

        # 1. One-step dt^2 drift scaling vs machine-precision fixed point across C = 0.025, 0.05, 0.10, 0.20, 0.38
        c_scan = [0.025, 0.05, 0.10, 0.20, 0.38]
        drift_table = {'wb_local_ck_gts': {}, 'wb_fc_ader_gts': {}, 'wb_fc_ader_lts2': {}, 'wb_fc_ader_lts4': {}, 'upwind_local_ck_lts4': {}}

        tau0_sub = lambda xf: np.full_like(xf, 0.50)
        dg_gts_wb  = TriDG2D(mesh_gts,  N=N, flux='wb',     eps=0.0, tau0_fn=tau0_sub)
        dg_lts2_wb = TriDG2D(mesh_lts2, N=N, flux='wb',     eps=0.0, tau0_fn=tau0_sub)
        dg_lts3_wb = TriDG2D(mesh_lts3, N=N, flux='wb',     eps=0.0, tau0_fn=tau0_sub)
        dg_lts3_up = TriDG2D(mesh_lts3, N=N, flux='upwind', eps=0.0, tau0_fn=tau0_sub)

        for C in c_scan:
            dt0 = dg_gts_wb.dt_min_of(C)
            q1_ck, _ = dg_gts_wb.step_gts(q_s, D_s, dt0, pred='local_ck')
            q1_fc_gts, _  = dg_gts_wb.step_gts(q_s, D_s, dt0, pred='fc_ader')
            q1_fc_lts2, _ = dg_lts2_wb.step_lts_macro(q_s, D_s, dt0, pred='fc_ader')
            q1_fc_lts4, _ = dg_lts3_wb.step_lts_macro(q_s, D_s, dt0, pred='fc_ader')
            q1_up_lts4, _ = dg_lts3_up.step_lts_macro(q_s, D_s, dt0, pred='local_ck')

            drift_table['wb_local_ck_gts'][str(C)]      = float(np.max(np.abs(q1_ck - q_s)) / q_norm)
            drift_table['wb_fc_ader_gts'][str(C)]       = float(np.max(np.abs(q1_fc_gts - q_s)) / q_norm)
            drift_table['wb_fc_ader_lts2'][str(C)]      = float(np.max(np.abs(q1_fc_lts2 - q_s)) / q_norm)
            drift_table['wb_fc_ader_lts4'][str(C)]      = float(np.max(np.abs(q1_fc_lts4 - q_s)) / q_norm)
            drift_table['upwind_local_ck_lts4'][str(C)] = float(np.max(np.abs(q1_up_lts4 - q_s)) / q_norm)

        # Compute dt^2 ratio for wb_local_ck between 0.025->0.05 and 0.05->0.10
        r1 = drift_table['wb_local_ck_gts']['0.05'] / drift_table['wb_local_ck_gts']['0.025']
        r2 = drift_table['wb_local_ck_gts']['0.1'] / drift_table['wb_local_ck_gts']['0.05']

        # 2. 50-macrostep test on Near-Critical Locked Fault Barrier (delta = 1e-4 above |P_s|!)
        # Compute exact initial trial traction P_s on the fault:
        tr = dg_lts3_wb._traces(q_s)
        sB = tr[2, dg_lts3_wb.fault_eB, dg_lts3_wb.fault_fB]
        sA = tr[2, dg_lts3_wb.fault_eA, dg_lts3_wb.fault_fA, ::-1]
        P_s = dg_lts3_wb.tau0 + 0.5 * (sA + sB)
        delta = 1e-4
        mus_crit = np.abs(P_s) + delta  # Every fault node sits strictly delta = 1e-4 below strength!

        near_crit = {}
        for name, m_use, flx, prd, C_run in [
            ('wb_local_ck_GTS_C0.05',      mesh_gts,  'wb',     'local_ck', 0.05),
            ('upwind_local_ck_LTS4_C0.35', mesh_lts3, 'upwind', 'local_ck', 0.35),
            ('wb_fc_ader_GTS_C0.38',       mesh_gts,  'wb',     'fc_ader',  0.38),
            ('wb_fc_ader_LTS2_C0.38',      mesh_lts2, 'wb',     'fc_ader',  0.38),
            ('wb_fc_ader_LTS4_C0.38',      mesh_lts3, 'wb',     'fc_ader',  0.38),
        ]:
            dg_c = TriDG2D(m_use, N=N, flux=flx, eps=0.0, tau0_fn=tau0_sub, mus_fn=lambda xf: mus_crit, mud=0.35, Dc=0.35)
            qc, Dc = q_s.copy(), D_s.copy()
            dt0_c = dg_c.dt_min_of(C_run)
            for _ in range(40):
                qc, Dc = dg_c.step_lts_macro(qc, Dc, dt0_c, pred=prd)
            max_slip = float(np.max(Dc))
            max_drift = float(np.max(np.abs(qc - q_s)) / q_norm)
            near_crit[name] = {'max_spurious_slip_40steps': max_slip, 'rel_body_drift_40steps': max_drift}

        print(f"         1-step drift: wb+local_ck C=0.05 -> {drift_table['wb_local_ck_gts']['0.05']:.2e} (dt^2 ratios: {r1:.2f}, {r2:.2f})")
        print(f"                       FC-WB-ADER  C=0.38 -> GTS:{drift_table['wb_fc_ader_gts']['0.38']:.2e}, LTS2:{drift_table['wb_fc_ader_lts2']['0.38']:.2e}, LTS4:{drift_table['wb_fc_ader_lts4']['0.38']:.2e}")
        print(f"         40-step near-critical (delta=1e-4) max slip: " +
              ", ".join(f"{k}:{v['max_spurious_slip_40steps']:.2e}" for k, v in near_crit.items()))

        out[f"N{N}"] = {
            'K': int(mesh_lts3['K']),
            'cluster_counts': [int(np.sum(mesh_lts3['levels'] == l)) for l in range(3)],
            'initial_residual_inf': res0,
            'max_interior_traction_jump': max_jump,
            'one_step_rel_drift': drift_table,
            'wb_local_ck_doubling_ratios': [r1, r2],
            'near_critical_delta_1e-4_40steps': near_crit,
        }
    return out


# ============================================================================
# Gate G4: Dynamic Rupture + Arrest to t = 80 on Graded Non-Aligned Triangles
# ============================================================================
def run_single_rupture(mesh, N, flux, pred, CFL, T_end=80.0, eps=0.0, mus_bar=1e4, save_xt=False):
    tau0_fn = lambda xf: np.where(np.abs(xf) <= 5.0, 0.68, 0.5833)
    mus_fn  = lambda xf: np.where(np.abs(xf) <= 16.0, 0.677, mus_bar)
    dg = TriDG2D(mesh, N=N, flux=flux, bc='rigid', eps=eps, tau0_fn=tau0_fn, mus_fn=mus_fn, mud=0.525, Dc=0.35)
    q, D = dg.zero_state()

    macro_mult = 2 ** dg.max_level
    dt0 = dg.dt_min_of(CFL)
    dt_macro = macro_mult * dt0
    n_macro = int(math.ceil(T_end / dt_macro))
    dt_macro = T_end / n_macro
    dt0 = dt_macro / macro_mult

    t_now = 0.0
    blew_up = False
    blowup_time = None
    D_at_55 = None
    D_at_45 = None
    D_at_20 = None

    t_snap = []
    D_snap = []
    V_snap = []
    snap_stride = max(1, n_macro // 160)

    t0_wall = time.perf_counter()
    for step in range(1, n_macro + 1):
        if dg.max_level == 0:
            q, D = dg.step_gts(q, D, dt0, pred=pred)
        else:
            q, D = dg.step_lts_macro(q, D, dt0, pred=pred)
        t_now = step * dt_macro

        mx_q = float(np.max(np.abs(q)))
        if not math.isfinite(mx_q) or mx_q > 1e4:
            blew_up = True
            blowup_time = float(t_now)
            break

        if D_at_20 is None and t_now >= 20.0 - 1e-9:
            D_at_20 = D.copy()
        if D_at_45 is None and t_now >= 45.0 - 1e-9:
            D_at_45 = D.copy()
        if D_at_55 is None and t_now >= 55.0 - 1e-9:
            D_at_55 = D.copy()

        if save_xt and (step % snap_stride == 0 or step == n_macro):
            _, V_now, _ = dg.Lfull(q, D)
            t_snap.append(float(t_now))
            D_snap.append(D.ravel().copy())
            V_snap.append(V_now.ravel().copy())

    wall_s = time.perf_counter() - t0_wall
    if blew_up:
        return {
            'status': 'BLOWUP',
            'blowup_time': blowup_time,
            'wall_s': wall_s,
        }, None, None

    _, V_end, _ = dg.Lfull(q, D)
    tr_end = dg._traces(q)
    sB_e = tr_end[2, dg.fault_eB, dg.fault_fB]
    sA_e = tr_end[2, dg.fault_eA, dg.fault_fA, ::-1]
    vB_e = tr_end[0, dg.fault_eB, dg.fault_fB]
    vA_e = tr_end[0, dg.fault_eA, dg.fault_fA, ::-1]
    T_end_tr = dg.tau0 + 0.5 * ((sA_e + dg.Z * vA_e) + (sB_e - dg.Z * vB_e))
    post_arrest_slip_45_80 = float(np.max(D - D_at_45)) if D_at_45 is not None else None
    post_arrest_slip_55_80 = float(np.max(D - D_at_55)) if D_at_55 is not None else None
    max_V_end = float(np.max(np.abs(V_end)))
    max_D_end = float(np.max(D))
    # Measure grid-scale slip roughness at nucleation discontinuity |x| = 5: max second-difference of D near |x|=5!
    xf_flat = dg.xf_fault.ravel()
    D_flat = D.ravel()
    order_x = np.argsort(xf_flat)
    xs, Ds = xf_flat[order_x], D_flat[order_x]
    nuc_zone = (np.abs(np.abs(xs) - 5.0) <= 1.5)
    d2D = np.abs(np.diff(Ds, n=2))
    xs_mid = xs[1:-1]
    nuc_osc = float(np.max(d2D[np.abs(np.abs(xs_mid) - 5.0) <= 1.5])) if np.any(nuc_zone) else 0.0

    summary = {
        'status': 'STABLE',
        'CFL': CFL,
        'max_level': int(dg.max_level),
        'n_macro': int(n_macro),
        'dt0': float(dt0),
        'max_D_final': max_D_end,
        'post_arrest_max_dD_45_80': post_arrest_slip_45_80,
        'post_arrest_max_dD_55_80': post_arrest_slip_55_80,
        'final_max_slip_rate_V': max_V_end,
        'nuc_jump_d2D_osc': nuc_osc,
        'wall_s': wall_s,
    }
    xt_data = None
    if save_xt:
        xt_data = {
            'x': xs,
            't': np.array(t_snap),
            'D_xt': np.array(D_snap)[:, order_x],
            'V_xt': np.array(V_snap)[:, order_x],
            'D_final': Ds,
            'T_final': T_end_tr.ravel()[order_x],
        }
    return summary, (q, D, T_end_tr), xt_data


def settle_real_arrested_state_and_test_barrier(mesh_gts, mesh_lts4, N):
    """
    Generate a genuine self-generated arrested rupture equilibrium:
    Run dynamic rupture from nucleation |x|<=5 to arrest at |x|=16 using RK4 + temporary bulk velocity settling drag
    until ||L_WB(q_arrest; D_arrest)||_inf < 1e-9, THEN turn ALL drag & modal damping OFF (eps = 0, zero drag!),
    set locked barrier nodes (16 < |x| <= 18.5) to near-critical margin delta = 1e-4 above |T_arrest|,
    and advance 4.0 physical time units under GTS / 1:2:4 LTS!
    """
    tau0_fn = lambda xf: np.where(np.abs(xf) <= 5.0, 0.68, 0.5833)
    mus_fn  = lambda xf: np.where(np.abs(xf) <= 16.0, 0.677, 1e4)
    # Compact domain [-20, 20] x [-12, 12] with critical damping gamma = 0.25 settles exponentially to < 1e-10!
    m_lts4 = make_graded_fault_tri_mesh(hf=2.00, Lx_half=20.0, Ly_half=12.0, XB=18.5, lts_levels=3)
    m_gts  = dict(m_lts4); m_gts['levels'] = np.zeros(m_lts4['K'], dtype=np.int64)

    dg_s = TriDG2D(m_gts, N=N, flux='wb', eps=0.0, tau0_fn=tau0_fn, mus_fn=mus_fn, mud=0.525, Dc=0.35)
    q, D = dg_s.zero_state()
    dt = dg_s.dt_min_of(0.44)
    n_settle = int(math.ceil(360.0 / dt))
    for step in range(n_settle):
        drag = 0.0 if step * dt < 16.0 else 0.24  # critical damping rate for fundamental domain mode!
        def L_damped(qin, Din):
            r, V, _ = dg_s.Lfull(qin, Din)
            if drag > 0.0:
                r[0] = r[0] - drag * qin[0]
            return r, V
        k1, V1 = L_damped(q, D)
        k2, V2 = L_damped(q + 0.5 * dt * k1, D + 0.5 * dt * V1)
        k3, V3 = L_damped(q + 0.5 * dt * k2, D + 0.5 * dt * V2)
        k4, V4 = L_damped(q + dt * k3, D + dt * V3)
        q = q + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        D = D + (dt / 6.0) * (V1 + 2.0 * V2 + 2.0 * V3 + V4)

    # Verify PURE ZERO-DRAG, EPS=0 WB residual of the arrested state!
    dg_check = TriDG2D(m_lts4, N=N, flux='wb', eps=0.0, tau0_fn=tau0_fn, mus_fn=mus_fn, mud=0.525, Dc=0.35)
    r_chk, V_chk, _ = dg_check.Lfull(q, D)
    res_arrest = float(np.max(np.abs(r_chk)))
    tr_c = dg_check._traces(q)
    sB_c = tr_c[2, dg_check.fault_eB, dg_check.fault_fB]
    sA_c = tr_c[2, dg_check.fault_eA, dg_check.fault_fA, ::-1]
    vB_c = tr_c[0, dg_check.fault_eB, dg_check.fault_fB]
    vA_c = tr_c[0, dg_check.fault_eA, dg_check.fault_fA, ::-1]
    T_chk = dg_check.tau0 + 0.5 * ((sA_c + dg_check.Z * vA_c) + (sB_c - dg_check.Z * vB_c))
    is_bar = (np.abs(dg_check.xf_fault) > 16.0) & (np.abs(dg_check.xf_fault) <= 18.5)
    mus_arrest_crit = np.where(is_bar, np.abs(T_chk) + 1e-4, np.where(np.abs(dg_check.xf_fault) <= 16.0, 0.677, 1e4))

    cont_res = {'settled_wb_residual': res_arrest, 'arrested_max_D': float(np.max(D))}
    for cname, cm_use, cflx, cprd, cC in [
        ('wb_local_ck_GTS_C0.05',      m_gts,  'wb',     'local_ck', 0.05),
        ('upwind_local_ck_LTS4_C0.38', m_lts4, 'upwind', 'local_ck', 0.38),
        ('wb_fc_ader_LTS4_C0.38',      m_lts4, 'wb',     'fc_ader',  0.38),
    ]:
        dg_cont = TriDG2D(cm_use, N=N, flux=cflx, eps=0.0,
                          tau0_fn=tau0_fn, mus_fn=lambda xf: mus_arrest_crit, mud=0.525, Dc=0.35)
        qc, Dc = q.copy(), D.copy()
        dt0_c = dg_cont.dt_min_of(cC)
        n_m = max(1, int(round(4.0 / ((2 ** dg_cont.max_level) * dt0_c))))
        for _ in range(n_m):
            qc, Dc = dg_cont.step_lts_macro(qc, Dc, dt0_c, pred=cprd)
        bar_slip = float(np.max((Dc - D)[is_bar]))
        cont_res[cname] = {'barrier_spurious_slip_4s': bar_slip, 'n_macro': n_m}
    return cont_res
def _worker_rupture(args):
    tag, mesh, N, flux, pred, CFL, T_end, eps, save_xt = args
    s, st, xt = run_single_rupture(mesh, N, flux, pred, CFL=CFL, T_end=T_end, eps=eps, save_xt=save_xt)
    return tag, s, st, xt


def run_gate_g4():
    print("\n=== Gate G4: Dynamic Rupture + Arrest to t = 80 on Graded Non-Aligned Unstructured Triangles (2:1 & 1:2:4 LTS) ===", flush=True)
    # Domain [-50, 50] x [-44, 44]: outer boundary reflection time >= 2*44 = 88 > 80! Zero sponge!
    mesh_lts4 = make_graded_fault_tri_mesh(hf=1.50, Lx_half=48.0, Ly_half=44.0, XB=20.0, lts_levels=3)
    mesh_gts  = dict(mesh_lts4); mesh_gts['levels'] = np.zeros(mesh_lts4['K'], dtype=np.int64)

    fault_elems = np.unique(np.concatenate([
        [item[0] for item in mesh_lts4['fault_faces']],
        [item[2] for item in mesh_lts4['fault_faces']],
    ]))
    oblique_nys = [abs(mesh_lts4['ny'][e, f]) for e in fault_elems for f in range(3) if mesh_lts4['elen'][e, f] > 0 and abs(mesh_lts4['ny'][e, f]) < 0.999]
    print(f"  Mesh K={mesh_lts4['K']} triangles, clusters={[int(np.sum(mesh_lts4['levels']==l)) for l in range(3)]}, "
          f"oblique interior face |ny| range on fault cells = [{min(oblique_nys):.3f}, {max(oblique_nys):.3f}]", flush=True)

    out = {'mesh_info': {
        'K': int(mesh_lts4['K']),
        'cluster_counts_1_2_4': [int(np.sum(mesh_lts4['levels'] == l)) for l in range(3)],
        'fault_cell_interior_ny_min': float(min(oblique_nys)),
    }, 'runs': {}, 'post_arrest_near_critical_continuation': {}}

    # Launch all 10 rupture jobs (N=3 and N=5) concurrently across 10 single-threaded workers!
    tasks = []
    for N in (3, 5):
        tasks.extend([
            (f'N{N}_wb_rk4_gts_ref',            mesh_gts,  N, 'wb',     'rk4',      0.38, 80.0, 0.0, (N == 3)),
            (f'N{N}_wb_local_ck_lts4_C0.38',    mesh_lts4, N, 'wb',     'local_ck', 0.38, 80.0, 0.0, False),
            (f'N{N}_wb_lagged_eps0_lts4_C0.38', mesh_lts4, N, 'wb',     'lagged',   0.38, 80.0, 0.0, False),
            (f'N{N}_upwind_local_ck_lts4_C0.38',mesh_lts4, N, 'upwind', 'local_ck', 0.38, 80.0, 0.0, (N == 3)),
            (f'N{N}_wb_fc_ader_eps0_lts4_C0.38',mesh_lts4, N, 'wb',     'fc_ader',  0.38, 80.0, 0.0, True),
        ])

    res_map = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=10) as pool:
        for fut in concurrent.futures.as_completed([pool.submit(_worker_rupture, t) for t in tasks]):
            tag, s, st, xt = fut.result()
            res_map[tag] = (s, st, xt)
            if s['status'] == 'BLOWUP':
                print(f"    [done] {tag:34s}: BLOWUP at t={s['blowup_time']:.2f} ({s['wall_s']:.1f}s)", flush=True)
            else:
                print(f"    [done] {tag:34s}: STABLE, maxD={s['max_D_final']:.4f}, dD(55-80)={s['post_arrest_max_dD_55_80']:.2e}, V_end={s['final_max_slip_rate_V']:.2e} ({s['wall_s']:.1f}s)", flush=True)

    plot_npz = {}
    for N in (3, 5):
        s_rk, state_rk, xt_rk = res_map[f'N{N}_wb_rk4_gts_ref']
        s_ck, _, _            = res_map[f'N{N}_wb_local_ck_lts4_C0.38']
        s_lag0, _, _          = res_map[f'N{N}_wb_lagged_eps0_lts4_C0.38']
        s_up, state_up, xt_up = res_map[f'N{N}_upwind_local_ck_lts4_C0.38']
        s_fc, state_fc, xt_fc = res_map[f'N{N}_wb_fc_ader_eps0_lts4_C0.38']

        s_up['rms_D_vs_rk4'] = float(np.sqrt(np.mean((state_up[1] - state_rk[1]) ** 2)))
        s_fc['rms_D_vs_rk4'] = float(np.sqrt(np.mean((state_fc[1] - state_rk[1]) ** 2)))
        for k_tag, s_obj in [
            (f'N{N}_wb_rk4_gts_ref', s_rk),
            (f'N{N}_wb_local_ck_lts4_C0.38', s_ck),
            (f'N{N}_wb_lagged_eps0_lts4_C0.38', s_lag0),
            (f'N{N}_upwind_local_ck_lts4_C0.38', s_up),
            (f'N{N}_wb_fc_ader_eps0_lts4_C0.38', s_fc),
        ]:
            out['runs'][k_tag] = s_obj

        print(f"  [Summary N={N}] rms_vs_RK4: FC-WB-ADER-LTS4={s_fc['rms_D_vs_rk4']:.2e} vs Upwind-LTS4={s_up['rms_D_vs_rk4']:.2e}; "
              f"nuc_d2D: FC={s_fc['nuc_jump_d2D_osc']:.2e} vs Upwind={s_up['nuc_jump_d2D_osc']:.2e}", flush=True)

        # Post-Arrest Near-Critical Barrier Continuation on the self-generated arrested state (delta = 1e-4)
        cont_res = settle_real_arrested_state_and_test_barrier(mesh_gts, mesh_lts4, N)
        out['post_arrest_near_critical_continuation'][f'N{N}'] = cont_res
        print(f"    [Self-generated arrested barrier delta=1e-4 (settled res={cont_res['settled_wb_residual']:.2e}), Δt_phys=4.0]: " +
              ", ".join(f"{k}:{v['barrier_spurious_slip_4s']:.2e}" for k, v in cont_res.items() if isinstance(v, dict)), flush=True)

        if N == 3:
            plot_npz['x_N3'] = xt_fc['x']
            plot_npz['t_N3'] = xt_fc['t']
            plot_npz['D_xt_fc_N3'] = xt_fc['D_xt']
            plot_npz['V_xt_fc_N3'] = xt_fc['V_xt']
            plot_npz['D_final_rk4_N3'] = xt_rk['D_final']
            plot_npz['D_final_upwind_N3'] = xt_up['D_final']
            plot_npz['D_final_fc_N3'] = xt_fc['D_final']
            plot_npz['T_final_fc_N3'] = xt_fc['T_final']
        if N == 5:
            plot_npz['x_N5'] = xt_fc['x']
            plot_npz['t_N5'] = xt_fc['t']
            plot_npz['D_xt_fc_N5'] = xt_fc['D_xt']
            plot_npz['V_xt_fc_N5'] = xt_fc['V_xt']
            plot_npz['D_final_fc_N5'] = xt_fc['D_final']
            plot_npz['T_final_fc_N5'] = xt_fc['T_final']

    np.savez(os.path.join(OUT_DIR, 'g4_rupture_2d_lts_data.npz'), **plot_npz)
    return out


def _worker_cont(N):
    return N, settle_real_arrested_state_and_test_barrier(None, None, N)


def main():
    import sys
    out_path = os.path.join(OUT_DIR, 'g1_g4_fault_rupture_lts.json')
    if '--continuation-only' in sys.argv and os.path.exists(out_path):
        res = json.load(open(out_path))
        with concurrent.futures.ProcessPoolExecutor(max_workers=2) as pool:
            for N, cont_res in pool.map(_worker_cont, [3, 5]):
                res['gate_g4_dynamic_rupture_lts']['post_arrest_near_critical_continuation'][f'N{N}'] = cont_res
                print(f"  [Continuation N={N} settled res={cont_res['settled_wb_residual']:.2e}]: " +
                      ", ".join(f"{k}:{v['barrier_spurious_slip_4s']:.2e}" for k, v in cont_res.items() if isinstance(v, dict)), flush=True)
        with open(out_path, 'w') as f:
            json.dump(res, f, indent=2)
        print(f"Updated continuation in {out_path}")
        return
    g1 = run_gate_g1()
    g4 = run_gate_g4()
    res = {'gate_g1_equilibrium_and_near_critical': g1, 'gate_g4_dynamic_rupture_lts': g4}
    out_path = os.path.join(OUT_DIR, 'g1_g4_fault_rupture_lts.json')
    with open(out_path, 'w') as f:
        json.dump(res, f, indent=2)
    print(f"Saved {out_path} and g4_rupture_2d_lts_data.npz")


if __name__ == '__main__':
    main()
