#!/usr/bin/env python3
"""
Self-contained complete end-to-end Rate-and-State Friction (Dieterich-Ruina Aging Law)
earthquake dynamic rupture -> spontaneous barrier arrest -> post-seismic afterslip demo
under 1:2:4 multi-rate unstructured triangular LTS (N=3, Order 4, eps=0).

Compares:
  1. wb + local_ck (1:2:4 LTS)          -> blows up during dynamic rupture
  2. upwind + local_ck (1:2:4 LTS)      -> smooths static stress jump q_s in ker(L_WB),
                                           inflating post-arrest RSF afterslip & barrier creep
  3. FC-WB-ADER-LTS (coupled_gl, eps=0) -> cleanly reproduces nucleation, bilateral dynamic
                                           rupture, barrier arrest, and physical afterslip
                                           matching an independent GTS WB-RK4 reference.
"""
import json
import math
import os
import sys
import time
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from dg_tri2d import TriDG2D
from run_g5_coupled_gl_and_bimaterial import (
    make_graded_fault_tri_mesh,
    build_exact_bimaterial_wb_equilibrium,
)

RESULTS_DIR = os.path.join(HERE, "results")
FIG_DIR = os.path.abspath(os.path.join(HERE, "..", "..", "figures", "paper2_fc_wb_ader_lts"))


def main():
    t0 = time.time()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)
    print("=== Complete End-to-End 2D Rate-and-State Friction Dynamic Rupture-to-Afterslip Demo (1:2:4 LTS) ===")

    # Graded non-aligned unstructured triangular mesh with 3 LTS clusters (1:2:4)
    mesh = make_graded_fault_tri_mesh(hf=1.6, Lx_half=18.0, Ly_half=16.0, XB=10.0, lts_levels=3)
    N = 3
    K = mesh["K"]
    rho_h = np.ones(K, dtype=np.float64)
    mu_h = np.ones(K, dtype=np.float64)
    lv_counts = [int(np.sum(mesh["levels"] == l)) for l in range(3)]
    print(f"Mesh: K={K} non-aligned triangles, 1:2:4 LTS cluster counts={lv_counts}, N={N} (Order {N+1})")

    # Build an exact discontinuous static stress field q_s in ker(L_WB) (||L_WB(q_s)|| < 1e-14)
    q_s0, _, res0, max_jump0, _ = build_exact_bimaterial_wb_equilibrium(
        mesh, N, rho_h, mu_h, require_bimat=False
    )
    q_s = 0.35 * q_s0  # clean discontinuous static stress heterogeneity in ker(L_WB)
    print(f"Discontinuous WB static background stress: ||q_s||_inf={np.max(np.abs(q_s)):.3e}, max|[s_n]|={0.35*max_jump0:.3e}, res_WB={res0:.2e}")

    # Bilateral Rate-and-State Friction earthquake rupture -> barrier arrest -> logarithmic afterslip:
    #   - Central nucleation zone (|x| <= 1.8): tau0 = 0.78, psi0 = 0.62 -> vigorous spontaneous nucleation
    #   - Seismogenic zone (1.8 < |x| <= 6.8):  tau0 = 0.68, psi0 = 0.66 -> strong bilateral dynamic propagation
    #   - Arrest barriers (|x| > 6.8):          tau0 = 0.38, psi0 = 0.80 -> spontaneous dynamic arrest inside |x| < 9
    def tau0_fn(xf):
        ax = np.abs(xf)
        nuc = 0.10 * np.exp(-((ax / 1.8) ** 4))
        base = 0.38 + 0.30 * 0.5 * (1.0 - np.tanh((ax - 6.8) / 0.6))
        return base + nuc

    def make_psi0(xf):
        ax = np.abs(xf)
        psi_bar = 0.80 - 0.14 * 0.5 * (1.0 - np.tanh((ax - 6.8) / 0.6))
        psi_nuc = -0.04 * np.exp(-((ax / 1.8) ** 4))
        return psi_bar + psi_nuc

    rsf_kw = dict(
        Dc=0.05,
        weakening_law="rsf_aging",
        rsf_a=0.012,
        rsf_b=0.024,
        rsf_V0=1.0e-4,
        rsf_f0=0.60,
        sigma_n0=1.0,
        bc="absorbing",
        eps=0.0,
        tau0_fn=tau0_fn,
    )
    dg_wb = TriDG2D(mesh, N=N, flux="wb", **rsf_kw)
    dg_up = TriDG2D(mesh, N=N, flux="upwind", **rsf_kw)

    state0 = np.zeros((2, dg_wb.n_fault, dg_wb.Qf), dtype=np.float64)
    state0[1] = make_psi0(dg_wb.xf_fault)

    # Sort fault quadrature coordinates for clean plotting
    x_flat = dg_wb.xf_fault.ravel()
    order_x = np.argsort(x_flat)
    x_sort = x_flat[order_x]

    dt0 = dg_wb.dt_min_of(0.36)
    dt_macro = 4.0 * dt0
    T_end = 24.0
    n_macros = int(math.ceil(T_end / dt_macro))
    T_actual = n_macros * dt_macro
    print(f"Time integration: dt0={dt0:.5f}, dt_macro={dt_macro:.5f} (1:2:4 LTS), n_macros={n_macros}, T_end={T_actual:.2f} s")

    def eval_rsf_rate(dg_inst, q, st):
        tr = dg_inst._traces(q)
        eA, fA = dg_inst.fault_eA, dg_inst.fault_fA
        eB, fB = dg_inst.fault_eB, dg_inst.fault_fB
        vA, sA = tr[0, eA, fA, ::-1], tr[2, eA, fA, ::-1]
        vB, sB = tr[0, eB, fB], tr[2, eB, fB]
        _, _, _, ds, _, _ = dg_inst.friction_solve(vA, sA, vB, sB, st)
        return ds[0]

    def run_lts_case(dg_inst, name, pred, fault_mode):
        ts0 = time.time()
        q, st = q_s.copy(), state0.copy()
        hist_t, hist_maxV, hist_maxD = [0.0], [], []
        V0_cur = eval_rsf_rate(dg_inst, q, st)
        hist_maxV.append(float(np.max(np.abs(V0_cur))))
        hist_maxD.append(0.0)
        V_xt = [np.abs(V0_cur).ravel()[order_x]]
        D_xt = [st[0].ravel()[order_x]]
        D_t14 = None
        blowup_t = None

        for step in range(1, n_macros + 1):
            t_cur = step * dt_macro
            q, st = dg_inst.step_lts_macro(q, st, dt0, pred=pred, fault_mode=fault_mode)
            if not (np.all(np.isfinite(q)) and np.all(np.isfinite(st))) or float(np.max(np.abs(q))) > 1e3:
                blowup_t = t_cur
                print(f"  [{name}] BLOWUP at t={t_cur:.3f} s (macrostep {step})")
                break
            V_cur = eval_rsf_rate(dg_inst, q, st)
            maxV = float(np.max(np.abs(V_cur)))
            maxD = float(np.max(np.abs(st[0])))
            hist_t.append(t_cur)
            hist_maxV.append(maxV)
            hist_maxD.append(maxD)
            if step % 2 == 0 or step == n_macros:
                V_xt.append(np.abs(V_cur).ravel()[order_x])
                D_xt.append(st[0].ravel()[order_x])
            if D_t14 is None and t_cur >= 14.0:
                D_t14 = st[0].ravel()[order_x].copy()

        elapsed = time.time() - ts0
        D_fin = st[0].ravel()[order_x].copy() if blowup_t is None else None
        afterslip = (D_fin - D_t14) if (D_fin is not None and D_t14 is not None) else None
        if blowup_t is None:
            print(
                f"  [{name}] DONE in {elapsed:.1f} s | maxD={hist_maxD[-1]:.4f}, "
                f"peakV={max(hist_maxV):.4f}, V_end={hist_maxV[-1]:.3e}, "
                f"max_afterslip(14-24s)={float(np.max(np.abs(afterslip))):.3e}"
            )
        return {
            "name": name,
            "elapsed_s": elapsed,
            "blowup_t": blowup_t,
            "hist_t": np.array(hist_t),
            "hist_maxV": np.array(hist_maxV),
            "hist_maxD": np.array(hist_maxD),
            "t_xt": np.linspace(0.0, hist_t[-1], len(V_xt)),
            "V_xt": np.array(V_xt),
            "D_fin": D_fin,
            "afterslip": afterslip,
        }

    # Run all 3 LTS schemes
    res_fc = run_lts_case(dg_wb, "FC-WB-ADER-LTS (coupled_gl)", pred="fc_ader", fault_mode="coupled_gl")
    res_up = run_lts_case(dg_up, "upwind + local_ck (1:2:4 LTS)", pred="local_ck", fault_mode="frozen_fwd")
    res_ck = run_lts_case(dg_wb, "wb + local_ck (1:2:4 LTS)", pred="local_ck", fault_mode="frozen_fwd")

    # Independent GTS WB-RK4 reference (dt_rk = dt0 / 2)
    print("  [GTS WB-RK4 reference] running...")
    ts_rk = time.time()
    n_rk_per_macro = 8
    dt_rk = dt_macro / n_rk_per_macro
    q_rk, st_rk = q_s.copy(), state0.copy()
    D_rk_14 = None
    rk_t, rk_maxV = [0.0], [res_fc["hist_maxV"][0]]
    for step in range(1, n_macros + 1):
        for _ in range(n_rk_per_macro):
            q_rk, st_rk = dg_wb.step_gts(q_rk, st_rk, dt_rk, pred="rk4")
        t_cur = step * dt_macro
        V_rk = eval_rsf_rate(dg_wb, q_rk, st_rk)
        rk_t.append(t_cur)
        rk_maxV.append(float(np.max(np.abs(V_rk))))
        if D_rk_14 is None and t_cur >= 14.0:
            D_rk_14 = st_rk[0].ravel()[order_x].copy()
    D_rk_fin = st_rk[0].ravel()[order_x].copy()
    afterslip_rk = D_rk_fin - D_rk_14
    print(f"  [GTS WB-RK4 reference] DONE in {time.time() - ts_rk:.1f} s | maxD={float(np.max(D_rk_fin)):.4f}, V_end={rk_maxV[-1]:.3e}")

    # Compute exact accuracy metrics vs GTS RK4 reference
    rms_D_fc = float(np.sqrt(np.mean((res_fc["D_fin"] - D_rk_fin) ** 2)))
    rms_D_up = float(np.sqrt(np.mean((res_up["D_fin"] - D_rk_fin) ** 2)))
    bar_mask = np.abs(x_sort) >= 7.5
    rms_bar_after_fc = float(np.sqrt(np.mean((res_fc["afterslip"][bar_mask] - afterslip_rk[bar_mask]) ** 2)))
    rms_bar_after_up = float(np.sqrt(np.mean((res_up["afterslip"][bar_mask] - afterslip_rk[bar_mask]) ** 2)))
    print("\n=== Accuracy vs GTS WB-RK4 Reference ===")
    print(f"  Full-fault Final Slip RMS:      FC-WB-ADER-LTS = {rms_D_fc:.3e} vs upwind = {rms_D_up:.3e} ({rms_D_up/max(rms_D_fc,1e-30):.1f}x better)")
    print(f"  Barrier Afterslip(14-24s) RMS:  FC-WB-ADER-LTS = {rms_bar_after_fc:.3e} vs upwind = {rms_bar_after_up:.3e} ({rms_bar_after_up/max(rms_bar_after_fc,1e-30):.1f}x better)")

    summary = {
        "mesh_K": K,
        "cluster_counts": lv_counts,
        "N": N,
        "T_end": T_actual,
        "wb_local_ck_blowup_t": res_ck["blowup_t"],
        "fc_maxD": float(np.max(res_fc["D_fin"])),
        "rk4_maxD": float(np.max(D_rk_fin)),
        "upwind_maxD": float(np.max(res_up["D_fin"])),
        "rms_D_fc_vs_rk4": rms_D_fc,
        "rms_D_upwind_vs_rk4": rms_D_up,
        "final_slip_accuracy_gain": rms_D_up / max(rms_D_fc, 1e-30),
        "rms_barrier_afterslip_fc_vs_rk4": rms_bar_after_fc,
        "rms_barrier_afterslip_upwind_vs_rk4": rms_bar_after_up,
        "barrier_afterslip_accuracy_gain": rms_bar_after_up / max(rms_bar_after_fc, 1e-30),
        "total_elapsed_s": time.time() - t0,
    }
    out_json = os.path.join(RESULTS_DIR, "complete_rsf_demo_summary.json")
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)

    # Plot 3-panel showcase figure
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.3, "axes.grid": True, "grid.alpha": 0.25, "grid.linestyle": "--"})
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.8, 4.3))

    # Panel (a): Space-time RSF slip rate |V(x, t)|
    im = ax1.pcolormesh(x_sort, res_fc["t_xt"], np.maximum(res_fc["V_xt"], 1e-6),
                        shading="auto", norm=LogNorm(vmin=1e-5, vmax=1.0), cmap="inferno")
    cb = fig.colorbar(im, ax=ax1, pad=0.02)
    cb.set_label(r"RSF slip rate $|V(x,t)|$")
    ax1.axvline(-6.8, color="cyan", ls="--", lw=0.9, alpha=0.8)
    ax1.axvline(6.8, color="cyan", ls="--", lw=0.9, alpha=0.8)
    if res_ck["blowup_t"] is not None:
        ax1.axhline(res_ck["blowup_t"], color="#66ffcc", ls=":", lw=1.4)
        ax1.text(-9.4, min(res_ck["blowup_t"] + 0.6, T_actual - 1.5),
                 f"wb+local_ck BLOWUP (t={res_ck['blowup_t']:.2f} s)",
                 color="#66ffcc", fontsize=7.0, fontweight="bold")
    ax1.set_xlim(-10.0, 10.0)
    ax1.set_xlabel("Fault position $x$")
    ax1.set_ylabel("Time $t$ (s)")
    ax1.set_title("(a) RSF Bilateral Rupture-to-Afterslip (1:2:4 LTS)", fontweight="bold")

    # Panel (b): Final slip profile D(x, 24 s)
    ax2.plot(x_sort, D_rk_fin, color="black", lw=2.4, label="GTS WB-RK4 ref")
    ax2.plot(x_sort, res_fc["D_fin"], color="#009E73", ls="--", lw=2.0,
             label=f"FC-WB-ADER-LTS (RMS {rms_D_fc:.2e})")
    ax2.plot(x_sort, res_up["D_fin"], color="#D55E00", lw=1.5,
             label=f"upwind + local_ck (RMS {rms_D_up:.2e})")
    ax2.axvline(-6.8, color="#555555", ls=":", lw=0.9)
    ax2.axvline(6.8, color="#555555", ls=":", lw=0.9)
    ax2.set_xlim(-10.0, 10.0)
    ax2.set_xlabel("Fault position $x$")
    ax2.set_ylabel("Final slip $D(x, 24\\,\\mathrm{s})$")
    ax2.set_title("(b) Final Arrested Slip Profile (RSF Aging)", fontweight="bold")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=6.8)
    ax2.text(0.50, 0.06,
             f"Discrepancy vs. unperturbed WB-RK4:\n"
             f"Full-fault: {rms_D_fc:.2e} (upwind: {rms_D_up:.2e})\n"
             f"Barrier afterslip: {rms_bar_after_fc:.2e} (upwind: {rms_bar_after_up:.2e})",
             transform=ax2.transAxes, ha="center", va="bottom", fontsize=5.8,
             color="#004D40", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="#eefaf3", edgecolor="#009E73", alpha=0.95))

    # Panel (c): Peak slip rate evolution max|V(t)|
    ax3.semilogy(rk_t, np.maximum(rk_maxV, 1e-8), color="black", lw=2.3, label="GTS WB-RK4 ref")
    ax3.semilogy(res_fc["hist_t"], np.maximum(res_fc["hist_maxV"], 1e-8), color="#009E73", ls="--", lw=2.0,
                 label="FC-WB-ADER-LTS (coupled_gl)")
    ax3.semilogy(res_up["hist_t"], np.maximum(res_up["hist_maxV"], 1e-8), color="#D55E00", lw=1.6,
                 label="upwind + local_ck (1:2:4 LTS)")
    if res_ck["blowup_t"] is not None:
        ax3.semilogy(res_ck["hist_t"], np.maximum(res_ck["hist_maxV"], 1e-8), color="#E69F00", ls=":", lw=1.8,
                     label=f"wb + local_ck (BLOWUP {res_ck['blowup_t']:.2f} s)")
        ax3.scatter([res_ck["hist_t"][-1]], [max(res_ck["hist_maxV"][-1], 1e-8)], color="#E69F00", marker="X", s=55, zorder=5)
    ax3.axvspan(14.0, T_actual, color="#eefaf3", alpha=0.65, zorder=0)
    ax3.text(19.0, 2e-2, "Post-seismic\nafterslip phase\n(14-24 s)", ha="center", fontsize=7.1, color="#004D40", fontweight="bold")
    ax3.set_xlim(0, T_actual)
    ax3.set_ylim(1e-7, 2.0)
    ax3.set_xlabel("Physical time $t$ (s)")
    ax3.set_ylabel(r"Peak RSF slip rate $\max|V(t)|$")
    ax3.set_title("(c) Full Earthquake Cycle Slip-Rate History", fontweight="bold")
    ax3.legend(loc="lower left", frameon=True, framealpha=0.94, fontsize=6.8)

    fig.tight_layout()
    out_png = os.path.join(FIG_DIR, "fig14_complete_rsf_rupture_demo.png")
    out_pdf = os.path.join(FIG_DIR, "fig14_complete_rsf_rupture_demo.pdf")
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_png} and {out_pdf} + {out_json} ({summary['total_elapsed_s']:.1f} s total)")


if __name__ == "__main__":
    main()
