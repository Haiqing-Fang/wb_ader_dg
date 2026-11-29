#!/usr/bin/env python3
"""
Generate a 4-panel animated GIF of the 24 s 2D Rate-and-State Friction (RSF Aging)
bilateral dynamic rupture -> spontaneous barrier arrest -> post-seismic afterslip
simulation on a graded 1:2:4 LTS non-aligned triangular mesh (Figure 14).
"""
import io
import math
import os
import sys
import time
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.collections import LineCollection
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from dg_tri2d import TriDG2D, build_pkdo_reference_element
from run_g5_coupled_gl_and_bimaterial import (
    make_graded_fault_tri_mesh,
    build_exact_bimaterial_wb_equilibrium,
)

FIG_DIR = os.path.abspath(os.path.join(HERE, "..", "..", "figures", "paper2_fc_wb_ader_lts"))


def build_ref_subtri(m=3):
    pts_ij = []
    idx_map = {}
    for j in range(m + 1):
        for i in range(m + 1 - j):
            idx_map[(i, j)] = len(pts_ij)
            pts_ij.append((i, j))
    r = np.array([-1.0 + 2.0 * i / m for (i, j) in pts_ij], dtype=np.float64)
    s = np.array([-1.0 + 2.0 * j / m for (i, j) in pts_ij], dtype=np.float64)
    tris = []
    for j in range(m):
        for i in range(m - j):
            tris.append([idx_map[(i, j)], idx_map[(i + 1, j)], idx_map[(i, j + 1)]])
            if i + j + 1 < m:
                tris.append([idx_map[(i + 1, j)], idx_map[(i + 1, j + 1)], idx_map[(i, j + 1)]])
    return r, s, np.array(tris, dtype=np.int64)


def main():
    t0 = time.time()
    os.makedirs(FIG_DIR, exist_ok=True)
    mesh = make_graded_fault_tri_mesh(hf=1.6, Lx_half=18.0, Ly_half=16.0, XB=10.0, lts_levels=3)
    N = 3
    K = mesh["K"]
    rho_h = np.ones(K, dtype=np.float64)
    mu_h = np.ones(K, dtype=np.float64)

    q_s0, _, _, _, _ = build_exact_bimaterial_wb_equilibrium(mesh, N, rho_h, mu_h, require_bimat=False)
    q_s = 0.35 * q_s0

    def tau0_fn(xf):
        ax = np.abs(xf)
        return 0.38 + 0.30 * 0.5 * (1.0 - np.tanh((ax - 6.8) / 0.6)) + 0.10 * np.exp(-((ax / 1.8) ** 4))

    def make_psi0(xf):
        ax = np.abs(xf)
        return 0.80 - 0.14 * 0.5 * (1.0 - np.tanh((ax - 6.8) / 0.6)) - 0.04 * np.exp(-((ax / 1.8) ** 4))

    rsf_kw = dict(
        Dc=0.05, weakening_law="rsf_aging", rsf_a=0.012, rsf_b=0.024,
        rsf_V0=1.0e-4, rsf_f0=0.60, sigma_n0=1.0, bc="absorbing", eps=0.0, tau0_fn=tau0_fn,
    )
    dg_wb = TriDG2D(mesh, N=N, flux="wb", **rsf_kw)
    dg_up = TriDG2D(mesh, N=N, flux="upwind", **rsf_kw)

    state0 = np.zeros((2, dg_wb.n_fault, dg_wb.Qf), dtype=np.float64)
    state0[1] = make_psi0(dg_wb.xf_fault)
    x_flat = dg_wb.xf_fault.ravel()
    order_x = np.argsort(x_flat)
    x_sort = x_flat[order_x]

    dt0 = dg_wb.dt_min_of(0.36)
    dt_macro = 4.0 * dt0
    n_macros = int(math.ceil(24.0 / dt_macro))

    r_sub, s_sub, tri_sub = build_ref_subtri(m=3)
    n_sub = len(r_sub)
    V_sub, _, _ = build_pkdo_reference_element(N)["eval_basis_and_grad"](r_sub, s_sub)
    p0, p1, p2 = mesh["p0"], mesh["p1"], mesh["p2"]
    l0, l1, l2 = 0.5 * (-r_sub - s_sub)[None, :], 0.5 * (1.0 + r_sub)[None, :], 0.5 * (1.0 + s_sub)[None, :]
    x_all = (l0 * p0[:, 0:1] + l1 * p1[:, 0:1] + l2 * p2[:, 0:1]).ravel()
    y_all = (l0 * p0[:, 1:2] + l1 * p1[:, 1:2] + l2 * p2[:, 1:2]).ravel()
    tris_all = (tri_sub[None, :, :] + (np.arange(K, dtype=np.int64) * n_sub)[:, None, None]).reshape(-1, 3)

    lv = mesh["levels"]
    cf_segs_01, cf_segs_12, wire_segs = [], [], []
    edge_verts_ref = [(p0, p1), (p1, p2), (p2, p0)]
    for (eL, fL, eR, fR) in mesh["int_faces"]:
        if lv[eL] != lv[eR]:
            pa, pb = edge_verts_ref[fL]
            (cf_segs_01 if min(lv[eL], lv[eR]) == 0 else cf_segs_12).append([pa[eL], pb[eL]])
    for e in range(K):
        wire_segs.extend([[p0[e], p1[e]], [p1[e], p2[e]], [p2[e], p0[e]]])

    def eval_rsf_rate(dg_inst, q, st):
        tr = dg_inst._traces(q)
        eA, fA, eB, fB = dg_inst.fault_eA, dg_inst.fault_fA, dg_inst.fault_eB, dg_inst.fault_fB
        _, _, _, ds, _, _ = dg_inst.friction_solve(
            tr[0, eA, fA, ::-1], tr[2, eA, fA, ::-1], tr[0, eB, fB], tr[2, eB, fB], st
        )
        return np.abs(ds[0]).ravel()[order_x]

    q_fc, st_fc = q_s.copy(), state0.copy()
    q_up, st_up = q_s.copy(), state0.copy()
    q_ck, st_ck = q_s.copy(), state0.copy()
    q_rk, st_rk = q_s.copy(), state0.copy()
    ck_blown, ck_blow_t = False, None
    snaps = []

    def capture(t_cur):
        snaps.append({
            "t": t_cur, "v2d": np.abs(q_fc[0] @ V_sub.T).ravel().astype(np.float32),
            "V_fc": eval_rsf_rate(dg_wb, q_fc, st_fc), "V_up": eval_rsf_rate(dg_up, q_up, st_up),
            "V_rk": eval_rsf_rate(dg_wb, q_rk, st_rk),
            "V_ck": None if ck_blown else eval_rsf_rate(dg_wb, q_ck, st_ck),
            "D_fc": st_fc[0].ravel()[order_x].copy(), "D_up": st_up[0].ravel()[order_x].copy(),
            "D_rk": st_rk[0].ravel()[order_x].copy(),
            "D_ck": None if ck_blown else st_ck[0].ravel()[order_x].copy(),
            "ck_blown": ck_blown, "ck_blow_t": ck_blow_t,
        })

    capture(0.0)
    for step in range(1, n_macros + 1):
        t_cur = step * dt_macro
        q_fc, st_fc = dg_wb.step_lts_macro(q_fc, st_fc, dt0, pred="fc_ader", fault_mode="coupled_gl")
        q_up, st_up = dg_up.step_lts_macro(q_up, st_up, dt0, pred="local_ck", fault_mode="frozen_fwd")
        if not ck_blown:
            q_ck, st_ck = dg_wb.step_lts_macro(q_ck, st_ck, dt0, pred="local_ck", fault_mode="frozen_fwd")
            if not (np.all(np.isfinite(q_ck)) and np.all(np.isfinite(st_ck))) or float(np.max(np.abs(q_ck))) > 1e3:
                ck_blown, ck_blow_t = True, t_cur
        for _ in range(8):
            q_rk, st_rk = dg_wb.step_gts(q_rk, st_rk, dt_macro / 8.0, pred="rk4")
        if step % 3 == 0 or step == n_macros:
            capture(t_cur)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.2, "axes.grid": True, "grid.alpha": 0.25, "grid.linestyle": "--"})

    def phase_label(tv):
        if tv < 1.5: return "Phase 1: Spontaneous RSF Nucleation"
        if tv < 9.2: return "Phase 2: Bilateral Dynamic Rupture Propagation"
        if tv < 14.0: return "Phase 3: Spontaneous Barrier Arrest & Stopping Waves"
        return "Phase 4: Post-Seismic Logarithmic RSF Afterslip"

    frames = []
    for sp in snaps:
        t_cur = sp["t"]
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12.4, 8.0), dpi=105)
        fig.suptitle(f"FC-WB-ADER-LTS (1:2:4 Multi-Rate LTS)  |  t = {t_cur:5.2f} s / 24.09 s  |  {phase_label(t_cur)}",
                     fontsize=11.5, fontweight="bold", y=0.985, color="#112233")
        tpc = ax1.tripcolor(x_all, y_all, tris_all, np.clip(sp["v2d"], 1e-4, 0.7),
                            shading="gouraud", cmap="inferno", norm=LogNorm(vmin=1e-4, vmax=0.7))
        fig.colorbar(tpc, ax=ax1, pad=0.02, shrink=0.94).set_label(r"Bulk particle velocity $|v(x,y,t)|$")
        ax1.add_collection(LineCollection(wire_segs, colors="white", linewidths=0.18, alpha=0.16))
        if cf_segs_01: ax1.add_collection(LineCollection(cf_segs_01, colors="#55ffee", linewidths=0.85, linestyles="--", alpha=0.75))
        if cf_segs_12: ax1.add_collection(LineCollection(cf_segs_12, colors="#88bbff", linewidths=0.85, linestyles=":", alpha=0.75))
        ax1.plot([-10.0, 10.0], [0.0, 0.0], color="#ffffff", lw=1.1, alpha=0.85)
        ax1.plot([-6.8, 6.8], [0.0, 0.0], marker="|", color="#00ffcc", ms=11, mew=2.0, ls="none")
        ax1.text(-17.2, 13.8, "LTS clusters:\n  cyan -- : 1x <-> 2x\n  blue .. : 2x <-> 4x", fontsize=6.8, color="white",
                 fontweight="bold", bbox=dict(boxstyle="round,pad=0.22", facecolor="#000000", edgecolor="#55ffee", alpha=0.65))
        ax1.set_xlim(-18, 18); ax1.set_ylim(-16, 16); ax1.set_xlabel("Fault-parallel $x$"); ax1.set_ylabel("Fault-normal $y$")
        ax1.set_title("(a) 2D Seismic Wavefield on 1:2:4 LTS Mesh (FC-WB-ADER-LTS)", fontweight="bold"); ax1.grid(False)

        ax2.semilogy(x_sort, np.maximum(sp["V_rk"], 1e-7), color="black", lw=2.3, label="GTS WB-RK4 ref")
        ax2.semilogy(x_sort, np.maximum(sp["V_fc"], 1e-7), color="#009E73", ls="--", lw=2.0, label="FC-WB-ADER-LTS (coupled_gl)")
        ax2.semilogy(x_sort, np.maximum(sp["V_up"], 1e-7), color="#D55E00", lw=1.4, label="upwind + local_ck (1:2:4)")
        if not sp["ck_blown"]:
            ax2.semilogy(x_sort, np.maximum(sp["V_ck"], 1e-7), color="#E69F00", ls=":", lw=1.7, label="wb + local_ck (1:2:4)")
        else:
            ax2.text(0.50, 0.52, f"wb + local_ck (1:2:4 LTS)\nBLOWUP at t = {sp['ck_blow_t']:.2f} s!",
                     transform=ax2.transAxes, ha="center", va="center", fontsize=9.2, color="#990000", fontweight="bold",
                     bbox=dict(boxstyle="round,pad=0.35", facecolor="#fff0f0", edgecolor="#cc0000", lw=1.2, alpha=0.95))
        ax2.axvline(-6.8, color="#555555", ls=":", lw=0.9); ax2.axvline(6.8, color="#555555", ls=":", lw=0.9)
        ax2.set_xlim(-10, 10); ax2.set_ylim(1e-6, 2.5); ax2.set_xlabel("Fault position $x$"); ax2.set_ylabel(r"RSF slip rate $|V(x, t)|$")
        ax2.set_title("(b) Fault Slip-Rate Profile $|V(x,t)|$", fontweight="bold")
        ax2.legend(loc="lower center", ncol=2, frameon=True, framealpha=0.92, fontsize=6.8)

        ax3.plot(x_sort, sp["D_rk"], color="black", lw=2.4, label="GTS WB-RK4 ref")
        ax3.plot(x_sort, sp["D_fc"], color="#009E73", ls="--", lw=2.0, label="FC-WB-ADER-LTS (coupled_gl)")
        ax3.plot(x_sort, sp["D_up"], color="#D55E00", lw=1.4, label="upwind + local_ck (1:2:4)")
        if not sp["ck_blown"]:
            ax3.plot(x_sort, sp["D_ck"], color="#E69F00", ls=":", lw=1.7, label="wb + local_ck (1:2:4)")
        ax3.axvline(-6.8, color="#555555", ls=":", lw=0.9); ax3.axvline(6.8, color="#555555", ls=":", lw=0.9)
        ax3.set_xlim(-10, 10); ax3.set_ylim(-0.1, 4.1); ax3.set_xlabel("Fault position $x$"); ax3.set_ylabel("Cumulative fault slip $D(x, t)$")
        ax3.set_title("(c) Cumulative Fault Slip $D(x, t)$", fontweight="bold")
        ax3.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.9)

        err_fc = np.maximum(np.abs(sp["D_fc"] - sp["D_rk"]), 1e-13)
        err_up = np.maximum(np.abs(sp["D_up"] - sp["D_rk"]), 1e-13)
        rms_fc = float(np.sqrt(np.mean((sp["D_fc"] - sp["D_rk"]) ** 2)))
        rms_up = float(np.sqrt(np.mean((sp["D_up"] - sp["D_rk"]) ** 2)))
        ax4.semilogy(x_sort, err_up, color="#D55E00", lw=1.6, label=f"upwind + local_ck (RMS {rms_up:.2e})")
        ax4.semilogy(x_sort, err_fc, color="#009E73", lw=2.0, label=f"FC-WB-ADER-LTS (RMS {rms_fc:.2e})")
        if not sp["ck_blown"]:
            err_ck = np.maximum(np.abs(sp["D_ck"] - sp["D_rk"]), 1e-13)
            rms_ck = float(np.sqrt(np.mean((sp["D_ck"] - sp["D_rk"]) ** 2)))
            ax4.semilogy(x_sort, err_ck, color="#E69F00", ls=":", lw=1.6, label=f"wb + local_ck (RMS {rms_ck:.2e})")
        ax4.axvline(-6.8, color="#555555", ls=":", lw=0.9); ax4.axvline(6.8, color="#555555", ls=":", lw=0.9)
        ax4.set_xlim(-10, 10); ax4.set_ylim(1e-12, 1.0); ax4.set_xlabel("Fault position $x$"); ax4.set_ylabel(r"$|D(x, t) - D_{\mathrm{WB\text{-}RK4}}(x, t)|$")
        ax4.set_title("(d) Slip Discrepancy vs. Unperturbed WB-RK4 Ref", fontweight="bold")
        ax4.legend(loc="lower center", frameon=True, framealpha=0.94, fontsize=6.9)

        fig.tight_layout(rect=[0, 0, 1, 0.962])
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=105)
        plt.close(fig)
        buf.seek(0)
        frames.append(Image.open(buf).convert("RGB").quantize(colors=256, method=Image.Quantize.MEDIANCUT))

    out_gif = os.path.join(FIG_DIR, "fig14_rsf_rupture_propagation.gif")
    frames[0].save(out_gif, save_all=True, append_images=frames[1:], duration=[95] * (len(frames) - 1) + [1400], loop=0, optimize=True)
    print(f"Saved {len(frames)}-frame GIF to {out_gif} ({time.time() - t0:.1f} s)")


if __name__ == "__main__":
    main()
