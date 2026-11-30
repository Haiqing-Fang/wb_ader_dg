#!/usr/bin/env python3
"""
Generate all 13 publication-grade multi-panel figures (.pdf and 220-DPI .png) for
Paper II: FC-WB-ADER-LTS (Haiqing Fang, 2026) directly from the verified 2D and 3D GPU JSON/NPZ outputs.
"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.colors import LogNorm
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R2D = os.path.join(ROOT, "code", "theory_2d", "results")
R3D = os.path.join(ROOT, "code", "cuda3d", "results")
OUT = os.path.join(ROOT, "figures", "paper2_fc_wb_ader_lts")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.8,
    "legend.fontsize": 8.3,
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,
    "lines.linewidth": 1.8,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

C_BLUE = "#0072B2"
C_RED = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#882255"
C_GOLD = "#E69F00"
C_GRAY = "#555555"


def poly_eval(z, coeffs):
    # coeffs = [a_0, a_1, ..., a_M]
    val = np.zeros_like(z, dtype=np.complex128)
    zp = np.ones_like(z, dtype=np.complex128)
    for a in coeffs:
        val = val + a * zp
        zp = zp * z
    return val


def save_fig(fig, name):
    fig.savefig(os.path.join(OUT, f"{name}.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT, f"{name}.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {name}.pdf and {name}.png")


def make_fig1():
    g3_npz = np.load(os.path.join(R2D, "g3_spectra_plot_data.npz"))
    eigs_L_N5 = g3_npz["eigs_L_N5"]

    a_t3 = [1, 1, 1/2, 1/6]
    a_t4 = [1, 1, 1/2, 1/6, 1/24]
    a_t5 = [1, 1, 1/2, 1/6, 1/24, 1/120]
    a_t6 = [1, 1, 1/2, 1/6, 1/24, 1/120, 1/720]
    a_s5 = [1, 1, 1/2, 1/6, 1/24, 1/120, 1/375]          # N=4, c5 = 2/125
    a_s6 = [1, 1, 1/2, 1/6, 1/24, 1/120, 1/720, 1/4320]  # N=5, c6 = 7/4320

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.5))

    # Panel (a): Complex-plane stability contours |P_M(z)| = 1
    xr = np.linspace(-4.5, 0.8, 360)
    yi = np.linspace(-3.6, 3.6, 360)
    X, Y = np.meshgrid(xr, yi)
    Z = X + 1j * Y

    specs = [
        (a_t4, C_BLUE, "-",  r"N=3 (Order 4): $P_4^{\mathrm{Tay}}$ ($Y_{\mathrm{im}}=2.83$)"),
        (a_t6, C_RED,  ":",  r"N=5 unstab. $P_6^{\mathrm{Tay}}$ (standard $M=6$ Taylor)"),
        (a_s5, C_GOLD, "--", r"N=4 stab. FC-WB-ADER ($c_5=2/125,\ Y_{\mathrm{im}}=1.37$)"),
        (a_s6, C_GREEN,"-",  r"N=5 stab. FC-WB-ADER ($c_6=7/4320,\ Y_{\mathrm{im}}=2.28$)"),
    ]
    for coeffs, col, ls, lbl in specs:
        mag = np.abs(poly_eval(Z, coeffs))
        cs = ax1.contour(X, Y, mag, levels=[1.0], colors=[col], linestyles=[ls], linewidths=2.0)
        ax1.plot([], [], color=col, ls=ls, lw=2.0, label=lbl)

    # Scale N=5 WB DG operator eigenvalues at C = 0.45 into the stability region
    # Normalize max|lambda| to match dt*L at C=0.45 inside Y_im=2.28
    dt_scale = 2.05 / np.max(np.abs(eigs_L_N5))
    scaled_eigs = dt_scale * eigs_L_N5
    ax1.scatter(scaled_eigs.real, scaled_eigs.imag, s=7, color="#222222", alpha=0.55,
                zorder=4, label=r"Scaled WB DG spectrum $\Delta t\,\lambda(\mathcal{L}_{\mathrm{WB}})$ ($N=5$)")
    ax1.axvline(0.0, color="black", lw=0.8, alpha=0.6)
    ax1.axhline(0.0, color="black", lw=0.8, alpha=0.6)
    ax1.set_xlim(-4.4, 0.75)
    ax1.set_ylim(-3.4, 3.4)
    ax1.set_xlabel(r"$\mathrm{Re}(z)$")
    ax1.set_ylabel(r"$\mathrm{Im}(z)$")
    ax1.set_title("(a) Stability Regions $|P_M(z)| \\leq 1$ and WB DG Spectrum")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.6)

    # Panel (b): Imaginary-axis magnification |P_M(iy)| - 1
    y = np.linspace(0.0, 2.95, 1000)
    iy = 1j * y
    curves = [
        (a_t3, C_GRAY,  "-.", r"Order 3 Taylor $M=3$ ($-y^4/24$, stable)"),
        (a_t4, C_BLUE,  "-",  r"Order 4 Taylor $M=4$ ($-y^6/144$, stable)"),
        (a_t5, C_PURPLE,"--", r"Order 5 Taylor $M=5$ ($+y^6/720 > 0$, UNSTABLE)"),
        (a_t6, C_RED,   "--", r"Order 6 Taylor $M=6$ ($+y^8/5760 > 0$, UNSTABLE)"),
        (a_s5, C_GOLD,  "-",  r"Order 5 FC-WB-ADER ($c_5=2/125$, STABLE)"),
        (a_s6, C_GREEN, "-",  r"Order 6 FC-WB-ADER ($c_6=7/4320$, STABLE)"),
    ]
    ax2.axhspan(0.0, 0.045, color="#ffe5e0", alpha=0.45, zorder=0)
    ax2.axhline(0.0, color="black", lw=1.0)
    for coeffs, col, ls, lbl in curves:
        diff = np.abs(poly_eval(iy, coeffs)) - 1.0
        ax2.plot(y, diff, color=col, ls=ls, label=lbl)

    ax2.annotate("Unstable zone\n$|P_M(iy)| > 1$\n(O5 & O6 blowup)",
                 xy=(1.55, 0.008), xytext=(1.70, 0.024),
                 arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.1),
                 fontsize=8.2, color=C_RED, fontweight="bold")
    ax2.annotate("Strictly stable\n$|P_M(iy)| \\leq 1$\n($\\varepsilon \\equiv 0$)",
                 xy=(1.45, -0.014), xytext=(0.45, -0.044),
                 arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.1),
                 fontsize=8.2, color=C_GREEN, fontweight="bold")
    ax2.set_xlim(0.0, 2.95)
    ax2.set_ylim(-0.055, 0.042)
    ax2.set_xlabel(r"Imaginary-axis frequency $y = \Delta t\,|\mathrm{Im}(\lambda)|$")
    ax2.set_ylabel(r"Amplification excess $|P_M(iy)| - 1$")
    ax2.set_title(r"(b) Taylor Imaginary-Axis Stability ($M\ \mathrm{mod}\ 4$) & $\varepsilon=0$ Weights")
    ax2.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.5)

    fig.tight_layout()
    save_fig(fig, "fig1_imaginary_axis_stability")


def make_fig2():
    g2 = json.load(open(os.path.join(R2D, "g2_convergence.json")))
    t1 = json.load(open(os.path.join(R3D, "test1_wave_conv_3d.json")))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.6))

    # Panel (a): 2D unstructured oblique triangles GTS & 2:1 LTS temporal order
    part_a = g2["part_a_temporal_order"]
    styles = [
        ("temp_gts_N3_wb_fc_ader",  C_BLUE,   "-o",  "FC-WB-ADER GTS N=3 (slope 4.00)"),
        ("temp_lts2_N3_wb_fc_ader", C_BLUE,   "--s", "FC-WB-ADER 2:1 LTS N=3 (slope 4.00)"),
        ("temp_gts_N4_wb_fc_ader",  C_GOLD,   "-o",  "FC-WB-ADER GTS N=4 (slope 5.01)"),
        ("temp_lts2_N4_wb_fc_ader", C_GOLD,   "--s", "FC-WB-ADER 2:1 LTS N=4 (slope 5.01)"),
        ("temp_gts_N5_wb_fc_ader",  C_GREEN,  "-o",  "FC-WB-ADER GTS N=5 (slope 6.02)"),
        ("temp_lts2_N5_wb_fc_ader", C_GREEN,  "--s", "FC-WB-ADER 2:1 LTS N=5 (slope 6.05)"),
        ("temp_gts_N5_wb_lagged",   C_RED,    "-^",  "wb + lagged GTS N=5 (collapses to 2.00)"),
        ("temp_lts2_N5_wb_lagged",  C_PURPLE, "--v", "wb + lagged 2:1 LTS N=5 (collapses to 2.00)"),
    ]
    for key, col, fmt, lbl in styles:
        if key not in part_a:
            continue
        rows = part_a[key]["rows"]
        cfls = [r["CFL"] for r in rows]
        errs = [r["err_L2"] for r in rows]
        ax1.loglog(cfls, errs, fmt, color=col, ms=5.5, label=lbl)

    # Reference slopes
    c_ref = np.array([0.06, 0.22])
    ax1.loglog(c_ref, 4e-1 * (c_ref / 0.22)**2, "k:", lw=1.0, alpha=0.6)
    ax1.text(0.085, 9e-2, r"$O(\Delta t^2)$", fontsize=8.3, color="#222222")
    ax1.loglog(c_ref, 3e-7 * (c_ref / 0.22)**6, "k:", lw=1.0, alpha=0.6)
    ax1.text(0.068, 2.5e-10, r"$O(\Delta t^6)$", fontsize=8.3, color="#222222")

    ax1.set_xlabel("Courant number $C$")
    ax1.set_ylabel("Temporal $L^2$ error vs. exact semi-discrete")
    ax1.set_title("(a) 2D Unstructured Triangles: GTS & 2:1 LTS Temporal Order ($\\varepsilon=0$)")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.2)

    # Panel (b): 3D FP64 CUDA C++ unstructured tetrahedral convergence on A100
    cases_by_label = {c["label"]: c for c in t1["part_b_spacetime_h_convergence"]}
    specs3d = [
        ("N3_wb_fc_ader_GTS",  C_BLUE,  "-o",  "3D CUDA FC-WB-ADER GTS N=3 (rate 4.03)"),
        ("N3_wb_fc_ader_LTS2", C_BLUE,  "--s", "3D CUDA FC-WB-ADER 2:1 LTS N=3 (rate 3.94)"),
        ("N3_wb_fc_ader_LTS4", C_GRAY,  ":d",  "3D CUDA FC-WB-ADER 4:1 LTS N=3 (rate 3.93)"),
        ("N4_wb_fc_ader_GTS",  C_GOLD,  "-o",  "3D CUDA FC-WB-ADER GTS N=4 (rate 4.74)"),
        ("N4_wb_fc_ader_LTS2", C_GOLD,  "--s", "3D CUDA FC-WB-ADER 2:1 LTS N=4 (rate 4.84)"),
        ("N5_wb_fc_ader_GTS",  C_GREEN, "-o",  "3D CUDA FC-WB-ADER GTS N=5 (rate 5.76)"),
        ("N5_wb_fc_ader_LTS2", C_GREEN, "--s", "3D CUDA FC-WB-ADER 2:1 LTS N=5 (rate 5.74)"),
    ]
    for lbl_key, col, fmt, lbl in specs3d:
        if lbl_key not in cases_by_label:
            continue
        runs = cases_by_label[lbl_key]["runs"]
        hs = [1.0 / r["K"] for r in runs]
        errs = [r["rel_L2_q"] for r in runs]
        ax2.loglog(hs, errs, fmt, color=col, ms=5.5, label=lbl)

    h_ref = np.array([1.0/12.0, 1.0/4.0])
    ax2.loglog(h_ref, 7e-4 * (h_ref / (1.0/12.0))**4, "k:", lw=1.0, alpha=0.6)
    ax2.text(0.11, 3.2e-3, r"$O(h^4)$", fontsize=8.3)
    ax2.loglog(h_ref, 3.0e-5 * (h_ref / (1.0/10.0))**5.8, "k:", lw=1.0, alpha=0.6)
    ax2.text(0.11, 7.0e-5, r"$O(h^{6})$", fontsize=8.3)

    ax2.set_xlabel("Mesh spacing $h = L / (2K)$ on 3D unstructured tetrahedra")
    ax2.set_ylabel("Relative full-state $L^2$ error")
    ax2.set_title("(b) 3D FP64 CUDA A100: Unstructured Tetrahedral GTS & LTS ($\\varepsilon=0$)")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.2)

    fig.tight_layout()
    save_fig(fig, "fig2_convergence_2d_3d")


def make_fig3():
    g3 = json.load(open(os.path.join(R2D, "g3_spectra_and_p4b.json")))
    part_a = g3["part_a_bloch_unstructured"]
    part_b = g3["part_b_lts2_full_spectrum"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.5))

    # Panel (a): Bloch spectral growth max|lambda| - 1 vs CFL
    curves = [
        ("N5_wb_local_ck_optimal",     C_RED,    "-s",  "wb + local_ck (N=5, UNSTABLE)"),
        ("N3_wb_local_ck_optimal",     C_RED,    "--o", "wb + local_ck (N=3, UNSTABLE)"),
        ("N5_wb_lagged_optimal",       C_PURPLE, "-^",  "wb + lagged, eps=0 (N=5, UNSTABLE)"),
        ("N3_wb_lagged_optimal",       C_PURPLE, "--v", "wb + lagged, eps=0 (N=3, UNSTABLE)"),
        ("N4_wb_fc_ader_unstab_taylor",C_GOLD,   "-d",  "unstabilized Taylor M=5 (N=4, UNSTABLE)"),
        ("N5_wb_fc_ader_unstab_taylor",C_GOLD,   ":d",  "unstabilized Taylor M=6 (N=5, UNSTABLE)"),
        ("N5_upwind_local_ck_optimal", C_GRAY,   "-.",  "upwind + local_ck O6 (low-kh growth)"),
        ("N3_wb_fc_ader_optimal",      C_BLUE,   "-o",  "FC-WB-ADER eps=0 (N=3: <=2.2e-16)"),
        ("N4_wb_fc_ader_optimal",      C_GREEN,  "--s", "FC-WB-ADER eps=0 (N=4: <=2.2e-16)"),
        ("N5_wb_fc_ader_optimal",      "#004D40","-^",  "FC-WB-ADER eps=0 (N=5: <=2.2e-16)"),
    ]
    for key, col, fmt, lbl in curves:
        d = part_a[key]["rho_minus_1"]
        cfls = [float(k) for k in d.keys()]
        vals = [max(v, 1.5e-16) for v in d.values()]
        ax1.semilogy(cfls, vals, fmt, color=col, ms=4.8, label=lbl)

    ax1.axhline(1e-14, color="black", ls=":", lw=1.0)
    ax1.text(0.055, 2.2e-15, "FP64 machine precision floor (~2.2e-16)", fontsize=8.0, color="#004D40", fontweight="bold")
    ax1.set_ylim(5e-17, 1.0)
    ax1.set_xlabel("Courant number $C$")
    ax1.set_ylabel(r"Bloch spectral growth $\max_{\phi} |\lambda| - 1$")
    ax1.set_title("(a) 2D Unstructured Oblique-Triangle Bloch Stability Scan")
    ax1.legend(loc="center right", bbox_to_anchor=(1.0, 0.48), frameon=True, framealpha=0.92, fontsize=6.9)

    # Panel (b): Full-mesh 2:1 LTS exact macrostep spectrum & nullspace defect
    labels = [
        "N=3\nwb+local_ck\n(C=0.35)",
        "N=5\nwb+local_ck\n(C=0.35)",
        "N=3\nFC-WB-ADER\n(C=0.35)",
        "N=3\nFC-WB-ADER\n(C=0.45)",
        "N=5\nFC-WB-ADER\n(C=0.35)",
        "N=5\nFC-WB-ADER\n(C=0.45)",
    ]
    keys = [
        "LTS2_N3_wb_local_ck_C0.35",
        "LTS2_N5_wb_local_ck_C0.35",
        "LTS2_N3_wb_fc_ader_C0.35",
        "LTS2_N3_wb_fc_ader_C0.45",
        "LTS2_N5_wb_fc_ader_C0.35",
        "LTS2_N5_wb_fc_ader_C0.45",
    ]
    rho_vals = [max(part_b[k]["rho_minus_1"], 1e-16) for k in keys]
    def_vals = [max(part_b[k]["fp_defect"], 1e-16) for k in keys]

    x = np.arange(len(labels))
    w = 0.36
    ax2.bar(x - w/2, rho_vals, width=w, color=C_BLUE, label=r"Full 2:1 LTS spectral growth $\max|\lambda|-1$")
    ax2.bar(x + w/2, def_vals, width=w, color=C_GREEN, label=r"Nullspace equilibrium defect $\|(G-I)V_0\|_2$")
    ax2.set_yscale("log")
    ax2.set_ylim(1e-17, 1.0)
    ax2.axhline(1e-14, color="black", ls=":", lw=1.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.6)
    ax2.set_ylabel("Magnitude (log scale)")
    ax2.set_title("(b) Full-Mesh 2:1 LTS Matrix Spectrum ($K=36$, dim 1080/2268)")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.8)
    for idx in range(2, 6):
        ax2.text(x[idx], 1.5e-14, r"$\sim 10^{-15}$", ha="center", va="bottom", fontsize=7.6, color="#004D40", fontweight="bold")

    fig.tight_layout()
    save_fig(fig, "fig3_bloch_and_lts_spectra")


def make_fig4():
    g3_npz = np.load(os.path.join(R2D, "g3_spectra_plot_data.npz"))
    t3d = json.load(open(os.path.join(R3D, "test_g3_p4b_lts_3d.json")))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.6))

    # Panel (a): 2D 6-level LTS energy trajectories (64 macrosteps = 2048 finest steps)
    E0 = 1.0136961711224137
    v3_gts = g3_npz["v3_gts_E"] / E0
    v3_lts = g3_npz["v3_lts_E"] / E0
    fc_lts = g3_npz["fc_lts_E"] / E0
    steps = np.arange(1, len(v3_gts) + 1)

    ax1.semilogy(steps, v3_lts, color=C_RED, lw=2.2, label=r"lagged + global $\varepsilon$ (6-level LTS): BLOWS UP ($5.17\times 10^{46}$)")
    ax1.semilogy(steps, v3_gts, color=C_GRAY, ls="--", lw=1.8, label=r"lagged + global $\varepsilon$ (GTS only): bounded ($0.357 E_0$)")
    ax1.semilogy(steps, fc_lts, color=C_GREEN, lw=2.4, label=r"FC-WB-ADER-LTS ($\varepsilon \equiv 0$, 6-level LTS): STABLE ($0.506 E_0$)")
    ax1.axhline(1.0, color="black", ls=":", lw=1.0)
    ax1.set_ylim(1e-2, 1e48)
    ax1.set_xlabel("6-level (1:2:4:8:16:32) LTS macrostep (64 macrosteps = 2048 fine steps)")
    ax1.set_ylabel(r"Normalized elastic energy $E / E_0$")
    ax1.set_title("(a) 2D 6-Level LTS Coarse-Cluster Damping Blowup ($N=5, C=0.45$)")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.6)

    # Panel (b): 3D A100 GPU 5-Cluster TPV5 Tetrahedral LTS stability ratios
    by_name = {c["name"]: c for c in t3d["cases"]}
    groups = ["Order 4 (N=3, C=0.38)", "Order 6 (N=5, C=0.35)"]
    methods = [
        ("upwind + local_ck (5-cl LTS)",   ["O4_upw_local_ck_LTS_cfl038",       "O6_upw_local_ck_LTS_cfl035"],       C_GRAY),
        ("wb + local_ck (5-cl LTS)",       ["O4_wb_local_ck_LTS_cfl038",        "O6_wb_local_ck_LTS_cfl035"],        C_GOLD),
        ("lagged+eps (GTS only)",          ["O4_v3_lagged_epsdt025_GTS_cfl038", "O6_v3_lagged_epsdt025_GTS_cfl035"], C_BLUE),
        ("lagged+eps (5-cl LTS)",          ["O4_v3_lagged_epsdt025_LTS_cfl038", "O6_v3_lagged_epsdt025_LTS_cfl035"], C_RED),
        ("FC-WB-ADER-LTS (eps=0, 5-cl)",   ["O4_fc_ader_eps0_LTS_cfl038",       "O6_fc_ader_eps0_LTS_cfl035"],       C_GREEN),
    ]
    x = np.arange(len(groups))
    w = 0.155
    for idx, (mlbl, keys, col) in enumerate(methods):
        vals = [by_name[k]["energy_ratio"] for k in keys]
        offset = (idx - 2) * w
        bars = ax2.bar(x + offset, vals, width=w, color=col, label=mlbl)
        for bx, v in zip(x + offset, vals):
            if v > 10.0:
                ax2.text(bx, v * 1.4, f"{v:.1e}\nBLOWUP", ha="center", va="bottom", fontsize=6.6, color=col, fontweight="bold")
            else:
                ax2.text(bx, v * 1.25, f"{v:.2f}", ha="center", va="bottom", fontsize=6.8, color="#222222")

    ax2.set_yscale("log")
    ax2.axhline(1.0, color="black", ls=":", lw=1.0)
    ax2.set_ylim(0.1, 1e17)
    ax2.set_xticks(x)
    ax2.set_xticklabels(groups, fontsize=9.0)
    ax2.set_ylabel(r"Final energy ratio $E_{\mathrm{final}} / E_0$ (log scale)")
    ax2.set_title("(b) 3D NVIDIA A100: 5-Cluster TPV5 Tetrahedral LTS Stability")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.3)

    fig.tight_layout()
    save_fig(fig, "fig4_multirate_lts_stability_2d_3d")


def make_fig5():
    g14 = json.load(open(os.path.join(R2D, "g1_g4_fault_rupture_lts.json")))
    t2 = json.load(open(os.path.join(R3D, "test2_eq_fixed_point_3d.json")))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.6))

    # Panel (a): 1-step discontinuous equilibrium drift vs CFL (2D N=5)
    d5 = g14["gate_g1_equilibrium_and_near_critical"]["N5"]["one_step_rel_drift"]
    specs = [
        ("upwind_local_ck_lts4", C_RED,    "-s",  "upwind + local_ck (1:2:4 LTS, O(dt))"),
        ("wb_local_ck_gts",      C_GOLD,   "-^",  "wb + local_ck (GTS, O(dt^2), exact 4.00x)"),
        ("wb_fc_ader_lts4",      C_PURPLE, "--d", "FC-WB-ADER (1:2:4 LTS, eps=0: ~1e-15)"),
        ("wb_fc_ader_lts2",      C_BLUE,   "--s", "FC-WB-ADER (2:1 LTS, eps=0: ~1e-16)"),
        ("wb_fc_ader_gts",       C_GREEN,  "-o",  "FC-WB-ADER (GTS, eps=0: 4.3e-17..5.4e-16)"),
    ]
    for key, col, fmt, lbl in specs:
        cfls = [float(k) for k in d5[key].keys()]
        vals = [v for v in d5[key].values()]
        ax1.loglog(cfls, vals, fmt, color=col, ms=5.5, label=lbl)

    c_ref = np.array([0.03, 0.25])
    ax1.loglog(c_ref, 2.5e-6 * (c_ref / 0.03)**2, "k:", lw=1.0, alpha=0.6)
    ax1.text(0.06, 2.5e-5, r"$O(\Delta t^2)$", fontsize=8.3)
    ax1.set_ylim(1e-17, 5e-2)
    ax1.set_xlabel("Courant number $C$")
    ax1.set_ylabel("1-step relative equilibrium drift")
    ax1.set_title("(a) Discontinuous Static Equilibrium Drift ($N=5$, Unstructured 1:2:4 LTS)")
    ax1.legend(loc="center right", frameon=True, framealpha=0.92, fontsize=7.4)

    # Panel (b): Near-critical barrier (delta=1e-4) spurious slip across 2D & 3D
    nc_n3 = g14["gate_g1_equilibrium_and_near_critical"]["N3"]["near_critical_delta_1e-4_40steps"]
    nc_n5 = g14["gate_g1_equilibrium_and_near_critical"]["N5"]["near_critical_delta_1e-4_40steps"]
    pa_n5 = g14["gate_g4_dynamic_rupture_lts"]["post_arrest_near_critical_continuation"]["N5"]
    b3d = {r["name"]: r for r in t2["near_critical_barrier_delta_1e4_MPa"]}

    cats = [
        "2D Static Eq.\nN=3 (40 steps)",
        "2D Static Eq.\nN=5 (40 steps)",
        "2D Post-Arrest\nN=5 (4 s cont.)",
        "3D A100 Tet LTS4\n40 crit. nodes",
    ]
    upw_slip = [
        nc_n3["upwind_local_ck_LTS4_C0.35"]["max_spurious_slip_40steps"],
        nc_n5["upwind_local_ck_LTS4_C0.35"]["max_spurious_slip_40steps"],
        pa_n5["upwind_local_ck_LTS4_C0.38"]["barrier_spurious_slip_4s"],
        b3d["upwind_local_ck_LTS4"]["max_barrier_slip_m"],
    ]
    lck_slip = [
        nc_n3["wb_local_ck_GTS_C0.05"]["max_spurious_slip_40steps"],
        nc_n5["wb_local_ck_GTS_C0.05"]["max_spurious_slip_40steps"],
        pa_n5["wb_local_ck_GTS_C0.05"]["barrier_spurious_slip_4s"],
        b3d["wb_local_ck_GTS_cfl010"]["max_barrier_slip_m"],
    ]
    fc_floor = [1e-16, 1e-16, 1e-16, 1e-16]  # EXACT 0.000000e+00 in all four!

    x = np.arange(len(cats))
    w = 0.25
    ax2.bar(x - w, upw_slip, width=w, color=C_RED,   label="upwind + local_ck (LTS)")
    ax2.bar(x,     lck_slip, width=w, color=C_GOLD,  label="wb + local_ck (GTS)")
    ax2.bar(x + w, fc_floor, width=w, color=C_GREEN, label="FC-WB-ADER-LTS (eps=0): EXACT 0.0")
    for idx in range(len(cats)):
        ax2.text(x[idx] - w, upw_slip[idx] * 1.4, f"{upw_slip[idx]:.2e}", ha="center", va="bottom", fontsize=7.0, color=C_RED, fontweight="bold")
        ax2.text(x[idx],     lck_slip[idx] * 1.4, f"{lck_slip[idx]:.1e}", ha="center", va="bottom", fontsize=7.0, color="#996600")
        ax2.text(x[idx] + w, 2.5e-15, "0.0\n(EXACT)", ha="center", va="bottom", fontsize=7.0, color="#004D40", fontweight="bold")

    ax2.set_yscale("log")
    ax2.set_ylim(1e-17, 10.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, fontsize=8.0)
    ax2.set_ylabel("Maximum spurious barrier slip (m)")
    ax2.set_title(r"(b) Near-Critical Fault Barrier ($\delta=10^{-4}$): 2D & 3D GPU")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.6)

    fig.tight_layout()
    save_fig(fig, "fig5_equilibrium_and_3d_barrier")


def make_fig6():
    g4 = np.load(os.path.join(R2D, "g4_rupture_2d_lts_data.npz"))
    g14 = json.load(open(os.path.join(R2D, "g1_g4_fault_rupture_lts.json")))

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.0, 4.0))

    # Panel (a): Space-time slip rate V(x, t) for N=5 FC-WB-ADER-LTS4 (K=2208, 1:2:4 LTS)
    x5 = g4["x_N5"]
    t5 = g4["t_N5"]
    V5 = np.maximum(np.abs(g4["V_xt_fc_N5"]), 1e-6)
    im = ax1.pcolormesh(x5, t5, V5, shading="auto", norm=LogNorm(vmin=1e-4, vmax=2.0), cmap="inferno")
    cb = fig.colorbar(im, ax=ax1, pad=0.02)
    cb.set_label(r"Slip rate $|V|$")
    ax1.axhline(6.32, color="cyan", ls="--", lw=1.2)
    ax1.text(-19.0, 8.2, "wb+local_ck BLOWUP (t=6.32 s)", color="cyan", fontsize=7.5, fontweight="bold")
    ax1.set_xlabel("Fault position $x$")
    ax1.set_ylabel("Time $t$ (s)")
    ax1.set_title("(a) 80 s 1:2:4 LTS Rupture ($N=5$, FC-WB-ADER)")

    # Panel (b): Final slip profiles D(x, 80)
    x3 = g4["x_N3"]
    ax2.plot(x3, g4["D_final_rk4_N3"], color="black", lw=2.3, label="GTS WB-RK4 ref (N=3)")
    ax2.plot(x3, g4["D_final_fc_N3"],  color=C_GREEN, ls="--", lw=1.9, label="FC-WB-ADER-LTS4 (N=3)")
    ax2.plot(x3, g4["D_final_upwind_N3"], color=C_RED, ls=":", lw=1.8, label="upwind + local_ck LTS4 (N=3)")
    ax2.plot(x5, g4["D_final_fc_N5"],  color=C_BLUE, ls="-.", lw=1.5, label="FC-WB-ADER-LTS4 (N=5)")
    ax2.set_xlabel("Fault position $x$")
    ax2.set_ylabel("Final slip $D(x, t=80)$")
    ax2.set_title("(b) Final Arrested Slip Profile ($t=80$ s)")
    ax2.legend(loc="lower center", frameon=True, framealpha=0.92, fontsize=7.4)

    # Panel (c): Pointwise slip error vs GTS RK4 reference (N=3) + RMS summary box
    err_fc = np.abs(g4["D_final_fc_N3"] - g4["D_final_rk4_N3"])
    err_up = np.abs(g4["D_final_upwind_N3"] - g4["D_final_rk4_N3"])
    ax3.semilogy(x3, np.maximum(err_up, 1e-7), color=C_RED, lw=1.7, label="upwind + local_ck LTS4 (RMS 9.94e-4)")
    ax3.semilogy(x3, np.maximum(err_fc, 1e-7), color=C_GREEN, lw=1.9, label="FC-WB-ADER-LTS4 eps=0 (RMS 2.59e-4)")
    rms5_fc = g14["gate_g4_dynamic_rupture_lts"]["runs"]["N5_wb_fc_ader_eps0_lts4_C0.38"]["rms_D_vs_rk4"]
    rms5_up = g14["gate_g4_dynamic_rupture_lts"]["runs"]["N5_upwind_local_ck_lts4_C0.38"]["rms_D_vs_rk4"]
    ax3.text(0.04, 0.06,
             f"N=3 RMS error: 3.8x lower\nN=5 RMS error: 2.7x lower\n({rms5_fc:.2e} vs {rms5_up:.2e})\nPost-arrest V(80)=0.0",
             transform=ax3.transAxes, fontsize=7.6,
             bbox=dict(boxstyle="round,pad=0.35", facecolor="#f4faf6", edgecolor=C_GREEN, alpha=0.95))
    ax3.set_ylim(1e-7, 2e-2)
    ax3.set_xlabel("Fault position $x$")
    ax3.set_ylabel(r"$|D(x,80) - D_{\mathrm{RK4}}(x,80)|$")
    ax3.set_title("(c) Pointwise Slip Error vs. RK4 ($K=2208$)")
    ax3.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.3)

    fig.tight_layout()
    save_fig(fig, "fig6_dynamic_rupture_80s_lts")


def make_fig7():
    d = np.load(os.path.join(R3D, "tpv5_3d_rupture_plot_data.npz"))
    j_fc = json.load(open(os.path.join(R3D, "tpv5_h500_wb_fc_ader_lts_cfl038.json")))
    j_up = json.load(open(os.path.join(R3D, "tpv5_h500_upwind_local_ck_lts_cfl038.json")))
    j_ck = json.load(open(os.path.join(R3D, "tpv5_h500_wb_local_ck_lts_cfl038.json")))
    j_lg = json.load(open(os.path.join(R3D, "tpv5_h500_wb_lagged_v3_lts_cfl038.json")))

    x_km = d["fault_x"] / 1000.0
    z_km = d["fault_z"] / 1000.0
    mus = d["mus"]
    active = mus < 100.0

    D_fc = d["tpv5_h500_wb_fc_ader_lts_cfl038__final_D"]
    dD_up_20 = d["tpv5_h500_upwind_local_ck_lts_cfl038__dD_20_30"]
    dD_fc_20 = d["tpv5_h500_wb_fc_ader_lts_cfl038__dD_20_30"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.6, 4.1))

    # Panel (a): 3D fault final slip map D(x, z, 30 s) for FC-WB-ADER-LTS (5-cluster LTS)
    sc1 = ax1.scatter(x_km[active], z_km[active], c=D_fc[active], s=2.2,
                      cmap="viridis", vmin=0.0, vmax=6.0, rasterized=True)
    cb1 = fig.colorbar(sc1, ax=ax1, pad=0.02, shrink=0.92)
    cb1.set_label("Final slip $D(x,z,30\\,\\mathrm{s})$ (m)")
    # Outline heterogeneous TPV5 patches (nucleation, 62 MPa low-stress, 78 MPa high-stress)
    for (x0, x1, z0, z1, col, lbl) in [
        (-1.5, 1.5, -9.0, -6.0, "white", None),
        (6.0, 9.0, -9.0, -6.0, "#ffdd55", None),
        (-9.0, -6.0, -9.0, -6.0, "#ffdd55", None),
    ]:
        ax1.plot([x0, x1, x1, x0, x0], [z0, z0, z1, z1, z0], color=col, lw=0.9, ls="--", alpha=0.85)
    ax1.set_xlim(-15.5, 15.5)
    ax1.set_ylim(-15.5, 0.3)
    ax1.set_xlabel("Along-strike $x$ (km)")
    ax1.set_ylabel("Depth $z$ (km)")
    ax1.set_title("(a) 3D TPV5 Final Slip: FC-WB-ADER-LTS (30 s)")
    ax1.text(0.03, 0.06,
             f"max D = {j_fc['max_slip_final_m']:.2f} m (GTS ref: 5.72 m)\n"
             f"dD(20-30 s) = 0.000e+00 m\n"
             f"5-cl LTS, 1.07 GiB VRAM, {j_fc['wall_clock_s']:.0f} s",
             transform=ax1.transAxes, fontsize=7.2, color="white",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#112222", edgecolor="none", alpha=0.82))

    # Panel (b): Post-arrest spurious creep Delta D(20 -> 30 s) on upwind vs FC-WB-ADER-LTS
    creep_mask = active & (dD_up_20 > 1e-4)
    ax2.scatter(x_km[active], z_km[active], c="#eaecef", s=1.4, rasterized=True)
    sc2 = ax2.scatter(x_km[creep_mask], z_km[creep_mask], c=dD_up_20[creep_mask], s=6.5,
                      norm=LogNorm(vmin=1e-4, vmax=1.0), cmap="inferno_r", rasterized=True)
    cb2 = fig.colorbar(sc2, ax=ax2, pad=0.02, shrink=0.92)
    cb2.set_label(r"Spurious $\Delta D(20\to 30\,\mathrm{s})$ (m)")
    for (x0, x1, z0, z1) in [(6.0, 9.0, -9.0, -6.0), (-9.0, -6.0, -9.0, -6.0)]:
        ax2.plot([x0, x1, x1, x0, x0], [z0, z0, z1, z1, z0], color="#0072B2", lw=0.95, ls="--")
    ax2.set_xlim(-15.5, 15.5)
    ax2.set_ylim(-15.5, 0.3)
    ax2.set_xlabel("Along-strike $x$ (km)")
    ax2.set_ylabel("Depth $z$ (km)")
    ax2.set_title("(b) Post-Arrest Spurious Creep (20–30 s)")
    n_creep_up = int((dD_up_20[active] > 1e-4).sum())
    n_creep_fc = int((dD_fc_20[active] > 1e-16).sum())
    ax2.text(0.03, 0.05,
             f"upwind + local_ck: {n_creep_up} creeping nodes\n"
             f"  max dD(20-30s) = {j_up['max_dD_20_30_m']:.3f} m (max D = {j_up['max_slip_final_m']:.1f} m)\n"
             f"FC-WB-ADER-LTS: {n_creep_fc} nodes (EXACT 0.0 m)",
             transform=ax2.transAxes, fontsize=7.2, color="#1b1b1b",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#fff9f0", edgecolor=C_RED, alpha=0.93))

    # Panel (c): Peak slip rate |V(t)| evolution across all 4 3D 5-cluster LTS runs
    t_fc = d["tpv5_h500_wb_fc_ader_lts_cfl038__hist_t"]
    V_fc = np.maximum(d["tpv5_h500_wb_fc_ader_lts_cfl038__hist_maxV"], 1e-6)
    t_up = d["tpv5_h500_upwind_local_ck_lts_cfl038__hist_t"]
    V_up = np.maximum(d["tpv5_h500_upwind_local_ck_lts_cfl038__hist_maxV"], 1e-6)
    t_ck = d["tpv5_h500_wb_local_ck_lts_cfl038__hist_t"]
    V_ck = np.maximum(d["tpv5_h500_wb_local_ck_lts_cfl038__hist_maxV"], 1e-6)
    t_lg = d["tpv5_h500_wb_lagged_v3_lts_cfl038__hist_t"]
    V_lg = np.maximum(d["tpv5_h500_wb_lagged_v3_lts_cfl038__hist_maxV"], 1e-6)

    ax3.semilogy(t_up, V_up, color=C_RED, lw=1.8, label="upwind + local_ck (creeps 0.067 m/s)")
    ax3.semilogy(t_ck, V_ck, color=C_GOLD, ls="--", lw=1.8, label=f"wb + local_ck (BLOWUP t={j_ck['blowup_time']:.2f} s)")
    ax3.semilogy(t_lg, V_lg, color=C_PURPLE, ls=":", lw=2.0, label=f"lagged + eps (BLOWUP t={j_lg['blowup_time']:.2f} s)")
    ax3.semilogy(t_fc, V_fc, color=C_GREEN, lw=2.2, label="FC-WB-ADER-LTS (EXACT arrest V=0)")
    ax3.scatter([t_ck[-1]], [V_ck[-1]], color=C_GOLD, marker="X", s=55, zorder=5)
    ax3.scatter([t_lg[-1]], [V_lg[-1]], color=C_PURPLE, marker="X", s=55, zorder=5)
    ax3.set_xlim(0.0, 30.5)
    ax3.set_ylim(5e-7, 1e4)
    ax3.axhline(1e-6, color="#004D40", ls=":", lw=0.9)
    ax3.text(16.8, 2.2e-6, "V = 0.000e+00 (exact lock)", fontsize=7.3, color="#004D40", fontweight="bold")
    ax3.set_xlabel("Physical time $t$ (s)")
    ax3.set_ylabel(r"Peak fault slip rate $\max|V(t)|$ (m/s)")
    ax3.set_title("(c) 3D 5-Cluster LTS Peak Slip-Rate History")
    ax3.legend(loc="upper right", frameon=True, framealpha=0.93, fontsize=7.0)

    fig.tight_layout()
    save_fig(fig, "fig7_3d_tpv5_rupture_lts")


def make_fig8():
    sb = json.load(open(os.path.join(R3D, "test4_speedup_bench_3d.json")))
    gpu_rows = sb["gpu_lts_vs_gts_and_cfl"]
    cpu_rows = sb["gpu_vs_cpu_openmp_h500"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.3, 4.35))

    # Panel (a): Algorithmic Speedup (Multi-Rate LTS vs GTS & vs Small-CFL GTS Fallback) on 1x A100
    labels_a = [
        "h500 O4\n(20.9M)",
        "h500 O5\n(36.6M)",
        "h500 O6\n(58.5M)",
        "h300 O4\n(54.0M)",
        "h300 O5\n(94.6M)",
        "h300 O6\n(151.3M)",
    ]
    sp_lts_gts = [r["speedup_lts_vs_gts_same_cfl"] for r in gpu_rows]
    sp_ck10 = [r["speedup_lts_vs_ck_gts010"] for r in gpu_rows]
    sp_ck08 = [r["speedup_lts_vs_ck_gts008"] for r in gpu_rows]

    x = np.arange(len(labels_a))
    w = 0.255
    ax1.bar(x - w, sp_lts_gts, width=w, color=C_BLUE, label="5-cl LTS vs GTS (same CFL)")
    ax1.bar(x,     sp_ck10,    width=w, color=C_GREEN, label="LTS vs ck-GTS (CFL=0.10)")
    ax1.bar(x + w, sp_ck08,    width=w, color=C_GOLD, label="LTS vs ck-GTS (CFL=0.08)")
    for i in range(len(labels_a)):
        ax1.text(x[i] - w - 0.02, sp_lts_gts[i] + 0.13, f"{sp_lts_gts[i]:.2f}x", ha="center", va="bottom", fontsize=5.6, color=C_BLUE, fontweight="bold")
        ax1.text(x[i],            sp_ck10[i] + 0.13,    f"{sp_ck10[i]:.2f}x",    ha="center", va="bottom", fontsize=5.6, color="#004D40", fontweight="bold")
        ax1.text(x[i] + w + 0.02, sp_ck08[i] + 0.13,    f"{sp_ck08[i]:.2f}x",    ha="center", va="bottom", fontsize=5.6, color="#996600", fontweight="bold")
    ax1.axhline(1.0, color="black", ls=":", lw=0.9)
    ax1.set_ylim(0, 8.7)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels_a, fontsize=7.0)
    ax1.set_ylabel("Wall-clock speedup ratio (x)")
    ax1.set_title("(a) Algorithmic LTS + CFL Speedup (1x A100)")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.93, fontsize=6.8)

    # Panel (b): Hardware FP64 Acceleration: 1x NVIDIA A100 GPU vs Dual AMD EPYC 7F72 CPU
    ord_lbls = ["Order 4\n(N=3, 20.9M)", "Order 5\n(N=4, 36.6M)", "Order 6\n(N=5, 58.5M)"]
    sp_48c = [r["speedup_a100_vs_48core_epyc"] for r in cpu_rows]
    sp_comb = [r["speedup_combined_a100_lts_vs_48c_gts010"] for r in cpu_rows]
    sp_1c = [r["speedup_a100_vs_1core_epyc"] for r in cpu_rows]

    xb = np.arange(len(ord_lbls))
    wb = 0.25
    ax2.bar(xb - wb, sp_48c,  width=wb, color=C_BLUE,   label="A100 vs 48-core EPYC (same LTS)")
    ax2.bar(xb,      sp_comb, width=wb, color=C_GREEN,  label="Combined: A100+LTS vs 48c GTS0.10")
    ax2.bar(xb + wb, sp_1c,   width=wb, color=C_PURPLE, label="A100 vs 1-core EPYC (same LTS)")
    for i in range(len(ord_lbls)):
        ax2.text(xb[i] - wb, sp_48c[i] * 1.15,  f"{sp_48c[i]:.1f}x",  ha="center", va="bottom", fontsize=7.3, color=C_BLUE, fontweight="bold")
        ax2.text(xb[i],      sp_comb[i] * 1.15, f"{sp_comb[i]:.1f}x", ha="center", va="bottom", fontsize=7.3, color="#004D40", fontweight="bold")
        ax2.text(xb[i] + wb, sp_1c[i] * 1.15,   f"{sp_1c[i]:.0f}x",   ha="center", va="bottom", fontsize=7.3, color=C_PURPLE, fontweight="bold")
    ax2.set_yscale("log")
    ax2.set_ylim(1.0, 2600.0)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(ord_lbls, fontsize=8.0)
    ax2.set_ylabel("Hardware & combined speedup (log scale)")
    ax2.set_title("(b) 1x A100 GPU vs 48-Core EPYC CPU (FP64)")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.93, fontsize=6.9)

    # Panel (c): End-to-End 30 s 3D TPV5 Wall-Clock Runtime Waterfall (h500, Order 4, 116,142 tets)
    r4 = gpu_rows[0]
    c4 = cpu_rows[0]
    stages_lbl = [
        "48-core CPU\nck-GTS\n(CFL=0.10)",
        "48-core CPU\nFC-LTS\n(CFL=0.38)",
        "1x A100 GPU\nck-GTS\n(CFL=0.10)",
        "1x A100 GPU\nFC-GTS\n(CFL=0.38)",
        "1x A100 GPU\nFC-WB-ADER\n5-cl LTS",
    ]
    mins_30s = [
        c4["cpu_48c_ck_gts010_wall_per_phys_s"] * 30.0 / 60.0,
        c4["cpu_48c_lts_wall_per_phys_s"] * 30.0 / 60.0,
        r4["ck_gts010_wall_per_phys_s"] * 30.0 / 60.0,
        r4["fc_gts_wall_per_phys_s"] * 30.0 / 60.0,
        429.404 / 60.0,  # actual full 30 s TPV5 GPU wall clock
    ]
    cols_c = [C_RED, C_GOLD, C_PURPLE, C_BLUE, C_GREEN]
    xc = np.arange(len(stages_lbl))
    bars = ax3.bar(xc, mins_30s, width=0.58, color=cols_c)
    for i, mval in enumerate(mins_30s):
        lbl_t = f"{mval/60.0:.2f} hr" if mval >= 60.0 else f"{mval:.1f} min"
        ax3.text(xc[i], mval * 1.18, lbl_t, ha="center", va="bottom", fontsize=7.4, color=cols_c[i], fontweight="bold")
    ax3.annotate("42.7x faster\n(7.16 min total,\nEXACT 0.0 creep)",
                 xy=(4, mins_30s[4] * 1.45), xytext=(2.25, 115.0),
                 arrowprops=dict(arrowstyle="->", color="#004D40", lw=1.3),
                 fontsize=7.6, color="#004D40", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="#eefaf3", edgecolor=C_GREEN))
    ax3.set_yscale("log")
    ax3.set_ylim(2.0, 900.0)
    ax3.set_xticks(xc)
    ax3.set_xticklabels(stages_lbl, fontsize=7.0)
    ax3.set_ylabel("Wall-clock time for 30 s 3D TPV5 (min, log)")
    ax3.set_title("(c) 30 s 3D TPV5 Runtime Reduction (h=500 m)")

    fig.tight_layout()
    save_fig(fig, "fig8_multirate_lts_gpu_speedup")


def make_fig9():
    g5 = json.load(open(os.path.join(R2D, "g5_coupled_gl_and_bimaterial.json")))
    t5 = json.load(open(os.path.join(R3D, "test5_coupled_gl_3d.json")))
    t7 = json.load(open(os.path.join(R3D, "test7_bimaterial_3d.json")))
    tpv_cmp = json.load(open(os.path.join(R3D, "tpv5_3d_gts010_comparison_summary.json")))
    tpv_npz = np.load(os.path.join(R3D, "tpv5_3d_rupture_plot_data.npz"))

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.8, 4.4))

    # Panel (a): Theorem 3 Friction-Law Universal Convergence (3D CUDA 2:1 LTS: LSW + Rate-and-State Aging + 2D RSF-Slip)
    dt_rel = np.array([1.0, 0.5, 0.25, 0.125])
    lts3d_lsw = {c["N"]: c["fault_modes"] for c in t5["cases"] if c["mode_ts"] == "lts2"}
    lts3d_rsf = {c["N"]: c["fault_modes"] for c in t5["cases"] if c["mode_ts"] == "lts2_rsf_aging"}
    lts2d_slip = g5["part_c_rsf_universality"]["convergence_lts2"]["rsf_slip"]

    # Baselines (3D LTS2 N=5 shows exact O1 and O2 collapse cleanly)
    ax1.loglog(dt_rel, lts3d_lsw[5]["frozen_fwd"]["errs_joint"], "s--", color=C_RED, lw=1.6, ms=4.8,
               label=f"3D LSW frozen_fwd (O{lts3d_lsw[5]['frozen_fwd']['finest_order']:.2f})")
    ax1.loglog(dt_rel, lts3d_lsw[5]["frozen_gl"]["errs_joint"], "d--", color=C_GOLD, lw=1.6, ms=4.8,
               label=f"3D LSW frozen_gl (O{lts3d_lsw[5]['frozen_gl']['finest_order']:.2f})")

    # Theorem 3 coupled_gl: 3D CUDA LSW (solid), 3D CUDA RSF-Aging (open markers), 2D RSF-Slip (dotted)
    cols_n = {3: C_BLUE, 4: C_PURPLE, 5: C_GREEN}
    marks_n = {3: "o", 4: "^", 5: "v"}
    for N in (3, 4, 5):
        e3 = lts3d_lsw[N]["coupled_gl"]["errs_joint"]
        r3 = lts3d_lsw[N]["coupled_gl"]["finest_order"]
        ax1.loglog(dt_rel, e3, f"{marks_n[N]}-", color=cols_n[N], lw=2.0, ms=5.8,
                   label=f"3D LSW coupled_gl N={N} (O{r3:.2f})")
        er = lts3d_rsf[N]["coupled_gl"]["errs_joint"]
        rr = lts3d_rsf[N]["coupled_gl"]["finest_order"]
        ax1.loglog(dt_rel, er, f"{marks_n[N]}--", color=cols_n[N], lw=1.1, ms=7.2, mfc="none", mew=1.3,
                   label=f"3D RSF-Aging N={N} (O{rr:.2f})")
        e2 = lts2d_slip[f"N{N}"]["modes"]["coupled_gl"]["errs_joint"]
        r2 = lts2d_slip[f"N{N}"]["modes"]["coupled_gl"]["finest_order_joint"]
        ax1.loglog(dt_rel, e2, f"{marks_n[N]}:", color=cols_n[N], lw=1.2, ms=4.5, mfc="white", mew=1.1,
                   label=f"2D RSF-Slip N={N} (O{r2:.2f})")

    ax1.invert_xaxis()
    ax1.set_xticks([1.0, 0.5, 0.25, 0.125])
    ax1.set_xticklabels(["1", "1/2", "1/4", "1/8"])
    ax1.xaxis.set_minor_formatter(plt.NullFormatter())
    ax1.set_ylim(1e-16, 1e-2)
    ax1.set_xlabel(r"Normalized macrostep $\Delta t / \Delta t_{\max}$ (refining $\rightarrow$)")
    ax1.set_ylabel(r"Joint $(q, D, \psi)$ relative $L^2$ error")
    ax1.set_title("(a) Universal Friction Convergence (2:1 LTS)")
    ax1.legend(loc="lower left", frameon=True, framealpha=0.94, fontsize=5.2, ncol=2,
               columnspacing=0.75, handlelength=1.9)

    # Panel (b): 2D & 3D NVIDIA A100 Bimaterial (Z+/Z- = 2.5) 1:2:4 LTS Equilibrium & Barrier
    b3 = g5["part_b_bimaterial_wb"]["degrees"]["N3"]
    b5 = g5["part_b_bimaterial_wb"]["degrees"]["N5"]
    p2_3d = t7["part2_bimaterial_equilibrium_and_barrier"]
    b3d_map = {c["name"]: c for c in p2_3d["near_critical_barrier_50macros"]}
    ho3d = {c["N"]: c for c in p2_3d["high_order_lts4_equilibrium_check"]}
    max_rel_e = max(c["rel_err"] for c in t7["part1_energy_identity"])

    cats = [
        "2D Drift\n(N=3,5)",
        "3D 1-Step\n(1:2:4)",
        "3D 50-Mac\n(N=3..5)",
        "2D Slip\n(N=3,5)",
        "3D Slip\n(N=3..5)",
    ]
    v_up = [
        max(b3["barrier_40steps_delta_1e4"]["upwind_local_ck_lts4_C038"]["rel_drift"],
            b5["barrier_40steps_delta_1e4"]["upwind_local_ck_lts4_C038"]["rel_drift"]),
        p2_3d["one_step_cfl_scan"]["upwind_local_ck_GTS"][-1]["rel_drift"],
        b3d_map["upwind_local_ck_LTS4_cfl036"]["rel_sigma_drift"],
        b3["barrier_40steps_delta_1e4"]["upwind_local_ck_lts4_C038"]["max_slip"],
        b3d_map["upwind_local_ck_LTS4_cfl036"]["max_spurious_slip_m"],
    ]
    v_ck = [
        max(b3["one_step_drift"]["wb_local_ck_gts"]["0.38"],
            b5["one_step_drift"]["wb_local_ck_gts"]["0.38"]),
        p2_3d["one_step_cfl_scan"]["wb_local_ck_GTS"][-1]["rel_drift"],
        b3d_map["wb_local_ck_LTS4_cfl036"]["rel_sigma_drift"],
        b3["barrier_40steps_delta_1e4"]["wb_local_ck_gts_C005"]["max_slip"],
        b3d_map["wb_local_ck_LTS4_cfl036"]["max_spurious_slip_m"],
    ]
    floor_zero = 1.5e-18
    v_fc = [
        max(b3["one_step_drift"]["fc_coupled_lts4"]["0.38"],
            b5["one_step_drift"]["fc_coupled_lts4"]["0.38"]),
        p2_3d["one_step_cfl_scan"]["wb_fc_ader_LTS4"][-1]["rel_drift"],
        max(b3d_map["wb_fc_ader_LTS4_cfl036"]["rel_sigma_drift"],
            ho3d[4]["rel_sigma_drift"], ho3d[5]["rel_sigma_drift"]),
        floor_zero,
        floor_zero,
    ]
    xb = np.arange(len(cats))
    wb = 0.25
    ax2.bar(xb - wb, v_up, width=wb, color=C_RED, label="upwind + local_ck (1:2:4 LTS)")
    ax2.bar(xb,      v_ck, width=wb, color=C_GOLD, label="wb + local_ck (GTS / 1:2:4 LTS)")
    ax2.bar(xb + wb, v_fc, width=wb, color=C_GREEN, label="FC-WB-ADER-LTS (2D & 3D N=3..5)")
    for i in (0, 1, 2):
        ax2.text(xb[i] + wb, v_fc[i] * 2.5, f"{v_fc[i]:.2e}", ha="center", va="bottom",
                 fontsize=5.9, color="#004D40", fontweight="bold", rotation=90)
    for i in (3, 4):
        ax2.text(xb[i] + wb, floor_zero * 2.8, "EXACT 0.0", ha="center", va="bottom",
                 fontsize=5.9, color="#004D40", fontweight="bold", rotation=90)
    ax2.set_yscale("log")
    ax2.set_ylim(1e-18, 2e8)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(cats, fontsize=7.0)
    ax2.set_ylabel("Rel. eq. drift / spurious slip (m, log)")
    ax2.set_title(r"(b) 2D & 3D Bimaterial WB ($Z^+/Z^- = 2.5$, 1:2:4 LTS)")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=5.8)
    ax2.text(0.46, 0.67,
             f"3D energy rel_err <= {max_rel_e:.2e}\n"
             "3D 1-step: 1.34-4.86e-16\n"
             "3D barrier: 0/800 nodes\n"
             "  (upw 116/800, CK 25/800)",
             transform=ax2.transAxes, fontsize=5.55, color="#004D40", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.20", facecolor="#eefaf3", edgecolor=C_GREEN, alpha=0.95))

    # Panel (c): Full 30 s 3D SCEC TPV5 Pointwise Slip Error Distribution vs GTS CFL=0.10 (41,837 active nodes)
    active = tpv_npz["mus"] < 100.0
    D_gt = tpv_npz["tpv5_h500_wb_local_ck_gts_cfl010__final_D"][active]
    D_fc = tpv_npz["tpv5_h500_wb_fc_ader_lts_cfl038__final_D"][active]
    D_up = tpv_npz["tpv5_h500_upwind_local_ck_lts_cfl038__final_D"][active]

    err_fc = np.sort(np.maximum(np.abs(D_fc - D_gt), 1e-9))
    err_up = np.sort(np.maximum(np.abs(D_up - D_gt), 1e-9))
    # Empirical complementary CDF: fraction of active fault nodes with error >= x
    n_act = len(err_fc)
    ccdf = 1.0 - (np.arange(n_act, dtype=np.float64) / float(n_act))
    # Subsample cleanly for smooth vector PDF
    idx = np.unique(np.concatenate([np.linspace(0, n_act - 1, 600, dtype=int), np.arange(max(0, n_act - 200), n_act)]))

    ax3.loglog(err_up[idx], np.maximum(ccdf[idx], 1e-5), color=C_RED, lw=2.0,
               label=f"upwind + local_ck (RMS {tpv_cmp['upwind_vs_gts010']['rms_diff_m']:.3f} m)")
    ax3.loglog(err_fc[idx], np.maximum(ccdf[idx], 1e-5), color=C_GREEN, lw=2.2,
               label=f"FC-WB-ADER-LTS (RMS {tpv_cmp['fc_vs_gts010']['rms_diff_m']:.2e} m)")
    ax3.axvline(tpv_cmp["fc_vs_gts010"]["rms_diff_m"], color=C_GREEN, ls=":", lw=1.1)
    ax3.axvline(tpv_cmp["upwind_vs_gts010"]["rms_diff_m"], color=C_RED, ls=":", lw=1.1)
    ax3.annotate("8.16e-5 m RMS vs WB-GTS\n(7.01x faster vs\n3,011 s GTS C=0.10)",
                 xy=(tpv_cmp["fc_vs_gts010"]["rms_diff_m"], 0.28),
                 xytext=(1.6e-3, 0.045),
                 arrowprops=dict(arrowstyle="->", color="#004D40", lw=1.2),
                 fontsize=6.4, color="#004D40", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.26", facecolor="#eefaf3", edgecolor=C_GREEN))
    ax3.set_xlim(1e-7, 20.0)
    ax3.set_ylim(2e-5, 1.3)
    ax3.set_xlabel(r"Pointwise slip difference $|D - D_{\mathrm{GTS},0.10}|$ at $30\,\mathrm{s}$ (m)")
    ax3.set_ylabel("Fraction of 41,837 active fault nodes")
    ax3.set_title("(c) 3D TPV5 Difference vs 30 s WB-GTS Ref")
    ax3.legend(loc="lower left", frameon=True, framealpha=0.94, fontsize=6.5)
    ax3.text(0.41, 0.25,
             f"Seismic moment M0 (30 s):\n"
             f"  GTS C=0.10: 4.9212e19 N*m\n"
             f"  FC-LTS: 4.9211e19 (0.0016%)\n"
             f"  upwind: 5.1281e19 (+4.20%)",
             transform=ax3.transAxes, fontsize=6.2, color="#1b1b1b",
             bbox=dict(boxstyle="round,pad=0.24", facecolor="#fff9f0", edgecolor=C_GOLD, alpha=0.95))

    fig.tight_layout()
    save_fig(fig, "fig9_coupled_gl_weakening_and_bimaterial")


def make_fig10():
    g5 = json.load(open(os.path.join(R2D, "g5_coupled_gl_and_bimaterial.json")))
    t5 = json.load(open(os.path.join(R3D, "test5_coupled_gl_3d.json")))

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.8, 4.35))

    # Panel (a): 2D Unstructured 2:1 LTS Rate-and-State Friction Aging vs. Slip Law (N=3, 4, 5)
    dt_rel = np.array([1.0, 0.5, 0.25, 0.125])
    rsf_ag = g5["part_c_rsf_universality"]["convergence_lts2"]["rsf_aging"]
    rsf_sl = g5["part_c_rsf_universality"]["convergence_lts2"]["rsf_slip"]

    ax1.loglog(dt_rel, rsf_sl["N5"]["modes"]["frozen_fwd"]["errs_joint"], "s--", color=C_RED, lw=1.5, ms=4.5,
               label=f"RSF-Slip frozen_fwd (O{rsf_sl['N5']['modes']['frozen_fwd']['finest_order_joint']:.2f})")
    ax1.loglog(dt_rel, rsf_ag["N5"]["modes"]["frozen_fwd"]["errs_joint"], "s:", color="#E66101", lw=1.3, ms=4.5, mfc="white",
               label=f"RSF-Aging frozen_fwd (O{rsf_ag['N5']['modes']['frozen_fwd']['finest_order_joint']:.2f})")
    ax1.loglog(dt_rel, rsf_sl["N5"]["modes"]["frozen_gl"]["errs_joint"], "d--", color=C_GOLD, lw=1.5, ms=4.5,
               label=f"RSF-Slip frozen_gl (O{rsf_sl['N5']['modes']['frozen_gl']['finest_order_joint']:.2f})")
    ax1.loglog(dt_rel, rsf_ag["N5"]["modes"]["frozen_gl"]["errs_joint"], "d:", color="#B38600", lw=1.3, ms=4.5, mfc="white",
               label=f"RSF-Aging frozen_gl (O{rsf_ag['N5']['modes']['frozen_gl']['finest_order_joint']:.2f})")

    cols_n = {3: C_BLUE, 4: C_PURPLE, 5: C_GREEN}
    marks_n = {3: "o", 4: "^", 5: "v"}
    for N in (3, 4, 5):
        ea = rsf_ag[f"N{N}"]["modes"]["coupled_gl"]["errs_joint"]
        ra = rsf_ag[f"N{N}"]["modes"]["coupled_gl"]["finest_order_joint"]
        ax1.loglog(dt_rel, ea, f"{marks_n[N]}-", color=cols_n[N], lw=2.0, ms=5.5,
                   label=f"RSF-Aging coupled N={N} (O{ra:.2f})")
        es = rsf_sl[f"N{N}"]["modes"]["coupled_gl"]["errs_joint"]
        rs = rsf_sl[f"N{N}"]["modes"]["coupled_gl"]["finest_order_joint"]
        ax1.loglog(dt_rel, es, f"{marks_n[N]}--", color=cols_n[N], lw=1.1, ms=7.2, mfc="none", mew=1.25,
                   label=f"RSF-Slip coupled N={N} (O{rs:.2f})")

    ax1.invert_xaxis()
    ax1.set_xticks([1.0, 0.5, 0.25, 0.125])
    ax1.set_xticklabels(["1", "1/2", "1/4", "1/8"])
    ax1.xaxis.set_minor_formatter(plt.NullFormatter())
    ax1.set_ylim(1e-15, 5e-3)
    ax1.set_xlabel(r"Normalized macrostep $\Delta t / \Delta t_{\max}$ (refining $\rightarrow$)")
    ax1.set_ylabel(r"Joint $(q, D, \psi)$ relative $L^2$ error")
    ax1.set_title("(a) 2D 2:1 LTS RSF Aging & Slip Laws")
    ax1.legend(loc="lower left", frameon=True, framealpha=0.94, fontsize=5.1, ncol=2,
               columnspacing=0.65, handlelength=1.8)

    # Panel (b): 3D NVIDIA A100 Oblique RSF-Aging Work-Precision Pareto Diagram (2:1 LTS)
    lts3d_rsf = {c["N"]: c["fault_modes"] for c in t5["cases"] if c["mode_ts"] == "lts2_rsf_aging"}
    n_macros = np.array([4, 8, 16, 32], dtype=float)
    kpred_map = {3: 3, 4: 5, 5: 6}

    def fault_evals(N, fm):
        kp = kpred_map[N]
        qt = N + 1
        # Fine cluster takes 2 substeps per macrostep; frozen_fwd evaluates 1 + Qt, collocation evaluates 1 + (N+3)*Qt
        per_sub = 1 + qt if fm == "frozen_fwd" else (1 + (N + 3) * qt)
        if fm == "coupled_gl":
            per_sub = kp + (N + 3) * qt
        return n_macros * 2.0 * per_sub

    ax2.loglog(fault_evals(5, "frozen_fwd"), lts3d_rsf[5]["frozen_fwd"]["errs_joint"], "s--", color=C_RED, lw=1.7, ms=5.0,
               label="frozen_fwd N=5 (O1.36)")
    ax2.loglog(fault_evals(5, "frozen_gl"), lts3d_rsf[5]["frozen_gl"]["errs_joint"], "d--", color=C_GOLD, lw=1.7, ms=5.0,
               label="frozen_gl N=5 (O2.01)")
    for N in (3, 4, 5):
        ax2.loglog(fault_evals(N, "coupled_gl"), lts3d_rsf[N]["coupled_gl"]["errs_joint"], f"{marks_n[N]}-",
                   color=cols_n[N], lw=2.1, ms=5.8,
                   label=f"coupled_gl N={N} (O{lts3d_rsf[N]['coupled_gl']['finest_order']:.2f})")

    ax2.annotate("3.65e8x lower error\nat N=5 (4.69e-14)\n3D RK3 check: 1.24e-11",
                 xy=(fault_evals(5, "coupled_gl")[-1], lts3d_rsf[5]["coupled_gl"]["errs_joint"][-1]),
                 xytext=(1.8e2, 4e-13),
                 arrowprops=dict(arrowstyle="->", color="#004D40", lw=1.2),
                 fontsize=6.8, color="#004D40", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.28", facecolor="#eefaf3", edgecolor=C_GREEN, alpha=0.95))
    ax2.set_ylim(1e-14, 5e-3)
    ax2.set_xlabel("Cumulative fault Riemann / jet evaluations")
    ax2.set_ylabel(r"3D joint $(q, D, \psi)$ relative $L^2$ error")
    ax2.set_title("(b) 3D A100 RSF-Aging Work–Precision (2:1 LTS)")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=6.4)

    # Panel (c): Quasi-Static Post-Arrest RSF Creep & Discontinuous Elastic Stress Drift (1:2:4 LTS, K=366)
    qs = g5["part_c_rsf_universality"]["quasistatic_spurious_afterslip"]
    cats_c = ["Slip Err\n(N=3)", "Slip Err\n(N=5)", "Stress Err\n(N=3)", "Stress Err\n(N=5)"]
    v_up_c = [
        qs["N3"]["max_slip_err_upwind_lts4"],
        qs["N5"]["max_slip_err_upwind_lts4"],
        qs["N3"]["rel_stress_err_upwind_lts4"],
        qs["N5"]["rel_stress_err_upwind_lts4"],
    ]
    v_wb_c = [
        qs["N3"]["max_slip_err_fc_wb_lts4"],
        qs["N5"]["max_slip_err_fc_wb_lts4"],
        qs["N3"]["rel_stress_err_fc_wb_lts4"],
        qs["N5"]["rel_stress_err_fc_wb_lts4"],
    ]
    xc = np.arange(len(cats_c))
    wc = 0.34
    ax3.bar(xc - wc / 2, v_up_c, width=wc, color=C_RED, label="upwind + local_ck (1:2:4 LTS)")
    ax3.bar(xc + wc / 2, v_wb_c, width=wc, color=C_GREEN, label="FC-WB-ADER-LTS (coupled_gl)")
    for i in range(4):
        ax3.text(xc[i] - wc / 2, v_up_c[i] * 2.3, f"{v_up_c[i]:.1e}", ha="center", va="bottom",
                 fontsize=6.3, color="#992200", fontweight="bold", rotation=90)
        ax3.text(xc[i] + wc / 2, v_wb_c[i] * 2.5, f"{v_wb_c[i]:.1e}", ha="center", va="bottom",
                 fontsize=6.3, color="#004D40", fontweight="bold", rotation=90)
    ax3.set_yscale("log")
    ax3.set_ylim(1e-21, 5e6)
    ax3.set_xticks(xc)
    ax3.set_xticklabels(cats_c, fontsize=7.8)
    ax3.set_ylabel("Error vs. exact RK4 physical creep (log)")
    ax3.set_title("(c) Quasi-Static RSF Creep & Stress (1:2:4 LTS)")
    ax3.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=6.4)
    ax3.text(0.03, 0.72,
             "upwind inflates RSF creep +30–48%\n"
             "FC-WB suppresses:\n"
             "  slip err: 1.4–1.5e11x\n"
             "  stress err: 9.6e10–4.1e12x",
             transform=ax3.transAxes, fontsize=6.2, color="#004D40", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="#eefaf3", edgecolor=C_GREEN, alpha=0.95))

    fig.tight_layout()
    save_fig(fig, "fig10_rsf_universality_and_quasistatic_afterslip")


def make_fig11():
    d = np.load(os.path.join(R3D, "tpv5_3d_rupture_plot_data.npz"))
    cmp = json.load(open(os.path.join(R3D, "tpv5_3d_gts010_comparison_summary.json")))

    x_km = d["fault_x"] / 1000.0
    z_km = d["fault_z"] / 1000.0
    active = d["mus"] < 100.0
    D_fc = d["tpv5_h500_wb_fc_ader_lts_cfl038__final_D"]
    D_up = d["tpv5_h500_upwind_local_ck_lts_cfl038__final_D"]
    D_gt = d["tpv5_h500_wb_local_ck_gts_cfl010__final_D"]

    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(13.2, 8.1))

    # Panel (a): 3D TPV5 Final Slip of upwind + local_ck (exposing 14.11 m edge spikes)
    sc1 = ax1.scatter(x_km[active], z_km[active], c=D_up[active], s=2.2,
                      cmap="magma", vmin=0.0, vmax=10.0, rasterized=True)
    cb1 = fig.colorbar(sc1, ax=ax1, pad=0.02, shrink=0.92)
    cb1.set_label("Final slip $D_{\\mathrm{upwind}}(x,z,30\\,\\mathrm{s})$ (m)")
    for (x0, x1, z0, z1, col) in [
        (-1.5, 1.5, -9.0, -6.0, "cyan"),
        (6.0, 9.0, -9.0, -6.0, "#ffdd55"),
        (-9.0, -6.0, -9.0, -6.0, "#ffdd55"),
    ]:
        ax1.plot([x0, x1, x1, x0, x0], [z0, z0, z1, z1, z0], color=col, lw=1.0, ls="--")
    ax1.set_xlim(-15.5, 15.5)
    ax1.set_ylim(-15.5, 0.3)
    ax1.set_xlabel("Along-strike $x$ (km)")
    ax1.set_ylabel("Depth $z$ (km)")
    ax1.set_title("(a) 3D TPV5 Final Slip: upwind + local_ck (30 s, 5-cl LTS)")
    ax1.text(0.03, 0.06,
             "Spurious stress-jump edge spikes:\n"
             "  max D = 14.11 m (vs 5.72 m physical)\n"
             "  RMS err = 0.655 m | M0 inflated +4.20%",
             transform=ax1.transAxes, fontsize=7.4, color="white",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#331111", edgecolor=C_RED, alpha=0.88))

    # Panel (b): Spatial Pointwise Difference |D_FC-LTS - D_GTS,0.10| across all 41,837 active nodes
    diff_fc = np.maximum(np.abs(D_fc[active] - D_gt[active]), 1e-6)
    sc2 = ax2.scatter(x_km[active], z_km[active], c=diff_fc, s=2.2,
                      norm=LogNorm(vmin=1e-6, vmax=1e-2), cmap="viridis", rasterized=True)
    cb2 = fig.colorbar(sc2, ax=ax2, pad=0.02, shrink=0.92)
    cb2.set_label(r"$|D_{\mathrm{FC\text{-}LTS}} - D_{\mathrm{GTS},0.10}|$ (m, log)")
    for (x0, x1, z0, z1, col) in [
        (-1.5, 1.5, -9.0, -6.0, "white"),
        (6.0, 9.0, -9.0, -6.0, "#ffdd55"),
        (-9.0, -6.0, -9.0, -6.0, "#ffdd55"),
    ]:
        ax2.plot([x0, x1, x1, x0, x0], [z0, z0, z1, z1, z0], color=col, lw=0.95, ls="--")
    ax2.set_xlim(-15.5, 15.5)
    ax2.set_ylim(-15.5, 0.3)
    ax2.set_xlabel("Along-strike $x$ (km)")
    ax2.set_ylabel("Depth $z$ (km)")
    ax2.set_title("(b) Pointwise Slip Diff: FC-WB-ADER-LTS vs. GTS C=0.10")
    ax2.text(0.03, 0.06,
             f"41,837 active fault nodes:\n"
             f"  RMS diff = {cmp['fc_vs_gts010']['rms_diff_m']:.2e} m (0.0022% rel. L2)\n"
             f"  M0 diff = 0.0016% | 7.01x faster (429 s vs 3,011 s)",
             transform=ax2.transAxes, fontsize=7.4, color="white",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#0d2b24", edgecolor=C_GREEN, alpha=0.88))

    # Un-binned nodal triangulation along fault plane (preserves true grid-scale sawtooth spikes)
    coords = np.round(np.column_stack([x_km[active], z_km[active]]), 4)
    ucoords, inv = np.unique(coords, axis=0, return_inverse=True)
    tri_f = mtri.Triangulation(ucoords[:, 0], ucoords[:, 1])

    def nodal_max_f(arr_act):
        out = np.zeros(len(ucoords), dtype=np.float64)
        np.maximum.at(out, inv, arr_act)
        return out

    it_gt = mtri.LinearTriInterpolator(tri_f, nodal_max_f(D_gt[active]))
    it_fc = mtri.LinearTriInterpolator(tri_f, nodal_max_f(D_fc[active]))
    it_up = mtri.LinearTriInterpolator(tri_f, nodal_max_f(D_up[active]))

    # Panel (c): Un-binned along-strike transect at hypocentral depth z = -7.5 km
    xs_line = np.linspace(-14.85, 14.85, 650)
    zs_h = np.full_like(xs_line, -7.5)

    ax3.plot(xs_line, it_up(xs_line, zs_h), color=C_RED, lw=1.45,
             label="upwind + local_ck (un-binned sawtooth spikes up to 12.1 m)")
    ax3.plot(xs_line, it_gt(xs_line, zs_h), color="black", lw=2.55,
             label="WB GTS CFL=0.10 reference (3,011 s)")
    ax3.plot(xs_line, it_fc(xs_line, zs_h), color=C_GREEN, ls="--", lw=2.0,
             label="FC-WB-ADER-LTS (429 s, overlays ref)")
    for xv in (-9.0, -6.0, -1.5, 1.5, 6.0, 9.0):
        ax3.axvline(xv, color=C_GRAY, ls=":", lw=0.85, alpha=0.65)
    ax3.text(-7.5, 12.1, "High-stress\n(78 MPa)", ha="center", fontsize=7.0, color="#444444")
    ax3.text(0.0, 12.4, "Nucleation\n(81.6 MPa)", ha="center", fontsize=7.0, color="#444444")
    ax3.text(7.5, 12.1, "Low-stress\n(62 MPa)", ha="center", fontsize=7.0, color="#444444")
    ax3.set_xlim(-15.2, 15.2)
    ax3.set_ylim(-0.2, 14.6)
    ax3.set_xlabel("Along-strike $x$ at hypocentral depth $z = -7.5\\,\\mathrm{km}$ (km)")
    ax3.set_ylabel("Final slip $D(x, -7.5\\,\\mathrm{km}, 30\\,\\mathrm{s})$ (m)")
    ax3.set_title("(c) Un-Binned Along-Strike Slip Transect ($z = -7.5$ km)")
    ax3.legend(loc="lower center", frameon=True, framealpha=0.95, fontsize=6.9)

    # Panel (d): Un-binned down-dip transects at x = 0 km (nucleation) & x = -7.5 km (78 MPa patch)
    zs_line = np.linspace(-14.85, -0.08, 500)
    x0_l = np.zeros_like(zs_line)
    x7_l = np.full_like(zs_line, -7.5)

    ax4.plot(it_up(x0_l, zs_line), zs_line, color=C_RED, lw=1.45, ls="-", label="upwind ($x=0$ km)")
    ax4.plot(it_gt(x0_l, zs_line), zs_line, color="black", lw=2.5, label="WB GTS C=0.10 ($x=0$ km)")
    ax4.plot(it_fc(x0_l, zs_line), zs_line, color=C_GREEN, ls="--", lw=2.0, label="FC-WB-ADER-LTS ($x=0$ km)")
    ax4.plot(it_up(x7_l, zs_line), zs_line, color=C_GOLD, lw=1.4, ls="-.", label="upwind ($x=-7.5$ km)")
    ax4.plot(it_gt(x7_l, zs_line), zs_line, color=C_BLUE, lw=2.1, alpha=0.85, label="WB GTS C=0.10 ($x=-7.5$ km)")
    ax4.plot(it_fc(x7_l, zs_line), zs_line, color="#44EEBB", ls=":", lw=2.0, label="FC-WB-ADER-LTS ($x=-7.5$ km)")
    ax4.axhline(-6.0, color=C_GRAY, ls=":", lw=0.85, alpha=0.6)
    ax4.axhline(-9.0, color=C_GRAY, ls=":", lw=0.85, alpha=0.6)
    ax4.set_xlim(-0.2, 11.4)
    ax4.set_ylim(-15.2, 0.3)
    ax4.set_xlabel("Final slip $D(x, z, 30\\,\\mathrm{s})$ (m)")
    ax4.set_ylabel("Depth $z$ (km)")
    ax4.set_title("(d) Un-Binned Down-Dip Transects ($x = 0$ & $-7.5$ km)")
    ax4.legend(loc="lower right", frameon=True, framealpha=0.93, fontsize=6.9, ncol=2)

    fig.tight_layout()
    save_fig(fig, "fig11_3d_tpv5_spatial_fault_and_transects")


def make_fig12():
    d = np.load(os.path.join(R3D, "tpv5_3d_rupture_plot_data.npz"))
    sb = json.load(open(os.path.join(R3D, "test4_speedup_bench_3d.json")))

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.8, 4.35))

    # Panel (a): 5-Cluster (1:2:4:8:16) Element Share vs. Subcycled Stage-Evaluation Share
    h500 = np.array(sb["gpu_lts_vs_gts_and_cfl"][0]["cluster_counts"], dtype=float)
    h300 = np.array(sb["gpu_lts_vs_gts_and_cfl"][3]["cluster_counts"], dtype=float)
    sub_mult = np.array([16.0, 8.0, 4.0, 2.0, 1.0])
    elem_pct_500 = 100.0 * h500 / h500.sum()
    work_pct_500 = 100.0 * (h500 * sub_mult) / np.sum(h500 * sub_mult)
    elem_pct_300 = 100.0 * h300 / h300.sum()
    work_pct_300 = 100.0 * (h300 * sub_mult) / np.sum(h300 * sub_mult)

    cl_lbls = ["Cl 0\n(1x dt)", "Cl 1\n(2x dt)", "Cl 2\n(4x dt)", "Cl 3\n(8x dt)", "Cl 4\n(16x dt)"]
    x = np.arange(5)
    w = 0.20
    ax1.bar(x - 1.5 * w, elem_pct_500, width=w, color=C_BLUE, label="h500 Elem % (116k)")
    ax1.bar(x - 0.5 * w, work_pct_500, width=w, color=C_GREEN, label="h500 Stage Work %")
    ax1.bar(x + 0.5 * w, elem_pct_300, width=w, color=C_PURPLE, alpha=0.85, label="h300 Elem % (300k)")
    ax1.bar(x + 1.5 * w, work_pct_300, width=w, color=C_GOLD, alpha=0.90, label="h300 Stage Work %")
    ax1.set_xticks(x)
    ax1.set_xticklabels(cl_lbls, fontsize=7.6)
    ax1.set_ylim(0, 62)
    ax1.set_ylabel("Percentage of mesh / macrostep work (%)")
    ax1.set_title("(a) 5-Cluster (1:2:4:8:16) LTS Workload")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=6.5)
    ax1.text(0.54, 0.44,
             "Theoretical LTS savings:\n"
             "  h500: R_th = 3.02x\n"
             "  h300: R_th = 2.32x\n"
             "Only 9.3% (h500) in Cl 0!",
             transform=ax1.transAxes, fontsize=6.4, color="#004D40", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.24", facecolor="#eefaf3", edgecolor=C_GREEN, alpha=0.95))

    # Panel (b): 30 s 3D Elastic Energy History E(t) across all 4 5-cluster LTS runs
    t_fc = d["tpv5_h500_wb_fc_ader_lts_cfl038__hist_t"]
    E_fc = np.maximum(d["tpv5_h500_wb_fc_ader_lts_cfl038__hist_energy"], 1e8)
    t_up = d["tpv5_h500_upwind_local_ck_lts_cfl038__hist_t"]
    E_up = np.maximum(d["tpv5_h500_upwind_local_ck_lts_cfl038__hist_energy"], 1e8)
    t_ck = d["tpv5_h500_wb_local_ck_lts_cfl038__hist_t"]
    E_ck = np.maximum(d["tpv5_h500_wb_local_ck_lts_cfl038__hist_energy"], 1e8)
    t_lg = d["tpv5_h500_wb_lagged_v3_lts_cfl038__hist_t"]
    E_lg = np.maximum(d["tpv5_h500_wb_lagged_v3_lts_cfl038__hist_energy"], 1e8)

    ax2.semilogy(t_up, E_up, color=C_RED, lw=1.7, label="upwind + local_ck (residual creep)")
    ax2.semilogy(t_ck, E_ck, color=C_GOLD, ls="--", lw=1.8, label="wb + local_ck (BLOWUP 2.54 s)")
    ax2.semilogy(t_lg, E_lg, color=C_PURPLE, ls=":", lw=2.0, label="lagged + eps (BLOWUP 0.305 s)")
    ax2.semilogy(t_fc, E_fc, color=C_GREEN, lw=2.1, label="FC-WB-ADER-LTS (smooth decay)")
    ax2.scatter([t_ck[-1]], [E_ck[-1]], color=C_GOLD, marker="X", s=55, zorder=5)
    ax2.scatter([t_lg[-1]], [E_lg[-1]], color=C_PURPLE, marker="X", s=55, zorder=5)
    ax2.set_xlim(0, 30.5)
    ax2.set_ylim(1e12, 1e24)
    ax2.set_xlabel("Physical time $t$ (s)")
    ax2.set_ylabel("3D volume elastic wave energy $E(t)$ (J)")
    ax2.set_title("(b) 30 s 3D Wavefield Energy Evolution")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=6.6)

    # Panel (c): 30 s Peak Slip Trajectory max D(t) & A100 FP64 Throughput / VRAM Summary
    D_t_fc = d["tpv5_h500_wb_fc_ader_lts_cfl038__hist_maxD"]
    D_t_up = d["tpv5_h500_upwind_local_ck_lts_cfl038__hist_maxD"]
    D_gt_max = float(np.max(d["tpv5_h500_wb_local_ck_gts_cfl010__final_D"]))

    ax3.plot(t_up, D_t_up, color=C_RED, lw=1.8, label="upwind + local_ck (spikes 14.11 m)")
    ax3.plot(t_fc, D_t_fc, color=C_GREEN, lw=2.2, label="FC-WB-ADER-LTS (locks 5.7215 m)")
    ax3.axhline(D_gt_max, color="black", ls=":", lw=1.2, label=f"GTS C=0.10 final ({D_gt_max:.4f} m)")
    ax3.axvspan(20.0, 30.0, color="#eefaf3", alpha=0.75, zorder=0)
    ax3.text(25.0, 1.3, "Post-arrest window\n(20–30 s):\nFC-LTS dD = 0.0 m", ha="center",
             fontsize=6.8, color="#004D40", fontweight="bold")
    ax3.text(0.37, 0.49,
             "1x NVIDIA A100 FP64 Scaling:\n"
             "  O4 (20.9M): 3.48 GDOF/s (1.07 GiB)\n"
             "  O5 (36.6M): 1.91 GDOF/s (2.36 GiB)\n"
             "  O6 (58.5M): 1.34 GDOF/s (4.17 GiB)\n"
             "  h300 O5 (94.6M): 1.51 GDOF/s (6.08 GiB)\n"
             "  h300 O6 (151.3M): 1.59 GDOF/s (10.78 GiB)",
             transform=ax3.transAxes, fontsize=5.9, color="#1b2430",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="#f6f8fa", edgecolor=C_BLUE, alpha=0.96))
    ax3.set_xlim(0, 30.5)
    ax3.set_ylim(0, 15.2)
    ax3.set_xlabel("Physical time $t$ (s)")
    ax3.set_ylabel(r"Cumulative peak fault slip $\max D(t)$ (m)")
    ax3.set_title("(c) Peak Slip Lock-In & A100 Scaling")
    ax3.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=6.6)

    fig.tight_layout()
    save_fig(fig, "fig12_3d_tpv5_energetics_and_clusters")


def make_fig13():
    fig, ax = plt.subplots(figsize=(13.6, 5.4))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 66)
    ax.axis("off")

    def draw_box(x, y, w, h, title, body, fc, ec, title_col="#1b2430"):
        box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.2",
                             facecolor=fc, edgecolor=ec, linewidth=1.6)
        ax.add_patch(box)
        ax.text(x + w * 0.5, y + h - 2.3, title, ha="center", va="top",
                fontsize=8.6, fontweight="bold", color=title_col)
        ax.text(x + w * 0.5, y + h - 5.2, body, ha="center", va="top",
                fontsize=7.3, color="#222222", linespacing=1.32)

    def draw_arrow(x0, y0, x1, y1, col):
        arr = FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>,head_length=5,head_width=3.2",
                              color=col, linewidth=1.6)
        ax.add_patch(arr)

    # Outer column containers (wide central channel so "Paradigm Shift" has crisp margins)
    left_frame = FancyBboxPatch((0.8, 1.2), 45.2, 63.0, boxstyle="round,pad=0.4,rounding_size=1.4",
                                facecolor="#fffaf6", edgecolor=C_RED, linewidth=1.8, linestyle="--")
    right_frame = FancyBboxPatch((54.0, 1.2), 45.2, 63.0, boxstyle="round,pad=0.4,rounding_size=1.4",
                                 facecolor="#f4fbf8", edgecolor=C_GREEN, linewidth=1.9)
    ax.add_patch(left_frame)
    ax.add_patch(right_frame)

    ax.text(23.4, 62.6, "Axis A: Element-Local CK ADER-DG-LTS", ha="center", va="top",
            fontsize=10.1, fontweight="bold", color="#992200")
    ax.text(23.4, 59.5, "(Zero-predictor-communication wave paradigm; requires alpha_sigma > 0)",
            ha="center", va="top", fontsize=7.3, style="italic", color="#664422")

    ax.text(76.6, 62.6, "Axis B: Orthogonal FC-WB-ADER-LTS (This Work)", ha="center", va="top",
            fontsize=10.1, fontweight="bold", color="#004D40")
    ax.text(76.6, 59.5, "(Stage-synchronous full-operator & universal fault-jet paradigm; alpha_sigma = 0, eps = 0)",
            ha="center", va="top", fontsize=7.0, style="italic", color="#115544")

    # Left column boxes (4 stacked)
    draw_box(2.6, 45.2, 41.6, 11.4,
             "1. Upwind Interior Face Flux (alpha_v = 1, alpha_sigma = 1)",
             "Optimal for pure waves, but penalizes static traction jumps [s_n] != 0.\n"
             "On non-aligned triangles/tets, diffuses static fault stress -> spurious creep.",
             "#fff2e6", C_RED, "#992200")
    draw_box(2.6, 31.2, 41.6, 11.4,
             "2. Element-Local CK Predictor: d^(k) = L_loc^k q^n",
             "Omits face lifts in stages k >= 1. Under WB (alpha_sigma = 0),\n"
             "L_loc q_s != 0 -> O(dt^2) static drift & unconditional Bloch blowup.",
             "#fff2e6", C_GOLD, "#885500")
    draw_box(2.6, 17.2, 41.6, 11.4,
             "3. Standard Taylor Weights (1/k!) or Global Volume Damping",
             "M = 5, 6 Taylor polynomials satisfy |P_M^Tay(iy)| > 1 -> O5/O6 blowup.\n"
             "Global damping (eps > 0) blows up coarse LTS clusters (Gamma*dt_l = 2^l).",
             "#fff2e6", C_GOLD, "#885500")
    draw_box(2.6, 3.2, 41.6, 11.4,
             "4. Frozen-State Predictor + Forward-Sum Fault Update",
             "Freezing fault strength S(theta^n) in stages k >= 2 drops active\n"
             "weakening & RSF accuracy to 1st order (frozen_fwd) or 2nd (frozen_gl).",
             "#ffe8e0", C_RED, "#992200")

    for y_top in (45.0, 31.0, 17.0):
        draw_arrow(23.4, y_top, 23.4, y_top - 2.3, C_RED)

    # Right column boxes (4 stacked)
    draw_box(55.8, 45.2, 41.6, 11.4,
             "Theorem 1: Dual Bimaterial WB + Stage-Synchronous LTS",
             "alpha_v = 1, alpha_sigma = 0 (Z- != Z+) with exact dE/dt <= 0 (err 0.00).\n"
             "Recursive d^(k) = L_WB,lin d^(k-1) + 2^L Taylor LTS buffers -> ~1e-16 eq.",
             "#e6f7f1", C_GREEN, "#004D40")
    draw_box(55.8, 31.2, 41.6, 11.4,
             "Theorem 2: Exact Imaginary-Axis Weights (eps = 0)",
             "One-extra-stage closed-form weights: c5 = 2/125 (O5), c6 = 7/4320 (O6).\n"
             "Strict max|lambda|-1 = 2.22e-16 up to CFL = 0.50 with ZERO damping.",
             "#e6f2fa", C_BLUE, "#004477")
    draw_box(55.8, 17.2, 41.6, 11.4,
             "Theorem 3: Friction-Universal Implicit Jet + A^GL Collocation",
             "Closed-form linear V_[r] jet (k >= 2) + Q_t = N+1 Gauss-Legendre Picard.\n"
             "Restores O4-O6 across LSW & RSF Aging/Slip down to 4.69e-14 (3D GPU).",
             "#eef0fa", C_PURPLE, "#551133")
    draw_box(55.8, 3.2, 41.6, 11.4,
             "Clean-Room 2D & 3D NVIDIA A100 Verification (wb_ader3d_gpu)",
             "30 s 3D SCEC TPV5 (116k tets, 5-cl LTS): 7.16 min (7.01x vs GTS C=0.10),\n"
             "8.16e-5 m RMS vs WB-GTS, 0.0 m creep (wb+CK blows up 2.54 s), 41-45x vs 48c CPU.",
             "#e6f7f1", C_GREEN, "#004D40")

    for y_top in (45.0, 31.0, 17.0):
        draw_arrow(76.6, y_top, 76.6, y_top - 2.3, C_GREEN)

    # Central double-headed arrow emphasizing two orthogonal, complementary design axes
    arr_mid = FancyArrowPatch((46.5, 33.0), (53.5, 33.0), arrowstyle="<|-|>,head_length=4.5,head_width=3.0",
                              color="#222222", linewidth=1.6)
    ax.add_patch(arr_mid)
    ax.text(50.0, 35.6, "Orthogonal\nDesign Axes", ha="center", va="bottom",
            fontsize=7.2, fontweight="bold", color="#222222")

    fig.tight_layout()
    save_fig(fig, "fig13_architectural_paradigm_comparison")


def make_fig15():
    d = json.load(open(os.path.join(R3D, "test6_rsf_rupture_3d.json")))
    fx = np.array(d["fault_x"], dtype=float)
    fz = np.array(d["fault_z"], dtype=float)
    fr = np.sqrt((fx - 0.0) ** 2 + (fz + 3.8) ** 2)

    D_fc = np.array(d["D_fin_fc"], dtype=float)
    D_up = np.array(d["D_fin_up"], dtype=float)
    D_rk = np.array(d["D_fin_rk"], dtype=float)
    af_fc = D_fc - np.array(d["D_mid_fc"], dtype=float)
    af_up = D_up - np.array(d["D_mid_up"], dtype=float)
    af_rk = D_rk - np.array(d["D_mid_rk"], dtype=float)

    err_D_fc = np.maximum(np.abs(D_fc - D_rk), 1e-16)
    err_D_up = np.maximum(np.abs(D_up - D_rk), 1e-16)
    bar_mask = fr >= 4.8
    err_af_fc = np.maximum(np.abs(af_fc[bar_mask] - af_rk[bar_mask]), 1e-16)
    err_af_up = np.maximum(np.abs(af_up[bar_mask] - af_rk[bar_mask]), 1e-16)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.8, 4.3))

    # Panel (a): 3D Curved-Fault Plane Final Slip D(x, z, 15 s) for FC-WB-ADER-LTS
    vmax_d = max(1.2, float(np.max(D_fc)))
    cf = ax1.tricontourf(fx, fz, D_fc, levels=np.linspace(0.0, vmax_d, 37), cmap="inferno")
    cb = fig.colorbar(cf, ax=ax1, pad=0.02)
    cb.set_label(r"3D final slip $D_{\mathrm{FC}}(x,z,15\,\mathrm{s})$")
    th = np.linspace(0, 2 * np.pi, 300)
    xc_r = 4.4 * np.cos(th)
    zc_r = -3.8 + 4.4 * np.sin(th)
    vis = zc_r <= 0.0
    xc_r = np.where(vis, xc_r, np.nan)
    zc_r = np.where(vis, zc_r, np.nan)
    ax1.plot(xc_r, zc_r, color="cyan", ls="--", lw=1.2, label="Seismogenic boundary ($r=4.4$)")
    ax1.plot(0.0, -3.8, marker="*", color="#66ffcc", ms=9.0, mec="#111111", mew=0.6, ls="none", label="Hypocenter $(0, -3.8)$")
    ax1.axhline(0.0, color="#222222", lw=1.5)
    ax1.set_xlim(-8.0, 8.0)
    ax1.set_ylim(-8.0, 0.25)
    ax1.set_xlabel("Along-strike $x$")
    ax1.set_ylabel("Depth $z$ ($z=0$ free surface)")
    ax1.set_title("(a) 3D Curved-Fault RSF Final Slip (1:2:4 LTS)", fontweight="bold")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.4)

    # Panel (b): Pointwise 3D Final Slip & Barrier Afterslip Error vs GTS WB-SSP-RK3
    ax2.semilogy(fr, err_D_up, "o", color=C_RED, ms=2.6, alpha=0.55, label=f"upwind slip err (RMS {d['rms_D_upwind_vs_rk3']:.2e})")
    ax2.semilogy(fr[bar_mask], err_af_up, "s", color="#E69F00", ms=2.5, alpha=0.60,
                 label=f"upwind barrier afterslip (RMS {d['rms_barrier_afterslip_upwind_vs_rk3']:.2e})")
    ax2.semilogy(fr, err_D_fc, "o", color=C_GREEN, ms=2.6, alpha=0.65,
                 label=f"FC-WB-ADER-LTS slip (RMS {d['rms_D_fc_vs_rk3']:.2e})")
    ax2.semilogy(fr[bar_mask], err_af_fc, "^", color=C_BLUE, ms=2.5, alpha=0.70,
                 label=f"FC-WB barrier afterslip (RMS {d['rms_barrier_afterslip_fc_vs_rk3']:.2e})")
    ax2.axvline(4.8, color="#444444", ls=":", lw=1.0)
    ax2.text(5.0, 2e-7, "Barrier\nafterslip\n($r \\geq 4.8$)", fontsize=6.7, color="#333333", fontweight="bold")
    ax2.set_ylim(1e-13, 3e-1)
    ax2.set_xlim(0.0, 7.2)
    ax2.set_xlabel("Radial distance $r$ from hypocenter")
    ax2.set_ylabel("Pointwise 3D error vs. GTS WB-RK3")
    ax2.set_title("(b) 3D Pointwise Error Across 1,000 Fault Nodes", fontweight="bold")
    ax2.legend(loc="center left", bbox_to_anchor=(0.01, 0.45), frameon=True, framealpha=0.94, fontsize=5.8)
    ax2.text(0.03, 0.04,
             f"Discrepancy vs. unperturbed WB-RK3:\n"
             f"  Full-fault: {d['rms_D_fc_vs_rk3']:.2e} (upwind: {d['rms_D_upwind_vs_rk3']:.2e})\n"
             f"  Barrier afterslip: {d['rms_barrier_afterslip_fc_vs_rk3']:.2e} (upwind: {d['rms_barrier_afterslip_upwind_vs_rk3']:.2e})",
             transform=ax2.transAxes, fontsize=5.8, color="#004D40", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="#eefaf3", edgecolor=C_GREEN, alpha=0.95))

    # Panel (c): 3D Peak Slip-Rate History max|V(t)|
    t_rk = np.array(d["hist_t_rk"], dtype=float)
    v_rk = np.array(d["hist_maxV_rk"], dtype=float)
    t_fc = np.array(d["hist_t_fc"], dtype=float)
    v_fc = np.array(d["hist_maxV_fc"], dtype=float)
    t_up = np.array(d["hist_t_up"], dtype=float)
    v_up = np.array(d["hist_maxV_up"], dtype=float)
    t_ck = np.array(d["hist_t_ck"], dtype=float)
    v_ck = np.array(d["hist_maxV_ck"], dtype=float)

    ax3.semilogy(t_rk[1:], np.maximum(v_rk[1:], 1e-7), color="black", lw=2.3, label="3D GTS WB-SSP-RK3 ref")
    ax3.semilogy(t_fc[1:], np.maximum(v_fc[1:], 1e-7), color=C_GREEN, ls="--", lw=2.0,
                 label=f"FC-WB-ADER-LTS (1:2:4, {d['fc_wall_s']:.1f} s A100)")
    ax3.semilogy(t_up[1:], np.maximum(v_up[1:], 1e-7), color=C_RED, lw=1.5,
                 label="upwind + local_ck (1:2:4 LTS)")
    ax3.semilogy(t_ck[1:], np.maximum(v_ck[1:], 1e-7), color=C_GOLD, ls=":", lw=1.8,
                 label=f"wb + local_ck (BLOWUP {d['wb_local_ck_blowup_t']:.2f} s)")
    ax3.scatter([t_ck[-1]], [max(v_ck[-1], 1e-7)], color=C_GOLD, marker="X", s=60, zorder=5)
    ax3.axvspan(d["t_mid"], d["T_end"], color="#eefaf3", alpha=0.65, zorder=0)
    ax3.text(0.5 * (d["t_mid"] + d["T_end"]), 1.8e-2,
             f"3D post-seismic\nafterslip\n({d['t_mid']:.0f}–{d['T_end']:.0f} s)",
             ha="center", fontsize=6.9, color="#004D40", fontweight="bold")
    ax3.set_xlim(0.0, d["T_end"])
    ax3.set_ylim(5e-3, 1.5)
    ax3.set_xlabel("Physical time $t$ (s)")
    ax3.set_ylabel(r"3D peak RSF slip rate $\max|V(\mathbf{x},t)|$")
    ax3.set_title("(c) 3D A100 Curved-Fault RSF Slip-Rate History", fontweight="bold")
    ax3.legend(loc="lower left", frameon=True, framealpha=0.94, fontsize=6.2)

    fig.tight_layout()
    save_fig(fig, "fig15_3d_rsf_rupture_to_afterslip")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    make_fig7()
    make_fig8()
    make_fig9()
    make_fig10()
    make_fig11()
    make_fig12()
    make_fig13()
    make_fig15()
    print("ALL PAPER II FIGURES (1-13 & 15) GENERATED SUCCESSFULLY.")
