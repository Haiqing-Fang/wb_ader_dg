#!/usr/bin/env python3
"""Render an animated 3D curved-fault RSF dynamic rupture-to-afterslip GIF (Figure 15).

Reads the snapshot JSON exported by:
  ./wb_ader3d_gpu --test=rsf_rupture_3d --out_json=results/test6_rsf_rupture_3d.json \
                  --out_bin=/tmp/test6_snaps.json

Outputs:
  ../../figures/paper2_fc_wb_ader_lts/fig15_3d_rsf_rupture_propagation.gif
"""
import argparse
import io
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
DEFAULT_OUT_GIF = os.path.join(
    REPO_ROOT, "figures", "paper2_fc_wb_ader_lts", "fig15_3d_rsf_rupture_propagation.gif"
)

C_BLUE = "#0072B2"
C_RED = "#D55E00"
C_GREEN = "#009E73"
C_GOLD = "#E69F00"


def main():
    parser = argparse.ArgumentParser(description="Render 3D curved-fault RSF animation GIF.")
    parser.add_argument("snaps_json", help="Path to snapshot JSON produced by --test=rsf_rupture_3d --out_bin=...")
    parser.add_argument("--out-gif", default=DEFAULT_OUT_GIF, help="Output GIF path")
    parser.add_argument("--check-png", default="", help="Optional 3-frame contact sheet PNG for visual verification")
    parser.add_argument("--dpi", type=int, default=115, help="Frame DPI (default: 115)")
    args = parser.parse_args()

    with open(args.snaps_json, "r") as f:
        d = json.load(f)

    snap_t = np.array(d["snap_t"], dtype=float)
    fx = np.array(d["fault_x"], dtype=float)
    fz = np.array(d["fault_z"], dtype=float)
    fr = np.sqrt((fx - 0.0) ** 2 + (fz + 3.8) ** 2)
    bar_mask = fr >= 4.8

    snap_D_fc = np.array(d["snap_D_fc"], dtype=float)
    snap_V_fc = np.array(d["snap_V_fc"], dtype=float)
    snap_D_up = np.array(d["snap_D_up"], dtype=float)
    snap_D_rk = np.array(d["snap_D_rk"], dtype=float)

    t_fc = np.array(d["hist_t_fc"], dtype=float)
    v_fc = np.array(d["hist_maxV_fc"], dtype=float)
    t_up = np.array(d["hist_t_up"], dtype=float)
    v_up = np.array(d["hist_maxV_up"], dtype=float)
    t_ck = np.array(d["hist_t_ck"], dtype=float)
    v_ck = np.array(d["hist_maxV_ck"], dtype=float)
    t_rk = np.array(d["hist_t_rk"], dtype=float)
    v_rk = np.array(d["hist_maxV_rk"], dtype=float)
    t_blowup = float(d["wb_local_ck_blowup_t"])

    n_frames = len(snap_t)
    T_end = float(snap_t[-1])
    t_mid = 9.0

    # Compute per-snapshot RMS slip discrepancy vs unperturbed 3D GTS WB-SSP-RK3
    rms_fc = np.maximum(np.sqrt(np.mean((snap_D_fc - snap_D_rk) ** 2, axis=1)), 1e-15)
    rms_up = np.maximum(np.sqrt(np.mean((snap_D_up - snap_D_rk) ** 2, axis=1)), 1e-15)
    brms_fc = np.maximum(
        np.sqrt(np.mean((snap_D_fc[:, bar_mask] - snap_D_rk[:, bar_mask]) ** 2, axis=1)), 1e-15
    )

    tri = mtri.Triangulation(fx, fz)
    vmax_D = max(1.2, float(np.max(snap_D_fc)))
    D_levels = np.linspace(0.0, vmax_D, 33)
    logV_levels = np.linspace(-4.2, 0.05, 33)

    th = np.linspace(0.0, 2.0 * np.pi, 300)
    xc_r = 4.4 * np.cos(th)
    zc_r = -3.8 + 4.4 * np.sin(th)
    vis = zc_r <= 0.0
    xc_r = np.where(vis, xc_r, np.nan)
    zc_r = np.where(vis, zc_r, np.nan)

    xb_r = 4.8 * np.cos(th)
    zb_r = -3.8 + 4.8 * np.sin(th)
    vis_b = zb_r <= 0.0
    xb_r = np.where(vis_b, xb_r, np.nan)
    zb_r = np.where(vis_b, zb_r, np.nan)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
    })

    frames = []
    check_indices = [min(8, n_frames - 1), min(18, n_frames - 1), n_frames - 1]
    check_imgs = {}

    for k in range(n_frames):
        tk = float(snap_t[k])
        if tk < 1.5:
            phase = "Phase 1: 3D Nucleation"
        elif tk < 5.5:
            phase = "Phase 2: Dynamic Rupture & Free-Surface Breakout"
        elif tk < t_mid:
            phase = "Phase 3: Barrier Arrest & Wave Radiation"
        else:
            phase = "Phase 4: Post-Seismic Barrier Afterslip"

        fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.4), dpi=args.dpi)
        ax_v, ax_d = axes[0, 0], axes[0, 1]
        ax_h, ax_e = axes[1, 0], axes[1, 1]

        fig.suptitle(
            f"3D A100 Curved-Fault RSF Aging (1:2:4 LTS, 3,600 Tets)  |  "
            f"t = {tk:5.2f} / {T_end:.2f} s  |  {phase}",
            fontsize=9.6, fontweight="bold", y=0.985,
        )

        # (a) Live 3D curved-fault slip rate log10|V_FC(x, z, t)|
        logV = np.clip(np.log10(np.maximum(snap_V_fc[k], 1e-6)), logV_levels[0], logV_levels[-1])
        cf_v = ax_v.tricontourf(tri, logV, levels=logV_levels, cmap="magma", extend="both")
        cb_v = fig.colorbar(cf_v, ax=ax_v, pad=0.02, ticks=[-4, -3, -2, -1, 0])
        cb_v.set_label(r"$\log_{10}|V_{\mathrm{FC}}(x,z,t)|$")
        ax_v.plot(xc_r, zc_r, color="cyan", ls="--", lw=1.2, label="Seismogenic ring ($r=4.4$)")
        ax_v.plot(0.0, -3.8, marker="*", color="#66ffcc", ms=9.0, mec="#111111", mew=0.6, ls="none")
        ax_v.axhline(0.0, color="#222222", lw=1.6)
        ax_v.text(-7.6, -0.55, "Free surface $z=0$", fontsize=7.2, color="white", fontweight="bold")
        ax_v.set_xlim(-8.0, 8.0)
        ax_v.set_ylim(-8.0, 0.25)
        ax_v.set_xlabel("Along-strike $x$")
        ax_v.set_ylabel("Depth $z$")
        ax_v.set_title(
            f"(a) 3D Fault Slip Rate $|V_{{FC}}|$ (peak = {float(np.max(snap_V_fc[k])):.3f})",
            fontweight="bold",
        )
        ax_v.legend(loc="lower right", frameon=True, framealpha=0.88, fontsize=7.0)

        # (b) Live 3D curved-fault cumulative slip D_FC(x, z, t)
        cf_d = ax_d.tricontourf(tri, snap_D_fc[k], levels=D_levels, cmap="inferno", extend="max")
        cb_d = fig.colorbar(cf_d, ax=ax_d, pad=0.02)
        cb_d.set_label(r"3D cumulative slip $D_{\mathrm{FC}}(x,z,t)$")
        if float(np.max(snap_D_fc[k])) > 0.15:
            ax_d.tricontour(tri, snap_D_fc[k], levels=np.linspace(0.2, vmax_D, 6),
                            colors="white", linewidths=0.55, alpha=0.55)
        ax_d.plot(xc_r, zc_r, color="cyan", ls="--", lw=1.2, label="Seismogenic ($r=4.4$)")
        ax_d.plot(xb_r, zb_r, color="#a8ff78", ls=":", lw=1.1, label="Barrier zone ($r\\geq 4.8$)")
        ax_d.plot(0.0, -3.8, marker="*", color="#66ffcc", ms=9.0, mec="#111111", mew=0.6, ls="none")
        ax_d.axhline(0.0, color="#222222", lw=1.6)
        ax_d.set_xlim(-8.0, 8.0)
        ax_d.set_ylim(-8.0, 0.25)
        ax_d.set_xlabel("Along-strike $x$")
        ax_d.set_ylabel("Depth $z$")
        ax_d.set_title(
            f"(b) 3D Cumulative Slip $D_{{FC}}$ (max = {float(np.max(snap_D_fc[k])):.3f})",
            fontweight="bold",
        )
        ax_d.legend(loc="lower right", frameon=True, framealpha=0.88, fontsize=7.0)

        # (c) Live 3D peak slip-rate history
        t_cut = max(tk, float(t_rk[1]))
        m_rk = (t_rk > 0.0) & (t_rk <= t_cut + 1e-9)
        m_fc = (t_fc > 0.0) & (t_fc <= t_cut + 1e-9)
        m_up = (t_up > 0.0) & (t_up <= t_cut + 1e-9)
        m_ck = (t_ck > 0.0) & (t_ck <= t_cut + 1e-9)

        ax_h.axvspan(t_mid, T_end, color="#eefaf3", alpha=0.65, zorder=0)
        ax_h.semilogy(t_rk[1:], np.maximum(v_rk[1:], 1e-7), color="#cccccc", lw=1.0, zorder=1)
        ax_h.semilogy(t_rk[m_rk], np.maximum(v_rk[m_rk], 1e-7), color="black", lw=2.3,
                      label="3D GTS WB-SSP-RK3 ref")
        ax_h.semilogy(t_fc[m_fc], np.maximum(v_fc[m_fc], 1e-7), color=C_GREEN, ls="--", lw=2.0,
                      label="FC-WB-ADER-LTS (1:2:4, coupled_gl)")
        ax_h.semilogy(t_up[m_up], np.maximum(v_up[m_up], 1e-7), color=C_RED, lw=1.5,
                      label="upwind + local_ck (1:2:4 LTS)")
        ax_h.semilogy(t_ck[m_ck], np.maximum(v_ck[m_ck], 1e-7), color=C_GOLD, ls=":", lw=1.8,
                      label=f"wb + local_ck (BLOWUP {t_blowup:.2f} s)")
        if tk >= t_blowup - 1e-6 and len(t_ck) > 0:
            y_mark = min(max(float(v_ck[-1]), 1e-7), 1.25)
            ax_h.scatter([t_ck[-1]], [y_mark], color=C_GOLD, marker="X", s=95,
                         edgecolor="black", linewidth=0.7, zorder=6)
            ax_h.annotate(
                f"wb+local_ck\nBLOWUP ({t_blowup:.2f} s)",
                xy=(t_ck[-1], y_mark),
                xytext=(t_ck[-1] + 1.1, 0.56),
                fontsize=7.2, fontweight="bold", color="#996300",
                arrowprops=dict(arrowstyle="->", color="#996300", lw=1.1),
            )
        ax_h.axvline(tk, color="#333333", ls="-.", lw=0.9, alpha=0.75)
        ax_h.text(0.5 * (t_mid + T_end), 1.4e-2, "3D post-seismic\nafterslip", ha="center",
                  fontsize=7.2, color="#004D40", fontweight="bold")
        ax_h.set_xlim(0.0, T_end)
        ax_h.set_ylim(5e-3, 1.5)
        ax_h.set_xlabel("Physical time $t$ (s)")
        ax_h.set_ylabel(r"3D peak slip rate $\max|V(\mathbf{x},t)|$")
        ax_h.set_title("(c) 3D Peak RSF Slip-Rate History (A100 FP64)", fontweight="bold")
        ax_h.grid(True, which="both", ls=":", alpha=0.35)
        ax_h.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=6.7)

        # (d) Live 3D RMS slip discrepancy vs unperturbed 3D GTS WB-SSP-RK3
        ax_e.axvspan(t_mid, T_end, color="#eefaf3", alpha=0.65, zorder=0)
        ax_e.semilogy(snap_t[:k + 1], rms_up[:k + 1], color=C_RED, lw=2.0, marker="o", ms=3.0,
                      label=f"upwind + local_ck full-fault ({rms_up[k]:.2e})")
        ax_e.semilogy(snap_t[:k + 1], rms_fc[:k + 1], color=C_GREEN, lw=2.0, marker="s", ms=3.0,
                      label=f"FC-WB-ADER-LTS full-fault ({rms_fc[k]:.2e})")
        ax_e.semilogy(snap_t[:k + 1], brms_fc[:k + 1], color=C_BLUE, ls="--", lw=1.5,
                      label=f"FC-WB barrier zone r>=4.8 ({brms_fc[k]:.2e})")
        ax_e.axvline(tk, color="#333333", ls="-.", lw=0.9, alpha=0.75)
        ax_e.set_xlim(0.0, T_end)
        ax_e.set_ylim(1e-13, 5e-2)
        ax_e.set_xlabel("Physical time $t$ (s)")
        ax_e.set_ylabel("3D RMS slip discrepancy vs. WB-RK3")
        ax_e.set_title("(d) Discrepancy vs. Unperturbed 3D GTS WB-SSP-RK3", fontweight="bold")
        ax_e.grid(True, which="both", ls=":", alpha=0.35)
        ax_e.legend(loc="center right", frameon=True, framealpha=0.93, fontsize=6.7)

        fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.955])
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=args.dpi)
        plt.close(fig)
        buf.seek(0)
        im = Image.open(buf).convert("RGB")
        frames.append(im.copy())
        if k in check_indices:
            check_imgs[k] = im.copy()

    os.makedirs(os.path.dirname(os.path.abspath(args.out_gif)), exist_ok=True)
    durations = [160] * len(frames)
    durations[-1] = 2000  # pause 2 s on final afterslip state
    pal_frames = [fr_img.quantize(colors=256, method=Image.Quantize.MEDIANCUT) for fr_img in frames]
    pal_frames[0].save(
        args.out_gif,
        save_all=True,
        append_images=pal_frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    size_mb = os.path.getsize(args.out_gif) / (1024.0 * 1024.0)
    print(f"Saved 3D RSF animation GIF: {args.out_gif} ({len(frames)} frames, {size_mb:.2f} MB)")

    if args.check_png:
        imgs = [check_imgs[idx] for idx in check_indices]
        w, h = imgs[0].size
        sheet = Image.new("RGB", (w, h * len(imgs)), (255, 255, 255))
        for i, im in enumerate(imgs):
            sheet.paste(im, (0, i * h))
        sheet.save(args.check_png)
        print(f"Saved 3-frame check sheet: {args.check_png}")


if __name__ == "__main__":
    main()
