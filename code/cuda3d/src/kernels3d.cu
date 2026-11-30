// ============================================================================
// kernels3d.cu
// High-Performance FP64 CUDA Kernels for 3D Tetrahedral High-Order ADER-DG
// with Equilibrium-Preserving Multi-Rate LTS & Exact Godunov Fault Friction
// Target: NVIDIA A100-SXM4-80GB (-O3 -arch=sm_80), strictly < 10 GB VRAM.
// ============================================================================

#include "../include/solver3d.cuh"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>

namespace wb_ader3d {

struct StagePtrs {
    const double* p[MAX_K_PRED + 1];
};

// ============================================================================
// Device Inline Physics Helpers (3D Isotropic Velocity-Stress Elastodynamics)
// State ordering (9 vars):
//   0: vx,  1: vy,  2: vz,
//   3: sxx, 4: syy, 5: szz, 6: sxy, 7: syz, 8: sxz
// ============================================================================

__device__ __forceinline__ void traction_from_state(
    const double u[9], double nx, double ny, double nz,
    double& Tx, double& Ty, double& Tz)
{
    Tx = u[3] * nx + u[6] * ny + u[8] * nz;
    Ty = u[6] * nx + u[4] * ny + u[7] * nz;
    Tz = u[8] * nx + u[7] * ny + u[5] * nz;
}

__device__ __forceinline__ void make_fluctuation(
    double dTx, double dTy, double dTz,
    double dVx, double dVy, double dVz,
    double nx, double ny, double nz,
    double inv_rho, double lam, double mu, double scale,
    double g[9])
{
    double theta = nx * dVx + ny * dVy + nz * dVz;
    g[0] = scale * inv_rho * dTx;
    g[1] = scale * inv_rho * dTy;
    g[2] = scale * inv_rho * dTz;
    g[3] = scale * (lam * theta + 2.0 * mu * nx * dVx);
    g[4] = scale * (lam * theta + 2.0 * mu * ny * dVy);
    g[5] = scale * (lam * theta + 2.0 * mu * nz * dVz);
    g[6] = scale * mu * (ny * dVx + nx * dVy);
    g[7] = scale * mu * (nz * dVy + ny * dVz);
    g[8] = scale * mu * (nz * dVx + nx * dVz);
}

__device__ __forceinline__ void load_elem_material(
    const double* __restrict__ d_elem_moduli, int e,
    double& rho, double& inv_rho, double& lam, double& mu,
    double& Zp, double& Zs, double& inv_Zp, double& inv_Zs)
{
    const double* m = &d_elem_moduli[static_cast<std::size_t>(e) * 3];
    rho = m[0];
    lam = m[1];
    mu  = m[2];
    inv_rho = 1.0 / rho;
    double cp = sqrt((lam + 2.0 * mu) * inv_rho);
    double cs = sqrt(mu * inv_rho);
    Zp = rho * cp;
    Zs = rho * cs;
    inv_Zp = 1.0 / Zp;
    inv_Zs = 1.0 / Zs;
}

// Exact 3D Dual Heterogeneous / Bimaterial Godunov & Well-Balanced Riemann Flux
__device__ __forceinline__ void eval_linear_face_flux(
    int bc,
    const double uM[9],
    const double uP[9],
    double nx, double ny, double nz,
    double fscale,
    double inv_rho_m, double lam_m, double mu_m,
    double Zp_m, double Zs_m, double inv_Zp_m, double inv_Zs_m,
    double inv_rho_p, double lam_p, double mu_p,
    double Zp_p, double Zs_p,
    double alpha_sigma,
    double g_own[9],
    bool compute_opp,
    double g_opp_unscaled[9])
{
    double TMx, TMy, TMz;
    traction_from_state(uM, nx, ny, nz, TMx, TMy, TMz);

    if (bc == BC_INTERIOR || bc == BC_FAULT_MINUS || bc == BC_FAULT_PLUS) {
        double asig = (bc == BC_INTERIOR) ? alpha_sigma : 1.0;
        double TPx, TPy, TPz;
        traction_from_state(uP, nx, ny, nz, TPx, TPy, TPz);

        double dvx = uP[0] - uM[0];
        double dvy = uP[1] - uM[1];
        double dvz = uP[2] - uM[2];
        double dTx = TPx - TMx;
        double dTy = TPy - TMy;
        double dTz = TPz - TMz;

        double dvn = dvx * nx + dvy * ny + dvz * nz;
        double dTn = dTx * nx + dTy * ny + dTz * nz;
        double dvtx = dvx - dvn * nx, dvty = dvy - dvn * ny, dvtz = dvz - dvn * nz;
        double dTtx = dTx - dTn * nx, dTty = dTy - dTn * ny, dTtz = dTz - dTn * nz;

        double inv_Zsum_p = 1.0 / (Zp_m + Zp_p);
        double inv_Zsum_s = 1.0 / (Zs_m + Zs_p);
        double wp_m = Zp_m * inv_Zsum_p, wp_p = Zp_p * inv_Zsum_p, eta_p = Zp_m * wp_p;
        double ws_m = Zs_m * inv_Zsum_s, ws_p = Zs_p * inv_Zsum_s, eta_s = Zs_m * ws_p;

        double dTn_own = wp_m * dTn + eta_p * dvn;
        double dT_own_x = dTn_own * nx + ws_m * dTtx + eta_s * dvtx;
        double dT_own_y = dTn_own * ny + ws_m * dTty + eta_s * dvty;
        double dT_own_z = dTn_own * nz + ws_m * dTtz + eta_s * dvtz;

        double dVn_own = wp_p * dvn + (asig * inv_Zsum_p) * dTn;
        double asig_s = asig * inv_Zsum_s;
        double dV_own_x = dVn_own * nx + ws_p * dvtx + asig_s * dTtx;
        double dV_own_y = dVn_own * ny + ws_p * dvty + asig_s * dTty;
        double dV_own_z = dVn_own * nz + ws_p * dvtz + asig_s * dTtz;

        make_fluctuation(dT_own_x, dT_own_y, dT_own_z,
                         dV_own_x, dV_own_y, dV_own_z,
                         nx, ny, nz, inv_rho_m, lam_m, mu_m, fscale, g_own);

        if (compute_opp) {
            // Opposite side (neighbor ep, outward normal -n): store unscaled (scale=0.5 for 2:1 avg)
            double dTn_opp = wp_p * dTn - eta_p * dvn;
            double dT_opp_x = dTn_opp * nx + ws_p * dTtx - eta_s * dvtx;
            double dT_opp_y = dTn_opp * ny + ws_p * dTty - eta_s * dvty;
            double dT_opp_z = dTn_opp * nz + ws_p * dTtz - eta_s * dvtz;

            double dVn_opp = -wp_m * dvn + (asig * inv_Zsum_p) * dTn;
            double dV_opp_x = dVn_opp * nx - ws_m * dvtx + asig_s * dTtx;
            double dV_opp_y = dVn_opp * ny - ws_m * dvty + asig_s * dTty;
            double dV_opp_z = dVn_opp * nz - ws_m * dvtz + asig_s * dTtz;

            make_fluctuation(dT_opp_x, dT_opp_y, dT_opp_z,
                             dV_opp_x, dV_opp_y, dV_opp_z,
                             -nx, -ny, -nz, inv_rho_p, lam_p, mu_p, 0.5, g_opp_unscaled);
        }
    } else if (bc == BC_FREE_SURF) {
        // Traction-free surface: T* = 0 => dT = -TM, dV = -Z_m^{-1} TM
        double TMn = TMx * nx + TMy * ny + TMz * nz;
        double dVx = -(TMx * inv_Zs_m + (inv_Zp_m - inv_Zs_m) * TMn * nx);
        double dVy = -(TMy * inv_Zs_m + (inv_Zp_m - inv_Zs_m) * TMn * ny);
        double dVz = -(TMz * inv_Zs_m + (inv_Zp_m - inv_Zs_m) * TMn * nz);
        make_fluctuation(-TMx, -TMy, -TMz, dVx, dVy, dVz,
                         nx, ny, nz, inv_rho_m, lam_m, mu_m, fscale, g_own);
    } else if (bc == BC_RIGID_DAMP) {
        // Velocity-only impedance boundary (vanishes identically at v = 0 for ANY stress):
        // v* = 0, T* - Z_m v* = TM - Z_m vM => dT = -Z_m vM, dV = -vM
        double vMn = uM[0] * nx + uM[1] * ny + uM[2] * nz;
        double dTx = -(Zs_m * uM[0] + (Zp_m - Zs_m) * vMn * nx);
        double dTy = -(Zs_m * uM[1] + (Zp_m - Zs_m) * vMn * ny);
        double dTz = -(Zs_m * uM[2] + (Zp_m - Zs_m) * vMn * nz);
        make_fluctuation(dTx, dTy, dTz, -uM[0], -uM[1], -uM[2],
                         nx, ny, nz, inv_rho_m, lam_m, mu_m, fscale, g_own);
    } else {
        // BC_ABSORBING: exact first-order characteristic absorbing BC (T* + Z_m v* = 0)
        double vMn = uM[0] * nx + uM[1] * ny + uM[2] * nz;
        double TMn = TMx * nx + TMy * ny + TMz * nz;
        double z_vMx = Zs_m * uM[0] + (Zp_m - Zs_m) * vMn * nx;
        double z_vMy = Zs_m * uM[1] + (Zp_m - Zs_m) * vMn * ny;
        double z_vMz = Zs_m * uM[2] + (Zp_m - Zs_m) * vMn * nz;
        double invZ_TMx = TMx * inv_Zs_m + (inv_Zp_m - inv_Zs_m) * TMn * nx;
        double invZ_TMy = TMy * inv_Zs_m + (inv_Zp_m - inv_Zs_m) * TMn * ny;
        double invZ_TMz = TMz * inv_Zs_m + (inv_Zp_m - inv_Zs_m) * TMn * nz;
        make_fluctuation(-0.5 * (TMx + z_vMx), -0.5 * (TMy + z_vMy), -0.5 * (TMz + z_vMz),
                         -0.5 * (uM[0] + invZ_TMx), -0.5 * (uM[1] + invZ_TMy), -0.5 * (uM[2] + invZ_TMz),
                         nx, ny, nz, inv_rho_m, lam_m, mu_m, fscale, g_own);
    }
}

// ============================================================================
// Exact 3D Bimaterial Godunov Nonlinear Linear-Slip-Weakening Friction Solver
// Single shared state per fault point (pf in [0, F_fault * Nfp)).
// ============================================================================
__device__ __forceinline__ void solve_godunov_lsw_point(
    const double uM[9], const double uP[9],
    double nx, double ny, double nz,
    double fscale_m, double fscale_p,
    double tau0x, double tau0y, double tau0z,
    double mu_s, double mu_d, double Dc, double C0,
    double D_cur,
    double inv_rho_m, double lam_m, double mu_m,
    double Zp_m, double Zs_m, double inv_Zp_m, double inv_Zs_m,
    double inv_rho_p, double lam_p, double mu_p,
    double Zp_p, double Zs_p, double inv_Zp_p, double inv_Zs_p,
    double g_minus[9], double g_plus[9],
    double& V_mag_out, double V_vec_out[3], double T_tot_out[3])
{
    double TMx, TMy, TMz, TPx, TPy, TPz;
    traction_from_state(uM, nx, ny, nz, TMx, TMy, TMz);
    traction_from_state(uP, nx, ny, nz, TPx, TPy, TPz);

    double vnM = uM[0] * nx + uM[1] * ny + uM[2] * nz;
    double vnP = uP[0] * nx + uP[1] * ny + uP[2] * nz;
    double TnM = TMx * nx + TMy * ny + TMz * nz;
    double TnP = TPx * nx + TPy * ny + TPz * nz;
    double tau0n = tau0x * nx + tau0y * ny + tau0z * nz;

    double inv_Zsum_p = 1.0 / (Zp_m + Zp_p);
    double wp_m = Zp_m * inv_Zsum_p;
    double eta_p = Zp_m * (Zp_p * inv_Zsum_p);

    // Normal contact (no opening, v_n^{*+} = v_n^{*-})
    double Tn_star = TnM + wp_m * (TnP - TnM) + eta_p * (vnP - vnM);
    double Tn_tot = tau0n + Tn_star;
    double sigma_n = fmax(0.0, -Tn_tot);

    // Tangential components
    double vtauMx = uM[0] - vnM * nx, vtauMy = uM[1] - vnM * ny, vtauMz = uM[2] - vnM * nz;
    double vtauPx = uP[0] - vnP * nx, vtauPy = uP[1] - vnP * ny, vtauPz = uP[2] - vnP * nz;
    double TtauMx = TMx - TnM * nx,   TtauMy = TMy - TnM * ny,   TtauMz = TMz - TnM * nz;
    double TtauPx = TPx - TnP * nx,   TtauPy = TPy - TnP * ny,   TtauPz = TPz - TnP * nz;
    double tau0tx = tau0x - tau0n * nx, tau0ty = tau0y - tau0n * ny, tau0tz = tau0z - tau0n * nz;

    double inv_Zsum_s = 1.0 / (Zs_m + Zs_p);
    double ws_m = Zs_m * inv_Zsum_s;
    double eta_s = Zs_m * (Zs_p * inv_Zsum_s);

    double Tlock_pert_x = TtauMx + ws_m * (TtauPx - TtauMx) + eta_s * (vtauPx - vtauMx);
    double Tlock_pert_y = TtauMy + ws_m * (TtauPy - TtauMy) + eta_s * (vtauPy - vtauMy);
    double Tlock_pert_z = TtauMz + ws_m * (TtauPz - TtauMz) + eta_s * (vtauPz - vtauMz);

    double Tlock_x = tau0tx + Tlock_pert_x;
    double Tlock_y = tau0ty + Tlock_pert_y;
    double Tlock_z = tau0tz + Tlock_pert_z;
    double tau_lock = sqrt(Tlock_x * Tlock_x + Tlock_y * Tlock_y + Tlock_z * Tlock_z);

    double frac = (Dc > 0.0) ? fmin(fmax(D_cur / Dc, 0.0), 1.0) : 1.0;
    double mu_f = mu_s - (mu_s - mu_d) * frac;
    double tau_str = C0 + mu_f * sigma_n;

    double Ttau_star_x, Ttau_star_y, Ttau_star_z;
    if (tau_lock > tau_str && tau_lock > 0.0) {
        double Vmag = (tau_lock - tau_str) / eta_s;
        double inv_tl = 1.0 / tau_lock;
        double ex = Tlock_x * inv_tl;
        double ey = Tlock_y * inv_tl;
        double ez = Tlock_z * inv_tl;
        V_mag_out = Vmag;
        V_vec_out[0] = Vmag * ex;
        V_vec_out[1] = Vmag * ey;
        V_vec_out[2] = Vmag * ez;
        T_tot_out[0] = Tn_tot * nx + tau_str * ex;
        T_tot_out[1] = Tn_tot * ny + tau_str * ey;
        T_tot_out[2] = Tn_tot * nz + tau_str * ez;
        Ttau_star_x = Tlock_pert_x - eta_s * V_vec_out[0];
        Ttau_star_y = Tlock_pert_y - eta_s * V_vec_out[1];
        Ttau_star_z = Tlock_pert_z - eta_s * V_vec_out[2];
    } else {
        V_mag_out = 0.0;
        V_vec_out[0] = 0.0; V_vec_out[1] = 0.0; V_vec_out[2] = 0.0;
        T_tot_out[0] = Tn_tot * nx + Tlock_x;
        T_tot_out[1] = Tn_tot * ny + Tlock_y;
        T_tot_out[2] = Tn_tot * nz + Tlock_z;
        Ttau_star_x = Tlock_pert_x;
        Ttau_star_y = Tlock_pert_y;
        Ttau_star_z = Tlock_pert_z;
    }

    double Tstar_x = Tn_star * nx + Ttau_star_x;
    double Tstar_y = Tn_star * ny + Ttau_star_y;
    double Tstar_z = Tn_star * nz + Ttau_star_z;

    // Minus side (outward normal +nf)
    double dTm_x = Tstar_x - TMx;
    double dTm_y = Tstar_y - TMy;
    double dTm_z = Tstar_z - TMz;
    double dTm_n = dTm_x * nx + dTm_y * ny + dTm_z * nz;
    double dVm_x = dTm_x * inv_Zs_m + (inv_Zp_m - inv_Zs_m) * dTm_n * nx;
    double dVm_y = dTm_y * inv_Zs_m + (inv_Zp_m - inv_Zs_m) * dTm_n * ny;
    double dVm_z = dTm_z * inv_Zs_m + (inv_Zp_m - inv_Zs_m) * dTm_n * nz;
    make_fluctuation(dTm_x, dTm_y, dTm_z, dVm_x, dVm_y, dVm_z,
                     nx, ny, nz, inv_rho_m, lam_m, mu_m, fscale_m, g_minus);

    // Plus side (outward normal -nf): outward target -Tstar - (-TP) = TP - Tstar
    double dTp_x = TPx - Tstar_x;
    double dTp_y = TPy - Tstar_y;
    double dTp_z = TPz - Tstar_z;
    double dTp_n = dTp_x * nx + dTp_y * ny + dTp_z * nz;
    double dVp_x = dTp_x * inv_Zs_p + (inv_Zp_p - inv_Zs_p) * dTp_n * nx;
    double dVp_y = dTp_y * inv_Zs_p + (inv_Zp_p - inv_Zs_p) * dTp_n * ny;
    double dVp_z = dTp_z * inv_Zs_p + (inv_Zp_p - inv_Zs_p) * dTp_n * nz;
    make_fluctuation(dTp_x, dTp_y, dTp_z, dVp_x, dVp_y, dVp_z,
                     -nx, -ny, -nz, inv_rho_p, lam_p, mu_p, fscale_p, g_plus);
}

// ============================================================================
// Exact 3D Bimaterial Regularized Rate-and-State Friction (Aging Law)
// ============================================================================
__device__ __forceinline__ void solve_godunov_rsf_point(
    const double uM[9], const double uP[9],
    double nx, double ny, double nz,
    double fscale_m, double fscale_p,
    double tau0x, double tau0y, double tau0z,
    double rsf_a, double rsf_b, double rsf_V0, double rsf_f0, double Dc,
    double psi_cur,
    double inv_rho_m, double lam_m, double mu_m,
    double Zp_m, double Zs_m, double inv_Zp_m, double inv_Zs_m,
    double inv_rho_p, double lam_p, double mu_p,
    double Zp_p, double Zs_p, double inv_Zp_p, double inv_Zs_p,
    double g_minus[9], double g_plus[9],
    double& V_mag_out, double& G_psi_out, double V_vec_out[3], double T_tot_out[3])
{
    double TMx, TMy, TMz, TPx, TPy, TPz;
    traction_from_state(uM, nx, ny, nz, TMx, TMy, TMz);
    traction_from_state(uP, nx, ny, nz, TPx, TPy, TPz);

    double vnM = uM[0] * nx + uM[1] * ny + uM[2] * nz;
    double vnP = uP[0] * nx + uP[1] * ny + uP[2] * nz;
    double TnM = TMx * nx + TMy * ny + TMz * nz;
    double TnP = TPx * nx + TPy * ny + TPz * nz;
    double tau0n = tau0x * nx + tau0y * ny + tau0z * nz;

    double inv_Zsum_p = 1.0 / (Zp_m + Zp_p);
    double wp_m = Zp_m * inv_Zsum_p;
    double eta_p = Zp_m * (Zp_p * inv_Zsum_p);
    double Tn_star = TnM + wp_m * (TnP - TnM) + eta_p * (vnP - vnM);
    double Tn_tot = tau0n + Tn_star;
    double sigma_n = fmax(0.0, -Tn_tot);

    double vtauMx = uM[0] - vnM * nx, vtauMy = uM[1] - vnM * ny, vtauMz = uM[2] - vnM * nz;
    double vtauPx = uP[0] - vnP * nx, vtauPy = uP[1] - vnP * ny, vtauPz = uP[2] - vnP * nz;
    double TtauMx = TMx - TnM * nx,   TtauMy = TMy - TnM * ny,   TtauMz = TMz - TnM * nz;
    double TtauPx = TPx - TnP * nx,   TtauPy = TPy - TnP * ny,   TtauPz = TPz - TnP * nz;
    double tau0tx = tau0x - tau0n * nx, tau0ty = tau0y - tau0n * ny, tau0tz = tau0z - tau0n * nz;

    double inv_Zsum_s = 1.0 / (Zs_m + Zs_p);
    double ws_m = Zs_m * inv_Zsum_s;
    double eta_s = Zs_m * (Zs_p * inv_Zsum_s);

    double Tlock_pert_x = TtauMx + ws_m * (TtauPx - TtauMx) + eta_s * (vtauPx - vtauMx);
    double Tlock_pert_y = TtauMy + ws_m * (TtauPy - TtauMy) + eta_s * (vtauPy - vtauMy);
    double Tlock_pert_z = TtauMz + ws_m * (TtauPz - TtauMz) + eta_s * (vtauPz - vtauMz);

    double Tlock_x = tau0tx + Tlock_pert_x;
    double Tlock_y = tau0ty + Tlock_pert_y;
    double Tlock_z = tau0tz + Tlock_pert_z;
    double tau_lock = sqrt(Tlock_x * Tlock_x + Tlock_y * Tlock_y + Tlock_z * Tlock_z);

    double sn_a = sigma_n * rsf_a;
    double fac = exp(psi_cur / rsf_a) / (2.0 * rsf_V0);

    double Vmag = 0.0, Tmag = 0.0;
    if (tau_lock > 0.0 && sn_a > 0.0) {
        double u_lin = tau_lock / sn_a;
        double u_rad = asinh(tau_lock * fac / eta_s);
        double u = fmin(u_lin, u_rad);
        for (int it = 0; it < 10; ++it) {
            double sh = sinh(u);
            double ch = cosh(u);
            double res = (eta_s / fac) * sh + sn_a * u - tau_lock;
            double jac = (eta_s / fac) * ch + sn_a;
            u = fmax(u - res / jac, 0.0);
        }
        Vmag = sinh(u) / fac;
        Tmag = sn_a * u;
    } else if (tau_lock > 0.0) {
        Vmag = tau_lock / eta_s;
        Tmag = 0.0;
    }

    double ex = (tau_lock > 0.0) ? (Tlock_x / tau_lock) : 0.0;
    double ey = (tau_lock > 0.0) ? (Tlock_y / tau_lock) : 0.0;
    double ez = (tau_lock > 0.0) ? (Tlock_z / tau_lock) : 0.0;

    V_mag_out = Vmag;
    G_psi_out = (rsf_b * rsf_V0 / Dc) * (exp((rsf_f0 - psi_cur) / rsf_b) - Vmag / rsf_V0);
    V_vec_out[0] = Vmag * ex;
    V_vec_out[1] = Vmag * ey;
    V_vec_out[2] = Vmag * ez;
    T_tot_out[0] = Tn_tot * nx + Tmag * ex;
    T_tot_out[1] = Tn_tot * ny + Tmag * ey;
    T_tot_out[2] = Tn_tot * nz + Tmag * ez;

    double Ttau_star_x = Tlock_pert_x - eta_s * V_vec_out[0];
    double Ttau_star_y = Tlock_pert_y - eta_s * V_vec_out[1];
    double Ttau_star_z = Tlock_pert_z - eta_s * V_vec_out[2];

    double Tstar_x = Tn_star * nx + Ttau_star_x;
    double Tstar_y = Tn_star * ny + Ttau_star_y;
    double Tstar_z = Tn_star * nz + Ttau_star_z;

    double dTm_x = Tstar_x - TMx, dTm_y = Tstar_y - TMy, dTm_z = Tstar_z - TMz;
    double dTm_n = dTm_x * nx + dTm_y * ny + dTm_z * nz;
    double dVm_x = dTm_x * inv_Zs_m + (inv_Zp_m - inv_Zs_m) * dTm_n * nx;
    double dVm_y = dTm_y * inv_Zs_m + (inv_Zp_m - inv_Zs_m) * dTm_n * ny;
    double dVm_z = dTm_z * inv_Zs_m + (inv_Zp_m - inv_Zs_m) * dTm_n * nz;
    make_fluctuation(dTm_x, dTm_y, dTm_z, dVm_x, dVm_y, dVm_z,
                     nx, ny, nz, inv_rho_m, lam_m, mu_m, fscale_m, g_minus);

    double dTp_x = TPx - Tstar_x, dTp_y = TPy - Tstar_y, dTp_z = TPz - Tstar_z;
    double dTp_n = dTp_x * nx + dTp_y * ny + dTp_z * nz;
    double dVp_x = dTp_x * inv_Zs_p + (inv_Zp_p - inv_Zs_p) * dTp_n * nx;
    double dVp_y = dTp_y * inv_Zs_p + (inv_Zp_p - inv_Zs_p) * dTp_n * ny;
    double dVp_z = dTp_z * inv_Zs_p + (inv_Zp_p - inv_Zs_p) * dTp_n * nz;
    make_fluctuation(dTp_x, dTp_y, dTp_z, dVp_x, dVp_y, dVp_z,
                     -nx, -ny, -nz, inv_rho_p, lam_p, mu_p, fscale_p, g_plus);
}

template <int N>
__global__ void kernel_fault_instantaneous_rsf(
    int F_fault,
    const double* __restrict__ d_Q,
    const double* __restrict__ d_elem_moduli,
    const int* __restrict__ d_fault_e_minus,
    const int* __restrict__ d_fault_e_plus,
    const double* __restrict__ d_fault_norm,
    const int* __restrict__ d_fault_m_node,
    const int* __restrict__ d_fault_p_node,
    const int* __restrict__ d_fault_p_fnode,
    const double* __restrict__ d_fault_tau0,
    const double* __restrict__ d_fault_Dc,
    const double* __restrict__ d_fault_psi,
    double rsf_a, double rsf_b, double rsf_V0, double rsf_f0,
    double* __restrict__ d_fault_flux_m,
    double* __restrict__ d_fault_flux_p,
    double* __restrict__ d_fault_V_out,
    double* __restrict__ d_fault_Gpsi_out)
{
    constexpr int Np = (N + 1) * (N + 2) * (N + 3) / 6;
    constexpr int Nfp = (N + 1) * (N + 2) / 2;
    int pf = blockIdx.x * blockDim.x + threadIdx.x;
    if (pf >= F_fault * Nfp) return;

    int fid = pf / Nfp;
    int em = d_fault_e_minus[fid], ep = d_fault_e_plus[fid];
    int mm = d_fault_m_node[pf], mp = d_fault_p_node[pf];

    double rho_m, inv_rho_m, lam_m, mu_m, Zp_m, Zs_m, inv_Zp_m, inv_Zs_m;
    double rho_p, inv_rho_p, lam_p, mu_p, Zp_p, Zs_p, inv_Zp_p, inv_Zs_p;
    load_elem_material(d_elem_moduli, em, rho_m, inv_rho_m, lam_m, mu_m, Zp_m, Zs_m, inv_Zp_m, inv_Zs_m);
    load_elem_material(d_elem_moduli, ep, rho_p, inv_rho_p, lam_p, mu_p, Zp_p, Zs_p, inv_Zp_p, inv_Zs_p);

    double nx = d_fault_norm[fid * 5 + 0], ny = d_fault_norm[fid * 5 + 1], nz = d_fault_norm[fid * 5 + 2];
    double fsm = d_fault_norm[fid * 5 + 3], fsp = d_fault_norm[fid * 5 + 4];
    double uM[9], uP[9];
    #pragma unroll
    for (int v = 0; v < 9; ++v) {
        uM[v] = d_Q[(static_cast<std::size_t>(em) * 9 + v) * Np + mm];
        uP[v] = d_Q[(static_cast<std::size_t>(ep) * 9 + v) * Np + mp];
    }

    double gm[9], gp[9], Vmag, Gpsi, Vvec[3], Ttot[3];
    solve_godunov_rsf_point(
        uM, uP, nx, ny, nz, fsm, fsp,
        d_fault_tau0[pf * 3 + 0], d_fault_tau0[pf * 3 + 1], d_fault_tau0[pf * 3 + 2],
        rsf_a, rsf_b, rsf_V0, rsf_f0, d_fault_Dc[pf], d_fault_psi[pf],
        inv_rho_m, lam_m, mu_m, Zp_m, Zs_m, inv_Zp_m, inv_Zs_m,
        inv_rho_p, lam_p, mu_p, Zp_p, Zs_p, inv_Zp_p, inv_Zs_p,
        gm, gp, Vmag, Gpsi, Vvec, Ttot);

    std::size_t pf_plus = static_cast<std::size_t>(fid) * Nfp + d_fault_p_fnode[pf];
    #pragma unroll
    for (int v = 0; v < 9; ++v) {
        d_fault_flux_m[static_cast<std::size_t>(pf) * 9 + v] = gm[v];
        d_fault_flux_p[pf_plus * 9 + v] = gp[v];
    }
    if (d_fault_V_out) d_fault_V_out[pf] = Vmag;
    if (d_fault_Gpsi_out) d_fault_Gpsi_out[pf] = Gpsi;
}

// Theorem 3 (3D Rate-and-State Friction): Exact Implicit-Function Cauchy-Product Taylor-Jet Kernel
// Handles full 3D variable normal stress sigma_n(t), rotating 3D rake e(t), and Dieterich-Ruina Aging Law!
template <int N>
__global__ void kernel_fault_coupled_jet_rsf(
    int F_fault, int stage_k,
    StagePtrs stages,
    StagePtrs d_stages,
    StagePtrs psi_stages,
    const double* __restrict__ d_elem_moduli,
    const int* __restrict__ d_fault_e_minus,
    const int* __restrict__ d_fault_e_plus,
    const double* __restrict__ d_fault_norm,
    const int* __restrict__ d_fault_m_node,
    const int* __restrict__ d_fault_p_node,
    const int* __restrict__ d_fault_p_fnode,
    const double* __restrict__ d_fault_tau0,
    const double* __restrict__ d_fault_Dc,
    double rsf_a, double rsf_b, double rsf_V0, double rsf_f0,
    double* __restrict__ d_fault_flux_m,
    double* __restrict__ d_fault_flux_p,
    double* __restrict__ d_fault_Dstage_out,
    double* __restrict__ d_fault_psistage_out)
{
    constexpr int Np = (N + 1) * (N + 2) * (N + 3) / 6;
    constexpr int Nfp = (N + 1) * (N + 2) / 2;
    int pf = blockIdx.x * blockDim.x + threadIdx.x;
    if (pf >= F_fault * Nfp) return;

    const int r = stage_k - 1;
    int fid = pf / Nfp;
    int em = d_fault_e_minus[fid], ep = d_fault_e_plus[fid];
    int mm = d_fault_m_node[pf], mp = d_fault_p_node[pf];

    double rho_m, inv_rho_m, lam_m, mu_m, Zp_m, Zs_m, inv_Zp_m, inv_Zs_m;
    double rho_p, inv_rho_p, lam_p, mu_p, Zp_p, Zs_p, inv_Zp_p, inv_Zs_p;
    load_elem_material(d_elem_moduli, em, rho_m, inv_rho_m, lam_m, mu_m, Zp_m, Zs_m, inv_Zp_m, inv_Zs_m);
    load_elem_material(d_elem_moduli, ep, rho_p, inv_rho_p, lam_p, mu_p, Zp_p, Zs_p, inv_Zp_p, inv_Zs_p);

    double inv_Zsum_p = 1.0 / (Zp_m + Zp_p);
    double wp_m = Zp_m * inv_Zsum_p;
    double eta_p = Zp_m * (Zp_p * inv_Zsum_p);
    double inv_Zsum_s = 1.0 / (Zs_m + Zs_p);
    double ws_m = Zs_m * inv_Zsum_s;
    double eta_s = Zs_m * (Zs_p * inv_Zsum_s);

    double nx = d_fault_norm[fid * 5 + 0], ny = d_fault_norm[fid * 5 + 1], nz = d_fault_norm[fid * 5 + 2];
    double fsm = d_fault_norm[fid * 5 + 3], fsp = d_fault_norm[fid * 5 + 4];
    double tau0x = d_fault_tau0[pf * 3 + 0], tau0y = d_fault_tau0[pf * 3 + 1], tau0z = d_fault_tau0[pf * 3 + 2];
    double tau0n = tau0x * nx + tau0y * ny + tau0z * nz;
    double tau0t[3] = {tau0x - tau0n * nx, tau0y - tau0n * ny, tau0z - tau0n * nz};
    double Dc = d_fault_Dc[pf];

    double TM_sc[MAX_K_PRED][3], TP_sc[MAX_K_PRED][3];
    double Tn_star[MAX_K_PRED], sigma_n[MAX_K_PRED];
    double Tlock_pert[MAX_K_PRED][3], Tlock[MAX_K_PRED][3];
    double psi_sc[MAX_K_PRED], V_sc[MAX_K_PRED];

    double fact = 1.0;
    double Tn_tot0 = 0.0;
    for (int m = 0; m <= r; ++m) {
        if (m >= 2) fact *= double(m);
        double inv_f = 1.0 / fact;
        double uM[9], uP[9];
        #pragma unroll
        for (int v = 0; v < 9; ++v) {
            uM[v] = stages.p[m][(static_cast<std::size_t>(em) * 9 + v) * Np + mm] * inv_f;
            uP[v] = stages.p[m][(static_cast<std::size_t>(ep) * 9 + v) * Np + mp] * inv_f;
        }
        psi_sc[m] = psi_stages.p[m][pf] * inv_f;
        if (m < r) V_sc[m] = d_stages.p[m + 1][pf] * inv_f;

        double TMx = uM[3] * nx + uM[6] * ny + uM[8] * nz;
        double TMy = uM[6] * nx + uM[4] * ny + uM[7] * nz;
        double TMz = uM[8] * nx + uM[7] * ny + uM[5] * nz;
        double TPx = uP[3] * nx + uP[6] * ny + uP[8] * nz;
        double TPy = uP[6] * nx + uP[4] * ny + uP[7] * nz;
        double TPz = uP[8] * nx + uP[7] * ny + uP[5] * nz;
        TM_sc[m][0] = TMx; TM_sc[m][1] = TMy; TM_sc[m][2] = TMz;
        TP_sc[m][0] = TPx; TP_sc[m][1] = TPy; TP_sc[m][2] = TPz;

        double vnM = uM[0] * nx + uM[1] * ny + uM[2] * nz;
        double vnP = uP[0] * nx + uP[1] * ny + uP[2] * nz;
        double TnM = TMx * nx + TMy * ny + TMz * nz;
        double TnP = TPx * nx + TPy * ny + TPz * nz;
        Tn_star[m] = TnM + wp_m * (TnP - TnM) + eta_p * (vnP - vnM);
        double Tn_tot_m = (m == 0 ? tau0n : 0.0) + Tn_star[m];
        if (m == 0) Tn_tot0 = Tn_tot_m;
        sigma_n[m] = (Tn_tot0 < 0.0) ? (-Tn_tot_m) : 0.0;

        double vtauM[3] = {uM[0] - vnM * nx, uM[1] - vnM * ny, uM[2] - vnM * nz};
        double vtauP[3] = {uP[0] - vnP * nx, uP[1] - vnP * ny, uP[2] - vnP * nz};
        double TtauM[3] = {TMx - TnM * nx, TMy - TnM * ny, TMz - TnM * nz};
        double TtauP[3] = {TPx - TnP * nx, TPy - TnP * ny, TPz - TnP * nz};
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            Tlock_pert[m][c] = TtauM[c] + ws_m * (TtauP[c] - TtauM[c]) + eta_s * (vtauP[c] - vtauM[c]);
            Tlock[m][c] = (m == 0 ? tau0t[c] : 0.0) + Tlock_pert[m][c];
        }
    }
    const double fact_r = fact;

    // 1. 3D norm tau_lock[0..r] and rotating unit slip direction e_dir[0..r]
    double tau_lock[MAX_K_PRED], e_dir[MAX_K_PRED][3];
    tau_lock[0] = sqrt(Tlock[0][0]*Tlock[0][0] + Tlock[0][1]*Tlock[0][1] + Tlock[0][2]*Tlock[0][2]);
    double inv_tl0 = (tau_lock[0] > 0.0) ? (1.0 / tau_lock[0]) : 0.0;
    e_dir[0][0] = Tlock[0][0] * inv_tl0;
    e_dir[0][1] = Tlock[0][1] * inv_tl0;
    e_dir[0][2] = Tlock[0][2] * inv_tl0;
    for (int m = 1; m <= r; ++m) {
        double dot_sum = 0.0;
        for (int j = 0; j <= m; ++j)
            dot_sum += Tlock[j][0]*Tlock[m-j][0] + Tlock[j][1]*Tlock[m-j][1] + Tlock[j][2]*Tlock[m-j][2];
        double mid_sum = 0.0;
        for (int j = 1; j < m; ++j) mid_sum += tau_lock[j] * tau_lock[m-j];
        tau_lock[m] = 0.5 * inv_tl0 * (dot_sum - mid_sum);
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            double acc = Tlock[m][c];
            for (int j = 1; j <= m; ++j) acc -= tau_lock[j] * e_dir[m-j][c];
            e_dir[m][c] = acc * inv_tl0;
        }
    }

    // 2. E_a = exp(psi/a) up to degree r
    double Ea[MAX_K_PRED];
    Ea[0] = exp(psi_sc[0] / rsf_a);
    for (int m = 1; m <= r; ++m) {
        double acc = 0.0;
        for (int j = 1; j <= m; ++j) acc += double(j) * psi_sc[j] * Ea[m - j];
        Ea[m] = acc / (double(m) * rsf_a);
    }

    // 3. W, R = sqrt(1 + W^2), H = asinh(W) for m = 0 .. r - 1
    double W[MAX_K_PRED], R[MAX_K_PRED], H[MAX_K_PRED];
    for (int m = 0; m < r; ++m) {
        double wm = 0.0;
        for (int j = 0; j <= m; ++j) wm += V_sc[j] * Ea[m - j];
        wm /= (2.0 * rsf_V0);
        W[m] = wm;
        if (m == 0) {
            R[0] = sqrt(1.0 + wm * wm);
            H[0] = asinh(wm);
        } else {
            double um = 0.0;
            for (int j = 0; j <= m; ++j) um += W[j] * W[m - j];
            double mid_r = 0.0;
            for (int j = 1; j < m; ++j) mid_r += R[j] * R[m - j];
            R[m] = (um - mid_r) / (2.0 * R[0]);
            double acc_h = 0.0;
            for (int j = 1; j < m; ++j) acc_h += double(j) * H[j] * R[m - j];
            H[m] = (wm - acc_h / double(m)) / R[0];
        }
    }

    // 4. Closed-form 3D Implicit-Function linear solve for V_sc[r] (including variable sigma_n(t)!)
    double W_r0 = 0.0;
    for (int j = 0; j < r; ++j) W_r0 += V_sc[j] * Ea[r - j];
    W_r0 /= (2.0 * rsf_V0);
    double acc_hr = 0.0;
    for (int j = 1; j < r; ++j) acc_hr += double(j) * H[j] * R[r - j];
    double H_r0 = (W_r0 - acc_hr / double(r)) / R[0];

    double str_r0 = sigma_n[0] * H_r0;
    for (int j = 0; j < r; ++j) str_r0 += H[j] * sigma_n[r - j];
    str_r0 *= rsf_a;

    double kappa_W = Ea[0] / (2.0 * rsf_V0);
    double dT_dV0 = sigma_n[0] * rsf_a * kappa_W / R[0];
    V_sc[r] = (tau_lock[r] - str_r0) / (eta_s + dT_dV0);

    // 5. Rotating 3D slip-velocity vector jet & Aging-Law state jet G_r
    double Vvec_r[3] = {0.0, 0.0, 0.0};
    for (int j = 0; j <= r; ++j) {
        Vvec_r[0] += V_sc[j] * e_dir[r - j][0];
        Vvec_r[1] += V_sc[j] * e_dir[r - j][1];
        Vvec_r[2] += V_sc[j] * e_dir[r - j][2];
    }
    double Ttau_star_r[3] = {
        Tlock_pert[r][0] - eta_s * Vvec_r[0],
        Tlock_pert[r][1] - eta_s * Vvec_r[1],
        Tlock_pert[r][2] - eta_s * Vvec_r[2]
    };
    double Tstar_r_x = Tn_star[r] * nx + Ttau_star_r[0];
    double Tstar_r_y = Tn_star[r] * ny + Ttau_star_r[1];
    double Tstar_r_z = Tn_star[r] * nz + Ttau_star_r[2];

    double Eb[MAX_K_PRED];
    Eb[0] = exp((rsf_f0 - psi_sc[0]) / rsf_b);
    for (int m = 1; m <= r; ++m) {
        double acc = 0.0;
        for (int j = 1; j <= m; ++j) acc += double(j) * psi_sc[j] * Eb[m - j];
        Eb[m] = -acc / (double(m) * rsf_b);
    }
    double G_r = (rsf_b * rsf_V0 / Dc) * (Eb[r] - V_sc[r] / rsf_V0);

    double dTm_x = fact_r * (Tstar_r_x - TM_sc[r][0]);
    double dTm_y = fact_r * (Tstar_r_y - TM_sc[r][1]);
    double dTm_z = fact_r * (Tstar_r_z - TM_sc[r][2]);
    double dTm_n = dTm_x * nx + dTm_y * ny + dTm_z * nz;
    double dVm_x = dTm_x * inv_Zs_m + (inv_Zp_m - inv_Zs_m) * dTm_n * nx;
    double dVm_y = dTm_y * inv_Zs_m + (inv_Zp_m - inv_Zs_m) * dTm_n * ny;
    double dVm_z = dTm_z * inv_Zs_m + (inv_Zp_m - inv_Zs_m) * dTm_n * nz;
    double gm[9], gp[9];
    make_fluctuation(dTm_x, dTm_y, dTm_z, dVm_x, dVm_y, dVm_z,
                     nx, ny, nz, inv_rho_m, lam_m, mu_m, fsm, gm);

    double dTp_x = fact_r * (TP_sc[r][0] - Tstar_r_x);
    double dTp_y = fact_r * (TP_sc[r][1] - Tstar_r_y);
    double dTp_z = fact_r * (TP_sc[r][2] - Tstar_r_z);
    double dTp_n = dTp_x * nx + dTp_y * ny + dTp_z * nz;
    double dVp_x = dTp_x * inv_Zs_p + (inv_Zp_p - inv_Zs_p) * dTp_n * nx;
    double dVp_y = dTp_y * inv_Zs_p + (inv_Zp_p - inv_Zs_p) * dTp_n * ny;
    double dVp_z = dTp_z * inv_Zs_p + (inv_Zp_p - inv_Zs_p) * dTp_n * nz;
    make_fluctuation(dTp_x, dTp_y, dTp_z, dVp_x, dVp_y, dVp_z,
                     -nx, -ny, -nz, inv_rho_p, lam_p, mu_p, fsp, gp);

    std::size_t pf_plus = static_cast<std::size_t>(fid) * Nfp + d_fault_p_fnode[pf];
    #pragma unroll
    for (int v = 0; v < 9; ++v) {
        d_fault_flux_m[static_cast<std::size_t>(pf) * 9 + v] = gm[v];
        d_fault_flux_p[pf_plus * 9 + v] = gp[v];
    }
    if (d_fault_Dstage_out) d_fault_Dstage_out[pf] = fact_r * V_sc[r];
    if (d_fault_psistage_out) d_fault_psistage_out[pf] = fact_r * G_r;
}

template <int N>
__global__ void kernel_fault_corrector_gauss_rsf(
    int F_fault, int K_pred, int Q_t, int fault_mode_code,
    double dt_step,
    StagePtrs stages,
    StagePtrs d_stages,
    StagePtrs psi_stages,
    CoeffPack c_pred,
    CoeffPack gl_tau,
    CoeffPack gl_w,
    MatPack gl_A,
    const double* __restrict__ d_elem_moduli,
    const int* __restrict__ d_fault_e_minus,
    const int* __restrict__ d_fault_e_plus,
    const double* __restrict__ d_fault_norm,
    const int* __restrict__ d_fault_m_node,
    const int* __restrict__ d_fault_p_node,
    const int* __restrict__ d_fault_p_fnode,
    const double* __restrict__ d_fault_tau0,
    const double* __restrict__ d_fault_Dc,
    double rsf_a, double rsf_b, double rsf_V0, double rsf_f0,
    double* __restrict__ d_fault_D,
    double* __restrict__ d_fault_psi,
    double* __restrict__ d_fault_V,
    double* __restrict__ d_fault_flux_m,
    double* __restrict__ d_fault_flux_p)
{
    constexpr int Np = (N + 1) * (N + 2) * (N + 3) / 6;
    constexpr int Nfp = (N + 1) * (N + 2) / 2;
    int pf = blockIdx.x * blockDim.x + threadIdx.x;
    if (pf >= F_fault * Nfp) return;

    int fid = pf / Nfp;
    int em = d_fault_e_minus[fid], ep = d_fault_e_plus[fid];
    int mm = d_fault_m_node[pf], mp = d_fault_p_node[pf];

    double rho_m, inv_rho_m, lam_m, mu_m, Zp_m, Zs_m, inv_Zp_m, inv_Zs_m;
    double rho_p, inv_rho_p, lam_p, mu_p, Zp_p, Zs_p, inv_Zp_p, inv_Zs_p;
    load_elem_material(d_elem_moduli, em, rho_m, inv_rho_m, lam_m, mu_m, Zp_m, Zs_m, inv_Zp_m, inv_Zs_m);
    load_elem_material(d_elem_moduli, ep, rho_p, inv_rho_p, lam_p, mu_p, Zp_p, Zs_p, inv_Zp_p, inv_Zs_p);

    double nx = d_fault_norm[fid * 5 + 0], ny = d_fault_norm[fid * 5 + 1], nz = d_fault_norm[fid * 5 + 2];
    double fsm = d_fault_norm[fid * 5 + 3], fsp = d_fault_norm[fid * 5 + 4];
    double tau0x = d_fault_tau0[pf * 3 + 0], tau0y = d_fault_tau0[pf * 3 + 1], tau0z = d_fault_tau0[pf * 3 + 2];
    double Dc = d_fault_Dc[pf];

    double D_n = d_fault_D[pf];
    double psi_n = d_fault_psi[pf];
    double uM_g[MAX_K_PRED][9], uP_g[MAX_K_PRED][9];
    double D_g[MAX_K_PRED], psi_g[MAX_K_PRED];
    double V_g[MAX_K_PRED], G_g[MAX_K_PRED];

    double qM0[9], qP0[9];
    #pragma unroll
    for (int v = 0; v < 9; ++v) {
        qM0[v] = stages.p[0][(static_cast<std::size_t>(em) * 9 + v) * Np + mm];
        qP0[v] = stages.p[0][(static_cast<std::size_t>(ep) * 9 + v) * Np + mp];
    }

    for (int j = 0; j < Q_t; ++j) {
        double tau = gl_tau.w[j] * dt_step;
        #pragma unroll
        for (int v = 0; v < 9; ++v) { uM_g[j][v] = qM0[v]; uP_g[j][v] = qP0[v]; }
        double D_init = D_n, psi_init = psi_n;
        double tau_pow = tau;
        for (int k = 1; k <= K_pred; ++k) {
            double ck = c_pred.w[k] * tau_pow;
            #pragma unroll
            for (int v = 0; v < 9; ++v) {
                uM_g[j][v] += ck * stages.p[k][(static_cast<std::size_t>(em) * 9 + v) * Np + mm];
                uP_g[j][v] += ck * stages.p[k][(static_cast<std::size_t>(ep) * 9 + v) * Np + mp];
            }
            if (fault_mode_code == 2) {
                D_init += ck * d_stages.p[k][pf];
                psi_init += ck * psi_stages.p[k][pf];
            }
            tau_pow *= tau;
        }
        D_g[j] = D_init;
        psi_g[j] = psi_init;
    }

    double gm_acc[9] = {0.0}, gp_acc[9] = {0.0};
    double dD_acc = 0.0, dpsi_acc = 0.0, last_V = 0.0;

    if (fault_mode_code == 0) {
        for (int j = 0; j < Q_t; ++j) {
            double wj = gl_w.w[j];
            double psi_j = psi_n + dt_step * dpsi_acc;
            double gm[9], gp[9], Vmag, Gpsi, Vvec[3], Ttot[3];
            solve_godunov_rsf_point(
                uM_g[j], uP_g[j], nx, ny, nz, fsm, fsp, tau0x, tau0y, tau0z,
                rsf_a, rsf_b, rsf_V0, rsf_f0, Dc, psi_j,
                inv_rho_m, lam_m, mu_m, Zp_m, Zs_m, inv_Zp_m, inv_Zs_m,
                inv_rho_p, lam_p, mu_p, Zp_p, Zs_p, inv_Zp_p, inv_Zs_p,
                gm, gp, Vmag, Gpsi, Vvec, Ttot);
            #pragma unroll
            for (int v = 0; v < 9; ++v) { gm_acc[v] += wj * gm[v]; gp_acc[v] += wj * gp[v]; }
            dD_acc += wj * Vmag;
            dpsi_acc += wj * Gpsi;
            last_V = Vmag;
        }
    } else {
        const int J_pic = N + 2;
        for (int it = 0; it < J_pic; ++it) {
            for (int j = 0; j < Q_t; ++j) {
                double gm[9], gp[9], Vmag, Gpsi, Vvec[3], Ttot[3];
                solve_godunov_rsf_point(
                    uM_g[j], uP_g[j], nx, ny, nz, fsm, fsp, tau0x, tau0y, tau0z,
                    rsf_a, rsf_b, rsf_V0, rsf_f0, Dc, psi_g[j],
                    inv_rho_m, lam_m, mu_m, Zp_m, Zs_m, inv_Zp_m, inv_Zs_m,
                    inv_rho_p, lam_p, mu_p, Zp_p, Zs_p, inv_Zp_p, inv_Zs_p,
                    gm, gp, Vmag, Gpsi, Vvec, Ttot);
                V_g[j] = Vmag;
                G_g[j] = Gpsi;
            }
            for (int j = 0; j < Q_t; ++j) {
                double sumV = 0.0, sumG = 0.0;
                for (int m = 0; m < Q_t; ++m) {
                    sumV += gl_A.a[j][m] * V_g[m];
                    sumG += gl_A.a[j][m] * G_g[m];
                }
                D_g[j] = D_n + dt_step * sumV;
                psi_g[j] = psi_n + dt_step * sumG;
            }
        }
        for (int j = 0; j < Q_t; ++j) {
            double wj = gl_w.w[j];
            double gm[9], gp[9], Vmag, Gpsi, Vvec[3], Ttot[3];
            solve_godunov_rsf_point(
                uM_g[j], uP_g[j], nx, ny, nz, fsm, fsp, tau0x, tau0y, tau0z,
                rsf_a, rsf_b, rsf_V0, rsf_f0, Dc, psi_g[j],
                inv_rho_m, lam_m, mu_m, Zp_m, Zs_m, inv_Zp_m, inv_Zs_m,
                inv_rho_p, lam_p, mu_p, Zp_p, Zs_p, inv_Zp_p, inv_Zs_p,
                gm, gp, Vmag, Gpsi, Vvec, Ttot);
            #pragma unroll
            for (int v = 0; v < 9; ++v) { gm_acc[v] += wj * gm[v]; gp_acc[v] += wj * gp[v]; }
            dD_acc += wj * Vmag;
            dpsi_acc += wj * Gpsi;
            last_V = Vmag;
        }
    }

    d_fault_D[pf] = D_n + dt_step * dD_acc;
    d_fault_psi[pf] = psi_n + dt_step * dpsi_acc;
    d_fault_V[pf] = last_V;
    std::size_t pf_plus = static_cast<std::size_t>(fid) * Nfp + d_fault_p_fnode[pf];
    #pragma unroll
    for (int v = 0; v < 9; ++v) {
        d_fault_flux_m[static_cast<std::size_t>(pf) * 9 + v] = gm_acc[v];
        d_fault_flux_p[pf_plus * 9 + v] = gp_acc[v];
    }
}

// Instantaneous fault solve (Stage 1 of predictor, residual check, or RK3 stage)
template <int N>
__global__ void kernel_fault_instantaneous(
    int F_fault,
    const double* __restrict__ d_Q,
    const double* __restrict__ d_elem_moduli,
    const int* __restrict__ d_fault_e_minus,
    const int* __restrict__ d_fault_e_plus,
    const double* __restrict__ d_fault_norm,
    const int* __restrict__ d_fault_m_node,
    const int* __restrict__ d_fault_p_node,
    const int* __restrict__ d_fault_p_fnode,
    const double* __restrict__ d_fault_tau0,
    const double* __restrict__ d_fault_mus,
    const double* __restrict__ d_fault_mud,
    const double* __restrict__ d_fault_Dc,
    const double* __restrict__ d_fault_C0,
    const double* __restrict__ d_fault_D,
    double* __restrict__ d_fault_flux_m,
    double* __restrict__ d_fault_flux_p,
    double* __restrict__ d_fault_V_out,
    double* __restrict__ d_fault_Ttot_out)
{
    constexpr int Np = (N + 1) * (N + 2) * (N + 3) / 6;
    constexpr int Nfp = (N + 1) * (N + 2) / 2;
    int pf = blockIdx.x * blockDim.x + threadIdx.x;
    if (pf >= F_fault * Nfp) return;

    int fid = pf / Nfp;
    int em = d_fault_e_minus[fid];
    int ep = d_fault_e_plus[fid];
    int mm = d_fault_m_node[pf];
    int mp = d_fault_p_node[pf];

    double rho_m, inv_rho_m, lam_m, mu_m, Zp_m, Zs_m, inv_Zp_m, inv_Zs_m;
    double rho_p, inv_rho_p, lam_p, mu_p, Zp_p, Zs_p, inv_Zp_p, inv_Zs_p;
    load_elem_material(d_elem_moduli, em, rho_m, inv_rho_m, lam_m, mu_m, Zp_m, Zs_m, inv_Zp_m, inv_Zs_m);
    load_elem_material(d_elem_moduli, ep, rho_p, inv_rho_p, lam_p, mu_p, Zp_p, Zs_p, inv_Zp_p, inv_Zs_p);

    double nx = d_fault_norm[fid * 5 + 0];
    double ny = d_fault_norm[fid * 5 + 1];
    double nz = d_fault_norm[fid * 5 + 2];
    double fsm = d_fault_norm[fid * 5 + 3];
    double fsp = d_fault_norm[fid * 5 + 4];

    double uM[9], uP[9];
    #pragma unroll
    for (int v = 0; v < 9; ++v) {
        uM[v] = d_Q[(static_cast<std::size_t>(em) * 9 + v) * Np + mm];
        uP[v] = d_Q[(static_cast<std::size_t>(ep) * 9 + v) * Np + mp];
    }

    double gm[9], gp[9], Vmag, Vvec[3], Ttot[3];
    solve_godunov_lsw_point(
        uM, uP, nx, ny, nz, fsm, fsp,
        d_fault_tau0[pf * 3 + 0], d_fault_tau0[pf * 3 + 1], d_fault_tau0[pf * 3 + 2],
        d_fault_mus[pf], d_fault_mud[pf], d_fault_Dc[pf], d_fault_C0[pf],
        d_fault_D[pf],
        inv_rho_m, lam_m, mu_m, Zp_m, Zs_m, inv_Zp_m, inv_Zs_m,
        inv_rho_p, lam_p, mu_p, Zp_p, Zs_p, inv_Zp_p, inv_Zs_p,
        gm, gp, Vmag, Vvec, Ttot);

    std::size_t pf_plus = static_cast<std::size_t>(fid) * Nfp + d_fault_p_fnode[pf];
    #pragma unroll
    for (int v = 0; v < 9; ++v) {
        d_fault_flux_m[static_cast<std::size_t>(pf) * 9 + v] = gm[v];
        d_fault_flux_p[pf_plus * 9 + v] = gp[v];
    }
    if (d_fault_V_out) d_fault_V_out[pf] = Vmag;
    if (d_fault_Ttot_out) {
        d_fault_Ttot_out[pf * 3 + 0] = Ttot[0];
        d_fault_Ttot_out[pf * 3 + 1] = Ttot[1];
        d_fault_Ttot_out[pf * 3 + 2] = Ttot[2];
    }
}

// Theorem 3: Exact 3D Bimaterial Cauchy-Product Taylor-Jet Fault Derivative Kernel for Stage k >= 2
template <int N>
__global__ void kernel_fault_coupled_jet(
    int F_fault, int stage_k,
    StagePtrs stages,
    StagePtrs d_stages,
    const double* __restrict__ d_elem_moduli,
    const int* __restrict__ d_fault_e_minus,
    const int* __restrict__ d_fault_e_plus,
    const double* __restrict__ d_fault_norm,
    const int* __restrict__ d_fault_m_node,
    const int* __restrict__ d_fault_p_node,
    const int* __restrict__ d_fault_p_fnode,
    const double* __restrict__ d_fault_tau0,
    const double* __restrict__ d_fault_mus,
    const double* __restrict__ d_fault_mud,
    const double* __restrict__ d_fault_Dc,
    const double* __restrict__ d_fault_C0,
    double* __restrict__ d_fault_flux_m,
    double* __restrict__ d_fault_flux_p,
    double* __restrict__ d_fault_Dstage_out)
{
    constexpr int Np = (N + 1) * (N + 2) * (N + 3) / 6;
    constexpr int Nfp = (N + 1) * (N + 2) / 2;
    int pf = blockIdx.x * blockDim.x + threadIdx.x;
    if (pf >= F_fault * Nfp) return;

    const int r = stage_k - 1; // 1 <= r <= MAX_K_PRED - 1
    int fid = pf / Nfp;
    int em = d_fault_e_minus[fid];
    int ep = d_fault_e_plus[fid];
    int mm = d_fault_m_node[pf];
    int mp = d_fault_p_node[pf];

    double rho_m, inv_rho_m, lam_m, mu_m, Zp_m, Zs_m, inv_Zp_m, inv_Zs_m;
    double rho_p, inv_rho_p, lam_p, mu_p, Zp_p, Zs_p, inv_Zp_p, inv_Zs_p;
    load_elem_material(d_elem_moduli, em, rho_m, inv_rho_m, lam_m, mu_m, Zp_m, Zs_m, inv_Zp_m, inv_Zs_m);
    load_elem_material(d_elem_moduli, ep, rho_p, inv_rho_p, lam_p, mu_p, Zp_p, Zs_p, inv_Zp_p, inv_Zs_p);

    double inv_Zsum_p = 1.0 / (Zp_m + Zp_p);
    double wp_m = Zp_m * inv_Zsum_p;
    double eta_p = Zp_m * (Zp_p * inv_Zsum_p);
    double inv_Zsum_s = 1.0 / (Zs_m + Zs_p);
    double ws_m = Zs_m * inv_Zsum_s;
    double eta_s = Zs_m * (Zs_p * inv_Zsum_s);

    double nx = d_fault_norm[fid * 5 + 0];
    double ny = d_fault_norm[fid * 5 + 1];
    double nz = d_fault_norm[fid * 5 + 2];
    double fsm = d_fault_norm[fid * 5 + 3];
    double fsp = d_fault_norm[fid * 5 + 4];

    double tau0x = d_fault_tau0[pf * 3 + 0];
    double tau0y = d_fault_tau0[pf * 3 + 1];
    double tau0z = d_fault_tau0[pf * 3 + 2];
    double tau0n = tau0x * nx + tau0y * ny + tau0z * nz;
    double tau0t[3] = {tau0x - tau0n * nx, tau0y - tau0n * ny, tau0z - tau0n * nz};

    double mus = d_fault_mus[pf];
    double mud = d_fault_mud[pf];
    double Dc  = d_fault_Dc[pf];
    double C0  = d_fault_C0[pf];

    double TM_sc[MAX_K_PRED][3];
    double TP_sc[MAX_K_PRED][3];
    double Tn_star[MAX_K_PRED];
    double sigma_n[MAX_K_PRED];
    double Tlock_pert[MAX_K_PRED][3];
    double Tlock[MAX_K_PRED][3];
    double D_sc[MAX_K_PRED];

    double fact = 1.0;
    double Tn_tot0 = 0.0;
    for (int m = 0; m <= r; ++m) {
        if (m >= 2) fact *= double(m);
        double inv_f = 1.0 / fact;

        double uM[9], uP[9];
        #pragma unroll
        for (int v = 0; v < 9; ++v) {
            uM[v] = stages.p[m][(static_cast<std::size_t>(em) * 9 + v) * Np + mm] * inv_f;
            uP[v] = stages.p[m][(static_cast<std::size_t>(ep) * 9 + v) * Np + mp] * inv_f;
        }
        D_sc[m] = d_stages.p[m][pf] * inv_f;

        double TMx = uM[3] * nx + uM[6] * ny + uM[8] * nz;
        double TMy = uM[6] * nx + uM[4] * ny + uM[7] * nz;
        double TMz = uM[8] * nx + uM[7] * ny + uM[5] * nz;
        double TPx = uP[3] * nx + uP[6] * ny + uP[8] * nz;
        double TPy = uP[6] * nx + uP[4] * ny + uP[7] * nz;
        double TPz = uP[8] * nx + uP[7] * ny + uP[5] * nz;

        TM_sc[m][0] = TMx; TM_sc[m][1] = TMy; TM_sc[m][2] = TMz;
        TP_sc[m][0] = TPx; TP_sc[m][1] = TPy; TP_sc[m][2] = TPz;

        double vnM = uM[0] * nx + uM[1] * ny + uM[2] * nz;
        double vnP = uP[0] * nx + uP[1] * ny + uP[2] * nz;
        double TnM = TMx * nx + TMy * ny + TMz * nz;
        double TnP = TPx * nx + TPy * ny + TPz * nz;

        Tn_star[m] = TnM + wp_m * (TnP - TnM) + eta_p * (vnP - vnM);
        double Tn_tot_m = (m == 0 ? tau0n : 0.0) + Tn_star[m];
        if (m == 0) Tn_tot0 = Tn_tot_m;
        sigma_n[m] = (Tn_tot0 < 0.0) ? (-Tn_tot_m) : 0.0;

        double vtauM[3] = {uM[0] - vnM * nx, uM[1] - vnM * ny, uM[2] - vnM * nz};
        double vtauP[3] = {uP[0] - vnP * nx, uP[1] - vnP * ny, uP[2] - vnP * nz};
        double TtauM[3] = {TMx - TnM * nx, TMy - TnM * ny, TMz - TnM * nz};
        double TtauP[3] = {TPx - TnP * nx, TPy - TnP * ny, TPz - TnP * nz};

        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            Tlock_pert[m][c] = TtauM[c] + ws_m * (TtauP[c] - TtauM[c]) + eta_s * (vtauP[c] - vtauM[c]);
            Tlock[m][c] = (m == 0 ? tau0t[c] : 0.0) + Tlock_pert[m][c];
        }
    }
    const double fact_r = fact; // r!

    double tau_lock[MAX_K_PRED];
    double e_dir[MAX_K_PRED][3];
    double mu_f[MAX_K_PRED];
    double tau_str[MAX_K_PRED];
    double V_sc[MAX_K_PRED];

    tau_lock[0] = sqrt(Tlock[0][0] * Tlock[0][0] + Tlock[0][1] * Tlock[0][1] + Tlock[0][2] * Tlock[0][2]);
    double D0 = D_sc[0];
    double frac0 = (Dc > 0.0) ? fmin(fmax(D0 / Dc, 0.0), 1.0) : 1.0;
    mu_f[0] = mus - (mus - mud) * frac0;
    tau_str[0] = C0 + mu_f[0] * sigma_n[0];

    bool sliding = (tau_lock[0] > tau_str[0] && tau_lock[0] > 0.0);
    double Ttau_star_r[3];
    double V_r_sc = 0.0;

    if (!sliding) {
        Ttau_star_r[0] = Tlock_pert[r][0];
        Ttau_star_r[1] = Tlock_pert[r][1];
        Ttau_star_r[2] = Tlock_pert[r][2];
        V_r_sc = 0.0;
    } else {
        double inv_tl0 = 1.0 / tau_lock[0];
        e_dir[0][0] = Tlock[0][0] * inv_tl0;
        e_dir[0][1] = Tlock[0][1] * inv_tl0;
        e_dir[0][2] = Tlock[0][2] * inv_tl0;
        V_sc[0] = (tau_lock[0] - tau_str[0]) / eta_s;

        bool active_weak = (Dc > 0.0 && D0 >= 0.0 && D0 < Dc);
        double dmu_dD = active_weak ? (-(mus - mud) / Dc) : 0.0;

        for (int m = 1; m <= r; ++m) {
            double dot_sum = 0.0;
            for (int j = 0; j <= m; ++j) {
                dot_sum += Tlock[j][0] * Tlock[m - j][0]
                         + Tlock[j][1] * Tlock[m - j][1]
                         + Tlock[j][2] * Tlock[m - j][2];
            }
            double mid_sum = 0.0;
            for (int j = 1; j < m; ++j) {
                mid_sum += tau_lock[j] * tau_lock[m - j];
            }
            tau_lock[m] = 0.5 * inv_tl0 * (dot_sum - mid_sum);

            #pragma unroll
            for (int c = 0; c < 3; ++c) {
                double acc = Tlock[m][c];
                for (int j = 1; j <= m; ++j) {
                    acc -= tau_lock[j] * e_dir[m - j][c];
                }
                e_dir[m][c] = acc * inv_tl0;
            }

            mu_f[m] = dmu_dD * D_sc[m];
            double str_m = 0.0;
            for (int j = 0; j <= m; ++j) {
                str_m += mu_f[j] * sigma_n[m - j];
            }
            tau_str[m] = str_m;
            V_sc[m] = (tau_lock[m] - tau_str[m]) / eta_s;
        }

        double Vvec_r[3] = {0.0, 0.0, 0.0};
        for (int j = 0; j <= r; ++j) {
            Vvec_r[0] += V_sc[j] * e_dir[r - j][0];
            Vvec_r[1] += V_sc[j] * e_dir[r - j][1];
            Vvec_r[2] += V_sc[j] * e_dir[r - j][2];
        }
        Ttau_star_r[0] = Tlock_pert[r][0] - eta_s * Vvec_r[0];
        Ttau_star_r[1] = Tlock_pert[r][1] - eta_s * Vvec_r[1];
        Ttau_star_r[2] = Tlock_pert[r][2] - eta_s * Vvec_r[2];
        V_r_sc = V_sc[r];
    }

    double Tstar_r_x = Tn_star[r] * nx + Ttau_star_r[0];
    double Tstar_r_y = Tn_star[r] * ny + Ttau_star_r[1];
    double Tstar_r_z = Tn_star[r] * nz + Ttau_star_r[2];

    // Unscaled stage-k (r = k - 1) fluctuations = r! * (scaled fluctuation)
    double dTm_x = fact_r * (Tstar_r_x - TM_sc[r][0]);
    double dTm_y = fact_r * (Tstar_r_y - TM_sc[r][1]);
    double dTm_z = fact_r * (Tstar_r_z - TM_sc[r][2]);
    double dTm_n = dTm_x * nx + dTm_y * ny + dTm_z * nz;
    double dVm_x = dTm_x * inv_Zs_m + (inv_Zp_m - inv_Zs_m) * dTm_n * nx;
    double dVm_y = dTm_y * inv_Zs_m + (inv_Zp_m - inv_Zs_m) * dTm_n * ny;
    double dVm_z = dTm_z * inv_Zs_m + (inv_Zp_m - inv_Zs_m) * dTm_n * nz;
    double gm[9], gp[9];
    make_fluctuation(dTm_x, dTm_y, dTm_z, dVm_x, dVm_y, dVm_z,
                     nx, ny, nz, inv_rho_m, lam_m, mu_m, fsm, gm);

    double dTp_x = fact_r * (TP_sc[r][0] - Tstar_r_x);
    double dTp_y = fact_r * (TP_sc[r][1] - Tstar_r_y);
    double dTp_z = fact_r * (TP_sc[r][2] - Tstar_r_z);
    double dTp_n = dTp_x * nx + dTp_y * ny + dTp_z * nz;
    double dVp_x = dTp_x * inv_Zs_p + (inv_Zp_p - inv_Zs_p) * dTp_n * nx;
    double dVp_y = dTp_y * inv_Zs_p + (inv_Zp_p - inv_Zs_p) * dTp_n * ny;
    double dVp_z = dTp_z * inv_Zs_p + (inv_Zp_p - inv_Zs_p) * dTp_n * nz;
    make_fluctuation(dTp_x, dTp_y, dTp_z, dVp_x, dVp_y, dVp_z,
                     -nx, -ny, -nz, inv_rho_p, lam_p, mu_p, fsp, gp);

    std::size_t pf_plus = static_cast<std::size_t>(fid) * Nfp + d_fault_p_fnode[pf];
    #pragma unroll
    for (int v = 0; v < 9; ++v) {
        d_fault_flux_m[static_cast<std::size_t>(pf) * 9 + v] = gm[v];
        d_fault_flux_p[pf_plus * 9 + v] = gp[v];
    }
    if (d_fault_Dstage_out) {
        d_fault_Dstage_out[pf] = fact_r * V_r_sc;
    }
}

// Space-Time Gauss-Legendre Corrector Fault Kernel (evaluates q~(tau_j) at Q_t points)
// fault_mode_code: 0 = frozen_fwd, 1 = frozen_gl (A^{GL} Picard), 2 = coupled_gl (Theorem 3 jet + A^{GL} Picard)
template <int N>
__global__ void kernel_fault_corrector_gauss(
    int F_fault, int K_pred, int Q_t, int fault_mode_code,
    double t_step_start, double dt_step,
    StagePtrs stages,
    StagePtrs d_stages,
    CoeffPack c_pred,
    CoeffPack gl_tau,
    CoeffPack gl_w,
    MatPack gl_A,
    const double* __restrict__ d_elem_moduli,
    const int* __restrict__ d_fault_e_minus,
    const int* __restrict__ d_fault_e_plus,
    const double* __restrict__ d_fault_norm,
    const int* __restrict__ d_fault_m_node,
    const int* __restrict__ d_fault_p_node,
    const int* __restrict__ d_fault_p_fnode,
    const double* __restrict__ d_fault_tau0,
    const double* __restrict__ d_fault_mus,
    const double* __restrict__ d_fault_mud,
    const double* __restrict__ d_fault_Dc,
    const double* __restrict__ d_fault_C0,
    double* __restrict__ d_fault_D,
    double* __restrict__ d_fault_Svec,
    double* __restrict__ d_fault_V,
    double* __restrict__ d_fault_Vvec,
    double* __restrict__ d_fault_Ttot,
    double* __restrict__ d_fault_ruptime,
    double* __restrict__ d_fault_peakV,
    double* __restrict__ d_fault_flux_m,
    double* __restrict__ d_fault_flux_p)
{
    constexpr int Np = (N + 1) * (N + 2) * (N + 3) / 6;
    constexpr int Nfp = (N + 1) * (N + 2) / 2;
    int pf = blockIdx.x * blockDim.x + threadIdx.x;
    if (pf >= F_fault * Nfp) return;

    int fid = pf / Nfp;
    int em = d_fault_e_minus[fid];
    int ep = d_fault_e_plus[fid];
    int mm = d_fault_m_node[pf];
    int mp = d_fault_p_node[pf];

    double rho_m, inv_rho_m, lam_m, mu_m, Zp_m, Zs_m, inv_Zp_m, inv_Zs_m;
    double rho_p, inv_rho_p, lam_p, mu_p, Zp_p, Zs_p, inv_Zp_p, inv_Zs_p;
    load_elem_material(d_elem_moduli, em, rho_m, inv_rho_m, lam_m, mu_m, Zp_m, Zs_m, inv_Zp_m, inv_Zs_m);
    load_elem_material(d_elem_moduli, ep, rho_p, inv_rho_p, lam_p, mu_p, Zp_p, Zs_p, inv_Zp_p, inv_Zs_p);

    double nx = d_fault_norm[fid * 5 + 0];
    double ny = d_fault_norm[fid * 5 + 1];
    double nz = d_fault_norm[fid * 5 + 2];
    double fsm = d_fault_norm[fid * 5 + 3];
    double fsp = d_fault_norm[fid * 5 + 4];

    double tau0x = d_fault_tau0[pf * 3 + 0];
    double tau0y = d_fault_tau0[pf * 3 + 1];
    double tau0z = d_fault_tau0[pf * 3 + 2];
    double mus = d_fault_mus[pf];
    double mud = d_fault_mud[pf];
    double Dc  = d_fault_Dc[pf];
    double C0  = d_fault_C0[pf];

    double D_n = d_fault_D[pf];
    double dD_acc = 0.0;
    double dS_acc[3] = {0.0, 0.0, 0.0};
    double gm_acc[9] = {0.0}, gp_acc[9] = {0.0};
    double last_V = 0.0, last_Vvec[3] = {0.0, 0.0, 0.0}, last_Ttot[3] = {0.0, 0.0, 0.0};
    double ruptime = d_fault_ruptime[pf];
    double peakV = d_fault_peakV[pf];

    // Load base states q^n once
    double qM0[9], qP0[9];
    #pragma unroll
    for (int v = 0; v < 9; ++v) {
        qM0[v] = stages.p[0][(static_cast<std::size_t>(em) * 9 + v) * Np + mm];
        qP0[v] = stages.p[0][(static_cast<std::size_t>(ep) * 9 + v) * Np + mp];
    }

    if (fault_mode_code == 0) {
        for (int j = 0; j < Q_t; ++j) {
            double tau = gl_tau.w[j] * dt_step;
            double wj  = gl_w.w[j];

            double uM[9], uP[9];
            #pragma unroll
            for (int v = 0; v < 9; ++v) {
                uM[v] = qM0[v];
                uP[v] = qP0[v];
            }
            double tau_pow = tau;
            for (int k = 1; k <= K_pred; ++k) {
                double ck = c_pred.w[k] * tau_pow;
                #pragma unroll
                for (int v = 0; v < 9; ++v) {
                    uM[v] += ck * stages.p[k][(static_cast<std::size_t>(em) * 9 + v) * Np + mm];
                    uP[v] += ck * stages.p[k][(static_cast<std::size_t>(ep) * 9 + v) * Np + mp];
                }
                tau_pow *= tau;
            }

            double D_j = D_n + dt_step * dD_acc;
            double gm[9], gp[9], Vmag, Vvec[3], Ttot[3];
            solve_godunov_lsw_point(
                uM, uP, nx, ny, nz, fsm, fsp,
                tau0x, tau0y, tau0z, mus, mud, Dc, C0, D_j,
                inv_rho_m, lam_m, mu_m, Zp_m, Zs_m, inv_Zp_m, inv_Zs_m,
                inv_rho_p, lam_p, mu_p, Zp_p, Zs_p, inv_Zp_p, inv_Zs_p,
                gm, gp, Vmag, Vvec, Ttot);

            #pragma unroll
            for (int v = 0; v < 9; ++v) {
                gm_acc[v] += wj * gm[v];
                gp_acc[v] += wj * gp[v];
            }
            dD_acc += wj * Vmag;
            dS_acc[0] += wj * Vvec[0];
            dS_acc[1] += wj * Vvec[1];
            dS_acc[2] += wj * Vvec[2];
            last_V = Vmag;
            last_Vvec[0] = Vvec[0]; last_Vvec[1] = Vvec[1]; last_Vvec[2] = Vvec[2];
            last_Ttot[0] = Ttot[0]; last_Ttot[1] = Ttot[1]; last_Ttot[2] = Ttot[2];
            if (Vmag > peakV) peakV = Vmag;
            if (ruptime < 0.0 && Vmag >= 1.0e-3) {
                ruptime = t_step_start + tau;
            }
        }
    } else {
        // Gauss-Legendre Spectral Collocation Picard Solver (frozen_gl or Theorem 3 coupled_gl)
        double uM_g[MAX_K_PRED][9];
        double uP_g[MAX_K_PRED][9];
        double D_g[MAX_K_PRED];
        double V_g[MAX_K_PRED];

        double D_der_loc[MAX_K_PRED + 1];
        if (fault_mode_code == 2) {
            D_der_loc[0] = D_n;
            for (int k = 1; k <= K_pred; ++k) {
                D_der_loc[k] = d_stages.p[k][pf];
            }
        }

        for (int j = 0; j < Q_t; ++j) {
            double tau = gl_tau.w[j] * dt_step;
            #pragma unroll
            for (int v = 0; v < 9; ++v) {
                uM_g[j][v] = qM0[v];
                uP_g[j][v] = qP0[v];
            }
            double D_init = D_n;
            double tau_pow = tau;
            for (int k = 1; k <= K_pred; ++k) {
                double ck = c_pred.w[k] * tau_pow;
                #pragma unroll
                for (int v = 0; v < 9; ++v) {
                    uM_g[j][v] += ck * stages.p[k][(static_cast<std::size_t>(em) * 9 + v) * Np + mm];
                    uP_g[j][v] += ck * stages.p[k][(static_cast<std::size_t>(ep) * 9 + v) * Np + mp];
                }
                if (fault_mode_code == 2) {
                    D_init += ck * D_der_loc[k];
                }
                tau_pow *= tau;
            }
            D_g[j] = D_init;
        }

        const int J_pic = N + 2;
        for (int it = 0; it < J_pic; ++it) {
            bool any_V = false;
            for (int j = 0; j < Q_t; ++j) {
                double gm_tmp[9], gp_tmp[9], Vmag, Vvec[3], Ttot[3];
                solve_godunov_lsw_point(
                    uM_g[j], uP_g[j], nx, ny, nz, fsm, fsp,
                    tau0x, tau0y, tau0z, mus, mud, Dc, C0, D_g[j],
                    inv_rho_m, lam_m, mu_m, Zp_m, Zs_m, inv_Zp_m, inv_Zs_m,
                    inv_rho_p, lam_p, mu_p, Zp_p, Zs_p, inv_Zp_p, inv_Zs_p,
                    gm_tmp, gp_tmp, Vmag, Vvec, Ttot);
                V_g[j] = Vmag;
                if (Vmag != 0.0) any_V = true;
            }
            if (!any_V) {
                for (int j = 0; j < Q_t; ++j) D_g[j] = D_n;
                break;
            }
            for (int j = 0; j < Q_t; ++j) {
                double sum_aV = 0.0;
                for (int m = 0; m < Q_t; ++m) {
                    sum_aV += gl_A.a[j][m] * V_g[m];
                }
                D_g[j] = D_n + dt_step * sum_aV;
            }
        }

        for (int j = 0; j < Q_t; ++j) {
            double tau = gl_tau.w[j] * dt_step;
            double wj  = gl_w.w[j];
            double gm[9], gp[9], Vmag, Vvec[3], Ttot[3];
            solve_godunov_lsw_point(
                uM_g[j], uP_g[j], nx, ny, nz, fsm, fsp,
                tau0x, tau0y, tau0z, mus, mud, Dc, C0, D_g[j],
                inv_rho_m, lam_m, mu_m, Zp_m, Zs_m, inv_Zp_m, inv_Zs_m,
                inv_rho_p, lam_p, mu_p, Zp_p, Zs_p, inv_Zp_p, inv_Zs_p,
                gm, gp, Vmag, Vvec, Ttot);

            #pragma unroll
            for (int v = 0; v < 9; ++v) {
                gm_acc[v] += wj * gm[v];
                gp_acc[v] += wj * gp[v];
            }
            dD_acc += wj * Vmag;
            dS_acc[0] += wj * Vvec[0];
            dS_acc[1] += wj * Vvec[1];
            dS_acc[2] += wj * Vvec[2];
            last_V = Vmag;
            last_Vvec[0] = Vvec[0]; last_Vvec[1] = Vvec[1]; last_Vvec[2] = Vvec[2];
            last_Ttot[0] = Ttot[0]; last_Ttot[1] = Ttot[1]; last_Ttot[2] = Ttot[2];
            if (Vmag > peakV) peakV = Vmag;
            if (ruptime < 0.0 && Vmag >= 1.0e-3) {
                ruptime = t_step_start + tau;
            }
        }
    }

    // Preserve exact bitwise D_n when dD_acc == 0.0!
    if (dD_acc > 0.0) {
        d_fault_D[pf] = D_n + dt_step * dD_acc;
        d_fault_Svec[pf * 3 + 0] += dt_step * dS_acc[0];
        d_fault_Svec[pf * 3 + 1] += dt_step * dS_acc[1];
        d_fault_Svec[pf * 3 + 2] += dt_step * dS_acc[2];
    }
    d_fault_V[pf] = last_V;
    d_fault_Vvec[pf * 3 + 0] = last_Vvec[0];
    d_fault_Vvec[pf * 3 + 1] = last_Vvec[1];
    d_fault_Vvec[pf * 3 + 2] = last_Vvec[2];
    d_fault_Ttot[pf * 3 + 0] = last_Ttot[0];
    d_fault_Ttot[pf * 3 + 1] = last_Ttot[1];
    d_fault_Ttot[pf * 3 + 2] = last_Ttot[2];
    d_fault_ruptime[pf] = ruptime;
    d_fault_peakV[pf] = peakV;

    std::size_t pf_plus = static_cast<std::size_t>(fid) * Nfp + d_fault_p_fnode[pf];
    #pragma unroll
    for (int v = 0; v < 9; ++v) {
        d_fault_flux_m[static_cast<std::size_t>(pf) * 9 + v] = gm_acc[v];
        d_fault_flux_p[pf_plus * 9 + v] = gp_acc[v];
    }
}

// Build time-averaged volume state q_bar for cluster [elem_begin, elem_end)
template <int N>
__global__ void kernel_build_qbar(
    int elem_begin, int elem_end, int K_pred,
    StagePtrs stages, CoeffPack avg_w,
    double* __restrict__ d_Qbar)
{
    constexpr int Np = (N + 1) * (N + 2) * (N + 3) / 6;
    std::size_t count = static_cast<std::size_t>(elem_end - elem_begin) * 9 * Np;
    std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= count) return;

    std::size_t gidx = static_cast<std::size_t>(elem_begin) * 9 * Np + tid;
    double val = stages.p[0][gidx];
    for (int k = 1; k <= K_pred; ++k) {
        val += avg_w.w[k] * stages.p[k][gidx];
    }
    d_Qbar[gidx] = val;
}

// ============================================================================
// Fused 3D Volume Derivative + Face Gather + Riemann Flux + LTS Buffer + Lift
// ============================================================================
template <int N, int Be>
__global__ void kernel_volume_and_lift(
    int elem_begin,
    int elem_end,
    bool local_only,               // true for local_ck predictor & k>=2 of lagged
    bool is_corrector,             // true: d_Out += dt_step * R, and use LTS buffers
    bool use_precomp_fault_flux,   // true: Stage 1 & Corrector; false: k>=2 linear fault
    bool use_coarse_taylor,        // true when active cluster borders coarser cluster mid-step
    int coarse_taylor_min_k,       // k-1 in predictor, 0 in corrector
    int K_pred,
    double dt_step,
    double alpha_sigma,
    const double* __restrict__ d_elem_moduli,
    double eps_damp, bool eps_v3_global, double r_in_min, double visc_drag,
    const double* __restrict__ d_Dr,
    const double* __restrict__ d_Ds,
    const double* __restrict__ d_Dt,
    const double* __restrict__ d_LIFT,
    const double* __restrict__ d_Wdamp,
    const int* __restrict__ d_Fmask,
    const double* __restrict__ d_elem_metric,
    const double* __restrict__ d_elem_rin,
    const int* __restrict__ d_face_bc,
    const int* __restrict__ d_neigh_elem,
    const double* __restrict__ d_face_geom,
    const int* __restrict__ d_face_mapP,
    const int* __restrict__ d_coarse_cf_id,
    const int* __restrict__ d_fine_push_cf_id,
    const int* __restrict__ d_fine_push_perm,
    const int* __restrict__ d_elem_face_to_fault,
    const double* __restrict__ d_fault_flux_m,
    const double* __restrict__ d_fault_flux_p,
    const double* __restrict__ d_In,
    StagePtrs stages,
    CoeffPack coarse_w,
    double* __restrict__ d_cf_buf,
    double* __restrict__ d_Out)
{
    constexpr int Np = (N + 1) * (N + 2) * (N + 3) / 6;
    constexpr int Nfp = (N + 1) * (N + 2) / 2;

    __shared__ double s_Q[Be][9][Np + 1];
    __shared__ double s_G[Be][9][4 * Nfp + 1];

    const int m = threadIdx.x; // [0 .. Np - 1]
    const int b = threadIdx.y; // [0 .. Be - 1]
    const int e = elem_begin + blockIdx.x * Be + b;
    const bool valid_e = (e < elem_end);

    if (valid_e) {
        #pragma unroll
        for (int v = 0; v < 9; ++v) {
            s_Q[b][v][m] = d_In[(static_cast<std::size_t>(e) * 9 + v) * Np + m];
        }
    }
    __syncthreads();

    double r_acc[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    if (valid_e) {
        double rho_m, inv_rho_m, lam_m, mu_m, Zp_m, Zs_m, inv_Zp_m, inv_Zs_m;
        load_elem_material(d_elem_moduli, e,
                           rho_m, inv_rho_m, lam_m, mu_m, Zp_m, Zs_m, inv_Zp_m, inv_Zs_m);

        // 1. Element-local 3D strong-form volume derivatives
        double dr_u[9] = {0.0}, ds_u[9] = {0.0}, dt_u[9] = {0.0};
        #pragma unroll
        for (int j = 0; j < Np; ++j) {
            double dr = __ldg(&d_Dr[m * Np + j]);
            double ds = __ldg(&d_Ds[m * Np + j]);
            double dt = __ldg(&d_Dt[m * Np + j]);
            #pragma unroll
            for (int v = 0; v < 9; ++v) {
                double qv = s_Q[b][v][j];
                dr_u[v] += dr * qv;
                ds_u[v] += ds * qv;
                dt_u[v] += dt * qv;
            }
        }

        const double* gm = &d_elem_metric[static_cast<std::size_t>(e) * 10];
        double rx = gm[0], ry = gm[1], rz = gm[2];
        double sx = gm[3], sy = gm[4], sz = gm[5];
        double tx = gm[6], ty = gm[7], tz = gm[8];

        double dx_vx  = rx * dr_u[0] + sx * ds_u[0] + tx * dt_u[0];
        double dy_vx  = ry * dr_u[0] + sy * ds_u[0] + ty * dt_u[0];
        double dz_vx  = rz * dr_u[0] + sz * ds_u[0] + tz * dt_u[0];

        double dx_vy  = rx * dr_u[1] + sx * ds_u[1] + tx * dt_u[1];
        double dy_vy  = ry * dr_u[1] + sy * ds_u[1] + ty * dt_u[1];
        double dz_vy  = rz * dr_u[1] + sz * ds_u[1] + tz * dt_u[1];

        double dx_vz  = rx * dr_u[2] + sx * ds_u[2] + tx * dt_u[2];
        double dy_vz  = ry * dr_u[2] + sy * ds_u[2] + ty * dt_u[2];
        double dz_vz  = rz * dr_u[2] + sz * ds_u[2] + tz * dt_u[2];

        double dx_sxx = rx * dr_u[3] + sx * ds_u[3] + tx * dt_u[3];
        double dy_syy = ry * dr_u[4] + sy * ds_u[4] + ty * dt_u[4];
        double dz_szz = rz * dr_u[5] + sz * ds_u[5] + tz * dt_u[5];

        double dx_sxy = rx * dr_u[6] + sx * ds_u[6] + tx * dt_u[6];
        double dy_sxy = ry * dr_u[6] + sy * ds_u[6] + ty * dt_u[6];

        double dy_syz = ry * dr_u[7] + sy * ds_u[7] + ty * dt_u[7];
        double dz_syz = rz * dr_u[7] + sz * ds_u[7] + tz * dt_u[7];

        double dx_sxz = rx * dr_u[8] + sx * ds_u[8] + tx * dt_u[8];
        double dz_sxz = rz * dr_u[8] + sz * ds_u[8] + tz * dt_u[8];

        double div_v = dx_vx + dy_vy + dz_vz;

        r_acc[0] = inv_rho_m * (dx_sxx + dy_sxy + dz_sxz);
        r_acc[1] = inv_rho_m * (dx_sxy + dy_syy + dz_syz);
        r_acc[2] = inv_rho_m * (dx_sxz + dy_syz + dz_szz);

        r_acc[3] = lam_m * div_v + 2.0 * mu_m * dx_vx;
        r_acc[4] = lam_m * div_v + 2.0 * mu_m * dy_vy;
        r_acc[5] = lam_m * div_v + 2.0 * mu_m * dz_vz;
        r_acc[6] = mu_m * (dy_vx + dx_vy);
        r_acc[7] = mu_m * (dz_vy + dy_vz);
        r_acc[8] = mu_m * (dz_vx + dx_vz);

        // Optional modal velocity damping ONLY if eps_damp > 0.0 (strictly 0 for FC-WB-ADER!)
        if (eps_damp > 0.0) {
            double h_scale = eps_v3_global ? (2.0 * r_in_min) : (2.0 * d_elem_rin[e]);
            double cp = Zp_m * inv_rho_m;
            double gamma_modal = eps_damp * cp / h_scale;
            double dv0 = 0.0, dv1 = 0.0, dv2 = 0.0;
            #pragma unroll
            for (int j = 0; j < Np; ++j) {
                double w_mj = __ldg(&d_Wdamp[m * Np + j]);
                dv0 += w_mj * s_Q[b][0][j];
                dv1 += w_mj * s_Q[b][1][j];
                dv2 += w_mj * s_Q[b][2][j];
            }
            r_acc[0] -= gamma_modal * dv0;
            r_acc[1] -= gamma_modal * dv1;
            r_acc[2] -= gamma_modal * dv2;
        }

        // Physical viscous settling drag ONLY if visc_drag > 0.0 (strictly 0 in all benchmark runs!)
        if (visc_drag > 0.0) {
            r_acc[0] -= visc_drag * s_Q[b][0][m];
            r_acc[1] -= visc_drag * s_Q[b][1][m];
            r_acc[2] -= visc_drag * s_Q[b][2][m];
        }

        // 2. Surface numerical flux fluctuations across all 4*Nfp face nodes
        if (!local_only) {
            for (int fn = m; fn < 4 * Nfp; fn += Np) {
                int f = fn / Nfp;
                int i = fn - f * Nfp;
                int ef = e * 4 + f;
                int bc = d_face_bc[ef];

                const double* fg = &d_face_geom[static_cast<std::size_t>(ef) * 4];
                double nx = fg[0], ny = fg[1], nz = fg[2], fscale = fg[3];

                if ((bc == BC_FAULT_MINUS || bc == BC_FAULT_PLUS) && use_precomp_fault_flux) {
                    int fid = d_elem_face_to_fault[ef];
                    std::size_t pf = static_cast<std::size_t>(fid) * Nfp + i;
                    const double* src = (bc == BC_FAULT_MINUS) ? d_fault_flux_m : d_fault_flux_p;
                    #pragma unroll
                    for (int v = 0; v < 9; ++v) {
                        s_G[b][v][fn] = src[pf * 9 + v];
                    }
                } else if (is_corrector && d_coarse_cf_id[ef] >= 0) {
                    // Coarse face reading time-averaged unscaled flux accumulated by fine neighbor
                    int cf_slot = d_coarse_cf_id[ef];
                    std::size_t base = (static_cast<std::size_t>(cf_slot) * Nfp + i) * 9;
                    #pragma unroll
                    for (int v = 0; v < 9; ++v) {
                        s_G[b][v][fn] = fscale * d_cf_buf[base + v];
                    }
                } else {
                    int m_own = __ldg(&d_Fmask[fn]);
                    double uM[9], uP[9] = {0.0};
                    #pragma unroll
                    for (int v = 0; v < 9; ++v) uM[v] = s_Q[b][v][m_own];

                    double rho_p = rho_m, inv_rho_p = inv_rho_m, lam_p = lam_m, mu_p = mu_m;
                    double Zp_p = Zp_m, Zs_p = Zs_m, inv_Zp_p = inv_Zp_m, inv_Zs_p = inv_Zs_m;

                    int ep = d_neigh_elem[ef];
                    if (ep >= 0) {
                        load_elem_material(d_elem_moduli, ep,
                                           rho_p, inv_rho_p, lam_p, mu_p, Zp_p, Zs_p, inv_Zp_p, inv_Zs_p);
                        int mP = d_face_mapP[static_cast<std::size_t>(ef) * Nfp + i];
                        if (use_coarse_taylor && ep >= elem_end) {
                            // Neighbor belongs to coarser LTS cluster currently mid-step!
                            #pragma unroll
                            for (int v = 0; v < 9; ++v) uP[v] = 0.0;
                            for (int k = coarse_taylor_min_k; k <= K_pred; ++k) {
                                double wk = coarse_w.w[k];
                                #pragma unroll
                                for (int v = 0; v < 9; ++v) {
                                    uP[v] += wk * stages.p[k][(static_cast<std::size_t>(ep) * 9 + v) * Np + mP];
                                }
                            }
                        } else {
                            #pragma unroll
                            for (int v = 0; v < 9; ++v) {
                                uP[v] = d_In[(static_cast<std::size_t>(ep) * 9 + v) * Np + mP];
                            }
                        }
                    }

                    int push_slot = is_corrector ? d_fine_push_cf_id[ef] : -1;
                    double g_own[9], g_opp[9];
                    eval_linear_face_flux(
                        bc, uM, uP, nx, ny, nz, fscale,
                        inv_rho_m, lam_m, mu_m, Zp_m, Zs_m, inv_Zp_m, inv_Zs_m,
                        inv_rho_p, lam_p, mu_p, Zp_p, Zs_p,
                        alpha_sigma, g_own, (push_slot >= 0), g_opp);

                    #pragma unroll
                    for (int v = 0; v < 9; ++v) s_G[b][v][fn] = g_own[v];

                    if (push_slot >= 0) {
                        int jc = d_fine_push_perm[static_cast<std::size_t>(ef) * Nfp + i];
                        std::size_t dst = (static_cast<std::size_t>(push_slot) * Nfp + jc) * 9;
                        #pragma unroll
                        for (int v = 0; v < 9; ++v) {
                            d_cf_buf[dst + v] += g_opp[v];
                        }
                    }
                }
            }
        }
    }
    __syncthreads();

    if (valid_e) {
        if (!local_only) {
            #pragma unroll
            for (int fn = 0; fn < 4 * Nfp; ++fn) {
                double lf = __ldg(&d_LIFT[m * (4 * Nfp) + fn]);
                #pragma unroll
                for (int v = 0; v < 9; ++v) {
                    r_acc[v] += lf * s_G[b][v][fn];
                }
            }
        }

        if (is_corrector) {
            #pragma unroll
            for (int v = 0; v < 9; ++v) {
                d_Out[(static_cast<std::size_t>(e) * 9 + v) * Np + m] += dt_step * r_acc[v];
            }
        } else {
            #pragma unroll
            for (int v = 0; v < 9; ++v) {
                d_Out[(static_cast<std::size_t>(e) * 9 + v) * Np + m] = r_acc[v];
            }
        }
    }
}

// ============================================================================
// SSP-RK3 Update Helper Kernels (for Test 2 equilibrium generation & reference)
// ============================================================================
__global__ void kernel_rk3_stage1(std::size_t n, double dt,
                                  const double* __restrict__ q0,
                                  const double* __restrict__ r,
                                  double* __restrict__ q) {
    std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) q[i] = q0[i] + dt * r[i];
}

__global__ void kernel_rk3_stage2(std::size_t n, double dt,
                                  const double* __restrict__ q0,
                                  const double* __restrict__ r,
                                  double* __restrict__ q1_inout) {
    std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) q1_inout[i] = 0.75 * q0[i] + 0.25 * (q1_inout[i] + dt * r[i]);
}

__global__ void kernel_rk3_stage3(std::size_t n, double dt,
                                  const double* __restrict__ q0,
                                  const double* __restrict__ q2,
                                  const double* __restrict__ r,
                                  double* __restrict__ q) {
    std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) q[i] = (1.0 / 3.0) * q0[i] + (2.0 / 3.0) * (q2[i] + dt * r[i]);
}

// Fast block-level diagnostics kernel (max |v|, max |sigma|, elastic energy)
template <int N>
__global__ void kernel_element_stats(
    int E,
    const double* __restrict__ d_elem_moduli,
    const double* __restrict__ d_Q,
    const double* __restrict__ d_Mass,
    const double* __restrict__ d_elem_metric,
    double* __restrict__ d_block_out) // [gridDim.x * 3]: max_v, max_sig, sum_E
{
    constexpr int Np = (N + 1) * (N + 2) * (N + 3) / 6;
    __shared__ double s_max_v[256];
    __shared__ double s_max_s[256];
    __shared__ double s_ene[256];

    int tid = threadIdx.x;
    int e = blockIdx.x * blockDim.x + tid;

    double loc_mv = 0.0, loc_ms = 0.0, loc_e = 0.0;
    if (e < E) {
        double rho = __ldg(&d_elem_moduli[static_cast<std::size_t>(e) * 3 + 0]);
        double lam = __ldg(&d_elem_moduli[static_cast<std::size_t>(e) * 3 + 1]);
        double mu  = __ldg(&d_elem_moduli[static_cast<std::size_t>(e) * 3 + 2]);
        double J = d_elem_metric[static_cast<std::size_t>(e) * 10 + 9];
        double chi = lam + 2.0 * mu;
        // Inverse Hooke compliance coefficients:
        // eps_ii = a * sig_ii + b * (sig_jj + sig_kk)
        double denom = chi * chi + lam * chi - 2.0 * lam * lam;
        double comp_a = (chi + lam) / denom;
        double comp_b = (-lam) / denom;
        double inv_mu = 1.0 / mu;

        double u[9][Np];
        #pragma unroll
        for (int v = 0; v < 9; ++v) {
            #pragma unroll
            for (int m = 0; m < Np; ++m) {
                double val = d_Q[(static_cast<std::size_t>(e) * 9 + v) * Np + m];
                u[v][m] = val;
                if (v < 3) loc_mv = fmax(loc_mv, fabs(val));
                else       loc_ms = fmax(loc_ms, fabs(val));
            }
        }
        // Quadrature via exact Mass matrix: 0.5 * J * sum_{m,n} q_m M_{mn} (C^{-1} q_n)
        for (int m = 0; m < Np; ++m) {
            double exx = comp_a * u[3][m] + comp_b * (u[4][m] + u[5][m]);
            double eyy = comp_a * u[4][m] + comp_b * (u[3][m] + u[5][m]);
            double ezz = comp_a * u[5][m] + comp_b * (u[3][m] + u[4][m]);
            double gxy = inv_mu * u[6][m];
            double gyz = inv_mu * u[7][m];
            double gxz = inv_mu * u[8][m];

            double mq[9] = {0.0};
            for (int n = 0; n < Np; ++n) {
                double Mmn = d_Mass[m * Np + n];
                #pragma unroll
                for (int v = 0; v < 9; ++v) mq[v] += Mmn * u[v][n];
            }
            loc_e += 0.5 * J * (rho * (u[0][m]*mq[0] + u[1][m]*mq[1] + u[2][m]*mq[2]) +
                                exx * mq[3] + eyy * mq[4] + ezz * mq[5] +
                                gxy * mq[6] + gyz * mq[7] + gxz * mq[8]);
        }
    }

    s_max_v[tid] = loc_mv;
    s_max_s[tid] = loc_ms;
    s_ene[tid] = loc_e;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_max_v[tid] = fmax(s_max_v[tid], s_max_v[tid + s]);
            s_max_s[tid] = fmax(s_max_s[tid], s_max_s[tid + s]);
            s_ene[tid] += s_ene[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        d_block_out[blockIdx.x * 3 + 0] = s_max_v[0];
        d_block_out[blockIdx.x * 3 + 1] = s_max_s[0];
        d_block_out[blockIdx.x * 3 + 2] = s_ene[0];
    }
}

// ============================================================================
// Host Dispatch Wrappers (Templated over Order N = 3, 4, 5)
// ============================================================================
namespace {

template <int N>
void launch_volume_and_lift_impl(
    const WBAder3DGPU& s,
    int elem_begin, int elem_end,
    bool local_only, bool is_corrector, bool use_precomp_fault,
    bool use_coarse_taylor, int coarse_min_k,
    double dt_step,
    const double* d_In,
    const StagePtrs& stages,
    const CoeffPack& coarse_w,
    double* d_Out)
{
    int count = elem_end - elem_begin;
    if (count <= 0) return;

    constexpr int Np = (N + 1) * (N + 2) * (N + 3) / 6;
    constexpr int Be = (N == 3) ? 8 : 4;
    dim3 block(Np, Be, 1);
    dim3 grid((count + Be - 1) / Be, 1, 1);

    double alpha_sigma = (s.cfg.flux_mode == "upwind") ? 1.0 : 0.0;

    kernel_volume_and_lift<N, Be><<<grid, block>>>(
        elem_begin, elem_end,
        local_only, is_corrector, use_precomp_fault,
        use_coarse_taylor, coarse_min_k, s.K_pred,
        dt_step, alpha_sigma,
        s.d_elem_moduli,
        s.cfg.eps, s.cfg.eps_v3_global, s.mesh.r_in_min, s.cfg.settle_visc_drag,
        s.d_Dr, s.d_Ds, s.d_Dt, s.d_LIFT, s.d_Wdamp, s.d_Fmask,
        s.d_elem_metric, s.d_elem_rin,
        s.d_face_bc, s.d_neigh_elem, s.d_face_geom, s.d_face_mapP,
        s.d_coarse_cf_id, s.d_fine_push_cf_id, s.d_fine_push_perm,
        s.d_elem_face_to_fault, s.d_fault_flux_m, s.d_fault_flux_p,
        d_In, stages, coarse_w, s.d_cf_buf, d_Out);
}

void dispatch_volume_and_lift(
    const WBAder3DGPU& s,
    int elem_begin, int elem_end,
    bool local_only, bool is_corrector, bool use_precomp_fault,
    bool use_coarse_taylor, int coarse_min_k,
    double dt_step,
    const double* d_In,
    const StagePtrs& stages,
    const CoeffPack& coarse_w,
    double* d_Out)
{
    if (s.N == 3) {
        launch_volume_and_lift_impl<3>(s, elem_begin, elem_end, local_only, is_corrector,
                                       use_precomp_fault, use_coarse_taylor, coarse_min_k,
                                       dt_step, d_In, stages, coarse_w, d_Out);
    } else if (s.N == 4) {
        launch_volume_and_lift_impl<4>(s, elem_begin, elem_end, local_only, is_corrector,
                                       use_precomp_fault, use_coarse_taylor, coarse_min_k,
                                       dt_step, d_In, stages, coarse_w, d_Out);
    } else if (s.N == 5) {
        launch_volume_and_lift_impl<5>(s, elem_begin, elem_end, local_only, is_corrector,
                                       use_precomp_fault, use_coarse_taylor, coarse_min_k,
                                       dt_step, d_In, stages, coarse_w, d_Out);
    } else {
        throw std::runtime_error("Unsupported polynomial order N in CUDA kernel dispatch");
    }
}

void dispatch_fault_instantaneous(const WBAder3DGPU& s, const double* d_state,
                                  const double* d_D_cur,
                                  double* d_V_out = nullptr,
                                  double* d_Ttot_out = nullptr)
{
    if (s.F_fault <= 0) return;
    int total_pts = s.F_fault * s.Nfp;
    int threads = 128;
    int blocks = (total_pts + threads - 1) / threads;

    if (s.N == 3) {
        kernel_fault_instantaneous<3><<<blocks, threads>>>(
            s.F_fault, d_state, s.d_elem_moduli, s.d_fault_e_minus, s.d_fault_e_plus,
            s.d_fault_norm, s.d_fault_m_node, s.d_fault_p_node, s.d_fault_p_fnode,
            s.d_fault_tau0, s.d_fault_mus, s.d_fault_mud, s.d_fault_Dc, s.d_fault_C0,
            d_D_cur,
            s.d_fault_flux_m, s.d_fault_flux_p, d_V_out, d_Ttot_out);
    } else if (s.N == 4) {
        kernel_fault_instantaneous<4><<<blocks, threads>>>(
            s.F_fault, d_state, s.d_elem_moduli, s.d_fault_e_minus, s.d_fault_e_plus,
            s.d_fault_norm, s.d_fault_m_node, s.d_fault_p_node, s.d_fault_p_fnode,
            s.d_fault_tau0, s.d_fault_mus, s.d_fault_mud, s.d_fault_Dc, s.d_fault_C0,
            d_D_cur,
            s.d_fault_flux_m, s.d_fault_flux_p, d_V_out, d_Ttot_out);
    } else if (s.N == 5) {
        kernel_fault_instantaneous<5><<<blocks, threads>>>(
            s.F_fault, d_state, s.d_elem_moduli, s.d_fault_e_minus, s.d_fault_e_plus,
            s.d_fault_norm, s.d_fault_m_node, s.d_fault_p_node, s.d_fault_p_fnode,
            s.d_fault_tau0, s.d_fault_mus, s.d_fault_mud, s.d_fault_Dc, s.d_fault_C0,
            d_D_cur,
            s.d_fault_flux_m, s.d_fault_flux_p, d_V_out, d_Ttot_out);
    }
}

void dispatch_fault_coupled_jet(WBAder3DGPU& s, int stage_k,
                                const StagePtrs& stages, const StagePtrs& d_stages)
{
    if (s.F_fault <= 0) return;
    int total_pts = s.F_fault * s.Nfp;
    int threads = 128;
    int blocks = (total_pts + threads - 1) / threads;

    if (s.N == 3) {
        kernel_fault_coupled_jet<3><<<blocks, threads>>>(
            s.F_fault, stage_k, stages, d_stages, s.d_elem_moduli,
            s.d_fault_e_minus, s.d_fault_e_plus, s.d_fault_norm,
            s.d_fault_m_node, s.d_fault_p_node, s.d_fault_p_fnode,
            s.d_fault_tau0, s.d_fault_mus, s.d_fault_mud, s.d_fault_Dc, s.d_fault_C0,
            s.d_fault_flux_m, s.d_fault_flux_p, s.d_fault_Dstage[stage_k]);
    } else if (s.N == 4) {
        kernel_fault_coupled_jet<4><<<blocks, threads>>>(
            s.F_fault, stage_k, stages, d_stages, s.d_elem_moduli,
            s.d_fault_e_minus, s.d_fault_e_plus, s.d_fault_norm,
            s.d_fault_m_node, s.d_fault_p_node, s.d_fault_p_fnode,
            s.d_fault_tau0, s.d_fault_mus, s.d_fault_mud, s.d_fault_Dc, s.d_fault_C0,
            s.d_fault_flux_m, s.d_fault_flux_p, s.d_fault_Dstage[stage_k]);
    } else if (s.N == 5) {
        kernel_fault_coupled_jet<5><<<blocks, threads>>>(
            s.F_fault, stage_k, stages, d_stages, s.d_elem_moduli,
            s.d_fault_e_minus, s.d_fault_e_plus, s.d_fault_norm,
            s.d_fault_m_node, s.d_fault_p_node, s.d_fault_p_fnode,
            s.d_fault_tau0, s.d_fault_mus, s.d_fault_mud, s.d_fault_Dc, s.d_fault_C0,
            s.d_fault_flux_m, s.d_fault_flux_p, s.d_fault_Dstage[stage_k]);
    }
}

void dispatch_fault_corrector_gauss(WBAder3DGPU& s, double t_step_start, double dt_step,
                                    const StagePtrs& stages, const StagePtrs& d_stages)
{
    if (s.F_fault <= 0) return;
    int total_pts = s.F_fault * s.Nfp;
    int threads = 128;
    int blocks = (total_pts + threads - 1) / threads;

    CoeffPack cp_pack{}, tau_pack{}, w_pack{};
    for (int k = 0; k <= s.K_pred; ++k) cp_pack.w[k] = s.c_pred[k];
    for (int j = 0; j < s.Q_t; ++j) {
        tau_pack.w[j] = s.gl_tau[j];
        w_pack.w[j]   = s.gl_w[j];
    }

    int fm_code = 0;
    if (s.cfg.fault_mode == "frozen_gl") fm_code = 1;
    else if (s.cfg.fault_mode == "coupled_gl") fm_code = 2;

    if (s.N == 3) {
        kernel_fault_corrector_gauss<3><<<blocks, threads>>>(
            s.F_fault, s.K_pred, s.Q_t, fm_code, t_step_start, dt_step,
            stages, d_stages, cp_pack, tau_pack, w_pack, s.gl_A, s.d_elem_moduli,
            s.d_fault_e_minus, s.d_fault_e_plus, s.d_fault_norm,
            s.d_fault_m_node, s.d_fault_p_node, s.d_fault_p_fnode,
            s.d_fault_tau0, s.d_fault_mus, s.d_fault_mud, s.d_fault_Dc, s.d_fault_C0,
            s.d_fault_D, s.d_fault_Svec, s.d_fault_V, s.d_fault_Vvec, s.d_fault_Ttot,
            s.d_fault_ruptime, s.d_fault_peakV, s.d_fault_flux_m, s.d_fault_flux_p);
    } else if (s.N == 4) {
        kernel_fault_corrector_gauss<4><<<blocks, threads>>>(
            s.F_fault, s.K_pred, s.Q_t, fm_code, t_step_start, dt_step,
            stages, d_stages, cp_pack, tau_pack, w_pack, s.gl_A, s.d_elem_moduli,
            s.d_fault_e_minus, s.d_fault_e_plus, s.d_fault_norm,
            s.d_fault_m_node, s.d_fault_p_node, s.d_fault_p_fnode,
            s.d_fault_tau0, s.d_fault_mus, s.d_fault_mud, s.d_fault_Dc, s.d_fault_C0,
            s.d_fault_D, s.d_fault_Svec, s.d_fault_V, s.d_fault_Vvec, s.d_fault_Ttot,
            s.d_fault_ruptime, s.d_fault_peakV, s.d_fault_flux_m, s.d_fault_flux_p);
    } else if (s.N == 5) {
        kernel_fault_corrector_gauss<5><<<blocks, threads>>>(
            s.F_fault, s.K_pred, s.Q_t, fm_code, t_step_start, dt_step,
            stages, d_stages, cp_pack, tau_pack, w_pack, s.gl_A, s.d_elem_moduli,
            s.d_fault_e_minus, s.d_fault_e_plus, s.d_fault_norm,
            s.d_fault_m_node, s.d_fault_p_node, s.d_fault_p_fnode,
            s.d_fault_tau0, s.d_fault_mus, s.d_fault_mud, s.d_fault_Dc, s.d_fault_C0,
            s.d_fault_D, s.d_fault_Svec, s.d_fault_V, s.d_fault_Vvec, s.d_fault_Ttot,
            s.d_fault_ruptime, s.d_fault_peakV, s.d_fault_flux_m, s.d_fault_flux_p);
    }
}

void dispatch_fault_instantaneous_rsf(const WBAder3DGPU& s, const double* d_state,
                                      const double* d_psi_cur,
                                      double* d_V_out = nullptr,
                                      double* d_Gpsi_out = nullptr)
{
    if (s.F_fault <= 0) return;
    int total_pts = s.F_fault * s.Nfp;
    int threads = 128;
    int blocks = (total_pts + threads - 1) / threads;

    if (s.N == 3) {
        kernel_fault_instantaneous_rsf<3><<<blocks, threads>>>(
            s.F_fault, d_state, s.d_elem_moduli, s.d_fault_e_minus, s.d_fault_e_plus,
            s.d_fault_norm, s.d_fault_m_node, s.d_fault_p_node, s.d_fault_p_fnode,
            s.d_fault_tau0, s.d_fault_Dc, d_psi_cur,
            s.cfg.rsf_a, s.cfg.rsf_b, s.cfg.rsf_V0, s.cfg.rsf_f0,
            s.d_fault_flux_m, s.d_fault_flux_p, d_V_out, d_Gpsi_out);
    } else if (s.N == 4) {
        kernel_fault_instantaneous_rsf<4><<<blocks, threads>>>(
            s.F_fault, d_state, s.d_elem_moduli, s.d_fault_e_minus, s.d_fault_e_plus,
            s.d_fault_norm, s.d_fault_m_node, s.d_fault_p_node, s.d_fault_p_fnode,
            s.d_fault_tau0, s.d_fault_Dc, d_psi_cur,
            s.cfg.rsf_a, s.cfg.rsf_b, s.cfg.rsf_V0, s.cfg.rsf_f0,
            s.d_fault_flux_m, s.d_fault_flux_p, d_V_out, d_Gpsi_out);
    } else if (s.N == 5) {
        kernel_fault_instantaneous_rsf<5><<<blocks, threads>>>(
            s.F_fault, d_state, s.d_elem_moduli, s.d_fault_e_minus, s.d_fault_e_plus,
            s.d_fault_norm, s.d_fault_m_node, s.d_fault_p_node, s.d_fault_p_fnode,
            s.d_fault_tau0, s.d_fault_Dc, d_psi_cur,
            s.cfg.rsf_a, s.cfg.rsf_b, s.cfg.rsf_V0, s.cfg.rsf_f0,
            s.d_fault_flux_m, s.d_fault_flux_p, d_V_out, d_Gpsi_out);
    }
}

void dispatch_fault_coupled_jet_rsf(WBAder3DGPU& s, int stage_k,
                                    const StagePtrs& stages,
                                    const StagePtrs& d_stages,
                                    const StagePtrs& psi_stages)
{
    if (s.F_fault <= 0) return;
    int total_pts = s.F_fault * s.Nfp;
    int threads = 128;
    int blocks = (total_pts + threads - 1) / threads;

    if (s.N == 3) {
        kernel_fault_coupled_jet_rsf<3><<<blocks, threads>>>(
            s.F_fault, stage_k, stages, d_stages, psi_stages, s.d_elem_moduli,
            s.d_fault_e_minus, s.d_fault_e_plus, s.d_fault_norm,
            s.d_fault_m_node, s.d_fault_p_node, s.d_fault_p_fnode,
            s.d_fault_tau0, s.d_fault_Dc,
            s.cfg.rsf_a, s.cfg.rsf_b, s.cfg.rsf_V0, s.cfg.rsf_f0,
            s.d_fault_flux_m, s.d_fault_flux_p,
            s.d_fault_Dstage[stage_k], s.d_fault_psistage[stage_k]);
    } else if (s.N == 4) {
        kernel_fault_coupled_jet_rsf<4><<<blocks, threads>>>(
            s.F_fault, stage_k, stages, d_stages, psi_stages, s.d_elem_moduli,
            s.d_fault_e_minus, s.d_fault_e_plus, s.d_fault_norm,
            s.d_fault_m_node, s.d_fault_p_node, s.d_fault_p_fnode,
            s.d_fault_tau0, s.d_fault_Dc,
            s.cfg.rsf_a, s.cfg.rsf_b, s.cfg.rsf_V0, s.cfg.rsf_f0,
            s.d_fault_flux_m, s.d_fault_flux_p,
            s.d_fault_Dstage[stage_k], s.d_fault_psistage[stage_k]);
    } else if (s.N == 5) {
        kernel_fault_coupled_jet_rsf<5><<<blocks, threads>>>(
            s.F_fault, stage_k, stages, d_stages, psi_stages, s.d_elem_moduli,
            s.d_fault_e_minus, s.d_fault_e_plus, s.d_fault_norm,
            s.d_fault_m_node, s.d_fault_p_node, s.d_fault_p_fnode,
            s.d_fault_tau0, s.d_fault_Dc,
            s.cfg.rsf_a, s.cfg.rsf_b, s.cfg.rsf_V0, s.cfg.rsf_f0,
            s.d_fault_flux_m, s.d_fault_flux_p,
            s.d_fault_Dstage[stage_k], s.d_fault_psistage[stage_k]);
    }
}

void dispatch_fault_corrector_gauss_rsf(WBAder3DGPU& s, double dt_step,
                                        const StagePtrs& stages,
                                        const StagePtrs& d_stages,
                                        const StagePtrs& psi_stages)
{
    if (s.F_fault <= 0) return;
    int total_pts = s.F_fault * s.Nfp;
    int threads = 128;
    int blocks = (total_pts + threads - 1) / threads;

    CoeffPack cp_pack{}, tau_pack{}, w_pack{};
    for (int k = 0; k <= s.K_pred; ++k) cp_pack.w[k] = s.c_pred[k];
    for (int j = 0; j < s.Q_t; ++j) {
        tau_pack.w[j] = s.gl_tau[j];
        w_pack.w[j]   = s.gl_w[j];
    }

    int fm_code = 0;
    if (s.cfg.fault_mode == "frozen_gl") fm_code = 1;
    else if (s.cfg.fault_mode == "coupled_gl") fm_code = 2;

    if (s.N == 3) {
        kernel_fault_corrector_gauss_rsf<3><<<blocks, threads>>>(
            s.F_fault, s.K_pred, s.Q_t, fm_code, dt_step,
            stages, d_stages, psi_stages, cp_pack, tau_pack, w_pack, s.gl_A, s.d_elem_moduli,
            s.d_fault_e_minus, s.d_fault_e_plus, s.d_fault_norm,
            s.d_fault_m_node, s.d_fault_p_node, s.d_fault_p_fnode,
            s.d_fault_tau0, s.d_fault_Dc,
            s.cfg.rsf_a, s.cfg.rsf_b, s.cfg.rsf_V0, s.cfg.rsf_f0,
            s.d_fault_D, s.d_fault_psi, s.d_fault_V, s.d_fault_flux_m, s.d_fault_flux_p);
    } else if (s.N == 4) {
        kernel_fault_corrector_gauss_rsf<4><<<blocks, threads>>>(
            s.F_fault, s.K_pred, s.Q_t, fm_code, dt_step,
            stages, d_stages, psi_stages, cp_pack, tau_pack, w_pack, s.gl_A, s.d_elem_moduli,
            s.d_fault_e_minus, s.d_fault_e_plus, s.d_fault_norm,
            s.d_fault_m_node, s.d_fault_p_node, s.d_fault_p_fnode,
            s.d_fault_tau0, s.d_fault_Dc,
            s.cfg.rsf_a, s.cfg.rsf_b, s.cfg.rsf_V0, s.cfg.rsf_f0,
            s.d_fault_D, s.d_fault_psi, s.d_fault_V, s.d_fault_flux_m, s.d_fault_flux_p);
    } else if (s.N == 5) {
        kernel_fault_corrector_gauss_rsf<5><<<blocks, threads>>>(
            s.F_fault, s.K_pred, s.Q_t, fm_code, dt_step,
            stages, d_stages, psi_stages, cp_pack, tau_pack, w_pack, s.gl_A, s.d_elem_moduli,
            s.d_fault_e_minus, s.d_fault_e_plus, s.d_fault_norm,
            s.d_fault_m_node, s.d_fault_p_node, s.d_fault_p_fnode,
            s.d_fault_tau0, s.d_fault_Dc,
            s.cfg.rsf_a, s.cfg.rsf_b, s.cfg.rsf_V0, s.cfg.rsf_f0,
            s.d_fault_D, s.d_fault_psi, s.d_fault_V, s.d_fault_flux_m, s.d_fault_flux_p);
    }
}

void dispatch_build_qbar(const WBAder3DGPU& s, int elem_begin, int elem_end,
                         const StagePtrs& stages, const CoeffPack& avg_w)
{
    int count_e = elem_end - elem_begin;
    if (count_e <= 0) return;
    std::size_t n = static_cast<std::size_t>(count_e) * 9 * s.Np;
    int threads = 256;
    int blocks = static_cast<int>((n + threads - 1) / threads);
    if (s.N == 3) kernel_build_qbar<3><<<blocks, threads>>>(elem_begin, elem_end, s.K_pred, stages, avg_w, s.d_Qbar);
    else if (s.N == 4) kernel_build_qbar<4><<<blocks, threads>>>(elem_begin, elem_end, s.K_pred, stages, avg_w, s.d_Qbar);
    else if (s.N == 5) kernel_build_qbar<5><<<blocks, threads>>>(elem_begin, elem_end, s.K_pred, stages, avg_w, s.d_Qbar);
}

inline double factorial_d(int n) {
    double f = 1.0;
    for (int i = 2; i <= n; ++i) f *= double(i);
    return f;
}

inline void build_gl_collocation_matrix_host(int Q_t, const std::vector<double>& tau, MatPack& A) {
    for (int j = 0; j <= MAX_K_PRED; ++j)
        for (int m = 0; m <= MAX_K_PRED; ++m)
            A.a[j][m] = 0.0;

    for (int m = 0; m < Q_t; ++m) {
        // Build Lagrange basis polynomial ell_m(s) = prod_{p != m} (s - tau[p]) / (tau[m] - tau[p])
        double poly[MAX_K_PRED + 1] = {0.0};
        poly[0] = 1.0;
        int deg = 0;
        double denom = 1.0;
        for (int p = 0; p < Q_t; ++p) {
            if (p == m) continue;
            denom *= (tau[m] - tau[p]);
            for (int d = deg; d >= 0; --d) {
                poly[d + 1] += poly[d];
                poly[d] = -tau[p] * poly[d];
            }
            ++deg;
        }
        double inv_denom = 1.0 / denom;
        for (int d = 0; d <= deg; ++d) poly[d] *= inv_denom;
        for (int j = 0; j < Q_t; ++j) {
            double s = tau[j];
            double s_pow = s;
            double val = 0.0;
            for (int d = 0; d <= deg; ++d) {
                val += poly[d] * s_pow / double(d + 1);
                s_pow *= s;
            }
            A.a[j][m] = val;
        }
    }
}

} // anonymous namespace

// ============================================================================
// WBAder3DGPU Implementation
// ============================================================================

WBAder3DGPU::WBAder3DGPU(const TetBasis3D& basis_, const TetMesh3D& mesh_, const SolverConfig& cfg_)
    : basis(basis_), mesh(mesh_), cfg(cfg_),
      N(basis_.N), Np(basis_.Np), Nfp(basis_.Nfp),
      E(mesh_.num_elems), F_fault(mesh_.num_fault_faces), F_cf(mesh_.num_cf_faces)
{
    c_pred = get_predictor_weights(N, cfg.pred_mode, cfg.unstabilized_taylor);
    K_pred = static_cast<int>(c_pred.size()) - 1;
    if (K_pred > MAX_K_PRED) {
        throw std::runtime_error("K_pred exceeds MAX_K_PRED");
    }
    Q_t = N + 1;
    gauss_legendre_01(Q_t, gl_tau, gl_w);
    build_gl_collocation_matrix_host(Q_t, gl_tau, gl_A);
    dt0 = cfg.cfl * mesh.dt_min_unit_cfl;

    // Precompute cf_level_end[lv]: since mesh elements are sorted by cluster level,
    // coarse_cf_id slots are monotonically ordered by coarse cluster level!
    cf_level_end.assign(mesh.num_clusters, 0);
    for (int e = 0; e < E; ++e) {
        int lv = mesh.elem_cluster[e];
        for (int f = 0; f < 4; ++f) {
            int slot = mesh.coarse_cf_id[e * 4 + f];
            if (slot >= 0) {
                for (int c = lv; c < mesh.num_clusters; ++c) {
                    cf_level_end[c] = std::max(cf_level_end[c], slot + 1);
                }
            }
        }
    }

    auto alloc_gpu = [&](void** ptr, std::size_t bytes) {
        if (bytes == 0) bytes = 8;
        allocated_bytes += bytes;
        // Strict VRAM safety guard (< 16.0 GB on 80 GB A100!)
        if (allocated_bytes > 16000ULL * 1024ULL * 1024ULL) {
            throw std::runtime_error("GPU VRAM safety guard triggered (> 16.0 GB)!");
        }
        CUDA_CHECK(cudaMalloc(ptr, bytes));
    };

    alloc_gpu((void**)&d_Dr, Np * Np * sizeof(double));
    alloc_gpu((void**)&d_Ds, Np * Np * sizeof(double));
    alloc_gpu((void**)&d_Dt, Np * Np * sizeof(double));
    alloc_gpu((void**)&d_LIFT, Np * 4 * Nfp * sizeof(double));
    alloc_gpu((void**)&d_Wdamp, Np * Np * sizeof(double));
    alloc_gpu((void**)&d_Mass, Np * Np * sizeof(double));
    alloc_gpu((void**)&d_Fmask, 4 * Nfp * sizeof(int));

    CUDA_CHECK(cudaMemcpy(d_Dr, basis.Dr.data(), Np * Np * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Ds, basis.Ds.data(), Np * Np * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Dt, basis.Dt.data(), Np * Np * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_LIFT, basis.LIFT.data(), Np * 4 * Nfp * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Wdamp, basis.Wdamp.data(), Np * Np * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Mass, basis.Mass.data(), Np * Np * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Fmask, basis.Fmask.data(), 4 * Nfp * sizeof(int), cudaMemcpyHostToDevice));

    alloc_gpu((void**)&d_elem_metric, static_cast<std::size_t>(E) * 10 * sizeof(double));
    alloc_gpu((void**)&d_elem_rin, static_cast<std::size_t>(E) * sizeof(double));
    alloc_gpu((void**)&d_elem_moduli, static_cast<std::size_t>(E) * 3 * sizeof(double));
    alloc_gpu((void**)&d_face_bc, static_cast<std::size_t>(E) * 4 * sizeof(int));
    alloc_gpu((void**)&d_neigh_elem, static_cast<std::size_t>(E) * 4 * sizeof(int));
    alloc_gpu((void**)&d_face_geom, static_cast<std::size_t>(E) * 16 * sizeof(double));
    alloc_gpu((void**)&d_face_mapP, static_cast<std::size_t>(E) * 4 * Nfp * sizeof(int));
    alloc_gpu((void**)&d_coarse_cf_id, static_cast<std::size_t>(E) * 4 * sizeof(int));
    alloc_gpu((void**)&d_fine_push_cf_id, static_cast<std::size_t>(E) * 4 * sizeof(int));
    alloc_gpu((void**)&d_fine_push_perm, static_cast<std::size_t>(E) * 4 * Nfp * sizeof(int));
    alloc_gpu((void**)&d_elem_face_to_fault, static_cast<std::size_t>(E) * 4 * sizeof(int));

    {
        std::vector<double> h_moduli(static_cast<std::size_t>(E) * 3);
        const bool has_elem_mat =
            (static_cast<int>(mesh.elem_rho.size()) == E) &&
            (static_cast<int>(mesh.elem_lam.size()) == E) &&
            (static_cast<int>(mesh.elem_mu.size()) == E);
        for (int e = 0; e < E; ++e) {
            h_moduli[static_cast<std::size_t>(e) * 3 + 0] = has_elem_mat ? mesh.elem_rho[e] : mesh.rho0;
            h_moduli[static_cast<std::size_t>(e) * 3 + 1] = has_elem_mat ? mesh.elem_lam[e] : mesh.lam0;
            h_moduli[static_cast<std::size_t>(e) * 3 + 2] = has_elem_mat ? mesh.elem_mu[e]  : mesh.mu0;
        }
        CUDA_CHECK(cudaMemcpy(d_elem_moduli, h_moduli.data(),
                              static_cast<std::size_t>(E) * 3 * sizeof(double), cudaMemcpyHostToDevice));
    }

    CUDA_CHECK(cudaMemcpy(d_elem_metric, mesh.elem_metric.data(), static_cast<std::size_t>(E) * 10 * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_elem_rin, mesh.elem_rin.data(), static_cast<std::size_t>(E) * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_face_bc, mesh.face_bc.data(), static_cast<std::size_t>(E) * 4 * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_neigh_elem, mesh.neigh_elem.data(), static_cast<std::size_t>(E) * 4 * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_face_geom, mesh.face_geom.data(), static_cast<std::size_t>(E) * 16 * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_face_mapP, mesh.face_mapP.data(), static_cast<std::size_t>(E) * 4 * Nfp * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_coarse_cf_id, mesh.coarse_cf_id.data(), static_cast<std::size_t>(E) * 4 * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_fine_push_cf_id, mesh.fine_push_cf_id.data(), static_cast<std::size_t>(E) * 4 * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_fine_push_perm, mesh.fine_push_perm.data(), static_cast<std::size_t>(E) * 4 * Nfp * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_elem_face_to_fault, mesh.elem_face_to_fault_idx.data(), static_cast<std::size_t>(E) * 4 * sizeof(int), cudaMemcpyHostToDevice));

    std::size_t q_bytes = static_cast<std::size_t>(E) * 9 * Np * sizeof(double);
    alloc_gpu((void**)&d_Q, q_bytes);
    alloc_gpu((void**)&d_Qbar, q_bytes);
    CUDA_CHECK(cudaMemset(d_Q, 0, q_bytes));
    CUDA_CHECK(cudaMemset(d_Qbar, 0, q_bytes));

    for (int k = 0; k <= K_pred; ++k) {
        alloc_gpu((void**)&d_Dstage[k], q_bytes);
        CUDA_CHECK(cudaMemset(d_Dstage[k], 0, q_bytes));
    }

    std::size_t cf_bytes = static_cast<std::size_t>(std::max(1, F_cf)) * Nfp * 9 * sizeof(double);
    alloc_gpu((void**)&d_cf_buf, cf_bytes);
    CUDA_CHECK(cudaMemset(d_cf_buf, 0, cf_bytes));

    if (F_fault > 0) {
        std::vector<int> h_em(F_fault), h_fm(F_fault), h_ep(F_fault), h_fp(F_fault);
        std::vector<double> h_fnorm(F_fault * 5);
        for (int i = 0; i < F_fault; ++i) {
            const auto& p = mesh.fault_pairs[i];
            h_em[i] = p.e_minus; h_fm[i] = p.f_minus;
            h_ep[i] = p.e_plus;  h_fp[i] = p.f_plus;
            h_fnorm[i * 5 + 0] = p.nx;
            h_fnorm[i * 5 + 1] = p.ny;
            h_fnorm[i * 5 + 2] = p.nz;
            h_fnorm[i * 5 + 3] = p.fscale_minus;
            h_fnorm[i * 5 + 4] = p.fscale_plus;
        }
        std::size_t fpts = static_cast<std::size_t>(F_fault) * Nfp;
        alloc_gpu((void**)&d_fault_e_minus, F_fault * sizeof(int));
        alloc_gpu((void**)&d_fault_f_minus, F_fault * sizeof(int));
        alloc_gpu((void**)&d_fault_e_plus, F_fault * sizeof(int));
        alloc_gpu((void**)&d_fault_f_plus, F_fault * sizeof(int));
        alloc_gpu((void**)&d_fault_norm, F_fault * 5 * sizeof(double));
        alloc_gpu((void**)&d_fault_m_node, fpts * sizeof(int));
        alloc_gpu((void**)&d_fault_p_node, fpts * sizeof(int));
        alloc_gpu((void**)&d_fault_p_fnode, fpts * sizeof(int));

        CUDA_CHECK(cudaMemcpy(d_fault_e_minus, h_em.data(), F_fault * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_fault_f_minus, h_fm.data(), F_fault * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_fault_e_plus, h_ep.data(), F_fault * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_fault_f_plus, h_fp.data(), F_fault * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_fault_norm, h_fnorm.data(), F_fault * 5 * sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_fault_m_node, mesh.fault_minus_node.data(), fpts * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_fault_p_node, mesh.fault_plus_node.data(), fpts * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_fault_p_fnode, mesh.fault_plus_fnode.data(), fpts * sizeof(int), cudaMemcpyHostToDevice));

        alloc_gpu((void**)&d_fault_tau0, fpts * 3 * sizeof(double));
        alloc_gpu((void**)&d_fault_mus, fpts * sizeof(double));
        alloc_gpu((void**)&d_fault_mud, fpts * sizeof(double));
        alloc_gpu((void**)&d_fault_Dc, fpts * sizeof(double));
        alloc_gpu((void**)&d_fault_C0, fpts * sizeof(double));

        alloc_gpu((void**)&d_fault_D, fpts * sizeof(double));
        alloc_gpu((void**)&d_fault_Svec, fpts * 3 * sizeof(double));
        alloc_gpu((void**)&d_fault_V, fpts * sizeof(double));
        alloc_gpu((void**)&d_fault_Vvec, fpts * 3 * sizeof(double));
        alloc_gpu((void**)&d_fault_Ttot, fpts * 3 * sizeof(double));
        alloc_gpu((void**)&d_fault_ruptime, fpts * sizeof(double));
        alloc_gpu((void**)&d_fault_peakV, fpts * sizeof(double));

        alloc_gpu((void**)&d_fault_flux_m, fpts * 9 * sizeof(double));
        alloc_gpu((void**)&d_fault_flux_p, fpts * 9 * sizeof(double));
        alloc_gpu((void**)&d_fault_psi, fpts * sizeof(double));
        alloc_gpu((void**)&d_fault_Gpsi, fpts * sizeof(double));
        CUDA_CHECK(cudaMemset(d_fault_psi, 0, fpts * sizeof(double)));
        CUDA_CHECK(cudaMemset(d_fault_Gpsi, 0, fpts * sizeof(double)));
        for (int k = 0; k <= K_pred; ++k) {
            alloc_gpu((void**)&d_fault_Dstage[k], fpts * sizeof(double));
            CUDA_CHECK(cudaMemset(d_fault_Dstage[k], 0, fpts * sizeof(double)));
            alloc_gpu((void**)&d_fault_psistage[k], fpts * sizeof(double));
            CUDA_CHECK(cudaMemset(d_fault_psistage[k], 0, fpts * sizeof(double)));
        }

        CUDA_CHECK(cudaMemset(d_fault_D, 0, fpts * sizeof(double)));
        CUDA_CHECK(cudaMemset(d_fault_Svec, 0, fpts * 3 * sizeof(double)));
        CUDA_CHECK(cudaMemset(d_fault_V, 0, fpts * sizeof(double)));
        CUDA_CHECK(cudaMemset(d_fault_Vvec, 0, fpts * 3 * sizeof(double)));
        CUDA_CHECK(cudaMemset(d_fault_Ttot, 0, fpts * 3 * sizeof(double)));
        CUDA_CHECK(cudaMemset(d_fault_peakV, 0, fpts * sizeof(double)));
        std::vector<double> init_rt(fpts, -1.0);
        CUDA_CHECK(cudaMemcpy(d_fault_ruptime, init_rt.data(), fpts * sizeof(double), cudaMemcpyHostToDevice));
    }

    int stats_blocks = (E + 255) / 256;
    alloc_gpu((void**)&d_reduce_buf, static_cast<std::size_t>(std::max(1, stats_blocks)) * 3 * sizeof(double));
}

WBAder3DGPU::~WBAder3DGPU() {
    auto f = [](void* p) { if (p) cudaFree(p); };
    f(d_Dr); f(d_Ds); f(d_Dt); f(d_LIFT); f(d_Wdamp); f(d_Mass); f(d_Fmask);
    f(d_elem_metric); f(d_elem_rin); f(d_elem_moduli); f(d_face_bc); f(d_neigh_elem);
    f(d_face_geom); f(d_face_mapP); f(d_coarse_cf_id); f(d_fine_push_cf_id);
    f(d_fine_push_perm); f(d_elem_face_to_fault);
    f(d_Q); f(d_Qbar); f(d_cf_buf);
    for (int k = 0; k <= MAX_K_PRED; ++k) f(d_Dstage[k]);
    f(d_Q_rk0); f(d_Q_rk1); f(d_R_rk); f(d_D_rk0); f(d_D_rk1); f(d_psi_rk0); f(d_psi_rk1);
    f(d_fault_e_minus); f(d_fault_f_minus); f(d_fault_e_plus); f(d_fault_f_plus);
    f(d_fault_norm); f(d_fault_m_node); f(d_fault_p_node); f(d_fault_p_fnode);
    f(d_fault_tau0); f(d_fault_mus); f(d_fault_mud); f(d_fault_Dc); f(d_fault_C0);
    f(d_fault_D); f(d_fault_Svec); f(d_fault_V); f(d_fault_Vvec); f(d_fault_Ttot);
    f(d_fault_ruptime); f(d_fault_peakV); f(d_fault_flux_m); f(d_fault_flux_p);
    f(d_fault_psi); f(d_fault_Gpsi);
    for (int k = 0; k <= MAX_K_PRED; ++k) { f(d_fault_Dstage[k]); f(d_fault_psistage[k]); }
    f(d_reduce_buf);
}

void WBAder3DGPU::upload_state(const std::vector<double>& h_Q) {
    std::size_t bytes = static_cast<std::size_t>(E) * 9 * Np * sizeof(double);
    if (h_Q.size() * sizeof(double) != bytes) {
        throw std::runtime_error("upload_state size mismatch");
    }
    CUDA_CHECK(cudaMemcpy(d_Q, h_Q.data(), bytes, cudaMemcpyHostToDevice));
}

void WBAder3DGPU::download_state(std::vector<double>& h_Q) const {
    std::size_t n = static_cast<std::size_t>(E) * 9 * Np;
    h_Q.resize(n);
    CUDA_CHECK(cudaMemcpy(h_Q.data(), d_Q, n * sizeof(double), cudaMemcpyDeviceToHost));
}

void WBAder3DGPU::init_fault_parameters(const std::vector<double>& h_tau0,
                                        const std::vector<double>& h_mus,
                                        const std::vector<double>& h_mud,
                                        const std::vector<double>& h_Dc,
                                        const std::vector<double>& h_C0,
                                        const std::vector<double>& h_D_init)
{
    if (F_fault <= 0) return;
    std::size_t fpts = static_cast<std::size_t>(F_fault) * Nfp;
    CUDA_CHECK(cudaMemcpy(d_fault_tau0, h_tau0.data(), fpts * 3 * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_fault_mus, h_mus.data(), fpts * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_fault_mud, h_mud.data(), fpts * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_fault_Dc, h_Dc.data(), fpts * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_fault_C0, h_C0.data(), fpts * sizeof(double), cudaMemcpyHostToDevice));
    if (!h_D_init.empty()) {
        CUDA_CHECK(cudaMemcpy(d_fault_D, h_D_init.data(), fpts * sizeof(double), cudaMemcpyHostToDevice));
    } else {
        CUDA_CHECK(cudaMemset(d_fault_D, 0, fpts * sizeof(double)));
    }
}

void WBAder3DGPU::init_rsf_state(const std::vector<double>& h_psi_init) {
    if (F_fault <= 0) return;
    std::size_t fpts = static_cast<std::size_t>(F_fault) * Nfp;
    if (h_psi_init.size() != fpts) {
        throw std::runtime_error("init_rsf_state size mismatch");
    }
    CUDA_CHECK(cudaMemcpy(d_fault_psi, h_psi_init.data(), fpts * sizeof(double), cudaMemcpyHostToDevice));
}

void WBAder3DGPU::download_rsf_state(std::vector<double>& h_psi) const {
    std::size_t fpts = static_cast<std::size_t>(F_fault) * Nfp;
    h_psi.resize(fpts);
    if (F_fault <= 0) return;
    CUDA_CHECK(cudaMemcpy(h_psi.data(), d_fault_psi, fpts * sizeof(double), cudaMemcpyDeviceToHost));
}

void WBAder3DGPU::download_fault_state(std::vector<double>& h_D,
                                       std::vector<double>& h_V,
                                       std::vector<double>& h_ruptime,
                                       std::vector<double>& h_peakV,
                                       std::vector<double>* h_Svec,
                                       std::vector<double>* h_Ttot) const
{
    std::size_t fpts = static_cast<std::size_t>(F_fault) * Nfp;
    h_D.resize(fpts); h_V.resize(fpts); h_ruptime.resize(fpts); h_peakV.resize(fpts);
    if (F_fault <= 0) return;
    CUDA_CHECK(cudaMemcpy(h_D.data(), d_fault_D, fpts * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_V.data(), d_fault_V, fpts * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_ruptime.data(), d_fault_ruptime, fpts * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_peakV.data(), d_fault_peakV, fpts * sizeof(double), cudaMemcpyDeviceToHost));
    if (h_Svec) {
        h_Svec->resize(fpts * 3);
        CUDA_CHECK(cudaMemcpy(h_Svec->data(), d_fault_Svec, fpts * 3 * sizeof(double), cudaMemcpyDeviceToHost));
    }
    if (h_Ttot) {
        h_Ttot->resize(fpts * 3);
        CUDA_CHECK(cudaMemcpy(h_Ttot->data(), d_fault_Ttot, fpts * 3 * sizeof(double), cudaMemcpyDeviceToHost));
    }
}

void WBAder3DGPU::compute_full_residual(std::vector<double>& h_R, bool force_local_only) {
    StagePtrs stages{};
    for (int k = 0; k <= K_pred; ++k) stages.p[k] = d_Dstage[k];
    CoeffPack zero_w{};
    if (!force_local_only && F_fault > 0) {
        if (cfg.use_rsf) {
            dispatch_fault_instantaneous_rsf(*this, d_Q, d_fault_psi, d_fault_V, d_fault_Gpsi);
        } else {
            dispatch_fault_instantaneous(*this, d_Q, d_fault_D, d_fault_V, d_fault_Ttot);
        }
    }
    dispatch_volume_and_lift(*this, 0, E, force_local_only, false, !force_local_only,
                             false, 0, 0.0, d_Q, stages, zero_w, d_Dstage[1]);
    std::size_t n = static_cast<std::size_t>(E) * 9 * Np;
    h_R.resize(n);
    CUDA_CHECK(cudaMemcpy(h_R.data(), d_Dstage[1], n * sizeof(double), cudaMemcpyDeviceToHost));
}

// ============================================================================
// Multi-Rate LTS / GTS Full Macro-Step Orchestration
// ============================================================================
void WBAder3DGPU::step_macro(double t_macro_start, double dt_0_override) {
    const double dt_base = (dt_0_override > 0.0) ? dt_0_override : dt0;
    const int num_c = mesh.num_clusters;
    const int n_sub = 1 << (num_c - 1); // 1 for GTS, 2 for 2:1 LTS, 4 for 4:1 LTS, etc.

    std::vector<double> t_cluster_start(num_c, t_macro_start);
    StagePtrs stages{};
    StagePtrs d_stages{};
    StagePtrs psi_stages{};
    for (int k = 0; k <= K_pred; ++k) {
        stages.p[k] = d_Dstage[k];
        d_stages.p[k] = d_fault_Dstage[k];
        psi_stages.p[k] = d_fault_psistage[k];
    }

    for (int s = 0; s < n_sub; ++s) {
        double t_cur = t_macro_start + double(s) * dt_base;

        // 1. Identify highest cluster level L_start starting a new step at substep s
        int L_start = 0;
        for (int c = 1; c < num_c; ++c) {
            if ((s & ((1 << c) - 1)) == 0) L_start = c;
        }
        int E_active = mesh.cluster_offsets[L_start + 1];
        for (int c = 0; c <= L_start; ++c) t_cluster_start[c] = t_cur;

        // Copy d_Q -> d_Dstage[0] for all active clusters [0, E_active)
        CUDA_CHECK(cudaMemcpyAsync(
            d_Dstage[0], d_Q,
            static_cast<std::size_t>(E_active) * 9 * Np * sizeof(double),
            cudaMemcpyDeviceToDevice));
        if (F_fault > 0 && cfg.fault_mode == "coupled_gl") {
            CUDA_CHECK(cudaMemcpyAsync(
                d_fault_Dstage[0], d_fault_D,
                static_cast<std::size_t>(F_fault) * Nfp * sizeof(double),
                cudaMemcpyDeviceToDevice));
            if (cfg.use_rsf) {
                CUDA_CHECK(cudaMemcpyAsync(
                    d_fault_psistage[0], d_fault_psi,
                    static_cast<std::size_t>(F_fault) * Nfp * sizeof(double),
                    cudaMemcpyDeviceToDevice));
            }
        }

        // Reset coarse-fine flux buffers owned by coarse clusters <= L_start
        int cf_reset_count = cf_level_end[L_start];
        if (cf_reset_count > 0) {
            CUDA_CHECK(cudaMemsetAsync(
                d_cf_buf, 0,
                static_cast<std::size_t>(cf_reset_count) * Nfp * 9 * sizeof(double)));
        }

        // 2. Compute Predictor Stages d^(1) .. d^(K_pred) on [0, E_active)
        bool has_coarser_midstep = (L_start + 1 < num_c);
        double tau_sub = has_coarser_midstep ? (t_cur - t_cluster_start[L_start + 1]) : 0.0;
        bool use_coupled_jet = (cfg.pred_mode == "fc_ader" && cfg.fault_mode == "coupled_gl" && F_fault > 0);

        for (int k = 1; k <= K_pred; ++k) {
            bool is_local_stage = (cfg.pred_mode == "local_ck") ||
                                  (cfg.pred_mode == "lagged" && k >= 2);
            bool use_fault_precomp = (!is_local_stage) && (k == 1 || use_coupled_jet);

            if (!is_local_stage && F_fault > 0) {
                if (k == 1) {
                    if (cfg.use_rsf) {
                        dispatch_fault_instantaneous_rsf(
                            *this, d_Dstage[0], d_fault_psi,
                            use_coupled_jet ? d_fault_Dstage[1] : nullptr,
                            use_coupled_jet ? d_fault_psistage[1] : nullptr);
                    } else {
                        dispatch_fault_instantaneous(
                            *this, d_Dstage[0], d_fault_D,
                            use_coupled_jet ? d_fault_Dstage[1] : nullptr, nullptr);
                    }
                } else if (use_coupled_jet) {
                    if (cfg.use_rsf) {
                        dispatch_fault_coupled_jet_rsf(*this, k, stages, d_stages, psi_stages);
                    } else {
                        dispatch_fault_coupled_jet(*this, k, stages, d_stages);
                    }
                }
            }

            CoeffPack cw{};
            bool use_ct = (!is_local_stage) && has_coarser_midstep;
            int r = k - 1;
            if (use_ct) {
                for (int m = r; m <= K_pred; ++m) {
                    double p_tau = (m == r) ? 1.0 : std::pow(tau_sub, m - r);
                    cw.w[m] = c_pred[m] * (factorial_d(m) / factorial_d(m - r)) * p_tau;
                }
            }

            dispatch_volume_and_lift(
                *this, 0, E_active,
                is_local_stage, /*is_corrector=*/false, use_fault_precomp,
                use_ct, r, 0.0, d_Dstage[k - 1], stages, cw, d_Dstage[k]);
        }

        // 3. Complete Corrector for all clusters finishing at (s + 1), from finest to coarsest
        int L_end = 0;
        for (int c = 1; c < num_c; ++c) {
            if (((s + 1) & ((1 << c) - 1)) == 0) L_end = c;
        }

        for (int c = 0; c <= L_end; ++c) {
            int c_beg = mesh.cluster_offsets[c];
            int c_end = mesh.cluster_offsets[c + 1];
            if (c_beg >= c_end) continue;

            double dt_c = dt_base * double(1 << c);

            // Time-averaged state q_bar over [0, dt_c]
            CoeffPack avg_w{};
            avg_w.w[0] = 1.0;
            double dt_pow = dt_c;
            for (int m = 1; m <= K_pred; ++m) {
                avg_w.w[m] = (c_pred[m] / double(m + 1)) * dt_pow;
                dt_pow *= dt_c;
            }
            dispatch_build_qbar(*this, c_beg, c_end, stages, avg_w);

            // Fault Gauss-Legendre space-time integration (all fault faces reside in cluster 0)
            if (c == 0 && F_fault > 0) {
                if (cfg.use_rsf) {
                    dispatch_fault_corrector_gauss_rsf(*this, dt_c, stages, d_stages, psi_stages);
                } else {
                    dispatch_fault_corrector_gauss(*this, t_cluster_start[0], dt_c, stages, d_stages);
                }
            }

            // If cluster c + 1 exists, prepare exact polynomial time-average weights over [tau_a, tau_b]
            bool has_coarser = (c + 1 < num_c);
            CoeffPack cw_corr{};
            if (has_coarser) {
                double tau_a = t_cluster_start[c] - t_cluster_start[c + 1];
                double tau_b = tau_a + dt_c;
                cw_corr.w[0] = 1.0;
                for (int m = 1; m <= K_pred; ++m) {
                    double int_tau = (std::pow(tau_b, m + 1) - std::pow(tau_a, m + 1)) / dt_c;
                    cw_corr.w[m] = (c_pred[m] / double(m + 1)) * int_tau;
                }
            }

            dispatch_volume_and_lift(
                *this, c_beg, c_end,
                /*local_only=*/false, /*is_corrector=*/true, /*use_precomp_fault=*/true,
                has_coarser, 0, dt_c, d_Qbar, stages, cw_corr, d_Q);
        }
    }
}

// ============================================================================
// Optional SSP-RK3 Stepper (for generating exact settled 3D arrested-fault
// equilibria in Test 2 without predictor bias, or reference comparisons)
// ============================================================================
void WBAder3DGPU::step_ssp_rk3(double /*t_cur*/, double dt) {
    std::size_t n = static_cast<std::size_t>(E) * 9 * Np;
    std::size_t q_bytes = n * sizeof(double);
    if (!d_Q_rk0) {
        CUDA_CHECK(cudaMalloc((void**)&d_Q_rk0, q_bytes));
        CUDA_CHECK(cudaMalloc((void**)&d_Q_rk1, q_bytes));
        CUDA_CHECK(cudaMalloc((void**)&d_R_rk,  q_bytes));
        allocated_bytes += 3 * q_bytes;
        if (F_fault > 0) {
            std::size_t f_bytes = static_cast<std::size_t>(F_fault) * Nfp * sizeof(double);
            CUDA_CHECK(cudaMalloc((void**)&d_D_rk0, f_bytes));
            CUDA_CHECK(cudaMalloc((void**)&d_D_rk1, f_bytes));
            CUDA_CHECK(cudaMalloc((void**)&d_psi_rk0, f_bytes));
            CUDA_CHECK(cudaMalloc((void**)&d_psi_rk1, f_bytes));
            allocated_bytes += 4 * f_bytes;
        }
    }

    StagePtrs dummy_stages{};
    CoeffPack zero_w{};
    int threads = 256;
    int blocks_q = static_cast<int>((n + threads - 1) / threads);
    std::size_t fpts = static_cast<std::size_t>(F_fault) * Nfp;
    int blocks_f = static_cast<int>((fpts + threads - 1) / threads);

    CUDA_CHECK(cudaMemcpyAsync(d_Q_rk0, d_Q, q_bytes, cudaMemcpyDeviceToDevice));
    if (F_fault > 0) {
        CUDA_CHECK(cudaMemcpyAsync(d_D_rk0, d_fault_D, fpts * sizeof(double), cudaMemcpyDeviceToDevice));
        if (cfg.use_rsf) {
            CUDA_CHECK(cudaMemcpyAsync(d_psi_rk0, d_fault_psi, fpts * sizeof(double), cudaMemcpyDeviceToDevice));
        }
    }

    // Stage 1
    if (F_fault > 0) {
        if (cfg.use_rsf) dispatch_fault_instantaneous_rsf(*this, d_Q_rk0, d_psi_rk0, d_fault_V, d_fault_Gpsi);
        else dispatch_fault_instantaneous(*this, d_Q_rk0, d_D_rk0, d_fault_V, d_fault_Ttot);
    }
    dispatch_volume_and_lift(*this, 0, E, false, false, true, false, 0, 0.0, d_Q_rk0, dummy_stages, zero_w, d_R_rk);
    kernel_rk3_stage1<<<blocks_q, threads>>>(n, dt, d_Q_rk0, d_R_rk, d_Q_rk1);
    if (F_fault > 0) {
        kernel_rk3_stage1<<<blocks_f, threads>>>(fpts, dt, d_D_rk0, d_fault_V, d_D_rk1);
        if (cfg.use_rsf) kernel_rk3_stage1<<<blocks_f, threads>>>(fpts, dt, d_psi_rk0, d_fault_Gpsi, d_psi_rk1);
    }

    // Stage 2
    if (F_fault > 0) {
        if (cfg.use_rsf) dispatch_fault_instantaneous_rsf(*this, d_Q_rk1, d_psi_rk1, d_fault_V, d_fault_Gpsi);
        else dispatch_fault_instantaneous(*this, d_Q_rk1, d_D_rk1, d_fault_V, d_fault_Ttot);
    }
    dispatch_volume_and_lift(*this, 0, E, false, false, true, false, 0, 0.0, d_Q_rk1, dummy_stages, zero_w, d_R_rk);
    kernel_rk3_stage2<<<blocks_q, threads>>>(n, dt, d_Q_rk0, d_R_rk, d_Q_rk1);
    if (F_fault > 0) {
        kernel_rk3_stage2<<<blocks_f, threads>>>(fpts, dt, d_D_rk0, d_fault_V, d_D_rk1);
        if (cfg.use_rsf) kernel_rk3_stage2<<<blocks_f, threads>>>(fpts, dt, d_psi_rk0, d_fault_Gpsi, d_psi_rk1);
    }

    // Stage 3
    if (F_fault > 0) {
        if (cfg.use_rsf) dispatch_fault_instantaneous_rsf(*this, d_Q_rk1, d_psi_rk1, d_fault_V, d_fault_Gpsi);
        else dispatch_fault_instantaneous(*this, d_Q_rk1, d_D_rk1, d_fault_V, d_fault_Ttot);
    }
    dispatch_volume_and_lift(*this, 0, E, false, false, true, false, 0, 0.0, d_Q_rk1, dummy_stages, zero_w, d_R_rk);
    kernel_rk3_stage3<<<blocks_q, threads>>>(n, dt, d_Q_rk0, d_Q_rk1, d_R_rk, d_Q);
    if (F_fault > 0) {
        kernel_rk3_stage3<<<blocks_f, threads>>>(fpts, dt, d_D_rk0, d_D_rk1, d_fault_V, d_fault_D);
        if (cfg.use_rsf) kernel_rk3_stage3<<<blocks_f, threads>>>(fpts, dt, d_psi_rk0, d_psi_rk1, d_fault_Gpsi, d_fault_psi);
    }
}

StepStats WBAder3DGPU::compute_stats() const {
    int threads = 256;
    int blocks = (E + threads - 1) / threads;
    if (N == 3) {
        kernel_element_stats<3><<<blocks, threads>>>(
            E, d_elem_moduli, d_Q, d_Mass, d_elem_metric, d_reduce_buf);
    } else if (N == 4) {
        kernel_element_stats<4><<<blocks, threads>>>(
            E, d_elem_moduli, d_Q, d_Mass, d_elem_metric, d_reduce_buf);
    } else if (N == 5) {
        kernel_element_stats<5><<<blocks, threads>>>(
            E, d_elem_moduli, d_Q, d_Mass, d_elem_metric, d_reduce_buf);
    }
    std::vector<double> h_red(blocks * 3);
    CUDA_CHECK(cudaMemcpy(h_red.data(), d_reduce_buf, blocks * 3 * sizeof(double), cudaMemcpyDeviceToHost));

    StepStats st;
    for (int b = 0; b < blocks; ++b) {
        st.max_abs_v = std::max(st.max_abs_v, h_red[b * 3 + 0]);
        st.max_abs_sigma = std::max(st.max_abs_sigma, h_red[b * 3 + 1]);
        st.elastic_energy += h_red[b * 3 + 2];
    }
    if (F_fault > 0) {
        std::size_t fpts = static_cast<std::size_t>(F_fault) * Nfp;
        std::vector<double> hD(fpts), hV(fpts);
        CUDA_CHECK(cudaMemcpy(hD.data(), d_fault_D, fpts * sizeof(double), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hV.data(), d_fault_V, fpts * sizeof(double), cudaMemcpyDeviceToHost));
        for (std::size_t i = 0; i < fpts; ++i) {
            st.max_slip = std::max(st.max_slip, hD[i]);
            st.max_slip_rate = std::max(st.max_slip_rate, hV[i]);
        }
    }
    return st;
}

} // namespace wb_ader3d
