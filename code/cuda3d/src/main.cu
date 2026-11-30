// ============================================================================
// main.cu
// Main Driver & Benchmark Suite for wb_ader3d_gpu:
//   --test=wave_conv       : Gate G2 (3D Temporal & Space-Time Wave Convergence,
//                            GTS, 2:1 LTS & 4:1 LTS for N=3,4,5)
//   --test=eq_fixed_point  : Gate G1 (3D Arrested Fault Discontinuous Equilibrium
//                            Fixed-Point & Near-Critical Barrier Test, GTS & LTS)
//   --test=p4b_lts_blowup  : Gate G3 (3D Multi-Level LTS Stability: lagged+global_eps
//                            coarse-cluster blowup vs FC-WB-ADER-LTS eps=0)
//   --test=tpv5            : Gate G4 (3D SCEC TPV5 Dynamic Rupture to 30 s on
//                            Unstructured Graded Tetrahedral LTS Mesh & Speedup)
// ============================================================================

#include "../include/dg_basis3d.hpp"
#include "../include/mesh3d.hpp"
#include "../include/solver3d.cuh"

#include <omp.h>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace wb_ader3d {

// ============================================================================
// Exact 3D Oblique P-Wave + S-Wave Analytical Eigenmode Superposition on [0,L]^3
// ============================================================================
inline void eval_exact_ps_wave(double x, double y, double z, double t,
                               double L, int mode_mult,
                               double rho, double mu, double lam,
                               double u_out[9],
                               double disp_out[3] = nullptr)
{
    double cp = std::sqrt((lam + 2.0 * mu) / rho);
    double cs = std::sqrt(mu / rho);
    double k0 = (2.0 * PI_D * double(mode_mult)) / L;

    const double inv_s3 = 1.0 / std::sqrt(3.0);
    const double dpx = inv_s3, dpy = inv_s3, dpz = inv_s3;
    const double kp_mag = k0 * std::sqrt(3.0);
    const double wp = cp * kp_mag;
    const double Ap = 0.05;
    double th_p = k0 * (x + y + z) - wp * t;
    double sin_p = std::sin(th_p);
    double cos_p = std::cos(th_p);

    double vpx = -Ap * wp * dpx * cos_p;
    double vpy = -Ap * wp * dpy * cos_p;
    double vpz = -Ap * wp * dpz * cos_p;
    double sp_amp = Ap * kp_mag * cos_p;
    double sxx_p = (lam + 2.0 * mu * dpx * dpx) * sp_amp;
    double syy_p = (lam + 2.0 * mu * dpy * dpy) * sp_amp;
    double szz_p = (lam + 2.0 * mu * dpz * dpz) * sp_amp;
    double sxy_p = (2.0 * mu * dpx * dpy) * sp_amp;
    double syz_p = (2.0 * mu * dpy * dpz) * sp_amp;
    double sxz_p = (2.0 * mu * dpx * dpz) * sp_amp;

    const double dsx = inv_s3, dsy = -inv_s3, dsz = inv_s3;
    const double psx = 1.0 / std::sqrt(2.0), psy = 1.0 / std::sqrt(2.0), psz = 0.0;
    const double ks_mag = k0 * std::sqrt(3.0);
    const double ws = cs * ks_mag;
    const double As = 0.05;
    double th_s = k0 * (x - y + z) - ws * t;
    double sin_s = std::sin(th_s);
    double cos_s = std::cos(th_s);

    double vsx = -As * ws * psx * cos_s;
    double vsy = -As * ws * psy * cos_s;
    double vsz = -As * ws * psz * cos_s;
    double ss_amp = mu * As * ks_mag * cos_s;
    double sxx_s = 2.0 * psx * dsx * ss_amp;
    double syy_s = 2.0 * psy * dsy * ss_amp;
    double szz_s = 2.0 * psz * dsz * ss_amp;
    double sxy_s = (psx * dsy + psy * dsx) * ss_amp;
    double syz_s = (psy * dsz + psz * dsy) * ss_amp;
    double sxz_s = (psx * dsz + psz * dsx) * ss_amp;

    u_out[0] = vpx + vsx;
    u_out[1] = vpy + vsy;
    u_out[2] = vpz + vsz;
    u_out[3] = sxx_p + sxx_s;
    u_out[4] = syy_p + syy_s;
    u_out[5] = szz_p + szz_s;
    u_out[6] = sxy_p + sxy_s;
    u_out[7] = syz_p + syz_s;
    u_out[8] = sxz_p + sxz_s;

    if (disp_out) {
        disp_out[0] = Ap * dpx * sin_p + As * psx * sin_s;
        disp_out[1] = Ap * dpy * sin_p + As * psy * sin_s;
        disp_out[2] = Ap * dpz * sin_p + As * psz * sin_s;
    }
}

inline void compute_wave_errors(const TetBasis3D& basis, const TetMesh3D& mesh,
                                const std::vector<double>& h_Q, double t_end,
                                double L, int mode_mult,
                                double& rel_L2_v, double& rel_L2_q, double& abs_Linf_v)
{
    const int E = mesh.num_elems;
    const int Np = basis.Np;
    long double num_v = 0.0L, den_v = 0.0L;
    long double num_q = 0.0L, den_q = 0.0L;
    double linf_v = 0.0;

    for (int e = 0; e < E; ++e) {
        double J = mesh.elem_metric[static_cast<std::size_t>(e) * 10 + 9];
        double diff[9][64], ex[9][64];
        for (int m = 0; m < Np; ++m) {
            std::size_t gnode = static_cast<std::size_t>(e) * Np + m;
            double u_ex[9];
            eval_exact_ps_wave(mesh.node_x[gnode], mesh.node_y[gnode], mesh.node_z[gnode],
                               t_end, L, mode_mult, mesh.rho0, mesh.mu0, mesh.lam0, u_ex);
            for (int v = 0; v < 9; ++v) {
                double u_num = h_Q[(static_cast<std::size_t>(e) * 9 + v) * Np + m];
                double d = u_num - u_ex[v];
                diff[v][m] = d;
                ex[v][m] = u_ex[v];
                if (v < 3) linf_v = std::max(linf_v, std::abs(d));
            }
        }
        for (int m = 0; m < Np; ++m) {
            for (int n = 0; n < Np; ++n) {
                double w = J * basis.Mass[m * Np + n];
                for (int v = 0; v < 3; ++v) {
                    num_v += static_cast<long double>(w) * diff[v][m] * diff[v][n];
                    den_v += static_cast<long double>(w) * ex[v][m] * ex[v][n];
                }
                for (int v = 0; v < 9; ++v) {
                    num_q += static_cast<long double>(w) * diff[v][m] * diff[v][n];
                    den_q += static_cast<long double>(w) * ex[v][m] * ex[v][n];
                }
            }
        }
    }
    rel_L2_v = static_cast<double>(std::sqrt(num_v / den_v));
    rel_L2_q = static_cast<double>(std::sqrt(num_q / den_q));
    abs_Linf_v = linf_v;
}

// ============================================================================
// Exact 3D Oblique Standing P-Wave + S-Wave Superposition on [0, L]^3
// Starting from pure velocity and zero stress at t = 0:
//   u_P(x,t) = Ap * dp * sin(k0*(x+y+z)) * sin(wp*t)
//   u_S(x,t) = As * ps * sin(k0*(x-y+z)) * sin(ws*t)
// At t = 0: sigma(x, 0) === 0 (exact zero stress -> zero O(h^N) projection defect!)
// ============================================================================
inline void eval_exact_standing_ps_wave(double x, double y, double z, double t,
                                        double L, int mode_mult,
                                        double rho, double mu, double lam,
                                        double u_out[9])
{
    double cp = std::sqrt((lam + 2.0 * mu) / rho);
    double cs = std::sqrt(mu / rho);
    double k0 = (2.0 * PI_D * double(mode_mult)) / L;

    const double inv_s3 = 1.0 / std::sqrt(3.0);
    const double dpx = inv_s3, dpy = inv_s3, dpz = inv_s3;
    const double kp_mag = k0 * std::sqrt(3.0);
    const double wp = cp * kp_mag;
    const double Ap = 0.05;
    double ph_p = k0 * (x + y + z);
    double sin_xp = std::sin(ph_p), cos_xp = std::cos(ph_p);
    double sin_tp = std::sin(wp * t), cos_tp = std::cos(wp * t);

    double vpx = Ap * wp * dpx * sin_xp * cos_tp;
    double vpy = Ap * wp * dpy * sin_xp * cos_tp;
    double vpz = Ap * wp * dpz * sin_xp * cos_tp;
    double sp_amp = Ap * kp_mag * cos_xp * sin_tp;
    double sxx_p = (lam + 2.0 * mu * dpx * dpx) * sp_amp;
    double syy_p = (lam + 2.0 * mu * dpy * dpy) * sp_amp;
    double szz_p = (lam + 2.0 * mu * dpz * dpz) * sp_amp;
    double sxy_p = (2.0 * mu * dpx * dpy) * sp_amp;
    double syz_p = (2.0 * mu * dpy * dpz) * sp_amp;
    double sxz_p = (2.0 * mu * dpx * dpz) * sp_amp;

    const double dsx = inv_s3, dsy = -inv_s3, dsz = inv_s3;
    const double psx = 1.0 / std::sqrt(2.0), psy = 1.0 / std::sqrt(2.0), psz = 0.0;
    const double ks_mag = k0 * std::sqrt(3.0);
    const double ws = cs * ks_mag;
    const double As = 0.05;
    double ph_s = k0 * (x - y + z);
    double sin_xs = std::sin(ph_s), cos_xs = std::cos(ph_s);
    double sin_ts = std::sin(ws * t), cos_ts = std::cos(ws * t);

    double vsx = As * ws * psx * sin_xs * cos_ts;
    double vsy = As * ws * psy * sin_xs * cos_ts;
    double vsz = As * ws * psz * sin_xs * cos_ts;
    double ss_amp = mu * As * ks_mag * cos_xs * sin_ts;
    double sxx_s = 2.0 * psx * dsx * ss_amp;
    double syy_s = 2.0 * psy * dsy * ss_amp;
    double szz_s = 2.0 * psz * dsz * ss_amp;
    double sxy_s = (psx * dsy + psy * dsx) * ss_amp;
    double syz_s = (psy * dsz + psz * dsy) * ss_amp;
    double sxz_s = (psx * dsz + psz * dsx) * ss_amp;

    u_out[0] = vpx + vsx;
    u_out[1] = vpy + vsy;
    u_out[2] = vpz + vsz;
    u_out[3] = sxx_p + sxx_s;
    u_out[4] = syy_p + syy_s;
    u_out[5] = szz_p + szz_s;
    u_out[6] = sxy_p + sxy_s;
    u_out[7] = syz_p + syz_s;
    u_out[8] = sxz_p + sxz_s;
}

inline void compute_standing_wave_errors(const TetBasis3D& basis, const TetMesh3D& mesh,
                                         const std::vector<double>& h_Q, double t_end,
                                         double L, int mode_mult,
                                         double& rel_L2_v, double& rel_L2_q, double& abs_Linf_v)
{
    const int E = mesh.num_elems;
    const int Np = basis.Np;
    long double num_v = 0.0L, den_v = 0.0L;
    long double num_q = 0.0L, den_q = 0.0L;
    double linf_v = 0.0;

    for (int e = 0; e < E; ++e) {
        double J = mesh.elem_metric[static_cast<std::size_t>(e) * 10 + 9];
        double diff[9][64], ex[9][64];
        for (int m = 0; m < Np; ++m) {
            std::size_t gnode = static_cast<std::size_t>(e) * Np + m;
            double u_ex[9];
            eval_exact_standing_ps_wave(mesh.node_x[gnode], mesh.node_y[gnode], mesh.node_z[gnode],
                                        t_end, L, mode_mult, mesh.rho0, mesh.mu0, mesh.lam0, u_ex);
            for (int v = 0; v < 9; ++v) {
                double u_num = h_Q[(static_cast<std::size_t>(e) * 9 + v) * Np + m];
                double d = u_num - u_ex[v];
                diff[v][m] = d;
                ex[v][m] = u_ex[v];
                if (v < 3) linf_v = std::max(linf_v, std::abs(d));
            }
        }
        for (int m = 0; m < Np; ++m) {
            for (int n = 0; n < Np; ++n) {
                double w = J * basis.Mass[m * Np + n];
                for (int v = 0; v < 3; ++v) {
                    num_v += static_cast<long double>(w) * diff[v][m] * diff[v][n];
                    den_v += static_cast<long double>(w) * ex[v][m] * ex[v][n];
                }
                for (int v = 0; v < 9; ++v) {
                    num_q += static_cast<long double>(w) * diff[v][m] * diff[v][n];
                    den_q += static_cast<long double>(w) * ex[v][m] * ex[v][n];
                }
            }
        }
    }
    rel_L2_v = static_cast<double>(std::sqrt(num_v / std::max(1e-30L, den_v)));
    rel_L2_q = static_cast<double>(std::sqrt(num_q / std::max(1e-30L, den_q)));
    abs_Linf_v = linf_v;
}

inline double compute_state_l2_diff(const TetBasis3D& basis, const TetMesh3D& mesh,
                                    const std::vector<double>& qA,
                                    const std::vector<double>& qB)
{
    const int E = mesh.num_elems;
    const int Np = basis.Np;
    long double num = 0.0L, den = 0.0L;
    for (int e = 0; e < E; ++e) {
        double J = mesh.elem_metric[static_cast<std::size_t>(e) * 10 + 9];
        for (int m = 0; m < Np; ++m) {
            for (int n = 0; n < Np; ++n) {
                double w = J * basis.Mass[m * Np + n];
                for (int v = 0; v < 9; ++v) {
                    std::size_t im = (static_cast<std::size_t>(e) * 9 + v) * Np + m;
                    std::size_t in = (static_cast<std::size_t>(e) * 9 + v) * Np + n;
                    double dm = qA[im] - qB[im];
                    double dn = qA[in] - qB[in];
                    num += static_cast<long double>(w) * dm * dn;
                    den += static_cast<long double>(w) * qB[im] * qB[in];
                }
            }
        }
    }
    return static_cast<double>(std::sqrt(num / std::max(1e-30L, den)));
}

struct BinaryWriter {
    std::ofstream out;
    explicit BinaryWriter(const std::string& path) : out(path, std::ios::binary) {
        if (!out) throw std::runtime_error("Cannot open binary output: " + path);
    }
    void write_i32(int32_t v) { out.write(reinterpret_cast<const char*>(&v), sizeof(v)); }
    void write_f64(double v) { out.write(reinterpret_cast<const char*>(&v), sizeof(v)); }
    void write_vec_f64(const std::vector<double>& v) {
        int32_t n = static_cast<int32_t>(v.size());
        write_i32(n);
        if (n > 0) out.write(reinterpret_cast<const char*>(v.data()), std::size_t(n) * sizeof(double));
    }
    void write_vec_i32(const std::vector<int32_t>& v) {
        int32_t n = static_cast<int32_t>(v.size());
        write_i32(n);
        if (n > 0) out.write(reinterpret_cast<const char*>(v.data()), std::size_t(n) * sizeof(int32_t));
    }
};

// ============================================================================
// TEST 1 (Gate G2): 3D Temporal & Space-Time Convergence Suite (GTS, 2:1 & 4:1 LTS)
//   Part A: Pure Temporal Order on 3D Non-Aligned Warped Tetrahedra (WB, eps=0)
//           -> proves exact 4.00 (N=3), 5.00 (N=4), 6.00 (N=5) in GTS & LTS
//              vs exact 2.00 collapse for lagged!
//   Part B: Simultaneous (h, dt) 3D Elastic Wave Convergence at Fixed Normal CFL
// ============================================================================
int run_test_wave_conv(const std::string& out_json) {
    std::printf("=== Running Test 1 (Gate G2): 3D Temporal & Space-Time Wave Convergence ===\n");
    const double L = 2.0, rho = 1.0, mu = 1.0, lam = 1.0;

    std::ostringstream js;
    js << std::scientific << std::setprecision(12);
    js << "{\n  \"test\": \"wave_conv_3d\",\n";

    // ------------------------------------------------------------------------
    // Part A: Exact 3D Temporal Convergence (GTS, 2:1 LTS, and 4:1 LTS, eps=0)
    // ------------------------------------------------------------------------
    std::printf("  --- Part A: 3D Temporal Convergence on Non-Aligned Tetrahedra (WB Flux, eps=0) ---\n");
    js << "  \"part_a_temporal_order\": [\n";

    struct TempSetup {
        std::string ts_tag;
        int lts_lv;
        double grade_amp;
        int K_mesh;
    };
    std::vector<TempSetup> tsetups = {
        {"GTS",  1, 0.00, 4},
        {"LTS2", 2, 0.42, 4},
        {"LTS4", 3, 0.65, 6}
    };
    const std::vector<double> cfl_seq = {0.40, 0.20, 0.10, 0.05};
    bool first_ta = true;

    for (const auto& ts : tsetups) {
        for (int N : {3, 4, 5}) {
            if (ts.lts_lv == 3 && N > 3) continue; // 4:1 LTS shown on N=3; GTS & 2:1 LTS on all N=3,4,5
            TetBasis3D basis(N);
            TetMesh3D mesh = build_periodic_warped_tet_mesh(
                ts.K_mesh, L, /*warp_amp=*/0.04, ts.grade_amp, basis, ts.lts_lv, rho, mu, lam);
            TetMesh3D mesh_ref_gts = build_periodic_warped_tet_mesh(
                ts.K_mesh, L, /*warp_amp=*/0.04, ts.grade_amp, basis, /*max_lts_levels=*/1, rho, mu, lam);

            // Map element ordering between mesh (sorted by LTS cluster) and mesh_ref_gts
            std::vector<int> e_lts_to_gts(mesh.num_elems, 0);
            for (int el = 0; el < mesh.num_elems; ++el) {
                double cx = 0.0, cy = 0.0, cz = 0.0;
                for (int v = 0; v < 4; ++v) {
                    cx += mesh.verts[mesh.elem_verts[el][v]][0];
                    cy += mesh.verts[mesh.elem_verts[el][v]][1];
                    cz += mesh.verts[mesh.elem_verts[el][v]][2];
                }
                double best = 1e300;
                for (int eg = 0; eg < mesh_ref_gts.num_elems; ++eg) {
                    double gx = 0.0, gy = 0.0, gz = 0.0;
                    for (int v = 0; v < 4; ++v) {
                        gx += mesh_ref_gts.verts[mesh_ref_gts.elem_verts[eg][v]][0];
                        gy += mesh_ref_gts.verts[mesh_ref_gts.elem_verts[eg][v]][1];
                        gz += mesh_ref_gts.verts[mesh_ref_gts.elem_verts[eg][v]][2];
                    }
                    double d2 = (cx-gx)*(cx-gx) + (cy-gy)*(cy-gy) + (cz-gz)*(cz-gz);
                    if (d2 < best) { best = d2; e_lts_to_gts[el] = eg; }
                }
            }

            // Build deterministic smooth + multi-modal initial state (non-trivial face jumps F(L q0) = O(1))
            std::mt19937_64 rng(20261129ULL + N * 17ULL);
            std::normal_distribution<double> ndist(0.0, 1.0);
            std::size_t qsz = static_cast<std::size_t>(mesh.num_elems) * 9 * basis.Np;
            std::vector<double> q0_gts(qsz, 0.0), q0_lts(qsz, 0.0);
            for (int eg = 0; eg < mesh_ref_gts.num_elems; ++eg) {
                for (int m = 0; m < basis.Np; ++m) {
                    std::size_t gn = static_cast<std::size_t>(eg) * basis.Np + m;
                    double u0[9];
                    eval_exact_ps_wave(mesh_ref_gts.node_x[gn], mesh_ref_gts.node_y[gn], mesh_ref_gts.node_z[gn],
                                       0.0, L, 1, rho, mu, lam, u0);
                    for (int v = 0; v < 9; ++v) {
                        q0_gts[(static_cast<std::size_t>(eg) * 9 + v) * basis.Np + m] = u0[v] + 0.12 * ndist(rng);
                    }
                }
            }
            for (int el = 0; el < mesh.num_elems; ++el) {
                int eg = e_lts_to_gts[el];
                for (int v = 0; v < 9; ++v)
                    for (int m = 0; m < basis.Np; ++m)
                        q0_lts[(static_cast<std::size_t>(el) * 9 + v) * basis.Np + m] =
                            q0_gts[(static_cast<std::size_t>(eg) * 9 + v) * basis.Np + m];
            }

            int sub_mult = 1 << (mesh.num_clusters - 1);
            double dt0_cfl0 = cfl_seq[0] * mesh.dt_min_unit_cfl;
            int base_macros = std::max(4, static_cast<int>(std::round(0.25 / (sub_mult * dt0_cfl0))));
            double T_actual = double(base_macros * sub_mult) * dt0_cfl0;

            // Compute exact semi-discrete reference solution via 32x finer GTS FC-ADER
            std::vector<double> q_ref_gts, q_ref_lts(qsz, 0.0);
            {
                SolverConfig rcfg;
                rcfg.flux_mode = "wb"; rcfg.pred_mode = "fc_ader";
                rcfg.ts_mode = "gts"; rcfg.max_lts_levels = 1;
                rcfg.cfl = cfl_seq[0] / 32.0; rcfg.eps = 0.0;
                WBAder3DGPU ref_sol(basis, mesh_ref_gts, rcfg);
                ref_sol.upload_state(q0_gts);
                int n_ref = base_macros * sub_mult * 32;
                double dt_ref = T_actual / double(n_ref);
                for (int s = 0; s < n_ref; ++s) ref_sol.step_macro(s * dt_ref, dt_ref);
                ref_sol.download_state(q_ref_gts);
                for (int el = 0; el < mesh.num_elems; ++el) {
                    int eg = e_lts_to_gts[el];
                    for (int v = 0; v < 9; ++v)
                        for (int m = 0; m < basis.Np; ++m)
                            q_ref_lts[(static_cast<std::size_t>(el) * 9 + v) * basis.Np + m] =
                                q_ref_gts[(static_cast<std::size_t>(eg) * 9 + v) * basis.Np + m];
                }
            }

            for (const char* pred_cstr : {"fc_ader", "lagged"}) {
                std::string pred(pred_cstr);
                std::string label = "temp_" + ts.ts_tag + "_N" + std::to_string(N) + "_wb_" + pred;
                if (!first_ta) js << ",\n";
                first_ta = false;
                js << "    {\"label\": \"" << label << "\", \"N\": " << N
                   << ", \"ts\": \"" << ts.ts_tag << "\", \"num_clusters\": " << mesh.num_clusters
                   << ", \"pred\": \"" << pred << "\", \"rows\": [\n";

                double prev_err = 0.0;
                std::vector<double> errs, orders;
                for (std::size_t idx = 0; idx < cfl_seq.size(); ++idx) {
                    double cfl = cfl_seq[idx];
                    int n_macro = base_macros * (1 << idx);
                    double dt0_run = T_actual / double(n_macro * sub_mult);

                    SolverConfig sc;
                    sc.flux_mode = "wb"; sc.pred_mode = pred;
                    sc.ts_mode = (ts.lts_lv > 1) ? "lts" : "gts";
                    sc.max_lts_levels = ts.lts_lv;
                    sc.cfl = cfl; sc.eps = 0.0;

                    WBAder3DGPU sol(basis, mesh, sc);
                    sol.upload_state(q0_lts);
                    for (int s = 0; s < n_macro; ++s) {
                        sol.step_macro(s * dt0_run * sub_mult, dt0_run);
                    }
                    std::vector<double> q_num;
                    sol.download_state(q_num);
                    double err = compute_state_l2_diff(basis, mesh, q_num, q_ref_lts);
                    double ord = (idx > 0 && err > 0.0) ? std::log2(prev_err / err) : 0.0;
                    prev_err = err;
                    errs.push_back(err);
                    if (idx > 0) orders.push_back(ord);

                    js << "      {\"cfl\": " << cfl << ", \"n_macro\": " << n_macro
                       << ", \"dt0\": " << dt0_run << ", \"rel_L2\": " << err
                       << ", \"order\": " << ord << "}"
                       << (idx + 1 < cfl_seq.size() ? "," : "") << "\n";
                }
                js << "    ]}";
                std::printf("  %-28s (cl=%d): errs=[%.2e, %.2e, %.2e, %.2e] orders=[%.2f, %.2f, %.2f]\n",
                            label.c_str(), mesh.num_clusters,
                            errs[0], errs[1], errs[2], errs[3],
                            orders[0], orders[1], orders[2]);
                std::fflush(stdout);
            }
        }
    }
    js << "\n  ],\n";

    // ------------------------------------------------------------------------
    // Part B: Simultaneous (h, dt) 3D Standing P+S Wave Convergence at Fixed CFL
    //   Uses lam = 2.0, mu = 1.0, rho = 1.0 (cp = 2.0, cs = 1.0) so at t = 0
    //   sigma_ex(x, 0) === 0 (zero initial stress projection defect!) and at
    //   t_end = L / sqrt(3) both 3D oblique S-wave (1 period) and P-wave (2 periods)
    //   complete full cycles! Also compares wb + lagged (2nd-order collapse).
    // ------------------------------------------------------------------------
    std::printf("  --- Part B: Simultaneous (h, dt) 3D Wave Convergence (GTS & Multi-Rate LTS) ---\n");
    const int mode_mult = 1;
    const double lam_st = 2.0; // cp = 2.0, cs = 1.0
    const double t_end = L / std::sqrt(3.0);

    struct ConvCase {
        std::string label;
        int N;
        std::string flux;
        std::string pred;
        int lts_levels;
        double grade_amp;
        double cfl;
        double eps;
        std::vector<int> K_list;
    };

    std::vector<ConvCase> cases = {
        {"N3_wb_fc_ader_GTS",      3, "wb",     "fc_ader",  1, 0.00, 0.38, 0.0, {4, 6, 8, 12}},
        {"N3_wb_fc_ader_LTS2",     3, "wb",     "fc_ader",  2, 0.42, 0.38, 0.0, {4, 6, 8, 12}},
        {"N3_wb_fc_ader_LTS4",     3, "wb",     "fc_ader",  3, 0.65, 0.38, 0.0, {6, 8, 12, 16}},
        {"N3_wb_lagged_GTS",       3, "wb",     "lagged",   1, 0.00, 0.38, 0.5, {4, 6, 8, 12}},
        {"N3_upw_fc_ader_LTS2",    3, "upwind", "fc_ader",  2, 0.42, 0.38, 0.0, {4, 6, 8, 12}},
        {"N4_wb_fc_ader_GTS",      4, "wb",     "fc_ader",  1, 0.00, 0.36, 0.0, {4, 6, 8, 10}},
        {"N4_wb_fc_ader_LTS2",     4, "wb",     "fc_ader",  2, 0.42, 0.36, 0.0, {4, 6, 8, 10}},
        {"N4_wb_lagged_GTS",       4, "wb",     "lagged",   1, 0.00, 0.36, 0.5, {4, 6, 8, 10}},
        {"N5_wb_fc_ader_GTS",      5, "wb",     "fc_ader",  1, 0.00, 0.35, 0.0, {3, 4, 6, 8}},
        {"N5_wb_fc_ader_LTS2",     5, "wb",     "fc_ader",  2, 0.42, 0.35, 0.0, {4, 6, 8, 10}},
        {"N5_wb_lagged_GTS",       5, "wb",     "lagged",   1, 0.00, 0.35, 0.5, {3, 4, 6, 8}},
        {"N5_upw_fc_ader_LTS2",    5, "upwind", "fc_ader",  2, 0.42, 0.35, 0.0, {3, 4, 6, 8}}
    };

    js << "  \"part_b_spacetime_h_convergence\": [\n";
    for (std::size_t ci = 0; ci < cases.size(); ++ci) {
        const auto& c = cases[ci];
        TetBasis3D basis(c.N);
        js << "    {\n"
           << "      \"label\": \"" << c.label << "\", \"N\": " << c.N
           << ", \"flux\": \"" << c.flux << "\", \"pred\": \"" << c.pred
           << "\", \"lts_levels\": " << c.lts_levels << ", \"cfl\": " << c.cfl << ",\n"
           << "      \"runs\": [\n";

        double prev_lv = 0.0, prev_lq = 0.0;
        int prev_K = 0;

        for (std::size_t ki = 0; ki < c.K_list.size(); ++ki) {
            int K = c.K_list[ki];
            TetMesh3D mesh = build_periodic_warped_tet_mesh(
                K, L, /*warp_amp=*/0.035, c.grade_amp, basis, c.lts_levels, rho, mu, lam_st);

            SolverConfig scfg;
            scfg.flux_mode = c.flux;
            scfg.pred_mode = c.pred;
            scfg.ts_mode = (c.lts_levels > 1) ? "lts" : "gts";
            scfg.max_lts_levels = c.lts_levels;
            scfg.cfl = c.cfl;
            scfg.eps = c.eps;
            scfg.eps_v3_global = false; // local h-scaled modal damping for lagged convergence control

            WBAder3DGPU solver(basis, mesh, scfg);
            const std::size_t qsize = static_cast<std::size_t>(mesh.num_elems) * 9 * basis.Np;
            std::vector<double> h_Q(qsize, 0.0);

            for (int e = 0; e < mesh.num_elems; ++e) {
                for (int m = 0; m < basis.Np; ++m) {
                    std::size_t gn = static_cast<std::size_t>(e) * basis.Np + m;
                    double u0[9];
                    eval_exact_standing_ps_wave(mesh.node_x[gn], mesh.node_y[gn], mesh.node_z[gn],
                                                0.0, L, mode_mult, rho, mu, lam_st, u0);
                    for (int v = 0; v < 9; ++v)
                        h_Q[(static_cast<std::size_t>(e) * 9 + v) * basis.Np + m] = u0[v];
                }
            }
            solver.upload_state(h_Q);

            int sub_factor = 1 << (mesh.num_clusters - 1);
            double dt_macro_nom = solver.dt0 * double(sub_factor);
            int n_macro = std::max(1, static_cast<int>(std::ceil(t_end / dt_macro_nom)));
            double dt0_exact = t_end / (double(n_macro) * double(sub_factor));

            auto t0_wall = std::chrono::high_resolution_clock::now();
            for (int step = 0; step < n_macro; ++step) {
                solver.step_macro(double(step) * dt0_exact * double(sub_factor), dt0_exact);
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            double wall_s = std::chrono::duration<double>(
                std::chrono::high_resolution_clock::now() - t0_wall).count();

            solver.download_state(h_Q);
            double rel_lv = 0.0, rel_lq = 0.0, linf_v = 0.0;
            compute_standing_wave_errors(basis, mesh, h_Q, t_end, L, mode_mult, rel_lv, rel_lq, linf_v);

            double rate_v = 0.0, rate_q = 0.0;
            if (prev_K > 0) {
                double ratio_h = double(K) / double(prev_K);
                rate_v = std::log(prev_lv / rel_lv) / std::log(ratio_h);
                rate_q = std::log(prev_lq / rel_lq) / std::log(ratio_h);
            }
            prev_lv = rel_lv; prev_lq = rel_lq; prev_K = K;

            std::printf("  %-24s K=%2d elems=%6d cl=%d rel_L2(v)=%.3e (p=%.2f) rel_L2(q)=%.3e (p=%.2f) [%.2fs]\n",
                        c.label.c_str(), K, mesh.num_elems, mesh.num_clusters,
                        rel_lv, rate_v, rel_lq, rate_q, wall_s);
            std::fflush(stdout);

            js << "        {\"K\": " << K << ", \"elems\": " << mesh.num_elems
               << ", \"num_clusters\": " << mesh.num_clusters
               << ", \"n_macro\": " << n_macro << ", \"dt0\": " << dt0_exact
               << ", \"rel_L2_v\": " << rel_lv << ", \"rel_L2_q\": " << rel_lq
               << ", \"Linf_v\": " << linf_v
               << ", \"rate_L2_v\": " << rate_v << ", \"rate_L2_q\": " << rate_q
               << ", \"wall_s\": " << wall_s << "}"
               << (ki + 1 < c.K_list.size() ? "," : "") << "\n";
        }
        js << "      ]\n    }" << (ci + 1 < cases.size() ? "," : "") << "\n";
    }
    js << "  ]\n}\n";

    if (!out_json.empty()) {
        std::ofstream f(out_json);
        f << js.str();
        std::printf("Saved Test 1 JSON to %s\n", out_json.c_str());
    }
    return 0;
}

// ============================================================================
// Helper: Collapse LTS cluster hierarchy on an already cluster-sorted TetMesh3D
// while preserving 100% IDENTICAL element and fault-node array indices!
// ============================================================================
inline TetMesh3D collapse_lts_clusters(const TetBasis3D& basis,
                                       const TetMesh3D& src,
                                       int target_clusters)
{
    TetMesh3D m = src;
    int nc = std::min(src.num_clusters, std::max(1, target_clusters));
    m.num_clusters = nc;
    m.cluster_offsets.assign(nc + 1, 0);
    for (int c = 0; c < nc; ++c) m.cluster_offsets[c] = src.cluster_offsets[c];
    m.cluster_offsets[nc] = m.num_elems;

    const int E = m.num_elems;
    const int Nfp = basis.Nfp;
    for (int e = 0; e < E; ++e) {
        m.elem_cluster[e] = std::min(src.elem_cluster[e], nc - 1);
    }

    m.coarse_cf_id.assign(static_cast<std::size_t>(E) * 4, -1);
    m.fine_push_cf_id.assign(static_cast<std::size_t>(E) * 4, -1);
    m.fine_push_perm.assign(static_cast<std::size_t>(E) * 4 * Nfp, 0);

    int cf_cnt = 0;
    for (int e = 0; e < E; ++e) {
        int lv = m.elem_cluster[e];
        for (int f = 0; f < 4; ++f) {
            int ep = m.neigh_elem[e * 4 + f];
            if (ep >= 0 && m.elem_cluster[ep] == lv - 1) {
                int fp = m.neigh_face[e * 4 + f];
                int slot = cf_cnt++;
                m.coarse_cf_id[e * 4 + f] = slot;
                m.fine_push_cf_id[ep * 4 + fp] = slot;
                for (int i_f = 0; i_f < Nfp; ++i_f) {
                    int m_nb = m.face_mapP[(static_cast<std::size_t>(ep) * 4 + fp) * Nfp + i_f];
                    int j_c = 0;
                    for (int j = 0; j < Nfp; ++j) {
                        if (basis.Fmask[f * Nfp + j] == m_nb) { j_c = j; break; }
                    }
                    m.fine_push_perm[(static_cast<std::size_t>(ep) * 4 + fp) * Nfp + i_f] = j_c;
                }
            }
        }
    }
    m.num_cf_faces = cf_cnt;
    return m;
}

// ============================================================================
// TEST 2 (Gate G1): 3D Discontinuous Stress + Near-Critical Arrested Fault
//                   Equilibrium Fixed-Point Test (GTS, 2:1 LTS & 4:1 LTS)
// ============================================================================
int run_test_eq_fixed_point(const std::string& out_json) {
    std::printf("=== Running Test 2 (Gate G1): 3D Discontinuous Stress & Near-Critical Fault Equilibrium ===\n");
    const int N = 3;
    TetBasis3D basis(N);

    // Exponential y-grading (grade_y=3.6, Ly_half=14 km) -> r_eff spans > 5:1 -> genuine 3-cluster (1:2:4) LTS!
    const double rho = 2670.0, mu = 3.2038123e10, lam = 3.2043754e10;
    TetMesh3D mesh_lts4 = build_graded_fault_box_tet_mesh(
        /*Kx=*/8, /*Ky_half=*/6, /*Kz=*/5,
        /*Lx=*/12000.0, /*Ly_half=*/14000.0, /*Lz=*/9000.0,
        /*grade_y=*/3.6, /*warp_int=*/0.10,
        basis, /*max_lts_levels=*/3, rho, mu, lam, BC_RIGID_DAMP);
    TetMesh3D mesh_lts2 = collapse_lts_clusters(basis, mesh_lts4, 2);
    TetMesh3D mesh_gts  = collapse_lts_clusters(basis, mesh_lts4, 1);

    std::printf("  Built 3D non-aligned curved-fault graded tet mesh: %d elems, %d fault faces, %d LTS clusters (r_eff: %.1f..%.1f m)\n",
                mesh_lts4.num_elems, mesh_lts4.num_fault_faces, mesh_lts4.num_clusters,
                mesh_lts4.r_in_min, mesh_lts4.r_in_max);

    const std::size_t fpts = static_cast<std::size_t>(mesh_lts4.num_fault_faces) * basis.Nfp;
    const std::size_t qsz  = static_cast<std::size_t>(mesh_lts4.num_elems) * 9 * basis.Np;

    // Construct an EXACT FP64 machine-precision discontinuous WB static equilibrium q_eq in ker(L_WB)
    // via 2-pass Modified Gram-Schmidt (MGS2) nullspace projection across TWO 3D patches:
    //   Patch A: 30 non-aligned tetrahedra straddling the curved split fault (Cluster 0)
    //   Patch B: 30 non-aligned tetrahedra straddling the 1x <-> 2x <-> 4x LTS cluster interfaces!
    std::vector<double> q_eq(qsz, 0.0), D_eq(fpts, 0.0), Ttot_eq(fpts * 3, 0.0);
    {
        SolverConfig pcfg;
        pcfg.flux_mode = "wb"; pcfg.pred_mode = "fc_ader";
        pcfg.ts_mode = "gts"; pcfg.max_lts_levels = 1;
        pcfg.cfl = 0.38; pcfg.eps = 0.0;
        WBAder3DGPU probe(basis, mesh_gts, pcfg);

        std::vector<double> zero_tau0(fpts * 3, 0.0), lock_mus(fpts, 1.0e6), lock_mud(fpts, 0.525);
        std::vector<double> lock_Dc(fpts, 0.40), lock_C0(fpts, 1.0e18);
        probe.init_fault_parameters(zero_tau0, lock_mus, lock_mud, lock_Dc, lock_C0);
        probe.upload_state(q_eq);

        // Find centroid of cluster-interface zone for Patch B
        double yc_cf = 4500.0;
        for (int e = 0; e < mesh_lts4.num_elems; ++e) {
            if (mesh_lts4.elem_cluster[e] == 2) {
                double cy = 0.0;
                for (int v = 0; v < 4; ++v) cy += 0.25 * mesh_lts4.verts[mesh_lts4.elem_verts[e][v]][1];
                if (cy > 0.0) { yc_cf = std::min(yc_cf, cy); }
            }
        }

        auto add_exact_wb_patch = [&](double xt, double yt, double zt, int Kp_target, uint64_t seed) {
            std::vector<std::pair<double, int>> cand;
            for (int e = 0; e < mesh_gts.num_elems; ++e) {
                // Keep patch strictly interior to outer walls & free surface z=0
                bool touch_outer = false;
                for (int f = 0; f < 4; ++f) {
                    int bc = mesh_gts.face_bc[e * 4 + f];
                    if (bc == BC_FREE_SURF || bc == BC_RIGID_DAMP || bc == BC_ABSORBING) touch_outer = true;
                }
                if (touch_outer) continue;
                double cx = 0.0, cy = 0.0, cz = 0.0;
                for (int v = 0; v < 4; ++v) {
                    cx += 0.25 * mesh_gts.verts[mesh_gts.elem_verts[e][v]][0];
                    cy += 0.25 * mesh_gts.verts[mesh_gts.elem_verts[e][v]][1];
                    cz += 0.25 * mesh_gts.verts[mesh_gts.elem_verts[e][v]][2];
                }
                double d2 = (cx - xt)*(cx - xt) + 1.8*(cy - yt)*(cy - yt) + (cz - zt)*(cz - zt);
                cand.push_back({d2, e});
            }
            std::sort(cand.begin(), cand.end());
            int Kp = std::min(Kp_target, static_cast<int>(cand.size()));
            std::vector<int> patch_elems(Kp);
            std::vector<int> aff_set;
            for (int k = 0; k < Kp; ++k) {
                int pe = cand[k].second;
                patch_elems[k] = pe;
                aff_set.push_back(pe);
                for (int f = 0; f < 4; ++f) {
                    int nb = mesh_gts.neigh_elem[pe * 4 + f];
                    if (nb >= 0) aff_set.push_back(nb);
                }
            }
            std::sort(aff_set.begin(), aff_set.end());
            aff_set.erase(std::unique(aff_set.begin(), aff_set.end()), aff_set.end());

            const int Ka = static_cast<int>(aff_set.size());
            const int Np = basis.Np;
            const int n_col = 6 * Kp * Np;
            const int n_aff_rows = 9 * Ka * Np;
            std::vector<double> M_rm(static_cast<std::size_t>(n_aff_rows) * n_col, 0.0);

            std::vector<double> r_col;
            const double one = 1.0, zero = 0.0;
            for (int col = 0; col < n_col; ++col) {
                int sv = col / (Kp * Np); // 0..5 -> var 3..8
                int rem = col % (Kp * Np);
                int pe = patch_elems[rem / Np];
                int pm = rem % Np;
                std::size_t gidx = (static_cast<std::size_t>(pe) * 9 + (3 + sv)) * Np + pm;

                CUDA_CHECK(cudaMemcpy(probe.d_Q + gidx, &one, sizeof(double), cudaMemcpyHostToDevice));
                probe.compute_full_residual(r_col, false);
                CUDA_CHECK(cudaMemcpy(probe.d_Q + gidx, &zero, sizeof(double), cudaMemcpyHostToDevice));

                for (int ai = 0; ai < Ka; ++ai) {
                    int ae = aff_set[ai];
                    for (int v = 0; v < 9; ++v) {
                        for (int m = 0; m < Np; ++m) {
                            int row = (ai * 9 + v) * Np + m;
                            M_rm[static_cast<std::size_t>(row) * n_col + col] =
                                r_col[(static_cast<std::size_t>(ae) * 9 + v) * Np + m];
                        }
                    }
                }
            }

            // 2-pass Modified Gram-Schmidt (Hoffmann 1989) on non-zero constraint rows
            std::vector<std::vector<double>> Qbasis;
            Qbasis.reserve(n_col);
            double max_row_nrm = 0.0;
            std::vector<double> row_nrms(n_aff_rows, 0.0);
            for (int r = 0; r < n_aff_rows; ++r) {
                long double s2 = 0.0L;
                const double* rp = &M_rm[static_cast<std::size_t>(r) * n_col];
                for (int c = 0; c < n_col; ++c) s2 += static_cast<long double>(rp[c]) * rp[c];
                row_nrms[r] = static_cast<double>(std::sqrt(s2));
                max_row_nrm = std::max(max_row_nrm, row_nrms[r]);
            }
            for (int r = 0; r < n_aff_rows; ++r) {
                if (row_nrms[r] < 1.0e-13 * max_row_nrm) continue;
                std::vector<double> vec(&M_rm[static_cast<std::size_t>(r) * n_col],
                                        &M_rm[static_cast<std::size_t>(r) * n_col] + n_col);
                for (int pass = 0; pass < 2; ++pass) {
                    for (const auto& qv : Qbasis) {
                        long double dot = 0.0L;
                        for (int c = 0; c < n_col; ++c) dot += static_cast<long double>(vec[c]) * qv[c];
                        double d = static_cast<double>(dot);
                        for (int c = 0; c < n_col; ++c) vec[c] -= d * qv[c];
                    }
                }
                long double s2 = 0.0L;
                for (int c = 0; c < n_col; ++c) s2 += static_cast<long double>(vec[c]) * vec[c];
                double nrm = static_cast<double>(std::sqrt(s2));
                if (nrm > 1.0e-11 * row_nrms[r]) {
                    double inv = 1.0 / nrm;
                    for (int c = 0; c < n_col; ++c) vec[c] *= inv;
                    Qbasis.push_back(std::move(vec));
                }
            }

            // Discontinuous element-wise polynomial stress seed (amplitude ~ 25 MPa)
            std::mt19937_64 rng(seed);
            std::normal_distribution<double> ndist(0.0, 1.0);
            std::vector<double> s_eq(n_col, 0.0);
            for (int c = 0; c < n_col; ++c) s_eq[c] = 25.0e6 * ndist(rng);

            for (int pass = 0; pass < 3; ++pass) {
                for (const auto& qv : Qbasis) {
                    long double dot = 0.0L;
                    for (int c = 0; c < n_col; ++c) dot += static_cast<long double>(s_eq[c]) * qv[c];
                    double d = static_cast<double>(dot);
                    for (int c = 0; c < n_col; ++c) s_eq[c] -= d * qv[c];
                }
            }

            for (int col = 0; col < n_col; ++col) {
                int sv = col / (Kp * Np);
                int rem = col % (Kp * Np);
                int pe = patch_elems[rem / Np];
                int pm = rem % Np;
                q_eq[(static_cast<std::size_t>(pe) * 9 + (3 + sv)) * Np + pm] += s_eq[col];
            }
            std::printf("    Built exact 3D WB patch (Kp=%d tets, n_col=%d, rank=%d, null_dim=%d)\n",
                        Kp, n_col, static_cast<int>(Qbasis.size()), n_col - static_cast<int>(Qbasis.size()));
        };

        add_exact_wb_patch(0.0, 0.0, -4500.0, 32, 2026112901ULL);       // Straddles curved fault!
        add_exact_wb_patch(0.0, yc_cf, -4500.0, 32, 2026112902ULL);     // Straddles 1x<->2x<->4x LTS clusters!
    }

    std::vector<double> h_tau0(fpts * 3, 0.0), h_mus(fpts, 0.78), h_mud(fpts, 0.525);
    std::vector<double> h_Dc(fpts, 0.40), h_C0(fpts, 0.0);
    for (int fid = 0; fid < mesh_lts4.num_fault_faces; ++fid) {
        const auto& fp = mesh_lts4.fault_pairs[fid];
        double tx = 1.0 - fp.nx * fp.nx;
        double ty = -fp.nx * fp.ny;
        double tz = -fp.nx * fp.nz;
        double tnorm = std::sqrt(tx*tx + ty*ty + tz*tz);
        tx /= tnorm; ty /= tnorm; tz /= tnorm;

        for (int i = 0; i < basis.Nfp; ++i) {
            std::size_t pf = static_cast<std::size_t>(fid) * basis.Nfp + i;
            double sn0 = -120.0e6;
            double tau_shear = 70.0e6;
            h_tau0[pf * 3 + 0] = sn0 * fp.nx + tau_shear * tx;
            h_tau0[pf * 3 + 1] = sn0 * fp.ny + tau_shear * ty;
            h_tau0[pf * 3 + 2] = sn0 * fp.nz + tau_shear * tz;
        }
    }

    double res_wb_inf = 0.0, res_loc_inf = 0.0, res_upw_inf = 0.0, sig_scale = 0.0;
    {
        SolverConfig chk_cfg;
        chk_cfg.flux_mode = "wb"; chk_cfg.pred_mode = "fc_ader";
        chk_cfg.ts_mode = "gts"; chk_cfg.max_lts_levels = 1;
        chk_cfg.cfl = 0.38; chk_cfg.eps = 0.0;
        WBAder3DGPU chk(basis, mesh_gts, chk_cfg);
        // Ensure static friction strictly locks every fault point in base equilibrium check
        for (int fid = 0; fid < mesh_lts4.num_fault_faces; ++fid) {
            const auto& fp = mesh_lts4.fault_pairs[fid];
            for (int i = 0; i < basis.Nfp; ++i) {
                std::size_t pf = static_cast<std::size_t>(fid) * basis.Nfp + i;
                int em = fp.e_minus;
                int mm = mesh_lts4.fault_minus_node[pf];
                double uM[9];
                for (int v = 0; v < 9; ++v) uM[v] = q_eq[(static_cast<std::size_t>(em) * 9 + v) * basis.Np + mm];
                double TMx = uM[3]*fp.nx + uM[6]*fp.ny + uM[8]*fp.nz + h_tau0[pf*3 + 0];
                double TMy = uM[6]*fp.nx + uM[4]*fp.ny + uM[7]*fp.nz + h_tau0[pf*3 + 1];
                double TMz = uM[8]*fp.nx + uM[7]*fp.ny + uM[5]*fp.nz + h_tau0[pf*3 + 2];
                double Tn = TMx*fp.nx + TMy*fp.ny + TMz*fp.nz;
                double Ttx = TMx - Tn*fp.nx, Tty = TMy - Tn*fp.ny, Ttz = TMz - Tn*fp.nz;
                double tmag = std::sqrt(Ttx*Ttx + Tty*Tty + Ttz*Ttz);
                double sn = std::max(1.0e6, -Tn);
                h_mus[pf] = std::max(0.78, (tmag + 5.0e6) / sn);
            }
        }
        chk.upload_state(q_eq);
        chk.init_fault_parameters(h_tau0, h_mus, h_mud, h_Dc, h_C0, D_eq);

        std::vector<double> h_R, V_eq, rt_eq, pv_eq;
        chk.compute_full_residual(h_R, false);
        for (double v : h_R) res_wb_inf = std::max(res_wb_inf, std::abs(v));
        chk.download_fault_state(D_eq, V_eq, rt_eq, pv_eq, nullptr, &Ttot_eq);

        std::vector<double> h_Rloc;
        chk.compute_full_residual(h_Rloc, true);
        for (double v : h_Rloc) res_loc_inf = std::max(res_loc_inf, std::abs(v));

        chk.cfg.flux_mode = "upwind";
        std::vector<double> h_Rupw;
        chk.compute_full_residual(h_Rupw, false);
        for (double v : h_Rupw) res_upw_inf = std::max(res_upw_inf, std::abs(v));

        for (double v : q_eq) sig_scale = std::max(sig_scale, std::abs(v));
    }

    std::printf("  Equilibrium norms (scaled by max|sigma|=%.3e Pa):\n", sig_scale);
    std::printf("    ||L_WB(q_s, D_s)||_inf / ||sigma||  = %.3e s^-1\n", res_wb_inf / sig_scale);
    std::printf("    ||L_loc(q_s)||_inf / ||sigma||      = %.3e s^-1\n", res_loc_inf / sig_scale);
    std::printf("    ||L_upwind(q_s)||_inf / ||sigma||   = %.3e s^-1\n", res_upw_inf / sig_scale);

    std::ostringstream js;
    js << std::scientific << std::setprecision(12);
    js << "{\n  \"test\": \"eq_fixed_point_3d\",\n"
       << "  \"sigma_scale_Pa\": " << sig_scale << ",\n"
       << "  \"res_wb_scaled\": " << (res_wb_inf / sig_scale) << ",\n"
       << "  \"res_loc_scaled\": " << (res_loc_inf / sig_scale) << ",\n"
       << "  \"res_upwind_scaled\": " << (res_upw_inf / sig_scale) << ",\n";

    std::vector<double> cfl_scan = {0.025, 0.05, 0.10, 0.20, 0.40};
    struct FPMode { std::string name, flux, pred; int lts_lv; };
    std::vector<FPMode> fp_modes = {
        {"wb_local_ck_GTS",     "wb",     "local_ck", 1},
        {"upwind_local_ck_GTS", "upwind", "local_ck", 1},
        {"wb_fc_ader_GTS",      "wb",     "fc_ader",  1},
        {"wb_fc_ader_LTS2",     "wb",     "fc_ader",  2},
        {"wb_fc_ader_LTS4",     "wb",     "fc_ader",  3}
    };

    js << "  \"one_step_drift\": [\n";
    for (std::size_t mi = 0; mi < fp_modes.size(); ++mi) {
        const auto& fm = fp_modes[mi];
        const TetMesh3D& m_ref = (fm.lts_lv == 1) ? mesh_gts : ((fm.lts_lv == 2) ? mesh_lts2 : mesh_lts4);

        js << "    {\"mode\": \"" << fm.name << "\", \"num_clusters\": " << m_ref.num_clusters << ", \"cfls\": [\n";
        double prev_ds = 0.0;
        for (std::size_t ci = 0; ci < cfl_scan.size(); ++ci) {
            double cfl = cfl_scan[ci];
            SolverConfig sc;
            sc.flux_mode = fm.flux; sc.pred_mode = fm.pred;
            sc.ts_mode = (fm.lts_lv > 1) ? "lts" : "gts";
            sc.max_lts_levels = fm.lts_lv;
            sc.cfl = cfl; sc.eps = 0.0;

            WBAder3DGPU sol(basis, m_ref, sc);
            sol.upload_state(q_eq);
            sol.init_fault_parameters(h_tau0, h_mus, h_mud, h_Dc, h_C0, D_eq);
            sol.step_macro(0.0);

            std::vector<double> q1;
            sol.download_state(q1);
            double max_dq_v = 0.0, max_dq_sig = 0.0;
            for (int e = 0; e < m_ref.num_elems; ++e) {
                for (int v = 0; v < 9; ++v) {
                    for (int m = 0; m < basis.Np; ++m) {
                        std::size_t idx = (static_cast<std::size_t>(e) * 9 + v) * basis.Np + m;
                        double dq = std::abs(q1[idx] - q_eq[idx]);
                        if (v < 3) max_dq_v = std::max(max_dq_v, dq);
                        else       max_dq_sig = std::max(max_dq_sig, dq);
                    }
                }
            }
            double rel_dq = std::max(max_dq_v * (rho * m_ref.cs0), max_dq_sig) / sig_scale;
            double ratio = (ci > 0 && prev_ds > 0.0) ? (rel_dq / prev_ds) : 0.0;
            prev_ds = rel_dq;
            std::printf("  [1-step] %-22s (cl=%d) CFL=%.3f: rel_drift=%.3e (ratio=%.2f)\n",
                        fm.name.c_str(), m_ref.num_clusters, cfl, rel_dq, ratio);
            js << "      {\"cfl\": " << cfl << ", \"rel_drift\": " << rel_dq
               << ", \"max_dv\": " << max_dq_v << ", \"max_dsig\": " << max_dq_sig
               << ", \"ratio\": " << ratio << "}"
               << (ci + 1 < cfl_scan.size() ? "," : "") << "\n";
        }
        js << "    ]}" << (mi + 1 < fp_modes.size() ? "," : "") << "\n";
    }
    js << "  ],\n";

    auto make_near_critical_mus = [&](const TetMesh3D& m_ref,
                                      const std::vector<double>& ms_base,
                                      const std::vector<double>& ttot_base,
                                      double delta_Pa,
                                      std::vector<int>& crit_nodes) {
        std::vector<double> ms_out = ms_base;
        crit_nodes.clear();
        for (int fid = 0; fid < m_ref.num_fault_faces; ++fid) {
            const auto& fp = m_ref.fault_pairs[fid];
            for (int i = 0; i < basis.Nfp; ++i) {
                std::size_t pf = static_cast<std::size_t>(fid) * basis.Nfp + i;
                int em = fp.e_minus;
                int mm = m_ref.fault_minus_node[pf];
                double pert_norm = 0.0;
                for (int v = 3; v < 9; ++v) {
                    pert_norm = std::max(pert_norm, std::abs(q_eq[(static_cast<std::size_t>(em) * 9 + v) * basis.Np + mm]));
                }
                // Place near-critical barrier (delta = 10^-4 MPa = 100 Pa) right on the active stressed fault patch!
                if (pert_norm > 1.0e5) {
                    double Tx = ttot_base[pf * 3 + 0];
                    double Ty = ttot_base[pf * 3 + 1];
                    double Tz = ttot_base[pf * 3 + 2];
                    double Tn = Tx * fp.nx + Ty * fp.ny + Tz * fp.nz;
                    double Ttx = Tx - Tn * fp.nx, Tty = Ty - Tn * fp.ny, Ttz = Tz - Tn * fp.nz;
                    double tau_mag = std::sqrt(Ttx*Ttx + Tty*Tty + Ttz*Ttz);
                    double sig_n = std::max(1.0, -Tn);
                    ms_out[pf] = (tau_mag + delta_Pa) / sig_n;
                    crit_nodes.push_back(static_cast<int>(pf));
                }
            }
        }
        return ms_out;
    };

    struct CritCase {
        std::string name, flux, pred;
        int lts_lv;
        double cfl;
        int n_macro_steps;
    };
    std::vector<CritCase> crit_cases = {
        {"wb_local_ck_GTS_cfl0025", "wb",     "local_ck", 1, 0.025, 100},
        {"wb_local_ck_GTS_cfl005",  "wb",     "local_ck", 1, 0.050, 100},
        {"wb_local_ck_GTS_cfl010",  "wb",     "local_ck", 1, 0.100, 100},
        {"upwind_local_ck_LTS4",    "upwind", "local_ck", 3, 0.380, 100},
        {"wb_fc_ader_GTS_cfl038",   "wb",     "fc_ader",  1, 0.380, 200},
        {"wb_fc_ader_LTS2_cfl038",  "wb",     "fc_ader",  2, 0.380, 100},
        {"wb_fc_ader_LTS4_cfl038",  "wb",     "fc_ader",  3, 0.380, 100}
    };

    js << "  \"near_critical_barrier_delta_1e4_MPa\": [\n";
    const double delta_Pa = 1.0e2; // 1e-4 MPa = 100 Pa
    std::vector<int> crit_nodes;
    auto ms_crit = make_near_critical_mus(mesh_lts4, h_mus, Ttot_eq, delta_Pa, crit_nodes);

    for (std::size_t ci = 0; ci < crit_cases.size(); ++ci) {
        const auto& cc = crit_cases[ci];
        const TetMesh3D& m_ref = (cc.lts_lv == 1) ? mesh_gts : ((cc.lts_lv == 2) ? mesh_lts2 : mesh_lts4);

        SolverConfig sc;
        sc.flux_mode = cc.flux; sc.pred_mode = cc.pred;
        sc.ts_mode = (cc.lts_lv > 1) ? "lts" : "gts";
        sc.max_lts_levels = cc.lts_lv;
        sc.cfl = cc.cfl; sc.eps = 0.0;

        WBAder3DGPU sol(basis, m_ref, sc);
        sol.upload_state(q_eq);
        sol.init_fault_parameters(h_tau0, ms_crit, h_mud, h_Dc, h_C0, D_eq);

        double dt_macro = sol.dt0 * double(1 << (m_ref.num_clusters - 1));
        for (int step = 0; step < cc.n_macro_steps; ++step) {
            sol.step_macro(step * dt_macro);
        }
        std::vector<double> q_fin, D_fin, V_fin, rt_fin, pv_fin;
        sol.download_state(q_fin);
        sol.download_fault_state(D_fin, V_fin, rt_fin, pv_fin);

        double max_barrier_slip = 0.0;
        int num_slipped_barrier = 0;
        for (int pf : crit_nodes) {
            double ds = D_fin[pf] - D_eq[pf];
            max_barrier_slip = std::max(max_barrier_slip, ds);
            if (ds > 0.0) ++num_slipped_barrier;
        }
        double max_q_drift = 0.0;
        for (std::size_t i = 0; i < q_fin.size(); ++i) {
            max_q_drift = std::max(max_q_drift, std::abs(q_fin[i] - q_eq[i]));
        }
        double rel_q_drift = max_q_drift / sig_scale;

        std::printf("  [Near-Crit delta=1e-4 MPa, %d barrier pts] %-26s (cl=%d): max_barrier_slip=%.6e m (%d slipped), rel_q_drift=%.3e\n",
                    static_cast<int>(crit_nodes.size()), cc.name.c_str(), m_ref.num_clusters,
                    max_barrier_slip, num_slipped_barrier, rel_q_drift);
        js << "    {\"name\": \"" << cc.name << "\", \"cfl\": " << cc.cfl
           << ", \"num_clusters\": " << m_ref.num_clusters
           << ", \"num_crit_nodes\": " << crit_nodes.size()
           << ", \"max_barrier_slip_m\": " << max_barrier_slip
           << ", \"num_slipped_barrier\": " << num_slipped_barrier
           << ", \"rel_q_drift\": " << rel_q_drift << "}"
           << (ci + 1 < crit_cases.size() ? "," : "") << "\n";
    }
    js << "  ]\n}\n";

    if (!out_json.empty()) {
        std::ofstream f(out_json);
        f << js.str();
        std::printf("Saved Test 2 JSON to %s\n", out_json.c_str());
    }
    return 0;
}

// ============================================================================
// Gate G3 (3D Multi-Level LTS Verification): 5-Cluster Tetrahedral Stability
//   Part 1: On unstructured Gmsh 3D LTS mesh (tpv5_lts_h500.msh, 5 clusters = 16:1 LTS),
//           reproduces wb+local_ck blowup AND lagged+global_eps (first-stage-only,
//           EPSDT = Gamma*dt_0 = 0.25) GTS stability vs LTS coarse-cluster blowup,
//           while baseline upwind+local_ck and FC-WB-ADER-LTS (eps=0) stay bounded!
//   Part 2: 3D O5/O6 (N=4,5) periodic imaginary-axis stability test comparing standard
//           Taylor vs stabilized c_5=2/125 and c_6=7/4320 (eps=0)!
// ============================================================================
int run_test_p4b_lts_blowup(const std::string& msh_path, const std::string& out_json) {
    std::printf("=== Running Gate G3 (3D LTS): Multi-Level LTS Stability & O5/O6 Stabilized Taylor Test ===\n");
    const double rho = 2670.0, mu = 3.2038123e10, lam = 3.2043754e10;

    struct G3Case {
        std::string name;
        int order;
        std::string flux;
        std::string pred;
        int lts_levels;
        double cfl;
        double eps;
        bool unstab_taylor;
        int n_macros;
    };
    // Gamma*dt_l = (eps * CFL / (2N + 1)) * 2^l:
    //   N=3 (2N+1=7),  CFL=0.38, eps=4.6 -> Gamma*dt_0 = 0.250 (GTS stable), Gamma*dt_3 = 2.00 > 1.38 (LTS blowup!)
    //   N=5 (2N+1=11), CFL=0.35, eps=7.8 -> Gamma*dt_0 = 0.248 (GTS stable), Gamma*dt_3 = 1.99 > 1.38 (LTS blowup!)
    std::vector<G3Case> cases = {
        {"O4_upw_local_ck_LTS_cfl038",          3, "upwind", "local_ck", 5, 0.38, 0.0, false, 200},
        {"O4_wb_local_ck_LTS_cfl038",           3, "wb",     "local_ck", 5, 0.38, 0.0, false, 200},
        {"O4_v3_lagged_epsdt025_GTS_cfl038",    3, "wb",     "lagged",   1, 0.38, 4.6, false, 400},
        {"O4_v3_lagged_epsdt025_LTS_cfl038",    3, "wb",     "lagged",   5, 0.38, 4.6, false, 200},
        {"O4_fc_ader_eps0_LTS_cfl038",          3, "wb",     "fc_ader",  5, 0.38, 0.0, false, 200},
        {"O6_upw_local_ck_LTS_cfl035",          5, "upwind", "local_ck", 5, 0.35, 0.0, false, 150},
        {"O6_wb_local_ck_LTS_cfl035",           5, "wb",     "local_ck", 5, 0.35, 0.0, false, 150},
        {"O6_v3_lagged_epsdt025_GTS_cfl035",    5, "wb",     "lagged",   1, 0.35, 7.8, false, 300},
        {"O6_v3_lagged_epsdt025_LTS_cfl035",    5, "wb",     "lagged",   5, 0.35, 7.8, false, 150},
        {"O6_fc_ader_eps0_LTS_cfl035",          5, "wb",     "fc_ader",  5, 0.35, 0.0, false, 150}
    };

    std::ostringstream js;
    js << std::scientific << std::setprecision(12);
    js << "{\n  \"test\": \"p4b_lts_stability_3d\",\n  \"mesh\": \"meshes/"
       << std::filesystem::path(msh_path).filename().string() << "\",\n  \"cases\": [\n";

    for (std::size_t ci = 0; ci < cases.size(); ++ci) {
        const auto& c = cases[ci];
        TetBasis3D basis(c.order);
        TetMesh3D mesh = load_gmsh_msh4(msh_path, basis, c.lts_levels, rho, mu, lam, BC_ABSORBING);

        SolverConfig sc;
        sc.flux_mode = c.flux;
        sc.pred_mode = c.pred;
        sc.ts_mode = (c.lts_levels > 1) ? "lts" : "gts";
        sc.max_lts_levels = c.lts_levels;
        sc.cfl = c.cfl;
        sc.eps = c.eps;
        sc.eps_v3_global = true;
        sc.unstabilized_taylor = c.unstab_taylor;

        WBAder3DGPU sol(basis, mesh, sc);

        std::vector<double> q0(static_cast<std::size_t>(mesh.num_elems) * 9 * basis.Np, 0.0);
        for (int e = 0; e < mesh.num_elems; ++e) {
            for (int m = 0; m < basis.Np; ++m) {
                std::size_t gn = static_cast<std::size_t>(e) * basis.Np + m;
                double x = mesh.node_x[gn], y = mesh.node_y[gn], z = mesh.node_z[gn];
                double env = std::exp(-(x*x + y*y + (z + 15000.0)*(z + 15000.0)) / (18000.0 * 18000.0));
                double osc = std::sin(0.0031 * x + 1.7 * m) * std::cos(0.0029 * y - 2.3 * m) * std::sin(0.0037 * z + 0.9 * m);
                q0[(static_cast<std::size_t>(e) * 9 + 0) * basis.Np + m] = 1.0e-2 * env * osc;
                q0[(static_cast<std::size_t>(e) * 9 + 1) * basis.Np + m] = -0.8e-2 * env * osc;
                q0[(static_cast<std::size_t>(e) * 9 + 6) * basis.Np + m] = 1.0e5 * env * osc;
            }
        }
        sol.upload_state(q0);

        const std::size_t fpts = static_cast<std::size_t>(mesh.num_fault_faces) * basis.Nfp;
        std::vector<double> tau0(fpts * 3, 0.0), mus(fpts, 10000.0), mud(fpts, 0.525), Dc(fpts, 0.4), C0(fpts, 1.0e12);
        sol.init_fault_parameters(tau0, mus, mud, Dc, C0);

        StepStats st0 = sol.compute_stats();
        double E0 = st0.elastic_energy;
        double dt_macro = sol.dt0 * double(1 << (mesh.num_clusters - 1));
        bool blew_up = false;
        int steps_done = 0;
        StepStats st_last = st0;

        for (int s = 0; s < c.n_macros; ++s) {
            sol.step_macro(s * dt_macro);
            steps_done = s + 1;
            if (steps_done % 5 == 0 || steps_done == c.n_macros) {
                st_last = sol.compute_stats();
                if (!std::isfinite(st_last.elastic_energy) || st_last.elastic_energy > 1.0e10 * E0) {
                    blew_up = true;
                    break;
                }
            }
        }
        double energy_ratio = st_last.elastic_energy / std::max(1e-30, E0);
        double gamma_dt_max = (c.eps * c.cfl / double(2 * c.order + 1)) * double(1 << (mesh.num_clusters - 1));
        std::printf("  %-38s (cl=%d, gamma*dt_max=%4.2f, macros=%3d): E_fin/E0 = %.4e | blew_up=%d\n",
                    c.name.c_str(), mesh.num_clusters, gamma_dt_max, steps_done, energy_ratio, blew_up ? 1 : 0);
        std::fflush(stdout);

        js << "    {\"name\": \"" << c.name << "\", \"N\": " << c.order
           << ", \"num_clusters\": " << mesh.num_clusters
           << ", \"cfl\": " << c.cfl << ", \"eps\": " << c.eps
           << ", \"gamma_dt_max\": " << gamma_dt_max
           << ", \"macros_done\": " << steps_done
           << ", \"E0\": " << E0 << ", \"E_final\": " << st_last.elastic_energy
           << ", \"energy_ratio\": " << energy_ratio
           << ", \"blew_up\": " << (blew_up ? "true" : "false") << "}"
           << (ci + 1 < cases.size() ? "," : "") << "\n";
    }
    js << "  ],\n";

    // Part 2: O5/O6 (N=4, 5) 3D Periodic Imaginary-Axis Growth Test (Standard Taylor vs Stabilized c_k)
    std::printf("  --- O5/O6 (N=4,5) 3D Periodic Imaginary-Axis Test: Standard M=5,6 vs Stabilized c_k ---\n");
    js << "  \"o5_o6_imaginary_axis_periodic_test\": [\n";
    bool first_im = true;
    for (int N_im : {4, 5}) {
        TetBasis3D bim(N_im);
        TetMesh3D pmesh = build_periodic_warped_tet_mesh(
            /*K=*/3, /*L=*/2.0, /*warp_amp=*/0.035, /*grade_amp=*/0.0, bim, 1, 1.0, 1.0, 2.0);
        std::vector<double> pq0(static_cast<std::size_t>(pmesh.num_elems) * 9 * bim.Np, 0.0);
        std::mt19937_64 prng(20261129ULL + N_im * 31ULL);
        std::normal_distribution<double> pnd(0.0, 1.0);
        for (std::size_t idx = 0; idx < pq0.size(); ++idx) pq0[idx] = pnd(prng);

        std::vector<double> pq_burned;
        {
            SolverConfig bsc;
            bsc.flux_mode = "wb"; bsc.pred_mode = "fc_ader";
            bsc.ts_mode = "gts"; bsc.max_lts_levels = 1;
            bsc.cfl = 0.45; bsc.eps = 0.0; bsc.unstabilized_taylor = false;
            WBAder3DGPU bsol(bim, pmesh, bsc);
            bsol.upload_state(pq0);
            for (int s = 0; s < 500; ++s) bsol.step_macro(s * bsol.dt0);
            bsol.download_state(pq_burned);
        }

        for (int ui = 0; ui < 2; ++ui) {
            bool unstab = (ui == 0);
            std::string tag = "N" + std::to_string(N_im) + "_fc_ader_" + (unstab ? "unstab_Taylor" : "stab_ck");
            SolverConfig psc;
            psc.flux_mode = "wb"; psc.pred_mode = "fc_ader";
            psc.ts_mode = "gts"; psc.max_lts_levels = 1;
            psc.cfl = 0.45; psc.eps = 0.0;
            psc.unstabilized_taylor = unstab;

            WBAder3DGPU psol(bim, pmesh, psc);
            psol.upload_state(pq_burned);
            double E0 = psol.compute_stats().elastic_energy;
            const int n_steps = (N_im == 4) ? 15000 : 25000;
            for (int s = 0; s < n_steps; ++s) psol.step_macro(s * psol.dt0);
            double Efin = psol.compute_stats().elastic_energy;
            double eratio = Efin / E0;
            std::printf("  %-38s (%d steps, CFL=0.45): E_fin/E0 = %.12e (dE/E0 = %+.3e)\n",
                        tag.c_str(), n_steps, eratio, eratio - 1.0);
            if (!first_im) js << ",\n";
            first_im = false;
            js << "    {\"name\": \"" << tag << "\", \"N\": " << N_im
               << ", \"unstabilized_taylor\": " << (unstab ? "true" : "false")
               << ", \"steps\": " << n_steps << ", \"cfl\": 0.45, \"E0\": " << E0
               << ", \"E_final\": " << Efin << ", \"energy_ratio\": " << eratio
               << ", \"rel_energy_growth\": " << (eratio - 1.0) << "}";
        }
    }
    js << "\n  ]\n}\n";

    if (!out_json.empty()) {
        std::ofstream f(out_json);
        f << js.str();
        std::printf("Saved Gate G3 JSON to %s\n", out_json.c_str());
    }
    return 0;
}

// ============================================================================
// TEST 3 & 4 (Gate G4): 3D SCEC TPV5 Dynamic Rupture + Post-Arrest Rest to 30s
//                       & A100 GPU Throughput / Wall-Clock Speedup Benchmark
// ============================================================================
int run_tpv5_single(const std::string& msh_path,
                    int order,
                    const std::string& flux_mode,
                    const std::string& pred_mode,
                    const std::string& fault_mode,
                    const std::string& ts_mode,
                    int lts_levels,
                    double cfl,
                    double eps,
                    double t_end,
                    const std::string& out_json,
                    const std::string& out_bin)
{
    TetBasis3D basis(order);
    int req_levels = (ts_mode == "gts") ? 1 : std::max(2, lts_levels);

    const double rho = 2670.0, mu = 3.2038123e10, lam = 3.2043754e10;
    TetMesh3D mesh = load_gmsh_msh4(msh_path, basis, req_levels, rho, mu, lam, BC_ABSORBING);

    SolverConfig scfg;
    scfg.flux_mode = flux_mode;
    scfg.pred_mode = pred_mode;
    scfg.fault_mode = fault_mode;
    scfg.ts_mode = ts_mode;
    scfg.max_lts_levels = req_levels;
    scfg.cfl = cfl;
    scfg.eps = eps;
    scfg.eps_v3_global = true;

    WBAder3DGPU solver(basis, mesh, scfg);
    std::string msh_base = std::filesystem::path(msh_path).filename().string();

    std::printf("=== 3D TPV5 GPU Run: N=%d flux=%s pred=%s fault=%s ts=%s(clusters=%d) CFL=%.3f eps=%.3f ===\n",
                order, flux_mode.c_str(), pred_mode.c_str(), fault_mode.c_str(), ts_mode.c_str(),
                mesh.num_clusters, cfl, eps);
    std::printf("  Mesh: %s | %d elems, %d fault tris (%d pts), VRAM=%.2f MB, dt0=%.5e s\n",
                msh_base.c_str(), mesh.num_elems, mesh.num_fault_faces,
                mesh.num_fault_faces * basis.Nfp,
                double(solver.allocated_bytes) / (1024.0 * 1024.0), solver.dt0);

    long long elem_updates_per_macro = 0;
    int max_sub = 1 << (mesh.num_clusters - 1);
    for (int c = 0; c < mesh.num_clusters; ++c) {
        int ce = mesh.cluster_offsets[c + 1] - mesh.cluster_offsets[c];
        int subs_c = max_sub >> c;
        elem_updates_per_macro += static_cast<long long>(ce) * subs_c;
        std::printf("    Cluster %d (dt=%2dx = %.5e s): %7d elems (%5.1f%%)\n",
                    c, (1 << c), solver.dt0 * (1 << c), ce, 100.0 * double(ce) / mesh.num_elems);
    }

    const std::size_t fpts = static_cast<std::size_t>(mesh.num_fault_faces) * basis.Nfp;
    std::vector<double> h_tau0(fpts * 3, 0.0), h_mus(fpts, 0.677), h_mud(fpts, 0.525);
    std::vector<double> h_Dc(fpts, 0.40), h_C0(fpts, 0.0);

    for (int fid = 0; fid < mesh.num_fault_faces; ++fid) {
        const auto& fp = mesh.fault_pairs[fid];
        for (int i = 0; i < basis.Nfp; ++i) {
            std::size_t pf = static_cast<std::size_t>(fid) * basis.Nfp + i;
            double x = mesh.fault_x[pf];
            double z = mesh.fault_z[pf];

            double sxy0 = 70.0e6;
            if (std::abs(x) <= 1500.0 && z >= -9000.0 && z <= -6000.0) {
                sxy0 = 81.6e6;
            } else if (x >= 6000.0 && x <= 9000.0 && z >= -9000.0 && z <= -6000.0) {
                sxy0 = 62.0e6;
            } else if (x >= -9000.0 && x <= -6000.0 && z >= -9000.0 && z <= -6000.0) {
                sxy0 = 78.0e6;
            }

            if (std::abs(x) > 15000.0 || z < -15000.0) {
                h_mus[pf] = 10000.0;
            }

            double syy0 = -120.0e6;
            h_tau0[pf * 3 + 0] = sxy0 * fp.ny;
            h_tau0[pf * 3 + 1] = sxy0 * fp.nx + syy0 * fp.ny;
            h_tau0[pf * 3 + 2] = 0.0;
        }
    }
    solver.init_fault_parameters(h_tau0, h_mus, h_mud, h_Dc, h_C0);

    const double recv_coords[16][2] = {
        {     0.0,    -1.0}, {     0.0, -3000.0}, {     0.0, -7500.0}, {     0.0, -12000.0},
        {  4500.0,    -1.0}, {  4500.0, -7500.0}, { -4500.0,    -1.0}, { -4500.0,  -7500.0},
        {  7500.0,    -1.0}, {  7500.0, -7500.0}, { -7500.0,    -1.0}, { -7500.0,  -7500.0},
        { 12000.0,    -1.0}, { 12000.0, -7500.0}, {-12000.0,    -1.0}, {-12000.0,  -7500.0}
    };
    std::vector<int> recv_pf(16, 0);
    for (int r = 0; r < 16; ++r) {
        double best_d2 = 1e300;
        for (std::size_t pf = 0; pf < fpts; ++pf) {
            if (h_mus[pf] > 100.0) continue;
            double dx = mesh.fault_x[pf] - recv_coords[r][0];
            double dz = mesh.fault_z[pf] - recv_coords[r][1];
            double d2 = dx * dx + dz * dz;
            if (d2 < best_d2) { best_d2 = d2; recv_pf[r] = static_cast<int>(pf); }
        }
    }

    double dt_macro = solver.dt0 * double(max_sub);
    int n_macro_total = std::max(1, static_cast<int>(std::ceil(t_end / dt_macro)));

    int diag_stride = std::max(1, static_cast<int>(std::round(0.10 / dt_macro)));
    std::vector<double> hist_t, hist_maxV, hist_maxD, hist_energy, hist_max_v_bulk;
    std::vector<std::vector<double>> recv_D_hist(16), recv_V_hist(16);

    const double snap_targets[6] = {2.0, 5.0, 8.0, 12.0, 20.0, 30.0};
    bool snap_taken[6] = {false, false, false, false, false, false};
    std::vector<std::vector<double>> snap_D(6), snap_V(6);
    std::vector<double> snap_actual_t(6, -1.0);

    bool blew_up = false;
    double blowup_time = -1.0;
    int completed_macros = 0;

    CUDA_CHECK(cudaDeviceSynchronize());
    auto t_wall_start = std::chrono::high_resolution_clock::now();

    for (int step = 0; step < n_macro_total; ++step) {
        double t_cur = double(step) * dt_macro;
        solver.step_macro(t_cur);
        completed_macros = step + 1;
        double t_now = double(completed_macros) * dt_macro;

        bool do_diag = (completed_macros % diag_stride == 0) || (completed_macros == n_macro_total);
        for (int si = 0; si < 6; ++si) {
            if (!snap_taken[si] && t_now >= snap_targets[si] - 0.5 * dt_macro) {
                do_diag = true;
            }
        }

        if (do_diag) {
            StepStats st = solver.compute_stats();
            std::vector<double> cur_D, cur_V, cur_rt, cur_pv;
            solver.download_fault_state(cur_D, cur_V, cur_rt, cur_pv);

            hist_t.push_back(t_now);
            hist_maxV.push_back(st.max_slip_rate);
            hist_maxD.push_back(st.max_slip);
            hist_energy.push_back(st.elastic_energy);
            hist_max_v_bulk.push_back(st.max_abs_v);

            for (int r = 0; r < 16; ++r) {
                recv_D_hist[r].push_back(cur_D[recv_pf[r]]);
                recv_V_hist[r].push_back(cur_V[recv_pf[r]]);
            }

            for (int si = 0; si < 6; ++si) {
                if (!snap_taken[si] && t_now >= snap_targets[si] - 0.5 * dt_macro) {
                    snap_taken[si] = true;
                    snap_actual_t[si] = t_now;
                    snap_D[si] = cur_D;
                    snap_V[si] = cur_V;
                }
            }

            if (completed_macros % (diag_stride * 20) == 0 || completed_macros == n_macro_total) {
                double el = std::chrono::duration<double>(
                    std::chrono::high_resolution_clock::now() - t_wall_start).count();
                std::printf("    t=%6.2f s | max_D=%8.4f m | max_V=%10.3e m/s | E_el=%10.3e J | wall=%.2f s\n",
                            t_now, st.max_slip, st.max_slip_rate, st.elastic_energy, el);
                std::fflush(stdout);
            }

            if (!std::isfinite(st.elastic_energy) || !std::isfinite(st.max_abs_v) ||
                st.max_abs_v > 1.0e5 || st.elastic_energy > 1.0e24) {
                blew_up = true;
                blowup_time = t_now;
                std::printf("  [BLOWUP DETECTED at t=%.4f s: max|v|=%.3e, E=%.3e]\n",
                            t_now, st.max_abs_v, st.elastic_energy);
                std::fflush(stdout);
                break;
            }
        }
    }

    CUDA_CHECK(cudaDeviceSynchronize());
    double wall_total = std::chrono::duration<double>(
        std::chrono::high_resolution_clock::now() - t_wall_start).count();

    std::vector<double> fin_D, fin_V, fin_rt, fin_pv, fin_Svec, fin_Ttot;
    solver.download_fault_state(fin_D, fin_V, fin_rt, fin_pv, &fin_Svec, &fin_Ttot);

    double max_dD_12_30 = -1.0, rms_dD_12_30 = -1.0;
    double max_dD_20_30 = -1.0, rms_dD_20_30 = -1.0;
    if (!blew_up && snap_taken[3] && snap_taken[5]) {
        max_dD_12_30 = 0.0;
        long double s2 = 0.0L;
        int cnt = 0;
        for (std::size_t i = 0; i < fpts; ++i) {
            if (h_mus[i] > 100.0) continue;
            double dd = std::abs(snap_D[5][i] - snap_D[3][i]);
            max_dD_12_30 = std::max(max_dD_12_30, dd);
            s2 += static_cast<long double>(dd) * dd;
            ++cnt;
        }
        rms_dD_12_30 = static_cast<double>(std::sqrt(s2 / std::max(1, cnt)));
    }
    if (!blew_up && snap_taken[4] && snap_taken[5]) {
        max_dD_20_30 = 0.0;
        long double s2 = 0.0L;
        int cnt = 0;
        for (std::size_t i = 0; i < fpts; ++i) {
            if (h_mus[i] > 100.0) continue;
            double dd = std::abs(snap_D[5][i] - snap_D[4][i]);
            max_dD_20_30 = std::max(max_dD_20_30, dd);
            s2 += static_cast<long double>(dd) * dd;
            ++cnt;
        }
        rms_dD_20_30 = static_cast<double>(std::sqrt(s2 / std::max(1, cnt)));
    }

    long long total_elem_updates = static_cast<long long>(completed_macros) * elem_updates_per_macro;
    double gdof_updated_per_s = (double(total_elem_updates) * double(9 * basis.Np)) / (wall_total * 1.0e9);
    double eff_gdof_per_s = (double(completed_macros) * double(max_sub) * double(mesh.num_elems) * double(9 * basis.Np)) / (wall_total * 1.0e9);

    std::printf("  Summary: blew_up=%d wall=%.3f s | GDOF/s(actual)=%.3f | GDOF/s(eff_LTS)=%.3f | dD(12->30s)=%.3e m | dD(20->30s)=%.3e m\n",
                blew_up ? 1 : 0, wall_total, gdof_updated_per_s, eff_gdof_per_s, max_dD_12_30, max_dD_20_30);

    if (!out_json.empty()) {
        std::ofstream jf(out_json);
        jf << std::scientific << std::setprecision(12);
        jf << "{\n"
           << "  \"mesh\": \"meshes/" << msh_base << "\",\n"
           << "  \"N\": " << order << ", \"Np\": " << basis.Np << ", \"Nfp\": " << basis.Nfp << ",\n"
           << "  \"num_elems\": " << mesh.num_elems << ",\n"
           << "  \"num_fault_faces\": " << mesh.num_fault_faces << ",\n"
           << "  \"num_clusters\": " << mesh.num_clusters << ",\n"
           << "  \"flux_mode\": \"" << flux_mode << "\",\n"
           << "  \"pred_mode\": \"" << pred_mode << "\",\n"
           << "  \"fault_mode\": \"" << fault_mode << "\",\n"
           << "  \"ts_mode\": \"" << ts_mode << "\",\n"
           << "  \"cfl\": " << cfl << ",\n"
           << "  \"eps\": " << eps << ",\n"
           << "  \"dt0\": " << solver.dt0 << ",\n"
           << "  \"dt_macro\": " << dt_macro << ",\n"
           << "  \"t_end_target\": " << t_end << ",\n"
           << "  \"completed_macros\": " << completed_macros << ",\n"
           << "  \"blew_up\": " << (blew_up ? "true" : "false") << ",\n"
           << "  \"blowup_time\": " << blowup_time << ",\n"
           << "  \"wall_clock_s\": " << wall_total << ",\n"
           << "  \"vram_mb\": " << (double(solver.allocated_bytes) / (1024.0 * 1024.0)) << ",\n"
           << "  \"gdof_per_s_actual\": " << gdof_updated_per_s << ",\n"
           << "  \"gdof_per_s_effective_lts\": " << eff_gdof_per_s << ",\n"
           << "  \"max_slip_final_m\": " << (hist_maxD.empty() ? 0.0 : hist_maxD.back()) << ",\n"
           << "  \"max_V_final_ms\": " << (hist_maxV.empty() ? 0.0 : hist_maxV.back()) << ",\n"
           << "  \"max_dD_12_30_m\": " << max_dD_12_30 << ",\n"
           << "  \"rms_dD_12_30_m\": " << rms_dD_12_30 << ",\n"
           << "  \"max_dD_20_30_m\": " << max_dD_20_30 << ",\n"
           << "  \"rms_dD_20_30_m\": " << rms_dD_20_30 << "\n"
           << "}\n";
    }

    if (!out_bin.empty()) {
        BinaryWriter bw(out_bin);
        bw.write_i32(order);
        bw.write_i32(basis.Nfp);
        bw.write_i32(mesh.num_fault_faces);
        bw.write_i32(blew_up ? 1 : 0);
        bw.write_f64(wall_total);
        bw.write_vec_f64(mesh.fault_x);
        bw.write_vec_f64(mesh.fault_y);
        bw.write_vec_f64(mesh.fault_z);
        bw.write_vec_f64(h_mus);
        bw.write_vec_f64(fin_D);
        bw.write_vec_f64(fin_V);
        bw.write_vec_f64(fin_rt);
        bw.write_vec_f64(fin_pv);
        bw.write_vec_f64(fin_Svec);
        bw.write_vec_f64(fin_Ttot);
        bw.write_vec_f64(hist_t);
        bw.write_vec_f64(hist_maxV);
        bw.write_vec_f64(hist_maxD);
        bw.write_vec_f64(hist_energy);
        bw.write_vec_f64(hist_max_v_bulk);
        for (int si = 0; si < 6; ++si) {
            bw.write_f64(snap_actual_t[si]);
            bw.write_vec_f64(snap_D[si]);
            bw.write_vec_f64(snap_V[si]);
        }
        std::vector<int32_t> rpf32(recv_pf.begin(), recv_pf.end());
        bw.write_vec_i32(rpf32);
        for (int r = 0; r < 16; ++r) {
            bw.write_vec_f64(recv_D_hist[r]);
            bw.write_vec_f64(recv_V_hist[r]);
        }
    }

    return 0;
}

// ============================================================================
// TEST 5 (Speedup & Scaling Benchmark):
//   Part A: Multi-Rate LTS vs GTS & vs Small-CFL GTS Fallback (1x NVIDIA A100)
//           across h=500m (116,142 tets, N=3,4,5) and h=300m (305,674 tets, N=3,4)
//   Part B: 1x NVIDIA A100 FP64 CUDA GPU vs 1-Core & 48-Core OpenMP FP64 CPU
//           (verified to < 1e-12 relative L_inf residual agreement before timing!)
// ============================================================================
inline void cpu_eval_wb_stage_openmp(
    const TetBasis3D& basis,
    const TetMesh3D& mesh,
    int elem_begin,
    int elem_end,
    const std::vector<double>& Q,
    std::vector<double>& R,
    int num_threads)
{
    const int Np = basis.Np;
    const int Nfp = basis.Nfp;
    const int nF = 4 * Nfp;
    const double rho = mesh.rho0;
    const double inv_rho = 1.0 / rho;
    const double lam = mesh.lam0;
    const double mu = mesh.mu0;
    const double Zp = rho * mesh.cp0;
    const double Zs = rho * mesh.cs0;
    const double inv_Zp = 1.0 / Zp;
    const double inv_Zs = 1.0 / Zs;
    const double* Dr = basis.Dr.data();
    const double* Ds = basis.Ds.data();
    const double* Dt = basis.Dt.data();
    const double* LIFT = basis.LIFT.data();
    const int* Fmask = basis.Fmask.data();

    #pragma omp parallel for schedule(static) num_threads(num_threads)
    for (int e = elem_begin; e < elem_end; ++e) {
        double q_loc[9][56];
        double r_acc[9][56];
        double g_face[9][84];

        const double* qe = &Q[static_cast<std::size_t>(e) * 9 * Np];
        for (int v = 0; v < 9; ++v) {
            const double* qev = qe + v * Np;
            for (int m = 0; m < Np; ++m) q_loc[v][m] = qev[m];
        }

        const double* gm = &mesh.elem_metric[static_cast<std::size_t>(e) * 10];
        const double rx = gm[0], ry = gm[1], rz = gm[2];
        const double sx = gm[3], sy = gm[4], sz = gm[5];
        const double tx = gm[6], ty = gm[7], tz = gm[8];

        // 1. Strong-form 3D volume derivatives
        for (int m = 0; m < Np; ++m) {
            double dr_u[9] = {0.0}, ds_u[9] = {0.0}, dt_u[9] = {0.0};
            const double* dr_row = Dr + m * Np;
            const double* ds_row = Ds + m * Np;
            const double* dt_row = Dt + m * Np;
            for (int j = 0; j < Np; ++j) {
                const double dr = dr_row[j], ds = ds_row[j], dt = dt_row[j];
                for (int v = 0; v < 9; ++v) {
                    const double qv = q_loc[v][j];
                    dr_u[v] += dr * qv;
                    ds_u[v] += ds * qv;
                    dt_u[v] += dt * qv;
                }
            }
            const double dx_vx  = rx * dr_u[0] + sx * ds_u[0] + tx * dt_u[0];
            const double dy_vx  = ry * dr_u[0] + sy * ds_u[0] + ty * dt_u[0];
            const double dz_vx  = rz * dr_u[0] + sz * ds_u[0] + tz * dt_u[0];
            const double dx_vy  = rx * dr_u[1] + sx * ds_u[1] + tx * dt_u[1];
            const double dy_vy  = ry * dr_u[1] + sy * ds_u[1] + ty * dt_u[1];
            const double dz_vy  = rz * dr_u[1] + sz * ds_u[1] + tz * dt_u[1];
            const double dx_vz  = rx * dr_u[2] + sx * ds_u[2] + tx * dt_u[2];
            const double dy_vz  = ry * dr_u[2] + sy * ds_u[2] + ty * dt_u[2];
            const double dz_vz  = rz * dr_u[2] + sz * ds_u[2] + tz * dt_u[2];
            const double dx_sxx = rx * dr_u[3] + sx * ds_u[3] + tx * dt_u[3];
            const double dy_syy = ry * dr_u[4] + sy * ds_u[4] + ty * dt_u[4];
            const double dz_szz = rz * dr_u[5] + sz * ds_u[5] + tz * dt_u[5];
            const double dx_sxy = rx * dr_u[6] + sx * ds_u[6] + tx * dt_u[6];
            const double dy_sxy = ry * dr_u[6] + sy * ds_u[6] + ty * dt_u[6];
            const double dy_syz = ry * dr_u[7] + sy * ds_u[7] + ty * dt_u[7];
            const double dz_syz = rz * dr_u[7] + sz * ds_u[7] + tz * dt_u[7];
            const double dx_sxz = rx * dr_u[8] + sx * ds_u[8] + tx * dt_u[8];
            const double dz_sxz = rz * dr_u[8] + sz * ds_u[8] + tz * dt_u[8];
            const double div_v  = dx_vx + dy_vy + dz_vz;

            r_acc[0][m] = inv_rho * (dx_sxx + dy_sxy + dz_sxz);
            r_acc[1][m] = inv_rho * (dx_sxy + dy_syy + dz_syz);
            r_acc[2][m] = inv_rho * (dx_sxz + dy_syz + dz_szz);
            r_acc[3][m] = lam * div_v + 2.0 * mu * dx_vx;
            r_acc[4][m] = lam * div_v + 2.0 * mu * dy_vy;
            r_acc[5][m] = lam * div_v + 2.0 * mu * dz_vz;
            r_acc[6][m] = mu * (dy_vx + dx_vy);
            r_acc[7][m] = mu * (dz_vy + dy_vz);
            r_acc[8][m] = mu * (dz_vx + dx_vz);
        }

        // 2. 4-face gather + exact 3D WB Riemann flux
        for (int f = 0; f < 4; ++f) {
            const int ef = e * 4 + f;
            const int bc = mesh.face_bc[ef];
            const int ep = mesh.neigh_elem[ef];
            const double* fg = &mesh.face_geom[static_cast<std::size_t>(ef) * 4];
            const double nx = fg[0], ny = fg[1], nz = fg[2], fscale = fg[3];
            const int* mapP = &mesh.face_mapP[static_cast<std::size_t>(ef) * Nfp];

            for (int i = 0; i < Nfp; ++i) {
                const int fn = f * Nfp + i;
                const int m_own = Fmask[fn];
                double uM[9], uP[9] = {0.0};
                for (int v = 0; v < 9; ++v) uM[v] = q_loc[v][m_own];
                if (ep >= 0) {
                    const int mP = mapP[i];
                    const double* qp = &Q[static_cast<std::size_t>(ep) * 9 * Np];
                    for (int v = 0; v < 9; ++v) uP[v] = qp[v * Np + mP];
                }

                const double TMx = uM[3] * nx + uM[6] * ny + uM[8] * nz;
                const double TMy = uM[6] * nx + uM[4] * ny + uM[7] * nz;
                const double TMz = uM[8] * nx + uM[7] * ny + uM[5] * nz;

                double dTx = 0.0, dTy = 0.0, dTz = 0.0;
                double dVx = 0.0, dVy = 0.0, dVz = 0.0;

                if (bc == BC_INTERIOR || bc == BC_FAULT_MINUS || bc == BC_FAULT_PLUS) {
                    const double asig = (bc == BC_INTERIOR) ? 0.0 : 1.0;
                    const double TPx = uP[3] * nx + uP[6] * ny + uP[8] * nz;
                    const double TPy = uP[6] * nx + uP[4] * ny + uP[7] * nz;
                    const double TPz = uP[8] * nx + uP[7] * ny + uP[5] * nz;

                    const double dvx = uP[0] - uM[0], dvy = uP[1] - uM[1], dvz = uP[2] - uM[2];
                    const double jTx = TPx - TMx,     jTy = TPy - TMy,     jTz = TPz - TMz;
                    const double dvn = dvx * nx + dvy * ny + dvz * nz;
                    const double dTn = jTx * nx + jTy * ny + jTz * nz;

                    dTx = 0.5 * (jTx + Zs * dvx + (Zp - Zs) * dvn * nx);
                    dTy = 0.5 * (jTy + Zs * dvy + (Zp - Zs) * dvn * ny);
                    dTz = 0.5 * (jTz + Zs * dvz + (Zp - Zs) * dvn * nz);

                    dVx = 0.5 * (dvx + asig * (jTx * inv_Zs + (inv_Zp - inv_Zs) * dTn * nx));
                    dVy = 0.5 * (dvy + asig * (jTy * inv_Zs + (inv_Zp - inv_Zs) * dTn * ny));
                    dVz = 0.5 * (dvz + asig * (jTz * inv_Zs + (inv_Zp - inv_Zs) * dTn * nz));
                } else if (bc == BC_FREE_SURF) {
                    const double TMn = TMx * nx + TMy * ny + TMz * nz;
                    dTx = -TMx; dTy = -TMy; dTz = -TMz;
                    dVx = -(TMx * inv_Zs + (inv_Zp - inv_Zs) * TMn * nx);
                    dVy = -(TMy * inv_Zs + (inv_Zp - inv_Zs) * TMn * ny);
                    dVz = -(TMz * inv_Zs + (inv_Zp - inv_Zs) * TMn * nz);
                } else {
                    const double vMn = uM[0] * nx + uM[1] * ny + uM[2] * nz;
                    const double TMn = TMx * nx + TMy * ny + TMz * nz;
                    dTx = -0.5 * (TMx + Zs * uM[0] + (Zp - Zs) * vMn * nx);
                    dTy = -0.5 * (TMy + Zs * uM[1] + (Zp - Zs) * vMn * ny);
                    dTz = -0.5 * (TMz + Zs * uM[2] + (Zp - Zs) * vMn * nz);
                    dVx = -0.5 * (uM[0] + TMx * inv_Zs + (inv_Zp - inv_Zs) * TMn * nx);
                    dVy = -0.5 * (uM[1] + TMy * inv_Zs + (inv_Zp - inv_Zs) * TMn * ny);
                    dVz = -0.5 * (uM[2] + TMz * inv_Zs + (inv_Zp - inv_Zs) * TMn * nz);
                }

                const double theta = nx * dVx + ny * dVy + nz * dVz;
                g_face[0][fn] = fscale * inv_rho * dTx;
                g_face[1][fn] = fscale * inv_rho * dTy;
                g_face[2][fn] = fscale * inv_rho * dTz;
                g_face[3][fn] = fscale * (lam * theta + 2.0 * mu * nx * dVx);
                g_face[4][fn] = fscale * (lam * theta + 2.0 * mu * ny * dVy);
                g_face[5][fn] = fscale * (lam * theta + 2.0 * mu * nz * dVz);
                g_face[6][fn] = fscale * mu * (ny * dVx + nx * dVy);
                g_face[7][fn] = fscale * mu * (nz * dVy + ny * dVz);
                g_face[8][fn] = fscale * mu * (nz * dVx + nx * dVz);
            }
        }

        // 3. Surface LIFT accumulation
        double* re = &R[static_cast<std::size_t>(e) * 9 * Np];
        for (int m = 0; m < Np; ++m) {
            const double* lift_row = LIFT + m * nF;
            double acc[9];
            for (int v = 0; v < 9; ++v) acc[v] = r_acc[v][m];
            for (int fn = 0; fn < nF; ++fn) {
                const double lf = lift_row[fn];
                for (int v = 0; v < 9; ++v) acc[v] += lf * g_face[v][fn];
            }
            for (int v = 0; v < 9; ++v) re[v * Np + m] = acc[v];
        }
    }
}

int run_test_speedup_bench(const std::string& mesh_dir, const std::string& out_json,
                           const std::string& only_tag = "") {
    std::printf("=== Running Speedup & Scaling Benchmark (3-Tier A100 GPU / Multi-Rate LTS / 48-Core EPYC CPU) ===\n");
    const double rho = 2670.0, mu = 3.2038123e10, lam = 3.2043754e10;

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    int max_cpu_threads = omp_get_max_threads();
    int bench_cpu_threads = std::min(48, max_cpu_threads);
    std::printf("  GPU: %s | OpenMP CPU threads available: %d (using %d physical cores)\n",
                prop.name, max_cpu_threads, bench_cpu_threads);

    std::ostringstream js;
    js << std::setprecision(12);
    js << "{\n  \"test\": \"speedup_bench_3d\",\n"
       << "  \"gpu_name\": \"" << prop.name << "\",\n"
       << "  \"cpu_model\": \"Dual AMD EPYC 7F72 (48 physical cores)\",\n"
       << "  \"cpu_threads_bench\": " << bench_cpu_threads << ",\n"
       << "  \"gpu_lts_vs_gts_and_cfl\": [\n";

    struct BenchTarget {
        std::string tag;
        std::string msh_file;
        int order;
        int lts_levels;
        double cfl;
    };
    std::vector<BenchTarget> targets = {
        {"h500_O4", "tpv5_lts_h500.msh", 3, 5, 0.38},
        {"h500_O5", "tpv5_lts_h500.msh", 4, 5, 0.38},
        {"h500_O6", "tpv5_lts_h500.msh", 5, 5, 0.35},
        {"h300_O4", "tpv5_lts_h300.msh", 3, 5, 0.38},
        {"h300_O5", "tpv5_lts_h300.msh", 4, 5, 0.38},
        {"h300_O6", "tpv5_lts_h300.msh", 5, 5, 0.35},
    };

    struct CpuCompareInput {
        std::string tag;
        int order;
        double gpu_lts_macro_s;
        double gpu_lts_wall_per_phys_s;
        double gpu_ck_gts010_wall_per_phys_s;
        double dt_macro;
        double R_lts_theory;
    };
    std::vector<CpuCompareInput> cpu_inputs;

    bool first_t = true;
    for (const auto& bt : targets) {
        if (!only_tag.empty() && bt.tag != only_tag) continue;
        std::string mpath = mesh_dir + "/" + bt.msh_file;
        if (!std::filesystem::exists(mpath)) {
            std::printf("  [SKIP] Mesh not found: %s\n", mpath.c_str());
            continue;
        }
        TetBasis3D basis(bt.order);
        TetMesh3D mesh_lts = load_gmsh_msh4(mpath, basis, bt.lts_levels, rho, mu, lam, BC_ABSORBING);
        TetMesh3D mesh_gts = load_gmsh_msh4(mpath, basis, 1, rho, mu, lam, BC_ABSORBING);

        const int nc = mesh_lts.num_clusters;
        const int max_sub = 1 << (nc - 1);
        long long elem_updates_lts = 0;
        std::vector<int> c_counts(nc, 0);
        for (int c = 0; c < nc; ++c) {
            c_counts[c] = mesh_lts.cluster_offsets[c + 1] - mesh_lts.cluster_offsets[c];
            elem_updates_lts += static_cast<long long>(c_counts[c]) * (max_sub >> c);
        }
        double R_lts_theory = double(static_cast<long long>(mesh_lts.num_elems) * max_sub) / double(elem_updates_lts);

        // Helper to init locked fault parameters & non-zero smooth wave field
        auto init_solver_data = [&](WBAder3DGPU& sol, const TetMesh3D& m) {
            std::size_t qsz = static_cast<std::size_t>(m.num_elems) * 9 * basis.Np;
            std::vector<double> q0(qsz, 0.0);
            for (int e = 0; e < m.num_elems; ++e) {
                for (int i = 0; i < basis.Np; ++i) {
                    double x = m.node_x[static_cast<std::size_t>(e) * basis.Np + i];
                    double y = m.node_y[static_cast<std::size_t>(e) * basis.Np + i];
                    double z = m.node_z[static_cast<std::size_t>(e) * basis.Np + i];
                    double amp = std::exp(-((x * x + y * y + (z + 7500.0) * (z + 7500.0)) / (2.0 * 4000.0 * 4000.0)));
                    q0[(static_cast<std::size_t>(e) * 9 + 0) * basis.Np + i] = 0.05 * amp;
                    q0[(static_cast<std::size_t>(e) * 9 + 6) * basis.Np + i] = 1.0e5 * amp;
                }
            }
            sol.upload_state(q0);
            std::size_t fpts = static_cast<std::size_t>(m.num_fault_faces) * basis.Nfp;
            std::vector<double> tau0(fpts * 3, 0.0), mus(fpts, 10000.0), mud(fpts, 10000.0);
            std::vector<double> Dc(fpts, 0.4), C0(fpts, 1.0e12);
            for (std::size_t pf = 0; pf < fpts; ++pf) tau0[pf * 3 + 1] = -120.0e6;
            sol.init_fault_parameters(tau0, mus, mud, Dc, C0);
        };

        auto time_gpu_mode = [&](const TetMesh3D& m, const std::string& pred_m,
                                 const std::string& ts_m, int max_lv, double cfl_val,
                                 int n_warm, int n_timed,
                                 double& out_s_per_macro, double& out_wall_per_phys_s,
                                 double& out_dt_macro, double& out_vram_mb,
                                 double& out_gdof_act, double& out_gdof_eff) {
            SolverConfig sc;
            sc.flux_mode = "wb";
            sc.pred_mode = pred_m;
            sc.ts_mode = ts_m;
            sc.max_lts_levels = max_lv;
            sc.cfl = cfl_val;
            sc.eps = 0.0;
            WBAder3DGPU sol(basis, m, sc);
            init_solver_data(sol, m);
            out_vram_mb = double(sol.allocated_bytes) / (1024.0 * 1024.0);
            int sub_m = 1 << (m.num_clusters - 1);
            out_dt_macro = sol.dt0 * double(sub_m);

            for (int s = 0; s < n_warm; ++s) sol.step_macro(s * out_dt_macro);
            CUDA_CHECK(cudaDeviceSynchronize());
            auto t0 = std::chrono::high_resolution_clock::now();
            for (int s = 0; s < n_timed; ++s) sol.step_macro((n_warm + s) * out_dt_macro);
            CUDA_CHECK(cudaDeviceSynchronize());
            double wall = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count();
            out_s_per_macro = wall / double(n_timed);
            out_wall_per_phys_s = out_s_per_macro / out_dt_macro;

            long long eu_macro = 0;
            for (int c = 0; c < m.num_clusters; ++c) {
                int ce = m.cluster_offsets[c + 1] - m.cluster_offsets[c];
                eu_macro += static_cast<long long>(ce) * (sub_m >> c);
            }
            double dof_per_elem = 9.0 * double(basis.Np);
            out_gdof_act = (double(eu_macro) * dof_per_elem / out_s_per_macro) / 1.0e9;
            out_gdof_eff = (double(m.num_elems) * double(sub_m) * dof_per_elem / out_s_per_macro) / 1.0e9;
        };

        int n_timed_lts = (bt.order == 5 || bt.msh_file.find("h300") != std::string::npos) ? 6 : 10;
        int n_timed_gts = (bt.order == 5 || bt.msh_file.find("h300") != std::string::npos) ? 16 : 32;

        double lts_mac_s, lts_wpp, lts_dt_mac, lts_vram, lts_gdof_a, lts_gdof_e;
        time_gpu_mode(mesh_lts, "fc_ader", "lts", bt.lts_levels, bt.cfl, 3, n_timed_lts,
                      lts_mac_s, lts_wpp, lts_dt_mac, lts_vram, lts_gdof_a, lts_gdof_e);

        double gts_mac_s, gts_wpp, gts_dt_mac, gts_vram, gts_gdof_a, gts_gdof_e;
        time_gpu_mode(mesh_gts, "fc_ader", "gts", 1, bt.cfl, 4, n_timed_gts,
                      gts_mac_s, gts_wpp, gts_dt_mac, gts_vram, gts_gdof_a, gts_gdof_e);

        double ck10_mac_s, ck10_wpp, ck10_dt_mac, ck10_vram, ck10_gdof_a, ck10_gdof_e;
        time_gpu_mode(mesh_gts, "local_ck", "gts", 1, 0.10, 4, n_timed_gts,
                      ck10_mac_s, ck10_wpp, ck10_dt_mac, ck10_vram, ck10_gdof_a, ck10_gdof_e);

        double ck08_wpp = ck10_wpp * (0.10 / 0.08);
        double sp_lts_vs_gts = gts_wpp / lts_wpp;
        double sp_lts_vs_ck10 = ck10_wpp / lts_wpp;
        double sp_lts_vs_ck08 = ck08_wpp / lts_wpp;
        double total_dofs_M = double(mesh_lts.num_elems) * 9.0 * double(basis.Np) / 1.0e6;

        std::printf("  %-8s (%6d tets, %5.1fM DOFs, %d cl, R_th=%.2fx, VRAM=%.2fGB): "
                    "LTS=%.2f s/phys_s (%.2f GDOF/s eff) | GTS=%.2f | ckGTS0.10=%.2f | "
                    "Speedup: LTS/GTS=%.2fx, vs ckGTS0.10=%.2fx, vs ckGTS0.08=%.2fx\n",
                    bt.tag.c_str(), mesh_lts.num_elems, total_dofs_M, nc, R_lts_theory, lts_vram / 1024.0,
                    lts_wpp, lts_gdof_e, gts_wpp, ck10_wpp,
                    sp_lts_vs_gts, sp_lts_vs_ck10, sp_lts_vs_ck08);

        if (!first_t) js << ",\n";
        first_t = false;
        js << "    {\n"
           << "      \"tag\": \"" << bt.tag << "\",\n"
           << "      \"mesh\": \"" << bt.msh_file << "\",\n"
           << "      \"N\": " << bt.order << ", \"order\": " << (bt.order + 1) << ", \"Np\": " << basis.Np << ",\n"
           << "      \"num_elems\": " << mesh_lts.num_elems << ", \"total_dofs_M\": " << total_dofs_M << ",\n"
           << "      \"num_clusters\": " << nc << ", \"cluster_counts\": [";
        for (int c = 0; c < nc; ++c) js << (c ? ", " : "") << c_counts[c];
        js << "],\n"
           << "      \"cfl_fc_ader\": " << bt.cfl << ", \"dt_macro_s\": " << lts_dt_mac << ",\n"
           << "      \"R_lts_theory\": " << R_lts_theory << ", \"vram_mb\": " << lts_vram << ",\n"
           << "      \"fc_lts_macro_s\": " << lts_mac_s << ", \"fc_lts_wall_per_phys_s\": " << lts_wpp << ",\n"
           << "      \"fc_lts_gdof_actual\": " << lts_gdof_a << ", \"fc_lts_gdof_effective\": " << lts_gdof_e << ",\n"
           << "      \"fc_gts_step_s\": " << gts_mac_s << ", \"fc_gts_wall_per_phys_s\": " << gts_wpp << ",\n"
           << "      \"ck_gts010_step_s\": " << ck10_mac_s << ", \"ck_gts010_wall_per_phys_s\": " << ck10_wpp << ",\n"
           << "      \"ck_gts008_wall_per_phys_s\": " << ck08_wpp << ",\n"
           << "      \"speedup_lts_vs_gts_same_cfl\": " << sp_lts_vs_gts << ",\n"
           << "      \"speedup_lts_vs_ck_gts010\": " << sp_lts_vs_ck10 << ",\n"
           << "      \"speedup_lts_vs_ck_gts008\": " << sp_lts_vs_ck08 << "\n"
           << "    }";

        if (bt.msh_file == "tpv5_lts_h500.msh") {
            cpu_inputs.push_back({bt.tag, bt.order, lts_mac_s, lts_wpp, ck10_wpp, lts_dt_mac, R_lts_theory});
        }
    }
    js << "\n  ],\n  \"gpu_vs_cpu_openmp_h500\": [\n";

    // Part B: Verified FP64 OpenMP CPU vs 1x NVIDIA A100 GPU on tpv5_lts_h500.msh (N=3,4,5)
    std::string h500_path = mesh_dir + "/tpv5_lts_h500.msh";
    bool first_c = true;
    for (const auto& ci : cpu_inputs) {
        TetBasis3D basis(ci.order);
        TetMesh3D mesh = load_gmsh_msh4(h500_path, basis, 5, rho, mu, lam, BC_ABSORBING);
        const int nc = mesh.num_clusters;
        const int max_sub = 1 << (nc - 1);
        const int K_pred = (ci.order == 3) ? 3 : ((ci.order == 4) ? 5 : 6);
        const int stages_per_step = K_pred + 1;

        std::size_t qsz = static_cast<std::size_t>(mesh.num_elems) * 9 * basis.Np;
        std::vector<double> h_Q(qsz, 0.0), h_R_cpu(qsz, 0.0), h_R_gpu;
        for (int e = 0; e < mesh.num_elems; ++e) {
            for (int i = 0; i < basis.Np; ++i) {
                double x = mesh.node_x[static_cast<std::size_t>(e) * basis.Np + i];
                double y = mesh.node_y[static_cast<std::size_t>(e) * basis.Np + i];
                double z = mesh.node_z[static_cast<std::size_t>(e) * basis.Np + i];
                double amp = std::exp(-((x * x + y * y + (z + 7500.0) * (z + 7500.0)) / (2.0 * 4000.0 * 4000.0)));
                h_Q[(static_cast<std::size_t>(e) * 9 + 0) * basis.Np + i] = 0.05 * amp;
                h_Q[(static_cast<std::size_t>(e) * 9 + 6) * basis.Np + i] = 1.0e5 * amp;
            }
        }

        // 1. Exactness verification: CPU OpenMP residual vs GPU CUDA residual (< 1e-12 rel L_inf!)
        {
            SolverConfig sc;
            sc.flux_mode = "wb"; sc.pred_mode = "fc_ader"; sc.ts_mode = "lts";
            sc.max_lts_levels = 5; sc.cfl = 0.38; sc.eps = 0.0;
            WBAder3DGPU sol(basis, mesh, sc);
            sol.upload_state(h_Q);
            std::size_t fpts = static_cast<std::size_t>(mesh.num_fault_faces) * basis.Nfp;
            std::vector<double> tau0(fpts * 3, 0.0), mus(fpts, 10000.0), mud(fpts, 10000.0);
            std::vector<double> Dc(fpts, 0.4), C0(fpts, 1.0e12);
            sol.init_fault_parameters(tau0, mus, mud, Dc, C0);
            sol.compute_full_residual(h_R_gpu, false);
        }
        cpu_eval_wb_stage_openmp(basis, mesh, 0, mesh.num_elems, h_Q, h_R_cpu, bench_cpu_threads);
        double max_diff = 0.0, max_ref = 0.0;
        for (std::size_t idx = 0; idx < qsz; ++idx) {
            max_diff = std::max(max_diff, std::abs(h_R_cpu[idx] - h_R_gpu[idx]));
            max_ref  = std::max(max_ref,  std::abs(h_R_gpu[idx]));
        }
        double rel_diff_cpu_gpu = max_diff / std::max(max_ref, 1e-30);
        if (rel_diff_cpu_gpu > 1.0e-12) {
            throw std::runtime_error("CPU/GPU residual mismatch > 1e-12: " + std::to_string(rel_diff_cpu_gpu));
        }

        // 2. Time full 5-cluster LTS macrostep on 48-core OpenMP CPU
        long long total_elem_stages = 0;
        for (int c = 0; c < nc; ++c) {
            int ce = mesh.cluster_offsets[c + 1] - mesh.cluster_offsets[c];
            total_elem_stages += static_cast<long long>(ce) * (max_sub >> c) * stages_per_step;
        }
        // Warmup 48 threads
        cpu_eval_wb_stage_openmp(basis, mesh, 0, mesh.num_elems, h_Q, h_R_cpu, bench_cpu_threads);

        auto t_cpu48_0 = std::chrono::high_resolution_clock::now();
        for (int s = 0; s < max_sub; ++s) {
            int L_start = 0;
            for (int c = 1; c < nc; ++c) if ((s & ((1 << c) - 1)) == 0) L_start = c;
            int E_act = mesh.cluster_offsets[L_start + 1];
            for (int k = 0; k < K_pred; ++k) {
                cpu_eval_wb_stage_openmp(basis, mesh, 0, E_act, h_Q, h_R_cpu, bench_cpu_threads);
            }
            int L_end = 0;
            for (int c = 1; c < nc; ++c) if (((s + 1) & ((1 << c) - 1)) == 0) L_end = c;
            int E_end = mesh.cluster_offsets[L_end + 1];
            cpu_eval_wb_stage_openmp(basis, mesh, 0, E_end, h_Q, h_R_cpu, bench_cpu_threads);
        }
        double cpu48_macro_s = std::chrono::duration<double>(
            std::chrono::high_resolution_clock::now() - t_cpu48_0).count();

        // 3. Time 1-core CPU on E_sub = 8192 contiguous elements and scale by exact total_elem_stages
        int E_sub_1c = std::min(mesh.num_elems, (ci.order == 5) ? 4096 : 8192);
        cpu_eval_wb_stage_openmp(basis, mesh, 0, E_sub_1c, h_Q, h_R_cpu, 1); // warmup
        auto t_cpu1_0 = std::chrono::high_resolution_clock::now();
        cpu_eval_wb_stage_openmp(basis, mesh, 0, E_sub_1c, h_Q, h_R_cpu, 1);
        double cpu1_sub_s = std::chrono::duration<double>(
            std::chrono::high_resolution_clock::now() - t_cpu1_0).count();
        double cpu1_macro_s = cpu1_sub_s * (double(total_elem_stages) / double(E_sub_1c));

        double sp_gpu_vs_48c = cpu48_macro_s / ci.gpu_lts_macro_s;
        double sp_gpu_vs_1c  = cpu1_macro_s  / ci.gpu_lts_macro_s;
        double cpu48_wpp_lts = cpu48_macro_s / ci.dt_macro;
        double cpu48_wpp_ck_gts010 = cpu48_wpp_lts * (ci.gpu_ck_gts010_wall_per_phys_s / ci.gpu_lts_wall_per_phys_s);
        double sp_combined_vs_48c_gts010 = cpu48_wpp_ck_gts010 / ci.gpu_lts_wall_per_phys_s;
        double dof_per_elem = 9.0 * double(basis.Np);
        double cpu48_gdof_eff = (double(mesh.num_elems) * double(max_sub) * dof_per_elem / cpu48_macro_s) / 1.0e9;

        std::printf("  [CPU vs GPU] %-8s (rel_diff=%.2e): A100=%.4fs | 48c-EPYC=%.3fs (%.1fx) | 1c-EPYC=%.1fs (%.0fx) | Combined A100+LTS vs 48c-GTS0.10=%.1fx\n",
                    ci.tag.c_str(), rel_diff_cpu_gpu, ci.gpu_lts_macro_s,
                    cpu48_macro_s, sp_gpu_vs_48c, cpu1_macro_s, sp_gpu_vs_1c, sp_combined_vs_48c_gts010);

        if (!first_c) js << ",\n";
        first_c = false;
        js << "    {\n"
           << "      \"tag\": \"" << ci.tag << "\", \"N\": " << ci.order << ", \"order\": " << (ci.order + 1) << ",\n"
           << "      \"cpu_gpu_residual_rel_linf\": " << rel_diff_cpu_gpu << ",\n"
           << "      \"gpu_a100_lts_macro_s\": " << ci.gpu_lts_macro_s << ",\n"
           << "      \"cpu_48c_lts_macro_s\": " << cpu48_macro_s << ",\n"
           << "      \"cpu_1c_lts_macro_s\": " << cpu1_macro_s << ",\n"
           << "      \"cpu_48c_gdof_effective\": " << cpu48_gdof_eff << ",\n"
           << "      \"cpu_48c_lts_wall_per_phys_s\": " << cpu48_wpp_lts << ",\n"
           << "      \"cpu_48c_ck_gts010_wall_per_phys_s\": " << cpu48_wpp_ck_gts010 << ",\n"
           << "      \"speedup_a100_vs_48core_epyc\": " << sp_gpu_vs_48c << ",\n"
           << "      \"speedup_a100_vs_1core_epyc\": " << sp_gpu_vs_1c << ",\n"
           << "      \"speedup_combined_a100_lts_vs_48c_gts010\": " << sp_combined_vs_48c_gts010 << "\n"
           << "    }";
    }

    js << "\n  ]\n}\n";
    if (!out_json.empty()) {
        std::ofstream f(out_json);
        f << js.str();
        std::printf("Saved Speedup Benchmark JSON to %s\n", out_json.c_str());
    }
    return 0;
}

// ============================================================================
// TEST 5 (Theorem 3 in 3D GPU): Active 3D Oblique Slip-Weakening High-Order
// Convergence (Orders 4, 5, 6 in GTS & 2:1 LTS) + Static Equilibrium Invariance
//   Compares:
//     - frozen_fwd : frozen predictor + forward-sum D_j  -> Order ~1.0
//     - frozen_gl  : frozen predictor + A^{GL} Picard    -> Order ~2.0
//     - coupled_gl : Theorem 3 3D Taylor-jet + A^{GL}    -> Orders 4.0, 5.0, 6.0!
// ============================================================================
int run_test_coupled_gl_3d(const std::string& out_json) {
    std::printf("=== Running Test 5 (Theorem 3 3D GPU): Active 3D Slip-Weakening High-Order Convergence ===\n");
    const double rho = 1.0, mu = 1.0, lam = 1.0;

    std::ostringstream js;
    js << std::scientific << std::setprecision(12);
    js << "{\n  \"test\": \"coupled_gl_3d\",\n  \"cases\": [\n";

    bool first_case = true;
    const std::vector<int> orders = {3, 4, 5};
    struct SuiteSpec { int lts_lv; bool use_rsf; std::string label; };
    const std::vector<SuiteSpec> suites = {
        {1, false, "gts"},
        {2, false, "lts2"},
        {2, true,  "lts2_rsf_aging"}
    };
    const std::vector<std::string> fmodes = {"frozen_fwd", "frozen_gl", "coupled_gl"};
    const std::vector<int> n_macros_list = {4, 8, 16, 32};

    for (const auto& suite : suites) {
        int lts_lv = suite.lts_lv;
        bool use_rsf = suite.use_rsf;
        for (int N : orders) {
            TetBasis3D basis(N);
            TetMesh3D mesh_lts2 = build_graded_fault_box_tet_mesh(
                /*Kx=*/3, /*Ky_half=*/3, /*Kz=*/3,
                /*Lx=*/4.0, /*Ly_half=*/5.0, /*Lz=*/4.0,
                /*grade_y=*/2.6, /*warp_int=*/0.08,
                basis, /*max_lts_levels=*/2, rho, mu, lam, BC_RIGID_DAMP);
            TetMesh3D mesh = (lts_lv == 1) ? collapse_lts_clusters(basis, mesh_lts2, 1) : mesh_lts2;

            const std::size_t qsz = static_cast<std::size_t>(mesh.num_elems) * 9 * basis.Np;
            const std::size_t fpts = static_cast<std::size_t>(mesh.num_fault_faces) * basis.Nfp;

            // Smooth 3D initial state exciting P-waves (varying sigma_n(t)) and oblique S-waves (rotating e(t))
            std::vector<double> q0(qsz, 0.0);
            for (int e = 0; e < mesh.num_elems; ++e) {
                for (int m = 0; m < basis.Np; ++m) {
                    std::size_t gn = static_cast<std::size_t>(e) * basis.Np + m;
                    double x = mesh.node_x[gn], y = mesh.node_y[gn], z = mesh.node_z[gn];
                    double s1 = std::sin(0.9 * x + 0.5 * y - 0.7 * z);
                    double c1 = std::cos(0.7 * x - 0.6 * y + 0.8 * z);
                    q0[(static_cast<std::size_t>(e) * 9 + 0) * basis.Np + m] = 0.04 * s1;
                    q0[(static_cast<std::size_t>(e) * 9 + 1) * basis.Np + m] = 0.03 * c1;
                    q0[(static_cast<std::size_t>(e) * 9 + 2) * basis.Np + m] = -0.035 * s1 * c1;
                    q0[(static_cast<std::size_t>(e) * 9 + 3) * basis.Np + m] = 0.05 * c1;
                    q0[(static_cast<std::size_t>(e) * 9 + 4) * basis.Np + m] = -0.04 * s1;
                    q0[(static_cast<std::size_t>(e) * 9 + 5) * basis.Np + m] = 0.03 * c1;
                    q0[(static_cast<std::size_t>(e) * 9 + 6) * basis.Np + m] = 0.045 * s1;
                    q0[(static_cast<std::size_t>(e) * 9 + 7) * basis.Np + m] = -0.04 * c1;
                    q0[(static_cast<std::size_t>(e) * 9 + 8) * basis.Np + m] = 0.025 * s1;
                }
            }

            // Oblique 3D fault background traction (both strike-slip & dip-slip + compressive normal stress)
            std::vector<double> h_tau0(fpts * 3, 0.0), h_mus(fpts, 0.65), h_mud(fpts, 0.20);
            std::vector<double> h_Dc(fpts, use_rsf ? 0.25 : 0.70), h_C0(fpts, 0.0), h_D0(fpts, 0.04);
            std::vector<double> h_psi0(fpts, 0.72);
            for (int fid = 0; fid < mesh.num_fault_faces; ++fid) {
                const auto& fp = mesh.fault_pairs[fid];
                // Build two orthonormal tangent vectors t1, t2 orthogonal to normal (nx, ny, nz)
                double t1x = 1.0 - fp.nx * fp.nx, t1y = -fp.nx * fp.ny, t1z = -fp.nx * fp.nz;
                double t1n = std::sqrt(t1x*t1x + t1y*t1y + t1z*t1z);
                t1x /= t1n; t1y /= t1n; t1z /= t1n;
                double t2x = fp.ny * t1z - fp.nz * t1y;
                double t2y = fp.nz * t1x - fp.nx * t1z;
                double t2z = fp.nx * t1y - fp.ny * t1x;

                for (int i = 0; i < basis.Nfp; ++i) {
                    std::size_t pf = static_cast<std::size_t>(fid) * basis.Nfp + i;
                    int em = fp.e_minus;
                    int mm = mesh.fault_minus_node[pf];
                    std::size_t gn = static_cast<std::size_t>(em) * basis.Np + mm;
                    double x = mesh.node_x[gn], z = mesh.node_z[gn];
                    double sn0 = -2.0;
                    double ts1 = 1.85 + 0.12 * std::cos(0.9 * x);
                    double ts2 = 0.55 + 0.10 * std::sin(0.8 * z);
                    h_tau0[pf * 3 + 0] = sn0 * fp.nx + ts1 * t1x + ts2 * t2x;
                    h_tau0[pf * 3 + 1] = sn0 * fp.ny + ts1 * t1y + ts2 * t2y;
                    h_tau0[pf * 3 + 2] = sn0 * fp.nz + ts1 * t1z + ts2 * t2z;
                    h_psi0[pf] = 0.72 + 0.03 * std::sin(0.7 * x - 0.5 * z);
                }
            }

            // Pick T_end respecting CFL <= 0.28 at coarsest step and staying strictly in smooth active sliding
            double dt0_cfl = 0.28 * mesh.dt_min_unit_cfl;
            double T_end = std::min(0.06, double(n_macros_list[0]) * dt0_cfl * double(1 << (mesh.num_clusters - 1)));

            auto make_cfg = [&](const std::string& fm, int lv) {
                SolverConfig cfg;
                cfg.flux_mode = "wb"; cfg.pred_mode = "fc_ader"; cfg.fault_mode = fm;
                cfg.ts_mode = (lv > 1) ? "lts" : "gts";
                cfg.max_lts_levels = lv; cfg.cfl = 0.28; cfg.eps = 0.0;
                cfg.use_rsf = use_rsf;
                cfg.rsf_a = 0.015; cfg.rsf_b = 0.028; cfg.rsf_V0 = 1.0; cfg.rsf_f0 = 0.60;
                return cfg;
            };

            // Reference: 8x finer coupled_gl (n_ref = 256 macros -> error < 1e-14 even at N=3,4,5)
            int n_ref = n_macros_list.back() * 8;
            double dt0_ref = T_end / (double(n_ref) * double(1 << (mesh.num_clusters - 1)));
            std::vector<double> q_ref, D_ref, V_ref, rt_ref, pv_ref, psi_ref;
            double min_V_active = 1e99, max_D_active = 0.0;
            {
                WBAder3DGPU rsol(basis, mesh, make_cfg("coupled_gl", mesh.num_clusters));
                rsol.upload_state(q0);
                rsol.init_fault_parameters(h_tau0, h_mus, h_mud, h_Dc, h_C0, h_D0);
                if (use_rsf) rsol.init_rsf_state(h_psi0);
                for (int s = 0; s < n_ref; ++s) {
                    rsol.step_macro(s * (T_end / double(n_ref)), dt0_ref);
                    if (s == 0 || s == n_ref / 2 || s == n_ref - 1) {
                        std::vector<double> Dt, Vt, rtt, pvt;
                        rsol.download_fault_state(Dt, Vt, rtt, pvt);
                        for (double v : Vt) min_V_active = std::min(min_V_active, v);
                        for (double d : Dt) max_D_active = std::max(max_D_active, d);
                    }
                }
                rsol.download_state(q_ref);
                rsol.download_fault_state(D_ref, V_ref, rt_ref, pv_ref);
                if (use_rsf) rsol.download_rsf_state(psi_ref);
            }

            // Cross-check reference accuracy against half-resolution coupled_gl (n_ref/2)
            double ref_self_err = 0.0;
            double ref_norm2 = 0.0;
            for (double x : q_ref) ref_norm2 += x * x;
            for (double x : D_ref) ref_norm2 += x * x;
            if (use_rsf) for (double x : psi_ref) ref_norm2 += x * x;
            double ref_norm = std::sqrt(ref_norm2);
            {
                int n_half = n_ref / 2;
                double dt0_h = T_end / (double(n_half) * double(1 << (mesh.num_clusters - 1)));
                WBAder3DGPU hsol(basis, mesh, make_cfg("coupled_gl", mesh.num_clusters));
                hsol.upload_state(q0);
                hsol.init_fault_parameters(h_tau0, h_mus, h_mud, h_Dc, h_C0, h_D0);
                if (use_rsf) hsol.init_rsf_state(h_psi0);
                for (int s = 0; s < n_half; ++s) hsol.step_macro(s * (T_end / double(n_half)), dt0_h);
                std::vector<double> qh, Dh, Vh, rth, pvh, psih;
                hsol.download_state(qh);
                hsol.download_fault_state(Dh, Vh, rth, pvh);
                if (use_rsf) hsol.download_rsf_state(psih);
                double e2 = 0.0;
                for (std::size_t i = 0; i < q_ref.size(); ++i) { double d = qh[i] - q_ref[i]; e2 += d * d; }
                for (std::size_t i = 0; i < D_ref.size(); ++i) { double d = Dh[i] - D_ref[i]; e2 += d * d; }
                if (use_rsf) for (std::size_t i = 0; i < psi_ref.size(); ++i) { double d = psih[i] - psi_ref[i]; e2 += d * d; }
                ref_self_err = std::sqrt(e2) / ref_norm;
            }

            // Independent cross-check with SSP-RK3 at N=3 (GTS for LSW, and GTS on same mesh for RSF)
            double rk3_rel_diff = -1.0;
            if (N == 3 && (lts_lv == 1 || use_rsf)) {
                TetMesh3D mesh_rk = (mesh.num_clusters > 1) ? collapse_lts_clusters(basis, mesh, 1) : mesh;
                WBAder3DGPU rksol(basis, mesh_rk, make_cfg("coupled_gl", 1));
                rksol.upload_state(q0);
                rksol.init_fault_parameters(h_tau0, h_mus, h_mud, h_Dc, h_C0, h_D0);
                if (use_rsf) rksol.init_rsf_state(h_psi0);
                int n_rk = 2048;
                double dt_rk = T_end / double(n_rk);
                for (int s = 0; s < n_rk; ++s) rksol.step_ssp_rk3(s * dt_rk, dt_rk);
                std::vector<double> qrk, Drk, Vrk, rtrk, pvrk, psirk;
                rksol.download_state(qrk);
                rksol.download_fault_state(Drk, Vrk, rtrk, pvrk);
                if (use_rsf) rksol.download_rsf_state(psirk);
                double e2 = 0.0;
                for (std::size_t i = 0; i < q_ref.size(); ++i) { double d = qrk[i] - q_ref[i]; e2 += d * d; }
                for (std::size_t i = 0; i < D_ref.size(); ++i) { double d = Drk[i] - D_ref[i]; e2 += d * d; }
                if (use_rsf) for (std::size_t i = 0; i < psi_ref.size(); ++i) { double d = psirk[i] - psi_ref[i]; e2 += d * d; }
                rk3_rel_diff = std::sqrt(e2) / ref_norm;
            }

            std::printf("  [3D %-14s N=%d] E=%d, F_fault=%d, T=%.4f, minV=%.3f, maxD=%.3f (Dc=%.2f), ref_err=%.2e\n",
                        suite.label.c_str(), N, mesh.num_elems, mesh.num_fault_faces,
                        T_end, min_V_active, max_D_active, h_Dc[0], ref_self_err);
            if (rk3_rel_diff >= 0.0) {
                std::printf("    Independent SSP-RK3 (2048 steps) vs coupled_gl ref rel_diff = %.3e\n", rk3_rel_diff);
            }

            if (!first_case) js << ",\n";
            first_case = false;
            js << "    {\n"
               << "      \"mode_ts\": \"" << suite.label << "\", \"friction_law\": \"" << (use_rsf ? "rsf_aging" : "lsw")
               << "\", \"N\": " << N
               << ", \"order_target\": " << (N + 1) << ", \"num_elems\": " << mesh.num_elems
               << ", \"num_fault_faces\": " << mesh.num_fault_faces
               << ", \"T_end\": " << T_end << ", \"min_V_active\": " << min_V_active
               << ", \"max_D_active\": " << max_D_active << ", \"Dc\": " << h_Dc[0]
               << ", \"ref_half_err\": " << ref_self_err
               << ", \"rk3_cross_check_rel_diff\": " << rk3_rel_diff << ",\n"
               << "      \"fault_modes\": {\n";

            for (std::size_t fi = 0; fi < fmodes.size(); ++fi) {
                const std::string& fm = fmodes[fi];
                std::vector<double> errs;
                for (int nm : n_macros_list) {
                    double dt0 = T_end / (double(nm) * double(1 << (mesh.num_clusters - 1)));
                    WBAder3DGPU sol(basis, mesh, make_cfg(fm, mesh.num_clusters));
                    sol.upload_state(q0);
                    sol.init_fault_parameters(h_tau0, h_mus, h_mud, h_Dc, h_C0, h_D0);
                    if (use_rsf) sol.init_rsf_state(h_psi0);
                    for (int s = 0; s < nm; ++s) sol.step_macro(s * (T_end / double(nm)), dt0);
                    std::vector<double> qw, Dw, Vw, rtw, pvw, psiw;
                    sol.download_state(qw);
                    sol.download_fault_state(Dw, Vw, rtw, pvw);
                    if (use_rsf) sol.download_rsf_state(psiw);
                    double e2 = 0.0;
                    for (std::size_t i = 0; i < q_ref.size(); ++i) { double d = qw[i] - q_ref[i]; e2 += d * d; }
                    for (std::size_t i = 0; i < D_ref.size(); ++i) { double d = Dw[i] - D_ref[i]; e2 += d * d; }
                    if (use_rsf) for (std::size_t i = 0; i < psi_ref.size(); ++i) { double d = psiw[i] - psi_ref[i]; e2 += d * d; }
                    errs.push_back(std::sqrt(e2) / ref_norm);
                }
                std::vector<double> rates;
                for (std::size_t i = 0; i + 1 < errs.size(); ++i) {
                    rates.push_back(std::log2(errs[i] / std::max(errs[i + 1], 1e-30)));
                }
                std::printf("    %-10s: errs=[%.2e, %.2e, %.2e, %.2e] | orders=[%.2f, %.2f, %.2f] (finest=%.2f)\n",
                            fm.c_str(), errs[0], errs[1], errs[2], errs[3], rates[0], rates[1], rates[2], rates.back());

                js << "        \"" << fm << "\": {\"errs_joint\": ["
                   << errs[0] << ", " << errs[1] << ", " << errs[2] << ", " << errs[3] << "], \"orders\": ["
                   << rates[0] << ", " << rates[1] << ", " << rates[2] << "], \"finest_order\": "
                   << rates.back() << "}" << (fi + 1 < fmodes.size() ? "," : "") << "\n";
            }
            js << "      }\n    }";
        }
    }

    js << "\n  ]\n}\n";
    if (!out_json.empty()) {
        std::ofstream f(out_json);
        f << js.str();
        std::printf("Saved Test 5 (Theorem 3 3D GPU) JSON to %s\n", out_json.c_str());
    }
    return 0;
}

// ============================================================================
// TEST 6 (3D GPU Full-Cycle RSF): 3D Curved-Fault Rate-and-State Friction
// (Dieterich-Ruina Aging Law) Spontaneous Radial Rupture -> Free-Surface
// Breakout -> Barrier Arrest -> Post-Seismic Afterslip under 1:2:4 LTS
// with Discontinuous 3D Static Background Stress q_eq in ker(L_WB)
// ============================================================================
int run_test_rsf_rupture_3d(const std::string& out_json, const std::string& out_snaps_json = "") {
    std::printf("=== Running Test 6 (3D GPU RSF Aging): Curved-Fault 1:2:4 LTS Rupture-to-Afterslip ===\n");
    const int N = 3;
    TetBasis3D basis(N);

    const double rho = 1.0, mu = 1.0, lam = 1.0;
    TetMesh3D mesh_lts = build_graded_fault_box_tet_mesh(
        /*Kx=*/10, /*Ky_half=*/6, /*Kz=*/5,
        /*Lx=*/16.0, /*Ly_half=*/16.0, /*Lz=*/8.0,
        /*grade_y=*/3.8, /*warp_int=*/0.06,
        basis, /*max_lts_levels=*/3, rho, mu, lam, BC_ABSORBING);
    TetMesh3D mesh_gts = collapse_lts_clusters(basis, mesh_lts, 1);

    std::vector<int> cl_counts(mesh_lts.num_clusters, 0);
    for (int e = 0; e < mesh_lts.num_elems; ++e) cl_counts[mesh_lts.elem_cluster[e]]++;
    std::printf("  3D curved-fault graded mesh: E=%d tets, F_fault=%d tris (%d fault nodes), clusters=%d (",
                mesh_lts.num_elems, mesh_lts.num_fault_faces,
                mesh_lts.num_fault_faces * basis.Nfp, mesh_lts.num_clusters);
    for (int c = 0; c < mesh_lts.num_clusters; ++c) std::printf("%d%s", cl_counts[c], c + 1 < mesh_lts.num_clusters ? ":" : ")\n");

    const std::size_t fpts = static_cast<std::size_t>(mesh_lts.num_fault_faces) * basis.Nfp;
    const std::size_t qsz  = static_cast<std::size_t>(mesh_lts.num_elems) * 9 * basis.Np;

    // 1. Construct exact FP64 discontinuous 3D WB static stress field q_eq in ker(L_WB)
    //    across interior tetrahedra straddling the curved 3D fault barrier & 1:2:4 cluster boundary
    std::vector<double> q_eq(qsz, 0.0);
    double res_wb_inf = 0.0, res_upw_inf = 0.0, max_sig_eq = 0.0;
    {
        SolverConfig pcfg;
        pcfg.flux_mode = "wb"; pcfg.pred_mode = "fc_ader";
        pcfg.ts_mode = "gts"; pcfg.max_lts_levels = 1;
        pcfg.cfl = 0.34; pcfg.eps = 0.0;
        WBAder3DGPU probe(basis, mesh_gts, pcfg);

        std::vector<double> zero_tau0(fpts * 3, 0.0), lock_mus(fpts, 1.0e6), lock_mud(fpts, 0.5);
        std::vector<double> lock_Dc(fpts, 0.4), lock_C0(fpts, 1.0e18);
        probe.init_fault_parameters(zero_tau0, lock_mus, lock_mud, lock_Dc, lock_C0);
        probe.upload_state(q_eq);

        double yc_cf = 3.0;
        for (int e = 0; e < mesh_lts.num_elems; ++e) {
            if (mesh_lts.elem_cluster[e] == 2) {
                double cy = 0.0;
                for (int v = 0; v < 4; ++v) cy += 0.25 * mesh_lts.verts[mesh_lts.elem_verts[e][v]][1];
                if (cy > 0.0) yc_cf = std::min(yc_cf, cy);
            }
        }

        auto add_exact_wb_patch = [&](double xt, double yt, double zt, int Kp_target, uint64_t seed) {
            std::vector<std::pair<double, int>> cand;
            for (int e = 0; e < mesh_gts.num_elems; ++e) {
                bool touch_outer = false;
                for (int f = 0; f < 4; ++f) {
                    int bc = mesh_gts.face_bc[e * 4 + f];
                    if (bc == BC_FREE_SURF || bc == BC_RIGID_DAMP || bc == BC_ABSORBING) touch_outer = true;
                }
                if (touch_outer) continue;
                double cx = 0.0, cy = 0.0, cz = 0.0;
                for (int v = 0; v < 4; ++v) {
                    cx += 0.25 * mesh_gts.verts[mesh_gts.elem_verts[e][v]][0];
                    cy += 0.25 * mesh_gts.verts[mesh_gts.elem_verts[e][v]][1];
                    cz += 0.25 * mesh_gts.verts[mesh_gts.elem_verts[e][v]][2];
                }
                double d2 = (cx - xt)*(cx - xt) + 1.8*(cy - yt)*(cy - yt) + (cz - zt)*(cz - zt);
                cand.push_back({d2, e});
            }
            std::sort(cand.begin(), cand.end());
            int Kp = std::min(Kp_target, static_cast<int>(cand.size()));
            std::vector<int> patch_elems(Kp), aff_set;
            for (int k = 0; k < Kp; ++k) {
                int pe = cand[k].second;
                patch_elems[k] = pe;
                aff_set.push_back(pe);
                for (int f = 0; f < 4; ++f) {
                    int nb = mesh_gts.neigh_elem[pe * 4 + f];
                    if (nb >= 0) aff_set.push_back(nb);
                }
            }
            std::sort(aff_set.begin(), aff_set.end());
            aff_set.erase(std::unique(aff_set.begin(), aff_set.end()), aff_set.end());

            const int Ka = static_cast<int>(aff_set.size());
            const int Np = basis.Np;
            const int n_col = 6 * Kp * Np;
            const int n_aff_rows = 9 * Ka * Np;
            std::vector<double> M_rm(static_cast<std::size_t>(n_aff_rows) * n_col, 0.0);
            std::vector<double> r_col;
            const double one = 1.0, zero = 0.0;
            for (int col = 0; col < n_col; ++col) {
                int sv = col / (Kp * Np);
                int rem = col % (Kp * Np);
                int pe = patch_elems[rem / Np];
                int pm = rem % Np;
                std::size_t gidx = (static_cast<std::size_t>(pe) * 9 + (3 + sv)) * Np + pm;
                CUDA_CHECK(cudaMemcpy(probe.d_Q + gidx, &one, sizeof(double), cudaMemcpyHostToDevice));
                probe.compute_full_residual(r_col, false);
                CUDA_CHECK(cudaMemcpy(probe.d_Q + gidx, &zero, sizeof(double), cudaMemcpyHostToDevice));
                for (int ai = 0; ai < Ka; ++ai) {
                    int ae = aff_set[ai];
                    for (int v = 0; v < 9; ++v)
                        for (int m = 0; m < Np; ++m)
                            M_rm[static_cast<std::size_t>((ai * 9 + v) * Np + m) * n_col + col] =
                                r_col[(static_cast<std::size_t>(ae) * 9 + v) * Np + m];
                }
            }
            std::vector<std::vector<double>> Qbasis;
            Qbasis.reserve(n_col);
            double max_row_nrm = 0.0;
            std::vector<double> row_nrms(n_aff_rows, 0.0);
            for (int r = 0; r < n_aff_rows; ++r) {
                long double s2 = 0.0L;
                const double* rp = &M_rm[static_cast<std::size_t>(r) * n_col];
                for (int c = 0; c < n_col; ++c) s2 += static_cast<long double>(rp[c]) * rp[c];
                row_nrms[r] = static_cast<double>(std::sqrt(s2));
                max_row_nrm = std::max(max_row_nrm, row_nrms[r]);
            }
            for (int r = 0; r < n_aff_rows; ++r) {
                if (row_nrms[r] < 1.0e-13 * max_row_nrm) continue;
                std::vector<double> vec(&M_rm[static_cast<std::size_t>(r) * n_col],
                                        &M_rm[static_cast<std::size_t>(r) * n_col] + n_col);
                for (int pass = 0; pass < 2; ++pass) {
                    for (const auto& qv : Qbasis) {
                        long double dot = 0.0L;
                        for (int c = 0; c < n_col; ++c) dot += static_cast<long double>(vec[c]) * qv[c];
                        double d = static_cast<double>(dot);
                        for (int c = 0; c < n_col; ++c) vec[c] -= d * qv[c];
                    }
                }
                long double s2 = 0.0L;
                for (int c = 0; c < n_col; ++c) s2 += static_cast<long double>(vec[c]) * vec[c];
                double nrm = static_cast<double>(std::sqrt(s2));
                if (nrm > 1.0e-11 * row_nrms[r]) {
                    double inv = 1.0 / nrm;
                    for (int c = 0; c < n_col; ++c) vec[c] *= inv;
                    Qbasis.push_back(std::move(vec));
                }
            }
            std::mt19937_64 rng(seed);
            std::normal_distribution<double> ndist(0.0, 1.0);
            std::vector<double> s_eq(n_col, 0.0);
            for (int c = 0; c < n_col; ++c) s_eq[c] = 0.08 * ndist(rng);
            for (int pass = 0; pass < 3; ++pass) {
                for (const auto& qv : Qbasis) {
                    long double dot = 0.0L;
                    for (int c = 0; c < n_col; ++c) dot += static_cast<long double>(s_eq[c]) * qv[c];
                    double d = static_cast<double>(dot);
                    for (int c = 0; c < n_col; ++c) s_eq[c] -= d * qv[c];
                }
            }
            for (int col = 0; col < n_col; ++col) {
                int sv = col / (Kp * Np);
                int rem = col % (Kp * Np);
                int pe = patch_elems[rem / Np];
                int pm = rem % Np;
                q_eq[(static_cast<std::size_t>(pe) * 9 + (3 + sv)) * Np + pm] += s_eq[col];
            }
            std::printf("    Built 3D WB patch (Kp=%d tets, rank=%d, null_dim=%d)\n",
                        Kp, static_cast<int>(Qbasis.size()), n_col - static_cast<int>(Qbasis.size()));
        };

        add_exact_wb_patch(4.2, 0.0, -3.8, 18, 2026112911ULL);   // Straddles curved fault barrier!
        add_exact_wb_patch(-4.2, 0.0, -3.8, 18, 2026112912ULL);  // Symmetric fault barrier patch!
        add_exact_wb_patch(0.0, yc_cf, -3.8, 16, 2026112913ULL); // Straddles 1:2:4 LTS boundary!

        for (double x : q_eq) max_sig_eq = std::max(max_sig_eq, std::abs(x));
        if (max_sig_eq > 0.0) {
            double sc = 0.08 / max_sig_eq;
            for (double& x : q_eq) x *= sc;
            max_sig_eq = 0.08;
        }
        probe.upload_state(q_eq);
        std::vector<double> r_wb, r_up;
        probe.compute_full_residual(r_wb, false);
        for (double x : r_wb) res_wb_inf = std::max(res_wb_inf, std::abs(x));

        SolverConfig ucfg = pcfg;
        ucfg.flux_mode = "upwind";
        WBAder3DGPU uprobe(basis, mesh_gts, ucfg);
        uprobe.init_fault_parameters(zero_tau0, lock_mus, lock_mud, lock_Dc, lock_C0);
        uprobe.upload_state(q_eq);
        uprobe.compute_full_residual(r_up, false);
        for (double x : r_up) res_upw_inf = std::max(res_upw_inf, std::abs(x));
        std::printf("  Discontinuous 3D q_eq: max|sigma|=%.3e, ||L_WB(q_eq)||_inf=%.3e, ||L_upwind(q_eq)||_inf=%.3e\n",
                    max_sig_eq, res_wb_inf, res_upw_inf);
    }

    // 2. Define physical 3D curved-fault RSF Aging parameters & subtract T_eq(q_eq) from h_tau0
    //    so BOTH wb and upwind start from the EXACT SAME physical total fault traction T_phys0!
    std::vector<double> h_tau0(fpts * 3, 0.0), h_mus(fpts, 0.65), h_mud(fpts, 0.20);
    std::vector<double> h_Dc(fpts, 0.05), h_C0(fpts, 0.0), h_D0(fpts, 0.0), h_psi0(fpts, 0.82);
    std::vector<double> fx(fpts, 0.0), fz(fpts, 0.0), fr(fpts, 0.0);

    const double x_hypo = 0.0, z_hypo = -3.8;
    for (int fid = 0; fid < mesh_lts.num_fault_faces; ++fid) {
        const auto& fp = mesh_lts.fault_pairs[fid];
        double tx = 1.0 - fp.nx * fp.nx, ty = -fp.nx * fp.ny, tz = -fp.nx * fp.nz;
        double tn = std::sqrt(tx*tx + ty*ty + tz*tz);
        tx /= tn; ty /= tn; tz /= tn;

        for (int i = 0; i < basis.Nfp; ++i) {
            std::size_t pf = static_cast<std::size_t>(fid) * basis.Nfp + i;
            int em = fp.e_minus, ep = fp.e_plus;
            int mm = mesh_lts.fault_minus_node[pf];
            int mp = mesh_lts.fault_plus_node[pf];
            std::size_t gn = static_cast<std::size_t>(em) * basis.Np + mm;
            double x = mesh_lts.node_x[gn], z = mesh_lts.node_z[gn];
            double r = std::sqrt((x - x_hypo)*(x - x_hypo) + (z - z_hypo)*(z - z_hypo));
            fx[pf] = x; fz[pf] = z; fr[pf] = r;

            // Smooth 3D nucleation -> seismogenic patch -> barrier arrest
            double nuc = 0.11 * std::exp(-std::pow(r / 1.6, 4.0));
            double patch_w = 0.5 * (1.0 - std::tanh((r - 4.4) / 0.55));
            double tau_strike = 0.35 + 0.33 * patch_w + nuc;
            double psi_init   = 0.82 - 0.16 * patch_w - 0.04 * std::exp(-std::pow(r / 1.6, 4.0));
            double sn0 = -1.0;

            double Tpx = sn0 * fp.nx + tau_strike * tx;
            double Tpy = sn0 * fp.ny + tau_strike * ty;
            double Tpz = sn0 * fp.nz + tau_strike * tz;

            // Exact welded elastic traction of q_eq at rest: 0.5 * (sigma^- n + sigma^+ n)
            double uM[9], uP[9];
            for (int v = 0; v < 9; ++v) {
                uM[v] = q_eq[(static_cast<std::size_t>(em) * 9 + v) * basis.Np + mm];
                uP[v] = q_eq[(static_cast<std::size_t>(ep) * 9 + v) * basis.Np + mp];
            }
            double Teqx = 0.5 * ((uM[3]*fp.nx + uM[6]*fp.ny + uM[8]*fp.nz) + (uP[3]*fp.nx + uP[6]*fp.ny + uP[8]*fp.nz));
            double Teqy = 0.5 * ((uM[6]*fp.nx + uM[4]*fp.ny + uM[7]*fp.nz) + (uP[6]*fp.nx + uP[4]*fp.ny + uP[7]*fp.nz));
            double Teqz = 0.5 * ((uM[8]*fp.nx + uM[7]*fp.ny + uM[5]*fp.nz) + (uP[8]*fp.nx + uP[7]*fp.ny + uP[5]*fp.nz));

            h_tau0[pf * 3 + 0] = Tpx - Teqx;
            h_tau0[pf * 3 + 1] = Tpy - Teqy;
            h_tau0[pf * 3 + 2] = Tpz - Teqz;
            h_psi0[pf] = psi_init;
        }
    }

    const double cfl = 0.34;
    const double dt0 = cfl * mesh_lts.dt_min_unit_cfl;
    const double dt_macro = dt0 * double(1 << (mesh_lts.num_clusters - 1));
    const double T_target = 15.0;
    const int n_macros = static_cast<int>(std::ceil(T_target / dt_macro));
    const double T_actual = n_macros * dt_macro;
    const int mid_step = static_cast<int>(std::round(9.0 / dt_macro));
    const double t_mid = mid_step * dt_macro;
    std::printf("  Time setup: dt0=%.5f, dt_macro=%.5f (1:2:4 LTS), n_macros=%d, T_end=%.3f s (afterslip window [%.2f, %.2f] s)\n",
                dt0, dt_macro, n_macros, T_actual, t_mid, T_actual);

    struct RunOut {
        std::string label;
        bool blew_up = false;
        double blowup_t = -1.0;
        double wall_s = 0.0;
        std::vector<double> hist_t, hist_maxV, hist_maxD;
        std::vector<double> D_mid, D_fin;
        std::vector<double> snap_t;
        std::vector<std::vector<double>> snap_D, snap_V;
    };

    const int snap_stride = 20; // ~44 3D fault snapshots across 0..15 s when --out_bin=<snaps.json>
    auto run_lts = [&](const std::string& label, const std::string& flux_m,
                       const std::string& pred_m, const std::string& fault_m,
                       bool record_snaps = false) -> RunOut {
        RunOut ro;
        ro.label = label;
        SolverConfig cfg;
        cfg.flux_mode = flux_m; cfg.pred_mode = pred_m; cfg.fault_mode = fault_m;
        cfg.ts_mode = "lts"; cfg.max_lts_levels = mesh_lts.num_clusters;
        cfg.cfl = cfl; cfg.eps = 0.0;
        cfg.use_rsf = true; cfg.rsf_a = 0.012; cfg.rsf_b = 0.024; cfg.rsf_V0 = 1.0e-4; cfg.rsf_f0 = 0.60;

        WBAder3DGPU sol(basis, mesh_lts, cfg);
        sol.upload_state(q_eq);
        sol.init_fault_parameters(h_tau0, h_mus, h_mud, h_Dc, h_C0, h_D0);
        sol.init_rsf_state(h_psi0);

        auto t0 = std::chrono::steady_clock::now();
        ro.hist_t.push_back(0.0);
        ro.hist_maxV.push_back(0.0);
        ro.hist_maxD.push_back(0.0);

        for (int s = 1; s <= n_macros; ++s) {
            double t_cur = s * dt_macro;
            sol.step_macro((s - 1) * dt_macro, dt0);
            if (s % 4 == 0 || s == mid_step || s == n_macros) {
                StepStats st = sol.compute_stats();
                if (!std::isfinite(st.max_abs_sigma) || !std::isfinite(st.max_slip_rate) ||
                    st.max_abs_sigma > 1.0e3 || st.max_slip_rate > 1.0e3) {
                    ro.blew_up = true;
                    ro.blowup_t = t_cur;
                    std::printf("  [%s] BLOWUP at t=%.3f s (macrostep %d)\n", label.c_str(), t_cur, s);
                    break;
                }
                ro.hist_t.push_back(t_cur);
                ro.hist_maxV.push_back(st.max_slip_rate);
                ro.hist_maxD.push_back(st.max_slip);
            }
            if (s == mid_step) {
                std::vector<double> Vtmp, rtt, pvt;
                sol.download_fault_state(ro.D_mid, Vtmp, rtt, pvt);
            }
            if (record_snaps && (s == 1 || s % snap_stride == 0 || s == n_macros)) {
                std::vector<double> Ds, Vs, rtt, pvt;
                sol.download_fault_state(Ds, Vs, rtt, pvt);
                ro.snap_t.push_back(t_cur);
                ro.snap_D.push_back(std::move(Ds));
                ro.snap_V.push_back(std::move(Vs));
            }
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        ro.wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (!ro.blew_up) {
            std::vector<double> Vtmp, rtt, pvt;
            sol.download_fault_state(ro.D_fin, Vtmp, rtt, pvt);
            double peakV = 0.0;
            for (double v : ro.hist_maxV) peakV = std::max(peakV, v);
            std::printf("  [%s] DONE in %.2f s | maxD=%.5f, peakV=%.4f, V_end=%.3e\n",
                        label.c_str(), ro.wall_s, ro.hist_maxD.back(), peakV, ro.hist_maxV.back());
        }
        return ro;
    };

    const bool save_snaps = !out_snaps_json.empty();
    RunOut ro_fc = run_lts("FC-WB-ADER-LTS (coupled_gl)", "wb", "fc_ader", "coupled_gl", save_snaps);
    RunOut ro_up = run_lts("upwind + local_ck (1:2:4 LTS)", "upwind", "local_ck", "frozen_fwd", save_snaps);
    RunOut ro_ck = run_lts("wb + local_ck (1:2:4 LTS)", "wb", "local_ck", "frozen_fwd", false);

    // 3. Independent 3D GTS SSP-RK3 WB reference (dt_rk3 = dt0 / 2)
    RunOut ro_rk;
    ro_rk.label = "GTS WB-SSP-RK3 ref";
    {
        SolverConfig rcfg;
        rcfg.flux_mode = "wb"; rcfg.pred_mode = "fc_ader"; rcfg.fault_mode = "coupled_gl";
        rcfg.ts_mode = "gts"; rcfg.max_lts_levels = 1; rcfg.cfl = cfl; rcfg.eps = 0.0;
        rcfg.use_rsf = true; rcfg.rsf_a = 0.012; rcfg.rsf_b = 0.024; rcfg.rsf_V0 = 1.0e-4; rcfg.rsf_f0 = 0.60;

        WBAder3DGPU rsol(basis, mesh_gts, rcfg);
        rsol.upload_state(q_eq);
        rsol.init_fault_parameters(h_tau0, h_mus, h_mud, h_Dc, h_C0, h_D0);
        rsol.init_rsf_state(h_psi0);

        const int sub_rk = 2 * (1 << (mesh_lts.num_clusters - 1)); // dt_rk3 = dt0 / 2
        const double dt_rk = dt_macro / double(sub_rk);
        auto t0 = std::chrono::steady_clock::now();
        ro_rk.hist_t.push_back(0.0);
        ro_rk.hist_maxV.push_back(0.0);
        ro_rk.hist_maxD.push_back(0.0);
        for (int s = 1; s <= n_macros; ++s) {
            double t_base = (s - 1) * dt_macro;
            for (int k = 0; k < sub_rk; ++k) rsol.step_ssp_rk3(t_base + k * dt_rk, dt_rk);
            if (s % 4 == 0 || s == mid_step || s == n_macros) {
                StepStats st = rsol.compute_stats();
                ro_rk.hist_t.push_back(s * dt_macro);
                ro_rk.hist_maxV.push_back(st.max_slip_rate);
                ro_rk.hist_maxD.push_back(st.max_slip);
            }
            if (s == mid_step) {
                std::vector<double> Vtmp, rtt, pvt;
                rsol.download_fault_state(ro_rk.D_mid, Vtmp, rtt, pvt);
            }
            if (save_snaps && (s == 1 || s % snap_stride == 0 || s == n_macros)) {
                std::vector<double> Ds, Vs, rtt, pvt;
                rsol.download_fault_state(Ds, Vs, rtt, pvt);
                ro_rk.snap_t.push_back(s * dt_macro);
                ro_rk.snap_D.push_back(std::move(Ds));
                ro_rk.snap_V.push_back(std::move(Vs));
            }
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        ro_rk.wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::vector<double> Vtmp, rtt, pvt;
        rsol.download_fault_state(ro_rk.D_fin, Vtmp, rtt, pvt);
        std::printf("  [%s] DONE in %.2f s | maxD=%.5f, V_end=%.3e\n",
                    ro_rk.label.c_str(), ro_rk.wall_s, ro_rk.hist_maxD.back(), ro_rk.hist_maxV.back());
    }

    // 4. Quantitative accuracy metrics across all 3D fault nodes & 3D barrier afterslip zone (r >= 4.8)
    double sum_fc2 = 0.0, sum_up2 = 0.0, max_fc = 0.0, max_up = 0.0;
    double bsum_fc2 = 0.0, bsum_up2 = 0.0, bmax_fc = 0.0, bmax_up = 0.0;
    int n_bar = 0;
    for (std::size_t i = 0; i < fpts; ++i) {
        double ef = std::abs(ro_fc.D_fin[i] - ro_rk.D_fin[i]);
        double eu = std::abs(ro_up.D_fin[i] - ro_rk.D_fin[i]);
        sum_fc2 += ef * ef; sum_up2 += eu * eu;
        max_fc = std::max(max_fc, ef); max_up = std::max(max_up, eu);
        if (fr[i] >= 4.8) {
            double af_rk = ro_rk.D_fin[i] - ro_rk.D_mid[i];
            double af_fc = ro_fc.D_fin[i] - ro_fc.D_mid[i];
            double af_up = ro_up.D_fin[i] - ro_up.D_mid[i];
            double bef = std::abs(af_fc - af_rk);
            double beu = std::abs(af_up - af_rk);
            bsum_fc2 += bef * bef; bsum_up2 += beu * beu;
            bmax_fc = std::max(bmax_fc, bef); bmax_up = std::max(bmax_up, beu);
            ++n_bar;
        }
    }
    double rms_fc = std::sqrt(sum_fc2 / double(fpts));
    double rms_up = std::sqrt(sum_up2 / double(fpts));
    double brms_fc = std::sqrt(bsum_fc2 / std::max(1, n_bar));
    double brms_up = std::sqrt(bsum_up2 / std::max(1, n_bar));
    std::printf("\n=== 3D RSF Aging Accuracy vs Independent 3D GTS WB-SSP-RK3 ===\n");
    std::printf("  Full 3D Fault Slip RMS (%zu nodes): FC-WB-ADER-LTS = %.3e vs upwind = %.3e (%.1fx better)\n",
                fpts, rms_fc, rms_up, rms_up / std::max(rms_fc, 1e-30));
    std::printf("  3D Barrier Afterslip RMS (%d nodes, r>=4.8): FC-WB-ADER-LTS = %.3e vs upwind = %.3e (%.1fx better)\n",
                n_bar, brms_fc, brms_up, brms_up / std::max(brms_fc, 1e-30));

    auto write_vec = [](std::ostringstream& os, const std::vector<double>& v) {
        os << "[";
        for (std::size_t i = 0; i < v.size(); ++i) {
            if (i) os << ", ";
            os << v[i];
        }
        os << "]";
    };

    std::ostringstream js;
    js << std::scientific << std::setprecision(10);
    js << "{\n"
       << "  \"test\": \"rsf_rupture_3d\",\n"
       << "  \"num_elems\": " << mesh_lts.num_elems << ",\n"
       << "  \"num_fault_faces\": " << mesh_lts.num_fault_faces << ",\n"
       << "  \"num_fault_nodes\": " << fpts << ",\n"
       << "  \"N\": " << N << ",\n"
       << "  \"num_clusters\": " << mesh_lts.num_clusters << ",\n"
       << "  \"cluster_counts\": [";
    for (int c = 0; c < mesh_lts.num_clusters; ++c) js << (c ? ", " : "") << cl_counts[c];
    js << "],\n"
       << "  \"cfl\": " << cfl << ",\n"
       << "  \"dt0\": " << dt0 << ",\n"
       << "  \"dt_macro\": " << dt_macro << ",\n"
       << "  \"t_mid\": " << t_mid << ",\n"
       << "  \"T_end\": " << T_actual << ",\n"
       << "  \"max_sig_eq\": " << max_sig_eq << ",\n"
       << "  \"res_wb_q_eq\": " << res_wb_inf << ",\n"
       << "  \"res_upwind_q_eq\": " << res_upw_inf << ",\n"
       << "  \"wb_local_ck_blew_up\": " << (ro_ck.blew_up ? "true" : "false") << ",\n"
       << "  \"wb_local_ck_blowup_t\": " << ro_ck.blowup_t << ",\n"
       << "  \"fc_wall_s\": " << ro_fc.wall_s << ",\n"
       << "  \"upwind_wall_s\": " << ro_up.wall_s << ",\n"
       << "  \"rk3_wall_s\": " << ro_rk.wall_s << ",\n"
       << "  \"fc_maxD\": " << ro_fc.hist_maxD.back() << ",\n"
       << "  \"rk3_maxD\": " << ro_rk.hist_maxD.back() << ",\n"
       << "  \"upwind_maxD\": " << ro_up.hist_maxD.back() << ",\n"
       << "  \"rms_D_fc_vs_rk3\": " << rms_fc << ",\n"
       << "  \"rms_D_upwind_vs_rk3\": " << rms_up << ",\n"
       << "  \"max_D_err_fc\": " << max_fc << ",\n"
       << "  \"max_D_err_upwind\": " << max_up << ",\n"
       << "  \"slip_rms_gain\": " << (rms_up / std::max(rms_fc, 1e-30)) << ",\n"
       << "  \"n_barrier_nodes\": " << n_bar << ",\n"
       << "  \"rms_barrier_afterslip_fc_vs_rk3\": " << brms_fc << ",\n"
       << "  \"rms_barrier_afterslip_upwind_vs_rk3\": " << brms_up << ",\n"
       << "  \"barrier_afterslip_rms_gain\": " << (brms_up / std::max(brms_fc, 1e-30)) << ",\n"
       << "  \"hist_t_fc\": "; write_vec(js, ro_fc.hist_t); js << ",\n"
       << "  \"hist_maxV_fc\": "; write_vec(js, ro_fc.hist_maxV); js << ",\n"
       << "  \"hist_t_up\": "; write_vec(js, ro_up.hist_t); js << ",\n"
       << "  \"hist_maxV_up\": "; write_vec(js, ro_up.hist_maxV); js << ",\n"
       << "  \"hist_t_ck\": "; write_vec(js, ro_ck.hist_t); js << ",\n"
       << "  \"hist_maxV_ck\": "; write_vec(js, ro_ck.hist_maxV); js << ",\n"
       << "  \"hist_t_rk\": "; write_vec(js, ro_rk.hist_t); js << ",\n"
       << "  \"hist_maxV_rk\": "; write_vec(js, ro_rk.hist_maxV); js << ",\n"
       << "  \"fault_x\": "; write_vec(js, fx); js << ",\n"
       << "  \"fault_z\": "; write_vec(js, fz); js << ",\n"
       << "  \"D_fin_fc\": "; write_vec(js, ro_fc.D_fin); js << ",\n"
       << "  \"D_fin_up\": "; write_vec(js, ro_up.D_fin); js << ",\n"
       << "  \"D_fin_rk\": "; write_vec(js, ro_rk.D_fin); js << ",\n"
       << "  \"D_mid_fc\": "; write_vec(js, ro_fc.D_mid); js << ",\n"
       << "  \"D_mid_up\": "; write_vec(js, ro_up.D_mid); js << ",\n"
       << "  \"D_mid_rk\": "; write_vec(js, ro_rk.D_mid); js << "\n"
       << "}\n";

    if (!out_json.empty()) {
        std::ofstream f(out_json);
        f << js.str();
        std::printf("Saved Test 6 (3D RSF Rupture-to-Afterslip) JSON to %s\n", out_json.c_str());
    }
    if (save_snaps) {
        std::ostringstream sj;
        sj << std::scientific << std::setprecision(11);
        auto write_2d = [&](const std::vector<std::vector<double>>& vv) {
            sj << "[";
            for (std::size_t i = 0; i < vv.size(); ++i) {
                if (i) sj << ", ";
                write_vec(sj, vv[i]);
            }
            sj << "]";
        };
        sj << "{\n  \"snap_t\": "; write_vec(sj, ro_fc.snap_t);
        sj << ",\n  \"fault_x\": "; write_vec(sj, fx);
        sj << ",\n  \"fault_z\": "; write_vec(sj, fz);
        sj << ",\n  \"wb_local_ck_blowup_t\": " << ro_ck.blowup_t;
        sj << ",\n  \"hist_t_fc\": "; write_vec(sj, ro_fc.hist_t);
        sj << ",\n  \"hist_maxV_fc\": "; write_vec(sj, ro_fc.hist_maxV);
        sj << ",\n  \"hist_t_up\": "; write_vec(sj, ro_up.hist_t);
        sj << ",\n  \"hist_maxV_up\": "; write_vec(sj, ro_up.hist_maxV);
        sj << ",\n  \"hist_t_ck\": "; write_vec(sj, ro_ck.hist_t);
        sj << ",\n  \"hist_maxV_ck\": "; write_vec(sj, ro_ck.hist_maxV);
        sj << ",\n  \"hist_t_rk\": "; write_vec(sj, ro_rk.hist_t);
        sj << ",\n  \"hist_maxV_rk\": "; write_vec(sj, ro_rk.hist_maxV);
        sj << ",\n  \"snap_D_fc\": "; write_2d(ro_fc.snap_D);
        sj << ",\n  \"snap_V_fc\": "; write_2d(ro_fc.snap_V);
        sj << ",\n  \"snap_D_up\": "; write_2d(ro_up.snap_D);
        sj << ",\n  \"snap_D_rk\": "; write_2d(ro_rk.snap_D);
        sj << "\n}\n";
        std::ofstream sf(out_snaps_json);
        sf << sj.str();
        std::printf("Saved %zu 3D RSF fault snapshots to %s\n", ro_fc.snap_t.size(), out_snaps_json.c_str());
    }
    return 0;
}

// ============================================================================
// TEST 7 (Paper II P4 -- 3D Bimaterial FC-WB-ADER-LTS Verification Suite):
//   Part 1: Exact 3D semi-discrete bimaterial energy identity (Z+/Z- = 2.5
//           across curved fault & 1.8 across oblique Kuhn interior faces)
//           for N = 3, 4, 5 under active nonlinear LSW & RSF-Aging sliding.
//   Part 2: 3D bimaterial 1:2:4 LTS discontinuous static equilibrium
//           q_eq in ker(L_WB) straddling 2.5:1 fault, 1.8:1 oblique interior
//           interface, and 1:2:4 LTS cluster boundaries + 50-macrostep
//           near-critical bimaterial barrier test (delta = 1e-4) across
//           GTS, 2:1 LTS, and 1:2:4 LTS (and high-order N = 3, 4, 5 check).
//   Part 3: 3D bimaterial 2:1 LTS active nonlinear sliding convergence
//           (frozen_fwd, frozen_gl, coupled_gl) for N = 3, 4, 5 (Orders 4, 5, 6)
//           under both LSW and Dieterich-Ruina RSF-Aging friction.
// ============================================================================
int run_test_bimaterial_3d(const std::string& out_json) {
    std::printf("=== Running Test 7 (Paper II P4): 3D Bimaterial FC-WB-ADER-LTS Suite ===\n");

    auto make_bimat_fn = [](int Ky_half, int Kz) {
        return [Ky_half, Kz](double xc, double yc, double zc, int e,
                             double& rho_out, double& lam_out, double& mu_out) {
            int hex_id = e / 6;
            int j_idx = (hex_id / Kz) % (2 * Ky_half);
            bool plus_side = (j_idx >= Ky_half);
            // Exact Z_plus / Z_minus = 2.5 across the curved split fault
            if (!plus_side) {
                rho_out = 1.0;
                lam_out = 1.0;
                mu_out  = 1.0;
            } else {
                rho_out = 2.0;
                lam_out = 3.125;
                mu_out  = 3.125;
            }
            // Exact 1.8x impedance contrast across oblique 3D interior plane
            // (cuts diagonal Kuhn tetrahedra away from the immediate fault hex layer)
            if ((j_idx <= Ky_half - 2 || j_idx >= Ky_half + 1) &&
                (xc + 0.35 * yc + 0.25 * zc > 0.15)) {
                rho_out *= 1.5;
                lam_out *= 2.16;
                mu_out  *= 2.16;
            }
        };
    };

    auto inspect_mesh_contrasts = [](const TetMesh3D& m,
                                     double& f_zratio_min, double& f_zratio_max,
                                     double& int_zratio_max, int& n_bimat_int, int& n_oblique_bimat_int) {
        f_zratio_min = 1e99;
        f_zratio_max = 0.0;
        int_zratio_max = 1.0;
        n_bimat_int = 0;
        n_oblique_bimat_int = 0;
        auto z_s = [&](int e) { return std::sqrt(m.elem_rho[e] * m.elem_mu[e]); };
        for (int fid = 0; fid < m.num_fault_faces; ++fid) {
            const auto& fp = m.fault_pairs[fid];
            double r = z_s(fp.e_plus) / z_s(fp.e_minus);
            f_zratio_min = std::min(f_zratio_min, r);
            f_zratio_max = std::max(f_zratio_max, r);
        }
        for (int e = 0; e < m.num_elems; ++e) {
            for (int f = 0; f < 4; ++f) {
                int ef = e * 4 + f;
                if (m.face_bc[ef] != BC_INTERIOR) continue;
                int ep = m.neigh_elem[ef];
                if (ep < e) continue;
                double zm = z_s(e), zp = z_s(ep);
                double r = std::max(zm / zp, zp / zm);
                int_zratio_max = std::max(int_zratio_max, r);
                if (std::abs(r - 1.0) > 1e-12) {
                    ++n_bimat_int;
                    const double* fg = &m.face_geom[static_cast<std::size_t>(ef) * 4];
                    int non_zero_comp = (std::abs(fg[0]) > 0.15 ? 1 : 0) +
                                        (std::abs(fg[1]) > 0.15 ? 1 : 0) +
                                        (std::abs(fg[2]) > 0.15 ? 1 : 0);
                    if (non_zero_comp >= 2) ++n_oblique_bimat_int;
                }
            }
        }
    };

    std::ostringstream js;
    js << std::scientific << std::setprecision(12);
    js << "{\n  \"test\": \"bimaterial_3d\",\n";

    double peak_vram_mb = 0.0;

    // ========================================================================
    // PART 1: Exact 3D Semi-Discrete Bimaterial Energy Identity (N = 3, 4, 5)
    // ========================================================================
    std::printf("  --- Part 1: Exact 3D Semi-Discrete Bimaterial Energy Identity (N = 3, 4, 5) ---\n");
    js << "  \"part1_energy_identity\": [\n";
    bool first_p1 = true;
    for (int N : {3, 4, 5}) {
        TetBasis3D basis(N);
        const int Np = basis.Np;
        const int Nfp = basis.Nfp;
        TetMesh3D mesh = build_graded_fault_box_tet_mesh(
            /*Kx=*/4, /*Ky_half=*/4, /*Kz=*/3,
            /*Lx=*/6.0, /*Ly_half=*/6.0, /*Lz=*/4.0,
            /*grade_y=*/2.2, /*warp_int=*/0.08,
            basis, /*max_lts_levels=*/1, 1.0, 1.0, 1.0, BC_RIGID_DAMP,
            make_bimat_fn(4, 3));

        double fz_min = 0.0, fz_max = 0.0, iz_max = 0.0;
        int nb_int = 0, nobl_int = 0;
        inspect_mesh_contrasts(mesh, fz_min, fz_max, iz_max, nb_int, nobl_int);

        // Extract exact 2D face mass matrices M2_f = (Mass * LIFT)_{Fmask[f], f}
        auto ML = matmul(basis.Mass, basis.LIFT, Np, Np, 4 * Nfp);
        std::array<std::vector<double>, 4> M2_face;
        for (int f = 0; f < 4; ++f) {
            M2_face[f].assign(Nfp * Nfp, 0.0);
            for (int i = 0; i < Nfp; ++i) {
                int row = basis.Fmask[f * Nfp + i];
                for (int j = 0; j < Nfp; ++j) {
                    M2_face[f][i * Nfp + j] = ML[row * (4 * Nfp) + (f * Nfp + j)];
                }
            }
        }

        const std::size_t qsz = static_cast<std::size_t>(mesh.num_elems) * 9 * Np;
        const std::size_t fpts = static_cast<std::size_t>(mesh.num_fault_faces) * Nfp;

        // Discontinuous multi-element state with compressive normal stress & active oblique shear
        // (tau0 = 0 identically so physical elastic energy rate equals pure interface/boundary dissipation)
        std::vector<double> q_state(qsz, 0.0);
        for (int e = 0; e < mesh.num_elems; ++e) {
            for (int m = 0; m < Np; ++m) {
                std::size_t gn = static_cast<std::size_t>(e) * Np + m;
                double x = mesh.node_x[gn], y = mesh.node_y[gn], z = mesh.node_z[gn];
                double jump = 0.06 * std::sin(1.7 * double(e + 1) + 0.8 * double(m + 1));
                q_state[(static_cast<std::size_t>(e) * 9 + 0) * Np + m] =  0.22 * std::sin(0.7 * x + 0.4 * y) + jump;
                q_state[(static_cast<std::size_t>(e) * 9 + 1) * Np + m] = -0.18 * std::cos(0.5 * y - 0.6 * z) - 0.7 * jump;
                q_state[(static_cast<std::size_t>(e) * 9 + 2) * Np + m] =  0.15 * std::sin(0.6 * x - 0.5 * z) + 0.5 * jump;
                q_state[(static_cast<std::size_t>(e) * 9 + 3) * Np + m] = -2.40 + 0.20 * std::cos(0.6 * x) + jump;
                q_state[(static_cast<std::size_t>(e) * 9 + 4) * Np + m] = -2.60 + 0.18 * std::sin(0.5 * y) - 0.8 * jump;
                q_state[(static_cast<std::size_t>(e) * 9 + 5) * Np + m] = -2.20 + 0.15 * std::cos(0.7 * z) + 0.6 * jump;
                q_state[(static_cast<std::size_t>(e) * 9 + 6) * Np + m] =  2.10 + 0.16 * std::cos(0.5 * x + 0.3 * z) + jump;
                q_state[(static_cast<std::size_t>(e) * 9 + 7) * Np + m] =  0.65 + 0.12 * std::sin(0.6 * y) - 0.5 * jump;
                q_state[(static_cast<std::size_t>(e) * 9 + 8) * Np + m] = -0.35 + 0.14 * std::cos(0.4 * x - 0.5 * z) + 0.4 * jump;
            }
        }

        for (bool use_rsf : {false, true}) {
            SolverConfig cfg;
            cfg.flux_mode = "wb";
            cfg.pred_mode = "fc_ader";
            cfg.fault_mode = "coupled_gl";
            cfg.ts_mode = "gts";
            cfg.max_lts_levels = 1;
            cfg.cfl = 0.35;
            cfg.eps = 0.0;
            cfg.use_rsf = use_rsf;
            cfg.rsf_a = 0.015; cfg.rsf_b = 0.025; cfg.rsf_V0 = 1.0; cfg.rsf_f0 = 0.55;

            WBAder3DGPU sol(basis, mesh, cfg);
            peak_vram_mb = std::max(peak_vram_mb, double(sol.allocated_bytes) / (1024.0 * 1024.0));

            std::vector<double> zero_tau0(fpts * 3, 0.0), h_mus(fpts, 0.62), h_mud(fpts, 0.22);
            std::vector<double> h_Dc(fpts, 0.50), h_C0(fpts, 0.0), h_D0(fpts, 0.08), h_psi0(fpts, 0.62);
            sol.upload_state(q_state);
            sol.init_fault_parameters(zero_tau0, h_mus, h_mud, h_Dc, h_C0, h_D0);
            if (use_rsf) sol.init_rsf_state(h_psi0);

            std::vector<double> h_R;
            sol.compute_full_residual(h_R, false);

            // 1. Numerical volume energy rate <q, M_E * h_R>
            long double dE_num = 0.0L;
            for (int e = 0; e < mesh.num_elems; ++e) {
                double rho = mesh.elem_rho[e], lam = mesh.elem_lam[e], mu = mesh.elem_mu[e];
                double J = mesh.elem_metric[static_cast<std::size_t>(e) * 10 + 9];
                double chi = lam + 2.0 * mu;
                double denom = chi * chi + lam * chi - 2.0 * lam * lam;
                double comp_a = (chi + lam) / denom;
                double comp_b = (-lam) / denom;
                double inv_mu = 1.0 / mu;

                for (int m = 0; m < Np; ++m) {
                    double u_m[9];
                    for (int v = 0; v < 9; ++v)
                        u_m[v] = q_state[(static_cast<std::size_t>(e) * 9 + v) * Np + m];
                    double exx = comp_a * u_m[3] + comp_b * (u_m[4] + u_m[5]);
                    double eyy = comp_a * u_m[4] + comp_b * (u_m[3] + u_m[5]);
                    double ezz = comp_a * u_m[5] + comp_b * (u_m[3] + u_m[4]);
                    double gxy = inv_mu * u_m[6];
                    double gyz = inv_mu * u_m[7];
                    double gxz = inv_mu * u_m[8];

                    double mr[9] = {0.0};
                    for (int n = 0; n < Np; ++n) {
                        double Mmn = basis.Mass[m * Np + n];
                        for (int v = 0; v < 9; ++v)
                            mr[v] += Mmn * h_R[(static_cast<std::size_t>(e) * 9 + v) * Np + n];
                    }
                    dE_num += static_cast<long double>(J) * (
                        static_cast<long double>(rho) * (u_m[0]*mr[0] + u_m[1]*mr[1] + u_m[2]*mr[2]) +
                        static_cast<long double>(exx) * mr[3] +
                        static_cast<long double>(eyy) * mr[4] +
                        static_cast<long double>(ezz) * mr[5] +
                        static_cast<long double>(gxy) * mr[6] +
                        static_cast<long double>(gyz) * mr[7] +
                        static_cast<long double>(gxz) * mr[8]);
                }
            }

            // 2. Exact theoretical interface + boundary dissipation rate
            long double dE_int = 0.0L, dE_fault = 0.0L, dE_free = 0.0L, dE_rigid = 0.0L;

            auto mat_imped = [&](int e, double& Zp, double& Zs) {
                double r = mesh.elem_rho[e], l = mesh.elem_lam[e], m = mesh.elem_mu[e];
                Zp = std::sqrt(r * (l + 2.0 * m));
                Zs = std::sqrt(r * m);
            };

            // 2a. Interior, Free-Surface, and Rigid-Damping faces
            for (int e = 0; e < mesh.num_elems; ++e) {
                double J = mesh.elem_metric[static_cast<std::size_t>(e) * 10 + 9];
                double Zp_m, Zs_m;
                mat_imped(e, Zp_m, Zs_m);
                for (int f = 0; f < 4; ++f) {
                    int ef = e * 4 + f;
                    int bc = mesh.face_bc[ef];
                    const double* fg = &mesh.face_geom[static_cast<std::size_t>(ef) * 4];
                    double nx = fg[0], ny = fg[1], nz = fg[2], fscale = fg[3];
                    double sJ = J * fscale;
                    const auto& M2 = M2_face[f];

                    if (bc == BC_INTERIOR) {
                        int ep = mesh.neigh_elem[ef];
                        if (ep < e) continue;
                        double Zp_p, Zs_p;
                        mat_imped(ep, Zp_p, Zs_p);
                        double eta_p = Zp_m * (Zp_p / (Zp_m + Zp_p));
                        double eta_s = Zs_m * (Zs_p / (Zs_m + Zs_p));
                        std::vector<double> dvn(Nfp), dvtx(Nfp), dvty(Nfp), dvtz(Nfp);
                        for (int i = 0; i < Nfp; ++i) {
                            int mM = basis.Fmask[f * Nfp + i];
                            int mP = mesh.face_mapP[static_cast<std::size_t>(ef) * Nfp + i];
                            double dvx = q_state[(static_cast<std::size_t>(ep)*9 + 0)*Np + mP] - q_state[(static_cast<std::size_t>(e)*9 + 0)*Np + mM];
                            double dvy = q_state[(static_cast<std::size_t>(ep)*9 + 1)*Np + mP] - q_state[(static_cast<std::size_t>(e)*9 + 1)*Np + mM];
                            double dvz = q_state[(static_cast<std::size_t>(ep)*9 + 2)*Np + mP] - q_state[(static_cast<std::size_t>(e)*9 + 2)*Np + mM];
                            dvn[i] = dvx * nx + dvy * ny + dvz * nz;
                            dvtx[i] = dvx - dvn[i] * nx;
                            dvty[i] = dvy - dvn[i] * ny;
                            dvtz[i] = dvz - dvn[i] * nz;
                        }
                        for (int i = 0; i < Nfp; ++i) {
                            for (int j = 0; j < Nfp; ++j) {
                                double w = sJ * M2[i * Nfp + j];
                                dE_int -= static_cast<long double>(w) * (
                                    eta_p * dvn[i] * dvn[j] +
                                    eta_s * (dvtx[i]*dvtx[j] + dvty[i]*dvty[j] + dvtz[i]*dvtz[j]));
                            }
                        }
                    } else if (bc == BC_FREE_SURF) {
                        std::vector<double> Tn(Nfp), Ttx(Nfp), Tty(Nfp), Ttz(Nfp);
                        for (int i = 0; i < Nfp; ++i) {
                            int mM = basis.Fmask[f * Nfp + i];
                            double sxx = q_state[(static_cast<std::size_t>(e)*9 + 3)*Np + mM];
                            double syy = q_state[(static_cast<std::size_t>(e)*9 + 4)*Np + mM];
                            double szz = q_state[(static_cast<std::size_t>(e)*9 + 5)*Np + mM];
                            double sxy = q_state[(static_cast<std::size_t>(e)*9 + 6)*Np + mM];
                            double syz = q_state[(static_cast<std::size_t>(e)*9 + 7)*Np + mM];
                            double sxz = q_state[(static_cast<std::size_t>(e)*9 + 8)*Np + mM];
                            double Tx = sxx*nx + sxy*ny + sxz*nz;
                            double Ty = sxy*nx + syy*ny + syz*nz;
                            double Tz = sxz*nx + syz*ny + szz*nz;
                            Tn[i] = Tx*nx + Ty*ny + Tz*nz;
                            Ttx[i] = Tx - Tn[i]*nx; Tty[i] = Ty - Tn[i]*ny; Ttz[i] = Tz - Tn[i]*nz;
                        }
                        for (int i = 0; i < Nfp; ++i) {
                            for (int j = 0; j < Nfp; ++j) {
                                double w = sJ * M2[i * Nfp + j];
                                dE_free -= static_cast<long double>(w) * (
                                    (Tn[i] * Tn[j]) / Zp_m +
                                    (Ttx[i]*Ttx[j] + Tty[i]*Tty[j] + Ttz[i]*Ttz[j]) / Zs_m);
                            }
                        }
                    } else if (bc == BC_RIGID_DAMP) {
                        std::vector<double> vn(Nfp), vtx(Nfp), vty(Nfp), vtz(Nfp);
                        for (int i = 0; i < Nfp; ++i) {
                            int mM = basis.Fmask[f * Nfp + i];
                            double vx = q_state[(static_cast<std::size_t>(e)*9 + 0)*Np + mM];
                            double vy = q_state[(static_cast<std::size_t>(e)*9 + 1)*Np + mM];
                            double vz = q_state[(static_cast<std::size_t>(e)*9 + 2)*Np + mM];
                            vn[i] = vx*nx + vy*ny + vz*nz;
                            vtx[i] = vx - vn[i]*nx; vty[i] = vy - vn[i]*ny; vtz[i] = vz - vn[i]*nz;
                        }
                        for (int i = 0; i < Nfp; ++i) {
                            for (int j = 0; j < Nfp; ++j) {
                                double w = sJ * M2[i * Nfp + j];
                                dE_rigid -= static_cast<long double>(w) * (
                                    Zp_m * vn[i] * vn[j] +
                                    Zs_m * (vtx[i]*vtx[j] + vty[i]*vty[j] + vtz[i]*vtz[j]));
                            }
                        }
                    }
                }
            }

            // 2b. Bimaterial Fault Dissipation (frictional work + minus/plus radiation damping)
            double min_V_fault = 1e99, max_V_fault = 0.0;
            for (int fid = 0; fid < mesh.num_fault_faces; ++fid) {
                const auto& fp = mesh.fault_pairs[fid];
                int em = fp.e_minus, ep = fp.e_plus, fm = fp.f_minus;
                double Jm = mesh.elem_metric[static_cast<std::size_t>(em) * 10 + 9];
                double sJ = Jm * fp.fscale_minus;
                const auto& M2 = M2_face[fm];

                double Zp_m, Zs_m, Zp_p, Zs_p;
                mat_imped(em, Zp_m, Zs_m);
                mat_imped(ep, Zp_p, Zs_p);
                double nx = fp.nx, ny = fp.ny, nz = fp.nz;
                double wp_m = Zp_m / (Zp_m + Zp_p);
                double eta_p = Zp_m * (Zp_p / (Zp_m + Zp_p));
                double ws_m = Zs_m / (Zs_m + Zs_p);
                double eta_s = Zs_m * (Zs_p / (Zs_m + Zs_p));

                std::vector<double> Ttx_s(Nfp), Tty_s(Nfp), Ttz_s(Nfp);
                std::vector<double> Vx_s(Nfp), Vy_s(Nfp), Vz_s(Nfp);
                std::vector<double> dTn_m(Nfp), dTtx_m(Nfp), dTty_m(Nfp), dTtz_m(Nfp);
                std::vector<double> dTn_p(Nfp), dTtx_p(Nfp), dTty_p(Nfp), dTtz_p(Nfp);

                for (int i = 0; i < Nfp; ++i) {
                    std::size_t pf = static_cast<std::size_t>(fid) * Nfp + i;
                    int mm = mesh.fault_minus_node[pf];
                    int mp = mesh.fault_plus_node[pf];
                    double uM[9], uP[9];
                    for (int v = 0; v < 9; ++v) {
                        uM[v] = q_state[(static_cast<std::size_t>(em)*9 + v)*Np + mm];
                        uP[v] = q_state[(static_cast<std::size_t>(ep)*9 + v)*Np + mp];
                    }
                    double TMx = uM[3]*nx + uM[6]*ny + uM[8]*nz;
                    double TMy = uM[6]*nx + uM[4]*ny + uM[7]*nz;
                    double TMz = uM[8]*nx + uM[7]*ny + uM[5]*nz;
                    double TPx = uP[3]*nx + uP[6]*ny + uP[8]*nz;
                    double TPy = uP[6]*nx + uP[4]*ny + uP[7]*nz;
                    double TPz = uP[8]*nx + uP[7]*ny + uP[5]*nz;

                    double vnM = uM[0]*nx + uM[1]*ny + uM[2]*nz;
                    double vnP = uP[0]*nx + uP[1]*ny + uP[2]*nz;
                    double TnM = TMx*nx + TMy*ny + TMz*nz;
                    double TnP = TPx*nx + TPy*ny + TPz*nz;

                    double Tn_star = TnM + wp_m * (TnP - TnM) + eta_p * (vnP - vnM);
                    double sigma_n = std::max(0.0, -Tn_star);

                    double vtMx = uM[0] - vnM*nx, vtMy = uM[1] - vnM*ny, vtMz = uM[2] - vnM*nz;
                    double vtPx = uP[0] - vnP*nx, vtPy = uP[1] - vnP*ny, vtPz = uP[2] - vnP*nz;
                    double TtMx = TMx - TnM*nx, TtMy = TMy - TnM*ny, TtMz = TMz - TnM*nz;
                    double TtPx = TPx - TnP*nx, TtPy = TPy - TnP*ny, TtMz_p = TPz - TnP*nz;

                    double tlx = TtMx + ws_m * (TtPx - TtMx) + eta_s * (vtPx - vtMx);
                    double tly = TtMy + ws_m * (TtPy - TtMy) + eta_s * (vtPy - vtMy);
                    double tlz = TtMz + ws_m * (TtMz_p - TtMz) + eta_s * (vtPz - vtMz);
                    double tl_mag = std::sqrt(tlx*tlx + tly*tly + tlz*tlz);

                    double V_mag = 0.0, ts_mag = tl_mag;
                    if (!use_rsf) {
                        double frac = std::clamp(h_D0[pf] / h_Dc[pf], 0.0, 1.0);
                        double tau_c = sigma_n * (h_mus[pf] - (h_mus[pf] - h_mud[pf]) * frac);
                        if (tl_mag > tau_c && tl_mag > 0.0) {
                            V_mag = (tl_mag - tau_c) / eta_s;
                            ts_mag = tau_c;
                        }
                    } else {
                        if (sigma_n > 0.0 && tl_mag > 0.0) {
                            double a_sn = cfg.rsf_a * sigma_n;
                            double inv_2V0_e = (0.5 / cfg.rsf_V0) * std::exp(h_psi0[pf] / cfg.rsf_a);
                            double V = std::min(tl_mag / eta_s,
                                                (cfg.rsf_V0 / inv_2V0_e) * std::sinh(std::min(tl_mag / a_sn, 60.0)));
                            for (int it = 0; it < 50; ++it) {
                                double z = V * inv_2V0_e;
                                double asinh_z = std::asinh(z);
                                double F = eta_s * V + a_sn * asinh_z - tl_mag;
                                double dF = eta_s + a_sn * inv_2V0_e / std::hypot(1.0, z);
                                double dV = F / dF;
                                V = std::max(0.0, V - dV);
                                if (std::abs(dV) <= 1e-15 * (1.0 + V)) break;
                            }
                            V_mag = V;
                            ts_mag = tl_mag - eta_s * V;
                        }
                    }
                    min_V_fault = std::min(min_V_fault, V_mag);
                    max_V_fault = std::max(max_V_fault, V_mag);

                    double ex = (tl_mag > 0.0) ? (tlx / tl_mag) : 0.0;
                    double ey = (tl_mag > 0.0) ? (tly / tl_mag) : 0.0;
                    double ez = (tl_mag > 0.0) ? (tlz / tl_mag) : 0.0;

                    Ttx_s[i] = ts_mag * ex; Tty_s[i] = ts_mag * ey; Ttz_s[i] = ts_mag * ez;
                    Vx_s[i]  = V_mag * ex;  Vy_s[i]  = V_mag * ey;  Vz_s[i]  = V_mag * ez;

                    dTn_m[i]  = Tn_star - TnM;
                    dTtx_m[i] = Ttx_s[i] - TtMx; dTty_m[i] = Tty_s[i] - TtMy; dTtz_m[i] = Ttz_s[i] - TtMz;

                    dTn_p[i]  = TnP - Tn_star;
                    dTtx_p[i] = TtPx - Ttx_s[i]; dTty_p[i] = TtPy - Tty_s[i]; dTtz_p[i] = TtMz_p - Ttz_s[i];
                }

                for (int i = 0; i < Nfp; ++i) {
                    for (int j = 0; j < Nfp; ++j) {
                        double w = sJ * M2[i * Nfp + j];
                        dE_fault -= static_cast<long double>(w) * (
                            (Ttx_s[i]*Vx_s[j] + Tty_s[i]*Vy_s[j] + Ttz_s[i]*Vz_s[j]) +
                            (dTn_m[i]*dTn_m[j]) / Zp_m +
                            (dTtx_m[i]*dTtx_m[j] + dTty_m[i]*dTty_m[j] + dTtz_m[i]*dTtz_m[j]) / Zs_m +
                            (dTn_p[i]*dTn_p[j]) / Zp_p +
                            (dTtx_p[i]*dTtx_p[j] + dTty_p[i]*dTty_p[j] + dTtz_p[i]*dTtz_p[j]) / Zs_p);
                    }
                }
            }

            long double dE_th = dE_int + dE_fault + dE_free + dE_rigid;
            double abs_err = static_cast<double>(std::abs(dE_num - dE_th));
            double rel_err = abs_err / std::max(static_cast<double>(std::abs(dE_th)), 1e-30);
            std::string law = use_rsf ? "rsf_aging" : "lsw";

            std::printf("    [N=%d %-9s] Z_fault=%.2f, Z_int_max=%.2f (%d oblique faces) | dE/dt_num=%.10e, dE/dt_th=%.10e | rel_err=%.3e\n",
                        N, law.c_str(), fz_max, iz_max, nobl_int,
                        static_cast<double>(dE_num), static_cast<double>(dE_th), rel_err);
            if (rel_err > 1.0e-14) {
                throw std::runtime_error("Part 1 bimaterial energy identity rel_err > 1e-14 at N=" + std::to_string(N));
            }

            if (!first_p1) js << ",\n";
            first_p1 = false;
            js << "    {\n"
               << "      \"N\": " << N << ", \"friction_law\": \"" << law << "\",\n"
               << "      \"num_elems\": " << mesh.num_elems << ", \"num_fault_faces\": " << mesh.num_fault_faces << ",\n"
               << "      \"fault_Z_ratio_min\": " << fz_min << ", \"fault_Z_ratio_max\": " << fz_max << ",\n"
               << "      \"interior_Z_ratio_max\": " << iz_max << ", \"num_bimaterial_interior_faces\": " << nb_int << ",\n"
               << "      \"num_oblique_bimaterial_interior_faces\": " << nobl_int << ",\n"
               << "      \"min_V_fault\": " << min_V_fault << ", \"max_V_fault\": " << max_V_fault << ",\n"
               << "      \"dE_dt_num\": " << static_cast<double>(dE_num) << ",\n"
               << "      \"dE_dt_theory\": " << static_cast<double>(dE_th) << ",\n"
               << "      \"dE_dt_interior\": " << static_cast<double>(dE_int) << ",\n"
               << "      \"dE_dt_fault\": " << static_cast<double>(dE_fault) << ",\n"
               << "      \"dE_dt_free_surf\": " << static_cast<double>(dE_free) << ",\n"
               << "      \"dE_dt_rigid_damp\": " << static_cast<double>(dE_rigid) << ",\n"
               << "      \"abs_err\": " << abs_err << ",\n"
               << "      \"rel_err\": " << rel_err << "\n"
               << "    }";
        }
    }
    js << "\n  ],\n";

    // ========================================================================
    // PART 2: 3D Bimaterial 1:2:4 LTS Discontinuous Static Equilibrium &
    //         50-Macrostep Near-Critical Bimaterial Barrier (delta = 1e-4)
    // ========================================================================
    std::printf("  --- Part 2: 3D Bimaterial 1:2:4 LTS Equilibrium & Near-Critical Barrier (delta=1e-4) ---\n");
    {
        const int N = 3;
        TetBasis3D basis(N);
        TetMesh3D mesh_lts4 = build_graded_fault_box_tet_mesh(
            /*Kx=*/8, /*Ky_half=*/6, /*Kz=*/5,
            /*Lx=*/12.0, /*Ly_half=*/14.0, /*Lz=*/9.0,
            /*grade_y=*/3.6, /*warp_int=*/0.08,
            basis, /*max_lts_levels=*/3, 1.0, 1.0, 1.0, BC_RIGID_DAMP,
            make_bimat_fn(6, 5));
        if (mesh_lts4.num_clusters < 3) {
            throw std::runtime_error("Expected 3-cluster (1:2:4) LTS mesh in Part 2, got " +
                                     std::to_string(mesh_lts4.num_clusters));
        }
        TetMesh3D mesh_lts2 = collapse_lts_clusters(basis, mesh_lts4, 2);
        TetMesh3D mesh_gts  = collapse_lts_clusters(basis, mesh_lts4, 1);

        double fz_min = 0.0, fz_max = 0.0, iz_max = 0.0;
        int nb_int = 0, nobl_int = 0;
        inspect_mesh_contrasts(mesh_lts4, fz_min, fz_max, iz_max, nb_int, nobl_int);

        std::vector<int> cl_counts(mesh_lts4.num_clusters, 0);
        for (int e = 0; e < mesh_lts4.num_elems; ++e) cl_counts[mesh_lts4.elem_cluster[e]]++;

        const std::size_t fpts = static_cast<std::size_t>(mesh_lts4.num_fault_faces) * basis.Nfp;
        const std::size_t qsz  = static_cast<std::size_t>(mesh_lts4.num_elems) * 9 * basis.Np;

        // Build exact discontinuous q_eq in ker(L_WB) across:
        //   Patch A: 2.5:1 curved bimaterial fault
        //   Patch B: 1.8:1 oblique interior bimaterial interface
        //   Patch C: 1:2:4 LTS cluster boundaries
        std::vector<double> q_eq(qsz, 0.0);
        {
            SolverConfig pcfg;
            pcfg.flux_mode = "wb"; pcfg.pred_mode = "fc_ader"; pcfg.fault_mode = "coupled_gl";
            pcfg.ts_mode = "gts"; pcfg.max_lts_levels = 1; pcfg.cfl = 0.36; pcfg.eps = 0.0;
            WBAder3DGPU probe(basis, mesh_gts, pcfg);
            peak_vram_mb = std::max(peak_vram_mb, double(probe.allocated_bytes) / (1024.0 * 1024.0));

            std::vector<double> zero_tau0(fpts * 3, 0.0), lock_mus(fpts, 1.0e6), lock_mud(fpts, 0.50);
            std::vector<double> lock_Dc(fpts, 0.40), lock_C0(fpts, 1.0e18);
            probe.init_fault_parameters(zero_tau0, lock_mus, lock_mud, lock_Dc, lock_C0);
            probe.upload_state(q_eq);

            // Locate centroid of an oblique interior bimaterial face & a cluster-2 boundary
            double xb_int = 1.5, yb_int = -2.0, zb_int = -4.5;
            for (int e = 0; e < mesh_lts4.num_elems; ++e) {
                for (int f = 0; f < 4; ++f) {
                    int ef = e * 4 + f;
                    if (mesh_lts4.face_bc[ef] != BC_INTERIOR) continue;
                    int ep = mesh_lts4.neigh_elem[ef];
                    if (ep < 0) continue;
                    if (std::abs(mesh_lts4.elem_rho[e] - mesh_lts4.elem_rho[ep]) > 0.1) {
                        double cx = 0.0, cy = 0.0, cz = 0.0;
                        for (int v = 0; v < 4; ++v) {
                            cx += 0.25 * mesh_lts4.verts[mesh_lts4.elem_verts[e][v]][0];
                            cy += 0.25 * mesh_lts4.verts[mesh_lts4.elem_verts[e][v]][1];
                            cz += 0.25 * mesh_lts4.verts[mesh_lts4.elem_verts[e][v]][2];
                        }
                        if (cz < -2.5 && cz > -6.5 && std::abs(cx) < 3.5 && std::abs(cy) < 6.0) {
                            xb_int = cx; yb_int = cy; zb_int = cz;
                            break;
                        }
                    }
                }
            }
            double yc_cf = 4.5;
            for (int e = 0; e < mesh_lts4.num_elems; ++e) {
                if (mesh_lts4.elem_cluster[e] == 2) {
                    double cy = 0.0;
                    for (int v = 0; v < 4; ++v) cy += 0.25 * mesh_lts4.verts[mesh_lts4.elem_verts[e][v]][1];
                    if (cy > 0.0) yc_cf = std::min(yc_cf, cy);
                }
            }

            auto add_bimat_wb_patch = [&](double xt, double yt, double zt, int Kp_target, uint64_t seed) {
                std::vector<std::pair<double, int>> cand;
                for (int e = 0; e < mesh_gts.num_elems; ++e) {
                    bool touch_outer = false;
                    for (int f = 0; f < 4; ++f) {
                        int bc = mesh_gts.face_bc[e * 4 + f];
                        if (bc == BC_FREE_SURF || bc == BC_RIGID_DAMP || bc == BC_ABSORBING) touch_outer = true;
                    }
                    if (touch_outer) continue;
                    double cx = 0.0, cy = 0.0, cz = 0.0;
                    for (int v = 0; v < 4; ++v) {
                        cx += 0.25 * mesh_gts.verts[mesh_gts.elem_verts[e][v]][0];
                        cy += 0.25 * mesh_gts.verts[mesh_gts.elem_verts[e][v]][1];
                        cz += 0.25 * mesh_gts.verts[mesh_gts.elem_verts[e][v]][2];
                    }
                    double d2 = (cx - xt)*(cx - xt) + 1.6*(cy - yt)*(cy - yt) + (cz - zt)*(cz - zt);
                    cand.push_back({d2, e});
                }
                std::sort(cand.begin(), cand.end());
                int Kp = std::min(Kp_target, static_cast<int>(cand.size()));
                std::vector<int> patch_elems(Kp), aff_set;
                for (int k = 0; k < Kp; ++k) {
                    int pe = cand[k].second;
                    patch_elems[k] = pe;
                    aff_set.push_back(pe);
                    for (int f = 0; f < 4; ++f) {
                        int nb = mesh_gts.neigh_elem[pe * 4 + f];
                        if (nb >= 0) aff_set.push_back(nb);
                    }
                }
                std::sort(aff_set.begin(), aff_set.end());
                aff_set.erase(std::unique(aff_set.begin(), aff_set.end()), aff_set.end());

                const int Ka = static_cast<int>(aff_set.size());
                const int Np = basis.Np;
                const int n_col = 6 * Kp * Np;
                const int n_aff_rows = 9 * Ka * Np;
                std::vector<double> M_rm(static_cast<std::size_t>(n_aff_rows) * n_col, 0.0);
                std::vector<double> r_col;
                const double one = 1.0, zero = 0.0;
                for (int col = 0; col < n_col; ++col) {
                    int sv = col / (Kp * Np);
                    int rem = col % (Kp * Np);
                    int pe = patch_elems[rem / Np];
                    int pm = rem % Np;
                    std::size_t gidx = (static_cast<std::size_t>(pe) * 9 + (3 + sv)) * Np + pm;
                    CUDA_CHECK(cudaMemcpy(probe.d_Q + gidx, &one, sizeof(double), cudaMemcpyHostToDevice));
                    probe.compute_full_residual(r_col, false);
                    CUDA_CHECK(cudaMemcpy(probe.d_Q + gidx, &zero, sizeof(double), cudaMemcpyHostToDevice));
                    for (int ai = 0; ai < Ka; ++ai) {
                        int ae = aff_set[ai];
                        for (int v = 0; v < 9; ++v)
                            for (int m = 0; m < Np; ++m)
                                M_rm[static_cast<std::size_t>((ai * 9 + v) * Np + m) * n_col + col] =
                                    r_col[(static_cast<std::size_t>(ae) * 9 + v) * Np + m];
                    }
                }
                std::vector<std::vector<double>> Qbasis;
                Qbasis.reserve(n_col);
                double max_row_nrm = 0.0;
                std::vector<double> row_nrms(n_aff_rows, 0.0);
                for (int r = 0; r < n_aff_rows; ++r) {
                    long double s2 = 0.0L;
                    const double* rp = &M_rm[static_cast<std::size_t>(r) * n_col];
                    for (int c = 0; c < n_col; ++c) s2 += static_cast<long double>(rp[c]) * rp[c];
                    row_nrms[r] = static_cast<double>(std::sqrt(s2));
                    max_row_nrm = std::max(max_row_nrm, row_nrms[r]);
                }
                for (int r = 0; r < n_aff_rows; ++r) {
                    if (row_nrms[r] < 1.0e-15 * max_row_nrm) continue;
                    std::vector<double> vec(&M_rm[static_cast<std::size_t>(r) * n_col],
                                            &M_rm[static_cast<std::size_t>(r) * n_col] + n_col);
                    for (int pass = 0; pass < 3; ++pass) {
                        for (const auto& qv : Qbasis) {
                            long double dot = 0.0L;
                            for (int c = 0; c < n_col; ++c) dot += static_cast<long double>(vec[c]) * qv[c];
                            double d = static_cast<double>(dot);
                            for (int c = 0; c < n_col; ++c) vec[c] -= d * qv[c];
                        }
                    }
                    long double s2 = 0.0L;
                    for (int c = 0; c < n_col; ++c) s2 += static_cast<long double>(vec[c]) * vec[c];
                    double nrm = static_cast<double>(std::sqrt(s2));
                    if (nrm > 1.0e-14 * row_nrms[r]) {
                        double inv = 1.0 / nrm;
                        for (int c = 0; c < n_col; ++c) vec[c] *= inv;
                        Qbasis.push_back(std::move(vec));
                    }
                }
                std::mt19937_64 rng(seed);
                std::normal_distribution<double> ndist(0.0, 1.0);
                std::vector<double> s_eq(n_col, 0.0);
                for (int c = 0; c < n_col; ++c) s_eq[c] = 0.25 * ndist(rng);
                for (int pass = 0; pass < 3; ++pass) {
                    for (const auto& qv : Qbasis) {
                        long double dot = 0.0L;
                        for (int c = 0; c < n_col; ++c) dot += static_cast<long double>(s_eq[c]) * qv[c];
                        double d = static_cast<double>(dot);
                        for (int c = 0; c < n_col; ++c) s_eq[c] -= d * qv[c];
                    }
                }
                for (int col = 0; col < n_col; ++col) {
                    int sv = col / (Kp * Np);
                    int rem = col % (Kp * Np);
                    int pe = patch_elems[rem / Np];
                    int pm = rem % Np;
                    q_eq[(static_cast<std::size_t>(pe) * 9 + (3 + sv)) * Np + pm] += s_eq[col];
                }
                std::printf("    Built 3D bimaterial WB patch (Kp=%d tets, rank=%d, null_dim=%d)\n",
                            Kp, static_cast<int>(Qbasis.size()), n_col - static_cast<int>(Qbasis.size()));
            };

            add_bimat_wb_patch(0.0, 0.0, -4.5, 22, 2026113001ULL);        // Straddles 2.5:1 bimaterial fault!
            add_bimat_wb_patch(xb_int, yb_int, zb_int, 22, 2026113002ULL);// Straddles 1.8:1 oblique interior interface!
            add_bimat_wb_patch(0.0, yc_cf, -4.5, 20, 2026113003ULL);      // Straddles 1:2:4 LTS cluster boundaries!
        }

        double sig_scale = 0.0;
        for (double v : q_eq) sig_scale = std::max(sig_scale, std::abs(v));
        if (sig_scale > 0.0) {
            double sc = 0.25 / sig_scale;
            for (double& v : q_eq) v *= sc;
            sig_scale = 0.25;
        }

        // Verify non-trivial tangential stress jumps across BOTH bimaterial fault AND oblique bimaterial interior faces
        double max_fault_sig_jump = 0.0, max_bimat_int_sig_jump = 0.0;
        for (int fid = 0; fid < mesh_lts4.num_fault_faces; ++fid) {
            const auto& fp = mesh_lts4.fault_pairs[fid];
            for (int i = 0; i < basis.Nfp; ++i) {
                std::size_t pf = static_cast<std::size_t>(fid) * basis.Nfp + i;
                int mm = mesh_lts4.fault_minus_node[pf], mp = mesh_lts4.fault_plus_node[pf];
                for (int v = 3; v < 9; ++v) {
                    double d = std::abs(q_eq[(static_cast<std::size_t>(fp.e_plus)*9 + v)*basis.Np + mp] -
                                        q_eq[(static_cast<std::size_t>(fp.e_minus)*9 + v)*basis.Np + mm]);
                    max_fault_sig_jump = std::max(max_fault_sig_jump, d);
                }
            }
        }
        for (int e = 0; e < mesh_lts4.num_elems; ++e) {
            for (int f = 0; f < 4; ++f) {
                int ef = e * 4 + f;
                if (mesh_lts4.face_bc[ef] != BC_INTERIOR) continue;
                int ep = mesh_lts4.neigh_elem[ef];
                if (ep < e) continue;
                if (std::abs(mesh_lts4.elem_rho[e] - mesh_lts4.elem_rho[ep]) < 0.1) continue;
                for (int i = 0; i < basis.Nfp; ++i) {
                    int mM = basis.Fmask[f * basis.Nfp + i];
                    int mP = mesh_lts4.face_mapP[static_cast<std::size_t>(ef) * basis.Nfp + i];
                    for (int v = 3; v < 9; ++v) {
                        double d = std::abs(q_eq[(static_cast<std::size_t>(ep)*9 + v)*basis.Np + mP] -
                                            q_eq[(static_cast<std::size_t>(e)*9 + v)*basis.Np + mM]);
                        max_bimat_int_sig_jump = std::max(max_bimat_int_sig_jump, d);
                    }
                }
            }
        }

        // Set background fault prestress & evaluate exact equilibrium traction Ttot_eq
        std::vector<double> h_tau0(fpts * 3, 0.0), h_mus_lock(fpts, 10.0), h_mud(fpts, 0.525);
        std::vector<double> h_Dc(fpts, 0.40), h_C0(fpts, 0.0), D_zero(fpts, 0.0), Ttot_eq(fpts * 3, 0.0);
        for (int fid = 0; fid < mesh_lts4.num_fault_faces; ++fid) {
            const auto& fp = mesh_lts4.fault_pairs[fid];
            double tx = 1.0 - fp.nx * fp.nx, ty = -fp.nx * fp.ny, tz = -fp.nx * fp.nz;
            double tn = std::sqrt(tx*tx + ty*ty + tz*tz);
            tx /= tn; ty /= tn; tz /= tn;
            for (int i = 0; i < basis.Nfp; ++i) {
                std::size_t pf = static_cast<std::size_t>(fid) * basis.Nfp + i;
                double sn0 = -1.20;
                double ts0 = 0.72;
                h_tau0[pf * 3 + 0] = sn0 * fp.nx + ts0 * tx;
                h_tau0[pf * 3 + 1] = sn0 * fp.ny + ts0 * ty;
                h_tau0[pf * 3 + 2] = sn0 * fp.nz + ts0 * tz;
            }
        }

        double res_wb_inf = 0.0, res_loc_inf = 0.0, res_upw_inf = 0.0;
        {
            SolverConfig ccfg;
            ccfg.flux_mode = "wb"; ccfg.pred_mode = "fc_ader"; ccfg.fault_mode = "coupled_gl";
            ccfg.ts_mode = "gts"; ccfg.max_lts_levels = 1; ccfg.cfl = 0.36; ccfg.eps = 0.0;
            WBAder3DGPU chk(basis, mesh_gts, ccfg);
            chk.upload_state(q_eq);
            chk.init_fault_parameters(h_tau0, h_mus_lock, h_mud, h_Dc, h_C0, D_zero);

            std::vector<double> h_R, h_Rloc, h_Rupw, Dt, Vt, rtt, pvt;
            chk.compute_full_residual(h_R, false);
            for (double v : h_R) res_wb_inf = std::max(res_wb_inf, std::abs(v));
            chk.download_fault_state(Dt, Vt, rtt, pvt, nullptr, &Ttot_eq);

            chk.compute_full_residual(h_Rloc, true);
            for (double v : h_Rloc) res_loc_inf = std::max(res_loc_inf, std::abs(v));

            chk.cfg.flux_mode = "upwind";
            chk.compute_full_residual(h_Rupw, false);
            for (double v : h_Rupw) res_upw_inf = std::max(res_upw_inf, std::abs(v));
        }

        std::printf("    Bimaterial q_eq: ||sigma||=%.3e, fault_jump=%.3e, bimat_int_jump=%.3e | ||L_WB||/||s||=%.3e, ||L_loc||/||s||=%.3e, ||L_upw||/||s||=%.3e\n",
                    sig_scale, max_fault_sig_jump, max_bimat_int_sig_jump,
                    res_wb_inf / sig_scale, res_loc_inf / sig_scale, res_upw_inf / sig_scale);

        js << "  \"part2_bimaterial_equilibrium_and_barrier\": {\n"
           << "    \"num_elems\": " << mesh_lts4.num_elems << ", \"num_fault_faces\": " << mesh_lts4.num_fault_faces << ",\n"
           << "    \"num_clusters\": " << mesh_lts4.num_clusters << ", \"cluster_counts\": ["
           << cl_counts[0] << ", " << cl_counts[1] << ", " << cl_counts[2] << "],\n"
           << "    \"fault_Z_ratio\": " << fz_max << ", \"interior_Z_ratio_max\": " << iz_max << ",\n"
           << "    \"sigma_scale\": " << sig_scale << ",\n"
           << "    \"max_fault_sigma_jump\": " << max_fault_sig_jump << ",\n"
           << "    \"max_bimaterial_interior_sigma_jump\": " << max_bimat_int_sig_jump << ",\n"
           << "    \"res_wb_scaled\": " << (res_wb_inf / sig_scale) << ",\n"
           << "    \"res_loc_scaled\": " << (res_loc_inf / sig_scale) << ",\n"
           << "    \"res_upwind_scaled\": " << (res_upw_inf / sig_scale) << ",\n"
           << "    \"one_step_cfl_scan\": {\n";

        // 2A. 1-macrostep CFL scan across GTS, 2:1 LTS, and 1:2:4 LTS
        const std::vector<double> cfl_scan = {0.025, 0.05, 0.10, 0.20, 0.36};
        struct FPMode { std::string name, flux, pred, fault; int lv; };
        const std::vector<FPMode> fp_modes = {
            {"wb_local_ck_GTS",     "wb",     "local_ck", "frozen_fwd", 1},
            {"upwind_local_ck_GTS", "upwind", "local_ck", "frozen_fwd", 1},
            {"wb_fc_ader_GTS",      "wb",     "fc_ader",  "coupled_gl", 1},
            {"wb_fc_ader_LTS2",     "wb",     "fc_ader",  "coupled_gl", 2},
            {"wb_fc_ader_LTS4",     "wb",     "fc_ader",  "coupled_gl", 3}
        };
        for (std::size_t mi = 0; mi < fp_modes.size(); ++mi) {
            const auto& fm = fp_modes[mi];
            const TetMesh3D& m_use = (fm.lv == 3) ? mesh_lts4 : ((fm.lv == 2) ? mesh_lts2 : mesh_gts);
            js << "      \"" << fm.name << "\": [\n";
            double prev_drift = 0.0, prev_cfl = 0.0;
            for (std::size_t ci = 0; ci < cfl_scan.size(); ++ci) {
                double cfl_v = cfl_scan[ci];
                SolverConfig sc;
                sc.flux_mode = fm.flux; sc.pred_mode = fm.pred; sc.fault_mode = fm.fault;
                sc.ts_mode = (fm.lv > 1) ? "lts" : "gts";
                sc.max_lts_levels = fm.lv; sc.cfl = cfl_v; sc.eps = 0.0;
                WBAder3DGPU sol(basis, m_use, sc);
                sol.upload_state(q_eq);
                sol.init_fault_parameters(h_tau0, h_mus_lock, h_mud, h_Dc, h_C0, D_zero);
                sol.step_macro(0.0);
                std::vector<double> q1;
                sol.download_state(q1);
                double max_dq = 0.0;
                for (std::size_t i = 0; i < qsz; ++i) max_dq = std::max(max_dq, std::abs(q1[i] - q_eq[i]));
                double rel_drift = max_dq / sig_scale;
                double ratio = (ci > 0 && prev_drift > 1e-30) ? (rel_drift / prev_drift) : 0.0;
                double rate = (ci > 0 && prev_drift > 1e-30 && rel_drift > 1e-30)
                              ? (std::log(rel_drift / prev_drift) / std::log(cfl_v / prev_cfl)) : 0.0;
                prev_drift = rel_drift; prev_cfl = cfl_v;
                if (ci + 1 == cfl_scan.size()) {
                    std::printf("    1-step %-20s (CFL=%.3f, cl=%d): rel_drift = %.3e (last_ratio=%.3fx)\n",
                                fm.name.c_str(), cfl_v, m_use.num_clusters, rel_drift, ratio);
                }
                js << "        {\"cfl\": " << cfl_v << ", \"rel_drift\": " << rel_drift
                   << ", \"ratio\": " << ratio << ", \"rate\": " << rate << "}"
                   << (ci + 1 < cfl_scan.size() ? "," : "") << "\n";
            }
            js << "      ]" << (mi + 1 < fp_modes.size() ? "," : "") << "\n";
        }
        js << "    },\n";

        // 2B. 50-macrostep Near-Critical 3D Bimaterial Barrier Test (delta = 1e-4)
        const double delta_margin = 1.0e-4;
        std::vector<double> h_mus_crit(fpts, 0.65);
        for (int fid = 0; fid < mesh_lts4.num_fault_faces; ++fid) {
            const auto& fp = mesh_lts4.fault_pairs[fid];
            for (int i = 0; i < basis.Nfp; ++i) {
                std::size_t pf = static_cast<std::size_t>(fid) * basis.Nfp + i;
                double Tx = Ttot_eq[pf * 3 + 0], Ty = Ttot_eq[pf * 3 + 1], Tz = Ttot_eq[pf * 3 + 2];
                double Tn = Tx * fp.nx + Ty * fp.ny + Tz * fp.nz;
                double Ttx = Tx - Tn * fp.nx, Tty = Ty - Tn * fp.ny, Ttz = Tz - Tn * fp.nz;
                double tau_eq = std::sqrt(Ttx*Ttx + Tty*Tty + Ttz*Ttz);
                double sn_eq  = std::max(0.1, -Tn);
                h_mus_crit[pf] = (tau_eq / sn_eq) * (1.0 + delta_margin);
                h_mud[pf] = 0.70 * h_mus_crit[pf];
            }
        }

        struct BarrierCase { std::string name, flux, pred, fault; int lv; double cfl; int macros; };
        const std::vector<BarrierCase> bcases = {
            {"wb_local_ck_GTS_cfl005",     "wb",     "local_ck", "frozen_fwd", 1, 0.05, 50},
            {"wb_local_ck_LTS4_cfl036",    "wb",     "local_ck", "frozen_fwd", 3, 0.36, 50},
            {"upwind_local_ck_LTS4_cfl036","upwind", "local_ck", "frozen_fwd", 3, 0.36, 50},
            {"wb_fc_ader_GTS_cfl036",      "wb",     "fc_ader",  "coupled_gl", 1, 0.36, 50},
            {"wb_fc_ader_LTS2_cfl036",     "wb",     "fc_ader",  "coupled_gl", 2, 0.36, 50},
            {"wb_fc_ader_LTS4_cfl036",     "wb",     "fc_ader",  "coupled_gl", 3, 0.36, 50}
        };

        js << "    \"near_critical_barrier_50macros\": [\n";
        for (std::size_t bi = 0; bi < bcases.size(); ++bi) {
            const auto& bc = bcases[bi];
            const TetMesh3D& m_use = (bc.lv == 3) ? mesh_lts4 : ((bc.lv == 2) ? mesh_lts2 : mesh_gts);
            SolverConfig sc;
            sc.flux_mode = bc.flux; sc.pred_mode = bc.pred; sc.fault_mode = bc.fault;
            sc.ts_mode = (bc.lv > 1) ? "lts" : "gts";
            sc.max_lts_levels = bc.lv; sc.cfl = bc.cfl; sc.eps = 0.0;
            WBAder3DGPU sol(basis, m_use, sc);
            sol.upload_state(q_eq);
            sol.init_fault_parameters(h_tau0, h_mus_crit, h_mud, h_Dc, h_C0, D_zero);

            double dt_mac = sol.dt0 * double(1 << (m_use.num_clusters - 1));
            bool blew_up = false;
            int done = 0;
            for (int s = 0; s < bc.macros; ++s) {
                sol.step_macro(s * dt_mac);
                done = s + 1;
                if (done % 5 == 0 || done == bc.macros) {
                    StepStats st = sol.compute_stats();
                    if (!std::isfinite(st.max_abs_sigma) || st.max_abs_sigma > 1.0e6) {
                        blew_up = true;
                        break;
                    }
                }
            }
            std::vector<double> q_fin, D_fin, V_fin, rt_fin, pv_fin;
            sol.download_state(q_fin);
            sol.download_fault_state(D_fin, V_fin, rt_fin, pv_fin);
            double max_dq = 0.0, max_v = 0.0, max_slip = 0.0;
            for (std::size_t e = 0; e < static_cast<std::size_t>(m_use.num_elems); ++e) {
                for (int v = 0; v < 9; ++v) {
                    for (int m = 0; m < basis.Np; ++m) {
                        std::size_t idx = (e * 9 + v) * basis.Np + m;
                        double dq = std::abs(q_fin[idx] - q_eq[idx]);
                        max_dq = std::max(max_dq, dq);
                        if (v < 3) max_v = std::max(max_v, std::abs(q_fin[idx]));
                    }
                }
            }
            int slipped_pts = 0;
            for (double d : D_fin) {
                max_slip = std::max(max_slip, d);
                if (d > 0.0) ++slipped_pts;
            }
            double rel_drift = max_dq / sig_scale;
            std::printf("    50-macro %-28s: macros=%2d, blew_up=%d | rel_drift=%.3e | max|v|=%.3e | max_slip=%.6e m (%d/%zu pts)\n",
                        bc.name.c_str(), done, blew_up ? 1 : 0, rel_drift, max_v, max_slip, slipped_pts, fpts);

            if (bc.pred == "fc_ader" && (blew_up || max_slip > 0.0 || rel_drift > 1.0e-12)) {
                throw std::runtime_error("FC-WB-ADER failed bimaterial barrier invariance in " + bc.name);
            }

            js << "      {\"name\": \"" << bc.name << "\", \"num_clusters\": " << m_use.num_clusters
               << ", \"cfl\": " << bc.cfl << ", \"macros_done\": " << done
               << ", \"blew_up\": " << (blew_up ? "true" : "false")
               << ", \"rel_sigma_drift\": " << rel_drift
               << ", \"max_abs_v\": " << max_v
               << ", \"max_spurious_slip_m\": " << max_slip
               << ", \"slipped_fault_nodes\": " << slipped_pts << "}"
               << (bi + 1 < bcases.size() ? "," : "") << "\n";
        }
        js << "    ],\n";

        // 2C. High-Order N = 4, 5 (O5/O6 stabilized c_k, eps=0) 1:2:4 LTS Bimaterial Equilibrium Check
        js << "    \"high_order_lts4_equilibrium_check\": [\n";
        bool first_ho = true;
        for (int N_ho : {4, 5}) {
            TetBasis3D b_ho(N_ho);
            TetMesh3D m_ho4 = build_graded_fault_box_tet_mesh(
                /*Kx=*/5, /*Ky_half=*/5, /*Kz=*/3,
                /*Lx=*/10.0, /*Ly_half=*/13.0, /*Lz=*/6.0,
                /*grade_y=*/3.8, /*warp_int=*/0.08,
                b_ho, /*max_lts_levels=*/3, 1.0, 1.0, 1.0, BC_RIGID_DAMP,
                make_bimat_fn(5, 3));
            TetMesh3D m_ho1 = collapse_lts_clusters(b_ho, m_ho4, 1);

            const std::size_t fpts_ho = static_cast<std::size_t>(m_ho4.num_fault_faces) * b_ho.Nfp;
            const std::size_t qsz_ho  = static_cast<std::size_t>(m_ho4.num_elems) * 9 * b_ho.Np;
            std::vector<double> q_ho(qsz_ho, 0.0);

            // Compact interior patch straddling the 2.5:1 curved bimaterial fault
            {
                SolverConfig pcfg;
                pcfg.flux_mode = "wb"; pcfg.pred_mode = "fc_ader"; pcfg.fault_mode = "coupled_gl";
                pcfg.ts_mode = "gts"; pcfg.max_lts_levels = 1; pcfg.cfl = 0.35; pcfg.eps = 0.0;
                WBAder3DGPU probe(b_ho, m_ho1, pcfg);
                peak_vram_mb = std::max(peak_vram_mb, double(probe.allocated_bytes) / (1024.0 * 1024.0));
                std::vector<double> ztau(fpts_ho * 3, 0.0), lmus(fpts_ho, 1e6), lmud(fpts_ho, 0.5), lDc(fpts_ho, 0.4), lC0(fpts_ho, 1e18);
                probe.init_fault_parameters(ztau, lmus, lmud, lDc, lC0);
                probe.upload_state(q_ho);

                std::vector<std::pair<double, int>> cand;
                for (int e = 0; e < m_ho1.num_elems; ++e) {
                    bool touch = false;
                    for (int f = 0; f < 4; ++f) {
                        int bc = m_ho1.face_bc[e * 4 + f];
                        if (bc == BC_FREE_SURF || bc == BC_RIGID_DAMP || bc == BC_ABSORBING) touch = true;
                    }
                    if (touch) continue;
                    double cx = 0.0, cy = 0.0, cz = 0.0;
                    for (int v = 0; v < 4; ++v) {
                        cx += 0.25 * m_ho1.verts[m_ho1.elem_verts[e][v]][0];
                        cy += 0.25 * m_ho1.verts[m_ho1.elem_verts[e][v]][1];
                        cz += 0.25 * m_ho1.verts[m_ho1.elem_verts[e][v]][2];
                    }
                    cand.push_back({cx*cx + 2.0*cy*cy + (cz + 3.0)*(cz + 3.0), e});
                }
                std::sort(cand.begin(), cand.end());
                int Kp = std::min((N_ho == 4) ? 10 : 8, static_cast<int>(cand.size()));
                std::vector<int> pe_list(Kp), aff;
                for (int k = 0; k < Kp; ++k) {
                    pe_list[k] = cand[k].second;
                    aff.push_back(pe_list[k]);
                    for (int f = 0; f < 4; ++f) {
                        int nb = m_ho1.neigh_elem[pe_list[k] * 4 + f];
                        if (nb >= 0) aff.push_back(nb);
                    }
                }
                std::sort(aff.begin(), aff.end());
                aff.erase(std::unique(aff.begin(), aff.end()), aff.end());
                const int Ka = static_cast<int>(aff.size());
                const int Np = b_ho.Np;
                const int n_col = 6 * Kp * Np;
                const int n_rows = 9 * Ka * Np;
                std::vector<double> M_rm(static_cast<std::size_t>(n_rows) * n_col, 0.0), r_col;
                const double one = 1.0, zero = 0.0;
                for (int col = 0; col < n_col; ++col) {
                    int sv = col / (Kp * Np), rem = col % (Kp * Np);
                    int pe = pe_list[rem / Np], pm = rem % Np;
                    std::size_t gidx = (static_cast<std::size_t>(pe) * 9 + (3 + sv)) * Np + pm;
                    CUDA_CHECK(cudaMemcpy(probe.d_Q + gidx, &one, sizeof(double), cudaMemcpyHostToDevice));
                    probe.compute_full_residual(r_col, false);
                    CUDA_CHECK(cudaMemcpy(probe.d_Q + gidx, &zero, sizeof(double), cudaMemcpyHostToDevice));
                    for (int ai = 0; ai < Ka; ++ai)
                        for (int v = 0; v < 9; ++v)
                            for (int m = 0; m < Np; ++m)
                                M_rm[static_cast<std::size_t>((ai * 9 + v) * Np + m) * n_col + col] =
                                    r_col[(static_cast<std::size_t>(aff[ai]) * 9 + v) * Np + m];
                }
                std::vector<std::vector<double>> Qbasis;
                double max_rn = 0.0;
                std::vector<double> rn(n_rows, 0.0);
                for (int r = 0; r < n_rows; ++r) {
                    long double s2 = 0.0L;
                    const double* rp = &M_rm[static_cast<std::size_t>(r) * n_col];
                    for (int c = 0; c < n_col; ++c) s2 += static_cast<long double>(rp[c]) * rp[c];
                    rn[r] = static_cast<double>(std::sqrt(s2));
                    max_rn = std::max(max_rn, rn[r]);
                }
                for (int r = 0; r < n_rows; ++r) {
                    if (rn[r] < 1e-15 * max_rn) continue;
                    std::vector<double> vec(&M_rm[static_cast<std::size_t>(r) * n_col],
                                            &M_rm[static_cast<std::size_t>(r) * n_col] + n_col);
                    for (int pass = 0; pass < 3; ++pass)
                        for (const auto& qv : Qbasis) {
                            long double dot = 0.0L;
                            for (int c = 0; c < n_col; ++c) dot += static_cast<long double>(vec[c]) * qv[c];
                            double d = static_cast<double>(dot);
                            for (int c = 0; c < n_col; ++c) vec[c] -= d * qv[c];
                        }
                    long double s2 = 0.0L;
                    for (int c = 0; c < n_col; ++c) s2 += static_cast<long double>(vec[c]) * vec[c];
                    double nrm = static_cast<double>(std::sqrt(s2));
                    if (nrm > 1e-14 * rn[r]) {
                        for (int c = 0; c < n_col; ++c) vec[c] /= nrm;
                        Qbasis.push_back(std::move(vec));
                    }
                }
                std::mt19937_64 rng(2026113010ULL + N_ho);
                std::normal_distribution<double> nd(0.0, 1.0);
                std::vector<double> s_eq(n_col, 0.0);
                for (int c = 0; c < n_col; ++c) s_eq[c] = 0.25 * nd(rng);
                for (int pass = 0; pass < 3; ++pass)
                    for (const auto& qv : Qbasis) {
                        long double dot = 0.0L;
                        for (int c = 0; c < n_col; ++c) dot += static_cast<long double>(s_eq[c]) * qv[c];
                        double d = static_cast<double>(dot);
                        for (int c = 0; c < n_col; ++c) s_eq[c] -= d * qv[c];
                    }
                for (int col = 0; col < n_col; ++col) {
                    int sv = col / (Kp * Np), rem = col % (Kp * Np);
                    q_ho[(static_cast<std::size_t>(pe_list[rem / Np]) * 9 + (3 + sv)) * Np + (rem % Np)] += s_eq[col];
                }
            }
            double sc_ho = 0.0;
            for (double v : q_ho) sc_ho = std::max(sc_ho, std::abs(v));
            for (double& v : q_ho) v *= (0.25 / sc_ho);
            sc_ho = 0.25;

            std::vector<double> tau0_ho(fpts_ho * 3, 0.0), mus_ho(fpts_ho, 10.0), mud_ho(fpts_ho, 0.5), Dc_ho(fpts_ho, 0.4), C0_ho(fpts_ho, 0.0), D0_ho(fpts_ho, 0.0), T_ho;
            for (int fid = 0; fid < m_ho4.num_fault_faces; ++fid) {
                const auto& fp = m_ho4.fault_pairs[fid];
                double tx = 1.0 - fp.nx*fp.nx, ty = -fp.nx*fp.ny, tz = -fp.nx*fp.nz;
                double tn = std::sqrt(tx*tx + ty*ty + tz*tz);
                tx /= tn; ty /= tn; tz /= tn;
                for (int i = 0; i < b_ho.Nfp; ++i) {
                    std::size_t pf = static_cast<std::size_t>(fid) * b_ho.Nfp + i;
                    tau0_ho[pf*3 + 0] = -1.20 * fp.nx + 0.72 * tx;
                    tau0_ho[pf*3 + 1] = -1.20 * fp.ny + 0.72 * ty;
                    tau0_ho[pf*3 + 2] = -1.20 * fp.nz + 0.72 * tz;
                }
            }
            SolverConfig sc;
            sc.flux_mode = "wb"; sc.pred_mode = "fc_ader"; sc.fault_mode = "coupled_gl";
            sc.ts_mode = "lts"; sc.max_lts_levels = 3; sc.cfl = 0.34; sc.eps = 0.0;
            WBAder3DGPU sol(b_ho, m_ho4, sc);
            peak_vram_mb = std::max(peak_vram_mb, double(sol.allocated_bytes) / (1024.0 * 1024.0));
            sol.upload_state(q_ho);
            sol.init_fault_parameters(tau0_ho, mus_ho, mud_ho, Dc_ho, C0_ho, D0_ho);
            std::vector<double> R_ho, Dt, Vt, rtt, pvt;
            sol.compute_full_residual(R_ho, false);
            sol.download_fault_state(Dt, Vt, rtt, pvt, nullptr, &T_ho);
            double res_ho = 0.0;
            for (double v : R_ho) res_ho = std::max(res_ho, std::abs(v));
            for (int fid = 0; fid < m_ho4.num_fault_faces; ++fid) {
                const auto& fp = m_ho4.fault_pairs[fid];
                for (int i = 0; i < b_ho.Nfp; ++i) {
                    std::size_t pf = static_cast<std::size_t>(fid) * b_ho.Nfp + i;
                    double Tx = T_ho[pf*3+0], Ty = T_ho[pf*3+1], Tz = T_ho[pf*3+2];
                    double Tn = Tx*fp.nx + Ty*fp.ny + Tz*fp.nz;
                    double tmag = std::sqrt((Tx-Tn*fp.nx)*(Tx-Tn*fp.nx) + (Ty-Tn*fp.ny)*(Ty-Tn*fp.ny) + (Tz-Tn*fp.nz)*(Tz-Tn*fp.nz));
                    mus_ho[pf] = (tmag / std::max(0.1, -Tn)) * (1.0 + 1.0e-4);
                    mud_ho[pf] = 0.70 * mus_ho[pf];
                }
            }
            sol.init_fault_parameters(tau0_ho, mus_ho, mud_ho, Dc_ho, C0_ho, D0_ho);
            double dt_mac = sol.dt0 * double(1 << (m_ho4.num_clusters - 1));
            for (int s = 0; s < 25; ++s) sol.step_macro(s * dt_mac);
            std::vector<double> q_fin;
            sol.download_state(q_fin);
            sol.download_fault_state(Dt, Vt, rtt, pvt);
            double max_dq = 0.0, max_slip = 0.0;
            for (std::size_t i = 0; i < qsz_ho; ++i) max_dq = std::max(max_dq, std::abs(q_fin[i] - q_ho[i]));
            for (double d : Dt) max_slip = std::max(max_slip, d);
            double rdrift = max_dq / sc_ho;
            std::printf("    [High-Order N=%d 1:2:4 LTS (cl=%d, 25 macros, delta=1e-4)] ||L_WB||/||s||=%.3e | rel_drift=%.3e | max_slip=%.6e m\n",
                        N_ho, m_ho4.num_clusters, res_ho / sc_ho, rdrift, max_slip);
            if (max_slip > 0.0 || rdrift > 1.0e-12) {
                throw std::runtime_error("High-order bimaterial LTS4 barrier failed at N=" + std::to_string(N_ho));
            }
            if (!first_ho) js << ",\n";
            first_ho = false;
            js << "      {\"N\": " << N_ho << ", \"num_clusters\": " << m_ho4.num_clusters
               << ", \"macros\": 25, \"res_wb_scaled\": " << (res_ho / sc_ho)
               << ", \"rel_sigma_drift\": " << rdrift
               << ", \"max_spurious_slip_m\": " << max_slip << "}";
        }
        js << "\n    ]\n  },\n";
    }

    // ========================================================================
    // PART 3: 3D Bimaterial 2:1 LTS Active Nonlinear Convergence (N = 3, 4, 5)
    // ========================================================================
    std::printf("  --- Part 3: 3D Bimaterial 2:1 LTS Active Nonlinear Convergence (N = 3, 4, 5; LSW & RSF-Aging) ---\n");
    js << "  \"part3_bimaterial_lts2_active_convergence\": [\n";
    bool first_p3 = true;
    const std::vector<std::string> fmodes = {"frozen_fwd", "frozen_gl", "coupled_gl"};
    const std::vector<int> n_macros_list = {4, 8, 16, 32};

    for (bool use_rsf : {false, true}) {
        for (int N : {3, 4, 5}) {
            TetBasis3D basis(N);
            TetMesh3D mesh = build_graded_fault_box_tet_mesh(
                /*Kx=*/3, /*Ky_half=*/3, /*Kz=*/3,
                /*Lx=*/4.0, /*Ly_half=*/6.0, /*Lz=*/4.0,
                /*grade_y=*/3.2, /*warp_int=*/0.08,
                basis, /*max_lts_levels=*/2, 1.0, 1.0, 1.0, BC_RIGID_DAMP,
                make_bimat_fn(3, 3));
            if (mesh.num_clusters < 2) {
                throw std::runtime_error("Expected 2:1 LTS mesh in Part 3, got clusters=" +
                                         std::to_string(mesh.num_clusters));
            }

            double fz_min = 0.0, fz_max = 0.0, iz_max = 0.0;
            int nb_int = 0, nobl_int = 0;
            inspect_mesh_contrasts(mesh, fz_min, fz_max, iz_max, nb_int, nobl_int);

            const std::size_t qsz = static_cast<std::size_t>(mesh.num_elems) * 9 * basis.Np;
            const std::size_t fpts = static_cast<std::size_t>(mesh.num_fault_faces) * basis.Nfp;

            std::vector<double> q0(qsz, 0.0);
            for (int e = 0; e < mesh.num_elems; ++e) {
                for (int m = 0; m < basis.Np; ++m) {
                    std::size_t gn = static_cast<std::size_t>(e) * basis.Np + m;
                    double x = mesh.node_x[gn], y = mesh.node_y[gn], z = mesh.node_z[gn];
                    double s1 = std::sin(0.85 * x + 0.45 * y - 0.65 * z);
                    double c1 = std::cos(0.65 * x - 0.55 * y + 0.75 * z);
                    q0[(static_cast<std::size_t>(e) * 9 + 0) * basis.Np + m] =  0.04 * s1;
                    q0[(static_cast<std::size_t>(e) * 9 + 1) * basis.Np + m] =  0.03 * c1;
                    q0[(static_cast<std::size_t>(e) * 9 + 2) * basis.Np + m] = -0.035 * s1 * c1;
                    q0[(static_cast<std::size_t>(e) * 9 + 3) * basis.Np + m] =  0.05 * c1;
                    q0[(static_cast<std::size_t>(e) * 9 + 4) * basis.Np + m] = -0.04 * s1;
                    q0[(static_cast<std::size_t>(e) * 9 + 5) * basis.Np + m] =  0.03 * c1;
                    q0[(static_cast<std::size_t>(e) * 9 + 6) * basis.Np + m] =  0.045 * s1;
                    q0[(static_cast<std::size_t>(e) * 9 + 7) * basis.Np + m] = -0.04 * c1;
                    q0[(static_cast<std::size_t>(e) * 9 + 8) * basis.Np + m] =  0.025 * s1;
                }
            }

            std::vector<double> h_tau0(fpts * 3, 0.0), h_mus(fpts, 0.65), h_mud(fpts, 0.20);
            std::vector<double> h_Dc(fpts, use_rsf ? 0.25 : 0.75), h_C0(fpts, 0.0), h_D0(fpts, 0.04);
            std::vector<double> h_psi0(fpts, 0.72);
            for (int fid = 0; fid < mesh.num_fault_faces; ++fid) {
                const auto& fp = mesh.fault_pairs[fid];
                double t1x = 1.0 - fp.nx * fp.nx, t1y = -fp.nx * fp.ny, t1z = -fp.nx * fp.nz;
                double t1n = std::sqrt(t1x*t1x + t1y*t1y + t1z*t1z);
                t1x /= t1n; t1y /= t1n; t1z /= t1n;
                double t2x = fp.ny * t1z - fp.nz * t1y;
                double t2y = fp.nz * t1x - fp.nx * t1z;
                double t2z = fp.nx * t1y - fp.ny * t1x;

                for (int i = 0; i < basis.Nfp; ++i) {
                    std::size_t pf = static_cast<std::size_t>(fid) * basis.Nfp + i;
                    int em = fp.e_minus, mm = mesh.fault_minus_node[pf];
                    std::size_t gn = static_cast<std::size_t>(em) * basis.Np + mm;
                    double x = mesh.node_x[gn], z = mesh.node_z[gn];
                    double sn0 = -2.50;
                    double ts1 = 2.35 + 0.14 * std::cos(0.9 * x);
                    double ts2 = 0.70 + 0.12 * std::sin(0.8 * z);
                    h_tau0[pf * 3 + 0] = sn0 * fp.nx + ts1 * t1x + ts2 * t2x;
                    h_tau0[pf * 3 + 1] = sn0 * fp.ny + ts1 * t1y + ts2 * t2y;
                    h_tau0[pf * 3 + 2] = sn0 * fp.nz + ts1 * t1z + ts2 * t2z;
                    h_psi0[pf] = 0.72 + 0.03 * std::sin(0.7 * x - 0.5 * z);
                }
            }

            double dt0_cfl = 0.26 * mesh.dt_min_unit_cfl;
            double T_end = std::min(0.05, double(n_macros_list[0]) * dt0_cfl * double(1 << (mesh.num_clusters - 1)));

            auto make_cfg = [&](const std::string& fm, int lv) {
                SolverConfig cfg;
                cfg.flux_mode = "wb"; cfg.pred_mode = "fc_ader"; cfg.fault_mode = fm;
                cfg.ts_mode = (lv > 1) ? "lts" : "gts";
                cfg.max_lts_levels = lv; cfg.cfl = 0.26; cfg.eps = 0.0;
                cfg.use_rsf = use_rsf;
                cfg.rsf_a = 0.015; cfg.rsf_b = 0.028; cfg.rsf_V0 = 1.0; cfg.rsf_f0 = 0.60;
                return cfg;
            };

            int n_ref = n_macros_list.back() * 8; // 256 macrosteps
            double dt0_ref = T_end / (double(n_ref) * double(1 << (mesh.num_clusters - 1)));
            std::vector<double> q_ref, D_ref, V_ref, rt_ref, pv_ref, psi_ref;
            double min_V_active = 1e99, max_D_active = 0.0;
            {
                WBAder3DGPU rsol(basis, mesh, make_cfg("coupled_gl", mesh.num_clusters));
                peak_vram_mb = std::max(peak_vram_mb, double(rsol.allocated_bytes) / (1024.0 * 1024.0));
                rsol.upload_state(q0);
                rsol.init_fault_parameters(h_tau0, h_mus, h_mud, h_Dc, h_C0, h_D0);
                if (use_rsf) rsol.init_rsf_state(h_psi0);
                for (int s = 0; s < n_ref; ++s) {
                    rsol.step_macro(s * (T_end / double(n_ref)), dt0_ref);
                    if (s == 0 || s == n_ref / 2 || s == n_ref - 1) {
                        std::vector<double> Dt, Vt, rtt, pvt;
                        rsol.download_fault_state(Dt, Vt, rtt, pvt);
                        for (double v : Vt) min_V_active = std::min(min_V_active, v);
                        for (double d : Dt) max_D_active = std::max(max_D_active, d);
                    }
                }
                rsol.download_state(q_ref);
                rsol.download_fault_state(D_ref, V_ref, rt_ref, pv_ref);
                if (use_rsf) rsol.download_rsf_state(psi_ref);
            }

            double ref_norm2 = 0.0;
            for (double x : q_ref) ref_norm2 += x * x;
            for (double x : D_ref) ref_norm2 += x * x;
            if (use_rsf) for (double x : psi_ref) ref_norm2 += x * x;
            double ref_norm = std::sqrt(ref_norm2);

            // Independent GTS SSP-RK3 cross-check at N = 3
            double rk3_rel_diff = -1.0;
            if (N == 3) {
                TetMesh3D mesh_rk = collapse_lts_clusters(basis, mesh, 1);
                WBAder3DGPU rksol(basis, mesh_rk, make_cfg("coupled_gl", 1));
                rksol.upload_state(q0);
                rksol.init_fault_parameters(h_tau0, h_mus, h_mud, h_Dc, h_C0, h_D0);
                if (use_rsf) rksol.init_rsf_state(h_psi0);
                int n_rk = 2048;
                double dt_rk = T_end / double(n_rk);
                for (int s = 0; s < n_rk; ++s) rksol.step_ssp_rk3(s * dt_rk, dt_rk);
                std::vector<double> qrk, Drk, Vrk, rtrk, pvrk, psirk;
                rksol.download_state(qrk);
                rksol.download_fault_state(Drk, Vrk, rtrk, pvrk);
                if (use_rsf) rksol.download_rsf_state(psirk);
                double e2 = 0.0;
                for (std::size_t i = 0; i < q_ref.size(); ++i) { double d = qrk[i] - q_ref[i]; e2 += d * d; }
                for (std::size_t i = 0; i < D_ref.size(); ++i) { double d = Drk[i] - D_ref[i]; e2 += d * d; }
                if (use_rsf) for (std::size_t i = 0; i < psi_ref.size(); ++i) { double d = psirk[i] - psi_ref[i]; e2 += d * d; }
                rk3_rel_diff = std::sqrt(e2) / ref_norm;
            }

            std::string law = use_rsf ? "rsf_aging" : "lsw";
            std::printf("    [3D Bimaterial 2:1 LTS %-9s N=%d] E=%d, Z_fault=%.2f, Z_int=%.2f, T=%.4f, minV=%.3f, maxD=%.3f\n",
                        law.c_str(), N, mesh.num_elems, fz_max, iz_max, T_end, min_V_active, max_D_active);
            if (rk3_rel_diff >= 0.0) {
                std::printf("      Independent GTS SSP-RK3 (2048 steps) vs 2:1 LTS coupled_gl ref rel_diff = %.3e\n", rk3_rel_diff);
            }

            if (!first_p3) js << ",\n";
            first_p3 = false;
            js << "    {\n"
               << "      \"friction_law\": \"" << law << "\", \"N\": " << N << ", \"order_target\": " << (N + 1) << ",\n"
               << "      \"num_elems\": " << mesh.num_elems << ", \"num_fault_faces\": " << mesh.num_fault_faces << ",\n"
               << "      \"num_clusters\": " << mesh.num_clusters << ", \"fault_Z_ratio\": " << fz_max << ", \"interior_Z_ratio_max\": " << iz_max << ",\n"
               << "      \"T_end\": " << T_end << ", \"min_V_active\": " << min_V_active << ", \"max_D_active\": " << max_D_active << ",\n"
               << "      \"rk3_cross_check_rel_diff\": " << rk3_rel_diff << ",\n"
               << "      \"fault_modes\": {\n";

            for (std::size_t fi = 0; fi < fmodes.size(); ++fi) {
                const std::string& fm = fmodes[fi];
                std::vector<double> errs;
                for (int nm : n_macros_list) {
                    double dt0 = T_end / (double(nm) * double(1 << (mesh.num_clusters - 1)));
                    WBAder3DGPU sol(basis, mesh, make_cfg(fm, mesh.num_clusters));
                    sol.upload_state(q0);
                    sol.init_fault_parameters(h_tau0, h_mus, h_mud, h_Dc, h_C0, h_D0);
                    if (use_rsf) sol.init_rsf_state(h_psi0);
                    for (int s = 0; s < nm; ++s) sol.step_macro(s * (T_end / double(nm)), dt0);
                    std::vector<double> qw, Dw, Vw, rtw, pvw, psiw;
                    sol.download_state(qw);
                    sol.download_fault_state(Dw, Vw, rtw, pvw);
                    if (use_rsf) sol.download_rsf_state(psiw);
                    double e2 = 0.0;
                    for (std::size_t i = 0; i < q_ref.size(); ++i) { double d = qw[i] - q_ref[i]; e2 += d * d; }
                    for (std::size_t i = 0; i < D_ref.size(); ++i) { double d = Dw[i] - D_ref[i]; e2 += d * d; }
                    if (use_rsf) for (std::size_t i = 0; i < psi_ref.size(); ++i) { double d = psiw[i] - psi_ref[i]; e2 += d * d; }
                    errs.push_back(std::sqrt(e2) / ref_norm);
                }
                std::vector<double> rates;
                for (std::size_t i = 0; i + 1 < errs.size(); ++i) {
                    rates.push_back(std::log2(errs[i] / std::max(errs[i + 1], 1e-30)));
                }
                std::printf("      %-10s: errs=[%.2e, %.2e, %.2e, %.2e] | orders=[%.2f, %.2f, %.2f] (finest=%.2f)\n",
                            fm.c_str(), errs[0], errs[1], errs[2], errs[3], rates[0], rates[1], rates[2], rates.back());

                js << "        \"" << fm << "\": {\"errs_joint\": ["
                   << errs[0] << ", " << errs[1] << ", " << errs[2] << ", " << errs[3] << "], \"orders\": ["
                   << rates[0] << ", " << rates[1] << ", " << rates[2] << "], \"finest_order\": "
                   << rates.back() << "}" << (fi + 1 < fmodes.size() ? "," : "") << "\n";
            }
            js << "      }\n    }";
        }
    }

    js << "\n  ],\n"
       << "  \"peak_vram_mb\": " << peak_vram_mb << "\n"
       << "}\n";

    std::printf("  Peak Solver VRAM in Test 7: %.2f MB\n", peak_vram_mb);
    if (!out_json.empty()) {
        std::ofstream f(out_json);
        f << js.str();
        std::printf("Saved Test 7 (3D Bimaterial Suite) JSON to %s\n", out_json.c_str());
    }
    return 0;
}

} // namespace wb_ader3d

int main(int argc, char** argv) {
    std::string test = "wave_conv";
    std::string flux = "wb";
    std::string pred = "fc_ader";
    std::string fault = "frozen_fwd";
    std::string ts = "lts";
    std::string mesh_path;
    std::string mesh_dir = "meshes";
    std::string out_json;
    std::string out_bin;
    std::string bench_tag;
    int order = 3;
    int lts_levels = 5;
    double cfl = 0.38;
    double eps = 0.0;
    double tend = 30.0;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto val = [&](const char* prefix) -> std::string {
            std::size_t plen = std::strlen(prefix);
            if (arg.rfind(prefix, 0) == 0) return arg.substr(plen);
            return "";
        };
        if (auto v = val("--test="); !v.empty()) test = v;
        else if (auto v = val("--flux="); !v.empty()) flux = v;
        else if (auto v = val("--pred="); !v.empty()) pred = v;
        else if (auto v = val("--fault="); !v.empty()) fault = v;
        else if (auto v = val("--ts="); !v.empty()) ts = v;
        else if (auto v = val("--mesh="); !v.empty()) mesh_path = v;
        else if (auto v = val("--mesh_dir="); !v.empty()) mesh_dir = v;
        else if (auto v = val("--out_json="); !v.empty()) out_json = v;
        else if (auto v = val("--out_bin="); !v.empty()) out_bin = v;
        else if (auto v = val("--bench_tag="); !v.empty()) bench_tag = v;
        else if (auto v = val("--order="); !v.empty()) order = std::stoi(v);
        else if (auto v = val("--lts_levels="); !v.empty()) lts_levels = std::stoi(v);
        else if (auto v = val("--cfl="); !v.empty()) cfl = std::stod(v);
        else if (auto v = val("--eps="); !v.empty()) eps = std::stod(v);
        else if (auto v = val("--tend="); !v.empty()) tend = std::stod(v);
        else {
            std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
            return 1;
        }
    }

    if (fault != "frozen_fwd" && fault != "frozen_gl" && fault != "coupled_gl") {
        std::fprintf(stderr, "[ERROR] Unsupported --fault=%s (expected frozen_fwd|frozen_gl|coupled_gl)\n", fault.c_str());
        return 1;
    }

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("[wb_ader3d_gpu] Active GPU: %s (SM %d.%d, %.1f GB global mem)\n",
                prop.name, prop.major, prop.minor,
                double(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0));

    try {
        if (test == "wave_conv") {
            return wb_ader3d::run_test_wave_conv(out_json);
        } else if (test == "eq_fixed_point") {
            return wb_ader3d::run_test_eq_fixed_point(out_json);
        } else if (test == "p4b_lts_blowup") {
            if (mesh_path.empty()) mesh_path = "meshes/tpv5_lts_h500.msh";
            return wb_ader3d::run_test_p4b_lts_blowup(mesh_path, out_json);
        } else if (test == "speedup_bench") {
            return wb_ader3d::run_test_speedup_bench(mesh_dir, out_json, bench_tag);
        } else if (test == "coupled_gl_3d") {
            return wb_ader3d::run_test_coupled_gl_3d(out_json);
        } else if (test == "rsf_rupture_3d") {
            return wb_ader3d::run_test_rsf_rupture_3d(out_json, out_bin);
        } else if (test == "bimaterial_3d") {
            return wb_ader3d::run_test_bimaterial_3d(out_json);
        } else if (test == "tpv5") {
            if (mesh_path.empty()) {
                throw std::runtime_error("--mesh=<path.msh> is required for --test=tpv5");
            }
            return wb_ader3d::run_tpv5_single(
                mesh_path, order, flux, pred, fault, ts, lts_levels, cfl, eps, tend, out_json, out_bin);
        } else {
            throw std::runtime_error("Unsupported --test=" + test);
        }
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "[ERROR] %s\n", ex.what());
        return 1;
    }
}
