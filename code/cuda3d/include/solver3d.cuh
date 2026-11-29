#pragma once
// ============================================================================
// solver3d.cuh
// GPU Solver Interface for 3D Tetrahedral High-Order Well-Balanced ADER-DG
// with Equilibrium-Preserving Multi-Rate Local Time Stepping (wb_ader3d_gpu)
// ============================================================================

#include "dg_basis3d.hpp"
#include "mesh3d.hpp"

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err__ = (call);                                            \
        if (err__ != cudaSuccess) {                                            \
            std::fprintf(stderr, "CUDA Error at %s:%d: %s\n", __FILE__,        \
                         __LINE__, cudaGetErrorString(err__));                 \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)

namespace wb_ader3d {

constexpr int MAX_K_PRED = 7;

struct CoeffPack {
    double w[MAX_K_PRED + 1];
};

struct MatPack {
    double a[MAX_K_PRED + 1][MAX_K_PRED + 1];
};

struct SolverConfig {
    std::string flux_mode = "wb";      // "upwind" or "wb"
    std::string pred_mode = "fc_ader"; // "local_ck", "lagged", "fc_ader"
    std::string fault_mode = "frozen_fwd"; // "frozen_fwd", "frozen_gl", or "coupled_gl" (Theorem 3)
    std::string ts_mode = "lts";       // "gts" or "lts"
    int max_lts_levels = 2;            // 1=GTS, 2=2:1 LTS, 3=4:1 LTS, 4=8:1 LTS
    double cfl = 0.45;
    double eps = 0.0;                  // strictly 0.0 for FC-WB-ADER! (>0 only for lagged+eps comparisons)
    bool eps_v3_global = true;         // true = global-min-dt modal damping rate (eps * cp / (2 * r_in_min))
    bool unstabilized_taylor = false;  // true = force standard M=N+1 Taylor even at N=4,5
    double settle_visc_drag = 0.0;     // >0 ONLY during RK3 static equilibrium generation in Test 2
    bool use_rsf = false;              // true = regularized Dieterich-Ruina Rate-and-State (Aging Law)
    double rsf_a = 0.015;
    double rsf_b = 0.028;
    double rsf_V0 = 1.0;
    double rsf_f0 = 0.60;
};

struct FaultReceiver {
    std::string name;
    double x_target, z_target;
    int fault_node_idx; // nearest fault node in [0, num_fault_faces * Nfp)
    double x_actual, y_actual, z_actual;
};

struct StepStats {
    double max_abs_v = 0.0;
    double max_abs_sigma = 0.0;
    double elastic_energy = 0.0;
    double max_slip = 0.0;
    double max_slip_rate = 0.0;
};

class WBAder3DGPU {
public:
    const TetBasis3D& basis;
    const TetMesh3D& mesh;
    SolverConfig cfg;

    int N, Np, Nfp, E, F_fault, F_cf;
    int K_pred, Q_t;
    double dt0; // finest cluster time step
    std::vector<double> c_pred;      // size K_pred + 1
    std::vector<double> gl_tau, gl_w; // size Q_t on [0, 1]
    MatPack gl_A{};                  // Q_t x Q_t Gauss-Legendre collocation integration matrix A^{GL} on [0, 1]
    std::vector<int> cf_level_end;   // cf_level_end[lv] = end index in d_cf_buf for coarse level <= lv

    // Device basis matrices
    double *d_Dr = nullptr, *d_Ds = nullptr, *d_Dt = nullptr;
    double *d_LIFT = nullptr, *d_Wdamp = nullptr, *d_Mass = nullptr;
    int *d_Fmask = nullptr;

    // Device mesh arrays
    double *d_elem_metric = nullptr; // [E * 10]
    double *d_elem_rin = nullptr;    // [E]
    double *d_elem_moduli = nullptr; // [E * 3]: (rho_e, lam_e, mu_e) per element
    int *d_face_bc = nullptr;        // [E * 4]
    int *d_neigh_elem = nullptr;     // [E * 4]
    double *d_face_geom = nullptr;   // [E * 4 * 4]
    int *d_face_mapP = nullptr;      // [E * 4 * Nfp]
    int *d_coarse_cf_id = nullptr;   // [E * 4]
    int *d_fine_push_cf_id = nullptr;// [E * 4]
    int *d_fine_push_perm = nullptr; // [E * 4 * Nfp]
    int *d_elem_face_to_fault = nullptr; // [E * 4]

    // Device state & ADER stage arrays: layout [((size_t)e * 9 + var) * Np + m]
    double *d_Q = nullptr;
    double *d_Qbar = nullptr;
    double *d_Dstage[MAX_K_PRED + 1] = {nullptr};
    double *d_cf_buf = nullptr;      // [F_cf * Nfp * 9]

    // RK3 auxiliary buffers (allocated lazily only if RK3 settling/reference is called)
    double *d_Q_rk0 = nullptr, *d_Q_rk1 = nullptr, *d_R_rk = nullptr;
    double *d_D_rk0 = nullptr, *d_D_rk1 = nullptr;
    double *d_psi_rk0 = nullptr, *d_psi_rk1 = nullptr;

    // Device fault arrays (single shared state per matched fault node pair: F_fault * Nfp)
    int *d_fault_e_minus = nullptr, *d_fault_f_minus = nullptr;
    int *d_fault_e_plus = nullptr, *d_fault_f_plus = nullptr;
    double *d_fault_norm = nullptr;  // [F_fault * 5]: nx, ny, nz, fscale_m, fscale_p
    int *d_fault_m_node = nullptr, *d_fault_p_node = nullptr; // [F_fault * Nfp]
    int *d_fault_p_fnode = nullptr;  // [F_fault * Nfp] local face node in f_plus

    double *d_fault_tau0 = nullptr;  // [F_fault * Nfp * 3]: background traction (Tx0, Ty0, Tz0) wrt n_f
    double *d_fault_mus = nullptr;   // [F_fault * Nfp]
    double *d_fault_mud = nullptr;   // [F_fault * Nfp]
    double *d_fault_Dc = nullptr;    // [F_fault * Nfp]
    double *d_fault_C0 = nullptr;    // [F_fault * Nfp]

    double *d_fault_D = nullptr;     // [F_fault * Nfp] scalar cumulative slip
    double *d_fault_Svec = nullptr;  // [F_fault * Nfp * 3] 3D slip vector
    double *d_fault_V = nullptr;     // [F_fault * Nfp] instantaneous slip rate |V|
    double *d_fault_Vvec = nullptr;  // [F_fault * Nfp * 3] instantaneous slip velocity vector
    double *d_fault_Ttot = nullptr;  // [F_fault * Nfp * 3] total traction vector
    double *d_fault_ruptime = nullptr; // [F_fault * Nfp]
    double *d_fault_peakV = nullptr; // [F_fault * Nfp]

    double *d_fault_flux_m = nullptr;// [F_fault * Nfp * 9]
    double *d_fault_flux_p = nullptr;// [F_fault * Nfp * 9]
    double *d_fault_Dstage[MAX_K_PRED + 1] = {nullptr}; // [F_fault * Nfp] slip Taylor jet D^(0..K_pred) for Theorem 3
    double *d_fault_psi = nullptr;   // [F_fault * Nfp] RSF state variable psi
    double *d_fault_Gpsi = nullptr;  // [F_fault * Nfp] instantaneous d(psi)/dt
    double *d_fault_psistage[MAX_K_PRED + 1] = {nullptr}; // [F_fault * Nfp] RSF state Taylor jet psi^(0..K_pred)

    // Reduction scratch on GPU
    double *d_reduce_buf = nullptr;
    std::size_t allocated_bytes = 0;

    WBAder3DGPU(const TetBasis3D& basis_, const TetMesh3D& mesh_, const SolverConfig& cfg_);
    ~WBAder3DGPU();

    WBAder3DGPU(const WBAder3DGPU&) = delete;
    WBAder3DGPU& operator=(const WBAder3DGPU&) = delete;

    void upload_state(const std::vector<double>& h_Q);
    void download_state(std::vector<double>& h_Q) const;

    void init_fault_parameters(const std::vector<double>& h_tau0,
                               const std::vector<double>& h_mus,
                               const std::vector<double>& h_mud,
                               const std::vector<double>& h_Dc,
                               const std::vector<double>& h_C0,
                               const std::vector<double>& h_D_init = {});

    void init_rsf_state(const std::vector<double>& h_psi_init);
    void download_rsf_state(std::vector<double>& h_psi) const;

    void download_fault_state(std::vector<double>& h_D,
                              std::vector<double>& h_V,
                              std::vector<double>& h_ruptime,
                              std::vector<double>& h_peakV,
                              std::vector<double>* h_Svec = nullptr,
                              std::vector<double>* h_Ttot = nullptr) const;

    // Evaluate exact semi-discrete residual R = L(Q; D) on the entire mesh (without modifying Q or D)
    void compute_full_residual(std::vector<double>& h_R, bool force_local_only = false);

    // Advance one full macro-step dt_macro = 2^(num_clusters - 1) * dt0
    // (For GTS, num_clusters == 1 so dt_macro == dt0; for 2:1 LTS, dt_macro == 2*dt0, etc.)
    void step_macro(double t_macro_start, double dt_0_override = -1.0);

    // Optional SSP-RK3 step (used ONLY to generate exact settled 3D elastostatic arrested-fault
    // initial equilibria in Test 2, or as an independent RK3 reference check)
    void step_ssp_rk3(double t_cur, double dt);

    StepStats compute_stats() const;
};

} // namespace wb_ader3d
