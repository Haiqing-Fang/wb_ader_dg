#pragma once
// ============================================================================
// mesh3d.hpp
// 3D Unstructured / Graded / Warped Tetrahedral Mesh & Multi-Rate LTS Builder
// Supports:
//   1. Native Gmsh v4.1 ASCII (.msh) unstructured graded tetrahedral meshes
//      with embedded split dynamic-rupture fault surfaces (Physical 101/103/105)
//   2. Smoothly graded & obliquely warped 3D periodic tetrahedral meshes
//      (exact 2:1 and 4:1 LTS cluster ratios for high-order convergence tests)
//   3. Standalone 3D graded fault-box tetrahedral mesh generator
// Single shared fault state per matched fault node pair (zero 2-sided drift).
// ============================================================================

#include "dg_basis3d.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace wb_ader3d {

enum FaceBCType : int {
    BC_INTERIOR = 0,
    BC_FREE_SURF = 1,
    BC_ABSORBING = 2,
    BC_FAULT_MINUS = 3,
    BC_FAULT_PLUS = 4,
    BC_RIGID_DAMP = 5
};

struct TriKey {
    int v[3];
    bool operator==(const TriKey& o) const {
        return v[0] == o.v[0] && v[1] == o.v[1] && v[2] == o.v[2];
    }
};

struct TriKeyHash {
    std::size_t operator()(const TriKey& k) const noexcept {
        std::size_t h = static_cast<std::size_t>(k.v[0]) * 73856093ULL;
        h ^= static_cast<std::size_t>(k.v[1]) * 19349663ULL;
        h ^= static_cast<std::size_t>(k.v[2]) * 83492791ULL;
        return h;
    }
};

inline TriKey make_tri_key(int a, int b, int c) {
    TriKey k{{a, b, c}};
    std::sort(k.v, k.v + 3);
    return k;
}

struct FaultPairHost {
    int e_minus;
    int f_minus;
    int e_plus;
    int f_plus;
    double nx, ny, nz;       // Unit normal pointing from e_minus to e_plus
    double fscale_minus;
    double fscale_plus;
    double area;
};

struct TetMesh3D {
    int num_verts = 0;
    int num_elems = 0;
    int N = 3;
    int Np = 20;
    int Nfp = 10;

    // Material constants (homogeneous default or per-element heterogeneous arrays)
    double rho0 = 2670.0;
    double mu0 = 3.2038123e10;
    double lam0 = 3.2043754e10;
    double cp0 = 6000.0;
    double cs0 = 3464.0;
    std::vector<double> elem_rho;
    std::vector<double> elem_lam;
    std::vector<double> elem_mu;

    std::vector<std::array<double, 3>> verts;
    std::vector<std::array<int, 4>> elem_verts;

    // Reordered by LTS cluster level l in [0, num_clusters - 1]
    int num_clusters = 1;
    std::vector<int> cluster_offsets; // size num_clusters + 1: [c_begin, c_end)
    std::vector<int> elem_cluster;    // size num_elems
    double dt_min_unit_cfl = 0.0;     // min_e (2 * r_in(e) / ((2N+1) * cp))
    double r_in_min = 0.0;
    double r_in_max = 0.0;

    // Per-element affine metric factors: [num_elems * 10]
    // (rx, ry, rz, sx, sy, sz, tx, ty, tz, J)
    std::vector<double> elem_metric;
    std::vector<double> elem_rin;     // inscribed sphere radius [num_elems]

    // Per-element nodal physical coordinates: [num_elems * Np * 3]
    std::vector<double> node_x, node_y, node_z;

    // Face connectivity: [num_elems * 4]
    std::vector<int> face_bc;         // FaceBCType
    std::vector<int> neigh_elem;      // neighbor element index (-1 on outer BCs)
    std::vector<int> neigh_face;      // neighbor local face [0..3]
    // Face geometry: [num_elems * 4 * 4] -> (nx, ny, nz, Fscale)
    std::vector<double> face_geom;
    // Face node permutation: for (e, f, i in 0..Nfp-1), gives matching local volume
    // node m_plus in [0..Np-1] of neigh_elem[e*4+f]
    std::vector<int> face_mapP;       // [num_elems * 4 * Nfp]

    // Coarse-fine LTS flux buffer indexing:
    // For coarse face (e_c, f_c) with l(neigh) == l(e_c) - 1:
    //   coarse_cf_id[e_c * 4 + f_c] = cf_slot in [0, num_cf_faces)
    // For corresponding fine face (e_f, f_f) with l(neigh) == l(e_f) + 1:
    //   fine_push_cf_id[e_f * 4 + f_f] = cf_slot
    //   fine_push_perm[e_f * 4 * Nfp + i] = matching face node index j_c in [0..Nfp-1] on (e_c, f_c)
    int num_cf_faces = 0;
    std::vector<int> coarse_cf_id;    // [num_elems * 4], -1 if not reading from fine neighbor
    std::vector<int> fine_push_cf_id; // [num_elems * 4], -1 if not pushing to coarse neighbor
    std::vector<int> fine_push_perm;  // [num_elems * 4 * Nfp]

    // Fault faces (all fault twins share identical cluster level)
    int num_fault_faces = 0;
    std::vector<FaultPairHost> fault_pairs;
    std::vector<int> fault_minus_node; // [num_fault_faces * Nfp] volume node in e_minus (0..Np-1)
    std::vector<int> fault_plus_node;  // [num_fault_faces * Nfp] volume node in e_plus  (0..Np-1)
    std::vector<int> fault_plus_fnode; // [num_fault_faces * Nfp] local face node in f_plus (0..Nfp-1)
    std::vector<int> elem_face_to_fault_idx; // [num_elems * 4], >=0 fault pair index if BC_FAULT_*
    std::vector<double> fault_x, fault_y, fault_z; // [num_fault_faces * Nfp]

    void set_material(double rho, double mu, double lam) {
        rho0 = rho;
        mu0 = mu;
        lam0 = lam;
        cp0 = std::sqrt((lam0 + 2.0 * mu0) / rho0);
        cs0 = std::sqrt(mu0 / rho0);
    }
};

namespace detail {

// Reference tet face vertex indices:
// v0=(-1,-1,-1), v1=(1,-1,-1), v2=(-1,1,-1), v3=(-1,-1,1)
// Face 0 (t=-1): (0,1,2)
// Face 1 (s=-1): (0,1,3)
// Face 2 (r+s+t=-1): (1,2,3)
// Face 3 (r=-1): (0,2,3)
static constexpr int TET_FACE_VERTS[4][3] = {
    {0, 1, 2},
    {0, 1, 3},
    {1, 2, 3},
    {0, 2, 3}
};

inline void ensure_positive_tet_volumes(std::vector<std::array<int, 4>>& tets,
                                        const std::vector<std::array<double, 3>>& verts) {
    for (auto& tet : tets) {
        const auto& p0 = verts[tet[0]];
        const auto& p1 = verts[tet[1]];
        const auto& p2 = verts[tet[2]];
        const auto& p3 = verts[tet[3]];
        double xr = p1[0] - p0[0], yr = p1[1] - p0[1], zr = p1[2] - p0[2];
        double xs = p2[0] - p0[0], ys = p2[1] - p0[1], zs = p2[2] - p0[2];
        double xt = p3[0] - p0[0], yt = p3[1] - p0[1], zt = p3[2] - p0[2];
        double det = xr * (ys * zt - zs * yt) -
                     yr * (xs * zt - zs * xt) +
                     zr * (xs * yt - ys * xt);
        if (det < 0.0) {
            std::swap(tet[2], tet[3]);
        }
    }
}

inline double compute_tet_inradius(const std::array<int, 4>& tet,
                                   const std::vector<std::array<double, 3>>& verts) {
    const auto& p0 = verts[tet[0]];
    const auto& p1 = verts[tet[1]];
    const auto& p2 = verts[tet[2]];
    const auto& p3 = verts[tet[3]];
    double xr = p1[0] - p0[0], yr = p1[1] - p0[1], zr = p1[2] - p0[2];
    double xs = p2[0] - p0[0], ys = p2[1] - p0[1], zs = p2[2] - p0[2];
    double xt = p3[0] - p0[0], yt = p3[1] - p0[1], zt = p3[2] - p0[2];
    double vol6 = std::abs(xr * (ys * zt - zs * yt) -
                           yr * (xs * zt - zs * xt) +
                           zr * (xs * yt - ys * xt));
    double area2_max = 0.0;
    for (int f = 0; f < 4; ++f) {
        const auto& a = verts[tet[TET_FACE_VERTS[f][0]]];
        const auto& b = verts[tet[TET_FACE_VERTS[f][1]]];
        const auto& c = verts[tet[TET_FACE_VERTS[f][2]]];
        double ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2];
        double vx = c[0] - a[0], vy = c[1] - a[1], vz = c[2] - a[2];
        double cx = uy * vz - uz * vy;
        double cy = uz * vx - ux * vz;
        double cz = ux * vy - uy * vx;
        area2_max = std::max(area2_max, std::sqrt(cx * cx + cy * cy + cz * cz));
    }
    // Shortest face-normal altitude radius 3*V / (4*max_f A_f) = 1 / (2 * max_f Fscale):
    // equals r_in on regular tetrahedra and prevents CFL overrun on flat/graded tetrahedra!
    return vol6 / (4.0 * area2_max);
}

// Finalize geometry, LTS clustering, element reordering, and face node maps
inline void finalize_mesh(
    TetMesh3D& mesh,
    const TetBasis3D& basis,
    int max_lts_levels,
    const std::vector<int>& raw_face_bc,
    const std::vector<int>& raw_neigh_elem,
    const std::vector<int>& raw_neigh_face,
    const std::vector< std::array<double, 3> >& raw_periodic_shift // shift added to neigh coords to match own coords
) {
    mesh.N = basis.N;
    mesh.Np = basis.Np;
    mesh.Nfp = basis.Nfp;
    const int E = mesh.num_elems;

    const bool has_elem_mat = (mesh.elem_rho.size() == static_cast<std::size_t>(E) &&
                               mesh.elem_lam.size() == static_cast<std::size_t>(E) &&
                               mesh.elem_mu.size()  == static_cast<std::size_t>(E));

    std::vector<double> raw_rin(E), raw_dt_unit(E);
    double rin_min = 1e300, rin_max = 0.0, dt_unit_min = 1e300;
    for (int e = 0; e < E; ++e) {
        raw_rin[e] = compute_tet_inradius(mesh.elem_verts[e], mesh.verts);
        rin_min = std::min(rin_min, raw_rin[e]);
        rin_max = std::max(rin_max, raw_rin[e]);
        if (has_elem_mat) {
            double cpe = std::sqrt((mesh.elem_lam[e] + 2.0 * mesh.elem_mu[e]) / mesh.elem_rho[e]);
            raw_dt_unit[e] = 2.0 * raw_rin[e] / (double(2 * mesh.N + 1) * cpe);
            dt_unit_min = std::min(dt_unit_min, raw_dt_unit[e]);
        }
    }
    mesh.r_in_min = rin_min;
    mesh.r_in_max = rin_max;
    mesh.dt_min_unit_cfl = has_elem_mat
        ? dt_unit_min
        : (2.0 * rin_min / (double(2 * mesh.N + 1) * mesh.cp0));

    // Assign LTS cluster levels l in [0, max_lts_levels - 1]
    int Lcap = std::max(1, max_lts_levels) - 1;
    std::vector<int> level(E, 0);
    if (Lcap > 0) {
        for (int e = 0; e < E; ++e) {
            double ratio = has_elem_mat ? (raw_dt_unit[e] / dt_unit_min) : (raw_rin[e] / rin_min);
            int lv = static_cast<int>(std::floor(std::log2(std::max(1.0, ratio) + 1e-12)));
            level[e] = std::clamp(lv, 0, Lcap);
        }
        // Synchronize fault face twins AND enforce 1-level grading |l(e) - l(ep)| <= 1
        bool changed = true;
        while (changed) {
            changed = false;
            for (int e = 0; e < E; ++e) {
                for (int f = 0; f < 4; ++f) {
                    int ep = raw_neigh_elem[e * 4 + f];
                    if (ep < 0) continue;
                    int bc = raw_face_bc[e * 4 + f];
                    if (bc == BC_FAULT_MINUS || bc == BC_FAULT_PLUS) {
                        // Force all fault-adjacent elements to finest cluster 0 (or equal level)
                        if (level[e] > 0) { level[e] = 0; changed = true; }
                        if (level[ep] > 0) { level[ep] = 0; changed = true; }
                    } else {
                        if (level[e] > level[ep] + 1) {
                            level[e] = level[ep] + 1;
                            changed = true;
                        }
                    }
                }
            }
        }
    }

    int actual_max_lv = 0;
    for (int e = 0; e < E; ++e) actual_max_lv = std::max(actual_max_lv, level[e]);
    mesh.num_clusters = actual_max_lv + 1;

    // Reorder elements contiguously by cluster level [0 .. num_clusters - 1]
    std::vector<int> old2new(E), new2old(E);
    mesh.cluster_offsets.assign(mesh.num_clusters + 1, 0);
    for (int e = 0; e < E; ++e) mesh.cluster_offsets[level[e] + 1]++;
    for (int c = 0; c < mesh.num_clusters; ++c)
        mesh.cluster_offsets[c + 1] += mesh.cluster_offsets[c];

    std::vector<int> cursor = mesh.cluster_offsets;
    for (int e = 0; e < E; ++e) {
        int ne = cursor[level[e]]++;
        old2new[e] = ne;
        new2old[ne] = e;
    }

    std::vector<std::array<int, 4>> sorted_tets(E);
    std::vector<double> sorted_rho, sorted_lam, sorted_mu;
    if (has_elem_mat) {
        sorted_rho.resize(E);
        sorted_lam.resize(E);
        sorted_mu.resize(E);
    }
    mesh.elem_cluster.resize(E);
    mesh.elem_rin.resize(E);
    mesh.face_bc.resize(E * 4);
    mesh.neigh_elem.resize(E * 4);
    mesh.neigh_face.resize(E * 4);
    std::vector<std::array<double, 3>> sorted_shift(E * 4, {0.0, 0.0, 0.0});

    for (int ne = 0; ne < E; ++ne) {
        int oe = new2old[ne];
        sorted_tets[ne] = mesh.elem_verts[oe];
        if (has_elem_mat) {
            sorted_rho[ne] = mesh.elem_rho[oe];
            sorted_lam[ne] = mesh.elem_lam[oe];
            sorted_mu[ne]  = mesh.elem_mu[oe];
        }
        mesh.elem_cluster[ne] = level[oe];
        mesh.elem_rin[ne] = raw_rin[oe];
        for (int f = 0; f < 4; ++f) {
            mesh.face_bc[ne * 4 + f] = raw_face_bc[oe * 4 + f];
            int oep = raw_neigh_elem[oe * 4 + f];
            mesh.neigh_elem[ne * 4 + f] = (oep >= 0) ? old2new[oep] : -1;
            mesh.neigh_face[ne * 4 + f] = raw_neigh_face[oe * 4 + f];
            if (!raw_periodic_shift.empty()) {
                sorted_shift[ne * 4 + f] = raw_periodic_shift[oe * 4 + f];
            }
        }
    }
    mesh.elem_verts.swap(sorted_tets);
    if (has_elem_mat) {
        mesh.elem_rho.swap(sorted_rho);
        mesh.elem_lam.swap(sorted_lam);
        mesh.elem_mu.swap(sorted_mu);
    }

    // Compute physical nodal coordinates, affine metrics, and face normals/Fscale
    const int Np = mesh.Np;
    const int Nfp = mesh.Nfp;
    mesh.node_x.resize(static_cast<std::size_t>(E) * Np);
    mesh.node_y.resize(static_cast<std::size_t>(E) * Np);
    mesh.node_z.resize(static_cast<std::size_t>(E) * Np);
    mesh.elem_metric.resize(static_cast<std::size_t>(E) * 10);
    mesh.face_geom.resize(static_cast<std::size_t>(E) * 4 * 4);

    for (int e = 0; e < E; ++e) {
        const auto& p0 = mesh.verts[mesh.elem_verts[e][0]];
        const auto& p1 = mesh.verts[mesh.elem_verts[e][1]];
        const auto& p2 = mesh.verts[mesh.elem_verts[e][2]];
        const auto& p3 = mesh.verts[mesh.elem_verts[e][3]];

        for (int m = 0; m < Np; ++m) {
            double rm = basis.r[m], sm = basis.s[m], tm = basis.t[m];
            double w0 = -0.5 * (1.0 + rm + sm + tm);
            double w1 =  0.5 * (1.0 + rm);
            double w2 =  0.5 * (1.0 + sm);
            double w3 =  0.5 * (1.0 + tm);
            std::size_t idx = static_cast<std::size_t>(e) * Np + m;
            mesh.node_x[idx] = w0 * p0[0] + w1 * p1[0] + w2 * p2[0] + w3 * p3[0];
            mesh.node_y[idx] = w0 * p0[1] + w1 * p1[1] + w2 * p2[1] + w3 * p3[1];
            mesh.node_z[idx] = w0 * p0[2] + w1 * p1[2] + w2 * p2[2] + w3 * p3[2];
        }

        double xr = 0.5 * (p1[0] - p0[0]), yr = 0.5 * (p1[1] - p0[1]), zr = 0.5 * (p1[2] - p0[2]);
        double xs = 0.5 * (p2[0] - p0[0]), ys = 0.5 * (p2[1] - p0[1]), zs = 0.5 * (p2[2] - p0[2]);
        double xt = 0.5 * (p3[0] - p0[0]), yt = 0.5 * (p3[1] - p0[1]), zt = 0.5 * (p3[2] - p0[2]);
        double J = xr * (ys * zt - zs * yt) -
                   yr * (xs * zt - zs * xt) +
                   zr * (xs * yt - ys * xt);
        if (J <= 0.0) {
            throw std::runtime_error("Non-positive Jacobian encountered in TetMesh3D");
        }
        double rx =  (ys * zt - zs * yt) / J;
        double ry = -(xs * zt - zs * xt) / J;
        double rz =  (xs * yt - ys * xt) / J;
        double sx = -(yr * zt - zr * yt) / J;
        double sy =  (xr * zt - zr * xt) / J;
        double sz = -(xr * yt - yr * xt) / J;
        double tx =  (yr * zs - zr * ys) / J;
        double ty = -(xr * zs - zr * xs) / J;
        double tz =  (xr * ys - yr * xs) / J;

        double* gm = &mesh.elem_metric[static_cast<std::size_t>(e) * 10];
        gm[0] = rx; gm[1] = ry; gm[2] = rz;
        gm[3] = sx; gm[4] = sy; gm[5] = sz;
        gm[6] = tx; gm[7] = ty; gm[8] = tz;
        gm[9] = J;

        double fnx[4] = {-tx, -sx, rx + sx + tx, -rx};
        double fny[4] = {-ty, -sy, ry + sy + ty, -ry};
        double fnz[4] = {-tz, -sz, rz + sz + tz, -rz};
        for (int f = 0; f < 4; ++f) {
            double norm_grad = std::sqrt(fnx[f]*fnx[f] + fny[f]*fny[f] + fnz[f]*fnz[f]);
            double* fg = &mesh.face_geom[(static_cast<std::size_t>(e) * 4 + f) * 4];
            fg[0] = fnx[f] / norm_grad;
            fg[1] = fny[f] / norm_grad;
            fg[2] = fnz[f] / norm_grad;
            fg[3] = norm_grad; // Fscale = sJ / J = |grad| * J / J = |grad|
        }
    }

    // Coordinate-exact face node matching for face_mapP and fine_push_perm
    mesh.face_mapP.assign(static_cast<std::size_t>(E) * 4 * Nfp, 0);
    mesh.coarse_cf_id.assign(static_cast<std::size_t>(E) * 4, -1);
    mesh.fine_push_cf_id.assign(static_cast<std::size_t>(E) * 4, -1);
    mesh.fine_push_perm.assign(static_cast<std::size_t>(E) * 4 * Nfp, 0);

    std::vector<int> face_perm_to_neigh_fnode(static_cast<std::size_t>(E) * 4 * Nfp, 0);
    double max_match_err = 0.0;

    for (int e = 0; e < E; ++e) {
        for (int f = 0; f < 4; ++f) {
            int ep = mesh.neigh_elem[e * 4 + f];
            int fp = mesh.neigh_face[e * 4 + f];
            if (ep < 0) {
                for (int i = 0; i < Nfp; ++i) {
                    int m_own = basis.Fmask[f * Nfp + i];
                    mesh.face_mapP[(static_cast<std::size_t>(e) * 4 + f) * Nfp + i] = m_own;
                }
                continue;
            }
            const auto& sh = sorted_shift[e * 4 + f];
            for (int i = 0; i < Nfp; ++i) {
                int m_own = basis.Fmask[f * Nfp + i];
                std::size_t idx_own = static_cast<std::size_t>(e) * Np + m_own;
                double x0 = mesh.node_x[idx_own];
                double y0 = mesh.node_y[idx_own];
                double z0 = mesh.node_z[idx_own];

                int best_j = -1;
                double best_d2 = 1e300;
                for (int j = 0; j < Nfp; ++j) {
                    int m_nb = basis.Fmask[fp * Nfp + j];
                    std::size_t idx_nb = static_cast<std::size_t>(ep) * Np + m_nb;
                    double dx = (mesh.node_x[idx_nb] + sh[0]) - x0;
                    double dy = (mesh.node_y[idx_nb] + sh[1]) - y0;
                    double dz = (mesh.node_z[idx_nb] + sh[2]) - z0;
                    double d2 = dx * dx + dy * dy + dz * dz;
                    if (d2 < best_d2) { best_d2 = d2; best_j = j; }
                }
                max_match_err = std::max(max_match_err, std::sqrt(best_d2));
                int m_nb_best = basis.Fmask[fp * Nfp + best_j];
                mesh.face_mapP[(static_cast<std::size_t>(e) * 4 + f) * Nfp + i] = m_nb_best;
                face_perm_to_neigh_fnode[(static_cast<std::size_t>(e) * 4 + f) * Nfp + i] = best_j;
            }
        }
    }
    if (max_match_err > 1e-6 * std::max(1.0, rin_max)) {
        throw std::runtime_error("Conforming face node matching error too large: " +
                                 std::to_string(max_match_err));
    }

    // Build coarse-fine LTS interface buffer indices
    int cf_cnt = 0;
    for (int e = 0; e < E; ++e) {
        int lv = mesh.elem_cluster[e];
        for (int f = 0; f < 4; ++f) {
            int ep = mesh.neigh_elem[e * 4 + f];
            if (ep >= 0 && mesh.elem_cluster[ep] == lv - 1) {
                int fp = mesh.neigh_face[e * 4 + f];
                int slot = cf_cnt++;
                mesh.coarse_cf_id[e * 4 + f] = slot;
                mesh.fine_push_cf_id[ep * 4 + fp] = slot;
                for (int i_f = 0; i_f < Nfp; ++i_f) {
                    mesh.fine_push_perm[(static_cast<std::size_t>(ep) * 4 + fp) * Nfp + i_f] =
                        face_perm_to_neigh_fnode[(static_cast<std::size_t>(ep) * 4 + fp) * Nfp + i_f];
                }
            }
        }
    }
    mesh.num_cf_faces = cf_cnt;

    // Build FaultPairHost records (one shared fault state per BC_FAULT_MINUS face)
    mesh.elem_face_to_fault_idx.assign(static_cast<std::size_t>(E) * 4, -1);
    mesh.fault_pairs.clear();
    for (int e = 0; e < E; ++e) {
        for (int f = 0; f < 4; ++f) {
            if (mesh.face_bc[e * 4 + f] == BC_FAULT_MINUS) {
                int ep = mesh.neigh_elem[e * 4 + f];
                int fp = mesh.neigh_face[e * 4 + f];
                int fid = static_cast<int>(mesh.fault_pairs.size());
                mesh.elem_face_to_fault_idx[e * 4 + f] = fid;
                mesh.elem_face_to_fault_idx[ep * 4 + fp] = fid;

                const double* fg_m = &mesh.face_geom[(static_cast<std::size_t>(e) * 4 + f) * 4];
                const double* fg_p = &mesh.face_geom[(static_cast<std::size_t>(ep) * 4 + fp) * 4];
                double Jm = mesh.elem_metric[static_cast<std::size_t>(e) * 10 + 9];
                double area_tri = 2.0 * fg_m[3] * Jm; // Area_ref = 2.0, sJ = Fscale * J

                FaultPairHost pair;
                pair.e_minus = e;
                pair.f_minus = f;
                pair.e_plus = ep;
                pair.f_plus = fp;
                pair.nx = fg_m[0];
                pair.ny = fg_m[1];
                pair.nz = fg_m[2];
                pair.fscale_minus = fg_m[3];
                pair.fscale_plus = fg_p[3];
                pair.area = area_tri;
                mesh.fault_pairs.push_back(pair);
            }
        }
    }
    mesh.num_fault_faces = static_cast<int>(mesh.fault_pairs.size());
    mesh.fault_minus_node.resize(static_cast<std::size_t>(mesh.num_fault_faces) * Nfp);
    mesh.fault_plus_node.resize(static_cast<std::size_t>(mesh.num_fault_faces) * Nfp);
    mesh.fault_plus_fnode.resize(static_cast<std::size_t>(mesh.num_fault_faces) * Nfp);
    mesh.fault_x.resize(static_cast<std::size_t>(mesh.num_fault_faces) * Nfp);
    mesh.fault_y.resize(static_cast<std::size_t>(mesh.num_fault_faces) * Nfp);
    mesh.fault_z.resize(static_cast<std::size_t>(mesh.num_fault_faces) * Nfp);

    for (int fid = 0; fid < mesh.num_fault_faces; ++fid) {
        const auto& fp = mesh.fault_pairs[fid];
        for (int i = 0; i < Nfp; ++i) {
            int m_minus = basis.Fmask[fp.f_minus * Nfp + i];
            std::size_t map_idx = (static_cast<std::size_t>(fp.e_minus) * 4 + fp.f_minus) * Nfp + i;
            int m_plus = mesh.face_mapP[map_idx];
            int j_plus = face_perm_to_neigh_fnode[map_idx];
            std::size_t gf = static_cast<std::size_t>(fid) * Nfp + i;
            mesh.fault_minus_node[gf] = m_minus;
            mesh.fault_plus_node[gf] = m_plus;
            mesh.fault_plus_fnode[gf] = j_plus;
            std::size_t gnode = static_cast<std::size_t>(fp.e_minus) * Np + m_minus;
            mesh.fault_x[gf] = mesh.node_x[gnode];
            mesh.fault_y[gf] = mesh.node_y[gnode];
            mesh.fault_z[gf] = mesh.node_z[gnode];
        }
    }
}

} // namespace detail

// ============================================================================
// 1. Native Gmsh v4.1 ASCII (.msh) Reader for Unstructured Graded 3D Meshes
// ============================================================================
inline TetMesh3D load_gmsh_msh4(const std::string& filename,
                                const TetBasis3D& basis,
                                int max_lts_levels,
                                double rho = 2670.0,
                                double mu = 3.2038123e10,
                                double lam = 3.2043754e10,
                                int outer_bc_type = BC_ABSORBING) {
    std::ifstream in(filename);
    if (!in) {
        throw std::runtime_error("Cannot open Gmsh file: " + filename);
    }

    std::unordered_map<int, int> surf_entity_to_phys;
    std::unordered_map<int, int> node_tag_to_idx;
    std::vector<std::array<double, 3>> verts;
    std::unordered_map<TriKey, int, TriKeyHash> tagged_tris;
    std::vector<std::array<int, 4>> tets;

    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line == "$Entities") {
            int np = 0, nc = 0, ns = 0, nv = 0;
            in >> np >> nc >> ns >> nv;
            for (int i = 0; i < np; ++i) {
                int tag, nphys; double x, y, z;
                in >> tag >> x >> y >> z >> nphys;
                for (int k = 0; k < nphys; ++k) { int pt; in >> pt; }
            }
            for (int i = 0; i < nc; ++i) {
                int tag, nphys, nbnd; double b0, b1, b2, b3, b4, b5;
                in >> tag >> b0 >> b1 >> b2 >> b3 >> b4 >> b5 >> nphys;
                for (int k = 0; k < nphys; ++k) { int pt; in >> pt; }
                in >> nbnd;
                for (int k = 0; k < nbnd; ++k) { int bt; in >> bt; }
            }
            for (int i = 0; i < ns; ++i) {
                int tag, nphys, nbnd; double b0, b1, b2, b3, b4, b5;
                in >> tag >> b0 >> b1 >> b2 >> b3 >> b4 >> b5 >> nphys;
                int phys_tag = 0;
                for (int k = 0; k < nphys; ++k) {
                    int pt; in >> pt;
                    if (k == 0) phys_tag = pt;
                }
                surf_entity_to_phys[tag] = phys_tag;
                in >> nbnd;
                for (int k = 0; k < nbnd; ++k) { int bt; in >> bt; }
            }
            for (int i = 0; i < nv; ++i) {
                int tag, nphys, nbnd; double b0, b1, b2, b3, b4, b5;
                in >> tag >> b0 >> b1 >> b2 >> b3 >> b4 >> b5 >> nphys;
                for (int k = 0; k < nphys; ++k) { int pt; in >> pt; }
                in >> nbnd;
                for (int k = 0; k < nbnd; ++k) { int bt; in >> bt; }
            }
        } else if (line == "$Nodes") {
            std::size_t nblocks = 0, ntotal = 0, min_tag = 0, max_tag = 0;
            in >> nblocks >> ntotal >> min_tag >> max_tag;
            verts.resize(ntotal);
            node_tag_to_idx.reserve(ntotal * 2);
            std::size_t v_cursor = 0;
            for (std::size_t b = 0; b < nblocks; ++b) {
                int edim, etag, param;
                std::size_t ninb;
                in >> edim >> etag >> param >> ninb;
                std::vector<int> tags(ninb);
                for (std::size_t i = 0; i < ninb; ++i) in >> tags[i];
                for (std::size_t i = 0; i < ninb; ++i) {
                    double x, y, z;
                    in >> x >> y >> z;
                    node_tag_to_idx[tags[i]] = static_cast<int>(v_cursor);
                    verts[v_cursor] = {x, y, z};
                    ++v_cursor;
                }
            }
        } else if (line == "$Elements") {
            std::size_t nblocks = 0, ntotal = 0, min_tag = 0, max_tag = 0;
            in >> nblocks >> ntotal >> min_tag >> max_tag;
            for (std::size_t b = 0; b < nblocks; ++b) {
                int edim, etag, etype;
                std::size_t ninb;
                in >> edim >> etag >> etype >> ninb;
                if (etype == 2) { // 3-node triangle
                    int phys = 0;
                    auto it = surf_entity_to_phys.find(etag);
                    if (it != surf_entity_to_phys.end()) phys = it->second;
                    for (std::size_t i = 0; i < ninb; ++i) {
                        std::size_t eltag; int t0, t1, t2;
                        in >> eltag >> t0 >> t1 >> t2;
                        int v0 = node_tag_to_idx.at(t0);
                        int v1 = node_tag_to_idx.at(t1);
                        int v2 = node_tag_to_idx.at(t2);
                        tagged_tris[make_tri_key(v0, v1, v2)] = phys;
                    }
                } else if (etype == 4) { // 4-node tetrahedron
                    tets.reserve(tets.size() + ninb);
                    for (std::size_t i = 0; i < ninb; ++i) {
                        std::size_t eltag; int t0, t1, t2, t3;
                        in >> eltag >> t0 >> t1 >> t2 >> t3;
                        tets.push_back({
                            node_tag_to_idx.at(t0),
                            node_tag_to_idx.at(t1),
                            node_tag_to_idx.at(t2),
                            node_tag_to_idx.at(t3)
                        });
                    }
                } else {
                    std::getline(in, line); // finish header line
                    for (std::size_t i = 0; i < ninb; ++i) std::getline(in, line);
                }
            }
        }
    }

    detail::ensure_positive_tet_volumes(tets, verts);
    const int E = static_cast<int>(tets.size());

    TetMesh3D mesh;
    mesh.set_material(rho, mu, lam);
    mesh.num_verts = static_cast<int>(verts.size());
    mesh.num_elems = E;
    mesh.verts = std::move(verts);
    mesh.elem_verts = std::move(tets);

    // Pair faces using TriKey hash map
    struct HalfFace { int e, f; };
    std::unordered_map<TriKey, HalfFace, TriKeyHash> half_map;
    half_map.reserve(static_cast<std::size_t>(E) * 3);

    std::vector<int> raw_bc(E * 4, BC_ABSORBING);
    std::vector<int> raw_ne(E * 4, -1);
    std::vector<int> raw_nf(E * 4, -1);

    for (int e = 0; e < E; ++e) {
        const auto& tet = mesh.elem_verts[e];
        double yc_e = 0.25 * (mesh.verts[tet[0]][1] + mesh.verts[tet[1]][1] +
                              mesh.verts[tet[2]][1] + mesh.verts[tet[3]][1]);
        for (int f = 0; f < 4; ++f) {
            int va = tet[detail::TET_FACE_VERTS[f][0]];
            int vb = tet[detail::TET_FACE_VERTS[f][1]];
            int vc = tet[detail::TET_FACE_VERTS[f][2]];
            TriKey tk = make_tri_key(va, vb, vc);

            auto hit = half_map.find(tk);
            if (hit == half_map.end()) {
                half_map[tk] = {e, f};
            } else {
                int e2 = hit->second.e;
                int f2 = hit->second.f;
                half_map.erase(hit);

                raw_ne[e * 4 + f] = e2;
                raw_nf[e * 4 + f] = f2;
                raw_ne[e2 * 4 + f2] = e;
                raw_nf[e2 * 4 + f2] = f;

                auto tit = tagged_tris.find(tk);
                if (tit != tagged_tris.end() && tit->second == 103) {
                    const auto& tet2 = mesh.elem_verts[e2];
                    double yc_2 = 0.25 * (mesh.verts[tet2[0]][1] + mesh.verts[tet2[1]][1] +
                                          mesh.verts[tet2[2]][1] + mesh.verts[tet2[3]][1]);
                    if (yc_e < yc_2) {
                        raw_bc[e * 4 + f] = BC_FAULT_MINUS;
                        raw_bc[e2 * 4 + f2] = BC_FAULT_PLUS;
                    } else {
                        raw_bc[e2 * 4 + f2] = BC_FAULT_MINUS;
                        raw_bc[e * 4 + f] = BC_FAULT_PLUS;
                    }
                } else {
                    raw_bc[e * 4 + f] = BC_INTERIOR;
                    raw_bc[e2 * 4 + f2] = BC_INTERIOR;
                }
            }
        }
    }

    // Remaining unmatched faces in half_map are external domain boundaries
    for (const auto& kv : half_map) {
        int e = kv.second.e;
        int f = kv.second.f;
        auto tit = tagged_tris.find(kv.first);
        if (tit != tagged_tris.end() && tit->second == 101) {
            raw_bc[e * 4 + f] = BC_FREE_SURF;
        } else {
            // Fallback z == 0 check if physical tag missing
            const auto& a = mesh.verts[kv.first.v[0]];
            const auto& b = mesh.verts[kv.first.v[1]];
            const auto& c = mesh.verts[kv.first.v[2]];
            if (std::abs(a[2]) < 1e-3 && std::abs(b[2]) < 1e-3 && std::abs(c[2]) < 1e-3) {
                raw_bc[e * 4 + f] = BC_FREE_SURF;
            } else {
                raw_bc[e * 4 + f] = outer_bc_type;
            }
        }
    }

    std::vector<std::array<double, 3>> empty_shifts;
    detail::finalize_mesh(mesh, basis, max_lts_levels, raw_bc, raw_ne, raw_nf, empty_shifts);
    return mesh;
}

// ============================================================================
// 2. Smoothly Graded & Obliquely Warped 3D Periodic Tetrahedral Mesh
//    Used for Test 1: Exact 3D Elastic Wave Convergence (GTS, 2:1 & 4:1 LTS)
// ============================================================================
inline TetMesh3D build_periodic_warped_tet_mesh(int K,
                                                double L,
                                                double warp_amp,
                                                double grade_amp,
                                                const TetBasis3D& basis,
                                                int max_lts_levels,
                                                double rho = 1.0,
                                                double mu = 1.0,
                                                double lam = 1.0) {
    // Kuhn subdivision of [0, 1]^3 into 6 * K^3 conforming tetrahedra
    static constexpr int KUHN_TETS[6][4] = {
        {0, 1, 3, 7},
        {0, 1, 5, 7},
        {0, 4, 5, 7},
        {0, 4, 6, 7},
        {0, 2, 6, 7},
        {0, 2, 3, 7}
    };
    const int nv1 = K + 1;
    auto vid = [&](int i, int j, int k) { return (i * nv1 + j) * nv1 + k; };

    std::vector<std::array<double, 3>> verts(nv1 * nv1 * nv1);
    for (int i = 0; i <= K; ++i) {
        double u = double(i) / double(K);
        for (int j = 0; j <= K; ++j) {
            double v = double(j) / double(K);
            for (int k = 0; k <= K; ++k) {
                double w = double(k) / double(K);
                // C^infty-periodic 3D isotropic grading + oblique warping:
                // r_in_max / r_in_min = (1 + grade_amp) / (1 - grade_amp) -> exact 2:1 and 4:1 LTS clusters!
                double gu = u + (grade_amp / (2.0 * PI_D)) * std::sin(2.0 * PI_D * u);
                double gv = v + (grade_amp / (2.0 * PI_D)) * std::sin(2.0 * PI_D * v);
                double gw = w + (grade_amp / (2.0 * PI_D)) * std::sin(2.0 * PI_D * w);
                double xp = L * (gu + warp_amp * std::sin(2.0 * PI_D * v) * std::sin(2.0 * PI_D * w));
                double yp = L * (gv + 0.5 * warp_amp * std::sin(2.0 * PI_D * u) * std::sin(2.0 * PI_D * w));
                double zp = L * (gw + warp_amp * std::sin(2.0 * PI_D * u) * std::sin(2.0 * PI_D * v));
                verts[vid(i, j, k)] = {xp, yp, zp};
            }
        }
    }

    std::vector<std::array<int, 4>> tets;
    tets.reserve(6 * K * K * K);
    std::vector<std::array<int, 3>> vert_ijk(nv1 * nv1 * nv1);
    for (int i = 0; i <= K; ++i)
        for (int j = 0; j <= K; ++j)
            for (int k = 0; k <= K; ++k)
                vert_ijk[vid(i, j, k)] = {i, j, k};

    for (int i = 0; i < K; ++i) {
        for (int j = 0; j < K; ++j) {
            for (int k = 0; k < K; ++k) {
                int c[8] = {
                    vid(i, j, k),     vid(i+1, j, k),   vid(i, j+1, k),   vid(i+1, j+1, k),
                    vid(i, j, k+1),   vid(i+1, j, k+1), vid(i, j+1, k+1), vid(i+1, j+1, k+1)
                };
                for (int s = 0; s < 6; ++s) {
                    tets.push_back({c[KUHN_TETS[s][0]], c[KUHN_TETS[s][1]],
                                    c[KUHN_TETS[s][2]], c[KUHN_TETS[s][3]]});
                }
            }
        }
    }

    detail::ensure_positive_tet_volumes(tets, verts);
    const int E = static_cast<int>(tets.size());

    // Periodic face pairing: map vertex (i, j, k) modulo K!
    auto pvid = [&](int v) {
        auto ijk = vert_ijk[v];
        return ((ijk[0] % K) * K + (ijk[1] % K)) * K + (ijk[2] % K);
    };

    struct HalfFaceP { int e, f; };
    std::unordered_map<TriKey, HalfFaceP, TriKeyHash> half_map;
    half_map.reserve(static_cast<std::size_t>(E) * 3);

    std::vector<int> raw_bc(E * 4, BC_INTERIOR);
    std::vector<int> raw_ne(E * 4, -1);
    std::vector<int> raw_nf(E * 4, -1);
    std::vector<std::array<double, 3>> raw_shift(E * 4, {0.0, 0.0, 0.0});

    for (int e = 0; e < E; ++e) {
        const auto& tet = tets[e];
        for (int f = 0; f < 4; ++f) {
            int va = tet[detail::TET_FACE_VERTS[f][0]];
            int vb = tet[detail::TET_FACE_VERTS[f][1]];
            int vc = tet[detail::TET_FACE_VERTS[f][2]];
            TriKey pkey = make_tri_key(pvid(va), pvid(vb), pvid(vc));
            auto hit = half_map.find(pkey);
            if (hit == half_map.end()) {
                half_map[pkey] = {e, f};
            } else {
                int e2 = hit->second.e;
                int f2 = hit->second.f;
                half_map.erase(hit);

                raw_ne[e * 4 + f] = e2;
                raw_nf[e * 4 + f] = f2;
                raw_ne[e2 * 4 + f2] = e;
                raw_nf[e2 * 4 + f2] = f;

                // Compute periodic shift = centroid(e,f) - centroid(e2,f2) rounded to multiples of L
                double cx1 = (verts[va][0] + verts[vb][0] + verts[vc][0]) / 3.0;
                double cy1 = (verts[va][1] + verts[vb][1] + verts[vc][1]) / 3.0;
                double cz1 = (verts[va][2] + verts[vb][2] + verts[vc][2]) / 3.0;
                int ua = tets[e2][detail::TET_FACE_VERTS[f2][0]];
                int ub = tets[e2][detail::TET_FACE_VERTS[f2][1]];
                int uc = tets[e2][detail::TET_FACE_VERTS[f2][2]];
                double cx2 = (verts[ua][0] + verts[ub][0] + verts[uc][0]) / 3.0;
                double cy2 = (verts[ua][1] + verts[ub][1] + verts[uc][1]) / 3.0;
                double cz2 = (verts[ua][2] + verts[ub][2] + verts[uc][2]) / 3.0;

                double sx = std::round((cx1 - cx2) / L) * L;
                double sy = std::round((cy1 - cy2) / L) * L;
                double sz = std::round((cz1 - cz2) / L) * L;
                raw_shift[e * 4 + f] = {sx, sy, sz};
                raw_shift[e2 * 4 + f2] = {-sx, -sy, -sz};
            }
        }
    }
    if (!half_map.empty()) {
        throw std::runtime_error("Unmatched periodic faces in build_periodic_warped_tet_mesh");
    }

    TetMesh3D mesh;
    mesh.set_material(rho, mu, lam);
    mesh.num_verts = static_cast<int>(verts.size());
    mesh.num_elems = E;
    mesh.verts = std::move(verts);
    mesh.elem_verts = std::move(tets);

    detail::finalize_mesh(mesh, basis, max_lts_levels, raw_bc, raw_ne, raw_nf, raw_shift);
    return mesh;
}

// ============================================================================
// 3. Standalone Graded & Non-Axis-Aligned 3D Fault-Box Tetrahedral Mesh
//    Used for Test 2: Static Discontinuous Stress & Near-Critical Fault
//    Equilibrium Fixed-Point Test (GTS & 2:1 / 4:1 LTS)
// ============================================================================
inline TetMesh3D build_graded_fault_box_tet_mesh(int Kx, int Ky_half, int Kz,
                                                 double Lx, double Ly_half, double Lz,
                                                 double grade_y,
                                                 double warp_int,
                                                 const TetBasis3D& basis,
                                                 int max_lts_levels,
                                                 double rho = 2670.0,
                                                 double mu = 3.2038123e10,
                                                 double lam = 3.2043754e10,
                                                 int outer_bc = BC_ABSORBING,
                                                 const std::function<void(double, double, double, int, double&, double&, double&)>& mat_fn = nullptr) {
    static constexpr int KUHN_TETS[6][4] = {
        {0, 1, 3, 7},
        {0, 1, 5, 7},
        {0, 4, 5, 7},
        {0, 4, 6, 7},
        {0, 2, 6, 7},
        {0, 2, 3, 7}
    };
    const int Ky = 2 * Ky_half;
    const int nx1 = Kx + 1, ny1 = Ky + 1, nz1 = Kz + 1;
    auto vid = [&](int i, int j, int k) { return (i * ny1 + j) * nz1 + k; };

    std::vector<std::array<double, 3>> verts(nx1 * ny1 * nz1);
    for (int i = 0; i <= Kx; ++i) {
        double u = 2.0 * double(i) / double(Kx) - 1.0; // [-1, 1]
        for (int j = 0; j <= Ky; ++j) {
            double s = double(j - Ky_half) / double(Ky_half); // [-1, 1], fault at j == Ky_half (s == 0)
            double sgn = (s >= 0.0) ? 1.0 : -1.0;
            double as = std::abs(s);
            // Smooth exponential/polynomial grading away from fault y = 0:
            // When grade_y > 0, spacing grows smoothly by exp(grade_y) from fault (s=0) to outer wall (|s|=1)
            double y_mapped = (grade_y > 1e-8)
                ? sgn * Ly_half * (std::exp(grade_y * as) - 1.0) / (std::exp(grade_y) - 1.0)
                : sgn * Ly_half * as;
            for (int k = 0; k <= Kz; ++k) {
                double w = double(k) / double(Kz) - 1.0; // [-1, 0], free surface at k == Kz (w == 0)
                // Smooth interior oblique warping (vanishing on outer box walls; can gently curve fault or keep planar)
                double env_x = (1.0 - u * u);
                double env_y = (1.0 - s * s);
                double env_z = -w * (1.0 + w);
                double x = 0.5 * Lx * u + warp_int * (Lx / Kx) * env_x * std::sin(PI_D * s) * std::cos(PI_D * w);
                double y = y_mapped + warp_int * (Ly_half / Ky_half) * env_x * env_y * env_z * std::sin(2.0 * PI_D * u);
                double z = Lz * w + warp_int * (Lz / Kz) * env_z * std::sin(PI_D * u) * std::sin(PI_D * s);
                verts[vid(i, j, k)] = {x, y, z};
            }
        }
    }

    std::vector<std::array<int, 4>> tets;
    tets.reserve(6 * Kx * Ky * Kz);
    for (int i = 0; i < Kx; ++i) {
        for (int j = 0; j < Ky; ++j) {
            for (int k = 0; k < Kz; ++k) {
                int c[8] = {
                    vid(i, j, k),     vid(i+1, j, k),   vid(i, j+1, k),   vid(i+1, j+1, k),
                    vid(i, j, k+1),   vid(i+1, j, k+1), vid(i, j+1, k+1), vid(i+1, j+1, k+1)
                };
                for (int s = 0; s < 6; ++s) {
                    tets.push_back({c[KUHN_TETS[s][0]], c[KUHN_TETS[s][1]],
                                    c[KUHN_TETS[s][2]], c[KUHN_TETS[s][3]]});
                }
            }
        }
    }

    detail::ensure_positive_tet_volumes(tets, verts);
    const int E = static_cast<int>(tets.size());

    // Identify fault vertices (those on index plane j == Ky_half)
    std::vector<uint8_t> is_fault_vert(verts.size(), 0);
    std::vector<uint8_t> is_free_vert(verts.size(), 0);
    for (int i = 0; i <= Kx; ++i) {
        for (int k = 0; k <= Kz; ++k) is_fault_vert[vid(i, Ky_half, k)] = 1;
        for (int j = 0; j <= Ky; ++j) is_free_vert[vid(i, j, Kz)] = 1;
    }

    struct HalfFace { int e, f; };
    std::unordered_map<TriKey, HalfFace, TriKeyHash> half_map;
    half_map.reserve(static_cast<std::size_t>(E) * 3);

    std::vector<int> raw_bc(E * 4, outer_bc);
    std::vector<int> raw_ne(E * 4, -1);
    std::vector<int> raw_nf(E * 4, -1);

    for (int e = 0; e < E; ++e) {
        const auto& tet = tets[e];
        double yc_e = 0.25 * (verts[tet[0]][1] + verts[tet[1]][1] +
                              verts[tet[2]][1] + verts[tet[3]][1]);
        for (int f = 0; f < 4; ++f) {
            int va = tet[detail::TET_FACE_VERTS[f][0]];
            int vb = tet[detail::TET_FACE_VERTS[f][1]];
            int vc = tet[detail::TET_FACE_VERTS[f][2]];
            TriKey tk = make_tri_key(va, vb, vc);
            auto hit = half_map.find(tk);
            if (hit == half_map.end()) {
                half_map[tk] = {e, f};
            } else {
                int e2 = hit->second.e;
                int f2 = hit->second.f;
                half_map.erase(hit);
                raw_ne[e * 4 + f] = e2;
                raw_nf[e * 4 + f] = f2;
                raw_ne[e2 * 4 + f2] = e;
                raw_nf[e2 * 4 + f2] = f;

                if (is_fault_vert[va] && is_fault_vert[vb] && is_fault_vert[vc]) {
                    const auto& tet2 = tets[e2];
                    double yc_2 = 0.25 * (verts[tet2[0]][1] + verts[tet2[1]][1] +
                                          verts[tet2[2]][1] + verts[tet2[3]][1]);
                    if (yc_e < yc_2) {
                        raw_bc[e * 4 + f] = BC_FAULT_MINUS;
                        raw_bc[e2 * 4 + f2] = BC_FAULT_PLUS;
                    } else {
                        raw_bc[e2 * 4 + f2] = BC_FAULT_MINUS;
                        raw_bc[e * 4 + f] = BC_FAULT_PLUS;
                    }
                } else {
                    raw_bc[e * 4 + f] = BC_INTERIOR;
                    raw_bc[e2 * 4 + f2] = BC_INTERIOR;
                }
            }
        }
    }

    for (const auto& kv : half_map) {
        int e = kv.second.e;
        int f = kv.second.f;
        if (is_free_vert[kv.first.v[0]] && is_free_vert[kv.first.v[1]] && is_free_vert[kv.first.v[2]]) {
            raw_bc[e * 4 + f] = BC_FREE_SURF;
        } else {
            raw_bc[e * 4 + f] = outer_bc;
        }
    }

    TetMesh3D mesh;
    mesh.set_material(rho, mu, lam);
    mesh.num_verts = static_cast<int>(verts.size());
    mesh.num_elems = E;
    mesh.verts = std::move(verts);
    mesh.elem_verts = std::move(tets);
    if (mat_fn) {
        mesh.elem_rho.resize(E);
        mesh.elem_lam.resize(E);
        mesh.elem_mu.resize(E);
        for (int e = 0; e < E; ++e) {
            const auto& tet = mesh.elem_verts[e];
            double xc = 0.25 * (mesh.verts[tet[0]][0] + mesh.verts[tet[1]][0] + mesh.verts[tet[2]][0] + mesh.verts[tet[3]][0]);
            double yc = 0.25 * (mesh.verts[tet[0]][1] + mesh.verts[tet[1]][1] + mesh.verts[tet[2]][1] + mesh.verts[tet[3]][1]);
            double zc = 0.25 * (mesh.verts[tet[0]][2] + mesh.verts[tet[1]][2] + mesh.verts[tet[2]][2] + mesh.verts[tet[3]][2]);
            double re = rho, le = lam, me = mu;
            mat_fn(xc, yc, zc, e, re, le, me);
            mesh.elem_rho[e] = re;
            mesh.elem_lam[e] = le;
            mesh.elem_mu[e]  = me;
        }
    }

    std::vector<std::array<double, 3>> empty_shifts;
    detail::finalize_mesh(mesh, basis, max_lts_levels, raw_bc, raw_ne, raw_nf, empty_shifts);
    return mesh;
}

} // namespace wb_ader3d
