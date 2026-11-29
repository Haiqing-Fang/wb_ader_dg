#pragma once
// ============================================================================
// dg_basis3d.hpp
// Exact FP64 Hesthaven-Warburton 3D Nodal Tetrahedral DG Basis (Orders N=1..5)
// Orthonormal PKD modal basis, Warp & Blend nodes, Dr/Ds/Dt, LIFT, Mass,
// optional modal velocity filter (strictly unused when eps == 0),
// Gauss-Legendre time quadrature, and FC-WB-ADER predictor weights.
// ============================================================================

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace wb_ader3d {

constexpr double PI_D = 3.141592653589793238462643383279502884;

inline int num_tet_nodes(int N) { return (N + 1) * (N + 2) * (N + 3) / 6; }
inline int num_tri_nodes(int N) { return (N + 1) * (N + 2) / 2; }

// Orthonormal Jacobi polynomial P_n^{(alpha, beta)}(x) on [-1, 1]
inline double jacobiP(double x, double alpha, double beta, int n) {
    long double xl = x, al = alpha, bl = beta;
    long double gamma0 = std::pow(2.0L, al + bl + 1.0L) / (al + bl + 1.0L) *
                         std::tgamma(al + 1.0L) * std::tgamma(bl + 1.0L) /
                         std::tgamma(al + bl + 1.0L);
    long double p0 = 1.0L / std::sqrt(gamma0);
    if (n == 0) return static_cast<double>(p0);

    long double gamma1 = (al + 1.0L) * (bl + 1.0L) / (al + bl + 3.0L) * gamma0;
    long double p1 = ((al + bl + 2.0L) * xl * 0.5L + (al - bl) * 0.5L) / std::sqrt(gamma1);
    if (n == 1) return static_cast<double>(p1);

    long double aold = 2.0L / (2.0L + al + bl) *
                       std::sqrt((al + 1.0L) * (bl + 1.0L) / (al + bl + 3.0L));
    long double p_prev = p0, p_curr = p1;
    for (int i = 1; i <= n - 1; ++i) {
        long double h1 = 2.0L * i + al + bl;
        long double anew = 2.0L / (h1 + 2.0L) *
                           std::sqrt((i + 1.0L) * (i + 1.0L + al + bl) *
                                     (i + 1.0L + al) * (i + 1.0L + bl) /
                                     ((h1 + 1.0L) * (h1 + 3.0L)));
        long double bnew = -(al * al - bl * bl) / (h1 * (h1 + 2.0L));
        long double p_next = ((xl - bnew) * p_curr - aold * p_prev) / anew;
        p_prev = p_curr;
        p_curr = p_next;
        aold = anew;
    }
    return static_cast<double>(p_curr);
}

inline double gradJacobiP(double x, double alpha, double beta, int n) {
    if (n == 0) return 0.0;
    return std::sqrt(double(n) * (double(n) + alpha + beta + 1.0)) *
           jacobiP(x, alpha + 1.0, beta + 1.0, n - 1);
}

inline void rs_to_ab(double r, double s, double& a, double& b) {
    a = (std::abs(s - 1.0) > 1e-12) ? (2.0 * (1.0 + r) / (1.0 - s) - 1.0) : -1.0;
    b = s;
}

inline void rst_to_abc(double r, double s, double t, double& a, double& b, double& c) {
    a = (std::abs(s + t) > 1e-12) ? (2.0 * (1.0 + r) / (-s - t) - 1.0) : -1.0;
    b = (std::abs(t - 1.0) > 1e-12) ? (2.0 * (1.0 + s) / (1.0 - t) - 1.0) : -1.0;
    c = t;
}

inline double simplex2DP(double a, double b, int i, int j) {
    double h1 = jacobiP(a, 0.0, 0.0, i);
    double h2 = jacobiP(b, 2.0 * i + 1.0, 0.0, j);
    return std::sqrt(2.0) * h1 * h2 * std::pow(1.0 - b, i);
}

inline double simplex3DP(double a, double b, double c, int i, int j, int k) {
    double h1 = jacobiP(a, 0.0, 0.0, i);
    double h2 = jacobiP(b, 2.0 * i + 1.0, 0.0, j);
    double h3 = jacobiP(c, 2.0 * (i + j) + 2.0, 0.0, k);
    return 2.0 * std::sqrt(2.0) * h1 * h2 * std::pow(1.0 - b, i) *
           h3 * std::pow(1.0 - c, i + j);
}

inline void gradSimplex3DP(double a, double b, double c, int id, int jd, int kd,
                           double& dPdr, double& dPds, double& dPdt) {
    double fa = jacobiP(a, 0.0, 0.0, id);
    double dfa = gradJacobiP(a, 0.0, 0.0, id);
    double gb = jacobiP(b, 2.0 * id + 1.0, 0.0, jd);
    double dgb = gradJacobiP(b, 2.0 * id + 1.0, 0.0, jd);
    double hc = jacobiP(c, 2.0 * (id + jd) + 2.0, 0.0, kd);
    double dhc = gradJacobiP(c, 2.0 * (id + jd) + 2.0, 0.0, kd);

    dPdr = dfa * gb * hc;
    if (id > 0) dPdr *= std::pow(0.5 * (1.0 - b), id - 1);
    if (id + jd > 0) dPdr *= std::pow(0.5 * (1.0 - c), id + jd - 1);

    dPds = 0.5 * (1.0 + a) * dPdr;
    double tmp = dgb * std::pow(0.5 * (1.0 - b), id);
    if (id > 0) tmp += (-0.5 * id) * gb * std::pow(0.5 * (1.0 - b), id - 1);
    if (id + jd > 0) tmp *= std::pow(0.5 * (1.0 - c), id + jd - 1);
    tmp = fa * tmp * hc;
    dPds += tmp;

    dPdt = 0.5 * (1.0 + a) * dPdr + 0.5 * (1.0 + b) * tmp;
    tmp = dhc * std::pow(0.5 * (1.0 - c), id + jd);
    if (id + jd > 0) tmp -= 0.5 * (id + jd) * (hc * std::pow(0.5 * (1.0 - c), id + jd - 1));
    tmp = fa * gb * tmp * std::pow(0.5 * (1.0 - b), id);
    dPdt += tmp;

    double scale = std::pow(2.0, 2.0 * id + jd + 1.5);
    dPdr *= scale;
    dPds *= scale;
    dPdt *= scale;
}

// High-precision dense matrix inversion via partial-pivoting Gauss-Jordan in long double
inline std::vector<double> invert_matrix(const std::vector<double>& A, int n) {
    std::vector<long double> M(n * 2 * n, 0.0L);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) M[i * (2 * n) + j] = A[i * n + j];
        M[i * (2 * n) + (n + i)] = 1.0L;
    }
    for (int col = 0; col < n; ++col) {
        int piv = col;
        long double maxv = std::abs(M[col * (2 * n) + col]);
        for (int r = col + 1; r < n; ++r) {
            long double v = std::abs(M[r * (2 * n) + col]);
            if (v > maxv) { maxv = v; piv = r; }
        }
        if (maxv < 1e-25L) {
            throw std::runtime_error("Singular matrix in DG basis construction");
        }
        if (piv != col) {
            for (int j = 0; j < 2 * n; ++j)
                std::swap(M[col * (2 * n) + j], M[piv * (2 * n) + j]);
        }
        long double diag = M[col * (2 * n) + col];
        for (int j = 0; j < 2 * n; ++j) M[col * (2 * n) + j] /= diag;
        for (int r = 0; r < n; ++r) {
            if (r == col) continue;
            long double factor = M[r * (2 * n) + col];
            for (int j = 0; j < 2 * n; ++j)
                M[r * (2 * n) + j] -= factor * M[col * (2 * n) + j];
        }
    }
    std::vector<double> invA(n * n);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            invA[i * n + j] = static_cast<double>(M[i * (2 * n) + (n + j)]);
    return invA;
}

inline std::vector<double> matmul(const std::vector<double>& A,
                                  const std::vector<double>& B,
                                  int m, int k, int n) {
    std::vector<double> C(m * n, 0.0);
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            long double s = 0.0L;
            for (int p = 0; p < k; ++p)
                s += static_cast<long double>(A[i * k + p]) * B[p * n + j];
            C[i * n + j] = static_cast<double>(s);
        }
    }
    return C;
}

// 1D Gauss-Lobatto-Legendre nodes in descending order (+1 to -1), matching mod_nodes.F90
inline std::vector<double> get_gll_desc(int N) {
    int ngll = N + 1;
    std::vector<double> x(ngll);
    for (int i = 0; i < ngll; ++i) x[i] = std::cos(PI_D * double(i) / double(N));
    if (N >= 2) {
        for (int i = 1; i < ngll - 1; ++i) {
            long double xi = x[i];
            for (int it = 0; it < 50; ++it) {
                long double p0 = 1.0L, p1 = xi;
                for (int k = 2; k <= N; ++k) {
                    long double pk = ((2.0L * k - 1.0L) * xi * p1 - (k - 1.0L) * p0) / k;
                    p0 = p1;
                    p1 = pk;
                }
                long double dx = (xi * p1 - p0) / (static_cast<long double>(ngll) * p1);
                xi -= dx;
                if (std::abs(dx) < 1e-18L) break;
            }
            x[i] = static_cast<double>(xi);
        }
    }
    return x;
}

// 1D Gauss-Legendre quadrature on [0, 1]: nodes tau_q in (0, 1), weights w_q summing to 1
inline void gauss_legendre_01(int Q, std::vector<double>& tau, std::vector<double>& w) {
    tau.resize(Q);
    w.resize(Q);
    for (int i = 0; i < Q; ++i) {
        long double z = std::cos(PI_D * (i + 0.75L) / (Q + 0.5L));
        long double pp = 0.0L;
        for (int it = 0; it < 60; ++it) {
            long double p1 = 1.0L, p2 = 0.0L;
            for (int j = 1; j <= Q; ++j) {
                long double p3 = p2;
                p2 = p1;
                p1 = ((2.0L * j - 1.0L) * z * p2 - (j - 1.0L) * p3) / j;
            }
            pp = Q * (z * p1 - p2) / (z * z - 1.0L);
            long double dz = p1 / pp;
            z -= dz;
            if (std::abs(dz) < 1e-18L) break;
        }
        int idx = Q - 1 - i; // ascending order
        tau[idx] = static_cast<double>(0.5L * (1.0L + z));
        w[idx] = static_cast<double>(1.0L / ((1.0L - z * z) * pp * pp));
    }
}

inline std::vector<double> eval_warpfactor(int N, const std::vector<double>& xnodes,
                                           const std::vector<double>& xout) {
    int ngll = N + 1;
    int np = static_cast<int>(xout.size());
    std::vector<double> xeq(ngll);
    double dx = 2.0 / double(N);
    for (int i = 0; i < ngll; ++i) {
        int j = ngll - 1 - i;
        xeq[i] = j * dx - 1.0;
    }
    std::vector<double> wf(np, 0.0);
    for (int k = 0; k < np; ++k) {
        double d = 0.0;
        for (int i = 0; i < ngll; ++i) {
            double e = xnodes[i] - xeq[i];
            double prod1 = 1.0, prod2 = 1.0;
            for (int j = 0; j < ngll; ++j) {
                if (i != j) {
                    prod1 *= (xout[k] - xeq[j]);
                    prod2 *= (xeq[i] - xeq[j]);
                }
            }
            d += e * (prod1 / prod2);
        }
        bool zerof = std::abs(xout[k]) < (1.0 - 1e-10);
        double zeroff = zerof ? 1.0 : 0.0;
        double sf = 1.0 - (zeroff * xout[k]) * (zeroff * xout[k]);
        wf[k] = d / sf + d * (zeroff - 1.0);
    }
    return wf;
}

inline void shiftwarp3d(int N, double alpha,
                        const std::vector<double>& L1,
                        const std::vector<double>& L2,
                        const std::vector<double>& L3,
                        std::vector<double>& wx,
                        std::vector<double>& wy) {
    int np = static_cast<int>(L1.size());
    wx.resize(np);
    wy.resize(np);
    auto xgll = get_gll_desc(N);
    std::vector<double> dL1(np), dL2(np), dL3(np);
    for (int i = 0; i < np; ++i) {
        dL1[i] = L3[i] - L2[i];
        dL2[i] = L1[i] - L3[i];
        dL3[i] = L2[i] - L1[i];
    }
    auto wf1 = eval_warpfactor(N, xgll, dL1);
    auto wf2 = eval_warpfactor(N, xgll, dL2);
    auto wf3 = eval_warpfactor(N, xgll, dL3);
    for (int i = 0; i < np; ++i) {
        double b1 = 4.0 * L2[i] * L3[i];
        double b2 = 4.0 * L1[i] * L3[i];
        double b3 = 4.0 * L1[i] * L2[i];
        double w1 = b1 * wf1[i] * (1.0 + (alpha * L1[i]) * (alpha * L1[i]));
        double w2 = b2 * wf2[i] * (1.0 + (alpha * L2[i]) * (alpha * L2[i]));
        double w3 = b3 * wf3[i] * (1.0 + (alpha * L3[i]) * (alpha * L3[i]));
        wx[i] = w1 + std::cos(2.0 * PI_D / 3.0) * w2 + std::cos(4.0 * PI_D / 3.0) * w3;
        wy[i] = std::sin(2.0 * PI_D / 3.0) * w2 + std::sin(4.0 * PI_D / 3.0) * w3;
    }
}

// Warp & Blend reference nodes (r, s, t) on T_ref = {r,s,t >= -1, r+s+t <= -1}
inline void warp_blend_tet_nodes(int N, std::vector<double>& r_out,
                                 std::vector<double>& s_out,
                                 std::vector<double>& t_out) {
    static const double alphastore[15] = {
        0.0, 0.0, 0.0, 0.1002, 1.1332, 1.5608, 1.3413, 1.2577,
        1.1603, 1.10153, 0.6080, 0.4523, 0.8856, 0.8717, 0.9655
    };
    double alpha = (N >= 1 && N <= 15) ? alphastore[N - 1] : 1.0;
    int np = num_tet_nodes(N);
    std::vector<double> r(np), s(np), t(np), L1(np), L2(np), L3(np), L4(np);
    int sk = 0;
    for (int n = 0; n <= N; ++n) {
        for (int m = 0; m <= N - n; ++m) {
            for (int q = 0; q <= N - n - m; ++q) {
                r[sk] = -1.0 + double(q) * 2.0 / double(N);
                s[sk] = -1.0 + double(m) * 2.0 / double(N);
                t[sk] = -1.0 + double(n) * 2.0 / double(N);
                L1[sk] = 0.5 * (1.0 + t[sk]);
                L2[sk] = 0.5 * (1.0 + s[sk]);
                L3[sk] = -0.5 * (1.0 + r[sk] + s[sk] + t[sk]);
                L4[sk] = 0.5 * (1.0 + r[sk]);
                ++sk;
            }
        }
    }

    const double v1[3] = {-1.0, -1.0 / std::sqrt(3.0), -1.0 / std::sqrt(6.0)};
    const double v2[3] = { 1.0, -1.0 / std::sqrt(3.0), -1.0 / std::sqrt(6.0)};
    const double v3[3] = { 0.0,  2.0 / std::sqrt(3.0), -1.0 / std::sqrt(6.0)};
    const double v4[3] = { 0.0,  0.0,                   3.0 / std::sqrt(6.0)};

    double t1[4][3], t2[4][3];
    for (int d = 0; d < 3; ++d) {
        t1[0][d] = v2[d] - v1[d];
        t1[1][d] = v2[d] - v1[d];
        t1[2][d] = v3[d] - v2[d];
        t1[3][d] = v3[d] - v1[d];
        t2[0][d] = v3[d] - 0.5 * (v1[d] + v2[d]);
        t2[1][d] = v4[d] - 0.5 * (v1[d] + v2[d]);
        t2[2][d] = v4[d] - 0.5 * (v2[d] + v3[d]);
        t2[3][d] = v4[d] - 0.5 * (v1[d] + v3[d]);
    }
    for (int f = 0; f < 4; ++f) {
        double n1 = std::sqrt(t1[f][0]*t1[f][0] + t1[f][1]*t1[f][1] + t1[f][2]*t1[f][2]);
        double n2 = std::sqrt(t2[f][0]*t2[f][0] + t2[f][1]*t2[f][1] + t2[f][2]*t2[f][2]);
        for (int d = 0; d < 3; ++d) { t1[f][d] /= n1; t2[f][d] /= n2; }
    }

    std::vector<std::array<double, 3>> xyz(np), shift(np, {0.0, 0.0, 0.0});
    for (int i = 0; i < np; ++i)
        for (int d = 0; d < 3; ++d)
            xyz[i][d] = L3[i]*v1[d] + L4[i]*v2[d] + L2[i]*v3[d] + L1[i]*v4[d];

    const double tol = 1e-10;
    for (int f = 0; f < 4; ++f) {
        const std::vector<double> *La, *Lb, *Lc, *Ld;
        if (f == 0)      { La = &L1; Lb = &L2; Lc = &L3; Ld = &L4; }
        else if (f == 1) { La = &L2; Lb = &L1; Lc = &L3; Ld = &L4; }
        else if (f == 2) { La = &L3; Lb = &L1; Lc = &L4; Ld = &L2; }
        else             { La = &L4; Lb = &L1; Lc = &L3; Ld = &L2; }

        std::vector<double> warp1, warp2;
        shiftwarp3d(N, alpha, *Lb, *Lc, *Ld, warp1, warp2);
        for (int j = 0; j < np; ++j) {
            double blend = (*Lb)[j] * (*Lc)[j] * (*Ld)[j];
            double denom = ((*Lb)[j] + 0.5 * (*La)[j]) *
                           ((*Lc)[j] + 0.5 * (*La)[j]) *
                           ((*Ld)[j] + 0.5 * (*La)[j]);
            if (denom > tol) {
                blend = (1.0 + (alpha * (*La)[j]) * (alpha * (*La)[j])) * blend / denom;
            }
            for (int d = 0; d < 3; ++d)
                shift[j][d] += (blend * warp1[j]) * t1[f][d] + (blend * warp2[j]) * t2[f][d];

            int nz_cnt = ((*Lb)[j] > tol ? 1 : 0) +
                         ((*Lc)[j] > tol ? 1 : 0) +
                         ((*Ld)[j] > tol ? 1 : 0);
            if ((*La)[j] < tol && nz_cnt < 3) {
                for (int d = 0; d < 3; ++d)
                    shift[j][d] = warp1[j] * t1[f][d] + warp2[j] * t2[f][d];
            }
        }
    }

    double A[9] = {
        0.5 * (v2[0] - v1[0]), 0.5 * (v3[0] - v1[0]), 0.5 * (v4[0] - v1[0]),
        0.5 * (v2[1] - v1[1]), 0.5 * (v3[1] - v1[1]), 0.5 * (v4[1] - v1[1]),
        0.5 * (v2[2] - v1[2]), 0.5 * (v3[2] - v1[2]), 0.5 * (v4[2] - v1[2])
    };
    auto invA = invert_matrix(std::vector<double>(A, A + 9), 3);
    double off[3];
    for (int d = 0; d < 3; ++d)
        off[d] = 0.5 * (v2[d] + v3[d] + v4[d] - v1[d]);

    r_out.resize(np);
    s_out.resize(np);
    t_out.resize(np);
    for (int i = 0; i < np; ++i) {
        double bx = xyz[i][0] + shift[i][0] - off[0];
        double by = xyz[i][1] + shift[i][1] - off[1];
        double bz = xyz[i][2] + shift[i][2] - off[2];
        r_out[i] = invA[0] * bx + invA[1] * by + invA[2] * bz;
        s_out[i] = invA[3] * bx + invA[4] * by + invA[5] * bz;
        t_out[i] = invA[6] * bx + invA[7] * by + invA[8] * bz;
    }
}

struct TetBasis3D {
    int N;
    int Np;
    int Nfp;
    std::vector<double> r, s, t;
    std::vector<double> Vdm, invVdm, Mass;
    std::vector<double> Dr, Ds, Dt;
    std::vector<int> Fmask;          // [4 * Nfp], face f at Fmask[f * Nfp + i]
    std::vector<double> LIFT;        // [Np * (4 * Nfp)]
    std::vector<double> Mass2D_face; // [Nfp * Nfp] on reference 2D triangle (area 2)
    std::vector<double> Wdamp;       // [Np * Np] modal filter V diag(((i+j+k)/N)^2) V^{-1}

    explicit TetBasis3D(int order) : N(order), Np(num_tet_nodes(order)), Nfp(num_tri_nodes(order)) {
        warp_blend_tet_nodes(N, r, s, t);

        Vdm.resize(Np * Np);
        std::vector<double> Vr(Np * Np), Vs(Np * Np), Vt(Np * Np);
        std::vector<double> mode_deg_weight(Np, 0.0);

        for (int n = 0; n < Np; ++n) {
            double a, b, c;
            rst_to_abc(r[n], s[n], t[n], a, b, c);
            int sk = 0;
            for (int i = 0; i <= N; ++i) {
                for (int j = 0; j <= N - i; ++j) {
                    for (int k = 0; k <= N - i - j; ++k) {
                        Vdm[n * Np + sk] = simplex3DP(a, b, c, i, j, k);
                        double dpr, dps, dpt;
                        gradSimplex3DP(a, b, c, i, j, k, dpr, dps, dpt);
                        Vr[n * Np + sk] = dpr;
                        Vs[n * Np + sk] = dps;
                        Vt[n * Np + sk] = dpt;
                        if (n == 0) {
                            // Top-degree modal filter matching SeisSol P3.h (only used if eps > 0; 0 for FC-WB-ADER)
                            mode_deg_weight[sk] = (i + j + k == N) ? 1.0 : 0.0;
                        }
                        ++sk;
                    }
                }
            }
        }

        invVdm = invert_matrix(Vdm, Np);
        std::vector<double> invVdmT(Np * Np);
        for (int i = 0; i < Np; ++i)
            for (int j = 0; j < Np; ++j)
                invVdmT[i * Np + j] = invVdm[j * Np + i];
        Mass = matmul(invVdmT, invVdm, Np, Np, Np);

        Dr = matmul(Vr, invVdm, Np, Np, Np);
        Ds = matmul(Vs, invVdm, Np, Np, Np);
        Dt = matmul(Vt, invVdm, Np, Np, Np);

        // Build Fmask for the 4 faces:
        // Face 0: t = -1; Face 1: s = -1; Face 2: r+s+t = -1; Face 3: r = -1
        Fmask.resize(4 * Nfp, -1);
        int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
        const double f_tol = 1e-8;
        for (int n = 0; n < Np; ++n) {
            if (std::abs(t[n] + 1.0) < f_tol) Fmask[0 * Nfp + c0++] = n;
            if (std::abs(s[n] + 1.0) < f_tol) Fmask[1 * Nfp + c1++] = n;
            if (std::abs(1.0 + r[n] + s[n] + t[n]) < f_tol) Fmask[2 * Nfp + c2++] = n;
            if (std::abs(r[n] + 1.0) < f_tol) Fmask[3 * Nfp + c3++] = n;
        }
        if (c0 != Nfp || c1 != Nfp || c2 != Nfp || c3 != Nfp) {
            throw std::runtime_error("Face node count mismatch in Fmask construction");
        }

        // Build LIFT = M^{-1} E = (V V^T) E
        std::vector<double> Emat(Np * (4 * Nfp), 0.0);
        for (int f = 0; f < 4; ++f) {
            std::vector<double> fR(Nfp), fS(Nfp);
            for (int i = 0; i < Nfp; ++i) {
                int id = Fmask[f * Nfp + i];
                if (f == 0)      { fR[i] = r[id]; fS[i] = s[id]; }
                else if (f == 1) { fR[i] = r[id]; fS[i] = t[id]; }
                else             { fR[i] = s[id]; fS[i] = t[id]; }
            }
            std::vector<double> V2(Nfp * Nfp);
            for (int n = 0; n < Nfp; ++n) {
                double a2, b2;
                rs_to_ab(fR[n], fS[n], a2, b2);
                int sk = 0;
                for (int i = 0; i <= N; ++i)
                    for (int j = 0; j <= N - i; ++j)
                        V2[n * Nfp + sk++] = simplex2DP(a2, b2, i, j);
            }
            auto invV2 = invert_matrix(V2, Nfp);
            std::vector<double> invV2T(Nfp * Nfp);
            for (int i = 0; i < Nfp; ++i)
                for (int j = 0; j < Nfp; ++j)
                    invV2T[i * Nfp + j] = invV2[j * Nfp + i];
            auto M2 = matmul(invV2T, invV2, Nfp, Nfp, Nfp);
            if (f == 0) Mass2D_face = M2;
            for (int i = 0; i < Nfp; ++i) {
                int row = Fmask[f * Nfp + i];
                for (int j = 0; j < Nfp; ++j) {
                    int col = f * Nfp + j;
                    Emat[row * (4 * Nfp) + col] += M2[i * Nfp + j];
                }
            }
        }
        std::vector<double> VdmT(Np * Np);
        for (int i = 0; i < Np; ++i)
            for (int j = 0; j < Np; ++j)
                VdmT[i * Np + j] = Vdm[j * Np + i];
        auto tmp = matmul(VdmT, Emat, Np, Np, 4 * Nfp);
        LIFT = matmul(Vdm, tmp, Np, Np, 4 * Nfp);

        // Build modal velocity damping matrix Wdamp = V diag(mode_deg_weight) V^{-1}
        // Strictly NOT applied when eps == 0.0 (only used for reproducing lagged+eps tests).
        std::vector<double> Vscaled(Np * Np);
        for (int i = 0; i < Np; ++i)
            for (int k = 0; k < Np; ++k)
                Vscaled[i * Np + k] = Vdm[i * Np + k] * mode_deg_weight[k];
        Wdamp = matmul(Vscaled, invVdm, Np, Np, Np);

        verify_identities();
    }

    void verify_identities() const {
        // 1. Check linear polynomial differentiation: Dr*r = 1, Ds*s = 1, Dt*t = 1
        double max_d_err = 0.0;
        for (int i = 0; i < Np; ++i) {
            double dr_r = 0.0, ds_s = 0.0, dt_t = 0.0, dr_s = 0.0;
            for (int j = 0; j < Np; ++j) {
                dr_r += Dr[i * Np + j] * r[j];
                ds_s += Ds[i * Np + j] * s[j];
                dt_t += Dt[i * Np + j] * t[j];
                dr_s += Dr[i * Np + j] * s[j];
            }
            max_d_err = std::max({max_d_err, std::abs(dr_r - 1.0),
                                  std::abs(ds_s - 1.0), std::abs(dt_t - 1.0),
                                  std::abs(dr_s)});
        }
        // 2. Check discrete 3D Integration-By-Parts (SBP) on reference tetrahedron:
        // M * D_d + (M * D_d)^T = M * LIFT * diag(sJ_ref * n_ref_d) * Trace
        auto MD_r = matmul(Mass, Dr, Np, Np, Np);
        auto MD_s = matmul(Mass, Ds, Np, Np, Np);
        auto MD_t = matmul(Mass, Dt, Np, Np, Np);
        auto ML = matmul(Mass, LIFT, Np, Np, 4 * Nfp);

        const double n_ref[4][3] = {
            {0.0, 0.0, -1.0},
            {0.0, -1.0, 0.0},
            {1.0 / std::sqrt(3.0), 1.0 / std::sqrt(3.0), 1.0 / std::sqrt(3.0)},
            {-1.0, 0.0, 0.0}
        };
        const double sJ_ref[4] = {1.0, 1.0, std::sqrt(3.0), 1.0};

        double max_sbp_err = 0.0;
        for (int i = 0; i < Np; ++i) {
            for (int j = 0; j < Np; ++j) {
                double surf_r = 0.0, surf_s = 0.0, surf_t = 0.0;
                for (int f = 0; f < 4; ++f) {
                    for (int q = 0; q < Nfp; ++q) {
                        if (Fmask[f * Nfp + q] == j) {
                            double w = ML[i * (4 * Nfp) + (f * Nfp + q)] * sJ_ref[f];
                            surf_r += w * n_ref[f][0];
                            surf_s += w * n_ref[f][1];
                            surf_t += w * n_ref[f][2];
                        }
                    }
                }
                max_sbp_err = std::max({
                    max_sbp_err,
                    std::abs(MD_r[i * Np + j] + MD_r[j * Np + i] - surf_r),
                    std::abs(MD_s[i * Np + j] + MD_s[j * Np + i] - surf_s),
                    std::abs(MD_t[i * Np + j] + MD_t[j * Np + i] - surf_t)
                });
            }
        }
        if (max_d_err > 1e-12 || max_sbp_err > 1e-12) {
            char buf[256];
            std::snprintf(buf, sizeof(buf),
                          "Basis SBP/diff check failed for N=%d: diff=%.3e, sbp=%.3e",
                          N, max_d_err, max_sbp_err);
            throw std::runtime_error(buf);
        }
    }
};

// Exact predictor stage weights c_pred[1..K_pred] (with c_pred[0] = 1.0)
// For FC-WB-ADER (eps = 0), uses the closed-form imaginary-axis-stabilized weights (Theorem 2).
inline std::vector<double> get_predictor_weights(int N, const std::string& pred_mode,
                                                 bool unstabilized_taylor = false) {
    std::vector<double> c;
    if (pred_mode == "fc_ader" && !unstabilized_taylor) {
        if (N == 3) {
            // M = 4 == 0 (mod 4), K_pred = 3: standard Taylor is strictly imaginary-axis stable
            c = {1.0, 1.0, 1.0 / 2.0, 1.0 / 6.0};
        } else if (N == 4) {
            // M = 6, K_pred = 5: preserves exact O(dt^5) with a_6 = 1/375 => c_5 = 2/125
            c = {1.0, 1.0, 1.0 / 2.0, 1.0 / 6.0, 1.0 / 24.0, 2.0 / 125.0};
        } else if (N == 5) {
            // M = 7 == 3 (mod 4), K_pred = 6: preserves exact O(dt^6) with a_7 = 1/4320 => c_6 = 7/4320
            c = {1.0, 1.0, 1.0 / 2.0, 1.0 / 6.0, 1.0 / 24.0, 1.0 / 120.0, 7.0 / 4320.0};
        } else {
            c.resize(N + 1, 1.0);
            double fact = 1.0;
            for (int k = 1; k <= N; ++k) { fact *= double(k); c[k] = 1.0 / fact; }
        }
    } else {
        // Standard N-derivative Taylor predictor: c_k = 1 / k! for k = 0..N
        c.resize(N + 1, 1.0);
        double fact = 1.0;
        for (int k = 1; k <= N; ++k) { fact *= double(k); c[k] = 1.0 / fact; }
    }
    return c;
}

} // namespace wb_ader3d
