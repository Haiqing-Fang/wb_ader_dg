#!/usr/bin/env python3
"""
2D Unstructured Non-Axis-Aligned Triangular High-Order Modal ADER-DG Solver with Multi-Rate Flux-Buffer LTS (`dg_tri2d.py`).

Equations (2D anti-plane elastodynamics in velocity-stress form, perturbations v = v_z, sx = sigma_xz, sy = sigma_yz):
    rho * dv/dt  = d(sx)/dx + d(sy)/dy
    (1/mu) dsx/dt = dv/dx
    (1/mu) dsy/dt = dv/dy
with wave speed c = sqrt(mu/rho) and shear impedance Z = sqrt(rho*mu).

Spatial discretization:
  - Arbitrary unstructured (non-axis-aligned, graded) triangles T_e with affine Jacobian J_e = Area(T_e)/2 > 0.
  - Orthonormal Proriol-Koornwinder-Dubiner (PKDO) modal basis {psi_m(r,s)}_{m=0}^{Np-1}, Np = (N+1)(N+2)/2,
    ordered by total polynomial degree d = 0..N (exact 2D analogue of SeisSol's 3D tetrahedral Dubiner basis).
  - Exact (N+1)-point Gauss-Legendre quadrature on all 3 triangle faces and fault faces.
  - Interior numerical flux (outward normal n = (nx, ny) from '-' to '+', s_n = nx*sx + ny*sy):
        s_n* = 0.5*(s_n^- + s_n^+) + 0.5 * alpha_v * Z * (v^+ - v^-)
        v*   = 0.5*(v^-   + v^+)   + 0.5 * (alpha_s / Z) * (s_n^+ - s_n^-)
    * 'upwind': alpha_v = 1, alpha_s = 1 (exact Godunov Riemann solver)
    * 'wb'    : alpha_v = 1, alpha_s = 0 (Well-Balanced velocity-only dissipation; zero stress dissipation!)
  - Outer boundary condition:
    * Periodic (if mesh has periodic_box), or
    * Rigid wall (v* = 0, s_n* = s_n^- - Z*v^-) or Characteristic absorbing (v* = 0.5*(v^- - s_n^-/Z), s_n* = -Z*v*).
      Note: Rigid wall vanishes identically at v = 0 for ANY static stress field; with far-field graded LTS mesh,
      outer boundaries lie beyond c*T_end/2 so zero wall reflection reaches the fault! Zero artificial sponge!
  - Split frictional fault on y = 0, |x| <= XB:
    * Single shared slip D_q per fault quadrature point (matching SeisSol BaseFrictionLaw.h).
    * Exact Godunov characteristic trial traction P = tau0 + 0.5*((s_A + Z v_A) + (s_B - Z v_B)),
      linear slip-weakening S(D) = mus - (mus - mud)*min(D/Dc, 1) (withsigma_n = 1).

Time-stepping & ADER predictors (supporting both GTS and arbitrary 2^L Multi-Rate Flux-Buffer LTS!):
  - 'rk4'       : Classical 4-stage 4th-order Runge-Kutta reference.
  - 'local_ck'  : SeisSol element-local Cauchy-Kovalevskaya predictor d^{(k)} = L_loc^k q^n.
  - 'lagged'    : First-stage-only residual predictor: d^{(1)} = L(q^n; D^n), d^{(k)} = L_loc^{k-1} d^{(1)} (k >= 2),
                  with optional modal velocity damping eps > 0 (supporting 'cell' or P4b 'global_min_dt' scaling).
  - 'fc_ader'   : Full-Order Face-Coupled Well-Balanced ADER ('FC-WB-ADER', eps = 0!):
                  d^{(1)} = L(q^n; D^n), d^{(k)} = L_{WB,lin} d^{(k-1)} (k = 2..K_pred),
                  using exact stabilized / imaginary-axis-stable predictor weights c_k^{pred} for N = 3, 4, 5!
"""
import math
import numpy as np


# ============================================================================
# 1. Exact Stabilized Predictor Weights c_k^{pred} for FC-WB-ADER (eps = 0)
# ============================================================================
def get_fc_ader_weights(N, variant='optimal'):
    """
    Return c_pred = [c_1, ..., c_{K_pred}] such that:
      q_tilde(tau) = q^n + sum_{k=1}^{K_pred} c_k * tau^k * d^{(k)}
    yields linear 1-step amplification polynomial P_M(z) = 1 + z + sum_{k=1}^{K_pred} (c_k/(k+1)) z^{k+1}
    with exact (N+1)-th order accuracy (a_0..a_{N+1} = 1/m!) AND strict |P_M(iy)| <= 1 on the imaginary axis
    and entire WB DG left-half-plane spectrum with ZERO artificial volume damping (eps = 0)!
    """
    if variant == 'unstab_taylor':
        return [1.0 / math.factorial(k) for k in range(1, N + 1)]
    if N == 2:
        # M = 3 == 3 (mod 4): standard Taylor is strictly imaginary-axis stable up to Y = sqrt(3)
        return [1.0, 0.5]
    elif N == 3:
        # M = 4 == 0 (mod 4): standard Taylor is strictly imaginary-axis stable up to Y = 2*sqrt(2) = 2.8284
        return [1.0, 0.5, 1.0 / 6.0]
    elif N == 4:
        # M = 5 == 1 (mod 4) is unstable on imaginary axis; M=6 stabilized with a_6 = 1/375 -> c_5 = 6/375 = 2/125
        if variant == 'm7_taylor':
            return [1.0, 0.5, 1.0 / 6.0, 1.0 / 24.0, 1.0 / 120.0, 1.0 / 720.0]
        return [1.0, 0.5, 1.0 / 6.0, 1.0 / 24.0, 2.0 / 125.0]
    elif N == 5:
        # M = 6 == 2 (mod 4) is unstable on imaginary axis;
        # M = 7 stabilized with a_7 = 1/4320 -> c_6 = 7/4320 (widens Y_imag from 1.764 to 2.279 while preserving exact O6!)
        if variant == 'm7_taylor':
            return [1.0, 0.5, 1.0 / 6.0, 1.0 / 24.0, 1.0 / 120.0, 1.0 / 720.0]
        elif variant == 'm8_stab':
            return [1.0, 0.5, 1.0 / 6.0, 1.0 / 24.0, 1.0 / 120.0, 1.0 / 640.0, 1.0 / 4480.0]
        return [1.0, 0.5, 1.0 / 6.0, 1.0 / 24.0, 1.0 / 120.0, 7.0 / 4320.0]
    else:
        # General fallback: extend M = N+1 up to next M == 3 or 0 (mod 4)
        M = N + 1
        while (M % 4) in (1, 2):
            M += 1
        return [1.0 / math.factorial(k) for k in range(1, M)]


def build_gl_collocation_matrix(Qt):
    """
    Build exact Q_t-point Gauss-Legendre spectral integration (collocation) matrix A^{GL} on [0, 1]:
      tau_j = (1 + xi_j) / 2 in (0, 1),   w_j = w_GL_j / 2,
      A_{j, m} = int_0^{tau_j} ell_m(s) ds   (j, m = 0 .. Q_t - 1),
    satisfying sum_m A_{j, m} = tau_j and sum_j w_j A_{j, m} = w_m (1 - tau_m) to machine precision.
    """
    from numpy.polynomial import Polynomial as Poly
    xi, w = np.polynomial.legendre.leggauss(Qt)
    tau = 0.5 * (1.0 + xi)
    wt = 0.5 * w
    A = np.zeros((Qt, Qt), dtype=np.float64)
    for m in range(Qt):
        roots = np.delete(tau, m)
        ell = Poly.fromroots(roots)
        ell = ell / float(ell(tau[m]))
        integ = ell.integ()
        A[:, m] = integ(tau) - float(integ(0.0))
    return tau, wt, A


# ============================================================================
# 2. PKDO Orthonormal Modal Basis on Reference Triangle {(r,s): r,s>=-1, r+s<=0}
# ============================================================================
def _jacobi_poly_and_deriv(n, alpha, x):
    """Evaluate unnormalized Jacobi polynomial P_n^{(alpha, 0)}(x) and its x-derivative."""
    x = np.asarray(x, dtype=np.float64)
    if n == 0:
        return np.ones_like(x), np.zeros_like(x)
    p_prev = np.ones_like(x)
    dp_prev = np.zeros_like(x)
    p_curr = 0.5 * (alpha + (alpha + 2.0) * x)
    dp_curr = 0.5 * (alpha + 2.0) * np.ones_like(x)
    for k in range(2, n + 1):
        denom = 2.0 * k * (k + alpha) * (2.0 * k + alpha - 2.0)
        c1 = (2.0 * k + alpha - 1.0) * (2.0 * k + alpha) * (2.0 * k + alpha - 2.0)
        c2 = (2.0 * k + alpha - 1.0) * (alpha * alpha)
        c3 = 2.0 * (k + alpha - 1.0) * (k - 1.0) * (2.0 * k + alpha)
        p_next = ((c1 * x + c2) * p_curr - c3 * p_prev) / denom
        dp_next = (c1 * p_curr + (c1 * x + c2) * dp_curr - c3 * dp_prev) / denom
        p_prev, p_curr = p_curr, p_next
        dp_prev, dp_curr = dp_curr, dp_next
    return p_curr, dp_curr


def build_pkdo_reference_element(N):
    """
    Build exact orthonormal PKDO modal basis of degree N on T_ref = {(r,s): r>=-1, s>=-1, r+s<=0}:
      - modes: list of (i, j, deg=i+j) ordered by total degree d = 0..N, then i = 0..d
      - Dr, Ds: (Np, Np) exact differentiation matrices on T_ref
      - Phi_f: (3, N+1, Np) trace matrices at (N+1)-point Gauss-Legendre nodes along the 3 CCW edges:
          face 0: (-1,-1) -> (+1,-1), (r, s) = (xi, -1)
          face 1: (+1,-1) -> (-1,+1), (r, s) = (-xi, xi)
          face 2: (-1,+1) -> (-1,-1), (r, s) = (-1, -xi)
      - Lift_ref: (3, Np, N+1) reference surface quadrature weights Phi_f^T diag(wq) (physical lift multiplies L_{e,f}/(2 J_e))
      - quad2d: (rq, sq, wq2d, Vq2d) high-order 2D conical quadrature on T_ref for exact L2 projection & error evaluation!
    """
    modes = []
    for d in range(N + 1):
        for i in range(d + 1):
            j = d - i
            modes.append((i, j, d))
    Np = len(modes)

    # Exact normalization constants on T_ref:
    # int_{-1}^1 P_i^{(0,0)}(a)^2 da = 2 / (2i + 1)
    # int_{-1}^1 (1 - b)^{2i+1} P_j^{(2i+1,0)}(b)^2 db = 2^{2i+2} / (2i + 2j + 2)
    # Jacobian dr ds = ((1 - b) / 2) da db => integral of raw^2 = (2/(2i+1)) * (2^{2i+1} / (2i + 2j + 2)) -> wait:
    # (1/2) * (2/(2i+1)) * (2^{2i+2}/(2i+2j+2)) = 2^{2i+1} / ((2i+1)*(i+j+1)) -> check: for i=0,j=0: 2^1 / (1*1) = 2 = Area(T_ref)!
    norms = np.array([math.sqrt(((2 * i + 1) * (i + j + 1)) / (2.0 ** (2 * i + 1))) for (i, j, _) in modes], dtype=np.float64)

    def eval_basis_and_grad(r, s):
        r = np.asarray(r, dtype=np.float64)
        s = np.asarray(s, dtype=np.float64)
        # Collapsed coordinate a = 2*(1+r)/(1-s) - 1, safe near s -> 1
        one_minus_s = 1.0 - s
        a = np.where(np.abs(one_minus_s) > 1e-14, 2.0 * (1.0 + r) / np.where(np.abs(one_minus_s) > 1e-14, one_minus_s, 1.0) - 1.0, -1.0)
        b = s
        V = np.zeros(r.shape + (Np,), dtype=np.float64)
        Vr = np.zeros(r.shape + (Np,), dtype=np.float64)
        Vs = np.zeros(r.shape + (Np,), dtype=np.float64)
        for m, (i, j, _) in enumerate(modes):
            nrm = norms[m]
            Pi, dPi = _jacobi_poly_and_deriv(i, 0.0, a)
            Pj, dPj = _jacobi_poly_and_deriv(j, 2.0 * i + 1.0, b)
            if i == 0:
                V[..., m] = nrm * Pj
                Vr[..., m] = 0.0
                Vs[..., m] = nrm * dPj
            else:
                fac_i = one_minus_s ** i
                fac_im1 = one_minus_s ** (i - 1)
                V[..., m] = nrm * Pi * fac_i * Pj
                Vr[..., m] = nrm * (2.0 * dPi * fac_im1 * Pj)
                Vs[..., m] = nrm * ((1.0 + a) * dPi * fac_im1 * Pj + Pi * (-i * fac_im1 * Pj + fac_i * dPj))
        return V, Vr, Vs

    # High-order conical quadrature on T_ref (exact up to polynomial degree 2*N + 5!)
    Q1d = N + 4
    qa, wa = np.polynomial.legendre.leggauss(Q1d)
    qb, wb = np.polynomial.legendre.leggauss(Q1d)
    aa, bb = np.meshgrid(qa, qb, indexing='ij')
    ww = np.outer(wa, wb * 0.5 * (1.0 - qb))
    rq = (0.5 * (1.0 + aa) * (1.0 - bb) - 1.0).ravel()
    sq = bb.ravel()
    wq2d = ww.ravel()

    Vq2d, Vrq2d, Vsq2d = eval_basis_and_grad(rq, sq)
    # Check exact orthonormality: M_ref = Vq2d^T diag(wq2d) Vq2d == I
    M_ref = (Vq2d * wq2d[:, None]).T @ Vq2d
    err_ortho = np.max(np.abs(M_ref - np.eye(Np)))
    assert err_ortho < 1e-13, f"PKDO orthonormality error {err_ortho}"

    # Exact reference differentiation matrices: Dr_{m, m'} = int psi_m (d psi_{m'}/dr) dr ds
    Dr = (Vq2d * wq2d[:, None]).T @ Vrq2d
    Ds = (Vq2d * wq2d[:, None]).T @ Vsq2d

    # Face quadrature on the 3 CCW edges (Q_f = N + 1 Gauss-Legendre points)
    Qf = N + 1
    xi_f, w_f = np.polynomial.legendre.leggauss(Qf)
    r_faces = [xi_f, -xi_f, -np.ones_like(xi_f)]
    s_faces = [-np.ones_like(xi_f), xi_f, -xi_f]
    Phi_f = np.zeros((3, Qf, Np), dtype=np.float64)
    Lift_ref = np.zeros((3, Np, Qf), dtype=np.float64)
    for f in range(3):
        Vf, _, _ = eval_basis_and_grad(r_faces[f], s_faces[f])
        Phi_f[f] = Vf
        Lift_ref[f] = Vf.T * w_f[None, :]

    deg_vec = np.array([d for (_, _, d) in modes], dtype=np.float64)
    return {
        'N': N, 'Np': Np, 'Qf': Qf, 'modes': modes, 'deg': deg_vec,
        'Dr': Dr, 'Ds': Ds,
        'xi_f': xi_f, 'w_f': w_f, 'r_faces': r_faces, 's_faces': s_faces,
        'Phi_f': Phi_f, 'Lift_ref': Lift_ref,
        'rq': rq, 'sq': sq, 'wq2d': wq2d, 'Vq2d': Vq2d,
        'eval_basis_and_grad': eval_basis_and_grad,
    }


# ============================================================================
# 3. Unstructured Triangle DG + Multi-Rate Flux-Buffer LTS Solver
# ============================================================================
class TriDG2D:
    def __init__(self, mesh, N=3, flux='wb', bc='rigid', rho=1.0, mu=1.0,
                 eps=0.0, eps_scaling='cell',
                 tau0_fn=None, mus_fn=None, mud=0.525, Dc=0.35,
                 weakening_law='linear',
                 rsf_a=0.012, rsf_b=0.016, rsf_V0=1.0, rsf_f0=0.60, sigma_n0=1.0,
                 use_gpu=False):
        """
        Args:
          mesh: dict returned by meshes_tri2d.*
          N: polynomial degree (N=3 -> order 4, N=4 -> order 5, N=5 -> order 6)
          flux: 'wb' (alpha_v=1, alpha_s=0) or 'upwind' (alpha_v=1, alpha_s=1)
          bc: 'rigid' (v*=0, s_n*=s_n^- - Z v^-, vanishes at rest for ANY stress!) or 'absorbing' (incoming char = 0)
          rho, mu: scalar or per-element (K,) arrays supporting heterogeneous / bimaterial media (Z^- != Z^+)
          eps: modal velocity damping parameter (0.0 for FC-WB-ADER; >0 only for testing lagged+global_eps baseline)
          eps_scaling: 'cell' -> eps * (c / (2*r_in_e)) * (deg/N)^2;
                       'global_min_dt' -> P4b scaling (eps_dt / dt_min) * (deg/N)^2 where eps_dt = eps * dt_min * c / (2*r_in_min)!
          weakening_law: 'linear', 'exp', 'rsf_aging' (Dieterich-Ruina aging law), or 'rsf_slip' (slip law)
        """
        self.mesh = mesh
        self.N = N
        self.ref = build_pkdo_reference_element(N)
        self.Np = self.ref['Np']
        self.Qf = self.ref['Qf']
        self.K = mesh['K']
        self.flux = flux
        self.bc = bc
        self.weakening_law = weakening_law
        self.is_rsf = (weakening_law in ('rsf_aging', 'rsf_slip'))
        self.rsf_a = float(rsf_a)
        self.rsf_b = float(rsf_b)
        self.rsf_V0 = float(rsf_V0)
        self.rsf_f0 = float(rsf_f0)
        self.sigma_n0 = float(sigma_n0)
        if np.ndim(rho) == 0:
            self.rho_elem = np.full(self.K, float(rho), dtype=np.float64)
            self.rho = float(rho)
        else:
            self.rho_elem = np.asarray(rho, dtype=np.float64).reshape(self.K)
            self.rho = float(np.mean(self.rho_elem))
        if np.ndim(mu) == 0:
            self.mu_elem = np.full(self.K, float(mu), dtype=np.float64)
            self.mu = float(mu)
        else:
            self.mu_elem = np.asarray(mu, dtype=np.float64).reshape(self.K)
            self.mu = float(np.mean(self.mu_elem))
        self.c_elem = np.sqrt(self.mu_elem / self.rho_elem)
        self.Z_elem = np.sqrt(self.rho_elem * self.mu_elem)
        self.c = float(np.max(self.c_elem))
        self.Z = float(np.mean(self.Z_elem))
        self.alpha_v = 1.0
        self.alpha_s = 1.0 if flux == 'upwind' else 0.0
        self.eps = float(eps)
        self.eps_scaling = eps_scaling
        self.use_gpu = bool(use_gpu)

        if self.use_gpu:
            import cupy as cp
            self.xp = cp
        else:
            self.xp = np

        # Element geometry & levels
        self.J = mesh['J']
        self.rx, self.ry = mesh['rx'], mesh['ry']
        self.sx, self.sy = mesh['sx'], mesh['sy']
        self.nx, self.ny = mesh['nx'], mesh['ny']
        self.elen = mesh['elen']
        self.r_in = mesh['r_in']
        self.r_in_min = float(np.min(self.r_in))
        self.levels = np.asarray(mesh['levels'], dtype=np.int64)
        self.max_level = int(np.max(self.levels))

        # Face lift scale per (e, f): L_{e,f} / (2 * J_e)
        self.fscale = self.elen / (2.0 * self.J[:, None])  # (K, 3)

        # Build dense element-face neighbor table (K, 3):
        # ftype: 0 = regular interior, 1 = outer boundary, 2 = fault '+' (A, y>0), 3 = fault '-' (B, y<0)
        self.ftype = np.ones((self.K, 3), dtype=np.int64)  # default 1 (boundary)
        self.nbr_e = np.arange(self.K, dtype=np.int64)[:, None].repeat(3, axis=1)
        self.nbr_f = np.tile(np.arange(3, dtype=np.int64), (self.K, 1))

        for (eL, fL, eR, fR) in mesh['int_faces']:
            self.ftype[eL, fL] = 0
            self.nbr_e[eL, fL] = eR
            self.nbr_f[eL, fL] = fR
            self.ftype[eR, fR] = 0
            self.nbr_e[eR, fR] = eL
            self.nbr_f[eR, fR] = fL

        # Fault faces: nF = (0, +1) pointing from B (minus, y<0) to A (plus, y>0)
        self.n_fault = len(mesh['fault_faces'])
        self.fault_eA = np.zeros(self.n_fault, dtype=np.int64)
        self.fault_fA = np.zeros(self.n_fault, dtype=np.int64)
        self.fault_eB = np.zeros(self.n_fault, dtype=np.int64)
        self.fault_fB = np.zeros(self.n_fault, dtype=np.int64)
        self.xf_fault = np.zeros((self.n_fault, self.Qf), dtype=np.float64)

        for idx, (eA, fA, eB, fB, x0, x1) in enumerate(mesh['fault_faces']):
            self.ftype[eA, fA] = 2
            self.nbr_e[eA, fA] = eB
            self.nbr_f[eA, fA] = fB
            self.ftype[eB, fB] = 3
            self.nbr_e[eB, fB] = eA
            self.nbr_f[eB, fB] = fA
            # Note: on B (below y=0, CCW), face goes from left (x0) to right (x1), parameterized by xi_f in [-1,1]!
            self.fault_eA[idx] = eA
            self.fault_fA[idx] = fA
            self.fault_eB[idx] = eB
            self.fault_fB[idx] = fB
            self.xf_fault[idx] = 0.5 * (1.0 - self.ref['xi_f']) * x0 + 0.5 * (1.0 + self.ref['xi_f']) * x1

        # Verify physical quadrature point alignment across ALL interior and fault faces!
        self._verify_face_quadrature_alignment()

        # Friction parameters on fault quadrature points (n_fault, Qf)
        if self.n_fault > 0:
            if tau0_fn is None:
                self.tau0 = np.where(np.abs(self.xf_fault) <= 5.0, 0.68, 0.5833)
            else:
                self.tau0 = np.asarray(tau0_fn(self.xf_fault), dtype=np.float64)
            if mus_fn is None:
                self.mus = np.where(np.abs(self.xf_fault) <= 16.0, 0.677, 1e4)
            else:
                self.mus = np.asarray(mus_fn(self.xf_fault), dtype=np.float64)
            self.mud = float(mud)
            self.Dc = float(Dc)
        else:
            self.tau0 = np.zeros((0, self.Qf))
            self.mus = np.zeros((0, self.Qf))
            self.mud = float(mud)
            self.Dc = float(Dc)

        # Modal velocity damping profile (zero when eps == 0!)
        w_deg = (self.ref['deg'] / max(self.N, 1)) ** 2  # (Np,)
        if self.eps == 0.0:
            self.damp_rate = np.zeros((self.K, self.Np), dtype=np.float64)
        elif self.eps_scaling == 'global_min_dt':
            # P4b global rate Gamma = eps * max_e(c_e / (2 * r_in_e)): coarse cells see Gamma * dt_ell = Gamma * 2^ell * dt_0!
            gamma_global = self.eps * float(np.max(self.c_elem / (2.0 * self.r_in)))
            self.damp_rate = np.full((self.K, 1), gamma_global) * w_deg[None, :]
        else:
            self.damp_rate = (self.eps * self.c_elem / (2.0 * self.r_in))[:, None] * w_deg[None, :]

        # Precompute LTS cluster index lists and cross-level interface masks
        self.level_cells = [np.where(self.levels == ell)[0] for ell in range(self.max_level + 1)]
        self.leq_cells = [np.where(self.levels <= ell)[0] for ell in range(self.max_level + 1)]

        # Precompute Gauss-Legendre spectral collocation integration matrix A^{GL} on [0, 1]
        self.gl_tau_u, self.gl_w_u, self.gl_A = build_gl_collocation_matrix(self.N + 1)

        # Move static arrays to GPU if use_gpu is enabled
        xp = self.xp
        self.rho_d = xp.asarray(self.rho_elem)[:, None]      # (K, 1)
        self.mu_d = xp.asarray(self.mu_elem)[:, None]        # (K, 1)
        self.Zm_d = xp.asarray(self.Z_elem)[:, None, None]   # (K, 1, 1)
        self.Zp_d = xp.asarray(self.Z_elem[self.nbr_e])[:, :, None]  # (K, 3, 1)
        self.Zsum_d = self.Zm_d + self.Zp_d
        if self.n_fault > 0:
            self.ZA_d = xp.asarray(self.Z_elem[self.fault_eA])[:, None]
            self.ZB_d = xp.asarray(self.Z_elem[self.fault_eB])[:, None]
            self.ZAB_sum_d = self.ZA_d + self.ZB_d
            self.eta_fault_d = (self.ZA_d * self.ZB_d) / self.ZAB_sum_d
        else:
            self.ZA_d = xp.zeros((0, 1), dtype=xp.float64)
            self.ZB_d = xp.zeros((0, 1), dtype=xp.float64)
            self.ZAB_sum_d = xp.ones((0, 1), dtype=xp.float64)
            self.eta_fault_d = xp.ones((0, 1), dtype=xp.float64)
        self.gl_A_d = xp.asarray(self.gl_A)
        self.Dr_d = xp.asarray(self.ref['Dr'])
        self.Ds_d = xp.asarray(self.ref['Ds'])
        self.DrT_d = xp.ascontiguousarray(self.Dr_d.T)
        self.DsT_d = xp.ascontiguousarray(self.Ds_d.T)
        self.Phi_f_d = xp.asarray(self.ref['Phi_f'])        # (3, Qf, Np)
        self.Phi_fT_d = [xp.ascontiguousarray(self.Phi_f_d[f].T) for f in range(3)]
        self.Lift_ref_d = xp.asarray(self.ref['Lift_ref'])  # (3, Np, Qf)
        self.Lift_refT_d = [xp.ascontiguousarray(self.Lift_ref_d[f].T) for f in range(3)]
        self.rx_d = xp.asarray(self.rx)[:, None]
        self.ry_d = xp.asarray(self.ry)[:, None]
        self.sx_d = xp.asarray(self.sx)[:, None]
        self.sy_d = xp.asarray(self.sy)[:, None]
        self.nx_d = xp.asarray(self.nx)[:, :, None]         # (K, 3, 1)
        self.ny_d = xp.asarray(self.ny)[:, :, None]         # (K, 3, 1)
        self.fscale_d = xp.asarray(self.fscale)[:, :, None] # (K, 3, 1)
        self.ftype_d = xp.asarray(self.ftype)
        self.nbr_e_d = xp.asarray(self.nbr_e)
        self.nbr_f_d = xp.asarray(self.nbr_f)
        self.damp_d = xp.asarray(self.damp_rate)
        self.fault_eA_d = xp.asarray(self.fault_eA)
        self.fault_fA_d = xp.asarray(self.fault_fA)
        self.fault_eB_d = xp.asarray(self.fault_eB)
        self.fault_fB_d = xp.asarray(self.fault_fB)
        self.tau0_d = xp.asarray(self.tau0)
        self.mus_d = xp.asarray(self.mus)
        self.levels_d = xp.asarray(self.levels)
        self.level_cells_d = [xp.asarray( idx ) for idx in self.level_cells]
        self.leq_cells_d = [xp.asarray( idx ) for idx in self.leq_cells]

    def _verify_face_quadrature_alignment(self):
        """Assert that opposite-side reversed quadrature points match geometrically to < 1e-11 on every face."""
        p0, p1, p2 = self.mesh['p0'], self.mesh['p1'], self.mesh['p2']
        # Physical coordinates of face quadrature points (K, 3, Qf, 2)
        xf = np.zeros((self.K, 3, self.Qf, 2))
        for f in range(3):
            rf = self.ref['r_faces'][f][None, :, None]
            sf = self.ref['s_faces'][f][None, :, None]
            xf[:, f] = (-0.5 * (rf + sf)) * p0[:, None, :] + (0.5 * (1.0 + rf)) * p1[:, None, :] + (0.5 * (1.0 + sf)) * p2[:, None, :]
        pbox = self.mesh['periodic_box']
        for e in range(self.K):
            for f in range(3):
                if self.ftype[e, f] in (0, 2, 3):
                    en, fn = self.nbr_e[e, f], self.nbr_f[e, f]
                    diff = xf[e, f] - xf[en, fn, ::-1]
                    if pbox is not None:
                        diff[:, 0] -= pbox[0] * np.round(diff[:, 0] / pbox[0])
                        diff[:, 1] -= pbox[1] * np.round(diff[:, 1] / pbox[1])
                    mx = np.max(np.abs(diff))
                    assert mx < 1e-10, f"Face quadrature mismatch on ({e},{f})<->({en},{fn}): {mx}"

    # ------------------------------------------------------------------------
    # Initialization, Projection & Energy Diagnostics
    # ------------------------------------------------------------------------
    def zero_state(self):
        xp = self.xp
        return xp.zeros((3, self.K, self.Np), dtype=xp.float64), xp.zeros((self.n_fault, self.Qf), dtype=xp.float64)

    def project_function(self, fn):
        """Exact high-order L2 projection of fn(x, y) -> (v, sx, sy) onto PKDO basis."""
        rq, sq, wq, Vq = self.ref['rq'], self.ref['sq'], self.ref['wq2d'], self.ref['Vq2d']
        p0, p1, p2 = self.mesh['p0'], self.mesh['p1'], self.mesh['p2']
        x = (-0.5 * (rq + sq))[None, :] * p0[:, 0:1] + (0.5 * (1.0 + rq))[None, :] * p1[:, 0:1] + (0.5 * (1.0 + sq))[None, :] * p2[:, 0:1]
        y = (-0.5 * (rq + sq))[None, :] * p0[:, 1:2] + (0.5 * (1.0 + rq))[None, :] * p1[:, 1:2] + (0.5 * (1.0 + sq))[None, :] * p2[:, 1:2]
        v_val, sx_val, sy_val = fn(x, y)
        W_V = Vq * wq[:, None]  # (Q2d, Np)
        q = np.zeros((3, self.K, self.Np), dtype=np.float64)
        q[0] = v_val @ W_V
        q[1] = sx_val @ W_V
        q[2] = sy_val @ W_V
        return self.xp.asarray(q)

    def l2_error(self, q, exact_fn):
        """Compute exact high-order quadrature L2 error of (v, sx, sy) against exact_fn(x, y)."""
        if self.use_gpu:
            q_np = self.xp.asnumpy(q)
        else:
            q_np = np.asarray(q)
        rq, sq, wq, Vq = self.ref['rq'], self.ref['sq'], self.ref['wq2d'], self.ref['Vq2d']
        p0, p1, p2 = self.mesh['p0'], self.mesh['p1'], self.mesh['p2']
        x = (-0.5 * (rq + sq))[None, :] * p0[:, 0:1] + (0.5 * (1.0 + rq))[None, :] * p1[:, 0:1] + (0.5 * (1.0 + sq))[None, :] * p2[:, 0:1]
        y = (-0.5 * (rq + sq))[None, :] * p0[:, 1:2] + (0.5 * (1.0 + rq))[None, :] * p1[:, 1:2] + (0.5 * (1.0 + sq))[None, :] * p2[:, 1:2]
        ve, sxe, sye = exact_fn(x, y)
        vh = q_np[0] @ Vq.T
        sxh = q_np[1] @ Vq.T
        syh = q_np[2] @ Vq.T
        err2 = np.sum(self.J[:, None] * wq[None, :] * (self.rho_elem[:, None] * (vh - ve) ** 2 + ((sxh - sxe) ** 2 + (syh - sye) ** 2) / self.mu_elem[:, None]))
        return math.sqrt(float(err2))

    def energy(self, q):
        """Exact discrete elastic energy E_h = sum_e (J_e / 2) * (rho_e ||v_e||^2 + (||sx_e||^2 + ||sy_e||^2)/mu_e)."""
        xp = self.xp
        J_d = xp.asarray(self.J)[:, None]
        e = 0.5 * xp.sum(J_d * (self.rho_d * q[0] ** 2 + (q[1] ** 2 + q[2] ** 2) / self.mu_d))
        return float(e)

    def dt_min_of(self, C):
        """SeisSol insphere CFL convention: dt_0 = C * min_e (2 * r_in_e / ((2*N + 1) * c_e))."""
        return float(C) * float(np.min((2.0 * self.r_in) / ((2 * self.N + 1) * self.c_elem)))

    # ------------------------------------------------------------------------
    # Element-Local & Full Spatial Operators (Nonlinear & Linearized Tangent)
    # ------------------------------------------------------------------------
    def Lloc(self, q):
        """Strong-form element-local volume operator (+ optional modal velocity damping when self.eps > 0)."""
        xp = self.xp
        v, sx, sy = q[0], q[1], q[2]  # each (K, Np)
        DrT, DsT = self.DrT_d, self.DsT_d
        sx_r, sx_s = sx @ DrT, sx @ DsT
        sy_r, sy_s = sy @ DrT, sy @ DsT
        v_r, v_s = v @ DrT, v @ DsT

        r = xp.empty_like(q)
        r[0] = (self.rx_d * sx_r + self.sx_d * sx_s + self.ry_d * sy_r + self.sy_d * sy_s) / self.rho_d
        if self.eps != 0.0:
            r[0] -= self.damp_d * v
        r[1] = self.mu_d * (self.rx_d * v_r + self.sx_d * v_s)
        r[2] = self.mu_d * (self.ry_d * v_r + self.sy_d * v_s)
        return r

    def _traces(self, q):
        """Compute face quadrature traces (3, K, 3, Qf) via fast BLAS GEMMs."""
        xp = self.xp
        out = xp.empty((3, self.K, 3, self.Qf), dtype=xp.float64)
        for f in range(3):
            out[:, :, f, :] = q @ self.Phi_fT_d[f]
        return out

    def _lift_flux_diff(self, dv_flux, dsn_flux):
        """
        Lift (s_n* - s_n^-) and (v* - v^-) from all 3 faces (K, 3, Qf) back to element modes (3, K, Np).
        """
        xp = self.xp
        scale_dsn = self.fscale_d * dsn_flux
        scale_dvx = self.fscale_d * self.nx_d * dv_flux
        scale_dvy = self.fscale_d * self.ny_d * dv_flux
        L0, L1, L2 = self.Lift_refT_d[0], self.Lift_refT_d[1], self.Lift_refT_d[2]
        out = xp.empty((3, self.K, self.Np), dtype=xp.float64)
        out[0] = (scale_dsn[:, 0] @ L0 + scale_dsn[:, 1] @ L1 + scale_dsn[:, 2] @ L2) / self.rho_d
        out[1] = self.mu_d * (scale_dvx[:, 0] @ L0 + scale_dvx[:, 1] @ L1 + scale_dvx[:, 2] @ L2)
        out[2] = self.mu_d * (scale_dvy[:, 0] @ L0 + scale_dvy[:, 1] @ L1 + scale_dvy[:, 2] @ L2)
        return out

    def _eval_strength(self, D):
        xp = self.xp
        if self.weakening_law == 'exp':
            return self.mud + (self.mus_d - self.mud) * xp.exp(-D / self.Dc)
        return self.mus_d - (self.mus_d - self.mud) * xp.minimum(xp.maximum(D / self.Dc, 0.0), 1.0)

    def _solve_rsf_u(self, Pabs, psi):
        """
        Globally convergent convex Newton solve for regularized Rate-and-State friction:
          h(u) = (eta / fac) * sinh(u) + sigma_n0 * a * u - |P| = 0,  where fac = exp(psi/a) / (2 V0),
          V_mag = sinh(u) / fac,  T_mag = sigma_n0 * a * u.
        Strictly convex (h'' >= 0) and strictly increasing (h' > 0), reaching <1e-15 in <=10 iterations
        across ALL slip rates V in [0, infinity)!
        """
        xp = self.xp
        a = self.rsf_a
        sn_a = self.sigma_n0 * a
        eta = self.eta_fault_d
        fac = xp.exp(psi / a) / (2.0 * self.rsf_V0)
        # Upper bracket u0 where h(u0) >= 0 (guaranteed monotone convergence from above!)
        u_lin = Pabs / sn_a
        u_rad = xp.arcsinh(Pabs * fac / eta)
        u = xp.minimum(u_lin, u_rad)
        for _ in range(10):
            # Guard sinh/cosh overflow when u is large (in that regime u_rad << u_lin so u <= ~40)
            sh = xp.sinh(u)
            ch = xp.cosh(u)
            res = (eta / fac) * sh + sn_a * u - Pabs
            jac = (eta / fac) * ch + sn_a
            u = xp.maximum(u - res / jac, 0.0)
        V_mag = xp.sinh(u) / fac
        dT_dV = sn_a * fac / xp.cosh(u)
        return u, V_mag, dT_dV

    def friction_solve(self, vA, sA, vB, sB, D):
        """
        Exact bimaterial Godunov Riemann friction solver on y=0 (normal nF = (0, +1) from B to A):
          b+ = sA + Z_A * vA  (from A above, y > 0)
          a- = sB - Z_B * vB  (from B below, y < 0)
          P  = tau0 + (Z_B * b+ + Z_A * a-) / (Z_A + Z_B),   eta = Z_A Z_B / (Z_A + Z_B)
        Supports linear/exponential slip-weakening (D shape (n_fault, Qf)) AND regularized
        Rate-and-State friction (D shape (2, n_fault, Qf) holding [D_slip, psi]).
        Returns s_star, vA_star, vB_star, dstate_dt, T_total, slide_or_tangent.
        """
        xp = self.xp
        bp = sA + self.ZA_d * vA
        am = sB - self.ZB_d * vB
        P = self.tau0_d + (self.ZB_d * bp + self.ZA_d * am) / self.ZAB_sum_d

        if self.is_rsf:
            psi = D[1]
            Pabs = xp.abs(P)
            sgnP = xp.where(P >= 0.0, 1.0, -1.0)
            u, V_mag, dT_dV = self._solve_rsf_u(Pabs, psi)
            V_signed = sgnP * V_mag
            T = sgnP * (self.sigma_n0 * self.rsf_a * u)
            s_star = T - self.tau0_d
            vA_star = (bp - s_star) / self.ZA_d
            vB_star = (s_star - am) / self.ZB_d
            if self.weakening_law == 'rsf_aging':
                G = (self.rsf_b * self.rsf_V0 / self.Dc) * (
                    xp.exp((self.rsf_f0 - psi) / self.rsf_b) - V_mag / self.rsf_V0
                )
            else:
                f_cur = self.rsf_a * u
                f_ss = self.rsf_f0 - (self.rsf_b - self.rsf_a) * xp.log(xp.maximum(V_mag, 1e-300) / self.rsf_V0)
                G = -(V_mag / self.Dc) * (f_cur - f_ss)
            dstate_dt = xp.stack([V_signed, G], axis=0)
            # Frozen-psi rate tangent weight theta_V = dT_dV / (eta + dT_dV) in (0, 1)
            theta_V = dT_dV / (self.eta_fault_d + dT_dV)
            return s_star, vA_star, vB_star, dstate_dt, T, theta_V

        S = self._eval_strength(D)
        slide = xp.abs(P) > S
        T = xp.where(slide, S * xp.sign(P), P)
        V = (P - T) / self.eta_fault_d
        s_star = T - self.tau0_d
        vA_star = (bp - s_star) / self.ZA_d
        vB_star = (s_star - am) / self.ZB_d
        return s_star, vA_star, vB_star, V, T, slide

    def fault_jet_eval(self, vA_der, sA_der, vB_der, sB_der, D_der):
        """
        Theorem 3 (Friction-Law Universal): Exact univariate Cauchy-product Implicit-Function
        Taylor-jet differentiation at stage k = r + 1 (r = len(vA_der) - 1 >= 1).
        Supports linear slip-weakening, smooth exponential weakening, AND regularized
        Dieterich-Ruina Rate-and-State friction (Aging Law & Slip Law)!
        Returns unscaled derivatives (ds_star^{(r)}, dvA_star^{(r)}, dvB_star^{(r)}, state^{(r+1)}).
        """
        xp = self.xp
        r = len(vA_der) - 1
        assert r >= 1
        inv_f = [1.0 / math.factorial(m) for m in range(r + 1)]
        bp = [sA_der[m] * inv_f[m] + self.ZA_d * (vA_der[m] * inv_f[m]) for m in range(r + 1)]
        am = [sB_der[m] * inv_f[m] - self.ZB_d * (vB_der[m] * inv_f[m]) for m in range(r + 1)]
        P_sc = [((self.tau0_d if m == 0 else 0.0) + (self.ZB_d * bp[m] + self.ZA_d * am[m]) / self.ZAB_sum_d) for m in range(r + 1)]
        fact_r = float(math.factorial(r))

        if self.is_rsf:
            a = self.rsf_a
            b = self.rsf_b
            V0 = self.rsf_V0
            f0 = self.rsf_f0
            sn = self.sigma_n0
            eta = self.eta_fault_d
            sgnP = xp.where(P_sc[0] >= 0.0, 1.0, -1.0)
            Pmag = [sgnP * P_sc[m] for m in range(r + 1)]
            # psi_[0..r] from D_der[m][1] / m!; |V|_[0..r-1] from sgnP * D_der[m+1][0] / m!
            psi_sc = [D_der[m][1] * inv_f[m] for m in range(r + 1)]
            Vmag = [sgnP * (D_der[m + 1][0] * inv_f[m]) for m in range(r)]

            # 1. E_a(t) = exp(psi(t)/a) up to degree r
            Ea = [xp.exp(psi_sc[0] / a)]
            for m in range(1, r + 1):
                acc = xp.zeros_like(psi_sc[0])
                for j in range(1, m + 1):
                    acc = acc + (j * psi_sc[j]) * Ea[m - j]
                Ea.append(acc / (m * a))

            # 2. W(t) = |V| E_a / (2 V0), R(t) = sqrt(1 + W^2), H(t) = arcsinh(W) for m = 0 .. r - 1
            W = []
            R = []
            H = []
            for m in range(r):
                wm = xp.zeros_like(psi_sc[0])
                for j in range(m + 1):
                    wm = wm + Vmag[j] * Ea[m - j]
                wm = wm / (2.0 * V0)
                W.append(wm)
                if m == 0:
                    R.append(xp.sqrt(1.0 + wm * wm))
                    H.append(xp.arcsinh(wm))
                else:
                    um = xp.zeros_like(psi_sc[0])
                    for j in range(m + 1):
                        um = um + W[j] * W[m - j]
                    mid_r = xp.zeros_like(psi_sc[0])
                    for j in range(1, m):
                        mid_r = mid_r + R[j] * R[m - j]
                    R.append((um - mid_r) / (2.0 * R[0]))
                    acc_h = xp.zeros_like(psi_sc[0])
                    for j in range(1, m):
                        acc_h = acc_h + (j * H[j]) * R[m - j]
                    H.append((wm - acc_h / m) / R[0])

            # 3. Closed-form Implicit-Function linear solve for |V|_[r] (ZERO Newton iterations!)
            W_r0 = xp.zeros_like(psi_sc[0])
            for j in range(r):
                W_r0 = W_r0 + Vmag[j] * Ea[r - j]
            W_r0 = W_r0 / (2.0 * V0)
            acc_hr = xp.zeros_like(psi_sc[0])
            for j in range(1, r):
                acc_hr = acc_hr + (j * H[j]) * R[r - j]
            H_r0 = (W_r0 - acc_hr / r) / R[0]
            kappa_W = Ea[0] / (2.0 * V0)
            dT_dV0 = sn * a * kappa_W / R[0]
            Vmag_r = (Pmag[r] - sn * a * H_r0) / (eta + dT_dV0)
            H_r = H_r0 + (kappa_W / R[0]) * Vmag_r
            Vmag.append(Vmag_r)
            H.append(H_r)

            V_r = sgnP * Vmag_r
            T_r = sgnP * (sn * a * H_r)
            s_star_r = T_r
            vA_star_r = (bp[r] - s_star_r) / self.ZA_d
            vB_star_r = (s_star_r - am[r]) / self.ZB_d

            # 4. State ODE derivative jet G_[r]
            if self.weakening_law == 'rsf_aging':
                Eb = [xp.exp((f0 - psi_sc[0]) / b)]
                for m in range(1, r + 1):
                    acc = xp.zeros_like(psi_sc[0])
                    for j in range(1, m + 1):
                        acc = acc + (j * psi_sc[j]) * Eb[m - j]
                    Eb.append(-acc / (m * b))
                G_r = (b * V0 / self.Dc) * (Eb[r] - Vmag_r / V0)
            else:
                # Slip law: G = -(Vmag / Dc) * (a*H - f0 + (b - a)*log(Vmag / V0))
                L = [xp.log(xp.maximum(Vmag[0], 1e-300) / V0)]
                for m in range(1, r + 1):
                    acc = m * Vmag[m]
                    for j in range(1, m):
                        acc = acc - (j * L[j]) * Vmag[m - j]
                    L.append(acc / (m * Vmag[0]))
                df_list = [a * H[m] - (f0 if m == 0 else 0.0) + (b - a) * L[m] for m in range(r + 1)]
                acc_g = xp.zeros_like(psi_sc[0])
                for j in range(r + 1):
                    acc_g = acc_g + Vmag[j] * df_list[r - j]
                G_r = -acc_g / self.Dc

            dstate_next = fact_r * xp.stack([V_r, G_r], axis=0)
            return fact_r * s_star_r, fact_r * vA_star_r, fact_r * vB_star_r, dstate_next

        P0, Pr = P_sc[0], P_sc[r]
        D_sc = [D_der[m] * inv_f[m] for m in range(r + 1)]

        S0 = self._eval_strength(D_sc[0])
        slide = xp.abs(P0) > S0
        sgnP = xp.sign(P0)

        if self.weakening_law == 'exp':
            E = [xp.exp(-D_sc[0] / self.Dc)]
            for m in range(1, r + 1):
                acc = xp.zeros_like(D_sc[0])
                for j in range(1, m + 1):
                    acc = acc + (j * D_sc[j]) * E[m - j]
                E.append((-1.0 / (m * self.Dc)) * acc)
            Sr = (self.mus_d - self.mud) * E[r]
        else:
            active_weak = (D_sc[0] >= 0.0) & (D_sc[0] < self.Dc)
            Sr = xp.where(active_weak, -((self.mus_d - self.mud) / self.Dc) * D_sc[r], 0.0)

        Tr = xp.where(slide, sgnP * Sr, Pr)
        Vr = (Pr - Tr) / self.eta_fault_d
        s_star_r = Tr
        vA_star_r = (bp[r] - s_star_r) / self.ZA_d
        vB_star_r = (s_star_r - am[r]) / self.ZB_d

        return fact_r * s_star_r, fact_r * vA_star_r, fact_r * vB_star_r, fact_r * Vr

    def _interior_and_bc_flux(self, v_m, sn_m, v_p, sn_p):
        """
        Exact dual heterogeneous/bimaterial Riemann flux (Z^- != Z^+):
          s_n* - s_n^- = [ Z^- (s_n^+ - s_n^-) + alpha_v Z^- Z^+ (v^+ - v^-) ] / (Z^- + Z^+)
          v*   - v^-   = [ Z^+ (v^+ - v^-)     + alpha_s (s_n^+ - s_n^-)     ] / (Z^- + Z^+)
        For alpha_s = 0 (WB): v* - v^- = 0 identically at rest for ANY [s_n] != 0 and Z^- != Z^+,
        and exact semi-discrete face power is -(alpha_v Z^- Z^+ / (Z^- + Z^+)) [v]^2 <= 0!
        """
        xp = self.xp
        dsn = (self.Zm_d * (sn_p - sn_m) + self.alpha_v * (self.Zm_d * self.Zp_d) * (v_p - v_m)) / self.Zsum_d
        dv = (self.Zp_d * (v_p - v_m) + self.alpha_s * (sn_p - sn_m)) / self.Zsum_d

        is_bnd = (self.ftype_d == 1)[..., None]
        if self.bc == 'rigid':
            dsn = xp.where(is_bnd, -self.Zm_d * v_m, dsn)
            dv = xp.where(is_bnd, -v_m, dv)
        else:
            v_b = 0.5 * (v_m - sn_m / self.Zm_d)
            sn_b = -self.Zm_d * v_b
            dsn = xp.where(is_bnd, sn_b - sn_m, dsn)
            dv = xp.where(is_bnd, v_b - v_m, dv)
        return dv, dsn

    def Lfull(self, q, D=None):
        """
        Full nonlinear semi-discrete operator L(q; D).
        Returns (dq_dt, V_fault, slide_mask).
        """
        xp = self.xp
        r = self.Lloc(q)
        tr = self._traces(q)  # (3, K, 3, Qf)
        v_m, sx_m, sy_m = tr[0], tr[1], tr[2]
        sn_m = self.nx_d * sx_m + self.ny_d * sy_m

        tr_p = tr[:, self.nbr_e_d, self.nbr_f_d, ::-1]
        v_p, sx_p, sy_p = tr_p[0], tr_p[1], tr_p[2]
        sn_p = self.nx_d * sx_p + self.ny_d * sy_p

        dv, dsn = self._interior_and_bc_flux(v_m, sn_m, v_p, sn_p)

        # 2 & 3. Fault faces (if present)
        V_fault = xp.zeros((self.n_fault, self.Qf), dtype=xp.float64)
        slide_mask = None
        if self.n_fault > 0 and D is not None:
            eA, fA = self.fault_eA_d, self.fault_fA_d
            eB, fB = self.fault_eB_d, self.fault_fB_d
            vB = v_m[eB, fB]
            sB = sy_m[eB, fB]
            vA = v_m[eA, fA, ::-1]
            sA = sy_m[eA, fA, ::-1]

            s_star, vA_star, vB_star, V_fault, _, slide_mask = self.friction_solve(vA, sA, vB, sB, D)

            dsn[eB, fB] = s_star - sn_m[eB, fB]
            dv[eB, fB] = vB_star - v_m[eB, fB]
            dsn[eA, fA] = (-s_star[:, ::-1]) - sn_m[eA, fA]
            dv[eA, fA] = vA_star[:, ::-1] - v_m[eA, fA]

        return r + self._lift_flux_diff(dv, dsn), V_fault, slide_mask

    def Llin(self, dq, slide_mask=None, fault_override=None):
        """
        Homogeneous linearized spatial operator L_{WB,lin}(dq) for predictor stages k >= 2 in FC-WB-ADER.
        When fault_override=(ds_star, dvA_star, dvB_star) is passed (Theorem 3 coupled Taylor-jet mode),
        uses the exact coupled slip-weakening fault traction/velocity derivatives instead of frozen strength.
        """
        xp = self.xp
        r = self.Lloc(dq)
        tr = self._traces(dq)
        v_m, sx_m, sy_m = tr[0], tr[1], tr[2]
        sn_m = self.nx_d * sx_m + self.ny_d * sy_m

        tr_p = tr[:, self.nbr_e_d, self.nbr_f_d, ::-1]
        v_p, sx_p, sy_p = tr_p[0], tr_p[1], tr_p[2]
        sn_p = self.nx_d * sx_p + self.ny_d * sy_p

        dv, dsn = self._interior_and_bc_flux(v_m, sn_m, v_p, sn_p)

        if self.n_fault > 0:
            eA, fA = self.fault_eA_d, self.fault_fA_d
            eB, fB = self.fault_eB_d, self.fault_fB_d
            if fault_override is not None:
                ds_star, dvA_star, dvB_star = fault_override
            else:
                vB = v_m[eB, fB]
                sB = sy_m[eB, fB]
                vA = v_m[eA, fA, ::-1]
                sA = sy_m[eA, fA, ::-1]
                bp = sA + self.ZA_d * vA
                am = sB - self.ZB_d * vB
                ds_locked = (self.ZB_d * bp + self.ZA_d * am) / self.ZAB_sum_d
                if slide_mask is None:
                    ds_star = ds_locked
                elif self.is_rsf:
                    # Frozen-psi linearized rate-strengthening tangent: ds* = theta_V * dP
                    ds_star = slide_mask * ds_locked
                else:
                    ds_star = xp.where(slide_mask, 0.0, ds_locked)
                dvA_star = (bp - ds_star) / self.ZA_d
                dvB_star = (ds_star - am) / self.ZB_d

            dsn[eB, fB] = ds_star - sn_m[eB, fB]
            dv[eB, fB] = dvB_star - v_m[eB, fB]
            dsn[eA, fA] = (-ds_star[:, ::-1]) - sn_m[eA, fA]
            dv[eA, fA] = dvA_star[:, ::-1] - v_m[eA, fA]

        return r + self._lift_flux_diff(dv, dsn)

    def _fault_traces_from_q(self, q_arr):
        """Extract aligned left->right fault traces (vA, sA, vB, sB) of shape (n_fault, Qf)."""
        xp = self.xp
        eA, fA = self.fault_eA_d, self.fault_fA_d
        eB, fB = self.fault_eB_d, self.fault_fB_d
        tr_A = xp.empty((3, self.n_fault, self.Qf), dtype=xp.float64)
        tr_B = xp.empty((3, self.n_fault, self.Qf), dtype=xp.float64)
        for idx_f in range(3):
            mA = (fA == idx_f)
            if xp.any(mA):
                tr_A[:, mA, :] = q_arr[:, eA[mA], :] @ self.Phi_fT_d[idx_f]
            mB = (fB == idx_f)
            if xp.any(mB):
                tr_B[:, mB, :] = q_arr[:, eB[mB], :] @ self.Phi_fT_d[idx_f]
        return tr_A[0, :, ::-1], tr_A[2, :, ::-1], tr_B[0], tr_B[2]

    def _fault_corrector_quadrature(self, d_list, D_base, D_der, dt_step, c_pred, fault_mode):
        """
        Compute Gauss-Legendre space-time fault corrector impulse (S_imp, VA_imp, VB_imp) and slip increment dD.
          - 'frozen_fwd' : explicit forward cumulative sum D_j = D^n + dt sum_{m<j} w_m V_m (existing default)
          - 'frozen_gl'  : Q_t-point Gauss-Legendre collocation Picard solver with A^{GL}
          - 'coupled_gl' : Theorem 3 Gauss-Legendre collocation Picard solver initialized from coupled Taylor jet D~(tau_j)
        Preserves exact bitwise D_base whenever all V_j == 0.0!
        """
        xp = self.xp
        Qt = self.N + 1
        K_pred = len(c_pred)
        tau_pts = dt_step * self.gl_tau_u
        wt_pts = self.gl_w_u

        vA_dk, sA_dk, vB_dk, sB_dk = [], [], [], []
        for k in range(K_pred + 1):
            vAk, sAk, vBk, sBk = self._fault_traces_from_q(d_list[k])
            vA_dk.append(vAk); sA_dk.append(sAk)
            vB_dk.append(vBk); sB_dk.append(sBk)

        # Precompute predicted traces at all Q_t Gauss-Legendre time nodes
        vA_g = [None] * Qt
        sA_g = [None] * Qt
        vB_g = [None] * Qt
        sB_g = [None] * Qt
        for j in range(Qt):
            tj = float(tau_pts[j])
            vAj, sAj = vA_dk[0].copy(), sA_dk[0].copy()
            vBj, sBj = vB_dk[0].copy(), sB_dk[0].copy()
            for k in range(1, K_pred + 1):
                ck_t = c_pred[k - 1] * (tj ** k)
                vAj = vAj + ck_t * vA_dk[k]
                sAj = sAj + ck_t * sA_dk[k]
                vBj = vBj + ck_t * vB_dk[k]
                sBj = sBj + ck_t * sB_dk[k]
            vA_g[j], sA_g[j], vB_g[j], sB_g[j] = vAj, sAj, vBj, sBj

        S_imp = xp.zeros((self.n_fault, self.Qf), dtype=xp.float64)
        VA_imp = xp.zeros((self.n_fault, self.Qf), dtype=xp.float64)
        VB_imp = xp.zeros((self.n_fault, self.Qf), dtype=xp.float64)
        dD = xp.zeros_like(D_base)

        if fault_mode == 'frozen_fwd':
            Dj = D_base.copy()
            for j in range(Qt):
                wj = float(wt_pts[j])
                s_st, vA_st, vB_st, Vj, _, _ = self.friction_solve(vA_g[j], sA_g[j], vB_g[j], sB_g[j], Dj)
                S_imp = S_imp + (dt_step * wj) * s_st
                VA_imp = VA_imp + (dt_step * wj) * vA_st
                VB_imp = VB_imp + (dt_step * wj) * vB_st
                dD = dD + wj * Vj
                Dj = D_base + dt_step * dD
            return S_imp, VA_imp, VB_imp, dD

        # Gauss-Legendre spectral collocation Picard fixed point: state_j = state^n + dt * sum_m A^{GL}_{j,m} G(q~(tau_m), state_m)
        D_g = xp.empty((Qt,) + D_base.shape, dtype=xp.float64)
        if fault_mode == 'coupled_gl' and D_der is not None and len(D_der) >= 2:
            for j in range(Qt):
                tj = float(tau_pts[j])
                Dj_init = D_base.copy()
                for k in range(1, min(len(D_der), K_pred + 1)):
                    Dj_init = Dj_init + (c_pred[k - 1] * (tj ** k)) * D_der[k]
                D_g[j] = Dj_init
        else:
            for j in range(Qt):
                D_g[j] = D_base

        V_g = xp.empty((Qt,) + D_base.shape, dtype=xp.float64)
        J_pic = self.N + 2
        for _ in range(J_pic):
            for j in range(Qt):
                _, _, _, V_g[j], _, _ = self.friction_solve(vA_g[j], sA_g[j], vB_g[j], sB_g[j], D_g[j])
            if not bool(xp.any(V_g != 0.0)):
                D_g[:] = D_base[None, ...]
                break
            D_g = D_base[None, ...] + dt_step * xp.tensordot(self.gl_A_d, V_g, axes=(1, 0))

        for j in range(Qt):
            wj = float(wt_pts[j])
            s_st, vA_st, vB_st, Vj, _, _ = self.friction_solve(vA_g[j], sA_g[j], vB_g[j], sB_g[j], D_g[j])
            S_imp = S_imp + (dt_step * wj) * s_st
            VA_imp = VA_imp + (dt_step * wj) * vA_st
            VB_imp = VB_imp + (dt_step * wj) * vB_st
            dD = dD + wj * Vj
        return S_imp, VA_imp, VB_imp, dD

    # ------------------------------------------------------------------------
    # Global Time Stepping (GTS): RK4, local_ck, lagged, fc_ader
    # ------------------------------------------------------------------------
    def step_gts(self, q, D, dt, pred='fc_ader', weight_variant='optimal', fault_mode='frozen_fwd'):
        xp = self.xp
        if pred == 'rk4':
            k1, V1, _ = self.Lfull(q, D)
            k2, V2, _ = self.Lfull(q + 0.5 * dt * k1, D + 0.5 * dt * V1)
            k3, V3, _ = self.Lfull(q + 0.5 * dt * k2, D + 0.5 * dt * V2)
            k4, V4, _ = self.Lfull(q + dt * k3, D + dt * V3)
            return q + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4), D + (dt / 6.0) * (V1 + 2.0 * V2 + 2.0 * V3 + V4)

        if pred == 'fc_ader':
            c_pred = get_fc_ader_weights(self.N, variant=weight_variant)
        else:
            c_pred = [1.0 / math.factorial(k) for k in range(1, self.N + 1)]
        K_pred = len(c_pred)

        # 1. Predictor stages d[0..K_pred] (and D_der[0..K_pred] for coupled_gl)
        D_der = None
        if pred == 'local_ck':
            d = [q]
            for _ in range(1, K_pred + 1):
                d.append(self.Lloc(d[-1]))
        elif pred == 'lagged':
            r1, _, _ = self.Lfull(q, D)
            d = [q, r1]
            for _ in range(2, K_pred + 1):
                d.append(self.Lloc(d[-1]))
        elif pred == 'fc_ader':
            r1, V1, slide_mask = self.Lfull(q, D)
            d = [q, r1]
            if fault_mode == 'coupled_gl' and self.n_fault > 0 and D is not None:
                D_der = [D, V1]
                vA0, sA0, vB0, sB0 = self._fault_traces_from_q(q)
                vA1, sA1, vB1, sB1 = self._fault_traces_from_q(r1)
                vA_der, sA_der, vB_der, sB_der = [vA0, vA1], [sA0, sA1], [vB0, vB1], [sB0, sB1]
                for k in range(2, K_pred + 1):
                    ds_k, dvA_k, dvB_k, dD_k = self.fault_jet_eval(vA_der, sA_der, vB_der, sB_der, D_der)
                    rk = self.Llin(d[-1], fault_override=(ds_k, dvA_k, dvB_k))
                    d.append(rk)
                    D_der.append(dD_k)
                    if k < K_pred:
                        vAk, sAk, vBk, sBk = self._fault_traces_from_q(rk)
                        vA_der.append(vAk); sA_der.append(sAk)
                        vB_der.append(vBk); sB_der.append(sBk)
            else:
                for _ in range(2, K_pred + 1):
                    d.append(self.Llin(d[-1], slide_mask=slide_mask))
        else:
            raise ValueError(f"Unknown predictor '{pred}'")

        # 2. Exact SeisSol-style Corrector:
        I_dofs = dt * d[0]
        for k in range(1, K_pred + 1):
            I_dofs = I_dofs + (c_pred[k - 1] / (k + 1)) * (dt ** (k + 1)) * d[k]

        r_int = self.Lloc(I_dofs)
        tr = self._traces(I_dofs)
        v_m, sx_m, sy_m = tr[0], tr[1], tr[2]
        sn_m = self.nx_d * sx_m + self.ny_d * sy_m
        tr_p = tr[:, self.nbr_e_d, self.nbr_f_d, ::-1]
        v_p, sx_p, sy_p = tr_p[0], tr_p[1], tr_p[2]
        sn_p = self.nx_d * sx_p + self.ny_d * sy_p

        dv, dsn = self._interior_and_bc_flux(v_m, sn_m, v_p, sn_p)

        dD = xp.zeros_like(D) if D is not None else None
        if self.n_fault > 0 and D is not None:
            eA, fA = self.fault_eA_d, self.fault_fA_d
            eB, fB = self.fault_eB_d, self.fault_fB_d
            S_imp, VA_imp, VB_imp, dD = self._fault_corrector_quadrature(
                d, D, D_der, dt, c_pred, fault_mode)
            dsn[eB, fB] = S_imp - sn_m[eB, fB]
            dv[eB, fB] = VB_imp - v_m[eB, fB]
            dsn[eA, fA] = (-S_imp[:, ::-1]) - sn_m[eA, fA]
            dv[eA, fA] = VA_imp[:, ::-1] - v_m[eA, fA]

        D_new = (D + dt * dD) if (D is not None and bool(xp.any(dD != 0.0))) else (D.copy() if D is not None else None)
        return q + r_int + self._lift_flux_diff(dv, dsn), D_new

    # ------------------------------------------------------------------------
    # Exact Conservative Multi-Rate Flux-Buffer LTS (1 : 2 : 4 : ... : 2^L)
    # ------------------------------------------------------------------------
    def step_lts_macro(self, q, D, dt0, pred='fc_ader', weight_variant='optimal', fault_mode='frozen_fwd'):
        """
        Advance ALL clusters ell = 0 .. max_level across one synchronized macrostep DT_macro = 2^{max_level} * dt0!
        Uses SeisSol-style conservative flux buffers + exact high-order coarse predictor derivative evaluation
        d_c^{[k-1]}(tau_sub) at intermediate substeps!
        When max_level == 0, reduces bitwise/algebraically to step_gts.
        """
        if self.max_level == 0:
            return self.step_gts(q, D, dt0, pred=pred, weight_variant=weight_variant, fault_mode=fault_mode)

        xp = self.xp
        if pred == 'fc_ader':
            c_pred = get_fc_ader_weights(self.N, variant=weight_variant)
        else:
            c_pred = [1.0 / math.factorial(k) for k in range(1, self.N + 1)]
        K_pred = len(c_pred)
        c_full = [1.0] + list(c_pred)

        # Working state across levels
        q_work = q.copy()
        D_work = D.copy()
        t_anchor = [0.0 for _ in range(self.max_level + 1)]
        d_store = [None for _ in range(self.max_level + 1)]
        D_store_0 = [None]
        flux_buf = [xp.zeros_like(q) for _ in range(self.max_level + 1)]

        def eval_coarse_deriv_on_cells(r_order, t_now, min_level):
            out = xp.zeros_like(q_work)
            for c_lvl in range(min_level, self.max_level + 1):
                cells_c = self.level_cells_d[c_lvl]
                if len(cells_c) == 0:
                    continue
                dtau = t_now - t_anchor[c_lvl]
                dc = d_store[c_lvl]
                val = xp.zeros((3, len(cells_c), self.Np), dtype=xp.float64)
                for m in range(r_order, K_pred + 1):
                    coeff = c_full[m] * (math.factorial(m) / math.factorial(m - r_order)) * (dtau ** (m - r_order))
                    val = val + coeff * dc[m][:, cells_c, :]
                out[:, cells_c, :] = val
            return out

        def compute_predictor_up_to_level(top_lvl, t_now):
            act_cells = self.leq_cells_d[top_lvl]
            d_list = [xp.zeros_like(q_work) for _ in range(K_pred + 1)]
            d_list[0][:, act_cells, :] = q_work[:, act_cells, :]
            D_der_loc = None

            if pred == 'local_ck':
                for k in range(1, K_pred + 1):
                    loc_k = self.Lloc(d_list[k - 1])
                    d_list[k][:, act_cells, :] = loc_k[:, act_cells, :]
            elif pred == 'lagged':
                q_inp = eval_coarse_deriv_on_cells(0, t_now, top_lvl + 1)
                q_inp[:, act_cells, :] = q_work[:, act_cells, :]
                r1, _, _ = self.Lfull(q_inp, D_work)
                d_list[1][:, act_cells, :] = r1[:, act_cells, :]
                for k in range(2, K_pred + 1):
                    loc_k = self.Lloc(d_list[k - 1])
                    d_list[k][:, act_cells, :] = loc_k[:, act_cells, :]
            elif pred == 'fc_ader':
                q_inp = eval_coarse_deriv_on_cells(0, t_now, top_lvl + 1)
                q_inp[:, act_cells, :] = q_work[:, act_cells, :]
                r1, V1, slide_mask = self.Lfull(q_inp, D_work)
                d_list[1][:, act_cells, :] = r1[:, act_cells, :]
                if fault_mode == 'coupled_gl' and self.n_fault > 0:
                    D_der_loc = [D_work.copy(), V1]
                    vA0, sA0, vB0, sB0 = self._fault_traces_from_q(q_inp)
                    vA1, sA1, vB1, sB1 = self._fault_traces_from_q(d_list[1])
                    vA_der, sA_der, vB_der, sB_der = [vA0, vA1], [sA0, sA1], [vB0, vB1], [sB0, sB1]
                    for k in range(2, K_pred + 1):
                        dq_inp = eval_coarse_deriv_on_cells(k - 1, t_now, top_lvl + 1)
                        dq_inp[:, act_cells, :] = d_list[k - 1][:, act_cells, :]
                        ds_k, dvA_k, dvB_k, dD_k = self.fault_jet_eval(vA_der, sA_der, vB_der, sB_der, D_der_loc)
                        rk = self.Llin(dq_inp, fault_override=(ds_k, dvA_k, dvB_k))
                        d_list[k][:, act_cells, :] = rk[:, act_cells, :]
                        D_der_loc.append(dD_k)
                        if k < K_pred:
                            vAk, sAk, vBk, sBk = self._fault_traces_from_q(d_list[k])
                            vA_der.append(vAk); sA_der.append(sAk)
                            vB_der.append(vBk); sB_der.append(sBk)
                else:
                    for k in range(2, K_pred + 1):
                        dq_inp = eval_coarse_deriv_on_cells(k - 1, t_now, top_lvl + 1)
                        dq_inp[:, act_cells, :] = d_list[k - 1][:, act_cells, :]
                        rk = self.Llin(dq_inp, slide_mask=slide_mask)
                        d_list[k][:, act_cells, :] = rk[:, act_cells, :]
            else:
                raise ValueError(f"Unknown predictor '{pred}'")

            for ell in range(top_lvl + 1):
                t_anchor[ell] = t_now
                d_store[ell] = d_list
            D_store_0[0] = D_der_loc

        def eval_time_integrated_on_interval(ell, t_a, t_b):
            tau_a = t_a - t_anchor[ell]
            tau_b = t_b - t_anchor[ell]
            dc = d_store[ell]
            cells = self.level_cells_d[ell]
            val = (tau_b - tau_a) * dc[0][:, cells, :]
            for k in range(1, K_pred + 1):
                coeff = (c_pred[k - 1] / (k + 1)) * ((tau_b ** (k + 1)) - (tau_a ** (k + 1)))
                val = val + coeff * dc[k][:, cells, :]
            return val

        def advance_level(ell, t_start, need_predict=True):
            dt_ell = dt0 * (2 ** ell)
            if need_predict:
                compute_predictor_up_to_level(ell, t_start)

            cells_ell = self.level_cells_d[ell]
            flux_buf[ell].fill(0.0)

            if ell > 0:
                advance_level(ell - 1, t_start, need_predict=False)
                advance_level(ell - 1, t_start + 0.5 * dt_ell, need_predict=True)

            t_end = t_start + dt_ell
            I_t = xp.zeros_like(q_work)
            for c_lvl in range(ell, min(ell + 1, self.max_level) + 1):
                c_cells = self.level_cells_d[c_lvl]
                if len(c_cells) > 0:
                    I_t[:, c_cells, :] = eval_time_integrated_on_interval(c_lvl, t_start, t_end)

            acc_vol_and_ge = xp.zeros_like(q_work)
            loc_int = self.Lloc(I_t)
            acc_vol_and_ge[:, cells_ell, :] = loc_int[:, cells_ell, :]

            tr = self._traces(I_t)
            v_m, sx_m, sy_m = tr[0], tr[1], tr[2]
            sn_m = self.nx_d * sx_m + self.ny_d * sy_m
            tr_p = tr[:, self.nbr_e_d, self.nbr_f_d, ::-1]
            v_p, sx_p, sy_p = tr_p[0], tr_p[1], tr_p[2]
            sn_p = self.nx_d * sx_p + self.ny_d * sy_p

            dv, dsn = self._interior_and_bc_flux(v_m, sn_m, v_p, sn_p)

            if ell == 0 and self.n_fault > 0:
                eA, fA = self.fault_eA_d, self.fault_fA_d
                eB, fB = self.fault_eB_d, self.fault_fB_d
                S_imp, VA_imp, VB_imp, dD = self._fault_corrector_quadrature(
                    d_store[0], D_work, D_store_0[0], dt_ell, c_pred, fault_mode)
                dsn[eB, fB] = S_imp - sn_m[eB, fB]
                dv[eB, fB] = VB_imp - v_m[eB, fB]
                dsn[eA, fA] = (-S_imp[:, ::-1]) - sn_m[eA, fA]
                dv[eA, fA] = VA_imp[:, ::-1] - v_m[eA, fA]
                if bool(xp.any(dD != 0.0)):
                    D_work[:] = D_work + dt_ell * dD

            nbr_lvl = self.levels_d[self.nbr_e_d]
            own_mask = ((self.levels_d[:, None] == ell) & ((self.ftype_d == 1) | (nbr_lvl >= ell)))[..., None]
            lift_own = self._lift_flux_diff(xp.where(own_mask, dv, 0.0), xp.where(own_mask, dsn, 0.0))
            acc_vol_and_ge[:, cells_ell, :] += lift_own[:, cells_ell, :]

            if ell < self.max_level:
                donate_mask = ((self.levels_d[:, None] == ell + 1) & (self.ftype_d == 0) & (nbr_lvl == ell))[..., None]
                lift_donate = self._lift_flux_diff(xp.where(donate_mask, dv, 0.0), xp.where(donate_mask, dsn, 0.0))
                cells_coarser = self.level_cells_d[ell + 1]
                flux_buf[ell + 1][:, cells_coarser, :] += lift_donate[:, cells_coarser, :]

            q_work[:, cells_ell, :] = q_work[:, cells_ell, :] + acc_vol_and_ge[:, cells_ell, :] + flux_buf[ell][:, cells_ell, :]

        advance_level(self.max_level, 0.0, need_predict=True)
        return q_work, D_work
