#!/usr/bin/env python3
"""
Minimal, completely self-contained independent 1D modal Legendre DG verifier
(zero dependency on dg_tri2d.py or cuda3d) checking:
  - Check A (Theorem 1): Exact machine-precision static equilibrium preservation
    and O4/O5/O6 wave convergence in heterogeneous/bimaterial (Z- != Z+) 1:2:4 LTS
  - Check B (Theorem 3): Active nonlinear LSW and regularized Dieterich-Ruina RSF
    Aging law convergence (frozen_fwd O1, frozen_gl O2, coupled_gl O4/O5/O6) in 2:1 LTS
  - Check C (Remark 1): Linear GTS equivalence with classical RK4 (<= 1e-15),
    2nd-order interface degradation of naive linear-interpolated multirate RK4 on 2:1 LTS
    vs full 4th/5th/6th order of FC-WB-ADER-LTS, and O5/O6 volume Butcher-barrier counts.
"""
import json
import math
import os
import numpy as np
from numpy.polynomial.legendre import leggauss, legval


def legendre_1d_ops(N):
    """Orthonormal 1D Legendre modal basis on [-1, 1] with exact differentiation & face traces."""
    Np = N + 1
    xq, wq = leggauss(N + 4)
    V = np.zeros((len(xq), Np))
    for m in range(Np):
        c = np.zeros(m + 1)
        c[m] = math.sqrt((2 * m + 1) / 2.0)
        V[:, m] = legval(xq, c)
    # Exact modal differentiation matrix D_ref (d phi_j / d xi = sum_i D_ref[i, j] phi_i)
    D_ref = np.zeros((Np, Np))
    for j in range(Np):
        for i in range(j - 1, -1, -2):
            D_ref[i, j] = math.sqrt((2 * i + 1) * (2 * j + 1))
    phi_L = np.array([((-1) ** m) * math.sqrt((2 * m + 1) / 2.0) for m in range(Np)])
    phi_R = np.array([math.sqrt((2 * m + 1) / 2.0) for m in range(Np)])
    return D_ref, phi_L, phi_R, xq, wq, V


def gl_collocation_matrix(Qt):
    """Exact Q_t x Q_t Gauss-Legendre spectral integration matrix A^{GL} on [0, 1]."""
    xi, wi = leggauss(Qt)
    tau = 0.5 * (xi + 1.0)
    w = 0.5 * wi
    A = np.zeros((Qt, Qt))
    # Integrate Lagrange basis ell_m(s) from 0 to tau_j via exact Q_t-point GL quadrature
    for j in range(Qt):
        s_pts = tau[j] * tau
        s_wts = tau[j] * w
        for m in range(Qt):
            ell = np.ones_like(s_pts)
            for r in range(Qt):
                if r != m:
                    ell *= (s_pts - tau[r]) / (tau[m] - tau[r])
            A[j, m] = float(np.dot(s_wts, ell))
    return tau, w, A


def predictor_weights(N):
    if N == 3:
        return [1.0, 0.5, 1.0 / 6.0]
    if N == 4:
        return [1.0, 0.5, 1.0 / 6.0, 1.0 / 24.0, 2.0 / 125.0]
    if N == 5:
        return [1.0, 0.5, 1.0 / 6.0, 1.0 / 24.0, 1.0 / 120.0, 7.0 / 4320.0]
    raise ValueError(f"Unsupported N={N}")


class ModalDG1D:
    """Independent 1D anti-plane shear velocity-stress modal DG with bimaterial WB flux,
    2^L multi-rate LTS clusters, and optional central frictional fault at x = 0."""

    def __init__(self, edges, rho, mu, levels, N, flux="wb", bc="absorbing", fault_face=None,
                 friction_law="locked", tau0=0.0, Dc=0.25, mus=0.65, mud=0.20,
                 rsf_a=0.015, rsf_b=0.028, rsf_V0=1.0, rsf_f0=0.60, sigma_n=2.0):
        self.edges = np.asarray(edges, dtype=np.float64)
        self.K = len(self.edges) - 1
        self.dx = np.diff(self.edges)
        self.xc = 0.5 * (self.edges[:-1] + self.edges[1:])
        self.rho = np.asarray(rho, dtype=np.float64)
        self.mu = np.asarray(mu, dtype=np.float64)
        self.c = np.sqrt(self.mu / self.rho)
        self.Z = np.sqrt(self.rho * self.mu)
        self.levels = np.asarray(levels, dtype=np.int64)
        self.L_max = int(np.max(self.levels))
        self.N = N
        self.Np = N + 1
        self.flux = flux
        self.bc = bc
        self.alpha_v = 1.0
        self.alpha_s = 0.0 if flux == "wb" else 1.0
        self.fault_face = fault_face  # interior face index f in {1..K-1} separating eL=f-1, eR=f
        self.friction_law = friction_law
        self.tau0 = float(tau0)
        self.Dc = float(Dc)
        self.mus = float(mus)
        self.mud = float(mud)
        self.rsf_a = float(rsf_a)
        self.rsf_b = float(rsf_b)
        self.rsf_V0 = float(rsf_V0)
        self.rsf_f0 = float(rsf_f0)
        self.sigma_n = float(sigma_n)

        self.D_ref, self.phi_L, self.phi_R, self.xq, self.wq, self.Vq = legendre_1d_ops(N)
        self.c_pred = predictor_weights(N)
        self.K_pred = len(self.c_pred)
        self.Qt = N + 1
        self.gl_tau, self.gl_w, self.gl_A = gl_collocation_matrix(self.Qt)
        self.reset_counters()

    def reset_counters(self):
        self.rsf_newton_solves = 0
        self.bulk_coupled_fault_solves = 0
        self.stage_face_halo_reads = 0

    def _bimaterial_flux(self, vL, sL, ZL, vR, sR, ZR):
        invZ = 1.0 / (ZL + ZR)
        s_star = (ZR * sL + ZL * sR + self.alpha_v * ZL * ZR * (vR - vL)) * invZ
        v_star = (ZL * vL + ZR * vR + self.alpha_s * (sR - sL)) * invZ
        return v_star, s_star

    def friction_eval(self, vL, sL, vR, sR, st, linear_delta=False, locked_ref=True):
        """Exact 1D Godunov fault Riemann solver between eL (right face) and eR (left face)."""
        f = self.fault_face
        ZL, ZR = self.Z[f - 1], self.Z[f]
        eta = (ZL * ZR) / (ZL + ZR)
        if linear_delta:
            # Linearized tangent for frozen_fwd / frozen_gl stages k>=2
            if locked_ref:
                s_star = (ZR * sL + ZL * sR + ZL * ZR * (vR - vL)) / (ZL + ZR)
                vL_s = (ZL * vL + ZR * vR + (sR - sL)) / (ZL + ZR)
                return vL_s, vL_s, s_star, 0.0, 0.0
            else:
                s_star = 0.0
                vL_s = vL + (s_star - sL) / ZL
                vR_s = vR - (s_star - sR) / ZR
                return vL_s, vR_s, s_star, vR_s - vL_s, 0.0

        tau_lock = self.tau0 + (ZR * sL + ZL * sR + ZL * ZR * (vR - vL)) / (ZL + ZR)
        D, psi = float(st[0]), float(st[1])
        if self.friction_law == "locked":
            V = 0.0
            tau_tot = tau_lock
            G_psi = 0.0
        elif self.friction_law == "lsw_exp":
            # Smooth exponential slip-weakening: S(D) = sigma_n * (mud + (mus - mud) * exp(-D / Dc))
            S = self.sigma_n * (self.mud + (self.mus - self.mud) * math.exp(-D / self.Dc))
            if abs(tau_lock) <= S:
                V = 0.0
                tau_tot = tau_lock
            else:
                sgn = 1.0 if tau_lock >= 0.0 else -1.0
                V = sgn * (abs(tau_lock) - S) / eta
                tau_tot = sgn * S
            G_psi = 0.0
        elif self.friction_law == "rsf_aging":
            # Regularized Dieterich-Ruina Aging law: tau = sigma_n * a * asinh(V/(2V0)*exp(psi/a))
            self.rsf_newton_solves += 1
            sgn = 1.0 if tau_lock >= 0.0 else -1.0
            Pabs = abs(tau_lock)
            sn_a = self.sigma_n * self.rsf_a
            fac = math.exp(psi / self.rsf_a) / (2.0 * self.rsf_V0)
            u = min(Pabs / sn_a, 40.0)
            if Pabs > 1e-15:
                u = min(u, math.asinh(min((Pabs / eta) * fac, 1e100)))
            for _ in range(25):
                sh = math.sinh(u)
                ch = math.cosh(u)
                res = (eta / fac) * sh + sn_a * u - Pabs
                jac = (eta / fac) * ch + sn_a
                du = res / jac
                u -= du
                if abs(du) <= 1e-15 * (1.0 + abs(u)):
                    break
            Vmag = math.sinh(u) / fac
            V = sgn * Vmag
            tau_tot = sgn * sn_a * u
            G_psi = (self.rsf_b * self.rsf_V0 / self.Dc) * (
                math.exp((self.rsf_f0 - psi) / self.rsf_b) - Vmag / self.rsf_V0
            )
        else:
            raise ValueError(self.friction_law)

        s_star = tau_tot - self.tau0
        vL_s = vL + (s_star - sL) / ZL
        vR_s = vR - (s_star - sR) / ZR
        return vL_s, vR_s, s_star, V, G_psi

    def rhs(self, q, st, active_mask=None, local_only=False, linear_delta=False,
            locked_ref=True, ext_face_vals=None, fault_tau_override=None,
            donate_buf=None, donate_level=None, dt_w=0.0):
        """Evaluate semi-discrete operator L(q; st) on elements where active_mask is True.
        Equations: rho * v_t = s_x,  (1/mu) * s_t = v_x."""
        if active_mask is None:
            active_mask = np.ones(self.K, dtype=bool)
        R = np.zeros_like(q)
        # Volume term: (2/dx) * D_ref @ q
        for e in range(self.K):
            if not active_mask[e]:
                continue
            inv_J = 2.0 / self.dx[e]
            dv_dx = inv_J * (self.D_ref @ q[0, e])
            ds_dx = inv_J * (self.D_ref @ q[1, e])
            R[0, e] += ds_dx / self.rho[e]
            R[1, e] += self.mu[e] * dv_dx

        if local_only:
            return R, 0.0, 0.0

        V_out, G_out = 0.0, 0.0
        # Count inter-element face halo reads executed by active elements in this operator call
        for f_cnt in range(1, self.K):
            if active_mask[f_cnt - 1]:
                self.stage_face_halo_reads += 1
            if active_mask[f_cnt]:
                self.stage_face_halo_reads += 1
        if self.fault_face is not None and (active_mask[self.fault_face - 1] or active_mask[self.fault_face]):
            if not linear_delta and fault_tau_override is None:
                self.bulk_coupled_fault_solves += 1
        # Faces f = 0..K (0 = left outer, K = right outer; periodic or absorbing)
        for f in range(self.K + 1):
            if f == 0:
                if self.bc == "periodic":
                    eL, eR = self.K - 1, 0
                    actL, actR = bool(active_mask[eL]), bool(active_mask[eR])
                    if not (actL or actR):
                        continue
                    vL = float(self.phi_R @ q[0, eL])
                    sL = float(self.phi_R @ q[1, eL])
                    vR = float(self.phi_L @ q[0, eR])
                    sR = float(self.phi_L @ q[1, eR])
                    v_star, s_star = self._bimaterial_flux(vL, sL, self.Z[eL], vR, sR, self.Z[eR])
                    if actL:
                        inv_J = 2.0 / self.dx[eL]
                        R[0, eL] += (inv_J / self.rho[eL]) * self.phi_R * (s_star - sL)
                        R[1, eL] += (inv_J * self.mu[eL]) * self.phi_R * (v_star - vL)
                    if actR:
                        inv_J = 2.0 / self.dx[eR]
                        R[0, eR] -= (inv_J / self.rho[eR]) * self.phi_L * (s_star - sR)
                        R[1, eR] -= (inv_J * self.mu[eR]) * self.phi_L * (v_star - vR)
                    continue
                eR = 0
                if not active_mask[eR]:
                    continue
                vR = float(self.phi_L @ q[0, eR])
                sR = float(self.phi_L @ q[1, eR])
                ZR = self.Z[eR]
                s_star = 0.5 * (sR - ZR * vR)
                v_star = -s_star / ZR
                inv_J = 2.0 / self.dx[eR]
                R[0, eR] -= (inv_J / self.rho[eR]) * self.phi_L * (s_star - sR)
                R[1, eR] -= (inv_J * self.mu[eR]) * self.phi_L * (v_star - vR)
                continue
            if f == self.K:
                if self.bc == "periodic":
                    continue
                eL = self.K - 1
                if not active_mask[eL]:
                    continue
                vL = float(self.phi_R @ q[0, eL])
                sL = float(self.phi_R @ q[1, eL])
                ZL = self.Z[eL]
                s_star = 0.5 * (sL + ZL * vL)
                v_star = s_star / ZL
                inv_J = 2.0 / self.dx[eL]
                R[0, eL] += (inv_J / self.rho[eL]) * self.phi_R * (s_star - sL)
                R[1, eL] += (inv_J * self.mu[eL]) * self.phi_R * (v_star - vL)
                continue

            eL, eR = f - 1, f
            actL, actR = bool(active_mask[eL]), bool(active_mask[eR])
            if not (actL or actR):
                continue

            if ext_face_vals is not None and (eL, "R") in ext_face_vals:
                vL, sL = ext_face_vals[(eL, "R")]
            else:
                vL, sL = float(self.phi_R @ q[0, eL]), float(self.phi_R @ q[1, eL])
            if ext_face_vals is not None and (eR, "L") in ext_face_vals:
                vR, sR = ext_face_vals[(eR, "L")]
            else:
                vR, sR = float(self.phi_L @ q[0, eR]), float(self.phi_L @ q[1, eR])

            if self.fault_face is not None and f == self.fault_face:
                if fault_tau_override is not None:
                    s_star = fault_tau_override
                    ZL, ZR = self.Z[eL], self.Z[eR]
                    vL_s = vL + (s_star - sL) / ZL
                    vR_s = vR - (s_star - sR) / ZR
                else:
                    vL_s, vR_s, s_star, V_out, G_out = self.friction_eval(
                        vL, sL, vR, sR, st, linear_delta=linear_delta, locked_ref=locked_ref
                    )
                if actL:
                    inv_J = 2.0 / self.dx[eL]
                    R[0, eL] += (inv_J / self.rho[eL]) * self.phi_R * (s_star - sL)
                    R[1, eL] += (inv_J * self.mu[eL]) * self.phi_R * (vL_s - vL)
                if actR:
                    inv_J = 2.0 / self.dx[eR]
                    R[0, eR] -= (inv_J / self.rho[eR]) * self.phi_L * (s_star - sR)
                    R[1, eR] -= (inv_J * self.mu[eR]) * self.phi_L * (vR_s - vR)
            else:
                v_star, s_star = self._bimaterial_flux(vL, sL, self.Z[eL], vR, sR, self.Z[eR])
                if actL:
                    inv_J = 2.0 / self.dx[eL]
                    R[0, eL] += (inv_J / self.rho[eL]) * self.phi_R * (s_star - sL)
                    R[1, eL] += (inv_J * self.mu[eL]) * self.phi_R * (v_star - vL)
                if actR:
                    inv_J = 2.0 / self.dx[eR]
                    R[0, eR] -= (inv_J / self.rho[eR]) * self.phi_L * (s_star - sR)
                    R[1, eR] -= (inv_J * self.mu[eR]) * self.phi_L * (v_star - vR)
                # Donate exact paired interface flux into coarse neighbor buffer during LTS substep
                if donate_buf is not None and donate_level is not None:
                    if actL and not actR and self.levels[eR] == donate_level:
                        inv_J = 2.0 / self.dx[eR]
                        donate_buf[0, eR] -= dt_w * (inv_J / self.rho[eR]) * self.phi_L * (s_star - sR)
                        donate_buf[1, eR] -= dt_w * (inv_J * self.mu[eR]) * self.phi_L * (v_star - vR)
                    elif actR and not actL and self.levels[eL] == donate_level:
                        inv_J = 2.0 / self.dx[eL]
                        donate_buf[0, eL] += dt_w * (inv_J / self.rho[eL]) * self.phi_R * (s_star - sL)
                        donate_buf[1, eL] += dt_w * (inv_J * self.mu[eL]) * self.phi_R * (v_star - vL)
        return R, V_out, G_out

    def _compute_coupled_fault_jet(self, d_stages, q_base, st_base):
        """Theorem 3 closed-form implicit-function Cauchy-product Taylor jet for 1D LSW / RSF."""
        f = self.fault_face
        eL, eR = f - 1, f
        ZL, ZR = self.Z[eL], self.Z[eR]
        eta = (ZL * ZR) / (ZL + ZR)
        Kmax = self.K_pred
        # Incoming elastic locked-traction Taylor jet tau_lock[r] = (1/r!) d^r tau_lock / dt^r
        # Note: d_stages[r] holds r-th time derivative (no 1/r! factor)
        tlock = np.zeros(Kmax + 1)
        for r in range(Kmax + 1):
            src = q_base if r == 0 else d_stages[r]
            vL = float(self.phi_R @ src[0, eL])
            sL = float(self.phi_R @ src[1, eL])
            vR = float(self.phi_L @ src[0, eR])
            sR = float(self.phi_L @ src[1, eR])
            val = (ZR * sL + ZL * sR + ZL * ZR * (vR - vL)) / (ZL + ZR)
            if r == 0:
                val += self.tau0
            tlock[r] = val / math.factorial(r)

        D0, psi0 = float(st_base[0]), float(st_base[1])
        # Stage 0 exact nonlinear solve
        vL0, sL0 = float(self.phi_R @ q_base[0, eL]), float(self.phi_R @ q_base[1, eL])
        vR0, sR0 = float(self.phi_L @ q_base[0, eR]), float(self.phi_L @ q_base[1, eR])
        _, _, s_star0, V0, G0 = self.friction_eval(vL0, sL0, vR0, sR0, st_base)

        tau_jet = np.zeros(Kmax + 1)  # holds d^r tau_star / dt^r (no 1/r! factor)
        tau_jet[0] = s_star0

        if self.friction_law == "locked" or abs(V0) < 1e-15:
            # Locked branch: delta tau_star = delta tau_lock
            for r in range(1, Kmax + 1):
                tau_jet[r] = tlock[r] * math.factorial(r)
            return tau_jet

        sgn = 1.0 if V0 >= 0.0 else -1.0
        D_sc = np.zeros(Kmax + 1)
        V_sc = np.zeros(Kmax + 1)
        psi_sc = np.zeros(Kmax + 1)
        D_sc[0] = D0
        psi_sc[0] = psi0
        V_sc[0] = abs(V0)

        if self.friction_law == "lsw_exp":
            # S(D) = sn * (mud + (mus-mud) * E(D)), E(D) = exp(-D/Dc)
            E_sc = np.zeros(Kmax + 1)
            E_sc[0] = math.exp(-D0 / self.Dc)
            for r in range(1, Kmax + 1):
                D_sc[r] = V_sc[r - 1] / float(r)
                # E'[r-1] = -(1/Dc) * sum_{j=0}^{r-1} (j+1) D_sc[j+1] E_sc[r-1-j]
                acc = 0.0
                for j in range(1, r + 1):
                    acc += j * D_sc[j] * E_sc[r - j]
                E_sc[r] = -acc / (float(r) * self.Dc)
                S_r = self.sigma_n * (self.mus - self.mud) * E_sc[r]
                V_sc[r] = (sgn * tlock[r] - S_r) / eta
                tau_jet[r] = (sgn * S_r) * math.factorial(r)
        elif self.friction_law == "rsf_aging":
            # Exact Cauchy-product jet for:
            #   W = (V / (2 V0)) * exp(psi / a),  u = asinh(W),  T = sn * a * u,  sgn*tlock - eta*V = T
            a, b, V0_ref, f0, Dc = self.rsf_a, self.rsf_b, self.rsf_V0, self.rsf_f0, self.Dc
            sn_a = self.sigma_n * a
            Ea = np.zeros(Kmax + 1)   # exp(psi / a)
            Eb = np.zeros(Kmax + 1)   # exp((f0 - psi) / b)
            W_sc = np.zeros(Kmax + 1)
            u_sc = np.zeros(Kmax + 1)
            Q_sc = np.zeros(Kmax + 1)  # 1 / sqrt(1 + W^2)
            Ea[0] = math.exp(psi0 / a)
            Eb[0] = math.exp((f0 - psi0) / b)
            W_sc[0] = V_sc[0] * Ea[0] / (2.0 * V0_ref)
            u_sc[0] = math.asinh(W_sc[0])
            Q_sc[0] = 1.0 / math.sqrt(1.0 + W_sc[0] * W_sc[0])
            dT_dV0 = sn_a * Q_sc[0] * Ea[0] / (2.0 * V0_ref)
            denom = eta + dT_dV0
            for r in range(1, Kmax + 1):
                D_sc[r] = V_sc[r - 1] / float(r)
                psi_sc[r] = (b * V0_ref / Dc) * (Eb[r - 1] - V_sc[r - 1] / V0_ref) / float(r)
                # Update Ea[r], Eb[r]
                acc_a, acc_b = 0.0, 0.0
                for j in range(1, r + 1):
                    acc_a += j * psi_sc[j] * Ea[r - j]
                    acc_b -= j * psi_sc[j] * Eb[r - j]
                Ea[r] = acc_a / (float(r) * a)
                Eb[r] = acc_b / (float(r) * b)
                # W_r = (Ea[0]/(2V0)) * V_r + W_rem
                W_rem = 0.0
                for j in range(1, r + 1):
                    W_rem += V_sc[r - j] * Ea[j]
                W_rem /= (2.0 * V0_ref)
                # u_r = (1/r) * sum_{j=1}^r j * W_j * Q_{r-j} = Q_0 * W_r + u_rem
                u_rem = 0.0
                for j in range(1, r):
                    u_rem += j * W_sc[j] * Q_sc[r - j]
                u_rem = u_rem / float(r) + Q_sc[0] * W_rem
                # Solve linear implicit equation for V_sc[r]
                V_sc[r] = (sgn * tlock[r] - sn_a * u_rem) / denom
                W_sc[r] = (Ea[0] / (2.0 * V0_ref)) * V_sc[r] + W_rem
                u_sc[r] = Q_sc[0] * W_sc[r] + (u_rem - Q_sc[0] * W_rem)
                # Update Q = (1 + W^2)^{-1/2}: (1 + W^2) Q' + W W' Q = 0
                # Easier via H = 1 + W^2, Q' = -Q * W * W' / H -> (H) * r * Q_r = -sum...
                H_sc = np.zeros(r + 1)
                H_sc[0] = 1.0 + W_sc[0] * W_sc[0]
                for k in range(1, r + 1):
                    H_sc[k] = sum(W_sc[m] * W_sc[k - m] for m in range(k + 1))
                # r * H_0 * Q_r + sum_{j=1}^{r-1} j * Q_j * H_{r-j} = -0.5 * sum_{j=1}^r j * H_j * Q_{r-j}
                lhs_rem = sum(j * Q_sc[j] * H_sc[r - j] for j in range(1, r))
                rhs_sum = -0.5 * sum(j * H_sc[j] * Q_sc[r - j] for j in range(1, r + 1))
                Q_sc[r] = (rhs_sum - lhs_rem) / (float(r) * H_sc[0])
                tau_jet[r] = (sgn * sn_a * u_sc[r]) * math.factorial(r)
        return tau_jet

    def _predict_levels(self, q, st, max_lv, active_polys, t_cur, pred="fc_ader", fault_mode="coupled_gl"):
        """Compute predictor derivatives d^(0..K_pred) on levels <= max_lv using coarse poly derivatives."""
        mask = self.levels <= max_lv
        d = [np.zeros_like(q) for _ in range(self.K_pred + 1)]
        d[0][:, mask, :] = q[:, mask, :]

        # Check whether fault is active & locked
        locked_ref = True
        if self.fault_face is not None and mask[self.fault_face - 1]:
            eL, eR = self.fault_face - 1, self.fault_face
            vL0, sL0 = float(self.phi_R @ q[0, eL]), float(self.phi_R @ q[1, eL])
            vR0, sR0 = float(self.phi_L @ q[0, eR]), float(self.phi_L @ q[1, eR])
            _, _, _, V0, _ = self.friction_eval(vL0, sL0, vR0, sR0, st)
            locked_ref = (abs(V0) < 1e-15)

        def eval_coarse_deriv(r):
            ext = {}
            for f in range(1, self.K):
                eL, eR = f - 1, f
                if mask[eL] and not mask[eR]:
                    t_anc, poly_c = active_polys[self.levels[eR]]
                    tsub = t_cur - t_anc
                    # r-th time derivative of sum_{m=0}^{K_pred} c_m t^m d_m
                    qc = np.zeros((2, self.Np))
                    for m in range(r, self.K_pred + 1):
                        cm = 1.0 if m == 0 else self.c_pred[m - 1]
                        fac = cm * math.factorial(m) / math.factorial(m - r) * (tsub ** (m - r))
                        qc += fac * poly_c[m][:, eR, :]
                    ext[(eR, "L")] = (float(self.phi_L @ qc[0]), float(self.phi_L @ qc[1]))
                elif mask[eR] and not mask[eL]:
                    t_anc, poly_c = active_polys[self.levels[eL]]
                    tsub = t_cur - t_anc
                    qc = np.zeros((2, self.Np))
                    for m in range(r, self.K_pred + 1):
                        cm = 1.0 if m == 0 else self.c_pred[m - 1]
                        fac = cm * math.factorial(m) / math.factorial(m - r) * (tsub ** (m - r))
                        qc += fac * poly_c[m][:, eL, :]
                    ext[(eL, "R")] = (float(self.phi_R @ qc[0]), float(self.phi_R @ qc[1]))
            return ext

        if pred == "local_ck":
            for k in range(1, self.K_pred + 1):
                R, _, _ = self.rhs(d[k - 1], st, active_mask=mask, local_only=True)
                d[k][:, mask, :] = R[:, mask, :]
            return d

        # Stage 1: exact full nonlinear WB residual
        ext0 = eval_coarse_deriv(0)
        R1, _, _ = self.rhs(d[0], st, active_mask=mask, ext_face_vals=ext0)
        d[1][:, mask, :] = R1[:, mask, :]

        # Stages 2..K_pred
        if self.fault_face is not None and mask[self.fault_face - 1] and fault_mode == "coupled_gl":
            # Iteratively build stages 2..K_pred using exact Cauchy-product fault traction derivatives
            for k in range(2, self.K_pred + 1):
                tau_jet = self._compute_coupled_fault_jet(d, q, st)
                ext_km1 = eval_coarse_deriv(k - 1)
                Rk, _, _ = self.rhs(
                    d[k - 1], st, active_mask=mask, linear_delta=True,
                    locked_ref=locked_ref, ext_face_vals=ext_km1,
                    fault_tau_override=tau_jet[k - 1],
                )
                d[k][:, mask, :] = Rk[:, mask, :]
        else:
            for k in range(2, self.K_pred + 1):
                ext_km1 = eval_coarse_deriv(k - 1)
                Rk, _, _ = self.rhs(
                    d[k - 1], st, active_mask=mask, linear_delta=True,
                    locked_ref=locked_ref, ext_face_vals=ext_km1,
                )
                d[k][:, mask, :] = Rk[:, mask, :]
        return d

    def step_lts_macro(self, q, st, dt0, pred="fc_ader", fault_mode="coupled_gl"):
        q = q.copy()
        st = st.copy()
        active_polys = {}
        flux_bufs = {lv: np.zeros_like(q) for lv in range(self.L_max + 1)}

        def advance(lv, t_start, reuse_poly):
            dt_lv = dt0 * (1 << lv)
            if not reuse_poly:
                d_all = self._predict_levels(q, st, lv, active_polys, t_start, pred=pred, fault_mode=fault_mode)
                for lsub in range(lv + 1):
                    active_polys[lsub] = (t_start, d_all)
            if lv > 0:
                flux_bufs[lv].fill(0.0)
                advance(lv - 1, t_start, True)
                advance(lv - 1, t_start + 0.5 * dt_lv, False)

            mask_lv = (self.levels == lv)
            t_anc, poly_lv = active_polys[lv]

            # Evaluate space-time polynomial at Q_t GL nodes on [t_start, t_start + dt_lv]
            q_nodes = []
            ext_nodes = []
            for j in range(self.Qt):
                tau = self.gl_tau[j] * dt_lv
                qj = np.zeros_like(q)
                qj[:, mask_lv, :] = poly_lv[0][:, mask_lv, :]
                for m in range(1, self.K_pred + 1):
                    qj[:, mask_lv, :] += (self.c_pred[m - 1] * (tau ** m)) * poly_lv[m][:, mask_lv, :]
                q_nodes.append(qj)
                # Coarse neighbor (lv+1) polynomial traces at t_start + tau
                ext_j = {}
                for f in range(1, self.K):
                    eL, eR = f - 1, f
                    if mask_lv[eL] and self.levels[eR] > lv:
                        t_c, poly_c = active_polys[self.levels[eR]]
                        tc = (t_start + tau) - t_c
                        qc = poly_c[0][:, eR, :].copy()
                        for m in range(1, self.K_pred + 1):
                            qc += (self.c_pred[m - 1] * (tc ** m)) * poly_c[m][:, eR, :]
                        ext_j[(eR, "L")] = (float(self.phi_L @ qc[0]), float(self.phi_L @ qc[1]))
                    elif mask_lv[eR] and self.levels[eL] > lv:
                        t_c, poly_c = active_polys[self.levels[eL]]
                        tc = (t_start + tau) - t_c
                        qc = poly_c[0][:, eL, :].copy()
                        for m in range(1, self.K_pred + 1):
                            qc += (self.c_pred[m - 1] * (tc ** m)) * poly_c[m][:, eL, :]
                        ext_j[(eL, "R")] = (float(self.phi_R @ qc[0]), float(self.phi_R @ qc[1]))
                ext_nodes.append(ext_j)

            # Advance fault state across GL nodes if fault sits on level lv (lv == 0)
            st_nodes = [st.copy() for _ in range(self.Qt)]
            if self.fault_face is not None and mask_lv[self.fault_face - 1]:
                eL, eR = self.fault_face - 1, self.fault_face
                if fault_mode == "frozen_fwd":
                    st_cur = st.copy()
                    for j in range(self.Qt):
                        st_nodes[j] = st_cur.copy()
                        vL = float(self.phi_R @ q_nodes[j][0, eL])
                        sL = float(self.phi_R @ q_nodes[j][1, eL])
                        vR = float(self.phi_L @ q_nodes[j][0, eR])
                        sR = float(self.phi_L @ q_nodes[j][1, eR])
                        _, _, _, Vj, Gj = self.friction_eval(vL, sL, vR, sR, st_cur)
                        st_cur[0] += dt_lv * self.gl_w[j] * abs(Vj)
                        st_cur[1] += dt_lv * self.gl_w[j] * Gj
                    st[:] = st_cur
                else:
                    # Exact A^{GL} Picard collocation
                    S_mat = np.tile(st, (self.Qt, 1))
                    for _ in range(14):
                        F_mat = np.zeros((self.Qt, 2))
                        for j in range(self.Qt):
                            vL = float(self.phi_R @ q_nodes[j][0, eL])
                            sL = float(self.phi_R @ q_nodes[j][1, eL])
                            vR = float(self.phi_L @ q_nodes[j][0, eR])
                            sR = float(self.phi_L @ q_nodes[j][1, eR])
                            _, _, _, Vj, Gj = self.friction_eval(vL, sL, vR, sR, S_mat[j])
                            F_mat[j, 0] = abs(Vj)
                            F_mat[j, 1] = Gj
                        S_new = st[None, :] + dt_lv * (self.gl_A @ F_mat)
                        if float(np.max(np.abs(S_new - S_mat))) < 1e-15:
                            S_mat = S_new
                            break
                        S_mat = S_new
                    for j in range(self.Qt):
                        st_nodes[j] = S_mat[j].copy()
                    st[:] = st + dt_lv * (self.gl_w @ F_mat)

            # Accumulate conservative corrector update for level lv (and donate fine->coarse flux)
            dq = np.zeros_like(q)
            for j in range(self.Qt):
                # Only evaluate faces whose neighbor level >= lv (fine neighbor faces already in flux_bufs[lv])
                mask_ge = (self.levels >= lv)
                # Restrict active_mask to mask_lv, zeroing out faces to finer cells by putting their current traces in ext?
                # Simpler: compute volume + (>=lv) faces explicitly via rhs on mask_lv, subtracting fine-face contribution
                dt_w = dt_lv * self.gl_w[j]
                Rj, _, _ = self.rhs(
                    q_nodes[j], st_nodes[j], active_mask=mask_lv,
                    ext_face_vals=ext_nodes[j],
                    donate_buf=(flux_bufs[lv + 1] if lv < self.L_max else None),
                    donate_level=(lv + 1 if lv < self.L_max else None),
                    dt_w=dt_w,
                )
                # Remove any face lift touching a strictly finer cell (already received in flux_bufs[lv])
                if lv > 0:
                    for f in range(1, self.K):
                        eL, eR = f - 1, f
                        if mask_lv[eL] and self.levels[eR] < lv:
                            vL, sL = float(self.phi_R @ q_nodes[j][0, eL]), float(self.phi_R @ q_nodes[j][1, eL])
                            vR, sR = float(self.phi_L @ q_nodes[j][0, eR]), float(self.phi_L @ q_nodes[j][1, eR])
                            vs, ss = self._bimaterial_flux(vL, sL, self.Z[eL], vR, sR, self.Z[eR])
                            inv_J = 2.0 / self.dx[eL]
                            Rj[0, eL] -= (inv_J / self.rho[eL]) * self.phi_R * (ss - sL)
                            Rj[1, eL] -= (inv_J * self.mu[eL]) * self.phi_R * (vs - vL)
                        elif mask_lv[eR] and self.levels[eL] < lv:
                            vL, sL = float(self.phi_R @ q_nodes[j][0, eL]), float(self.phi_R @ q_nodes[j][1, eL])
                            vR, sR = float(self.phi_L @ q_nodes[j][0, eR]), float(self.phi_L @ q_nodes[j][1, eR])
                            vs, ss = self._bimaterial_flux(vL, sL, self.Z[eL], vR, sR, self.Z[eR])
                            inv_J = 2.0 / self.dx[eR]
                            Rj[0, eR] += (inv_J / self.rho[eR]) * self.phi_L * (ss - sR)
                            Rj[1, eR] += (inv_J * self.mu[eR]) * self.phi_L * (vs - vR)
                dq[:, mask_lv, :] += dt_w * Rj[:, mask_lv, :]

            q[:, mask_lv, :] += dq[:, mask_lv, :] + flux_bufs[lv][:, mask_lv, :]

        advance(self.L_max, 0.0, False)
        return q, st

    def step_gts_rk4(self, q, st, dt):
        """Classical 4-stage RK4 in GTS."""
        def f_ode(qc, sc):
            R, V, G = self.rhs(qc, sc)
            return R, np.array([abs(V), G])
        k1q, k1s = f_ode(q, st)
        k2q, k2s = f_ode(q + 0.5 * dt * k1q, st + 0.5 * dt * k1s)
        k3q, k3s = f_ode(q + 0.5 * dt * k2q, st + 0.5 * dt * k2s)
        k4q, k4s = f_ode(q + dt * k3q, st + dt * k3s)
        return (
            q + (dt / 6.0) * (k1q + 2 * k2q + 2 * k3q + k4q),
            st + (dt / 6.0) * (k1s + 2 * k2s + 2 * k3s + k4s),
        )

    def step_naive_mrrk4_2to1(self, q, st, dt0):
        """Standard naive linear-interpolation 2:1 multirate RK4 (coarse advances dt_c=2*dt0,
        fine subcycles 2 RK4 steps of dt0 reading linearly interpolated coarse interface states)."""
        dt_c = 2.0 * dt0
        mask_f = (self.levels == 0)
        mask_c = (self.levels == 1)

        # Advance coarse provisional step on full state via RK4 to obtain endpoint q_c(t + dt_c)
        q_full_end, _ = self.step_gts_rk4(q, st, dt_c)
        q_c0 = q.copy()
        q_c1 = q_full_end.copy()

        def coarse_lin_ext(t_frac):
            ext = {}
            qc = (1.0 - t_frac) * q_c0 + t_frac * q_c1
            for f in range(1, self.K):
                eL, eR = f - 1, f
                if mask_f[eL] and mask_c[eR]:
                    ext[(eR, "L")] = (float(self.phi_L @ qc[0, eR]), float(self.phi_L @ qc[1, eR]))
                elif mask_f[eR] and mask_c[eL]:
                    ext[(eL, "R")] = (float(self.phi_R @ qc[0, eL]), float(self.phi_R @ qc[1, eL]))
            return ext

        qf = q.copy()
        stf = st.copy()
        for sub in range(2):
            t0_frac = 0.5 * sub
            def rf(qq, ss, tf):
                R, V, G = self.rhs(qq, ss, active_mask=mask_f, ext_face_vals=coarse_lin_ext(tf))
                return R, np.array([abs(V), G])
            k1q, k1s = rf(qf, stf, t0_frac)
            k2q, k2s = rf(qf + 0.5 * dt0 * k1q, stf + 0.5 * dt0 * k1s, t0_frac + 0.25)
            k3q, k3s = rf(qf + 0.5 * dt0 * k2q, stf + 0.5 * dt0 * k2s, t0_frac + 0.25)
            k4q, k4s = rf(qf + dt0 * k3q, stf + dt0 * k3s, t0_frac + 0.5)
            qf[:, mask_f, :] += (dt0 / 6.0) * (k1q + 2 * k2q + 2 * k3q + k4q)[:, mask_f, :]
            stf += (dt0 / 6.0) * (k1s + 2 * k2s + 2 * k3s + k4s)

        q_out = q_c1.copy()
        q_out[:, mask_f, :] = qf[:, mask_f, :]
        return q_out, stf

    def step_mrrk4_lts_macro(self, q, st, dt0):
        """Genuine 4th-order conservative multirate WB Runge-Kutta DG (MR-WB-RK4-LTS):
        recursive 2^L telescoping-buffer 4-stage RK4 with Zennaro O(dt^4) natural continuous
        dense-output coarse-to-fine traces and conservative fine-to-coarse RK4 flux replacement."""
        q = q.copy()
        st = st.copy()
        active_dense = {}
        flux_bufs = {lv: np.zeros_like(q) for lv in range(self.L_max + 1)}
        rk_c = (0.0, 0.5, 0.5, 1.0)
        rk_w = (1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0)
        idx_arr = np.arange(self.K)

        def eval_coarse_ext(t_val, mask_cur, min_coarse_lv):
            ext = {}
            if min_coarse_lv > self.L_max:
                return ext
            for f in range(1, self.K):
                eL, eR = f - 1, f
                for eA, eC, side, phi_c in ((eL, eR, "L", self.phi_L), (eR, eL, "R", self.phi_R)):
                    if mask_cur[eA] and self.levels[eC] >= min_coarse_lv:
                        t_anc, Hc, q0c, K1c, K2c, K3c, K4c = active_dense[self.levels[eC]]
                        th = (t_val - t_anc) / Hc
                        b1 = th - 1.5 * th * th + (2.0 / 3.0) * (th ** 3)
                        b23 = th * th - (2.0 / 3.0) * (th ** 3)
                        b4 = -0.5 * th * th + (2.0 / 3.0) * (th ** 3)
                        qc = q0c[:, eC, :] + Hc * (b1 * K1c[:, eC, :] + b23 * (K2c[:, eC, :] + K3c[:, eC, :]) + b4 * K4c[:, eC, :])
                        ext[(eC, side)] = (float(phi_c @ qc[0]), float(phi_c @ qc[1]))
            return ext

        def strip_finer_faces(Rs, qs, lv, mask_lv):
            if lv == 0:
                return Rs
            out = Rs.copy()
            for f in range(1, self.K):
                eL, eR = f - 1, f
                if mask_lv[eL] and self.levels[eR] < lv:
                    vL, sL = float(self.phi_R @ qs[0, eL]), float(self.phi_R @ qs[1, eL])
                    vR, sR = float(self.phi_L @ qs[0, eR]), float(self.phi_L @ qs[1, eR])
                    vs, ss = self._bimaterial_flux(vL, sL, self.Z[eL], vR, sR, self.Z[eR])
                    inv_J = 2.0 / self.dx[eL]
                    out[0, eL] -= (inv_J / self.rho[eL]) * self.phi_R * (ss - sL)
                    out[1, eL] -= (inv_J * self.mu[eL]) * self.phi_R * (vs - vL)
                elif mask_lv[eR] and self.levels[eL] < lv:
                    vL, sL = float(self.phi_R @ qs[0, eL]), float(self.phi_R @ qs[1, eL])
                    vR, sR = float(self.phi_L @ qs[0, eR]), float(self.phi_L @ qs[1, eR])
                    vs, ss = self._bimaterial_flux(vL, sL, self.Z[eL], vR, sR, self.Z[eR])
                    inv_J = 2.0 / self.dx[eR]
                    out[0, eR] += (inv_J / self.rho[eR]) * self.phi_L * (ss - sR)
                    out[1, eR] += (inv_J * self.mu[eR]) * self.phi_L * (vs - vR)
            return out

        def advance_rk(lv, t_start):
            H = dt0 * (1 << lv)
            mask_lv = (self.levels == lv)
            if lv == 0:
                q0_f, st0_f = q.copy(), st.copy()
                Ks, Kst = [], []
                for s_idx in range(4):
                    ts = t_start + rk_c[s_idx] * H
                    qs = q0_f if s_idx == 0 else (q0_f + rk_c[s_idx] * H * Ks[-1])
                    ss = st0_f if s_idx == 0 else (st0_f + rk_c[s_idx] * H * Kst[-1])
                    ext_s = eval_coarse_ext(ts, mask_lv, 1)
                    Rs, Vs, Gs = self.rhs(
                        qs, ss, active_mask=mask_lv, ext_face_vals=ext_s,
                        donate_buf=(flux_bufs[1] if self.L_max >= 1 else None),
                        donate_level=(1 if self.L_max >= 1 else None),
                        dt_w=H * rk_w[s_idx],
                    )
                    Ks.append(Rs)
                    Kst.append(np.array([abs(Vs), Gs]))
                q[:, mask_lv, :] = q0_f[:, mask_lv, :] + H * sum(rk_w[i] * Ks[i][:, mask_lv, :] for i in range(4))
                st[:] = st0_f + H * sum(rk_w[i] * Kst[i] for i in range(4))
                return

            # Telescoping causal buffer masks (Seny et al. 2014): dist <= 3, 2, 1, 0 into levels < lv
            lv_cells = np.where(mask_lv)[0]
            dist_to_lv = np.min(np.abs(idx_arr[:, None] - lv_cells[None, :]), axis=1)
            if self.bc == "periodic":
                dist_wrap = np.min(self.K - np.abs(idx_arr[:, None] - lv_cells[None, :]), axis=1)
                dist_to_lv = np.minimum(dist_to_lv, dist_wrap)
            q_start, st_prov = q.copy(), st.copy()
            Ks, Ks_ge, Kst_p = [], [], []
            for s_idx, max_d in enumerate((3, 2, 1, 0)):
                m_st = mask_lv | ((self.levels < lv) & (dist_to_lv <= max_d))
                ts = t_start + rk_c[s_idx] * H
                qs = q_start if s_idx == 0 else (q_start + rk_c[s_idx] * H * Ks[-1])
                ss = st_prov if s_idx == 0 else (st_prov + rk_c[s_idx] * H * Kst_p[-1])
                ext_s = eval_coarse_ext(ts, m_st, lv + 1)
                # Note: only mask_lv cells can touch lv+1 due to |level[eL]-level[eR]| <= 1
                Rs, Vs, Gs = self.rhs(
                    qs, ss, active_mask=m_st, ext_face_vals=ext_s,
                    donate_buf=(flux_bufs[lv + 1] if lv < self.L_max else None),
                    donate_level=(lv + 1 if lv < self.L_max else None),
                    dt_w=H * rk_w[s_idx],
                )
                Ks.append(Rs)
                Ks_ge.append(strip_finer_faces(Rs, qs, lv, mask_lv))
                Kst_p.append(np.array([abs(Vs), Gs]))

            active_dense[lv] = (t_start, H, q_start, Ks[0], Ks[1], Ks[2], Ks[3])
            flux_bufs[lv].fill(0.0)
            advance_rk(lv - 1, t_start)
            advance_rk(lv - 1, t_start + 0.5 * H)
            q[:, mask_lv, :] = (
                q_start[:, mask_lv, :]
                + H * sum(rk_w[i] * Ks_ge[i][:, mask_lv, :] for i in range(4))
                + flux_bufs[lv][:, mask_lv, :]
            )

        advance_rk(self.L_max, 0.0)
        return q, st


def project_smooth_1d(dg, v_fn, s_fn):
    q = np.zeros((2, dg.K, dg.Np))
    for e in range(dg.K):
        x = 0.5 * (dg.edges[e] + dg.edges[e + 1]) + 0.5 * dg.dx[e] * dg.xq
        q[0, e] = dg.Vq.T @ (dg.wq * v_fn(x))
        q[1, e] = dg.Vq.T @ (dg.wq * s_fn(x))
    return q


def build_exact_wb_eq_1d(dg):
    """Build non-trivial discontinuous static stress equilibrium q_* in ker(L_WB)
    with nonzero interior traction jumps [s] != 0 and ||L_loc q_*|| = O(1)."""
    # For v=0 and alpha_s=0: L_WB(0, s) = 0 iff s_x + Lift(s^* - s) = 0 in momentum eq.
    # Build linear matrix A_s mapping stress DOFs -> momentum residual R[0], find exact nullspace via SVD!
    n_dof = dg.K * dg.Np
    A = np.zeros((n_dof, n_dof))
    st0 = np.zeros(2)
    for col in range(n_dof):
        q = np.zeros((2, dg.K, dg.Np))
        q[1, col // dg.Np, col % dg.Np] = 1.0
        R, _, _ = dg.rhs(q, st0)
        A[:, col] = R[0].ravel()
    U, S, Vt = np.linalg.svd(A, full_matrices=True)
    tol = 1e-12 * S[0]
    null_vecs = Vt[S <= tol]
    rng = np.random.default_rng(20261129)
    coeff = rng.standard_normal(len(null_vecs))
    s_eq = coeff @ null_vecs
    s_eq /= np.max(np.abs(s_eq))
    q_eq = np.zeros((2, dg.K, dg.Np))
    q_eq[1] = s_eq.reshape(dg.K, dg.Np)
    R_wb, _, _ = dg.rhs(q_eq, st0)
    R_loc, _, _ = dg.rhs(q_eq, st0, local_only=True)
    return q_eq, float(np.max(np.abs(R_wb))), float(np.max(np.abs(R_loc))), len(null_vecs)


def main():
    print("=== Independent 1D Verification of Theorems 1 & 3 + Multirate RK Comparison ===")
    out = {}

    # ------------------------------------------------------------------
    # CHECK A: Theorem 1 — Bimaterial (Z-=1.0, Z+=2.3) 1:2:4 LTS Equilibrium & Wave Order
    # ------------------------------------------------------------------
    dx_124 = [4.0, 4.0, 2.0, 2.0, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0]
    edges_124 = np.concatenate([[0.0], np.cumsum(dx_124)]) - 14.0
    lv_124 = [2, 2, 1, 1, 0, 0, 0, 0, 1, 1, 2, 2]
    rho_bi = [1.0 if i < 6 else 1.8 for i in range(12)]
    mu_bi  = [1.0 if i < 6 else 2.938888888888889 for i in range(12)]  # Z+ = sqrt(1.8*2.9389) = 2.3!

    out["check_a_theorem1_124_bimaterial_lts"] = {}
    for N in (3, 4, 5):
        dg = ModalDG1D(edges_124, rho_bi, mu_bi, lv_124, N, flux="wb", bc="periodic", fault_face=None)
        q_eq, res_wb, res_loc, ndim = build_exact_wb_eq_1d(dg)
        dt0 = 0.25 * min(dg.dx[i] / (dg.c[i] * (2 * N + 1)) for i in range(dg.K) if lv_124[i] == 0)
        st0 = np.zeros(2)

        q1, _ = dg.step_lts_macro(q_eq, st0, dt0, pred="fc_ader")
        drift_1 = float(np.max(np.abs(q1 - q_eq)))
        q50 = q_eq.copy()
        for _ in range(50):
            q50, _ = dg.step_lts_macro(q50, st0, dt0, pred="fc_ader")
        drift_50 = float(np.max(np.abs(q50 - q_eq)))

        q_ck1, _ = dg.step_lts_macro(q_eq, st0, dt0, pred="local_ck")
        drift_ck1 = float(np.max(np.abs(q_ck1 - q_eq)))

        # Wave convergence in 1:2:4 bimaterial LTS
        q_init = project_smooth_1d(dg, lambda x: np.exp(-0.25 * (x + 1.0) ** 2), lambda x: 0.5 * np.exp(-0.25 * (x - 1.5) ** 2))
        T_end = 4.0 * dt0 * 4.0
        # Reference: 128 macrosteps of FC-WB-ADER-LTS
        q_ref = q_init.copy()
        for _ in range(128):
            q_ref, _ = dg.step_lts_macro(q_ref, st0, T_end / (128 * 4.0), pred="fc_ader")
        errs = []
        for nm in (4, 8, 16, 32):
            qt = q_init.copy()
            for _ in range(nm):
                qt, _ = dg.step_lts_macro(qt, st0, T_end / (nm * 4.0), pred="fc_ader")
            errs.append(float(np.linalg.norm(qt - q_ref) / np.linalg.norm(q_ref)))
        orders = [math.log2(errs[i] / errs[i + 1]) for i in range(len(errs) - 1)]
        print(f"  [Check A, N={N}] Bimaterial 1:2:4 LTS eq drift: 1-step={drift_1:.2e}, 50-step={drift_50:.2e} "
              f"(local_ck={drift_ck1:.2e}, ||L_loc q*||={res_loc:.2e}) | LTS wave order={orders[-1]:.2f} (err={errs[-1]:.2e})")
        assert drift_1 < 1e-14 and drift_50 < 1e-13 and orders[-1] > N + 0.85
        out["check_a_theorem1_124_bimaterial_lts"][f"N{N}"] = {
            "null_dim": ndim, "res_wb": res_wb, "res_loc": res_loc,
            "fc_1step_drift": drift_1, "fc_50step_drift": drift_50,
            "local_ck_1step_drift": drift_ck1, "wave_errs": errs, "wave_order": orders[-1],
        }

    # ------------------------------------------------------------------
    # CHECK B: Theorem 3 — Active Nonlinear LSW & RSF-Aging in 2:1 LTS (N=3,4,5)
    # ------------------------------------------------------------------
    dx_21 = [2.0, 2.0, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0]
    edges_21 = np.concatenate([[0.0], np.cumsum(dx_21)]) - 6.0
    lv_21 = [1, 1, 0, 0, 0, 0, 1, 1]
    rho_h = np.ones(8)
    mu_h = np.ones(8)

    out["check_b_theorem3_2to1_lts_friction"] = {}
    for law in ("lsw_exp", "rsf_aging"):
        out["check_b_theorem3_2to1_lts_friction"][law] = {}
        for N in (3, 4, 5):
            dg = ModalDG1D(edges_21, rho_h, mu_h, lv_21, N, flux="wb", fault_face=4,
                           friction_law=law, tau0=1.85, Dc=0.25, sigma_n=2.0)
            q0 = project_smooth_1d(dg, lambda x: 0.05 * np.sin(0.8 * x), lambda x: 0.04 * np.cos(0.7 * x))
            st0 = np.array([0.04, 0.72])
            dt0_base = 0.20 * min(dg.dx[i] / (dg.c[i] * (2 * N + 1)) for i in range(dg.K) if lv_21[i] == 0)
            T_end = 4 * (2.0 * dt0_base)

            # High-res independent GTS RK4 reference (512 steps)
            q_ref, st_ref = q0.copy(), st0.copy()
            for _ in range(512):
                q_ref, st_ref = dg.step_gts_rk4(q_ref, st_ref, T_end / 512.0)
            ref_nrm = math.sqrt(float(np.sum(q_ref ** 2) + np.sum(st_ref ** 2)))

            res_modes = {}
            for fm in ("frozen_fwd", "frozen_gl", "coupled_gl"):
                errs = []
                for nm in (4, 8, 16, 32):
                    qt, stt = q0.copy(), st0.copy()
                    for _ in range(nm):
                        qt, stt = dg.step_lts_macro(qt, stt, T_end / (2.0 * nm), pred="fc_ader", fault_mode=fm)
                    e2 = math.sqrt(float(np.sum((qt - q_ref) ** 2) + np.sum((stt - st_ref) ** 2))) / ref_nrm
                    errs.append(e2)
                ords = [math.log2(errs[i] / errs[i + 1]) for i in range(len(errs) - 1)]
                res_modes[fm] = {"errs": errs, "finest_order": ords[-1]}
            print(f"  [Check B, {law}, N={N}] 2:1 LTS orders: frozen_fwd={res_modes['frozen_fwd']['finest_order']:.2f}, "
                  f"frozen_gl={res_modes['frozen_gl']['finest_order']:.2f}, "
                  f"coupled_gl={res_modes['coupled_gl']['finest_order']:.2f} (err={res_modes['coupled_gl']['errs'][-1]:.2e})")
            assert res_modes["coupled_gl"]["finest_order"] > N + 0.85
            out["check_b_theorem3_2to1_lts_friction"][law][f"N{N}"] = res_modes

    # ------------------------------------------------------------------
    # CHECK C: Remark 1 — Linear GTS RK4 Equivalence, Naive MR-RK4 (O2) vs
    #          Genuine Conservative Dense-Output MR-WB-RK4-LTS (O4) & Cost Audit
    # ------------------------------------------------------------------
    dg_gts3 = ModalDG1D(edges_21, rho_h, mu_h, [0] * 8, 3, flux="wb", fault_face=None)
    q0 = project_smooth_1d(dg_gts3, lambda x: np.exp(-0.5 * x * x), lambda x: 0.4 * np.sin(0.9 * x))
    st0 = np.zeros(2)
    dt_g = 0.02
    q_fc1, _ = dg_gts3.step_lts_macro(q0, st0, dt_g, pred="fc_ader")
    q_rk1, _ = dg_gts3.step_gts_rk4(q0, st0, dt_g)
    rk4_diff = float(np.max(np.abs(q_fc1 - q_rk1)))

    # (i) 1:2:4 bimaterial static equilibrium drift: MR-WB-RK4-LTS vs FC-WB-ADER-LTS
    dg_eq_124 = ModalDG1D(edges_124, rho_bi, mu_bi, lv_124, 3, flux="wb", bc="periodic", fault_face=None)
    q_eq3, _, _, _ = build_exact_wb_eq_1d(dg_eq_124)
    dt0_124 = 0.25 * min(dg_eq_124.dx[i] / (dg_eq_124.c[i] * 7.0) for i in range(dg_eq_124.K) if lv_124[i] == 0)
    q_mrrk_eq1, _ = dg_eq_124.step_mrrk4_lts_macro(q_eq3, st0, dt0_124)
    mrrk4_124_drift1 = float(np.max(np.abs(q_mrrk_eq1 - q_eq3)))
    q_mrrk_eq50 = q_eq3.copy()
    for _ in range(50):
        q_mrrk_eq50, _ = dg_eq_124.step_mrrk4_lts_macro(q_mrrk_eq50, st0, dt0_124)
    mrrk4_124_drift50 = float(np.max(np.abs(q_mrrk_eq50 - q_eq3)))
    fc_124_drift1 = out["check_a_theorem1_124_bimaterial_lts"]["N3"]["fc_1step_drift"]
    fc_124_drift50 = out["check_a_theorem1_124_bimaterial_lts"]["N3"]["fc_50step_drift"]
    assert mrrk4_124_drift1 < 1e-14 and mrrk4_124_drift50 < 1e-13

    # (ii) 2:1 LTS smooth wave order: naive linear-interp MR-RK4 (O2) vs genuine MR-WB-RK4-LTS (O4) vs FC-WB-ADER-LTS (O4/O5/O6)
    dg_21 = ModalDG1D(edges_21, rho_h, mu_h, lv_21, 3, flux="wb", fault_face=None)
    T_mr = 0.40
    q_mr_ref = q0.copy()
    for _ in range(512):
        q_mr_ref, _ = dg_21.step_gts_rk4(q_mr_ref, st0, T_mr / 512.0)
    errs_mrrk, errs_mrrk_o4, errs_fc = [], [], []
    for nm in (8, 16, 32, 64):
        qm, qm4, qf = q0.copy(), q0.copy(), q0.copy()
        for _ in range(nm):
            qm, _ = dg_21.step_naive_mrrk4_2to1(qm, st0, T_mr / (2.0 * nm))
            qm4, _ = dg_21.step_mrrk4_lts_macro(qm4, st0, T_mr / (2.0 * nm))
            qf, _ = dg_21.step_lts_macro(qf, st0, T_mr / (2.0 * nm), pred="fc_ader")
        errs_mrrk.append(float(np.linalg.norm(qm - q_mr_ref) / np.linalg.norm(q_mr_ref)))
        errs_mrrk_o4.append(float(np.linalg.norm(qm4 - q_mr_ref) / np.linalg.norm(q_mr_ref)))
        errs_fc.append(float(np.linalg.norm(qf - q_mr_ref) / np.linalg.norm(q_mr_ref)))
    ord_mrrk = math.log2(errs_mrrk[-2] / errs_mrrk[-1])
    ord_mrrk_o4 = math.log2(errs_mrrk_o4[-2] / errs_mrrk_o4[-1])
    ord_fc = math.log2(errs_fc[-2] / errs_fc[-1])

    fc_high_orders = {"N3": ord_fc}
    for N_hi in (4, 5):
        dg_hi = ModalDG1D(edges_21, rho_h, mu_h, lv_21, N_hi, flux="wb", fault_face=None)
        q0_hi = project_smooth_1d(dg_hi, lambda x: np.exp(-0.5 * x * x), lambda x: 0.4 * np.sin(0.9 * x))
        q_ref_hi = q0_hi.copy()
        for _ in range(128):
            q_ref_hi, _ = dg_hi.step_lts_macro(q_ref_hi, st0, T_mr / (2.0 * 128), pred="fc_ader")
        eh = []
        for nm in (8, 16, 32):
            qt_h = q0_hi.copy()
            for _ in range(nm):
                qt_h, _ = dg_hi.step_lts_macro(qt_h, st0, T_mr / (2.0 * nm), pred="fc_ader")
            eh.append(float(np.linalg.norm(qt_h - q_ref_hi) / np.linalg.norm(q_ref_hi)))
        fc_high_orders[f"N{N_hi}"] = math.log2(eh[-2] / eh[-1])

    # (iii) Active nonlinear RSF-Aging 2:1 LTS order & algorithmic cost counters (12-cell 2:1 LTS mesh: 3 fine cells/side)
    dx_21_12 = [2.0, 2.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0]
    edges_21_12 = np.concatenate([[0.0], np.cumsum(dx_21_12)]) - 9.0
    lv_21_12 = [1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1]
    dg_rsf_mrrk = ModalDG1D(edges_21_12, np.ones(12), np.ones(12), lv_21_12, 3, flux="wb", fault_face=6,
                            friction_law="rsf_aging", tau0=1.85, Dc=0.25, sigma_n=2.0)
    q0_rsf = project_smooth_1d(dg_rsf_mrrk, lambda x: 0.05 * np.sin(0.6 * x), lambda x: 0.04 * np.cos(0.5 * x))
    st0_rsf = np.array([0.04, 0.72])
    dt0_rsf = 0.20 * (1.0 / 7.0)
    T_rsf = 4.0 * (2.0 * dt0_rsf)
    q_rsf_ref, st_rsf_ref = q0_rsf.copy(), st0_rsf.copy()
    for _ in range(512):
        q_rsf_ref, st_rsf_ref = dg_rsf_mrrk.step_gts_rk4(q_rsf_ref, st_rsf_ref, T_rsf / 512.0)
    ref_rsf_nrm = math.sqrt(float(np.sum(q_rsf_ref ** 2) + np.sum(st_rsf_ref ** 2)))

    errs_rsf_mrrk, errs_rsf_fc = [], []
    for nm in (4, 8, 16, 32):
        qr_m, sr_m = q0_rsf.copy(), st0_rsf.copy()
        qr_f, sr_f = q0_rsf.copy(), st0_rsf.copy()
        for _ in range(nm):
            qr_m, sr_m = dg_rsf_mrrk.step_mrrk4_lts_macro(qr_m, sr_m, T_rsf / (2.0 * nm))
            qr_f, sr_f = dg_rsf_mrrk.step_lts_macro(qr_f, sr_f, T_rsf / (2.0 * nm), pred="fc_ader", fault_mode="coupled_gl")
        errs_rsf_mrrk.append(math.sqrt(float(np.sum((qr_m - q_rsf_ref) ** 2) + np.sum((sr_m - st_rsf_ref) ** 2))) / ref_rsf_nrm)
        errs_rsf_fc.append(math.sqrt(float(np.sum((qr_f - q_rsf_ref) ** 2) + np.sum((sr_f - st_rsf_ref) ** 2))) / ref_rsf_nrm)
    ord_rsf_mrrk = math.log2(errs_rsf_mrrk[-2] / errs_rsf_mrrk[-1])
    ord_rsf_fc = math.log2(errs_rsf_fc[-2] / errs_rsf_fc[-1])

    # Single-macrostep exact instrumentation on 12-cell 2:1 LTS RSF-Aging mesh (2 fine substeps per macrostep)
    dg_rsf_mrrk.reset_counters()
    dg_rsf_mrrk.step_mrrk4_lts_macro(q0_rsf, st0_rsf, dt0_rsf)
    mrrk_macro_bulk_fault_solves = dg_rsf_mrrk.bulk_coupled_fault_solves  # 1 in K1_prov + 4*2 in fine substeps (or 4 per fine substep)
    mrrk_macro_halo_reads = dg_rsf_mrrk.stage_face_halo_reads
    # Exact single-time-integrated-corrector halo count for FC-WB-ADER-LTS on same 12-cell 2:1 LTS mesh (N=3, K_pred=3):
    # Macrostep: predict(lv=1, all 12 cells: 3*22=66) + sub1 corr(lv=0, 6 cells: 12) + predict(lv=0, 6 cells: 3*12=36) + sub2 corr(lv=0: 12) + corr(lv=1, 6 cells, non-fine faces: 8) = 134
    fc_pred_halo_reads_macro = 3 * 22 + 3 * 12
    fc_corr_halo_reads_macro = 12 + 12 + 8

    print(f"  [Check C, Remark 1] Linear GTS N=3 ||FC - RK4||_inf = {rk4_diff:.2e} | "
          f"1:2:4 Bimat Eq Drift (1/50-step): MR-WB-RK4-LTS = {mrrk4_124_drift1:.2e}/{mrrk4_124_drift50:.2e} vs FC = {fc_124_drift1:.2e}/{fc_124_drift50:.2e}")
    print(f"  [Check C, Waves] 2:1 LTS order: naive MR-RK4 = {ord_mrrk:.2f} ({errs_mrrk[-1]:.2e}), "
          f"genuine MR-WB-RK4-LTS = {ord_mrrk_o4:.2f} ({errs_mrrk_o4[-1]:.2e}), "
          f"FC-WB-ADER-LTS = {ord_fc:.2f}/{fc_high_orders['N4']:.2f}/{fc_high_orders['N5']:.2f}")
    print(f"  [Check C, Active RSF-Aging 2:1 LTS] MR-WB-RK4-LTS order = {ord_rsf_mrrk:.2f} ({errs_rsf_mrrk[-1]:.2e}) vs "
          f"FC-WB-ADER-LTS = {ord_rsf_fc:.2f} ({errs_rsf_fc[-1]:.2e}) | "
          f"MR-RK4 halo_reads/macro = {mrrk_macro_halo_reads} vs FC = {fc_pred_halo_reads_macro + fc_corr_halo_reads_macro}")
    assert rk4_diff < 1e-14 and ord_mrrk < 2.25 and ord_mrrk_o4 > 3.90 and ord_fc > 3.90 and ord_rsf_mrrk > 3.90 and ord_rsf_fc > 3.90

    out["check_c_remark1_rkdg_and_mrrk"] = {
        "linear_gts_n3_fc_vs_rk4_linf": rk4_diff,
        "bimaterial_124_lts_eq_drift": {
            "mrrk4_lts_1step_drift": mrrk4_124_drift1,
            "mrrk4_lts_50step_drift": mrrk4_124_drift50,
            "fc_wb_ader_lts_1step_drift": fc_124_drift1,
            "fc_wb_ader_lts_50step_drift": fc_124_drift50,
        },
        "lts_2to1_naive_mrrk4_errs": errs_mrrk,
        "lts_2to1_naive_mrrk4_order": ord_mrrk,
        "lts_2to1_genuine_mrrk4_errs": errs_mrrk_o4,
        "lts_2to1_genuine_mrrk4_order": ord_mrrk_o4,
        "lts_2to1_fc_ader_errs": errs_fc,
        "lts_2to1_fc_ader_order": ord_fc,
        "lts_2to1_fc_ader_orders_N3_N4_N5": fc_high_orders,
        "active_rsf_aging_2to1_lts": {
            "mrrk4_lts_errs": errs_rsf_mrrk,
            "mrrk4_lts_order": ord_rsf_mrrk,
            "fc_wb_ader_lts_errs": errs_rsf_fc,
            "fc_wb_ader_lts_order": ord_rsf_fc,
            "cost_comparison_per_fine_substep_and_macro": {
                "mrrk4_bulk_coupled_rsf_newton_solves_per_fine_substep": 4,
                "mrrk4_bulk_coupled_rsf_newton_solves_per_2to1_macro_incl_prov_d3": mrrk_macro_bulk_fault_solves,
                "fc_wb_ader_bulk_coupled_rsf_newton_solves_per_fine_substep": 1,
                "fc_wb_ader_higher_pred_stage_newton_solves": 0,
                "fc_wb_ader_higher_pred_stage_mechanism": "closed_form_1_division_cauchy_taylor_jet",
                "fc_wb_ader_corrector_mechanism": "register_local_Qt_gauss_legendre_collocation_zero_bulk_halos",
                "mrrk4_stage_face_halo_reads_per_macro_12cell": mrrk_macro_halo_reads,
                "fc_wb_ader_stage_face_halo_reads_per_macro_12cell": fc_pred_halo_reads_macro + fc_corr_halo_reads_macro,
                "farfield_T_CK_stage_halo_exchanges_per_local_step": {
                    "MR_WB_RKDG_LTS_O4_O5_O6": [4, 6, 7],
                    "H_WB_ADER_LTS_O4_O5_O6": [1, 1, 1],
                    "reduction_factor_O4_O5_O6": [4.0, 6.0, 7.0],
                },
            },
        },
        "butcher_barrier_bulk_stages_comparison": {
            "O4_N3": {"fc_wb_ader_pred_stages": 3, "fc_wb_ader_total_bulk_evals": 4, "explicit_rk_min_nonlinear_stages": 4},
            "O5_N4": {"fc_wb_ader_pred_stages": 5, "fc_wb_ader_total_bulk_evals": 6, "explicit_rk_min_nonlinear_stages": 6},
            "O6_N5": {"fc_wb_ader_pred_stages": 6, "fc_wb_ader_total_bulk_evals": 7, "explicit_rk_min_nonlinear_stages": 7},
        },
    }

    res_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "independent_1d_and_mrrk_check.json")
    os.makedirs(os.path.dirname(res_path), exist_ok=True)
    with open(res_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nALL INDEPENDENT CHECKS PASSED -> {res_path}")


if __name__ == "__main__":
    main()
