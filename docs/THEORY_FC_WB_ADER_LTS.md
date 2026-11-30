# Full-Order Face-Coupled Well-Balanced ADER-DG (`FC-WB-ADER-LTS`), Imaginary-Axis Stabilized Predictor Weights ($\varepsilon = 0$), and Multi-Rate Flux-Buffer Local Time Stepping

**Author:** Haiqing Fang (Department of Earth and Space Sciences, Southern University of Science and Technology, Shenzhen 518055, China; ORCID: 0009-0008-2800-3541) | **Release Date:** November 30, 2026 (`v1.5.1-preprint`)

> **Architectural Scope — Two Orthogonal Time-Integration Design Axes:** Classical element-local Cauchy–Kovalevskaya (CK) ADER-DG (**Axis A**) optimizes wave-propagation throughput by keeping the predictor strictly element-local (zero predictor halo exchanges) at the cost of requiring traction-jump dissipation ($\alpha_\sigma > 0$) for stability. `FC-WB-ADER-LTS` (**Axis B**, developed below) pursues the orthogonal full-operator design axis: exchanging $K_{\mathrm{pred}}$ face-coupled WB stages per step to achieve exact $O(10^{-16})$ preservation of arbitrary discontinuous static equilibria ($\alpha_\sigma = 0,\ \varepsilon \equiv 0$), closed-form imaginary-axis stability at Orders 4–6, and friction-law-universal $(N+1)$-th order nonlinear LSW/RSF accuracy across $2^L$ multi-rate LTS clusters. For graded 3D dynamic rupture meshes where $71\%\text{–}91\%$ of off-fault tetrahedra need not sustain static frictional discontinuities, our companion study ([`H-WB-ADER-LTS`, Fang, 2026](https://github.com/Haiqing-Fang/hybrid_wb_ader_dg)) unifies Axis A and Axis B via a 1-ring-insulated near-fault `FC-WB-ADER-LTS` belt paired with zero-communication element-local CK prediction in the far field.

---

## 1. Unified Diagnosis of the Two Prior Unsolved Bottlenecks

Consider the first-order velocity–stress elastodynamic system on a general unstructured simplicial mesh $\mathcal T_h$ containing interior elastic faces $\mathcal F_{\text{int}}$, outer boundary faces $\mathcal F_{\text{bnd}}$, and frictional fault faces $\mathcal F_{\text{fault}}$, written in semi-discrete modal DG form as
$$
\frac{dq}{dt} = \mathcal L(q; D) = \mathcal L_{\text{loc}} q + \mathcal F_{\text{int}}(q) + \mathcal F_{\text{bnd}}(q) + \mathcal F_{\text{fault}}(q; D), \qquad \frac{dD}{dt} = \mathcal V(q; D),
\tag{1.1}
$$
where $q = (v, \boldsymbol{\sigma})$ denotes cell-wise modal degrees of freedom, $D$ denotes the collocated single-valued fault slip/state vector at fault quadrature points, and $\mathcal L_{\text{loc}}$ is the strong-form element-interior spatial derivative operator.

On ordinary interior faces with unit normal $\boldsymbol{n}$ pointing from $-$ to $+$, normal traction $s_n = \boldsymbol{\sigma}\boldsymbol{n}$ (scalar in 2D anti-plane, vector in 2D P-SV and 3D elastodynamics), and acoustic impedance $Z$, the unified Riemann numerical flux reads
$$
s_n^* = \{s_n\} + \frac{\alpha_v Z}{2}[v], \qquad v^* = \{v\} + \frac{\alpha_\sigma}{2Z}[s_n].
\tag{1.2}
$$
- **Upwind Godunov flux (`upwind`)**: $\alpha_v = 1,\ \alpha_\sigma = 1$. At rest ($v \equiv 0$), the constitutive penalty $\frac{1}{2Z}[s_n] \neq 0$ diffuses legitimate static stress discontinuities maintained by sub-threshold fault friction ($|T| \le S$), injecting a spurious trial-traction rate $\dot P \sim O((c/h)\delta)$ that drives post-arrest creeping fronts, grid-scale ($2h$) slip oscillations at initial stress jumps, and false barrier breakthroughs.
  *Important geometric remark on Cartesian vs. Unstructured Simplices*: On fault-aligned 2D Cartesian grids, faces incident to a horizontal fault $y=0$ are vertical ($\boldsymbol{n} = (\pm 1, 0), n_y = 0$), so $s_n = \sigma_{xz}$ leaves the fault shear stress $\sigma_{yz}$ undissipated along the fault. On **non-axis-aligned unstructured triangles and 3D tetrahedra**, interior faces touching the fault have $n_y \neq 0$, so $s_n = n_x \sigma_{xz} + n_y \sigma_{yz}$ and the constitutive lift $\mu n_y \operatorname{Lift}(v^* - v^-)$ directly dissipates $[\sigma_{yz}]$ onto the fault, producing spurious slip in `upwind` even in 2D anti-plane (verified quantitatively in §6.3 below: `1.80e-2` spurious slip in 40 steps at $\delta = 10^{-4}$).
- **Well-Balanced velocity-only flux (`wb`)**: $\alpha_v = 1,\ \alpha_\sigma = 0$. At rest ($v \equiv 0$), the constitutive face penalty vanishes identically ($v^* - v^- \equiv 0$), enlarging $\ker(\mathcal L_{\text{WB}})$ to admit piecewise-polynomial static stress fields with nonzero normal-traction jumps $[s_n] \neq 0$ balanced weakly by $\mathcal L_{\text{loc}} q_s + \mathcal F_{\text{int,WB}}(q_s) + \mathcal F_{\text{fault}}(q_s; D_s) = 0$.

Prior attempts to pair $\alpha_\sigma = 0$ (`wb`) with high-order one-step ADER time integration hit two distinct mathematical walls:

### Wall 1: Element-Local Cauchy–Kovalevskaya Predictor (`wb + local_ck`)
SeisSol's native predictor computes $d^{(k)} = \mathcal L_{\text{loc}}^k q^n$ ($k=1,\dots,N$) without face terms. At any discontinuous WB static equilibrium $q_s \in \ker(\mathcal L_{\text{WB}})$ with $[s_n(q_s)] \neq 0$, $\mathcal L_{\text{loc}} q_s = -\mathcal F_{\text{WB}}(q_s) \neq 0$, so $\tilde q(\tau) = q_s + \sum_{k=1}^N \frac{\tau^k}{k!}\mathcal L_{\text{loc}}^k q_s \not\equiv q_s$. One step displaces $q_s$ by
$$
q^{n+1} - q_s = \sum_{k=1}^N \frac{\Delta t^{k+1}}{(k+1)!}\,\mathcal L_{\text{WB}}\,\mathcal L_{\text{loc}}^k q_s = \frac{\Delta t^2}{2}\,\mathcal L_{\text{WB}}\,\mathcal L_{\text{loc}} q_s + O(\Delta t^3) \neq 0,
\tag{1.3}
$$
causing $O(\Delta t^2)$/step ($O(\Delta t)$/unit time) equilibrium drift AND unconditional linear Bloch instability ($\max|\lambda| > 1$ for all Courant numbers $C > 0$).

### Wall 2: First-Stage-Only Residual Predictor + Volume Modal Damping (`wb + lagged + global_eps`)
A partial fix replaces only $d^{(1)}$ with the full residual $d^{(1)} = \mathcal L(q^n; D^n)$ while keeping element-local derivatives $d^{(k)} = \mathcal L_{\text{loc}}^{k-1} d^{(1)}$ for $k \ge 2$:
1. **Order collapse to 2nd order**: For linear $\mathcal L = \mathcal L_{\text{loc}} + \mathcal F$, the one-step operator $G_{\text{lagged}} = I + \Delta t \mathcal L + \sum_{k=1}^N \frac{\Delta t^{k+1}}{(k+1)!}\mathcal L \mathcal L_{\text{loc}}^{k-1} \mathcal L$ has local truncation error
   $$
   e^{\Delta t \mathcal L} - G_{\text{lagged}} = \frac{\Delta t^3}{6}\,\mathcal L(\mathcal L - \mathcal L_{\text{loc}})\mathcal L + O(\Delta t^4) = \frac{\Delta t^3}{6}\,\mathcal L \mathcal F \mathcal L + O(\Delta t^4),
   \tag{1.4}
   $$
   collapsing global temporal accuracy from $(N+1)$-th order to **$O(\Delta t^2)$ (2nd order)** whenever $\mathcal F(\mathcal L q^n) = O(1)$ (e.g., general DG states, multi-rate LTS interfaces, bimaterial interfaces, and dynamic sliding faults).
2. **Residual $\varepsilon = 0$ linear instability & Coarse-LTS Stiff Volume-Damping Blowup**: Because $G_{\text{lagged}}$ at $\varepsilon = 0$ still exhibits positive spectral growth ($\rho - 1 \approx +5.2\times 10^{-3}$ at $N=3, C=0.35$ and $+1.7\times 10^{-2}$ at $N=5, C=0.35$ on unstructured triangles), stabilizing `wb + lagged` via explicit interior modal velocity damping $-\Gamma (\operatorname{deg}(m)/N)^2 v_m$ calibrated to the finest global time step $\Delta t_0$ ($\Gamma \Delta t_0 = 0.04545$ at $C=0.50$) introduces two severe defects:
   - First, cell-scaled $(c/h)(\operatorname{deg}/N)^2$ damping acts on degree-$1$ modes ($O(h)$), degrading spatial-temporal wave convergence to **1st order** ($p \approx 1.08$).
   - Second, in multi-rate LTS with $L_{\max}+1 = 6$ clusters ($\Delta t_\ell = 2^\ell \Delta t_0$), coarse cluster $\ell = 5$ experiences dimensionless damping stiffness $\Gamma \Delta t_5 = 32 \times 0.04545 = 1.4544$, pushing the coupled `lagged + global_eps` amplification operator past its explicit stability boundary ($\rho \approx 1.11\text{--}1.53$ per macrostep) and causing catastrophic exponential blowup localized on coarse cells.

---

## 2. Formulation of Full-Order Face-Coupled Well-Balanced ADER-DG (`FC-WB-ADER-LTS`)

We eliminate **both** walls simultaneously—recovering full $(N+1)$-th order accuracy in GTS & LTS, exact machine-precision equilibrium preservation, and strict linear stability at normal Courant numbers with **zero artificial volume damping ($\varepsilon \equiv 0$)**—via **Full-Order Face-Coupled Well-Balanced ADER-DG (`FC-WB-ADER-LTS`)**.

### 2.1 Recursive Full-Operator Predictor with $\varepsilon \equiv 0$
For polynomial degree $N$ (target space-time order $p = N+1$), let $K_{\text{pred}} \ge N$ and $c^{\text{pred}} = (c_1^{\text{pred}}, \dots, c_{K_{\text{pred}}}^{\text{pred}})$ be the predictor stage count and scalar Taylor/stabilized weights derived in Theorem 2 below. Given $(q^n, D^n)$ at $t^n$:
1. **Stage $k = 1$ (Exact Nonlinear WB Semi-Discrete Residual)**:
   $$
   d^{(1)} = \mathcal L_{\text{WB}}(q^n; D^n),
   \tag{2.1}
   $$
   evaluating the exact volume operator ($\varepsilon = 0$), WB velocity-only interior face fluxes ($\alpha_v = 1, \alpha_\sigma = 0$), outer boundary conditions, and the exact Godunov frictional Riemann solver on $\mathcal F_{\text{fault}}$ at $(q^n, D^n)$ (recording the quadrature-point stick/slip indicator $\chi_{\text{slide}}^n = \mathbb{I}(|P^n| > S(D^n))$ without mutating $D^n$).
2. **Stages $k = 2, \dots, K_{\text{pred}}$ (Homogeneous Linearized Full WB Spatial Operator)**:
   $$
   d^{(k)} = \mathcal L_{\text{WB,lin}}(\chi_{\text{slide}}^n)\, d^{(k-1)},
   \tag{2.2}
   $$
   where $\mathcal L_{\text{WB,lin}}(\chi_{\text{slide}}^n)$ applies:
   - the exact $\varepsilon = 0$ volume operator $\mathcal L_{\text{loc}}$;
   - the exact WB interior face numerical flux ($\alpha_v = 1, \alpha_\sigma = 0$);
   - the homogeneous outer boundary flux ($v^* = 0, \delta s_n^* = -Z \delta v^-$ for rigid walls, or zero-incoming characteristic $\delta v^* + \delta s_n^*/Z = 0$ for absorbing walls);
   - the homogeneous frozen-strength tangent fault reflection: welded continuity ($\delta s^* = \frac{1}{2}(\delta b^+ + \delta a^-)$) at locked quadrature points ($\chi_{\text{slide}}^n = 0$), and constant-strength reflection ($\delta s^* = 0$) at sliding quadrature points ($\chi_{\text{slide}}^n = 1$).
   Crucially, $\mathcal L_{\text{WB,lin}}$ is **strictly homogeneous linear** ($\mathcal L_{\text{WB,lin}}(\mathbf{0}) = \mathbf{0}$) and **semi-discretely energy non-expansive** ($\langle dq, \mathcal L_{\text{WB,lin}}\, dq\rangle_E \le 0$ on both stick and slip branches).
3. **Space-Time Predictor Polynomial**:
   $$
   \tilde q(\tau) = q^n + \sum_{k=1}^{K_{\text{pred}}} c_k^{\text{pred}}\,\tau^k\, d^{(k)}, \qquad \tau \in [0, \Delta t].
   \tag{2.3}
   $$

### 2.2 Multi-Rate Flux-Buffer Local Time Stepping (`FC-WB-ADER-LTS`)
Partition $\mathcal T_h$ into cluster levels $\ell \in \{0, 1, \dots, L_{\max}\}$ with step sizes $\Delta t_\ell = 2^\ell \Delta t_0$ satisfying $|{\text{level}}(e_L) - {\text{level}}(e_R)| \le 1$ across interior faces and ${\text{level}}(e) = 0$ on fault-adjacent cells. A recursive macrostep `advance_level`($\ell, t_{\text{start}}$) over $[t_{\text{start}}, t_{\text{start}} + \Delta t_\ell]$ proceeds as follows:
1. **Synchronized Multi-Level Prediction**: At $t_{\text{start}}$, all finer clusters $0, \dots, \ell$ are synchronized at $t_{\text{start}}$, while any coarser neighbor cluster $c > \ell$ already possesses an active predictor polynomial $\tilde q_c(\tau) = \sum_{m=0}^{K_{\text{pred}}} c_m^{\text{pred}} \tau^m d_c^{(m)}$ ($c_0^{\text{pred}} = 1$) anchored at $t_{\text{anchor}, c} \le t_{\text{start}}$. Evaluating the $r$-th time derivative of $\tilde q_c$ at local offset $\tau_{\text{sub}} = t_{\text{start}} - t_{\text{anchor}, c} \in [0, \Delta t_c)$,
   $$
   d_c^{[r]}(\tau_{\text{sub}}) := \frac{d^r \tilde q_c}{d\tau^r}(\tau_{\text{sub}}) = \sum_{m=r}^{K_{\text{pred}}} c_m^{\text{pred}} \frac{m!}{(m - r)!}\,\tau_{\text{sub}}^{\,m - r}\, d_c^{(m)} \qquad (r = 0, \dots, K_{\text{pred}} - 1),
   \tag{2.4}
   $$
   stages $d^{(1)}, \dots, d^{(K_{\text{pred}})}$ are computed simultaneously across all cells in levels $\le \ell$, reading $d_c^{[k-1]}(\tau_{\text{sub}})$ across $(\ell, \ell+1)$ coarse interfaces at stage $k$.
2. **Recursive Fine Subcycling & Paired Flux Buffers**: If $\ell > 0$, reset cluster $\ell$'s incoming fine-interface flux buffer $\mathcal B_\ell \leftarrow \mathbf{0}$ and execute two substeps of level $\ell - 1$:
   - Substep 1 on $[t_{\text{start}}, t_{\text{start}} + \Delta t_{\ell-1}]$ (reusing the already-computed synchronized predictor at $t_{\text{start}}$);
   - Substep 2 on $[t_{\text{start}} + \Delta t_{\ell-1}, t_{\text{start}} + \Delta t_\ell]$ (re-predicting levels $\le \ell - 1$ at $t_{\text{start}} + \Delta t_{\ell-1}$ via (2.4)).
   During each substep of level $\ell - 1$, the numerical flux across every $(\ell-1, \ell)$ interface is integrated using $Q_t = N+1$ Gauss–Legendre quadrature points, applied to level $\ell - 1$, and its exact opposite paired lift is accumulated into $\mathcal B_\ell$.
3. **Conservative Corrector**: Cluster $\ell$ integrates its volume term, same-level ($\ell, \ell$) interior/boundary fluxes, fault friction (if $\ell = 0$, advancing collocated slip $D$ across the $Q_t$ Gauss–Legendre time nodes), and $(\ell, \ell+1)$ interface fluxes (simultaneously donating the paired flux into $\mathcal B_{\ell+1}$), then updates
   $$
   q_\ell(t_{\text{start}} + \Delta t_\ell) = q_\ell(t_{\text{start}}) + \Delta t_\ell \sum_{j=1}^{Q_t} w_j \mathcal L_{\text{WB},\ge \ell}\bigl(\tilde q(t_{\text{start}} + \tau_j); D_j\bigr) + \mathcal B_\ell.
   \tag{2.5}
   $$

---

## 3. Theorem 1: Exact Discrete Equilibrium Fixed Point under GTS & Multi-Rate LTS

> **Theorem 1 (Exact Equilibrium Preservation across Arbitrary $2^L$ LTS Clusters).**
> *Let $(q_s, D_s)$ be any discrete static frictional equilibrium of the semi-discrete WB system (1.1), i.e. $\mathcal L_{\text{WB}}(q_s; D_s) = \mathbf{0}$ and $\mathcal V(q_s; D_s) = \mathbf{0}$ (allowing arbitrary unstructured curved or non-axis-aligned simplicial meshes, arbitrary piecewise-polynomial discontinuous stresses with $[s_n(q_s)] \neq 0$ across interior faces, and arbitrary LSW or Rate-and-State friction laws whose solver returns $V = 0, T = P$ whenever $v^\pm = 0$ and $|P| \le S$). Then under `FC-WB-ADER` in both GTS ($L_{\max} = 0$) and arbitrary $2^{L_{\max}}$ Multi-Rate Flux-Buffer LTS ($L_{\max} \ge 1$), every predictor stage and intermediate state satisfies*
> $$
> d_\ell^{(k)} \equiv \mathbf{0} \quad (\forall \ell \in \{0,\dots,L_{\max}\},\ \forall k \ge 1), \qquad \tilde q_\ell(\tau) \equiv q_{s,\ell}, \qquad (q^{n+1}, D^{n+1}) = (q_s, D_s)
> \tag{3.1}
> $$
> *identically in exact arithmetic (and to $O(\epsilon_{\text{mach}}) \sim 10^{-15}$ in IEEE FP64).*

**Proof.** We proceed by outer top-down induction on predictor invocations and inner induction on stage index $k = 1, \dots, K_{\text{pred}}$:
1. At the start of the macrostep $t_{\text{start}} = 0$ (`top_lvl` $= L_{\max}$), all clusters $0, \dots, L_{\max}$ hold $q = q_s$ and $D = D_s$ (with no coarser levels $> L_{\max}$). Stage $k=1$ evaluates $d^{(1)} = \mathcal L_{\text{WB}}(q_s; D_s) = \mathbf{0}$. By homogeneity of $\mathcal L_{\text{WB,lin}}$, $d^{(k)} = \mathcal L_{\text{WB,lin}}\, d^{(k-1)} = \mathbf{0}$ for all $k = 2, \dots, K_{\text{pred}}$. Hence $\tilde q_\ell(\tau) \equiv q_{s,\ell}$ across $[0, \Delta t_\ell]$ for all $\ell \in \{0, \dots, L_{\max}\}$.
2. Suppose at any intermediate substep time $t_{\text{start}} \in (0, \Delta t_{L_{\max}})$ for `top_lvl` $= \ell < L_{\max}$, all finer/active clusters $\le \ell$ have remained at $(q_s, D_s)$, and all coarser clusters $c > \ell$ have $d_c^{(0)} = q_{s,c}$ and $d_c^{(m)} = \mathbf{0}$ for $m \ge 1$. Then the coarse-to-fine derivative coupling (2.4) yields
   $$
   d_c^{[0]}(\tau_{\text{sub}}) = c_0^{\text{pred}} d_c^{(0)} + \sum_{m=1}^{K_{\text{pred}}} c_m^{\text{pred}} \tau_{\text{sub}}^m \mathbf{0} = q_{s,c}, \qquad
   d_c^{[r]}(\tau_{\text{sub}}) = \sum_{m=r}^{K_{\text{pred}}} c_m^{\text{pred}} \frac{m!}{(m-r)!}\tau_{\text{sub}}^{m-r} \mathbf{0} = \mathbf{0} \quad (\forall r \ge 1).
   \tag{3.2}
   $$
   Consequently, at $k=1$ the assembled global state is identically $q_s$, giving $d_{\le \ell}^{(1)} = \mathcal L_{\text{WB}}(q_s; D_s)|_{\le \ell} = \mathbf{0}$. For $k \ge 2$, both $d_{\le \ell}^{(k-1)} = \mathbf{0}$ and $d_c^{[k-1]}(\tau_{\text{sub}}) = \mathbf{0}$, so $d_{\le \ell}^{(k)} = \mathcal L_{\text{WB,lin}}(\mathbf{0})|_{\le \ell} = \mathbf{0}$.
3. At every Gauss–Legendre quadrature time $\tau_j$ on level $0$, $\tilde q(\tau_j) = q_s \implies \mathcal V(q_s; D_s) = \mathbf{0} \implies D_j \equiv D_s$. On every level $\ell$, the paired fine fluxes over the two substeps of $\ell - 1$ are time integrals of the constant equilibrium flux of $q_s$ (with $\sum_j w_j = 1$ on each half-step, summing to $\frac{\Delta t_\ell}{2} + \frac{\Delta t_\ell}{2} = \Delta t_\ell$), which combine with $\Delta t_\ell \mathcal L_{\text{WB},\ge \ell}(q_s; D_s)$ to reconstruct $\Delta t_\ell \mathcal L_{\text{WB}}(q_s; D_s)|_\ell = \mathbf{0}$. Thus $q_\ell(t_{\text{start}} + \Delta t_\ell) = q_{s,\ell}$ and $D(t_{\text{start}} + \Delta t_0) = D_s$, completing the induction. $\blacksquare$

---

## 4. Theorem 2: Full $(N+1)$-th Order Accuracy & Exact $\varepsilon = 0$ Imaginary-Axis Stability

### 4.1 Why Standard Taylor Fails at $N = 4, 5$ ($M \equiv 1, 2 \pmod 4$) on WB Spectra
For a linear semi-discrete operator $L$ ($\operatorname{Re}\lambda(L) \le 0$), $Q_t = N + 1$ Gauss–Legendre quadrature integrates polynomials up to degree $2N + 1$ **exact to machine precision**. Provided $K_{\text{pred}} \le 2N + 1$, substituting $\tilde q(\tau) = q^n + \sum_{k=1}^{K_{\text{pred}}} c_k^{\text{pred}} \tau^k L^k q^n$ into the corrector $q^{n+1} = q^n + \int_0^{\Delta t} L \tilde q(\tau)\,d\tau$ produces the exact one-step polynomial amplification operator
$$
G = P_M(\Delta t\, L), \qquad P_M(z) = 1 + z + \sum_{k=1}^{K_{\text{pred}}} \frac{c_k^{\text{pred}}}{k + 1}\, z^{k+1} = \sum_{m=0}^M a_m z^m \quad \bigl(M = K_{\text{pred}} + 1,\ c_k^{\text{pred}} = (k+1)a_{k+1}\bigr).
\tag{4.1}
$$
In WB elastodynamics ($\alpha_v = 1, \alpha_\sigma = 0, \varepsilon = 0$), shear waves polarized/propagating such that $[v] = 0$ across faces (as well as low-wavenumber acoustic/elastic Bloch modes $kh \to 0$) possess eigenvalues sitting **directly on the pure imaginary axis** $z = i y$ ($y \in \mathbb{R}$).

For standard degree-$M$ Taylor polynomials $P_M^{\text{Tay}}(z) = \sum_{m=0}^M \frac{z^m}{m!}$, noting $\frac{d}{dy} P_M^{\text{Tay}}(iy) = i\bigl(P_M^{\text{Tay}}(iy) - \frac{(iy)^M}{M!}\bigr)$ and differentiating $|P_M^{\text{Tay}}(iy)|^2 = P_M^{\text{Tay}}(iy) P_M^{\text{Tay}}(-iy)$ yields the exact identity
$$
\frac{d}{dy}\bigl|P_M^{\text{Tay}}(iy)\bigr|^2 = 2\operatorname{Re}\!\left(i P_M^{\text{Tay}}(-iy)\left[P_M^{\text{Tay}}(iy) - \frac{(iy)^M}{M!}\right]\right) = +2\operatorname{Im}\!\left(\frac{(iy)^M}{M!} P_M^{\text{Tay}}(-iy)\right).
\tag{4.2}
$$
Since $P_M^{\text{Tay}}(-iy) = e^{-iy} + O(y^{M+1})$ and $(iy)^M e^{-iy} = i^M y^M (1 - iy + O(y^2))$, integrating from $0$ to $y$ recovers the classical $M \pmod 4$ imaginary-axis stability pattern of truncated Taylor / explicit Runge–Kutta stability polynomials (Hairer, Nørsett & Wanner, 1993; Hairer & Wanner, 1996; Kinnmark & Gray, 1984a,b):
- If $M$ is **odd** ($M = 2q + 1$), $i^M = (-1)^q i$, so $\operatorname{Im}(i^M y^M \cdot 1) = (-1)^q y^M$:
  $$
  \bigl|P_{2q+1}^{\text{Tay}}(iy)\bigr|^2 = 1 + \frac{2(-1)^q}{(2q+2)!}\, y^{2q+2} + O(y^{2q+4}).
  \tag{4.3a}
  $$
  - $M = 3$ ($q=1$, $N=2$, **Order 3**): $|P_3^{\text{Tay}}(iy)|^2 = 1 - \frac{y^4}{12} + \frac{y^6}{36} \le 1$ for $|y| \le \sqrt{3} \approx 1.7321$ (**STABLE**).
  - $M = 5$ ($q=2$, $N=4$, **Order 5**): $|P_5^{\text{Tay}}(iy)|^2 = 1 + \frac{y^6}{360} - \frac{y^8}{960} + \frac{y^{10}}{14400} > 1$ for $0 < |y| < 1.8625$ (**UNSTABLE**!).
  - $M = 7$ ($q=3$, **7-stage**): $|P_7^{\text{Tay}}(iy)|^2 = 1 - \frac{y^8}{20160} + O(y^{10}) \le 1$ for $|y| \le 1.7644$ (**STABLE**).
- If $M$ is **even** ($M = 2q$), $i^M = (-1)^q$, so the $y^M$ term is real and the leading imaginary contribution comes at order $y^{M+1}$:
  - $M = 4$ ($N=3$, **Order 4**): $|P_4^{\text{Tay}}(iy)|^2 = 1 - \frac{y^6}{72} + \frac{y^8}{576} \le 1$ for $|y| \le 2\sqrt{2} \approx 2.8284$ (**STABLE**!).
  - $M = 6$ ($N=5$, **Order 6**):
    $$
    \bigl|P_6^{\text{Tay}}(iy)\bigr|^2 = 1 + \frac{y^8}{2880} - \frac{y^{10}}{21600} + \frac{y^{12}}{518400} = 1 + \frac{y^8\bigl((y^2 - 12)^2 + 36\bigr)}{518400} > 1 \quad \forall\, y \in \mathbb{R}\setminus\{0\}
    $$
    (**UNSTABLE FOR ALL NONZERO $y$** for any polynomial-in-$\Delta t L$ full-operator Taylor predictor!). *Note on element-local CK (`SeisSol PR #1530`) and explicit RKDG*: the element-local CK amplification operator is NOT a polynomial in $\Delta t L$ (and `wb + local_ck` is unstable even at Orders 3–4), so we do not claim this polynomial property explains element-local CK experiments. Conversely, for linear autonomous problems (locked faults), one `FC-WB-ADER` step equals $P_M(\Delta t L)$—the exact stability polynomial of explicit Runge–Kutta DG (Cockburn & Shu, 2001), which therefore also preserves static equilibria. In total bulk cost, `FC-WB-ADER` performs $M = K_{\mathrm{pred}} + 1 = 4, 6, 7$ bulk evaluations at Orders $4, 5, 6$ (matching the Butcher nonlinear stage lower bounds $s_{\min}(4)=4, s_{\min}(5)=6, s_{\min}(6)=7$ while guaranteeing $\varepsilon \equiv 0$ imaginary-axis stability and confining nonlinear friction collocation to codimension-1 fault nodes). Its advantage over WB RKDG lies in native continuous-in-time multi-rate LTS coupling without telescoping dense-output buffer trees (Theorem 1; in `verify_theorems_1d_and_mr_rk.py`, naive linear-interpolated $2{:}1$ multirate RK4 degrades to order `2.00`, while even a genuine 4th-order conservative dense-output `MR-WB-RK4-LTS` achieving `3.99` wave / `4.02` RSF order and `8.15e-16` $1{:}2{:}4$ bimaterial equilibrium drift requires `4` bulk-coupled RSF Newton solves per fine substep vs. `1` stage-1 solve + `0` higher-stage Newton solves in `FC-WB-ADER-LTS`, `160` vs. `134` stage face halo reads per $2{:}1$ macrostep at O4, and `4, 6, 7` vs. `1` far-field stage halo exchanges when hybridized in `H-WB-ADER-LTS`) and active nonlinear fault treatment (Theorem 3).
  - $M = 8$: $|P_8^{\text{Tay}}(iy)|^2 = 1 - \frac{y^{10}}{201600} + O(y^{12}) \le 1$ for $|y| \le 3.3951$ (**STABLE**).

### 4.2 Theorem 2: Exact 1-Extra-Stage Stabilized Predictor Weights for $N = 3, 4, 5$

> **Theorem 2 (Full $(N+1)$-th Order Accuracy & Exact $\varepsilon = 0$ Spectral Stability).**
> *Define the `FC-WB-ADER` predictor weights $c^{\text{pred}} = (c_1^{\text{pred}}, \dots, c_{K_{\text{pred}}}^{\text{pred}})$ with $Q_t = N + 1$ Gauss–Legendre quadrature points as:*
> 1. **$N = 3$ (Order 4, $M = 4$, $K_{\text{pred}} = 3$)**:
>    $$
>    c^{\text{pred}}_{(N=3)} = \left(1,\ \frac{1}{2},\ \frac{1}{6}\right) \implies P_4(z) = \sum_{m=0}^4 \frac{z^m}{m!}, \quad Y_{\text{im}} = 2\sqrt{2} \approx 2.8284,\ X_{\text{re}} = 2.7853.
>    \tag{4.4}
>    $$
> 2. **$N = 4$ (Order 5, $M = 6$, $K_{\text{pred}} = 5$, 1 stabilized stage $a_6 = \frac{1}{375} > \frac{1}{720}$)**:
>    $$
>    c^{\text{pred}}_{(N=4)} = \left(1,\ \frac{1}{2},\ \frac{1}{6},\ \frac{1}{24},\ \frac{2}{125}\right) \implies \bigl|P_6^{\text{stab}}(iy)\bigr|^2 = 1 - \frac{23}{9000}y^6 + \frac{13}{8000}y^8 - \frac{11}{72000}y^{10} + \frac{1}{140625}y^{12} \le 1 \quad (|y| \le Y_{\text{im}} = 1.3690,\ X_{\text{re}} = 2.8685).
>    \tag{4.5}
>    $$
> 3. **$N = 5$ (Order 6 = SeisSol O6, $M = 7$, $K_{\text{pred}} = 6$, 1 stabilized stage $a_7 = \frac{1}{4320} > \frac{1}{5760}$)**:
>    $$
>    c^{\text{pred}}_{(N=5)} = \left(1,\ \frac{1}{2},\ \frac{1}{6},\ \frac{1}{24},\ \frac{1}{120},\ \frac{7}{4320}\right) \implies \bigl|P_7^{\text{stab}}(iy)\bigr|^2 = 1 - \frac{1}{8640}y^8 + \frac{1}{32400}y^{10} - \frac{1}{518400}y^{12} + \frac{1}{18662400}y^{14} \le 1 \quad (|y| \le Y_{\text{im}} = 2.2785,\ X_{\text{re}} = 3.7503).
>    \tag{4.6}
>    $$
> *Then with **zero artificial volume damping ($\varepsilon \equiv 0$)**:*
> - *(a) **GTS & Multi-Rate LTS Order $(N+1)$ (Linear, Locked, & Constant-Strength Regimes)**: Because $c_k^{\text{pred}} = \frac{1}{k!}$ holds **exactly** for all $k = 1, \dots, N$ (and $2Q_t - 1 = 2N + 1 \ge K_{\text{pred}}$), $a_m = \frac{1}{m!}$ for $m = 0, \dots, N+1$, so $\tilde q_c(\tau) - q(t^n + \tau) = O(\tau^{N+1})$ at every subinterval point and $P_M(z) - e^z = O(z^{N+2})$, guaranteeing **full $(N+1)$-th order temporal accuracy** in GTS and arbitrary $2^L$ LTS for linear elastodynamics, locked faults, and constant-strength sliding ($S'(D) = 0$). (During active slip-weakening where $S'(D) \neq 0$, freezing $S(D^n)$ in predictor stages $k \ge 2$ preserves exact static equilibria and spectral stability while yielding first-order local accuracy across the active weakening zone unless coupled with higher time derivatives of $D$.)*
> - *(b) **Strict $\varepsilon = 0$ Spectral Stability**: Because $\{z \in \mathbb{C} : |P_M(z)| \le 1\}$ contains both $[-X_{\text{re}}, 0]$ on the negative real axis and $[-i Y_{\text{im}}, i Y_{\text{im}}]$ on the imaginary axis (along with the intervening left-half-plane DG penalty kidney), $\max_{\lambda \in \sigma(L)} |P_M(\Delta t \lambda)| \le 1$ holds strictly up to normal Courant numbers $C_{\max} \approx 0.45\text{--}0.52$ ($2r_{\text{in}}$ convention).*

**Proof of Part (a) and (4.5)–(4.6).**
- For Part (a), let $q(t)$ solve the linear autonomous semi-discrete system $q' = L q$ at fixed $h$ ($\Delta t \to 0$). Because $c_m^{\text{pred}} = 1/m!$ holds for $0 \le m \le N$ while $c_{N+1}^{\text{pred}}$ enters (2.4) solely at $m = N+1$, top-down induction from $\ell = L_{\max}$ to $0$ over $\tau_{\text{sub}} = t_{\text{start}} - t_{\text{anchor},c} = O(\Delta t)$ gives $d_c^{[k-1]}(\tau_{\text{sub}}) = q_c^{(k-1)}(t_{\text{start}}) + O(\Delta t^{N+2-k})$ ($1 \le k \le K_{\text{pred}}$), $d_\ell^{(k)} = q_\ell^{(k)}(t_{\text{start}}) + O(\Delta t^{N+2-k})$ ($1 \le k \le N$), and $d_\ell^{(N+1)} = O(1)$. Hence $\tilde{q}_\ell(\tau) = q(t_{\text{start}} + \tau) + O(\Delta t^{N+1})$ on $[0, \Delta t_\ell]$, and $Q_t = N+1$ Gauss–Legendre quadrature ($2Q_t - 1 = 2N+1 \ge K_{\text{pred}}$) in (2.5) integrates $\tilde{q}_\ell$ and paired $(\ell-1,\ell)$ flux buffers with $O(\Delta t^{N+2})$ local truncation error per substep and $O(\Delta t^{N+1})$ global error across arbitrary $2^L$ LTS; under fixed-CFL refinement ($\Delta t \propto h$) on a smooth exact wave $q_{\text{ex}}$, $O(h^{N+1})$ trace jumps under the $O(h^{-1})$ face lift satisfy $d_c^{(m)} = \Pi_h \partial_t^m q_{\text{ex}}(t_{\text{anchor},c}) + O(h^{N+1-m})$ ($m \le N$) and $d_c^{(N+1)} = O(1)$, yielding $d_c^{[k-1]}(\tau_{\text{sub}}) = \Pi_h \partial_t^{k-1} q_{\text{ex}}(t_{\text{start}}) + O(\Delta t^{N+2-k})$ and preserving $\tilde{q}_\ell(\tau) = \Pi_h q_{\text{ex}}(t_{\text{start}}+\tau) + O(\Delta t^{N+1})$.
- For $N=4$ ($M=6$, $a_0..a_5 = 1/m!$ and free $a_6 > 0$): $\operatorname{Re} P_6^{\text{stab}}(iy) = 1 - \frac{y^2}{2} + \frac{y^4}{24} - a_6 y^6$ and $\operatorname{Im} P_6^{\text{stab}}(iy) = y - \frac{y^3}{6} + \frac{y^5}{120}$, so
  $$
  \bigl|P_6^{\text{stab}}(iy)\bigr|^2 = 1 + \left(\frac{1}{360} - 2a_6\right) y^6 + \left(a_6 - \frac{1}{960}\right) y^8 + \left(\frac{1}{14400} - \frac{a_6}{12}\right) y^{10} + a_6^2 y^{12}.
  $$
  Any $a_6 > \frac{1}{720}$ makes the leading $y^6$ term strictly negative; $a_6 = \frac{1}{375}$ ($c_5^{\text{pred}} = 6 a_6 = \frac{2}{125}$) yields the exact rational coefficients in (4.5) with $Y_{\text{im}} = 1.3690$ and $X_{\text{re}} = 2.8685$.
- For $N=5$ ($M=7$, $a_0..a_6 = 1/m!$ and free $a_7 > 0$): $\operatorname{Re} P_7^{\text{stab}}(iy) = 1 - \frac{y^2}{2} + \frac{y^4}{24} - \frac{y^6}{720}$ and $\operatorname{Im} P_7^{\text{stab}}(iy) = y - \frac{y^3}{6} + \frac{y^5}{120} - a_7 y^7$, so
  $$
  \bigl|P_7^{\text{stab}}(iy)\bigr|^2 = 1 + \left(\frac{1}{2880} - 2a_7\right) y^8 + \left(\frac{a_7}{3} - \frac{1}{21600}\right) y^{10} + \left(\frac{1}{518400} - \frac{a_7}{60}\right) y^{12} + a_7^2 y^{14}.
  $$
  Any $a_7 > \frac{1}{5760}$ stabilizes the imaginary axis; while standard $M=7$ Taylor ($a_7 = \frac{1}{5040}, c_6 = \frac{1}{720}$) gives $Y_{\text{im}} = 1.7644$, choosing $a_7 = \frac{1}{4320}$ ($c_6^{\text{pred}} = 7 a_7 = \frac{7}{4320}$) widens $Y_{\text{im}}$ by $+29\%$ to $2.2785$ while maintaining $X_{\text{re}} = 3.7503$ with $K_{\text{pred}} = 6 \le 2Q_t - 1 = 11$. $\blacksquare$

> **Corollary 2.1 (Compatible Nullspace Initialization on Unstructured Simplices).**
> *Because $\partial_t \boldsymbol{\sigma}_h = \mathcal G_h^{\text{WB}}(v_h)$ evolves strictly inside $\operatorname{Range}(\mathcal G_h^{\text{WB}}) = (\ker \mathcal D_h^{\text{WB}})^\perp$, independent $L^2$ projection of an initial stress $\boldsymbol{\sigma}_{\text{ex}}(0) \neq \mathbf{0}$ onto discontinuous simplices deposits a stationary projection residual $\Pi_h \boldsymbol{\sigma}_{\text{ex}}(0) - \mathcal G_h^{\text{WB}}(\Pi_h u_0) = O(h^N)$ into $\ker(\mathcal L_{\text{WB}})$ (which Theorem 1 preserves forever!). Initializing from a compatible displacement potential $\boldsymbol{\sigma}_h(0) = \mathcal G_h^{\text{WB}}(\Pi_h u_0)$ (e.g. a standing wave starting at $u(0) = \mathbf{0} \implies \boldsymbol{\sigma}(0) = \mathbf{0}$) eliminates nullspace pollution and recovers full $O(h^{N+1})$ velocity convergence (`4.43 -> 4.06` at $N=3$, `4.99` at $N=4$, `6.46 -> 6.01` at $N=5$ on distorted oblique triangles).*

### 4.3 Mathematical Explanation of High-Order Undamped Shear-Mode Instabilities
Theorems 1 and 2 clarify why classical element-local Cauchy–Kovalevskaya ADER-DG-LTS—which is completely sound, predictor-communication-free, and optimal under standard upwind Godunov fluxes ($\alpha_v = 1, \alpha_\sigma = 1$)—encounters two distinct barriers when $\alpha_\sigma = 0$ well-balancing is enforced:
1. **Local CK under full WB ($\alpha_\sigma = 0$)**: Omitting interior face velocity penalties in predictor stages $k \ge 1$ ($d^{(k)} = \mathcal L_{\text{loc}}^k q^n$) triggers Wall 1 (`wb + local_ck` in §1: $O(\Delta t^2)$ static drift and $\max|\lambda| - 1 > 0$ at all Courant numbers).
2. **Standard Taylor weights ($M = 5, 6$) on pure-imaginary shear modes**: Removing tangential traction dissipation places shear-polarized modes with continuous tangential velocity directly on the pure imaginary axis $z = i y$. By (4.3), standard Taylor polynomials of orders $M = 3, 4 \equiv 3, 0 \pmod 4$ satisfy $|P_3^{\text{Tay}}(iy)| \le 1$ and $|P_4^{\text{Tay}}(iy)| \le 1$, whereas **orders $M = 5, 6 \equiv 1, 2 \pmod 4$ satisfy $|P_5^{\text{Tay}}(iy)|^2 = 1 + \frac{y^6}{360} + \dots > 1$ and $|P_6^{\text{Tay}}(iy)|^2 = 1 + \frac{y^8}{2880} + \dots > 1$**—consistent with concurrent community experiments testing customizable face damping weights inside element-local CK ADER-DG (`Schneller, 2026`).
3. **Unified resolution by `FC-WB-ADER-LTS` ($\varepsilon \equiv 0$)**: Stage-synchronous full-operator prediction (2.1)–(2.2) eliminates Wall 1 under full well-balanced fluxes ($\alpha_\sigma = 0$), while our closed-form one-extra-stage stabilized weights $c_5^{\text{pred}} = \frac{2}{125}$ ($N=4$) and $c_6^{\text{pred}} = \frac{7}{4320}$ ($N=5$) in (4.5)–(4.6) restore strict $|P_M(iy)| \le 1$ at Orders 5 and 6 with **zero traction damping and zero volume damping ($\varepsilon \equiv 0$)**.

---

## 5. General Architectural Paradigm Comparison: Classical Element-Local CK ADER-DG-LTS vs. `FC-WB-ADER-LTS`

Implemented from scratch in both our 2D modal PKDO solver (`code/theory_2d/dg_tri2d.py`) and our clean-room 3D nodal Warp&Blend FP64 CUDA engine (`code/cuda3d/`), `FC-WB-ADER-LTS` differs fundamentally from classical element-local CK ADER-DG-LTS across five algorithmic pillars while preserving compatibility with standard conservative flux-buffer LTS solvers:

| Algorithmic Component | Classical Element-Local CK ADER-DG-LTS (optimal for $\alpha_\sigma = 1$) | Proposed `FC-WB-ADER-LTS` (`coupled_gl`, $\varepsilon \equiv 0$) |
|---|---|---|
| **1. Interior Face Flux & Bimaterial Balance** | Upwind Godunov ($\alpha_v = 1, \alpha_\sigma = 1$): optimal for pure wave propagation, but diffuses static $[s_n] \neq 0$ and drives spurious fault slip. | Dual bimaterial WB flux ($\alpha_v = 1, \alpha_\sigma = 0$, $Z^- \neq Z^+$): zero traction lift at rest and exact $\dot{E}_{\mathrm{face}} \le 0$ (`rel_err = 0.00`). |
| **2. Space-Time Predictor Operator** | Element-local $d^{(k)} = \mathcal L_{\text{loc}}^k q^n$ (truncated polynomial degree $N-k$, zero face coupling); incurs $O(\Delta t^2)$ static drift under $\alpha_\sigma = 0$. | Stage-synchronous full-operator $d^{(1)} = \mathcal L_{\text{WB}}(q^n)$, $d^{(k)} = \mathcal L_{\text{WB,lin}} d^{(k-1)}$ (full degree $N$); exact $\sim 10^{-16}$ equilibrium preservation. |
| **3. Predictor Weights & $\varepsilon = 0$ Stability** | Standard factorial Taylor $c_k = 1/k!$: $|P_M^{\text{Tay}}(iy)| > 1$ for $M = 5, 6$ on undamped shear modes (O5/O6 blowup). | Closed-form one-extra-stage weights $c_5 = 2/125$ (O5) and $c_6 = 7/4320$ (O6): $\max|\lambda|-1 = 2.22\times 10^{-16}$ up to $\mathrm{CFL} = 0.50$ with $\varepsilon \equiv 0$. |
| **4. Multi-Rate $2^L$ LTS Coarse–Fine Coupling** | Element-local CK predictor + fine-to-coarse flux buffer; global volume damping ($\varepsilon > 0$) destabilizes coarse clusters ($\Gamma\Delta t_\ell = 2^\ell \Gamma\Delta t_0$). | Coarse-to-fine Taylor time-derivative evaluation (2.4) + conservative $Q_t = N+1$ GL flux buffers; strictly $\varepsilon \equiv 0$ across arbitrary $2^L$ clusters. |
| **5. Nonlinear Fault State Evolution** | Frozen strength in predictor + forward-sum quadrature update: collapses to O1 (`frozen_fwd`) or O2 (`frozen_gl`) during active friction evolution. | Node-local implicit-function Cauchy-product Taylor-jet + $A^{\mathrm{GL}}$ Picard collocation (`coupled_gl`): universal O4–O6 across LSW & RSF Aging/Slip laws. |

---

## 6. Verified 2D Unstructured Non-Aligned Triangle + Multi-Rate LTS Benchmarks

### 6.1 Exact $(N+1)$-th Order GTS & 2:1 LTS Convergence vs. 2nd-Order `lagged` (`results/g2_convergence.json`)
- **Temporal Order on Unstructured Oblique Triangles (`wb` flux, $\varepsilon = 0$, $C \in \{0.44, 0.22, 0.11, 0.055\}$)**:

| Mode & Order | `FC-WB-ADER` ($\varepsilon = 0$) Errors ($C=0.44 \to 0.055$) | `FC-WB-ADER` Orders | `wb + lagged` ($\varepsilon = 0$) Errors | `wb + lagged` Orders |
|---|---|---|---|---|
| **GTS $N=3$ (O4)** | `2.54e-3`, `1.58e-4`, `9.84e-6`, `6.14e-7` | **4.01, 4.01, 4.00** | `8.19e-2`, `1.98e-2`, `4.94e-3`, `1.23e-3` | **2.04, 2.01, 2.00** |
| **GTS $N=4$ (O5)** | `8.24e-4`, `2.51e-5`, `7.77e-7`, `2.42e-8` | **5.03, 5.01, 5.01** | `2.02e-1`, `4.70e-2`, `1.17e-2`, `2.91e-3` | **2.10, 2.01, 2.00** |
| **GTS $N=5$ (O6)** | `3.90e-5`, `5.25e-7`, `7.81e-9`, `1.20e-10` | **6.21, 6.07, 6.02** | `3.23e-1`, `7.33e-2`, `1.81e-2`, `4.53e-3` | **2.14, 2.02, 2.00** |
| **2:1 LTS $N=3$ (O4)** | `1.04e-3`, `6.44e-5`, `4.01e-6`, `2.50e-7` | **4.01, 4.01, 4.00** | `4.61e-2`, `1.14e-2`, `2.83e-3`, `7.08e-4` | **2.02, 2.00, 2.00** |
| **2:1 LTS $N=4$ (O5)** | `2.35e-4`, `7.09e-6`, `2.18e-7`, `6.78e-9` | **5.05, 5.02, 5.01** | `8.39e-2`, `2.06e-2`, `5.13e-3`, `1.28e-3` | **2.03, 2.00, 2.00** |
| **2:1 LTS $N=5$ (O6)** | `1.70e-5`, `1.98e-7`, `2.80e-9`, `4.24e-11` | **6.42, 6.14, 6.05** | `1.86e-1`, `4.43e-2`, `1.10e-2`, `2.75e-3` | **2.07, 2.01, 2.00** |

- **Simultaneous $(h, \Delta t)$ Space-Time Wave Convergence on Non-Aligned Unstructured Triangles ($C = 0.38$)**:
  - Compatible WB standing wave ($\boldsymbol{\sigma}(0) = \mathbf{0}$, Corollary 2.1): `FC-WB-ADER` ($\varepsilon = 0$) achieves **4.43 $\to$ 4.06** ($N=3$), **4.99 $\to$ 4.94** ($N=4$), and **6.46 $\to$ 6.01** ($N=5$), whereas `wb + lagged + eps=0.5` degrades to **0.99–1.12**!

### 6.2 Bloch & Full-Mesh 2:1 LTS Spectra + 6-Level Coarse-LTS Damping-Blowup Diagnosis (`results/g3_spectra_and_p4b.json`)
1. **Unstructured Oblique 2-Triangle Bloch Scan ($\max_{\boldsymbol{\phi}} |\lambda| - 1$)**:
   - `wb + local_ck`: **Unstable at ALL CFLs** ($N=3$: `+1.85e-3` @ $C=0.05$, `+8.72e-2` @ $C=0.35$; $N=5$: `+3.54e-3` @ $C=0.05$, `+1.63e-1` @ $C=0.35$), nullspace fixed-point defect `3.44e-2` ($N=3$) and `5.94e-2` ($N=5$).
   - `wb + lagged` ($\varepsilon = 0$): **Unstable at ALL CFLs** ($N=3$: `+2.15e-6` @ $0.05$, `+5.18e-3` @ $0.35$; $N=5$: `+7.26e-6` @ $0.05$, `+1.74e-2` @ $0.35$).
   - `wb + fc_ader` (unstabilized $M=5$ at $N=4$, $M=6$ at $N=5$): imaginary-axis unstable (`+1.14e-4` and `+2.10e-5` @ $C=0.35$).
   - **`FC-WB-ADER` ($\varepsilon = 0$, stabilized weights)**: **`+2.22e-16` across ALL $C \in [0.05, 0.50]$** for $N = 3, 4, 5$, with nullspace fixed-point defect $\le 3.78\times 10^{-16}$!
2. **Exact Full-Mesh 2:1 LTS Macrostep Spectrum ($K = 36$ unstructured graded triangles, $\text{dim} = 1080$ at $N=3$, $2268$ at $N=5$)**:
   - `FC-WB-ADER-LTS` ($\varepsilon = 0$, $C = 0.20, 0.35, 0.45$): $\max|\lambda| - 1 \le 5.11\times 10^{-15}$ and nullspace defect $\le 1.87\times 10^{-15}$ across the entire $364$-dim ($N=3$) and $761$-dim ($N=5$) discontinuous WB nullspaces!
3. **Head-to-Head 6-Level LTS (`1:2:4:8:16:32`) Coarse-Cluster Stiff-Damping Test ($N = 5$, $C = 0.45$, 2048 finest steps = 64 macrosteps, $\Gamma \Delta t_5 = 1.4544$)**:
   - Initial elastic energy: $E_0 = 1.0137$.
   - `wb + lagged + global_eps` baseline under **GTS**: bounded ($E_{\text{end}} = 0.3574$).
   - `wb + lagged + global_eps` baseline under **6-level LTS**: **BLOWS UP** to $E_{\text{end}} = 5.17 \times 10^{46}$ (amplification $2.52\times$ per macrostep)!
   - **`FC-WB-ADER-LTS` ($\varepsilon = 0$)** under **6-level LTS** on the exact same mesh & CFL: **100% STABLE** ($E_{\text{end}} = 0.5056 \le E_0$, monotonically non-increasing)!

### 6.3 Discontinuous Static Equilibrium, $t = 80$ Dynamic Rupture & Post-Arrest Near-Critical Barrier (`results/g1_g4_fault_rupture_lts.json`)
- **Gate G1 (Discontinuous Static Equilibrium on $K = 366$ Graded 1:2:4 Unstructured Fault Triangles, $|n_y| \in [0.331, 0.654]$)**:
  - Constructed discontinuous WB equilibrium with interior traction jump $\max |[s_n]| = 1.98\times 10^{-2}$ ($N=3$) and $1.91\times 10^{-2}$ ($N=5$), initial residual $\|\mathcal L_{\text{WB}}(q_s)\|_\infty = 1.75\times 10^{-15}$ ($N=3$) and $2.65\times 10^{-15}$ ($N=5$).
  - `wb + local_ck`: 1-step relative drift `8.99e-6` ($N=3$) and `6.22e-6` ($N=5$) at $C=0.05$, with **exact $4.00\times$ doubling ratios ($O(\Delta t^2)$)**, triggering `6.10e-6` ($N=3$) and `1.23e-5` ($N=5$) false slip in 40 steps at $\delta = 10^{-4}$.
  - `upwind + local_ck` (1:2:4 LTS, $C=0.35$): oblique fault-incident faces dissipate $[\sigma_y]$, driving **`1.80e-2` ($N=3$) and `1.59e-3` ($N=5$) spurious slip** in 40 steps at $\delta = 10^{-4}$.
  - **`FC-WB-ADER` ($\varepsilon = 0$, $C = 0.38$)**: 1-step relative drift **`5.36e-16`–`6.08e-16` (GTS), `9.79e-16`–`1.09e-15` (2:1 LTS), `1.47e-15`–`1.73e-15` (1:2:4 LTS)**, and **EXACT `0.000000e+00` spurious slip** over 40 macrosteps across all three!
- **Gate G4 ($t = 80$ Dynamic Rupture & Self-Generated Post-Arrest Near-Critical Barrier on $K = 2208$ Graded 1:2:4 Unstructured LTS Triangles, $|n_y| \in [0.306, 0.668]$, $C = 0.38$, Zero Sponge)**:
  - `wb + local_ck` (1:2:4 LTS): **BLOWS UP** at $t = 24.70$ ($N=3$) and $t = 6.32$ ($N=5$).
  - **`FC-WB-ADER-LTS4` ($\varepsilon = 0$)**: stably reaches $t = 80$ with `3.8x` ($N=3$: `2.59e-4` vs `9.94e-4`) and `2.7x` ($N=5$: `1.22e-4` vs `3.34e-4`) lower RMS slip error relative to GTS RK4 than `upwind + local_ck`, and exact `0.0` post-arrest slip (`dD(55–80) = 0.0`, `V_end = 0.0`).
  - On the self-generated settled arrested rupture state ($\|\mathcal L_{\text{WB}}\|_\infty \le 2.64\times 10^{-8}$) continued for $\Delta t_{\text{phys}} = 4.0$ with a near-critical barrier ($\delta = 10^{-4}$): `wb + local_ck` (GTS, $C=0.05$) slips `2.03e-5` ($N=3$) / `5.36e-5` ($N=5$), `upwind + local_ck` (LTS4, $C=0.38$) slips **`2.89e-2` ($N=3$) / `2.64e-2` ($N=5$)**, and **`FC-WB-ADER-LTS4` ($\varepsilon = 0, C=0.38$) achieves EXACT `0.000000e+00` spurious slip for both $N=3$ and $N=5$**!

---

## 7. Three-Dimensional Native FP64 CUDA C++ GPU Verification, Full 30 s SCEC TPV5 Rupture, and Three-Tier Speedup Analysis (`code/cuda3d/`)

All 3D benchmarks were executed in native IEEE FP64 precision on a single **NVIDIA A100-SXM4-80GB GPU** (compared directly against a dual-socket **48-core AMD EPYC 7F72** OpenMP FP64 CPU implementation verified to `< 2.8e-13` relative $L^\infty$ residual agreement).

### 7.1 High-Order 3D Tetrahedral Convergence & Discontinuous Static Equilibria (`test1_wave_conv_3d.json`, `test2_eq_fixed_point_3d.json`)
- **3D Temporal Convergence** ($N=3, 4, 5$, $\varepsilon \equiv 0$): `FC-WB-ADER-LTS` recovers exact temporal orders **4.01, 5.01, 6.02** (GTS), **4.01, 4.99, 6.01** (2:1 LTS), and **4.00** (4:1 LTS), whereas `wb + lagged` collapses to **2.00** across all degrees. Simultaneous $(h, \Delta t)$ refinement up to `24,576` tetrahedra yields full-state $L^2$ rates **4.03** ($N=3$), **4.84** ($N=4$), and **5.76** ($N=5$).
- **3D Static Equilibrium & 40-Node Near-Critical Barrier ($\delta = 10^{-4}$ MPa)**: On a graded 3D tetrahedral fault mesh ($\mathrm{res}_{\mathrm{WB,scaled}} = 2.62\times 10^{-13}$), `wb + local_ck` exhibits exact $O(\Delta t^2)$ drift (`4.0000x` doubling ratios) and slips `2.85e-4 m` across `39/40` nodes at $C=0.10$; `upwind + local_ck` (4:1 LTS, $C=0.38$) slips **`7.19e-2 m` across all `40/40` nodes**; **`FC-WB-ADER-LTS` ($\varepsilon \equiv 0$, $C=0.38$)** holds drift at `2.89e-15`–`1.32e-13` and achieves **exact `0.000000e+00 m` across `0/40` nodes** in GTS, 2:1 LTS, and 4:1 LTS.

### 7.2 3D 5-Cluster TPV5 LTS Stability & Full 30 s Dynamic Rupture (`test_g3_p4b_lts_3d.json`, `tpv5_h500_*.json`)
- **Locked 5-Cluster TPV5 Tetrahedral LTS Stability (`tpv5_lts_h500.msh`, `116,142` tets, `1:2:4:8:16` clusters)**:
  - `wb + local_ck` blows up (`1.28e6x` at O4, `5.32e10x` at O6).
  - `wb + lagged + global_eps` stays bounded in GTS (`0.539` / `0.671`) yet blows up in 10–15 macrosteps under 5-cluster LTS (`7.51e13x` at O4, `2.16e10x` at O6, $\Gamma\Delta t_{\max} \approx 4.0 > X_{\mathrm{re}}$).
  - **`FC-WB-ADER-LTS` ($\varepsilon \equiv 0$)** stays strictly bounded (`0.405 E_0` at O4, `0.503 E_0` at O6).
- **Full 30 s 3D SCEC TPV5 Spontaneous Dynamic Rupture (`116,142` tets, `5,074` fault triangles, `41,837` active fault quadrature nodes, `20.9M` FP64 DOFs, 5-cluster LTS, $C=0.38$, `1.07 GiB` VRAM; all 3D TPV5 runs use `--pred=fc_ader` with default `--fault=frozen_fwd`, consistent with $C^0$ linear slip-weakening kink regularity)**:
  - `wb + lagged + global_eps` (5-cl LTS): **blows up at `t = 0.305 s`** (45 macrosteps).
  - `wb + local_ck` (5-cl LTS): **blows up at `t = 2.541 s`** (375 macrosteps).
  - `upwind + local_ck` (5-cl LTS): reaches `30.0 s` (`323.3 s` wall time), but produces localized stress-jump edge spikes (`max D = 14.11 m`) and **`0.811 m` of spurious post-arrest slip (`t = 20–30 s`) across `1,795` fault nodes** (`max |V|(30 s) = 0.0665 m/s`) concentrated along the `62 MPa` heterogeneous barrier boundary.
  - **`FC-WB-ADER-LTS` ($\varepsilon \equiv 0$, 5-cl LTS)**: completes all `30.0 s` (`4,427` macrosteps) in **`429.4 s` (`7.16 min`, `3.45 GDOF/s` effective LTS throughput)**, recovers smooth physical SCEC TPV5 slip (**`max D = 5.7215 m`**, matching GTS `CFL = 0.10` `5.7215 m` to 5 digits), and achieves **exact `0.000000e+00 m` post-arrest slip (`t = 20–30 s`) across `0 / 41,837` active fault nodes and `max |V|(30 s) = 0.000000e+00 m/s`**.

### 7.3 Three-Tier Hardware & Algorithmic Speedup Benchmarks (`test4_speedup_bench_3d.json`)
Measured directly on **1× NVIDIA A100-SXM4-80GB GPU** vs **Dual-Socket 48-Core AMD EPYC 7F72 OpenMP FP64 CPU** (verified CPU/GPU residual relative $L^\infty$ difference: `8.90e-14` at O4, `1.50e-13` at O5, `2.79e-13` at O6):

| Case & Mesh (FP64 DOFs, 5 Clusters) | VRAM | Eff. A100 Throughput | **LTS vs GTS** (same CFL) | **LTS vs `ck`-GTS** (`CFL=0.10` / `0.08`) | **A100 vs 48c EPYC** (vs 1c) | **Combined: A100+LTS vs 48c `ck`-GTS 0.10** |
|---|---:|---:|---:|---:|---:|---:|
| `h500` O4 ($N=3$, `20.9M` DOFs, $R_{\text{th}}=3.02\times$) | `1.07 GiB` | `3.48 GDOF/s` | **`2.18×`** | **`5.74×`** / **`7.17×`** | **`7.45×`** (`249×`) | **`42.7×`** (`5.05 hr` $\to$ `7.16 min`) |
| `h500` O5 ($N=4$, `36.6M` DOFs, $R_{\text{th}}=3.02\times$) | `2.36 GiB` | `1.91 GDOF/s` | **`2.23×`** | **`4.98×`** / **`6.22×`** | **`8.25×`** (`230×`) | **`41.1×`** |
| `h500` O6 ($N=5$, `58.5M` DOFs, $R_{\text{th}}=3.02\times$) | `4.17 GiB` | `1.34 GDOF/s` | **`2.60×`** | **`5.07×`** / **`6.34×`** | **`8.77×`** (`218×`) | **`44.5×`** |
| `h300` O4 ($N=3$, `54.0M` DOFs, $R_{\text{th}}=2.32\times$) | `2.74 GiB` | `2.74 GDOF/s` | **`1.62×`** | **`4.56×`** / **`5.69×`** | — | — |
| `h300` O5 ($N=4$, `94.6M` DOFs, $R_{\text{th}}=2.32\times$) | `6.08 GiB` | `1.51 GDOF/s` | **`1.74×`** | **`4.12×`** / **`5.15×`** | — | — |
| `h300` O6 ($N=5$, `151.3M` DOFs, $R_{\text{th}}=2.32\times$) | `10.78 GiB` | `1.59 GDOF/s` | **`2.14×`** | **`4.44×`** / **`5.55×`** | — | — |

---

## 8. Theorem 3 Friction-Law Universality (`coupled_gl`: LSW + Rate-and-State), Dual Bimaterial WB ($Z^- \neq Z^+$), and Full 30 s 3D TPV5 Reference Comparison (`v1.2-preprint`)

### 8.1 Dual Heterogeneous / Bimaterial WB Flux & Exact Energy Identity
On an interior face separating materials with impedances $Z^- \neq Z^+$, the exact dual Riemann flux
$$
s_n^* = \frac{Z^+ s_n^- + Z^- s_n^+ + \alpha_v Z^- Z^+ [v]}{Z^- + Z^+}, \qquad
v^* = \frac{Z^- v^- + Z^+ v^+ + \alpha_\sigma [s_n]}{Z^- + Z^+}
$$
satisfies exact semi-discrete interface dissipation $\dot{E}_{\mathrm{face}} = -\alpha_v \frac{Z^- Z^+}{Z^- + Z^+}[v]^2 - \alpha_\sigma \frac{[s_n]^2}{Z^- + Z^+} \le 0$. Setting $\alpha_v = 1, \alpha_\sigma = 0$ eliminates stress-jump lift identically at rest ($v^\pm = 0 \implies v^* - v^\pm = 0$) across arbitrary material contrasts $Z^- \neq Z^+$ and discontinuous stresses $[s_n] \neq 0$. Verified in both 2D (`code/theory_2d/results/g5_coupled_gl_and_bimaterial.json`, $Z^+/Z^- = 2.5$: semi-discrete energy identity relative error `0.00e+00`, 1-step 1:2:4 LTS drift `1.37e-15`–`1.54e-15`, exact `0.000000e+00` barrier slip) and 3D CUDA (`code/cuda3d/results/test7_bimaterial_3d.json`, `--test=bimaterial_3d`, $Z^+/Z^- = 2.50$ across curved fault faces and $1.80$ across oblique interior Kuhn faces: 3D active energy identity relative error `6.41e-17`–`2.28e-16` across $N=3,4,5$ for LSW and RSF-Aging; 3D 1:2:4 LTS 1-step drift `1.34e-16`–`4.86e-16` and 50-macrostep near-critical $\delta = 10^{-4}$ barrier slip `0.000000e+00 m` across `0/800` nodes at $N=3,4,5$ vs. `3.00e-5 m` on `25/800` nodes for `wb + local_ck` and `3.28e-3 m` on `116/800` nodes for `upwind + local_ck`).

### 8.2 Theorem 3: Friction-Law-Universal Orders 4–6 (`coupled_gl`: Slip-Weakening + Rate-and-State Aging & Slip Laws)
For any smooth constitutive DAE $\tau_{\mathrm{lock}}(q) - \eta_{\mathrm{rad}} V = \mathcal{T}(V, \bm{\theta}, \sigma_n)$, $\dot{\bm{\theta}} = \bm{\mathcal{G}}(V, \bm{\theta}, \sigma_n)$ with strictly positive radiation-rate tangent $\eta_{\mathrm{rad}} + \partial_V \mathcal{T} > 0$, pairing node-local implicit-function Cauchy-product Taylor-jet fault prediction ($V_{[r]} = (\tau_{\mathrm{lock},[r]} - \mathcal{T}_{[r]}^{(0)})/(\eta_{\mathrm{rad}} + \partial_V \mathcal{T}(t^n))$ solved in closed form at stages $k \ge 2$ with zero extra Newton iterations!) with the $Q_t = N+1$ Gauss–Legendre spectral integration matrix $A_{jm}^{\mathrm{GL}} = \int_0^{\hat{\tau}_j} \ell_m(s)\,ds$ Picard collocation corrector restores full $(N+1)$-th temporal order universally while leaving Theorems 1 and 2 invariant:
- **2D Unstructured Triangles (`g5_coupled_gl_and_bimaterial.json`, verified against 2048-step RK4 to `< 5e-13`)**:
  - Linear & smooth exponential slip-weakening (GTS & 2:1 LTS): `frozen_fwd` (`0.95–0.99`), `frozen_gl` (`2.01–2.02`), **`coupled_gl` = `4.07–4.08` ($N=3$), `5.13–5.14` ($N=4$), `6.19–6.24` ($N=5$)** (up to `3.04e8×` lower error).
  - Regularized Dieterich–Ruina **Rate-and-State Aging Law** (`lts2_rsf_aging`): `frozen_fwd` (`0.98–0.99`), `frozen_gl` (`2.01–2.02`), **`coupled_gl` = `4.07` (`9.39e-9`), `5.13` (`6.22e-10`), `6.24` (`9.54e-12`, `3.26e6×` gain)**.
  - Regularized Dieterich–Ruina **Rate-and-State Slip Law** (`lts2_rsf_slip`): `frozen_fwd` (`0.99–1.00`), `frozen_gl` (`2.01–2.02`), **`coupled_gl` = `4.07` (`9.44e-9`), `5.13` (`6.19e-10`), `6.24` (`9.47e-12`, `1.09e7×` gain)**.
  - **Quasi-Static RSF Post-Arrest Creep (1:2:4 LTS on $K=366$ graded triangles, 40 macros, $C=0.38$)**: On physical creep increment $\Delta D_{\mathrm{ref}} = 1.78\times 10^{-8}$ ($N=3$) and $1.13\times 10^{-8}$ ($N=5$) starting from $D(0)=0$, `upwind + local_ck` injects `1.06e-2`–`2.76e-2` relative elastic stress error and inflates creep by `+30.0%–48.5%` (`5.33e-9`–`5.48e-9` absolute slip error vs. $\Delta D_{\mathrm{ref}}$), whereas **`FC-WB-ADER-LTS` tracks $\Delta D_{\mathrm{ref}}$ to `1.98e-12`–`3.55e-12` relative creep discrepancy (`3.52e-20`–`4.01e-20` absolute slip discrepancy from $D(0)=0$, `1.4e11×–1.5e11×` lower slip error) and `2.59e-15`–`2.88e-13` stress error (`9.6e10×–4.1e12×` lower)**.
- **3D NVIDIA A100 CUDA Homogeneous & Bimaterial Tetrahedra (`test5_coupled_gl_3d.json`, `test7_bimaterial_3d.json`, variable $\sigma_n(t)$ + rotating 3D rake $\bm{e}(t)$)**:
  - 3D Oblique Slip-Weakening (GTS & 2:1 LTS; RK3 cross-check `3.35e-12`): `frozen_fwd` (`1.00–1.01`), `frozen_gl` (`2.00–2.01`), **`coupled_gl` = `4.03` ($N=3$), `5.05–5.06` ($N=4$), `6.11–6.14` ($N=5$, down to `5.02e-14` — `2.09e9×` gain)**.
  - 3D Regularized **Rate-and-State Aging Law** (`lts2_rsf_aging`; 2048-step 3D SSP-RK3 cross-check `1.24e-11`): `frozen_fwd` (`1.13–1.36`), `frozen_gl` (`2.01`), **`coupled_gl` = `4.03` (`2.46e-9`), `5.05` (`1.88e-11`), `6.14` (`4.69e-14`, `3.65e8×` gain over `frozen_fwd`, `ref_err = 1.87e-15`)**.
  - 3D **Bimaterial ($Z^+/Z^- = 2.50$ Fault & $1.80$ Interior)** 2:1 LTS Active Sliding (`test7_bimaterial_3d.json`; 3D GTS SSP-RK3 cross-check `7.58e-12`–`8.32e-12`): `frozen_fwd` (`1.01–1.41`), `frozen_gl` (`2.00`), **`coupled_gl` = `4.03` (`1.63e-9` LSW, `1.50e-9` RSF-Aging), `5.07` (`1.30e-11` LSW, `1.22e-11` RSF-Aging), `6.16–6.17` (`5.04e-14` LSW, `4.64e-14` RSF-Aging)**.

### 8.3 Full 30 s 3D SCEC TPV5 Validation against Completed `GTS CFL=0.10` Reference (`tpv5_3d_gts010_comparison_summary.json`)
Comparing 5-cluster `FC-WB-ADER-LTS` (`429.40 s` = `7.16 min`) directly against the completed full-30 s `wb + local_ck` GTS `CFL = 0.10` reference (`3,010.87 s` = `50.18 min`, `269,144` global steps) across all `41,837` active fault nodes (`544.50 km²` split fault):
- **Measured 30 s wall-clock speedup**: **`7.012×`** (`3,010.87 s` $\to$ `429.40 s`).
- **Pointwise final-slip comparison vs. the same-flux WB GTS reference**: `FC-WB-ADER-LTS` RMS difference **`8.16e-5 m`** (`0.0022%` rel. $L^2$, measuring temporal discretization error under 5-cluster LTS at `CFL = 0.38`, whereas `wb + local_ck` diverges at `2.54 s`); `upwind + local_ck` differs from the WB reference by **`0.655 m`** (`17.85%` rel. $L^2$, reflecting mainly the difference in interior-face flux, not an upwind temporal error).
- **Quadrature-integrated seismic moment $M_0$**: `GTS C=0.10` (WB) = `4.92121e19 N·m`, `FC-WB-ADER-LTS` = `4.92113e19 N·m` (**`0.0016%` difference**, exact `0.0 m³` late potency, matching the WB reference), `upwind + local_ck` = `5.12812e19 N·m` (**`+4.20%` relative to WB reference**, `9.312e4 m³` late potency over `20–30 s`).
