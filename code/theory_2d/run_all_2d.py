#!/usr/bin/env python3
"""
Master runner for the 2D Unstructured Triangle + Multi-Rate LTS & Independent 1D Verification Suite (`theory_2d/`).
Runs:
  1. self_test_dg_tri2d.py               — PKDO basis orthonormality, discrete SBP, energy dissipation, LTS conservation
  2. verify_theorems_1d_and_mr_rk.py     — Independent 1D bimaterial 1:2:4 LTS Theorem 1/3 & multirate RK4 comparison
  3. run_g2_convergence.py               — Gate G2: 4th, 5th, 6th order GTS & 2:1 LTS convergence vs 2nd-order lagged
  4. run_g3_spectra_and_p4b.py           — Gate G3: Bloch & full-mesh 2:1 LTS spectra + 6-level P4b coarse blowup reproduction
  5. run_g1_g4_fault_rupture_lts.py      — Gates G1 & G4: Discontinuous WB equilibrium, near-critical barrier, and t=80 dynamic rupture LTS
  6. run_g5_coupled_gl_and_bimaterial.py — Theorem 3 LSW/RSF Aging & Slip convergence, bimaterial WB, and quasi-static RSF creep
  7. run_complete_rsf_demo.py            — End-to-end 24 s RSF Aging bilateral rupture-to-afterslip 1:2:4 LTS demo (Figure 14)
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = [
    "self_test_dg_tri2d.py",
    "verify_theorems_1d_and_mr_rk.py",
    "run_g2_convergence.py",
    "run_g3_spectra_and_p4b.py",
    "run_g1_g4_fault_rupture_lts.py",
    "run_g5_coupled_gl_and_bimaterial.py",
    "run_complete_rsf_demo.py",
]


def main():
    for s in SCRIPTS:
        path = os.path.join(HERE, s)
        print(f"\n==================== Running {s} ====================", flush=True)
        subprocess.run([sys.executable, path], check=True)
    print("\nALL 2D & INDEPENDENT 1D VERIFICATION GATES COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
