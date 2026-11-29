#!/usr/bin/env python3
"""
Master runner for the 2D Unstructured Triangle + Multi-Rate LTS Verification Suite (`theory_2d/`).
Runs:
  1. self_test_dg_tri2d.py       — PKDO basis orthonormality, discrete SBP, energy dissipation, LTS conservation
  2. run_g2_convergence.py       — Gate G2: 4th, 5th, 6th order GTS & 2:1 LTS convergence vs 2nd-order lagged
  3. run_g3_spectra_and_p4b.py   — Gate G3: Bloch & full-mesh 2:1 LTS spectra + 6-level P4b coarse blowup reproduction
  4. run_g1_g4_fault_rupture_lts.py — Gates G1 & G4: Discontinuous WB equilibrium, near-critical barrier, and t=80 dynamic rupture LTS
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = [
    'self_test_dg_tri2d.py',
    'run_g2_convergence.py',
    'run_g3_spectra_and_p4b.py',
    'run_g1_g4_fault_rupture_lts.py',
]


def main():
    for s in SCRIPTS:
        path = os.path.join(HERE, s)
        print(f"\n==================== Running {s} ====================", flush=True)
        subprocess.run([sys.executable, path], check=True)
    print("\nALL 2D UNSTRUCTURED TRIANGLE + MULTI-RATE LTS GATES COMPLETED SUCCESSFULLY!")


if __name__ == '__main__':
    main()
