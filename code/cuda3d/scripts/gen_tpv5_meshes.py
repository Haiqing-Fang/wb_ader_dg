#!/usr/bin/env python3
"""Generate genuine 3D unstructured graded tetrahedral SCEC TPV5 Gmsh meshes
with multi-rate LTS grading (h_fault = 500 m and h_fault = 300 m) inside cuda3d/meshes/.
"""
import os
import shutil
import subprocess
import sys

GMSH_BIN = os.environ.get("GMSH_BIN") or shutil.which("gmsh") or "gmsh"
HERE = os.path.dirname(os.path.abspath(__file__))
MESH_DIR = os.path.abspath(os.path.join(HERE, "..", "meshes"))

GEO_TEMPLATE = """// 3D SCEC TPV5 Unstructured Graded Tetrahedral Mesh for WB-ADER-LTS GPU
// Planar vertical strike-slip fault y = 0, free surface z = 0, absorbing outer walls.
// Fault surface extends to 16.5 km so the 15 km SCEC frictional barrier sits cleanly
// inside split fault elements; stress patches at x=0, +-7.5 km are unstructured (non-aligned).
lc_fault = {lc_fault};
lc_far   = {lc_far};
Fault_half  = 16500.0;
Fault_width = 16500.0;
Xmax = 42000.0; Xmin = -42000.0;
Ymax = 30000.0; Ymin = -30000.0;
Zmin = -42000.0;

Point(1) = {{Xmin, Ymin, 0, lc_far}};
Point(2) = {{Xmin, Ymax, 0, lc_far}};
Point(3) = {{Xmax, Ymax, 0, lc_far}};
Point(4) = {{Xmax, Ymin, 0, lc_far}};
Line(1) = {{1, 2}};
Line(2) = {{2, 3}};
Line(3) = {{3, 4}};
Line(4) = {{4, 1}};
Line Loop(5) = {{1, 2, 3, 4}};
Plane Surface(1) = {{5}};
Extrude {{0, 0, Zmin}} {{ Surface{{1}}; }}

// Embedded split fault surface (y = 0, |x| <= 16.5 km, -16.5 km <= z <= 0)
Point(101) = {{-Fault_half, 0, 0, lc_fault}};
Point(102) = {{ Fault_half, 0, 0, lc_fault}};
Point(103) = {{ Fault_half, 0, -Fault_width, lc_fault}};
Point(104) = {{-Fault_half, 0, -Fault_width, lc_fault}};
Line(101) = {{101, 102}};
Line{{101}} In Surface{{1}};
Line(102) = {{102, 103}};
Line(103) = {{103, 104}};
Line(104) = {{104, 101}};
Line Loop(101) = {{101, 102, 103, 104}};
Plane Surface(101) = {{101}};
Surface{{101}} In Volume{{1}};

// Graded size field for genuine multi-rate LTS clustering (1x, 2x, 4x, 8x)
Field[1] = Distance;
Field[1].SurfacesList = {{101}};
Field[1].Sampling = 80;
Field[2] = Threshold;
Field[2].IField = 1;
Field[2].LcMin = lc_fault;
Field[2].LcMax = lc_far;
Field[2].DistMin = 2.0 * lc_fault;
Field[2].DistMax = 18000.0;
Background Field = 2;

Mesh.MeshSizeExtendFromBoundary = 0;
Mesh.MeshSizeFromPoints = 0;
Mesh.MeshSizeFromCurvature = 0;
Mesh.Algorithm3D = 1; // Delaunay 3D
Mesh.Optimize = 1;
Mesh.OptimizeNetgen = 0;

// SeisSol physical tags: 101 = Free surface, 103 = Dynamic Rupture Fault, 105 = Absorbing
Physical Surface(101) = {{1}};
Physical Surface(103) = {{101}};
Physical Surface(105) = {{14, 26, 22, 27, 18}};
Physical Volume(1) = {{1}};
"""


def build_mesh(name: str, lc_fault: float, lc_far: float):
    os.makedirs(MESH_DIR, exist_ok=True)
    geo_path = os.path.join(MESH_DIR, f"{name}.geo")
    msh_path = os.path.join(MESH_DIR, f"{name}.msh")
    with open(geo_path, "w") as f:
        f.write(GEO_TEMPLATE.format(lc_fault=lc_fault, lc_far=lc_far))
    cmd = [GMSH_BIN, "-3", "-format", "msh41", geo_path, "-o", msh_path]
    print("Running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    print(f"Generated {os.path.basename(msh_path)} ({os.path.getsize(msh_path)/1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    targets = sys.argv[1:] if len(sys.argv) > 1 else ["h500", "h300"]
    if "h500" in targets:
        build_mesh("tpv5_lts_h500", lc_fault=500.0, lc_far=5000.0)
    if "h300" in targets:
        build_mesh("tpv5_lts_h300", lc_fault=300.0, lc_far=4500.0)
