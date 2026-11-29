#!/usr/bin/env python3
"""Master reproducible benchmark runner for the 3D FP64 CUDA C++ FC-WB-ADER-LTS Engine.
Zero hardcoded server paths; binds to one GPU and keeps VRAM strictly < 10 GB.
"""
import hashlib
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
BIN = os.path.join(ROOT, "wb_ader3d_gpu")
RES_DIR = os.path.join(ROOT, "results")
MESH_DIR = os.path.join(ROOT, "meshes")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_cmd(cmd, env=None):
    print(">>", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)


def run_tpv5_case(tag: str, mesh_rel: str, flux: str, pred: str, ts: str,
                  lts_levels: int, cfl: float, eps: float, tend: float, env: dict,
                  fault: str = "frozen_fwd"):
    jpath = os.path.join(RES_DIR, f"{tag}.json")
    bpath = os.path.join(RES_DIR, f"{tag}.bin")
    npath = os.path.join(RES_DIR, f"{tag}.npz")
    run_cmd([
        BIN,
        "--test=tpv5",
        f"--mesh={mesh_rel}",
        f"--flux={flux}",
        f"--pred={pred}",
        f"--fault={fault}",
        f"--ts={ts}",
        f"--lts_levels={lts_levels}",
        f"--cfl={cfl}",
        f"--eps={eps}",
        f"--tend={tend}",
        f"--out_json={jpath}",
        f"--out_bin={bpath}",
    ], env=env)
    run_cmd([sys.executable, os.path.join(HERE, "bin_to_npz.py"), bpath, npath], env=env)
    with open(jpath, "r") as f:
        meta = json.load(f)
    meta["npz_file"] = f"results/{tag}.npz"
    meta["npz_sha256"] = sha256_file(npath)
    with open(jpath, "w") as f:
        json.dump(meta, f, indent=2)
    return meta


def main():
    os.makedirs(RES_DIR, exist_ok=True)
    env = os.environ.copy()
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")

    only = set(sys.argv[1:])

    if not os.path.exists(BIN):
        run_cmd(["make", "-j4"], env=env)
    need_tpv5_mesh = (not only) or bool(only & {"g3", "speedup", "tpv5"})
    if need_tpv5_mesh and not os.path.exists(os.path.join(MESH_DIR, "tpv5_lts_h500.msh")):
        run_cmd([sys.executable, os.path.join(HERE, "gen_tpv5_meshes.py"), "h500", "h300"], env=env)

    if not only or "g1" in only:
        run_cmd([BIN, "--test=eq_fixed_point", "--out_json=results/test2_eq_fixed_point_3d.json"], env=env)
    if not only or "g2" in only:
        run_cmd([BIN, "--test=wave_conv", "--out_json=results/test1_wave_conv_3d.json"], env=env)
    if not only or "g3" in only:
        run_cmd([BIN, "--test=p4b_lts_blowup", "--mesh=meshes/tpv5_lts_h500.msh",
                 "--out_json=results/test_g3_p4b_lts_3d.json"], env=env)
    if not only or "speedup" in only:
        run_cmd([BIN, "--test=speedup_bench", "--mesh_dir=meshes",
                 "--out_json=results/test4_speedup_bench_3d.json"], env=env)
    if not only or "coupled_gl" in only:
        run_cmd([BIN, "--test=coupled_gl_3d",
                 "--out_json=results/test5_coupled_gl_3d.json"], env=env)
    if not only or "rsf3d" in only:
        run_cmd([BIN, "--test=rsf_rupture_3d",
                 "--out_json=results/test6_rsf_rupture_3d.json"], env=env)
    if not only or "bimat3d" in only:
        run_cmd([BIN, "--test=bimaterial_3d",
                 "--out_json=results/test7_bimaterial_3d.json"], env=env)

    if not only or "tpv5" in only:
        summary = {"runs": {}}
        cases = [
            # Mesh 1: h_fault = 500 m unstructured graded 3D tet mesh
            ("tpv5_h500_wb_local_ck_lts_cfl038",    "meshes/tpv5_lts_h500.msh", "wb",     "local_ck", "lts", 5, 0.38, 0.0, 30.0),
            ("tpv5_h500_wb_local_ck_gts_cfl008",    "meshes/tpv5_lts_h500.msh", "wb",     "local_ck", "gts", 1, 0.08, 0.0, 30.0),
            ("tpv5_h500_wb_local_ck_gts_cfl010",    "meshes/tpv5_lts_h500.msh", "wb",     "local_ck", "gts", 1, 0.10, 0.0, 30.0),
            ("tpv5_h500_wb_lagged_v3_lts_cfl038",   "meshes/tpv5_lts_h500.msh", "wb",     "lagged",   "lts", 5, 0.38, 4.6, 30.0),
            ("tpv5_h500_upwind_local_ck_lts_cfl038","meshes/tpv5_lts_h500.msh", "upwind", "local_ck", "lts", 5, 0.38, 0.0, 30.0),
            ("tpv5_h500_wb_fc_ader_gts_cfl038",     "meshes/tpv5_lts_h500.msh", "wb",     "fc_ader",  "gts", 1, 0.38, 0.0, 30.0),
            ("tpv5_h500_wb_fc_ader_lts_cfl038",     "meshes/tpv5_lts_h500.msh", "wb",     "fc_ader",  "lts", 5, 0.38, 0.0, 30.0),
            # Mesh 2: h_fault = 300 m fine unstructured graded 3D tet mesh (305,674 tets)
            ("tpv5_h300_wb_local_ck_lts_cfl038",    "meshes/tpv5_lts_h300.msh", "wb",     "local_ck", "lts", 5, 0.38, 0.0, 30.0),
            ("tpv5_h300_wb_local_ck_gts_cfl010",    "meshes/tpv5_lts_h300.msh", "wb",     "local_ck", "gts", 1, 0.10, 0.0, 30.0),
            ("tpv5_h300_upwind_local_ck_lts_cfl038","meshes/tpv5_lts_h300.msh", "upwind", "local_ck", "lts", 5, 0.38, 0.0, 30.0),
            ("tpv5_h300_wb_fc_ader_lts_cfl038",     "meshes/tpv5_lts_h300.msh", "wb",     "fc_ader",  "lts", 5, 0.38, 0.0, 30.0),
        ]
        for args in cases:
            tag = args[0]
            summary["runs"][tag] = run_tpv5_case(*args, env=env)

        # Compute explicit A100 speedup ratios
        for res in ["h500", "h300"]:
            fc_lts = summary["runs"].get(f"tpv5_{res}_wb_fc_ader_lts_cfl038")
            ck_gts10 = summary["runs"].get(f"tpv5_{res}_wb_local_ck_gts_cfl010")
            if fc_lts and ck_gts10 and not fc_lts["blew_up"]:
                summary[f"speedup_{res}_fc_lts_vs_ck_gts010"] = (
                    ck_gts10["wall_clock_s"] / max(fc_lts["wall_clock_s"], 1e-9)
                )
        fc_gts = summary["runs"].get("tpv5_h500_wb_fc_ader_gts_cfl038")
        fc_lts = summary["runs"].get("tpv5_h500_wb_fc_ader_lts_cfl038")
        if fc_gts and fc_lts:
            summary["speedup_h500_fc_lts_vs_fc_gts"] = (
                fc_gts["wall_clock_s"] / max(fc_lts["wall_clock_s"], 1e-9)
            )

        out_sum = os.path.join(RES_DIR, "test4_a100_speedup_summary.json")
        with open(out_sum, "w") as f:
            json.dump(summary, f, indent=2)
        print("Saved summary:", out_sum)


if __name__ == "__main__":
    main()
