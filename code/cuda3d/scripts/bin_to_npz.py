#!/usr/bin/env python3
"""Convert wb_ader3d_gpu raw binary fault/receiver output (.bin) to compressed .npz."""
import os
import struct
import sys
import numpy as np


def read_i32(f):
    return struct.unpack("<i", f.read(4))[0]


def read_f64(f):
    return struct.unpack("<d", f.read(8))[0]


def read_vec_f64(f):
    n = read_i32(f)
    if n <= 0:
        return np.zeros(0, dtype=np.float64)
    return np.frombuffer(f.read(8 * n), dtype=np.float64).copy()


def read_vec_i32(f):
    n = read_i32(f)
    if n <= 0:
        return np.zeros(0, dtype=np.int32)
    return np.frombuffer(f.read(4 * n), dtype=np.int32).copy()


def convert_bin_to_npz(bin_path: str, npz_path: str, remove_bin: bool = True):
    with open(bin_path, "rb") as f:
        order = read_i32(f)
        nfp = read_i32(f)
        num_fault_faces = read_i32(f)
        blew_up = read_i32(f)
        wall_s = read_f64(f)
        fault_x = read_vec_f64(f)
        fault_y = read_vec_f64(f)
        fault_z = read_vec_f64(f)
        mus = read_vec_f64(f)
        fin_D = read_vec_f64(f)
        fin_V = read_vec_f64(f)
        fin_rt = read_vec_f64(f)
        fin_pv = read_vec_f64(f)
        fin_Svec = read_vec_f64(f).reshape(-1, 3)
        fin_Ttot = read_vec_f64(f).reshape(-1, 3)
        hist_t = read_vec_f64(f)
        hist_maxV = read_vec_f64(f)
        hist_maxD = read_vec_f64(f)
        hist_energy = read_vec_f64(f)
        hist_max_v_bulk = read_vec_f64(f)

        snap_t = np.zeros(6, dtype=np.float64)
        snap_D_list, snap_V_list = [], []
        fpts = num_fault_faces * nfp
        for si in range(6):
            snap_t[si] = read_f64(f)
            d = read_vec_f64(f)
            v = read_vec_f64(f)
            snap_D_list.append(d if len(d) == fpts else np.full(fpts, np.nan))
            snap_V_list.append(v if len(v) == fpts else np.full(fpts, np.nan))

        recv_pf = read_vec_i32(f)
        nt = len(hist_t)
        recv_D = np.zeros((16, nt), dtype=np.float64)
        recv_V = np.zeros((16, nt), dtype=np.float64)
        for r in range(16):
            rd = read_vec_f64(f)
            rv = read_vec_f64(f)
            recv_D[r, :len(rd)] = rd
            recv_V[r, :len(rv)] = rv

    np.savez_compressed(
        npz_path,
        order=np.int32(order),
        nfp=np.int32(nfp),
        num_fault_faces=np.int32(num_fault_faces),
        blew_up=np.int32(blew_up),
        wall_clock_s=np.float64(wall_s),
        fault_x=fault_x,
        fault_y=fault_y,
        fault_z=fault_z,
        mus=mus,
        final_D=fin_D,
        final_V=fin_V,
        rupture_time=fin_rt,
        peak_V=fin_pv,
        final_Svec=fin_Svec,
        final_Ttot=fin_Ttot,
        hist_t=hist_t,
        hist_maxV=hist_maxV,
        hist_maxD=hist_maxD,
        hist_energy=hist_energy,
        hist_max_v_bulk=hist_max_v_bulk,
        snap_t=snap_t,
        snap_D=np.stack(snap_D_list, axis=0),
        snap_V=np.stack(snap_V_list, axis=0),
        recv_pf=recv_pf,
        recv_D=recv_D,
        recv_V=recv_V,
    )
    if remove_bin and os.path.exists(bin_path):
        os.remove(bin_path)
    print(f"Saved {npz_path} ({os.path.getsize(npz_path)/1e6:.2f} MB)")


if __name__ == "__main__":
    convert_bin_to_npz(sys.argv[1], sys.argv[2], remove_bin=(len(sys.argv) < 4 or sys.argv[3] != "--keep"))
