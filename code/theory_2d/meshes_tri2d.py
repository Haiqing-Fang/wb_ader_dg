#!/usr/bin/env python3
"""
Unstructured non-axis-aligned triangular mesh generators for 2D High-Order WB ADER-DG + Multi-Rate LTS.
Provides:
  1. make_periodic_unstructured_tri_mesh: Distorted non-axis-aligned periodic unstructured triangle mesh (GTS or graded 2:1 / 4:1 LTS).
  2. make_graded_fault_tri_mesh: Genuine unstructured staggered/perturbed triangular mesh with split fault on y=0 (|x| <= XB),
     where EVERY interior face touching the fault is oblique (ny != 0, eliminating the Cartesian axis-alignment artifact),
     and exact conforming 1 : 2 : 4 red-green unstructured triangle transitions (zero hanging nodes) for Multi-Rate LTS!
"""
import math
import numpy as np


def _ccw_triangles(verts, tris):
    """Ensure all triangles are oriented counter-clockwise (positive signed area)."""
    tris = np.array(tris, dtype=np.int64)
    p0, p1, p2 = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    area2 = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0])
    flip = area2 < 0
    if np.any(flip):
        tris[flip, 1], tris[flip, 2] = tris[flip, 2].copy(), tris[flip, 1].copy()
    return tris


def build_mesh_connectivity(verts, tris, periodic_box=None, fault_segment=None):
    """
    Build full face connectivity for an unstructured triangle mesh.
    Args:
      verts: (Nv, 2) float64 vertex coordinates. Notice: if fault_segment is given, vertices on y=0, |x|<=XB
             may either be pre-duplicated or split automatically here! Here we split fault edges cleanly by
             identifying edges lying on y=0 with midpoint |x| <= XB (one triangle has y_centroid > 0: plus/A side;
             one triangle has y_centroid < 0: minus/B side).
      tris: (K, 3) int64 CCW vertex indices.
      periodic_box: None or (Lx, Ly) for periodic identification on [0, Lx] x [0, Ly].
      fault_segment: None or XB (float): edges on |y| < 1e-12 with midpoint |x| <= XB become frictional fault faces!
    Returns dict with geometry, element metrics, interior faces, boundary faces, fault faces, and insphere radii.
    """
    verts = np.asarray(verts, dtype=np.float64)
    tris = _ccw_triangles(verts, tris)
    K = len(tris)

    p0, p1, p2 = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    xr = 0.5 * (p1[:, 0] - p0[:, 0])
    yr = 0.5 * (p1[:, 1] - p0[:, 1])
    xs = 0.5 * (p2[:, 0] - p0[:, 0])
    ys = 0.5 * (p2[:, 1] - p0[:, 1])
    J = xr * ys - xs * yr
    assert np.all(J > 0), f"Non-positive triangle Jacobian detected: min J = {J.min()}"

    rx, ry = ys / J, -xs / J
    sx, sy = -yr / J, xr / J
    area = 2.0 * J
    centroids = (p0 + p1 + p2) / 3.0

    # 3 edges per triangle: f=0 (v0->v1), f=1 (v1->v2), f=2 (v2->v0)
    edge_local = [(0, 1), (1, 2), (2, 0)]
    nx = np.zeros((K, 3), dtype=np.float64)
    ny = np.zeros((K, 3), dtype=np.float64)
    elen = np.zeros((K, 3), dtype=np.float64)
    for f, (a, b) in enumerate(edge_local):
        va = verts[tris[:, a]]
        vb = verts[tris[:, b]]
        dx = vb[:, 0] - va[:, 0]
        dy = vb[:, 1] - va[:, 1]
        L = np.hypot(dx, dy)
        elen[:, f] = L
        nx[:, f] = dy / L
        ny[:, f] = -dx / L

    perim = np.sum(elen, axis=1)
    r_in = 2.0 * area / perim  # exact inscribed circle radius

    # Map edges by geometric midpoint + sorted endpoint canonical key (supports periodic_box!)
    def canon_pt(pt):
        x, y = pt[0], pt[1]
        if periodic_box is not None:
            Lx, Ly = periodic_box
            x = x % Lx
            if abs(x - Lx) < 1e-11:
                x = 0.0
            y = y % Ly
            if abs(y - Ly) < 1e-11:
                y = 0.0
        return (round(float(x), 9), round(float(y), 9))

    edge_map = {}
    for e in range(K):
        for f, (a, b) in enumerate(edge_local):
            pa = verts[tris[e, a]]
            pb = verts[tris[e, b]]
            mid = 0.5 * (pa + pb)
            ka, kb, km = canon_pt(pa), canon_pt(pb), canon_pt(mid)
            key = (ka, kb, km) if ka <= kb else (kb, ka, km)
            edge_map.setdefault(key, []).append((e, f, pa, pb, mid))

    int_faces = []    # (eL, fL, eR, fR)
    bnd_faces = []    # (e, f)
    fault_faces = []  # (eA_plus, fA, eB_minus, fB, xA0, xA1) where normal nF=(0,1) points from B(y<0) to A(y>0)

    for key, items in edge_map.items():
        if len(items) == 2:
            (e0, f0, pa0, pb0, mid0), (e1, f1, pa1, pb1, mid1) = items
            if fault_segment is not None and abs(mid0[1]) < 1e-10 and abs(pa0[1]) < 1e-10 and abs(pb0[1]) < 1e-10 and abs(mid0[0]) <= fault_segment + 1e-9:
                # Identify A (above, centroid y > 0) and B (below, centroid y < 0)
                if centroids[e0, 1] > centroids[e1, 1]:
                    eA, fA, paA, pbA = e0, f0, pa0, pb0
                    eB, fB, paB, pbB = e1, f1, pa1, pb1
                else:
                    eA, fA, paA, pbA = e1, f1, pa1, pb1
                    eB, fB, paB, pbB = e0, f0, pa0, pb0
                # Note: for A (above y=0, CCW), edge on y=0 goes from right to left (x decreases, outward normal (0,-1));
                # for B (below y=0, CCW), edge on y=0 goes from left to right (x increases, outward normal (0,+1)).
                fault_faces.append((eA, fA, eB, fB, float(paB[0]), float(pbB[0])))
            else:
                int_faces.append((e0, f0, e1, f1))
        elif len(items) == 1:
            e0, f0, _, _, _ = items[0]
            bnd_faces.append((e0, f0))
        else:
            raise RuntimeError(f"Non-manifold edge {key} with {len(items)} incident triangles")

    # Sort fault faces from left to right by midpoint x
    fault_faces.sort(key=lambda item: 0.5 * (item[4] + item[5]))

    return {
        'verts': verts,
        'tris': tris,
        'K': K,
        'p0': p0, 'p1': p1, 'p2': p2,
        'xr': xr, 'yr': yr, 'xs': xs, 'ys': ys,
        'rx': rx, 'ry': ry, 'sx': sx, 'sy': sy,
        'J': J, 'area': area, 'centroids': centroids,
        'nx': nx, 'ny': ny, 'elen': elen, 'r_in': r_in,
        'int_faces': np.array(int_faces, dtype=np.int64) if int_faces else np.zeros((0, 4), dtype=np.int64),
        'bnd_faces': np.array(bnd_faces, dtype=np.int64) if bnd_faces else np.zeros((0, 2), dtype=np.int64),
        'fault_faces': fault_faces,
        'periodic_box': periodic_box,
    }


def make_periodic_unstructured_tri_mesh(Mx=8, My=8, Lx=2.0, Ly=2.0, distort=0.14):
    """
    Create a genuinely non-axis-aligned unstructured periodic triangle mesh on [0, Lx] x [0, Ly]:
    Uses staggered odd-row offset + smooth periodic distortion + alternating diagonal splits so NO edges are axis-aligned!
    """
    hx = Lx / Mx
    hy = Ly / My
    # Build (Mx+1) x (My+1) grid, identifying periodic vertices only via build_mesh_connectivity(periodic_box=(Lx,Ly))
    X = np.zeros((Mx + 1, My + 1))
    Y = np.zeros((Mx + 1, My + 1))
    for i in range(Mx + 1):
        for j in range(My + 1):
            x0 = i * hx
            y0 = j * hy
            # Periodic smooth distortion (zero on periodicity modulo Lx, Ly!)
            dx = distort * hx * math.sin(2.0 * math.pi * x0 / Lx) * math.sin(2.0 * math.pi * y0 / Ly) + \
                 0.5 * distort * hx * math.sin(2.0 * math.pi * y0 / Ly)
            dy = distort * hy * math.cos(2.0 * math.pi * x0 / Lx) * math.sin(2.0 * math.pi * y0 / Ly) + \
                 0.5 * distort * hy * math.sin(2.0 * math.pi * x0 / Lx)
            # Ensure exact periodic offset between i=0 and i=Mx, j=0 and j=My!
            if i == Mx:
                X[i, j] = X[0, j] + Lx
                Y[i, j] = Y[0, j]
            elif j == My:
                X[i, j] = X[i, 0]
                Y[i, j] = Y[i, 0] + Ly
            else:
                X[i, j] = x0 + dx
                Y[i, j] = y0 + dy

    verts = np.column_stack([X.ravel(), Y.ravel()])
    def vid(i, j): return i * (My + 1) + j

    tris = []
    for i in range(Mx):
        for j in range(My):
            v00, v10, v01, v11 = vid(i, j), vid(i + 1, j), vid(i, j + 1), vid(i + 1, j + 1)
            if (i + j) % 2 == 0:
                tris.append([v00, v10, v11])
                tris.append([v00, v11, v01])
            else:
                tris.append([v00, v10, v01])
                tris.append([v10, v11, v01])

    mesh = build_mesh_connectivity(verts, tris, periodic_box=(Lx, Ly))
    mesh['levels'] = np.zeros(mesh['K'], dtype=np.int64)
    return mesh


def make_periodic_graded_lts_tri_mesh(M_coarse=6, Lx=2.0, Ly=2.0, distort=0.08):
    """
    Create a conforming 2:1 graded periodic unstructured triangular mesh on [0, Lx] x [0, Ly]
    with ZERO hanging nodes!
      - Central strip y in [0.25*Ly, 0.75*Ly] has fine resolution (2*M_coarse in x, fine dy), level = 0;
      - Outer strips y in [0, 0.25*Ly] and [0.75*Ly, Ly] have 2x coarser triangles (M_coarse in x, 2x dy), level = 1,
        connected across y = 0.25*Ly and y = 0.75*Ly by exact 3-triangle 2:1 conforming transition strips!
    """
    assert M_coarse % 2 == 0
    Mf = 2 * M_coarse
    hc = Lx / M_coarse
    hf = Lx / Mf

    # y-layers from 0 to Ly:
    # Coarse bottom: M_yc layers in [0, 0.20*Ly] with M_coarse x-divisions
    # Transition 1: [0.20*Ly, 0.30*Ly] from M_coarse (bottom) to Mf (top)
    # Fine middle: M_yf layers in [0.30*Ly, 0.70*Ly] with Mf x-divisions
    # Transition 2: [0.70*Ly, 0.80*Ly] from Mf (bottom) to M_coarse (top)
    # Coarse top: M_yc layers in [0.80*Ly, Ly] with M_coarse x-divisions
    M_yc = max(1, M_coarse // 4)
    M_yf = max(2, Mf // 2)

    verts = []
    tris = []
    levels = []

    def add_ring(y_val, M_div, stagger=0.0):
        idx = []
        h = Lx / M_div
        for i in range(M_div + 1):
            if i == M_div:
                x = verts[idx[0]][0] + Lx
                y = verts[idx[0]][1]
            else:
                x0 = i * h + stagger * h
                dx = distort * h * math.sin(2.0 * math.pi * x0 / Lx) * math.sin(2.0 * math.pi * y_val / Ly)
                dy = distort * (0.2 * h) * math.cos(2.0 * math.pi * x0 / Lx) * math.sin(2.0 * math.pi * y_val / Ly)
                x = x0 + dx
                y = y_val + dy
            idx.append(len(verts))
            verts.append([x, y])
        return idx

    # Build rings
    rings = []  # list of (y_val, M_div, vertex_indices)
    # Bottom coarse rings: j = 0 .. M_yc
    for j in range(M_yc + 1):
        yv = 0.22 * Ly * (j / M_yc)
        stg = 0.25 * (j % 2)
        rings.append(('C', M_coarse, add_ring(yv, M_coarse, stg)))
    # Fine middle rings: j = 0 .. M_yf covering [0.30*Ly, 0.70*Ly]
    for j in range(M_yf + 1):
        yv = (0.30 + 0.40 * (j / M_yf)) * Ly
        stg = 0.35 * (j % 2)
        rings.append(('F', Mf, add_ring(yv, Mf, stg)))
    # Top coarse rings: j = 0 .. M_yc covering [0.78*Ly, Ly]
    for j in range(M_yc + 1):
        yv = (0.78 + 0.22 * (j / M_yc)) * Ly
        if j == M_yc:
            # Periodic top ring MUST match bottom ring 0 shifted by +Ly!
            r0 = rings[0][2]
            idx = []
            for v0 in r0:
                idx.append(len(verts))
                verts.append([verts[v0][0], verts[v0][1] + Ly])
            rings.append(('C', M_coarse, idx))
        else:
            stg = 0.25 * ((j + 1) % 2)
            rings.append(('C', M_coarse, add_ring(yv, M_coarse, stg)))

    # Connect consecutive rings
    for r in range(len(rings) - 1):
        tA, MA, idxA = rings[r]
        tB, MB, idxB = rings[r + 1]
        if MA == MB:
            lvl = 0 if tA == 'F' else 1
            for i in range(MA):
                a0, a1 = idxA[i], idxA[i + 1]
                b0, b1 = idxB[i], idxB[i + 1]
                if (i + r) % 2 == 0:
                    tris.extend([[a0, a1, b1], [a0, b1, b0]])
                else:
                    tris.extend([[a0, a1, b0], [a1, b1, b0]])
                levels.extend([lvl, lvl])
        elif MA * 2 == MB:
            # Coarse A (bottom) -> Fine B (top): 3 triangles per coarse interval!
            for i in range(MA):
                c0, c1 = idxA[i], idxA[i + 1]
                f0, f1, f2 = idxB[2 * i], idxB[2 * i + 1], idxB[2 * i + 2]
                tris.extend([[c0, c1, f1], [c0, f1, f0], [c1, f2, f1]])
                levels.extend([0, 0, 0])  # Transition cells take fine step for conservative CFL safety
        elif MB * 2 == MA:
            # Fine A (bottom) -> Coarse B (top): 3 triangles per coarse interval!
            for i in range(MB):
                f0, f1, f2 = idxA[2 * i], idxA[2 * i + 1], idxA[2 * i + 2]
                c0, c1 = idxB[i], idxB[i + 1]
                tris.extend([[f0, f1, c0], [f1, c1, c0], [f1, f2, c1]])
                levels.extend([0, 0, 0])
        else:
            raise ValueError(f"Unsupported transition {MA} -> {MB}")

    mesh = build_mesh_connectivity(np.array(verts), np.array(tris), periodic_box=(Lx, Ly))
    # Reassign levels strictly from actual inscribed radius r_in so CFL on every cluster is 100% honest!
    r_min = mesh['r_in'].min()
    mesh['levels'] = np.where(mesh['r_in'] >= 1.95 * r_min, 1, 0).astype(np.int64)
    return mesh


def make_graded_fault_tri_mesh(hf=1.0, Lx_half=56.0, Ly_half=48.0, XB=20.0, lts_levels=2, asym=0.12):
    """
    Build a genuine unstructured non-axis-aligned graded triangular mesh on [-Lx_half, Lx_half] x [-Ly_half, Ly_half]
    with a frictional fault along y = 0, |x| <= XB:
      - Every triangle adjacent to y = 0 uses a staggered/perturbed apex so BOTH interior faces touching the fault
        are oblique (ny != 0, |ny| ~ 0.50), eliminating the axis-aligned Cartesian mesh artifact!
      - Exact conforming 1 : 2 : 4 red-green unstructured triangle grading away from the fault in +/- y,
        so outer boundaries lie at +/- Ly_half = +/- 48 (zero wall reflection can return to fault before t = 96 > 80!),
        with ZERO sponge damping anywhere in the domain!
    Args:
      hf: fault-zone element edge size along y = 0.
      lts_levels: 1 (GTS), 2 (2:1 LTS), or 3 (1:2:4 3-level LTS).
    """
    # Ensure Lx_half is a multiple of 4*hf so 1:2:4 x-divisions divide cleanly!
    unit = 4.0 * hf
    M_c4 = int(round(2.0 * Lx_half / unit))
    Lx_actual = 0.5 * M_c4 * unit
    Mf = 4 * M_c4       # number of fine segments of size hf across [-Lx_actual, Lx_actual]
    M2 = 2 * M_c4       # number of medium segments of size 2*hf

    verts = []
    tris = []

    def make_row(y_val, M_div, row_id, on_fault=False):
        h = (2.0 * Lx_actual) / M_div
        idx = []
        for i in range(M_div + 1):
            x = -Lx_actual + i * h
            y = y_val
            if 0 < i < M_div:
                if on_fault:
                    # Keep vertices that delimit XB exact if close, mild non-uniform x perturbation elsewhere
                    if abs(abs(x) - XB) > 0.25 * h and abs(abs(x) - 16.0) > 0.25 * h and abs(abs(x) - 5.0) > 0.25 * h:
                        x += 0.06 * h * math.sin(1.7 * i)
                else:
                    # Staggered half-cell shift on odd rows -> genuine equilateral/oblique unstructured triangles!
                    shift = 0.45 * h if (row_id % 2 == 1) else -0.05 * h
                    # Clamp near boundaries so vertices stay strictly inside (-Lx_actual, Lx_actual)
                    x_try = x + shift + asym * h * math.sin(1.3 * i + 0.7 * row_id)
                    x = max(-Lx_actual + 0.25 * h, min(Lx_actual - 0.25 * h, x_try))
                    y += 0.06 * abs(h) * math.cos(1.1 * i - 0.9 * row_id)
            idx.append(len(verts))
            verts.append([x, y])
        return idx

    # Build y = 0 shared row (note: build_mesh_connectivity splits fault edges |x| <= XB automatically between y>0 and y<0!)
    row0 = make_row(0.0, Mf, 0, on_fault=True)

    # Helper to build half-space (sgn = +1 for y > 0, sgn = -1 for y < 0)
    hy_f = 0.86 * hf
    n_fine_rows = 4          # y up to ~3.5*hf
    hy_2 = 2.0 * hy_f
    n_med_rows = 4           # y up to ~11.5*hf
    # Remaining distance to Ly_half covered by coarse 4*hf rows!
    y_after_med = (n_fine_rows + 1) * hy_f + n_med_rows * hy_2
    hy_4 = 4.0 * hy_f
    n_coarse_rows = max(2, int(math.ceil((Ly_half - y_after_med) / hy_4)))

    for sgn in (+1, -1):
        prev_M = Mf
        prev_idx = row0
        y_cur = 0.0
        rid = 1
        # 1. Fine zone (Mf divisions)
        for k in range(n_fine_rows):
            y_cur += hy_f
            cur_idx = make_row(sgn * y_cur, Mf, rid * sgn)
            for i in range(Mf):
                a0, a1 = prev_idx[i], prev_idx[i + 1]
                b0, b1 = cur_idx[i], cur_idx[i + 1]
                # Choose shorter diagonal for optimal unstructured triangle quality!
                d1 = np.hypot(verts[a0][0] - verts[b1][0], verts[a0][1] - verts[b1][1])
                d2 = np.hypot(verts[a1][0] - verts[b0][0], verts[a1][1] - verts[b0][1])
                if d1 <= d2:
                    tris.extend([[a0, a1, b1], [a0, b1, b0]])
                else:
                    tris.extend([[a0, a1, b0], [a1, b1, b0]])
            prev_idx = cur_idx
            rid += 1

        # 2. Conforming 2:1 transition Mf -> M2
        y_cur += 1.4 * hy_f
        cur_idx = make_row(sgn * y_cur, M2, rid * sgn)
        for i in range(M2):
            f0, f1, f2 = prev_idx[2 * i], prev_idx[2 * i + 1], prev_idx[2 * i + 2]
            c0, c1 = cur_idx[i], cur_idx[i + 1]
            tris.extend([[f0, f1, c0], [f1, c1, c0], [f1, f2, c1]])
        prev_idx = cur_idx
        prev_M = M2
        rid += 1

        # 3. Medium zone (M2 divisions)
        for k in range(n_med_rows):
            y_cur += hy_2
            cur_idx = make_row(sgn * y_cur, M2, rid * sgn)
            for i in range(M2):
                a0, a1 = prev_idx[i], prev_idx[i + 1]
                b0, b1 = cur_idx[i], cur_idx[i + 1]
                d1 = np.hypot(verts[a0][0] - verts[b1][0], verts[a0][1] - verts[b1][1])
                d2 = np.hypot(verts[a1][0] - verts[b0][0], verts[a1][1] - verts[b0][1])
                if d1 <= d2:
                    tris.extend([[a0, a1, b1], [a0, b1, b0]])
                else:
                    tris.extend([[a0, a1, b0], [a1, b1, b0]])
            prev_idx = cur_idx
            rid += 1

        # 4. Conforming 2:1 transition M2 -> M_c4
        y_cur += 1.4 * hy_2
        cur_idx = make_row(sgn * y_cur, M_c4, rid * sgn)
        for i in range(M_c4):
            f0, f1, f2 = prev_idx[2 * i], prev_idx[2 * i + 1], prev_idx[2 * i + 2]
            c0, c1 = cur_idx[i], cur_idx[i + 1]
            tris.extend([[f0, f1, c0], [f1, c1, c0], [f1, f2, c1]])
        prev_idx = cur_idx
        prev_M = M_c4
        rid += 1

        # 5. Coarse far-field zone (M_c4 divisions)
        for k in range(n_coarse_rows):
            y_cur += hy_4
            is_outer = (k == n_coarse_rows - 1)
            if is_outer:
                # Straight outer boundary y = sgn * y_cur
                h4 = (2.0 * Lx_actual) / M_c4
                cur_idx = []
                for i in range(M_c4 + 1):
                    cur_idx.append(len(verts))
                    verts.append([-Lx_actual + i * h4, sgn * y_cur])
            else:
                cur_idx = make_row(sgn * y_cur, M_c4, rid * sgn)
            for i in range(M_c4):
                a0, a1 = prev_idx[i], prev_idx[i + 1]
                b0, b1 = cur_idx[i], cur_idx[i + 1]
                d1 = np.hypot(verts[a0][0] - verts[b1][0], verts[a0][1] - verts[b1][1])
                d2 = np.hypot(verts[a1][0] - verts[b0][0], verts[a1][1] - verts[b0][1])
                if d1 <= d2:
                    tris.extend([[a0, a1, b1], [a0, b1, b0]])
                else:
                    tris.extend([[a0, a1, b0], [a1, b1, b0]])
            prev_idx = cur_idx
            rid += 1

    mesh = build_mesh_connectivity(np.array(verts), np.array(tris), periodic_box=None, fault_segment=XB)

    # Assign LTS cluster levels cleanly by actual element insphere radius r_in,
    # enforcing 2:1 grading between face-adjacent clusters AND forcing fault-adjacent elements to level 0!
    r_min = mesh['r_in'].min()
    if lts_levels <= 1:
        levels = np.zeros(mesh['K'], dtype=np.int64)
    else:
        max_lvl = lts_levels - 1
        levels = np.zeros(mesh['K'], dtype=np.int64)
        for lvl in range(1, max_lvl + 1):
            levels[mesh['r_in'] >= (2 ** lvl) * 0.92 * r_min] = lvl
        # Force all fault-adjacent triangles to level 0 (as in SeisSol DR clustering)
        for (eA, fA, eB, fB, _, _) in mesh['fault_faces']:
            levels[eA] = 0
            levels[eB] = 0
        # Enforce |level[eL] - level[eR]| <= 1 across every interior face (ripple-down CFL-safe smoothing)
        changed = True
        while changed:
            changed = False
            for (eL, _, eR, _) in mesh['int_faces']:
                if levels[eL] > levels[eR] + 1:
                    levels[eL] = levels[eR] + 1
                    changed = True
                elif levels[eR] > levels[eL] + 1:
                    levels[eR] = levels[eL] + 1
                    changed = True
    mesh['levels'] = levels
    return mesh
