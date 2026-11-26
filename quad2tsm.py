"""Closed solid mesh (STL) -> quad remesh -> Fusion T-spline file (.tsm).

Fusion (Personal, no Design Extension) can't Organic-convert meshes, but it can load a
.tsm via TSplineBodies.addByTSMFile. The T-spline body is smooth, and finishing the form
gives a smooth B-rep solid you can print or edit.

Usage:
  uv run --no-project --with pymeshlab --with numpy --with pynanoinstantmeshes \
    python quad2tsm.py in.stl out.tsm [--quad 2.0] [--fit 15]

--quad: target quad edge length in mm (keep it under the wall thickness so rims survive).
--fit:  iterations moving control points so the smooth surface passes through the scan.

TSM layout (reverse-engineered from a Fusion box): one "l" link per half-edge:
  l <prev> <next> <twin> <vertex> <face> <edge> 0
next walks CCW seen from outside; the link starts at <vertex>.
f/e/v lines point at one link each; "0g x y z 1" are control points in cm.
"""

import argparse

import numpy as np
import pymeshlab
import pynanoinstantmeshes as pim

HEADER = """#TS0200

degree 3
cap-type G1CAPS
star-smoothness 0
units 1 meters
end-conditions SUBD_CREASES
star-knot-rule NURCCS
"""
FOOTER = """
tol 1.00000000000000008e-05
geom-tol 1.00000000000000008e-05
ver 992
behavior-version 14.2.0
compat-version 13.3.0
"""


def load(path):
    ms = pymeshlab.MeshSet()
    ms.load_new_mesh(path)
    m = ms.current_mesh()
    return m.vertex_matrix().astype(np.float32), m.face_matrix().astype(np.uint32)


def drop_valence2(faces):
    """A vertex touching only 2 faces makes those faces share 2 edges, which Fusion rejects
    ("T-Spline topology problem"). Removing the vertex from both faces fixes it (quads -> tris)."""
    while True:
        count = {}
        for f in faces:
            for v in f:
                count[v] = count.get(v, 0) + 1
        bad = {v for v, n in count.items() if n == 2}
        if not bad:
            return faces
        print("dropping", len(bad), "valence-2 vertices")
        faces = [g for g in ([v for v in f if v not in bad] for f in faces) if len(g) >= 3]


def clean_polys(V, Q):
    """Drop repeated corners (degenerate quads = triangles), empty faces and unused verts."""
    faces = []
    for q in Q:
        f = [int(v) for i, v in enumerate(q) if v != q[i - 1]]
        if len(f) >= 3:
            faces.append(f)
    faces = drop_valence2(faces)
    used = sorted({v for f in faces for v in f})
    remap = {v: i for i, v in enumerate(used)}
    return V[used].astype(float), [[remap[v] for v in f] for f in faces]


def half_edges(faces):
    """Return links as dict (u,v) -> link index plus arrays; fails loudly if not closed manifold."""
    links, key = [], {}
    for fi, f in enumerate(faces):
        n = len(f)
        base = len(links)
        for i in range(n):
            u, v = f[i], f[(i + 1) % n]
            if (u, v) in key:
                raise SystemExit(f"non-manifold / flipped edge {u}-{v}")
            key[(u, v)] = base + i
            links.append([base + (i - 1) % n, base + (i + 1) % n, -1, u, fi, -1])
    for (u, v), li in key.items():
        if (v, u) not in key:
            raise SystemExit(f"open edge {u}-{v}: mesh is not closed")
        links[li][2] = key[(v, u)]
    edge = 0
    for li, l in enumerate(links):
        if l[5] == -1:
            l[5] = links[l[2]][5] = edge
            edge += 1
    return links, edge


def limit_points(P, faces, nbr, diag):
    """Approximate Catmull-Clark limit position of each control vertex."""
    L = np.empty_like(P)
    for i in range(len(P)):
        n = len(nbr[i])
        e = P[nbr[i]].sum(0)
        f = sum(P[d].mean(0) if len(d) > 1 else P[d[0]] for d in diag[i])
        L[i] = (n * n * P[i] + 4 * e + f) / (n * (n + 5))
    return L


def neighbours(nv, faces):
    nbr = [set() for _ in range(nv)]
    diag = [[] for _ in range(nv)]
    for f in faces:
        n = len(f)
        for i, v in enumerate(f):
            nbr[v].update((f[i - 1], f[(i + 1) % n]))
            far = [f[(i + k) % n] for k in range(2, n - 1)]  # quad: the opposite corner
            diag[v].append(far if far else [f[i - 1], f[(i + 1) % n]])
    return [list(s) for s in nbr], diag


def fit(target, faces, iters):
    nbr, diag = neighbours(len(target), faces)
    P = target.copy()
    for k in range(iters):
        err = target - limit_points(P, faces, nbr, diag)
        P += err
        if k in (0, iters - 1):
            print(f"fit iter {k}: max err {np.abs(err).max():.3f} mm")
    return P


def write_tsm(path, P_mm, faces, links, nedge):
    vlink = {}
    for li, l in enumerate(links):
        vlink.setdefault(l[3], li)
    flink, elink = {}, {}
    for li, l in enumerate(links):
        flink.setdefault(l[4], li)
        elink.setdefault(l[5], li)
    out = [HEADER]
    out += [f"f {flink[i]} 0\n" for i in range(len(faces))]
    out += [f"e {elink[i]} 1\n" for i in range(nedge)]
    out += [f"v {vlink[i]} NORTH\n" for i in range(len(P_mm))]
    out += [f"l {a} {b} {c} {v} {f} {e} 0\n" for a, b, c, v, f, e in links]
    out += [f"0g {x / 10:.6f} {y / 10:.6f} {z / 10:.6f} 1\n" for x, y, z in P_mm]  # mm -> cm
    out.append(FOOTER)
    with open(path, "w") as fh:
        fh.writelines(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--quad", type=float, default=2.0)
    ap.add_argument("--fit", type=int, default=15)
    args = ap.parse_args()

    V, F = load(args.src)
    area = 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1).sum()
    nv = int(area / args.quad**2)
    print(f"area {area:.0f} mm2 -> ~{nv} quads at {args.quad} mm")
    QV, QF = pim.remesh(
        V,
        F,
        nv // 4,  # it returns ~4x the vertex_count asked for
        rosy=4,
        posy=4,
        smooth_iter=2,
        deterministic=True,
    )
    P, faces = clean_polys(np.asarray(QV), np.asarray(QF))
    sizes = np.bincount([len(f) for f in faces])
    print("verts", len(P), "faces", len(faces), "by size", {k: int(c) for k, c in enumerate(sizes) if c})
    links, nedge = half_edges(faces)
    euler = len(P) - nedge + len(faces)
    print("edges", nedge, "euler", euler, "(2 = sphere-like closed solid)")
    write_tsm(args.dst, fit(P, faces, args.fit), faces, links, nedge)
    print("wrote", args.dst)


if __name__ == "__main__":
    main()
