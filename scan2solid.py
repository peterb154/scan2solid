"""Scan OBJ (one-sided surface) -> hole-filled, thickened, watertight STL.

Usage:
  uv run --no-project --with pymeshlab --with numpy --with manifold3d --with scipy \
    python scan2solid.py in.obj out.stl [--thick 3] [--faces 9000] [--edge-smooth 30] [--trim 2] \
    [--hole X,Y,Z,AX,AY,AZ ... --hole-d 8.8]

Two-sided (closed) scans are detected automatically: gaps filled, no thicken/trim.

Hole centers/axis are in the scan's own mm coordinates (see measure/bores.py).
"""

import argparse
from collections import defaultdict

import numpy as np
import pymeshlab


def boundary_loops(faces):
    cnt = defaultdict(int)
    directed = {}
    for a, b, c in faces:
        for u, v in ((a, b), (b, c), (c, a)):
            k = (min(u, v), max(u, v))
            cnt[k] += 1
            directed[k] = (u, v)
    nxt = {u: v for k, (u, v) in directed.items() if cnt[k] == 1}
    loops, seen = [], set()
    for start in nxt:
        if start in seen:
            continue
        loop, n = [], start
        while n not in seen and n in nxt:
            seen.add(n)
            loop.append(n)
            n = nxt[n]
        loops.append(loop)
    return sorted(loops, key=len, reverse=True)


def vec(s):
    return np.array([float(x) for x in s.split(",")])


def clean(ms):
    ms.meshing_repair_non_manifold_edges(method="Remove Faces")
    ms.meshing_repair_non_manifold_vertices()
    ms.meshing_remove_unreferenced_vertices()


def smooth_outline(V, F, iters):
    """Taubin-smooth each open edge loop as a polyline: removes scan jaggies without shrinking."""
    V = V.copy()
    for loop in boundary_loops(F):
        if len(loop) < 10:
            continue
        idx = np.array(loop)
        for _ in range(iters):
            for k in (0.5, -0.53):
                P = V[idx]
                V[idx] = P + k * ((np.roll(P, 1, 0) + np.roll(P, -1, 0)) / 2 - P)
    return V


def trim_outline(ms, mm):
    """Erode the open outline by `mm` (distance measured along the surface).

    Scan fringe (wisps, flaps, spikes) is thinner than 2*mm, so it disappears
    entirely; leftover islands are dropped by keeping the largest piece.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    m = ms.current_mesh()
    V, F = m.vertex_matrix(), m.face_matrix()
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    w = np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1)
    G = coo_matrix((w, (e[:, 0], e[:, 1])), shape=(len(V), len(V))).tocsr()
    outline = boundary_loops(F)[0]
    dist = dijkstra(G, directed=False, indices=outline, limit=mm, min_only=True)
    near = dist < mm
    keep = ~near[F].any(axis=1)
    ms.delete_current_mesh()
    ms.add_mesh(pymeshlab.Mesh(vertex_matrix=V, face_matrix=F[keep]), "trimmed")
    ms.meshing_remove_unreferenced_vertices()
    ms.generate_splitting_by_connected_components(delete_source_mesh=True)
    ids = [i for i in range(ms.mesh_number() + 64) if ms.mesh_id_exists(i)]
    biggest = max(ids, key=lambda i: ms.mesh(i).face_number())
    for i in ids:
        if i != biggest:
            ms.set_current_mesh(i)
            ms.delete_current_mesh()
    ms.set_current_mesh(biggest)
    print(f"trimmed {mm} mm off outline: {len(F)} -> {ms.current_mesh().face_number()} faces")


def thicken(V, F, N, t):
    n = len(V)
    walls = []
    for loop in boundary_loops(F):
        for i, u in enumerate(loop):
            v = loop[(i + 1) % len(loop)]
            walls += [(v, u, u + n), (v, u + n, v + n)]
    return np.vstack([V, V - N * t]), np.vstack([F, F[:, ::-1] + n, np.array(walls)])


def frame(axis):
    a = axis / np.linalg.norm(axis)
    x = np.cross(a, [1.0, 0, 0] if abs(a[0]) < 0.9 else [0, 1.0, 0])
    x /= np.linalg.norm(x)
    return x, np.cross(a, x), a


def add_bosses(V, F, bosses):
    """Union solid cylinders to rebuild boss walls the scanner missed.
    Each boss: X,Y,Z,AX,AY,AZ,R,START,END (cylinder from center+START*axis to center+END*axis).
    Keep END/START inside existing material so nothing pokes out of the part."""
    import manifold3d as mf

    solid = mf.Manifold(mf.Mesh(vert_properties=V.astype(np.float32), tri_verts=F.astype(np.uint32)))
    for b in bosses:
        c, (x, y, a), r, s0, s1 = b[:3], frame(b[3:6]), b[6], b[7], b[8]
        solid = solid + mf.Manifold.cylinder(s1 - s0, r, r, 64, False).transform(np.c_[x, y, a, c + s0 * a])
    print("after bosses: genus", solid.genus(), "volume", round(solid.volume()))
    m = solid.to_mesh()
    return np.asarray(m.vert_properties)[:, :3].astype(float), np.asarray(m.tri_verts)


def cut_holes(V, F, holes, d, length=12.0):
    """holes: list of (center, axis, span). span=None: tool is `length` long, centered on `center`
    (through-hole, center at mid-wall). span=(start, end): tool runs from center+start*axis to
    center+end*axis (blind hole: start = bottom of bore, end = a bit past the opening)."""
    import manifold3d as mf

    solid = mf.Manifold(mf.Mesh(vert_properties=V.astype(np.float32), tri_verts=F.astype(np.uint32)))
    print("manifold status", solid.status(), "volume", round(solid.volume()))
    for c, axis, span in holes:
        a = axis / np.linalg.norm(axis)
        tool_len = length
        if span is not None:
            tool_len = span[1] - span[0]
            c = c + a * (span[0] + span[1]) / 2
        x = np.cross(a, [1.0, 0, 0] if abs(a[0]) < 0.9 else [0, 1.0, 0])
        x /= np.linalg.norm(x)
        y = np.cross(a, x)
        cyl = mf.Manifold.cylinder(tool_len, d / 2, d / 2, 64, True)
        solid = solid - cyl.transform(np.c_[x, y, a, c])  # 3x4: local x,y,z axes + translation
    print("after holes: genus", solid.genus(), "volume", round(solid.volume()))
    m = solid.to_mesh()
    return np.asarray(m.vert_properties)[:, :3].astype(float), np.asarray(m.tri_verts)


def one_sided_to_solid(ms, loops, args):
    """One-sided scan: fill holes except the outline, trim fringe, decimate, smooth outline, thicken inward."""
    # Fill every hole except the outer outline (largest loop), relax patches into a smooth membrane.
    ms.meshing_close_holes(
        maxholesize=len(loops[0]) - 1, newfaceselected=True, selfintersection=False, refinehole=True
    )
    ms.apply_coord_laplacian_smoothing(stepsmoothnum=50, selected=True)
    ms.set_selection_none()
    if args.trim > 0:
        trim_outline(ms, args.trim)
        clean(ms)

    # preserveboundary=False lets the jagged outline decimate too (else ~50k faces).
    ms.meshing_decimation_quadric_edge_collapse(
        targetfacenum=args.faces,
        preserveboundary=False,
        boundaryweight=1.0,
        preservenormal=True,
        preservetopology=True,
        qualitythr=0.4,
    )
    clean(ms)
    ms.meshing_close_holes(maxholesize=50, selfintersection=False)  # pinholes left by decimation
    m = ms.current_mesh()
    V, F = m.vertex_matrix(), m.face_matrix()
    V = smooth_outline(V, F, args.edge_smooth)
    ms.add_mesh(pymeshlab.Mesh(vertex_matrix=V, face_matrix=F), "sheet")
    ms.compute_normal_per_vertex(weightmode="By Angle")
    N = ms.current_mesh().vertex_normal_matrix()
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    print("sheet", len(V), "verts", len(F), "faces, outline loops", [len(l) for l in boundary_loops(F)])

    # Scan normals face the scanner, so thickening goes inward (-N).
    return thicken(V, F, N, args.thick)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--thick", type=float, default=3.0)
    ap.add_argument("--faces", type=int, default=20000)
    ap.add_argument("--edge-smooth", type=int, default=30)
    ap.add_argument("--trim", type=float, default=2.0, help="mm eroded off the outline to kill scan fringe")
    ap.add_argument(
        "--hole",
        action="append",
        default=[],
        type=vec,
        help="X,Y,Z (uses --hole-axis) | X,Y,Z,AX,AY,AZ (through, centered) | X,Y,Z,AX,AY,AZ,START,END (blind)",
    )
    ap.add_argument("--hole-axis", type=vec)
    ap.add_argument(
        "--boss",
        action="append",
        default=[],
        type=vec,
        help="X,Y,Z,AX,AY,AZ,R,START,END: solid cylinder unioned in before holes are cut (fills scan gaps)",
    )
    ap.add_argument("--hole-d", type=float, default=8.8)
    args = ap.parse_args()

    ms = pymeshlab.MeshSet()
    ms.load_new_mesh(args.src)
    ms.meshing_merge_close_vertices()
    ms.meshing_remove_duplicate_faces()
    ms.meshing_remove_unreferenced_vertices()
    ms.meshing_remove_connected_component_by_diameter()  # drop tiny floating bits
    clean(ms)
    loops = boundary_loops(ms.current_mesh().face_matrix())
    print("start loops", [len(l) for l in loops[:8]])

    closed = len(loops) == 0 or len(loops[0]) < 500  # two-sided scan: only small gaps, no outline
    if closed:
        print("closed (two-sided) scan: filling gaps, no thicken/trim")
        ms.meshing_close_holes(
            maxholesize=1000, newfaceselected=True, selfintersection=False, refinehole=True
        )
        ms.apply_coord_laplacian_smoothing(stepsmoothnum=20, selected=True)
        ms.set_selection_none()
        ms.meshing_decimation_quadric_edge_collapse(
            targetfacenum=args.faces, preservenormal=True, preservetopology=True, qualitythr=0.4
        )
        clean(ms)
        ms.meshing_close_holes(maxholesize=50, selfintersection=False)
        m = ms.current_mesh()
        V2, F2 = m.vertex_matrix(), m.face_matrix()
    else:
        V2, F2 = one_sided_to_solid(ms, loops, args)

    if args.boss:
        V2, F2 = add_bosses(V2, F2, args.boss)
    holes = [
        (h[:3], h[3:6] if len(h) >= 6 else args.hole_axis, h[6:8] if len(h) == 8 else None) for h in args.hole
    ]
    if holes:
        V2, F2 = cut_holes(V2, F2, holes, args.hole_d)

    ms.add_mesh(pymeshlab.Mesh(vertex_matrix=V2, face_matrix=F2), "solid")
    geo = ms.get_geometric_measures()
    if geo.get("mesh_volume", 0) < 0:
        ms.meshing_invert_face_orientation()
        geo = ms.get_geometric_measures()
    topo = ms.get_topological_measures()
    bb = ms.current_mesh().bounding_box()
    print(
        "solid faces",
        ms.current_mesh().face_number(),
        "boundary_edges",
        topo["boundary_edges"],
        "non_manifold_edges",
        topo["non_two_manifold_edges"],
        "volume_mm3",
        round(geo.get("mesh_volume", 0)),
        "bbox",
        round(bb.dim_x(), 1),
        round(bb.dim_y(), 1),
        round(bb.dim_z(), 1),
    )
    ms.save_current_mesh(args.dst, binary=True)
    print("wrote", args.dst)


if __name__ == "__main__":
    main()
