import sys

import numpy as np
import pymeshlab

ms = pymeshlab.MeshSet()
ms.load_new_mesh(sys.argv[1])
ms.meshing_merge_close_vertices()
ms.compute_normal_per_vertex()
m = ms.current_mesh()
V = m.vertex_matrix()
N = m.vertex_normal_matrix()
N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
fr = np.load(sys.argv[2])
cc, up, mid, n = fr[0], fr[1], fr[2], fr[3]
d = n
right = np.cross(up, d)
guesses = [(5.0, 22.5), (1.7, -21.7)]  # (u, v) mm in the tabA view
res = []
for gu, gv in guesses:
    c0 = cc + gu * right + gv * up
    axis = n.copy()
    ctr = c0.copy()
    r = 4.4
    for it in range(8):
        rel = V - ctr
        al = rel @ axis
        radial = rel - np.outer(al, axis)
        rad = np.linalg.norm(radial, axis=1)
        # bore wall: near the current radius, within the tab thickness, normal ~perpendicular to the axis
        k = (np.abs(rad - r) < 1.2) & (np.abs(al) < 6) & (np.abs(N @ axis) < 0.35)
        B, BN = V[k], N[k]
        axis = np.linalg.svd(BN - BN.mean(0) * 0, full_matrices=False)[2][2]
        if axis @ n < 0:
            axis = -axis
        e1 = np.cross(axis, up)
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(axis, e1)
        q = B - ctr
        xy = np.c_[q @ e1, q @ e2]
        A = np.c_[2 * xy, np.ones(len(xy))]
        b = (xy**2).sum(1)
        (x0, y0, kk), *_ = np.linalg.lstsq(A, b, rcond=None)
        r = np.sqrt(kk + x0 * x0 + y0 * y0)
        ctr = ctr + x0 * e1 + y0 * e2
        # recentre along axis on the bore's mid-depth
        ctr = ctr + np.median((B - ctr) @ axis) * axis
    resid = np.abs(np.linalg.norm(np.c_[(B - ctr) @ e1, (B - ctr) @ e2], axis=1) - r)
    depth = np.ptp((B - ctr) @ axis)
    print(
        f"bore: D={2 * r:.2f} mm  rms={np.sqrt((resid**2).mean()):.3f}  pts={len(B)}  bore length={depth:.2f}  center={ctr.round(2)}  axis={axis.round(4)}"
    )
    res.append((ctr, axis))
(c1, a1), (c2, a2) = res
dvec = c2 - c1
amean = (a1 + a2) / np.linalg.norm(a1 + a2)
inplane = dvec - (dvec @ amean) * amean
print(
    f"center-to-center: {np.linalg.norm(inplane):.2f} mm in-plane ({np.linalg.norm(dvec):.2f} 3D), axes {np.degrees(np.arccos(min(1, abs(a1 @ a2)))):.2f} deg apart"
)
np.save(sys.argv[2].replace("_tabframe.npy", "_bores.npy"), np.vstack([c1, a1, c2, a2]))
