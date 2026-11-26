import struct
import sys
import zlib

import numpy as np
import pymeshlab


def png(path, rgb):
    H, W = rgb.shape[:2]
    raw = b"".join(b"\0" + r.tobytes() for r in rgb)
    ch = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
    open(path, "wb").write(
        b"\x89PNG\r\n\x1a\n"
        + ch(b"IHDR", struct.pack(">IIBBBBB", W, H, 8, 2, 0, 0, 0))
        + ch(b"IDAT", zlib.compress(raw))
        + ch(b"IEND", b"")
    )


ms = pymeshlab.MeshSet()
ms.load_new_mesh(sys.argv[1])
ms.meshing_merge_close_vertices()
ms.meshing_surface_subdivision_midpoint(iterations=1)
ms.compute_normal_per_vertex()
m = ms.current_mesh()
V = m.vertex_matrix()
N = m.vertex_normal_matrix()
N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
fr = np.load(sys.argv[2])
c, a0 = fr[0], fr[1]
t = (V - c) @ a0
R = V[t < t.min() + 55]  # mount end: last 55 mm along the long axis
cc = R.mean(0)
ev = np.linalg.svd(R - cc, full_matrices=False)[2]
n = ev[2]
np.save(sys.argv[3] + "_tabframe.npy", np.vstack([cc, ev]))
print("tab center", cc.round(2), "normal", n.round(4), "pts", len(R))
S = float(sys.argv[4])
for name, d in (("tabA", n), ("tabB", -n)):
    up = ev[0]
    right = np.cross(up, d)
    sel = np.linalg.norm(V - cc, axis=1) < 60
    P = V[sel] - cc
    Nn = N[sel]
    u, v, z = P @ right, P @ up, P @ d
    W = H = int(120 * S)
    i = ((u + 60) * S).astype(int)
    j = ((60 - v) * S).astype(int)
    ok = (i >= 0) & (i < W - 1) & (j >= 0) & (j < H - 1)
    L = 0.6 * d + 0.5 * up + 0.4 * right
    L /= np.linalg.norm(L)
    shade = np.clip(Nn @ L, 0, 1)
    col = np.where(((Nn @ d) > 0)[:, None], [0.55, 0.6, 0.95], [0.95, 0.55, 0.45]) * (
        0.2 + 0.8 * shade[:, None]
    )
    img = np.ones((H, W, 3))
    o = np.argsort(z[ok])
    ii, jj, cc2 = i[ok][o], j[ok][o], col[ok][o]
    for di in (0, 1):
        for dj in (0, 1):
            img[jj + dj, ii + di] = cc2
    img[:: int(10 * S), :] *= 0.85
    img[:, :: int(10 * S)] *= 0.85  # 10 mm grid
    png(f"{sys.argv[3]}_{name}.png", (img * 255).astype(np.uint8))
