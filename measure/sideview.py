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
ms.load_new_mesh("scan.ply")
ms.meshing_merge_close_vertices()
ms.meshing_surface_subdivision_midpoint(iterations=1)
ms.compute_normal_per_vertex()
m = ms.current_mesh()
V = m.vertex_matrix()
N = m.vertex_normal_matrix()
N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
h = open("hole_args.txt").read().split()[int(sys.argv[1])]
v = np.array([float(x) for x in h.split("=")[1].split(",")])
c, a = v[:3], v[3:6]
x = np.cross(a, [1.0, 0, 0])
x /= np.linalg.norm(x)
y = np.cross(a, x)
S, R = 10, 22
tiles = []
for name, d in (("from +x (open side)", x), ("from +y", y), ("from -x", -x), ("down the axis", a)):
    up = a if abs(d @ a) < 0.5 else y
    right = np.cross(up, d)
    P = V - c
    u, w, z = P @ right, P @ up, P @ d
    sel = (np.abs(u) < R) & (np.abs(w + (12 if up is a else 0)) < R) & (z > -40)
    W_ = H_ = 2 * R * S
    i = ((u[sel] + R) * S).astype(int)
    j = ((R - (w[sel] + (12 if up is a else 0))) * S).astype(int)
    ok = (i >= 0) & (i < W_ - 1) & (j >= 0) & (j < H_ - 1)
    L = 0.7 * d + 0.4 * up + 0.3 * right
    L /= np.linalg.norm(L)
    col = (
        np.where(((N[sel] @ d) > 0)[:, None], [0.55, 0.6, 0.95], [0.95, 0.55, 0.45])
        * (0.2 + 0.8 * np.clip(N[sel] @ L, 0, 1))[:, None]
    )
    img = np.ones((H_, W_, 3))
    o = np.argsort(z[sel][ok])
    for di in (0, 1):
        for dj in (0, 1):
            img[j[ok][o] + dj, i[ok][o] + di] = col[ok][o]
    img[:: 5 * S, :] *= 0.88
    img[:, :: 5 * S] *= 0.88
    img[:4, :] = 0
    img[:, :4] = 0
    tiles.append(img)
grid = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
png(sys.argv[2], (grid * 255).astype(np.uint8))
