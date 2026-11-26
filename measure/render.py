"""Point-splat shaded renders along the part's principal axes. Usage: render.py mesh out_prefix [px_per_mm]"""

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
ms.meshing_surface_subdivision_midpoint(iterations=1) if ms.current_mesh().vertex_number() < 300000 else None
ms.compute_normal_per_vertex()
m = ms.current_mesh()
V = m.vertex_matrix()
N = m.vertex_normal_matrix()
N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
c = V.mean(0)
ax = np.linalg.svd(V - c, full_matrices=False)[2]
np.save(sys.argv[2] + "_frame.npy", np.vstack([c, ax]))
S = float(sys.argv[3]) if len(sys.argv) > 3 else 3
views = {"A_front": (ax[2], ax[0]), "B_back": (-ax[2], ax[0]), "C_edge": (ax[1], ax[0])}
for name, (d, up) in views.items():
    right = np.cross(up, d)
    P = V - c
    u, v, z = P @ right, P @ up, P @ d
    W, H = int(np.ptp(u) * S) + 4, int(np.ptp(v) * S) + 4
    i = ((u - u.min()) * S).astype(int) + 2
    j = ((v.max() - v) * S).astype(int) + 2
    shade = np.clip(
        N @ (0.5 * d + 0.3 * up + 0.4 * right) / np.linalg.norm(0.5 * d + 0.3 * up + 0.4 * right), 0, 1
    )
    face = (N @ d) > 0
    order = np.argsort(z)  # nearest to viewer (largest z) drawn last
    img = np.ones((H, W, 3))
    col = np.where(face[:, None], [0.55, 0.6, 0.95], [0.95, 0.55, 0.45]) * (0.25 + 0.75 * shade[:, None])
    for di in (0, 1):
        for dj in (0, 1):
            img[np.clip(j[order] + dj, 0, H - 1), np.clip(i[order] + di, 0, W - 1)] = col[order]
    png(f"{sys.argv[2]}_{name}.png", (img * 255).astype(np.uint8))
    print(name, W, H)
