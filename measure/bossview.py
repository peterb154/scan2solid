import struct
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
fr = np.load("r_frame.npy")
c, ax = fr[0], fr[1:]
d = -ax[2]
up = ax[0]
right = np.cross(up, d)
P = V - c
u, v, z = P @ right, P @ up, P @ d
S0 = 3
# pixel guesses from r_B_back.png -> 3D (front-most point under that pixel)
cent = []
for px, py in [(190, 260), (170, 400), (150, 470)]:
    uu = (px - 2) / S0 + u.min()
    vv = v.max() - (py - 2) / S0
    k = np.hypot(u - uu, v - vv) < 2
    cent.append(V[k][np.argmax(z[k])])
cent = np.array(cent)
mid = cent[:2].mean(0) + 0 * cent[2]
print("boss guesses", cent.round(1))
np.save("boss_guess.npy", cent)
np.save("boss_frame.npy", np.vstack([mid, d, up, right]))
S = 5
R = 48
pu, pv, pz = (V - mid) @ right, (V - mid) @ up, (V - mid) @ d
sel = (np.abs(pu) < R) & (np.abs(pv) < R) & (pz > -25)
W = H = int(2 * R * S)
i = ((pu[sel] + R) * S).astype(int)
j = ((R - pv[sel]) * S).astype(int)
ok = (i < W - 1) & (j < H - 1)
L = 0.6 * d + 0.5 * up + 0.4 * right
L /= np.linalg.norm(L)
col = (
    np.where(((N[sel] @ d) > 0)[:, None], [0.55, 0.6, 0.95], [0.95, 0.55, 0.45])
    * (0.2 + 0.8 * np.clip(N[sel] @ L, 0, 1))[:, None]
)
img = np.ones((H, W, 3))
o = np.argsort(pz[sel][ok])
for di in (0, 1):
    for dj in (0, 1):
        img[j[ok][o] + dj, i[ok][o] + di] = col[ok][o]
img[:: 10 * S, :] *= 0.85
img[:, :: 10 * S] *= 0.85
png("boss.png", (img * 255).astype(np.uint8))
