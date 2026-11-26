import numpy as np
import pymeshlab

ms = pymeshlab.MeshSet()
ms.load_new_mesh("scan.ply")
ms.meshing_merge_close_vertices()
ms.compute_normal_per_vertex()
m = ms.current_mesh()
V = m.vertex_matrix()
N = m.vertex_normal_matrix()
N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
mid, d, up, right = np.load("boss_frame.npy")
g3 = np.load("boss_guess.npy")[2]
guesses = {"upper": mid + 6 * right + 23 * up, "lower": mid - 1 * right - 25.6 * up, "small": g3}


def fit(c0, axis, r0, inward):
    ctr, r = c0.copy(), r0
    for _ in range(10):
        rel = V - ctr
        al = rel @ axis
        rv = rel - np.outer(al, axis)
        rad = np.linalg.norm(rv, axis=1)
        facing = np.einsum("ij,ij->i", N, rv) / (rad + 1e-9)
        k = (
            (np.abs(rad - r) < 1.0)
            & (np.abs(al) < 25)
            & (np.abs(N @ axis) < 0.4)
            & ((facing < -0.5) if inward else (facing > 0.5))
        )
        if k.sum() < 30:
            return None
        B, BN = V[k], N[k]
        axis = np.linalg.svd(BN, full_matrices=False)[2][2]
        axis *= np.sign(axis @ d)
        e1 = np.cross(axis, up)
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(axis, e1)
        q = B - ctr
        xy = np.c_[q @ e1, q @ e2]
        (x0, y0, kk), *_ = np.linalg.lstsq(np.c_[2 * xy, np.ones(len(xy))], (xy**2).sum(1), rcond=None)
        r = np.sqrt(kk + x0 * x0 + y0 * y0)
        ctr = ctr + x0 * e1 + y0 * e2
    al = (B - ctr) @ axis
    ctr_mid = ctr + np.median(al) * axis
    res = np.abs(np.linalg.norm(np.c_[(B - ctr) @ e1, (B - ctr) @ e2], axis=1) - r)
    return dict(
        D=2 * r,
        rms=np.sqrt((res**2).mean()),
        n=len(B),
        span=(al.min(), al.max()),
        ctr=ctr,
        mid=ctr_mid,
        axis=axis,
    )


out = {}
for name, c0 in guesses.items():
    best = None
    for r0 in (1.5, 2.0, 2.5, 3.0, 3.5):
        f = fit(c0, d, r0, inward=True)
        if f and f["rms"] < 0.3 and (best is None or f["n"] > best["n"]):
            best = f
    outer = None
    for r0 in (4, 5, 6):
        f = fit(best["ctr"] if best else c0, best["axis"] if best else d, r0, inward=False)
        if f and f["rms"] < 0.3 and (outer is None or f["n"] > outer["n"]):
            outer = f
    out[name] = best
    if best:
        # does the bore go through? look for surface across the bore (caps) along the axis
        rel = V - best["ctr"]
        al = rel @ best["axis"]
        rad = np.linalg.norm(rel - np.outer(al, best["axis"]), axis=1)
        cap = al[(rad < best["D"] / 2 * 0.6)]
        print(
            f"{name:6s} bore D={best['D']:.2f} rms={best['rms']:.3f} n={best['n']} wall along axis {best['span'][0]:.1f}..{best['span'][1]:.1f} mm"
            f" | surfaces inside bore at axis pos: {np.round(np.percentile(cap, [0, 50, 100]), 1) if len(cap) else 'none (open)'}"
        )
    if outer:
        print(
            f"       tube OD={outer['D']:.2f} rms={outer['rms']:.3f} along {outer['span'][0]:.1f}..{outer['span'][1]:.1f}"
        )
names = [k for k in out if out[k]]
for i in range(len(names)):
    for j in range(i + 1, len(names)):
        a, b = out[names[i]], out[names[j]]
        ax_ = (a["axis"] + b["axis"]) / np.linalg.norm(a["axis"] + b["axis"])
        dv = b["ctr"] - a["ctr"]
        print(
            f"{names[i]}-{names[j]}: c-c {np.linalg.norm(dv - (dv @ ax_) * ax_):.2f} mm (perp. to axis), axes {np.degrees(np.arccos(min(1, a['axis'] @ b['axis']))):.1f} deg apart"
        )
np.save("tubes.npy", np.array([np.r_[out[k]["mid"], out[k]["axis"], out[k]["D"]] for k in names]))
print("order:", names)
