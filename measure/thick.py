import sys

import numpy as np
import pymeshlab
from scipy.spatial import cKDTree

ms = pymeshlab.MeshSet()
ms.load_new_mesh(sys.argv[1])
ms.meshing_merge_close_vertices()
ms.compute_normal_per_vertex()
m = ms.current_mesh()
V = m.vertex_matrix()
N = m.vertex_normal_matrix()
N /= np.linalg.norm(N, axis=1, keepdims=True)
rng = np.random.default_rng(0)
S = rng.choice(len(V), 20000, replace=False)
tree = cKDTree(V)
found = []
for i in S:
    idx = tree.query_ball_point(V[i], 8.0)
    idx = [j for j in idx if N[j] @ N[i] < -0.7]  # facing the other way
    if idx:
        d = (V[idx] - V[i]) @ -N[i]  # distance behind the surface
        d = d[d > 0.3]
        found.append(d.min() if len(d) else np.nan)
    else:
        found.append(np.nan)
f = np.array(found)
ok = ~np.isnan(f)
print(f"points with an opposite wall within 8 mm: {ok.mean() * 100:.1f}%")
if ok.any():
    print("wall thickness percentiles (10/50/90):", np.percentile(f[ok], [10, 50, 90]).round(2))
