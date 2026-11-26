import numpy as np
import pytest

import quad2tsm as q

# 20 mm cube, quads wound CCW seen from outside
P = np.array([[x, y, z] for x in (0, 20) for y in (0, 20) for z in (0, 20)], float)


def i(x, y, z):
    return x * 4 + y * 2 + z


CUBE = [
    [i(0, 0, 0), i(0, 1, 0), i(1, 1, 0), i(1, 0, 0)],
    [i(0, 0, 1), i(1, 0, 1), i(1, 1, 1), i(0, 1, 1)],
    [i(0, 0, 0), i(1, 0, 0), i(1, 0, 1), i(0, 0, 1)],
    [i(0, 1, 0), i(0, 1, 1), i(1, 1, 1), i(1, 1, 0)],
    [i(0, 0, 0), i(0, 0, 1), i(0, 1, 1), i(0, 1, 0)],
    [i(1, 0, 0), i(1, 1, 0), i(1, 1, 1), i(1, 0, 1)],
]


def test_cube_links_are_consistent():
    links, nedge = q.half_edges(CUBE)
    assert len(links) == 24 and nedge == 12
    for k, (prev, nxt, twin, vert, face, edge) in enumerate(links):
        assert links[nxt][0] == k  # prev/next are inverses
        assert links[twin][2] == k and links[twin][5] == edge
        assert links[twin][3] == links[nxt][3]  # twin starts where this link ends
        assert links[nxt][4] == face


def test_open_mesh_is_rejected():
    with pytest.raises(SystemExit, match="open edge"):
        q.half_edges(CUBE[:-1])


def test_write_tsm_cube(tmp_path):
    links, nedge = q.half_edges(CUBE)
    out = tmp_path / "cube.tsm"
    q.write_tsm(out, P, CUBE, links, nedge)
    lines = out.read_text().splitlines()
    assert lines[0] == "#TS0200"
    assert sum(l.startswith("l ") for l in lines) == 24
    assert "0g 2.000000 2.000000 2.000000 1" in lines  # mm written as cm


def test_valence2_vertex_is_dropped():
    # two quads glued along a path a-v-b: v touches only those 2 faces (plus a cap)
    faces = [[0, 1, 2, 3], [2, 1, 4, 5], [0, 3, 2, 5, 4, 1]]
    # vertex counts: 0:2, 3:2 -> both valence 2 and get dropped
    out = q.drop_valence2([list(f) for f in faces])
    counts = {}
    for f in out:
        for v in f:
            counts[v] = counts.get(v, 0) + 1
    assert all(n != 2 for n in counts.values())


def test_fit_reduces_error_on_cube():
    fitted = q.fit(P.copy(), CUBE, 10)
    nbr, diag = q.neighbours(len(P), CUBE)
    err = np.abs(P - q.limit_points(fitted, CUBE, nbr, diag)).max()
    assert err < 0.5
