"""3D coverage of Google tiles: share of a tile's mesh area that is steep (|n_z| < 0.5). Draped 2.5D tiles have
almost none; photogrammetric 3D tiles over buildings have walls.

steep_share(path) -> (steep area m2, total area m2)
"""
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]  # python -I

import glb  # noqa: E402


def steep_share(path):
    st = tot = 0.0
    for p in glb.decode(path):
        P = p["V"][p["T"]]
        n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
        a = 0.5 * np.linalg.norm(n, axis=1)
        nz = np.abs(n[:, 2]) / np.maximum(2 * a, 1e-12)
        st += float(a[nz < 0.5].sum())
        tot += float(a.sum())
    return st, tot
