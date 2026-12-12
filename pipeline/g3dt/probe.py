"""Coverage probe: is Google's mesh 3D (buildings with walls) or 2.5D (orthophoto on terrain) across the canton?

For every 500 m cell with >= 10 solids: the leaf tile(s) over the plan centre of the cell's largest solid. 3D test
per tile: top-down height of the Google mesh against the swisstopo roofs of the solids under it (0.5 m cells, 1 m
inside the roof outline): 3D if the median difference is above -3.5 m and the tile covers >= 30 roof cells
(a 2.5D mesh lies on the ground, several metres under the roofs).

Output WORK/g3dt/probe.json: one record per cell. Resumable: cached tiles are not fetched again.

    uv run --no-project python -I g3dt/probe.py
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]  # python -I

import gcommon as G  # noqa: E402
import glb  # noqa: E402
import ref  # noqa: E402
import tiles  # noqa: E402
from common import E0, N0  # noqa: E402

OUT = G.GW / "probe.json"


def classify(files, SV, ST, SK, SB, cand):
    ps = [p for f in files for p in glb.decode(f)]
    if not ps:
        return dict(cls="none")
    GV = np.concatenate([p["V"] for p in ps])
    off = np.cumsum([0] + [len(p["V"]) for p in ps])[:-1]
    GT = np.concatenate([p["T"] + o for p, o in zip(ps, off)]).astype(np.int64)
    a0, a1, b0, b1 = GV[:, 0].min(), GV[:, 0].max(), GV[:, 1].min(), GV[:, 1].max()
    res = 0.5
    nx, ny = int((a1 - a0) / res) + 1, int((b1 - b0) / res) + 1
    tr = np.nonzero(np.isin(SB, cand) & (SK == 0))[0]
    hs = ref.topdown(SV, ST[tr], res, a0, b1, nx, ny)
    hg = ref.topdown(GV, GT, res, a0, b1, nx, ny)
    m = ndimage.binary_erosion(np.isfinite(hs), iterations=2) & np.isfinite(hg)
    if m.sum() < 30:
        return dict(cls="few_roofs", roof_cells=int(m.sum()))
    dz = (hg - hs)[m]
    med = float(np.median(dz))
    return dict(cls="3d" if med > -3.5 else "2.5d", roof_cells=int(m.sum()), dz_median=round(med, 2),
                dz_iqr=round(float(np.subtract(*np.percentile(dz, [75, 25]))), 2))


def main():
    d = np.load(G.PIPE / ".work/bldg.npz")
    SV, ST, SK, SB = d["verts"].astype(np.float64), d["tris"].astype(np.int64), d["tri_k"], d["tri_b"]
    lo, hi = d["bmin"].astype(np.float64), d["bmax"].astype(np.float64)
    c = 0.5 * (lo + hi)
    foot = (hi[:, 0] - lo[:, 0]) * (hi[:, 1] - lo[:, 1])
    cells = defaultdict(list)
    for i in range(len(c)):
        cells[(int((c[i, 0] + E0) // 500), int((c[i, 1] + N0) // 500))].append(i)
    done = json.loads(OUT.read_text()) if OUT.exists() else {}
    for k, ids in sorted(cells.items()):
        key = f"{k[0]}_{k[1]}"
        if len(ids) < 10 or key in done:
            continue
        i = max(ids, key=lambda j: foot[j])
        E, N = c[i, 0] + E0, c[i, 1] + N0
        P = tiles.region_points([(E - 2, N - 2), (E + 2, N + 2), (E - 2, N + 2), (E + 2, N - 2)], lo[i, 2], hi[i, 2])
        try:
            it = tiles.collect(P, 0.0)
            files = tiles.download(it)
        except Exception as e:  # noqa
            done[key] = dict(cls="error", err=str(e)[:80])
            continue
        near = np.nonzero(np.hypot(c[:, 0] - c[i, 0], c[:, 1] - c[i, 1]) < 120)[0]
        r = classify(files, SV, ST, SK, SB, near)
        r.update(solids=len(ids), E=round(E), N=round(N), tiles=len(files))
        done[key] = r
        if len(done) % 20 == 0:
            OUT.write_text(json.dumps(done))
            print(len(done), dict(tiles.COUNT), flush=True)
    OUT.write_text(json.dumps(done))
    from collections import Counter
    print(Counter(v["cls"] for v in done.values()), dict(tiles.COUNT))


if __name__ == "__main__":
    main()
