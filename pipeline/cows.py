"""Cows on pastures next to farm buildings -> the "cows" entry of public/data/market.json.

A pen is a disc of 30 m radius in a meadow of the cadastral survey (land cover classes 8 and 13) that the
orthophoto shows green (crop families lush and meadow, prep.py), 35 to 65 m from a farm building (GWR class
1271) of 150 m^2 or more: clear of the parcel edge by 2 m, of buildings by 3 m and of tree crowns. The slope is
at most 22 per cent and no more than a quarter of the pen is hidden from the camera. Pens are at least 900 m
apart. Each holds four to nine cows of one breed: Braunvieh, the brown cattle of central Switzerland, on most,
Fleckvieh (red and white) on about a third.

Per pen: the grid (1 m), the free cells and the covered ones as runs, as for the deer park (market.py), and the
ground heights on a 4 m grid for the viewer to interpolate. Run on its own, the script rewrites the cows of an
existing market.json; market.py calls pens() when it writes the file.
"""
import json
import math
import pickle

import numpy as np
import shapely

from common import E0, N0, WORK
from fetch_rasters import GX0, GY0, open_mm
from market import OUT, runs
from roads import CAM, REACH, dtm_at, grid_index, tree_cover

GRID = 1.0
HGRID = 4.0
RADIUS = 30.0
SPACING = 900.0
MAX_PENS = 26
SEED = 1887


def _cast_cover(P_all, mn_all, mx_all, centre, pts):
    from cover import _kernels
    lo, hi = centre - 260, centre + 260
    keep = (mx_all[:, 0] > lo[0]) & (mn_all[:, 0] < hi[0]) & (mx_all[:, 1] > lo[1]) & (mn_all[:, 1] < hi[1])
    occ = np.zeros(len(pts), bool)
    if keep.any():
        P = P_all[keep]
        start, idx, x0, y0, nx, ny = grid_index(P, 16.0)
        _, _, cast = _kernels()
        tmax = REACH / np.hypot(CAM[0], CAM[1])
        occ = cast(pts, P, start, idx, x0, y0, nx, ny, CAM[0], CAM[1], CAM[2], tmax).astype(bool)
    return occ | tree_cover(pts)


def pens(verbose=True):
    rng = np.random.default_rng(SEED)
    L = pickle.load(open(WORK / "land.pkl", "rb"))
    geoms = shapely.from_wkb(L["wkb"])
    cls = L["cls"]
    fields = np.nonzero(np.isin(cls, (8, 13)))[0]
    ftree = shapely.STRtree(geoms[fields])
    built = geoms[cls == 0]
    btree = shapely.STRtree(built)
    B = np.load(WORK / "bldg.npz")
    info = json.loads(str(B["info"]))
    bmin, bmax = B["bmin"], B["bmax"]
    farm = np.array([i for i, d in enumerate(info)
                     if d.get("gklas") == 1271 and (bmax[i, 0] - bmin[i, 0]) * (bmax[i, 1] - bmin[i, 1]) >= 150.0])
    rng.shuffle(farm)
    P_all = B["verts"][B["tris"][B["tri_k"] < 2]].astype(np.float64)
    mn_all, mx_all = P_all.min(axis=1), P_all.max(axis=1)
    t = np.load(WORK / "trees.npz")
    ta, tb, tr = t["a"].astype(np.float64), t["b"].astype(np.float64), t["r"].astype(np.float64)
    ttree = shapely.STRtree(shapely.points(ta, tb))
    dtm = open_mm("dtm2")
    H2, W2 = dtm.shape
    crop = np.fromfile(WORK / "crop2.u8", np.uint8).reshape(H2, W2)
    out, centres = [], []
    dirs = [(math.cos(k * math.pi / 6), math.sin(k * math.pi / 6)) for k in range(12)]
    for fi in farm:
        if len(out) >= MAX_PENS:
            break
        fc = (bmin[fi, :2] + bmax[fi, :2]) / 2
        if centres and np.min(np.hypot(*(np.array(centres) - fc).T)) < SPACING:
            continue
        order = rng.permutation(12)
        done = False
        for d in (35.0, 50.0, 65.0):
            for k in order:
                c = fc + d * np.array(dirs[k])
                pt = shapely.Point(c[0] + E0, c[1] + N0)
                hit = ftree.query(pt, predicate="within")
                if not len(hit):
                    continue
                field = geoms[fields[hit[0]]]
                if field.area < 4000:
                    continue
                pen = pt.buffer(RADIUS, 16).intersection(field.buffer(-2.0))
                near = btree.query(pt.buffer(RADIUS + 5))
                if len(near):
                    pen = pen.difference(shapely.union_all(built[near]).buffer(3.0))
                pen = shapely.transform(pen, lambda p: p - (E0, N0))
                tn = ttree.query(shapely.Point(c).buffer(RADIUS + 12))
                if len(tn):
                    pen = pen.difference(shapely.union_all(shapely.buffer(shapely.points(ta[tn], tb[tn]),
                                                                           np.maximum(1.2, 0.9 * tr[tn]))))
                if pen.geom_type == "MultiPolygon":
                    pen = max(pen.geoms, key=lambda g: g.area)
                if pen.is_empty or pen.area < 1200:
                    continue
                a0, b0, a1, b1 = pen.bounds
                a0, b0 = math.floor(a0), math.floor(b0)
                nx, ny = int(math.ceil(a1 - a0)), int(math.ceil(b1 - b0))
                ga, gb = np.meshgrid(a0 + GRID * (np.arange(nx) + 0.5), b0 + GRID * (np.arange(ny) + 0.5))
                ga, gb = ga.ravel(), gb.ravel()
                ok = shapely.contains_xy(pen, ga, gb)
                cc = np.clip(((ga[ok] + E0 - GX0) / 2).astype(int), 0, W2 - 1)
                cr = np.clip(((GY0 - (gb[ok] + N0)) / 2).astype(int), 0, H2 - 1)
                if np.mean(crop[cr, cc] <= 1) < 0.9:
                    continue
                gh = dtm_at(dtm, ga + E0, gb + N0)
                A = np.column_stack([np.ones(ok.sum()), ga[ok] - a0, gb[ok] - b0])
                pl = np.linalg.lstsq(A, gh[ok], rcond=None)[0]
                if math.hypot(pl[1], pl[2]) > 0.22:
                    continue
                occ = _cast_cover(P_all, mn_all, mx_all, c, np.column_stack([ga, gb, gh + 0.9]))
                if occ[ok].mean() > 0.25:
                    continue
                hx, hy = int(math.ceil(nx / HGRID)) + 1, int(math.ceil(ny / HGRID)) + 1
                ha, hb = np.meshgrid(a0 + HGRID * np.arange(hx), b0 + HGRID * np.arange(hy))
                hz = dtm_at(dtm, ha.ravel() + E0, hb.ravel() + N0)
                z0 = float(np.floor(hz.min() * 10) / 10)
                n = int(np.clip(round(pen.area / 260), 4, 9))
                breed = 1 if rng.random() < 0.33 else 0
                out.append({"n": n, "breed": breed, "grid": [a0, b0, nx, ny, GRID],
                            "h": [HGRID, hx, hy, z0, [int(round((v - z0) * 100)) for v in hz]],
                            "free": runs(ok), "cover": runs(occ & ok)})
                centres.append(fc)
                if verbose:
                    print(f"pen {len(out):2d} at {c[0] + E0:.0f}/{c[1] + N0:.0f}: {pen.area:5.0f} m2, {n} "
                          f"{'Fleckvieh' if breed else 'Braunvieh'}, slope {math.hypot(pl[1], pl[2]) * 100:.0f}%, "
                          f"{occ[ok].mean() * 100:.0f}% hidden ({info[fi].get('name') or 'farm building'})")
                done = True
                break
            if done:
                break
    return out


def main():
    d = json.loads(OUT.read_text())
    d["cows"] = pens()
    OUT.write_text(json.dumps(d, separators=(",", ":")))
    print(len(d["cows"]), "pens,", sum(p["n"] for p in d["cows"]), "cows; wrote", OUT,
          round(OUT.stat().st_size / 1024, 1), "KB")


if __name__ == "__main__":
    main()
