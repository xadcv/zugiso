"""Individual tree detection from the LiDAR canopy height model.

CHM = swissSURFACE3D (1 m) - swissALTI3D. Treetops are local maxima with a
height-dependent search window (Popescu & Wynne style). Crowns are the canopy
pixels nearest to each top (marker-controlled Voronoi inside the canopy mask).
Leaf type comes from crown shape and orthophoto tone; small trees in farmland
become orchard trees (Zug's Hochstamm cherry orchards).

Output: WORK/trees.npz with E, N, z (ground), h, r (crown radius, m), kind.
kind: 0 deciduous, 1 conifer, 2 orchard, 3 shrub/hedge
"""
import pickle

import numpy as np
import shapely
from rasterio import features
from rasterio.transform import from_origin
from scipy import ndimage as ndi

from common import WORK, canton_lv95
from fetch_rasters import GX0, GY0, open_mm

BLOCK = 1000
PAD = 24


def landcover_raster(av, x0, y0, w, h, res=1.0):
    tr = from_origin(x0, y0, res, res)
    shapes = ((g, a + 1) for a, g in av)
    return features.rasterize(shapes, out_shape=(h, w), transform=tr, fill=0, dtype=np.uint8)


def main():
    chm_mm = open_mm("chm1")
    img_mm = open_mm("img1")
    av = pickle.load(open(WORK / "av.pkl", "rb"))
    land = [(a, shapely.from_wkb(w)) for a, w in av["land"]]
    tree_idx = shapely.STRtree([g for _, g in land])
    canton = canton_lv95()
    H, W = chm_mm.shape
    out = []
    for r0 in range(0, H, BLOCK):
        for c0 in range(0, W, BLOCK):
            ex0, ny0 = GX0 + c0, GY0 - r0
            blk = shapely.box(ex0, ny0 - BLOCK, ex0 + BLOCK, ny0)
            if not canton.intersects(blk):
                continue
            ra, rb = max(0, r0 - PAD), min(H, r0 + BLOCK + PAD)
            ca, cb = max(0, c0 - PAD), min(W, c0 + BLOCK + PAD)
            chm = chm_mm[ra:rb, ca:cb].astype(np.float32) / 10.0
            if chm.max() < 3:
                continue
            img = img_mm[ra:rb, ca:cb].astype(np.float32)
            hh, ww = chm.shape
            # land cover for this window (1 m)
            win = shapely.box(GX0 + ca, GY0 - rb, GX0 + cb, GY0 - ra)
            ids = tree_idx.query(win)
            lc = landcover_raster([land[i] for i in ids], GX0 + ca, GY0 - ra, ww, hh)
            bld = lc == 1
            bld = ndi.binary_dilation(bld, iterations=2)
            water = (lc == 15) | (lc == 16)
            sm = ndi.gaussian_filter(chm, 0.8)
            canopy = (sm > 2.0) & ~bld & ~water
            # variable window local maxima
            peaks = np.zeros_like(canopy)
            for rad, lo, hi in ((1, 2.5, 6), (2, 6, 14), (3, 14, 24), (4, 24, 80)):
                fp = np.hypot(*np.mgrid[-rad:rad + 1, -rad:rad + 1]) <= rad + 0.01
                mx = ndi.maximum_filter(sm, footprint=fp)
                peaks |= (sm >= mx - 1e-4) & (sm >= lo) & (sm < hi)
            peaks &= canopy
            # de-duplicate plateaus
            lab, n = ndi.label(peaks)
            if n == 0:
                continue
            cy, cx = np.array(ndi.center_of_mass(peaks, lab, range(1, n + 1))).T
            iy, ix = np.round(cy).astype(int), np.round(cx).astype(int)
            # crowns: nearest marker within canopy
            markers = np.zeros(chm.shape, np.int32)
            markers[iy, ix] = np.arange(1, n + 1)
            _, (ny_, nx_) = ndi.distance_transform_edt(markers == 0, return_indices=True)
            owner = markers[ny_, nx_]
            owner[~canopy] = 0
            area = ndi.sum_labels(np.ones_like(chm), owner, range(1, n + 1))
            hmax = sm[iy, ix]
            hmean = ndi.mean(sm, owner, range(1, n + 1))
            rgb = np.stack([ndi.mean(img[..., k], owner, range(1, n + 1)) for k in range(3)], 1)
            lcat = lc[iy, ix]
            # keep only tops in block core and canton
            core = (iy + ra >= r0) & (iy + ra < r0 + BLOCK) & (ix + ca >= c0) & (ix + ca < c0 + BLOCK)
            E = GX0 + ca + ix + 0.5
            N = GY0 - ra - iy - 0.5
            r = np.sqrt(np.maximum(area, 1) / np.pi)
            r = np.clip(r, 0.8, 0.22 * hmax + 2.0)
            bright = rgb.mean(1)
            peaked = (hmax - hmean) / np.maximum(hmax, 1)
            out.append(np.stack([E, N, hmax, r, bright, peaked, lcat, rgb[:, 1] - rgb[:, 0], rgb[:, 2]], 1)[core])
            print(r0, c0, int(core.sum()), flush=True)
    T = np.concatenate(out)
    inside = shapely.contains_xy(canton, T[:, 0], T[:, 1])
    T = T[inside]
    np.save(WORK / "trees_raw.npy", T.astype(np.float32))
    print("trees", len(T))


if __name__ == "__main__":
    main()
