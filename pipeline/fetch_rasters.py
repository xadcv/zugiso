"""Mosaic swissALTI3D (2 m), swissSURFACE3D (1 m overview of the 0.5 m DSM) and
SWISSIMAGE (0.8 m overview resampled to 1 m) over Canton Zug.

Outputs (numpy memmaps, north-up, origin GX0/GY0 = top-left corner):
  WORK/dtm2.f32   2 m terrain heights
  WORK/chm1.u16   1 m canopy/object height above terrain, decimetres
  WORK/img1.u8    1 m RGB orthophoto
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import rasterio
from rasterio.enums import Resampling
from shapely.geometry import box

from common import WORK, canton_lv95

GX0, GY0 = 2672000, 1234000          # top-left (E, N)
W_KM, H_KM = 24, 19
SHAPES = {"dtm2": (H_KM * 500, W_KM * 500), "chm1": (H_KM * 1000, W_KM * 1000), "img1": (H_KM * 1000, W_KM * 1000, 3)}
DTYPES = {"dtm2": np.float32, "chm1": np.uint16, "img1": np.uint8}
EXT = {"dtm2": "f32", "chm1": "u16", "img1": "u8"}


def open_mm(name, mode="r"):
    path = WORK / f"{name}.{EXT[name]}"
    if mode == "w+" and path.exists():
        mode = "r+"
    return np.memmap(path, dtype=DTYPES[name], mode=mode, shape=SHAPES[name])


def asset(idx, col, key, pat):
    t = idx[col].get(key)
    if not t:
        return None
    hs = [h for a, h in t["assets"].items() if pat in a and a.endswith(".tif")]
    return hs[0] if hs else None


ENV = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
           GDAL_HTTP_MULTIRANGE="YES", GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES", VSI_CACHE="FALSE")


def read(url, size, bands=1):
    for attempt in range(4):
        try:
            with rasterio.Env(**ENV), rasterio.open("/vsicurl/" + url) as r:
                if bands == 1:
                    return r.read(1, out_shape=(size, size), resampling=Resampling.average)
                return r.read([1, 2, 3], out_shape=(3, size, size), resampling=Resampling.average)
        except Exception as e:  # noqa
            err = e
    print("failed", url, err, flush=True)
    return None


def main():
    idx = json.loads((WORK.parent / "stac_index.json").read_text())
    canton = canton_lv95().buffer(600)
    keys = []
    for ek in range(GX0 // 1000, GX0 // 1000 + W_KM):
        for nk in range(GY0 // 1000 - H_KM, GY0 // 1000):
            if canton.intersects(box(ek * 1000, nk * 1000, ek * 1000 + 1000, nk * 1000 + 1000)):
                keys.append((ek, nk))
    print(len(keys), "tiles", flush=True)
    dtm = open_mm("dtm2", "w+")
    chm = open_mm("chm1", "w+")
    img = open_mm("img1", "w+")
    done_path = WORK / "rasters_done.json"
    done = set(map(tuple, json.loads(done_path.read_text()))) if done_path.exists() else set()

    def job(k):
        ek, nk = k
        key = f"{ek}-{nk}"
        u_dtm = asset(idx, "ch.swisstopo.swissalti3d", key, "_2_2056")
        u_dsm = asset(idx, "ch.swisstopo.swisssurface3d-raster", key, "_0.5_")
        u_img = asset(idx, "ch.swisstopo.swissimage-dop10", key, "_0.1_")
        d = read(u_dtm, 500) if u_dtm else None
        s = read(u_dsm, 1000) if u_dsm else None
        im = read(u_img, 1000, 3) if u_img else None
        return k, d, s, im

    todo = [k for k in keys if k not in done]
    with ThreadPoolExecutor(8) as ex:
        for n, (k, d, s, im) in enumerate(ex.map(job, todo)):
            ek, nk = k
            c0 = ek * 1000 - GX0
            r0 = GY0 - (nk + 1) * 1000
            if d is not None:
                d = np.where(d < -1000, np.nan, d)
                dtm[r0 // 2:r0 // 2 + 500, c0 // 2:c0 // 2 + 500] = d
                if s is not None:
                    d1 = np.repeat(np.repeat(d, 2, 0), 2, 1)   # 2 m -> 1 m (nearest; refined later)
                    h = np.clip(np.nan_to_num(s - d1, nan=0.0), 0, 6500) * 10
                    chm[r0:r0 + 1000, c0:c0 + 1000] = h.astype(np.uint16)
            if im is not None:
                img[r0:r0 + 1000, c0:c0 + 1000] = np.moveaxis(im, 0, -1)
            done.add(k)
            if n % 10 == 0:
                print(n, "/", len(todo), flush=True)
                done_path.write_text(json.dumps(sorted(done)))
    done_path.write_text(json.dumps(sorted(done)))
    dtm.flush(); chm.flush(); img.flush()


if __name__ == "__main__":
    main()
