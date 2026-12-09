"""Where a roof stands between the camera and the track -> `cover` ranges for rails.json.

The tiles are flat pictures: a train sprite drawn on top of them would ride over platform
canopies, bridges and building edges. This step casts a ray from the track toward the camera
through the swissBUILDINGS3D roof and wall triangles and records, for every metre of every
route, whether something hides a train at that spot. The viewer cuts train pixels by that.

Run through rails.py; `python cover.py sheets` only fetches the building sheets along the routes.
"""
import json
import sys
import urllib.request
from multiprocessing import Pool

import numpy as np

from common import E0, N0, WORK

COLL = "ch.swisstopo.swissbuildings3d_3_0"
CACHE = WORK / "stac_b3d.json"


def sheets_along(points, step=400.0):
    """{sheet: citygml url} for the swissBUILDINGS3D sheets that hold the given LV95 points."""
    if CACHE.exists():
        return json.loads(CACHE.read_text())
    from pyproj import Transformer
    tr = Transformer.from_crs(2056, 4326, always_xy=True)
    seen, out = set(), {}
    for x, y in points:
        k = (int(x // step), int(y // step))
        if k in seen:
            continue
        seen.add(k)
        lon, lat = tr.transform(x, y)
        url = f"https://data.geo.admin.ch/api/stac/v0.9/collections/{COLL}/items?bbox={lon:.5f},{lat:.5f},{lon:.5f},{lat:.5f}&limit=30"
        for f in json.load(urllib.request.urlopen(url, timeout=60))["features"]:
            sheet = f["id"].split("_")[-1]
            if "-" not in sheet:
                continue
            for a, v in f["assets"].items():
                if a.endswith("citygml.zip"):
                    year = f["id"].split("_")[-2]
                    if sheet not in out or year > out[sheet][0]:
                        out[sheet] = [year, v["href"]]
    res = {s: v[1] for s, v in sorted(out.items())}
    CACHE.write_text(json.dumps(res))
    return res


def fetch(sheets):
    import fetch_buildings
    with Pool(3) as p:
        for sheet, msg in p.imap_unordered(fetch_buildings.work, list(sheets.items())):
            print(sheet, msg, flush=True)


def route_points():
    d = json.loads((WORK.parent.parent / "public" / "data" / "rails.json").read_text())
    k = d["step"]
    pts = []
    for r in d["routes"]:
        p = r["pts"]
        a = np.cumsum(p[0::3]) * k + E0
        b = np.cumsum(p[1::3]) * k + N0
        pts += list(zip(a[::100], b[::100]))
    return pts


# ---------------------------------------------------------------- ray casting
CAM = (-0.6124, -0.6124, 0.5)                # towards the camera in (east, north, up): 30 deg elevation, from the south-west
EYE = 2.2                                    # height above the rails at which a train is tested (m)
REACH = 180.0                                # how far toward the camera to look (m): an 81 m tower at 30 deg
CELL = 16.0                                  # grid cell of the triangle index (m)
RES = 1.0                                    # metres between tested points
MIN_RUN = 3.0                                # shorter covered stretches are poles and noise
MERGE_GAP = 2.0                              # gaps this short between covered stretches are bridged


def load_tris(lo, hi):
    """Roof and wall triangles of all fetched sheets inside the box lo..hi (LV95 minus E0, N0), as (n, 3, 3)."""
    out = []
    for f in sorted((WORK / "buildings").glob("*.npz")):
        d = np.load(f)
        keep = d["tri_k"] < 2
        P = d["verts"][d["tris"][keep]].astype(np.float64)
        mn, mx = P.min(axis=1), P.max(axis=1)
        ok = (mx[:, 0] >= lo[0]) & (mn[:, 0] <= hi[0]) & (mx[:, 1] >= lo[1]) & (mn[:, 1] <= hi[1])
        out.append(P[ok])
    return np.concatenate(out)


def _kernels():
    from numba import njit

    @njit(cache=True)
    def span(P, i, x0, y0, nx, ny):
        xa = min(P[i, 0, 0], P[i, 1, 0], P[i, 2, 0])
        xb = max(P[i, 0, 0], P[i, 1, 0], P[i, 2, 0])
        ya = min(P[i, 0, 1], P[i, 1, 1], P[i, 2, 1])
        yb = max(P[i, 0, 1], P[i, 1, 1], P[i, 2, 1])
        return (max(0, int((xa - x0) // CELL)), min(nx - 1, int((xb - x0) // CELL)),
                max(0, int((ya - y0) // CELL)), min(ny - 1, int((yb - y0) // CELL)))

    @njit(cache=True)
    def count(P, x0, y0, nx, ny):
        n = np.zeros(nx * ny, np.int64)
        for i in range(len(P)):
            g0, g1, h0, h1 = span(P, i, x0, y0, nx, ny)
            for gy in range(h0, h1 + 1):
                for gx in range(g0, g1 + 1):
                    n[gy * nx + gx] += 1
        return n

    @njit(cache=True)
    def fill(P, x0, y0, nx, ny, start, idx):
        pos = np.zeros(nx * ny, np.int64)
        for i in range(len(P)):
            g0, g1, h0, h1 = span(P, i, x0, y0, nx, ny)
            for gy in range(h0, h1 + 1):
                for gx in range(g0, g1 + 1):
                    c = gy * nx + gx
                    idx[start[c] + pos[c]] = i
                    pos[c] += 1

    @njit(cache=True)
    def tri_hit(ox, oy, oz, dx, dy, dz, P, i, tmax):
        ax, ay, az = P[i, 0, 0], P[i, 0, 1], P[i, 0, 2]
        e1x, e1y, e1z = P[i, 1, 0] - ax, P[i, 1, 1] - ay, P[i, 1, 2] - az
        e2x, e2y, e2z = P[i, 2, 0] - ax, P[i, 2, 1] - ay, P[i, 2, 2] - az
        px, py, pz = dy * e2z - dz * e2y, dz * e2x - dx * e2z, dx * e2y - dy * e2x
        det = e1x * px + e1y * py + e1z * pz
        if abs(det) < 1e-9:
            return False
        inv = 1.0 / det
        tx, ty, tz = ox - ax, oy - ay, oz - az
        u = (tx * px + ty * py + tz * pz) * inv
        if u < 0.0 or u > 1.0:
            return False
        qx, qy, qz = ty * e1z - tz * e1y, tz * e1x - tx * e1z, tx * e1y - ty * e1x
        v = (dx * qx + dy * qy + dz * qz) * inv
        if v < 0.0 or u + v > 1.0:
            return False
        t = (e2x * qx + e2y * qy + e2z * qz) * inv
        return 0.02 < t < tmax

    @njit(cache=True)
    def cast(pts, P, start, idx, x0, y0, nx, ny, dx, dy, dz, tmax):
        """1 where the ray from the point toward the camera meets a triangle within tmax."""
        out = np.zeros(len(pts), np.uint8)
        stamp = np.full(len(P), -1, np.int64)
        for k in range(len(pts)):
            ox, oy, oz = pts[k, 0], pts[k, 1], pts[k, 2]
            gx, gy = int((ox - x0) // CELL), int((oy - y0) // CELL)
            sx = 1 if dx > 0 else -1
            sy = 1 if dy > 0 else -1
            tx = (x0 + (gx + (1 if sx > 0 else 0)) * CELL - ox) / dx
            ty = (y0 + (gy + (1 if sy > 0 else 0)) * CELL - oy) / dy
            dtx = CELL / abs(dx)
            dty = CELL / abs(dy)
            while 0 <= gx < nx and 0 <= gy < ny:
                c = gy * nx + gx
                for j in range(start[c], start[c + 1]):
                    i = idx[j]
                    if stamp[i] == k:
                        continue
                    stamp[i] = k
                    if tri_hit(ox, oy, oz, dx, dy, dz, P, i, tmax):
                        out[k] = 1
                        break
                if out[k] or min(tx, ty) > tmax:
                    break
                if tx < ty:
                    tx += dtx
                    gx += sx
                else:
                    ty += dty
                    gy += sy
        return out

    return count, fill, cast


def covers(routes):
    """routes: [(xy (n,2) LV95, s (n,), z (n,))] -> per route a list of [s0, s1] ranges hidden from the camera."""
    allxy = np.concatenate([r[0] for r in routes]) - (E0, N0)
    lo, hi = allxy.min(axis=0) - REACH, allxy.max(axis=0) + REACH
    P = load_tris(lo, hi)
    print(len(P), "roof and wall triangles near the routes")
    x0, y0 = float(lo[0]), float(lo[1])
    nx, ny = int((hi[0] - x0) // CELL) + 1, int((hi[1] - y0) // CELL) + 1
    count, fill, cast = _kernels()
    start = np.concatenate([[0], np.cumsum(count(P, x0, y0, nx, ny))])
    idx = np.zeros(start[-1], np.int32)
    fill(P, x0, y0, nx, ny, start, idx)
    tmax = REACH / np.hypot(CAM[0], CAM[1])
    out = []
    for xy, s, z in routes:
        ss = np.arange(0.0, s[-1], RES)
        pts = np.stack([np.interp(ss, s, xy[:, 0]) - E0, np.interp(ss, s, xy[:, 1]) - N0, np.interp(ss, s, z) + EYE], axis=1)
        occ = cast(pts, P, start, idx, x0, y0, nx, ny, CAM[0], CAM[1], CAM[2], tmax).astype(bool)
        out.append(ranges(occ))
    return out


def ranges(occ):
    """Boolean per metre -> merged [s0, s1] runs, short gaps bridged, short runs dropped."""
    runs = []
    i, n = 0, len(occ)
    while i < n:
        if occ[i]:
            j = i
            while j < n and occ[j]:
                j += 1
            runs.append([float(i * RES), float(j * RES)])
            i = j
        else:
            i += 1
    merged = []
    for a, b in runs:
        if merged and a - merged[-1][1] <= MERGE_GAP:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    return [[round(a, 1), round(b, 1)] for a, b in merged if b - a >= MIN_RUN]


if __name__ == "__main__":
    s = sheets_along(route_points())
    print(len(s), "sheets:", " ".join(s))
    if "sheets" in sys.argv:
        fetch(s)
