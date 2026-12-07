"""Checks that do not trust the renderer.

1. Registration: the GWR register's own building coordinate (GKODE/GKODN, surveyed
   independently of swissBUILDINGS3D) is projected with the map camera; it must fall
   inside that building's drawn silhouette, and a click there must return that EGID.
2. Palette: every level-0 pixel must be one of the 341 palette colours (no smears).
3. Seams: colour step across chunk borders (2048 px, rendered by different
   processes) must equal the step across ordinary tile borders inside a chunk.
4. Coverage: building and tree counts against the cadastral survey.
"""
import csv
import json
import random

import numpy as np
from PIL import Image

from common import KH, RAW, REPO, S, WORK
from fetch_rasters import GX0, GY0, open_mm
from palette import PALETTE
from render import XO, YO

E0, N0 = 2670000, 1210000
out = {}

# 1. registration
rows = json.loads((REPO / "public/data/buildings.json").read_text())
by = {r[0]: r for r in rows if r[0]}
dtm = open_mm("dtm2")


def inside(h, x, y):
    sign = 0
    n = len(h) // 2
    for i in range(n):
        ax, ay, bx, by_ = h[2 * i], h[2 * i + 1], h[(2 * i + 2) % len(h)], h[(2 * i + 3) % len(h)]
        c = (bx - ax) * (y - ay) - (by_ - ay) * (x - ax)
        if c:
            s = 1 if c > 0 else -1
            if sign and s != sign:
                return False
            sign = s
    return True


grid = {}
for i, r in enumerate(rows):
    h = r[9]
    xs, ys = h[0::2], h[1::2]
    for gy in range(int(min(ys)) // 512, int(max(ys)) // 512 + 1):
        for gx in range(int(min(xs)) // 512, int(max(xs)) // 512 + 1):
            grid.setdefault((gx, gy), []).append(i)


def pick(x, y):
    best = None
    for i in grid.get((int(x) // 512, int(y) // 512), []):
        r = rows[i]
        if inside(r[9], x, y) and (best is None or r[8] < best[8]):
            best = r
    return best


n = hit = top = 0
with open(RAW / "gwr" / "gebaeude_batiment_edificio.csv", encoding="utf-8") as f:
    for row in csv.DictReader(f, delimiter="\t"):
        try:
            egid, E, N = int(row["EGID"]), float(row["GKODE"]), float(row["GKODN"])
        except ValueError:
            continue
        r = by.get(egid)
        if r is None:
            continue
        z = float(dtm[int((GY0 - N) / 2), int((E - GX0) / 2)]) + r[5] * 0.5
        a, b = E - E0, N - N0
        x, y = S * (a - b) - XO, -S / 2 * (a + b) - KH * z - YO
        n += 1
        if inside(r[9], x, y):
            hit += 1
        p = pick(x, y)
        if p and p[0] == egid:
            top += 1
out["registration"] = dict(buildings_tested=n, gwr_point_inside_silhouette=round(hit / n, 4),
                           click_returns_same_egid=round(top / n, 4))
print(out["registration"], flush=True)

# 2 + 3. palette conformity and seams on level-0 tiles
T = REPO / "public/tiles/0"
names = {p.stem for p in T.glob("*.webp")}
pal = {tuple(c) for c in np.asarray(PALETTE).reshape(-1, 3).tolist()}
code = lambda a: (a[..., 0].astype(np.int64) << 16) | (a[..., 1].astype(np.int64) << 8) | a[..., 2]
palcode = np.array(sorted((r << 16) | (g << 8) | b for r, g, b in pal))
random.seed(7)
sample = random.sample(sorted(names), min(400, len(names)))
bad = tot = 0
for s in sample:
    a = np.asarray(Image.open(T / f"{s}.webp").convert("RGBA"))
    c = code(a[..., :3][a[..., 3] > 0])  # transparent pixels (outside the canton) carry no colour
    bad += int((~np.isin(c, palcode)).sum())
    tot += c.size
out["palette"] = dict(pixels_checked=tot, off_palette=bad)
print(out["palette"], flush=True)

step = {"chunk": [], "tile": []}
for s in sorted(names):
    tx, ty = map(int, s.split("_"))
    if tx % 2 or f"{tx - 1}_{ty}" not in names:
        continue
    kind = "chunk" if tx % 4 == 0 else "tile"
    if len(step[kind]) > 300:
        continue
    La = np.asarray(Image.open(T / f"{tx - 1}_{ty}.webp").convert("RGBA")).astype(np.int16)
    Ra = np.asarray(Image.open(T / f"{tx}_{ty}.webp").convert("RGBA")).astype(np.int16)
    if not ((La[:, -1, 3] > 0).all() and (Ra[:, :2, 3] > 0).all()):
        continue  # compare only fully opaque border columns
    L, R = La[..., :3], Ra[..., :3]
    across = np.abs(L[:, -1] - R[:, 0]).sum(1)
    within = np.abs(R[:, 0] - R[:, 1]).sum(1)
    step[kind].append((across.mean(), within.mean()))
c, t = np.array(step["chunk"]), np.array(step["tile"])
out["seams"] = dict(chunk_borders=len(c), tile_borders=len(t),
                    step_across_chunk_border=round(float(c[:, 0].mean()), 2),
                    step_across_tile_border=round(float(t[:, 0].mean()), 2),
                    step_within_tile=round(float(np.r_[c[:, 1], t[:, 1]].mean()), 2))
print(out["seams"], flush=True)

# 4. coverage
import pickle
av = pickle.load(open(WORK / "av.pkl", "rb"))
nav = sum(1 for it in av["land"] if it[0] == 0)
trees = np.load(WORK / "trees.npz")
out["coverage"] = dict(buildings_3d=len(rows), buildings_with_gwr=len(by), av_building_polygons=nav,
                       trees=int(len(trees["a"])), tiles_level0=len(names))
print(out["coverage"])
(REPO / "public/data/validation.json").write_text(json.dumps(out, indent=1))
