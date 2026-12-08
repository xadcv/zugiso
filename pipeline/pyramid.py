"""Build the zoom pyramid from level-0 tiles and export viewer metadata.

Level 0 is the native pixel-art canvas (lossless WebP). Each higher level halves
the resolution with a box filter (lossy WebP). Writes into public/tiles and
public/data/atlas.json, which carries a content hash `v` for cache busting.
"""
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from common import E0, KH, N0, REPO, S, TILE, WORK
from fetch_rasters import GX0, GY0, open_mm
from render import CANVAS_H, CANVAS_W, OUT, XO, YO
from tileversion import content_version

DEST = REPO / "public" / "tiles"
CLEAR = (0, 0, 0, 0)


def build():
    if DEST.exists():
        shutil.rmtree(DEST)
    (DEST / "0").mkdir(parents=True)
    have = {}
    for f in (OUT / "0").glob("*.webp"):
        shutil.copy(f, DEST / "0" / f.name)
        x, y = map(int, f.stem.split("_"))
        have[(x, y)] = True
    levels = [sorted(have)]
    nx, ny = CANVAS_W // TILE, CANVAS_H // TILE
    L = 0
    prev = set(have)
    while nx > 1 or ny > 1:
        L += 1
        nx, ny = math.ceil(nx / 2), math.ceil(ny / 2)
        (DEST / str(L)).mkdir()
        cur = set()
        for (x, y) in sorted({(px // 2, py // 2) for px, py in prev}):
            im = Image.new("RGBa", (2 * TILE, 2 * TILE), CLEAR)
            for dy in (0, 1):
                for dx in (0, 1):
                    k = (2 * x + dx, 2 * y + dy)
                    if k in prev:
                        src = Image.open(DEST / str(L - 1) / f"{k[0]}_{k[1]}.webp").convert("RGBA").convert("RGBa")
                        im.paste(src, (dx * TILE, dy * TILE))
            im = im.reduce(2).convert("RGBA")  # box filter in premultiplied space: no light fringe at the edge
            im.save(DEST / str(L) / f"{x}_{y}.webp", quality=84, alpha_quality=90, method=5)
            cur.add((x, y))
        levels.append(sorted(cur))
        prev = cur
        print("level", L, len(cur), flush=True)
    return levels


def screen(E, N, z):
    a, b = E - E0, N - N0
    return S * (a - b) - XO, -S / 2 * (a + b) - KH * z - YO


def monotone(pts):
    if len(pts) < 3:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, hi = [], []
    for p in pts:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0:
            lo.pop()
        lo.append(p)
    for p in reversed(pts):
        while len(hi) >= 2 and cross(hi[-2], hi[-1], p) <= 0:
            hi.pop()
        hi.append(p)
    return lo[:-1] + hi[:-1]


def export_meta(levels):
    dtm = open_mm("dtm2")

    def z_at(E, N):
        r = int((GY0 - N) / 2)
        c = int((E - GX0) / 2)
        return float(dtm[r, c])

    places = json.loads((REPO / "pipeline" / "places.json").read_text())
    for p in places:
        z = z_at(p["E"], p["N"])
        p["x"], p["y"] = [round(v) for v in screen(p["E"], p["N"], z)]
    # buildings for picking: exact screen-space convex silhouette + nearest depth
    d = np.load(WORK / "bldg.npz")
    info = json.loads(str(d["info"]))
    V = d["verts"].astype(np.float64)
    X = S * (V[:, 0] - V[:, 1]) - XO
    Y = -S / 2 * (V[:, 0] + V[:, 1]) - KH * V[:, 2] - YO
    D = 0.6124 * (V[:, 0] + V[:, 1]) - 0.5 * V[:, 2]
    tb = d["tri_b"]
    order = np.argsort(tb, kind="stable")
    cuts = np.searchsorted(tb[order], np.arange(len(info) + 1))
    tris = d["tris"]
    bmin, bmax = d["bmin"].astype(np.float64), d["bmax"].astype(np.float64)
    rows = []
    for i, b in enumerate(info):
        vi = np.unique(tris[order[cuts[i]:cuts[i + 1]]].ravel())
        if len(vi) < 3:
            continue
        pts = sorted(set(zip(np.round(X[vi]).astype(int).tolist(), np.round(Y[vi]).astype(int).tolist())))
        hull = monotone(pts)
        if len(hull) < 3:
            continue
        rows.append([b["egid"], b["name"], b["gklas"], b["gbauj"], b["gastw"],
                     round(float(bmax[i, 2] - bmin[i, 2]), 1),
                     round(float(bmin[i, 0] + bmax[i, 0]) / 2 + E0), round(float(bmin[i, 1] + bmax[i, 1]) / 2 + N0),
                     round(float(D[vi].min()), 1), [c for p in hull for c in p]])
    (REPO / "public" / "data").mkdir(parents=True, exist_ok=True)
    (REPO / "public" / "data" / "buildings.json").write_text(json.dumps(rows, ensure_ascii=False, separators=(",", ":")))
    old = REPO / "public" / "data" / "atlas.json"
    lights = json.loads(old.read_text()).get("lights") if old.exists() else None  # written by lightmap.py
    meta = dict(tile=TILE, width=CANVAS_W, height=CANVAS_H, levels=len(levels),
                tiles=[[f"{x}_{y}" for x, y in lv] for lv in levels], places=places,
                projection=dict(E0=E0, N0=N0, S=S, KH=KH, XO=XO, YO=YO),
                v=content_version())  # the viewer adds it to tile URLs, so new tiles bypass browser caches
    if lights:
        meta["lights"] = lights
    (REPO / "public" / "data" / "atlas.json").write_text(json.dumps(meta, ensure_ascii=False, separators=(",", ":")))
    print("meta written", len(rows), "buildings")


if __name__ == "__main__":
    levels = build() if "meta" not in sys.argv else None
    if levels is None:
        levels = []
        for L in range(0, 20):
            p = DEST / str(L)
            if not p.exists():
                break
            levels.append(sorted(tuple(map(int, f.stem.split("_"))) for f in p.glob("*.webp")))
    export_meta(levels)
