"""Night-light map: where windows and street lamps glow after dark.

The tiles carry one fixed sun, so the viewer cannot re-light them. What it can do
is switch lights on. This script reads the finished level-0 tiles (indexed colour,
every pixel an exact palette entry) and writes a second, sparse tile pyramid in
public/lights, one RGB tile per map tile:

  R  windows of dwellings, hotels, collective housing
  G  windows of everything else that has people in it (offices, shops, schools,
     factories, churches); farm sheds, garages and unregistered structures stay dark
  B  street lamps: lamp head, pole and a quantised pool of light on the ground

Level 0 stores, for window pixels, a per-window random threshold 1..255. The viewer
lights a window when its threshold is below the share of lit windows at the chosen
hour (evenings: homes, daytime: offices). Levels 1+ store plain coverage, so far
zoom levels glow with the right density.

Lamps sit on road edges in built-up areas only, at most two per 128 px cell
(about 45 m), picked by a position hash. Everything depends only on global pixel
coordinates, so tiles join without seams.

Run:  uv run python lightmap.py        (about two minutes on four cores)
"""
import json
import shutil
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

from common import REPO, TILE
from palette import BASE, LEN, PALETTE, RAMPS
from tileversion import content_version

T = TILE
PUB = REPO / "public"
SRC = PUB / "tiles"
DEST = PUB / "lights"
CELL = 128           # lamp cell (px)
PAIR_MIN = 70        # min distance between the two lamps of a cell (px)
DENSITY_MIN = 0.06   # share of building pixels within ~90 m for a street to be lit
WIN_MARGIN = 16      # window components are labelled with this much context
POOL_RX, POOL_RY = 26, 13
HEAD_UP = 13         # lamp head above the ground point (px)

# ---------------------------------------------------------------- palette classes
NONE = 0xFFFF
C_WINDOW, C_ROAD, C_BUILDING, C_SIGN = 1, 2, 4, 8
_lut = np.full(1 << 24, NONE, np.uint16)
for i, (r, g, b) in enumerate(PALETTE):
    _lut[(r << 16) | (g << 8) | b] = i
CLASS = np.zeros(65536, np.uint8)
for i in range(BASE["window"], BASE["window"] + LEN["window"]):
    CLASS[i] = C_WINDOW
for i in range(BASE["asphalt"], BASE["asphalt"] + LEN["asphalt"]):
    CLASS[i] = C_ROAD
for name in RAMPS:
    if name.startswith(("r_", "w_")) or name in ("shutter",):
        for i in range(BASE[name], BASE[name] + LEN[name]):
            CLASS[i] = C_BUILDING
# illuminated lettering: always on after dark, in the orange window colour (byte 8: low threshold, hue 0.94)
for i in range(BASE["sign"], BASE["sign"] + LEN["sign"]):
    CLASS[i] = C_SIGN
SIGN_BYTE = 8
# the lit part of a window ramp is the same colour as nothing else, but keep ink and white out
CLASS[NONE] = 0

RESIDENTIAL = {1110, 1121, 1122, 1130, 1211, 1212, 1275}
UTILITY = {0, 1242, 1271, 1274, 1276, 1277, 1278, 1252}


def decode(path):
    a = np.asarray(Image.open(path).convert("RGBA"))
    idx = _lut[(a[..., 0].astype(np.uint32) << 16) | (a[..., 1].astype(np.uint32) << 8) | a[..., 2]]
    idx[a[..., 3] < 255] = NONE
    return idx


def mix(a, b, salt):
    """32-bit integer hash of two int arrays -> uniform floats in [0, 1)."""
    h = (a.astype(np.uint64) * np.uint64(0x9E3779B1) + b.astype(np.uint64) * np.uint64(0x85EBCA77)
         + np.uint64(salt) * np.uint64(0xC2B2AE3D)) & np.uint64(0xFFFFFFFF)
    h ^= h >> np.uint64(15)
    h = (h * np.uint64(0x2C1B3C6D)) & np.uint64(0xFFFFFFFF)
    h ^= h >> np.uint64(12)
    h = (h * np.uint64(0x297A2D39)) & np.uint64(0xFFFFFFFF)
    h ^= h >> np.uint64(15)
    return (h & np.uint64(0xFFFFFF)).astype(np.float64) / float(1 << 24)


# ---------------------------------------------------------------- lamp stamp
def _stamp():
    ys, xs = np.mgrid[-POOL_RY:POOL_RY + 1, -POOL_RX:POOL_RX + 1]
    r = np.sqrt((xs / POOL_RX) ** 2 + (ys / POOL_RY) ** 2)
    s = np.zeros(r.shape, np.uint8)
    s[r < 1.0] = 40
    s[r < 0.66] = 90
    s[r < 0.34] = 150
    return s


STAMP = _stamp()


def put(arr, y, x, patch):
    """max-blend patch (centred on y, x) into arr, clipped."""
    h, w = patch.shape
    y0, x0 = y - h // 2, x - w // 2
    ya, xa = max(y0, 0), max(x0, 0)
    yb, xb = min(y0 + h, arr.shape[0]), min(x0 + w, arr.shape[1])
    if ya >= yb or xa >= xb:
        return
    sub = arr[ya:yb, xa:xb]
    np.maximum(sub, patch[ya - y0:yb - y0, xa - x0:xb - x0], out=sub)


def lamp(pool, head, y, x):
    """pool: light on the ground (masked to ground pixels later); head: post and lamp, drawn as is."""
    put(pool, y, x, STAMP)
    for k in range(2, HEAD_UP - 1):                      # pole
        if 0 <= y - k < head.shape[0] and 0 <= x < head.shape[1]:
            head[y - k, x] = max(head[y - k, x], 70)
    halo = np.full((5, 7), 120, np.uint8)
    halo[0, [0, 6]] = halo[4, [0, 6]] = 0
    put(head, y - HEAD_UP, x, halo)
    put(head, y - HEAD_UP, x, np.full((2, 2), 255, np.uint8))


# ---------------------------------------------------------------- one tile
class Ctx:
    """3x3 tiles of palette indices around (tx, ty), decoded lazily and cached per worker."""

    def __init__(self, have):
        self.have = have
        self.cache = {}

    def tile(self, x, y):
        k = (x, y)
        if k not in self.have:
            return None
        if k not in self.cache:
            self.cache[k] = decode(SRC / "0" / f"{x}_{y}.webp")
        return self.cache[k]

    def prune(self, ty):
        for k in [k for k in self.cache if abs(k[1] - ty) > 1]:
            del self.cache[k]

    def block(self, tx, ty):
        out = np.full((3 * T, 3 * T), NONE, np.uint16)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                t = self.tile(tx + dx, ty + dy)
                if t is not None:
                    out[(dy + 1) * T:(dy + 2) * T, (dx + 1) * T:(dx + 2) * T] = t
        return out


def building_ids(rows, hulls, order, x0, y0, w, h):
    """Raster of building row numbers (-1: none) over [x0, x0+w) x [y0, y0+h), nearest on top."""
    img = Image.new("I", (w, h), -1)
    d = ImageDraw.Draw(img)
    for i in order:
        hl = hulls[i]
        d.polygon([(hl[j] - x0, hl[j + 1] - y0) for j in range(0, len(hl), 2)], fill=int(i))
    return np.asarray(img)


def windows(ctx_idx, tx, ty, kind_of_row, rows, hulls, bbox, depth_order):
    """R and G channels for one tile."""
    m = WIN_MARGIN
    sl = ctx_idx[T - m:2 * T + m, T - m:2 * T + m]
    W = CLASS[sl] == C_WINDOW
    R = np.zeros((T, T), np.uint8)
    G = np.zeros((T, T), np.uint8)
    G[CLASS[sl[m:m + T, m:m + T]] == C_SIGN] = SIGN_BYTE
    if not W.any():
        return R, G
    lab, n = ndi.label(W, structure=np.ones((3, 3)))
    ys, xs = np.nonzero(lab)
    ids = lab[ys, xs]
    gx = tx * T - m + xs
    gy = ty * T - m + ys
    big = 1 << 30
    minx = np.full(n + 1, big); miny = np.full(n + 1, big)
    maxx = np.full(n + 1, -big); maxy = np.full(n + 1, -big)
    np.minimum.at(minx, ids, gx); np.minimum.at(miny, ids, gy)
    np.maximum.at(maxx, ids, gx); np.maximum.at(maxy, ids, gy)
    bw = maxx - minx + 1
    bh = maxy - miny + 1
    large = ((bw > 4) | (bh > 6))[ids]
    # one random number per window; large facades (curtain walls, ribbons) in 4 x 6 blocks
    ax = np.where(large, minx[ids] * 7 + (gx - minx[ids]) // 4, minx[ids])
    ay = np.where(large, miny[ids] * 5 + (gy - miny[ids]) // 6, miny[ids])
    u = mix(ax, ay, 11)
    v = (1 + np.floor(u * 254)).astype(np.uint8)
    # which building is this window in
    x0, y0 = tx * T - m, ty * T - m
    near = np.nonzero((bbox[:, 2] >= x0) & (bbox[:, 0] < x0 + T + 2 * m) & (bbox[:, 3] >= y0) & (bbox[:, 1] < y0 + T + 2 * m))[0]
    order = near[np.argsort(-depth_order[near], kind="stable")]  # far first, near last
    bid = building_ids(rows, hulls, order, x0, y0, T + 2 * m, T + 2 * m)[ys, xs]
    kind = np.where(bid >= 0, kind_of_row[np.maximum(bid, 0)], 1)  # 0 home, 1 work, 2 dark
    keep = (kind < 2) & (ys >= m) & (ys < m + T) & (xs >= m) & (xs < m + T)
    for k, out in ((0, R), (1, G)):
        s = keep & (kind == k)
        out[ys[s] - m, xs[s] - m] = v[s]
    return R, G


def lamps(ctx_idx, tx, ty):
    """B channel for one tile."""
    cls = CLASS[ctx_idx]
    road = cls == C_ROAD
    glow = np.zeros((T, T), np.uint8)
    # lamps are placed per global 128 px cell, over the tile and one cell around it
    roi = (slice(T - CELL, 2 * T + CELL), slice(T - CELL, 2 * T + CELL))
    if not road[roi].any():
        return glow
    bld = (cls == C_BUILDING).reshape(3 * T // 8, 8, 3 * T // 8, 8).mean((1, 3))
    dens = ndi.uniform_filter(bld, size=32, mode="constant")
    er = ndi.binary_erosion(road, structure=ndi.generate_binary_structure(2, 1), iterations=2)
    edge = (road & ~er)[roi]
    cy, cx = np.nonzero(edge)
    cy += T - CELL
    cx += T - CELL
    ok = dens[cy // 8, cx // 8] > DENSITY_MIN
    cy, cx = cy[ok], cx[ok]
    if not len(cy):
        return glow
    gx = (tx - 1) * T + cx
    gy = (ty - 1) * T + cy
    cell = (gy // CELL) * 100000 + (gx // CELL)
    pri = mix(gx, gy, 5)
    o = np.lexsort((pri, cell))
    cell, gx, gy, cy, cx = cell[o], gx[o], gy[o], cy[o], cx[o]
    starts = np.nonzero(np.r_[True, cell[1:] != cell[:-1]])[0]
    ends = np.r_[starts[1:], len(cell)]
    picks = []
    for a, b in zip(starts, ends):
        picks.append((cy[a], cx[a]))
        far = (cy[a:b] - cy[a]) ** 2 + (cx[a:b] - cx[a]) ** 2 >= PAIR_MIN ** 2
        j = np.argmax(far) if far.any() else -1
        if j >= 0:
            picks.append((cy[a + j], cx[a + j]))
    pad = POOL_RX + 2
    pool = np.zeros((T + 2 * pad, T + 2 * pad), np.uint8)
    head = np.zeros_like(pool)
    for y, x in picks:
        yy, xx = y - T + pad, x - T + pad                # into the padded tile frame
        if -pad - HEAD_UP <= yy < T + 2 * pad + HEAD_UP and -pad <= xx < T + 2 * pad:
            lamp(pool, head, yy, xx)
    pool, head = pool[pad:pad + T, pad:pad + T], head[pad:pad + T, pad:pad + T]
    roof = (cls[T:2 * T, T:2 * T] & (C_BUILDING | C_WINDOW)) != 0   # light pools stay on the ground
    pool[roof] = 0
    return np.maximum(pool, head)


def row_job(args):
    ty, tiles, data = args
    rows, hulls, bbox, depth_order, kind_of_row = data
    have = set(tiles)
    ctx = Ctx(have)
    made = []
    for (tx, y) in sorted(t for t in tiles if t[1] == ty):
        block = ctx.block(tx, ty)
        R, G = windows(block, tx, ty, kind_of_row, rows, hulls, bbox, depth_order)
        B = lamps(block, tx, ty)
        if R.any() or G.any() or B.any():
            im = Image.fromarray(np.dstack([R, G, B]), "RGB")
            im.save(DEST / "0" / f"{tx}_{ty}.webp", lossless=True, quality=100, method=4)
            made.append((tx, ty))
    ctx.prune(ty + 5)
    return made


def load_buildings():
    rows = json.loads((PUB / "data" / "buildings.json").read_text())
    hulls = [r[9] for r in rows]
    bbox = np.array([[min(h[0::2]), min(h[1::2]), max(h[0::2]), max(h[1::2])] for h in hulls])
    depth = np.array([r[8] for r in rows])
    kind = np.array([0 if r[2] in RESIDENTIAL else 2 if r[2] in UTILITY else 1 for r in rows], np.int8)
    return rows, hulls, bbox, depth, kind


# ---------------------------------------------------------------- pyramid
def coverage(rgb):
    out = rgb.astype(np.float32)
    out[..., 0] = (rgb[..., 0] > 0) * 255
    out[..., 1] = (rgb[..., 1] > 0) * 255
    return out


def pyramid(levels0):
    prev = {}
    for x, y in levels0:
        a = np.asarray(Image.open(DEST / "0" / f"{x}_{y}.webp").convert("RGB"))
        prev[(x, y)] = coverage(a)
    levels = [sorted(levels0)]
    L = 0
    while len(prev) > 1 or L == 0:
        L += 1
        (DEST / str(L)).mkdir(exist_ok=True)
        cur = {}
        for (x, y) in sorted({(px // 2, py // 2) for px, py in prev}):
            big = np.zeros((2 * T, 2 * T, 3), np.float32)
            for dy in (0, 1):
                for dx in (0, 1):
                    k = (2 * x + dx, 2 * y + dy)
                    if k in prev:
                        big[dy * T:(dy + 1) * T, dx * T:(dx + 1) * T] = prev[k]
            small = big.reshape(T, 2, T, 2, 3).mean((1, 3))
            cur[(x, y)] = small
            Image.fromarray(np.clip(np.rint(small), 0, 255).astype(np.uint8), "RGB").save(
                DEST / str(L) / f"{x}_{y}.webp", lossless=True, quality=100, method=4)
        levels.append(sorted(cur))
        prev = cur
        if len(prev) == 1 and L > 1:
            break
    return levels


def main():
    t0 = time.time()
    atlas = json.loads((PUB / "data" / "atlas.json").read_text())
    tiles0 = [tuple(map(int, k.split("_"))) for k in atlas["tiles"][0]]
    if DEST.exists():
        shutil.rmtree(DEST)
    (DEST / "0").mkdir(parents=True)
    data = load_buildings()
    rows_ty = sorted({y for _, y in tiles0})
    jobs = [(ty, tiles0, data) for ty in rows_ty]
    only = int(sys.argv[1]) if len(sys.argv) > 1 else 0   # quick test: first N rows
    if only:
        jobs = jobs[:only]
    made = []
    with Pool(4) as pool:
        for i, m in enumerate(pool.imap_unordered(row_job, jobs)):
            made += m
            print(f"row {i + 1}/{len(jobs)}  tiles with light {len(made)}  {time.time() - t0:.0f}s", flush=True)
    levels = pyramid(made)
    atlas["lights"] = [[f"{x}_{y}" for x, y in lv] for lv in levels]
    (PUB / "data" / "atlas.json").write_text(json.dumps(atlas, ensure_ascii=False, separators=(",", ":")))
    atlas["v"] = content_version()  # the viewer's cache-busting hash covers the light tiles too
    (PUB / "data" / "atlas.json").write_text(json.dumps(atlas, ensure_ascii=False, separators=(",", ":")))
    size = sum(f.stat().st_size for f in DEST.rglob("*.webp"))
    print("lights", [len(l) for l in levels], f"{size / 1e6:.1f} MB", f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
