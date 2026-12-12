"""Reference images: the Google mesh rendered through the map camera, aligned with a swisstopo id buffer.

Per render chunk (cx, cy) of render.py (2048 px, origin XO, YO):
  1. tiles: every leaf tile whose box overlaps the ground seen in the chunk; cached in RAW/g3dt/glb.
  2. registration: top-down height grids (0.25 m) of the Google mesh and of the swisstopo roofs; the shift
     (da, db) in +-3 m (0.25 m steps) that maximises the share of interior roof cells within 0.3 m, then dh = median.
  3. render at SC x map resolution (SC = 2: 17.7 cm per pixel, about the 21 cm texel of the leaf tiles):
     Google colour + depth, and the swisstopo buffers: solid index, wall face row (faces.py), depth.

Output WORK/g3dt/ref/<cx>_<cy>.npz: rgb (H, W, 3) uint8, gdep (Google depth, float32), sid (solid index, int32,
-1), sface (face row, int32, -1), sdep (float32), kind (uint8: 0 roof, 1 wall, 2 ground, 255 none), meta json.
Never committed: these arrays hold Google pixels.

    uv run --no-project python -I g3dt/ref.py CX CY [CX CY ...]
"""
import json
import math
import sys
import time
from pathlib import Path

import numba
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]  # python -I

import faces as F  # noqa: E402
import gcommon as G  # noqa: E402
import glb  # noqa: E402
import tiles  # noqa: E402
from common import E0, KH, N0, S, VIEW  # noqa: E402

XO, YO, CW = -43008, -54272, 2048
SC = 2
MARGIN = 160            # map px around the chunk, so tall buildings at the edge are whole
OUT = G.GW / "ref"


# ------------------------------------------------------------------ rasteriser
@numba.njit(cache=True)
def raster(sx, sy, sd, tris, zbuf, ibuf, tid0):
    H, W = zbuf.shape
    for t in range(tris.shape[0]):
        i0, i1, i2 = tris[t, 0], tris[t, 1], tris[t, 2]
        x0, y0, x1, y1, x2, y2 = sx[i0], sy[i0], sx[i1], sy[i1], sx[i2], sy[i2]
        den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(den) < 1e-12:
            continue
        xa = max(int(math.floor(min(x0, x1, x2))), 0)
        xb = min(int(math.ceil(max(x0, x1, x2))), W - 1)
        ya = max(int(math.floor(min(y0, y1, y2))), 0)
        yb = min(int(math.ceil(max(y0, y1, y2))), H - 1)
        for py in range(ya, yb + 1):
            fy = py + 0.5
            for px in range(xa, xb + 1):
                fx = px + 0.5
                w0 = ((y1 - y2) * (fx - x2) + (x2 - x1) * (fy - y2)) / den
                w1 = ((y2 - y0) * (fx - x2) + (x0 - x2) * (fy - y2)) / den
                w2 = 1.0 - w0 - w1
                if w0 < -1e-6 or w1 < -1e-6 or w2 < -1e-6:
                    continue
                d = w0 * sd[i0] + w1 * sd[i1] + w2 * sd[i2]
                if d < zbuf[py, px]:
                    zbuf[py, px] = d
                    ibuf[py, px] = tid0 + t


def screen(V, X0, Y0):
    """Local a, b, h -> pixel coordinates of the SC x canvas whose map-pixel origin is (X0, Y0), and depth."""
    a, b, h = V[:, 0], V[:, 1], V[:, 2]
    x = (S * (a - b) - X0) * SC
    y = (-0.5 * S * (a + b) - KH * h - Y0) * SC
    d = VIEW[0] * a + VIEW[1] * b + VIEW[2] * h
    return x, y, d


def bary(x, y, P):
    """Barycentric weights of pixel centres (x, y) in screen triangles P (n, 3, 2)."""
    x0, y0, x1, y1, x2, y2 = P[:, 0, 0], P[:, 0, 1], P[:, 1, 0], P[:, 1, 1], P[:, 2, 0], P[:, 2, 1]
    den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
    w0 = ((y1 - y2) * (x - x2) + (x2 - x1) * (y - y2)) / den
    w1 = ((y2 - y0) * (x - x2) + (x0 - x2) * (y - y2)) / den
    return np.stack([w0, w1, 1 - w0 - w1], 1)


# ------------------------------------------------------------------ region and tiles
def chunk_frame(cx, cy):
    X0 = XO + cx * CW - MARGIN
    Y0 = YO + cy * CW - MARGIN
    return X0, Y0, CW + 2 * MARGIN


def chunk_region(cx, cy, pad=30.0):
    """Plan box (LV95 corner points) and height range of the swisstopo solids that project into the chunk frame,
    padded by pad m: the ground whose buildings the chunk shows."""
    d = np.load(G.PIPE / ".work/bldg.npz")
    X0, Y0, n = chunk_frame(cx, cy)
    lo, hi = d["bmin"].astype(np.float64), d["bmax"].astype(np.float64)
    c = 0.5 * (lo + hi)
    x = S * (c[:, 0] - c[:, 1]) - X0
    y = -0.5 * S * (c[:, 0] + c[:, 1]) - KH * c[:, 2] - Y0
    m = (x >= 0) & (x < n) & (y >= 0) & (y < n)
    a0, b0 = lo[m, 0].min() - pad + E0, lo[m, 1].min() - pad + N0
    a1, b1 = hi[m, 0].max() + pad + E0, hi[m, 1].max() + pad + N0
    return np.array([(a0, b0), (a1, b0), (a0, b1), (a1, b1)]), (float(lo[m, 2].min()) - 5, float(hi[m, 2].max()) + 5)


def fetch_chunk(cx, cy):
    EN, (z0, z1) = chunk_region(cx, cy)
    P = tiles.region_points(EN, z0, z1)
    items = tiles.collect(P, 0.0)
    files = tiles.download(items)
    return files


# ------------------------------------------------------------------ registration
def topdown(V, T, res, a0, b0, nx, ny):
    """Max height per res-m cell (top-down render of the triangles)."""
    sx = (V[:, 0] - a0) / res
    sy = (b0 - V[:, 1]) / res
    sd = -V[:, 2]
    z = np.full((ny, nx), np.inf)
    ib = np.full((ny, nx), -1, np.int64)
    raster(sx, sy, sd, T.astype(np.int64), z, ib, 0)
    return np.where(np.isfinite(z), -z, np.nan)


def register(GV, GT, SV, ST, SK):
    """(da, db, dh) to add to the Google mesh. Roof cells of swisstopo, eroded by 1 m, in the overlap."""
    from scipy import ndimage
    res = 0.25
    a0, a1 = SV[:, 0].min(), SV[:, 0].max()
    b0, b1 = SV[:, 1].min(), SV[:, 1].max()
    a0, b1 = max(a0, GV[:, 0].min()), min(b1, GV[:, 1].max())
    a1, b0 = min(a1, GV[:, 0].max()), max(b0, GV[:, 1].min())
    nx, ny = int((a1 - a0) / res), int((b1 - b0) / res)
    roof = ST[SK == 0]
    hs = topdown(SV, roof, res, a0, b1, nx, ny)
    inner = ndimage.binary_erosion(np.isfinite(hs), iterations=4)
    ys, xs = np.nonzero(inner)
    if len(ys) > 400000:
        k = np.random.default_rng(G.SEED).choice(len(ys), 400000, replace=False)
        ys, xs = ys[k], xs[k]
    pad = 12
    hg = topdown(GV, GT, res, a0 - pad * res, b1 + pad * res, nx + 2 * pad, ny + 2 * pad)
    best = None
    for di in range(-pad, pad + 1):
        for dj in range(-pad, pad + 1):
            # Google shifted by (da, db) = (dj, -di) * res: swisstopo cell (y, x) reads Google cell (y + di + pad, x - dj + pad)
            g = hg[ys + pad + di, xs + pad - dj]
            dz = hs[ys, xs] - g
            ok = np.isfinite(dz)
            if ok.sum() < 1000:
                continue
            med = np.median(dz[ok])
            score = np.mean(np.abs(dz[ok] - med) < 0.3)
            if best is None or score > best[0]:
                best = (score, dj * res, -di * res, float(med), int(ok.sum()))
    if best is None:
        return None
    score, da, db, dh, n = best
    g = hg[ys + pad - int(round(-db / res)), xs + pad - int(round(da / res))]
    dz = hs[ys, xs] - g - dh
    ok = np.isfinite(dz)
    return dict(da=da, db=db, dh=dh, share_0p3=round(float(score), 3), n_cells=n,
                rms_inliers=round(float(np.sqrt(np.mean(dz[ok][np.abs(dz[ok]) < 0.5] ** 2))), 3),
                median_abs=round(float(np.median(np.abs(dz[ok]))), 3))


def _wall_fit(gz, sz, sface, kind, fE, fN):
    """Plan shift t of the Google walls from depth differences on wall pixels: g - s = d0 + (n.t)/(n.V)
    (depth runs along VIEW). Robust: per-face medians, weighted by pixel count. Returns (t, d0, faces used)."""
    m = (kind == 1) & np.isfinite(gz) & np.isfinite(sz) & (sface >= 0)
    d = (gz - sz)[m]
    f = sface[m]
    ok = np.abs(d) < 3.0
    d, f = d[ok], f[ok]
    u, inv, cnt = np.unique(f, return_inverse=True, return_counts=True)
    keep = cnt >= 30
    med = np.array([np.median(d[inv == i]) for i in np.nonzero(keep)[0]])
    nE, nN = fE[u[keep]], fN[u[keep]]
    nv = nE * VIEW[0] + nN * VIEW[1]
    use = np.abs(nv) > 0.2
    A = np.stack([np.ones(use.sum()), nE[use] / nv[use], nN[use] / nv[use]], 1)
    w = np.sqrt(cnt[keep][use])
    sol = np.linalg.lstsq(A * w[:, None], med[use] * w, rcond=None)[0]
    return sol[1:], float(sol[0]), int(use.sum())


def refine_walls(GV, GT, X0, Y0, H, W, sz, sface, kind):
    """Second registration step on the walls; keeps the shift only if it shrinks the fitted wall offset."""
    f = np.load(G.GW / "faces.npz")
    fE, fN = f["nE"], f["nN"]

    def depth(V):
        gx, gy, gd = screen(V, X0, Y0)
        z = np.full((H, W), np.inf)
        i = np.full((H, W), -1, np.int64)
        raster(gx, gy, gd, GT, z, i, 0)
        return np.where(i >= 0, z, np.nan)

    t0, d00, nf = _wall_fit(depth(GV), sz, sface, kind, fE, fN)
    best = (float(np.hypot(*t0)), GV, [0.0, 0.0])
    for sgn in (-1.0, 1.0):
        V = GV + [sgn * t0[0], sgn * t0[1], 0.0]
        t1, _, _ = _wall_fit(depth(V), sz, sface, kind, fE, fN)
        r = float(np.hypot(*t1))
        if r < best[0]:
            best = (r, V, [sgn * float(t0[0]), sgn * float(t0[1])])
    return best[1], dict(fit_before=[round(float(x), 2) for x in t0], applied=[round(x, 2) for x in best[2]],
                         residual=round(best[0], 2), faces=nf, d0=round(d00, 2))


# ------------------------------------------------------------------ main
def build(cx, cy, force=False):
    out = OUT / f"{cx}_{cy}.npz"
    if out.exists() and not force:
        return out
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    files = fetch_chunk(cx, cy)
    prims, cr = [], {}
    for f in files:
        for p in glb.decode(f):
            prims.append(p)
            cr[p["copyright"]] = cr.get(p["copyright"], 0) + 1
    GV = np.concatenate([p["V"] for p in prims])
    off = np.cumsum([0] + [len(p["V"]) for p in prims])[:-1]
    GT = np.concatenate([p["T"] + o for p, o in zip(prims, off)]).astype(np.int64)
    tex_of = np.concatenate([np.full(len(p["T"]), k, np.int32) for k, p in enumerate(prims)])
    UV = np.concatenate([p["UV"] for p in prims])
    # swisstopo
    d = np.load(G.PIPE / ".work/bldg.npz")
    SV, ST, SK, SB = d["verts"].astype(np.float64), d["tris"].astype(np.int64), d["tri_k"], d["tri_b"]
    X0, Y0, n = chunk_frame(cx, cy)
    W = H = n * SC
    sx, sy, sd = screen(SV, X0, Y0)
    tv = (sx[ST].max(1) >= 0) & (sx[ST].min(1) < W) & (sy[ST].max(1) >= 0) & (sy[ST].min(1) < H)
    sel = np.nonzero(tv)[0]
    # registration on the solids in view
    m = (GV[:, 0] > SV[ST[sel]][:, :, 0].min() - 50) & (GV[:, 0] < SV[ST[sel]][:, :, 0].max() + 50)
    reg = register(GV, GT, SV, ST[sel], SK[sel])
    if reg is not None:
        GV = GV + [reg["da"], reg["db"], reg["dh"]]
    # swisstopo depth and faces (needed first: the wall refinement below fits against them)
    tri_face = np.load(G.GW / "tri_face.npy")
    sz = np.full((H, W), np.inf)
    si = np.full((H, W), -1, np.int64)
    raster(sx, sy, sd, ST[sel], sz, si, 0)
    ok = si >= 0
    tsel = np.where(ok, sel[np.maximum(si, 0)], -1)
    sface = np.where(ok, tri_face[np.maximum(tsel, 0)], -1).astype(np.int32)
    kind = np.where(ok, SK[np.maximum(tsel, 0)], 255).astype(np.uint8)
    if reg is not None:
        GV, wall = refine_walls(GV, GT, X0, Y0, H, W, sz, sface, kind)
        reg["wall"] = wall
    # Google render
    gx, gy, gd = screen(GV, X0, Y0)
    gz = np.full((H, W), np.inf)
    gi = np.full((H, W), -1, np.int64)
    raster(gx, gy, gd, GT, gz, gi, 0)
    rgb = np.zeros((H, W, 3), np.uint8)
    hit = gi >= 0
    py, px = np.nonzero(hit)
    t = gi[py, px]
    Ps = np.stack([gx[GT[t]], gy[GT[t]]], 2)
    w = bary(px + 0.5, py + 0.5, Ps)
    uv = (UV[GT[t]] * w[:, :, None]).sum(1)
    tk = tex_of[t]
    for k in np.unique(tk):
        m = tk == k
        tex = prims[k]["tex"]
        th, tw = tex.shape[:2]
        u = np.clip(uv[m, 0] * tw - 0.5, 0, tw - 1.001)
        v = np.clip(uv[m, 1] * th - 0.5, 0, th - 1.001)
        u0, v0 = u.astype(int), v.astype(int)
        fu, fv = (u - u0)[:, None], (v - v0)[:, None]
        c = (tex[v0, u0] * (1 - fu) * (1 - fv) + tex[v0, u0 + 1] * fu * (1 - fv) +
             tex[v0 + 1, u0] * (1 - fu) * fv + tex[v0 + 1, u0 + 1] * fu * fv)
        rgb[py[m], px[m]] = np.clip(c + 0.5, 0, 255).astype(np.uint8)
    sid = np.where(ok, SB[np.maximum(tsel, 0)], -1).astype(np.int32)
    meta = dict(cx=cx, cy=cy, X0=X0, Y0=Y0, SC=SC, tiles=len(files), prims=len(prims), copyright=cr, reg=reg,
                seconds=round(time.time() - t0, 1), requests=dict(tiles.COUNT))
    np.savez_compressed(out, rgb=rgb, gdep=np.where(hit, gz, np.nan).astype(np.float32), sid=sid, sface=sface,
                        sdep=np.where(ok, sz, np.nan).astype(np.float32), kind=kind, meta=json.dumps(meta))
    print(json.dumps(meta), flush=True)
    return out


if __name__ == "__main__":
    F.build()
    a = [int(x) for x in sys.argv[1:]]
    for cx, cy in zip(a[::2], a[1::2]):
        build(cx, cy)
