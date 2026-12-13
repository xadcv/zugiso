"""Render Canton Zug as one seamless isometric pixel-art canvas, chunk by chunk.

Every rule below depends only on global pixel / world coordinates, so chunks
(and the 512 px tiles cut from them) join without seams by construction.

Pipeline per chunk:
  1. gather terrain cells, buildings, structures, trees, land cover for the
     ground region the chunk can see (plus the sun-ward shadow casters)
  2. z-buffer rasterise all triangles -> depth + triangle id (G-buffer)
  3. orthographic shadow map from the sun
  4. deferred pixel-art shading: palette ramps, cel tones, ordered dither,
     window grids, roof tile rows, field stripes, water, earth cross-section
  5. selective outlines, eave shadows, ground contact lines
  6. painter's-order tree sprites with depth test
"""
import json
import math
import os
import pickle
import re
import sys
import time
from pathlib import Path

import numba as nb
from scipy import ndimage as ndi
import numpy as np
import shapely
from PIL import Image
from rasterio import features
from rasterio.transform import from_origin

import galleries
import sites
import sprites
from common import E0, KH, N0, S, SUN, TILE, VIEW, WORK
from fetch_rasters import GX0, GY0, open_mm
from palette import BASE, LEN, PAL, PAPER, RAMP_BASE, RAMP_ID, RAMP_LEN

CW = 2048                    # chunk size (px)
M = 192                      # margin (px)
GR = 0.5                     # ground class raster resolution (m)
SR = 0.4                     # shadow map resolution (m)
XO, YO = -43008, -54272      # canvas origin in global screen coordinates
CANVAS_W, CANVAS_H = 168 * TILE, 92 * TILE
LAKE_Z = 413.6               # Zugersee surface (m a.s.l.)
DATUM = LAKE_Z - 50.0        # floor of the earth cross-section along the canton edge
C_VIEW = VIEW[0]             # 0.6124
UDEN = S / 2 + 2 * KH * C_VIEW
OUT = Path(os.environ.get("ZUG_TILES", str(WORK / "tiles")))

# light space basis
_s = SUN / np.linalg.norm(SUN)
_e1 = np.array([-_s[1], _s[0], 0.0])
_e1 /= np.linalg.norm(_e1)
_e2 = np.cross(_s, _e1)
LBASIS = np.stack([_e1, _e2, _s])

BAYER = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]], np.float64)

# ------------------------------------------------------------------ classes
# ground codes (AV art index); extra: 100 sleepers, 101 rails, 255 none
GROUND_RAMP = np.full(256, RAMP_ID["meadow"], np.int32)
_gr = {0: "plaza", 1: "asphalt", 2: "pave", 3: "garden", 4: "ballast", 5: "asphalt", 6: "pool", 7: "plaza",
       8: "meadow", 9: "orchard", 10: "orchard", 11: "garden", 12: "moor", 13: "meadow", 14: "water", 15: "water",
       16: "reed", 17: "forest", 18: "forest", 19: "meadow", 20: "garden", 21: "rock", 22: "rock", 23: "rock",
       24: "sand", 25: "rock", 100: "wood", 101: "rail", 102: "court", 103: "white",
       104: "lush", 105: "turf", 106: "tartan", 107: "tartan", 108: "yline", 109: "gravel",
       110: "pave", 111: "court", 112: "lush", 113: "lush", 114: "sand"}
for k, v in _gr.items():
    GROUND_RAMP[k] = RAMP_ID[v]
CROP_RAMPS = np.array([RAMP_ID[n] for n in ("lush", "meadow", "hay", "wheat", "plough")], np.int32)


# ------------------------------------------------------------------ kernels
@nb.njit(cache=True, fastmath=True)
def raster(sx, sy, sz, tris, hole, hx, hy, off, zbuf, ibuf, keep_min):
    """Depth-buffer the triangles. A triangle with hole[t] set is wire mesh: only the pixels of a diagonal
    lattice (period 4 px, in canvas coordinates hx + px, hy + py) are drawn, so what is behind shows through."""
    H, W = zbuf.shape
    for t in range(tris.shape[0]):
        mesh = hole[t] != 0
        i0, i1, i2 = tris[t, 0], tris[t, 1], tris[t, 2]
        x0, y0, z0 = sx[i0], sy[i0], sz[i0]
        x1, y1, z1 = sx[i1], sy[i1], sz[i1]
        x2, y2, z2 = sx[i2], sy[i2], sz[i2]
        area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if abs(area) < 1e-9:
            continue
        minx = max(int(math.floor(min(x0, min(x1, x2)))), 0)
        maxx = min(int(math.ceil(max(x0, max(x1, x2)))), W - 1)
        miny = max(int(math.floor(min(y0, min(y1, y2)))), 0)
        maxy = min(int(math.ceil(max(y0, max(y1, y2)))), H - 1)
        if minx > maxx or miny > maxy:
            continue
        inv = 1.0 / area
        for py in range(miny, maxy + 1):
            cy = py + 0.5
            for px in range(minx, maxx + 1):
                if mesh and ((hx + px + hy + py) & 3) != 0 and ((hx + px - hy - py) & 3) != 0:
                    continue
                cx = px + 0.5
                w0 = ((x1 - cx) * (y2 - cy) - (x2 - cx) * (y1 - cy)) * inv
                if w0 < -1e-6:
                    continue
                w1 = ((x2 - cx) * (y0 - cy) - (x0 - cx) * (y2 - cy)) * inv
                if w1 < -1e-6:
                    continue
                w2 = 1.0 - w0 - w1
                if w2 < -1e-6:
                    continue
                z = w0 * z0 + w1 * z1 + w2 * z2
                if keep_min:
                    if z < zbuf[py, px]:
                        zbuf[py, px] = z
                        ibuf[py, px] = t + off
                else:
                    if z > zbuf[py, px]:
                        zbuf[py, px] = z


@nb.njit(cache=True)
def shadow_discs(lx, ly, lz, rad, smap):
    H, W = smap.shape
    for i in range(lx.shape[0]):
        r = rad[i]
        x0 = max(int(lx[i] - r), 0)
        x1 = min(int(lx[i] + r) + 1, W - 1)
        y0 = max(int(ly[i] - r), 0)
        y1 = min(int(ly[i] + r) + 1, H - 1)
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                dx = x + 0.5 - lx[i]
                dy = y + 0.5 - ly[i]
                if dx * dx + dy * dy <= r * r and lz[i] > smap[y, x]:
                    smap[y, x] = lz[i]


@nb.njit(cache=True)
def h32(x, y, s):
    h = (x * 374761393 + y * 668265263 + s * 2147483647) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((h ^ (h >> 16)) & 0xFFFF) / 65536.0


@nb.njit(cache=True)
def quant(tf, gx, gy, bayer):
    """Cel-band quantisation with a checker dither only near band edges."""
    fl = math.floor(tf)
    fr = tf - fl
    if fr < 0.38:
        return int(fl)
    if fr > 0.62:
        return int(fl) + 1
    return int(fl) + (1 if ((gx + gy) & 1) == 0 else 0)


@nb.njit(cache=True)
def lake_depth(lk, a, b, a0, b1):
    """swissBATHY3D water depth (m) at (a, b) from the 4 m grid, bilinear between surveyed cells; 0 off the survey."""
    fx = (a - a0) / 4.0 - 0.5
    fy = (b1 - b) / 4.0 - 0.5
    j = int(math.floor(fx))
    i = int(math.floor(fy))
    if i < 0 or j < 0 or i + 1 >= lk.shape[0] or j + 1 >= lk.shape[1]:
        return 0.0
    d00 = lk[i, j]
    d01 = lk[i, j + 1]
    d10 = lk[i + 1, j]
    d11 = lk[i + 1, j + 1]
    if d00 == 0 or d01 == 0 or d10 == 0 or d11 == 0:
        ii = i + (1 if fy - i > 0.5 else 0)
        jj = j + (1 if fx - j > 0.5 else 0)
        return lk[ii, jj] / 10.0
    tx = fx - j
    ty = fy - i
    return ((d00 * (1 - tx) + d01 * tx) * (1 - ty) + (d10 * (1 - tx) + d11 * tx) * ty) / 10.0


@nb.njit(cache=True)
def tone_idx(ramp, t, rbase, rlen):
    n = rlen[ramp]
    if t < 0:
        t = 0
    if t > n - 1:
        t = n - 1
    return rbase[ramp] + t


@nb.njit(cache=True, fastmath=True)
def shade(zbuf, ibuf, gx0, gy0, S_, KH_, CV, UDEN_,
          # terrain
          nT, tnorm_grid, tg_a0, tg_b1, tg_res,
          ground, gr_a0, gr_b1, gr_res, pcls, pang, gdist, gtop,
          crop, cr_a0, cr_b1, ground_ramp, crop_ramps, lk, lk_a0, lk_b1,
          # buildings
          nB, b_kind, b_bld, b_surf, b_n, bld_roof, surf_ramp, bld_wall, bld_style, bld_base, bld_top, bld_grid,
          pv, pv_c0, pv_r0, w_u0, w_off, w_n, w_top, w_ua, w_ub,
          # structures
          nS, s_kind, s_n,
          # slab
          nL, l_n, dtm_top, slab_water,
          # shadow
          smap, lb, l_x0, l_y0, l_res, sun,
          rbase, rlen, bayer, out, grp, surf_out):
    H, W = zbuf.shape
    for py in range(H):
        for px in range(W):
            tid = ibuf[py, px]
            if tid < 0:
                out[py, px] = -1
                grp[py, px] = -1
                continue
            gx = gx0 + px
            gy = gy0 + py
            X = gx + 0.5
            Y = gy + 0.5
            d = zbuf[py, px]
            u = (2 * KH_ * d - Y) / UDEN_
            h = 2.0 * (CV * u - d)
            v = X / S_
            a = 0.5 * (u + v)
            b = 0.5 * (u - v)
            # shadow
            lx = a * lb[0, 0] + b * lb[0, 1] + h * lb[0, 2]
            ly = a * lb[1, 0] + b * lb[1, 1] + h * lb[1, 2]
            lz = a * lb[2, 0] + b * lb[2, 1] + h * lb[2, 2]
            sxi = int((lx - l_x0) / l_res)
            syi = int((ly - l_y0) / l_res)
            shadow = False
            if 0 <= sxi < smap.shape[1] and 0 <= syi < smap.shape[0]:
                if smap[syi, sxi] > lz + 0.45:
                    shadow = True
            col = PAPER_IDX
            if tid < nT:
                # ---------------------------------------------------- terrain
                grp[py, px] = 0
                surf_out[py, px] = 0
                gc = int((a - gr_a0) / gr_res)
                grr = int((gr_b1 - b) / gr_res)
                pid = -1
                if 0 <= gc < ground.shape[1] and 0 <= grr < ground.shape[0]:
                    pid = ground[grr, gc]
                cls = 13
                ang = 0.0
                if pid >= 0:
                    cls = pcls[pid]
                    ang = pang[pid]
                tc = int((a - tg_a0) / tg_res)
                tr = int((tg_b1 - b) / tg_res)
                tc = min(max(tc, 0), tnorm_grid.shape[1] - 1)
                tr = min(max(tr, 0), tnorm_grid.shape[0] - 1)
                nx = tnorm_grid[tr, tc, 0]
                ny = tnorm_grid[tr, tc, 1]
                nz = tnorm_grid[tr, tc, 2]
                lam = nx * sun[0] + ny * sun[1] + nz * sun[2]
                if lam < 0:
                    lam = 0.0
                tf = 3.0 + 4.2 * (lam - sun[2])
                if shadow:
                    tf -= 1.7
                ramp = ground_ramp[cls]
                if cls == 14 or cls == 15:
                    # water: depth by distance to shore
                    dist = gdist[grr, gc] if (0 <= gc < ground.shape[1] and 0 <= grr < ground.shape[0]) else 99.0
                    if cls == 15 and dist < 4:
                        col = tone_idx(RID_SHALLOW, 3 if not shadow else 1, rbase, rlen)
                    elif dist < 1.2:
                        ramp = 22  # foam placeholder replaced below
                        col = tone_idx(RID_FOAM, 3 if not shadow else 1, rbase, rlen)
                    else:
                        # lakes: colour by the surveyed depth (the shore bench, the steep Seehalde, the deep
                        # basin); rivers and unsurveyed water by distance to the shore
                        dep = lake_depth(lk, a, b, lk_a0, lk_b1) if cls == 14 else 0.0
                        if dep > 0.0:
                            if dep < 1.5:
                                ramp = RID_SHALLOW
                                tf = 4.2 - dep * 1.2
                            else:
                                ramp = RID_WATER
                                tf = 4.6 - 4.2 * math.sqrt(min(dep, 80.0) / 80.0)
                        elif dist < 7:
                            ramp = RID_SHALLOW
                            tf = 4.2 - dist * 0.25
                        else:
                            ramp = RID_WATER
                            tf = 4.6 - min(dist, 140.0) / 34.0
                        if cls == 15:
                            tf -= 0.3
                        if shadow:
                            tf -= 1.0
                        t = quant(tf, gx, gy, bayer)
                        # wave glints
                        cxq = gx // 14
                        cyq = gy // 7
                        hq = h32(cxq, cyq, 7)
                        if hq < 0.28 and dist > 10:
                            ox = int(h32(cxq, cyq, 8) * 9)
                            oy = int(h32(cxq, cyq, 9) * 6)
                            lxp = gx - cxq * 14 - ox
                            if gy - cyq * 7 == oy and 0 <= lxp < 3:
                                t += 2
                            elif gy - cyq * 7 == oy + 1 and 1 <= lxp < 2:
                                t += 1
                        col = tone_idx(ramp, t, rbase, rlen)
                    out[py, px] = col
                    continue
                if cls == 8 or cls == 13 or cls == 19:
                    cc = int((a - cr_a0) / 2.0)
                    cr = int((cr_b1 - b) / 2.0)
                    if 0 <= cc < crop.shape[1] and 0 <= cr < crop.shape[0]:
                        ramp = crop_ramps[crop[cr, cc]]
                    if cls == 8:
                        # mowing / furrow stripes along the parcel's long axis
                        ca = math.cos(ang)
                        sa = math.sin(ang)
                        s = (-a * sa + b * ca) / 2.2
                        if (int(math.floor(s)) & 3) == 0:
                            tf -= 0.75
                        elif (int(math.floor(s)) & 3) == 2:
                            tf += 0.4
                elif cls == 11 or cls == 3:
                    hq = h32(int(math.floor(a * 1.2)), int(math.floor(b * 1.2)), 3)
                    if hq < 0.10:
                        tf += 1.0
                    elif hq < 0.16:
                        tf -= 1.0
                elif cls == 17 or cls == 18:
                    hq = h32(int(math.floor(a)), int(math.floor(b)), 4)
                    if hq < 0.2:
                        tf -= 1.0
                elif cls == 12 or cls == 16:
                    if h32(gx, gy, 5) < 0.18:
                        tf -= 1.0
                    elif h32(gx, gy, 6) < 0.1:
                        tf += 1.0
                elif cls == 1:
                    tf -= 0.2
                elif cls == 102:
                    # tartan / clay court
                    if h32(gx, gy, 13) < 0.12:
                        tf -= 0.7
                elif cls == 103:
                    tf += 1.0
                elif cls == 104 or cls == 105:
                    # pitches: grass mown in 5.25 m bands across the pitch; artificial turf evenly
                    s = (-a * math.sin(ang) + b * math.cos(ang)) / 5.25
                    if (int(math.floor(s)) & 1) == 0:
                        tf += 0.45 if cls == 104 else 0.2
                    else:
                        tf -= 0.35 if cls == 104 else 0.15
                elif cls == 106:
                    if h32(gx, gy, 13) < 0.1:
                        tf -= 0.6
                elif cls == 107 or cls == 111:
                    tf += 2.0
                elif cls == 112:
                    # golf fairways: mown in 5.25 m stripes along the hole
                    s = (-a * math.sin(ang) + b * math.cos(ang)) / 5.25
                    tf += 0.75 if (int(math.floor(s)) & 1) == 0 else 0.25
                elif cls == 113:
                    tf += 1.2       # greens and tees, close-mown
                elif cls == 108:
                    tf += 0.6
                elif cls == 2 or cls == 7 or cls == 0 or cls == 110:
                    # paving joints
                    if (int(math.floor(a / 1.1)) + int(math.floor(b / 1.1))) % 7 == 0 and h32(gx, gy, 11) < 0.3:
                        tf -= 1.0
                elif cls == 100:
                    ca = math.cos(ang)
                    sa = math.sin(ang)
                    s = (a * ca + b * sa) / 0.62
                    if (int(math.floor(s)) & 1) == 0:
                        tf += 0.6
                    else:
                        ramp = RID_BALLAST
                elif cls == 6:
                    # swimming pool: rim + water
                    dist = gdist[grr, gc] if (0 <= gc < ground.shape[1] and 0 <= grr < ground.shape[0]) else 9.0
                    if dist < 0.6:
                        ramp = RID_WHITE
                        tf = 4.0
                    else:
                        tf = 3.6
                t = quant(tf, gx, gy, bayer)
                out[py, px] = tone_idx(ramp, t, rbase, rlen)
            elif tid < nT + nB:
                # ---------------------------------------------------- building
                k = tid - nT
                kind = b_kind[k]
                bi = b_bld[k]
                grp[py, px] = 1 + bi
                surf_out[py, px] = 1 + b_surf[k]
                nx = b_n[k, 0]
                ny = b_n[k, 1]
                nz = b_n[k, 2]
                if kind == 0:
                    ramp = surf_ramp[b_surf[k]]
                    if ramp != RID_SOLAR and ramp != RID_PLAZA and ramp != RID_RGLASS:
                        # photovoltaic arrays found pixel by pixel in SWISSIMAGE (not on paved terraces nor on
                        # glass roofs, whose dark ribs read alike)
                        pc = int(math.floor(a + pv_c0))
                        pr = int(math.floor(pv_r0 - b))
                        if 0 <= pr < pv.shape[0] and 0 <= pc < pv.shape[1] * 8:
                            if (pv[pr, pc >> 3] >> (7 - (pc & 7))) & 1:
                                ramp = RID_SOLAR
                    lam = nx * sun[0] + ny * sun[1] + nz * sun[2]
                    if lam < 0:
                        lam = 0.0
                    if nz > 0.985:
                        tf = 4.0
                        if h32(gx, gy, 21) < 0.08:
                            tf -= 1.0
                        if ramp == RID_SOLAR:
                            if (gx % 4 == 0) or (gy % 3 == 0):
                                tf = 5.0
                        elif ramp == RID_RGLASS:
                            # glazing bars of a flat glass roof
                            tf = 3.0
                            if gx % 3 == 0:
                                tf = 5.2
                    else:
                        tf = 2.2 + 4.0 * lam
                        if ramp == RID_SOLAR:
                            if (gx % 4 == 0) or (gy % 3 == 0):
                                tf += 1.5
                        else:
                            # tile courses: contour lines of height on the roof plane
                            rowp = h * KH_
                            if (int(math.floor(rowp)) % 3) == 0:
                                tf -= 0.8
                    if shadow:
                        tf -= 1.8
                    t = quant(tf, gx, gy, bayer)
                    if ramp == RID_BLUE and ((int(math.floor(h * KH_ / 2.0)) + gx // 2) & 1) == 0:
                        ramp = RID_WHITE
                        t += 1
                    out[py, px] = tone_idx(ramp, t, rbase, rlen)
                else:
                    # facade top above this point (before the normal is flipped)
                    ztop = bld_top[bi] - h
                    fu = -1.0    # metres along the facade from its start, and its length
                    fl = 0.0
                    onx = nx     # outward normal before it is turned to the camera
                    ony = ny
                    if w_n[k] > 0:
                        hl0 = math.sqrt(nx * nx + ny * ny) + 1e-9
                        uf = a * ny / hl0 - b * nx / hl0
                        fu = uf - w_ua[k]
                        fl = w_ub[k] - w_ua[k]
                        jb = int(math.floor(uf - w_u0[k]))
                        jb = min(max(jb, 0), w_n[k] - 1)
                        zt = w_top[w_off[k] + jb]
                        if zt > -1e8:
                            ztop = min(bld_top[bi], zt) - h
                    # wall: orient normal towards the camera
                    if nx * VIEW_A + ny * VIEW_B > 0:
                        nx = -nx
                        ny = -ny
                    lam = nx * sun[0] + ny * sun[1]
                    ramp = bld_wall[bi]
                    style = bld_style[bi]
                    tf = 3.1 + 2.6 * lam
                    if shadow:
                        tf -= 1.6
                    # wall-local pixel coordinates
                    hl = math.sqrt(nx * nx + ny * ny) + 1e-9
                    tx = ny / hl
                    ty = -nx / hl
                    kpx = abs(S_ * (tx - ty))
                    um = a * tx + b * ty
                    zrel = h - bld_base[bi]
                    pu = int(math.floor(um * max(kpx, 0.25)))
                    pz = int(math.floor(zrel * KH_))
                    win = False
                    lit = False
                    wramp = RID_WINDOW
                    wmode = 0
                    t = quant(tf, gx, gy, bayer)
                    if style == 6:
                        # timber barn: vertical boards
                        if pu % 2 == 0:
                            t -= 1
                    elif style >= 13 and fl > 0.0:
                        wall_h = zrel + ztop
                        if style == 14:
                            bayw = 3.8
                        elif style == 13:
                            bayw = 3.3
                        elif style == 15:
                            bayw = 3.6
                        elif style == 17:
                            bayw = 1.25
                        elif style == 22:
                            bayw = 3.1
                        elif style == 24:
                            bayw = 3.2
                        elif style == 25:
                            bayw = 3.3
                        elif style == 26:
                            bayw = 4.6
                        elif style == 31:
                            bayw = bld_grid[bi, 0]
                        else:
                            bayw = 99.0
                        nbay = max(1, int(fl / bayw + 0.5))
                        bw = fl / nbay
                        ib = int(fu / bw)
                        cx = fu - ib * bw - 0.5 * bw
                        if style == 13 or style == 15:
                            # baroque manor (13) and classicist villa (15): stone plinth, eaves cornice,
                            # tall windows with louvred shutters on each bay; the villa has an attic frieze
                            plinth = 0.7 if style == 13 else 0.9
                            fh = 3.5 if style == 13 else 3.6
                            zf = (zrel - plinth) % fh
                            fi = int((zrel - plinth) / fh)
                            if zrel < plinth:
                                ramp = RID_STONE
                                t -= 1
                            elif ztop < 0.35:
                                t += 1
                            elif style == 13 and (fu < 0.4 or fu > fl - 0.4):
                                ramp = RID_WHITE_W
                            elif style == 15 and ztop < 1.25:
                                if 0.5 < ztop < 1.0 and abs(cx) < 0.3 and kpx > 0.6:
                                    win = True
                            elif kpx > 0.6 and ztop > 0.9 and 0.9 <= zf <= 2.6:
                                if abs(cx) < 0.55:
                                    win = True
                                    if zf > 2.1 and h32(ib * 7 + fi, bi % 9973, 17) < 0.22:
                                        lit = True
                                elif abs(cx) < 1.05:
                                    sh = RID_SHUTW if style == 13 else RID_SHUTG
                                    out[py, px] = tone_idx(sh, (3 if lam > 0.3 else 2) if style == 13 else (2 if lam > 0.3 else 1), rbase, rlen)
                                    continue
                            elif kpx > 0.6 and ztop > 0.9 and 0.65 <= zf < 0.9 and abs(cx) < 0.75:
                                ramp = RID_STONE if style == 15 else RID_WHITE_W
                                t += 1
                        elif style == 24:
                            # Regierungsgebäude: sandstone. Rusticated plinth and ground floor with round-arched
                            # windows, a string course, the piano nobile with framed and hooded windows, a frieze
                            # of oculi under the main cornice. The risalits (taller wall top) carry an arcade of
                            # tall arched windows, an arched top storey and a balustraded attic; the east one
                            # the entrance door.
                            zr = h - REG_G
                            ris = ztop + h > 432.0
                            if (fu < 0.55 or fu > fl - 0.55) and zr > 2.3 and ztop > 0.75:
                                # rusticated quoins
                                if (pz // 2) % 2 == 0:
                                    t += 1
                                else:
                                    t -= 1
                            elif zr < 2.3:
                                ramp = RID_STONE
                                t -= 1
                                if kpx > 0.6 and abs(cx) < 0.45 and 0.9 < zr < 1.7 and not (ris and onx > 0.6 and ib == 1):
                                    win = True
                            elif zr < 7.3:
                                ar = 0.75 if (ris and onx > 0.6 and ib == 1) else 0.6
                                top = (5.4 if ar > 0.7 else 5.9) + ar * math.sqrt(max(0.0, 1.0 - (cx / ar) ** 2))
                                if kpx > 0.6 and abs(cx) < ar and (2.4 if ar > 0.7 else 3.4) < zr < top:
                                    if ar > 0.7:
                                        ramp = RID_WOOD
                                        t = 1 if lam < 0.3 else 2
                                    else:
                                        win = True
                                        if zr > 5.0 and h32(ib * 5 + 1, bi % 9973, 23) < 0.2:
                                            lit = True
                                elif kpx > 0.6 and abs(cx) < ar + 0.25 and zr < top + 0.3 and zr > top - 1.0:
                                    t += 1
                                elif (pz % 3) == 0:
                                    t -= 1
                            elif zr < 7.9:
                                t += 1
                            elif not ris:
                                if ztop < 0.3:
                                    t += 1
                                elif ztop < 0.75:
                                    t += 0
                                elif kpx > 0.6 and 12.6 < zr < 13.4 and cx * cx + (zr - 13.0) ** 2 < 0.09:
                                    win = True
                                elif kpx > 0.6 and abs(cx) < 0.55 and 8.2 < zr < 10.9:
                                    win = True
                                    if zr > 9.8 and h32(ib * 5 + 2, bi % 9973, 23) < 0.25:
                                        lit = True
                                elif kpx > 0.6 and ((abs(cx) < 0.75 and 8.0 < zr < 11.0) or (abs(cx) < 0.9 and 11.15 < zr < 11.6)):
                                    t += 1
                            else:
                                if ztop < 0.25:
                                    t += 1
                                elif ztop < 1.0:
                                    # balustrade
                                    if pu % 2 == 0:
                                        t -= 1
                                elif ztop < 1.6:
                                    t += 1
                                elif kpx > 0.6 and abs(cx) < 0.7 and 8.0 < zr < 10.2 + 0.7 * math.sqrt(max(0.0, 1.0 - (cx / 0.7) ** 2)):
                                    win = True
                                    if zr > 9.5 and h32(ib * 5 + 3, bi % 9973, 23) < 0.3:
                                        lit = True
                                elif kpx > 0.6 and abs(cx) < 0.5 and 12.4 < zr < 14.0 + 0.5 * math.sqrt(max(0.0, 1.0 - (cx / 0.5) ** 2)):
                                    win = True
                                elif 11.6 < zr < 12.0 or (kpx > 0.6 and abs(cx) > 0.5 * bw - 0.35):
                                    t += 1
                        elif style == 25:
                            # Hauptpost (1902): rusticated granite ground floor with round-arched openings,
                            # sandstone upper floors between giant pilasters, hooded windows, an entablature;
                            # above the cornice the mansard of red-brown tiles with dormers. The bowed centre of the
                            # west front: columns, the POST UND TELEGRAPH frieze, a balustraded attic with the
                            # arms of Zug.
                            zr = h - POST_G
                            bow = a < POST_BOW[0] and abs(b - POST_BOW[1]) < POST_BOW[2]
                            if bow:
                                fb = b - POST_BOW[1] + 1.5 * POST_BOW[3]
                                ib = int(math.floor(fb / POST_BOW[3]))
                                cx = fb - (ib + 0.5) * POST_BOW[3]
                                bw = POST_BOW[3]
                            if zr < 0.6:
                                ramp = RID_STONE
                                t -= 2
                            elif zr < 5.6:
                                ramp = RID_STONE
                                ar = 0.8
                                top = 3.9 + ar * math.sqrt(max(0.0, 1.0 - (cx / ar) ** 2))
                                if kpx > 0.5 and abs(cx) < ar and 0.9 < zr < top:
                                    win = True
                                    if zr > 2.0 and h32(ib * 3 + 1, bi % 9973, 29) < 0.45:
                                        lit = True
                                elif (pz % 3) == 0:
                                    t -= 1
                            elif zr < 6.1:
                                ramp = RID_STONE
                                t += 1
                            elif zr < 16.6:
                                if zr > 15.8:
                                    t += 1
                                elif zr > 15.0:
                                    if bow and 15.15 < zr < 15.65 and pu % 3 != 0 and pz % 2 == 0:
                                        t -= 2
                                elif kpx > 0.5 and abs(cx) > 0.5 * bw - 0.4:
                                    t += 1
                                elif kpx > 0.5 and abs(cx) < 0.55 and 6.8 < zr < 10.3:
                                    win = True
                                    if zr > 9.0 and h32(ib * 3 + 2, bi % 9973, 29) < 0.3:
                                        lit = True
                                elif kpx > 0.5 and abs(cx) < 0.8 and 10.4 < zr < 10.9 + 0.25 * math.sqrt(max(0.0, 1.0 - (cx / 0.8) ** 2)):
                                    t += 1
                                elif kpx > 0.5 and abs(cx) < 0.5 and 11.5 < zr < 14.0:
                                    win = True
                                    if zr > 13.0 and h32(ib * 3 + 3, bi % 9973, 29) < 0.25:
                                        lit = True
                            elif bow:
                                if zr > 18.6:
                                    t += 1
                                elif abs(b - POST_BOW[1]) < 0.7 and 17.0 < zr < 18.6:
                                    if 17.55 < zr < 18.05:
                                        ramp = RID_BLUE
                                        t = 3
                                    else:
                                        ramp = RID_WHITE
                                        t = 4
                                elif zr > 17.0 and pu % 2 == 0:
                                    t -= 1
                            else:
                                ramp = RID_RBROWN
                                t = quant(2.2 + 2.6 * lam - (1.6 if shadow else 0.0), gx, gy, bayer)
                                if kpx > 0.5 and abs(cx) < 0.45 and 17.4 < zr < 19.5:
                                    win = True
                                elif kpx > 0.5 and abs(cx) < 0.7 and 17.2 < zr < 19.9:
                                    ramp = RID_WHITE_W
                                    t = 4 if lam > 0.2 else 3
                                elif pz % 3 == 0:
                                    t -= 1
                        elif style == 26:
                            # St. Jakob, Cham: white render, grey stone plinth, pilasters and cornice; tall
                            # round-arched windows with an oculus above in each bay. The tower: grey quoins, a gold
                            # clock dial on each face of the top stage, a slate-clad octagonal belfry with arched
                            # louvres.
                            zr = h - SJ_G
                            tower = a > SJ_TOWER[0] and b < SJ_TOWER[1] and ztop + h > 450.0
                            if tower:
                                cx = fu - 0.5 * fl
                            if zr < 0.8:
                                ramp = RID_STONE
                                t -= 1
                            elif tower and h > SJ_TZ[2]:
                                ramp = RID_RSLATE
                                ar = 0.45
                                if kpx > 0.5 and abs(cx) < ar and SJ_TZ[2] + 4.0 < h < SJ_TZ[2] + 7.4 + ar * math.sqrt(max(0.0, 1.0 - (cx / ar) ** 2)):
                                    win = True
                                elif pz % 3 == 0:
                                    t -= 1
                            elif tower and (fu < 0.55 or fu > fl - 0.55):
                                ramp = RID_STONE
                                if (pz // 2) % 2 == 0:
                                    t += 1
                            elif tower and h > SJ_TZ[2] - 1.1:
                                ramp = RID_STONE
                                t += 1
                            elif tower and h > SJ_TZ[0] - 1.8:
                                dz = h - SJ_TZ[1]
                                rr = math.sqrt(cx * cx + dz * dz)
                                if kpx > 0.5 and rr < 1.45:
                                    if rr > 1.22 or (abs(cx) < 0.13 and 0.0 < dz < 1.1) or (abs(dz) < 0.13 and 0.0 < cx < 0.75):
                                        ramp = RID_WINDOW
                                        t = 0
                                    else:
                                        ramp = RID_OCHRE
                                        t = 5 if lam > 0.2 and not shadow else 4
                            elif tower:
                                if kpx > 0.5 and abs(cx) < 0.35 and 449.0 < h < 451.5 + 0.35 * math.sqrt(max(0.0, 1.0 - (cx / 0.35) ** 2)):
                                    win = True
                            elif ztop < 0.6:
                                ramp = RID_STONE
                                t += 1
                            elif kpx > 0.5 and abs(cx) > 0.5 * bw - 0.45:
                                ramp = RID_STONE
                                t += 1
                            elif kpx > 0.5 and abs(cx) < 0.65 and 3.0 < zr < 8.6 + 0.65 * math.sqrt(max(0.0, 1.0 - (cx / 0.65) ** 2)):
                                win = True
                            elif kpx > 0.5 and cx * cx + (zr - 11.3) ** 2 < 0.42:
                                win = True
                        elif style == 14:
                            # chapel: stone plinth, pilasters between bays, an oculus in each bay
                            zc = 0.55 * wall_h
                            dz = zrel - zc
                            dd = math.sqrt(cx * cx + dz * dz)
                            if zrel < 0.6:
                                ramp = RID_STONE
                                t -= 1
                            elif abs(cx) > 0.5 * bw - 0.35 or fu < 0.35 or fu > fl - 0.35:
                                ramp = RID_STONE
                            elif kpx > 0.6 and dd < 0.5:
                                win = True
                            elif kpx > 0.6 and dd < 0.8:
                                ramp = RID_STONE
                                t += 1
                        elif style == 16:
                            # belfry: slate with a round-arched opening on each face
                            if kpx > 0.5 and abs(cx) < 0.3 and 0.5 < zrel < 1.9 - 2.0 * cx * cx:
                                win = True
                            elif pz % 2 == 0:
                                t -= 1
                        elif style == 17:
                            # glasshouse: white frame, panes between glazing bars
                            if zrel > 0.3 and ztop > 0.12 and abs(cx) < 0.5:
                                ramp = RID_WGLASS
                                t = 6 if lam > 0.2 and not shadow else 5
                        elif style == 28:
                            # Katastrophenbucht gallery: a painted colour field; every other one has a real
                            # round-headed niche, orange inside, on a yellow sill
                            if bi % 2 == 0 and kpx > 0.5 and abs(cx) < 0.45 * min(fl, 4.0) * 0.5:
                                if 0.55 < zrel < 1.75 + 0.3 * (1.0 - (cx / (0.225 * min(fl, 4.0))) ** 2):
                                    ramp = RID_PORANGE
                                    t = 1 if shadow else 2
                                elif 0.4 < zrel <= 0.55:
                                    ramp = RID_PYELLOW
                                    t = 4
                        elif style == 27:
                            # Ägeribad: weathered grey timber slats over a glazed ground floor (mullions 2.5 m)
                            if zrel < 4.2 and ztop > 0.6:
                                if zrel > 0.25 and (fu % 2.5) > 0.2 and kpx > 0.5:
                                    win = True
                                    if zrel > 3.0 and h32(int(fu / 2.5), bi % 9973, 23) < 0.3:
                                        lit = True
                            elif pu % 2 == 0:
                                t -= 1
                        elif style == 29:
                            # Residenz Rigiblick, Walchwil: a white slab edge at every floor (3.2 m); between the
                            # slabs glass ribbons and panels of silver metal with vertical ribs, shifted floor by floor
                            fz = zrel % 3.2
                            if ztop < 0.45 or fz < 0.45:
                                ramp = RID_WHITE_W
                                t += 1
                            elif kpx > 0.5 and h32(int(fu / 3.4), int(zrel / 3.2) + 13 * (bi % 997), 41) < 0.42:
                                win = True
                                if fz > 2.2 and h32(int(fu / 1.7), int(zrel / 3.2), bi % 9973) < 0.12:
                                    lit = True
                            elif pu % 2 == 0:
                                t -= 1
                        elif style == 30:
                            # Fischbrutanlage Walchwil: teal horizontal boards with white fish drawn on them over a
                            # white rendered plinth, a band of small windows under the eaves
                            if zrel < 1.7:
                                ramp = RID_WHITE_W
                                t += 1
                            elif 0.55 < ztop < 1.25 and kpx > 0.5 and (fu % 2.6) < 1.5:
                                win = True
                            elif kpx > 0.5 and 2.2 < zrel and ztop > 1.6 and h32(int(fu / 1.1), int(zrel / 0.45), bi % 997) < 0.07:
                                ramp = RID_WHITE_W
                                t = 5
                            elif pz % 2 == 0:
                                t -= 1
                        elif style == 31:
                            # parametric grid facade (sites.GRID): a glazed ground floor between piers, then
                            # floors of bays with a slab band, windows between piers (staggered, arched, blinds)
                            # and a top band, plain or glazed
                            G0 = bld_grid[bi]
                            gw = G0[25] * bw if G0[25] > 0.0 else G0[1]   # window width: share of this face's bay, or metres
                            gfh = G0[5]
                            fh = G0[2]
                            zr = zrel - G0[18]       # height above the ground at the building (G0[18]: ground above the solid's base)
                            if ztop < G0[11]:
                                if G0[12] >= 0.0:
                                    ramp = int(G0[12])
                                if G0[13] > 0.5 and kpx > 0.5 and 0.2 < ztop < G0[11] - 0.25 and abs(cx) < 0.5 * bw - 0.12:
                                    t = 2 + (1 if lam > 0.4 else 0) - (1 if shadow else 0)
                                else:
                                    t += 1
                            elif gfh > 0.0 and zr < gfh:
                                pw = bw - gw if gw < bw - 0.25 else 0.25
                                if kpx > 0.5 and 0.12 < zr < gfh - 0.35 and abs(cx) < 0.5 * (bw - pw):
                                    win = True
                                    if zr > 1.0 and h32(ib, bi % 9973, 17) < 0.35:
                                        lit = True
                                elif G0[22] >= 0.0:
                                    ramp = int(G0[22])
                                elif G0[8] >= 0.0:
                                    ramp = int(G0[8])
                            elif zr < 0.0:
                                # plinth below the ground line (seen where the terrain falls away)
                                if G0[22] >= 0.0:
                                    ramp = int(G0[22])
                                t -= 1
                            else:
                                zf = zr - gfh if gfh > 0.0 else zr
                                fi = int(math.floor(zf / fh))
                                fz = zf - fi * fh
                                us = fu + (fi % 2) * G0[10] * bw
                                ib2 = int(math.floor(us / bw))
                                cx2 = us - ib2 * bw - 0.5 * bw
                                hw = 0.5 * gw
                                wtop = G0[3] + G0[4]
                                inw = kpx > 0.5 and abs(cx2) < hw and G0[3] <= fz < wtop and ztop > 0.25
                                if inw and G0[14] > 0.5 and ztop < fh + 0.6:
                                    dz = fz - (wtop - hw)
                                    if dz > 0.0 and dz * dz + cx2 * cx2 > hw * hw:
                                        inw = False
                                if fz < G0[6]:
                                    if G0[7] >= 0.0:
                                        ramp = int(G0[7])
                                    t += 1
                                elif inw and G0[9] > 2.5:
                                    # a regular checker of two panel colours (no windows)
                                    if (ib2 + fi) % 2 == 0:
                                        ramp = int(G0[16])
                                    elif G0[15] >= 0.0:
                                        ramp = int(G0[15])
                                elif inw:
                                    wmode = int(G0[9])
                                    if wmode == 2 and h32(ib2, fi + 31 * (bi % 997), 43) < G0[17]:
                                        # a lowered blind or a closed panel
                                        ramp = int(G0[16]) if G0[16] >= 0.0 else RID_MESH
                                        t = (1 if shadow else 2) + (1 if lam > 0.5 else 0)
                                    else:
                                        win = True
                                        if G0[15] >= 0.0:
                                            wramp = int(G0[15])
                                        if fz > G0[3] + 0.5 * G0[4] and h32(ib2, fi, bi % 9973) < 0.1:
                                            lit = True
                                elif G0[19] >= 0.0 and kpx > 0.5 and G0[3] <= fz < wtop and hw <= abs(cx2) < hw + 0.45 and ztop > 0.25:
                                    # shutters either side of the window
                                    ramp = int(G0[19])
                                    t = 2 if lam > 0.3 else 1
                                elif G0[24] > 0.5 and (fz < 0.18 or abs(abs(cx2) - 0.5 * bw) < 0.14 or
                                                       abs(abs(cx2) - (hw + 0.25)) < 0.1):
                                    # half-timbering: sills, posts and studs beside the windows
                                    ramp = RID_WOOD
                                    t = 1
                                elif G0[22] >= 0.0 and gfh <= 0.0 and zr < fh:
                                    ramp = int(G0[22])
                                elif G0[8] >= 0.0:
                                    ramp = int(G0[8])
                            if G0[23] >= 0.0 and G0[20] <= zr < G0[20] + G0[21] and kpx > 0.5 and 0.6 < fu < fl - 0.6:
                                # sign band: a field in the sign colour with lighter strokes for the lettering
                                win = False
                                ramp = int(G0[23])
                                t = 4 if h32(int(fu * 2.8), int((zr - G0[20]) * 5.0), bi % 9973) < 0.32 else 1
                        elif style == 18:
                            # plain render; on the tower's west face the arms of Zug (white, a blue fess)
                            if onx < -0.6 and abs(cx) < 0.5 and 1.2 < zrel < 2.6 and kpx > 0.5:
                                if 1.65 < zrel < 2.15:
                                    ramp = RID_BLUE
                                    t = 3
                                else:
                                    ramp = RID_WHITE
                                    t = 4
                        elif style == 19:
                            # Coop City core: frosted glass panels 2.5 by 3 m, down to the pavement at the
                            # corners; under the boxes a glazed shop front; mesh parapet round the roof terrace
                            zg = zrel - COOP_DZ
                            cz = 12.7 if fl > 50.0 else 5.3
                            edge = min(fu, fl - fu)
                            if zg > 14.2:
                                ramp = RID_MESH
                                if pz % 2 == 0:
                                    t -= 1
                            elif edge > cz and zg < 4.3:
                                if zg > 3.6:
                                    ramp = RID_FROST
                                    t += 1
                                elif kpx > 0.6 and (fu % 2.5) * kpx >= 1.0:
                                    win = True
                                    if zg > 2.9 and h32(int(fu / 2.5), bi, 23) < 0.5:
                                        lit = True
                                else:
                                    ramp = RID_CONC
                            else:
                                ramp = RID_FROST
                                t += 1
                                sx = edge - 2.9
                                # rows run along screen rows, not along the wall's level lines (which slope)
                                sg = 1.0 if fu < 0.5 * fl else -1.0
                                row = int(math.floor((zg - 1.8 + S_ / (2.0 * KH_) * sg * (ony - onx) * sx) * KH_))
                                if fl > 50.0 and ony < -0.8 and 0.0 <= sx < 1.6 and 0 <= row < COOP_TEXT.shape[0]:
                                    col = int(sx * kpx) if fu > 0.5 * fl else int((1.6 - sx) * kpx)
                                    if col <= 3 and COOP_TEXT[row, col]:
                                        out[py, px] = tone_idx(RID_SIGN, 3 if lam > 0.2 and not shadow else 2, rbase, rlen)
                                        continue
                                if kpx > 1.5 and (fu % 2.5) * kpx < 1.0:
                                    t -= 1
                                elif (zg % 3.0) * KH_ < 1.0:
                                    t -= 1
                        elif style == 20 or style == 21:
                            # Coop City boxes: white frame round each face, end faces in white panels; the
                            # long face in stainless mesh over the glazing (20) or clear glass (21)
                            if fl < 8.0:
                                ramp = RID_FROST
                                t += 1
                                if (zrel % 3.0) * KH_ < 1.0:
                                    t -= 1
                            elif ztop < 0.45 or zrel < 0.45 or fu < 0.45 or fu > fl - 0.45:
                                ramp = RID_FROST
                                t += 2
                            elif style == 20:
                                ramp = RID_MESH
                                if pz % 2 == 0:
                                    t -= 1
                                if 4.6 < zrel < 5.1:
                                    t -= 1
                            elif 4.6 < zrel < 5.3:
                                ramp = RID_CONC
                                t -= 1
                            elif kpx > 0.6 and (fu % 2.7) * kpx >= 1.0:
                                win = True
                                if 2.5 < zrel < 4.0 and h32(int(fu / 2.7), bi, 29) < 0.6:
                                    lit = True
                            else:
                                ramp = RID_FROST
                        elif style == 22:
                            # Coop City top floor: room-high sliding doors between white piers
                            if ztop < 0.45:
                                ramp = RID_WHITE_W
                                t += 1
                            elif kpx > 0.6 and zrel > 0.15 and abs(cx) < 0.5 * bw - 0.3:
                                win = True
                                if zrel > 1.6 and h32(ib, bi, 31) < 0.3:
                                    lit = True
                            else:
                                ramp = RID_WHITE_W
                    elif style == 23:
                        # aviary steel and wire mesh: no openings
                        t += 0
                    elif style == 12:
                        # arena: light grey roof edge, dark glass band, bronze expanded metal,
                        # glazed ground floor on the south front under the canopy
                        if ztop < 2.2:
                            ramp = RID_CONC
                        elif ztop < 5.0:
                            win = True
                            if pu % max(4, int(round(3.0 * kpx))) == 0:
                                win = False
                                t -= 1
                        elif ny < -0.6 and zrel < 4.2 and zrel > 0.4:
                            win = True
                            if pu % max(4, int(round(2.0 * kpx))) == 0:
                                win = False
                        elif (pu + pz) % 3 == 0:
                            t -= 1
                    elif style == 11 and kpx > 0.5 and zrel > 0.5:
                        # Uptown: grey crown band, bronze floor bands with window ribbons
                        if ztop < 1.6:
                            ramp = RID_CONC
                            t += 1
                        else:
                            rz = pz % 7
                            if 2 <= rz <= 5 and pu % max(5, int(round(3.5 * kpx))) != 0:
                                win = True
                            elif rz == 0:
                                t += 1
                    elif (style == 9 or style == 10) and kpx > 0.6 and ztop > 0.6 and zrel > 0.5:
                        # residential towers: floor slabs, punched (to 2000) or tall (from 2001) windows
                        rz = pz % 7
                        if style == 9:
                            per = max(4, int(round(2.6 * kpx)))
                            wwid = max(2, int(round(1.4 * kpx)))
                        else:
                            per = max(4, int(round(2.2 * kpx)))
                            wwid = max(2, int(round(1.5 * kpx)))
                        cu = pu % per
                        if rz == 0:
                            t += 1
                        elif (2 <= rz <= 5 if style == 10 else 2 <= rz <= 4) and cu < wwid:
                            win = True
                            if rz == 4 and cu == 0 and h32(gx // 4, gy // 7, 5) < 0.3:
                                lit = True
                    elif kpx > 0.9 and ztop > 0.6 and zrel > 0.5:
                        if style == 2:
                            # office ribbons
                            ps = 9
                            rz = pz % ps
                            if 2 <= rz <= 5:
                                win = True
                                if pu % 4 == 0:
                                    win = False
                        elif style == 3:
                            # glass tower: full curtain with spandrels
                            if pz % 9 != 0:
                                win = True
                                if pu % 5 == 0:
                                    win = False
                        elif style == 4:
                            # industrial: high strip, corrugation
                            if pz >= int(3.5 * KH_) and pz % 12 in (8, 9) and pu % 6 < 4:
                                win = True
                            elif pu % 2 == 0:
                                t -= 1
                        elif style == 7:
                            # church: tall arched windows
                            per = max(5, int(round(4.5 * kpx)))
                            if pu % per in (2, 3) and 6 <= pz <= 22 and pz < (bld_top[bi] - bld_base[bi]) * KH_ - 10:
                                win = True
                        elif style == 8:
                            # garage doors
                            per = max(6, int(round(3.0 * kpx)))
                            if pu % per < per - 2 and pz < 5:
                                win = True
                                if pz % 2 == 0:
                                    lit = True
                        else:
                            ps = 7
                            per = max(4, int(round(2.7 * kpx)))
                            wwid = max(1, int(round(1.15 * kpx)))
                            rz = pz % ps
                            cu = pu % per
                            if 2 <= rz <= 4 and 1 <= cu <= wwid:
                                win = True
                                if rz == 4 and cu == 1:
                                    lit = True
                            elif style == 1 and 2 <= rz <= 4 and (cu == 0 or cu == wwid + 1):
                                # shutters on old houses
                                out[py, px] = tone_idx(RID_SHUTTER, 2 if lam > 0.3 else 1, rbase, rlen)
                                continue
                            elif style == 5 and pz < 7 and 1 <= rz <= 5 and cu != 0:
                                win = True  # shop fronts
                    if win:
                        wt = 1 if not shadow else 0
                        if lit:
                            wt = 3
                        elif style == 3 or style == 2 or style == 11 or style == 21 or style == 22 or style == 29:
                            wt = 2 + (1 if lam > 0.5 else 0) - (1 if shadow else 0)
                        elif style == 31 and wmode >= 1:
                            wt = 2 + wmode - 1 + (1 if lam > 0.5 else 0) - (1 if shadow else 0)
                        elif style == 12 or style == 16:
                            wt = 0
                        out[py, px] = tone_idx(wramp, wt, rbase, rlen)
                    else:
                        out[py, px] = tone_idx(ramp, t, rbase, rlen)
            elif tid < nT + nB + nS:
                k = tid - nT - nB
                kind = s_kind[k]
                grp[py, px] = 900000 + kind
                surf_out[py, px] = 0
                nx = s_n[k, 0]
                ny = s_n[k, 1]
                nz = s_n[k, 2]
                if abs(nz) > 0.7:
                    tf = 4.0
                else:
                    if nx * VIEW_A + ny * VIEW_B > 0:
                        nx = -nx
                        ny = -ny
                    tf = 2.4 + 2.4 * (nx * sun[0] + ny * sun[1])
                if shadow:
                    tf -= 1.6
                if kind == 0:
                    ramp = RID_ROCK
                elif kind == 1:
                    ramp = RID_WOOD
                    if abs(nz) > 0.7 and (int(math.floor((a + b) * 1.6)) % 2 == 0):
                        tf -= 1.0
                elif kind == 3 or kind == 4:
                    # parapets and piers: concrete, the parapet cap a little lighter
                    ramp = RID_CONC
                    if abs(nz) > 0.7:
                        tf = 4.4 - (1.6 if shadow else 0.0)
                elif abs(nz) <= 0.7:
                    ramp = RID_CONC                     # deck edge beam
                    tf -= 0.3
                else:
                    # deck top (2 road, 5 rail, 6 foot): the surface the survey paints there
                    gc = int((a - gr_a0) / gr_res)
                    grr = int((gr_b1 - b) / gr_res)
                    cls = -1
                    ang = 0.0
                    if 0 <= gc < gtop.shape[1] and 0 <= grr < gtop.shape[0]:
                        pid = gtop[grr, gc]
                        if pid >= 0:
                            cls = pcls[pid]
                            ang = pang[pid]
                    lam = nx * sun[0] + ny * sun[1] + nz * sun[2]
                    if lam < 0:
                        lam = 0.0
                    tf = 3.0 + 4.2 * (lam - sun[2])
                    if shadow:
                        tf -= 1.7
                    if kind == 5:
                        ramp = RID_BALLAST
                        if cls == 101:
                            ramp = ground_ramp[101]
                        elif cls == 100:
                            ca = math.cos(ang)
                            sa = math.sin(ang)
                            if (int(math.floor((a * ca + b * sa) / 0.62)) & 1) == 0:
                                ramp = ground_ramp[100]
                                tf += 0.6
                    elif kind == 2:
                        ramp = ground_ramp[1]
                        tf -= 0.2
                        if cls == 103:
                            ramp = ground_ramp[103]     # lane markings
                            tf += 1.2
                        elif cls == 2 or cls == 7 or cls == 0 or cls == 110:
                            ramp = ground_ramp[cls]
                            if (int(math.floor(a / 1.1)) + int(math.floor(b / 1.1))) % 7 == 0 and h32(gx, gy, 11) < 0.3:
                                tf -= 1.0
                    else:
                        ramp = RID_PAVE
                        if cls == 1 or cls == 5:
                            ramp = ground_ramp[1]
                        elif (int(math.floor(a / 1.1)) + int(math.floor(b / 1.1))) % 7 == 0 and h32(gx, gy, 11) < 0.3:
                            tf -= 1.0
                t = quant(tf, gx, gy, bayer)
                out[py, px] = tone_idx(ramp, t, rbase, rlen)
            else:
                # ------------------------------------------------ earth slab
                k = tid - nT - nB - nS
                grp[py, px] = 800000
                surf_out[py, px] = 0
                nx = l_n[k, 0]
                ny = l_n[k, 1]
                lam = nx * sun[0] + ny * sun[1]
                tf = 2.6 + 2.2 * lam
                # depth below the terrain top at this point
                top = dtm_top[k]
                below = top - h
                water = slab_water[k, 0] + slab_water[k, 1] * a + slab_water[k, 2] * b
                if water > 0 and below < water:
                    # lake water: the lit epilimnion fades into the dark hypolimnion below 60 m, with faint
                    # horizontal light bands in the top 12 m
                    lam_w = 1.6 * lam
                    if below < 60.0:
                        ramp = RID_WATER
                        tf = 3.2 - 3.6 * (below / 60.0) ** 0.7 + lam_w
                        if below < 12.0 and (int(math.floor(h * 0.9)) + int(math.floor((a + b) * 0.04))) % 5 == 0:
                            tf += 0.6
                    else:
                        ramp = RID_LAKEDEEP
                        tf = 4.2 - 4.0 * min((below - 60.0) / 140.0, 1.0) + 0.5 * lam_w
                    t = quant(tf, gx, gy, bayer)
                elif water > 1.0 and below < water + 0.4:
                    # the lake bed: a thin dark film of organic mud
                    ramp = RID_SOIL
                    t = quant(tf - 1.6, gx, gy, bayer)
                elif water > 1.0 and below < water + 16.0 + 4.0 * math.sin(a * 0.003 + b * 0.002):
                    # laminated lake silt (varves): fine grey bands following the bed
                    ramp = RID_SILT
                    bb = below - water
                    lam_v = int(math.floor(bb * 2.2 + 0.4 * math.sin(a * 0.02 + b * 0.015)))
                    t = quant(tf - 0.4 - 0.7 * (lam_v % 2) - bb / 30.0, gx, gy, bayer)
                elif water > 1.0:
                    # glacial till under the lake sediments
                    ramp = RID_CLAY
                    t = quant(tf - 1.2, gx, gy, bayer)
                    r = h32(int(math.floor((a + b) * 1.4)), int(math.floor(h * 1.4)), 12)
                    if r < 0.07:
                        t += 2
                    elif r < 0.13:
                        t -= 1
                elif below < 0.7:
                    ramp = RID_GARDEN
                    t = 1
                elif below < 3.2 + 0.8 * math.sin(a * 0.05 + b * 0.04):
                    # topsoil
                    ramp = RID_SOIL
                    t = quant(tf - 0.3, gx, gy, bayer)
                elif below < 12.0 + 6.0 * math.sin(a * 0.0021 + b * 0.0017) + 3.0 * math.sin(a * 0.011 - b * 0.009):
                    # moraine: clay with pebbles
                    ramp = RID_CLAY
                    t = quant(tf, gx, gy, bayer)
                    r = h32(int(math.floor((a + b) * 1.4)), int(math.floor(h * 1.4)), 12)
                    if r < 0.07:
                        t += 2
                    elif r < 0.13:
                        t -= 1
                else:
                    # Molasse bedrock in beds 8..20 m thick: nearly flat in the north, dipping SSE under
                    # the Rossberg and the Zugerberg (subalpine Molasse), where Nagelfluh conglomerate rules.
                    # Deeper rock is a little darker, so the section reads as going into the ground.
                    sub = min(max((9000.0 - b) / 6000.0, 0.0), 1.0)
                    dip = 0.04 + 0.36 * sub
                    q = h - dip * (b + 0.35 * a) + 2.0 * math.sin(a * 0.004 + b * 0.003)
                    qq = q / 13.0 + 0.3 * math.sin(q * 0.043)
                    band = int(math.floor(qq))
                    fq = qq - band
                    rb = h32(band, 77, 31)
                    pc = 0.12 + 0.48 * sub          # share of conglomerate beds
                    tf -= min(below, 900.0) / 600.0
                    if rb < pc:
                        ramp = RID_GRAVEL           # Nagelfluh: rounded pebbles in a sandy matrix
                        t = quant(tf - 0.9, gx, gy, bayer)
                        r = h32(int(math.floor((a + b) * 1.1)), int(math.floor(q * 1.1)), 13)
                        if r < 0.12:
                            t += 2
                        elif r < 0.24:
                            t -= 1
                    elif rb < pc + (1.0 - pc) * 0.5:
                        ramp = RID_SAND             # sandstone
                        t = quant(tf - 1.6, gx, gy, bayer)
                    else:
                        ramp = RID_CLAY             # marl
                        t = quant(tf - 0.5, gx, gy, bayer)
                    if fq < 0.035:
                        t -= 1                      # bedding plane
                out[py, px] = tone_idx(ramp, t, rbase, rlen)


@nb.njit(cache=True)
def outlines(out, grp, surf, zbuf, ibuf, nT, b_kind_full, nB, rbase, rlen, ink, bn):
    H, W = out.shape
    res = out.copy()
    for y in range(1, H - 1):
        for x in range(1, W - 1):
            g = grp[y, x]
            if g < 0:
                continue
            d = zbuf[y, x]
            edge = False
            for k in range(4):
                if k == 0:
                    yy, xx = y, x + 1
                elif k == 1:
                    yy, xx = y + 1, x
                elif k == 2:
                    yy, xx = y, x - 1
                else:
                    yy, xx = y - 1, x
                g2 = grp[yy, xx]
                if g2 < 0:
                    if g > 0:
                        edge = True
                    continue
                if g2 != g:
                    if g > 0 and zbuf[yy, xx] > d + 0.8:
                        edge = True
                elif g == 0:
                    if zbuf[yy, xx] > d + 9.0:
                        edge = True
            c = out[y, x]
            if c < 0:
                continue
            if edge:
                res[y, x] = ink
                continue
            tid = ibuf[y, x]
            if nT <= tid < nT + nB:
                k = tid - nT
                kind = b_kind_full[k]
                s = surf[y, x]
                up = ibuf[y - 1, x]
                # eave shadow: wall pixel directly below a roof pixel of the same building
                if kind != 0 and grp[y - 1, x] == g and nT <= up < nT + nB and b_kind_full[up - nT] == 0:
                    res[y, x] = max(c - 2, _ramp_floor(c, rbase, rlen))
                    continue
                # roof creases (one-sided, 1 px)
                if kind == 0:
                    s2 = surf[y, x + 1]
                    s3 = surf[y + 1, x]
                    crease = False
                    for (yy, xx, s4) in ((y, x + 1, s2), (y + 1, x, s3)):
                        if grp[yy, xx] == g and s4 != s and s4 > 0:
                            t2 = ibuf[yy, xx] - nT
                            if 0 <= t2 < nB:
                                dot = bn[k, 0] * bn[t2, 0] + bn[k, 1] * bn[t2, 1] + bn[k, 2] * bn[t2, 2]
                                if abs(dot) < 0.985:
                                    crease = True
                    if crease:
                        res[y, x] = max(c - 1, _ramp_floor(c, rbase, rlen))
                        continue
                    # flat-roof parapet highlight on the top edge
                # wall vertical corners
                if kind != 0:
                    s2 = surf[y, x + 1]
                    if grp[y, x + 1] == g and s2 != s and s2 > 0:
                        down2 = ibuf[y, x + 1]
                        if nT <= down2 < nT + nB and b_kind_full[down2 - nT] != 0:
                            res[y, x] = max(c - 1, _ramp_floor(c, rbase, rlen))
                            continue
                    # ground contact
                    if grp[y + 1, x] == 0:
                        res[y, x] = max(c - 2, _ramp_floor(c, rbase, rlen))
    return res


@nb.njit(cache=True)
def _ramp_floor(c, rbase, rlen):
    lo = 0
    for i in range(rbase.shape[0]):
        if rbase[i] <= c:
            lo = rbase[i]
    return lo


@nb.njit(cache=True)
def blit_trees(order, sx, sy, sd, spr_id, spr_off, spr_w, spr_h, spr_ax, spr_ay, spr_data, out, zbuf, KH_, shadow_flags, shade_shift):
    H, W = out.shape
    for oi in range(order.shape[0]):
        i = order[oi]
        sid = spr_id[i]
        w = spr_w[sid]
        hh = spr_h[sid]
        ax = spr_ax[sid]
        ay = spr_ay[sid]
        off = spr_off[sid]
        x0 = int(math.floor(sx[i])) - ax
        y0 = int(math.floor(sy[i])) - ay
        base_d = sd[i]
        if x0 + w < 0 or y0 + hh < 0 or x0 >= W or y0 >= H:
            continue
        for yy in range(hh):
            py = y0 + yy
            if py < 0 or py >= H:
                continue
            hm = (ay - yy) / KH_
            dpix = base_d - 0.5 * hm - 0.3
            for xx in range(w):
                px = x0 + xx
                if px < 0 or px >= W:
                    continue
                c = spr_data[off + yy * w + xx]
                if c == 0xFFFF:
                    continue
                if dpix < zbuf[py, px] + 0.6:
                    v = c
                    if shadow_flags[i]:
                        v = shade_shift[c]
                    out[py, px] = v


# ------------------------------------------------------------------ helpers
RID_WATER = RAMP_ID["water"]
RID_SHALLOW = RAMP_ID["shallow"]
RID_FOAM = RAMP_ID["foam"]
RID_SOLAR = RAMP_ID["r_solar"]
RID_RGLASS = RAMP_ID["r_glass"]
RID_WINDOW = RAMP_ID["window"]
RID_SHUTTER = RAMP_ID["shutter"]
RID_ROCK = RAMP_ID["rock"]
RID_WOOD = RAMP_ID["wood"]
RID_PLAZA = RAMP_ID["plaza"]
RID_RBROWN = RAMP_ID["r_brown"]
RID_RSLATE = RAMP_ID["r_slate"]
RID_OCHRE = RAMP_ID["w_ochre"]
RID_PAVE = RAMP_ID["pave"]
RID_SOIL = RAMP_ID["soil"]
RID_CLAY = RAMP_ID["clay"]
RID_LAKEDEEP = RAMP_ID["lakedeep"]
RID_SILT = RAMP_ID["silt"]
RID_GARDEN = RAMP_ID["garden"]
RID_BALLAST = RAMP_ID["ballast"]
RID_WHITE = RAMP_ID["white"]
RID_BLUE = RAMP_ID["blue"]
RID_CONC = RAMP_ID["w_conc"]
RID_STONE = RAMP_ID["w_stone"]
RID_SHUTW = RAMP_ID["w_shutw"]
RID_SHUTG = RAMP_ID["w_shutg"]
RID_PORANGE = RAMP_ID["p_orange"]
RID_PYELLOW = RAMP_ID["p_yellow"]
RID_WGLASS = RAMP_ID["w_glass"]
RID_WHITE_W = RAMP_ID["w_white"]
RID_FROST = RAMP_ID["w_frost"]
RID_MESH = RAMP_ID["w_mesh"]
RID_SIGN = RAMP_ID["sign"]
RID_GRAVEL = RAMP_ID["gravel"]
RID_SAND = RAMP_ID["sand"]
PAPER_IDX = PAPER
VIEW_A, VIEW_B = VIEW[0], VIEW[1]


ARENA_EGID = 190457708    # Bossard Arena: bronze expanded-metal skin, grey roof edge, glass band
UPTOWN_EGID = 190457711   # Uptown tower: bronze skin with window ribbons
GLASS_TOWERS = {190695249}  # Park Tower: glass curtain wall
FASCIA = {ARENA_EGID: (2.0, "w_conc")}  # roof-edge band (depth in m, ramp) where the roof overhangs the walls
FASCIA.update(sites.FASCIA)
# historic houses drawn from photographs: (style, wall ramp)
LANDMARK = {
    319798: (13, "w_cream"),   # Salesianum / St. Karlshof, Artherstrasse 53 + 55: baroque manor, white shutters
    319808: (14, "w_white"),   # Kapelle St. Karl Borromaeus: grey stone pilasters, oculi
    320079: (15, "w_white"),   # Villa Unterer Frauenstein, Artherstrasse 6: classicist, grey shutters, attic frieze
}
# hand-modelled parts. Kapelle St. Karl: the tower stands on the chapel's flat-roofed SE bay
# (swissBUILDINGS3D, top 423.5 m); swissSURFACE3D peaks at 432.8 m over it. White shaft, copper skirt,
# slate octagonal belfry, copper bell and spire, after photographs (Wikimedia Commons, Zug Borromaeuskapelle).
CHAPEL_TOWER = dict(c=(11344.85, 13230.2), ang=12.4, side=3.0, z0=423.3, z_shaft=427.4, z_belfry=428.4,
                    z_bell=430.9, z_spire=432.6, z_top=434.6)
# the small copper ridge lantern of the Salesianum (a 1.9 m bump over the ridge in swissSURFACE3D)
SALES_LANTERN = dict(c=(11357.3, 13215.0), z0=434.6)
# glasshouses in the Salesianum garden, measured on SWISSIMAGE: (a0, b0, a1, b1, spans), ridge along b
GLASSHOUSES = [(11367.0, 13255.5, 11372.6, 13319.0, 1), (11384.5, 13295.5, 11395.0, 13323.5, 2)]
# the Salesianum's tartan court (OSM way 429964617), lined for tennis
COURT = [(11336.0, 13289.2), (11362.1, 13290.3), (11363.3, 13259.4), (11337.3, 13258.3)]
# Coop City Zug, Bundesplatz 11 (EGID 321115; 1969, re-clad 2013). Drawn from the cadastral survey (ground floor
# and the outline of the floors above), swissSURFACE3D (roof heights) and photographs (Aepli Metallbau; KartaView
# 2021; Wikimedia Commons). In a frame along its long side (u to the ESE, v to the NNE, metres from c): a core of
# frosted white glass, 57.8 by 38.4 m, that comes down to the pavement only at its four corners; on each side a
# box of two sales floors, 4.3 to 14.1 m, that cantilevers 6.3 m (WNW, ESE) or 3.1 m (NNE, SSW) over a glazed
# shop front set back on the core line. Stainless steel mesh hangs in front of the glazing of three boxes; the
# ESE box over the main entrance is clear glass. On the core roof, behind a 1.1 m mesh parapet, a top floor of
# flats (to 17.4 m, glazed between white piers) is set back 3.1 m and opens on a planted courtyard. Vertical
# "coop city" lettering on the SSW face of the two southern corners.
COOP_EGID = 321115
COOP = dict(c=(11577.82, 15057.61), ang=-23.836, g=419.84, z0=417.5)
COOP_DZ = COOP["g"] - COOP["z0"]         # pavement above the foot of the core walls
COOP_CORE = (-28.9, 28.9, -19.2, 19.2)
COOP_BOXES = [((-35.26, -28.9, -13.9, 13.87), 20), ((28.9, 35.26, -13.84, 13.91), 21),
              ((-16.18, 16.14, 19.2, 22.31), 20), ((-16.17, 16.18, -22.31, -19.2), 20)]
COOP_ATTIC = (-25.8, 25.6, -16.2, 16.2)
COOP_COURT = [(-7.9, 7.5, -3.8, -0.85), (-10.6, 10.5, -0.85, 3.7)]     # T-shaped courtyard in the top floor
COOP_UNITS = [(-16.0, 14.0), (16.0, 14.0), (-16.0, -14.0), (16.0, -14.0)]
# "coop city" read upwards, letter tops to the left: rows bottom to top, columns left to right on screen
COOP_TEXT = np.array([[c == "X" for c in r] for r in (
    "XXX.", "X.X.", "....",                    # c
    "XXX.", "X.X.", "XXX.", "....",            # o
    "XXX.", "X.X.", "XXX.", "....",            # o
    "XXXX", "X.X.", "XXX.", "....", "....",    # p
    "XXX.", "X.X.", "....",                    # c
    "XXX.", "....",                            # i
    "X...", "XXX.", "X.X.", "....",            # t
    "XX..", ".XXX", "XX..")], np.bool_)        # y

# Ornithologischer Verein Zug on the Landsgemeindeplatz, after the cadastral survey (the Fasanerie's curb ring with
# 520.7 m² inside; the Neue Voliere's outline), swissBUILDINGS3D heights and photographs on the society's website.
# Fasanerie (1925): wire mesh on a green steel frame round the Fasanenhaus, 2.6 m to the eaves, the eaves bent in
# to a low mesh roof with radial bars; the house of red-painted boards under a red tiled hipped roof, with a spire
# and a weathervane. Neue Voliere (1987): a flat-roofed service block with a row of cages of black steel and mesh
# along each long side, and at each end of a row a pavilion with a pyramid roof.
FAS_EGID = 192000410
NV_EGID = 9033798
FAS_RING = [(11535.96, 14562.61), (11540.71, 14569.78), (11544.75, 14570.78), (11565.37, 14557.33),
            (11560.41, 14545.27), (11557.1, 14543.18), (11550.33, 14543.98), (11538.63, 14551.38),
            (11535.57, 14558.67)]
FAS = dict(curb=0.35, eave=2.6, bend=3.25, inset=1.0, apex=3.9, post=2.8)
NV = dict(o=(11578.92, 14612.75), u=(11596.34, 14611.3), L=17.48, D=12.2, core=(3.3, 8.9), core_h=4.2,
          cage_h=3.4, pav=3.4, pav_h=5.2, post=2.3)
LANDMARK[FAS_EGID] = (6, "w_brick")
# Regierungsgebäude (1869-73), Seestrasse 2: storey lines measured on photographs of the east front (Wikimedia
# Commons), as heights above the Postplatz (REG_G); swissBUILDINGS3D gives the massing, the risalits and the pediment
REG_EGID = 9033799
REG_G = 416.7
LANDMARK[REG_EGID] = (24, "w_stone")
# Hauptpost (Post und Telegraph, 1902), Postplatz: storey lines from photographs of the west front (Wikimedia
# Commons), above the pavement (POST_G); swissBUILDINGS3D gives the block, the mansard (as a set-back wall), the bow
# and the dome. POST_BOW: the bow lies west of a and within d of b0, in bays of width w.
POST_EGID = 11528165
POST_G = 418.93
POST_BOW = (11703.6, 14666.4, 4.8, 2.63)
POST_DOME = dict(c=(11705.3, 14666.4), z0=440.84)
LANDMARK[POST_EGID] = (25, "w_cream")
# Pfarrkirche St. Jakob, Cham (1783-96, Jakob Singer), after photographs (Wikimedia Commons) and the SWISSIMAGE
# orthophoto; swissBUILDINGS3D gives nave, tower (square shaft to 466.1 m, octagonal belfry, needle spire to 503 m).
# SJ_TOWER: the tower lies east of a and south of b; SJ_TZ: clock-stage foot, clock centre, belfry foot.
SJ_EGID = 502217663
SJ_G = 428.2
SJ_TOWER = (7390.0, 15868.2)
SJ_TZ = (459.5, 462.3, 466.1)
LANDMARK[SJ_EGID] = (26, "w_white")
# Kloster Frauenthal (Cistercian nuns; east and south wings 1696-98, church remodelled 1731-33), after photographs
# (Wikimedia Commons) and the SWISSIMAGE orthophoto: the white church under near-black brown tiles, a square red ridge
# turret where the east wing meets the church and a small lantern turret near its west gable; the convent wings white
# with green shutters under brown tiles, the dormers with red cheeks.
FR_CHURCH = 502217120
FR_CONVENT = 312994
# main ridge turret, scaled from photographs against the survey's square (3.0 m, turned -9.7 deg) and the
# swissSURFACE3D tip at 426.2: red flared skirt on the east wing's roof, red shaft with an arched belfry, a clock
# gable on each face, a red needle spire and a gilt cross
FR_TURRET = dict(c=(4650.35, 19642.33), th=math.atan2(-0.25, 1.47), skirt0=404.7, skirt1=407.4, belfry=410.9,
                 cornice=413.4, gable=415.1, needle=415.5, tip=426.2)
# west ridge turret on the church ridge (411.47): red base, white lantern, red bell cap and needle to 418.1
FR_WEST = dict(c=(4626.5, 19654.2), z0=411.0, lantern=412.3, cap=413.6, needle=414.7, tip=418.1)
LANDMARK[FR_CHURCH] = (7, "w_white")
LANDMARK[FR_CONVENT] = (1, "w_white")
LANDMARK[502217125] = (1, "w_white")
LANDMARK.update(sites.LANDMARK)
# roof colours set by hand: (ramp, lowest roof height); Zytturm's glazed tiles, the Fasanenhaus, the
# Regierungsgebäude's slate (not its terrace)
ROOF_RAMP = [(191781411, "blue", -1e9, 1e9), (FAS_EGID, "r_red", -1e9, 1e9), (REG_EGID, "r_slate", 425.0, 1e9),
             (REG_EGID, "plaza", -1e9, 425.0), (POST_EGID, "r_brown", 435.0, 1e9),
             (SJ_EGID, "r_slate", 465.0, 477.9), (SJ_EGID, "r_copper", 477.9, 1e9),
             (FR_CHURCH, "r_maroon", -1e9, 1e9), (FR_CONVENT, "r_brown", -1e9, 1e9), (502217125, "r_brown", -1e9, 1e9)]
ROOF_RAMP += sites.ROOF_RAMP


def _offset(R, d):
    """Mitred offset of a closed ring, outwards by d (inwards for d < 0); keeps the vertex count."""
    P = np.asarray(R, np.float64)
    n = len(P)
    area = 0.5 * sum(P[i, 0] * P[(i + 1) % n, 1] - P[(i + 1) % n, 0] * P[i, 1] for i in range(n))
    sgn = 1.0 if area > 0 else -1.0       # counter-clockwise: the outward normal is (dy, -dx)
    out = []
    for i in range(n):
        e0 = P[i] - P[i - 1]
        e1 = P[(i + 1) % n] - P[i]
        n0 = sgn * np.array([e0[1], -e0[0]]) / np.linalg.norm(e0)
        n1 = sgn * np.array([e1[1], -e1[0]]) / np.linalg.norm(e1)
        out.append(tuple(P[i] + d * (n0 + n1) / (1.0 + n0 @ n1)))
    return out


def _bar(p, q, w):
    """A flat strip of width w from p to q (3D points), for frame members on a roof or eave."""
    p, q = np.asarray(p, np.float64), np.asarray(q, np.float64)
    d = q[:2] - p[:2]
    ln = np.linalg.norm(d)
    if ln < 1e-6:
        return []
    s = np.array([-d[1], d[0]]) / ln * (w / 2)
    return [(0, [(p[0] - s[0], p[1] - s[1], p[2]), (p[0] + s[0], p[1] + s[1], p[2]),
                 (q[0] + s[0], q[1] + s[1], q[2]), (q[0] - s[0], q[1] - s[1], q[2])])]


def _post(c, e, w, z0, z1):
    """A square post of side w centred at c, sides along the unit plan direction e."""
    e = np.asarray(e, np.float64)
    f = np.array([-e[1], e[0]])
    h = w / 2
    sq = [tuple(np.asarray(c) + h * (su * e + sv * f)) for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    return _walls(sq, z0, z1) + [(0, [(*p, z1) for p in sq])]


def _ring(c, r, n, a0):
    return [(c[0] + r * math.cos(a0 + 2 * math.pi * i / n), c[1] + r * math.sin(a0 + 2 * math.pi * i / n))
            for i in range(n)]


def _walls(R, z0, z1):
    n = len(R)
    return [(1, [(*R[i], z0), (*R[(i + 1) % n], z0), (*R[(i + 1) % n], z1), (*R[i], z1)]) for i in range(n)]


def _band(Ra, za, Rb, zb):
    n = len(Ra)
    return [(0, [(*Ra[i], za), (*Ra[(i + 1) % n], za), (*Rb[(i + 1) % n], zb), (*Rb[i], zb)]) for i in range(n)]


def _cone(R, z, apex, zt):
    n = len(R)
    return [(0, [(*R[i], z), (*R[(i + 1) % n], z), (apex[0], apex[1], zt)]) for i in range(n)]


def _bell(c, rings, a0):
    """Octagonal bell roof through (radius, z) rings, closed by a point at the last z."""
    out = []
    for (ra, za), (rb, zb) in zip(rings[:-1], rings[1:]):
        out += _band(_ring(c, ra, 8, a0), za, _ring(c, rb, 8, a0), zb)
    return out


def _gable(a0, b0, a1, b1, z0, ze, zr):
    """A gabled box over [a0, a1] x [b0, b1], ridge along b."""
    am = 0.5 * (a0 + a1)
    return [(1, [(a0, b0, z0), (a0, b1, z0), (a0, b1, ze), (a0, b0, ze)]),
            (1, [(a1, b0, z0), (a1, b1, z0), (a1, b1, ze), (a1, b0, ze)]),
            (1, [(a0, b0, z0), (a1, b0, z0), (a1, b0, ze), (am, b0, zr), (a0, b0, ze)]),
            (1, [(a0, b1, z0), (a1, b1, z0), (a1, b1, ze), (am, b1, zr), (a0, b1, ze)]),
            (0, [(a0, b0, ze), (a0, b1, ze), (am, b1, zr), (am, b0, zr)]),
            (0, [(a1, b0, ze), (a1, b1, ze), (am, b1, zr), (am, b0, zr)])]


HALL_RE = re.compile(r"(eis|curling|turn|sport|reit|tennis|lager|werk|produktions)halle|hangar", re.I)
BARN_RE = re.compile(r"scheune|schüür|stall\b", re.I)


def wall_style(info):
    """style: 0 punched, 1 old punched+shutters, 2 office ribbon, 3 glass, 4 industrial,
    5 shop ground floor, 6 timber barn, 7 church, 8 garage, 9 residential tower to 2000,
    10 residential tower from 2001, 11 bronze tower with ribbons, 12 arena, 13 baroque manor,
    14 chapel with pilasters and oculi, 15 classicist villa; parts modelled here: 16 belfry,
    17 glasshouse, 18 plain render, 19 Coop City core (frosted glass, shop front, lettering),
    20 Coop City mesh box, 21 Coop City glass box, 22 Coop City top floor, 23 plain (aviaries and the
    parts of sites.py), 24 Regierungsgebäude, 25 Hauptpost, 26 St. Jakob Cham, 27 Ägeribad (timber slats over
    glazing), 28 painted colour fields with a niche (Katastrophenbucht), 29 white floor slabs, glass ribbons and
    ribbed metal panels (Residenz Rigiblick, Walchwil), 30 boards over a white plinth, a band of small windows
    under the eaves (Fischbrutanlage Walchwil), 31 parametric grid (sites.GRID: bays, floors, windows, bands)."""
    egid = info["egid"]
    if egid in LANDMARK:
        return LANDMARK[egid][0]
    if egid == ARENA_EGID:
        return 12
    if egid == UPTOWN_EGID:
        return 11
    if egid in GLASS_TOWERS:
        return 3
    k = info["gklas"]
    art = info["art"]
    era = info["gbaup"]
    if art == "Hochkamin":
        return 23
    if art in ("Sakrales Gebaeude", "Kapelle", "Sakraler Turm") or k == 1272:
        return 7
    # swissBUILDINGS3D tags some 20 m halls "Hochhaus"; a tower here is 25 m or more
    if art == "Hochhaus" and info["h"] >= 25:
        if 1110 <= k <= 1130 or (k == 0 and info["gastw"] > 0):
            return 10 if era >= 8020 else 9
        if k in (1251, 1252, 1242):
            return 2
        return 3 if era >= 8019 or era == 0 else 2
    if k in (1271, 1276, 1278) or BARN_RE.search(info["name"] or ""):
        return 6
    if k in (0, 1265, 1274, 1278) and HALL_RE.search(info["name"] or ""):
        return 4
    if k == 1242:
        return 8
    if k in (1251, 1252, 1265):
        return 4
    if k in (1220, 1263, 1264, 1211, 1241):
        # schools, institutes and offices built before 1919: punched windows, not ribbons
        if era and era <= 8012:
            return 0
        return 3 if era >= 8020 else 2
    if k == 1230:
        return 5
    if era and era <= 8012:
        return 1
    return 0


WALLS_OLD = ["w_cream", "w_ochre", "w_salmon", "w_white", "w_green", "w_cream", "w_white"]
WALLS_MID = ["w_white", "w_cream", "w_grey", "w_salmon", "w_ochre", "w_white", "w_white"]
WALLS_NEW = ["w_white", "w_grey", "w_conc", "w_white", "w_wood", "w_cream"]
WALLS_OFFICE = ["w_conc", "w_grey", "w_blue", "w_white"]
WALLS_IND = ["w_grey", "w_conc", "w_blue", "w_grey"]
WALLS_TOWER_OLD = ["w_conc", "w_white", "w_cream", "w_grey", "w_white"]
WALLS_TOWER_NEW = ["w_white", "w_grey", "w_conc", "w_white", "w_cream"]


GRID_N = 26


def grid_row(g):
    """sites.GRID entry (a dict) as the kernel's GRID_N parameters, ramps by id (-1: the facade's own ramp).
    Keys: bay, win (window width), floor (height), sill, wh (window height), ground (glazed ground floor height),
    band (slab band at the foot of each floor) and band_ramp, pier_ramp, mode (0 dark windows, 1 reflective
    glass, 2 glass with closed panels or blinds: closed ramp, closed_frac, 3 a checker of glass and closed ramps
    without windows), stagger (fraction of a bay, every
    other floor), top (band under the roof edge) with top_ramp and top_glass, arch (round heads on the top floor),
    glass (window ramp); z0 (ground line above the solid's base), shutter (ramp), sign_z, sign_h and sign (a sign
    band: height above ground, size, ramp), ground_ramp (ground storey and plinth), timber (half-timbering), win_share (window width as a share
    of the face's bay; overrides win when > 0, since the kernel fits a whole number of bays to each face)."""
    rid = lambda n: float(RAMP_ID[n]) if n else -1.0
    return np.array([g["bay"], g["win"], g["floor"], g.get("sill", 0.0), g.get("wh", g["floor"]), g.get("ground", 0.0),
                     g.get("band", 0.0), rid(g.get("band_ramp")), rid(g.get("pier_ramp")), g.get("mode", 0),
                     g.get("stagger", 0.0), g.get("top", 0.0), rid(g.get("top_ramp")), 1.0 if g.get("top_glass") else 0.0,
                     1.0 if g.get("arch") else 0.0, rid(g.get("glass")), rid(g.get("closed")), g.get("closed_frac", 0.42),
                     g.get("z0", 0.0), rid(g.get("shutter")), g.get("sign_z", 0.0), g.get("sign_h", 0.0),
                     rid(g.get("ground_ramp")), rid(g.get("sign")), 1.0 if g.get("timber") else 0.0,
                     g.get("win_share", 0.0)],
                    np.float64)


def wall_ramp(info, style, i):
    rng = (info["egid"] or i) * 2654435761 % 4294967296
    if info["egid"] in LANDMARK:
        return RAMP_ID[LANDMARK[info["egid"]][1]]
    if info["egid"] in sites.WALL_RAMP:
        return RAMP_ID[sites.WALL_RAMP[info["egid"]]]
    if info["art"] == "Hochkamin":
        return RAMP_ID["w_conc"]
    if style in (6, 11, 12):
        return RAMP_ID["w_wood"]   # timber; also the dark bronze of the arena and Uptown
    if style == 7:
        return RAMP_ID["w_white"]
    if style == 3:
        return RAMP_ID["w_glass"]
    if style in (2,):
        lst = WALLS_OFFICE
    elif style in (4, 8):
        lst = WALLS_IND
    elif style == 1:
        lst = WALLS_OLD
    elif style == 9:
        lst = WALLS_TOWER_OLD
    elif style == 10:
        lst = WALLS_TOWER_NEW
    elif info["gbaup"] >= 8020:
        lst = WALLS_NEW
    else:
        lst = WALLS_MID
    return RAMP_ID[lst[rng % len(lst)]]


@nb.njit(cache=True)
def _wall_bins(U, Z, grp, g_u0, g_off, bintop):
    """For each 1 m bin along a facade, the highest wall edge above it."""
    for t in range(U.shape[0]):
        g = grp[t]
        if g < 0:
            continue
        u0 = min(U[t, 0], U[t, 1], U[t, 2])
        u1 = max(U[t, 0], U[t, 1], U[t, 2])
        ja = int(math.floor(u0 - g_u0[g] + 0.01))
        jb = int(math.ceil(u1 - g_u0[g] - 0.01))
        for j in range(ja, jb):
            uc = min(max(g_u0[g] + j + 0.5, u0), u1)
            zt = -1e9
            for e in range(3):
                i0 = e
                i1 = (e + 1) % 3
                ua = U[t, i0]
                ub = U[t, i1]
                if min(ua, ub) - 1e-6 <= uc <= max(ua, ub) + 1e-6:
                    if abs(ub - ua) < 1e-6:
                        z = max(Z[t, i0], Z[t, i1])
                    else:
                        z = Z[t, i0] + (uc - ua) / (ub - ua) * (Z[t, i1] - Z[t, i0])
                    if z > zt:
                        zt = z
            k = g_off[g] + j
            if zt > bintop[k]:
                bintop[k] = zt


def wall_tops(bv, bt, b_kind, b_bld, b_n):
    """Top of the facade per 1 m along each wall: facades are groups of wall triangles of one
    building with the same direction (5 deg) and line (1 m). Returns per triangle the group's
    u origin, bin offset and bin count, and the bin tops; u = a * ny - b * nx on the
    un-flipped unit normal."""
    wall = b_kind == 1
    n = b_n
    hl = np.sqrt(n[:, 0] ** 2 + n[:, 1] ** 2) + 1e-9
    tx, ty = n[:, 1] / hl, -n[:, 0] / hl
    p = bv[bt]
    U = p[:, :, 0] * tx[:, None] + p[:, :, 1] * ty[:, None]
    Z = p[:, :, 2]
    c = p.mean(1)
    off = (c[:, 0] * n[:, 0] + c[:, 1] * n[:, 1]) / hl
    ang = np.round(np.arctan2(n[:, 1], n[:, 0]) / (np.pi / 36)).astype(np.int64) % 72
    key = np.stack([b_bld.astype(np.int64), ang, np.round(off).astype(np.int64)], 1)
    grp = np.full(len(bt), -1, np.int64)
    wi = np.nonzero(wall)[0]
    _, inv = np.unique(key[wi], axis=0, return_inverse=True)
    inv = inv.ravel()
    grp[wi] = inv
    ng = inv.max() + 1
    umin = np.full(ng, 1e18)
    umax = np.full(ng, -1e18)
    np.minimum.at(umin, inv, U[wi].min(1))
    np.maximum.at(umax, inv, U[wi].max(1))
    g_u0 = np.floor(umin)
    g_n = (np.floor(umax - g_u0) + 1).astype(np.int64)
    g_off = np.concatenate([[0], np.cumsum(g_n)[:-1]]).astype(np.int64)
    bintop = np.full(int(g_n.sum()), -1e9)
    _wall_bins(U, Z, grp, g_u0, g_off, bintop)
    t_u0 = np.where(grp >= 0, g_u0[np.maximum(grp, 0)], 0.0)
    t_off = np.where(grp >= 0, g_off[np.maximum(grp, 0)], 0).astype(np.int64)
    t_n = np.where(grp >= 0, g_n[np.maximum(grp, 0)], 0).astype(np.int64)
    t_ua = np.where(grp >= 0, umin[np.maximum(grp, 0)], 0.0)
    t_ub = np.where(grp >= 0, umax[np.maximum(grp, 0)], 0.0)
    return t_u0, t_off, t_n, bintop, t_ua, t_ub


class World:
    def __init__(self):
        t0 = time.time()
        self.dtm = np.array(open_mm("dtm2"))
        self.mask = np.fromfile(WORK / "mask2.u8", np.uint8).reshape(self.dtm.shape)
        H2, W2 = self.dtm.shape
        self.crop = np.fromfile(WORK / "crop2.u8", np.uint8).reshape(H2, W2)
        # surveyed lake depth, 4 m grid (decimetres)
        self.lk = np.zeros((1, 1), np.uint16)
        self.lk_r0 = self.lk_c0 = 0
        if (WORK / "lakedepth4.npz").exists():
            L = np.load(WORK / "lakedepth4.npz")
            self.lk, self.lk_r0, self.lk_c0 = L["d"], int(L["r0"]), int(L["c0"])
        # buildings
        d = np.load(WORK / "bldg.npz")
        self.bv = d["verts"].astype(np.float64)
        self.bt = d["tris"]
        self.b_kind = d["tri_k"]
        self.b_bld = d["tri_b"]
        self.b_surf = d["tri_s"]
        self.b_n = d["tri_n"].astype(np.float64)
        info = json.loads(str(d["info"]))
        # survey buildings without an EGID that sites.py styles: a stand-in EGID by plan centre
        bc = 0.5 * (d["bmin"][:, :2] + d["bmax"][:, :2]) + [E0, N0]
        for key, (E, N) in sites.NO_EGID.items():
            for i in np.nonzero(np.hypot(bc[:, 0] - E, bc[:, 1] - N) < 3.0)[0]:
                if info[i]["egid"] == 0:
                    info[i]["egid"] = key
        self.info = info
        nb_ = len(info)
        self.bld_style = np.array([wall_style(b) for b in info], np.int32)
        self.bld_wall = np.array([wall_ramp(b, self.bld_style[i], i) for i, b in enumerate(info)], np.int32)
        self.bld_grid = np.zeros((nb_, GRID_N), np.float64)
        for i, b in enumerate(info):
            if b["egid"] in sites.GRID:
                self.bld_grid[i] = grid_row(sites.GRID[b["egid"]])
        self.apply_g3dt(d)
        self.bmin = d["bmin"].astype(np.float64)
        self.bmax = d["bmax"].astype(np.float64)
        surf_ramp = np.load(WORK / "surf_ramp.npy").astype(np.int32)
        plane = np.load(WORK / "tri_plane.npy").astype(np.int32)
        self.surf_ramp = np.full(plane.max() + 1, RAMP_ID["r_slate"], np.int32)
        self.surf_ramp[plane] = surf_ramp[self.b_surf]
        self.b_surf = plane
        pvf = WORK / "pv1.bits"
        H1, W1 = open_mm("img1").shape[:2]
        self.pv = (np.fromfile(pvf, np.uint8).reshape(H1, -1) if pvf.exists()
                   else np.zeros((1, 1), np.uint8))
        # landmarks: Zytturm's blue-and-white glazed tile roof (EGID 191781411)
        egids = np.array([b["egid"] for b in info])
        roofs = [(np.nonzero(egids == egid)[0], ramp, zmin, zmax) for egid, ramp, zmin, zmax in ROOF_RAMP]
        roofs += [([bi], ramp, zmin, zmax) for bi, ramp, zmin, zmax in self.g3dt_roof]   # by building index
        for bis, ramp, zmin, zmax in roofs:
            for bi in bis:
                rt = np.nonzero((self.b_bld == bi) & (self.b_kind == 0))[0]
                zt = self.bv[self.bt[rt]][:, :, 2].mean(1)
                rt = rt[(zt > zmin) & (zt <= zmax)]
                self.surf_ramp[plane[rt]] = RAMP_ID[ramp]
        # the house walls that reach down into the road galleries of the Zugerstrasse, Walchwil
        galleries.clip_walls(self.bv, self.bt, self.b_kind, self.b_bld, info)
        # the arena's roof overhangs its walls; its light grey edge band hangs from the roof outline
        bands = []
        for egid, (depth, ramp, *sty) in FASCIA.items():
            for bi in np.nonzero(egids == egid)[0]:
                if egid in sites.FASCIA:
                    bands.append((self.add_fascia(bi, depth, ramp, as_part=True), ramp, sty[0] if sty else 6))
                else:
                    self.add_fascia(bi, depth, ramp)
        self.mesh_bld, self.noink_bld = [], []
        for faces, ramp, sty in bands:     # timber top storeys (style 6: vertical boards), roof slab edges
            if faces:
                self.add_part(faces, sty, ramp, "r_brown")
        self.add_landmark_parts()
        # motorway sign gantries, announcement boards and exit signs (motorway.py)
        f = WORK / "signs.pkl"
        if f.exists():
            for faces, wall, roof, mesh in pickle.load(open(f, "rb")):
                self.add_part(faces, 18, wall, roof, mesh=mesh, noink=True)
        # survey parts that sites.py rebuilds: the platform canopies of Bahnhof Zug (roof, fascia, columns)
        nb0 = len(info)
        drop, roofs = sites.replaced(self.bv, self.bt, self.b_kind, self.b_bld, info, self.bmin[:nb0], self.bmax[:nb0])
        for faces, style, wall, roof, mesh, noink in sites.canopies(roofs, self.ground_z):
            self.add_part(faces, style, wall, roof, mesh=mesh, noink=noink)
        drop = np.concatenate([drop, np.zeros(len(self.bt) - len(drop), bool)])
        # drop ground surfaces (never visible from above)
        keep = (self.b_kind != 2) & ~drop
        self.bt, self.b_kind, self.b_bld, self.b_surf, self.b_n = (self.bt[keep], self.b_kind[keep], self.b_bld[keep],
                                                                   self.b_surf[keep], self.b_n[keep])
        # facade top per metre along each wall, so roof-edge bands follow multi-level roofs
        self.w_u0, self.w_off, self.w_n, self.w_top, self.w_ua, self.w_ub = wall_tops(self.bv, self.bt, self.b_kind,
                                                                                         self.b_bld, self.b_n)
        tri_c = self.bv[self.bt].mean(1)
        self.b_u = tri_c[:, 0] + tri_c[:, 1]
        self.b_v = tri_c[:, 0] - tri_c[:, 1]
        # structures
        s = np.load(WORK / "struct.npz")
        self.sv = s["verts"].astype(np.float64)
        self.st = s["tris"]
        # render kinds: 0 wall, 1 jetty, 2 road deck, 3 parapet, 4 pier, 5 rail deck, 6 foot deck
        self.s_kind = s["kind"].copy()
        if "sub" in s:
            self.s_kind[(self.s_kind == 2) & (s["sub"] == 1)] = 5
            self.s_kind[(self.s_kind == 2) & (s["sub"] == 2)] = 6
        self.s_n = s["n"].astype(np.float64)
        sc = self.sv[self.st].mean(1)
        self.s_u = sc[:, 0] + sc[:, 1]
        self.s_v = sc[:, 0] - sc[:, 1]
        # trees
        t = np.load(WORK / "trees.npz")
        self.ta, self.tb, self.tz, self.th, self.tr, self.tk = (t["a"].astype(np.float64), t["b"].astype(np.float64),
                                                                t["z"].astype(np.float64), t["h"], t["r"], t["kind"])
        self.t_u = self.ta + self.tb
        self.t_v = self.ta - self.tb
        # land cover
        L = pickle.load(open(WORK / "land.pkl", "rb"))
        self.lpoly = [shapely.from_wkb(w) for w in L["wkb"]]
        self.lcls = L["cls"].astype(np.int32)
        self.lang = L["ang"].astype(np.float64)
        self.add_landmark_ground()
        self.ltree = shapely.STRtree(self.lpoly)
        # deck tops and the terrain under raised decks (prep.deck_surfaces): own rasters, same class table
        self.xtree = {}
        for name in ("decktop", "under"):
            f = WORK / f"{name}.pkl"
            if not f.exists():
                continue
            X = pickle.load(open(f, "rb"))
            base = len(self.lpoly)
            self.lpoly += [shapely.from_wkb(w) for w in X["wkb"]]
            self.lcls = np.append(self.lcls, X["cls"]).astype(np.int32)
            self.lang = np.append(self.lang, X["ang"]).astype(np.float64)
            self.xtree[name] = (shapely.STRtree(self.lpoly[base:]), base)
        # motorway lane markings (motorway.py): white lines on the asphalt of the ground and of decks
        f = WORK / "marks.pkl"
        if f.exists():
            M = pickle.load(open(f, "rb"))
            for name, key in (("markg", "ground"), ("markd", "deck")):
                G = [shapely.from_wkb(w) for w in M[key]]
                if not G:
                    continue
                base = len(self.lpoly)
                self.lpoly += G
                self.lcls = np.append(self.lcls, np.full(len(G), 103)).astype(np.int32)
                self.lang = np.append(self.lang, np.zeros(len(G))).astype(np.float64)
                self.xtree[name] = (shapely.STRtree(G), base)
        # coarse height for visibility culling (32 m)
        c = 16
        Hc, Wc = H2 // c, W2 // c
        blk = self.dtm[:Hc * c, :Wc * c].reshape(Hc, c, Wc, c)
        self.cmax = blk.max((1, 3)) + 60
        self.cmin = np.where(blk > 0, blk, 9999).min((1, 3))
        mb = self.mask[:Hc * c, :Wc * c].reshape(Hc, c, Wc, c)
        cmask = mb.max((1, 3))
        self.cmask = cmask
        # cells on the canton edge carry the earth cross-section down to the datum
        edge = (cmask > 0) & (mb.min((1, 3)) == 0)
        edge = ndi.binary_dilation(edge, np.ones((3, 3), bool)) & (cmask > 0)
        self.cmin = np.where(edge, np.minimum(self.cmin, DATUM - 5.0), self.cmin)
        # where the border cuts a lake the section reaches the swissBATHY3D bed, up to 198 m down
        self.bed_key = np.zeros(0, np.int64)
        self.bed_z = np.zeros(0, np.float32)
        if (WORK / "lakebed.npz").exists():
            L = np.load(WORK / "lakebed.npz")
            self.bed_key, self.bed_z = L["key"], L["z"]
            br, bc = self.bed_key // W2 // c, self.bed_key % W2 // c
            okc = (br < Hc) & (bc < Wc)
            deep = np.full((Hc, Wc), 9999.0)
            np.minimum.at(deep, (br[okc], bc[okc]), self.bed_z[okc] - 30.0)
            self.cmin = np.minimum(self.cmin, deep)
        cy, cx = np.mgrid[0:Hc, 0:Wc]
        cE = GX0 + (cx + 0.5) * c * 2
        cN = GY0 - (cy + 0.5) * c * 2
        self.ca = (cE - E0).ravel()
        self.cb = (cN - N0).ravel()
        self.cmax = self.cmax.ravel()
        self.cmin = self.cmin.ravel()
        self.cmask = self.cmask.ravel()
        self.shade_shift = np.arange(1024, dtype=np.uint16)
        for name in ("decid", "conifer", "fruit", "trunk"):
            b0, n = BASE[name], LEN[name]
            for i in range(n):
                self.shade_shift[b0 + i] = b0 + max(0, i - 2)
        self.ink = BASE["ink"]
        print(f"world loaded in {time.time() - t0:.1f}s", flush=True)

    # ------------------------------------------------------------------
    def region(self, X0, Y0, w, h):
        """Ground (u, v) range of everything that can project into the rect."""
        Xa, Xb = X0 - M, X0 + w + M
        Ya, Yb = Y0 - M, Y0 + h + M
        va, vb = Xa / S, Xb / S
        cv = self.ca - self.cb
        cu = self.ca + self.cb
        pad = 32 * 1.5
        sel = (cv >= va - pad) & (cv <= vb + pad) & (self.cmask > 0)
        if not sel.any():
            return None
        y_hi = -S / 2 * cu[sel] - KH * self.cmin[sel]       # lowest point on screen (largest y)
        y_lo = -S / 2 * cu[sel] - KH * self.cmax[sel]
        vis = (y_hi >= Ya - 40) & (y_lo <= Yb + 40)
        if not vis.any():
            return None
        ua, ub = cu[sel][vis].min() - 50, cu[sel][vis].max() + 50
        return va, vb, ua, ub

    def ground_z(self, a, b):
        c = int((a + E0 - GX0) / 2)
        r = int((GY0 - (b + N0)) / 2)
        return float(self.dtm[r, c])

    def apply_g3dt(self, d):
        """Measured facades (pipeline/facades_g3dt.json, from the Google 3D Tiles pass), with ZUG_G3DT=1 only.
        Records are keyed by building key (EGID, or b<E>_<N> for a solid without one); a usable record sets the
        solid's facade style 31 and its grid row when it has a grid, and its wall ramp; a record may also set the
        style itself ("style") and roof colours by height ("roof": [ramp, z min, z max], null for open ends, mean
        triangle height as in ROOF_RAMP). Hand-made facades are skipped."""
        f = Path(__file__).resolve().parent / "facades_g3dt.json"
        self.g3dt_roof = []
        if os.environ.get("ZUG_G3DT") != "1" or not f.exists():
            return
        recs = {r["bkey"]: r for r in json.loads(f.read_text())["records"] if r.get("usable")}
        c = 0.5 * (d["bmin"][:, :2] + d["bmax"][:, :2]) + [E0, N0]
        hand = set(LANDMARK) | set(sites.LANDMARK) | set(sites.GRID) | set(sites.WALL_RAMP) | set(sites.FASCIA) | set(FASCIA)
        hand |= {ARENA_EGID, UPTOWN_EGID} | GLASS_TOWERS     # bespoke styles in facade_style()
        n = 0
        for i, b in enumerate(self.info):
            e = b["egid"]
            k = str(e) if e and e < 900000000 else f"b{int(round(c[i, 0]))}_{int(round(c[i, 1]))}"
            r = recs.get(k)
            if r is None or e in hand or e >= 900000000:
                continue
            if r.get("grid"):
                self.bld_style[i] = 31
                self.bld_grid[i] = grid_row(r["grid"])
            if r.get("ramp"):
                self.bld_wall[i] = RAMP_ID[r["ramp"]]
            if r.get("style") is not None:
                self.bld_style[i] = int(r["style"])
            for ramp, z0, z1 in r.get("roof") or ():
                self.g3dt_roof.append((i, ramp, -1e9 if z0 is None else z0, 1e9 if z1 is None else z1))
            n += 1
        print("facades_g3dt:", n, "buildings", flush=True)

    def add_part(self, faces, style, wall, roof, mesh=False, noink=False, grid=None):
        """Append a hand-modelled part as its own pseudo-building: faces are (kind, planar polygon in local
        a, b and absolute z); kind 0 roof (lit from above), 1 wall. A mesh part is drawn as a see-through
        lattice and casts no shadow; mesh and noink parts get no outline. Returns the new building index."""
        bi = len(self.bld_style)
        if mesh:
            self.mesh_bld.append(bi)
        if mesh or noink:
            self.noink_bld.append(bi)
        allp = np.concatenate([np.asarray(p, np.float64) for _, p in faces])
        cen = allp.mean(0)
        self.bld_style = np.append(self.bld_style, style).astype(np.int32)
        self.bld_wall = np.append(self.bld_wall, RAMP_ID[wall]).astype(np.int32)
        self.bld_grid = np.vstack([self.bld_grid, grid_row(grid) if grid else np.zeros(GRID_N)])
        self.bmin = np.vstack([self.bmin, allp.min(0)])
        self.bmax = np.vstack([self.bmax, allp.max(0)])
        verts, tris, kinds, surfs, nrm = [], [], [], [], []
        nv = len(self.bv)
        for kind, P in faces:
            P = np.asarray(P, np.float64)
            n = np.zeros(3)
            for i in range(len(P)):     # Newell normal
                q, r_ = P[i], P[(i + 1) % len(P)]
                n += [(q[1] - r_[1]) * (q[2] + r_[2]), (q[2] - r_[2]) * (q[0] + r_[0]), (q[0] - r_[0]) * (q[1] + r_[1])]
            ln = np.linalg.norm(n)
            if ln < 1e-9:
                continue
            n /= ln
            if kind == 0 and n[2] < 0:
                n = -n
            if kind == 1:
                n[2] = 0.0
                n /= np.linalg.norm(n) + 1e-12
                c = P.mean(0)
                if (c[0] - cen[0]) * n[0] + (c[1] - cen[1]) * n[1] < 0:
                    n = -n
            pid = len(self.surf_ramp)
            self.surf_ramp = np.append(self.surf_ramp, RAMP_ID[roof]).astype(np.int32)
            b0 = nv + len(verts)
            verts += list(P)
            for i in range(1, len(P) - 1):
                tris.append([b0, b0 + i, b0 + i + 1])
                kinds.append(kind)
                surfs.append(pid)
                nrm.append(n)
        m = len(tris)
        self.bv = np.concatenate([self.bv, np.array(verts)])
        self.bt = np.concatenate([self.bt, np.array(tris, self.bt.dtype)])
        self.b_kind = np.concatenate([self.b_kind, np.array(kinds, self.b_kind.dtype)])
        self.b_bld = np.concatenate([self.b_bld, np.full(m, bi, self.b_bld.dtype)])
        self.b_surf = np.concatenate([self.b_surf, np.array(surfs, self.b_surf.dtype)])
        self.b_n = np.concatenate([self.b_n, np.array(nrm)])
        return bi

    def add_landmark_parts(self):
        # Kapelle St. Karl: shaft and copper skirt, belfry, bell and spire
        T = CHAPEL_TOWER
        c, th = T["c"], math.radians(T["ang"])
        sq = _ring(c, T["side"] / math.sqrt(2), 4, th + math.pi / 4)
        skirt0 = _ring(c, (T["side"] + 0.5) / math.sqrt(2), 4, th + math.pi / 4)
        skirt1 = _ring(c, 2.0 / math.sqrt(2), 4, th + math.pi / 4)
        self.add_part(_walls(sq, T["z0"], T["z_shaft"]) + _band(skirt0, T["z_shaft"] - 0.1, skirt1, T["z_belfry"] + 0.1),
                      18, "w_white", "r_copper")
        a8 = th + math.pi / 8
        oct_ = _ring(c, 1.1 / math.cos(math.pi / 8), 8, a8)
        bell = _bell(c, [(1.35, T["z_bell"]), (1.1, T["z_bell"] + 0.55), (0.6, T["z_bell"] + 1.2),
                         (0.16, T["z_spire"])], a8)
        spire = _cone(_ring(c, 0.12, 8, a8), T["z_spire"], c, T["z_top"])
        self.add_part(_walls(oct_, T["z_belfry"], T["z_bell"]) + bell + spire, 16, "r_slate", "r_copper")
        # Salesianum ridge lantern
        L = SALES_LANTERN
        c, z = L["c"], L["z0"]
        self.add_part(_walls(_ring(c, 0.65, 8, 0.0), z, z + 1.3)
                      + _bell(c, [(0.8, z + 1.3), (0.6, z + 1.7), (0.3, z + 2.15), (0.1, z + 2.4)], 0.0)
                      + _cone(_ring(c, 0.07, 8, 0.0), z + 2.4, c, z + 3.2), 18, "w_white", "r_copper")
        # glasshouses
        for a0, b0, a1, b1, spans in GLASSHOUSES:
            zg = max(self.ground_z(a, b) for a in (a0, a1) for b in (b0, b1))
            zl = min(self.ground_z(a, b) for a in (a0, a1) for b in (b0, b1)) - 0.2
            w = (a1 - a0) / spans
            faces = []
            for k in range(spans):
                faces += _gable(a0 + k * w, b0, a0 + (k + 1) * w, b1, zl, zg + 2.3, zg + 3.4)
            self.add_part(faces, 17, "w_white", "r_white")
        self.add_coop()
        self.add_aviaries()
        self.add_post_dome()
        self.add_frauenthal()
        for faces, style, wall, roof, mesh, noink, *grid in sites.parts(self.ground_z):
            self.add_part(faces, style, wall, roof, mesh=mesh, noink=noink, grid=grid[0] if grid else None)

    def add_dormers(self, bi, spacing=3.6, w=1.3, wall="w_white", roof="r_brown"):
        """Small gabled dormers along the eaves of every long, steep roof plane of building bi: front wall 1.2 m
        tall set 1.2 m up the slope, glazed, under a little gable roof."""
        rt = np.nonzero((self.b_bld == bi) & (self.b_kind == 0))[0]
        body, panes = [], []
        for sid in np.unique(self.b_surf[rt]):
            m = rt[self.b_surf[rt] == sid]
            n = self.b_n[m].mean(0)
            hn = math.hypot(n[0], n[1])
            if not (0.5 < n[2] < 0.9):
                continue
            dd = np.array([n[0], n[1]]) / hn                  # downslope, outwards
            e = np.array([-dd[1], dd[0]])
            tan = hn / n[2]
            P = self.bv[self.bt[m]].reshape(-1, 3)
            zmin = P[:, 2].min()
            if P[:, 2].max() - zmin < 3.0:
                continue
            ev = P[P[:, 2] < zmin + 0.2]
            te = float((ev[:, :2] @ dd).mean())
            poly = shapely.union_all([shapely.Polygon(t[:, :2]) for t in self.bv[self.bt[m]]]).buffer(-0.7)
            se = P[:, :2] @ e
            s0, s1 = se.min(), se.max()
            if s1 - s0 < 6.0:
                continue
            k = int((s1 - s0 - 3.0) / spacing)
            for j in range(k + 1):
                sc = 0.5 * (s0 + s1) + (j - 0.5 * k) * spacing

                def Q(u, sv, z):        # u: metres up the slope from the eave line, sv: along the eave
                    xy = (te - u) * dd + sv * e
                    return (float(xy[0]), float(xy[1]), float(z))

                uf = 1.2
                zf0 = zmin + uf * tan
                zf1 = zf0 + 1.2
                zr = zf1 + 0.6
                us = (zf1 - zmin) / tan
                ur = (zr - zmin) / tan
                foot = shapely.Polygon([Q(uf, sc - w / 2, 0)[:2], Q(uf, sc + w / 2, 0)[:2],
                                        Q(ur, sc + w / 2, 0)[:2], Q(ur, sc - w / 2, 0)[:2]])
                if not poly.contains(foot):
                    continue
                a, b_ = sc - w / 2, sc + w / 2
                body += [(1, [Q(uf, a, zf0), Q(uf, b_, zf0), Q(uf, b_, zf1), Q(uf, sc, zr), Q(uf, a, zf1)]),
                         (1, [Q(uf, a, zf0), Q(uf, a, zf1), Q(us, a, zf1)]),
                         (1, [Q(uf, b_, zf0), Q(us, b_, zf1), Q(uf, b_, zf1)]),
                         (0, [Q(uf - 0.15, a - 0.15, zf1 - 0.1), Q(uf - 0.15, sc, zr), Q(ur, sc, zr), Q(us, a - 0.15, zf1 - 0.1)]),
                         (0, [Q(uf - 0.15, b_ + 0.15, zf1 - 0.1), Q(uf - 0.15, sc, zr), Q(ur, sc, zr), Q(us, b_ + 0.15, zf1 - 0.1)])]
                panes.append((1, [Q(uf - 0.03, a + 0.3, zf0 + 0.25), Q(uf - 0.03, b_ - 0.3, zf0 + 0.25),
                                  Q(uf - 0.03, b_ - 0.3, zf1 - 0.1), Q(uf - 0.03, a + 0.3, zf1 - 0.1)]))
        if body:
            self.add_part(body, 23, wall, roof)
            self.add_part(panes, 23, "r_glass", "r_glass", noink=True)
        return len(panes)

    def add_frauenthal(self):
        """Kloster Frauenthal: the two ridge turrets of the church and the convent's dormers (FR_TURRET,
        FR_WEST)."""
        T = FR_TURRET
        c = T["c"]
        egids = np.array([b["egid"] for b in self.info])
        for bi in np.nonzero(egids == FR_CHURCH)[0]:
            tt = np.nonzero(self.b_bld == bi)[0]
            cen = self.bv[self.bt[tt]].mean(1)
            near = (cen[:, 2] > T["skirt0"]) & (np.hypot(cen[:, 0] - c[0], cen[:, 1] - c[1]) < 2.6)
            self.b_kind[tt[near]] = 2
        q = math.pi / 4

        def sq(h):                                  # square of half-side h, sides along the church axis
            return _ring(c, h * math.sqrt(2.0), 4, T["th"] + q)

        e = (math.cos(T["th"]), math.sin(T["th"]))
        red = "w_crimson"
        self.add_part(_band(sq(2.0), T["skirt0"], sq(1.5), T["skirt1"]), 23, red, red)
        self.add_part(_walls(sq(1.5), T["skirt1"], T["belfry"]), 23, red, red)
        self.add_part(_walls(sq(1.5), T["belfry"], T["cornice"]), 16, red, red)
        self.add_part(_band(sq(1.62), T["cornice"], sq(1.62), T["cornice"] + 0.25), 23, "w_white", "w_white")
        zc, zg = T["cornice"] + 0.25, T["gable"]
        gab, helm, disc = [], [], []
        C = sq(1.5)
        zn = T["needle"]
        B = [(c[0] + 0.45 * (p[0] - c[0]), c[1] + 0.45 * (p[1] - c[1]), zn) for p in C]
        helm.append((0, B))
        for k in range(4):
            p0, p1 = C[k], C[(k + 1) % 4]
            m = (0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1]))
            gab.append((1, [(*p0, zc), (*p1, zc), (*m, zg)]))
            # gable helm: the eaves of two gables meet at each corner and rise to the needle's foot
            helm += [(0, [(*p0, zc), (*m, zg), B[k]]), (0, [(*m, zg), (*p1, zc), B[(k + 1) % 4]]),
                     (0, [(*m, zg), B[(k + 1) % 4], B[k]])]
            # gilt clock dial on the gable
            n = (m[0] - c[0], m[1] - c[1])
            ln = math.hypot(*n)
            n = (n[0] / ln, n[1] / ln)
            t = (-n[1], n[0])
            o = (m[0] + 0.03 * n[0], m[1] + 0.03 * n[1])
            zd = zc + 0.55
            disc.append((1, [(o[0] - 0.32 * t[0], o[1] - 0.32 * t[1], zd - 0.32),
                             (o[0] + 0.32 * t[0], o[1] + 0.32 * t[1], zd - 0.32),
                             (o[0] + 0.32 * t[0], o[1] + 0.32 * t[1], zd + 0.32),
                             (o[0] - 0.32 * t[0], o[1] - 0.32 * t[1], zd + 0.32)]))
            # corner pinnacle
            helm += _post(p0, e, 0.18, zc, zc + 1.3)
        self.add_part(gab, 23, red, red)
        self.add_part(helm, 23, red, red)
        self.add_part(disc, 23, "w_ochre", "w_ochre", noink=True)
        # the needles are one or two map pixels wide: drawn without ink so that they read red, not black
        R8 = _ring(c, 0.7, 8, T["th"] + math.pi / 8)
        self.add_part(_cone(R8, T["needle"], c, T["tip"]), 23, red, red, noink=True)
        self.add_part(_post(c, e, 0.12, T["tip"] - 0.1, T["tip"] + 1.4)
                      + _walls([(c[0] - 0.4 * e[0], c[1] - 0.4 * e[1]), (c[0] + 0.4 * e[0], c[1] + 0.4 * e[1])],
                               T["tip"] + 0.85, T["tip"] + 1.0), 23, "w_ochre", "w_ochre", noink=True)
        # west ridge turret
        W = FR_WEST
        c = W["c"]
        self.add_part(_post(c, e, 1.3, W["z0"], W["lantern"]), 23, red, red)
        a8 = T["th"] + math.pi / 8
        self.add_part(_walls(_ring(c, 0.6, 8, a8), W["lantern"], W["cap"]), 16, "w_white", "w_white")
        self.add_part(_bell(c, [(0.8, W["cap"]), (0.7, W["cap"] + 0.4), (0.4, W["cap"] + 0.8), (0.2, W["needle"])], a8),
                      23, red, red)
        self.add_part(_cone(_ring(c, 0.2, 8, a8), W["needle"], c, W["tip"]), 23, red, red, noink=True)
        self.add_part(_post(c, e, 0.1, W["tip"] - 0.1, W["tip"] + 0.9), 23, "w_ochre", "w_ochre", noink=True)
        for bi in np.nonzero(egids == FR_CONVENT)[0]:
            self.add_dormers(bi, wall=red)

    def add_post_dome(self):
        """The Hauptpost's dome: the survey's cone is replaced by a bell of red-brown tiles with eight dormers
        and a lantern."""
        T = POST_DOME
        c, z = T["c"], T["z0"]
        egids = np.array([b["egid"] for b in self.info])
        for bi in np.nonzero(egids == POST_EGID)[0]:
            rt = np.nonzero((self.b_bld == bi) & (self.b_kind == 0))[0]
            cen = self.bv[self.bt[rt]].mean(1)
            near = (cen[:, 2] > z - 0.1) & (np.hypot(cen[:, 0] - c[0], cen[:, 1] - c[1]) < 4.5)
            self.b_kind[rt[near]] = 2
        rings = [(3.55, z), (3.45, z + 1.15), (3.0, z + 2.45), (2.1, z + 3.45), (1.0, z + 4.05), (0.35, z + 4.35)]
        dome = []
        for (ra, za), (rb, zb) in zip(rings[:-1], rings[1:]):
            dome += _band(_ring(c, ra, 16, 0.0), za, _ring(c, rb, 16, 0.0), zb)
        lan = _ring(c, 0.35, 8, 0.0)
        self.add_part(dome + _walls(lan, z + 4.35, z + 5.0) + _cone(lan, z + 5.0, c, z + 5.9), 23, "r_brown", "r_brown")
        dorm = []
        for k in range(8):
            th = 2 * math.pi * k / 8
            e = (math.cos(th), math.sin(th))
            p = (c[0] + 3.15 * e[0], c[1] + 3.15 * e[1])
            dorm += _post(p, (-e[1], e[0]), 0.8, z + 0.9, z + 1.9)
        self.add_part(dorm, 23, "w_white", "r_brown")

    def add_aviaries(self):
        """The Fasanerie and the Neue Voliere of the Ornithologischer Verein (see FAS, NV)."""
        T = FAS
        R = [tuple(p) for p in FAS_RING]
        g = float(np.median([self.ground_z(*p) for p in R]))
        zc, ze, zb, za = g + T["curb"], g + T["eave"], g + T["bend"], g + T["apex"]
        c = tuple(np.mean(np.asarray(R), 0))
        # curb: concrete, 0.3 m wide, round the foot of the mesh
        Ro = _offset(R, 0.3)
        self.add_part(_walls(Ro, g - 0.3, zc) + _walls(R, g - 0.3, zc) + _band(Ro, zc, R, zc), 23, "w_conc", "w_conc")
        # mesh: walls, the bent eave in two facets, the low pyramid roof
        R1 = _offset(R, -0.4)
        R2 = _offset(R, -T["inset"])
        self.add_part(_walls(R, zc, ze) + _band(R, ze, R1, ze + 0.45) + _band(R1, ze + 0.45, R2, zb)
                      + _cone(R2, zb, c, za), 23, "w_mesh", "w_mesh", mesh=True)
        # green steel: posts every <= 2.8 m, a top rail, ribs over the eave at every post, radial bars to the apex
        frame = []
        Rr = _offset(R, 0.06)
        frame += _walls(Rr, ze - 0.4, ze)
        n = len(R)
        for i in range(n):
            p, q = np.asarray(R[i]), np.asarray(R[(i + 1) % n])
            e = (q - p) / np.linalg.norm(q - p)
            k = int(math.ceil(np.linalg.norm(q - p) / T["post"]))
            for j in range(k):
                f = j / k
                po = p + f * (q - p)
                out_ = np.array(_offset(R, 0.12)[i]) + f * (np.array(_offset(R, 0.12)[(i + 1) % n])
                                                            - np.array(_offset(R, 0.12)[i]))
                frame += _post(out_, e, 0.28, zc, ze)
                p1 = np.asarray(R1[i]) + f * (np.asarray(R1[(i + 1) % n]) - np.asarray(R1[i]))
                p2 = np.asarray(R2[i]) + f * (np.asarray(R2[(i + 1) % n]) - np.asarray(R2[i]))
                frame += _bar((*po, ze + 0.05), (*p1, ze + 0.5), 0.28) + _bar((*p1, ze + 0.5), (*p2, zb + 0.05), 0.28)
                if j == 0:
                    frame += _bar((*p2, zb + 0.05), (*c, za + 0.05), 0.3)
        self.add_part(frame, 23, "r_copper", "r_copper", noink=True)
        # Fasanenhaus spire and weathervane over the ridge
        egids = np.array([b["egid"] for b in self.info])
        for bi in np.nonzero(egids == FAS_EGID)[0]:
            rv = self.bv[self.bt[(self.b_bld == bi) & (self.b_kind == 0)].ravel()]
            zt = float(rv[:, 2].max())
            top = rv[rv[:, 2] > zt - 0.08, :2].mean(0)
            sq = _ring(top, 0.42, 4, math.pi / 4)
            self.add_part(_walls(sq, zt - 0.3, zt + 0.2) + _cone(sq, zt + 0.2, tuple(top), zt + 1.5), 23, "r_slate", "r_slate")
            vane = _post(top, (1.0, 0.0), 0.22, zt + 1.5, zt + 2.7) + [
                (1, [(top[0] - 0.05, top[1] + 0.1, zt + 2.2), (top[0] + 0.05, top[1] + 0.9, zt + 2.2),
                     (top[0] + 0.05, top[1] + 0.9, zt + 2.6), (top[0] - 0.05, top[1] + 0.1, zt + 2.6)])]
            self.add_part(vane, 23, "w_white", "r_white", noink=True)
        # Neue Voliere: the survey's single solid is replaced by the block and its cages
        T = NV
        o = np.asarray(T["o"])
        U = np.asarray(T["u"]) - o
        U /= np.linalg.norm(U)
        V = np.array([-U[1], U[0]])
        L, D = T["L"], T["D"]

        def P(u, v):
            return tuple(o + u * U + v * V)

        def rect(u0, u1, v0, v1):
            return [P(u0, v0), P(u1, v0), P(u1, v1), P(u0, v1)]

        for bi in np.nonzero(egids == NV_EGID)[0]:
            self.b_kind[self.b_bld == bi] = 2
        g = float(np.median([self.ground_z(*P(u, v)) for u in (0, L / 2, L) for v in (0, D / 2, D)]))
        v0c, v1c = T["core"]
        core = rect(0.3, L - 0.3, v0c, v1c)
        self.add_part(_walls(core, g - 0.3, g + T["core_h"]) + [(0, [(*p, g + T["core_h"]) for p in core])],
                      23, "w_grey", "r_slate")
        lights = []
        for vv in (5.0, 7.2):
            for k in range(6):
                uu = 3.4 + 1.95 * k
                sq = rect(uu - 0.45, uu + 0.45, vv - 0.45, vv + 0.45)
                lights += _walls(sq, g + T["core_h"], g + T["core_h"] + 0.35) + [(0, [(*p, g + T["core_h"] + 0.35) for p in sq])]
        self.add_part(lights, 23, "w_white", "r_glass")
        zt, pw, zp = g + T["cage_h"], T["pav"], g + T["pav_h"]
        mesh, frame = [], []
        for va, vb, vo in ((0.0, v0c, 0.0), (v1c, D, D)):     # vo: the row's outer side
            box = rect(0.0, L, va, vb)
            mesh += _walls(box, g, zt) + [(0, [(*p, zt) for p in rect(pw, L - pw, va, vb)])]
            for ua in (0.0, L - pw):
                sq = rect(ua, ua + pw, va, vb)
                cc = P(ua + pw / 2, (va + vb) / 2)
                mesh += _cone(sq, zt, cc, zp)
                for p in sq:
                    frame += _bar((*p, zt + 0.05), (*cc, zp + 0.05), 0.26)
            # posts along the outer side and at the ends, a top rail round the row
            us = [0.0, pw] + list(np.linspace(pw, L - pw, int(math.ceil((L - 2 * pw) / T["post"])) + 1)[1:-1]) + [L - pw, L]
            sv = -1.0 if vo == 0.0 else 1.0
            for uu in us:
                frame += _post(P(uu, vo + 0.1 * sv), U, 0.26, g, zt)
            for uu in (0.0, L):
                frame += _post(P(uu + (0.1 if uu == 0 else -0.1), (va + vb) / 2), U, 0.26, g, zt)
            rail = _offset(box, 0.05)
            frame += _walls(rail, zt - 0.35, zt)
        self.add_part(mesh, 23, "w_mesh", "w_mesh", mesh=True)
        self.add_part(frame, 23, "rail", "rail", noink=True)

    def add_coop(self):
        """Coop City Zug from its parts (see COOP); the survey's solid of the building is dropped."""
        T = COOP
        c, th = np.array(T["c"]), math.radians(T["ang"])
        U, V = np.array([math.cos(th), math.sin(th)]), np.array([-math.sin(th), math.cos(th)])
        G = T["g"]

        def rect(r):
            u0, u1, v0, v1 = r
            return [tuple(c + uu * U + vv * V) for uu, vv in ((u0, v0), (u1, v0), (u1, v1), (u0, v1))]

        def roof(r, z):
            return (0, [(*p, z) for p in rect(r)])

        egids = np.array([b["egid"] for b in self.info])
        for bi in np.nonzero(egids == COOP_EGID)[0]:
            self.b_kind[self.b_bld == bi] = 2
        # core: walls to the parapet top, roof terrace at 14.2 m
        self.add_part(_walls(rect(COOP_CORE), T["z0"], G + 15.1) + [roof(COOP_CORE, G + 14.2)], 19, "w_frost", "pave")
        # boxes: the face against the core is left out
        cu0, cu1, cv0, cv1 = COOP_CORE
        for r, style in COOP_BOXES:
            u0, u1, v0, v1 = r
            P = rect(r)
            # walls of rect run (u0,v0)-(u1,v0), (u1,v0)-(u1,v1), (u1,v1)-(u0,v1), (u0,v1)-(u0,v0)
            sides = [abs(v0 - cv1) < 0.05, abs(u1 - cu0) < 0.05, abs(v1 - cv0) < 0.05, abs(u0 - cu1) < 0.05]
            walls = [w for w, inner in zip(_walls(P, G + 4.3, G + 14.1), sides) if not inner]
            self.add_part(walls + [roof(r, G + 14.1)], style, "w_frost", "r_light")
        # top floor round the courtyard
        a0, a1, b0, b1 = COOP_ATTIC
        (p0, p1, q0, q1), (r0, r1, _, s1) = COOP_COURT
        court = [(p0, q0), (p1, q0), (p1, q1), (r1, q1), (r1, s1), (r0, s1), (r0, q1), (p0, q1)]
        court = [tuple(c + uu * U + vv * V) for uu, vv in court]
        roofs = [(a0, a1, b0, q0), (a0, a1, s1, b1), (a0, p0, q0, q1), (p1, a1, q0, q1), (a0, r0, q1, s1), (r1, a1, q1, s1)]
        self.add_part(_walls(rect(COOP_ATTIC), G + 14.2, G + 17.4) + _walls(court, G + 14.2, G + 17.4)
                      + [roof(r, G + 17.4) for r in roofs], 22, "w_white", "r_light")
        self.add_part([roof(r, G + 14.25) for r in COOP_COURT], 18, "w_white", "r_green")
        # plant on the roof
        for uu, vv in COOP_UNITS:
            r = (uu - 1.2, uu + 1.2, vv - 1.2, vv + 1.2)
            self.add_part(_walls(rect(r), G + 17.3, G + 18.7) + [roof(r, G + 18.7)], 18, "w_conc", "r_slate")

    def add_landmark_ground(self):
        """The Salesianum's court and its lines, as land-cover polygons drawn over the survey."""
        P = np.array(COURT)
        C = P.mean(0)
        L = 0.5 * (P[0] + P[1]) - 0.5 * (P[3] + P[2])
        L /= np.linalg.norm(L)
        Wd = np.array([L[1], -L[0]])
        ang = math.atan2(L[1], L[0])
        polys = [(shapely.Polygon(P + [E0, N0]), 102)]
        hy, hd, hs, sv, lw = 11.885, 5.485, 4.115, 6.40, 0.3
        segs = [((-hd, hy), (hd, hy)), ((-hd, -hy), (hd, -hy)), ((-hd, -hy), (-hd, hy)), ((hd, -hy), (hd, hy)),
                ((-hs, -hy), (-hs, hy)), ((hs, -hy), (hs, hy)), ((-hs, sv), (hs, sv)), ((-hs, -sv), (hs, -sv)),
                ((0, -sv), (0, sv)), ((-6.4, 0), (6.4, 0))]
        Ca = C + [E0, N0]
        lines = shapely.union_all([shapely.LineString([Ca + x0 * Wd + y0 * L, Ca + x1 * Wd + y1 * L]).buffer(lw, cap_style="square")
                                   for (x0, y0), (x1, y1) in segs])
        polys.append((lines, 103))
        for g, k in polys:
            self.lpoly.append(g)
            self.lcls = np.append(self.lcls, k).astype(np.int32)
            self.lang = np.append(self.lang, ang)
        # sports grounds and courts of sites.py (Herti, Institut Montana, Ägeribad)
        for g, k, an in sites.ground(self.lpoly, self.lcls):
            if g.is_empty:
                continue
            self.lpoly.append(g)
            self.lcls = np.append(self.lcls, k).astype(np.int32)
            self.lang = np.append(self.lang, an)

    def add_fascia(self, bi, depth, ramp="w_conc", as_part=False):
        """A vertical skirt `depth` m deep along the outline of building bi's roof, 0.15 m outside it; with
        as_part, its faces for add_part instead."""
        rt = np.nonzero((self.b_bld == bi) & (self.b_kind == 0))[0]
        P = self.bv[self.bt[rt]]
        key = lambda q: (round(q[0], 2), round(q[1], 2), round(q[2], 2))
        cnt = {}
        for t in range(len(rt)):
            for e in range(3):
                k = tuple(sorted((key(P[t, e]), key(P[t, (e + 1) % 3]))))
                cnt[k] = cnt.get(k, 0) + 1
        verts, tris, nrm = [], [], []
        nv = len(self.bv)
        for t in range(len(rt)):
            for e in range(3):
                p0, p1, p2 = P[t, e], P[t, (e + 1) % 3], P[t, (e + 2) % 3]
                if cnt[tuple(sorted((key(p0), key(p1))))] != 1:
                    continue
                d = p1[:2] - p0[:2]
                L = np.hypot(*d)
                if L < 0.2:
                    continue
                o = np.array([d[1], -d[0]]) / L
                if np.dot(o, p2[:2] - p0[:2]) > 0:
                    o = -o
                q0 = np.array([p0[0] + 0.15 * o[0], p0[1] + 0.15 * o[1], p0[2]])
                q1 = np.array([p1[0] + 0.15 * o[0], p1[1] + 0.15 * o[1], p1[2]])
                b = nv + len(verts)
                verts += [q0, q1, q1 - [0, 0, depth], q0 - [0, 0, depth]]
                tris += [[b, b + 1, b + 2], [b, b + 2, b + 3]]
                nrm += [[o[0], o[1], 0.0]] * 2
        if not tris:
            return
        if as_part:
            # a band of its own (own wall colour) instead of a skirt of the building
            V = np.array(verts)
            return [(1, [tuple(V[tris[i][0] - nv]), tuple(V[tris[i][1] - nv]), tuple(V[tris[i][2] - nv]),
                         tuple(V[tris[i + 1][2] - nv])]) for i in range(0, len(tris), 2)]
        m = len(tris)
        pid = len(self.surf_ramp)
        self.surf_ramp = np.append(self.surf_ramp, RAMP_ID[ramp]).astype(np.int32)
        self.bv = np.concatenate([self.bv, np.array(verts)])
        self.bt = np.concatenate([self.bt, np.array(tris, self.bt.dtype)])
        self.b_kind = np.concatenate([self.b_kind, np.ones(m, self.b_kind.dtype)])
        self.b_bld = np.concatenate([self.b_bld, np.full(m, bi, self.b_bld.dtype)])
        self.b_surf = np.concatenate([self.b_surf, np.full(m, pid, self.b_surf.dtype)])
        self.b_n = np.concatenate([self.b_n, np.array(nrm)])

    def render_chunk(self, X0, Y0):
        w = h = CW
        reg = self.region(X0, Y0, w, h)
        if reg is None:
            return None
        va, vb, ua, ub = reg
        # shadow casters lie sun-ward: expand
        sv = SUN[0] - SUN[1]
        su = SUN[0] + SUN[1]
        L_sh = 260.0
        va2 = va + min(0, sv * L_sh / math.hypot(SUN[0], SUN[1]) * 1.0)
        vb2 = vb + max(0, sv * L_sh)
        ua2 = ua + min(0, su * L_sh)
        ub2 = ub + max(0, su * L_sh)
        # (a, b) bbox
        a_lo = (ua2 + va2) / 2
        a_hi = (ub2 + vb2) / 2
        b_lo = (ua2 - vb2) / 2
        b_hi = (ub2 - va2) / 2
        bw, bh = w + 2 * M, h + 2 * M
        gx0, gy0 = X0 - M, Y0 - M
        zbuf = np.full((bh, bw), np.inf, np.float64)
        ibuf = np.full((bh, bw), -1, np.int32)
        # ------------------------------------------------ terrain mesh
        c0 = max(0, int(math.floor((a_lo + E0 - GX0) / 2 - 0.5)))
        c1 = min(self.dtm.shape[1] - 1, int(math.ceil((a_hi + E0 - GX0) / 2 - 0.5)) + 1)
        r0 = max(0, int(math.floor((GY0 - (b_hi + N0)) / 2 - 0.5)))
        r1 = min(self.dtm.shape[0] - 1, int(math.ceil((GY0 - (b_lo + N0)) / 2 - 0.5)) + 1)
        D = self.dtm[r0:r1 + 1, c0:c1 + 1].astype(np.float64)
        Mk = self.mask[r0:r1 + 1, c0:c1 + 1]
        nr, nc = D.shape
        jj, ii = np.meshgrid(np.arange(nc), np.arange(nr))
        A = GX0 + (c0 + jj + 0.5) * 2 - E0
        Bm = GY0 - (r0 + ii + 0.5) * 2 - N0
        # cells between nodes: inside if the node at the cell's top-left is inside (consistent staircase)
        cell = Mk[:-1, :-1] > 0
        cu_ = (A[:-1, :-1] + Bm[:-1, :-1]) + 2
        cv_ = (A[:-1, :-1] - Bm[:-1, :-1])
        cell &= (cv_ >= va2 - 4) & (cv_ <= vb2 + 4) & (cu_ >= ua2 - 4) & (cu_ <= ub2 + 4)
        ci, cj = np.nonzero(cell)
        n00 = ci * nc + cj
        n01 = n00 + 1
        n10 = n00 + nc
        n11 = n10 + 1
        ttris = np.concatenate([np.stack([n00, n10, n01], 1), np.stack([n01, n10, n11], 1)]).astype(np.int32)
        ta, tb, tz = A.ravel(), Bm.ravel(), D.ravel()
        nT = len(ttris)
        # ------------------------------------------------ buildings
        bsel = np.nonzero((self.b_v >= va2 - 60) & (self.b_v <= vb2 + 60) & (self.b_u >= ua2 - 60) & (self.b_u <= ub2 + 60))[0]
        btr = self.bt[bsel]
        nB = len(btr)
        # ------------------------------------------------ structures
        ssel = np.nonzero((self.s_v >= va2 - 30) & (self.s_v <= vb2 + 30) & (self.s_u >= ua2 - 30) & (self.s_u <= ub2 + 30))[0]
        str_ = self.st[ssel]
        nS = len(str_)
        # ------------------------------------------------ earth slab (camera-facing boundary edges)
        slab_v, slab_t, slab_n, slab_top, slab_w = self.slab(Mk, D, A, Bm, va2, vb2, ua2, ub2)
        nL = len(slab_t)
        # combined vertex array
        allv = np.concatenate([np.column_stack([ta, tb, tz]), self.bv, self.sv, slab_v]) if nL else \
            np.concatenate([np.column_stack([ta, tb, tz]), self.bv, self.sv])
        off_b = len(ta)
        off_s = off_b + len(self.bv)
        off_l = off_s + len(self.sv)
        # use only referenced vertices of buildings/structures (map lazily by offsets)
        all_t = [ttris, btr + off_b, str_ + off_s]
        if nL:
            all_t.append(slab_t + off_l)
        tris_all = np.concatenate(all_t).astype(np.int32)
        used = np.unique(tris_all)
        remap = np.full(len(allv), -1, np.int64)
        remap[used] = np.arange(len(used))
        tris_all = remap[tris_all].astype(np.int32)
        V = allv[used]
        sxv = S * (V[:, 0] - V[:, 1]) - gx0
        syv = -S / 2 * (V[:, 0] + V[:, 1]) - KH * V[:, 2] - gy0
        sdv = VIEW[0] * V[:, 0] + VIEW[1] * V[:, 1] + VIEW[2] * V[:, 2]
        # wire-mesh parts: stippled in the view, no shadow
        hole_all = np.zeros(len(tris_all), np.int8)
        if self.mesh_bld:
            hole_all[nT:nT + nB] = np.isin(self.b_bld[bsel], self.mesh_bld)
        raster(sxv, syv, sdv, tris_all, hole_all, int(round(gx0)), int(round(gy0)), 0, zbuf, ibuf, True)
        if (ibuf >= 0).sum() == 0:
            return None
        # ------------------------------------------------ shadow map
        L_ = V @ LBASIS.T
        lx0, ly0 = L_[:, 0].min() - 5, L_[:, 1].min() - 5
        sw = int((L_[:, 0].max() + 5 - lx0) / SR) + 1
        sh = int((L_[:, 1].max() + 5 - ly0) / SR) + 1
        smap = np.full((sh, sw), -np.inf, np.float64)
        dummy = np.zeros((1, 1), np.int32)
        tris_sh = tris_all[hole_all == 0]
        raster((L_[:, 0] - lx0) / SR, (L_[:, 1] - ly0) / SR, L_[:, 2], tris_sh, np.zeros(len(tris_sh), np.int8),
               0, 0, 0, smap, dummy, False)
        # trees in region
        tsel = np.nonzero((self.t_v >= va2 - 20) & (self.t_v <= vb2 + 20) & (self.t_u >= ua2 - 20) & (self.t_u <= ub2 + 20))[0]
        th = self.th[tsel].astype(np.float64)
        tr = self.tr[tsel].astype(np.float64)
        tk = self.tk[tsel]
        half = np.minimum(th * 0.37, 1.35 * tr)
        half = np.where(tk == 0, np.maximum(half, 0.34 * th), half)        # columnar crowns (sprites.round_tree)
        crown_c = self.tz[tsel] + np.where(tk == 1, th * 0.45, th - half)
        P = np.column_stack([self.ta[tsel], self.tb[tsel], crown_c]) @ LBASIS.T
        rad = np.where(tk == 1, np.minimum(tr, 0.2 * th + 1.0) * 0.75, tr * 0.85) / SR
        shadow_discs((P[:, 0] - lx0) / SR, (P[:, 1] - ly0) / SR, P[:, 2], rad, smap)
        # ------------------------------------------------ ground classes
        gw = int((a_hi - a_lo) / GR) + 2
        gh = int((b_hi - b_lo) / GR) + 2
        ga0, gb1 = a_lo, b_hi
        win = shapely.box(a_lo + E0, b_lo + N0, a_hi + E0, b_hi + N0)
        ids = np.sort(self.ltree.query(win))       # survey order: each track's rails over its sleepers
        trf = from_origin(ga0 + E0, gb1 + N0, GR, GR)
        pri = (self.lcls[ids] >= 100).astype(np.int32) + np.isin(self.lcls[ids], (103, 107, 108, 111))
        order = ids[np.argsort(pri, kind="stable")]
        if len(order):
            ground = features.rasterize(((self.lpoly[i], int(i)) for i in order), out_shape=(gh, gw),
                                        transform=trf, fill=-1, dtype=np.int32, all_touched=False)
        else:
            ground = np.full((gh, gw), -1, np.int32)
        # the survey stops at the canton border, but the 2 m terrain cells of the staircase edge reach past it:
        # give those the nearest surveyed class (lake water at a cut through the lake, not a meadow fringe)
        if (ground < 0).any() and (ground >= 0).any():
            from scipy import ndimage as ndi
            ii_ = ndi.distance_transform_edt(ground < 0, return_distances=False, return_indices=True)
            ground = ground[ii_[0], ii_[1]]
        # the survey's land cover is the top level: decks carry their own classes, the terrain under a
        # raised deck the classes found around it and the roads and tracks that pass below
        layer = {}
        for name, (tree, base) in self.xtree.items():
            xi = np.sort(tree.query(win)) + base
            if len(xi):
                layer[name] = features.rasterize(((self.lpoly[i], int(i)) for i in xi), out_shape=(gh, gw),
                                                 transform=trf, fill=-1, dtype=np.int32, all_touched=False)
        gtop = np.where(layer["decktop"] >= 0, layer["decktop"], ground) if "decktop" in layer else ground
        if "under" in layer:
            ground = np.where(layer["under"] >= 0, layer["under"], ground)
        # lane markings only on carriageway asphalt, never on a verge or a field
        if "markg" in layer:
            on = (layer["markg"] >= 0) & (ground >= 0)
            on &= self.lcls[np.maximum(ground, 0)] == 1
            ground = np.where(on, layer["markg"], ground)
        if "markd" in layer and "decktop" in layer:
            on = (layer["markd"] >= 0) & (layer["decktop"] >= 0)
            on &= self.lcls[np.maximum(layer["decktop"], 0)] == 1
            gtop = np.where(on, layer["markd"], gtop)
        # distance to non-water / non-pool for shore foam and depth
        gcls = np.where(ground >= 0, self.lcls[np.maximum(ground, 0)], 255)
        from scipy import ndimage as ndi
        waterish = (gcls == 14) | (gcls == 15)
        pool = gcls == 6
        dist = np.full(ground.shape, 99.0, np.float32)
        if waterish.any():
            dist = ndi.distance_transform_edt(waterish).astype(np.float32) * GR
        if pool.any():
            dp = ndi.distance_transform_edt(pool).astype(np.float32) * GR
            dist = np.where(pool, dp, dist)
        # crop family window (2 m grid aligned with dtm)
        cc0 = max(0, int((a_lo + E0 - GX0) / 2))
        cr0 = max(0, int((GY0 - (b_hi + N0)) / 2))
        cc1 = min(self.crop.shape[1], int((a_hi + E0 - GX0) / 2) + 2)
        cr1 = min(self.crop.shape[0], int((GY0 - (b_lo + N0)) / 2) + 2)
        crop = np.ascontiguousarray(self.crop[cr0:cr1, cc0:cc1])
        cr_a0 = GX0 + cc0 * 2 - E0
        cr_b1 = GY0 - cr0 * 2 - N0
        # lake depth window
        lc0 = max(0, int((a_lo + E0 - GX0) / 4) - self.lk_c0 - 1)
        lr0 = max(0, int((GY0 - (b_hi + N0)) / 4) - self.lk_r0 - 1)
        lc1 = min(self.lk.shape[1], int((a_hi + E0 - GX0) / 4) - self.lk_c0 + 2)
        lr1 = min(self.lk.shape[0], int((GY0 - (b_lo + N0)) / 4) - self.lk_r0 + 2)
        if lc1 - lc0 >= 2 and lr1 - lr0 >= 2:
            lk = np.ascontiguousarray(self.lk[lr0:lr1, lc0:lc1])
        else:
            lk, lr0, lc0 = np.zeros((2, 2), np.uint16), 0, 0
        lk_a0 = float(GX0 + (self.lk_c0 + lc0) * 4 - E0)
        lk_b1 = float(GY0 - (self.lk_r0 + lr0) * 4 - N0)
        # terrain normals on dtm nodes (smoothed)
        Ds = ndi.gaussian_filter(np.where(D > 0, D, np.nan_to_num(D)), 1.0)
        gy_, gx_ = np.gradient(Ds, 2.0)
        nrm = np.stack([-gx_, gy_, np.ones_like(Ds)], -1)
        nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
        tg_a0 = GX0 + c0 * 2 - E0
        tg_b1 = GY0 - r0 * 2 - N0
        out = np.zeros((bh, bw), np.int32)
        grp = np.zeros((bh, bw), np.int32)
        surf = np.zeros((bh, bw), np.int32)
        b_kind_c = self.b_kind[bsel]
        shade(zbuf, ibuf, gx0, gy0, S, KH, C_VIEW, UDEN,
              nT, nrm, tg_a0, tg_b1, 2.0,
              ground, ga0, gb1, GR, self.lcls, self.lang, dist, gtop,
              crop, cr_a0, cr_b1, GROUND_RAMP, CROP_RAMPS, lk, lk_a0, lk_b1,
              nB, b_kind_c, self.b_bld[bsel], self.b_surf[bsel], self.b_n[bsel],
              self.surf_ramp, self.surf_ramp, self.bld_wall, self.bld_style, self.bmin[:, 2], self.bmax[:, 2], self.bld_grid,
              self.pv, float(E0 - GX0), float(GY0 - N0),
              self.w_u0[bsel], self.w_off[bsel], self.w_n[bsel], self.w_top, self.w_ua[bsel], self.w_ub[bsel],
              nS, self.s_kind[ssel], self.s_n[ssel],
              nL, slab_n if nL else np.zeros((1, 3)), slab_top if nL else np.zeros(1), slab_w if nL else np.zeros((1, 3)),
              smap, LBASIS, lx0, ly0, SR, SUN,
              RAMP_BASE, RAMP_LEN, BAYER, out, grp, surf)
        shaded = out
        out = outlines(out, grp, surf, zbuf, ibuf, nT, b_kind_c, nB, RAMP_BASE, RAMP_LEN, self.ink, self.b_n[bsel])
        if self.noink_bld:
            # mesh and slender frames keep their own colour: an ink line round every stipple dot or post
            # would turn them black
            g1 = grp - 1
            ex = (g1 >= 0) & (g1 < len(self.bld_style))
            ex[ex] = np.isin(g1[ex], self.noink_bld)
            out[ex] = shaded[ex]
        # ------------------------------------------------ trees
        if len(tsel):
            sxt = S * (self.t_v[tsel]) - gx0
            syt = -S / 2 * self.t_u[tsel] - KH * self.tz[tsel] - gy0
            sdt = VIEW[0] * self.t_u[tsel] - 0.5 * self.tz[tsel]
            onscreen = (sxt > -80) & (sxt < bw + 80) & (syt > -10) & (syt < bh + 260)
            idx = np.nonzero(onscreen)[0]
            if len(idx):
                sids, data, offs, ws, hs, axs, ays = [], [], [], [], [], [], []
                keymap = {}
                pos = 0
                spr_id = np.zeros(len(idx), np.int32)
                for j, i in enumerate(idx):
                    gi = tsel[i]
                    var = int(abs(self.ta[gi] * 7.3 + self.tb[gi] * 3.1)) % 3
                    kind = int(tk[i])
                    key = (kind, int(round(th[i])), round(tr[i] * 2) / 2, var)
                    sid = keymap.get(key)
                    if sid is None:
                        im, ax, ay = sprites.get(kind, th[i], tr[i], var)
                        sid = len(ws)
                        keymap[key] = sid
                        offs.append(pos)
                        ws.append(im.shape[1])
                        hs.append(im.shape[0])
                        axs.append(ax)
                        ays.append(ay)
                        data.append(im.ravel())
                        pos += im.size
                    spr_id[j] = sid
                # tree in shadow of a building/terrain? test crown centre
                Pc = np.column_stack([self.ta[tsel[idx]], self.tb[tsel[idx]], self.tz[tsel[idx]] + th[idx] * 0.8]) @ LBASIS.T
                si = ((Pc[:, 0] - lx0) / SR).astype(int).clip(0, sw - 1)
                sj = ((Pc[:, 1] - ly0) / SR).astype(int).clip(0, sh - 1)
                shf = smap[sj, si] > Pc[:, 2] + max(2.0, 0) + th[idx] * 0.25
                order = np.argsort(-sdt[idx], kind="stable")
                blit_trees(order.astype(np.int64), sxt[idx], syt[idx], sdt[idx], spr_id, np.array(offs, np.int64),
                           np.array(ws, np.int64), np.array(hs, np.int64), np.array(axs, np.int64),
                           np.array(ays, np.int64), np.concatenate(data).astype(np.uint16), out, zbuf, KH,
                           shf, self.shade_shift)
        out = np.where(out < 0, -1, out)  # -1: nothing drawn (outside the canton) -> transparent
        return out[M:M + h, M:M + w]

    def slab(self, Mk, D, A, Bm, va, vb, ua, ub):
        """Vertical earth cross-section along the canton edge, camera-facing sides."""
        V, T, Nn, TOP, WAT = [], [], [], [], []
        cell = Mk[:-1, :-1] > 0
        nr, nc = cell.shape
        # edges: cell inside, neighbour outside. Camera sees faces whose outward normal has negative a+b.
        # south edge (row i+1 boundary): outward normal (0,-1) -> visible. west edge: (-1,0) -> visible.
        pad = np.pad(cell, 1)
        south = cell & ~pad[2:, 1:-1]
        west = cell & ~pad[1:-1, :-2]
        # shading normal: outward gradient of the smoothed mask (6 m), so a stair-stepped raster edge
        # shades as the smooth boundary it stands for
        G = ndi.gaussian_filter(cell.astype(np.float32), 3.0, mode="nearest")
        gr, gc = np.gradient(G)
        sna, snb = -gc, gr                     # columns run east (+a), rows run south (-b)
        nv = 0
        for which, msk in (("s", south), ("w", west)):
            ii, jj = np.nonzero(msk)
            if not len(ii):
                continue
            if which == "s":
                p0 = (ii + 1, jj)
                p1 = (ii + 1, jj + 1)
                n = (0.0, -1.0, 0.0)
            else:
                p0 = (ii + 1, jj)
                p1 = (ii, jj)
                n = (-1.0, 0.0, 0.0)
            ok = (p0[0] < D.shape[0]) & (p1[0] < D.shape[0]) & (p0[1] < D.shape[1]) & (p1[1] < D.shape[1])
            p0 = (p0[0][ok], p0[1][ok])
            p1 = (p1[0][ok], p1[1][ok])
            cu_ = A[p0] + Bm[p0]
            cv_ = A[p0] - Bm[p0]
            vis = (cv_ >= va) & (cv_ <= vb) & (cu_ >= ua) & (cu_ <= ub)
            p0 = (p0[0][vis], p0[1][vis])
            p1 = (p1[0][vis], p1[1][vis])
            k = len(p0[0])
            if not k:
                continue
            ci = (np.minimum(p0[0], p1[0]) if which == "w" else p0[0] - 1, p0[1] if which == "w" else p0[1])
            ci = (np.clip(ci[0], 0, nr - 1), np.clip(ci[1], 0, nc - 1))
            ga, gb = sna[ci], snb[ci]
            gl = np.hypot(ga, gb)
            fa, fb = (0.0, -1.0) if which == "s" else (-1.0, 0.0)
            ok_ = gl > 1e-4
            ga = np.where(ok_, ga / np.maximum(gl, 1e-9), fa)
            gb = np.where(ok_, gb / np.maximum(gl, 1e-9), fb)
            z0 = D[p0]
            z1 = D[p1]
            bed0 = self.bed_at(A[p0], Bm[p0])
            bed1 = self.bed_at(A[p1], Bm[p1])
            top = np.column_stack([A[p0], Bm[p0], z0])
            top1 = np.column_stack([A[p1], Bm[p1], z1])
            bot = top.copy()
            bot[:, 2] = np.fmin(np.minimum(z0 - 20.0, DATUM), bed0 - 25.0)
            bot1 = top1.copy()
            bot1[:, 2] = np.fmin(np.minimum(z1 - 20.0, DATUM), bed1 - 25.0)
            base = nv + np.arange(k) * 4
            V.append(np.stack([top, top1, bot1, bot], 1).reshape(-1, 3))
            T.append(np.stack([base, base + 1, base + 2], 1))
            T.append(np.stack([base, base + 2, base + 3], 1))
            nn = np.column_stack([ga, gb, np.zeros(k)])
            Nn.append(np.concatenate([nn, nn]))
            tz = np.maximum(z0, z1)
            TOP.append(np.concatenate([tz, tz]))
            # water: flat edges at lake level fill to the swissBATHY3D lake bed (the Zugersee is 198 m deep
            # where the Schwyz border crosses it), lake-level reed strips the survey leaves out 2 m, a river 4 m.
            # The depth runs linearly along the edge: w(a, b) = w0 + wa * a + wb * b.
            flat = np.abs(z0 - z1) < 0.05
            lake = flat & (((np.abs(z0 - LAKE_Z) < 0.9) | ((z0 > 723.0) & (z0 < 725.0))))
            riv = flat & (z0 < 412.7)
            d0 = np.where(np.isnan(bed0), 2.0, np.maximum(z0 - bed0, 0.3))
            d1 = np.where(np.isnan(bed1), 2.0, np.maximum(z1 - bed1, 0.3))
            d0 = np.where(lake, d0, np.where(riv, 4.0, 0.0))
            d1 = np.where(lake, d1, np.where(riv, 4.0, 0.0))
            if which == "s":
                wa = (d1 - d0) / (A[p1] - A[p0])
                wb = np.zeros(k)
                w0 = d0 - wa * A[p0]
            else:
                wb = (d1 - d0) / (Bm[p1] - Bm[p0])
                wa = np.zeros(k)
                w0 = d0 - wb * Bm[p0]
            WAT.append(np.concatenate([np.column_stack([w0, wa, wb])] * 2))
            nv += 4 * k
        if not V:
            return None, np.zeros((0, 3), np.int32), None, None, None
        return (np.concatenate(V), np.concatenate(T).astype(np.int32), np.concatenate(Nn),
                np.concatenate(TOP), np.concatenate(WAT))

    def bed_at(self, a, b):
        """swissBATHY3D lake-bed height at terrain nodes (a, b), NaN off the lakes or away from the border."""
        c = np.rint((a + E0 - GX0) / 2 - 0.5).astype(np.int64)
        r = np.rint((GY0 - (b + N0)) / 2 - 0.5).astype(np.int64)
        key = r * self.dtm.shape[1] + c
        out = np.full(len(key), np.nan)
        if len(self.bed_key):
            i = np.clip(np.searchsorted(self.bed_key, key), 0, len(self.bed_key) - 1)
            hit = self.bed_key[i] == key
            out[hit] = self.bed_z[i[hit]]
        return out


def chunk_list(world):
    out = []
    for cy in range(CANVAS_H // CW):
        for cx in range(CANVAS_W // CW):
            X0 = XO + cx * CW
            Y0 = YO + cy * CW
            if world.region(X0, Y0, CW, CW) is not None:
                out.append((cx, cy))
    return out


def save_tiles(img_idx, cx, cy):
    """Write RGBA level-0 tiles; pixels outside the canton get alpha 0."""
    clear = img_idx < 0
    rgba = np.empty(img_idx.shape + (4,), np.uint8)
    rgba[..., :3] = PAL[np.where(clear, PAPER, img_idx)]
    rgba[..., 3] = np.where(clear, 0, 255)
    n = CW // TILE
    d = OUT / "0"
    d.mkdir(parents=True, exist_ok=True)
    for j in range(n):
        for i in range(n):
            sl = (slice(j * TILE, (j + 1) * TILE), slice(i * TILE, (i + 1) * TILE))
            if clear[sl].all():
                continue
            tx, ty = cx * n + i, cy * n + j
            Image.fromarray(rgba[sl]).save(d / f"{tx}_{ty}.webp", lossless=True, quality=60, method=4, exact=False)


def worker(args):
    wid, nw, chunks = args
    world = World()
    for k, (cx, cy) in enumerate(chunks):
        if k % nw != wid:
            continue
        flag = OUT / "done" / f"{cx}_{cy}"
        if flag.exists():
            continue
        t0 = time.time()
        img = world.render_chunk(XO + cx * CW, YO + cy * CW)
        if img is not None:
            save_tiles(img, cx, cy)
        flag.parent.mkdir(parents=True, exist_ok=True)
        flag.touch()
        print(f"[{wid}] chunk {cx},{cy} {time.time() - t0:.1f}s", flush=True)


def preview(E, N, z, w=1600, h=1000, name="preview.png", scale=1):
    world = World()
    a, b = E - E0, N - N0
    X = S * (a - b)
    Y = -S / 2 * (a + b) - KH * z
    global CW
    X0 = int(X - w / 2)
    Y0 = int(Y - h / 2)
    cw0 = CW
    CW = max(w, h)
    t0 = time.time()
    img = world.render_chunk(X0, Y0)
    print("render", time.time() - t0)
    CW = cw0
    rgb = PAL[np.where(img[:h, :w] < 0, PAPER, img[:h, :w])]
    im = Image.fromarray(rgb)
    if scale > 1:
        im = im.resize((w * scale, h * scale), Image.NEAREST)
    im.save(WORK.parent / name)


if __name__ == "__main__":
    if sys.argv[1] == "preview":
        E, N, z = map(float, sys.argv[2:5])
        w = int(sys.argv[5]) if len(sys.argv) > 5 else 1600
        h = int(sys.argv[6]) if len(sys.argv) > 6 else 1000
        name = sys.argv[7] if len(sys.argv) > 7 else "preview.png"
        scale = int(sys.argv[8]) if len(sys.argv) > 8 else 1
        preview(E, N, z, w, h, name, scale)
    elif sys.argv[1] == "all":
        from multiprocessing import Pool
        nw = int(sys.argv[2]) if len(sys.argv) > 2 else 4
        w = World()
        chunks = chunk_list(w)
        print(len(chunks), "chunks", flush=True)
        del w
        with Pool(nw) as p:
            p.map(worker, [(i, nw, chunks) for i in range(nw)])
