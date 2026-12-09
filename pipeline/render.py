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
       24: "sand", 25: "rock", 100: "wood", 101: "rail", 102: "court", 103: "white"}
for k, v in _gr.items():
    GROUND_RAMP[k] = RAMP_ID[v]
CROP_RAMPS = np.array([RAMP_ID[n] for n in ("lush", "meadow", "hay", "wheat", "plough")], np.int32)


# ------------------------------------------------------------------ kernels
@nb.njit(cache=True, fastmath=True)
def raster(sx, sy, sz, tris, off, zbuf, ibuf, keep_min):
    H, W = zbuf.shape
    for t in range(tris.shape[0]):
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
          ground, gr_a0, gr_b1, gr_res, pcls, pang, gdist,
          crop, cr_a0, cr_b1, ground_ramp, crop_ramps,
          # buildings
          nB, b_kind, b_bld, b_surf, b_n, bld_roof, surf_ramp, bld_wall, bld_style, bld_base, bld_top,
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
                        if dist < 7:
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
                elif cls == 2 or cls == 7 or cls == 0:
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
                    if ramp != RID_SOLAR:
                        # photovoltaic arrays found pixel by pixel in SWISSIMAGE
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
                        elif style == 3 or style == 2 or style == 11 or style == 21 or style == 22:
                            wt = 2 + (1 if lam > 0.5 else 0) - (1 if shadow else 0)
                        elif style == 12 or style == 16:
                            wt = 0
                        out[py, px] = tone_idx(RID_WINDOW, wt, rbase, rlen)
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
                    if 0 <= gc < ground.shape[1] and 0 <= grr < ground.shape[0]:
                        pid = ground[grr, gc]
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
                        if cls == 2 or cls == 7 or cls == 0:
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
                water = slab_water[k]
                if water > 0 and below < water:
                    ramp = RID_WATER
                    tf = 3.0 - min(below, 54.0) / 18.0 + 1.6 * lam
                    t = quant(tf, gx, gy, bayer)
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
RID_WINDOW = RAMP_ID["window"]
RID_SHUTTER = RAMP_ID["shutter"]
RID_ROCK = RAMP_ID["rock"]
RID_WOOD = RAMP_ID["wood"]
RID_PAVE = RAMP_ID["pave"]
RID_SOIL = RAMP_ID["soil"]
RID_CLAY = RAMP_ID["clay"]
RID_GARDEN = RAMP_ID["garden"]
RID_BALLAST = RAMP_ID["ballast"]
RID_WHITE = RAMP_ID["white"]
RID_BLUE = RAMP_ID["blue"]
RID_CONC = RAMP_ID["w_conc"]
RID_STONE = RAMP_ID["w_stone"]
RID_SHUTW = RAMP_ID["w_shutw"]
RID_SHUTG = RAMP_ID["w_shutg"]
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
FASCIA = {ARENA_EGID: 2.0}  # roof-edge band depth in m where the roof overhangs the walls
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
    20 Coop City mesh box, 21 Coop City glass box, 22 Coop City top floor."""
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


def wall_ramp(info, style, i):
    rng = (info["egid"] or i) * 2654435761 % 4294967296
    if info["egid"] in LANDMARK:
        return RAMP_ID[LANDMARK[info["egid"]][1]]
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
        # buildings
        d = np.load(WORK / "bldg.npz")
        self.bv = d["verts"].astype(np.float64)
        self.bt = d["tris"]
        self.b_kind = d["tri_k"]
        self.b_bld = d["tri_b"]
        self.b_surf = d["tri_s"]
        self.b_n = d["tri_n"].astype(np.float64)
        info = json.loads(str(d["info"]))
        self.info = info
        nb_ = len(info)
        self.bld_style = np.array([wall_style(b) for b in info], np.int32)
        self.bld_wall = np.array([wall_ramp(b, self.bld_style[i], i) for i, b in enumerate(info)], np.int32)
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
        for egid in (191781411,):
            for bi in np.nonzero(egids == egid)[0]:
                self.surf_ramp[plane[(self.b_bld == bi) & (self.b_kind == 0)]] = RAMP_ID["blue"]
        # the arena's roof overhangs its walls; its light grey edge band hangs from the roof outline
        for egid, depth in FASCIA.items():
            for bi in np.nonzero(egids == egid)[0]:
                self.add_fascia(bi, depth)
        self.add_landmark_parts()
        # drop ground surfaces (never visible from above)
        keep = self.b_kind != 2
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

    def add_part(self, faces, style, wall, roof):
        """Append a hand-modelled part as its own pseudo-building: faces are (kind, planar polygon in local
        a, b and absolute z); kind 0 roof (lit from above), 1 wall. Returns the new building index."""
        bi = len(self.bld_style)
        allp = np.concatenate([np.asarray(p, np.float64) for _, p in faces])
        cen = allp.mean(0)
        self.bld_style = np.append(self.bld_style, style).astype(np.int32)
        self.bld_wall = np.append(self.bld_wall, RAMP_ID[wall]).astype(np.int32)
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

    def add_fascia(self, bi, depth):
        """A vertical skirt `depth` m deep along the outline of building bi's roof, 0.15 m outside it."""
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
        m = len(tris)
        pid = len(self.surf_ramp)
        self.surf_ramp = np.append(self.surf_ramp, RAMP_ID["w_conc"]).astype(np.int32)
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
        raster(sxv, syv, sdv, tris_all, 0, zbuf, ibuf, True)
        if (ibuf >= 0).sum() == 0:
            return None
        # ------------------------------------------------ shadow map
        L_ = V @ LBASIS.T
        lx0, ly0 = L_[:, 0].min() - 5, L_[:, 1].min() - 5
        sw = int((L_[:, 0].max() + 5 - lx0) / SR) + 1
        sh = int((L_[:, 1].max() + 5 - ly0) / SR) + 1
        smap = np.full((sh, sw), -np.inf, np.float64)
        dummy = np.zeros((1, 1), np.int32)
        raster((L_[:, 0] - lx0) / SR, (L_[:, 1] - ly0) / SR, L_[:, 2], tris_all, 0, smap, dummy, False)
        # trees in region
        tsel = np.nonzero((self.t_v >= va2 - 20) & (self.t_v <= vb2 + 20) & (self.t_u >= ua2 - 20) & (self.t_u <= ub2 + 20))[0]
        th = self.th[tsel].astype(np.float64)
        tr = self.tr[tsel].astype(np.float64)
        tk = self.tk[tsel]
        crown_c = self.tz[tsel] + np.where(tk == 4, th * 0.55, 0) * 0 + np.where(tk == 1, th * 0.45, th - np.minimum(th * 0.37, 1.35 * tr))
        P = np.column_stack([self.ta[tsel], self.tb[tsel], crown_c]) @ LBASIS.T
        rad = np.where(tk == 1, np.minimum(tr, 0.2 * th + 1.0) * 0.75, tr * 0.85) / SR
        shadow_discs((P[:, 0] - lx0) / SR, (P[:, 1] - ly0) / SR, P[:, 2], rad, smap)
        # ------------------------------------------------ ground classes
        gw = int((a_hi - a_lo) / GR) + 2
        gh = int((b_hi - b_lo) / GR) + 2
        ga0, gb1 = a_lo, b_hi
        win = shapely.box(a_lo + E0, b_lo + N0, a_hi + E0, b_hi + N0)
        ids = self.ltree.query(win)
        trf = from_origin(ga0 + E0, gb1 + N0, GR, GR)
        pri = (self.lcls[ids] >= 100).astype(np.int32) + (self.lcls[ids] == 103)
        order = ids[np.argsort(pri, kind="stable")]
        if len(order):
            ground = features.rasterize(((self.lpoly[i], int(i)) for i in order), out_shape=(gh, gw),
                                        transform=trf, fill=-1, dtype=np.int32, all_touched=False)
        else:
            ground = np.full((gh, gw), -1, np.int32)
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
              ground, ga0, gb1, GR, self.lcls, self.lang, dist,
              crop, cr_a0, cr_b1, GROUND_RAMP, CROP_RAMPS,
              nB, b_kind_c, self.b_bld[bsel], self.b_surf[bsel], self.b_n[bsel],
              self.surf_ramp, self.surf_ramp, self.bld_wall, self.bld_style, self.bmin[:, 2], self.bmax[:, 2],
              self.pv, float(E0 - GX0), float(GY0 - N0),
              self.w_u0[bsel], self.w_off[bsel], self.w_n[bsel], self.w_top, self.w_ua[bsel], self.w_ub[bsel],
              nS, self.s_kind[ssel], self.s_n[ssel],
              nL, slab_n if nL else np.zeros((1, 3)), slab_top if nL else np.zeros(1), slab_w if nL else np.zeros(1),
              smap, LBASIS, lx0, ly0, SR, SUN,
              RAMP_BASE, RAMP_LEN, BAYER, out, grp, surf)
        out = outlines(out, grp, surf, zbuf, ibuf, nT, b_kind_c, nB, RAMP_BASE, RAMP_LEN, self.ink, self.b_n[bsel])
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
            top = np.column_stack([A[p0], Bm[p0], z0])
            top1 = np.column_stack([A[p1], Bm[p1], z1])
            bot = top.copy()
            bot[:, 2] = np.minimum(z0 - 20.0, DATUM)
            bot1 = top1.copy()
            bot1[:, 2] = np.minimum(z1 - 20.0, DATUM)
            base = nv + np.arange(k) * 4
            V.append(np.stack([top, top1, bot1, bot], 1).reshape(-1, 3))
            T.append(np.stack([base, base + 1, base + 2], 1))
            T.append(np.stack([base, base + 2, base + 3], 1))
            nn = np.column_stack([ga, gb, np.zeros(k)])
            Nn.append(np.concatenate([nn, nn]))
            tz = np.maximum(z0, z1)
            TOP.append(np.concatenate([tz, tz]))
            # water: flat edges at lake level; the Zugersee (198 m deep) fills the section to its floor,
            # the Aegerisee's shallow south end 24 m, a river 4 m
            flat = np.abs(z0 - z1) < 0.05
            zug = flat & (np.abs(z0 - LAKE_Z) < 0.9)
            aeg = flat & (z0 > 723.0) & (z0 < 725.0)
            riv = flat & (z0 < 412.7)
            wd = np.where(zug, z0 - DATUM, np.where(aeg, 24.0, np.where(riv, 4.0, 0.0)))
            WAT.append(np.concatenate([wd, wd]))
            nv += 4 * k
        if not V:
            return None, np.zeros((0, 3), np.int32), None, None, None
        return (np.concatenate(V), np.concatenate(T).astype(np.int32), np.concatenate(Nn),
                np.concatenate(TOP), np.concatenate(WAT))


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
