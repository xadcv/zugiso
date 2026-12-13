"""Procedural pixel-art tree sprites.

A sprite is (idx, anchor_x, anchor_y): idx is a uint16 array of palette indices
with 0xFFFF for transparent pixels; the anchor is the trunk base in sprite pixels.
Light comes from the front-left (sun WSW, camera from SW).
"""
import math

import numpy as np

from common import KH, S, WORK
from palette import BASE, LEN

K = S * math.sqrt(2.0)          # px per metre, horizontal (orthographic scale)
TRANSPARENT = 0xFFFF
L = np.array([-0.55, -0.55, 0.63])
L /= np.linalg.norm(L)
_cache = {}


# hash() of these strings under PYTHONHASHSEED=0, the seed the published tiles were rendered with
_STR_HASH0 = {"round": 2339584977159257404, "con": 7817511081577506573}
_M64 = (1 << 64) - 1


def _hash0(key):
    """CPython's tuple hash (xxHash lanes) of key as it is under PYTHONHASHSEED=0, in any process:
    strings take their fixed seed-0 hash, numbers their own (seed-independent) hash."""
    acc = 2870177450012600261
    for x in key:
        lane = (_STR_HASH0[x] if isinstance(x, str) else hash(x)) & _M64
        acc = (acc + lane * 14029467366897019727) & _M64
        acc = ((acc << 31) | (acc >> 33)) & _M64
        acc = (acc * 11400714785074694791) & _M64
    acc = (acc + (len(key) ^ (2870177450012600261 ^ 3527539))) & _M64
    h = acc - (1 << 64) if acc >> 63 else acc
    return 1546275796 if h == -1 else h


def _rng(*key):
    return np.random.default_rng(abs(_hash0(key)) % (2 ** 32))


def _tone(ramp, t):
    n = LEN[ramp]
    t = np.clip(t, 0, n - 1).astype(np.int32)
    return (BASE[ramp] + t).astype(np.uint16)


def _outline(mask, idx, ramp):
    """Dark 1 px selective outline on the outer boundary of mask (drawn inside)."""
    pad = np.pad(mask, 1)
    edge = mask & ~(pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:])
    idx[edge] = BASE[ramp]
    return idx


def round_tree(h, r, kind, var):
    """Deciduous / orchard / shrub: lumpy ellipsoid crown on a trunk."""
    ramp = {0: "decid", 2: "fruit", 3: "fruit", 4: "decid"}[kind]
    rng = _rng("round", h, r, kind, var)
    rx = max(1.6, r * K * (1.12 if kind == 4 else 1.0))   # crown half width in px
    crown_h_m = min(h * (0.74 if kind == 0 else 0.72), 2.7 * r)
    if kind == 4:
        crown_h_m = max(crown_h_m, h * 0.78)
    elif kind == 0:
        # a tall tree with a narrow crown is a poplar or a lime avenue tree, not a ball on a pole: the
        # crown takes at least 68 % of the height and stretches into a column
        crown_h_m = max(crown_h_m, h * 0.68)
    ry = max(1.6, crown_h_m * 0.5 * KH * 1.04)   # crown half height in px
    trunk_px = max(1, int(round((h - crown_h_m) * KH)))
    W = int(math.ceil(2 * rx)) + 5
    Hh = int(math.ceil(2 * ry)) + trunk_px + 4
    cx = W / 2.0
    cy = 2 + ry
    yy, xx = np.mgrid[0:Hh, 0:W] + 0.5
    # crown as union of lumps
    n_lumps = int(np.clip(3 + (rx * ry) / 14, 4, 26))
    mask = np.zeros((Hh, W), bool)
    shade = np.full((Hh, W), -9.0)
    lumps = [(cx, cy, rx * 0.82, ry * 0.82)]
    for _ in range(n_lumps):
        ang = rng.uniform(0, 2 * math.pi)
        rad = math.sqrt(rng.uniform(0.15, 1.0))
        lr = rng.uniform(0.32, 0.5)
        lumps.append((cx + math.cos(ang) * rad * rx * (1 - lr * 0.8), cy + math.sin(ang) * rad * ry * (1 - lr * 0.8),
                      rx * lr, ry * lr))
    for (lx, ly, ax, ay) in lumps:
        dx = (xx - lx) / ax
        dy = (yy - ly) / ay
        d2 = dx * dx + dy * dy
        inside = d2 <= 1.0
        nz = np.sqrt(np.clip(1 - d2, 0, 1))
        # global sphere normal blended with lump normal -> clumpy foliage
        gx = (xx - cx) / rx
        gy = (yy - cy) / ry
        gz = np.sqrt(np.clip(1 - gx * gx - gy * gy, 0, 1))
        nx_ = 0.72 * dx + 0.28 * gx
        ny_ = 0.72 * dy + 0.28 * gy
        nz_ = 0.72 * nz + 0.28 * gz
        ln = np.sqrt(nx_ ** 2 + ny_ ** 2 + nz_ ** 2) + 1e-9
        lam = (nx_ * L[0] + ny_ * L[1] + nz_ * L[2]) / ln
        upd = inside & ((~mask) | (lam > shade))
        shade[upd] = lam[upd]
        mask |= inside
    n = LEN[ramp]
    t = 0.4 + (shade + 0.25) * (n - 0.9)
    # leaf speckle
    t += (rng.random(t.shape) < 0.10) * 1.0 - (rng.random(t.shape) < 0.07) * 1.0
    # bottom of crown darker (self shadow)
    t -= np.clip((yy - cy) / ry, 0, 1) * 1.2
    if kind == 4:
        t -= 0.9
    idx = np.full((Hh, W), TRANSPARENT, np.uint16)
    idx[mask] = _tone(ramp, np.round(t[mask]))
    idx = _outline(mask, idx, ramp)
    # trunk
    ty0 = int(cy + ry * 0.55)
    ax = int(round(cx - 0.5))
    ay = min(Hh - 1, int(round(cy + ry)) + trunk_px)
    tw = 2 if rx > 7 else 1
    for y in range(ty0, ay + 1):
        if not mask[y, ax] or y > cy + ry * 0.7:
            idx[y, ax - tw // 2:ax - tw // 2 + tw] = BASE["trunk"] + (1 if tw == 2 else 0)
            if tw == 2:
                idx[y, ax - tw // 2 + 1] = BASE["trunk"]
    return idx, ax, ay


def conifer(h, r, var):
    rng = _rng("con", h, r, var)
    rx = max(2.0, min(r, 0.2 * h + 1.0) * K)
    crown_m = h * 0.82
    hp = crown_m * KH
    trunk_px = max(1, int(round((h - crown_m) * KH)))
    W = int(math.ceil(2 * rx)) + 5
    Hh = int(math.ceil(hp)) + trunk_px + 5
    cx = W / 2.0
    top = 2.0
    base = top + hp
    yy, xx = np.mgrid[0:Hh, 0:W] + 0.5
    tiers = int(np.clip(round(h / 3.5), 3, 9))
    mask = np.zeros((Hh, W), bool)
    t = np.zeros((Hh, W))
    for i in range(tiers):
        f0 = i / tiers
        f1 = (i + 1.35) / tiers
        y0 = top + f0 * hp * 0.9
        y1 = min(base, top + f1 * hp)
        wmax = rx * min(1.0, (i + 1.4) / tiers) * rng.uniform(0.92, 1.05)
        frac = np.clip((yy - y0) / max(1e-6, y1 - y0), 0, 1)
        half = wmax * (0.18 + 0.82 * frac)
        # jagged edge
        jag = (np.sin(yy * 2.1 + i * 1.7 + var) > 0.3) * 0.8
        inside = (yy >= y0) & (yy <= y1) & (np.abs(xx - cx) <= half - jag)
        dx = (xx - cx) / np.maximum(half, 1)
        tone = 3.4 - dx * 1.8 - frac * 1.0
        mask |= inside
        t[inside] = tone[inside]
    t += (rng.random(t.shape) < 0.08) * 1.0
    idx = np.full((Hh, W), TRANSPARENT, np.uint16)
    idx[mask] = _tone("conifer", np.round(t[mask]))
    idx = _outline(mask, idx, "conifer")
    ax = int(round(cx - 0.5))
    ay = min(Hh - 1, int(round(base)) + trunk_px)
    for y in range(int(base) - 1, ay + 1):
        idx[y, ax] = BASE["trunk"] + 1
    return idx, ax, ay


def get(kind, h, r, var):
    hq = int(round(h))
    rq = round(r * 2) / 2
    key = (kind, hq, rq, var % 3)
    sp = _cache.get(key)
    if sp is None:
        if kind == 1:
            sp = conifer(hq, rq, var % 3)
        else:
            sp = round_tree(hq, rq, kind, var % 3)
        _cache[key] = sp
    return sp


if __name__ == "__main__":
    from PIL import Image
    from palette import PAL
    rows = []
    sheet = np.full((180, 900), BASE["meadow"] + 3, np.uint16)
    x = 5
    for kind, h, r in [(0, 8, 2.5), (0, 15, 4), (0, 25, 6), (0, 32, 7.5), (1, 12, 2.5), (1, 25, 3.5), (1, 38, 4.5),
                       (2, 6, 2.5), (2, 8, 3.5), (3, 3, 1.5), (0, 20, 5)]:
        idx, ax, ay = get(kind, h, r, 1)
        hh, ww = idx.shape
        y0 = 170 - ay
        sub = sheet[y0:y0 + hh, x:x + ww]
        m = idx != TRANSPARENT
        sub[m] = idx[m]
        x += ww + 6
    img = PAL[sheet]
    Image.fromarray(img).resize((900 * 4, 180 * 4), Image.NEAREST).save(WORK / "sprites.png")
