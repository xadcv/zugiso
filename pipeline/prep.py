"""Derive render-ready attributes from the raw sources.

- trees.npz      tree positions (a, b), ground z, height, crown radius, kind
- roofs          per roof surface colour family sampled from SWISSIMAGE -> bldg_render.npz
- land.pkl       land-cover polygons with class and stripe direction, plus rail tracks
- crop2.u8       2 m farmland colour family raster from SWISSIMAGE
- struct.npz     walls, bridges and jetties as extruded triangle meshes
- mask2.u8       canton mask on the 2 m terrain grid
"""
import json
import math
import pickle

import mapbox_earcut as earcut
import numba as nb
import numpy as np
import shapely
from rasterio import features
from rasterio.transform import from_origin
from scipy import ndimage as ndi

from common import E0, N0, WORK, canton_lv95
from fetch_rasters import GX0, GY0, open_mm
from palette import RAMP_ID

ROOF_RAMPS = ["r_red", "r_brown", "r_slate", "r_light", "r_green", "r_solar", "r_white", "r_copper", "r_glass"]


def dtm_at(dtm, E, N):
    c = (E - GX0) / 2.0 - 0.5
    r = (GY0 - N) / 2.0 - 0.5
    c0 = np.clip(np.floor(c).astype(int), 0, dtm.shape[1] - 2)
    r0 = np.clip(np.floor(r).astype(int), 0, dtm.shape[0] - 2)
    fc = np.clip(c - c0, 0, 1)
    fr = np.clip(r - r0, 0, 1)
    v = (dtm[r0, c0] * (1 - fc) * (1 - fr) + dtm[r0, c0 + 1] * fc * (1 - fr) +
         dtm[r0 + 1, c0] * (1 - fc) * fr + dtm[r0 + 1, c0 + 1] * fc * fr)
    return v


def img_at(img, E, N):
    c = np.clip(((E - GX0)).astype(int), 0, img.shape[1] - 1)
    r = np.clip(((GY0 - N)).astype(int), 0, img.shape[0] - 1)
    return img[r, c].astype(np.float32)


def prep_trees(dtm):
    T = np.load(WORK / "trees_raw.npy")
    E, N, h, r, bright, peaked, lc, gmr, blue = T.T
    score = (60 - bright) / 14 + (peaked - 0.27) / 0.09
    kind = np.zeros(len(T), np.uint8)
    kind[(score > 0.4) & (h > 6)] = 1
    farmland = (lc == 9) | (lc == 14)
    kind[farmland & (h < 12) & (kind == 0)] = 2
    kind[(h < 4.5) & (kind != 1)] = 3
    kind[(lc == 18) & (kind == 0)] = 4
    z = dtm_at(dtm, E, N)
    np.savez_compressed(WORK / "trees.npz", a=(E - E0).astype(np.float32), b=(N - N0).astype(np.float32),
                        z=z.astype(np.float32), h=h.astype(np.float32), r=r.astype(np.float32), kind=kind)
    print("trees", len(T), np.bincount(kind))


def classify_pitched(rgb):
    R, G, B = rgb
    V = max((R + G + B) / 3, 25.0)
    rb, rg = (R - B) / V, (R - G) / V
    if rb > 0.15 and rg > 0.06:
        return "r_red"
    if rb > 0.06:
        return "r_brown"
    if B > R + 4 and V < 90:
        return "r_solar"
    if G > R + 6 and G > B + 3:
        return "r_green"
    return "r_slate" if V < 105 else "r_light"


def classify_flat(rgb):
    R, G, B = rgb
    V = (R + G + B) / 3
    if B > R + 5 and V < 95:
        return "r_solar"
    if G > R + 6 and G > B + 3:
        return "r_green"
    if (R - B) / max(V, 25) > 0.15:
        return "r_red"
    if V > 160:
        return "r_white"
    if V > 95:
        return "r_light"
    return "r_slate"


@nb.njit(cache=True)
def _roof_raster(P, pl, r0, c0, idm, zb):
    """Topmost roof plane id per 1 m pixel; P holds triangle corners in pixel space (col, row, z)."""
    H, W = idm.shape
    for t in range(P.shape[0]):
        x0, y0, z0 = P[t, 0, 0] - c0, P[t, 0, 1] - r0, P[t, 0, 2]
        x1, y1, z1 = P[t, 1, 0] - c0, P[t, 1, 1] - r0, P[t, 1, 2]
        x2, y2, z2 = P[t, 2, 0] - c0, P[t, 2, 1] - r0, P[t, 2, 2]
        den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(den) < 1e-9:
            continue
        ca = max(int(math.floor(min(x0, x1, x2))), 0)
        cb = min(int(math.ceil(max(x0, x1, x2))), W - 1)
        ra = max(int(math.floor(min(y0, y1, y2))), 0)
        rb = min(int(math.ceil(max(y0, y1, y2))), H - 1)
        for r in range(ra, rb + 1):
            py = r + 0.5
            for c in range(ca, cb + 1):
                px = c + 0.5
                w0 = ((y1 - y2) * (px - x2) + (x2 - x1) * (py - y2)) / den
                w1 = ((y2 - y0) * (px - x2) + (x0 - x2) * (py - y2)) / den
                w2 = 1.0 - w0 - w1
                if w0 < -1e-6 or w1 < -1e-6 or w2 < -1e-6:
                    continue
                z = w0 * z0 + w1 * z1 + w2 * z2
                if z > zb[r, c]:
                    zb[r, c] = z
                    idm[r, c] = pl[t]


def prep_pv(img, p, plane, roof, npl, flat_pl):
    """Per-pixel photovoltaic arrays on roofs from SWISSIMAGE (1 m).

    A roof pixel is a panel candidate when it is dark and blue-leaning (V < 75, B >= R + 3).
    Planes where candidates cover 80 % or more are uniformly dark roofs (slate, eternit, shade)
    and keep their plane-level colour. A 3x3 opening drops parapet shadow lines; then each
    array of 8 m2 or more must look like modules: mean V >= 33 (deep shade is darker),
    mean B - R >= 6 (dark roofing is neutral) and some module texture. An array on a flat
    roof with roof 3.5 m higher within 4 m is shade cast by that roof and is dropped.
    Writes pv1.bits (bit-packed on the img1 grid) and returns per plane: roof pixels,
    panel pixels, and the mean colour of the non-panel pixels.
    """
    P = p[roof].copy()
    P[:, :, 0] += E0 - GX0
    P[:, :, 1] = GY0 - (P[:, :, 1] + N0)
    c0 = max(int(P[:, :, 0].min()) - 2, 0)
    r0 = max(int(P[:, :, 1].min()) - 2, 0)
    c1 = min(int(P[:, :, 0].max()) + 3, img.shape[1])
    r1 = min(int(P[:, :, 1].max()) + 3, img.shape[0])
    idm = np.full((r1 - r0, c1 - c0), -1, np.int32)
    zb = np.full(idm.shape, -1e9, np.float32)
    _roof_raster(P, plane[roof].astype(np.int32), r0, c0, idm, zb)
    rr, cc = np.nonzero(idm >= 0)
    rgb = img[rr + r0, cc + c0].astype(np.int16)
    R, G, B = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    cand = ((R + G + B) < 225) & (B >= R + 3)
    pid = idm[rr, cc]
    npix = np.bincount(pid, minlength=npl)
    ncand = np.bincount(pid[cand], minlength=npl)
    uniform = ncand >= 0.8 * np.maximum(npix, 1)
    m = np.zeros(idm.shape, bool)
    keep = cand & ~uniform[pid]
    m[rr[keep], cc[keep]] = True
    m = ndi.binary_opening(m, np.ones((3, 3), bool))
    lab, n = ndi.label(m)
    # per-array colour statistics
    qr, qc = np.nonzero(lab)
    ql = lab[qr, qc]
    q = img[qr + r0, qc + c0].astype(np.float32)
    qv = q.mean(1)
    tex = np.zeros(len(qr), np.float32)
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nb_ = img[np.clip(qr + r0 + dr, 0, img.shape[0] - 1), np.clip(qc + c0 + dc, 0, img.shape[1] - 1)]
        tex += np.abs(nb_.astype(np.float32).mean(1) - qv) / 4
    cnt = np.bincount(ql, minlength=n + 1).astype(np.float64)
    den = np.maximum(cnt, 1)
    mv = np.bincount(ql, qv, minlength=n + 1) / den
    mbr = np.bincount(ql, q[:, 2] - q[:, 0], minlength=n + 1) / den
    mtex = np.bincount(ql, tex, minlength=n + 1) / den
    ok = (cnt >= 8) & (mv >= 33) & (mbr >= 6) & (mtex >= 5)
    ok[0] = False
    # shade cast by a higher roof next to the array
    shade = 0
    for i, sl in enumerate(ndi.find_objects(lab)):
        if sl is None or not ok[i + 1]:
            continue
        ra, rb = max(sl[0].start - 4, 0), min(sl[0].stop + 4, lab.shape[0])
        ca, cb = max(sl[1].start - 4, 0), min(sl[1].stop + 4, lab.shape[1])
        me = lab[ra:rb, ca:cb] == i + 1
        pls = idm[ra:rb, ca:cb][me]
        if flat_pl[pls].mean() < 0.5:
            continue
        ring = ndi.binary_dilation(me, iterations=4) & ~me & (idm[ra:rb, ca:cb] >= 0)
        if ring.any():
            z = zb[ra:rb, ca:cb]
            if z[ring].max() > np.median(z[me]) + 3.5:
                ok[i + 1] = False
                shade += 1
    m = ok[lab]
    del lab, zb
    pv = m[rr, cc]
    npv = np.bincount(pid[pv], minlength=npl)
    rest = ~pv
    acc = np.zeros((npl, 3))
    for k in range(3):
        acc[:, k] = np.bincount(pid[rest], rgb[rest, k].astype(np.float64), minlength=npl)
    nrest = np.bincount(pid[rest], minlength=npl)
    full = np.zeros(img.shape[:2], bool)
    full[r0:r1, c0:c1] = m
    np.packbits(full, axis=1).tofile(WORK / "pv1.bits")
    print("pv arrays", int(ok.sum()), "of", n, "(", shade, "in shade of a higher roof );",
          int(m.sum()), "m2 on", int((npv > 0).sum()), "planes;", int(uniform.sum()), "uniform dark planes")
    return npix, npv, acc / np.maximum(nrest, 1)[:, None], nrest


def prep_roofs(img):
    d = np.load(WORK / "bldg.npz")
    verts, tris, tri_k, tri_s, tri_b, tri_n = d["verts"], d["tris"], d["tri_k"], d["tri_s"], d["tri_b"], d["tri_n"]
    p = verts[tris].astype(np.float64)
    # planes: group triangles of one building by quantised normal and offset
    n = tri_n.astype(np.float64)
    off = (n * p.mean(1)).sum(1)
    key = np.stack([tri_b, tri_k.astype(np.int64), np.round(n[:, 0] * 25), np.round(n[:, 1] * 25),
                    np.round(n[:, 2] * 25), np.round(off / 0.4)], 1).astype(np.int64)
    _, plane = np.unique(key, axis=0, return_inverse=True)
    plane = plane.ravel().astype(np.int32)
    np.save(WORK / "tri_plane.npy", plane)
    roof = tri_k == 0
    c = p[roof].mean(1)
    pts = [c] + [0.5 * c + 0.5 * p[roof][:, i] for i in range(3)]
    area = 0.5 * np.linalg.norm(np.cross(p[roof][:, 1] - p[roof][:, 0], p[roof][:, 2] - p[roof][:, 0]), axis=1)
    npl = plane.max() + 1
    acc = np.zeros((npl, 3))
    w = np.zeros(npl)
    for q in pts:
        col = img_at(img, q[:, 0] + E0, q[:, 1] + N0)
        np.add.at(acc, plane[roof], col * area[:, None])
        np.add.at(w, plane[roof], area)
    pmean = acc / np.maximum(w, 1e-9)[:, None]
    flat_pl = np.zeros(npl, bool)
    flat_pl[plane[roof]] = n[roof, 2] > 0.985
    npix, npv, rest_mean, nrest = prep_pv(img, p, plane, roof, npl, flat_pl)
    # colour of the roofing itself: leave the panel pixels out where the raster found them
    part = (npv > 0) & (nrest >= 10)
    pmean[part] = rest_mean[part]
    flat_t = n[:, 2] > 0.985
    # building-level colour of pitched roofs
    nb = tri_b.max() + 1
    bacc = np.zeros((nb, 3))
    bw = np.zeros(nb)
    pit = roof & ~flat_t
    np.add.at(bacc, tri_b[pit], pmean[plane[pit]] * area[(~flat_t)[roof]][:, None])
    np.add.at(bw, tri_b[pit], area[(~flat_t)[roof]])
    bmean = bacc / np.maximum(bw, 1e-9)[:, None]
    bfam = [classify_pitched(m) for m in bmean]
    pl_fam = {}
    for t in np.nonzero(roof)[0]:
        pl = plane[t]
        if pl in pl_fam:
            continue
        # planes mostly under panels read as panels; elsewhere the pixel raster draws them,
        # and the plane takes the colour of what is around the panels
        if npix[pl] >= 20 and npv[pl] >= 0.6 * npix[pl]:
            pl_fam[pl] = "r_solar"
            continue
        col = pmean[pl]
        if flat_t[t]:
            f = classify_flat(col)
            pl_fam[pl] = "r_slate" if (f == "r_solar" and npv[pl] > 0) else f
        else:
            f = classify_pitched(col)
            if f == "r_solar" and npv[pl] > 0:
                f = "r_slate"
            pl_fam[pl] = f if f in ("r_solar", "r_green") else bfam[tri_b[t]]
    ns = tri_s.max() + 1
    surf_ramp = np.full(ns, RAMP_ID["r_slate"], np.int16)
    for t in np.nonzero(roof)[0]:
        surf_ramp[tri_s[t]] = RAMP_ID[pl_fam[plane[t]]]
    np.save(WORK / "surf_ramp.npy", surf_ramp)
    from collections import Counter
    print("roof families (planes)", Counter(pl_fam.values()))


def crop_family(rgb):
    """Vectorised farmland colour family: 0 lush, 1 meadow, 2 hay, 3 wheat, 4 plough."""
    R, G, B = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    V = (R + G + B) / 3
    out = np.ones(R.shape, np.uint8)
    green = G - np.maximum(R, B)
    out[(green > 18) & (V < 95)] = 0
    out[(green > 6) & (green <= 18)] = 1
    out[(green <= 6) & (R > B + 18) & (V >= 105)] = 3
    out[(green <= 6) & (R > B + 18) & (V < 105)] = 4
    out[(green <= 6) & (green > -4) & (R <= B + 18) & (V >= 100)] = 2
    return out


def prep_crop(img):
    H, W = img.shape[0] // 2, img.shape[1] // 2
    out = np.zeros((H, W), np.uint8)
    step = 1000
    for r0 in range(0, H, step):
        blk = img[2 * r0:2 * (r0 + step)].astype(np.float32)
        blk = blk.reshape(blk.shape[0] // 2, 2, W, 2, 3).mean((1, 3))
        for k in range(3):
            blk[..., k] = ndi.uniform_filter(blk[..., k], 5)
        fam = crop_family(blk)
        fam = ndi.median_filter(fam, 5)
        out[r0:r0 + step] = fam
    out.tofile(WORK / "crop2.u8")
    print("crop families", np.bincount(out.ravel(), minlength=5))


def prep_land(dtm):
    av = pickle.load(open(WORK / "av.pkl", "rb"))
    polys, cls, ang = [], [], []
    for a, w in av["land"]:
        g = shapely.from_wkb(w)
        polys.append(g)
        cls.append(a)
        if a in (8, 9, 10):
            mrr = g.minimum_rotated_rectangle
            xy = np.asarray(mrr.exterior.coords)
            e1 = xy[1] - xy[0]
            e2 = xy[2] - xy[1]
            e = e1 if np.hypot(*e1) > np.hypot(*e2) else e2
            ang.append(math.atan2(e[1], e[0]))
        else:
            ang.append(0.0)
    # rail tracks: sleepers (code 100) + two rails (101)
    for a, kind, w in av["eo"]:
        if a == 29 and kind == "line":
            ln = shapely.from_wkb(w)
            if ln.length < 1:
                continue
            xy = np.asarray(ln.coords)
            e = xy[-1] - xy[0]
            angle = math.atan2(e[1], e[0])
            polys.append(ln.buffer(1.3, cap_style="flat"))
            cls.append(100)
            ang.append(angle)
            for off in (-0.72, 0.72):
                try:
                    rl = ln.offset_curve(off)
                except Exception:
                    continue
                polys.append(rl.buffer(0.2, cap_style="flat"))
                cls.append(101)
                ang.append(angle)
    pickle.dump({"wkb": [shapely.to_wkb(p) for p in polys], "cls": np.array(cls, np.int16),
                 "ang": np.array(ang, np.float32)}, open(WORK / "land.pkl", "wb"))
    print("land polygons", len(polys))


def extrude(poly, z0, z1):
    """Prism triangles for polygon from z0 to z1 (top + sides)."""
    V, T = [], []
    polys = [poly] if poly.geom_type == "Polygon" else list(poly.geoms)
    for p in polys:
        if p.is_empty or p.area < 0.05:
            continue
        rings = [np.asarray(p.exterior.coords)[:-1]] + [np.asarray(r.coords)[:-1] for r in p.interiors]
        rings = [r for r in rings if len(r) >= 3]
        if not rings:
            continue
        pts = np.concatenate(rings)
        ends = np.cumsum([len(r) for r in rings]).astype(np.uint32)
        idx = earcut.triangulate_float64(pts, ends).reshape(-1, 3)
        base = sum(len(v) for v in V)
        V.append(np.column_stack([pts, np.full(len(pts), z1)]))
        T.append(idx + base)
        for ring in rings:
            n = len(ring)
            base = sum(len(v) for v in V)
            top = np.column_stack([ring, np.full(n, z1)])
            bot = np.column_stack([ring, np.full(n, z0)])
            V.append(np.concatenate([top, bot]))
            i = np.arange(n)
            j = (i + 1) % n
            T.append(np.stack([base + i, base + j, base + n + j], 1))
            T.append(np.stack([base + i, base + n + j, base + n + i], 1))
    if not V:
        return None, None
    return np.concatenate(V), np.concatenate(T)


def prep_struct(dtm, chm):
    av = pickle.load(open(WORK / "av.pkl", "rb"))
    canton = canton_lv95()
    V, T, K = [], [], []
    nv = 0
    kinds = {0: 0, 22: 1, 6: 2}   # Mauer, Landungssteg, Bruecke
    for a, kind, w in av["eo"]:
        if a not in kinds or kind != "area":
            continue
        g = shapely.from_wkb(w)
        if g.is_empty or not canton.intersects(g):
            continue
        k = kinds[a]
        if k == 0 and g.area > 400:
            continue
        rp = g.representative_point()
        xs, ys = np.asarray(g.exterior.coords).T if g.geom_type == "Polygon" else (np.array([rp.x]), np.array([rp.y]))
        ground = dtm_at(dtm, np.append(xs, rp.x), np.append(ys, rp.y))
        cc = np.clip(((np.append(xs, rp.x) - GX0)).astype(int), 0, chm.shape[1] - 1)
        rr = np.clip(((GY0 - np.append(ys, rp.y))).astype(int), 0, chm.shape[0] - 1)
        top = chm[rr, cc].astype(np.float32) / 10
        if k == 0:
            hgt = float(np.clip(np.median(top), 0.6, 2.0))
            z0, z1 = float(ground.min()) - 0.3, float(np.median(ground)) + hgt
        elif k == 1:
            z1 = float(np.median(ground)) + 0.8
            z0 = z1 - 0.6
        else:
            deck = ground + top
            z1 = float(np.median(deck))
            if z1 - float(ground.min()) < 1.0:
                continue
            z0 = z1 - 1.0
        v, t = extrude(g, z0, z1)
        if v is None:
            continue
        v[:, 0] -= E0
        v[:, 1] -= N0
        V.append(v)
        T.append(t + nv)
        K.append(np.full(len(t), k, np.uint8))
        nv += len(v)
    verts = np.concatenate(V).astype(np.float32)
    tris = np.concatenate(T).astype(np.int32)
    kind = np.concatenate(K)
    p = verts[tris].astype(np.float64)
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    ln = np.linalg.norm(n, axis=1)
    good = ln > 1e-9
    n = n[good] / ln[good, None]
    np.savez_compressed(WORK / "struct.npz", verts=verts, tris=tris[good], kind=kind[good], n=n.astype(np.float32))
    print("structures", np.bincount(kind[good]), "tris")


def prep_mask():
    canton = canton_lv95()
    H, W = open_mm("dtm2").shape
    tr = from_origin(GX0, GY0, 2.0, 2.0)
    m = features.rasterize([(canton, 1)], out_shape=(H, W), transform=tr, fill=0, dtype=np.uint8)
    m.tofile(WORK / "mask2.u8")
    print("mask cells", m.sum(), m.sum() * 4 / 1e6, "km2")


if __name__ == "__main__":
    import sys
    dtm = open_mm("dtm2")
    img = open_mm("img1")
    chm = open_mm("chm1")
    steps = sys.argv[1:] or ["mask", "trees", "roofs", "crop", "land", "struct"]
    if "mask" in steps:
        prep_mask()
    if "trees" in steps:
        prep_trees(dtm)
    if "roofs" in steps:
        prep_roofs(img)
    if "crop" in steps:
        prep_crop(img)
    if "land" in steps:
        prep_land(dtm)
    if "struct" in steps:
        prep_struct(dtm, chm)
