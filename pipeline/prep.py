"""Derive render-ready attributes from the raw sources.

- trees.npz      tree positions (a, b), ground z, height, crown radius, kind
- roofs          per roof surface colour family sampled from SWISSIMAGE -> bldg_render.npz
- land.pkl       land-cover polygons with class and stripe direction, plus rail tracks
- crop2.u8       2 m farmland colour family raster from SWISSIMAGE
- struct.npz     walls, bridges and jetties as extruded triangle meshes; bridges.pkl the deck heights
- decktop.pkl    ground classes on the bridge decks; under.pkl those of the terrain under raised decks
- mask2.u8       canton mask on the 2 m terrain grid
- lakebed.npz    swissBATHY3D lake-bed heights at the terrain nodes along the canton edge
- dtm2.f32       graded in place to the swissTLM3D carriageways near bridges (original: dtm2.orig.f32)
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
    import galleries
    z = galleries.tree_z(E, N, z)          # on a gallery's slab, not on the road cut under it
    # the terrain model has no bridges, so the canopy model reads a deck as vegetation: drop crowns
    # inside a bridge outline (1 m around it) that do not rise 3 m clear of the deck
    bp = WORK / "bridges.pkl"
    # lc is the survey land class + 1 (trees.py). On railway land (5): catenary portals, signal gantries
    # and platform roofs read as crowns; on platforms and under shelters nothing grows either
    keep = ~((lc == 5) & (h < 12))
    av = pickle.load(open(WORK / "av.pkl", "rb"))
    for a, typ, w in av["eo"]:
        if a in (7, 11) and typ == "area":
            g = shapely.from_wkb(w).buffer(0.5)
            x0, y0, x1, y1 = g.bounds
            near = np.nonzero((E >= x0) & (E <= x1) & (N >= y0) & (N <= y1))[0]
            if len(near):
                keep[near[shapely.contains_xy(g, E[near], N[near]) & (h[near] < 15)]] = False
    if bp.exists():
        for w, c in pickle.load(open(bp, "rb")):
            g = shapely.from_wkb(w).buffer(1.0)
            x0, y0, x1, y1 = g.bounds
            near = np.nonzero((E >= x0) & (E <= x1) & (N >= y0) & (N <= y1))[0]
            if not len(near):
                continue
            inn = near[shapely.contains_xy(g, E[near], N[near])]
            deck = deck_z(c, E[inn], N[inn])
            keep[inn[z[inn] + h[inn] < deck + 3.0]] = False
    # sign gantries and lane-signal portals read as crowns over the motorway: nothing grows on its lanes
    tp = WORK / "tlm_roads.pkl"
    if tp.exists():
        _, cols, geom = pickle.load(open(tp, "rb"))
        bands = []
        for i, w in enumerate(geom):
            art = cols["OBJEKTART"][i]
            if art not in ("Autobahn", "Ausfahrt", "Einfahrt"):
                continue
            g = shapely.force_2d(shapely.from_wkb(w))
            for part in getattr(g, "geoms", [g]):
                if art == "Autobahn":       # the TLM axis runs along the left edge of the lanes
                    bands.append(part.buffer(1.2, single_sided=True).union(part.buffer(-13.0, single_sided=True)))
                else:
                    bands.append(part.buffer(3.5, cap_style="flat"))
        if bands:
            mw = shapely.union_all(bands)
            shapely.prepare(mw)
            on = shapely.contains_xy(mw, E, N) & (h < 16)
            print("crowns on motorway lanes dropped", int((on & keep).sum()))
            keep &= ~on
    # roofs on pillars (platform and bus canopies, carports, open sheds), halls missing from the survey and
    # buildings under construction are not in the survey's building class, so trees.py does not mask them and
    # the canopy model reads their eaves, columns and flat roofs as crowns: drop crowns within 1.5 m of a raised
    # swissBUILDINGS3D roof that do not rise 2.5 m above the roof there (its plane, clipped to the triangle)
    B = np.load(WORK / "bldg.npz")
    rt = np.nonzero(B["tri_k"] == 0)[0]
    Q3 = B["verts"][B["tris"][rt]].astype(np.float64)
    Q2 = Q3[:, :, :2]
    ta, tb_ = E - E0, N - N0
    pi, ti = shapely.STRtree(shapely.polygons(np.concatenate([Q2, Q2[:, :1]], 1))).query(
        shapely.points(ta, tb_), predicate="dwithin", distance=1.5)
    Q = Q3[ti]
    nrm = np.cross(Q[:, 1] - Q[:, 0], Q[:, 2] - Q[:, 0])
    flat = np.abs(nrm[:, 2]) > 1e-6
    zr = Q[:, 0, 2] - (nrm[:, 0] * (ta[pi] - Q[:, 0, 0]) + nrm[:, 1] * (tb_[pi] - Q[:, 0, 1])) / np.where(flat, nrm[:, 2], 1.0)
    zr = np.clip(np.where(flat, zr, Q[:, :, 2].max(1)), Q[:, :, 2].min(1), Q[:, :, 2].max(1))
    low = np.unique(pi[(z[pi] + h[pi] < zr + 2.5) & (zr > z[pi] + 1.5)])
    pillars = int(keep[low].sum())
    keep[low] = False
    print("crowns at roofs on pillars and eaves dropped", pillars)
    print("trees on bridge decks, railway land, platforms, shelters and lanes dropped", int((~keep).sum()))
    E, N, h, r, kind, z = E[keep], N[keep], h[keep], r[keep], kind[keep], z[keep]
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


def extrude(poly, z0, z1, dense=False):
    """Prism triangles for polygon from z0 to z1 (top + sides). dense: triangulate with every vertex kept
    (constrained Delaunay), so a top that is later bent follows the densified outline."""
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
        if dense:
            look = {(float(x), float(y)): i for i, (x, y) in enumerate(pts)}
            tri = shapely.get_coordinates(shapely.get_parts(shapely.constrained_delaunay_triangles(p)))
            tri = tri.reshape(-1, 4, 2)[:, :3]
            idx = np.array([[look.get((float(x), float(y)), -1) for x, y in t] for t in tri], np.int64).reshape(-1, 3)
            idx = idx[(idx >= 0).all(1)]
            a_, b_, c_ = pts[idx[:, 0]], pts[idx[:, 1]], pts[idx[:, 2]]
            flip = (b_[:, 0] - a_[:, 0]) * (c_[:, 1] - a_[:, 1]) - (b_[:, 1] - a_[:, 1]) * (c_[:, 0] - a_[:, 0]) < 0
            idx[flip] = idx[flip][:, ::-1]                  # counter-clockwise: the top faces up
        else:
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


def deck_plane(g, dtm, chm):
    """Robust plane z = c0 + c1 (E - Em) + c2 (N - Nm) through the surface model (terrain + canopy height)
    on a 1 m grid inside a bridge outline: the deck is the top surface there. Cars, trains, masts and
    overhanging crowns sit above it, gaps and abutment slopes below; both drop out as outliers.
    Returns (c0, c1, c2, Em, Nm) or None."""
    gi = g.buffer(-0.6)
    if gi.is_empty or gi.area < 4.0:
        gi = g
    x0, y0, x1, y1 = gi.bounds
    xs, ys = np.meshgrid(np.arange(math.floor(x0) + 0.5, x1, 1.0), np.arange(math.floor(y0) + 0.5, y1, 1.0))
    xs, ys = xs.ravel(), ys.ravel()
    inn = shapely.contains_xy(gi, xs, ys)
    xs, ys = xs[inn], ys[inn]
    if len(xs) < 8:
        return None
    cc = np.clip((xs - GX0).astype(int), 0, chm.shape[1] - 1)
    rr = np.clip((GY0 - ys).astype(int), 0, chm.shape[0] - 1)
    zs = dtm_at(dtm, xs, ys) + chm[rr, cc].astype(np.float64) / 10
    xm, ym = xs.mean(), ys.mean()
    A = np.column_stack([np.ones(len(xs)), xs - xm, ys - ym])
    keep = np.ones(len(xs), bool)
    c = np.array([np.median(zs), 0.0, 0.0])
    for _ in range(5):
        if keep.sum() < 6:
            break
        c = np.linalg.lstsq(A[keep], zs[keep], rcond=None)[0]
        res = zs - A @ c
        mad = np.median(np.abs(res[keep] - np.median(res[keep]))) + 1e-3
        keep = np.abs(res) < max(0.35, 2.5 * 1.4826 * mad)
    gmax = 0.07                                       # roads and railways stay below 7 %
    gl = math.hypot(c[1], c[2])
    if gl > gmax:
        c[1:] *= gmax / gl
    return float(c[0]), float(c[1]), float(c[2]), float(xm), float(ym)


def deck_z(c, x, y):
    """Deck height: the plane of c, plus the residual profile of the nearest of the deck's TLM lines where
    it has them (vertical curves on long decks, ramps beside a road)."""
    z = c[0] + c[1] * (np.asarray(x, np.float64) - c[3]) + c[2] * (np.asarray(y, np.float64) - c[4])
    if len(c) > 5 and c[5] is not None:
        pts = shapely.points(np.asarray(x, np.float64), np.asarray(y, np.float64))
        best = np.full(np.shape(z), np.inf)
        add = np.zeros(np.shape(z))
        for q, res in c[5]:
            ln = shapely.LineString(q)
            sq = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(q, axis=0).T))])
            d = shapely.distance(ln, pts)
            r = np.interp(shapely.line_locate_point(ln, pts), sq, res)
            m = d < best - 1e-6
            best = np.where(m, d, best)
            add = np.where(m, r, add)
        z = z + add
    return z


def quads_along(P, z0, z1):
    """Vertical quads along an open polyline P (n x 2) between per-vertex heights z0 and z1."""
    n = len(P)
    top = np.column_stack([P, z1])
    bot = np.column_stack([P, z0])
    V = np.concatenate([top, bot])
    i = np.arange(n - 1)
    T = np.concatenate([np.stack([i, i + 1, n + i + 1], 1), np.stack([i, n + i + 1, n + i], 1)])
    return V, T


def bridge_mesh(g, c, dtm, sub, decks=None):
    """Deck slab following plane c, parapets along edges that stand clear of the ground, piers under long
    spans. Returns list of (verts, tris, kind)."""
    out = []
    thick = 0.6 if sub == 2 else 1.1
    polys = [g] if g.geom_type == "Polygon" else list(g.geoms)
    for p in polys:
        if p.area < 1.0:
            continue
        p = p.simplify(0.15)
        bent = len(c) > 5 and c[5] is not None
        if bent:
            p = p.segmentize(4.0)
        # deck: top and sides, the top following the plane (and the profile of its line)
        v, t = extrude(p, 0.0, 1.0, dense=bent)
        if v is None:
            continue
        zt = deck_z(c, v[:, 0], v[:, 1])
        v[:, 2] = np.where(v[:, 2] > 0.5, zt, zt - thick)
        out.append((v, t, 2))
        # parapets: where the ground 1.5 m outside an edge lies 1.5 m or more below the deck
        ring = np.asarray(p.exterior.coords)
        if not shapely.LinearRing(ring).is_ccw:
            ring = ring[::-1]
        dense = [ring[0]]
        for q0, q1 in zip(ring[:-1], ring[1:]):
            L = math.hypot(*(q1 - q0))
            m = max(1, int(math.ceil(L / 1.5)))
            for j in range(1, m + 1):
                dense.append(q0 + (q1 - q0) * j / m)
        R = np.array(dense)
        d = np.diff(R, axis=0)
        L = np.hypot(d[:, 0], d[:, 1]) + 1e-9
        out_n = np.column_stack([d[:, 1], -d[:, 0]]) / L[:, None]      # ccw ring: outward is right
        mid = (R[:-1] + R[1:]) / 2
        zm = deck_z(c, mid[:, 0], mid[:, 1])
        ox, oy = mid[:, 0] + 1.5 * out_n[:, 0], mid[:, 1] + 1.5 * out_n[:, 1]
        gnd = dtm_at(dtm, ox, oy)
        if decks is not None:                 # a neighbouring deck at about the same height is ground too
            tree, items = decks
            for qi in tree.query(shapely.box(ox.min(), oy.min(), ox.max(), oy.max())):
                g2, c2 = items[qi]
                if g2 is g:
                    continue
                inn = shapely.contains_xy(g2, ox, oy)
                if inn.any():
                    z2 = deck_z(c2, ox[inn], oy[inn])
                    gnd[inn] = np.maximum(gnd[inn], np.where(np.abs(z2 - zm[inn]) < 1.5, z2, gnd[inn]))
        high = (zm - gnd > 1.5) & (L > 0.05)
        hp = 0.9 if sub == 1 else 1.0
        wp = 0.22
        i = 0
        while i < len(high):
            if not high[i]:
                i += 1
                continue
            j = i
            while j + 1 < len(high) and high[j + 1]:
                j += 1
            P = R[i:j + 2]
            # inward offset per vertex (average of adjoining segment normals)
            nn = np.zeros_like(P)
            nn[:-1] += out_n[i:j + 1]
            nn[1:] += out_n[i:j + 1]
            nn /= np.maximum(np.hypot(nn[:, 0], nn[:, 1]), 1e-9)[:, None]
            Pi = P - nn * wp
            zp = deck_z(c, P[:, 0], P[:, 1])
            for Q in (P, Pi):
                v2, t2 = quads_along(Q, zp - 0.05, zp + hp)
                out.append((v2, t2, 3))
            # cap
            n = len(P)
            vc = np.concatenate([np.column_stack([P, zp + hp]), np.column_stack([Pi, zp + hp])])
            k = np.arange(n - 1)
            tc = np.concatenate([np.stack([k, k + 1, n + k + 1], 1), np.stack([k, n + k + 1, n + k], 1)])
            out.append((vc, tc, 3))
            i = j + 1
        # piers: across the long axis of the outline, about every 28 m, where the ground is 3 m or more below
        mrr = p.minimum_rotated_rectangle
        q = np.asarray(mrr.exterior.coords)[:4]
        e0, e1 = q[1] - q[0], q[2] - q[1]
        if np.hypot(*e0) < np.hypot(*e1):
            e0, e1 = e1, e0
            q = np.roll(q, -1, axis=0)
        Lx, Wy = np.hypot(*e0), np.hypot(*e1)
        if Lx < 34.0 or Wy < 3.0 or Lx < 1.8 * Wy:
            continue
        ux, uy = e0 / Lx, e1 / Wy
        ns = int(math.ceil(Lx / 28.0))
        for s_ in range(1, ns):
            cx = q[0] + ux * (Lx * s_ / ns) + uy * (Wy / 2)
            if not p.contains(shapely.Point(*cx)):
                continue
            zc = deck_z(c, cx[0], cx[1]) - thick
            hw = 0.3 * Wy
            corners = np.array([cx - ux * 0.6 - uy * hw, cx + ux * 0.6 - uy * hw, cx + ux * 0.6 + uy * hw,
                                cx - ux * 0.6 + uy * hw])
            gz = float(dtm_at(dtm, corners[:, 0], corners[:, 1]).min())
            if zc - gz < 3.0:
                continue
            v3, t3 = extrude(shapely.Polygon(corners), gz - 0.5, zc + 0.05)
            if v3 is not None:
                out.append((v3, t3, 4))
    return out


def on_deck(g, c, tracks, dtm):
    """True if a track runs on the deck: where it leaves the outline it meets the ground at deck level
    (a track passing under an overpass meets the ground metres below the deck)."""
    x = g.intersection(tracks)
    parts = [x] if x.geom_type == "LineString" else [q for q in getattr(x, "geoms", []) if q.geom_type == "LineString"]
    hits = 0
    for ln in parts:
        if ln.length < 4.0:
            continue
        P = np.asarray(ln.coords)
        for e, f in ((P[0], P[1]), (P[-1], P[-2])):
            d = e - f
            d /= np.hypot(*d) + 1e-9
            q = e + 3.0 * d
            if abs(float(dtm_at(dtm, np.array([q[0]]), np.array([q[1]]))[0]) - deck_z(c, e[0], e[1])) < 2.5:
                hits += 1
    return hits > 0


def grid_at(grid, E, N):
    """Nearest 2 m grid cell (mask, crops) at E, N; outside the grid 0."""
    c = np.floor((np.asarray(E) - GX0) / 2.0).astype(int)
    r = np.floor((GY0 - np.asarray(N)) / 2.0).astype(int)
    ok = (c >= 0) & (c < grid.shape[1]) & (r >= 0) & (r < grid.shape[0])
    out = np.zeros(c.shape, grid.dtype)
    out[ok] = grid[r[ok], c[ok]]
    return out


def long_axis(g):
    """Unit long-axis vector, length, width and the two end midpoints of g's minimum rotated rectangle."""
    q = np.asarray(g.minimum_rotated_rectangle.exterior.coords)[:4]
    e0, e1 = q[1] - q[0], q[2] - q[1]
    if np.hypot(*e0) < np.hypot(*e1):
        q = np.roll(q, -1, axis=0)
        e0, e1 = q[1] - q[0], q[2] - q[1]
    L = float(np.hypot(*e0))
    u = e0 / (L + 1e-9)
    return u, L, float(np.hypot(*e1)), (q[0] + q[3]) / 2, (q[1] + q[2]) / 2


def prep_grade():
    """Terrain graded to the swissTLM3D carriageways near bridges (tlm.grade). The survey original is kept
    in dtm2.orig.f32 and every run starts from it."""
    import shutil
    import tlm
    src, orig = WORK / "dtm2.f32", WORK / "dtm2.orig.f32"
    if not orig.exists():
        shutil.copyfile(src, orig)
    D = open_mm("dtm2", "r+")
    D0 = np.fromfile(orig, np.float32).reshape(D.shape)
    chm = open_mm("chm1")
    mask = np.fromfile(WORK / "mask2.u8", np.uint8).reshape(D.shape)
    lines = tlm.load()
    av = pickle.load(open(WORK / "av.pkl", "rb"))
    zone = tlm.bridge_zone(lines, [shapely.from_wkb(w) for a, kind, w in av["eo"] if a == 6 and kind == "area"],
                           lambda E, N: dtm_at(D0, E, N), canton_lv95())

    def dsm_at(E, N):
        cc = np.clip((E - GX0).astype(int), 0, chm.shape[1] - 1)
        rr = np.clip((GY0 - N).astype(int), 0, chm.shape[0] - 1)
        return dtm_at(D0, E, N) + chm[rr, cc].astype(np.float64) / 10

    G, n = tlm.grade(D0, dsm_at, lines, zone, mask)
    # Zug station's platforms over the street-level hall and the road underpass: the terrain model shows
    # the floor below, so between the raised tracks a platform would sink to it. Nodes inside a platform
    # outline more than 1 m under its upper decile are lifted to that level.
    import sites
    for g in sites.platforms():
        x0, y0, x1, y1 = g.bounds
        cc, rr = np.meshgrid(np.arange(int((x0 - GX0) / 2), int((x1 - GX0) / 2) + 1),
                             np.arange(int((GY0 - y1) / 2), int((GY0 - y0) / 2) + 1))
        cc, rr = cc.ravel(), rr.ravel()
        inn = shapely.contains_xy(g, GX0 + (cc + 0.5) * 2.0, GY0 - (rr + 0.5) * 2.0)
        cc, rr = cc[inn], rr[inn]
        if not len(cc):
            continue
        top = float(np.percentile(G[rr, cc], 90))
        low = G[rr, cc] < top - 1.0
        G[rr[low], cc[low]] = top
        n += int(low.sum())
    # narrow platforms that the 2 m terrain smears into the slope behind them: nodes in the pad (and off the
    # track bed) are set to its level
    for g, z, keep in sites.pads():
        x0, y0, x1, y1 = g.bounds
        cc, rr = np.meshgrid(np.arange(int((x0 - GX0) / 2), int((x1 - GX0) / 2) + 1),
                             np.arange(int((GY0 - y1) / 2), int((GY0 - y0) / 2) + 1))
        cc, rr = cc.ravel(), rr.ravel()
        E, N = GX0 + (cc + 0.5) * 2.0, GY0 - (rr + 0.5) * 2.0
        inn = shapely.contains_xy(g, E, N) & ~shapely.contains_xy(keep, E, N)
        n += int((np.abs(G[rr[inn], cc[inn]] - z) > 0.3).sum())
        G[rr[inn], cc[inn]] = z
    # the open road galleries of the Zugerstrasse in Walchwil: the terrain model carries the slab of no. 94 as
    # ground; under it the terrain is cut down to the road
    import galleries
    n += galleries.cut(G, GX0, GY0)
    D[:] = G
    D.flush()
    print(len(lines), "TLM lines,", len(zone), "bridge zones,", n, "terrain nodes graded by more than 0.3 m")


def track_polys(ln, angle=None):
    """Sleepers (100) and two rails (101) along a track centreline."""
    xy = np.asarray(ln.coords)
    if angle is None:
        e = xy[-1] - xy[0]
        angle = math.atan2(e[1], e[0])
    out = [(ln.buffer(1.3, cap_style="flat"), 100, angle)]
    for off in (-0.72, 0.72):
        try:
            out.append((ln.offset_curve(off).buffer(0.2, cap_style="flat"), 101, angle))
        except Exception:
            pass
    return out


def runs_on(ln, g, c, dtm, decks):
    """Whether line ln (2D, inside or across deck g) runs on the deck: where it leaves the outline it meets
    the ground or a neighbouring deck at deck level. A part wholly inside the outline counts as on it."""
    P = np.asarray(ln.coords)
    hits, tests = 0, 0
    for e, f in ((P[0], P[1]), (P[-1], P[-2])):
        d = e - f
        d /= np.hypot(*d) + 1e-9
        q = e + 3.0 * d
        if g.buffer(0.5).contains(shapely.Point(*q)):
            continue
        tests += 1
        zg = float(dtm_at(dtm, np.array([q[0]]), np.array([q[1]]))[0])
        tree, items = decks
        for i in tree.query(shapely.Point(*q)):
            g2, c2 = items[i]
            if g2 is not g and g2.contains(shapely.Point(*q)):
                zg = max(zg, float(deck_z(c2, q[0], q[1])))
        if abs(zg - float(deck_z(c, e[0], e[1]))) < 2.5:
            hits += 1
    return hits > 0 or tests == 0


def deck_surfaces(dtm, decklist, decks, lines, av):
    """Ground classes for the deck tops (decktop.pkl) and for the terrain under raised decks (under.pkl).
    The survey's land cover shows the top level, so without these the deck and the road or stream under
    it would share one surface: rails painted on the road below, road on the river. Deck tops: the land
    cover inside the outline without tracks, ballast and the tracks that run on it for rail decks.
    Under a deck 2 m or more above the terrain: the land cover found just outside the outline (except
    the deck's own), spread inward (Voronoi), then the roads and tracks that pass below."""
    land = [(a, shapely.from_wkb(w)) for a, w in av["land"]]
    ltree = shapely.STRtree([g for _, g in land])
    lcls = np.array([a for a, _ in land])
    avtracks = [shapely.from_wkb(w) for a, kind, w in av["eo"] if a == 29 and kind == "line"]
    avtracks = [t for t in avtracks if t.length >= 1]
    ttree = shapely.STRtree(avtracks)
    rlines = [L for L in lines if not L.under]
    rtree = shapely.STRtree([L.g for L in rlines])
    top, under = [], []
    nunder = 0
    for g, c, sub, tl in decklist:
        gi = g.buffer(0)
        if gi.is_empty:
            continue
        # ---- top
        ids = ltree.query(gi, predicate="intersects")
        area = {}
        for i in ids:
            x = land[i][1].intersection(gi)
            if x.is_empty or x.area < 0.05:
                continue
            area[lcls[i]] = area.get(lcls[i], 0.0) + x.area
            if sub != 1:
                top.append((x, int(lcls[i]), 0.0))
        own = {k for k, v in area.items() if v > 0.3 * gi.area}
        if sub == 0:
            # some surveys record the ground under a viaduct, not its carriageway: lay the asphalt of the
            # TLM roads that run on the deck over it (a motorway axis lies at the left edge of its lanes)
            for L in tl:
                if L.kind != "road" or L.hw <= 1.0:
                    continue
                for part in _lparts(L.g.intersection(gi.buffer(0.3))):
                    if part.length < 2.0:
                        continue
                    if L.art == "Autobahn":
                        band = part.buffer(1.5, single_sided=True).union(part.buffer(-14.5, single_sided=True))
                    else:
                        band = part.buffer(L.hw + 0.5, cap_style="flat")
                    x = band.intersection(gi)
                    if not x.is_empty:
                        top.append((x, 1, 0.0))
        if sub == 1:
            top.append((gi, 4, 0.0))
            own.add(4)
            on = []
            for i in sorted(ttree.query(gi, predicate="intersects")):
                # the whole survey track, as prep_land draws it on the ground: the same sleepers and rails
                if any(part.length >= 2.0 and runs_on(part, g, c, dtm, decks)
                       for part in _lparts(avtracks[i].intersection(gi.buffer(0.3)))):
                    on.append(avtracks[i])
            if not on:
                for L in tl:
                    if L.kind != "rail":
                        continue
                    for part in _lparts(L.g.intersection(gi.buffer(0.3))):
                        offs = (-2.25, 2.25) if L.hw > 3 else (0.0,)
                        for o in offs:
                            try:
                                on.append(part if o == 0 else part.offset_curve(o))
                            except Exception:
                                pass
            for part in on:
                for poly, k, ang in track_polys(part):
                    x = poly.intersection(gi)
                    if not x.is_empty:
                        top.append((x, k, ang))
        # ---- under
        P = np.asarray(gi.representative_point().coords)
        xs, ys = np.meshgrid(np.arange(gi.bounds[0], gi.bounds[2], 2.0), np.arange(gi.bounds[1], gi.bounds[3], 2.0))
        inn = shapely.contains_xy(gi, xs.ravel(), ys.ravel())
        sx, sy = (xs.ravel()[inn], ys.ravel()[inn]) if inn.any() else (P[:, 0], P[:, 1])
        if np.median(deck_z(c, sx, sy) - dtm_at(dtm, sx, sy)) < 2.0:
            continue
        nunder += 1
        ring = gi.buffer(1.5)
        bd = shapely.get_coordinates(shapely.line_interpolate_point(
            ring.exterior, np.arange(0, ring.exterior.length, 1.0)))
        pts = shapely.points(bd)
        pi, li = ltree.query(pts, predicate="within")
        cls = np.full(len(bd), -1)
        for a_, b_ in zip(pi, li):
            if lcls[b_] not in own:
                cls[a_] = lcls[b_]
        keep = cls >= 0
        if keep.any():
            cells = shapely.get_parts(shapely.voronoi_polygons(shapely.MultiPoint(bd[keep]), extend_to=gi.buffer(5),
                                                               ordered=True))
            kc = cls[keep]
            for k in np.unique(kc):
                x = shapely.union_all(cells[kc == k]).intersection(gi)
                if not x.is_empty:
                    under.append((x, int(k), 0.0))
        else:
            under.append((gi, 13, 0.0))
        zc = lambda x, y: deck_z(c, x, y)
        below = []
        for i in rtree.query(gi, predicate="intersects"):
            L = rlines[i]
            for part in _lparts(L.g.intersection(gi.buffer(2.0))):
                if part.length < 1.0:
                    continue
                q = shapely.get_coordinates(part.interpolate(0.5, normalized=True))
                if L.z_at(q[:, 0], q[:, 1])[0] < zc(q[:, 0], q[:, 1])[0] - 2.0:
                    below.append((L, part))
        for L, part in sorted(below, key=lambda x: x[0].kind == "rail"):
            x = part.buffer(L.hw, cap_style="flat").intersection(gi)
            if not x.is_empty:
                under.append((x, 4 if L.kind == "rail" else 1, 0.0))
        for i in ttree.query(gi, predicate="intersects"):
            for part in _lparts(avtracks[i].intersection(gi.buffer(2.0))):
                if part.length >= 1.0 and not (sub == 1 and runs_on(part, g, c, dtm, decks)):
                    for poly, k, ang in track_polys(part):
                        x = poly.intersection(gi)
                        if not x.is_empty:
                            under.append((x, k, ang))
    for name, items in (("decktop.pkl", top), ("under.pkl", under)):
        # kept in the order made: per deck its surface first, then each track's sleepers and rails, as
        # the land cover draws them on the ground, so a track looks the same on and off the deck
        items = [(g, k, a) for g, k, a in items if g.area > 0.05]
        pickle.dump({"wkb": [shapely.to_wkb(g) for g, _, _ in items], "cls": np.array([k for _, k, _ in items], np.int16),
                     "ang": np.array([a for _, _, a in items], np.float32)}, open(WORK / name, "wb"))
    print(len(top), "deck-top polygons;", nunder, "raised decks with", len(under), "polygons under them")


def _lparts(g):
    if g.is_empty:
        return []
    if g.geom_type == "LineString":
        return [g]
    return [q for q in getattr(g, "geoms", []) if q.geom_type == "LineString" and not q.is_empty]


def prep_struct(dtm, chm):
    import tlm
    av = pickle.load(open(WORK / "av.pkl", "rb"))
    canton = canton_lv95()
    ra = pickle.load(open(WORK / "rails_av.pkl", "rb"))
    tracks = shapely.MultiLineString([shapely.LineString(t) for t in ra["tracks"] if len(t) > 1])
    lines = tlm.load()
    blines = [L for L in lines if L.bridge]
    btree = shapely.STRtree([L.g for L in blines])
    V, T, K, SUB = [], [], [], []
    bridges = []
    nv = 0
    kinds = {0: 0, 22: 1, 6: 2}   # Mauer, Landungssteg, Bruecke
    # deck heights first, so parapets can see neighbouring decks: from the TLM lines on the deck, else a
    # fit to the surface model
    items, planes = [], {}
    slivers = set()
    nsrc = {"tlm": 0, "dsm": 0, "ends": 0}
    for a, kind, w in av["eo"]:
        if a == 6 and kind == "area":
            g = shapely.from_wkb(w)
            if not g.is_empty and canton.intersects(g):
                u, Lx, wid, _, _ = long_axis(g)
                if wid < 1.0:                 # kerbs and edge members surveyed on their own
                    slivers.add(w)
                    continue
                tl = [blines[i] for i in btree.query(g.buffer(0.8), predicate="intersects")]
                c, kt = tlm.deck_fit(g, tl)
                if c is None:
                    c = deck_plane(g, dtm, chm)
                    if c is not None and wid < 6.0:   # narrow deck: its grade runs along it
                        gu = c[1] * u[0] + c[2] * u[1]
                        c = (c[0], gu * u[0], gu * u[1], c[3], c[4])
                    src = "dsm"
                else:
                    src = "tlm"
                if c is not None:
                    planes[w] = [g, c, src, kt, tl]
                    items.append((g, c))
    decks = (shapely.STRtree([g for g, _ in items]), items)

    def end_height(q, g):
        z = float(dtm_at(dtm, np.array([q[0]]), np.array([q[1]]))[0])
        on = None
        for i in decks[0].query(shapely.Point(*q)):
            g2, c2 = decks[1][i]
            if g2 is not g and g2.contains(shapely.Point(*q)):
                on = float(deck_z(c2, q[0], q[1]))
        return on if on is not None else z

    # a surface-model fit standing well above the ground at both ends caught a canopy or a roof: the deck
    # runs straight between the two approaches instead
    for w, rec in planes.items():
        g, c, src = rec[0], rec[1], rec[2]
        if src != "dsm":
            continue
        u, Lx, wid, m0, m1 = long_axis(g)
        q0, q1 = m0 - 3.0 * u, m1 + 3.0 * u
        h0, h1 = end_height(q0, g), end_height(q1, g)
        z0, z1 = float(deck_z(c, *m0)), float(deck_z(c, *m1))
        if z0 - h0 > 2.5 and z1 - h1 > 2.5:
            gu = (h1 - h0) / (Lx + 6.0)
            mid = (m0 + m1) / 2
            rec[1] = ((h0 + h1) / 2, gu * u[0], gu * u[1], float(mid[0]), float(mid[1]))
            rec[2] = "ends"
    for rec in planes.values():
        nsrc[rec[2]] += 1
    items[:] = [(rec[0], rec[1]) for rec in planes.values()]
    decks = (shapely.STRtree([g for g, _ in items]), items)
    # decks where the TLM marks a bridge that the survey has no outline for
    extra = []
    for poly, L in tlm.extra_decks(lines, list(items), lambda E, N: dtm_at(dtm, E, N), canton, deck_z):
        c, _ = tlm.deck_fit(poly, [L])
        if c is not None:
            extra.append((poly, c, L))
            items.append((poly, c))
    decks = (shapely.STRtree([g for g, _ in items]), items)
    print("deck heights:", nsrc, "+", len(extra), "decks from TLM bridges without a survey outline")
    decklist = []

    def emit(g, c, sub):
        nonlocal nv
        for v, t, kk in bridge_mesh(g, c, dtm, sub, decks):
            v = v.copy()
            v[:, 0] -= E0
            v[:, 1] -= N0
            V.append(v)
            T.append(t + nv)
            K.append(np.full(len(t), kk, np.uint8))
            SUB.append(np.full(len(t), sub, np.uint8))
            nv += len(v)

    for a, kind, w in av["eo"]:
        if a not in kinds or kind != "area":
            continue
        g = shapely.from_wkb(w)
        if g.is_empty or not canton.intersects(g):
            continue
        k = kinds[a]
        if k == 0 and g.area > 400:
            continue
        if k == 2 and w in slivers:
            continue
        if k == 2 and w in planes:
            g, c, src, kt, tl = planes[w]
            gmin = float(dtm_at(dtm, *np.asarray(g.representative_point().coords).T)[0])
            if deck_z(c, *np.asarray(g.centroid.coords)[0]) - gmin >= 1.0 or g.area > 30:
                rail = kt == "rail" or (kt is None and on_deck(g, c, tracks, dtm))
                _, _, short, _, _ = long_axis(g)
                foot = (kt is None and short < 4.5) or (kt == "road" and all(L.hw <= 1.0 for L in tl))
                sub = 1 if rail else (2 if foot else 0)
                emit(g, c, sub)
                bridges.append((w, c))
                decklist.append((g, c, sub, tl))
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
        SUB.append(np.zeros(len(t), np.uint8))
        nv += len(v)
    for poly, c, L in extra:
        sub = 1 if L.kind == "rail" else (2 if L.hw <= 1.0 else 0)
        emit(poly, c, sub)
        bridges.append((shapely.to_wkb(poly), c))
        decklist.append((poly, c, sub, [L]))
    verts = np.concatenate(V).astype(np.float32)
    tris = np.concatenate(T).astype(np.int32)
    kind = np.concatenate(K)
    sub = np.concatenate(SUB)
    p = verts[tris].astype(np.float64)
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    ln = np.linalg.norm(n, axis=1)
    good = ln > 1e-9
    n = n[good] / ln[good, None]
    np.savez_compressed(WORK / "struct.npz", verts=verts, tris=tris[good], kind=kind[good], n=n.astype(np.float32),
                        sub=sub[good])
    pickle.dump(bridges, open(WORK / "bridges.pkl", "wb"))
    print("structures", np.bincount(kind[good]), "tris;", len(bridges), "bridges,",
          np.bincount(sub[good & (kind == 2)]), "deck tris road/rail/foot")
    deck_surfaces(dtm, decklist, decks, lines, av)


def _asc_tiles(folder):
    """(xll, yll, ncols, nrows, path) for each swissBATHY3D ESRI ASCII tile in folder."""
    out = []
    for f in sorted(folder.glob("*.asc")):
        hd = {}
        with open(f) as fh:
            for _ in range(6):
                k, v = fh.readline().split()
                hd[k.lower()] = float(v)
        assert hd["cellsize"] == 1.0
        out.append((hd["xllcorner"], hd["yllcorner"], int(hd["ncols"]), int(hd["nrows"]), f))
    return out


def prep_bathy():
    """Lake-bed heights (swissBATHY3D, LN02) at the terrain nodes along the canton edge, so the
    cross-section shows the Zugersee and the Aegerisee to their true depth where the border cuts them."""
    from common import RAW
    M = np.fromfile(WORK / "mask2.u8", np.uint8)
    H, W = open_mm("dtm2").shape
    M = M.reshape(H, W) > 0
    pad = np.pad(M, 1, mode="edge")
    nb4 = pad[:-2, 1:-1] | pad[2:, 1:-1] | pad[1:-1, :-2] | pad[1:-1, 2:]
    nb4a = pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:]
    edge = (M & ~nb4a) | (~M & nb4)
    edge = ndi.binary_dilation(edge, np.ones((5, 5), bool))
    rr, cc = np.nonzero(edge)
    E = GX0 + 1.0 + 2.0 * cc
    N = GY0 - 1.0 - 2.0 * rr
    z = np.full(len(rr), np.nan, np.float32)
    for lake in ("zug", "aeg"):
        for xll, yll, nc_, nr_, f in _asc_tiles(RAW / "bathy" / lake):
            sel = np.nonzero((E >= xll) & (E < xll + nc_) & (N > yll) & (N <= yll + nr_))[0]
            if not len(sel):
                continue
            g = np.array(f.read_text().split()[12:], np.float32).reshape(nr_, nc_)
            g[g < -9000] = np.nan
            # cell centres at xll + 0.5 + j, yll + nr - 0.5 - i: bilinear, falling back to the nearest valid cell
            fx = np.clip(E[sel] - xll - 0.5, 0, nc_ - 1.001)
            fy = np.clip(yll + nr_ - 0.5 - N[sel], 0, nr_ - 1.001)
            j0, i0 = fx.astype(int), fy.astype(int)
            tx, ty = fx - j0, fy - i0
            q = [g[i0, j0], g[i0, j0 + 1], g[i0 + 1, j0], g[i0 + 1, j0 + 1]]
            w = [(1 - tx) * (1 - ty), tx * (1 - ty), (1 - tx) * ty, tx * ty]
            num = sum(np.where(np.isnan(a), 0, a) * b for a, b in zip(q, w))
            den = sum(np.where(np.isnan(a), 0, b) for a, b in zip(q, w))
            v = np.where(den > 0.2, num / np.maximum(den, 1e-6), np.nan)
            z[sel] = np.where(np.isnan(z[sel]), v, z[sel])
    # lake-level nodes in the reed and shallow-shore strip that the survey leaves out: the nearest sounding
    # within 150 m, never above 0.5 m below the surface
    from scipy.spatial import cKDTree
    zt = np.asarray(open_mm("dtm2"))[rr, cc]
    ok = ~np.isnan(z)
    for lo, hi, lake_z in ((412.7, 414.5, 413.72), (723.0, 725.0, 724.12)):
        gap = ~ok & (zt > lo) & (zt < hi)
        src = ok & (z > lake_z - 300) & (z < lake_z)
        if gap.any() and src.any():
            dd, ii = cKDTree(np.column_stack([E[src], N[src]])).query(np.column_stack([E[gap], N[gap]]))
            zf = np.where(dd < 150.0, np.minimum(z[src][ii], lake_z - 0.5), np.nan)
            z[np.nonzero(gap)[0]] = zf
    ok = ~np.isnan(z)
    key = (rr[ok].astype(np.int64) * W + cc[ok]).astype(np.int64)
    o = np.argsort(key)
    np.savez_compressed(WORK / "lakebed.npz", key=key[o], z=z[ok][o])
    zz = z[ok]
    print(f"lake bed at {ok.sum()} canton-edge nodes, {zz.min():.1f}..{zz.max():.1f} m")
    # water depth on a 4 m grid (decimetres, 0 = no survey) for the lake surface colour
    tiles = [(lake, lz, t) for lake, lz in (("zug", 413.72), ("aeg", 724.12)) for t in _asc_tiles(RAW / "bathy" / lake)]
    r0 = int(min((GY0 - (t[1] + t[3])) // 4 for _, _, t in tiles))
    r1 = int(max((GY0 - t[1]) // 4 for _, _, t in tiles)) + 1
    c0 = int(min((t[0] - GX0) // 4 for _, _, t in tiles))
    c1 = int(max((t[0] + t[2] - GX0) // 4 for _, _, t in tiles)) + 1
    sm = np.zeros((r1 - r0) * (c1 - c0))
    cnt = np.zeros_like(sm)
    for lake, lake_z, (xll, yll, nc_, nr_, f) in tiles:
        g = np.array(f.read_text().split()[12:], np.float32).reshape(nr_, nc_)
        i, j = np.nonzero(g > -9000)
        C = np.floor((xll + j + 0.5 - GX0) / 4).astype(np.int64) - c0
        R = np.floor((GY0 - (yll + nr_ - 0.5 - i)) / 4).astype(np.int64) - r0
        k4 = R * (c1 - c0) + C
        sm += np.bincount(k4, np.maximum(lake_z - g[i, j], 0.0), minlength=len(sm))
        cnt += np.bincount(k4, minlength=len(sm))
    dep = np.where(cnt > 0, np.clip(np.rint(sm / np.maximum(cnt, 1) * 10), 1, 65000), 0)
    dep = dep.astype(np.uint16).reshape(r1 - r0, c1 - c0)
    np.savez_compressed(WORK / "lakedepth4.npz", d=dep, r0=r0, c0=c0)
    print(f"lake depth grid {dep.shape}, max {dep.max() / 10:.1f} m")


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
    steps = sys.argv[1:] or ["mask", "bathy", "grade", "struct", "trees", "roofs", "crop", "land"]
    if "mask" in steps:
        prep_mask()
    if "bathy" in steps:
        prep_bathy()
    if "grade" in steps:
        prep_grade()
    if "struct" in steps:
        prep_struct(dtm, chm)
    if "trees" in steps:
        prep_trees(dtm)
    if "roofs" in steps:
        prep_roofs(img)
    if "crop" in steps:
        prep_crop(img)
    if "land" in steps:
        prep_land(dtm)
