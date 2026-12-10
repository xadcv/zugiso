"""Golfpark Holzhäusern, Risch: the 18-hole course "Zugersee" (par 72), the 9-hole course and the 6-hole
academy, with the driving range and its tee building of 2018.

The cadastral survey draws the course as one garden polygon of 80 ha, with the ponds as water and most
bunkers as sand. OpenStreetMap (ODbL) maps every fairway, green, tee, bunker, hole line and pin; checked
against SWISSIMAGE, the outlines match the mown areas to a metre or two. Fairways are drawn mown in 5.25 m
stripes along their hole, greens and tees close-mown and brighter, bunkers as sand; the survey's paths,
ponds, woods and sand stay on top. Each green carries a flagstick with its flag.

The restaurant by the clubhouse (Golfhaus, EGID 316655; Fahrni Partner Architekten, Lucerne, renderings by
Swiss Interactive; photographs Migros Golf 2017-2024) is a cage of paired larch posts round three storeys on
the slope: a glazed core set back behind terraces with lattice railings and white blinds, a planted roof, and
lower slatted wings to the west and north. Its outline and heights are from SWISSIMAGE and swissSURFACE3D;
the survey's older block is dropped (sites.DROP).

    uv run python golf.py        # extract from the Swiss OSM file -> RAW/osm/golf.pkl
"""
import math
import pickle
import re

import numpy as np
import shapely

from common import E0, N0, RAW

EXTRACT = RAW / "osm" / "golf.pkl"
COURSE_WAY = "34013441"             # leisure=golf_course "Golfpark Holzhäusern"
FAIRWAY, GREEN, BUNKER = 112, 113, 114
KEEP = {0, 1, 2, 4, 5, 6, 7, 14, 15, 16, 17, 18, 24, 100, 101}   # survey classes left on top
FLAG_H = 3.2                        # flagstick height (m): 2.3 m drawn 1.4 times life size to be seen
# the restaurant: south-west and south-east corners of the cage (its roof outline), depth to the north wing,
# terrace depth, floor slabs, roof top and post bay (SWISSIMAGE, swissSURFACE3D; renderings and photographs)
HAUS = dict(sw=(2676111.2, 1222558.0), se=(2676128.7, 1222558.8), depth=28.7, inset=2.2, slabs=(449.0, 453.0),
            roof=458.4, bay=2.45, wing_top=456.5)


def extract():
    """The course outline and its golf=* features from the Swiss OSM extract, in LV95."""
    from motorway import pbf
    from pyogrio import raw
    from pyproj import Transformer
    tr = Transformer.from_crs(2056, 4326, always_xy=True)
    back = Transformer.from_crs(4326, 2056, always_xy=True)
    x0, y0, x1, y1 = 2675800, 1222000, 2677050, 1224400
    lo0, la0 = tr.transform(x0, y0)
    lo1, la1 = tr.transform(x1, y1)
    course, feats = None, []
    for layer in ("points", "lines", "multipolygons"):
        meta, _, geom, fields = raw.read(pbf(), layer=layer, bbox=(lo0, la0, lo1, la1))
        cols = dict(zip(meta["fields"], fields))
        for i in range(len(geom)):
            t = {k: str(v[i]) for k, v in cols.items() if k not in ("other_tags", "z_order") and v[i] not in (None, "")}
            ot = cols.get("other_tags")
            if ot is not None and ot[i]:
                t.update(dict(re.findall(r'"((?:[^"\\]|\\.)*)"=>"((?:[^"\\]|\\.)*)"', ot[i])))
            g = shapely.transform(shapely.from_wkb(geom[i]), lambda c: np.c_[back.transform(c[:, 0], c[:, 1])])
            if t.get("osm_way_id") == COURSE_WAY:
                course = g
            elif t.get("golf") in ("fairway", "green", "tee", "bunker", "driving_range", "hole", "pin"):
                if g.geom_type == "LineString" and g.is_closed and t["golf"] != "hole":
                    g = shapely.Polygon(g.coords).buffer(0)
                feats.append((t["golf"], t.get("ref", ""), shapely.to_wkb(g)))
    course_wkb = shapely.to_wkb(course)
    feats = [f for f in feats if shapely.from_wkb(f[2]).intersects(course.buffer(20))]
    pickle.dump({"course": course_wkb, "feats": feats}, open(EXTRACT, "wb"))
    print("course", round(course.area / 1e4, 1), "ha;", ", ".join(
        f"{k} {sum(1 for f in feats if f[0] == k)}" for k in ("fairway", "green", "tee", "bunker", "hole", "pin")))


def load():
    if not EXTRACT.exists():
        extract()
    d = pickle.load(open(EXTRACT, "rb"))
    feats = {}
    for kind, ref, wkb in d["feats"]:
        feats.setdefault(kind, []).append(shapely.from_wkb(wkb))
    return shapely.from_wkb(d["course"]), feats


def _axis(P):
    """Angle of a polygon's long axis."""
    c = np.array(P.minimum_rotated_rectangle.exterior.coords)[:4]
    e0, e1 = c[1] - c[0], c[2] - c[1]
    e = e0 if np.hypot(*e0) >= np.hypot(*e1) else e1
    return math.atan2(e[1], e[0])


def _hole_angle(P, holes):
    """Direction of the longest stretch of a hole line inside fairway P, else P's long axis."""
    best, ang = 4.0, _axis(P)
    for h in holes:
        if not h.intersects(P):
            continue
        cs = np.asarray(h.coords)
        for p, q in zip(cs[:-1], cs[1:]):
            s = shapely.LineString([p, q]).intersection(P)
            if s.length > best:
                best, ang = s.length, math.atan2(q[1] - p[1], q[0] - p[0])
    return ang


def ground(lpoly, lcls):
    """[(polygon LV95, class, stripe angle)] for the course."""
    course, f = load()
    tree = shapely.STRtree(lpoly)
    ids = tree.query(course.buffer(10), predicate="intersects")
    keep = shapely.union_all([lpoly[i] for i in ids if int(lcls[i]) in KEEP]).buffer(0)
    polys = lambda k: [g for g in f.get(k, []) if g.geom_type in ("Polygon", "MultiPolygon") and g.area > 1.0]
    greens = shapely.union_all(polys("green") + polys("tee"))
    bunkers = shapely.union_all(polys("bunker"))
    holes = [h for h in f.get("hole", []) if h.geom_type == "LineString"]
    out = []
    for P in polys("driving_range"):
        out.append((P.difference(keep), FAIRWAY, _axis(P)))
    for P in polys("fairway"):
        out.append((P.difference(greens).difference(bunkers).difference(keep), FAIRWAY, _hole_angle(P, holes)))
    out.append((greens.difference(bunkers).difference(keep), GREEN, 0.0))
    out.append((bunkers.difference(keep), BUNKER, 0.0))
    return [(g, k, a) for g, k, a in out if not g.is_empty]


def flags():
    """Pin positions (LV95): the mapped pins, and the middle of every green without one."""
    _, f = load()
    pins = [p for p in f.get("pin", []) if p.geom_type == "Point"]
    out = [(p.x, p.y) for p in pins]
    for g in f.get("green", []):
        if g.geom_type in ("Polygon", "MultiPolygon") and g.area > 40 and not any(g.contains(p) for p in pins):
            q = g.representative_point()
            out.append((q.x, q.y))
    return out


def _haus(ground_z, box):
    """The restaurant: glazed core, terrace decks, roof, larch posts, lattice railings, white blinds, wings."""
    H = HAUS
    O = np.array(H["sw"]) - [E0, N0]
    u = np.array(H["se"]) - H["sw"]
    W = float(np.hypot(*u))
    u /= W
    v = np.array([-u[1], u[0]])
    D, I, R = H["depth"], H["inset"], H["roof"]
    S1, S2 = H["slabs"]

    def rect(u0, u1, v0, v1, z0, z1):
        return box(O + 0.5 * (u0 + u1) * u + 0.5 * (v0 + v1) * v, u, 0.5 * (u1 - u0), 0.5 * (v1 - v0), z0, z1)

    zb = min(ground_z(*(O + x * u + y * v)) for x in np.linspace(0, W, 5) for y in np.linspace(0, D, 7)) - 0.5
    zn = min(ground_z(*(O + x * u + (D + y) * v)) for x in np.linspace(0, W, 5) for y in (0.5, 6.0, 12.0)) - 0.5
    out = [(rect(I, W - I, I, D, zb, R - 0.55), 23, "w_glass", "r_sedum", False, False),
           (rect(0, W, 0, D, R - 0.55, R), 23, "w_larch", "r_sedum", False, False)]
    # terrace decks round the core at both upper floors
    for z in (S1, S2):
        for r in ((0, W, 0, I), (0, I, I, D), (W - I, W, I, D)):
            out.append((rect(*r, z - 0.35, z), 23, "w_larch", "w_larch", False, True))
    # paired posts (one box per pair) on the south, west and east faces, up through the roof edge
    ns, nl = int(round(W / H["bay"])) + 1, int(round(D / H["bay"])) + 1
    posts = [(x, 0.15, u) for x in np.linspace(0.2, W - 0.2, ns)]
    posts += [(x, y, v) for x in (0.15, W - 0.15) for y in np.linspace(0.2, D - 0.2, nl)[1:]]
    for x, y, e in posts:
        out.append((box(O + x * u + y * v, e, 0.2, 0.12, zb, R + 0.25), 23, "w_larch", "w_larch", False, True))
    # diamond-lattice railings and white blinds behind the posts
    for z in (S1, S2):
        for r in ((0.3, W - 0.3, 0.33, 0.38), (0.33, 0.38, 0.3, D), (W - 0.38, W - 0.33, 0.3, D)):
            out.append((rect(*r, z, z + 1.05), 23, "w_mesh", "w_mesh", True, True))
    xs = np.linspace(0.2, W - 0.2, ns)
    ys = np.linspace(0.2, D - 0.2, nl)
    for z1, h, pick in ((R - 0.55, 1.5, (0, 1)), (S2 - 0.35, 1.0, (2,))):
        for k in range(ns - 1):
            if k % 4 in pick:
                out.append((rect(xs[k] + 0.25, xs[k + 1] - 0.25, 0.4, 0.45, z1 - h, z1), 23, "w_white", "w_white",
                            False, True))
        for k in range(nl - 1):
            if (k + 2) % 4 in pick:
                out.append((rect(0.4, 0.45, ys[k] + 0.25, ys[k + 1] - 0.25, z1 - h, z1), 23, "w_white", "w_white",
                            False, True))
    # the wings: west (to the stairs) and north (entrance from the road), larch boards with windows, some
    # under white awnings, and the slatted pergola over the roof terrace of the north wing
    g = dict(bay=2.45, win=1.5, floor=3.6, sill=0.9, wh=1.9, band=0.3, top=0.5, mode=2, glass="w_glass",
             closed="w_white", closed_frac=0.3)
    out.append((rect(-5.6, 0.0, 11.0, D + 5.3, zb, H["wing_top"]), 31, "w_larch", "r_light", False, False, g))
    out.append((rect(-1.0, W + 2.0, D, D + 13.2, zn, H["wing_top"]), 31, "w_larch", "r_sedum", False, False,
                dict(g, ground=4.0)))
    out.append((rect(0.5, 10.5, D + 5.5, D + 13.0, H["wing_top"], H["wing_top"] + 0.35), 23, "w_slat", "w_slat",
                False, False))
    return out


def parts(ground_z, box):
    """The restaurant, and a white flagstick with a red flag on each green, the flag across the view (it faces
    the camera); box is sites._box."""
    out = _haus(ground_z, box)
    for k, (E, N) in enumerate(flags()):
        a, b = E - E0, N - N0
        z0 = ground_z(a, b)
        d = np.array([0.7071, -0.7071]) * (1 if k % 2 else -1)
        out.append((box((a, b), d, 0.09, 0.09, z0, z0 + FLAG_H), 23, "white", "white", False, True))
        out.append((box((a + 0.6 * d[0], b + 0.6 * d[1]), d, 0.55, 0.05, z0 + FLAG_H - 0.75, z0 + FLAG_H),
                    23, "w_crimson", "w_crimson", False, True))
    return out


if __name__ == "__main__":
    extract()
