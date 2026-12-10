"""Golfpark Holzhäusern, Risch: the 18-hole course "Zugersee" (par 72), the 9-hole course and the 6-hole
academy, with the driving range and its tee building of 2018.

The cadastral survey draws the course as one garden polygon of 80 ha, with the ponds as water and most
bunkers as sand. OpenStreetMap (ODbL) maps every fairway, green, tee, bunker, hole line and pin; checked
against SWISSIMAGE, the outlines match the mown areas to a metre or two. Fairways are drawn mown in 5.25 m
stripes along their hole, greens and tees close-mown and brighter, bunkers as sand; the survey's paths,
ponds, woods and sand stay on top. Each green carries a flagstick with its flag.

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


def parts(ground_z, box):
    """A white flagstick with a red flag on each green, the flag across the view (it faces the camera);
    box is sites._box."""
    out = []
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
