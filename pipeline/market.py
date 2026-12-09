"""The Christmas market and the deer park on the Alpenquai, and the cows (cows.py) -> public/data/market.json.

Zuger Weihnachtsmarkt am Alpenquai (19 November to 23 December, zugerweihnachtsmarkt.ch): green
wooden huts along the lakeside promenade between the Bahnhofsteg and the round plaza 170 m west,
the carousel bar with the Elfendörfli and the Fondue Chalet at the west end, the Glühwii hut, the
Cash Card Point and the Lichtergarten at the Goldiger Kiosk, the pavilion between them. The
organiser's site plan is a sketch, so its order is kept and the places are fitted to the ground:
the paved promenade of the cadastral survey (AV land cover), clear of the trunks of the LiDAR
trees (trees.npz) and of buildings.

The promenade is measured from the row of trees along it (OSM way 376935069): s metres along the
row from its east end toward the west-north-west, d metres from the row toward the lake. The
lakeside walk runs from d = 1.5 to 7; inland of the trees lie a paved square (s 0 to 60), then a
lawn and the path along the deer fence (d -10 to -14, s 65 to 150).

Deer park: the fenced enclosure of the fallow deer (OSM way 199085365, tourism=zoo), with a fence
drawn along its edge and the free ground inside (no trunk, not the shelter, building 14945).

Cover: as for the roads, a sprite is cut where a roof, a wall or a tree crown stands between it
and the camera. A market object is tested along a line through it in the screen's horizontal
direction, at about half its height, every RES metres; the deer on a grid over the enclosure.

OSM geometry (c) OpenStreetMap contributors, ODbL.
"""
import json
import math
import pickle

import numpy as np
import shapely
from pyproj import Transformer

from common import E0, N0, REPO, WORK
from fetch_rasters import open_mm
from roads import CAM, REACH, dtm_at, grid_index, tree_cover

OUT = REPO / "public/data/market.json"
HEADINGS = 64
RES = 0.5                # metres between cover samples
GRID = 0.5               # deer park grid (m)
DEER = 6                 # one buck and five does

DEER_PARK = [(47.17151, 8.511754), (47.171275, 8.512235), (47.171023, 8.511969), (47.171257, 8.511488)]
TREE_ROW = [(47.171271, 8.511121), (47.170757, 8.512166), (47.170471, 8.512753)]     # west to east
SHELTER = 14945          # swissBUILDINGS3D index of the shelter inside the enclosure

# Footprint (m, x along the front, y across, front at +y), cover test height above ground (m),
# light group: 0 all year, 1 market hours, 2 Fondue Chalet hours, 3 lights at dusk, 4 carousel
KINDS = {
    "hut": dict(L=3.0, W=2.2, eye=1.3, group=1),
    "hutL": dict(L=4.0, W=2.6, eye=1.4, group=1),
    "pavilion": dict(L=5.0, W=5.0, eye=1.8, group=1),
    "carousel": dict(L=10.6, W=10.6, eye=2.0, group=4),
    "chalet": dict(L=11.0, W=7.0, eye=2.4, group=2),
    "elf": dict(L=1.4, W=1.2, eye=0.7, group=1),
    "orb": dict(L=0.6, W=0.6, eye=1.5, group=3),
    "lighttree": dict(L=2.0, W=2.0, eye=1.1, group=3),
    "fence": dict(L=3.0, W=0.2, eye=0.9, group=0),
}
SHADOW = 3.5             # the cover line reaches past the footprint by this much (shadows, roofs)


def lv95(pts):
    tr = Transformer.from_crs(4326, 2056, always_xy=True)
    lat, lon = np.array(pts).T
    E, N = tr.transform(lon, lat)
    return np.column_stack([E - E0, N - N0])


# ---------------------------------------------------------------- ground
class Ground:
    """Paved and built land, trunks and heights around the Alpenquai (local metres)."""

    def __init__(self):
        L = pickle.load(open(WORK / "land.pkl", "rb"))
        g = shapely.from_wkb(L["wkb"])
        box = shapely.box(E0 + 11100, N0 + 14850, E0 + 11550, N0 + 15150)
        hit = shapely.intersects(g, box)
        sh = lambda geoms: shapely.transform(shapely.union_all(geoms), lambda p: p - (E0, N0))
        self.paved = sh(g[hit & np.isin(L["cls"], [1, 2, 3, 7])])
        self.built = sh(g[hit & (L["cls"] == 0)])
        self.water = sh(g[hit & (L["cls"] == 14)])
        t = np.load(WORK / "trees.npz")
        self.trunks = np.column_stack([t["a"], t["b"]])
        self.dtm = open_mm("dtm2")
        shapely.prepare(self.paved)
        shapely.prepare(self.built)

    def height(self, P):
        P = np.atleast_2d(P)
        return dtm_at(self.dtm, P[:, 0] + E0, P[:, 1] + N0)

    def trunks_near(self, c, r):
        d = np.hypot(*(self.trunks - c).T)
        return self.trunks[d < r]


def rect(c, th, L, W):
    ca, sa = math.cos(th), math.sin(th)
    pts = [(-L / 2, -W / 2), (L / 2, -W / 2), (L / 2, W / 2), (-L / 2, W / 2)]
    return shapely.Polygon([(c[0] + x * ca - y * sa, c[1] + x * sa + y * ca) for x, y in pts])


def fits(G, poly, c, paved=True, taken=()):
    if paved and not G.paved.buffer(0.3).contains(poly):
        return False
    if poly.intersects(G.built) or poly.intersects(G.water):
        return False
    for t in G.trunks_near(c, 12.0):
        if poly.distance(shapely.Point(t)) < 0.7:
            return False
    return not any(poly.intersects(o) for o in taken)


def heading(front):
    """Model heading index for an object whose front (+y) faces `front` (a, b)."""
    th = math.atan2(-front[0], front[1])
    return int(round(th / (2 * math.pi) * HEADINGS)) % HEADINGS


def place(G, objs, kind, c, front, paved=True, search=0.0, note=""):
    """Puts an object at c, or at the nearest spot within `search` metres where it fits."""
    k = heading(front)
    th = k * 2 * math.pi / HEADINGS
    spec = KINDS[kind]
    taken = [o["poly"] for o in objs]
    best = None
    steps = [0.0] if search <= 0 else np.arange(0.0, search + 0.01, 0.5)
    for r in steps:
        n = 1 if r == 0 else max(8, int(2 * math.pi * r / 0.5))
        for j in range(n):
            q = c + r * np.array([math.cos(2 * math.pi * j / n), math.sin(2 * math.pi * j / n)])
            poly = rect(q, th, spec["L"], spec["W"])
            if fits(G, poly, q, paved, taken):
                best = (q, poly)
                break
        if best:
            break
    if not best:
        if note:
            print("  no room for", kind, note)
        return False
    q, poly = best
    objs.append({"kind": kind, "c": q, "k": k, "th": th, "poly": poly, "note": note})
    return True


# ---------------------------------------------------------------- layout
def layout(G):
    T = lv95(TREE_ROW)
    e, w = T[-1], T[0]
    u = (w - e) / np.hypot(*(w - e))                 # along the promenade, toward the west-north-west
    n = np.array([-u[1], u[0]]) * -1                  # toward the lake
    if np.dot(n, (-1, -1)) < 0:
        n = -n
    at = lambda s, d: e + u * s + n * d
    objs = []

    def row(s0, s1, d, face, groups, gap, specials=None, paved=True):
        """Huts in groups along the promenade; specials: {index in row: kind}."""
        s, i = s0, 0
        specials = specials or {}
        for g in groups:
            for _ in range(g):
                kind = specials.get(i, "hut")
                Lk = KINDS[kind]["L"]
                if s + Lk > s1:
                    return
                place(G, objs, kind, at(s + Lk / 2, d), face, paved=paved, search=0.0)
                s += Lk + 0.5
                i += 1
            s += gap

    # lake row: backs to the quay, fronts to the walk under the trees
    row(7.0, 150.0, 5.4, -n, [5, 4, 6, 5, 4, 5, 4], 4.5, specials={13: "hutL"})
    # the square inland of the trees at the east end: fronts toward the lake
    row(5.0, 58.0, -12.3, n, [4, 5, 4], 4.0, specials={0: "hutL"})
    # on the lawn between the trees and the deer park (a second line of trunks stands at d = -9),
    # fronts toward the lake; the Gutzli hut among them, by the deer
    row(68.0, 148.0, -6.5, n, [3, 3, 4, 3, 3], 6.0, specials={4: "hutL"}, paved=False)
    # Bahnhofsteg end: pavilion, Glühwii hut, Cash Card Point
    place(G, objs, "pavilion", at(-4.0, 3.0), n, search=8.0, note="pavilion")
    place(G, objs, "hutL", at(-28.0, -20.0), n, search=10.0, note="Glühwii")
    place(G, objs, "hut", at(-50.0, 6.0), n, search=8.0, note="Cash Card Point")
    # Lichtergarten on the green north of the Goldiger Kiosk
    lg = at(-33.0, -29.0)
    rng = np.random.default_rng(7)
    for kind, cnt in (("lighttree", 3), ("orb", 7)):
        for _ in range(cnt):
            c = lg + rng.uniform(-7, 7, 2)
            place(G, objs, kind, c, n, paved=False, search=4.0, note="Lichtergarten")
    # west end: carousel bar, Elfendörfli, Fondue Chalet
    place(G, objs, "carousel", at(166.0, -5.0), n, search=10.0, note="carousel")
    place(G, objs, "chalet", at(205.0, -13.0), n, search=14.0, note="Fondue Chalet")
    for j in range(4):
        place(G, objs, "elf", at(180.0 + 2.6 * j, -11.0 - 1.2 * (j % 2)), n, search=6.0, note="Elfendörfli")
    for o in objs:
        o["season"] = True
    return objs


def fence(G, park):
    out = []
    P = np.array(park.exterior.coords)
    for p, q in zip(P[:-1], P[1:]):
        v = q - p
        Lr = float(np.hypot(*v))
        m = int(math.ceil(Lr / KINDS["fence"]["L"]))
        side = np.array([-v[1], v[0]]) / Lr          # +y of the section
        for i in range(m):
            c = p + v * (i + 0.5) / m
            k = heading(side)
            th = k * 2 * math.pi / HEADINGS
            out.append({"kind": "fence", "c": c, "k": k, "th": th, "poly": rect(c, th, Lr / m, 0.2), "season": False})
    return out


# ---------------------------------------------------------------- cover
class Cover:
    def __init__(self, centre):
        from cover import _kernels
        b = np.load(WORK / "bldg.npz")
        P = b["verts"][b["tris"][b["tri_k"] < 2]].astype(np.float64)
        mn, mx = P.min(axis=1), P.max(axis=1)
        lo, hi = centre - 400, centre + 400
        keep = (mx[:, 0] > lo[0]) & (mn[:, 0] < hi[0]) & (mx[:, 1] > lo[1]) & (mn[:, 1] < hi[1])
        self.P = P[keep]
        _, _, self.cast = _kernels()
        self.grid = grid_index(self.P, 16.0)

    def __call__(self, pts):
        start, idx, x0, y0, nx, ny = self.grid
        tmax = REACH / np.hypot(CAM[0], CAM[1])
        occ = self.cast(pts, self.P, start, idx, x0, y0, nx, ny, CAM[0], CAM[1], CAM[2], tmax).astype(bool)
        return occ | tree_cover(pts)


def runs(occ):
    """Boolean array -> [i0, i1, ...] covered runs."""
    occ = np.concatenate([[False], occ, [False]]).astype(np.int8)
    d = np.diff(occ)
    return [int(v) for pair in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]) for v in pair]


def main():
    G = Ground()
    park = shapely.Polygon(lv95(DEER_PARK))
    objs = layout(G) + fence(G, park)
    by = {}
    for o in objs:
        by[o["kind"]] = by.get(o["kind"], 0) + 1
    print(len(objs), "objects:", by)

    cov = Cover(np.array(park.centroid.coords[0]))
    kinds = list(KINDS)
    span = {k: round(math.hypot(v["L"], v["W"]) / 2 + SHADOW, 1) for k, v in KINDS.items()}
    us = np.array([1.0, -1.0]) / math.sqrt(2)              # screen-horizontal direction on the ground
    rows, allpts, owner = [], [], []
    for i, o in enumerate(objs):
        spec = KINDS[o["kind"]]
        corners = np.array(o["poly"].exterior.coords)[:4]
        h = float(np.max(G.height(np.vstack([o["c"], corners]))))
        o["h"] = h
        m = int(round(2 * span[o["kind"]] / RES)) + 1
        x = -span[o["kind"]] + RES * np.arange(m)
        p = np.column_stack([o["c"][0] + x * us[0], o["c"][1] + x * us[1], np.full(m, 0.0)])
        p[:, 2] = G.height(p[:, :2]) + spec["eye"]
        allpts.append(p)
        owner.append(np.full(m, i))
    pts, owner = np.concatenate(allpts), np.concatenate(owner)
    occ = cov(pts)
    print(f"{occ.mean() * 100:.1f}% of {len(pts)} market cover samples hidden")
    for i, o in enumerate(objs):
        rows.append([kinds.index(o["kind"]), round(o["c"][0], 2), round(o["c"][1], 2), round(o["h"], 2), o["k"],
                     1 if o["season"] else 0, runs(occ[owner == i])])

    # deer park: free ground and cover on a grid
    shelter = shapely.MultiPoint([])
    b = np.load(WORK / "bldg.npz")
    sel = b["tri_b"] == SHELTER
    if sel.any():
        tri = b["verts"][b["tris"][sel]][:, :, :2]
        shelter = shapely.union_all([shapely.Polygon(t).buffer(0.05) for t in tri if shapely.Polygon(t).area > 1e-3])
    trunks = G.trunks_near(np.array(park.centroid.coords[0]), 45.0)
    blocked = shapely.union_all([shelter.buffer(0.6)] + [shapely.Point(t).buffer(0.8) for t in trunks])
    free = park.buffer(-1.0).difference(blocked)
    a0, b0, a1, b1 = park.bounds
    nx, ny = int(math.ceil((a1 - a0) / GRID)), int(math.ceil((b1 - b0) / GRID))
    ga, gb = np.meshgrid(a0 + GRID * (np.arange(nx) + 0.5), b0 + GRID * (np.arange(ny) + 0.5))
    ga, gb = ga.ravel(), gb.ravel()
    ok = shapely.contains_xy(free, ga, gb)
    gh = G.height(np.column_stack([ga, gb]))
    A = np.column_stack([np.ones(ok.sum()), ga[ok] - a0, gb[ok] - b0])
    plane = np.linalg.lstsq(A, gh[ok], rcond=None)[0]
    dp = np.column_stack([ga, gb, gh + 0.8])
    docc = cov(dp)
    print(f"deer park {park.area:.0f} m2, {ok.sum() * GRID * GRID:.0f} m2 free, {docc[ok].mean() * 100:.1f}% of it hidden")

    import cows
    OUT.write_text(json.dumps({
        "kinds": kinds, "span": [span[k] for k in kinds], "res": RES,
        "objects": rows,
        "deer": {"n": DEER, "grid": [round(a0, 2), round(b0, 2), nx, ny, GRID],
                 "plane": [round(float(v), 4) for v in plane], "free": runs(ok), "cover": runs(docc)},
        "cows": cows.pens(),
    }, separators=(",", ":")))
    print("wrote", OUT, round(OUT.stat().st_size / 1024, 1), "KB")
    return objs, park, free


if __name__ == "__main__":
    main()
