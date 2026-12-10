"""Open road galleries on the Zugerstrasse in Walchwil: a house's terrace spans the cantonal road on a row of
columns along the lake side. Zugerstrasse 88 ("Grafstatt") and 94. Measured on swissALTI3D and swissSURFACE3D
profiles across the road every 1 to 6 m, the swissBUILDINGS3D roofs, the cadastral land cover and street-level
photographs (KartaView, 2017 to 2022): a concrete slab with a deep edge beam, square columns on a concrete barrier
at the lake-side edge of the carriageway, a concrete retaining wall on the hill side.

No. 94: swissALTI3D carries the slab as ground (423.0 m, the road below at 417.1 to 416.9 m; swissTLM3D draws the
road as "Galerie"). prep.prep_grade cuts the terrain under the slab down to the road; the slab comes back as a part
whose top takes the survey's land cover there (garden, the paved forecourt of the house).
No. 88: the terrain is the road (415.4 m); the survey's terraces (420.9 and 424.0 m) span it, and the house walls
reach down to the road's hill-side edge. render.World cuts the walls inside the gallery at the slab's underside.

Each gallery has a frame along the road: s along the axis p0 -> p1, o to its left (the hill side, east).
  edge   o of the slab's lake-side edge      cols  o of the column row and the barrier
  wall   o of the retaining wall              back  o of the slab's hill-side edge (cut galleries)
  top    slab top; deck its depth             bay   column spacing; road  road height at s0 and s1
"""
import pickle

import numpy as np
import shapely

from common import E0, N0, WORK

GALLERIES = [
    dict(name="Zugerstrasse 94", p0=(2680644.0, 1218550.0), p1=(2680664.0, 1218478.0), s0=15.0, s1=61.8,
         edge=-4.5, cols=-4.0, wall=4.2, back=6.8, top=423.0, deck=0.9, bay=6.0, road=(417.15, 416.85),
         cut=True, egid=None),
    # the survey roofs make the top (420.9 m; over the south end a roof at 424.0 m); the lake edge at o = -8.9
    dict(name="Zugerstrasse 88", p0=(2680754.0, 1218270.0), p1=(2680767.0, 1218195.0), s0=38.6, s1=55.6,
         edge=-8.9, cols=-4.6, wall=1.85, back=None, top=420.9, deck=0.8, bay=5.5, road=(415.4, 415.35),
         cut=False, egid=318877,
         outline=[(39.3, -8.9), (56.0, -8.8), (55.3, 1.85), (38.5, 1.85)],
         fascia=[((38.5, 1.85), (39.3, -8.9), 420.9), ((39.3, -8.9), (50.8, -8.85), 420.9),
                 ((50.8, -8.85), (56.0, -8.8), 420.9), ((56.0, -8.8), (55.3, 1.85), 420.9)]),
]
CUT_LAKE = 2.0      # the terrain is cut this far beyond the slab's lake edge (to the road height at most)
CUT_BACK = 1.6      # and this far behind the retaining wall, under the slab
PORTAL = 5.0        # before and after a cut gallery the carriageway is cut to the road height at most
COL = 0.6           # column side (m)

# land-cover class of the cadastral survey -> ramp of the slab top
TOP_RAMP = {0: "plaza", 1: "asphalt", 2: "pave", 3: "garden", 5: "asphalt", 7: "plaza", 8: "meadow", 11: "garden",
            13: "meadow", 19: "meadow", 20: "garden"}


def frame(G):
    """Axis origin (LV95), unit direction u and left normal n."""
    p0, p1 = np.asarray(G["p0"], np.float64), np.asarray(G["p1"], np.float64)
    u = (p1 - p0) / np.hypot(*(p1 - p0))
    return p0, u, np.array([-u[1], u[0]])


def to_xy(G, s, o, local=True):
    """(s, o) in the gallery frame to plan coordinates: local a, b (default) or LV95."""
    p0, u, n = frame(G)
    q = p0 + np.multiply.outer(np.asarray(s, np.float64), u) + np.multiply.outer(np.asarray(o, np.float64), n)
    return q - [E0, N0] if local else q


def to_so(G, E, N):
    p0, u, n = frame(G)
    d = np.stack([np.asarray(E, np.float64) - p0[0], np.asarray(N, np.float64) - p0[1]], -1)
    return d @ u, d @ n


def road_z(G, s):
    return np.interp(s, [G["s0"], G["s1"]], G["road"])


def poly(G, s0, s1, o0, o1, local=False):
    return shapely.Polygon([tuple(to_xy(G, s, o, local)) for s, o in ((s0, o0), (s1, o0), (s1, o1), (s0, o1))])


def cut(D, gx0, gy0, cell=2.0):
    """Lower the terrain nodes under the slabs of the cut galleries to the road (prep.prep_grade). D is the
    graded terrain on the 2 m grid, node (r, c) at (gx0 + (c + 0.5) cell, gy0 - (r + 0.5) cell). Under the
    slab, to the retaining wall and a little behind it: the road height. Up to CUT_LAKE beyond the lake edge,
    and on the carriageway PORTAL before and after: the road height at most (the terrain model smears the
    slab's edges over a node or two). Returns the number of nodes changed."""
    n = 0
    for G in GALLERIES:
        if not G["cut"]:
            continue
        box = poly(G, G["s0"] - PORTAL, G["s1"] + PORTAL, G["edge"] - CUT_LAKE, G["back"]).bounds
        c0, c1 = int((box[0] - gx0) / cell), int((box[2] - gx0) / cell) + 1
        r0, r1 = int((gy0 - box[3]) / cell), int((gy0 - box[1]) / cell) + 1
        cc, rr = np.meshgrid(np.arange(c0, c1 + 1), np.arange(r0, r1 + 1))
        E, N = gx0 + (cc + 0.5) * cell, gy0 - (rr + 0.5) * cell
        s, o = to_so(G, E, N)
        zr = road_z(G, np.clip(s, G["s0"], G["s1"]))
        inside = (s >= G["s0"]) & (s <= G["s1"])
        under = inside & (o >= G["edge"]) & (o <= G["wall"] + CUT_BACK)
        fringe = inside & (o >= G["edge"] - CUT_LAKE) & (o < G["edge"])
        portal = ~inside & (s >= G["s0"] - PORTAL) & (s <= G["s1"] + PORTAL) & (o >= G["edge"] - CUT_LAKE) & (o <= 3.0)
        new = D[rr, cc].copy()
        new[under] = zr[under]
        low = fringe | portal
        new[low] = np.minimum(new[low], zr[low] + 0.05)
        n += int((np.abs(new - D[rr, cc]) > 0.05).sum())
        D[rr, cc] = new
    return n


def tree_z(E, N, z):
    """Trees on a cut gallery's slab stand on its top, not on the road below."""
    z = np.array(z, np.float64)
    for G in GALLERIES:
        if not G["cut"]:
            continue
        s, o = to_so(G, E, N)
        on = (s >= G["s0"]) & (s <= G["s1"]) & (o >= G["edge"]) & (o <= G["back"])
        z[on] = np.maximum(z[on], G["top"])
    return z


def ground():
    """The carriageway under the slabs, as asphalt over the survey's land cover there (garden, building)."""
    return [(poly(G, G["s0"], G["s1"], G["cols"], G["wall"]), 1, 0.0) for G in GALLERIES]


def _box(G, s0, s1, o0, o1, z0, z1):
    """A box in the gallery frame: faces in local a, b and absolute z."""
    R = [tuple(to_xy(G, s, o)) for s, o in ((s0, o0), (s1, o0), (s1, o1), (s0, o1))]
    return ([(1, [(*R[i], z0), (*R[(i + 1) % 4], z0), (*R[(i + 1) % 4], z1), (*R[i], z1)]) for i in range(4)]
            + [(0, [(*p, z1) for p in R])])


def _wall(G, a, b, z0, z1):
    """A vertical face from (s, o) point a to b."""
    A, B = to_xy(G, *a), to_xy(G, *b)
    return (1, [(*A, z0), (*B, z0), (*B, z1), (*A, z1)])


def _top(G):
    """The slab top of a cut gallery, split along the survey's land cover: [(polygon in local a, b, ramp)]."""
    S = poly(G, G["s0"], G["s1"], G["edge"], G["back"])
    L = pickle.load(open(WORK / "land.pkl", "rb"))
    pieces, rest = [], S
    for w, c in zip(L["wkb"], L["cls"]):
        g = shapely.from_wkb(w)
        if not g.intersects(S):
            continue
        part = g.intersection(S)
        if part.area < 0.5:
            continue
        pieces.append((part, TOP_RAMP.get(int(c), "garden")))
        rest = rest.difference(g)
    if rest.area > 0.5:
        pieces.append((rest, "garden"))
    out = []
    for g, ramp in pieces:
        for p in getattr(g, "geoms", [g]):
            if p.geom_type != "Polygon" or p.area < 0.5:
                continue
            for t in shapely.delaunay_triangles(p).geoms:     # convex pieces for add_part's fans
                if t.area > 1e-3 and p.contains(t.representative_point()):
                    out.append((np.asarray(t.exterior.coords)[:3] - [E0, N0], ramp))
    return out


def parts(ground_z):
    """Hand-modelled parts: [(faces, style, wall ramp, roof ramp, mesh, noink)], style 23 (plain)."""
    out = []
    for G in GALLERIES:
        s0, s1, top = G["s0"], G["s1"], G["top"]
        under = top - G["deck"]
        zr0 = min(G["road"]) - 0.4
        # slab: the top (cut galleries; elsewhere the survey roof) and the edge beam
        if G["cut"]:
            by = {}
            for tri, ramp in _top(G):
                by.setdefault(ramp, []).append((0, [(x, y, top) for x, y in tri]))
            for ramp, faces in by.items():
                out.append((faces, 23, "w_conc", ramp, False, True))
            e, b = G["edge"], G["back"]
            beam = [_wall(G, (s0, e), (s1, e), under, top), _wall(G, (s0, b), (s0, e), under, top),
                    _wall(G, (s1, e), (s1, b), under, top)]
        else:
            beam = [_wall(G, a, b, under, zt) for a, b, zt in G["fascia"]]
        for f in beam:      # one face per part: a part's walls face away from its centre
            out.append(([f], 23, "w_conc", "r_light", False, False))
        # retaining wall on the hill side
        out.append((_box(G, s0 - 0.5, s1 + 0.5, G["wall"], G["wall"] + 0.4, zr0, under), 23, "w_conc", "r_light",
                    False, False))
        # barrier along the column row, with a taller block at each column; the columns
        c = G["cols"]
        out.append((_box(G, s0 - 1.0, s1 + 1.0, c - 0.3, c + 0.3, zr0, max(G["road"]) + 1.0), 23, "w_conc",
                    "r_light", False, False))
        n = max(2, int(round((s1 - s0) / G["bay"])))
        for k in range(n):
            s = s0 + (k + 0.5) * (s1 - s0) / n
            zr = float(road_z(G, s))
            out.append((_box(G, s - 0.7, s + 0.7, c - 0.45, c + 0.45, zr0, zr + 1.45), 23, "w_conc", "r_light",
                        False, False))
            out.append((_box(G, s - COL / 2, s + COL / 2, c - COL / 2, c + COL / 2, zr + 1.4, under + 0.05), 23,
                        "w_conc", "r_light", False, False))
    return out


def clip_walls(V, T, K, Bi, info):
    """Cut the survey walls of a gallery's house at the slab's underside where they stand inside the gallery
    (to the retaining wall and 0.6 m behind it). Vertices are not shared between triangles: z is set in place.
    Returns the number of vertices moved."""
    egid = np.array([d["egid"] for d in info])
    moved = 0
    for G in GALLERIES:
        if G["egid"] is None:
            continue
        under = G["top"] - G["deck"]
        for bi in np.nonzero(egid == G["egid"])[0]:
            t = np.nonzero((Bi == bi) & (K == 1))[0]
            vi = T[t].ravel()
            s, o = to_so(G, V[vi, 0] + E0, V[vi, 1] + N0)
            sel = (s > G["s0"] - 1.5) & (s < G["s1"] + 1.5) & (o < G["wall"] + 0.6) & (V[vi, 2] < under)
            V[vi[sel], 2] = under
            moved += int(sel.sum())
    return moved


def tris():
    """The slabs, columns and barriers as triangles (local a, b, z), for the cover of the traffic layer."""
    out = []
    for faces, *_ in parts(lambda a, b: 0.0):
        for _, P in faces:
            P = np.asarray(P, np.float64)
            for i in range(1, len(P) - 1):
                out.append([P[0], P[i], P[i + 1]])
    return np.array(out, np.float64).reshape(-1, 3, 3)


def covers_line(E, N):
    """Whether a road line (LV95 points) runs through one of the galleries modelled here."""
    for G in GALLERIES:
        s, o = to_so(G, np.asarray(E), np.asarray(N))
        if ((s > G["s0"]) & (s < G["s1"]) & (o > G["edge"]) & (o < G["wall"])).any():
            return True
    return False
