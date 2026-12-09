"""swissTLM3D carriageways in 3D: the grade of every road and railway, on the ground and on bridges.

swissALTI3D, the terrain model, has no bridges: under a deck it shows the road or the stream below,
and near the abutments it often dips before the surveyed bridge outline begins. The TLM lines carry
the height of the carriageway itself. They are used to

- grade the terrain along every carriageway that runs on the ground near a bridge, so the approach
  meets the deck with no step or dip (grade());
- give each deck the height and slope of the lines that run on it (deck_fit());
- add decks where the TLM marks a bridge that the cadastral outline does not cover (extra_decks()).
"""
import math
import pickle

import numpy as np
import shapely

from common import WORK
from fetch_rasters import GX0, GY0

BRIDGE = {"Bruecke", "Bruecke mit Treppe", "Bruecke mit Galerie", "Gedeckte Bruecke", "Steg"}
UNDER = {"Tunnel", "Galerie", "in/auf Gebaeude", "Unterfuehrung", "Unterfuehrung mit Treppe", "Treppe"}
ROAD_HW = {"10m Strasse": 5.0, "8m Strasse": 4.0, "6m Strasse": 3.0, "4m Strasse": 2.0, "3m Strasse": 1.5,
           "2m Weg": 1.0, "1m Weg": 0.5, "2m Wegfragment": 1.0, "1m Wegfragment": 0.5, "Autobahn": 6.0,
           "Autostrasse": 5.0, "Ausfahrt": 3.5, "Einfahrt": 3.5, "Zufahrt": 2.5, "Dienstzufahrt": 2.5,
           "Verbindung": 2.5, "Raststaette": 3.0, "Markierte Spur": 1.5}
REACH = 30.0          # terrain is graded along carriageways up to this far from a bridge
SHOULDER = 3.5        # embankment: the graded corridor blends into the terrain over this width
ELEV = 1.5            # a track this far above the terrain model, with the surface model at track level, runs
                      # on a structure: the slab over Zug station's hall and underpass, a viaduct, an underpass
WALL = 1.0            # the terrain under such a track steps down to the original over this width


class Line:
    __slots__ = ("xy", "z", "d", "g", "kind", "hw", "bridge", "under", "art")

    def __init__(self, C, kind, hw, kb, art):
        self.xy = C[:, :2]
        self.z = C[:, 2]
        self.d = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(self.xy, axis=0).T))])
        self.g = shapely.LineString(self.xy)
        self.kind, self.hw, self.art = kind, hw, art
        self.bridge = kb in BRIDGE
        self.under = kb in UNDER

    def z_at(self, x, y):
        s = shapely.line_locate_point(self.g, shapely.points(np.asarray(x, np.float64), np.asarray(y, np.float64)))
        return np.interp(s, self.d, self.z)


def load():
    out = []
    for f, kind in (("tlm_roads.pkl", "road"), ("tlm_rail.pkl", "rail")):
        names, cols, geom = pickle.load(open(WORK / f, "rb"))
        G = shapely.from_wkb(geom)
        for i, g in enumerate(G):
            if g is None or g.is_empty or not g.has_z:
                continue
            art, kb = cols["OBJEKTART"][i], cols["KUNSTBAUTE"][i]
            if kind == "road":
                hw = ROAD_HW.get(art)
                if hw is None:
                    continue
            else:
                hw = 4.2 if cols["ANZAHL_SPU"][i] == "2" else 2.3
            for p in ([g] if g.geom_type == "LineString" else list(g.geoms)):
                C = np.asarray(p.coords)
                if len(C) >= 2:
                    out.append(Line(C, kind, hw, kb, art))
    return out


def _parts(g):
    if g.is_empty:
        return []
    if g.geom_type == "LineString":
        return [g]
    return [q for q in getattr(g, "geoms", []) if q.geom_type == "LineString" and not q.is_empty]


def _node(D, E, N):
    """Value of the 2 m grid D (north-up from GX0/GY0) at the node nearest each point."""
    cc = np.clip(np.floor((np.asarray(E) - GX0) / 2.0).astype(int), 0, D.shape[1] - 1)
    rr = np.clip(np.floor((GY0 - np.asarray(N)) / 2.0).astype(int), 0, D.shape[0] - 1)
    return D[rr, cc]


def elevated(L, D0, dsm_at, mask):
    """Parts of rail line L inside the canton that stand ELEV or more above the terrain model D0 where the
    surface model has something at track level (within 1.5 m): track slabs, viaducts and underpasses that
    the cadastral survey gives no bridge outline. swissALTI3D shows the floor below them, so without
    this the track dips into the hall or the road underneath. Runs under 4 m are dropped; each run is
    extended 1 m at both ends."""
    from shapely.ops import substring
    if L.kind != "rail" or L.bridge or L.under:
        return []
    n = max(3, int(L.g.length) + 1)
    s = np.linspace(0.0, L.g.length, n)
    q = shapely.get_coordinates(shapely.line_interpolate_point(L.g, s))
    z = np.interp(s, L.d, L.z)
    el = (z - _node(D0, q[:, 0], q[:, 1]) >= ELEV) & (dsm_at(q[:, 0], q[:, 1]) >= z - 1.5)
    el &= _node(mask, q[:, 0], q[:, 1]) > 0
    out = []
    i = 0
    while i < n:
        if not el[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and el[j + 1]:
            j += 1
        s0, s1 = max(s[i] - 1.0, 0.0), min(s[j] + 1.0, L.g.length)
        if s1 - s0 >= 4.0:
            out.append(substring(L.g, s0, s1))
        i = j + 1
    return out


def bridge_zone(lines, av_bridges, ground_at, canton):
    """Where the terrain is under a deck: the cadastral bridge outlines and the parts of TLM bridge lines
    beyond them that stand 1 m or more above the terrain (decks of their own in prep.py), at their
    width. Separate polygons."""
    avu = shapely.union_all(av_bridges)
    shapely.prepare(avu)
    shapely.prepare(canton)
    bl = []
    for L in lines:
        if not L.bridge or not canton.intersects(L.g):
            continue
        for p in _parts(L.g.intersection(canton).difference(avu)):
            if p.length < 1.0:
                continue
            n = max(2, int(p.length))
            q = shapely.get_coordinates(shapely.line_interpolate_point(p, np.linspace(0, 1, n), normalized=True))
            if (L.z_at(q[:, 0], q[:, 1]) - ground_at(q[:, 0], q[:, 1])).max() >= 1.0:
                bl.append(p.buffer(L.hw, cap_style="flat"))
    return [g for g in shapely.get_parts(shapely.union_all(list(av_bridges) + bl)) if g.area > 1.0]


def grade(D0, dsm_at, lines, zone_parts, mask):
    """Terrain D0 (2 m grid, north-up from GX0/GY0) with every on-ground carriageway near a bridge set to
    its TLM height: in full up to REACH/2 from the bridge, fading out by REACH; across the carriageway in
    full to half its width plus 0.5 m, blended into the terrain over SHOULDER beyond. A line that passes
    under a deck may grade the ground under it; an approach that ends at the abutment may not. Only
    nodes inside the canton (mask) change. Returns the new grid and the number of nodes moved > 0.3 m."""
    H, W = D0.shape
    tree = shapely.STRtree(zone_parts)
    bestd = np.full(D0.shape, np.inf, np.float32)
    tz = np.zeros(D0.shape, np.float32)
    wt = np.zeros(D0.shape, np.float32)
    ceil = np.full(D0.shape, -np.inf, np.float32)     # highest carriageway whose core covers the node
    for L in lines:
        if L.under:
            continue
        near = tree.query(L.g, predicate="dwithin", distance=REACH)
        if not len(near):
            continue
        local = shapely.union_all([zone_parts[i] for i in near])
        crosses = not L.bridge and sum(p.length for p in _parts(L.g.intersection(local))) > 2.0
        reach = L.hw + SHOULDER
        for p in _parts(L.g.intersection(local.buffer(REACH))):
            if p.length < 1.0:
                continue
            x0, y0, x1, y1 = p.buffer(reach).bounds
            c0 = max(0, int(math.floor((x0 - GX0) / 2 - 0.5)))
            c1 = min(W - 1, int(math.ceil((x1 - GX0) / 2 - 0.5)))
            r0 = max(0, int(math.floor((GY0 - y1) / 2 - 0.5)))
            r1 = min(H - 1, int(math.ceil((GY0 - y0) / 2 - 0.5)))
            if c1 < c0 or r1 < r0:
                continue
            rr, cc = np.mgrid[r0:r1 + 1, c0:c1 + 1]
            rr, cc = rr.ravel(), cc.ravel()
            m = mask[rr, cc] > 0
            rr, cc = rr[m], cc[m]
            if not len(rr):
                continue
            E = GX0 + (cc + 0.5) * 2.0
            N = GY0 - (rr + 0.5) * 2.0
            pts = shapely.points(E, N)
            d = shapely.distance(p, pts)
            m = d < reach
            if not m.any():
                continue
            rr, cc, E, N, d, pts = rr[m], cc[m], E[m], N[m], d[m], pts[m]
            s = shapely.line_locate_point(p, pts)
            near_xy = shapely.get_coordinates(shapely.line_interpolate_point(p, s))
            z = L.z_at(near_xy[:, 0], near_xy[:, 1])
            ok = ~(((s < 0.05) | (s > p.length - 0.05)) & (d > L.hw + 0.5))       # not beyond the ends
            core = ok & (d <= L.hw + 0.5)
            np.maximum.at(ceil, (rr[core], cc[core]), z[core].astype(np.float32))
            dz = shapely.distance(local, pts)
            inz = dz <= 0.0
            if L.bridge:          # graded only beside its parts that run off any deck, near the ground
                ok &= ~inz & ~shapely.contains_xy(local, near_xy[:, 0], near_xy[:, 1])
            elif crosses:
                ok &= ~inz | (z < dsm_at(E, N) - 1.5)      # under a deck only where the line runs below it
            else:
                ok &= ~inz
            ok &= d < bestd[rr, cc]
            w = np.clip((reach - d) / (SHOULDER - 0.5), 0.0, 1.0) * np.clip((REACH - dz) / (0.5 * REACH), 0.0, 1.0)
            rr, cc, d, z, w = rr[ok], cc[ok], d[ok], z[ok], w[ok]
            bestd[rr, cc] = d
            tz[rr, cc] = z
            wt[rr, cc] = w
    # tracks on structures the survey does not outline (elevated()): the terrain is raised to the track in
    # full along the whole run, whatever the distance to a bridge, and steps down over WALL beside it;
    # never inside a survey or TLM deck, where the road or stream below must stay
    zone_all = shapely.union_all(zone_parts) if len(zone_parts) else shapely.Polygon()
    shapely.prepare(zone_all)
    ed = np.full(D0.shape, np.inf, np.float32)
    ez = np.zeros(D0.shape, np.float32)
    ew = np.zeros(D0.shape, np.float32)
    for L in lines:
        for p in elevated(L, D0, dsm_at, mask):
            reach = L.hw + 0.5 + WALL
            x0, y0, x1, y1 = p.buffer(reach).bounds
            c0 = max(0, int(math.floor((x0 - GX0) / 2 - 0.5)))
            c1 = min(W - 1, int(math.ceil((x1 - GX0) / 2 - 0.5)))
            r0 = max(0, int(math.floor((GY0 - y1) / 2 - 0.5)))
            r1 = min(H - 1, int(math.ceil((GY0 - y0) / 2 - 0.5)))
            if c1 < c0 or r1 < r0:
                continue
            rr, cc = np.mgrid[r0:r1 + 1, c0:c1 + 1]
            rr, cc = rr.ravel(), cc.ravel()
            m = mask[rr, cc] > 0
            rr, cc = rr[m], cc[m]
            E = GX0 + (cc + 0.5) * 2.0
            N = GY0 - (rr + 0.5) * 2.0
            pts = shapely.points(E, N)
            d = shapely.distance(p, pts)
            s = shapely.line_locate_point(p, pts)
            m = (d < reach) & ~(((s < 0.05) | (s > p.length - 0.05)) & (d > L.hw + 0.5))
            # inside a deck only within 2.5 m of its edge: the step down to the road lies under the deck,
            # not in front of the deck's end
            inz = shapely.contains_xy(zone_all, E, N)
            if inz.any():
                inz[inz] = shapely.distance(zone_all.boundary, pts[inz]) > 2.5
            m &= ~inz
            m &= d < ed[rr, cc]
            if not m.any():
                continue
            rr, cc, d, pts, s = rr[m], cc[m], d[m], pts[m], s[m]
            near_xy = shapely.get_coordinates(shapely.line_interpolate_point(p, s))
            z = L.z_at(near_xy[:, 0], near_xy[:, 1])
            core = d <= L.hw + 0.5
            np.maximum.at(ceil, (rr[core], cc[core]), z[core].astype(np.float32))
            ed[rr, cc] = d
            ez[rr, cc] = z
            ew[rr, cc] = np.clip((reach - d) / WALL, 0.0, 1.0)
    # never dig a lower carriageway's corridor into the core of a higher one beside or above it (slip
    # roads under an interchange, a road alongside a viaduct)
    wt[tz < ceil - 1.5] = 0.0
    D = D0.copy()
    sel = np.isfinite(bestd)
    dz = np.clip(tz[sel] - D0[sel], -6.0, 6.0) * wt[sel]
    D[sel] = D0[sel] + dz
    up = (ew > 0) & (ez > D)
    D[up] = D[up] + (ez[up] - D[up]) * ew[up]
    return D, int((np.abs(D - D0) > 0.3).sum())


def deck_fit(g, cands):
    """Deck height through the TLM lines that run on outline g: a plane (c0, c1, c2, Em, Nm) and the
    residual profile [(points, dz)] along each of those lines, or (None, None). Only the top group
    of lines counts: a line far below the highest one passes under the deck. With one line the plane
    has no cross slope."""
    groups = []
    gb = g.buffer(0.8)
    for L in cands:
        for p in _parts(L.g.intersection(gb)):
            if p.length < 1.5:
                continue
            n = max(3, int(p.length / 2.0) + 1)
            q = shapely.get_coordinates(shapely.line_interpolate_point(p, np.linspace(0, 1, n), normalized=True))
            groups.append((q, L.z_at(q[:, 0], q[:, 1]), L, p.length))
    if not groups:
        return None, None
    top = max(float(np.median(z)) for _, z, _, _ in groups)
    groups = [x for x in groups if float(np.median(x[1])) > top - 2.5]
    P = np.concatenate([q for q, _, _, _ in groups])
    Z = np.concatenate([z for _, z, _, _ in groups])
    xm, ym = P[:, 0].mean(), P[:, 1].mean()
    Pc = P - [xm, ym]
    _, sv, Vt = np.linalg.svd(Pc, full_matrices=False)
    if sv[1] / math.sqrt(len(P)) < 1.0:
        # the points lie within a metre of one line (one track, or tracks end to end): a grade along it
        # and no cross slope, which a slight bend in the line would otherwise set at random
        u = Vt[0]
        t = Pc @ u
        k0, k1 = np.linalg.lstsq(np.column_stack([np.ones(len(P)), t]), Z, rcond=None)[0]
        c = np.array([k0, k1 * u[0], k1 * u[1]])
    else:
        A = np.column_stack([np.ones(len(P)), Pc])
        lam = 1e-3 * len(P)                 # ridge: little cross slope where the lines barely define one
        c = np.linalg.solve(A.T @ A + np.diag([0.0, lam, lam]), A.T @ Z)
    gl = math.hypot(c[1], c[2])
    if gl > 0.08:                           # lines at several levels (ramps beside a road): keep the plane sane
        c[1:] *= 0.08 / gl
        c[0] = float(np.median(Z - c[1] * (P[:, 0] - xm) - c[2] * (P[:, 1] - ym)))
    # each line's own heights as residuals from the plane: the deck follows the nearest line
    prof = [(q, (z - (c[0] + c[1] * (q[:, 0] - xm) + c[2] * (q[:, 1] - ym))).astype(np.float64))
            for q, z, _, _ in groups]
    if max(np.abs(r).max() for _, r in prof) < 0.05:
        prof = None
    kinds = {L.kind for _, _, L, _ in groups}
    return (float(c[0]), float(c[1]), float(c[2]), float(xm), float(ym), prof), ("rail" if "rail" in kinds else "road")


def extra_decks(lines, av_decks, ground_at, canton, deck_z):
    """Deck outlines along TLM bridge lines inside the canton where the cadastral survey has no deck at
    the line's height: gaps between survey outlines, approaches beyond them, whole bridges missing from
    the survey, a ramp under another deck. The line must stand 1 m or more above the terrain. A line
    that only grazes a survey outline (within 0.3 m) adds nothing. Returns [(polygon, line)]."""
    from shapely.ops import substring
    out = []
    tree = shapely.STRtree([g for g, _ in av_decks])
    shapely.prepare(canton)
    for L in lines:
        if not L.bridge or not canton.intersects(L.g):
            continue
        cover = []
        for i in tree.query(L.g.buffer(L.hw), predicate="intersects"):
            g, c = av_decks[i]
            inn = _parts(L.g.intersection(g))
            if not inn:
                cover.append(g)              # beside the line: a neighbouring carriageway's deck
                continue
            q = np.concatenate([shapely.get_coordinates(shapely.line_interpolate_point(p, np.linspace(0, 1, 5), normalized=True))
                                for p in inn])
            if np.median(np.abs(deck_z(c, q[:, 0], q[:, 1]) - L.z_at(q[:, 0], q[:, 1]))) < 2.5:
                cover.append(g)
        cov = shapely.union_all(cover).buffer(0.3) if cover else shapely.Polygon()
        free = L.g.intersection(canton)
        if not cov.is_empty:
            free = free.difference(cov)
        for p in _parts(free):
            if p.length < 0.2:
                continue
            s0 = L.g.project(shapely.Point(p.coords[0]))
            s1 = L.g.project(shapely.Point(p.coords[-1]))
            s0, s1 = min(s0, s1) - 0.6, max(s0, s1) + 0.6        # overlap the survey decks: no joint gap
            p = substring(L.g, max(s0, 0.0), min(s1, L.g.length))
            if p.length < 1.0:
                continue
            n = max(2, int(p.length))
            q = shapely.get_coordinates(shapely.line_interpolate_point(p, np.linspace(0, 1, n), normalized=True))
            clr = L.z_at(q[:, 0], q[:, 1]) - ground_at(q[:, 0], q[:, 1])
            if clr.max() < 1.0:
                continue
            poly = p.buffer(L.hw, cap_style="flat").intersection(canton)
            if poly.area > 1.0:
                out.append((poly, L))
    return out
