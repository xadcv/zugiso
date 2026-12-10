"""Motorway lane markings and signs along the A4 and the A14.

swissTLM3D gives each carriageway as a directed 3D line; the cadastral survey gives the asphalt, but
neither has lanes or signs. OpenStreetMap (ODbL) has the lane count of every carriageway, the
junctions with their numbers and names, the destinations on the exit ramps and the sign gantries.

    uv run python motorway.py fetch     # OSM API extracts along the motorways -> RAW/osm/mw/*.osm
    uv run python motorway.py build     # -> WORK/marks.pkl, WORK/signs.pkl, public/data/signs.json

Markings follow the Swiss standard (SSV / VSS 40 851): lanes 3.5 to 3.75 m, a solid edge line on
the left and right of each carriageway, broken lane lines of 6 m dashes and 12 m gaps. The offsets
were measured on SWISSIMAGE 10 cm at Hünenberg (3 lanes): left edge line 0.7 m left of the TLM
axis, lane lines every 3.55 m to its right, the right edge line after the last lane, then the hard
shoulder. Signs are SSV 4.xx motorway direction signs: white on green, the exit number in a box.
"""
import collections
import json
import math
import re
import pickle
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET

import numpy as np
import shapely

from common import E0, N0, RAW, REPO, WORK, canton_lv95
from tlm import BRIDGE

MW = {"Autobahn", "Ausfahrt", "Einfahrt", "Autostrasse"}
CELL = 0.008                    # OSM API extract size, degrees
OSM = RAW / "osm" / "mw"
LANE = 3.55                     # lane width, m
EDGE_L = -0.7                   # left edge line, m right of the TLM axis
LINE_W = 0.52                   # drawn width: the ground raster is 0.5 m, a line must cover a cell centre
DASH, GAP = 6.0, 12.0


def corridors():
    names, cols, geom = pickle.load(open(WORK / "tlm_roads.pkl", "rb"))
    C = canton_lv95().buffer(300)
    out = []
    for i, w in enumerate(geom):
        if cols["OBJEKTART"][i] not in MW:
            continue
        g = shapely.force_2d(shapely.from_wkb(w))
        if g.intersects(C):
            out.append(g.intersection(C))
    return shapely.unary_union(out)


PBF = RAW / "osm" / "ch" / "switzerland-latest.osm.pbf"
PBF_URL = "https://download.openstreetmap.fr/extracts/europe/switzerland-latest.osm.pbf"
EXTRACT = RAW / "osm" / "motorway.pkl"


def pbf():
    """The Swiss OpenStreetMap extract (ODbL), downloaded once."""
    if not PBF.exists():
        PBF.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(PBF_URL, headers={"User-Agent": "Mozilla/5.0"})
        tmp = PBF.with_suffix(".part")
        with urllib.request.urlopen(req, timeout=600) as r, open(tmp, "wb") as f:
            while chunk := r.read(1 << 22):
                f.write(chunk)
        tmp.rename(PBF)
    return PBF


def fetch():
    """OSM motorway ways, junctions and gantries around the canton, from the Swiss extract (ODbL)."""
    pbf()
    from pyogrio import raw
    from pyproj import Transformer
    tr = Transformer.from_crs(2056, 4326, always_xy=True)
    x0, y0, x1, y1 = canton_lv95().buffer(3000).bounds
    lo0, la0 = tr.transform(x0, y0)
    lo1, la1 = tr.transform(x1, y1)
    bbox = (min(lo0, lo1), min(la0, la1), max(lo0, lo1), max(la0, la1))
    out = {}
    for layer, where in (("lines", "highway IN ('motorway','motorway_link','trunk','trunk_link') OR man_made='gantry'"),
                         ("points", "highway='motorway_junction' OR man_made='gantry' OR other_tags LIKE '%gantry%'")):
        meta, _, geom, fields = raw.read(PBF, layer=layer, bbox=bbox, where=where)
        cols = dict(zip(meta["fields"], fields))
        tags = []
        for i in range(len(geom)):
            t = {k: str(v[i]) for k, v in cols.items() if k not in ("other_tags", "z_order") and v[i] not in (None, "")}
            ot = cols.get("other_tags")
            if ot is not None and ot[i]:
                t.update(dict(re.findall(r'"((?:[^"\\]|\\.)*)"=>"((?:[^"\\]|\\.)*)"', ot[i])))
            tags.append(t)
        out[layer] = (list(geom), tags)
        print(layer, len(geom))
    pickle.dump(out, open(EXTRACT, "wb"))


# ------------------------------------------------------------------ OSM
def load_osm():
    """Motorway ways (LV95 lines with tags), junction nodes and gantries from the extract."""
    from pyproj import Transformer
    tr = Transformer.from_crs(4326, 2056, always_xy=True)
    X = pickle.load(open(EXTRACT, "rb"))

    def lv95(w):
        g = shapely.from_wkb(w)
        C = shapely.get_coordinates(g)
        E, N = tr.transform(C[:, 0], C[:, 1])
        return shapely.set_coordinates(g, np.column_stack([E, N]))

    roads, gantries, junctions = [], [], []
    for w, t in zip(*X["lines"]):
        g = lv95(w)
        (gantries if t.get("man_made") == "gantry" else roads).append({"g": g, "tags": t})
    for w, t in zip(*X["points"]):
        g = lv95(w)
        if t.get("highway") == "motorway_junction":
            junctions.append({"xy": (g.x, g.y), "ref": t.get("ref"), "name": t.get("name"), "tags": t})
        else:
            gantries.append({"g": g, "tags": t})
    return roads, junctions, gantries


# ------------------------------------------------------------------ markings
def tlm_lines():
    """TLM motorway carriageways and ramps near the canton: (kind, art, 3D coords, kunstbaute)."""
    names, cols, geom = pickle.load(open(WORK / "tlm_roads.pkl", "rb"))
    C = canton_lv95().buffer(200)
    out = []
    for i, w in enumerate(geom):
        art = cols["OBJEKTART"][i]
        if art not in ("Autobahn", "Ausfahrt", "Einfahrt"):
            continue
        g = shapely.from_wkb(w)
        if g is None or g.is_empty or not g.intersects(C):
            continue
        for p in getattr(g, "geoms", [g]):
            out.append((art, np.asarray(p.coords), cols["KUNSTBAUTE"][i]))
    return out


def chains(lines):
    """Directed TLM pieces merged end to start into continuous chains (3D, metre stations)."""
    key = lambda p: (round(p[0], 1), round(p[1], 1))
    starts = {}
    for k, (_, C, _) in enumerate(lines):
        starts.setdefault(key(C[0]), []).append(k)
    ends = collections.Counter(key(C[-1]) for _, C, _ in lines)
    used, out = set(), []
    order = sorted(range(len(lines)), key=lambda k: ends.get(key(lines[k][1][0]), 0))
    for k in order:
        if k in used:
            continue
        # walk back to a chain start: a piece whose start no single other piece ends at
        seq = [k]
        used.add(k)
        while True:
            nxt = starts.get(key(lines[seq[-1]][1][-1]), [])
            nxt = [n for n in nxt if n not in used]
            if len(nxt) != 1 or len(starts.get(key(lines[seq[-1]][1][-1]), [])) != 1:
                break
            if ends[key(lines[seq[-1]][1][-1])] != 1:
                break
            seq.append(nxt[0])
            used.add(nxt[0])
        out.append(seq)
    # join chains whose end meets the start of another chain head-to-tail (pieces visited out of order)
    head = {key(lines[c[0]][1][0]): n for n, c in enumerate(out)}
    merged, gone = [], set()
    for n, c in enumerate(out):
        if n in gone:
            continue
        while True:
            e = key(lines[c[-1]][1][-1])
            m = head.get(e)
            if m is None or m == n or m in gone or ends[e] != 1 or len(starts.get(e, [])) != 1:
                break
            c = c + out[m]
            gone.add(m)
        merged.append(c)
    return [c for n, c in enumerate(merged)]


def stations(C, step):
    """Points every `step` m along the 3D polyline C: xyz, unit direction, station."""
    d = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(C[:, :2], axis=0).T))])
    s = np.arange(0.0, d[-1] + 1e-6, step)
    P = np.column_stack([np.interp(s, d, C[:, j]) for j in range(3)])
    seg = np.clip(np.searchsorted(d, s, side="right") - 1, 0, len(C) - 2)
    D = C[seg + 1, :2] - C[seg, :2]
    D /= np.maximum(np.hypot(D[:, 0], D[:, 1]), 1e-9)[:, None]
    # smooth the direction over +-6 m so a kinked survey line does not swing the offsets
    k = max(1, int(6 / step))
    Ds = np.array([D[max(0, i - k):i + k + 1].sum(0) for i in range(len(D))])
    Ds /= np.maximum(np.hypot(Ds[:, 0], Ds[:, 1]), 1e-9)[:, None]
    return P, Ds, s


class Asphalt:
    """Surveyed carriageway asphalt (cadastral class 1 and road deck tops) for cross profiles."""

    def __init__(self, corridor):
        polys = []
        for f in ("land.pkl", "decktop.pkl"):
            L = pickle.load(open(WORK / f, "rb"))
            for w, c in zip(L["wkb"], L["cls"]):
                if c == 1:
                    g = shapely.from_wkb(w)
                    if g.intersects(corridor):
                        polys.append(g)
        self.polys = polys
        self.tree = shapely.STRtree(polys)

    def band(self, p, nr, lo, hi, at):
        """The asphalt interval [L, R] along p + nr*s, s in [lo, hi], that contains s = at (or None)."""
        a = (p[0] + nr[0] * lo, p[1] + nr[1] * lo)
        b = (p[0] + nr[0] * hi, p[1] + nr[1] * hi)
        seg = shapely.LineString([a, b])
        iv = []
        for k in self.tree.query(seg, predicate="intersects"):
            x = self.polys[k].intersection(seg)
            for q in getattr(x, "geoms", [x]):
                if q.is_empty or q.geom_type != "LineString":
                    continue
                c = np.asarray(q.coords)[:, :2]
                t = (c - a) @ np.asarray(nr) + lo
                iv.append((t.min(), t.max()))
        if not iv:
            return None
        iv.sort()
        m = [list(iv[0])]
        for x0, x1 in iv[1:]:
            if x0 <= m[-1][1] + 0.3:
                m[-1][1] = max(m[-1][1], x1)
            else:
                m.append([x0, x1])
        for x0, x1 in m:
            if x0 - 0.5 <= at <= x1 + 0.5:
                return x0, x1
        return None


def _smooth(v, k):
    """Median then mean filter over +-k samples, NaN-aware (gaps take the neighbours' value)."""
    v = np.asarray(v, float)
    ok = ~np.isnan(v)
    if not ok.any():
        return v
    if not ok.all():
        v = np.interp(np.arange(len(v)), np.nonzero(ok)[0], v[ok])
    m = np.array([np.median(v[max(0, i - k):i + k + 1]) for i in range(len(v))])
    return np.array([m[max(0, i - k // 2):i + k // 2 + 1].mean() for i in range(len(m))])


def osm_lanes(roads):
    """Sample points of OSM motorway ways: xy, unit travel direction, lane count."""
    P, D, Lk = [], [], []
    for r in roads:
        t = r["tags"]
        if t.get("highway") not in ("motorway", "motorway_link"):
            continue
        try:
            n = int(t.get("lanes", "0").split(";")[0])
        except ValueError:
            continue
        g = r["g"]
        C = np.asarray(g.segmentize(4.0).coords)
        if t.get("oneway") == "-1":
            C = C[::-1]
        d = np.diff(C, axis=0)
        d /= np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-9)[:, None]
        P.append(0.5 * (C[1:] + C[:-1]))
        D.append(d)
        Lk.append(np.full(len(d), n if t.get("highway") == "motorway" else -n))
    from scipy.spatial import cKDTree
    P, D, Lk = np.concatenate(P), np.concatenate(D), np.concatenate(Lk)
    return cKDTree(P), P, D, Lk


def lane_count(osm, p, d, default):
    tree, P, D, Lk = osm
    idx = tree.query_ball_point(p[:2], 14.0)
    best, bd = default, 1e9
    for i in idx:
        if D[i] @ d < 0.8 or Lk[i] <= 0:
            continue
        dist = np.hypot(*(P[i] - p[:2]))
        if dist < bd:
            best, bd = Lk[i], dist
    return best


def carriageways():
    """Every motorway carriageway and ramp near the canton as a chain sampled every metre, with the
    lateral offsets of its left and right edge lines (m right of the TLM axis) and its lane count."""
    lines = tlm_lines()
    roads, _, _ = load_osm()
    osm = osm_lanes(roads)
    corridor = shapely.unary_union([shapely.LineString(C[:, :2]) for _, C, _ in lines]).buffer(40)
    asph = Asphalt(corridor)
    canton = canton_lv95().buffer(30)
    shapely.prepare(canton)
    bridges = [shapely.LineString(C[:, :2]) for _, C, kb in lines if kb in BRIDGE]
    tunnels = [shapely.LineString(C[:, :2]) for _, C, kb in lines if kb in ("Tunnel", "Galerie", "Unterfuehrung")]
    btree, ttree = shapely.STRtree(bridges), shapely.STRtree(tunnels)
    from prep import deck_z
    decks = [(shapely.from_wkb(w), c) for w, c in pickle.load(open(WORK / "bridges.pkl", "rb"))]
    dtree = shapely.STRtree([g for g, _ in decks])
    mw = [k for k, (art, _, _) in enumerate(lines) if art == "Autobahn"]
    rp = [k for k, (art, _, _) in enumerate(lines) if art != "Autobahn"]
    # opposite carriageways: all motorway pieces, for the median centre
    mw_xy = np.concatenate([stations(lines[k][1], 4.0)[0][:, :2] for k in mw])
    mw_d = np.concatenate([stations(lines[k][1], 4.0)[1] for k in mw])
    from scipy.spatial import cKDTree
    mw_tree = cKDTree(mw_xy)
    out = []
    stats = collections.Counter()
    for group, kind in ((mw, "mw"), (rp, "ramp")):
        sub = [lines[k] for k in group]
        for ch in chains(sub):
            C = np.concatenate([sub[ch[0]][1]] + [sub[k][1][1:] for k in ch[1:]])
            if len(C) < 2:
                continue
            P, D, s = stations(C, 1.0)
            if s[-1] < 8:
                continue
            nr = np.column_stack([D[:, 1], -D[:, 0]])
            pts = shapely.points(P[:, 0], P[:, 1])
            inside = shapely.contains(canton, pts)
            # on a deck: inside a deck outline whose surface lies at the carriageway's height
            ond = np.zeros(len(s), bool)
            for q in dtree.query(shapely.LineString(C[:, :2]).buffer(2)):
                g, c = decks[q]
                inn = shapely.contains(g, pts)
                if inn.any():
                    zd = deck_z(c, P[inn, 0], P[inn, 1])
                    ond[np.nonzero(inn)[0][np.abs(zd - P[inn, 2]) < 2.0]] = True
            for q in btree.query(shapely.LineString(C[:, :2]).buffer(30)):
                ond |= shapely.distance(bridges[q], pts) < 0.5
            # distance along the chain to the nearest station on a deck
            bd = np.full(len(s), 99.0)
            if ond.any():
                sd = s[ond]
                j = np.clip(np.searchsorted(sd, s), 1, len(sd)) 
                bd = np.minimum(np.abs(s - sd[j - 1]), np.abs(sd[np.minimum(j, len(sd) - 1)] - s))
            td = np.full(len(s), 99.0)
            for q in ttree.query(shapely.LineString(C[:, :2]).buffer(5)):
                td = np.minimum(td, shapely.distance(tunnels[q], pts))
            # cross profiles every 5 m
            k5 = np.arange(0, len(s), 5)
            Lft, Rgt, N, A0, A1 = [], [], [], [], []
            for i in k5:
                if kind == "mw":
                    n = lane_count(osm, P[i], D[i], 2)
                    N.append(n)
                    bnd = asph.band(P[i], nr[i], -14.0, 22.0, 2.0)
                    # opposite carriageway on the left
                    pair = None
                    for j in mw_tree.query_ball_point(P[i, :2] - nr[i] * 6.0, 9.0):
                        if mw_d[j] @ D[i] < -0.9:
                            o = (mw_xy[j] - P[i, :2]) @ nr[i]
                            if -16.0 < o < -1.5 and (pair is None or o > pair):
                                pair = o
                    if bnd is not None and pair is not None and bnd[0] < 0.5 * pair:
                        left = 0.5 * pair + 1.1          # shared asphalt: barrier on the median centre
                        stats["pair"] += 1
                    elif bnd is not None and -4.0 < bnd[0] < 1.5:
                        left = bnd[0] + 0.35             # the asphalt ends at a green or paved median
                        stats["edge"] += 1
                    else:
                        left = EDGE_L
                        stats["none"] += 1
                    right = left + n * LANE + 0.1
                    if bnd is not None and n * 3.2 < bnd[1] - 0.35 - left < n * LANE + 0.1:
                        right = bnd[1] - 0.35            # narrow carriageway: lanes squeezed to fit
                    Lft.append(left)
                    Rgt.append(right)
                else:
                    bnd = asph.band(P[i], nr[i], -8.0, 8.0, 0.0)
                    if bnd is not None and 3.0 < bnd[1] - bnd[0] < 9.5:
                        Lft.append(bnd[0] + 0.35)
                        Rgt.append(bnd[1] - 0.35)
                    else:
                        Lft.append(np.nan)
                        Rgt.append(np.nan)
                A0.append(np.nan if bnd is None else bnd[0])
                A1.append(np.nan if bnd is None else bnd[1])
            Lft, Rgt = np.asarray(Lft), np.asarray(Rgt)
            okp = ~np.isnan(Lft)
            if not okp.any():
                continue
            cw = {"kind": kind, "C": C, "P": P, "D": D, "s": s, "nr": nr, "g": shapely.LineString(P[:, :2]),
                  "on": inside & (td > 0.5), "bridge": ond, "near_b": bd < 15.0,
                  "Lf": np.interp(s, s[k5], _smooth(Lft, 6)), "Rg": np.interp(s, s[k5], _smooth(Rgt, 6)),
                  "valid": np.interp(s, s[k5], okp.astype(float)) > 0.99,
                  "A1": np.interp(s, s[k5], _smooth(A1, 6)), "A0": np.interp(s, s[k5], _smooth(A0, 6))}
            cw["N"] = np.interp(s, s[k5], np.asarray(N, float)) if kind == "mw" else np.ones(len(s))
            out.append(cw)
    print("profiles", dict(stats), "carriageways", len(out))
    return out


def build_marks(cws=None):
    cws = cws or carriageways()
    out = {"ground": [], "deck": []}

    def emit(cw, off, on):
        """One marking line: offsets `off` (m right of the axis) at the chain's stations, drawn where `on`."""
        Q = cw["P"][:, :2] + cw["nr"] * off[:, None]
        on = on & cw["on"]
        for layer, sel in (("ground", (~cw["bridge"] | cw["near_b"]) & on), ("deck", (cw["bridge"] | cw["near_b"]) & on)):
            if not sel.any():
                continue
            idx = np.nonzero(sel)[0]
            for run in np.split(idx, np.nonzero(np.diff(idx) > 1)[0] + 1):
                if len(run) >= 2:
                    out[layer].append(shapely.LineString(Q[run]).buffer(LINE_W / 2, cap_style="flat"))

    for cw in cws:
        if cw["kind"] == "ramp":
            emit(cw, cw["Lf"], cw["valid"])
            emit(cw, cw["Rg"], cw["valid"])
            continue
        Lf, Rg, Nn, s = cw["Lf"], cw["Rg"], cw["N"], cw["s"]
        nL = np.rint(Nn).astype(int)
        emit(cw, Lf, np.ones(len(s), bool))
        emit(cw, Rg, np.ones(len(s), bool))
        dash = (s % (DASH + GAP)) < DASH
        for k in range(1, int(nL.max())):
            emit(cw, Lf + k * (Rg - Lf) / np.maximum(Nn, 1), dash & (nL > k))
    print("marks: ground", len(out["ground"]), "deck", len(out["deck"]))
    res = {layer: [shapely.to_wkb(g) for g in G if not g.is_empty] for layer, G in out.items()}
    pickle.dump(res, open(WORK / "marks.pkl", "wb"))


# ------------------------------------------------------------------ signs
CLEAR = 5.3                     # panel bottom over the highest carriageway it spans, m
ROW_H = 0.62                    # one line of destinations on a panel, m


def _key(p):
    return (round(p[0], 1), round(p[1], 1))


def osm_graph(roads):
    """Directed OSM motorway ways (coords in travel order, tags) and the ways leaving each node."""
    W = []
    for r in roads:
        t = r["tags"]
        if t.get("highway") not in ("motorway", "motorway_link"):
            continue
        C = np.asarray(r["g"].coords)
        if t.get("oneway") == "-1":
            C = C[::-1]
        W.append((C, t))
    out, inc = collections.defaultdict(list), collections.defaultdict(list)
    for k, (C, _) in enumerate(W):
        out[_key(C[0])].append(k)
        inc[_key(C[-1])].append(k)
    return W, out, inc


def _follow(W, out, k, tag="destination", hops=8):
    """Tags of the first way carrying `tag` on k or the ways that follow it (while there is one way on)."""
    for _ in range(hops):
        C, t = W[k]
        if t.get(tag):
            return t
        nxt = out.get(_key(C[-1]), [])
        same = [n for n in nxt if W[n][1].get("highway") == t.get("highway")]
        nxt = same if len(same) == 1 else nxt
        if len(nxt) != 1:
            return None
        k = nxt[0]
    return None


def _split(v, n=4):
    return [x.strip() for x in (v or "").split(";") if x.strip()][:n]


def _ref(v):
    """'A 4' / 'A4;A14' -> 'A4' (the first motorway number on the sign)."""
    for x in _split(v):
        x = x.replace(" ", "")
        if x:
            return x
    return None


def junction_info(J, W, out, inc):
    """For each OSM junction: the exit branch (rightmost way leaving the node), the through branch, the
    per-lane destinations of the way arriving and whether it is a motorway interchange."""
    res = []
    for j in J:
        k = _key(j["xy"])
        leave = out.get(k, [])
        arrive = [n for n in inc.get(k, []) if W[n][1].get("highway") == "motorway"]
        if len(leave) < 2 or not arrive:
            continue
        Ci, ti = W[arrive[0]]
        d_in = Ci[-1] - Ci[-2]
        d_in /= np.hypot(*d_in)

        def turn(n):
            C = W[n][0]
            q = C[min(len(C) - 1, 3)] - C[0]
            q = q / max(np.hypot(*q), 1e-9)
            return d_in[0] * q[1] - d_in[1] * q[0]        # > 0 left, < 0 right

        leave = sorted(leave, key=turn)                    # rightmost first
        ex, th = leave[0], leave[-1]
        te, tt = _follow(W, out, ex) or W[ex][1], _follow(W, out, th) or W[th][1]
        n_in = int((ti.get("lanes") or "2").split(";")[0])
        lanes = None
        if ti.get("destination:lanes"):
            dl = ti["destination:lanes"].split("|")
            rl = (ti.get("destination:ref:lanes") or "").split("|")
            cl = (ti.get("destination:colour:lanes") or "").split("|")
            if len(dl) == n_in:
                lanes = [(dl[i], rl[i] if i < len(rl) else "", cl[i] if i < len(cl) else "") for i in range(n_in)]
        exit_d = te.get("destination") or (te.get("destination:lanes") or "").replace("|", ";")
        res.append({"xy": np.asarray(j["xy"]), "ref": j["ref"], "name": j["name"] or "",
                    "verz": (j["name"] or "").startswith("Verzweigung"),
                    "exit": (exit_d, te.get("destination:ref") or "", te.get("destination:colour") or ""),
                    "through": (tt.get("destination") or "", tt.get("destination:ref") or "", ""),
                    "lanes": lanes, "n_exit": int((W[ex][1].get("lanes") or "1").split(";")[0])})
    return res


def _box(c, u, v, w, d, z0, z1, top=True):
    """Faces of a box centred on c (xy), width w along u, depth d along v, from z0 to z1."""
    c, u, v = np.asarray(c, float), np.asarray(u, float), np.asarray(v, float)
    R = [c - u * w / 2 - v * d / 2, c + u * w / 2 - v * d / 2, c + u * w / 2 + v * d / 2, c - u * w / 2 + v * d / 2]
    R = [tuple(p - [E0, N0]) for p in R]
    f = [(1, [(*R[i], z0), (*R[(i + 1) % 4], z0), (*R[(i + 1) % 4], z1), (*R[i], z1)]) for i in range(4)]
    if top:
        f.append((0, [(*p, z1) for p in R]))
    return f


class Signs:
    def __init__(self):
        self.parts = []             # (faces, wall ramp, roof ramp, mesh)
        self.panels = []            # sign faces for the viewer

    def part(self, faces, wall, roof="r_slate", mesh=False):
        self.parts.append((faces, wall, roof, mesh))

    def panel(self, c, z0, D, w, h, rows, bg="green", shield=None, arrows=(), num=None, dist=None, kind="dir"):
        """A sign board facing traffic that travels along D: front face centred on c at z0..z0+h."""
        D = np.asarray(D, float)
        nr = np.array([D[1], -D[0]])
        c = np.asarray(c, float)
        face = {"green": "w_sign", "blue": "w_signb", "dark": "w_glass", "white": "w_white"}[bg]
        self.part(_box(c - D * 0.04, nr, D, w, 0.08, z0, z0 + h), face, "r_slate")
        self.part(_box(c + D * 0.06, nr, D, w, 0.12, z0 + 0.05, z0 + h - 0.05), "w_conc", "r_light")
        # what the tiles show of the lettering: a white streak per line, a red route shield
        y = z0 + h - 0.45
        for r in rows[:4]:
            tw = min(w - 0.6, 0.3 + 0.27 * len(r))
            self.part(_box(c - D * 0.1 + nr * (-(w - 0.6) / 2 + tw / 2), nr, D, tw, 0.04, y - 0.12, y + 0.12, False),
                      "w_white", "r_white")
            y -= ROW_H
        if shield:
            self.part(_box(c - D * 0.1 + nr * (w / 2 - 0.55), nr, D, 0.7, 0.04, z0 + h - 0.75, z0 + h - 0.25, False),
                      "w_crimson", "r_red")
        if num:
            self.part(_box(c + nr * (w / 2 - 0.75), nr, D, 1.3, 0.1, z0 - 0.7, z0 - 0.05), "w_white", "r_white")
        vis = D[0] + D[1] > 0.15
        if vis:
            self.panels.append({"a": round(c[0] - E0, 2), "b": round(c[1] - N0, 2), "z": round(z0 + h / 2, 2),
                                "ux": round(nr[0], 4), "uy": round(nr[1], 4), "w": round(w, 2), "h": round(h, 2),
                                "bg": bg, "rows": rows[:4], "shield": shield, "arrows": [round(x, 2) for x in arrows],
                                "num": num, "dist": dist, "kind": kind})

    def posts(self, pts, z_top, D):
        D = np.asarray(D, float)
        nr = np.array([D[1], -D[0]])
        for p, zg in pts:
            self.part(_box(p, nr, D, 0.45, 0.45, zg - 0.3, z_top), "w_grey", "r_slate")


def _rows_h(n, extra=0.0):
    return max(1.4, 0.5 + ROW_H * n + extra)


def build_signs(cws=None):
    cws = cws or carriageways()
    roads, J, G = load_osm()
    W, out, inc = osm_graph(roads)
    jinfo = junction_info(J, W, out, inc)
    canton = canton_lv95()
    shapely.prepare(canton)
    from fetch_rasters import open_mm
    from prep import dtm_at
    dtm = open_mm("dtm2")
    mws = [cw for cw in cws if cw["kind"] == "mw"]
    S = Signs()

    def ground(p):
        return float(dtm_at(dtm, np.array([p[0]]), np.array([p[1]]))[0])

    def at(cw, i):
        return cw["P"][i], cw["D"][i], cw["nr"][i]

    def lane_w(cw, i):
        return (cw["Rg"][i] - cw["Lf"][i]) / max(cw["N"][i], 1)

    # junctions on each carriageway: (carriageway, station index)
    on_cw = []
    for ji in jinfo:
        best = None
        for cw in mws:
            d = cw["g"].distance(shapely.Point(ji["xy"]))
            if d < 12 and (best is None or d < best[0]):
                best = (d, cw)
        if best is None:
            continue
        cw = best[1]
        i = int(round(cw["g"].project(shapely.Point(ji["xy"]))))
        i = min(i, len(cw["s"]) - 1)
        on_cw.append((ji, cw, i))

    def next_junction(cw, i, reach=1600):
        c = [(ji, k) for ji, cw2, k in on_cw if cw2 is cw and i + 5 < k <= i + reach]
        return min(c, key=lambda x: x[1]) if c else None

    def dest_panels(cw, i, ji, zb, beam_c):
        """Einspurtafeln over the lanes at station i for the junction ahead."""
        P, D, nr = at(cw, i)
        n = max(1, int(round(cw["N"][i])))
        lw = lane_w(cw, i)
        if ji["lanes"] and len(ji["lanes"]) == n:
            lanes = ji["lanes"]
        else:
            e = min(ji["n_exit"], n - 1) if n > 1 else 0
            lanes = [ji["through"]] * (n - e) + [ji["exit"]] * e
        groups = []
        for k, ln in enumerate(lanes):
            if groups and groups[-1][2] == ln[0]:
                groups[-1][1] = k
            else:
                groups.append([k, k, ln[0], ln[1], ln[2]])
        hs = []
        for g in groups:
            hs.append(_rows_h(len(_split(g[2])), 0.55))      # room for the lane arrows
        h = max(hs)
        for k0, k1, dest, ref, col in groups:
            rows = _split(dest)
            if not rows:
                continue
            mid = cw["Lf"][i] + (k0 + k1 + 1) / 2 * lw
            w = float(np.clip((k1 - k0 + 1) * lw - 0.6, 3.2, 7.4))
            arrows = [cw["Lf"][i] + (k + 0.5) * lw - mid for k in range(k0, k1 + 1)]
            is_exit = dest == ji["exit"][0] and k1 == n - 1 and len(groups) > 1
            num = {"t": ji["ref"], "k": "verz" if ji["verz"] else "exit"} if is_exit and ji["ref"] else None
            c = beam_c + nr * (mid - (beam_c - P[:2]) @ nr) - D * 0.7
            S.panel(c, zb, D, w, h, rows, "blue" if col == "blue" else "green", _ref(ref), arrows, num)
        return h

    # -------------------------------------------------- gantries mapped in OpenStreetMap
    used = collections.defaultdict(list)          # carriageway id -> stations with destination boards
    for gt in G:
        g = gt["g"]
        if g.geom_type != "LineString":
            continue
        mid = g.interpolate(0.5, normalized=True)
        if not canton.contains(mid):
            continue
        C = np.asarray(g.coords)
        ext = shapely.LineString([C[0] + (C[0] - C[-1]) / max(g.length, 1e-9) * 4,
                                  C[-1] + (C[-1] - C[0]) / max(g.length, 1e-9) * 4])
        hits = []
        for cw in cws:
            x = cw["g"].intersection(ext)
            if x.is_empty:
                continue
            p = x if x.geom_type == "Point" else x.geoms[0] if hasattr(x, "geoms") else x.centroid
            i = min(int(round(cw["g"].project(p))), len(cw["s"]) - 1)
            hits.append((cw, i))
        if not hits:
            continue
        if any(cw["kind"] == "mw" for cw, _ in hits):
            hits = [h for h in hits if h[0]["kind"] == "mw"]
        cw0, i0 = hits[0]
        P0, D0, nr0 = at(cw0, i0)
        # extents across the beam axis (t, metres along nr0 from the first crossing)
        spans, zr = [], max(cw["P"][i, 2] for cw, i in hits)
        for cw, i in hits:
            P, D, nr = at(cw, i)
            sg = 1.0 if nr @ nr0 > 0 else -1.0
            t = (P[:2] - P0[:2]) @ nr0
            a0 = cw["A0"][i] if not np.isnan(cw["A0"][i]) else cw["Lf"][i] - 1.0
            a1 = cw["A1"][i] if not np.isnan(cw["A1"][i]) else cw["Rg"][i] + 2.5
            spans.append(sorted([t + sg * a0, t + sg * a1]))
        lo = min(s[0] for s in spans) - 0.9
        hi = max(s[1] for s in spans) + 0.9
        typ = gt["tags"].get("gantry:type", "")
        boards = []
        for cw, i in hits:
            if cw["kind"] != "mw":
                continue
            nj = next_junction(cw, i)
            if typ in ("destination_sign", "") and nj is not None and nj[1] - i < (1600 if typ else 900):
                boards.append((cw, i, nj[0]))
        zb = zr + CLEAR
        hmax = 1.0
        beam_c = P0[:2]
        for cw, i, ji in boards:
            hmax = max(hmax, dest_panels(cw, i, ji, zb, beam_c + nr0 * ((at(cw, i)[0][:2] - P0[:2]) @ nr0)))
            used[id(cw)].append(i)
        if not boards:
            # lane signals (and a blank message sign on traffic information gantries)
            for cw, i in hits:
                P, D, nr = at(cw, i)
                n = max(1, int(round(cw["N"][i])))
                lw = lane_w(cw, i)
                base = beam_c + nr0 * ((P[:2] - P0[:2]) @ nr0)
                for k in range(n):
                    off = cw["Lf"][i] + (k + 0.5) * lw
                    c = base + nr * off - D * 0.6
                    S.part(_box(c, nr, D, 0.95, 0.35, zb + 0.2, zb + 1.15), "w_glass", "r_slate")
                    if D[0] + D[1] > 0.15:
                        S.panels.append({"a": round(c[0] - E0, 2), "b": round(c[1] - N0, 2), "z": round(zb + 0.675, 2),
                                         "ux": round(nr[0], 4), "uy": round(nr[1], 4), "w": 0.95, "h": 0.95,
                                         "bg": "dark", "rows": [], "shield": None, "arrows": [], "num": None,
                                         "dist": None, "kind": "lane"})
                if typ == "traffic_information" and cw["kind"] == "mw":
                    mid = cw["Lf"][i] + n * lw / 2
                    S.panel(base + nr * mid - D * 0.6, zb + 1.4, D, min(n * lw - 1.0, 7.0), 1.5, [], "dark", kind="vms")
                    hmax = max(hmax, 2.9)
            hmax = max(hmax, 1.4)
        # truss and posts
        z0, z1 = zb + 0.15, zb + max(1.2, hmax - 0.15)
        a = P0[:2] + nr0 * lo
        b = P0[:2] + nr0 * hi
        S.part(_box(0.5 * (a + b), nr0, D0, hi - lo, 0.9, z0, z1), "w_mesh", "r_light", mesh=True)
        pts = [(a, ground(a)), (b, ground(b))]
        S.posts([(p, zg if zg > zr - 3 else zr - 0.3) for p, zg in pts], z1 + 0.2, D0)

    # -------------------------------------------------- roadside announcements and exit signs
    for ji, cw, ij in on_cw:
        if ji["ref"] is None or not canton.contains(shapely.Point(ji["xy"])):
            continue
        ahead = [k for k in used[id(cw)] if ij - 1300 < k < ij]
        rows = _split(ji["exit"][0], 3)
        if not rows:
            continue
        name = ji["name"].replace("Verzweigung ", "")
        num = {"t": ji["ref"], "k": "verz" if ji["verz"] else "exit"}
        if not ahead:
            for dist in (1000, 500):
                i = ij - dist
                if i < 0 or not cw["on"][i]:
                    continue
                P, D, nr = at(cw, i)
                off = (cw["A1"][i] if not np.isnan(cw["A1"][i]) else cw["Rg"][i] + 2.5) + 2.2
                rr = ([name] if name and name not in rows else []) + rows
                h = _rows_h(len(rr), 0.5)
                w = 4.4
                c = P[:2] + nr * (off + w / 2)
                zg = ground(c)
                zg = zg if zg > P[2] - 3 else P[2]
                S.panel(c, zg + 2.0, D, w, h, rr, "green", _ref(ji["exit"][1]), (), num, f"{dist} m", kind="adv")
                S.posts([(c - nr * (w / 2 - 0.4), zg), (c + nr * (w / 2 - 0.4), zg)], zg + 2.0 + h - 0.2, D)
        if ji["verz"]:
            continue
        # the exit sign in the gore: where the ramp leaves the motorway's right edge line by 3 m
        P, D, nr = at(cw, ij)
        best = None
        for r in cws:
            q0 = r["P"][0, :2] - P[:2]
            if r["kind"] != "ramp" or not (-20 < q0 @ D < 450) or abs(q0 @ nr) > 30 or r["D"][0] @ D < 0.8:
                continue
            for k in range(0, min(len(r["s"]), 400), 2):
                q = r["P"][k, :2]
                m = min(int(round(cw["g"].project(shapely.Point(q)))), len(cw["s"]) - 1)
                o = (q - cw["P"][m, :2]) @ cw["nr"][m]
                gap = (o + r["Lf"][k]) - cw["Rg"][m]
                if gap > 3.0:
                    best = (m, 0.5 * (o + r["Lf"][k] + cw["Rg"][m]))
                    break
            if best:
                break
        if best is None:
            continue
        m, off = best
        P, D, nr = at(cw, m)
        c = P[:2] + nr * off
        zg = ground(c)
        zg = zg if zg > P[2] - 3 else P[2]
        S.panel(c, zg + 1.6, D, 2.4, 1.2, ["Ausfahrt"], "green", None, (), None, None, kind="gore")
        S.posts([(c, zg)], zg + 2.6, D)

    print("sign parts", len(S.parts), "faces", len(S.panels))
    pickle.dump(S.parts, open(WORK / "signs.pkl", "wb"))
    (REPO / "public" / "data" / "signs.json").write_text(json.dumps({"panels": S.panels}, ensure_ascii=False,
                                                                     separators=(",", ":")))


def build():
    cws = carriageways()
    build_marks(cws)
    build_signs(cws)


def cmd_info():
    roads, junctions, gantries = load_osm()
    C = canton_lv95().buffer(1500)
    for j in sorted(junctions, key=lambda j: j["xy"][1]):
        if C.contains(shapely.Point(j["xy"])):
            print("junction", j["ref"], j["name"], [round(v) for v in j["xy"]])
    print(len(roads), "ways", len(gantries), "gantries")
    for g in gantries:
        if C.intersects(g["g"]):
            c = g["g"].centroid
            print("gantry", round(c.x), round(c.y), g["tags"])


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "build"
    {"fetch": fetch, "info": cmd_info, "marks": build_marks, "signs": build_signs, "build": build}[cmd]()
