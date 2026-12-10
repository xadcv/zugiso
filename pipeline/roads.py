"""Drivable roads for the traffic layer -> public/data/roads.json.

Source: swissTLM3D road centrelines (fetch_roads.py). Kept: motorways, their slip roads and links,
and streets from 4 m width up with a hard surface, plus 3 m streets in built-up areas. Dropped:
paths, ferries, stairs, fords, roads closed to traffic and farm tracks. Lines are clipped to the
canton; their ends at the border are where cars enter and leave the map.

Heights: the terrain model the tiles stand on, except on bridges (the deck the tiles show, from
prep.py's structures) and in tunnels (the straight grade between the portals; hidden anyway).

Direction: swissTLM3D draws a divided road as two lines but does not record which way each one
runs. Traffic keeps right, so a carriageway runs the way that puts its twin on its left. Exits run
away from the motorway, entries toward it, roundabouts counter-clockwise. Everything else is two-way.

Cover: as for the train routes (cover.py), every metre of every road is tested for a roof, a wall,
a bridge deck or a tree crown between it and the camera; the viewer cuts car pixels there.

Bays: hand-placed queues that the viewer fills by the hour. The taxi rank on the track side of
Dammstrasse at Zug station, and the bus terminal on Alpenstrasse. The forecourt between the
tracks (Alpenstrasse, the loop at the station hall and the underpass to Dammstrasse) is for buses
only: no car is routed through it.
"""
import json
import pickle
from collections import defaultdict

import numpy as np
import shapely
from scipy.spatial import cKDTree

import galleries
from common import E0, KH, N0, REPO, S, WORK, canton_lv95
from fetch_rasters import GX0, GY0, open_mm

OUT = REPO / "public" / "data" / "roads.json"
STEP = 0.2                      # coordinate quantum in roads.json (m)

CLASSES = ["Autobahn", "Autostrasse", "10m Strasse", "8m Strasse", "6m Strasse", "4m Strasse", "3m Strasse",
           "Einfahrt", "Ausfahrt", "Verbindung", "Zufahrt", "Platz", "Raststaette"]
CLS = {c: i for i, c in enumerate(CLASSES)}
NO_ART = {"Treppe", "Steg", "Unterfuehrung mit Treppe", "Bruecke mit Treppe", "Furt", "in/auf Gebaeude"}
HIDE_ART = {"Tunnel", "Galerie", "Unterfuehrung"}
BRIDGE_ART = {"Bruecke", "Gedeckte Bruecke"}

# flags per edge
ONEWAY, REVERSE, URBAN, RESTRICTED, HIDDEN, ROUNDABOUT, BRIDGE = 1, 2, 4, 8, 16, 32, 64
# bits 7-8: what the road carries (TLM VERKEHRSBEDEUTUNG): 3 motorway, 2 through road, 1 link road or
# other cantonal road, 0 local
RANK = {"Hochleistungsstrasse": 3, "Durchgangsstrasse": 2, "Verbindungsstrasse": 1}

# The forecourt between the tracks at Zug station: buses only (LV95 polygon).
BUS_ONLY = [(2681576, 1225170), (2681592, 1225168), (2681640, 1225246), (2681690, 1225262), (2681690, 1225292),
            (2681576, 1225322), (2681558, 1225312), (2681586, 1225236)]

# Queues, LV95 points from the back of the queue to where the front vehicle leaves; `head` is how
# far along the front vehicle waits, `exit` the junction where it joins the streets.
BAYS = [
    {"kind": "taxi", "pts": [(2681536.5, 1225280.6), (2681550.0, 1225291.8), (2681562.0, 1225301.0),
                             (2681563.0, 1225312.0)], "head": 34.0, "gap": 5.6, "exit": (2681563.0, 1225312.0)},
    {"kind": "bus", "pts": [(2681582.0, 1225204.0), (2681577.0, 1225176.0), (2681574.0, 1225164.0)],
     "head": 28.4, "gap": 13.5, "exit": (2681574.0, 1225164.0)},
    {"kind": "bus", "pts": [(2681604.0, 1225230.0), (2681596.0, 1225206.0), (2681589.5, 1225186.0),
                            (2681582.0, 1225170.0), (2681574.0, 1225164.0)],
     "head": 25.3, "gap": 13.5, "exit": (2681574.0, 1225164.0)},
]

EYE = 1.0                       # height above the road at which a car is tested (m)
CAM = (-0.6124, -0.6124, 0.5)   # towards the camera (east, north, up)
REACH = 180.0
K = S * np.sqrt(2.0)            # px per metre across the view (tree sprites)


# ---------------------------------------------------------------- input
def load():
    names, cols, geom = pickle.load(open(WORK / "tlm_roads.pkl", "rb"))
    g = shapely.from_wkb(geom)
    art, kb, rg = cols["OBJEKTART"], cols["KUNSTBAUTE"], cols["RICHTUNGSG"]
    keep = []
    for i in range(len(g)):
        if art[i] not in CLS or kb[i] in NO_ART:
            continue
        if cols["BEFAHRBARK"][i] == "Falsch" or cols["VERKEHRSBE"][i] == "Allgemeines Fahrverbot":
            continue
        if cols["BELAGSART"][i] == "Natur":
            continue
        keep.append(i)
    rows = [{"g": g[i], "cls": CLS[art[i]], "art": kb[i], "wahr": rg[i] == "Wahr", "kreisel": cols["KREISEL"][i] == "Wahr",
             "stufe": int(cols["STUFE"][i]) if cols["STUFE"][i].lstrip("-").isdigit() else 0,
             "restricted": cols["VERKEHRSBE"][i] == "Allgemeine Verkehrsbeschraenkung",
             "rank": RANK.get(cols["VERKEHRSBD"][i], 1 if cols["EIGENTUEME"][i] in ("Kanton", "Bund") else 0),
             "name": cols["STRNAME"][i] or ""} for i in keep]
    print(len(rows), "drivable lines in the box")
    return rows


def bay_lines():
    return [shapely.LineString(b["pts"]) for b in BAYS]


def drop_special(rows):
    """Buses-only forecourt and the taxi lane: no through traffic."""
    bus = shapely.Polygon(BUS_ONLY)
    taxi = shapely.LineString(BAYS[0]["pts"][:3])
    out, nb = [], 0
    for r in rows:
        mid = shapely.line_interpolate_point(r["g"], 0.5, normalized=True)
        if bus.contains(mid) and "Gotthard" not in r["name"]:
            nb += 1
            continue
        if r["cls"] == CLS["3m Strasse"] and r["g"].distance(taxi) < 5:
            nb += 1
            continue
        out.append(r)
    print(nb, "lines kept off the street network (bus forecourt, taxi lane)")
    return out


# ---------------------------------------------------------------- heights
def dtm_at(dtm, E, N):
    c = (E - GX0) / 2.0 - 0.5
    r = (GY0 - N) / 2.0 - 0.5
    c0 = np.clip(np.floor(c).astype(int), 0, dtm.shape[1] - 2)
    r0 = np.clip(np.floor(r).astype(int), 0, dtm.shape[0] - 2)
    fc, fr = np.clip(c - c0, 0, 1), np.clip(r - r0, 0, 1)
    return (dtm[r0, c0] * (1 - fc) * (1 - fr) + dtm[r0, c0 + 1] * fc * (1 - fr) +
            dtm[r0 + 1, c0] * (1 - fc) * fr + dtm[r0 + 1, c0 + 1] * fc * fr).astype(np.float64)


def kernels():
    from numba import njit

    @njit(cache=True)
    def deck_top(pts, P, start, idx, x0, y0, nx, ny, cell):
        out = np.full(len(pts), -1e9)
        for k in range(len(pts)):
            px, py = pts[k, 0], pts[k, 1]
            gx, gy = int((px - x0) // cell), int((py - y0) // cell)
            if gx < 0 or gy < 0 or gx >= nx or gy >= ny:
                continue
            c = gy * nx + gx
            for j in range(start[c], start[c + 1]):
                i = idx[j]
                ax, ay, bx, by, cx, cy = P[i, 0, 0], P[i, 0, 1], P[i, 1, 0], P[i, 1, 1], P[i, 2, 0], P[i, 2, 1]
                d = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
                if abs(d) < 1e-9:
                    continue
                l1 = ((by - cy) * (px - cx) + (cx - bx) * (py - cy)) / d
                l2 = ((cy - ay) * (px - cx) + (ax - cx) * (py - cy)) / d
                l3 = 1.0 - l1 - l2
                if l1 < -1e-6 or l2 < -1e-6 or l3 < -1e-6:
                    continue
                z = l1 * P[i, 0, 2] + l2 * P[i, 1, 2] + l3 * P[i, 2, 2]
                if z > out[k]:
                    out[k] = z
        return out

    @njit(cache=True)
    def simplify(x, y, z, tol_xy, tol_z):
        """3D Douglas-Peucker: keep[] for points that a line through their neighbours misses by more than tol."""
        n = len(x)
        keep = np.zeros(n, np.bool_)
        keep[0] = keep[n - 1] = True
        stack = [(0, n - 1)]
        while stack:
            a, b = stack.pop()
            if b - a < 2:
                continue
            dx, dy = x[b] - x[a], y[b] - y[a]
            L2 = dx * dx + dy * dy
            worst, wi = 0.0, -1
            for i in range(a + 1, b):
                t = ((x[i] - x[a]) * dx + (y[i] - y[a]) * dy) / L2 if L2 > 1e-12 else 0.0
                t = min(1.0, max(0.0, t))
                ex, ey = x[a] + t * dx - x[i], y[a] + t * dy - y[i]
                ez = z[a] + t * (z[b] - z[a]) - z[i]
                e = max(np.sqrt(ex * ex + ey * ey) / tol_xy, abs(ez) / tol_z)
                if e > worst:
                    worst, wi = e, i
            if worst > 1.0:
                keep[wi] = True
                stack.append((a, wi))
                stack.append((wi, b))
        return keep

    return deck_top, simplify


def grid_index(P, cell):
    """Triangles (n, 3, 3) -> uniform grid over their xy extent (start, idx, x0, y0, nx, ny)."""
    from numba import njit

    mn, mx = P.min(axis=1), P.max(axis=1)
    x0, y0 = float(mn[:, 0].min()) - 1, float(mn[:, 1].min()) - 1
    nx, ny = int((mx[:, 0].max() - x0) // cell) + 2, int((mx[:, 1].max() - y0) // cell) + 2
    g0 = ((mn[:, 0] - x0) // cell).astype(np.int64)
    g1 = ((mx[:, 0] - x0) // cell).astype(np.int64)
    h0 = ((mn[:, 1] - y0) // cell).astype(np.int64)
    h1 = ((mx[:, 1] - y0) // cell).astype(np.int64)

    @njit(cache=True)
    def build(g0, g1, h0, h1, nx, ny):
        cnt = np.zeros(nx * ny + 1, np.int64)
        for i in range(len(g0)):
            for gy in range(h0[i], h1[i] + 1):
                for gx in range(g0[i], g1[i] + 1):
                    cnt[gy * nx + gx + 1] += 1
        start = np.cumsum(cnt)
        idx = np.zeros(start[-1], np.int32)
        pos = start[:-1].copy()
        for i in range(len(g0)):
            for gy in range(h0[i], h1[i] + 1):
                for gx in range(g0[i], g1[i] + 1):
                    c = gy * nx + gx
                    idx[pos[c]] = i
                    pos[c] += 1
        return start, idx

    start, idx = build(g0, g1, h0, h1, nx, ny)
    return start, idx, x0, y0, nx, ny


# ---------------------------------------------------------------- geometry
def clip(rows, canton):
    """Clip to the canton; parts keep their row's attributes. Z of the source line is carried
    along (bridges use it where no deck is mapped)."""
    out = []
    for r in rows:
        g3 = r["g"]
        g2 = shapely.force_2d(g3)
        if not canton.intersects(g2):
            continue
        cut = g2 if canton.contains(g2) else canton.intersection(g2)
        c3 = shapely.get_coordinates(g3, include_z=True)
        s3 = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(c3[:, :2], axis=0).T))])
        for p in shapely.get_parts(cut):
            if p.geom_type != "LineString" or p.length < 1.0:
                continue
            q = shapely.get_coordinates(shapely.segmentize(p, 4.0))
            sp = shapely.line_locate_point(g2, shapely.points(q))
            zt = np.interp(sp, s3, c3[:, 2])
            out.append({**r, "xy": q, "zt": zt})
    print(len(out), "lines inside the canton")
    return out


def heights(parts):
    dtm = open_mm("dtm2")
    st = np.load(WORK / "struct.npz")
    P = st["verts"][st["tris"]].astype(np.float64)
    top = (st["kind"] == 2) & (st["n"][:, 2] > 0.5)
    deck_top, simplify = kernels()
    T = P[top]
    start, idx, x0, y0, nx, ny = grid_index(T, 16.0)
    nb = 0
    for r in parts:
        xy = r["xy"]
        z = dtm_at(dtm, xy[:, 0], xy[:, 1])
        dz = deck_top(xy - (E0, N0), T, start, idx, x0, y0, nx, ny, 16.0)
        bridge = r["art"] in BRIDGE_ART or r["stufe"] > 0
        on = dz > -1e8
        snap = on & (bridge | (dz - z < 2.5))
        if bridge:
            # the decks follow the TLM heights (prep.py), so a bridge line keeps its own heights, also
            # where it grazes the edge of a deck outline
            z = np.where(on, np.maximum(dz, r["zt"]), r["zt"])
        else:
            z = np.where(snap, np.maximum(dz, z), z)
        nb += int(snap.any())
        if r["art"] in HIDE_ART or r["stufe"] < 0:
            s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])
            z = np.interp(s, [0, s[-1]], [z[0], z[-1]])
        r["z"] = z
    print(nb, "lines on bridge decks")
    for r in parts:
        x, y, z = r["xy"][:, 0], r["xy"][:, 1], r["z"]
        k = simplify(x, y, z, 0.35, 0.25)
        r["xy"], r["z"] = r["xy"][k], z[k]


# ---------------------------------------------------------------- graph
def nodes_of(parts, boundary):
    key = lambda p: (round(p[0] * 5), round(p[1] * 5))
    ids, pos = {}, []
    for r in parts:
        for end in (0, -1):
            k = key(r["xy"][end])
            if k not in ids:
                ids[k] = len(pos)
                pos.append(r["xy"][end])
        r["n0"], r["n1"] = ids[key(r["xy"][0])], ids[key(r["xy"][-1])]
    pos = np.array(pos)
    # line ends that miss the next line by a metre or two: join them
    deg = np.bincount([n for r in parts for n in (r["n0"], r["n1"])], minlength=len(pos))
    tree = cKDTree(pos)
    to = np.arange(len(pos))
    for i in np.nonzero(deg == 1)[0]:
        if to[i] != i or boundary.distance(shapely.Point(pos[i])) < 3.0:
            continue
        near = [j for j in tree.query_ball_point(pos[i], 3.0) if j != i and to[j] == j]
        if near:
            j = min(near, key=lambda j: np.hypot(*(pos[j] - pos[i])))
            to[i] = j
    for r in parts:
        for end, k in ((0, "n0"), (-1, "n1")):
            if to[r[k]] != r[k]:
                r[k] = int(to[r[k]])
                r["xy"][end] = pos[r[k]]
    used = np.unique([n for r in parts for n in (r["n0"], r["n1"])])
    new = -np.ones(len(pos), np.int64)
    new[used] = np.arange(len(used))
    for r in parts:
        r["n0"], r["n1"] = int(new[r["n0"]]), int(new[r["n1"]])
    print(int(np.sum(to != np.arange(len(pos)))), "loose line ends joined")
    return pos[used]


def tangent(xy, at):
    i = min(max(at, 0), len(xy) - 2)
    t = xy[i + 1] - xy[i]
    return t / max(np.hypot(*t), 1e-9)


def directions(parts, npos):
    """Sets r['dir']: +1 the way the line is drawn, -1 against it, 0 both ways."""
    for r in parts:
        r["dir"] = 0
    # roundabouts: counter-clockwise about the middle of their ring
    ring = [r for r in parts if r["kreisel"]]
    adj = defaultdict(list)
    for i, r in enumerate(ring):
        adj[r["n0"]].append(i)
        adj[r["n1"]].append(i)
    seen = set()
    for i in range(len(ring)):
        if i in seen:
            continue
        comp, todo = [], [i]
        while todo:
            j = todo.pop()
            if j in seen:
                continue
            seen.add(j)
            comp.append(j)
            for n in (ring[j]["n0"], ring[j]["n1"]):
                todo += adj[n]
        c = np.concatenate([ring[j]["xy"] for j in comp]).mean(axis=0)
        for j in comp:
            xy = ring[j]["xy"]
            m = len(xy) // 2
            t = xy[min(m + 1, len(xy) - 1)] - xy[max(m - 1, 0)]
            d = xy[m] - c
            ring[j]["dir"] = 1 if d[0] * t[1] - d[1] * t[0] > 0 else -1
    # slip roads: exits run away from the motorway, entries toward it
    mot = {n for r in parts if r["cls"] <= 1 for n in (r["n0"], r["n1"])}
    ramps = [r for r in parts if r["cls"] in (CLS["Einfahrt"], CLS["Ausfahrt"])]
    links = [r for r in parts if r["cls"] == CLS["Verbindung"]]      # short links join ramps to the motorway
    radj = defaultdict(list)
    for r in ramps + links:
        radj[r["n0"]].append((r["n1"], r))
        radj[r["n1"]].append((r["n0"], r))
    dist = {n: 0 for n in mot}
    front = list(mot)
    while front:
        nxt = []
        for n in front:
            for m, _ in radj[n]:
                if m not in dist:
                    dist[m] = dist[n] + 1
                    nxt.append(m)
        front = nxt
    for r in ramps:
        a, b = dist.get(r["n0"]), dist.get(r["n1"])
        if a is None or b is None or a == b:
            continue
        away = 1 if b > a else -1
        r["dir"] = away if r["cls"] == CLS["Ausfahrt"] else -away
    for r in links:
        for m, o, sign in ((r["n0"], r["n1"], 1), (r["n1"], r["n0"], -1)):
            if m not in mot or o in mot:
                continue
            kinds = {x["cls"] for _, x in radj[o] if x is not r and x["cls"] != CLS["Verbindung"]}
            if kinds == {CLS["Ausfahrt"]}:
                r["dir"] = sign
            elif kinds == {CLS["Einfahrt"]}:
                r["dir"] = -sign
    # a slip road the hop count left open (both ends equally far from the motorway) runs on from
    # the one slip road of its own kind that it continues
    for _ in range(4):
        for r in ramps:
            if r["dir"]:
                continue
            for n, s in ((r["n0"], 1), (r["n1"], -1)):
                nb = [x for _, x in radj[n] if x is not r and x["cls"] == r["cls"] and x["dir"]]
                if len(nb) == 1:
                    x = nb[0]
                    into = (x["n1"] == n) == (x["dir"] > 0)
                    r["dir"] = s if into else -s
                    break
    # divided roads: the twin carriageway is on the left
    div = [r for r in parts if r["wahr"] and not r["kreisel"] and r["cls"] not in (CLS["Einfahrt"], CLS["Ausfahrt"])]
    samp, owner, tang = [], [], []
    for i, r in enumerate(div):
        xy = r["xy"]
        s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])
        ss = np.arange(0, s[-1], 4.0)
        px, py = np.interp(ss, s, xy[:, 0]), np.interp(ss, s, xy[:, 1])
        seg = np.clip(np.searchsorted(s, ss, side="right") - 1, 0, len(xy) - 2)
        t = xy[seg + 1] - xy[seg]
        t /= np.maximum(np.hypot(*t.T), 1e-9)[:, None]
        samp.append(np.column_stack([px, py]))
        owner.append(np.full(len(ss), i))
        tang.append(t)
    samp, owner, tang = np.concatenate(samp), np.concatenate(owner), np.concatenate(tang)
    tree = cKDTree(samp)
    for i, r in enumerate(div):
        mine = np.nonzero(owner == i)[0]
        votes = 0
        for k in mine[::max(1, len(mine) // 8)]:
            p, t = samp[k], tang[k]
            for j in tree.query_ball_point(p, 45.0):
                o = owner[j]
                if o == i or abs(np.dot(t, tang[j])) < 0.85:
                    continue
                d = samp[j] - p
                lat = t[0] * d[1] - t[1] * d[0]
                if abs(lat) < 0.8 or abs(np.dot(d, t)) > 25.0:      # (motorway lines lie close to the median)
                    continue
                if np.dot(t, tang[j]) > 0:            # a parallel lane the same way: not a twin
                    continue
                votes += 1 if lat > 0 else -1
                break
        if votes:
            r["dir"] = 1 if votes > 0 else -1
    # carry the direction along chains of divided lines that found no twin (border, junctions)
    for _ in range(20):
        ends = defaultdict(list)
        for r in parts:
            if r["dir"]:
                ends[r["n1"] if r["dir"] > 0 else r["n0"]].append("in")
                ends[r["n0"] if r["dir"] > 0 else r["n1"]].append("out")
        changed = 0
        for r in div:
            if r["dir"]:
                continue
            a, b = ends.get(r["n0"], []), ends.get(r["n1"], [])
            if "in" in a and "in" not in b or "out" in b and "out" not in a:
                r["dir"] = 1
                changed += 1
            elif "in" in b and "in" not in a or "out" in a and "out" not in b:
                r["dir"] = -1
                changed += 1
        if not changed:
            break
    n1 = sum(1 for r in parts if r["dir"])
    print(n1, "one-way lines,", sum(1 for r in div if not r["dir"]), "divided lines left two-way")


def urban(parts):
    b = np.load(WORK / "bldg.npz")
    c = (b["bmin"][:, :2] + b["bmax"][:, :2]) / 2 + (E0, N0)
    tree = cKDTree(c)
    for r in parts:
        xy = r["xy"]
        s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])
        ss = np.linspace(0, s[-1], max(2, int(s[-1] // 40) + 1))
        p = np.column_stack([np.interp(ss, s, xy[:, 0]), np.interp(ss, s, xy[:, 1])])
        n = np.array([len(v) for v in tree.query_ball_point(p, 70.0)])
        r["urban"] = bool(np.mean(n >= 5) >= 0.5)


# ---------------------------------------------------------------- cover
def samples(xy, z, res=1.0):
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])
    ss = np.arange(0.5, s[-1], res)
    return np.column_stack([np.interp(ss, s, xy[:, 0]) - E0, np.interp(ss, s, xy[:, 1]) - N0, np.interp(ss, s, z)])


def covers(parts, extra=()):
    """Sets r['cover'] per part; returns the cover of each extra (xy, z) line (the bays)."""
    from cover import _kernels
    b = np.load(WORK / "bldg.npz")
    keep = b["tri_k"] < 2
    P = b["verts"][b["tris"][keep]].astype(np.float64)
    st = np.load(WORK / "struct.npz")
    D = st["verts"][st["tris"][st["kind"] == 2]].astype(np.float64)
    P = np.concatenate([P, D, galleries.tris()])
    print(len(P), "roof, wall and deck triangles")
    _, _, cast = _kernels()
    start, idx, x0, y0, nx, ny = grid_index(P, 16.0)
    tmax = REACH / np.hypot(CAM[0], CAM[1])
    pts, owner = [], []
    lines = [(r["xy"], r["z"]) for r in parts] + list(extra)
    for i, (xy, z) in enumerate(lines):
        if i < len(parts) and parts[i]["hidden"]:
            continue
        p = samples(xy, z)
        p[:, 2] += EYE
        pts.append(p)
        owner.append(np.full(len(p), i))
    pts, owner = np.concatenate(pts), np.concatenate(owner)
    occ = cast(pts, P, start, idx, x0, y0, nx, ny, CAM[0], CAM[1], CAM[2], tmax).astype(bool)
    print(f"{occ.mean() * 100:.1f}% of {len(pts)} road metres under roofs, walls and decks")
    occ |= tree_cover(pts)
    print(f"{occ.mean() * 100:.1f}% with tree crowns")
    lo = np.searchsorted(owner, np.arange(len(lines)), side="left")
    hi = np.searchsorted(owner, np.arange(len(lines)), side="right")
    for i, r in enumerate(parts):
        r["cover"] = [] if r["hidden"] else ranges(occ[lo[i]:hi[i]])
    return [ranges(occ[lo[i]:hi[i]]) for i in range(len(parts), len(lines))]


def tree_cover(pts):
    """Road metres whose line of sight to the camera passes through a tree crown (the crowns the
    tiles draw: sprites.py)."""
    t = np.load(WORK / "trees.npz")
    a, b, z, h, rad, kind = (t[k].astype(np.float64) for k in ("a", "b", "z", "h", "r", "kind"))
    con = kind == 1
    ch = np.where(con, h * 0.82, np.minimum(h * 0.74, 2.7 * rad))      # crown height (m)
    rr = np.where(con, np.minimum(rad, 0.2 * h + 1.0) * 0.7, rad) * 0.85
    ok = (h >= 3.0) & (kind != 3)
    near = cKDTree(pts[:, :2]).query(np.column_stack([a, b]), distance_upper_bound=20.0)[0] < 20.0
    sel = np.nonzero(ok & near)[0]
    cz = z[sel] + h[sel] - ch[sel] / 2
    hz = ch[sel] / 2 * 0.85
    R = rr[sel]
    # screen positions: the ray from a road point toward the camera is one screen point
    px = S * (pts[:, 0] - pts[:, 1])
    py = -S / 2 * (pts[:, 0] + pts[:, 1]) - KH * pts[:, 2]
    tx = S * (a[sel] - b[sel])
    ty = -S / 2 * (a[sel] + b[sel]) - KH * cz
    rad_px = np.maximum(R * K, hz * KH) + 1.0
    tree = cKDTree(np.column_stack([px, py]))
    hits = tree.query_ball_point(np.column_stack([tx, ty]), rad_px)
    occ = np.zeros(len(pts), bool)
    C = np.array(CAM)
    for j, cand in enumerate(hits):
        if not cand:
            continue
        c = np.array(cand)
        q = pts[c] - (a[sel[j]], b[sel[j]], cz[j])
        sc = R[j] / max(hz[j], 0.3)
        q[:, 2] *= sc
        d = C * (1, 1, sc)
        A = d @ d
        B = 2 * q @ d
        Cc = np.einsum("ij,ij->i", q, q) - R[j] ** 2
        disc = B * B - 4 * A * Cc
        t2 = (-B + np.sqrt(np.maximum(disc, 0))) / (2 * A)
        occ[c[(disc >= 0) & (t2 > 0)]] = True
    return occ


def ranges(occ, min_run=2, gap=2):
    runs, i, n = [], 0, len(occ)
    while i < n:
        if occ[i]:
            j = i
            while j < n and occ[j]:
                j += 1
            runs.append([i, j])
            i = j
        else:
            i += 1
    merged = []
    for a, b in runs:
        if merged and a - merged[-1][1] <= gap:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    return [v for a, b in merged if b - a >= min_run for v in (a, b)]


# ---------------------------------------------------------------- output
def q(v):
    return np.round(np.asarray(v) / STEP).astype(np.int64)


def main():
    rows = drop_special(load())
    canton = canton_lv95()
    parts = clip(rows, canton)
    heights(parts)
    urban(parts)
    parts = [r for r in parts if r["cls"] != CLS["3m Strasse"] or r["urban"]]
    for r in parts:
        r["hidden"] = r["art"] in HIDE_ART or r["stufe"] < 0
        # the open galleries of the Zugerstrasse in Walchwil are drawn: cars show between the columns
        if r["art"] == "Galerie" and galleries.covers_line(r["xy"][:, 0], r["xy"][:, 1]):
            r["hidden"] = False
    npos = nodes_of(parts, canton.boundary)
    # one height per junction
    nz = defaultdict(list)
    for r in parts:
        nz[r["n0"]].append(r["z"][0])
        nz[r["n1"]].append(r["z"][-1])
    nh = np.array([np.median(nz[i]) for i in range(len(npos))])
    for r in parts:
        r["z"] = r["z"].copy()
        r["z"][0], r["z"][-1] = nh[r["n0"]], nh[r["n1"]]
    directions(parts, npos)
    dtm = open_mm("dtm2")
    bay_xyz = []
    for bdef in BAYS:
        p = np.array(bdef["pts"], np.float64)
        p = shapely.get_coordinates(shapely.segmentize(shapely.LineString(p), 2.0))
        bay_xyz.append((p, dtm_at(dtm, p[:, 0], p[:, 1])))
    bay_cover = covers(parts, bay_xyz)
    deg = np.bincount([n for r in parts for n in (r["n0"], r["n1"])], minlength=len(npos))
    bd = canton.boundary
    border = [int(i) for i in np.nonzero(deg == 1)[0] if bd.distance(shapely.Point(npos[i])) < 3.0]
    # nodes, delta-coded
    N = np.column_stack([q(npos[:, 0] - E0), q(npos[:, 1] - N0), q(nh)])
    nodes = np.vstack([N[:1], np.diff(N, axis=0)]).ravel().tolist()
    edges = []
    for r in parts:
        flags = (URBAN if r["urban"] else 0) | (RESTRICTED if r["restricted"] else 0) | (HIDDEN if r["hidden"] else 0) | \
                (ROUNDABOUT if r["kreisel"] else 0) | (BRIDGE if r["art"] in BRIDGE_ART else 0) | (r["rank"] << 7)
        if r["dir"]:
            flags |= ONEWAY | (REVERSE if r["dir"] < 0 else 0)
        P = np.column_stack([q(r["xy"][:, 0] - E0), q(r["xy"][:, 1] - N0), q(r["z"])])
        P[0], P[-1] = N[r["n0"]], N[r["n1"]]
        inner = np.diff(P[:-1], axis=0).ravel().tolist()     # from n0 through the inner points; n1 closes it
        edges.append([r["n0"], r["n1"], r["cls"], flags, inner, r["cover"]])
    bays = []
    key = cKDTree(npos)
    for bdef, (p, z), cov in zip(BAYS, bay_xyz, bay_cover):
        P = np.column_stack([q(p[:, 0] - E0), q(p[:, 1] - N0), q(z)])
        node = int(key.query(bdef["exit"])[1])
        bays.append({"kind": bdef["kind"], "pts": np.vstack([P[:1], np.diff(P, axis=0)]).ravel().tolist(),
                     "head": bdef["head"], "gap": bdef["gap"], "node": node, "cover": cov})
        print(bdef["kind"], "bay exits at node", node, "dist", round(float(key.query(bdef["exit"])[0]), 1), "m")
    OUT.write_text(json.dumps({"step": STEP, "nodes": nodes, "edges": edges, "border": border, "bays": bays},
                              separators=(",", ":")))
    km = defaultdict(float)
    for r in parts:
        km[CLASSES[r["cls"]]] += np.hypot(*np.diff(r["xy"], axis=0).T).sum() / 1000
    print({k: round(v, 1) for k, v in sorted(km.items(), key=lambda kv: -kv[1])})
    print(len(npos), "nodes,", len(edges), "edges,", len(border), "border ends;", "wrote", OUT,
          round(OUT.stat().st_size / 1024), "KB")


if __name__ == "__main__":
    main()
