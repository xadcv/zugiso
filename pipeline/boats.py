"""Boats on the Zugersee -> public/data/boats.json.

Passenger ships of the Schifffahrtsgesellschaft für den Zugersee (SGZ): MS Zug (2003, 45.6 x 9.2 m),
MS Rigi (1992, 46.5 x 9.5 m) and MS Schwan (17.2 x 3.6 m). Piers from the SBB/opentransport stop
places and the swissTOPO map (LV95). The 2027 season (Monday to Saturday 19 April to 30 October,
Sundays 18 April to 31 October) runs courses A to D and, on Sundays 9 May to 19 September, S1 and S2
(timetable of the SGZ, Kursbuch 3600). In winter the ships run only for events: the December dates
of the SGZ event calendar are kept as rules (the Lichterschiff on the second and third Friday, and so
on), so they recur each year. Which ship runs which course is not published: here MS Zug runs the
daily courses, MS Rigi the Sunday courses, and the events go to the ship whose saloon fits them.

Racing shells of the See-Club Zug: two six-seat shells leave the club's jetty on the Hafenweg at 06:00
and 18:00, row to the Eielen islet (Eiola) off Walchwil, round it and row back at 2:00 per 500 m.

Courses are routed over the lake on a 10 m raster of the OSM outline of the Zugersee (relation
540344), kept well off the shore (a soft margin of 150 m for the ships, 60 m for the shells, a hard
one of 35 m and 18 m), through the Kiemen narrows, then pulled straight where the water allows and
rounded. Each point of a path carries whether it lies inside the canton (the map shows nothing beyond
it, so a ship there is hidden).

Lake outline (c) OpenStreetMap contributors, ODbL.
"""
import heapq
import json
import math
import urllib.parse
import urllib.request

import numpy as np
import shapely
from numba import njit
from pyproj import Transformer
from scipy import ndimage as ndi
from shapely.geometry import LineString, Polygon
from shapely.ops import linemerge, unary_union

from common import E0, N0, RAW, REPO, canton_lv95

OUT = REPO / "public/data/boats.json"
LAKE = RAW / "osm/zugersee.json"
OVERPASS = "https://overpass-api.de/api/interpreter"
REL = 540344
LAKE_Z = 413.6
G = 10.0                      # routing raster (m)

# Piers (LV95). The berth is the point the ship lies at; the ship lies along `side` (heading, deg from east).
PIERS = {
    "zug": dict(name="Zug Bahnhofsteg", E=2681479, N=1224904),
    "zugS": dict(name="Zug Schützenmatt", E=2681150, N=1225052),
    "cham": dict(name="Cham", E=2677675, N=1225801),
    "oberwil": dict(name="Oberwil", E=2681004, N=1222555),
    "buonas": dict(name="Buonas", E=2677386, N=1221738),
    "risch": dict(name="Risch", E=2678115, N=1220833),
    "immensee": dict(name="Immensee", E=2677858, N=1216673),
    "walchwil": dict(name="Walchwil", E=2681525, N=1217079),
    "arth": dict(name="Arth", E=2682317, N=1213199),
}
# Moorings out of service: MS Zug alongside the Bahnhofsteg; MS Rigi and MS Schwan alongside the two
# Schützenmatt piers (east side of each, bow to the shore), which they leave astern before turning.
SHIPS = {
    "zug": dict(model="shipZ", pier="zug", name="MS Zug"),
    "rigi": dict(model="shipR", head=(2681130, 1225053), L=46.5, W=9.5, name="MS Rigi"),
    "schwan": dict(model="shipS", head=(2681171, 1225051), L=17.2, W=3.6, name="MS Schwan"),
}
ASTERN = 30.0                 # metres a ship backs out of a pier before it turns

# Season 2027 (SGZ). days: weekdays (0 = Sunday); dates: [month, day] from and to, inclusive.
# stops: [pier, minute of departure (or arrival at the last stop)]
MS = [1, 2, 3, 4, 5, 6]
COURSES = [
    dict(id="A", ship="zug", rules=[dict(days=MS, dates=[[4, 19], [10, 16]]), dict(days=[0], dates=[[4, 18], [10, 31]])],
         stops=[["zug", "09:45"], ["walchwil", "10:18"], ["arth", "10:33"], ["arth", "10:40"], ["immensee", "11:00"],
                ["cham", "11:35"], ["zug", "11:55"]]),
    dict(id="B", ship="zug", rules=[dict(days=MS, dates=[[4, 19], [10, 30]]), dict(days=[0], dates=[[4, 18], [10, 31]])],
         stops=[["zug", "12:15"], ["cham", "12:33"], ["buonas", "12:50"], ["risch", "13:03"], ["immensee", "13:25"],
                ["arth", "13:48"], ["arth", "13:53"], ["immensee", "14:16"], ["oberwil", "14:42"], ["zug", "14:52"]]),
    dict(id="C", ship="zug", rules=[dict(days=MS, dates=[[4, 19], [10, 16]]), dict(days=[0], dates=[[4, 18], [10, 17]])],
         stops=[["zug", "15:15"], ["cham", "15:33"], ["buonas", "15:52"], ["walchwil", "16:14"], ["arth", "16:30"],
                ["arth", "16:35"], ["immensee", "16:54"], ["zug", "17:30"]]),
    dict(id="D", ship="zug", rules=[dict(days=[3], dates=[[6, 16], [8, 11]])],
         stops=[["zug", "18:00"], ["cham", "18:20"], ["immensee", "18:58"], ["walchwil", "19:12"], ["arth", "19:28"],
                ["arth", "19:30"], ["immensee", "19:50"], ["buonas", "20:18"], ["cham", "20:36"], ["zug", "20:50"]]),
    dict(id="S1", ship="rigi", rules=[dict(days=[0], dates=[[5, 9], [9, 19]])],
         stops=[["zug", "10:45"], ["cham", "11:04"], ["buonas", "11:25"], ["risch", "11:37"], ["immensee", "12:00"],
                ["arth", "12:23"], ["arth", "12:27"], ["walchwil", "12:44"], ["immensee", "13:02"], ["risch", "13:25"],
                ["zug", "13:45"]]),
    dict(id="S2", ship="rigi", rules=[dict(days=[0], dates=[[5, 9], [9, 19]])],
         stops=[["zug", "14:00"], ["cham", "14:18"], ["buonas", "14:36"], ["walchwil", "15:03"], ["arth", "15:17"],
                ["arth", "15:20"], ["immensee", "15:43"], ["buonas", "16:10"], ["cham", "16:26"], ["zug", "16:45"]]),
]
# Winter events (SGZ event calendar, December 2026), as rules that pick the same days each year.
# A cruise leaves `from`, loops the north basin and lands at `to`.
EVENTS = [
    dict(id="Xmas-Apéro", ship="schwan", rules=[dict(days=[4], dates=[[12, 8], [12, 14]])], frm="home_schwan", to="home_schwan", t=["18:30", "20:30"]),
    dict(id="Lichterschiff", ship="rigi", rules=[dict(days=[5], dates=[[12, 8], [12, 21]])], frm="zug", to="zugS", t=["19:00", "21:30"]),
    dict(id="Brunch", ship="zug", rules=[dict(days=[0], dates=[[12, 8], [12, 14]])], frm="zug", to="zug", t=["10:30", "12:30"]),
    dict(id="Fondue", ship="rigi", rules=[dict(days=[4], dates=[[12, 15], [12, 21]])], frm="zug", to="zug", t=["19:00", "21:30"]),
    dict(id="Silvester", ship="zug", rules=[dict(days=[0, 1, 2, 3, 4, 5, 6], dates=[[12, 31], [12, 31]])], frm="zug", to="zug", t=["19:30", "24:30"]),
]
LOOP = [(2680300, 1225150), (2678300, 1225050), (2677900, 1223300), (2679300, 1222200), (2680700, 1222700), (2680900, 1224300)]

# See-Club Zug
SCZ_JETTY = (2680972, 1225071)
SCZ_EXIT = (2680993, 1224972)
EIOLA = (2680260, 1220055)
ROUND_R = 38.0
SHELL_V = 500 / 120           # 2:00 per 500 m


def hm(s):
    h, m = s.split(":")
    return int(h) * 60 + int(m)


def fetch_lake():
    if not LAKE.exists():
        LAKE.parent.mkdir(parents=True, exist_ok=True)
        q = f"[out:json][timeout:60];relation({REL});out geom;"
        req = urllib.request.Request(OVERPASS, data=urllib.parse.urlencode({"data": q}).encode(), headers={"User-Agent": "Mozilla/5.0"})
        LAKE.write_bytes(urllib.request.urlopen(req, timeout=120).read())
    rel = json.loads(LAKE.read_text())["elements"][0]
    t = Transformer.from_crs(4326, 2056, always_xy=True)
    lines = {"outer": [], "inner": []}
    for m in rel["members"]:
        g = m.get("geometry")
        if m["type"] != "way" or not g:
            continue
        E, N = t.transform([p["lon"] for p in g], [p["lat"] for p in g])
        lines[m["role"]].append(LineString(np.c_[E, N]))

    def rings(ls):
        merged = linemerge(ls)
        parts = list(merged.geoms) if hasattr(merged, "geoms") else [merged]
        return [Polygon(p.coords) for p in parts if p.is_ring]
    outer = unary_union(rings(lines["outer"]))
    inner = unary_union(rings(lines["inner"])) if lines["inner"] else None
    return outer.difference(inner) if inner is not None else outer


@njit(cache=True)
def astar(cost, s0, s1, t0, t1):
    H, W = cost.shape
    INF = 1e30
    g = np.full((H, W), INF)
    came = np.full((H, W), -1, np.int64)
    done = np.zeros((H, W), np.uint8)
    g[s0, s1] = 0.0
    # binary heap by hand: (f, index)
    hf = np.empty(H * W * 4)
    hi = np.empty(H * W * 4, np.int64)
    n = 0
    hf[0] = 0.0
    hi[0] = s0 * W + s1
    n = 1
    dr = np.array([-1, -1, -1, 0, 0, 1, 1, 1])
    dc = np.array([-1, 0, 1, -1, 1, -1, 0, 1])
    dl = np.array([1.41421356, 1.0, 1.41421356, 1.0, 1.0, 1.41421356, 1.0, 1.41421356])
    while n > 0:
        f = hf[0]
        cur = hi[0]
        n -= 1
        hf[0] = hf[n]
        hi[0] = hi[n]
        i = 0
        while True:
            l = 2 * i + 1
            if l >= n:
                break
            r = l + 1
            c = r if r < n and hf[r] < hf[l] else l
            if hf[c] < hf[i]:
                hf[c], hf[i] = hf[i], hf[c]
                hi[c], hi[i] = hi[i], hi[c]
                i = c
            else:
                break
        r0 = cur // W
        c0 = cur % W
        if done[r0, c0]:
            continue
        done[r0, c0] = 1
        if r0 == t0 and c0 == t1:
            break
        for k in range(8):
            r1 = r0 + dr[k]
            c1 = c0 + dc[k]
            if r1 < 0 or c1 < 0 or r1 >= H or c1 >= W or done[r1, c1]:
                continue
            w = cost[r1, c1]
            if w >= INF:
                continue
            ng = g[r0, c0] + dl[k] * 0.5 * (cost[r0, c0] + w)
            if ng < g[r1, c1]:
                g[r1, c1] = ng
                came[r1, c1] = cur
                h = math.hypot(r1 - t0, c1 - t1)
                j = n
                hf[j] = ng + h
                hi[j] = r1 * W + c1
                n += 1
                while j > 0:
                    p = (j - 1) // 2
                    if hf[p] > hf[j]:
                        hf[p], hf[j] = hf[j], hf[p]
                        hi[p], hi[j] = hi[j], hi[p]
                        j = p
                    else:
                        break
    out = []
    cur = t0 * W + t1
    while cur >= 0:
        out.append(cur)
        cur = came[cur // W, cur % W]
    return out[::-1]


class Lake:
    def __init__(self, poly):
        self.poly = poly
        x0, y0, x1, y1 = poly.bounds
        self.E0, self.N1 = math.floor(x0 / G) * G - 2 * G, math.ceil(y1 / G) * G + 2 * G
        W = int((x1 - self.E0) / G) + 4
        H = int((self.N1 - y0) / G) + 4
        E = self.E0 + (np.arange(W) + 0.5) * G
        N = self.N1 - (np.arange(H) + 0.5) * G
        EE, NN = np.meshgrid(E, N)
        self.water = shapely.contains_xy(poly, EE, NN)
        self.dist = ndi.distance_transform_edt(self.water) * G
        self.shape = (H, W)

    def rc(self, E, N):
        return int((self.N1 - N) / G), int((E - self.E0) / G)

    def xy(self, r, c):
        return self.E0 + (c + 0.5) * G, self.N1 - (r + 0.5) * G

    def clear(self, E, N, hard):
        r, c = self.rc(E, N)
        H, W = self.shape
        return 0 <= r < H and 0 <= c < W and self.dist[r, c] >= hard

    def offing(self, E, N, hard):
        """The nearest point at least `hard` metres off the shore, from a pier head."""
        r, c = self.rc(E, N)
        ok = self.dist >= hard + G
        rr, cc = np.nonzero(ok[max(0, r - 60):r + 61, max(0, c - 60):c + 61])
        rr = rr + max(0, r - 60)
        cc = cc + max(0, c - 60)
        k = np.argmin((rr - r) ** 2 + (cc - c) ** 2)
        return self.xy(rr[k], cc[k])

    def route(self, A, B, soft, hard):
        cost = 1.0 + 6.0 * np.clip((soft - self.dist) / soft, 0, 1) ** 2
        cost[self.dist < hard] = 1e30
        ra, ca = self.rc(*A)
        rb, cb = self.rc(*B)
        cost[ra, ca] = cost[rb, cb] = 1.0
        idx = astar(cost, ra, ca, rb, cb)
        H, W = self.shape
        pts = [self.xy(i // W, i % W) for i in idx]
        pts[0], pts[-1] = A, B
        return self.straighten(pts, hard, soft)

    def visible(self, P, Q, hard):
        n = max(2, int(math.hypot(Q[0] - P[0], Q[1] - P[1]) / (G / 2)))
        for t in np.linspace(0, 1, n):
            if not self.clear(P[0] + t * (Q[0] - P[0]), P[1] + t * (Q[1] - P[1]), hard):
                return False
        return True

    def straighten(self, pts, hard, soft):
        # string pulling where the water is wide (keeping the soft margin where the line allows it)
        out = [pts[0]]
        i = 0
        while i < len(pts) - 1:
            j = len(pts) - 1
            while j > i + 1 and not self.visible(pts[i], pts[j], min(soft * 0.6, hard * 2.2)):
                j -= 1
            out.append(pts[j])
            i = j
        return out


def chaikin(P, n=3, closed=False):
    P = np.asarray(P, float)
    for _ in range(n):
        Q = [] if closed else [P[0]]
        pairs = zip(P, np.roll(P, -1, 0)) if closed else zip(P[:-1], P[1:])
        for a, b in pairs:
            Q += [0.75 * a + 0.25 * b, 0.25 * a + 0.75 * b]
        if not closed:
            Q.append(P[-1])
        P = np.array(Q)
    return P


def thin(P, tol=0.4):
    """Drops points that lie within tol metres of the line through their neighbours."""
    P = np.asarray(P, float)
    keep = [0]
    for i in range(1, len(P) - 1):
        a, b, c = P[keep[-1]], P[i], P[i + 1]
        u = c - a
        n = np.hypot(*u)
        if n < 1e-6 or abs(u[0] * (b - a)[1] - u[1] * (b - a)[0]) / n > tol or np.hypot(*(b - a)) > 120:
            keep.append(i)
    keep.append(len(P) - 1)
    return P[keep]


def pack(P, canton):
    """Local coordinates (decimetres) and the in-canton flag per point; the length in metres."""
    P = np.asarray(P, float)
    inside = shapely.contains_xy(canton, P[:, 0], P[:, 1])
    length = float(np.hypot(*np.diff(P, axis=0).T).sum())
    return dict(p=[round(float(v), 1) for xy in P for v in (xy[0] - E0, xy[1] - N0)],
                v=[int(x) for x in inside], len=round(length, 1))


def main():
    lake = fetch_lake()
    canton = canton_lv95().buffer(-20)
    L = Lake(lake)
    print("lake", round(lake.area / 1e6, 2), "km2, raster", L.shape)
    HARD, SOFT = 35.0, 150.0
    sm = ndi.gaussian_filter(L.dist, 3.0)

    def berth(E, N, off=10.0):
        """Where a ship lies at a pier: off metres out from the shore line, along it; the way out (unit
        normal toward open water) and the shore direction."""
        r, c = L.rc(E, N)
        gr, gc = sm[r + 1, c] - sm[r - 1, c], sm[r, c + 1] - sm[r, c - 1]
        n = np.array([gc, -gr]) / (math.hypot(gr, gc) + 1e-9)       # rows run south
        t = np.array([-n[1], n[0]])
        P = np.array([E, N], float)
        for _ in range(200):                     # out to the water, then `off` metres past the shore line
            rr, cc = L.rc(*P)
            if L.water[rr, cc] and L.dist[rr, cc] >= off:
                break
            P = P + n * 2.0
        return P + n * 6.0, n, t                 # clear of the pier head

    B = {k: (*berth(p["E"], p["N"]), "pier") for k, p in PIERS.items()}
    home = {}
    for k, sh in SHIPS.items():
        if "pier" in sh:
            home[k] = sh["pier"]
            continue
        E, N = sh["head"]
        _, n, t = berth(E, N)
        P = np.array([E, N], float) + n * (sh["L"] / 2 - 8) + t * (sh["W"] / 2 + 1.2)
        home[k] = "home_" + k
        B[home[k]] = (P, n, t, "head")

    def approach(k, out):
        """Leaving k (out) or the reverse of coming in. At a pier the ship runs along the shore, then out to
        open water; from a mooring alongside a pier it backs out, then heads out."""
        P, n, t, kind = B[k]
        if kind == "head":
            pts = [P, P + ASTERN * n, P + 75 * n + 10 * t] if out else [P, P + 35 * n, P + 80 * n + 15 * t]
        else:
            s = 1 if out else -1
            pts = [P, P + s * 30 * t + 6 * n, P + s * 75 * t + 28 * n]
        return pts, L.offing(*pts[-1], HARD)

    def course(a, b):
        pa, oa = approach(a, True)
        pb, ob = approach(b, False)
        mid = L.route(oa, ob, SOFT, HARD)
        return dict(**pack(thin(chaikin(pa + mid + pb[::-1], 3)), canton), r=ASTERN if B[a][3] == "head" else 0)

    legs = {}
    pairs = [(a, b) for c in COURSES for (a, _), (b, _) in zip(c["stops"][:-1], c["stops"][1:])]
    ends = {c["stops"][0][0] for c in COURSES} | {c["stops"][-1][0] for c in COURSES} | {e["frm"] for e in EVENTS} | {e["to"] for e in EVENTS}
    for k, h in home.items():
        for p in ends:
            if p in PIERS:
                pairs += [(h, p), (p, h)]
    for a, b in pairs:
        key = f"{a}-{b}"
        if a != b and key not in legs:
            legs[key] = course(a, b)
            print(f"  {key:18s} {legs[key]['len'] / 1000:6.2f} km {len(legs[key]['v']):4d} pts")

    # winter events: out of the pier onto a closed ring around the north basin, round it, back in
    ring = []
    for w0, w1 in zip(LOOP, LOOP[1:] + LOOP[:1]):
        ring += L.route(w0, w1, SOFT, HARD)[:-1]
    ring = thin(chaikin(ring, 3, closed=True))
    ring = np.vstack([ring, ring[:1]])
    loops = dict(ring=pack(ring, canton))
    for k in sorted({e["frm"] for e in EVENTS} | {e["to"] for e in EVENTS}):
        pa, oa = approach(k, True)
        loops["out_" + k] = dict(**pack(thin(chaikin(pa + L.route(oa, tuple(ring[0]), SOFT, HARD), 3)), canton),
                                 r=ASTERN if B[k][3] == "head" else 0)
        pb, ob = approach(k, False)
        loops["in_" + k] = pack(thin(chaikin(L.route(tuple(ring[0]), ob, SOFT, HARD) + pb[::-1], 3)), canton)
    print("  ring", round(loops["ring"]["len"] / 1000, 2), "km")

    # shells: jetty -> harbour exit -> past the islet, round it anticlockwise, back the same way in reverse
    sh_hard, sh_soft = 18.0, 60.0
    ex = L.offing(*SCZ_EXIT, sh_hard)
    north = (EIOLA[0], EIOLA[1] + ROUND_R + 40)
    out = L.route(ex, north, sh_soft, sh_hard)
    rnd = [(EIOLA[0] + ROUND_R * math.sin(a), EIOLA[1] + ROUND_R * math.cos(a)) for a in np.linspace(0, -2 * math.pi, 25)]
    path = [SCZ_JETTY, SCZ_EXIT] + out + rnd[1:] + out[::-1][1:] + [SCZ_EXIT, SCZ_JETTY]
    shell = dict(**pack(thin(chaikin(path, 3), 0.2), canton), speed=round(SHELL_V, 4), t=[360, 1080])
    print(f"  shells {shell['len'] / 1000:.2f} km, {shell['len'] / SHELL_V / 60:.1f} min")

    def rules(rs):
        return [dict(days=r["days"], dates=r["dates"]) for r in rs]
    def pose(k):
        P, n, t, kind = B[k]
        d = -n if kind == "head" else t
        return [round(P[0] - E0, 1), round(P[1] - N0, 1), round(math.atan2(d[1], d[0]), 3)]
    homes = {k: dict(model=sh["model"], home=pose(home[k]) + [home[k]]) for k, sh in SHIPS.items()}
    data = dict(
        z=LAKE_Z,
        piers={k: pose(k) for k in B},
        ships=homes, legs=legs, loops=loops,
        courses=[dict(id=c["id"], ship=c["ship"], rules=rules(c["rules"]), stops=[[p, hm(t)] for p, t in c["stops"]]) for c in COURSES],
        events=[dict(id=e["id"], ship=e["ship"], rules=rules(e["rules"]), frm=e["frm"], to=e["to"],
                     t=[hm(e["t"][0]), hm(e["t"][1])]) for e in EVENTS],
        shell=shell,
    )
    OUT.write_text(json.dumps(data, separators=(",", ":")))
    print(OUT, round(OUT.stat().st_size / 1024), "KB")


if __name__ == "__main__":
    main()
