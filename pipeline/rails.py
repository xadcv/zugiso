"""Railway routes for the train layer -> public/data/rails.json.

The cadastral survey (AV, art 29 "Bahngeleise") draws every track the renderer draws, so the
trains run on exactly the lines the tiles show. This script:

  1. reads the track lines, tunnel / bridge / platform areas from the AV ITF files,
  2. joins track segments at shared end points (0.3 m) into a graph,
  3. walks leaf-to-leaf through-routes by straightest continuation at every switch,
  4. resamples each route every 4 m and lifts it onto swissALTI3D (0.5 m); on the bridge decks of
     prep.py the deck top, and near them the swissTLM3D rail height the decks and the graded terrain
     follow,
  5. finds tunnel stretches (the train is hidden inside), platform stops, and which direction of
     travel keeps to the right (Swiss double track is right-hand traffic),
  6. writes the routes as delta-coded integers (0.1 m) in the (a, b, h) frame of common.py.

Run: uv run python rails.py [plot]
"""
import json
import math
import pickle
import sys
import time
import urllib.request
import zipfile

import numpy as np
import shapely
from scipy.ndimage import binary_dilation, median_filter, uniform_filter1d
from scipy.spatial import cKDTree
from shapely.geometry import LineString
from shapely.ops import polygonize

from common import E0, N0, RAW, REPO, WORK
from parse_av import read_itf

STEP = 4.0          # resampling distance along a route (m)
TOL = 0.3           # end points closer than this are one node (m)
GAP = 3.5           # a loose end joins the end that continues it within this distance (m)
DILATE = 5          # samples (x STEP) around bridges and tunnels where the terrain model is unreliable
TUNNEL_MIN = 70.0   # shorter 'tunnels' are road underpasses beneath the track
MAX_TUNNEL = 700.0  # longest tunnel the survey leaves without track (m)
MAX_GRADE = 0.09    # steeper than this on average is a funicular, not a railway
MIN_ROUTE = 500.0   # shortest route worth a train (m)
RIGHT_GAP = (2.8, 9.0)   # parallel track distance range that decides the side (m)
DTM_DIR = WORK / "rail_dtm"
OUT = REPO / "public" / "data" / "rails.json"


# ---------------------------------------------------------------- survey
def load_av():
    cache = WORK / "rails_av.pkl"
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    z = zipfile.ZipFile(RAW / "av" / "av_ZG_lv95.zip")
    tracks, areas = [], {5: [], 6: [], 7: []}
    for name in sorted(z.namelist()):
        if not name.endswith(".itf"):
            continue
        eo, lines, fe_owner, fe = {}, [], {}, {}
        with z.open(name) as fh:
            for topic, table, tok, pts in read_itf(l.decode("latin-1") for l in fh):
                if topic != "Einzelobjekte":
                    continue
                if table == "Einzelobjekt":
                    eo[tok[0]] = int(tok[3])
                elif table == "Linienelement" and pts:
                    lines.append((tok[1], pts))
                elif table == "Flaechenelement":
                    fe_owner[tok[0]] = tok[1]
                elif table == "Flaechenelement_Geometrie" and pts:
                    fe.setdefault(tok[1], []).append(pts)
        tracks += [pts for owner, pts in lines if eo.get(owner) == 29 and len(pts) >= 2]
        for fid, rings in fe.items():
            art = eo.get(fe_owner.get(fid), -1)
            if art in areas:
                ls = [LineString(r) for r in rings if len(r) >= 2]
                polys = list(polygonize(shapely.node(shapely.MultiLineString(ls)).geoms)) if ls else []
                areas[art] += [shapely.to_wkb(p) for p in polys]
        print(name, len(tracks), flush=True)
    out = {"tracks": [np.array(t) for t in tracks], "tunnel": areas[5], "bridge": areas[6], "platform": areas[7]}
    cache.write_bytes(pickle.dumps(out))
    return out


def union(wkbs):
    return shapely.union_all([shapely.from_wkb(w) for w in wkbs]) if wkbs else shapely.Polygon()


# ---------------------------------------------------------------- graph and routes
def seg_len(p):
    return float(np.hypot(*(p[1:] - p[:-1]).T).sum())


def outward(p, end, reach=6.0):
    """Unit vector leaving the node through this end of the polyline."""
    q = p if end == 0 else p[::-1]
    d = np.hypot(*(q - q[0]).T)
    i = int(np.searchsorted(d, min(reach, d[-1]))) if d[-1] > 0 else len(q) - 1
    v = q[min(i, len(q) - 1)] - q[0]
    n = np.hypot(*v)
    return v / n if n > 0 else np.array([1.0, 0.0])


def build_graph(segs, tang):
    """Cluster end points. Municipal files cut tracks a metre or two apart, so a loose end also
    joins an end that continues it in line within GAP metres."""
    n = len(segs)
    pts = np.array([s[0] for s in segs] + [s[-1] for s in segs])
    parent = list(range(2 * n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    tree = cKDTree(pts)
    for a, b in tree.query_pairs(TOL):
        parent[find(a)] = find(b)
    size = {}
    for i in range(2 * n):
        size[find(i)] = size.get(find(i), 0) + 1
    tg = lambda i: tang[(i % n, i // n)]
    for a in range(2 * n):
        if size[find(a)] != 1:
            continue
        for b in tree.query_ball_point(pts[a], GAP):
            if find(a) == find(b) or size[find(b)] != 1:
                continue
            v = pts[b] - pts[a]
            if np.dot(tg(a), tg(b)) < -0.9 and np.dot(v / max(np.hypot(*v), 1e-9), tg(a)) < -0.6:
                parent[find(a)] = find(b)
                break
    node = np.array([find(i) for i in range(2 * n)])
    inc = {}
    for i in range(n):
        inc.setdefault(node[i], []).append((i, 0))
        inc.setdefault(node[n + i], []).append((i, 1))
    return node, inc


def hermite(p0, t0, p1, t1, step=4.0):
    d = float(np.hypot(*(p1 - p0)))
    k = max(3, int(d / step))
    u = np.linspace(0, 1, k)[:, None]
    h00, h10, h01, h11 = 2 * u ** 3 - 3 * u ** 2 + 1, u ** 3 - 2 * u ** 2 + u, -2 * u ** 3 + 3 * u ** 2, u ** 3 - u ** 2
    return h00 * p0 + h10 * t0 * d + h01 * p1 + h11 * t1 * d


def stitch(routes):
    """The survey draws no track inside tunnels and stops lines at many junctions, so through-routes
    break into pieces. Join two route ends that face each other within MAX_TUNNEL by a smooth
    connector (hidden like a tunnel). Returns routes {line, virt} joined as far as possible."""
    routes = [dict(r) for r in routes]
    while True:
        ends = []
        for i, r in enumerate(routes):
            for e in (0, 1):
                ends.append((i, e, r["line"][0] if e == 0 else r["line"][-1], outward(r["line"], e)))
        best = None
        for x in range(len(ends)):
            for y in range(x + 1, len(ends)):
                i, ei, pi, ti = ends[x]
                j, ej, pj, tj = ends[y]
                if i == j:
                    continue
                v = pj - pi
                d = float(np.hypot(*v))
                if d <= GAP or d > MAX_TUNNEL:
                    continue
                v = v / d
                if np.dot(v, -ti) < 0.5 or np.dot(v, tj) < 0.5:
                    continue
                if best is None or d < best[0]:
                    best = (d, x, y)
        if best is None:
            return routes
        d, x, y = best
        i, ei, pi, ti = ends[x]
        j, ej, pj, tj = ends[y]
        A, B = routes[i], routes[j]
        if ei == 0:                              # make A end where the join starts
            A = {"line": A["line"][::-1], "virt": rev(A["virt"], A["line"])}
        if ej == 1:                              # make B start at the join
            B = {"line": B["line"][::-1], "virt": rev(B["virt"], B["line"])}
        conn = hermite(pi, -ti, pj, tj)
        LA, LC = seg_len(A["line"]), seg_len(conn)
        virt = A["virt"] + [[LA, LA + LC]] + [[a + LA + LC, b + LA + LC] for a, b in B["virt"]]
        routes[i] = {"line": np.vstack([A["line"], conn[1:-1], B["line"]]), "virt": virt}
        del routes[j]
        print(f"  joined routes over {d:.0f} m at {pi.round(0)}")


def rev(virt, line):
    L = seg_len(line)
    return [[L - b, L - a] for a, b in virt][::-1]


def walk(segs, node, inc, tang, seg, end, max_turn=40.0):
    """Follow tracks from a node, entering `seg` at `end`, straightest way on at every switch.
    Returns [(seg, forward)]."""
    n = len(segs)
    out, seen = [], set()
    while seg not in seen:
        seen.add(seg)
        fwd = end == 0
        out.append((seg, fwd))
        far = 1 - end
        nd = node[seg + far * n]
        din = -tang[(seg, far)]             # direction of travel when arriving at the far node
        best, ba = None, max_turn
        for s2, e2 in inc[nd]:
            if s2 == seg or s2 in seen:
                continue
            c = float(np.clip(np.dot(din, tang[(s2, e2)]), -1, 1))
            a = math.degrees(math.acos(c))
            if a < ba:
                best, ba = (s2, e2), a
        if best is None:
            break
        seg, end = best
    return out


def routes_from(segs):
    n = len(segs)
    tang = {(i, e): outward(segs[i], e) for i in range(n) for e in (0, 1)}
    node, inc = build_graph(segs, tang)
    leaves = [nd for nd, v in inc.items() if len(v) == 1]
    found = {}
    for nd in leaves:
        seg, end = inc[nd][0]
        chain = walk(segs, node, inc, tang, seg, end)
        key = frozenset(s for s, _ in chain)
        L = sum(seg_len(segs[s]) for s, _ in chain)
        if L >= MIN_ROUTE and (key not in found or found[key][0] < L):
            found[key] = (L, chain)
    cand = sorted(found.values(), key=lambda t: -t[0])
    kept, used = [], {}
    for L, chain in cand:
        ids = [s for s, _ in chain]
        shared = sum(seg_len(segs[s]) for s in ids if s in used)
        if shared > 0.5 * L:
            continue
        for s in ids:
            used[s] = True
        kept.append(chain)
    print(f"{len(leaves)} leaves, {len(cand)} routes, {len(kept)} kept")
    return kept


def chain_line(segs, chain):
    out = []
    for sid, fwd in chain:
        p = segs[sid] if fwd else segs[sid][::-1]
        out.extend(p if not out else p[1:])
    return np.array(out)


def resample(line, step=STEP):
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(line, axis=0).T))]
    keep = np.r_[True, np.diff(d) > 1e-6]
    line, d = line[keep], d[keep]
    k = max(2, int(round(d[-1] / step)) + 1)
    s = np.linspace(0, d[-1], k)
    return np.column_stack([np.interp(s, d, line[:, 0]), np.interp(s, d, line[:, 1])]), s


# ---------------------------------------------------------------- terrain
def stac_tile(ek, nk):
    """swissALTI3D 2 m GeoTIFF of one km square, cached."""
    path = DTM_DIR / f"{ek}-{nk}.tif"
    if path.exists():
        return path
    from pyproj import Transformer
    lon, lat = Transformer.from_crs(2056, 4326, always_xy=True).transform(ek * 1000 + 500, nk * 1000 + 500)
    url = ("https://data.geo.admin.ch/api/stac/v0.9/collections/ch.swisstopo.swissalti3d/items"
           f"?bbox={lon:.5f},{lat:.5f},{lon:.5f},{lat:.5f}&limit=20")
    items = json.load(urllib.request.urlopen(url, timeout=60))["features"]
    items = sorted((i for i in items if i["id"].endswith(f"_{ek}-{nk}")), key=lambda i: i["id"])
    if not items:
        raise RuntimeError(f"no swissALTI3D for {ek}-{nk}")
    href = next(a["href"] for k, a in items[-1]["assets"].items() if "_2_2056_" in k and k.endswith(".tif"))
    for attempt in range(4):
        try:
            data = urllib.request.urlopen(href, timeout=120).read()
            break
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2)
    DTM_DIR.mkdir(exist_ok=True)
    path.write_bytes(data)
    return path


class Terrain:
    def __init__(self, xy):
        import rasterio
        keys = sorted({(int(x // 1000), int(y // 1000)) for x, y in xy})
        self.t = {}
        for k in keys:
            with rasterio.open(stac_tile(*k)) as r:
                self.t[k] = (r.read(1).astype(np.float64), r.transform)
        print(len(keys), "terrain tiles")

    def at(self, x, y):
        out = np.zeros(len(x))
        for i, (px, py) in enumerate(zip(x, y)):
            a, tr = self.t[(int(px // 1000), int(py // 1000))]
            c = (px - tr.c) / tr.a - 0.5
            r = (py - tr.f) / tr.e - 0.5
            r0, c0 = int(np.clip(math.floor(r), 0, a.shape[0] - 2)), int(np.clip(math.floor(c), 0, a.shape[1] - 2))
            fr, fc = min(max(r - r0, 0), 1), min(max(c - c0, 0), 1)
            out[i] = (a[r0, c0] * (1 - fr) * (1 - fc) + a[r0, c0 + 1] * (1 - fr) * fc
                      + a[r0 + 1, c0] * fr * (1 - fc) + a[r0 + 1, c0 + 1] * fr * fc)
        return out


def deck_heights():
    """(decks(xy), tlm(xy)): the deck top under each point (prep.py's bridges.pkl, NaN off the decks) and
    the swissTLM3D rail height of the nearest rail line within 3 m, for points within 40 m of a deck or
    within 10 m of a track on a structure the survey does not outline (tlm.elevated: the slab of Zug
    station, where the terrain model shows the hall and the underpass below) (NaN elsewhere)."""
    import tlm as tlm_mod
    from fetch_rasters import GX0, GY0, open_mm
    from prep import deck_z, dtm_at
    br = [(shapely.from_wkb(w), c) for w, c in pickle.load(open(WORK / "bridges.pkl", "rb"))]
    dtree = shapely.STRtree([g for g, _ in br])
    rl = [L for L in tlm_mod.load() if L.kind == "rail" and not L.under]
    rtree = shapely.STRtree([L.g for L in rl])
    D0 = np.fromfile(WORK / "dtm2.orig.f32", np.float32).reshape(open_mm("dtm2").shape)
    chm = open_mm("chm1")
    mask = np.fromfile(WORK / "mask2.u8", np.uint8).reshape(D0.shape)

    def dsm_at(E, N):
        cc = np.clip((E - GX0).astype(int), 0, chm.shape[1] - 1)
        rr = np.clip((GY0 - N).astype(int), 0, chm.shape[0] - 1)
        return dtm_at(D0, E, N) + chm[rr, cc].astype(np.float64) / 10

    el = [p.buffer(10.0) for L in rl for p in tlm_mod.elevated(L, D0, dsm_at, mask)]
    elev = shapely.union_all(el) if el else shapely.Polygon()
    shapely.prepare(elev)

    def decks(xy):
        out = np.full(len(xy), np.nan)
        pts = shapely.points(xy)
        pi, di = dtree.query(pts, predicate="within")
        for p, d in zip(pi, di):
            g, c = br[d]
            zd = float(deck_z(c, xy[p, 0], xy[p, 1]))
            out[p] = zd if np.isnan(out[p]) else max(out[p], zd)
        return out

    def tlm(xy):
        out = np.full(len(xy), np.nan)
        pts = shapely.points(xy)
        near = np.zeros(len(xy), bool)
        near[np.unique(dtree.query(pts, predicate="dwithin", distance=40.0)[0])] = True
        near |= shapely.contains_xy(elev, xy[:, 0], xy[:, 1])
        pi, li = rtree.query(pts, predicate="dwithin", distance=3.0)
        best = np.full(len(xy), np.inf)
        for p, l in zip(pi, li):
            if not near[p]:
                continue
            d = rl[l].g.distance(pts[p])
            if d < best[p]:
                best[p] = d
                out[p] = float(rl[l].z_at(xy[p:p + 1, 0], xy[p:p + 1, 1])[0])
        return out

    return decks, tlm


def runs(mask):
    """[(i0, i1)] inclusive index ranges of True."""
    out, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]:
                j += 1
            out.append((i, j))
            i = j + 1
        else:
            i += 1
    return out


def lift(xy, s, terrain, bridges, tunnels, decks=None, tlm=None):
    """Track height: terrain model, except where the line crosses a bridge (the model has no decks)
    or runs in a tunnel (the model is the hill above): there it is the straight grade between the
    two ends. With decks and tlm (prep.py's bridge decks, swissTLM3D rail lines): on a deck the deck,
    and within 40 m of one the TLM rail height, so the train meets the deck the tiles show."""
    z = terrain.at(xy[:, 0], xy[:, 1])
    if decks is not None:
        zt = tlm(xy)
        zd = decks(xy)
        near = np.isfinite(zt)
        z[near] = zt[near]
        on = np.isfinite(zd)
        z[on] = zd[on]
        bridges = shapely.Polygon()            # the decks replace the straight grade over bridges
    for geom, min_len in ((bridges, 0.0), (tunnels, 0.0)):
        if geom.is_empty:
            continue
        on = shapely.contains_xy(geom, xy[:, 0], xy[:, 1])
        on = binary_dilation(on, iterations=DILATE)      # the model sags beyond the structure's outline
        for i0, i1 in runs(on):
            lo, hi = max(i0 - 1, 0), min(i1 + 1, len(z) - 1)
            if s[hi] - s[lo] < min_len or (i0 == 0 and i1 == len(z) - 1):
                continue
            if i0 == 0:                      # route starts inside: hold the height of the portal
                z[:i1 + 1] = z[hi]
            elif i1 == len(z) - 1:
                z[i0:] = z[lo]
            else:
                z[i0:i1 + 1] = np.interp(s[i0:i1 + 1], [s[lo], s[hi]], [z[lo], z[hi]])
    z = median_filter(z, 9, mode="nearest")          # dips under small bridges, ditches
    z = uniform_filter1d(z, 5, mode="nearest")
    ds = np.diff(s)
    fwd, bwd = z.copy(), z.copy()                    # railway grades stay below ~5 %: limit what is left
    for i in range(1, len(z)):
        fwd[i] = np.clip(z[i], fwd[i - 1] - 0.05 * ds[i - 1], fwd[i - 1] + 0.05 * ds[i - 1])
    for i in range(len(z) - 2, -1, -1):
        bwd[i] = np.clip(z[i], bwd[i + 1] - 0.05 * ds[i], bwd[i + 1] + 0.05 * ds[i])
    return (fwd + bwd) / 2


# ---------------------------------------------------------------- annotations
def tunnel_ranges(xy, s, tunnels, min_len=TUNNEL_MIN):
    if tunnels.is_empty:
        return []
    on = shapely.contains_xy(tunnels, xy[:, 0], xy[:, 1])
    out = []
    for i0, i1 in runs(on):
        a, b = s[max(i0 - 1, 0)], s[min(i1 + 1, len(s) - 1)]
        if b - a >= min_len:
            out.append([round(a, 1), round(b, 1)])
    return out


def merge(rs):
    out = []
    for a, b in sorted(rs):
        if out and a <= out[-1][1] + 8:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def stop_list(xy, s, platforms, min_len=70.0):
    """Arc positions along the route where a train should stop: runs of the line beside a platform."""
    if platforms.is_empty:
        return []
    near = shapely.dwithin(shapely.points(xy), platforms, 4.5)
    out = []
    for i0, i1 in runs(near):
        L = s[i1] - s[i0]
        if L >= min_len:
            out.append([round((s[i0] + s[i1]) / 2, 1), round(L, 1)])
    merged = []
    for st in out:                     # one stop per platform group
        if merged and st[0] - merged[-1][0] < 60:
            m = merged[-1]
            lo, hi = min(m[0] - m[1] / 2, st[0] - st[1] / 2), max(m[0] + m[1] / 2, st[0] + st[1] / 2)
            merged[-1] = [round((lo + hi) / 2, 1), round(hi - lo, 1)]
        else:
            merged.append(st)
    return merged


# SBB stations in the canton on the routes (WGS84, from the SBB location search). A platform run within
# STATION_R of one is a stop of that station; platforms elsewhere are bus or works platforms and are dropped.
STATIONS = {
    "Rotkreuz": (47.141762, 8.430491), "Hünenberg See": (47.173605, 8.450093), "Cham": (47.178246, 8.457504),
    "Cham Alpenblick": (47.182282, 8.471463), "Zug Chollermüli": (47.180236, 8.486645),
    "Zug Schutzengel": (47.173727, 8.507243), "Zug": (47.173709, 8.51505), "Baar Lindenpark": (47.183136, 8.517062),
    "Baar Neufeld": (47.188491, 8.517781), "Baar": (47.195364, 8.523269), "Walchwil": (47.098686, 8.516936),
    "Zug Oberwil": (47.147682, 8.509938), "Zug Fridbach": (47.156583, 8.512292),
    "Steinhausen": (47.194583, 8.478434), "Steinhausen Rigiblick": (47.187862, 8.479701),
}
STATION_R = 160.0      # a platform run this close to a station's reference point belongs to it
SYNTH_R = 90.0         # a track passing this close without a platform run gets a stop of its own


def name_stops(xy, s, hide, stops):
    """Name each platform stop after the station it serves and drop the rest. A station the route
    passes without any platform run in the survey (Rotkreuz on the Luzern line) gets a stop at the
    point of closest approach."""
    from pyproj import Transformer
    tr = Transformer.from_crs(4326, 2056, always_xy=True)
    st = {n: np.array(tr.transform(lon, lat)) for n, (lat, lon) in STATIONS.items()}
    out = []
    for pos, L in stops:
        p = xy[min(len(xy) - 1, int(np.searchsorted(s, pos)))]
        n, d = min(((n, float(np.hypot(*(q - p)))) for n, q in st.items()), key=lambda t: t[1])
        if d <= STATION_R and all(n != o[2] for o in out):
            out.append([pos, L, n])
    for n, q in st.items():
        if any(n == o[2] for o in out):
            continue
        d = np.hypot(*(xy - q).T)
        i = int(d.argmin())
        if d[i] <= SYNTH_R and not any(a - 30 < s[i] < b + 30 for a, b in hide):
            out.append([round(float(s[i]), 1), 160.0, n])
            print(f"    synthetic stop {n} at s={s[i]:.0f} ({d[i]:.0f} m)")
    return sorted(out)


def travel_side(routes):
    """+1: forward keeps right of the neighbouring track, -1: backward does, 0: either."""
    pts, own, head = [], [], []
    for i, r in enumerate(routes):
        xy = r["xy"]
        t = np.gradient(xy, axis=0)
        t /= np.maximum(np.hypot(*t.T), 1e-9)[:, None]
        pts.append(xy)
        own += [i] * len(xy)
        head.append(t)
    P, H, O = np.concatenate(pts), np.concatenate(head), np.array(own)
    tree = cKDTree(P)
    res = []
    for i, r in enumerate(routes):
        sc, cnt = 0.0, 0
        sel = np.where(O == i)[0]
        for k in sel[::3]:
            found = [j for j in tree.query_ball_point(P[k], RIGHT_GAP[1]) if O[j] != i]
            best = {}
            for j in found:
                d = float(np.hypot(*(P[j] - P[k])))
                if d >= RIGHT_GAP[0] and (O[j] not in best or d < best[O[j]][0]):
                    best[O[j]] = (d, j)
            for d, j in best.values():
                v = P[j] - P[k]
                side = H[k][0] * v[1] - H[k][1] * v[0]     # > 0: neighbour to the left of travel
                sc += 1.0 if side > 0 else -1.0
                cnt += 1
        res.append(0 if cnt < 8 or abs(sc) < 0.35 * cnt else (1 if sc > 0 else -1))
    return res


def encode(xy, z):
    q = np.round(np.column_stack([xy[:, 0] - E0, xy[:, 1] - N0, z]) * 10).astype(np.int64)
    d = np.diff(q, axis=0)
    return np.vstack([q[:1], d]).ravel().tolist()


def edge_flags(xy, bd):
    return [bool(bd is not None and bd.distance(shapely.Point(xy[k])) < 150) for k in (0, -1)]


def unique_len(r, tree):
    """Length of a route that no kept route already covers (within 3.5 m)."""
    d, _ = tree.query(r["xy"], distance_upper_bound=3.5)
    return float(np.sum(np.isinf(d))) * STEP


def dedupe(routes, kept=None, min_unique=800.0):
    """Longest first; a route stays when at least min_unique metres of it are new."""
    kept = list(kept or [])
    for r in sorted(routes, key=lambda r: -r["s"][-1]):
        if kept:
            tree = cKDTree(np.concatenate([k["xy"] for k in kept]))
            if unique_len(r, tree) < min_unique:
                continue
        kept.append(r)
    return kept


def branches(routes, radius=40.0):
    """A route that stops at a junction continues along any through-route it meets there, either
    way: the northern line ends at Cham and goes on to Zug or to Rotkreuz. Returns (derived, ids of
    the routes that were continued)."""
    out, done = [], set()
    for i, A in enumerate(routes):
        if not any(A["edge"]):
            continue
        for e in (0, 1):
            if A["edge"][e]:
                continue
            xy, virt = (A["xy"], A["virt"]) if e == 1 else (A["xy"][::-1], [[A["s"][-1] - b, A["s"][-1] - a] for a, b in A["virt"]][::-1])
            p, tA = xy[-1], -outward(xy[::-1], 0)
            for j, B in enumerate(routes):
                if j == i or not any(B["edge"]):
                    continue
                d = np.hypot(*(B["xy"] - p).T)
                k = int(d.argmin())
                if d[k] > radius:
                    continue
                for sign in (1, -1):
                    bxy = B["xy"][k:] if sign == 1 else B["xy"][:k + 1][::-1]
                    if seg_len(bxy) < 1000:
                        continue
                    tb = bxy[min(5, len(bxy) - 1)] - bxy[0]
                    tb = tb / max(np.hypot(*tb), 1e-9)
                    if np.dot(tA, tb) < -0.2:           # would have to turn back by more than ~100 degrees
                        continue
                    sk = B["s"][k]
                    bv = [[a - sk, b - sk] for a, b in B["virt"] if b > sk] if sign == 1 else \
                         [[sk - b, sk - a] for a, b in B["virt"] if a < sk][::-1]
                    LA = seg_len(xy) + float(d[k])
                    out.append({"line": np.vstack([xy, bxy]), "virt": virt + [[LA + max(a, 0.0), LA + b] for a, b in bv]})
                    done.add(i)
    return out, done


def main():
    av = load_av()
    segs = [t for t in av["tracks"] if seg_len(t) > 0.05]
    print(len(segs), "track segments,", round(sum(seg_len(s) for s in segs) / 1000, 1), "km")
    chains = routes_from(segs)
    from common import canton_lv95
    bd = canton_lv95().boundary
    routes = []
    for r in stitch([{"line": chain_line(segs, ch), "virt": []} for ch in chains]):
        xy, s = resample(r["line"])
        k = s[-1] / max(seg_len(r["line"]), 1e-9)
        routes.append({"xy": xy, "s": s, "virt": [[a * k, b * k] for a, b in r["virt"]], "edge": edge_flags(xy, bd)})
    routes = [r for r in dedupe(routes) if r["s"][-1] >= 1200 or any(r["edge"])]
    derived, done = branches(routes)
    base = [r for i, r in enumerate(routes) if i not in done]
    for r in derived:
        xy, s = resample(r["line"])
        base.append({"xy": xy, "s": s, "virt": r["virt"], "edge": edge_flags(xy, bd)})
    routes = dedupe([r for r in base if r["s"][-1] >= 1200 and all(r["edge"])], min_unique=400.0)
    print(len(routes), "routes from canton border to canton border")
    terrain = Terrain(np.concatenate([r["xy"] for r in routes]))
    bridges, tunnels, platforms = union(av["bridge"]), union(av["tunnel"]), union(av["platform"])
    sides = travel_side(routes)
    out, lifted = [], []
    decks, tlm_z = deck_heights()
    for r, side in zip(routes, sides):
        xy, s = r["xy"], r["s"]
        z = lift(xy, s, terrain, bridges, tunnels, decks, tlm_z)
        grade = np.abs(np.diff(z) / np.diff(s))
        if np.abs(z[-1] - z[0]) / s[-1] > MAX_GRADE:
            print(f"skip {s[-1]:.0f} m route (funicular): z {z.min():.0f}..{z.max():.0f}")
            continue
        if grade.max() > 0.08:
            i = int(grade.argmax())
            print(f"  warn: grade {grade.max():.2f} at s={s[i]:.0f} ({xy[i].round(0)})")
        if z.min() > 550:
            print(f"skip {s[-1]:.0f} m route (funicular, z {z.min():.0f})")
            continue
        edge = r["edge"]
        hide = merge(tunnel_ranges(xy, s, tunnels) + [[round(a, 1), round(b, 1)] for a, b in r["virt"]])
        out.append({"len": round(float(s[-1]), 1), "dir": side, "edge": edge,
                    "hide": hide, "stops": name_stops(xy, s, hide, stop_list(xy, s, platforms)),
                    "pts": encode(xy, z)})
        lifted.append((xy, s, z))
        print(f"route {len(out):2d}: {s[-1]:8.0f} m  dir {side:+d}  edge {edge}  hide {len(out[-1]['hide'])}  "
              f"stops {len(out[-1]['stops'])}  z {z.min():.0f}..{z.max():.0f}  grade max {grade.max() * 100:.1f}%")
    from cover import covers
    for o, c in zip(out, covers(lifted)):
        o["cover"] = c
        print(f"  cover: {len(c)} stretches, {sum(b - a for a, b in c):.0f} m of {o['len']:.0f} m")
    OUT.write_text(json.dumps({"step": 0.1, "routes": out}, separators=(",", ":")))
    print("wrote", OUT, round(OUT.stat().st_size / 1024), "KB")
    atlas = OUT.with_name("atlas.json")
    if atlas.exists():
        from tileversion import content_version
        meta = json.loads(atlas.read_text())
        meta["v"] = content_version()    # rails.json is part of the cache-bust hash
        atlas.write_text(json.dumps(meta, ensure_ascii=False, separators=(",", ":")))
        print("atlas.json v =", meta["v"])
    if "plot" in sys.argv:
        plot(routes)


def plot(routes):
    from PIL import Image, ImageDraw
    X0, Y0, sc = 2672000, 1234000, 0.1
    im = Image.new("RGB", (2400, 1900), (14, 14, 16))
    dr = ImageDraw.Draw(im)
    cols = [(255, 90, 90), (90, 200, 255), (255, 210, 60), (120, 255, 120), (255, 130, 255), (255, 160, 60), (160, 160, 255)]
    for i, r in enumerate(routes):
        pts = [((x - X0) * sc, (Y0 - y) * sc) for x, y in r["xy"]]
        dr.line(pts, fill=cols[i % len(cols)], width=2)
        dr.text(pts[len(pts) // 2], str(i + 1), fill=(255, 255, 255))
    im.save(WORK / "routes.png")


if __name__ == "__main__":
    main()
