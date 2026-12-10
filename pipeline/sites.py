"""Places drawn over the survey from the SWISSIMAGE orthophoto, swissSURFACE3D, the cadastral survey, OpenStreetMap
and photographs (Wikimedia Commons, KartaView, architects' and owners' pages): the Herti sports grounds, Institut
Montana, the Ägeribad, the Feldhof estate, the Katastrophenbucht and the Reformierte Kirche ("English church"); in
Zug the facades of Johnson & Johnson, Park Tower, the Metalli, the Siemens site, the Zug-Schleife, the Untermüli,
the Neuhofstrasse, Partners Group and V-ZUG, St. Oswald's spire, the Stierenmarkt, the Strandbad, the boats in the
Bootshafen and the lakeside of the Artherstrasse; in Walchwil the Residenz Rigiblick, the fish hatchery and the
Hörndli halt (the road galleries are in galleries.py); in Cham the Papieri and the Röhrliberg sports ground; in
Baar the Partners Group campus; the Golfpark Holzhäusern (golf.py); and a rubber duck and a Zuger Kirschtorte.

ground(lpoly, lcls)  land-cover polygons drawn over the survey (lcls: the survey's classes of lpoly):
                     [(geometry in LV95, ground class, stripe angle)]
parts(ground_z)      hand-modelled parts: [(faces, facade style, wall ramp, roof ramp, mesh, noink[, grid])], faces
                     as in render.World.add_part (kind 0 roof, 1 wall; polygons in local a, b and absolute z),
                     grid a GRID entry for facade style 31
LANDMARK, WALL_RAMP, ROOF_RAMP, FASCIA   colour and facade overrides by EGID
"""
import math

import numpy as np
import shapely
from shapely import affinity

import galleries
import golf
from common import E0, N0

# ground classes added to the survey's (render.GROUND_RAMP)
COURT, WHITE = 102, 103
PITCH, TURF, TARTAN, LANE, YLINE, SECTOR = 104, 105, 106, 107, 108, 109
PLATFORM = 110      # railway platform paving, drawn over the track bed
PLAZA, SAND = 7, 24
LW = 0.3            # half width of painted lines: one 0.5 m ground cell and a bit
PLAIN = 23          # facade style with nothing drawn on the walls


# ------------------------------------------------------------------ geometry helpers
def _frame(P):
    """Centre, unit long axis, unit short axis, half length and half width of a polygon's minimum rectangle."""
    c = np.array(P.minimum_rotated_rectangle.exterior.coords)[:4]
    e0, e1 = c[1] - c[0], c[2] - c[1]
    if np.hypot(*e0) < np.hypot(*e1):
        e0, e1 = e1, e0
    L, W = e0 / np.hypot(*e0), e1 / np.hypot(*e1)
    return c.mean(0), L, W, np.hypot(*e0) / 2, np.hypot(*e1) / 2


def _corners(pts):
    """Frame of a rectangle given by its corners in order, the first side along the long axis."""
    p = np.asarray(pts, np.float64)
    e0, e1 = p[1] - p[0], p[2] - p[1]
    if np.hypot(*e0) < np.hypot(*e1):
        e0, e1 = e1, e0
    return p.mean(0), e0 / np.hypot(*e0), e1 / np.hypot(*e1), np.hypot(*e0) / 2, np.hypot(*e1) / 2


def _place(g, C, L, W):
    """Local (x along L, y along W) geometry to LV95."""
    return affinity.affine_transform(g, [L[0], W[0], L[1], W[1], C[0], C[1]])


def _seg(x0, y0, x1, y1, w=LW):
    return shapely.LineString([(x0, y0), (x1, y1)]).buffer(w, cap_style="square")


def _circle(x, y, r, w=LW):
    return shapely.Point(x, y).buffer(r + w, quad_segs=24).difference(shapely.Point(x, y).buffer(r - w, quad_segs=24))


def _rect(x0, y0, x1, y1, w=LW):
    return shapely.union_all([_seg(x0, y0, x1, y0, w), _seg(x1, y0, x1, y1, w), _seg(x1, y1, x0, y1, w),
                              _seg(x0, y1, x0, y0, w)])


def pitch_lines(hl, hw):
    """Football markings (Laws of the Game) on a pitch of half length hl and half width hw, local frame;
    the boxes and circles scale down on junior pitches."""
    k = min(1.0, 2 * hw / 68.0)
    g = [_rect(-hl, -hw, hl, hw), _seg(0, -hw, 0, hw), _circle(0, 0, 9.15 * k), shapely.Point(0, 0).buffer(0.4)]
    for s in (-1, 1):
        xb, xg, xs = s * (hl - 16.5 * k), s * (hl - 5.5 * k), s * (hl - 11.0 * k)
        g += [_seg(s * hl, -20.16 * k, xb, -20.16 * k), _seg(xb, -20.16 * k, xb, 20.16 * k),
              _seg(xb, 20.16 * k, s * hl, 20.16 * k),
              _seg(s * hl, -9.16 * k, xg, -9.16 * k), _seg(xg, -9.16 * k, xg, 9.16 * k), _seg(xg, 9.16 * k, s * hl, 9.16 * k),
              shapely.Point(xs, 0).buffer(0.4)]
        arc = _circle(xs, 0, 9.15 * k)
        g.append(arc.intersection(shapely.box(min(xb - s * 20, xb), -20, max(xb, xb - s * 20), 20)))
    return shapely.union_all(g)


def tennis_lines():
    """A tennis court's lines in a local frame (x along the court)."""
    hy, hd, hs, sv = 11.885, 5.485, 4.115, 6.40
    return shapely.union_all([_rect(-hy, -hd, hy, hd), _seg(-hy, -hs, hy, -hs), _seg(-hy, hs, hy, hs),
                              _seg(-sv, -hs, -sv, hs), _seg(sv, -hs, sv, hs), _seg(-sv, 0, sv, 0),
                              _seg(-hy, 0, -hy + 0.4, 0), _seg(hy - 0.4, 0, hy, 0)])


def _box(c, e, hu, hv, z0, z1):
    """A box centred at plan point c, half sizes hu along e and hv across, faces in local coordinates."""
    e = np.asarray(e, np.float64) / np.hypot(*e)
    f = np.array([-e[1], e[0]])
    R = [tuple(np.asarray(c) + su * hu * e + sv * hv * f) for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    n = len(R)
    return ([(1, [(*R[i], z0), (*R[(i + 1) % n], z0), (*R[(i + 1) % n], z1), (*R[i], z1)]) for i in range(n)]
            + [(0, [(*p, z1) for p in R])])


def _prism(c, r, n, z0, z1, a0=0.0):
    R = [(c[0] + r * math.cos(a0 + 2 * math.pi * i / n), c[1] + r * math.sin(a0 + 2 * math.pi * i / n)) for i in range(n)]
    return ([(1, [(*R[i], z0), (*R[(i + 1) % n], z0), (*R[(i + 1) % n], z1), (*R[i], z1)]) for i in range(n)]
            + [(0, [(*p, z1) for p in R])])


def _frustum(c, r0, z0, r1, z1, n=8, kind=1):
    R0 = [(c[0] + r0 * math.cos(2 * math.pi * i / n), c[1] + r0 * math.sin(2 * math.pi * i / n)) for i in range(n)]
    R1 = [(c[0] + r1 * math.cos(2 * math.pi * i / n), c[1] + r1 * math.sin(2 * math.pi * i / n)) for i in range(n)]
    return [(kind, [(*R0[i], z0), (*R0[(i + 1) % n], z0), (*R1[(i + 1) % n], z1), (*R1[i], z1)]) for i in range(n)]


def _tube(path, r, n=6):
    """A tube of radius r along a 3D path (local coordinates); upper facets as roof, the rest as wall."""
    P = np.asarray(path, np.float64)
    T = np.gradient(P[:, :2], axis=0)
    T /= np.linalg.norm(T, axis=1)[:, None] + 1e-12
    Nh = np.column_stack([-T[:, 1], T[:, 0]])
    ph = [2 * math.pi * j / n for j in range(n)]
    ring = [[P[i] + r * np.array([math.cos(p) * Nh[i, 0], math.cos(p) * Nh[i, 1], math.sin(p)]) for p in ph]
            for i in range(len(P))]
    faces = []
    for i in range(len(P) - 1):
        for j in range(n):
            q = [ring[i][j], ring[i][(j + 1) % n], ring[i + 1][(j + 1) % n], ring[i + 1][j]]
            up = math.sin(ph[j] + math.pi / n) > 0.5
            faces.append((0 if up else 1, [tuple(v) for v in q]))
    return faces


def _ellipsoid(c, e, rx, ry, rz, zc, z0, n=14, m=6, cap=1.3):
    """An ellipsoid with half axes rx along plan direction e, ry across and rz up, centred at height zc and cut
    off below z0. Facets that face up more than 50 degrees are roof, the rest wall; the top is capped flat."""
    e = np.asarray(e, np.float64) / np.hypot(*e)
    f = np.array([-e[1], e[0]])
    p0 = math.asin(max(-1.0, min(1.0, (z0 - zc) / rz)))
    phis = np.linspace(p0, cap, m + 1)
    ths = [2 * math.pi * j / n for j in range(n)]

    def pt(ph, th):
        u, v = math.cos(ph) * math.cos(th), math.cos(ph) * math.sin(th)
        q = np.asarray(c, np.float64) + rx * u * e + ry * v * f
        return (q[0], q[1], zc + rz * math.sin(ph))

    faces = []
    for i in range(m):
        for j in range(n):
            ph, th = (phis[i] + phis[i + 1]) / 2, ths[j] + math.pi / n
            nz = math.sin(ph) / rz / math.hypot(math.cos(ph) / min(rx, ry), math.sin(ph) / rz)
            q = [pt(phis[i], ths[j]), pt(phis[i], ths[(j + 1) % n]), pt(phis[i + 1], ths[(j + 1) % n]),
                 pt(phis[i + 1], ths[j])]
            faces.append((0 if nz > 0.77 else 1, q))
    faces.append((0, [pt(phis[-1], th) for th in ths]))
    return faces


# ------------------------------------------------------------------ Herti
# Sportanlage Herti, Zug. Pitches from the survey's polygons (found by a point inside), lines measured on
# SWISSIMAGE (2023); the stadium pitch (105 x 68 m) by its corners. Natural grass is mown in bands across the
# pitch; the artificial turf pitches are a brighter, even green. On the east middle pitch a junior pitch is
# lined in yellow over the full-size lines.
HERTI_STADIUM = [(2681082.4, 1225822.4), (2681062.4, 1225719.3), (2681129.2, 1225706.4), (2681149.1, 1225809.5)]
HERTI_PITCHES = [  # point in the survey polygon, surface, inset of the lines from its rectangle, junior pitch
    ((2681105.8, 1225764.5), PITCH, None, False),
    ((2681090.7, 1225904.5), PITCH, 1.2, False),
    ((2681159.5, 1225890.9), TURF, 3.0, True),
    ((2681256.6, 1226307.3), TURF, 3.0, False),
    ((2681326.2, 1226316.6), TURF, 3.0, False),
    ((2681423.1, 1226343.4), TURF, 3.0, False),
]
# athletics: a 6-lane oval (lanes 1.22 m) round bends on these centres, inner radius 36.99 m (measured on
# SWISSIMAGE); blue tartan; in the north D two grey throwing sectors either side of a tartan runway
TRACK = dict(s=(2681147.7, 1226013.4), n=(2681165.2, 1226102.7), r0=36.99, lanes=6, lane=1.22,
             apron=(2681168.1, 1226117.4), infield=(2681156.0, 1226053.6))
# floodlight masts: the stadium's four (22 m) and three between the middle pitches (14 m), measured on the
# orthophoto by their shadows; each lamp head faces the pitch centre
HERTI_MASTS = [((2681145, 1225709), 22.0, (2681105.8, 1225764.5)), ((2681162, 1225799), 22.0, (2681105.8, 1225764.5)),
               ((2681071, 1225816), 22.0, (2681105.8, 1225764.5)), ((2681052, 1225721), 22.0, (2681105.8, 1225764.5)),
               ((2681117.7, 1225860.7), 14.0, (2681159.5, 1225890.9)), ((2681125.1, 1225898.1), 14.0, (2681090.7, 1225904.5)),
               ((2681132.9, 1225939.4), 14.0, (2681159.5, 1225890.9))]


def _herti(find):
    out = []
    for pt, cls, inset, junior in HERTI_PITCHES:
        P = find(pt)
        if P is None:
            continue
        if inset is None:
            C, L, W, hl, hw = _corners(HERTI_STADIUM)
        else:
            C, L, W, hl, hw = _frame(P)
            hl, hw = min(hl - inset, 52.5), min(hw - inset, 34.0)
        ang = math.atan2(L[1], L[0]) + math.pi / 2
        out.append((P, cls, ang))
        out.append((_place(pitch_lines(hl, hw), C, L, W), WHITE, 0.0))
        if junior:
            out.append((_place(pitch_lines(36.0, 25.0), C, L, W), YLINE, 0.0))
    T = TRACK
    cs, cn = np.array(T["s"]), np.array(T["n"])
    u = (cn - cs) / np.hypot(*(cn - cs))
    axis = shapely.LineString([cs, cn])
    r0, r1 = T["r0"], T["r0"] + T["lanes"] * T["lane"] + 0.13
    inner = axis.buffer(r0, quad_segs=32)
    ring = axis.buffer(r1, quad_segs=32).difference(inner)
    w = np.array([u[1], -u[0]])
    far = cn + u * 60
    dzone = inner.intersection(shapely.Polygon([cn - w * 60, cn + w * 60, far + w * 60, far - w * 60]))
    apron = find(T["apron"])
    blue = ring if apron is None else ring.union(apron.difference(inner))
    out.append((blue, TARTAN, 0.0))
    infield = inner.difference(dzone)
    out.append((infield, PITCH, math.atan2(u[1], u[0]) + math.pi / 2))
    out.append((dzone, PITCH, math.atan2(u[1], u[0]) + math.pi / 2))
    for s in (-1, 1):
        apex = cn + s * w * 3.2
        pts = [apex] + [apex + 27.0 * (math.cos(t) * u + s * math.sin(t) * w) for t in np.linspace(0.05, 1.05, 12)]
        out.append((shapely.Polygon(pts), SECTOR, 0.0))
    run = shapely.LineString([cn, cn + u * (r0 + 0.5)]).buffer(1.9, cap_style="flat")
    out.append((run, TARTAN, 0.0))
    lanes = [axis.buffer(r0 + k * T["lane"], quad_segs=32).exterior.buffer(0.22) for k in range(1, T["lanes"])]
    out.append((shapely.union_all(lanes).intersection(ring), LANE, 0.0))
    out.append((inner.exterior.buffer(0.25).union(axis.buffer(r1, quad_segs=32).exterior.buffer(0.25)), WHITE, 0.0))
    return out


def _mast(ground_z, c, H, toward):
    a, b = c[0] - E0, c[1] - N0
    z0 = ground_z(a, b) - 0.3
    d = np.array(toward) - np.array(c)
    d /= np.hypot(*d)
    f = (-d[1], d[0])
    head_c = (a + 0.5 * d[0], b + 0.5 * d[1])
    return [(_box((a, b), d, 0.3, 0.3, z0, z0 + H), PLAIN, "w_grey", "r_light", False, True),
            (_box(head_c, f, 1.6, 0.3, z0 + H - 0.4, z0 + H + 1.2), PLAIN, "white", "r_light", False, True)]


# ------------------------------------------------------------------ Institut Montana, Zugerberg
# Two clay courts end to end west of the main building (71.1 by 16.2 m, corners on SWISSIMAGE).
MONTANA_COURTS = [(2683049.1, 1222105.8), (2683015.2, 1222043.3), (2683001.0, 1222051.0), (2683034.9, 1222113.5)]


def _montana():
    C, L, W, hl, hw = _corners(MONTANA_COURTS)
    out = [(shapely.Polygon(MONTANA_COURTS), COURT, math.atan2(L[1], L[0]))]
    for s in (-1, 1):
        out.append((_place(tennis_lines(), C + s * hl / 2 * L, L, W), WHITE, 0.0))
    return out


# ------------------------------------------------------------------ Ägeribad, Unterägeri
# Beach volleyball court (sand, 16 by 8 m lined) north-west of the bath; landing jetty, the diving raft off the
# beach and the white flume that loops twice north of the pool hall (SWISSIMAGE; swissSURFACE3D top 739.3 m).
AEG_VOLLEY = (2688877.0, 1220996.0, 2688902.0, 1221014.0)
AEG_JETTY = ((2688940.0, 1220900.5), (2688918.0, 1220884.5), 2.5, 724.7)
AEG_RAFT = (2688910.0, 1220845.0)
AEG_LAKE = 724.1
AEG_SLIDE = dict(c1=(2688994.3, 1220963.1), c2=(2689006.4, 1220963.9), r=4.3, top=739.3, bottom=731.2)


def _aegeri_ground():
    x0, y0, x1, y1 = AEG_VOLLEY
    C = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
    L, W = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    lines = shapely.union_all([_rect(-8, -4, 8, 4, 0.25), _seg(0, -4.6, 0, 4.6, 0.25)])
    return [(shapely.box(x0, y0, x1, y1), SAND, 0.0), (_place(lines, C, L, W), WHITE, 0.0)]


def _aegeri_parts(ground_z):
    out = []
    # jetty: deck on piles
    (pa, pb), (qa, qb), wd, zt = AEG_JETTY
    p = np.array([pa - E0, pb - N0])
    q = np.array([qa - E0, qb - N0])
    e = q - p
    ln = np.hypot(*e)
    out.append((_box((p + q) / 2, e, ln / 2, wd / 2, zt - 0.35, zt), PLAIN, "w_conc", "r_white", False, False))
    for t in np.linspace(0.1, 1.0, 6):
        c = p + t * e
        for s in (-1, 1):
            f = np.array([-e[1], e[0]]) / ln * s * (wd / 2 - 0.2)
            out.append((_box(c + f, e, 0.15, 0.15, AEG_LAKE - 1.5, zt - 0.35), PLAIN, "w_conc", "r_white", False, True))
    # diving raft: a floating deck with a frame tower and a board
    c = np.array([AEG_RAFT[0] - E0, AEG_RAFT[1] - N0])
    e = np.array([1.0, 0.4])
    out.append((_box(c, e, 2.2, 2.2, AEG_LAKE - 0.2, AEG_LAKE + 0.35), PLAIN, "w_wood", "wood", False, False))
    for su in (-1, 1):
        for sv in (-1, 1):
            f = np.array([-e[1], e[0]]) / np.hypot(*e)
            k = c + su * 0.8 * e / np.hypot(*e) + sv * 0.8 * f
            out.append((_box(k, e, 0.08, 0.08, AEG_LAKE + 0.35, AEG_LAKE + 3.3), PLAIN, "w_grey", "r_light", False, True))
    out.append((_box(c, e, 0.95, 0.95, AEG_LAKE + 3.3, AEG_LAKE + 3.45), PLAIN, "white", "r_white", False, True))
    out.append((_box(c - 1.8 * e / np.hypot(*e), e, 1.0, 0.25, AEG_LAKE + 3.35, AEG_LAKE + 3.45), PLAIN, "white",
                "r_white", False, True))
    # flume: from the tower on the hall roof round the east loop, then the west loop, down into the hall
    S = AEG_SLIDE
    c1 = np.array(S["c1"]) - [E0, N0]
    c2 = np.array(S["c2"]) - [E0, N0]
    m = (c1 + c2) / 2
    r = S["r"]
    pts = []
    for cc, sgn in ((c2, -1), (c1, 1)):
        a0 = math.atan2(*(m - cc)[::-1])
        for t in np.linspace(0, 2 * math.pi, 40, endpoint=False):
            pts.append(cc + r * np.array([math.cos(a0 + sgn * t), math.sin(a0 + sgn * t)]))
    pts.append(m)
    pts = np.array(pts)
    seg = np.r_[0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]
    zz = S["top"] - (S["top"] - S["bottom"]) * seg / seg[-1]
    out.append((_tube(np.column_stack([pts, zz]), 0.6), PLAIN, "white", "white", False, False))
    for i in range(4, len(pts) - 1, 9):
        g = ground_z(*pts[i])
        out.append((_box(pts[i], (1, 0), 0.12, 0.12, g - 0.3, zz[i] - 0.6), PLAIN, "w_grey", "r_light", False, True))
    out.append((_prism(m, 1.2, 8, S["bottom"] - 4.0, S["top"] + 0.4), PLAIN, "w_slat", "r_slate", False, False))
    return out


# ------------------------------------------------------------------ Katastrophenbucht, Zug
# The bay left by the Vorstadt slide of 5 July 1887. Under the road along its back a gallery (survey: 455 m^2)
# whose back wall Maria Bettina Cogliatti painted in 1998 as 21 trompe-l'oeil colour fields, warm at the
# Vorstadtquai end (south), cool blue at the Alpenquai end. From the south-west the deck hides the wall, so
# the map shows it at the deck edge: the inner wall line of the survey, from the promenade (414.1 m) to the
# road (416.6 m). A fountain jet rises from the bay in summer (photographs: Commons, 2019).
KAT_WALL = [(11543.0, 14827.3), (11537.2, 14845.1), (11533.6, 14855.5), (11527.7, 14868.2), (11508.8, 14904.2),
            (11503.7, 14913.4), (11498.4, 14921.5), (11489.9, 14933.5)]
KAT_FIELDS = ["p_yellow", "p_orange", "w_crimson", "p_magenta", "p_yellow", "r_maroon", "p_teal", "p_orange",
              "w_crimson", "p_violet", "turf", "w_crimson", "p_magenta", "p_violet", "p_lblue", "p_blue",
              "p_violet", "p_blue", "tartan", "p_lblue", "p_blue"]
KAT_Z = (414.1, 416.7)
KAT_JET = dict(c=(11489.0, 14813.0), z0=413.73, z1=431.0, top=433.6)


def _kat_parts():
    out = []
    line = shapely.LineString(KAT_WALL)
    L = line.length
    n = len(KAT_FIELDS)
    z0, z1 = KAT_Z
    for i, ramp in enumerate(KAT_FIELDS):
        p = line.interpolate(i * L / n)
        q = line.interpolate((i + 1) * L / n)
        p, q = np.array(p.coords[0]), np.array(q.coords[0])
        d = q - p
        o = np.array([-d[1], d[0]]) / np.hypot(*d)      # towards the lake (west of a northward line)
        if o[0] > 0:
            o = -o
        P0, Q0 = p + 0.6 * o, q + 0.6 * o
        P1, Q1 = p - 0.4 * o, q - 0.4 * o
        faces = [(1, [(*P0, z0), (*Q0, z0), (*Q0, z1), (*P0, z1)]),
                 (0, [(*P0, z1), (*Q0, z1), (*Q1, z1), (*P1, z1)])]
        out.append((faces, 28, ramp, "plaza", False, True))
    J = KAT_JET
    c = J["c"]
    jet = (_frustum(c, 0.45, J["z0"], 0.22, J["z1"], 8)
           + _frustum(c, 0.22, J["z1"], 1.3, J["top"] - 0.5, 8, kind=0)
           + _frustum(c, 1.3, J["top"] - 0.5, 0.2, J["top"], 8, kind=0))
    out.append((jet, PLAIN, "white", "white", False, True))
    out.append((_frustum(c, 2.6, J["z0"] + 0.02, 0.4, J["z0"] + 0.25, 12, kind=0), PLAIN, "foam", "foam", False, True))
    return out


# ------------------------------------------------------------------ Bahnhof Zug
# The station of 2003 (Max Bosshard and Christoph Luchsinger): a glass building over the street-level hall, its roof
# mostly the ribbed glass of the atrium. The platform canopies stand 4.7 m above the platforms on one row of
# columns; the survey has them as bare roofs (C1/2, C5/6, C7, the cover over the stair of platform 7) and the roof
# of platform 3/4 as part of the station building, walled down to the tracks in glass. They are rebuilt here: the
# roof, a 0.55 m anthracite fascia and columns every 12 m along the middle. The survey draws the platforms as
# track bed: they are paved here from the OpenStreetMap outlines, with the white safety line 0.8 m in from the edge.
STATION_EGID = 190204092
BF_BOX = (11480.0, 15140.0, 11700.0, 15700.0)
BF_CANOPY_Z = (427.0, 431.0)
BF_PLATFORM_Z = 425.1
BF_PLATFORMS = {
    "1/2": [(11649.9, 15199.4), (11656.5, 15198.6), (11656.7, 15201.0), (11654.3, 15201.2), (11657.2, 15240.2), (11658.9,
            15240.1), (11688.2, 15618.2), (11689.3, 15635.5), (11689.5, 15649.0), (11688.5, 15677.6), (11686.6, 15677.8),
            (11685.0, 15650.2)],
    "3/4": [(11676.0, 15628.5), (11679.5, 15678.4), (11677.0, 15678.4), (11670.7, 15629.1), (11666.3, 15585.1), (11658.7,
            15487.5), (11656.6, 15465.9), (11650.2, 15419.5), (11646.5, 15402.4), (11639.7, 15377.6), (11634.8, 15363.4),
            (11628.1, 15347.6), (11619.9, 15331.0), (11610.5, 15315.7), (11599.0, 15299.2), (11584.8, 15282.3), (11576.1,
            15273.2), (11569.1, 15266.5), (11554.3, 15253.8), (11539.9, 15243.3), (11532.9, 15238.5), (11519.9, 15230.9),
            (11501.1, 15221.3), (11502.6, 15217.8), (11512.7, 15222.9), (11514.7, 15219.8), (11527.6, 15226.7), (11540.5,
            15234.7), (11540.2, 15235.5), (11558.9, 15250.3), (11568.8, 15255.0), (11576.9, 15262.7), (11587.4, 15273.6),
            (11601.9, 15290.2), (11618.1, 15313.1), (11628.5, 15330.5), (11641.3, 15360.0), (11643.0, 15361.1), (11644.5,
            15361.3), (11646.0, 15360.4), (11647.0, 15358.0), (11644.8, 15331.5), (11645.6, 15324.4), (11645.1, 15316.5),
            (11640.9, 15258.8), (11639.1, 15244.0), (11637.3, 15222.3), (11638.5, 15222.3), (11639.2, 15195.7), (11637.7,
            15184.6), (11637.2, 15156.6), (11643.0, 15156.8), (11643.0, 15197.9), (11644.1, 15231.1), (11656.0, 15384.5)],
    "5/6": [(11649.5, 15472.9), (11659.9, 15602.0), (11657.2, 15602.2), (11650.4, 15550.6), (11643.9, 15474.6), (11639.3,
            15440.4), (11635.2, 15418.8), (11627.0, 15387.6), (11616.6, 15359.0), (11602.3, 15331.4), (11596.4, 15322.3),
            (11585.1, 15306.7), (11573.5, 15292.7), (11568.8, 15287.6), (11550.3, 15270.1), (11533.9, 15257.0), (11516.0,
            15245.1), (11496.1, 15234.0), (11498.7, 15228.5), (11516.8, 15237.5), (11531.9, 15246.7), (11546.3, 15257.0),
            (11554.5, 15263.8), (11563.7, 15271.9), (11574.4, 15282.5), (11585.0, 15294.5), (11597.5, 15310.7), (11603.3,
            15319.2), (11613.9, 15337.1), (11619.2, 15347.7), (11628.0, 15368.1), (11632.6, 15381.2), (11639.5, 15407.6),
            (11642.1, 15420.4), (11645.7, 15442.8)],
    "7": [(11637.5, 15491.8), (11633.7, 15491.9), (11632.4, 15479.5), (11633.4, 15479.4), (11630.9, 15458.9), (11627.7,
            15437.8), (11625.8, 15429.0), (11623.3, 15429.3), (11613.7, 15394.3), (11617.1, 15393.1), (11613.1, 15380.5),
            (11603.7, 15358.2), (11583.6, 15323.3), (11565.3, 15298.9), (11563.3, 15300.7), (11559.6, 15299.1), (11561.6,
            15297.3), (11550.8, 15285.1), (11535.2, 15271.6), (11519.5, 15260.0), (11505.9, 15251.3), (11488.5, 15242.2),
            (11489.9, 15239.5), (11505.5, 15247.6), (11523.8, 15259.3), (11537.2, 15269.2), (11552.5, 15282.4), (11571.3,
            15302.1), (11586.1, 15321.4), (11594.6, 15334.6), (11605.5, 15354.2), (11611.4, 15367.1), (11620.0, 15391.2),
            (11624.9, 15408.7), (11631.9, 15443.0), (11634.4, 15460.0)],
}


def platforms():
    """Zug station's platform outlines in LV95 (prep.prep_grade lifts the terrain under them over the hall)."""
    return [shapely.Polygon([(a + E0, b + N0) for a, b in pts]) for pts in BF_PLATFORMS.values()]


def _bf_ground():
    """Platform paving, and the white safety line along the edges that face a track: the band 0.8 to 1.3 m in
    from the edge, where it lies within 3.4 m of a track centreline of the survey (the edge stands 1.65 to
    1.8 m from it). Not along the outer wall of platform 7 or across the platform ends."""
    import pickle
    from common import WORK
    G = platforms()
    box = shapely.union_all(G).buffer(10.0)
    ra = pickle.load(open(WORK / "rails_av.pkl", "rb"))
    trk = [shapely.LineString(t) for t in ra["tracks"] if len(t) > 1]
    near = shapely.union_all([t.buffer(3.4) for t in trk if t.intersects(box)])
    out = []
    for g in G:
        out.append((g, PLATFORM, 0.0))
        band = g.buffer(-0.8, join_style="mitre").difference(g.buffer(-1.3, join_style="mitre"))
        band = band.intersection(near)
        if not band.is_empty:
            out.append((band, WHITE, 0.0))
    return out


def replaced(V, T, K, Bi, info, bmin, bmax):
    """Survey triangles that the canopy parts replace: a mask over the triangles, and the canopies' roof
    triangles (local a, b, absolute z): the bare canopy roofs in the station area, and the part of the station
    building below 431 m (the roof over platform 3/4 and its glass walls)."""
    a0, b0, a1, b1 = BF_BOX
    z0, z1 = BF_CANOPY_Z
    egid = np.array([d["egid"] for d in info])
    inbox = (bmin[:, 0] > a0) & (bmax[:, 0] < a1) & (bmin[:, 1] > b0) & (bmax[:, 1] < b1)
    bare = np.nonzero(inbox & (bmax[:, 2] - bmin[:, 2] < 0.3) & (bmin[:, 2] > z0) & (bmax[:, 2] < z1))[0]
    station = np.nonzero(egid == STATION_EGID)[0]
    cand = np.nonzero(np.isin(Bi, np.concatenate([bare, station])))[0]
    P = V[T[cand]]
    zmx = P[:, :, 2].max(1)
    c = P.mean(1)
    sel = np.isin(Bi[cand], bare) | ((zmx < z1) & (c[:, 0] > a0) & (c[:, 0] < a1) & (c[:, 1] > b0) & (c[:, 1] < b1))
    drop = np.zeros(len(T), bool)
    drop[cand[sel]] = True
    for e, zmin in DROP:
        for bi in np.nonzero(egid == e)[0]:
            t = np.nonzero(Bi == bi)[0]
            drop[t[V[T[t]][:, :, 2].min(1) > zmin]] = True
    roofs = [p for p, k in zip(P[sel], K[cand[sel]]) if k == 0]
    return drop, roofs


def canopies(tris, ground_z):
    """Parts for the canopies: roof triangles grouped into canopies, each with its fascia and columns."""
    tris = list(tris)
    if not tris:
        return []
    polys = [shapely.Polygon(np.asarray(p)[:, :2]) for p in tris]
    ok = [i for i, g in enumerate(polys) if g.area > 1e-3]
    merged = shapely.union_all([polys[i].buffer(0.05, join_style="mitre") for i in ok])
    groups = list(getattr(merged, "geoms", [merged]))
    gtree = shapely.STRtree(groups)
    by = {}
    for i in ok:
        hit = gtree.query(polys[i].representative_point(), predicate="within")
        if len(hit):
            by.setdefault(int(hit[0]), []).append(i)
    out = []
    from shapely.geometry.polygon import orient
    for gi, members in by.items():
        G = orient(groups[gi].buffer(-0.05, join_style="mitre").simplify(0.1), 1.0)
        if G.is_empty or G.geom_type != "Polygon":
            continue
        top = float(np.mean([np.asarray(tris[i])[:, 2].mean() for i in members]))
        z0 = top - 0.55
        roof = [(0, [tuple(v) for v in np.asarray(tris[i])]) for i in members]
        ring = list(G.exterior.coords)[:-1]
        fascia = []
        for j in range(len(ring)):
            p, q = ring[j], ring[(j + 1) % len(ring)]
            if math.hypot(q[0] - p[0], q[1] - p[1]) < 0.05:
                continue
            fascia.append((1, [(*p, z0), (*q, z0), (*q, top), (*p, top)]))
        allp = np.concatenate([np.asarray(f[1]) for f in roof + fascia])
        cen = allp.mean(0)
        good, lone = [], []
        for f in fascia:
            Q = np.asarray(f[1])
            d = Q[1, :2] - Q[0, :2]
            n = np.array([d[1], -d[0]])
            (good if np.dot(Q.mean(0)[:2] - cen[:2], n) >= 0 else lone).append(f)
        out.append((roof + good, PLAIN, "r_slate", "w_grey", False, False))
        for f in lone:          # faces whose outward side points toward the part's centre: a part each
            out.append(([f], PLAIN, "r_slate", "w_grey", False, True))
        # columns: a single row along the middle, every 12 m
        xa, ya, xb, yb = G.bounds
        ga, gb = np.meshgrid(np.arange(xa, xb, 0.5) + 0.25, np.arange(ya, yb, 0.5) + 0.25)
        ga, gb = ga.ravel(), gb.ravel()
        ins = shapely.contains_xy(G, ga, gb)
        ga, gb = ga[ins], gb[ins]
        if not len(ga):
            continue
        dist = shapely.distance(shapely.points(ga, gb), G.exterior)
        from scipy.spatial import cKDTree
        kd = cKDTree(np.column_stack([ga, gb]))
        loc = np.array([dist[nb].max() for nb in kd.query_ball_point(np.column_stack([ga, gb]), 2.5)])
        mid = np.nonzero((dist >= 0.9 * loc) & (dist >= 1.0))[0]
        picked = []
        for i in mid[np.argsort(-dist[mid])]:
            if all(math.hypot(ga[i] - ga[j], gb[i] - gb[j]) >= 12.0 for j in picked):
                picked.append(i)
        for i in picked:
            g = min(BF_PLATFORM_Z, ground_z(ga[i], gb[i])) - 0.2
            out.append((_box((ga[i], gb[i]), (1.0, 0.0), 0.17, 0.17, g, z0), PLAIN, "r_slate", "r_slate", False, False))
    return out


# ------------------------------------------------------------------ two jokes
# A rubber duck, some seven metres long, in a pond in Hünenberg (2675163 / 1224013): large enough to see when
# zoomed in, too small to notice from afar. It swims to screen right, turned a little towards the viewer.
DUCK = dict(c=(2675163.0, 1224013.0), e=(0.6, -1.4), k=1.4)


def _duck(ground_z):
    k = DUCK["k"]
    c = np.array(DUCK["c"]) - [E0, N0]
    e = np.asarray(DUCK["e"], np.float64) / np.hypot(*DUCK["e"])
    f = np.array([-e[1], e[0]])
    wl = ground_z(*c)
    Y = "p_yellow"
    out = [(_ellipsoid(c, e, 2.1 * k, 1.55 * k, 1.35 * k, wl + 0.3 * k, wl, n=16, m=6), PLAIN, Y, Y, False, False)]
    # the tail: a blunt pyramid rising from the back of the body
    b0 = c - 1.55 * k * e
    B = [b0 + k * (su * 0.55 * e + sv * 0.6 * f) for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    zb, tip = wl + 0.9 * k, (*(c - 2.55 * k * e), wl + 2.0 * k)
    tail = [(0, [(*B[i], zb), (*B[(i + 1) % 4], zb), tip]) for i in range(4)]
    out.append((tail, PLAIN, Y, Y, False, False))
    hc = c + 0.95 * k * e
    hz = wl + 2.4 * k
    out.append((_ellipsoid(hc, e, 1.05 * k, 1.05 * k, 1.05 * k, hz, hz - 0.9 * k, n=14, m=6), PLAIN, Y, Y, False, False))
    out.append((_ellipsoid(c + 2.0 * k * e, e, 0.62 * k, 0.55 * k, 0.2 * k, hz - 0.22 * k, hz - 0.42 * k, n=10, m=3,
                           cap=1.2), PLAIN, "p_orange", "p_orange", False, False))
    for s_ in (-1, 1):
        d = math.cos(0.9) * e + s_ * math.sin(0.9) * f
        out.append((_ellipsoid(hc + 0.98 * k * d, d, 0.12 * k, 0.17 * k, 0.2 * k, hz + 0.3 * k, hz + 0.08 * k, n=8, m=3),
                    PLAIN, "ink", "ink", False, True))
    return out


# A Zuger Kirschtorte eight metres across beside the Weidscheune at 909 m, east of Oberägeri (EGID 191718217), with a slice
# cut out on the side towards the viewer: japonaise, kirsch buttercream, kirsch-soaked sponge, buttercream,
# japonaise; roasted almond flakes round the side and icing sugar on top, scored in diamonds.
TORTE = dict(c=(2695009.0, 1222954.0), r=4.0, plate=4.8, cut=(200.0, 250.0))
TORTE_LAYERS = [(0.0, 0.3, "wheat"), (0.3, 0.6, "p_magenta"), (0.6, 1.6, "w_salmon"), (1.6, 1.88, "p_magenta"),
                (1.88, 2.15, "wheat"), (2.15, 2.2, "w_white")]


def _torte(ground_z):
    T = TORTE
    c = np.array(T["c"]) - [E0, N0]
    R = T["r"]

    def zs(r):
        return [ground_z(*(c + r * np.array([math.cos(t), math.sin(t)]))) for t in np.linspace(0, 2 * math.pi, 16)]

    # the meadow falls some 15 per cent here: the cake stands on a cake stand, level, its plate clear of the slope
    foot, plate = zs(2.6) + [ground_z(*c)], zs(T["plate"])
    zf = max(foot) + 0.15
    zp = max(plate) + 0.4
    W = "w_white"
    out = [(_prism(c, 2.6, 24, min(foot) - 0.1, zf), PLAIN, W, "r_white", False, False),
           (_frustum(c, 1.4, zf, 0.8, zp - 0.2, 12) + _prism(c, 0.8, 12, zp - 0.4, zp - 0.2), PLAIN, W, "r_white",
            False, False),
           (_prism(c, T["plate"], 32, zp - 0.2, zp), PLAIN, W, "r_white", False, False)]
    t1, t2 = map(math.radians, T["cut"])
    th = np.linspace(t2, t1 + 2 * math.pi, 30)
    ring = [tuple(c + R * np.array([math.cos(t), math.sin(t)])) for t in th]
    zt = zp + TORTE_LAYERS[-1][1]
    side = [(1, [(*ring[i], zp), (*ring[i + 1], zp), (*ring[i + 1], zt), (*ring[i], zt)]) for i in range(len(ring) - 1)]
    side.append((0, [(*c, zt)] + [(*q, zt) for q in ring]))
    out.append((side, PLAIN, "w_ochre", "r_white", False, False))
    # the cut faces, layer by layer; one face per part, so that its normal keeps the winding's direction
    u1, u2 = np.array([math.cos(t1), math.sin(t1)]), np.array([math.cos(t2), math.sin(t2)])
    for z0, z1, ramp in TORTE_LAYERS:
        A0, A1 = (*c, zp + z0), (*c, zp + z1)
        out.append(([(1, [A0, (*(c + R * u2), zp + z0), (*(c + R * u2), zp + z1), A1])], PLAIN, ramp, ramp, False, True))
        out.append(([(1, [A1, (*(c + R * u1), zp + z1), (*(c + R * u1), zp + z0), A0])], PLAIN, ramp, ramp, False, True))
    # the diamonds scored in the icing sugar
    top = shapely.Polygon([tuple(c)] + ring).buffer(-0.25)
    bars = []
    for ang in (math.radians(30), math.radians(150)):
        d = np.array([math.cos(ang), math.sin(ang)])
        nrm = np.array([-d[1], d[0]])
        for k in np.arange(-R + 0.4, R, 1.6):
            o = c + k * nrm
            g = shapely.LineString([o - 2 * R * d, o + 2 * R * d]).intersection(top)
            for seg in getattr(g, "geoms", [g]):
                if seg.is_empty or seg.length < 0.3:
                    continue
                bars.append(seg.buffer(0.12, cap_style="flat"))
    for b in bars:
        P = list(b.exterior.coords)[:-1]
        out.append(([(0, [(x, y, zt + 0.015) for x, y in P])], PLAIN, "w_cream", "w_cream", False, True))
    return out


# ------------------------------------------------------------------ colour and facade overrides by EGID
FELDHOF = [160007689, 190122958, 160013297, 190193617, 190122946, 160013281, 160012744, 160012745, 160009605,
           160013296, 160009604, 190061678, 190061668, 190061671, 160007687, 160002934]
LANDMARK = {
    # Institut Montana: main building (1902), cream render with green shutters; Dependance pink; chalet timber
    319516: (15, "w_cream"), 319517: (1, "w_salmon"), 319518: (1, "w_wood"),
    # Ägeribad: grey timber slats over a glazed ground floor
    191486812: (27, "w_slat"),
    # Reformierte Kirche Zug (1904-06): rock-faced grey ashlar, round-arched windows
    190091500: (7, "w_stone"),
}
WALL_RAMP = {e: "w_white" for e in FELDHOF}     # Feldhof (2003-08): white render throughout
WALL_RAMP.update({191779453: "w_salmon", 191779458: "w_white", 191775704: "w_white", 191779452: "w_cream",
                  160002922: "w_ochre", 191732137: "w_grey", 400017841: "w_grey"})
ROOF_RAMP = ([(e, "r_sedum", -1e9, 1e9) for e in FELDHOF]
             + [(STATION_EGID, "r_light", 431.0, 438.0), (STATION_EGID, "r_glass", 438.0, 1e9)]
             + [(319516, "r_brown", -1e9, 1e9), (319517, "r_red", -1e9, 1e9), (319518, "r_slate", -1e9, 1e9),
                (191779453, "r_brown", -1e9, 1e9), (191779458, "r_slate", -1e9, 1e9), (191775704, "r_white", -1e9, 1e9),
                (191779452, "r_red", -1e9, 1e9), (160002922, "r_brown", -1e9, 1e9),
                (191732137, "r_green", -1e9, 1e9), (400017841, "r_green", -1e9, 1e9),
                (191486812, "r_solar", 736.5, 1e9), (191486812, "r_sedum", -1e9, 736.5),
                (190091500, "r_maroon", 442.5, 1e9), (190091500, "r_brown", -1e9, 442.5)])
# Institut Montana's top storey is dark timber: a band hung from the eaves
FASCIA = {319516: (3.0, "w_wood")}

# ------------------------------------------------------------------ Walchwil, Zugerstrasse
# Residenz Rigiblick, Zugerstrasse 48-54 (Atelier Burkhalter Sumi with Oxid Architektur, 2013 competition, finished
# 2022; photographs espazium.ch 2024): four butterfly-plan houses on the slope, white floor slabs, glass ribbons
# between silver ribbed metal panels, thin white roof slabs over a planted roof with solar panels.
RIGIBLICK = [191501152, 191501092, 191501093, 191500972]
# Fischbrutanlage (EGID 318830; KartaView 2019): teal horizontal boards with white fish on a white plinth, small
# windows under the eaves, dark brown tiles. Its neighbour to the south (Mehrfamilienhaus, 191475572): dark slate
# shingles over a white plinth. Zugerstrasse 94 (101494665), the house over the road gallery: white, glazed, a
# planted flat roof.
LANDMARK.update({e: (29, "w_mesh") for e in RIGIBLICK})
LANDMARK.update({318830: (30, "p_teal"), 191475572: (0, "r_slate"), 101494665: (2, "w_white")})
ROOF_RAMP += ([(e, "r_sedum", -1e9, 1e9) for e in RIGIBLICK]
              + [(318830, "r_brown", -1e9, 1e9), (101494665, "r_sedum", -1e9, 1e9)])
# (depth, ramp, facade style): the white edge of the Rigiblick roof slabs
FASCIA.update({e: (0.4, "w_white", PLAIN) for e in RIGIBLICK})

# ------------------------------------------------------------------ Walchwil, Hörndli halt
# Haltestelle Walchwil Hörndli (OSM ways 941433093 platform, 941433092 shelter, 1365633195/6 retaining walls;
# SWISSIMAGE): one side platform, 85 m by 3 m, on the north-east side of the double track, 0.55 m over the rail
# heads; behind it a retaining wall up to the Oberdorfstrasse sidewalk, 2.5 m higher, with the platform lamps
# along its foot; a small glass shelter with a flat roof and the ticket machine at the south-east end, steps up
# to the road. The terrain model smears the 3 m platform into the slope; prep.prep_grade levels it (pads()).
HOE_PLATFORM = [(2680931.0, 1218043.0), (2680930.6, 1218042.4), (2680934.4, 1218039.5), (2680935.8, 1218041.3),
                (2680941.9, 1218035.9), (2680941.0, 1218034.7), (2680944.8, 1218031.7), (2680954.2, 1218025.1),
                (2680953.1, 1218023.3), (2680941.5, 1218031.0), (2680934.4, 1218036.1), (2680922.9, 1218045.3),
                (2680913.9, 1218052.9), (2680904.0, 1218062.0), (2680891.5, 1218074.5), (2680894.0, 1218076.8),
                (2680912.2, 1218059.3)]
HOE_SHELTER_OUTLINE = [(2680934.4, 1218039.5), (2680930.6, 1218042.4), (2680931.0, 1218043.0), (2680932.0, 1218044.3),
                       (2680935.8, 1218041.3)]
HOE_Z = 438.2
HOE_SHELTER = dict(c=(2680933.2, 1218041.9), e=(3.8, -2.9), hu=2.4, hv=1.15)
HOE_MACHINE = (2680934.8, 1218040.6)
# the retaining wall behind the platform; the lower side is on the right of the line's direction (track side)
HOE_WALLS = [[(2680894.0, 1218076.8), (2680912.2, 1218059.3), (2680931.0, 1218043.0)]]
HOE_SIGN = 24.0             # station name board: metres along the wall from its north-west end
# The Oberdorfstrasse leaves the Zugerstrasse, enters a curved tunnel (OSM 94173067, swissTLM3D) under the
# meadow and the double track and comes out on the north-east side, from where it climbs beside the track past
# the platform. The survey still draws the road over the covered part (an open cutting before the double-track
# works); the orthophoto shows meadow there. Road levels at the portals from swissTLM3D.
HOE_TUNNEL = [(2680999.6, 1217961.7), (2681008.9, 1217959.6), (2681015.9, 1217959.1), (2681021.8, 1217960.7),
              (2681027.8, 1217965.1), (2681031.2, 1217969.2), (2681033.1, 1217973.4), (2681034.6, 1217977.6),
              (2681035.2, 1217981.4), (2681034.9, 1217984.9), (2681033.1, 1217990.6), (2681031.6, 1217993.0)]
# the old cutting east of the south-west portal (survey road and sidewalk), now meadow over the tunnel
HOE_CUT = [(2680999.8, 1217956.0), (2681021.0, 1217953.0), (2681024.5, 1217958.0), (2681018.5, 1217966.0),
           (2680999.8, 1217971.5)]
HOE_PORTALS = [(0, 419.8, 427.2), (-1, 426.5, 433.0)]     # (end of HOE_TUNNEL, road level, top of the headwall)


def pads():
    """Flat pads that prep.prep_grade levels the terrain to: (LV95 polygon, z, polygon of nodes to keep): the
    Hörndli platform and the road at the mouths of the Oberdorfstrasse tunnel."""
    g = _hoe_platform()
    out = [(g.buffer(0.7, join_style="mitre"), HOE_Z, _tracks_near(g).buffer(1.5))]
    # the road in front of the tunnel portals, which the 2 m terrain buries in the slope over the portal
    T = np.array(HOE_TUNNEL)
    for end, zr, _ in HOE_PORTALS:
        q = T[end]
        t = T[1] - T[0] if end == 0 else T[-2] - T[-1]
        t /= np.hypot(*t)
        n = np.array([-t[1], t[0]])
        mouth = shapely.Polygon([q - 4.0 * t - 2.6 * n, q + 0.3 * t - 2.6 * n, q + 0.3 * t + 2.6 * n, q - 4.0 * t + 2.6 * n])
        out.append((mouth, zr, shapely.Polygon()))
    return out


def _hoe_platform():
    """The platform with the shelter's notch filled (LV95)."""
    return shapely.Polygon(HOE_PLATFORM).union(shapely.Polygon(HOE_SHELTER_OUTLINE).buffer(0.05)).buffer(0)


def _tracks_near(g, d=10.0):
    """Survey track centrelines near g, as one geometry."""
    import pickle
    from common import WORK
    ra = pickle.load(open(WORK / "rails_av.pkl", "rb"))
    box = g.buffer(d)
    return shapely.union_all([shapely.LineString(t) for t in ra["tracks"]
                              if len(t) > 1 and shapely.LineString(t).intersects(box)])


def _safety_band(g, trk):
    """The white line 0.8 to 1.3 m in from the platform edge, where that edge faces a track (within 3.4 m of
    its centreline; the edge stands 1.65 to 1.8 m from it)."""
    band = g.buffer(-0.8, join_style="mitre").difference(g.buffer(-1.3, join_style="mitre"))
    return band.intersection(trk.buffer(3.4))


def _hoerndli_ground():
    g = _hoe_platform()
    trk = _tracks_near(g)
    # meadow over the road tunnel, off the track bed
    tun = shapely.LineString(HOE_TUNNEL)
    p0, p1 = np.array(HOE_TUNNEL[0]), np.array(HOE_TUNNEL[1])
    t = (p1 - p0) / np.hypot(*(p1 - p0))
    beyond = shapely.Polygon([p0 + 60 * np.array([-t[1], t[0]]), p0 - 60 * np.array([-t[1], t[0]]),
                              p0 - 60 * np.array([-t[1], t[0]]) + 80 * t, p0 + 60 * np.array([-t[1], t[0]]) + 80 * t])
    cover = (tun.buffer(4.5, cap_style="flat").union(shapely.Polygon(HOE_CUT)).intersection(beyond)
             .difference(_tracks_near(tun, 30.0).buffer(3.2)))
    return [(g, PLATFORM, 0.0), (_safety_band(g, trk), WHITE, 0.0), (cover, 13, 0.0)]


def _wall_runs(line, ground_z, step=6.0):
    """A retaining wall along a line, in pieces of at most step m: (a, b, base, top) in local coordinates;
    the foot from the terrain 1.2 m to the right, the top from the terrain 1.5 m to the left."""
    out = []
    ln = shapely.LineString(line)
    n = max(1, int(math.ceil(ln.length / step)))
    for i in range(n):
        a = np.array(ln.interpolate(i * ln.length / n).coords[0]) - [E0, N0]
        b = np.array(ln.interpolate((i + 1) * ln.length / n).coords[0]) - [E0, N0]
        t = (b - a) / np.hypot(*(b - a))
        nl = np.array([-t[1], t[0]])
        m = (a + b) / 2
        base = min(ground_z(*(m - 1.2 * nl)), ground_z(*(a - 1.2 * nl)), ground_z(*(b - 1.2 * nl))) - 0.3
        top = (ground_z(*(m + 1.5 * nl)) + ground_z(*(a + 1.5 * nl)) + ground_z(*(b + 1.5 * nl))) / 3 + 0.25
        out.append((a, b, base, top))
    return out


def _hoerndli_parts(ground_z):
    out = []
    g = affinity.translate(_hoe_platform(), -E0, -N0)
    P = np.asarray(g.exterior.coords)[:-1]
    # the concrete platform edge over the track: a 0.3 m kerb from the ballast to the paving
    trk = affinity.translate(_tracks_near(_hoe_platform()), -E0, -N0)
    for i in range(len(P)):
        a, b = P[i], P[(i + 1) % len(P)]
        L = np.hypot(*(b - a))
        if L < 1.0 or trk.distance(shapely.Point((a + b) / 2)) > 2.4:
            continue
        t = (b - a) / L
        f = np.array([-t[1], t[0]])
        if not g.contains(shapely.Point((a + b) / 2 + 0.3 * f)):
            f = -f
        out.append((_box((a + b) / 2 + 0.15 * f, t, L / 2, 0.15, HOE_Z - 0.8, HOE_Z + 0.03), PLAIN, "w_conc",
                    "r_light", False, False))
    # retaining walls up to the road
    for line in HOE_WALLS:
        for a, b, base, top in _wall_runs(line, ground_z):
            t = (b - a) / np.hypot(*(b - a))
            nl = np.array([-t[1], t[0]])
            out.append((_box((a + b) / 2 + 0.2 * nl, t, np.hypot(*(b - a)) / 2 + 0.05, 0.2, base, top), PLAIN,
                        "w_conc", "r_light", False, False))
    # lamps along the foot of the wall, every 14 m
    w = shapely.LineString(np.array(HOE_WALLS[0]) - [E0, N0])
    for s in np.arange(5.0, w.length, 14.0):
        p = np.array(w.interpolate(s).coords[0])
        q = np.array(w.interpolate(min(s + 0.5, w.length)).coords[0]) - np.array(w.interpolate(s - 0.5).coords[0])
        t = q / np.hypot(*q)
        nl = np.array([-t[1], t[0]])
        c = p - 0.45 * nl
        out.append((_box(c, t, 0.07, 0.07, HOE_Z, HOE_Z + 4.3), PLAIN, "w_grey", "r_light", False, True))
        out.append((_box(c - 0.25 * nl, t, 0.12, 0.35, HOE_Z + 4.2, HOE_Z + 4.35), PLAIN, "w_grey", "white", False,
                    True))
    # the shelter: glass back and ends, a flat dark roof on four posts
    S = HOE_SHELTER
    c = np.array(S["c"]) - [E0, N0]
    e = np.array(S["e"]) / np.hypot(*S["e"])
    f = np.array([-e[1], e[0]])            # towards the wall
    if trk.distance(shapely.Point(c + f)) < trk.distance(shapely.Point(c)):
        f = -f
    hu, hv, zt = S["hu"], S["hv"], HOE_Z + 2.45
    out.append((_box(c, e, hu + 0.1, hv + 0.1, zt, zt + 0.18), PLAIN, "w_grey", "r_slate", False, False))
    out.append((_box(c + (hv - 0.05) * f, e, hu, 0.04, HOE_Z, zt), PLAIN, "w_glass", "r_light", False, False))
    for s in (-1, 1):
        out.append((_box(c + s * (hu - 0.05) * e + 0.25 * f, e, 0.04, hv - 0.3, HOE_Z, zt), PLAIN, "w_glass",
                    "r_light", False, False))
        for t in (-1, 1):
            out.append((_box(c + s * hu * e + t * hv * f, e, 0.06, 0.06, HOE_Z, zt), PLAIN, "w_grey", "r_light",
                        False, True))
    out.append((_box(c + 0.4 * f, e, hu - 0.5, 0.22, HOE_Z + 0.42, HOE_Z + 0.5), PLAIN, "w_wood", "wood", False,
                True))
    m = np.array(HOE_MACHINE) - [E0, N0]
    out.append((_box(m, e, 0.32, 0.22, HOE_Z, HOE_Z + 1.8), PLAIN, "w_crimson", "r_light", False, False))
    # station name board on two posts, parallel to the track
    p = np.array(w.interpolate(HOE_SIGN).coords[0])
    t = np.array(w.interpolate(HOE_SIGN + 0.5).coords[0]) - np.array(w.interpolate(HOE_SIGN - 0.5).coords[0])
    t /= np.hypot(*t)
    nl = np.array([-t[1], t[0]])
    c = p - 0.9 * nl
    for s in (-1, 1):
        out.append((_box(c + s * 0.75 * t, t, 0.05, 0.05, HOE_Z, HOE_Z + 2.0), PLAIN, "w_grey", "r_light", False, True))
    out.append((_box(c - 0.06 * nl, t, 1.0, 0.04, HOE_Z + 2.0, HOE_Z + 2.5), PLAIN, "w_signb", "r_light", False, True))
    # tunnel portals of the Oberdorfstrasse: a concrete headwall with the dark opening
    T = np.array(HOE_TUNNEL) - [E0, N0]
    for end, zr, ztop in HOE_PORTALS:
        q = T[end]
        t = T[1] - T[0] if end == 0 else T[-2] - T[-1]
        t /= np.hypot(*t)                       # into the tunnel
        nrm = np.array([-t[1], t[0]])
        out.append((_box(q + 0.35 * t, nrm, 3.8, 0.35, zr - 0.4, ztop), PLAIN, "w_conc", "r_light", False, False))
        out.append((_box(q - 0.04 * t, nrm, 2.6, 0.04, zr, zr + 4.3), PLAIN, "ink", "ink", False, True))
    return out


# ------------------------------------------------------------------ Zug, facades by table (render style 31)
# GRID: egid -> parameters of the parametric grid facade (render.grid_row): bay, win (window width), floor, sill,
# wh (window height), ground (glazed ground floor), band (slab band), mode (0 dark windows, 1 glass, 2 glass with
# closed panels, 3 a checker of panels), stagger, top (band under the roof edge), arch, and the ramps of piers,
# bands, glass and panels.
# Sources: photographs (Wikimedia Commons, architects' and owners' pages, espazium.ch), the SWISSIMAGE orthophoto.
GRID = {}


def _grid(egids, ramp, roof=None, **g):
    for e in egids:
        GRID[e] = g
        LANDMARK[e] = (31, ramp)
        if roof:
            ROOF_RAMP.append((e, roof, -1e9, 1e9))


# Johnson & Johnson, Gubelstrasse 34 (2016): warm white limestone grid, 1.9 m bays, dark blinds, stone piers in
# front of a glazed ground floor; the roofs under solar panels
_grid([190478868, 190478848], "w_cream", "r_solar", bay=1.9, win=1.3, floor=3.6, sill=0.35, wh=2.85, ground=5.0,
      band=0.3, top=0.7, mode=0)
# Park Tower (2014, 81 m): black anthracite grid, one deep near-square window per 2 m bay, light cyan glass with a
# random scatter of closed grey blinds; a tall dark glazed ground floor; extensive green roof
_grid([190695249], "w_dark", "r_sedum", bay=2.0, win=1.45, floor=3.2, sill=0.75, wh=1.85, ground=6.5, top=1.6,
      mode=2, glass="g_cyan", closed="w_mesh", closed_frac=0.3)
# Metalli (1987-91): warm sandstone with broad piers, window groups two storeys high in dark frames, slab band
# between them; the top storey set back in stone
_grid([322230, 321178], "w_cream", "r_light", bay=3.4, win=2.3, floor=6.6, sill=0.7, wh=5.4, ground=4.6, band=0.45,
      top=1.2, mode=0)
_grid([322306], "w_ochre", "r_sedum", bay=3.4, win=2.3, floor=6.6, sill=0.7, wh=5.4, ground=4.6, band=0.45, top=1.2,
      mode=0)
_grid([321181, 11527953], "w_cream", "r_light", bay=3.2, win=2.0, floor=3.4, sill=0.9, wh=1.9, ground=4.4,
      band=0.3, top=1.0, mode=0)
_grid([9033811], "w_stone", "r_white", bay=3.0, win=2.0, floor=3.5, sill=0.9, wh=2.0, ground=4.4, band=0.3,
      top=1.0, mode=1)
# Siemens area, OPUS 101-108 (2010-12): pale aqua panels, dark ribbon windows, green roofs
_grid([90001716, 190091499, 160002925, 160009597, 160007678, 160007658, 400002240, 90001745], "w_aqua", "r_sedum",
      bay=1.5, win=1.5, floor=3.7, sill=1.05, wh=1.75, ground=4.4, top=0.9, mode=0)
# B16 (1961): white ribbed metal, continuous ribbon windows; dark roof
_grid([190091498], "w_white", "r_slate", bay=1.2, win=1.2, floor=4.2, sill=1.1, wh=1.7, top=1.2, mode=0)
# B6, Zählerweg 3-9 (1950s, under conversion): yellow-buff brick in a concrete grid
_grid([190989130], "w_ochre", "r_light", bay=3.6, win=2.6, floor=3.9, sill=0.9, wh=2.3, band=0.45, band_ramp="w_conc",
      top=0.8, mode=0)
WALL_RAMP.update({190495088: "w_white", 9080828: "w_white", 190799429: "w_white", 190495288: "w_mesh"})
ROOF_RAMP.extend([(190495088, "r_light", -1e9, 1e9), (190495288, "r_solar", -1e9, 1e9)])
# Zug-Schleife, Feldpark 8-20 (Valerio Olgiati, 2022): a frame of through-coloured red concrete, projecting slab
# bands, floor-to-ceiling glazing with oxblood glass panels, a green roof inside the red parapet
_grid([190478814], "w_brick", "r_sedum", bay=3.0, win=2.45, floor=3.25, sill=0.05, wh=3.2, ground=4.0, band=0.45,
      top=1.0, mode=2, glass="g_oxblood", closed="w_brick", closed_frac=0.15)
# Untermüli, Untermüli 1/3 (1897-1902): cream render, red brick bands and window heads, paired tall windows,
# arched on the top floor; orange-red tiles
_grid([321630], "w_cream", "r_red", bay=2.7, win=1.5, floor=3.7, sill=0.9, wh=2.1, band=0.35, band_ramp="w_brick",
      top=0.5, arch=True, mode=0)
# Quadrolith and Neuhof II, Neuhofstrasse (2008-10): champagne-gold aluminium pilasters in two-storey lengths,
# staggered by half a bay, dark bronze glazing between, a recessed black ground floor; solar roofs
_grid([191397093, 191397094], "w_gold", "r_solar", bay=1.4, win=0.85, floor=7.4, sill=0.0, wh=7.4, ground=4.0,
      stagger=0.5, top=0.6, mode=1, glass="w_dark")
# Partners Group, Zugerstrasse 57 (2003): clear glass between round stainless columns, the top two storeys a
# blue-teal glass band, green roof
_grid([310281], "w_mesh", "r_sedum", bay=7.0, win=6.6, floor=3.6, sill=0.0, wh=3.6, band=0.25, top=7.2,
      top_ramp="w_petrol", top_glass=True, mode=1, glass="w_glass")
# Partners Group campus, Baar (2023): the Greenery's white slab edges over clear glass ribbons; the factories of
# orange-red hand-moulded brick, tall black steel windows, round-headed on the top storey, light precast sills
_grid([191957120], "w_white", "r_sedum", bay=1.5, win=1.5, floor=3.9, sill=0.0, wh=3.9, band=0.75, top=0.6, mode=1,
      glass="w_glass")
_grid([191957121, 191957122], "w_brick", "r_solar", bay=3.75, win=2.2, floor=4.7, sill=0.9, wh=3.3, band=0.3,
      band_ramp="w_cream", top=0.7, arch=True, mode=0)
# V-ZUG, Industriestrasse: Zephyr Ost (2022) white with tall narrow slots, grey slat screens round the top storey;
# Mistral (2014 refit) white fins over dark glass under a dark top band; the high-bay store (ZUGgate) a scatter of
# petrol and gold panels; the Zephyr hangar black timber slats (Ägeribad style) over a solar sawtooth roof
_grid([191910960], "w_white", "r_light", bay=1.6, win=0.5, floor=4.2, sill=0.4, wh=3.5, top=4.0, top_ramp="w_slat",
      mode=0)
_grid([191277030], "w_white", "r_solar", bay=0.9, win=0.6, floor=4.2, sill=0.0, wh=4.2, top=1.8, top_ramp="w_dark",
      mode=0)
_grid([191681994], "w_petrol", "r_solar", bay=3.2, win=3.2, floor=3.2, sill=0.0, wh=3.2, mode=3, glass="w_petrol",
      closed="w_gold")
LANDMARK[191847007] = (27, "w_dark")
ROOF_RAMP.extend([(191847007, "r_solar", -1e9, 1e9), (190882412, "r_light", -1e9, 1e9),
                  (192098183, "r_slate", -1e9, 1e9), (191775306, "r_red", -1e9, 1e9)])
WALL_RAMP.update({190882412: "w_grey", 192098183: "w_cream", 191775306: "w_cream", 191659151: "w_cream"})
# St. Oswald (1478-1558): buff sandstone, brown tiles; the tower's flared skirt green copper, its needle
# (rebuilt here: the survey's is one thin pyramid) dark grey with a gilt ball and cross, gilt clock faces
OSWALD = 191781397
LANDMARK[OSWALD] = (7, "w_cream")
ROOF_RAMP.extend([(OSWALD, "r_brown", -1e9, 457.0), (OSWALD, "r_copper", 457.0, 1e9)])
OSWALD_TOWER = dict(c=(2681695.95, 1224361.75), skirt=460.2, tip=484.5,
                    sq=[(2681692.2, 1224361.5), (2681696.1, 1224358.0), (2681699.7, 1224361.9), (2681695.8, 1224365.5)])
# survey triangles rebuilt as parts: (egid, lowest z of the triangles to drop)
DROP = [(OSWALD, 460.0)]


def _oswald_parts():
    T = OSWALD_TOWER
    c = (T["c"][0] - E0, T["c"][1] - N0)
    out = []
    a8 = math.atan2(T["sq"][1][1] - T["sq"][0][1], T["sq"][1][0] - T["sq"][0][0]) + math.pi / 8
    z0, zt = T["skirt"], T["tip"]
    R = lambda r: [(c[0] + r * math.cos(a8 + i * math.pi / 4), c[1] + r * math.sin(a8 + i * math.pi / 4)) for i in range(8)]
    rings = [(1.15, z0 - 0.05), (0.95, z0 + 1.2), (0.55, z0 + 9.0), (0.12, zt - 1.0)]
    faces = []
    for (r0, za), (r1, zb) in zip(rings, rings[1:]):
        A, B = R(r0), R(r1)
        faces += [(1, [(*A[i], za), (*A[(i + 1) % 8], za), (*B[(i + 1) % 8], zb), (*B[i], zb)]) for i in range(8)]
    faces += [(1, [(*R(0.12)[i], zt - 1.0), (*R(0.12)[(i + 1) % 8], zt - 1.0), (c[0], c[1], zt)]) for i in range(8)]
    out.append((faces, PLAIN, "r_slate", "r_slate", False, True))
    # gilt ball and cross
    ball = _prism(c, 0.32, 8, zt - 0.2, zt + 0.35, a8)
    cross = _box(c, (1.0, 1.0), 0.05, 0.05, zt + 0.35, zt + 2.0) + _box((c[0], c[1]), (1.0, -1.0), 0.45, 0.05, zt + 1.3, zt + 1.42)
    out.append((ball + cross, PLAIN, "w_gold", "w_gold", False, True))
    # clock faces on the south-west and south-east faces of the shaft
    Q = [(x - E0, y - N0) for x, y in T["sq"]]
    for i0, i1 in ((0, 1), (1, 2)):
        m = ((Q[i0][0] + Q[i1][0]) / 2, (Q[i0][1] + Q[i1][1]) / 2)
        e = (Q[i1][0] - Q[i0][0], Q[i1][1] - Q[i0][1])
        n = np.array([e[1], -e[0]]) / math.hypot(*e)
        out.append((_box((m[0] + 0.06 * n[0], m[1] + 0.06 * n[1]), e, 0.85, 0.06, 452.6, 454.3), PLAIN, "w_gold",
                    "w_gold", False, True))
    return out


# Metalli: the glass barrel vault over the mall street (1987-91) between the Baarerstrasse block and Metalli 2,
# 8 m wide, on dark steel ribs (SWISSIMAGE; photographs, Wikimedia Commons); the survey has a flat roof there
METALLI_VAULT = dict(a=(2681772.4, 1225297.0), b=(2681748.6, 1225137.0), w=8.0, z0=430.4, rise=2.4, rib=6.0)
# the pitched glass roof over the court of Metallstrasse 2-8
ROOF_RAMP.append((321181, "r_glass", 431.0, 436.5))


def _metalli_parts():
    V = METALLI_VAULT
    a = np.array(V["a"]) - [E0, N0]
    b = np.array(V["b"]) - [E0, N0]
    L = float(np.hypot(*(b - a)))
    u = (b - a) / L
    n = np.array([-u[1], u[0]])
    hw, z0, rise = 0.5 * V["w"], V["z0"], V["rise"]
    prof = [(-hw * math.cos(math.pi * k / 8), z0 + rise * math.sin(math.pi * k / 8)) for k in range(9)]

    def pt(s, j, dz=0.0, sc=1.0):
        x, z = prof[j]
        p = a + s * u + sc * x * n
        return (float(p[0]), float(p[1]), z + dz)
    glass = [(0, [pt(0, j), pt(0, j + 1), pt(L, j + 1), pt(L, j)]) for j in range(8)]
    ends = [(1, [pt(0, j) for j in range(9)]), (1, [pt(L, j) for j in reversed(range(9))])]
    ribs = []
    nr = int(L / V["rib"])
    for i in range(nr + 1):
        s = i * L / nr
        for j in range(8):
            ribs.append((0, [pt(s - 0.18, j, 0.04, 1.01), pt(s - 0.18, j + 1, 0.04, 1.01),
                             pt(s + 0.18, j + 1, 0.04, 1.01), pt(s + 0.18, j, 0.04, 1.01)]))
    return [(glass + ends, PLAIN, "w_glass", "r_glass", False, True), (ribs, PLAIN, "w_dark", "w_dark", False, True)]


# Partners Group campus, Baar: two glazed footbridges on dark steel Warren trusses, one storey up between the
# Greenery and the Entry Factory and between the Entry Factory and the Big Factory (SWISSIMAGE 2025)
PG_BRIDGES = [((2681584.0, 1226623.8), (2681608.6, 1226623.8), 3.6), ((2681654.0, 1226643.3), (2681677.5, 1226643.3), 3.4)]


def _pg_parts(ground_z):
    out = []
    for A, B, w in PG_BRIDGES:
        a = np.array(A) - [E0, N0]
        b = np.array(B) - [E0, N0]
        L = float(np.hypot(*(b - a)))
        u = (b - a) / L
        n = np.array([-u[1], u[0]])
        c = 0.5 * (a + b)
        zd = ground_z(*c) + 9.4
        h = 3.5
        out.append((_box(c, u, 0.5 * L, 0.5 * w, zd, zd + h), PLAIN, "w_glass", "w_dark", False, False))
        # truss: chords and diagonals on both long faces
        k = max(2, int(round(L / h)))
        for side in (-1, 1):
            off = (0.5 * w + 0.06) * side * n
            zz = [zd + 0.1, zd + h - 0.1]
            path = [(*(a + off + (L * i / k) * u), zz[i % 2]) for i in range(k + 1)]
            out.append((_tube(path, 0.09, 4), PLAIN, "w_dark", "w_dark", False, False))
            for z in zz:
                out.append((_tube([(*(a + off), z), (*(b + off), z)], 0.11, 4), PLAIN, "w_dark", "w_dark", False, False))
    return out


# Stierenmarkt, Chamerstrasse (SWISSIMAGE 2025): timber halls round the market square under weathered brown tiles;
# the two north halls under solar panels (from the orthophoto's panel mask)
STIERENMARKT = [191779401, 191779400, 191779407, 191779403, 191779408, 191779405, 191779406, 191779402, 191779399,
                192042978, 191779409, 190761889, 191777517]
ROOF_RAMP.extend([(e, "r_brown", -1e9, 1e9) for e in STIERENMARKT])


# ------------------------------------------------------------------ Zug, lakeside of the Artherstrasse
# survey buildings without an EGID that get one here, by plan centre (within 3 m): stand-in EGIDs from 900000000
NO_EGID = {900000186: (2680918.0, 1221040.0)}
# Bootshaus Artherstrasse 186 (KartaView 2017-22, SWISSIMAGE): a boathouse of horizontal larch boards under red-brown
# beaver-tail tiles, ridge at 120 deg; on the middle of the ridge a wine-red turret with white-framed arched
# windows (the arms of Zug on the road side) under a flared dark grey spire with a ball, 9.5 m over the road
LANDMARK[900000186] = (PLAIN, "w_larch")
ROOF_RAMP.append((900000186, "r_red", -1e9, 1e9))
# the survey's block (no EGID, all faces typed as roof) is rebuilt: walls to the eaves, the gable roof, the turret
A186 = dict(c=(2680917.68, 1221040.40), e=(6.32, -4.08), foot=[(2680912.63, 1221039.52), (2680916.39, 1221045.34),
            (2680922.71, 1221041.25), (2680918.95, 1221035.44)], z_ground=414.94, eaves=418.74, ridge=420.4,
            z0=419.7, cornice=421.4, skirt=421.9, waist=422.75, tip=424.6)
DROP.append((900000186, -1e9))
# Artherstrasse 204 (Einfamilienhaus, 1919-45, and its bathing and boat house): modelled only from open swisstopo
# data (SWISSIMAGE, swissBUILDINGS3D) and street-level photographs (KartaView 2020); white render and dark brown
# tiles; the boathouse timber. No other source was used and nothing about the owners or residents.
LANDMARK.update({319585: (1, "w_white"), 191779417: (6, "w_wood")})
ROOF_RAMP.extend([(319585, "r_brown", -1e9, 1e9), (191779417, "r_brown", -1e9, 1e9)])


def _sq(c, e, h):
    e = np.asarray(e, np.float64) / np.hypot(*e)
    f = np.array([-e[1], e[0]])
    return [tuple(np.asarray(c) + su * h * e + sv * h * f) for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1))]


def _band4(R0, z0, R1, z1, kind):
    return [(kind, [(*R0[i], z0), (*R0[(i + 1) % 4], z0), (*R1[(i + 1) % 4], z1), (*R1[i], z1)]) for i in range(4)]


def _a186_parts():
    T = A186
    c = (T["c"][0] - E0, T["c"][1] - N0)
    e = np.asarray(T["e"]) / np.hypot(*T["e"])
    f = np.array([-e[1], e[0]])
    F = [(x - E0, y - N0) for x, y in T["foot"]]
    zg, ze, zr = T["z_ground"], T["eaves"], T["ridge"]
    m01 = ((F[0][0] + F[1][0]) / 2, (F[0][1] + F[1][1]) / 2)
    m23 = ((F[2][0] + F[3][0]) / 2, (F[2][1] + F[3][1]) / 2)
    walls = [(1, [(*F[i], zg), (*F[(i + 1) % 4], zg), (*F[(i + 1) % 4], ze), (*F[i], ze)]) for i in range(4)]
    walls += [(1, [(*F[0], ze), (*F[1], ze), (*m01, zr)]), (1, [(*F[2], ze), (*F[3], ze), (*m23, zr)])]
    roof = [(0, [(*F[1], ze), (*F[2], ze), (*m23, zr), (*m01, zr)]), (0, [(*F[3], ze), (*F[0], ze), (*m01, zr), (*m23, zr)])]
    out = [(walls + roof, PLAIN, "w_larch", "r_red", False, False)]
    out.append((_box(c, e, 0.6, 0.6, T["z0"], T["cornice"]), PLAIN, "w_crimson", "r_slate", False, False))
    # white arched windows on the lake side and the west end
    for d, ax in ((-f, e), (-e, f)):
        p = np.asarray(c) + 0.62 * d
        out.append((_box(p, ax, 0.2, 0.03, 420.5, 421.15), PLAIN, "w_white", "w_white", False, True))
    spire = (_band4(_sq(c, e, 0.82), T["cornice"] - 0.05, _sq(c, e, 0.42), T["skirt"], 0)
             + _band4(_sq(c, e, 0.42), T["skirt"], _sq(c, e, 0.24), T["waist"], 1)
             + [(1, [(*a, T["waist"]), (*b, T["waist"]), (c[0], c[1], T["tip"])])
                for a, b in zip(_sq(c, e, 0.24), _sq(c, e, 0.24)[1:] + _sq(c, e, 0.24)[:1])]
             + _prism(c, 0.09, 6, T["tip"] - 0.05, T["tip"] + 0.15))
    out.append((spire, PLAIN, "r_slate", "r_slate", False, False))
    return out


# ------------------------------------------------------------------ Zug, Strandbad and Bootshafen
# Strandbad Zug (reopened 9 May 2026): an arc of two timber buildings, changing rooms (B1, north) and restaurant (B2,
# south), blond larch with silver-grey boards and slat screens under a flat solar roof; the gravel shore in front is
# now a sandy bay between boulder groynes (photographs, Stadt Zug 2026)
LANDMARK.update({192118596: (27, "w_larch"), 192118597: (27, "w_larch")})
ROOF_RAMP.extend([(192118596, "r_solar", -1e9, 1e9), (192118597, "r_solar", -1e9, 1e9)])
SB_SHORE = (2680654.0, 1225421.0)      # a point in the survey's gravel shore polygon
SB_WATER = (2680644.0, 1225329.0)      # a point in the lake
SB_ROCK = (2680663.0, 1225352.0)       # a point in the survey's boulder polygon
SB_BOX = (2680625.0, 1225295.0, 2680725.0, 1225445.0)


def _strandbad_ground(find):
    shore, lake = find(SB_SHORE), find(SB_WATER)
    if shore is None or lake is None:
        return []
    box = shapely.box(*SB_BOX)
    sand = shore.intersection(lake.buffer(24.0)).intersection(box)
    rock = find(SB_ROCK)
    if rock is not None:
        sand = sand.union(rock.intersection(box).difference(lake.buffer(2.5)))
    return [(sand, SAND, 0.0)]


# Bootshafen Zug (332 berths; SWISSIMAGE): three floating jetties and the inner side of the breakwater at 127 deg,
# from the survey's jetty structures, and the quay along the shore; sailing yachts of 7-12 m, about two in three
# berths taken, white hulls, many under blue covers, silver masts; a few motor boats and dinghies by the quay
HAFEN_LINES = [((2680837.4, 1225137.2), (2680966.9, 1225039.6), (-1, 1), 2.0),
               ((2680820.2, 1225103.9), (2680958.1, 1224999.9), (-1, 1), 2.0),
               ((2680803.5, 1225071.4), (2680948.3, 1224962.3), (-1, 1), 2.0),
               ((2680805.0, 1225021.0), (2680932.0, 1224926.0), (1,), 3.0),
               ((2680882.5, 1225147.5), (2680955.0, 1225097.5), (-1,), 1.0)]
HAFEN_WL = 413.6


def _boat(c, d, L, wl, rng, sail=True, cover=False):
    """A moored boat centred at plan point c (local), bow along unit vector d, length L."""
    d = np.asarray(d, np.float64)
    q = np.array([-d[1], d[0]])
    B = 0.34 * L
    P = lambda x, y: tuple(np.asarray(c) + x * L * d + y * B * q)
    hull = [P(-0.5, -0.42), P(-0.1, -0.5), P(0.2, -0.45), P(0.5, 0.0), P(0.2, 0.45), P(-0.1, 0.5), P(-0.5, 0.42)]
    zd = wl + 0.55 + 0.03 * L
    n = len(hull)
    faces = [(1, [(*hull[i], wl), (*hull[(i + 1) % n], wl), (*hull[(i + 1) % n], zd), (*hull[i], zd)]) for i in range(n)]
    out = [(faces + [(0, [(*p, zd) for p in hull])], PLAIN, "w_white", "p_blue" if cover else "r_white", False, False)]
    if not cover:
        cab = P(-0.08, 0.0)
        out.append((_box(cab, d, 0.2 * L, 0.27 * B, zd, zd + (0.5 if sail else 0.8)), PLAIN, "w_white", "r_white",
                    False, False))
    if sail:
        out.append((_prism(P(0.12, 0.0), 0.06, 4, zd, zd + 1.25 * L + rng.uniform(-0.5, 0.5)), PLAIN, "w_mesh",
                    "w_mesh", False, True))
    return out


def _hafen_parts():
    rng = np.random.default_rng(332)
    out = []
    for (A, B, sides, gap) in HAFEN_LINES:
        a = np.array(A) - [E0, N0]
        b = np.array(B) - [E0, N0]
        L = float(np.hypot(*(b - a)))
        u = (b - a) / L
        n = np.array([-u[1], u[0]])
        quay = sides == (-1,) and gap < 1.5
        pitch = 3.0 if quay else 3.6
        for sd in sides:
            s = 8.0 if not quay else 2.0
            while s < L - 2.0:
                if rng.random() < (0.55 if quay else 0.68):
                    bl = rng.uniform(5.0, 7.0) if quay else rng.uniform(7.0, 11.5)
                    c = a + s * u + sd * (gap + 0.5 * bl) * n
                    sail = rng.random() < (0.3 if quay else 0.8)
                    out += _boat(c, -sd * n, bl, HAFEN_WL, rng, sail, cover=rng.random() < 0.25)
                s += pitch
    return out


# Papieri, Cham (paper mill 1657-2015, converted 2020-26; Areal brochure 2026, Chamapedia, SWISSIMAGE): the paper
# machine halls of 1913 (PM1-4) with white panels between buttresses and planted roofs; Haus A, a 166 m slab of
# light grey precast elements under solar panels; the Kesselhaus, a concrete frame with large steel windows;
# the towers L (white cast stone), K (light grey) and I (petrol panels, staggered); the silo (sand-lime brick)
NO_EGID[900000301] = (2677332.0, 1226651.0)
_grid([191961439], "w_white", "r_sedum", bay=4.8, win=2.8, floor=3.3, sill=0.6, wh=2.2, top=1.2, mode=0)
_grid([191961791], "w_grey", "r_solar", bay=2.7, win=1.6, floor=3.0, sill=0.9, wh=1.8, ground=4.0, top=0.6, mode=0)
_grid([191968366], "w_conc", "r_light", bay=4.2, win=3.0, floor=4.6, sill=0.9, wh=3.2, band=0.5, top=1.0, mode=0)
_grid([191961411], "w_white", "r_light", bay=2.4, win=1.5, floor=3.05, sill=0.5, wh=2.2, ground=4.2, band=0.25,
      mode=1, glass="w_glass")
_grid([191974068], "w_grey", "r_light", bay=2.6, win=1.7, floor=3.05, sill=0.6, wh=2.1, ground=4.0, band=0.3,
      mode=0)
_grid([191974065], "w_petrol", "r_sedum", bay=1.8, win=1.2, floor=3.05, sill=0.8, wh=1.8, ground=4.0, stagger=0.5,
      mode=1, glass="w_glass")
_grid([900000301], "w_white", "r_light", bay=3.0, win=1.4, floor=3.2, sill=0.9, wh=1.9, top=0.8, mode=0)
ROOF_RAMP.extend([(191911920, "r_red", -1e9, 1e9), (502217517, "r_sedum", -1e9, 1e9),
                  (502217304, "r_red", -1e9, 1e9)])


# ------------------------------------------------------------------ Sportanlage Röhrliberg, Cham
# 400 m oval, 4 red lanes round bends on these centres (inner radius 39.9 m, colour profiles across both
# straights on SWISSIMAGE); the west straight is a 6-lane sprint straight that runs on 38 m past the north
# bend; beige D-zones; north D: a 4 m javelin runway across the bend and two grey shot-put areas with white
# circle pads; inside the east straight a 2-lane long-jump strip with a covered pit at each end. Pitch,
# strip and the red all-weather court from OpenStreetMap (ODbL). The hall to the east (190616187) carries the
# traffic-training course on its lower roof (asphalt, 429.2-429.9 m) beside a green roof at 433.6 m.
ROEHRLI = dict(s=(2676937.0, 1226253.9), n=(2676913.2, 1226324.4), r0=39.9, lanes=4, lane=1.22,
               sprint=(-16.0, 112.0, 6))
ROEHRLI_PITCH = [(2676938.5, 1226346.2), (2676875.3, 1226324.5), (2676908.4, 1226229.9), (2676971.3, 1226251.1)]
ROEHRLI_COURT = [(2676955.4, 1226423.8), (2676932.2, 1226377.3), (2676908.8, 1226388.9), (2676932.0, 1226435.4)]
ROEHRLI_JUMP = [(2676949.9, 1226332.6), (2676947.6, 1226331.8), (2676969.0, 1226268.6), (2676971.4, 1226269.4)]
ROEHRLI_PITS = [(2676947.1, 1226336.9), (2676971.5, 1226264.4)]
ROEHRLI_JAVELIN = ((2676900.2, 1226376.0), (2676910.3, 1226341.3), 4.0)
ROEHRLI_SHOT = [[(2676926.1, 1226360.8), (2676930.8, 1226347.1), (2676914.0, 1226341.3), (2676909.3, 1226355.0)],
                [(2676883.0, 1226348.5), (2676902.5, 1226355.2), (2676908.0, 1226339.4), (2676888.5, 1226332.6)]]
ROEHRLI_PADS = [[(2676929.9, 1226359.2), (2676932.9, 1226350.2), (2676930.0, 1226349.2), (2676927.0, 1226358.3)],
                [(2676884.4, 1226335.0), (2676881.2, 1226344.6), (2676884.1, 1226345.6), (2676887.4, 1226336.0)]]
ROEHRLI_CIRCLES = [(2676929.9, 1226354.3), (2676884.3, 1226340.4)]
RLANE = 111         # lane lines on red tartan
ROOF_RAMP += [(190616187, "asphalt", -1e9, 431.0), (190616187, "r_sedum", 431.0, 1e9)]


def _roehrli_ground():
    T = ROEHRLI
    cs, cn = np.array(T["s"]), np.array(T["n"])
    u = (cn - cs) / np.hypot(*(cn - cs))
    w = np.array([u[1], -u[0]])            # east
    axis = shapely.LineString([cs, cn])
    r0, lane = T["r0"], T["lane"]
    r1 = r0 + T["lanes"] * lane + 0.1
    inner = axis.buffer(r0, quad_segs=32)
    lo, hi, ns = T["sprint"]
    rs = r0 + ns * lane + 0.1

    def band(d0, d1):
        return shapely.Polygon([cs + lo * u - d0 * w, cs + hi * u - d0 * w, cs + hi * u - d1 * w, cs + lo * u - d1 * w])

    ring = axis.buffer(r1, quad_segs=32).difference(inner).union(band(r0, rs).difference(inner))
    pitch = shapely.Polygon(ROEHRLI_PITCH)
    C, L, W, hl, hw = _frame(pitch)
    out = [(inner.difference(pitch), SAND, 0.0)]
    out += [(shapely.Polygon(p), 1, 0.0) for p in ROEHRLI_SHOT]
    out += [(shapely.Point(p).buffer(1.1, quad_segs=12), 1, 0.0) for p in ROEHRLI_CIRCLES]
    d = np.array(ROEHRLI_JUMP[2]) - np.array(ROEHRLI_JUMP[1])
    d /= np.hypot(*d)
    for c in ROEHRLI_PITS:
        out.append((_place(shapely.box(-4.0, -1.6, 4.0, 1.6), np.array(c), d, np.array([-d[1], d[0]])), 1, 0.0))
    a, b, wd = ROEHRLI_JAVELIN
    jav = shapely.LineString([a, b]).buffer(wd / 2, cap_style="flat").union(shapely.Point(b).buffer(wd / 2))
    out.append((shapely.union_all([ring, jav, shapely.Polygon(ROEHRLI_JUMP)]), COURT, 0.0))
    out.append((shapely.Polygon(ROEHRLI_COURT), COURT, 0.0))
    out.append((pitch.intersection(inner), PITCH, math.atan2(L[1], L[0]) + math.pi / 2))
    out.append((_place(pitch_lines(min(hl - 1.5, 52.5), min(hw - 1.5, 34.0)), C, L, W), WHITE, 0.0))
    out += [(shapely.Polygon(p), WHITE, 0.0) for p in ROEHRLI_PADS]
    lines = [axis.buffer(r0 + k * lane, quad_segs=32).exterior.buffer(0.2) for k in range(1, T["lanes"])]
    lines += [band(r0 + k * lane - 0.2, r0 + k * lane + 0.2) for k in range(1, ns)]
    out.append((shapely.union_all(lines).intersection(ring), RLANE, 0.0))
    out.append((inner.exterior.buffer(0.25).intersection(ring.buffer(0.3)), WHITE, 0.0))
    return out


# ------------------------------------------------------------------ Golfpark Holzhäusern, Risch (golf.py)
# The tee building of the driving range (Steiner & Partner, 2018; photograph Migros Golf): two storeys of larch
# boards and glass between slim larch posts, a grey slab edge between them, a thin flat roof with a copper fascia
# over a green roof with skylights and a few solar panels (SWISSIMAGE); the tee bays face the range to the east.
_grid([192083025], "w_larch", "r_sedum", bay=3.2, win=1.4, floor=3.0, sill=0.0, wh=2.6, ground=0.0, band=0.4,
      band_ramp="w_conc", top=0.35, top_ramp="w_brick", mode=0)
# The restaurant (316655) is rebuilt in golf.py. The Clubhaus beside it (502205325), an old Zug house: white
# render, white folded shutters, a dark brown half-hipped roof with a pent roof across the gable (rendering
# Swiss Interactive; SWISSIMAGE).
DROP.append((316655, -1e9))
LANDMARK[502205325] = (13, "w_white")
ROOF_RAMP.append((502205325, "r_brown", -1e9, 1e9))


# the Siemens boiler-house chimney (survey: Hochkamin, 51 m): white concrete with a dark band at the top
CHIMNEYS = [((2681508.55, 1225768.95), 1.45, 468.8, 2.4, "w_dark")]


def _chimney_parts():
    return [(_prism((E - E0, N - N0), r, 12, zt - h, zt + 0.05), PLAIN, ramp, ramp, False, False)
            for (E, N), r, zt, h, ramp in CHIMNEYS]


def ground(lpoly, lcls):
    """Land-cover polygons to draw over the survey's (LV95); lcls are the survey classes of lpoly."""
    tree = shapely.STRtree(lpoly)

    def find(pt):
        hit = tree.query(shapely.Point(pt), predicate="within")
        return lpoly[int(hit[0])] if len(hit) else None

    return (_herti(find) + _montana() + _aegeri_ground() + _bf_ground() + _hoerndli_ground()
            + _strandbad_ground(find) + _roehrli_ground() + golf.ground(lpoly, lcls) + galleries.ground())


def parts(ground_z):
    out = []
    for c, H, toward in HERTI_MASTS:
        out += _mast(ground_z, c, H, toward)
    out += _aegeri_parts(ground_z)
    out += _kat_parts()
    out += _duck(ground_z) + _torte(ground_z)
    out += galleries.parts(ground_z)
    out += _hoerndli_parts(ground_z)
    out += _oswald_parts() + _chimney_parts() + _metalli_parts() + _pg_parts(ground_z)
    out += _a186_parts() + _hafen_parts()
    out += golf.parts(ground_z, _box)
    return out
