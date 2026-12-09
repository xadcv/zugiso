"""Places drawn over the survey from the SWISSIMAGE orthophoto, swissSURFACE3D, the cadastral survey and photographs
(Wikimedia Commons): the Herti sports grounds, Institut Montana, the Ägeribad, the Feldhof estate, the
Katastrophenbucht and the Reformierte Kirche ("English church"); and a rubber duck and a Zuger Kirschtorte.

ground(lpoly)     land-cover polygons drawn over the survey: [(geometry in LV95, ground class, stripe angle)]
parts(ground_z)   hand-modelled parts: [(faces, facade style, wall ramp, roof ramp, mesh, noink)], faces as in
                  render.World.add_part (kind 0 roof, 1 wall; polygons in local a, b and absolute z)
LANDMARK, WALL_RAMP, ROOF_RAMP, FASCIA   colour and facade overrides by EGID
"""
import math

import numpy as np
import shapely
from shapely import affinity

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


def ground(lpoly):
    """Land-cover polygons to draw over the survey's (LV95)."""
    tree = shapely.STRtree(lpoly)

    def find(pt):
        hit = tree.query(shapely.Point(pt), predicate="within")
        return lpoly[int(hit[0])] if len(hit) else None

    return _herti(find) + _montana() + _aegeri_ground() + _bf_ground()


def parts(ground_z):
    out = []
    for c, H, toward in HERTI_MASTS:
        out += _mast(ground_z, c, H, toward)
    out += _aegeri_parts(ground_z)
    out += _kat_parts()
    out += _duck(ground_z) + _torte(ground_z)
    return out
