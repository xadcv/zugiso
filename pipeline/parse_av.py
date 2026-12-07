"""Parse the Canton of Zug cadastral survey (AV, DM.01-AV-CH, INTERLIS 1 ITF).

Reads Bodenbedeckung (land cover AREA topology) and Einzelobjekte (walls, jetties,
fountains, tracks, bridges, single trees ...) for the eleven municipalities and
writes WORK/av.pkl with shapely geometries in LV95.
"""
import math
import pickle
import zipfile
from collections import defaultdict

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import polygonize

from common import RAW, WORK

BB_ART = ["Gebaeude", "Strasse_Weg", "Trottoir", "Verkehrsinsel", "Bahn", "Flugplatz", "Wasserbecken",
          "uebrige_befestigte", "Acker_Wiese_Weide", "Reben", "uebrige_Intensivkultur", "Gartenanlage",
          "Hoch_Flachmoor", "uebrige_humusierte", "stehendes", "fliessendes", "Schilfguertel",
          "geschlossener_Wald", "Wytweide_dicht", "Wytweide_offen", "uebrige_bestockte", "Fels",
          "Gletscher_Firn", "Geroell_Sand", "Abbau_Deponie", "uebrige_vegetationslose"]
EO_ART = ["Mauer", "unterirdisches_Gebaeude", "uebriger_Gebaeudeteil", "eingedoltes_oeffentliches_Gewaesser",
          "wichtige_Treppe", "Tunnel_Unterfuehrung_Galerie", "Bruecke_Passerelle", "Bahnsteig", "Brunnen",
          "Reservoir", "Pfeiler", "Unterstand", "Silo_Turm_Gasometer", "Hochkamin", "Denkmal", "Mast_Antenne",
          "Aussichtsturm", "Uferverbauung", "Schwelle", "Lawinenverbauung", "massiver_Sockel",
          "Ruine_archaeologisches_Objekt", "Landungssteg", "einzelner_Fels", "schmale_bestockte_Flaeche",
          "Rinnsal", "schmaler_Weg", "Hochspannungsfreileitung", "Druckleitung", "Bahngeleise", "Luftseilbahn",
          "Gondelbahn_Sesselbahn", "Materialseilbahn", "Skilift", "Faehre", "Grotte_Hoehleneingang", "Achse",
          "wichtiger_Einzelbaum", "Bildstock_Kruzifix", "Quelle", "Bezugspunkt", "weitere"]


def arc(p0, p1, p2, step=0.5):
    """Points on the circular arc p0 -> p1 (mid) -> p2, excluding p0."""
    ax, ay = p0
    bx, by = p1
    cx, cy = p2
    d = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(d) < 1e-9:
        return [p1, p2]
    ux = ((ax * ax + ay * ay) * (by - cy) + (bx * bx + by * by) * (cy - ay) + (cx * cx + cy * cy) * (ay - by)) / d
    uy = ((ax * ax + ay * ay) * (cx - bx) + (bx * bx + by * by) * (ax - cx) + (cx * cx + cy * cy) * (bx - ax)) / d
    r = math.hypot(ax - ux, ay - uy)
    t0 = math.atan2(ay - uy, ax - ux)
    t1 = math.atan2(by - uy, bx - ux)
    t2 = math.atan2(cy - uy, cx - ux)

    def norm(t):
        return (t - t0) % (2 * math.pi)
    ccw = norm(t1) < norm(t2)
    sweep = norm(t2) if ccw else -((t0 - t2) % (2 * math.pi))
    n = max(2, int(abs(sweep) * r / step))
    out = [(ux + r * math.cos(t0 + sweep * i / n), uy + r * math.sin(t0 + sweep * i / n)) for i in range(1, n)]
    return out + [p2]


def read_itf(lines):
    """Yield (topic, table, header_tokens, geometry_points_or_None)."""
    topic = table = None
    cur = None
    pts = None
    for raw in lines:
        line = raw.rstrip("\r\n")
        tag = line[:4]
        if tag == "TOPI":
            topic = line[5:].strip()
        elif tag == "TABL":
            if cur is not None:
                yield topic, table, cur, pts
                cur = None
            table = line[5:].strip()
        elif tag == "OBJE":
            if cur is not None:
                yield topic, table, cur, pts
            cur = line.split()[1:]
            pts = None
        elif tag in ("STPT", "LIPT", "ARCP"):
            t = line.split()
            p = (float(t[1]), float(t[2]))
            if tag == "STPT":
                pts = [p]
            elif tag == "LIPT":
                if pts and pts[-1][0] == "ARC":
                    mid = pts.pop()[1]
                    pts.extend(arc(pts[-1], mid, p))
                else:
                    pts.append(p)
            else:
                pts.append(("ARC", p))
        elif tag in ("ELIN",):
            pass
        elif tag in ("ETAB", "ETOP", "EMOD", "ENDE"):
            if cur is not None:
                yield topic, table, cur, pts
                cur = None
    if cur is not None:
        yield topic, table, cur, pts


def parse_file(fh):
    lines = (l.decode("latin-1") for l in fh)
    bb_lines, bb_labels = [], []
    eo_obj = {}
    fe_owner = {}
    fe_lines = defaultdict(list)
    le, pe = [], []
    for topic, table, tok, pts in read_itf(lines):
        if topic == "Bodenbedeckung":
            if table == "BoFlaeche_Geometrie" and pts:
                bb_lines.append(LineString(pts))
            elif table == "BoFlaeche":
                bb_labels.append((float(tok[2]), float(tok[3]), int(tok[5])))
        elif topic == "Einzelobjekte":
            if table == "Einzelobjekt":
                eo_obj[tok[0]] = int(tok[3])
            elif table == "Flaechenelement":
                fe_owner[tok[0]] = tok[1]
            elif table == "Flaechenelement_Geometrie" and pts:
                fe_lines[tok[1]].append(pts)
            elif table == "Linienelement" and pts:
                le.append((tok[1], pts))
            elif table == "Punktelement":
                pe.append((tok[1], float(tok[2]), float(tok[3])))
    # land cover polygons
    polys = list(polygonize(shapely.node(shapely.MultiLineString(bb_lines)).geoms))
    tree = shapely.STRtree(polys)
    pts = shapely.points([(x, y) for x, y, _ in bb_labels])
    hit_p, hit_poly = tree.query(pts, predicate="within")
    land = {}
    for ip, ipoly in zip(hit_p, hit_poly):
        land[ipoly] = bb_labels[ip][2]
    landcover = [(art, polys[i]) for i, art in land.items()]
    # einzelobjekte
    eo = []
    for fid, rings in fe_lines.items():
        owner = fe_owner.get(fid)
        art = eo_obj.get(owner, -1)
        ls = [LineString(r) for r in rings if len(r) >= 2]
        geoms = list(polygonize(shapely.node(shapely.MultiLineString(ls)).geoms)) if ls else []
        for g in geoms:
            eo.append((art, "area", g))
    for owner, p in le:
        if len(p) >= 2:
            eo.append((eo_obj.get(owner, -1), "line", LineString(p)))
    for owner, x, y in pe:
        eo.append((eo_obj.get(owner, -1), "point", Point(x, y)))
    return landcover, eo


def main():
    z = zipfile.ZipFile(RAW / "av" / "av_ZG_lv95.zip")
    allland, alleo = [], []
    for name in sorted(z.namelist()):
        if not name.endswith(".itf"):
            continue
        with z.open(name) as fh:
            land, eo = parse_file(fh)
        print(name, len(land), "land cover areas", len(eo), "single objects", flush=True)
        allland += land
        alleo += eo
    arts = np.bincount([a for a, _ in allland], minlength=len(BB_ART))
    for i, c in enumerate(arts):
        area = sum(p.area for a, p in allland if a == i) / 1e6
        print(f"{BB_ART[i]:28s} {c:7d} {area:8.2f} km2")
    eoc = defaultdict(int)
    for a, k, g in alleo:
        eoc[(EO_ART[a] if a >= 0 else '?', k)] += 1
    for k, v in sorted(eoc.items(), key=lambda kv: -kv[1]):
        print(k, v)
    with open(WORK / "av.pkl", "wb") as f:
        pickle.dump({"land": [(a, shapely.to_wkb(p)) for a, p in allland],
                     "eo": [(a, k, shapely.to_wkb(g)) for a, k, g in alleo]}, f)


if __name__ == "__main__":
    main()
