"""Merge swissBUILDINGS3D sheets, clip to the canton, join the federal building
register (GWR) and sample roof colours from SWISSIMAGE.

Output: WORK/bldg.npz
"""
import csv
import json

import numpy as np
import shapely

from common import E0, N0, RAW, WORK, canton_lv95

ARTS = ["", "Gebaeude Einzelhaus", "Hochhaus", "Flugdach", "Offenes Gebaeude", "Lagertank", "Kuehlturm",
        "Kapelle", "Sakraler Turm", "Sakrales Gebaeude", "Turm", "Historische Baute", "Mauer gross",
        "Mauer gross gedeckt", "Kreuzgang", "Unterirdisches Gebaeude", "Bahnhofgebaeude", "Tribuene",
        "Verbindungsbruecke", "Lagertank", "Glashaus", "Fliegendes Dach", "Gebaeude", "Real", "Restrukturiert"]


def load_gwr():
    out = {}
    with open(RAW / "gwr" / "gebaeude_batiment_edificio.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            try:
                egid = int(row["EGID"])
            except ValueError:
                continue

            def num(k):
                try:
                    return int(float(row[k]))
                except (ValueError, KeyError):
                    return 0
            out[egid] = dict(gkat=num("GKAT"), gklas=num("GKLAS"), gbauj=num("GBAUJ"), gbaup=num("GBAUP"),
                             gastw=num("GASTW"), name=row.get("GBEZ", ""), gstat=num("GSTAT"))
    return out


def main():
    canton = canton_lv95()
    gwr = load_gwr()
    V, T, TB, TK, TS = [], [], [], [], []
    blds = []
    seen = set()
    nv = 0
    ns = 0
    for f in sorted((WORK / "buildings").glob("*.npz")):
        d = np.load(f)
        bl = json.loads(str(d["bld"]))
        verts, tris, tb, tk, ts = d["verts"], d["tris"], d["tri_b"], d["tri_k"], d["tri_s"]
        # building centroid from its vertices
        vb = tb[np.repeat(np.arange(len(tris)), 3)] if False else None
        cen = np.zeros((len(bl), 3))
        cnt = np.zeros(len(bl))
        tv = verts[tris].mean(1)
        np.add.at(cen, tb, tv)
        np.add.at(cnt, tb, 1)
        cen /= np.maximum(cnt, 1)[:, None]
        inside = shapely.contains_xy(canton, cen[:, 0] + E0, cen[:, 1] + N0)
        keep_b = np.array([inside[i] and cnt[i] > 0 and bl[i]["id"] not in seen for i in range(len(bl))])
        for i in np.nonzero(keep_b)[0]:
            seen.add(bl[i]["id"])
        remap = -np.ones(len(bl), np.int64)
        remap[keep_b] = np.arange(keep_b.sum()) + len(blds)
        tmask = keep_b[tb]
        used_v = np.unique(tris[tmask])
        vmap = -np.ones(len(verts), np.int64)
        vmap[used_v] = np.arange(len(used_v)) + nv
        V.append(verts[used_v])
        T.append(vmap[tris[tmask]])
        TB.append(remap[tb[tmask]])
        TK.append(tk[tmask])
        su, sinv = np.unique(ts[tmask], return_inverse=True)
        TS.append(sinv + ns)
        ns += len(su)
        nv += len(used_v)
        for i in np.nonzero(keep_b)[0]:
            b = bl[i]
            g = gwr.get(b["egid"], {})
            blds.append(dict(egid=b["egid"], art=b["art"], roofart=b["roofart"], h=b["h"], gz=b["gz"],
                             gkat=g.get("gkat", 0), gklas=g.get("gklas", 0), gbauj=g.get("gbauj", 0),
                             gbaup=g.get("gbaup", 0), gastw=g.get("gastw", 0), name=g.get("name", "")))
        print(f.name, keep_b.sum(), "of", len(bl), flush=True)
    verts = np.concatenate(V).astype(np.float32)
    tris = np.concatenate(T).astype(np.int32)
    tri_b = np.concatenate(TB).astype(np.int32)
    tri_k = np.concatenate(TK).astype(np.uint8)
    tri_s = np.concatenate(TS).astype(np.int32)
    # triangle normals (unit, a, b, h)
    p = verts[tris].astype(np.float64)
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    ln = np.linalg.norm(n, axis=1)
    n /= np.maximum(ln, 1e-12)[:, None]
    # orient: roofs up, walls outward is unknown -> keep, we shade with |n| for walls facing camera
    flip = (tri_k == 0) & (n[:, 2] < 0)
    n[flip] *= -1
    good = ln > 1e-6
    tris, tri_b, tri_k, tri_s, n = tris[good], tri_b[good], tri_k[good], tri_s[good], n[good]
    # building bounding boxes and base heights
    nb = len(blds)
    bmin = np.full((nb, 3), np.inf)
    bmax = np.full((nb, 3), -np.inf)
    tv = verts[tris]
    np.minimum.at(bmin, tri_b, tv.min(1))
    np.maximum.at(bmax, tri_b, tv.max(1))
    egid_known = sum(1 for b in blds if b["egid"])
    gwr_hit = sum(1 for b in blds if b["gklas"])
    print("buildings", nb, "with EGID", egid_known, "GWR joined", gwr_hit, "triangles", len(tris))
    np.savez_compressed(WORK / "bldg.npz", verts=verts, tris=tris, tri_b=tri_b, tri_k=tri_k, tri_s=tri_s,
                        tri_n=n.astype(np.float32), bmin=bmin.astype(np.float32), bmax=bmax.astype(np.float32),
                        info=json.dumps(blds))


if __name__ == "__main__":
    main()
