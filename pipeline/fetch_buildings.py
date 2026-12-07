"""Download swissBUILDINGS3D 3.0 CityGML sheets over Canton Zug and reduce them to
triangle meshes with roof / wall / ground semantics.

Output: WORK/buildings/<sheet>.npz
"""
import io
import json
import sys
import urllib.request
import zipfile
from multiprocessing import Pool

import mapbox_earcut as earcut
import numpy as np
from lxml import etree

from common import E0, N0, RAW, WORK

NS = {
    "bldg": "http://www.opengis.net/citygml/building/2.0",
    "gml": "http://www.opengis.net/gml",
    "gen": "http://www.opengis.net/citygml/generics/2.0",
    "core": "http://www.opengis.net/citygml/2.0",
}
B = "{%s}" % NS["bldg"]
G = "{%s}" % NS["gml"]
GEN = "{%s}" % NS["gen"]
KIND = {B + "RoofSurface": 0, B + "WallSurface": 1, B + "GroundSurface": 2}
OUT = WORK / "buildings"
OUT.mkdir(parents=True, exist_ok=True)


def triangulate(ring_list):
    """ring_list: list of (k,3) arrays (exterior first). Returns verts, tris."""
    ext = ring_list[0]
    # Newell normal
    n = np.zeros(3)
    for i in range(len(ext)):
        p, q = ext[i], ext[(i + 1) % len(ext)]
        n[0] += (p[1] - q[1]) * (p[2] + q[2])
        n[1] += (p[2] - q[2]) * (p[0] + q[0])
        n[2] += (p[0] - q[0]) * (p[1] + q[1])
    ax = int(np.argmax(np.abs(n)))
    keep = [i for i in range(3) if i != ax]
    verts = np.concatenate(ring_list)
    ends = np.cumsum([len(r) for r in ring_list]).astype(np.uint32)
    pts2 = verts[:, keep].astype(np.float64)
    try:
        idx = earcut.triangulate_float64(pts2, ends)
    except Exception:
        return None, None, n
    if len(idx) == 0:
        return None, None, n
    return verts, idx.reshape(-1, 3), n


def gen_attrs(el):
    out = {}
    for child in el:
        tag = child.tag
        if tag.startswith(GEN) and tag.endswith("Attribute"):
            v = child.find(GEN + "value")
            if v is not None:
                out[child.get("name")] = v.text
    return out


def rings_of(poly):
    rings = []
    for r in poly.iter(G + "LinearRing"):
        pl = r.find(G + "posList")
        if pl is None or not pl.text:
            continue
        a = np.array(pl.text.split(), dtype=np.float64).reshape(-1, 3)
        if len(a) > 1 and np.allclose(a[0], a[-1]):
            a = a[:-1]
        if len(a) >= 3:
            a[:, 0] -= E0
            a[:, 1] -= N0
            rings.append(a)
    return rings


def parse(stream):
    V, T, TB, TK, TS = [], [], [], [], []
    bld = []
    nv = 0
    nsurf = 0
    for _, el in etree.iterparse(stream, events=("end",), tag=B + "Building", huge_tree=True):
        attrs = gen_attrs(el)
        mh = el.find(B + "measuredHeight")
        bid = len(bld)
        info = {
            "id": el.get("{%s}id" % NS["gml"]),
            "egid": int(float(attrs["EGID"])) if attrs.get("EGID") else 0,
            "art": attrs.get("OBJEKTART", ""),
            "h": float(mh.text) if mh is not None and mh.text else 0.0,
            "gz": float(attrs["GELAENDEPUNKT"]) if attrs.get("GELAENDEPUNKT") else float("nan"),
            "dmax": float(attrs["DACH_MAX"]) if attrs.get("DACH_MAX") else float("nan"),
            "roofart": [],
        }
        for surf in el.iter(B + "RoofSurface", B + "WallSurface", B + "GroundSurface"):
            kind = KIND[surf.tag]
            sattr = gen_attrs(surf)
            if kind == 0 and sattr.get("OBJEKTART"):
                info["roofart"].append(sattr["OBJEKTART"])
            for poly in surf.iter(G + "Polygon"):
                rings = rings_of(poly)
                if not rings:
                    continue
                verts, tris, n = triangulate(rings)
                if verts is None:
                    continue
                V.append(verts)
                T.append(tris + nv)
                nv += len(verts)
                TB.append(np.full(len(tris), bid, np.int32))
                TK.append(np.full(len(tris), kind, np.uint8))
                TS.append(np.full(len(tris), nsurf, np.int32))
                nsurf += 1
        info["roofart"] = ",".join(sorted(set(info["roofart"])))
        bld.append(info)
        el.clear()
        while el.getprevious() is not None:
            del el.getparent()[0]
    if not V:
        return None
    return dict(
        verts=np.concatenate(V).astype(np.float32),
        tris=np.concatenate(T).astype(np.int32),
        tri_b=np.concatenate(TB),
        tri_k=np.concatenate(TK),
        tri_s=np.concatenate(TS),
        bld=json.dumps(bld),
    )


def work(item):
    sheet, url = item
    out = OUT / f"{sheet}.npz"
    if out.exists():
        return sheet, "cached"
    zpath = RAW / "b3d" / f"{sheet}.citygml.zip"
    zpath.parent.mkdir(parents=True, exist_ok=True)
    if not zpath.exists() or zpath.stat().st_size < 1000:
        for attempt in range(4):
            try:
                urllib.request.urlretrieve(url, zpath)
                break
            except Exception as e:  # noqa
                if attempt == 3:
                    return sheet, f"download failed {e}"
    with zipfile.ZipFile(zpath) as z:
        name = [n for n in z.namelist() if n.endswith(".gml")][0]
        with z.open(name) as f:
            res = parse(f)
    if res is None:
        return sheet, "empty"
    np.savez_compressed(out, **res)
    zpath.unlink()
    return sheet, f"{len(json.loads(res['bld']))} buildings, {len(res['tris'])} tris"


def main():
    idx = json.loads((WORK.parent / "stac_index.json").read_text())["ch.swisstopo.swissbuildings3d_3_0"]
    items = []
    for sheet, v in sorted(idx.items()):
        if "-" not in sheet:
            continue
        url = [h for a, h in v["assets"].items() if a.endswith("citygml.zip")]
        if url:
            items.append((sheet, url[0]))
    if len(sys.argv) > 1:
        items = [i for i in items if i[0] in sys.argv[1:]]
    with Pool(4) as p:
        for sheet, msg in p.imap_unordered(work, items):
            print(sheet, msg, flush=True)


if __name__ == "__main__":
    main()
