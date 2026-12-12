"""Buildings where Google 3D Tiles and swisstopo disagree: a list for a person to check. Nothing here edits solids.

Kinds, from data already on disk (ref.py rasters rebuilt on demand, crops.py stats, vision records):
- missing_in_google: a swisstopo solid with enough wall pixels where the Google surface lies > 1.5 m behind the
  wall on most of it (crops verdict no_mesh). Demolished, or built after the Google capture.
- Patches: connected pixels with no swisstopo solid where the Google surface stands > MIN_DZ above the swisstopo
  DTM over >= MIN_AREA m2 of plan, not green in the Google view. Each is classed with the swisstopo orthophoto
  (green share of its 1 m cells) and surface model (object height above terrain, swisstopo_obj_h):
  - built_since_swisstopo: not green, swisstopo_obj_h < 2 m: nothing stood there at the swisstopo capture.
  - unmodelled: both surfaces see a smooth object (median abs deviation < 1.5 m, >= 100 m2) with no solid:
    an annex, carport, canopy or a building missing from swissBUILDINGS3D.
  - trees (> 30 % green) and rough_object (both see it, rough): counted only.
  touches_solid marks a patch next to a solid: an extension rather than a separate building.
- outline_mismatch: the vision model said the red outline does not sit on one building (readable wrong_outline).

Output g3dt/reports/disagree.json (numbers and ids only, no pixels).

    uv run --no-project python -I g3dt/disagree.py scan W N    # per-chunk patches, rebuilds the ref npz on demand
    uv run --no-project python -I g3dt/disagree.py report      # merge into g3dt/reports/disagree.json
"""
import glob
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]  # python -I

import gcommon as G  # noqa: E402
from common import E0, KH, N0, S  # noqa: E402
from crops import REG_MIN, pixel_height  # noqa: E402
from prep import dtm_at  # noqa: E402
from ref import CW, MARGIN, SC  # noqa: E402

MIN_DZ = 3.0        # m above swisstopo terrain
MIN_AREA = 40       # m2 of distinct 1 m plan cells
MAX_SWISSTOPO_H = 2.0   # m: swisstopo surface model object height below which the object is new since its capture
MAX_ROUGH = 1.5     # m: median abs deviation of patch heights; above it an object both surfaces see is likely trees
MIN_AREA_UNMODELLED = 100
MAX_GREEN = 0.30    # share of the patch's 1 m cells that are green on the swisstopo orthophoto: above it, trees


_D = {}


def _dtm():
    if not _D:
        from fetch_rasters import open_mm
        _D.update(dtm=open_mm("dtm2"), chm=open_mm("chm1"), img=open_mm("img1"))
    return _D["dtm"]


def swisstopo_cells(E, N):
    """Per 1 m cell: object height above terrain in the swisstopo surface model (m) and orthophoto greenness."""
    _dtm()
    from prep import img_at
    chm = img_at(_D["chm"], E, N) / 10.0
    rgb = img_at(_D["img"], E, N)
    green = (rgb[:, 1] > rgb[:, 0] + 4) & (rgb[:, 1] >= rgb[:, 2])
    return chm, green


def plan(py, px, h, X0, Y0):
    """Plan (a, b) in local metres of reference pixels at world height h."""
    x = (px + 0.5) / SC + X0
    y = (py + 0.5) / SC + Y0
    amb = x / S
    apb = -2.0 * (y + KH * h) / S
    return 0.5 * (apb + amb), 0.5 * (apb - amb)


def patches(cx, cy):
    import ref
    f = G.GW / "ref" / f"{cx}_{cy}.npz"
    rebuilt = not f.exists()
    if rebuilt:
        f = Path(ref.build(cx, cy))
    try:
        return _patches(np.load(f), cx, cy)
    finally:
        if rebuilt:
            f.unlink()


def _patches(r, cx, cy):
    meta = json.loads(str(r["meta"]))
    if meta["reg"] is None or meta["reg"]["share_0p3"] < REG_MIN:
        return []
    X0, Y0 = meta["X0"], meta["Y0"]
    gd, sid, kind, rgb = r["gdep"], r["sid"], r["kind"], r["rgb"]
    H, W = sid.shape
    yy, xx = np.mgrid[0:H, 0:W]
    # pixels with no swisstopo solid (kind 255: the reference raster draws solids only) and a Google surface;
    # the terrain under each comes from the swisstopo DTM at the plan point the Google surface projects to
    ok = (kind == 255) & np.isfinite(gd)
    hg = np.full(sid.shape, np.nan, np.float32)
    ter = np.full(sid.shape, np.nan, np.float32)
    hg[ok] = pixel_height(yy[ok], xx[ok], gd[ok], X0, Y0)
    a, b = plan(yy[ok], xx[ok], hg[ok], X0, Y0)
    ter[ok] = dtm_at(_dtm(), a + E0, b + N0)
    col = rgb.astype(np.int16)
    veg = (col[..., 1] > col[..., 0] + 6) & (col[..., 1] > col[..., 2] + 6)
    up = ok & (hg - ter > MIN_DZ) & ~veg
    up = ndimage.binary_opening(up, iterations=2)
    lab, n = ndimage.label(up)
    solid = ndimage.binary_dilation(sid >= 0, iterations=3)
    m0, m1 = MARGIN * SC, (MARGIN + CW) * SC
    out = []
    for k, sl in enumerate(ndimage.find_objects(lab), 1):
        m = lab[sl] == k
        py, px = yy[sl][m], xx[sl][m]
        h = hg[sl][m]
        a, b = plan(py, px, h, X0, Y0)
        cells = len(set(zip(np.floor(a).astype(int), np.floor(b).astype(int))))
        if cells < MIN_AREA:
            continue
        cyp, cxp = py.mean(), px.mean()
        if not (m0 <= cxp < m1 and m0 <= cyp < m1):   # the neighbour chunk owns it
            continue
        dz = (h - ter[sl][m])
        touch = solid[sl][m].mean()
        rough = float(np.median(np.abs(h - np.median(h))))
        cell = np.unique(np.stack([np.floor(a), np.floor(b)], 1), axis=0) + 0.5
        chm, green = swisstopo_cells(cell[:, 0] + E0, cell[:, 1] + N0)
        green_share = float(green.mean())
        chm_med = float(np.median(chm))
        if green_share > MAX_GREEN:
            cls = "trees"
        elif chm_med < MAX_SWISSTOPO_H:
            cls = "built_since_swisstopo"             # Google sees >= 3 m, the swisstopo surface model saw nothing
        elif rough < MAX_ROUGH and cells >= MIN_AREA_UNMODELLED:
            cls = "unmodelled"                        # both surfaces see a smooth object with no swisstopo solid
        else:
            cls = "rough_object"                      # both see it, rough: most likely trees
        out.append(dict(kind=cls, touches_solid=bool(touch > 0.02), chunk=[cx, cy],
                        E=round(float(a.mean() + E0), 1), N=round(float(b.mean() + N0), 1), area_m2=cells,
                        dz_med=round(float(np.median(dz)), 1), dz_max=round(float(np.percentile(dz, 95)), 1),
                        rough=round(rough, 2), green_share=round(green_share, 2), swisstopo_obj_h=round(chm_med, 1),

                        map_xy=[int(cxp / SC + X0), int(cyp / SC + Y0)]))
    return out


OUT = G.GW / "disagree"


def ok_chunks():
    last = {}
    for rec in map(json.loads, open(G.GW / "canton.jsonl")):
        last[tuple(rec["chunk"])] = rec
    # chunks with a usable mesh only: the others give no crops and no patches
    return sorted(k for k, v in last.items() if v["status"] == "ok" and v.get("reg") and v["reg"]["share_0p3"] >= REG_MIN)


def scan(w, nw):
    OUT.mkdir(parents=True, exist_ok=True)
    for i, (cx, cy) in enumerate(ok_chunks()):
        f = OUT / f"{cx}_{cy}.json"
        if i % nw != w or f.exists():
            continue
        p = patches(cx, cy)
        f.write_text(json.dumps(p))
        print(cx, cy, len(p), flush=True)


def report():
    rows = []
    todo = 0
    keep = {"missing_in_google", "built_since_swisstopo", "unmodelled", "outline_mismatch"}
    for cx, cy in ok_chunks():
        st = json.loads((G.GW / "crops" / f"{cx}_{cy}" / "stats.json").read_text())
        for s in st:
            if s["verdict"] == "no_mesh":
                rows.append(dict(kind="missing_in_google", chunk=[cx, cy], bkey=s["bkey"], egid=s["egid"],
                                 gklas=s["gklas"], gbauj=s["gbauj"], behind=s["behind"], wall_px=s["wall_px"]))
        f = OUT / f"{cx}_{cy}.json"
        if f.exists():
            rows += json.loads(f.read_text())
        else:
            todo += 1
    seen = set()
    for f in sorted(glob.glob(str(G.GW / "vision" / "w*" / "res_sonnet.json"))):
        for r in json.loads(Path(f).read_text()):
            if r.get("readable") == "wrong_outline" and r["bkey"] not in seen:
                seen.add(r["bkey"])
                rows.append(dict(kind="outline_mismatch", bkey=r["bkey"], conf=r.get("readable_conf")))
    c = Counter(r["kind"] for r in rows)
    rows = [r for r in rows if r["kind"] in keep]      # trees and rough objects are counted, not listed
    c["chunks_not_scanned"] = todo
    (G.REPORTS / "disagree.json").write_text(json.dumps(dict(counts=c, rows=rows), indent=0))
    print(json.dumps(c))


if __name__ == "__main__":
    if sys.argv[1] == "scan":
        scan(int(sys.argv[2]), int(sys.argv[3]))
    else:
        report()
