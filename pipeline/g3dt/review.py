"""Build the review list for the Google-vs-swisstopo disagreements.

    uv run --no-project python -I g3dt/review.py build OUTDIR

Writes OUTDIR/items.json (one record per case, with a recommended decision) and
OUTDIR/atlas.jpg (swisstopo orthophoto thumbnails only; no Google pixels).
Item ids come from the kind and the rounded LV95 position or the bkey, so they
stay the same when the scan adds chunks.
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import gcommon as G  # noqa: E402
from common import E0, N0  # noqa: E402
from fetch_rasters import open_mm  # noqa: E402
from prep import GX0, GY0  # noqa: E402

T = 96  # thumbnail px


def wgs84(E, N):
    y, x = (E - 2600000) / 1e6, (N - 1200000) / 1e6
    lam = 2.6779094 + 4.728982 * y + 0.791484 * y * x + 0.1306 * y * x * x - 0.0436 * y ** 3
    phi = (16.9023892 + 3.238272 * x - 0.270978 * y * y - 0.002528 * x * x
           - 0.0447 * y * y * x - 0.0140 * x ** 3)
    return round(phi * 100 / 36, 6), round(lam * 100 / 36, 6)


def recommend(r):
    k, a, dz = r["kind"], r.get("area_m2", 0), r.get("dz_med", 0)
    if k in ("built_since_swisstopo", "unmodelled") and a > 5000:
        return "ignore", "over 5,000 m²: terrain or fill, not one building"
    if k in ("built_since_swisstopo", "unmodelled") and a >= 1500 and dz < 6:
        return "unsure", "large and flat at 3-6 m: often a greenhouse or hail net"
    if k == "built_since_swisstopo":
        if a > 5000:
            return "ignore", "over 5,000 m²: terrain or fill, not one building"
        return ("add", "new building, smooth and above terrain") if dz >= 4 else ("ignore", "under 4 m: shed or noise")
    if k == "extension":
        return ("add", "extension on an existing building") if a >= 120 else ("ignore", "small annex")
    if k == "unmodelled":
        if r["swisstopo_obj_h"] >= 2.5 and abs(r["swisstopo_obj_h"] - dz) < 3:
            return "add", "swisstopo surface model sees it too"
        return "unsure", "only Google sees it"
    if k == "missing_in_google":
        if r["gbauj"] >= 2018:
            return "keep", f"built {r['gbauj']}: newer than Google's mesh"
        return "keep", "mostly hidden behind other buildings in Google's view"
    return "unsure", ""


def build(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows = json.loads((G.REPORTS / "disagree.json").read_text())["rows"]
    import p0_spec
    d, info, keys, *_ = p0_spec.load()
    bpos = {k: i for i, k in enumerate(keys)}
    items = []
    for r in rows:
        k = r["kind"]
        if k == "outline_mismatch":
            continue
        if k in ("built_since_swisstopo", "unmodelled"):
            if r["green_share"] >= 0.2:
                continue
            if r["touches_solid"]:
                if r["area_m2"] < 60 or r["dz_med"] < 3.5 or r["area_m2"] > 3000:
                    continue
                k = "extension"
            elif k == "built_since_swisstopo" and r["area_m2"] < 80:
                continue
            elif k == "unmodelled" and r["area_m2"] < 150:
                continue
            E, N, half = r["E"], r["N"], max(30, min(90, np.sqrt(r["area_m2"]) * 1.6))
            it = dict(id=f"{k[0]}{round(E)}_{round(N)}", kind=k, E=round(E, 1), N=round(N, 1),
                      area=r["area_m2"], dz=r["dz_med"], dzmax=r["dz_max"], sw=r["swisstopo_obj_h"],
                      green=r["green_share"], touch=r["touches_solid"])
        else:
            i = bpos.get(r["bkey"])
            if i is None:
                continue
            lo, hi = d["bmin"][i].astype(float), d["bmax"][i].astype(float)
            E, N = (lo[0] + hi[0]) / 2 + E0, (lo[1] + hi[1]) / 2 + N0
            half = max(30, min(90, max(hi[0] - lo[0], hi[1] - lo[1]) * 0.9))
            it = dict(id=f"m{r['bkey']}", kind=k, E=round(E, 1), N=round(N, 1), egid=r["egid"],
                      gklas=r["gklas"], gbauj=r["gbauj"], hidden=r["behind"],
                      h=round(float(hi[2] - lo[2]), 1))
        it["rec"], it["why"] = recommend({**r, "kind": k})
        it["lat"], it["lon"] = wgs84(E, N)
        it["half"] = round(half)
        items.append(it)
    order = {"built_since_swisstopo": 0, "extension": 1, "unmodelled": 2, "missing_in_google": 3}
    items.sort(key=lambda t: (order[t["kind"]], -t.get("area", t.get("h", 0))))
    img = open_mm("img1")
    cols = 40
    rows_n = (len(items) + cols - 1) // cols
    atlas = Image.new("RGB", (cols * T, rows_n * T))
    for j, it in enumerate(items):
        c0, r0 = int(it["E"] - it["half"] - GX0), int(GY0 - it["N"] - it["half"])
        n = 2 * it["half"]
        rr = np.clip(np.arange(r0, r0 + n), 0, img.shape[0] - 1)
        cc = np.clip(np.arange(c0, c0 + n), 0, img.shape[1] - 1)
        tile = Image.fromarray(np.ascontiguousarray(img[rr][:, cc][..., :3]).astype(np.uint8))
        atlas.paste(tile.resize((T, T), Image.BILINEAR), ((j % cols) * T, (j // cols) * T))
        it["ix"] = j
    atlas.save(out / "atlas.jpg", quality=82)
    (out / "items.json").write_text(json.dumps(dict(cols=cols, tile=T, items=items), separators=(",", ":")))
    from collections import Counter
    print(len(items), Counter(t["kind"] for t in items), Counter((t["kind"], t["rec"]) for t in items))


if __name__ == "__main__":
    build(sys.argv[2])
