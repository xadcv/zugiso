"""Before/after pairs per municipality for a person to judge: today's map (left) and the map with
facades_g3dt.json (right), for a seeded sample of the records that pass every gate. Renders only, no Google pixels.

    uv run --no-project python -I g3dt/pairs.py select [N]      # sample N usable records per municipality (default 40)
    PYTHONHASHSEED=0 uv run --no-project python g3dt/rchunk.py base_tag $(cat .work/g3dt/pairs/chunks.txt)
    ZUG_G3DT=1 PYTHONHASHSEED=0 uv run --no-project python g3dt/rchunk.py new_tag $(cat .work/g3dt/pairs/chunks.txt)
    uv run --no-project python -I g3dt/pairs.py sheets BASE_TAG NEW_TAG OUT_DIR
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]  # python -I

import gcommon as G  # noqa: E402
from ref import CW, SC  # noqa: E402

XO, YO = -43008, -54272
PD = G.GW / "pairs"
MUNI = {1701: "Baar", 1702: "Cham", 1703: "Huenenberg", 1704: "Menzingen", 1705: "Neuheim", 1706: "Oberaegeri",
        1707: "Risch", 1708: "Steinhausen", 1709: "Unteraegeri", 1710: "Walchwil", 1711: "Zug"}
UP = 3          # nearest-neighbour upscale of map pixels
CELL = 150      # max crop side in map pixels before upscale
COLS = 5


def boxes():
    """bkey -> (chunk, map-pixel box inside the chunk), from the crops stats."""
    out = {}
    for f in sorted((G.GW / "crops").glob("*/stats.json")):
        c = f.parent.name
        cx, cy = map(int, c.split("_"))
        mf = G.GW / "ref" / f"{c}.meta.json"
        if not mf.exists():
            continue
        meta = json.loads(mf.read_text())
        X0, Y0 = meta["X0"], meta["Y0"]
        cx0, cy0 = XO + cx * CW, YO + cy * CW
        for r in json.loads(f.read_text()):
            if "box" not in r:
                continue
            x0, y0, x1, y1 = r["box"]
            b = [int(np.floor(X0 + x0 / SC)) - cx0, int(np.floor(Y0 + y0 / SC)) - cy0,
                 int(np.ceil(X0 + x1 / SC)) - cx0, int(np.ceil(Y0 + y1 / SC)) - cy0]
            b = [max(b[0], 0), max(b[1], 0), min(b[2], CW), min(b[3], CW)]
            out[r["bkey"]] = (c, b)
    return out


def select(n):
    import p0_spec
    d, info, keys, gg, _, _ = p0_spec.load()
    muni = p0_spec.muni_of(d, gg, info)
    mu = {k: int(m) for k, m in zip(keys, muni)}
    recs = [r for r in json.loads((G.PIPE / "facades_g3dt.json").read_text())["records"] if r.get("usable")]
    bx = boxes()
    by = defaultdict(list)
    for r in recs:
        if r["bkey"] in bx and mu.get(r["bkey"]) in MUNI:
            by[mu[r["bkey"]]].append(r["bkey"])
    sample = {}
    for m, ks in sorted(by.items()):
        ks = sorted(ks, key=lambda k: G.h01("pairs", k))
        sample[MUNI[m]] = ks[:n]
    PD.mkdir(parents=True, exist_ok=True)
    (PD / "sample.json").write_text(json.dumps(sample, indent=0))
    ch = sorted({bx[k][0] for ks in sample.values() for k in ks})
    (PD / "chunks.txt").write_text(" ".join(c.replace("_", " ") for c in ch))
    print(json.dumps({m: len(k) for m, k in sample.items()}), "usable", dict(Counter(MUNI[mu[r["bkey"]]] for r in recs
                                                                                         if mu.get(r["bkey"]) in MUNI)),
          "chunks", len(ch))


def sheets(base, new, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    sample = json.loads((PD / "sample.json").read_text())
    bx = boxes()
    rec = {r["bkey"]: r for r in json.loads((G.PIPE / "facades_g3dt.json").read_text())["records"]}
    cache = {}

    def img(tag, c):
        if (tag, c) not in cache:
            cache[(tag, c)] = np.asarray(Image.open(G.GW / "render" / tag / f"{c}.png").convert("RGB"))
        return cache[(tag, c)]

    for m, ks in sample.items():
        tiles = []
        for k in ks:
            c, (x0, y0, x1, y1) = bx[k]
            pad = 6
            x0, y0, x1, y1 = max(x0 - pad, 0), max(y0 - pad, 0), min(x1 + pad, CW), min(y1 + pad, CW)
            if x1 - x0 > CELL:
                xm = (x0 + x1) // 2; x0, x1 = xm - CELL // 2, xm + CELL // 2
            if y1 - y0 > CELL:
                ym = (y0 + y1) // 2; y0, y1 = ym - CELL // 2, ym + CELL // 2
            a, b = img(base, c)[y0:y1, x0:x1], img(new, c)[y0:y1, x0:x1]
            r = rec[k]
            g = r.get("grid") or {}
            lab = f"{k}  {r.get('ramp') or '-'}  {g.get('storeys', '')}x{g.get('bays', '')}  {r.get('check', 'unchecked')}"
            tiles.append((a, b, lab))
        W = 2 * CELL * UP + 3 * 8
        H = CELL * UP + 22
        rows = (len(tiles) + COLS - 1) // COLS
        sheet = Image.new("RGB", (COLS * W, rows * H), (24, 24, 28))
        dr = ImageDraw.Draw(sheet)
        for i, (a, b, lab) in enumerate(tiles):
            ox, oy = (i % COLS) * W, (i // COLS) * H
            for j, p in enumerate((a, b)):
                im = Image.fromarray(p).resize((p.shape[1] * UP, p.shape[0] * UP), Image.NEAREST)
                sheet.paste(im, (ox + 8 + j * (CELL * UP + 8), oy + 18 + (CELL * UP - im.height) // 2))
            dr.text((ox + 8, oy + 3), f"{i:02d}  today | new   {lab}", fill=(230, 220, 90))
        sheet.save(out / f"pairs_{m}.png", optimize=True)
        print(m, len(tiles))


if __name__ == "__main__":
    if sys.argv[1] == "select":
        select(int(sys.argv[2]) if len(sys.argv) > 2 else 40)
    else:
        sheets(sys.argv[2], sys.argv[3], sys.argv[4])
