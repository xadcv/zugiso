"""Churches and chapels of the Kulturpunkte list (g3dt/kulturpunkte.json): Python measurements and sheets.

For each target solid, from its reference chunk (ref.py):
  - the nave ridge height z_split, from the swisstopo roof triangles: the highest roof triangle whose plan centre
    lies more than TIP_R m from the solid's highest vertex (the spire tip). Roof triangles above it are the tower
    roof or ridge turret; a solid tagged "Sakraler Turm" is tower roof throughout.
  - Google wall colour (visible wall pixels, as crops.py) and Google roof colour below and above z_split (roof
    pixels where the Google surface lies within 1.5 m of the swisstopo roof, not vegetation-green), each as
    median Lab and nearest palette ramp.
  - one crop per site: the Google reference with the site's solids outlined in red, beside today's map.

    uv run --no-project python -I g3dt/churches.py measure CX CY [CX CY ...]   # WORK/g3dt/churches/<cx>_<cy>.json
    uv run --no-project python -I g3dt/churches.py sheets RUN                  # crops + contact sheets, map in Python
    uv run --no-project python -I g3dt/churches.py prompt RUN MODEL
    uv run --no-project python -I g3dt/churches.py ingest RUN MODEL
    uv run --no-project python -I g3dt/churches.py cmp_sheets RUN SRC:TAG      # R | A | B: Google, old map, new render/TAG; SRC = run with the site crops
    uv run --no-project python -I g3dt/churches.py cmp_prompt RUN MODEL
    uv run --no-project python -I g3dt/churches.py cmp_ingest RUN MODEL        # verdicts.json {site: new|old|same}

Crops, sheets and references hold Google pixels and stay in WORK; only derived parameters leave it (mapping in
churches_map.py).
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]  # python -I

import colour as C  # noqa: E402
import gcommon as G  # noqa: E402
from crops import old_crop  # noqa: E402
from ref import SC  # noqa: E402

TIP_R = 8.0
ROOF_RAMPS = ["r_red", "r_brown", "r_maroon", "r_slate", "r_copper", "r_green", "r_light", "r_white"]
SPEC = Path(__file__).resolve().parent / "kulturpunkte.json"
OUT = G.GW / "churches"
PAD = 24


def targets():
    return [t for t in json.loads(SPEC.read_text())["sites"] if not t.get("skip")]


def _world():
    d = np.load(G.PIPE / ".work/bldg.npz")
    return d, json.loads(str(d["info"]))


def z_split(d, i, tower=False):
    """Nave ridge height of solid i (see module doc); None when the solid has no roof triangles."""
    V, T, B, K = d["verts"], d["tris"], d["tri_b"], d["tri_k"]
    rt = np.nonzero((B == i) & (K == 0))[0]
    if not len(rt):
        return None
    P = V[T[rt]].astype(np.float64)               # (n, 3, 3)
    zc = P[:, :, 2].mean(1)
    if tower:
        return float(zc.min()) - 0.01
    allv = V[T[np.nonzero(B == i)[0]]].reshape(-1, 3).astype(np.float64)
    tip = allv[np.argmax(allv[:, 2]), :2]
    # nave ridge: the highest roof vertex more than TIP_R in plan from the tip; every nave triangle lies at or
    # below it, so its mean z does too (a mean-z split cut into the nave next to a ridge turret)
    pv = P.reshape(-1, 3)
    far = np.hypot(*(pv[:, :2] - tip).T) > TIP_R
    return float(pv[far, 2].max()) + 0.05 if far.any() else float(zc.max()) + 0.05


def _lab(rgb):
    lab = C.srgb_to_lab(rgb)
    L = lab[:, 0]
    m = (L >= np.percentile(L, 30)) & (L <= np.percentile(L, 95))
    return np.median(lab[m], 0)


def measure(cx, cy):
    from crops import pixel_height
    r = np.load(G.GW / "ref" / f"{cx}_{cy}.npz")
    meta = json.loads(str(r["meta"]))
    X0, Y0 = meta["X0"], meta["Y0"]
    rgb, gd, sd, sid, kind = r["rgb"], r["gdep"], r["sdep"], r["sid"], r["kind"]
    d, info = _world()
    egid_i = {b["egid"]: i for i, b in enumerate(info) if b["egid"]}
    reg = meta["reg"]["share_0p3"] if meta["reg"] else None
    W = sid.shape[1]
    out = {}
    for t in targets():
        for s in t["solids"]:
            if s["chunk"] != [cx, cy]:
                continue
            i = egid_i[s["egid"]]
            tower = info[i]["art"] == "Sakraler Turm"
            zs = z_split(d, i, tower)
            rec = dict(site=t["n"], egid=s["egid"], solid=int(i), art=info[i]["art"], tower_solid=tower,
                       z_split=None if zs is None else round(zs, 2), reg=reg)
            pix = np.nonzero(sid.ravel() == i)[0]
            py, px = pix // W, pix % W
            k = kind.ravel()[pix]
            g, sdp = gd[py, px], sd[py, px]
            col = rgb[py, px].astype(np.int32)
            veg = (col[:, 1] > col[:, 0] + 6) & (col[:, 1] > col[:, 2] + 6)
            vis = np.isfinite(g) & (np.abs(g - sdp) < 1.5) & ~veg
            z = pixel_height(py, px, sdp, X0, Y0)
            for name, m in (("wall", (k == 1) & vis & (z <= (zs if zs is not None else 1e9))),
                            ("tower_wall", (k == 1) & vis & (z > (zs if zs is not None else 1e9))),
                            ("roof", (k == 0) & vis & (z <= (zs if zs is not None else 1e9))),
                            ("tower_roof", (k == 0) & vis & (z > (zs if zs is not None else 1e9)))):
                rec[name + "_px"] = int(m.sum())
                if m.sum() >= 30:
                    lab = _lab(rgb[py[m], px[m]])
                    names = ROOF_RAMPS if "roof" in name else C.WALL_RAMPS
                    n1, d1, n2, d2 = C.nearest_ramp(lab, names)
                    rec[name] = dict(lab=[round(float(x), 1) for x in lab], ramp=n1, dE=round(d1, 1), ramp2=n2,
                                     dE2=round(d2, 1))
            if len(pix):
                rec["box"] = [int(px.min()), int(py.min()), int(px.max()) + 1, int(py.max()) + 1]
            out[str(s["egid"])] = rec
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{cx}_{cy}.json").write_text(json.dumps(out, indent=1))
    return out


def site_crop(t, run_dir):
    """Google reference of the site (its solids outlined in red) beside today's map; None if no reference."""
    parts = {}
    for s in t["solids"]:
        parts.setdefault(tuple(s["chunk"]), []).append(s["egid"])
    # the chunk with the most solids carries the crop (a site rarely straddles two chunks)
    (cx, cy), egs = max(parts.items(), key=lambda kv: len(kv[1]))
    f = G.GW / "ref" / f"{cx}_{cy}.npz"
    if not f.exists():
        return None
    r = np.load(f)
    meta = json.loads(str(r["meta"]))
    rgb, sid = r["rgb"], r["sid"]
    d, info = _world()
    ii = [i for i, b in enumerate(info) if b["egid"] in egs]
    msk = np.isin(sid, ii)
    if not msk.any():
        return None
    ys, xs = np.nonzero(msk)
    y0, y1 = max(ys.min() - PAD, 0), min(ys.max() + PAD + 1, sid.shape[0])
    x0, x1 = max(xs.min() - PAD, 0), min(xs.max() + PAD + 1, sid.shape[1])
    crop = rgb[y0:y1, x0:x1].copy()
    m = msk[y0:y1, x0:x1]
    e = np.zeros_like(m)
    e[1:] |= m[1:] != m[:-1]
    e[:, 1:] |= m[:, 1:] != m[:, :-1]
    crop[e] = [255, 0, 0]
    old = old_crop(meta["X0"], meta["Y0"], x0, y0, x1, y1)[: y1 - y0, : x1 - x0]
    h, w = crop.shape[:2]
    pair = np.full((h, 2 * w + 6, 3), 255, np.uint8)
    pair[:, :w] = crop
    pair[: old.shape[0], w + 6: w + 6 + old.shape[1]] = old
    p = run_dir / f"site_{t['n']}.png"
    Image.fromarray(pair).save(p)
    Image.fromarray(crop).save(run_dir / f"ref_{t['n']}.png")
    Image.fromarray(old).save(run_dir / f"old_{t['n']}.png")
    (run_dir / f"box_{t['n']}.json").write_text(json.dumps(dict(chunk=[cx, cy], X0=meta["X0"], Y0=meta["Y0"],
                                                               box=[int(x0), int(y0), int(x1), int(y1)])))
    return p


RUBRIC = """You see contact sheets of churches and chapels in the canton of Zug. Each numbered cell shows ONE site
twice: LEFT a photogrammetric 3D view (the site's building(s) outlined in red), RIGHT today's pixel-art map of the
same place. Describe the REAL building on the LEFT only; use the right panel only to find the same building.
Ignore buildings without the red outline. Do not read or report any lettering.

For every cell write one JSON object per line with exactly these keys:
{"cell": int,
 "building_ok": "yes" | "no" | "unsure",          # does the red outline mark a church, chapel or convent?
 "kind": "church" | "chapel" | "convent_or_house" | "modern_church" | "other",
 "walls": "white" | "cream" | "ochre" | "pink" | "grey_render" | "grey_stone" | "brick" | "concrete" | "other",
 "nave_roof": "red_tiles" | "brown_tiles" | "dark_tiles" | "slate_grey" | "copper_green" | "metal_grey" | "flat" | "other",
 "tower": "none" | "attached" | "ridge_turret" | "separate",
 "tower_roof_shape": "needle" | "pyramid" | "onion" | "helm" | "saddleback" | "dome" | "flat" | "none",
 "tower_roof": "copper_green" | "slate_grey" | "red_tiles" | "brown_tiles" | "dark" | "metal_grey" | "other" | "none",
 "windows": "round_arch" | "pointed_arch" | "small_rect" | "modern" | "not_visible",
 "era": "before_1900" | "1900_1950" | "after_1950",
 "conf": "high" | "med" | "low",
 "note": "<= 15 words on what the pixel map gets most wrong"}
Copper that has weathered is green or turquoise; slate and dark metal are grey. If the view is too blurred for a
field, give your best guess and set conf to "low"."""


def sheets(run):
    import sheets as SH
    rd = G.GW / "vision" / run
    rd.mkdir(parents=True, exist_ok=True)
    items = []
    for t in targets():
        p = site_crop(t, rd)
        if p is not None:
            items.append((str(t["n"]), str(p)))
    recs = SH.pack(items, rd, "kp")
    (rd / "sheets.json").write_text(json.dumps(recs, indent=1))
    print("sites with crops", len(items), "sheets", len(recs))
    return recs


def prompt(run, model):
    rd = G.GW / "vision" / run
    recs = json.loads((rd / "sheets.json").read_text())
    out = rd / f"out_{model}.jsonl"
    txt = (RUBRIC + "\n\nSheets (read each image file):\n" + "\n".join(r["path"] for r in recs) +
           f"\n\nCells per sheet: " + "; ".join(f"{Path(r['path']).name}: {sorted(int(c) for c in r['cells'])}" for r in recs) +
           f"\n\nWrite all lines, one JSON object per cell, to {out} (cell numbers are per sheet; prefix nothing). "
           "Write one line per cell in sheet order; add the key \"sheet\" with the sheet file name to each line.")
    (rd / f"prompt_{model}.txt").write_text(txt)
    print(rd / f"prompt_{model}.txt")


ENUMS = {"building_ok": {"yes", "no", "unsure"}, "kind": {"church", "chapel", "convent_or_house", "modern_church", "other"},
         "walls": {"white", "cream", "ochre", "pink", "grey_render", "grey_stone", "brick", "concrete", "other"},
         "nave_roof": {"red_tiles", "brown_tiles", "dark_tiles", "slate_grey", "copper_green", "metal_grey", "flat", "other"},
         "tower": {"none", "attached", "ridge_turret", "separate"},
         "tower_roof_shape": {"needle", "pyramid", "onion", "helm", "saddleback", "dome", "flat", "none"},
         "tower_roof": {"copper_green", "slate_grey", "red_tiles", "brown_tiles", "dark", "metal_grey", "other", "none"},
         "windows": {"round_arch", "pointed_arch", "small_rect", "modern", "not_visible"},
         "era": {"before_1900", "1900_1950", "after_1950"}, "conf": {"high", "med", "low"}}


def ingest(run, model):
    rd = G.GW / "vision" / run
    recs = json.loads((rd / "sheets.json").read_text())
    cmap = {(Path(r["path"]).name, int(c)): sid for r in recs for c, sid in r["cells"].items()}
    res, bad = {}, 0
    for line in (rd / f"out_{model}.jsonl").read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            v = json.loads(line)
            key = cmap[(Path(v["sheet"]).name, int(v["cell"]))]
            assert all(v.get(k) in s for k, s in ENUMS.items()), {k: v.get(k) for k, s in ENUMS.items() if v.get(k) not in s}
        except Exception as e:  # noqa: BLE001
            bad += 1
            print("bad line:", str(e)[:120])
            continue
        res[key] = {k: v[k] for k in list(ENUMS) + ["note"] if k in v}
    missing = sorted(set(cmap.values()) - set(res), key=int)
    (rd / f"results_{model}.json").write_text(json.dumps(res, indent=1))
    print("records", len(res), "bad", bad, "missing", missing)


CMP_RUBRIC = """You compare renderings of churches and chapels in the canton of Zug, seen from the south-west and above.
Each numbered cell shows three panels of the same view: R (left) is a 3D photo-mesh of the real building (outlined
in red), A (middle) and B (right) are two pixel-art renderings of it. The pixel art is simplified on purpose; judge
only the outlined building, on: wall colour, nave roof colour, tower or spire colour, and the window style. Ignore
trees, roads, lighting, outlines and blur. Answer which of A or B is closer to R; answer same if neither is clearly
closer. Do not read or report any lettering.

Output one JSON object per cell, one per line, no other text:
{"sheet": "<sheet file name>", "cell": <int>, "better": "A" | "B" | "same", "conf": <0-1>}"""


def cmp_sheets(run, tag):
    import random
    import sheets as SH
    from ref import CW
    rd = G.GW / "vision" / run
    if ":" not in tag:
        sys.exit("cmp_sheets RUN SRC:TAG -- SRC is the run with the site crops (e.g. kp1:kp2)")
    src = G.GW / "vision" / tag.split(":")[0]          # the run whose site crops and boxes to use
    tag = tag.split(":")[-1]
    rd.mkdir(parents=True, exist_ok=True)
    XO, YO = -43008, -54272
    items, order = [], {}
    rng = random.Random(20261213)
    for bf in sorted(src.glob("box_*.json"), key=lambda f: int(f.stem[4:])):
        n = bf.stem[4:]
        b = json.loads(bf.read_text())
        cx, cy = b["chunk"]
        f = G.GW / "render" / tag / f"{cx}_{cy}.png"
        if not f.exists():
            continue
        x0, y0, x1, y1 = b["box"]
        cx0, cy0 = XO + cx * CW, YO + cy * CW
        mx0, my0 = int(np.floor(b["X0"] + x0 / SC)) - cx0, int(np.floor(b["Y0"] + y0 / SC)) - cy0
        mx1, my1 = int(np.ceil(b["X0"] + x1 / SC)) - cx0, int(np.ceil(b["Y0"] + y1 / SC)) - cy0
        new = np.zeros((my1 - my0, mx1 - mx0, 3), np.uint8)
        img = np.asarray(Image.open(f).convert("RGB"))
        a0, b0 = max(mx0, 0), max(my0, 0)
        a1, b1 = min(mx1, CW), min(my1, CW)
        new[b0 - my0:b1 - my0, a0 - mx0:a1 - mx0] = img[b0:b1, a0:a1]
        new = np.repeat(np.repeat(new, SC, 0), SC, 1)[: y1 - y0, : x1 - x0]   # as old_crop is cut in site_crop
        old = np.asarray(Image.open(src / f"old_{n}.png").convert("RGB"))
        if old.shape[:2] == new.shape[:2] and (old == new).all():
            continue                                    # unchanged
        R = Image.open(src / f"ref_{n}.png")
        flip = rng.random() < 0.5
        A, B = (new, old) if flip else (old, new)
        order[n] = "new_is_A" if flip else "new_is_B"
        h, w = R.height, R.width
        cell = Image.new("RGB", (3 * w + 12, h + 16), (24, 24, 28))
        from PIL import ImageDraw
        for k, (im, lab) in enumerate(((R, "R"), (Image.fromarray(A), "A"), (Image.fromarray(B), "B"))):
            cell.paste(im.crop((0, 0, w, h)), (k * (w + 6), 16))
            ImageDraw.Draw(cell).text((k * (w + 6) + 3, 2), lab, fill=(255, 255, 0))
        p = rd / f"cmp_{n}.png"
        cell.save(p)
        items.append((n, str(p)))
    recs = SH.pack(items, rd, "cmp")
    (rd / "cmp_sheets.json").write_text(json.dumps(recs, indent=1))
    (rd / "cmp_order.json").write_text(json.dumps(order))
    print("changed sites", len(items), "sheets", len(recs))


def cmp_prompt(run, model):
    rd = G.GW / "vision" / run
    recs = json.loads((rd / "cmp_sheets.json").read_text())
    out = rd / f"cmp_out_{model}.jsonl"
    txt = (CMP_RUBRIC + "\n\nSheets (read each image file):\n" + "\n".join(r["path"] for r in recs) +
           "\n\nCells per sheet: " + "; ".join(f"{Path(r['path']).name}: {sorted(int(c) for c in r['cells'])}" for r in recs) +
           f"\n\nWrite all lines to {out}.")
    (rd / f"cmp_prompt_{model}.txt").write_text(txt)
    print(rd / f"cmp_prompt_{model}.txt")


def cmp_ingest(run, model):
    rd = G.GW / "vision" / run
    recs = json.loads((rd / "cmp_sheets.json").read_text())
    order = json.loads((rd / "cmp_order.json").read_text())
    cmap = {(Path(r["path"]).name, int(c)): n for r in recs for c, n in r["cells"].items()}
    res = {}
    for line in (rd / f"cmp_out_{model}.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        v = json.loads(line)
        n = cmap[(Path(v["sheet"]).name, int(v["cell"]))]
        b = v["better"]
        res[n] = "same" if b == "same" else ("new" if (b == "A") == (order[n] == "new_is_A") else "old")
    (rd / "verdicts.json").write_text(json.dumps(res, indent=1))
    from collections import Counter
    print(Counter(res.values()), "missing", sorted(set(order) - set(res), key=int))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "measure":
        a = [int(x) for x in sys.argv[2:]]
        for cx, cy in zip(a[::2], a[1::2]):
            o = measure(cx, cy)
            print(cx, cy, len(o), "solids", flush=True)
    elif cmd == "sheets":
        sheets(sys.argv[2])
    elif cmd == "prompt":
        prompt(sys.argv[2], sys.argv[3])
    elif cmd == "ingest":
        ingest(sys.argv[2], sys.argv[3])
    elif cmd == "cmp_sheets":
        cmp_sheets(sys.argv[2], sys.argv[3])
    elif cmd == "cmp_prompt":
        cmp_prompt(sys.argv[2], sys.argv[3])
    elif cmd == "cmp_ingest":
        cmp_ingest(sys.argv[2], sys.argv[3])
