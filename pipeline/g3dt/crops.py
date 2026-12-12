"""Per-building crops and Python measurements from a reference chunk (ref.py).

For every solid whose plan centre projects into the chunk proper (not the margin) and that has no hand-made
facade: the visible wall pixels (swisstopo wall pixel of this solid, Google surface within 1.5 m in front of or
behind it, not vegetation-green), the wall colour, the ground-storey colour, the wall height above ground, and two
crops of one frame: the Google reference with the solid's outline in red, and today's map (public/tiles/0,
upscaled to the reference scale).

Python verdicts: too_small (< MIN_PX visible wall pixels), hidden (> 60 % of wall pixels occluded); the rest go to
triage. Output WORK/g3dt/crops/<cx>_<cy>/<bkey>.png, <bkey>_old.png and stats.json (list of records).

    uv run --no-project python -I g3dt/crops.py CX CY [...]
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]  # python -I

import colour as C  # noqa: E402
import faces as F  # noqa: E402
import gcommon as G  # noqa: E402
from common import E0, KH, N0, S, VIEW  # noqa: E402
from ref import CW, MARGIN, SC  # noqa: E402

MIN_PX = 500          # ~13 m2 of visible wall at 2x
MAX_OCC = 0.60
MAX_BEHIND = 0.50     # share of wall pixels where the Google surface lies > 1.5 m behind the wall (window +-1.5 m after the wall registration in ref.py): no 3D building
REG_MIN = 0.40        # chunk registration: share of roof cells within 0.3 m; below it the chunk has no usable 3D mesh
PAD = 12
TILES = G.PIPE.parent / "public/tiles/0"


def handmade_keys(keys, bmin, bmax):
    """Building keys with a hand-made facade or colour (sites.*, render.LANDMARK, sites.NO_EGID stand-ins)."""
    import p0_spec
    import sites
    hm = {str(e) for e in p0_spec.landmark_egids()}
    c = 0.5 * (bmin[:, :2] + bmax[:, :2]) + [E0, N0]
    for _, (E, N) in sites.NO_EGID.items():
        for i in np.nonzero(np.hypot(c[:, 0] - E, c[:, 1] - N) < 3.0)[0]:
            hm.add(keys[i])
    return hm


def pixel_height(py, px, dep, X0, Y0):
    """World height of reference pixels from screen position and view depth."""
    y = (py + 0.5) / SC + Y0
    V0, V2 = VIEW[0], VIEW[2]
    return (dep + V0 * 2.0 * y / S) / (V2 - V0 * 2.0 * KH / S)


def old_crop(X0, Y0, x0, y0, x1, y1):
    """Today's map over the reference box (reference px), upscaled to the reference scale."""
    mx0, my0 = int(np.floor(X0 + x0 / SC)), int(np.floor(Y0 + y0 / SC))
    mx1, my1 = int(np.ceil(X0 + x1 / SC)), int(np.ceil(Y0 + y1 / SC))
    out = np.zeros((my1 - my0, mx1 - mx0, 3), np.uint8)
    XO, YO = -43008, -54272
    for ty in range((my0 - YO) // 512, (my1 - 1 - YO) // 512 + 1):
        for tx in range((mx0 - XO) // 512, (mx1 - 1 - XO) // 512 + 1):
            f = TILES / f"{tx}_{ty}.webp"
            if not f.exists():
                continue
            t = np.asarray(Image.open(f).convert("RGB"))
            gx0, gy0 = XO + tx * 512, YO + ty * 512
            ax0, ay0 = max(mx0, gx0), max(my0, gy0)
            ax1, ay1 = min(mx1, gx0 + 512), min(my1, gy0 + 512)
            if ax1 > ax0 and ay1 > ay0:
                out[ay0 - my0:ay1 - my0, ax0 - mx0:ax1 - mx0] = t[ay0 - gy0:ay1 - gy0, ax0 - gx0:ax1 - gx0]
    return np.repeat(np.repeat(out, SC, 0), SC, 1)


def measure(cx, cy, force=False):
    od = G.GW / "crops" / f"{cx}_{cy}"
    if (od / "stats.json").exists() and not force:
        return json.loads((od / "stats.json").read_text())
    od.mkdir(parents=True, exist_ok=True)
    r = np.load(G.GW / "ref" / f"{cx}_{cy}.npz")
    meta = json.loads(str(r["meta"]))
    X0, Y0 = meta["X0"], meta["Y0"]
    reg_ok = meta["reg"] is not None and meta["reg"]["share_0p3"] >= REG_MIN
    rgb, gd, sd, sid, kind, sface = r["rgb"], r["gdep"], r["sdep"], r["sid"], r["kind"], r["sface"]
    d = np.load(G.PIPE / ".work/bldg.npz")
    info = json.loads(str(d["info"]))
    bmin, bmax = d["bmin"].astype(np.float64), d["bmax"].astype(np.float64)
    keys = F.bkeys(info, d["bmin"], d["bmax"])
    hm = handmade_keys(keys, bmin, bmax)
    fc = F.build()
    c = 0.5 * (bmin + bmax)
    mx = S * (c[:, 0] - c[:, 1]) - X0
    my = -0.5 * S * (c[:, 0] + c[:, 1]) - KH * c[:, 2] - Y0
    core = (mx >= MARGIN) & (mx < MARGIN + CW) & (my >= MARGIN) & (my < MARGIN + CW)
    # pixel lists per solid
    flat = sid.ravel()
    order = np.argsort(flat, kind="stable")
    bounds = np.searchsorted(flat[order], np.arange(len(info) + 1))
    W = sid.shape[1]
    lab_all = None
    out = []
    for i in np.nonzero(core)[0]:
        pix = order[bounds[i]:bounds[i + 1]]
        if not len(pix):
            continue
        key = keys[i]
        rec = dict(bkey=key, solid=int(i), egid=info[i]["egid"], gklas=info[i]["gklas"], gbauj=info[i]["gbauj"],
                   art=info[i]["art"], handmade=key in hm)
        py, px = pix // W, pix % W
        w = kind.ravel()[pix] == 1
        wy, wx = py[w], px[w]
        g, s_ = gd[wy, wx], sd[wy, wx]
        col = rgb[wy, wx].astype(np.int32)
        veg = (col[:, 1] > col[:, 0] + 6) & (col[:, 1] > col[:, 2] + 6)
        behind = ~np.isfinite(g) | (g > s_ + 1.5)
        vis = ~behind & (g > s_ - 1.5) & ~veg
        rec.update(wall_px=int(w.sum()), vis_px=int(vis.sum()),
                   occluded=round(float(1 - vis.mean()), 3) if w.any() else 1.0,
                   behind=round(float(behind.mean()), 3) if w.any() else 1.0)
        gz = info[i].get("gz")
        gz = float(gz) if gz is not None and np.isfinite(gz) else float(bmin[i, 2])
        rec["gz"] = round(gz, 2)
        rec["wall_top_above_ground"] = round(float(bmax[i, 2] - gz), 2)
        cf = np.nonzero((fc["bidx"] == i) & fc["cam"])[0]
        if len(cf):
            j = cf[np.argmax(fc["area"][cf])]
            rec["main_face"] = dict(face_id=str(fc["face_id"][j]), length=round(float(fc["length"][j]), 1),
                                    az=round(float(fc["az"][j]), 1))
            rec["cam_face_lengths"] = sorted([round(float(x), 1) for x in fc["length"][cf]], reverse=True)[:6]
        if rec["handmade"]:
            rec["verdict"] = "handmade"
        elif not reg_ok:
            rec["verdict"] = "no_3d_chunk"
        elif rec["behind"] > MAX_BEHIND and w.sum() >= MIN_PX:
            rec["verdict"] = "no_mesh"
        elif rec["vis_px"] < MIN_PX:
            rec["verdict"] = "too_small"
        elif rec["occluded"] > MAX_OCC:
            rec["verdict"] = "hidden"
        else:
            rec["verdict"] = "triage"
        if rec["vis_px"] >= 50:
            vy, vx = wy[vis], wx[vis]
            lab = C.srgb_to_lab(rgb[vy, vx])
            L = lab[:, 0]
            lo, hi = np.percentile(L, 45), np.percentile(L, 97)
            m = (L >= lo) & (L <= hi)
            wl = np.median(lab[m], 0)
            rec["wall_lab"] = [round(float(x), 1) for x in wl]
            n1, d1, n2, d2 = C.nearest_ramp(wl)
            rec["ramp"], rec["ramp_dE"], rec["ramp2"], rec["ramp2_dE"] = n1, round(d1, 1), n2, round(d2, 1)
            hh = pixel_height(vy, vx, gd[vy, vx], X0, Y0) - gz
            gm = (hh > 0.3) & (hh < 3.2)
            if gm.sum() >= 40:
                gl = np.median(lab[gm & (L >= np.percentile(L[gm], 45))], 0)
                rec["ground_lab"] = [round(float(x), 1) for x in gl]
                rec["ground_dE"] = round(float(C.de2000(gl, wl)), 1)
            rec["dark_share"] = round(float(np.mean(L < 0.6 * np.median(L))), 3)
        if rec["verdict"] == "triage":
            y0, y1 = max(py.min() - PAD, 0), min(py.max() + PAD + 1, sid.shape[0])
            x0, x1 = max(px.min() - PAD, 0), min(px.max() + PAD + 1, W)
            crop = rgb[y0:y1, x0:x1].copy()
            msk = sid[y0:y1, x0:x1] == i
            e = np.zeros_like(msk)
            e[1:] |= msk[1:] != msk[:-1]
            e[:, 1:] |= msk[:, 1:] != msk[:, :-1]
            crop[e] = [255, 0, 0]
            Image.fromarray(crop).save(od / f"{key}.png")
            Image.fromarray((msk * 255).astype(np.uint8)).save(od / f"{key}_mask.png")
            Image.fromarray(old_crop(X0, Y0, x0, y0, x1, y1)).save(od / f"{key}_old.png")
            rec["box"] = [int(x0), int(y0), int(x1), int(y1)]
        out.append(rec)
    (od / "stats.json").write_text(json.dumps(out))
    return out


if __name__ == "__main__":
    from collections import Counter
    a = [int(x) for x in sys.argv[1:]]
    for cx, cy in zip(a[::2], a[1::2]):
        st = measure(cx, cy, force=True)
        v = Counter(r["verdict"] for r in st)
        dE = [r["ramp_dE"] for r in st if "ramp_dE" in r and r["verdict"] == "triage"]
        print(cx, cy, "solids", len(st), dict(v), "ramp dE p50/p75/p90",
              np.percentile(dE, [50, 75, 90]).round(1).tolist() if dE else None,
              "ramps", Counter(r.get("ramp") for r in st if r["verdict"] == "triage").most_common(8), flush=True)
