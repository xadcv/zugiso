"""Facade records (vision fields + Python colour) -> renderer parameters (render.grid_row keys).

    uv run --no-project python -I g3dt/mapping.py OUT.json RES.json [RES.json ...]

RES files are ingested vision results ({bkey: record}); crop stats come from WORK/g3dt/crops/*/stats.json.
A field is used only when its confidence is >= CONF; a record gets a grid only when storeys, bays and window are
all usable; otherwise it gets its colour ramp only (if the triage said clear or smeared), or nothing."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent)]
import colour as C  # noqa: E402
import gcommon as G  # noqa: E402

CONF = 0.5
RAMP_DE = 8.0       # change a wall ramp only when the measured colour is this close (dE2000) to it
READ_CONF = 0.7      # sonnet "clear" at >= 0.7: opus agrees 78 % (100 % at >= 0.8) on the calibration
SHUTTER = dict(green="shutter", grey_white="w_shutw", brown="wood", red="w_crimson", blue="p_lblue", other="w_shutg")
SIGN = dict(red="w_crimson", orange="sign", blue="p_blue", green="w_sign", yellow="p_yellow", white="white",
            black="ink", other="p_magenta", none="w_signb")
WALL = dict(white="w_white", cream="w_cream", yellow="w_ochre", ochre="w_gold", salmon="w_salmon", red="w_crimson",
            brick="w_brick", light_grey="w_grey", concrete="w_conc", stone="w_stone", blue_grey="w_blue",
            green="w_green", aqua="w_aqua", petrol="w_petrol", brown_wood="w_wood", natural_wood="w_larch",
            dark="w_dark", glass="w_glass")
# window class -> (width as share of bay, cap m), (height as share of floor), sill (m)
WIN = dict(small=(0.38, 1.2, 0.45, 0.95), medium=(0.50, 1.6, 0.52, 0.9), large=(0.65, 2.6, 0.62, 0.7),
           ribbon=(1.0, 99, 0.42, 0.95), glass_wall=(1.0, 99, 0.9, 0.15), few=(0.0, 0.9, 0.0, 1.4))


def _face_top():
    f = np.load(G.GW / "faces.npz")
    return {(str(k), str(i)): float(z) for k, i, z in zip(f["bkey"], f["face_id"], f["zmax"])}


def stats_all():
    out = {}
    for p in sorted((G.GW / "crops").glob("*/stats.json")):
        for r in json.loads(p.read_text()):
            out.setdefault(r["bkey"], r)
    return out


_BMIN = {}


def _base(solid):
    if not _BMIN:
        _BMIN["z"] = np.load(G.PIPE / ".work/bldg.npz")["bmin"][:, 2].astype(np.float64)
    return float(_BMIN["z"][solid])


def grid_of(v, st, ftop):
    """v: vision record (fields + conf), st: crop stats. Returns (grid dict or None, notes)."""
    cf = v.get("conf", {})
    ok = lambda k: cf.get(k, 0.0) >= CONF and v.get(k) is not None
    if v.get("readable") != "clear" or cf.get("readable", 0.0) < READ_CONF:
        return None, "unreadable"
    if not (ok("storeys") and ok("bays") and ok("window")):
        return None, "low_conf"
    gz = st["gz"]
    mf = st.get("main_face") or {}
    top = ftop.get((st["bkey"], mf.get("face_id")))
    H = max((top - gz) if top is not None else 0.0, 0.85 * st["wall_top_above_ground"])
    H = max(H, 2.6)
    s = max(1, int(v["storeys"]))
    L = float(mf.get("length") or max(st.get("cam_face_lengths") or [8.0]))
    gr = v.get("ground") if ok("ground") else "same"
    g = {"z0": round(max(0.0, gz - _base(st["solid"])), 2)}
    gfh = 0.0
    if gr in ("shop", "lobby_glass", "arcade") and s >= 2:
        gfh = float(np.clip(H / s + 0.6, 3.4, 4.6))
    fh = float(np.clip((H - gfh) / max(1, s - (1 if gfh else 0)), 2.7, 4.8))
    win_cls = v["window"]
    bay = float(np.clip(L / max(1, int(v["bays"])), 1.4, 8.0))
    if win_cls == "few":
        bay = max(bay, 4.0)
    ws, cap, hs, sill = WIN[win_cls]
    if win_cls in ("ribbon", "glass_wall"):
        win = bay - 0.22
    elif win_cls == "few":
        win = cap
    else:
        win = min(ws * bay, cap)
    win = float(np.clip(win, 0.5, bay - 0.2))
    wh = hs * fh if win_cls != "few" else 0.9
    wh = float(np.clip(wh, 0.6, fh - 0.3))
    sill = float(min(sill, fh - wh - 0.15))
    g.update(bay=round(bay, 2), win=round(win, 2), floor=round(fh, 2), sill=round(max(sill, 0.05), 2),
             wh=round(wh, 2), ground=round(gfh, 2))
    if win_cls == "glass_wall" or (ok("material") and v["material"] == "glass"):
        g.update(mode=1, glass="w_glass")
    if win_cls == "ribbon":
        g["band"] = 0.3
    if gr == "arcade":
        g["pier_ramp"] = None
    if gr in ("garage", "closed"):
        g["ground_ramp"] = "w_conc"
    elif st.get("ground_dE", 0) > 12 and st.get("ground_lab") and gr not in ("shop", "lobby_glass"):
        g["ground_ramp"] = C.nearest_ramp(np.array(st["ground_lab"]))[0]
    if ok("shutters") and v["shutters"] in SHUTTER and win_cls in ("small", "medium"):
        g["shutter"] = SHUTTER[v["shutters"]]
    if ok("material") and v["material"] == "half_timber":
        g["timber"] = True
    if ok("sign") and v["sign"] != "none":
        col = v.get("sign_colour") if cf.get("sign_colour", 0) >= CONF else "none"
        g["sign"] = SIGN.get(col, "w_signb")
        if v["sign"] in ("top", "both") and H > 6:
            g.update(sign_z=round(H - 1.5, 2), sign_h=1.0)
        else:
            g.update(sign_z=round(gfh if gfh else fh - 0.75, 2), sign_h=0.65)
    return {k: x for k, x in g.items() if x is not None}, "grid"


def build(res_files, triage=None):
    st_all = stats_all()
    ftop = _face_top()
    recs = []
    vis = {}
    for f in res_files:
        model = Path(f).stem.split("_", 1)[1]
        for r in json.loads(Path(f).read_text()):
            vis[r["bkey"]] = dict(r, model=model)
    tri = json.loads(Path(triage).read_text()) if triage else {}
    keys = set(vis)
    for k in sorted(keys):
        st = st_all.get(k)
        if st is None or st.get("handmade"):
            continue
        v = vis.get(k)
        grid, why = grid_of(v, st, ftop) if v else (None, "no_extract")
        ramp = None
        if v and v.get("readable") in ("clear", "smeared"):
            if "wall_colour" in v and v["conf"].get("wall_colour", 0) >= CONF:
                ramp = WALL[v["wall_colour"]]       # the vision model names the colour (the textures are desaturated)
            elif "wall_colour" not in v and (st.get("ramp_dE") or 99) <= RAMP_DE:
                ramp = st.get("ramp")               # older records: Python's nearest ramp, only on a close match
        if grid is None and ramp is None:
            recs.append(dict(bkey=k, usable=False, why=why if why != "unreadable" else v.get("readable")))
            continue
        recs.append(dict(bkey=k, usable=True, grid=grid, ramp=ramp, ramp_dE=st.get("ramp_dE"),
                         why=why, source=(v or {}).get("model"), copyright="Google",
                         conf=(v or {}).get("conf")))
    return recs


if __name__ == "__main__":
    out = Path(sys.argv[1])
    args = sys.argv[2:]
    tri = None
    if "--triage" in args:
        i = args.index("--triage"); tri = args[i + 1]; del args[i:i + 2]
    recs = build(args, tri)
    out.write_text(json.dumps(dict(version=1, source="Google Photorealistic 3D Tiles (parameters only)",
                                   records=recs), indent=0))
    from collections import Counter
    print(len(recs), Counter(r["why"] for r in recs))
