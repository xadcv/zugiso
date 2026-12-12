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


class Faces:
    """Wall faces of every building (faces.npz) and the terrain in front of them (dtm2)."""

    def __init__(self):
        f = np.load(G.GW / "faces.npz")
        self.f = {k: f[k] for k in ("bkey", "face_id", "nE", "nN", "midE", "midN", "zmin", "zmax", "length", "area", "cam")}
        self.by = {}
        for i, k in enumerate(self.f["bkey"]):
            self.by.setdefault(str(k), []).append(i)
        self._dtm = None

    def ground(self, i):
        """Lowest terrain 1.5 m in front of face i at 15, 50 and 85 % of its length (bilinear on the 2 m DTM): the
        downhill end, where the facade shows all its storeys."""
        if self._dtm is None:
            from prep import dtm_at
            from fetch_rasters import open_mm
            self._dtm, self._at = open_mm("dtm2"), dtm_at
        f = self.f
        t = np.array([-0.35, 0.0, 0.35]) * f["length"][i]
        E = f["midE"][i] + 1.5 * f["nE"][i] - f["nN"][i] * t
        N = f["midN"][i] + 1.5 * f["nN"][i] + f["nE"][i] * t
        return float(np.min(self._at(self._dtm, E, N)))

    def _tris(self):
        if not hasattr(self, "_tf"):
            d = np.load(G.PIPE / ".work/bldg.npz")
            self._V, self._T = d["verts"], d["tris"]
            tf = np.load(G.GW / "tri_face.npy")
            o = np.argsort(tf, kind="stable")
            self._tf_o, self._tf_s = o, tf[o]
            self._tf = True
        return self._V, self._T

    def top_profile(self, i, step=0.5):
        """Median over 0.5 m bins along face i of the highest wall point in the bin (absolute z), from points
        sampled on its triangles. On a gable end this is the gable's mid height; on an eaves face, the eaves."""
        V, T = self._tris()
        a, b = np.searchsorted(self._tf_s, [i, i + 1])
        tri = T[self._tf_o[a:b]]
        if len(tri) == 0:
            return None
        P = V[tri].astype(np.float64)                     # (m, 3, 3)
        w = np.array([(p, q, 1 - p - q) for p in np.linspace(0, 1, 7) for q in np.linspace(0, 1, 7) if p + q <= 1])
        S = np.einsum("kj,mjc->mkc", w, P).reshape(-1, 3)
        u = -self.f["nN"][i] * S[:, 0] + self.f["nE"][i] * S[:, 1]
        bins = np.floor((u - u.min()) / step).astype(int)
        top = np.full(bins.max() + 1, -np.inf)
        np.maximum.at(top, bins, S[:, 2])
        return float(np.median(top[np.isfinite(top)]))

    def wall(self, bkey, face_id=None):
        """(length, wall top, ground in front) of face face_id (the crop's main face: the one the model saw), else
        of the building's longest camera-facing face; None if there is none."""
        idx = [i for i in self.by.get(bkey, []) if self.f["cam"][i]]
        hit = [i for i in self.by.get(bkey, []) if self.f["face_id"][i] == face_id]
        if hit:
            idx = hit
        if not idx:
            return None
        i = max(idx, key=lambda j: self.f["length"][j])
        top = self.top_profile(i)
        if top is None:
            return None
        return float(self.f["length"][i]), top, self.ground(i)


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


WIN_CONF = 0.7      # window class: sonnet vs opus kappa 0.32 on the gated set; below this use "medium"
RAMP_CONF = 0.7     # a smeared facade keeps its colour only at this wall_colour confidence
CREAM_MIN_B = 4.0   # vision "cream" stays cream only if the measured wall b* (crops.py, CIELAB) is at least this;
                    # below it the c1+c2 checks lost 157 old vs 102 new on w_cream, above it won 84 new vs 41 old
FH_MIN, FH_MAX = 2.4, 4.8
EAVE_GAP = 0.25     # top window row ends at least this far under the wall top


def grid_of(v, st, faces, notes=None):
    """v: vision record (fields + conf), st: crop stats, faces: Faces. Returns (grid dict or None, why).
    notes (a Counter) counts rows that do not fit under the wall top even after shrinking sill and window."""
    cf = v.get("conf", {})
    ok = lambda k, c=CONF: cf.get(k, 0.0) >= c and v.get(k) is not None
    if v.get("readable") != "clear" or cf.get("readable", 0.0) < READ_CONF:
        return None, "unreadable"
    if not (ok("storeys") and ok("bays")):
        return None, "low_conf"
    w = faces.wall(st["bkey"], (st.get("main_face") or {}).get("face_id"))
    if w is None:
        return None, "no_face"
    L, top, gz = w
    L = max([L] + list(st.get("cam_face_lengths") or []))
    H = max(top - gz, 2.6)
    s = max(1, int(v["storeys"]))
    gr = v.get("ground") if ok("ground") else "same"
    g = {"z0": round(max(0.0, gz - _base(st["solid"])), 2)}
    gfh = 0.0
    if gr in ("shop", "lobby_glass", "arcade") and s >= 2:
        gfh = float(np.clip(H / s + 0.6, 3.4, 4.6))
    n_up = max(1, s - (1 if gfh else 0))
    fit = max(1, int((H - gfh - EAVE_GAP - 0.75) / FH_MIN) + 1)   # rows whose window (sill + 0.6 m) fits at FH_MIN
    if fit < n_up:
        n_up = fit
        if notes is not None:
            notes["storeys_cut"] += 1
    fh = float(np.clip((H - gfh) / n_up, FH_MIN, FH_MAX))
    win_cls = v["window"] if ok("window", WIN_CONF) else "medium"
    bay = float(np.clip(L / max(1, int(v["bays"])), 1.4, 8.0))
    if win_cls == "few":
        bay = max(bay, 4.0)
    ws, cap, hs, sill = WIN[win_cls]
    if win_cls in ("ribbon", "glass_wall"):
        share = 1.0 - 0.22 / bay
    elif win_cls == "few":
        share = cap / bay
    else:
        share = min(ws, cap / bay)
    share = float(np.clip(share, 0.5 / bay, 1.0 - 0.2 / bay))
    wh = hs * fh if win_cls != "few" else 0.9
    wh = float(np.clip(wh, 0.6, fh - 0.3))
    sill = float(max(0.05, min(sill, fh - wh - 0.15)))
    # the top row must end under the wall top: shrink the sill, then the window
    room = H - EAVE_GAP - gfh - (n_up - 1) * fh
    if sill + wh > room:
        sill = max(0.05, room - wh)
        if sill + wh > room:
            wh = max(0.6, room - sill)
        if notes is not None:
            notes["rowfit_shrunk"] += 1
            if sill + wh > room + 1e-6:
                notes["rowfit_fail"] += 1
    g.update(bay=round(bay, 2), win=round(share * bay, 2), win_share=round(share, 3), floor=round(fh, 2),
             sill=round(sill, 2), wh=round(wh, 2), ground=round(gfh, 2))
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
    from collections import Counter
    st_all = stats_all()
    faces = Faces()
    notes = Counter()
    recs = []
    vis = {}
    for f in res_files:
        model = Path(f).stem.split("_", 1)[1]
        for r in json.loads(Path(f).read_text()):
            vis[r["bkey"]] = dict(r, model=model)
    tri = json.loads(Path(triage).read_text()) if triage else {}
    keys = set(vis)
    c2w = set()
    for k in sorted(keys):
        st = st_all.get(k)
        if st is None or st.get("handmade"):
            continue
        v = vis.get(k)
        grid, why = grid_of(v, st, faces, notes) if v else (None, "no_extract")
        ramp = None
        if v and v.get("readable") in ("clear", "smeared"):
            need = CONF if (v["readable"] == "clear" and v["conf"].get("readable", 0) >= READ_CONF) else RAMP_CONF
            if "wall_colour" in v and v["conf"].get("wall_colour", 0) >= need:
                ramp = WALL[v["wall_colour"]]       # the vision model names the colour (the textures are desaturated)
                if ramp == "w_cream" and "wall_lab" in st and st["wall_lab"][2] < CREAM_MIN_B:
                    ramp = "w_white"
                    notes["cream_to_white"] += 1
                    c2w.add(k)
            elif "wall_colour" not in v and (st.get("ramp_dE") or 99) <= RAMP_DE:
                ramp = st.get("ramp")               # older records: Python's nearest ramp, only on a close match
        if grid is None and ramp is None:
            recs.append(dict(bkey=k, usable=False, why=why if why != "unreadable" else v.get("readable")))
            continue
        recs.append(dict(bkey=k, usable=True, grid=grid, ramp=ramp, ramp_dE=st.get("ramp_dE"),
                         why=why, source=(v or {}).get("model"), copyright="Google",
                         conf=(v or {}).get("conf")))
    # old-versus-new verdicts (compare.py): a record that lost to today's facade is dropped
    # c1 and c2 judged cream facades that the CREAM_MIN_B rule now draws white: those verdicts are stale
    ver = {}
    for f in sorted((G.GW / "vision").glob("*/verdicts_sonnet.json")):
        stale = c2w if f.parent.name in ("c1", "c2") else set()
        ver.update({k: v for k, v in json.loads(f.read_text()).items() if k not in stale})
    for r in recs:
        v = ver.get(r["bkey"])
        if v is not None and r.get("usable"):
            r["check"] = v
            if v == "old":
                r["usable"] = False
                notes["lost_compare"] += 1
    (G.GW / "cream_to_white.json").write_text(json.dumps(sorted(c2w)))
    print("mapping notes:", dict(notes))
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
