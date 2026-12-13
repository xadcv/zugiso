"""Kulturpunkte churches: vision record + Python measurements -> facades_g3dt.json records.

    uv run --no-project python -I g3dt/churches_map.py RUN MODEL [--verdicts RUN2] [--write]

Per site whose red outline the vision model confirms as a church, chapel or convent (building_ok yes or unsure):
  - wall ramp from the vision "walls" category (the earlier decision: wall colour from the vision model), the
    measured Google wall ramp for "other" when within dE 10;
  - facade style 7 (church: tall arched windows) for a church or chapel built before 1950, style 1 (old punched
    windows with shutters) for a convent or house before 1900; modern churches keep their style;
  - roof colours by height: the nave roof below z_split and the tower roof or ridge turret above it, from the
    vision categories; "other" falls back to the measured Google roof ramp when within dE 12. A solid tagged
    "Sakraler Turm" takes the tower roof throughout.
Each record replaces the facade pass's record for the same building key (grid dropped: a church gets no office
grid). With --verdicts, a site is dropped where the check said old; a site with no verdict (its render was identical
to today's map, so nothing was compared) is written. Known limit: z_split takes the highest roof vertex more than
TIP_R from the tip as the nave ridge; on a short nave that vertex can be an eave corner, and twin spires defeat it.
"""
import json
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]  # python -I

import gcommon as G  # noqa: E402
from churches import targets  # noqa: E402

WALL = {"white": "w_white", "cream": "w_cream", "ochre": "w_ochre", "pink": "w_salmon", "grey_render": "w_grey",
        "grey_stone": "w_stone", "brick": "w_brick", "concrete": "w_conc"}
ROOF = {"red_tiles": "r_red", "brown_tiles": "r_brown", "dark_tiles": "r_maroon", "slate_grey": "r_slate",
        "copper_green": "r_copper", "metal_grey": "r_slate", "dark": "r_slate"}


def build(run, model, verdicts=None):
    v = json.loads((G.GW / "vision" / run / f"results_{model}.json").read_text())
    meas = {}
    for f in (G.GW / "churches").glob("*.json"):
        meas.update(json.loads(f.read_text()))
    out, log = [], []
    for t in targets():
        n = str(t["n"])
        r = v.get(n)
        if r is None:
            log.append((n, t["title"], "no vision record"))
            continue
        if r["building_ok"] == "no":
            log.append((n, t["title"], "outline is not a church: " + r["kind"]))
            continue
        if r["building_ok"] == "unsure" and r["conf"] == "low":
            log.append((n, t["title"], "building not seen clearly (unsure, low confidence)"))
            continue
        if verdicts is not None and verdicts.get(n) == "old":
            log.append((n, t["title"], "old render kept (old-vs-new check)"))
            continue
        for s in t["solids"]:
            m = meas.get(str(s["egid"]), {})
            rec = dict(bkey=str(s["egid"]), usable=True, src="kulturpunkte", site=t["n"], grid=None)
            w = WALL.get(r["walls"])
            if w is None and m.get("wall", {}).get("dE", 99) <= 10:
                w = m["wall"]["ramp"]
            if w:
                rec["ramp"] = w
            pre1950 = r["era"] in ("before_1900", "1900_1950")
            if r["kind"] in ("church", "chapel") and pre1950:
                rec["style"] = 7
            elif r["kind"] == "convent_or_house" and r["era"] == "before_1900":
                rec["style"] = 1

            def roof(cat, part):
                x = ROOF.get(cat)
                if x is None and cat not in ("flat", "none") and m.get(part, {}).get("dE", 99) <= 12:
                    x = m[part]["ramp"]
                return x
            nave, tower = roof(r["nave_roof"], "roof"), roof(r["tower_roof"], "tower_roof")
            zs = m.get("z_split")
            bands = []
            if m.get("tower_solid"):
                if tower:
                    bands.append([tower, None, None])
            else:
                if nave:
                    bands.append([nave, None, zs])
                if tower and zs is not None and r["tower"] != "none":
                    bands.append([tower, zs, None])
            if bands:
                rec["roof"] = bands
            rec["vision"] = {k: r[k] for k in ("kind", "walls", "nave_roof", "tower", "tower_roof_shape", "tower_roof",
                                               "windows", "era", "conf")}
            out.append(rec)
        log.append((n, t["title"], "ok"))
    return out, log


def write(recs):
    f = G.PIPE / "facades_g3dt.json"
    doc = json.loads(f.read_text())
    keys = {r["bkey"] for r in recs}
    doc["records"] = [r for r in doc["records"] if r["bkey"] not in keys] + recs
    f.write_text(json.dumps(doc, indent=0, ensure_ascii=False))


if __name__ == "__main__":
    run, model = sys.argv[1], sys.argv[2]
    ver = None
    if "--verdicts" in sys.argv:
        ver = json.loads((G.GW / "vision" / sys.argv[sys.argv.index("--verdicts") + 1] / "verdicts.json").read_text())
    recs, log = build(run, model, ver)
    for n, title, why in log:
        if why != "ok":
            print(n, title, "-", why)
    from collections import Counter
    print("records", len(recs), "sites ok", sum(1 for x in log if x[2] == "ok"),
          "styles", Counter(r.get("style") for r in recs), "walls", Counter(r.get("ramp") for r in recs).most_common(),
          "roof bands", sum(len(r.get("roof", [])) for r in recs))
    if "--write" in sys.argv:
        write(recs)
        print("written", G.PIPE / "facades_g3dt.json")
