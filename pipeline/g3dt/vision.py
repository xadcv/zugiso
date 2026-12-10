"""Vision jobs on contact sheets: frozen rubrics, schema validation, batching, ingestion.

    uv run --no-project python -I g3dt/vision.py sheets RUN TASK CHUNKS... [--sample N] [--only-readable]
    uv run --no-project python -I g3dt/vision.py prompt RUN MODEL      # writes one prompt file per batch of 20 sheets
    uv run --no-project python -I g3dt/vision.py ingest RUN MODEL      # validates the JSON lines, lists missing cells

TASK is triage or extract. Sheets carry cell indices only; the index -> building key map stays in
WORK/g3dt/vision/<RUN>/sheets_map.json. Subagents write JSON lines to WORK/g3dt/vision/<RUN>/out_<MODEL>_<batch>.jsonl.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]  # python -I

import gcommon as G  # noqa: E402
import sheets as SH  # noqa: E402

VD = G.GW / "vision"
BATCH = 20

TRIAGE_ENUM = {"readable": ["clear", "trees", "smeared", "wrong_outline", "too_small"]}
EXTRACT_ENUM = {
    "readable": ["clear", "trees", "smeared", "wrong_outline", "too_small"],
    "attic": ["none", "dormers", "roof_windows", "attic_storey"],
    "window": ["small", "medium", "large", "ribbon", "glass_wall", "few"],
    "ground": ["same", "shop", "arcade", "garage", "closed", "lobby_glass"],
    "shutters": ["none", "green", "grey_white", "brown", "red", "blue", "other"],
    "balconies": ["none", "some", "every_floor", "loggias"],
    "material": ["render", "stone", "brick", "timber", "half_timber", "concrete", "glass", "metal_panel"],
    "sign": ["none", "ground", "top", "both"],
    "wall_colour": ["white", "cream", "yellow", "ochre", "salmon", "red", "brick", "light_grey", "concrete",
                    "stone", "blue_grey", "green", "aqua", "petrol", "brown_wood", "natural_wood", "dark", "glass"],
    "sign_colour": ["none", "red", "blue", "green", "yellow", "orange", "white", "black", "other"],
}
EXTRACT_INT = {"storeys": (1, 40), "bays": (1, 60)}
EXTRACT_FIELDS = list(EXTRACT_INT) + list(EXTRACT_ENUM)

COMMON = """You read contact sheets of 3D aerial views of buildings in a Swiss town, seen from the south-west and
above (about 30 degrees down). Each sheet is a grid of cells; the yellow number in a cell's top-left corner is
its index. In each cell one building is outlined in thin red: describe only that building, only from what you
see in the image. The imagery is a photogrammetric mesh, so it can be soft or melted in places. Do not guess names,
owners or uses. Empty cells (dark, no image) do not exist: skip them."""

TRIAGE_RUBRIC = COMMON + """

Task: say for each cell whether the walls of the outlined building that face the viewer can be read. The cells are
enlarged, so judge what you see, not the building's size. Check the labels in this order and take the first that fits:
- wrong_outline: the red outline does not sit on one building (it covers mostly empty ground, or it cuts across
  several buildings so that no single wall inside it belongs to the outlined one).
- trees: trees or other objects cover more than half of the visible walls.
- clear: on at least one wall inside or touching the outline you can count the window rows (storeys) and see the
  window columns, even if the image is soft. This is the normal case for a house or block whose wall shows.
- smeared: walls show but are melted or blurred so that the storeys cannot be counted.
- too_small: only the roof shows and the walls are a thin strip in which no window can be seen.
Give a confidence 0-1 that your label is right.

Output one JSON object per cell, one per line, no other text:
{"sheet": "<sheet name>", "cell": <int>, "readable": "<label>", "conf": <0-1>}"""

EXTRACT_RUBRIC = COMMON + """

Task: describe the facade of the outlined building on the walls that face the viewer. Fields:
- readable: clear (on at least one wall you can count the storeys and see the window columns, even if the image is
  soft) | trees (trees or other objects cover more than half of the visible walls) | smeared (walls show but are
  melted so the storeys cannot be counted) | wrong_outline (the red outline does not sit on one building) |
  too_small (only the roof shows; no window can be seen on the walls). If readable is not clear, still fill the
  other fields with your best guess and give them low confidence.
- storeys (int): full storeys above the ground on its tallest visible wall, counting the ground storey, not counting
  rooms in the roof.
- attic: none | dormers (windows standing out of a pitched roof) | roof_windows (flat windows in the roof plane) |
  attic_storey (a set-back or lower top storey on a flat roof).
- bays (int): number of window columns on the longest visible wall.
- window: small (punched, clearly narrower than the wall between them) | medium (punched, about as wide as the wall
  between them) | large (punched, wider than the wall between them) | ribbon (continuous horizontal window bands) |
  glass_wall (the wall is mostly glass) | few (very few windows, e.g. barn, hall, garage).
- ground: same (ground storey looks like the storeys above) | shop (large glazed shop fronts) | arcade (an open
  covered walkway with pillars) | garage (garage doors) | closed (blank wall or plinth) | lobby_glass (glazed but
  not a shop, e.g. an office entrance hall).
- shutters: none | green | grey_white | brown | red | blue | other (folding shutters beside the windows).
- balconies: none | some | every_floor (a balcony or terrace on most storeys) | loggias (recessed balconies).
- material: render | stone | brick | timber | half_timber | concrete | glass | metal_panel (the main wall surface).
- wall_colour: the main colour of the wall surface (not windows, not roof), judged as paint in daylight; the
  imagery is often hazy and bluish in shade, so correct for that: white | cream (off-white, beige) | yellow |
  ochre (golden yellow-brown) | salmon (pink, peach) | red | brick (red-brown brick) | light_grey | concrete
  (mid grey) | stone (warm grey natural stone) | blue_grey | green | aqua (pale blue-green) | petrol (dark
  blue-green) | brown_wood | natural_wood (light timber) | dark (anthracite, black) | glass (the wall is glass).
- sign: none | ground (a sign or lettering band above the ground storey) | top (lettering near the roof) | both.
- sign_colour: none | red | blue | green | yellow | orange | white | black | other (the sign's main colour; none if
  sign is none).
For every field give a confidence 0-1 in "conf". Be honest: low confidence where the image is soft.

Output one JSON object per cell, one per line, no other text:
{"sheet": "<sheet name>", "cell": <int>, "readable": "...", "storeys": <int>, "attic": "...", "bays": <int>, "window": "...",
 "ground": "...", "wall_colour": "...", "shutters": "...", "balconies": "...", "material": "...", "sign": "...", "sign_colour": "...",
 "conf": {"readable": <0-1>, "storeys": <0-1>, "attic": <0-1>, "bays": <0-1>, "window": <0-1>, "ground": <0-1>, "wall_colour": <0-1>, "shutters": <0-1>,
          "balconies": <0-1>, "material": <0-1>, "sign": <0-1>, "sign_colour": <0-1>}}"""

AGENT = """{rubric}

Read these {n} sheet images with the Read tool, one at a time, in this order:
{paths}

The sheet name is the file name without ".png". Write all your JSON lines (one per non-empty cell of every sheet)
to the file {out} with the Write tool, and nothing else in that file. Do not open any other file. Your final reply
is only the path of the file you wrote."""


def validate(o, task, names):
    """Return a cleaned record or None."""
    if not isinstance(o, dict) or o.get("sheet") not in names:
        return None
    c = o.get("cell")
    if not isinstance(c, int) or str(c) not in names[o["sheet"]]:
        return None
    if task == "triage":
        if o.get("readable") not in TRIAGE_ENUM["readable"]:
            return None
        cf = o.get("conf")
        if not isinstance(cf, (int, float)) or not 0 <= cf <= 1:
            return None
        return dict(sheet=o["sheet"], cell=c, readable=o["readable"], conf=float(cf))
    r = dict(sheet=o["sheet"], cell=c)
    cf = o.get("conf")
    if not isinstance(cf, dict):
        return None
    for k, (lo, hi) in EXTRACT_INT.items():
        v = o.get(k)
        if not isinstance(v, int) or isinstance(v, bool) or not lo <= v <= hi:
            return None
        r[k] = v
    for k, en in EXTRACT_ENUM.items():
        if o.get(k) not in en:
            return None
        r[k] = o[k]
    if r["sign"] == "none":
        r["sign_colour"] = "none"
    conf = {}
    for k in EXTRACT_FIELDS:
        v = cf.get(k)
        if not isinstance(v, (int, float)) or not 0 <= v <= 1:
            return None
        conf[k] = float(v)
    r["conf"] = conf
    return r


def make_sheets(run, task, chunks, sample=None, only=None, triage_run=None):
    rd = VD / run
    items = []
    for cx, cy in chunks:
        st = json.loads((G.GW / "crops" / f"{cx}_{cy}" / "stats.json").read_text())
        for r in st:
            if r["verdict"] == "triage":
                items.append((r["bkey"], str(G.GW / "crops" / f"{cx}_{cy}" / f"{r['bkey']}.png")))
    if only is not None:
        items = [x for x in items if x[0] in only]
    items.sort(key=lambda x: G.h01(run, x[0]))
    if sample:
        items = items[:sample]
    recs = SH.pack(items, rd / "sheets", "s")
    (rd / "run.json").write_text(json.dumps(dict(run=run, task=task, chunks=chunks, items=len(items), sheets=len(recs))))
    (rd / "sheets_map.json").write_text(json.dumps(recs))
    return recs


def prompts(run, model, only_sheets=None):
    rd = VD / run
    meta = json.loads((rd / "run.json").read_text())
    recs = json.loads((rd / "sheets_map.json").read_text())
    if only_sheets is not None:
        recs = [r for r in recs if r["sheet"] in only_sheets]
    rub = TRIAGE_RUBRIC if meta["task"] == "triage" else EXTRACT_RUBRIC
    out = []
    for b in range(0, len(recs), BATCH):
        grp = recs[b:b + BATCH]
        tag = f"{model}_{b // BATCH:03d}" + ("" if only_sheets is None else "_rq")
        of = rd / f"out_{tag}.jsonl"
        txt = AGENT.format(rubric=rub, n=len(grp), paths="\n".join(r["path"] for r in grp), out=of)
        pf = rd / f"prompt_{tag}.txt"
        pf.write_text(txt)
        out.append(str(pf))
    return out


def ingest(run, model):
    rd = VD / run
    meta = json.loads((rd / "run.json").read_text())
    recs = json.loads((rd / "sheets_map.json").read_text())
    names = {r["sheet"]: r["cells"] for r in recs}
    good, bad = {}, 0
    for f in sorted(rd.glob(f"out_{model}_*.jsonl")):
        for line in f.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                o = json.loads(line)
            except json.JSONDecodeError:
                bad += 1
                continue
            v = validate(o, meta["task"], names)
            if v is None:
                bad += 1
                continue
            v["bkey"] = names[v["sheet"]][str(v["cell"])]
            good[(v["sheet"], v["cell"])] = v
    want = {(s, int(c)) for s, cells in names.items() for c in cells}
    missing = sorted(want - set(good))
    (rd / f"res_{model}.json").write_text(json.dumps(list(good.values())))
    return dict(valid=len(good), invalid_lines=bad, missing=len(missing),
                missing_sheets=sorted({s for s, _ in missing}))


if __name__ == "__main__":
    cmd, run = sys.argv[1], sys.argv[2]
    if cmd == "sheets":
        task = sys.argv[3]
        args = sys.argv[4:]
        sample = None
        only = None
        if "--sample" in args:
            k = args.index("--sample")
            sample = int(args[k + 1])
            args = args[:k] + args[k + 2:]
        if "--only" in args:
            k = args.index("--only")
            only = set(json.loads(Path(args[k + 1]).read_text()))
            args = args[:k] + args[k + 2:]
        a = [int(x) for x in args]
        recs = make_sheets(run, task, list(zip(a[::2], a[1::2])), sample, only)
        print("sheets", len(recs), "cells", sum(len(r["cells"]) for r in recs))
    elif cmd == "prompt":
        rq = None
        if len(sys.argv) > 4:
            rq = set(json.loads(Path(sys.argv[4]).read_text()))
        for p in prompts(run, sys.argv[3], rq):
            print(p)
    elif cmd == "ingest":
        print(json.dumps(ingest(run, sys.argv[3])))
