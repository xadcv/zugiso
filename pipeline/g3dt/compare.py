"""Old-versus-new check: for each building whose render changed, a cell R | A | B (Google reference, then today's
and the new render in a seeded random order). The vision model says which of A, B looks more like R; Python maps
that back to old/new. A new facade is kept only where it wins or ties.

    uv run --no-project python -I g3dt/compare.py sheets RUN CX CY [CX CY ...]   # needs render/$G3DT_BASE and render/$G3DT_NEW
    uv run --no-project python -I g3dt/compare.py prompt RUN MODEL
    uv run --no-project python -I g3dt/compare.py ingest RUN MODEL               # writes verdicts.json {bkey: new|old|same}
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("G3DT_GRID", "3")
import numpy as np
from PIL import Image, ImageDraw

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent)]
import gcommon as G  # noqa: E402
import sheets as SH  # noqa: E402
from ref import SC  # noqa: E402
from vision import AGENT, BATCH  # noqa: E402

VD = G.GW / "vision"
XO, YO, CW = -43008, -54272, 2048
MIN_CHANGED = 150     # changed map pixels inside the building's box (and at least MIN_SHARE of it)
MIN_SHARE = 0.02
BASE = os.environ.get("G3DT_BASE", "base")   # render tags (render/<tag>/<cx>_<cy>.npy): today and new
NEW = os.environ.get("G3DT_NEW", "g3dt")

RUBRIC = """You compare renderings of buildings in a Swiss town, seen from the south-west and above. Each sheet is a grid of
cells; the yellow number in a cell's top-left corner is its index. Each cell shows three panels of the same view
of one building, side by side and labelled: R (left) is a 3D photo-mesh of the real building, A (middle) and B
(right) are two pixel-art renderings of it. The pixel art is simplified on purpose; judge only the building in
the middle of the panels, on: wall colour, the pattern of windows (rows, columns, size), the ground storey, and
shutters or signs if R shows them. Ignore trees, roads, lighting, outlines and blur. Answer which of A or B is
closer to R; answer same if neither is clearly closer. Give a confidence 0-1.

Output one JSON object per cell, one per line, no other text:
{"sheet": "<sheet name>", "cell": <int>, "better": "A" | "B" | "same", "conf": <0-1>}"""


def _panel(img, label, w, h):
    im = Image.fromarray(img) if isinstance(img, np.ndarray) else img
    s = min(w / im.width, (h - 14) / im.height, 3.0)
    im = im.resize((max(1, int(im.width * s)), max(1, int(im.height * s))), Image.LANCZOS)
    p = Image.new("RGB", (w, h), (24, 24, 28))
    p.paste(im, ((w - im.width) // 2, 14 + (h - 14 - im.height) // 2))
    ImageDraw.Draw(p).text((3, 1), label, fill=(255, 255, 0))
    return p


def sheets(run, chunks):
    rd = VD / run
    cd = rd / "cells"
    cd.mkdir(parents=True, exist_ok=True)
    items, order = [], {}
    recs = {r["bkey"] for r in json.loads((G.PIPE / "facades_g3dt.json").read_text())["records"] if r.get("usable")}
    if os.environ.get("G3DT_ONLY"):                          # a recheck: only these bkeys (a JSON list)
        recs &= set(json.loads(Path(os.environ["G3DT_ONLY"]).read_text()))
    for cx, cy in chunks:
        c = f"{cx}_{cy}"
        meta = json.loads((G.GW / "ref" / f"{c}.meta.json").read_text()) if (G.GW / "ref" / f"{c}.meta.json").exists() \
            else json.loads(str(np.load(G.GW / "ref" / f"{c}.npz")["meta"]))
        X0, Y0 = meta["X0"], meta["Y0"]
        a = np.load(G.GW / "render" / BASE / f"{c}.npy")
        b = np.load(G.GW / "render" / NEW / f"{c}.npy")
        A = np.asarray(Image.open(G.GW / "render" / BASE / f"{c}.png").convert("RGB"))
        B = np.asarray(Image.open(G.GW / "render" / NEW / f"{c}.png").convert("RGB"))
        cx0, cy0 = XO + cx * CW, YO + cy * CW
        for r in json.loads((G.GW / "crops" / c / "stats.json").read_text()):
            if "box" not in r or r["bkey"] not in recs:     # only buildings with a new record
                continue
            x0, y0, x1, y1 = r["box"]
            mx0, my0 = int(np.floor(X0 + x0 / SC)) - cx0, int(np.floor(Y0 + y0 / SC)) - cy0
            mx1, my1 = int(np.ceil(X0 + x1 / SC)) - cx0, int(np.ceil(Y0 + y1 / SC)) - cy0
            mx0, my0, mx1, my1 = max(mx0, 0), max(my0, 0), min(mx1, CW), min(my1, CW)
            if mx1 - mx0 < 4 or my1 - my0 < 4:
                continue
            ch = a[my0:my1, mx0:mx1] != b[my0:my1, mx0:mx1]
            ch = int((ch.any(-1) if ch.ndim == 3 else ch).sum())
            if ch < max(MIN_CHANGED, MIN_SHARE * (mx1 - mx0) * (my1 - my0)):
                continue
            # the render over the reference box, at the reference scale, with the solid's outline drawn on it
            rx0, ry0 = int(np.floor(X0 + x0 / SC)) - cx0, int(np.floor(Y0 + y0 / SC)) - cy0
            mp = G.GW / "crops" / c / f"{r['bkey']}_mask.png"
            msk = np.asarray(Image.open(mp)) > 0 if mp.exists() else None

            def up(img):
                h, w = y1 - y0, x1 - x0
                big = np.zeros((h, w, 3), np.uint8)
                ys = np.clip(ry0 + (np.arange(h) + (Y0 * SC - np.floor(Y0 * SC)) * 0) // SC, 0, CW - 1)
                xs = np.clip(rx0 + np.arange(w) // SC, 0, CW - 1)
                big[:] = img[ys[:, None], xs[None, :]]
                if msk is not None and msk.shape == (h, w):
                    e = np.zeros_like(msk)
                    e[1:] |= msk[1:] != msk[:-1]
                    e[:, 1:] |= msk[:, 1:] != msk[:, :-1]
                    big[e] = [255, 0, 0]
                return big
            old, new = up(A), up(B)
            swap = G.h01(run, r["bkey"]) < 0.5
            pa, pb = (new, old) if swap else (old, new)
            ref = Image.open(G.GW / "crops" / c / f"{r['bkey']}.png").convert("RGB")
            W = SH.CELL
            H = SH.CELL - 22
            cell = Image.new("RGB", (W, H), (24, 24, 28))
            for i, (im, lab) in enumerate(((ref, "R"), (pa, "A"), (pb, "B"))):
                cell.paste(_panel(im, lab, W // 3, H), (i * (W // 3), 0))
            p = cd / f"{r['bkey']}.png"
            cell.save(p)
            items.append((r["bkey"], str(p)))
            order[r["bkey"]] = "new_is_A" if swap else "new_is_B"
    items.sort(key=lambda x: G.h01(run + "s", x[0]))
    recs = SH.pack(items, rd / "sheets", "c")
    (rd / "run.json").write_text(json.dumps(dict(run=run, task="compare", chunks=chunks, items=len(items),
                                                 sheets=len(recs))))
    (rd / "sheets_map.json").write_text(json.dumps(recs))
    (rd / "order.json").write_text(json.dumps(order))
    return recs


def prompts(run, model):
    rd = VD / run
    recs = json.loads((rd / "sheets_map.json").read_text())
    out = []
    for b in range(0, len(recs), BATCH):
        grp = recs[b:b + BATCH]
        tag = f"{model}_{b // BATCH:03d}"
        txt = AGENT.format(rubric=RUBRIC, n=len(grp), paths="\n".join(r["path"] for r in grp),
                           out=rd / f"out_{tag}.jsonl")
        pf = rd / f"prompt_{tag}.txt"
        pf.write_text(txt)
        out.append(str(pf))
    return out


def ingest(run, model):
    rd = VD / run
    recs = json.loads((rd / "sheets_map.json").read_text())
    order = json.loads((rd / "order.json").read_text())
    names = {r["sheet"]: r["cells"] for r in recs}
    ver, bad = {}, 0
    for f in sorted(rd.glob(f"out_{model}_*.jsonl")):
        for line in f.read_text().splitlines():
            try:
                o = json.loads(line)
                k = names[o["sheet"]][str(o["cell"])]
                v = o["better"]
                assert v in ("A", "B", "same")
            except Exception:
                bad += int(bool(line.strip()))
                continue
            if v == "same":
                ver[k] = "same"
            else:
                ver[k] = "new" if (v == "A") == (order[k] == "new_is_A") else "old"
    want = {k for cells in names.values() for k in cells.values()}
    (rd / f"verdicts_{model}.json").write_text(json.dumps(ver))
    from collections import Counter
    return dict(valid=len(ver), invalid=bad, missing=len(want - set(ver)), counts=dict(Counter(ver.values())))


if __name__ == "__main__":
    cmd, run = sys.argv[1], sys.argv[2]
    if cmd == "sheets":
        a = [int(x) for x in sys.argv[3:]]
        r = sheets(run, list(zip(a[::2], a[1::2])))
        print("sheets", len(r), "cells", sum(len(x["cells"]) for x in r))
    elif cmd == "prompt":
        for p in prompts(run, sys.argv[3]):
            print(p)
    elif cmd == "ingest":
        print(json.dumps(ingest(run, sys.argv[3])))
