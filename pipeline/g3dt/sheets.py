"""4 x 4 contact sheets of reference crops, labelled by cell index only.

pack(items, out_dir, tag) -> list of sheet records {sheet, path, cells: {index: item id}}. items: (id, png path).
Each cell is CELL px square: the crop scaled to fit (upscaled at most 3x), the cell index in the top-left corner.
The index -> id map stays in Python (out_dir/<tag>_map.json); the sheet image carries no names.
"""
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]  # python -I

import os
N = int(os.environ.get("G3DT_GRID", "4"))   # cells per side; the sheet stays 1280 px
CELL = 1280 // N


def _cell(path, size=CELL):
    im = Image.open(path).convert("RGB")
    s = min((size - 4) / im.width, (size - 22) / im.height, 3.0)
    im = im.resize((max(1, int(im.width * s)), max(1, int(im.height * s))), Image.LANCZOS)
    c = Image.new("RGB", (size, size), (24, 24, 28))
    c.paste(im, ((size - im.width) // 2, 20 + (size - 20 - im.height) // 2))
    return c


def pack(items, out_dir, tag, extra=None):
    """extra(id) -> optional PIL image drawn at the cell's right edge (used only for spot checks)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    recs = []
    for k in range(0, len(items), N * N):
        grp = items[k:k + N * N]
        sheet = Image.new("RGB", (N * CELL, N * CELL), (10, 10, 12))
        d = ImageDraw.Draw(sheet)
        cells = {}
        for j, (iid, path) in enumerate(grp):
            x, y = (j % N) * CELL, (j // N) * CELL
            sheet.paste(_cell(path), (x, y))
            if extra:
                e = extra(iid)
                if e is not None:
                    sheet.paste(e, (x + CELL - e.width - 2, y + 2))
            d.rectangle([x, y, x + CELL - 1, y + CELL - 1], outline=(70, 70, 80))
            d.rectangle([x + 2, y + 2, x + 30, y + 18], fill=(0, 0, 0))
            d.text((x + 6, y + 4), str(j), fill=(255, 255, 0))
            cells[j] = iid
        name = f"{tag}_{k // (N * N):04d}"
        p = out_dir / f"{name}.png"
        sheet.save(p)
        recs.append(dict(sheet=name, path=str(p), cells=cells))
    (out_dir / f"{tag}_map.json").write_text(json.dumps(recs))
    return recs
