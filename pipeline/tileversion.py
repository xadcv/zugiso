"""Content version of the published tiles, night-light tiles, building, rail, road and market data.

The viewer appends this hash to every tile and data URL (`?v=...`). Tiles are
served as immutable, so without it a browser keeps showing the tiles of an
earlier run: after the switch to transparent tiles, old opaque tiles with a
white surround were still drawn next to new ones.

`pyramid.py` calls content_version() when it writes atlas.json. Run this file
on its own to re-stamp an existing atlas.json after replacing tiles by hand.
"""
import hashlib
import json
from pathlib import Path

PUBLIC = Path(__file__).resolve().parent.parent / "public"


def content_version():
    h = hashlib.sha256()
    for sub in ("tiles", "lights"):
        tiles = PUBLIC / sub
        for f in sorted(tiles.rglob("*.webp"), key=lambda p: p.relative_to(tiles).as_posix()):
            h.update(f.relative_to(tiles).as_posix().encode())
            h.update(f.read_bytes())
    for name in ("buildings.json", "rails.json", "roads.json", "market.json", "boats.json", "signs.json"):
        h.update((PUBLIC / "data" / name).read_bytes())
    return h.hexdigest()[:10]


if __name__ == "__main__":
    path = PUBLIC / "data" / "atlas.json"
    meta = json.loads(path.read_text())
    meta["v"] = content_version()
    path.write_text(json.dumps(meta, ensure_ascii=False, separators=(",", ":")))
    print("atlas.json v =", meta["v"])
