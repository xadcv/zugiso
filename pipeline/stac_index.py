"""Index the swisstopo STAC items over Canton Zug: WORK/../stac_index.json, read by fetch_buildings.py
and fetch_rasters.py. {collection: {key: item}}, where key is the km square "E-N" of a raster item or
the map sheet "1131-12" of a building item; of several years the latest wins.

    uv run python stac_index.py
"""
import json
import urllib.request

from pyproj import Transformer

from common import WORK, canton_lv95

API = "https://data.geo.admin.ch/api/stac/v0.9/collections/{}/items?bbox={}&limit=100"
COLLECTIONS = ["ch.swisstopo.swissalti3d", "ch.swisstopo.swisssurface3d-raster",
               "ch.swisstopo.swissimage-dop10", "ch.swisstopo.swissbuildings3d_3_0"]


def items(coll, bbox):
    url = API.format(coll, ",".join(f"{v:.5f}" for v in bbox))
    while url:
        for attempt in range(4):
            try:
                page = json.load(urllib.request.urlopen(url, timeout=120))
                break
            except Exception:  # noqa
                if attempt == 3:
                    raise
        yield from page["features"]
        url = next((l["href"] for l in page.get("links", []) if l.get("rel") == "next"), None)


def main():
    x0, y0, x1, y1 = canton_lv95().buffer(600).bounds
    tr = Transformer.from_crs(2056, 4326, always_xy=True)
    lo0, la0 = tr.transform(x0, y0)
    lo1, la1 = tr.transform(x1, y1)
    out = {}
    for coll in COLLECTIONS:
        best = {}
        for f in items(coll, (lo0, la0, lo1, la1)):
            parts = f["id"].split("_")
            key, year = parts[-1], parts[-2]
            if "-" not in key:
                continue
            if key not in best or year > best[key][0]:
                best[key] = (year, {"id": f["id"], "assets": {a: v["href"] for a, v in f["assets"].items()}})
        out[coll] = {k: v[1] for k, v in sorted(best.items())}
        print(coll, len(out[coll]), "items", flush=True)
    (WORK.parent / "stac_index.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main()
