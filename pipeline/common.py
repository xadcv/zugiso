"""Shared constants for the Zug isometric pipeline.

Projection: 2:1 pixel-art dimetric (camera elevation 30 deg), looking north-east.
World coords are LV95 (EPSG:2056) metres, shifted by (E0, N0).
    a = E - E0, b = N - N0, h = height (m a.s.l.)
    x = S * (a - b)
    y = -S/2 * (a + b) - KH * h
S px per metre along E or N; KH = S * sqrt(3/2) is the vertical scale.
"""
import json
import math
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
# Raw downloads (~0.3 GB) and intermediate products (~3 GB) stay out of git.
WORK = Path(os.environ.get("ZUG_WORK", ROOT / ".work"))
RAW = Path(os.environ.get("ZUG_RAW", ROOT / ".raw"))
WORK.mkdir(parents=True, exist_ok=True)

E0, N0 = 2670000.0, 1210000.0
S = 2.0
KH = S * math.sqrt(1.5)          # 2.449 px per vertical metre
TILE = 512

# Sun from the west-south-west, low evening light over the lake.
SUN_AZ = math.radians(250.0)     # azimuth clockwise from north, direction the light comes FROM
SUN_EL = math.radians(38.0)
SUN = np.array([math.sin(SUN_AZ) * math.cos(SUN_EL),
                math.cos(SUN_AZ) * math.cos(SUN_EL),
                math.sin(SUN_EL)], dtype=np.float64)   # vector towards the sun (a, b, h)

# Camera looks NE and down 30 deg. View vector (from camera into scene):
VIEW = np.array([math.cos(math.radians(30)) / math.sqrt(2),
                 math.cos(math.radians(30)) / math.sqrt(2),
                 -0.5])


def project(a, b, h):
    return S * (a - b), -0.5 * S * (a + b) - KH * h


def depth(a, b, h):
    """Distance along view direction (larger = farther)."""
    return VIEW[0] * a + VIEW[1] * b + VIEW[2] * h


def unproject(x, y, h):
    """Screen (x, y) at height h -> (a, b)."""
    d = (x / S)                       # a - b
    s = -(y + KH * h) * 2.0 / S       # a + b
    return 0.5 * (s + d), 0.5 * (s - d)


def canton_lv95():
    """Canton polygons in LV95 (shapely MultiPolygon), cached."""
    from shapely.geometry import shape, MultiPolygon, Polygon
    from shapely import wkb
    cache = WORK / "canton.wkb"
    if cache.exists():
        return wkb.loads(cache.read_bytes())
    from pyproj import Transformer
    t = Transformer.from_crs(4326, 2056, always_xy=True)
    data = json.loads((REPO / "public/data/boundaries.json").read_text())
    polys = []
    for poly in data["canton"]:
        rings = [np.array(t.transform(np.array(r)[:, 0], np.array(r)[:, 1])).T for r in poly]
        polys.append(Polygon(rings[0], rings[1:]))
    mp = MultiPolygon(polys).buffer(0)
    cache.write_bytes(wkb.dumps(mp))
    return mp
