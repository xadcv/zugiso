"""Download swissBATHY3D lake-bed grids (1 m, LV95 / LN02) for the Zugersee and the Aegerisee.

Output: RAW/bathy/zug/*.asc and RAW/bathy/aeg/*.asc (ESRI ASCII grids, 1 km tiles).
"""
import io
import urllib.request
import zipfile

from common import RAW

BASE = "https://data.geo.admin.ch/ch.swisstopo.swissbathy3d"
LAKES = {"zug": "zugersee", "aeg": "aegerisee"}


def main():
    for short, name in LAKES.items():
        out = RAW / "bathy" / short
        if out.exists() and any(out.glob("*.asc")):
            print(name, "present")
            continue
        out.mkdir(parents=True, exist_ok=True)
        url = f"{BASE}/swissbathy3d_{name}/swissbathy3d_{name}_2056_5728.esriasciigrid.zip"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        data = urllib.request.urlopen(req, timeout=300).read()
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            for m in z.namelist():
                if m.endswith(".asc") and "/" not in m and ".." not in m:
                    (out / m).write_bytes(z.read(m))
        print(name, len(list(out.glob("*.asc"))), "tiles")


if __name__ == "__main__":
    main()
