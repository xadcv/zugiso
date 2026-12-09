"""swissTLM3D layers around the canton -> WORK/tlm_*.pkl.

- TLM_STRASSE      road centrelines (3D)             -> tlm_roads.pkl
- TLM_EISENBAHN    railway centrelines (3D)          -> tlm_rail.pkl
- TLM_STRASSENINFO motorway exits, junctions, ...    -> tlm_info.pkl

The swissTLM3D shapefile release is one 5 GB zip for the whole country. Only the members of
these layers are needed (about 4 GB unpacked, 0.6 GB compressed), so the zip is read with HTTP
range requests and nothing else is transferred. The features inside the canton's bounding box
are then kept with their attributes and 3D geometry.
"""
import io
import pickle
import shutil
import urllib.request
import zipfile

from common import RAW, WORK

URL = "https://data.geo.admin.ch/ch.swisstopo.swisstlm3d/swisstlm3d_2026-02/swisstlm3d_2026-02_2056_5728.shp.zip"
BBOX = (2671000, 1213000, 2697000, 1235000)
DIR = RAW / "tlm"
LAYERS = {"TLM_STRASSE": "tlm_roads.pkl", "TLM_EISENBAHN": "tlm_rail.pkl", "TLM_STRASSENINFO": "tlm_info.pkl"}


class HttpFile(io.RawIOBase):
    """A remote file that zipfile can seek in: every read is a Range request."""

    def __init__(self, url):
        self.url, self.pos = url, 0
        head = urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60)
        self.size = int(head.headers["Content-Length"])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def readinto(self, b):
        if self.pos >= self.size or not len(b):
            return 0
        end = min(self.size, self.pos + len(b)) - 1
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        data = urllib.request.urlopen(req, timeout=120).read()
        b[:len(data)] = data
        self.pos += len(data)
        return len(data)


def fetch():
    DIR.mkdir(parents=True, exist_ok=True)
    z = zipfile.ZipFile(io.BufferedReader(HttpFile(URL), buffer_size=8 << 20))
    for i in z.infolist():
        name = i.filename.replace("\\", "/").split("/")[-1]
        if not name.startswith(tuple(f"swissTLM3D_{k}." for k in LAYERS)) or name.endswith(".lock"):
            continue
        out = DIR / name
        if out.exists() and out.stat().st_size == i.file_size:
            continue
        with z.open(i) as src, open(out, "wb") as dst:
            shutil.copyfileobj(src, dst, 16 << 20)
        print(name, round(i.file_size / 1e6), "MB", flush=True)


def extract():
    import pyogrio.raw
    for layer, out in LAYERS.items():
        meta, _, geom, cols = pyogrio.raw.read(DIR / f"swissTLM3D_{layer}.shp", bbox=BBOX)
        names = list(meta["fields"])
        data = {n: list(c) for n, c in zip(names, cols)}
        pickle.dump((names, data, geom), open(WORK / out, "wb"))
        print(layer, len(geom), "features in the box")


if __name__ == "__main__":
    fetch()
    extract()
