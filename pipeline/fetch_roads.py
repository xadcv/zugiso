"""swissTLM3D road centrelines (TLM_STRASSE) around the canton -> WORK/tlm_roads.pkl.

The swissTLM3D shapefile release is one 5 GB zip for the whole country. Only the five
TLM_STRASSE members are needed (about 3 GB unpacked, 0.5 GB compressed), so the zip is read
with HTTP range requests and nothing else is transferred. The road lines inside the canton's
bounding box are then kept with their attributes.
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
        if not name.startswith("swissTLM3D_TLM_STRASSE.") or name.endswith(".lock"):
            continue
        out = DIR / name
        if out.exists() and out.stat().st_size == i.file_size:
            continue
        with z.open(i) as src, open(out, "wb") as dst:
            shutil.copyfileobj(src, dst, 16 << 20)
        print(name, round(i.file_size / 1e6), "MB", flush=True)


def extract():
    import pyogrio.raw
    meta, _, geom, cols = pyogrio.raw.read(DIR / "swissTLM3D_TLM_STRASSE.shp", bbox=BBOX)
    names = list(meta["fields"])
    data = {n: list(c) for n, c in zip(names, cols)}
    pickle.dump((names, data, geom), open(WORK / "tlm_roads.pkl", "wb"))
    print(len(geom), "road lines in the box")


if __name__ == "__main__":
    fetch()
    extract()
