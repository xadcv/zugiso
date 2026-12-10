"""Shared helpers for the Google Photorealistic 3D Tiles facade pass (pipeline/g3dt).

Run every script from pipeline/:  uv run --no-project python -I g3dt/<script>.py
Outside requests carry User-Agent "Mozilla/5.0" and nothing else. Keys come from the environment and are never
printed, logged or written to a file.
"""
import hashlib
import io
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PIPE = HERE.parent
if str(PIPE) not in sys.path:
    sys.path.insert(0, str(PIPE))

from common import RAW, WORK  # noqa: E402

SEED = 20261210
GW = WORK / "g3dt"          # derived products, gitignored
GR = RAW / "g3dt"           # tile cache, gitignored
REPORTS = HERE / "reports"
SPEC = HERE / "validate_spec.json"
UA = "Mozilla/5.0"


def install_ua():
    """Every urllib request of this process (and of forked workers) sends User-Agent Mozilla/5.0 only."""
    op = urllib.request.build_opener()
    op.addheaders = [("User-Agent", UA)]
    urllib.request.install_opener(op)


def get(url, timeout=300, tries=4):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            return urllib.request.urlopen(req, timeout=timeout).read()
        except Exception:  # noqa
            if k == tries - 1:
                raise


def h01(*parts):
    """Deterministic uniform number in [0, 1) from the seed and the parts."""
    s = ":".join([str(SEED)] + [str(p) for p in parts]).encode()
    return int.from_bytes(hashlib.sha256(s).digest()[:8], "big") / 2.0 ** 64


def sha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def unzip_to(data, folder, names=None):
    folder.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for n in z.namelist():
            if names is None or n in names:
                (folder / Path(n).name).write_bytes(z.read(n))
