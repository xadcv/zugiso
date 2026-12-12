"""Google Photorealistic 3D Tiles: walk the tile tree over a region and cache the leaf .glb files.

Region: LV95 points (E, N) with a height range. A node is kept if its oriented bounding box overlaps the region on
every box axis. The walk descends until a node has content and either no children or a geometric error at or
below the target. Content files are cached in RAW/g3dt/glb/<tile_key>.glb with a JSON sidecar
(box, error). The API key comes from GOOGLE_MAPS_API_KEY and is never printed or stored; session parameters
are not stored either.

    uv run --no-project python -I g3dt/tiles.py probe E N      # error and size per level over one point
"""
import hashlib
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from pyproj import Transformer

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]  # python -I

import gcommon as G  # noqa: E402

API = "https://tile.googleapis.com"
ROOT = "/v1/3dtiles/root.json"
GLB = G.GR / "glb"
LOG = G.GW / "requests.log"
_lock = threading.Lock()
COUNT = {"json": 0, "glb": 0, "bytes": 0, "cached": 0}
_LV_TO_ECEF = Transformer.from_crs("EPSG:2056", "EPSG:4978", always_xy=True)
GEOID_N = 49.5          # approximate geoid undulation in Zug (m); the alignment step fits the remainder


def _key():
    k = os.environ.get("GOOGLE_MAPS_API_KEY")
    if not k:
        raise SystemExit("GOOGLE_MAPS_API_KEY is not set")
    return k


def _fetch(path_q, kind, tries=5):
    """path_q: path with query (session), relative to API. Returns bytes."""
    p = urllib.parse.urlsplit(path_q)
    q = urllib.parse.parse_qsl(p.query)
    q = [(k, v) for k, v in q if k != "key"] + [("key", _key())]
    url = urllib.parse.urljoin(API, p.path) + "?" + urllib.parse.urlencode(q)
    for t in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": G.UA})
            data = urllib.request.urlopen(req, timeout=120).read()
            with _lock:
                COUNT[kind] += 1
                COUNT["bytes"] += len(data)
            return data
        except urllib.error.HTTPError as e:
            if e.code in (400, 401, 403, 404) or t == tries - 1:
                raise RuntimeError(f"HTTP {e.code} for {kind} {p.path[-40:]}") from None
        except Exception:  # noqa
            if t == tries - 1:
                raise
        time.sleep(1.5 * 2 ** t)


def region_points(EN, z0=380.0, z1=1700.0):
    """ECEF points of the region (its plan points at two heights; ellipsoidal = LHN95 + geoid)."""
    EN = np.asarray(EN, np.float64)
    E = np.concatenate([EN[:, 0], EN[:, 0]])
    N = np.concatenate([EN[:, 1], EN[:, 1]])
    H = np.concatenate([np.full(len(EN), z0), np.full(len(EN), z1)]) + GEOID_N
    x, y, z = _LV_TO_ECEF.transform(E, N, H)
    return np.stack([x, y, z], 1)


def _overlaps(box, P):
    c = np.array(box[:3])
    ax = np.array(box[3:12]).reshape(3, 3)
    for a in ax:
        L = np.linalg.norm(a)
        if L == 0:
            continue
        s = (P - c) @ (a / L)
        if s.max() < -L or s.min() > L:
            return False
    return True


_ROOT = {}


def _root():
    """root.json once per process and hour: each root request starts a billed session."""
    if not _ROOT or time.time() - _ROOT["t"] > 3600:
        _ROOT.update(t=time.time(), j=json.loads(_fetch(ROOT, "json")))
    return _ROOT["j"]


def _join(base, rel):
    """Resolve rel against base and carry the session parameter down when rel has none."""
    u = urllib.parse.urljoin(base, rel)
    if "session=" not in u:
        sq = [(k, v) for k, v in urllib.parse.parse_qsl(urllib.parse.urlsplit(base).query) if k == "session"]
        if sq:
            u += ("&" if "?" in u else "?") + urllib.parse.urlencode(sq)
    return u


def walk(P, target_err, on_leaf, stats=None, workers=16):
    """Breadth-first walk from the root, JSON fetches in parallel. on_leaf(path_q, node) for every selected
    content node."""
    stats = stats if stats is not None else {}
    root = _root()
    frontier = [(root["root"], API + ROOT, 0)]
    with ThreadPoolExecutor(workers) as ex:
        while frontier:
            subs, nxt = [], []
            for node, base, depth in frontier:
                if not _overlaps(node["boundingVolume"]["box"], P):
                    continue
                err = node.get("geometricError", 0.0)
                kids = node.get("children", [])
                cont = node.get("content", {}).get("uri")
                if cont:
                    cu = _join(base, cont)
                    if cu.split("?")[0].endswith(".json"):
                        subs.append((cu, depth))
                        continue
                    if not kids or err <= target_err:
                        stats.setdefault(depth, []).append(err)
                        on_leaf(cu, node)
                        continue
                nxt += [(k, base, depth + 1) for k in kids]
            for (cu, depth), data in zip(subs, ex.map(lambda x: _fetch(x[0], "json"), subs)):
                nxt.append((json.loads(data)["root"], cu, depth + 1))
            frontier = nxt
    return stats


def tile_key(box, err):
    """Stable cache key of a tile: its bounding box (cm) and geometric error. Content paths change per session."""
    k = json.dumps([[round(float(v), 2) for v in box], round(float(err), 3)])
    return hashlib.sha1(k.encode()).hexdigest()


def glb_path(item):
    return GLB / (tile_key(item[2], item[1]) + ".glb")


def collect(P, target_err):
    """List of content paths (with session) selected over the region."""
    out = []
    walk(P, target_err, lambda cu, n: out.append((cu, n.get("geometricError", 0.0), n["boundingVolume"]["box"])))
    return out


def download(items, workers=6):
    GLB.mkdir(parents=True, exist_ok=True)

    def one(it):
        cu = it[0]
        f = glb_path(it)
        if f.exists() and f.stat().st_size > 0:
            with _lock:
                COUNT["cached"] += 1
            return f
        data = _fetch(cu, "glb")
        tmp = f.with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.rename(f)
        f.with_suffix(".json").write_text(json.dumps(dict(err=it[1], box=it[2])))
        return f

    with ThreadPoolExecutor(workers) as ex:
        files = list(ex.map(one, items))
    G.GW.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a") as f:
        f.write(json.dumps(dict(t=time.strftime("%Y-%m-%dT%H:%M:%S"), **COUNT)) + "\n")
    return files


if __name__ == "__main__":
    if sys.argv[1] == "probe":
        E, N = float(sys.argv[2]), float(sys.argv[3])
        P = region_points([(E - 5, N - 5), (E + 5, N + 5), (E - 5, N + 5), (E + 5, N - 5)], 420, 440)
        for te in (64, 32, 16, 8, 4, 2, 1, 0.5, 0):
            it = collect(P, te)
            print("target", te, "tiles", len(it), "errors", sorted({round(x[1], 2) for x in it}), COUNT, flush=True)
