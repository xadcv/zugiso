"""Decode a cached Google 3D Tiles .glb into LV95 triangles with UVs and textures.

decode(path) -> list of dicts, one per primitive: V (n, 3) local map coordinates a, b, h (LV95 minus E0, N0;
h = ellipsoidal height - GEOID_N), T (m, 3) int32, UV (n, 2) float32, tex (H, W, 3) uint8, copyright str.
Handles node matrices, the glTF y-up to 3D Tiles z-up rotation, Draco (KHR_draco_mesh_compression) and the image
codecs Pillow reads. Positions are converted with pyproj (EPSG:4978 -> EPSG:2056).
"""
import io
import sys
from pathlib import Path

import numpy as np
import pygltflib
from PIL import Image
from pyproj import Transformer

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]  # python -I

from common import E0, N0  # noqa: E402
from tiles import GEOID_N  # noqa: E402

_ECEF_TO_LV = Transformer.from_crs("EPSG:4978", "EPSG:2056", always_xy=True)
Y_UP_TO_Z_UP = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], np.float64)
_CT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def _acc(g, blob, i):
    a = g.accessors[i]
    bv = g.bufferViews[a.bufferView]
    dt = np.dtype(_CT[a.componentType])
    nc = _NC[a.type]
    off = (bv.byteOffset or 0) + (a.byteOffset or 0)
    stride = bv.byteStride or dt.itemsize * nc
    if stride == dt.itemsize * nc:
        arr = np.frombuffer(blob, dt, a.count * nc, off).reshape(a.count, nc)
    else:
        raw = np.frombuffer(blob, np.uint8, stride * (a.count - 1) + dt.itemsize * nc, off)
        arr = np.stack([np.frombuffer(raw[k * stride:k * stride + dt.itemsize * nc].tobytes(), dt) for k in range(a.count)])
    arr = arr.astype(np.float64 if dt.kind == "f" else np.int64)
    if a.normalized and dt.kind != "f":
        arr = arr / np.iinfo(dt).max
    return arr


def _node_mats(g):
    out = {}

    def rec(i, M):
        n = g.nodes[i]
        L = np.eye(4)
        if n.matrix is not None:
            L = np.array(n.matrix, np.float64).reshape(4, 4).T
        else:
            if n.scale is not None:
                L = np.diag(list(n.scale) + [1.0]) @ L
            if n.rotation is not None:
                x, y, z, w = n.rotation
                R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                              [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                              [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
                L4 = np.eye(4)
                L4[:3, :3] = R
                L = L4 @ L
            if n.translation is not None:
                L4 = np.eye(4)
                L4[:3, 3] = n.translation
                L = L4 @ L
        M2 = M @ L
        if n.mesh is not None:
            out.setdefault(n.mesh, []).append(M2)
        for c in n.children or []:
            rec(c, M2)

    roots = g.scenes[g.scene or 0].nodes if g.scenes else range(len(g.nodes))
    for r in roots:
        rec(r, Y_UP_TO_Z_UP)
    return out


def _image(g, blob, tex_index):
    t = g.textures[tex_index]
    src = t.source
    if src is None and t.extensions:
        for v in t.extensions.values():
            if isinstance(v, dict) and "source" in v:
                src = v["source"]
    im = g.images[src]
    bv = g.bufferViews[im.bufferView]
    data = blob[(bv.byteOffset or 0):(bv.byteOffset or 0) + bv.byteLength]
    return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))


def ecef_to_local(X):
    E, N, H = _ECEF_TO_LV.transform(X[:, 0], X[:, 1], X[:, 2])
    return np.stack([E - E0, N - N0, H - GEOID_N], 1)


def decode(path):
    g = pygltflib.GLTF2().load(str(path))
    blob = g.binary_blob()
    cr = (g.asset.copyright or "") if g.asset else ""
    mats = _node_mats(g)
    out = []
    for mi, mesh in enumerate(g.meshes):
        for pr in mesh.primitives:
            ext = (pr.extensions or {}).get("KHR_draco_mesh_compression")
            if ext:
                import DracoPy
                bv = g.bufferViews[ext["bufferView"]]
                dm = DracoPy.decode(blob[(bv.byteOffset or 0):(bv.byteOffset or 0) + bv.byteLength])
                pos = np.asarray(dm.points, np.float64).reshape(-1, 3)
                tri = np.asarray(dm.faces, np.int64).reshape(-1, 3)
                uv = np.asarray(dm.tex_coord, np.float64).reshape(-1, 2) if dm.tex_coord is not None else None
            else:
                pos = _acc(g, blob, pr.attributes.POSITION)
                tri = _acc(g, blob, pr.indices).reshape(-1, 3) if pr.indices is not None else np.arange(len(pos)).reshape(-1, 3)
                uv = _acc(g, blob, pr.attributes.TEXCOORD_0) if pr.attributes.TEXCOORD_0 is not None else None
            if uv is None or pr.material is None:
                continue
            mat = g.materials[pr.material]
            bct = mat.pbrMetallicRoughness.baseColorTexture if mat.pbrMetallicRoughness else None
            if bct is None:
                continue
            tex = _image(g, blob, bct.index)
            for M in mats.get(mi, [np.eye(4)]):
                X = pos @ M[:3, :3].T + M[:3, 3]
                out.append(dict(V=ecef_to_local(X), T=tri.astype(np.int32), UV=uv.astype(np.float32), tex=tex,
                                copyright=cr))
    return out
