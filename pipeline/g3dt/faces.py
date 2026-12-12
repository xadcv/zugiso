"""Wall faces of the swissBUILDINGS3D solids, as this pass addresses them: (bkey, face_id).

A face is the set of wall triangles of one building key that share a direction bin (5 deg, outward normal) and a
wall line (1 m), the same grouping as render.wall_tops. bkey is the EGID, or "b<E>_<N>" (plan centre, whole
metres) for a solid without one. face_id = "<direction bin 00-71><p|m><|line offset| in m>", so it depends only on
swisstopo geometry. Outward normal: of the two points 0.3 m either side of a wall triangle, the outside one is not
(inside the building's ground surface in plan and under one of its roof triangles).

Output: WORK/g3dt/faces.npz (arrays, one row per face) and tri_face.npy (face row per bldg.npz triangle, -1).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]  # python -I

import gcommon as G  # noqa: E402
from common import E0, N0, WORK  # noqa: E402

CAM_AZ = (135.0, 315.0)     # camera-facing: outward normal azimuth, degrees clockwise from north
EPS = 0.3


def bkeys(info, bmin, bmax):
    c = 0.5 * (bmin[:, :2] + bmax[:, :2]) + [E0, N0]
    return [str(b["egid"]) if b["egid"] else f"b{int(round(c[i, 0]))}_{int(round(c[i, 1]))}" for i, b in enumerate(info)]


def _inside(P, tri2, triz, foot2):
    """P (m, 3). True where the point lies in a footprint triangle (if any) and under a roof triangle."""
    def bary(T):
        a, b, c = T[:, 0], T[:, 1], T[:, 2]
        v0, v1 = b - a, c - a
        den = v0[:, 0] * v1[:, 1] - v0[:, 1] * v1[:, 0]
        ok = np.abs(den) > 1e-9
        den = np.where(ok, den, 1.0)
        d = P[:, None, :2] - a[None]
        s = (d[..., 0] * v1[None, :, 1] - d[..., 1] * v1[None, :, 0]) / den
        t = (v0[None, :, 0] * d[..., 1] - v0[None, :, 1] * d[..., 0]) / den
        return ok[None] & (s >= -1e-6) & (t >= -1e-6) & (s + t <= 1 + 1e-6), s, t
    under = np.zeros(len(P), bool)
    if len(tri2):
        hit, s, t = bary(tri2)
        z = triz[None, :, 0] + s * (triz[None, :, 1] - triz[None, :, 0]) + t * (triz[None, :, 2] - triz[None, :, 0])
        under = (hit & (z > P[:, None, 2] + 0.05)).any(1)
    if len(foot2):
        under &= bary(foot2)[0].any(1)
    return under


def build(force=False):
    out = G.GW / "faces.npz"
    if out.exists() and not force:
        return dict(np.load(out, allow_pickle=False))
    G.GW.mkdir(parents=True, exist_ok=True)
    d = np.load(WORK / "bldg.npz")
    V, T, K, B = d["verts"].astype(np.float64), d["tris"], d["tri_k"], d["tri_b"]
    info = json.loads(str(d["info"]))
    keys = bkeys(info, d["bmin"], d["bmax"])
    p = V[T]
    nrm = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    area = 0.5 * np.linalg.norm(nrm, axis=1)
    nrm /= np.maximum(2 * area, 1e-12)[:, None]
    cen = p.mean(1)
    order = np.argsort(B, kind="stable")
    bounds = np.searchsorted(B[order], np.arange(len(info) + 1))
    sign = np.zeros(len(T), np.int8)          # +1 normal is outward, -1 inward, 0 undecided
    for i in range(len(info)):
        idx = order[bounds[i]:bounds[i + 1]]
        w = idx[(K[idx] == 1) & (np.hypot(nrm[idx, 0], nrm[idx, 1]) > 0.5)]
        if not len(w):
            continue
        r, g = idx[K[idx] == 0], idx[K[idx] == 2]
        n2 = nrm[w].copy()
        n2[:, 2] = 0
        n2 /= np.linalg.norm(n2, axis=1)[:, None]
        for lo in range(0, len(w), 2000):
            ww = w[lo:lo + 2000]
            a = _inside(cen[ww] + EPS * n2[lo:lo + 2000], p[r][:, :, :2], p[r][:, :, 2], p[g][:, :, :2])
            b = _inside(cen[ww] - EPS * n2[lo:lo + 2000], p[r][:, :, :2], p[r][:, :, 2], p[g][:, :, :2])
            sign[ww] = np.where(a & ~b, -1, np.where(b & ~a, 1, 0))
    wall = (K == 1) & (np.hypot(nrm[:, 0], nrm[:, 1]) > 0.5)
    wi = np.nonzero(wall)[0]
    # undirected line of each wall triangle: direction modulo 180 deg (5 deg bins), offset along that normal
    h = nrm[wi, :2] / np.linalg.norm(nrm[wi, :2], axis=1)[:, None]
    flip = (h[:, 0] < 0) | ((np.abs(h[:, 0]) < 1e-9) & (h[:, 1] < 0))
    hc = np.where(flip[:, None], -h, h)
    ang = np.round(np.arctan2(hc[:, 1], hc[:, 0]) / (np.pi / 36)).astype(np.int64) % 36
    off = np.round((cen[wi, :2] * hc).sum(1)).astype(np.int64)
    ukey, kinv = np.unique(np.array(keys, dtype=object)[B[wi]].astype(str), return_inverse=True)
    grp_key = np.stack([kinv, ang, off], 1)
    _, ginv = np.unique(grp_key, axis=0, return_inverse=True)
    ginv = ginv.ravel()
    ng = ginv.max() + 1
    # outward normal of the group: area-weighted vote of its triangles, in the canonical direction's frame
    s_can = sign[wi] * np.where(flip, -1, 1)
    vote = np.zeros(ng)
    np.add.at(vote, ginv, s_can * area[wi])
    tot = np.zeros(ng)
    np.add.at(tot, ginv, area[wi])
    dec = np.zeros(ng)
    np.add.at(dec, ginv, (s_can != 0) * area[wi])
    out_sign = np.sign(vote)
    ambiguous = (np.abs(vote) < 0.5 * tot) | (out_sign == 0)
    nsum = np.zeros((ng, 2))
    np.add.at(nsum, ginv, hc * area[wi, None])
    nsum /= np.linalg.norm(nsum, axis=1)[:, None]
    nout = nsum * np.where(out_sign == 0, 1, out_sign)[:, None]
    tx, ty = nout[:, 1], -nout[:, 0]                      # u axis: along the wall, as render.wall_tops
    U = p[wi][:, :, 0] * tx[ginv, None] + p[wi][:, :, 1] * ty[ginv, None]
    Z = p[wi][:, :, 2]
    umin, umax = np.full(ng, 1e18), np.full(ng, -1e18)
    zmin, zmax = np.full(ng, 1e18), np.full(ng, -1e18)
    np.minimum.at(umin, ginv, U.min(1)); np.maximum.at(umax, ginv, U.max(1))
    np.minimum.at(zmin, ginv, Z.min(1)); np.maximum.at(zmax, ginv, Z.max(1))
    first = np.zeros(ng, np.int64)
    first[ginv[::-1]] = np.arange(len(wi))[::-1]
    g_bidx = B[wi][first]
    g_ang = ang[first]
    g_off = off[first]
    # face id on the outward normal: direction bin 0-71 and signed line offset
    abin = np.where(out_sign < 0, (g_ang + 36) % 72, g_ang % 72)
    soff = np.where(out_sign < 0, -g_off, g_off)
    fid = np.array([f"{a:02d}{'p' if o >= 0 else 'm'}{abs(o)}" for a, o in zip(abin, soff)])
    az = np.degrees(np.arctan2(nout[:, 0], nout[:, 1])) % 360.0
    off_c = (g_off * np.where(out_sign < 0, -1, 1)).astype(np.float64)   # line position along nout (approx.)
    umid = 0.5 * (umin + umax)
    # midpoint in plan: on the wall line at the middle of the u range
    cm = np.zeros((ng, 2)); np.add.at(cm, ginv, cen[wi, :2] * area[wi, None]); cm /= tot[:, None]
    dn = (cm * nout).sum(1)
    mid = dn[:, None] * nout + umid[:, None] * np.stack([tx, ty], 1)
    cam = (az >= CAM_AZ[0]) & (az <= CAM_AZ[1]) & ~ambiguous
    tri_face = np.full(len(T), -1, np.int64)
    tri_face[wi] = ginv
    res = dict(bkey=ukey[grp_key[first, 0]], bidx=g_bidx.astype(np.int64), face_id=fid, az=az, nE=nout[:, 0], nN=nout[:, 1],
               midE=mid[:, 0] + E0, midN=mid[:, 1] + N0, plane_d=dn, umin=umin, umax=umax, zmin=zmin, zmax=zmax,
               length=umax - umin, height=zmax - zmin, area=tot, decided=dec / np.maximum(tot, 1e-9),
               ambiguous=ambiguous, cam=cam)
    np.savez_compressed(out, **res)
    np.save(G.GW / "tri_face.npy", tri_face)
    return res


if __name__ == "__main__":
    f = build(force=True)
    print("faces", len(f["az"]), "camera-facing", int(f["cam"].sum()), "ambiguous", int(f["ambiguous"].sum()),
          "area cam", round(float(f["area"][f["cam"]].sum())), "area all", round(float(f["area"].sum())))
