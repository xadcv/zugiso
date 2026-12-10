"""Lens-aware view selection for the 243 Mapillary buildings.

Inputs : mly_index2.json (camera_parameters, computed heading and position), faces.json, mly_keys.txt
Output : views_lens.json (same record layout as views_mly.json, plus half/cam/heading source),
         lens_needed.json (photo IDs without a file in .raw/photos)
Run from the pipeline directory: cwd must be /workspace/zugiso/pipeline.
"""
import json, math, collections, os
from pyproj import Transformer

D = '.work/facades/'
S_SENT = 4294967295
faces = json.load(open(D + 'faces.json'))
idx = json.load(open(D + 'mly_index2.json'))
KEYS = [l.strip() for l in open(D + 'mly_keys.txt') if l.strip()]
KSET = set(KEYS)
old = json.load(open(D + 'views_mly.json'))
old_ids = {c['id'] for v in old.values() for c in v}
to_lv = Transformer.from_crs(4326, 2056, always_xy=True)


def wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def key_of(egid, bidx):
    return str(egid) if egid else f"b{bidx}"


skipped = collections.Counter()
photos = []
for r in idx:
    h = r.get('ccompass')
    if h is None or h == S_SENT or not (0.0 <= h < 360.0):
        skipped['no_ccompass'] += 1
        continue
    if r.get('clon') is None or r.get('clat') is None:
        skipped['no_geometry'] += 1
        continue
    cp = r.get('cp')
    if not cp or not r.get('w') or not r.get('h'):
        skipped['no_camera'] += 1
        continue
    E, N = to_lv.transform(r['clon'], r['clat'])
    pano = bool(r['is_pano'])
    if pano:
        half_deg = None
    else:
        w, hh, f = r['w'], r['h'], cp[0]
        m = max(w, hh)
        if r['camera'] == 'fisheye':
            half = (w / 2.0) / (f * m)            # equidistant: r = f*theta
        else:
            half = math.atan((w / 2.0) / (f * m))  # pinhole, normalised focal
        half_deg = math.degrees(half)
        if not (5.0 < half_deg < 80.0):
            skipped['half_out_of_range'] += 1
            continue
    photos.append(dict(id=str(r['id']), E=E, N=N, heading=float(h), pano=pano,
                       half_deg=half_deg, cam=r['camera'], captured=r.get('captured_at'),
                       compass=r.get('compass')))

by = collections.defaultdict(list)
for fi, f in enumerate(faces):
    key = key_of(f['egid'], f['bidx'])
    if key not in KSET:
        continue
    mE, mN, nE, nN = f['midE'], f['midN'], f['nE'], f['nN']
    for q in photos:
        dE, dN = q['E'] - mE, q['N'] - mN
        dist = math.hypot(dE, dN)
        if not (5.0 <= dist <= 60.0):
            continue
        if dE * nE + dN * nN <= 0:
            continue
        inc = math.degrees(math.acos(max(-1.0, min(1.0, (dE * nE + dN * nN) / dist))))
        if inc > 60.0:
            continue
        brg = math.degrees(math.atan2(mE - q['E'], mN - q['N'])) % 360
        theta = wrap(brg - q['heading'])
        limit = 30.0 if q['pano'] else 0.8 * q['half_deg']
        if abs(theta) > limit:
            continue
        score = dist / 60.0 + inc / 60.0
        by[key].append(dict(score=score, fi=fi, dist=dist, inc=inc, theta=theta, src='mapillary',
                            id=q['id'], heading=q['heading'], half=q['half_deg'], cam=q['cam'],
                            date=q['captured'], url=f"https://www.mapillary.com/app/?pKey={q['id']}",
                            pano=q['pano'], full=None, licence='CC BY-SA 4.0 (Mapillary; check per image)',
                            page='', compass=q['compass']))

out = {}
for k in KEYS:
    cands = sorted(by.get(k, []), key=lambda c: c['score'])
    seen, keep = set(), []
    for c in cands:
        if c['id'] in seen:
            continue
        seen.add(c['id'])
        keep.append(c)
        if len(keep) == 3:
            break
    if keep:
        out[k] = keep
json.dump(out, open(D + 'views_lens.json', 'w'), indent=1, ensure_ascii=False)

views = [c for v in out.values() for c in v]
uids = {c['id'] for c in views}
needed = [dict(id=i, pano=next(c['pano'] for c in views if c['id'] == i)) for i in sorted(uids)
          if not os.path.exists(f'.raw/photos/mly_{i}.jpg')]
json.dump(needed, open(D + 'lens_needed.json', 'w'), indent=1)


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))] if xs else float('nan')


print('index images', len(idx), 'usable photos', len(photos), 'skipped', dict(skipped))
print('buildings with view', len(out), 'of', len(KEYS), 'views', len(views), 'unique photos', len(uids))
print('cam mix views', dict(collections.Counter(c['cam'] if not c['pano'] else 'pano' for c in views)))
print('pano views', sum(c['pano'] for c in views))
print('dist median %.1f p90 %.1f' % (pct([c['dist'] for c in views], .5), pct([c['dist'] for c in views], .9)))
print('inc median %.1f p90 %.1f' % (pct([c['inc'] for c in views], .5), pct([c['inc'] for c in views], .9)))
print('|theta| median %.1f p90 %.1f' % (pct([abs(c['theta']) for c in views], .5), pct([abs(c['theta']) for c in views], .9)))
for cam in ('perspective', 'fisheye'):
    hs = [2 * c['half'] for c in views if c['cam'] == cam and not c['pano']]
    if hs:
        print(f'{cam} hfov min {min(hs):.1f} median {pct(hs, .5):.1f} max {max(hs):.1f} n {len(hs)}')
print('views whose photo was in old selection', sum(1 for c in views if c['id'] in old_ids),
      'unique in old', len(uids & old_ids))
print('new photo IDs needing download', len(needed), 'panos among them', sum(n['pano'] for n in needed))
print('buildings with fewer than 3 views', sum(1 for k in KEYS if len(out.get(k, [])) < 3))
print('done')
