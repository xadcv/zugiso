import json, time, urllib.request, urllib.parse, collections
BBOX = (8.51155, 47.1640, 8.51945, 47.1694)
FIELDS = 'id,captured_at,compass_angle,computed_compass_angle,computed_geometry,is_pano,camera_type,camera_parameters,width,height,geometry'
def fetch(b):
    url = 'https://graph.mapillary.com/images?' + urllib.parse.urlencode(
        {'fields': FIELDS, 'bbox': ','.join(f'{x:.6f}' for x in b), 'limit': 2000})
    items, pages = [], 0
    while url:
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=60) as r:
            d = json.loads(r.read().decode())
        items += d.get('data', []); pages += 1
        url = (d.get('paging') or {}).get('next'); time.sleep(1)
    return items, pages
def run(b, depth=0, log=None):
    items, pages = fetch(b)
    if len(items) >= 2000 and depth < 4:
        w, s, e, n = b; mx, my = (w+e)/2, (s+n)/2
        out = []
        for q in [(w,s,mx,my),(mx,s,e,my),(w,my,mx,n),(mx,my,e,n)]:
            out += run(q, depth+1, log)
        return out
    log.append((depth, len(items), pages))
    return items
log = []
items = run(BBOX, 0, log)
uniq = {}
for it in items: uniq[it['id']] = it
rows = []
for it in uniq.values():
    lon, lat = it['geometry']['coordinates']
    cg = it.get('computed_geometry') or {}
    clon, clat = cg.get('coordinates', [None, None]) if cg else [None, None]
    rows.append(dict(id=it['id'], captured_at=it.get('captured_at'), compass=it.get('compass_angle'),
        ccompass=it.get('computed_compass_angle'), is_pano=it.get('is_pano'), camera=it.get('camera_type'),
        cp=it.get('camera_parameters'), w=it.get('width'), h=it.get('height'), lon=lon, lat=lat, clon=clon, clat=clat))
json.dump(rows, open('.work/facades/mly_index2.json', 'w'), indent=1)
print('quadrant queries (depth, items, pages):', log)
print('unique images', len(rows))
print('camera types', dict(collections.Counter(r['camera'] for r in rows)))
print('with camera_parameters', sum(1 for r in rows if r['cp']), 'with width/height', sum(1 for r in rows if r['w']))
print('with computed geometry', sum(1 for r in rows if r['clon'] is not None), 'with computed compass', sum(1 for r in rows if r['ccompass'] is not None))
print('done')
