import json, os, time, urllib.request, urllib.error
D = '.work/facades/'
RAW = '.raw/photos/'
os.makedirs(RAW, exist_ok=True)
needed = json.load(open(D + 'lens_needed.json'))
UA = {'User-Agent': 'Mozilla/5.0'}


def get(url, retries=5):
    delay = 2.0
    for _ in range(retries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504):
                time.sleep(delay); delay *= 2; continue
            raise
        except Exception:
            time.sleep(delay); delay *= 2
    raise RuntimeError('retries exhausted: ' + url[:80])


log = open(D + 'lens_dl.log', 'w')
meta = {}
ok = fail = 0
for n, item in enumerate(needed, 1):
    pid = item['id']
    try:
        info = json.loads(get(f'https://graph.mapillary.com/{pid}?fields=thumb_1024_url,thumb_2048_url,is_pano,width,height,captured_at'))
        want = 'thumb_2048_url' if info.get('is_pano') else 'thumb_1024_url'
        url = info.get(want) or info.get('thumb_1024_url')
        dst = RAW + f'mly_{pid}.jpg'
        if not os.path.exists(dst) or os.path.getsize(dst) == 0:
            open(dst, 'wb').write(get(url))
        meta[pid] = dict(file=dst, pano=bool(info.get('is_pano')), width=info.get('width'),
                         height=info.get('height'), captured_at=info.get('captured_at'),
                         bytes=os.path.getsize(dst))
        ok += 1
    except Exception as e:
        fail += 1
        log.write(f'FAIL {pid} {e}\n'); log.flush()
    if n % 25 == 0:
        log.write(f'progress {n}/{len(needed)} ok {ok} fail {fail}\n'); log.flush()
    time.sleep(0.3)
json.dump(meta, open(D + 'lens_thumbs.json', 'w'), indent=1)
tot = sum(m['bytes'] for m in meta.values())
log.write(f'ids {len(needed)} ok {ok} fail {fail} pano {sum(1 for m in meta.values() if m["pano"])} total_bytes {tot}\n')
log.write('done\n')
log.close()
