"""Fetch official boundaries and tree inventories and preserve public map attributes."""
import argparse
import json
from collections import Counter
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1] / 'public' / 'data'
BOUNDARIES = 'https://api3.geo.admin.ch/rest/services/ech/MapServer/'

def read(url, filename, cache):
    if cache:
        return json.loads((cache / filename).read_text())
    with urlopen(url, timeout=30) as response:
        return json.load(response)

def write(name, data):
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / name).write_text(json.dumps(data, ensure_ascii=False, separators=(',', ':')) + '\n')

def boundary(object_type, key, filename, cache):
    url = f'{BOUNDARIES}ch.swisstopo.swissboundaries3d-{object_type}-flaeche.fill/{key}?geometryFormat=geojson&sr=4326'
    return read(url, filename, cache)['feature']

def tree_records(dataset, layer, cache):
    query = urlencode(dict(SERVICE='WFS', VERSION='1.1.0', REQUEST='GetFeature',
                           TYPENAME=layer, OUTPUTFORMAT='application/vnd.geo+json', SRSNAME='EPSG:4326'))
    return read(f'https://services.geo.zg.ch/ows/{dataset}?{query}', f'{dataset}.json', cache)['features']

def main(cache):
    canton = boundary('kanton', 9, 'boundary.json', cache)
    municipalities = [boundary('gemeinde', key, f'town-{key}.json', cache) for key in range(1701, 1712)]
    assert all(f['properties']['kanton'] == 'ZG' for f in municipalities)
    write('boundaries.json', {
        'canton': canton['geometry']['coordinates'],
        'municipalities': {f['id']: f['geometry']['coordinates'] for f in municipalities},
    })

    registry = tree_records('baumkataster', 'zg_baumkataster_baeume', cache)
    k5 = tree_records('einzelbaeume_k5', 'zg_einzelbaeume', cache)
    trees = []
    for tree in registry:
        props = tree['properties']
        lon, lat = tree['geometry']['coordinates'][:2]
        trees.append([lon, lat, props['gemeinde'], props['pflanzenname_deutsch'],
                      props['pflanzenname_botanisch'], props['hoehe'], props['kronendurchmesser'],
                      props['pflanzjahr'], props['bnr']])
    for record in k5:
        for lon, lat, *_ in record['geometry']['coordinates']:
            trees.append([lon, lat, 'K5'])
    write('trees.json', trees)
    print(f'{len(municipalities)} municipalities, {dict(Counter(tree[2] for tree in trees))}')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, help='Read previously downloaded source responses')
    main(parser.parse_args().cache)
