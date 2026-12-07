"""Check the official 3D tile manifests and inspect sample payloads in all eleven municipalities."""
import gzip
import json
import math
import struct
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urljoin
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
TILES = 'https://3d.geo.admin.ch/'
BUILDINGS = TILES + 'ch.swisstopo.swissbuildings3d.3d/v1/20261116/sb3_0/tileset.json'
VEGETATION = TILES + 'ch.swisstopo.vegetation.3d/v1/tileset.json'

def load(url):
    with urlopen(url, timeout=25) as response:
        data = response.read()
    return gzip.decompress(data) if data.startswith(bytes([31, 139])) else data

def intersects(a, b):
    return a[0] <= b[2] and a[2] >= b[0] and a[1] <= b[3] and a[3] >= b[1]

def extent(polygons):
    points = [point for polygon in polygons for ring in polygon for point in ring]
    xs, ys, *_ = zip(*points)
    return min(xs), min(ys), max(xs), max(ys)

def tiles(url, query):
    visited = set()
    found = {}

    def manifest(path):
        if path in visited:
            return
        visited.add(path)
        visit(json.loads(load(path))['root'], path)

    def visit(tile, path):
        region = tile.get('boundingVolume', {}).get('region')
        bounds = tuple(map(math.degrees, region[:4])) if region else None
        if bounds and not intersects(bounds, query):
            return
        for content in tile.get('contents', [tile.get('content', {})]):
            key = content.get('uri', content.get('url'))
            if not key:
                continue
            content_region = content.get('boundingVolume', {}).get('region')
            coverage = tuple(map(math.degrees, content_region[:4])) if content_region else bounds
            if coverage and not intersects(coverage, query):
                continue
            address = urljoin(path, key)
            if key.endswith('.json'):
                manifest(address)
            elif coverage:
                found[address] = coverage
        for child in tile.get('children', []):
            visit(child, path)

    manifest(url)
    return visited, found

def within_ring(x, y, ring):
    inside = False
    previous = ring[-1]
    for point in ring:
        ax, ay = previous[:2]
        bx, by = point[:2]
        if (ay > y) != (by > y) and x < (bx - ax) * (y - ay) / (by - ay) + ax:
            inside = not inside
        previous = point
    return inside

def within(x, y, polygons):
    return any(within_ring(x, y, outer) and not any(within_ring(x, y, hole) for hole in holes)
               for outer, *holes in polygons)

def distance(bounds, x, y):
    mid_x = (bounds[0] + bounds[2]) / 2
    mid_y = (bounds[1] + bounds[3]) / 2
    return math.hypot((mid_x - x) * math.cos(math.radians(y)), mid_y - y)

def samples(payloads, bounds, x, y, suffix, count):
    nearby = [(distance(box, x, y), url) for url, box in payloads.items()
              if url.endswith(suffix) and intersects(box, bounds)]
    return [url for _, url in sorted(nearby)[:count]]

def buildings_in(blob, polygons):
    assert blob[:4] == b'b3dm'
    _, _, _, feature_json, feature_bin, batch_json, _ = struct.unpack_from('<4s6I', blob)
    start = 28 + feature_json + feature_bin
    batch = json.loads(blob[start:start + batch_json])
    egids = batch.get('EGID', [])
    for index, (x, y) in enumerate(zip(batch['Longitude'], batch['Latitude'])):
        if within(x, y, polygons):
            yield egids[index] if index < len(egids) else None

def vegetation_instances(blob):
    if blob[:4] == b'cmpt':
        part_count = struct.unpack_from('<I', blob, 12)[0]
        offset = 16
        instances = 0
        for _ in range(part_count):
            length = struct.unpack_from('<I', blob, offset + 8)[0]
            instances += vegetation_instances(blob[offset:offset + length])
            offset += length
        return instances
    assert blob[:4] == b'i3dm'
    length = struct.unpack_from('<I', blob, 12)[0]
    return json.loads(blob[32:32 + length])['INSTANCES_LENGTH']

def main():
    boundaries = json.loads((ROOT / 'public/data/boundaries.json').read_text())
    places = json.loads(subprocess.check_output(
        ['node', '--input-type=module', '-e', "import {places} from './src/places.js'; console.log(JSON.stringify(places))"],
        cwd=ROOT,
    ))
    query = extent(boundaries['canton'])
    with ThreadPoolExecutor(max_workers=2) as pool:
        buildings_f = pool.submit(tiles, BUILDINGS, query)
        vegetation_f = pool.submit(tiles, VEGETATION, query)
        building_manifests, building_tiles = buildings_f.result()
        vegetation_manifests, vegetation_tiles = vegetation_f.result()
    print(f'Building branch: {len(building_manifests)} JSON manifests, {len(building_tiles):,} tile references intersect canton bounding rectangle')
    print(f'Vegetation: {len(vegetation_manifests)} JSON manifests, {len(vegetation_tiles):,} tile references intersect canton bounding rectangle')
    print('Municipality | sampled building features | features with positive EGID | instances in nearby vegetation tiles')
    selections = []
    for place in places:
        polygons = boundaries['municipalities'][str(place['id'])]
        bounds = extent(polygons)
        chosen = [
            samples(building_tiles, bounds, place['lon'], place['lat'], '.b3dm', 8),
            samples(vegetation_tiles, bounds, place['lon'], place['lat'], '.i3dm', 3),
        ]
        selections.append((place, polygons, *chosen))
    urls = sorted({url for _, _, buildings, trees in selections for url in buildings + trees})
    with ThreadPoolExecutor(max_workers=6) as pool:
        blobs = dict(zip(urls, pool.map(load, urls)))
    for place, polygons, building_sample, trees in selections:
        ids = [value for url in building_sample for value in buildings_in(blobs[url], polygons)]
        census_ids = sum(isinstance(value, int) and value > 0 for value in ids)
        instances = sum(vegetation_instances(blobs[url]) for url in trees)
        print(f"{place['name']} | {len(ids)} | {census_ids} | {instances}")
        assert ids and census_ids and instances, f"No sample coverage for {place['name']}"
    print(f'{len(urls)} payloads inspected across all municipalities.')

if __name__ == '__main__':
    main()
