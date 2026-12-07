"""Redraw SWISSIMAGE colour regions as a compact palette index atlas."""
import base64
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import subprocess
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
ZOOM = 14
SIDE = 40

def mercator(lon, lat):
    return ((lon + 180) / 360 * 2**ZOOM,
            (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) * 2**(ZOOM - 1))

def colour_index(r, g, b):
    luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
    if g - b < 9 and g - r < 7:
        return 0 if luma > 156 else 1
    if g - r > 10 and luma < 98:
        return 2
    if r - g > 13:
        return 3
    if g - b > 18:
        if luma > 168:
            return 4
        return 5 if luma > 112 else 6
    return 7 if luma > 151 else 8

def source_tile(position):
    x, y = position
    address = f'https://wmts.geo.admin.ch/1.0.0/ch.swisstopo.swissimage/default/current/3857/{ZOOM}/{x}/{y}.jpeg'
    with urlopen(address, timeout=30) as response:
        source = response.read()
    pixels = subprocess.run(
        ['magick', 'jpeg:-', '-colorspace', 'sRGB', '-scale', f'{SIDE}x{SIDE}!', '-depth', '8', 'rgb:-'],
        input=source, capture_output=True, check=True,
    ).stdout
    assert len(pixels) == SIDE * SIDE * 3
    # Pack two palette indices per byte.
    values = [colour_index(*pixels[i:i + 3]) for i in range(0, len(pixels), 3)]
    return bytes((a << 4) | b for a, b in zip(values[::2], values[1::2]))

def main():
    boundary = json.loads((ROOT / 'public/data/boundaries.json').read_text())['canton']
    points = [mercator(lon, lat) for polygon in boundary for ring in polygon for lon, lat, *_ in ring]
    xs, ys = zip(*points)
    left, right, top, bottom = map(math.floor, (min(xs), max(xs), min(ys), max(ys)))
    positions = [(x, y) for y in range(top, bottom + 1) for x in range(left, right + 1)]
    with ThreadPoolExecutor(max_workers=6) as pool:
        data = b''.join(pool.map(source_tile, positions))
    atlas = {'zoom': ZOOM, 'side': SIDE, 'left': left, 'top': top,
             'width': right - left + 1, 'height': bottom - top + 1,
             'data': base64.b64encode(data).decode()}
    (ROOT / 'public/data/ground.json').write_text(json.dumps(atlas, separators=(',', ':')) + '\n')
    print(f'{len(positions)} SWISSIMAGE tiles converted to {len(data):,} bytes of palette indices.')

if __name__ == '__main__':
    main()
