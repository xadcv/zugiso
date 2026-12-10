"""Contact sheets for views_lens.json. Layout as s5m_sheets.py; the red line uses each photo's true lens model.

Projection per photo (theta = bearing offset from heading, half = half field of view at the image edge):
  perspective : x = (w/2) * tan(theta) / tan(half)
  fisheye     : x = (w/2) * theta / half          (equidistant)
  panorama    : 90 x 90 degree crop centred on theta (as s5m_sheets.py)
Run from /workspace/zugiso/pipeline.
"""
import sys, os, json, math
sys.path.insert(0, '.')
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import palette

REPO = '/workspace/zugiso'
F = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
font = ImageFont.truetype(F, 15); small = ImageFont.truetype(F, 12); big = ImageFont.truetype(F, 18)
W, H = 1600, 1100
S, KH, XO, YO, T = 2.0, 2.449489742783178, -43008, -54272, 512
OE, ON = 2681620.0, 1224465.0
MOS = Image.open('.work/facades/ortho_zyt.png').convert('RGB')
MX0, MY1 = OE - 230.0, ON + 230.0
WALLS = ['w_white', 'w_cream', 'w_ochre', 'w_salmon', 'w_grey', 'w_green', 'w_blue', 'w_wood', 'w_brick', 'w_conc',
         'w_glass', 'w_stone', 'w_dark', 'w_petrol', 'w_aqua', 'w_larch', 'w_crimson']
ROOFS = ['r_red', 'r_brown', 'r_slate', 'r_light', 'r_green', 'r_copper', 'r_glass', 'r_solar', 'r_white', 'r_sedum',
         'r_maroon']


def mid(name):
    r = palette.RAMPS[name]; return r[len(r) // 2]


z = np.load('.work/bldg.npz', allow_pickle=True)
V = z['verts'].astype(np.float64); TR = z['tris']; TB = z['tri_b']; TK = z['tri_k']
info = json.loads(str(z['info']))
pilot = json.load(open('.work/facades/pilot.json'))
faces = json.load(open('.work/facades/faces.json'))
views = json.load(open('.work/facades/views_lens.json'))
OUT = '.work/facades/sheets_lens/'
os.makedirs(OUT, exist_ok=True)

by_egid = {}
def key_of(egid, idx): return str(egid) if egid else f'b{idx}'
for p in pilot: by_egid.setdefault(key_of(p['egid'], p['idx']), []).append(p['idx'])
faces_by = {}
for f in faces: faces_by.setdefault(key_of(f['egid'], f['bidx']), []).append(f)


def hull(pts):
    pts = sorted(set(map(tuple, np.round(pts, 2))))
    if len(pts) < 3: return pts
    def cross(o, a, b): return (a[0]-o[0])*(b[1]-o[1]) - (a[1]-o[1])*(b[0]-o[0])
    lo, up = [], []
    for p in pts:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0: lo.pop()
        lo.append(p)
    for p in reversed(pts):
        while len(up) >= 2 and cross(up[-2], up[-1], p) <= 0: up.pop()
        up.append(p)
    return lo[:-1] + up[:-1]


def aerial(E, N, segs, size=400, half=30.0):
    x0, y1 = E - half, N + half
    c0 = int(round((x0 - MX0) / 0.1)); r0 = int(round((MY1 - y1) / 0.1)); n = int(2 * half / 0.1)
    im = MOS.crop((c0, r0, c0 + n, r0 + n)).resize((size, size), Image.LANCZOS)
    d = ImageDraw.Draw(im)
    def px(e, nn): return ((e - x0) / (2 * half) * size, (y1 - nn) / (2 * half) * size)
    for (poly, colour, wd) in segs:
        d.line([px(*p) for p in poly] + [px(*poly[0])], fill=colour, width=wd)
    return im


def render_crop(E, N, h, w=400):
    a, b = E - 2670000, N - 1210000
    x = S * (a - b) - XO; y = -S / 2 * (a + b) - KH * h - YO
    x0, y0 = int(x - w / 2), int(y - w / 2)
    im = Image.new('RGB', (w, w), (240, 236, 228))
    for tx in range(x0 // T, (x0 + w) // T + 1):
        for ty in range(y0 // T, (y0 + w) // T + 1):
            f = f'{REPO}/public/tiles/0/{tx}_{ty}.webp'
            if os.path.exists(f):
                t = Image.open(f).convert('RGBA')
                im.paste(t, (tx * T - x0, ty * T - y0), t)
    return im


def photo_path(c):
    return f"{REPO}/pipeline/.raw/photos/mly_{c['id']}.jpg"


def photo_panel(c):
    im = Image.open(photo_path(c)).convert('RGB')
    pw, ph = 520, 300
    canvas = Image.new('RGB', (pw, ph), (30, 30, 30))
    d = ImageDraw.Draw(canvas)
    if c['pano']:
        Wd, Hd = im.size
        xt = (0.5 + c['theta'] / 360.0) * Wd
        arr = np.roll(np.asarray(im), int(round(Wd / 2 - xt)), axis=1)
        cx = Wd // 2
        crop = Image.fromarray(arr[Hd // 4: 3 * Hd // 4, cx - Hd // 4: cx + Hd // 4])
        crop = crop.resize((300, 300), Image.LANCZOS)
        canvas.paste(crop, ((pw - 300) // 2, 0))
        d.line([(pw // 2, 0), (pw // 2, ph)], fill=(255, 0, 0), width=3)
        return canvas
    im.thumbnail((pw, ph))
    ox, oy = (pw - im.width) // 2, (ph - im.height) // 2
    canvas.paste(im, (ox, oy))
    th, hf = math.radians(c['theta']), math.radians(c['half'])
    u = th / hf if c['cam'] == 'fisheye' else math.tan(th) / math.tan(hf)
    tx = ox + im.width / 2 + (im.width / 2) * u
    d.line([(tx, oy), (tx, oy + im.height)], fill=(255, 0, 0), width=3)
    return canvas


def sheet(key):
    rec = info[by_egid[key][0]]
    idxs = by_egid[key]
    tri = np.nonzero(np.isin(TB, idxs) & (TK == 1))[0]
    wv = V[TR[tri]]
    xy = wv.reshape(-1, 3)[:, :2]
    cE, cN = xy.mean(axis=0) + np.array([2670000.0, 1210000.0])
    fl = faces_by.get(key, [])
    hull_pts = [(p[0] + 2670000, p[1] + 1210000) for p in hull(xy)]
    segs = [(hull_pts, (255, 215, 0), 2)]
    for f in fl:
        tx_, ty_ = -f['nN'], f['nE']
        h2 = f['length'] / 2
        seg = [(f['midE'] - tx_ * h2, f['midN'] - ty_ * h2), (f['midE'] + tx_ * h2, f['midN'] + ty_ * h2)]
        segs.append((seg, (255, 40, 40), 4))
    im = Image.new('RGB', (W, H), (250, 250, 248))
    d = ImageDraw.Draw(im)
    vs = views.get(key, [])
    for i in range(3):
        x = i * 536 + 6
        if i < len(vs):
            im.paste(photo_panel(vs[i]), (x, 30))
            c = vs[i]
            cam = 'pano' if c['pano'] else f"{c['cam'][:4]} {2 * c['half']:.0f}"
            lab = f"{i+1}: {c['id'][:10]} {cam} d={c['dist']:.0f} inc={c['inc']:.0f}"
            lab += f" th={c['theta']:+.0f}"
            d.text((x, 6), lab, fill=(0, 0, 0), font=small)
        else:
            d.rectangle([x, 30, x + 520, 330], outline=(180, 180, 180))
            d.text((x + 12, 160), 'no view passed the lens rules' if i == 0 else '', fill=(120, 120, 120), font=font)
    ae = aerial(cE, cN, segs)
    im.paste(ae, (0, 380))
    d.text((0, 362), 'SWISSIMAGE 60 m (yellow footprint, red target face)', fill=(0, 0, 0), font=small)
    zmid = float(np.mean([(f['zmin'] + f['zmax']) / 2 for f in fl])) if fl else float(wv[:, :, 2].mean())
    rc = render_crop(cE, cN, zmid)
    ImageDraw.Draw(rc).ellipse([196, 196, 204, 204], outline=(255, 0, 0), width=2)
    im.paste(rc, (420, 380))
    d.text((420, 362), 'current render', fill=(0, 0, 0), font=small)
    sx0, sy0 = 840, 380
    d.text((sx0, 362), 'swatches: middle of ramp', fill=(0, 0, 0), font=small)
    for k, name in enumerate(WALLS + ROOFS):
        if k < len(WALLS): col, row = k % 4, k // 4
        else: j = k - len(WALLS); col, row = j % 4, 5 + j // 4
        x = sx0 + col * 190 + 4; y = sy0 + row * 82
        d.rectangle([x, y, x + 180, y + 54], fill=mid(name))
        d.text((x + 4, y + 56), name, fill=(0, 0, 0), font=small)
    d.line([(0, 1060), (W, 1060)], fill=(0, 0, 0))
    title = f"{key}  {rec.get('name') or ''}  gklas {rec.get('gklas')}  gbauj {rec.get('gbauj')}  h {rec.get('h')}  faces {len(fl)}  views {len(vs)}"
    d.text((6, 1068), title, fill=(0, 0, 0), font=big)
    return im


if __name__ == '__main__':
    eg = sys.argv[1:] or sorted(k for k in views if views[k])
    for e in eg:
        sheet(e).save(f'{OUT}{e}.png', optimize=True)
    print('wrote', len(eg), flush=True)
