// Train sprites, drawn at start-up. Every car is a handful of boxes, ray-cast pixel by pixel
// through the map's own 2:1 projection at HEADINGS directions, so the trains are crisp pixel
// art at any heading and take the baked sun (az 250, el 38) like the buildings do.
//
// Each sprite is two bitmaps with the same layout:
//   colour  RGBA, premultiplied (shadows are dark, half transparent)
//   meta    R window glass (lit at night)   G lamp: 255 front end, 128 rear end   B sunlit (0..255)
//           A position along the car, 1..255 over the model's length (0 = empty): the shader cuts
//           pixels where a roof hides the track at that spot. Models with `screen` set (the
//           Christmas market, the deer, the cows) number the sprite's columns instead, left to right.
// The shader then grades colour for the hour and lights what meta marks.

export const HEADINGS = 64
const S = 2
const KH = S * Math.sqrt(1.5)
const R = S / KH                                   // metres of height per metre along the view ray
const SUN = [-0.7405, -0.2695, 0.6157]             // towards the sun (a = east, b = north, h)

const RED = [218, 14, 26]
const WHITE = [238, 238, 233]
const GLASS = [32, 44, 60]
const DARK = [42, 44, 50]
const IRON = [92, 94, 100]
const ROOF = [196, 200, 205]
const ROOFD = [128, 132, 138]
const SILVER = [174, 178, 184]

// ---------------------------------------------------------------- models
// A part: { x:[x0,x1], y:[y0,y1], z:[z0,z1], m(x, y, z, axis, sign, normal) -> [r, g, b, flags] or null }
// x, y, z bound the part; it is that box, or the convex solid of `planes` ([nx, ny, nz, d]: inside where
// n.p <= d), or the ball `sphere` ([cx, cy, cz, r]). Where m returns null the part is open (a mesh) and the
// ray goes on to whatever lies behind.
// flags: 1 window glass (lit after dark), 2 front lamp slot at +x (end lamps), 4 lamp slot at -x, 8 body paint,
// 16 see-through (wire mesh: 40 % cover)
const flat = c => () => [c[0], c[1], c[2], 0]

function bogies(L, W, xs) {
  return xs.map(x => ({ x: [x - 1.3, x + 1.3], y: [-W / 2 + 0.25, W / 2 - 0.25], z: [0.0, 0.75], m: flat(DARK) }))
}

// A passenger car body. rows: window bands [z0, z1]; doors: x of door centres; cab: nose at +x
function coach({ L, W = 2.8, H, rows, doors, cab = false, pan = false, lampLow = 0.95 }) {
  const hw = W / 2
  const zTop = H - 0.38
  const side = (x, y, z) => {
    for (const dx of doors) {
      if (Math.abs(x - dx) < 0.72 && z > 0.6 && z < zTop - 0.25) {
        if (z > rows[0][0] + 0.15 && z < rows[0][1] + 0.1) return [GLASS[0], GLASS[1], GLASS[2], 1]
        return [RED[0], RED[1], RED[2], 0]
      }
    }
    if (z < 1.05) return [RED[0], RED[1], RED[2], 0]
    for (const [z0, z1] of rows) {
      if (z > z0 && z < z1 && ((x + L) % 2.1) < 1.72) return [GLASS[0], GLASS[1], GLASS[2], 1]
    }
    return [WHITE[0], WHITE[1], WHITE[2], 0]
  }
  const m = (x, y, z, ax, sg) => {
    if (ax === 1) return side(x, y, z)
    if (ax === 2) return [ROOF[0], ROOF[1], ROOF[2], 0]
    return [IRON[0], IRON[1], IRON[2], 0]       // gangway end
  }
  const boxes = [
    { x: [-L / 2, L / 2], y: [-hw, hw], z: [0.55, zTop], m },
    { x: [-L / 2 + 0.3, L / 2 - 0.3], y: [-hw + 0.4, hw - 0.4], z: [zTop, H],
      m: (x, y, z, ax) => (ax === 2 && Math.abs(y) < 0.32 ? [ROOFD[0], ROOFD[1], ROOFD[2], 0] : [ROOF[0], ROOF[1], ROOF[2], 0]) },
    { x: [-L / 2 + 1, L / 2 - 1], y: [-hw + 0.45, hw - 0.45], z: [0.25, 0.55], m: flat(DARK) },
    ...bogies(L, W, [-L / 2 + 3.4, L / 2 - 3.4]),
  ]
  if (pan) boxes.push({ x: [-1.6, 1.6], y: [-0.85, 0.85], z: [H, H + 0.3], m: flat(SILVER) })
  if (cab) {
    boxes.push({
      x: [L / 2, L / 2 + 0.9], y: [-hw + 0.22, hw - 0.22], z: [0.85, H - 1.05],
      m: (x, y, z, ax, sg) => {
        if (ax === 0 && sg > 0) {              // front: windscreen, lamps
          if (z > H - 2.6 && z < H - 1.35 && Math.abs(y) < hw - 0.5) return [GLASS[0], GLASS[1], GLASS[2], 1]
          if (z < lampLow + 0.3 && Math.abs(Math.abs(y) - 0.85) < 0.28) return [255, 250, 225, 2]
          return [RED[0], RED[1], RED[2], 0]
        }
        if (ax === 1 && z > H - 2.6 && z < H - 1.4 && x < L / 2 + 0.55) return [GLASS[0], GLASS[1], GLASS[2], 1]
        return [RED[0], RED[1], RED[2], 0]
      },
    })
  }
  return { L: L + (cab ? 0.9 : 0), cx: cab ? 0.45 : 0, boxes, H }
}

function loco({ L = 18.5, W = 2.98, H = 4.25 }) {
  const hw = W / 2
  const body = (x, y, z, ax, sg) => {
    if (ax === 0) {
      const dir = sg > 0 ? 2 : 4
      if (z > 2.3 && z < 3.5 && Math.abs(y) < hw - 0.35) return [GLASS[0], GLASS[1], GLASS[2], 1]
      if (z < 1.35 && z > 0.8 && Math.abs(Math.abs(y) - 0.95) < 0.3) return [255, 250, 225, dir]
      return [RED[0], RED[1], RED[2], 0]
    }
    if (ax === 2) return [RED[0] - 18, RED[1], RED[2], 0]
    if (Math.abs(x) < L / 2 - 3.4 && z > 2.6 && z < 3.4 && ((x + L) % 2.4) < 0.45) return [GLASS[0], GLASS[1], GLASS[2], 1]
    if (z < 1.0) return [DARK[0], DARK[1], DARK[2], 0]
    return [RED[0], RED[1], RED[2], 0]
  }
  return {
    L, cx: 0, H, boxes: [
      { x: [-L / 2, L / 2], y: [-hw, hw], z: [0.6, H - 0.35], m: body },
      { x: [-L / 2 + 0.9, L / 2 - 0.9], y: [-hw + 0.3, hw - 0.3], z: [H - 0.35, H], m: flat([RED[0] - 40, RED[1], RED[2]]) },
      { x: [-3.2, 3.2], y: [-0.3, 0.3], z: [H, H + 0.14], m: flat(ROOFD) },
      { x: [-4.2, -3.6], y: [-0.18, 0.18], z: [H, H + 1.0], m: flat(IRON) },        // pantograph
      { x: [-4.4, -3.4], y: [-0.95, 0.95], z: [H + 1.0, H + 1.1], m: flat(DARK) },
      ...bogies(L, W, [-L / 2 + 3.2, L / 2 - 3.2]),
    ],
  }
}

function wagon(kind) {
  const W = 2.8
  const hw = W / 2
  const deck = { x: [-9.5, 9.5], y: [-hw, hw], z: [0.55, 1.1], m: flat(DARK) }
  const parts = { L: 19.7, cx: 0, H: 4.0, boxes: [deck, ...bogies(19, W, [-6.8, 6.8])] }
  if (kind === 'cont') {
    const cols = [[36, 62, 138], [168, 172, 178], [196, 64, 40]]
    const mk = (x0, x1, c) => ({
      x: [x0, x1], y: [-hw + 0.15, hw - 0.15], z: [1.1, 3.65],
      m: (x, y, z, ax) => (ax === 2 ? [c[0] + 18, c[1] + 18, c[2] + 18, 0] : [c[0], c[1], c[2], 0]),
    })
    parts.boxes.push(mk(-9.3, -3.1, cols[0]), mk(-2.9, 3.3, cols[1]), mk(3.5, 9.3, cols[2]))
  } else if (kind === 'tank') {
    parts.boxes.push(
      { x: [-8.4, 8.4], y: [-1.2, 1.2], z: [1.1, 3.0], m: (x, y, z, ax) => (ax === 2 ? [226, 228, 226, 0] : [206, 208, 206, 0]) },
      { x: [-8.4, 8.4], y: [-0.8, 0.8], z: [3.0, 3.35], m: flat([226, 228, 226]) },
      { x: [-0.6, 0.6], y: [-0.4, 0.4], z: [3.35, 3.6], m: flat(IRON) })
  } else {
    parts.H = 3.9
    parts.boxes.push(
      { x: [-9.0, 9.0], y: [-hw + 0.1, hw - 0.1], z: [1.1, 3.4], m: (x, y, z, ax) => (ax === 2 ? [128, 98, 72, 0] : [112, 84, 62, 0]) },
      { x: [-8.8, 8.8], y: [-hw + 0.5, hw - 0.5], z: [3.4, 3.8], m: flat([100, 76, 56]) })
  }
  return parts
}

// ---------------------------------------------------------------- road vehicles
// Same boxes and ray caster as the trains. Body paint is drawn white and flagged (meta R = 128):
// the shader multiplies it by the vehicle's colour, so one sprite serves every colour.
// meta R = 255 marks what glows after dark (bus saloon, taxi sign); G marks head- and tail lights.
const PAINT = [244, 244, 244, 8]
const VGLASS = [34, 42, 54, 0]
const TYRE = [30, 31, 34, 0]

function car({ L, W, H, cab, bonnet = 0.85, glassTop }) {
  const hw = W / 2
  const [c0, c1] = cab                                  // cabin from c0 (rear) to c1 (front), along x
  const lamps = (x, y, z, ax, sg) => {
    if (ax === 0 && z > bonnet - 0.42 && z < bonnet - 0.06 && Math.abs(y) > hw - 0.5) return sg > 0 ? [255, 250, 225, 2] : [200, 30, 24, 4]
    return PAINT
  }
  const cabin = (x, y, z, ax) => {
    if (ax === 2) return PAINT
    if (z < glassTop) return VGLASS
    return PAINT
  }
  return {
    L, cx: 0, H, boxes: [
      { x: [-L / 2 + 0.25, L / 2 - 0.25], y: [-hw + 0.1, hw - 0.1], z: [0.08, 0.3], m: flat(TYRE) },
      { x: [-L / 2, L / 2], y: [-hw, hw], z: [0.3, bonnet], m: lamps },
      { x: [c0, c1], y: [-hw + 0.1, hw - 0.1], z: [bonnet, H], m: cabin },
    ],
  }
}

function taxi() {
  const m = car({ L: 4.9, W: 1.85, H: 1.47, cab: [-1.35, 1.0], glassTop: 1.36 })
  m.boxes.push({ x: [-0.45, 0.35], y: [-0.5, 0.5], z: [1.47, 1.78], m: () => [252, 204, 40, 1] })
  return m
}

function van() {
  const L = 5.3, W = 2.0, H = 2.35, hw = W / 2
  const body = (x, y, z, ax, sg) => {
    if (ax === 0 && z > 0.5 && z < 0.85 && Math.abs(y) > hw - 0.45) return sg > 0 ? [255, 250, 225, 2] : [200, 30, 24, 4]
    if (ax === 0 && sg > 0 && z > 1.2 && z < 1.95) return VGLASS
    if (ax === 1 && x > L / 2 - 1.3 && z > 1.25 && z < 1.95) return VGLASS
    return PAINT
  }
  return {
    L, cx: 0, H, boxes: [
      { x: [-L / 2 + 0.3, L / 2 - 0.3], y: [-hw + 0.1, hw - 0.1], z: [0.08, 0.35], m: flat(TYRE) },
      { x: [-L / 2, L / 2 - 0.6], y: [-hw, hw], z: [0.35, H], m: body },
      { x: [L / 2 - 0.6, L / 2], y: [-hw + 0.05, hw - 0.05], z: [0.35, 1.1], m: body },
    ],
  }
}

// ZVB city bus: white, blue skirt, a band of glass that is lit after dark.
const ZVB = [0, 86, 160]
function bus() {
  const L = 12.0, W = 2.55, H = 3.05, hw = W / 2
  const body = (x, y, z, ax, sg) => {
    if (ax === 2) return [236, 238, 238, 0]
    if (ax === 0) {
      if (z > 1.05 && z < 2.75 && Math.abs(y) < hw - 0.15 && sg > 0) return [VGLASS[0], VGLASS[1], VGLASS[2], 1]
      if (z > 0.45 && z < 0.8 && Math.abs(y) > hw - 0.55) return sg > 0 ? [255, 250, 225, 2] : [200, 30, 24, 4]
      return sg > 0 ? [ZVB[0], ZVB[1], ZVB[2], 0] : [236, 238, 238, 0]
    }
    if (z < 0.95) return [ZVB[0], ZVB[1], ZVB[2], 0]
    if (z > 1.2 && z < 2.55 && x > -L / 2 + 0.6 && x < L / 2 - 0.4) return [VGLASS[0], VGLASS[1], VGLASS[2], 1]
    return [236, 238, 238, 0]
  }
  return {
    L, cx: 0, H, boxes: [
      { x: [-L / 2 + 0.5, L / 2 - 0.5], y: [-hw + 0.15, hw - 0.15], z: [0.1, 0.35], m: flat(TYRE) },
      { x: [-L / 2, L / 2], y: [-hw, hw], z: [0.35, H - 0.2], m: body },
      { x: [-L / 2 + 0.4, L / 2 - 0.4], y: [-hw + 0.1, hw - 0.1], z: [H - 0.2, H], m: flat([236, 238, 238, 0]) },
      { x: [-2.5, 0.8], y: [-0.8, 0.8], z: [H, H + 0.28], m: flat([196, 200, 204, 0]) },
    ],
  }
}

function truck() {
  const L = 10.0, W = 2.5, H = 3.7, hw = W / 2
  const cab = (x, y, z, ax, sg) => {
    if (ax === 0 && sg > 0 && z > 1.7 && z < 2.6 && Math.abs(y) < hw - 0.2) return VGLASS
    if (ax === 0 && z > 0.55 && z < 0.95 && Math.abs(y) > hw - 0.5) return sg > 0 ? [255, 250, 225, 2] : PAINT
    if (ax === 1 && x > L / 2 - 1.0 && z > 1.7 && z < 2.5) return VGLASS
    return PAINT
  }
  const box = (x, y, z, ax, sg) => {
    if (ax === 0 && sg < 0 && z > 1.0 && z < 1.3 && Math.abs(y) > hw - 0.45) return [200, 30, 24, 4]
    return ax === 2 ? [226, 228, 230, 0] : [208, 210, 212, 0]
  }
  return {
    L, cx: 0, H, boxes: [
      { x: [-L / 2 + 0.6, L / 2 - 0.4], y: [-hw + 0.1, hw - 0.1], z: [0.1, 0.55], m: flat(TYRE) },
      { x: [L / 2 - 2.2, L / 2], y: [-hw, hw], z: [0.55, 3.0], m: cab },
      { x: [-L / 2, L / 2 - 2.4], y: [-hw, hw], z: [0.95, H], m: box },
      { x: [-L / 2, L / 2 - 2.2], y: [-hw + 0.3, hw - 0.3], z: [0.55, 0.95], m: flat(DARK) },
    ],
  }
}

export const VEHICLES = {
  sedan: car({ L: 4.7, W: 1.82, H: 1.45, cab: [-1.3, 0.95], glassTop: 1.34 }),
  hatch: car({ L: 4.15, W: 1.78, H: 1.5, cab: [-1.85, 0.75], glassTop: 1.38 }),
  suv: car({ L: 4.75, W: 1.92, H: 1.72, cab: [-2.1, 0.9], bonnet: 0.98, glassTop: 1.58 }),
  van: van(),
  taxi: taxi(),
  bus: bus(),
  truck: truck(),
}

// ---------------------------------------------------------------- Christmas market, deer
// Models face +y (the counter side); x runs along the front. `screen` numbers the sprite's columns for the
// cover cut (see market.js). Flags as above; on the market 1 marks bulbs (fairy lights, lit orbs) and 8
// counters and windows (lit while open, shuttered while closed).
const unit = (n, d) => { const l = Math.hypot(n[0], n[1], n[2]); return [n[0] / l, n[1] / l, n[2] / l, d / l] }

// a convex part from its planes and bounds
const solid = (planes, x, y, z, m) => ({ planes, x, y, z, m })

// gable roof, ridge along x: eaves at |y| = hw and height ze, ridge at zr
function gableX(x0, x1, hw, ze, zr, m) {
  const k = (zr - ze) / hw
  return solid([unit([1, 0, 0], x1), unit([-1, 0, 0], -x0), unit([0, 0, -1], -ze), unit([0, k, 1], zr), unit([0, -k, 1], zr)],
    [x0, x1], [-hw, hw], [ze, zr], m)
}

// gable roof, ridge along y (gable to the front)
function gableY(y0, y1, hw, ze, zr, m) {
  const k = (zr - ze) / hw
  return solid([unit([0, 1, 0], y1), unit([0, -1, 0], -y0), unit([0, 0, -1], -ze), unit([k, 0, 1], zr), unit([-k, 0, 1], zr)],
    [-hw, hw], [y0, y1], [ze, zr], m)
}

// n-sided upright prism, apothem a, centred on (cx, cy)
function ngon(n, a, z0, z1, m, cx = 0, cy = 0, ph = 0) {
  const P = [unit([0, 0, 1], z1), unit([0, 0, -1], -z0)]
  for (let i = 0; i < n; i++) {
    const f = ph + (i * 2 * Math.PI) / n, u = Math.cos(f), v = Math.sin(f)
    P.push(unit([u, v, 0], a + u * cx + v * cy))
  }
  const r = a / Math.cos(Math.PI / n)
  return solid(P, [cx - r, cx + r], [cy - r, cy + r], [z0, z1], m)
}

// n-sided pyramid: apothem a at height z0, apex at zt
function pyramid(n, a, z0, zt, m, ph = 0) {
  const k = (zt - z0) / a
  const P = [unit([0, 0, -1], -z0)]
  for (let i = 0; i < n; i++) {
    const f = ph + (i * 2 * Math.PI) / n
    P.push(unit([Math.cos(f) * k, Math.sin(f) * k, 1], zt))
  }
  const r = a / Math.cos(Math.PI / n)
  return solid(P, [-r, r], [-r, r], [z0, zt], m)
}

const ball = (x, y, z, r, m) => ({ sphere: [x, y, z, r], x: [x - r, x + r], y: [y - r, y + r], z: [z - r, z + r], m })

const HUTG = [46, 80, 56]          // the market's green huts
const TRIM = [228, 216, 188]
const HROOF = [104, 50, 40]
const GARL = [44, 74, 48]          // fir garland, with the fairy lights in it
const BULB = [250, 234, 186]
const INSIDE = [158, 112, 70]
const WOOD = [128, 86, 54]
const CANVAS = [238, 234, 224]
const POOL = { pool3: 3.0, pool4: 4.2, pool6: 6.0, pool8: 8.5 }

// fir garland on the lowest band of a roof slope, a bulb every other half metre
const eaveLights = (ze, band) => (x, y, z, ax, sg, n) => n[2] > 0.3 && n[2] < 0.99 && z < ze + band
  ? (Math.floor((x + y + 40) * 2) % 2 ? [BULB[0], BULB[1], BULB[2], 1] : [GARL[0], GARL[1], GARL[2], 0]) : null

function hut(L, W, H, zr) {
  const hw = W / 2, lights = eaveLights(H, 0.32)
  const front = (x, y, z, ax, sg) => {
    if (ax === 1 && sg > 0) {
      if (Math.abs(x) < L / 2 - 0.3 && z > 0.98 && z < H - 0.3) return [INSIDE[0], INSIDE[1], INSIDE[2], 8]
      if (z > 0.86 && z <= 0.98) return [TRIM[0], TRIM[1], TRIM[2], 0]
      if (z >= H - 0.3) return [TRIM[0], TRIM[1], TRIM[2], 0]          // name board
    }
    if (ax === 2) return [HROOF[0], HROOF[1], HROOF[2], 0]
    return z < 0.25 ? [70, 58, 46, 0] : [HUTG[0], HUTG[1], HUTG[2], 0]
  }
  return {
    L, cx: 0, H: zr, screen: true, boxes: [
      { x: [-L / 2, L / 2], y: [-hw, hw], z: [0, H], m: front },
      gableX(-L / 2 - 0.15, L / 2 + 0.15, hw + 0.5, H, zr, (...a) => lights(...a) || [HROOF[0], HROOF[1], HROOF[2], 0]),
    ],
  }
}

function pavilion() {
  const hw = 2.5, ze = 2.5, lights = eaveLights(ze, 0.3)
  const post = (x, y) => ({ x: [x - 0.14, x + 0.14], y: [y - 0.14, y + 0.14], z: [0, ze], m: flat(WOOD) })
  return {
    L: 5, cx: 0, H: 4.1, screen: true, boxes: [
      pyramid(4, hw + 0.1, ze, 4.1, (...a) => lights(...a) || [CANVAS[0], CANVAS[1], CANVAS[2], 0]),
      post(-2.3, -2.3), post(2.3, -2.3), post(-2.3, 2.3), post(2.3, 2.3),
      ngon(8, 1.15, 0, 1.1, (x, y, z, ax) => (ax === 2 ? [INSIDE[0], INSIDE[1], INSIDE[2], 8] : [WOOD[0], WOOD[1], WOOD[2], 0])),
    ],
  }
}

// merry-go-round, 8-fold symmetric: turning it by 45 degrees changes nothing, so 8 headings make a full turn
function carousel() {
  const R = 5.0, seg = (x, y, n) => Math.floor(((Math.atan2(y, x) + 2 * Math.PI) / (2 * Math.PI)) * n + 0.5) % n
  const roof = (x, y, z, ax, sg, nn) => {
    if (nn[2] < 0) return [190, 150, 90, 0]
    return seg(x, y, 16) % 2 ? [202, 40, 44, 0] : [240, 234, 224, 0]
  }
  const valance = (x, y, z, ax) => (ax === 2 ? [206, 44, 46, 0]
    : seg(x, y, 64) % 2 ? [BULB[0], BULB[1], BULB[2], 1] : [214, 176, 90, 0])
  const boxes = [
    ngon(16, R, 0, 0.45, (x, y, z, ax) => (ax === 2 ? [150, 110, 72, 0] : [176, 40, 44, 0])),
    ngon(8, 0.75, 0.45, 3.0, () => [222, 188, 104, 0], 0, 0, Math.PI / 8),
    ngon(16, R + 0.25, 2.9, 3.35, valance),
    pyramid(16, R + 0.35, 3.35, 5.3, roof),
    ball(0, 0, 5.45, 0.32, () => [230, 196, 100, 1]),
  ]
  for (let i = 0; i < 8; i++) {
    const f = (i * Math.PI) / 4
    boxes.push(ball(3.5 * Math.cos(f), 3.5 * Math.sin(f), 1.25, 0.42, () => (i % 2 ? [244, 240, 232, 0] : [196, 140, 96, 0])))
  }
  return { L: 2 * R, cx: 0, H: 5.8, screen: true, ks: [0, 1, 2, 3, 4, 5, 6, 7], boxes }
}

// the Fondue Chalet: log walls, gable to the lake, windows lit while it is open
function chalet() {
  const L = 11, W = 7, H = 3.1, zr = 5.5, lights = eaveLights(H, 0.4)
  const wall = (x, y, z, ax, sg) => {
    if (ax === 2) return [96, 70, 50, 0]
    const u = ax === 1 ? x : y, half = ax === 1 ? L / 2 : W / 2
    if (ax === 1 && sg > 0 && Math.abs(x) < 0.6 && z < 2.2) return [64, 40, 28, 0]                    // door
    if (z > 1.0 && z < 2.25 && Math.abs(u) < half - 0.6 && ((u + 20) % 2.2) > 1.0) return [INSIDE[0], INSIDE[1], INSIDE[2], 8]
    return z < 0.4 ? [88, 80, 72, 0] : [WOOD[0], WOOD[1], WOOD[2], 0]
  }
  const roof = (x, y, z, ax, sg, n) => {
    const v = lights(x, y, z, ax, sg, n)
    if (v) return v
    if (ax === 1) return [WOOD[0] + 12, WOOD[1] + 8, WOOD[2] + 6, 0]             // gable ends
    return [76, 70, 66, 0]
  }
  return {
    L, cx: 0, H: zr, screen: true, boxes: [
      { x: [-L / 2, L / 2], y: [-W / 2, W / 2], z: [0, H], m: wall },
      gableY(-W / 2 - 0.4, W / 2 + 0.4, L / 2 + 0.6, H, zr, roof),
    ],
  }
}

// a playhouse of the Elfendörfli
function elf() {
  const m = (x, y, z, ax, sg) => {
    if (ax === 1 && sg > 0 && Math.abs(x) < 0.22 && z < 0.8) return [168, 52, 40, 0]
    if (ax === 0 && Math.abs(y) < 0.2 && z > 0.45 && z < 0.8) return [INSIDE[0], INSIDE[1], INSIDE[2], 8]
    return [234, 224, 198, 0]
  }
  return {
    L: 1.4, cx: 0, H: 1.65, screen: true, boxes: [
      { x: [-0.7, 0.7], y: [-0.6, 0.6], z: [0, 1.0], m },
      gableX(-0.8, 0.8, 0.78, 1.0, 1.65, () => [180, 46, 38, 0]),
    ],
  }
}

function orb() {
  return {
    L: 0.8, cx: 0, H: 1.75, screen: true, boxes: [
      { x: [-0.08, 0.08], y: [-0.08, 0.08], z: [0, 1.1], m: flat([60, 62, 66]) },
      ball(0, 0, 1.38, 0.38, () => [236, 238, 242, 1]),
    ],
  }
}

function lighttree() {
  const m = (x, y, z) => (Math.floor(z * 2.6 + ((Math.atan2(y, x) + Math.PI) / Math.PI) * 3) % 2
    ? [BULB[0], BULB[1], BULB[2], 1] : [40, 82, 52, 0])
  return {
    L: 2, cx: 0, H: 2.9, screen: true, boxes: [
      { x: [-0.12, 0.12], y: [-0.12, 0.12], z: [0, 0.35], m: flat(WOOD) },
      pyramid(8, 0.95, 0.35, 2.9, m, Math.PI / 8),
    ],
  }
}

// deer fence: a wooden post at the start of each section, wire mesh to the next
function fence() {
  const L = 3.0
  return {
    L, cx: 0, H: 1.7, screen: true, boxes: [
      { x: [-L / 2, -L / 2 + 0.22], y: [-0.11, 0.11], z: [0, 1.7], m: flat([112, 86, 62]) },
      { x: [-L / 2, L / 2], y: [-0.03, 0.03], z: [0.04, 1.6], m: (x, y, z) => (z > 1.38 ? [104, 80, 58, 0] : [160, 162, 158, 16]) },
    ],
  }
}

// Fallow deer in winter coat: dark grey-brown back, white belly and rump. Front at +x, as for vehicles.
// pose: 0 standing, 1 grazing, 2 lying. Drawn a quarter larger than life so that they read on the map;
// a doe is 0.88 of the buck.
const COAT = [92, 74, 58], PALE = [232, 226, 214], DARKC = [56, 46, 38], ANTLER = [206, 188, 150]
function deer(buck, pose) {
  const f = 1.25 * (buck ? 1.0 : 0.88)
  const sc = ([a, b]) => [a * f, b * f]
  const coat = (x, y, z, ax, sg) => {
    if (ax === 0 && sg < 0) return [PALE[0], PALE[1], PALE[2], 0]              // rump
    if (z < (pose === 2 ? 0.14 : 0.58) * f) return [PALE[0], PALE[1], PALE[2], 0]
    if (ax === 2 && Math.abs(y) < 0.06) return [DARKC[0], DARKC[1], DARKC[2], 0]
    return [COAT[0], COAT[1], COAT[2], 0]
  }
  const fur = flat(COAT), leg = flat(DARKC)
  const b = []
  if (pose === 2) {
    b.push({ x: sc([-0.6, 0.48]), y: sc([-0.25, 0.25]), z: sc([0, 0.46]), m: coat })
    b.push({ x: sc([0.36, 0.58]), y: sc([-0.09, 0.09]), z: sc([0.36, 0.76]), m: fur })
    b.push({ x: sc([0.5, 0.8]), y: sc([-0.09, 0.09]), z: sc([0.64, 0.84]), m: fur })
  } else {
    b.push({ x: sc([0.36, 0.52]), y: sc([-0.17, 0.17]), z: sc([0, 0.52]), m: leg })
    b.push({ x: sc([-0.52, -0.36]), y: sc([-0.17, 0.17]), z: sc([0, 0.52]), m: leg })
    b.push({ x: sc([-0.62, 0.56]), y: sc([-0.21, 0.21]), z: sc([0.48, 0.92]), m: coat })
    if (pose === 0) {
      b.push({ x: sc([0.44, 0.7]), y: sc([-0.1, 0.1]), z: sc([0.8, 1.14]), m: fur })
      b.push({ x: sc([0.62, 0.94]), y: sc([-0.09, 0.09]), z: sc([1.02, 1.21]), m: fur })
    } else {
      b.push({ x: sc([0.5, 0.78]), y: sc([-0.1, 0.1]), z: sc([0.42, 0.86]), m: fur })
      b.push({ x: sc([0.72, 1.0]), y: sc([-0.09, 0.09]), z: sc([0.1, 0.36]), m: fur })
    }
  }
  if (buck && pose !== 1) {
    const z0 = (pose === 2 ? 0.82 : 1.19) * f
    b.push({ x: sc([0.5, 0.76]), y: sc([-0.32, 0.32]), z: [z0, z0 + 0.44 * f], m: (x, y) => (Math.abs(y) < 0.1 * f ? null : [ANTLER[0], ANTLER[1], ANTLER[2], 0]) })
  }
  return { L: 1.6 * f, cx: 0, H: 1.6 * f, screen: true, boxes: b }
}

// Cows on the pastures: Braunvieh (grey-brown, a pale ring round the dark muzzle, a pale line along the back) and
// Fleckvieh (red patches on white, a red ring round the eyes, pink muzzle), each with a bell. Front at +x;
// pose: 0 standing, 1 grazing, 2 lying. Drawn a fifth larger than life.
const BV = { coat: [124, 104, 88], low: [150, 134, 118], back: [152, 136, 118], leg: [100, 84, 72], pale: [220, 210, 192], nose: [44, 38, 36] }
const FV = { coat: [236, 230, 220], low: [232, 226, 216], back: [236, 230, 220], leg: [226, 220, 210], red: [160, 78, 44], nose: [214, 168, 152] }
const HOOF = [50, 44, 40], UDDER = [226, 172, 160], BELL = [206, 168, 72]
function cow(breed, pose) {
  const f = 1.2
  const fv = breed === 1, C = fv ? FV : BV
  const col = c => [c[0], c[1], c[2], 0]
  const B = (x, y, z, m) => ({ x: [x[0] * f, x[1] * f], y: [y[0] * f, y[1] * f], z: [z[0] * f, z[1] * f], m })
  const low = pose === 2 ? 0.22 : 0.86
  const coat = (x, y, z, ax, sg) => {
    x /= f; y /= f; z /= f
    if (fv) {
      const p = Math.sin(x * 3.7 + 0.8) + Math.sin(z * 6.1 + Math.abs(y) * 2.0 + 1.1) + 0.7 * Math.sin((x - z) * 8.3)
      return col(p > 0.3 && z > low ? C.red : C.coat)
    }
    if (ax === 2 && sg > 0 && Math.abs(y) < 0.08) return col(C.back)
    return col(z < low ? C.low : C.coat)
  }
  // a head from x0 to x1 and z0 to z1, the muzzle at the front end, or at the bottom when grazing
  const head = (x0, x1, z0, z1, down) => (x, y, z) => {
    x /= f; y /= f; z /= f
    const mz = down ? z - z0 : x1 - x
    if (mz < 0.07) return col(C.nose)
    if (mz < 0.14 && !fv) return col(C.pale)
    if (fv && Math.abs(y) > 0.09 && mz > 0.2 && mz < 0.3) return col(C.red)
    return col(C.coat)
  }
  const ears = (x, y) => (Math.abs(y / f) < 0.17 ? null : col(fv ? C.red : C.coat))
  const leg = (x, y, z) => col(z / f < 0.08 ? HOOF : C.leg)
  const b = []
  if (pose === 2) {
    b.push(B([-0.92, 0.8], [-0.44, 0.44], [0, 0.78], coat))
    b.push(B([0.68, 0.98], [-0.18, 0.18], [0.45, 0.95], coat))
    b.push(B([0.92, 1.3], [-0.16, 0.16], [0.56, 0.9], head(0.92, 1.3, 0.56, 0.9, false)))
    b.push(B([0.97, 1.05], [-0.3, 0.3], [0.82, 0.9], ears))
    b.push(B([0.86, 0.96], [-0.07, 0.07], [0.36, 0.48], flat(BELL)))
  } else {
    b.push(B([0.5, 0.72], [-0.34, 0.34], [0, 0.78], leg))
    b.push(B([-0.82, -0.6], [-0.34, 0.34], [0, 0.78], leg))
    b.push(B([-0.92, 0.8], [-0.41, 0.41], [0.72, 1.42], coat))
    b.push(B([-0.62, -0.3], [-0.16, 0.16], [0.56, 0.74], flat(UDDER)))
    b.push(B([-0.99, -0.92], [-0.04, 0.04], [0.5, 1.4], (x, y, z) => col(z / f < 0.66 ? (fv ? C.coat : C.nose) : C.coat)))
    if (pose === 0) {
      b.push(B([0.7, 1.0], [-0.2, 0.2], [0.95, 1.42], coat))
      b.push(B([0.95, 1.38], [-0.16, 0.16], [1.0, 1.38], head(0.95, 1.38, 1.0, 1.38, false)))
      b.push(B([1.0, 1.08], [-0.3, 0.3], [1.3, 1.38], ears))
      b.push(B([0.92, 1.02], [-0.07, 0.07], [0.82, 0.95], flat(BELL)))
    } else {
      b.push(B([0.72, 1.05], [-0.18, 0.18], [0.55, 1.3], coat))
      b.push(B([0.98, 1.36], [-0.16, 0.16], [0.05, 0.45], head(0.98, 1.36, 0.05, 0.45, true)))
      b.push(B([1.04, 1.12], [-0.3, 0.3], [0.36, 0.44], ears))
      b.push(B([0.95, 1.05], [-0.07, 0.07], [0.48, 0.6], flat(BELL)))
    }
  }
  return { L: 2.5 * f, cx: 0, H: 1.5 * f, screen: true, boxes: b }
}

// ---------------------------------------------------------------- boats on the Zugersee
// Front (bow) at +x. Boats float on the lake surface: h = 0 is the waterline. `nocover`: nothing on the map
// hides them, so the meta alpha stays 0 and the shader skips the cover cut.

// an upright prism on a rotated rectangle: centre (cx, cy), length along angle `ang`, width across
function obox(cx, cy, len, wid, ang, z0, z1, m) {
  const u = [Math.cos(ang), Math.sin(ang)], v = [-u[1], u[0]]
  const du = u[0] * cx + u[1] * cy, dv = v[0] * cx + v[1] * cy
  const P = [unit([0, 0, 1], z1), unit([0, 0, -1], -z0),
    unit([u[0], u[1], 0], du + len / 2), unit([-u[0], -u[1], 0], -du + len / 2),
    unit([v[0], v[1], 0], dv + wid / 2), unit([-v[0], -v[1], 0], -dv + wid / 2)]
  const rx = Math.abs(u[0]) * len / 2 + Math.abs(v[0]) * wid / 2, ry = Math.abs(u[1]) * len / 2 + Math.abs(v[1]) * wid / 2
  return solid(P, [cx - rx, cx + rx], [cy - ry, cy + ry], [z0, z1], m)
}

// a hull: transom at -L/2, straight sides, a bow that narrows to a point at +L/2 over its last `bow` metres
function hull(L, W, z0, z1, bow, m, stern = 0) {
  const hw = W / 2, xs = L / 2 - bow
  const P = [unit([0, 0, 1], z1), unit([0, 0, -1], -z0), unit([0, 1, 0], hw), unit([0, -1, 0], hw),
    unit([hw / bow, 1, 0], hw * (L / 2) / bow), unit([hw / bow, -1, 0], hw * (L / 2) / bow)]
  if (stern > 0) P.push(unit([-hw / stern, 1, 0], hw * (L / 2) / stern), unit([-hw / stern, -1, 0], hw * (L / 2) / stern))
  else P.push(unit([-1, 0, 0], L / 2))
  return solid(P, [-L / 2, L / 2], [-hw, hw], [z0, z1], m)
}

const MGLASS = [36, 48, 64]
const LAMPW = [255, 250, 228]

// A Swiss lake motor ship: white hull with a navy sheer band, saloon decks with window bands and a blue
// stripe under each, the wheelhouse forward on the top deck with the mast and its white masthead light,
// the Swiss flag at the stern. c: { band, boot, roof, trim } colours.
// upper: [from, to] of the upper saloon as fractions of the length from the stern (MS Rigi keeps an open
// deck aft); wl: length of the wheelhouse; dress: dressing lines from the stem over the mast to the
// stern, with bulbs that light after dark.
function ship({ L, W, decks = 2, c, wheel = 0.62, upper = null, wl = 3.0, dress = false }) {
  const hw = W / 2, zf = 1.35, dh = 2.35
  const bow = Math.min(0.24 * L, 9)
  const paint = (x, y, z, ax) => {
    if (ax === 2) return [c.deck[0], c.deck[1], c.deck[2], 0]
    if (z < 0.28) return [c.boot[0], c.boot[1], c.boot[2], 0]
    if (z > zf - 0.42) return [c.band[0], c.band[1], c.band[2], 0]
    return [WHITE[0], WHITE[1], WHITE[2], 0]
  }
  const b = [hull(L, W, 0, zf, bow, paint, 2.2)]
  const rail = (x0, x1, y0, y1, z) => b.push({ x: [x0, x1], y: [y0, y1], z: [z, z + 1.0],
    m: (x, y, zz, ax) => (ax === 2 ? null : [WHITE[0], WHITE[1], WHITE[2], 16]) })
  // saloon decks, each a little shorter than the one below; the lower one stops short of the foredeck
  let x0 = -L / 2 + 2.0, x1 = L / 2 - bow * 0.85
  const spans = []
  for (let d = 0; d < decks; d++) {
    const za = zf + d * dh, zb = za + dh
    const inset = 0.35 + 0.25 * d
    let sx0 = x0, sx1 = x1
    if (d === 1 && upper) { sx0 = -L / 2 + upper[0] * L; sx1 = Math.min(x1, -L / 2 + upper[1] * L) }
    spans.push([sx0, sx1, inset])
    b.push({ x: [sx0, sx1], y: [-hw + inset, hw - inset], z: [za, zb], m: (x, y, z, ax) => {
      if (ax === 2) return [c.roof[0], c.roof[1], c.roof[2], 0]
      if (z > za + 0.75 && z < zb - 0.45 && (ax === 1 ? ((x - sx0 + 0.4) % 1.9) < 1.5 : Math.abs(y) < hw - inset - 0.5))
        return [MGLASS[0], MGLASS[1], MGLASS[2], 1]
      if (z > za + 0.45 && z < za + 0.62) return [c.band[0], c.band[1], c.band[2], 0]          // blue stripe
      if (z > zb - 0.3) return [c.trim[0], c.trim[1], c.trim[2], 0]
      return [WHITE[0], WHITE[1], WHITE[2], 0]
    } })
    // the open deck around and behind a shorter saloon above
    if (d === 1 && upper) rail(spans[0][0] + 0.2, sx0, -hw + 0.6, hw - 0.6, za)
    // the foredeck railing
    if (d === 0) rail(sx1, L / 2 - bow * 0.45, -hw + 0.5, hw - 0.5, zf)
    x0 += 1.6 + 0.8 * d
    x1 -= 2.4 + 1.6 * d
  }
  const zt = zf + decks * dh
  const [rx0, rx1, rin] = spans[spans.length - 1]
  // sun deck railing over the top saloon (open: the deck shows through the top)
  rail(rx0 + 0.2, rx1 - 0.2, -hw + rin + 0.3, hw - rin - 0.3, zt)
  // wheelhouse at the front of the top deck
  const wx1 = rx1 - 0.6, wx0 = wx1 - wl
  b.push({ x: [wx0, wx1], y: [-wheel * hw, wheel * hw], z: [zt, zt + 2.2], m: (x, y, z, ax) => {
    if (ax === 2) return [c.roof[0], c.roof[1], c.roof[2], 0]
    if (z > zt + 1.0 && z < zt + 1.95) return [MGLASS[0], MGLASS[1], MGLASS[2], 1]
    return [WHITE[0], WHITE[1], WHITE[2], 0]
  } })
  // mast with the masthead light on the wheelhouse roof
  const mx = wx0 + Math.min(1.2, wl * 0.3), mz = zt + 4.6
  b.push({ x: [mx - 0.15, mx + 0.15], y: [-0.15, 0.15], z: [zt + 2.2, mz], m: flat(WHITE) })
  b.push({ x: [mx - 0.2, mx + 0.2], y: [-0.2, 0.2], z: [mz - 0.3, mz + 0.15], m: () => [LAMPW[0], LAMPW[1], LAMPW[2], 2] })
  // the flag at the stern
  b.push({ x: [-L / 2 + 0.3, -L / 2 + 0.45], y: [-0.06, 0.06], z: [zf, zf + 2.6], m: flat(c.trim) })
  b.push({ x: [-L / 2 - 0.9, -L / 2 + 0.3], y: [-0.04, 0.04], z: [zf + 1.9, zf + 2.6],
    m: (x, y, z) => (Math.abs(x + L / 2 + 0.3) < 0.2 && Math.abs(z - zf - 2.25) < 0.22) || Math.abs(z - zf - 2.25) < 0.08 && Math.abs(x + L / 2 + 0.3) < 0.36 ? [250, 250, 250, 0] : [214, 30, 36, 0] })
  if (dress) {
    const FL = [[214, 40, 40], [240, 200, 40], [40, 140, 70], [30, 80, 170], [245, 245, 240]]
    const line = (ax, az, bx, bz) => {
      const n = Math.max(2, Math.round(Math.hypot(bx - ax, bz - az) / 0.9))
      for (let i = 1; i < n; i++) {
        const x = ax + (bx - ax) * i / n, z = az + (bz - az) * i / n - 0.5 * Math.sin(Math.PI * i / n)
        const f = FL[i % FL.length]
        b.push({ x: [x - 0.16, x + 0.16], y: [-0.06, 0.06], z: [z - 0.34, z], m: () => [f[0], f[1], f[2], 1] })
      }
    }
    line(L / 2 - 0.2, zf + 1.0, mx, mz)
    line(mx, mz, -L / 2 + 0.4, zf + 2.6)
  }
  return { L, cx: 0, H: zt + 4.8, nocover: true, boxes: b }
}

// MS Schwan (1920s style, 17.2 x 3.6 m): a long low saloon with a window band and a pale roof, an open
// stern deck, a mast on the roof forward, the flag at the stern.
function schwan(c) {
  const L = 17.2, W = 3.6, hw = W / 2, zf = 0.95, bow = 3.6
  const paint = (x, y, z, ax) => (ax === 2 ? [c.deck[0], c.deck[1], c.deck[2], 0] : z < 0.22 ? [c.boot[0], c.boot[1], c.boot[2], 0] : z > zf - 0.16 ? [c.trim[0], c.trim[1], c.trim[2], 0] : [WHITE[0], WHITE[1], WHITE[2], 0])
  const b = [hull(L, W, 0, zf, bow, paint, 1.6)]
  const x0 = -L / 2 + 2.6, x1 = L / 2 - bow * 0.9, zb = zf + 1.95
  b.push({ x: [x0, x1], y: [-hw + 0.25, hw - 0.25], z: [zf, zb], m: (x, y, z, ax) => {
    if (ax === 2) return [c.roof[0], c.roof[1], c.roof[2], 0]
    if (z > zf + 0.7 && z < zb - 0.35 && (ax === 1 ? ((x - x0 + 0.3) % 1.15) < 0.9 : Math.abs(y) < hw - 0.6))
      return [MGLASS[0], MGLASS[1], MGLASS[2], 1]
    return [WHITE[0], WHITE[1], WHITE[2], 0]
  } })
  // the roof overhangs a little, pale grey
  b.push({ x: [x0 - 0.3, x1 + 0.2], y: [-hw + 0.12, hw - 0.12], z: [zb, zb + 0.14], m: flat(c.roof) })
  b.push({ x: [-L / 2 + 0.6, x0], y: [-hw + 0.25, hw - 0.25], z: [zf, zf + 0.85],
    m: (x, y, z, ax) => (ax === 2 ? null : [WHITE[0], WHITE[1], WHITE[2], 16]) })
  const mx = x1 - 2.2, mz = zb + 2.6
  b.push({ x: [mx - 0.1, mx + 0.1], y: [-0.1, 0.1], z: [zb, mz], m: flat(WHITE) })
  b.push({ x: [mx - 0.15, mx + 0.15], y: [-0.15, 0.15], z: [mz - 0.25, mz + 0.1], m: () => [LAMPW[0], LAMPW[1], LAMPW[2], 2] })
  b.push({ x: [-L / 2 + 0.25, -L / 2 + 0.37], y: [-0.05, 0.05], z: [zf, zf + 1.9], m: flat(c.trim) })
  b.push({ x: [-L / 2 - 0.55, -L / 2 + 0.25], y: [-0.04, 0.04], z: [zf + 1.4, zf + 1.9],
    m: (x, y, z) => (Math.abs(x + L / 2 + 0.15) < 0.14 && Math.abs(z - zf - 1.65) < 0.16) || Math.abs(z - zf - 1.65) < 0.06 && Math.abs(x + L / 2 + 0.15) < 0.25 ? [250, 250, 250, 0] : [214, 30, 36, 0] })
  return { L, cx: 0, H: mz + 0.2, nocover: true, boxes: b }
}

// A racing shell with six rowers on sweep oars, front (bow) at +x; the rowers face the stern.
// pose 0 catch (blades toward the bow), 1 drive, 2 finish (blades toward the stern).
// c: { hull, top, blade } colours. Shafts and blades are drawn thicker than life so they read on the map.
function shell(pose, c) {
  const L = 15.4, hw = 0.29
  const b = []
  b.push({ ...hull(L, 2 * hw, 0, 0.24, 4.2, (x, y, z, ax) => (ax === 2 && Math.abs(x) < 4.9 ? [70, 66, 60, 0] : [c.hull[0], c.hull[1], c.hull[2], 0]), 4.2) })
  const lean = [-0.24, 0, 0.18][pose]                    // toward the stern at the catch, the bow at the finish
  const theta = [0.72, 0.05, -0.62][pose]
  for (let i = 0; i < 6; i++) {
    const x = 3.75 - i * 1.5, side = i % 2 ? -1 : 1        // stroke seat nearest the stern
    b.push({ x: [x - 0.16 + lean, x + 0.16 + lean], y: [-0.18, 0.18], z: [0.24, 0.84], m: flat(c.top) })
    b.push(ball(x + lean * 1.3, 0, 0.98, 0.14, flat([214, 170, 138])))
    // rigger and oar: pivot 0.85 m out, 0.45 m of handle inboard, 2.9 m of shaft out to the blade
    const px = x - 0.25, py = side * 0.85
    b.push(obox(px, side * 0.55, 0.12, 0.62, 0, 0.3, 0.38, flat([150, 152, 156])))
    const u = [Math.sin(theta), side * Math.cos(theta)]
    const sc = [px + u[0] * 1.2, py + u[1] * 1.2]
    b.push(obox(sc[0], sc[1], 3.3, 0.16, Math.atan2(u[1], u[0]), 0.36, 0.48, flat([236, 236, 230])))
    const bc = [px + u[0] * 3.05, py + u[1] * 3.05]
    b.push(obox(bc[0], bc[1], 0.55, 0.3, Math.atan2(u[1], u[0]), 0.3, 0.5, flat(c.blade)))
  }
  // all-round white lights at bow and stern (rowing in the dark)
  b.push({ x: [L / 2 - 0.55, L / 2 - 0.3], y: [-0.1, 0.1], z: [0.24, 0.5], m: () => [LAMPW[0], LAMPW[1], LAMPW[2], 2] })
  b.push({ x: [-L / 2 + 0.3, -L / 2 + 0.55], y: [-0.1, 0.1], z: [0.24, 0.5], m: () => [LAMPW[0], LAMPW[1], LAMPW[2], 2] })
  return { L, cx: 0, H: 1.2, nocover: true, boxes: b }
}

const SCZ = { hull: [236, 236, 232], top: [24, 70, 150], blade: [24, 70, 150] }
const ZSS = { band: [22, 64, 128], boot: [30, 40, 70], roof: [214, 218, 220], trim: [60, 64, 70], deck: [150, 156, 150] }

export const BOATS = {
  shell0: shell(0, SCZ), shell1: shell(1, SCZ), shell2: shell(2, SCZ),
  // MS Zug (2003): two full saloon decks and a long wheelhouse lounge on top
  shipZ: ship({ L: 45.6, W: 9.2, decks: 2, c: ZSS, wl: 9.0, wheel: 0.8 }),
  // MS Rigi (1992): lower, the upper saloon forward with an open deck aft, dressed overall
  shipR: ship({ L: 46.5, W: 9.5, decks: 2, c: ZSS, upper: [0.42, 0.9], wl: 3.4, dress: true }),
  shipS: schwan(ZSS),
}

const lightPool = R => ({ L: 2 * R, cx: 0, H: 0.01, pool: R, ks: [0], boxes: [{ x: [-R, R], y: [-R, R], z: [0, 0.01], m: flat([0, 0, 0]) }] })

export const MARKET = {
  hut: hut(3.0, 2.2, 2.25, 2.95),
  hutL: hut(4.0, 2.6, 2.4, 3.15),
  pavilion: pavilion(),
  carousel: carousel(),
  chalet: chalet(),
  elf: elf(),
  orb: orb(),
  lighttree: lighttree(),
  fence: fence(),
  buck0: deer(true, 0), buck1: deer(true, 1), buck2: deer(true, 2),
  doe0: deer(false, 0), doe1: deer(false, 1), doe2: deer(false, 2),
  bv0: cow(0, 0), bv1: cow(0, 1), bv2: cow(0, 2), fv0: cow(1, 0), fv1: cow(1, 1), fv2: cow(1, 2),
  ...Object.fromEntries(Object.entries(POOL).map(([id, R]) => [id, lightPool(R)])),
}

export const MODELS = {
  ...VEHICLES,
  ...MARKET,
  ...BOATS,
  kEnd: coach({ L: 25.2, H: 4.6, rows: [[1.3, 2.25], [2.95, 3.85]], doors: [-6.2, 6.2], cab: true, pan: true }),
  kMid: coach({ L: 24.6, H: 4.6, rows: [[1.3, 2.25], [2.95, 3.85]], doors: [-6.2, 6.2] }),
  fEnd: coach({ L: 17.9, H: 3.95, rows: [[1.45, 2.65]], doors: [-4.6, 4.6], cab: true, pan: true, lampLow: 0.9 }),
  fMid: coach({ L: 15.6, H: 3.95, rows: [[1.45, 2.65]], doors: [-3.6, 3.6] }),
  loco: loco({}),
  dd: coach({ L: 26.5, H: 4.6, rows: [[1.3, 2.25], [2.95, 3.85]], doors: [-8, 8] }),
  ddCab: coach({ L: 26.0, H: 4.6, rows: [[1.3, 2.25], [2.95, 3.85]], doors: [-8, 8], cab: true }),
  wCont: wagon('cont'),
  wTank: wagon('tank'),
  wBox: wagon('box'),
}

// ---------------------------------------------------------------- ray casting
function bounds(model) {
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity
  const xs = model.boxes.flatMap(b => [b.x[0], b.x[1]])
  const ys = model.boxes.flatMap(b => [b.y[0], b.y[1]])
  const zs = model.boxes.flatMap(b => [b.z[0], b.z[1]])
  const bx = [Math.min(...xs), Math.max(...xs)], by = [Math.min(...ys), Math.max(...ys)], bz = [0, Math.max(...zs)]
  for (let k = 0; k < HEADINGS; k++) {
    const th = (k / HEADINGS) * Math.PI * 2, c = Math.cos(th), s = Math.sin(th)
    for (const x of bx) for (const y of by) for (const z of bz) {
      for (const sh of [0, 1]) {                    // the car, and its shadow on the ground
        const lx = x, ly = y
        let a = lx * c - ly * s, b = lx * s + ly * c, h = z
        if (sh) { a += 1.2027 * z; b += 0.4377 * z; h = 0 }
        const px = S * (a - b), py = -(S / 2) * (a + b) - KH * h
        x0 = Math.min(x0, px); x1 = Math.max(x1, px); y0 = Math.min(y0, py); y1 = Math.max(y1, py)
      }
    }
  }
  return { ax: Math.ceil(-x0) + 2, ay: Math.ceil(-y0) + 2, w: Math.ceil(x1 - x0) + 4, h: Math.ceil(y1 - y0) + 4, x0: bx[0], x1: bx[1] }
}

function hitBox(b, ox, oy, oz, dx, dy, dz) {
  let tn = -Infinity, tf = Infinity, ax = -1, sg = 0
  const o = [ox, oy, oz], d = [dx, dy, dz]
  const lo = [b.x[0], b.y[0], b.z[0]], hi = [b.x[1], b.y[1], b.z[1]]
  for (let i = 0; i < 3; i++) {
    if (Math.abs(d[i]) < 1e-9) {
      if (o[i] < lo[i] || o[i] > hi[i]) return null
      continue
    }
    let t1 = (lo[i] - o[i]) / d[i], t2 = (hi[i] - o[i]) / d[i]
    let s = -1
    if (t1 > t2) { const t = t1; t1 = t2; t2 = t; s = 1 }
    if (t1 > tn) { tn = t1; ax = i; sg = s }
    if (t2 < tf) tf = t2
    if (tn > tf) return null
  }
  return ax < 0 ? null : { t: tn, ax, sg }
}

function hitPlanes(P, ox, oy, oz, dx, dy, dz) {
  let tn = -Infinity, tf = Infinity, nb = null
  for (const q of P) {
    const dn = q[0] * dx + q[1] * dy + q[2] * dz
    const on = q[0] * ox + q[1] * oy + q[2] * oz - q[3]
    if (Math.abs(dn) < 1e-12) {
      if (on > 0) return null
      continue
    }
    const t = -on / dn
    if (dn < 0) { if (t > tn) { tn = t; nb = q } } else if (t < tf) tf = t
    if (tn > tf) return null
  }
  return nb ? { t: tn, n: nb } : null
}

function hitSphere(q, ox, oy, oz, dx, dy, dz) {
  const fx = ox - q[0], fy = oy - q[1], fz = oz - q[2]
  const A = dx * dx + dy * dy + dz * dz, B = fx * dx + fy * dy + fz * dz, C = fx * fx + fy * fy + fz * fz - q[3] * q[3]
  const D = B * B - A * C
  if (D < 0) return null
  const t = (-B - Math.sqrt(D)) / A
  const hx = fx + t * dx, hy = fy + t * dy, hz = fz + t * dz
  return { t, n: [hx / q[3], hy / q[3], hz / q[3]] }
}

// Where a ray first meets a part: { t, n (unit normal), ax (its main axis), sg }
function hitPart(p, ox, oy, oz, dx, dy, dz) {
  let r
  if (p.planes) r = hitPlanes(p.planes, ox, oy, oz, dx, dy, dz)
  else if (p.sphere) r = hitSphere(p.sphere, ox, oy, oz, dx, dy, dz)
  else {
    r = hitBox(p, ox, oy, oz, dx, dy, dz)
    if (r) { r.n = [0, 0, 0]; r.n[r.ax] = r.sg }
    return r
  }
  if (!r) return null
  const n = r.n, a0 = Math.abs(n[0]), a1 = Math.abs(n[1]), a2 = Math.abs(n[2])
  r.ax = a0 >= a1 && a0 >= a2 ? 0 : a1 >= a2 ? 1 : 2
  r.sg = n[r.ax] < 0 ? -1 : 1
  return r
}

// A pool of lamp light on the ground, radius R metres: warm colour, alpha = intensity (drawn additively)
function pool(R, w, h, anx, any) {
  const col = new Uint8Array(w * h * 4), meta = new Uint8Array(w * h * 4)
  for (let j = 0; j < h; j++) {
    for (let i = 0; i < w; i++) {
      const px = i + 0.5 - anx, py = j + 0.5 - any
      const a = px / (2 * S) - py / S, b = -py / S - px / (2 * S)
      const q = (a * a + b * b) / (R * R)
      if (q >= 1) continue
      const I = (1 - q) * (1 - q), o = (j * w + i) * 4
      col[o] = 255 * I; col[o + 1] = 178 * I; col[o + 2] = 96 * I; col[o + 3] = 255 * I
    }
  }
  return { w, h, col, meta }
}

// One sprite: a heading of a model. Returns typed arrays for the cell.
function rasterise(model, k, bd) {
  const { w, h, ax: anx, ay: any } = bd
  if (model.pool) return pool(model.pool, w, h, anx, any)
  const along = model.nocover ? () => 0
    : model.screen
      ? (x, i) => 1 + Math.round(((i + 0.5) / w) * 254)                                               // 1..255 across the sprite
      : x => 1 + Math.round(Math.min(1, Math.max(0, (x - bd.x0) / (bd.x1 - bd.x0))) * 254)  // 1..255 along the car; 0 = none
  const col = new Uint8Array(w * h * 4), meta = new Uint8Array(w * h * 4)
  const th = (k / HEADINGS) * Math.PI * 2, c = Math.cos(th), s = Math.sin(th)
  // view ray and sun in the car's frame (rotate by -th)
  const rot = (a, b) => [a * c + b * s, -a * s + b * c]
  const [dlx, dly] = rot(1, 1), dlz = -R
  const [slx, sly] = rot(SUN[0], SUN[1]), slz = SUN[2]
  const boxes = model.boxes
  const hits = []
  for (let j = 0; j < h; j++) {
    for (let i = 0; i < w; i++) {
      const px = i + 0.5 - anx, py = j + 0.5 - any
      const a = px / (2 * S) - py / S, b = -py / S - px / (2 * S)
      const [ox, oy] = rot(a, b)
      hits.length = 0
      for (const bx of boxes) {
        const r = hitPart(bx, ox, oy, 0, dlx, dly, dlz)
        if (r) { r.p = bx; hits.push(r) }
      }
      if (hits.length > 1) hits.sort((A, B) => A.t - B.t)
      const o = (j * w + i) * 4
      let got = null
      for (const r of hits) {
        const hx = ox + r.t * dlx, hy = oy + r.t * dly, hz = r.t * dlz
        const v = r.p.m(hx, hy, hz, r.ax, r.sg, r.n)
        if (v) { got = [r, hx, v]; break }
      }
      if (got) {
        const [best, hx, [r0, g0, b0, fl]] = got
        const n = best.n
        const nw = [n[0] * c - n[1] * s, n[0] * s + n[1] * c, n[2]]
        const lam = Math.max(0, nw[0] * SUN[0] + nw[1] * SUN[1] + nw[2] * SUN[2])
        const lit = lam > 0.5 ? 1 : lam > 0.2 ? 0.5 : 0
        const tone = lit === 1 ? 1 : lit === 0.5 ? 0.84 : 0.66
        const al = fl & 16 ? 0.4 : 1
        col[o] = Math.min(255, r0 * tone) * al; col[o + 1] = Math.min(255, g0 * tone) * al; col[o + 2] = Math.min(255, b0 * tone) * al
        col[o + 3] = 255 * al
        meta[o] = fl & 1 ? 255 : fl & 8 ? 128 : 0
        meta[o + 1] = fl & 2 ? 255 : fl & 4 ? 128 : 0
        meta[o + 2] = lit * 255
        meta[o + 3] = along(hx, i)
      } else {
        // the ground at h = 0: in the shadow of the car? (open parts of a mesh cast none)
        for (const bx of boxes) {
          const r = hitPart(bx, ox, oy, 0, slx, sly, slz)
          if (!r || r.t <= 0.05) continue
          const v = bx.m(ox + r.t * slx, oy + r.t * sly, r.t * slz, r.ax, r.sg, r.n)
          if (!v) continue
          const sa = v[3] & 16 ? 0.4 : 1
          col[o] = 5 * sa; col[o + 1] = 7 * sa; col[o + 2] = 11 * sa; col[o + 3] = 96 * sa      // premultiplied
          meta[o + 3] = along(ox, i)
          break
        }
      }
    }
  }
  return { w, h, col, meta }
}

// ---------------------------------------------------------------- atlas
const ALL = Array.from({ length: HEADINGS }, (_, k) => k)

// A model draws the headings in `ks` (all of them unless it says otherwise); cell.at[k] is where each sits.
export function layoutAtlas(models = MODELS, width = 2048) {
  const cells = {}
  let x = 0, y = 0, rowH = 0
  for (const [id, model] of Object.entries(models)) {
    const bd = bounds(model)
    const list = []
    for (const k of model.ks || ALL) {
      if (x + bd.w + 2 > width) { x = 0; y += rowH + 2; rowH = 0 }
      list[k] = [x, y]
      x += bd.w + 2
      rowH = Math.max(rowH, bd.h)
    }
    cells[id] = { ...bd, at: list, ks: model.ks || ALL }
  }
  let h = y + rowH + 2
  let p = 256
  while (p < h) p *= 2
  return { width, height: p, cells }
}

// Draws the sprites a slice at a time so the page stays responsive; resolves when all are drawn.
export function buildAtlas(models = MODELS, slice = 60) {
  const lay = layoutAtlas(models)
  const { width, height, cells } = lay
  const col = new Uint8Array(width * height * 4), meta = new Uint8Array(width * height * 4)
  const jobs = []
  for (const [id, cell] of Object.entries(cells)) for (const k of cell.ks) jobs.push([id, k])
  let n = 0
  return new Promise(resolve => {
    const run = () => {
      const t0 = performance.now()
      while (n < jobs.length && performance.now() - t0 < 12) {
        const [id, k] = jobs[n++]
        const cell = cells[id]
        const sp = rasterise(models[id], k, cell)
        const [x0, y0] = cell.at[k]
        for (let j = 0; j < sp.h; j++) {
          const src = j * sp.w * 4, dst = ((y0 + j) * width + x0) * 4
          col.set(sp.col.subarray(src, src + sp.w * 4), dst)
          meta.set(sp.meta.subarray(src, src + sp.w * 4), dst)
        }
      }
      if (n < jobs.length) setTimeout(run, 0)
      else resolve({ width, height, cells, col, meta })
    }
    setTimeout(run, 0)
  })
}
