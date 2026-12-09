// Train sprites, drawn at start-up. Every car is a handful of boxes, ray-cast pixel by pixel
// through the map's own 2:1 projection at HEADINGS directions, so the trains are crisp pixel
// art at any heading and take the baked sun (az 250, el 38) like the buildings do.
//
// Each sprite is two bitmaps with the same layout:
//   colour  RGBA, premultiplied (shadows are dark, half transparent)
//   meta    R window glass (lit at night)   G lamp: 255 front end, 128 rear end   B sunlit (0..255)
//           A position along the car, 1..255 over the model's length (0 = empty): the shader cuts
//           pixels where a roof hides the track at that spot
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
// A box: { x:[x0,x1], y:[y0,y1], z:[z0,z1], m(x, y, z, axis, sign) -> [r, g, b, flags] }
// flags: 1 window glass (lit after dark), 2 front lamp slot at +x (end lamps), 4 lamp slot at -x, 8 body paint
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

export const MODELS = {
  ...VEHICLES,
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

// One sprite: a heading of a model. Returns typed arrays for the cell.
function rasterise(model, k, bd) {
  const { w, h, ax: anx, ay: any } = bd
  const along = x => 1 + Math.round(Math.min(1, Math.max(0, (x - bd.x0) / (bd.x1 - bd.x0))) * 254)    // 1..255 along the car; 0 = none
  const col = new Uint8Array(w * h * 4), meta = new Uint8Array(w * h * 4)
  const th = (k / HEADINGS) * Math.PI * 2, c = Math.cos(th), s = Math.sin(th)
  // view ray and sun in the car's frame (rotate by -th)
  const rot = (a, b) => [a * c + b * s, -a * s + b * c]
  const [dlx, dly] = rot(1, 1), dlz = -R
  const [slx, sly] = rot(SUN[0], SUN[1]), slz = SUN[2]
  const boxes = model.boxes
  for (let j = 0; j < h; j++) {
    for (let i = 0; i < w; i++) {
      const px = i + 0.5 - anx, py = j + 0.5 - any
      const a = px / (2 * S) - py / S, b = -py / S - px / (2 * S)
      const [ox, oy] = rot(a, b)
      let best = null, bb = null
      for (const bx of boxes) {
        const r = hitBox(bx, ox, oy, 0, dlx, dly, dlz)
        if (r && (!best || r.t < best.t)) { best = r; bb = bx }
      }
      const o = (j * w + i) * 4
      if (best) {
        const hx = ox + best.t * dlx, hy = oy + best.t * dly, hz = best.t * dlz
        const [r0, g0, b0, fl] = bb.m(hx, hy, hz, best.ax, best.sg)
        const n = [0, 0, 0]
        n[best.ax] = best.sg
        const nw = [n[0] * c - n[1] * s, n[0] * s + n[1] * c, n[2]]
        const lam = Math.max(0, nw[0] * SUN[0] + nw[1] * SUN[1] + nw[2] * SUN[2])
        const lit = lam > 0.5 ? 1 : lam > 0.2 ? 0.5 : 0
        const tone = lit === 1 ? 1 : lit === 0.5 ? 0.84 : 0.66
        col[o] = Math.min(255, r0 * tone); col[o + 1] = Math.min(255, g0 * tone); col[o + 2] = Math.min(255, b0 * tone); col[o + 3] = 255
        meta[o] = fl & 1 ? 255 : fl & 8 ? 128 : 0
        meta[o + 1] = fl & 2 ? 255 : fl & 4 ? 128 : 0
        meta[o + 2] = lit * 255
        meta[o + 3] = along(hx)
      } else {
        // the ground at h = 0: in the shadow of the car?
        for (const bx of boxes) {
          const r = hitBox(bx, ox, oy, 0, slx, sly, slz)
          if (r && r.t > 0.05) {
            col[o] = 5; col[o + 1] = 7; col[o + 2] = 11; col[o + 3] = 96      // premultiplied
            meta[o + 3] = along(ox)
            break
          }
        }
      }
    }
  }
  return { w, h, col, meta }
}

// ---------------------------------------------------------------- atlas
export function layoutAtlas(models = MODELS, width = 2048) {
  const cells = {}
  let x = 0, y = 0, rowH = 0
  for (const [id, model] of Object.entries(models)) {
    const bd = bounds(model)
    const list = []
    for (let k = 0; k < HEADINGS; k++) {
      if (x + bd.w + 2 > width) { x = 0; y += rowH + 2; rowH = 0 }
      list.push([x, y])
      x += bd.w + 2
      rowH = Math.max(rowH, bd.h)
    }
    cells[id] = { ...bd, at: list }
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
  for (const [id, cell] of Object.entries(cells)) for (let k = 0; k < HEADINGS; k++) jobs.push([id, k])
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
