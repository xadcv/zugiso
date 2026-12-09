// The Zuger Weihnachtsmarkt on the Alpenquai (19 November to 23 December) and the fallow deer in their
// enclosure behind it (all year). market.json (pipeline/market.py) places the huts, the carousel, the
// Fondue Chalet, the Elfendörfli, the Lichtergarten and the deer fence, and gives the cover for each:
// where a roof, a wall or a tree crown stands between the object and the camera.
//
// Opening hours (zugerweihnachtsmarkt.ch): Monday to Wednesday 11:30 to 21:00, Thursday to Saturday
// 11:30 to 22:00, Sunday 11:00 to 20:00; the first day opens at 17:00. Fondue Chalet: weekdays 17:00 to
// 23:00, weekends 11:30 to 23:00. The carousel of the Elfendörfli turns on Wednesday afternoons.
// Counters are lit while a hut is open; garlands, orbs and light trees glow after dusk while the market is.
//
// Deer: one buck and five does. Fallow deer are most active at dawn and dusk; they lie down around midday
// and in the middle of the night, graze, stand, and walk a few metres at a time within the free ground of
// the enclosure (clear of the shelter and the trunks), keeping a little apart.
//
// Cows (pipeline/cows.py): small herds of Braunvieh or Fleckvieh in pens by farm buildings across the canton.
// From mid-April to mid-November they are out day and night: grazing from dawn, chewing the cud lying down
// around midday and through the night. In winter they are let out from 9:30 to 16:00 only (the outdoor
// exercise of the animal welfare ordinance). Deer and cows share the herd logic below: each pen has its grid of
// free cells, its cover and its ground (a plane for the deer park, heights on a 4 m grid for a pasture).
import { HEADINGS } from './trainart.js'

const GROUP = { hut: 1, hutL: 1, pavilion: 1, carousel: 1, chalet: 2, elf: 1, orb: 3, lighttree: 3, fence: 0 }
const POOL = { hut: 'pool4', hutL: 'pool4', pavilion: 'pool6', carousel: 'pool8', chalet: 'pool8', orb: 'pool3', lighttree: 'pool3' }
const MARKET = 64, POOLF = 128, LIGHTS = 256, OPEN = 512   // aux.x flags (see light.js)
const TURN = 0.26           // seconds per heading step of the carousel: a turn in 17 s
const WALK = 0.75           // m/s

const smooth = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t) }

// share of the herd lying down, by hour
const REST = [[0, 0.75], [4, 0.6], [6, 0.12], [9, 0.3], [11, 0.7], [14.5, 0.62], [16, 0.15], [19, 0.18], [21.5, 0.45], [24, 0.75]]
const REST_COW = [[0, 0.85], [5, 0.7], [7, 0.12], [10, 0.3], [12, 0.62], [14, 0.45], [16, 0.12], [19, 0.2], [22, 0.7], [24, 0.85]]
function restShare(T, h) {
  for (let i = 1; i < T.length; i++) {
    if (h <= T[i][0]) {
      const [h0, a] = T[i - 1], [h1, b] = T[i]
      return a + (b - a) * smooth(h0, h1, h)
    }
  }
  return T[T.length - 1][1]
}

// minutes of the day a group is open on a date; null when closed all day
function hours(group, month, day, dow) {
  if (group === 0) return [0, 1440]
  const season = (month === 11 && day >= 19) || (month === 12 && day <= 23)
  if (!season) return null
  if (group === 2) return [dow === 0 || dow === 6 ? 690 : 1020, 1380]
  const first = month === 11 && day === 19
  const open = dow === 0 ? 660 : 690
  const close = dow === 0 ? 1200 : dow >= 1 && dow <= 3 ? 1260 : 1320
  return [first ? 1020 : open, close]
}

export class Market {
  constructor(d, proj) {
    this.proj = proj
    this.res = d.res
    this.objs = d.objects.map(([ki, a, b, h, k, season, cover]) => {
      const kind = d.kinds[ki]
      return { kind, a, b, h, k, season: !!season, cover, span: d.span[ki], group: GROUP[kind] ?? 1, pool: POOL[kind] }
    })
    this.pens = [this.pen(d.deer, 'deer'), ...(d.cows || []).map(c => this.pen(c, 'cow'))]
    this.row0 = 0
    this.cov = this.coverRaster()
    this.open = [true, false, false, false]
    this.season = false
    this.turning = false
    this.min = 720
    this.lights = 0
    this.rot = 0
    this.rt = 0
    this.kick = false
    this.cowsOut = true
    for (const p of this.pens) this.spawn(p)
  }

  // a pen: grid, free cells, ground, and the herd in it
  pen(g, kind) {
    const p = { kind, n: g.n, breed: g.breed || 0, a0: g.grid[0], b0: g.grid[1], nx: g.grid[2], ny: g.grid[3], g: g.grid[4],
      plane: g.plane || null, cover: g.cover, herd: [], sep: kind === 'cow' ? 2.6 : 1.6, near: kind === 'cow' ? 10 : 6 }
    if (g.h) p.h = { s: g.h[0], hx: g.h[1], hy: g.h[2], z0: g.h[3], v: Float32Array.from(g.h[4], c => c / 100) }
    p.free = new Uint8Array(p.nx * p.ny)
    for (let i = 0; i < g.free.length; i += 2) p.free.fill(1, g.free[i], g.free[i + 1])
    return p
  }

  active(p) { return p.kind !== 'cow' || this.cowsOut }

  // Cover of every object (samples every res metres across the screen) and of the deer grid, end to end
  // with gaps, in rows of 4096 texels; the shader reads texel (offset + s) of the block that starts at row0.
  coverRaster() {
    const W = 4096
    let off = 8
    for (const o of this.objs) {
      o.off = off
      off += Math.round((2 * o.span) / this.res) + 1 + 8
    }
    for (const p of this.pens) {
      p.off = off
      off += p.nx * p.ny + 8
    }
    const height = Math.ceil(off / W) + 1
    const data = new Uint8Array(W * height)
    for (const o of this.objs) for (let i = 0; i < o.cover.length; i += 2) data.fill(255, o.off + o.cover[i], o.off + o.cover[i + 1])
    for (const p of this.pens) for (let i = 0; i < p.cover.length; i += 2) data.fill(255, p.off + p.cover[i], p.off + p.cover[i + 1])
    return { width: W, height, data }
  }

  // ------------------------------------------------------------ clock
  // m: the mood ({ year, doy, min, lights })
  setClock(m) {
    if (m.min == null) return
    this.min = m.min
    this.lights = m.lights || 0
    if (m.year == null || m.doy == null) return
    const dt = new Date(Date.UTC(m.year, 0, m.doy))
    const month = dt.getUTCMonth() + 1, day = dt.getUTCDate(), dow = dt.getUTCDay()
    const at = g => { const h = hours(g, month, day, dow); return !!h && m.min >= h[0] && m.min < h[1] }
    this.season = !!hours(1, month, day, dow)
    this.open = [true, at(1), at(2), at(1)]
    this.turning = this.season && dow === 3 && m.min >= 810 && m.min < 1050
    const grazing = (month > 4 || (month === 4 && day >= 15)) && (month < 11 || (month === 11 && day <= 15))
    const out = grazing || (m.min >= 570 && m.min < 960)
    if (out !== this.cowsOut) { this.cowsOut = out; this.kick = true }
    if (!this.placed) {                      // the herds start out as the hour has it: lying down or up
      this.placed = true
      for (const p of this.pens) for (const o of p.herd) { this.decide(p, o); o.t *= Math.random() }
    }
  }

  // ------------------------------------------------------------ deer and cows
  cell(p, a, b) {
    const ix = Math.floor((a - p.a0) / p.g), iy = Math.floor((b - p.b0) / p.g)
    return ix < 0 || iy < 0 || ix >= p.nx || iy >= p.ny ? -1 : iy * p.nx + ix
  }

  isFree(p, a, b) { const c = this.cell(p, a, b); return c >= 0 && p.free[c] === 1 }

  ground(p, a, b) {
    if (p.plane) return p.plane[0] + p.plane[1] * (a - p.a0) + p.plane[2] * (b - p.b0)
    const H = p.h
    const fx = Math.min(H.hx - 1.001, Math.max(0, (a - p.a0) / H.s)), fy = Math.min(H.hy - 1.001, Math.max(0, (b - p.b0) / H.s))
    const i = Math.floor(fx), j = Math.floor(fy), u = fx - i, w = fy - j, k = j * H.hx + i
    return H.z0 + H.v[k] * (1 - u) * (1 - w) + H.v[k + 1] * u * (1 - w) + H.v[k + H.hx] * (1 - u) * w + H.v[k + H.hx + 1] * u * w
  }

  randomFree(p, near, r) {
    for (let n = 0; n < 60; n++) {
      const a = near ? near[0] + (Math.random() * 2 - 1) * r : p.a0 + Math.random() * p.nx * p.g
      const b = near ? near[1] + (Math.random() * 2 - 1) * r : p.b0 + Math.random() * p.ny * p.g
      if (this.isFree(p, a, b) && this.apart(p, a, b, null, p.sep)) return [a, b]
    }
    return null
  }

  apart(p, a, b, self, d) {
    for (const o of p.herd) {
      if (o === self) continue
      if (Math.hypot(o.a - a, o.b - b) < d || (o.st === 'walk' && Math.hypot(o.ta - a, o.tb - b) < d)) return false
    }
    return true
  }

  spawn(p) {
    p.herd = []
    for (let i = 0; i < p.n; i++) {
      const q = this.randomFree(p, i ? [p.herd[0].a, p.herd[0].b] : null, 1.5 * p.near) || this.randomFree(p, null)
      if (!q) break
      p.herd.push({ buck: p.kind === 'deer' && i === 0, a: q[0], b: q[1], th: Math.random() * Math.PI * 2, st: 'graze', t: Math.random() * 20, ta: 0, tb: 0, v: 0 })
    }
  }

  decide(p, o) {
    const h = (this.min / 60) % 24
    const r = Math.random()
    if (r < restShare(p.kind === 'cow' ? REST_COW : REST, h) * (o.st === 'rest' ? 1.25 : 0.8)) { o.st = 'rest'; o.t = 60 + Math.random() * 200; return }
    if (o.st !== 'rest' && Math.random() < (p.kind === 'cow' ? 0.3 : 0.45)) {
      // a few metres on, drawn toward the others
      let ca = 0, cb = 0
      for (const q of p.herd) { ca += q.a; cb += q.b }
      ca /= p.herd.length; cb /= p.herd.length
      const t = this.randomFree(p, [o.a + 0.35 * (ca - o.a), o.b + 0.35 * (cb - o.b)], p.near)
      if (t) { o.st = 'walk'; o.ta = t[0]; o.tb = t[1]; o.t = 40; return }
    }
    if (Math.random() < 0.72) { o.st = 'graze'; o.t = 8 + Math.random() * 30 } else { o.st = 'stand'; o.t = 3 + Math.random() * 9 }
  }

  // Moves the herd and turns the carousel; returns the fastest speed (m/s) for the redraw pace.
  update(dt) {
    let top = 0
    if (this.turning) {
      this.rt += dt
      if (this.rt >= TURN) {
        this.rt %= TURN
        this.rot = (this.rot + 1) % 8
        this.kick = true
      }
    }
    for (const p of this.pens) {
      if (!this.active(p)) continue
      for (const o of p.herd) {
        const was = o.st, k0 = o.k
        o.t -= dt
        if (o.st === 'walk') {
          const da = o.ta - o.a, db = o.tb - o.b, d = Math.hypot(da, db)
          if (d < 0.15 || o.t <= 0) { this.decide(p, o) } else {
            const want = Math.atan2(db, da)
            let dth = ((want - o.th + 3 * Math.PI) % (2 * Math.PI)) - Math.PI
            o.th += Math.max(-2.5 * dt, Math.min(2.5 * dt, dth))
            const v = WALK * smooth(0, 0.8, d) * (Math.abs(dth) > 1.2 ? 0.25 : 1)
            const na = o.a + Math.cos(o.th) * v * dt, nb = o.b + Math.sin(o.th) * v * dt
            if (this.isFree(p, na, nb) && this.apart(p, na, nb, o, 0.7 * p.sep)) { o.a = na; o.b = nb; o.v = v; top = Math.max(top, v) } else { this.decide(p, o) }
          }
        } else if (o.t <= 0) this.decide(p, o)
        if (o.st !== 'walk') o.v = 0
        o.k = ((Math.round((o.th / (Math.PI * 2)) * HEADINGS) % HEADINGS) + HEADINGS) % HEADINGS
        if (o.st !== was || o.k !== k0) this.kick = true
      }
    }
    return top
  }

  get live() { return this.turning || this.kick || this.pens.some(p => this.active(p) && p.herd.some(o => o.st === 'walk')) }

  // ------------------------------------------------------------ sprites
  // Appends what the view shows to `items` (see trains.js).
  items(v, atlas, items) {
    const { S, KH, XO, YO } = this.proj
    const px = S * Math.SQRT2              // screen pixels per metre across the screen
    const d = v.s * v.dpr
    const m0 = 60 / d
    const x0 = v.cx - v.W / 2 / v.s - m0, x1 = v.cx + v.W / 2 / v.s + m0
    const y0 = v.cy - v.H / 2 / v.s - m0, y1 = v.cy + v.H / 2 / v.s + m0
    const lit = this.lights > 0.002
    for (const o of this.objs) {
      if (o.season && !this.season) continue
      const X = S * (o.a - o.b) - XO, Y = -S / 2 * (o.a + o.b) - KH * o.h - YO
      if (X < x0 || X > x1 || Y < y0 || Y > y1) continue
      const open = this.open[o.group], on = open && o.group !== 0
      const m = o.kind, cell = atlas.cells[m]
      if (!cell) continue
      const k = m === 'carousel' ? this.rot : o.k
      const z = 0.5 * o.h - 0.6124 * (o.a + o.b)
      items.push({ m, k, x: X, y: Y, z, al: 1, mode: MARKET + (on ? LIGHTS : 0) + (open && o.group !== 3 ? OPEN : 0), row: this.row0,
        sA: o.off + (o.span - cell.ax / px) / this.res, sB: cell.w / px / this.res })
      if (o.pool && on && lit && atlas.cells[o.pool]) {
        items.push({ m: o.pool, k: 0, x: X, y: Y, z: z - 1e6, al: 1, mode: MARKET + POOLF + LIGHTS, row: this.row0, sA: 0, sB: 0 })
      }
    }
    for (const p of this.pens) {
      if (!this.active(p)) continue
      for (const o of p.herd) {
        const h = this.ground(p, o.a, o.b)
        const X = S * (o.a - o.b) - XO, Y = -S / 2 * (o.a + o.b) - KH * h - YO
        if (X < x0 || X > x1 || Y < y0 || Y > y1) continue
        const pose = o.st === 'rest' ? 2 : o.st === 'graze' ? 1 : 0
        const m = (p.kind === 'cow' ? (p.breed ? 'fv' : 'bv') : o.buck ? 'buck' : 'doe') + pose
        const c = this.cell(p, o.a, o.b)
        items.push({ m, k: o.k ?? 0, x: X, y: Y, z: 0.5 * h - 0.6124 * (o.a + o.b), al: 1, mode: MARKET, row: this.row0,
          sA: p.off + Math.max(0, c), sB: 0 })
      }
    }
  }
}
