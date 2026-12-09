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
import { HEADINGS } from './trainart.js'

const GROUP = { hut: 1, hutL: 1, pavilion: 1, carousel: 1, chalet: 2, elf: 1, orb: 3, lighttree: 3, fence: 0 }
const POOL = { hut: 'pool4', hutL: 'pool4', pavilion: 'pool6', carousel: 'pool8', chalet: 'pool8', orb: 'pool3', lighttree: 'pool3' }
const MARKET = 64, POOLF = 128, LIGHTS = 256, OPEN = 512   // aux.x flags (see light.js)
const TURN = 0.26           // seconds per heading step of the carousel: a turn in 17 s
const WALK = 0.75           // m/s

const smooth = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t) }

// share of the herd lying down, by hour
const REST = [[0, 0.75], [4, 0.6], [6, 0.12], [9, 0.3], [11, 0.7], [14.5, 0.62], [16, 0.15], [19, 0.18], [21.5, 0.45], [24, 0.75]]
function restShare(h) {
  for (let i = 1; i < REST.length; i++) {
    if (h <= REST[i][0]) {
      const [h0, a] = REST[i - 1], [h1, b] = REST[i]
      return a + (b - a) * smooth(h0, h1, h)
    }
  }
  return REST[REST.length - 1][1]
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
    const g = d.deer
    this.D = { a0: g.grid[0], b0: g.grid[1], nx: g.grid[2], ny: g.grid[3], g: g.grid[4], plane: g.plane }
    this.free = new Uint8Array(this.D.nx * this.D.ny)
    for (let i = 0; i < g.free.length; i += 2) this.free.fill(1, g.free[i], g.free[i + 1])
    this.row0 = 0
    this.cov = this.coverRaster(g.cover)
    this.open = [true, false, false, false]
    this.season = false
    this.turning = false
    this.min = 720
    this.lights = 0
    this.rot = 0
    this.rt = 0
    this.kick = false
    this.herd = this.spawn(g.n)
  }

  // Cover of every object (samples every res metres across the screen) and of the deer grid, end to end
  // with gaps, in rows of 4096 texels; the shader reads texel (offset + s) of the block that starts at row0.
  coverRaster(deerCover) {
    const W = 4096
    let off = 8
    for (const o of this.objs) {
      o.off = off
      off += Math.round((2 * o.span) / this.res) + 1 + 8
    }
    this.doff = off
    off += this.D.nx * this.D.ny + 8
    const height = Math.ceil(off / W) + 1
    const data = new Uint8Array(W * height)
    for (const o of this.objs) for (let i = 0; i < o.cover.length; i += 2) data.fill(255, o.off + o.cover[i], o.off + o.cover[i + 1])
    for (let i = 0; i < deerCover.length; i += 2) data.fill(255, this.doff + deerCover[i], this.doff + deerCover[i + 1])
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
    if (!this.placed) {                      // the herd starts out as the hour has it: lying down or up
      this.placed = true
      for (const o of this.herd) { this.decide(o); o.t *= Math.random() }
    }
  }

  // ------------------------------------------------------------ deer
  cell(a, b) {
    const { a0, b0, nx, ny, g } = this.D
    const ix = Math.floor((a - a0) / g), iy = Math.floor((b - b0) / g)
    return ix < 0 || iy < 0 || ix >= nx || iy >= ny ? -1 : iy * nx + ix
  }

  isFree(a, b) { const c = this.cell(a, b); return c >= 0 && this.free[c] === 1 }

  ground(a, b) { const { a0, b0, plane } = this.D; return plane[0] + plane[1] * (a - a0) + plane[2] * (b - b0) }

  randomFree(near, r) {
    const { a0, b0, nx, ny, g } = this.D
    for (let n = 0; n < 60; n++) {
      const a = near ? near[0] + (Math.random() * 2 - 1) * r : a0 + Math.random() * nx * g
      const b = near ? near[1] + (Math.random() * 2 - 1) * r : b0 + Math.random() * ny * g
      if (this.isFree(a, b) && this.apart(a, b, null, 1.6)) return [a, b]
    }
    return null
  }

  apart(a, b, self, d) {
    for (const o of this.herd || []) {
      if (o === self) continue
      if (Math.hypot(o.a - a, o.b - b) < d || (o.st === 'walk' && Math.hypot(o.ta - a, o.tb - b) < d)) return false
    }
    return true
  }

  spawn(n) {
    this.herd = []
    for (let i = 0; i < n; i++) {
      const p = this.randomFree(i ? [this.herd[0].a, this.herd[0].b] : null, 9) || this.randomFree(null)
      if (!p) break
      this.herd.push({ buck: i === 0, a: p[0], b: p[1], th: Math.random() * Math.PI * 2, st: 'graze', t: Math.random() * 20, ta: 0, tb: 0, v: 0 })
    }
    return this.herd
  }

  decide(o) {
    const h = (this.min / 60) % 24
    const r = Math.random()
    if (r < restShare(h) * (o.st === 'rest' ? 1.25 : 0.8)) { o.st = 'rest'; o.t = 60 + Math.random() * 200; return }
    if (o.st !== 'rest' && Math.random() < 0.45) {
      // a few metres on, drawn toward the others
      let ca = 0, cb = 0
      for (const p of this.herd) { ca += p.a; cb += p.b }
      ca /= this.herd.length; cb /= this.herd.length
      const t = this.randomFree([o.a + 0.35 * (ca - o.a), o.b + 0.35 * (cb - o.b)], 6)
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
    for (const o of this.herd) {
      const was = o.st, k0 = o.k
      o.t -= dt
      if (o.st === 'walk') {
        const da = o.ta - o.a, db = o.tb - o.b, d = Math.hypot(da, db)
        if (d < 0.15 || o.t <= 0) { this.decide(o) } else {
          const want = Math.atan2(db, da)
          let dth = ((want - o.th + 3 * Math.PI) % (2 * Math.PI)) - Math.PI
          o.th += Math.max(-2.5 * dt, Math.min(2.5 * dt, dth))
          const v = WALK * smooth(0, 0.8, d) * (Math.abs(dth) > 1.2 ? 0.25 : 1)
          const na = o.a + Math.cos(o.th) * v * dt, nb = o.b + Math.sin(o.th) * v * dt
          if (this.isFree(na, nb) && this.apart(na, nb, o, 1.1)) { o.a = na; o.b = nb; o.v = v; top = Math.max(top, v) } else { this.decide(o) }
        }
      } else if (o.t <= 0) this.decide(o)
      if (o.st !== 'walk') o.v = 0
      o.k = ((Math.round((o.th / (Math.PI * 2)) * HEADINGS) % HEADINGS) + HEADINGS) % HEADINGS
      if (o.st !== was || o.k !== k0) this.kick = true
    }
    return top
  }

  get live() { return this.turning || this.herd.some(o => o.st === 'walk') || this.kick }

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
    for (const o of this.herd) {
      const h = this.ground(o.a, o.b)
      const X = S * (o.a - o.b) - XO, Y = -S / 2 * (o.a + o.b) - KH * h - YO
      if (X < x0 || X > x1 || Y < y0 || Y > y1) continue
      const m = (o.buck ? 'buck' : 'doe') + (o.st === 'rest' ? 2 : o.st === 'graze' ? 1 : 0)
      const c = this.cell(o.a, o.b)
      items.push({ m, k: o.k ?? 0, x: X, y: Y, z: 0.5 * h - 0.6124 * (o.a + o.b), al: 1, mode: MARKET, row: this.row0,
        sA: this.doff + Math.max(0, c), sB: 0 })
    }
  }
}
