// Trains on the tracks. Routes come from public/data/rails.json (pipeline/rails.py): border to
// border lines drawn from the survey, with heights, tunnel stretches and platform stops.
//
// The simulation is simple and runs in real time: trains enter at a canton border, run at
// line speed, stop at platforms, keep their distance, and leave at the other border. They
// follow the clock on the page rather than any timetable: none from 00:00 until 05:00,
// the density of a working day afterwards.
//
// Rendering lives in light.js (a sprite pass that shares the grade of the map); this file
// only decides where every car is and which sprite shows it.

import { MODELS, HEADINGS } from './trainart.js'

const QUIET_END = 300           // 05:00: no trains in the minutes before
const LAMBDA = 1 / 55           // peak entries per second over the whole canton
const TRIP = 650                // typical seconds in the canton, to size the first crowd
const GAP = 0.35                // between cars (m)

// Share of the peak by hour of the day; trains do not run at all before QUIET_END.
const DENSITY = [0, 0, 0, 0, 0, 0.35, 0.8, 1, 1, 0.8, 0.65, 0.65, 0.65, 0.65, 0.65, 0.7, 0.9, 1, 1, 0.8, 0.6, 0.5, 0.4, 0.3]
export function density(min) {
  if (min < QUIET_END) return 0
  const h = (min / 60) % 24, i = Math.floor(h), f = h - i
  return DENSITY[i] * (1 - f) + DENSITY[(i + 1) % 24] * f
}
export const quiet = min => min < QUIET_END

const car = (m, flip = false) => ({ m, len: MODELS[m].L, cx: MODELS[m].cx, flip })
const rep = (m, n) => Array.from({ length: n }, () => car(m))

// SBB rolling stock seen around Zug: RABe 511 double-deck and FLIRT S-Bahn units, IC2000-style
// double-deck sets behind a Re 460, and freight behind an Re 6/6.
const FLEET = [
  { id: 'RABe 511 (4)', w: 3, v: 33.3, acc: 0.9, dec: 1.0, stop: 100, dwell: [22, 34], cars: () => [car('kEnd'), car('kMid'), car('kMid'), car('kEnd', true)] },
  { id: 'RABe 511 (6)', w: 1, v: 33.3, acc: 0.85, dec: 1.0, stop: 100, dwell: [26, 38], cars: () => [car('kEnd'), ...rep('kMid', 4), car('kEnd', true)] },
  { id: 'FLIRT', w: 3, v: 30.5, acc: 1.0, dec: 1.1, stop: 100, dwell: [20, 30], cars: () => [car('fEnd'), car('fMid'), car('fMid'), car('fEnd', true)] },
  { id: 'IC', w: 3, v: 38.9, acc: 0.7, dec: 0.9, stop: 300, dwell: [38, 55], cars: () => [car('loco'), ...rep('dd', 5), car('ddCab', true)] },
  { id: 'IC (8)', w: 1, v: 38.9, acc: 0.65, dec: 0.9, stop: 300, dwell: [40, 58], cars: () => [car('loco'), ...rep('dd', 7), car('ddCab', true)] },
  {
    id: 'Cargo', w: 2, v: 22.2, acc: 0.35, dec: 0.5, stop: Infinity, dwell: [0, 0],
    cars: () => {
      const n = 11 + Math.floor(Math.random() * 6)
      const kinds = ['wCont', 'wTank', 'wBox']
      const k = kinds[Math.floor(Math.random() * 3)]
      return [car('loco'), ...Array.from({ length: n }, () => car(Math.random() < 0.75 ? k : kinds[Math.floor(Math.random() * 3)]))]
    },
  },
]
const FLEET_W = FLEET.reduce((a, f) => a + f.w, 0)

const clamp = (v, a, b) => Math.min(b, Math.max(a, v))
const smooth = (a, b, x) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t) }
const rnd = (a, b) => a + Math.random() * (b - a)

export function decodeRails(data) {
  const k = data.step || 0.1
  return data.routes.map(r => {
    const n = r.pts.length / 3
    const a = new Float32Array(n), b = new Float32Array(n), h = new Float32Array(n)
    let A = 0, B = 0, H = 0
    for (let i = 0; i < n; i++) {
      A += r.pts[3 * i]; B += r.pts[3 * i + 1]; H += r.pts[3 * i + 2]
      a[i] = A * k; b[i] = B * k; h[i] = H * k
    }
    const stops = r.stops.filter(st => !r.hide.some(([x, y]) => st[0] > x - 30 && st[0] < y + 30))
    return { len: r.len, dir: r.dir, hide: r.hide, cover: r.cover || [], stops, a, b, h, n, ds: r.len / (n - 1) }
  })
}

// Where a roof or wall stands between the camera and the track, one byte per metre of every route
// (255 = hides a train), laid out in rows of COVW. A route starts on its own row, `row`, and keeps
// one spare row so that a car hanging over the end reads zeros. The shader looks it up per pixel.
const COVW = 4096
function coverRaster(routes) {
  let rows = 0
  for (const r of routes) { r.row = rows; rows += Math.ceil(r.len / COVW) + 1 }
  const height = Math.max(1, rows)
  const data = new Uint8Array(COVW * height)
  for (const r of routes) {
    for (const [a, b] of r.cover) data.fill(255, r.row * COVW + Math.floor(a), r.row * COVW + Math.ceil(b))
  }
  return { width: COVW, height, data }
}

// position and unit tangent at arc length s
function at(r, s, out) {
  const t = clamp(s / r.ds, 0, r.n - 1.0001)
  const i = Math.floor(t), f = t - i
  out.a = r.a[i] + (r.a[i + 1] - r.a[i]) * f
  out.b = r.b[i] + (r.b[i + 1] - r.b[i]) * f
  out.h = r.h[i] + (r.h[i + 1] - r.h[i]) * f
  return out
}

function hiddenAlpha(r, s) {
  for (const [x, y] of r.hide) {
    if (s > x && s < y) return 1 - smooth(0, 16, Math.min(s - x, y - s))
    if (s > x - 16 && s <= x) return 1
  }
  return 1
}

export class Trains {
  constructor(routes, proj) {
    this.routes = routes
    this.proj = proj
    this.cov = coverRaster(routes)
    this.list = []
    this.min = 720
    this.open = false
    this.fade = 0
    this.next = 0
    this.sorted = []
    this.tmp = { a: 0, b: 0, h: 0 }
    this.t2 = { a: 0, b: 0, h: 0 }
    this.since = 0
    this.weights = routes.map(r => r.len)
    this.wsum = this.weights.reduce((a, b) => a + b, 0)
  }

  setMinute(min) {
    this.min = min
    const open = !quiet(min)
    if (open && !this.open) {            // the working day starts: some trains are already out
      this.open = true
      this.list = []
      this.fade = 1
      this.prefill()
    } else if (!open && this.open) {
      this.open = false
    }
  }

  get active() { return this.list.length > 0 }

  pickRoute() {
    let x = Math.random() * this.wsum
    for (let i = 0; i < this.routes.length; i++) { x -= this.weights[i]; if (x <= 0) return i }
    return 0
  }

  pickFleet() {
    let x = Math.random() * FLEET_W
    for (const f of FLEET) { x -= f.w; if (x <= 0) return f }
    return FLEET[0]
  }

  make(ri, d, head, v) {
    const r = this.routes[ri]
    const f = this.pickFleet()
    const cars = f.cars()
    const len = cars.reduce((a, c) => a + c.len, 0) + GAP * (cars.length - 1)
    const stops = r.stops.filter(st => st[1] >= f.stop).map(st => st[0]).sort((a, b) => d * (a - b))
    const t = { ri, d, head, v, f, cars, len, stops, next: 0, state: 'run', dwell: 0, block: Infinity, alpha: 1, life: 0 }
    t.next = stops.findIndex(s => d * (s - head) > len)    // the first platform still ahead of the train
    if (t.next < 0) t.next = stops.length
    return t
  }

  clear(ri, d, head, len) {
    for (const o of this.list) if (o.ri === ri && o.d === d && Math.abs(o.head - head) < o.len + len + 350) return false
    return true
  }

  spawn() {
    const ri = this.pickRoute(), r = this.routes[ri]
    const d = r.dir || (Math.random() < 0.5 ? 1 : -1)
    const t = this.make(ri, d, d > 0 ? 0 : r.len, 0)
    t.head += d * -2                                   // just outside the border
    t.v = t.f.v * 0.92
    if (!this.clear(ri, d, t.head, t.len)) return false
    this.list.push(t)
    return true
  }

  prefill() {
    const n = Math.round(density(this.min) * (TRIP * LAMBDA) * (0.7 + Math.random() * 0.6))
    for (let k = 0, tries = 0; k < n && tries < n * 12; tries++) {
      const ri = this.pickRoute(), r = this.routes[ri]
      const d = r.dir || (Math.random() < 0.5 ? 1 : -1)
      const t = this.make(ri, d, rnd(300, r.len - 300), 0)
      t.head = d > 0 ? rnd(t.len + 100, r.len - 200) : rnd(200, r.len - t.len - 100)
      t.v = t.f.v * rnd(0.6, 1)
      t.next = t.stops.findIndex(s => d * (s - t.head) > t.len / 2 + 40)
      if (t.next < 0) t.next = t.stops.length
      if (!this.clear(ri, d, t.head, t.len)) continue
      this.list.push(t)
      k++
    }
  }

  // Advance by dt seconds. Returns the fastest train's speed in m/s.
  update(dt) {
    if (!this.open) {                     // before dawn nothing runs: what is left leaves the scene
      this.fade = Math.max(0, this.fade - dt / 0.7)
      if (this.fade === 0) this.list = []
    } else {
      this.fade = Math.min(1, this.fade + dt / 0.7)
      this.next -= dt
      if (this.next <= 0) {
        const lam = LAMBDA * density(this.min)
        this.next = lam > 0 ? -Math.log(1 - Math.random()) / lam : 5
        if (!this.spawn()) this.next = Math.min(this.next, 6)
      }
    }
    if (!this.list.length) return 0
    this.since += dt
    if (this.since > 0.25) { this.since = 0; this.lookAhead() }
    let top = 0
    for (const t of this.list) {
      const r = this.routes[t.ri]
      const f = t.f
      let vd = f.v
      if (t.state === 'dwell') {
        t.dwell -= dt
        vd = 0
        if (t.dwell <= 0) { t.state = 'run'; t.next++ }
      } else if (t.next < t.stops.length) {
        const target = t.stops[t.next] + t.d * t.len / 2
        const D = t.d * (target - t.head) - 0.4
        vd = Math.min(vd, Math.sqrt(2 * f.dec * 0.8 * Math.max(D, 0)))
        if (D < 0.6 && t.v < 0.5) { t.state = 'dwell'; t.dwell = rnd(f.dwell[0], f.dwell[1]); t.v = 0; vd = 0 }
      }
      if (t.block < Infinity) vd = Math.min(vd, Math.sqrt(2 * f.dec * 0.7 * Math.max(t.block - 30, 0)))
      t.v += clamp(vd - t.v, -f.dec * 1.4 * dt, f.acc * dt)
      if (t.v < 0.02 && vd === 0) t.v = 0
      t.head += t.d * t.v * dt
      t.life += dt
      top = Math.max(top, t.v)
      const tail = t.head - t.d * t.len
      t.done = t.d > 0 ? tail > r.len + 5 : tail < -5
    }
    this.list = this.list.filter(t => !t.done)
    return top
  }

  // distance to the nearest train ahead on the same track, from where every car stands
  lookAhead() {
    const a = this.tmp, b = this.t2
    const pts = []
    for (const t of this.list) {
      const r = this.routes[t.ri]
      const cur = []
      for (let s = 0; s <= t.len; s += 10) {
        const p = t.head - t.d * s
        if (p < 0 || p > r.len) continue
        at(r, p, a)
        cur.push(a.a, a.b)
      }
      pts.push(cur)
      t.dirA = at(r, clamp(t.head + t.d * 4, 0, r.len), b).a - at(r, clamp(t.head - t.d * 4, 0, r.len), a).a
      t.dirB = b.b - a.b
    }
    this.list.forEach((t, i) => {
      const r = this.routes[t.ri]
      t.block = Infinity
      const reach = 60 + t.v * t.v / (2 * t.f.dec) + 40
      for (let ahead = 12; ahead <= reach; ahead += 10) {
        const p = t.head + t.d * ahead
        if (p < 0 || p > r.len) break
        at(r, p, a)
        let hit = false
        for (let j = 0; j < this.list.length && !hit; j++) {
          if (j === i) continue
          const o = this.list[j]
          if (t.dirA * o.dirA + t.dirB * o.dirB < 0) continue      // oncoming: passes on its own track
          const c = pts[j]
          for (let k = 0; k < c.length; k += 2) {
            const dx = c[k] - a.a, dy = c[k + 1] - a.b
            if (dx * dx + dy * dy < 36) { hit = true; break }
          }
        }
        if (hit) { t.block = ahead; break }
      }
    })
  }

  // Map-pixel position of the middle of a train.
  centre(t, out) {
    const { S, KH, XO, YO } = this.proj
    const r = this.routes[t.ri], p = this.tmp
    at(r, clamp(t.head - t.d * t.len / 2, 0, r.len), p)
    out.x = S * (p.a - p.b) - XO
    out.y = -S / 2 * (p.a + p.b) - KH * p.h - YO
    return out
  }

  // The train nearest to a map point that shows in full (on the line, outside tunnels), for the
  // camera to ride along. `skip` is the train the camera already follows.
  nearest(x, y, skip) {
    if (this.fade < 1) return null
    const c = { x: 0, y: 0 }
    let best = null, bd = Infinity
    for (const t of this.list) {
      if (t === skip || t.alpha < 0.99) continue
      const r = this.routes[t.ri], tail = t.head - t.d * t.len
      if (Math.min(t.head, tail) < 20 || Math.max(t.head, tail) > r.len - 20) continue
      if (hiddenAlpha(r, t.head) < 1 || hiddenAlpha(r, tail) < 1 || hiddenAlpha(r, (t.head + tail) / 2) < 1) continue
      this.centre(t, c)
      const d = (c.x - x) ** 2 + (c.y - y) ** 2
      if (d < bd) { bd = d; best = t }
    }
    return best
  }

  // Sprite quads for what the view shows. `v` is { cx, cy, s, dpr, W, H } in map pixels (level 0).
  // Fills `out` with 6 vertices of [x, y, u, v, mode, alpha, cover row, s at u=0, s per unit u] per car;
  // returns the vertex count.
  quads(v, atlas, out) {
    if (!this.list.length || !atlas) return 0
    const { S, KH, XO, YO } = this.proj
    const d = v.s * v.dpr
    const items = []
    const p = this.tmp, q = this.t2
    const m0 = 120 / d
    const x0 = v.cx - v.W / 2 / v.s - m0, x1 = v.cx + v.W / 2 / v.s + m0
    const y0 = v.cy - v.H / 2 / v.s - m0, y1 = v.cy + v.H / 2 / v.s + m0
    for (const t of this.list) {
      const r = this.routes[t.ri]
      const n = t.cars.length
      let off = 0
      for (let i = 0; i < n; i++) {
        const c = t.cars[i]
        const sc = t.head - t.d * (off + c.len / 2)
        off += c.len + GAP
        if (sc < 0 || sc > r.len) continue
        const half = c.len * 0.35
        at(r, clamp(sc + t.d * half, 0, r.len), p)
        at(r, clamp(sc - t.d * half, 0, r.len), q)
        let th = Math.atan2(p.b - q.b, p.a - q.a)
        if (c.flip) th += Math.PI
        const ca = (p.a + q.a) / 2 - Math.cos(th) * c.cx, cb = (p.b + q.b) / 2 - Math.sin(th) * c.cx
        const ch = (p.h + q.h) / 2
        const x = S * (ca - cb) - XO, y = -S / 2 * (ca + cb) - KH * ch - YO
        if (x < x0 || x > x1 || y < y0 || y > y1) continue
        const edge = Math.min(sc, r.len - sc)
        const al = this.fade * t.alpha * smooth(0, 14, edge) * hiddenAlpha(r, sc)
        if (al < 0.02) continue
        const k = ((Math.round(th / (Math.PI * 2) * HEADINGS) % HEADINGS) + HEADINGS) % HEADINGS
        const mode = i === 0 && !c.flip && (c.m === 'kEnd' || c.m === 'fEnd' || c.m === 'loco') ? 1 : c.flip && c.m !== 'loco' && i === n - 1 ? 2 : 0
        const cell = atlas.cells[c.m], sg = c.flip ? -t.d : t.d     // does the car's +x run with or against s?
        items.push({ m: c.m, k, x, y, al, mode, row: r.row, sA: sc + sg * (cell.x0 - c.cx), sB: sg * (cell.x1 - cell.x0) })
      }
    }
    items.sort((A, B) => A.y - B.y)
    let o = 0
    const W = v.W, H = v.H
    for (const it of items) {
      const cell = atlas.cells[it.m]
      const [u, w] = cell.at[it.k]
      const X = Math.round((((it.x - v.cx) * v.s) + W / 2) * v.dpr - cell.ax * d)
      const Y = Math.round((((it.y - v.cy) * v.s) + H / 2) * v.dpr - cell.ay * d)
      const X1 = X + cell.w * d, Y1 = Y + cell.h * d
      const u1 = u + cell.w, w1 = w + cell.h
      const vs = [X, Y, u, w, X1, Y, u1, w, X, Y1, u, w1, X1, Y, u1, w, X1, Y1, u1, w1, X, Y1, u, w1]
      for (let j = 0; j < 24; j += 4) {
        out[o++] = vs[j]; out[o++] = vs[j + 1]; out[o++] = vs[j + 2]; out[o++] = vs[j + 3]
        out[o++] = it.mode; out[o++] = it.al
        out[o++] = it.row; out[o++] = it.sA; out[o++] = it.sB
      }
      if (o + 54 > out.length) break
    }
    return o / 9
  }
}
