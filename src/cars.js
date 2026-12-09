// Road traffic. public/data/roads.json (pipeline/roads.py) holds the drivable streets of the canton
// from swissTLM3D: motorways, slip roads, streets, with heights, one-way carriageways and roundabouts,
// and for every metre whether a roof, a bridge deck or a tree crown hides it from the camera.
//
// Traffic is ambient: cars exist only in and around the view, as many as the streets there carry at
// that hour (a weekday profile of Swiss traffic counts, peaking at 07:30 and 17:30). They follow
// the car ahead (intelligent driver model), slow for curves and turns, stop at signals (guessed:
// busy junctions in built-up areas) and give way at roundabouts. At every junction a car picks its
// way at random, weighted toward the bigger road and the straighter turn. Lorries keep the Swiss
// night ban (22:00 to 05:00).
//
// Bays: the taxi rank on Dammstrasse at Zug station and the bus terminal on Alpenstrasse fill and
// empty by the hour; a taxi or bus that leaves drives off into the streets.
//
// Rendering lives in light.js, with the trains; this file only decides where every vehicle is.

import { MODELS, HEADINGS } from './trainart.js'

const DMIN = 0.3                 // no traffic below this zoom (device px per map px): cars would be specks
const MAXCARS = 1500
const SAMPLE = 20                // metres between the points that tell how much of a road is in view

// Per class of road (roads.py CLASSES): free speed (m/s) and vehicles per km and lane at the evening
// peak on a local road, each [built-up, open country]; route weight at junctions; distance of a
// lane's centre from the centreline on a two-way road (m).
const ROAD = [
  { v: [33, 33], k: [16, 16], w: 10, half: 0 },          // Autobahn (one carriageway, two lanes)
  { v: [22, 22], k: [9, 9], w: 7, half: 0 },             // Autostrasse
  { v: [13.9, 22], k: [20, 9], w: 6, half: 2.3 },        // 10 m street
  { v: [13.9, 22], k: [16, 8], w: 5, half: 2.0 },        // 8 m
  { v: [13.2, 21], k: [9, 5], w: 3.5, half: 1.55 },      // 6 m
  { v: [9.7, 16], k: [3.5, 1.5], w: 1.2, half: 1.05 },   // 4 m
  { v: [7.5, 11], k: [1.2, 0.4], w: 0.45, half: 0.9 },   // 3 m
  { v: [19, 19], k: [5, 5], w: 2.5, half: 0 },           // Einfahrt
  { v: [19, 19], k: [5, 5], w: 1.6, half: 0 },           // Ausfahrt
  { v: [12, 12], k: [0, 0], w: 1.5, half: 1.0 },         // Verbindung (short links)
  { v: [8, 8], k: [1, 1], w: 0.3, half: 1.0 },           // Zufahrt
  { v: [5, 5], k: [0.5, 0.5], w: 0.2, half: 1.2 },       // Platz
  { v: [8, 8], k: [2, 2], w: 0.3, half: 1.0 },           // Raststaette
]
const ONEWAY = 1, REVERSE = 2, URBAN = 4, RESTRICTED = 8, HIDDEN = 16, ROUNDABOUT = 32
// What a road carries (flag bits 7-8, from TLM): 0 local, 1 link or cantonal road, 2 through road,
// 3 motorway. Peak density per lane [built-up, open country] and route weight: through traffic keeps
// to the through roads. (Baarerstrasse, about 20 000 vehicles a day: 1 000 an hour each way at the
// peak, at 25 to 30 km/h between the signals.)
const RANK_K = [null, [18, 6], [34, 11], [16, 16]]
const RANK_W = [1, 2.5, 6, 8]

// Share of the day's traffic in each hour, weekday, as a fraction of the peak hour (Swiss counting
// stations: morning peak 07-08, evening peak 17-18).
const HOUR = [0.8, 0.5, 0.35, 0.3, 0.45, 1.4, 4.0, 7.0, 6.6, 5.3, 5.2, 5.6, 5.7, 5.6, 5.7, 6.3, 7.3, 8.2, 7.0, 5.0, 3.6, 2.9, 2.3, 1.5].map(x => x / 8.2)
export const load = min => {
  const h = min / 60 - 0.5, i = Math.floor(h), f = h - i
  return HOUR[(i + 24) % 24] * (1 - f) + HOUR[(i + 25) % 24] * f
}

// Body colours (multipliers of the white paint in the sprites). 0 stays white: trains are not tinted.
export const PALETTE = [
  [1, 1, 1], [0.97, 0.97, 0.96], [0.13, 0.135, 0.15], [0.7, 0.72, 0.74], [0.36, 0.38, 0.41], [0.13, 0.2, 0.36],
  [0.25, 0.4, 0.62], [0.68, 0.11, 0.11], [0.17, 0.29, 0.22], [0.74, 0.67, 0.52], [0.1, 0.1, 0.11], [0.93, 0.93, 0.92],
  [0.86, 0.43, 0.1], [0.95, 0.78, 0.12], [0.55, 0.08, 0.1], [0.52, 0.55, 0.6],
]
const CAR_COLOURS = [[1, 20], [2, 22], [3, 15], [4, 14], [5, 8], [6, 6], [7, 5], [8, 2], [9, 2], [14, 3], [15, 3]]
const VAN_COLOURS = [[11, 70], [3, 10], [13, 10], [4, 10]]                // white, silver, Swiss Post yellow, grey
const CAB_COLOURS = [[11, 50], [7, 15], [5, 15], [12, 10], [3, 10]]

const clamp = (v, a, b) => Math.min(b, Math.max(a, v))
const smooth = (a, b, x) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t) }
const pick = list => {
  let x = Math.random() * list.reduce((a, e) => a + e[1], 0)
  for (const e of list) { x -= e[1]; if (x <= 0) return e[0] }
  return list[0][0]
}

export function decodeRoads(d) {
  const k = d.step
  const nn = d.nodes.length / 3
  const ni = new Int32Array(nn * 3)
  for (let i = 0, A = 0, B = 0, H = 0; i < nn; i++) {
    A += d.nodes[3 * i]; B += d.nodes[3 * i + 1]; H += d.nodes[3 * i + 2]
    ni[3 * i] = A; ni[3 * i + 1] = B; ni[3 * i + 2] = H
  }
  const line = (ints) => {
    const m = ints.length / 3
    const p = new Float32Array(m * 3), s = new Float32Array(m)
    for (let i = 0; i < m * 3; i++) p[i] = ints[i] * k
    for (let i = 1; i < m; i++) s[i] = s[i - 1] + Math.hypot(p[3 * i] - p[3 * i - 3], p[3 * i + 1] - p[3 * i - 2])
    return { p, s, m, len: s[m - 1] }
  }
  const edges = d.edges.map(([n0, n1, cls, fl, inner, cover], id) => {
    const ints = [ni[3 * n0], ni[3 * n0 + 1], ni[3 * n0 + 2]]
    for (let i = 0; i < inner.length; i += 3) {
      const j = ints.length - 3
      ints.push(ints[j] + inner[i], ints[j + 1] + inner[i + 1], ints[j + 2] + inner[i + 2])
    }
    ints.push(ni[3 * n1], ni[3 * n1 + 1], ni[3 * n1 + 2])
    return { id, n0, n1, cls, fl, cover, ...line(ints) }
  })
  const bays = (d.bays || []).map(b => {
    const ints = []
    for (let i = 0, A = 0, B = 0, H = 0; i < b.pts.length; i += 3) {
      A += b.pts[i]; B += b.pts[i + 1]; H += b.pts[i + 2]
      ints.push(A, B, H)
    }
    return { ...b, ...line(ints) }
  })
  return { nodes: nn, edges, bays, border: new Set(d.border) }
}

// Where on a polyline (edge or bay) a distance x from its start falls: position, and the unit
// direction of the segment.
function onLine(g, x, out) {
  const { s, p, m } = g
  x = clamp(x, 0, g.len)
  let lo = 0, hi = m - 1
  while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (s[mid] <= x) lo = mid; else hi = mid }
  const ds = s[hi] - s[lo], f = ds > 1e-6 ? (x - s[lo]) / ds : 0
  const i = 3 * lo, j = 3 * hi
  out.a = p[i] + (p[j] - p[i]) * f
  out.b = p[i + 1] + (p[j + 1] - p[i + 1]) * f
  out.h = p[i + 2] + (p[j + 2] - p[i + 2]) * f
  out.ta = ds > 1e-6 ? (p[j] - p[i]) / ds : 1
  out.tb = ds > 1e-6 ? (p[j + 1] - p[i + 1]) / ds : 0
  return out
}

export class Cars {
  constructor(roads, proj) {
    this.R = roads
    this.proj = proj
    this.E = roads.edges
    this.list = []
    this.min = 720
    this.t = 0
    this.row0 = 0                     // first row of the roads in the shared cover texture
    this.lanes = new Map()
    this.region = null
    this.view = null
    this.seed = true
    this.seeded = -1
    this.fading = false
    this.fadeZ = 0
    this.on = false
    this.tmp = { a: 0, b: 0, h: 0, ta: 1, tb: 0 }
    this.t1 = { a: 0, b: 0, h: 0, ta: 1, tb: 0 }
    this.t2 = { a: 0, b: 0, h: 0, ta: 1, tb: 0 }
    this.cov = this.coverRaster()
    this.graph()
    this.index()
    this.bays = roads.bays.map(b => new Bay(b, this))
  }

  // Covered metres of every edge and bay, end to end with gaps, in rows of 4096: the shader reads
  // texel (offset + s) of the block that starts at row0.
  coverRaster() {
    const W = 4096
    let off = 8
    const all = [...this.E, ...this.R.bays]
    for (const g of all) { g.coff = off; off += Math.ceil(g.len) + 8 }
    const height = Math.ceil(off / W) + 1
    const data = new Uint8Array(W * height)
    for (const g of all) {
      const c = g.cover
      for (let i = 0; i < c.length; i += 2) data.fill(255, g.coff + c[i], g.coff + c[i + 1])
    }
    return { width: W, height, data }
  }

  graph() {
    const out = Array.from({ length: this.R.nodes }, () => [])      // lanes leaving each node
    const into = Array.from({ length: this.R.nodes }, () => [])     // edges arriving (roundabouts)
    for (const e of this.E) {
      const ow = e.fl & ONEWAY, rev = e.fl & REVERSE
      if (!ow || !rev) { out[e.n0].push([e, 1]); into[e.n1].push([e, 1]) }
      if (!ow || rev) { out[e.n1].push([e, -1]); into[e.n0].push([e, -1]) }
      const c = ROAD[e.cls]
      e.lanes = e.cls === 0 || (ow && e.cls <= 3 && !(e.fl & ROUNDABOUT)) ? 2 : 1
      e.half = ow ? 0 : c.half
      e.rank = (e.fl >> 7) & 3
      const u = e.fl & URBAN ? 0 : 1
      e.v = c.v[u]
      e.k = (e.rank && c.k[u] ? Math.max(RANK_K[e.rank][u], c.k[u]) : c.k[u] * 0.6) * (e.fl & RESTRICTED ? 0.08 : 1)
      e.w = c.w * RANK_W[e.rank] * (e.fl & RESTRICTED ? 0.04 : 1)
      // the tightest bend at each vertex: speed it allows (lateral 2.5 m/s2)
      e.vmax = new Float32Array(e.m).fill(99)
      for (let i = 1; i < e.m - 1; i++) {
        const ax = e.p[3 * i] - e.p[3 * i - 3], ay = e.p[3 * i + 1] - e.p[3 * i - 2]
        const bx = e.p[3 * i + 3] - e.p[3 * i], by = e.p[3 * i + 4] - e.p[3 * i + 1]
        const la = Math.hypot(ax, ay), lb = Math.hypot(bx, by)
        const th = Math.acos(clamp((ax * bx + ay * by) / (la * lb + 1e-9), -1, 1))
        if (th < 0.05) continue
        const r = Math.min(la, lb) / (2 * Math.tan(th / 2))
        e.vmax[i] = Math.max(4, Math.sqrt(2.5 * r))
      }
    }
    this.out = out
    this.into = into
    // signals: busy junctions in town, two phases split by the axis of the roads
    this.signal = new Map()
    for (let n = 0; n < out.length; n++) {
      const inc = this.incident(n)
      if (inc.length < 3 || inc.length > 6) continue
      if (inc.some(([e]) => e.cls <= 1 || e.cls === 7 || e.cls === 8 || e.fl & ROUNDABOUT || !(e.fl & URBAN))) continue
      if (inc.filter(([e]) => e.rank >= 1 && e.cls >= 2 && e.cls <= 4).length < 2 || !inc.some(([e]) => e.rank >= 2)) continue
      const main = inc.reduce((a, b) => (b[0].rank > a[0].rank || (b[0].rank === a[0].rank && b[0].cls < a[0].cls) ? b : a))
      const ax = th => ((th % Math.PI) + Math.PI) % Math.PI
      const ref = ax(main[2])
      const group = new Map()
      for (const [e, , th] of inc) {
        let d = Math.abs(ax(th) - ref)
        d = Math.min(d, Math.PI - d)
        group.set(e.id, d < Math.PI / 4 ? 0 : 1)
      }
      this.signal.set(n, { group, off: Math.random() * 64 })
    }
  }

  // edges at a node, with the bearing from the node into each
  incident(n) {
    if (!this.inc) {
      this.inc = Array.from({ length: this.R.nodes }, () => [])
      for (const e of this.E) { this.inc[e.n0].push(e); if (e.n1 !== e.n0) this.inc[e.n1].push(e) }
    }
    return this.inc[n].map(e => {
      const at0 = e.n0 === n
      const i = at0 ? 0 : 3 * (e.m - 1), j = at0 ? 3 : 3 * (e.m - 2)
      return [e, at0 ? 1 : -1, Math.atan2(e.p[j + 1] - e.p[i + 1], e.p[j] - e.p[i])]
    })
  }

  // a grid of edges by their extent on the map, for the region in view
  index() {
    const { S, KH, XO, YO } = this.proj
    this.G = 1024
    this.grid = new Map()
    for (const e of this.E) {
      const n = Math.max(2, Math.ceil(e.len / SAMPLE) + 1)
      e.sx = new Float32Array(n); e.sy = new Float32Array(n)
      let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity
      for (let i = 0; i < n; i++) {
        const q = onLine(e, (i / (n - 1)) * e.len, this.tmp)
        const x = S * (q.a - q.b) - XO, y = -S / 2 * (q.a + q.b) - KH * q.h - YO
        e.sx[i] = x; e.sy[i] = y
        x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y)
      }
      for (let gy = Math.floor(y0 / this.G); gy <= Math.floor(y1 / this.G); gy++)
        for (let gx = Math.floor(x0 / this.G); gx <= Math.floor(x1 / this.G); gx++) {
          const key = gx * 65536 + gy
          let a = this.grid.get(key)
          if (!a) this.grid.set(key, (a = []))
          a.push(e)
        }
    }
  }

  lane(e, dir, li) {
    const key = e.id * 4 + (dir < 0 ? 2 : 0) + li
    let l = this.lanes.get(key)
    if (!l) {
      const off = e.lanes === 2 ? (li === 0 ? 1.85 : -1.85) : e.half
      l = { e, dir, li, off, len: e.len, cars: [], node: dir > 0 ? e.n1 : e.n0, from: dir > 0 ? e.n0 : e.n1 }
      this.lanes.set(key, l)
    }
    return l
  }

  // position x along a lane (from where it starts) -> point; tangent in the way of travel
  at(l, x, out) {
    onLine(l.e, l.dir > 0 ? x : l.len - x, out)
    if (l.dir < 0) { out.ta = -out.ta; out.tb = -out.tb }
    return out
  }

  setMinute(min) {
    if (Math.abs(min - this.min) > 20 && Math.abs(min - this.min) < 1420) { this.seed = true; for (const b of this.bays) b.reset(min) }
    this.min = min
  }

  // ------------------------------------------------------------ the region in view
  setView(v) {
    const d = v.s * v.dpr
    this.on = d >= DMIN
    this.fadeZ = smooth(DMIN, DMIN * 1.5, d)
    if (!this.on) { if (this.list.length) this.clear(); this.region = null; return }
    const w = v.W / v.s, h = v.H / v.s
    const m = clamp(0.35 * Math.max(w, h), 250, 900)
    const scr = [v.cx - w / 2 - 24 / v.s, v.cy - h / 2 - 24 / v.s, v.cx + w / 2 + 24 / v.s, v.cy + h / 2 + 24 / v.s]
    const R = this.region
    this.screen = scr
    if (R && Math.abs(R.cx - v.cx) < m * 0.15 && Math.abs(R.cy - v.cy) < m * 0.15 && Math.abs(Math.log(R.s / v.s)) < 0.1 && this.t - R.t < 1.5) return
    const box = [v.cx - w / 2 - m, v.cy - h / 2 - m, v.cx + w / 2 + m, v.cy + h / 2 + m]
    const fresh = !R || box[0] > R.box[2] || box[2] < R.box[0] || box[1] > R.box[3] || box[3] < R.box[1] ||
      Math.abs(Math.log(R.s / v.s)) > 0.7
    if (fresh) this.seed = true
    const edges = new Set()
    for (let gy = Math.floor(box[1] / this.G); gy <= Math.floor(box[3] / this.G); gy++)
      for (let gx = Math.floor(box[0] / this.G); gx <= Math.floor(box[2] / this.G); gx++) {
        const a = this.grid.get(gx * 65536 + gy)
        if (a) for (const e of a) edges.add(e)
      }
    // per edge: the cars it carries at the peak (the part of it in the region), and the points where a
    // car may appear (in the region; for a top-up, off the screen too)
    const list = [], cum = [], wt = [], ins = [], off = []
    let tot = 0
    for (const e of edges) {
      const a = [], b = []
      for (let i = 0; i < e.sx.length; i++) {
        if (!this.inBox(e.sx[i], e.sy[i], box)) continue
        a.push(i)
        if (!this.inBox(e.sx[i], e.sy[i], scr)) b.push(i)
      }
      if (!a.length || !e.k) continue
      const w = (a.length / e.sx.length) * e.len * e.k * e.lanes * (e.fl & ONEWAY ? 1 : 2) / 1000
      tot += w
      list.push(e); cum.push(tot); wt.push(w); ins.push(a); off.push(b)
    }
    this.region = { cx: v.cx, cy: v.cy, s: v.s, t: this.t, box, list, cum, tot, wt, ins, off }
  }

  // Where to add cars now: every edge's shortfall against its share at this hour. Cars leave fast
  // roads sooner than slow ones; topping up by shortfall keeps the motorway as full as the lanes in town.
  deficit() {
    const R = this.region, L = load(this.min)
    for (const e of R.list) e.cnt = 0
    for (const c of this.list) if (!c.dying) c.lane.e.cnt = (c.lane.e.cnt || 0) + 1
    const cum = []
    let tot = 0
    for (let i = 0; i < R.list.length; i++) {
      if (R.off[i].length) tot += Math.max(0, R.wt[i] * L - R.list[i].cnt)
      cum.push(tot)
    }
    return { cum, tot, pts: R.off }
  }

  inBox(x, y, b) { return x >= b[0] && x <= b[2] && y >= b[1] && y <= b[3] }

  clear() {
    for (const l of this.lanes.values()) l.cars.length = 0
    this.list.length = 0
  }

  // ------------------------------------------------------------ vehicles
  model(e) {
    const hr = this.min / 60
    const lorries = hr >= 22 || hr < 5 ? 0 : 1
    const big = e.cls <= 1
    const town = e.fl & URBAN
    const mix = big
      ? [['sedan', 34], ['hatch', 15], ['suv', 24], ['van', 11], ['truck', 13 * lorries]]
      : e.cls <= 4 && town
        ? [['sedan', 34], ['hatch', 22], ['suv', 22], ['van', 11], ['truck', 3 * lorries], ['bus', 3 * (hr >= 5 && hr < 24.5 ? 1 : 0)], ['taxi', 1.5]]
        : [['sedan', 36], ['hatch', 26], ['suv', 24], ['van', 11], ['truck', 1 * lorries]]
    const m = pick(mix)
    const tint = m === 'van' ? pick(VAN_COLOURS) : m === 'truck' ? pick(CAB_COLOURS) : m === 'taxi' ? 10 : m === 'bus' ? 0 : pick(CAR_COLOURS)
    return [m, tint]
  }

  make(l, x, v, m, tint, alpha = 1) {
    const heavy = m === 'bus' || m === 'truck'
    const c = {
      lane: l, prev: null, next: null, s: x, v, m, tint, L: MODELS[m].L, cx: MODELS[m].cx,
      a: heavy ? 0.8 : 1.3 + Math.random() * 0.4, vf: heavy ? 0.85 : 0.92 + Math.random() * 0.16,
      alpha, fadeIn: alpha < 1, dying: false, brake: false, off: l.off, turnV: 99, wait: 0,
    }
    this.insert(l, c)
    this.choose(c)
    this.list.push(c)
    return c
  }

  // lane.cars is ordered front first
  insert(l, c) {
    const a = l.cars
    let i = a.length
    while (i > 0 && a[i - 1].s < c.s) i--
    a.splice(i, 0, c)
  }

  remove(c) {
    const a = c.lane.cars, i = a.indexOf(c)
    if (i >= 0) a.splice(i, 1)
    const j = this.list.indexOf(c)
    if (j >= 0) this.list.splice(j, 1)
  }

  // the way on at the end of the lane: weighted by road class and how straight the turn is
  choose(c) {
    const l = c.lane
    const opts = this.out[l.node]
    const end = this.at(l, l.len, this.tmp)
    const ta = end.ta, tb = end.tb
    let tot = 0
    const w = []
    for (const [e, dir] of opts) {
      if (e === l.e) { w.push(0); continue }
      if (c.m === 'bus' && (e.cls < 2 || e.cls > 6)) { w.push(0); continue }
      const q = onLine(e, dir > 0 ? 0 : e.len, this.t1)
      const qa = dir > 0 ? q.ta : -q.ta, qb = dir > 0 ? q.tb : -q.tb
      const cos = ta * qa + tb * qb
      const turn = cos > 0.85 ? 1 : cos > 0.3 ? 0.55 : cos > -0.5 ? 0.35 : 0.06
      const x = e.w * turn
      w.push(x)
      tot += x
    }
    c.next = null
    c.turnV = 99
    if (tot <= 0) return
    let r = Math.random() * tot, k = 0
    for (; k < w.length - 1; k++) { r -= w[k]; if (r <= 0 && w[k] > 0) break }
    while (w[k] <= 0) k = (k + 1) % w.length
    const [e, dir] = opts[k]
    const li = e.lanes === 2 ? (c.lane.e.lanes === 2 ? c.lane.li : Math.random() < 0.65 ? 0 : 1) : 0
    c.next = this.lane(e, dir, li)
    const q = this.at(c.next, 0, this.t1)
    const cos = ta * q.ta + tb * q.tb
    c.turnV = cos > 0.94 ? 99 : cos > 0.5 ? 11 : cos > -0.2 ? 7 : 4.5
  }

  // a point on the car's path, ds metres from its front (negative: behind)
  path(c, ds, out) {
    let x = c.s + ds, l = c.lane
    if (x > l.len && c.next) { x -= l.len; l = c.next }
    else if (x < 0 && c.prev) { x += c.prev.len; l = c.prev }
    this.at(l, clamp(x, 0, l.len), out)
    out.l = l
    out.x = clamp(x, 0, l.len)
    return out
  }

  // a car somewhere on the edges, weighted by `w` = { cum, tot, pts } (sample points per edge)
  spawn(seeding, w) {
    const R = this.region
    if (!R || !(w.tot > 0)) return false
    for (let tries = 0; tries < 6; tries++) {
      let r = Math.random() * w.tot, lo = 0, hi = w.cum.length - 1
      while (lo < hi) { const mid = (lo + hi) >> 1; if (w.cum[mid] < r) lo = mid + 1; else hi = mid }
      const e = R.list[lo], inside = w.pts[lo]
      if (!inside.length) continue
      const i = inside[Math.floor(Math.random() * inside.length)]
      const ex = clamp(((i + Math.random() - 0.5) / (e.sx.length - 1)) * e.len, 0, e.len)
      const ow = e.fl & ONEWAY
      const dir = ow ? (e.fl & REVERSE ? -1 : 1) : Math.random() < 0.5 ? 1 : -1
      const l = this.lane(e, dir, e.lanes === 2 ? (Math.random() < 0.6 ? 0 : 1) : 0)
      const x = dir > 0 ? ex : e.len - ex
      if (!seeding) {
        const { S, KH, XO, YO } = this.proj
        const q = this.at(l, x, this.tmp)
        if (this.inBox(S * (q.a - q.b) - XO, -S / 2 * (q.a + q.b) - KH * q.h - YO, this.screen)) continue
      }
      if (l.cars.some(o => Math.abs(o.s - x) < 9 + o.L)) continue
      const [m, tint] = this.model(e)
      if (m === 'bus' && (e.fl & HIDDEN)) continue
      this.make(l, x, e.v * (0.5 + Math.random() * 0.4), m, tint, seeding ? 0 : 1)
      return true
    }
    return false
  }

  // ------------------------------------------------------------ simulation
  update(dt, v) {
    this.t += dt
    this.setView(v)
    for (const b of this.bays) b.update(dt)
    if (!this.on || !this.region) { this.fading = false; return 0 }
    const R = this.region
    const want = Math.min(MAXCARS, R.tot * load(this.min))
    // keep the count near what the streets in view carry now (a jump of the clock or the view fills
    // the streets at once, at most a few times a second while the clock is dragged)
    if (this.seed && this.t - this.seeded > 0.3) {
      this.seeded = this.t
      this.clear()
      for (const b of this.bays) b.reset(this.min, true)
      const n = Math.round(want), w = { cum: R.cum, tot: R.tot, pts: R.ins }
      for (let i = 0; i < n; i++) this.spawn(true, w)
      this.seed = false
    } else if (this.list.length < want) {
      const w = this.deficit()
      for (let i = 0; i < 12 && this.list.length < want; i++) if (!this.spawn(false, w)) break
    } else {
      if (this.list.length > want * 1.25 + 4) {
        for (const c of this.list) if (!c.dying && this.list.length > want * 1.1 && Math.random() < 0.02) c.dying = true
      }
    }
    let n = Math.ceil(dt / 0.1)
    const h = dt / Math.max(1, n)
    while (n-- > 0) this.step(h)
    let top = 0, fading = this.fadeZ > 0 && this.fadeZ < 1
    for (const c of this.list) { if (c.v > top) top = c.v; if (c.alpha < 1) fading = true }
    for (const b of this.bays) for (const o of b.q) { if (o.v > top) top = o.v; if (o.alpha < 1) fading = true }
    this.fading = fading
    return top
  }

  step(dt) {
    const { S, KH, XO, YO } = this.proj
    const box = this.region.box
    const lightsOn = this.min >= 300 && this.min < 1410
    // front to back on every lane, so a leader has moved before the car behind looks at it
    for (const l of this.lanes.values()) {
      const a = l.cars
      for (let i = 0; i < a.length; i++) {
        const c = a[i]
        if (c.lane !== l) continue
        this.drive(c, i, dt, lightsOn)
      }
    }
    // move cars across lane ends; drop those that left the region or ended
    for (let i = this.list.length - 1; i >= 0; i--) {
      const c = this.list[i]
      if (c.dying) { c.alpha -= dt * 1.2; if (c.alpha <= 0) { this.remove(c); continue } }
      else if (c.fadeIn) { c.alpha = Math.min(1, c.alpha + dt * 1.5); if (c.alpha >= 1) c.fadeIn = false }
      let guard = 3
      while (c.s > c.lane.len && guard-- > 0) {
        if (!c.next) break
        const l = c.lane
        const j = l.cars.indexOf(c)
        if (j >= 0) l.cars.splice(j, 1)
        c.s -= l.len
        c.prev = l
        c.lane = c.next
        this.insert(c.lane, c)
        this.choose(c)
      }
      if (c.s > c.lane.len && !c.next) { this.remove(c); continue }
      if (!c.dying) {
        const q = this.at(c.lane, clamp(c.s - c.L / 2, 0, c.lane.len), this.tmp)
        const x = S * (q.a - q.b) - XO, y = -S / 2 * (q.a + q.b) - KH * q.h - YO
        if (!this.inBox(x, y, box)) this.remove(c)
      }
    }
  }

  drive(c, i, dt, lightsOn) {
    const l = c.lane, e = l.e
    // free speed: the road's, slower in rush hour on busy streets in town
    let v0 = e.v * c.vf
    if (e.fl & URBAN && e.rank >= 1 && e.cls >= 2 && e.cls <= 4) v0 *= 1 - 0.3 * smooth(0.6, 1, load(this.min))
    // bends ahead on this lane, and the turn at its end
    const ahead = c.v * c.v / 4 + 15
    const left = l.len - c.s
    for (let k = 1; k < e.m - 1; k++) {
      const vx = l.dir > 0 ? e.s[k] : l.len - e.s[k]
      const d = vx - c.s
      if (d < -c.L || d > ahead) continue
      v0 = Math.min(v0, Math.sqrt(e.vmax[k] ** 2 + 4 * Math.max(0, d)))
    }
    if (left < ahead) v0 = Math.min(v0, Math.sqrt(c.turnV ** 2 + 4 * Math.max(0, left)))
    v0 = Math.max(v0, 2)
    // the gap to what is ahead: the car in front, or a stop line
    let gap = Infinity, vl = 0
    if (i > 0) { const o = l.cars[i - 1]; gap = o.s - o.L - c.s; vl = o.v }
    else if (c.next && c.next.cars.length) { const o = c.next.cars[c.next.cars.length - 1]; gap = left + o.s - o.L; vl = o.v }
    if (!c.next) {
      // the road ends: the canton border, or a dead end (into a driveway): fade out
      if (left < 14) c.dying = true
    } else {
      let stop = false
      const sg = lightsOn && this.signal.get(l.node)
      if (sg) {
        const g = sg.group.get(e.id) || 0
        const t = (this.t + sg.off) % 64
        const green = g === 0 ? t < 27 : t >= 32 && t < 59
        const amber = g === 0 ? t >= 27 && t < 30 : t >= 59 && t < 62
        if (!green && !(amber && left < c.v * c.v / 6 + 2)) stop = true
      }
      if (!stop && c.next.e.fl & ROUNDABOUT && !(e.fl & ROUNDABOUT)) {
        for (const [re, rdir] of this.into[l.node]) {
          if (!(re.fl & ROUNDABOUT)) continue
          const rl = this.lanes.get(re.id * 4 + (rdir < 0 ? 2 : 0))
          if (rl && rl.cars.some(o => rl.len - o.s < 14 && o.v > 1)) { stop = true; break }
        }
      }
      if (stop) {
        const sl = left - (e.cls <= 4 ? 4 : 2)
        if (sl > -1 && sl < gap) { gap = sl; vl = 0 }
      }
    }
    // intelligent driver model
    const b = 2.5, s0 = 2.0, T = e.cls <= 1 ? 1.1 : 1.3
    const sStar = s0 + Math.max(0, c.v * T + c.v * (c.v - vl) / (2 * Math.sqrt(c.a * b)))
    let acc = c.a * (1 - (c.v / v0) ** 4 - (gap > 0 ? (sStar / gap) ** 2 : 100))
    acc = clamp(acc, -9, c.a)
    c.brake = acc < -0.6 && c.v > 0.5 || c.v < 0.3 && gap < 12
    c.v = Math.max(0, c.v + acc * dt)
    if (gap < 0.2) c.v = 0
    // no gridlock: a car that has stood for a minute and a half leaves the scene
    c.wait = c.v < 0.3 ? c.wait + dt : 0
    if (c.wait > 90 && !c.dying) c.dying = true
    c.s += c.v * dt
    c.off += (l.off - c.off) * Math.min(1, dt * 2.5)
  }

  // ------------------------------------------------------------ handing over from a bay
  adopt(node, m, tint, tangent) {
    if (!this.on || !this.region) return
    const opts = this.out[node]
    let best = null, bw = 0
    for (const [e, dir] of opts) {
      if (m === 'bus' && (e.cls < 2 || e.cls > 6)) continue
      const q = onLine(e, dir > 0 ? 0 : e.len, this.t1)
      const cos = tangent[0] * q.ta * dir + tangent[1] * q.tb * dir
      const w = e.w * (cos > 0.3 ? 1 : 0.4) * Math.random()
      if (w > bw) { bw = w; best = [e, dir] }
    }
    if (!best) return
    const l = this.lane(best[0], best[1], 0)
    if (l.cars.length && l.cars[l.cars.length - 1].s < MODELS[m].L + 3) return
    this.make(l, MODELS[m].L, 4, m, tint)
  }

  // ------------------------------------------------------------ sprites
  // Appends what the view shows to `items` (see trains.js).
  items(v, atlas, items) {
    if (!this.on || !atlas) return
    const { S, KH, XO, YO } = this.proj
    const d = v.s * v.dpr
    const m0 = 40 / d
    const x0 = v.cx - v.W / 2 / v.s - m0, x1 = v.cx + v.W / 2 / v.s + m0
    const y0 = v.cy - v.H / 2 / v.s - m0, y1 = v.cy + v.H / 2 / v.s + m0
    const p = this.tmp, f = this.t1, r = this.t2
    const fz = this.fadeZ
    for (const c of this.list) {
      this.path(c, -c.L / 2, p)
      const x = S * (p.a - p.b) - XO, y = -S / 2 * (p.a + p.b) - KH * p.h - YO
      if (x < x0 || x > x1 || y < y0 || y > y1) continue
      const pl = p.l, px = p.x
      const e = pl.e
      let al = c.alpha * fz
      if (e.fl & HIDDEN) al *= 1 - smooth(0, 10, Math.min(px, pl.len - px))
      if (!c.next) al *= smooth(0, 14, c.lane.len - c.s)
      if (al < 0.02) continue
      this.path(c, -c.L / 2 + c.L * 0.35, f)
      this.path(c, -c.L / 2 - c.L * 0.35, r)
      let ta = f.a - r.a, tb = f.b - r.b
      const n = Math.hypot(ta, tb)
      if (n < 1e-6) { ta = p.ta; tb = p.tb } else { ta /= n; tb /= n }
      const ca = p.a + tb * c.off, cb = p.b - ta * c.off       // keep right
      const X = S * (ca - cb) - XO, Y = -S / 2 * (ca + cb) - KH * p.h - YO
      const th = Math.atan2(tb, ta)
      const k = ((Math.round(th / (Math.PI * 2) * HEADINGS) % HEADINGS) + HEADINGS) % HEADINGS
      const cell = atlas.cells[c.m]
      const ex = pl.dir > 0 ? px : pl.len - px                   // the centre, along its edge
      items.push({ m: c.m, k, x: X, y: Y, z: 0.5 * p.h - 0.6124 * (ca + cb), al, mode: 3 + 4 * c.tint + (c.brake ? 512 : 0), row: this.row0,
        sA: e.coff + ex + pl.dir * (cell.x0 - c.cx), sB: pl.dir * (cell.x1 - cell.x0) })
    }
    for (const b of this.bays) b.items(v, atlas, items, x0, x1, y0, y1)
  }
}

// ---------------------------------------------------------------- bays
// A queue along a hand-drawn line: vehicles wait nose to tail with the front one at `head`; it
// leaves along the rest of the line and joins the streets at node `node`.
const BAY = {
  taxi: {
    model: 'taxi', tint: 10, creep: 2.5,
    want: [3, 2, 1, 1, 1, 2, 4, 7, 7, 5, 4, 4, 4, 4, 4, 5, 6, 7, 7, 6, 5, 4, 4, 4],        // taxis by hour
    leave: [0.25, 0.15, 0.05, 0.05, 0.05, 0.3, 0.8, 1.6, 1.6, 0.9, 0.6, 0.6, 0.7, 0.6, 0.6, 0.8, 1.1, 1.6, 1.6, 1.0, 0.7, 0.6, 0.6, 0.5],  // per minute
  },
  bus: {
    model: 'bus', tint: 0, creep: 3,
    want: [1, 0, 0, 0, 0, 1, 2, 3, 3, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 2, 2, 1, 1, 1],
    leave: [0.2, 0, 0, 0, 0, 0.3, 0.5, 0.7, 0.7, 0.5, 0.4, 0.4, 0.4, 0.4, 0.4, 0.5, 0.6, 0.7, 0.7, 0.5, 0.4, 0.3, 0.3, 0.2],
  },
}

class Bay {
  constructor(g, cars) {
    this.g = g
    this.cars = cars
    this.cfg = BAY[g.kind]
    this.L = MODELS[this.cfg.model].L
    this.cap = Math.floor(g.head / g.gap) + 1
    this.q = []                         // front first: { x, v, alpha, leaving, wait }
    this.reset(cars.min, true)
  }

  want(min) { return Math.min(this.cap, this.cfg.want[Math.floor(min / 60) % 24]) }

  reset(min, now) {
    const n = this.want(min)
    this.q = Array.from({ length: n }, (_, i) => ({ x: this.g.head - i * this.g.gap, v: 0, alpha: 1, leaving: false, wait: 30 * Math.random() }))
  }

  update(dt) {
    const g = this.g, cfg = this.cfg, min = this.cars.min
    const hr = Math.floor(min / 60) % 24
    const q = this.q
    const waiting = q.filter(o => !o.leaving)
    // the front vehicle leaves now and then; more often when the rank is fuller than the hour wants
    const f = waiting[0]
    if (f && f.x > g.head - 1 && f.wait > 12) {
      const rate = cfg.leave[hr] / 60 * (waiting.length > this.want(min) ? 2 : 1)
      if (Math.random() < rate * dt) f.leaving = true
    }
    // another one arrives at the back when there is room and the hour wants more
    if (waiting.length < this.want(min) && Math.random() < dt / 20) {
      const slot = g.head - waiting.length * g.gap
      const last = q[q.length - 1]
      const x = Math.max(0, slot - 10)
      if (!last || last.x - this.L - 2 > x) q.push({ x, v: 2, alpha: 0, leaving: false, wait: 0 })
    }
    let k = 0
    for (let i = 0; i < q.length; i++) {
      const o = q[i]
      o.wait += dt
      o.alpha = Math.min(1, o.alpha + dt * 1.2)
      const lead = i > 0 ? q[i - 1] : null
      let target = o.leaving ? g.len + 1 : g.head - k * g.gap
      if (!o.leaving) k++
      if (lead) target = Math.min(target, lead.x - this.L - 1.2)
      const vmax = o.leaving ? 6 : cfg.creep
      const want = clamp((target - o.x) * 0.8, 0, vmax)
      o.v += clamp(want - o.v, -3 * dt, 1.5 * dt)
      o.x = Math.min(o.x + o.v * dt, Math.max(o.x, target))
      if (o.v > 0.3) o.wait = 0
    }
    // gone: into the streets
    while (q.length && q[0].leaving && q[0].x >= g.len) {
      const end = onLine(g, g.len, this.cars.tmp)
      this.cars.adopt(g.node, cfg.model, cfg.tint, [end.ta, end.tb])
      q.shift()
    }
  }

  items(v, atlas, items, x0, x1, y0, y1) {
    const { S, KH, XO, YO } = this.cars.proj
    const g = this.g, cell = atlas.cells[this.cfg.model]
    const p = this.cars.tmp, f = this.cars.t1, r = this.cars.t2
    for (const o of this.q) {
      const xc = o.x - this.L / 2
      onLine(g, xc, p)
      const x = S * (p.a - p.b) - XO, y = -S / 2 * (p.a + p.b) - KH * p.h - YO
      if (x < x0 || x > x1 || y < y0 || y > y1) continue
      onLine(g, xc + this.L * 0.35, f)
      onLine(g, xc - this.L * 0.35, r)
      const th = Math.atan2(f.b - r.b, f.a - r.a)
      const k = ((Math.round(th / (Math.PI * 2) * HEADINGS) % HEADINGS) + HEADINGS) % HEADINGS
      items.push({ m: this.cfg.model, k, x, y, z: 0.5 * p.h - 0.6124 * (p.a + p.b), al: o.alpha * this.cars.fadeZ, mode: 3 + 4 * this.cfg.tint + (o.v > 0.2 && !o.leaving ? 512 : 0),
        row: this.cars.row0, sA: g.coff + xc + cell.x0, sB: cell.x1 - cell.x0 })
    }
  }
}
