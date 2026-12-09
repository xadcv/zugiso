// Road traffic. public/data/roads.json (pipeline/roads.py) holds the drivable streets of the canton
// from swissTLM3D: motorways, slip roads, streets, with heights, one-way carriageways and roundabouts,
// and for every metre whether a roof, a bridge deck or a tree crown hides it from the camera.
//
// Traffic is ambient: cars exist only in and around the view, as many as the streets there carry at
// that hour (a weekday profile of Swiss traffic counts, peaking at 07:30 and 17:30). They follow
// the car ahead (intelligent driver model), slow for curves and turns and stop at signals (guessed:
// busy junctions in built-up areas). At every junction a car picks its way at random, weighted toward
// the bigger road and the straighter turn, as far ahead as it looks. Lorries keep the Swiss night ban
// (22:00 to 05:00).
//
// No two vehicles share the road: a car follows whatever is ahead along its whole way (the last car on
// the lanes ahead, and the car that has just turned off, while its tail is still in the junction).
// Each movement through a junction (in on one lane, out on another) has the strip a car of each size
// sweeps through it, and each pair of movements has the stretch of each where the strips touch. A car
// holds the junction from its stop line until it is clear of every such stretch, and takes it only when
// no holder is still in the stretch it needs and no car with the right of way (major road, roundabout,
// straight on) will get there first; where lanes merge, cars go in turn, nearest first; and it goes only
// when there is room beyond (and, into a roundabout, room on the ring and at its exit), so no one stops
// inside a junction. Lines that TLM draws closer than their lanes (twin carriageways, the two directions
// of a slip road) have their lanes moved apart.
//
// Bays: the taxi rank on Dammstrasse at Zug station and the bus terminal on Alpenstrasse fill and
// empty by the hour; a taxi or bus that leaves gives way and drives off into the streets.
//
// Rendering lives in light.js, with the trains; this file only decides where every vehicle is.

import { MODELS, HEADINGS } from './trainart.js'

const DMIN = 0.3                 // no traffic below this zoom (device px per map px): cars would be specks
const MAXCARS = 1500
const SAMPLE = 20                // metres between the points that tell how much of a road is in view
const BLEND = 8                  // metres over which a car crosses from one lane's offset to the next's
const LOOK = 30                  // the least distance a driver looks ahead along the way (m)
const BSAFE = 3                  // braking a driver accepts for one who merges in front (m/s2)
const S0 = 2                     // gap to the car in front when standing (m)

// Per class of road (roads.py CLASSES): free speed (m/s) and vehicles per km and lane at the evening
// peak on a local road, each [built-up, open country]; route weight at junctions; distance of a
// lane's centre from the centreline on a two-way road (m).
const ROAD = [
  { v: [33, 33], k: [16, 16], w: 10, half: 0 },          // Autobahn (one carriageway, two lanes)
  { v: [22, 22], k: [9, 9], w: 7, half: 0 },             // Autostrasse
  { v: [13.9, 22], k: [20, 9], w: 6, half: 2.3 },        // 10 m street
  { v: [13.9, 22], k: [16, 8], w: 5, half: 2.0 },        // 8 m
  { v: [13.2, 21], k: [9, 5], w: 3.5, half: 1.55 },      // 6 m
  { v: [9.7, 16], k: [3.5, 1.5], w: 1.2, half: 1.15 },   // 4 m
  { v: [7.5, 11], k: [1.2, 0.4], w: 0.45, half: 1.05 },  // 3 m (two cars pass, just)
  { v: [19, 19], k: [5, 5], w: 2.5, half: 0 },           // Einfahrt
  { v: [19, 19], k: [5, 5], w: 1.6, half: 0 },           // Ausfahrt
  { v: [12, 12], k: [0, 0], w: 1.5, half: 1.15 },        // Verbindung (short links)
  { v: [8, 8], k: [1, 1], w: 0.3, half: 1.15 },          // Zufahrt
  { v: [5, 5], k: [0.5, 0.5], w: 0.2, half: 1.2 },       // Platz
  { v: [8, 8], k: [2, 2], w: 0.3, half: 1.15 },          // Raststaette
]
// half the width of a road of each class (m): the size of a junction
const HALFW = [5.5, 4.5, 5, 4, 3, 2, 1.5, 3, 3, 2, 1.5, 3, 2]
// size classes for the geometry of junctions: a car (and van), a bus or lorry (length, width), and
// the step between the places of a body that are tried
const KL = [4.7, 12], KW = [2.0, 2.55], ST = 0.75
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
    this.nl = 0                       // lanes made so far (their uid)
    this.nc = 0                       // cars made so far (their id)
    this.region = null
    this.view = null
    this.seed = true
    this.seeded = -1
    this.fading = false
    this.fadeZ = 0
    this.on = false
    this.app = new Map()              // node -> the cars that come up to it, this step
    this.touched = []
    this.stamp = 0; this.occ = []      // lanes with cars this frame
    this.hold = new Map()             // node -> the cars that hold its junction (in it, or bound to enter)
    this.nmv = 0                      // ways through junctions (lane in, lane out, size): see mv()
    this.lanesN = new Map()           // node -> lanes into and out of it
    this.turns = new Map()            // movement -> speed and kind of the turn
    this.wbuf = []
    this.pair2 = [null, null]
    this.grid = null
    this.gridT = -1
    const pt = () => ({ a: 0, b: 0, h: 0, ta: 1, tb: 0, k: 0, x: 0, l: null })
    this.tmp = pt(); this.t1 = pt(); this.t2 = pt(); this.t3 = pt(); this.t4 = pt()
    this.u0 = pt(); this.u1 = pt(); this.u2 = pt(); this.u3 = pt()
    this.cov = this.coverRaster()
    this.graph()
    this.index()
    this.bays = roads.bays.map((g, i) => {
      // a bay is a lane of its own that ends at its node
      Object.assign(g, { id: -1 - i, cls: 10, fl: 0, rank: 0, v: 6, k: 0, w: 0, lanes: 1, half: 0, vmax: bends(g) })
      const l = { e: g, dir: 1, li: 0, off: 0, len: g.len, cars: [], node: g.node, from: -1, uid: this.nl++, gone: null, bay: true, st: 0, tn: null, tt: null, mv: null }
      this.lanes.set(-1 - i, l)
      return new Bay(g, this, l)
    })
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
    const nn = this.R.nodes
    const out = Array.from({ length: nn }, () => [])      // lanes leaving each node
    for (const e of this.E) {
      const ow = e.fl & ONEWAY, rev = e.fl & REVERSE, loop = e.n0 === e.n1 && e.len < 1   // (a seam of the joined lines)
      if ((!ow || !rev) && !loop) out[e.n0].push([e, 1])
      if ((!ow || rev) && !loop) out[e.n1].push([e, -1])
      const c = ROAD[e.cls]
      e.lanes = ow && e.cls <= 3 && !(e.fl & ROUNDABOUT) ? 2 : 1
      e.half = ow ? 0 : Math.max(c.half, e.cls <= 1 ? 1.85 : 0)    // (a motorway mapped as one way for both)
      e.rank = (e.fl >> 7) & 3
      const u = e.fl & URBAN ? 0 : 1
      e.v = c.v[u]
      e.k = (e.rank && c.k[u] ? Math.max(RANK_K[e.rank][u], c.k[u]) : c.k[u] * 0.6) * (e.fl & RESTRICTED ? 0.08 : 1)
      e.w = c.w * RANK_W[e.rank] * (e.fl & RESTRICTED ? 0.04 : 1)
      e.vmax = bends(e)
      e.ring = null
    }
    this.out = out
    this.twins()
    // roundabouts: each ring, its length and how many cars it takes (one car to some 8 m, less one,
    // so that a ring never fills up and locks)
    const up = new Map(), find = n => { while (up.has(n)) n = up.get(n); return n }
    for (const e of this.E) if (e.fl & ROUNDABOUT) { const a = find(e.n0), b = find(e.n1); if (a !== b) up.set(a, b) }
    const rings = new Map()
    for (const e of this.E) if (e.fl & ROUNDABOUT) {
      const r = find(e.n0)
      if (!rings.has(r)) rings.set(r, { len: 0, lanes: [], cnt: 0, cap: 0 })
      e.ring = rings.get(r)
      e.ring.len += e.len
    }
    this.rings = [...rings.values()]
    for (const g of this.rings) g.cap = Math.max(2, Math.floor(g.len / 8) - 1)
    // junctions: how many ways meet at a node, and the radius of the disc that a car must have to
    // itself (with every car whose way crosses its own) while it passes
    this.deg = new Uint8Array(nn)
    this.nodeR = new Float32Array(nn)
    for (const e of this.E) {
      const h = HALFW[e.cls] + (e.lanes === 2 && e.cls > 0 ? 1.5 : 0)
      this.nodeR[e.n0] = Math.max(this.nodeR[e.n0], h)
      this.nodeR[e.n1] = Math.max(this.nodeR[e.n1], h)
      if (e.n0 !== e.n1) { this.deg[e.n0]++; this.deg[e.n1]++ }
    }
    for (const g of this.R.bays) this.deg[g.node]++
    for (let n = 0; n < nn; n++) this.nodeR[n] = clamp(this.nodeR[n] + 0.5, 2.5, 7)
    // where cars must sort out who goes first: where three ways or more meet, and sharp bends between
    // two (cars coming the other way cut the corner)
    this.junc = new Uint8Array(nn)
    for (let n = 0; n < nn; n++) {
      if (this.deg[n] >= 3) { this.junc[n] = 1; continue }
      if (this.deg[n] !== 2) continue
      const inc = this.incident(n)
      if (inc.length === 2 && Math.cos(inc[0][2] - inc[1][2]) > -0.9) this.junc[n] = 1
    }
    // signals: busy junctions in town, two phases split by the axis of the roads
    this.signal = new Map()
    for (let n = 0; n < nn; n++) {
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
      this.signal.set(n, { group, off: Math.random() * 64, ref })
    }
    // A junction mapped as several nodes (dual carriageways, turning lanes) runs one set of signals:
    // its nodes share the cycle and the axis, and the short links between them have no signal.
    const ax = th => ((th % Math.PI) + Math.PI) % Math.PI
    for (const e of this.E) {
      const A = this.signal.get(e.n0), B = this.signal.get(e.n1)
      if (!A || !B || e.len > 30 || A === B) continue
      const root = x => { while (x.up) x = x.up; return x }
      const ra = root(A), rb = root(B)
      if (ra !== rb) rb.up = ra
    }
    for (const [n, sg] of this.signal) {
      let r = sg
      while (r.up) r = r.up
      if (r === sg) continue
      sg.off = r.off
      for (const [e, , th] of this.incident(n)) {
        let d = Math.abs(ax(th) - r.ref)
        d = Math.min(d, Math.PI - d)
        sg.group.set(e.id, d < Math.PI / 4 ? 0 : 1)
      }
    }
    for (const e of this.E) {
      const A = this.signal.get(e.n0), B = this.signal.get(e.n1)
      if (!A || !B || e.len > 30) continue
      let ra = A, rb = B
      while (ra.up) ra = ra.up
      while (rb.up) rb = rb.up
      if (ra === rb) { A.group.set(e.id, -1); B.group.set(e.id, -1) }
    }
  }

  // A divided road is two lines, one per carriageway, but on the motorways the lines lie close to
  // the median rather than on the middle of each carriageway, and some slip roads that carry both
  // ways are drawn as an exit and an entry on top of each other. Where a one-way line has traffic
  // the other way close on its left, its lanes move out to the right until the nearest lanes of the
  // two are a lane apart (5 m across a motorway median); a two-way neighbour does not move, so the
  // one-way line takes all of the shift.
  twins() {
    const G = 16, grid = new Map(), pts = []
    const base = e => e.fl & ONEWAY ? (e.lanes === 2 ? -1.85 : 0) : -e.half
    for (const e of this.E) {
      e.sh = 0
      if (e.fl & ROUNDABOUT) continue
      const n = Math.max(3, Math.ceil(e.len / 8) + 1)
      const P = []
      for (let i = 0; i < n; i++) {
        const q = this.at(this.lane0(e), (i + 0.5) / n * e.len, this.tmp)
        const r = { e, a: q.a, b: q.b, ta: q.ta, tb: q.tb }
        P.push(r)
        const k = Math.floor(q.a / G) * 100003 + Math.floor(q.b / G)
        let c = grid.get(k)
        if (!c) grid.set(k, (c = []))
        c.push(r)
      }
      if (e.fl & ONEWAY) pts.push(P)
    }
    for (const P of pts) {
      const e = P[0].e, ds = [], be = base(e)
      for (const p of P) {
        let best = -Infinity
        const gx = Math.floor(p.a / G), gy = Math.floor(p.b / G)
        for (let i = -1; i <= 1; i++) for (let j = -1; j <= 1; j++) {
          for (const q of grid.get((gx + i) * 100003 + gy + j) || []) {
            if (q.e === e) continue
            const t = q.e, ow = t.fl & ONEWAY, dot = p.ta * q.ta + p.tb * q.tb
            if (ow ? dot > -0.8 : Math.abs(dot) < 0.8) continue
            const dx = q.a - p.a, dy = q.b - p.b
            const left = -p.tb * dx + p.ta * dy, along = p.ta * dx + p.tb * dy
            if (left < -1 || Math.abs(along) > 8 || left > 15) continue
            const W = e.cls <= 1 && t.cls <= 1 ? 5 : 3.3
            const need = W - (left + be + base(t))
            const share = ow ? need / 2 : need
            if (share > best) best = share
          }
        }
        if (best > -Infinity) ds.push(best)
      }
      if (ds.length < P.length * 0.3) continue
      ds.sort((x, y) => x - y)
      e.sh = clamp(ds[ds.length >> 1], 0, 3.6)
    }
  }

  // a lane of edge e the way its traffic runs (for geometry only)
  lane0(e) { return { e, dir: e.fl & REVERSE ? -1 : 1, len: e.len } }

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
    this.egrid = new Map()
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
          let a = this.egrid.get(key)
          if (!a) this.egrid.set(key, (a = []))
          a.push(e)
        }
    }
  }

  lane(e, dir, li) {
    const key = e.id * 4 + (dir < 0 ? 2 : 0) + li
    let l = this.lanes.get(key)
    if (!l) {
      const off = e.lanes === 2 ? (li === 0 ? 1.85 : -1.85) + e.sh : e.half + e.sh
      l = { e, dir, li, off, len: e.len, cars: [], node: dir > 0 ? e.n1 : e.n0, from: dir > 0 ? e.n0 : e.n1, uid: this.nl++, gone: null, bay: false, st: 0, tn: null, tt: null, mv: null }
      this.lanes.set(key, l)
      if (e.ring) e.ring.lanes.push(l)
    }
    return l
  }

  // position x along a lane (from where it starts) -> point; tangent in the way of travel
  at(l, x, out) {
    onLine(l.e, l.dir > 0 ? x : l.len - x, out)
    if (l.dir < 0) { out.ta = -out.ta; out.tb = -out.tb }
    return out
  }

  // x metres along lane seq[k] of a run of lanes, running on into the lanes before and after
  along(seq, k, x, out) {
    while (x > seq[k].len && k + 1 < seq.length) { x -= seq[k].len; k++ }
    while (x < 0 && k > 0) { k--; x += seq[k].len }
    x = clamp(x, 0, seq[k].len)
    this.at(seq[k], x, out)
    out.k = k; out.x = x; out.l = seq[k]
    return out
  }

  // how far right of the centreline a car drives: its lane's offset, crossing over to the next lane's
  // within BLEND metres around the node between them
  offAt(seq, k, x, heavy) {
    const l = seq[k], D = BLEND / 2
    const o = heavy ? hoff : m => m.off
    const o0 = o(l)
    let off = o0
    if (k > 0 && x < D) off += (o(seq[k - 1]) - o0) * (1 - smooth(-D, D, x))
    if (k + 1 < seq.length && l.len - x < D) off += (o(seq[k + 1]) - o0) * smooth(-D, D, x - l.len)
    return off
  }

  // Where a vehicle of length L whose centre is x metres along seq[k] is drawn: on its lane's side of
  // the road, heading along the chord between points 0.35 L ahead and behind.
  poseOn(seq, k, x, L, out) {
    const p = this.along(seq, k, x, this.u0)
    const f = this.along(seq, k, x + 0.35 * L, this.u1)
    const r = this.along(seq, k, x - 0.35 * L, this.u2)
    let ta = f.a - r.a, tb = f.b - r.b
    const n = Math.hypot(ta, tb)
    if (n < 1e-6) { ta = p.ta; tb = p.tb } else { ta /= n; tb /= n }
    const off = this.offAt(seq, p.k, p.x, L > 7)
    out.a = p.a + tb * off; out.b = p.b - ta * off; out.h = p.h
    out.ta = ta; out.tb = tb; out.l = p.l; out.x = p.x; out.k = p.k
    return out
  }

  pose(c, out) { return this.poseOn(c.trail, c.k, c.s - c.L / 2, c.L, out) }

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
        const a = this.egrid.get(gx * 65536 + gy)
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
    for (const c of this.list) c.dead = true
    for (const l of this.lanes.values()) { l.cars.length = 0; l.gone = null }
    this.list.length = 0
    this.hold.clear()
    for (const n of this.touched) this.app.get(n).length = 0
    this.touched.length = 0
    this.grid = null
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

  // A car: its way is `trail`, the lanes it has come along (two at most), the lane it is on (trail[k])
  // and those it will take, chosen as far ahead as it looks. s is where its front is on its lane.
  make(l, x, v, m, tint, alpha = 1) {
    const heavy = m === 'bus' || m === 'truck'
    const c = {
      id: ++this.nc, lane: l, trail: [l], k: 0, kk: heavy ? 1 : 0, prev: null, next: null, endLane: null, s: x, v, m, tint,
      L: MODELS[m].L, W: width(m), cx: MODELS[m].cx,
      a: heavy ? 0.8 : 1.3 + Math.random() * 0.4, vf: heavy ? 0.85 : 0.92 + Math.random() * 0.16,
      alpha, fadeIn: alpha < 1, dying: false, brake: false, stood: 0, odo: 0, dead: false, halt: Infinity, fr: Infinity,
      pool: [], nu: 0, holds: [], cons: [],
    }
    this.insert(l, c)
    this.extend(c)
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
    c.dead = true
    while (c.holds.length) this.drop(c, c.holds[0])
  }

  // the kind of a turn from lane l into lane nx: the speed it allows, and straight on (2), right (1) or left (0)
  turnOf(l, nx) {
    if (l.tn === nx) return l.tt
    const key = l.uid * 65536 + nx.uid
    let t = this.turns.get(key)
    if (!t) {
      const p = this.at(l, l.len, this.t3), q = this.at(nx, 0, this.t4)
      const cos = p.ta * q.ta + p.tb * q.tb, cross = p.ta * q.tb - p.tb * q.ta
      t = { tv: cos > 0.94 ? 99 : cos > 0.5 ? 11 : cos > -0.2 ? 7 : 4.5, turn: cos > 0.85 ? 2 : cross < 0 ? 1 : 0 }
      this.turns.set(key, t)
    }
    l.tn = nx; l.tt = t
    return t
  }

  // the way on at the end of lane l: weighted by road class and how straight the turn is
  pickNext(l, c) {
    const opts = this.out[l.node]
    const end = this.at(l, l.len, this.t3)
    const ta = end.ta, tb = end.tb
    const cont = l.e.lanes === 2 && opts.some(([e]) => e !== l.e && e.lanes === 2)
    const w = this.wbuf
    let tot = 0
    // a U-turn (onto the line that runs back beside this one) only where there is no other way on
    for (let u = 0; u < 2 && tot <= 0; u++) {
      w.length = 0
      for (const [e, dir] of opts) {
        let x = 0
        if (e !== l.e && !(c.m === 'bus' && (e.cls < 2 || e.cls > 6))) {
          const q = onLine(e, dir > 0 ? 0 : e.len, this.t4)
          const qa = dir > 0 ? q.ta : -q.ta, qb = dir > 0 ? q.tb : -q.tb
          const cos = ta * qa + tb * qb
          x = cos < -0.85 && !u ? 0 : e.w * (cos > 0.85 ? 1 : cos > 0.3 ? 0.55 : cos > -0.5 ? 0.35 : 0.06)
          // off a carriageway of two lanes that goes on: the right lane takes the ways off to the right,
          // the left lane those to the left
          if (cont && e.lanes === 1 && (ta * qb - tb * qa < 0) !== (l.li === 0)) x *= 0.01
        }
        w.push(x)
        tot += x
      }
    }
    if (tot <= 0) return null
    let r = Math.random() * tot, k = 0
    for (; k < w.length - 1; k++) { r -= w[k]; if (r <= 0 && w[k] > 0) break }
    while (w[k] <= 0) k = (k + 1) % w.length
    const [e, dir] = opts[k]
    let li = 0
    if (e.lanes === 2) {
      if (l.e.lanes === 2) li = l.li
      else {
        // onto a carriageway of two lanes: from the right into the right lane, from the left into the left
        const q = onLine(e, dir > 0 ? 0 : e.len, this.t4)
        const qa = dir > 0 ? q.ta : -q.ta, qb = dir > 0 ? q.tb : -q.tb
        li = ta * qa + tb * qb > 0.97 ? (Math.random() < 0.65 ? 0 : 1) : ta * qb - tb * qa < 0 ? 0 : 1
      }
    }
    return this.lane(e, dir, li)
  }

  // choose the way on as far ahead as the driver looks
  extend(c) {
    const T = c.trail
    let ahead = c.lane.len - c.s
    for (let j = c.k + 1; j < T.length; j++) ahead += T[j].len
    const need = Math.max(LOOK, c.v * c.v / 4 + 25)
    // (and always on to the way out of a roundabout)
    while ((ahead < need || T[T.length - 1].e.fl & ROUNDABOUT) && T.length - c.k < 12 && c.endLane !== T[T.length - 1]) {
      const nx = this.pickNext(T[T.length - 1], c)
      if (!nx) { c.endLane = T[T.length - 1]; break }
      T.push(nx)
      ahead += nx.len
    }
    c.next = T[c.k + 1] || null
  }

  // ------------------------------------------------------------ appearing
  // positions of all cars on a coarse grid, to keep a new car clear of every other
  room(l, x, m) {
    const G = 16
    if (!this.grid || this.t - this.gridT > 0.25) {
      this.grid = new Map()
      this.gridT = this.t
      for (const c of this.list) this.put(c)
    }
    const L = MODELS[m].L, W = width(m)
    const p = this.poseOn([l], 0, x - L / 2, L, this.t1)
    const gx = Math.floor(p.a / G), gy = Math.floor(p.b / G)
    for (let i = -1; i <= 1; i++) for (let j = -1; j <= 1; j++) {
      const a = this.grid.get((gx + i) * 100003 + gy + j)
      if (a) for (const o of a) if (Math.abs(o.h - p.h) < 4 && touch(o.a - p.a, o.b - p.b, p.ta, p.tb, L / 2 + 2, W / 2 + 0.3, o.ta, o.tb, o.L / 2 + 2, o.W / 2 + 0.3)) return false
    }
    return true
  }

  put(c) {
    const G = 16
    const p = this.pose(c, this.t2)
    const key = Math.floor(p.a / G) * 100003 + Math.floor(p.b / G)
    let a = this.grid.get(key)
    if (!a) this.grid.set(key, (a = []))
    a.push({ a: p.a, b: p.b, h: p.h, ta: p.ta, tb: p.tb, L: c.L, W: c.W })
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
      const [m, tint] = this.model(e)
      if (m === 'bus' && (e.fl & HIDDEN)) continue
      const L = MODELS[m].L
      // the whole car on its lane, and not in a junction
      if (x < L + 0.5 || (this.junc[l.from] && x - L < this.nodeR[l.from] + 2)) continue
      if (this.junc[l.node] && l.len - x < this.nodeR[l.node] + 4) continue
      if (e.ring) { let k = 0; for (const rl of e.ring.lanes) k += rl.cars.length; if (k + 1 >= e.ring.cap) continue }
      if (!seeding) {
        const { S, KH, XO, YO } = this.proj
        const q = this.at(l, x, this.tmp)
        if (this.inBox(S * (q.a - q.b) - XO, -S / 2 * (q.a + q.b) - KH * q.h - YO, this.screen)) continue
      }
      if (l.cars.some(o => o.s > x - L - 9 && o.s - o.L < x + 9)) continue
      if (!this.room(l, x, m)) continue
      const c = this.make(l, x, e.v * (0.5 + Math.random() * 0.4), m, tint, seeding ? 0 : 1)
      this.put(c)
      return true
    }
    return false
  }

  // a taxi or bus leaves its bay for the streets
  launch(bay, o) {
    if (!this.on || !this.region) return true
    const l = bay.lane
    const t = l.cars.length ? l.cars[l.cars.length - 1] : null
    if (t && t.s - t.L < o.x + 2) return false
    this.make(l, o.x, o.v, bay.cfg.model, bay.cfg.tint, Math.max(0.05, o.alpha))
    return true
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
    if (this.nmv > 40000) { for (const l of this.lanes.values()) l.mv = null; this.nmv = 0 }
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
    const rush = 1 - 0.3 * smooth(0.6, 1, load(this.min))
    this.plan(lightsOn)
    // front to back on every lane with cars, so a leader has moved before the car behind looks at it
    const st = ++this.stamp, occ = this.occ
    occ.length = 0
    for (const c of this.list) if (c.lane.st !== st) { c.lane.st = st; occ.push(c.lane) }
    for (const l of occ) {
      const a = l.cars
      for (let i = 0; i < a.length; i++) {
        const c = a[i]
        if (c.lane !== l) continue
        this.drive(c, i, dt, rush)
      }
    }
    // move cars across lane ends; drop those that left the region or ended
    for (let i = this.list.length - 1; i >= 0; i--) {
      const c = this.list[i]
      if (c.dying) { c.alpha -= dt * 1.2; if (c.alpha <= 0) { this.remove(c); continue } }
      else if (c.fadeIn) { c.alpha = Math.min(1, c.alpha + dt * 1.5); if (c.alpha >= 1) c.fadeIn = false }
      let guard = 4
      while (c.s > c.lane.len && guard-- > 0) {
        const nx = c.trail[c.k + 1]
        if (!nx) break
        const l = c.lane
        const j = l.cars.indexOf(c)
        if (j >= 0) l.cars.splice(j, 1)
        l.gone = c
        c.s -= l.len
        c.k++
        if (c.k > 2) { c.trail.shift(); c.k-- }
        c.lane = nx
        c.prev = l
        this.insert(nx, c)
        this.extend(c)
      }
      if (c.s > c.lane.len && !c.next) { this.remove(c); continue }
      if (!c.dying && (c.id + st) % 8 === 0) {
        const q = this.at(c.lane, clamp(c.s - c.L / 2, 0, c.lane.len), this.tmp)
        const x = S * (q.a - q.b) - XO, y = -S / 2 * (q.a + q.b) - KH * q.h - YO
        if (!this.inBox(x, y, box)) this.remove(c)
      }
    }
    this.release()
  }

  // ------------------------------------------------------------ junctions
  // Every car notes the junctions it comes up to within the distance it needs to stop; at each one,
  // the cars sort out who goes first.
  plan(lightsOn) {
    for (const n of this.touched) this.app.get(n).length = 0
    this.touched.length = 0
    for (const g of this.rings) {
      g.cnt = 0
      for (const l of g.lanes) for (const c of l.cars) g.cnt += 1 + c.kk
    }
    for (const H of this.hold.values()) for (const h of H) if (h.lo.e.ring && !h.li.e.ring && h.c.lane === h.li) h.lo.e.ring.cnt += 1 + h.c.kk
    for (const c of this.list) {
      this.extend(c)
      c.cons.length = 0
      c.fr = Math.min(this.free(c), c.halt)
      const T = c.trail
      const reach = Math.max(LOOK, c.v * c.v / 4 + 20)
      let d = c.lane.len - c.s, nu = 0
      for (let j = c.k; j + 1 < T.length && d < reach; j++) {
        const li = T[j], lo = T[j + 1], n = li.node
        let E = c.pool[nu]
        if (!E) E = c.pool[nu] = { c, n: 0, d: 0, li: null, lo: null, sd: 1, ext: -Infinity, uc: 0, stop: false, wait: false, blocked: false, held: false, mpred: null, prio: 0 }
        nu++
        if (E.li !== li || E.lo !== lo) {
          E.li = li; E.lo = lo
          if (this.junc[n]) { const en = this.ends(li, lo, c.kk); E.sd = en.stop; E.ext = en.ext } else { E.sd = 1; E.ext = -Infinity }
        }
        E.n = n; E.d = d
        E.stop = false; E.wait = false; E.blocked = false; E.held = false; E.forced = false; E.mpred = null
        E.uc = -d - KL[c.kk] / 2
        const sg = lightsOn && this.signal.get(n)
        if (sg) {
          const g = sg.group.get(li.e.id) ?? 0
          const t = (this.t + sg.off) % 64
          const green = g < 0 || (g === 0 ? t < 27 : t >= 32 && t < 59)
          const amber = g === 0 ? t >= 27 && t < 30 : t >= 59 && t < 62
          if (!green && !(amber && d - E.sd < c.v * c.v / 6 + 1) && d - E.sd > 0.1) E.stop = true
        }
        if (E.stop) break
        if (this.junc[n]) {
          let A = this.app.get(n)
          if (!A) this.app.set(n, (A = []))
          if (!A.length) this.touched.push(n)
          A.push(E)
        }
        d += lo.len
      }
      c.nu = nu
      // a junction so close beyond one the car is in that it could not stop between them: it goes
      // through both in one go
      for (let j = 1; j < nu; j++) {
        const E = c.pool[j]
        if (!this.junc[E.n] || E.stop) continue
        for (let i = 0; i < j; i++) {
          const P = c.pool[i]
          if (!this.junc[P.n] || !(P.d - P.sd < 0.1 || c.holds.includes(P.n))) continue
          if (E.d - E.sd - KL[c.kk] / 2 < P.d + P.ext + 0.5) { E.forced = true; break }
        }
      }
    }
    for (const n of this.touched) this.resolve(n)
    for (const c of this.list) this.chain(c)
  }

  // How far a car can go before it is up against a car ahead that stands or crawls (Infinity when
  // the car ahead moves on).
  free(c) {
    const l = c.lane, i = l.cars.indexOf(c)
    if (i > 0) { const o = l.cars[i - 1]; return o.v < 1.5 ? o.s - o.L - c.s - S0 : Infinity }
    const T = c.trail
    let d = l.len - c.s
    for (let j = c.k + 1; j < T.length && d < 60; j++) {
      const q = T[j].cars
      if (q.length) { const o = q[q.length - 1]; return o.v < 1.5 ? d + o.s - o.L - S0 : Infinity }
      d += T[j].len
    }
    return Infinity
  }

  prio(E) {
    if (E.li.bay) return -1000
    const e = E.li.e
    return (e.fl & ROUNDABOUT ? 1000 : 0) + e.rank * 100 + (12 - e.cls) * 4 + this.turnOf(E.li, E.lo).turn
  }

  committed(E) { return E.held || E.forced || E.d - E.sd <= E.c.v * E.c.v / (2 * BSAFE) + 1.5 }

  // Who goes first at junction n. A car may go on when no car whose way crosses its own holds the
  // junction (or that one will be clear of it before this one gets there), no car with the right of
  // way is about to come (gap acceptance), and there is room for it beyond; once it could no longer
  // stop with ease before its stop line, it takes the junction and holds it until it is clear of
  // every other way through it.
  resolve(n) {
    const A = this.app.get(n)
    const H0 = this.hold.get(n)
    for (const E of A) {
      E.prio = E.forced ? 1e6 : this.prio(E)
      E.held = !!H0 && H0.some(h => h.c === E.c)
    }
    if (A.length > 1) {
      this.merges(A)
      A.sort((x, y) => (y.held - x.held) || (y.prio - x.prio) || (x.d - y.d) || (x.c.id - y.c.id))
    }
    for (let i = 0; i < A.length; i++) {
      const E = A[i], c = E.c
      if (E.held) continue
      const H = this.hold.get(n)
      let blocked = E.wait
      E.why = blocked ? 'merge' : ''
      if (!blocked && H) for (const h of H) {
        if (h.c === c || h.li === E.li || h.lo === E.lo) continue
        const G = this.pair(E.li, E.lo, c.kk, h.li, h.lo, h.c.kk)
        if (!G) continue
        const uh = h.c.odo - h.odo0 - KL[h.c.kk] / 2
        if (uh > G.b1) continue
        if (h.c.fr < G.b1 - uh) { blocked = true; E.why = h.c; break }   // it cannot clear the way yet
        if ((G.b1 - uh) / Math.max(h.c.v, 1) > tclr(G.a0 - E.uc, c.v, c.a) - 0.5) { blocked = true; E.why = h.c; break }
      }
      if (!blocked) for (let j = 0; j < i; j++) {
        const O = A[j]
        if (O.held || O.blocked || O.c === c || O.li === E.li || O.lo === E.lo) continue
        const G = this.pair(E.li, E.lo, c.kk, O.li, O.lo, O.c.kk)
        if (!G || O.c.fr < G.b0 - O.uc) continue   // queued behind a car that stands: not coming yet
        if (tclr(G.b0 - O.uc, O.c.v, O.c.a) < tclr(G.a1 - E.uc, c.v, c.a) + 1.5) { blocked = true; E.why = O.c; break }
      }
      if (!blocked) {
        // no room beyond the junction: wait outside it
        // (not within a roundabout: the cars on the ring move up together)
        const q = E.lo.cars, t = q.length && !(E.li.e.fl & E.lo.e.fl & ROUNDABOUT) ? q[q.length - 1] : null
        if (t && t !== c && t.s - t.L < Math.max(E.ext, 0) + c.L / 2 + 1.5 && t.v < 2) { blocked = true; E.why = 'room' }
        // into a roundabout only with room on the way out of it, or it locks up
        else if (E.lo.e.ring && !E.li.e.ring) {
          const g = E.lo.e.ring
          if (g.cnt + 1 + c.kk > g.cap && !(E.held || E.forced || E.d - E.sd < Math.max(0.1, c.v * c.v / 12))) { blocked = true; E.why = 'ring' }
          const T = c.trail
          let j = T.indexOf(E.lo, c.k)
          while (j >= 0 && j < T.length && T[j].e.fl & ROUNDABOUT) j++
          const X = j >= 0 && j < T.length ? T[j] : null, q2 = X && X.cars
          const t2 = q2 && q2.length ? q2[q2.length - 1] : null
          if (t2 && t2.s - t2.L < c.L + 3 && t2.v < 2) { blocked = true; E.why = 'exit' }
          if (!blocked && this.committed(E)) g.cnt += 1 + c.kk
        }
      }
      if (E.d - E.sd < 0.1) blocked = false        // past its stop line already: go on
      E.blocked = blocked
      if (!blocked && this.committed(E)) this.take(n, E)
    }
    // Among the cars that hold the junction, the one that took it later keeps out of the way of each
    // earlier one until that is through, when it would otherwise get there first (estimates of time
    // are rough; this makes sure).
    const H = this.hold.get(n)
    if (H && H.length > 1) for (let j = 1; j < H.length; j++) {
      const Y = H[j], cy = Y.c
      const uy = cy.odo - Y.odo0 - KL[cy.kk] / 2
      for (let i = 0; i < j; i++) {
        const X = H[i], cx = X.c
        if (cx === cy || X.li === Y.li || X.lo === Y.lo) continue
        const G = this.pair(Y.li, Y.lo, cy.kk, X.li, X.lo, cx.kk)
        if (!G || uy > G.a0 - 0.3) continue
        const ux = cx.odo - X.odo0 - KL[cx.kk] / 2
        if (ux > G.b1) continue
        if (tclr(G.a0 - uy, cy.v, cy.a) > (G.b1 - ux) / Math.max(cx.v, 1) + 0.3) continue
        cy.cons.push(G.a0 - 0.3 - uy)
      }
    }
  }

  // Lanes that merge: the cars bound for the same lane go in turn, the nearest to the junction first;
  // a car from the minor road lets one on the major road go first unless it is already committed or
  // the other can follow it comfortably.
  merges(A) {
    A.sort((x, y) => (x.lo.uid - y.lo.uid) || (x.d - y.d))
    for (let i = 0; i < A.length;) {
      let j = i + 1
      let mixed = false
      while (j < A.length && A[j].lo === A[i].lo) { if (A[j].li !== A[i].li) mixed = true; j++ }
      if (mixed) {
        // a car that holds the junction, or must go through it, goes before the others (they would
        // have to wait for it anyway)
        const rk = E => E.d - E.sd < 0.1 ? 0 : E.held ? 1 : E.forced ? 2 : 3
        const G = A.slice(i, j).sort((x, y) => (rk(x) - rk(y)) || (x.d - y.d))
        for (let pass = 0; pass < 2; pass++) for (let k = 0; k + 1 < G.length; k++) {
          const P = G[k], Q = G[k + 1]
          if (rk(Q) < 3) continue
          if (P.li === Q.li || Q.prio <= P.prio || this.committed(P)) continue
          const gap = Q.d - P.d - P.c.L, dv = Q.c.v - P.c.v
          if (gap > S0 + Q.c.v * 0.8 && (dv <= 0 || dv * dv / (2 * Math.max(gap - S0, 0.5)) < BSAFE)) continue
          G[k] = Q; G[k + 1] = P
        }
        for (let k = 1; k < G.length; k++) {
          G[k].mpred = G[k - 1]
          if (G[k - 1].d > G[k].d && rk(G[k])) G[k].wait = true
        }
      }
      i = j
    }
  }

  // the lanes into and out of node n
  lanesAt(n) {
    let s = this.lanesN.get(n)
    if (!s) {
      const ins = [], outs = []
      for (const e of this.inc[n]) {
        const ow = e.fl & ONEWAY, rev = e.fl & REVERSE
        for (const dir of [1, -1]) {
          if (dir > 0 ? ow && rev : ow && !rev) continue
          for (let li = 0; li < e.lanes; li++) {
            const l = this.lane(e, dir, li)
            if (l.node === n) ins.push(l)
            if (l.from === n) outs.push(l)
          }
        }
      }
      for (const b of this.bays || []) if (b.lane.node === n) ins.push(b.lane)
      s = { ins, outs }
      this.lanesN.set(n, s)
    }
    return s
  }

  // Where the body of a vehicle of size class k (0 a car, 1 a bus or lorry) passes through the
  // junction at the end of lane l into lane nx, as it is drawn: a rectangle for every ST metres of
  // its centre, from r + 4 before the node to r + 4 beyond.
  // A way through a junction: lane in, lane out and size, with what is worked out about it (its
  // sweep, where it meets every other way, its stop line), kept on the lane in.
  mv(l, nx, k) {
    let M = l.mv
    if (!M) M = l.mv = new Map()
    const key = nx.uid * 2 + k
    let m = M.get(key)
    if (!m) { m = { id: this.nmv++, l, nx, k, sw: null, pairs: new Map(), ends: null }; M.set(key, m) }
    return m
  }

  sweep(l, nx, k) {
    const mv = this.mv(l, nx, k)
    let s = mv.sw
    if (!s) {
      const seq = this.pair2
      seq[0] = l; seq[1] = nx
      const U = this.nodeR[l.node] + 4 + KL[k] / 2, n = Math.floor(2 * U / ST) + 1
      const xs = new Float64Array(n), ys = new Float64Array(n), ta = new Float32Array(n), tb = new Float32Array(n)
      let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity
      for (let i = 0; i < n; i++) {
        const q = this.poseOn(seq, 0, l.len - U + i * ST, KL[k], this.u3)
        xs[i] = q.a; ys[i] = q.b; ta[i] = q.ta; tb[i] = q.tb
        if (q.a < x0) x0 = q.a; if (q.a > x1) x1 = q.a; if (q.b < y0) y0 = q.b; if (q.b > y1) y1 = q.b
      }
      s = { xs, ys, ta, tb, n, U, x0, y0, x1, y1 }
      mv.sw = s
    }
    return s
  }

  // Where two ways through a junction meet: the stretch of each (centre of body, metres along the
  // way from the node) where the bodies would touch, and for every place of the one the furthest
  // the other may come up behind it (limA: A behind B; limB: B behind A); null if they never touch.
  pair(la, lb, ka, lc, ld, kb) {
    const MA = this.mv(la, lb, ka), MB = this.mv(lc, ld, kb)
    let G = MA.pairs.get(MB.id)
    if (G === undefined) {
      const A = this.sweep(la, lb, ka), B = this.sweep(lc, ld, kb)
      // a little room to spare all round, and the positions between samples
      const ahl = KL[ka] / 2 + 0.15, ahw = KW[ka] / 2 + 0.02, bhl = KL[kb] / 2 + 0.15, bhw = KW[kb] / 2 + 0.02
      const reach = ahl + bhl
      G = null
      if (!(A.x0 > B.x1 + reach || B.x0 > A.x1 + reach || A.y0 > B.y1 + reach || B.y0 > A.y1 + reach)) {
        let a0 = Infinity, a1 = -Infinity, b0 = Infinity, b1 = -Infinity
        const limA = new Float32Array(B.n).fill(Infinity), limB = new Float32Array(A.n).fill(Infinity)
        for (let i = 0; i < A.n; i++) {
          const x = A.xs[i], y = A.ys[i]
          if (x < B.x0 - reach || x > B.x1 + reach || y < B.y0 - reach || y > B.y1 + reach) continue
          const u = -A.U + i * ST
          for (let j = 0; j < B.n; j++) {
            const dx = B.xs[j] - x, dy = B.ys[j] - y
            if (dx > reach || dx < -reach || dy > reach || dy < -reach) continue
            if (!touch(dx, dy, A.ta[i], A.tb[i], ahl, ahw, B.ta[j], B.tb[j], bhl, bhw)) continue
            const w = -B.U + j * ST
            if (u < a0) a0 = u; if (u > a1) a1 = u; if (w < b0) b0 = w; if (w > b1) b1 = w
            if (u < limA[j]) limA[j] = u
            if (w < limB[i]) limB[i] = w
          }
        }
        if (a0 !== Infinity) G = { a0: a0 - ST, a1: a1 + ST, b0: b0 - ST, b1: b1 + ST, limA, limB, UA: A.U, UB: B.U }
      }
      MA.pairs.set(MB.id, G)
      if (!MB.pairs.has(MA.id)) MB.pairs.set(MA.id, G && { a0: G.b0, a1: G.b1, b0: G.a0, b1: G.a1, limA: G.limB, limB: G.limA, UA: G.UB, UB: G.UA })
    }
    return G
  }

  // A car (way li -> lo at a node D metres ahead of its front) behind or beside car o (way oli -> olo
  // at the same node, the centre of its body uo metres past it): how far the car may move before its body would
  // touch the other's where that one is now; it is passed to `ob` as a car ahead.
  // An obstacle ahead for the car being driven (intelligent driver model, the strongest braking of
  // all): `gap` the free distance, `vl` its speed, `hard` how far the front may move at most.
  ob(gap, vl, hard) {
    if (gap < this.dg) this.dg = gap
    if (hard < this.dh) this.dh = hard
    const v = this.dv
    const s = S0 + Math.max(0, v * this.dTg + v * (v - vl) / this.droot)
    const x = gap > 0.05 ? (s / gap) ** 2 : 100
    if (x > this.di) this.di = x
  }

  limit(c, D, li, lo, o, oli, olo, uo) {
    if (!lo || !oli) return
    const G = this.pair(li, lo, c.kk, oli, olo, o.kk)
    if (!G || uo > G.UB) return
    let j = Math.floor((uo + G.UB) / ST)
    if (j < 0) return
    const lim = Math.min(G.limA[Math.min(j, G.limA.length - 1)], G.limA[Math.min(j + 1, G.limA.length - 1)])
    if (lim === Infinity) return
    const g = lim - ST + D + KL[c.kk] / 2
    this.ob(g, o.v, g)
  }

  // A way through a junction: where a vehicle on it stops to wait (its front, metres before the node:
  // clear of every other way through), and where it is clear of all of them again (its centre,
  // metres beyond the node).
  ends(l, nx, k) {
    const mv = this.mv(l, nx, k)
    let r = mv.ends
    if (!r) {
      const { ins, outs } = this.lanesAt(l.node)
      let ent = Infinity, ext = -Infinity
      for (const lj of ins) {
        if (lj === l) continue
        for (const lp of outs) {
          if (lp.e === lj.e) continue
          for (let kb = 0; kb < 2; kb++) {
            const G = this.pair(l, nx, k, lj, lp, kb)
            if (!G) continue
            if (G.a0 < ent) ent = G.a0
            if (lp !== nx && G.a1 > ext) ext = G.a1
          }
        }
      }
      r = { stop: ent === Infinity ? 1 : Math.max(1, -(ent + KL[k] / 2) + 0.3), ext }
      mv.ends = r
    }
    return r
  }

  take(n, E) {
    let H = this.hold.get(n)
    if (!H) this.hold.set(n, (H = []))
    H.push({ c: E.c, n, li: E.li, lo: E.lo, ext: E.ext, odo0: E.c.odo + E.d })
    E.c.holds.push(n)
    E.held = true
  }

  drop(c, n) {
    const H = this.hold.get(n)
    if (H) {
      const i = H.findIndex(h => h.c === c)
      if (i >= 0) H.splice(i, 1)
      if (!H.length) this.hold.delete(n)
    }
    const k = c.holds.indexOf(n)
    if (k >= 0) c.holds.splice(k, 1)
  }

  // a car gives up a junction once it is clear of every other way through it
  release() {
    for (const [n, H] of this.hold) {
      for (let i = H.length - 1; i >= 0; i--) {
        const h = H[i], c = h.c
        if (c.dead || c.odo - h.odo0 - KL[c.kk] / 2 > h.ext) {
          H.splice(i, 1)
          const k = c.holds.indexOf(n)
          if (k >= 0) c.holds.splice(k, 1)
        }
      }
      if (!H.length) this.hold.delete(n)
    }
  }

  // A car that must stop before a junction waits before every one in front of it that it could not
  // be clear of while it waits: no one stops inside a junction.
  chain(c) {
    const U = c.pool
    let j = 0
    while (j < c.nu && !(U[j].stop || U[j].blocked || U[j].wait)) j++
    c.halt = Infinity
    for (let i = 0; i < j && i < c.nu; i++) {
      const P = U[i].mpred
      if (P && (P.c.v < 1.5 || P.c.halt < 2)) c.halt = Math.min(c.halt, Math.max(0, U[i].d - P.d - P.c.L - S0 + Math.min(P.c.halt, P.c.fr)))
    }
    if (j >= c.nu) return
    const sl = U[j].d - U[j].sd
    // no claim on a junction beyond one it has to wait at
    for (let i = j + 1; i < c.nu; i++) if (U[i].d - U[i].sd >= 0.1 && c.holds.includes(U[i].n)) this.drop(c, U[i].n)
    let k = j
    for (let i = j - 1; i >= 0; i--) {
      const P = U[i]
      if (sl - KL[c.kk] / 2 >= P.d + P.ext + 0.5 || P.d - P.sd < 0.1) break
      P.blocked = true
      k = i
      if (c.holds.includes(P.n)) this.drop(c, P.n)
    }
    c.halt = Math.min(c.halt, Math.max(0, U[k].d - U[k].sd - 0.4))
  }

  drive(c, i, dt, rush) {
    const l = c.lane, e = l.e, T = c.trail
    // free speed: the road's, slower in rush hour on busy streets in town
    let v0 = e.v * c.vf
    if (e.fl & URBAN && e.rank >= 1 && e.cls >= 2 && e.cls <= 4) v0 *= rush
    // bends ahead on this lane, and the turns at the nodes ahead
    const ahead = c.v * c.v / 4 + 15
    const left = l.len - c.s
    {
      // the vertices from the rear of the car to `ahead` past its front (e.s rises along the edge)
      const es = e.s, from = l.dir > 0 ? c.s - c.L : l.len - c.s - ahead, to = l.dir > 0 ? c.s + ahead : l.len - c.s + c.L
      let lo = 1, hi = e.m - 1
      while (lo < hi) { const mid = (lo + hi) >> 1; if (es[mid] < from) lo = mid + 1; else hi = mid }
      for (let k = lo; k < e.m - 1 && es[k] <= to; k++) {
        const d = (l.dir > 0 ? es[k] : l.len - es[k]) - c.s
        v0 = Math.min(v0, Math.sqrt(e.vmax[k] ** 2 + 4 * Math.max(0, d)))
      }
    }
    let dn = left
    for (let j = c.k; j + 1 < T.length && dn < ahead; j++) {
      v0 = Math.min(v0, Math.sqrt(this.turnOf(T[j], T[j + 1]).tv ** 2 + 4 * Math.max(0, dn)))
      dn += T[j + 1].len
    }
    v0 = Math.max(v0, 2)
    // what is ahead (intelligent driver model, the strongest braking of all): `gap` the free distance,
    // `vl` its speed, `hard` how far the front may move at most
    this.dv = c.v; this.dTg = e.cls <= 1 ? 1.1 : 1.3; this.droot = 2 * Math.sqrt(c.a * 2.5)
    this.di = 0; this.dh = Infinity; this.dg = Infinity
    if (i > 0) { const o = l.cars[i - 1]; const g = o.s - o.L - c.s; this.ob(g, o.v, g - 0.05) }
    else {
      // the car that just left this lane, while its tail is still about
      const g0 = l.gone
      if (g0 && !g0.dead && g0.prev === l) {
        const g = left + g0.s - g0.L
        if (g < 40) { this.ob(g, g0.v, g - 0.05); this.limit(c, left, l, c.next, g0, l, g0.lane, g0.s - KL[g0.kk] / 2) }
      }
      // the last car on the lanes ahead
      let D = left
      for (let j = c.k + 1; j < T.length && D < ahead + 30; j++) {
        const rl = T[j]
        if (rl.cars.length) {
          const o = rl.cars[rl.cars.length - 1], g = D + o.s - o.L
          this.ob(g, o.v, g - 0.05)
          if (o.prev && o.s - o.L < 12) this.limit(c, D, T[j - 1], rl, o, o.prev, rl, o.s - KL[o.kk] / 2)
          break
        }
        const g1 = rl.gone
        if (g1 && !g1.dead && g1.prev === rl) {
          const g = D + rl.len + g1.s - g1.L
          this.ob(g, g1.v, g - 0.05)
          this.limit(c, D + rl.len, rl, T[j + 1], g1, rl, g1.lane, g1.s - KL[g1.kk] / 2)
        }
        D += rl.len
      }
    }
    // junctions ahead: a stop line (red, the way not clear, its turn to merge not yet come), or the
    // car it merges behind
    for (let j = 0; j < c.nu; j++) {
      const E = c.pool[j]
      if ((E.stop || E.blocked || E.wait) && E.d - E.sd > 0.1) { const g = Math.max(0, E.d - E.sd - 0.4); this.ob(g + S0, 0, g); break }
      if (E.mpred && E.mpred.d < E.d) {
        // behind the one it merges after (up to its stop line it is clear of it anyway)
        const P = E.mpred, g = Math.max(E.d - P.d - P.c.L, E.d - E.sd - 0.4)
        this.ob(g, P.c.v, g - 0.05)
        this.limit(c, E.d, E.li, E.lo, P.c, P.li, P.lo, -P.d - KL[P.c.kk] / 2)
      }
    }
    for (const g of c.cons) this.ob(g + S0, 0, g)       // out of the way of a car that holds a junction first
    if (!c.next && left < 14) c.dying = true      // the road ends: the canton border, or a dead end
    const inter = this.di, hmin = this.dh
    let acc = clamp(c.a * (1 - (c.v / v0) ** 4 - inter), -9, c.a)
    c.brake = acc < -0.6 && c.v > 0.5 || c.v < 0.3 && this.dg < 12
    c.v = Math.max(0, c.v + acc * dt)
    let adv = c.v * dt
    if (adv > hmin) { adv = Math.max(0, hmin); c.v = Math.min(c.v, adv / dt) }
    // no gridlock: a car that has stood for a minute and a half leaves the scene
    c.stood = c.v < 0.3 ? c.stood + dt : 0
    if (c.stood > 90 && !c.dying) c.dying = true
    c.s += adv
    c.odo += adv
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
    const p = this.tmp
    const fz = this.fadeZ
    for (const c of this.list) {
      this.pose(c, p)
      const X = S * (p.a - p.b) - XO, Y = -S / 2 * (p.a + p.b) - KH * p.h - YO
      if (X < x0 || X > x1 || Y < y0 || Y > y1) continue
      const pl = p.l, px = p.x
      const e = pl.e
      let al = c.alpha * fz
      if (e.fl & HIDDEN) al *= 1 - smooth(0, 10, Math.min(px, pl.len - px))
      if (!c.next) al *= smooth(0, 14, c.lane.len - c.s)
      if (al < 0.02) continue
      const th = Math.atan2(p.tb, p.ta)
      const k = ((Math.round(th / (Math.PI * 2) * HEADINGS) % HEADINGS) + HEADINGS) % HEADINGS
      const cell = atlas.cells[c.m]
      const ex = pl.dir > 0 ? px : pl.len - px                   // the centre, along its edge
      items.push({ m: c.m, k, x: X, y: Y, z: 0.5 * p.h - 0.6124 * (p.a + p.b), al, mode: 3 + 4 * c.tint + (c.brake ? 512 : 0), row: this.row0,
        sA: e.coff + ex + pl.dir * (cell.x0 - c.cx), sB: pl.dir * (cell.x1 - cell.x0) })
    }
    for (const b of this.bays) b.items(v, atlas, items, x0, x1, y0, y1)
  }
}

// the tightest bend at each vertex of a line: the speed it allows (lateral 2.5 m/s2)
// a lorry or bus on a narrow road with traffic both ways keeps to the edge, so that it and a car
// coming the other way can pass
function hoff(l) { return l.e.lanes === 1 && !(l.e.fl & ONEWAY) && l.off > 0 && l.off < 1.4 ? 1.4 : l.off }

function bends(e) {
  const vmax = new Float32Array(e.m).fill(99)
  for (let i = 1; i < e.m - 1; i++) {
    const ax = e.p[3 * i] - e.p[3 * i - 3], ay = e.p[3 * i + 1] - e.p[3 * i - 2]
    const bx = e.p[3 * i + 3] - e.p[3 * i], by = e.p[3 * i + 4] - e.p[3 * i + 1]
    const la = Math.hypot(ax, ay), lb = Math.hypot(bx, by)
    const th = Math.acos(clamp((ax * bx + ay * by) / (la * lb + 1e-9), -1, 1))
    if (th < 0.05) continue
    const r = Math.min(la, lb) / (2 * Math.tan(th / 2))
    vmax[i] = Math.max(4, Math.sqrt(2.5 * r))
  }
  return vmax
}

// time to cover `dist` from speed v at acceleration a
function tclr(dist, v, a) { return dist <= 0 ? 0 : (Math.sqrt(v * v + 2 * a * dist) - v) / a }

// the width of a vehicle, from its model
const WIDTHS = {}
function width(m) {
  if (WIDTHS[m] === undefined) {
    let y0 = 0, y1 = 0
    for (const b of MODELS[m].boxes || []) if (b.y) { y0 = Math.min(y0, b.y[0]); y1 = Math.max(y1, b.y[1]) }
    WIDTHS[m] = y1 - y0 || 1.85
  }
  return WIDTHS[m]
}

// Do two rectangles touch? (dx, dy) from the centre of the first to that of the second; unit
// headings, half lengths and half widths.
function touch(dx, dy, ata, atb, ahl, ahw, bta, btb, bhl, bhw) {
  const c = Math.abs(ata * bta + atb * btb), sn = Math.abs(ata * btb - atb * bta)
  if (Math.abs(dx * ata + dy * atb) > ahl + bhl * c + bhw * sn) return false
  if (Math.abs(dy * ata - dx * atb) > ahw + bhl * sn + bhw * c) return false
  if (Math.abs(dx * bta + dy * btb) > bhl + ahl * c + ahw * sn) return false
  if (Math.abs(dy * bta - dx * btb) > bhw + ahl * sn + ahw * c) return false
  return true
}

// ---------------------------------------------------------------- bays
// A queue along a hand-drawn line: vehicles wait nose to tail with the front one at `head`; it
// leaves as a car of the streets along the rest of the line, a lane of its own that ends at node
// `node`, where it gives way to the traffic.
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
  constructor(g, cars, lane) {
    this.g = g
    this.cars = cars
    this.lane = lane
    this.cfg = BAY[g.kind]
    this.L = MODELS[this.cfg.model].L
    this.cap = Math.floor(g.head / g.gap) + 1
    this.q = []                         // front first: { x, v, alpha, wait }
    this.reset(cars.min, true)
  }

  want(min) { return Math.min(this.cap, this.cfg.want[Math.floor(min / 60) % 24]) }

  reset(min) {
    const n = this.want(min)
    this.q = Array.from({ length: n }, (_, i) => ({ x: this.g.head - i * this.g.gap, v: 0, alpha: 1, wait: 30 * Math.random() }))
  }

  update(dt) {
    const g = this.g, cfg = this.cfg, min = this.cars.min
    const hr = Math.floor(min / 60) % 24
    const q = this.q
    // the front vehicle leaves now and then; more often when the rank is fuller than the hour wants
    const f = q[0]
    if (f && f.x > g.head - 1 && f.wait > 12) {
      const rate = cfg.leave[hr] / 60 * (q.length > this.want(min) ? 2 : 1)
      if (Math.random() < rate * dt && this.cars.launch(this, f)) q.shift()
    }
    // another one arrives at the back when there is room and the hour wants more
    if (q.length < this.want(min) && Math.random() < dt / 20) {
      const slot = g.head - q.length * g.gap
      const last = q[q.length - 1]
      const x = Math.max(0, slot - 10)
      if (!last || last.x - this.L - 2 > x) q.push({ x, v: 2, alpha: 0, wait: 0 })
    }
    for (let i = 0; i < q.length; i++) {
      const o = q[i]
      o.wait += dt
      o.alpha = Math.min(1, o.alpha + dt * 1.2)
      const lead = i > 0 ? q[i - 1] : null
      let target = g.head - i * g.gap
      if (lead) target = Math.min(target, lead.x - this.L - 1.2)
      const want = clamp((target - o.x) * 0.8, 0, cfg.creep)
      o.v += clamp(want - o.v, -3 * dt, 1.5 * dt)
      o.x = Math.min(o.x + o.v * dt, Math.max(o.x, target))
      if (o.v > 0.3) o.wait = 0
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
      items.push({ m: this.cfg.model, k, x, y, z: 0.5 * p.h - 0.6124 * (p.a + p.b), al: o.alpha * this.cars.fadeZ, mode: 3 + 4 * this.cfg.tint + (o.v > 0.2 ? 512 : 0),
        row: this.cars.row0, sA: g.coff + xc + cell.x0, sB: cell.x1 - cell.x0 })
    }
  }
}
