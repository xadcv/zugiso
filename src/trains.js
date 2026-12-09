// Trains on the tracks. Routes come from public/data/rails.json (pipeline/rails.py): border to
// border lines drawn from the survey, with heights, tunnel stretches and platform stops named
// after the SBB stations they serve.
//
// Trains follow a timetable. src/timetable.js holds one entry for every train that passes Zug on a
// typical weekday (SBB departure boards, see pipeline/timetable.py). Each entry becomes a trip that
// enters the canton at a border early enough to reach Zug at the minute on the board, calls at the
// stations of its line, and leaves at the far border. S1, S2, S5, S24 and S26 turn at their end
// station and run back. Freight runs on top of it at random. The page clock sets the time of day;
// when the clock jumps (the slider, "Now") the trains in flight at the new time are rebuilt, and
// while it plays through a whole day the trips repeat at a faster rate instead. No train runs from
// 00:00 until 05:00.
//
// Rendering lives in light.js (a sprite pass that shares the grade of the map); this file
// only decides where every car is and which sprite shows it.

import { MODELS, HEADINGS } from './trainart.js'
import { TRIPS } from './timetable.js'

const QUIET_END = 300           // 05:00: no trains in the minutes before
const GAP = 0.35                // between cars (m)
const FLIGHT = 2700             // longest a trip stays in the canton (s): the S1 loop takes about half an hour
const STEP = 0.5                // seconds per step when a trip is wound forward
const FAST = 10                 // trips per hour of the timetable, times this, while the clock runs through the day

export const quiet = min => min < QUIET_END

const car = (m, flip = false) => ({ m, len: MODELS[m].L, cx: MODELS[m].cx, flip })
const rep = (m, n) => Array.from({ length: n }, () => car(m))

// SBB rolling stock seen around Zug: RABe 511 double-deck and FLIRT S-Bahn units, IC2000-style
// double-deck sets behind a Re 460, and freight behind an Re 6/6.
const FLEET = {
  'RABe 511 (4)': { v: 33.3, acc: 0.9, dec: 1.0, dwell: [22, 34], cars: () => [car('kEnd'), car('kMid'), car('kMid'), car('kEnd', true)] },
  'RABe 511 (6)': { v: 33.3, acc: 0.85, dec: 1.0, dwell: [26, 38], cars: () => [car('kEnd'), ...rep('kMid', 4), car('kEnd', true)] },
  FLIRT: { v: 30.5, acc: 1.0, dec: 1.1, dwell: [20, 30], cars: () => [car('fEnd'), car('fMid'), car('fMid'), car('fEnd', true)] },
  IC: { v: 38.9, acc: 0.7, dec: 0.9, dwell: [38, 55], cars: () => [car('loco'), ...rep('dd', 5), car('ddCab', true)] },
  'IC (8)': { v: 38.9, acc: 0.65, dec: 0.9, dwell: [40, 58], cars: () => [car('loco'), ...rep('dd', 7), car('ddCab', true)] },
  Cargo: {
    v: 22.2, acc: 0.35, dec: 0.5, dwell: [0, 0],
    cars: () => {
      const n = 11 + Math.floor(Math.random() * 6)
      const kinds = ['wCont', 'wTank', 'wBox']
      const k = kinds[Math.floor(Math.random() * 3)]
      return [car('loco'), ...Array.from({ length: n }, () => car(Math.random() < 0.75 ? k : kinds[Math.floor(Math.random() * 3)]))]
    },
  },
}
for (const [id, f] of Object.entries(FLEET)) f.id = id

// How each kind of train in the timetable runs. `role` names a track of the network (see
// Trains.roles), `d` the way along it, `calls` the stations it stops at (null: all of them), `ref`
// the station the board time belongs to. A train with `turn` stops at that station, waits `hold`
// seconds and runs back the way it came.
const STOCK = { s: [['FLIRT', 1]], rabe: [['RABe 511 (4)', 3], ['RABe 511 (6)', 1]], ir: [['RABe 511 (6)', 3], ['IC', 1]], ic: [['IC', 3], ['IC (8)', 1]], ec: [['IC (8)', 1]] }
const SERVICES = {
  'S1/N': { role: 'east', d: 1, calls: null, ref: 'Zug', stock: STOCK.s, turn: { at: 'Baar', hold: [100, 150] } },
  'S2/N': { role: 'south', d: 1, calls: null, ref: 'Zug', stock: STOCK.s, turn: { at: 'Baar Lindenpark', hold: [90, 140] } },
  'S5/NW': { role: 'nw', d: 1, calls: ['Steinhausen', 'Steinhausen Rigiblick', 'Zug'], ref: 'Zug', stock: STOCK.rabe, turn: { at: 'Zug', hold: [60, 90] } },
  'S24/N': { role: 'west', d: 1, calls: ['Baar', 'Zug'], ref: 'Zug', stock: STOCK.rabe, turn: { at: 'Zug', hold: [60, 90] } },
  'S26/R': { role: 's26in', d: 1, calls: ['Rotkreuz'], ref: 'Rotkreuz', stock: STOCK.s, turn: { at: 'Rotkreuz', hold: [90, 140] } },
  'IR75/N': { role: 'east', d: 1, calls: ['Rotkreuz', 'Zug', 'Baar'], ref: 'Zug', stock: STOCK.ir },
  'IR75/W': { role: 'west', d: 1, calls: ['Baar', 'Zug', 'Rotkreuz'], ref: 'Zug', stock: STOCK.ir },
  'IR70/N': { role: 'east', d: 1, calls: ['Zug'], ref: 'Zug', stock: STOCK.ic },
  'IR70/W': { role: 'west', d: 1, calls: ['Zug'], ref: 'Zug', stock: STOCK.ic },
  'IRx/N': { role: 'east', d: 1, calls: ['Rotkreuz', 'Cham', 'Zug', 'Baar'], ref: 'Zug', stock: STOCK.ir },
  'IRx/W': { role: 'west', d: 1, calls: ['Baar', 'Zug', 'Rotkreuz'], ref: 'Zug', stock: STOCK.ir },
  'IC2/N': { role: 'south', d: 1, calls: ['Zug'], ref: 'Zug', stock: STOCK.ic },
  'IC2/S': { role: 'south', d: -1, calls: ['Zug'], ref: 'Zug', stock: STOCK.ic },
  'IR46/N': { role: 'south', d: 1, calls: ['Zug'], ref: 'Zug', stock: STOCK.ic },
  'IR46/S': { role: 'south', d: -1, calls: ['Zug'], ref: 'Zug', stock: STOCK.ic },
  'EC/N': { role: 'south', d: 1, calls: ['Zug'], ref: 'Zug', stock: STOCK.ec },
  'EC/S': { role: 'south', d: -1, calls: ['Zug'], ref: 'Zug', stock: STOCK.ec },
}

// Freight, trains per hour for the whole canton by hour of the day, and where it runs.
const CARGO = [0, 0, 0, 0, 0, 2, 2.5, 3, 3, 3.5, 3.5, 3.5, 3, 3, 3.5, 3.5, 3.5, 3, 3, 2.5, 2, 2, 1.5, 1]
const CARGO_ROUTES = [['east', 0.2], ['west', 0.2], ['south', 0.2], ['s26in', 0.2], ['s26out', 0.2]]

const clamp = (v, a, b) => Math.min(b, Math.max(a, v))
const smooth = (a, b, x) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t) }
const rnd = (a, b) => a + Math.random() * (b - a)
const mean = ([a, b]) => (a + b) / 2
const pick = list => {
  let x = Math.random() * list.reduce((a, e) => a + e[1], 0)
  for (const e of list) { x -= e[1]; if (x <= 0) return e[0] }
  return list[0][0]
}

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
    this.min = null                      // minute of the day, with seconds as fractions
    this.open = false
    this.fade = 0
    this.fast = false                    // the clock is running through the day
    this.jumped = 0
    this.pending = []                    // trips that found the border occupied
    this.cursor = 0
    this.cargoNext = 0
    this.sorted = []
    this.tmp = { a: 0, b: 0, h: 0 }
    this.t2 = { a: 0, b: 0, h: 0 }
    this.since = 0
    this.roles = this.findRoles()
    this.twin = routes.map((r, i) => r.dir ? routes.findIndex((o, j) => j !== i && o.dir && Math.abs(o.len - r.len) < 10 && Math.hypot(o.a[0] - r.a[r.n - 1], o.b[0] - r.b[r.n - 1]) < 30) : -1)
    this.sched = this.schedule()
  }

  // Which route plays which part. The two trunk routes between Rotkreuz and Baar are one track
  // each way (same line, opposite order): `east` runs Rotkreuz to Baar, `west` back.
  findRoles() {
    const R = this.routes, at = (r, n) => r.stops.find(s => s[2] === n)
    const role = {}
    R.forEach((r, i) => {
      const rk = at(r, 'Rotkreuz'), br = at(r, 'Baar'), cham = at(r, 'Cham')
      if (r.dir) { (role.s26 = role.s26 || []).push([i, rk[0]]); return }
      if (at(r, 'Walchwil')) role.south = i
      else if (at(r, 'Steinhausen')) role.nw = i
      else if (rk && br && cham) role[rk[0] < br[0] ? 'east' : 'west'] = i
    })
    if (role.s26) {
      role.s26.sort((a, b) => a[1] - b[1])
      role.s26in = role.s26[0][0]; role.s26out = role.s26[role.s26.length - 1][0]
    }
    return role
  }

  // Seconds a train needs from the border to the platform of the station its board time belongs to.
  lead(ri, sv, f) {
    const r = this.routes[ri], ref = r.stops.find(s => s[2] === sv.ref)
    if (!ref) return null
    const hold = sv.turn && sv.turn.at === sv.ref ? mean(sv.turn.hold) : mean(f.dwell)
    let t = Math.abs(ref[0] - (sv.d > 0 ? 0 : r.len)) / f.v + f.v / (1.6 * f.dec)
    for (const s of r.stops) {
      if ((sv.calls && !sv.calls.includes(s[2])) || sv.d * (s[0] - ref[0]) >= 0) continue
      t += f.v / (2 * f.acc) + f.v / (1.6 * f.dec) + mean(f.dwell)
    }
    return { lead: t, hold }
  }

  // The timetable as trips: when each one enters the canton, sorted.
  schedule() {
    const out = []
    for (const [m, kind, dir] of TRIPS) {
      const sv = SERVICES[`${kind}/${dir}`]
      const ri = sv && this.roles[sv.role]
      if (ri == null) continue
      const f = FLEET[pick(sv.stock)], l = this.lead(ri, sv, f)
      if (!l) continue
      const t = m * 60 - l.hold - l.lead
      if (t >= QUIET_END * 60) out.push({ t, sv, ri, f })
    }
    return out.sort((a, b) => a.t - b.t)
  }

  get active() { return this.list.length > 0 }

  // The clock of the page says what time it is. Small steps follow it; a jump rebuilds the trains
  // that would be out at the new time; jumps in a row (the slider, the play button) switch to fast mode.
  setMinute(min) {
    const first = this.min == null
    const jump = first ? 0 : ((min - this.min + 1080) % 1440) - 720
    this.min = min
    const open = !quiet(min)
    if (!open) { this.open = false; this.fast = false; return }
    const now = performance.now()
    if (!this.open) {                      // the working day starts: some trains are already out
      this.open = true
      this.fade = 1
      this.fast = false
      this.resync()
    } else if (jump > 1.5 || jump < -0.6) {
      if (now - this.jumped < 500) this.fast = true
      this.jumped = now
      if (!this.fast) this.resync()
    }
  }

  make(ri, d, head, v, f, calls, turn) {
    const cars = f.cars()
    const len = cars.reduce((a, c) => a + c.len, 0) + GAP * (cars.length - 1)
    const t = { ri, d, head, v, f, cars, len, calls, turn: turn || null, stops: [], names: [], next: 0, state: 'run', dwell: 0, block: Infinity, alpha: 1, life: 0 }
    this.setStops(t)
    return t
  }

  // The platforms ahead, in the order the train meets them.
  setStops(t) {
    const list = this.routes[t.ri].stops.filter(st => !t.calls || t.calls.includes(st[2])).sort((a, b) => t.d * (a[0] - b[0]))
    t.stops = list.map(s => s[0])
    t.names = list.map(s => s[2])
    t.next = t.stops.findIndex(s => t.d * (s - t.head) > t.len)    // the first platform still ahead of the train
    if (t.next < 0) t.next = t.stops.length
  }

  // Turn round at the end station: the tail becomes the head. Routes with a fixed direction run back
  // on their twin (the same track the other way); the others simply run the other way.
  reverse(t) {
    const r = this.routes[t.ri], tail = t.head - t.d * t.len, tw = this.twin[t.ri]
    if (tw >= 0) { t.ri = tw; t.head = this.routes[tw].len - tail } else { t.head = tail; t.d = -t.d }
    t.cars.reverse()
    for (const c of t.cars) c.flip = !c.flip
    t.turn = null
    t.state = 'run'
    t.v = 0
    this.setStops(t)
  }

  clear(ri, d, head, len) {
    for (const o of this.list) if (o.ri === ri && o.d === d && Math.abs(o.head - head) < o.len + len + 350) return false
    return true
  }

  // A scheduled trip, just outside its border. Null when the track at the border is still occupied.
  enter(tr) {
    const r = this.routes[tr.ri], d = tr.sv.d
    const t = this.make(tr.ri, d, d > 0 ? -2 : r.len + 2, tr.f.v * 0.92, tr.f, tr.sv.calls, tr.sv.turn)
    return this.clear(t.ri, t.d, t.head, t.len) ? t : null
  }

  launch(tr) {
    const t = this.enter(tr)
    if (t) this.list.push(t)
    else this.pending.push({ tr, wait: 0 })
  }

  // Freight: a route by weight, a direction where the track has none.
  cargo(onTrack) {
    const ri = this.roles[pick(CARGO_ROUTES)], r = this.routes[ri]
    if (ri == null) return false
    const d = r.dir || (Math.random() < 0.5 ? 1 : -1)
    const t = this.make(ri, d, d > 0 ? -2 : r.len + 2, 0, FLEET.Cargo, [], null)
    if (onTrack) {
      t.head = d > 0 ? rnd(t.len + 100, r.len - 200) : rnd(200, r.len - t.len - 100)
      t.v = t.f.v * rnd(0.6, 1)
      this.setStops(t)
    } else t.v = t.f.v * 0.92
    if (!this.clear(ri, d, t.head, t.len)) return false
    this.list.push(t)
    return true
  }

  cargoRate() {
    const h = (this.min / 60) % 24, i = Math.floor(h), f = h - i
    return (CARGO[i] * (1 - f) + CARGO[(i + 1) % 24] * f) / 3600
  }

  // Rebuild the scene at the current minute: every trip that entered up to FLIGHT seconds ago is wound
  // forward to where it would be, then some freight.
  resync() {
    this.list = []
    this.pending = []
    const now = this.min * 60
    let i = 0
    for (; i < this.sched.length && this.sched[i].t <= now; i++) {
      const tr = this.sched[i], ago = now - tr.t
      if (ago > FLIGHT) continue
      const t = this.enter(tr)
      if (!t) continue
      for (let k = 0; k < ago && !t.done; k += STEP) this.advance(t, Math.min(STEP, ago - k))
      if (!t.done && this.clear(t.ri, t.d, t.head, t.len)) this.list.push(t)
    }
    this.cursor = i
    const n = Math.round(this.cargoRate() * 700 * (0.7 + Math.random() * 0.6))
    for (let k = 0, tries = 0; k < n && tries < n * 12; tries++) if (this.cargo(true)) k++
    this.cargoNext = this.cargoRate() > 0 ? -Math.log(1 - Math.random()) / this.cargoRate() : 5
  }

  // While the clock runs through the day: a random trip of the hour now and then.
  hurry(dt) {
    this.fastNext = (this.fastNext ?? 0) - dt
    if (this.fastNext > 0) return
    const near = this.sched.filter(tr => Math.abs(tr.t - this.min * 60) < 1800)    // about an hour of trips
    this.fastNext = near.length ? 3600 / (near.length * FAST) * rnd(0.5, 1.5) : 5
    if (near.length) this.launch(near[Math.floor(Math.random() * near.length)])
  }

  // Advance by dt seconds. Returns the fastest train's speed in m/s.
  update(dt) {
    if (!this.open) {                     // before dawn nothing runs: what is left leaves the scene
      this.fade = Math.max(0, this.fade - dt / 0.7)
      if (this.fade === 0) this.list = []
    } else {
      this.fade = Math.min(1, this.fade + dt / 0.7)
      if (this.fast && performance.now() - this.jumped > 500) { this.fast = false; this.resync() }
      if (this.fast) this.hurry(dt)
      else {
        this.min += dt / 60
        if (this.min >= 1440) { this.min -= 1440; this.open = false }
        const now = this.min * 60
        while (this.cursor < this.sched.length && this.sched[this.cursor].t <= now) this.launch(this.sched[this.cursor++])
      }
      for (let i = this.pending.length - 1; i >= 0; i--) {     // trips that waited for a free border
        const p = this.pending[i]
        p.wait += dt
        const t = this.enter(p.tr)
        if (t) { this.list.push(t); this.pending.splice(i, 1) } else if (p.wait > 240) this.pending.splice(i, 1)
      }
      this.cargoNext -= dt
      if (this.cargoNext <= 0) {
        const lam = this.cargoRate()
        this.cargoNext = lam > 0 ? -Math.log(1 - Math.random()) / lam : 5
        if (lam > 0 && !this.cargo(false)) this.cargoNext = Math.min(this.cargoNext, 6)
      }
    }
    if (!this.list.length) return 0
    this.since += dt
    if (this.since > 0.25) { this.since = 0; this.lookAhead() }
    let top = 0
    for (const t of this.list) { this.advance(t, dt); top = Math.max(top, t.v) }
    this.list = this.list.filter(t => !t.done)
    return top
  }

  // One train, one step: run, brake for the next platform, wait there (or turn round), keep clear.
  advance(t, dt) {
    const f = t.f
    let vd = f.v
    if (t.state === 'dwell') {
      t.dwell -= dt
      vd = 0
      if (t.dwell <= 0) {
        if (t.turn && t.names[t.next] === t.turn.at) this.reverse(t)
        else { t.state = 'run'; t.next++ }
      }
    } else if (t.next < t.stops.length) {
      const target = t.stops[t.next] + t.d * t.len / 2
      const D = t.d * (target - t.head) - 0.4
      vd = Math.min(vd, Math.sqrt(2 * f.dec * 0.8 * Math.max(D, 0)))
      if (D < 0.6 && t.v < 0.5) {
        t.state = 'dwell'
        t.dwell = t.turn && t.names[t.next] === t.turn.at ? rnd(...t.turn.hold) : rnd(f.dwell[0], f.dwell[1])
        t.v = 0
        vd = 0
      }
    }
    if (t.block < Infinity) vd = Math.min(vd, Math.sqrt(2 * f.dec * 0.7 * Math.max(t.block - 30, 0)))
    t.v += clamp(vd - t.v, -f.dec * 1.4 * dt, f.acc * dt)
    if (t.v < 0.02 && vd === 0) t.v = 0
    t.head += t.d * t.v * dt
    t.life += dt
    const r = this.routes[t.ri], tail = t.head - t.d * t.len
    t.done = t.d > 0 ? tail > r.len + 5 : tail < -5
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

  // The cars the view shows, appended to `items` as { m, k, x, y, al, mode, row, sA, sB } (see emit).
  // `v` is { cx, cy, s, dpr, W, H } in map pixels (level 0).
  items(v, atlas, items) {
    if (!this.list.length || !atlas) return
    const { S, KH, XO, YO } = this.proj
    const d = v.s * v.dpr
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
        items.push({ m: c.m, k, x, y, z: 0.5 * ch - 0.6124 * (ca + cb), al, mode, row: r.row, sA: sc + sg * (cell.x0 - c.cx), sB: sg * (cell.x1 - cell.x0) })
      }
    }
  }
}

// Sprite quads, back to front (z: distance toward the camera, so a car on a bridge draws over the
// road beneath it). Fills `out` with 6 vertices of [x, y, u, v, aux.x, alpha, cover row,
// s at u = 0, s per unit u] per sprite; returns the vertex count.
export function emit(items, v, atlas, out) {
  items.sort((A, B) => A.z - B.z)
  const d = v.s * v.dpr
  let o = 0
  const W = v.W, H = v.H
  for (const it of items) {
    if (o + 54 > out.length) break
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
  }
  return o / 9
}
