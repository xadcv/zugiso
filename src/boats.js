// Boats on the Zugersee: the motor ships of the SGZ on their timetable and the See-Club Zug's racing shells.
// boats.json (pipeline/boats.py) holds the routed legs between the piers, the cruise ring of the winter
// events, the berths, the courses and events with the days they run, and the shells' course to Eiola.
//
// A ship leaves a pier at the minute of the timetable and lies at the next one by its time: it speeds up
// at ACC, runs at the speed that makes the time (at most VMAX) and slows at DEC. Between courses it lies at
// the pier; out of service at its home berth, saloons dark (MS Zug at the Bahnhofsteg, MS Rigi and MS Schwan
// alongside the Schützenmatt piers, which they leave astern). Before its first trip of the day a ship moves
// from its home berth to the first pier, and after the last it goes home. Where a point of a path lies
// outside the canton the map shows nothing, so the boat is not drawn there.
//
// Shells: two six-seat shells leave the club jetty at 06:00 and 18:00 every day and row the course at
// 2:00 per 500 m, side by side, 32 strokes a minute; white lamps at bow and stern.
import { HEADINGS } from './trainart.js'

const ACC = 0.06, DEC = 0.05, VMAX = 7.2     // m/s², m/s
const MOVE = 2.5                              // m/s for moves between the town piers
const LIT = 1, DARK = 1024                    // aux.x: mode 1 lamps on; 1024 saloon lights and lamps off (light.js)
const RATE = 32 / 60                          // strokes per second
const CRUISE = 2.4                            // m/s, the pace of an event cruise
const TURN = 45                               // metres over which a ship that backed out turns about

const smooth = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t) }

class Path {
  // p: flat [a, b, ...] local metres; v: 1 where the point lies inside the canton; r: metres the ship backs
  // out of a pier at the start (it then turns about over the next TURN metres)
  constructor(parts) {
    this.rev = parts[0].r || 0
    const P = [], V = []
    for (const { p, v } of parts) {
      for (let i = 0; i < v.length; i++) {
        const a = p[2 * i], b = p[2 * i + 1]
        if (P.length && Math.abs(P[P.length - 2] - a) < 1e-3 && Math.abs(P[P.length - 1] - b) < 1e-3) continue
        P.push(a, b); V.push(v[i])
      }
    }
    this.P = Float64Array.from(P)
    this.V = Uint8Array.from(V)
    const n = V.length
    this.S = new Float64Array(n)
    for (let i = 1; i < n; i++) this.S[i] = this.S[i - 1] + Math.hypot(P[2 * i] - P[2 * i - 2], P[2 * i + 1] - P[2 * i - 1])
    this.len = this.S[n - 1]
    this.i = 0
  }

  seek(s) {
    const S = this.S
    let i = Math.min(this.i, S.length - 2)
    while (i > 0 && S[i] > s) i--
    while (i < S.length - 2 && S[i + 1] < s) i++
    this.i = i
    return i
  }

  // position, heading (along the path, over about 2 x look metres) and visibility at distance s
  at(s, look = 12) {
    s = Math.max(0, Math.min(this.len, s))
    const i = this.seek(s), S = this.S, P = this.P
    const t = S[i + 1] > S[i] ? (s - S[i]) / (S[i + 1] - S[i]) : 0
    const a = P[2 * i] + t * (P[2 * i + 2] - P[2 * i]), b = P[2 * i + 1] + t * (P[2 * i + 3] - P[2 * i + 1])
    const [a0, b0] = this.pt(Math.max(0, s - look)), [a1, b1] = this.pt(Math.min(this.len, s + look))
    let th = Math.atan2(b1 - b0, a1 - a0)
    if (this.rev > 0) th += Math.PI * (1 - smooth(this.rev, this.rev + TURN, s))
    return { a, b, th, vis: this.V[t < 0.5 ? i : i + 1] === 1 }
  }

  pt(s) {
    const S = this.S, P = this.P
    let lo = 0, hi = S.length - 1
    while (hi - lo > 1) { const m = (lo + hi) >> 1; if (S[m] <= s) lo = m; else hi = m }
    const t = S[hi] > S[lo] ? (s - S[lo]) / (S[hi] - S[lo]) : 0
    return [P[2 * lo] + t * (P[2 * hi] - P[2 * lo]), P[2 * lo + 1] + t * (P[2 * hi + 1] - P[2 * lo + 1])]
  }
}

// distance run after tau seconds on a trip of length L meant to take T seconds (speed up, run, slow down)
function profile(L, T, acc = ACC, dec = DEC, vmax = VMAX) {
  const k = 0.5 / acc + 0.5 / dec
  const disc = T * T - 4 * k * L
  let v = disc > 0 ? (T - Math.sqrt(disc)) / (2 * k) : T / (2 * k)
  v = Math.min(v, vmax)
  const ta = v / acc, td = v / dec
  const tc = Math.max(0, (L - v * v * k) / v)
  return { v, run: ta + tc + td, at(tau) {
    if (tau <= 0) return 0
    if (tau < ta) return 0.5 * acc * tau * tau
    if (tau < ta + tc) return 0.5 * v * ta + v * (tau - ta)
    const r = Math.min(td, tau - ta - tc)
    return Math.min(L, 0.5 * v * ta + v * tc + v * r - 0.5 * dec * r * r)
  }, speed(tau) {
    if (tau <= 0 || tau >= ta + tc + td) return 0
    return tau < ta ? acc * tau : tau < ta + tc ? v : v - dec * (tau - ta - tc)
  } }
}

const runsOn = (rules, month, day, dow) => rules.some(r => {
  const md = month * 100 + day, f = r.dates[0][0] * 100 + r.dates[0][1], t = r.dates[1][0] * 100 + r.dates[1][1]
  return r.days.includes(dow) && md >= f && md <= t
})

export class Boats {
  constructor(d, proj) {
    this.proj = proj
    this.z = d.z
    this.d = d
    this.piers = d.piers
    this.paths = {}
    this.ships = Object.entries(d.ships).map(([id, s]) => ({ id, model: s.model, home: s.home, day: [], pose: null }))
    this.shellPath = new Path([d.shell])
    this.shell = d.shell
    this.dayKey = null
    this.min = 720
    this.sec = null
    this.lights = 0
    this.kick = false
    this.state = []
  }

  leg(a, b) {
    const k = `${a}-${b}`
    if (!this.paths[k] && this.d.legs[k]) this.paths[k] = new Path([this.d.legs[k]])
    return this.paths[k]
  }

  // the trips of each ship on one date: { ship: [{ t0, t1 (seconds of the day), from, to, path, prof }] }
  trips(month, day, dow) {
    const d = this.d, out = {}
    for (const s of this.ships) out[s.id] = []
    for (const c of d.courses) {
      if (!runsOn(c.rules, month, day, dow)) continue
      const st = c.stops
      for (let i = 0; i + 1 < st.length; i++) {
        const [a, ta] = st[i], [b, tb] = st[i + 1]
        if (a === b) continue
        const through = i + 2 < st.length && st[i + 2][0] !== b     // a call that departs at the listed minute
        const path = this.leg(a, b)
        if (!path) continue
        const t0 = ta * 60, t1 = (tb - (through ? 1 : 0)) * 60
        out[c.ship].push({ t0, t1, from: a, to: b, path, prof: profile(path.len, t1 - t0) })
      }
    }
    for (const e of d.events) {
      if (!runsOn(e.rules, month, day, dow)) continue
      const L = d.loops, first = L['out_' + e.frm], back = L['in_' + e.to], ring = L.ring
      const T = (e.t[1] - e.t[0]) * 60
      const n = Math.max(1, Math.round((T * CRUISE - first.len - back.len) / ring.len))
      const path = new Path([first, ...Array(n).fill(ring), back])
      out[e.ship].push({ t0: e.t[0] * 60, t1: e.t[1] * 60, from: e.frm, to: e.to, path, prof: profile(path.len, T, ACC, DEC, 4) })
    }
    // moves from the home berth to the first pier and back home after the last trip
    for (const s of this.ships) {
      const day = out[s.id].sort((p, q) => p.t0 - q.t0)
      if (!day.length) continue
      const home = s.home[3], first = day[0], last = day[day.length - 1]
      if (first.from !== home) {
        const path = this.leg(home, first.from)
        if (path) { const T = path.len / MOVE + 150; day.unshift({ t0: first.t0 - T - 600, t1: first.t0 - 600, from: home, to: first.from, path, prof: profile(path.len, T) }) }
      }
      if (last.to !== home) {
        const path = this.leg(last.to, home)
        if (path) { const T = path.len / MOVE + 150; day.push({ t0: last.t1 + 900, t1: last.t1 + 900 + T, from: last.to, to: home, path, prof: profile(path.len, T) }) }
      }
    }
    return out
  }

  // today's trips, with those of yesterday that run past midnight (the New Year's Eve cruise)
  plan(year, doy) {
    const date = k => { const t = new Date(Date.UTC(year, 0, doy + k)); return [t.getUTCMonth() + 1, t.getUTCDate(), t.getUTCDay()] }
    const today = this.trips(...date(0)), before = this.trips(...date(-1))
    for (const s of this.ships) {
      const late = before[s.id].filter(t => t.t1 > 86400).map(t => ({ ...t, t0: t.t0 - 86400, t1: t.t1 - 86400 }))
      s.day = [...late, ...today[s.id]]
    }
  }

  // m: the mood ({ year, doy, min, lights })
  setClock(m) {
    if (m.min == null) return
    this.lights = m.lights || 0
    if (this.sec == null || Math.abs(m.min * 60 - this.sec) > 90) this.sec = m.min * 60   // the clock jumped
    this.min = m.min
    if (m.year == null || m.doy == null) return
    const key = m.year * 1000 + m.doy
    if (key !== this.dayKey) {
      this.dayKey = key
      this.plan(m.year, m.doy)
    }
    this.place()
  }

  // where every boat is at this.sec; returns the fastest speed (m/s)
  place() {
    const t = this.sec, out = []
    let top = 0
    for (const s of this.ships) {
      let pose = null
      for (const trip of s.day) {
        if (t >= trip.t0 && t < trip.t1) {
          const tau = t - trip.t0
          const p = trip.path.at(trip.prof.at(tau), 14)
          top = Math.max(top, trip.prof.speed(tau))
          pose = { ...p, mode: LIT }
          break
        }
      }
      if (!pose) {
        // at a pier between trips, else at home
        let pier = null
        for (const trip of s.day) if (trip.t1 <= t) pier = trip.to
        const next = s.day.find(trip => trip.t0 > t)
        const inService = pier && next
        if (inService && pier !== s.home[3]) {
          const q = this.piers[pier]
          pose = { a: q[0], b: q[1], th: q[2], vis: true, mode: LIT }
        } else {
          const h = s.home
          pose = { a: h[0], b: h[1], th: h[2], vis: true, mode: inService ? LIT : DARK }
        }
        // the canton flag of the pier: piers outside it (Arth, Immensee) are not on the map
        if (pier && pier !== s.home[3]) pose.vis = this.pierVisible(pier)
      }
      out.push({ m: s.model, ...pose })
    }
    // the shells, side by side: 4 m and 16 m to starboard of the course line, the second a few seconds behind
    const sh = this.shell
    for (const t0 of sh.t) {
      for (let j = 0; j < 2; j++) {
        const tau = t - t0 * 60 - j * 6
        if (tau < 0) continue
        const prof = this.shellProf || (this.shellProf = profile(this.shellPath.len, this.shellPath.len / sh.speed + 40, 0.25, 0.25, sh.speed))
        if (tau > prof.run + 30) continue
        const s = prof.at(tau)
        const p = this.shellPath.at(s, 8)
        const off = (j ? 16 : 4) * smooth(250, 450, s) * smooth(250, 450, this.shellPath.len - s)
        const a = p.a + Math.sin(p.th) * off, b = p.b - Math.cos(p.th) * off
        const v = prof.speed(tau)
        const ph = v > 0.3 ? ((t + j * 0.13) * RATE) % 1 : 0.5
        const pose = ph < 0.33 ? 1 : ph < 0.45 ? 2 : ph < 0.85 ? 1 : 0
        top = Math.max(top, v)
        out.push({ m: 'shell' + pose, a, b, th: p.th, vis: p.vis, mode: LIT })
      }
    }
    const was = this.state
    this.kick = out.length !== was.length || out.some((o, i) => o.m !== was[i].m || o.mode !== was[i].mode)
    this.state = out
    this.top = top
    return top
  }

  pierVisible(k) {
    for (const key in this.d.legs) {
      const [a, b] = key.split('-'), L = this.d.legs[key]
      if (a === k) return L.v[0] === 1
      if (b === k) return L.v[L.v.length - 1] === 1
    }
    return true
  }

  update(dt) {
    if (this.sec == null) return 0
    this.sec += dt
    if (this.sec >= 86400) this.sec -= 86400
    return this.place()
  }

  get live() { return this.top > 0 || this.kick }

  // Appends what the view shows to `items` (see trains.js).
  items(v, atlas, items) {
    const { S, KH, XO, YO } = this.proj
    const m0 = 80 / (v.s * v.dpr)
    const x0 = v.cx - v.W / 2 / v.s - m0, x1 = v.cx + v.W / 2 / v.s + m0
    const y0 = v.cy - v.H / 2 / v.s - m0, y1 = v.cy + v.H / 2 / v.s + m0
    const h = this.z
    const H = HEADINGS
    for (const o of this.state) {
      if (!o.vis) continue
      const X = S * (o.a - o.b) - XO, Y = -S / 2 * (o.a + o.b) - KH * h - YO
      if (X < x0 || X > x1 || Y < y0 || Y > y1) continue
      if (!atlas.cells[o.m]) continue
      const k = ((Math.round((o.th / (Math.PI * 2)) * H) % H) + H) % H
      items.push({ m: o.m, k, x: X, y: Y, z: 0.5 * h - 0.6124 * (o.a + o.b), al: 1, mode: o.mode, row: 0, sA: 0, sB: 0 })
    }
  }
}
