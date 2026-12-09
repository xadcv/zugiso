// Pixel-art tile engine: continuous zoom, nearest-neighbour when magnifying,
// box-filtered pyramid when minifying. Outside the canton the tiles are transparent,
// so the fog layer underneath shows through.
//
// Tiles are painted on an off-screen canvas. A WebGL pass (light.js) then grades them
// for the hour and lights windows and street lamps from a second, sparse tile set.
// Labels and the selection outline go on their own canvas, so the grade never touches them.

import { Light } from './light.js'
import { Trains, decodeRails, emit } from './trains.js'
import { Cars, decodeRoads, PALETTE } from './cars.js'
import { Market } from './market.js'
import { Signs } from './signs.js'
import { Boats } from './boats.js'
import { buildAtlas } from './trainart.js'

const LRU_MAX = 700
const LRU_LIGHTS = 300

// Tiles and data are cached for a year, so their URLs carry the content hash that
// pyramid.py writes into atlas.json. A regenerated set then never mixes with tiles
// a browser fetched earlier (old opaque tiles showed as white blocks next to new
// transparent ones).
const stamp = a => (a.v ? `?v=${a.v}` : '')
export const tileUrl = (a, key) => `/tiles/${key}.webp${stamp(a)}`
export const dataUrl = (a, name) => `/data/${name}${stamp(a)}`
const lightUrl = (a, key) => `/lights/${key}.webp${stamp(a)}`

const DAY = { sun: [1, 1, 1], amb: [1, 1, 1], sat: 1, moon: 0, lights: 0, home: 0, work: 0, min: 720 }

export const THEMES = {
  light: { label: '#ffffff', labelInk: '#006fb5', select: '#006fb5' },
  dark: { label: '#10151b', labelInk: '#6db6ee', select: '#6db6ee' },
}

export class Engine {
  constructor(canvas, atlas, onChange, overlay) {
    this.c = canvas
    this.oc = overlay
    this.octx = overlay.getContext('2d')
    this.tc = document.createElement('canvas') // tiles, before the grade
    this.ctx = this.tc.getContext('2d')
    this.lc = document.createElement('canvas') // light tiles (windows, lamps)
    this.lctx = this.lc.getContext('2d')
    this.light = Light.create(canvas)
    this.vctx = this.light ? null : canvas.getContext('2d')
    if (this.light) this.light.onRestore = () => { this.baseUp = this.lightUp = true; this.lookDirty = true; if (this.satlas) { this.light.uploadAtlas(this.satlas); this.coverUp() } }
    this.mood = DAY
    this.trains = null           // trains on the tracks (needs the WebGL pass)
    this.cars = null             // road traffic around the view (likewise)
    this.market = null           // the Christmas market and the deer park (likewise)
    this.boats = null            // ships and rowing shells on the lake (likewise)
    this.signs = null            // lettering of the motorway signs (overlay)
    this.satlas = null
    this.atlasP = null
    this.qbuf = new Float32Array(3200 * 54)
    this.items = []
    this.qn = this.qprev = 0
    this.tacc = 0
    this.tnow = 0
    this.lp = this.lightUp = this.lookDirty = false
    this.baseUp = true
    this.thr = 1
    this.theme = THEMES.light
    this.wz = null
    this.a = atlas
    this.T = atlas.tile
    this.LV = atlas.levels
    this.have = atlas.tiles.map(l => new Set(l))
    this.haveL = atlas.lights ? atlas.lights.map(l => new Set(l)) : null
    this.cache = new Map()
    this.cacheL = new Map()
    this.onChange = onChange
    this.cx = atlas.width / 2
    this.cy = atlas.height / 2
    this.s = 1
    this.minS = 0.02
    this.maxS = 8
    this.anim = null
    this.ride = null          // the train the camera follows
    this.rp = { x: 0, y: 0 }
    this.dirty = true
    this.sel = null
    this.labels = []
    this.dpr = 1
    this.resize()
    this.loop = this.loop.bind(this)
    this.raf = requestAnimationFrame(this.loop)
  }

  destroy() { cancelAnimationFrame(this.raf) }

  resize() {
    const r = this.c.getBoundingClientRect()
    this.dpr = Math.min(window.devicePixelRatio || 1, 3)
    this.W = r.width
    this.H = r.height
    const w = Math.round(r.width * this.dpr), h = Math.round(r.height * this.dpr)
    for (const c of [this.c, this.tc, this.lc, this.oc]) { c.width = w; c.height = h }
    this.minS = Math.min(this.W / this.a.width, this.H / this.a.height) * 0.9
    this.s = Math.max(this.s, this.minS)
    this.dirty = true
  }

  toWorld(px, py) {
    return [this.cx + (px - this.W / 2) / this.s, this.cy + (py - this.H / 2) / this.s]
  }

  toScreen(x, y) {
    return [(x - this.cx) * this.s + this.W / 2, (y - this.cy) * this.s + this.H / 2]
  }

  clamp() {
    this.s = Math.min(this.maxS, Math.max(this.minS, this.s))
    this.cx = Math.min(this.a.width, Math.max(0, this.cx))
    this.cy = Math.min(this.a.height, Math.max(0, this.cy))
  }

  pan(dx, dy) {
    this.anim = null
    this.ride = null
    if (this.wz) { this.wz.px += dx; this.wz.py += dy }
    this.cx -= dx / this.s
    this.cy -= dy / this.s
    this.clamp()
    this.dirty = true
  }

  zoomAt(px, py, f, keepWheel = false) {
    this.anim = null
    if (!keepWheel) this.wz = null
    const [wx, wy] = this.toWorld(px, py)
    this.s *= f
    this.clamp()
    this.cx = wx - (px - this.W / 2) / this.s
    this.cy = wy - (py - this.H / 2) / this.s
    this.clamp()
    this.dirty = true
  }

  // Smooth wheel zoom: accumulate a target scale, ease toward it each frame,
  // keeping the world point under the cursor fixed.
  wheelZoom(px, py, f) {
    this.anim = null
    const base = this.wz ? this.wz.t : this.s
    const t = Math.min(this.maxS, Math.max(this.minS, base * f))
    this.wz = { px, py, t }
    this.dirty = true
  }

  animate(cx, cy, s, ms = 1100, arc = true) {
    this.wz = null
    if (cx !== this.cx || cy !== this.cy) this.ride = null      // a zoom about the centre keeps the ride
    const from = { cx: this.cx, cy: this.cy, s: this.s }
    const dist = Math.hypot(cx - from.cx, cy - from.cy)
    const viewW = this.W / Math.min(from.s, s)
    const dip = arc ? Math.max(1, dist / viewW) : 1
    this.anim = { from, to: { cx, cy, s }, t0: performance.now(), ms, dip }
    this.dirty = true
  }

  // Ride along: fly to the train nearest to the view centre. The camera then keeps it centred
  // until the view is moved by hand (pan, flyTo, keys); zoom keeps working. Returns why not, if so.
  rideTrain() {
    const T = this.trains
    if (!T || !this.satlas) return 'loading'
    if (!T.open) return 'closed'
    const t = T.nearest(this.cx, this.cy, this.ride)
    if (!t) return 'none'
    const d = this.s * this.dpr
    const s = d < 0.8 || d > 3 ? 1.5 / this.dpr : this.s
    const p = T.centre(t, { x: 0, y: 0 })
    this.animate(p.x, p.y, Math.min(this.maxS, Math.max(this.minS, s)), 1100)
    this.ride = t
    return 'ok'
  }

  keepRide() {
    const R = this.ride, T = this.trains
    if (!R) return
    if (!T || !T.list.includes(R)) { this.ride = null; this.dirty = true; return }
    const p = T.centre(R, this.rp)
    if (this.anim) { this.anim.to.cx = p.x; this.anim.to.cy = p.y } else { this.cx = p.x; this.cy = p.y; this.clamp() }
    this.dirty = true
  }

  flyTo(x, y, s) { this.animate(x, y, Math.max(this.minS, Math.min(this.maxS, s))) }

  step(now) {
    if (this.wz) {
      const { px, py, t } = this.wz
      const r = t / this.s
      const f = Math.abs(Math.log(r)) < 0.002 ? r : r ** 0.28
      this.zoomAt(px, py, f, true)
      if (f === r) this.wz = null
    }
    const A = this.anim
    if (!A) return
    let t = Math.min(1, (now - A.t0) / A.ms)
    const e = t < 0.5 ? 4 * t * t * t : 1 - (-2 * t + 2) ** 3 / 2
    const ls0 = Math.log(A.from.s), ls1 = Math.log(A.to.s)
    const bump = Math.log(A.dip) * 4 * e * (1 - e)
    this.s = Math.exp(ls0 + (ls1 - ls0) * e - bump)
    this.cx = A.from.cx + (A.to.cx - A.from.cx) * e
    this.cy = A.from.cy + (A.to.cy - A.from.cy) * e
    this.dirty = true
    if (t >= 1) this.anim = null
  }

  // layer 0: map tiles, 1: light tiles
  tile(L, x, y, layer = 0) {
    const cache = layer ? this.cacheL : this.cache
    const k = `${L}/${x}_${y}`
    let e = cache.get(k)
    if (e) {
      cache.delete(k)
      cache.set(k, e)
      return e.ok ? e.img : null
    }
    const have = layer ? this.haveL : this.have
    if (!have || !have[L] || !have[L].has(`${x}_${y}`)) return null
    const img = new Image()
    img.decoding = 'async'
    e = { img, ok: false }
    img.onload = () => { e.ok = true; if (layer) this.lp = true; else this.dirty = true }
    img.src = layer ? lightUrl(this.a, k) : tileUrl(this.a, k)
    cache.set(k, e)
    if (cache.size > (layer ? LRU_LIGHTS : LRU_MAX)) {
      const first = cache.keys().next().value
      cache.delete(first)
    }
    return null
  }

  level() {
    const d = this.s * this.dpr
    return Math.max(0, Math.min(this.LV - 1, Math.floor(Math.log2(1 / d) + 0.25)))
  }

  // Paint one tile layer at level L. Without `smooth` the pixels stay crisp when magnified.
  paint(ctx, layer, L, smooth, fallback) {
    const { dpr, T } = this
    const have = layer ? this.haveL : this.have
    ctx.setTransform(1, 0, 0, 1, 0, 0)
    ctx.clearRect(0, 0, ctx.canvas.width, ctx.canvas.height)
    const span = T * 2 ** L
    const d = this.s * dpr
    ctx.imageSmoothingEnabled = smooth
    ctx.imageSmoothingQuality = 'high'
    const [x0, y0] = this.toWorld(0, 0)
    const [x1, y1] = this.toWorld(this.W, this.H)
    const tx0 = Math.max(0, Math.floor(x0 / span)), ty0 = Math.max(0, Math.floor(y0 / span))
    const tx1 = Math.floor(x1 / span), ty1 = Math.floor(y1 / span)
    const ox = this.W / 2 * dpr - this.cx * d
    const oy = this.H / 2 * dpr - this.cy * d
    for (let ty = ty0; ty <= ty1; ty++) {
      for (let tx = tx0; tx <= tx1; tx++) {
        const X0 = Math.round(ox + tx * span * d), X1 = Math.round(ox + (tx + 1) * span * d)
        const Y0 = Math.round(oy + ty * span * d), Y1 = Math.round(oy + (ty + 1) * span * d)
        const img = this.tile(L, tx, ty, layer)
        if (img) { ctx.drawImage(img, X0, Y0, X1 - X0, Y1 - Y0); continue }
        if (!have || !have[L].has(`${tx}_${ty}`) || !fallback) continue
        // fallback: nearest loaded ancestor, cropped
        const cache = layer ? this.cacheL : this.cache
        for (let up = 1; L + up < this.LV; up++) {
          const f = 2 ** up
          const ax = Math.floor(tx / f), ay = Math.floor(ty / f)
          const k = `${L + up}/${ax}_${ay}`
          const e = cache.get(k)
          if (e && e.ok) {
            const sub = T / f
            const was = ctx.imageSmoothingEnabled
            ctx.imageSmoothingEnabled = false
            ctx.drawImage(e.img, (tx - ax * f) * sub, (ty - ay * f) * sub, sub, sub, X0, Y0, X1 - X0, Y1 - Y0)
            ctx.imageSmoothingEnabled = was
            break
          }
          if (up === 1) this.tile(L + 1, ax, ay, layer)
        }
      }
    }
    return [ox, oy, d]
  }

  draw() {
    const L = this.level()
    const d = this.s * this.dpr
    this.paint(this.ctx, 0, L, d * 2 ** L < 0.999, true)
    this.baseUp = true
    this.lp = true
    this.present()
    this.drawOverlay()
  }

  // Light tiles: at 1:1 and closer the level-0 tiles hold a threshold per window, read without
  // smoothing. Further out, coverage levels (never level 0), smoothed into soft glow.
  paintLights() {
    const d = this.s * this.dpr
    const L = d >= 1 ? 0 : Math.max(1, this.level())
    this.paint(this.lctx, 1, L, L > 0, L > 0)
    this.thr = L === 0 ? 1 : 0
    this.gain = L === 0 ? 1 : 1.3 + 0.35 * Math.min(L - 1, 5)
    this.lightUp = true
  }

  setMood(m) {
    this.mood = m || DAY
    if (this.mood.lights > 0.002) this.lp = true
    if (this.trains && this.mood.min != null) this.trains.setMinute(this.mood.min)
    if (this.cars && this.mood.min != null) this.cars.setMinute(this.mood.min)
    if (this.market) this.market.setClock(this.mood)
    if (this.boats) this.boats.setClock(this.mood)
    if (this.signs) this.drawOverlay()
    this.lookDirty = true
  }

  // Trains: rails.json from the pipeline, sprites rasterised here (a second or so, in slices).
  setRails(data) {
    if (!this.light || this.trains) return
    this.trains = new Trains(decodeRails(data), this.a.projection)
    this.trains.setMinute(this.mood.min ?? 720)
    this.sprites()
  }

  // Road traffic: roads.json from the pipeline.
  setRoads(data) {
    if (!this.light || this.cars) return
    this.cars = new Cars(decodeRoads(data), this.a.projection)
    this.cars.setMinute(this.mood.min ?? 720)
    this.light.setPalette(PALETTE.flat())
    this.sprites()
  }

  // The Christmas market and the deer: market.json from the pipeline.
  setMarket(data) {
    if (!this.light || this.market) return
    this.market = new Market(data, this.a.projection)
    this.market.setClock(this.mood)
    this.sprites()
  }

  // Motorway sign lettering: signs.json from the pipeline, drawn on the overlay at close zoom.
  setSigns(data) {
    if (this.signs) return
    this.signs = new Signs(data, this.a.projection)
    this.drawOverlay()
  }

  // Boats on the Zugersee: boats.json from the pipeline.
  setBoats(data) {
    if (!this.light || this.boats) return
    this.boats = new Boats(data, this.a.projection)
    this.boats.setClock(this.mood)
    this.sprites()
  }

  // The sprite atlas, built once for trains, road vehicles and the market alike; then the shared cover texture.
  sprites() {
    if (!this.atlasP) this.atlasP = buildAtlas().then(atlas => {
      if (!this.light) return
      this.light.uploadAtlas(atlas)
      this.satlas = atlas
    })
    this.atlasP.then(() => { if (this.light) { this.coverUp(); this.lookDirty = true } })
  }

  // Where roofs hide the tracks, the roads and the market, one texture: the rails' rows, then the roads'
  // block, then the market's.
  coverUp() {
    const T = this.trains && this.trains.cov, C = this.cars && this.cars.cov, M = this.market && this.market.cov
    if (!T && !C && !M) return
    const W = (T || C || M).width
    const hT = T ? T.height : 0, hC = C ? C.height : 0, hM = M ? M.height : 0
    const data = new Uint8Array(W * (hT + hC + hM))
    if (T) data.set(T.data, 0)
    if (C) { data.set(C.data, W * hT); this.cars.row0 = hT }
    if (M) { data.set(M.data, W * (hT + hC)); this.market.row0 = hT + hC }
    this.light.uploadCover({ width: W, height: hT + hC + hM, data })
  }

  // quads for every train car and road vehicle in view, into qbuf; returns the vertex count
  quads() {
    if (!this.satlas) return 0
    const v = this.trainView(), it = this.items
    it.length = 0
    if (this.trains) this.trains.items(v, this.satlas, it)
    if (this.cars) this.cars.items(v, this.satlas, it)
    if (this.market) this.market.items(v, this.satlas, it)
    if (this.boats) this.boats.items(v, this.satlas, it)
    return it.length ? emit(it, v, this.satlas, this.qbuf) : 0
  }

  trainView() {
    return { cx: this.cx, cy: this.cy, s: this.s, dpr: this.dpr, W: this.W, H: this.H }
  }

  // hand the finished frame to the screen, graded for the hour
  present(reuse = false) {
    this.lookDirty = false
    const night = !!this.light && !!this.haveL && this.mood.lights > 0.002
    if (night && this.lp) this.paintLights()
    this.lp = false
    const w = this.tc.width, h = this.tc.height
    if (!this.light) {
      const v = this.vctx
      v.setTransform(1, 0, 0, 1, 0, 0)
      v.clearRect(0, 0, w, h)
      v.drawImage(this.tc, 0, 0)
      return
    }
    if (this.baseUp) { this.light.upload(0, this.tc); this.baseUp = false }
    if (night && this.lightUp) { this.light.upload(1, this.lc); this.lightUp = false }
    const m = this.mood
    if (!reuse) this.qn = this.quads()
    this.qprev = this.qn
    this.light.render({
      sun: m.sun, amb: m.amb, sat: m.sat, moon: m.moon, lights: night ? m.lights : 0, home: m.home, work: m.work,
      thr: this.thr, gain: this.gain || 1, step: this.s * this.dpr,
    }, w, h, this.qn ? { data: this.qbuf, count: this.qn } : null)
  }

  drawOverlay() {
    const { octx: ctx, dpr } = this
    ctx.setTransform(1, 0, 0, 1, 0, 0)
    ctx.clearRect(0, 0, this.oc.width, this.oc.height)
    const d = this.s * dpr
    const ox = this.W / 2 * dpr - this.cx * d, oy = this.H / 2 * dpr - this.cy * d
    if (this.signs) this.signs.draw(ctx, ox, oy, d, this.oc.width, this.oc.height, this.mood)
    this.drawSelection(ctx, ox, oy, d)
    this.drawLabels(ctx, d)
  }

  drawSelection(ctx, ox, oy, d) {
    const b = this.sel
    if (!b) return
    const h = b[9]
    ctx.beginPath()
    for (let i = 0; i < h.length; i += 2) {
      const X = ox + h[i] * d, Y = oy + h[i + 1] * d
      i ? ctx.lineTo(X, Y) : ctx.moveTo(X, Y)
    }
    ctx.closePath()
    ctx.lineJoin = 'miter'
    ctx.lineWidth = 2 * this.dpr
    ctx.strokeStyle = this.theme.select
    ctx.setLineDash([4 * this.dpr, 3 * this.dpr])
    ctx.stroke()
    ctx.setLineDash([])
  }

  drawLabels(ctx, d) {
    if (this.s > 0.11) return
    const fs = 11 * this.dpr
    ctx.font = `700 ${fs}px "Helvetica Neue", Helvetica, Arial, sans-serif`
    ctx.textAlign = 'center'
    ctx.textBaseline = 'middle'
    for (const p of this.labels) {
      const [sx, sy] = this.toScreen(p.x, p.y)
      const X = sx * this.dpr, Y = sy * this.dpr
      const t = p.name.toUpperCase()
      const w = ctx.measureText(t).width + 10 * this.dpr
      ctx.fillStyle = this.theme.label
      ctx.fillRect(Math.round(X - w / 2), Math.round(Y - fs * 0.8), Math.round(w), Math.round(fs * 1.6))
      ctx.fillStyle = this.theme.labelInk
      ctx.fillText(t, Math.round(X), Math.round(Y + this.dpr * 0.5))
    }
  }

  loop(now) {
    const dt = Math.min(0.25, this.tnow ? (now - this.tnow) / 1000 : 0)
    this.tnow = now
    this.step(now)
    const T = this.trains && this.satlas ? this.trains : null
    const C = this.cars && this.satlas ? this.cars : null
    const M = this.market && this.satlas ? this.market : null
    const B = this.boats && this.satlas ? this.boats : null
    const top = Math.max(T ? T.update(dt) : 0, C ? C.update(dt, this.trainView()) : 0, M ? M.update(dt) : 0, B ? B.update(dt) : 0)
    if (this.ride) this.keepRide()
    if (this.dirty) {
      this.dirty = false
      this.draw()
      this.onChange && this.onChange(this)
    } else if (this.lookDirty || this.lp) {
      this.present()
    } else if ((T && T.active) || (C && C.list.length) || (M && M.live) || (B && B.live) || this.qprev) {
      // trains, cars and deer move: redraw when something shows and has moved by about half a pixel,
      // or when a sprite changes (a deer turns or lies down, the carousel steps)
      this.qn = this.quads()
      this.tacc += top * 2 * this.s * this.dpr * dt
      const fading = (T && T.fade > 0 && T.fade < 1) || (C && C.fading)
      const kick = (M && M.kick) || (B && B.kick)
      if (M) M.kick = false
      if (B) B.kick = false
      if ((this.qn || this.qprev) && (this.tacc >= 0.45 || fading || kick || !this.qn)) {
        this.tacc = 0
        this.present(true)
      }
    }
    this.raf = requestAnimationFrame(this.loop)
  }
}

// Building picking: exact convex silhouettes, front-most wins.
export class Picker {
  constructor(rows) {
    this.rows = rows
    this.G = 512
    this.grid = new Map()
    rows.forEach((r, i) => {
      const h = r[9]
      let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity
      for (let j = 0; j < h.length; j += 2) {
        x0 = Math.min(x0, h[j]); x1 = Math.max(x1, h[j])
        y0 = Math.min(y0, h[j + 1]); y1 = Math.max(y1, h[j + 1])
      }
      for (let gy = Math.floor(y0 / this.G); gy <= Math.floor(y1 / this.G); gy++)
        for (let gx = Math.floor(x0 / this.G); gx <= Math.floor(x1 / this.G); gx++) {
          const k = gx * 100000 + gy
          let a = this.grid.get(k)
          if (!a) this.grid.set(k, (a = []))
          a.push(i)
        }
    })
  }

  pick(x, y) {
    const a = this.grid.get(Math.floor(x / this.G) * 100000 + Math.floor(y / this.G))
    if (!a) return null
    let best = null
    for (const i of a) {
      const r = this.rows[i]
      if (inside(r[9], x, y) && (!best || r[8] < best[8])) best = r
    }
    return best
  }
}

function inside(h, x, y) {
  let sign = 0
  const n = h.length / 2
  for (let i = 0; i < n; i++) {
    const ax = h[2 * i], ay = h[2 * i + 1]
    const bx = h[(2 * i + 2) % h.length], by = h[(2 * i + 3) % h.length]
    const c = (bx - ax) * (y - ay) - (by - ay) * (x - ax)
    if (c !== 0) {
      const s = c > 0 ? 1 : -1
      if (sign && s !== sign) return false
      sign = s
    }
  }
  return true
}
