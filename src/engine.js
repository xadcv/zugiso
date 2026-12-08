// Pixel-art tile engine: one canvas, continuous zoom, nearest-neighbour when
// magnifying, box-filtered pyramid when minifying. Outside the canton the tiles
// are transparent, so the fog layer underneath shows through.

const LRU_MAX = 700

// Tiles and data are cached for a year, so their URLs carry the content hash that
// pyramid.py writes into atlas.json. A regenerated set then never mixes with tiles
// a browser fetched earlier (old opaque tiles showed as white blocks next to new
// transparent ones).
const stamp = a => (a.v ? `?v=${a.v}` : '')
export const tileUrl = (a, key) => `/tiles/${key}.webp${stamp(a)}`
export const dataUrl = (a, name) => `/data/${name}${stamp(a)}`

export const THEMES = {
  light: { label: '#ffffff', labelInk: '#006fb5', select: '#006fb5' },
  dark: { label: '#10151b', labelInk: '#6db6ee', select: '#6db6ee' },
}

export class Engine {
  constructor(canvas, atlas, onChange) {
    this.c = canvas
    this.ctx = canvas.getContext('2d')
    this.theme = THEMES.light
    this.wz = null
    this.a = atlas
    this.T = atlas.tile
    this.LV = atlas.levels
    this.have = atlas.tiles.map(l => new Set(l))
    this.cache = new Map()
    this.onChange = onChange
    this.cx = atlas.width / 2
    this.cy = atlas.height / 2
    this.s = 1
    this.minS = 0.02
    this.maxS = 8
    this.anim = null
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
    this.c.width = Math.round(r.width * this.dpr)
    this.c.height = Math.round(r.height * this.dpr)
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
    const from = { cx: this.cx, cy: this.cy, s: this.s }
    const dist = Math.hypot(cx - from.cx, cy - from.cy)
    const viewW = this.W / Math.min(from.s, s)
    const dip = arc ? Math.max(1, dist / viewW) : 1
    this.anim = { from, to: { cx, cy, s }, t0: performance.now(), ms, dip }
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

  tile(L, x, y) {
    const k = `${L}/${x}_${y}`
    let e = this.cache.get(k)
    if (e) {
      this.cache.delete(k)
      this.cache.set(k, e)
      return e.ok ? e.img : null
    }
    if (!this.have[L] || !this.have[L].has(`${x}_${y}`)) return null
    const img = new Image()
    img.decoding = 'async'
    e = { img, ok: false }
    img.onload = () => { e.ok = true; this.dirty = true }
    img.src = tileUrl(this.a, k)
    this.cache.set(k, e)
    if (this.cache.size > LRU_MAX) {
      const first = this.cache.keys().next().value
      this.cache.delete(first)
    }
    return null
  }

  level() {
    const d = this.s * this.dpr
    return Math.max(0, Math.min(this.LV - 1, Math.floor(Math.log2(1 / d) + 0.25)))
  }

  draw() {
    const { ctx, dpr, T } = this
    ctx.setTransform(1, 0, 0, 1, 0, 0)
    ctx.clearRect(0, 0, this.c.width, this.c.height)
    const L = this.level()
    const span = T * 2 ** L
    const d = this.s * dpr
    ctx.imageSmoothingEnabled = d * 2 ** L < 0.999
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
        const img = this.tile(L, tx, ty)
        if (img) { ctx.drawImage(img, X0, Y0, X1 - X0, Y1 - Y0); continue }
        if (!this.have[L].has(`${tx}_${ty}`)) continue
        // fallback: nearest loaded ancestor, cropped
        for (let up = 1; L + up < this.LV; up++) {
          const f = 2 ** up
          const ax = Math.floor(tx / f), ay = Math.floor(ty / f)
          const k = `${L + up}/${ax}_${ay}`
          const e = this.cache.get(k)
          if (e && e.ok) {
            const sub = T / f
            const was = ctx.imageSmoothingEnabled
            ctx.imageSmoothingEnabled = false
            ctx.drawImage(e.img, (tx - ax * f) * sub, (ty - ay * f) * sub, sub, sub, X0, Y0, X1 - X0, Y1 - Y0)
            ctx.imageSmoothingEnabled = was
            break
          }
          if (up === 1) this.tile(L + 1, ax, ay)
        }
      }
    }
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
    this.step(now)
    if (this.dirty) {
      this.dirty = false
      this.draw()
      this.onChange && this.onChange(this)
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
