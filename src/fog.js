// Ink fog around the canton. A tileable fBm texture is quantised to a few ink
// levels with an ordered dither, then drawn at 1/3 resolution and scaled up with
// nearest-neighbour, so the fog reads as pixel art like the map above it.
// It drifts slowly and moves with a little parallax when the map is panned.

const PX = 3 // CSS pixels per fog pixel
const N = 192 // texture size (tileable)

export const FOG = {
  light: { base: '#eef1f4', ink: [[255, 255, 255], [214, 221, 228]] },
  dark: { base: '#0c1015', ink: [[0, 0, 0], [30, 38, 48]] },
}

const BAYER = [0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5].map(v => (v + 0.5) / 16)

function hash(x, y, seed) {
  let h = (x * 374761393 + y * 668265263 + seed * 2147483647) | 0
  h = Math.imul(h ^ (h >>> 13), 1274126177)
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296
}

function fbm(seed, octaves, base) {
  const out = new Float32Array(N * N)
  let amp = 1, total = 0
  for (let o = 0; o < octaves; o++) {
    const g = base * 2 ** o // lattice cells across the tile; divides N for seamless wrap
    const cell = N / g
    for (let y = 0; y < N; y++) {
      const gy = y / cell, y0 = Math.floor(gy), ty = gy - y0, sy = ty * ty * (3 - 2 * ty)
      for (let x = 0; x < N; x++) {
        const gx = x / cell, x0 = Math.floor(gx), tx = gx - x0, sx = tx * tx * (3 - 2 * tx)
        const a = hash(x0 % g, y0 % g, seed + o), b = hash((x0 + 1) % g, y0 % g, seed + o)
        const c = hash(x0 % g, (y0 + 1) % g, seed + o), d = hash((x0 + 1) % g, (y0 + 1) % g, seed + o)
        out[y * N + x] += amp * ((a + (b - a) * sx) * (1 - sy) + (c + (d - c) * sx) * sy)
      }
    }
    total += amp
    amp *= 0.5
  }
  for (let i = 0; i < out.length; i++) out[i] /= total
  return out
}

// Quantise noise to 0, 1/3, 2/3 ink coverage with a 4x4 Bayer dither.
function layer(noise, rgb, lo, hi) {
  const c = document.createElement('canvas')
  c.width = c.height = N
  const ctx = c.getContext('2d')
  const img = ctx.createImageData(N, N)
  for (let y = 0; y < N; y++) {
    for (let x = 0; x < N; x++) {
      const v = Math.min(1, Math.max(0, (noise[y * N + x] - lo) / (hi - lo)))
      const level = Math.min(3, Math.floor(v * 3 + BAYER[(y & 3) * 4 + (x & 3)]))
      const i = (y * N + x) * 4
      img.data[i] = rgb[0]; img.data[i + 1] = rgb[1]; img.data[i + 2] = rgb[2]
      img.data[i + 3] = [0, 70, 150, 225][level]
    }
  }
  ctx.putImageData(img, 0, 0)
  return c
}

export class Fog {
  constructor(canvas) {
    this.c = canvas
    this.ctx = canvas.getContext('2d', { alpha: false })
    this.n1 = fbm(11, 4, 3)
    this.n2 = fbm(29, 4, 2)
    this.still = window.matchMedia('(prefers-reduced-motion: reduce)').matches
    this.ox = 0
    this.oy = 0
    this.setTheme('light')
    this.t0 = performance.now()
    this.loop = this.loop.bind(this)
    this.raf = requestAnimationFrame(this.loop)
  }

  setTheme(name) {
    const f = FOG[name]
    this.base = f.base
    this.l1 = layer(this.n1, f.ink[0], 0.42, 0.72)
    this.l2 = layer(this.n2, f.ink[1], 0.45, 0.75)
    this.p1 = this.ctx.createPattern(this.l1, 'repeat')
    this.p2 = this.ctx.createPattern(this.l2, 'repeat')
    this.force = true
  }

  resize(W, H) {
    this.c.width = Math.ceil(W / PX)
    this.c.height = Math.ceil(H / PX)
    this.force = true
  }

  // world offset in CSS pixels, from the map's centre and scale
  follow(cx, cy, s) {
    this.ox = -cx * s * 0.12
    this.oy = -cy * s * 0.12
    this.force = true
  }

  destroy() { cancelAnimationFrame(this.raf) }

  loop(now) {
    this.raf = requestAnimationFrame(this.loop)
    const t = this.still ? 0 : (now - this.t0) / 1000
    if (!this.force && (this.still || now - (this.last || 0) < 66)) return // ~15 fps drift is plenty
    this.last = now
    this.force = false
    const { ctx, c } = this
    ctx.setTransform(1, 0, 0, 1, 0, 0)
    ctx.fillStyle = this.base
    ctx.fillRect(0, 0, c.width, c.height)
    const draw = (p, x, y) => {
      ctx.setTransform(1, 0, 0, 1, ((x % N) + N) % N - N, ((y % N) + N) % N - N)
      ctx.fillStyle = p
      ctx.fillRect(0, 0, c.width + N, c.height + N)
    }
    draw(this.p2, this.ox / PX * 0.6 - t * 1.1, this.oy / PX * 0.6 + t * 0.35)
    draw(this.p1, this.ox / PX + t * 1.8, this.oy / PX - t * 0.6)
  }
}
