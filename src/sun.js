// Sun position over Zug and the look of the light it gives, from date and clock time.
// The tiles are baked under one sun (WSW, 38 degrees). Everything here changes how
// that bake is graded, not where its shadows fall.

export const LAT = 47.1724
export const LON = 8.5177
export const ZONE = 'Europe/Zurich'

const RAD = Math.PI / 180
const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x))
const smooth = (a, b, x) => { const t = clamp((x - a) / (b - a)); return t * t * (3 - 2 * t) }
const lerp = (a, b, t) => a + (b - a) * t

// ---------------------------------------------------------------- calendar and clock in Zug
const FMT = new Intl.DateTimeFormat('en-GB', {
  timeZone: ZONE, hourCycle: 'h23', year: 'numeric', month: 'numeric', day: 'numeric',
  hour: 'numeric', minute: 'numeric', second: 'numeric',
})

function wall(ms) {
  const o = {}
  for (const p of FMT.formatToParts(ms)) if (p.type !== 'literal') o[p.type] = +p.value
  return o
}

const dayOfYear = (y, m, d) => Math.round((Date.UTC(y, m - 1, d) - Date.UTC(y, 0, 1)) / 864e5) + 1

// The clock on the wall in Zug right now: { year, doy (1-366), min (minutes since midnight) }
export function zugNow(ms = Date.now()) {
  const w = wall(ms)
  return { year: w.year, doy: dayOfYear(w.year, w.month, w.day), min: w.hour * 60 + w.minute + w.second / 60 }
}

// UTC milliseconds of a wall-clock time in Zug (DST handled by the zone database)
export function zugToMs(year, doy, min) {
  const asUtc = Date.UTC(year, 0, doy, 0, 0) + Math.round(min * 6e4)
  const off = ms => { const w = wall(ms); return Date.UTC(w.year, w.month - 1, w.day, w.hour, w.minute, w.second) - Math.floor(ms / 1000) * 1000 }
  const ms0 = asUtc - off(asUtc)
  return asUtc - off(ms0)
}

export function dateLabel(year, doy, long = false) {
  return new Date(Date.UTC(year, 0, doy)).toLocaleDateString('en-GB', {
    timeZone: 'UTC', day: 'numeric', month: 'short', ...(long ? { weekday: 'short', year: 'numeric' } : {}),
  })
}

export const clockLabel = min => {
  const m = Math.floor(min) % 1440
  return `${String(Math.floor(m / 60)).padStart(2, '0')}:${String(m % 60).padStart(2, '0')}`
}

// ---------------------------------------------------------------- solar position (NOAA)
// Elevation and azimuth (degrees, clockwise from north) of the sun at a UTC instant.
export function sunAt(ms) {
  const jd = ms / 864e5 + 2440587.5
  const T = (jd - 2451545) / 36525
  const L0 = (280.46646 + T * (36000.76983 + T * 0.0003032)) % 360
  const M = 357.52911 + T * (35999.05029 - 0.0001537 * T)
  const e = 0.016708634 - T * (0.000042037 + 0.0000001267 * T)
  const Mr = M * RAD
  const C = Math.sin(Mr) * (1.914602 - T * (0.004817 + 0.000014 * T)) + Math.sin(2 * Mr) * (0.019993 - 0.000101 * T) + Math.sin(3 * Mr) * 0.000289
  const omega = 125.04 - 1934.136 * T
  const lambda = L0 + C - 0.00569 - 0.00478 * Math.sin(omega * RAD)
  const eps = 23 + (26 + (21.448 - T * (46.815 + T * (0.00059 - T * 0.001813))) / 60) / 60 + 0.00256 * Math.cos(omega * RAD)
  const decl = Math.asin(Math.sin(eps * RAD) * Math.sin(lambda * RAD))
  const y = Math.tan(eps * RAD / 2) ** 2
  const eq = 4 / RAD * (y * Math.sin(2 * L0 * RAD) - 2 * e * Math.sin(Mr) + 4 * e * y * Math.sin(Mr) * Math.cos(2 * L0 * RAD)
    - 0.5 * y * y * Math.sin(4 * L0 * RAD) - 1.25 * e * e * Math.sin(2 * Mr))
  const utcMin = ((ms / 6e4) % 1440 + 1440) % 1440
  const solar = ((utcMin + eq + 4 * LON) % 1440 + 1440) % 1440
  let ha = solar / 4 - 180
  if (ha < -180) ha += 360
  const lat = LAT * RAD
  const cosZ = clamp(Math.sin(lat) * Math.sin(decl) + Math.cos(lat) * Math.cos(decl) * Math.cos(ha * RAD), -1, 1)
  const zen = Math.acos(cosZ)
  let az = Math.acos(clamp((Math.sin(lat) * cosZ - Math.sin(decl)) / (Math.cos(lat) * Math.sin(zen) || 1e-9), -1, 1)) / RAD
  az = ha > 0 ? (az + 180) % 360 : (540 - az) % 360
  return { el: 90 - zen / RAD, az }
}

export const sunAtZug = (year, doy, min) => sunAt(zugToMs(year, doy, min))

// Sunrise and sunset in minutes after local midnight (null: sun never crosses, which Zug never sees)
export function riseSet(year, doy) {
  const el = m => sunAtZug(year, doy, m).el + 0.833
  let rise = null, set = null
  let prev = el(0)
  for (let m = 5; m <= 1440; m += 5) {
    const cur = el(m)
    if (prev < 0 && cur >= 0 && rise === null) rise = m - 5 + 5 * (-prev) / (cur - prev)
    if (prev >= 0 && cur < 0 && set === null) set = m - 5 + 5 * prev / (prev - cur)
    prev = cur
  }
  return { rise, set }
}

export const compass = az => ['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW'][Math.round(az / 45) % 8]

// ---------------------------------------------------------------- the look
// Tables are keyed by solar elevation. `sun` multiplies sunlit pixels, `amb` pixels in
// shade, both relative to the bake (the baked sun, 38 degrees, is the identity).
const SUN = [ // el, rgb
  [-1.2, [0, 0, 0]],
  [0, [0.78, 0.46, 0.32]],
  [1.5, [0.98, 0.62, 0.42]],
  [4, [1.04, 0.73, 0.49]],
  [10, [1.05, 0.85, 0.64]],
  [20, [1.03, 0.94, 0.85]],
  [38, [1, 1, 1]],
  [66, [1.08, 1.08, 1.06]],
]
const AMB = [
  [-18, [0.3, 0.38, 0.6]],
  [-12, [0.32, 0.41, 0.64]],
  [-6, [0.4, 0.48, 0.72]],
  [-2, [0.58, 0.58, 0.8]],
  [0, [0.72, 0.69, 0.86]],
  [4, [0.82, 0.82, 0.96]],
  [10, [0.9, 0.93, 1.03]],
  [20, [0.96, 0.99, 1.04]],
  [38, [1, 1, 1]],
  [66, [1.03, 1.04, 1.05]],
]
const FOG = [ // sky-grey outside the canton
  [-20, [12, 16, 21]],
  [-14, [18, 24, 36]],
  [-8, [58, 66, 94]],
  [-3, [168, 170, 196]],
  [1, [232, 214, 214]],
  [8, [240, 232, 230]],
  [20, [238, 241, 244]],
]
const SKY = [ // for the time track in the clock
  [-18, [11, 16, 36]],
  [-10, [22, 30, 70]],
  [-5, [52, 58, 112]],
  [-1, [150, 100, 140]],
  [1, [240, 140, 90]],
  [5, [252, 196, 128]],
  [12, [168, 208, 236]],
  [30, [110, 176, 236]],
]

function table(t, el) {
  if (el <= t[0][0]) return t[0][1]
  for (let i = 1; i < t.length; i++) {
    if (el <= t[i][0]) {
      const [e0, a] = t[i - 1], [e1, b] = t[i]
      const k = (el - e0) / (e1 - e0)
      return a.map((v, j) => lerp(v, b[j], k))
    }
  }
  return t[t.length - 1][1]
}

export const skyColor = el => table(SKY, el).map(Math.round)

// The grade for a solar elevation (degrees). Everything is relative to the bake.
export function look(el) {
  const sun = table(SUN, el)
  // direct light grows with the sine of the elevation (an eye adapts, so only part of it shows)
  const sunI = 1 + (0.67 + 0.535 * Math.sin(clamp(el, 0, 90) * RAD) - 1) * smooth(10, 25, el)
  const amb = table(AMB, el)
  const fog = table(FOG, el)
  const dark = 1 - smooth(-12, 4, el) // 1 at night, 0 by day
  return {
    el,
    sun: sun.map(v => v * sunI),
    amb,
    fog,
    dark,
    sat: 1 - 0.6 * smooth(6, -6, el),
    lights: smooth(3, -7, el), // lamps and windows come on through dusk
    night: el < -3,
  }
}

// Share of windows that are lit at a clock time (hours), by kind of building.
// Homes light up in the evening and again before work; offices follow the working day.
const HOME = [[0, 0.3], [1, 0.14], [3, 0.06], [5, 0.12], [6.5, 0.42], [8, 0.2], [10, 0.08], [15, 0.14], [17, 0.5], [19, 0.86], [21.5, 0.8], [23, 0.52], [24, 0.3]]
const WORK = [[0, 0.1], [4, 0.08], [6, 0.36], [8, 0.9], [12, 0.84], [17, 0.88], [19, 0.52], [21, 0.22], [23, 0.12], [24, 0.1]]

function profile(p, h) {
  for (let i = 1; i < p.length; i++) {
    if (h <= p[i][0]) {
      const [h0, a] = p[i - 1], [h1, b] = p[i]
      const t = smooth(0, 1, (h - h0) / (h1 - h0))
      return lerp(a, b, t)
    }
  }
  return p[p.length - 1][1]
}

export const occupancy = min => ({ home: profile(HOME, (min / 60) % 24), work: profile(WORK, (min / 60) % 24) })

// Everything the viewer needs for one setting of the clock.
export const skyAt = (year, doy, min) => ({ look: look(sunAtZug(year, doy, min).el), ...occupancy(min), min, year, doy })
