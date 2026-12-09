// Motorway signs on the A4 and the A14: the lettering of the boards that face the camera. The tiles draw the
// gantries, posts and boards (pipeline/motorway.py); at close zoom this overlay writes on them what the
// boards say, as signs.json gives it from OpenStreetMap: destinations white on green (a blue field for
// a main road), the motorway number white on red, the exit or junction number black on a white plate
// under the board (SSV 4.59), a down arrow over the middle of each lane on gantry boards (Einspurtafeln).
//
// A board is a plane: its x axis runs to the right as seen from the front (u in the ground plane),
// its y axis straight down. Both map to the screen linearly, so each board is drawn under one
// transform, in centimetres.

const GREEN = '#196640', BLUE = '#1d4a7c', RED = '#b0242a', DARK = '#15171b'
const FONT = '"Frutiger", "Helvetica Neue", Helvetica, Arial, sans-serif'
const MIN_PX = 20           // a board shorter than this on screen shows only what the tiles draw

export class Signs {
  constructor(data, proj) {
    this.proj = proj
    const { S, KH, XO, YO } = proj
    this.panels = (data.panels || []).map(p => ({
      ...p,
      X: S * (p.a - p.b) - XO,
      Y: -S / 2 * (p.a + p.b) - KH * p.z - YO,
      ex: [S * (p.ux - p.uy), -S / 2 * (p.ux + p.uy)],
    }))
    // far boards first
    this.panels.sort((p, q) => (q.a + q.b) - (p.a + p.b))
  }

  // ctx in device pixels; ox, oy: screen position of world pixel (0, 0); d: device pixels per world pixel
  draw(ctx, ox, oy, d, W, H, mood) {
    const { KH } = this.proj
    const sun = mood && mood.sun ? (mood.sun[0] + mood.sun[1] + mood.sun[2]) / 3 : 1
    const amb = mood && mood.amb ? (mood.amb[0] + mood.amb[1] + mood.amb[2]) / 3 : 1
    const dim = 1 - Math.max(0.3, Math.min(1, 0.55 * sun + 0.45 * amb))
    for (const p of this.panels) {
      if (p.h * KH * d < MIN_PX) continue
      const sx = ox + p.X * d, sy = oy + p.Y * d
      const r = (p.w + p.h) * KH * d
      if (sx < -r || sy < -r || sx > W + r || sy > H + r) continue
      const k = d / 100
      ctx.setTransform(p.ex[0] * k, p.ex[1] * k, 0, KH * k, sx, sy)
      board(ctx, p)
      if (dim > 0.01) {
        ctx.fillStyle = `rgba(8, 12, 26, ${dim.toFixed(3)})`
        ctx.fillRect(-p.w * 50 - 2, -p.h * 50 - 2, p.w * 100 + 4, p.h * 100 + (p.num ? 80 : 4))
      }
    }
    ctx.setTransform(1, 0, 0, 1, 0, 0)
  }
}

function board(ctx, p) {
  const w = p.w * 100, h = p.h * 100, x0 = -w / 2, y0 = -h / 2
  if (p.kind === 'lane') {
    ctx.fillStyle = DARK
    ctx.fillRect(x0, y0, w, h)
    ctx.strokeStyle = '#3fd27a'
    ctx.fillStyle = '#3fd27a'
    arrow(ctx, 0, y0 + 18, y0 + h - 16, 22, 9)
    return
  }
  ctx.fillStyle = p.bg === 'blue' ? BLUE : p.bg === 'dark' ? DARK : GREEN
  ctx.fillRect(x0, y0, w, h)
  if (p.kind === 'vms') return
  ctx.strokeStyle = '#f4f4ee'
  ctx.lineWidth = 6
  ctx.strokeRect(x0 + 9, y0 + 9, w - 18, h - 18)
  ctx.fillStyle = '#f4f4ee'
  ctx.textBaseline = 'alphabetic'
  if (p.kind === 'gore') {
    ctx.font = `700 40px ${FONT}`
    ctx.textAlign = 'left'
    ctx.fillText(p.rows[0] || 'Ausfahrt', x0 + 26, 14)
    ctx.lineWidth = 9
    ctx.beginPath()
    ctx.moveTo(w / 2 - 70, 26)
    ctx.lineTo(w / 2 - 30, -14)
    ctx.stroke()
    ctx.beginPath()
    ctx.moveTo(w / 2 - 22, -22)
    ctx.lineTo(w / 2 - 54, -18)
    ctx.lineTo(w / 2 - 26, 10)
    ctx.closePath()
    ctx.fill()
    return
  }
  ctx.textAlign = 'left'
  const shieldW = p.shield ? 78 : 0
  let y = y0 + 58
  for (const t of p.rows) {
    let fs = 44
    ctx.font = `700 ${fs}px ${FONT}`
    const room = w - 60 - shieldW
    const tw = ctx.measureText(t).width
    if (tw > room) {
      fs = Math.max(26, fs * room / tw)
      ctx.font = `700 ${fs}px ${FONT}`
    }
    ctx.fillText(t, x0 + 28, y)
    y += 62
  }
  if (p.shield) {
    const sx = x0 + w - 24 - 70, sy = y0 + 22
    ctx.fillStyle = RED
    round(ctx, sx, sy, 70, 46, 7)
    ctx.fill()
    ctx.strokeStyle = '#f4f4ee'
    ctx.lineWidth = 3
    ctx.stroke()
    ctx.fillStyle = '#f4f4ee'
    ctx.font = `700 ${p.shield.length > 3 ? 24 : 32}px ${FONT}`
    ctx.textAlign = 'center'
    ctx.fillText(p.shield, sx + 35, sy + 35)
    ctx.textAlign = 'left'
  }
  if (p.arrows && p.arrows.length) {
    ctx.fillStyle = '#f4f4ee'
    ctx.strokeStyle = '#f4f4ee'
    for (const ax of p.arrows) arrow(ctx, ax * 100, y0 + h - 62, y0 + h - 16, 20, 7)
  }
  if (p.dist) {
    ctx.font = `700 34px ${FONT}`
    ctx.textAlign = 'right'
    ctx.fillText(p.dist, x0 + w - 28, y0 + h - 22)
    ctx.textAlign = 'left'
  }
  if (p.num) plate(ctx, x0 + w - 140, y0 + h + 6, p.num)
}

// down arrow centred on x, from y0 to y1, head half-width hw, shaft width sw
function arrow(ctx, x, y0, y1, hw, sw) {
  ctx.lineWidth = sw
  ctx.beginPath()
  ctx.moveTo(x, y0)
  ctx.lineTo(x, y1 - hw)
  ctx.stroke()
  ctx.beginPath()
  ctx.moveTo(x - hw, y1 - hw * 1.1)
  ctx.lineTo(x + hw, y1 - hw * 1.1)
  ctx.lineTo(x, y1)
  ctx.closePath()
  ctx.fill()
}

// the exit (4.59) or junction (4.59.1) number plate: black symbol and number on white
function plate(ctx, x, y, num) {
  ctx.fillStyle = '#f4f4ee'
  ctx.fillRect(x, y, 128, 60)
  ctx.strokeStyle = '#111'
  ctx.fillStyle = '#111'
  ctx.lineWidth = 5
  ctx.beginPath()
  if (num.k === 'verz') {
    ctx.moveTo(x + 30, y + 50); ctx.lineTo(x + 30, y + 30)
    ctx.moveTo(x + 30, y + 30); ctx.lineTo(x + 16, y + 12)
    ctx.moveTo(x + 30, y + 30); ctx.lineTo(x + 44, y + 12)
  } else {
    ctx.moveTo(x + 22, y + 50); ctx.lineTo(x + 22, y + 10)
    ctx.moveTo(x + 22, y + 34); ctx.lineTo(x + 42, y + 14)
  }
  ctx.stroke()
  ctx.font = `700 38px ${FONT}`
  ctx.textAlign = 'center'
  ctx.textBaseline = 'alphabetic'
  ctx.fillText(num.t, x + 88, y + 45)
  ctx.textAlign = 'left'
}

function round(ctx, x, y, w, h, r) {
  ctx.beginPath()
  ctx.moveTo(x + r, y)
  ctx.arcTo(x + w, y, x + w, y + h, r)
  ctx.arcTo(x + w, y + h, x, y + h, r)
  ctx.arcTo(x, y + h, x, y, r)
  ctx.arcTo(x, y, x + w, y, r)
  ctx.closePath()
}
