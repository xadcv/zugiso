import { useEffect, useMemo, useState } from 'react'
import { zugNow, sunAtZug, riseSet, look, occupancy, dateLabel, clockLabel, compass, skyColor } from './sun.js'

const PLAY = 150 // minutes of clock time per second while playing: a day in under ten seconds
const MONTHS = [1, 32, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335] // first day of each month

const rgb = c => `rgb(${c[0]},${c[1]},${c[2]})`

function Icon({ el }) {
  if (el < -6) return (
    <svg viewBox="0 0 16 16" aria-hidden="true"><path d="M10.5 2.2A6 6 0 1 0 13.8 10 5 5 0 0 1 10.5 2.2Z" /></svg>
  )
  if (el < 6) return (
    <svg viewBox="0 0 16 16" aria-hidden="true">
      <path d="M4 11a4 4 0 0 1 8 0Z" />
      <path d="M1 13.5h14M8 3v2.4M3.2 6l1.7 1.7M12.8 6l-1.7 1.7" className="st" />
    </svg>
  )
  return (
    <svg viewBox="0 0 16 16" aria-hidden="true">
      <circle cx="8" cy="8" r="3.2" />
      <path d="M8 1.5v2M8 12.5v2M1.5 8h2M12.5 8h2M3.4 3.4l1.4 1.4M11.2 11.2l1.4 1.4M3.4 12.6l1.4-1.4M11.2 4.8l1.4-1.4" className="st" />
    </svg>
  )
}

// Time of day and day of year in Zug. Starts at the clock on the wall in Zug, follows it
// until the user moves a slider, and reports the sky for each setting through onSky.
export default function Clock({ width, onSky, startOpen }) {
  const [t, setT] = useState(() => ({ ...zugNow(), live: true }))
  const [open, setOpen] = useState(startOpen)
  const [play, setPlay] = useState(false)

  useEffect(() => {
    if (!t.live) return
    const id = setInterval(() => setT({ ...zugNow(), live: true }), 15000)
    return () => clearInterval(id)
  }, [t.live])

  useEffect(() => {
    if (!play) return
    let raf, last = performance.now()
    const step = now => {
      const dt = Math.min(0.1, (now - last) / 1000)
      last = now
      setT(p => ({ ...p, live: false, min: (p.min + dt * PLAY) % 1440 }))
      raf = requestAnimationFrame(step)
    }
    raf = requestAnimationFrame(step)
    return () => cancelAnimationFrame(raf)
  }, [play])

  const sun = useMemo(() => sunAtZug(t.year, t.doy, t.min), [t.year, t.doy, t.min])
  const rs = useMemo(() => riseSet(t.year, t.doy), [t.year, t.doy])
  const sky = useMemo(() => ({ look: look(sun.el), ...occupancy(t.min), min: t.min, year: t.year, doy: t.doy }), [sun.el, t.min, t.year, t.doy])
  useEffect(() => { onSky(sky) }, [sky, onSky])

  // the time track shows the day: where it is night, where the sun is low
  const dayTrack = useMemo(() => {
    const stops = []
    for (let m = 0; m <= 1440; m += 30) stops.push(`${rgb(skyColor(sunAtZug(t.year, t.doy, Math.min(m, 1439)).el))} ${(m / 14.4).toFixed(2)}%`)
    return `linear-gradient(90deg, ${stops.join(',')})`
  }, [t.year, t.doy])
  const yearTrack = useMemo(() => {
    const stops = []
    for (let d = 1; d <= 365; d += 12) {
      const e = sunAtZug(t.year, d, 720).el // noon elevation: 19 degrees in winter, 66 in summer
      const k = Math.min(1, Math.max(0, (e - 19) / 47))
      stops.push(`rgb(${Math.round(120 + 130 * k)},${Math.round(150 + 50 * k)},${Math.round(200 - 90 * k)}) ${((d - 1) / 3.64).toFixed(1)}%`)
    }
    return `linear-gradient(90deg, ${stops.join(',')})`
  }, [t.year])

  const el = Math.round(sun.el)
  const state = sun.el < -12 ? 'Night' : sun.el < 0 ? (t.min < 720 ? 'Dawn' : 'Dusk') : ''
  const sunLine = sun.el < 0 ? `${state} · sun −${Math.abs(el)}°` : `Sun ${el}° ${compass(sun.az)}`

  return (
    <div className="clock" style={{ width }}>
      <div className="clock-bar">
        <button className="clock-main" onClick={() => setOpen(o => !o)} aria-expanded={open}
          title={`${dateLabel(t.year, t.doy, true)}, Zug local time. ${open ? 'Hide' : 'Show'} the sliders.`}>
          <Icon el={sun.el} />
          <span className="ct">{clockLabel(t.min)}</span>
          <span className="cd">{dateLabel(t.year, t.doy)}</span>
        </button>
        <button className="clock-now" disabled={t.live} onClick={() => { setPlay(false); setT({ ...zugNow(), live: true }) }}
          title="Jump to the current date and time in Zug">Now</button>
        <button className="clock-play" aria-pressed={play} aria-label={play ? 'Pause the day' : 'Play a day'}
          title={play ? 'Pause' : 'Play the day'} onClick={() => setPlay(p => !p)}>
          {play
            ? <svg viewBox="0 0 16 16" aria-hidden="true"><path d="M4 3h3v10H4zM9 3h3v10H9z" /></svg>
            : <svg viewBox="0 0 16 16" aria-hidden="true"><path d="M4.5 2.6 13 8l-8.5 5.4z" /></svg>}
        </button>
      </div>
      {open && (
        <div className="clock-body">
          <label>
            <span>Time</span>
            <input type="range" min="0" max="1439" step="1" value={Math.floor(t.min)} style={{ '--track': dayTrack }}
              aria-label="Time of day in Zug" aria-valuetext={clockLabel(t.min)}
              onChange={e => { setPlay(false); setT(p => ({ ...p, live: false, min: +e.target.value })) }} />
          </label>
          <label>
            <span>Day</span>
            <input type="range" min="1" max="365" step="1" value={Math.min(365, t.doy)} style={{ '--track': yearTrack }}
              aria-label="Day of the year" aria-valuetext={dateLabel(t.year, t.doy, true)}
              onChange={e => setT(p => ({ ...p, live: false, doy: +e.target.value }))} />
            <span className="months" aria-hidden="true">{MONTHS.map(d => <i key={d} style={{ left: `${(d - 1) / 3.64}%` }} />)}</span>
          </label>
          <p className="clock-sun">
            <span>{sunLine}</span>
            <span>↑ {rs.rise == null ? '–' : clockLabel(rs.rise)}  ↓ {rs.set == null ? '–' : clockLabel(rs.set)}</span>
          </p>
        </div>
      )}
    </div>
  )
}
