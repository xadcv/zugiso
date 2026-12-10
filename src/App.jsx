import { useEffect, useRef, useState, useCallback } from 'react'
import { Engine, Picker, THEMES, tileUrl, dataUrl } from './engine.js'
import { Fog, FOG } from './fog.js'
import Clock from './Clock.jsx'
import { zugNow, skyAt, look } from './sun.js'
import { klass } from './gwr.js'

const M_PER_PX = Math.SQRT1_2 / 2 // metres per level-0 pixel along the screen horizontal

function readHash() {
  const m = location.hash.match(/^#\/(\d+)\/(\d+)\/([\d.]+)/)
  return m ? { x: +m[1], y: +m[2], s: +m[3] } : null
}

export default function App() {
  const canvas = useRef(null)
  const overlay = useRef(null)
  const fogCanvas = useRef(null)
  const sky = useRef(null)
  const darkMq = useRef(null)
  const fog = useRef(null)
  const eng = useRef(null)
  const picker = useRef(null)
  const [atlas, setAtlas] = useState(null)
  const [view, setView] = useState({ s: 1, cx: 0, cy: 0, W: 1, H: 1 })
  const [sel, setSel] = useState(null)
  const [about, setAbout] = useState(false)
  const [note, setNote] = useState('')
  const noteTimer = useRef(0)
  const [panel, setPanel] = useState(() => window.innerWidth > 760 && window.innerHeight > 560)
  const [ready, setReady] = useState(false)
  const [graded, setGraded] = useState(false)

  // The hour decides the light on the map, the fog around it and the colour of the page.
  // Dark mode in the OS keeps the page and the fog dark at any hour.
  const applySky = useCallback(s => {
    if (s) sky.current = s
    s = sky.current
    const e = eng.current, f = fog.current
    if (!s || !e || !f) return
    const os = !!darkMq.current && darkMq.current.matches
    const ui = os || s.look.night ? 'dark' : 'light'
    const fogRgb = os ? FOG.dark.base : s.look.fog
    e.setMood({ sun: s.look.sun, amb: s.look.amb, sat: s.look.sat, moon: s.look.dark, lights: s.look.lights, home: s.home, work: s.work, min: s.min, year: s.year, doy: s.doy })
    f.setMood(fogRgb, os ? 1 : s.look.dark)
    if (e.theme !== THEMES[ui]) { e.theme = THEMES[ui]; e.drawOverlay() }
    const root = document.documentElement
    root.dataset.theme = ui
    const mid = s.look.sun.map((v, i) => Math.min(255, Math.max(90, Math.round(255 * (v + s.look.amb[i]) / 2))))
    root.style.setProperty('--fog', `rgb(${fogRgb.map(Math.round)})`)
    root.style.setProperty('--tint', `rgb(${mid})`)
    document.querySelector('meta[name="theme-color"]')?.setAttribute('content', `rgb(${fogRgb.map(Math.round)})`)
  }, [])

  useEffect(() => {
    // atlas.json holds the version of every other file, so it is always revalidated
    fetch('/data/atlas.json', { cache: 'no-cache' }).then(r => r.json()).then(setAtlas)
  }, [])

  useEffect(() => {
    if (!atlas) return
    let last = 0
    const f = new Fog(fogCanvas.current)
    fog.current = f
    const e = new Engine(canvas.current, atlas, en => {
      f.follow(en.cx, en.cy, en.s)
      setView({ s: en.s, cx: en.cx, cy: en.cy, W: en.W, H: en.H })
      const now = performance.now()
      if (now - last > 250 && !en.anim) {
        last = now
        history.replaceState(null, '', `#/${Math.round(en.cx)}/${Math.round(en.cy)}/${+en.s.toFixed(3)}`)
      }
    }, overlay.current)
    e.labels = atlas.places.filter(p => p.kind === 'municipality')
    const h = readHash()
    const zyt = atlas.places.find(p => p.name === 'Zytturm')
    const off = window.innerWidth > 760 ? 80 : 0
    if (h) { e.cx = h.x; e.cy = h.y; e.s = h.s } else { e.cx = zyt.x - off; e.cy = zyt.y - 70; e.s = 2 / e.dpr }
    e.clamp()
    eng.current = e
    window.__engine = e
    const dark = window.matchMedia('(prefers-color-scheme: dark)')
    darkMq.current = dark
    const theme = () => applySky()
    const now = zugNow()
    // without WebGL the map cannot be graded, so the page keeps to daylight
    applySky(sky.current || (e.light ? skyAt(now.year, now.doy, now.min) : { look: look(38), home: 0, work: 0 }))
    setGraded(!!e.light)
    dark.addEventListener('change', theme)
    const fit = () => { e.resize(); f.resize(e.W, e.H) }
    fit()
    const ro = new ResizeObserver(fit)
    ro.observe(canvas.current)
    // moving the window to a screen with another pixel density
    let dprQuery
    const watchDpr = () => {
      dprQuery = window.matchMedia(`(resolution: ${window.devicePixelRatio}dppx)`)
      dprQuery.addEventListener('change', onDpr, { once: true })
    }
    const onDpr = () => { fit(); watchDpr() }
    watchDpr()
    fetch(dataUrl(atlas, 'rails.json')).then(r => (r.ok ? r.json() : null)).then(d => { if (d && eng.current === e) e.setRails(d) }).catch(() => {})
    fetch(dataUrl(atlas, 'roads.json')).then(r => (r.ok ? r.json() : null)).then(d => { if (d && eng.current === e) e.setRoads(d) }).catch(() => {})
    fetch(dataUrl(atlas, 'market.json')).then(r => (r.ok ? r.json() : null)).then(d => { if (d && eng.current === e) e.setMarket(d) }).catch(() => {})
    fetch(dataUrl(atlas, 'signs.json')).then(r => (r.ok ? r.json() : null)).then(d => { if (d && eng.current === e) e.setSigns(d) }).catch(() => {})
    fetch(dataUrl(atlas, 'boats.json')).then(r => (r.ok ? r.json() : null)).then(d => { if (d && eng.current === e) e.setBoats(d) }).catch(() => {})
    fetch(dataUrl(atlas, 'buildings.json')).then(r => r.json()).then(rows => { picker.current = new Picker(rows); setReady(true) })
    return () => { ro.disconnect(); dark.removeEventListener('change', theme); dprQuery.removeEventListener('change', onDpr); e.destroy(); f.destroy() }
  }, [atlas, applySky])

  // pointer interaction: drag, inertia, pinch, wheel, click-to-pick
  useEffect(() => {
    const el = canvas.current
    if (!el || !atlas) return
    const pts = new Map()
    let moved = 0, vx = 0, vy = 0, lt = 0, inertia = 0, pinch = null, gesture = null
    const rel = ev => { const r = el.getBoundingClientRect(); return [ev.clientX - r.left, ev.clientY - r.top] }
    const down = ev => {
      el.setPointerCapture(ev.pointerId)
      pts.set(ev.pointerId, rel(ev))
      cancelAnimationFrame(inertia)
      moved = 0; vx = vy = 0; lt = performance.now()
      if (pts.size === 2) {
        const [a, b] = [...pts.values()]
        pinch = { d: Math.hypot(a[0] - b[0], a[1] - b[1]) }
      }
    }
    const move = ev => {
      if (!pts.has(ev.pointerId)) return
      const e = eng.current
      const p = rel(ev), q = pts.get(ev.pointerId)
      if (pts.size === 2 && pinch) {
        pts.set(ev.pointerId, p)
        const [a, b] = [...pts.values()]
        const d = Math.hypot(a[0] - b[0], a[1] - b[1])
        const mx = (a[0] + b[0]) / 2, my = (a[1] + b[1]) / 2
        e.zoomAt(mx, my, d / pinch.d)
        e.pan((p[0] - q[0]) / 2, (p[1] - q[1]) / 2)
        pinch.d = d
        moved += 10
        return
      }
      const dx = p[0] - q[0], dy = p[1] - q[1]
      moved += Math.abs(dx) + Math.abs(dy)
      const now = performance.now(), dt = Math.max(1, now - lt)
      vx = 0.8 * (dx / dt) + 0.2 * vx; vy = 0.8 * (dy / dt) + 0.2 * vy; lt = now
      e.pan(dx, dy)
      pts.set(ev.pointerId, p)
    }
    const up = ev => {
      if (!pts.has(ev.pointerId)) return
      const p = rel(ev)
      pts.delete(ev.pointerId)
      const e = eng.current
      if (pinch) { if (pts.size < 2) pinch = null; return }
      if (moved < 5) {
        const [wx, wy] = e.toWorld(p[0], p[1])
        const b = picker.current && picker.current.pick(wx, wy)
        e.sel = b; e.dirty = true
        setSel(b)
        return
      }
      if (performance.now() - lt > 60) return
      let ix = vx * 16, iy = vy * 16
      const glide = () => {
        ix *= 0.92; iy *= 0.92
        e.pan(ix, iy)
        if (Math.abs(ix) + Math.abs(iy) > 0.4) inertia = requestAnimationFrame(glide)
      }
      inertia = requestAnimationFrame(glide)
    }
    const wheel = ev => {
      ev.preventDefault()
      const e = eng.current
      const [x, y] = rel(ev)
      // ctrlKey: trackpad pinch in Chrome/Firefox/Edge; deltaMode 1: line-based wheels
      const k = ev.ctrlKey ? 0.012 : ev.deltaMode === 1 ? 0.05 : 0.0022
      const dy = Math.max(-240, Math.min(240, ev.deltaY))
      if (ev.ctrlKey) e.zoomAt(x, y, Math.exp(-dy * k))
      else e.wheelZoom(x, y, Math.exp(-dy * k))
    }
    const dbl = ev => {
      const [x, y] = rel(ev)
      const e = eng.current
      const f = ev.shiftKey ? 0.5 : 2
      const [wx, wy] = e.toWorld(x, y)
      const t = Math.min(e.maxS, Math.max(e.minS, e.s * f))
      e.animate(wx - (x - e.W / 2) / t, wy - (y - e.H / 2) / t, t, 300, false)
    }
    el.addEventListener('pointerdown', down)
    el.addEventListener('pointermove', move)
    el.addEventListener('pointerup', up)
    el.addEventListener('pointercancel', up)
    // Safari trackpad pinch
    const gStart = ev => { ev.preventDefault(); gesture = { scale: 1 } }
    const gChange = ev => {
      if (!gesture) return
      ev.preventDefault()
      const [x, y] = rel(ev)
      eng.current.zoomAt(x, y, ev.scale / gesture.scale)
      gesture.scale = ev.scale
    }
    const gEnd = ev => { ev.preventDefault(); gesture = null }
    el.addEventListener('wheel', wheel, { passive: false })
    el.addEventListener('dblclick', dbl)
    el.addEventListener('gesturestart', gStart)
    el.addEventListener('gesturechange', gChange)
    el.addEventListener('gestureend', gEnd)
    return () => {
      el.removeEventListener('pointerdown', down)
      el.removeEventListener('pointermove', move)
      el.removeEventListener('pointerup', up)
      el.removeEventListener('pointercancel', up)
      el.removeEventListener('wheel', wheel)
      el.removeEventListener('dblclick', dbl)
      el.removeEventListener('gesturestart', gStart)
      el.removeEventListener('gesturechange', gChange)
      el.removeEventListener('gestureend', gEnd)
    }
  }, [atlas])

  useEffect(() => {
    const key = ev => {
      if (ev.target.tagName === 'INPUT') return
      const e = eng.current
      if (!e) return
      const step = 160
      const m = { ArrowLeft: [step, 0], ArrowRight: [-step, 0], ArrowUp: [0, step], ArrowDown: [0, -step] }[ev.key]
      if (m) { e.animate(e.cx - m[0] / e.s, e.cy - m[1] / e.s, e.s, 200, false); ev.preventDefault() }
      if (ev.key === '+' || ev.key === '=') zoom(2)
      if (ev.key === '-') zoom(0.5)
      if (ev.key === 'Escape') { setAbout(false); e.sel = null; e.dirty = true; setSel(null) }
    }
    window.addEventListener('keydown', key)
    return () => window.removeEventListener('keydown', key)
  })

  // Trains are few and the default view holds no track: this flies to the nearest one and rides along.
  const findTrain = () => {
    const why = eng.current && eng.current.rideTrain()
    const msg = { loading: 'Trains are still loading', closed: 'No trains run between 00:00 and 05:00', none: 'No train in clear view just now' }[why] || ''
    clearTimeout(noteTimer.current)
    setNote(msg)
    if (msg) noteTimer.current = setTimeout(() => setNote(''), 3200)
  }

  const zoom = useCallback(f => {
    const e = eng.current
    if (!e) return
    const base = e.wz ? e.wz.t : e.s
    e.animate(e.cx, e.cy, Math.min(e.maxS, Math.max(e.minS, base * f)), 260, false)
  }, [])

  const go = p => {
    const e = eng.current
    e.flyTo(p.x, p.y - (p.kind === 'landmark' ? 40 : 0), (p.kind === 'landmark' ? 2 : 0.5) / e.dpr)
    if (window.innerWidth <= 760 || window.innerHeight <= 560) setPanel(false)
  }

  const fit = () => {
    const e = eng.current
    e.flyTo(atlas.width / 2, atlas.height / 2, e.minS / 0.9)
  }

  if (!atlas) return <div className="boot">Zug</div>

  const muni = atlas.places.filter(p => p.kind === 'municipality')
  const marks = atlas.places.filter(p => p.kind === 'landmark')

  // scale bar
  const mpp = M_PER_PX / view.s
  const nice = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000]
  const metres = nice.reduce((b, n) => (n / mpp <= 120 ? n : b), 1)
  const barW = metres / mpp
  const top = atlas.levels - 1
  const ow = atlas.width / 2 ** top, oh = atlas.height / 2 ** top
  const OW = view.W > 1100 ? 224 : 168, ok = OW / ow, OH = oh * ok
  const vr = {
    left: (view.cx - view.W / 2 / view.s) / atlas.width * OW,
    top: (view.cy - view.H / 2 / view.s) / atlas.height * OH,
    width: view.W / view.s / atlas.width * OW,
    height: view.H / view.s / atlas.height * OH,
  }

  return (
    <div className="app">
      <canvas ref={fogCanvas} className="fog" aria-hidden="true" />
      <canvas ref={canvas} className="map" tabIndex={0} aria-label="Isometric pixel map of the Canton of Zug" />
      <canvas ref={overlay} className="over" aria-hidden="true" />

      <header className="mast">
        <button className="mast-title" onClick={() => setPanel(v => !v)} aria-expanded={panel}>
          <span className="flag" aria-hidden="true" />
          <span className="wm"><b>Zug</b> <i>Isometrisch</i></span>
          <span className="chev" aria-hidden="true">{panel ? '–' : '+'}</span>
        </button>
        {panel && (
          <div className="mast-body">
            <p className="lede">The Canton of Zug, 238.7 km², drawn as pixel art from federal survey data. Every building, every tree.</p>
            <h2>Gemeinden</h2>
            <ol className="places cols">
              {muni.map((p, i) => (
                <li key={p.name}><button onClick={() => go(p)}><span className="n">{String(i + 1).padStart(2, '0')}</span>{p.name}</button></li>
              ))}
            </ol>
            <h2>Orte</h2>
            <ul className="places">
              {marks.map(p => (
                <li key={p.name}><button onClick={() => go(p)}>{p.name}<span className="d">{p.detail}</span></button></li>
              ))}
            </ul>
            <div className="mast-foot">
              <button onClick={fit}>Whole canton</button>
              <button onClick={() => setAbout(true)}>Method & sources</button>
            </div>
          </div>
        )}
      </header>

      {sel && (
        <aside className="card" aria-live="polite">
          <button className="x" onClick={() => { const e = eng.current; e.sel = null; e.dirty = true; setSel(null) }} aria-label="Close">×</button>
          <div className="kicker">{klass(sel[2])}</div>
          <h3>{sel[1] || (sel[0] ? `Building ${sel[0]}` : 'Unregistered structure')}</h3>
          <dl>
            <dt>Built</dt><dd>{sel[3] || '—'}</dd>
            <dt>Floors</dt><dd>{sel[4] || '—'}</dd>
            <dt>Height</dt><dd>{sel[5].toFixed(1)} m</dd>
            <dt>EGID</dt><dd>{sel[0] || '—'}</dd>
            <dt>LV95</dt><dd>{sel[6]} / {sel[7]}</dd>
          </dl>
          <div className="links">
            {sel[0] > 0 && <a href={`https://www.housing-stat.ch/de/query/egid.html?egid=${sel[0]}`} target="_blank" rel="noreferrer">GWR record ↗</a>}
            <a href={`https://map.geo.admin.ch/?lang=en&E=${sel[6]}&N=${sel[7]}&zoom=12&bgLayer=ch.swisstopo.swissimage`} target="_blank" rel="noreferrer">Aerial ↗</a>
          </div>
        </aside>
      )}

      <div className="hud">
        <div className="overview" style={{ width: OW, height: OH }}
          onClick={ev => {
            const r = ev.currentTarget.getBoundingClientRect()
            const e = eng.current
            e.flyTo((ev.clientX - r.left) / OW * atlas.width, (ev.clientY - r.top) / OH * atlas.height, e.s)
          }}>
          <img src={tileUrl(atlas, `${top}/0_0`)} alt="" style={{ width: 512 * ok, height: 512 * ok }} draggable={false} />
          <span className="vp" style={vr} />
        </div>
        {graded && <Clock width={Math.max(OW, 208)} onSky={applySky} startOpen={window.innerWidth > 760 && window.innerHeight > 700} />}
        {note && <div className="note" role="status">{note}</div>}
        <div className="ctrl">
          <div className="scale"><span style={{ width: barW }} /><em>{metres >= 1000 ? `${metres / 1000} km` : `${metres} m`}</em></div>
          <div className="north" title="North"><svg viewBox="0 0 20 20" aria-hidden="true"><path d="M10 3 L13 12 L10 10.5 L7 12 Z" transform="rotate(-63.4 10 10)" /></svg>N</div>
          {graded && (
            <button className={eng.current && eng.current.ride ? 'on' : ''} onClick={findTrain} aria-label="Find a train" title="Find a train and ride along">
              <svg viewBox="0 0 20 20" aria-hidden="true"><rect x="4.5" y="2.5" width="11" height="11.5" rx="2.2" /><path d="M4.5 8h11M7.5 17.5l1.4-3.5M12.5 17.5l-1.4-3.5" /><circle cx="7.3" cy="11.2" r=".6" /><circle cx="12.7" cy="11.2" r=".6" /></svg>
            </button>
          )}
          <button onClick={() => zoom(0.5)} aria-label="Zoom out">−</button>
          <button onClick={() => zoom(2)} aria-label="Zoom in">+</button>
        </div>
      </div>

      <footer className="attr">
        © <a href="https://www.swisstopo.admin.ch" target="_blank" rel="noreferrer">swisstopo</a>, Kanton Zug (AV), BFS (GWR), <a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noreferrer">OpenStreetMap</a> · Map <a href="https://github.com/xadcv/zugiso/blob/main/LICENSE-DATA.md" target="_blank" rel="noreferrer">CC BY 4.0</a> · Code <a href="https://github.com/xadcv/zugiso/blob/main/LICENSE" target="_blank" rel="noreferrer">MIT</a> · <a href="https://github.com/xadcv/zugiso" target="_blank" rel="noreferrer">GitHub</a>
      </footer>

      {!ready && <div className="loading">Loading 25,561 buildings…</div>}

      {about && (
        <div className="scrim" onClick={() => setAbout(false)}>
          <article className="about" onClick={ev => ev.stopPropagation()} role="dialog" aria-modal="true" aria-label="Method and sources">
            <button className="x" onClick={() => setAbout(false)} aria-label="Close">×</button>
            <h2>Method</h2>
            <p>No photograph is pasted on this map, and no model invented it. Every pixel is computed from Swiss federal and cantonal survey data, then drawn with a fixed 381-colour palette under one sun, from one camera.</p>
            <p>Buildings are the 25,561 swissBUILDINGS3D 3.0 solids in the canton, with real roof planes. Roof colours are read from SWISSIMAGE per roof plane, then snapped to the palette; solar panels are found square metre by square metre in the same image, so a partly covered roof shows its arrays. Façade colour and window rhythm are stylised from each building’s GWR class and construction year. A few landmarks follow photographs: the Bossard Arena’s bronze skin under the light grey edge of its roof, the bronze window bands of Uptown, the black grid and pale cyan glass of Park Tower, the Salesianum with its chapel tower, glasshouses and tennis court, Villa Unterer Frauenstein, and Coop City on Bundesplatz: frosted glass with its vertical lettering, lit after dark, mesh-hung boxes that cantilever over the shop fronts, and the flats on its roof; the Regierungsgebäude and the Hauptpost on the Postplatz, St. Jakob in Cham, Kloster Frauenthal with its red ridge turrets, and the see-through aviaries of the Ornithologischer Verein Zug. Newer façades have their window grid measured on photographs: Johnson &amp; Johnson, the Metalli with its glass vault, the OPUS buildings on the Siemens site, the Zug-Schleife, the Untermüli, Quadrolith, Partners Group in Zug and its campus in Baar, the V-ZUG works and the Papieri in Cham. St. Oswald has its copper skirt and slate needle; the renovated Strandbad its larch arc and sandy bay; the Bootshafen 208 boats; the Artherstrasse boathouse its spired turret; Walchwil its road galleries under two houses, the Rigiblick houses and the Hörndli halt; the Röhrliberg in Cham its red 400 m track; and the Golfpark Holzhäusern its striped fairways, greens, bunkers and flags, and its restaurant a cage of larch posts round glazed terraces. The 743,507 trees are individual crowns found in the swissSURFACE3D LiDAR canopy height model; species group and crown size come from the same scan. Land cover, roads, rail, walls and jetties come from the cantonal cadastral survey (AV); the same track lines route the trains.</p>
            <p>Projection: 2:1 dimetric, camera from the south-west at 30° elevation, 0.354 m per pixel. The sun stands in the west-south-west at 38°. Shadows come from a shadow map cast by every roof and tree crown.</p>
            <p>The clock follows the sun over Zug (47.17° N, 8.52° E, local time). It starts at the current time and date and changes the colour of sunlit and shaded pixels, the fog and the page. After dusk, windows and street lamps come on, more homes in the evening, more offices by day. The tiles were drawn under one fixed sun, so shadows keep their baked direction at every hour.</p>
            <p>Trains run on the survey’s track lines, lifted onto the terrain model, with tunnel stretches hidden and stops at the platforms of the stations they serve. They follow the SBB departure boards of a typical weekday at Zug and Rotkreuz: S1, S2, S5, S24, S26, IR 75, IR 70, IR 46, IC 2 and EC, plus some freight. S-Bahn trains turn round at their end station. None runs between 00:00 and 05:00. The train button beside the zoom keys flies to the nearest one and follows it until you drag the map. Their models are ray-cast at start-up from boxes, and take the same light as the tiles. Roofs and walls from the building survey hide a train where they stand between it and the camera, so trains pass under platform canopies.</p>
            <p>Road traffic drives the swissTLM3D street network: 598 km of streets with one-way carriageways, slip roads and roundabouts. How much of it there is follows the hour, with rush hours at 07:00 and 17:00 and almost nothing at 03:00, and the motorway and through roads carry the most. Cars follow the car ahead, stop at signals, give way at junctions and roundabouts, merge in turn and never drive into a junction they cannot leave, so no two vehicles pass through each other; lorries keep the night ban from 22:00 to 05:00. At Zug station, taxis queue on Dammstrasse, up to seven at the peaks, and buses wait in the forecourt between the tracks. Roofs, bridges and tree crowns hide the cars beneath them.</p>
            <p>From 19 November to 23 December the Zuger Weihnachtsmarkt stands on the Alpenquai: 57 huts along the promenade, the pavilion, the Lichtergarten, the carousel and the Elfendörfli, and the Fondue Chalet, placed after the organiser’s site plan on the surveyed promenade, clear of every tree trunk. Huts open and close at the market’s hours, garlands glow after dusk, and the carousel turns on Wednesday afternoons. Behind it, six fallow deer graze, walk and lie down in their park by Chamerstrasse all year, most active at dawn and dusk; they are drawn a quarter larger than life. Across the canton 184 cows, Braunvieh and Fleckvieh, graze in 26 pastures by farm buildings: out day and night from mid-April to mid-November, in winter from 09:30 to 16:00 only.</p>
            <p>The lake ships of the SGZ run on their timetable: MS Zug on the daily courses from April to October, MS Rigi, dressed with flags, on summer Sundays, and in winter the event cruises (the Christmas apéro of MS Schwan, the Lichterschiff, brunch, fondue and New Year’s Eve). Their courses are routed over the lake, clear of the shore and through the Kiemen narrows; out of service they lie at the Bahnhofsteg and at Schützenmatt with their saloons dark. At 06:00 and 18:00 every day two six-seat shells of the See-Club Zug row from the harbour to the Eielen islet off Walchwil and back, at 2:00 per 500 m.</p>
            <h2>Sources</h2>
            <ul>
              <li>swisstopo: swissBUILDINGS3D 3.0, swissALTI3D (also for track and road heights), swissSURFACE3D, SWISSIMAGE 10 cm, swissTLM3D roads and railways, swissBATHY3D (OGD)</li>
              <li>Kanton Zug via geodienste.ch: Amtliche Vermessung DM.01-AV-CH (OGD)</li>
              <li>BFS: Eidg. Gebäude- und Wohnungsregister (GWR)</li>
              <li>© <a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noreferrer">OpenStreetMap</a> contributors (ODbL): the deer park, the trees on the Alpenquai, the Salesianum tennis court, the outline of the Zugersee, the platforms of Zug station, the motorway lanes and signs, the Hörndli halt in Walchwil, the Röhrliberg track and pitch in Cham and the Golfpark Holzhäusern</li>
              <li>Zuger Weihnachtsmarkt: site plan and opening hours (zugerweihnachtsmarkt.ch)</li>
              <li>Schifffahrtsgesellschaft für den Zugersee: timetable 2027 and event calendar (zugersee-schifffahrt.ch); pier positions from the SBB stop places</li>
            </ul>
            <h2>Licence</h2>
            <p>Map tiles: CC BY 4.0, with the source notices above. Code: MIT. The Zug flag is a public emblem and is covered by neither licence. This is not an official product of the Canton of Zug. <a href="https://github.com/xadcv/zugiso" target="_blank" rel="noreferrer">Source on GitHub</a>.</p>
            <p className="small">Click any building for its register entry. Drag to pan, scroll or pinch to zoom.</p>
          </article>
        </div>
      )}
    </div>
  )
}
