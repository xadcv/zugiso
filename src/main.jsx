import { useEffect, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import {
  ArrowDownRight, ArrowLeft, ArrowRight, ArrowUpRight, Box, ChevronDown, Crosshair, Layers,
  Map, Minus, Plus, RotateCcw, X,
} from 'lucide-react'
import { canton, places } from './places'
import './style.css'

const firstPlace = places[0]
const initialFlags = { buildings: true, vegetation: true, boundary: true, inventory: false, aerial: false }
const initialView = { lon: firstPlace.lon, lat: firstPlace.lat, heading: Math.PI / 4, width: firstPlace.width, pitch: Math.asin(1 / Math.sqrt(3)) }
const initialState = { terrain: 'loading', buildings: 'loading', vegetation: 'loading', boundaries: 'loading', inventory: 'loading' }
const siteSources = [
  ['Buildings', 'swissBUILDINGS³D 3.0 Beta', 'https://www.swisstopo.admin.ch/en/landscape-model-swissbuildings3d-3-0-beta',
    'Photogrammetric roofs and building volumes. The November 2026 release introduced federal building IDs (EGID) for Zug. Capture dates vary. The models represent exterior geometry, with limited detail for features such as windows, façade materials and interiors.'],
  ['Vegetation', 'Federal 3D vegetation tiles', 'https://docs.geo.admin.ch/visualize-data/3d-tiles.html',
    'The federal vegetation layer represents tree and canopy positions as 3D models. Trees and crowns are generalized according to the source and view distance.'],
  ['Tree inventory', 'Canton of Zug · Geoinformation', 'https://zg.ch/de/planen-bauen/geoinformation/geoinformationen-nutzen/geoinformationen-von-a-bis-z',
    'The optional inventory layer shows 13,125 Cham and Zug records and 223 landscape trees from the cantonal K5 programme. The inventories cover specific trees and management programmes.'],
  ['Terrain and boundaries', 'Federal geodata services', 'https://www.swisstopo.admin.ch/en/geoservices-with-swisstopo-geodata',
    'Federal terrain meshes, the swisstopo topographic basemap, SWISSIMAGE aerial imagery and national administrative boundaries. Map attribution © swisstopo.'],
]

const layerOptions = [
  ['buildings', 'Buildings', 'building'],
  ['vegetation', 'Vegetation', 'vegetation'],
  ['boundary', 'Boundaries', 'boundary'],
  ['inventory', 'Tree inventory', 'inventory'],
]

function IconButton({ label, children, ...props }) {
  return <button className="icon-button" type="button" title={label} aria-label={label} {...props}>{children}</button>
}

function Sources({ dialogRef }) {
  return (
    <dialog ref={dialogRef} className="sources" onClick={event => {
      if (event.target === event.currentTarget) dialogRef.current.close()
    }}>
      <article>
        <header className="dialog-head">
          <h2>Sources & coverage</h2>
          <IconButton label="Close sources" onClick={() => dialogRef.current.close()}><X size={19} /></IconButton>
        </header>
        <p className="source-intro">The pixel-art map uses surveyed building geometry and mapped tree locations. Roof textures, façade patterns and canopy shading are illustrative. Switch to Aerial for the orthophoto basemap.</p>
        <div className="source-list">
          {siteSources.map(([type, name, url, detail]) => <section key={type}>
            <h3>{type}</h3>
            <a href={url} target="_blank" rel="noreferrer">{name} <ArrowUpRight size={13} /></a>
            <p>{detail}</p>
          </section>)}
        </div>
      </article>
    </dialog>
  )
}

function Atlas() {
  const [place, setPlace] = useState(firstPlace)
  const [flags, setFlags] = useState(initialFlags)
  const [view, setView] = useState(initialView)
  const [availability, setAvailability] = useState(initialState)
  const [selection, setSelection] = useState(null)
  const [error, setError] = useState(false)
  const [directoryOpen, setDirectoryOpen] = useState(false)
  const [layersOpen, setLayersOpen] = useState(false)
  const canvas = useRef(null)
  const credits = useRef(null)
  const controller = useRef(null)
  const sources = useRef(null)
  const pending = useRef({ place: firstPlace, flags: initialFlags })

  useEffect(() => {
    let mounted = true
    import('./atlas').then(({ createAtlas }) => {
      if (!mounted) return
      const atlas = createAtlas(canvas.current, credits.current, setView, setSelection, setAvailability)
      controller.current = atlas
      if (pending.current.place !== firstPlace) atlas.go(pending.current.place)
      if (pending.current.flags !== initialFlags) atlas.setFlags(pending.current.flags)
    }).catch(cause => {
      console.error(cause)
      if (mounted) setError(true)
    })
    return () => {
      mounted = false
      controller.current?.destroy()
      controller.current = null
    }
  }, [])

  const topDown = view.pitch > 1.55
  const metresPerPixel = view.width / (canvas.current?.clientWidth || 1000)
  const proposedScale = metresPerPixel * 92
  const exponent = 10 ** Math.floor(Math.log10(proposedScale))
  const scale = [1, 2, 5, 10].map(v => v * exponent).findLast(value => value <= proposedScale) || exponent

  function go(target) {
    pending.current.place = target
    controller.current?.go(target)
    setPlace(target)
    setDirectoryOpen(false)
  }

  function toggle(key) {
    const next = { ...flags, [key]: !flags[key] }
    pending.current.flags = next
    setFlags(next)
    controller.current?.setFlags({ [key]: next[key] })
  }

  const issues = Object.entries(availability)
    .filter(([key, value]) => (
      (value === 'error' || value === 'partial')
      && (key !== 'inventory' || flags.inventory)
      && (key !== 'vegetation' || flags.vegetation)
      && (key !== 'buildings' || flags.buildings)
      && (key !== 'boundaries' || flags.boundary)
    ))
    .map(([key]) => key === 'inventory' ? 'tree inventory' : key)

  return (
    <div className="atlas">
      <header className="masthead">
        <a className="wordmark" href="/" aria-label="Zug Isometric home"><span className="flag-mark" aria-hidden="true" /> <span>Zug Isometric</span></a>
        <nav aria-label="Atlas">
          <button type="button" onClick={() => go(canton)} className={place.id === canton.id ? 'active-nav' : ''}>Canton overview <ArrowUpRight size={15} /></button>
          <button type="button" onClick={() => sources.current.showModal()}>Sources <ArrowUpRight size={15} /></button>
        </nav>
      </header>
      <main className="workspace">
        <aside className="sidebar" aria-label="Places and map layers">
          <section className="introduction">
            <h1>Kanton<br className="desktop-break" /> Zug<span>.</span></h1>
            <p>An isometric atlas of Zug’s eleven municipalities.</p>
          </section>
          <section className={'directory ' + (directoryOpen ? 'open' : '')}>
            <h2>Municipalities</h2>
            <button type="button" className="directory-toggle" aria-expanded={directoryOpen} aria-controls="municipal-list" onClick={() => setDirectoryOpen(!directoryOpen)}>
              <span>{place.name}</span><ChevronDown size={17} />
            </button>
            <ul id="municipal-list">
              {places.map(item => (
                <li key={item.id}>
                  <button type="button" onClick={() => go(item)} aria-current={place.id === item.id ? 'location' : undefined}>
                    <span>{item.name}</span>
                    {place.id === item.id ? <ArrowDownRight size={15} /> : <ArrowRight size={15} />}
                  </button>
                </li>
              ))}
            </ul>
          </section>
          <section className={'layer-panel ' + (layersOpen ? 'open' : '')}>
            <h2>Layers</h2>
            <button type="button" className="mobile-layers icon-button" title="Map layers" aria-label="Map layers" aria-expanded={layersOpen} aria-controls="layer-controls" onClick={() => setLayersOpen(!layersOpen)}>
              <Layers size={17} />
            </button>
            <div className="layer-controls" id="layer-controls">
              {layerOptions.map(([key, name, swatch]) => <label className="check-row" key={key}>
                <input type="checkbox" checked={flags[key]} onChange={() => toggle(key)} />
                <span className={'key-icon ' + swatch} aria-hidden="true" />
                <span>{name}</span>
              </label>)}
            </div>
          </section>
        </aside>

        <section className="map" aria-label="Interactive 3D map of Zug">
          <canvas tabIndex={0} ref={canvas} aria-label="3D map. Drag or use arrow keys to pan. Use plus and minus to zoom, and Q and E to rotate." />
          <div className="map-top">
            <div className="map-title"><span className="index-tick" /><div><strong>{place.name}</strong><small>{place.detail || 'All municipalities'}</small></div></div>
            <div className="segmented" role="group" aria-label="Basemap">
              <button type="button" aria-pressed={!flags.aerial} onClick={() => flags.aerial && toggle('aerial')}>Map</button>
              <button type="button" aria-pressed={flags.aerial} onClick={() => !flags.aerial && toggle('aerial')}>Aerial</button>
            </div>
          </div>
          {flags.buildings && !error && availability.buildings === 'loading' && (
            <div className="map-status" role="status"><span className="loading-dot" /> Loading 3D map</div>
          )}
          {error && <div className="map-status map-error" role="alert">The 3D map requires WebGL 2. <button onClick={() => location.reload()}>Retry</button></div>}
          {!error && issues.length > 0 && <div className="network-note" role="status">Some map data unavailable · {issues.join(', ')}</div>}
          {flags.inventory && view.width >= 7800 && <div className="network-note inventory-note" role="status">Zoom in to see registered trees</div>}
          {selection && (
            <aside className="inspector" aria-live="polite">
              <div className="inspector-heading">
                <h2>{selection.title}</h2>
                <IconButton label="Clear selection" onClick={() => controller.current?.clearSelection()}><X size={17} /></IconButton>
              </div>
              <dl>{selection.rows.map(([name, value]) => <div key={name}><dt>{name}</dt><dd>{value}</dd></div>)}</dl>
            </aside>
          )}

          <div className="map-controls" aria-label="Map controls">
            <button type="button" className="north icon-button" title="Rotate 45°" aria-label="Rotate map 45 degrees" onClick={() => controller.current?.rotate(Math.PI / 4)}>
              <span>N</span><svg viewBox="0 0 24 24" width="21" height="21" aria-hidden="true" style={{ transform: 'rotate(' + (-view.heading) + 'rad)' }}>
                <path d="M12 2l6.5 18-6.5-4-6.5 4L12 2Z" fill="currentColor" />
                <path d="M12 2v14l6.5 4L12 2Z" fill="#9b9b91" />
              </svg>
            </button>
            <div className="control-group">
              <IconButton label="Zoom in" onClick={() => controller.current?.zoom(0.70)}><Plus size={19} /></IconButton>
              <IconButton label="Zoom out" onClick={() => controller.current?.zoom(1 / 0.70)}><Minus size={19} /></IconButton>
            </div>
            <div className="control-group">
              <IconButton label={topDown ? 'Isometric view' : 'Top-down view'} aria-pressed={topDown} onClick={() => controller.current?.overhead()}>{topDown ? <Box size={18} /> : <Map size={18} />}</IconButton>
              <IconButton label="Reset view" onClick={() => controller.current?.reset()}><RotateCcw size={18} /></IconButton>
            </div>
          </div>

          <div className="map-bottom">
            <div className="scale"><div style={{ width: scale / metresPerPixel }} />{scale >= 1000 ? scale / 1000 + ' km' : scale + ' m'}</div>
            <div className="map-credits">
              <div ref={credits} />
              {flags.inventory && <a href={siteSources[2][2]} target="_blank" rel="noreferrer">Canton of Zug</a>}
              <a href="https://www.swisstopo.admin.ch/en/terms-of-use-free-geodata-and-geoservices" target="_blank" rel="noreferrer">© swisstopo</a>
            </div>
          </div>
        </section>
      </main>
      <footer className="statusbar">
        <span className="coord"><Crosshair size={13} /> {view.lat.toFixed(5)}° N <span> / </span> {view.lon.toFixed(5)}° E</span>
        <span className="map-help">Drag to pan · Scroll to zoom · Click a building to inspect</span>
        <span className="projection">{topDown ? 'TOP DOWN' : 'ISOMETRIC'}</span>
      </footer>
      <Sources dialogRef={sources} />
    </div>
  )
}

createRoot(document.getElementById('root')).render(<Atlas />)
