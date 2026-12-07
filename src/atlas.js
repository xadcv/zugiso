import {
  BillboardCollection, Cartesian2, Cartesian3, Cartographic, Cesium3DTileset,
  CesiumTerrainProvider, Color, Credit, CreditDisplay, DirectionalLight, DistanceDisplayCondition, Globe, GroundPolylineGeometry,
  GroundPolylinePrimitive, HeadingPitchRange, HeightReference, ImageryLayer, LabelCollection, LabelStyle,
  Math as CesiumMath, Matrix4, PolylineColorAppearance, ColorGeometryInstanceAttribute, GeometryInstance,
  OrthographicFrustum, Rectangle, Scene, Transforms, UrlTemplateImageryProvider, VerticalOrigin,
} from 'cesium'
import { canton, places } from './places'
import { createPixelArt } from './pixelArt'

const tiles = 'https://3d.geo.admin.ch'
const buildingsUrl = tiles + '/ch.swisstopo.swissbuildings3d.3d/v1/20261116/tileset.json'
const vegetationUrl = tiles + '/ch.swisstopo.vegetation.3d/v1/tileset.json'
const terrainUrl = tiles + '/ch.swisstopo.terrain.3d/v1'
const mapTiles = 'https://wmts.geo.admin.ch/1.0.0/'
const pitch = Math.asin(1 / Math.sqrt(3))
const startHeading = Math.PI / 4
const number = new Intl.NumberFormat('en-CH', { maximumFractionDigits: 1 })

function imagery(layer, extension, options) {
  const provider = new UrlTemplateImageryProvider({
    url: mapTiles + layer + '/default/current/3857/{z}/{x}/{y}.' + extension,
    minimumLevel: 8,
    maximumLevel: 19,
    rectangle: Rectangle.fromDegrees(8.15, 46.90, 8.93, 47.39),
  })
  return new ImageryLayer(provider, options)
}

function makeTreeMarker() {
  const canvas = document.createElement('canvas')
  canvas.width = canvas.height = 24
  const context = canvas.getContext('2d')
  context.beginPath()
  context.arc(12, 12, 8, 0, Math.PI * 2)
  context.fillStyle = '#35553a'
  context.fill()
  context.strokeStyle = '#fffef8'
  context.lineWidth = 3
  context.stroke()
  return canvas
}

function addLine(primitives, polygons, color, width) {
  const instances = polygons.flatMap(polygon => polygon.map(ring => new GeometryInstance({
    geometry: new GroundPolylineGeometry({
      positions: Cartesian3.fromDegreesArray(ring.flatMap(([lon, lat]) => [lon, lat])),
      width,
    }),
    attributes: { color: ColorGeometryInstanceAttribute.fromColor(color) },
  })))
  return primitives.add(new GroundPolylinePrimitive({
    geometryInstances: instances,
    appearance: new PolylineColorAppearance(),
  }))
}

function numberWithUnit(value) {
  return typeof value === 'number' && value > 0 ? number.format(value) + ' m' : null
}

function treeDetails(tree) {
  const [, , municipality, german, latin, height, crown, year, id] = tree
  return municipality === 'K5'
    ? { title: 'Landscape tree', rows: [['Inventory', 'Canton of Zug · K5']] }
    : {
        title: german || latin || 'Registered tree',
        rows: [
          ['Inventory', municipality + ' · Baumkataster'],
          ['Species', latin], ['Height', numberWithUnit(height)], ['Crown', numberWithUnit(crown)],
          ['Planted', Number(year) > 0 ? year : null], ['Tree no.', id],
        ].filter(([, value]) => value != null && value !== ''),
      }
}

export function createAtlas(canvas, credits, onView, onSelection, onState) {
  CreditDisplay.cesiumCredit = new Credit('CesiumJS', true)
  const scene = new Scene({
    canvas,
    creditContainer: credits,
    requestRenderMode: true,
    maximumRenderTimeChange: Infinity,
    scene3DOnly: true,
    msaaSamples: 2,
  })
  const { camera } = scene
  const globe = new Globe()
  scene.globe = globe
  scene.backgroundColor = Color.fromCssColorString('#d6d9c6')
  globe.baseColor = Color.fromCssColorString('#bfc4a6')
  globe.showGroundAtmosphere = false
  globe.depthTestAgainstTerrain = true
  globe.maximumScreenSpaceError = 2
  scene.fog.enabled = false
  scene.screenSpaceCameraController.enableInputs = false
  scene.shadowMap.enabled = false

  const survey = imagery('ch.swisstopo.swisstlm3d-karte-farbe.3d', 'jpeg', {
    brightness: 0.97, saturation: 0.82, contrast: 0.97,
  })
  const aerial = imagery('ch.swisstopo.swissimage', 'jpeg', {
    alpha: 0.56, saturation: 0.88, contrast: 1.06, brightness: 1.06,
  })
  globe.imageryLayers.add(survey)
  globe.imageryLayers.add(aerial)

  const labels = scene.primitives.add(new LabelCollection({ scene }))
  const labelStyle = {
    font: '600 14px Helvetica, Arial, sans-serif',
    style: LabelStyle.FILL_AND_OUTLINE,
    outlineWidth: 4,
    outlineColor: Color.fromCssColorString('#f4f1e9'),
    fillColor: Color.fromCssColorString('#2d352d'),
    disableDepthTestDistance: Infinity,
  }
  const overviewLabels = places.map(place => labels.add({
    ...labelStyle,
    text: place.name,
    position: Cartesian3.fromDegrees(place.lon, place.lat, place.elevation + 10),
  }))
  labels.add({
    ...labelStyle,
    font: 'italic 600 14px Helvetica, Arial, sans-serif',
    fillColor: Color.fromCssColorString('#315362'),
    outlineColor: Color.fromCssColorString('#c8e1e4'),
    text: 'Zugersee',
    position: Cartesian3.fromDegrees(8.4964, 47.1662, 455),
    distanceDisplayCondition: new DistanceDisplayCondition(0, 14000),
  })

  const markers = scene.primitives.add(new BillboardCollection({ scene }))
  const markerImage = makeTreeMarker()
  let markerKey = ''
  let trees = []
  let selectedTile
  let selectedColor
  let buildings
  let vegetation
  let cantonLine
  let municipalLine
  let disposed = false
  let flight = 0
  let frame = 0
  let place = places[0]
  let view = { ...place, heading: startHeading, pitch }
  const flags = { buildings: true, vegetation: true, boundary: true, inventory: false, aerial: false }
  const state = { terrain: 'loading', buildings: 'loading', vegetation: 'loading', boundaries: 'loading', inventory: 'loading' }
  const report = (key, value) => {
    state[key] = value
    onState({ ...state })
  }

  const origin = Cartesian3.fromDegrees(canton.lon, canton.lat, 400)
  const local = Transforms.eastNorthUpToFixedFrame(origin)
  const art = createPixelArt(scene, origin, local)
  scene.light = new DirectionalLight({
    direction: Cartesian3.normalize(
      Matrix4.multiplyByPointAsVector(local, new Cartesian3(0.66, 0.48, -0.68), new Cartesian3()),
      new Cartesian3(),
    ),
    intensity: 2.25,
  })
  camera.frustum = new OrthographicFrustum({ width: view.width, aspectRatio: 1, near: 1, far: 200000 })

  function updateMarkers() {
    markers.show = flags.inventory && view.width < 7800
    if (!markers.show || !trees.length) return

    const xCell = Math.floor(view.lon * 100)
    const yCell = Math.floor(view.lat * 100)
    const span = Math.ceil(view.width / 750)
    const key = [xCell, yCell, span].join('/')
    if (key === markerKey) return
    markerKey = key
    markers.removeAll()
    const margin = (span + 2) / 100
    for (const tree of trees) {
      const [lon, lat] = tree
      if (Math.abs(lon - view.lon) > margin || Math.abs(lat - view.lat) > margin) continue
      markers.add({
        id: tree,
        image: markerImage,
        position: Cartesian3.fromDegrees(lon, lat, 1),
        heightReference: HeightReference.RELATIVE_TO_GROUND,
        verticalOrigin: VerticalOrigin.BOTTOM,
        width: 11,
        height: 11,
      })
    }
  }

  function update() {
    const center = Cartesian3.fromDegrees(view.lon, view.lat, view.elevation)
    const range = Math.max(1350, view.width * 1.15)
    camera.lookAt(center, new HeadingPitchRange(view.heading, -view.pitch, range))
    camera.frustum.width = view.width
    const artMode = !flags.aerial && view.pitch < 1.55
    const width = Math.max(canvas.clientWidth, 1)
    art.update(view.width / width, canvas.width / width, artMode)
    for (const label of overviewLabels) label.show = view.width >= 9500
    if (cantonLine) cantonLine.show = flags.boundary
    if (municipalLine) municipalLine.show = flags.boundary && view.width >= 4600
    updateMarkers()
    onView({ lon: view.lon, lat: view.lat, heading: view.heading, width: view.width, pitch: view.pitch })
    scene.requestRender()
  }

  const resize = new ResizeObserver(() => {
    const ratio = Math.min(window.devicePixelRatio || 1, 1.75)
    canvas.width = Math.max(1, Math.round(canvas.clientWidth * ratio))
    canvas.height = Math.max(1, Math.round(canvas.clientHeight * ratio))
    camera.frustum.aspectRatio = canvas.width / canvas.height
    update()
  })
  resize.observe(canvas)

  function setTarget(target, animate = true) {
    place = target
    const previous = view
    const next = {
      ...target,
      width: target.width * (canvas.clientWidth < 650 ? (target.id === canton.id ? 1.22 : 0.86) : 1),
      heading: startHeading,
      pitch,
    }
    cancelAnimationFrame(flight)
    if (!animate || matchMedia('(prefers-reduced-motion: reduce)').matches
      || Math.hypot(next.lon - previous.lon, next.lat - previous.lat) > 0.06) {
      view = next
      update()
      return
    }

    const start = performance.now()
    const turn = CesiumMath.negativePiToPi(next.heading - previous.heading)
    function animateTo(now) {
      const progress = Math.min(1, (now - start) / 480)
      const eased = progress * progress * (3 - 2 * progress)
      view = {
        lon: CesiumMath.lerp(previous.lon, next.lon, eased),
        lat: CesiumMath.lerp(previous.lat, next.lat, eased),
        width: Math.exp(CesiumMath.lerp(Math.log(previous.width), Math.log(next.width), eased)),
        elevation: CesiumMath.lerp(previous.elevation, next.elevation, eased),
        heading: previous.heading + turn * eased,
        pitch: CesiumMath.lerp(previous.pitch, next.pitch, eased),
      }
      update()
      if (progress < 1) flight = requestAnimationFrame(animateTo)
    }
    flight = requestAnimationFrame(animateTo)
  }

  function move(dx, dy) {
    const scale = view.width / Math.max(1, canvas.clientWidth)
    const across = -dx * scale
    const forward = dy * scale / Math.sin(view.pitch)
    const east = across * Math.cos(view.heading) + forward * Math.sin(view.heading)
    const north = -across * Math.sin(view.heading) + forward * Math.cos(view.heading)
    view.lon = CesiumMath.clamp(view.lon + east / (111320 * Math.cos(CesiumMath.toRadians(view.lat))), 8.29, 8.78)
    view.lat = CesiumMath.clamp(view.lat + north / 111320, 47.025, 47.28)
    const elevation = globe.getHeight(Cartographic.fromDegrees(view.lon, view.lat))
    if (elevation > 350 && state.terrain === 'ready') view.elevation = elevation
  }

  function zoom(factor, point) {
    cancelAnimationFrame(flight)
    const width = CesiumMath.clamp(view.width * factor, 85, 42000)
    if (point) {
      const scale = 1 - width / view.width
      move((canvas.clientWidth / 2 - point.x) * scale, (canvas.clientHeight / 2 - point.y) * scale)
    }
    view.width = width
    update()
  }

  function rotate(delta) {
    cancelAnimationFrame(flight)
    view.heading = CesiumMath.zeroToTwoPi(view.heading + delta)
    update()
  }

  function select(position) {
    if (selectedTile?.content?.tileset && selectedColor) selectedTile.color = selectedColor
    selectedTile = undefined
    selectedColor = undefined
    const feature = scene.pick(position)
    if (Array.isArray(feature?.id)) {
      onSelection(treeDetails(feature.id))
    } else if (feature?.getProperty && feature.content?.tileset === buildings) {
      const values = Object.fromEntries(feature.getPropertyIds().map(id => [id.toLowerCase(), feature.getProperty(id)]))
      const egid = values.egid ?? values.gwr_egid
      const height = numberWithUnit(values['bldg:measuredheight'] ?? values.gesamthoehe)
      const roof = numberWithUnit(values.dach_max)
      const rows = [
        ['Federal ID', Number(egid) > 0 ? egid : null],
        ['Building height', height],
        ['Roof elevation', roof],
        ['Source capture', Number(values.herkunft_jahr) > 0 ? values.herkunft_jahr : null],
        ['Source', 'swissBUILDINGS³D'],
      ].filter(([, value]) => value != null)
      selectedTile = feature
      selectedColor = Color.clone(feature.color)
      feature.color = Color.fromCssColorString('#2484c2')
      const coordinates = scene.pickPositionSupported && scene.pickPosition(position)
      const location = coordinates && Cartographic.fromCartesian(coordinates)
      if (location) {
        const lat = CesiumMath.toDegrees(location.latitude).toFixed(5)
        const lon = CesiumMath.toDegrees(location.longitude).toFixed(5)
        rows.push(['Coordinates', lat + '° N, ' + lon + '° E'])
      }
      onSelection({ title: values.name_komplett?.trim() || 'Building', rows })
    } else {
      onSelection(null)
    }
    scene.requestRender()
  }

  const pointers = new Map()
  let gesture
  const positionOf = event => {
    const bounds = canvas.getBoundingClientRect()
    return new Cartesian2(event.clientX - bounds.left, event.clientY - bounds.top)
  }

  function pointerDown(event) {
    if (event.button !== 0 && event.button !== 2) return
    cancelAnimationFrame(flight)
    canvas.focus({ preventScroll: true })
    canvas.setPointerCapture(event.pointerId)
    const position = positionOf(event)
    pointers.set(event.pointerId, position)
    if (pointers.size === 1) gesture = { start: position, rotate: event.button === 2 || event.shiftKey, moved: false }
    if (pointers.size > 1) gesture.moved = true
    canvas.classList.add('dragging')
  }

  function pointerMove(event) {
    const previous = pointers.get(event.pointerId)
    if (!previous) return
    const position = positionOf(event)
    pointers.set(event.pointerId, position)
    if (pointers.size > 1) {
      const other = [...pointers.entries()].find(([id]) => id !== event.pointerId)[1]
      const before = Cartesian2.distance(previous, other)
      const after = Cartesian2.distance(position, other)
      if (before > 8 && after > 8) zoom(before / after, Cartesian2.midpoint(position, other, new Cartesian2()))
      return
    }
    if (!gesture.moved && Cartesian2.distance(gesture.start, position) < 4) return
    gesture.moved = true
    if (gesture.rotate) {
      view.heading = CesiumMath.zeroToTwoPi(view.heading - (position.x - previous.x) * 0.006)
      view.pitch = CesiumMath.clamp(view.pitch + (position.y - previous.y) * 0.004, pitch, Math.PI / 2)
    } else {
      move(position.x - previous.x, position.y - previous.y)
    }
    update()
  }

  function pointerEnd(event) {
    if (!pointers.has(event.pointerId)) return
    pointers.delete(event.pointerId)
    if (pointers.size === 0) {
      if (event.type === 'pointerup' && !gesture.moved && !gesture.rotate) select(positionOf(event))
      canvas.classList.remove('dragging')
    }
  }

  function wheel(event) {
    event.preventDefault()
    const delta = event.deltaY * (event.deltaMode === 1 ? 17 : event.deltaMode === 2 ? 160 : 1)
    zoom(Math.exp(CesiumMath.clamp(delta * 0.00165, -0.6, 0.6)), positionOf(event))
  }

  function keydown(event) {
    const step = event.shiftKey ? 140 : 55
    switch (event.key.toLowerCase()) {
      case 'arrowup': move(0, step); break
      case 'arrowdown': move(0, -step); break
      case 'arrowleft': move(step, 0); break
      case 'arrowright': move(-step, 0); break
      case '+': case '=': zoom(0.75); break
      case '-': zoom(1.33); break
      case 'q': rotate(-Math.PI / 12); break
      case 'e': rotate(Math.PI / 12); break
      case 'home': setTarget(place); break
      case 'escape': clearSelection(); break
      default: return
    }
    event.preventDefault()
    update()
  }

  const events = {
    pointerdown: pointerDown, pointermove: pointerMove, pointerup: pointerEnd, pointercancel: pointerEnd,
    lostpointercapture: pointerEnd, wheel, keydown, contextmenu: event => event.preventDefault(),
  }
  for (const [event, listener] of Object.entries(events)) canvas.addEventListener(event, listener, { passive: false })

  function addTiles(url, key, options, receive) {
    Cesium3DTileset.fromUrl(url, options).then(tileset => {
      if (disposed) { tileset.destroy(); return }
      tileset.show = flags[key]
      if (flags.aerial) tileset.customShader = undefined
      tileset.tileFailed.addEventListener(() => report(key, 'partial'))
      const removeFirstVisible = tileset.tileVisible.addEventListener(tile => {
        if (!tile.content?.featuresLength && !tile.content?.trianglesLength) return
        removeFirstVisible()
        if (state[key] === 'loading') queueMicrotask(() => {
          if (!disposed && state[key] === 'loading') report(key, 'ready')
        })
      })
      scene.primitives.add(tileset)
      receive(tileset)
      scene.requestRender()
    }).catch(() => { if (!disposed) report(key, 'error') })
  }

  CesiumTerrainProvider.fromUrl(terrainUrl, { requestVertexNormals: true }).then(provider => {
    if (disposed) return
    provider.errorEvent.addEventListener(() => report('terrain', 'partial'))
    globe.terrainProvider = provider
    report('terrain', 'ready')
    scene.requestRender()
  }).catch(() => { if (!disposed) report('terrain', 'error') })

  addTiles(buildingsUrl, 'buildings', {
    maximumScreenSpaceError: 5, dynamicScreenSpaceError: false, customShader: art.buildings,
    cacheBytes: 160 * 1024 * 1024, maximumCacheOverflowBytes: 140 * 1024 * 1024,
  }, tileset => { buildings = tileset })
  addTiles(vegetationUrl, 'vegetation', {
    maximumScreenSpaceError: 9, dynamicScreenSpaceError: false, customShader: art.trees,
    cacheBytes: 120 * 1024 * 1024, maximumCacheOverflowBytes: 100 * 1024 * 1024,
  }, tileset => { vegetation = tileset })

  function localData(name, key, receive) {
    fetch('/data/' + name + '.json').then(response => {
      if (!response.ok) throw Error(response.statusText)
      return response.json()
    }).then(data => {
      if (disposed) return
      receive(data)
      report(key, 'ready')
      update()
    }).catch(() => { if (!disposed) report(key, 'error') })
  }

  localData('boundaries', 'boundaries', data => {
    cantonLine = addLine(scene.groundPrimitives, data.canton, Color.fromCssColorString('#006fb5').withAlpha(0.85), 2.1)
    municipalLine = addLine(scene.groundPrimitives, Object.values(data.municipalities).flat(), Color.fromCssColorString('#325575').withAlpha(0.46), 1.25)
  })
  localData('trees', 'inventory', data => { trees = data })

  function clearSelection() {
    if (selectedTile?.content?.tileset && selectedColor) selectedTile.color = selectedColor
    selectedTile = undefined
    selectedColor = undefined
    onSelection(null)
    scene.requestRender()
  }

  function draw() {
    scene.initializeFrame()
    scene.render()
    frame = requestAnimationFrame(draw)
  }

  setTarget(place, false)
  frame = requestAnimationFrame(draw)
  return {
    go(target) { clearSelection(); setTarget(target) },
    zoom,
    rotate,
    reset: () => setTarget(place),
    overhead() {
      cancelAnimationFrame(flight)
      view.pitch = view.pitch < 1.55 ? Math.PI / 2 : pitch
      if (view.pitch === Math.PI / 2) view.heading = 0
      else view.heading = startHeading
      update()
    },
    setFlags(next) {
      Object.assign(flags, next)
      if (buildings) {
        buildings.show = flags.buildings
        buildings.customShader = flags.aerial ? undefined : art.buildings
      }
      if (vegetation) {
        vegetation.show = flags.vegetation
        vegetation.customShader = flags.aerial ? undefined : art.trees
      }
      aerial.alpha = flags.aerial ? 1 : 0.56
      survey.show = !flags.aerial
      if ((!flags.buildings && selectedTile) || !flags.inventory && next.inventory === false) clearSelection()
      update()
    },
    clearSelection,
    destroy() {
      disposed = true
      cancelAnimationFrame(frame)
      cancelAnimationFrame(flight)
      resize.disconnect()
      for (const [event, listener] of Object.entries(events)) canvas.removeEventListener(event, listener)
      scene.destroy()
      art.destroy()
    },
  }
}
