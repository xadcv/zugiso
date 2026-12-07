import { VectorTile } from '@mapbox/vector-tile'
import { PbfReader } from 'pbf'
import { Rectangle, Resource, UrlTemplateImageryProvider } from 'cesium'

const vectorTiles = 'https://vectortiles.geo.admin.ch/tiles/ch.swisstopo.base.vt/v1.0.0'
const maxSourceZoom = 14
const size = 512
const paper = '#c8ca90'
const fieldColours = ['#c8c0ac', '#b8b5a0', '#91a274', '#c9b499', '#d7d49e', '#c8cd92', '#acbb82', '#d4cbae', '#c4c698']
const coverColours = {
  wood: '#91a878', forest: '#8ca473', woody_plant: '#97ad7a', loose_forest: '#a7b586',
  grass: '#b9c48b', park: '#b2c291', recreation_ground: '#bbc88e',
  farmland: '#c9cc93', vineyard: '#bac082', orchard: '#b4bd88', scrub: '#a8b480',
  golf_course: '#b6c38c', plant_nursery: '#b7bf8b', wetland: '#9bac92',
}
const landColours = {
  residential: '#cfc4ad', industrial: '#c6bdad', commercial: '#cec4b4',
  parking: '#c6beb0', pitch: '#aaba81', cemetery: '#b1bd90', railway: '#b8afa0',
  quarry: '#c9bca3', recreation: '#bbc692', school: '#cdc2a9',
}

async function loadAerialPalette() {
  try {
    const response = await fetch('/data/ground.json')
    if (!response.ok) return undefined
    const atlas = await response.json()
    const bitmap = document.createElement('canvas')
    bitmap.width = atlas.width * atlas.side
    bitmap.height = atlas.height * atlas.side
    const brush = bitmap.getContext('2d')
    const packed = Uint8Array.from(atob(atlas.data), character => character.charCodeAt(0))
    for (let row = 0; row < atlas.height; row++) for (let col = 0; col < atlas.width; col++) {
      const start = (row * atlas.width + col) * atlas.side ** 2
      for (let y = 0; y < atlas.side; y++) for (let x = 0; x < atlas.side; x++) {
        const index = start + y * atlas.side + x
        const byte = packed[index >> 1]
        brush.fillStyle = fieldColours[index % 2 ? byte & 15 : byte >> 4]
        brush.fillRect(col * atlas.side + x, row * atlas.side + y, 1, 1)
      }
    }
    return { ...atlas, bitmap }
  } catch {
    return undefined
  }
}

function pattern(context, base, strokes, width = 32) {
  const tile = document.createElement('canvas')
  tile.width = tile.height = width
  const brush = tile.getContext('2d')
  brush.fillStyle = base
  brush.fillRect(0, 0, width, width)
  for (const [colour, marks] of strokes) {
    brush.fillStyle = colour
    for (const [x, y, w, h] of marks) brush.fillRect(x, y, w, h)
  }
  return context.createPattern(tile, 'repeat')
}

function surfaces(context) {
  const waves = Array.from({ length: 33 }, (_, index) => [
    (index * 43 + index * index * 7) % 121,
    (index * 37 + index * index * 11) % 127,
    2 + (index * 13) % 9,
    1,
  ])
  return {
    wood: pattern(context, '#96ad79', [
      ['#8ea572', [[2, 6, 6, 2], [19, 20, 8, 2], [9, 29, 3, 1], [27, 3, 2, 1]]],
      ['#a4b785', [[9, 11, 4, 1], [19, 3, 4, 1], [4, 24, 7, 1]]],
    ]),
    water: pattern(context, '#82acb5', [
      ['#8ab2ba', waves.slice(0, 22)],
      ['#7ba5ad', waves.slice(22)],
    ], 128),
  }
}

function pathFor(feature, factor, offsetX, offsetY) {
  const path = new Path2D()
  for (const line of feature.loadGeometry()) {
    line.forEach(({ x, y }, index) => {
      const px = x * factor - offsetX
      const py = y * factor - offsetY
      if (index === 0) path.moveTo(px, py)
      else path.lineTo(px, py)
    })
    if (feature.type === 3) path.closePath()
  }
  return path
}

function roadPaint(properties) {
  const kind = properties.class
  if (!kind || properties.brunnel === 'tunnel' || kind.endsWith('_construction')) return undefined
  if (['rail', 'transit'].includes(kind)) return { width: 3.6, fill: '#94867b', edge: '#cfc1a9', rail: true }
  if (['footway', 'path', 'trail', 'track'].includes(kind)) return { width: 1.9, fill: '#eee4c6', edge: '#b7a689' }
  if (['motorway', 'trunk'].includes(kind)) return { width: 11, fill: '#ecd8b6', edge: '#b39d82' }
  if (['primary', 'secondary', 'tertiary'].includes(kind)) return { width: 7, fill: '#f0dfc4', edge: '#b6a38c' }
  if (['minor', 'service'].includes(kind)) return { width: 4.2, fill: '#e7dcc5', edge: '#b5a48d' }
}

function paintGround(tile, atlas, x, y, level, subdivisions) {
  const canvas = document.createElement('canvas')
  canvas.width = canvas.height = size
  const context = canvas.getContext('2d')
  context.fillStyle = paper
  context.fillRect(0, 0, size, size)
  const latitude = Math.atan(Math.sinh(Math.PI * (1 - 2 * (y + 0.5) / 2**level)))
  const pixelsPerMetre = size * 2**level / (40075017 * Math.cos(latitude))
  const offsetX = x % subdivisions * size
  const offsetY = y % subdivisions * size
  const patterns = surfaces(context)

  if (atlas) {
    const ratio = 2 ** (atlas.zoom - level)
    const scale = size / (ratio * atlas.side)
    context.globalAlpha = 0.73
    context.imageSmoothingEnabled = level < atlas.zoom
    context.drawImage(atlas.bitmap, (atlas.left - x * ratio) * atlas.side * scale,
      (atlas.top - y * ratio) * atlas.side * scale, atlas.bitmap.width * scale, atlas.bitmap.height * scale)
    context.globalAlpha = 1
  }

  function visit(layerName, draw) {
    const layer = tile.layers[layerName]
    if (!layer) return
    const factor = size * subdivisions / layer.extent
    for (let i = 0; i < layer.length; i++) {
      const feature = layer.feature(i)
      draw(feature, () => pathFor(feature, factor, offsetX, offsetY))
    }
  }

  function fill(path, colour, edge, lineWidth = 0.8) {
    context.fillStyle = colour
    context.fill(path, 'evenodd')
    if (edge) stroke(path, edge, lineWidth)
  }

  function stroke(path, colour, width) {
    context.lineWidth = width
    context.strokeStyle = colour
    context.stroke(path)
  }

  context.lineJoin = 'round'
  context.lineCap = 'round'
  visit('landuse', ({ properties, type }, geometry) => {
    const colour = landColours[properties.class]
    if (type === 3 && colour) {
      context.globalAlpha = properties.class === 'residential' ? 0.60 : 1
      fill(geometry(), colour, level >= 13 ? '#b7ad8b' : undefined)
      context.globalAlpha = 1
    }
  })
  visit('landcover', ({ properties, type }, geometry) => {
    const { subclass, class: kind } = properties
    const colour = coverColours[subclass] || coverColours[kind]
    if (type === 3 && colour) fill(geometry(), kind === 'wood' ? patterns.wood : colour, '#aab483')
  })
  visit('water', ({ properties, type }, geometry) => {
    if (type === 3) fill(geometry(), properties.class === 'pool' ? '#91bac3' : patterns.water, '#6e98a0', 1.1)
  })
  visit('waterway', ({ properties, type }, geometry) => {
    if (type !== 2 || properties.class?.includes('shoreline')) return
    stroke(geometry(), '#87aeb5', Math.max(1.05, (properties.width || 2) * pixelsPerMetre))
  })

  const routes = []
  visit('transportation', ({ properties, type }, geometry) => {
    const paint = type === 2 && roadPaint(properties)
    if (!paint || (level < 12 && paint.width < 4)) return
    routes.push({ ...paint, path: geometry(), tier: properties.brunnel === 'bridge' ? 1 : 0 })
  })
  for (const tier of [0, 1]) {
    const network = routes.filter(route => route.tier === tier)
    for (const { path, edge, width } of network) stroke(path, edge, Math.max(1.25, width * pixelsPerMetre + 1.0))
    for (const { path, fill: colour, width, rail } of network) {
      stroke(path, colour, Math.max(0.7, width * pixelsPerMetre))
      if (rail && level >= 14) {
        context.setLineDash([2, 3])
        stroke(path, '#ddd0b7', 0.8)
        context.setLineDash([])
      }
    }
  }
  if (level >= 12) {
    visit('construct', ({ type }, geometry) => {
      if (type === 3) fill(geometry(), '#bfb3a3')
    })
    // Footprints keep surveyed shapes legible at zooms where the roof meshes are too small.
    const footprints = []
    visit('building', ({ type, properties }, geometry) => {
      if (type !== 3 || properties.class === 'underground') return
      footprints.push({ path: geometry(), height: Number(properties.render_height) || 0 })
    })
    for (const { path, height } of footprints) {
      if (height < 2) continue
      const length = Math.min(height, 65) * pixelsPerMetre * 0.65
      for (const weight of [0.38, 0.70, 1]) {
        context.save()
        context.translate(length * weight * 0.69, -length * weight * 0.68)
        fill(path, '#5e536029')
        context.restore()
      }
    }
    for (const { path } of footprints) fill(path, '#b29b83', '#8e7b69')
  }
  return canvas
}

export function createPaintedGround() {
  const atlas = loadAerialPalette()
  const cache = new Map()
  const provider = new UrlTemplateImageryProvider({
    url: vectorTiles + '/{z}/{x}/{y}.pbf',
    minimumLevel: 8,
    maximumLevel: 17,
    tileWidth: size,
    tileHeight: size,
    rectangle: Rectangle.fromDegrees(8.15, 46.90, 8.93, 47.39),
  })
  provider.requestImage = (x, y, level, request) => {
    const zoom = Math.min(level, maxSourceZoom)
    const subdivisions = 2 ** (level - zoom)
    const key = [zoom, Math.floor(x / subdivisions), Math.floor(y / subdivisions)].join('/')
    let vector = cache.get(key)
    if (!vector) {
      const download = new Resource({ url: vectorTiles + '/' + key + '.pbf', request }).fetchArrayBuffer()
      if (!download) return undefined
      vector = download.then(bytes => new VectorTile(new PbfReader(bytes))).catch(error => {
        cache.delete(key)
        throw error
      })
      if (cache.size >= 96) cache.delete(cache.keys().next().value)
      cache.set(key, vector)
    }
    return Promise.all([vector, atlas]).then(([tile, colours]) => paintGround(tile, colours, x, y, level, subdivisions))
  }
  return provider
}
