function containsRing(lon, lat, ring) {
  let inside = false
  for (let index = 0, previous = ring.length - 1; index < ring.length; previous = index++) {
    const [x, y] = ring[index]
    const [lastX, lastY] = ring[previous]
    if ((y > lat) === (lastY > lat)) continue
    if (lon < x + (lastX - x) * (lat - y) / (lastY - y)) inside = !inside
  }
  return inside
}

export function extent(polygons) {
  let west = Infinity, east = -Infinity, south = Infinity, north = -Infinity
  for (const polygon of polygons) for (const ring of polygon) for (const [lon, lat] of ring) {
    west = Math.min(west, lon)
    east = Math.max(east, lon)
    south = Math.min(south, lat)
    north = Math.max(north, lat)
  }
  return { west, south, east, north }
}

export function createBoundaryLookup(boundaries) {
  const areas = Object.entries(boundaries).map(([id, polygons]) => ({ id: Number(id), polygons, ...extent(polygons) }))
  return (lon, lat) => areas.find(({ west, south, east, north, polygons }) =>
    lon >= west && lon <= east && lat >= south && lat <= north &&
      polygons.some(([outer, ...holes]) => containsRing(lon, lat, outer) &&
        !holes.some(hole => containsRing(lon, lat, hole)))
  )?.id
}
