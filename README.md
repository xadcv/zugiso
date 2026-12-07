# Zug Isometric

An isometric pixel-art atlas of all eleven municipalities in the Canton of Zug. Drag to pan, scroll or pinch to zoom, and click a building to inspect its swisstopo metadata. The fixed isometric view repaints the ground from SWISSIMAGE colour regions and swisstopo vectors. Roof colours come from SWISSIMAGE, with landmark-specific details referenced to photographs. The official canton boundary clips the terrain, buildings and vegetation. At local zoom levels the municipality selector follows the centre of the viewport. Enable Tree inventory to inspect registered trees in Cham and Zug and locations in the cantonal K5 programme.

## Run locally

Requires Node.js 22.12 or later and a WebGL 2 browser with internet access.

```sh
npm ci
npm run dev
npm run build
npm run preview
```

The static build is in `dist/`. Vercel uses the Vite preset. Swiss terrain, vectors, roof imagery and building and vegetation models stream from federal geoservices. Boundaries, tree inventory records and the compact ground palette are served with the app. Run `python3 scripts/prepare-geodata.py` to refresh boundaries and tree inventories. Run `python3 scripts/prepare-ground.py` with ImageMagick installed to rebuild the ground palette from SWISSIMAGE.

## Geodata and coverage

| Layer | Source and coverage |
| --- | --- |
| Buildings | [swissBUILDINGS³D 3.0 Beta, 16 November 2026 release](https://www.swisstopo.admin.ch/en/landscape-model-swissbuildings3d-update-20261124), streamed from the official revisioned tileset. Zug's 3.0 models include photogrammetric roof and building volumes, with EGID and measured heights where available. The atlas clips the combined federal tileset to the Canton of Zug. |
| Terrain and base imagery | [GeoAdmin terrain service](https://docs.geo.admin.ch/visualize-data/terrain-service.html), [swisstopo Base vector tiles](https://docs.geo.admin.ch/visualize-data/vector-tiles.html), and [SWISSIMAGE](https://www.swisstopo.admin.ch/en/orthoimage-swissimage-10). |
| Vegetation | [GeoAdmin 3D vegetation service](https://docs.geo.admin.ch/visualize-data/3d-tiles.html). The atlas displays the federal geometry as supplied, with distance-dependent detail. |
| Registered trees | [Canton of Zug tree inventories and K5](https://zg.ch/de/planen-bauen/geoinformation/geoinformationen-nutzen/geoinformationen-von-a-bis-z). Snapshot includes 6,781 Zug records, 6,344 Cham records and 223 cantonal landscape-tree points. Species, crown diameter, height and planting year are displayed where published. |
| Administrative geography | [swissBOUNDARIES³D](https://www.swisstopo.admin.ch/en/landscape-model-swissboundaries3d), 2026 municipal dataset. |

The models show the surveyed exterior volumes. Capture dates vary by feature. Windows, material finishes, and interiors are outside the scope of the source building geometry. The tree inventories cover specific trees and management programmes, and the federal vegetation layer generalizes trees and canopy. See [research and validation notes](GEODATA.md) for source comparisons and the coverage audit.

Map data © swisstopo under the [federal OGD terms](https://www.swisstopo.admin.ch/en/terms-of-use-free-geodata-and-geoservices). Tree inventories are attributed to the Canton of Zug, Municipality of Cham, and City of Zug.
