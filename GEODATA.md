# Method, sources and validation

## Why not a diffusion model

isometric.nyc and tiny.london render Google photogrammetry tiles with an orthographic camera. A fine-tuned image-edit model then repaints each tile as pixel art. That pipeline needs seam repair and hallucination review. It also inherits the colours of a textured mesh. Zug has better raw material than either city: survey-grade roof solids, a cadastral survey with every wall and jetty, and LiDAR. With that data, the pixel art can be computed directly. The result is deterministic, with no seams, and every pixel traces back to a survey record.

## Sources (open government data, and OpenStreetMap)

| Layer | Source | Use |
|---|---|---|
| Buildings | swisstopo swissBUILDINGS3D 3.0, CityGML, 49 sheets | 25,561 solids, 1.78 M triangles, roof/wall/ground semantics |
| Register | BFS Gebäude- und Wohnungsregister (GWR), Canton Zug | name, class, year, floors for 22,581 buildings |
| Land cover | Amtliche Vermessung DM.01-AV-CH via geodienste.ch, INTERLIS 1 | 81 k land-cover polygons; walls, jetties, rail, bridges |
| Terrain | swissALTI3D 2 m | ground height, slope shading |
| Canopy | swissSURFACE3D minus swissALTI3D, 1 m | canopy height model → 743,507 individual trees |
| Colour evidence | SWISSIMAGE 10 cm, resampled to 1 m | roof material per plane, conifer/broadleaf, crop state |
| Christmas market | OpenStreetMap (deer park way 199085365, tree row on the quay way 376935069, Salesianum tennis court way 429964617), ODbL; site plan and hours from zugerweihnachtsmarkt.ch | where the huts, the carousel, the chalet and the deer fence stand |
| Zug station platforms | OpenStreetMap (platform outlines 1/2, 3/4, 5/6 and 7), ODbL | platform paving and the white safety line, the terrain under the platforms over the hall |
| Motorways | OpenStreetMap (lanes, junctions, destinations, sign gantries along the A4 and the A14), ODbL; swissTLM3D carriageway axes | lane markings to SSV / VSS 40 851, direction signs |
| Walchwil Hörndli halt | OpenStreetMap (platform way 941433093, shelter 941433092, retaining walls 1365633195/6, Oberdorfstrasse tunnel 94173067), ODbL; SWISSIMAGE, swissALTI3D | platform, shelter, wall and tunnel; the platform pad in the graded terrain |
| Röhrliberg sports ground | OpenStreetMap (pitch way 1504274297, long-jump strip 1504274298, court 188791752, track 20593463), ODbL; colour profiles on SWISSIMAGE | red 400 m track, sprint straight, field events, pitch lines |
| Golfpark Holzhäusern | OpenStreetMap (course way 34013441 and its golf=fairway, green, tee, bunker, driving_range, hole and pin features), ODbL; SWISSIMAGE; swissSURFACE3D | fairways mown in stripes along the hole, greens and tees, bunkers, flags; the restaurant rebuilt from its roof outline and heights, its façades and those of the Clubhaus and the tee building from photographs and renderings (`pipeline/golf.py`, `pipeline/sites.py`) |
| Lake bed | swisstopo swissBATHY3D | water colour by depth; the section where the canton border cuts a lake |

## Method

**Camera.** 2:1 pixel-art dimetric projection, looking north-east from 30° elevation. Scale: 0.354 m per pixel. One world-space projection drives everything: `x = 2(a − b)`, `y = −(a + b) − 2.449 h`, with `a`, `b` in LV95 metres from (2 670 000, 1 210 000).

**Geometry.** A numba z-buffer rasteriser draws terrain, buildings and structures into a G-buffer of depth, normal, surface id and material. The canton is 304 chunks of 2048 px with a 192 px margin. All textures key to global pixel or world coordinates, so chunk edges are invisible by construction.

**Light.** An orthographic shadow map from a sun at azimuth 250°, elevation 38° includes every building and every tree crown. Shading is cel-banded into palette ramps. A checker dither is applied only at band edges, as a pixel artist would.

**Roofs.** Roof triangles are grouped into planes by normal and offset. Each plane's SWISSIMAGE colour is classified by chroma ratios into red tile, brown tile, slate, light, green, copper, glass, solar or white. Pitched roofs take one colour per building, which suppresses shadow noise in the orthophoto. Outlines and creases are drawn only where the normal changes by more than 10°.

**Façades.** Window grid, shutters, shop fronts, ribbons or timber cladding are chosen from GWR class and construction year. Wall colour is chosen per EGID from a period-appropriate palette. These two layers are stylised. All other layers are observed.

**Trees.** Local maxima of the canopy height model with a height-dependent window give tree tops. A marker-based Voronoi partition gives each crown its extent. Orthophoto brightness and crown peakedness separate conifers from broadleaves. Small trees on farmland become orchard trees. Each tree is a sprite drawn to its measured height and crown radius, depth-tested against buildings.

**Ground.** AV land cover gives the class. Fields are striped along the long axis of each parcel. The crop state comes from the orthophoto. Water is shaded by distance to shore, with foam and glints. A SimCity 2000-style earth slab closes the canton edge; it shows a water layer where the border crosses the lake.

**Tiles.** Level 0 is lossless WebP, palette-exact, with alpha: pixels where the renderer drew nothing are transparent, so the viewer's ink fog shows around the canton. Eight levels above it are box-filtered in premultiplied alpha and stored as lossy WebP.

## Validation

`pipeline/validate.py` checks the output against evidence the renderer did not use. The results are in `public/data/validation.json`.

| Check | Independent evidence | Result |
|---|---|---|
| Registration | GWR coordinate (GKODE/GKODN) of 23,656 buildings, projected with the map camera | 98.6 % fall inside the building's drawn silhouette |
| Picking | Click at that projected point | 93.9 % return the same EGID; the rest are hidden behind a taller building in front |
| Palette | 97.5 M visible level-0 pixels from 400 random tiles | 0 off-palette pixels |
| Seams | Mean RGB step across 301 chunk borders (separate render processes) vs 301 in-chunk tile borders vs inside a tile | 32.6 vs 33.0 vs 33.2: chunk borders are statistically invisible |
| Buildings | AV cadastral building polygons | 25,561 3D solids vs 26,233 AV footprints (97.4 %); 23,657 carry an EGID |
| Trees | swissSURFACE3D canopy | 743,507 individual trees; forest area in AV 61.9 km² |

The decisive visual test is the one any Zuger can run: open the map at the Zytturm, the Landsgemeindeplatz, the Siemens-Areal or a farm you know, and compare it with the street.
