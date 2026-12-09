# Licence for the map and the data

This repository holds three kinds of material. Each kind has its own licence.

| What | Paths | Licence |
|---|---|---|
| Source code | `src/`, `pipeline/`, `index.html`, `vite.config.js`, `vercel.json`, package manifests | MIT, see [LICENSE](LICENSE) |
| Map tiles and images | `public/tiles/`, `public/og.png`, `docs/*.png`, `docs/*.webp` | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), with the source notices below |
| Derived data | `public/data/*.json`, `pipeline/places.json` | The upstream terms below; the selection and arrangement are CC BY 4.0 |

## Map tiles: CC BY 4.0

The map tiles are an original rendering. They are also a derived work of the government datasets listed below. You may copy, change and redistribute the tiles, also commercially. When you do, give this attribution:

> Zug Isometrisch by xadcv, CC BY 4.0. Contains data © swisstopo, © Kanton Zug (Amtliche Vermessung), © BFS (GWR).

## Upstream data and its terms

All sources are Swiss open government data. Each one allows free use, including commercial use, but requires you to name the source. Those duties stay with every copy of the tiles and data files, whatever licence you apply to your own changes.

| Dataset | Provider | Used for | Required source notice |
|---|---|---|---|
| swissBUILDINGS3D 3.0 | Federal Office of Topography swisstopo | building geometry, roof planes | © swisstopo |
| swissALTI3D | swisstopo | terrain height | © swisstopo |
| swissSURFACE3D | swisstopo | canopy height, trees | © swisstopo |
| SWISSIMAGE 10 cm | swisstopo | colour evidence for roofs, crops, tree type (no image pixels are copied into the map) | © swisstopo |
| swissBOUNDARIES3D | swisstopo | canton and municipal boundaries (`public/data/boundaries.json`) | © swisstopo |
| swissTLM3D (roads) | swisstopo | street network, one-way carriageways and traffic rank for the road traffic (`public/data/roads.json`) | © swisstopo |
| Amtliche Vermessung (DM.01-AV-CH), via geodienste.ch | Kanton Zug, Amt für Grundbuch und Geoinformation | land cover, roads, rail, walls, jetties | © Kanton Zug |
| Eidg. Gebäude- und Wohnungsregister (GWR) | Federal Statistical Office (BFS) | building names, class, year, floors (`public/data/buildings.json`) | © BFS, GWR |

swisstopo publishes its geodata under the OGD terms "open use, source must be stated" ([terms](https://www.swisstopo.admin.ch/en/terms-of-use-free-geodata-and-geoservices)). The Canton of Zug publishes its cadastral survey as "Freie Nutzung. Quellenangabe ist Pflicht." (free use, source must be stated), with no contract required ([geodienste.ch](https://www.geodienste.ch/services/av), [cantonal terms](https://zg.ch/de/planen-bauen/geoinformation/geoinformationen-nutzen/nutzungsbedingungen)). The terms for the GWR are published on [housing-stat.ch](https://www.housing-stat.ch). These terms can change. Check them before you reuse the data at scale.

## What no licence here covers

- **The Zug flag motif.** The white–blue–white flag of the Canton of Zug is a public emblem. Neither the MIT licence nor CC BY applies to it. Its use is governed by the Swiss Coat of Arms Protection Act (Wappenschutzgesetz, SR 232.21).
- **Endorsement.** This project is not made, approved or endorsed by the Canton of Zug, swisstopo or the BFS. Do not present derived works as official products of these bodies.
- **Accuracy.** The map is an illustration. Façade colours and window patterns are stylised. Do not use the map for planning, legal or navigation purposes; use the official sources instead.
