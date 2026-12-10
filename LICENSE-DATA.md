# Licence for the map and the data

This repository holds three kinds of material. Each kind has its own licence.

| What | Paths | Licence |
|---|---|---|
| Source code | `src/`, `pipeline/`, `index.html`, `vite.config.js`, `vercel.json`, package manifests | MIT, see [LICENSE](LICENSE) |
| Map tiles and images | `public/tiles/`, `public/og.png`, `docs/*.png`, `docs/*.webp` | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), with the source notices below |
| Derived data | `public/data/*.json`, `pipeline/places.json` | The upstream terms below; the selection and arrangement are CC BY 4.0. `public/data/market.json`, `public/data/boats.json` and `public/data/signs.json` contain data derived from OpenStreetMap and are available under the [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/) |

## Map tiles: CC BY 4.0

The map tiles are an original rendering. They are also a derived work of the government datasets listed below. You may copy, change and redistribute the tiles, also commercially. When you do, give this attribution:

> Zug Isometrisch by xadcv, CC BY 4.0. Contains data © swisstopo, © Kanton Zug (Amtliche Vermessung), © BFS (GWR), © OpenStreetMap contributors.

## Upstream data and its terms

All sources except OpenStreetMap are Swiss open government data. Each one allows free use, including commercial use, but requires you to name the source. Those duties stay with every copy of the tiles and data files, whatever licence you apply to your own changes.

| Dataset | Provider | Used for | Required source notice |
|---|---|---|---|
| swissBUILDINGS3D 3.0 | Federal Office of Topography swisstopo | building geometry, roof planes | © swisstopo |
| swissALTI3D | swisstopo | terrain height | © swisstopo |
| swissSURFACE3D | swisstopo | canopy height, trees | © swisstopo |
| SWISSIMAGE 10 cm | swisstopo | colour evidence for roofs, crops, tree type (no image pixels are copied into the map) | © swisstopo |
| swissBOUNDARIES3D | swisstopo | canton and municipal boundaries (`public/data/boundaries.json`) | © swisstopo |
| swissTLM3D (roads, railways) | swisstopo | street network, one-way carriageways and traffic rank for the road traffic (`public/data/roads.json`); carriageway and track heights at bridges and on structures, motorway axes | © swisstopo |
| swissBATHY3D | swisstopo | lake-bed depth for the water colour and the section where the canton border cuts a lake | © swisstopo |
| Amtliche Vermessung (DM.01-AV-CH), via geodienste.ch | Kanton Zug, Amt für Grundbuch und Geoinformation | land cover, roads, rail, walls, jetties | © Kanton Zug |
| Eidg. Gebäude- und Wohnungsregister (GWR) | Federal Statistical Office (BFS) | building names, class, year, floors (`public/data/buildings.json`) | © BFS, GWR |
| OpenStreetMap | OpenStreetMap contributors | the deer park on the Alpenquai and the row of trees along the quay, to place the Christmas market (`public/data/market.json`); the outline of the Zugersee, to route the boats (`public/data/boats.json`); the tennis court of the Salesianum; the platform outlines of Zug station; the lane counts, junctions, destinations and sign positions of the A4 and the A14 (`public/data/signs.json` and the motorway markings and signs in the tiles); the platform, shelter and retaining walls of the Walchwil Hörndli halt and the Oberdorfstrasse tunnel; the track, pitch, long-jump strip and all-weather court of the Röhrliberg sports ground in Cham; the outline, fairways, greens, tees, bunkers, hole lines and pins of the Golfpark Holzhäusern | © OpenStreetMap contributors, ODbL 1.0 |

swisstopo publishes its geodata under the OGD terms "open use, source must be stated" ([terms](https://www.swisstopo.admin.ch/en/terms-of-use-free-geodata-and-geoservices)). The Canton of Zug publishes its cadastral survey as "Freie Nutzung. Quellenangabe ist Pflicht." (free use, source must be stated), with no contract required ([geodienste.ch](https://www.geodienste.ch/services/av), [cantonal terms](https://zg.ch/de/planen-bauen/geoinformation/geoinformationen-nutzen/nutzungsbedingungen)). The terms for the GWR are published on [housing-stat.ch](https://www.housing-stat.ch). OpenStreetMap data is © OpenStreetMap contributors under the Open Database License ([copyright](https://www.openstreetmap.org/copyright)); the tiles are a produced work and need the attribution, and `market.json`, `boats.json` and `signs.json` are derived databases and stay under the ODbL. The market's layout follows the site plan and the opening hours published at [zugerweihnachtsmarkt.ch](https://www.zugerweihnachtsmarkt.ch/); no material from that site is copied. The ship courses follow the 2027 timetable and the event calendar of the Schifffahrtsgesellschaft für den Zugersee ([zugersee-schifffahrt.ch](https://www.zugersee-schifffahrt.ch/)) and the pier positions of the SBB stop places (opentransport.ch); the ship models follow the company's published photographs. No material from these sources is copied. The Coop City building follows public photographs (the façade builder's project pages, KartaView street-level imagery, Wikimedia Commons); no image material is copied. The Regierungsgebäude, the Hauptpost, St. Jakob in Cham and Kloster Frauenthal follow photographs on Wikimedia Commons, and the aviaries of the Ornithologischer Verein Zug follow Wikimedia Commons photographs and the club's website, each checked against SWISSIMAGE; no image material is copied. The same holds for Zug station, the Herti sports grounds, Institut Montana, the Ägeribad, the Feldhof estate, the Katastrophenbucht and the Reformierte Kirche. The façades of Johnson & Johnson, Park Tower, the Metalli, the Siemens site, the Zug-Schleife, the Untermüli, the Neuhofstrasse buildings, Partners Group in Zug and Baar, V-ZUG and the Papieri in Cham, St. Oswald, the Strandbad Zug, the Residenz Rigiblick, the Walchwil fish hatchery, the houses at Zugerstrasse 88 and 94 and the restaurant, Clubhaus and tee building of the Golfpark Holzhäusern follow photographs on Wikimedia Commons, espazium.ch, the pages of the architects, the owners, Migros Golf and the Stadt Zug, the architects' renderings, the Papieri brochure and KartaView street-level imagery (CC BY-SA 4.0), each checked against SWISSIMAGE and swissSURFACE3D; they are used as reference only and no image material is copied. The Bootshafen boats, the Stierenmarkt and the houses and boathouses on the Artherstrasse follow SWISSIMAGE and KartaView. These terms can change. Check them before you reuse the data at scale.

## What no licence here covers

- **The Zug flag motif.** The white–blue–white flag of the Canton of Zug, and its arms as drawn on the chapel tower of the Salesianum and on the attic of the Hauptpost, are public emblems. Neither the MIT licence nor CC BY applies to them. Its use is governed by the Swiss Coat of Arms Protection Act (Wappenschutzgesetz, SR 232.21).
- **Trademarks.** The "coop city" lettering drawn on the Coop City building on Bundesplatz is a trademark of Coop Genossenschaft. It appears because it is on the building. Neither the MIT licence nor CC BY grants any right to it.
- **Endorsement.** This project is not made, approved or endorsed by the Canton of Zug, swisstopo, the BFS, OpenStreetMap, Coop, the organisers of the Zuger Weihnachtsmarkt, the Schifffahrtsgesellschaft für den Zugersee, the See-Club Zug, the Ornithologischer Verein Zug, the Kloster Frauenthal, the SBB, the Federal Roads Office, the Institut Montana, the Stadt Zug, Johnson & Johnson, Partners Group, V-ZUG, Siemens, Migros Golf, the Golfpark Holzhäusern, its architects or the owners of the Papieri, the Metalli and the other buildings drawn from photographs. Do not present derived works as official products of these bodies.
- **Accuracy.** The map is an illustration. Façade colours and window patterns are stylised. Do not use the map for planning, legal or navigation purposes; use the official sources instead.
