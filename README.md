# Zug Isometrisch

**The Canton of Zug as one hand-drawn-looking isometric pixel-art map, computed from Swiss survey data.**
**De Kanton Zug als isometrischi Pixel-Art-Charte, grächnet us de Vermässigsdate vom Bund und vom Kanton.**

[**zugiso.app**](https://zugiso.app) · [English](#english) · [Schwiizertüütsch](#schwiizertüütsch) · [Method & validation](GEODATA.md) · [Licence](#licence)

![Zug Altstadt with the Zytturm, rendered at 2× native pixels](docs/altstadt.png)

<sub>Zug Altstadt at 2× native resolution. The Zytturm has its blue-and-white tiled roof. Every roof outline is a surveyed swissBUILDINGS3D roof plane.</sub>

---

## English

### What it is

One continuous drawing of the whole canton, served as map tiles. Pan, zoom, and click any building to see its entry in the federal building register.

| | |
|---|---|
| Area | 238.7 km², all eleven municipalities |
| Canvas | 86,016 × 47,104 px at 0.354 m per pixel |
| Buildings | 25,561 surveyed 3D solids; 22,581 joined to the federal register |
| Trees | 743,507, each one found individually in airborne LiDAR |
| Palette | 381 colours, fixed |
| Tiles | 5,374 WebP files in 9 zoom levels, 212 MB, transparent outside the canton |

![Zug town centre, the railway and the lakefront](docs/zug.webp)

<sub>Zug from the railway station to the lakefront and the Altstadt, zoom level 1.</sub>

### Why no diffusion model

[isometric.nyc](https://cannoneyed.com/projects/isometric-nyc) and [tiny.london](https://tiny.london/how/) render photogrammetry meshes with an orthographic camera. A fine-tuned image model then repaints each tile as pixel art. That method needs seam repair and a human check for invented detail, and it takes its colours from a photo texture.

Zug has better raw material than New York or London. It has survey-grade roof solids, a cadastral survey that records every wall and jetty, and LiDAR for the whole canton. With that data, the pixel art can be computed directly. The result is deterministic and has no seams. Every pixel traces back to a public record.

### How it works

| Step | Input | Output |
|---|---|---|
| Acquire | swissBUILDINGS3D 3.0 CityGML, cadastral survey (INTERLIS 1), GWR, swissALTI3D, swissSURFACE3D, SWISSIMAGE | triangulated buildings, land-cover polygons, height rasters |
| Analyse | canopy height model (surface minus terrain) | 743,507 trees with height, crown radius and type |
| Analyse | SWISSIMAGE colour per roof plane, and per square metre for solar panels | roof material: red tile, brown tile, slate, solar, green, …; 2,299 photovoltaic arrays (76,329 m²) on partly covered roofs |
| Render | one camera, one sun, one palette | 304 chunks of 2048 px: depth, normal and material per pixel, then cel shading, dither and outlines |
| Publish | level-0 tiles | 9-level WebP pyramid, building outlines for picking |
| Light | finished level-0 tiles, building register | `public/lights`: window thresholds by building class, street lamps on road edges in built-up areas |
| Route | cadastral survey track lines, swissALTI3D | `public/data/rails.json`: 6 through-routes with heights, tunnel stretches and platform stops |
| Road | swissTLM3D roads, swissALTI3D, survey bridge decks | `public/data/roads.json`: 8,269 street edges with heights, one-way carriageways, roundabouts, rank and cover |
| View | React, a tile canvas and one WebGL grade | continuous zoom, nearest-neighbour pixels when magnified, an ink-fog surround, the light of any hour in Zug, trains on the tracks and traffic on the roads |

The projection is 2:1 dimetric. The camera looks north-east from 30° elevation. The sun stands at 250° azimuth and 38° elevation. All textures, stripes and dither patterns are tied to world coordinates, so the chunks join without seams.

At the canton border the ground is cut as a section of earth down to 50 m below the lake (363.6 m) or 20 m under the surface where that is lower. Where the border cuts a lake, the section shows the water to the swissBATHY3D lake bed and the earth 25 m below it: 198 m of water where the Schwyz border crosses the Zugersee.

swissALTI3D is bare earth: it has no bridges, and under a track slab or a viaduct it shows the floor below. The terrain is graded to the swissTLM3D carriageways for 30 m around every bridge, so approaches meet the deck without a step. A track that stands 1.5 m or more above the terrain model where swissSURFACE3D has something at track level runs on a structure the survey does not outline: the slab of Zug station over its hall and the road underpass, the 77 m between the two railway bridges west of it, and a few short underpasses (1,047 m of track in 51 runs). There the terrain is raised to the track and steps down over 1 m beside it, so the rails never dip into the road below.

### Day and night

The clock in the corner starts at the current date and time in Zug and follows it until you move a slider. Time of day and day of year feed a solar-position model for 47.17° N, 8.52° E (Europe/Zurich, daylight saving included), so midsummer noon stands at 66° and midwinter noon at 19°. The sun's height sets the colour of sunlit pixels (white at noon, amber near the horizon), the colour of the shade (blue sky, then violet dusk), and how much colour the eye keeps. The fog around the canton and the page itself follow.

After dusk, windows and street lamps come on. Both come from the existing tiles, not from new geometry: `pipeline/lightmap.py` finds every window pixel by its exact palette colour, gives each window a random threshold, and assigns it to a home or a workplace through the building register. At the viewer, a window is lit when its threshold is below the share of lit windows at that hour: homes peak around 19:00, offices follow the working day, farm sheds and garages stay dark. Lamps sit on road edges inside built-up areas, at most two per 45 m cell. Far zoom levels hold window coverage instead of thresholds, so the canton glows in proportion to its building density.

**Limit:** the tiles were drawn under one sun, and the renderer's depth and normal buffers are not published. The grade changes light colour, shade colour and lamps. Shadow direction and length stay as baked, at 250° and 38°.

![Farmland at the edge of Zug with orchard trees and striped meadows](docs/farm.png)

<sub>Farmland at the edge of Zug, at 2×. Fields are striped along each parcel's long axis. Single LiDAR trees on farmland become orchard trees.</sub>

### Trains

Trains run on the tracks that the tiles show and follow a weekday timetable. No train runs between 00:00 and 05:00 on the clock; at 05:00 the first trips start, and the clock sets which trips are out.

The timetable puts 6–13 trains on the line at once and one at a platform in Zug every 2–3 minutes, and the start view holds no track. The train button beside the zoom keys flies to the nearest train in clear view and keeps it centred until you drag the map; zoom keeps working, and a second press hops to the next train. Between 00:00 and 05:00 it says why nothing runs.

`pipeline/rails.py` reads the cadastral survey's track lines (the same geometry the renderer draws), joins them at shared end points into a graph, and walks leaf-to-leaf through-routes by straightest continuation at every switch. Tunnels carry no track in the survey. Hermite connectors bridge those gaps (up to 700 m) and the train is hidden along them. Heights come from swissALTI3D, interpolated across bridges and tunnel portals, where the terrain model has no deck. Platform areas give the stops, and each stop carries the SBB station within 160 m of it (platforms elsewhere are dropped; Rotkreuz, which the survey draws without a platform on the Luzern line, gets a stop at the point of closest approach). Swiss double track is right-hand traffic, so each route stores which direction keeps right.

At the viewer, `src/trainart.js` ray-casts box models of SBB rolling stock at 64 headings into a sprite atlas at start-up: the double-deck RABe 511 and the FLIRT S-Bahn units, IC2000-style double-deck sets with a control car behind a Re 460, and freight behind a locomotive (container, tank and box wagons). `src/trains.js` runs the simulation at real speeds (S-Bahn 30.5–33.3 m/s, IC 38.9, freight 22.2) with acceleration, platform stops, dwell and following-distance braking. A second WebGL pass draws the sprites with the same grade as the tiles: sunlit and shaded colour, lit saloon windows after dusk, white headlights and red tail lights.

**Timetable.** `src/timetable.js` holds 359 trips, one per train that passes Zug on a Thursday (S1, S2, S5, S24, IR 75, IR 70, IR 46, IC 2, EC and a few peak IRs, plus S26 at Rotkreuz). It is generated by `pipeline/timetable.py` from `pipeline/timetable_src.json`, the SBB departure boards of 2026-12-10 for Zug and Rotkreuz. Each trip enters the canton at the border early enough to stand in Zug at the minute on the board, calls only at the stations of its line (IC, EC and IR 70 stop at Zug alone, IR 75 at Rotkreuz, Zug and Baar, S1 and S2 at every station), and leaves at the far border. S1 turns at Baar, S2 at Baar Lindenpark, S5 and S24 at Zug and S26 at Rotkreuz, so one train makes both legs of its line. Freight (1–3.5 trains an hour, on the trunk, the south line and the Rotkreuz routes) is random. The sim keeps to the board within a few minutes at Zug and makes the same number of first stops per hour (18 in the 09:00 hour). When the clock jumps, the trips in flight at the new time are wound forward to their places; while the clock plays through a day, trips repeat ten times faster instead. **Limit:** the timetable is that of one weekday in December, whatever the date on the clock. Terminating trains wait 60–150 s at their end station instead of the 4–8 minutes on the board, and both directions of a line share one track line, so opposing trains pass through each other.

**Depth.** The tiles are flat pictures, so a sprite on top of them would ride over platform canopies. `pipeline/cover.py` casts a ray from every metre of track toward the camera (30° up, from the south-west) through the swissBUILDINGS3D roof and wall triangles along the routes (1.1 M of them) and keeps the stretches where something hides a train 2.2 m above the rails (`cover` in `rails.json`; runs under 3 m are dropped). Each sprite pixel carries its position along the car. The shader looks up the route's cover at that spot and drops the pixel, so a train disappears under a canopy and comes out at the other end. **Limit:** only buildings and canopies hide trains, at one test height. Bridges, cuttings and trees do not, and without WebGL no trains are drawn.

### Road traffic

Cars, vans, lorries, buses and taxis drive the canton's 598 km of streets from swissTLM3D (`TLM_STRASSE`, release 2026-02). `pipeline/fetch_roads.py` reads only the road layer out of the national archive with HTTP range requests. `pipeline/roads.py` keeps paved, drivable lines (no paths, stairs, natural surfaces or general driving bans), clips them to the canton, lifts them onto swissALTI3D or onto the bridge decks of the survey, and joins them into a graph of 7,717 junctions and 8,269 edges. TLM marks divided carriageways but not their direction, so each carriageway takes the side of its twin that right-hand traffic implies; slip roads run away from the motorway (Ausfahrt) or toward it (Einfahrt), and roundabouts run anticlockwise. 469 lines end up one-way. TLM's traffic rank (motorway, through road, link road) and the road owner set how much each street carries.

At the viewer, `src/cars.js` keeps traffic only in and around the view, as many vehicles as the streets there carry at that hour: a weekday profile of Swiss counting stations (peaks at 07:00–08:00 and 17:00–18:00, 4 % of the peak at 03:00) times a peak density per lane by rank (34 vehicles per km on a through road in town such as Baarerstrasse, 16 on the motorway, 1–5 on residential streets). Each car follows the one ahead with the intelligent driver model, slows for bends and turns, and picks its way at each junction, weighted toward the bigger road and the straighter turn; it turns back only where there is no other way on. Edges short of their share are topped up from outside the screen, so fast roads stay as full as slow ones. No two vehicles pass through each other. Each movement across a junction (in on one lane, out on another) carries the strip a car of each size sweeps through it, and each pair of movements that cross or merge carries the stretch of each where the strips touch. A car takes a junction only when no car on a conflicting movement is still in that stretch and none with the right of way will get there first; cars from two lanes that merge go in turn, nearest first; and no car enters a junction it cannot leave, so a queue never blocks the cross traffic. 137 busy junctions in town (115 groups: nodes up to 30 m apart switch as one) get a 64 s two-phase signal. At the 35 roundabouts cars give way at the entry and go in only while the ring has room and their exit is not backed up. Where TLM draws the two carriageways of a motorway, or the two directions of a slip road, closer together than the lanes they carry, the lanes of each line move out to the right until 5 m of median (3.3 m elsewhere) lies between them; 203 lines move. In a 300 s test of 614 vehicles in the town centre at 17:30, the frames in which two vehicles overlap fell from 17,796 to 19. Lorries keep the Swiss night ban (22:00–05:00). At Zug station the taxi rank on Dammstrasse fills to 7 taxis at the peaks and empties to 1 at night, buses wait at the stands of the forecourt between the tracks, and a taxi or bus that leaves joins the streets. Depth works as for the trains, with bridge decks and tree crowns added to the occluders, tested 1 m above the road: 21 % of road metres are hidden from the camera. **Limit:** no lane changes, no parking, no pedestrians, the signals are guessed (the canton publishes no list of them), and a car that stands for 90 s in a gridlock the rules cannot clear fades out.

**Motorway markings and signs.** The A4 and the A14 carry their lane markings to the Swiss standard (SSV, VSS 40 851): a solid edge line on each side of the carriageway and broken lane lines of 6 m dashes and 12 m gaps, every 3.55 m from 0.7 m left of the TLM axis, as measured on SWISSIMAGE at Hünenberg. The number of lanes comes from OpenStreetMap. The direction signs stand where OpenStreetMap puts the gantries and exit signs: white on green boards on posts and gantries in the tiles, and at close zoom an overlay writes on them what they say, the destinations, the motorway number white on red, the exit or junction number on a white plate under the board (SSV 4.59) and a down arrow over each lane on gantry boards (67 boards, `pipeline/motorway.py`, `public/data/signs.json`).

### Christmas market, deer and cows

From 19 November to 23 December the Zuger Weihnachtsmarkt stands on the Alpenquai: 57 green huts along the lakeside promenade, the pavilion at the Bahnhofsteg, the Glühwii hut and the Cash Card Point, the Lichtergarten with its light trees and orbs, the carousel and the Elfendörfli, and the Fondue Chalet at the west end. The organiser's site plan is a sketch, so `pipeline/market.py` keeps its order and fits each piece to the ground: on the paved promenade of the cadastral survey, clear of buildings, of the water and of every LiDAR tree trunk, measured along the row of trees on the quay (OpenStreetMap). The market keeps its opening hours (Monday to Wednesday 11:30–21:00, Thursday to Saturday 11:30–22:00, Sunday 11:00–20:00, the first day from 17:00; the Fondue Chalet 17:00–23:00 on weekdays and 11:30–23:00 at weekends): counters are lit while a hut is open and shuttered when it is closed, garlands and orbs glow after dusk, and each hut throws a pool of warm light on the ground. The carousel turns on Wednesday afternoons.

Behind the market, six fallow deer (one buck, five does) live all year in their fenced park by Chamerstrasse. `src/market.js` moves them over the free ground of the enclosure, clear of the shelter and the trunks: they graze, stand, walk a few metres at a time and keep a little apart, and they lie down around midday and in the middle of the night, as fallow deer do. They are drawn a quarter larger than life so that they read at the map's scale. The huts and the deer are ray-cast at start-up like the trains, and the cover test works across the screen for each object and on a 0.5 m grid over the enclosure, so roofs and tree crowns hide them as they hide the cars.

184 cows graze in 26 pastures across the canton (`pipeline/cows.py`): discs of 30 m in a meadow of the survey that the orthophoto shows green, 35 to 65 m from a farm building of 150 m² or more, clear of buildings, trees and the parcel edge, on a slope of at most 22 % and at least 900 m apart. Each herd holds four to nine cows of one breed, Braunvieh on 18 pastures and red-and-white Fleckvieh on 8. From mid-April to mid-November they are out day and night: they graze from dawn and lie down to chew the cud around midday and through the night. In winter they are let out from 09:30 to 16:00 only, the outdoor exercise of the animal welfare ordinance.

### Boats on the lake

The three motor ships of the Schifffahrtsgesellschaft für den Zugersee run on its timetable: MS Zug (2003, 45.6 × 9.2 m, two saloon decks and a long wheelhouse lounge on top), MS Rigi (1992, 46.5 × 9.5 m, the upper saloon forward with an open deck aft, dressed overall with flags that light up after dark) and MS Schwan (17.2 × 3.6 m, a long low saloon in the style of the 1920s). From 18 April to 31 October the 2027 season runs courses A to D (D on Wednesdays from mid-June to mid-August) and, on Sundays from 9 May to 19 September, S1 and S2. In winter the ships sail only for events, kept as rules that fall on the same days each year as in December 2026: the Christmas apéro of MS Schwan, the Lichterschiff on the second and third Friday, the Sunday brunch, the fondue cruise and the New Year's Eve cruise from 19:30 to 00:30. The company does not publish which ship runs which course; here MS Zug runs the daily courses and MS Rigi the Sunday ones. Out of service MS Zug lies at the Bahnhofsteg and MS Rigi and MS Schwan alongside the two Schützenmatt piers, saloons dark; they back out of the pier before they turn.

`pipeline/boats.py` routes every leg between the piers (Zug Bahnhofsteg, Zug Schützenmatt, Cham, Oberwil, Buonas, Risch, Walchwil, Immensee, Arth) on a 10 m raster of the OpenStreetMap outline of the Zugersee: A* with a hard margin of 35 m from the shore and a soft one of 150 m, through the Kiemen narrows, then pulled straight where the water allows and rounded. A ship lies alongside each pier, leaves at the minute on the timetable, speeds up at 0.06 m/s², runs at the speed that makes the next stop on time (3.4–5.9 m/s) and slows at 0.05 m/s². Event cruises run laps of an 8.8 km ring round the north basin at about 2.4 m/s. Where a course leaves the canton (Immensee, Arth and the south of the lake) the map shows no ground, so the ship is not drawn there.

At 06:00 and 18:00 every day two six-seat racing shells of the See-Club Zug leave the club's jetty in the harbour, row 5 km south to the Eielen islet (Eiola) off Walchwil, round it and row back at 2:00 per 500 m (4.17 m/s): 10.3 km in 41 minutes, side by side once they are clear of the harbour, at 32 strokes a minute, with white lamps at bow and stern. **Limit:** ships dock along the shore line next to each pier rather than at its exact berth, public holidays run as weekdays, and nothing hides a boat (there is little on the water to do so).

### Observed and stylised

**Observed:** building geometry, roof planes, roof colour and solar arrays, terrain, land cover, roads, rail, walls, jetties, every tree position, its height, crown size and type.
**Stylised:** façade colour and window pattern. These are chosen from each building's register class and construction year. A 1650 town house gets shutters; a 1990 office block gets window bands; a residential tower gets floor slabs and flat windows, and a sports or storage hall gets cladding. Barns and stables are timber, and schools and institutes built before 1919 keep punched windows. A few landmarks are drawn from photographs: the Bossard Arena has its bronze expanded-metal skin, a dark glass band and the light grey edge of its overhanging roof, the Uptown tower its bronze window bands, and Park Tower its black grid with pale cyan glass. The Salesianum (St. Karlshof) has its cream baroque manor with white shutters and pilasters, the chapel tower with the Zug arms, a copper skirt, a slate belfry and a copper spire, the lantern on the ridge, two glasshouses and the red tennis court; Villa Unterer Frauenstein on Artherstrasse is white with grey shutters and an attic frieze. Coop City on Bundesplatz is rebuilt from its parts, as the cadastral survey (ground floor and the outline of the floors above), the swissSURFACE3D roof heights and photographs show it: a core of frosted white glass that reaches the pavement only at its four corners, with "coop city" in orange-red, read upwards, on the two southern ones (lit after dark); on each side a box of two sales floors that cantilevers 6.3 m or 3.1 m over a glazed shop front, three of them hung with stainless steel mesh and the one over the main entrance in clear glass; and on the roof terrace, behind a mesh parapet, a top floor of flats glazed between white piers round a planted courtyard. The Regierungsgebäude on the Postplatz is sandstone, with a rusticated ground floor of round-arched windows, a piano nobile of hooded windows, a frieze of oculi under the cornice and an arcade of tall arched windows in the risalits under a slate roof. The Hauptpost of 1902 opposite has a granite ground floor, giant pilasters, a mansard of red-brown tiles with dormers, a bowed centre with columns and a balustraded attic with the arms of Zug, and a tiled dome with a lantern. St. Jakob in Cham is white with grey pilasters and tall arched windows; its tower carries a gold clock dial on each face, a slate octagonal belfry and a copper needle spire to 503 m. Kloster Frauenthal has its church under near-black tiles with a square red ridge turret (flared skirt, belfry, a clock gable on each face, needle spire to 426 m) and a small lantern turret, and convent wings with green shutters and red-cheeked dormers. The aviaries of the Ornithologischer Verein Zug are drawn see-through: the Fasanerie of 1925, wire mesh on a green steel frame round the red Fasanenhaus, and the Neue Voliere of 1987, a service block with rows of black-framed mesh cages and pyramid-roofed pavilions. Zug station (2003) keeps the ribbed glass of its atrium roof; its platform canopies, which the survey has as bare roofs, are rebuilt with a 0.55 m anthracite fascia and a row of columns every 12 m, and the platforms, which the survey draws as track bed, are paved from their OpenStreetMap outlines with the white safety line 0.8 m in from the edge. The Herti sports grounds have their lines as SWISSIMAGE shows them: the stadium pitch (105 × 68 m) of natural grass mown in bands, the brighter artificial-turf pitches, a junior pitch lined in yellow, the six-lane athletics oval in blue tartan with its throwing sectors, and seven floodlight masts (four of 22 m, three of 14 m) measured by their shadows. The Feldhof estate (2003–08) is white render under green roofs. Institut Montana on the Zugerberg has its cream main building of 1902 with green shutters and a dark timber top storey, the pink Dependance, the timber chalet and two clay courts end to end. The Ägeribad in Unterägeri has grey timber slats over a glazed ground floor, solar panels on the upper roof, the beach volleyball court, the jetty, a diving raft off the beach and the white flume that loops twice beside the pool hall. At the Katastrophenbucht, the bay left by the Vorstadt slide of 5 July 1887, the back wall of the gallery under the road shows the 21 trompe-l'oeil colour fields Maria Bettina Cogliatti painted in 1998, warm at the south end and blue at the north, and a fountain jet rises from the bay. The Reformierte Kirche (1904–06), the "English church", is rock-faced grey ashlar under a red-brown roof. Newer buildings in Zug have their window grid set by bay, window and floor sizes measured on photographs: Johnson & Johnson on the Gubelstrasse in warm white limestone; the Metalli in sandstone and ochre, with the glass barrel vault over its mall street; the OPUS buildings on the Siemens site in pale aqua with dark ribbon windows, beside the white boiler-house chimney; Valerio Olgiati's Zug-Schleife in red concrete; the Untermüli in cream render with red brick bands; the gold pilasters of Quadrolith and Neuhof II on the Neuhofstrasse; Partners Group on the Zugerstrasse in glass between stainless steel columns; and the V-ZUG works with Zephyr Ost, Mistral and the gold and petrol checker of the ZUGgate high-bay store. St. Oswald has its green copper skirt, its slate needle with a gilt ball and cross, and clock dials on the tower. The Stierenmarkt halls stand under brown tiles round a clear square. The Strandbad, reopened in May 2026, has its arc of two larch buildings under solar panels and the new sandy bay between the boulder groynes. The Bootshafen holds 208 boats at its jetties and quay, 193 of them sailing yachts with masts. The boathouse at Artherstrasse 186 has larch boards, a red roof and a crimson turret with a slate spire. In Walchwil the Residenz Rigiblick (Zugerstrasse 48–54) has its four houses of white slabs, glass ribbons and silver panels, the fish hatchery its teal boards with white fish, and the houses at Zugerstrasse 88 and 94 their terraces that span the cantonal road on a row of columns. The Hörndli halt has its platform, glass shelter and retaining wall, and the Oberdorfstrasse its curved tunnel. In Cham the Papieri has its white paper-machine hall, the boiler house, the silo and the new towers; the Röhrliberg sports ground has its red 400 m track with a six-lane sprint straight, the javelin runway, two shot-put areas, the long-jump strip and the pitch, and next to it the traffic-training course on the roof of the hall. In Baar the Partners Group campus has the white Greenery, the brick factories with arched windows and two glass bridges between them. The Golfpark Holzhäusern in Risch (113 ha: the 18-hole course, the 9-hole course and the 6-hole academy) has its fairways mown in stripes along each hole, its greens and tees close-mown and brighter, its bunkers, a red flag on each of its 40 greens (drawn 1.4 times life size) and the driving range with its tee building, all from the OpenStreetMap outlines checked against SWISSIMAGE (`pipeline/golf.py`). Its restaurant by the clubhouse is a cage of paired larch posts round three storeys on the slope, a glazed core behind terraces with lattice railings and white blinds; the Clubhaus beside it is a white house with shutters under a half-hipped roof, and the tee building has larch boards and glass under a copper-edged roof. They follow the architects' renderings and Migros Golf photographs, with the outline and heights from SWISSIMAGE and swissSURFACE3D.

Two things are on no survey: a rubber duck some seven metres long in a pond in Hünenberg, and a Zuger Kirschtorte eight metres across, a slice cut out on the side towards the camera, beside a hay barn east of Oberägeri. Both are large enough to see close up and small enough to miss from afar.

**Trees.** The canopy model reads anything raised above the terrain that the survey does not class as a building, so platform and bus canopies, carports and open sheds on pillars came out as trees. A crown within 1.5 m of a raised swissBUILDINGS3D roof that does not rise 2.5 m above that roof is dropped (3,506 crowns), as are crowns on motorway lanes, bridge decks, railway land and platforms.

**Solar panels.** A roof pixel of SWISSIMAGE (1 m) is a panel candidate when it is dark and leans blue (mean below 75, blue at least 3 above red). A 3×3 opening drops the shade lines of parapets. An array must cover 8 m² and look like modules: not as dark as deep shade (mean 33 or more), clearly blue (blue 6 above red) and with the texture of module joints, which rules out smooth dark slate and eternit. An array on a flat roof with roof 3.5 m higher within 4 m is shade cast by that roof and is dropped. A plane that is 80 % candidates keeps its plane colour, and one 60 % under arrays becomes solar as a whole. **Limit:** SWISSIMAGE is not a true orthophoto, so arrays on tall buildings can sit a metre or two off, and arrays in shade or of grey modules are missed.

### Validation

[`pipeline/validate.py`](pipeline/validate.py) tests the output against evidence that the renderer did not use.

| Check | Result |
|---|---|
| The register's own coordinate for 23,656 buildings, projected with the map camera | 98.6 % fall inside the drawn building |
| Click at that point | 93.9 % return the right building; the rest are behind a taller building in front |
| 97.5 M visible pixels from 400 random tiles | 0 off-palette pixels |
| Colour step across 301 chunk borders, 301 tile borders, and inside a tile | 32.6, 33.0, 33.2: the chunk borders cannot be seen |
| 3D buildings against cadastral footprints | 25,561 against 26,233 (97.4 %) |

Details: [GEODATA.md](GEODATA.md).

### Run it

Viewer (Node 22):

```bash
npm install
npm run dev
```

Pipeline (Python 3.12 and [uv](https://docs.astral.sh/uv/); about 10 GB RAM with 3 render workers and 4 GB disk). The data is downloaded to `pipeline/.raw` and intermediate products go to `pipeline/.work`. Set `ZUG_RAW` and `ZUG_WORK` to use other folders.

```bash
cd pipeline
uv sync
uv run python fetch_buildings.py   # swissBUILDINGS3D 3.0, 49 sheets
uv run python parse_av.py          # cadastral survey -> land cover, walls, jetties
uv run python fetch_rasters.py     # swissALTI3D, swissSURFACE3D, SWISSIMAGE
uv run python buildings.py         # merge, clip, join the building register
uv run python trees.py             # trees from the canopy height model
uv run python prep.py              # roof colours, crops, land polygons, structures
uv run python golf.py              # golf course features from OpenStreetMap (ODbL)
rm -rf .work/tiles/done            # render.py skips the chunks flagged here; clear them to redraw all
uv run python render.py all 3      # about 15 min on 4 cores
uv run python pyramid.py           # zoom pyramid and viewer data
uv run python lightmap.py          # night-light tiles from the finished tiles, about 2 min
uv run python rails.py             # train routes from the survey tracks, swissALTI3D and the building sheets of fetch_buildings.py
uv run python fetch_roads.py       # swissTLM3D road layer, read out of the national archive by range requests
uv run python roads.py             # street graph, one-way carriageways, heights and cover for the traffic
uv run python market.py            # Christmas market layout, deer park and their cover
uv run python boats.py             # ship courses, piers, timetable and the rowing course on the lake
uv run python timetable.py         # src/timetable.js from timetable_src.json
uv run python validate.py          # the checks above
```

Render one place without the full run (LV95 east, north, height, width, height in px, name, scale):

```bash
uv run python render.py preview 2681616 1224461 430 1600 1000 zytturm 2
```

### Repository

```
pipeline/   acquisition, analysis, renderer, pyramid, night lights, train routes, street graph, validation (Python)
src/        viewer: tile engine, WebGL light grade, sun model, clock, trains, road traffic, Christmas market and deer, boats, building picker, interface (React)
public/     tiles/{level}/{x}_{y}.webp, lights/{level}/{x}_{y}.webp and data/*.json; atlas.json
            carries a content hash `v` that the viewer adds to every tile URL, so regenerated
            tiles bypass browser caches
docs/       images for this page
```

---

## Schwiizertüütsch

### Was es isch

Ei einzigi Zeichnig vom ganze Kanton, als Kachle uf em Netz. Mer chan schiebe, zoome und uf jedes Huus klicke, und denn chunnt de Iitrag us em eidgenössische Gebäuderegister.

| | |
|---|---|
| Flächi | 238,7 km², alli elf Gmeinde |
| Bild | 86 016 × 47 104 Pixel, 0,354 m pro Pixel |
| Hüüser | 25 561 vermässni 3D-Körper; 22 581 mit em Gebäuderegister verchnüpft |
| Bäum | 743 507, jede einzeln us de Lidar-Laserdate usegläse |
| Farbe | 381, fix |
| Kachle | 5374 WebP-Dateie i 9 Zoomstuefe, 212 MB, dusse transparänt |

![De ganz Kanton Zug als Diorama](docs/canton.webp)

<sub>De ganz Kanton, mit em Zugersee, em Ägerisee und em Erdschnitt am Rand, wie bi SimCity 2000.</sub>

### Werum kei KI-Bildmodell

Bi [isometric.nyc](https://cannoneyed.com/projects/isometric-nyc) und [tiny.london](https://tiny.london/how/) wird es 3D-Fotomodell vo de Stadt fotografiert, und es trainierts Bildmodell malt denn jedi Kachle als Pixel-Art neu. Das git Nööt a de Kachlegränze, s Modell erfindet Sache dezue, und d Farbe chömed vo de Foto.

Z Zug händ mer besseri Rohdate: vermässni Dächer, d amtlichi Vermässig mit jeder Muur und jedem Steg, und Lidar für de ganz Kanton. Drum wird jedes Pixel diräkt grächnet. Es git kei Zuefall und kei Nööt, und jedes Pixel gaht uf en öffentliche Datesatz zrugg.

### Wie s funktioniert

| Schritt | Iigab | Resultat |
|---|---|---|
| Hole | swissBUILDINGS3D 3.0, amtlichi Vermässig (INTERLIS 1), GWR, swissALTI3D, swissSURFACE3D, SWISSIMAGE | Hüüser als Drüecksnetz, Bodebedeckig, Höchimodell |
| Uswerte | Vegetationshöchi (Oberflächi minus Terrain) | 743 507 Bäum mit Höchi, Chronebreiti und Art |
| Uswerte | SWISSIMAGE-Farb pro Dachflächi, und pro Quadratmeter für Solarpanel | Dachmaterial: rots Ziegel, bruuns Ziegel, Schiefer, Solar, grüen …; 2299 Solaraalage (76 329 m²) uf teilwiis belegte Dächer |
| Zeichne | ei Kamera, ei Sunne, ei Farbpalette | 304 Stück à 2048 Pixel: Tüüfi, Normale und Material pro Pixel, denn Schattierig, Raster und Umriss |
| Publiziere | Kachle uf Stuefe 0 | WebP-Pyramide mit 9 Stuefe, Hüüserumriss zum Aaklicke |
| Lüchte | fertigi Kachle uf Stuefe 0, Gebäuderegister | `public/lights`: Fänschter nach Gebäudeklass, Strassälaterne a de Strasserändere im Siedligsgebiet |
| Gleis | Gleislinie us de amtliche Vermässig, swissALTI3D | `public/data/rails.json`: 6 Durchgangsroute mit Höchi, Tunnelstrecke und Perronhalt |
| Strasse | swissTLM3D-Strasse, swissALTI3D | `public/data/roads.json`: Strassenetz mit Höchi, Iibahnstrasse, Kreisel und Verdeckig |
| Aaluege | React, ei Kachle-Canvas und ei WebGL-Abtönig | stuefeloses Zoome, scharfi Pixel bim Vergrössere, Tinte-Näbel rundume, s Liecht vo jeder Stund i Zug, Züüg uf de Gleis und Verchehr uf de Strasse |

D Kamera luegt vo Südweste här uf 30° Höchi. D Sunne staht im Westsüdweste uf 38°. Die Uhr i de Eggen zeigt zersch d aktuell Zyt z Zug; mit de Schiebere gsiet mer s Liecht vo jeder Stund und jedem Tag im Jahr. Nach em Dunkel gönd d Fänschter und d Strassälaterne aa, d Schatte blibed aber, wie si zeichnet sind. Alli Muster sind a de Wältkoordinate feschtgmacht, drum gseht mer d Gränze zwüsche de Stück nöd.

Am Kantonsrand isch de Bode als Schnitt dur d Ärde zeichnet, bis 50 m under em Seespiegel. Wo d Gränze dur en See gaht, gseht mer s Wasser bis zum Seebode us swissBATHY3D: 198 m, wo d Schwyzer Gränze de Zugersee schnydet. swissALTI3D hät kei Brugge, und under ere Gleisplatte zeigt s de Bode drunder. Wo es Gleis 1,5 m oder meh über em Terrain staht und swissSURFACE3D det öppis uf Gleishöchi hät, wird s Terrain uf d Gleishöchi glüpft: d Platte vom Bahnhof Zug über de Halle und de Unterfüehrig, d 77 m zwüsche de zwei Bahnbrugge wäschtlich devo und es paar churzi Unterfüehrige. So tauchet d Schiene nie i d Strass drunder.

### Züüg

Uf de Gleis, wo d Kachle zeiged, fahred Züüg. Si fahred na emene Wärchtigsfahrplan: 359 Fahrte, us de SBB-Abfahrtstafle vo Züüg und Rotchrüüz (`pipeline/timetable.py`), mit Halt nume i de Stazione vo de Linie (IC und EC halted nume z Züüg), S1, S2, S5, S24 und S26 wändet a de Ändstazion. Zwüsche 00:00 und 05:00 uf de Uhr fahrt keine. Gleis, Höchi, Tunnel und Perron chömed us de amtliche Vermässig und swissALTI3D (`pipeline/rails.py`), d Wagemodell wärded im Viewer pixelwiis grächnet (`src/trainart.js`). D Züüg-Taschte näbed de Zoom-Taschte flügt zum nächschte Zug und blibt dra, bis mer d Charte zieht. **Tüüfi:** d Kachle sind flach, drum schnydet `pipeline/cover.py` mit Strahle dur d Dächer und Wänd vo swissBUILDINGS3D uus, wo es Dach de Zug vom Bahnsteig här verdeckt; de Zug verschwindet under em Perrondach. **Grenzi:** Brugge, Iischnitt und Bäum verdecked nüt.

### Verchehr

Uf de Strasse fahred Auto, Lieferwäge, Laschtwäge, Büs und Taxi. S Strassenetz chunnt us swissTLM3D (`pipeline/roads.py`): 598 km Strasse mit Höchi, Iibahnstrasse, Autobahnuuffahrte und Kreisel. Wie vill Verchehr, hängt vo de Stund ab: am meischte am 7i am Morge und am 5i am Abig, z Nacht fascht nüt. D Auto halted a de Ample und lönd im Kreisel de Vortritt, Laschtwäge fahred zwüsche 22:00 und 05:00 nöd. Am Bahnhof Zug warted d Taxi a de Dammstrass, i de Stosszyte bis 7. **Grenzi:** kei Spurwächsel, kei Parkplätz, und wo Ample stönd, isch gschätzt.

Uf de A4 und de A14 sind d Fahrstreife markiert, wie s in de Schwiiz vorgschriebe isch (SSV, VSS 40 851), und d Wegwiiser stönd det, wo s OpenStreetMap hät: wiiss uf grüen, mit de Nummere vo de Uusfahrt. Vo nöchem gseht mer, was druf staht.

### Wienachtsmärt, Hirsche und Chüe

Vom 19. November bis zum 23. Dezämber staht de Zuger Wienachtsmärt am Alpenquai: 57 grüeni Hüüsli a de Seepromenade, de Pavillon bim Bahnhofsteg, s Glühwii-Hüüsli und de Cash Card Point, de Liechtergarte, s Karussell mit em Elfendörfli und am wäschtliche Änd s Fondue-Chalet. De Plan vom Veraastalter isch e Skizze; `pipeline/market.py` haltet d Reihefolg und stellt jedes Stück uf de Bode: uf d Promenade us de amtliche Vermässig, nöd uf es Huus, nöd is Wasser und nöd a en Baumstamm. D Hüüsli händ ihri Öffnigszyte (Mäntig bis Mittwuch 11:30–21:00, Donnschtig bis Samschtig 11:30–22:00, Sunntig 11:00–20:00, am erschte Tag ab 17:00; s Fondue-Chalet under de Wuche 17:00–23:00, am Wuchenänd 11:30–23:00): offe isch d Theke hell, zue isch de Lade abe, und nach em Iidunkle lüüchted d Girlande und d Kugle. Am Mittwuchnamittag draiht s Karussell.

Hinder em Märt läbed s ganz Jahr sächs Damhirsche, ein Hirsch und füf Hirschchüe, im iizüünte Park a de Chamerstrass. Si grased, stönd, laufed es paar Meter und legged sich am Mittag und mitts i de Nacht anne. Si sind e Viertel grösser zeichnet, als si sind, susch gsäch mer si nöd.

184 Chüe weided uf 26 Weide im ganze Kanton, immer näbed emene Puurehof (`pipeline/cows.py`): uf 18 Weide Braunvieh, uf 8 Fleckvieh. Vo Mitti April bis Mitti November sind si Tag und Nacht dusse, grased am Morge und legged sich am Mittag und z Nacht zum Widerchäue anne. Im Winter sind si nume vo 09:30 bis 16:00 dusse.

### Schiff uf em See

Di drü Motorschiff vo de Schifffahrtsgsellschaft für de Zugersee fahred na ihrem Fahrplan: s MS Zug (2003, 45,6 × 9,2 m), s MS Rigi (1992, 46,5 × 9,5 m, mit Fahne über s ganz Schiff, wo z Nacht lüüchted) und s MS Schwan (17,2 × 3,6 m). Vom 18. April bis zum 31. Oktober fahred d Kürs A bis D vo de Saison 2027, am Sunntig vom 9. Mai bis zum 19. September dezue S1 und S2. Im Winter fahred d Schiff nume für Aaläss: Wienachtsapéro, Liechterschiff, Brunch, Fondue und Silväschterfahrt bis am 00:30. Wele Kurs mit welem Schiff fahrt, isch nöd publiziert; da fahrt s MS Zug under de Wuche und s MS Rigi am Sunntig. `pipeline/boats.py` sucht für jedi Fahrt de Wäg über de See (A* uf em OSM-Umriss vom Zugersee, wiit vom Ufer, dur d Chiemen-Änge). Wo de Kurs us em Kanton uusefahrt (Immensee, Arth), isch kei Bode zeichnet, drum gseht mer s Schiff det nöd.

Am 06:00 und am 18:00 fahred jede Tag zwei Sächser-Rennboot vom See-Club Zug us em Hafe, rueded 5 km südwärts zur Insle Eiola bi Walchwil, um si ume und zrugg, im Tempo 2:00 uf 500 m: 10,3 km i 41 Minute, mit wiisse Lampe vorne und hine.

### Was gmässe und was erfunde isch

**Gmässe:** d Form vo jedem Huus, d Dachflächene, ihri Farb und d Solaraalage druf, s Terrain, d Bodebedeckig, Strasse, Bahn, Muure, Steg, und vo jedem Baum de Standort, d Höchi, d Chrone und d Art.
**Stilisiert:** d Fassadefarb und d Fänschter. Die wärded us de Gebäudeklass und em Baujahr im Register abgleitet. Es Altstadthuus vo 1650 überchunnt Fänschterläde, es Büro vo 1990 Fänschterbänder, es Wohnhochhuus Gschossplatte. Schüüre und Ställ sind us Holz. Es paar Wahrzeiche sind na Fotene gmaalt: d Bossard Arena mit ihrer Bronzehaut und em hellgraue Rand vom uskragende Dach, s Uptown mit Bronze-Fänschterbänder, de Park Tower mit sim schwarze Raster und hellblaue Glas, s Salesianum (St. Karlshof) mit em Herrehuus, de Kapälle mit em Zuger Wappe am Turm, de Gwächshüüser und em rote Tennisplatz, d Villa Unterer Frauestei a de Artherstrass, und d Coop City am Bundesplatz: en Kern us mattem wiissem Glas, wo nur a de vier Egge bis uf de Bode gaht, mit «coop city» uf de zwei südliche Egge, uf jeder Siite e Kiste mit zwei Verchaufsgschoss, wo 6,3 oder 3,1 m über d Schaufänschter uskraget, drü devo mit Edelstahlgwebe, und uf em Dach e zrugggsetzts Wohngschoss um en grüene Innehof. Derzue chömed s Regierigsgebäude am Postplatz us Sandstei mit Rundbogefänschter, Ochseauge under em Gesims und Schieferdach; d Hauptpost vo 1902 mit Granit-Erdgschoss, Mansarde, em gwölbte Mittelbau mit Säule und em Zuger Wappe uf de Attika und de Kuppele; d Kirche St. Jakob in Cham mit goldige Zifferblätter, Schiefer-Glockestube und Kupferhelm bis uf 503 m; s Kloster Frauetal mit em rote Dachreiter über em Chor, em chliine Laternetürmli und de Gaube mit rote Wange; und d Volière vom Ornithologische Verein Zug, wo me dur s Drahtgflecht dure gseht: d Fasanerie vo 1925 um s rote Fasanehuus und d Neui Volière vo 1987 mit ihrne Chäfig und Pavillon. Derzue de Bahnhof Zug mit em Glasdach vom Atrium, de Perrondächer uf ere Reihe Stüd und de Perron mit de wiisse Sicherheitslinie; d Sportaalag Herti mit em Rase in Streife, em blaue Leichtathletik-Oval und de Flutliechtmaschte; de Feldhof wiiss mit grüene Dächer; s Institut Montana uf em Zugerberg mit em Huuptgebäude vo 1902, de rosa Dependance, em Chalet und de zwei Sandplätz; s Ägeribad mit de Holzlamälle, em Steg, em Floss und de wiisse Rutschbahn; d Katastrophebucht vo 1887 mit de 21 Farbfälder vo de Maria Bettina Cogliatti und em Springbrunne; und di reformiert Chile («English Church») us grauem, ruuch bhauenem Stei. Neu sind au d Fassade vo de neuere Bauten z Zug na Fotene gmässe: Johnson & Johnson a de Gubelstrass us warmwiissem Kalchstei, s Metalli us Sandstei und Ocker mit em Glasgwölb über de Ladestrass, d OPUS-Bauten uf em Siemens-Areal hellblaugrüen mit dunkle Fänschterbänder und em wiisse Hochkamin, d Zug-Schleife vom Valerio Olgiati us rotem Beton, d Untermüli crèmefarbig mit rote Backsteibänder, s Quadrolith und de Neuhof II mit goldige Pilaster, Partners Group a de Zugerstrass us Glas zwüsche Edelstahlstüd und d V-ZUG mit em Zephyr Ost, em Mistral und em gold-petrolfarbige Schachbrett vom ZUGgate. St. Oswald hät sin grüene Kupferrock, de Schieferhelm mit goldiger Chugle und Chrüz und d Zifferblätter. D Halle vom Stieremärt stönd under brune Ziegel um en ufgruumte Platz. S Strandbad, wo im Mai 2026 neu ufgange isch, hät sin Boge us zwei Lärchehüüser under Solarzälle und di neu Sandbucht zwüsche de Steibuhne. Im Bootshafe ligged 208 Boot, 193 devo Segelschiff mit Mast. S Bootshuus a de Artherstrass 186 hät Lärchebretter, es rots Dach und es rots Türmli mit Schieferhelm. Z Walchwil hät d Residenz Rigiblick (Zugerstrass 48–54) ihri vier Hüüser us wiisse Platte, Glasbänder und silbrige Paneel, d Fischbrutaastalt ihri petrolfarbige Bretter mit wiisse Fisch, und d Hüüser a de Zugerstrass 88 und 94 ihri Terrasse, wo uf ere Reihe Stüd über d Kantonsstrass gönd. D Haltestell Hörndli hät ihre Perron, s Glashüüsli und d Stützmuur, und d Oberdorfstrass ihre krumme Tunnel. Z Cham hät d Papieri ihri wiiss Papiermaschinehalle, s Chesselhuus, de Silo und di neue Türm; d Sportaalag Röhrliberg ihri roti 400-m-Bahn mit de sächsspurige Sprintgrade, em Speeraalauf, zwei Kugelstoss-Plätz, de Weitsprung-Aalag und em Rase, und dernäbe de Verkehrsgarte uf em Dach vo de Halle. Z Baar hät de Campus vo Partners Group s wiiss Greenery, d Backstei-Fabrike mit Bogefänschter und zwei Glasbrugge dezwüsche. De Golfpark Holzhüüsere z Risch (113 ha: de 18-Loch-Platz, de 9-Loch-Platz und d 6-Loch-Akademie) hät sini Fairways, wo i Streife em Loch naa gmäjt sind, d Greens und d Abschläg hell und churz gschnitte, d Bunker, uf jedem vo de 40 Greens e roti Fahne (1,4-mal so gross wie i Würklichkeit) und d Driving Range mit em Abschlaggebäude, alles us de OpenStreetMap-Umriss, mit SWISSIMAGE verglichä. S Restaurant bim Clubhuus isch en Chäfig us paarwiis Lärchepföste um drü Gschoss am Hang, en verglaste Kern hinder Terrasse mit Rautegländer und wiisse Store; s Clubhuus dernäbe isch es wiisses Huus mit Läde und eme Krüppelwalmdach, und s Abschlaggebäude hät Lärchebretter und Glas under eme Dach mit Kupferrand. Die sind na de Visualisierige vo de Architekte und na Fotene vo Migros Golf gmacht, Umriss und Höchine us SWISSIMAGE und swissSURFACE3D.

Zwei Sache stönd i keinere Vermässig: es Gummiäntli, öppe sibe Meter lang, imene Weiher z Hünenberg, und e Zuger Chriesitorte vo acht Meter Durchmässer näbed ere Schüür östlich vo Oberägeri, mit eme Stuck usegschnitte.

### Prüefig

[`pipeline/validate.py`](pipeline/validate.py) prüeft s Resultat gäge Date, wo de Renderer nie gseh hät.

| Prüefig | Resultat |
|---|---|
| Registerkoordinate vo 23 656 Hüüser, mit de Kamera projiziert | 98,6 % landed im zeichnete Huus |
| Klick uf de Punkt | 93,9 % gänd s richtige Huus; de Räst staht hinder emene höchere Huus |
| 97,5 Mio. sichtbari Pixel us 400 Zuefallskachle | 0 Pixel usserhalb vo de Palette |
| Farbsprung a 301 Stückgränze, 301 Kachlegränze und innerhalb vo de Kachle | 32,6, 33,0, 33,2: kei Naht |
| 3D-Hüüser gäge Grundriss vo de amtliche Vermässig | 25 561 gäge 26 233 (97,4 %) |

### Sälber laufe lah

De Viewer: `npm install` und `npm run dev`. D Pipeline: `cd pipeline`, `uv sync`, denn d Skript i de Reihefolg wie im englische Teil obe. Die ganz Zeichnig bruucht öppe 15 Minute uf 4 Kärn.

---

## Licence

| What / Was | Licence / Lizänz |
|---|---|
| Code: `src/`, `pipeline/`, config | [MIT](LICENSE) |
| Map tiles and images / Kachle und Bilder: `public/tiles/`, `docs/` | [CC BY 4.0](LICENSE-DATA.md) |
| Data files / Datedateie: `public/data/`, `pipeline/places.json` | Upstream terms (`market.json`, `boats.json`: ODbL), see [LICENSE-DATA.md](LICENSE-DATA.md) |

When you reuse the map, credit it like this / Bi de Wiiterverwändig bitte so aagä:

> Zug Isometrisch by xadcv, CC BY 4.0. Contains data © swisstopo, © Kanton Zug (Amtliche Vermessung), © BFS (GWR), © OpenStreetMap contributors.

The Zug flag is a public emblem and is covered by neither licence. This is not an official product of the Canton of Zug, swisstopo or the BFS.
D Zuger Fahne isch es öffentlichs Hoheitszeiche und under keinere vo dene Lizänze. Das isch kei offiziells Produkt vom Kanton Zug, vo swisstopo oder vom BFS.
