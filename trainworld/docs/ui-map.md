[Back to the spec](../SPEC.md) · Interface: [panels](ui-panels.md) · [windows](ui-windows.md) · [inspectors](ui-inspectors.md) ·
**the network on the map** · [demand views](ui-demand-views.md) · [building](ui-building.md)

# 8. Interface: the network on the map

Track, stations and trains are drawn by our own WebGL2 renderer on a canvas over the basemap
(`map/renderer.ts`; why and how in [architecture.md](architecture.md) 7). The basemap is
Positron, repainted (`map/basemap.ts`) so the network reads first: warm paper land, soft teal
water, sage parks and woods, place names faint grey. Roads have three weights (motorways, main
roads, everything else), one colour and no casings; the smallest classes appear only from zoom 11
(streets) and 14 (paths); minor road names, road shields and the basemap's railways and buildings are hidden.
Positron has no shop or food icons, so the airport symbols are the only icons left: the black dot it draws beside a city, town or village name is removed (the name stays, centred on the place) because it reads as a gameplay dot [T-978]; the start menu's map hides those names too [T-974].
Basemap labels are plain one-colour text with no halo, the palette's label grey a little darker
(light) or lighter (dark) so it holds over water and shade [T-1692]. Fewer show at once: suburbs,
islands and villages start at zoom 12, towns at 9, small rivers at 12, river and strait names at 8,
main road names at 13.5, airports at 12, and every label keeps 10 px clear (28 px round city and
town names), so of two close cities the larger wins. The dark theme
is the same three hues deep and muted (dark warm brown-grey land, deep teal, dark sage), by paint
properties only, so switching theme reloads no style or tiles [T-039, T-676]. The light and dark
map colours (land, water, park, road, labels, the casing, the map ink, a switched-off blueprint,
the shade outside the focused city, the save thumbnail's track) are one table,
`game/shadeTable.ts`, whose named palette values at the top are the ones to retune by hand (read
through `game/shades.ts`) [T-543].

**Satellite** [T-3249]: Settings > Map has a Map | Satellite switch beside Flat / Globe, off by default and remembered with the other map settings. Its hover says the imagery is low resolution outside Japan and the US.

- With Satellite on, three raster layers (`map/basemap.ts`) sit over the drawn map's fills and minor roads: Sentinel-2 cloudless 2024 from EOX everywhere (10 m, soft past zoom 14), GSI's photos over Japan (to zoom 18) and USGS NAIP over the contiguous US (to zoom 16) on top of it, each fetching only inside its box, each source's credit in the map's attribution control.
- A regional picture covers the Sentinel-2 one only where it has one [T-7605]: both servers paint the rest of their tiles in flat colors (GSI white land, a sea in navy shades by depth and black; USGS white), listed per source in `SAT_SOURCES`, so the `twsat` protocol (`map/satTiles.ts`) clears the painted areas of each tile, read from its pixels. A tile painted all over is answered empty, which draws clear, not as a 404: for a 404 (the servers' own, past the zoom a place was photographed at) MapLibre stretches the nearest lower zoom's tile over the ground. A browser that makes up canvas reads gets the regional tiles as they come, so the painted areas show there.
- The drawn map stays under the imagery at its own 0% look in the panels' theme (fills, water, minor roads, names following the slider as in Map mode); motorways and main roads (26% and 18% white) and boundaries (white 30%) are drawn over the imagery. The Base map slider is the imagery's opacity over that map, untouched in colour (no desaturation): 0% looks like Map mode at 0%, 100% is the imagery alone, and between them it fades smoothly [T-3267, T-3278]. From 50% up (`SAT_INK_FLIP`) roads become white and names light (#f2f2f2) with a dark halo (the no-halo rule gives way over imagery); below it they keep the drawn map's own paint.
- The map's own ink (casings, real network, station circles, bubbles, the focus shade) uses the dark theme's colours while the imagery shows at 50% or more, and the theme's own below that (`mapShade` in `game/ui.ts`); the dark theme always uses dark ink. Panels, save pictures and Community thumbnails follow the theme as before and never include the base map. The vector tiles still load: labels and the road feeds read them.

**Day/Night shading** [T-678]: a display setting, on by default. On, one see-through fill (`day_tint`, `map/basemap.ts`) tints the base map (land, water, streets, boundaries, imagery, on the flat map and the globe) by the sun's height at the view's centre, the same sun as the top bar's sky; names, the real world network, the map's shades and the network keep their colours. Light by day is today's map; night is a little darker and bluer in both themes, dark by day a little lighter, sunrise and sunset a little warm (`DAY_TINT` in `game/shadeTable.ts`, meant to be subtle). It moves in half degrees of sun height between `SUN_EDGES`' night and day (`map/dayTint.ts`), one tint for the whole view.

## Real network (reference layer)

Settings > **Real world network**, a choice of None, Passenger (the default) and All [T-3289; a stored on is Passenger]: faint lines (15% opaque in the light theme, T-727;
30% in the dark one, in lighter colours, T-1291) where railways run in the real world, for
reference, view only, whatever the Base map slider says [T-1291]; 40% (T-697) while the track tool snaps to them (the
Build tab's snap switch, [ui-building.md](ui-building.md)), which also shows them with the setting off (`map/realNetwork.ts`, T-682). They sit above the basemap's
roads and under its labels, so under our own network (which is drawn on the overlay canvas above
everything). Three classes by colour and width, in both themes (`realMain`, `realOther`, `realMetro`
in `game/shadeTable.ts`): main line, other passenger rail, metro. Light rail is drawn as other rail: the tiles carry no usage, so
S-Bahn and S-tog track come with Stadtbahn, US light rail, the DLR and Metrolink [T-3285]. Trams, monorails,
funiculars, narrow gauge, heritage lines and track no line runs over are drawn only under All, which shows every feature the tiles carry, and also freight (usage freight or industrial, yards, sidings, spurs), abandoned or disused rail (including lifecycle-prefixed `abandoned:railway` and `disused:railway`) and lines under construction (`railway=construction` or `construction:railway`) from a second archive per region, `<cc>_extra.pmtiles`, built by `pipeline/real_extra.py` [T-3464, T-4853]: drawn under the region's passenger layer, freight a thin solid line (`realFreight`), abandoned a thinner short-dashed one (`realAbandoned`) and construction a long-dashed one (`realConstruction`), only for regions `extra.json` lists, never in Passenger. While the track tool snaps, the layer shows only what that track type follows (all but tram rail for train track, all but monorail for tram track, under All, freight, abandoned and under-construction rail included [T-3495, T-4853]; the passenger track under Passenger, with every tram line for tram track) [T-3495, T-3069, ui-building.md "Snapping to the real network"]. Lines appear
from zoom 6 [T-2748: from zoom 4 a view of Europe drew 41 regions' tiles, most of a frame's cost on
the map a new game picks a city on]; each region's tiles are added when the view first touches it, nearest first, and
nothing is fetched while it is hidden. The lines are noritetsu's per-region tiles (OSM and
the national registers, one `track` layer); the tiles carry no line type or name at low zoom, so
there is no high-speed class and no hover yet.

**Real stations** [T-3570, `map/realStations.ts`]: "Show stations" under the Real world network buttons, off by
default, draws a soft dot on each real station (`realMetro` purple, 36% opaque in light, 42% in dark,
`realDotOpacity`) from zoom 10, over the real lines and under the game's network and labels, whenever the lines show
(by the setting or while snapping). While the station tool is active it draws a hollow ring instead (85% opaque,
a pale halo outside it, `realStationOpacity`; radius 3 px at zoom 10 to 8.5 at 18) on a canvas above the network,
so over blueprints, built track and platforms and under the labels and stop marks, taking no clicks.
Hovering a mark shows the station's name and nothing else (the name the
station tool would give it, else the local name); over a ring the name is the first row of the station tool's
own tag, which holds the other hovers back (T-3802). A dot's name shows with no build tool, the Build tab's Select
and the track tool, never where the player's network (track, station, line, train) is under the pointer, and a dot
takes no clicks (T-3802). A dot on a station whose every line is a tram, funicular, monorail or
narrow gauge one shows only where those lines do: under All, or while tram track snaps. As rings, tram stops (every
line a tram or the like, one a tram) show always, at 0.65 of a station's ring (T-3802). The stations are
noritetsu's model's (`data/<cc>/stations.json`, junction points left out; the tram test reads the region's
`lines.json`), fetched per region when the view at zoom 10 or closer first touches it with the setting on.
Under All, abandoned, disused and under-construction stations from `<cc>_extra_stations.json` (listed under `_stations` in `extra.json`, built by `pipeline/real_extra.py` [T-4853]) are also drawn (`realAbandoned` / `realConstruction` dots, dashed rings while placing), hovered by name, and suggested when placing a station within 150 m.
Snapping is unchanged.

## Terrain (hill shading)

**Terrain**, on by default (Anita, 2026-11-17; a stored off from before was dropped once) [T-1270], switched by the mountain button beside the Build tab's price per km
(T-1394) or Settings > Show: MapLibre's hillshade over the land cover and
under roads, from the Terrain Tiles on AWS Open Data (Terrarium PNG, 256 px, fetched to zoom 12 and
stretched past it; `map/basemap.ts`). The water is drawn again over it (`water_over_shade`), so the
sea floor's relief stays hidden. A browser that makes up canvas pixels (Firefox resisting fingerprinting) gets no
hillshade, the tint still drawn [T-3705]. Shadow and highlight follow the theme (light: warm brown shadow,
white highlight, exaggeration 0.35; dark: black shadow, 0.45) and the base map contrast slider mutes
them with the rest. **The shade never shows on water** [T-1552, T-2628]: a terrain tile is held back (a
`twdem://` protocol in `basemap.ts`) until every basemap vector tile over its ground in view, at the zoom
the basemap draws now, has loaded, so the shade comes with the water and land however slow they are.
There is no time limit; it gives up only when the basemap has stopped loading (a vector tile that failed
leaves bare ground, water or not). So the sea floor, lake beds and river channels in the tiles never
show: by the time a tile is drawn, `water_over_shade` covers them. Pricing never reads the shade. **Flat ground is drawn flat** [T-1881]: the Terrain Tiles are a surface model in
much of the world (SRTM in Asia: towers, raised roads and radar speckle read as hills in dense
centres), so from tile zoom 10 (`FLAT_MIN_Z`) a tile that meets loaded terrain blocks goes to a worker
(`map/demFlat.ts`, `workers/demFlat.worker.ts`) and comes back with its heights over flat-class ground
blurred (sigma 400 m, the 3 x 3 tiles around it giving the blur its reach), blended by how flat the
ground is, which the worker also works out from the tile's blocks (the page does no per-cell work): each class cell the share of flat cells within two cells of it, bilinear between cell
centres, so a lone hilly cell in flat ground is mostly drawn flat. What the shade shows as relief is
then what the track pays for. A tile waits up to 1.5 s for the terrain blocks under it (only blocks with a
file, so open sea does not wait) and is drawn again when a late block comes; a tile where no block is loaded is
drawn as it comes. Off, no layer draws and no tile is fetched. Its hover in Settings gives the
terrain price factors (track-and-service.md 6.4). Mapterhorn's hosted tiles were left aside: no terms
for use by an app are stated; for a published game the fallback is our own Terrarium tiles on R2
cut from GEDTM30 (notes/T-1270.md).

**The class tint** [T-1270 stage 3]: with Terrain on and a build tool on,
hills (both classes) and mountains get a faint brown wash, stronger by class (light:
brown at 8%, 15%, 24%; dark: a lighter tan at 8%, 14%, 23%); flat ground is bare. It is drawn from
the terrain blocks the clock worker sends the page (track-and-service.md 6.4), one "terrain" message a block
(`game/terrain.ts`), so it shows what is charged wherever a block was available at draw time. `map/terrainTint.ts` draws
one image over the view and half its size again around it, rows even in mercator, each hex (T-2890,
T-3372: the hexes track is charged by, track-and-service.md 6.4) the class of the lattice cell at its centre
(halved in size once a hex is under an image pixel), above the hillshade, under the
water, roads and labels; hidden below zoom 9, where a view is wider than the blocks the view brings in. Keep `water_over_shade` on while Terrain or [Isochrone map](ui-demand-views.md#isochrone-map) is on. Washed ground
has no hover of its own; the track tool's tag names the class and its factor [T-1797].

When the camera stops or the wash shows again, reuse the image while it covers the view and the
requested resolution is at most 5% finer. A new map style, a change of map theme or the arrival of a
missing block within reach of the image also calls for a new image. Hiding the wash or unloading a
block leaves the image intact. `map/terrainPaint.ts` draws the replacement in slices with a 4 ms
budget, checked every 16 rows. The last image stays in place meanwhile, so after a long pan the
newly exposed edge may briefly lack the wash.

## Zoom bands

- **Below zoom 9** (about 160 km across, a whole region) only the lines are drawn [T-205, T-542,
  `STATIONS_ZOOM`]. Trains and ordinary dots are hidden. Selected and hovered stations, including
  complexes, and stops of a selected line or group or a line being edited stay visible and clickable. The station ridership circles
  and reversal icons hide with the stations, hover and all [T-1274, T-1772]; the other demand
  drawings are unchanged.
- **Zoom 9 to 10**: station dots follow the size rule below. Trains are hidden.
- **Zoom 10 to 14** [`TRAINS_ZOOM`]: stations are dots; trains are pills, drawn and picked from 10.
- **From zoom 14** (`STATION_BOX_ZOOM`, T-553): a station is its platform, trains show their cars, and
  platform crowds are drawn.
- **About zoom 17** (T-658; set by 4 m on screen, so the same in every city):
  double track opens into its two tracks ("Lines and track").
- Station names and capacity dots hide below zoom 12 [T-101]; reversal icons hide with the
  stations below zoom 9 [T-1772].
- **Zoom limit** [T-3368; `map/mapView.ts`]: the map zooms to 22, but after a finger press (`touchInput`) to 20, since past that a track drawn to scale is wider than a phone screen.

## Lines and track

**High-speed track and lines sharing track** are covered under [High-speed track](#high-speed-track)
and [Lines sharing track](#lines-sharing-track). For the six views see [Track display](#track-display).

### Widths and double track

For a lone line in Line view, `WIDTH_CHANGES` in `strokeWidth.ts` lists the exceptions to a uniform
width along the route. Tracks part close up. Without places the line narrows through station boxes
and follows the blueprint width on planned single and double track.

- **Widths** [T-191, T-205, T-1821]: the base line width is 1.1 px at zoom 9, 5.1 at 12 and 8.6 at 15 (linear
  between, held outside; `LINE_PX`: 0.85, 3.9 and 6.6 times `LINE_VIEW_WIDTH` 1.3; the Traffic view
  scales its widths by 0.85 / 1.3, so they stay where they were); the bare track ramp is 0.4, 1.8 and 3; a casing 0.6-2.4 px wider (white, near-black #141517 in
  the dark theme [T-039]; line colours are the same in both), drawn as a fixed margin
  under the stroke and not part of a traffic width [T-267]; a selected line or track 0.5-3 px wider
  still, and a selected line, group or track [T-1812, T-2058, T-5735] draws every other line muted (a selected track
  draws the lines on it selected, and mixes the other track's colour halfway to the casing's too): solid, 45% of
  its width inside its usual casing, its colour mixed halfway to the casing's (Anita: "thin and
  faded"; solid, so overlapping muted lines do not build up), and their trains at 55% (30%
  while stops are edited or the pointer is on a column of the group view), all of a selected
  group's lines drawn selected together (`selLines`, at most 16; bus lines take the one line only). A stroke (or a line's white centre or tram wire) thinner than a device pixel is drawn a pixel wide and that much fainter, never hidden by a minimum-width cut-off. Line and
  track ends, and the joints between a stroke's segments, are round, casing included [T-673].
- Monorail has a beam 60% of regular track's width and a round pillar dot every 30 m. The dots fade as their spacing falls from five track widths to 2.5. On built track in Line and Traffic views the dot also tints the casing, staying inside regular track's outline.
  A line on it has white dots a third of its width, spaced evenly along the whole line at 30 m or a doubling of it, always at least five of the Line view's line widths apart.
- A cable car's track is always double and draws as two thin cables: the monorail's beam at 0.3 of regular track's width,
  without the pillar dots. A line on it is half a line's width. A tower stands at each end and bend, including straight joins.
  Curves the same way round that follow each other form one bend with a tower at its midpoint. A bend that starts at
  a joined end takes the place of that end's tower. Extra towers divide gaps evenly to keep them at most
  300 m apart. A station replaces towers within 15 m of the stop. Towers appear once the piece is placed and hide with the mode.
  Planned cable that waits to move has no towers until Construct.
  Each tower has a bar across the cables and a white dot in the middle. The thicker parts on the cables follow them round the tower's bend and shorten as the
  cables draw closer together (`cable_towers` in the simulation, `M_TOWER` in `map/gradeMarks.ts`). They fade as 300 m gets from
  five tower widths down to 2.5, and are blue while planned. No pointer finds a tower.
- Maglev track has regular width. A single stroke has a pale middle up to 70% of its width, with at least one device pixel
  of track color on each side. Where less than a pixel remains for the middle, the stroke is solid.
  When the two rails of a pair part, the stripe between them fills the gap with the track color at 35% opacity.
  It ends where the rails become independent, including at island platforms and on spreads wider than 4 m.
  A line on it has a light gray middle where a high speed line's is white, a third of its width.
- Rubber-tired metro track is regular track with a dark middle: a stripe 0.3 of the stroke's width in the track's color
  mixed half to black, one while a double's tracks touch and one down each once they part.
  A line on it has a black middle a twelfth of its width.
- The centre dashes of a busway repeat every 12 m and fade as their spacing falls from 6 to 3 device pixels. A built
  busway's road is one even shade where its pieces meet or cross, and other track draws over it.
- **Double track as its two tracks, close in** (`laneState` in `map/rendererParts.ts`). The track stays one piece.
  At standard spacing its two tracks sit 2 m either side of its middle, as two single tracks there would (track-rules R38).
  Only widths depend on the zoom. Lines sharing track can move into a ribbon (below).
  Track and lines have one width per zoom whatever
  their piece's track count (`map/strokeWidth.ts`): every built track is `trackPx`, 0.71 of its ramp (the line's ramp
  in Level/Speed/Profit/Direction), and a Line view line `linePx`, 1.24 of a line's width. While a double's two tracks touch (4 m
  on screen no wider than one track, `bareApart`, about zoom 15.1 in New York) they are drawn as one stroke covering
  both, a track's width plus 4 m, so far out a double or four-track piece reads as one track; past that each is drawn
  on its own, a gap showing between them. In the Direction view that one stroke is split lengthwise, each half its own
  track's colour (Anita 12-11). In Line view the width of each track of a line eases from its ramp to 2.4 m as
  the 4 m spacing grows from 7 to 10 CSS px. A built line on double track adds spacing as bundles open
  ("Lines sharing track"), even with Lines side by side off. For local spacing g and eased unbanded width W
  it adds the greater of g times the open fraction and g − W (`lineSpreadPx`). This keeps a widened island's
  rails within reach even before an ordinary double widens. The added spacing fades to zero inside a ribbon.
  Once the added spacing exceeds one track's width, a see-through gap
  opens between them (a pale middle with a thin centre line on high-speed doubles) and the crossovers its trains take
  are drawn in its colour across it. As spacing grows from 10 to 16 px the width narrows to 1.92 m
  (80%; `LANE_NARROW`, T-713) so the riders waiting behind show. In Line and Traffic views each
  parted grey track takes that width (2.4 m narrowing to 1.92 m) times the bare track ramp
  divided by the line ramp (`wTrack / wLine` in `map/rendererDraw.ts`).
  Blueprint track and the ghost follow the same rule at
  blueprint's width (`bpTrackPx`: its middle 0.71 of its full width, easing to all of it as 4 m goes from 4 to 7 px,
  between its two rails), parting where built track does. High-speed blueprints and ghosts keep their centre stripe. A
  station on double track has a
  platform each side ("Stations").
- **Each track at its own offset**. The sim gives the map the rails and the lines on them
  (`rail_polylines` and `line_polylines` in `sim/src/track/wasm/polylines.rs`). A rail follows its
  offset from the piece's centre line, its stored end profile and the push of the station's platforms.
  A new smooth bend starts from 80 m, in proportion to the sideways move above 6 m. The room at
  the ends and the platforms constrain it. See [track-and-service.md](track-and-service.md) "Where tracks
  are drawn" and "Platforms take room" for the joins and the two equal curves of each S.
  Where platforms wait for Construct because they would move built track, planned track, planned stations and waiting
  lines are drawn where Construct will lay them, and built track where it is now, with its future rails in blueprint blue.
  The station box spans its tracks. On hover the station tool's box already allows for the push
  (`preview_station_pick`), while the arrow ends point at the tracks where they are now.
  A bare double draws as one stroke at its middle with its gap as lanes unless its tracks run ways of
  their own, a track is still planned on built track, or a station pushes the tracks apart.
  Rails with different point counts or more than 4.05 m apart also draw separately
  (`isApart`, `pairLane` in `map/networkEdges.ts`).
  In those cases and on pieces with more tracks, each draws on its own,
  at `trackPx` with a 1 px floor, easing to its parted width so neighbouring tracks merge cleanly.
  A one-way leg's arrows skip stations, junctions and marks (ramps, flat crossings and junctions,
  unusable one-way track).
- **Line paths** (`ClockRender.lineRails`, `rowStrokes` in `map/networkLines.ts`). The sim sends both
  spines in full and the branches trains take off them. A different way back has its own strokes,
  stretches and train samples, selected with the line. The clock worker samples it separately
  (`run_samples` run 1, `backSlotOf`). Drawing, picking, `tripAt` and the train guard use that row.
  While places are missing, a separate unfaded return stroke on another track covered by the
  outward run hides until halfway through opening (`F_WAY_BACK`).
  Where rows share a stretch, even out and back or a branch over a spine, they can use one stroke
  on their shared rail or midway between neighbouring rails of a built piece (track-rules E19).
  A crossover folded into the pair shows in the line's colour as the gap opens.
  A line ending or turning at a station inside a piece stops at its middle. The train path and Speed
  view use only that window. Through a stop on the piece the stroke splits by stretch so Traffic width
  can change there. Each run's samples take the stroke of the part they are on (`strokeOf`, `backStroke`).
  Without sim rows the fallback uses whole pieces. A line cut to a region (`diagram/cut.ts`) places
  a stop beside the track by its metres, and its run takes the whole piece the stop is on.
- **Single-lead crossovers** [T-3161, T-8172, `buildEdges` in `map/networkEdges.ts`, from `TrackApi::rail_polylines` kind 1]:
  where two track ends that a train can move between lie more than 0.5 m apart across a node, the lead link (`Network::leads_at`) is
  drawn as ordinary track on its piece's own strokes (taking its piece's look and colours, under any line over it, and
  faded unless both pieces are built): one diagonal 40 m long (half the piece where that is shorter) leaving the node,
  from the track it leaves to the track it reaches. Busways draw none. Where every move at a track's end arrives over a
  lead along that piece (built leads only on a built piece), that track's drawn stroke starts where the leads meet it,
  leaving no stub; its stored rail stays whole for picking and extending. A line whose trains take a lead is drawn along
  it (`lead_ends` in `polylines.rs`), and its trains follow the same path.
- **Passing tracks** [T-3972, `track/passing.rs`] are tracks of their own, drawn as any other.
- **Close in, trains keep to their side**. On a normal double, run 0 keeps to the game's running
  side for its direction and run 1 to the other. Where tracks run ways of their own, trains follow
  their actual rails. A line using one rail follows it. A pair's stroke follows the middle even
  where platforms push the rails apart. Each parted track gets its own casing.
  In Traffic the solid line goes from its riders' width in the bundle to Line view's width on its
  own track (a tram's 0.75 of a train line's included), in step with its place. Outside station boxes
  a pale riders band fades in underneath as bundles open, even on single track (the greater of riders'
  and eased width, plus the spread, 60% toward the casing). See `trafficWidth` and `VIEW_DIFFERENCES`
  in `map/strokeWidth.ts`.
- **Single track at stations**. Single track stays one track through a station. Where trains pass, the station has a loop of real double track. Quad
  track is four tracks 4 m apart at standard spacing; a crossover between double tracks is two double tracks in an
  X. Clicks and the hover reach half the pair's width from the centre line once it has grown.

**Tram track**. Both kinds look
alike on the map: bare track takes rail's widths, Line-view tram lines (and the diagram's) are 0.75 of a train line's
width at every zoom, and Traffic-view tram lines keep rider widths as rail. Tram strokes carry two thin wires
along the middle, white in light and near white in dark (`tramWire`), at their true width with no cut-off
(drawn fainter when under a pixel, as high speed's white is). Wires on a line move onto its tracks as a
double's tracks part (4 m from 7 to 10 px on screen), so on single track the two meet as one down its middle; bare
track keeps one along each track once drawn apart; blueprint's only then.

### High-speed track

- **High-speed track** [T-817, `F_HSR` in `map/networkTypes.ts`, the stroke shaders in
  `map/strokeShaders.ts`]: bare track and the drawing ghost carry a centre stripe (casing colour
  on built track, rail colour on blueprints and the ghost), fading in from 3 to 5 CSS px
  (`HSR_STRIPE_PX`). Ordinary trains keep their ordinary line [T-1494]. Only built high-speed track
  gets extra width as one stroke, 1.4 times at zoom 9 and below, 1.25 at 11 and 1 from 13
  (`HSR_WIDTH`) [T-1097]. Once the lanes part in Line and Traffic view, the grey centre stripe on
  built high-speed track is half as wide, so bare track looks the same in both views [T-6900,
  T-6968]. High-speed lines (built and planned) use ordinary rail widths and paint their white
  centre inside each stroke as one unit, a third of the stroke's drawn colour width
  (`HSR_WHITE_SHARE` in `strokeWidth.ts`) with no floor (Line and Traffic, ribbons, station boxes,
  muted, selected and crowded); where another line's stroke is drawn on top, it covers that line's
  colour and white together [T-6967]. In Line and Traffic views outside station boxes, a built double-track
  high-speed stroke keeps a filled middle at least a third of a plain double's width, turning from white far out to pale (60% toward the casing) close in with a thin centre line a third
  of the plain double's middle wide (constant along widened island approaches [T-7028])
  during the first quarter of the parting (`HSR_SOLID_BY` in `strokeWidth.ts` [T-7091]). Once the tracks start
  to part, the pale middle draws in the under-pass so bare track (including crossovers) and lines
  over it show through, as with a regular double's gap, and inside station boxes the see-through
  gap takes over as before [T-7004], except that Line view keeps the middle there too. A stroke on one track (single track, or one track of a crossover or
  four-track piece) loses its white half a zoom level further out [T-7003, T-8520], as 4 m grows from about 4.95 to
  5.48 px on screen (`HSR_ONE_SOLID`), so a double splitting into two singles does not look like two doubles; a maglev
  line on one track does the same. Track widths still change over the full parting, as 4 m grows from 7 px to 10 px.

### Lines sharing track

With **Lines sharing track side by side** (Settings > Lines side by side, on by default), Line and Traffic
use the places stored for each line. Until they arrive the strokes follow their rails.
The sim lays out the drawn stretches of lines. A line ending partway along a piece reserves no
slot along the rest just because the piece continues (`sim/src/track/places/`, via `workers/linePlaces.ts`).

- **Slots**. In Line view each shared slot is 80% of the base line width, whatever the line's kind
  or the number sharing (`BAND_SHARE`, `bandWidth` in `map/bandConstants.ts`). A planned line at its
  place is drawn as wide as a built one, in its lighter colour.
  The gap takes 15% of a base slot, at most 1 CSS px (`bandGapPx`), leaving at least one device
  pixel of colour. As the bundle opens, the slot's gap fades out with it, so lines on tracks
  closer together than their width overlap. The casing (white in the light theme and dark in
  the dark one) shows between bands. The sides and round caps use the same sharp ramp
  (1.6 × the distance to the edge including the half-pixel margin, minus 0.5 px, `v_aa`).
  A 1 px gap falling between two pixel columns still leaves them 70% casing. The caps are no
  fatter than the sides, so curves made of short segments do not pinch the gap. All casings
  draw before any colour, giving one outline. Each band is drawn square to the path
  between its shifted ends, so it keeps its width as it crosses the bundle.
  Line and track strokes drop points closer than 8 plane m to the last one kept (`MIN_SEG_M`; 0.1 on a cable, `CABLE_MIN_SEG_M`).
  The last point stays, moving the segment before it if too close.
- **Traffic** takes a second set of places (`NetworkRenderer.placeLook`). Each slot is as wide as
  its line's riders on that stretch between stops, so a trunk is the sum of its lines. A click
  takes the wider of the solid line and the pale band. A station's box or dot stays as wide as for
  one line. Traffic narrows lines to fit the box. Line view with places keeps their width.
  A ribbon of many tracks runs past a box on one of them as it is (a box holds only the middle bands).
- **Order**. Lines keep to their tracks wherever they fit there. Lines in a bundle keep one order
  at every zoom until it opens, and change sides only along the line. Zoom 15 decides the order
  and further out copies it. A line takes its side from the zoom 15 bundle it is in, the one with
  the most of the lines there if it is in several. It stays with one it just left where a track of
  its own runs on in none, unless another it is in has more of the lines. In none at all, it goes
  by its own track.
- **Zoom**. A place is the way to the bundle's middle, which shrinks with the ground, plus the
  line's slot, which doesn't. Below the zoom 13 key each line keeps its slot beside the bundle's
  middle. Places are read by how many line widths the ground is (`placeScale` in `map/linePlace.ts`,
  keys 13, 14, 15 and 17.2), so every line size reads the same ones.
  In both views all bundles open together as 4 m on screen grows from √(4/7) (about 0.76) of
  `min(7 px, LINE_K × TRAM_WIDTH × base line width) / 2` to all of it (`bandFold`, `placesClosed`
  in `map/rendererParts.ts`). At normal width this is about 2.65 to 3.5 px. Each line goes to its own tracks,
  so a line with a track on each
  side of another splits around it. Lines sharing one track lie on top of each other.
- **Joins**. A run's pieces meet at one place however sharply it turns. Other ends of a line meet
  where they go on from each other and their middles are no further apart than half of each one's
  own rail span (zero for a single) plus 0.1 m (`JOINT_SLACK_M`), so a double stays joined to the singles it parts into,
  and to a double it shares a rail with.
- **Following the band**. Trains take their stroke's band at their distance along the piece, in either
  view and either way (`sampleOnStroke` in `map/bandConstants.ts`). The camera following one, clicks and hovers on lines and
  trains, one-way arrows and what counts as on screen all take the line's stored place there.
- **Lines sharing track drawn over each other**. Where line strokes overlap, a line with no trains
  (fleet zero) goes under every line that runs trains. Within each group the shorter route (end to
  end, one direction) is on top, ties to the higher id. The order is rebuilt when lines or fleets
  change. Hover takes the top stroke under the pointer, else the nearest within the slop.
  A click can select another line by distance and riders (see [Picking](#picking)).

### Track display

- **Track display** [T-105, T-703, T-6069; on the map under the demand buttons], six choices, remembered per browser:
  - **Line** (the default) shows uniform width in the line colours.
  - **Traffic**: line colours, width by riders over the day shown
    ([ui-demand-views.md](ui-demand-views.md) "Line width by riders"). A line on track at
    capacity [T-819] (an edge of a track or single-track section, or either track of a flat
    crossing, at `FULL_RHO` for the demand level in force, as the capacity tags take it;
    `TrackApi.full_track`; platforms, termini and junctions keep only their tags) has a red band
    outside its casing, each side 0.875 px at most plus 7.5% of the line's own width (a thin local line
    and a wide traffic line alike show it, T-1663, T-1676), in dashes a 16 px period, 60% of it drawn (`u_full_dash`), measured along the line's run of segments on one edge so every dash has one length round curves (T-2184, `a_full.y`); #c0392b, #f0584f in the dark theme; `fullTrack` in
    `game/shadeTable.ts`), drawn in a pass of its own before the lines' casings, so a red line keeps
    its casing between and a neighbouring line's casing covers the band where they touch, with
    0.5 px of the casing's colour outside the band (a pass under it, `u_full_out`; T-1284) so the red
    reads as a stripe on a red or orange line; the fixed part of band and outline scales with zoom
    (30% at zoom 9, 60% at 12, full from 15; `fullScale`, T-1549), and the
    line's body is darker by 14% (`FULL_DARKEN`). A crowded stretch between two stops
    ([track-and-service.md](track-and-service.md) 6.6, "Crowded stretches", busiest hour in the
    fuller direction at or above 95% for cabins or 100.5% of rated load otherwise) has the same mark at 50% of full strength
    just past 100% plus the rest in proportion, all of it at crush's 150% (`FULL_FLOOR`,
    `CROWD_LOAD_FROM`, `CROWD_LOAD_STRONG` in `map/rendererShaders.ts`), the band mixed from the
    casing's colour towards the red and the darkening scaled alike. Riders waiting for a train with
    room (trains at crush) are not a map mark: the station panel's platforms and the trouble list
    say them. Where lines sit side by side
    the crowding marks only that line's band, with the same red dashes along both its sides, outside its
    colour and as wide as a line's own, in their rim of the casing's colour, drawn in the same stroke as
    the line's colour and so in that line's order: a line above it covers them, and they lie over only
    the lines beneath (T-2184; T-2347, Anita: the dashes stay as they are, but in the line's draw order),
    and the band darkens; track at
    capacity keeps its red band around the whole ribbon. The hover can show both the capacity
    warning for the current period and the peak load with its hour in the line's local time, on
    the line panel's crowding colour (`crowdColour`). The Settings switch "Crowded trains"
    (on by default) shows or hides both marks and their hover lines.
  - **Level** (`height` in code): the track coloured by level, blue-green to indigo above ground (open sky), green
    at ground, warm below (deep): +3 #4a2c9a, +2 #2f6fd0, +1 #16a39a, 0 #58b04a, -1 #f0b928, -2 #ee7a1a,
    -3 #c2351c (`LEVEL_COLOURS`, T-413, T-478, T-480; neighbours at least 30 apart in CIELAB). The same table colours
    the track bar's level buttons, the Settings key and the level in the track tags.
  - **Speed** [T-1271]: built track a running line with trains uses is coloured by the trains'
    speed there, the rest by its speed limit (the geometry's, curve limits included: 160 km/h on
    ordinary track, up to 320 on high-speed track). The trains' speed at a stroke segment's middle
    is the run profiles' (speed against distance along each run, the medium demand level's; the
    levels differ only in standing time). Where a piece is drawn track by track, each track has the speed
    of the fastest train that runs on that track (`lineTrainSpeeds`), so an express's track looks fast beside
    the local's; a track no train runs on shows its speed limit. A double drawn as one stroke has one
    color, the faster of its two tracks'. Zoomed out, where track lies over other track, the higher level is on
    top, then track with trains, then the fastest (`packSpeedOver`). Keyed 1/20/40/60/80/110/160/200/260/320/600 km/h
    from maroon through red, orange, yellow (#d9b92e), yellow-green (#a3c23c) and green (#4aa850) to blue-green (#4e9d95), blue (#397bc1), indigo (#5b4fc9) violet (#a03fc2) and pink (#d6409a), one ramp for trains, trams, buses and ferries [T-3013]
    (`SPEED_STOPS`; the stroke shader is built from the same stops), blended between stops. No key
    sits beside the display buttons for the speed or the elevation colours (T-1499): the track hover
    says the speed and the elevation, and which speed it shows ("Track" under "Hover tags on the
    network"). A running bus or ferry line's route [T-2452] is coloured by its own vehicles' speed
    on the same ramp (the faster of its two runs' profiles at each route segment's middle, placed between its
    stops by distance), the hover's chip likewise.
  - **Profit** [T-2420, T-2440, design notes/T-2411.md; hover "Show track profit colors"]: built track coloured by
    how much of its costs its fares cover on the day shown (fares over costs, a ratio, not their difference),
    worked out only while the view is on (`game/stretchMoney.ts`). Colours and hover figures take the latest
    trip results after 0.5 s without another result or 3 s from the first waiting result, whichever comes first.
    Clearing results, getting the first result and switching days take effect immediately.
    A stretch is the track between two stations
    (a station inside a piece too [T-6169], which cuts the piece there), junctions or track ends. Each running
    rail line's money goes onto its path, each amount spread evenly by length over its span: its fares, per-km
    and base alike, by the paid passenger-km on each stretch between its stops, both directions (the line's form
    of spreading each trip's fare over the km it rides); its running trains' cost a day by length between its
    first and last stop, and so what its trains pay towards the track's upkeep; its share of each edge's flat upkeep (by trains a day, as the line's upkeep share is split)
    over the whole edge, and of each station's, half to the stretch on each side. A stretch takes each amount by
    its share of the amount's span. Summed over the lines on each edge, a line's edges come to its fares that day and its
    upkeep share exactly. Track no running line uses has its own upkeep, so it
    reads 0. Construction and trains bought are left out, as in the Cities tab. A running bus or ferry line
    [T-2452] has its own stretches. Each stretch between its stops is coloured by its own money by the same rule (fares
    by paid passenger-km, its bus-km or boat-km cost by length, a bus route's road upkeep and busway share by length, a ferry's
    share of each port's upkeep half to each side; a bus pays no share of the stations it stops at, as
    `line_upkeep_periods` has it), so its stretches sum to its fares and upkeep share too. On a busway, the route keeps
    its colour and money hover between stops. The busway's edges remain visible and a click opens its inspector. Colours
    (`PROFIT_STOPS`, blended in the stroke shader, the same in both themes): 0 #b2182b, 0.5 #e9853b, 0.95
    #f1d54a (yellow), 1.1 #a6d96a (yellow-green), 1.6 #5cd186 (green), 2.5 #6ec5e6 (light blue), 5 #2166ac (blue), 10
    and over #46389e (indigo); blue past green so red-green colour blindness still reads it. Plain track is drawn where there are no figures: blueprint, and any stretch
    a running line is on that demand has no figures for yet (`lineFiguresIn`: the game loading, a new line not
    yet solved). No key (as T-1499): the hover gives the numbers.
  - **Direction** [T-6069, T-6137; hover "Show track direction colors"]: the track itself is drawn at line width with no
    line strokes, coloured by each track's local heading blended smoothly along curves (per-vertex tangents interpolated
    across each segment, as in Level view): red east, purple north, blue west, yellow south (`dirEast` #d64545/#ec6b6b,
    `dirNorth` #8e44c6/#b583e8, `dirWest` #3f7fd4/#6aa2ea, `dirSouth` #d9a520/#edc54c in `game/shadeTable.ts`), and grey
    (`dirBoth` #b6b6b6/#d6d6d6) on two-way track. Between two headings the colour turns the short way round the hue
    wheel (HSV, T-6152), so southwest is green rather than the grey a straight blue-yellow mix gives.
    Automatic tracks (R55) are drawn paler (mixed 33.75% toward the casing colour, T-6152) than player-set tracks. The
    strokes, chevrons and hover arrow all take this colour from `map/directionColour.ts`. Every track
    shows its own colour at every zoom: zoomed out, while a double's two tracks touch and are drawn as one stroke
    (until about zoom 15.1 in New York), that stroke is split lengthwise, each half its own track's colour (Anita 12-11:
    "red beside blue. itll read as purple but thats okay"). Every track also gets contrasting chevrons (darker in light
    theme, lighter in dark theme; outward `< >` on two-way track), from zoom 13 on single track and once parallel tracks
    are drawn apart (4 m on screen wider than one track) on double and wider track. Where trains or trams turning
    back run against a track's direction (R121), the chevrons and hover arrow point both ways in that track's colour.
    This includes planned lines and every platform used at a Terminal. The hover explains the turn below the direction
    setting while the track is drawn separately. The track hover colours its
    direction arrow as the map draws that track (grey for two-way, pale while automatic), adds whether the direction is automatic or set manually
    (omitted on 2+ track zoomed out where tracks share one stroke), and with the Select tool or no tool lists the
    direction clicks (`map/directionClicks.ts`, `game/blueprintPick.ts` `directTracks` [T-6135]): right-click flips a
    one-way track, shift-click makes it two-way, either click on a two-way track sets the way its one-way neighbours
    agree on (R65), and Alt-click (Option-click on Mac) restores automatic direction (each acting out to the junctions with the same
    confirmations as the track picture; shift-click there no longer adds to the pick).
  In Level, Speed, Profit and Direction the width is uniform and trains keep their line colours. Bus and ferry
  lines [T-2452] are drawn in every display but Level, keeping their own width, casing and dashes; in
  Speed and Profit only their colour is the display's, the plain track grey (#77746f) where a running line
  has no figure (no vehicles, the game loading) and on a ferry's landing strokes. In Direction each built route
  takes the heading colours below. A planned route keeps its blueprint look.

### Blueprint track, line colours and marks

- **Blueprint track** [T-311, T-322, T-331, T-333] is drawn solid and opaque as two rails in every
  track view: a light blue middle (#a9cdf3) between dark blue rails (#2f62b3). The whole width is 75%
  (`BP_NARROW`) of a line plus a rail of 16% of a line width (at least 1 px) either side, the rails
  never under 1 px: 6.5 px at zoom 15 (4.5 middle), 4.4 at zoom 12. A line planned along it fills
  the middle unless drawn at its stored place, where it gets built width. Its colour is mixed 45% towards white. In Level and
  Speed (the limit: no trains run on a blueprint) the middle is the view's colour mixed the same, and a selected blueprint's middle the
  selection ink mixed so. Lines that do not run stay see-through at 55%. **Switched off** [T-333,
  T-543]: grey rails (#9aa3ae) round a nearly white middle (#f2f4f7) in the light theme, a dim
  middle (#383e46) between lighter grey rails (#6c747e) in the dark one, and a station at 30%
  instead of 60%; a planned line's colour and the Level and Speed colours are mixed 80%
  towards white (towards #383e46 in the dark theme) in place of 45%. **Picked** with the Select
  tool, blueprint or built (T-5735, T-5748: not plain selecting's pick, the selected track, which has no mark: exactly
  the picked track is drawn selected with its lines, `selEdges`, a narrowed pick lighting only its own track
  (the stroke shader keeps a point picked where it is nearer the picked track than the rest of its piece,
  and a stroke drawn for two tracks lights the half on the picked track's side, renderer `setPickShapes`), and everything else muted as for a selected line, blueprint rails and every station not
  selected too, mixed 50% towards the casing): a selected station's look along the
  track, a 2 px map-ink outline 3 px out from the track (or its lines, whichever is wider) with the
  casing's colour between, drawn under the track; it reads apart from a selected line's wider
  stroke [T-1679]. On tracks picked one by one the outline is never wider than the track spacing, and it is drawn over
  every track's casing and under every track, so a neighbour never covers it [T-8494]. Picked stations get the stations' selection outline. All rails are drawn before any middle, as the casing is, so curves and joints join
  cleanly. Blueprint track and the lines planned on it are drawn after built track and its lines
  [T-695], so where they overlap the blueprint is on top and wins the click, as the station tool
  prefers it; the order of lines sharing track (above) holds within each.
- **Line colours** [T-223, `LINE_PALETTE` in `game/palette.ts`]: a normal, fairly saturated transit
  palette, sixteen defaults: red, blue, green, orange, purple, yellow, brown, teal, gray,
  yellow-green, pink, magenta, light blue, olive, coral and lavender, every pair at least 19 apart in
  CIEDE2000 and at least 17 from the land, water and parks of both themes; chips on
  the light ones take dark letters. A new line takes the default farthest in OKLab from the
  colours of the lines near where it starts (its first stop, else the middle of the map): those
  with a stop within 15 km, topped up with the next nearest to six, ties at random
  (`nextFreeColour` in `game/lineActions.ts`, T-1278). The first six (red, blue, green, orange,
  purple, yellow) are the plain ones: a city's first four lines take only these, and later lines
  count their distance 1.3 times, so they win unless clearly taken nearby (T-1894). While a line is
  still the new one (stop editing from New line), each stop edit checks the lines beside it: those on
  a track edge or station it shares, or with a stop within 300 m of one of its stops. If its colour,
  still the one the game picked, is under 19 apart in CIEDE2000 (the palette's own spacing) from one
  of them, it takes the default farthest from the colours beside it, ties at random, unless none is
  farther than it already is. A colour the player sets is never changed, nor an older line's
  (`colourPick.ts`, `lineColour.ts`, T-2291). A pick counts as used the lines with no stops yet and the last four
  colours it handed out, so lines made back to back before the game has the earlier ones still differ [T-2764].
- **Marks on the track** [T-629, T-655, T-1871; `map/gradeMarks.ts`, data in `map/markData.ts`], drawn by the
  renderer over the track and under stations and trains, from zoom 9 (blueprint and drawing) or 11
  (built):
  - A **flat crossing** (an X) and a **flat junction** (a fork, a node with three or more track ends
    and no station, not a flyover, where two moves through it can cross at its level by the rule of
    track-and-service.md 6.2: T-3103, `capacity::junction_crosses`, so no badge where every move merges or diverges; on placed track shown only when active running rail lines actually use both crossing or merging tracks so the junction restricts capacity: T-5204, `capacity::line_active_rail`, `conflict_nodes`, `edges_in_use`, `track_in_use`; unused, blueprint-only, and single-line flat crossings and junctions are hidden once placed, while the drawing tool's preview shows the crossings and junctions the new track would make: T-5245) in a round badge with a thin ring. In the drawing tool's preview the badge is big: radius 7 px at zoom 9, 11 at 12, 15 at 15. On built track it is small
    and quiet from zoom 11, at 85% opacity: 7.5 px at zoom 14, following the square root of the
    map's scale as the ridership circles do (halved two zoom levels out), held between 4.5 and 9.5
    px (`quietBadgeRadius`, T-1772). Its ring and glyph are in the
    Level colour of the level the meeting is on [T-673]. A crossing the model refuses (on a ramp, the tracks less than a level
    apart; [track-and-service.md](track-and-service.md) "The graph") is a red X, hover "Tracks cross
    on a ramp less than a level apart" [T-2226]. Where tram track crosses rail, the X's tram stroke stops short
    either side of the rail's, and where two tram tracks cross both stop short of the centre (hover "Trams yield
    here") (`Network::crossing_trams`) [T-3062, T-3535].
  - **One-way track no train can use** [T-3164, T-6081, T-6141, T-7829, T-8401, `Network::unusable_ends`]: at a node
    with track on two sides, a track end joined to another across the node (`Network::connector`) that
    no move (including reversing via a stub turn) uses at all gets a red badge with two arrows, pointing at each other or apart, sized
    as the junction badge (big on blueprint, a node counting as built once all its ends are). Hover
    "Unusable converging one-way track" or "Unusable diverging one-way track"; where a node has both,
    converging. At a station the track also counts as used where a train can turn round on it, and the badge stands on that track at
    the platform's end (`unusable_at`), not on the station's dots. Unjoined ends and bare ends (a stub being drawn) get none.
  - A **ramp** (a trapezoid, its narrow end a quarter of its wide end, so it does not read as a
    one-way arrow, T-3189) for every change of level along track, 0 to +3, 0 to -3, 1 to 2, -1 to -2
    and the rest. One mark per ramp (a stretch where the height keeps rising or keeps falling), at its
    middle, pointing along the track toward the end that is farther from the ground, filled in the
    Level colour of that level (+1 teal, +2 blue, +3 indigo, -1 yellow, -2 orange, -3 red-orange),
    from zoom 11 at 3.5 px radius, 5 at 13, 7 at 15. A ramp that crosses the ground (-1 to +1) gets
    one mark on each side. The hover says "Ramp up to +2" or "Ramp down to -2" (the level the colour
    shows), then "Blueprint" on blueprint track.
  - A **planned crossover** (`M_XO`, T-8184) waiting for Construct is drawn from zoom 9 as a
    round-ended bar with the blueprint track's light blue middle and dark blue rails (pale when
    switched off). The bar is 2 px wider than the line, at least 8 px wide and twice as long,
    with a 1.5 px casing edge. It slides along the track to stay 2 px clear of a nearby station
    circle and fades out as bundled lines separate (`lanes.t`). No pointer finds it.
  The fill is the casing's. The Settings checkbox "Track issues" (on by default,
  saved with the display settings) controls flat crossings and junctions, converging and diverging one-way track, track gaps and their hovers. Ramps
  and refused crossings stay [T-673].

## Bus lines

A bus line (T-1464) is drawn by its own pass under rail track: 0.45 of a rail line's width in its
colour on a casing (white in light, dark in the dark theme), a planned one as rail blueprints are; a BRT line
(T-3907) 1.4 times as wide along its whole route (`BRT_WIDTH`), except in the Traffic view, where width is riders.
Its lanes (T-3944, the road in town, `Network::brt_marks`) are drawn round the line from zoom 11, outside the Traffic and
Level views: built ones a 1 px dashed white border 1 px inside the line's colour each side (`brtLane`; outside the colour a white
casing hid it in light), once the colour is 5 px wide; new ones in the blueprint a band of blueprint each side of the
casing (a blueprint station's light blue, the blueprint's rail colour along its edge), and ones in the blueprint on a
constructed BRT line's lanes, which cost nothing, only that edge, dashed (against the constructed lanes, as the
line's Construct price).
In the Traffic view a running bus or ferry line is drawn as wide as a rail line with as many riders,
stretch by stretch between the stops demand counts (a ferry's ports), on the rail lines' scale
(`demandLayers.ts` `ridersWidths`, T-2274).
Stops between the ends are small rings from zoom 13, ends small rounded squares from zoom 11 (T-2950). A stop at a train
station is drawn like any other, ring or end square, on the route where it passes nearest the station, never on
the station's centre (T-2982), in a pass after the stations so it reads over the station's mark where the two
meet (`BusLayer.drawStationStops`, T-2948). From zoom 13 a thin dashed line runs from such a stop to its
station (1.5 px, the map's ink at 50%, the transfer; `FLAG_TRANSFER`), drawn under the track and never
picked, and the same from a plain stop to another line's stop at a station within 100 m (T-2992). Two plain
stops that connect but are drawn apart get a **connector** from zoom 13 (T-3890, `busPlaces` in
`game/busLinks.ts`), the same dashed line (T-4079, Anita 2026-11-23: a white connector is a built passage's
alone), over the routes and under the stops, never picked. One joins two lines' stops within 100 m of each
other, one place for demand, by the shortest joins of the place (none between two on one spot); one joins two
places within the change walk (150 m where either has no train station, else 300 m) from their nearest stops,
where either has a line the other has not and no bus line stops at both (its route joins them already). A bus
station's joins by the complex distance rule with no passage are dashed the same way (`brtJoins`), from zoom
13, in place of the stations' white connector and bridge. In Line view from zoom 12, a one-way bus, BRT or ferry loop has
arrowheads in its colour only where it runs one way. Skip an arrow if its centre falls on a stretch the same line
follows in reverse within 2.5 ground metres throughout the overlap, regardless of zoom or level. This is the
router's simplification tolerance (`THIN_M`, `busRoads.ts`). The arrows stick out on both sides of the route,
with casing only off the route. The first is 62.5 m along the route and the rest follow every 125 m. At each zoom
keep every 2^n-th position for a gap of at least 62.5 px (50 px × 1.25), clearing stops and keeping the original
numbering across two-way stretches (`busWay.ts`, `busLayer.ts`, `oneWayMarks.ts`).
In Direction at every zoom, a built bus, BRT or ferry route is two-way grey for an ordinary return service
and on both passes of a loop's retrace by the same rule as the Line arrows. Elsewhere each straight segment
takes its heading colour at full strength. On shared roads the top line shows, with the selected line drawn last.
Built busways show only their kerbs. The route hover adds a matching arrow beside the name, double-headed on
two-way stretches, including on a built busway. A click there still opens the busway. Ferry landings stay plain
track grey without an arrow.
Its stop rings are half filled, the half on the side of the way they go that buses keep to (`busRightHand`, world.md "Buses in a real network"), where the sim serves the stop one way (`line_stop_ways`, T-3147), and the bus stop hover has the line's chevron after its bullet. In stop editing, the hover over a stop served one way has "One way stop" above "Click to remove the stop" (T-3211). A train loop run one way
has a tiny white chevron on the line instead, on the edges its path runs once (a balloon's tail runs both
ways), from zoom 13 where the line or its band is at least 4.5 px wide, in the Line view only.
Train chevrons are spaced about 300 m apart. Selecting the line draws its 500 m
corridor as a 1 px outline in the line's colour at 75% (the outline of the union of its segments, made
with the stencil; `busLayer.ts`, T-1490); hovering draws nothing, and nothing is shaded. Hovering the route gives a rail line's tag: the line's
badge and name, "Bus line", then "Not running yet" while planned or, in any track display [T-1907],
the riders on the stretch between the stops under the pointer (a ferry's between the ports, T-2274); in Speed then
"Fastest bus 16 km/h" ("Fastest boat" on a ferry) on its colour, or "No buses run here" ("No boats"), and in
Profit before the riders the track's money rows for that stretch with "Running buses" ("Running boats") in
place of "Running trains", or "No buses run here" while none run [T-2452]; "Bus stop" or "End of the
line" on a stop, then its line and the other bus lines stopping at its place (the resting list then leaves
those lines out); on a train station's stop, the station's tag. Hovering a stop (every one is one demand
sees, T-3924) lights its place's stop marks (their rim mixed 30% toward white, as a hovered line) and connectors
(the map's ink at full strength). A click on the route selects the line; rail wins where
both are under the pointer. A click on a stop selects the stop and opens its panel (T-3890,
[ui-inspectors.md](ui-inspectors.md) "The bus line panel"), on a train station's stop the station; the
selected stop's place stays lit. A bus is one
short narrow car, one rigid straight body that points along the route (never bending or turning sideways in a corner), drawn at its minimum screen size from a distance (0.45 of a train's length and 0.69 of its width, T-2957) and 1.2 times
its real size close up, and standing at every stop (T-1798). A bus line's badge is a rounded square everywhere (corner 18% of its side, the
map's end squares too), a rail line's a circle, unless the player picks another shape for the line or its mode
([ui-inspectors.md](ui-inspectors.md) "Line shapes", T-3319). A new bus line is named "Bus n" (the next free
number) and shows n as its symbol.
## Stations

- **Dots, zoom 9 to 14** [T-189, T-313, T-322, T-542; `map/stationGeometry.ts`]: white with a dark rim (in both themes, T-039; the rim, a terminal's buffer stop and the selection outline are the map's dark grey in light and a warm grey #8f8b85 in dark, `stationInk` in `game/shadeTable.ts`, T-1432) at
  the platform's middle. Radius 1.7/4.3/5/7.4 px at zoom 9/11/12/15 for an ordinary station, 2.4/5.6/6.6/9.5
  px for one served by more than one line (`stationRadii`; linear between, held outside), never narrower than the lines through
  it, the rim 1.5 px at zoom 13. All dots show from zoom 13, and fade in from 12.8. Further out a dot is as
  visible as the lower of two fades, and can be picked from half:
  - **Size**, the same for every dot: the white inside the rim of a train station with several lines, at the player's Station
    size, grows from 1 to 1.15 px.
  - **Crowding** [T-8703; `map/dotCrowding.ts`, worked out again in idle time after an edit by `map/dotZooms.ts`]: a dot
    hides at the zoom where its 8th nearest station is 24 px away (`CROWD_GAP_PX`), averaged with that of its 8 nearest
    of the same kind, so a line's dots go together where stations are dense and stay where it has room. Tram stops count
    train stations as neighbors, train stations don't count tram stops, and stations within 200 m of each other count as one.
    A complex's stations of one kind share the average. A complex served by 3 lines or more (a tram line counts half)
    stays until one that ranks above it is 20 px away (`HUB_GAP_PX`): more lines, then more train lines. Of a complex kept this way
    the train stations show, or the tram stops if it has no trains. Lines count while they run, hidden or not.
    Ferry ports and BRT stations never hide by crowding and crowd nobody. Station size moves these zooms too, by one
    zoom level for twice the size. Dots fade over 0.15 zoom levels, and over 250 ms after an edit changes them; a new
    station's dot shows until the new result.
  The exceptions below zoom 9 stay visible here too. A connector fades with its less visible end.
  A complex's dots are one shape: every dark disc is drawn first,
  then every white, so overlapping dots have one outline. Dots that do not touch are joined by a
  **connector**: a straight band centre to centre with the dots' rim along both sides and white 30%
  of an ordinary dot's white radius either side of its middle, drawn in the same passes, so dots
  and connectors are one white shape. Connectors join the stations the complex distance rule groups (less pairs the player kept apart, T-4048)
  (`dotGroups` in `game/complexView.ts`) by the shortest set of joins, and each player link between
  two groups [T-225]. A connector is blue like a blueprint station when either station is a blueprint. A bus
  station's joins with no passage are none of these: the bus layer dashes them (above, T-4079).
- **Each dot is its own station** [T-249, T-305]: a click picks the dot whose centre is nearest
  among those under the pointer and selects its complex; the delete and line tools take that
  station, and its tag lists its own lines.
- **Crowd pie** [T-228, T-553]: with platform crowds on, a dot's white fills like a pie chart,
  clockwise from 12 o'clock on the screen, with the crowd grey (#a4a19d) in proportion to its fullest
  platform side's share of the room (full circle at full), or the over-full red once that side is
  full [T-559]. The rim stays; each dot of a complex is its own pie, and the
  connectors stay white. The same colours in both themes.

### Platforms and station buildings

- **Platforms, from zoom 14** [T-204, T-254, T-239, T-553]: a band along its track as long as the
  platform, following the track's centre line sampled at 13 points (`platformShape`,
  `PLATFORM_POINTS`; straight on past an edge that stops short), flat-ended, centred on the station
  node, or at a dead end running from the node along the track. A station inside a piece of 3 tracks or more (or whose
  tracks as drawn are shifted, eased or pushed apart by station spread), and its ghost, lie over the tracks it has platforms on (would
  have, for the ghost), drawing one separate box per contiguous run of covered tracks so uncovered middle tracks stay
  bare (e.g. tracks 1-2 and 4-5 on a 5-track piece leave track 3 visible, keeping one station label, dot, and click
  target; T-5063): each box spans its run's drawn track offsets from `station_slot_offs` plus 4 m past each outer track centre
  (`station_slots`, `platformSpans`, `anchorSpans`, `ST_SPAN`, T-4857), and platform faces sit beside each track wherever the piece is drawn track by track (`drawnEach`).
  A side is open if no track of the piece lies beyond it or the edge track has a platform facing that way. An open side
  reaches as far past its track as the normal double's rim reaches past its drawn track, at least 4 m (`fullReachM`).
- **A platform stops at the next track** [T-7894, `spanForRun`]: a side with a platform is drawn at its full width, or up to
  2 m short of the next track's centre where that is nearer (tracks 8 m apart show 4 m of platform, 10 m show 6 m). A
  side without one stops at half the gap, 4 m at most (T-5191). The next track is the piece's own next slot, else the nearest on
  another piece within 16 m on the same level, beside the platform's middle and both its ends (`Network::station_beside`,
  `ClockNode.beside`; the hover's from `preview_station_pick`). A side held back is closed, on a plain double too. A
  station at a track's end, the ghost on open ground and a planned move's box look at no other piece.
- **Box widths**: when both sides are open the box also keeps the normal minimum width.
  A closed side keeps its ground width with a screen minimum of the rim plus 1 px for visibility. The box shifts
  across as needed while the strips stay beside their tracks (`boxSidePx` and its shader twin). The normal
  box's width and length are fixed on the ground from zoom 15 (`BOX_WIDTH_ZOOM`). Its width is 1.125 times a plain line and its rim
  there (11.25 px, about 24 m at New York's latitude; `BOX_NARROW`, T-652), so its shape never changes with zoom and it is
  never shorter than it is wide. Further out, to zoom 14, it keeps that 11.25 px on screen (white 7.25 px
  across) while its length keeps shrinking with the ground, about 40-55 px at zoom 14. The same
  width in every mode: a wide traffic line or a ribbon of lines side by side can be wider than its
  stations (T-1821). A tram stop's box is 0.7 of that width, and a one-platform tram stop's box (below) 0.7 of its
  rims (`TRAM_BOX`, T-3540; Anita: 30% narrower). Everything that draws or
  tests a platform (box, crowd fill, track stencil, picking, placement ghost, selection
  outline, the cut-out in the bubbles) uses that one line (`polyFrame` in the shaders,
  `stationShape`, `stationPath`). Blueprint stations are drawn as blueprint track is (T-2930): a light blue
  fill (#a9cdf3) in a dark blue rim (#2f62b3), so they read as blueprint beside white built ones.
- **Overlapping platforms are one shape** [T-217]: every dark shape first, then every white inside
  its rim, so one outline runs around the whole (a blueprint's rim and fill are its blue).
- **Tapering wedge platforms** [T-3979]: two anchors of one station on diverging tracks whose inner faces
  face each other across a 6–80 m gap (at most 45°) fuse into one tapering box with end-cap rims, a faint
  grey tapered island surface between the inner tracks, and polygon picking across the interior.
- **Inside the white** [T-236], over the crowd fill: the track and line strokes run through the
  box (drawn where a stencil marks the white, without casing, each track capped at 30% of the white (at least 1 CSS px) before adding the spacing). With places, Line view's lines run through as wide as outside, casing included, so from zoom 14 to about 15.5 they can cover the crowd fill (`lineCapPx`).
  Zoomed in (from zoom 14.5), faint grey platform strips show each station's side or island layout [T-5092], with chevrons along a platform's edges where every line and direction stopping there is boarding only (pointing toward its track) or every one is disembarking only (pointing away) [T-4998, T-8690]. Where they differ there are none, so neither at a last stop where trains arrive and leave at one platform.
  Where strips from one or more stations overlap, the map paints the grey once so it stays the same shade [T-6775]. Where track spacing changes along an anchored platform, its strips follow the tracks and the white box covers the widest span.
- **A platform each side, close in** [T-658c]: at a double-track station (flag 16 in the
  station buffer), each direction's riders stand on their own platform, from the outer edge of its track (2 m off
  the middle plus half a track, at every zoom, T-6143) out to the rim [T-1121], instead of filling half the box:
  the + side is the right of the platform axis, so with trains keeping right those travelling along the
  axis stand there, and with trains keeping left those travelling against it (T-3297).
- **One-platform stations** [T-5891, Anita 2026-12-08: "every one platform station to look the same"]: a station
  whose platforms are all on one track (`ClockNode.slots`), with edges laid on at most one side of it,
  is one box over that track (`oneBox`, `ST_ONE`): any number of tracks, a one
  way station on double track (T-3332), a stop on single track (T-3540), rail or tram. The platform side is open unless
  the next track holds it back. The opposite side stays closed. It reaches 4 m (2.8 m for trams) or at most half the gap to a neighbouring track
  on the ground (`spanForRun`). A bulge sits on the platform's side over the middle half of the platform
  (`ONE_BULGE_K`), a quarter of the box's true width deep (`ONE_BULGE_SHARE`, Anita: "its width can be like 25% the
  width of the station box"). The bulge depth stays fixed on the ground. Its riders,
  both ways' on single track, fill the whole box as its fuller side; its one grey platform strip runs from its track
  to the rim on the platform's side; its waiting room is sized by the box. The station tool's ghost for one new
  platform alone is the same box. A passing station keeps a platform each side (T-3564, Anita: "drawing can go back
  for this case"). The platform's side is its laid face (`station_faces`, the outer side of its track by default on 2+
  tracks); a single-track stop with no laid face takes the outside (`map/stationSide.ts`; Anita, 2026-11-17): (1) followed through plain nodes up to 3 km, where the track
  leaves one track of a double (its join), the side that track is on, so the two legs of a split double
  face away from each other; (2) else on one-way track the side trains keep to; (3) else south-east of
  the track (east of north-south track, south of east-west), south-west where trains keep left (the
  mirror image). Drawing only.
- **A player link's bridge** [T-197]: a straight white band 3 px wide at zoom 15 (fixed on the
  ground) with the 2 px rim along both sides, between the nearest points of the two platforms'
  centre lines, at least 6 px inside each platform's ends; overlapping platforms get one inside
  both. **Members of a complex whose boxes do not touch** (centre lines more than 16 m apart,
  `BOX_TOUCH_M`) get the same bridge whether or not a passage was built [T-1859, network.ts
  `complexPassages`]: the shortest joins between platforms that connect the complex, with touching
  boxes and built passages counting as joined, so none is drawn twice. A drawn-only bridge costs
  nothing and walks at the plain change pace (a built passage is still faster, T-1281).
- **Selected** [T-163, T-189]: the station keeps its size and gets a 2 px dark outline and a soft
  dark glow 6 px beyond, round the union of the selected shapes and bridges, drawn under them;
  selected stations are drawn after the others and the demand bubbles are cut away over them. In
  complex view every member, bridge and connector is drawn selected. A click on a station picks it
  even over bubbles [T-1515].

**Station complexes**. The track model (`sim/src/track/complexes.rs`) links stations within 50 m
platform centre line to centre line or 100 m centre to centre, whatever their levels, unless the
player keeps them apart. Passages, buildings and chains of links also join stations. Each station
row carries its complex and distance group. Riders change between any two members on foot
(see [Stations in track-and-service.md](track-and-service.md#stations)).

For bound and unbound names see [ui-inspectors.md](ui-inspectors.md) "Renaming". A port keeps its
own name and can name a complex only when every member is a port. Every label, panel and list takes
a station's name from the row `foldComplex` makes. Where one name stands for the complex (Stations
tab row, complex view title, diagram label) it is the complex's name (`complexTitle` from any member).
A complex of one goes by what that station shows. Below zoom 13 a complex has one label.
It shows the complex's name at the station with the most lines (`stationLabels.complexWide`).
Close in each name shows, an unbound station's beside its building's too.

**Station buildings on the map** [T-2219, `map/buildingFloors.ts` drawing what `map/buildingNet.ts`
works out in the clock worker, the inside's geometry `game/buildingLayout.ts`; the tool and panel in
[ui-inspectors.md](ui-inspectors.md) "Station buildings"]:
- **One shape**: the floor (#f9f7f3 in both themes, as the boxes are white in both) and its members'
  boxes are one white shape with one rim in the stations' ink, 1.5 station rims wide (2 in the dark
  theme), half of it over the floor. Members are the stations whose drawn platform touches the
  outline; their own rims are not drawn on the floor (its floor marks the stencil), so they are plain
  white bands on it, and a part sticking out keeps its rim and joins the building's. No bridges are
  drawn between two members. Other stations draw over it as their own boxes. The track and lines run
  over the floor as over the land, and through the members' boxes as through any box.
- **Shops**: on the floor clear of the outline (3 m), every platform's box (4 m) and every line (3 m
  past its stroke) and the waiting room, cells on a grid lined up with the first edge, 13 m along
  the platforms by 15 m across with 4 m between, outward from a clear cross-hall 28 m wide across the
  middle of the long side. About 85% of cells have a shop, and 40% of those take the next cell too as
  one long shop; picked by the building and the cell, so they never shuffle. Seven pale colours with a
  rim 16% darker, the same in both themes; from zoom 17 a shop at least 9 px across has a glyph in its
  rim's colour, upright on the screen: a cup, a bag, a bowl or a book. No hover.
- **By zoom**: below 13 nothing (dots and connectors as before). From 13 the floor and rim fade in, the
  floor at 60% until 14; from 14 the whole shape, members' rims off the floor; shops fade in from 15
  to 15.5, glyphs from 16.8 to 17. A building with no station inside is at half strength with no shops.
- **The hall's crowd** (with platform crowds on, from zoom 14): riders past a member's side's room
  stand in the hall, one pool for the building (room: one rider to 2 m² of the floor not under its
  members' platforms, `hallRoom`). They are a stipple of the walkers' grey (2 px dots on a 4 px
  screen grid) on 4 m cells of free floor, as many cells as the hall's share full, nearest the
  platforms spilling first; red when the hall is full. A member's side turns red only when it is past
  its room and the hall is full; zoomed out a member's dot reads its fullest side against its own room
  plus an even share of the hall.
- **The name**: one label for the building, its name (the complex's when the player gave it none, T-3750),
  and its stations' own names go. From zoom 14
  it sits in the middle of the cross-hall, dark and bold on the floor in both themes, when the
  building's short side on screen is at least the name's width plus 24 px; otherwise below the floor
  (right of it when the floor is taller than wide on screen). Placed before the stations' names.
- **Selected**: the complex's building gets the selected stations' outline and glow round its rim;
  its members' boxes get none of their own.
- Car parks go outside the outline: the lot search tries beside its edges first, longest edge first,
  and counts any overlap with a building as bad.

#### Station upgrades on the map

**How they are drawn** (`map/facilityPlace.ts`, placed in the clock worker): from zoom 14.
The waiting room joins one box's side at its middle, one outline and one white round box and
annex: of the stations with one and both sides of each, the spot with the fewest other
platforms, tracks, car parks and the name label's patch nearby, else outside the platform's
bend; a station with one platform (a one way station, a single-track station with no passing loop) has it on
the platform's side, joined to its bar. The car park is a lot of its own outside the boxes (`map/parkingLots.ts`), drawn under
the track and stations, true to size: a 6 m aisle with a row of 2.5 by 5 m spaces either side
(a bay, 16 m), one bay for each station with park and ride up to three, as long as the
longest such platform within 80-300 m, rounded to whole spaces, along a platform of the
complex. Its spot is the first found, nearest first (near edge 20, 30, 42, 56 or 72 m from the
platform's centre line, past a box drawn at zoom 14; along that platform's middle, then a
quarter and a half of it either way; each platform of the complex, those with park and ride
first; the side away from the name label first) that comes within 18 m of no platform's centre
line, 6 m of no track and 4 m of no waiting room or other lot, and misses the label's patch
(below the complex for an east-west platform, to its right otherwise, as the names are
placed); failing that one bay, then 0.6 of the length (at least 60 m); failing all, the spot
with the least in the way. The surface and its lines are a little off the land's colour
(`lot`, `lotLine` in shadeTable.ts); the spaces' lines fade in once they are 2.5-4.5 px
apart (about zoom 16). Its hover names park and ride, the station and how many stations
share it, and a click selects that station's complex. A terminal's hover is on its buffer
stop: a dark bar only at the end of its platform where the track ends (a station with one
track leaving it, flag 512); a terminal with track on both sides has none. Station
flags 32 (the room drawn on this box), 64 (its side), 128 (park and ride), 256 and 512.

## Trains

- **Shape** [T-103, T-107, T-189, T-199]: not drawn below zoom 10 [T-542, `TRAINS_ZOOM`]; pills from 10, separate 20 m cars
  from 14 (`STATION_BOX_ZOOM`), in a darker shade of the line colour with a white rim blended over a pixel, antialiased.
  Width 3 px at zoom 10, 5.25 at 11, 6 at 12, 9 at 15 (linear between, held outside; true width only from
  about zoom 19), shared by pills and cars so the switch never shrinks a train. A train pill's
  minimum length is 2.2 / 0.75 times that screen width. It bends with its track along the circle
  through its ends and middle; it faces along the chord between its train's real ends, never the longer drawn pill's,
  so zoomed out it is not turned across a turn back's reversal just ahead of or behind it (T-6088). A drawn train never turns
  by more than its real body turns on the track, so a pill drawn longer than its train bends less to match (T-8696). Each car is turned along the chord between its ends and bends along its own
  circle the same way, so the consist snakes round curves (a tram's street corner too) and stays on the route
  at terminals (notes/T-047.md, T-4075). One instanced draw for all trains, positions from keyframes on the
  GPU, less each train's lag (below). A line's run is sampled every 50 m, and where its track strays more than
  0.25 m from the straight between two samples the simulation adds points between them (the interval cut
  in 2-32 equal parts, `run_samples`), so trains, trams and buses are drawn on their track or road.
  A click on any car selects the train unless a higher layer such as a station takes it (see [Picking](#picking)).
- **Cable cars** [T-7883]: a cabin is a rounded square, 0.7 of a train's width (3 m once that is wider), filled by its
  share of the 10 seats in one band (3 riders fill 30%, full has a red edge). Cabins are drawn only from zoom 14, where trains show their cars; further out they would run together. A
  cabin creeps through each station. At a line's last one it runs 5 m past the platform's middle, goes round to the other
  cable in a half circle and comes back (`CABLE_ROUND`; `round_end` in the simulation, `roundEnd` in `map/trainEval.ts`),
  and the line's color goes round with it. The bare cable does the same at a station with nothing beyond it. The half circle
  shows once the two cables are drawn apart. Where a line ends at a station the cable turns in, its color and cabins go
  straight on off the cable for it. Zooming out past 14 ends following a cabin.
  A cable station's box is a square with round corners, 0.42 of its half width, and no gray platforms (`stationLook`, `cornerOf`).
  It stays straight where the cable turns in it, from one end of the platform towards the other (`spanBox`).
- **On its own track** [T-6201]. Each sample and bend point gives the train's rail position. On paired tracks
  it gives the middle and signed distance to the rail instead, so a mirrored return can use the same row
  with the opposite sign. At a reversal on the same rail the path stays on that rail.
  As the lanes part, trains narrow to their true width.
  A train turning back leaves from the platform where it stood. A train held where it
  reverses (a shunt past the last stop, whose timetable jumps across the turn) is drawn at its stand after the turn,
  every frame: a trip time within 1/32 s of a phase's start is in that phase (`PHASE_EPS_S`, T-6088). Clicks
  find it where it is drawn. Each car end takes the track position and
  band there, and it faces along the line between them, so a train easing sideways with its band
  (lines side by side) or onto its own track turns with it (T-2182).
- **Never through the train ahead** [T-1965, `map/trainGuard.ts`]: each train is drawn from its
  own line's timetable, which can put a faster train inside a slower one on the same track (an
  edge in one direction). Each frame, for trains in or within 150 px of the view on lines that
  share track with another line, a train's front stays 30 m behind the back of the train ahead on
  its track (their true lengths; a platform track another train is on counts as one block, so a
  follower not already inside waits 30 m short of the platform's near end [T-5801]; zoomed out,
  lines sharing track are drawn side by side), and a
  train does not move onto a merge while another is on it. Passing tracks are real track [T-3972],
  drawn like any other tracks of the piece. A held train is drawn late in its own run (`lag` per trip, an attribute on the
  GPU), so it keeps its stops and speeds and waits outside a station where the train ahead stands;
  once clear it makes the lag up at 0.3 s a game second, drawn up to 30% faster than its timetable.
  Once clear, a train that reaches a stand its own timetable has (a hold at a merge, which the timetable
  charges to it already) leaves it when the timetable says, the stand cut by the lag [T-2199]: else the
  trains queued behind one standing out a merge wait each stand a copy of it, and the lag grows down the queue.
  A turn partway is cut no shorter than 60 s (`TURN_MIN_S`) [T-8234].
  A train still late when its next trip is due takes that trip as late as it is, and so on down its
  train's later trips not started yet, so no train is drawn twice. At most 20 minutes behind: a train
  that would be held later (a timetable that cannot be drawn, such as an express with nowhere to pass
  its local) is dropped instead of drawn through the train it waits for, at single track too, and so
  are its train's later trips already due; it comes back on time at its first departure not yet due
  [T-3264, `LAG_DROPPED`]. The hour's list of trips reaches the same 20 minutes back (`LATE_MAX_S`), so a late
  train stays on the map through the change of hour. A clock jump of over 15 minutes starts every train on its timetable.
  Between clock jumps, a train still on the same trip stays visible [T-6350]. A hold at departure
  keeps it drawn at the platform. If a hold would hide it or move it back at least 1 m and more
  than 0.01 game seconds, it stays at its last drawn position.
  Clicks, hover tags, the train panel and following a selected train use the drawn
  place. Setting `renderer.follow` to false turns the guard off.
- **Places at a line's end** [T-2980, T-2986, `map/terminalBays.ts`]: none where the sim says its trains carry on round into the other run (a loop terminal, `runRows.runsOn`, T-4811); on 2+ tracks, the sim sends the platform track keys each turning end uses, own platform first (`runRows.places`: multiple keys where a Terminal spreads the turn, T-1281, T-7007, track-and-service.md 6.2), at dead ends and through stations alike. Nothing is drawn past a line's last station (T-3053): a
  train stands whole on its platform, its middle at a dead end's platform middle or at a through
  station's stop, over the line's end by up to half its length less half the platform (`endClear`;
  the place distances are sent as `-p - 1` at a through end). A dead end
  without a terminal has one place, its arrival track's platform (held as a single-key `places` list): the next train waits
  short of the crossover until the one there has left, and each leaves over the crossover. Lines arriving at one end along the
  same track share its group, with occupancy tracked by real platform track key (`0..15`, `BAY_SLOTS`). Each arriving train takes its own platform if free within 30 s, else any free listed platform, else the one that frees first (own track on a tie); a place is free 60 s after its train leaves. The pick is worked out in the clock
  worker from the timetable, with the hour before the window, so every window draws the same
  (`assignBays`, four numbers per trip sent with the trips). Drawn: a
  train assigned to an alternate platform follows the sim's way for that platform's track key in and out (`runRows.alt`, packed into
  `lineTail` and read by `trainRowAt` in `map/terminalBays.ts`), taking only the real track and crossovers; past a
  turning stop, it lies on the sim's walk of that platform's track key (`runRows.walks`), and `endClear` caps the overhang
  at that walk's length.
  A line ending on single track has no bay pick
  (null at a dead end, empty `places` at a through end), since the sim never spreads on one track. A train standing at an end with multiple places holds no one on its track; one due at a place still
  taken (its train standing there, or leaving and not yet off the platform, or another due there
  ahead of it and already past its own hold point; but not one standing for the single track until it
  is in, which also goes in before those queued for the place) stands short of the throat (`max(platform, throat)` from `runRows.throat`), 30 m before it, until it is free, or where its timetable
  stands it for the place, if that is further on with its front short of the platform (T-3231). One
  already past that point stays its length and 30 m behind the one ahead, and one behind a train
  waiting there stays that far behind it. One place only (a through platform without a
  terminal): the train ahead holds it, as above. A line with places at its ends is guarded
  even alone on its track (`TrainGuard.placeLines`, T-2986), so a stand longer than its headway at a
  one-place end holds the next train back instead of drawing two there. Clicks and the train panel use the
  drawn place.
- **Taking single track in turn** [T-3202, T-3264, `map/trainGuard.ts`]: at every zoom, trains of
  opposite directions on two-way single track (the capacity's single-track stretches between
  passing points, `TrackApi.guard_singles`) take a stretch in turn. Each train's time on it comes
  from its timetable and lag, from leaving the stop before it to coming to rest at the stop after
  it (stops within 300 m of its ends, excluding stops inside the stretch). A train already on
  the stretch keeps it. If it reverses there, it holds the way back out too, so a following
  train waits outside. A train doesn't enter while another there, or waiting since before it, has any of the
  same track to take the other way before the two can stand clear (stretches less than a train's own length
  apart count as one) [T-8234]. The rest go in the order they first became due (waiting trains keep their
  first arrival time until they move off or an edit moves their way onto it, so later trains cannot cut in), and one coming the other way stands at its stop
  until 5 s after the other is in, so on a two-station line with two trains one runs while the other
  waits, about a run time late. Trains the same way go together (the train ahead holds them), and a
  train held for single track absorbs a later timetabled capacity hold once the stretch ahead is
  free. Every train of a line on single track in view is looked at, wherever it is, since the one
  coming the other way is often far out of the view. Lag is made up and capped as above (a train
  dropped past 20 minutes does not reserve the stretch).
  Drawing only: no figure moves.
- **Waiting at flat crossings** [T-1966, `map/trainGuard.ts`]: zoomed in to `CONFLICT_ZOOM` (14,
  where trains are drawn as cars at about their true length), trains in or near the view wait for
  each other at flat crossings and at junction moves that cross (the track model's conflicting
  pairs, `TrackApi.guard_conflicts`). The rule is by time: each train's time over a conflict comes
  from its timetable and lag, from its front 20 m short of the point to its back 10 m past it (a
  train standing over it at its run's end or start holds it for the whole stand). One already over
  it keeps it; the rest go in the order they reach it (those already over another conflict
  first), each standing with its front 20 m short until every train on a crossing route ahead of
  it has cleared, then going on late (the same lag as above). A train that will have to wait at a
  conflict before its back clears the one it is at stands short of that one too, so it never stops
  on a crossing. A train first looked at (come into view, zoomed in to, after a clock jump) takes
  its turn by its timetable too, so two found over one point are parted. Trains of a line with
  crossings but no shared track are then also held behind the train ahead on their track, as
  above, so one queues behind a train waiting at a crossing; a train standing out its turn at the
  end of its run holds no one there.
  No wait is longer than 4 minutes (`CONFLICT_WAIT_MAX`), and a train already 8 minutes late
  waits no more: past either it is let over, drawn through whatever is there. Zoomed out further, trains are drawn through each other at
  crossings. The timetable already carries the average wait at each conflict as a hold
  (track-and-service.md 6.2), so the drawn wait changes no run time, boarding or demand.
- **How full** [T-103, T-207, T-218, T-230, T-2186]: the core fills from its back like a gauge across the
  whole consist, in the dark shade of the line colour (48% of the line RGB) over an 18% white tint.
  **Shown riders** [T-8212]. Each departure of any vehicle varies by a stable fraction from -1 to 1 of
  1.5 times the square root of its riders, limited by the nearer boundary (zero, rated or half a rider
  below crush), also bounded at the panel's crowded mark half a rider over rated. Empty and full stay fixed.
  The gauge, hover, panel and disembarking figures use the displayed load. Boardings at upcoming stops,
  statistics, money and station activity use the boarding account. The typical vehicle uses the account
  too, except at the last stop where it averages the displayed departing loads.
  Apart from cabins, half full is every seat taken, full is the rated load (160 a car, 100%), from the boarding account
  ([track-and-service.md](track-and-service.md) 6.6): this train's riders on the stretch it is
  drawn on, empty at its last stop. Past 100% a second band, the dark shade 65% of the way to the
  warning red, fills from the back again, whole at crush (240 a car, 150%), where the train has a
  red rim 3.9 px wide (the white rim is 1.7 px). A boat is two cars (480 at crush); a Standard bus 7/24 of a car
  (47 at the rated load, red-rimmed at its crush of 70) [T-2195, T-2919, T-5950].
- **No figures yet** [T-230, T-324]: a train whose trip has no load yet (just after an edit changed its
  line's stops) is drawn striped in the line colour and white, never solid, and its tag says
  "Calculating trips". A trip with a load always shows it, whatever the hour or the day picked for the demand views.
- **Selected** [T-242]: drawn over every other train, unchanged, inside a halo around the whole
  consist: an outline in the map ink (dark, light in the dark theme), a band in the casing's colour
  (white, near-black in the dark theme), a ring of the train's shape 6 px out in the ink and a soft
  glow, so it reads even at zoom 11-13 [T-543]. A click tries the selected train first. It is followed onto its
  next trip [T-245, [ui-inspectors.md](ui-inspectors.md)].

## Platform crowds

[T-164, T-219, T-236, T-553] From zoom 14 the white of each platform box fills with a dark warm grey
(#a4a19d, right up to the rim, T-1121) as riders wait. Each direction of travel
has its half of the box along its length, either side of the middle of the station's tracks (close in on double track, its own platform beside its
track, "Stations", T-658c; at a passing station the island inside its outer track, T-2249); a platform whose trains all use one side (a terminal)
fills as one. A side fills from the middle outwards by its riders' share of the room
(`platformRoom`, [track-and-service.md](track-and-service.md) 6.6: 1,250 a side on 150 m), full to
both ends at that or more. A side is red instead of grey once it is full [T-559]; the red stays inside the box like the grey (T-713). A standing train covers the box's middle; from zoom 16 the sides show beside it. The crowd
grows between trains at the hour's steady arrival rate, from the account's own crowd when the hour starts [T-5903], jumps as riders changing from another line's train
reach it [T-554], and while one of its own trains stands there [T-1123] falls evenly over the stand
to the riders that train will leave behind, as the train's gauge fills alike [T-1785], growing again
once it has left; worked out on the main thread at most once a
game second, only while drawn.

**Riders changing trains** [T-1124; `map/transferBubbles.ts`]: with the crowds, from zoom 14, the
riders who change from a train at one station to a line at another station of its complex leave as
it stops, as one bubble per train and platform they go to: a disc of the crowd grey (a
lighter #b8b3ac in the dark theme, `walkers` in game/shadeTable.ts, T-1288) with a rim in the
casing's colour, moving from the middle of the platform left to the middle of the one they go to over demand's walk between the two stations (the boarding account's,
track-and-service.md 6.6), and joining that platform's crowd at once on arrival. Inside a complex its middle
never leaves the white [T-8729; `map/stationWalks.ts`, worked out in the clock worker beside the passages]: it goes
along the platforms' centre lines, through the passages drawn (the player's and the ones drawn without being built), across where two boxes touch (at most
`BOX_TOUCH_M`) and over a building's floor without crossing its outline, by the shortest of those ways from middle to
middle, whatever the levels. Nobody walks through a blueprint station. It covers that way in the same walking time, so it goes
faster the longer the way round is. Two stations with no white between them (over the street, a BRT station's dashed
join, a platform that only touches its building's edge) keep a straight line. Its radius is the
platform box's white half width times the square root of its riders over 250 (`BUBBLE_RIDERS`),
held between 0.35 and 1.3 times it, in a passage too: one of over about 90 riders is wider than the passage. A change at the same station walks nothing and joins at once,
with no bubble. Built once a game hour from the account's slice; each frame only sets the time.
The hover says "40 riders changing to subway A".

## Life at stations

[T-686; `map/stationLife.ts`, `stationSound.ts`, `faces.ts`] From zoom 14 (`STATION_BOX_ZOOM`), with
the clock running, an arrival at a built station or bus stop in view is found by the vehicle passing
the stop's offset between two samples (eight a second, half as often while the camera moves, only the lines stopping in view).
A hidden page or a gap over 150 game seconds skips arrivals. Below
zoom 14, or with Faces off and Volume at 0%, no timer runs and there is no canvas. The riders come
from the boarding account: those who get on are the platform's crowd when the train arrives plus
arrivals until it leaves, less those left behind; those who get off are the load carried in plus
those who got on, less the load carried on.

- **Rider hats** [T-5266]: in every city the same accessory roll gives each purchase a fixed share
  of new faces. Cat ears 3%, flower crown and bunny ears 2.5% each, conductor's hat 2%, cowboy hat
  1.5%, frog hat 1.25%, wizard hat 0.75%, gold crown 0.5% (14% together). An unowned hat leaves
  its share unused. Buying or returning leaves faces already on the map alone. Speech bubbles clear
  the tallest hat. Faces off hides them all.
- **Faces** (except buses and ferries): one per 20 riders getting off (rounded at random), at most 4 per train, 5 per platform
  and 36 in all. Each rises 30 px over 2 s and fades, 14 px across at zoom 14 to 20 px at 17, from
  its train's own platform as drawn (each line's station is its own box, so a complex's faces stay
  with their lines; the figures are that platform's own) [T-2751]: one of 5 places spread over the
  middle 80% of the box, the least used by faces alive on that side first, 55% of the box's half
  width out from the centre line on the side its riders stand (as the crowd fill's sides), off the
  track. Happy (pale yellow, blushing); sad (blue, brows raised at the
  inner ends, a tear, a frown) when the train before left 20 or more riders behind (`CROWDED_LEFT`);
  tired (drained yellow, heavy lids, a flat mouth) when the riders waiting have waited 10 minutes
  or more on average (`TIRED_WAIT_S`) [T-696, T-802]. The average counts the newcomers at half the
  time since the last train left. Those it left behind count the whole gap plus half the previous
  one (using the same gap again if the previous one is unknown). The hour's first arrival at a
  platform has no figure and is happy. Sad wins over tired. No face
  is red. A few have a rare look [T-1154], drawn at random when the face appears and kept for its
  life (`pickLook`): expressionless (dash eyes, straight mouth) 4% and asleep (closed eyes, a small
  round mouth, a z) 4% on happy and tired faces; crying (eyes shut, a wailing mouth, two streams of
  tears) 8% and knocked out (cartoon X eyes, a tongue out) 3% on sad ones; a bucket hat, a
  baseball cap or sunglasses at 4%, 4% and 3% respectively on any face (no sunglasses over shut or X'd eyes, and no z
  under a hat); short hair 14%, long 12%, a ponytail 8% and wavy 10%, in one of four colours (brown, black,
  auburn, honey), on a face with no hat or with ears or a crown [T-1852, T-2906]; wavy is drawn 1.8 times as often in
  Africa and Europe (1.5 to 1.6 in the Americas and Oceania) and a quarter to 0.4 times as often in
  East and Southeast Asia (`wavy` in `map/faceTones.ts`); and a child, drawn at 72% size, 6%. In a country the
  table in `map/faceTones.ts` lists (the station's zone's country), a face is one of six plain skin
  tones instead of the mood's yellow, drawn from the country's weights, tired ones mixed 35% towards
  drained yellow and sad ones 45% towards blue, and its hair colour is drawn from the country's weights (black
  for about 9 in 10 in East, Southeast and South Asia); elsewhere the yellow face and evenly drawn
  hair [T-1907]. Three sprites on a 2D canvas over the network; a frame loop
  runs only while a face is alive. Not in the demand views' way: the bubbles draw over them. One face
  in 100 that has no rare expression says something in a small speech bubble, in a language of the
  station's country, and lives 3.5 s [T-5887]: small talk, a remark for their mood or the local
  time, a phone hello, a greeting or the way to another running line at the complex. Every phrase
  that fits has an equal chance, and the last 8 said anywhere on the map are not said again yet
  [T-8617]. A country `map/facePhrases.ts` has no language for has no bubbles, never ones in
  another language.
- **Sound** [T-8330]: a dry marimba for buses including BRT, muted string for cable cars, harbor bell for
  ferries, a soft sine note for trains and trams. The marimba and the bell's strike use the same recording
  and stay silent until it loads. Each bell pitch is prepared once in idle time after decoding.
  Short and crowded arrivals reuse the same bell with a different envelope or playback rate.
  The bus sounds an octave below the line's note, one of the 12 semitones from C5
  [T-706]: a city's first five lines (a line's city is where its first stop is) take C, E, G, D, A in
  that order, later lines a semitone from their number. The note is chosen once, when the arrival
  code first meets the line, and kept in the save (`notes` in the header: note and city, per line id,
  kept after the line is deleted), so deleting a line changes nobody else's; a line's rank is how
  many lines were given a note in its city before it. Missing notes are assigned together on an arrival, in line
  number order. A line with no stops or in no city uses its number and stores no note. A platform with sad or tired faces sounds a minor third lower, softer, sagging [T-696]; then pops (a short
  falling blip) as riders get off (higher) and on (lower), 1 to 4 each by the rider count. The
  getting-off pops [T-1122] are skipped at a 30% chance (`OFF_SKIP`); otherwise the group is
  shifted by a random up to 4 semitones either way from 640 Hz, each pop up to a semitone more,
  at a level in proportion to the riders getting off: the pops' own at 80 riders
  (`OFF_FULL_RIDERS`), never under a quarter of it nor over 1.25 times it. Each arrival takes one
  of three lengths at random [T-1153]: short at 45% (the note rings 0.6 as long, then one group of
  pops, getting off or getting on, at most 2, straight after it), medium at 35% (both groups, at
  most 2 each), full otherwise. Silent
  until the first click or key with Volume above 0%: the audio context opens once it is over, with no button held and the
  camera still, when the page is next idle [T-1207] (`map/audioOut.ts`). Volume is the setting times a zoom gain (a quarter at 14, full from
  17), divided by the square root of the number sounding in the last 0.9 s including this one.
  The second and third get the note alone, none beyond three. Buses play last in a sample
  and count all recent arrivals. Other modes count only non-bus arrivals, so a bus cannot silence a train. Sound is panned by the station's
  place on screen. At the second speed at most two pops per group, none of the arrival sounds
  at the third or faster.
- **Train sounds** [T-1776; `map/trainSound.ts`]: under the same volume slider and
  audio context, from zoom 14 (`TRAIN_SOUND_ZOOM`, 15% at 14 ramping quadratically to full at 17),
  for visible rail/tram lines (not buses or ferries). Sampled from `renderer.draw` every 80 ms
  (160 ms while panning). Soft pass-by (band-passed pink noise with a gentle Doppler sweep and
  low triangle rail hum, panned slightly along the train's motion) when a moving train (>= 4 m/s)
  reaches closest approach near the screen centre; soft acceleration (rising sine traction hum,
  quiet second harmonic and rising band-passed wheel/air swell) when a train pulls away or starts
  accelerating in view (>= 0.15 m/s^2). Both pick from four slight pitch/level variants, never the
  same twice in a row, scale pitch (`mult^0.16`, 0.78-1.32) and duration (`mult^-0.4`, 0.48-2.0)
  with playback speed, taper off above 4x and stop at 16x and above, capped at 3 concurrent sounds
  within 0.8 s with per-kind gaps (0.35 s / 0.45 s) and per-trip cooldowns (4 s / 3.5 s).
- In Settings, Faces is on by default under Show. Volume starts at 60% and controls all sounds.
- **Building sounds** [T-1282, T-1413, T-1474, T-1532; `map/buildSound.ts`, voices in `map/buildVoices.ts`,
  recordings in `map/samples.ts`] share the volume setting and have no zoom gain.
  An achievement notice plays Rising on marimba with harbor bell (`achievement`, peak 0.096).
  A region goal plays the same recording at half that level (`goal`). They share a 2.5 s gap.
  The track and station tools play the placing sound at the click unless the ghost already shows
  a refusal. A later refusal can add a knock. Other edits sound once the worker accepts them
  (`setAfterEdit` in `game/world.ts`), including a new line even when its first attempt failed.
  A refused edit gets only the knock. A train count step the cash will not cover is
  refused before it is sent (`trainShortfall` in `game/money.ts`, the worker's
  rule: the cars the line's busiest row needs beyond the cars owned, at the car price, against the
  cash): the knock alone, nothing changes [T-1797]; so is a headway step (or typed headway) at or
  over the row's shortest headway (`rowHeadwayTrains` in `game/world.ts`, from the limits the line's
  panel last read) whose trains the cash will not cover; a shorter headway, a line whose limits are
  unread and a bus line go to the worker [T-1800]. Rapid train changes folded into one edit
  sound once on acceptance. Recordings (`app/public/sounds/`, with
  their leading silence cut, decoded when the audio context opens; peaks at volume 1 in
  `buildSound.ts` `PEAK`): a finger snap on placing track as blueprint (0.21) and, three semitones lower (rate times 0.84,
  `SNAP_RATE`, the same four variants around it), placing a station [T-1698].
  Changes to track, junctions, platforms and buildings use the track snap. Removing
  track, stations or buildings plays it four semitones lower [T-8224].
  A gun magazine insert (`construct.wav`, 0.66 s, 0.15) on construction (button or C, line, piece,
  move group, rebuild, built crossovers), a paid station upgrade or passage and built station track,
  way and platform edge changes. The blueprint station equivalents get a pop. A wood knock
  (`knock.wav`, 0.16 s, 0.12) on every refusal (`say(text, true)`, a money refusal names the purchase).
  A quiet cork pop (0.09) on changes to lines, trains, schedules, stops, waypoints, directions,
  speed limits, enabling or disabling a mode or group, and removing upgrades and passages.
  The snap and the pop each play one of four variants (playback rate 0.94, 0.98, 1.02, 1.06 with
  gains 0.95, 1, 0.85, 0.9; `VARIANTS`), the construct one of three (0.96, 1, 1.04 with gains
  0.95, 1, 0.9; `CONSTRUCT_VARIANTS`), picked at random, never the same one twice in a row
  [T-1658, T-1683]. Synthesised: a soft chime of two sine notes (E5, then A5
  0.16 s later, 0.7 s each) when a whole-game load that held the clock over 30 s ends
  (`loadComplete` in `game/loading.ts`, T-1655). A line's opening day makes no sound. Silent: opening a panel, hovering, tabs, names,
  settings, fares, line and group looks, selecting, undo, redo, loans, pause, speed, camera, follow and drag previews. The same sound twice within a short gap (construct 0.3 s, snap
  0.15, pop 0.05, knock 0.25, chime 1) plays once. One audio context serves all (`map/audioOut.ts`):
  opened with `latencyHint: "interactive"`, resumed at once, a silent buffer played through it once
  the files are decoded.

## Station names and capacity tags

- **Names** [T-032, T-074, T-101, T-169; `map/stationLabels.ts`]: DOM labels in the UI font above
  the overlay. Hidden below zoom 12; above it padded collision boxes keep them apart (48 x 28 px
  until zoom 14, then 20 x 12), transfers first, then constructed stations, then lines. A
  complex's stations sharing a name have one label at their mean position, oriented like the
  member with the most lines. They beat basemap place names through an invisible symbol layer of
  the same names that MapLibre's collision honours. A flat pan moves their shared compositor
  layer; a zoom, rotation or tilt moves each shown name with its station every frame at the spot
  it last took (T-1621); placement and the greedy overlap pass run at most every 100 ms while the camera moves, and on edits, font loading,
  showing labels again and after movement ends. A 256 px margin prepares names entering the
  screen, and a pan re-places them after 128 px of travel (notes/T-074.md).
- **Opening day** [T-1434; `game/openingDay.ts`]: a line opens when it first runs with trains in
  this page's session (running, and some level's trains above 0), having been in the world before.
  For one game day (86,400 s of the clock, from the moment it opens) the line's Riders cell in the
  Lines tab counts up from 0 to its figure over 2.4 s, eased out, starting when the figure first reads above 0
  with the tab open ([ui-inspectors.md](ui-inspectors.md) Lines tab). Not saved: a loaded game
  shows no opening days, and one in progress ends with the page.
- **Capacity dots** [T-184, T-224, T-256, T-1772; `map/capacityMarkers.ts`; what they mean is in
  [track-and-service.md](track-and-service.md) 6.2]: a 16 px dot centred on its
  resource's point, a 1.5 px ring in the casing colour (white, near-black in the dark theme). Dots
  keep 6 px clear of one another below zoom 14 and 3 px from it; the worst delays place first and a
  dot that would crowd one already placed hides. Station names neither move nor hide them: names
  draw over dots (z 2 over 1). While the camera moves, each shown dot follows its resource every
  frame, and which dots show is worked out again at most every 100 ms [T-1614]. While a tool other
  than select is on they take no pointer events, so a press reaches what is under them. With
  select, a dot that opens nothing of its own (not a junction) selects what is under it, its station
  first.
  **Shown** on the map as a round dot on every resource at 75% and up, for the demand period in
  force (its slot's); nothing shows below 75%. It is a gauge (before it a clock face whose hand was the
  wait): a white disc with a ring whose colour runs from yellow at 75% through orange at 90% to red
  at 100%, red when over 100% or full with some line's trains waiting for room (overloaded). Inside,
  a three quarter dial and a needle at the utilisation (full scale at 100%, so lower right when full
  or over). No number on the dot; the wait is in the hover. Hovering it shows three lines: what it is and its
  utilisation ("shared track at 81% of capacity", ">100%" when over), its trains an hour against the
  most it takes ("20/25 trains per hour"), and the wait per train in the period in force ("Slows
  trains by 1m21s in the morning peak", at midday, in the evening peak, in the evening, at night; no line without a wait).
  Dots sit over the network, under station names and the demand views' bubbles. Of equal delays the higher
  utilisation places first. A junction's dot, like the junction itself, opens the junction inspector.
- **Reversal icons** [T-797, T-1581, T-4178; `map/reversalMarks.ts`]: over a station where a line's trains
  reverse partway (`LineStats.reversals`, from `TrackApi::line_reversals`) or a bare track end
  they reverse at (`LineStats.endTurns`, `TrackApi::line_end_turns`), only where that turn limits the line
  (Anita 2026-11-24: "not show the little yellow icon if its not the limiting factor"): at some demand
  level the turn is 90% full or more and the line's tightest spot by 0.1 trains an hour or more, so a tie
  with its ends, or a stretch it runs out and back over, keeps it off (`WorldView.turnLimits`, from
  `TrackApi::turn_limits`, `Capacity::turn_limits`). The line panel's stop list marks those stops alike, and the
  issues list lists only those places. A loop that turns back at its
  first stop and at one other stop, nowhere else, runs out and back between them (over a one-way pair,
  say), so both are its ends and neither is marked, nor given the stop list's turn icon
  (`partwayReversals` in `game/turnedLine.ts`, T-3538). The icon is a badge in the built flat
  junction badge's style: the casing colour inside, a 1 px amber ring and an amber U-turn arrow
  (#c98a00, #e8b020 in the dark theme), at 0.9 opacity, floating on a 1 px stem 6 px long just
  above the place so the stop editing marker on it stays clickable. Its diameter is twice the
  built flat junction badge's radius (`quietBadgeRadius` in `map/stationGeometry.ts`: 7.5 px at
  zoom 14, following the square root of the map's scale as the ridership circles do, held between
  4.5 and 9.5), 1.6 times that while a placing tool is on (track, station, line, blueprint or bus),
  switching at once. It hides with the stations below zoom 9 (`STATIONS_ZOOM`), never for names,
  and shows during stop editing too. Hover
  (a game tag) names the station ("Track end" at a bare end) and for each line the most trains it lets
  the line run ("Reversing here limits <line> to 15 trains per hour"). With select, a click selects the first of those lines (not
  while stops are edited); with another tool it takes no pointer events.

## Edit note

Once demand has settled after the player's edits (`game/editNote.ts`, `ui/EditNote.tsx`), the map's upper left, under the view rows and the demand alert (in
`.map-top-left`, so it moves up when rows are folded), shows the change in train trips a day and
in the network's profit a day. Plain 12 px text on
the map with a halo in the background colour, no box; each row after a 12 px arrow, up in `--good`
green or down in `--bad` red; the profit row's text is red when it falls. A row whose change rounds
to 0 (trips to 0, money under $500) is left out, and with both out there is no note. The numbers
ease up from 0 over 0.9 s, fast at first. It stays 8 s, longer while the pointer is on it, and goes
at the next counted edit. Each row's hover gives the before and after for the day shown. For exactly
one line (the line an edit names, or a new line) it adds that line's own riders under the trips
and its profit under the profit.
Under the rows, the bullets of the lines whose riders (boardings a day) moved most, most first, up
to 5 and only those that moved by 100 or more [T-2390]: each a small bullet that selects its line
on a click, its hover the line's name over its before and after.

- **Estimating** [T-2626; `game/profitEstimate.ts`]: after a trains, headway or cars edit on a
  running line (and no other kind of edit since the last settled state) the note shows at once the
  profit row alone, as an estimate in muted text (`--muted`, the arrow
  grey, never red or green), no trips row and no line bullets. The hover gives its parts for the
  day shown, running cost, estimated fares and estimated upkeep, leaving out parts under $500.
  Running cost is the lines' a weekday (`runningADay`) against the last settled
  state's, exact. Fares are that state's, plus the wait term: each boarding waits half the headway,
  so a period's riders change by boardings x (exp(e x change in wait) - 1) on each line whose trains
  an hour changed (a period going from trains to none loses its boardings), e being `DemandView.fareSense.local`
  per minute over the rail trips (the minutes a fare dollar costs are the boardings' mean over the
  lines' countries), and each rider gained or lost pays the network's mean fare a trip, and adds
  what the line's own riders add to station upkeep a boarding. What the trains
  pay towards the track (T-7997) is exact, as running cost is. A cars edit
  moves no wait, so its estimate is running cost alone. The estimate is read against the last settled
  state, so edits add up and a line's early local result does not move it. It stays, and follows
  the network, while demand settles, with no 8 s limit; the settled note then replaces it, its profit
  easing from the estimate to the solved figure. With no estimate (any other edit, a figure under
  $500) the note waits as before. When a zone's level of detail changed meanwhile (like with like,
  below) the estimate is the note and goes after 8 s [T-2682]. The line panel and the Lines
  tab keep their "calculating..." figures.
- **Which edits**: all edits except those marked neutral in `workers/editTraits.ts` (line look,
  group changes, `fareRef` and loans). That includes trains, headways, stops, lines,
  cars, high speed, track, stations, construction, fares, undo and redo. Edits made while demand settles from earlier
  ones add up: the note is the change since the last settled state.
- **Settled**: the day shown's demand result is final, demand is not updating, no city is loading,
  no line is being calculated, and the final shown was solved for a
  network made at or after the world version the last edit came in [T-2658] (`finalWorld` in
  `game/demand.ts`), so a final of an earlier edit's network, shown the moment before the held edit is sent,
  is never taken for the edit's; or, when no network came after the edit (it changed nothing demand
  reads), 8 s with no edit, load or demand update. Both sides of a note are so settled.
  A change of demand day drops the comparison (average day uses weekday). It expires after
  5 minutes without a counted edit, demand update or load, or 20 minutes in all. Held demand resets both
  timers. A network with no line
  running has 0 train trips and its edits wait the same way [T-7472]: moving an only line's end leaves
  it planned until the end's crossover is built. Before the first edit it counts as settled at any
  moment, the game's load included, so a new game's first line has a note however early it is
  built [T-2682]. While the zone in view is shown
  coarse with its fine figures on the way (`refiningZone`, a zone's first solve) edits wait for
  those, up to a minute.
- **Like with like** [T-2180]: while edits settle (`editsSettling`) no zone changes its level of
  detail ([demand-runtime.md](demand-runtime.md) "Levels of detail"), and when a zone with train
  trips in both states is shown coarse (`roughZones`) in one and fine in the other (a change already
  under way at the first edit) there is no settled note: coarse and fine figures differ by more than
  a small edit moves. A zone with no train trips on one side (new to the network) is 0 there at any
  level, so it never counts [T-2682].
- **Figures**: for the day shown (the weekday's for the average day). Train trips [T-2237] are the
  trips taken by rail, each once however many lines it rides (`railTrips`): every zone's view's
  `railTripsPerDay` (the city views' train trips) plus the market's between places (longer trips
  and commutes, `intercity.railTripsPerDay`), summed from the zones because a local or focus
  result puts in a zone's figures and leaves the network view's total as it was. Counting
  boardings instead could show a fall when a line saves riders a change. A line's own riders in the
  hover are its `ridersPerDay` (its boardings, the riders fares are paid on; the Lines tab's Riders
  are the boarding account's past 24 hours, which leave out riders full trains turn away, so the
  two can move apart); profit is the day's fare
  income (`incomeByDay`, what the clock pays), minus the lines' running cost a weekday
  (`LineInput.runCost`, whichever day is shown) and the upkeep a day. A line's own profit
  is its fares, its trains' running cost and its share of upkeep, as the Lines tab's Money.

Hidden with the rest of the interface (F2). Not saved.

**Passing note** [T-1709, T-2166; `ui/PassingNote.tsx`]: a line of words at the map's upper left,
under the edit note and in its look (plain text with a halo, no box), for 5 s (the sent feedback's).

## Hover tags on the network

On the map and diagram, daily riders and money stay visible under one “calculating trips…” label while any line counted there still awaits its edit’s local city result or full intercity result [T-7857].

- **Track** [T-157, T-526, `map/trackHover.ts`]: with the select tool or a build tool, the pointer on
  a line or track shows a tag at once saying what the track display draws there. Line: the line's
  bullet and name on one row, then riders on that stop-to-stop stretch, both directions together,
  for the day shown (including zero, counts to the nearest 100 above 1,000), with a third row
  naming any purpose filter. Outside Traffic no riders row until demand answers. Over track with
  lines on it (as in Level and Speed) the tag gives their riders on those stretches together.
  Only running lines with vehicles count, including weekend-only service. Withhold a shared total while a line's service or rail path is unknown.
  Skip return stretches outside shared stops. Count both ways for one stretch at the pointer, or just the directions passing there when different stretches of the same line overlap, even if they map to the same outward stretch. If no stretch covers the point on a picked line, use the stretch drawn there.
  Traffic adds average load, the stretch's riders (every purpose) over what the
  day's trips hold at the rated load (160 a car), the line panel's Average load for one stretch, the trips counted
  from the boarding account for the day shown (the average day 5 weekdays, a Saturday and a Sunday
  over 7), able to pass 100% up to crush's 150% [T-2186], no row until the account answers or where no trips run [T-2007];
  and with capacity marks on, a red warning for the period in force on track at capacity,
  then its vehicles per hour against the most it takes, its capacity dot's figures.
  The tag names the vehicle by mode in capacity, Speed and Profit rows (cabins on cable car track).
  Whatever the display, the tag also carries one row
  for the level at that point (an up and down arrow, then "+1" on its Level colour), led by the track count's icon
  (T-3727) and an arrow along the one track under the pointer (`trackUnder`, any count), turned as that track lies on
  screen and pointing the way its trains run, a filled head at each end where they run both ways,
  and the speed limit beside it (two right chevrons, then "120 km/h" on its Speed colour) [T-2007], each colour at
  half strength behind dark text, 2 px short at the bottom so rows' colours leave a gap
  (`map/trackTagRows.ts`, `.tag-chip`). Speed adds the fastest vehicle's speed on its colour when
  the segment has a sample. Speed and Profit say no vehicles run only when the rider lookup
  finds no service there. Missing speeds and upkeep alone leave riders visible. In Profit the leading rows give fares
  as a share of positive costs on its colour, profit for the day shown and per distance unit, fares,
  running cost and upkeep, negative money red. Where only daily upkeep is available it follows
  the riders or no-service row. Missing figures get a calculation notice.
  Over track the last row lists the lines using it as wrapping bullets in the
  chosen line order (`lineBullets`), omitted if none. Over a line the tag is that line's alone.
  A planned, inactive or broken line gives its status, including the deactivated city for an
  inactive one. Before the first solve Traffic shows that trips are being calculated.
  The tag follows the pointer along the track. Leaving, pressing, dragging or
  zooming hides it. It follows the pick order: with the select tool, bubbles, capacity tags and
  handles above the network keep it hidden, except on a line, station or train, which come before
  the bubbles [T-1515], and inside a station ridership circle [T-1448]; with a build tool it sits above the pointer, clear of
  the tool's own tag below, and leaves out the station ridership circles. A mark on the track names itself
  ("Flat crossing" or "Flat junction" with the elevation and, where trains run through it, its trains per hour against
  the most it takes, "12/30 trains per hour": its capacity dot's figures, at any load, `TrackApi::flat_loads_in`, T-4794;
  "Ramp up to +1", "Tunnel portal down to −1",
  "Blueprint" on blueprint track), over the track's own tag; a junction without a mark says nothing. The
  stop editor and the trip tool have no track tag. The track tag and the build tools' tags are
  drawn over the bubbles' tags.
- **Trains and stations** [T-194, T-305, T-313; `map/networkTips.ts`]: the same tag (wrapping at 320
  px). A train: "Line 1 train", "340 riders aboard" and "352 seats, 1,280 full". A station:
  its name, then its lines as bullets, each once (a station drawn as its own dot or box lists its
  own lines; a line that serves the station one way has a chevron in its colour after its bullet, pointing the way its trains head, turned with the map, T-3111) [T-559]; with ridership circles on, its complex's circle's count rows ([ui-demand-views.md](ui-demand-views.md) "Station ridership circles": under Total the riders, then entries and transfers apart, each after a dot in its colour) [T-722, T-1448]; where crowds
  are drawn a row per line and direction with anyone waiting (the line's bullet, "to Van Cortlandt
  Park-242 St", "120 waiting"), the count in the alert red while that platform side is full, or
  "Nobody waiting on the platforms". On a dot, the crowd lines are its pie's numbers ("1,257
  waiting", red when full, then "Fullest platform 45% full"). Both name the place by the station's kind: platforms for
  trains, stop for trams and buses, port for ferries (`stationVehicle` in `game/vehicle.ts`) [T-7563]. A
  ridership circle away from the network gives its busiest station's name and the same rows. Refreshed each
  game minute while shown.
- **What else is here** [T-732, `map/hoverRest.ts`]: with the select tool, when the pointer rests
  250 ms on the map, a list under the hover tag names what else is under it, at most one demand
  bubble (its count line, behind a small circle), one station (its name, behind a small platform
  box) and three lines (bullet and name, in pick order), the thing the tag already describes
  counted in those limits and left out; nothing else under the pointer, no list. Clicking an entry
  selects it (a bubble beneath the selected station selects that bubble). The pointer may cross
  from where it rested to the list, inside the hull of that point and the tag with its list,
  without either moving; leaving that area, pressing, scrolling, a camera move or an edit to the
  network (track, which lines run where, a station placed or renamed, a line renamed) drops the
  list; demand and the clock's figures changing do not [T-753].
  The query runs once per rest, never per move. Pointing at an entry lights that thing on the map
  (below) in place of what the pointer rests on [T-741].
- **Lightening** [T-730, `map/hovered.ts`]: with the select tool, what a hover tag describes is
  drawn lighter at once, mixed toward white in both themes: a demand bubble 30% (the disc whose tag
  shows, any disc layer), a line 30% along its whole length, bare track that edge, and a station's
  dark rim 60% over its whole complex (with the bridges and connectors between its members). A
  train, a mark, an airport badge and the station ridership circles light nothing; build tools light
  nothing. It is a uniform in the shaders: a change redraws once and rebuilds nothing.

## Drawings

The pencil below search draws freehand lines on the ground under the network (3 px, 70% opacity).
The preview and finished line round corners alike, keeping both endpoints fixed. The eraser follows the visible curve.
Drag with one finger or the left button. Two fingers or the right or middle button move the map.
Choose a color with the line picker. It starts red and remembers the last choice in this browser.
The eraser removes whole lines within 8 px. Clear removes all. While the pencil is active, Ctrl+Z
and Ctrl+Y undo and redo drawing changes, including Clear, up to 50 steps in this session.
Esc cancels a drag first, then closes the tool. Settings → Show → Drawings hides both pencil and
lines without deleting them. They stay in the game and in exported files, outside Community and
the schematic. Drawings cost nothing and have no effect on service. [T-3654]

## Picking

The cursor, bubble tag and track tag share one pick per mouse move at the same point with the same train visibility.

Track, lines and stations waiting for Construct are drawn, marked and picked only at their planned places (T-8183,
`workers/clockMain.ts` `readPlan`); constructed track and stations at both, the planned ones in blueprint blue. Running lines stay where trains run.
Clicks reach only what is drawn on top [T-486]: a click never acts on something drawn beneath
another clickable thing. Picking follows drawing order [`map/pick.ts`, `main.ts` `selectAt`], top
first: editing handles (a selected stretch's corner squares, which take their own presses, and the
select tool's squares on selected points, which pass over the bubbles, their hover tags and the
trains beneath, `map/endMarkers.ts`); the selected station (cut out of the bubbles); demand
discs (commuter bubbles over longer-trip discs); capacity tags (under
the discs; one that opens nothing selects what is under it); stations, so a station with a train on
it is picked, not the train [T-1414]; badges, small and nearly always on other things, so they come before what lies
under them and before a demand disc too (a flat junction's or one-way mark on a junction picks the junction, a bus stop its
panel or station; a mark that opens nothing, a crossing or a ramp, passes the click on) [T-6167]; trains (the selected
one first), then lines, junctions and track; within a layer what is drawn under the pointer
wins, the last drawn where several are, else the nearest within 7 px (track, drawn thinner than that, always the
nearest, measured to its drawn tracks once double track is drawn apart) [T-5823]. A click again on the same spot
(within 6 px) on track already picked, with nothing left to narrow, takes the next track there, blueprint and built
alike, in Select, Delete and the blueprint box, so track drawn exactly on top of other track can be reached; with lines
there, past the last track the lines come round again. Hidden layers do not
intercept. Station names, airport badges, attraction marks (T-263, docs/ui-demand-views.md
"Attractions" for the mouse double click) and the stop editor's markers take no single clicks: a click on
one reaches what is under it (a badge sits on its airport's destination bubble; the stop markers' station
is picked by the stop tool). Network
hits reach 7 px from the centre line, or half the drawn width where a line is wider [T-227].
Demand discs
drawn under 8 px in radius (16 px for a finger) are hit within that of their centre [T-566, `MIN_PICK_PX` and
`TOUCH_PICK_PX` in `map/demandHover.ts`; the hover tag follows the same test], unless a disc drawn above them holds
the pointer; where those areas overlap the nearest centre wins.
Clicking the line already selected selects the track under it. In the Line and Traffic views the view decides what the first click on a line picks, the line; All tracks or One track (and Ctrl, ui-building.md) decides only what the track click after it takes [T-5689]. In the other views, asking for one track picks the track at once, not the line [T-5542]. Clicking the station already selected selects track lying under its box that does not touch its node (a siding), T-3629. Where several lines are under the
pointer (drawn over each other, or side by side [T-1799]) a click selects the nearest, and between
lines within 2 px of each other the one with more riders per day on that stretch (more trains an
hour times cars before demand answers); a click with one of them selected selects the next in that
order, and after the last the track, whose inspector lists them all [T-1907, `pick`'s
`chooseShared` and `size`, `lineSizeAt` in `map/trackHover.ts`]. Bus, BRT and ferry routes join the same cycle [T-4046, `cycleShared`]: they come after the train and tram lines (in the order of `BusLayer.linesAt`, nearest first), so bus routes on one street, or under a tram line, are each reached by clicking again; with no train or tram line there the cycle goes round the routes with no track step. A bus stop under the pointer still takes the click first where no train or tram line is there. Clicking a selection's longer-trip discs keeps the
parent selection. Selected editing handles stay draggable above the
demand view.

**While building** [T-526]: with a build tool on (track, station, delete, blueprint),
the demand views (bubbles, inter-city bubbles, airport badges and their labels) are drawn
beneath the network, blueprints and stations, since the tool is about track. The tools' clicks
never pick a bubble, and a bubble's tag shows only where no network and no tool tag is under the
pointer.

## Zone outlines

[T-131, T-139, T-310, T-800, T-984; `map/cityBoundaries.ts`, `map/boundaryGeometry.ts`,
`map/coarseOutlines.ts`] Each registered pack's footprint (its dissolved county boundary) has a thin
solid outline (0.7 px, 36% opacity) at regional zooms, fading between zoom 8.5 and 10.5. Every
shown zone has one from the start: `packs/outlines/<realm>.json` (pipeline/zone_outlines.py:
registered zones split by realm, simplified to 300 m, a coastal zone's with the sea off its coast,
zones.md "Sea off the coast"; `packs/outlines.json` kept as fallback and for world-map starts or
Country View) is fetched per shown realm as realms open, and a zone's own
boundary replaces its coarse outline when it loads for a view between zoom 5 and 10.5. A border two
zones share is drawn once, as a line of the first zone loaded, so every edge has the same weight
(`OutlineEdges`; the coarse file keeps shared runs identical in both zones). The focused zone keeps
a thin boundary at closer zooms (darker outside stroke at 36%, lighter inside at 14%), and draws
the borders it shares itself, so a neighbour's outline leaves those out. A subtle shade darkens the basemap outside its exact footprint (at every zoom, so the edge of the data always shows; T-2975),
enclaves included, with its sea (the coarse file's `water`) left clear like its land [T-1145]. These are demand areas, not municipal limits. They sit under labels and game
overlays, never take clicks, and survive basemap style changes. A change of focus swaps the shade
in one step, never through an empty frame [T-904]: the zone before stays clear for the moment the new
one's triangles take, and a zone focused before its footprint has arrived (a long pan straight onto it) has
the shade over the whole map, itself included, until it comes.

**How both shades are drawn** [T-5907; `map/shadeLayer.ts`, `map/shadeMesh.ts`]: one layer, `tw-shade`,
under the zone outlines, draws the outside shade and then the realms' shade. Each is a cover over the
whole world, left out wherever a stored clear shape is: the shapes mark the stencil, then the cover
shades each unmarked pixel once. Nothing computes the world minus the zones, so a bad triangle can only
be wrong inside its own shape. Only the shapes in use are kept as triangles. The outside shade's clear shapes are the focused zone's boundary and its
sea; the realms' are the outlines files' `shapes`, each clear once every realm in its key is shown. A
worker (`workers/shadeMesh.worker.ts`) turns them into triangles.

## Realms not shown

[T-975, T-1006; `map/realmOverlay.ts`, `game/realms.ts`; the rules in [zones.md](zones.md) "Realms"]
Everything outside the realms shown (those the game has built in, starts in or the player has shown)
is covered by one shade, a little darker than the outside shade and over it (11% of the outside shade's colour, 22.5% black in the dark theme: together about 18% and 50%), on land and water alike, under
labels and the network, taking no clicks. Its edge is the shown zones' coarse outline, the line the
zone outlines draw (up to 50 m past it at a hidden realm's border), never a coast; nothing of a hidden realm's zones is drawn. Each hidden realm has
one floating circle, 16 px across, filled and outlined like an unopened zone's dot (white, a 1 px medium grey outline, T-2391; in the dark theme toned down to a mid grey #8a857f with a near-black rim, T-1298), at its point (the centre of the zone nearest the
mean of its zones' centres, so on its land), moving with the map and leaving the screen with that
point, never pinned at the edge [T-1142] (hover: the realm's name over "Click the shaded area to show the cities there").
Circles that would overlap give way to the realm with more zones. A click on the circle, or a plain
click anywhere on the realm's land (inside one of its zone outlines, not the sea or dead space), with
the select tool and no Shift, shows the realm in one step: the shade opens over its zones, the circle
goes, and its zones draw and load for the view as any other. A drag does not; neither does a click
that selected something, a click with a track or another tool on, or one while linking stations.
With the select tool the land has a hover in the track tag's place when nothing of the network is
under the pointer: the realm's name over "Click to load" [T-1151]. A view coming to rest after a move,
0.4 s at zoom 10 or closer (`AUTO_SHOW_ZOOM`) with its centre on a hidden realm's land, shows that
realm as a click would; the view a page opens on does not (with no view in the address that is New
York, whatever the game).
Below zoom 2.5 (`CITY_MARKS_MIN_ZOOM`: the whole world) there are no circles, no hover, no click and no
overview city bubbles [T-1046, T-1048, T-1049]. Shade and circles are hidden behind the start menu,
and so are the city bubbles: the start menu's world map is blank. So is the map while a game opens
(`mapBlank` in `game/loading.ts`): no shade, circles, zone outlines, outside shade, loading grey, city bubbles or labels
over the basemap; they all arrive in one step, with no fade [T-1051]. A game is on the map once its
own network is [T-7914]: while trips calculate behind the card its bubbles are gray
([demand-runtime.md](demand-runtime.md#the-first-drawing)), an opened city's in the zoomed out view too. The card
and the held clock stay until the final [T-347], or go with a cached result of the game's own network once that network is in [T-2560].

## Globe

[T-033; `map/gl.ts` `Camera`, `PROJECT_GLSL`; `map/mapView.ts` `followProjection`] Settings > Map
offers **Flat** (the default) or **Globe**, remembered per browser with the other view settings.
Switching changes only the view: the game, demand and the save carry on untouched. Globe is
MapLibre's own "globe" projection: a globe out to zoom 11, blending into the flat map between zoom 11
and 12, and the flat map itself from 12 in, so building close in is exactly as on the flat map.

Everything the flat map draws is on the globe in its place: track and lines, stations, trains,
platform crowds and transfer bubbles, crossing marks, demand bubbles and their lines, the realm
shade (in triangles no longer than about 5.6 degrees so it bends with the sphere, with caps over
both poles), zone outlines, the real network, labels, airport badges, realm circles and loading bars.
Sizes on screen are the flat map's at the same zoom (a line's width, a dot, a bubble's radius).
What lies beyond the horizon is not drawn and takes no click or hover; a DOM mark whose place is
there is hidden (`hiddenOnGlobe` in `map/live.ts`; a mark placed through the overlay's projection,
which gives NaN there, goes through `placeAt` in `map/screenPlace.ts`, which hides it, T-1777). Clicks, hovers and the building tools work at
every zoom on the globe: picking projects with the globe's camera and narrows its candidates round
the pointer's own place (`pointerLocal` in `map/pointGrid.ts`).

The map, flat or globe, is always seen from straight above (MapLibre's `maxPitch` 0). A right-button
drag turns it, as does Ctrl with a left drag (MapLibre's own), while Settings > Map's "Rotate map with
right drag" is on (off by default); fingers and the keyboard never turn it. In the blueprint tool and the
bus tool the right button stays theirs (a pan; a step back or removal), so no drag turns the map while
either is on. Turning the switch off eases the map back to north. While the map is turned, a needle
pointing north shows beside the find button (hover "Turn map back to north"); a click eases the map
back to north and the needle goes [T-1907, T-2031; `followRotation` in `map/mapView.ts`,
`NorthButton` in `ui/DemandSelector.tsx`]. Everything drawn over the map follows the turn; names,
tags, faces and other DOM marks stay upright.
