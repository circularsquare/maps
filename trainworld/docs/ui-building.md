[Back to the spec](../SPEC.md) · Interface: [panels](ui-panels.md) · [windows](ui-windows.md) · [inspectors](ui-inspectors.md) ·
[the network on the map](ui-map.md) · [demand views](ui-demand-views.md) · **building**

# 8. Interface: building

The rules behind these tools (geometry, levels, stations, costs, edits) are in
[track-and-service.md](track-and-service.md); this file is how the player works them.

## The Build tab

[T-100; `ui/BuildTab.tsx`, `ui/Blueprint.tsx`; tools in `map/tools.ts`]

- **Tools**: draw track (key 1), station (2), delete (3), select (4, [below](#the-select-tool)), in a
  2 by 2 grid [T-1128], and under them Bus (U, [below](#drawing-a-bus-line)) [T-1514] and Ferry (O).
- **The Modes window** [T-4334, T-7981, T-8002; `game/modes.ts`, `game/modeFigures.ts`, `ui/ModesSheet.tsx`]:
  a gray plus after the track type icons in the [track bar](#the-track-and-station-bars) (the last button of the
  type pop-up on a phone) opens it. Three tables compare speed and capacity, cost and track limits for every mode,
  including unticked modes. Each table scrolls sideways with the names held in place. Shading ranks the distinct displayed values
  in each column from red (worst) to green (best), using the low end of a range and the flat part of upkeep.
  Speeds between stops include one dwell. Hourly capacity each way and running cost use ten cars or the longest
  train if shorter. Cabins use their minimum spacing for the hourly limit. Bus and ferry rows have no hourly limit.
  Bus on a busway uses BRT stops. A new BRT route includes
  the cost of the route and the lanes. Prices are before country factors, with a globe over columns that scale with
  local income. Maglev's running cost stays the same worldwide. Fares show the player's kind multipliers. Station prices use 200 m platforms or
  the longest if shorter. The speed table has a box for High speed, one for Tram, one for Monorail, one for Rubber-tired metro, one for Maglev, one for Cable car, one for Streets (Bus) and one
  for Water (Ferry), under the groups Trains, Own track, Streets and Water; train has none. All but Monorail, Rubber-tired metro, Maglev and Cable car are ticked by
  default, kept per browser in `saved.build.modes`. A mode's build controls are offered while its box is
  ticked or the game already has some of it (lines, track, stations or ports, blueprint included); such a box
  is ticked and locked. What the game has is counted when it opens, after a copied network is pasted in, after
  an undo or redo and when the window opens (`game/modesHeld.ts`), never after other edits. A mode that is off leaves the
  Build tab, its shortcut key (U, O), the Track, Station and Select bars (falling back to Regular track or
  Train station; with Train alone left, the station kind row hides), Station Auto detection, Settings' Line
  shapes and "Buses obey one-way streets", its Help rows, and the real tram stops' rings while placing
  stations. A control showing what is active or picked stays: a tool already on stays until left, and the
  Select bar keeps Tram or High speed while the pick holds that track. Its track type buttons show only with
  more than one to pick.
  The tools' options are on the map while the tool is on ([below](#the-track-and-station-bars)), so
  the tab holds the tools and the blueprint [T-2282]. There is no terrain
  switch here: Settings > Show > Terrain is the one ([ui-map.md](ui-map.md)) [T-1394, T-2282].
  The tool letters work from any tab and open the Build tab; the key of the tool already on does
  nothing. Each button shows its key. Three more letter keys work from any tab [T-670, `ACTION_KEYS` in
  `ui/toolKeys.ts`]: C presses Construct on the selection bar when shown, otherwise Construct blueprints [T-6172], N makes a new line and S starts or finishes editing the selected line's
  stops; none fires while a text field has focus or a question is open. Full key list: Keys and focus in
  [ui-panels.md](ui-panels.md#keys-and-focus). There is no button for plain selecting: clicking the active tool again,
  leaving it with Esc or the descriptor's cross returns to selecting. The trip tool (key T) is in
  [ui-inspectors.md](ui-inspectors.md).
- **The blueprint**, under the tools and taking the rest of the pane: the blueprint total, undo
  and redo, and "Construct blueprints", which builds every blueprint that is not disabled
  ([below](#the-select-tool)). The total is red when it is more than the cash on hand [T-527]. It includes the new
  train cars that constructing starts, after spare cars.
  Under the total and its upkeep line, above Construct, is the **Cost breakdown** [T-2269], collapsed
  by default (it opens and closes with its heading, 13 px and semibold over rows of 12 px with the
  parts' names in medium weight, T-2339; past the pane's height the breakdown scrolls within it).
  Open, it lists the blueprint by **part**: track joined by
  blueprint track, biggest price first, each a heading row named by the first
  and last stations met walking it from an end ("Alpha St to Charlie Sq"; one station's name; "Track"
  with none). A part is that one line until its chevron opens it [T-2339]; each part opens and
  folds on its own, all folded at first, and stays open across edits while the breakdown is open. A
  part with more than one row has the chevron, and open it shows its rows in track order: each blueprint
  station ("Alpha St", its upgrades and passages in its price) and each **stretch**, the track
  between two stations, junctions or track ends, named by its ends ("Alpha St to Bravo Av",
  "Alpha St to a junction", "Bravo Av to a track end", "Bravo Av to built track"; an end within
  250 m of a station takes the station's name, since track drawn from a station starts at its
  platform's end), with its length and price (its flat crossings in it); then one "2 junctions"
  row for the part's junction switches and flyovers. Quad track's twin rows (the same
  names, ends within 80 m) are one row. A blueprint station on built track only is a part of its
  own. Prices come from the track model piece by piece (`blueprint_piece_costs`, kind, two ids,
  US$M and whether the quote counts it; `game/blueprintStretches.ts` groups them); the parts' counted
  prices plus the rows below add to the total. Each heading, station and stretch row has a checkbox:
  unticking switches its pieces off (the part's checkbox, every piece of the part; one undoable
  edit), which is the Select tool's Disable, so the pieces are drawn grey, left out of the total
  and of Construct, and saved switched off [T-333]; a row all switched off is grey and shows its
  full price, a row partly off shows what is still counted. Hovers: "Disable this stretch" /
  "Enable this stretch" (and "this station", "all joined track" on a heading), a stretch's level
  ("Viaduct (+1)", "Levels −1 to +1") and its flat crossings, a heading's stations and length.
  The pointer over a row highlights its track on the map with the selection's ink band (a station,
  the track at it; `bpHover`); a click on a row moves the camera to fit it (`locateNodes`). After
  the parts come the trains, bus routes, buses, ports, boats and ferry routes as kind rows, then a
  collapsed **By kind**, the whole quote by kind as below. The pieces are asked of the clock worker
  only while the breakdown is open. By kind shows track
  by priced level, single, double or high-speed, land or water and ramps (charged at the dearer end), stations,
  junction switches, flyovers and flat crossings, with lengths, counts and prices from the track
  model. Each row reads one line, "3.7 km viaduct (+2)" and its price, and its hover is the price worked out, one item a line: "Base cost $90M per km", then "Length × 3.7 km", "Viaduct × 1.3", "Over water × 2", "Hills × 1.25", "Single track × 0.6" or "High-speed track × 1.5" for each factor that is not 1, and "= $430M" [T-1839]. Track rows are split by level, track type, water and terrain class (the ground field of each `blueprint_quote` row; ramps are not told apart, being charged at the dearer end; there is no separate terrain row); stations, junctions, flyovers, crossings, cars, buses, passages and upgrades keep their own rows with the same kind of hover, and the roads crossed at ground level are one "Road crossings" row, "12 road crossings" (hover "Base cost $10M per road crossing", "Road crossings × 12", "= $72M") [T-1929, T-2017]. The fleet quote previews the constructed service, so lines started together include their
  resulting delays, without changing the game. Panels ask the clock worker for the total or the
  Construct price of a line, station, port, piece or move only while showing it, 250 ms after the last
  edit (`game/quotes.ts`, T-1171). The worker quotes using the ground already loaded. While roads,
  terrain or water masks are loading, the total and Construct prices show an estimate such as
  "~$1.2B". Panels ask again when the price changes or loading finishes. The blueprint total and
  each Construct button's price keep their last figure until their own next one comes, while a game loads
  and after an edit; a click is charged the price worked out then [T-7616]. Only Construct waits for the
  ground (T-6351).
- **Undo**: Ctrl+Z; redo Ctrl+Y or Ctrl+Shift+Z. What undo covers: [track-and-service.md](track-and-service.md)
  6.4.
- **Esc** undoes one thing at a time: a question waiting is answered Keep, a drag goes back, a
  half-drawn route is dropped (the tool stays on) with any ghost or real route still being worked
  out for it [T-1039], then the tool is left for selecting, then the selection clears. Leaving the
  track tool any other way (another tool, a game loaded) drops the route too.
- A refused edit's reason and what an edit did ("Blueprint added: ...") show at the map's bottom
  left, under the mode's descriptor ([ui-panels.md](ui-panels.md) "The dock"). The build tools (track, station, delete, select)
  show no instructions there (Anita, T-1159); stop editing and the trip tool keep their one-line hints.

## The track and station bars

[T-2282; `ui/ToolBar.tsx`; design notes/T-2267.md] The track and station tools' options are in a bar
on the map while the tool is on, in the selection bar's box and place: top centre, lower on narrower
maps as the selection bar goes (`.blueprint-bar` rules), and on a phone the map's bottom edge. Only one
of the three bars shows at a time; the other modes have none. The track and station bars have a 2 px top
edge in their mode's colour (`CLICK_MODE_COLOURS`, as the aura's) [T-2446]. Their text is 12 px, as
the map's other controls', and the level buttons' numbers 15 px (also in the phone's pop-up) [T-2522, T-2600].

- **The track bar**, two rows. First "Level" (muted), the seven level buttons (eleven, or with Any level the level
  between "Down a level" and "Up a level" arrows, a step past -30 or +30 refused with a knock, by Settings' Track
  levels [T-3691, T-4711]), the size they had in
  the Build tab, tinted in their Level colours, the chosen one solid with a dark outline, a light one
  in the dark theme [T-478, T-692]; hover "Ground level (Shift+4)" and so on, then "0.5x cost, $37.5M
  per km", that level's multiplier and price as the price gives them [T-2271], then "0.7x upkeep",
  that level's upkeep for the picked track type as a multiple of a viaduct's, the level whose cost is
  1.0x too: 0.7x on the ground, 1.0x on a viaduct, 2.0x in cut and cover, 2.6x bored, times 1.5 on
  high-speed track to two decimals as the cost (`upkeepMult`, T-2676, Anita 2026-11-06: "relative
  multiples are probably just easier to understand"; T-2006 had dollars a km a day) (the three lines
  are `levelTip` in `ui/trackPrice.ts`; the price's chip hover in the track bar ends with the same
  upkeep line). The Money tab's Upkeep hover gives a viaduct's dollars a km a day and the other levels
  as these multiples (`upkeepLines`); the blueprint's and the track inspector's upkeep hovers list only what
  applies to their track (`trackUpkeepLines` in `ui/trackPrice.ts`, T-7972): each kind's own dollars a km a day
  per level, then the track count's multiple where it isn't 1, and on the blueprint total the station prices. The track inspector's adds how the lines share it,
  and what their trains pay per km, where a line runs on the track (`lineUpkeepLines`).
  Totals stay in dollars. Shift+1 to Shift+7 pick the drawing level (+3 to -3; the outer levels
  -5, -4, +4 and +5 have no key, T-3691) from
  any tab, by key code, 4 being 0 [T-1701, T-1834], and Shift+= / Shift+- raise or lower it by 1 within Settings' Track levels [T-5279], except that while the selection bar shows a blueprint pick
  with its level buttons they put the pick at that level, as the buttons do, and leave the drawing level alone [T-2285]; every segment's open-ground end takes the level
  picked (`Tools.freeLevel`). Then the price: the picked
  level's price per km and multiplier, "$99M per km (1.1x cost)" (with High speed picked,
  high-speed track's: 1.5x, so 0.75x at ground), the multiplier on the track tool's tag colours:
  light yellow at 1x [T-2271], yellow growing above it, light green growing below it to 0.5 strong
  at 0.5x [T-2744] (`costTint` in
  `map/trackTagRows.ts`); its hover names the level [T-1159] (with ", high-speed track" after it)
  and gives the same upkeep line as the level buttons [T-2006].
  The **track reach** eyedropper in Advanced [T-7205] ends the current drawing and paints track by shortest distance from the nearest
  track point. Click or tap track to pin or move the point. Hover after pinning to see the distance.
  Click or tap off track, press Esc, use the cross or press the eyedropper again to resume placement.
  While colors show, the tool note has a color bar, labeled below at 0, 2, 50 and 3,000 km (0, 1, 30 and 1,864 mi)
  [T-7480, T-7562], and a marker at the pointer's distance, black, or white in dark mode; the scale is fixed (`map/reachColour.ts`, also the shader's), and farther track keeps the last color.
  Reach hides the ordinary track hover tag. While reach colors are shown, no Track display button is lit.
  Leaving restores the saved choice. Where rail strokes overlap, the nearest center wins.
  The search follows one-way track and joins, including
  blueprints, and turns back, shunts and makes stub turns wherever a train with a stop there could, by the router's own steps.
  Unreachable track is grey. The ramp runs linearly from pink at
  zero to yellow at 300 m, then logarithmically through orange at 1 km, red at 3 km, dark red at 10 km, purple at 30 km and blue
  at 100 km, green at 600 km and pale green at 1,500 km to pale yellow green from 3,000 km. The palest colors, at both
  ends, get a rim in the plain track color.
  The second row: coloured mode icons (`ModeIcons` over `trackTypeIcons()`) for **Regular**, **High speed**, **Tram** or **Busway** track [T-255, T-817, T-2926, T-3378, T-7067: Busway hides the snaps but beside, the count buttons and the ramp switch, and gives the snaps and count back when another type is picked; on a phone the type button shows the picked type's icon in its colour and opens the icon group above the bar], then three icon buttons, **Single track** (one line), **Double track** (two lines)
  and More, named with its count: **4 tracks** until the Advanced row's **Tracks** picks another, 3 to 16; its icon is that
  number above up to four lines, and it is on for any count above 2 [T-2931, T-3093, T-3950, T-3968, T-5047]. Price and upkeep scale with track count
  (`tracksShare`). Single is 0.6x double and each additional track adds 0.4x, so four tracks cost 1.8x. Single goes with every type except Busway and Cable car [T-3352]
  (0.6x of the type's price); More can be high speed [T-3126];
  while Monorail is offered (the Modes window above), **Monorail** stands after Tram, with no real-network snap, and no level below its
  lowest (ground) is offered for it, here or for a pick holding it in the selection bar, which offers it no
  retype: picking it raises a lower drawing level, and the next type puts that level back [T-7979]; picking single clears More. While Rubber-tired metro is offered, **Rubber-tired metro** stands after Monorail, with no
  real-network snap, at every level. **Maglev** follows it with the same level and snap choices.
  **Cable car** starts at +3 and goes down to +1. It keeps automatic ramps and has no real-network snap.
  Its two tracks run one each way, 4 m apart, with a fixed design speed of 21.6 km/h. The next type restores the drawing level.
  More of tram is off-street tram track, so
  picking it turns Snap to streets off, and turning that on picks Double again. A browser remembers the
  count picked and More's count (`build.tracks`, `build.more`).
  Then the **snap switch** ("Snap to real world network") [T-727]:
  while it is on and the track tool is in hand, the real network is drawn at full strength
  ([ui-map.md](ui-map.md) "Real network"); what it does to drawing is [below](#snapping-to-the-real-network);
  with Tram picked it is tram track's own switch, off by default, and excludes Snap to streets [T-3069];
  the **roads switch** (hover "Snap to roads", then "Hold Ctrl to draw manually"; rail only, off by default; excludes
  the other two snaps) [T-3129]: [track-and-service.md](track-and-service.md) "Snap to roads", with Tram in its
  place **Snap to streets** (on by default) [T-2927];
  and the **beside switch** (two curving tracks; hover "Snap beside track", then "Hover over the blue
  region to draw track parallel to another track" [T-1811]), off by default [T-1685, T-1756]: what it
  does is under [Drawing track](#drawing-track). The snap switches' icons are one family [T-3069]: the same
  magnet at the top left over what each snaps to, a line for the real network, a road for roads, a street
  turning a corner for streets, two tracks for beside. In the bar's top right corner, on a phone too, a
  gear opens **Advanced** [T-3169, T-6368, T-7875] under the bar's rows. Busway has only **keep placing**
  and **track reach** there. Closing Advanced leaves the settings in effect. The browser remembers whether it is open
  (`build.advanced`), closed at first. **Target max speed** (hover "Attempt to draw
  track straight enough to reach this speed."), a stepper through 20, 40, 60, 80, 100, 120, 140, 160,
  200, 250 and 320 km/h, then every 100 (400, 500 ...), whose value can be clicked and typed in the
  shown unit, any speed from 20 km/h up (T-8009, T-8048; a step from a typed speed goes to the next step
  past it; a stepped speed shows to the nearest 5, a typed one as typed) [T-3121], 160 by default, its
  box fitting "1000 km/h";
  higher lays the curves of newly drawn track wider and lower
  tighter, [track-and-service.md](track-and-service.md) 6.1 [T-817, T-1127, T-3121]; picking High speed sets it to 320 and Maglev to 600
  (it can still be stepped down) and picking Regular again puts back the speed from before [T-817].
  Then **Flyover speed** (hover "Attempt to build new flyovers with curves wide enough to
  reach this speed. Faster flyovers take more room."), the same stepper stopping at 320, 80 km/h by default
  (`build.fly`): the speed an automatic flyover's crossing leg is laid out for where it has the room,
  never over the target max speed ([track-and-service.md](track-and-service.md) 6.1 "Flyovers") [T-3169].
  The second row of Advanced starts with the **ramp switch** (track humping over a line seen side on; hover
  "Try to ramp over track you cross at the same level and build new junctions as flyovers"; on by
  default) [T-1615, T-3092, [track-and-service.md](track-and-service.md) 6.1 "Ramping over track",
  "Flyovers"], then the **keep placing** switch and **track reach** eyedropper.
  Then **Tracks**. Step the count or click the number to type it (1 to 16). 1 and 2 pick Single and Double track, 3 and up
  More with that count, which one stroke lays as one piece [T-3968, T-4776]. Beside the stepper sits the **Track directions**
  arrow picker (`WayPicker`, `TrackApi::set_route_ways`, `buildWays`, not saved) [T-6080]: one arrow per track from left to right looking the
  way you draw (red forward, blue back, grey two-way). Untouched arrows are pale and show automatic directions (the running side's default,
  two-way on single track, or the preview's effective ways); right-click flips a one-way arrow, Shift-click toggles one-way/two-way,
  Alt-click (Option-click on Mac) returns a touched arrow to automatic, and changing the track count resets them. Touched arrows lay player-set tracks
  (`TrackRec::set` on 2+, stored `way` on single); untouched arrows lay automatic tracks, and price follows the arrows. The count buttons are Single, Double and
  More (named with the count last picked, **6 tracks** say), each setting its count from any other; More lights for 3 to 16
  and shows the count, which the stepper sets [T-5033, T-5047]. Then **Track spacing** (hover "Space between parallel tracks."),
  a stepper through 4, 5, 6, 8, 10, 12, 16 and 20 m (any value from 4 to 20 m typed in the shown unit),
  4 m by default (`build.spacing`, `TrackApi::set_track_spacing`, stored per track in `TrackRec::off`) [T-4865]. The Tracks
  row is as tall as its arrows need and its stepper stays put as the count changes.
  There is no crossover tool. The game lays the crossovers lines need (R33) unless Auto-build crossovers is off; the player draws any other crossing track [T-733, T-1688,
  [track-and-service.md](track-and-service.md) 6.1]. Everything the player reads says level for the
  track's steps, never elevation ("Level", "Level +1", "Levels go from −30 to +30."; "ground
  level" is one of them) [T-2226, reversing T-526].
- **The station bar**, one row: first what the tool places [T-3999], icon buttons with their names as hovers,
  **Train station** (the default), **Tram stop**, **Monorail station** (while Monorail is offered), **Rubber-tired metro station** (likewise), **Maglev station** (40 to 320 m, initially 200 m), **Cable car station**, **Bus station** and **Port**, remembered per browser (`build.stationKind`);
  on a phone one button showing the picked kind, which opens them above the bar. A cable station always has two 20 m side platforms.
  The length, template and count controls are hidden for it, including on Auto over a cable.
  Other kinds have **Station length** (the label left out on a phone) and its stepper, then the four template buttons **Side platforms**,
  **Island platform**, **Single platform** and **Side platforms on outer tracks** (T-3963, T-3979, T-5166, T-6316, track-and-service.md "Station templates"; `build.template`; hovering
  **Island platform** between two tracks, joined in a Y or separate, of the same family and level auto-snaps a tapering
  wedge across both when the clear platform width is 4 m and over, up to 30 m, and the platforms face each other for at
  least two thirds of the shortest platform (a single track looks on the pointer's side first, then the other), and placing a **Side**, **Outer** or **Single** station facing an
  existing side-platform station within that rule auto-joins them into an island platform with the hover tag *"Joins {name} as an island platform"*), and
  with Side platforms, Island platform or Side platforms on outer tracks picked, once the game has a piece of 3 or more tracks, a count you can step or click to type
  (**2 platforms** to 16, hover "Platforms the station covers", or **3 tracks** to 16 under Outer with no count tooltip, picking Outer at 2 setting it to 4; `build.stationTracks`, T-4774, T-6316; picking 3 or more tracks in the
  track bar sets it to that count until you change the station count by stepping or typing, T-5160); under **Single platform** (once shown) it stays in place, greyed [T-5251]. They apply
  to a train station or tram stop (and stay active under **Auto** [T-5251]); under Bus station or Port they stay in place, greyed [T-5033]. Each
  kind places only its own: a train station snaps to train track only (never tram track), a tram stop to tram track only,
  and on open ground a train station brings regular or high-speed track (the track bar's high speed) and a tram stop tram
  track, whatever type the track tool has picked [T-4010]. Each kind on track and Auto each keep their own length (tram
  2 cars to start, up to 4; train 10 cars to start, up to 20; Auto starts at the train length and steps across every kind's
  full range, 1 to 20 cars [T-8164]); the bar shows the length of the pick, and on Auto each placed station uses Auto's length
  held to the nearest length its kind allows.
- The level, the ramp switch, the track type, both target speeds, the Advanced row, the keep placing switch, the
  snap and beside switches and the platform lengths (each kind's and Auto's `autoPlatform`) are remembered per browser (localStorage with the other panel settings,
  not in the save) [T-468]; keep placing is on by default [T-942]. A browser with nothing remembered
  starts at +1, the first visit's level (ground track bridges water and ramps over other track, which
  brings refusals a new player has no reason to expect) [T-1822].
- **On a phone** (at most 600 px wide and at least 560 px tall) the bar is two rows of 36 px buttons on
  the map's bottom edge, 10 px in, that fit 320 px: the chosen
  level as one button in its colour, the track type as its icon, the track counts, the target max speed as a button
  showing "160" and Advanced's gear at the right end; then the snaps alone.
  A tap on the level, type or speed button opens its choices above the bar (the selection bar's pattern, T-1263),
  and a pick of a level or type closes them. Advanced opens inside the bar, one setting a line with the switches together [T-6368]. The price is not shown there. The tool notes sit right above the bar and
  give way while a choice is open.

## Click modes: the aura and the descriptor

[T-2284; `MapToolBar` in `ui/ToolBar.tsx`, `ui/ToolNotes.tsx`, `CLICK_MODE_COLOURS` in
`game/palette.ts`; design notes/T-2267.md 3.7] Each click mode but plain selecting has its own
colour: track by type from `MODE_ICON_COLOURS` (rail `#3a66ac`, high speed `#44519d`, tram `#469bcb`; `TRACK_TYPE_COLOURS`, T-3693, T-4207), station `#8d71b1`, delete `#d63f73`, select tool `#9c7b31`, bus `#a09e2d`,
ferry `#16716f`, line stops the edited line's own colour (kept legible on the shade, `legibleOn`; `#d777ed`
while no line is picked yet), trip explorer `#268769`, station building `#a15b7b`, passage
`#b0866a`, the same in both shades (chosen 11 or more CIEDE2000 from every colour the game draws).

- **The aura**: the mode's colour round the inside of the map, full at the edge and fading to nothing
  8 px in, still, taking no pointer events; none while plain selecting, so an aura means a click does
  something other than open an inspector. Nothing at the map's edges sits within it: the tool notes,
  the attribution and the phone bars are 10 px in, the other map controls were already.
- **The descriptor** is the first line of the tool notes: a 10 px square in the mode's colour, then
  what the player is doing: "Placing track", "Placing stations", "Deleting", "Selecting track and
  stations", "Exploring a trip" (its hint under it), "New passage from Bedford Av", each with a cross
  after it to leave the mode (hover "Stop (Esc)", for a phone, which has no Esc). The bus, ferry,
  stop editing and station building tools' rows are their descriptors, the square before their words
  ("New bus line: 3 points" with Cancel and Make line, and so on). Esc places a new bus or ferry line of
  two points or more, as it ends a chain of track; on an edit of a built one it drops the edit (T-2924).
- **Track type and count** [T-3693, T-3714; `game/buildMode.ts`, `trackCountIcon` in
  `map/trackTagRows.ts`]: the track tool's aura and square take the track type's colour, and
  its placing tag starts the elevation row with the count buttons' icon (1, 2 or 4 strokes) in that colour. The
  hover tag over track or a rail line on it puts the same icon, in the type's colour, before the level
  chip on its row (no extra row, no words); 4 strokes where another slot of the edge's bundle is double
  track (`TrackApi.edge_bundles`, T-3949). Nothing on the map changes with the type or count (Anita 2026-11-18: no halos or rings round the
  ghost or a selected or hovered line or track, no mark by the pointer).

## Building by touch

[T-1260; `map/touch.ts`, `Tools.tap` in `map/tools.ts`, `ui/TouchBar.tsx`; design notes in
DECISIONS.md] A finger has no hover, so on a touch screen a tap with a build tool shows what a click
there would do, and a second tap on the same spot (within 24 px) or the control bar's confirm does it.
The mouse keeps the click flow below unchanged; whichever was pressed last on the page decides (a
mouse moving again takes it back). A press a handle acted on (a tap, drag or hold) is never also a tap on
the map: the handle calls `suppressTap` and the map's click asks `consumeHandledTap` [T-7528].

- **While selecting**, drag a white square on a selected track end, junction or blueprint
  station end to move it. Lift to place it or touch with a second finger to cancel. Drag
  elsewhere to pan. The track tool keeps finger presses for drawing [T-6331].
- **Track**: the first tap is the start, set at once as a click sets it. The next tap is the end:
  the ghost, its curve labels and the tag show, nothing is placed. Another tap elsewhere moves the
  end there, and the end can be dragged by its handle (a 44 px ring round the point); a tap on the
  end or the handle, or confirm, places the segment, and with keep placing the next starts at its
  end. A tap on the start with no end waiting ends the run, as a click on it does.
- **Track directions**: tap a track in the station panel's platform picture, the track picture in the selection
  bar or the arrows in the track tool's Advanced settings. Each track has its own row.
  Tap to flip a one-way track, change
  between one-way and two-way, or restore automatic direction where available. In the selection bar,
  tap a row's arrow to pick that track alone or tap the picked track's arrow to pick the whole place.
- **Stations**: on track, a tap shows the platform ghost and its tag, a second tap or confirm
  places it. On open ground the first tap is the platform's end and the next places it toward that tap; a bus station
  or a port is placed by one tap (T-3999). After
  it is placed no ghost shows there until the finger moves or taps elsewhere [T-1756].
- **Delete**: a tap shows what would go (drawn red, its name in the tag); confirm or a second tap
  removes it (built things still ask), cancel drops it.
- **Line stops** are toggled by a tap at once, as clicks are; the hints say "tap" and leave out Enter.
- **The control bar** sits beside the point being placed, 44 px from it so the finger does not
  cover it, kept 8 px inside the map: past a waiting end on the side away from the start (the
  ghost lies between), and at a run's new start behind it, where the last segment came from, since
  the next tap is usually ahead. The tag sits beyond the bar. Its buttons, 44 px square with hovers:
  confirm (a green tick, greyed while the ghost is refused), take back (yellow; with a segment being
  drawn it drops the start and the waiting end both, so the next taps are a new start and end and
  the tool stays on [T-1703]; with none in progress it takes back the last segment as Backspace
  does) and stop (a red cross; the run ends and its track stays, or the placement is dropped; the
  tool stays on). The level and track type are the track bar's [T-1706, T-2282].
- **Bus points** drag with a finger and are deleted by holding one (Drawing a bus line, T-1517).
- **Station building** handles drag with a finger and a held corner is deleted, as bus points (ui-inspectors.md
  "Station buildings", T-4341).
- **Pinch and pan** work as always; a pan or pinch never places or moves a point. A tap that stops
  a fling is no tap (MapLibre's own rule).
- **Select tool**: a one-finger drag pans; a tap adds the piece under it to the pick or takes it
  out (Shift+click's rule, since a finger has no Shift); a press held 450 ms without moving more than
  8 px then dragged draws a box that adds to the pick. Lifting the hold without dragging counts as
  Shift+click. A press on the pick drags it, as with the
  mouse.

## Drawing track

[T-023, T-085, T-092, T-244, T-311, T-322, T-418, T-422, T-442]

Track is drawn through points, double and quad alike [T-418, T-422, T-423]. The geometry is in [track-and-service.md](track-and-service.md) 6.1.

- **Drawing cable** [T-8219]. Carry on from a loose end or the last station on its piece within 20 m of it.
  If both ends qualify, use the nearer one. Elsewhere start or end a separate cable at the pointer, including on
  a waypoint. Snap to the middle of a station from within half a platform length or 12 px. Prefer the station
  to a loose end only when the two are within 20 m of each other. Otherwise use the nearer point.
  Keep the picked level if it clears the cable you hit and every cable within 20 m by at least one level. Otherwise try one level up,
  one down, two up and so on within the bar's range. If none clears, the usual crossing check applies at the picked level.
  Only that point changes level. The bar stays put and the preview shows the ramp.
- **Joining track** [T-7341]. The track tool snaps to pieces and ends in its join group. Train and tram
  track can join each other. Drawing either over a busway crosses it, and a busway snaps only to another
  busway. The station tool matches the station's track family. Drawing beside track can follow any kind.
  The browser remembers one track type in `build.type`. The bar gets its choices from `TRACK_TYPES` in
  `game/trackKinds.ts`; the station tool's come from `STATION_KINDS` in `game/modes.ts`. The simulation supplies the kinds, prices and join groups in `game/trackSpecs.ts`
  (`agent_cargo.py test write_track_specs --ignored`). Previews and edits send the same `track` number.
- **Drawing beside track** [T-1685, T-1721]: with the beside switch on and the track tool in hand, a
  faint blue band 40 px either side of all track, blueprint or built, marks where drawing snaps beside
  it (zoomed in on wide track, the snap also takes a pointer within 40 px of the outer track, past
  the band). A start clicked in the band on open ground (further than the 8 px that joins track) goes on
  the line one Track spacing from the outermost track on that side (track-and-service.md
  "A route beside track"), on the click's side. From any start (that one, a
  track end, the end of the last segment), while the pointer is on open ground in the band, the
  segment ends on the line beside the pointer and runs along it, curves concentric with the
  track's: a start on the line runs along it all the way; any other start comes in, turning onto
  the line (a curve under the usual rules) somewhere past where it has gone along the track as far
  as the start is from it. The line is on the start's side, so the segment never crosses the track
  it follows [T-1895]: a chain keeps to its side when the pointer strays across. Only a first
  click's start near the line moves across with the pointer. Leaving the band, or onto track or a
  node, gives the plain segment. The segment is ordinary track: the same checks refuse it, it ramps
  over what it crosses by itself (the track's own ramps are not copied), joins nothing at its end
  and adds no crossovers.
- **The point by the pointer** [T-1721]: a red dot where a click branches off a piece of track, a
  yellow dot where it joins at a node (a track end, a junction, a station), a blue ring where the
  segment will end beside track. The red and yellow dots are 19 px across, the blue ring 30 px [T-3163, T-3204]. The pointer picks the nearest visible track at either end of a stroke, including a single beside other tracks and a piece as wide as the one being drawn. Where tracks appear as one, the map sends no pick unless separate arrow targets show which track the click takes [T-3956, T-6482]. Carrying on from a wider loose end with fewer tracks and no pick lays the new stretch at the wider count and narrows at its far end [R105]. At a node where a track ends connected to nothing (an added track's loose end, `ClockEdge.loose`), the track end nearest the pointer as drawn picks: a loose one takes the dot, the tag "Draw from here to connect this track" before the first click, and the route connects to it alone; the ghost's end meets it [T-4067]. When drawing several tracks, a pointer between adjacent tracks of one piece also names the neighbour as a tie-breaker. Adjacent picked tracks lay the route on their own line (shifted off the node's centre line, `TrackRec::off`), with no ghost offset or taper; the ghost draws the laid pieces from the same plan (parted singles where the picked tracks are not side by side, or the tracks on their shifted line), with a yellow dot on each picked track [T-4674, T-4994, T-5091].
- **Which track single track joins** [T-3137, T-5121]: the single joins the picked track when branching off and merging onto. Multi-track pieces are picked across their
  whole drawn width (outer track offset plus half a track's width, never under the usual 8 px) [T-3162, T-5121]. A bundle's loose end is picked the same way: the pointer over one track within a node radius of the end carries on that track (the node, with that track's join), zoomed out the nearest arrow target [T-3190, T-3956]. A single with a picked track links only to that track (`Join::Link`) and leaves tangent to that track's line [T-5121]. New tracks ease onto the rails they meet using the smooth ramp in [R89](track-rules.md), with 80 m ramps that stretch proportionally for jumps over 6 m. Overlapping bundle ramps shrink proportionally to fit. Singles and bundles narrower than both ends blend two off-centre ends over the whole piece [T-6233, T-6422]. Older double track whose tracks connect only to single track there (double branching off single track, or meeting a single with no join) narrows to the single's centre line over 40 m at that end, built (from the sim's track rows, T-3955) and as the ghost (`ghostStrokes`) [T-3171]; the sim treats the junction as before: no join, no flat badge, the single trunk both ways. The dot sits on that track (as far
  off the centre line as the tracks are drawn), and the route's start and end send that track's identity `(piece, slot, s[, slot2])` as
  `RouteAsk.pick` (`TrackApi::set_route_pick`) with each preview and the click [T-5172]. Where the tracks appear as one without arrow targets, the dot stays
  on the centre line. Carrying on from a wider loose end with fewer tracks, the ghost shows the wider count
  running the whole stretch and narrowing over the last 80 m at the open-ground end. Elsewhere a single can join the track beside the route (track-and-service.md
  "Single track meeting double track"). The ghost's ends are drawn on the joined tracks as built track's
  are, with
  chevrons where every piece it lays would run one way, and the flat badge only where a move through the
  junction would cross. The real-network snap's ghost and a placed segment's stand-in stay on the centre
  line. At a multi-track end, each track single track may join there gets a yellow bubble with its direction
  arrow (green or red once the track drawn runs one way: the same way or the other), on its drawn track end and
  moved along the end only as far as keeps 20 px between neighbours; drawing from a track of the same bundle, only
  the tracks beside it get one, and the pointer anywhere across the end takes the nearest [T-5185, T-5231].

- **Clicks**: the first click is the start, the second places a segment ending at it at once (one
  undo step), the track passing through the click, at the level selected. A click with Shift held
  places the segment and starts the next one at its end; without Shift the tool is ready for a new
  start. The **keep placing** button in Advanced does the
  same for every click until it is switched off; it is on by default, and each press of Caps Lock
  (outside an input, textarea, select, or editable field) or click on the button flips it, whatever
  the lock's own light shows, announcing the new state via `say()`. While the track tool is active
  and keep placing is off, a muted indicator chip under the track bar shows `"Keep placing is off
  (Caps Lock)"` (omitting the key on touch devices) [T-445, T-942, T-5513]. A
  segment that joins track (a loose end or other node, or the middle of a piece of track or
  blueprint) ends the run whatever keep placing says; Shift held on that click still carries on from
  the join [T-1811]. A double click, Escape, Enter or a right click on the map (T-3441; not after a right drag, nor by touch) ends the run (the first click of
  the double places the last segment); the button stays on. A click on the start (within 6 px, or
  on its node) does the same at any later time: it ends the run, or drops a start that has no
  segment yet [T-707]; a segment never ends where it starts, so no loop is lost. To carry on later, click the loose end
  (on quad, either pair's). Backspace while chaining undoes the last segment and draws on from its
  start; if that segment is refused meanwhile, nothing is undone and the run draws on from there all the same. Any other
  undo or redo while drawing (Ctrl+Z, the blueprint panel's buttons) ends the run [T-4311]. A segment may turn
  up to 350 degrees, so a loop or hairpin is one click [T-442]. A click whose segment cannot be
  built (a curve too tight for the track kind, a click straight behind the start, water, too little room for a
  ramp) is refused by the edit, its reason at the bottom left; the ghost was red already. No click
  waits for the segment before it to be answered: a refused segment takes the segments clicked on from it with it,
  and the run draws on from its start [T-4214]. A
  free-drawn segment reaches 500 km at most, straight line between its ends: past that no ghost is
  drawn, the tag says so and a click is refused, so a run left open in one city never lays track to
  the next one the player pans to (real routes, T-727, are not capped) [T-1020]. While
  placing, the circle the segment's curve lies on is drawn faint grey (red when refused)
  [`map/curveCircle.ts`]; none for a straight segment, or for a circle so wide it would look straight [T-8009]. A dotted line as faint as the circle runs on 120
  px from the segment's end the way it arrives there, where a straight drawn on from that end would
  go; a straight segment has one too [T-1895], except one from a start on open ground, whose
  line on would only continue it [T-2008]. A click beyond the 1,796 m circle gets that
  circle's curve then a straight to the click [T-471].
- **Tangent on a node drag** [T-2765; `drawTangent` in `map/curveCircle.ts`]: dragging a track end with no other track
  at it draws the same dotted line on from the end as the track tool does; none for a junction or a platform end.
- **What a click joins** [T-1895]: within 12 px of a node (a track end, a junction, a station) a
  click joins at it; within 8 px of a piece of track it branches off it (the station tool reaches
  15 px for track); further out it is open ground.
- **From a station** [T-1155]: a click on a through station, its node or its platform, starts
  the track 5 m past the platform's end on the side the pointer is, as a junction there
  (stations take no junction; [track-and-service.md](track-and-service.md) 6.1); a segment ending
  on a station joins the same way. Before the click the ghost starts there, with the start
  square and its junction mark. A station at the end of its track is extended.
- **Curve labels**: while drawing, the start shows as a square and the curve its speed limit, on
  the speed colour at half strength, no radius [T-417, T-530] (one label for a curve split
  into several corners); the same labels show while a selected blueprint stretch is reshaped or a
  node dragged (`placeCurveLabels`, `map/trackTagRows.ts`). They show only for curves on screen and never
  over one another (64 by 22 px), at most 300, so a long snapped route zoomed out keeps a few
  [T-727d]; where two would overlap the slower shows (`slowestFirst`, T-4349). A curve's label is
  the limit at its middle, a ramp's there if that is lower; while drawing and reshaping, a
  stretch where a ramp is the lowest limit gets its own label, and a ramp under a tighter curve
  none [T-3027, T-4349]. A flyover the route makes adds one label at its crossing leg's slowest
  curve, beside that leg, so the map shows both sides' speeds [T-3168].
- **Loose ends** [T-416, T-1485, T-1522, T-1534; `map/endMarkers.ts`]: while the track or station tool is on, a
  small hollow ring in the accent colour marks each loose end (a node with one piece of track and
  no station) within 160 px of the pointer, and only where the track is visibly drawn: built track
  and active blueprints, not a switched-off blueprint, and not a piece under 4 px long on screen at
  the current zoom (a screen with no hovering pointer shows them all). None show while the pointer is off
  the map, which includes over the view tabs or any other control laid on it. A track click on one starts or continues the route from it; with the
  station tool a spot whose platform would reach one, or up to 30 m past it (E14), puts the station at the line's end, its platform running
  back along the track through the joints of a drawn route as a platform on a piece does [T-860, T-1870].
  The markers take no presses, and show from zoom 9. The track tool also shows
  squares at every draggable blueprint point ([below](#reshaping-blueprint)); a blueprint loose end
  has its square in the accent colour in place of the ring, which stays for built loose ends [T-1811].
- **The tag by the cursor** [T-411, T-526] has two lines: the segment's length, average cost
  multiplier and price ("1.5 km, cost 1.33x, $12.8M"), then the elevations the segment passes
  and its lowest speed limit with the track tag's icons and colours ("↕ 0 +2  » 67 km/h": where
  it starts, a bridge's top or a dip's bottom, where it ends, each once [T-707]),
  `map/trackTagRows.ts`; [ui-map.md](ui-map.md) "Hover tags on the network"). The multiplier sits
  on `costTint`'s colours, as the Build tab's price: light yellow at 1x, deeper up to 2.5x, light
  green below 1x [T-2271]. It is the level's multiplier
  (6.4: 0.5x at ground, 1.0x at +1) plus terrain's and water's surcharges, averaged over the track
  priced. The track count scales both the price and its base, leaving the multiplier unchanged [T-711, T-6317]. Where the segment could not be
  built ending at the cursor, the reason comes first, in red, and the cost line is left out. With the
  ramp switch on, a junction the segment makes that has no room for a flyover adds "No room for a
  flyover here" after the cost line [T-3092]. The
  build tools' tags are drawn over the bubbles' tags; the track tag shows above the pointer when
  it is on existing track. A third line names the roughest terrain class charged with its
  surcharge ("Mountains +3.0x", "Hills +1.2x", "Hills +0.5x") and "Water +2.5x" when the segment
  crosses water, and the roads it crosses at ground level with what they add ("12 crossings
  +$72M" beside the road icon, 6.4) [T-2226], each with an icon. Both the tag and the blueprint price breakdown omit terrain and water charges of zero. The crossings chip is coloured by
  what they make cheapest for the segment's stretch at ground level (its length from the ghost's
  heights, the route's mean terrain surcharge): tan where a viaduct would cost less (cut and cover
  costs the same), light red-brown where a bored tunnel would, else at grade, the tan thinned toward
  the tag's background by how far the crossings fall short of the cheaper one's extra price [T-2743]; a chip's label and value stay on one line, and when the row is too wide whole chips move to the next line [T-1394, T-1887, T-1890, T-1929, T-2017]. The cost line's price includes
  the road crossings; its multiplier does not. Road tiles landing after the ghost was priced ask it
  again.
- **Shift**: with a tool on, MapLibre's shift-drag zoom is off so a shift-click reaches the tool.
  In the select tool with demand bubbles on, Shift+drag draws a bubble box instead [T-865].
- **Ctrl** (Cmd on a Mac, where Ctrl+click is a right click) [T-1887]: held with the track tool,
  the ghost and clicks snap to no track, node, station or spot beside track: the start and end go
  where the pointer is, as on open ground, so nothing joins or branches; crossing track is then
  what it is for any free segment (a crossing at the same level, or refused). The real-line ring
  [T-727d] still applies. Pressing or letting go of the key redraws the ghost at once. Ctrl had no
  meaning in the track tool before (only Ctrl+Z, Y, S, K and F, and no node drag starts with Ctrl held).
  **Straight** [T-3260, Anita's TODO 2026-11-12]: from a start on track (a segment just placed, a loose end, a
  branch), Ctrl also puts the end on the straight line on from the start, the pointer's nearest point on it
  (either way along it, so a branch off the middle of track goes straight either way), so the segment has no
  curve; the line is the start's heading (the last segment's end heading, else the first leg of a ghost from
  there, `Placed.dir`). From open ground every segment is straight already. Not while a route follows the
  real network, and not while the street snap switch is on (Snap to roads, or Snap to streets with Tram): there Ctrl
  pauses the snap and draws by hand to the pointer, curved as ever, and the snap returns when it is let go [T-3608];
  with Tram's switch off, Ctrl still turns the street snap on as before. Ramps
  over crossed track are unchanged (they change the level, not the line); as Ctrl joins nothing, it makes no
  junction and so no flyover. Nothing in the tag says so (dropped on purpose, Anita 2026-11-12).
- **The ghost** is drawn as blueprint track (dark blue rails round a light blue middle) with a thin
  outline outside the rails (black; the map's ink, near white, in the dark theme; `ghost` in
  `game/shadeTable.ts`) [T-1054]. The middle is coloured
  by the Level or Speed view (the limit) from the preview's fitted geometry; red when invalid. It is never
  thinner than 4 px across its rails with 1 px of outline either side, so a route hundreds of km long
  shows in full zoomed out [T-1038]. The same holds
  for every placement ghost: a dragged corner or node, a moved pick, a crossover, a station's own
  piece of track.
- **Following the pointer** [T-5443, T-6417, T-6479]. Between answers the page lays the segment for the pointer's current
  spot with the newest answer's figures. Where the worker draws a different route, the page keeps that answer as
  drawn until the next arrives. This includes an end on track, a real or street route, a route changed by water
  and a push or ramp elsewhere on the route. From a station's spread the page draws each rail with the start
  ramp from the newest answer. It keeps the worker's drawing if the ramp reaches the far end, an eased double
  uses one stroke, the centerline cannot be shifted back or a quad continues as two separate pairs.
  A click takes only the answer for its own spot [T-830].
  Before the first answer the page draws a stand-in without figures [T-4143]. From track it draws an arc leaving
  along the track toward the pointer, otherwise a straight line, with heights from the start's level to the end's.
  From a track's end it starts on the rails as drawn there, which a station may have pushed apart, and to open ground
  each rail eases to the tool's spacing by the pointer [T-7247]. The first answer replaces it.
- **Waiting** [T-1039]: when a click has waited on the clock worker more than 300 ms, or no answer has come for the
  ghost for 300 ms, a small spinner leads the tag.
- **Placed blueprint track** is drawn as blue rails ([ui-map.md](ui-map.md) "Lines and track").
- Nothing outside the track tool reads its settings [T-3153]: the delete and select tools, drag edits and the station tool
  pick and describe any track whatever type, count, level, ramp or speed the track bar holds (only the track tool
  filters its snap to tram or rail, and only its tag and issue wording follow the type).
- A segment is one piece (of all More's tracks; each pair's where 4 from an older save's two pairs carry on); the delete tool, Construct and the track
  inspector act on one piece [T-244].

## Clicks while drawing a route or editing stops

[T-3149; `map/busDraw.ts`, `map/ferryDraw.ts`, `map/stopMarkers.ts`, `ui/ToolNotes.tsx`; Anita, 2026-11-11] One standard for
the bus and ferry route tools and for a train or tram line's stops. Left click adds or removes one point, port or stop.
Right click only changes the loop, except on the last point of a route and on a lone point, where it deletes. Every
tag over a point states what these do there. Loops are described under each tool below.

| Gesture | Bus and ferry route | Train and tram stops | Hand bus stops |
|---|---|---|---|
| Left click, empty ground | Add a point at the active end | Hint only | Add a stop on the route |
| Left click, a station not in the line | Ferry: add that port | Add a stop | none |
| Shift click, water | Ferry: place a waypoint (below) | none | none |
| Shift click, track | none | Rail line: put a waypoint on that track (below) | none |
| Left click, a waypoint's dot | none | Take the waypoint out | none |
| Left click, a middle or the first point or stop | Delete it (a bus Edit route not yet extending: the first point extends, below) | Remove it | Remove it |
| Left click, the last point | Save the route (the tag says so) | Remove it | none |
| Left click, a lone point | Nothing | Remove it | none |
| Right click, the last point | Delete it | Same as the first stop | Nothing |
| Right click, a lone point | Delete it | none | none |
| Right click, a middle point | Loop back to it and save | Turn the line around a loop of track if it offers one, else "Right click the first or last stop to close a loop" | Nothing |
| Right click, the first point | Close the loop and save | Close into a circle if it offers one, else "No track leads around from here to close a loop" | Nothing |
| Right click, a point of a ring | Open the ring there | Open the ring there | none |
| Right click, a point of a route that loops back | Stop looping back | Stop looping back (a turned line) | none |
| Right click, empty ground | Take back the last point | Nothing | Nothing |
| Double click | Empty ground only: save; a double click on a point does its click once | Nothing special | Nothing special |
| Enter, the Save button | Save | Leave the tool | Leave the tool |
| Escape | New route with 2 or more points: save. Edit: drop | Leave | Leave |
| Backspace | Take back the last point | Nothing | Nothing |

On touch each right click has a way that needs no hold. A finger held 500 ms on a point (moving up to 8 px; the lift
adds nothing) does its right click in the bus tool, the ferry tool and the stop markers. The Loop button in the tool's
bar (shown with two points or more, and for train and tram stops) makes the next tap a right click, which covers
close, loop back, open and stop looping back. The touch bar's Back button takes back the last point, which deletes the
last or a lone point.

## Drawing a bus line

[T-1464, T-1465, T-1514; `map/busDraw.ts`] The Build tab's Bus button (under the four tools, beside
Ferry, key U) or U from any tab starts the bus tool for a
new line; the Build tab's button again, while it is on, leaves it. Each click adds a
point. Between two points the route takes the quickest path over the basemap's zoom 14 roads
(`busRoads.ts`; trunk, primary, secondary, tertiary, minor and bus-only roads, and motorways, so the
long bridges and tunnels most cities carry on them (T-2469); any direction, or with Settings > "Buses obey one-way streets" ticked only the way a one-way street runs (T-3480, Renkon's open-source PR 1), road time, no turn
rules (T-4257, xoaninc's PR 32: a metre of trunk road or motorway costs 1/1.4 of a street's and a constructed busway's about 0.62, the ratios of a plain bus's speeds at 44 km/h car streets from the sim, `bus_road_speeds`, read once through `map/busSpeeds.ts`; a leg's length, its detour cap's test and what the quote charges stay road metres, though the cap compares road time); service ways, tracks and paths are left out, except that a plain service road (no driveway, alley or parking aisle tag, open to all, at ground level) at most 60 m long with each end within 3 m of a street can be driven, and is never landed on (T-2882)), at most 3 times the straight line or 1 km more
than it, whichever is longer. While the tool is on, the roads it may use carry a teal hint (`bus_roads_hint`), from zoom 11; the fast ones, trunk roads and motorways with their ramps (`fastRoadExpr` in `busRoads.ts`, the roads a route marks `K_TRUNK`), are drawn in blue instead (`BUS_FAST_COLOUR`, light #3a4fb0 at 0.85 opacity, dark #a6bcff at 0.9), 1.2 times its width [T-3829; Anita picked it from three looks]. Under the hint, the ground that is in town for BRT (a plain bus moves under BRT's floor there, `streets::brt_in_town`) is tinted faintly green (`bus_town_fill`: light #22a43c at 0.22 opacity, dark #5fd070 at 0.17), from zoom 11: the 2 km zone squares of the street speeds loaded, merged into polygons by the sim (`TrackApi.last_town_outline`, sent by the clock worker as each pack's speeds land, `map/townArea.ts`); where no pack's speeds are in, it is out of town, as in the sim [T-3913; `?town=a|b|c|now|khaki|none` swaps the look, notes/T-3913.md]. With that setting ticked (off by default, `display.busOneWay`; with it off a route is as it was) a one-way street is the basemap's `oneway`: 1 runs with the line as drawn, -1 against it, and a street with no `oneway` runs both ways (`RoadGraph.path`). The route goes round rather than back down a one-way street. While the bus tool is on and the setting is ticked, those one-way streets carry small arrows in the road hint's own colour on that road (teal, blue on a fast road), pointing the way traffic runs (turned round where `oneway` is -1), from zoom 15, drawn about 1.2 times the road hint's own stroke on that road at each zoom (`bus_roads_oneway` in `basemap.ts`). A two-way street stays a plain line. A line set to both ways, and one that loops back, still runs that drawn road in reverse on the way back (open-source issue 8, a bus going the wrong way round a roundabout, is the same case). Roads join where a road's vertex comes within about 1 m of another road
at its level, or where two ground-level roads cross, since the tiles drop the junction's vertex from a road
running straight through it (T-2873; a motorway joins another motorway, and its own ends join any road).
A click within 100 m of a road lands on the nearest one, a motorway
counting 0.6 of its distance and 4 m more (T-4716; before, 3 times as far and 30 m more, which put every click within 30 m of a street on the street, a motorway's frontage road too), so a click on a motorway lands on it
and a click on a street under it lands on the street; where that road
has no path from the active end, it lands on the nearest other road within 100 m that has one, each
metre further from the click counting as 3 m of road (T-2467). The point stays where it landed.
A click, tap or drag onto another bus line's visible stop lands on it within 60 m if the roads reach it (T-6446).

A route never runs straight off the roads (T-2451, T-2467). A click, the first included, is refused
with a message at the map's bottom left where no road is within 100 m ("Too far from a road. Click
within 100 m of one."), where no road within 100 m has a path from the active end ("No road path
found."), or where the two are too far apart to search (over about 100 zoom 14 tiles: "Too far between
points. Add one on the way."); the tag over the pointer says which before the click, and the leg to the
pointer is dashed red. A click whose roads are still loading waits for them (a few seconds at most,
else "The roads here did not load. Try again."), and meanwhile the leg to the pointer is not drawn: a
leg shows only along its roads in the line's colour, or dashed red. A drag that drops a point where the
roads do not reach puts it back with the same message, and a right click that would leave its
neighbours with no road path between them is refused ("No road path found without this point."). A
straight stretch from an older save that finds no road is drawn dashed red, the tag leads with why, and
finishing is refused ("No road path found for part of the route. Move or delete a point beside it.").
A point on one
carriageway of a divided road (the basemap draws the two as separate lines) may cross to the roughly
parallel road 4 to 40 m across before the path follows a road, the hop counted at its length, so the
route turns there instead of running to the next junction and back (T-1512; `across` in `roadGraph.ts`). The roads come from
the basemap's own tile server at zoom 14, whatever the map's zoom. While drawing,
the route shows in the line's colour with the stops the sim would place (ends as small rounded
squares, a ring round each train station it meets, small rings for the stops between), and
the tag by the pointer gives the road length and the price. What those stops will connect with is lit
as hovered things are (T-2993, `game/busLinks.ts` `routeMeets`): each train station it stops at, with a
built line's dashed transfer line from the stop to it, and each other bus line it will change with, one
it crosses (T-2952) or with a stop within 100 m of one of its stops (T-2992), drawn a little wider and
lighter; at most 16 of each.

- **Points**: each clicked point shows as a handle in the line's colour (only while the tool is
  on): a dot with a ring of the map's land colour, larger under the pointer; the **active end**, where
  new points join, is a ring instead. Clicks follow the standard above: a click on a point deletes it, its
  neighbours joined by a new leg (a click on the active end finishes instead, below). A press on any point dragged more than 3 px moves it (the map does not
  pan), and the legs either side are searched again on every move; Escape during the drag puts it
  back. Over a point the tag says what a click there does ("Click to delete", or finishing; nothing over a lone point),
  "Drag to move", and what a right click does where it does something, and the network's hover is left out, over the path as over a point (T-3370).
  A press on the route's path between points (within 7 px, 12 with a finger) dragged the same 3 px puts a new point
  there that follows the pointer (T-3366): the legs either side are searched again as for any point, Escape
  during the drag removes it, Ctrl+Z takes it out and a click on it deletes it. Over the path the tag leads with
  "Drag to add a point"; a click without a drag still adds a point at the active end.
  With a finger (T-1517): a press within 18 px of a point drags it as the mouse does, the map does
  not pan, and a second finger puts it back; a press held still for 500 ms (moving up to 8 px)
  does a right click's work there (the phone buzzes) and the lift adds nothing; a tap on a point is a click on it.
  A press that does not move and is lifted sooner is a tap, as in Building by touch. A finger within 12 px of the route's path drags a new point out of it, as the mouse does (T-3370).
- **Loop** (T-2899): with three points or more, a right click on the other end joins the active end to it by road,
  adds a copy of the first point at the end, and makes the line or saves the route as a click on the active end does;
  the tag over that point says "Right click to close loop". A road that does not reach is refused as a click's
  is. A closed route has no active end and no leg follows the pointer: a click on empty ground says "The loop is
  closed. Right click any point to open it."; a click on the first point (also the last) finishes; dragging it moves
  both and searches the legs into and out of it; deleting it or Backspace takes the closing point off and opens the
  route. A right click on any point opens the loop there (T-3118; tag "Right click to open loop"): the leg leaving
  that point goes, so the route runs on round from the next point and ends at the one clicked, its active end.
  Taking out a point of a ring of three leaves an open route of two. The tag's stop count leaves the closing stop out. A closed
  route is a loop line (track-and-service.md 6.7); Edit route on one reopens it closed.
- **Loop back** (T-3109, T-3063): a right click on a point partway along, two points or more from the active end,
  joins the active end back to it by road and makes the line or saves the route ("Right click to loop back here"):
  the bus runs out, around the loop one way and back the way it came. The route is sent as a loop whose last legs are
  its first ones run backward (`bus::loop_back_at`, track-and-service.md 6.7); Edit route folds it back to the way
  out and the loop, its last point a copy of the one it joins. Extending from the first point, the way out starts at
  the old last point instead, so the loop and the way back still run each leg as before. The joining point acts as a closed route's first
  point: a click finishes, a drag moves both copies, and deleting it or Backspace takes the closing leg off. A right
  click on any point of it stops it looping back ("Right click to stop looping back", T-3118): the closing leg goes.
  Taking out a point that leaves the loop under three legs opens it too.
- **The Loop button** (T-3118): on touch the bar at the map's bottom left has a Loop button once the route has two
  points (also while a train or tram line's stops are edited, and in the ferry tool). Pressed, the hint says "Tap a
  point to loop there" ("stop", "port") and the next tap on a point does a right click's work, then it goes off; it
  also goes off when the tool changes. Holding a finger still works.
- **Finishing** makes the line (selects it and asks its name) or saves the edited route: a click on
  the active end, a double click on empty ground (its first click places the last point), Enter, or the button in
  the tool's bar at the map's bottom left ("Make line", "Save route"; beside it Cancel, as Escape).
  **Escape** saves a new route of two or more points and drops a single one (a second Escape leaves the tool); in an edit it leaves the extend mode
  first (below), then leaves the edit with the route as it was. A click on the active end of a single point does nothing.
- **Edit route** in the bus panel reopens the tool on the line's route with its clicked points and
  the road stretches between them as they were (a straight one from an older save is searched again,
  red if it still finds no road). It opens in plain editing: no leg follows the pointer and a click on empty
  ground adds nothing, but points and the path drag, a click on a point deletes it, and the other gestures
  below work. A click on either end of the route (the tag says "Click to extend the route", the cursor is a
  pointer) enters the **extend mode**, which is how a new line always starts: that end becomes the active end, the leg
  from it follows the pointer, clicks add points there, and a click on it again finishes. **Escape** in the extend mode goes back to plain
  editing (T-3366 follow-up, Anita 2026-11-13); the same button, now **Save
  route**, saves it. Finishing an edit that changed nothing closes it untouched; otherwise it redraws
  the route (final for a constructed route, which pays any longer road). A new bus line is planned
  until Construct. While the tool is open on a line, that line's current route is drawn muted (the map
  ink at half strength, no stops) under the draft, so the draft reads as the new one (T-3084;
  `BusLayer.setMuted`). A press on one of the selected bus line's clicked points or stops, or on its
  path between them (T-3366), that moves 3 px with no tool on opens Edit route and carries on as a drag of the
  draft (a stop becomes a point of the route where it stands, the path gets a new point); the game's route changes only when the edit is saved, as one undo step
  (none for a constructed route). Ctrl+Z and Ctrl+Y (or Ctrl+Shift+Z) in the tool step the draft's
  points back and forward and leave the game's own undo alone.
- **By touch**: a tap previews, a second tap or the check places it; a tap on the active end with
  nothing waiting finishes, and a tap on any other point does what a click there does.
- **Stop spacing** (T-2885, T-2937; `StopsHead` in `ui/inspector/BusInspector.tsx`): the bus panel's Stops heading
  carries two buttons, Auto and Manual, as the schedule's Buses and Headway pair does; not on a ferry. Under Auto
  (planned or constructed line) a Stop spacing row follows with a stepper from 400 m to 100 km. Its first step,
  400 m, is the automatic placing (track-and-service.md 6.7, T-2947): the stops are about that far apart and
  every station and crossing is one. A click on the value takes a typed distance in the shown unit (anything
  under 400 m is 400). Under Manual there is no row. When a constructed bus line passes unbuilt bus stations,
  a muted note under Stops says which stations it skips until construction (`SkippedStations`,
  hover lists names when more than one).
  Each step is one undoable edit, the map's stops and the list following at once, and the route tool's
  preview uses the line's stops.
- **Manual** (T-2891, T-2939; `map/busStops.ts`): choosing it opens stop editing, the train mode's look and its
  keys (S or the panel's Edit stops button, shown while the line is manual; Enter or Stop editing ends it).
  The first time it starts from the route's two ends. A stop is the train editor's disc, and a hollow marker
  follows the pointer along the route. Stops go only on the route (T-2982): stations have no marker and take no
  click. Within 120 m of the point on the route nearest a station the line can serve (the nearest of several), the
  marker snaps to that point and the tag names the station; a click there adds the station's stop, on the route, which
  stays at it (T-6490; a station passed twice at least 1 km apart along the road takes a stop on each pass). Near a
  skipped bus station the marker does not snap, the tag names it and says it is unbuilt, and a click
  adds a plain stop where clicked, which becomes that station's once built.
  Away from stations, within 60 m of where the route passes nearest another bus line's stop that is within
  100 m of the route (`BUS_XFER_M`, demand's station merge; T-2992), the marker snaps there and the tag names
  that line, so the stop is one place with the other line's. Unsnapped, the tag still names a line with a stop within
  100 m. The marker skips a snap to another bus line if that would put the stop within 120 m of a station pass the
  line can serve. On an open route it stays between the two end stops, or goes back to the start if the first was removed.
  Holding Ctrl (Cmd on a Mac) while placing (T-4069) turns both snaps off: the marker, and the stop, go where the
  route is nearest the pointer, within 8 px of it, and the stop is never a station's (`HandAt::Exact`, saved in
  `LBE1`; the Ctrl-placed point keeps that through a redraw). It still needs the route's road and stays 50 m
  along the road from any other stop; demand still joins it to another line's stop within 100 m, and the tag names that line.
  Where another stop is in the way (or adding here would remove a stop you placed; a loop's automatic half-way stop gives way to a stop placed within 50 m of it) there is no marker and the tag says why, on hover and on a click or tap (asked of the sim via `bus_stop_try`, T-7748): "Too close to another stop" within 50 m along the road of one, or the station's name and "Already a stop here" where the line stops at that station.
  The marker always sits where the stop will land, with or without Ctrl; where it is snapped the tag has a
  last row, "Ctrl+click to place without snapping", and holding or letting go of Ctrl moves the marker at once.
  A click on the route adds a stop, a click on a stop takes it out, each one edit and one undo; the
  last stop stays and a line keeps two stops (T-4380). The route's start is a stop to begin with and comes out like another
  (the line still runs from it, its first stop is then the next one, `BusRoute::first_off`, saved in `LAF1`); a click on
  the route's start puts it back. A bus station within reach of another station is a stop of its own (T-4382): a stop
  at one station holds off no other station's, and two bus stations, or a bus station and a train station, are two stops
  however close (train stations within 100 m of each other along the road are one stop on Auto, and on Manual each can have its own). On a loop (T-3123) the closing stop is the end, and the last stop between offers no removal
  (it has no tag and takes no click); on a route that loops back a stop on the way out is drawn on both passes,
  and a click on it takes out both. Choosing Auto (or any spacing) leaves Manual but the sim keeps the placed stops for the
  session (`BusRoute::hand_kept`, not saved): choosing Manual again gives them back, and a redraw in between
  keeps those within 200 m of the new route. A line's two end stops are drawn like its other stops in Auto
  and Manual alike (T-2938).

## Drawing a ferry line

[T-2194; `map/ferryDraw.ts`; design notes/T-2177.md 3.2] The Build tab's Ferry button (beside Bus,
each half the row, key O) or O from any tab starts
the ferry tool for a new line (a lone port is placed with the station tool, "Placing stations"). The player places ports, and waypoints where the route must pass; between
them the route is found over the basemap's water (track-and-service.md 6.8), never drawn by hand.

- **A click** within the reach of the shore, on land or on the water, puts a new port on the nearest shore
  (T-2468). The reach is 40 screen pixels of ground at the pointer's zoom, at least 200 m and at most 1500 m
  (`portReachM` in `ferry/route.ts`; T-3127: it was 200 m at every zoom, 5 px at zoom 12). A port's landing where the line from the click to the nearest cell of the other kind (water from
  land, land from water) crosses the shore, its berth in the water where boats stop, named as a new
  station is. Before the click the pointer shows that port where it would go, a circle on the landing
  and a line to the berth in `--ferry-ghost` (dark blue in light, light blue in dark). A click on a port
  the network has (within 10 px or 30 m), or one whose landing would fall within 30 m of such a port's,
  stops there, so lines share ports. A click on water farther than the reach from land is refused ("Place
  ports on land by the water"), and on land farther than it from water ("Too far from water"); the tag
  over the pointer says which before the click, "Place port" or "Stop at <port>" where a click works.
  The tag stays up as the pointer moves, as the track tool's does: while the spot under a new position
  is asked it keeps the last answer, so only its text changes (T-2273). No tag shows on touch (a tap places
  the port at once), over a lone first port, or while the tiles have not loaded (a click then says so). The
  water worker asks the style for the basemap's tile address until it has one, and a hover or click that gets no
  answer in 40 s is dropped, so the tool never waits for ever (T-3127). From the active end's berth a
  dashed leg in `--ferry-ghost` runs to the berth the next click would join.
- **While drawing** each port is a circle on its landing with a short line to its berth, the active
  end larger; the route between is dashed in the line's colour, grey and straight while it is
  searched, red and straight where no water joins two ports. The tag gives the route's length and the
  price of the ports not yet constructed (US$10M each; the route is free), and how many ports; a leg
  with no route says "No water path found", and the line cannot be made until a port is taken out.
- **Ports as handles** (T-3118, the bus tool's gestures): new ports join at the active end unless the player
  chose Add a stop after in the Ports list. A click on a port takes
  it out ("Click to delete"; on the active end, or where a loop closes, a click finishes); a right click on the active
  end, a right click on a lone port, or Backspace takes that one out. A finger held 500 ms on a port does a right
  click's work, as in the bus tool. No dragging: a port is moved by taking it out and placing another.
- **Loop** (T-2899): with three ports or more, a right click on the other end puts the first port again at the end
  and makes the line, as for a bus line; the tag says "Right click to close loop". A new port closing the loop is
  sent as `again`, the one placed first (`FerryPortIn`), so it is added once. A closed line takes no new port (a click
  says "The loop is closed. Right click any port to open it."), a click on the first port finishes, and deleting it or
  Backspace takes the closing port off; a right click on any port opens the loop there, the leg leaving it going so
  the line ends at that port ("Right click to open loop"); taking out a port of a ring of three leaves an open
  line of two. The tag's port count and the price count the first port once.
- **Loop back** (T-3118): a right click on a port partway along, two ports or more from the active end, joins the
  active end back to it and makes the line ("Right click to loop back here"): the boats run out, around the loop and
  back. The ports are sent out, around and back again (`[A, B, C, D, B, A]`, a loop calling at the way out's ports
  twice; the sim takes it as any loop), and Edit route folds them back to `[A, B, C, D, B]`. A right click on any
  port of it stops it looping back ("Right click to stop looping back"). The touch Loop button works here as in the
  bus tool. In the panel's port list a loop keeps its order (no dragging); taking out its first or last port
  opens it, and one of a ring of three leaves a line of two.
- **Extending from the other end** (T-3912): new ports go on the last port (the active end). A shift click on the
  other end of an open route (not a loop, two ports or more) makes it the active end, so new ports go before the
  first and the pointer leg starts there; a shift click on the last port switches back, and Backspace takes back
  whichever end is active. The other end's tag adds "Shift click to extend the route from here". Waypoints waiting
  after the last port are dropped by the switch. Mouse only; a finger has no Shift.
- **Waypoints** (T-3809, T-3845, T-3837): a shift click on water puts a point the route passes through without stopping, so a
  player steers it through an archipelago, or around a peninsula the search's box
  misses. On touch (no Shift key), once a port is placed, tapping open water (outside shore reach) or holding a
  finger 500 ms on water near shore places a waypoint, tapping a waypoint removes it, and dragging a waypoint moves it
  (dropped on land it goes back; a second finger cancels the drag). While a new route is drawn it goes after the last point placed, and that leg alone is searched at once
  (port A, shift click, shift click, click port B: a long A to B is never searched whole; several in a row work); a
  plain click then places the next port and searches only the leg from the last point. Waypoints after the last
  port when the line is made are dropped; Backspace or a right click on empty ground takes the last one back. In
  Edit route (both ends already there) a shift click goes on the leg, and between the waypoints already there,
  where it adds the least straight distance. A shift click on land is refused ("Place waypoints on water."), and
  with no port placed ("Place a port before adding a waypoint."). A leg that finds no route is drawn red and the tag
  says "No water path found"; the points placed stay. With Shift held the tag says "Add waypoint", or the refusal,
  and dashed ghost lines join the pointer to the point before it (and, in an edit, the one after). Without Shift
  the tag says "Place port" by the shore and, over water once a port is placed, "Shift click to place waypoint".
  Each waypoint is a dot in the line's colour, as a bus route's points: a click takes it out, a drag moves it
  (dropped on land it goes back), a right click does nothing. Waypoints are free, saved as the route's kind 2
  points and read back by Edit route; a line that loops back passes its way out's waypoints again on the way
  home. The panel's port list keeps a leg's waypoints while its two ports stay side by side. A tap on one takes it out.
- **Finishing** as the bus tool: a click on the active end, a double click, Enter, or Make line (Save
  route) in the tool's bar; fewer than two ports is refused, and so is a leg with no route ("No water
  path found between A and B."). New ports are added with the line as blueprint ports. Escape saves a
  new line of two or more ports and drops a single one, a second leaves.
- **Edit route** in the ferry panel reopens the tool on the line's ports and its saved route, which is
  searched again only once a port changes. Redrawing is free; a constructed line pays for its new
  ports at once.
- **By touch**: a tap places a port at once (a port is a place, not a point to adjust); the check
  finishes.

## Snapping to the real network

[T-727d; `map/realSnap.ts`, `workers/realRoute.worker.ts`; design notes/T-727.md] With the snap
switch on, the track tool follows the real network the layer draws.

- **What each track type follows** [T-3069; `game/realFollow.ts`, one table for the router and the layer]:
  train track follows rail, light rail, metro, monorail, funicular, narrow gauge, heritage, freight, abandoned
  and under-construction rail, never tram rail; tram track follows tram and light rail, and rail, metro, funicular, narrow gauge, heritage,
  freight, abandoned and under-construction rail as other families (tram-trains and street running share rail track), never a monorail. While a type
  snaps, the layer draws only what it follows: under All, all of that, used or not; under Passenger the
  passenger track, with every tram line added for tram track. Freight, abandoned and under-construction track are each their own family [T-3495, T-4853]. Each kind is its own family but rail and light
  rail (one for train track) and tram and light rail (one for tram track). For tram track the 60 degree turn
  rule takes each chain's heading 10 m in, not 30, as a 12-15 m junction curve running on into the cross street
  reads as a sharper turn over 30 m; the graph keeps tram track's shape to 0.5 m (other track to 3 m), as a corner
  curve cut into 20 m chords reads as a turn over 60 degrees [T-3515]. Snapped tram track is off-street
  tram track, its corners fitted with tram curves ([track-and-service.md](track-and-service.md) "Tram track").

- **The ring**: within 12 px of a drawn real line (the layer's own rendered features), the ring
  sits on the line where a click would snap. A first click on open ground there starts on the line;
  a first click on the player's own track starts there as always, and the route begins from the
  real track under the click.
- **The route**: with the start within reach of real track, the pointer resting 120 ms near real
  track asks the router worker for the route. It is the cheapest over the graph files
  (`packs/realgraph/<cc>.rgr`: the drawn track, and short undrawn track joining it at two points or
  more, at most 3 km a group, so a tunnel portal or station throat no line runs over leaves no gap
  [T-816]; tram sidings, diversions and spurs among it, not depot yards, so a city's tram links no line is
  mapped over join up [T-3515]), every chain within the snap radius (plus 20 m) a candidate at
  either click, its distance from the click counted twice; where the two clicks' candidates share
  no family (one on the metro under a main-line station, the other on rail), each click also takes
  the other's family within 400 m [T-923]; no turn sharper than 60 degrees where
  two chains meet; every other family than the first click's nearest track's at three
  times its length, so a subway click follows the subway and an intercity route keeps off it;
  high-speed track (flag 8 in the graph) at 0.8 times its length, so London to Paris keeps to HS1
  and the LGV by Lille (493 km) over the shorter classic line by Amiens [T-838]; otherwise a metre
  costs a metre. The length shown and built is the real one. A long way around is allowed: the
  player sees it in the ghost before clicking [T-839]. A
  region's graph is fetched when the view, a click or the search first reaches it (a border
  junction loads the neighbour's file, joined by OSM node id). The search stops after 2 s of its own
  work (time spent fetching a neighbour's graph is not counted) or 3 million states; a border
  junction waits only for a neighbour's file not fetched yet [T-4015]. The real line is drawn as the ghost, then the corners fitted to it at 25 m
  (`TrackApi.trace_start`, run in the router worker's own track model in steps of a few ms, with a
  look at its messages every 25 ms so a newer rest, or the pointer leaving real track, drops a search
  or fit still running) are previewed by the clock worker and replace it with the usual tag. A search
  or fit over 300 ms shows the small spinner in the tag. The fit lays the curves out for the
  target max speed, as drawn track is (with High speed picked, 320 km/h) [T-1290]; changing the
  elevation, the track or the target max speed fits the route again.
- **The second click** places the route as one segment: one edit, one undo step, Shift or keep
  placing carrying on from its end. A click before the route is ready waits for it. It ends on the
  player's own track when the pointer is on it, else at the real line's snap point.
- **What the start reaches** [T-839]: from the first click until the segment is placed or dropped
  (Escape, a click on the start, the snap switched off), the real track a route from the start
  could run over is drawn over the layer in the layer's colours at 0.9 opacity and a little wider,
  and the rest of the layer drops from 0.4 to 0.25. Reachable is the search's own moves without
  its costs: every chain from the start's candidates on through junctions with no turn over 60
  degrees, either family, the whole joined graph with no distance limit. The router worker works it
  out once per start and sends the chains crossing the view and a quarter of it around, vertices
  1.5 px apart and chains under that left out, again on each move or zoom; a region with no graph,
  or one not yet loaded (the regions at the start and up to four in view are loaded first),
  counts as unreachable. Timings: notes/T-839.md.
- **Nothing joins them** (two networks that never meet): a red straight ghost and "No real track
  joins these points" in the tag; the click places nothing and says so. When the search ran out of
  its budget first (points too far apart for it), the tag says "Too far apart to find real track".
- **Away from real track** the tool draws an ordinary segment.
- **Where no graph exists** [T-913] the tool places track as with the switch off: no ring, no
  search, no reach. The router worker sends the page the outlines (noritetsu's `regions.json`) of
  the regions listed in `packs/realgraph/index.json`; a point inside one, or within 0.05 degrees of
  one (outlines are coarse at coasts and borders), is covered. Until that answer comes nothing is.
  Every noritetsu region has a graph (118) but Jordan and Mauritius, which have no drawn track.

## Placing stations

Over cable, if the tracks under the pointer refuse the station, the station tool also tries nearby loose cable
ends within E14's reach. This lets a click on the far half of the old station reach the new cable.

[T-065, T-311, T-312]

- **A station kind is one row of `STATION_KINDS`** (`game/modes.ts`), which names the track it stands on; its platform
  range is that track's in the simulation, in 20 m steps, and each kind remembers its own length. A monorail station
  goes on monorail track only, or lays its own on open ground, at ground level or higher.
- **A click draws the station at once** [T-2763, T-4146; `map/stationAhead.ts`, `game/pending.ts`]: the ghost's box
  is drawn as the placed station (bus and open-ground stations too, an open-ground one with its piece of track) until
  the network holding it is drawn, kept while other spots near are tried; a refusal takes it away with the notice.
  Not when the ghost is red or held.
- **The ghost** is the platform's full box at its true length at every zoom: blue (`#2f6fe0` fill,
  `#1c4fb8` outline) where a click would place it and red (`#e03c3c`, `#b91f1f`) where it would be
  refused, fixed colours with a thin white halo; a refused spot shows the reason in the tag. On
  an older save's two-pair quad it is on the pair under the pointer only, as the station will be [T-1687]. The track
  ghost of a piece of 4 draws each track where it will be built, as built track of 3 or more is drawn (T-4704, T-4776). With the
  pointer off the map, no ghost, ring or tag shows for the station, track and delete tools [T-1777],
  except a track segment being drawn, whose ghost and tag (its price, or why it can't be built) stay
  where the pointer left [T-3130].
  **First frame** [T-695]: the page works out at once, from what it already has, where the click
  would go and whether it would be taken (`likelyFirst`, `layoutIssues` in `map/stationSnap.ts`),
  and shows that: a spot is refused when the
  platform (half its length each way, all of it from a dead end node) and a station's reach beyond
  come within 1 m of the next station, junction or track end, a drawn route's plain joints within
  reach joined through when the pieces match (built or blueprint, tracks, high speed), as the
  track model joins them; or when a flat crossing (the map's marks) is under the platform. Then the
  clock worker tries the real edit
  (`TrackApi.preview_station`) and its answer replaces the guess; a refused spot stays where the
  guess put it. The worker's last answer for each track is kept for the network and platform
  length it was given in: a refusal the layout cannot explain (water, a ramp, a crossing that is
  not flat, a curve, cash) stands for spots on that track within 16 px of where it was tried, and
  that track is not asked again there, so while the pointer moves each answer gets further down
  the list. Where 7 or more candidates are under the pointer (a bundle of overlapping tracks) and
  the worker has not yet confirmed the guess, the ghost stays as it was if it was within 15 px, else shows nothing, until the answer;
  an answer landing for a spot the pointer has just left counts for the spots within 16 px of it at once, so moving along
  the bundle the ghost follows the pointer instead of waiting for it to rest [T-4870]. The click
  tries the ghost's spot first, so the ghost and the click cannot disagree.
- **What is under the pointer** [T-469, T-671, T-1870]: the ghost and the click take the first spot the
  track model would accept (the same trial edit as above), each at the point on its track nearest
  the pointer, tried in this order: the tracks within 4 px of the nearest, then the rest within
  15 px (at most 5 tracks) [T-1820: 1.5 times the earlier 10; `SNAP_EDGE_PX` in `map/toolParts.ts`].
  The station tool never snaps to mid-track nodes: the track tool's node radius (18 px then; 12 px since T-1895, `TRACK_NODE_PX`) covered
  a long stretch of track zoomed out, pulling stations onto joints [T-1870]. When no track is within 15 px and Ctrl is not held,
  a pointer up to 30 m ahead of a dangling track end (`STATION_END_SNAP_M`, within 8 m past its outer track width, `STATION_END_SIDE_M`)
  still snaps onto that end node as an end station instead of starting a disconnected open-ground station [T-5296]. Among the near tracks the order is: one where the station would not meet
  a station (none within the two platforms' reaches along the track, up to a junction), blueprint
  over built, the track the last station of the session went on (from its node along the track to
  the next junctions), then the nearest (`map/stationSnap.ts`). A spot that would be refused never
  wins over one that would be accepted; when none is accepted the ghost shows the first one's
  reason.
- **Where it lands** [T-5793; `docs/track-rules.md` R43, E14, E15]: a station goes at the clicked point of a
  track under the pointer, or is refused there with the reason. Track type, spacing and construction status can change
  along a platform (R1). For a room refusal (R42), the preview and tag name the obstruction on the side
  short by more. It can be a track end, another station, a junction or tram track
  meeting train track. A red dot marks the node. Where no nearby spot fits, the tag says how long a
  platform fits there. A platform on a ramp is refused too (`PlatformNotLevel`). A click whose platform would reach a loose end,
  or up to 30 m past it, puts the station against that end (E14).
  A longer platform takes the place nearest to today's that fits while still covering all of today's, growing toward the side with room; shortening at a loose end keeps that end (E31). A click over an existing platform adds platforms to its
  station (E15). Holding Ctrl (Cmd on a Mac) only turns off the snap past a loose end.
- **Placement help** [T-312, T-412]: with the pointer snapped to track the tag says how far the
  spot is, in a straight line, from the station placed last in this session ("1.2 km from W 46th
  St"; nothing before the first), then roughly how many local trips there are within 1 km
  (1 mile in US units; within 500 m, 1,640 ft, for a bus station, the bus corridor `CORRIDOR_M`, T-4135): "12k trips within 1km", two significant figures from 50 up, the exact count below that ("1 trip", "0 trips"),
  over a thin bar of its size on a log scale, empty at 1,000 and full at 1M, ticks at 10k and 100k
  (`NEAR_BAR_*` in `map/tools.ts`) [T-2271]. The count is the day shown. It is the Homes and Destinations bubbles' legs (all purposes) over the cells whose centres
  are inside the circle. A trip with both ends inside counts twice. The station tool includes the
  focused zone and up to three nearby zones at bubble zooms, even with bubbles off [T-7922].
  While waiting for a zone in the circle, the tag says "Calculating trips" below the count so far,
  or on its own if that count is zero. The first drawing gives an estimate. The last count stays
  until its replacement arrives. With trips off, a failed load or only zones outside that set,
  the tag omits the row if it has no count.
  A refused spot shows only the reason. Two thin rings at 1 km and
  2 km of ground distance (0.5 and 1 km for a tram stop or cable car station, T-3001; one at 500 m for a bus station), each labelled at its top, follow the spot under the ghost
  (`stationRings` in `map/tools.ts`, an SVG layer, fixed grey ink at 35%).
- **On open ground** [T-794, T-907; taken out by T-1820, back with T-3999 at players' asking; `map/stationFree.ts`]:
  with the pointer further than the snap radii from track and nodes, a ring marks the spot and the tag says "Click to
  start a station here" over the placement help. The first click is one end of the platform; then the platform points
  from it toward the pointer, at the station length set, with its own straight piece of track 10 m longer at each end
  drawn as the track ghost (each track where the station lays it, pushed apart by its platforms, once the worker has
  answered for the spot; a moment before, one stroke on its line; track-and-service.md 6.1 "Placing stations"), the tag "Click to set the station's
  direction", "220 m of new track, $106M" (the worker's price for both, `preview_free_station`) and the help, or the
  refusal in red. The second click places both as one edit; the pointer within 8 px of the first end keeps the last
  heading. Esc, another tool or another kind drops the first end. By touch the first tap places the end and the next
  places the station toward it; the bar's cancel drops the end.
- **Bus station** [T-3378, T-3999]: never on track. The ghost is a tram stop's box beside the bus route, busway or road the
  station would take (track-and-service.md 6.7 "Bus stations"). With none of these
  near, "Place bus stations beside a road" in red. The ghost is also red, with the sim's reason, where the click's own edit would be refused
  (`TrackApi::preview_brt_station`, T-4989). A click or tap places it at once.
- **Port** [T-3999; `map/stationPort.ts`]: a port on no ferry line, found as the ferry tool finds one ("Drawing a
  ferry line"): the same ghost, tags and refusals, and a pointer on a port the network has, or a landing within 30 m of
  one, says its name over "There is already a station here." Where the click's own edit would be refused (`TrackApi::preview_port`,
  T-4989) the ghost goes and the tag is red with the sim's reason. A click or tap places a blueprint port (US$10M,
  `TrackApi::add_port`), which a ferry line drawn later stops at as at any port.
- **Auto** [T-4105; `map/stationAuto.ts`]: the first button of the kind group; a browser that never picked starts on Train station
  (the pick, Auto included, is remembered; with Train station the only kind left, Auto falls back to it). First match
  wins: track under the pointer (a train station, or a tram stop where no train track is within 4 px of the nearest), a
  bus route or busway (a bus station, beside the route or busway as the bus station's own snap puts it, never beside
  another road) [T-5570], a shore the Port station would take, by its own check and reach, with or without a ferry route
  (a port) [T-5593]. "Under the pointer" is the station tool's reach for track, 15 px (for a route at most 400 m). With
  none of these, no ghost or tag shows and a click places nothing, with no message, also where the map for the shore check
  hasn't loaded: open ground and a road no route runs on take the kind picked by hand. The ghost is that kind's, and the tag's trips row starts with that kind's toolbar icon (T-4135).
  A click, tap or the touch bar's confirm finds the kind again by the same rule at its own spot, and a zoom with the
  pointer still finds the ghost's again, so the two never disagree; with trams unticked in the gear their track is not
  seen. Auto keeps its own station length (`build.autoPlatform`, starting at the train length, stepping 1 to 20 cars) and
  applies it to every kind of station placed on Auto, held to each kind's range; picked kinds keep their own lengths [T-8164].
  Auto never starts an open-ground station.
- How a new station is named: [track-and-service.md](track-and-service.md) 6.1. A double click on
  the name in its inspector renames it.

## Crossovers

[T-338, T-733, T-1688, T-3974, T-5121; rules in [track-and-service.md](track-and-service.md) 6.1] There is no crossover tool. The game lays the crossovers lines need unless Auto-build crossovers is off; the player draws any other crossing track between two pairs where
lines should change over, or draws single track between any two tracks of a 2–16 track bundle (adjacent or non-adjacent, spanning plain joints or existing crossover nodes, including scissors / double crossovers), bounded by the track kind's minimum curve radius [T-3974, T-5121]. A crossover that crosses intermediate tracks of its bundle or another crossover (scissors) creates per-track flat-crossing conflicts only on the crossed tracks (leaving uncrossed tracks unaffected) and shows the flat-crossing X mark at each diamond intersection [T-5121]. A crossover an old save holds loads as two plain pieces of track limited to 50 km/h (T-3974), selected, constructed and
removed like other track. Tram track takes crossing track as rail does [T-3575].

## Deleting

[T-096, T-244, T-338; `game/remove.ts`] Hovering shows what a click removes: a stretch of track
drawn red (one piece of a drawn route), a station or a
flyover ringed, its name by the cursor. The red goes with the pointer leaving the map or the tool
changing by any route, and a delete's late reply does not draw it again under another tool [T-1872;
`clearDelHover` in `map/toolDelete.ts`]. On track, the station and the stretch come from the same
`TrackApi.delete_stretches` row [T-8133]. In All tracks, pointing at a platform picks its station,
even across a joint, out to the actual cut or the end of a short stub. Between two kept stations
the pick changes halfway between their middles. A bare track beside a platform goes alone, including
at a joint. A siding under a station box still goes as track. With stations hidden, the neighbouring
track stretch goes instead. If only the station's own track remains, nothing goes and the tag says why.
On a piece with an interior station, a gap too short to cut beside a station belongs to that station.
Between two planned branches such a gap goes with the next stretch.
**Keys** [T-2797]: with the Select tool's pick, Delete or Backspace removes it; with track or a station selected and no tool on,
Delete or Backspace is its Remove button; with nothing selected, Delete picks the delete tool; while drawing, Delete takes the last segment back like Backspace. The red, and the length by the cursor, are what the click removes as the
track model plans it [T-4870, T-5123, T-5164, T-5232, T-7763; `TrackApi.delete_stretches`, sharing `plan_removal`'s cut loop]: a track with a platform keeps the platform plus a 4 m stub (for both node stations and anchor stations), while a track without a platform goes straight through (anchor checks are scoped per slot). The Delete tool's bar (`DeleteBar` in `ui/ToolBar.tsx`, `deleteMode` in `game/ui.ts`) switches between **All tracks** (default: every track in that segment) and **One track** (only the single track under the pointer); holding **Ctrl** temporarily flips between All tracks and One track (one-track mode skips flyovers, buses and buildings, and the track under the pointer is its pick even at a station [T-5430]; zoomed out past the station boxes a station dot is the pick before any track, in both modes [T-6168]: on the station's own piece it takes the platform along while the station keeps another (`TrackApi::delete_station_track`, `through_station` in oneway.rs); on the last platform or on a platform past a joint, the click picks the visible station, T-5232, T-8133), while holding **Shift** skips confirmation everywhere. The hover asks `TrackApi.delete_stretches` once per piece and world version (via `map/askSim.ts`) for all stretches along the piece in 2D plane fractions, including cuts at stations and (on pieces with a station inside) planned branches and crossovers; on track without a station inside the piece, the whole piece is drawn red at once and narrowed when the answer lands, while on a piece with a station inside the old red stays until the answer; a removal the track model refuses shows no red, the tag saying why. Blueprint is
removed at once (undoable; [T-2763] a piece no line runs over and no station touches skips the line-effects question to the clock worker); anything constructed only after a yes in the confirmation dialog
("Remove 1.2 km of built track? Nothing is refunded." with Remove and Keep; Esc is Keep). The
inspectors' Remove buttons and the Select tool's Remove ask the same way. Track and stations leave the screen at the click (or
the yes) [T-4146; `map/stationAhead.ts`]: a line the station ended loses that stretch at once, other lines' new
ways follow when the worker has applied the removal, and a refusal brings it all back. **A big delete asks
too** [T-1649; `isBigDelete`, `removeQuestion` in `game/remove.ts`]: more than 50 km of track, or a
tenth of the network's, whichever is less (never under 5 km), blueprint or built, in the same
dialog, worded "Delete 4,499 km of built track? Nothing is refunded." with "Delete track" and "Keep
it"; the lines it breaks are listed under it, the first five then "and 104 more lines". Removing
built track and stations is undoable (one undo brings track, stations and lines back, free);
the question for lines' effects runs a trial removal that is rolled back whole, whatever problems
the saved track already had (`TrackWorld::restore`). A removal that changes a
line asks too, built or not [T-859]: a row per line under the question, its bullet then what
happens ("subway 4 will lose its stop at Nevins St and stop running until you fix its route."),
from the track model's trial of the removal (`TrackApi.removal_report`). Train lines are removed from the
line panel. A bus route under the pointer, where no track is, is removable too [T-1513]: the tag says
"Remove Bus 3", a planned one goes at once with its line (undoable), a constructed one asks first
("Remove Bus 3? Nothing is refunded."). A removed station's two pieces of track become one where they simply join
([track-and-service.md](track-and-service.md) "Lines", T-1299).

## The Select tool

[T-333, T-815, T-829; `map/blueprintBox.ts`, `game/blueprintPick.ts`, `ui/Blueprint.tsx`
`BlueprintBar`] The Select tool (a dashed box icon) picks several pieces at once to disable,
re-level or remove them. A pick is of one kind (Anita, T-829): one that holds any blueprint takes
only blueprint, track and stations; one with no blueprint takes constructed track and constructed
stations. Disabled blueprint is left out by Construct and the blueprint total, and drawn grey
([ui-map.md](ui-map.md) "Lines and track"). It is a tool of its own because a plain drag on the map
is the pan and Shift+drag is MapLibre's zoom box, so a box needs a mode.

- **Modes** [T-4330, Anita's design; `ui/ToolBar.tsx` `SelectBar`, `game/ui.ts` `selectMode`]: the tool's bar at the
  top centre, the station bar's look, holds three icon buttons, the choice remembered in the browser. **Blueprints, or
  built track if there are none** (a track icon in the blueprint blue): the rule above, the default. **Built track
  only** (a grey track icon): every pick (box, click, Shift+click, double click) keeps only constructed pieces, so
  blueprint in the box or under the pointer is passed over. **Demand bubbles** (the purple bubble icon): a left drag
  draws the demand box at once, as Shift+drag does while plain selecting (a plain drag replaces the bubbles
  selected, Shift+drag adds or takes the far ends, as there); a click picks the bubble under it, Shift adds, a click on
  none clears; a finger pans and a tap picks. Picking a mode drops the pick it would not make (all of it for Demand
  bubbles), and Demand bubbles turns the bubbles on as last shown when they are off. While the tool is on the
  selection bar sits under the bar (on a phone, over it).
- **All tracks or One track** [T-5542; `game/ui.ts` `selectScope`, `oneAsked` in `game/blueprintPick.ts`]: the same
  bar's two buttons, as the Delete tool's (not in Demand bubbles), remembered in the browser. **All tracks** (default)
  picks as below. **One track**: a click picks the one track under the pointer at once (clicking it again keeps it),
  a double click traces that track (Shift adds it), a tap or a first Shift+click takes that track. Holding Ctrl (Cmd
  on a Mac) flips between the two for a click or double click. Plain selecting has no bar but follows the same
  setting (T-5553, her 12-06), Ctrl flipping it there too, for what a track click takes; whether a line drawn on the
  track is picked first is the view's (ui-map.md "Picking"). With one track picked there, Shift+click spans along that
  track's rail across piece boundaries (`trackPathTo`). The
  map shows exactly what is picked: the picked track, one track or parts of a piece only there, is drawn selected with
  everything else muted, with no mark (T-5735, T-5748, `selEdges` in `main.ts`, ui-map.md "Picked"), and in One
  track the pointer's hover lights no whole piece (`hotEdge` in `main.ts`).

- **Dragging the pick** [T-475]: a left drag that starts on picked track or within 9 px of one
  of its nodes (a grab cursor there) moves every movable node of the pick by the same offset,
  previewed as a node drag is: the nodes a box held inside it (T-1898, Anita: "only move the
  waypoints that are in the selection box"; `BpPicked.nodes`), and for pieces picked by a click,
  a double click or Shift+click both their ends; picked stations. A
  piece with one end outside the pick stretches to follow. Track between two moved nodes keeps its shape; track to a node that stays bends as in a node
  drag (`TrackApi.move_nodes`). One undoable edit. A press there without a drag is a click.
  While the tool has a pick, every movable node of it has the white square of a draggable point
  (from zoom 9), and the squares move with a drag [T-1869]; the drag shows each curve's speed
  label on the previewed track and, where it cannot be moved, why, as a node drag does.
- **Left drag** elsewhere draws a box. It picks the track with both its ends inside it (T-2019,
  Anita: only "track segments that have both their endpoints in the selection box"; a piece the box
  only cuts across is not picked or highlighted, so the pick is what a drag moves) and the stations
  inside it (stations only from zoom 9, where they are drawn; a junction goes with its track, never
  on its own), blueprint if the box holds any, else constructed; the pick follows the box live.
  **Shift+drag adds** to the pick, and the sum keeps one kind by the same rule (constructed pieces
  drop out once any blueprint is in). A click picks the piece under the pointer (a station first,
  blueprint over constructed), a click on nothing clears the pick. A piece that is constructed or
  removed leaves a blueprint pick.
- **4 tracks picked whole** [T-3950; `map/trackPick.ts`, notes/T-3444-design/03-tools.md "One rule all tools share"]:
  every tool that picks track by the pointer (the Select tool, plain selecting, the track hover's count icon) asks
  one rule: given the piece under the pointer and the point, "whole" is that piece and, for each other slot of its
  bundle (T-3949), the piece nearest the point within 15 m (the sim's "level with"), built as the clicked piece is.
  A click picks each piece from end to end through all its stations [T-6440]. A click on track that is already the whole pick narrows it to the one track under the
  pointer, on any count (the track of the piece drawn nearest the pointer, a piece of 15 as one of 2; T-3956, T-4847),
  and the next click picks it whole again. Under a line, plain selecting's repeat click goes line, the whole, the one
  track, then the line again.
  The map highlights only the track picked, on its own track (each track of a piece of more than two picked whole).
  On a stretch the bar shows the widest selected piece. The minus beside each plus fades the outer arrow on
  hover and takes one track off that side of the widest selected pieces on click. The pieces stay selected.
  The minus is hidden on single track. It uses Remove's confirmation and Shift-click shortcut [T-7387].
  The bar's **track picture** (`ui/TrackPicture.tsx`, `game/oneTrack.ts`) shows the place's tracks as short strokes
  from its north side (west for north-south track), in the order they are drawn across the place, red where trains head east (north), blue the other way, grey both
  ways, each with a small arrowhead at the end its trains head to (both ends two way; T-4848), the picked ones bold; a
  click on a stroke follows that track through the selected pieces until the track count changes or the trace ends.
  Until the next edit or undo, another arrow follows its track within the original selection and clicking the picked arrow again restores that selection, including any stations [T-7387]. Right-click flips a one-way track or turns a
  two-way track one way (taking the way its one-way neighbours agree on, R65 [T-6135]); Shift-click toggles one-way and
  two-way; Alt-click (Option-click on Mac) makes a set track automatic again. With one track of a double picked, Remove
  takes that track alone (`TrackApi::delete_tracks`, by slot, on any count; T-4797): a double becomes single track running the other track's way, set as the player's, joined to that track at nodes of double track, and staying at that track's offset (`TrackRec::off`, T-5006); a piece of 3 or more keeps the other tracks' keys, ways and joins, and a station across it keeps its surviving platforms by key; its lines take
  another way through their stops, or show broken when they have none. Changing direction on a picked
  stroke acts on the picked tracks with single track's question, notice and spread (T-4038,
  `setTrackWays` in `game/oneWay.ts`). A double click picks the
  runs of all the tracks there; on track that was already the pick there (whole, or one track of it) it **traces the
  track under the pointer** instead [T-3957; `traceAt` in `map/trackPick.ts`, `TrackApi::trace_track`]: that track
  of every piece out to the nearest branch points both ways, through stations (single track: its pieces). Which one
  is decided by the pick before the double click's first click, so nothing waits on a timer; plain selecting does
  the same. The panel of a traced track sums its length; Remove takes that track on every piece in one edit
  (`delete_tracks`). **Shift+click with tracks picked** (one, or traced) adds the same track along the shortest way to
  the piece clicked, whichever of its tracks is under the pointer [T-5542; `trackPathTo`]: through stations, joints
  and junctions, on to a piece of as many tracks that carries straight on, in the same place from the left, never past
  a loose end, so the bar's track picture then changes the whole span's way at once. Where that track does not get
  there (another track count, no connection, a detour as in "Runs") it adds the clicked track alone; a clicked single
  track follows "Runs" and the pick becomes whole pieces. Shift+click and a finger's tap otherwise add or take out
  all the tracks of a place. The Delete tool removes the segment under the pointer, which ends at stations and, on a piece with a station inside it, at planned branches and crossovers: its bar picks All tracks (default) or One track, holding Ctrl temporarily flips between the two (One track takes the track under the pointer where possible, as described in Deleting), and Shift skips confirmation [T-4871, T-5123, T-5164]. The Delete key
  with 4 tracks picked removes them as the bar's Remove does.
- **Runs** [T-1680; `runOf`, `pathTo` in `game/blueprintPick.ts`]: by default a double click on track picks
  its run, every piece out each way to the next junction or track end (through stations and
  joints where only two pieces meet, and past crossovers, which make no junction and are picked alone),
  stopping where built track meets blueprint; with Shift held it adds the run. Shift+click on
  unpicked track adds it and the shortest way there along track
  of the pick's kind (by length, from any picked piece's end); with no such way it adds
  the piece alone, and so does a detour [T-3746; Anita, 2026-11-19: "add only the clicked piece when way around is a
  big detour, no key for "just this piece""]: a way more than 3 times the straight distance from the clicked
  piece's ends to the nearest end of a picked piece, plus 2 km (a parallel line joined only at a terminus). A
  Shift+click on a picked piece or station takes it out; Shift+click on a
  station adds it. The same rule holds while plain selecting ("Shift+click while plain selecting" above). The
  tool's hover says so. A finger's tap adds or takes out one piece as before.
- **Right or middle drag moves the map** while the tool is on; the wheel and arrow keys work as
  always. The map's own left drag is off for the tool's time.
- **The selection bar** [T-353; `BlueprintBar` in `ui/Blueprint.tsx`] sits at the top centre of the
  map while anything is picked: with the tool, and while plain selecting after a click on track, blueprint or
  built [T-2283, T-3746], or a Shift+click (above); the click opens the track inspector, which only informs, and
  the bar is the one place its controls are. On a map column over 1350 px it sits on the demand buttons' row,
  clear of the status tag [T-349]. It sits beside the station buttons at 821–1350 px and beside search at
  820 px or less [T-6344]. It appears and goes in one step. It is the pick's inspector: "N selected" (its hover says blueprint or
  constructed and lists track and stations), the picked track's total length (its hover: "Length of the selected
  track", then the picked track's upkeep a day, once built for blueprint [T-3746]), and the
  actions in two rows [T-7067].
  Top row: count, length, the track picture (with a + above and below whenever one whole place or one unbranched stretch is picked — a double-click, or Shift-click or box pieces running through each shared node, single track included, with stations and crossovers left out when finding the stretch — adding a track along every segment of it on that side as blueprint, on built track too, paid on Construct, with its price in the hover [T-4024, T-4085, T-7067, T-7157]), the seven level buttons tinted as in the track bar (the one all the picked
  track is on solid), coloured mode icons (`ModeIcons`) for **Regular**, **High speed** and **Tram**
  [T-1898, T-3108, T-7067; `kindPicked`, `TrackApi::set_edges_kind`] (the kind all of it is solid, none when
  mixed; High speed's hover gives its name and 1.5x price): every picked piece to that kind in one
  undoable edit, free, by the rules of Rebuild below: stations all on tram track are cut to a tram stop or back
  and lines become tram or train lines by their stops, with the new kind's dwell and turnaround (T-3889: rail and
  tram join, so any part of a stretch changes). Pieces the track model refuses (a curve
  too tight for trains, track under a train line) stay as they are and are counted in the message as for
  elevation ("3 of 5 pieces set to high-speed track. 2 could not change."). A level or kind picked here
  (its key too) becomes the track tool's as well, as if picked in the track bar (High speed with its top design
  speed, Regular with the speed before it), so the next track placed is laid the same way [T-2474]; a level
  no picked piece could take leaves the tool as it was. Then Add a point, the speedometer icon for **Speed limit**, and **Copy** ([below](#the-select-tool) "Copy", with `Icon.copyToSave`).
  Bottom row: **Construct** with a wrench and one price for the selected blueprint stations and track, disabled ones included (on built pieces only the tracks added, even when one track is picked). The price is red if short of money. The hover reads "Construct for $77M (C)" and the Build tab drops its C while this button shows [T-7431, T-6172]. Then **Rebuild** with a wrench for built track, **Enable** (when any picked blueprint piece is off) or **Disable** (when none is off; one button matching the E key, T-2338, T-7067), and **Remove** (key Delete or Backspace). Clicking empty map or pressing Esc clears the selection. E acts on the pick with the Select tool only, so
  while plain selecting Disable's and Enable's hovers name no key [T-2397]; Delete and Esc act in both [T-3746]. While any blueprint is disabled, whatever the tool,
  the Build tab shows beside the blueprint total, in small muted type, what the disabled pieces would cost ("$1.54B
  disabled", "$0 disabled" when they cost nothing; hover: the pieces and the exact sum, left out of the total, then "Double click to enable
  them all", which switches every disabled piece on in one undoable edit) [T-1296, T-1420].
  The Construct all quote gives the value left unbuilt after trial construction, so laying a
  crossover again doesn't reduce the disabled price [T-7342].
  Disabling and enabling are one undoable edit each (Ctrl+Z). Esc clears the pick, then leaves the
  tool; leaving keeps it for plain selecting, and picking the tool keeps plain selecting's [T-3746]. Every tool bar and the selection bar are capped at 640 px wide (keeping
  260 px clear each side of the map, wrapping onto more rows where the map is narrower [T-841, T-7067]). On
  a phone ([ui-panels.md](ui-panels.md) "Narrow screens") it sits on the map's bottom edge instead,
  the map's whole width in one row, every button 36 px at least: the tool's icon before the count, one elevation
  button showing the pick's level that opens the seven above the bar, and the actions as icons with their hovers;
  the row scrolls sideways when it holds
  more than fits [T-3746: the bar is the track's only controls].
  It sits under the tool notes that share the corner [T-1263].
- **Speed limit** [T-3525, T-7067; `PickLimit` in `ui/Blueprint.tsx`, `usePieceLimit` in `ui/inspector/PieceLimit.tsx`]: the
  limit for every picked piece, blueprint or built, free and at once (no Rebuild); one piece included, with the tool or plain selecting (T-3746: the track panel only shows it). A speedometer icon toggle (hover "Speed limit"), on while any picked piece has a limit, opens a stepper beside it (steps of 10 km/h, 40 up to the
  highest top speed in the pick) showing the speed all the picked track runs at (its limit, else its kind's top),
  "Mixed" when the pieces differ; from mixed a step down starts from the slowest piece and a step up from the slowest
  piece still under its own top (`nextLimit` in `game/pieceLimit.ts`), so a piece at its top never holds the rest
  back. Each step sets every piece to that speed
  in one edit and one undo; a piece whose top speed it reaches or passes has no limit. The toggle off takes every
  limit off. On the phone's one-row bar too [T-3746].
- **Level** [T-815; `TrackApi.set_edges_level`]: a button puts every picked blueprint stretch
  on that level, one undoable edit: each piece's corners, and every node all of whose track is picked (a joint, a
  loose end, a
  junction, a blueprint station with its platform), so a picked run has no ramps at its joints. A
  node with other track keeps its elevation and the picked piece ramps to it inside itself (straight or with corners),
  except a blueprint
  station: it goes with the pick and ramps on the blueprint track beyond it (T-3241,
  [track-and-service.md](track-and-service.md) "Rebuilding constructed track"). Pieces that cannot
  change are left as they are: a piece with a constructed station on it at another
  level (construct the track, then rebuild), a piece with no room for its ramps to staying ends, and pieces the track model refuses
  there (a ramp with no room, a crossing between levels); those are tried group by group (pieces
  joined through moving nodes), then a refused group's pieces one by one with their
  ends kept. The message says how many changed ("9 of 12 pieces set to level +1. 3 could not
  change."), or that none could. The phone bar's one button's hover is the level's name ("Viaduct"),
  or "Level of the selected track: mixed".
- **Rebuild** [T-3059; `game/rebuild.ts`, `TrackApi::rebuild_quote` and `rebuild_pieces` in
  `sim/src/track/wasm/rebuild.rs`; one piece clicked too, T-3408, T-3746]: a pick of built track and
  stations has the same level buttons and Regular / High speed as a blueprint pick, plus **Tram** (T-3088, the
  track tool's word), but they only choose (the chosen ones are solid; nothing is chosen at first), and a
  **Rebuild** button (wrench icon and word) spends: it is greyed until a choice is made. The track and the
  stations keep their ids, so every line keeps its stops and path, stations keep their names and upgrades, and
  nothing is deleted. The level is set as for blueprint (corners, and every node all of whose track is picked; a
  node with unpicked track keeps its level and the piece ramps to it), and the track type for double track only;
  rail made tram takes its stations (cut to 80 m tram stops where all their track is tram) and lines (tram lines once they stop at a tram stop) with it, and tram made
  rail the other way. Every station on the picked track takes the new level, picked or not, and one at an end of
  the pick ramps on the track beyond it, outside the pick (T-3241, the rule in
  [track-and-service.md](track-and-service.md) "Rebuilding constructed track"): that stretch is drawn in the
  pick's band as far as it changes, even when selecting normally, and counted in the hover's length, the
  question and the price. A piece the track model refuses (no room to ramp inside it to an end that stays,
  a crossing, a curve too tight for
  trains, track under a train line that would then run on tram track, one side of a station only) is **refused**: the quote names it, the map outlines it in red over the pick's band,
  and the hover and the question count it ("3 of 12 pieces can't change"); it stays as it was, and the rest
  ramps to it (T-3087). While choices stand, the changed pieces are drawn on the map at their new track type
  and level (T-3060; `TrackApi::rebuild_quote_looks`, `game/pending.ts` `setPreview`): a piece that would end on a ramp keeps its
  look until rebuilt, and stations are not redrawn. When nothing can change, Rebuild asks nothing and says why (the track model's refusal, such
  as "Trains can't run on tram track."). The price is the full price of the changed track, of the
  stations whose level or type changed (picked or not), and of any new or changed flat crossings on built track, built new at the new settings, with nothing back for what was there
  (Anita, 2026-11-10: "full new price, that feels more fair"); trains the longer round trips need are bought as
  for any edit. The hover shows the length and what it becomes, then the price; the question
  ("Rebuild 3.1 km of built track and 2 built stations to level +1 for $412M? Nothing is refunded for what
  is there now.", Keep or Rebuild) comes before anything is spent. The edit is final and clears undo, like
  Construct, and waits for terrain, water and road tiles as Construct does. The notice says how many
  pieces were rebuilt ("9 of 12 pieces rebuilt to level +1. 3 could not change.").
- **Remove** [T-829, T-6441; `TrackApi.delete_pick`]: everything picked goes in one edit, along with
  any stations (or platforms on the removed tracks, and bus stations beside selected busways) standing
  on the selected track, and the nodes left bare. Blueprint goes at once (one undo) unless it is big
  (above) or takes a built station; constructed asks first, as for one piece ("Remove 3.1 km of
  built track and 2 built stations? Nothing is refunded."), and one undo brings blueprint back.
- **Copy** [T-1447, Anita's design; `game/clips.ts`, `TrackApi::clip` and `paste` in `sim/src/track/wasm/copy.rs`;
  notes/T-1447.md]: an icon and word in the bar's top row, for either kind (hover "Copy selection into another save as a
  blueprint"), opens the saved games panel as Copy to another game ([ui-windows.md](ui-windows.md) "Card actions"). The
  picked track and stations, with the lines wholly on them, are added as blueprint the next time the game picked there
  opens in this browser: one undoable edit, where they were on the map, then made the pick with the map moved to them
  ("Blueprint added from "Tokyo"."; "3 pieces could not be added." for what the game refuses there). Built track
  arrives as blueprint, so it is paid for when constructed there. What copies: [architecture.md](architecture.md)
  "Copied selections".
- Disabled is a state on the piece, saved with the game ([track-and-service.md](track-and-service.md)
  6.4). A selected disabled blueprint track says "Disabled" under "Blueprint" in its inspector
  (hover: "Will not be constructed unless enabled") [T-821, T-1242]. The piece's own Construct button (track and station inspectors) and a line's Construct build
  it anyway, which clears the state.

## Reshaping blueprint

[T-064, T-071, T-092, T-093; `map/edgeEdit.ts`, `map/nodeDrag.ts`; rules in
[track-and-service.md](track-and-service.md) 6.1]

- **Only what is selected has drag handles** [T-5696; `handleRule` in `map/dragHandles.ts`] (Anita,
  2026-12-07: "its too easy to accidentalyl drag blueprint track around"): with the select tool, the
  ends of the selected track, the selected junction or station, and the points of a pick of several
  blueprint pieces. Anywhere else a drag on blueprint pans the map and a click selects.
- With the select tool, a selected blueprint stretch shows its corners as small diamonds
  [T-2977], colored like the squares. The cursor is a grab cursor over a node or diamond
  that can be dragged, and a grabbing one anywhere while dragging [T-474]. A draggable node takes the drag
  over a demand bubble. A click on a node's square (drawn over the bubbles) acts on the point, never
  the bubble [T-486]; a click on a blueprint station under a bubble selects the station, as for any
  station [T-1515].
  A draggable track end, corner or junction without a station shows a
  white square [T-416; `map/endMarkers.ts`]; a
  junction with a fork badge (flat junction marks on) has no square, the badge is its handle [T-663].
  A drag previews the new shape, each track drawn where the edit lays it, with each curve's speed (or why not); letting go is one
  undoable edit, Escape puts it back.
- **Adding a point** [T-6533, `TrackApi.add_point`]. Press P with or without a selection, or use Add point
  in the selection bar. Click at the white square on blueprint or built track, or tap once. A selected
  piece under the pointer takes priority. A missed or refused click leaves the tool on. Esc or the cross
  restores the pick. Success returns to plain selecting with the piece picked. The new point can be
  dragged immediately. One undo takes back the drag and another removes the point. By default a double click on track only selects [T-5541].
  With “Double click on track to split it” on in Settings under Game, a mouse double click on built or
  blueprint track adds a point as P does, both with Select and with no tool [T-7825]. Shift keeps the
  stretch selection. Station clicks, following trains, selecting or editing lines and touch are unchanged.
  A mouse double click never zooms the map. A finger's double tap still zooms with no tool. The track tool's double click ends a run.
- **Platform ends** [T-1869; `map/dragHandles.ts`, `map/nodeDrag.ts`]: with the select or track
  tool, from zoom 14, where platforms are drawn, both ends of a blueprint station's platform have a
  square (with the select tool, only while the station is selected). Dragging one moves the station as dragging its node does, by the pointer's move, so the
  end stays near the pointer (the platform then follows its track). It previews, commits and
  cancels as a node drag does, and takes a press over a demand bubble [T-486]. A node within reach
  comes first. Any node drag keeps the design speed (a set radius stays set and an auto one is
  laid out for the target max speed, T-1898; [track-and-service.md](track-and-service.md) 6.1);
  curve speed labels show on curves under 5,000 m, and on high-speed track on any curve holding
  trains under 320, its speeds counted up to 320 there.
- **With the track tool** [T-734, T-1811] the same node drag works on every blueprint node, nothing
  needing to be selected, its squares shown: a press on one
  that moves 3 px or more drags it, and a press that
  moves less is the click that places or branches track as always (no hold time). Constructed nodes
  are not grabbed. A route being drawn
  from the dragged node is dropped when the drag lets go; a route from another point carries on.
- **The track inspector** [T-1669, T-3746; `ui/inspector/TrackInspector.tsx`] informs and has no controls of its
  own (Anita, 2026-11-19: "we can have the controls only show in the selection bar at the top. if 1 piece is
  selected, or if many pieces"): a click on track while plain selecting opens it and makes that piece the pick, so
  the selection bar ([below](#the-select-tool)) shows above the map with every control for it. The title names the
  track: Double train track, Single train track or High-speed track [T-817, T-7972], or the tram kinds, and "4 tracks"
  for 4 tracks picked whole, whose cost, upkeep, speed limit and lines are all of them [T-3950] (its hover,
  not on touch: "Shift+click to add to selection.", since the gesture has no control); under it the
  length, kind and level, "Blueprint" and "Disabled" while they hold. A **Top speed** row gives the track's cap,
  160 km/h or 320 on high-speed track (the tram kinds' 60 and 75), its hover saying which trains run up to what while
  no limit is set [T-817]; with a limit set, a **Speed limit** row gives it [T-3405; `ui/inspector/PieceLimit.tsx`];
  then **Curve speed limit** or **Ramp speed limit**, whichever holds trains under the kind's top speed, and no
  row where neither does [T-7972; `SlowestRow`] (one track picked has no Top speed row above, so it says Top speed
  then; a busway's one track shows the busway range instead); a busway's Top speed is a range, in town and in open country. Then Cost to construct and
  Upkeep with its hover. Then the lines here (one track picked or traced has them too: the lines that run on it [T-5690]; a busway lists the bus lines routed along it [T-7169]),
  each opening its line, and with none a **+** for a new line from the
  stations on it [T-1669]. On a busway **+** opens the bus tool. It stays for what the bar cannot hold: the lines through the piece, its speed limit, its
  cost and upkeep. It has no corner list and no curve radius: corners are dragged on the map.
- **One piece in the selection bar** [T-3746, T-2283; `BlueprintBar`, `PickLimit` in
  `ui/Blueprint.tsx`, `TrackPicture` in `ui/TrackPicture.tsx`]: the bar's controls work on a pick of one piece as on many: the levels, track type,
  Rebuild for built track (its choices dropped when a click picks other track; one grown or cut by Shift+click keeps
  them), Disable and Enable for blueprint, the **Speed limit**
  ([below](#the-select-tool) "Speed limit") and Remove. On single rail track the track picture's
  direction actions apply to the picked single-track pieces. Each spreads along the track to the nearest
  junctions (T-3957, [track-and-service.md](track-and-service.md) 6.1). When it went
  past the pieces picked the notice says how far: "Set one way for 1.7 km, out to the junctions." ("Reversed 1.7 km
  of track, ...", "Set both ways for ...", "Set the automatic way for ..."). Any pick containing track adds **Add point**
  (hover "Add a point to split a track segment (P)"). The same **Construct** button prices and builds the blueprint in the selection, one piece or many.
- **Shift+click while plain selecting** [T-3746; `selectAt` in `main.ts`, `BlueprintBox.shiftClick`]: with anything
  picked, Shift+click adds to the pick by the Select tool's own rule (the track between, a station, a picked piece
  taken out; [below](#the-select-tool) "Runs"), a line on the track or not; a Shift+click on nothing pickable keeps
  the pick. Down to one track piece its inspector opens again; more than one selects nothing and the bar alone
  holds it, the inspector listing only the lines on any of its pieces under "Lines here", each opening its line, no
  **+** [T-5693; `PickedTracksInspector`]. A Shift press on track or a station then is a click, so MapLibre's Shift+drag zoom starts only off them.
  A plain click on anything drops the pick (track clicked becomes the new one); Esc drops it and
  close the panel; Delete removes selected track as the bar's Remove does. The
  pick carries over when the Select tool is picked or left, either way (one track piece then opens its inspector, more
  their lines); any building tool clears it. A finger has no Shift: a tap selects one piece as before.
- **The junction inspector** [T-031, T-080] draws the junction as a small diagram with its moves,
  says in plain words that it is flat, and offers "Construct a flyover" (built junction) or "Add a flyover" (blueprint), a button under its header, with its price and the waiting
  it saves ([track-and-service.md](track-and-service.md) 6.2), where
  the flyover offer is left out [T-391]. A junction's capacity tag opens it.

## Making and editing lines

[T-109 to T-112, T-233, T-237, T-239; `map/stopMarkers.ts`] A line is made from the Lines tab
(New line, name it, click stations; [ui-inspectors.md](ui-inspectors.md)) and its stops edited from
the line panel (Edit stops). Map clicks price every insertion slot on the one cycle router (`choose_runs`,
`route_existing` + `line_cycle_cost`, else the proposer's cycle with the crossovers it lays (`propose_cycle`)),
keeping the existing stop order and picking the shortest routed cycle time in effective seconds (T-5685).
What the pointer is on is worked out once, for the hover and the click alike (`aimAt`, `map/lineTool.ts`, T-7781). The first
of these that is there: with a list row's add button on, only what that button adds; on an exact line with Shift, track; a
platform circle or a station's marker; a waypoint's dot; a proposed crossover (without Shift); a station as drawn; with
Shift, track. It gives the one edit a click there sends, and the hover runs that edit in dry mode (`editPath`, `wasm/click_path.rs`;
`platformReach` for a circle). When the answer arrives, a ghost band follows the tracks the line will use
after that click — both ways, turn legs, terminal alt platforms, and any track the click would lay — drawn on each
track's middle. A refusal draws nothing. The band clears on leaving the marker or clicking it and stays off until the
pointer leaves a clicked marker or circle. Shift over a station draws none, as whether it can be one way takes a whole route
search; nor does a list row's add button, as the line can have to double back from there, which can take a minute to work out;
nor does dragging a waypoint, touch or a right click. Pressing or releasing Shift updates the preview on the next pointer move.
For edits covered by R77, the game
then puts the whole list in the quickest order found in that same undo step. Hover skips this step (E25).
End the line here keeps the selected station at the end.
Ties within 0.001 s in
`choose_runs` keep the player's click order first (a stop clicked after the last stop goes after it), then pick the
position where the stops lie closest together along the path (`stop_spread`, T-1674, so a station on a stretch run out
and back past a reversal is served on the pass leading on to the rest of the line), then the first candidate priced
(`slot_orders` tries open-line append first, then earlier slots in run 0 ascending, then prepend, with balloon stem
growth and reversed circle laps after, so a tie on a turned line's stem lands on the way-out half).

**Exact stops** (T-4896, T-3981, T-5122, T-5143, T-5416; `ExactStops.tsx`, `exactRows.ts`, `map/stopMarkers.ts`, `map/stopCircleLayout.ts`, `TrackApi::set_line_exact`, notes/T-3980.md, notes/T-3981.md, notes/T-5122.md, notes/T-5143.md, notes/T-5416.md): while a rail line's stops are
edited, or while it is on exact stops, the Stops heading has a **Use exact stops** toggle (hover "Specify each stop and
platform in order; stops you click stay on their platform"), one edit (`lineExact`) and one undo each way, which keeps the route.
Turning it on pins every stop and can reduce turning room. Turning it off makes every stop Auto. Every rail line carries its runs' stops
(`LineStats.visits`, `line_visits`, seven numbers a stop, the last 1 Pinned / 0 Auto / 2 Any); only an exact line lists them as
rows. An Auto stop's number in the list is italic with a dashed underline and its lit platform circle has a dashed ring
(hover "Platform chosen automatically; it may move when the track changes"; a Pinned one "You chose this platform"). An exact line keeps its stop order, takes manual clicks only (no implicit
auto-added opposite-direction stops when extending past a terminus, no auto-picked opposite-leg stations, no auto-added
loop passes), and its list is a plain numbered list in running order (`line_visits`): the way out, then the way back,
each simple terminus counting as one stop (the far turnaround and return to the start terminus merged), a stop a run
goes by left out; a stop's boardings (both ways') on its first row when not editing; no related lines, flat junction marks, or times.
While editing exact stops (T-5143), **Boardings today** and per-row boarding counts are hidden to make room for two per-row buttons: **Add a waypoint after {name}** (next click on track places a waypoint) and **Add a stop after {name}** (next click on a station or platform circle inserts that stop after the row via `addExactStopAfter`); Escape or clicking the active button again cancels. While editing an exact line's stops (open or loop), the map shows a circle per
stop point automatically (clicking one on a loop adds the stop inside the lap arriving that way, or grows a balloon's stem past its end) — on `by_track` multi-track stations, a circle per platform shows for each way its track runs, plus at the line's end any platform trains can turn into (one per direction on two-way track, paired outward `< >` along the track; clicking a stop never changes a track's direction; a Spanish station's two platform edges on one track share one pair). At through stations, a one-way track running against the arrival shows a dim circle for that direction unless a turn makes the platform available. Hovering or clicking it shows "One-way track runs the wrong way". Clicking it leaves the line and track unchanged. Hovering any other platform circle (on or off) runs its click in dry mode (`platform_reach_at` with `path`) and draws the same track-by-track ghost band; a refused circle draws nothing. Platforms used by another rail line show small gray line symbols and a direction arrow (`line_platform_users`), while the opposite-direction circle is grayed out (allowed but discouraged, hover "Used in the opposite direction"). Circles are anchored
on their tracks and appear from zoom 12.5 at every station, regardless of platform length or track count.
Below that zoom they merge into a numbered station circle. A single circle stays visible at every zoom.
Each track's pair alternates between two columns along the platform. The first pair sits toward the end
opposite side 0's direction (west at Niigata station 455). A lone track's buttons sit in the middle.
Across the station, each pair sits at least half a step beyond the previous pair. One step is the circle
diameter plus 4 px. The same spacing rule as the track tool's extend arrows spreads pairs only as far as
needed. Circles at stacked or crossing stations can also slide along the platform to avoid each other.
Circles are tinted by track level (`levelColour`, 25% on unchosen discs, 30% on chosen white rings) and drawn lower level first.
Chosen circles show the visit number(s) of the stops that light them (`line_platform_visits`) in the line's colour (`inkOn`) with a visible outside one-way direction chevron in the line's colour (a station clicked without a platform gets the one facing the way from the previous stop, chosen automatically until the line first runs).
Hovering a circle names its canonical track number (1, 2,
3...), direction and level ("Track 1, Eastbound, Level -1") and lights its station; Shift+click on a circle or
track places a waypoint. Switching back keeps the order until the next stop addition or removal (`set_line_exact`).

A **new line** (T-1899) is one from New line until its stop editing first ends (Done, Enter, Escape,
another tool or line). While it is new, each stop added or removed on the map sets its trains: high
speed when more than half its route's km is high-speed track, ordinary otherwise (a track's New line
button does the same for the two stops it starts with). The type is set before the stops in the undo
history, so an undo takes the stop back first. Setting the type by hand ends this for that line; a
line edited later keeps its type. Where markers overlap under a click, the line's stops win, then
stations the line's path reaches as it is, then the rest it can reach; on a new line, a station no
running line's trains stop at then wins over one they do. Cable stops on another blueprint count as served too.
With one cable stop, stations on the same cable win over other cables. Ties favor the higher marker, then the nearest.

**Stop editing mode** (Edit stops, New line, Copy line):

- The demand bubbles (local, inter-city, the airport and attraction badges) stay, at 35% and beneath
  the network, with no hover tags [T-2271]; the trip route, capacity tags, traffic widths
  and station circles go; the other lines and their trains are drawn at 30%; the edited line's trains
  stay full.
- A round toggle marker on every station with track, over everything (T-7246: a ferry port or BRT station has none,
  and a click on it as drawn says why the line can't stop there): a stop is a disc in the line's colour
  inside a white ring inside a dark one; other stations are hollow. Stations a stop can be added at
  without changing the line's path (on track the route passes over, or past either end on track
  the line can carry on over, T-237) are drawn on top at 80% of a stop's size, white inside a
  plain grey ring with none of the line's colour (T-476); stations reachable
  only by changing the route are 65% and grey;
  unreachable ones (no track joins them to the line) the same
  size and greyer. In the dark theme the greys are dark discs with lighter rings that fade
  into the land, the unreachable ones dimmest (CSS tokens `--mk-*`, T-543).
  While a station is in the blueprint, the white or grey part of its marker takes a light blue tint,
  including the ring around a stop. Individual platform buttons also take that tint for a blueprint
  platform or a platform on blueprint track at a built station. The station marker stays white or grey
  in that case. Away from the pointer,
  bulk tiers come from the clock worker reading the line's stored route and three track walks
  (`TrackApi::marker_tiers`, E25); on entering stop editing every station has its marker at once, the line's
  stops as stops and the others as the 65% grey one until the worker answers (T-7573), and after an edit
  the last answer stands with only the stops changed (T-648). A click on a marker adds or removes a stop and
  nothing else (T-3109, trains and trams alike): on a station that is no stop it is one edit (`toggleStop`): the
  worker fits the station in where `TrackApi::add_stop` puts it, among the stops it holds then, and never turns
  the line around a loop (`TrackApi::add_stop`, T-3140, track-and-service.md "Only the right click turns an end"); on a stop it
  takes out every visit of it (`toggleStop`), and a loop that loses its first stop closes again on its new first stop.
  A **shift-click** (T-3711, mouse only; `oneWayStop`, `TrackApi::one_way_stop`) adds the station as a stop served
  one way only, or makes a stop one way, or serves a stop so made both ways again (track-and-service.md "One-way
  stops the player sets"); its stop list row and marker show it as any stop served one way. On a one-way station
  (T-7764, `Network::one_way_station`) a plain click already adds it one way (and clicking a station standing in for
  another promotes it to its own stop), so a shift-click adds it the same way when off the line, drops a stored
  stand-in or keeps the quicker run when served both ways, and is refused (`OneTrackStop`) when already on the line
  in one run. The tag offers "One way stop" above "Click to add a stop" on a one-way station that can be added
  (dropping the shift-click line), "Shift click to add a one way stop" on other stations that can be added (not on a
  loop), "Shift click to stop one way only" on a stop served both ways of an open line with three stops or more, its
  ends too but for a half dot (an end trains can't pass is refused on the click, T-7496), and "Shift click to stop
  both ways" on one made one way.
  **Waypoints** (T-4929, T-4984; `lineVia`, `dropVia`, `moveVia`, `TrackApi::add_line_via`, `drop_line_via`, `move_line_via`, `line_vias`; the rules in
  track-and-service.md "Waypoints"): Shift held over a track (a station's marker and a waypoint's dot come first, and a
  station drawn under the pointer is still a stop click) the tag says "Add waypoint", and a click puts a waypoint on the one track
  under the pointer (`viaTrack`'s slot, its share along the piece), a point the line passes without stopping.
  Shift over track (or over a circle or marker in exact mode) previews the band as a stop does, using the first spot hovered
  on that track of the piece, and its tag has a stop's rows: where trains newly reverse, the red warnings, and in place of
  "Add waypoint" the reason it would be refused (tram track, one-way track). On touch, the
  **Waypoint** button beside Loop in the editing bar arms the next tap on a track, or holding a finger 500 ms on a track
  places one. It waits its turn among the stop edits. The worker keeps the route through the stops that passes it at least cost;
  an unreachable waypoint stays on the map and the line shows as broken. The reason for a refusal appears
  in the notice and, red, in the tag at the click for four seconds in place of "Add waypoint" (T-5237; a refused
  removal or move too). Each waypoint is a dot in the
  line's colour on its track, at its share along the track as drawn (`map/stopMarkers.ts` `placeVias`); over it the tag says
  "Click to remove the waypoint" and "Drag to move", and the band is the line without it. A click or tap takes it out (the dot goes at once, the route is made again
  through the rest), and dragging it (mouse or touch) onto another track moves it as one undoable edit (dropped off track or
  refused, it goes back). Each waypoint also appears as a **Waypoint** row in the line's stop list between its two stops
  with buttons to add a waypoint, add a stop and remove the waypoint while editing stops. In both plain and exact lists,
  the next track or station picked goes next to that waypoint in displayed order, a waypoint on the same stretch of track
  before or after it, as trains pass them. Escape or pressing the active button again cancels. Deleting track that drops a line's waypoint asks first saying the line will
  lose it. Bus lines have none.
  **Pick platforms** (T-4749, Anita 2026-11-29; a toggle in the bar at the bottom left for train and tram lines,
  remembered in the browser, mouse and touch alike; `platformStop`, `TrackApi::platform_stop`, `line_platforms`): on open
  and loop rail lines alike, each station that can serve one way gets a round button per platform in place of its marker, an arrow
  inside the way its trains run: a through station two, each set off from the middle to the side its trains keep to
  (right of their way, left with keep left), a one-way or one-track station one. A button is in the line's colour
  where its trains stop there, white with a grey ring where they don't, with the blueprint tint as above. A click turns that platform alone on or off
  (track-and-service.md "Platform stops"); it shows at once and the worker's answer replaces it. T-4773: a station with
  several platforms a way has a button for each, laid across in the order the tracks lie (the first to the left looking
  along side 0's way, whose `across` grows to the right) and arrowed by way; a track both ways has two side by side
  along it. The one the line stops at is in its colour. Clicking another platform of the station or a linked
  platform the stop can use moves that visit and keeps the other picks. A different pass through that platform
  adds a stop (R67). With Exact stops, only an automatic stop (dashed) moves. Clicking another platform
  adds a stop beside one you chose. Click the old one to take it out.
  At a turning end with extra room and multiple platform buttons for the arrival side, **A** lets trains use any platform.
  The same choice appears with Exact stops. A lit A has a dashed ring and the exact list shows a dashed number.
  The platforms trains use while A is lit look selected in a faded line color and show the stop number with Exact stops.
  Clicking a platform pins the end again. Clicking the lit A removes the stop. A hides while adding a waypoint or inserting a stop.
  Buttons appear from zoom 14.5 at every station in the same two staggered columns as exact stops.
  Below that zoom, one or two buttons stay visible. Stations with more buttons show the plain marker instead.
  Its tag reads "Add a
  stop at this platform", "Move the stop to this platform" (where `TrackApi::platform_reach_at` says the click moves), "Remove the stop at this platform", or, where the click
  would be refused (refused on click with the same words, T-5237), the click's
  own reason: "One-way track runs the wrong way" (dimmed grey arrow, where the platform's track or the route to it runs against) or "Trains can't run on
  tram track" (not dimmed) under the station's name, then the
  marker's right-click row. A station with track but no platform buttons keeps the
  plain marker; the right click works on a button as on the marker.
  A **right click** (or a finger held 500 ms on the marker, moving up to 8 px; the lift adds nothing) closes, opens
  or turns a loop where the marker offers one (the loop items below); anywhere else it changes nothing and the tag
  says why for four seconds. At either end of an open line whose track does not lead round from its last stop to
  its first, it says "No track leads around from here to close a loop". At another station of an open line it says
  "Right click the first or last stop to close a loop". Otherwise it says "Can't loop back here". Which stops
  offer a loop takes seconds to work out on a big network (`loopTiers`), so it is asked only for a right click, which
  waits for the stop clicks before it and then for the answer (T-4223), and once the pointer has been still 0.6 s on one
  of the line's stops, for its tag (T-7575). One answer is kept until the next edit or another line. An edit calls the
  question off, also while it is worked out, and a right click asks it again after; one asked for a tag ends once the
  pointer is on something else. The strip at the bottom says "Click a circle to add or remove a
  stop. Right click one to loop back there." ("Tap ... Hold one to loop back there." by touch). On touch it also has
  a Loop button (T-3118; "Loop back" in the bus tool above): pressed, the next tap on a marker is a right click.
- Hover says "Click to add a stop" even when the route changes, and on a line of its own under it "Trains reverse at
  <station>" where the dry click's tier is 4 ("at the end of the track" for a bare track end; the same words are a tag at
  the click for four seconds after it, for a stop or a waypoint), "Click to remove
  the stop", "One-way track runs the wrong way" (tier 11 from hover, T-5193: a track's way is what blocks
  the route, so a click names one-way track and does not flash a missing-track gap), under the station's
  name; a click on a bulk-unreachable (`cut`) or hovered `oneWay`/`tram` station says why in its own tag for four seconds, while a hovered `LinePath` refusal goes to the worker and reports the refusal notice without flashing a stop.
  A refusal for want of a route adds "Unreachable stop" in red. If adding a stop would break a line
  that already has stops, the red line reads "Unreachable stop. The line
  will not run if this stop is added." On an already broken line a station or track that no track joins to the stops beside
  it says "Unreachable stop" or "Unreachable waypoint" (`DryClick::unjoined`). With Shift held over a station the tag has only
  the shift-click's row.
  A platform circle's hover has the same line when its click would add a stop, or move one to that platform, and leave
  the line no route. It has none for taking a stop off, "Turn back on any platform", a refused click, or one that
  brings up the crossover offer or costs too much (the stop can be reached).
  The warning comes last and can arrive late without moving the other rows or changing the width (T-7565).
  Every four-second tag here stays on its map spot while the map moves, and hides while that spot is off screen (T-6907).
- **Removing proposed crossovers** (T-6127 / T-5834; `droppableCrossovers`, `dropCrossover`, `TrackApi::droppable_crossovers`, `drop_auto_crossover`): hovering a blueprint auto-laid crossover used only by the line being edited draws it red with the "Remove crossover" tag (reusing `tools.removeWhat` and `trackInspector.kind` `crossover`); clicking it removes it (queued with stop edits, named by its spot) and records the spot on the line so the game never lays a crossover through that spot for that line again; if the line then has no way to turn back, it shows broken until fixed. Undo brings it back.
- **The gap** (T-6515, `map/routeMarks.ts`, `TrackApi::route_faults`). A broken rail or tram line
  or a refused stop marks the first neighboring stops without joined track, outward then back.
  A refused addition uses the first order the click tries. The search follows joined tracks either
  way, including planned and disabled track. A train route joined only over tram track or sides
  sharing a piece on different tracks give no gap. From either side's loose ends (all ends if
  neither side has one), try the nearest point of the other side. Minimize the straight gap plus
  half the extra distance over going straight between stops via those points. Within 1 m prefer
  less extra distance, then the lower node number. Then project the picked other-side point back
  onto the loose end's side and check for crossings between those two pieces (nearest along the
  track first), taking the first crossing that the two tracks approach monotonically at 1/4, 1/2
  and 3/4 of the way and whose score is at most twice the picked pair's (T-7844).
  From station zoom (9), one quiet red badge the size of a flat junction badge sits at the midpoint.
  A cut track means the tracks don't connect (50 m or less) or track is missing (over 50 m).
  Only missing track has red dots between the loose ends and a distance in the hover. A refused stop
  frames an offscreen gap without zooming closer. A gap too wide to fit at zoom 9 centers on its first end.
  The mark follows the edited or selected line through tool changes and track edits until repaired,
  another line is chosen or Select has no line. Another stop click clears the refused addition.
  Clicking a badge in Select or Edit stops dismisses that place across lines for this game until
  its ends move or the player locates it again. Stations take priority. Track drawing ignores badges.
- **One-way and turn-back marks** (T-6517, `map/routeMarks.ts`, `TrackApi::route_faults`). A red badge with opposing arrows
  (reason 2, hover: "One-way track runs the wrong way") sits on the joint where tracks of opposite
  directions meet, when that joint is all that keeps the line's trains from their next stop
  (T-7736, `CycleInput::opposed_joint`). It may be at a station, where one-way track meets two-way, or
  before an earlier stop. Of several it is the first on the way with the fewest, then with the least
  track run against its arrows. Crossovers are no such joint, and where trains can't leave the stop they
  turn back at, only joints on the way out count, so a missing crossover there keeps its own mark. On
  a very large network the search may stop early and name none (`OPPOSED_JOINT_MAX`). With
  no such joint, a joined pair that only reaches against a track's way puts the badge at the middle of
  the first such track on the way with the fewest of them. A refused stop click gets either badge, the
  joint's only for a hop to or from that stop. When every pair reaches on a broken line with a stored path
  and `line_gap` finds a broken step (other than a loop's return lap, reason 3), a U-turn badge sits at
  that entry's end node (hover: "Trains can't turn back here"). Otherwise, when the line's cycle search
  finishes under its cap without closing (T-7199, `CycleInput::reach`), the last stop it reaches gives
  reason 3 at an open line's turn-back end, or reason 6 (a cut track halfway between that stop and the next
  with hover: "No route between these stops"); a capped search gives no mark.
- **Long detours** (T-7681). With Track issues on, the open line's shorter ways are dotted on the map.
  A gray cut track marks a single junction where trains can't switch tracks. Hovering explains it. Clicking the
  badge dismisses nothing. The line's locate button frames the shorter way.
- **Bypassed gaps** (T-6516, `map/routeMarks.ts`, `TrackApi::route_faults`). A running rail or tram line
  selected or being edited walks straight on along joined non-crossover tracks (up to 2 km, stopping at
  its next/previous stop) from each automatic crossover it crosses (forward along the track it left,
  backward along the track it returns to; reason 4) and each free-turn reversal away from its stops
  (reason 5). It marks the first loose end that lines up with a free end at the same joint (facing ≥ 135°,
  ≤ 2 m sideways), or, if not at or within 30 m past a platform on its piece, with a free end or track
  side straight ahead (≤ 50 m, within 20° past 4 m, meeting ≤ 45°, within 0.5 level).
  Hover shows the gap text plus "Trains use a crossover to get around this" or "Trains reverse to get
  around this". Not shown in the line panel or Issues list.
- **Loops** (T-798): the first stop's marker says "Right click to close loop" (tier 5, under "Click
  to remove the stop") while the line has two or more stops and track leads round from the last stop back to it
  without the train going back the way it came or back over the line's own track (a ring, a circle; T-3021); the
  right click appends the first stop (`setStops`). On a loop every stop says "Right click to open loop" (the
  first stop's tier 6, and any stop of it with no other loop offer, T-3118) and the right click opens it there: a
  circle that calls at each station once ends at the stop clicked (the stretch leaving it goes, `setStops` with the
  stops rotated: `[A, B, C, D, A]` opened at C is `[D, A, B, C]`); any other loop, a turned line, loses its way
  back (`openLoop`). The closing stop's cross
  in the stop list also opens it ("Open loop"). New stops on a loop go between its first stop and the
  closing one (`slot_orders`); on a turned line's stem, on both passes.
- **Loops at an end** (T-3021; track-and-service.md 6.3 "Turning around a loop at an end"): the stop
  before a loop of track at an end of the line (the last stop at or before where the loop rejoins
  the line; the end stop itself when the loop has no stop of its line) says "Right click to loop back here"
  (tier 7) and the right click turns the line around it, one way (`turnEnd`). On a line so turned the same
  stop says "Right click to stop looping back here" (tier 8) and the right click opens it (`openLoop`). The stop
  list shows a turned line one row per station (`game/turnedLine.ts`, T-3025; ui-inspectors.md), its stops being
  edited or not (T-3109): a cross takes a station out on every pass, the turn's row has a button that opens the
  loop, and rows do not drag. No list shows every visit in order. Adding passed stations uses one
  `setStops` edit, including the return visits on a turned line (T-6771). A one-way stop's marker (a stop the sim says the line serves one
  way, `LineStats.oneWayAt`, track-and-service.md "Which way a stop is served", T-3122) is filled on the half to the right of
  the way the train goes there along the track (T-3041), with a chevron beside it pointing that way along the track's
  tangent (T-3111, T-3139: 18 px, its middle 7 px past the dot's edge; `map/stopHeading.ts` turns the sim's
  north-up heading into the map's south-down local frame). The markers take no pointer events (the map's pick handles clicks), so the wheel
  and dragging work over them.
- A panel at the map's lower left shows "Editing stops on <line>: N stops" and Done; Enter and
  Escape also leave. Red removal crosses show in the stop list while editing.
- **Reversals** (T-797): once a stop makes the trains reverse, the map's large reversal icon
  ([ui-map.md](ui-map.md)) appears over that station, or the bare track end they reverse at, at
  once, so an unintended reversal shows; the stop list marks a reversing stop with a small copy of
  the icon (hover: the stand and the limit of 12 an hour a side; a bare end is no stop and has no
  row), and the round trip gains a "Reversing partway" row counting both.
- **Stations passed** [T-646, T-2920, `TrackApi::passed_stations`]: while editing, the stop list shows,
  between two stops whose stretch of the line's own path runs through other stations (including a station
  already stopped at elsewhere on the line when the path passes it again, without stopping, at a platform its
  trains could use; a stop's platform for the other way is not one, T-7869), a row
  "+ 2 stations passed" (its hover lists them: "Add Foo, Bar and Baz") [T-814]. A click on it
  puts Add and Cancel in its place, Add stretched wide so it is under the pointer, with the stations
  listed below as faint "+ Name" rows in path order; Add makes them stops in one undoable edit. A
  double click on the gap's row adds them at once (the second click lands on Add, or, if the panel
  has not redrawn yet, the old row's dblclick adds; the hover says "Double-click to add them at
  once") [T-1297, T-1489]. **G** adds every station the open line panel's
  line passes, whether or not its stops are being edited; there is no "Add all" row (T-1297's was
  clutter, T-1417). The row and Add count every passed station, those another line stops at
  included (T-3007). Only stations on the line's path count: a quad twin on the pair beside, or a
  station on a branch, is not offered. The passed stations come in the clock state with each line
  (`ClockLine.passed`), so the list never shows new stops with the old gaps (T-648).
