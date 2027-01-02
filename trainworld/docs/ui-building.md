[Back to the spec](../SPEC.md) · Interface: [panels](ui-panels.md) · [windows](ui-windows.md) · [inspectors](ui-inspectors.md) ·
[the network on the map](ui-map.md) · [demand views](ui-demand-views.md) · **building**

# 8. Interface: building

The rules behind these tools (geometry, levels, stations, costs, edits) are in
[track-and-service.md](track-and-service.md); this file is how the player works them.

- [Bars](#the-track-and-station-bars) · [Click modes](#click-modes-the-aura-and-the-descriptor) · [Touch](#building-by-touch)
- [Track](#drawing-track) · [Real network](#snapping-to-the-real-network) · [Stations](#placing-stations) · [Crossovers](#crossovers)
- [Delete](#deleting) · [Select and rebuild](#the-select-tool) · [Reshape and inspect](#reshaping-blueprint)
- [Clicks by tool](#clicks-while-drawing-a-route-or-editing-stops) · [Bus](#drawing-a-bus-line) · [Ferry](#drawing-a-ferry-line) · [Lines and stops](#making-and-editing-lines)

## The Build tab

- **Tools**: draw track (key 1), station (2), delete (3), select (4, [below](#the-select-tool)), in a
  2 by 2 grid, and under them Bus (U, [below](#drawing-a-bus-line)) and Ferry (O).
- **The Modes window** (`game/modes.ts`, `game/modeFigures.ts`, `ui/ModesSheet.tsx`):
  a gray plus after the track type icons in the [track bar](#the-track-and-station-bars) (the last button of the
  type pop-up on a phone) opens it. Three tables (with no visible titles; each keeps its accessible name) compare speed and capacity, cost and track limits for every mode,
  including unticked modes. Each table scrolls sideways with the names held in place when narrower than its columns. The cost table puts Track per km and Station on the same line as the other column names, with level chips on the unit line beneath; Trains per hour is abbreviated tph, with the full name in its hover. Shading ranks the distinct displayed values
  in each column from red (worst) to green (best), or orange to blue with the demand bubbles on Color blind, using the low end of a range and the flat part of upkeep.
  Speeds between stops include one dwell. Hourly capacity each way and running cost use ten cars or the longest
  train if shorter. Cabins use their minimum spacing for the hourly limit. Bus and ferry rows have no hourly limit.
  Bus on a busway uses BRT stops. A new BRT route includes
  the cost of the route and the lanes. Prices are before country factors, with a globe over columns that scale with
  local income. Half of maglev's running cost does; the other half is the same worldwide. Fares show the player's kind multipliers. Upkeep, like fares
  and running costs, is shown before the economy's 100x, and a note beside the last table (under it where there is no room) says so. **Load to break even**
  (`breakEvenLoad`, game/fareCurve.ts) is the average load, in percent of rated room, at which fares on trips of 10 and
  100 km (6 and 60 mi) pay the row's running cost: the fare curve and running prices of the country the Money tab
  shows (the player's edits and kind multipliers included; not the per-stop or transfer fare), no upkeep or wear. The hover
  names the country. Over 150% is shaded as bad; a free fare shows a dash. Station
  prices use 200 m platforms or
  the longest if shorter. The speed table has a box for each mode under Trains, Own track, Streets and Water except
  Train. All but Monorail, Rubber-tired metro, Maglev and Cable car are ticked by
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
- The tool letters work from any tab and open the Build tab; the key of the tool already on does nothing. Each
  button shows its key. Clicking the active tool again, leaving it with Esc or the descriptor's cross returns to
  selecting. For T, N, S and C see [Keys and focus](ui-panels.md#keys-and-focus).
- **The blueprint**, under the tools and taking the rest of the pane: the blueprint total, undo
  and redo, and "Construct blueprints", which builds every blueprint that is not disabled
  ([below](#the-select-tool)). The total is red when it is more than the cash on hand. It includes the new
  train cars that constructing starts, after spare cars.
  When Construct refuses and identifies a place, click "Show on the map" beside the reason to see it.
  The map stays put until then.
  Under the total and its upkeep line, above Construct, is the **Cost breakdown**, collapsed
  by default. The breakdown scrolls within the pane.
  Open, it lists the blueprint by **part**: track joined by
  blueprint track, biggest price first, each a heading row named by the first
  and last stations met walking it from an end (one station's name; Track with none). Each part opens and
  folds on its own, all folded at first, and stays open across edits while the breakdown is open. A
  part with more than one row has the chevron, and open it shows its rows in track order: each blueprint
  station (its upgrades and passages in its price) and each **stretch**, the track
  between two stations, junctions or track ends, named by its ends (an end within
  250 m of a station takes the station's name, since track drawn from a station starts at its
  platform's end), with its length and price (its flat crossings in it); then one
  row for the part's junction switches and flyovers. Quad track's twin rows (the same
  names, ends within 80 m) are one row. A blueprint station on built track only is a part of its
  own. The parts' counted prices plus the rows below add to the total, except that a waiting room
  at a planned port or bus station is counted only under **By kind** with other station upgrades.
  Each heading, station and stretch row has a checkbox. Unticking switches its pieces off in one undoable edit (the
  Select tool's Disable). A row all switched off is grey and shows its
  full price, a row partly off shows what is still counted. Hovers give the action, a stretch's level
  and its flat crossings, a heading's stations and length.
  The pointer over a row highlights its track on the map; a click moves the camera to fit it. After
  the parts come trains, bus routes, buses, bus stations, ports, boats, ferry routes, tram cars,
  cabins and BRT as kind rows, then a
  collapsed **By kind**, the whole quote by kind. The pieces are asked of the clock worker
  only while the breakdown is open. By kind shows track
  by priced level (ramps at the dearer end), track type, water and terrain class. Separate rows cover stations,
  switches, flyovers, flat crossings, vehicles, passages and upgrades, one combined row for ground road crossings.
  Each row gives lengths or counts and prices. Its hover works from base to total, one item per line, adding water and terrain
  to the level factor and showing applicable multipliers (single ×0.6, high speed ×1.5).
  The fleet quote previews the constructed service, so lines started together include their
  resulting delays, without changing the game. Panels ask the clock worker for the total or the
  Construct price of a line, station, port, piece or move only while showing it, 250 ms after the last
  edit (`game/quotes.ts`). The worker quotes using the ground already loaded. While roads,
  terrain or water masks are loading, the total and Construct prices show an estimate. Panels ask again when the
  price changes or loading finishes. The blueprint total and
  each Construct button's price keep their last figure until their own next one comes, while a game loads
  and after an edit; a click is charged the price worked out then. Only Construct waits for the
  ground.
- **Undo**: Ctrl+Z; redo Ctrl+Y or Ctrl+Shift+Z. What undo covers: [track-and-service.md](track-and-service.md)
  6.4.
- **Esc** undoes one thing at a time: a question waiting is answered Keep, a drag goes back, a
  half-drawn route is dropped (the tool stays on) with any ghost or real route still being worked
  out for it, then the tool is left for selecting, then the selection clears. Leaving the
  track tool any other way (another tool, a game loaded) drops the route too.
- A refused edit's reason and what an edit did show at the map's bottom
  left, under the mode's descriptor ([ui-panels.md](ui-panels.md) "The dock"). The build tools (track, station, delete, select)
  show no instructions there; stop editing and the trip tool keep their one-line hints.

## The track and station bars

The track and station tools' options are in a bar on the map while the tool is on, in the
[selection bar's](#the-select-tool) box and place. Only one of the three bars shows at a time. The track and station
bars have a 2 px top edge in their mode's colour.
A mode the game doesn't have takes no room: its track type or station kind isn't there, and the Build tab's Bus
and Ferry row goes only with both off (one alone keeps its half). What the picked type doesn't take (count
buttons, snaps, speed, low levels, station length and platforms) is hidden in its place (`.slot-off`).

- **The track bar**, two rows. First the seven level buttons (eleven, or with Any level the level between arrows, a
  step past -30 or +30 refused with a knock, by Settings' Track levels), tinted in their Level colours, the chosen
  one solid with a dark outline, a light one
  in the dark theme. With Any level a click steps by 1, Shift+click by 0.2. Typed levels round to the
  nearest 0.2. The hover gives the level and key, then
  that level's multiplier and price, then
  that level's upkeep for the picked track type as a multiple of a viaduct's, the level whose cost is
  1.0x too: 0.7x on the ground, 1.0x on a viaduct, 2.0x in cut and cover, 2.6x bored, times 1.5 on
  high-speed track to two decimals as the cost. The price's chip hover ends with the same
  upkeep line. The Money tab's Upkeep hover gives a viaduct's dollars a km a day and the other levels
  as these multiples (`upkeepLines`); the blueprint's and the track inspector's upkeep hovers list only what
  applies to their track (`trackUpkeepLines` in `ui/trackPrice.ts`): each kind's own dollars a km a day
  per level, then the track count's multiple where it isn't 1, and on the blueprint total the station prices. The
  track inspector's adds how the lines share it,
  and what their trains pay per km, where a line runs on the track (`lineUpkeepLines`).
  Totals stay in dollars. Shift+1 to Shift+7 pick the drawing level (+3 to -3; the outer levels
  -5, -4, +4 and +5 have no key) from
  any tab, by key code, 4 being 0, and Shift+= / Shift+- raise or lower it by 1 within Settings' Track levels,
  except that while the selection bar shows a blueprint pick
  with its level buttons they put the pick at that level, as the buttons do
  (relative steps from zero if mixed). A successful edit sets the drawing level too, within the type's limits.
  An open-ground end takes the level picked (`Tools.freeLevel`), except when [drawing cable](#drawing-track) over cable.
  Then the price: the picked level's price per km and multiplier for the chosen type and count
  (double high-speed track: 1.5x, so 0.75x at ground), the multiplier on the track tool's tag colours:
  light yellow at 1x, yellow growing above it, light green growing below it to 0.5 strong
  at 0.5x (`costTint` in `map/trackTagRows.ts`); its hover names the level and type.
- The **track reach** eyedropper in Advanced ends the current drawing and paints track by shortest distance from the nearest
  track point. Click or tap track to pin or move the point. Hover after pinning to see the distance.
  Click or tap off track, press Esc, use the cross or press the eyedropper again to resume placement.
  While colors show, the tool note has a color bar, labeled below at 0, 2, 50 and 3,000 km (0, 1, 30 and 1,864 mi),
  and a marker at the pointer's distance, black, or white in dark mode; the scale is fixed (`map/reachColour.ts`,
  also the shader's), and farther track keeps the last color.
  Reach hides the ordinary track hover tag. While reach colors are shown, no Track display button is lit.
  Leaving restores the saved choice. Where rail strokes overlap, the nearest center wins.
  The search follows one-way track and joins, including
  blueprints, and turns back, shunts and makes stub turns wherever a train with a stop there could, by the router's own steps.
  Unreachable track is grey. The ramp runs linearly from pink at
  zero to yellow at 300 m, then logarithmically through orange at 1 km, red at 3 km, dark red at 10 km, purple at 30 km and blue
  at 100 km, green at 600 km and pale green at 1,500 km to pale yellow green from 3,000 km. The palest colors, at both
  ends, get a rim in the plain track color.
- The second row: coloured mode icons for **Tram**, **Regular**, **Rubber-tired metro**, **Monorail**,
  **High speed**, **Maglev**, **Busway** or **Cable car** track, then three icon buttons, **Single track**, **Double track**
  and More, named with its count: **4 tracks** until the Advanced row's **Tracks** picks another, 3 to 16; its icon is that
  number above up to four lines, and it is on for any count above 2. Price and upkeep scale with track count
  (`tracksShare`). Single is 0.6x double and each additional track adds 0.4x. More can be high speed. Busway and
  Cable car have no count buttons.
  While Monorail is offered (the Modes window above), **Monorail** has no real-network snap, and
  no level below its
  lowest (ground) is offered for it, here or for a pick holding it in the selection bar. Picking it raises a lower drawing level. While offered, **Rubber-tired metro** has no
  real-network snap, at every level. **Maglev** has the same level and snap choices.
  **Cable car** starts at +3 and goes down to +1. It keeps automatic ramps and has no real-network snap.
  Its two tracks run one each way, 4 m apart, with a fixed design speed of 21.6 km/h.
  Tram and Busway share a level starting at ground. Leaving a type that forced a level restores the
  previous level (+1 if none).
- **Snap switches** use a magnet over the target. [Real network](#snapping-to-the-real-network) shows the layer at
  0.4 opacity when on. Road snap starts off and excludes real and beside. See “Snap to roads”
  in [track and service](track-and-service.md). Tram has its own real snap (off), mutually exclusive with
  Snap to streets (on). More makes tram off-street, turning street snap off. Restoring it switches More to Double.
  [Beside](#drawing-track) starts off and excludes real and roads. Street tram hides it without losing
  the choice. It is the only snap switch on Busway and Cable car.

**Advanced** opens from the gear, initially closed. Closing leaves settings active. Busway has only keep placing
and track reach here. Cable car also has the ramp switch. Neither offers speed, count, directions or spacing.

- **Target max speed**, a stepper through 20, 40, 60, 80, 100, 120, 140, 160,
  200, 250 and 320 km/h, then every 100 (400, 500 ...), whose value can be clicked and typed in the
  shown unit, from 20 to 1,000,000 km/h. A step from a typed speed goes to the next step
  past it. Speeds on the steps show to the nearest 5, others to the nearest unit.
  Regular starts at 160, High speed at 320 and Maglev at 600. Returning to Regular restores its previous speed.
  Higher lays the curves of newly drawn track wider and lower tighter.
  Then **Flyover speed**, the same stepper stopping at 320, 80 km/h by default
  (`build.fly`): the speed an automatic flyover's crossing leg is laid out for where it has the room,
  never over the target max speed ([track-and-service.md](track-and-service.md) 6.1 "Flyovers").
  The **ramp switch** starts on to try ramping over same-level crossings
  and building junctions as flyovers ([track and service](track-and-service.md) 6.1).
- **Tracks**. Step the count or click the number to type it (1 to 16). 1 and 2 pick Single and Double track, 3 and up
  More with that count, which one stroke lays as one piece. Beside the stepper sits the **Track directions**
  arrow picker (`WayPicker`, `TrackApi::set_route_ways`, `buildWays`, not saved): one arrow per track from left to
  right looking the
  way you draw (red forward, blue back, grey two-way). Untouched arrows are pale and show automatic directions (the
  running side's default,
  two-way on single track, or the preview's effective ways); right-click flips a one-way arrow, Shift-click toggles
  one-way/two-way,
  Alt-click (Option-click on Mac) returns a touched arrow to automatic, and changing the track count resets them.
  Touched arrows lay player-set tracks,
  untouched arrows lay automatic tracks, and price follows the arrows. Then **Track spacing**,
  a stepper through 4, 5, 6, 8, 10, 12, 16 and 20 m (any value from 4 to 20 m typed in the shown unit),
  4 m by default, stored per track. Everything the player reads says level for the track's steps, never elevation.
- **The station bar**, one row: first what the tool places, icon buttons with their names as hovers,
  **Auto**, then the enabled kinds in the track bar's order with **Port** last (**Train station** is the default),
  remembered per browser. Maglev stations
  start at 200 m (40 to 320 m).
  On a phone one button showing the picked kind opens them above the bar. A cable station always has two 20 m side platforms.
  The length, template and count controls are hidden for it, including on Auto over a cable.
  Other kinds have **Station length** (the label left out on a phone) and its stepper, then the four template
  buttons **Side platforms**,
  **Island platform**, **Single platform** and **Side platforms on outer tracks** (track-and-service.md "Station
  templates"; `build.template`; hovering
  **Island platform** between two tracks, joined in a Y or separate, of the same family and level auto-snaps a tapering
  wedge across both when the clear platform width is 4 m and over, up to 30 m, and the platforms face each other for at
  least two thirds of the shortest platform (a single track looks on the pointer's side first, then the other), and
  placing a **Side**, **Outer** or **Single** station facing an
  existing side-platform station within that rule auto-joins them into an island platform named in the tag), and
  with Side platforms, Island platform or Side platforms on outer tracks picked, once the game has a piece of 3 or
  more tracks, a count you can step or click to type
  (**2 platforms** to 16, hover naming the platforms covered, or **3 tracks** to 16 under Outer with no count
  tooltip, picking Outer at 2 setting it to 4; `build.stationTracks`; picking 3 or more tracks in the
  track bar sets it to that count until you change the station count by stepping or typing); under **Single
  platform** (once shown) it stays in place, greyed. They apply
  to stations on track (and stay active under **Auto**); under Bus station or Port they stay in place, greyed. Each
  kind places only its own: a train station snaps to train track only (never tram track), a tram stop to tram track only,
  and on open ground a train station brings regular or high-speed track (the track bar's high speed) and a tram stop tram
  track, whatever type the track tool has picked. Each kind on track and Auto each keep their own length (tram
  2 cars to start, up to 4; train 10 cars to start, up to 20; Auto starts at the train length and steps across every kind's
  full range, 1 to 20 cars). On Auto the bar shows the length a click would place, within that kind's limits.
  Off track it shows the remembered length again. The stepper always changes the remembered length.
- The level, ramp switch, track type, count and More count, track spacing, both target speeds, Advanced row, keep
  placing switch, snap and beside switches and station settings are remembered per browser, outside the save. A
  browser with nothing remembered
  starts at +1, the first visit's level (ground track bridges water and ramps over other track, which
  brings refusals a new player has no reason to expect).

**On a phone** (≤600 px wide and ≥560 px tall), two rows of 36 px controls fit 320 px at the bottom, 10 px in.
Track groups level, type, counts, speed and gear above snaps, omitting price. Station omits the length label.
Level, type, speed and station kind open above the bar in place of notes. Picking level or type closes the choices.
Advanced opens inside, one setting per line with switches together.

## Click modes: the aura and the descriptor

Each click mode but plain selecting has its own colour: track by type from `MODE_ICON_COLOURS`,
line stops the edited line's own colour (kept legible on the shade, `legibleOn`, `#d777ed`
while no line is picked yet). See `CLICK_MODE_COLOURS` in `game/palette.ts`.

- **The aura**: the mode's colour round the inside of the map, full at the edge and fading to nothing
  8 px in, still, taking no pointer events; none while plain selecting, so an aura means a click does
  something other than open an inspector. Nothing at the map's edges sits within it: the tool notes,
  the attribution and the phone bars are 10 px in, the other map controls were already.
- **The descriptor** is the first line of the tool notes: a 10 px square in the mode's colour, then
  what the player is doing, with a cross
  after it to leave the mode (hover gives Esc). The bus, ferry,
  stop editing and station building tools' rows are their descriptors, the square before their words. See
  [route clicks](#clicks-while-drawing-a-route-or-editing-stops).
- **Track type and count**: the placing tag starts the level row with the count buttons' icon (1, 2 or 4 strokes) in
  the type's colour. The hover tag over track or a rail line on it puts the same icon before the level chip (4
  strokes where another slot of the edge's bundle is double track). Nothing on the map changes with the type or
  count (no halos or rings round the
  ghost or a selected or hovered line or track, no mark by the pointer).

## Building by touch

A finger has no hover, so on a touch screen a tap with a build tool shows what a click
there would do, and a second tap on the same spot (within 24 px) or the control bar's confirm does it.
The mouse keeps the click flow below unchanged; whichever was pressed last on the page decides (a
mouse moving again takes it back). A press a handle acted on (a tap, drag or hold) is never also a tap on
the map (`map/touch.ts`, `Tools.tap`, `ui/TouchBar.tsx`). Once a touch places something, no ghost,
snap ring or tag is left until the next tap.

- **While selecting**, drag a white square on a selected track end, junction or blueprint
  station end to move it. Lift to place it or touch with a second finger to cancel. Drag
  elsewhere to pan. The track tool keeps finger presses for drawing.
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
  or a port is placed by one tap. After
  it is placed no ghost shows there until the finger moves or taps elsewhere.
- **Delete**: a tap shows what would go (drawn red, its name in the tag); confirm or a second tap
  removes it (built things still ask), cancel drops it.
- **Line stops** are toggled by a tap at once, as clicks are; the hints say "tap" and leave out Enter.
- **The control bar** has one place: the far end of the note row under the map (`.tool-foot`, right above the
  bars), for the track, station, Delete, bus, ferry and station building tools. The row is there at full height
  before any point is, so no tap lands where the buttons will appear; long notes wrap and grow upward, and a
  note with buttons of its own goes above them. While the buttons show, the note's cross and its Cancel and finishing buttons are hidden, since the cross and tick say them; a bus line keeps Make line or Save route while a point waits, where the tick places the point. The tool's
  tag, its figures, stays by the point, 22 px or more from it and clear of the bars (of the buttons alone where nothing is clear of everything): past a waiting end on the
  side away from the start, and at a run's new start behind it, since the next tap is usually ahead. On a
  screen too short to hold everything a bar may cover the row's top edge. Under 450 px high the row has no box
  across the gap between note and buttons, and a tap there is the map's. Its buttons, 44 px square with hovers:
  confirm (a green tick, greyed while the ghost is refused), take back (yellow; with a segment being
  drawn it drops the start and the waiting end both, and
  the tool stays on; with none in progress it takes back the last segment as Backspace
  does) and stop (a red cross; the run ends and its track stays, or the placement is dropped; the
  tool stays on).
- **Bus points** drag by finger. A hold acts as right click ([table](#clicks-while-drawing-a-route-or-editing-stops)).
  Station building handles drag too, hold a corner to delete ([inspectors](ui-inspectors.md)).
- **Pinch and pan** work as always; a pan or pinch never places or moves a point. A tap that stops
  a fling is no tap (MapLibre's own rule).
- **Select tool**: a one-finger drag pans; a tap is a [Shift+click](#the-select-tool) there; a press held 450 ms without moving more than
  8 px then dragged draws a box that adds to the pick. Lifting the hold without dragging counts as
  Shift+click. A press on the pick drags it. Empty taps leave the pick.

## Drawing track

Track is drawn through points, double and quad alike. The geometry is in [track-and-service.md](track-and-service.md) 6.1.

- **Drawing cable**. Carry on from a loose end or the last station on its piece within 20 m of it.
  If both ends qualify, as at a station placed on open ground, use the one on the side the cable goes to. Elsewhere start
  or end a separate cable at the pointer, including on
  a waypoint. Snap to the middle of a station from within half a platform length or 12 px. Prefer the station
  to an end of its own piece or another cable's loose end only when the two are within 20 m of each other. Otherwise use the nearer point.
  Keep the picked level if it clears the cable you hit and every cable within 20 m by at least one level. Otherwise try one level up,
  one down, two up and so on within the bar's range. If none clears, the usual crossing check applies at the picked level.
  Only that point changes level. The bar stays put and the preview shows the ramp.
- **Joining track**. The track tool snaps to pieces and ends in its join group. Train and tram
  track can join each other. Drawing either over a busway crosses it, and a busway snaps only to another
  busway. The station tool matches the station's track family. Drawing beside track can follow any kind.
  Resting the track tool on track it cannot join (without snapping beside it or to a route) shows why in the tag.
  The bar gets its choices from `TRACK_TYPES` in `game/trackKinds.ts`. The simulation supplies the kinds,
  prices and join groups in `game/trackSpecs.ts`. Previews and edits send the
  same `track` number.
- **Drawing beside track**: with the beside switch on and the track tool in hand, a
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
  it follows: a chain keeps to its side when the pointer strays across. Only a first
  click's start near the line moves across with the pointer. Leaving the band, or onto track or a
  node, gives the plain segment. The segment is ordinary track: the same checks refuse it, it ramps
  over what it crosses by itself (the track's own ramps are not copied), joins nothing at its end
  and adds no crossovers.
- **The point by the pointer**: a red dot where a click branches off a piece of track, a
  yellow dot where it joins at a node (a track end, a junction, a station), a blue ring where the
  segment will end beside track. The red and yellow dots are 19 px across, the blue ring 30 px.
  At either end the pointer picks the nearest visible track, including a single or an equally wide piece.
  Where tracks appear as one, the map uses the centre with no pick unless separate arrow targets show. A loose track
  nearest at a node gets the dot and a connection hint before the first click. The route and ghost meet it alone.
  Between adjacent tracks, the pointer names the neighbour to break ties for a multi-track route. Adjacent picks keep their
  offset without taper, separate picks part into singles. Ghost and yellow dots show the actual plan.
- **Which track single track joins**: the single joins the picked track when branching off and merging onto.
  Multi-track pieces are picked across their
  whole drawn width (outer track offset plus half a track's width, never under the usual 8 px).
  A single with a picked track links only to that track and leaves tangent to that track's line.
  That holds whichever way the picked track runs; only where none is picked does a single with a direction join the track running its way.
  The dot sits on that track. Each preview and the click send the same pick (`RouteAsk.pick`).
- **Meeting the rails**. [R89](track-rules.md) eases over 80 m, proportionally longer for jumps above 6 m.
  Overlapping bundle ramps shrink proportionally to fit. Singles and bundles narrower than both ends blend two off-centre
  ends over the full piece. Continuing a wider loose end with fewer tracks and no pick keeps the wider count,
  narrowing over the last 80 m at the open end (R105). Older doubles meeting only single track without an
  explicit join narrow over 40 m in preview and on built track (no join or flat badge, single trunk both ways).
  For a single reaching the adjacent track see “Single track meeting double track” in [track and service](track-and-service.md).
  The ghost's ends are drawn on the joined tracks as built track's are, with
  chevrons where every piece it lays would run one way, and the flat badge only where a move through the
  junction would cross. The real-network snap's ghost and a placed segment's stand-in stay on the centre
  line. At a multi-track end, each track single track may join there gets a yellow bubble with its direction
  arrow (green or red once the track drawn runs one way: the same way or the other), on its drawn track end and
  moved along the end only as far as keeps 20 px between neighbours; drawing from a track of the same bundle, only
  the tracks beside it get one, and the pointer anywhere across the end takes the nearest.

- **Clicks**: the first click is the start, the second places a segment ending at it at once (one
  undo step), the track passing through the click, at the level selected. A click with Shift held
  places the segment and starts the next one at its end. The **keep placing** button in Advanced does the same for
  every click until switched off; it is on by default, and each press of Caps Lock
  (outside an input, textarea, select, or editable field) or click on the button flips it, whatever
  the lock's own light shows. While the track tool is active and keep placing is off, a muted
  indicator chip under the track bar shows it (omitting the key on touch devices). A
  segment that joins track (a loose end or other node, or the middle of a piece of track or
  blueprint) ends the run whatever keep placing says; Shift held on that click still carries on: from the
  join, or from a station as a click on it does ("From a station" below). A double click, Escape, Enter or a right click on the map (not after a right drag, nor by touch) ends
  the run (the first click of
  the double places the last segment); the button stays on. A click on the start (within 6 px, or
  on its node) does the same at any later time: it ends the run, or drops a start that has no
  segment yet; a segment never ends where it starts, so no loop is lost. To carry on later, click the loose end
  (on quad, either pair's). Backspace while chaining undoes the last segment and draws on from its
  start; if that segment is refused meanwhile, nothing is undone and the run draws on from there all the same. Any other
  undo or redo while drawing (Ctrl+Z, the blueprint panel's buttons) ends the run. A segment may turn
  up to 350 degrees, so a loop or hairpin is one click. A click whose segment cannot be
  built (a curve too tight for the track kind, a click straight behind the start, water, too little room for a
  ramp) is refused by the edit, its reason at the bottom left; the ghost was red already. No click
  waits for the segment before it to be answered: a refused segment takes the segments clicked on from it with it,
  and the run draws on from its start. A
  free-drawn segment reaches 500 km at most, straight line between its ends: past that no ghost is
  drawn, the tag says so and a click is refused (real routes are not capped). While
  placing, the circle the segment's curve lies on is drawn faint grey (red when refused)
  [`map/curveCircle.ts`]; none for a straight segment, or for a circle so wide it would look straight. A dotted line
  as faint as the circle runs on 120
  px from the segment's end the way it arrives there; a straight segment has one too, except one from a start on
  open ground. A click beyond the design circle (1,796 m at 160 km/h) gets that
  circle's curve then a straight to the click.
- **Tangent on a node drag** (`drawTangent` in `map/curveCircle.ts`): dragging a track end with no other track
  at it draws the same dotted line on from the end as the track tool does; none for a junction or a platform end.
- **What a click joins**: within 12 px of a node (a track end, a junction, a station) a
  click joins at it; within 8 px of a piece of track it branches off it (the station tool reaches
  15 px for track); further out it is open ground.
- **From a station**: a click on a through station, its node or its platform, starts
  the track 5 m past the platform's end on the side the pointer is, as a junction there
  (stations take no junction; [track-and-service.md](track-and-service.md) 6.1); a segment ending
  on a station joins the same way. Before the click the ghost starts there, with the start
  square and its junction mark. A station at the end of its track is extended.
- **Curve labels**: while drawing, the start shows as a square and the curve its speed limit, on
  the speed colour at half strength, no radius (one label for a curve split
  into several corners); the same labels show while a selected blueprint stretch is reshaped or a
  node dragged (`placeCurveLabels`, `map/trackTagRows.ts`). They show only for curves on screen and never
  over one another (64 by 22 px), at most 300; where two would overlap the slower shows. A curve's label is
  the limit at its middle, a ramp's there if that is lower; while drawing and reshaping, a
  stretch where a ramp is the lowest limit gets its own label, and a ramp under a tighter curve
  none. A flyover the route makes adds one label at its crossing leg's slowest
  curve, beside that leg, so the map shows both sides' speeds.
  The label shows for positive radii below 5,000 m, also wider curves above 160.5 km/h and more than
  0.5 km/h below the greater of 320 and track top.
- **Loose ends** (`map/endMarkers.ts`): while the track or station tool is on, a
  small hollow ring in the accent colour marks each loose end (a node with one piece of track and
  no station) within 160 px of the pointer, and only where the track is visibly drawn: built track
  and active blueprints, not a switched-off blueprint, and not a piece under 4 px long on screen at
  the current zoom (a screen with no hovering pointer shows them all). None show while the pointer is off
  the map, including over controls. A track click on one starts or continues the route from it. For a station
  running back along the track through its joints see [Placing stations](#placing-stations).
  The markers take no presses, and show from zoom 9. The track tool also shows
  squares at every draggable blueprint point ([below](#reshaping-blueprint)); a blueprint loose end
  has its square in the accent colour in place of the ring, which stays for built loose ends.
- **The tag by the cursor** has two lines: the segment's length, average cost
  multiplier and price, then the levels the segment passes
  and its lowest speed limit with the track tag's icons and colours (where
  it starts, a bridge's top or a dip's bottom, where it ends, each once).
  The multiplier sits
  on `costTint`'s colours, as the Build tab's price: light yellow at 1x, deeper up to 2.5x, light
  green below 1x. It is the level's multiplier
  (6.4: 0.5x at ground, 1.0x at +1) plus terrain's and water's surcharges, averaged over the track
  priced. The track count scales both the price and its base, leaving the multiplier unchanged. Where the segment could not be
  built ending at the cursor, the reason comes first, in red, and the cost line is left out. With the
  ramp switch on, a junction the segment makes that has no room for a flyover adds a warning after the cost line. The
  build tools' tags are drawn over the bubbles' tags, and on touch, where a tap would put both at one
  point, a build tool shows no bubble tag. The track tag shows above the pointer when
  it is on existing track. A third line names the roughest terrain class charged with its
  surcharge, water when the segment crosses water, and the roads it crosses at ground level with what
  they add, each with an icon. Both the tag and the blueprint price breakdown omit terrain and water charges of zero.
  The crossings chip is coloured by
  what they make cheapest for the segment's stretch at ground level (its length from the ghost's
  heights, the route's mean terrain surcharge): tan where a viaduct would cost less (cut and cover
  costs the same), light red-brown where a bored tunnel would, else at grade, the tan thinned toward
  the tag's background by how far the crossings fall short of the cheaper one's extra price; a chip's label and
  value stay on one line, and when the row is too wide whole chips move to the next line. The cost line's price includes
  the road crossings; its multiplier does not. Road tiles landing after the ghost was priced ask it
  again.
- **Shift**: with a tool on, MapLibre's shift-drag zoom is off so a shift-click reaches the tool.
  In the select tool with demand bubbles on, Shift+drag draws a bubble box instead.
- **Ctrl** (Cmd on a Mac, where Ctrl+click is a right click): held with the track tool,
  the ghost and clicks snap to no track, node, station or spot beside track. Nothing joins or branches. The
  real-line ring still applies. Pressing or letting go of the key redraws the ghost at once.
  **Straight**: from a start on track, Ctrl also puts the end on the straight line on from the start, the pointer's
  nearest point on it either way, so the segment has no
  curve; the line is the start's heading (the last segment's end heading, else the first leg of a ghost from
  there, `Placed.dir`). From open ground every segment is straight already. Not while a route follows the
  real network, and not while the street snap switch is on (Snap to roads, or Snap to streets with Tram): there Ctrl
  pauses the snap and draws by hand to the pointer, curved as ever, and the snap returns when it is let go;
  with Tram's switch off, Ctrl still turns the street snap on as before. Ramps
  over crossed track are unchanged (they change the level, not the line); as Ctrl joins nothing, it makes no
  junction and so no flyover. Nothing in the tag says so.
- **The ghost** is drawn as blueprint track (dark blue rails round a light blue middle) with a thin
  outline outside the rails (black; the map's ink, near white, in the dark theme; `ghost` in
  `game/shadeTable.ts`). The middle is coloured
  by the Level or Speed view (the limit) from the preview's fitted geometry; red when invalid. It is never
  thinner than 4 px across its rails with 1 px of outline either side, so a route hundreds of km long
  shows in full zoomed out. The same holds
  for every placement ghost: a dragged corner or node, a moved pick, a crossover, a station's own
  piece of track.
- **Following the pointer**. Between answers the page lays the segment for the pointer's current
  spot with the newest answer's figures. Where the worker draws a different route, the page keeps that answer as
  drawn until the next arrives. This includes an end on track, a real or street route, a route changed by water
  and a push or ramp elsewhere on the route. From a station's spread the page draws each rail with the start
  ramp from the newest answer. It keeps the worker's drawing if the ramp reaches the far end, an eased double
  uses one stroke, the centerline cannot be shifted back or a quad continues as two separate pairs.
  A click takes only the answer for its own spot.
  Before the first answer the page draws a stand-in without figures. From track it draws an arc leaving
  along the track toward the pointer, otherwise a straight line, with heights from the start's level to the end's.
  From a track's end it starts on the rails as drawn there, which a station may have pushed apart, and to open ground
  each rail eases to the tool's spacing by the pointer. The first answer replaces it.
- **Waiting**: when a click has waited on the clock worker more than 300 ms, or no answer has come for the
  ghost for 300 ms, a small spinner leads the tag.
- **Placed blueprint track**. Blue rails ([map](ui-map.md)). A segment is one piece including More, one per
  pair when continuing two older pairs. Construct and inspection work by piece, [Delete](#deleting) by stretch.
  Select and Delete pick independently of drawing settings. Station snaps by family. Reshaping uses design speed.

## Clicks while drawing a route or editing stops

`map/drawTool.ts`, `map/busDraw.ts`, `map/ferryDraw.ts`, `map/stopMarkers.ts`, `ui/ToolNotes.tsx`.
Tags give the applicable gestures. For an open bus or ferry route read “last” as active end and “first” as
opposite end. On a loop the closing point finishes. [Bus Edit route](#drawing-a-bus-line) starts without
extension. Exact stops and platform choices have their own rules [below](#making-and-editing-lines).

| Gesture | Bus and ferry route | Train and tram stops | Manual bus stops |
|---|---|---|---|
| Left click, empty ground | Add a point at the active end | Hint only | Add a stop on the route |
| Left click, a station not in the line | Add that port on a ferry line | Add a stop | none |
| Shift click, water | Place a ferry waypoint | none | none |
| Shift click, track | none | Put a waypoint on that track | none |
| Shift click, the route or a stop | none | Stop one way only, or both ways again | Add a one way stop, or turn the stop there: the way out, the way back, both (a finger held does the same) |
| Left click, a waypoint's dot | Remove a ferry waypoint | Take the waypoint out | none |
| Left click, a middle or the first point or stop | Delete it unless starting a bus extension | Remove it | Remove it |
| Left click, the last point | Save unless starting a bus extension | Remove it | none |
| Left click, a lone point | Nothing | Remove it | none |
| Right click, the last point | Delete it | Same as the first stop | Nothing |
| Right click, a lone point | Delete it | none | none |
| Right click, a middle point | Loop back and save if at least two points from active end | Turn around a loop if offered, otherwise direct to ends | Nothing |
| Right click, the first point | Close and save with 3+ points | Close if possible or explain why | Nothing |
| Right click, a point of a ring | Open the ring there | Open the ring there | none |
| Right click, a point of a route that loops back | Stop looping back | Stop looping back (a turned line) | none |
| Right click, empty ground | Take back the last point | Nothing | Nothing |
| Double click | Save on empty ground while extending, act once on a point | Nothing special | Nothing special |
| Enter, the Save button | Save | Leave the tool | Leave the tool |
| Escape | Save new with 2+ points, clear a lone point, exit if empty, discard an edit | Leave | Leave |
| Backspace | Take back the last point | Nothing | Nothing |

Esc first cancels a bus drag, leaves extension on an edited bus line or cancels ferry insertion, one step at a time.
On touch hold 500 ms for right click. Movement cancels at 8 px for bus and ferry, over 8 px for rail.
Lifting adds nothing. Loop (2+ points or editing
rail stops) prompts for one right-click tap, reset on use or tool change. Back takes back the last or lone point.

## Drawing a bus line

U from any tab starts the bus tool for a new line. Between two points the route takes the quickest path over the
basemap's zoom 14 roads
(`busRoads.ts`; trunk, primary, secondary, tertiary, minor and bus-only roads, and motorways, so the
long bridges and tunnels most cities carry on them). A metre of trunk road or motorway costs 1/1.4 of a
street's and a constructed busway's about 0.62, the ratios of a plain bus's speeds at 44 km/h car streets
from the sim (`bus_road_speeds`). No turn rules. A leg's length and what the quote charges stay road metres,
though the cap compares road time: at most 3 times the straight line or 1 km more than it, whichever is longer.

- Service ways, tracks and paths are left out, except that a plain service road (no driveway, alley or parking
  aisle tag, open to all, at ground level) at most 60 m long with each end within 3 m of a street can be driven,
  and is never landed on.
- Roads join where a road's vertex comes within about 1 m of another road
  at its level, or where two ground-level roads cross, since the tiles drop the junction's vertex from a road
  running straight through it (a motorway joins another motorway, and its own ends join any road).
  A point on one carriageway can hop to a parallel road 4 to 40 m across (absolute direction cosine ≥0.9)
  at the cost of its length.
- With one-way streets ticked (off by default) a one-way street is the basemap's `oneway`: 1 runs with
  the line as drawn, -1 against it, and a street with no `oneway` runs both ways. The route goes round
  rather than back down a one-way street. A line set to both ways, and one that loops back, still runs
  that drawn road in reverse on the way back.
- While the tool is on, the roads it may use carry a teal hint from zoom 11. The fast ones, trunk roads
  and motorways with their ramps, are drawn in blue instead, 1.2 times its width. With one-way streets
  ticked they carry arrows in the road hint's own colour from zoom 15, about 1.2 times its stroke.
  Under the hint, the ground that is in town for BRT (a plain bus moves under BRT's floor there) is
  tinted faintly green from zoom 11: the 2 km zone squares of the street speeds loaded. Where no pack's
  speeds are in, it is out of town (`map/basemap.ts`).

A click within 100 m of a road lands on the nearest one, a motorway
counting 0.6 of its distance and 4 m more. Where that road has no path from the active end,
the search tries up to 400 alternatives within 100 m, each metre of snap cost counting as 3 m of road
with 300 m extra search allowance. The point stays where it landed.
A click, tap or drag onto another bus line's visible stop lands on it within 60 m if the roads reach it.

A route never runs straight off the roads. A click, the first one too, is refused
with a message at the map's bottom left where no road is within 100 m, where no road within
100 m has a path or where the two are too far apart to search (over 100 zoom 14 tiles).
The tag over the pointer says so before the click. A click whose roads are still loading waits,
then reports any failure. Meanwhile the pending leg is hidden. Road legs show in the line's colour,
failures dashed red. Dropping a point where the roads do not reach puts it back. A deletion that
leaves neighbours with no road path between them is refused. Unresolved legs block finishing.

The route shows in the line's colour with the stops the sim would place (ends as small rounded
squares, a ring round each train station it meets, small rings for the stops between from zoom 12.5).
The tag by the pointer gives the road length and the price. What those stops will connect with is lit
as hovered things are (`game/busLinks.ts` `routeMeets`): up to 16 stations with dashed transfer links and
16 connecting lines wider and lighter. Routes passing within 10 m of a crossing stop count, or stops
within 100 m of a non-station stop. The latter transfer links show from 1 m apart.

- **Points**: each clicked point shows as a handle in the line's colour (only while the tool is
  on): a dot with a ring of the map's land colour, larger under the pointer; the **active end**, where
  new points join, is a ring instead. Clicks follow the [table](#clicks-while-drawing-a-route-or-editing-stops).
  Deleting a point joins its neighbours by a new leg. A press on any point dragged 3 px by mouse or
  8 px by touch moves it (the map does not pan), and the legs either side are searched again on every move.
  Escape during the drag puts it back. Over a point the tag says what a click there does, how to drag
  and what a right click does. The network's hover is left out, over the path as over a point.
  A press on the route's path between points (within 7 px, 12 with a finger) dragged the same distance puts a new point
  there that follows the pointer: the legs either side are searched again as for any point, Escape
  during the drag removes it. A click without a drag still adds a point at the active end while extending.
  With a finger: a press within 18 px of a point drags it as the mouse does, the map does
  not pan, and a second finger puts it back. The phone buzzes on a hold.
- **Loop**: with three points or more, a right click on the other end joins the active end to it by road,
  adds a copy of the first point at the end, and makes the line or saves the route if the road reaches.
  A closed route has no active end and no leg follows the pointer. A click on empty ground says how
  to open it. A click on the first point (also the last) finishes. Dragging it moves
  both and searches the legs into and out of it; deleting it or Backspace takes the closing point off and opens the
  route. A right click on any point opens the loop there: the leg leaving
  that point goes, so the route runs on round from the next point and ends at the one clicked, its active end.
  Taking out a point of a ring of three leaves an open route of two. The tag's stop count leaves the closing stop out. A closed
  route is a loop line (track-and-service.md 6.7); Edit route on one reopens it closed.
- **Loop back**: a right click on a point partway along, two points or more from the active end,
  joins the active end back to it by road and makes the line or saves the route:
  the bus runs out, around the loop one way and back the way it came. The route is sent as a loop whose last legs are
  its first ones run backward. Edit route folds it back to the way
  out and the loop, its last point a copy of the one it joins. Extending from the first point, the way out starts at
  the old last point instead, so the loop and the way back still run each leg as before. The joining point acts as a
  closed route's first
  point: a click finishes, a drag moves both copies, and deleting it or Backspace takes the closing leg off. A right
  click on any point of it stops it looping back: the closing leg goes.
  Taking out a point that leaves the loop under three legs opens it too.
- **Finishing** makes the line (selects it and asks its name). The minimum is 100 m.
  Cancel sits beside Make or Save.
- **Edit route** in the bus panel reopens the tool on the line's route with its clicked points and
  the road stretches between them as they were (a straight one from an older save is searched again,
  red if it still finds no road). It opens in plain editing: no leg follows the pointer and a click on empty
  ground adds nothing, but points and the path drag, a click on a middle point deletes it, and the other gestures
  above work. A click on either end of the route enters the **extend mode**, which is how a new line
  always starts: that end becomes the active end, the leg
  from it follows the pointer, clicks add points there, and a click on it again finishes. **Escape** in the extend
  mode goes back to plain
  editing. Save route saves it. Finishing an edit that changed nothing closes it untouched; otherwise it redraws
  the route (final for a constructed route, which pays any longer road). A new bus line is planned
  until Construct. The current route is drawn muted (the map ink at half strength, no stops) under the draft. A
  press on one of the selected bus line's clicked points or stops, or on its
  path between them, that moves 3 px with no tool on opens Edit route and carries on as a drag of the
  draft (a stop becomes a point of the route where it stands, the path gets a new point); the game's route changes
  only when the edit is saved, as one undo step
  (none for a constructed route). Ctrl+Z and Ctrl+Y (or Ctrl+Shift+Z) in the tool step the draft's
  points back and forward and leave the game's own undo alone.
- **By touch**: a tap previews, a second tap or the check places it; a tap on the active end with
  nothing waiting finishes, and a tap on any other point does what a click there does.

### A bus line's stops

- **Stop spacing** (`StopsHead` in `ui/inspector/BusInspector.tsx`): the bus panel's Stops heading
  carries two buttons, Auto and Manual, as the schedule's Buses and Headway pair does; not on a ferry. Under Auto
  (planned or constructed line) a Stop spacing row follows with a stepper from 400 m to 100 km. Its first step,
  400 m, is the automatic placing (track-and-service.md 6.7): the stops are about that far apart and
  every station and crossing is one. A click on the value takes a typed distance in the shown unit (anything
  under 400 m is 400). Under Manual there is no row. When a constructed bus line passes unbuilt bus stations,
  a muted note under Stops says which stations it skips until construction (`SkippedStations`,
  hover lists names when more than one).
  Each step is one undoable edit, the map's stops and the list following at once, and the route tool's
  preview uses the line's stops.
- **Manual** (`map/busStops.ts`): choosing it opens stop editing, the train mode's look and its
  keys (S or the panel's Edit stops button, shown while the line is manual; Enter or Stop editing ends it).
  The first time it starts from the route's two ends. A stop is the train editor's disc, and a hollow marker
  follows the pointer along the route. Stops go only on the route: stations have no marker and take no
  click. Within 120 m of the point on the route nearest a station the line can serve (the nearest of several), the
  marker snaps to that point and the tag names the station; a click there adds the station's stop, on the route, which
  stays at it (a station passed twice at least 1 km apart along the road takes a stop on each pass). Near a
  skipped bus station the marker does not snap, the tag names it and says it is unbuilt, and a click
  adds a plain stop where clicked, which becomes that station's once built.
  Away from stations, within 60 m of where the route passes nearest another bus line's stop that is within
  100 m of the route (`BUS_XFER_M`, demand's station merge), the marker snaps there and the tag names
  that line, so the stop is one place with the other line's. Unsnapped, the tag still names a line with a stop within
  100 m. It snaps along the road under the pointer only, never across to one driven the other way. The marker skips a snap to another bus line if that would put the stop within 120 m of a station pass the
  line can serve. On an open route it stays between the two end stops, or goes back to the start if the first was removed.
  Holding Ctrl (Cmd on a Mac) while placing turns both snaps off: the marker, and the stop, go where the
  route is nearest the pointer, within 8 px of it, and the stop is never a station's (`HandAt::Exact`, saved in
  `LBE1`; the Ctrl-placed point keeps that through a redraw). It still needs the route's road and stays 50 m
  along the road from any other stop; demand still joins it to another line's stop within 100 m, and the tag names that line.
  Where another stop is in the way (or adding here would remove a stop you placed) there is no marker
  and the tag says why, on hover and on a click or tap: within 50 m along the road of another stop,
  or already a stop at that station. A loop's automatic half-way stop gives way within 50 m.
  The marker always sits where the stop will land, with or without Ctrl; where it is snapped the tag has a
  last row explaining Ctrl, and holding or letting go of Ctrl moves the marker at once.
  **Shift click** (T-8198; with a finger, holding) makes a stop one way, where the buses drive the road both ways: on the
  route it adds a stop for the direction of the road clicked (the way out where both share the very road), or for the other
  where that is too close to a stop. At the very point of a one way stop it makes that stop serve both ways instead of adding a second there.
  On a stop it goes from both ways to the way out, the way back and both again, passing
  over a choice another stop is in the way of. The tag names the next one, and holding Shift moves the marker to where the one
  way stop lands. Everywhere else a shift click does what a click does, on the line's first stop too; a loop's last stop between
  its ends can turn but not go. A one way stop has the half dot on the map and in the panel's list, as on a train line.
  A click on the route adds a stop, a click on a stop takes it out, each one edit and one undo; the
  last stop stays and a line keeps two stops. The route's start is a stop to begin with and comes out like another
  (the line still runs from it, its first stop is then the next one, `BusRoute::first_off`, saved in `LAF1`); a click on
  the route's start puts it back. A bus station within reach of another station is a stop of its own: a stop
  at one station holds off no other station's, and two bus stations, or a bus station and a train station, are two stops
  however close (train stations within 100 m of each other along the road are one stop on Auto, and on Manual each
  can have its own). On a loop the closing stop is the end, and the last stop between offers no removal
  (it takes no plain click); on a route that loops back a stop on the way out is drawn on both passes,
  and a click on it takes out both. Choosing Auto (or any spacing) leaves Manual but the sim keeps the placed stops for the
  session (`BusRoute::hand_kept`, not saved): choosing Manual again gives them back, and a redraw in between
  keeps those within 200 m of the new route. A line's two end stops are drawn like its other stops in Auto
  and Manual alike.

## Drawing a ferry line

O from any tab starts the ferry tool for a new line. The player places ports, and waypoints where the route must pass; between
them the route is found over the basemap's water (track-and-service.md 6.8), never drawn by hand.

- **A click** within the reach of the shore, on land or on the water, puts a new port on the nearest shore.
  The reach is 40 screen pixels of ground at the pointer's zoom, at least 200 m and at most 1500 m
  (`portReachM` in `ferry/route.ts`). A port's landing is where the line from the click to the nearest cell of the
  other kind (water from
  land, land from water) crosses the shore, its berth in the water where boats stop, named as a new
  station is. Before the click the pointer shows that port where it would go, a circle on the landing
  and a line to the berth in `--ferry-ghost` (dark blue in light, light blue in dark). A click on a port
  the network has (within 10 px or 30 m), or one whose landing would fall within 30 m of such a port's,
  stops there, so lines share ports. A click on water farther than the reach from land is refused,
  and on land farther than it from water. The tag over the pointer says which before the click.
  The tag keeps the last answer while the spot under a new position is asked. No tag shows on touch (a tap places
  the port at once), over a lone first port, or while the tiles have not loaded (a click then says so). The
  water worker asks the style for the basemap's tile address until it has one, and a hover or click that gets no
  answer in 40 s is dropped, so the tool never waits for ever. From the active end's berth a
  dashed leg in `--ferry-ghost` runs to the berth the next click would join.
- **While drawing** each port is a circle on its landing with a short line to its berth, the active
  end larger; the route between is dashed in the line's colour, grey and straight while it is
  searched, red and straight where no water joins two ports. The tag gives the route's length and the
  price of the ports not yet constructed (US$10M each; the route is free), and how many ports; a leg
  with no route blocks finishing.
- **Ports as handles** (the bus tool's gestures): new ports join at the active end unless the player
  chose Add a stop after in the Ports list. No dragging: a port is moved by taking it out and placing another.
  See the [click table](#clicks-while-drawing-a-route-or-editing-stops).
- **Loop**: with three ports or more, a right click on the other end puts the first port again at the end
  and makes the line, as for a [bus line](#drawing-a-bus-line). A new port closing the loop is sent as
  `again`, so it is added, counted and paid for once. A closed line takes no new port. The panel locks
  order. Removing first or last opens the loop.
- **Loop back**: the line runs out, round and back as a loop (A B C D B A). Edit route folds it to
  A B C D B. A right click on any port stops it looping back.
- **Extending from the other end**: new ports go on the last port (the active end). A shift click on the
  other end of an open route (not a loop, two ports or more) makes it the active end, so new ports go before the
  first and the pointer leg starts there; a shift click on the last port switches back, and Backspace takes back
  whichever end is active. The other end's tag explains the switch. Waypoints waiting
  after the last port are dropped by the switch. Mouse only; a finger has no Shift.
- **Waypoints**: a shift click on water puts a point the route passes through without stopping.
  On touch, once a port is placed, tapping open water (outside shore reach) or holding a
  finger 500 ms on water near shore places a waypoint, tapping a waypoint removes it, and dragging a waypoint moves it
  (dropped on land it goes back; a second finger cancels the drag). While a new route is drawn it goes after the
  last point placed, and that leg alone is searched at once. A plain click places the next port and searches only
  the leg from the last point. Waypoints after the last
  port when the line is made are dropped; Backspace or a right click on empty ground takes the last one back. In
  Edit route (both ends already there) a shift click goes on the leg, and between the waypoints already there,
  where it adds the least straight distance. A shift click on land is refused, and with no port placed.
  A leg that finds no route is drawn red. The points placed stay. With Shift held the tag says what
  a click does, or the refusal, and dashed ghost lines join the pointer to the point before it
  (and, in an edit, the one after). Without Shift the tag offers a port by shore and Shift over water.
  Each waypoint is a dot in the line's colour, as a bus route's points: a click takes it out, a drag moves it
  (dropped on land it goes back), a right click does nothing. Waypoints are free, saved as the route's kind 2
  points and read back by Edit route; a line that loops back passes its way out's waypoints again on the way
  home. The panel's port list keeps a leg's waypoints while its two ports stay side by side. A tap on one takes it out.
- **Finishing** as the bus tool: fewer than two ports is refused, and so is a leg with no route
  (the refusal names the pair). New ports are added with the line as blueprint ports.
- **Edit route** in the ferry panel reopens the tool on the line's ports and its saved route, which is
  searched again only once a port changes. Redrawing is free; a constructed line pays for its new
  ports at once.
- **By touch**: a tap places a port at once; the check finishes.

## Snapping to the real network

With snap on, the track tool follows the [real network layer](ui-map.md) (`map/realSnap.ts`,
`workers/realRoute.worker.ts`).

- **What each track type follows** (`game/realFollow.ts`, one table for the router and the layer):
  train track follows rail, light rail, metro, monorail, funicular, narrow gauge, heritage, freight, abandoned
  and under-construction rail, never tram rail; tram track follows tram and light rail, and rail, metro, funicular,
  narrow gauge, heritage,
  freight, abandoned and under-construction rail as other families (tram-trains and street running share rail
  track), never a monorail. While a type
  snaps, the layer draws only what it follows: under All, all of that, used or not; under Passenger the
  passenger track, with every tram line added for tram track. Freight, abandoned and under-construction track are
  each their own family. Each kind is its own family but rail and light
  rail (one for train track) and tram and light rail (one for tram track). For tram track the 60 degree turn
  rule takes each chain's heading 10 m in, not 30, as a 12-15 m junction curve running on into the cross street
  reads as a sharper turn over 30 m; the graph keeps tram track's shape to 0.5 m (other track to 3 m), as a corner
  curve cut into 20 m chords reads as a turn over 60 degrees. Snapped tram track is off-street
  tram track, its corners fitted with tram curves ([track-and-service.md](track-and-service.md) "Tram track").

- **The ring**: within 12 px of a drawn real line (the layer's own rendered features), the ring
  sits on the line where a click would snap. A first click on open ground there starts on the line;
  a first click on the player's own track starts there as always, and the route begins from the
  real track under the click.
- **The route**: with the start within reach of real track, moving the pointer near real track
  asks the router worker for a route right away. During a search or fit, only the newest point
  waits. Its search starts as soon as the fit finishes or the route is refused, even while the
  clock worker prices the previous route. A click or 120 ms at rest at a new point interrupts
  the older search or fit. Leaving real track cancels the preview at once.
  The route is the cheapest over the graph files
  (`packs/realgraph/<cc>.rgr`: the drawn track, and short undrawn track joining it at two points or
  more, at most 3 km a group, so a tunnel portal or station throat no line runs over leaves no gap;
  tram sidings, diversions and spurs among it, not depot yards, so a city's tram links no line is
  mapped over join up), every chain within the snap radius (plus 20 m) a candidate at
  either click, its distance from the click counted twice; where the two clicks' candidates share
  no family (one on the metro under a main-line station, the other on rail), each click also takes
  the other's family within 400 m; no turn sharper than 60 degrees where
  two chains meet; every other family than the first click's nearest track's at three
  times its length, so a subway click follows the subway and an intercity route keeps off it;
  high-speed track (flag 8 in the graph) at 0.8 times its length. Otherwise a metre
  costs a metre. The length shown and built is the real one. A long way around is allowed: the
  player sees it in the ghost before clicking. A
  region's graph is fetched when the view, a click or the search first reaches it (a border
  junction loads the neighbour's file, joined by OSM node id). The search stops after 2 s of its own
  work (time spent fetching a neighbour's graph is not counted), 30 s elapsed or 3 million states,
  checked every 20,000 states. A border junction waits only for a neighbour's file not fetched yet.
  The real line is drawn as the ghost, then the corners fitted to it at 25 m (tram tries 10 then 25 m)
  are previewed by the clock worker and replace it with the usual tag. While the pointer moves,
  the newest finished route and tag stay until a newer answer replaces them.
  The router checks for cancellation every 25 ms. A search
  or fit over 300 ms shows the small spinner in the tag. The fit lays the curves out for the
  target max speed, as drawn track is (with High speed picked, 320 km/h); changing the
  elevation, the track or the target max speed fits the route again.
- **The second click** places the route as one segment: one edit, one undo step, Shift or keep
  placing carrying on from its end. A click before the route is ready waits for it. It ends on the
  player's own track when the pointer is on it, else at the real line's snap point.
- **What the start reaches**: from the first click until the segment is placed or dropped
  (Escape, a click on the start, the snap switched off), the real track a route from the start
  could run over is drawn over the layer in the layer's colours at 0.9 opacity and a little wider,
  and the rest of the layer drops from 0.4 to 0.25. Reachable is the search's own moves without
  its costs: every chain from the start's candidates on through junctions with no turn over 60
  degrees, either family, the whole joined graph with no distance limit. The router worker works it
  out once per start and sends the chains crossing the view and a quarter of it around, vertices
  1.5 px apart and chains under that left out, again on each move or zoom; a region with no graph,
  or one not yet loaded (the regions at the start and up to four in view are loaded first),
  counts as unreachable.
- **Nothing joins them** (two networks that never meet): a red straight ghost and the reason in the tag.
  The click places nothing and says so. When the search ran out of its budget first, the tag says so.
- **Away from real track** the tool draws an ordinary segment.
- **Where no graph exists** the tool places track as with the switch off: no ring, no
  search, no reach. The router worker sends the page the outlines (noritetsu's `regions.json`) of
  the regions listed in `packs/realgraph/index.json`; a point inside one, or within 0.05 degrees of
  one (outlines are coarse at coasts and borders), is covered. Until that answer comes nothing is.

## Placing stations

Over cable, if the tracks under the pointer refuse the station, the station tool also tries nearby loose cable
ends within E14's reach. This lets a click on the far half of the old station reach the new cable.

- **A station kind is one row of `STATION_KINDS`** (`game/modes.ts`), which names the track it stands on; its platform
  range is that track's in the simulation, in 20 m steps, and each kind remembers its own length. A monorail station
  goes on monorail track only, or lays its own on open ground, at ground level or higher.
- **A click draws the station at once** (`map/stationAhead.ts`, `game/pending.ts`): the ghost's box
  is drawn as the placed station (bus and open-ground stations too, an open-ground one with its piece of track) until
  the network holding it is drawn, kept while other spots near are tried; a refusal takes it away with the notice.
  Not when the ghost is red or held.
- **The ghost** is the platform's full box at its true length at every zoom: blue where a click would place it and
  red where it would be
  refused, fixed colours with a thin white halo; a refused spot shows the reason in the tag. On
  an older save's two-pair quad it is on the pair under the pointer only, as the station will be. The track
  ghost of a piece of 4 draws each track where it will be built, as built track of 3 or more is drawn. With the
  pointer off the map, no ghost, ring or tag shows for the station, track and delete tools,
  except a track segment being drawn, whose ghost and tag (its price, or why it can't be built) stay
  where the pointer left.
  **First frame**: the page works out at once where the click would go and whether it would be taken
  (`map/stationSnap.ts`). A spot is refused when the
  platform (half its length each way, all of it from a dead end node) and a station's reach beyond
  come within 1 m of the next station, junction or track end, a drawn route's plain joints within
  reach joined through along platform continuations, or when a flat crossing or ramp is under the platform.
  The first frame checks ramps from 1 m inside each end of the platform.
  Then the clock worker tries the real edit and its answer replaces the guess.
  A refused spot stays where the guess put it. The click tries the ghost's spot first.
  The worker's last answer for each track is kept within 16 px for the network, platform length
  and snap scope it was given in, including answers for spots the pointer has just left.
  Lateral changes are checked again. This carries refusals the layout cannot explain
  (water, other crossings, curves, cash). Unjoined boxes and picks stay in the same lane within 64 px.
  Near a refusal (64 px) the ghost stays red over an unconfirmed acceptance or keeps the worker's room mark and reason.
  Where 7 or more candidates are under the pointer and the worker has not yet confirmed the guess,
  the ghost stays as it was if it was within 15 px, else shows nothing until the answer.
- **What is under the pointer**: the ghost and the click take the first spot the
  track model would accept (the same trial edit as above), each at the point on its track nearest
  the pointer, tried in this order: the tracks within 4 px of the nearest, then the rest within
  15 px by distance to fill to five (`map/trackSnap.ts`). Hits clamped past an end drop out except the nearest.
  The station tool never snaps to mid-track nodes. When no track is within 15 px and Ctrl is not held,
  up to five dangling ends within 30 m ahead and 8 m past the outer track width are tried.
  Among the near tracks the order is: one where the station would not meet
  a station (none within the two platforms' reaches along the track, up to a junction), blueprint
  over built, the track the last station of the session went on (from its node along the track to
  the next junctions), then the nearest (`map/stationSnap.ts`). A spot that would be refused never
  wins over one that would be accepted; when none is accepted the ghost shows the first one's
  reason.
- **Where it lands** (`docs/track-rules.md` R43, E14, E15): a station goes at the clicked point of a
  track under the pointer, or is refused there with the reason. Track type, spacing and construction status can change
  along a platform (R1).
- **Room along the track**. For a room refusal (R42), the preview and tag name the obstruction on the side
  short by more. It can be a track end, another station, a junction or tram track
  meeting train track. A red dot marks the node. Where no nearby spot fits, the tag says how long a
  platform fits there. A platform on a ramp is refused too (`PlatformNotLevel`). A click whose platform would reach a loose end,
  or up to 30 m past it, puts the station against that end (E14).
  A longer platform takes the place nearest to today's that fits while still covering all of today's, growing toward
  the side with room; shortening at a loose end keeps that end (E31). A click over an existing platform adds platforms to its
  station (E15). Holding Ctrl (Cmd on a Mac) only turns off the snap past a loose end.
- **Placement help**: with the pointer snapped to track the tag says how far the
  spot is, in a straight line, from the station placed last in this session (nothing before the first),
  then roughly how many local trips there are within 1 km (1 mile in US units; within 500 m, 1,640 ft,
  for a bus station, `CORRIDOR_M` in `map/busLayer.ts`), two significant figures from 50 up, the exact count below that,
  over a thin bar of its size on a log scale, empty at 1,000 and full at 1M, ticks at 10k and 100k
  (`NEAR_BAR_*` in `map/toolParts.ts`). The count is the day shown. It is the Homes and Destinations bubbles' legs
  (all purposes) over the cells whose centres
  are inside the circle. A trip with both ends inside counts twice. The station tool includes the
  focused zone and up to three nearby zones at bubble zooms, even with bubbles off.
  While waiting for a zone in the circle, the tag shows progress below the count so far,
  or on its own if that count is zero. The first drawing gives an estimate. The last count stays
  until its replacement arrives. With trips off, a failed load or only zones outside that set,
  the tag omits the row if it has no count.
  A refused spot shows only the reason. Rings at 1 and 2 displayed units (tram and cable 0.5 and 1)
  are labelled at the top in fixed 35% grey. Bus stops get the same rings as tram stops at the snapped
  first stop, at the end being extended and at the stop preview on a route in Manual.
  A bus station gets one at its count radius (`stationRings` in `map/stationTool.ts`).
- **On open ground** (`map/stationFree.ts`): with the pointer further than the snap radii from track and nodes,
  a ring marks the spot and the tag offers a station over the placement help. The first click is one end of the
  platform; then the platform points
  from it toward the pointer, at the station length set, with its own straight piece of track 10 m longer at each end
  drawn as the track ghost (each track where the station lays it, pushed apart by its platforms, once the worker has
  answered for the spot; a moment before, one stroke on its line), the tag giving direction, track length, price for
  both and the help, or the
  refusal in red. The second click places both as one edit; the pointer within 8 px of the first end keeps the last
  heading. Esc, another tool or another kind drops the first end. By touch the first tap places the end and the next
  places the station toward it; the bar's cancel drops the end. Resting on incompatible track at the same level shows
  why in place of the start hint (and as a second row if the first end is refused there).
- **Bus station**: never on track. The ghost is a tram stop's box beside the bus route, busway or road the
  station would take (track-and-service.md 6.7 "Bus stations"). With none of these
  near, the tag says so in red. The ghost is also red, with the sim's reason, where the click's own edit would be refused.
  A click or tap places it at once. The tool looks for routes or busways within 80 px clamped to 50–400 m.
  With Bus station picked manually, roads within 50 m count too. The route wins unless a road within 8 m
  beats it by more than 8 m. The station goes 10 m to the pointer's side.
- **Port** (`map/stationPort.ts`): a port on no ferry line, found as the ferry tool finds one ("Drawing a
  ferry line"): the same ghost, tags and refusals, and a pointer on a port the network has, or a landing within 30 m of
  one, says its name and refuses. Where the click's own edit would be refused
  the ghost goes and the tag is red with the sim's reason. A click or tap places a blueprint port (US$10M),
  which a ferry line drawn later stops at as at any port.
- **Auto** (`map/stationAuto.ts`): the first button of the kind group. With Train station the only kind left, Auto
  falls back to it. First match
  wins: offered track in bar order among families within 4 px of the nearest, a bus route or busway
  (15 px, maximum 400 m), a shore the Port station would take, with or without a ferry route.
  A prior port choice can stand pending a new shore answer. With none of these, no ghost or tag shows and a click
  places nothing, also where the shore map hasn't loaded. The ghost is that kind's, and the tag's trips row starts
  with that kind's toolbar icon. A click, tap or confirm finds the kind again at its own spot, and a zoom with the
  pointer still finds the ghost's again.
  Auto never starts an open-ground station.
- How a new station is named: [track-and-service.md](track-and-service.md) 6.1. A double click on
  the name in its inspector renames it.

## Crossovers

There is no crossover tool. The game lays the crossovers lines need unless Auto-build crossovers is off
([R33](track-rules.md), on by default); the player draws any other crossing track between two pairs where
lines should change over, or draws single track between any two tracks of a 2–16 track bundle, spanning plain joints
or existing crossover nodes, bounded by the track kind's minimum curve radius. A crossover that crosses intermediate
tracks of its bundle or another crossover (scissors) creates per-track flat-crossing conflicts only on the crossed
tracks and shows the flat-crossing X mark at each diamond. A crossover an old save holds loads as two plain pieces
of track limited to 50 km/h, selected, constructed and
removed like other track. Tram track takes crossing track as rail does.

## Deleting

Hovering shows what a click removes: a stretch of track
drawn red, a station or a
flyover ringed, its name by the cursor. The red goes with the pointer leaving the map or the tool
changing by any route, and a delete's late reply does not draw it again. On track, the station and the stretch come from the same
`TrackApi.delete_stretches` row. In All tracks, pointing at a platform picks its station,
even across a joint, out to the actual cut or the end of a short stub. Between two kept stations
the pick changes halfway between their middles. A bare track beside a platform goes alone, including
at a joint. A siding under a station box still goes as track. With stations hidden, the neighbouring
track stretch goes instead. If only the station's own track remains, nothing goes and the tag says why.
On a piece with an interior station, a gap too short to cut beside a station belongs to that station.
Between two planned branches such a gap goes with the next stretch.

**Keys**: with the Select tool's pick, Delete or Backspace removes it; with track or a station selected and no tool on,
Delete or Backspace is its Remove button; with nothing selected, Delete picks the delete tool; while drawing, Delete
takes the last segment back like Backspace. The length by the cursor is what the click removes.

- **Scope**. The Delete tool's bar switches between **All tracks** (default: every track in that segment)
  and **One track** (only the single track under the pointer). Holding Ctrl temporarily flips between the two.
  One track skips flyovers, buses and buildings. Station dots win in both modes. At platform zoom One track
  picks the indicated track even at a station, taking its platform on the station's own piece if another
  remains. Last platform or platform beyond a joint picks the visible station.
- **Cut**. A track with a platform keeps the platform plus a 4 m stub (for both node stations and anchor stations),
  while a track without a platform goes straight through. The hover asks `TrackApi.delete_stretches` once per piece
  and world version for all stretches along the piece in 2D plane fractions, including cuts at stations and
  (on pieces with a station inside) planned branches and crossovers. On track without a station inside the piece,
  the whole piece is drawn red at once and narrowed when the answer lands, while on a piece with a station inside
  the old red stays until the answer. A removal the track model refuses shows no red, the tag saying why.
- **Confirmation** (`game/remove.ts`). Shift skips it. Otherwise the game asks for built work, big deletes, effects on
  lines or a failed line check. Esc keeps. **A big delete asks too** even on blueprint, over 10% of network
  length with threshold clamped to 5–50 km. Inspectors and selection use the same rule. A trial reports lost
  stops or waypoints, rerouting and stopped service per line with bullet, first five then remaining count.
  The whole trial rolls back even with pre-existing problems. Small blueprint track touching no station
  and carrying no line can skip the check.
- **Result**. Track and stations disappear on click or confirmation. Lines ending there are trimmed immediately.
  Other reroutes follow the worker. A refusal puts them back. Simply joined pieces merge after station removal.
  No refund. One undo restores track, stations and lines free, including constructed work.
  Rail lines are removed in their panel. Where no track intervenes Delete can take a bus route with its line,
  planned immediately, built after confirmation. Removing a ferry line keeps its ports and needs no confirmation.

## The Select tool

A pick holds blueprint track and stations if any, otherwise built track and stations. The tool provides
a box because ordinary drag pans and Shift+drag zooms outside it (`map/blueprintBox.ts`, `game/blueprintPick.ts`).

- **Modes**: the tool's bar holds three icon buttons, the choice remembered in the browser. **Blueprints, or built
  track if there are none** is the default. **Built track only** passes over blueprint on every pick. **Demand
  bubbles**: a left drag
  draws the demand box at once, as Shift+drag does while plain selecting (a plain drag replaces the bubbles
  selected, Shift+drag adds or takes the far ends, as there); a click picks the bubble under it, Shift adds, a click on
  none clears; a finger pans and a tap picks. Picking a mode drops the pick it would not make (all of it for Demand
  bubbles), and Demand bubbles turns the bubbles on as last shown when they are off. While the tool is on the
  selection bar sits under the bar (on a phone, over it).
- **All tracks or One track** (`game/ui.ts` `selectScope`, `oneAsked` in `game/blueprintPick.ts`): the same
  bar's two buttons, as the Delete tool's (not in Demand bubbles), remembered in the browser. **All tracks** (default)
  picks as below. **One track**: a click picks the one track under the pointer at once (clicking it again keeps it),
  a double click traces that track (Shift adds it), a tap or a first Shift+click takes that track. Holding Ctrl (Cmd
  on a Mac) flips between the two for a click or double click. Plain selecting has no bar but follows the same
  setting, Ctrl flipping it there too. Whether a line drawn on the track is picked first is the view's
  ([Picking](ui-map.md)). The map shows exactly what is picked, everything else muted, with no mark. In One track
  the pointer's hover lights no whole piece.

- **Dragging the pick**: a left drag that starts on picked track or within 9 px of one
  of its nodes (a grab cursor there) moves every movable node of the pick by the same offset,
  previewed as a node drag is: the nodes a box held inside it, and for pieces picked by a click,
  a double click or Shift+click both their ends; picked stations. A
  piece with one end outside the pick stretches to follow. Track between two moved nodes keeps its shape; track to a
  node that stays bends as in a node
  drag (`TrackApi.move_nodes`). One undoable edit. A press there without a drag is a click.
  While the tool has a pick, every movable node of it has the white square of a draggable point
  (from zoom 9), and the squares move with a drag; the drag shows each curve's speed
  label on the previewed track and, where it cannot be moved, why, as a node drag does.
- **Left drag** elsewhere draws a box. It picks the track with both its ends inside it (a piece the box
  only cuts across is not picked or highlighted, so the pick is what a drag moves) and stations whose
  map points are inside it, even below zoom 9 where station symbols normally disappear. The platform
  crossing the box alone does not count. A junction goes with its track. The pick follows the box live
  and keeps blueprints if the box holds any, otherwise constructed pieces.
  **Shift+drag adds** to the pick, and the sum keeps one kind by the same rule (constructed pieces
  drop out once any blueprint is in). A click picks the piece under the pointer (a station first from zoom 9,
  blueprint over constructed), a click on nothing clears the pick. A piece that is constructed or
  removed leaves a blueprint pick.
- **4 tracks picked whole** (`map/trackPick.ts`):
  for Select, plain selecting and the track hover's count icon, “whole” is the piece under the pointer and, for each
  other slot of its bundle, the piece nearest the point within 15 m, built as the clicked piece is.
  A click picks each piece from end to end through all its stations. A click on track that is already the whole pick
  narrows it to the one track under the
  pointer, on any count (the track of the piece drawn nearest the pointer, whatever the count),
  and the next click picks it whole again. Under a line, plain selecting's repeat click goes line, the whole, the one
  track, then the line again.
  A + above and below the picture adds a track on that side along every segment of one whole place or
  one unbranched stretch through shared nodes (stations and crossovers left out), as blueprint on built
  track too, paid on Construct, with its price in the hover.
  On a stretch the bar shows the widest selected piece. The minus beside each plus fades the outer arrow on
  hover and takes one track off that side of the widest selected pieces on click. The pieces stay selected.
  The minus is hidden on single track. It uses Remove's confirmation and Shift-click shortcut.
  For a finger the minus sits left of the strokes and the plus right of them, each side's pair in its own row,
  40 px wide and reaching 40 px high.
- **Track picture** (`ui/TrackPicture.tsx`, `game/oneTrack.ts`). The bar shows the place's tracks as short strokes
  from its north side (west for north-south track), in the order they are drawn across the place, red where trains
  head east (north), blue the other way, grey both
  ways, each with a small arrowhead at the end its trains head to (both ends two way), the picked ones bold; a
  click on a stroke follows that track through the selected pieces until the track count changes or the trace ends.
  Until the next edit or undo, another arrow follows its track within the original selection and clicking the picked
  arrow again restores that selection, including any stations. Right-click flips a one-way track or turns a
  two-way track one way (taking the way its one-way neighbours agree on, R65); Shift-click toggles one-way and
  two-way; Alt-click (Option-click on Mac) makes a set track automatic again. With one track of a double picked, Remove
  takes that track alone. A double becomes single track running the other track's way, set as the player's, keeping
  its joins and offset. A piece of 3 or more keeps the other tracks' keys, ways and joins, and a station across it
  keeps its surviving platforms by key. Its lines take
  another way through their stops, or show broken when they have none. Changing direction on a picked
  stroke acts on the picked tracks with single track's question, notice and spread to junctions. By default a double
  click picks the
  runs of all the tracks there; on track that was already the pick there (whole, or one track of it) it **traces the
  track under the pointer** instead (`traceAt` in `map/trackPick.ts`, `TrackApi::trace_track`): that track
  of every piece out to the nearest branch points both ways, through stations (single track: its pieces). Which one
  is decided by the pick before the double click's first click, so nothing waits on a timer; plain selecting does
  the same. The panel of a traced track sums its length; Remove takes that track on every piece in one edit
  (`delete_station_track`). **Shift+click with tracks picked** (one, several or traced) on a track of the same place
  adds it, or takes it out when it is picked, following that track through the picked track (`toggleTrack`). Further along the line it extends every picked track along the shortest way to the piece clicked,
  whichever of its tracks is under the pointer (`tracksTo`): through stations, joints and junctions, on to a piece of as
  many tracks that carries straight on, in the same place from the left, never past a loose end, so the bar's track
  picture then changes the whole span's way at once. Where no picked track gets there (another track count, no
  connection, a detour as in "Runs") it adds the clicked track alone; a clicked single track follows "Runs" and the pick
  becomes whole pieces. Once every track of the picked places is picked, the pick is the whole of them again. With whole
  places picked, Shift+click adds or takes out all the tracks of a place. A finger's tap is a Shift+click throughout.
  While a piece is only partly picked, Direction, Remove, Rebuild and any type button that fits (`typeFits`: a type the
  piece can hold beside what it has, or one that cannot join it) act on the picked tracks (`trackMasks`, the sim's
  `tracks`). The bar counts tracks ("2 tracks selected"). Any other type button (a joining type the piece cannot mix,
  such as Tram on train track), the + and - buttons and the level, speed limit, Copy, Construct and Enable/Disable
  controls are greyed, since they change whole pieces (`partlyPicked`). A piece with every track picked is removed as a piece, in the same
  edit. See
  [Adding a point](#reshaping-blueprint) for split mode.
- **Runs** (`runOf`, `pathTo` in `game/blueprintPick.ts`): by default a double click on track picks
  its run, every piece out each way to the next junction or track end (through stations and
  joints where only two pieces meet, and past crossovers, which make no junction and are picked alone),
  stopping where built track meets blueprint; with Shift held it adds the run. Shift+click on
  unpicked track adds it and the shortest way there along track
  of the pick's kind (by length, from any picked piece's end); with no such way it adds
  the piece alone, and so does a detour: a way more than 3 times the straight distance from the clicked
  piece's ends to the nearest end of a picked piece, plus 2 km (a parallel line joined only at a terminus). A
  Shift+click on a picked piece or station takes it out; Shift+click on a
  station adds it. The same rule holds while plain selecting. The tool's hover says so.
- **Right or middle drag moves the map** while the tool is on; the wheel and arrow keys work as
  always. The map's own left drag is off for the tool's time.
- **The selection bar** (`BlueprintBar` in `ui/Blueprint.tsx`) sits at the top centre of the map while anything is
  picked: with the tool, and while plain selecting. On a map column over 1350 px it sits on the demand buttons' row,
  clear of the status tag. It sits beside the station buttons at 821–1350 px and beside search at
  820 px or less. It appears and goes in one step. Bars wrap within 640 px, allowing 300 px either side when possible.
  On phones one row scrolls across the bottom below notes, with icon and short count, icon actions at least
  36 px and one level button opening choices above (hover current level or mixed).

- Top row gives the total count (hover for status and separate track and station counts at any zoom),
  track length (hover daily upkeep once built), track picture,
  levels, type, Add point for track, Speed limit and Copy. The common level or kind is solid, none for mixed.
  The bar always offers regular track for a pick with any changeable track. It also offers high speed,
  tram, monorail, rubber-tired metro and maglev when enabled in [Modes](#the-build-tab), present in
  the game or selected. High speed and maglev show their price factors on hover.
  Blueprint type changes are free, one undo, by Rebuild rules including station and line conversion,
  dwell and turnaround. Refused pieces count separately, already matching pieces as set. Successful
  blueprint level and kind edits also set the drawing tool.
- Bottom row offers **Construct** at one price for selected blueprint stations and track at any zoom, even disabled
  (on built pieces only added tracks, even with one picked). Red if unaffordable. It takes C from Build.
  Then Rebuild for built, or **Enable** if any blueprint is off, **Disable** otherwise, then Remove.
  E switches in Select only, so the key is left out in plain selection. Each switch is undoable.
- Disabled pieces stay grey, saved and excluded from Construct all and total. Build shows disabled cost
  even at zero, hover for pieces and exact sum. The price is the value left after trial construction so relaying a
  crossover doesn't reduce it. Double click enables all in one undoable edit.
- Esc clears the pick then leaves Select. Switching directly between Select and plain keeps the pick.

- **Speed limit**: the limit for every picked piece, blueprint or built, free and at once (no Rebuild).
  The speedometer opens a stepper. It stays open while any limit applies and after stepping up to the top
  until closed. It steps by 10 km/h, 40 up to the highest top speed in the pick, showing the speed all the picked
  track runs at (the lower of its limit and its kind's top),
  "Mixed" when the pieces differ; from mixed a step down starts from the slowest piece and a step up from the slowest
  piece still under its own top (`nextLimit` in `game/pieceLimit.ts`), so a piece at its top never holds the rest
  back. Each step sets every piece to that speed
  in one edit and one undo; a piece whose top speed it reaches or passes has no limit. The toggle off takes every
  limit off. On the phone's one-row bar too.
- **Level** (`TrackApi.set_edges_level`): a button puts every picked blueprint stretch
  on that level, one undoable edit: each piece's corners, and every node all of whose track is picked (a joint, a
  loose end, a
  junction, a blueprint station with its platform), so a picked run has no ramps at its joints. A
  node with other track keeps its elevation and the picked piece ramps to it inside itself (straight or with corners),
  except a blueprint
  station: it goes with the pick and ramps on the blueprint track beyond it. Pieces that cannot
  change are left as they are: a piece with a constructed station on it at another
  level (construct the track, then rebuild), a piece with no room for its ramps to staying ends, and pieces the
  track model refuses
  there (a ramp with no room, a crossing between levels); those are tried group by group (pieces
  joined through moving nodes), then a refused group's pieces one by one with their
  ends kept. The message says how many changed, or that none could.
- **Rebuild** (`game/rebuild.ts`, `sim/src/track/wasm/rebuild.rs`): on built picks the level and type buttons only
  choose. Nothing is chosen at first. Choices stay while picks overlap, except levels below a new minimum. The
  Rebuild button is active when the quote has changes or refusals. The track and the
  stations keep their ids, so every line keeps its stops and path, stations keep their names and upgrades, and
  nothing is deleted. The level is set as for blueprint, and the track type as for blueprint.
  A change to or from monorail, rubber-tired metro or maglev needs all the track joined to it.
  If one piece cannot change, that whole connected group stays. Crossovers follow their hosts.
  With only some tracks of a piece picked, a type button works where the piece can hold both types or where the two can't
  join at all (`typeFits`); the picked tracks then get a piece of their own, and the pick follows them (`followTakenOut`).
  Rail made tram takes its stations (cut to 80 m tram stops where all their track is tram) and lines (tram lines
  once they stop at a tram stop) with it, and tram made
  rail the other way. Every station on the picked track takes the new level, picked or not, and one at an end of
  the pick ramps on the track beyond it. That stretch is drawn in the
  pick's band as far as it changes, even when selecting normally, and counted in the hover's length, the
  question and the price. A piece the track model refuses (no room to ramp inside it to an end that stays,
  a crossing, a curve too tight for
  trains, track under a train line that would then run on tram track, one side of a station only) is **refused**:
  the quote names it, the map outlines it in red over the pick's band, and the hover and the question count it.
  It stays as it was, and the rest
  ramps to it. While choices stand, the changed pieces are drawn on the map at their new track type
  and level: a piece that would end on a ramp keeps its
  look until rebuilt, and stations are not redrawn. When nothing can change, Rebuild asks nothing and says why.
  The price is the full price of the changed track, of the
  stations whose level or type changed (picked or not), and of any new or changed flat crossings on built track,
  with nothing back for what was there. The quote includes the trains needed when lines change type. The hover
  shows the length
  and what it becomes, then the price. Rebuild asks before spending, waits for terrain, water and roads
  as Construct does, clears undo and reports rebuilt and refused counts.
- **Remove** (`TrackApi.delete_pick`): everything picked goes in one edit, along with
  any stations (or platforms on the removed tracks, and bus stations beside selected busways) standing
  on the selected track, and the nodes left bare. See [confirmation and undo](#deleting), including partial built station loss.
- **Copy** (`game/clips.ts`) opens the saved games panel as Copy to another game ([ui-windows.md](ui-windows.md)
  "Card actions"). The
  picked track and stations, with the lines wholly on them, are added as blueprint the next time the game picked there
  opens in this browser: one undoable edit, where they were on the map, then made the pick with the map moved to them
  and a count of refused pieces. Built track
  arrives as blueprint, so it is paid for when constructed there. What copies: [architecture.md](architecture.md)
  "Copied selections".
- **Disabled** appears under blueprint status in the inspector. Explicit construction of a selection,
  station or line can build disabled pieces and clears their disabled state.

## Reshaping blueprint

- **Only what is selected has drag handles** (`map/dragHandles.ts`): with the select tool, the
  ends of the selected track, the selected junction or station, and the points of a pick of several
  blueprint pieces. Anywhere else a drag on blueprint pans the map and a click selects.
- With the select tool, a selected blueprint stretch shows its corners as small diamonds,
  colored like the squares. The cursor is a grab cursor over a node or diamond
  that can be dragged, and a grabbing one anywhere while dragging. A draggable node takes the drag
  over a demand bubble. A click on a node's square (drawn over the bubbles) acts on the point, never
  the bubble; a click on a blueprint station under a bubble selects the station, as for any
  station.
  A draggable track end, corner or junction without a station shows a
  white square (`map/endMarkers.ts`); a
  junction with a fork badge (flat junction marks on) has no square, the badge is its handle.
  A drag previews the new shape, each track drawn where the edit lays it, with each curve's speed (or why not); letting go is one
  undoable edit, Escape puts it back.
- **Adding a point** [`TrackApi.add_point`]. Press P with or without a selection, or use Add point
  in the selection bar. Click at the white square on blueprint or built track, or tap once. A selected
  piece under the pointer takes priority. A missed or refused click leaves the tool on. Esc or the cross
  restores the pick. Success returns to plain selecting with the piece picked. Within 5 m of a piece end or
  planned junction the square sits on it and the click picks the piece without an undo step. A new point can be
  dragged immediately. One undo takes back the drag and another removes the point. By default a double click on
  track only selects.
  With “Double click on track to split it” on in Settings under Game, a mouse double click on built or
  blueprint track adds a point as P does, both with Select and with no tool. Shift keeps the
  stretch selection. Station clicks, following trains, selecting or editing lines and touch are unchanged.
  A mouse double click never zooms the map. A finger's double tap still zooms with no tool. The track tool's double
  click ends a run.
- **Platform ends** (`map/dragHandles.ts`, `map/nodeDrag.ts`): with the select or track
  tool, from zoom 14, where platforms are drawn, both ends of a blueprint station's platform have a
  square (with the select tool, only while the station is selected). Dragging one moves the station as dragging its
  node does, by the pointer's move, so the
  end stays near the pointer (the platform then follows its track). It previews, commits and
  cancels as a node drag does, and takes a press over a demand bubble. A node within reach
  comes first. Any node drag keeps the design speed (a set radius stays set and an auto one is
  laid out for the target max speed). A selected built station can also slide along its track into a move plan.
  For curve labels see [Drawing track](#drawing-track).
- **With the track tool** the same node drag works on every blueprint node, nothing
  needing to be selected, its squares shown: a press on one
  that moves 3 px or more drags it, and a press that
  moves less is the click that places or branches track as always (no hold time). Constructed nodes
  are not grabbed. A route being drawn
  from the dragged node is dropped when the drag lets go; a route from another point carries on.

**The track inspector** (`ui/inspector/TrackInspector.tsx`). Plain click opens it and puts editing controls
in the [selection bar](#the-select-tool). The title gives kind or count (3+ or whole bundle), its hover
hinting at Shift+click except on touch. Under it the length, kind and level, blueprint and disabled state.
Cost, upkeep, speed limit and lines are for the whole pick.

A piece with ordinary and high-speed tracks is titled "Train and high-speed track". With two or more tracks of a
bundle picked, the title counts them and the speed rows are those tracks' own. The map, the bar's track picture and
Show modes read each track's own type: the white middle is on high-speed tracks alone, and the piece stays while
either type is shown.

A **Top speed** row gives the track's cap, 160 km/h or 320 on high-speed track (the tram kinds' 60 and 75).
With no limit set its hover on ordinary rail says which trains run up to what. With a limit set, a
**Speed limit** row gives it. Then **Curve speed limit** or **Ramp speed limit**, whichever holds trains
under the kind's top speed, and no row where neither does. A single picked track uses this row for
top speed when unrestricted. A busway's Top speed is a range, in town and in open country. Then Cost to construct and
  Upkeep with its hover. Then the lines here (one track picked or traced has them too: the lines that run on it; a
busway lists the bus lines routed along it),
  each opening its line, and with none a **+** for a new line from the
stations on it. On a busway **+** opens the bus tool. It has no corner list and no curve radius:
corners are dragged on the map.

**One piece in the selection bar**. Same controls as many. Single rail direction edits spread to junctions.
The notice gives the distance beyond the pick. See [Select](#the-select-tool) for picture gestures and rebuild choices.

- **Shift+click while plain selecting**: with anything picked, Shift+click adds to the pick by the
  [Select tool's rule](#the-select-tool), a line on the track or not. A Shift+click on nothing pickable keeps
  the pick. Down to one track piece its inspector opens again; more than one selects nothing and the bar alone
  holds it, the inspector listing only the lines on any of its pieces under "Lines here", each opening its line, no
  **+** (`PickedTracksInspector`). A Shift press on track or a station then is a click, so MapLibre's Shift+drag
  zoom starts only off them.
  A plain click on anything drops the pick (track clicked becomes the new one); Esc drops it and
  closes the panel; Delete removes selected track as the bar's Remove does. The
  pick carries over when the Select tool is picked or left, either way (one track piece then opens its inspector, more
  their lines); any building tool clears it. A finger has no Shift: a tap selects one piece as before.

**The junction inspector** draws the junction as a small diagram with its moves, gives its level and says
whether it is flat or flying. A flat junction offers a flyover with its price and the waiting it saves
per train at the chosen demand (savings shown from 1 s). The button adds it to blueprint or constructs
it at once at a built junction. A blueprint flyover can be removed. A junction's capacity tag opens it.
It lists the junction's moves (from
one station or direction to another), with the lines on each, trains an hour at the level in
force, the wait per train, which moves each crosses, and the busiest crossing's utilisation.

## Making and editing lines

A line is made from the Lines tab
(New line, name it, click stations; [ui-inspectors.md](ui-inspectors.md)) and its stops edited from
the line panel (Edit stops). Map clicks price every insertion slot on the one cycle router (`choose_runs`,
`route_existing` + `line_cycle_cost`, else the proposer's cycle with the crossovers it lays (`propose_cycle`)),
keeping the existing stop order and picking the shortest routed cycle time in effective seconds.
For edits covered by R77, the game
then puts the whole list in the quickest order found in that same undo step. Hover skips this step (E25).
End the line here keeps the selected station at the end.
Ties within 0.001 s in
`choose_runs` keep the player's click order first (a stop clicked after the last stop goes after it), then pick the
position where the stops lie closest together along the path (`stop_spread`, so a station on a stretch run out
and back past a reversal is served on the pass leading on to the rest of the line), then the first candidate priced
(`slot_orders` tries open-line append first, then earlier slots in run 0 ascending, then prepend, with balloon stem
growth and reversed circle laps after, so a tie on a turned line's stem lands on the way-out half).

What the pointer is on is worked out once, for the hover and the click alike (`aimAt`, `map/lineTool.ts`). The first
of these that is there: with a list row's add button on, only what that button adds; Shift over Any does nothing;
on an exact line with Shift, track; a
platform circle or a station's marker; a waypoint's dot; a proposed crossover (without Shift); a station as drawn; with
Shift, track. It gives the one edit a click there sends, and the hover runs that edit in dry mode (`editPath`,
`wasm/click_path.rs`;
`platformReach` for a circle). When the answer arrives, a ghost band follows the tracks the line will use
after that click — both ways, turn legs, terminal alt platforms, and any track the click would lay — drawn on each
track's middle. A refusal draws nothing. The band clears on leaving the marker or clicking it and stays off until the
pointer leaves a clicked marker or circle. Shift over a station draws none, as whether it can be one way takes a whole route
search; nor does a list row's add button, as the line can have to double back from there, which can take a minute to work out;
nor does removing a proposed crossover, dragging a waypoint, touch or a right click.
Pressing or releasing Shift updates the preview on the next pointer move.
Where exact circles show, a circle takes the stop click.

See [Exact stops](#exact-stops), [Markers and clicks](#markers-and-clicks),
[Waypoints](#waypoints), [Platforms at a line's end](#platforms-at-a-lines-end), [Gaps and marks](#gaps-and-marks) and [Loops](#loops).

### Exact stops

While a rail line's stops are edited, or while it is on exact stops, the Stops heading has a
**Use exact stops** toggle except during rename, one edit and one undo each way, which keeps the route.
Turning it on pins every stop and can reduce turning room. Turning it off makes every stop Auto.
An exact line keeps its stop order, takes manual clicks only (no implicit
auto-added opposite-direction stops when extending past a terminus, no auto-picked opposite-leg stations, no auto-added
loop passes). The normal stop list shows each station's numbers from the map before its name, in running order
(`line_visits`). The heading and Edit stops banner count station rows. A call missing from the service list
gets its own row among the waypoints between the stops on either side, with a half dot and no time.

An Auto stop's number in the list is italic with a dashed underline. Auto and Pinned platforms have the same solid ring on the map.
The hover distinguishes Auto from Pinned (`line_visits`: 0 Auto, 1 Pinned).
While editing exact stops, click a number on a row with several to choose which stop to change. The lowest
starts selected. The cross removes that stop. The other two buttons insert a waypoint or a stop after it
in running order (`linePlace`), even when the train runs up the list. The same order applies after a waypoint.
Boardings and transfer bullets give way to the buttons. There is no dot removal, Open loop, closing row
or option to add stations passed. Escape or clicking the active button again cancels. Clicking a circle on a loop adds the stop
inside the lap arriving that way, or grows a balloon's stem past its end.

The map shows a circle per stop point automatically, one per platform for each way its track runs,
and at the line's end one per platform trains can turn back on ([Platforms at a line's end](#platforms-at-a-lines-end)). Clicking a stop never changes a track's direction. A Spanish station's two
platform edges on one track share one pair. At through stations, a one-way track running against the
arrival shows a dim circle for that direction. Hovering or
clicking it says why. Clicking it leaves the line and track unchanged. A stop trains turn at there, coming in against the
track, is lit on the track's own arrow, and a click on that takes it off.

Platforms other rail lines stop at, turn back at or pass show small gray symbols of those lines, up to three and then how
many more, with a direction arrow. The opposite-direction circle is grayed out if unchosen (allowed but discouraged). At a
turn back sign the lines of both directions are one list, with no arrow and no gray, as trains there use the platform both
ways. A normal line's circles have the same symbols (`usersOf`).

Circles are anchored
on their tracks and appear from zoom 12.5 at every offered station, regardless of platform length or track count.
Below that zoom they merge into a numbered station circle. A single circle stays visible at every zoom.
Each track's pair alternates between two columns along the platform. The first pair sits toward the end
opposite side 0's direction. A lone track's buttons sit in the middle.
Across the station, each pair sits at least half a step beyond the previous pair. One step is the circle
diameter plus 4 px. The same spacing rule as the track tool's extend arrows spreads pairs only as far as
needed. Circles at stacked or crossing stations can also slide along the platform to avoid each other.
Circles are tinted by track level (`levelColour`, 25% on unchosen discs, 30% on chosen white rings) and drawn lower level first.
Chosen circles show the visit numbers in the line's colour with a visible outside direction chevron. A station
clicked without a platform gets the one facing the way from the previous stop, chosen automatically until the line
first runs.
Hovering a circle names its canonical track number (1, 2,
3...), direction and level and lights its station; Shift+click on a circle or
track places a waypoint. Switching back keeps the order until the next stop addition or removal (`set_line_exact`).

### Markers and clicks

A **new line** is one from New line until its stop editing first ends (Done, Enter, Escape,
another tool or line). While it is new, each stop added or removed on the map sets its trains: high
speed when more than half its route's km is high-speed track, ordinary otherwise (a track's New line
button does the same for the two stops it starts with). The stop and the type are one edit and one undo, and the
next stop sets the type again (`TrackWorld::auto_type`). Setting the type by hand ends this for that line; a
line edited later keeps its type. Where markers overlap under a click, the line's stops win, then
stations the line's path reaches as it is, then the rest it can reach; on a new line, a station no
running line's trains stop at then wins over one they do. Cable stops on another blueprint count as served too.
With one cable stop, stations on the same cable win over other cables. Ties favor the higher marker, then the nearest.

**Stop editing mode** (Edit stops, New line, Copy line). A panel at the map's lower left shows the line, count,
gesture hints and Done. Enter and Escape also leave. Red removal crosses show in the stop list.

- The demand bubbles (local, inter-city, the airport and attraction badges) stay, at 35% and beneath
  the network, with no hover tags; the trip route, capacity tags, traffic widths
  and station circles go; the other lines and their trains are drawn at 30%; the edited line's trains
  stay full.
- A round toggle marker over every station with track until the first stop. Then only stations on track
  the line's trains can use get markers and platform circles (R109, R26). Existing stops stay removable
  even on a broken line. For a tram line that also uses train stations, add a tram stop first.
  Ferry ports and bus stations never get markers. Hovering over or clicking a station without a marker
  says why the line can't stop there. A stop is a disc in the line's colour
  inside a white ring inside a dark one; other stations are hollow. Stations a stop can be added at
  without changing the line's path (on track the route passes over, or past either end on track
  the line can carry on over) are drawn on top at 80% of a stop's size, white inside a
  plain grey ring with none of the line's colour; stations reachable
  only by changing the route are 65% and grey;
  unreachable ones (no track joins them to the line) the same
  size and greyer. In the dark theme the greys are dark discs with lighter rings that fade
  into the land, the unreachable ones dimmest (CSS tokens `--mk-*`).
  While a station is in the blueprint, the white or grey part of its marker takes a light blue tint,
  including the ring around a stop. Individual platform buttons also take that tint for a blueprint
  platform or a platform on blueprint track at a built station. The station marker stays white or grey
  in that case. Away from the pointer,
  bulk tiers come from the clock worker reading the line's stored route and three track walks (E25). On entering
  stop editing every offered station has its marker at once, the line's stops as stops and the others at 65% until the
  worker answers. After an edit the stops and track compatibility update immediately. A click on a marker adds or
  removes a stop in one edit among the stops the worker holds then, and never turns the line around a loop. On a stop it
  takes out every visit of it (`toggleStop`), and a loop that loses its first stop closes again on its new first stop, both ways.
  A **shift-click** (mouse only; `oneWayStop`, `TrackApi::one_way_stop`) adds the station as a stop served
  one way only, or makes a stop one way, or serves a stop so made both ways again (track-and-service.md "One-way
  stops the player sets"); its stop list row and marker show it as any stop served one way. On a one-way station
  (`Network::one_way_station`) a plain click already adds it one way (and clicking a station standing in for
  another promotes it to its own stop), so a shift-click adds it the same way when off the line, drops a stored
  stand-in or keeps the quicker run when served both ways, and is refused (`OneTrackStop`) when already on the line
  in one run. The tag shows one-way status instead of the Shift hint there.
  Elsewhere the hint appears when adding off loops, on both-way stops of open lines with 3+ stops
  including ends except half dots (impassable ends refused on click), or to restore a manual one-way stop.
  While Shift is held only its action shows.
- A **one-way stop** is filled on the half to the right of the way the train goes there along the track,
  with a chevron beside it pointing that way along the track's tangent (18 px, its middle 7 px past
  the dot's edge). Wheel and drag work over markers.
- **Feedback**. Hover offers to add a stop even when the route changes, or to remove it. Tier 4 adds
  the new reversal station or bare end, repeated on click for stops and waypoints. Tier 11 names one-way
  track and does not flash a missing-track gap. A cut or hovered one-way or tram refusal explains at the click.
  A hovered `LinePath` refusal goes to the worker and reports the refusal notice without flashing a stop.
  Every four-second tag here stays on its map spot while the map moves, and hides while that spot is off screen.
- **Warnings**. A refusal for want of a route shows in red. The tag warns if adding a stop would break a line
  that already has stops. On an already broken line it names an unreachable stop or waypoint unjoined to
  its neighbours. A platform circle's hover has the same line when its click would add a stop, or move
  one to that platform, and leave the line no route. It has none for removal, Any, a refused click,
  a crossover offer or price alone. The warning comes last and can arrive late without moving the other
  rows or changing the width.
- **Removing proposed crossovers**: hovering a blueprint auto-laid crossover used only by the line being
  edited draws it red with a removal tag. Clicking it removes it (queued with stop edits, named by its spot)
  and records the spot on the line so the game never lays a crossover through that spot for that line again.
  If the line then has no way to turn back, it shows broken until fixed. Undo brings it back.

### Waypoints

`linePlace` (`TrackApi::add_line_via`, `put_via`, `take_place`, `line_vias`). See [Waypoints in track and service](track-and-service.md).

Once the line has a stop, placing or dragging a waypoint passes over track its trains can't use.
With Shift held over track (a station's marker and a waypoint's dot come first, and a station drawn under
the pointer is still a stop click), a click puts a waypoint on the one track
  under the pointer (`viaTrack`'s slot, its share along the piece), a point the line passes without stopping.
  Shift over track (or over a circle or marker in exact mode) previews the band as a stop does, using the first spot hovered
  on that track of the piece, and its tag has a stop's rows: where trains newly reverse, the red warnings, and in place of
the action the reason it would be refused (tram track, one-way track). On touch, the
  **Waypoint** button beside Loop in the editing bar arms the next tap on a track, or holding a finger 500 ms on a track
  places one. It waits its turn among the stop edits. A free click picks the nearest hop on a stopped line and the quickest round trip on a running line.
  An unreachable waypoint stays on the map and the line shows as broken. The reason for a refusal appears
in the notice and, red, in the tag at the click for four seconds (a refused removal or move too).
Each waypoint is a dot in the line's colour on its track, at its share along the track as drawn.
Over it the tag explains removal and dragging, and the band is the line without it. A click or tap
takes it out (the dot goes at once, the route is made again
  through the rest), and dragging it (mouse or touch) onto another track moves it as one undoable edit (dropped off track or
  refused, it goes back). Each waypoint also appears as a **Waypoint** row in the line's stop list between its two stops
  with buttons to add a waypoint, add a stop and remove the waypoint while editing stops. In both plain and exact lists,
  the next track or station picked goes next to that waypoint in displayed order, a waypoint on the same stretch of track
  before or after it, as trains pass them. Escape or pressing the active button again cancels. Deleting track that
drops a line's waypoint asks first saying the line will
  lose it. Bus lines have none.

### Platforms at a line's end

A line's last stop shows turn back signs with Exact stops or at a station with a Terminal. Elsewhere it has the same dot, circles and clicks as any other stop: the lit circle is the platform its trains stand at, on that track's own arrow, and a click on another moves the stop there, trains turning there as before. Right click or hold a finger on a stop's dot, circle or station box to close or open a loop.

Where the signs show, the platforms on the side trains arrive by each get a
round button with the **turn back sign**: an arrow against a bar, pointing the way trains come in. Every platform has it,
whichever way its track runs, as trains turn back on one-way track too. With no Terminal, a platform on track that runs
the other way has its sign on the track's own arrow, its one circle. Lit ones are in the line's colour, the others white
with a grey ring, with the blueprint tint as above. The other side's platforms have their arrows beside the signs, but not the dim ones of track that runs against the arrival.

- **At a Terminal** a click on an unlit platform lets the line's trains turn back there too, and a click on a lit one takes
  it away from them. They stay one stop, with one number and one row. A click on the only lit one removes the stop (R93).
- **The arrow at a Terminal** is of trains coming back from past the station. On a normal line a click on it moves the stop there:
  trains go on past, turn farther out and stop on the way back. The signs stay, unlit, and a click on one turns trains at the station
  on that platform again. With Exact stops the arrow adds a stop past the end, or takes
  the last stop's place where its only platform's track runs back.
- **A lit sign at a Terminal means trains turn back there, a lit arrow that they stop there and go on.** Where a normal line's trains
  stop on the way out and turn farther on, that platform keeps its lit arrow and only the others have signs, unlit.
- **With Exact stops and no Terminal** a click moves the stop (R67), and the hover adds that more than one platform needs a terminal. It
  never buys one. A click on a platform past the last stop makes it the new end, whichever way its arrow points. An end the player picked stays, and a click on another platform adds a stop: the lit
  platform has the sign and the others keep their arrows.
- A platform trains can't get in to and out of has its crossovers planned with the click, offered at their price where
  automatic crossovers are off. Where none fits, the hover and the click say so.
- While a waypoint or a row's stop is being added, the buttons show arrows, as a click there adds to the line.

A click shows at once and the worker's answer replaces it. A line on exact stops has a circle for each platform everywhere.
On a normal line buttons show from zoom 14.5, and at any zoom where there are one or two. Where signs and arrows don't fit yet, two signs show without the arrows. Shift+click on a button is one
on its station.

**A normal line's stops** show circles from zoom 14.5 where trains arriving one way have two or more platforms: those of
each way it stops there. A click on an unlit one moves the stop there (R67). A lit one stands for its station, as the
marker does: hovering lights all its circles, a click takes the whole stop off, and Shift+click makes it one way. Where there is nothing to
choose the marker stays, and so it does at stations the line doesn't stop at, and everywhere while a stop or waypoint
is being added.

Under the name the tag offers to add, move or remove according to the trial click, or gives the click's
own reason for refusal, then the marker's right-click row. The arrow dims for an opposing track or approach,
stays undimmed for tram incompatibility.
A station with track but no platform buttons keeps the plain marker. The right click works on a button as on the marker.

### Gaps and marks

- **The gap** (`map/routeMarks.ts`, `TrackApi::route_faults`). A broken rail or tram line
  or a refused stop marks the first neighboring stops without joined track, outward then back.
  A refused addition uses the first order the click tries. The search follows joined tracks either
  way, including planned and disabled track. A train route joined only over tram track or sides
  sharing a piece on different tracks give no gap. From either side's loose ends (all ends if
  neither side has one), try the nearest point of the other side. Minimize the straight gap plus
  half the extra distance over going straight between stops via those points. Within 1 m prefer
  less extra distance, then the lower node number. Then project the picked other-side point back
  onto the loose end's side and check for crossings between those two pieces (nearest along the
  track first), taking the first crossing that the two tracks approach monotonically at 1/4, 1/2
  and 3/4 of the way and whose score is at most twice the picked pair's.
  From station zoom (9), one quiet red badge the size of a flat junction badge sits at the midpoint.
  A cut track means the tracks don't connect (50 m or less) or track is missing (over 50 m).
  Only missing track has red dots between the loose ends and a distance in the hover. A refused stop
  frames an offscreen gap without zooming closer. A gap too wide to fit at zoom 9 centers on its first end.
  The mark follows the edited or selected line through tool changes and track edits until repaired,
  another line is chosen or Select has no line. Another stop click clears the refused addition.
  Clicking a badge in Select or Edit stops dismisses that place across lines for this game until
  its ends move or the player locates it again. Stations take priority. Track drawing ignores badges.
- **One-way and turn-back marks** (`map/routeMarks.ts`, `TrackApi::route_faults`), only where no pair of stops has a
  gap, which is named first whichever pair comes first. A red badge with opposing arrows
  (reason 2, wrong direction) sits on the joint where tracks of opposite
  directions meet, when that joint is all that keeps the line's trains from their next stop
  (`CycleInput::opposed_joint`). It may be at a station, where one-way track meets two-way, or
  before an earlier stop. Of several it is the first on the way with the fewest, then with the least
  track run against its arrows. Crossovers are no such joint, and where trains can't leave the stop they
  turn back at, only joints on the way out count, so a missing crossover there keeps its own mark. On
  a very large network the search may stop early and name none (`OPPOSED_JOINT_MAX` 100,000). With
  no such joint, a joined pair that only reaches against a track's way puts the badge at the middle of
  the first such track on the way with the fewest of them. A refused stop click gets either badge, the
  joint's only for a hop to or from that stop. When every pair reaches on a broken line, a U-turn badge
  (reason 3) sits where `line_gap` finds a broken step on the stored path (except a loop's return lap).
  Otherwise the cycle search (`CycleInput::reach`) distinguishes a failed turn from a failed hop.
  A failed turn gets the badge at the turn-back stop. If only the outward path is stored and the search
  closes or gives no answer, the badge stays at the end of that path. Only searches with this fallback
  share `CYCLE_SETTLE_MAX` (3,600,000 labels) per `route_faults` request, selected line first.
  A search that hits the limit or starts after it gives no answer. Each line without a stored
  location gets its own full allowance.
  A failed hop with no more specific track fault gets a cut track halfway between its stops (reason 6, no route).
  If a detour adds over an hour (R123, reason 7), the same mark sits between the first affected pair.
  Show frames both stations. The alert and line panel name them in travel order. The hover says “here”
  instead, and none offers a fix because the cause can lie beyond either station.
- **Long detours**. With Track issues on, the open line's shorter ways are dotted on the map.
  A gray cut track marks a single junction where trains can't switch tracks. Hovering explains it. Clicking the
  badge dismisses nothing. The line's locate button frames the shorter way.
- **Bypassed gaps** (`map/routeMarks.ts`, `TrackApi::route_faults`). A running rail or tram line
  selected or being edited walks straight on along joined non-crossover tracks (up to 2 km, stopping at
  its next/previous stop) from each automatic crossover it crosses (forward along the track it left,
  backward along the track it returns to, reason 4) and each free-turn reversal away from its stops
  (reason 5). It marks the first loose end that lines up with a free end at the same joint (facing ≥ 135°,
  ≤ 2 m sideways), or, if not at or within 30 m past a platform on its piece, with a free end or track
  side straight ahead (≤ 50 m, within 20° past 4 m, meeting ≤ 45°, within 0.5 level).
  Hover explains the gap and whether trains bypass it by crossover or reversal. Omit from line panel and Issues.

- **Reversals**: once a stop makes the trains reverse, the map's large reversal icon
  ([ui-map.md](ui-map.md)) appears over that station, or the bare track end they reverse at, at
  once, so an unintended reversal shows; the stop list marks a reversing stop with a small copy of
  the icon (hover: the stand and the hourly turn limit rounded down to a tenth; a bare end is no stop
  and has no row), and the round trip gains a row counting both.

### Loops

- **Right click** or [touch equivalent](#clicks-while-drawing-a-route-or-editing-stops) opens, closes or
  turns where offered. Otherwise change nothing and explain for four seconds (no track around at ends,
  use an end at other open-line stations, otherwise no loop back).
  Which stops offer a loop takes seconds to work out on a big network, so it is asked only for a right click, which
  waits for the stop clicks before it and then for the answer, and once the pointer has been still 0.6 s on one of
  the line's stops. One answer is kept until the next edit or another line. An edit calls the question off, also
  while it is worked out, and a right click asks it again after; one asked for a tag ends once the pointer is on
  something else.
- **Loops**: either end offers to close the loop (tier 5) while the line has two or more stops and track leads round
  from the last stop back to the first
  without the train going back the way it came or back over the line's own track (a ring, a circle); the
  right click appends the first stop. On a loop every stop with no other loop offer takes tier 6
  and the right click opens it there: a
  circle that calls at each station once ends at the stop clicked (the stretch leaving it goes, `setStops` with the
  stops rotated). Any other loop, a turned line, loses its way back. The closing stop's cross
  in the stop list also opens it. New stops on a loop go between its first stop and the
  closing one (`slot_orders`); on a turned line's stem, on both passes.
- **Loops at an end** (track-and-service.md 6.3 "Turning around a loop at an end"): the stop
  before a loop of track at an end of the line (the last stop at or before where the loop rejoins
  the line; the end stop itself when the loop has no stop of its line) offers a turn
  (tier 7) and the right click turns the line around it, one way (`turnEnd`). On a line so turned the same
  stop offers to stop looping back (tier 8) and the right click opens it. The ordinary stop
  list shows a turned line one row per station (`game/turnedLine.ts`; ui-inspectors.md), its stops being
  edited or not: a cross takes a station out on every pass, the turn's row has a button that opens the
  loop, and rows do not drag. [Exact stops](#exact-stops) numbers the visits separately.
- **Stations passed** (`TrackApi::passed_stations`): while editing, the stop list shows,
  between two stops whose stretch of the line's own path runs through other stations (including a station
  already stopped at elsewhere on the line when the path passes it again, without stopping, at a platform its
  trains could use; a stop's platform for the other way is not one), a row
  counting them. Its hover lists them. A click on it
  puts Add and Cancel in its place, Add stretched wide so it is under the pointer, with the stations
  listed below as faint rows in path order. Add makes them stops in one undoable edit, including the
  return visits on a turned line. A double click adds them at once, even before redraw.
  **G** adds every station the open line panel's
  line passes, whether or not its stops are being edited. There is no Add all row.
  The row and Add count every passed station, those another line stops at
  included. Only stations on the line's path count: a quad twin on the pair beside, or a
  station on a branch, is not offered. The passed stations come in the clock state with each line
  (`ClockLine.passed`), so the list never shows new stops with the old gaps.
