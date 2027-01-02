[Back to the spec](../SPEC.md) · Interface: **panels** · [windows](ui-windows.md) · [inspectors](ui-inspectors.md) ·
[the network on the map](ui-map.md) · [demand views](ui-demand-views.md) · [building](ui-building.md)

# 8. Interface: look, dock, top bar and panels

## Look

Cute: a little pastel, a little Japanese, a little 2010 web,
still minimal with the map first. **The style applies to the UI only** (dock, panels, buttons,
bars); the network takes the line colours ([ui-map.md](ui-map.md)).

- **Nunito** (Zen Maru Gothic for kana and kanji, T-703) everywhere, station names, map DOM controls and form controls included (the
  map container inherits it rather than MapLibre's Helvetica) [T-101]. Few font sizes and weights. The basemap's labels are Zen Maru
  Gothic, Regular only, faint grey, from glyph tiles hosted beside the app (`app/public/fonts/`, `pipeline/glyphs.py`,
  Noto Sans merged in for every other script, Greek and Cyrillic included, so a word never mixes the two; Zen Maru's Latin is extended with the Vietnamese, Latin Extended-A and Romanian letters it lacked by `pipeline/zenmaru_ext.py`); kana and kanji are drawn in the system font for now
  [T-057, notes/T-056.md].
- **Few colour tokens**: background, text, one accent, plus `--bad`, `--warn` and `--yellow` for warnings, as
  CSS variables (`index.html` and `ui/style.css`); everything else is mixed from them, so a theme is a token swap.
  No paper texture. **Light or dark** [T-039], each with **three colours**: pink (cream, sakura
  accent), blue (cornflower), green (matcha); in dark the background is a near-black tinted towards
  the colour and the accent a little lighter. The map's own colours (`--map-land`, `--map-ink` for
  the map's tags and names, the basemap, the line casing, a selected train's halo, the shade outside
  the focused city) come from one table, `game/shades.ts`, and the stop editing markers' greys are
  CSS tokens (`--mk-*`);
  TS code that draws on the map takes its colours from there, never from `if dark` checks. Line,
  mode, level, speed and purpose colours are the same in both themes (`game/palette.ts`).
  Switching is instant and redraws only: no demand solve, no pack or style reload.
- **Square buttons**, 1 px borders, small line icons as inline SVG (`ui/widgets.tsx`). No
  decoration that does nothing: section headings are plain text.
- **No rules within a section** (Anita) [T-1237]: rows in a list, the ledger, the Cities total,
  purpose blocks, leaderboard rows and a slot's backups are spaced, never ruled: rows of plain text are 24 px high (the ledger's, the Lines, Stations and
  Cities lists'), rows holding a stepper, button or box 28 px [T-1802].
  A rule only separates sections about different things (the line panel's `.h.divided`, the
  inspector's top edge); a list's column headers keep their thin rule over the rows.
- **Spacing comes from the container** [T-3768]: Settings (and the start menu's settings) is one column with
  an 8 px gap between rows, a heading 14 px under the row above and 4 px over its first row; a row brings no
  margin of its own. Two controls or lines of text in the main panels stay at least 3 px apart, at 1400 and 390 px,
  unless they are one control (a Segmented, a stepper), none reaches past the panel's side, and no label is cut to
  almost nothing; the one exception is a 28 px
  row of buttons right under a stepper row (2 px, from the row heights above). Where a heading's right part or a
  row's buttons do not fit beside their text, they go under it.
- **A control's size** (slider, tick box) is in the window's CSS px (`--win-px`), rounded to whole device pixels; `--px`, one
  device pixel, is only for line widths and small gaps. On a touch screen a slider is 24 px tall to the finger, and steppers
  and the cross that removes a stop take taps a little past their edges, never past the middle of the gap to the next such button.
- **Motion where it helps** (Anita 2026-10-29, dropping the old "no motion but trains" rule): state
  changes stay quick and no control waits on an animation. Camera moves the game makes (search, Go to)
  jump with no flight [T-182]; the map's own gestures keep MapLibre's easing. A CSS
  transition or animation needs `!important`, since `ui/style.css` turns the rest off. Every motion runs whatever
  the player's reduced-motion setting: nothing reads `prefers-reduced-motion` (Anita 2026-12-11, T-6241).
- **A new control copies one the game has** (Anita, 12-30): a number is a Stepper, a few choices a Segmented, many choices the
  purpose dropdown, on or off a Check. A new kind of control is a question for Anita, with a picture.
- **Panels show what can change** (Anita) [T-253]: labels, numbers and states. No explanatory
  notes or how-it-works sentences; a fact worth keeping goes in the hover of the label it explains.
  Icons with hovers over word labels where the icon is clear.
- **Live feel** (Anita, 2026-10-13): a figure that would change often if every train and passenger
  were simulated (money, riders, waiting counts) moves smoothly, not once an hour.
- Player-facing text follows [text-style.md](text-style.md) and the copy rules in Anita's global CLAUDE.md.

## Hover tags

- **One tag, never the browser's tooltip** [T-210, `ui/tip.ts`]: every hover outside the map
  canvas (panels, top bar, buttons, the complex and junction maps, DOM markers) is the map tags'
  look, shown at once under the pointer, below right of it and flipped to stay in the window; a
  press, scroll, key (not a modifier alone) or the pointer leaving the page hides it. With a button held down,
  only a target marked `data-tip-drag` shows a tag, while dragging a train on the timetable chart [T-8351]. When the
  window loses focus (Win+Shift+S for a screenshot) every hover, the map's too, stays up until the
  pointer next moves over the page, leaving ignored till then [T-483, `game/blurHold.ts`]. Text lives in `data-tip` (SVG shapes
  too); no `title` attribute is written anywhere, and one met under the pointer (MapLibre's
  controls) is turned into the tag first. The tag is a manual popover, shown again each time it
  appears, so it sits over a modal dialog such as the saved games panel [T-1656].
  Besides text, a hover's line can be a chip (`tipBullet`; with no letter a plain 8 px square of its colour), a
  thin strip of colour cells (`tipStrip`; equal cells, or as wide as their weights for a split [T-2365]) or a small
  table (`tipGrid`, T-2365): the first column left, the rest right, a cell can span columns (`tipSpan`), a strip in
  it at least 130 px wide, a row of one empty cell a 4 px gap.
- **Every drawn quantity has a tooltip** (Anita) [T-194, notes/T-194.md]: bubbles,
  inter-city and city bubbles, line widths and track colours, trains, stations, crowds, demand
  circles, capacity tags, and in the panels the purpose split, pie and timing bars, the trip
  explorer's bars, the complex map's platforms, the junction map's routes and the
  train's load bar and speed dial.

## The dock

**Fixed layout.** A job that needs the width or stops play gets a centred window (`Modal`); only the
[tutorial card](#tutorial-card) floats. One dock on the left [T-252, `ui/Dock.tsx`]:

- A row of icon tabs, names and keys in their hovers ("Build (B)"): **Build** (a wrench, T-2415), **Lines** (a route with stops),
  **Stations** (a platform under its canopy), **Finances** (a bill and a coin) [T-1819], **Cities** (a skyline) [T-749], sharing the row's width
  equally [T-532] (each at least 34 px); at the row's right end
  the saved games button (a floppy disk) [T-251] and the **Settings** gear (a toothed wheel outline with a hub circle) [T-523], which opens in the tab
  area like a tab. There is no City tab [T-220]; a browser that last had it open starts on Lines.
  A new game that shows the tutorial card opens on Build, where step 1's Track tool is [T-2092,
  `guideNewGame` in `game/guide.ts`, set by `main.ts`]; a saved game, or a new game with no card
  (a real-network start, a `?new=1` page, a browser that finished the guide), opens on the tab the browser last had.
- Under the tab content, the **inspector** ([ui-inspectors.md](ui-inspectors.md)). The tab area has
  a fixed height and scrolls, so the inspector's top edge never moves when the tab changes. By
  default it is 36% of the dock but at least 440 px (the inspector keeps 160 px), which holds the
  Build tab's tools and blueprint whole; only a blueprint's cost breakdown, the lists and Money and
  Settings scroll [T-1128].
- The player can drag the dock wider or narrower and move the divider between tab area and
  inspector; both are remembered per browser. Settings' "Show left panels side by side" [T-4712] puts the
  inspector beside the tab area instead of under it, as on a phone, in a wider dock. Each tab keeps its own scroll position for the
  session, opening at its top the first time [T-215].
- The **tool notes** at the map's bottom left, 10 px in (`ui/ToolNotes.tsx`): first the click mode's
  descriptor ([ui-building.md](ui-building.md#click-modes-the-aura-and-the-descriptor)), then the stop
  editor's and trip tool's one-line hints (the build tools have none, T-1159), then a refused edit's
  reason or what an edit did. The startup notes (basemap, slow device, retry, install) stack above them in the same
  corner, so they cover neither the tool notes nor a phone's bottom bar; taps go through their words [T-7713].
- **Narrow screens** [T-951, T-1259, `style.css`]: at most 600 px wide and at least 560 px tall (a
  phone held upright) the dock goes under the map, full width and 40% of the height, so the map and
  top bar keep the whole width and the map column's container queries see the real width. A strip
  above the tab row (which has a rule on its top edge like the ones between and below its tabs, T-2549), a short line in the rule colour, drags the dock taller or shorter with a finger
  or the mouse, from the tab row and about two rows of the tab up to 58% of the screen (the map
  under the top bar keeps about 30%), remembered per browser [T-1884]. Under the tab row the tab
  area takes the dock's whole height. On every tab the inspector stands beside the tab area instead
  of under it, empty when nothing is selected [T-1852, T-1885], the tab area 40% of the width and
  the inspector the rest until the divider between them is dragged (30% to 70%, remembered per
  browser); a tab wider than its share scrolls sideways. At that width the Build tab's tools show
  their icons only, its button rows share the width, the Lines list drops its Near column, and the
  Money tab's ledger and fare rows put each name on its own line with the figures or stepper under
  it. The width handle is gone
  and the help panel covers the dock's width. Nothing changes above 600 px wide or on a short
  (landscape) screen. Every key hint is in the theme's accent (the letter on a button, the key in brackets in a hover, the Help panel's key column) [T-1835, T-1852]; on buttons and in hovers it is at 0.7 opacity, brackets and all, as a hint (the Help panel's list stays full) [T-2157].
  On a touch screen, pinching or double tapping never zooms the page, and you can pinch to zoom the map,
  the schematic, the Region achievements and real network maps and the timetable chart.
  The buttons show no key hints on touch screens, and a press held on a control
  for half a second shows its hover tag above the finger, the tap it ends in doing nothing [T-1260,
  `ui/tip.ts`]. The Select tool's selection bar leaves the top of the map for its bottom edge
  [T-1263, [ui-building.md](ui-building.md) "The Select tool"].

## The top bar

`ui/TopBar.tsx`, left to right, **every part centred on one line**: the
name, the split (the bar, then the transit share), cash, the clock (the time and date), speed
buttons; the day and night picture is on the map, not in the bar. **The name, transit share, cash and time are one size and one
weight** (Anita: equally important numbers; one font style); the date is smaller and the
status small and muted. **The clock and speed buttons have fixed widths**
and sit together at the right, so nothing moves them. The cash follows the transit
share (after the name it would read as the city's) in a box of fixed width that holds the widest figure written,
so the mode bar, which widens into the rest, does not change width as the money changes. The name takes what it needs up to a
limit, on two lines at most with an ellipsis (the whole name on hover, with the city's
points and points a day). The transit share is in a box of
fixed width, and the split bar is centred in the bar with nothing under it: the status is a tag
over the map (Status, below). The time and date are one line behind a thin divider after the cash, in a box wide enough that a longer
date moves nothing.

### The goal number

- **The goal number**: the focused zone's mode split as one bar (driving, transit, walking, in the
  mode colours whatever the theme), the split of all its trip legs within it, as the city view's Trips
  within (its modelled local legs: commutes, everyday outings, school and university; and the
  market's longer trips and long commutes between its own far-apart parts), so the shares
  are of trips per day, not people. The Distance row's km are the local legs' alone.
  The transit share follows the bar, with no word and no rides count. The
  bar's hover (`splitTable` in `game/splitTip.ts`; the city view's Transit share row has the same) is a small table of the trip
  count and the distance by mode, the distance from the zone's trips by
  length, asked for while the pointer is on the bar and left out until they come. The bar, its number, the goal ticks and the star
  stay on the share of trips. The hover says which day is shown. The player's job is
  to make the transit share grow. It shows "–" and an empty bar until the zone has figures of its own
  (a solve's, or the bare pass's for a zone no station reaches; not the no-rail split a pack gives
  before that), and over dead space. The zone named is the focused zone ([ui-demand-views.md](ui-demand-views.md)).
- **Transit by mode** (`game/transitModes.ts`): with Settings' "Show transit by mode" (off
  by default) every such bar (this one and the World's, the Cities tab's, the city view's two, the far-zoomed city's
  hover, both trip explorers') draws its transit part as cable car, ferry, monorail, tram, rubber-tired metro, maglev, metro, train, high speed,
  intercity and bus (high speed: a line of high-speed trains), raspberry then teal to blueish purple, the same in both themes and every
  bubble scheme. Metro and intercity take their icon colors, close to train's and high speed's, so every hoverable bar
  names the types (Anita, 12-27: "nearly identical colors is fine. like people can just mosue over it to see the
  breakdown"); the two bars inside the far-zoomed city's hover have no names, and that city's panel has them. The hovers
  add a line of their shares, and the trip count's strip splits likewise (the
  distance's does not: no km by kind). A zone's split is its stops' boardings by kind of line on the day shown, so a
  trip changing kinds counts once on each (by leg count); trips within it count every purpose but the longer trips
  between places, its trips to other places those alone; a trip explorer shares its routes by ride length. Where
  no boarding is counted the bar keeps one transit part, as do a pair of zones, bubbles and their hovers, airport and
  attraction hovers and the trips-by-length graph. The demand bubbles keep three colours.
- **The zone's goals** (`ui/GoalTicks.tsx`; on the city panel's "Trips within" bar only, not on
  this one) are at transit shares of 10%, 20%, 30%, 40% and 50% (`GOAL_SHARES`); only 10% and 20%
  are drawn, as ticks laid over the bar so nothing moves: a reached goal's tick is thicker and in
  the text colour, an unreached one muted; under the 10% tick is the star, filled in the
  accent colour once earned, an outline before. Each tick's hover names the goal and, once reached,
  when (the zone's local time). A
  goal is reached the first time the zone's transit share on the average day reaches it in a final
  result, and kept from then (the save's `stars` for 10%, `goals` for the rest). All five appear
  in the city view's Goals reached row once reached. Outside sandboxes the hovers include the
  achievement points and a newly reached goal gets a star notice (ui-windows.md "Achievements").
- **The real network** (`game/realShare.ts`): in the seven cities with a real network save (New York, London,
  Paris, Tokyo, Seoul, Toronto, Sendai) a thin line with a
  pointer above it marks, on the same bar, the transit share that city's real network gets in this game's demand on the
  day shown (a holiday's days take the plain day they stand in for). A fixed
  table, measured on each save in a new game with every zone open (notes/T-2145.md).
- **Zoomed out below zoom 7** (a country or a few regions on screen) the bar names "World" instead:
  the transit rides summed over every city with a built stop (a station or a bus, tram or ferry stop) and a demand view, as the
  Cities tab's All cities row does, though that row's counts include inactive cities (`game/worldTotals.ts`; the name's hover: the city and station counts),
  whatever lies under the view's centre. The figure is those trips a day; the bar is their share of a fixed 25 billion trips a day in
  the world (8.2 billion people at about 3 trips each, `WORLD_RIDES`), so it is usually well under
  1%, the walking and driving taking the rest in the cities' own proportions. No goal ticks.
  Its hover adds how the world's rides are reached and the cities' own split.

### Status and busy tags

- **Status** [`ui/StatusTag.tsx`]: a small tag on the map's top row, to the right of the demand buttons and centred with them
  (`ui/DemandSelector.tsx`; the buttons stay at the top left). It appears and goes in one step and moves nothing. The loading
  card stands in only for the load's own news (its stage, bar and time left), so while it is up the tag leaves those out:
  "Loading data" for the load, or for figures or bubbles wanted, and every case of trips being calculated or behind. It still
  says that terrain or the map could not load or is on its way, that edits are held while paused, what a click waits for, or
  that the city in view is deactivated. On
  a map column under 520 px the tag (and the busy tag after it) goes under the day and night picture at the top right,
  right-aligned and as wide as its text (`MapSky`), taking no row of its own (not while the network diagram is open); the demand row stops short of the day and night
  picture at the top right. Top-centre bars and notices can share the find button's row.

  **"Calculating trips…"** stays until all cities and all queued changes have their figures. Moving the map, clicking a
  city or finishing the city in view leaves the tag and bar in place. The idle refresh stays quiet unless an edit waits
  for it. A city that could not load is said wherever the player looks, until it loads: one tag, naming the city in view
  if it failed and another failed one if not. A failed city that is not in view gives way to the waits below and to a
  click's, and shows again when they end. A click tries every failed city again (hover as the terrain's, with no reason
  given), and the tag says "Loading {name}…" while a try is under way. Failures take priority, then "Trips recalculate when you unpause" for held edits with "Recalculate trips while
  paused" off, then a slow terrain download (Loading, below). City data, map tiles, bubbles and clicks have their own
  status only outside this wait. With no calculation, missing map tiles show "Loading map…" after 3 s. Last of all, when
  zoomed in on a deactivated city with trip bubbles on (never at overview zoom, even with a trip purpose or bubble
  selected, nor in the city picker, "Isochrone map", or games with trips off), the tag names the city ("Osaka is
  deactivated"), and its hover says to activate it in the Cities tab.

  The hover gives the time left for the entire wait in the loading card's words ("About 5 min left", "About 40 s left",
  "A few seconds left") once there is an estimate. While capped it adds "Time capped at 4x while calculating trips".

  **"Calculation 1 day behind"** ("Calculation 3 days behind") appears in the hover when a whole game day or more has passed
  since the oldest edit no solve's final covers yet (`demandBehindFrom`) while a line is in `linesPending` or the zone in view
  is recomputing. A line stops contributing to `behindDays` at its local result, even if its label stays up for intercity trips.
  While the edit changes the zone in view's figures the split is faded, the figures held; a zone the edit does not touch, or
  whose cluster is already done, keeps its split unfaded. The split's hover ends "(calculating trips…)" in the same cases. A
  city loading later shows "Loading data" with a thin bar after it (Loading, below).

  Every status text has a thin bar after it and nothing before it (no bar on a failure, edits held while paused, or a deactivated
  city), past half
  only where measured (Loading, "Every bar passes half only on a measured time left"): the load's own bar for "Loading data"; a
  zone's bar (`zoneLoads`) for a wait on a zone's load, for data or bubbles on their way and a click waiting on a zone; else,
  while calculating trips, the share of the wait given by the hover's estimate (empty before the first estimate);
  terrain downloads finished of the most waiting at once (measured); and where nothing measures
  the work, a wait expected to take as long as the last such one did, 3 s for the first (a guess). Only the load's bar has a
  hover; the others pass the pointer to the tag. The figures change in one step when a detailed solve lands
  [docs/demand-runtime.md "Levels of detail"]. No grey and no bar: those stay for a zone with no figures. A rough zone's city
  view, opened from elsewhere, and the Cities list mark nothing: rough figures are close enough (Anita, 2026-10-28).
- **Busy** [`ui/BusyTag.tsx`, `game/busy.ts`]: when the page is about to freeze for a while working something out, a tag in the
  status tag's style after it on the same row says what, in a word or a few, with no hover: "Drawing the network" (the network
  redrawn whole, at a new draw anchor) and "Updating the network" (a state after an edit). The tag is drawn and a frame painted
  before the work starts, and it goes when the work ends, in one step. Only work expected to take over 150 ms on this device
  shows it: each kind's time per unit (a state's edges and nodes) is learnt from its last runs in this page, so a fast desktop
  rarely sees it and a phone often.

### Cash and the clock

- **Cash**, four significant figures (to the dollar under a million), moving as fares are paid and
  running costs drain. In a sandbox the box says so in the muted colour, with the money since day 1 (the cash minus the $10B start)
  and today's fares and running costs in its hover. The hover ends with a line saying money
  rates are multiplied by 100 (`moneyTab.scaleTip`).
- **The clock**, all of it the local time where the player is looking: the time
  and the date on one line. The date never carries the year; its hover does. The calendar is in [world.md](world.md) "Calendar".
- **The day and night picture** and its 2 px demand band sit at the top right of the map under the bar
  (`MapSky` in `ui/TopBar.tsx`), right-aligned under the time
  and speed controls, on the wide bar and the two-row one. It shrinks as
  the left-hand controls take the room (`--sky-w` in style.css; the sums assume the default UI scale,
  0.9), and below 460 px of map column the purpose filter is hidden first. The scene
  (`ui/SkyBanner.tsx`, one canvas) shows 24 hours, 12 back and 12 ahead, now being its middle.
  Its sky takes flat colours by the sun's height at the view's centre on that date
  (`game/sun.ts`); clouds sit at fixed game times, none to two a day as the day's number falls.
  At now a red train stands on a track along the bottom. The sun peeks in from the top edge at the middle of each day and a
  crescent moon at the middle of each night. Everything but the train is fixed to its time and slides left under
  it. It is redrawn on animation frames from the clock's `now()`
  whenever it has moved a fifth of a device pixel, never through Preact. The band under it has each
  hour's demand level (red high, yellow medium, blue low: `--dl-*` in style.css, both themes), so
  the colour under the train is the level now; its hover says when the level next changes.
- **Holidays**: a public holiday in a country
  the player has built track or stations in (blueprint not counted) is a pink ribbon along the sky's top over its day (its
  country's local day), with a tick where it starts; the sky's hover lists those in view, and is the sky's only hover. On the day
  itself a pink dot sits before the date (its hover is the date's, which names the holiday). A holiday
  several of those countries keep on the same local date is one line (`groupHolidays`):
  the same name, or names `SAME` in `game/holidays.ts` counts as one, shown by its one name or by `SAME`'s; the sky's hover names
  every country, the date's names two and counts the rest past three. A superholiday's going-out and coming-back days
  (docs/world.md "Calendar") are a paler pink ribbon with a small arrow at the start of
  each, right for out, left for back; its days away a pink ribbon. The sky's hover names it with
  the dates of that part of the run (`RushSpan.dates`), also on a day away that is
  no holiday.
- **The dot** before the date is a button while a
  superholiday where the player has built is under way or goes out within 2 game days (otherwise
  it is a plain pink dot, there only on a holiday's day). It is yellow
  (`--yellow`) while every such run is still ahead and pink once one is
  under way or a holiday is today. Its hover gives each run within 21 days with the dates of its days
  away, then the click's day by its part of the run. A click sets the Day choice (Settings) to the run's
  going-out day (once those are past its coming-back day, then a day away), and a second
  click back to the day shown before.
- **Speed**: pause, then
  slower and faster buttons with the speed between them as text: one step along the slider's 20 stops (`SLIDER_STOPS` in
  `game/clock.ts`, real to 100x, spaced for the eye; "real" is 1 game second per second, 1/60 of 1x, and "4real" is four times that),
  each button off at its end; the
  comma key slows and the period key speeds up by one step (`clock.stepSpeed`; held, they keep stepping every 90 ms at most).
  **Click the speed** for the slider; the speed stays until changed (not saved with the game). Settings > Game "Use legacy time speed
  controls" (remembered in the browser; on for a browser with no stored settings and no saved game, off for one that has played before
  without choosing) gives pause, 1x, 4x and a third button showing the speed as text (a click runs it, a double click opens the
  slider), with the comma and period keys still stepping. **Space** pauses and resumes at the speed that was running, even with a
  button focused.
- **A new game starts paused** (`pauseNewGame` in `main.ts`), a sandbox and a real network's
  too (from the start menu or the saves panel; a `?new=1` page runs as before); a saved game opens running.
- While the tab is hidden the clock stops, unless "Run in background" is on (Settings), when it runs
  on at the chosen speed with fares, running costs and autosaves, and the map catches up when the
  tab is shown again.

### The clock's cap

**While the player's edits are not yet in the figures** the clock runs no faster than 4x (`demandCapped` in
`game/lineFigures.ts`; never lower than 4x, Anita 2026-11-04): after an edit, until every changed line leaves
`linesPending` at its cluster's local result or, if there is none, the whole result.
On an intercity edit the line's own "calculating trips…" label (`linesCalculating`) stays until the whole
result. After an edit no line's riders follow (fares, a station link or building, a line
removed or stopped running, an undo), the cap holds until the whole solve's final. It also holds while
the network waits for a game or a zone a station has just reached to load. The rule is the same wherever the camera is:
nothing the view alone starts caps (a pack opened on a pan, the zone in view refined from
rough, the zone in view solved first), and nor does a whole solve with no edit in it (a load's after
the clock starts, a cached result's network solved again). The chosen speed's button is dimmed,
its hover says the clock is held (`topBar.speedCapped`), and
the cap lifts by itself; the status tag shows all the while it holds.
A new line in `linesPending` holds the cap after quiet edits too.
Demand that stopped (its notice) caps nothing.

**A quiet edit does not cap** (`game/editCap.ts`): a train count or headway change at a level not in force on that line now, or by
less than half of what it was (counted from before the edits since demand last settled, in trains
for a count and trains an hour for a headway; from or to 0 is never small), or a stop edit on a line
with no trains at any level. The status still shows trips being calculated meanwhile, its hover without
the clock line. One edit that would cap among quiet ones caps for them all; every other edit
(track, stations, new lines, train length or type, fares, undo) caps as above.

### Narrow maps and Demand shown for

- **Narrow maps** (Anita's sketch): two rows below 700 px of map column.
  Row one has the name, the cash (the same box as the wide bar's), then the time and date at the row's end; row two has the mode bar
  with the transit share under the name and cash, then the speed buttons under the clock. The same thin divider as the wide bar spans
  both rows, left of the clock and the speed buttons (`.bar-rule`). On a short row the name
  gives way (onto two lines, whole words). Below 300 px the bar takes three rows (the name and cash; the split; the clock and speed,
  no divider), with cash, time, transit share and all speed controls kept. The time and date end at the same right
  edge as the speed buttons under them. Hovering the split or the time gives what was dropped.
- The **Autosave off** notice links to [Saved games](#saved-games) when this tab cannot autosave.
  The × closes any notice under the top bar until its message changes, the condition clears and returns, or a game opens.

**Demand shown for** (`ui/DemandSelector.tsx`, display setting `dayShown`): the
"Day" choice in Settings: Average (the default), Weekday, Sat or Sun, and while a superholiday is within 21 days its days as icons
named on hover: a right arrow for a going-out day, the calendar for a day away and a left arrow for a coming-back day; each reads as
the average once it has passed. The average is 5 weekdays, a Saturday and a Sunday over 7 ([demand-rules.md](demand-rules.md)
M54). It sets the day every demand view shows, the split included, and does not follow the clock,
so nothing jumps when the clock enters a weekend. Hovers state the day beside every demand figure
(`shownDayPhrase` in `game/ui.ts`). A switch of day shows at
once. The trains, platforms, the
past 24 hours' riders and the panels' Today counts always follow the clock.

## Trouble list

[T-1433, `ui/TroubleList.tsx`; shown as the "Issues list", hovers "Show issues list" and "Hide issues list"] What is wrong on the network, in one list at the map's lower right,
10 px in from the bottom and the right, with the map's attribution button just left of it on the same baseline
(the attribution opens leftward, kept clear of the button's measured width) [T-2932]. Shut, it is a square button with an orange
alert mark (20 px) and the count in orange (`--warn`, T-3151: most items are not large problems), 15 px bold; open, the list stands above it (300 px wide, scrolling past 260 px or half
the window), and the button shows as on. Open or shut is remembered per browser
(`anitabuilder-trouble-open`); it never opens by itself and makes no sound. With nothing on the list
the button is gone. While a finger holds a build tool's button row (ui-building.md "Building by touch"), the
button and list are hidden, and come back as they were.

- **Rows, worst first** (12 px type, one row each, the whole row's hover giving the figures):
  lines with a confirmed break in their route (chip and red alert mark, with the reason in the hover and line panel once known) [T-7921],
  places where a line's reversal partway limits it (T-4178, as the map's reversal icons; an
  amber U-turn disc, the station or "Track end", up to three of the lines' chips); orange and red
  capacity tags, the map's tags at 90% and up (`NEAR_RHO`) in the demand period in force (T-3542; the hover's wait names
  it, "Each train waits 1m20s here in the morning peak") that are over capacity or
  make trains wait 2 s or more (a line alone queues only once over capacity, so a 99% tag with no wait is no problem) [T-2945], one row per
  kind by one station with the worst delay, red ones first ("Flat crossing near 14 St/6 Av", then
  the tag's "+3:40" or "104%"); lines leaving riders at the platform (a person and the count, both red; the row reads "{line} crowding") [T-2934, T-2944] where
  at least 3% of those who came for their trains (each once) and 10 riders were left in the past 24 hours; lines
  whose trains left full at least a quarter of the time with fewer left behind (a train and
  "26/81", same label); a bus line's hovers say buses and a ferry's boats [T-2941]; running lines that full track lowered
  below what was set (chip and grey alert mark, "{line} running less often than set", the one row whose text wraps), listed
  as long as a weekday or weekend row keeps its old number (`RowFigs.was`, behind the line panel's clock button; a lowered
  weekend percent alone gives no row), with no hover and a click selecting the line, except where only weekends were
  lowered: the hover says "Weekends" and the click opens the timetable window too [T-8484]; last, lines with no stations
  (its chip, an alert mark, the hover "No stations"; a click selects the line). Within a kind the bigger figure goes first
  (lowered lines keep the lines' own order). A row's hover ends with a line starting
  "Try: " that names what to do about it (a few words per kind of capacity limit, `fix` in
  `game/capacityKinds.ts`, none where trains reverse on bare track, T-7725; more trains for crowding; stations for a line with none; rebuilding the track
  for a broken line) [T-2933].
- **A click** on a broken line with a marked place selects it and restores and frames its mark. The hover
  matches the line alert (T-6515, T-6517), adding the "Try:" line only for a gap or no-route text. Other clicks move the camera as search does:
  a line to its stops, a place to zoom 14 or closer.
  With the select tool it also selects the line, the reversal's first line, a capacity tag's
  junction or station (a tag on plain track selects nothing).
- **Cheap on big networks**: the capacity tags and reversals come with the world as the map draws
  them; the past 24 hours' counts are asked once a game hour and when riders are worked out again
  (`accountVersion`), not on the panels' refresh (up to four times a second, and no sooner than twice the last
  answer's time after it, so about once a second on the largest games) [T-3793].

## Save update card

When any save opens with changes, one confirmation lists previously running lines that stopped, lines that lost over half
their trains, lines with a longer route, loops set One way (`track-rules.md` E26), lines given free crossovers and stations that lost their passing tracks, in that
order (`TrackApi::load_changes`). The card of a v0.4 or older save opens with "Your save was updated. Trains need real track to turn
back.", a newer save's with "Your save was updated for v0.6.". The v0.6 train-type question has that second sentence too, and
leaves it out when the card before it has just said it. A line lost its trains if some row of its schedule has under half of them, more than 2
fewer, and over 5% fewer trains an hour. Its route is longer if either direction is over 5% longer. A return the save
didn't hold is compared with the way out if v0.4 ran back along it, and otherwise not at all. Buses and ferries are in neither group. A line that only got slower on the same route is not listed. The first three groups compare lines listed in `running` when saved, including built service in inactive cities. In a v0.4 or
v0.5 save without that list, a line ran if the save's money record (`lineDays`) has fares or running cost for it: in v0.5
on the record's newest day or the day before, in v0.4 in its last 7 days. So a line the player broke in that time is listed
too. Where the record is missing or under other line ids, a v0.4 save counts every running or broken line as having run and
a v0.5 save counts none (`workers/ranAtSave.ts`). Lines appear with
their chips and names and can appear in more than one group, but the crossover group is only its count: nothing is wrong with those lines. Stations appear by name. Only the lists scroll. The redraw
question and its Keep as is and Redraw all buttons stay visible below them. Without a redraw offer,
the button is Close. Only the buttons dismiss the card. Only v0.4 saves offer a redraw.
A network viewed from Community shows the card without the
redraw question.

## Tutorial card

[`ui/Guide.tsx`, `game/guide.ts`; the words are `guide.*` in the messages] A flat
post-it at the map's upper right under the day and night picture, 240 px wide, not tilted, no shadow. A heading, an x, then a row per
step: a tick box, the step, its counter at the right. Done steps
carry a tick; the step in hand (the first not done) is in the text colour, steps after it muted. Ticks
show at once. Some steps have a note under the step's words, always in the muted colour: from when it is the step
in hand, and for the rest of the card once ticked (the card has only the text colour and one grey); a step after the one in hand, not
yet ticked, shows none. The search results open over it. Two cards, one after the other.

**The first card**, reading demand, then laying a line:

| Step | Counts |
|---|---|
| `zoom` | only in a game started on the world map (Choose on map, or a location far from every zone): a zone in view at city zoom (not the zoomed-out bubbles) with its demand drawn |
| `split` | the pointer on the top bar's mode split in this page |
| `bubble` | a bubble selection |
| `trip` | the trip explorer with both ends |
| `destinations` | the demand view on Destinations |
| `track` | 5 km of any track, blueprint or built, not switched off |
| `stations` | 3 stations, blueprint or built, at least 500 m apart |
| `construct` | at least 5 km of built track and 3 built stations 500 m apart |
| `line` | any line |
| `stops` | stops of the line with most, goal the lesser of 3 and the built stations |

**The second card**, running the line:

| Step | Counts |
|---|---|
| `trains` | any line with a train at any demand level |
| `play` | the clock running (a new game starts paused) |
| `crowd` | the pointer on a line panel's crowding dot (any level's) in this page |
| `levels` | the demand levels with at least one train, on the rail line with most, goal 3 |
| `traffic` | the track display on Traffic |
| `star` | the transit share of the zone in focus on the average day at 1% (`GUIDE_SHARE`), or any region's star |

A step ticks the first time its check holds and stays ticked (undo never unticks it); counters keep
following the world and cap at their goal. A later step can tick before an earlier one. Once every
step of the first card is ticked, a Continue button appears under the steps and opens the second
card; the second card's last tick gives a Done button (closes the card for good in this game).

- **Who sees it**: a new game (normal or sandbox) in a browser that has not finished the first card once; not
  a real-network start or a `?new=1` page, and not a save made before it existed. Finishing
  (every step of the first card ticked) is remembered in the browser's UI settings (`guide`); a game started after it has
  no card.
- **Kept in the save**: the header's `guide` (ticked steps as bits, `GUIDE_BITS`; `hidden`, `closed`,
  `card` 2 for the second card, `zoom` for a world-map start), set by the clock worker on a new game
  and updated by the page's `guide` message. A reload picks up where it was.
- **Closing and back**: the x asks first, saying it can be restarted in Settings, then hides it in this game; Settings > Game's
  Tutorial row has Start again in every game: it clears the ticks and the hidden, closed and card marks and shows the
  first card, whether it was hidden, finished or never there (a game saved before the card); steps
  the world already meets tick at once.
- **The view rows fold**: while the first card is up, the map's station ridership and track colour
  rows (ui-demand-views.md) show only their fold icons, as if folded, without changing the remembered
  folds; a row the player opens stays open for the page. The demand bubbles' row shows as remembered,
  since a new game with the card opens on Homes (any other new game opens on Destinations). The second card shows every row as
  remembered.
- **Longer hovers**: while the card is up in a game (`guideVerbose` in `game/ui.ts`), the
  track tool's road chip says in words that it counts road crossings, and the
  line panel's crowding dots and the Lines list's crowding say what the peak load is and, when
  at most half the line's stretches are past 100%, that more trains would run mostly empty and may cost more than they earn.
- **Out of the way**: it hides while a confirmation or the saved games panel is open, and with F2.
- **A phone held upright** (the dock under the map): narrower, only the heading and the step in
  hand; a tap on the heading opens every step. The build bars and the figures of what is being placed lie over the card;
  the messages above the bars lie under it.

### The ripple

[`ui/ripple.ts`] Rectangles in the accent colour round the control the step in hand uses, growing out from its edge as they
fade, one every second, on and on until the player presses that control. One fixed canvas over
everything with no pointer events, placed from the control's box every frame, so a scrolling dock keeps it on target. Nothing
is drawn while the card is out of sight, the pointer is held or the stop editor is open on the stops
step.

- **Targets** carry `data-guide="<step id>"` (`selectors` in `ui/ripple.ts`): the button the step names; for `stops` Edit stops (the
  attribute is off while the stops are being edited), for `trains` the stepper in the High row of the Schedule, for `levels` the
  stepper of the first row with no train, and "end" the card's Continue or Done button once every step is ticked. The split
  step points at the top bar's mode split by its class (`GUIDE_SPLIT`). The bubble, trip and transit
  share steps point at nothing. The tab icons carry `data-guide-tab`, the view rows' fold icons `data-fold`.
- **When**: from 0.35 s after a step becomes the step in hand until its control is pressed; on a
  click on any row of the card (the step's own control, so a done or later step can be pointed at
  too), likewise until pressed. Once pressed, three rings 0.5 s apart come again after 20 s without a click, key or wheel while it is
  open (at most 3 times per step).
  A pulse that is due while the pointer is held (a drag) or the stop editor is open on the stops step
  waits for it to end.
- **Out of view**: a target whose tab is closed ripples the tab icon; the line panel steps with no line picked
  ripple the first row of the Lines list when that tab is open; Destinations or Traffic in a folded row
  ripples the row's fold icon. The ripple moves to the target itself as soon as it shows (the tab opened, the
  dot drawn), and back to the stand-in if it goes. A target scrolled out of its pane is scrolled into
  view (instantly) first, then ripples.

## Saved only in this browser dot

[`ui/KeepDot.tsx`, `game/keepNudge.ts`, `game/keepState.ts`, notes/T-1823.md fix 9] A
yellow dot just right of the map's
search glass, level with it. Hidden while the search box is open. Its hover says the game is saved only in this browser, that clearing
the browser's data loses it, and that an account or a downloaded copy keeps it. A click opens the account panel
(Sign in, or the account if signed in). No x, no buttons. Where accounts are off (no account server:
localhost until `?acct=live` or `?acct=local` is set, or the server cannot be reached) the hover offers only the copy and a
click downloads the game, as the saved games panel's Download does.

- **When**: after an hour of real play in a game kept only here: the clock running, the tab visible,
  a saved slot this tab writes (a `?new=1` page has none, so never there). Counted in 5 s steps and
  kept per slot in localStorage `anitabuilder-keep`;
  nothing goes in the save file. `?keepMs=<ms>` shortens the hour for a check.
  The count stops once the game is downloaded. Entries of deleted slots are dropped.
- **Kept only here**: the slot is not an `account:` game, was never uploaded to an account (`cloud.acct`
  set and `rev` above 0, even if that account cannot be reached now) and is not tied to the signed-in
  one (`tiedTo`). Adding the game to the account (at the sign-in question or from the saved games
  panel) ends the dot.
- **Goes away**: when the game is on the account, or after any download of it (the saved games
  panel's Download or the file in Settings; `markDownloaded` in `downloadSave`). Never otherwise:
  there is no way to close it, and it is back after a reload while neither has happened.
- **Not on your account yet** (notes/T-2613.md): the same dot, ahead of the case above, when the
  playing game (a slot this tab writes, tied to the signed-in account, not given way to another device)
  has had its latest change fail to reach the account for 2 minutes (the slot's record holds the
  reason; `?keepMs` shortens the 2 minutes too). The hover says so with the reason, that the game is saved in this
  browser and, when the server could not be reached or the browser is offline, that a click tries again. A click saves by hand (as
  Ctrl+S), which
  sends it at once. Gone within 5 s of a send going through. The clock worker sends a failed one again
  every minute, paused or not, and at the browser's `online` event.
- **Out of the way**: hidden with F2 and while the start menu is up.

## Search

[`game/search.ts`, `game/placeSearch.ts`, `ui/Search.tsx`]

- A square button with a magnifying glass at the map's upper left, under the station ridership row
  (the last of the controls stacked there; the top right is the day and night
  picture). The open box's results drop over the map below it. A click, `/`, Ctrl+K or Ctrl+F, from anywhere but a text
  field or the confirmation dialog, opens the input in its place, focused. Ctrl+F is kept from the
  browser only then. Up and down move through results, Enter or a click picks, Escape clears and
  closes it, as does leaving it empty; left with text, it stays open.
- It finds the save's stations, its lines (by name, or the badge symbol exactly), the registry's
  cities and zones, and the towns and neighbourhoods of every zone's OSM place list (a place's other
  OSM names count). Places are found by a worker (`workers/placeSearch.worker.ts`), so no query holds
  up the game: it loads the place lists of the zones within 30 km of the view when the box
  is first focused (while a search of three letters or more finds fewer than five, the next nearest
  zones' lists one at a time, the 48 nearest within 200 km at most), and for each
  query one shard of the world name index (`pipeline/place_index.py`), so a town anywhere is found by a word of its name starting with
  the text; substrings and nicknames only in the lists near the view. Results show as they come; the row the player
  moved to stays under the cursor. Matching ignores case, accents and punctuation: exact names, then
  names starting with the text, a word starting with it, containing it, then clipped nicknames
  ("south philly": each word starts like a word of the name bar its last two letters, keeping at
  least four). Ties list cities, lines, stations (busiest first), then places: those within 200 km of
  the view first, then bigger kinds, then population. A query of one or two letters (one CJK
  character) finds a far place only by its whole name, after every near one. No addresses (no
  geocoder).
- Up to eight rows: a line's badge and kind, a city, a place a hollow ring and its kind,
  a station its line badges (one per badge look, four at most), blueprint stations muted. Results
  sharing a name get a muted second line telling them apart: the city; within one city the lines
  only this one serves (three at most, a shared first word once) or else its compass direction
  from the others. A place more than 200 km from the view gets its city there too. Stations of one complex sharing a name are one
  result, picking the platform with the most lines.
- A pick moves the camera at once: a station to zoom 14 or closer, a line to its stops' bounds, a
  city to its registry centre and zoom, a place by its kind (town 12.5, suburb 13, neighbourhood
  14.5). With no build tool on it selects the station or line (a city clears the selection, a
  place clears a station or bubble selection); with a tool on it only moves the camera.

## Keys and focus

[T-183, `game/keys.ts`] One rule for the game's keys (listed below) and search's `/`, Ctrl+K and Ctrl+F. A text field keeps every key (search's
own box gives Ctrl+K and Ctrl+F to selecting its text). Another form control keeps only its own
keys (arrows, Home, End, Page Up and Down, Enter, Space, and in a select a letter); the rest reach
the game. A select picked with the mouse gives up focus at once, so the next Space pauses; one
reached with Tab keeps it. Buttons show the browser's focus ring for keyboard focus only [T-169].

The key map [T-1819, numbers and letters of the tools back by T-1834; tables in `ui/toolKeys.ts`; letters read lowercase, so Caps Lock does not matter; none fires
with Ctrl, Meta or Alt held]. Each button's or tab's hover shows its key.

| Key | Does | From |
|---|---|---|
| 1, 2, 3, 4 | tool: draw track, place stations, delete, select; opens Build (`TOOLS`) | any tab |
| Shift+1 to Shift+7 | draw at elevation +3 down to -3 (Shift+4 is ground level; -5, -4, +4 and +5 have no key, T-3691); by key code, digit row only; with a blueprint pick in the selection bar, put the pick at that level instead [T-2285] | any tab |
| Shift+=, Shift+- | raise or lower the drawing elevation by 1 within Settings' Track levels (or the picked blueprint track's, from 0 when mixed); by key code on `document` capture so Shift+= works on US keyboards without colliding with plain `=`/`-` map zoom [T-5279] | any tab |
| B, L, A, F, Y | open the Build, Lines, Stations, Finances or Cities tab (`TAB_KEYS`; a half-drawn route stays) | any tab |
| U, O | start a new bus line, a new ferry line (`BUS_KEY`, `FERRY_KEY`) | any tab |
| M | swap the map for the network diagram, and back (`DIAGRAM_KEY`, `diagram/view.ts`) | any tab |
| T | explore a trip; the tab stays | any tab |
| P | add a point to track; the tab stays | any tab |
| D | demand bubbles: None, Homes, Destinations, Total and then None again, once the view's demand is ready (`DEMAND_KEY`, T-2338); each of the four buttons' hovers names it | any tab |
| N, S, G, C | new line, edit the selected line's stops, add every station the selected line passes, construct blueprints (`ACTION_KEYS`) | any tab |
| E, Delete | E enables the picked blueprints when any is off and disables them when all are on (`SWITCH_PICK_KEY`, T-2338; the Enable hover, and the Disable hover while all are on, name it); Delete removes them | select tool |
| R | rename the open station, bus stop, line or line group (`RENAME_KEY`). The pencil's tooltip shows the key | a station, bus stop, line or line group panel open |
| Space, Esc, F1, F2, Ctrl+S/Z/Y, `/`, Ctrl+K | pause, back out, open the help panel, hide the interface, save, undo and redo, search | any tab |

C stays Construct's, so Cities has Y; A opens Stations and S is Edit stops (Anita's pick); add-passed-stations
has G (gaps). Anita wants 1234 kept for the tools (T-1834), so elevation is on Shift+1 to 7 again.

Triple click on a line name (Lines list) or a station name (Stations list) renames it.

## Help

[`ui/HelpPanel.tsx`] The plain "?" at the top of Settings or F1 from
anywhere (`HELP_KEY`; the browser's own F1 help is prevented; nothing while the interface is hidden, or a dialog
or the start menu is up) opens a panel over the map beside the dock, under the tab row. Esc (before the game's own
Esc, so the selection stays), a press outside, F1 or the button again closes it.

**The explainers** first (`EXPLAINERS`): a row of buttons, each closing the panel and opening its explainer:
[the Modes window](ui-building.md#the-build-tab), and the Demand, Navigation and Track windows below.

**Common questions** next (`questions()`): a compact list of what players ask again and again, each a line with
a chevron that opens its answer under it, one open at a time, ruled off from the controls below. The answers name
the game's own controls through their keys in the messages, so they follow those labels in every language. An entry points to a
setting
only when its default does not already fix the problem (Anita). New questions are proposed to Anita first.

**The controls** then list only those no button shows (`sections()`; `phoneSections()` on a phone or tablet, only what a finger can
do): gestures, building modifiers, keys and panel gestures, the keys' letters read from the key tables. Rows that belong to one mode
show for shown modes (`modeShown`; [the Modes window](ui-building.md#the-build-tab)), and a heading left with no rows is omitted.
A control added or changed that a button does not show gets its row here.

**The Demand window** (`ui/DemandSheet.tsx`, its rows in `game/demandSheet.ts`): every type of trip, one row each, for the city
in view on the day shown, which its Day buttons change as the Settings row does (one control, `ui/DayChoice.tsx`).

- **Rows**: the purposes within a city's reach, nearest first, then the longer trips in the country (Long trips) and abroad
  (International long trips), then the holidays. Work holds the commutes to other cities. The holidays are a part of the two
  rows above, so they have a figure and no share.
- **Size bars**: beside each figure a thin bar in the row's color, on a log scale from 1,000 trips (1 px, as anything less) to
  the window's biggest row (full height, that of a time of day slot, both ways together).
- **Figures** are the ones the city view's By purpose graph adds up: the city's trips by length and its corridors. Where
  nothing can carry a trip between cities (no station in the game, or its load over and no solve with a market on its way, as with
  stations near no city), they and the city view's To other places come from the market rows, the same as a solve's (`placeCorridors`).
  Otherwise all three wait for a solve, also while a save loads or when a city's data failed to load.
- **Curves** share one distance axis (log, 400 m to 18,000 km), and each is drawn to its own height, so only shapes compare.
- **Hours** come from the purpose table; a longer trip's two ways share one set.
- **Until a city's own figures are in** the curves are the world's, a small table shipped with the app
  (`game/worldCurves.json`, one average day whatever the Day buttons say), with no amounts, shares or hover. "World" stands
  where the city's name goes, "Calculating trips" while a city in view is being worked out. With the long trips off, their
  rows and the map are left out.
- **The map of trips between countries** (`ui/CountryArcs.tsx`, its figures in `game/countryArcs.ts`) draws `country-arcs.json`, which
  each freeze makes and which downloads when the window opens; a build with no such file has no map. An arc is as thick as the
  pair's trips on the day shown (the country view's sum) and colored by its border multiplier, a sandbox player's own included.
  It opens on the world, on a phone on Europe, with the pairs of 20,000+ trips and each country's biggest of 300+.
- **Pointing at a country** shows its arcs of 300+ trips, 40 at most and at least its 8 biggest, and fades the rest. Its land is found on
  a half degree grid, else the nearest dot in reach; right on its dot, a country too small for the grid (Singapore) comes first.
- **A click or tap pins a country**: its arcs stay lit, through a change of view too, until another country is pinned or it is
  unpinned (it again, the sea, or Esc, which then leaves the window open). While pinned only its arcs answer a pointing mouse:
  the nearest within 8 px is drawn stronger with a tag of the two names, trips per day and border multiplier; on the pinned
  dot or land clear of arcs, the country's own tag. A mouse press is always for the country under it. A finger has no hover,
  so its tap shows an arc within 16 px, unless it is on a dot or the pinned country.
- **Pairs never shown** are `NO_ARC` in `pipeline/country_arcs.py`; their trips are left out of the totals too.
- **One country's regions** (`ui/CountryRegions.tsx`) are the map's fourth button, named after the pinned country, else the country of
  the city in view; a country of one region has none. A region's color is the share of its visitors on long trips who are on
  holiday, those from abroad included (`marketRule.ts` `countryVisitors`, by the same rule as every holiday figure; at least 25%, the
  ordinary trip's part). The share is the same every day; the tag's visitors follow the day shown. Never a multiple of what a region would get without hotels:
  it reads as that many times the trips. The regions draw first in plain land color and take their colors together.
- **Its dots** are hotel towns by rooms, which say why: the country's 40 biggest of 1,000 rooms or more within 20 km, those under a
  bigger dot left out. They take no pointer.
- **Pointing at a region, or pinning it with a click or tap,** works as for a country on the world map, by the same code
  (`ui/countryMap.tsx`): arcs as thick and as many, to the other regions of its country, and the same ways to let go. Its figures are the
  long trips both ways on the day shown, without commutes (`countryArcs.ts` `regionArcs`). The arcs are one color, as no border changes
  them. An arc to a far region goes into its box. The pin ends when the map changes; the fourth button keeps its country.
- **Far regions** (main land over 300 km from the rest) get a box clear of other land, in a corner where one is free, when the rest is then drawn 1.2 times bigger or more.

**The Navigation window** (`ui/EffectiveTimeSheet.tsx`, its figures in `game/effectiveTime.ts`) also opens from the trip panel's "?"
beside Effective time, with the trip left selected behind it: why a rider takes the train, the car or a plane.

- **Every figure comes from the rules**: the demand model's and the ride times through `game/effectiveTable.ts`, which a test holds to
  the Rust, and money, cars and planes from the app's own. A new game's fares are used, never the player's own. Only the example's
  situations are fixed: a home near Yonge and Eglinton in Toronto, its four trips, and their walks and waits.
- **What a minute and a dollar count as**: a list of each (T-8619). The dollar's countries are the US, Japan, China and India; the
  example trips use Canada's figure.
- **Four trips**, a bar for each way of making them, quickest first, the most used in bold. The bar's minutes are whole and add
  up to its total. Every part has a hover with its name and what it counts as, since the narrow ones have no room for a name.
- **Two charts by distance**, each on its own scale, for trips to downtown and intercity, both center to center
  (intercity: the same walks and boarding for a train as downtown, a train every 30 min, the car parked downtown): the lowest line is twice as
  thick, and the strip under each has the shares if all of it were built. Distances are round km or round miles. A mode
  whose distance fare isn't 1x says so beside its name ("Maglev, 1.5x fare").
- **The share curve** has the selected trip's dot, as the trip panel gives its two times. A trip
  between cities has none, and one past the axis stands at its end.
- **Boarding, transfers and crowding** (T-8707): what boarding and each kind of transfer add, as bars with a minute the same width
  in every row, and what a minute of riding counts as by load, a curve each for trains, buses and cable cars. The test's writer
  runs the demand model's own crowding rule for the curves. Left out: the extra minute for a transfer on foot at a bus stop, and the transfer fare.
- **On a narrow window** the real time is left out, and the charts and lists stand under each other.

**The Track window** (`ui/TrackSheet.tsx`): how trains use the player's track, in seven panels with a few sentences each:
directions, turning back, the quickest round trip, passing tracks, platforms, waypoints, and throughput.

- **The drawings are fixed examples**, and the trains per hour are written in the file with their source: a rule they
  illustrate changes them by hand. The directions, turning back and passing tracks drawings follow the game's driving side.
- **On a narrow window** everything stands in one column.

**Hiding the interface** (`ui/hideUi.ts`): F2 (`HIDE_UI_KEY`, any panel or field, with no
modifier) puts `ui-hidden` on the page, whose rule in `style.css` hides every panel and control over the map,
the day and night strip included; the map, network, bubbles, station labels and hover tags stay, and the
map takes the room. F2 or Esc brings it back (Esc first, before every other Esc). While hidden, pressing F2 and then moving the mouse
show at the top
centre which key brings it back; it disappears 3 s after the key or the mouse stops.

**Confirmations**: a centred dialog with operation-specific text, cancel
and action buttons. Cancel has initial focus, Tab stays inside, Escape cancels, focus returns when
dismissed, and the map and tools are blocked meanwhile.

## Settings

A search box heads the tab ("Search settings", `ui/SettingsSearch.tsx`): typing hides every row whose shown text (labels,
options, icon buttons' names), section heading or keywords do not hold each typed word, ignoring case, accents and full-width
letters; a matched heading shows its whole section, a matched row its heading; "No settings match" when none. Keywords are a
short list per labelled row or heading (`ALIASES`), in English and the player's language, both always searched; a new setting
needs no entry to be found by its label. Esc or clearing the box shows the tab as it was. Every section with more than two rows
folds and unfolds from its heading or its right-end arrow (`ui/SettingsSection.tsx`), remembered per browser (`foldedSettings`),
with every section showing while searching.

### The rows in order

`ui/SettingsTab.tsx`, remembered per browser, in order:
- icon buttons at the top, Help (a plain "?", opens the [Help](#help) panel), Community and, when accounts are on, Account or
  Sign in (the person icon, the account panel, [Account and leaderboards](#account-and-leaderboards)), with light text beside
  the icon, "Signed in as alice" or "Not signed in";
- Demand bubbles, first the Day choice (Average, Weekday, Sat, Sun; "Demand shown for", above), under this heading since it sets
  the day of every demand figure, then the Purpose choice (the map's purpose filter, the same list as the one on the map's
  demand row, which phones do not show), then three sliders: Size (0.25-2x; the radius is the slider times `BUBBLE_BASE`, 0.75),
  Opacity (20-100% of the built alpha, default 70%; for the commuter and longer-trip bubbles, not station discs; ignored while
  bubbles are selected, but not while a whole zone is) and Detail (4 steps from coarser to finer, the third by default), the
  Colors choice (3-color by default, 2-color, which shows two colour pickers labelled 0% transit and 100% transit, Purpose or
  Color blind; both in [ui-demand-views.md](ui-demand-views.md) "Local trip bubbles"), "Show transit by mode" (off by default,
  no hover; "The goal number"), then two sliders lined up with Size, Opacity and Detail: "Station size" (0.5-2x, 1x by default,
  the zoomed-out station dots, which disappear sooner at smaller sizes as you zoom out; [ui-map.md](ui-map.md) "Stations") and "Station circle size" (0.5-2x, 1x by default, the station ridership circles' radius;
  [ui-demand-views.md](ui-demand-views.md) "Station ridership circles"),
- Show (trains, stations, station names [off by default], "Track at capacity" [the capacity markers], "Crowded trains" [the
  Traffic view's red edges, on by default; [ui-map.md](ui-map.md) "Track display"], "Track issues" [hover lists the marks,
  ui-map.md], "Ramps", "Lines side by side" [lines sharing track as bands beside each other, on by default;
  [ui-map.md](ui-map.md) "Lines sharing track side by side"], map labels, Terrain, "Attractions and airports", "Faces" [on by
  default, no hover; [ui-map.md](ui-map.md) Life at stations],
  - then two rows of toggle buttons with no label above them: first the level buttons +3 to -3, all lit, a click removes from
    the map that level's track, the lines on it, its stations and their names, its junction, ramp and capacity marks and the
    cars of trains on it, and picks and snaps pass over them, so pieces laid exactly over each other at two levels can be
    reached; a ramp fades out toward a hidden level (removed rather than faded, DECISIONS.md 2026-11-27); kept while the page is
    open, not remembered, so a reload never opens on a map missing a level; 0 also hides every bus and ferry line with its stops
    and ports, from the map and the schematic, while a raised busway or bus station goes by its own level;
  - under them icon buttons for every mode offered (`modeShown`) or hidden now, whether or not the game has any (Tram, Train,
    Rubber-tired metro, Monorail, High speed, Maglev, Bus, Cable car and Ferry, the Lines tab's Type icons, each white with its icon in its
    `MODE_ICON_COLOURS` mode colour, lit and unlit like the level buttons), a click removes that kind's lines and their
    vehicles, its track (a busway is the buses') and the stations no shown kind uses (one stays while its own kind or any line
    stopping there is shown), with their names and marks, from the map and the schematic, picks and snaps passing over them,
    kept while the page is open as the levels are, with a small "Show all" button at the end of the mode buttons row while any
    level or mode is hidden [takes no space when nothing is hidden];
  - then "Blueprints" [remembered in this browser (localStorage)]: unticked, no blueprint is drawn or picked (track, stations,
    lines, BRT lanes, their marks and drag squares), Construct and the blueprints themselves unchanged, a viewed community
    network opens with them hidden whatever the setting, with a switch of its own while viewing, the Lines tab hides lines one
    by one, [ui-inspectors.md](ui-inspectors.md) "Hiding lines"),
- then Game (right after Show; below), Real world network (None, Passenger or All, then "Show stations", off by default,
  [ui-map.md](ui-map.md) "Real network"),
- Riders on trains and platforms: no setting, since each train's fullness and each platform's filling up are always drawn,
- Volume in bold on its own row (0-100% in 5% steps, 60% by default. 0% silences every sound, including building.
  A stored Sound off loads as 0%. See [ui-map.md](ui-map.md) Life at stations),
- Map (Map or Satellite; Flat or Globe, flat by default; [ui-map.md](ui-map.md) "Globe"),
- then two sliders: Line width (50-200% of the drawn width of lines, track, casings and trains, 100% by default; station shapes
  and picking follow it; once double track parts into its two tracks up close, those keep their width on the ground)
- and Base map (contrast, 0-100%, 100% by default: below it every basemap colour but water and the land, so roads, parks, woods,
  boundaries and airfields, is mixed that much toward the land colour, in both themes, the basemap's labels fade
  toward transparent by it instead, text and halo alike, so a faded name never leaves a pale patch on water; the real network is
  left as it is; `map/basemap.ts`),
- "Rotate map with right drag" (off by default, Anita 2026-11-02: with no tilt it adds little; off turns the map back to north;
  [ui-map.md](ui-map.md) "Globe"),
- and "Show zoom buttons" (on by default: a plus and a minus at the map's right edge, halfway down, one zoom step a click with
  the map's own easing, `ui/ZoomButtons.tsx`; no hover, just aria labels),
- Theme (Light or Dark, light by default, over Pink, Blue or Green, then "Day/Night shading", on by default, no hover;
  [ui-map.md](ui-map.md)),
- Panel and text size, Localization (Language, Metric / US units, Currency), Performance (Cores, Run in
  background, Recalculate trips while paused, Calculate intercity trips, Calculate trips in less detail, Memory), Defaults (below),
- then, when accounts are on, Account: who is signed in ("Signed in as alice", "Signed in with Google" or "Not signed in") and a
  button, Account settings or Sign in, that opens the same account panel as the icon at the top and the start menu's (sign in,
  recovery email, change password, sign out, delete; [Account and leaderboards](#account-and-leaderboards)),
- and Submit feedback at the bottom [`ui/FeedbackPanel.tsx`; the same button is on the start menu's foot and the failure screen,
  the form mounted in a root of its own from startup, `startFeedbackUi`, so it opens with no Settings tab; sent from there, the
  "sent" note shows at the page's top centre]: a centred modal "Feedback" with Name (optional) and Message, and Send feedback.
  - Under the feedback row, a Ko-fi cup icon link (https://ko-fi.com/anitamaps in a new tab) with Anita's line beside it, then
    About and Changelog.
  - Feedback POSTs to the account server's `/trainworld/feedback` (`sendFeedback` in `game/account.ts`, the same server choice
    as the account: live on anita.garden, `?acct=local` for 127.0.0.1:8083), with the build id as `version`; the server stores
    it and mails it on, so no address is in the page. What goes with the message: [below](#what-a-feedback-report-carries).
  - Screenshots [`game/feedbackImages.ts`]: against a server whose config has `trainworldFeedbackImages` above 0, an "Attach
    screenshots" button, a count ("n/4") and thumbnails with a remove button sit under the message. Up to 4, from the picker, a
    paste (Ctrl/Cmd+V) or a file dropped on the form; PNG, JPEG or WebP only. Each is shrunk to 1920 px on its long edge and
    encoded as WebP (JPEG where the browser cannot) under the server's 1.5 MB, then sent with the message. Replies take none.
    The inbox page shows them as small thumbnails that open the full image.
  - Signed in, the session rides along so the report names the account. A send that works closes the panel and shows a passing
    note at the map's upper left under the edit note, "sent! thank you for feedback" (plain text as the edit note's, 5 s;
    `showPassingNote` in `ui/PassingNote.tsx`); a failure says why (no server for this copy, not reachable, too many from here,
    or a server whose `/noritetsu/config` lacks `trainworldFeedback`: "Feedback can't be sent yet") and keeps the text.
- Station ridership circles are a row on the map instead, under the demand buttons.

### Panels, text and language

**Defaults** follows Performance. Under **New station names**, choose what to name train and metro stations,
tram stops and bus stops after (Bus stops includes bus stations and ferry ports), set the language
(Auto, English or Local), and choose whether to name new stations after
their complex (off for new players). These settings are available before opening a game and remembered in the
browser. See [track-and-service.md](track-and-service.md) "Placing stations" and [ui-inspectors.md](ui-inspectors.md) "Renaming".

**Bullet shapes** has a row per shown mode (Tram, Train, Bus and Ferry), each a row of the
four bullet shapes, the buttons touching in one compact grid (no gaps between rows or buttons) (circle, square, diamond,
outline; no hovers, aria labels only), the shape of that mode's lines that have none of their own
([ui-inspectors.md](ui-inspectors.md) "Line shapes"). Train and Tram start on the circle, Bus on the square, Ferry on the pill,
as the bullets were before (the pill is not pickable, so no button is lit on Ferry until one is picked); a change redraws at
once every line of the mode without its own.

**Panel and text size**: 80% to 120% in 5% steps, 90% by default, no reset button. It zooms the dock, top bar, map buttons,
search, loading card, tool notes and dialogs, and sizes the text of the map's DOM tags and the hover tag; the map itself is
never scaled.

**Show left panels side by side**: a check under the size slider, off by default, per browser (`display.sideBySide`). On, the
dock puts the inspector beside the tab area as a phone's does (50% each until the divider is dragged, 30% to 70%) and is wider
(540 to 720 px by the window, 480 to 960 px dragged, its own remembered width), so a list or Settings and the selected line or
station are in view together.

**Font**: Nunito, the only font and not a setting. Nunito is self-hosted (`public/fonts/`, Latin, Latin extended, Vietnamese and
Cyrillic subsets of the variable file, SIL OFL) and has no Japanese, so kana and kanji fall back to Zen Maru Gothic
(`ui/zenmaru.css`). The panels, station names and map controls follow the `--font` variable (`style.css`; `game/fonts.ts` loads
the files), and station names and capacity tags are measured again once it has loaded. The map's own labels are glyph tiles and
are Zen Maru Gothic.

**Localization**: first the Language row — a globe icon (hover "Language" over "Non-English text is translated by AI") and a
select of offered languages, each in its own name, switching at once and remembered on this device (a first visit takes the
browser's language when offered; [localization.md](localization.md) "Choosing a language"). Then a Metric / US units choice
(Metric by default): "US units" shows every distance, length and speed in miles, mph and feet instead of kilometres, km/h and
metres (panels, inspectors, hovers, the track, station and line tools' readouts, the placing rings, the scale bar of a station
complex, and prices per mile; all go through the distance functions in `game/format.ts`; the game itself stays metric). Then
Currency (it changes only how money is shown, `game/currency.ts`; [localization.md](localization.md)).

**Sort lines by** [`game/placeLineOrder.ts`], a dropdown under the bullet shapes, remembered in the browser: Default, Line name,
Line symbol, Mode, then name (the Lines tab's Type order), or Riders (most first: the boardings at the place where the list has
them, else the line's own in the past 24 hours). It orders every list of the lines at a station, stop, track or junction
(panels, Stations tab, search, transfer bullets, map and diagram tags), and in a complex's panel the stations by their first
line. Names and line symbols sort naturally (2 before 10). Default leaves each list its own order: line group then riders in the
Stations tab and a complex's rows, busiest at the place first for transfer bullets, mode then name in the station timetable, the
order the lines were made elsewhere.

### Performance

**Performance**: checkboxes, **Map tile cache**, then **Cores** [`CoresRow`], a slider of the solving workers a game loads with,
1 to one a core (half the browser's threads, at most 5; hidden where that is 1; hover "How many CPU cores to use for calculating
trips"), the count beside it and a small Auto button, lit by default: the device's rule, fewer on a big game
([architecture.md](architecture.md) 7). Moving the slider picks that count as an override, dropping both stage A's share and the
8 GB memory budget (a real out-of-memory still retries with fewer); a click on the lit Auto picks the count shown, on the unlit
one goes back. Under it, in a game, refreshed every 2 s, muted lines for the count shown: "This setting needs about 2.3 GB of
memory" (the memory row's reading at that count, the largest solving worker standing in for any added, floored at this game's
last full reading in `localStorage` until the live reading passes it; red past 85% of the limit, as the memory row, with hover
"The game runs on fewer cores when it would pass 8 GB" on Auto only), "Loads in about 1m10s" (this game's last load that
calculated its trips, kept in the browser) and "Trips are calculated in about 15s after an edit" (the page's last edit), each
wait scaled from the count it ran on as DECISIONS.md says (left as it was under 10 s) and left out until there is one; while the
slider differs from what is running, those lines read in future tense ("This setting will need about ...", "Will load in about
...", "Trips will be calculated in about ... after an edit"). Then, once the pick differs from the one the game loaded with,
"Applies after a reload" with Save and reload (waits for the real save through `leave()`, refuses with the save-failure notice
if blocked or failed, and reloads with the game's own `?slot=`; hidden while viewing a shared network, before slot state
arrives, or on an empty unwritten new game), else, where Auto's limit or a real out-of-memory holds the pool under what was
asked, "Running on 2 cores to fit in memory". The pick is read when the demand pool starts: a change mid-game changes nothing
until the next load.

"Calculate intercity trips", on every device, remembered in the browser, on by default on a computer and off on a phone or
tablet: off, no market pack opens, so there are no trips between zones and no demand cache. Only the player changes it. What a
game runs with is fixed when it starts loading (`startMarket`, game/ui.ts): while the box differs from that, "Applies after a
reload" with Save and reload is under it, as under Cores. The start menu's settings show the same box. "Load without intercity
trips" (the start menu's memory warning) leaves the box alone and marks the game's slot in this tab (sessionStorage): that slot
loads without intercity trips here until Save and reload under the box or until another game loads in the tab; other tabs and
games follow the box, but for a save that stopped twice ("Loading", "A game that stops"). **Said on the map**: at the bottom,
until the player closes it, a game loaded with the box off says there are none and how to turn them on (a phone or tablet in its
own words), until the box is ticked, once closed never again in that browser (not for a network opened without trips;
`ui/RetryNote.tsx`).

"Calculate trips in less detail", on every device, remembered in the browser, on by default on a phone or tablet and off on a
computer: every zone held coarse ([demand-runtime.md](demand-runtime.md) "Levels of detail") It applies at once, mid-game too
(the figures stay until the new ones land).

"Run in background" (off by default) keeps the clock running while the tab is hidden (the top bar's clock, above;
[architecture.md](architecture.md) "A hidden page").

"Recalculate trips while paused" (on by default): off, edits made while the game is paused start no demand solve; the first
moment the game runs again, one solve covers them all ([architecture.md](architecture.md) "Editing while paused").

There is no Map detail choice: the map is always the full one (DECISIONS.md 2026-11-12).

A **Current memory usage** row ends the section: "1.4 GB / 8 GB", the memory the game takes now against the most it aims for
here (`memBudget`: 8 GB, or 0.75 of a device that reports less; 6 where the browser does not say, and then only the first figure
shows), red above 85% of it, refreshed every 2 s while Settings is open [`game/memoryEstimate.ts`]. The reading is from the
demand workers' WASM memory (`workers/liveMemory.ts`), within about 20% of the browser's own total (notes/T-3757.md).

### Game

**Game**, right after the Show section: the game's mode, "Normal" or "Sandbox" (hover: what it means). A normal game has "Switch
to sandbox mode", which asks first ("Confirm?", then "Money cannot be turned back on in this game.", with Stay in normal mode
and Switch to sandbox mode); a sandbox has no way back, so a later campaign's or a hard start's achievements cannot be had for
free. The mode is the game's, kept in its save, not the browser's.

First in the section, **Trains run on** Left or Right [`ui/SideSwitch.tsx`]: picking the other side switches the whole game
(world.md "Running side"), at once on a network with no track, else after a question that says what it does. After a switch with
anything to report, a list opens ("Switched to the left"): To fix (lines that can't get through their stops, junctions now
crossing flat, one-way track no train can use) and Fixed (one-way track turned around, lines rerouted), each row a click that
shows the place and selects the line, junction or track and closes the list; under the row "3 places to fix after the switch"
(or "Nothing left to fix after the switch") with Show list, until another game opens.

A row "Tutorial" with a Start again button (restarts the [tutorial card](#tutorial-card)) sits under the mode.

In a game with legacy stations, a "Redraw v0.4 stations" button comes next: the same free, one-undo redraw offered once on
loading a v0.4 save (never in a Community view), with the same notice after; it goes once no legacy station is left.

Then "Auto-build crossovers".

Then "Buses obey one-way streets", off by default and remembered in the browser: a bus route runs a one-way street only its way,
with arrows on those streets in the bus tool. It shows before a game is loaded too (while Bus is shown).

Then "Use legacy time speed controls" [the top bar's older pause, 1x, 4x and custom-speed buttons, `Speed` in `ui/TopBar.tsx`],
shown before a game is loaded too.

“Double click on track to split it” follows, off by default (see [Select](ui-building.md#the-select-tool)).

"Quad track default direction" is the player's own too, shown before a game is loaded.

Then "Track levels", a choice of "−3 to +3" (the default), "−5 to +5" and "Any level", remembered in the browser: the level
buttons (and Show levels) list -3 to +3 or -5 to +5; Any level puts one level between down and up arrows, to -30 and +30, Show
levels keeping -5 to +5. The game's own ramps and flyovers go as far; a narrower pick brings the drawing level back within it
([track-and-service.md](track-and-service.md) "Levels").

### What a feedback report carries

The browser, memory, language, the last load failure, the currency, and:

- `state` [`game/diagnostics.ts`]: the clock worker's oldest unanswered edit or read and the last hour of trips,
  and the demand pool's newest solve, last step and oldest download, each with its age, so a report of figures that
  stopped says where they stuck.
- `map` [`Overlay.report`; none while no game is drawn]: what the map was showing at its last draw, so a report of
  vanished lines tells faded, hidden, never drawn and lost by the graphics card apart (how to read it: notes/T-7665.md). It has the view,
  the zoom, the kind of thing selected, what is hidden, the strokes drawn and from which buffers, how many pixels of the kept
  picture hold anything, as shown and as drawn from the network's own buffers (for the report only), and every WebGL error taken since the page opened.
- `graphicsLoss`: the last loss of the graphics ([Loading](#loading)).

`app/public/privacy.html` has to name every fact in a report. No game name or id goes in these three; `state` names the
areas whose data is downloading or failed.

## Finances tab (id `money`)

[`ui/MoneyTab.tsx`; rules: [track-and-service.md](track-and-service.md) 6.4] Cash (always the whole network's; in a sandbox the money
since day 1 instead, the cash minus the $10B start); then, in this order, yesterday and today, the fare controls, History, vehicles,
the value of the track and stations built, and the loan.

**Yesterday and today**: fares, running trains, upkeep, the loan's payments
while a loan is out or was paid yesterday (the network's only, never a region's), new trains,
construction, net. Upkeep's hover has dollars per km of viaduct, the other levels as multiples of it, dollars per station and per
rider boarding or disembarking there, dollars per underground station, high speed rail's own dollars per km of viaduct, what a
train and a tram pay per km they run (`upkeepLines`), and the station upgrades' share; Running trains' hover has the rate per km and per car. Headed by the Lines and Stations
tabs' place-or-world toggle (one setting
for all three): with the place on, these figures and History are that region's (the
place's hover adds how a region's money is counted), with the globe the network's. A region with
nothing in it shows $0. The hovers of the Cash row's label and the Yesterday and Today headings say money rates are multiplied by 100.

**Money figures**
in panels have three significant figures from a million up ("$22.4M", "$1.15B", "$233M"; thousands
as "$450k"; under $500 "$0") and a negative one is in the alert red (`ui/MoneyText.tsx`, `money` in
`game/format.ts`); the cash (top bar and this tab) has four ("$11.36B", "$893.6M"; to the dollar under a million) and is red
with its minus when negative; hovers may give more.

**History** (`ui/MoneyHistory.tsx`): a 1d / 30d / All time switch (All time by default, kept while
the game is open): 1d is the past 24 hours, hourly, 30d the past 30 days and All time every
day, daily; over two charts, each on a
linear scale from zero, each title ending with its scope, the place's name or "all cities", since
the place switch is a scroll above.

- The first, revenue and expenses (blue and red in every
  theme, the tokens `--revenue` and `--expense`), has two bars side by side in each column:
  fares, and running costs with upkeep and loan payments. A pale red bar of the one-off costs (new
  trains and construction) sits on top of the running costs bar. Fares and running costs set the scale, the larger of the two;
  the stack's one-off part is on the same scale, cut at the top with a red cap when it would go past, so a build day does
  not flatten the others; the top's figure at the right. Then train rides as bars up from zero, the top's figure at the right (hover:
  it exactly), the
  region's with the place on and the network's with the globe, from the same ledger entries (rides
  are counted as in track-and-service.md 6.4).
- Days are the ledger's, one each in order, every
  day kept; while they span more than 90 days a column is a week (Monday to Sunday), past 90
  weeks a calendar month, past 90 months a run of months, each column's figures and hovers then a day's
  average over the days it covers, the day now counted as
  far as it has gone, and no holiday ticks (All time only; 30d is always one a column). A young game's
  few sit at the right of at least 7 days or 12 hours. The
  day or hour now is drawn as it fills (paler bars) and moves as fares land.
- Under the charts, a tick under each day or hour that was a holiday or a superholiday's day where the player has built (the region's
  country with the place on), pink for a day off and a day away, paler for going out and coming back, its hover the day and one line
  each; then, when All time spans more than 365 days, a row of year labels each at the column its year starts in, with a thin rule at
  its left (one that would run out of the chart ends in it instead), only every nth year being labelled and ruled, n the smallest of
  1, 2, 5, 10, 20, 50, 100 that labels some year without labels touching (the last year alone where none does), and the hovers' dates
  ending with the year; then the first and last dates. Hovering a column gives its
  day or hour with fares,
  costs and their parts (a loan payment its own line), or its train rides. Days run midnight to midnight in the start zone's
  local time (the ledgers'), so today's column turns as
  the top bar's clock passes midnight there; hours are written in that local time. The
  charts are saved with the game and are there after a reload.

**The fares**, whatever the toggle,
are one country's: the selected station's or city's, else that of the built station
nearest the view's centre, else (nothing built) the zone in view's, else the home city's. With fares by city the fares and the last row
below are a city's, picked the same way. The graph and rows show the network's curve times that country's fare scale, and
an edit there sets the curve (divided back by the scale), so every country's fares move with it.

- **The graph** (`ui/FareGraph.tsx`; rule: [track-and-service.md](track-and-service.md), fares) is
  the fare against trip length, both axes linear. "Nice" below means 1, 2 or 5 times a power of
  ten. The distance shown starts as the smallest nice one holding 1.2 times the last node's distance
  with every node's fare below 90% of the fare shown (200 km for the default curve) and is kept while
  the game is open; the wheel or two fingers over the graph zoom it smoothly, and the minus and plus
  buttons beside the Fare heading step it to the next nice one, from 1 to 5,000 km (in the display
  unit). The fare shown over the plot's height is always $0.15 a km of the distance shown, so the
  line's slope on screen never changes with zoom. The fare axis starts at $0, or higher
  where the base fare would otherwise stand above a quarter of the height: then the base fare sits at a
  quarter of the height. Fare ticks fall at every multiple of the smallest nice step of at least a
  quarter of the fare shown, distance ticks every nice step of at least a fifth of the distance shown,
  the last labelled with the unit.
- **Nodes**: the Money tab sets three; a curve of any other count (set in
  "Advanced fares" below) still shows and drags here, and the rows under the graph give way to one line that says where it was set. An
  Advanced button left of the graph's undo opens that panel on the tab's country.
  The first node, the base fare, stays
  at 0 km and drags up and down only; the other two drag either sideways (distance) or up and down
  (fare), whichever way the pointer first moves 3 graph units, and only that way for the rest of the
  drag; small grey arrows on a hovered node, and the cursor in a drag, show the ways it drags. A drag snaps
  distance to the nice step of at least 1/200 of the distance shown and fare to that of 1/250 of the
  fare shown (at least $0.01), within the plot; each node stays at least 2% of the distance shown (and
  0.1 km) beyond the one before and short of the one after, and its fare between theirs, so fares never
  fall with distance. The scale holds still during a drag. A node past the plot is an arrow
  on the plot's edge pointing toward it, with its hover; a click on the arrow zooms out to show it. A
  hover anywhere on the graph names the fare at that distance, a node's hover its distance and fare
  and the ways it drags.
- **When it counts**: a drag changes the graph and the figures
  below it as the pointer moves, and sends the fare to the game once on release (each change restarts
  demand), with no sound. While fare changes are the last edits sent,
  Ctrl+Z takes them back one
  at a time, and Ctrl+Y or Ctrl+Shift+Z puts them back, in order with the track's own undo and redo; the
  undo button left of the zoom buttons does the same, enabled only then (`game/fareUndo.ts`:
  the sim's edit history holds track, lines and schedules, so fare steps are kept on the main thread
  and any other edit drops them).
- **The rows**, one per node, none wrapping at the dock's narrowest width,
  their steppers lined up in one column: the base fare, then each stretch with its end distance in a box (typed, no steps) and its rate
  in a stepper, the last with its rate only (following
  the first's end; the last node's distance changes no fare, so it is only dragged). The base fare
  steps by $0.25; a rate to the next whole cent above or below ($0.138 to $0.14 or $0.13), or by a
  cent of fare where a stretch is too short for that to move it. A click on any value opens a box to
  type it, Enter or leaving the box applying and Escape cancelling (`TypedValue` in
  `ui/widgets.tsx`); a stretch's end is kept in order as a drag is. A row's change keeps every other
  row's value, so a base fare or rate change moves that node's fare and every later one's by the same
  amount, and a stretch's end keeps both rates; a rate never goes below $0. Fares show whole cents; a
  rate shows two decimals when it is whole cents and three otherwise (typed or dragged).
- **Other fares**, each once one of its lines exists: the high-speed fare multiplier (1.25x by default,
  by 0.05 from 0 to 5), its hover the rule, and after a change an undo icon; bus, BRT and each boat size likewise. Then the fare each
  change of line pays ($0.00 in a new game, by $0.25 as the base fare; at most the base fare), shown times the country's
  fare scale as the curve is.
- **The country's row**, its fares as a multiple of the reference country's (docs/track-and-service.md "Fares by country"; a city's
  against the reference country's default fares).
  The reference country's shows a plain "1.00x", no stepper and no buttons. Any other
  country's is a stepper, its default multiple until set (a US-started game's Mexico 0.40x, Japan 0.63x), stepping to the next 0.05x up
  or down from 0.10 to 19.90 (a click types one, kept to 0.01x and acting as exactly that many times the
  reference's fares); after it an anchor icon makes that country the reference, the fares charged staying
  the same, and once the player has set one, an undo icon returns to the default. A city's row has no anchor. Fares over the trip limit
  add a line with the most riders pay (`FareLimitNote`).
- **The estimate**: while a drag is under way, or from a fare edit until
  demand has solved it, two more rows give the estimated change in rail trips a day and in fare income a day, each hover giving
  the estimate and today's figure; otherwise neither shows (`game/fareEstimate.ts`: each
  layer's rail trips times exp(its fare sensitivity over its rail trips x the curve's change at its
  riders' mean trip length, line by line), fare income as the riders kept pay the new fares).
- Default fares show rounded until the player changes the curve or that
  country's scale: in an older save a country's fares are the curve times its scale,
  rounded to a cent under $0.25, 5 cents under $10, 50 cents under $100, then a dollar; in a newer game
  each country charges the round start curve it would have had as a new game's (`game/fareDefault.ts`).

**Vehicles**: a row per kind owned with a bar (in use, not in use, spare) and the count, prices in the
name's hover.

**Loan** (not in a sandbox): with none out, three buttons, $1B, $5B and $10B, each hover
saying what is paid back a day and for how long, or, disabled, why it is refused: the payments against the average profit over the past
7 days (after one whole day, yesterday's; profit is fares minus running
costs and upkeep), or before a whole day with fares that $1B is the most; with one out, the amount,
the payment per day, the whole days left (rounded up)
and a Repay button that pays off what is left, disabled while the cash is under it.

### Advanced fares

[`ui/AdvancedFares.tsx`, notes/T-3739.md] A centred modal like the schedule panel's, its top
fixed (rows coming and going under the graph never move the graph under the pointer); closed by its x, Esc or a
click outside. Esc in a box cancels only the box (a typed value, or a fare area's changed name). Top to bottom:

- a picker of the listed countries (cities, with fares by city), starting on the Money tab's, with the graph's undo and zoom;
- the fare graph, by the Money tab's rules but for drags, which may
  come right up to a neighbour (0.1 km) so a drag can make a step;
- the rows as the Money tab's, each stretch's with a
  bin (the base fare has none), their amount boxes one width; Add point (off at 50 points, `MAX_NODES`) and, for a curve of other than
  three points, a button back to the simple curve, which asks first, drops the other points and keeps the fares at 0, 20 and 100 km;
- the high-speed, bus, BRT and boat size rows
  as the Money tab shows them (each only while one of its lines exists, but Medium's with any ferry line)
  followed by Transfer fare and Fare per stop. Where the panel is wide enough and a ferry line exists,
  the boat sizes are in a second column on the right. Fare per stop starts at zero and accepts either sign,
  one price step of the displayed currency per click (US$0.01). A change can be undone like a curve edit.
- the estimate rows while a change is unsolved;
- the fare zones (below);
- fares by country or by city (a switch): the
  reference country, then every country with a built station by name, each row its multiple (the reference a plain
  1.00x), its base fare as charged and the anchor and undo buttons. By city, the rows are every city with a built station by name, each
  its multiple, base fare and undo (no reference row, no anchor).

**Steps in the rows** (the panel's only; the Money tab's three rows stay rates): a stretch of
0.5 km or less that is not the last reads as a step, one row
with the fare's jump there and no rate (stepped by the base fare's step, typed, never below
$0; a change keeps the step's width and moves every later point's fare by the same amount); the stretch after it
reads from the step's distance. The step's distance is its row's typed box
(plain at 0 km), which moves the whole step, its width and every rate kept; the stretch before a step shows its end
as plain text, since it is the same number.

**Add point**: pressed, the next click
on the graph adds a point there (the dock's graph never adds), and the button lets go; Esc lets go first, a second
Esc closes. While armed the points take no clicks, the curve with the new point is drawn dashed over the faded one
with a hollow dot where it would go, and the plot's hover says so over its distance and
fare. The point's distance snaps as a drag's; within 8 graph units of a point sideways it goes 0.1 km after it when
the pointer is above that point's fare and 0.1 km before it when below, so a click over a point makes a step. Its
fare snaps as a drag's, is taken as a neighbour's within one snap step, and is held between its neighbours' fares;
where nothing fits (before the base, between two points 0.1 km apart) the click does nothing. Each add and remove is
one fare edit (one recalculation, Ctrl+Z, which the panel passes on). The drag estimate averages each line's fare
change over trips 0.4 to 1.6 times its mean length (`fareEstimate.ts`), so moving a step shows gradually.

**Fare zones** (`FareAreas` in `AdvancedFares.tsx`; the rule in track-and-service.md "Fares and the ledgers"):
above the countries, a heading with a hover on the charging rule, then each fare area:

- its name in a box that reads
  as plain text until hovered (typed over, Enter or leaving it renames; no recalculation);
- a brush that closes the panel and starts the Fare zones tool on that area;
- a checkbox, ticked while the area is on (off, trips pay by distance as if the area did not exist, its paint, name and prices kept and
  its price rows dimmed; `FareArea.off` in the header's `fares.zones`, sent as a `fareZones` edit like removal, so not undone;
  `demandFares()` leaves an off area out);
- a bin, which asks first (its stations leave it, not undone, as the
  removal isn't);
- one row per zone count, as many as the area's
  highest zone painted and at least three, each its price as charged in the panel's country (a hover on each: what rides it is for; the
  stored price times that country's rate multiple, `countryFareScales`, as demand charges it; never below the base fare) in a stepper by
  the base fare's step, typed on a click. A price
  change keeps prices from falling: the later ones rise to it, the earlier ones come down to it.

Last, a button for a new fare area,
which makes one named after the city in view, or the one holding most of the player's stations when none is in view, with a
number when an area has that name already (names never repeat, so an area made twice by mistake shows), its prices the curve's
fares at 5, 10, 15 km and so on, and starts the tool on it. A game with no fare area shows only the heading and
that button; nothing else in the game changes.

**The Fare zones tool** [`map/fareZoneTool.ts`, `game/fareZonePaint.ts`, `ui/FareZoneParts.tsx`], tool id `fares`
(no Build tab button; started from the panel):

- **Its bar** at the map's top centre, as the station tool's, has the area
  (a picker once there are two), a stepper of the zone a click gives, 1 to 12 on its colour or
  none (which takes stations of that area out of it, leaving other areas' stations alone), the click mode's descriptor and a hint.
- **Zones by distance**, a second row's toggle: while on it shows the ring width in a stepper
  (0.5 to 30 km or mi, 5 km or 3 mi at first, kept for the session, not an edit); a left drag then pans the map, the station under the
  pointer previews its rings (each
  ring filled faintly in its zone's colour, dashed lines between), and a click on a station gives every station or
  complex whose middle is under 12 rings from that complex's middle (ground distance) zone floor(d / width) + 1 in the
  picked area, one `stationFares` edit (one Ctrl+Z), turning the toggle off; stations past ring 12 stay as they are,
  and complexes in another area ask as a loop does. Esc turns it off.
- **Painting**: a click on a station
  (within 14 px, from zoom 9 where stations are drawn) gives it and its whole complex the zone; a left drag draws a loop (kept in map
  coordinates, so zooming or panning mid-drag leaves it on the ground), dashed and shaded in the
  zone's colour, ringing the stations it would change (with none, only those of the picked area), and on release every station inside
  (and their complexes) takes it. Each click or loop is one
  `stationFares` edit (one recalculation of trips, one Ctrl+Z), and none when no station would change. The right or middle button drags
  the map; on touch one finger draws the loop, a tap paints, two
  fingers pan and zoom (MapLibre's touch pan held to two fingers while the tool is on). Esc drops a loop being drawn,
  then leaves the tool.
- **A station is in one fare area at most**: when a click or loop takes in a complex shown in another area, the
  game asks first; Move stations moves them into this area, Cancel (or Esc) paints only the others. Linking stations (the passage) asks
  the same when their complexes are in different areas: Move stations puts both in the first station's area, Cancel makes no link; with
  an area on one side only the other joins it, no question (the link and the move are two Ctrl+Z steps; a link has none of its own).
- **On the map** while the tool is on, the ground near each painted station is tinted in its zone's colour (one
  colour per zone number, `FARE_ZONE_COLOURS`), under the network: each painted complex (or lone station) owns its
  cell, the ground nearer it than any other painted one (every area's in one diagram, so cells never overlap) within
  650 m (at least 7 px on screen), with a stronger band inside each zone's edge (the
  cell's arcs, and sides facing another zone or area; none between cells of one zone). A complex takes the zone of its
  first painted station, as the station panel and demand do. Every painted complex or lone station has a disc with its
  zone number beside it, above left first, else the first of seven other spots clear of the station names and the
  numbers already drawn; where none is clear (stations crowded far out) it is left out. Off the tool nothing is drawn.
- **The station panel** has a Fare zone row (a stepper, the same values) while the fares have an area: a station's own,
  or in the complex view the complex's, stepping every station of the complex at once in its area (or the tool's when
  it has none), the area's name in the label's hover when there are two or more.

## Cities tab

[T-550, T-749, `ui/Cities.tsx`] Whatever the Lines toggle says: a list of every region (the toggle's regions) with a built stop of any kind, one row each, under a first
row "All cities" that sums them [T-2389], a faint divider after it [T-857, T-1110, T-1865] (its split bar weighs every region's trips, its rides, profit and points are the sums; hovers as a
row's, "in all cities"; the top bar's World (zoomed far out, `game/worldTotals.ts`) counts active cities only, this row every city listed; it is not sorted; a click opens the
all cities view ([ui-inspectors.md](ui-inspectors.md#the-all-cities-view)) and tints the row, a double click also zooms out to every built station as that view's go-to does [T-2395]). Each row: its name
(hover: its station count), its mode split bar as the top bar draws it (the same colours and the
same hover), its train trips per day and its profit a day (the column is headed Profit), fares less running trains and upkeep (yesterday's, today so far
until the game has a first full day; hover: fares, running trains and upkeep, then new trains and
construction, left out of the figure, when there were any; losses red), and its points, its forecast
weekday's, changing when a solve answers with a whole final (the last final stays shown through an edit's solve), and a dash (hover "calculating trips…") from a load until its first final [T-3465, T-3644], to three significant digits ("512k", "4.56M", "103M"; `pointsShort`) [T-831] (hover: the exact figure "on a weekday", and the rule) [T-684, T-694]. A star after the name marks a region
whose transit share has reached 10% (hover: when it was earned, "Monday, day 71, at 14:08" in the
region's local time) [T-685]. The top bar's city name has the same points in its hover. A narrow
list keeps about six characters of each name (60 px): below that the star goes first, then the
profit column, then (beside the city view on a phone) the points and the bar (container queries on
`.cities-box`) [T-693, T-1438]. Sorted by rides, largest first; a click on a header sorts by that
column (name, transit share, rides, profit, points) as in the Lines tab. Active cities always come first, with each
group sorted by the chosen column. Cities and countries show rows in the same batches as Lines, with totals over
the whole list. A click on a row opens the
city view ([ui-inspectors.md](ui-inspectors.md#the-city-view)) and a double click moves the camera
to the region as search does, as the Stations tab's rows do [T-1438]; the selected city's row is
tinted, or with no city selected the viewed region's. On a phone the inspector stands beside the
tab, as beside Lines and Stations. With no built station the tab reads "No stations yet." Above the
list (and above "No stations yet."), at the right, the medal and the count of achievement steps earned,
"11/27" (hover "Achievements"), opens the achievements view in the inspector and is lit while it is open
([Achievements](#achievements)), including in a sandbox. Before it, when accounts are on (a sandbox
too), a trophy (hover "Leaderboards") opens the leaderboards ([Account and leaderboards](#account-and-leaderboards)) [T-2179].

**Countries** [T-4631]: a flag beside the network diagram button at the top left (hover "Show countries"), lit while
on and off at each load as Show stations separately is, lists countries in place of cities: the same columns, headers
and narrow-dock rules, a first row "All countries" with the All cities sums (a click opens the all cities view), then
one row per country with a built stop, its figures summed over its built cities the All cities way, so the rows add up
to the first row (`placesTotals`, `builtCountries` in `game/worldTotals.ts`; a city with no country is left out).
Hovers as a city row's with the country's name. A click opens the country view
([ui-inspectors.md](ui-inspectors.md#the-country-view)), a double click also moves the camera to its built stations.

**Inactive cities** [T-7505, `game/pickCities.ts`, `map/cityPicks.ts`, `ui/CitiesBar.tsx`; what one is:
[track-and-service.md](track-and-service.md) 6.5]: a crossed skyline beside the flag (hover "Deactivate cities for
performance") starts the tool `cities`. It is disabled with no built city. Each city with a built stop or
built track is one bubble with its name, the map fits them all, and they are all one size, in place of every trip bubble and region button whatever the demand
settings and zoom: filled with the theme colour and outlined in white while active, hollow and grey once picked. A name with no clear room shows on hover, or after zooming in. A click or tap on a bubble switches it. The
bubbles are page elements, so the player's bubble size and opacity leave them alone.
The dashed box at the top right of the bar switches dragging from panning to drawing a box. Shift-drag draws one either way.
On release, every visible bubble centred inside the box becomes inactive, or active if all inside were already inactive.
An empty box changes nothing. Esc drops a box in progress before leaving the tool.
The bar says how many cities and lines will be inactive (a line that only runs through a picked city too), which of those
lines also stop in active cities
(five bullets, then "+4 more") and which active cities will have no running line left. "Deactivate all" turns to
"Activate all" once every city is picked. "Save and reload" works once the pick differs from the cities inactive now, and
is the only thing that applies it (`reloadIntoGame({ inactive })`); Cancel, Esc, the cross or another tool drops the pick.
In a shared network being looked at, that save makes the network the player's own, as its Save button does; if it fails,
the player is told why, nothing is saved and no city goes inactive [T-7740]. The button is off while the save is under way.
On a phone the dock folds away meanwhile. Where the screen can't hold the cities and none would show, the map goes to the
one with the most stations.
An inactive city keeps its row in the list, greyed, with "Inactive" in place of its split bar, and its city view says
"Inactive" in place of its trips.

## Achievements

In [ui-windows.md](ui-windows.md#achievements).

## Saved games

In [ui-windows.md](ui-windows.md#saved-games): the panel and its cards, Card actions (Other versions, A damaged game), the new game sheet.

## Account and leaderboards

In [ui-windows.md](ui-windows.md#account-and-leaderboards).

## Community

In [ui-windows.md](ui-windows.md#community): View, A light view, What goes up with the tick.

## Schedule panel

In [ui-windows.md](ui-windows.md#schedule-panel): Periods, Offset, Departures, Timetable, Related lines, Moving a train, A group's.

## Line crowding and upgrades panel

In [ui-windows.md](ui-windows.md#line-crowding-and-upgrades-panel).

## Start menu

In [ui-windows.md](ui-windows.md#start-menu): the foot, the update row, Delete and Load from file.

## Loading

[`game/loading.ts`, `game/loadBar.ts`, `ui/LoadingScreen.tsx`]

- Nothing is blocked: the map, inspectors and building work as soon as the network is drawn.
- **A loaded game** (the page opening, a file, a slot, a new game) holds only the clock until the zone in view has its figures:
  its fresh solve's second crowding round (`HOLD_ROUND`), or that of the zone's own cluster, solved ahead of the rest; a new
  game until its viewed zone's figures, opened bare, arrive. **A game whose last final result is kept for its very network**
  (the same network and packs; after an update or a country run, the kept result stands in) holds the clock only until that
  network is in, the result shown and the zone in view with figures: its figures are that network's final (a stand-in's the kept
  ones, replaced at the fresh final), so the game plays on them while the workers solve the same network again. The status tag
  then says "Calculating trips…" until every city has its fresh final (the tag's own rule in
  "Status and busy tags"); the clock is not capped for it. Zones still solving then show their own loading bar and grey ("A zone
  still loading is grey" in [ui-demand-views.md](ui-demand-views.md)) until their final lands. The time is greyed, the play and
  speed buttons are dimmed, and their hovers say "The clock starts when demand has loaded". Meanwhile a card in the middle of
  the map names the stage in hand over a filling bar: "Loading network" (while waiting for the network), "Loading
  city data" (while packs download and open, even before the network arrives) and "Calculating trips" (the solve to the round
  the clock waits for), naming no cities and counting nothing (the packs open in one batch per worker, so no count could move).
  **Opening a v0.4 save** shows "Converting save from v0.4" in place of "Loading network" while the track model converts it: the bar
  follows the sim's counted steps (`progress::step_of`, one per unit: "N/M stations", then "N/M lines" under the bar), each
  count its own bar from empty, and the time left is the pace so far (none before the first unit is done, and it may go up when
  the lines start). The network's arrival ends it; the normal card then starts from an empty bar. A save with nothing to convert
  never shows it. The map card shows the percentage under the bar on the left (the count instead during conversion)
  and in the bar's hover ("42% loaded"). Until the main menu opens or a game starts loading, the page shows only
  the menu logo, "is loading..." under it as plain text, on the saved theme's background, light or dark. Startup
  errors take the line's place. While loading, the window's height sets the logo's
  position, near the middle. With a saved game to list, logo and box move up to 16 px from the top over 0.3 s once
  the menu knows of one, and stay there on every sheet, even after the last save is deleted; with none they stay where
  they are. The saves list or sheet scrolls
  between the logo and the footer. On short screens the whole menu can scroll too, with the footer below the sheet.
  The card has no Cancel (a reload does the same). While
  loading the game and city data it takes no input but the bar's hover (a press elsewhere pans the map beneath). Once the map
  and network are in and only trips are left to calculate (`STAGE_TEXT.demand`), a drag moves the card anywhere inside the
  window (not remembered between loads) and an x closes it. The top status tag then shows the whole wait
  so the player can build while the clock stays held. The map around the card is
  in view and in use the whole time, so what it draws may not wait for the card to go (Anita 12-26). The card goes when the
  clock starts; a failure still shows the failure screen whether the card was closed or not. **Motion while loading** [Anita;
  `ui/bunnyTrain.ts`]: on top of the card a drawn bunny rides a toy train in the theme's accent (each moving part a box of its own
  moved by a CSS transform, so its motion never repaints the page, and the browser keeps it moving while the page is busy; the
  card alone has it; a game the address names paints its card before the rest of the page is set up, `main.ts`); a small grey
  ring turning (`.spin`, `Spinner`) stands for shorter waits (the saves being read, a file or save opening, a bubble's "Trip
  purposes"); each line's crowding dot per demand level in the line panel is pale until the line has figures (while no final
  result is shown or a solve is updating it; not after a failure or over dead space); a line whose shown result has no riders
  for it as its stops are now (just given trains, its stops just changed) has the pale dot, never a coloured one, until one that
  does lands, since its trains run empty in the boarding account till then (`lineFiguresIn` in `game/demand.ts`). The figures
  behind the card are the solve's estimates, or a cached result found before the game's network is in.
- **Another game replaces this one by reloading the page into it**: Open, Open a file, Open as a copy and New game in the saves
  panel save the game in hand, let go of its slot, then reload with `?slot=<key>` or `?load=file|restore&p=<id>` (a file, a
  backup or a new game's spec waits in browser storage, under that id, for the reloaded page's clock worker). New game reloads
  to the start menu (`?next=new`), which starts it as its own New game does, so a start that fails ends on the menu; a new game
  whose spec is missing from storage still starts, never the game left. Leaving never waits on a download: a game still opening
  is let go as it is in storage, and an edit waiting for its ground is left out of the save. Demand's workers never give memory
  back while they live, so this is the one way the last game's memory goes. The switch leaves the address bar, so reloading from
  there opens the start menu.
- A city opened later (a pan, construction) shows its estimate at once and the crowding rounds refine it with the clock running;
  the status says "Calculating trips…" through the last city's final.
- **After an edit** nothing changes until a final round: split, riders, bubbles and the boarding account keep the last finished
  forecast, the split faded and the status "Calculating trips…" (Status, above), then each changes in one
  step: the zones the local solve covers when it lands, their bubbles with them, everything at the whole solve's final
  (docs/demand-runtime.md). Queries asked meanwhile (a station's riders, a bubble selection, a trip) wait for that round. A line
  new or changed by the edit has no figures to keep, so it takes the free-flow estimate's riders as soon as that lands, as do
  stations only such lines serve; until a running line has any figures its trains are striped ([ui-map.md](ui-map.md)) and the
  train panel says "Calculating".
- **A city loading later** (a pan, construction reaching it) holds nothing and has no card. Outside a calculation the
  status says "Loading data" with a thin bar after it. Its hover names the cities and step
  ("Loading Boston, 37%. Loading city data"). In a narrow bar the thin
  bar goes first, then the text ends in an ellipsis. It ends once the cities' packs are open, except a city with no figures on
  the map yet, which waits for the solve that gives it some; a city with figures (from a look at it: zones open bare first) is
  then in the calculation the status shows as calculating trips. The load holds only the cities wanted now: one the view has
  left drops out of it and closes on its own timer. A zone's own bar says "Loading city data" only until its packs are open,
  then "Calculating trips".
- **Terrain on its way** [notes/T-2613.md]: the status says "Downloading terrain…" after 1.5 s, or after 11.5 s while
  calculating trips (the clock worker's terrain classes, water masks or world water, or the hill shading's tiles while
  Terrain is on). A failed download for the clock worker says "Terrain could not load", hover
  "Check your internet connection. Click to try again, or wait up to 30 s." (it is: 2 s after the
  failure, doubling to 30 s, while the view or the blueprint still needs it). A click on the failed tag tries at once and starts
  the wait over at 2 s. Both show also after demand stopped, and with the loading card up. Construct waits for the ground under
  the blueprint and is refused while it could not load (track-and-service.md 6.4).
- **Bubbles on their way**: with Homes, Destinations or Total on, a zone in view that has its figures but whose own bubbles are
  not drawn yet has the status "Loading data…" outside a calculation. An ask that ends with no bubbles is
  made again after 1 s, doubling to 8 s, until they come, so the bubbles of a zone in view always arrive. For colours on
  returning to a zone, see [The first drawing](demand-runtime.md#the-first-drawing).
- **Why a wait is slow**: the tag's hover adds "Internet connection seems slow" while a city-data download has been open over 10
  s, or terrain has been downloading for 11.5 s, and "Calculating trips again after freeing memory" while the workers
  restarted (or cut) to give back memory solve the game again, which every question waits for.
- **A click that waits**: a bubble selection whose far end has not come, a trip the explorer is working out, or a city picked in
  the overview that is loading or has no trips to other places yet, leaves "Calculating trips…" in place. Outside that wait
  it shows "Loading Boston…" while the city's packs load or "Loading data…" otherwise, after the cases above. The hover
  counts down the zone's time left each second or says "No progress for 1 min" after 90 s with nothing arriving
  ([ui-demand-views.md](ui-demand-views.md)).
- A game whose view is over dead space and whose stations reach no zone loads nothing: no card, no status, the clock not held,
  the split "–"; a change to its stations or lines is still solved, with no pack, so its lines get their figures (nobody
  aboard).

### Time left and bars

- **Every wait's time left is worked out fresh from what has been measured** [Anita 12-11; `tickWait` in
  `game/loadBarCore.ts`]: the loading card's, the whole solve still running after it (and a kept result's network solved again),
  each zone loading on the map, and the status tag's. Progress ticks every 0.1 s. A finished or resting piece can take
  up to half a second to count in the estimate, and other changes count on the next tick. A wait keeps when it began and
  its bar's place. The bar's fraction
  is the time gone over the time gone plus the time left, and the time left may go up. Where the time left comes from:
  - A whole solve's, from before it is sent to its end, is one rule [`game/loadLeft.ts`]: for each pass (crowding round) still
    to run, the busiest worker's unfinished pieces plus 0.5 s. A piece is one city's commutes, one city's everyday trips or one
    connected group's trips between cities, in one of the five periods. It counts at its guessed size times this load's speed,
    and once run at the time it last took, each later pass a share of the first's (0.77, 0.57, 0.46). The guess goes by a city's
    stations, the line stops in its riders' reach and the trips its stations serve; a group's by its stations and line stops.
    The speed starts at this browser's last long load's against its guesses (1 with none, kept within 0.5-5) and moves with
    every piece of the first pass that ends. A piece whose crowding has settled takes no time in the passes after (the workers
    say which: `rests`). The time may rise now and then.
  - The card: that, to the round the card goes at (to the first estimate for a load that is not a game's), of the cluster solved
    ahead alone when its zones end the card. Until a game load's first piece ends, also what is left of opening it: 2 s, 0.32 s
    a city and 6 s per 1,000 line stops from the save's stations being read, never under what the downloads need at their rate.
    Before the save's stations are read, Loading 0% and no time. A load that is not a game's, or a game's with packs still to
    open after its first piece, has its packs' time in place of the opening (each city pack 450 ms plus 220 ms per MB, market
    packs 20 ms per MB and 1.5 s for their composition, downloads at their rate).
  - The whole solve still running after the card: the same rule, to its last round.
  - A zone loading on the map outside the card: its packs still to download and open, plus, when the solves must cover it, the
    running whole solve's time left when that solve covers it, an edit's estimate when it covers
    the zone, otherwise a whole solve's.
  - The trips tag [`game/tripsWait.ts`] updates at most four times a second, including during an edit alone. It counts
    the running calculation and any city data still needed. A load or a newly reached city uses the whole solve's
    rounds. Changes waiting for its final or an edit's final share one recalculation. A change that restarts the
    calculation or can go at the quick local result adds no extra wait. A pack opening or changing detail counts
    as soon as the running calculation no longer covers what is needed, even on the same network.
  - A queued recalculation or an edit without worker estimates uses the last edit's duration adjusted for the number
    of workers, or the expected gap between
    stages and time to show the figures before the first edit has been timed. As soon as the workers have estimates,
    use the slowest worker's time for its remaining units plus the gap and the time to show the figures.
  - This slot's last full load in this browser
    (by slot, the last 12, a new game's under "new") is remembered for Settings' "Loads in about" alone.
- **Every bar passes half only on a measured time left** [Anita 11-25, her 12-11; `barPlace` in `game/loadBarCore.ts`]: the
  card's, the status tag's and the zones' on the map. A guess (a whole solve's before its first pass, the last such wait, packs
  still opening) fills the bar in step with its fraction to half at most, and goes no further until the work is done or
  measured. Measured is a whole solve's time left once its first pass has landed, the card's packs all open; an edit's by its
  workers' time left (`editLeftOf`) while it bounds itself: every unit still to run timed at this solve's own pace (a unit of
  its stage has ended on that worker; the time between units, which no unit counts, at the mean each worker has measured in the
  stage so far) and none in hand past its time at that pace; and counted downloads (terrain). A measured share runs the bar from
  where it stands to the top in step with it. Where the measure lapses (a unit over its time) the bar holds.
  When a measured share falls because an estimate grows, the bar keeps its place and
  spreads the remaining work over the rest of the bar. A player's edit adding work can move the bar back once
  at the next known estimate. A pack arriving late adds time without moving the bar back, even at 99%.
  The trips bar continues through the level check held for an edit, any city it reopens and another calculation
  of the same network. The loading card still ends at its own result.
  The card's bar fills only when its result appears, a kept result included. The card then stays 0.4 s with the
  bar full and no time left before it goes. The pick and the game it opens are one wait. A game loaded in place while the last
  one's bar is still up (a check's direct load; the player's loads reload the page) starts the bar over from empty.
- **Under the bar, the share done and the time left**: "42%" at its left, "About 2 min left" at its right, the time left of the
  moment (above). It counts down with the clock, and goes up a little when a pass runs slower than the last. Under 5 s "A few
  seconds left", under 55 s "About 40 s left" in tens of seconds, under 90 s "About 1 min left", then whole minutes. Until the
  game is in, "No progress for 20 s" takes its place while nothing moves (docs/architecture.md "Loading, panics and memory").

### When it fails

- **A game too big for the device is refused** [`game/memoryCheck.ts`]: before a saved game opens (the start menu, Open, Open a
  file, Open as a copy), the zones its stations are in (a file, which has no slot: the save's opened zones) give each solving
  worker's memory for the zones it holds, and the whole game's, 1.8 GB plus 5 MB a zone plus the workers'. A worker over 3.5 GB
  (a browser worker cannot pass 4) is refused: the start menu shows the reason over the saved games, and in a game a notice says
  it. On a device reporting under 8 GB, a game over three quarters of it gets a warning the player can load past. Once the
  network is in, the zones it reaches (a station within 4.5 km) are judged again, and a worker over 3.5 GB stops the load with
  the same reason and Play without demand; a save's opened zones also keep every zone track crosses or a station once reached,
  which no worker holds.
- If demand cannot load, a screen says so and offers Try again (a reload into the game that was loading: a shared network, file
  or backup still opening opens again, never the game left for it; once a game is open, its slot, or for a shared network viewed
  in no slot, that network again), Submit feedback (the feedback form, whose report carries the failure's text) and Play without
  demand, and takes every key until one is pressed (the feedback form's typing excepted). If the game itself never started (the
  clock worker failed to start, or the page's setup threw before its end), it has Try again and Submit feedback alone. A saved
  game that browser storage cannot read (four tries over about two seconds) ends on the start menu as any game that failed to
  open ("Saved games"), and never opens as the Original game or a new one in its place. Unless Try again would open the start
  menu itself, a Back to start button sits beside it (it opens the address without its game switches, so the start menu). The
  small muted line under the sentence (`.load-why`) is the slot for the failure's reason text. The screen gives no reason, only
  "Ran out of memory." and what to do on this device when the failure was a failed allocation (`isMemoryFailure`,
  `game/loadText.ts`), "There's a new version of the game." when the server no longer has this tab's files, else "Failed to load
  :( Try reloading the page."; the cause goes to the console. The same sentences come back for a game or a real network the
  clock worker could not load, and as the hover of the status tag's "Demand could not load".
- A page that finds the flag set in sessionStorage at its start (set when a game starts loading, kept through play once in a
  slot, and cleared when the page leaves on purpose) was reloaded by the browser after a tab death, as iOS does on running out
  of memory (desktop Chrome's tab dies so too, and is reloaded by the player), one of the stops of the "A game that stops"
  bullet below.
- A browser with no WebGL2 at all (no `WebGL2RenderingContext`; MapLibre cannot start; `webgl2State`, `map/webgl2.ts`, asked at
  the top of main.ts) gets its own screen before anything else starts: one sentence saying to turn on hardware acceleration or
  update the browser, and no button, since a retry or a way on cannot help. A browser that has WebGL2 but refuses the page a
  context gets the same screen with another sentence: the map's graphics stopped working, reload from the browser's menu,
  failing that close every browser window and open the browser again, and also try enabling hardware acceleration. Chrome blocks
  a site's graphics after two losses within 2 minutes; a reload the player starts lifts that and one the page starts doesn't, so
  the screen has no Reload button. The browser's creation-error message goes to the console and the failure's reason. The same
  screen covers a game mid-play when a lost context has not come back after the graphics notice's 6 s and a fresh probe context
  is refused too; the game is paused and its autosave asked for, and the screen goes if the context comes back after all. A
  probe that works keeps the graphics notice, whose Reload will then work. The screen is a modal above the start menu and
  any open windows, which stay under it with their typed text; Submit feedback raises the feedback form above it.
- The failure counts say where the graphics went (start, menu, calculating: before a game's first final figures, recalculating:
  trips calculated again after them, or game) and the step the game was on ("A game that stops", below), one line a page. The
  next feedback report, from any later page too, carries one line on the last loss: when, workers, memory, the ratio drawn at,
  tool, open windows, graphics card, and how long before it the network last changed and lines were last laid out whole; no game
  name, place or id.
- A browser with no WASM SIMD (Safari before 16.4; `hasWasmSimd`, `map/wasmSimd.ts`, asked right after WebGL2) gets the same
  screen with its own sentence: no WebAssembly SIMD, worded "missing a feature the game needs", update the browser (Safari 16.4
  or later), Edge, Chrome or Firefox may work better.
- **A game that stops**: each time a game stops unexpectedly, it opens one step lighter and says so, and stays that way until
  the player changes it. Step 1: a lower quality map (the map, its layers and the schematic at pixel ratio 1 at most, the
  network without antialiasing) and half the solving workers the game ran, never more than Auto gives; on one worker the map
  alone. Step 2: no intercity trips either. Step 3: no trips, as a light view saved to a slot opens ("A light view",
  [Community](#community)). A game already without intercity trips goes from 1 to 3, so a phone with its own defaults has two
  steps. A stop is a tab that vanished while loading or playing, the map lost and not back after 6 s (or a visible page left
  before them), or the last solving worker out of memory, loading or in play; a load that runs out in the page's sight is saved
  and opened again at once. One page counts one stop. Past step 3 the page shows the memory sentence with Try again. No stop: a
  tab closed or a map lost in the background, a map that comes back in time, graphics lost
  while the page starts (it reloads by itself), workers halved while the game goes on (that page
  only), the track model running out of memory, a duplicated tab (another tab holds the save's lock). A game in no slot has no
  steps. The step is kept with the slot in this browser (`game/lighter.ts`), through good sessions and new versions, and each
  save has its own. A notice under the top bar says it at every opening ("This game stopped unexpectedly, so it now loads with
  ..."), with Reload with my settings, which saves and reloads the game with nothing lowered.
  Step 3 has Calculate trips, which goes back one step. Save and reload under the intercity box ticked, or
  under more cores than the step gives, clears it too. A save on a step picked in the start menu reloads the page, which is
  set up for the player's own settings.
- A card that sees nothing move (no demand worker message other than a query's answer, no pack bytes, no game or network from
  the clock worker) for 3 minutes, or 10 with a bar up, gives way to that screen; a hidden or frozen page counts no quiet.
- If demand stops later (a worker out of memory on a very big network, or an error), the clock is paused once (the player may
  run it again) and a notice with a red border sits at the top centre of the map: "Demand stopped, so the game is paused. Reload
  the page to start it again." ("Demand ran out of memory" for memory), with a Reload page button that writes the autosave and
  waits for it (at most 10 s) before reloading. An error's text is the small line under it (its hover the whole text). The
  status tag's demand news goes, the figures shown stay.
- If the figures stop updating without a failure (a download the network dropped, a worker that never answers), the same kind of
  notice sits there once the game is up: "The game's figures stopped updating. Reload the page to start them again. Your last
  autosave from 24s ago is kept." (the age counts up while it shows; with nothing saved yet the last sentence is dropped) with a
  Save and reload button (it asks for the autosave, at most 10 s, then reloads). It shows when an edit or read has waited for
  the clock worker with none answered and no edit's work moving, or a network for the demand pool with no download or worker
  step, for 3 minutes of visible time (`game/figuresStopped.ts`; time in a hidden tab does not count); it goes when the wait
  ends. Not shown while the demand-stopped or new-version notice is.
  `window.tw.figures` (`?debug=1`) has the longest quiets seen.
- A file of the page that doesn't arrive during play (`game/staleBuild.ts`) shows "There's a new version of the game." with
  Save and reload only when the server really has another version. Otherwise it is a failed connection
  (`ui/NewVersion.tsx`; also after 10 s with no answer): "Part of the game didn't download. The connection to anita.garden
  failed. You can keep playing.", with a close button and no reload.
  It stays until closed.
