[Back to the spec](../SPEC.md) · Interface: [panels](ui-panels.md) · [windows](ui-windows.md) · **inspectors** · [trip explorer](ui-trip-explorer.md) ·
[the network on the map](ui-map.md) · [demand views](ui-demand-views.md) · [building](ui-building.md)

# 8. Interface: the Lines and Stations tabs and the inspectors

The inspector, under the dock's tabs, shows whatever is selected: a line, a station complex (or
one station), a stretch of track, a junction, a train, bubbles, a city or zone, or a trip. Nothing
selected leaves it blank, with no text. An empty click on the map or Escape clears the selection.
Picking a build tool (track, station, delete, blueprint, a new bus or ferry line) closes a line, station, track,
junction or train view; editing the open thing (Edit stops, Edit route, a station's building tool) and the Select tool
keep it. The title row (the bullet or glyph, the name and its buttons) is pinned to the top of the panel's scroll area.
**Buttons come first** (Anita: never put stuff at the bottom after an arbitrarily long list): every inspector's buttons
sit in one row (`Actions` in `ui/widgets.tsx`) right under its header, above all rows and lists.

One component per kind in `ui/inspector/`. The track and junction inspectors are in [ui-building.md](ui-building.md) and
[track-and-service.md](track-and-service.md) 6.2; a bubble selection's in [ui-demand-views.md](ui-demand-views.md).

## The city view

[`ui/inspector/CityInspector.tsx` with `CityDetails.tsx`] A city or zone picked by its inter-city bubble zoomed out, or by
a click on its row in the Cities tab (a double click there moves the camera, as in the Stations tab). A pair of cities
under 10 trips a day (`MIN_PAIR_TRIPS`, `map/intercityView.ts`) has no bubble or line and no row in Top destinations.

- **Home and go to**, at the title's right. The home icon (a house, `HomeButton.tsx`) makes the zone the game's home,
  where the camera starts whenever the game is opened ([ui-panels.md](ui-panels.md#start-menu)); it is filled while the
  zone is home, and a click on it then clears the home. One home per game, kept in the save (`home`).
- **Rows**: **Transit share** (the zone's, as the top bar gives it, with the top bar's split hover,
  [ui-panels.md](ui-panels.md#the-top-bar)), and for a zone with a built stop **Stations** (built ones, the Cities
  tab's count), **Lines** (lines with a built stop in the zone, a street bus stop and a stop on the way back included),
  **Transit trips** (the Cities tab's Trips figure for the day
  shown), **Points** (the forecast weekday's, hover as the Cities tab's), **Profit** (per day, the Cities tab's figure and
  hover, losses red) and **Goals reached** (each goal reached, a small star before the star's, hover when it was reached;
  "None" before the first).
- **Trips within** the city, with the goal ticks over its mode bar (a grey Not traveling part where some trips have no
  way), and **To other places** (transit, car, and planes in orange) ([ui-demand-views.md](ui-demand-views.md)).
- **By trip length** (`TripGraph.tsx`), for a zone with its own split: both rows' trips together by straight-line
  length, on a log axis from 0.125 km to the farthest trips (at least 100 km). Each mode is stacked as trips a day per
  decade of length, so a colour's area is its trips: transit at the bottom, then walking, driving, Not traveling, planes.
  The zone's own trips go by the demand kernel's bins (`trip_lengths_day`, notes/T-2365.md), its trips to other places by
  the distance between the two places' first zones' centres; the trips of 1,000 km and more are drawn together over 1,000
  to 2,000 km. Each bin's trips are spread evenly over its width on the axis and blurred by a normal curve of 0.05
  decades, reflected at the axis's ends, so the curves are smooth and keep every trip. Under the plot is a strip of each
  length's mode shares. Hover shades the length band under the pointer and gives its trips by mode. A switch in the
  heading, **Mode** or **Purpose**, stacks the same trips by purpose instead, in the purpose colours and the filter's
  order (Work at the bottom; Holidays and Long trips, being the trips to other places, on top, the commutes to other
  places among the Long trips; University with School); its hover lists each purpose that shows as 0.1% or more. The
  choice stays from one zone to the next until the game closes.
- **Top destinations**: the top three.
- **By purpose**, for a zone with a built stop: the purpose bar of the inspectors over the boardings at the zone's
  stops on every line. Then **Top lines**, the five of the zone's Lines with most boardings at its stops today, and **Top
  stations**, the five complexes (or lone stations) in the zone with most boardings today, by the complex's name, left
  out where the zone has no built station. A click on a line or station row opens its view.
- **While it loads**: while the zone still loads (its bar on the map), or the figures shown have no market yet while a
  market pack is on its way (a city selection opens its zone's; any market's rows hold every place's trips, so its own
  pack is not waited for), To other places and the destinations wait, "Calculating trips" in their place. Its Trips
  within and its graph show as soon as it has figures of its own (a round of its cluster during a load), "Calculating
  trips" alone before that.

## The all cities view

[`ui/inspector/AllCitiesView.tsx`] Opened by a click on the Cities tab's first row, All cities: that row's sums
(`allCitiesTotals` in `ui/Cities.tsx`) laid out as the city view's rows, totals only: **Transit share**, **Cities**,
**Stations**, **Lines** (counted as the city view's, over all the cities), **Transit trips**, **Points** and
**Profit**. The go-to icon brings every built station into view (all stations if none is built), as a home of all cities
opens. Home here means the game opens zoomed out on all cities.

## The country view

[`ui/inspector/CountryView.tsx`] Opened by a click on a country in the Cities tab's countries list, or on a country's
name in another country's border multipliers. The go-to icon frames its built stations. Rows as the all cities view's over
the country's built cities; then the purpose bar (the city view's, over the boardings at the country's stations and with
no heading; "Calculating trips" in its place while trips are calculated), Top lines and Top stations as the city view's.
Trips within, trips to other places, trip lengths, destinations and goals are left out. A country with no built stop
shows its title and border multipliers only.

**Border multipliers** (`game/borderMults.ts`): the countries touching it, by trips between the two, then the rest by
the gap between their coarse outlines (`game/countryNear.ts`, in a worker, once per country; a strait under about
10 km touches), ten rows and then a grey "Show more +", which lists every other country with zones, those with no
gap found by trips. A row: the country's name (a click opens its view); the trips a day between the two, both ways
on the day shown, long trips and commutes as the market rows hold them; and the long-trip factor (M165 in
[Between cities](demand-rules.md#between-cities)). Closed borders show their number too. It is shown as
fare multiples are, two significant figures under 0.1. In a normal game it can't be changed. In a sandbox the factor is a
stepper (`BORDER_STEPS`, 0 to 100, plus the pair's own); click the value to type a number from 0 to 100. Even an original
number above 100 can be restored with the back icon on a changed pair. A change is a setting, as a fare change is: one
Ctrl+Z (`game/fareUndo.ts`), saved with the game (`SaveHeader.borders`), and trips are calculated again in every network
(M165–M169); a change while they are calculated starts them again at once.

## The past 24 hours, shown as today

The line and station panels and the Lines and Stations tabs count the past 24 hours, not a whole-day forecast, so nothing
resets at midnight: riders, boardings, trains that left full, riders left behind. They follow the schedule as it is, so
they move at once when it changes. The player is told "today" (Anita: "24 h" was hard to keep consistent) in labels and
headings; the hovers say "in past 24h".

- **The profit is the exception** (the line panel's Profit row, the Lines tab's Money): the expected profit for today, a
  whole day of the line's local day now (fares at every hour of it on its own kind of day, minus a day's running cost and
  its upkeep share). It changes when the day turns, with the network or the riders worked out again, never with the hour,
  so it does not drift through a weekend as the past 24 hours would (notes/T-2475.md). It shows only once the line runs
  trains and a demand result has landed for it, an entry for the line or none once its edit is no longer pending
  (`profitKnown`, game/today.ts): before that the Lines tab's Money cell is blank, the line panel's Profit row reads
  "calculating..." (muted) when it has trains and is absent when it has none, and the line is left out of the group and
  Lines totals, so the upkeep alone is never shown as the line's loss.
- **The points** (Cities tab, top bar, leaderboard) are not these: they are the forecast weekday's. The map's demand
  views stay demand's whole-day picture.
- **How it is counted**: by the clock worker from the boarding account's departures (`TrackApi.past_day`: the rest of
  yesterday from the time of day now, on yesterday's kind of day, then today so far on today's; a stop's boardings in a
  stretch are the riders arrived by its last departure in it less those still waiting, less the same at the departure
  before it). Asked four times a wall second while a panel shows them and the clock runs (`game/today.ts`).
- While the boarding account works through new riders the last whole answer stands, and a running line it has no account for
  keeps its last counts while its riders are pending or demand has an entry for it, so a line's day never reads as today so
  far; a line left with no riders shows none. A line's fares after a stop edit, until its riders land, are its figures
  carried onto its stops (`incomeFor` in game/money.ts).

**Riders by purpose** [`ui/inspector/PurposeSplit.tsx`]: under a line's riders and a station's (or complex's) boardings in
the past 24 hours, a thin stacked bar in the purpose colours, in the purpose filter's order, with no key; hovering a
segment gives the purpose and its share. Purposes with none here have no segment. Under the purpose filter the purpose
drawn is ringed in the bar.

## Lines tab and the line inspector

### The Lines tab

- **The Lines tab** has New line above its list (actions go above lists of any length; new bus and ferry lines are started
  from the Build tab or U and O). Columns: Name, City (below), Riders (today), Money (the line's expected profit today,
  negatives red; its hover gives the fares, the running cost, the upkeep and, on a weekend or holiday, a line saying so),
  Fleet (the trains its level needs now), Type (each line's type icon; a group goes with the type most of its lines are)
  and Near. Money hides when the columns shown leave no room for it, and City hides beside Near in a narrow dock; on a
  phone held upright, columns drop from the bottom of the gear's list until the name keeps room for about 12 characters,
  and when Riders, Money and Fleet are all hidden for width, a non-running line's or group's status word moves under its name inside the 24 px row.
- **Sorting**: a click on a header sorts by that column (names A to Z, figures biggest first, Type and Near in their
  order), a second reverses it. Names sort naturally, ties by name. Lines default to by riders, most first. The sort is kept while the
  page is open and re-runs each game hour.
- **Clicks on a row**: a click selects the line; a double click fits the map to the line's stops (`ui/locate.ts`), as the
  line inspector's locate button does; a triple click on the name renames it.
- On a line's opening day ([ui-map.md](ui-map.md) "Opening day") its Riders cell reads 0 until its figure first shows,
  then counts up to it over 2.4 s; the hover always gives the real figure.
- **A line whose riders are being worked out** keeps a riders figure with a small label above it,
  "calculating trips…", for a line that has just started running (its blueprint constructed, or new), for one
  already running whose stops, service or times changed (a train count, say, or track moved under it), and for any
  running line with trains that has no entry in the figures shown while a calculation is under way or held (a game
  reopened with kept figures from before the line was built, or before a load's first figures land). The figure is the last
  there is (`pendingRiders` in game/today.ts): its count now; else its last count while the line exists (a line stopped and
  built again; a game load forgets them); else the riders a day demand has for it. With none, for a line that never had
  riders, the label stands alone.
  - A line already running keeps its last settled riders, fares and profit while it is pending, and the clock pays it its
    last settled fare income and points, until its new riders land (`settled` in game/today.ts, `pay` in
    workers/clockWorked.ts): a half-done answer never shows or books a dip or a jump. A new line has nothing settled: it
    shows and is paid the fares of the riders it shows at each stage.
  - A group's row takes the label of its lines, and adds up the figures its rows show. The line inspector's counts block
    shows the same figure with its other figures, the label at the right of its heading and the purpose split hidden.
  - The label stays until the local result for a city edit or the whole result for an intercity edit
    (`game/lineFigures.ts`); the local result releases the clock and fare holds. Only a network made after the change
    counts: each network demand is given carries the world version it was made at (`networkWorld`, and `finalWorld` for the
    whole final shown, in game/demand.ts), and the label stays while the result shown is older than the change, so an
    earlier edit's solve finishing first (the edit waits for it) never reads as the change's figures. The label then stays
    while the result predicts riders for a line with service but the boarding account has no entry for it (`pendingOf` in
    game/today.ts). An entry with 0 riders counts, even before the first departure. An edit that brings demand no new network (nothing
    demand reads changed) drops the label after 8 s; demand stopping or trips being off drops it at once.
  - What an edit did to riders and profit is on the map ([ui-map.md](ui-map.md) "Edit note").
- **Trains to add**: a row's Fleet count is coloured by the line's load in the period now on today's kind of day, otherwise
  muted (a 0 is muted and has no hover): the straight mean of the period's intervals' loads (`periodLoad` in
  `game/today.ts`); before those numbers come, the busiest hour's mean load on the line's fullest stretch (`crowdLoad`).
  Grades (`CROWD_GRADES`, the colour scale's steps): past 100% from 100.5%, orange from 130%, red from 140%; orange and
  red colour the count (`crowdClass`). The hover is the line panel's crowding dot hover for the
  same level on the line's own kind of day without the level's hours ("Crowding dots" below); one function (`crowdLevel`)
  builds both. A bus line's is the same, its vehicle count until its crowding is in. The tab asks once per kind of
  day (`linesPeriods`, each line's numbers after their count), only for lines whose row, figures, kind of day, pending
  status or boarding account changed since the last answer. Compatible numbers stay visible while the account refreshes.
- **Scope and Near** [`game/listScope.ts`, `ScopeToggle` in `ui/listParts.tsx`]: a toggle between the viewed place (a pin
  and its name) and the whole world (a globe); one setting for both tabs, kept while the page is open, the place the
  default. The place is `viewedZone`; a station is in it when `placeAt` says so, a line when any stop is. A line with no
  stops and the selected row stay listed. Over unmodelled space the pin is disabled and the world is shown. So it is while
  no line stops in the viewed place (`scopeZone`, `scopeEmpty`; the pin's hover says so); the same for the Stations and
  Money tabs. The Near header is always there (beside "Name" until it is used; not in a tab area 200 px wide or less);
  sorted by it, each row ends with its distance from the centre of the screen (a line's is its nearest stop's), rows without
  one last, and the column's width is given back to the names under any other sort. The centre is taken at each move end
  (`viewCentre`, set in `map/zoneFocus.ts`), so the order follows the view without moving while it is dragged. Both tabs draw the first 50 rows when opened and 160 more
  each time the list's end comes within 400 px of view as it scrolls; a change of scope starts again at the first 50.
- **City column**: with the whole world listed and the lines' first stops in two or more cities, a City column follows
  Name (the first stop's city, named as the Cities list names it, `stationZone`).
- **The gear** [`ui/LinesGear.tsx`, `game/linesView.ts`]: a popover (closed by a click outside or Esc) with the line types
  to list (a button per type the game's lines have, its icon in the mode's colour and faded while off), the cities to list (a box per city a line stops in, a city being the
  zone a stop is in, `stationCity`, as fares by city; the heading's box ticks or unticks them all) and the columns to show
  (City, Riders, Money, Fleet, Type; Name always, Near while sorted on). A section with fewer than two choices is left out,
  and a choice turned off that the game does not offer counts for nothing. The filters apply on top of the scope: a line is
  listed when both let it through; it passes the cities when any stop is in a ticked city or no stop is in any city. A line
  with no stops and the selected line always pass. A group is listed when any line in it passes, and open shows only those,
  but its figures, bullet, Type and hover stay every line's. While the filters keep any line in the game off the list, the
  gear has a dot and its hover says how many. A sort on a column turned off goes to Name. Kept per browser (localStorage
  `trainworld-lines-view`, what is turned off, a type by its name), never in the save. An entry from before metro and
  intercity were apart is read with its Train as all three.
- **Name filter** [`ListFind`, `ui/listParts.tsx`]: a magnifying glass button opens a box under the row that keeps the
  lines whose name holds what is typed, read as the search box reads names (`normalise`: case, accents and punctuation
  aside, spaces optional, so "alcala" finds Alcalá), and every line of a group whose name holds it. It applies on top of
  the scope and the gear as they do on each other; the selected line always passes. The clear button or Esc empties it; it
  is kept while the game runs, never in the save. The Stations tab has the same box.
- **Line groups and dragging** [`game/lineGroups.ts`, `game/handOrder.ts`; the model in
  [track-and-service.md](track-and-service.md) 6.3]: a row is dragged with the mouse or a pen once the pointer has moved
  6 px, and with a finger after it is held still for 350 ms (before that a finger scrolls the list).
  - **Groups nest** to any depth: a group's members are lines and groups, and a group's row is dragged exactly as a
    line's, never into itself or a group inside it.
  - Let go over the middle third of a group's row and the row joins that group; over a line's row in a group, it joins that
    line's group; over a line's row at the dragged row's own level (both outside any group, or both straight in one
    group), the two make a new group there, unless they are all their group holds, which changes nothing.
  - Let go over the top or bottom third, and the row goes into the gap there: out of its group if it was in one, unless
    the gap is inside an open group (between its row and its first member, or between two of its members), where it goes
    into that group at that place; the gap under a group's last row counts as inside for that group's own members and
    outside for any other.
  - While dragging, the row it would join is outlined (and the group it joins) and a gap is a line in the accent colour; a
    drop that would change nothing shows nothing; Esc cancels.
  - A group stays listed with one line or one nested group when a line is dragged out of it; deleting a line dissolves an
    unnamed, unbulleted, top-level group left with one line directly in it. Drag the last member above the group's row to
    remove the group, even if the order of the lines stays the same.
  - **The hand order**: a drop into a gap that moves a row puts the whole list, every line in every place, in the player's
    own order (the order shown, then the move), saved with the game; while it holds, no column header is lit and new lines
    go last. A click on a header sorts by it and drops the hand order. Inside a group, the hand order is also the group
    view's left-to-right order where its layout has no reason of its own.
  - **A group's row**: a chevron, the group's bullet (below; hover lists its lines), its name (the player's, else its
    oldest line's name; a double click on it opens a name box, and typing the oldest line's name back clears it), and its
    lines' riders, money and trains added up, each hover listing the lines' own figures (a rider changing between two of
    its lines counts twice), the trains uncoloured. A group's figures and hovers are all its lines', at any depth. Only
    running lines count; a group with none reads Planned, Inactive or Broken.
  - A group shows open by default, its members indented, each a row as any other, sorted by the tab's sort (or the hand
    order). The chevron closes it and everything in it, a double click on the chevron opens or closes every group, and what
    the player closed stays closed, kept in this browser per saved game (`game/groupsClosed.ts`). The riders,
    money and trains columns have fixed widths that never shrink, so every row, a group's and its lines' and the
    header's, has them in the same place at any dock width; a wide bullet or a long group name gives up room from the name.
  - The group row sorts among the lines by its totals (Near by its nearest line, City and the tie by its oldest line, Name
    by its name), and shows, with all its lines, when any of them is in the viewed place. A click on it opens the group
    view (below), a double click fits the map to all its lines' stops. A group edit is one undo step and wakes no demand;
    the hand order is outside the undo history, as a sort is.
- **Hiding lines** [`game/lineVisibility.ts`, `map/visibility.ts`]: an eye button turns hide mode on: a small checkbox
  starts every row, ticked while the line is drawn on the map; a group's is ticked while all its lines are, half lit while
  some are, and a click on it hides them all or, with any hidden, shows them all. The eye again leaves hide mode and shows
  every line, so lines are hidden only while it is on. Hiding is a view setting: a hidden line runs, earns and is counted
  as before, keeps its row and its panel, and is left out of the schematic; on the map its strokes, its trains and a bus or
  ferry line's route and stops are not drawn and picks pass over them (the track under it stays). Where lines run side by side its band's slot
  stays empty. The hidden lines are saved with the game (the header's `hidden`, outside the undo history), and a game
  opened with lines hidden opens in hide mode; a new line or a copy is shown. The level and mode
  buttons under Settings' Show hide by level and by kind of line ([ui-panels.md](ui-panels.md) "Settings").
- **A group's bullet** [`ui/GroupPill.tsx`]: a pill with a see-through body, an outline and bold text in one colour,
  reading the group's name with a trailing " line" or " main line" taken off, any case ("Tokaido Main Line" reads
  "Tokaido"; "Line 1" stays), and likewise a trailing 線, 线, 本線, ライン or 선 unless a number is left ("東海道本線" reads
  "東海道", "1号线" stays). Its colour is the one most of the group's lines share, the busiest line's (riders in the past 24
  hours, then the oldest) breaking a tie; drawn, it is kept legible on the page (`legibleOn`): a colour lighter than
  0.45 relative luminance is mixed toward black on the light shade until it reaches it, one darker than 0.14 toward white on
  the dark. Both can be set by hand in the group view's title; set ones are kept on every line of the group, so they join, copy and undo with it, and a line
  leaving loses them.

### New line and the line editor

- **New line** (N from any tab) selects an empty zero-train line, enters stop editing ([ui-building.md](ui-building.md))
  and focuses its `Line m` name, text selected; after a finger's tap the name is not focused, so the on-screen keyboard
  stays down. m is the lowest number no line stopping in the same city has as its name (any stop in the city's zone counts,
  so an intercity line from elsewhere takes its number there too; a line with no stops yet counts in the city being
  viewed), so a renamed or deleted line frees its number at once; a new line's number is held while its edit is unanswered
  (`nextLineName` in `game/lineActions.ts`). Its colour: [ui-map.md](ui-map.md) "Line colours". On a selected track no
  line runs on (its inspector's "Lines here" heading carries a plus button) it starts the line with the stations at the
  track's two ends, else empty.
- **The line editor**: a click on the badge, a double click on the name or the pencil open one editor under the title: the
  name box (focused), a Symbol box, a Shape row (the four shapes in the line's colour, "Line shapes" below) and the colour
  picker (`ui/ColourPicker.tsx`: a saturation and brightness area, a hue strip, a hex box, and the palette swatches with
  `+` and `×` squares at the end to add the current colour or arm one-click removal of any swatch, defaults included; stored
  per browser in `game/ui.ts` `linePalette`, `null` until edited). Leaving the name box keeps the name and leaves
  the editor open; Enter in it, the check button that replaces the pencil, a click anywhere outside the title and editor, or
  Esc closes it (Esc in the name box drops the typed name). Opening the editor scrolls the panel to its top, since the editor
  sits under the pinned title.
- **The symbol**: a blank symbol restores the default: a name that is a short code (up to five capitals or digits, "6X",
  "HBLR") whole, "Line 7" as 7, else the name's first letter. **A symbol typed by hand sticks**: the Symbol box keeps what
  is typed until it is left (or Enter) and then sends only the symbol, so a rename landing meanwhile cannot reset the box,
  and a symbol equal to the name's own letter still counts as set. A line with a symbol set (the save's `symbol`, "" for
  none) keeps it through renames; one without follows its name, and so does a copied or pasted line whose symbol is still
  the one the game made up for it (the header's `madeSymbols`, by line id; copies in older saves have none and keep
  theirs).
- **One field an edit**: a rename, a colour and a symbol each send only their own field (`lineLook` with the rest left out,
  filled from the worker's current line), so one edit never carries a stale value over another still on its way. Dragging
  in the picker changes the badge and the stop dots in the panel at once; the map's line follows by one colour edit every
  0.2 s at most (longer on a slow machine: 6 times the last edit's round trip), and the final colour goes as one edit.

### The line inspector

- **Under the title** a muted line gives the stop count, the length and the type ("24 stops, 16.3 km, high-speed train").
  The broken line summary omits distance. The Lines tab (its gear, Type column and "Mode, then name" order), station
  departures (counts and filter) and the transit split tell Metro and Intercity apart from Train; the map's Show, owned
  cars and achievements count them as trains. High speed and monorail are kinds of their own everywhere. Above it, for a line in a group, a row reading "Part of [bullet] group" (a click opens
  the group view); a bus line's panel has the same row, and so does a group's view for a group in another. There is no
  Leave group button: a line leaves by dragging it out in the Lines tab.
- **Construct** is a small button, a wrench and the price, at the right end of that muted line, on every line panel with
  something to construct. The line keeps the button's height without it, so nothing below moves when it comes or goes. Its
  hover says what is owed (track, or only crossovers), then the cost of each part. A rail line runs only once all of its
  track, stations and platforms are built; until then it stays planned and runs no trains.
- **Actions**: Edit stops (pressed and reading "Stop editing" while stops are edited, the button as wide in both states so
  the row never wraps differently), Copy line and Delete line (at once: an undo brings it back, and track and stations
  stay; only a constructed bus route, which is final, is asked about).
- **Copy line** duplicates route and settings with the service of a new line of its kind in every period, none where no
  default is set. The copy joins its source's group, making one of the two when the source had none, and the copy's own panel
  opens with its stops being edited. Its name and symbol are the next letter after a trailing number ("Line 1" and symbol 1 give
  "Line 1a" and 1a, then 1b), else "<name> clone N" (a copy of "X clone 1" is "X clone 2") with the old symbol's first
  letter and N (t or tm gives t1, then t2), N the lowest not taken (`game/cloneNames.ts`).
- **The rest, in order**: Stops while they are being edited, Schedule, the type of train, Average speed, Train length, the
  day's figures, Stops, the round trip, Top speed, the cross section, then the line's fare and money rows. The only rules
  are the ones above the day's figures and above Stops.

#### Schedule and trains

[`ui/inspector/schedule.tsx`; the model in [track-and-service.md](track-and-service.md) 6.3] Trains for each demand level,
with the resulting headway; columns Demand, Trains and Headway. Each level's count or headway is set on its own, a new
line's included. Beside the heading, the **schedule panel** button ([ui-panels.md](ui-panels.md#schedule-panel)), which
holds the timetable and its chart, and the **Line crowding and upgrades panel** button
([ui-panels.md](ui-panels.md#line-crowding-and-upgrades-panel)), which a click on any row's crowding dot opens too. A
Trains / Headway switch in the heading chooses what the player sets.

At the track limit, only the number between the buttons turns red, even when no trains fit.
The button for more service dims (+ for trains, − for headway). Both the number and that button
name the limit on hover. The button still shakes the box and sounds the refusal knock.
Weekdays and weekends use their own limits.

A row full track lowered keeps the number it had (`RowFigs.was`; [track-and-service.md](track-and-service.md) 6.2). Once there is
room for more trains, a clock button beside the box puts it back ("Was 6 min", "Was 12 trains"; `setRowBack`): an
ordinary schedule edit, which goes as far as the track allows. With no room there is no button, and the red number's
hover has the old number on a second line. A weekend percent ended by a cut has one button beside the percent ("Was 50% of
weekdays"), while the percent would give some weekend row with room more trains; with no room the percent's hover says it.

**Typed counts** (Trains)

- A click on the count types it (Enter or leaving applies, Escape cancels, a loop's rounded up to even). The trains
  steppers take Shift-click for 5 and Ctrl-click for 20.
- A count is raised to at most the whole trains the line's track takes at that level with the other lines as they run (a
  loop's even; `TrackWorld::count_caps`) and 1000. A plus at that is refused with the shake and the refusal knock, a typed
  number above it sets the limit and shakes, and the plus's hover says what limits the line. Lowering is free. Full track is
  first come, first served, so an edit never takes trains from another line, and every box shows what runs
  ([track-and-service.md](track-and-service.md) 6.2). Weekend count controls use the weekend track limits.

**Headways** (the trains column gives the count)

- The headway column holds a stepper: to the whole minute above or below, so 5.37 min goes to 6 or 5 and 5 min to 6 or 4;
  none, or up to 240 minutes; from 60 minutes up a click moves to the multiple of 15 above or below; minus from none gives
  5 min, plus gives 15 (`nextHeadway`). From 1 min down a click halves or doubles, shown as a duration ("30s").
  Shift-click steps to the multiple of 5 minutes (7 goes to 5 or 10, 5 to 10 or 1) and Ctrl-click to the multiple of 20. A
  click on the number types it in minutes, 0 for none.
- Minus never gives none. A headway turns into at most 1000 vehicles (`app/src/game/maxVehicles.json`, read by the sim
  too), so the shortest is the one 1000 vehicles give over the round trip (`headwayFloor`, whole seconds): a minus there is
  refused, and anything typed shorter gives that. So is a minus at the shortest headway the track leaves the line, a typed
  one under that setting the limit with the shake. One left under the floor by a line that grew, or by a weekend percent
  over 100, runs the floor's vehicles. With the round trip unknown there is no floor and no step goes under 1 min.
- A headway cell's hover gives the round trip and its waiting where the row's is over 5% longer than the shortest row's.
- On a two-way loop whose two sets share track in the same direction (`loopMeet`, from `LineSvc::loop_meet`), the headway
  shown and typed in the schedule table, its track-limit hover and the period-join prompt are the gap on the shared track
  (half the per-set headway; steps move by 30 s where others move by 1 min, Shift-click by 2.5 min and Ctrl-click by 10 min,
  and the longest reads 2 hours), with a hover noting that trains alternate direction on the loop. Everything stored behind
  the panel (counts, headways per set, new-line defaults, offsets) stays per set.

**Both**

- While a headway or count is still on its way to the worker (an edit takes seconds on a big network), the other cell shows
  what it gives (the headway's count by `autoTrainsFor`, a count's headway over the round trip), so stepping fast never
  shows an earlier edit's figures.
- Each button's hover names the train count it leads to and, on a running line, the cars it buys at the car price, takes
  from the depot, or frees. An edit refused for cash shakes its control for 300 ms and paints the level's train
  count red until the cash covers it or another edit to the line goes through (`refusedRaise` in `game/world.ts`); a train
  length or count the cash cannot cover is refused before it is sent.
- Any stepper refuses the same way when its `onStep` returns false (a limit: 1 car, 0 trains, headway ends, platform
  60-400 m, Build's target speed, panel size) or a promise of false (a worker refusal, whose notice knocked already).
- Hovering a level's name gives its times of day in the line's local time, the same every kind of day, from the period
  table in `game/periods.ts` (`levelTimes`). A line set in four or five periods (the schedule panel's Periods) has a row
  each, Rush or Morning, Midday, (Afternoon,) Evening and Night under "Period", the row now bold, weekdays only.

**Crowding dots**: on a running line one dot before the name of each level that runs trains (none for a level with 0 trains
or no headway) grades the level on the kind of day the clock is on; grey while its figures are still to come.

- Each interval's load is the busiest hour's mean load of the trains on it (the fuller direction) over the level's periods
  (High is its three periods, 6-10, 10-16 and 16-20) as a share of the rated load, 160 a car (`period_peaks` in
  `Boarding::line_periods`).
- The dot's fill is 70% the straight mean of the intervals' crowding colours (every interval counts the same) and 30% the
  colour of a skewed load (100% plus the power-2 mean of each interval's load past 100%, leaning to the fullest;
  `stretchColour`, `CROWD_SKEW`), and its ring the fullest interval's load, so one packed interval among many reads mostly
  green with a warm tint inside a crimson ring.
- Colours run smoothly with the load: green to 70%, yellow-green at 80%, yellow at 100%, orange at 130%, red at 140% and
  crimson at crush's 150% (`crowdColour` in `game/palette.ts`, fed by `crowdLevel` in `game/today.ts`; the Traffic view's
  crowding hover colours its load the same way, [ui-map.md](ui-map.md)).
- The dot and the level's name share one **hover** (`LevelName`): the level's hours; the peak load; a bar of the line's intervals
  (the run between two stops, the fuller way) in the crowding colour of each one's load over the level's periods, with a
  station dot at each stop (only the end dots where an interval would be under 6 px, `STOP_CELL_PX`). The bar reads **west
  to east** (`lineReversed` in `game/northUp.ts`: the line's west end on the left, a line within about 22 degrees of
  north-south its north end, a loop as built), with the first and last station's names under it. Then "Load by hour", a bar
  plot of the fullest stretch's load in each hour of the day, the fuller way's (`hour_peaks`; `hourPlot`), as tall as it is
  out of crush's 150%, a dashed line at 100%, the level's hours bright and the rest faded; then, for a level of more than one
  period with trains, a line for each. In the tutorial, where one or more intervals but at most half are crowded
  (from 95% for cabins, 100.5% otherwise), a last line says
  only a short stretch is crowded and more trains would run mostly empty.
- Riders left at the platform by trains at crush are the station panel's and the trouble list's, not the dots'.

**Trains and speed**

- A **Trains** row of coloured icon buttons, Metro, Train, Intercity and
  High speed (`picksFor` in game/trainPicks.ts; High speed goes while its mode is hidden, unless the line runs it), each
  hover the name, its top speed, dwell and riders per car, then what switching buys where the type draws on other cars.
- **Average speed**: the sum of the distances actually run over the round trip less the turnaround time at ends where the
  train turns back, so stops and waiting at busy track count.

**Train length and platform limits**

- A stepper in cars, 1 up to what the line's shortest platform fits and its train type's longest train (platform / 20 m; 12
  cars for Metro). The number's hover gives what those cars carry (160 a car at the rated load, 240 at crush) and what
  running a train costs a km; the label's hover gives the cap and the platform or type that sets it.
- Stepping up to the cap stores the default (the most that fits, `cars` 0), so the trains follow the platforms again. A
  typed length past the cap goes to the cap and offers the platforms' expansion for the length typed, at most the type's
  longest train or 20 cars.
- **Expanding platforms** (`LongerPlatforms`): a + at the platforms' cap (under 400 m and the type's longest train) refuses
  and adds a row under it naming how many stations are too short, with a button and its price. It lengthens each short
  stop's platform to the wanted cars x 20 m with `stationProps` (final for a built station, so it clears the undo history;
  blueprint ones are free and each its own undo step), then sets the trains to that length. The hover and cash check use the
  same price for extra cars. The platform price comes from the worker's `platformCost` query (`TrackApi::platform_cost`, one
  trial per station, which gives its charge or finds no room), asked again after each edit, with no price, names or working
  button until it answers. While any station has no room there is no button and nothing is bought: the row names them, each a
  link as in the full track alert below; past four it names three "and 12 more", which a click opens to all. Where
  lengthening one station takes the next one's room, the rest stop there, what was built stays, and a notice and the row name
  that station. If the cash falls short of the platforms plus the cars the longer trains buy, the button shakes and knocks
  and nothing changes.

**Alerts**: a plain list, each with a red (bad) or yellow (warning) circled exclamation point (`Alert` in
`ui/widgets.tsx`), no box. The line panel alerts only on what is certainly wrong. A hint the game may be misreading, such as
a gap an automatic crossover gets around, is a mark on the map, never an alert in the panel (her 12-18: "its not necessarily
a broken line, we might be misinterpreting something so we shouldnt show very prominent unsilenceable alerts").

- **Full track** holding trains back, under the train length: it names the place (the station name a link that moves the
  camera there and selects the station) with the trains held per level beneath it, one alert for each full place.
- **A broken line**, under the title. With a marked fault (`route_faults`, ui-building.md, Stops), the alert names the
  nearby station and says how much track is missing, that the tracks do not connect (ui-building.md, The gap), that one-way
  track runs the wrong way, that trains can't turn back there, or that there is no route near it (unknown cause), with the
  target icon to frame the place and restore a dismissed mark when Track issues is on. With no row it reads the line's issue
  (`NoLapBack` with the `LoopDirection` row: a loop whose track only goes around one way has to be set to One way;
  `NoWayBack`, that trains can't turn back at the end of the line; else no route between these stops). The panel shows a
  muted suggestion below the fault, also last in the alert and map hovers: a crossover next to the station for a turn-back, changing
  track direction in Direction view for one-way track, or rebuilding track or changing stops for an unknown cause. Gaps and
  the loop direction control need no suggestion.
- **A line that runs the same track twice** (`repeatTrack`).
- Non-broken lines with fewer than two stops, not yet constructed, or with no trains set show no alert, only their faded
  bullet.
- **A long detour** gets a muted row under the title with no warning sign. It names both stops, compares distances and
  offers "Show on the map". Only a single blocking junction gets a nearby station name.

#### Today on a running line

A block with no heading, only a rule above it:

- **Riders**, with their purposes. A line's riders count every line actually boarded, transfers included; inter-city trips
  show only in its purpose split.
- One **Profit** row, red when negative (the past 24 hours, above); its hover gives the fares, the running trains and the
  upkeep share, and when the line's day is not a weekday one more line saying so (a holiday by name where the calendar has
  one), so a loss on it does not alarm (`dayNote` in `game/today.ts`). The running cost is at the trains and cars the fares'
  demand result was solved with, so after a train count change both move when the new result lands.
- **Average load** in a percentage: each trip's riders aboard averaged over the km between its stops, the distance fares and
  running costs go by, not the minutes, over the riders a vehicle holds at its rated load, over every trip of today's kind
  of day from `linePeriods`, so able to pass 100%, at most crush's 150%; `averageLoad` in `ui/inspector/schedule.tsx`. One
  rule for every kind: rated 160 of 240 at crush a train car, 47 of 70 a Standard bus, 80 of 120 an Articulated one, 87 of 130 a Double decker, 320 of
  480 a Medium boat.
- How many **trains left full** as "x/y" of the trips that reached a stop, only when some did.
- **Riders left at platform** (stop or port) as "x/y", x those a full train left behind and y those who came to the stops for
  a train, each once (turned away and left behind included).

#### Stops

**The list** (above Schedule while being edited)

- **North up** (`game/northUp.ts`; anything drawn left to right reads west first instead): the end farther north on top, or
  for a line within about 22 degrees of east-west (north-south distance under 0.4 of east-west) the west end; a loop as
  built.
- Each stop has its time from the stop on top (dropped from a row whose name, time and bullets do not all fit) and boardings
  in the past 24 hours. The time's hover gives the top speed reached from the stop before and what limits it there: the
  trains' top speed, normal track, curves, a crossover, a ramp, a piece's own limit, or stops too close to reach it.
- Each transfer stop (any station of its complex served by another line, or by the line itself at a stop other than the next
  or the one before, so a line coming back through a station shows its own bullet there) shows the two lines with most
  boardings there in the past 24 hours as bullets and, when there are more, a "+" whose hover names the rest.
- A stop where trains turn back partway and that limits the line has a U-turn icon with the trains an hour it allows.
  Waypoints are listed between the stops. While stops are edited, the stations the line passes between two stops are one row
  ("+ N stations passed"): a click on it gives Add and Cancel, a double click adds them at once.
- The pointer on a row lights that station on the map and leaves the selection alone (every line's list).
- **An exact line** shows the stop numbers from the map before each station name (ui-building.md "Exact stops").
- **In the Traffic track display** (not while stops are edited) each stretch of the bar is as wide as its riders over the
  day shown (both directions, the map's purpose filter, `dailyRiders`; after an edit, until demand has riders for the new
  stops, the last figures carried onto them by station or complex, 0 for a new stop's stretch, blank when under half the
  stops remain, `carryLoads`, as in the map's hover; the map's line widths fill those in, ui-demand-views.md "Line width by
  riders"), from 2 px for none to 14 px for the line's own busiest stretch, so a quiet line varies as much as a busy one. A
  stretch the map marks as crowded (`Renderer.fullStretch`) has its darkening and red edges, from half strength at the map's
  faintest to full (`PANEL_MARK_FLOOR`; on the panel's background the map's 15% cannot be seen).

**Editing**

- A click on a stop's dot takes it out keeping the path and Shift-click between the ends ends the line there, as in the group
  view, beside the remove button; none on a stop the line needs: a line of two, a loop's ends, where trains turn back.
- **Boarding only and disembarking only** (`ui/inspector/stopOnly.tsx`): on hover over a stop row (outside Edit stops on
  rail, so the dot-click remove and Shift-click end-line gestures stay intact while editing) and whenever a stop has a
  restriction set, the stop circle splits into half-size semicircles, right half for one direction and left for the other
  following the driving side (`rightHand`), showing a half only for a direction whose trains stop there
  (`LineStats.stopRuns`; on an Exact line, a row for a stop only one way makes has that way's half alone). Clicking a half cycles that direction for this line only through both (semicircle) -> boarding only (arrow pointing in
  toward the line) -> disembarking only (arrow pointing out from the line) -> both. Manual-stop buses list every stop on the
  same bar like trains with the same split control; auto/spaced buses have it on their listed stops. Bus lists keep the
  control while stops are edited. The schedule panel's timetable, departures board and station timetable
  mark each stop per direction. The rail and bus line panels name each stop with such a setting where, in that direction,
  nobody can board and ride on to a later stop and nobody can arrive from an earlier one (`game/stopUse.ts`); a run's last
  stop is never one to board at, and where trains carry on past the end the next run's stops count too.
- **The track chip** (`StopChip.tsx`, `TrackApi::line_stop_picks`, 04-stops in notes/T-3444-design): asked for by the open
  panel (`lineStopPicks`), not kept in the line's row. On a stop between the ends whose two ways stop at different stations
  (a split's two legs, a one-track station and the platform beside it) or where a way could stop at another station, a small
  picture right after the name, a stroke per station's track north first, the ones the line stops on in its colour, the rest
  grey; hover one line per way. A click opens a list under the row, one row per way with that way's choices as pictures, the
  one taken ringed; a pick is one edit for that way only (`set_stop_pick`, the stop's stored pick). One row per stop, never
  one per station. Never on plain double or single track.
- **Rename stations** [`ui/inspector/RenameStops.tsx`]: an icon button after "Stops" (shown while editing stops too;
  pressing it there ends stop editing first) turns the list into a box per station, in the list's order, each filled with the
  name it shows; a bound station stands for its complex, so the bound stations of one complex share a box. The boxes follow
  the line as it is now and keep what was typed by station, so a station deleted meanwhile takes only its own box. A paste of
  several lines into a box fills it and the boxes below, one line each (a blank line leaves its box as it is). Enter goes to
  the next box, and on the last box or with Ctrl (Cmd) renames; Escape or Cancel closes the boxes renaming nothing. The
  station whose box has the focus is lit on the map. The button renames each changed one as its own panel would
  (`renameStations` in `workers/clockDemand.ts`, `TrackApi.rename_stations`), all as one undo.

**Branches and loops**

- **A loop** shows each station once, its bar going on past the first and last stops and curving round to the right at both
  ends (its last stop, the first again, stays while stops are edited, holding "Open loop").
- **A line turned around a loop** (whether it runs one way or both ways) shows one row per station (with related lines too,
  the side bend drawn over its columns), the same rows while its stops are edited, so no list shows every visit in order:
  the stem straight, the first pass's time on each row (rising from the top row, even when the loop closes at a shared stop),
  the loop's stations in a bend at the side leaving the turning station and coming back in at its last one (with a white
  chevron only when the loop runs one way), a hook past an end whose loop has no station. Orientation follows the same
  north/west-first rule as an open line, so a loop at the top end is drawn at the top. A stem with a loop past each end, each
  with stations, reads from the stop order alone and shows a bend above and one below. Each row carries all its calls for
  boardings, removal, platform chips, junction marks, partway turns, waypoints and passed stations (including the loop's
  closing hop). A station where the trains turn back (a reversal, or a balloon's closing stop) is never read as on a loop, so
  an out-and-back list shows as the plain line. No self-transfer bullet; boardings summed over the passes. In the station timetable on a turned line's
  stem, a departure heading for a loop is named by the loop's first stop that way around (`via <stop>`), while one heading
  away keeps the next stop on the stem.
- **A stop served one way** (`LineStats.oneWayAt`, the same as the map's half dots, on any line, a ferry's port list too) has
  its dot filled on one half only, on the side of the direction that stops there (`runSide`; `oneWaySide` in
  ui/inspector/stopOnly.tsx).
- **Flat junctions and flat crossings on the route** (`TrackApi.line_marks`) are small marks on the bar between the two stops
  they lie between, spread evenly in the gap: a white diamond for a junction with no flyover and no station, a cross for a
  flat crossing, each with a hover naming it and the lines that use or cross it, only where something could hold the line's
  trains: a junction move of its own that crosses another move a line runs, a crossing with a line on its other edge. While
  the line has any, an icon after "Stops" hides them (shared with the map and every line, on at first, kept in this browser).
- **Related lines** [notes/T-1168.md, `TrackApi.line_related`, `game/relatedLayout.ts`, `RelatedStops.tsx`]: an icon after
  "Stops" (one setting for every line, on at first and kept while the page is open, kept while stops are edited) draws the
  stops with the lines related to the line.
  - The line straight down the middle of the drawing; each line running beside it (shared track, or its track within 100 m + 3.5% of
    the first 5 km of its own run + 2% of the rest of the line's between stations both reach; a line meeting only twice gets
    2% throughout unless neither line stops between the two; a line whose stops are all on the line's route always) is a thin
    column, right for one stopping more often over the span and left otherwise, at most 3 a side and only as many as fit in
    40% of the panel.
  - Where the other line goes on, its column goes straight on past the line's own first or last row, and elsewhere turns out
    to its side half a row past where it leaves; where it ends, the column ends at its stop. A span over one row only, or a
    line with no column left, is drawn as crossings. Beside a loop, a line running on across the loop's first stop goes on
    past the last row.
  - Rows are the line's stops (as in the plain list, bullets leaving out the lines drawn there), and only while stops are
    edited, the side lines' stops at a station the line passes (interlined: a station of the complex is on its path), at the
    nearest point of the line, names fainter than muted text, a click on the row's mark adding the stop (such a station stays
    in the passed row's count and Add).
  - A side line's bullet shows after the crossing lines' at the first and last rows both stop at, and at each row both stop at
    next to one only one of them does (where an express's stops part from a local's); a white pill with the dark rim over
    each run of neighbouring columns stopping at a row, its rim at 25% strength where the line itself does not stop in that mark.
  - The crossing lines are bars across the drawing: the two bulleted ones at a row with up to two, and at a row with more all
    of them up to 6, the row and pill taller to fit and its bullets in two rows, the rest behind the "+"; a side line's own
    row keeps two bars.
  - Only a pill (which lines stop and pass) and a bullet have a hover. A click on a column, bullet or bar selects that line.

#### The timetable chart

[`ui/inspector/MareyChart.tsx`, `ui/inspector/mareyShare.ts`, notes/T-2603.md, notes/T-2660.md, notes/T-3817.md] A Marey
chart of a rail line, drawn only in the schedule panel under its timetable, on the timetable's time axis: its zoom and
scroll are the table's ([ui-panels.md](ui-panels.md#schedule-panel)). Time runs across on the line's own local clock; the
stops run down by their distance along the line (run 0's offsets, run 1's mapped through the stops both share), north up as
the stops list (the top-down rule, `drawnReversed`), each named at the left where its name clears the one above (the ends
always). The past is under a half veil and now is a line in the accent colour. Each trip of the timetable as it
is set now (`TrackApi.line_trips`, past hours too, whatever a train that left before an edit ran; without the display guard's lag)
is a line in the line's colour, curved as its run profile goes (speeding up, slowing, standing at stops), then a dashed line
at the terminal while its train stands for its next departure. Hover on a trip thickens it and names its ends.

**Other lines**: every other rail line that runs over the line's track has its trains drawn on the stretches they share,
mapped onto this line's distance through the track both use (direction aware, so a line that joins for a few km shows only
there; the network's path table, `pathTable`), in its own colour, thin and faint under the line's own trains. **Flat
junctions and flat crossings** on the line's path that another line uses or crosses (`TrackApi.line_marks`; flyovers and
stations are not) are a dashed rule across the chart at their distance, with the line panel's mark and hover. Where another
route's trains cross the line's path at grade (the train guard's conflicts, `TrackApi.guard_conflicts`), a dot in that line's
colour on the rule marks each of its trains passing: the line's trains near a dot must take turns with it there. The toggle
(shown only on a line with other lines to draw) hides the other lines' trains and dots but not the rules; on at first,
remembered on this device with the display settings (`chartOtherLines`).

**Meeting on single track** [T-7791, `ui/inspector/mareyMeet.ts`]: while dragging a train on an Exact timetable chart, the
player sees the new departure time. If the line needs more trains across weekdays and weekends, the hover adds the new
total and the cost of any extra cars to buy. Changing the line's departures or timetable mode during a drag cancels
the move [T-8351]. A train dragged on the chart takes a
departure close by (6 px) at which it meets a train coming the other way at a station without either waiting for the other, and
the hover names the station and the time. A meeting is only the two trains' times: nothing is saved, no other departure moves,
and it is worked out again from the times and tracks there are. Each train's time on a stretch of two-way single track is the
map guard's ([ui-map.md](ui-map.md), "Taking single track in turn"; `TrainGuard.singleUses`), five seconds to spare. They meet at
a station that both visit on their own runs, stopping or going through (`TrackApi.run_visits`), between two such stretches and
with no track in common there, so not at a junction, a stop on one track or a station on another branch; at least one of them
stops. Its arrival and leaving at each visit are read from its own profile. A departure is offered only if it puts the train in
no other's way anywhere on single track, any line's, shown or not; if the other train is in nobody's way before it gets there,
as one that waits comes late; if no other train of that way has it; on the same kind of day (a line with the same trains every day has
one kind); and where the run times are known:
in the period the train runs in now, on a line whose trains aren't timed one by one against other lines' (`TrackApi.exact_slots`),
and next to no stretch where a train turns back. Anywhere else a drag is free, in 15 s steps, drawn as a train of the period it
lands in (`exact_slots`). The hover "Drag to meet another train at a station" shows when there is such a departure to take.
A ring marks where two trains going opposite ways are on one stretch at once, in the drag too. After an
edit, rings and meetings wait until the trips and the network drawn are both of the new world, and come back as the network
goes in (`renderer.netShown`, a signal). Where two trains' courses meet is worked out once per pair (`boardOf`).

The trips are the table's: one `lineTrips` question a line over the table's day (from two hours before it), asked again only
as the hour turns or the network changes, never as the view zooms or scrolls. The trains are drawn on a canvas, only the
trips in view; the ticks, labels, veil and now line are SVG over and under it.

#### The round trip

The line length shows half the distance traveled out and back, or the whole lap on an open line where neither end turns back.
A loop shows one lap, averaging the two distances when run both ways. Dwell at stops includes stops served only on the return
and ends where trains carry on. Turning at the ends counts only the ends where trains turn back and disappears when there are
none.

The round trip splits into running, dwell, turning and waiting, naming where it waits most. Running is what the other rows
leave of the round trip. Each waiting row shows only from 0.5 s and has its own places right under it, the largest three;
places under 0.5 s are left out:

- **Waiting at busy track**, or at busy single track when most of the wait is there;
- **Behind slower trains**: time following slower trains on shared track, its places naming the line ahead;
- **Waiting for faster trains**: time standing at passing tracks (both directions summed, from `TrackApi.line_waits_in`);
- **Waiting at the ends for faster trains**: the whole gaps its trains stand at the ends, on top of turning, so that every
  train makes its next departure (the last two of `TrackApi.line_rows`' figures, so they come with the round trip they are
  part of).

A line that turns back between its ends has a row for reversing partway. Station upgrades for the whole line (passing
tracks, parking and the rest) are bought in the line's crowding and upgrades panel; the line view has no buttons of its own for them.

A **loop** has a Direction row first, a segmented One way or Both ways, then its lap (one way around, both ways the longer
way's) in place of the round trip, split the same way, with no turning row for a circle and "Turning at the end" for a
balloon. Run both ways, its trains steppers move by 2 and the count's hover says how many run each way; the stop count under
the name counts the first stop once.

**Top speed**: under the round trip block, the fastest a rail line's trains reach on the route (the most of
`line_stretch_speeds`' reached figures) and a "Limit" toggle beside it. On, a "Speed limit" row appears with a stepper (to
the next ten km/h, from 40 up to the train type's top speed, stopping too at the fastest limit that saves the most, 70% of that top
speed in whole km/h: 98 for the Train type), starting at the current top speed rounded down; off, the line has no
limit. The toggle is available only above a train type top speed of 40 km/h. A green money icon and down arrow show the
running cost saving rounded to a whole percent, hidden at zero: left of the stepper with a limit, left of the top speed without.
The limit is saved with the line and copies with a train-to-train schedule paste (with the train length and kind). Bus
and ferry lines have none.

#### The cross section

[`ui/inspector/LineProfile.tsx`, `workers/lineProfile.ts`, `game/groundHeights.ts`, notes/T-2734.md] A strip after Top speed
in a rail line's view: the line from its first stop (left) to its last along its length, on the ground's real height above sea
level (the hillshade's Terrain Tiles, read at the zoom whose pixel is about the line's length / 600).

- **Water** is drawn from its surface down to its bed: where the zones' water masks (read every 20 m along the line by the
  clock worker) say water, its surface the tiles' lowest height along the stretch, or where no mask covers the place and the
  tiles go below 0 m, the sea at 0 m. The bed is the zone pack's depth where the pack has one (header and array
  `water_depth`: u8 m under the surface on a coarse grid in the pack's frame, row 0 south, 0 unknown; fetched apart from the
  mask, for the cross section only), else the tiles' height where it reads more than 4 m under the surface (they hold a sea
  floor in some seas, the Danish straits for one, and read water as its surface elsewhere, Tokyo Bay, the Bosphorus and New
  York's rivers at 0 to -3 m), else a nominal 4 m (`WATER_M`).
- **The track** is coloured by its level (`LEVEL_COLOURS`), level n drawn n x 5 m from the ground (the sim's 8 m a level
  scaled to 5, so ramps keep their shape; `PROFILE_LEVEL_M`); over water a level above 0 counts from the surface and one below
  from the bed, so a tunnel under water runs under its bed (a ramp between the two blended).
- Heights are stretched to fill the strip (a range of at least 40 m), with no figure for the stretch; sea level is a faint
  dashed rule where it falls inside the strip.
- **Crossings**: other rail lines' track crossing the line's (edges of their paths off its path, an intersection more than 3 m
  from the other edge's ends, at more than about 12 degrees) is a dot in the first such line's colour at that track's own
  height; crossings at one height within 60 m, or of a same line within 400 m, are one.
- **The close-up**, under the pointer or a finger, above the strip, at one scale for every line: 2 km of line over 320 px and
  1 m of height a pixel. A stop or crossing within 4 px of the pointer on the strip takes the centre. Under it: the distance
  from the first stop, the ground's or water's height (and the water's depth where the bed is the pack's or the tiles'), the track's level
  and height, and one line for each crossing within 250 m, at most 3 (within 2.5 m being at grade).
- Nothing is asked until the page is idle, the clock worker works the query in 6 ms slices between its other messages, and
  tiles are decoded when idle: until the line and its ground are in, the strip is empty. Asked again (`lineProfile`) when the
  line or network changes.

## The group view

[`ui/inspector/GroupInspector.tsx`, layout `game/groupLayout.ts`; notes/T-1809.md] A line group's panel, opened from its
Lines-tab row and the group name in a line panel. Stops are edited in its diagram (below); the line panel's own remove button
works as before.

- **Title**: the group's large bullet, its name, the rename pencil (R) and Show on the map (all its lines' stops). A click on
  the bullet opens the editor as a line's badge does: the name box (the oldest line's name typed back clears it), a Bullet box
  (its placeholder the text from the name; blank gives the name's text back; Enter or leaving it sends it) and the colour
  picker, with a button back to the lines' colour beside the box once a colour is set; a click away or Esc closes it. No row
  per line: a line's bullet in the diagram opens its panel. The diagram's lines are taken in the Lines tab's hand order where
  there is one.
- **Stops header**: the all-stops switch (kept while the page is open) and Copy line, which opens a row of the group's bullets;
  a click on one copies that line into the group. With two or more of its lines running on rail, a timetable icon opens the
  group's timetable and chart in the schedule panel ([ui-panels.md](ui-panels.md#schedule-panel)).
- **Rows**: one place each: a station complex (`stopKey`), or a bus place, the stops of several bus lines that demand counts as
  one (`busPlaces`), which takes the row of a train station in it; places a walk apart stay apart. A row's name opens its
  station's or bus stop's panel. They start from the line with most stops in its path order, north up as the line panel's stops;
  each other line is matched to them by place, turned around if it runs the other way, and its own places go in as one block:
  between the rows it leaves and rejoins, or above its first shared row or below its last, whichever leaves the shorter bar
  running beside them. So a branch hangs off the row where it leaves and its stops stay together. A line sharing no place goes
  below the rest. Then, in the default view, a tick row moves up into the first tick row after its lines' previous places where
  only lines apart from them are, so two branches' unnamed stops sit side by side on shared rows (named rows never move).
- **Named rows and ticks**: by default only key stops get a row with the name: each line's termini; where two lines meet and
  where they part; the stops on either side of a stretch one of two lines skips (an express's stops beside a local); stops where
  lines outside the group stop. Other stops are a tick across the bar in a short row with no name; a row every line passes is a
  bare short row, where a ghost can add the stop. The switch names every row (a row every line passes muted).
- **Together and apart**: two lines run together from a stop both make to the next unless each makes stops the other does not
  between them (skip-stop: drawn apart). Each line's x holds as long as it can, so a bundle bends in where lines meet and out
  where they part. The left-to-right order is chosen row by row: lines together side by side; inside a bundle, the lines alike
  (same stops, still together) for longer are nearer each other, so the one that differs or leaves soonest is outside; apart,
  lines that will run alike soon are nearer; each crossing against a neighbouring row costs as much as 8 rows of likeness
  (`CROSS`), so the order changes where that pays. The rows are ordered down, then up (so the order a meeting needs reaches back
  up the branches before it), then down again against both neighbours.
- **Marks**: in a named row a white pill where a line stops (on its way back only too, where a click adds the stop on the way
  out), one elongated pill over lines stopping side by side, a passed station's pill fainter. Lines outside the group stopping
  there are drawn as the related lines view's crossing bars, across only the lines with a place in the row and a little past
  them, up to 6 (past 2 the row and pill grow to fit), and their bullets after the name (busiest two, or up to 6 in two rows
  where the row grows, then "+" with a hover naming the rest; a bar's click opens its line). Each line's bullet sits above its
  first stop and below its last (side by side where several end at one place, moved out to the side where another line runs
  through); while a line's top bullet is scrolled away, it floats at the top of the visible panel over the line. A line with no
  trains at its level now is drawn faded, its bullets too. While the pointer is on a line the map draws that line full and
  every other line muted (ui-map.md "Lines and track"), as stop editing does.
- **Editing stops**, every edit keeping the line's path and a normal service edit (demand re-solves, one undo each; sim
  `take_stop`, `end_line_at`, `stop_passed`, track-and-service.md). Each line has its own click target at each of its places,
  half way to its neighbours (at most 11 px a side) and the row's height, ticks included; the click takes that line's stop out
  and no other's, and the hover names the line by its bullet (`tipBullet` in ui/tip.ts). A stop between the ends leaves the
  track as it is, an end stop's removal shortens the path to the new end. Shift-click on a stop between the ends ends the line
  there, the stops past it toward the nearer end going. Over a passed station the click adds the stop. A stop that cannot go has
  no click and the plain hover: a bus line's, a line's last two, a loop's ends, and where trains turn back. Quick clicks
  all count: each is worked out on the line the ones before it left, as in the line panel (`stopEdits.ts`), and does nothing if its stop has gone or the line needs it by then.

## The bus line panel

A bus line's panel (ui/inspector/BusInspector.tsx) is the line panel cut down, with the line panel's own title, schedule and
counts parts (`LineTitle.tsx`, `schedule.tsx`) in buses:

- **Actions**: Edit route in place of Edit stops (Save route while the route is open, which saves it), Copy line (a planned copy)
  and Delete line (a constructed route refunds nothing, so it is asked about, Shift-click skipping the question; a planned line
  goes at once). While planned, the line panel's Construct button, the route and the buses in the hover.
- **Schedule**: buses or a headway per demand level with the same hovers and crowding dots, and the schedule panel and crowding
  panel buttons.
- **Bus**: the type of bus, a picture each for Standard, Articulated and Double decker (track-and-service.md 6.7), in the Trains
  row's buttons. Each hover has its name, the most riders it holds (70, 120, 130), how long it stands at a street stop
  (20, 20, 32 s) and, on a running line, what switching buys (the Boat row's rule).
- **BRT**: an upgrade button as a station's (a click puts its lanes in the blueprint, takes them out, or takes built ones away
  with nothing refunded), with "Construct for $X" beside it while a constructed line's lanes are in the blueprint; its hover the
  floor, the price and upkeep a km in town with the route's km in town, the km another BRT line already has lanes on, what the
  new lanes cost until built, and what a click does.
- **Average speed**. No track limits (BRT lanes have no buses-per-hour cap either).
- **The counts block**, headingless as the line panel's: riders by purpose, Changing to trains (riders a day changing between
  this bus and any rail line at the stations it meets; hidden while the riders are worked out again, as the purposes), profit,
  average load and Buses leaving full; no riders left at platform, since a stop that is no station keeps no crowd.
- **Stops**: in the line panel's order with its stop times, an Auto / Manual switch in the heading. Auto has a Stop spacing
  stepper from 400 m, the stops placing themselves along the route; the ends, the train stations met and the stops the player
  named have rows, the stops between are folded into one row each ("8 street stops"). Manual adds Edit stops and lists every stop. A
  note says which stations are skipped until they are built. Ends and manually placed stops keep their names,
  also shown in Crowding, on hover and in the stop's panel. A name the player types takes precedence.
- **The round trip**: running, dwell at stops (the line's dwell at each train station between the ends and its type's `dwellS`, 20 or 32 s, at each other
  stop, a BRT station too, both ways) and turning at the ends. Then the fare and money rows.
- No train kind, length or related lines. The Money tab's Vehicles list has a row for each type of bus
  (track-and-service.md, "Trains"); the Build tab's quote has rows for bus routes and new buses.

**A ferry line's panel** is the same panel in boats:

- Edit route opens the ferry tool on its ports (ui-building.md, "Drawing a ferry line"); Delete line removes it at once (its
  ports stay, its boats go to the depot, and it is undoable); while planned, Construct's hover gives the ports and the boats.
- A Boat row picks the boat size, Small, Medium or Large (track-and-service.md 6.9), each option's hover the most riders it takes
  and its top speed and, on a running line, what switching buys (the train type's rule).
- **Ports** is a rail line's stops strip: a port's dot, its name and the time from the port on top (north or west end on top), the
  bullets met and its boardings today; in the Traffic view each stretch as wide as its riders against the line's busiest, as a
  rail line's.
- During Edit route, Ports moves under the action buttons and shows the draft names alone. Each row except the last has a + (Add
  a stop after) to insert a port between it and the next row: pick a port or the shore on the map, or press Escape to cancel the
  pick. Each has a remove button.
- Outside Edit route, with three ports or more, a click on a port's dot takes it out of the line (the port stays) and dragging a
  port's row moves it, a line between rows marking where (not on a loop); the route is searched again through the ports and saved
  as one undoable edit, refused where a leg finds no water path.
- Its counts block is the bus line's: Changing to trains between this boat and any rail line at its ports' complexes, Boats leaving
  full, and Riders left at platform too (a port keeps a waiting crowd); then the round trip block.
- A boat's panel is a train's, named "boat", its On board against two cars (88 seats, 320 at the rated load, 480 at crush).
- **A port's panel** is a station's: "Port" under its name, no platform length, upkeep of US$2k a game day and its riders', Construct port with
  its price and Remove port. The upgrade row offers Waiting room (waits for a boat count 0.8, as at a station) and Passage.
  Opening a complex from a port shows the same upgrade row as opening it from a train station.
- The Money tab has a Vehicles row per boat size owned (named by size, "Small boats", but "Boats" while Medium is the only one),
  and a ferry fare row per boat size in use under High speed, **Small ferry**, **Ferry** (Medium) and **Large ferry** (a stepper
  by 0.05, 1.50x, 1.00x and 1.00x by default, a button back to the default once set, saved with the game; a change solves demand
  again). The Build tab's quote has rows for ports, new boats and the ferry route (free).

**A bus stop's panel** (`ui/inspector/BusStopInspector.tsx`) opens on a click on any stop (an end, a station's, a crossing's or
one between: every stop is one demand sees), made of the station panel's parts. A train station's stop opens the station's panel
instead.

- Its scope is the stop's place: the stops of other bus lines and the train stations within demand's 100 m merge, chained
  (`busPlaces` in `game/busLinks.ts`, as the kernel's `merge_stations`; never two stops of one line).
- Its title is the stop's name (the player's, else the automatic name, else "Bus stop near X" for the nearest station within 1 km, else "Bus stop"),
  renamed in place as a station's, with Show on the map. A name goes to the kept stop this place has, else to a new kept stop
  here. Under it, how many lines stop here when more than one does, and a button opening the train station there, when one is.
  Blueprint while its line is planned.
- **Lines**: every bus and train line stopping at the place, each with its boardings there today; then the station panel's
  boardings today with the purpose split and its riders waiting now.
- **Change on foot**: the places and train stations within demand's change walk (150 m from a place with no train station, else
  300 m; `walk_reach_m`) with a line this place has not, nearest first, at most 8, each its name, its lines' badges and the
  straight distance; a click opens it.
- **Connections** (`ui/inspector/BusConnections.tsx`, the kept stops in `game/busConnections.ts`): those of the place's kept
  stops, each the other end's name and lines, the distance and Remove (free, undoable), a click opening it; then Add connection,
  which starts the passage pick from the stop (`game/links.ts` `connectPicked`). A click on a station or another place's bus stop
  up to 1 km from the kept stop connects them, made from this place's kept stop or a new one at the stop; a pick in this place,
  already connected or too far says why and keeps picking; anything else stops it. The map draws each connection as a walk's
  dashed connector, from the nearest stop its kept stop holds.
- The stop's place is lit on the map while selected, and the selection follows the stop when an edit places the stops again (the
  stop nearest where it was, within 60 m, the same id winning a tie, or the station's panel once it is a station's stop).

## Trains

- **The title** has a timetable button, which opens the line's schedule panel at this train, and the follow button (below).
- **The speed dial** [`ui/inspector/Speedometer.tsx`]: beside Next stop, a running train's speed on a round dial. The rim is the
  Speed view's colours (`SPEED_STOPS`, maroon at a standstill to purple at 320 km/h), linear from 0 to 320 km/h along its 270
  degrees, each colour at its own speed (DECISIONS 2026-11-24). It reads the speed the train is drawn at: its run profile's, none
  while it stands, and where the guard draws it behind its timetable that speed times one minus the rate its lag grows (still
  while held, faster while catching up). Hover: the top speed, the fastest on its way to its last stop. It moves from a frame
  loop of its own while the clock runs, writing to the page only when the needle (to a quarter degree) or the figure changes.
- **The train inspector's "On board"**: this train's own riders on the stretch it is running, from the boarding account
  ([track-and-service.md](track-and-service.md) 6.6), against seats and crush: a bar running to crush (240 a car, 150%), with a
  tick at the seats and one at the rated load (160 a car, 100%), filled in the accent to 100% and in the warning orange
  (`--warn`) past it, and a state (Empty, Seats free, Standing, Crowded past 100%, Full at crush); a Standard bus's bar runs to
  its 70, its 100% tick at 47. Beside it the typical train this hour (the mean of its line's trains in the same direction drawn
  this hour, on the same stretch). A train is never over full: whoever does not fit waits on the platform. A line with no figures
  yet says "Calculating trips".
- **Next stops** [`ui/inspector/TrainStops.tsx`]: the train's next four stops (to the end of its trip; a circle's up to the stop
  before its first), each with the bullets of the other lines calling at it or any station of its complex after its name, the
  minutes until it arrives (from the train's own running profile) and the riders getting off there: its load arriving (the
  boarding account's) times the line's alighting share at that stop in the period it arrives in, as the account lets them off;
  everyone at the end of the line. For a held train, the times count from where the train is drawn.
  The list moves on at each stop and the minutes each game minute.
- **Random rider** [`ui/inspector/OneRider.tsx`, `game/riderSample.ts`]: while riders are aboard, one rider drawn from them, with
  two icon buttons in its heading (pick another, open the trip in the trip explorer). The account holds no per-rider data, so the
  draw follows how it lets people on and off: where the rider got on is a stop at or behind the train, weighted by what boarded
  there in the period and is still aboard (stayed on through each later stop by the line's alighting shares, as Next stops uses
  them); where they get off, a stop ahead weighted by those shares; the purpose, by this stretch's riders by purpose. Rows:
  **From** and **To** (station names), **Purpose**,
  **By transit** and **By car** (the trip explorer's Effective time in minutes, asked of the demand workers for the two stations'
  points as the explorer would, in the period of the clock; the lower one bold). Between two zones the minutes are the regional
  market's. The rider stays the same until the train passes their stop, then a new one is drawn; a pair with no answer is redrawn
  up to six times. Each draw picks a portrait beside From, To and Purpose using the boarding stop's country and the same
  hats as platform faces. Turning Faces off hides the portrait and turning it back on restores the same rider's look.
  The explorer button selects a trip between the same two stations (Back returns to the train), sets the purpose
  filter to the rider's purpose and the explorer's period to the rider's.
- **A selected train is followed** [`map/trainFollow.ts`]: when its trip ends and the track model hands it to the next departure
  there (`Trip::next`), the selection moves to that trip as it leaves, so inspector and highlight carry on. A train leaving
  service stays selected where it finished.
- **The camera follows a train** [`map/cameraFollow.ts`]: an icon button beside the title keeps the map centred on the train as it
  moves; a double click on a train on the map starts it too (no zoom, a finger's double tap included). It runs from the overlay's
  `afterDraw` hook, which is set only while following (no other per-frame cost), and every frame is drawn meanwhile, as while the
  camera moves. The first move is a 350 ms glide; after it the centre is set each draw. Scroll and pinch zoom turn about the
  centre while following. It ends on a drag or arrow key, a second press, closing the panel or picking anything else, zooming out
  to where trains are not drawn, trains switched off, or the train leaving service; a hand-over to the next trip (above) keeps it.

## Stations tab and the station inspector

- **The Stations tab** follows the map's station ridership row ([ui-demand-views.md](ui-demand-views.md) "Station ridership
  circles"). The list sorts like the Lines tab's, by Name, Riders or Near, Riders by default. A row dragged into the gap above or
  below another (mouse or pen, top or bottom half of the row) goes there and puts the list in a hand order, kept and dropped as
  the Lines tab's is.
  - Riders follows the ridership choice: under Origins or Transfers it is the map circle's own figure (riders starting a rail
    trip, or changing lines, a day from the demand solve shown, `game/stationUse.ts`); under None or Total it is boardings in the
    past 24 hours. Its hovers, header and footer say which.
  - The scope toggle, distance column and name filter are the Lines tab's (above), a row kept when its complex's name or a
    member's holds what is typed.
  - A row is a station complex (a button beside the place toggle, off at each load, gives each station its own row): the complex's
    name, every line stopping at any member, riders summed over the members. A click selects the complex as a click on the map
    does and a double click also moves the map to it, to zoom 14 or closer so its platform boxes show; a triple click on the name
    renames it. The footer counts complexes.
  - The name comes first (Anita): every bullet shows when the whole name fits beside them; otherwise as many as fit beside the
    whole name, never fewer than 3, and only then is the name cut. Bullets left out sit behind a "+" whose hover lists their
    lines. A second button draws each top-level line group's lines as the group's one bullet.
- **Line bullets**: one component (`Chip` in `ui/widgets.tsx`), drawn the same everywhere. Hovering one gives the line's name and
  a click selects the line, except in the selected line's own panel (its title bullet opens the line editor) and on a search row
  that is the line itself. The map's tags draw the same bullet as plain DOM (`lineBullet`). In both, the circle and the symbol are
  one SVG (`game/bullet.ts`): the symbol is placed from its ink box, its baseline on a whole device pixel for the device pixel
  ratio and CSS zoom it is drawn at, and the circle moved with it, so the ink, not the font's line box, is centred in the circle at
  any font, UI scale and pixel ratio. Bullets in a row are 2 px apart whatever their widths, wherever they are listed. A line with
  no trains at the demand level in force on its own clock (a train count of 0 or a headway of 0, or a planned, broken, or
  fewer-than-two-stop line; counts typed but not yet applied count) has its bullet faded lightly, everywhere it is drawn, and its
  hover adds "Not running" (`idleWhy` and `idleLines` in `game/lineRunning.ts`, one test read by `Chip` and `lineBullet`). The GPU
  map layers draw no symbol bullets.
- **Line shapes** [`game/lineShapeState.ts`, `bulletDraw` in `game/bullet.ts`]: a bullet is a circle, a square (rounded), a
  diamond or an outline (a circle drawn as a ring in the line colour with its letter in it, stroke as thick as the bold letter's
  stem), and the ferry's default a pill (not pickable: a saved "pill" reads as no choice, so the line takes its mode's); a longer
  symbol widens each the same way, a diamond into a hexagon with the diamond's slopes. So the shapes look one size side by side, a
  square's side is 0.94 of a circle's height and a diamond 1.14 times it, reaching past the bullet's box above and below (rows of
  bullets clip only sideways). A line's shape is its own when the player gave it one in the line editor, else its mode's from
  Settings (train and tram a circle, bus a square, ferry a pill by default; ui-panels.md "Bullet shapes"); picking the mode's shape
  in the editor gives the line back to its mode, so it follows Settings again. Its own shape is saved with the game (the header's
  `shapes`, by line id; older saves have none), outside the undo history as the hand order is; a copied line takes its source's, a
  new line none. The shape is every `Chip` and `lineBullet` and the group view's hovers; the group pill and the track on the map
  keep their own look.
- **A click on a station selects its whole complex**: complex view (there is no Station / Complex switch). With that complex
  already selected, or one of its stations opened alone, a click on a station of it opens that station alone, and a click on the
  station already alone goes back to the complex. A station on its own is a complex of one. Complex rules: [ui-map.md](ui-map.md)
  "Station complexes". Its panel has no Trip from here button (the T key starts a trip from any tab) and no commuters, "where they
  live or work" or inter-city trips sections.
- **Complex view**, under a subtitle with how many stations it has:
  - **Its stations** [`ComplexStations` in `ui/inspector/StationInspector.tsx`]: one row per station of the complex, busiest by the
    forecast first so the order holds through the day (a line order the player set reorders them): name (muted on a blueprint,
    full name on hover), then as many line bullets as fit after reserving about 12 letters for the name, with "+" for the rest
    (a name once, by top-level line group in the Lines tab's order, busiest first
    within each, or in the order picked in Settings' "Sort lines by"), each selecting its line, riders waiting now at it (red when its platform is full or a last train left riders behind),
    boardings there in the past 24 hours, and the station view's terminal button (same price and click; a port has none,
    TerminalButton in `ui/inspector/StationUpgrades.tsx`). A click on the row opens that station alone in station view
    (`openAlone`, `singleStation` in `game/complexView.ts`): its own inspector and outline, its subtitle ending with a link back to
    the complex. Any new selection, the same station included, shows the complex again.
  - **The complex map** (below), then the complex's boardings today with their purpose split, and its departures today.
  - **Closest stations** [`ui/inspector/ClosestStations.tsx`, `game/walks.ts`]: the three other stations with the shortest walk,
    built or blueprint (blueprint muted and marked), each with the chips of its lines (six at most, then "+n") and walking minutes
    (the metres on hover). A click selects it (and moves the map if it is off screen). Its own complex and stations of its own
    name are left out, and each name is listed once. The walk is the demand model's routed walk ([demand-runtime.md](demand-runtime.md)
    "Routed walking and driving") x the 1.3 detour at the model's 6 km/h; a station water cuts off shows "no walk", only when fewer than three can be
    walked to within 10 km.
  - **Passages**: each passage touching the complex, its length (price on hover) and Remove.
  - **Connections**: each bus stop connected to a station of the complex, its name and lines, the distance and Remove; a click opens
    the bus stop.
  - **Station building**: the complex's building (below), if any.
- **Station view** (one station opened alone) has its level under the name. Under the buttons and upgrades come Station length, the
  platform picture, Join to station and Copy layout, the fare area and Upkeep, its own lines, then what complex view has, for the
  station alone, with Waiting now after the departures and Remove station at the bottom, in red text (the Delete tool does the
  same; it asks first, Shift-click skipping the question). A timetable button is in the title once a running line stops there.
  - The platform stepper reads in cars and is called station length.
  - **The platform picture** [`PlatformPicture.tsx`, sim `station_picture`]: the station across its tracks, turned to run left to
    right with north up (west up where the track runs more north-south, by the nearest compass word), a stroke per built track in
    red where trains head right (east or north), blue the other way, grey with both arrows for two-way, each track's stopping lines
    as bullets at its right end. Blueprint platforms and track use the same shapes in pale blue, with arrowheads showing direction.
    In complex view each station's picture is under its row, and a click in it doesn't open the station. Stations that share one
    (a station and its twin) show it once, under the station the panel is for or else the first; ports and busways have none.
    `stationPicture.ts` holds the open pictures by station; an edit's answer brings the one the pointer was last in, and the
    others are read again after it.
  - **Its tracks**: a mouse click selects the track. Both strokes of a passing loop select the same single track. On other tracks,
    tap a stroke on a phone to open the directions box. With a mouse, right-click to flip, Shift-click to switch between one-way
    and two-way, or Alt-click (Option-click on Mac) to restore automatic direction where available. If a track runs both ways until
    Construct, its stroke stays grey and the box edits its planned direction.
  - **Its platforms**: a built platform is a grey block beside its track (a click removes it), a place one could go a dashed box (a
    click adds one, its price in the hover on a built station). On single track a passing loop shows as two tracks, one each way,
    each with its platform; without it, one grey track with a dashed box for the loop. A click is one edit (`stationTracks`,
    `stationWay`): removing a platform that lines stop at succeeds and drops or re-assigns affected stops (leaving a line broken if
    no route remains), with undo intact; the station's last platform stays.
  - **Twins**: on quad the pair beside shows too, under a small gap: its twin's tracks and platforms (its last platform removes the
    twin, asking as Remove station does), or dashed boxes that place a twin with that one platform, named alike. A twin is any
    station on another pair of the bundle level with it (at most 15 m across, either middle within the longer platform's half
    length), and the twins of those in turn: the station and each twin show the one picture, turned by the same station. Dashed
    boxes show only for a station with no twin.
  - **Platforms with edges**: a station whose platforms name their tracks (as the station tool places them) is shown with no clicks,
    except on a platform that has edges (including older platforms, which start on their drawn side): its place is above or below
    its track by the side each edge is on; a click removes the edge, and a dashed box on the free side adds an edge, with its price on a built station when the edge adds spread cost (a
    second edge on one track is the Spanish solution; track-and-service.md "A platform with two edges"). Two edges facing each other
    across a gap are drawn as one island block.
  - **Dragging a platform** (`move_platform`): any platform block of the station is dragged across its own track where it is an edge
    and that side is free, else beside another track of its piece, its edges coming along with the dragged one on the side dropped
    on; where platforms name their tracks on a home piece, a platform of the station already on that track trades tracks with it,
    keeping its own sides; a passing loop's two platforms stay. Whether a station's platforms may change tracks at all is the sim's
    one rule (`platforms_move`, the picture's kind bit 4), so a block offers only gaps `move_platform` takes, and every gap it may
    go to is drawn, bare between tracks where no block is, and lit while dragging. A gap bordering two tracks takes its own track
    first, then a free one, then the nearer one to trade with.
  - **Held changes**: any platform change held until Construct (on a built station, or an unbuilt station on built track;
    track-and-service.md "Held until Construct") draws the edges it adds or takes away in the blueprint's blue in the station
    picture, and Construct station and its price show until it is built.
  - **Groups and adding track**: a joined station shows one group per stop node, each with an icon button beside its upper platform
    that makes it a separate station; `+` Add a track buttons show only at the outermost top and bottom of the picture, adding a
    track only along the platform box (4 m past each platform end, loose ends; Shift-click runs it to the next junctions).
  - **Copy layout** (train stations and tram stops): the Station tool is picked with the station's kind, length, template and track
    count, as `station_layout` reads them (Single for one platform, Outer for two outer-facing platforms with bare tracks between
    them and their track span, Island where the leftmost platform has its edge toward the tracks beside it, else Side platforms; the
    count is the tracks with a platform), so the next station placed is laid like it, in this game or another (the bar's settings
    are the browser's).
  - **Join to station**: the next station clicked takes this one's station and name (upgrades are unioned across both stations,
    charging the diff when both are built or adding it to the blueprint; refused past 300 m, between built and blueprint, for a port
    or bus station, or for a terminal with a one-track station; a pick of the same station keeps picking).
  - **Waiting now**: each line and direction with the riders on the platform now in red; under it, in red, how many full trains left
    riders behind this hour and the longest wait, or else the riders arriving this hour and the longest wait. The counts drop the
    moment a train leaves with whoever fitted (a timer set for the station's next departure) and grow with arrivals each game
    minute.
- **Buttons**: **Construct station** appears for a blueprint or held platform changes outside a move. Its price includes any
  crossover and cars needed to construct this station alone, in red if unaffordable. Passage prompts go below this row, then the
  **upgrade row** under a "Station upgrades" heading [`ui/inspector/StationUpgrades.tsx`]: terminal, parking lot, waiting room,
  passing tracks, passage and station building.
  - Passing tracks show only where they can be laid or already are, greyed where only the room to join the line is missing; built or
    planned ones have no click. They go in the blueprint and are paid at Construct.
  - A tram stop, a port and a bus station have no station building; a bus station's waiting room is built in.
  - In complex view, park and ride, the waiting room, the passage and the station building, the first two for every station of the
    complex at once: built at all of them or none, a complex where only some have it shows as not built and a click builds it at the
    rest, priced one station's price at each station that has none, and a click on a built one removes it from all.
  - Each upgrade is outlined when not built, dashed in the blueprint, filled when built; its hover gives its name, what it does in a
    sentence, its price, its upkeep a day and what a click does. A click adds it to the blueprint, or on a built station builds it
    at once for its price (a notice says so), or takes it away again (nothing refunded once built); the passage's click starts
    picking the other station (below).
  - At a station building's member (in complex view, a complex whose every station is one) the waiting room is greyed unless already
    bought, since the building already counts as one.
- **Buttons of other panels**: a track has Construct for its price (a blueprint only) and Remove track (Remove blueprint on a
  blueprint); a junction has Construct a flyover (built) or Add a flyover (blueprint), or, for a blueprint flyover, Remove the
  flyover; a trip opened from a selection has Back.
- **Renaming** [`ui/inspector/NameEdit.tsx`]: a station's and a line's name both edit in place from a double click on the name or
  the pencil beside it (R), its text selected; Enter or leaving the box keeps it, Escape drops it, an empty name is ignored. A
  station's title also has the locate button (the same move as a double click on its row) and the cycle button: each click renames
  it to the next of its suggestions, the nearest real station within 150 m with an unused name, the cross street, the neighbourhood and the city or town,
  wrapping round, worked out then from where it stands (map/stationNames.ts, [track-and-service.md](track-and-service.md) "Placing
  stations"). The cross street needs the station on screen at zoom 13 or closer; with nothing else to offer it says so.
  - **A name the player typed stays**: a rename or a pick of the cycle button marks the station's name as the player's (saved), and
    nothing renames it afterwards (not adding a station or a line to its complex, a complex splitting or merging, loading). A line
    group's name typed in its title stays even when it equals its first line's name.
  - **Stations bound to their complex's name**: the complex's name is its oldest typed name, else its oldest station's
    (`nameSource`, over every station of it), and every bound station shows it, as does a station building nobody named (the part
    before any slash); an unbound station shows a name of its own. The model keeps each station's stored name, so a split complex
    gives them back, and a bound station joining takes the complex's name at once.
  - Renaming a bound station (its panel, the cycle button, a Stations tab row with stations shown separately) renames the complex;
    renaming an unbound one names it alone (alone in its complex, its stored name too, so a complex it forms later is called that).
    Renaming a port names the port alone. The complex view's title, and a Stations tab row of a complex, show and rename the
    complex's name, which unbound stations keep out of (the worker resolves every rename: `renameStation`, `renameComplex` in
    `workers/clockDemand.ts`). The map labels every distinct name a complex's stations show.
  - In a complex of several stations, each station except a port has a link button beside its name in the complex's list and
    in its own panel. The button is lit while bound. Unbinding shows the station's stored name again, binding shows the
    complex's name. Each takes one undo.
  - New stations start bound while Settings, Defaults "Name new stations after their complex" is ticked (the player's own, remembered in
    the browser and used in every game, `DisplaySettings.bindNew`; off for a new player, a browser with no settings stored, and on
    for one with settings stored from before it was chosen, the old default); a change applies to stations placed from then on.
    Changing it in a game with any station asks first, both ways: Cancel, Escape or a click outside leaves the setting; "Apply to new
    stations only" changes only the setting; "Rename all stations" changes it and binds or unbinds every station (each keeping the
    name it shows), one undo, which leaves the setting as chosen.
  - A line's stations are renamed together from its Stops list ("Rename stations", above).

## The complex map

[`ui/inspector/ComplexMap.tsx`]

- **Drawn by the map's own renderer** [Anita: "could we just copy the view in the world"]: the complex as the map draws it close
  in, whatever the map is looking at: platform boxes, the lines and track through them, trains, platform crowds, riders walking
  between platforms, the player's links as bridges, the selection's outline, on the map's land colour (no roads, water or names of
  the base map). The network renderer draws it with a flat camera of its own into a corner of the map's overlay canvas before each
  map frame, and the panel's canvas copies it before that frame clears it (`Overlay.setSnapshot`, map/overlay.ts), so it moves
  whenever the map's trains do.
- The inspector's width, 120-240 px tall, north up, at zoom 14 (where the map's platform boxes begin) to 17.5, with a scale bar.
- **Hover** on a platform: the station, then each line stopping there with its boardings and riders on its trains there a day (each
  direction the busier of arriving and leaving loads, every period summed) and how many change to or from other lines with its
  three biggest partners (`complexTransfers(members)` asked at each published round, [demand-views.md](demand-views.md)
  "Transfers"), then the riders waiting now, one line per direction, and the room (`game/complexLive.ts`). Platforms on top of each
  other (parallel within 15 degrees, centre lines within 12 m) share one hover listing them all. A click opens that station alone.
  The player's links have a hover giving the distance.
- When the complex has more than one name, each name (the part before a slash) has one label beside its platforms wherever it is
  clear, else none. No notes under the map.

## Passages: linking stations

[`game/links.ts`] The passage icon appears in the upgrade row at every station, including ferry ports. After a click on it the next
station clicked is joined to the selected one; a click on anything else, Esc, the icon again, another selection or a tool stops it.
Refused with a notice, still picking: the same station, one already in this complex, one more than 1 km away centre to centre, or a
bus stop (Add connection in the bus stop's panel does that). Between two constructed stations it is paid at once (US$10M plus
US$90M a km, a notice), else it is built with the second of them. Demand counts a passage once both stations are constructed.

"Passages", after the closest stations, lists each passage touching the complex with its two stations, their chips, its length and
Remove (nothing refunded once built). While a passage is being placed, from zoom 14, each join the map draws (a passage's or the
distance rule's bridge, a bus station's dashed join) has a small cross button (`map/joinButtons.ts`): at the join's middle, else
moved along it or just beside its middle, never over another button, a station's name or a capacity dot, and left out where none of
those fit. A click removes the join and picking goes on: a passage goes; a join the distance rule makes splits the complex there,
every pair the rule links across it kept apart (`Kept::cut_pairs`); a passage between stations the rule joins does both. Remove in
the list does just what the passage's button does. All are free and one Ctrl+Z step each; making a passage is not in the Ctrl+Z
history (it is paid). Removing a station drops its passages and pairs.

## Station buildings

[`map/buildingDraw.ts`, `map/buildingFloors.ts`, `game/buildingView.ts`; the rules in
[track-and-service.md](track-and-service.md) "Station buildings"; design notes/T-2208.md 3]

- **The tool** starts only from the station building icon at the end of the upgrade row (no Build tab button or key). On a complex
  with no building it opens on the smallest rectangle round the complex's boxes, 15 m out from them, its first edge along one
  platform taken as straight (its drawn line's first point to its last): of the platforms within 15° of each platform's direction,
  the largest such group wins, the longer total platform length on a tie, and the rectangle follows the longest platform in it
  (`offeredRectangle`); on one with a building it opens that outline to edit. It costs $2,000 per m², and its hover gives the
  upkeep a m² too.
- **A closed outline** shows its corners as round handles and each edge's middle as a small one. Drag a corner to move it; right
  click a corner to delete it (3 at least); drag an edge's middle to make a new corner there. A finger does the same: drags a handle
  (18 px reach for a corner, 14 for a middle) and holds a corner half a second to delete it; the touch bar sits above the outline,
  clear of its handles. The bar at the map's bottom left has Cancel (Esc) and Construct, or Save outline, (Enter).
- **Drawing by hand**: Esc drops a new outline (a second Esc leaves the tool). Each click places a corner, a ghost edge follows the
  pointer, the outline so far is shaded closed through it; a click on the first corner (12 px), a double click or Enter closes it;
  Backspace or a right click takes back the last corner.
- **The snap** (Ctrl held: none): the first edge turns to the axis of a platform within 50 m of the first corner when within 10°;
  every later edge to the first edge's direction or a right angle to it when within 10°; a corner within 8 px of a line along those
  directions through the first corner lands on it. With three corners at a right angle the fourth shows as a ghost and Enter takes
  it. A dragged corner snaps both its edges where they meet within 8 px of the pointer, else only the one nearer its line, so a
  rectangle's corner can be dragged out of square.
- **The tag** by the pointer, from the track model's quote of the outline (closed, or through the pointer while drawing): its floor,
  its price (editing, the added floor's) and how many stations are inside; or the refusal, red: not 3 to 200 points, an outline
  crossing itself, points over 1 km apart, under 1,000 m², overlapping another building, or round no built station. Over a handle it
  says what dragging does. Construct or Save outline refused for any of these (or money) keeps the tool on with the reason as a
  notice.
- **In the panel**, after Passages, "Station building": its name, renamed in place (`NameEdit`, free), its floor area, "Room", the
  riders its hall holds once the platforms are full, to the nearest 100 (with those waiting there while platform crowds are drawn;
  the row only when a station is inside), then Edit outline and Remove building. A building with no station inside (its last one
  removed) is picked by a click on its floor and the panel holds this section alone. Remove building, and the delete tool on the
  floor, ask first; nothing is refunded. Neither is in the Ctrl+Z history.
- **On the map**: [ui-map.md](ui-map.md) "Station buildings on the map" (one shape with its members' boxes, shops, the hall's crowd,
  the name); the one being edited is left to the tool. The floor's hover says when no station is inside, or how many riders wait in
  the hall; a click on it selects the complex, as a car park's does.

## The trip explorer

In [ui-trip-explorer.md](ui-trip-explorer.md): opening it, the headline, the representative trip, "Between zones" and the map.
